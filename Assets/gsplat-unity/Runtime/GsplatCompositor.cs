// Unified cross-object Gaussian sorting.
//
// The per-object path sorts and draws each GsplatRenderer separately, which leaves inter-object
// depth to Unity's transparent queue — and that orders whole draw calls by distance to their bounds
// centre, so one object ends up wholly in front of another at every pixel. Fine while bounds are
// disjoint (a row of figures on an empty stage), wrong the moment a figure stands inside a 3DGS
// environment whose bounds spans the whole street.
//
// This compositor removes the approximation: every active renderer's Gaussians are gathered into
// shared world-space buffers (GsplatGather.compute), sorted together by view-space z in one radix
// sort, and drawn in one call (GsplatComposite.shader). Ordering and alpha blending are then exact
// across objects, and N draw calls collapse to 1.
//
// The sort keys were already comparable across objects before this change — GsplatSortPass writes
// mul(_MatrixMV, pos).z, i.e. camera-space depth — so merging is a concatenation, not a new metric.
//
// Copyright (c) 2026 Ke Li
// SPDX-License-Identifier: MIT

using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

namespace Gsplat
{
    public class GsplatCompositor
    {
        // One contiguous run of the shared buffers, owned by a single renderer.
        struct Entry
        {
            public IGsplat Gsplat;
            public uint Count;
            public uint Offset;
        }

        public static GsplatCompositor Instance => s_instance ??= new GsplatCompositor();
        static GsplatCompositor s_instance;

        const int k_groupSize = 256;

        ComputeShader m_gatherCS;
        int m_gatherKernel = -1;
        bool m_gatherValid;

        GraphicsBuffer m_position;
        GraphicsBuffer m_covA;
        GraphicsBuffer m_covB;
        GraphicsBuffer m_color;
        GraphicsBuffer m_order;
        GraphicsBuffer m_keys;
        GraphicsBuffer m_dummySH;
        GsplatSortPass.SupportResources m_support;
        int m_capacity;

        readonly List<Entry> m_layout = new();
        uint m_total;
        int m_layoutVersion = -1;
        bool m_payloadInitialised;
        bool m_warnedMixedLayer;
        bool m_warnedPartialCount;

        MaterialPropertyBlock m_props;

        static readonly int k_srcPosition = Shader.PropertyToID("_SrcPosition");
        static readonly int k_srcScale = Shader.PropertyToID("_SrcScale");
        static readonly int k_srcRotation = Shader.PropertyToID("_SrcRotation");
        static readonly int k_srcColor = Shader.PropertyToID("_SrcColor");
        static readonly int k_srcSH = Shader.PropertyToID("_SrcSH");
        static readonly int k_dstPosition = Shader.PropertyToID("_DstPosition");
        static readonly int k_dstCovA = Shader.PropertyToID("_DstCovA");
        static readonly int k_dstCovB = Shader.PropertyToID("_DstCovB");
        static readonly int k_dstColor = Shader.PropertyToID("_DstColor");
        static readonly int k_objectToWorld = Shader.PropertyToID("_GObjectToWorld");
        static readonly int k_cameraPositionWS = Shader.PropertyToID("_GCameraPositionWS");
        static readonly int k_srcCount = Shader.PropertyToID("_GSrcCount");
        static readonly int k_dstOffset = Shader.PropertyToID("_GDstOffset");
        static readonly int k_shCoeffs = Shader.PropertyToID("_GSHCoeffs");
        static readonly int k_shDegree = Shader.PropertyToID("_GSHDegree");
        static readonly int k_gammaToLinear = Shader.PropertyToID("_GGammaToLinear");

        static readonly int k_gOrderBuffer = Shader.PropertyToID("_GOrderBuffer");
        static readonly int k_gPositionBuffer = Shader.PropertyToID("_GPositionBuffer");
        static readonly int k_gCovABuffer = Shader.PropertyToID("_GCovABuffer");
        static readonly int k_gCovBBuffer = Shader.PropertyToID("_GCovBBuffer");
        static readonly int k_gColorBuffer = Shader.PropertyToID("_GColorBuffer");
        static readonly int k_splatCount = Shader.PropertyToID("_SplatCount");
        static readonly int k_splatInstanceSize = Shader.PropertyToID("_SplatInstanceSize");

        /// <summary>
        /// True when the compositor has everything it needs to take over from the per-object path.
        /// Callers must fall back to the per-object path when this is false.
        /// </summary>
        public bool Valid =>
            m_gatherValid &&
            GsplatSettings.Instance.CompositeMaterial &&
            GsplatSorter.Instance.SortPass is { Valid: true };

        public void InitGatherShader(ComputeShader computeShader)
        {
            m_gatherCS = computeShader;
            m_gatherKernel = -1;
            m_gatherValid = false;

            if (!computeShader)
                return;

            // FindKernel logs (and on some platforms throws) when the shader failed to compile or
            // the device has no compute support — as in -nographics batchmode. Degrade to the
            // per-object path rather than taking GsplatSettings.OnEnable down with us.
            try
            {
                m_gatherKernel = computeShader.FindKernel("GatherSplats");
                m_gatherValid = m_gatherKernel >= 0 && computeShader.IsSupported(m_gatherKernel);
            }
            catch (System.Exception)
            {
                m_gatherKernel = -1;
                m_gatherValid = false;
            }
        }

        /// <summary>
        /// Called once per renderer per frame from GsplatRendererImpl.Render, in the MonoBehaviour
        /// player loop. The renderer that heads the layout issues the single draw for everyone, so
        /// the draw keeps exactly the timing it had in the per-object path.
        /// </summary>
        public void SubmitFrame(IGsplat gsplat)
        {
            EnsureLayout();
            if (m_layout.Count == 0 || !ReferenceEquals(m_layout[0].Gsplat, gsplat))
                return;
            Draw();
        }

        /// <summary>
        /// Gather + global sort, recorded into the frame's command buffer by GsplatSorter.DispatchSort.
        /// Runs after the skinning pass has written its deformed buffers, and before the transparent
        /// queue executes the draw submitted by SubmitFrame.
        /// </summary>
        public void Dispatch(CommandBuffer cmd, Camera camera)
        {
            EnsureLayout();
            if (m_total == 0 || !Valid || m_position == null)
                return;

            // Derive the camera position from the view matrix rather than camera.transform, so a
            // camera whose worldToCameraMatrix has been overridden (XR, custom projections) still
            // evaluates SH along the direction it actually renders from.
            Vector3 cameraPosWS = camera.worldToCameraMatrix.inverse.MultiplyPoint3x4(Vector3.zero);

            foreach (var entry in m_layout)
            {
                var impl = entry.Gsplat.Impl;
                ref readonly var state = ref impl.State;

                cmd.SetComputeBufferParam(m_gatherCS, m_gatherKernel, k_srcPosition, impl.ActivePositionBuffer);
                cmd.SetComputeBufferParam(m_gatherCS, m_gatherKernel, k_srcScale, impl.ScaleBuffer);
                cmd.SetComputeBufferParam(m_gatherCS, m_gatherKernel, k_srcRotation, impl.ActiveRotationBuffer);
                cmd.SetComputeBufferParam(m_gatherCS, m_gatherKernel, k_srcColor, impl.ColorBuffer);
                cmd.SetComputeBufferParam(m_gatherCS, m_gatherKernel, k_srcSH, impl.SHBuffer ?? m_dummySH);

                cmd.SetComputeBufferParam(m_gatherCS, m_gatherKernel, k_dstPosition, m_position);
                cmd.SetComputeBufferParam(m_gatherCS, m_gatherKernel, k_dstCovA, m_covA);
                cmd.SetComputeBufferParam(m_gatherCS, m_gatherKernel, k_dstCovB, m_covB);
                cmd.SetComputeBufferParam(m_gatherCS, m_gatherKernel, k_dstColor, m_color);

                cmd.SetComputeMatrixParam(m_gatherCS, k_objectToWorld, entry.Gsplat.transform.localToWorldMatrix);
                cmd.SetComputeVectorParam(m_gatherCS, k_cameraPositionWS, cameraPosWS);
                cmd.SetComputeIntParam(m_gatherCS, k_srcCount, (int)entry.Count);
                cmd.SetComputeIntParam(m_gatherCS, k_dstOffset, (int)entry.Offset);
                cmd.SetComputeIntParam(m_gatherCS, k_shCoeffs, GsplatUtils.SHBandsToCoefficientCount(impl.SHBands));
                // Mirrors the per-object path, where the material variant caps the degree at the
                // asset's band count and EvalSH returns 0 below degree 1.
                cmd.SetComputeIntParam(m_gatherCS, k_shDegree, Mathf.Min(state.ShDegree, impl.SHBands));
                cmd.SetComputeIntParam(m_gatherCS, k_gammaToLinear, state.GammaToLinear ? 1 : 0);

                cmd.DispatchCompute(m_gatherCS, m_gatherKernel,
                    Mathf.CeilToInt(entry.Count / (float)k_groupSize), 1, 1);
            }

            var sortPass = GsplatSorter.Instance.SortPass;
            if (!m_payloadInitialised)
            {
                sortPass.InitPayload(cmd, m_order, m_total);
                m_payloadInitialised = true;
            }

            // Positions are world space, so the model half of MV is identity.
            sortPass.Dispatch(cmd, new GsplatSortPass.Args
            {
                Count = m_total,
                MatrixMv = camera.worldToCameraMatrix,
                PositionBuffer = m_position,
                InputKeys = m_keys,
                InputValues = m_order,
                Resources = m_support
            });
        }

        void Draw()
        {
            if (m_total == 0 || !Valid || m_order == null)
                return;

            var settings = GsplatSettings.Instance;

            m_props ??= new MaterialPropertyBlock();
            m_props.SetBuffer(k_gOrderBuffer, m_order);
            m_props.SetBuffer(k_gPositionBuffer, m_position);
            m_props.SetBuffer(k_gCovABuffer, m_covA);
            m_props.SetBuffer(k_gCovBBuffer, m_covB);
            m_props.SetBuffer(k_gColorBuffer, m_color);
            m_props.SetInteger(k_splatCount, (int)m_total);
            m_props.SetInteger(k_splatInstanceSize, (int)settings.SplatInstanceSize);

            var bounds = new Bounds();
            var layer = 0;
            var mixedLayers = false;
            for (var i = 0; i < m_layout.Count; i++)
            {
                var gs = m_layout[i].Gsplat;
                var worldBounds = GsplatUtils.CalcWorldBounds(gs.LocalBounds, gs.transform);
                if (i == 0)
                {
                    bounds = worldBounds;
                    layer = gs.Layer;
                }
                else
                {
                    bounds.Encapsulate(worldBounds);
                    if (gs.Layer != layer)
                        mixedLayers = true;
                }
            }

            if (mixedLayers && !m_warnedMixedLayer)
            {
                m_warnedMixedLayer = true;
                Debug.LogWarning(
                    "Gsplat: active GsplatRenderers span more than one layer. Unified cross-object " +
                    $"sorting draws them together on layer {layer}, so per-layer camera culling no " +
                    "longer separates them. Put all splats on one layer, or turn off Composite Sort " +
                    "in GsplatSettings to go back to per-object sorting.");
            }

            var rp = new RenderParams(settings.CompositeMaterial)
            {
                worldBounds = bounds,
                matProps = m_props,
                layer = layer
            };

            Graphics.RenderMeshPrimitives(rp, settings.Mesh, 0,
                Mathf.CeilToInt(m_total / (float)settings.SplatInstanceSize));
        }

        static bool Eligible(IGsplat gs) =>
            gs != null && gs.isActiveAndEnabled && gs.Valid && gs.Impl is { Valid: true } &&
            gs.Impl.SplatCount > 0;

        // The layout is derived from the sorter's registry rather than from who has already called
        // Render this frame, so the first renderer to reach Update can issue a draw covering every
        // object. Per-object *state* read during Dispatch is current regardless, because the render
        // pass runs after every Update.
        void EnsureLayout()
        {
            if (m_layoutVersion == GsplatSorter.Instance.RegistryVersion && LayoutStillMatches())
                return;
            RebuildLayout();
        }

        bool LayoutStillMatches()
        {
            var eligible = 0;
            var registry = GsplatSorter.Instance.RegisteredGsplats;
            for (var i = 0; i < registry.Count; i++)
                if (Eligible(registry[i]))
                    eligible++;

            if (eligible != m_layout.Count)
                return false;

            for (var i = 0; i < m_layout.Count; i++)
            {
                var entry = m_layout[i];
                if (!Eligible(entry.Gsplat) || entry.Gsplat.Impl.SplatCount != entry.Count)
                    return false;
            }

            return true;
        }

        void RebuildLayout()
        {
            m_layout.Clear();

            uint offset = 0;
            var registry = GsplatSorter.Instance.RegisteredGsplats;
            for (var i = 0; i < registry.Count; i++)
            {
                var gs = registry[i];
                if (!Eligible(gs))
                    continue;

                var count = gs.Impl.SplatCount;
                m_layout.Add(new Entry { Gsplat = gs, Count = count, Offset = offset });
                offset += count;
            }

            m_total = offset;
            m_layoutVersion = GsplatSorter.Instance.RegistryVersion;
            // Object base offsets moved, so any previously sorted permutation is meaningless.
            m_payloadInitialised = false;
            EnsureCapacity(m_total);
        }

        void EnsureCapacity(uint total)
        {
            if (total == 0 || (m_capacity >= (int)total && m_position != null))
                return;

            ReleaseBuffers();

            var capacity = (int)total;
            const int float3Stride = 3 * sizeof(float);
            const int float4Stride = 4 * sizeof(float);

            m_position = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, float3Stride)
                { name = "GsplatCompositePosition" };
            m_covA = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, float3Stride)
                { name = "GsplatCompositeCovA" };
            m_covB = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, float3Stride)
                { name = "GsplatCompositeCovB" };
            m_color = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, float4Stride)
                { name = "GsplatCompositeColor" };
            m_order = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, sizeof(uint))
                { name = "GsplatCompositeOrder" };
            m_keys = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, sizeof(uint))
                { name = "GsplatCompositeKeys" };
            m_support = GsplatSortPass.SupportResources.Load((uint)capacity);
            // D3D12 needs every declared SRV bound even when the branch reading it is never taken.
            m_dummySH ??= new GraphicsBuffer(GraphicsBuffer.Target.Structured, 1, float3Stride)
                { name = "GsplatCompositeDummySH" };

            m_capacity = capacity;
            m_payloadInitialised = false;
        }

        void ReleaseBuffers()
        {
            m_position?.Dispose();
            m_covA?.Dispose();
            m_covB?.Dispose();
            m_color?.Dispose();
            m_order?.Dispose();
            m_keys?.Dispose();
            m_support.Dispose();

            m_position = null;
            m_covA = null;
            m_covB = null;
            m_color = null;
            m_order = null;
            m_keys = null;
            m_capacity = 0;
            m_props = null;
        }

        /// <summary>
        /// Frees the shared buffers. Called when the last renderer unregisters, and when Composite
        /// Sort is switched off, so the memory is not held while the per-object path runs.
        /// </summary>
        public void Release()
        {
            ReleaseBuffers();
            m_dummySH?.Dispose();
            m_dummySH = null;
            m_layout.Clear();
            m_total = 0;
            m_layoutVersion = -1;
        }

        /// <summary>
        /// Composite mode gathers the renderer's whole buffer, so Render's optional partial
        /// splatCount is not honoured. Warned once rather than silently ignored.
        /// </summary>
        internal void WarnPartialCountOnce(uint requested, uint total)
        {
            if (m_warnedPartialCount)
                return;
            m_warnedPartialCount = true;
            Debug.LogWarning(
                $"Gsplat: Render was asked for {requested} of {total} splats, but unified " +
                "cross-object sorting always draws the full buffer. Turn off Composite Sort in " +
                "GsplatSettings if you rely on partial-count rendering.");
        }
    }
}
