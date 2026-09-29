// Copyright (c) 2025 Yize Wu
// SPDX-License-Identifier: MIT

using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using UnityEngine.Rendering;

namespace Gsplat
{
    public interface IGsplat
    {
        public Transform transform { get; }
        public uint SplatCount { get; }
        public ISorterResource SorterResource { get; }
        public bool isActiveAndEnabled { get; }
        public bool Valid { get; }

        // Needed by GsplatCompositor to gather this renderer's Gaussians into the shared buffers.
        // Null until the renderer has been initialized.
        public GsplatRendererImpl Impl { get; }

        // Object-space bounds of the splat cloud, and the layer the object draws on. Read live at
        // draw time so the composited draw call can be culled against the union of every object.
        public Bounds LocalBounds { get; }
        public int Layer { get; }
    }

    public interface ISorterResource
    {
        public GraphicsBuffer PositionBuffer { get; }
        public GraphicsBuffer OrderBuffer { get; }
        public void Dispose();
    }

    // some codes of this class originated from the GaussianSplatRenderSystem in aras-p/UnityGaussianSplatting by Aras Pranckevičius
    // https://github.com/aras-p/UnityGaussianSplatting/blob/main/package/Runtime/GaussianSplatRenderer.cs
    public class GsplatSorter
    {
        class Resource : ISorterResource
        {
            public GraphicsBuffer PositionBuffer { get; }
            public GraphicsBuffer OrderBuffer { get; }

            public GraphicsBuffer InputKeys { get; private set; }
            public GsplatSortPass.SupportResources Resources { get; private set; }
            public bool Initialized;

            readonly uint m_count;
            bool m_allocated;

            public Resource(uint count, GraphicsBuffer positionBuffer, GraphicsBuffer orderBuffer)
            {
                m_count = count;
                PositionBuffer = positionBuffer;
                OrderBuffer = orderBuffer;
            }

            // Allocated on first use rather than in the constructor: under unified cross-object
            // sorting these per-object scratch buffers are never touched, and at ~12 bytes per splat
            // they are worth not paying for on a multi-million-Gaussian environment.
            public void EnsureAllocated()
            {
                if (m_allocated)
                    return;
                InputKeys = new GraphicsBuffer(GraphicsBuffer.Target.Structured, (int)m_count, sizeof(uint));
                Resources = GsplatSortPass.SupportResources.Load(m_count);
                m_allocated = true;
            }

            public void Dispose()
            {
                InputKeys?.Dispose();
                Resources.Dispose();

                InputKeys = null;
                m_allocated = false;
            }
        }

        public static GsplatSorter Instance => s_instance ??= new GsplatSorter();
        static GsplatSorter s_instance;
        CommandBuffer m_commandBuffer;
        readonly HashSet<IGsplat> m_gsplats = new();
        readonly List<IGsplat> m_registrationOrder = new();
        readonly HashSet<Camera> m_camerasInjected = new();
        readonly List<IGsplat> m_activeGsplats = new();
        GsplatSortPass m_sortPass;
        bool m_compositeActive;
        public const string k_PassName = "SortGsplats";

        public bool Valid => m_sortPass is { Valid: true };

        // Exposed so GsplatCompositor can run one global sort over the shared buffers.
        public GsplatSortPass SortPass => m_sortPass;

        /// <summary>
        /// Every registered renderer, in registration order. Stable ordering matters: it decides the
        /// layout of the compositor's shared buffers, and which renderer issues the single draw.
        /// </summary>
        public IReadOnlyList<IGsplat> RegisteredGsplats => m_registrationOrder;

        /// <summary>Bumped whenever the registry changes, so the compositor can cache its layout.</summary>
        public int RegistryVersion { get; private set; }

        public void InitSorter(ComputeShader computeShader)
        {
            m_sortPass = computeShader ? new GsplatSortPass(computeShader) : null;
        }

        public void RegisterGsplat(IGsplat gsplat)
        {
            if (m_gsplats.Count == 0)
            {
                if (!GraphicsSettings.currentRenderPipeline)
                    Camera.onPreCull += OnPreCullCamera;
            }

            if (m_gsplats.Add(gsplat))
            {
                m_registrationOrder.Add(gsplat);
                RegistryVersion++;
            }
        }

        public void UnregisterGsplat(IGsplat gsplat)
        {
            if (!m_gsplats.Remove(gsplat))
                return;
            m_registrationOrder.Remove(gsplat);
            RegistryVersion++;
            if (m_gsplats.Count != 0) return;

            if (m_camerasInjected != null)
            {
                if (m_commandBuffer != null)
                    foreach (var cam in m_camerasInjected.Where(cam => cam))
                        cam.RemoveCommandBuffer(CameraEvent.BeforeForwardAlpha, m_commandBuffer);
                m_camerasInjected.Clear();
            }

            m_activeGsplats.Clear();
            GsplatCompositor.Instance.Release();
            m_compositeActive = false;
            m_commandBuffer?.Dispose();
            m_commandBuffer = null;
            Camera.onPreCull -= OnPreCullCamera;
        }

        public bool GatherGsplatsForCamera(Camera cam)
        {
            if (cam.cameraType == CameraType.Preview)
                return false;

            m_activeGsplats.Clear();
            foreach (var gs in m_gsplats.Where(gs => gs is { isActiveAndEnabled: true, Valid: true }))
                m_activeGsplats.Add(gs);
            return m_activeGsplats.Count != 0;
        }

        void InitialClearCmdBuffer(Camera cam)
        {
            m_commandBuffer ??= new CommandBuffer { name = k_PassName };
            if (!GraphicsSettings.currentRenderPipeline && cam &&
                !m_camerasInjected.Contains(cam))
            {
                cam.AddCommandBuffer(CameraEvent.BeforeForwardAlpha, m_commandBuffer);
                m_camerasInjected.Add(cam);
            }

            m_commandBuffer.Clear();
        }

        void OnPreCullCamera(Camera camera)
        {
            if (!Valid || !GsplatSettings.Instance.Valid || !GatherGsplatsForCamera(camera))
                return;

            InitialClearCmdBuffer(camera);
            DispatchSort(m_commandBuffer, camera);
        }

        public void DispatchSort(CommandBuffer cmd, Camera camera)
        {
            // Unified cross-object path: gather every renderer into shared world-space buffers and
            // sort the union, so Gaussians from different objects interleave correctly. See
            // GsplatCompositor for why the per-object path cannot express that.
            if (GsplatSettings.Instance.CompositeSort && GsplatCompositor.Instance.Valid)
            {
                m_compositeActive = true;
                GsplatCompositor.Instance.Dispatch(cmd, camera);
                return;
            }

            if (m_compositeActive)
            {
                m_compositeActive = false;
                GsplatCompositor.Instance.Release();
            }

            foreach (var gs in m_activeGsplats)
            {
                var res = (Resource)gs.SorterResource;
                res.EnsureAllocated();
                if (!res.Initialized)
                {
                    m_sortPass.InitPayload(cmd, res.OrderBuffer, gs.SplatCount);
                    res.Initialized = true;
                }

                var sorterArgs = new GsplatSortPass.Args
                {
                    Count = gs.SplatCount,
                    MatrixMv = camera.worldToCameraMatrix * gs.transform.localToWorldMatrix,
                    PositionBuffer = res.PositionBuffer,
                    InputKeys = res.InputKeys,
                    InputValues = res.OrderBuffer,
                    Resources = res.Resources
                };
                m_sortPass.Dispatch(cmd, sorterArgs);
            }
        }

        public ISorterResource CreateSorterResource(uint count, GraphicsBuffer positionBuffer,
            GraphicsBuffer orderBuffer)
        {
            return new Resource(count, positionBuffer, orderBuffer);
        }
    }
}
