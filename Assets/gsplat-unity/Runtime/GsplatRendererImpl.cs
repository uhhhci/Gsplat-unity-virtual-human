// Copyright (c) 2025 Yize Wu
// SPDX-License-Identifier: MIT

using UnityEngine;

namespace Gsplat
{
    public class GsplatRendererImpl
    {
        public uint SplatCount { get; private set; }
        public byte SHBands { get; private set; }

        MaterialPropertyBlock m_propertyBlock;
        public GraphicsBuffer PositionBuffer { get; private set; }
        public GraphicsBuffer ScaleBuffer { get; private set; }
        public GraphicsBuffer RotationBuffer { get; private set; }
        public GraphicsBuffer ColorBuffer { get; private set; }
        public GraphicsBuffer SHBuffer { get; private set; }
        public GraphicsBuffer OrderBuffer { get; private set; }
        public ISorterResource SorterResource { get; private set; }

        GraphicsBuffer m_activePositionBuffer;
        GraphicsBuffer m_activeRotationBuffer;

        // The buffers the sort and draw actually read — the rest-pose ones unless a skinning pass
        // has overridden them via SetExternalBuffers. GsplatCompositor gathers from these.
        public GraphicsBuffer ActivePositionBuffer => m_activePositionBuffer;
        public GraphicsBuffer ActiveRotationBuffer => m_activeRotationBuffer;

        /// <summary>
        /// Per-object draw parameters, mirrored out of the MaterialPropertyBlock so that
        /// GsplatCompositor can apply them in its gather pass instead. Written by Render;
        /// read during the render pass, by which point every renderer's Update has run.
        /// </summary>
        public struct DrawState
        {
            public int ShDegree;
            public bool GammaToLinear;
        }

        public DrawState State;

        // Optional clamp applied at draw time. Used by GsplatSkinningBinding (Phase 4) to force
        // shDegree=0 while skinning is active, because rotating SH coefficients alongside Gaussian
        // rotation is non-trivial and deferred. Set to null to restore the renderer's own SHDegree.
        public int? ShDegreeOverride { get; set; }
        public bool Valid =>
            PositionBuffer != null &&
            ScaleBuffer != null &&
            RotationBuffer != null &&
            ColorBuffer != null &&
            (SHBands == 0 || SHBuffer != null);

        static readonly int k_orderBuffer = Shader.PropertyToID("_OrderBuffer");
        static readonly int k_positionBuffer = Shader.PropertyToID("_PositionBuffer");
        static readonly int k_scaleBuffer = Shader.PropertyToID("_ScaleBuffer");
        static readonly int k_rotationBuffer = Shader.PropertyToID("_RotationBuffer");
        static readonly int k_colorBuffer = Shader.PropertyToID("_ColorBuffer");
        static readonly int k_shBuffer = Shader.PropertyToID("_SHBuffer");
        static readonly int k_matrixM = Shader.PropertyToID("_MATRIX_M");
        static readonly int k_splatInstanceSize = Shader.PropertyToID("_SplatInstanceSize");
        static readonly int k_splatCount = Shader.PropertyToID("_SplatCount");
        static readonly int k_gammaToLinear = Shader.PropertyToID("_GammaToLinear");
        static readonly int k_shDegree = Shader.PropertyToID("_SHDegree");

        public GsplatRendererImpl(uint splatCount, byte shBands)
        {
            SplatCount = splatCount;
            SHBands = shBands;
            CreateResources(splatCount);
            CreatePropertyBlock();
        }

        public void RecreateResources(uint splatCount, byte shBands)
        {
            if (SplatCount == splatCount && SHBands == shBands)
                return;
            Dispose();
            SplatCount = splatCount;
            SHBands = shBands;
            CreateResources(splatCount);
            CreatePropertyBlock();
        }

        void CreateResources(uint splatCount)
        {
            PositionBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, (int)splatCount,
                System.Runtime.InteropServices.Marshal.SizeOf(typeof(Vector3)));
            ScaleBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, (int)splatCount,
                System.Runtime.InteropServices.Marshal.SizeOf(typeof(Vector3)));
            RotationBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, (int)splatCount,
                System.Runtime.InteropServices.Marshal.SizeOf(typeof(Vector4)));
            ColorBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, (int)splatCount,
                System.Runtime.InteropServices.Marshal.SizeOf(typeof(Vector4)));
            if (SHBands > 0)
                SHBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured,
                    GsplatUtils.SHBandsToCoefficientCount(SHBands) * (int)splatCount,
                    System.Runtime.InteropServices.Marshal.SizeOf(typeof(Vector3)));
            OrderBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, (int)splatCount, sizeof(uint));

            m_activePositionBuffer = PositionBuffer;
            m_activeRotationBuffer = RotationBuffer;
            SorterResource = GsplatSorter.Instance.CreateSorterResource(splatCount, m_activePositionBuffer, OrderBuffer);
        }

        void CreatePropertyBlock()
        {
            m_propertyBlock ??= new MaterialPropertyBlock();
            m_propertyBlock.SetBuffer(k_orderBuffer, OrderBuffer);
            m_propertyBlock.SetBuffer(k_positionBuffer, m_activePositionBuffer);
            m_propertyBlock.SetBuffer(k_scaleBuffer, ScaleBuffer);
            m_propertyBlock.SetBuffer(k_rotationBuffer, m_activeRotationBuffer);
            m_propertyBlock.SetBuffer(k_colorBuffer, ColorBuffer);
            if (SHBands > 0)
                m_propertyBlock.SetBuffer(k_shBuffer, SHBuffer);
        }

        // Override the buffers the sort + draw read from, without disturbing the rest-pose buffers.
        // Pass null to restore the internal (rest) buffer. Caller owns the lifetime of any external buffer
        // and must call this again (with null or a new buffer) before disposing it.
        // The external buffer's element count must equal SplatCount.
        public void SetExternalBuffers(GraphicsBuffer externalPosition, GraphicsBuffer externalRotation)
        {
            var newPos = externalPosition != null ? externalPosition : PositionBuffer;
            var newRot = externalRotation != null ? externalRotation : RotationBuffer;

            if (externalPosition != null && externalPosition.count != (int)SplatCount)
                throw new System.ArgumentException(
                    $"externalPosition.count ({externalPosition.count}) must equal SplatCount ({SplatCount})");
            if (externalRotation != null && externalRotation.count != (int)SplatCount)
                throw new System.ArgumentException(
                    $"externalRotation.count ({externalRotation.count}) must equal SplatCount ({SplatCount})");

            if (newPos != m_activePositionBuffer)
            {
                m_activePositionBuffer = newPos;
                m_propertyBlock?.SetBuffer(k_positionBuffer, m_activePositionBuffer);
                SorterResource?.Dispose();
                SorterResource = GsplatSorter.Instance.CreateSorterResource(SplatCount, m_activePositionBuffer, OrderBuffer);
            }

            if (newRot != m_activeRotationBuffer)
            {
                m_activeRotationBuffer = newRot;
                m_propertyBlock?.SetBuffer(k_rotationBuffer, m_activeRotationBuffer);
            }
        }

        public void Dispose()
        {
            PositionBuffer?.Dispose();
            ScaleBuffer?.Dispose();
            RotationBuffer?.Dispose();
            ColorBuffer?.Dispose();
            SHBuffer?.Dispose();
            OrderBuffer?.Dispose();
            SorterResource?.Dispose();

            PositionBuffer = null;
            ScaleBuffer = null;
            RotationBuffer = null;
            ColorBuffer = null;
            SHBuffer = null;
            OrderBuffer = null;
            m_activePositionBuffer = null;
            m_activeRotationBuffer = null;
        }
        /// <summary>
        /// Render the splats.
        /// </summary>
        /// <param name="splatCount">It can be less than or equal to the SplatCount property.</param> 
        /// <param name="transform">Object transform.</param>
        /// <param name="localBounds">Bounding box in object space.</param>
        /// <param name="layer">Layer used for rendering.</param>
        /// <param name="gammaToLinear">Covert color space from Gamma to Linear.</param>
        /// <param name="shDegree">Order of SH coefficients used for rendering. The final value is capped by the SHBands property.</param>
        /// <param name="owner">The registered renderer this impl belongs to. Required for unified
        /// cross-object sorting; when null this impl always takes the per-object path.</param>
        public void Render(uint splatCount, Transform transform, Bounds localBounds, int layer,
            bool gammaToLinear = false, int shDegree = 3, IGsplat owner = null)
        {
            if (!Valid || !GsplatSettings.Instance.Valid || !GsplatSorter.Instance.Valid)
                return;

            int effectiveShDegreeCached = ShDegreeOverride ?? shDegree;
            State.ShDegree = effectiveShDegreeCached;
            State.GammaToLinear = gammaToLinear;

            // Unified cross-object sorting draws every renderer in one call from shared buffers, so
            // this object contributes its state and lets the compositor issue the draw.
            if (owner != null && GsplatSettings.Instance.CompositeSort && GsplatCompositor.Instance.Valid)
            {
                if (splatCount < SplatCount)
                    GsplatCompositor.Instance.WarnPartialCountOnce(splatCount, SplatCount);
                GsplatCompositor.Instance.SubmitFrame(owner);
                return;
            }

            m_propertyBlock.SetInteger(k_splatCount, (int)splatCount);
            m_propertyBlock.SetInteger(k_gammaToLinear, gammaToLinear ? 1 : 0);
            m_propertyBlock.SetInteger(k_splatInstanceSize, (int)GsplatSettings.Instance.SplatInstanceSize);
            m_propertyBlock.SetInteger(k_shDegree, effectiveShDegreeCached);
            m_propertyBlock.SetMatrix(k_matrixM, transform.localToWorldMatrix);

            var rp = new RenderParams(GsplatSettings.Instance.Materials[SHBands])
            {
                worldBounds = GsplatUtils.CalcWorldBounds(localBounds, transform),
                matProps = m_propertyBlock,
                layer = layer
            };

            Graphics.RenderMeshPrimitives(rp, GsplatSettings.Instance.Mesh, 0,
                Mathf.CeilToInt(splatCount / (float)GsplatSettings.Instance.SplatInstanceSize));
        }
    }
}