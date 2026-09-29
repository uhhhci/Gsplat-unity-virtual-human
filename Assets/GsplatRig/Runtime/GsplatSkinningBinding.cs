// SPDX-License-Identifier: MIT

using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

namespace Gsplat.Rig
{
    // Phase 4 runtime skinning binding. Sits on the same GameObject as a GsplatRenderer.
    // Owns GPU buffers for:
    //   - the static blob data (proxy vertices, weights padded to 4 influences, triangles,
    //     per-Gaussian binding)
    //   - the per-frame bone matrices (proxy-mesh-local space)
    //   - the two override outputs (deformed positions float3, deformed rotations float4 wxyz)
    //
    // Stage A note: bone matrices default to identity, which (with normal weights summing to 1)
    // reproduces the rest pose verbatim through both kernels. The visual exit criterion is
    // "render is identical to the rest-pose render once SetExternalBuffers is called." Stage C
    // replaces the identity matrices with Animator-driven ones.
    [ExecuteAlways]
    [RequireComponent(typeof(Gsplat.GsplatRenderer))]
    public class GsplatSkinningBinding : MonoBehaviour, IGsplatSkinningDispatcher
    {
        // IGsplatSkinningDispatcher — lets the URP feature drive this binding alongside the
        // direct per-splat binding without knowing which kind it is.
        public bool IsActiveAndEnabled => isActiveAndEnabled;

        // Phase 6 — proxy-vertex skinning algorithm.
        //   LBS : position-only linear blend skinning (Phase 4 default). Cheap, fast, and the
        //         classic "candy wrapper" collapse at twisting joints (elbows, shoulders, hips).
        //   DQS : dual quaternion skinning (Kavan et al. 2008, approximate DLB). Preserves
        //         volume across twists; can introduce mild bulging on long straight bones.
        // Toggles the DQS_ENABLED keyword on the compute shader. The keyword is set on the
        // ComputeShader object (global, not per-dispatch), so all bindings using the same
        // .compute share a mode. In a future multi-rig scene needing per-rig modes, clone
        // the ComputeShader per binding.
        public enum SkinningMode
        {
            LBS = 0,
            DQS = 1,
        }

        public RiggedGsplatAsset RiggedAsset;

        [Tooltip("Toggle off to fall back to the renderer's rest-pose buffers (Phase 1 path).")]
        public bool SkinningEnabled = true;

        [Tooltip("Phase 6 — Proxy-vertex skinning algorithm. LBS (default) is faster and " +
                 "Phase-4-tested. DQS reduces candy-wrapper collapse at twisting joints " +
                 "(elbows/shoulders/hips) at the cost of mild bulging on long straight bones.")]
        public SkinningMode Mode = SkinningMode.LBS;

        [Tooltip("Stage A debug: feed identity bone matrices instead of the Animator. With this on, " +
                 "the visual result must match the rest-pose render. Turn off in Stage C once " +
                 "SkeletonRoot is assigned.")]
        public bool ForceIdentityBones = true;

        [Tooltip("Top-level GameObject from instantiating the Mixamo FBX (the one carrying the " +
                 "Animator). The binding walks its descendants to match RigProxyAsset.BoneNames to " +
                 "live Transforms. SkeletonRoot's local frame must match the proxy mesh's local " +
                 "frame, which is automatic when you assign the freshly-instantiated FBX root.")]
        public Transform SkeletonRoot;

        [Tooltip("If a GsplatSkinningURPFeature is added to the active URP renderer, set this to " +
                 "false so the URP feature is the sole dispatcher (proper GPU-barrier ordering " +
                 "before the gsplat sort). Leave true while testing without the feature added.")]
        public bool DispatchInLateUpdate = true;

        [Tooltip("Force SH degree to 0 while skinning is active. ON is the conservative choice " +
                 "(no incorrect directional lighting under motion) but strips all baked SH lighting " +
                 "and usually looks ambient-only / dark. OFF keeps full SH but the directional " +
                 "component is frozen to rest pose — close to correct for small motions, visibly " +
                 "wrong for wide swings. Real fix (rotated SH) is deferred past the MVP.")]
        public bool ClampSHDegreeToZero = false;

        [Tooltip("Compute shader at Assets/GsplatRig/Runtime/Shaders/GsplatSkinning.compute. " +
                 "If null, the component tries Resources.Load(\"GsplatSkinning\") as a fallback.")]
        public ComputeShader SkinningCompute;

        [Header("Facial expression")]
        [Tooltip("Source of the per-frame expression coefficients. Leave empty to auto-find a " +
                 "SmplxPoseDriver on or under SkeletonRoot.\n\n" +
                 "Jaw and gaze are ordinary joints and need nothing here — they arrive through " +
                 "the bone matrices like every other joint. Only the blendshape coefficients " +
                 "come down this path.")]
        public SmplxPoseDriver ExpressionSource;

        [Tooltip("Apply the RigProxyAsset's expression blendshape basis. No effect when the rig " +
                 "proxy carries no basis (Mixamo rigs, and SMPL-X rigs exported with " +
                 "--expression-count 0).")]
        public bool ExpressionEnabled = true;

        // ----- GPU buffers (static) -----
        GraphicsBuffer m_restVerts;       // float3 [vertexCount]
        GraphicsBuffer m_boneIndices4;    // uint   [vertexCount * 4]
        GraphicsBuffer m_boneWeights4;    // float  [vertexCount * 4]
        GraphicsBuffer m_triangles;       // uint   [triangleIndexCount]
        GraphicsBuffer m_gTriIndex;       // uint   [gaussianCount]
        GraphicsBuffer m_gBary;           // float2 [gaussianCount]
        GraphicsBuffer m_gNormalOffset;   // float  [gaussianCount]
        GraphicsBuffer m_gRestLocalRot;   // float4 [gaussianCount] (xyzw)

        // ----- GPU buffers (facial expression) -----
        // Always allocated, even for a rig with no basis: the EXPRESSION_ENABLED keyword is set
        // on the shared ComputeShader object (global, like DQS), so a scene mixing rigs with and
        // without a basis would otherwise leave the basis-less ones reading unbound buffers.
        // With an all -1 slot map bound, the keyword being on is simply a no-op for them.
        GraphicsBuffer m_exprVertSlot;    // int    [vertexCount], -1 = untouched by expression
        GraphicsBuffer m_exprOffsets;     // float3 [movingVerts * componentCount]
        GraphicsBuffer m_exprCoeffs;      // float  [componentCount]
        int m_exprComponentCount;
        float[] m_exprCoeffScratch;
        SmplxPoseDriver m_resolvedExprSource;
        Transform m_exprSourceRoot;       // SkeletonRoot the auto-find last ran against

        // Once any binding in the scene needs expression, the keyword stays on. Harmless for the
        // others (their slot maps are all -1) and it removes the last-writer-wins race that
        // per-binding toggling of a global keyword would otherwise create.
        static bool s_expressionKeywordLatched;

        // ----- GPU buffers (per-frame / outputs) -----
        GraphicsBuffer m_boneMatrices;    // float4x4 [boneCount]
        GraphicsBuffer m_deformedVerts;   // float3   [vertexCount]
        public GraphicsBuffer DeformedPositions { get; private set; }   // float3 [gaussianCount]
        public GraphicsBuffer DeformedRotations { get; private set; }   // float4 [gaussianCount] (wxyz)

        Gsplat.GsplatRenderer m_renderer;

        // Cached sizes/state so we can detect changes to the assigned asset without re-allocating
        // every frame.
        int m_vertexCount;
        int m_triangleIndexCount;
        int m_gaussianCount;
        int m_boneCount;
        RiggedGsplatAsset m_loadedAsset;
        TextAsset m_loadedRiggedBlob;
        TextAsset m_loadedProxyBlob;

        Matrix4x4 m_proxyToScan = Matrix4x4.identity;
        Matrix4x4[] m_boneMatricesScratch;

        // CPU-side data needed each frame to build bone matrices in proxy-mesh-local space.
        // Cached on load: bindPoses + bone-name -> live Transform lookup.
        Matrix4x4[] m_bindPoses;
        string[]    m_boneNames;
        Transform[] m_boneTransforms;
        Transform   m_lastSkeletonRoot;
        bool        m_boneMapWarned;

        int m_kProxy;
        int m_kGauss;
        bool m_kernelsResolved;
        SkinningMode? m_lastAppliedMode;   // null = keyword state unknown, force re-apply

        const string k_DqsKeyword = "DQS_ENABLED";
        const string k_ExpressionKeyword = "EXPRESSION_ENABLED";

        // Shader property IDs.
        static readonly int k_RestVertices    = Shader.PropertyToID("_RestVertices");
        static readonly int k_BoneIndices4    = Shader.PropertyToID("_BoneIndices4");
        static readonly int k_BoneWeights4    = Shader.PropertyToID("_BoneWeights4");
        static readonly int k_BoneMatrices    = Shader.PropertyToID("_BoneMatrices");
        static readonly int k_DeformedVerts   = Shader.PropertyToID("_DeformedVerts");
        static readonly int k_VertexCount     = Shader.PropertyToID("_VertexCount");

        static readonly int k_ExprVertSlot    = Shader.PropertyToID("_ExprVertSlot");
        static readonly int k_ExprOffsets     = Shader.PropertyToID("_ExprOffsets");
        static readonly int k_ExprCoeffs      = Shader.PropertyToID("_ExprCoeffs");
        static readonly int k_ExprComponentCount = Shader.PropertyToID("_ExprComponentCount");

        static readonly int k_Triangles       = Shader.PropertyToID("_Triangles");
        static readonly int k_GTriIndex       = Shader.PropertyToID("_GTriIndex");
        static readonly int k_GBary           = Shader.PropertyToID("_GBary");
        static readonly int k_GNormalOffset   = Shader.PropertyToID("_GNormalOffset");
        static readonly int k_GRestLocalRot   = Shader.PropertyToID("_GRestLocalRot");
        static readonly int k_DeformedVertsIn = Shader.PropertyToID("_DeformedVertsIn");
        static readonly int k_DeformedPositions = Shader.PropertyToID("_DeformedPositions");
        static readonly int k_DeformedRotations = Shader.PropertyToID("_DeformedRotations");
        static readonly int k_GaussianCount   = Shader.PropertyToID("_GaussianCount");
        static readonly int k_ProxyToScan     = Shader.PropertyToID("_ProxyToScan");
        static readonly int k_ProxyToScanRot  = Shader.PropertyToID("_ProxyToScanRot");

        void OnEnable()
        {
            m_renderer = GetComponent<Gsplat.GsplatRenderer>();
            GsplatSkinningRegistry.Register(this);
            ReloadIfNeeded();
        }

        void OnDisable()
        {
            GsplatSkinningRegistry.Unregister(this);
            // Fall back to rest pose.
            if (m_renderer != null && m_renderer.Impl != null)
            {
                m_renderer.Impl.SetExternalBuffers(null, null);
                m_renderer.Impl.ShDegreeOverride = null;
            }
            ReleaseAll();
        }

        void LateUpdate()
        {
            if (m_renderer == null) m_renderer = GetComponent<Gsplat.GsplatRenderer>();
            if (m_renderer == null || m_renderer.Impl == null) return;

            if (!SkinningEnabled || RiggedAsset == null)
            {
                m_renderer.Impl.SetExternalBuffers(null, null);
                m_renderer.Impl.ShDegreeOverride = null;
                return;
            }

            if (!ReloadIfNeeded()) return;
            if (!ResolveKernels()) return;
            ApplySkinningModeIfChanged();
            ApplyExpressionKeywordIfNeeded();

            // Bone matrices are updated CPU-side and uploaded to the GPU buffer here every frame.
            // Both the LateUpdate dispatch path and the URP feature path read from the same buffer.
            UpdateBoneMatrices();
            UpdateExpressionCoefficients();

            if (DispatchInLateUpdate)
                DispatchImmediate();

            // Point the renderer at the deformed buffers (Phase 1 plumbing). Cheap when the buffer
            // references don't change.
            m_renderer.Impl.SetExternalBuffers(DeformedPositions, DeformedRotations);

            // SH handling under skinning. The "correct" answer is to rotate SH coefficients per
            // Gaussian (deferred — non-trivial). Two pragmatic settings:
            //   ClampSHDegreeToZero=true  → strip view-dependent SH; safe but often looks dark/flat
            //                                because 3DGS scans bake substantial lighting into SH.
            //   ClampSHDegreeToZero=false → keep full SH; directional shading is "frozen" to rest
            //                                pose, close to correct for small motions.
            m_renderer.Impl.ShDegreeOverride = ClampSHDegreeToZero ? (int?)0 : null;
        }

        // Called by GsplatSkinningURPFeature (Stage B) at RenderPassEvent.BeforeRendering. The
        // CommandBuffer dispatch path lets us insert a GraphicsFence before the gsplat sort, so the
        // sort reads from the deformed buffers only after this pass's writes complete.
        public bool ReadyForDispatch =>
            SkinningEnabled
            && RiggedAsset != null
            && m_kernelsResolved
            && m_restVerts != null
            && DeformedPositions != null
            && DeformedRotations != null;

        public void DispatchOnCommandBuffer(CommandBuffer cmd)
        {
            if (!ReadyForDispatch) return;
            ApplyExpressionKeywordIfNeeded();
            // Keyword state is per-ComputeShader (global), not per-CommandBuffer, so flipping it
            // here is fine even when the URP feature is the sole dispatcher. The mode change is
            // cheap (no-op when unchanged) thanks to m_lastAppliedMode caching.
            ApplySkinningModeIfChanged();
            EncodeDispatch(cmd);
        }

        bool ResolveKernels()
        {
            if (m_kernelsResolved) return true;
            if (SkinningCompute == null)
            {
                // Fallback: convenience if the user copies the .compute into a Resources folder.
                SkinningCompute = Resources.Load<ComputeShader>("GsplatSkinning");
            }
#if UNITY_EDITOR
            if (SkinningCompute == null)
            {
                // Editor-only convenience: auto-resolve the .compute by its known path so the user
                // doesn't have to drag it into the inspector. Build path falls through to the error.
                SkinningCompute = UnityEditor.AssetDatabase.LoadAssetAtPath<ComputeShader>(
                    "Assets/GsplatRig/Runtime/Shaders/GsplatSkinning.compute");
            }
#endif
            if (SkinningCompute == null)
            {
                Debug.LogError("[GsplatSkinningBinding] SkinningCompute is null. Assign " +
                    "Assets/GsplatRig/Runtime/Shaders/GsplatSkinning.compute on the component.", this);
                return false;
            }
            m_kProxy = SkinningCompute.FindKernel("DeformProxyVertices");
            m_kGauss = SkinningCompute.FindKernel("DeformGaussians");
            m_kernelsResolved = true;
            // Force a keyword re-apply on next dispatch — the ComputeShader may have been
            // re-imported (keyword state reset) since we last touched it.
            m_lastAppliedMode = null;
            return true;
        }

        void ApplySkinningModeIfChanged()
        {
            if (SkinningCompute == null) return;
            if (m_lastAppliedMode.HasValue && m_lastAppliedMode.Value == Mode) return;

            if (Mode == SkinningMode.DQS)
                SkinningCompute.EnableKeyword(k_DqsKeyword);
            else
                SkinningCompute.DisableKeyword(k_DqsKeyword);
            m_lastAppliedMode = Mode;
        }

        bool ReloadIfNeeded()
        {
            if (RiggedAsset == null) { ReleaseAll(); return false; }
            if (RiggedAsset.RigProxy == null)
            {
                Debug.LogError($"[GsplatSkinningBinding] RiggedAsset {RiggedAsset.name} has no RigProxy.", this);
                return false;
            }

            bool same = m_loadedAsset == RiggedAsset
                && m_loadedRiggedBlob == RiggedAsset.DataBlob
                && m_loadedProxyBlob == RiggedAsset.RigProxy.DataBlob;
            if (same && m_restVerts != null) return true;

            ReleaseAll();
            if (!RiggedAsset.TryLoad(out var rig))
            {
                Debug.LogError($"[GsplatSkinningBinding] Failed to load RiggedGsplat blob from {RiggedAsset.name}.", this);
                return false;
            }
            if (!RiggedAsset.RigProxy.TryLoad(out var proxy))
            {
                Debug.LogError($"[GsplatSkinningBinding] Failed to load RigProxy blob from {RiggedAsset.RigProxy.name}.", this);
                return false;
            }

            uint splatCount = m_renderer != null && m_renderer.GsplatAsset != null
                ? m_renderer.GsplatAsset.SplatCount : 0;
            if (splatCount == 0)
            {
                Debug.LogError("[GsplatSkinningBinding] GsplatRenderer has no GsplatAsset assigned.", this);
                return false;
            }
            if (splatCount != rig.TriIndex.Length)
            {
                Debug.LogError(
                    $"[GsplatSkinningBinding] GsplatRenderer splatCount={splatCount} does not match " +
                    $"RiggedGsplat gaussianCount={rig.TriIndex.Length}. Re-bake or assign the " +
                    $"matching GsplatAsset to the renderer.", this);
                return false;
            }

            UploadStaticBuffers(rig, proxy);

            m_proxyToScan = RiggedAsset.ProxyToScanTransform;
            m_bindPoses = proxy.BindPoses;
            m_boneNames = RiggedAsset.RigProxy.BoneNames;
            m_boneTransforms = null;       // rebuilt lazily when SkeletonRoot is set
            m_lastSkeletonRoot = null;
            m_boneMapWarned = false;

            m_loadedAsset = RiggedAsset;
            m_loadedRiggedBlob = RiggedAsset.DataBlob;
            m_loadedProxyBlob = RiggedAsset.RigProxy.DataBlob;
            return true;
        }

        void UploadStaticBuffers(RiggedGsplatBlob.Data rig, RigProxyBlob.Data proxy)
        {
            m_vertexCount = proxy.Vertices.Length;
            m_triangleIndexCount = proxy.Triangles.Length;
            m_gaussianCount = rig.TriIndex.Length;
            m_boneCount = proxy.BindPoses.Length;

            // ----- Proxy vertices -----
            m_restVerts = new GraphicsBuffer(GraphicsBuffer.Target.Structured, m_vertexCount,
                sizeof(float) * 3);
            m_restVerts.SetData(proxy.Vertices);

            // ----- Pad weights to fixed 4 per vertex -----
            var idx4 = new uint[m_vertexCount * 4];
            var w4 = new float[m_vertexCount * 4];
            int cursor = 0;
            for (int v = 0; v < m_vertexCount; v++)
            {
                int bpv = proxy.BonesPerVertex[v];
                int b = v * 4;
                for (int k = 0; k < 4; k++)
                {
                    if (k < bpv)
                    {
                        var bw = proxy.Weights[cursor + k];
                        idx4[b + k] = (uint)Mathf.Max(0, bw.boneIndex);
                        w4[b + k]   = bw.weight;
                    }
                    else
                    {
                        idx4[b + k] = 0;
                        w4[b + k]   = 0f;
                    }
                }
                cursor += bpv;
            }
            m_boneIndices4 = new GraphicsBuffer(GraphicsBuffer.Target.Structured, m_vertexCount * 4, sizeof(uint));
            m_boneIndices4.SetData(idx4);
            m_boneWeights4 = new GraphicsBuffer(GraphicsBuffer.Target.Structured, m_vertexCount * 4, sizeof(float));
            m_boneWeights4.SetData(w4);

            // ----- Triangles (cast int[] -> uint[]) -----
            var triU = new uint[m_triangleIndexCount];
            for (int i = 0; i < m_triangleIndexCount; i++)
                triU[i] = (uint)Mathf.Max(0, proxy.Triangles[i]);
            m_triangles = new GraphicsBuffer(GraphicsBuffer.Target.Structured, m_triangleIndexCount, sizeof(uint));
            m_triangles.SetData(triU);

            // ----- Per-Gaussian binding -----
            m_gTriIndex = new GraphicsBuffer(GraphicsBuffer.Target.Structured, m_gaussianCount, sizeof(uint));
            m_gTriIndex.SetData(rig.TriIndex);

            m_gBary = new GraphicsBuffer(GraphicsBuffer.Target.Structured, m_gaussianCount, sizeof(float) * 2);
            m_gBary.SetData(rig.Bary);

            m_gNormalOffset = new GraphicsBuffer(GraphicsBuffer.Target.Structured, m_gaussianCount, sizeof(float));
            m_gNormalOffset.SetData(rig.NormalOffset);

            // restLocalRot uploaded as xyzw (Unity Quaternion field order), per the kernel header.
            var rxyzw = new Vector4[m_gaussianCount];
            for (int i = 0; i < m_gaussianCount; i++)
            {
                var q = rig.RestLocalRot[i];
                rxyzw[i] = new Vector4(q.x, q.y, q.z, q.w);
            }
            m_gRestLocalRot = new GraphicsBuffer(GraphicsBuffer.Target.Structured, m_gaussianCount, sizeof(float) * 4);
            m_gRestLocalRot.SetData(rxyzw);

            // ----- Outputs (per-frame writeable) -----
            m_deformedVerts = new GraphicsBuffer(GraphicsBuffer.Target.Structured, m_vertexCount,
                sizeof(float) * 3);
            DeformedPositions = new GraphicsBuffer(GraphicsBuffer.Target.Structured, m_gaussianCount,
                sizeof(float) * 3);
            DeformedRotations = new GraphicsBuffer(GraphicsBuffer.Target.Structured, m_gaussianCount,
                sizeof(float) * 4);

            // ----- Bone matrices -----
            m_boneMatrices = new GraphicsBuffer(GraphicsBuffer.Target.Structured, m_boneCount,
                sizeof(float) * 16);
            m_boneMatricesScratch = new Matrix4x4[m_boneCount];
            for (int i = 0; i < m_boneCount; i++) m_boneMatricesScratch[i] = Matrix4x4.identity;
            m_boneMatrices.SetData(m_boneMatricesScratch);

            UploadExpressionBasis(proxy);
        }

        // Expands the blob's sparse basis into (a) a dense vertex -> slot map the kernel can read
        // with one coherent load, and (b) the offsets, kept sparse. For SMPL-X that is a 10475-int
        // map (42 KB) plus 970 * N * 12 bytes of offsets — 114 KB at the default 10 components,
        // against 12.6 MB for a dense 100-component basis.
        void UploadExpressionBasis(RigProxyBlob.Data proxy)
        {
            int n = proxy.ExpressionComponentCount;
            var idx = proxy.ExpressionVertIndices;
            var off = proxy.ExpressionOffsets;
            bool has = n > 0 && idx != null && idx.Length > 0 && off != null
                       && off.Length == idx.Length * n;

            m_exprComponentCount = has ? n : 0;

            var slots = new int[m_vertexCount];
            for (int i = 0; i < m_vertexCount; i++) slots[i] = -1;
            if (has)
            {
                for (int s = 0; s < idx.Length; s++)
                {
                    int v = idx[s];
                    if (v >= 0 && v < m_vertexCount) slots[v] = s;
                }
            }
            m_exprVertSlot = new GraphicsBuffer(GraphicsBuffer.Target.Structured, m_vertexCount, sizeof(int));
            m_exprVertSlot.SetData(slots);

            // A GraphicsBuffer must have at least one element even when the rig has no basis;
            // nothing ever reads it, because every slot is -1.
            int offCount = has ? off.Length : 1;
            m_exprOffsets = new GraphicsBuffer(GraphicsBuffer.Target.Structured, offCount, sizeof(float) * 3);
            m_exprOffsets.SetData(has ? off : new Vector3[1]);

            int coeffCount = Mathf.Max(1, m_exprComponentCount);
            m_exprCoeffScratch = new float[coeffCount];
            m_exprCoeffs = new GraphicsBuffer(GraphicsBuffer.Target.Structured, coeffCount, sizeof(float));
            m_exprCoeffs.SetData(m_exprCoeffScratch);
        }

        // True when this binding has a basis AND a source of coefficients. Drives the keyword.
        bool ExpressionActive => ExpressionEnabled && m_exprComponentCount > 0;

        void UpdateExpressionCoefficients()
        {
            if (m_exprComponentCount == 0 || m_exprCoeffs == null) return;

            // Runs even when expression is switched off, so that toggling ExpressionEnabled off
            // relaxes the face back to rest instead of freezing it at the last frame's shape.
            if (!ExpressionEnabled)
            {
                bool wasNonZero = false;
                for (int k = 0; k < m_exprComponentCount; k++)
                    if (m_exprCoeffScratch[k] != 0f) { m_exprCoeffScratch[k] = 0f; wasNonZero = true; }
                if (wasNonZero) m_exprCoeffs.SetData(m_exprCoeffScratch);
                return;
            }

            // SmplxPoseDriver runs at execution order -50, so by the time this binding's
            // LateUpdate runs the coefficients are already this frame's.
            if (ExpressionSource != null) m_resolvedExprSource = ExpressionSource;
            else if (m_resolvedExprSource == null || m_exprSourceRoot != SkeletonRoot)
            {
                m_exprSourceRoot = SkeletonRoot;
                m_resolvedExprSource = SkeletonRoot != null
                    ? SkeletonRoot.GetComponentInChildren<SmplxPoseDriver>(includeInactive: true)
                    : GetComponentInChildren<SmplxPoseDriver>(includeInactive: true);
            }

            var psi = m_resolvedExprSource != null ? m_resolvedExprSource.ExpressionCoefficients : null;
            bool changed = false;
            for (int k = 0; k < m_exprComponentCount; k++)
            {
                // A clip carrying fewer components than the rig's basis drives the leading ones
                // and leaves the rest at zero, which is exactly right: the components are ordered
                // by decreasing energy, so a short clip is a truncation, not a mismatch.
                float v = (psi != null && k < psi.Length) ? psi[k] : 0f;
                if (m_exprCoeffScratch[k] != v) { m_exprCoeffScratch[k] = v; changed = true; }
            }
            if (changed) m_exprCoeffs.SetData(m_exprCoeffScratch);
        }

        void ApplyExpressionKeywordIfNeeded()
        {
            if (SkinningCompute == null || !ExpressionActive || s_expressionKeywordLatched) return;
            SkinningCompute.EnableKeyword(k_ExpressionKeyword);
            s_expressionKeywordLatched = true;
        }

        void UpdateBoneMatrices()
        {
            if (ForceIdentityBones || SkeletonRoot == null || m_bindPoses == null)
            {
                for (int i = 0; i < m_boneCount; i++) m_boneMatricesScratch[i] = Matrix4x4.identity;
                m_boneMatrices.SetData(m_boneMatricesScratch);
                return;
            }

            if (m_boneTransforms == null || SkeletonRoot != m_lastSkeletonRoot)
            {
                BuildBoneTransformMap();
                m_lastSkeletonRoot = SkeletonRoot;
            }

            // boneMatrix[i] maps a vertex in proxy-mesh-local (bind-pose) space to its deformed
            // position, also in proxy-mesh-local space — so the downstream ProxyToScan keeps
            // working as it did with identity bones. The skeleton root's worldToLocal lets the
            // user place the skeleton anywhere in the scene; the rig's interpretation of its own
            // local frame matches the proxy mesh's local frame because that's how the FBX was
            // imported.
            var rootInv = SkeletonRoot.worldToLocalMatrix;
            for (int i = 0; i < m_boneCount; i++)
            {
                var t = (m_boneTransforms != null && i < m_boneTransforms.Length) ? m_boneTransforms[i] : null;
                if (t == null) { m_boneMatricesScratch[i] = Matrix4x4.identity; continue; }
                m_boneMatricesScratch[i] = rootInv * t.localToWorldMatrix * m_bindPoses[i];
            }
            m_boneMatrices.SetData(m_boneMatricesScratch);
        }

        void BuildBoneTransformMap()
        {
            m_boneTransforms = new Transform[m_boneCount];
            if (SkeletonRoot == null || m_boneNames == null) return;

            // First-pass name -> Transform map under SkeletonRoot. If duplicate names exist,
            // the first encountered wins (Mixamo names are unique within a rig, so this is fine).
            var byName = new Dictionary<string, Transform>(StringComparer.Ordinal);
            CollectChildren(SkeletonRoot, byName);

            int missing = 0;
            for (int i = 0; i < m_boneCount; i++)
            {
                string name = (i < m_boneNames.Length) ? m_boneNames[i] : null;
                if (!string.IsNullOrEmpty(name) && byName.TryGetValue(name, out var t))
                    m_boneTransforms[i] = t;
                else
                    missing++;
            }
            if (missing > 0 && !m_boneMapWarned)
            {
                Debug.LogWarning(
                    $"[GsplatSkinningBinding] {missing}/{m_boneCount} bones from RigProxyAsset " +
                    $"could not be matched to Transforms under '{SkeletonRoot.name}'. Those bones " +
                    "will use identity matrices (rest pose). Check that SkeletonRoot points at an " +
                    "instance of the same Mixamo FBX the RigProxyAsset was baked from.", this);
                m_boneMapWarned = true;
            }
        }

        static void CollectChildren(Transform root, Dictionary<string, Transform> dict)
        {
            if (root == null) return;
            if (!dict.ContainsKey(root.name)) dict[root.name] = root;
            for (int i = 0; i < root.childCount; i++)
                CollectChildren(root.GetChild(i), dict);
        }

        void DispatchImmediate()
        {
            var rotV = ProxyToScanRotVector();
            int gxV = (m_vertexCount + 63) / 64;
            int gxG = (m_gaussianCount + 63) / 64;

            SkinningCompute.SetBuffer(m_kProxy, k_RestVertices,  m_restVerts);
            SkinningCompute.SetBuffer(m_kProxy, k_BoneIndices4,  m_boneIndices4);
            SkinningCompute.SetBuffer(m_kProxy, k_BoneWeights4,  m_boneWeights4);
            SkinningCompute.SetBuffer(m_kProxy, k_BoneMatrices,  m_boneMatrices);
            SkinningCompute.SetBuffer(m_kProxy, k_DeformedVerts, m_deformedVerts);
            SkinningCompute.SetInt(k_VertexCount, m_vertexCount);
            // Bound unconditionally: the keyword is global on the ComputeShader, so another
            // binding in the scene may have turned it on even when this rig has no basis.
            SkinningCompute.SetBuffer(m_kProxy, k_ExprVertSlot, m_exprVertSlot);
            SkinningCompute.SetBuffer(m_kProxy, k_ExprOffsets,  m_exprOffsets);
            SkinningCompute.SetBuffer(m_kProxy, k_ExprCoeffs,   m_exprCoeffs);
            SkinningCompute.SetInt(k_ExprComponentCount, m_exprComponentCount);
            SkinningCompute.Dispatch(m_kProxy, gxV, 1, 1);

            SkinningCompute.SetBuffer(m_kGauss, k_Triangles,         m_triangles);
            SkinningCompute.SetBuffer(m_kGauss, k_GTriIndex,         m_gTriIndex);
            SkinningCompute.SetBuffer(m_kGauss, k_GBary,             m_gBary);
            SkinningCompute.SetBuffer(m_kGauss, k_GNormalOffset,     m_gNormalOffset);
            SkinningCompute.SetBuffer(m_kGauss, k_GRestLocalRot,     m_gRestLocalRot);
            SkinningCompute.SetBuffer(m_kGauss, k_DeformedVertsIn,   m_deformedVerts);
            SkinningCompute.SetBuffer(m_kGauss, k_DeformedPositions, DeformedPositions);
            SkinningCompute.SetBuffer(m_kGauss, k_DeformedRotations, DeformedRotations);
            SkinningCompute.SetInt(k_GaussianCount, m_gaussianCount);
            SkinningCompute.SetMatrix(k_ProxyToScan, m_proxyToScan);
            SkinningCompute.SetVector(k_ProxyToScanRot, rotV);
            SkinningCompute.Dispatch(m_kGauss, gxG, 1, 1);
        }

        void EncodeDispatch(CommandBuffer cmd)
        {
            var rotV = ProxyToScanRotVector();
            int gxV = (m_vertexCount + 63) / 64;
            int gxG = (m_gaussianCount + 63) / 64;

            cmd.SetComputeBufferParam(SkinningCompute, m_kProxy, k_RestVertices,  m_restVerts);
            cmd.SetComputeBufferParam(SkinningCompute, m_kProxy, k_BoneIndices4,  m_boneIndices4);
            cmd.SetComputeBufferParam(SkinningCompute, m_kProxy, k_BoneWeights4,  m_boneWeights4);
            cmd.SetComputeBufferParam(SkinningCompute, m_kProxy, k_BoneMatrices,  m_boneMatrices);
            cmd.SetComputeBufferParam(SkinningCompute, m_kProxy, k_DeformedVerts, m_deformedVerts);
            cmd.SetComputeIntParam(SkinningCompute, k_VertexCount, m_vertexCount);
            cmd.SetComputeBufferParam(SkinningCompute, m_kProxy, k_ExprVertSlot, m_exprVertSlot);
            cmd.SetComputeBufferParam(SkinningCompute, m_kProxy, k_ExprOffsets,  m_exprOffsets);
            cmd.SetComputeBufferParam(SkinningCompute, m_kProxy, k_ExprCoeffs,   m_exprCoeffs);
            cmd.SetComputeIntParam(SkinningCompute, k_ExprComponentCount, m_exprComponentCount);
            cmd.DispatchCompute(SkinningCompute, m_kProxy, gxV, 1, 1);

            cmd.SetComputeBufferParam(SkinningCompute, m_kGauss, k_Triangles,         m_triangles);
            cmd.SetComputeBufferParam(SkinningCompute, m_kGauss, k_GTriIndex,         m_gTriIndex);
            cmd.SetComputeBufferParam(SkinningCompute, m_kGauss, k_GBary,             m_gBary);
            cmd.SetComputeBufferParam(SkinningCompute, m_kGauss, k_GNormalOffset,     m_gNormalOffset);
            cmd.SetComputeBufferParam(SkinningCompute, m_kGauss, k_GRestLocalRot,     m_gRestLocalRot);
            cmd.SetComputeBufferParam(SkinningCompute, m_kGauss, k_DeformedVertsIn,   m_deformedVerts);
            cmd.SetComputeBufferParam(SkinningCompute, m_kGauss, k_DeformedPositions, DeformedPositions);
            cmd.SetComputeBufferParam(SkinningCompute, m_kGauss, k_DeformedRotations, DeformedRotations);
            cmd.SetComputeIntParam(SkinningCompute, k_GaussianCount, m_gaussianCount);
            cmd.SetComputeMatrixParam(SkinningCompute, k_ProxyToScan, m_proxyToScan);
            cmd.SetComputeVectorParam(SkinningCompute, k_ProxyToScanRot, rotV);
            cmd.DispatchCompute(SkinningCompute, m_kGauss, gxG, 1, 1);
        }

        Vector4 ProxyToScanRotVector()
        {
            // ProxyToScan is rigid by construction (the baker computes it as R, t with det(R)==+1).
            var q = QuaternionFromMatrix(m_proxyToScan);
            return new Vector4(q.x, q.y, q.z, q.w);
        }

        static Quaternion QuaternionFromMatrix(Matrix4x4 m)
        {
            // Same convention as the Phase 3 baker's helper: build via LookRotation from the matrix
            // columns to dodge degenerate-trace surprises on clean rigid transforms.
            Vector3 forward = ((Vector3)m.GetColumn(2)).normalized;
            Vector3 up      = ((Vector3)m.GetColumn(1)).normalized;
            if (forward.sqrMagnitude < 1e-12f || up.sqrMagnitude < 1e-12f)
                return Quaternion.identity;
            return Quaternion.LookRotation(forward, up);
        }

        void ReleaseAll()
        {
            m_restVerts?.Dispose();       m_restVerts = null;
            m_boneIndices4?.Dispose();    m_boneIndices4 = null;
            m_boneWeights4?.Dispose();    m_boneWeights4 = null;
            m_triangles?.Dispose();       m_triangles = null;
            m_gTriIndex?.Dispose();       m_gTriIndex = null;
            m_gBary?.Dispose();           m_gBary = null;
            m_gNormalOffset?.Dispose();   m_gNormalOffset = null;
            m_gRestLocalRot?.Dispose();   m_gRestLocalRot = null;
            m_boneMatrices?.Dispose();    m_boneMatrices = null;
            m_deformedVerts?.Dispose();   m_deformedVerts = null;
            m_exprVertSlot?.Dispose();    m_exprVertSlot = null;
            m_exprOffsets?.Dispose();     m_exprOffsets = null;
            m_exprCoeffs?.Dispose();      m_exprCoeffs = null;
            m_exprComponentCount = 0;
            m_exprCoeffScratch = null;
            m_resolvedExprSource = null;
            m_exprSourceRoot = null;
            DeformedPositions?.Dispose(); DeformedPositions = null;
            DeformedRotations?.Dispose(); DeformedRotations = null;

            m_bindPoses = null;
            m_boneNames = null;
            m_boneTransforms = null;
            m_lastSkeletonRoot = null;
            m_boneMapWarned = false;

            m_loadedAsset = null;
            m_loadedRiggedBlob = null;
            m_loadedProxyBlob = null;
            m_lastAppliedMode = null;
        }
    }
}
