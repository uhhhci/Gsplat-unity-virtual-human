// SPDX-License-Identifier: MIT

using UnityEngine;

namespace Gsplat.Rig.Diagnostics
{
    // Visualises a RigProxyAsset in the Scene view via Gizmos. Drop on any GameObject
    // (the GameObject's transform defines world placement of the proxy).
    //
    // Use this after baking with MixamoFbxToRigProxy to confirm the blob round-tripped
    // correctly: you should see the proxy mesh wireframe and the skeleton hierarchy lines.
    [ExecuteAlways]
    public class RigProxyDebugViewer : MonoBehaviour
    {
        public RigProxyAsset Proxy;

        [Header("Display")]
        public bool DrawMeshWireframe = true;
        public bool DrawSkeleton = true;
        [Range(0f, 1f)] public float WireframeOpacity = 0.25f;
        public Color WireframeColor = new Color(0.4f, 0.7f, 1.0f, 1.0f);
        public Color SkeletonColor = new Color(1.0f, 0.5f, 0.1f, 1.0f);
        public float JointRadius = 0.015f;

        [ContextMenu("Print Diagnostics")]
        void PrintDiagnostics()
        {
            if (Proxy == null) { Debug.LogWarning("[RigProxyDebugViewer] No Proxy assigned."); return; }
            if (!Proxy.TryLoad(out var data))
            {
                Debug.LogError($"[RigProxyDebugViewer] {Proxy.name}: TryLoad returned false. " +
                               $"DataBlob={(Proxy.DataBlob == null ? "null" : Proxy.DataBlob.name)}, " +
                               $"bytes={(Proxy.DataBlob == null ? 0 : Proxy.DataBlob.bytes.Length)}");
                return;
            }
            var v = data.Vertices;
            var min = Vector3.positiveInfinity;
            var max = Vector3.negativeInfinity;
            for (int i = 0; i < v.Length; i++) { min = Vector3.Min(min, v[i]); max = Vector3.Max(max, v[i]); }
            var ext = max - min;

            // Bone 0 position in mesh-local space (inverse of bindpose 0).
            string bone0Info = "n/a";
            if (data.BindPoses != null && data.BindPoses.Length > 0)
            {
                var inv = data.BindPoses[0].inverse;
                var p = (Vector3)inv.GetColumn(3);
                bone0Info = $"name=\"{(Proxy.BoneNames != null && Proxy.BoneNames.Length > 0 ? Proxy.BoneNames[0] : "?")}\" pos={p}";
            }

            string avatarInfo = Proxy.HumanoidAvatar != null
                ? $"{Proxy.HumanoidAvatar.name} (isValid={Proxy.HumanoidAvatar.isValid}, isHuman={Proxy.HumanoidAvatar.isHuman})"
                : "<null>";

            Debug.Log(
                $"[RigProxyDebugViewer] {Proxy.name}\n" +
                $"  Source: {Proxy.Source}  SourceAssetPath: {Proxy.SourceAssetPath}\n" +
                $"  Counts: verts={Proxy.VertexCount}  tris={Proxy.TriangleCount}  bones={Proxy.BoneCount}  weightEntries={Proxy.WeightEntryCount}\n" +
                $"  Loaded blob arrays: verts={v.Length}  tris={data.Triangles.Length / 3}  bindposes={data.BindPoses?.Length ?? 0}  bonesPerVertex={data.BonesPerVertex?.Length ?? 0}\n" +
                $"  Vertex AABB in mesh-local space: min={min} max={max} extent={ext}  (if extent ~100s, mesh is in CM)\n" +
                $"  Bone[0]: {bone0Info}\n" +
                $"  HumanDescription human bones mapped: {Proxy.HumanDescription.human?.Length ?? 0}\n" +
                $"  HumanoidAvatar: {avatarInfo}",
                this);
        }

        RigProxyAsset m_cachedFor;
        TextAsset m_cachedBlobAsset;
        RigProxyBlob.Data m_data;
        bool m_dataValid;

        void OnValidate() => InvalidateCache();
        void OnEnable() => InvalidateCache();

        void InvalidateCache()
        {
            m_cachedFor = null;
            m_cachedBlobAsset = null;
            m_dataValid = false;
            m_data = default;
        }

        bool EnsureLoaded()
        {
            if (Proxy == null)
            {
                m_dataValid = false;
                return false;
            }
            if (m_cachedFor == Proxy && m_cachedBlobAsset == Proxy.DataBlob && m_dataValid)
                return true;

            m_dataValid = Proxy.TryLoad(out m_data);
            m_cachedFor = Proxy;
            m_cachedBlobAsset = Proxy.DataBlob;
            return m_dataValid;
        }

        void OnDrawGizmos()
        {
            if (!EnsureLoaded())
                return;

            var tr = transform;
            if (DrawMeshWireframe)
                DrawMeshGizmos(tr);
            if (DrawSkeleton)
                DrawSkeletonGizmos(tr);
        }

        void DrawMeshGizmos(Transform tr)
        {
            var verts = m_data.Vertices;
            var tris = m_data.Triangles;
            if (verts == null || tris == null) return;

            var c = WireframeColor;
            c.a *= WireframeOpacity;
            Gizmos.color = c;

            for (int i = 0; i + 2 < tris.Length; i += 3)
            {
                int i0 = tris[i], i1 = tris[i + 1], i2 = tris[i + 2];
                if (i0 < 0 || i1 < 0 || i2 < 0) continue;
                if (i0 >= verts.Length || i1 >= verts.Length || i2 >= verts.Length) continue;
                var p0 = tr.TransformPoint(verts[i0]);
                var p1 = tr.TransformPoint(verts[i1]);
                var p2 = tr.TransformPoint(verts[i2]);
                Gizmos.DrawLine(p0, p1);
                Gizmos.DrawLine(p1, p2);
                Gizmos.DrawLine(p2, p0);
            }
        }

        void DrawSkeletonGizmos(Transform tr)
        {
            var bindPoses = m_data.BindPoses;
            var parents = Proxy.ParentIndices;
            if (bindPoses == null || parents == null) return;
            if (parents.Length != bindPoses.Length) return;

            // bindPose[i] takes a vertex from mesh-local space to bone-local space at bind time;
            // its inverse therefore places the bone in mesh-local space at rest.
            Gizmos.color = SkeletonColor;
            var worldFromMesh = tr.localToWorldMatrix;

            for (int i = 0; i < bindPoses.Length; i++)
            {
                var boneLocalFromMesh = bindPoses[i];
                if (!TryInvertAffine(boneLocalFromMesh, out var meshFromBoneLocal))
                    continue;
                var bonePosMesh = (Vector3)meshFromBoneLocal.GetColumn(3);
                var bonePosWorld = worldFromMesh.MultiplyPoint3x4(bonePosMesh);
                Gizmos.DrawSphere(bonePosWorld, JointRadius);

                int p = parents[i];
                if (p < 0 || p >= bindPoses.Length) continue;
                if (!TryInvertAffine(bindPoses[p], out var meshFromParentLocal))
                    continue;
                var parentPosMesh = (Vector3)meshFromParentLocal.GetColumn(3);
                var parentPosWorld = worldFromMesh.MultiplyPoint3x4(parentPosMesh);
                Gizmos.DrawLine(bonePosWorld, parentPosWorld);
            }
        }

        static bool TryInvertAffine(Matrix4x4 m, out Matrix4x4 inv)
        {
            // Unity's Matrix4x4.inverse is fine for affine bind-pose matrices.
            inv = m.inverse;
            return inv.ValidTRS() || m.determinant != 0f;
        }
    }
}
