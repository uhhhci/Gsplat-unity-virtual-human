// SPDX-License-Identifier: MIT

using System;
using System.IO;
using UnityEngine;

namespace Gsplat.Rig
{
    // Source-agnostic rig proxy: mesh + skeleton + skinning weights + Mecanim Humanoid mapping.
    // Produced by ingestion importers (MixamoFbxToRigProxy, SmplxFitToRigProxy, ...).
    // Consumed by the rig baker that produces the per-Gaussian triangle binding.
    //
    // Big arrays live in an adjacent .bytes TextAsset blob, per the GsplatRig convention.
    // See [[rig-proxy-blob-format]] below for the on-disk layout.
    [CreateAssetMenu(fileName = "RigProxy", menuName = "GsplatRig/Rig Proxy Asset")]
    public class RigProxyAsset : ScriptableObject
    {
        public enum SourceKind
        {
            Unknown = 0,
            MixamoFbx = 1,
            SmplxFit = 2,
            BlenderRigify = 3,
            Manual = 4,
        }

        [Header("Provenance")]
        public SourceKind Source = SourceKind.Unknown;
        public string SourceAssetPath;

        [Header("Counts")]
        public int VertexCount;
        public int TriangleCount;
        public int BoneCount;
        public int WeightEntryCount;

        [Header("Skeleton (inline)")]
        public string[] BoneNames;
        public int[] ParentIndices;
        public HumanDescription HumanDescription;
        // The FBX importer's auto-generated Humanoid Avatar sub-asset. Required for Mecanim
        // retargeting at runtime (Phase 4); the Phase 3 triangle-bake does not read this.
        // Populated by MixamoFbxToRigProxy via AssetDatabase.LoadAllAssetsAtPath(fbx).OfType<Avatar>().
        public Avatar HumanoidAvatar;

        // Optional rigid proxy->scan transform supplied by the ingestion importer (the SMPL-X path
        // sets this so the proxy can be authored in a clean Y-up frame while the scan placement is
        // carried here). When present, the rig baker can use it directly instead of PCA/manual
        // alignment. Identity / HasProxyToScanHint=false for the Mixamo path (it aligns via PCA).
        [Header("Optional proxy->scan hint")]
        public bool HasProxyToScanHint;
        public Matrix4x4 ProxyToScanHint = Matrix4x4.identity;

        // Facial expression blendshape basis (SMPL-X path only). Expression is NOT a joint
        // rotation — it is a per-vertex offset applied BEFORE skinning:
        //     v_shaped = v_rest + sum_k psi_k * E_k[v]
        // so the Gaussian triangle binding needs no change whatsoever: the Gaussians follow
        // their host triangle's vertices, and this just moves those vertices.
        //
        // The basis is sparse — only ~970 of SMPL-X's 10475 vertices move more than 1 mm under
        // any component — so the blob stores vertex indices plus offsets for those alone. Zero
        // for the Mixamo path and for any SMPL-X rig exported with --expression-count 0.
        [Header("Facial expression basis")]
        public int ExpressionComponentCount;
        public int ExpressionVertCount;
        [Tooltip("Peak vertex displacement in metres for a unit coefficient. ~0.006 — expression " +
                 "is subtle shaping (lips, brows, cheeks); a wide-open mouth comes from the jaw joint.")]
        public float ExpressionMaxDisplacement;

        public bool HasExpressionBasis => ExpressionComponentCount > 0 && ExpressionVertCount > 0;

        [Header("Binary Blob")]
        public TextAsset DataBlob;

        public bool TryLoad(out RigProxyBlob.Data data)
        {
            if (DataBlob == null || DataBlob.bytes == null || DataBlob.bytes.Length == 0)
            {
                data = default;
                return false;
            }
            data = RigProxyBlob.Unpack(DataBlob.bytes);
            return true;
        }
    }

    public static class RigProxyBlob
    {
        // "GSRP" little-endian
        public const uint Magic = 0x50525347u;
        public const int Version = 2;
        // Version 1 blobs (everything baked before the face milestone) carry no expression
        // section and are still read verbatim.
        public const int MinSupportedVersion = 1;

        public struct Data
        {
            public Vector3[] Vertices;
            public int[] Triangles;
            public byte[] BonesPerVertex;
            public BoneWeight1[] Weights;
            public Matrix4x4[] BindPoses;

            // Sparse facial expression basis; null/empty when the rig has none.
            // ExpressionOffsets is [vertSlot * ExpressionComponentCount + component], i.e.
            // component-major within each moving vertex.
            public int ExpressionComponentCount;
            public int[] ExpressionVertIndices;     // [M] indices into Vertices
            public Vector3[] ExpressionOffsets;     // [M * ExpressionComponentCount]
        }

        // [[rig-proxy-blob-format]]
        // Header (little-endian, 32 bytes total):
        //   uint32 magic        = 'GSRP'
        //   int32  version      = 1 or 2
        //   int32  vertexCount
        //   int32  triangleIndexCount   ( = 3 * triangleCount )
        //   int32  boneCount
        //   int32  weightEntryCount
        //   int32  reserved[2]  ( = 0 )
        // Sections (each starts at a 4-byte aligned offset):
        //   float32  vertices[vertexCount * 3]
        //   int32    triangleIndices[triangleIndexCount]
        //   uint8    bonesPerVertex[vertexCount]   (then 0..3 bytes pad to 4-byte align)
        //   int32    weightBoneIndex[weightEntryCount]
        //   float32  weightBoneWeight[weightEntryCount]
        //   float32  bindPoses[boneCount * 16]     (column-major, Unity Matrix4x4 layout)
        // Version 2 only — sparse facial expression basis:
        //   int32    expressionComponentCount   ( = N )
        //   int32    expressionVertCount        ( = M )
        //   int32    expressionVertIndices[M]
        //   float32  expressionOffsets[M * N * 3]   (layout: [vert][component][xyz])
        //
        // Pack() emits version 1 whenever there is no expression basis, so the Mixamo path and
        // every --expression-count 0 export stay byte-identical to what they produced before.

        public static byte[] Pack(Data d)
        {
            if (d.Vertices == null) throw new ArgumentNullException(nameof(d.Vertices));
            if (d.Triangles == null) throw new ArgumentNullException(nameof(d.Triangles));
            if (d.BonesPerVertex == null) throw new ArgumentNullException(nameof(d.BonesPerVertex));
            if (d.Weights == null) throw new ArgumentNullException(nameof(d.Weights));
            if (d.BindPoses == null) throw new ArgumentNullException(nameof(d.BindPoses));
            if (d.BonesPerVertex.Length != d.Vertices.Length)
                throw new ArgumentException("BonesPerVertex length must match Vertices length");

            int vertexCount = d.Vertices.Length;
            int triangleIndexCount = d.Triangles.Length;
            int boneCount = d.BindPoses.Length;
            int weightEntryCount = d.Weights.Length;
            int bpvPadded = (vertexCount + 3) & ~3;

            int exprN = Mathf.Max(0, d.ExpressionComponentCount);
            int exprM = (exprN > 0 && d.ExpressionVertIndices != null) ? d.ExpressionVertIndices.Length : 0;
            if (exprM == 0) exprN = 0;
            if (exprN > 0 && (d.ExpressionOffsets == null || d.ExpressionOffsets.Length != exprM * exprN))
                throw new ArgumentException(
                    $"ExpressionOffsets length {d.ExpressionOffsets?.Length ?? 0} != " +
                    $"vertCount {exprM} * componentCount {exprN}");

            // Emit the old version when there is nothing new to say, so existing outputs are
            // reproduced byte for byte.
            int version = exprN > 0 ? Version : 1;

            int byteSize =
                32                                  // header
                + vertexCount * 3 * sizeof(float)
                + triangleIndexCount * sizeof(int)
                + bpvPadded * sizeof(byte)
                + weightEntryCount * sizeof(int)
                + weightEntryCount * sizeof(float)
                + boneCount * 16 * sizeof(float)
                + (version >= 2
                    ? 2 * sizeof(int) + exprM * sizeof(int) + exprM * exprN * 3 * sizeof(float)
                    : 0);

            byte[] buffer = new byte[byteSize];
            using (var ms = new MemoryStream(buffer))
            using (var w = new BinaryWriter(ms))
            {
                w.Write(Magic);
                w.Write(version);
                w.Write(vertexCount);
                w.Write(triangleIndexCount);
                w.Write(boneCount);
                w.Write(weightEntryCount);
                w.Write(0);
                w.Write(0);

                for (int i = 0; i < vertexCount; i++)
                {
                    var v = d.Vertices[i];
                    w.Write(v.x);
                    w.Write(v.y);
                    w.Write(v.z);
                }

                for (int i = 0; i < triangleIndexCount; i++)
                    w.Write(d.Triangles[i]);

                w.Write(d.BonesPerVertex, 0, vertexCount);
                for (int i = vertexCount; i < bpvPadded; i++)
                    w.Write((byte)0);

                for (int i = 0; i < weightEntryCount; i++)
                    w.Write(d.Weights[i].boneIndex);
                for (int i = 0; i < weightEntryCount; i++)
                    w.Write(d.Weights[i].weight);

                for (int i = 0; i < boneCount; i++)
                {
                    var m = d.BindPoses[i];
                    for (int c = 0; c < 4; c++)
                    for (int r = 0; r < 4; r++)
                        w.Write(m[r, c]);
                }

                if (version >= 2)
                {
                    w.Write(exprN);
                    w.Write(exprM);
                    for (int i = 0; i < exprM; i++)
                        w.Write(d.ExpressionVertIndices[i]);
                    for (int i = 0; i < exprM * exprN; i++)
                    {
                        var o = d.ExpressionOffsets[i];
                        w.Write(o.x);
                        w.Write(o.y);
                        w.Write(o.z);
                    }
                }
            }
            return buffer;
        }

        public static Data Unpack(byte[] bytes)
        {
            using var ms = new MemoryStream(bytes);
            using var r = new BinaryReader(ms);

            uint magic = r.ReadUInt32();
            if (magic != Magic)
                throw new InvalidDataException($"RigProxyBlob: bad magic 0x{magic:X8} (expected 0x{Magic:X8})");
            int version = r.ReadInt32();
            if (version < MinSupportedVersion || version > Version)
                throw new InvalidDataException(
                    $"RigProxyBlob: unsupported version {version} (supported {MinSupportedVersion}..{Version})");
            int vertexCount = r.ReadInt32();
            int triangleIndexCount = r.ReadInt32();
            int boneCount = r.ReadInt32();
            int weightEntryCount = r.ReadInt32();
            r.ReadInt32();
            r.ReadInt32();

            var vertices = new Vector3[vertexCount];
            for (int i = 0; i < vertexCount; i++)
                vertices[i] = new Vector3(r.ReadSingle(), r.ReadSingle(), r.ReadSingle());

            var triangles = new int[triangleIndexCount];
            for (int i = 0; i < triangleIndexCount; i++)
                triangles[i] = r.ReadInt32();

            var bpv = r.ReadBytes(vertexCount);
            int pad = ((vertexCount + 3) & ~3) - vertexCount;
            if (pad > 0) r.ReadBytes(pad);

            var weights = new BoneWeight1[weightEntryCount];
            for (int i = 0; i < weightEntryCount; i++)
                weights[i].boneIndex = r.ReadInt32();
            for (int i = 0; i < weightEntryCount; i++)
                weights[i].weight = r.ReadSingle();

            var bindPoses = new Matrix4x4[boneCount];
            for (int i = 0; i < boneCount; i++)
            {
                var m = new Matrix4x4();
                for (int c = 0; c < 4; c++)
                for (int row = 0; row < 4; row++)
                    m[row, c] = r.ReadSingle();
                bindPoses[i] = m;
            }

            int exprN = 0, exprM = 0;
            int[] exprIdx = null;
            Vector3[] exprOff = null;
            if (version >= 2)
            {
                exprN = r.ReadInt32();
                exprM = r.ReadInt32();
                if (exprN > 0 && exprM > 0)
                {
                    exprIdx = new int[exprM];
                    for (int i = 0; i < exprM; i++)
                        exprIdx[i] = r.ReadInt32();

                    exprOff = new Vector3[exprM * exprN];
                    for (int i = 0; i < exprOff.Length; i++)
                        exprOff[i] = new Vector3(r.ReadSingle(), r.ReadSingle(), r.ReadSingle());
                }
                else
                {
                    exprN = 0;
                }
            }

            return new Data
            {
                Vertices = vertices,
                Triangles = triangles,
                BonesPerVertex = bpv,
                Weights = weights,
                BindPoses = bindPoses,
                ExpressionComponentCount = exprN,
                ExpressionVertIndices = exprIdx,
                ExpressionOffsets = exprOff,
            };
        }
    }
}
