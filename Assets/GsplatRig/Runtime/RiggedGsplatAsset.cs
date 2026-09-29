// SPDX-License-Identifier: MIT

using System;
using System.IO;
using Gsplat;
using UnityEngine;

namespace Gsplat.Rig
{
    // The per-Gaussian triangle binding produced by the Phase 3 rig baker. Pairs a source
    // GsplatAsset (a PLY scan in T-pose) with a RigProxyAsset and stores, for each Gaussian:
    //   triIdx        — index of the host triangle on the proxy mesh
    //   bary          — barycentric (u, v) on that triangle (w = 1 - u - v)
    //   normalOffset  — signed offset along the host triangle's rest-pose normal
    //   restLocalRot  — Gaussian orientation expressed in the host triangle's rest tangent frame
    // so the runtime kernel (Phase 4) can compute a deformed Gaussian as:
    //   pos_world = bary·verts_deformed + normalOffset · normal_deformed
    //   rot_world = tangentFrame_deformed * restLocalRot
    //
    // Big arrays live in a sibling .bytes TextAsset, per the GsplatRig convention.
    // See [[rigged-gsplat-blob-format]] below for the on-disk layout.
    [CreateAssetMenu(fileName = "RiggedGsplat", menuName = "GsplatRig/Rigged Gsplat Asset")]
    public class RiggedGsplatAsset : ScriptableObject
    {
        [Header("Sources")]
        public GsplatAsset SourceGsplat;
        public RigProxyAsset RigProxy;

        [Header("Counts")]
        public int GaussianCount;

        // Rigid transform from proxy-mesh-local space to scan(PLY)-local space:
        //   p_scan = ProxyToScanTransform * p_proxy
        // Stored per-bake (different scans of the same rig will produce different transforms).
        // The baker computes this from a centroid + PCA-axes alignment of Gaussian centres against
        // proxy vertices, and the inverse is applied when projecting each Gaussian onto the
        // proxy to find its host triangle.
        [Header("Alignment")]
        public Matrix4x4 ProxyToScanTransform = Matrix4x4.identity;

        [Header("Binary Blob")]
        public TextAsset DataBlob;

        public bool TryLoad(out RiggedGsplatBlob.Data data)
        {
            if (DataBlob == null || DataBlob.bytes == null || DataBlob.bytes.Length == 0)
            {
                data = default;
                return false;
            }
            data = RiggedGsplatBlob.Unpack(DataBlob.bytes);
            return true;
        }
    }

    public static class RiggedGsplatBlob
    {
        // "GSRG" little-endian
        public const uint Magic = 0x47525347u;
        public const int Version = 1;

        public struct Data
        {
            public uint[] TriIndex;      // length = gaussianCount
            public Vector2[] Bary;       // (u, v); w = 1 - u - v
            public float[] NormalOffset; // signed distance along host triangle normal
            public Quaternion[] RestLocalRot; // Unity Quaternion (xyzw) in C#; serialized xyzw.
        }

        // [[rigged-gsplat-blob-format]]
        // Header (little-endian, 32 bytes total):
        //   uint32 magic            = 'GSRG'
        //   int32  version          = 1
        //   int32  gaussianCount
        //   int32  reserved[5]      ( = 0 )
        // Sections (each starts at a 4-byte aligned offset):
        //   uint32  triIndex[gaussianCount]
        //   float32 bary[gaussianCount * 2]          // u, v
        //   float32 normalOffset[gaussianCount]
        //   float32 restLocalRot[gaussianCount * 4]  // (x, y, z, w) — Unity Quaternion order.
        //                                             // The runtime kernel re-packs to (w, x, y, z)
        //                                             // when writing the deformed rotation buffer
        //                                             // for the gsplat draw shader, which reads wxyz.

        public static byte[] Pack(Data d)
        {
            if (d.TriIndex == null) throw new ArgumentNullException(nameof(d.TriIndex));
            if (d.Bary == null) throw new ArgumentNullException(nameof(d.Bary));
            if (d.NormalOffset == null) throw new ArgumentNullException(nameof(d.NormalOffset));
            if (d.RestLocalRot == null) throw new ArgumentNullException(nameof(d.RestLocalRot));

            int n = d.TriIndex.Length;
            if (d.Bary.Length != n) throw new ArgumentException("Bary length mismatch");
            if (d.NormalOffset.Length != n) throw new ArgumentException("NormalOffset length mismatch");
            if (d.RestLocalRot.Length != n) throw new ArgumentException("RestLocalRot length mismatch");

            int byteSize =
                32                          // header
                + n * sizeof(uint)          // triIndex
                + n * 2 * sizeof(float)     // bary
                + n * sizeof(float)         // normalOffset
                + n * 4 * sizeof(float);    // restLocalRot

            byte[] buffer = new byte[byteSize];
            using (var ms = new MemoryStream(buffer))
            using (var w = new BinaryWriter(ms))
            {
                w.Write(Magic);
                w.Write(Version);
                w.Write(n);
                w.Write(0); w.Write(0); w.Write(0); w.Write(0); w.Write(0);

                for (int i = 0; i < n; i++)
                    w.Write(d.TriIndex[i]);

                for (int i = 0; i < n; i++)
                {
                    w.Write(d.Bary[i].x);
                    w.Write(d.Bary[i].y);
                }

                for (int i = 0; i < n; i++)
                    w.Write(d.NormalOffset[i]);

                for (int i = 0; i < n; i++)
                {
                    var q = d.RestLocalRot[i];
                    w.Write(q.x);
                    w.Write(q.y);
                    w.Write(q.z);
                    w.Write(q.w);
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
                throw new InvalidDataException($"RiggedGsplatBlob: bad magic 0x{magic:X8} (expected 0x{Magic:X8})");
            int version = r.ReadInt32();
            if (version != Version)
                throw new InvalidDataException($"RiggedGsplatBlob: unsupported version {version} (expected {Version})");
            int n = r.ReadInt32();
            for (int i = 0; i < 5; i++) r.ReadInt32();

            var triIndex = new uint[n];
            for (int i = 0; i < n; i++) triIndex[i] = r.ReadUInt32();

            var bary = new Vector2[n];
            for (int i = 0; i < n; i++) bary[i] = new Vector2(r.ReadSingle(), r.ReadSingle());

            var normalOffset = new float[n];
            for (int i = 0; i < n; i++) normalOffset[i] = r.ReadSingle();

            var restLocalRot = new Quaternion[n];
            for (int i = 0; i < n; i++)
            {
                float x = r.ReadSingle();
                float y = r.ReadSingle();
                float z = r.ReadSingle();
                float wq = r.ReadSingle();
                restLocalRot[i] = new Quaternion(x, y, z, wq);
            }

            return new Data
            {
                TriIndex = triIndex,
                Bary = bary,
                NormalOffset = normalOffset,
                RestLocalRot = restLocalRot,
            };
        }
    }
}
