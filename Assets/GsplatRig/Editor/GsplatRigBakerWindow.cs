// SPDX-License-Identifier: MIT

using System;
using System.Collections.Generic;
using System.IO;
using Gsplat.Rig;
using UnityEditor;
using UnityEngine;

namespace Gsplat.Rig.EditorTools
{
    // Phase 3 rig baker. Pairs a T-pose GsplatAsset (PLY scan) with a RigProxyAsset and emits
    // a RiggedGsplatAsset (per-Gaussian triangle binding) + sibling .bytes blob.
    //
    // Pipeline:
    //   1. Compute a proxy->scan rigid transform via centroid match + PCA-axes alignment.
    //   2. For each Gaussian, project into proxy space, find nearest triangle, compute
    //      (bary, signed normal offset, restLocalRot in host tangent frame).
    //   3. Serialize to RiggedGsplatBlob.
    public class GsplatRigBakerWindow : EditorWindow
    {
        GsplatAsset m_gsplat;
        RigProxyAsset m_rigProxy;
        bool m_useProxyHint = true;
        bool m_useManualTransform;
        Vector3 m_manualTranslate;
        Vector3 m_manualEulerXYZ;
        bool m_flipPcaY;

        [MenuItem("GsplatRig/Bake Rigged Gsplat", false, 102)]
        public static void Open()
        {
            var w = GetWindow<GsplatRigBakerWindow>(true, "Bake Rigged Gsplat", true);
            w.minSize = new Vector2(440f, 240f);
            w.Show();
        }

        void OnGUI()
        {
            EditorGUILayout.LabelField("Inputs", EditorStyles.boldLabel);
            m_gsplat = (GsplatAsset)EditorGUILayout.ObjectField(
                new GUIContent("GsplatAsset (T-pose PLY)", "The 3DGS scan to bind."),
                m_gsplat, typeof(GsplatAsset), false);
            m_rigProxy = (RigProxyAsset)EditorGUILayout.ObjectField(
                new GUIContent("RigProxyAsset", "The Mixamo/Humanoid rig proxy."),
                m_rigProxy, typeof(RigProxyAsset), false);

            EditorGUILayout.Space();
            EditorGUILayout.LabelField("Alignment", EditorStyles.boldLabel);

            bool hintAvailable = m_rigProxy != null && m_rigProxy.HasProxyToScanHint;
            using (new EditorGUI.DisabledScope(!hintAvailable))
            {
                m_useProxyHint = EditorGUILayout.ToggleLeft(
                    new GUIContent("Use RigProxy's stored proxy->scan (SMPL-X)",
                        "The SMPL-X importer stores the exact rigid proxy->scan transform. Use it " +
                        "directly instead of PCA/manual alignment. Only available for RigProxies " +
                        "that carry it (the Mixamo path does not)."),
                    hintAvailable && m_useProxyHint);
            }
            bool useHint = hintAvailable && m_useProxyHint;

            using (new EditorGUI.DisabledScope(useHint))
            {
                m_useManualTransform = EditorGUILayout.ToggleLeft(
                    new GUIContent("Override with manual proxy->scan transform",
                        "Skip PCA. Use the entered TRS instead. Useful when the automatic alignment misfires."),
                    m_useManualTransform);
                using (new EditorGUI.DisabledScope(!m_useManualTransform))
                {
                    m_manualTranslate = EditorGUILayout.Vector3Field("  Translate (scan = R*proxy + t)", m_manualTranslate);
                    m_manualEulerXYZ = EditorGUILayout.Vector3Field("  Rotate Euler XYZ (deg)", m_manualEulerXYZ);
                }
                using (new EditorGUI.DisabledScope(m_useManualTransform))
                {
                    m_flipPcaY = EditorGUILayout.ToggleLeft(
                        new GUIContent("Flip Y after PCA (use if avatar ends up upside-down)",
                            "PCA finds an unsigned basis; if the dominant axis maps Y-down instead of Y-up, toggle this."),
                        m_flipPcaY);
                }
            }

            EditorGUILayout.Space();
            using (new EditorGUI.DisabledScope(m_gsplat == null || m_rigProxy == null))
            {
                if (GUILayout.Button("Bake", GUILayout.Height(28f)))
                    Bake();
            }
            EditorGUILayout.HelpBox(
                "Output: <gsplat>.riggedgsplat.asset + .bytes next to the GsplatAsset.\n" +
                "After baking, drop a RiggedGsplatDebugViewer in the scene to verify the binding " +
                "reconstructs Gaussian centres on top of the live render.",
                MessageType.None);
        }

        void Bake()
        {
            if (m_gsplat == null || m_rigProxy == null) return;
            if (m_gsplat.Positions == null || m_gsplat.Positions.Length == 0)
            {
                EditorUtility.DisplayDialog("GsplatRig", "GsplatAsset has no Positions.", "OK");
                return;
            }
            if (!m_rigProxy.TryLoad(out var proxy))
            {
                EditorUtility.DisplayDialog("GsplatRig", "RigProxyAsset failed to load its data blob.", "OK");
                return;
            }

            string gsplatPath = AssetDatabase.GetAssetPath(m_gsplat);
            if (string.IsNullOrEmpty(gsplatPath))
            {
                EditorUtility.DisplayDialog("GsplatRig", "Could not resolve GsplatAsset path.", "OK");
                return;
            }
            string outDir = Path.GetDirectoryName(gsplatPath) ?? "Assets";
            string baseName = Path.GetFileNameWithoutExtension(gsplatPath);
            string defaultName = baseName + ".riggedgsplat.asset";
            string outAssetPath = EditorUtility.SaveFilePanelInProject(
                "Save RiggedGsplatAsset",
                defaultName,
                "asset",
                "Where should the .riggedgsplat.asset go?",
                outDir);
            if (string.IsNullOrEmpty(outAssetPath))
                return;

            try
            {
                BakeInternal(OptionsFromWindow(), proxy, outAssetPath);
            }
            finally
            {
                EditorUtility.ClearProgressBar();
            }
        }

        BakeOptions OptionsFromWindow() => new BakeOptions
        {
            Gsplat = m_gsplat,
            RigProxy = m_rigProxy,
            UseProxyHint = m_useProxyHint,
            UseManualTransform = m_useManualTransform,
            ManualTranslate = m_manualTranslate,
            ManualEulerXYZ = m_manualEulerXYZ,
            FlipPcaY = m_flipPcaY,
        };

        // Everything the bake needs beyond the proxy blob and the output path. Mirrors the window's
        // inspector fields so the bake can run headlessly (batch tooling, `-executeMethod`) without
        // an EditorWindow instance.
        public struct BakeOptions
        {
            public GsplatAsset Gsplat;
            public RigProxyAsset RigProxy;
            public bool UseProxyHint;
            public bool UseManualTransform;
            public Vector3 ManualTranslate;
            public Vector3 ManualEulerXYZ;
            public bool FlipPcaY;
        }

        // Headless bake. `useProxyHint` is the SMPL-X path's default: the RigProxy already carries
        // the exact rigid proxy->scan transform, so no PCA/manual alignment is needed.
        // Returns the created asset, or null if inputs were unusable.
        public static RiggedGsplatAsset Bake(GsplatAsset gsplat, RigProxyAsset rigProxy,
                                             string outAssetPath, bool useProxyHint = true)
        {
            if (gsplat == null || rigProxy == null) return null;
            if (gsplat.Positions == null || gsplat.Positions.Length == 0)
            {
                Debug.LogError($"[GsplatRig] '{gsplat.name}' has no Positions; cannot bake.", gsplat);
                return null;
            }
            if (!rigProxy.TryLoad(out var proxy))
            {
                Debug.LogError($"[GsplatRig] '{rigProxy.name}' failed to load its data blob.", rigProxy);
                return null;
            }

            var options = new BakeOptions
            {
                Gsplat = gsplat,
                RigProxy = rigProxy,
                UseProxyHint = useProxyHint,
            };
            try
            {
                return BakeInternal(options, proxy, outAssetPath);
            }
            finally
            {
                EditorUtility.ClearProgressBar();
            }
        }

        static RiggedGsplatAsset BakeInternal(BakeOptions o, RigProxyBlob.Data proxy, string outAssetPath)
        {
            var gaussians = o.Gsplat.Positions;
            int n = gaussians.Length;
            int triCount = proxy.Triangles.Length / 3;

            // 1) Alignment.
            EditorUtility.DisplayProgressBar("Bake Rigged Gsplat", "Computing proxy->scan alignment...", 0.05f);
            bool useHint = o.UseProxyHint && o.RigProxy != null && o.RigProxy.HasProxyToScanHint;
            Matrix4x4 proxyToScan =
                useHint ? o.RigProxy.ProxyToScanHint
                : o.UseManualTransform
                    ? Matrix4x4.TRS(o.ManualTranslate, Quaternion.Euler(o.ManualEulerXYZ), Vector3.one)
                    : ComputeProxyToScanByPca(proxy.Vertices, gaussians, o.FlipPcaY);
            Matrix4x4 scanToProxy = proxyToScan.inverse;
            Quaternion rotProxyFromScan = QuaternionFromMatrix(scanToProxy);

            // 2) Spatial accelerator: uniform grid over triangle centroids in proxy-mesh space.
            EditorUtility.DisplayProgressBar("Bake Rigged Gsplat", "Building triangle grid...", 0.10f);
            var grid = BuildTriangleGrid(proxy.Vertices, proxy.Triangles);

            // 3) Per-Gaussian binding.
            var triIndex = new uint[n];
            var bary = new Vector2[n];
            var normalOffset = new float[n];
            var restLocalRot = new Quaternion[n];

            int progressStep = Mathf.Max(1, n / 100);
            double sumDistance = 0.0;
            float maxDistance = 0f;

            for (int i = 0; i < n; i++)
            {
                if ((i % progressStep) == 0)
                {
                    float p = 0.15f + 0.80f * (i / (float)n);
                    if (EditorUtility.DisplayCancelableProgressBar(
                            "Bake Rigged Gsplat",
                            $"Binding Gaussian {i:N0} / {n:N0}",
                            p))
                    {
                        Debug.LogWarning("[GsplatRig] Bake cancelled by user.");
                        return null;
                    }
                }

                Vector3 p_scan = gaussians[i];
                Vector3 p_proxy = scanToProxy.MultiplyPoint3x4(p_scan);

                int hit = grid.FindNearestTriangle(p_proxy, proxy.Vertices, proxy.Triangles, out var closest, out _);
                if (hit < 0)
                {
                    // Pathological — grid returned nothing. Fall back to brute force.
                    hit = BruteForceNearestTriangle(p_proxy, proxy.Vertices, proxy.Triangles, out closest, out _);
                }

                triIndex[i] = (uint)hit;

                int t0 = proxy.Triangles[hit * 3 + 0];
                int t1 = proxy.Triangles[hit * 3 + 1];
                int t2 = proxy.Triangles[hit * 3 + 2];
                Vector3 v0 = proxy.Vertices[t0];
                Vector3 v1 = proxy.Vertices[t1];
                Vector3 v2 = proxy.Vertices[t2];

                BuildTangentFrame(v0, v1, v2, out var nrm, out var tan, out var bin);

                // Unclamped barycentric of p_proxy projected onto the host triangle's plane.
                // This is what the runtime reconstruction uses, so we want the exact projection
                // (which may sit outside the [0,1] simplex for off-surface Gaussians like hair).
                Vector3 e1 = v1 - v0;
                Vector3 e2 = v2 - v0;
                Vector3 dvec = p_proxy - v0;
                float d11 = Vector3.Dot(e1, e1);
                float d22 = Vector3.Dot(e2, e2);
                float d12 = Vector3.Dot(e1, e2);
                float d1p = Vector3.Dot(e1, dvec);
                float d2p = Vector3.Dot(e2, dvec);
                float det = d11 * d22 - d12 * d12;
                float u, v;
                if (Mathf.Abs(det) > 1e-20f)
                {
                    float invDet = 1f / det;
                    u = (d22 * d1p - d12 * d2p) * invDet;
                    v = (d11 * d2p - d12 * d1p) * invDet;
                }
                else
                {
                    // Degenerate triangle. Fall back to the clamped closest-point bary so we
                    // don't write a NaN. The downstream skinning will be visibly wrong for this
                    // Gaussian, but that's a property of the proxy, not the bake.
                    ClosestPointOnTriangle(p_proxy, v0, v1, v2, out var fb);
                    u = fb.x; v = fb.y;
                }
                bary[i] = new Vector2(u, v);

                // Signed normal offset is the residual after subtracting the in-plane projection.
                Vector3 onTri = v0 + e1 * u + e2 * v;
                Vector3 offsetVec = p_proxy - onTri;
                float signedOff = Vector3.Dot(offsetVec, nrm);
                normalOffset[i] = signedOff;

                // Distance metric uses the clamped closest point — that's what defines "nearest triangle".
                float dist = (closest - p_proxy).magnitude;
                sumDistance += dist;
                if (dist > maxDistance) maxDistance = dist;

                // Gaussian rotation: PLY stores wxyz in Vector4. Unity Quaternion is xyzw.
                var rWxyz = o.Gsplat.Rotations[i];
                var gRotScan = new Quaternion(rWxyz.y, rWxyz.z, rWxyz.w, rWxyz.x);
                // Move into proxy frame (rotational part of scanToProxy).
                var gRotProxy = rotProxyFromScan * gRotScan;
                // restLocalRot in host tangent frame.
                var tangentFrameQuat = Quaternion.LookRotation(nrm, tan);
                restLocalRot[i] = Quaternion.Inverse(tangentFrameQuat) * gRotProxy;
            }

            EditorUtility.DisplayProgressBar("Bake Rigged Gsplat", "Serializing blob...", 0.97f);

            // 4) Pack + write blob, then create the .asset.
            var blob = new RiggedGsplatBlob.Data
            {
                TriIndex = triIndex,
                Bary = bary,
                NormalOffset = normalOffset,
                RestLocalRot = restLocalRot,
            };
            byte[] blobBytes = RiggedGsplatBlob.Pack(blob);

            string outDir = Path.GetDirectoryName(outAssetPath);
            string outBase = Path.GetFileNameWithoutExtension(outAssetPath);
            if (outBase.EndsWith(".riggedgsplat"))
                outBase = outBase.Substring(0, outBase.Length - ".riggedgsplat".Length);
            string blobAssetPath = Path.Combine(outDir, outBase + ".riggedgsplat.bytes").Replace('\\', '/');

            File.WriteAllBytes(blobAssetPath, blobBytes);
            AssetDatabase.ImportAsset(blobAssetPath, ImportAssetOptions.ForceSynchronousImport);

            var blobTextAsset = AssetDatabase.LoadAssetAtPath<TextAsset>(blobAssetPath);
            if (blobTextAsset == null)
            {
                Debug.LogError(
                    $"[GsplatRig] Wrote {blobAssetPath} but Unity didn't reimport it as a TextAsset.");
                return null;
            }

            var asset = ScriptableObject.CreateInstance<RiggedGsplatAsset>();
            asset.SourceGsplat = o.Gsplat;
            asset.RigProxy = o.RigProxy;
            asset.GaussianCount = n;
            asset.ProxyToScanTransform = proxyToScan;
            asset.DataBlob = blobTextAsset;

            string outAssetPathNorm = outAssetPath.Replace('\\', '/');
            AssetDatabase.CreateAsset(asset, outAssetPathNorm);
            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();

            Debug.Log(
                $"[GsplatRig] Baked RiggedGsplat: {n:N0} Gaussians × {triCount:N0} tris.\n" +
                $"  proxy->scan: T={(Vector3)proxyToScan.GetColumn(3)}  R={QuaternionFromMatrix(proxyToScan).eulerAngles}\n" +
                $"  Distance to nearest triangle (proxy-space): mean={(sumDistance / n):F4}  max={maxDistance:F4}\n" +
                $"  Output: {outAssetPathNorm} (+ .bytes blob)",
                asset);
            EditorGUIUtility.PingObject(asset);
            return asset;
        }

        // ---------------- Alignment: PCA -----------------------------------------------------------

        // Returns proxy_to_scan such that scan_position ≈ proxy_to_scan * proxy_vertex_position.
        // Uses centroid match + principal-axes alignment on covariance matrices.
        static Matrix4x4 ComputeProxyToScanByPca(Vector3[] proxyVerts, Vector3[] scanPoints, bool flipY)
        {
            ComputeCentroidAndCovariance(proxyVerts, out var cP, out var covP);
            ComputeCentroidAndCovariance(scanPoints, out var cS, out var covS);

            EigendecomposeSymmetric3x3(covP, out var eP);
            EigendecomposeSymmetric3x3(covS, out var eS);

            // Both eP and eS are 3x3 orthonormal matrices (columns = eigenvectors, sorted by
            // descending eigenvalue). The rotation that maps proxy basis to scan basis is eS * eP^T.
            var R = MatMul3(eS, Transpose3(eP));

            // PCA eigenvectors are sign-ambiguous; ensure det(R) == +1 (no mirror) by flipping
            // the eigenvector with the smallest eigenvalue if needed.
            if (Det3(R) < 0f)
            {
                eS = FlipColumn(eS, 2);
                R = MatMul3(eS, Transpose3(eP));
            }

            if (flipY)
            {
                // Rotate the result 180° around the proxy Y axis post-PCA. This re-faces an
                // upside-down match without re-running PCA.
                var flip = new float[3, 3] { { -1, 0, 0 }, { 0, 1, 0 }, { 0, 0, -1 } };
                R = MatMul3(R, flip);
            }

            // p_scan = R * (p_proxy - cP) + cS
            //        = R * p_proxy + (cS - R*cP)
            var t = cS - Mul3(R, cP);
            return Compose3x4(R, t);
        }

        static void ComputeCentroidAndCovariance(Vector3[] pts, out Vector3 centroid, out float[,] cov)
        {
            centroid = Vector3.zero;
            int n = pts.Length;
            for (int i = 0; i < n; i++) centroid += pts[i];
            centroid /= n;

            double cxx = 0, cyy = 0, czz = 0, cxy = 0, cxz = 0, cyz = 0;
            for (int i = 0; i < n; i++)
            {
                double dx = pts[i].x - centroid.x;
                double dy = pts[i].y - centroid.y;
                double dz = pts[i].z - centroid.z;
                cxx += dx * dx; cyy += dy * dy; czz += dz * dz;
                cxy += dx * dy; cxz += dx * dz; cyz += dy * dz;
            }
            float inv = 1f / n;
            cov = new float[3, 3]
            {
                { (float)(cxx * inv), (float)(cxy * inv), (float)(cxz * inv) },
                { (float)(cxy * inv), (float)(cyy * inv), (float)(cyz * inv) },
                { (float)(cxz * inv), (float)(cyz * inv), (float)(czz * inv) },
            };
        }

        // Jacobi eigendecomposition of a 3x3 symmetric matrix. Returns the eigenvector matrix
        // (columns = unit eigenvectors), sorted by descending eigenvalue.
        static void EigendecomposeSymmetric3x3(float[,] m, out float[,] eigenvectors)
        {
            double[,] a = new double[3, 3];
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) a[i, j] = m[i, j];
            double[,] v = new double[3, 3] { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } };

            for (int iter = 0; iter < 50; iter++)
            {
                double off = Math.Abs(a[0, 1]) + Math.Abs(a[0, 2]) + Math.Abs(a[1, 2]);
                if (off < 1e-12) break;

                for (int p = 0; p < 2; p++)
                {
                    for (int q = p + 1; q < 3; q++)
                    {
                        double apq = a[p, q];
                        if (Math.Abs(apq) < 1e-14) continue;
                        double app = a[p, p], aqq = a[q, q];
                        double theta = (aqq - app) / (2.0 * apq);
                        double t = (theta >= 0)
                            ? 1.0 / (theta + Math.Sqrt(1.0 + theta * theta))
                            : 1.0 / (theta - Math.Sqrt(1.0 + theta * theta));
                        double c = 1.0 / Math.Sqrt(1.0 + t * t);
                        double s = t * c;

                        a[p, p] = app - t * apq;
                        a[q, q] = aqq + t * apq;
                        a[p, q] = 0; a[q, p] = 0;

                        for (int i = 0; i < 3; i++)
                        {
                            if (i != p && i != q)
                            {
                                double aip = a[i, p], aiq = a[i, q];
                                a[i, p] = c * aip - s * aiq;
                                a[p, i] = a[i, p];
                                a[i, q] = s * aip + c * aiq;
                                a[q, i] = a[i, q];
                            }
                            double vip = v[i, p], viq = v[i, q];
                            v[i, p] = c * vip - s * viq;
                            v[i, q] = s * vip + c * viq;
                        }
                    }
                }
            }

            // Sort by descending eigenvalue.
            var idx = new[] { 0, 1, 2 };
            var w = new[] { a[0, 0], a[1, 1], a[2, 2] };
            Array.Sort(idx, (x, y) => w[y].CompareTo(w[x]));
            eigenvectors = new float[3, 3];
            for (int j = 0; j < 3; j++)
                for (int i = 0; i < 3; i++)
                    eigenvectors[i, j] = (float)v[i, idx[j]];
        }

        static float[,] MatMul3(float[,] a, float[,] b)
        {
            var r = new float[3, 3];
            for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
            {
                float s = 0;
                for (int k = 0; k < 3; k++) s += a[i, k] * b[k, j];
                r[i, j] = s;
            }
            return r;
        }

        static float[,] Transpose3(float[,] m)
        {
            var r = new float[3, 3];
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) r[i, j] = m[j, i];
            return r;
        }

        static float Det3(float[,] m) =>
            m[0, 0] * (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1])
          - m[0, 1] * (m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0])
          + m[0, 2] * (m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]);

        static float[,] FlipColumn(float[,] m, int col)
        {
            var r = (float[,])m.Clone();
            for (int i = 0; i < 3; i++) r[i, col] = -r[i, col];
            return r;
        }

        static Vector3 Mul3(float[,] m, Vector3 v) => new Vector3(
            m[0, 0] * v.x + m[0, 1] * v.y + m[0, 2] * v.z,
            m[1, 0] * v.x + m[1, 1] * v.y + m[1, 2] * v.z,
            m[2, 0] * v.x + m[2, 1] * v.y + m[2, 2] * v.z);

        static Matrix4x4 Compose3x4(float[,] R, Vector3 t)
        {
            var m = Matrix4x4.identity;
            m.m00 = R[0, 0]; m.m01 = R[0, 1]; m.m02 = R[0, 2]; m.m03 = t.x;
            m.m10 = R[1, 0]; m.m11 = R[1, 1]; m.m12 = R[1, 2]; m.m13 = t.y;
            m.m20 = R[2, 0]; m.m21 = R[2, 1]; m.m22 = R[2, 2]; m.m23 = t.z;
            m.m30 = 0; m.m31 = 0; m.m32 = 0; m.m33 = 1;
            return m;
        }

        static Quaternion QuaternionFromMatrix(Matrix4x4 m)
        {
            // Strip translation; pull rotation out via Quaternion.LookRotation.
            // Safer than matrix-to-quat in edge cases for clean rigid transforms.
            Vector3 forward = ((Vector3)m.GetColumn(2)).normalized;
            Vector3 up = ((Vector3)m.GetColumn(1)).normalized;
            return Quaternion.LookRotation(forward, up);
        }

        // ---------------- Geometry: tangent frame + closest-point-on-triangle ---------------------

        static void BuildTangentFrame(Vector3 v0, Vector3 v1, Vector3 v2,
                                      out Vector3 normal, out Vector3 tangent, out Vector3 bitangent)
        {
            Vector3 e1 = v1 - v0;
            Vector3 e2 = v2 - v0;
            normal = Vector3.Cross(e1, e2).normalized;
            tangent = e1.normalized;
            bitangent = Vector3.Cross(normal, tangent).normalized;
            // Re-orthogonalise tangent against normal to ensure orthonormality even for skinny tris.
            tangent = Vector3.Cross(bitangent, normal).normalized;
        }

        // Eberly / Real-Time Collision Detection: closest point on triangle.
        // Returns the closest point and (bary u, v) such that closest = v0 + u*(v1-v0) + v*(v2-v0).
        public static Vector3 ClosestPointOnTriangle(Vector3 p, Vector3 v0, Vector3 v1, Vector3 v2, out Vector2 baryUV)
        {
            Vector3 ab = v1 - v0;
            Vector3 ac = v2 - v0;
            Vector3 ap = p - v0;
            float d1 = Vector3.Dot(ab, ap);
            float d2 = Vector3.Dot(ac, ap);
            if (d1 <= 0f && d2 <= 0f) { baryUV = Vector2.zero; return v0; }

            Vector3 bp = p - v1;
            float d3 = Vector3.Dot(ab, bp);
            float d4 = Vector3.Dot(ac, bp);
            if (d3 >= 0f && d4 <= d3) { baryUV = new Vector2(1f, 0f); return v1; }

            float vc = d1 * d4 - d3 * d2;
            if (vc <= 0f && d1 >= 0f && d3 <= 0f)
            {
                float t = d1 / (d1 - d3);
                baryUV = new Vector2(t, 0f);
                return v0 + ab * t;
            }

            Vector3 cp = p - v2;
            float d5 = Vector3.Dot(ab, cp);
            float d6 = Vector3.Dot(ac, cp);
            if (d6 >= 0f && d5 <= d6) { baryUV = new Vector2(0f, 1f); return v2; }

            float vb = d5 * d2 - d1 * d6;
            if (vb <= 0f && d2 >= 0f && d6 <= 0f)
            {
                float t = d2 / (d2 - d6);
                baryUV = new Vector2(0f, t);
                return v0 + ac * t;
            }

            float va = d3 * d6 - d5 * d4;
            if (va <= 0f && (d4 - d3) >= 0f && (d5 - d6) >= 0f)
            {
                float t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
                baryUV = new Vector2(1f - t, t);
                return v1 + (v2 - v1) * t;
            }

            float denom = 1f / (va + vb + vc);
            float u = vb * denom;
            float v = vc * denom;
            baryUV = new Vector2(u, v);
            return v0 + ab * u + ac * v;
        }

        // ---------------- Spatial accelerator: uniform grid over triangle centroids ----------------

        class TriangleGrid
        {
            public Vector3 Origin;
            public Vector3 CellSize;
            public int Nx, Ny, Nz;
            public int[] CellStart; // length Nx*Ny*Nz + 1
            public int[] TriIndices; // sorted by cell

            public int CellOf(Vector3 p)
            {
                int ix = Mathf.Clamp(Mathf.FloorToInt((p.x - Origin.x) / CellSize.x), 0, Nx - 1);
                int iy = Mathf.Clamp(Mathf.FloorToInt((p.y - Origin.y) / CellSize.y), 0, Ny - 1);
                int iz = Mathf.Clamp(Mathf.FloorToInt((p.z - Origin.z) / CellSize.z), 0, Nz - 1);
                return (iz * Ny + iy) * Nx + ix;
            }

            public int FindNearestTriangle(Vector3 p, Vector3[] verts, int[] tris,
                                           out Vector3 closest, out Vector2 baryUV)
            {
                closest = Vector3.zero;
                baryUV = Vector2.zero;
                int bestTri = -1;
                float bestSqr = float.PositiveInfinity;

                int ix = Mathf.Clamp(Mathf.FloorToInt((p.x - Origin.x) / CellSize.x), 0, Nx - 1);
                int iy = Mathf.Clamp(Mathf.FloorToInt((p.y - Origin.y) / CellSize.y), 0, Ny - 1);
                int iz = Mathf.Clamp(Mathf.FloorToInt((p.z - Origin.z) / CellSize.z), 0, Nz - 1);

                int maxRing = Mathf.Max(Nx, Ny, Nz);
                int candidatesNeeded = 24;
                int candidatesSeen = 0;

                for (int ring = 0; ring <= maxRing; ring++)
                {
                    int x0 = Mathf.Max(0, ix - ring), x1 = Mathf.Min(Nx - 1, ix + ring);
                    int y0 = Mathf.Max(0, iy - ring), y1 = Mathf.Min(Ny - 1, iy + ring);
                    int z0 = Mathf.Max(0, iz - ring), z1 = Mathf.Min(Nz - 1, iz + ring);

                    for (int z = z0; z <= z1; z++)
                    for (int y = y0; y <= y1; y++)
                    for (int x = x0; x <= x1; x++)
                    {
                        if (ring > 0 &&
                            x > x0 && x < x1 && y > y0 && y < y1 && z > z0 && z < z1)
                            continue; // only scan the shell at this ring

                        int cell = (z * Ny + y) * Nx + x;
                        int s = CellStart[cell];
                        int e = CellStart[cell + 1];
                        for (int k = s; k < e; k++)
                        {
                            int t = TriIndices[k];
                            int t0 = tris[t * 3 + 0];
                            int t1 = tris[t * 3 + 1];
                            int t2 = tris[t * 3 + 2];
                            var cp = ClosestPointOnTriangle(p, verts[t0], verts[t1], verts[t2], out var uv);
                            float sd = (cp - p).sqrMagnitude;
                            if (sd < bestSqr)
                            {
                                bestSqr = sd;
                                bestTri = t;
                                closest = cp;
                                baryUV = uv;
                            }
                            candidatesSeen++;
                        }
                    }

                    // Once we have a candidate and have explored at least one full ring beyond
                    // the cell that produced the current best, the answer is locked in.
                    if (bestTri >= 0 && candidatesSeen >= candidatesNeeded && ring >= 1)
                    {
                        float bestDist = Mathf.Sqrt(bestSqr);
                        float ringDist = ring * Mathf.Min(CellSize.x, Mathf.Min(CellSize.y, CellSize.z));
                        if (ringDist > bestDist)
                            break;
                    }
                }

                return bestTri;
            }
        }

        static TriangleGrid BuildTriangleGrid(Vector3[] verts, int[] tris)
        {
            // Grid bounds from vertex bbox + 1% padding.
            var min = Vector3.positiveInfinity;
            var max = Vector3.negativeInfinity;
            for (int i = 0; i < verts.Length; i++)
            {
                min = Vector3.Min(min, verts[i]);
                max = Vector3.Max(max, verts[i]);
            }
            var ext = max - min;
            min -= ext * 0.005f;
            max += ext * 0.005f;
            ext = max - min;

            int triCount = tris.Length / 3;
            // Target ~2-3 triangles per cell on average.
            int targetCells = Mathf.Max(8, triCount / 3);
            float volume = Mathf.Max(1e-8f, ext.x * ext.y * ext.z);
            float cellSide = Mathf.Pow(volume / targetCells, 1f / 3f);
            cellSide = Mathf.Max(cellSide, 1e-4f);

            int Nx = Mathf.Max(1, Mathf.CeilToInt(ext.x / cellSide));
            int Ny = Mathf.Max(1, Mathf.CeilToInt(ext.y / cellSide));
            int Nz = Mathf.Max(1, Mathf.CeilToInt(ext.z / cellSide));

            // Cap to keep memory sane.
            int totalCells = Nx * Ny * Nz;
            const int kMaxCells = 200_000;
            if (totalCells > kMaxCells)
            {
                float scale = Mathf.Pow((float)totalCells / kMaxCells, 1f / 3f);
                Nx = Mathf.Max(1, Mathf.CeilToInt(Nx / scale));
                Ny = Mathf.Max(1, Mathf.CeilToInt(Ny / scale));
                Nz = Mathf.Max(1, Mathf.CeilToInt(Nz / scale));
            }

            var cellSize = new Vector3(ext.x / Nx, ext.y / Ny, ext.z / Nz);

            int cellCount = Nx * Ny * Nz;
            var triCellId = new int[triCount];
            var cellCounts = new int[cellCount];

            for (int i = 0; i < triCount; i++)
            {
                int t0 = tris[i * 3 + 0];
                int t1 = tris[i * 3 + 1];
                int t2 = tris[i * 3 + 2];
                Vector3 c = (verts[t0] + verts[t1] + verts[t2]) * (1f / 3f);
                int ix = Mathf.Clamp(Mathf.FloorToInt((c.x - min.x) / cellSize.x), 0, Nx - 1);
                int iy = Mathf.Clamp(Mathf.FloorToInt((c.y - min.y) / cellSize.y), 0, Ny - 1);
                int iz = Mathf.Clamp(Mathf.FloorToInt((c.z - min.z) / cellSize.z), 0, Nz - 1);
                int id = (iz * Ny + iy) * Nx + ix;
                triCellId[i] = id;
                cellCounts[id]++;
            }

            var cellStart = new int[cellCount + 1];
            int acc = 0;
            for (int i = 0; i < cellCount; i++)
            {
                cellStart[i] = acc;
                acc += cellCounts[i];
                cellCounts[i] = 0; // reuse as cursor below
            }
            cellStart[cellCount] = acc;

            var triIndices = new int[triCount];
            for (int i = 0; i < triCount; i++)
            {
                int id = triCellId[i];
                int slot = cellStart[id] + cellCounts[id]++;
                triIndices[slot] = i;
            }

            return new TriangleGrid
            {
                Origin = min,
                CellSize = cellSize,
                Nx = Nx, Ny = Ny, Nz = Nz,
                CellStart = cellStart,
                TriIndices = triIndices,
            };
        }

        static int BruteForceNearestTriangle(Vector3 p, Vector3[] verts, int[] tris,
                                             out Vector3 closest, out Vector2 baryUV)
        {
            int bestTri = -1;
            float bestSqr = float.PositiveInfinity;
            closest = Vector3.zero;
            baryUV = Vector2.zero;
            int triCount = tris.Length / 3;
            for (int t = 0; t < triCount; t++)
            {
                int t0 = tris[t * 3 + 0];
                int t1 = tris[t * 3 + 1];
                int t2 = tris[t * 3 + 2];
                var cp = ClosestPointOnTriangle(p, verts[t0], verts[t1], verts[t2], out var uv);
                float sd = (cp - p).sqrMagnitude;
                if (sd < bestSqr)
                {
                    bestSqr = sd;
                    bestTri = t;
                    closest = cp;
                    baryUV = uv;
                }
            }
            return bestTri;
        }
    }
}
