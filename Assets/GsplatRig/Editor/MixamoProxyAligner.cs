// SPDX-License-Identifier: MIT

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEngine;

namespace Gsplat.Rig.EditorTools
{
    // Solves the proxy->scan transform for the Mixamo path *exactly*, instead of guessing it
    // with PCA moment-matching.
    //
    // Why this exists: the SMPL-X path transports proxy->scan from the fitter, which solved it
    // against the point cloud directly. The Mixamo path had no such hint, so GsplatRigBakerWindow
    // fell back to ComputeProxyToScanByPca — matching the second moments of a uniformly-remeshed
    // proxy against a density-varying Gaussian cloud. Those two populations have different
    // covariance even when the geometry matches perfectly, so the fallback is biased by
    // construction (measured ~16 deg of spurious roll on a captured scan).
    //
    // But the transform is not actually unknown. Tools/poisson_extract/extract_proxy.py writes the
    // proxy in SCAN COORDINATES scaled by --output-scale (default 100, i.e. cm for Mixamo). Mixamo
    // returns the same geometry re-centred and possibly re-scaled, and Unity's FBX importer applies
    // its own unit conversion on top. All of those are similarity transforms, so the composition
    // scan <- fbx is a similarity transform that can be recovered by fitting the FBX mesh vertices
    // back onto the OBJ we uploaded.
    //
    // Correspondence-free by default (Mixamo may reorder or weld vertices), via ICP seeded from a
    // bounding-box match. When the vertex count is unchanged we additionally try the direct
    // index correspondence and keep whichever fit has lower residual.
    public static class MixamoProxyAligner
    {
        public sealed class Result
        {
            public Matrix4x4 ProxyToScan = Matrix4x4.identity;
            public float RmsError;          // scan units (metres), after fit
            public float Scale;             // recovered uniform scale
            public int SourceVertexCount;
            public int TargetVertexCount;
            public bool UsedIndexCorrespondence;
            public int IcpIterations;
            public string Report = "";
        }

        // sourceObjScale converts the uploaded OBJ back to scan units. extract_proxy.py's default
        // --output-scale is 100 (metres -> centimetres), so the inverse is 0.01.
        public static bool TrySolve(
            Vector3[] fbxVertices,
            string uploadedObjPath,
            float sourceObjScale,
            out Result result)
        {
            result = new Result();

            if (fbxVertices == null || fbxVertices.Length < 4)
            {
                result.Report = "FBX mesh has too few vertices to align.";
                return false;
            }

            if (!TryReadObjVertices(uploadedObjPath, out var objVerts))
            {
                result.Report = $"Could not read vertices from '{uploadedObjPath}'.";
                return false;
            }

            // Uploaded OBJ -> scan space.
            var target = new Vector3[objVerts.Length];
            for (int i = 0; i < objVerts.Length; i++)
                target[i] = objVerts[i] * sourceObjScale;

            result.SourceVertexCount = fbxVertices.Length;
            result.TargetVertexCount = target.Length;

            Matrix4x4 best = Matrix4x4.identity;
            float bestErr = float.PositiveInfinity;
            bool bestDirect = false;
            int bestIters = 0;

            // Path A: same vertex count -> try the direct index correspondence. When Mixamo
            // preserves the mesh (the common case) this is exact and needs no iteration.
            if (fbxVertices.Length == target.Length)
            {
                Matrix4x4 m = Umeyama(fbxVertices, target);
                float err = Rms(fbxVertices, target, m);
                if (err < bestErr)
                {
                    bestErr = err;
                    best = m;
                    bestDirect = true;
                }
            }

            // Path B: correspondence-free ICP, seeded from centroid + bbox-extent scale.
            {
                Matrix4x4 seed = SeedFromBounds(fbxVertices, target);
                Matrix4x4 m = Icp(fbxVertices, target, seed, maxIterations: 40, out float err, out int iters);
                if (err < bestErr)
                {
                    bestErr = err;
                    best = m;
                    bestDirect = false;
                    bestIters = iters;
                }
            }

            result.ProxyToScan = best;
            result.RmsError = bestErr;
            result.UsedIndexCorrespondence = bestDirect;
            result.IcpIterations = bestIters;
            result.Scale = new Vector3(best.m00, best.m10, best.m20).magnitude;

            result.Report =
                $"proxy->scan solved by {(bestDirect ? "direct vertex correspondence" : $"ICP ({bestIters} iters)")}: " +
                $"scale={result.Scale:F4}, RMS={bestErr * 100f:F2} cm " +
                $"({fbxVertices.Length:N0} FBX verts vs {target.Length:N0} uploaded verts).";

            return true;
        }

        // ---- Umeyama similarity fit: finds s,R,t minimising |s*R*src + t - dst|^2 ----------------

        static Matrix4x4 Umeyama(IReadOnlyList<Vector3> src, IReadOnlyList<Vector3> dst)
        {
            int n = Mathf.Min(src.Count, dst.Count);
            if (n < 3) return Matrix4x4.identity;

            Vector3 cs = Vector3.zero, cd = Vector3.zero;
            for (int i = 0; i < n; i++) { cs += src[i]; cd += dst[i]; }
            cs /= n; cd /= n;

            // Cross-covariance and source variance.
            var cov = new double[3, 3];
            double varSrc = 0.0;
            for (int i = 0; i < n; i++)
            {
                Vector3 a = src[i] - cs;
                Vector3 b = dst[i] - cd;
                varSrc += (double)a.sqrMagnitude;
                cov[0, 0] += (double)b.x * a.x; cov[0, 1] += (double)b.x * a.y; cov[0, 2] += (double)b.x * a.z;
                cov[1, 0] += (double)b.y * a.x; cov[1, 1] += (double)b.y * a.y; cov[1, 2] += (double)b.y * a.z;
                cov[2, 0] += (double)b.z * a.x; cov[2, 1] += (double)b.z * a.y; cov[2, 2] += (double)b.z * a.z;
            }
            varSrc /= n;
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++)
                    cov[r, c] /= n;

            PolarRotation(cov, out double[,] R, out double traceS);

            double s = varSrc > 1e-12 ? traceS / varSrc : 1.0;
            if (double.IsNaN(s) || double.IsInfinity(s) || s <= 1e-6) s = 1.0;

            var m = Matrix4x4.identity;
            m.m00 = (float)(s * R[0, 0]); m.m01 = (float)(s * R[0, 1]); m.m02 = (float)(s * R[0, 2]);
            m.m10 = (float)(s * R[1, 0]); m.m11 = (float)(s * R[1, 1]); m.m12 = (float)(s * R[1, 2]);
            m.m20 = (float)(s * R[2, 0]); m.m21 = (float)(s * R[2, 1]); m.m22 = (float)(s * R[2, 2]);

            Vector3 rotatedCs = m.MultiplyVector(cs);
            m.m03 = cd.x - rotatedCs.x;
            m.m13 = cd.y - rotatedCs.y;
            m.m23 = cd.z - rotatedCs.z;
            return m;
        }

        // Nearest rotation to `cov` (the R of the polar decomposition), via SVD-by-Jacobi on
        // cov^T*cov. Also returns trace(S) = sum of singular values with the reflection sign
        // applied, which Umeyama needs for the scale term.
        static void PolarRotation(double[,] cov, out double[,] R, out double traceS)
        {
            // A = cov. Compute A^T A, eigendecompose (symmetric), then V, singular values.
            var ata = new double[3, 3];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                {
                    double sum = 0;
                    for (int k = 0; k < 3; k++) sum += cov[k, i] * cov[k, j];
                    ata[i, j] = sum;
                }

            JacobiEigen(ata, out double[,] V, out double[] eig);

            // Sort descending.
            for (int i = 0; i < 2; i++)
                for (int j = i + 1; j < 3; j++)
                    if (eig[j] > eig[i])
                    {
                        (eig[i], eig[j]) = (eig[j], eig[i]);
                        for (int r = 0; r < 3; r++) (V[r, i], V[r, j]) = (V[r, j], V[r, i]);
                    }

            var sv = new double[3];
            for (int i = 0; i < 3; i++) sv[i] = Math.Sqrt(Math.Max(eig[i], 0.0));

            // U = A*V*S^-1, with a fallback for degenerate singular values.
            var U = new double[3, 3];
            for (int c = 0; c < 3; c++)
            {
                if (sv[c] > 1e-9)
                {
                    for (int r = 0; r < 3; r++)
                    {
                        double sum = 0;
                        for (int k = 0; k < 3; k++) sum += cov[r, k] * V[k, c];
                        U[r, c] = sum / sv[c];
                    }
                }
                else
                {
                    // Fill with a vector orthogonal to the already-built columns.
                    var e = new double[3];
                    e[c] = 1.0;
                    for (int prev = 0; prev < c; prev++)
                    {
                        double dot = U[0, prev] * e[0] + U[1, prev] * e[1] + U[2, prev] * e[2];
                        for (int r = 0; r < 3; r++) e[r] -= dot * U[r, prev];
                    }
                    double len = Math.Sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
                    if (len < 1e-9) { e[0] = 1; e[1] = 0; e[2] = 0; len = 1; }
                    for (int r = 0; r < 3; r++) U[r, c] = e[r] / len;
                }
            }

            // R = U * diag(1,1,d) * V^T, d chosen so det(R) = +1 (no reflections).
            double detU = Det3(U), detV = Det3(V);
            double d = (detU * detV) < 0 ? -1.0 : 1.0;

            R = new double[3, 3];
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++)
                {
                    double sum = 0;
                    for (int k = 0; k < 3; k++)
                    {
                        double sk = (k == 2) ? d : 1.0;
                        sum += U[r, k] * sk * V[c, k];
                    }
                    R[r, c] = sum;
                }

            traceS = sv[0] + sv[1] + (d < 0 ? -sv[2] : sv[2]);
        }

        static double Det3(double[,] m) =>
            m[0, 0] * (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1]) -
            m[0, 1] * (m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0]) +
            m[0, 2] * (m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]);

        static void JacobiEigen(double[,] a, out double[,] v, out double[] w)
        {
            var m = (double[,])a.Clone();
            v = new double[3, 3];
            for (int i = 0; i < 3; i++) v[i, i] = 1.0;

            for (int sweep = 0; sweep < 50; sweep++)
            {
                double off = m[0, 1] * m[0, 1] + m[0, 2] * m[0, 2] + m[1, 2] * m[1, 2];
                if (off < 1e-20) break;

                for (int p = 0; p < 2; p++)
                    for (int q = p + 1; q < 3; q++)
                    {
                        if (Math.Abs(m[p, q]) < 1e-18) continue;
                        double theta = (m[q, q] - m[p, p]) / (2.0 * m[p, q]);
                        double t = Math.Sign(theta) / (Math.Abs(theta) + Math.Sqrt(theta * theta + 1.0));
                        if (theta == 0.0) t = 1.0;
                        double c = 1.0 / Math.Sqrt(t * t + 1.0);
                        double s = t * c;

                        for (int k = 0; k < 3; k++)
                        {
                            double mkp = m[k, p], mkq = m[k, q];
                            m[k, p] = c * mkp - s * mkq;
                            m[k, q] = s * mkp + c * mkq;
                        }
                        for (int k = 0; k < 3; k++)
                        {
                            double mpk = m[p, k], mqk = m[q, k];
                            m[p, k] = c * mpk - s * mqk;
                            m[q, k] = s * mpk + c * mqk;
                        }
                        for (int k = 0; k < 3; k++)
                        {
                            double vkp = v[k, p], vkq = v[k, q];
                            v[k, p] = c * vkp - s * vkq;
                            v[k, q] = s * vkp + c * vkq;
                        }
                    }
            }

            w = new[] { m[0, 0], m[1, 1], m[2, 2] };
        }

        // ---- ICP ---------------------------------------------------------------------------------

        static Matrix4x4 SeedFromBounds(Vector3[] src, Vector3[] dst)
        {
            ComputeBounds(src, out Vector3 sMin, out Vector3 sMax);
            ComputeBounds(dst, out Vector3 dMin, out Vector3 dMax);

            Vector3 sSize = sMax - sMin, dSize = dMax - dMin;
            // Use the height axis (Y) as the scale reference: it is the best-conditioned extent
            // for a standing human and is unaffected by arm-pose differences.
            float s = sSize.y > 1e-6f ? dSize.y / sSize.y : 1f;

            Vector3 sc = (sMin + sMax) * 0.5f, dc = (dMin + dMax) * 0.5f;

            var m = Matrix4x4.identity;
            m.m00 = s; m.m11 = s; m.m22 = s;
            m.m03 = dc.x - s * sc.x;
            m.m13 = dc.y - s * sc.y;
            m.m23 = dc.z - s * sc.z;
            return m;
        }

        static Matrix4x4 Icp(Vector3[] src, Vector3[] dst, Matrix4x4 seed, int maxIterations,
                             out float rms, out int iterations)
        {
            var grid = new PointGrid(dst);

            // Subsample the source for speed; ICP converges fine on a few thousand points and the
            // final RMS is measured on the full set.
            int stride = Mathf.Max(1, src.Length / 6000);
            var sample = new List<Vector3>(src.Length / stride + 1);
            for (int i = 0; i < src.Length; i += stride) sample.Add(src[i]);

            Matrix4x4 m = seed;
            var moved = new Vector3[sample.Count];
            var corr = new Vector3[sample.Count];
            float prev = float.PositiveInfinity;
            iterations = 0;

            for (int it = 0; it < maxIterations; it++)
            {
                iterations = it + 1;
                for (int i = 0; i < sample.Count; i++)
                {
                    moved[i] = m.MultiplyPoint3x4(sample[i]);
                    corr[i] = grid.Nearest(moved[i]);
                }

                Matrix4x4 delta = Umeyama(moved, corr);
                m = delta * m;

                float err = 0f;
                for (int i = 0; i < sample.Count; i++)
                {
                    Vector3 p = m.MultiplyPoint3x4(sample[i]);
                    err += (p - grid.Nearest(p)).sqrMagnitude;
                }
                err = Mathf.Sqrt(err / sample.Count);

                if (prev - err < 1e-6f) { prev = err; break; }
                prev = err;
            }

            rms = Rms(src, grid, m);
            return m;
        }

        static float Rms(Vector3[] src, Vector3[] dst, Matrix4x4 m)
        {
            int n = Mathf.Min(src.Length, dst.Length);
            double sum = 0;
            for (int i = 0; i < n; i++)
                sum += (m.MultiplyPoint3x4(src[i]) - dst[i]).sqrMagnitude;
            return (float)Math.Sqrt(sum / Mathf.Max(1, n));
        }

        static float Rms(Vector3[] src, PointGrid grid, Matrix4x4 m)
        {
            int stride = Mathf.Max(1, src.Length / 8000);
            double sum = 0; int n = 0;
            for (int i = 0; i < src.Length; i += stride)
            {
                Vector3 p = m.MultiplyPoint3x4(src[i]);
                sum += (p - grid.Nearest(p)).sqrMagnitude;
                n++;
            }
            return (float)Math.Sqrt(sum / Mathf.Max(1, n));
        }

        static void ComputeBounds(Vector3[] pts, out Vector3 min, out Vector3 max)
        {
            min = new Vector3(float.MaxValue, float.MaxValue, float.MaxValue);
            max = new Vector3(float.MinValue, float.MinValue, float.MinValue);
            foreach (var p in pts) { min = Vector3.Min(min, p); max = Vector3.Max(max, p); }
        }

        // ---- Uniform-grid nearest-neighbour lookup ------------------------------------------------

        sealed class PointGrid
        {
            readonly Vector3[] m_Points;
            readonly Dictionary<long, List<int>> m_Cells = new();
            readonly float m_Cell;
            readonly Vector3 m_Min;

            public PointGrid(Vector3[] points)
            {
                m_Points = points;
                ComputeBounds(points, out m_Min, out Vector3 max);
                Vector3 size = max - m_Min;
                // ~4 points per cell on average.
                float vol = Mathf.Max(size.x * size.y * size.z, 1e-9f);
                m_Cell = Mathf.Max(Mathf.Pow(vol * 4f / Mathf.Max(points.Length, 1), 1f / 3f), 1e-4f);

                for (int i = 0; i < points.Length; i++)
                {
                    long k = Key(points[i]);
                    if (!m_Cells.TryGetValue(k, out var list))
                        m_Cells[k] = list = new List<int>(8);
                    list.Add(i);
                }
            }

            long Key(Vector3 p)
            {
                int x = Mathf.FloorToInt((p.x - m_Min.x) / m_Cell);
                int y = Mathf.FloorToInt((p.y - m_Min.y) / m_Cell);
                int z = Mathf.FloorToInt((p.z - m_Min.z) / m_Cell);
                return Key(x, y, z);
            }

            static long Key(int x, int y, int z) =>
                ((long)(x & 0x1FFFFF) << 42) | ((long)(y & 0x1FFFFF) << 21) | (long)(z & 0x1FFFFF);

            public Vector3 Nearest(Vector3 p)
            {
                int cx = Mathf.FloorToInt((p.x - m_Min.x) / m_Cell);
                int cy = Mathf.FloorToInt((p.y - m_Min.y) / m_Cell);
                int cz = Mathf.FloorToInt((p.z - m_Min.z) / m_Cell);

                int bestIdx = -1;
                float bestSq = float.PositiveInfinity;

                for (int ring = 0; ring < 24; ring++)
                {
                    bool any = false;
                    for (int dx = -ring; dx <= ring; dx++)
                        for (int dy = -ring; dy <= ring; dy++)
                            for (int dz = -ring; dz <= ring; dz++)
                            {
                                // Only the shell of this ring; inner cells were done already.
                                if (ring > 0 &&
                                    Mathf.Abs(dx) != ring && Mathf.Abs(dy) != ring && Mathf.Abs(dz) != ring)
                                    continue;
                                if (!m_Cells.TryGetValue(Key(cx + dx, cy + dy, cz + dz), out var list))
                                    continue;
                                any = true;
                                foreach (int i in list)
                                {
                                    float d = (m_Points[i] - p).sqrMagnitude;
                                    if (d < bestSq) { bestSq = d; bestIdx = i; }
                                }
                            }

                    // Once a hit exists, one extra ring is enough to guarantee correctness
                    // (the true nearest cannot be further than the ring boundary).
                    if (bestIdx >= 0 && Mathf.Sqrt(bestSq) <= ring * m_Cell)
                        break;
                    if (!any && ring > 12 && bestIdx >= 0)
                        break;
                }

                return bestIdx >= 0 ? m_Points[bestIdx] : p;
            }
        }

        // ---- Minimal OBJ vertex reader -------------------------------------------------------------

        public static bool TryReadObjVertices(string path, out Vector3[] vertices)
        {
            vertices = Array.Empty<Vector3>();
            if (string.IsNullOrEmpty(path) || !File.Exists(path))
                return false;

            var list = new List<Vector3>(1 << 16);
            var inv = CultureInfo.InvariantCulture;

            using var reader = new StreamReader(path);
            string line;
            while ((line = reader.ReadLine()) != null)
            {
                if (line.Length < 2 || line[0] != 'v' || line[1] != ' ')
                    continue;
                var parts = line.Split((char[])null, StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length < 4) continue;
                if (float.TryParse(parts[1], NumberStyles.Float, inv, out float x) &&
                    float.TryParse(parts[2], NumberStyles.Float, inv, out float y) &&
                    float.TryParse(parts[3], NumberStyles.Float, inv, out float z))
                {
                    list.Add(new Vector3(x, y, z));
                }
            }

            vertices = list.ToArray();
            return vertices.Length > 0;
        }
    }
}
