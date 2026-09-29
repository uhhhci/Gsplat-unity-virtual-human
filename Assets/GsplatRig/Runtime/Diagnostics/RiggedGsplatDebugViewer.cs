// SPDX-License-Identifier: MIT

using UnityEngine;

namespace Gsplat.Rig.Diagnostics
{
    // Visualises a RiggedGsplatAsset in the Scene view by reconstructing each Gaussian's
    // position from its triangle binding:
    //
    //   p_proxy = bary_u * v1 + bary_v * v2 + bary_w * v0  +  normalOffset * triangle_normal
    //   p_world = transform.localToWorld * proxy_to_scan * p_proxy
    //
    // Drop on the same GameObject as the GsplatRenderer (or any sibling that uses the same
    // transform). With the bake correct, the dots should overlap the PLY Gaussian render
    // within ~mm. If they drift, the proxy_to_scan alignment is off — re-bake with
    // "Override with manual proxy->scan transform" in the baker window.
    [ExecuteAlways]
    public class RiggedGsplatDebugViewer : MonoBehaviour
    {
        public RiggedGsplatAsset Rigged;

        [Header("Display")]
        public bool DrawReconstructedGaussians = true;
        [Range(0f, 1f)] public float DrawFraction = 0.10f;
        public float PointSize = 0.005f;
        public Color PointColor = new Color(0.2f, 1.0f, 0.4f, 1.0f);
        public bool DrawProxyMeshOverlay = false;
        public Color ProxyOverlayColor = new Color(0.4f, 0.7f, 1.0f, 0.25f);

        [Header("Color by |normalOffset|")]
        // Off: every dot uses PointColor. On: dots are coloured from PointColor (near) to
        // FarColor (far) by |normalOffset|, with anything beyond OutlierThreshold drawn red.
        // Useful for spotting Gaussians that are far from any proxy triangle (background, noise,
        // missing-feet artefacts) and shouldn't be trusted under skinning.
        public bool ColorByOffset = false;
        public float NearOffset = 0.005f;   // ≤ this offset: PointColor
        public float FarOffset = 0.05f;     // ≥ this offset: FarColor
        public Color FarColor = new Color(1.0f, 0.7f, 0.1f, 1.0f);
        public float OutlierThreshold = 0.15f;
        public Color OutlierColor = new Color(1.0f, 0.1f, 0.1f, 1.0f);

        [Header("Outlier hide")]
        // Skip drawing dots whose |normalOffset| exceeds this. Useful for hiding the floor/back-
        // ground tail and seeing only well-bound body Gaussians.
        public bool HideOutliers = false;
        public float HideAbove = 0.20f;

        [ContextMenu("Print Diagnostics")]
        void PrintDiagnostics()
        {
            if (Rigged == null) { Debug.LogWarning("[RiggedGsplatDebugViewer] No Rigged assigned."); return; }
            if (!EnsureLoaded())
            {
                Debug.LogError($"[RiggedGsplatDebugViewer] {Rigged.name}: failed to load blobs " +
                               $"(proxy or rigged-gsplat blob missing).");
                return;
            }

            int n = m_rig.TriIndex.Length;
            int triCount = m_proxy.Triangles.Length / 3;
            var abs = new float[n];
            double sumAbsOffset = 0;
            float maxAbsOffset = 0;
            for (int i = 0; i < n; i++)
            {
                float ao = Mathf.Abs(m_rig.NormalOffset[i]);
                abs[i] = ao;
                sumAbsOffset += ao;
                if (ao > maxAbsOffset) maxAbsOffset = ao;
            }
            System.Array.Sort(abs);
            float Percentile(float p)
            {
                int idx = Mathf.Clamp(Mathf.RoundToInt((n - 1) * p), 0, n - 1);
                return abs[idx];
            }

            int outliersBeyond5cm = 0, outliersBeyond15cm = 0;
            for (int i = 0; i < n; i++)
            {
                if (abs[i] > 0.05f) outliersBeyond5cm++;
                if (abs[i] > 0.15f) outliersBeyond15cm++;
            }

            var t = (Vector3)Rigged.ProxyToScanTransform.GetColumn(3);
            Debug.Log(
                $"[RiggedGsplatDebugViewer] {Rigged.name}\n" +
                $"  Gaussians: {n:N0}   Proxy triangles: {triCount:N0}\n" +
                $"  ProxyToScanTransform translate: {t}\n" +
                $"  |normalOffset| (proxy-space, m): mean={sumAbsOffset / n:F4}  max={maxAbsOffset:F4}\n" +
                $"     percentiles: p50={Percentile(0.50f):F4}  p90={Percentile(0.90f):F4}  p99={Percentile(0.99f):F4}\n" +
                $"     outliers: > 5cm = {outliersBeyond5cm:N0} ({100.0 * outliersBeyond5cm / n:F1}%)   " +
                $"> 15cm = {outliersBeyond15cm:N0} ({100.0 * outliersBeyond15cm / n:F1}%)\n" +
                $"  SourceGsplat: {(Rigged.SourceGsplat != null ? Rigged.SourceGsplat.name : "<null>")}\n" +
                $"  RigProxy:     {(Rigged.RigProxy != null ? Rigged.RigProxy.name : "<null>")}",
                this);
        }

        RiggedGsplatAsset m_cachedRigged;
        TextAsset m_cachedRiggedBlob;
        RigProxyAsset m_cachedProxy;
        TextAsset m_cachedProxyBlob;
        RiggedGsplatBlob.Data m_rig;
        RigProxyBlob.Data m_proxy;
        bool m_loaded;

        void OnValidate() => Invalidate();
        void OnEnable() => Invalidate();

        void Invalidate()
        {
            m_loaded = false;
            m_cachedRigged = null;
            m_cachedProxy = null;
            m_cachedRiggedBlob = null;
            m_cachedProxyBlob = null;
            m_rig = default;
            m_proxy = default;
        }

        bool EnsureLoaded()
        {
            if (Rigged == null || Rigged.RigProxy == null) { m_loaded = false; return false; }
            if (m_loaded
                && m_cachedRigged == Rigged
                && m_cachedRiggedBlob == Rigged.DataBlob
                && m_cachedProxy == Rigged.RigProxy
                && m_cachedProxyBlob == Rigged.RigProxy.DataBlob)
                return true;

            bool ok = Rigged.TryLoad(out m_rig) && Rigged.RigProxy.TryLoad(out m_proxy);
            m_loaded = ok;
            m_cachedRigged = Rigged;
            m_cachedRiggedBlob = Rigged.DataBlob;
            m_cachedProxy = Rigged.RigProxy;
            m_cachedProxyBlob = Rigged.RigProxy.DataBlob;
            return ok;
        }

        void OnDrawGizmos()
        {
            if (!EnsureLoaded()) return;

            var localToWorld = transform.localToWorldMatrix;
            var proxyToScan = Rigged.ProxyToScanTransform;
            // proxy mesh-local -> scan(PLY)-local -> world.
            var proxyToWorld = localToWorld * proxyToScan;

            if (DrawProxyMeshOverlay)
                DrawProxyOverlay(proxyToWorld);

            if (DrawReconstructedGaussians)
                DrawReconstructed(proxyToWorld);
        }

        void DrawReconstructed(Matrix4x4 proxyToWorld)
        {
            var verts = m_proxy.Vertices;
            var tris = m_proxy.Triangles;
            var triIndex = m_rig.TriIndex;
            var bary = m_rig.Bary;
            var off = m_rig.NormalOffset;

            int n = triIndex.Length;
            float frac = Mathf.Clamp01(DrawFraction);
            int stride = frac > 0f ? Mathf.Max(1, Mathf.RoundToInt(1f / frac)) : n;

            float invSpan = (FarOffset - NearOffset) > 1e-6f ? 1f / (FarOffset - NearOffset) : 0f;

            for (int i = 0; i < n; i += stride)
            {
                float ao = Mathf.Abs(off[i]);
                if (HideOutliers && ao > HideAbove) continue;

                int t = (int)triIndex[i];
                if (t < 0 || t * 3 + 2 >= tris.Length) continue;
                int i0 = tris[t * 3 + 0];
                int i1 = tris[t * 3 + 1];
                int i2 = tris[t * 3 + 2];
                if (i0 < 0 || i1 < 0 || i2 < 0) continue;
                if (i0 >= verts.Length || i1 >= verts.Length || i2 >= verts.Length) continue;

                Vector3 v0 = verts[i0];
                Vector3 v1 = verts[i1];
                Vector3 v2 = verts[i2];
                float u = bary[i].x;
                float v = bary[i].y;
                Vector3 onTri = v0 + (v1 - v0) * u + (v2 - v0) * v;

                Vector3 normal = Vector3.Cross(v1 - v0, v2 - v0).normalized;
                Vector3 pProxy = onTri + normal * off[i];

                Vector3 pWorld = proxyToWorld.MultiplyPoint3x4(pProxy);

                Color c = PointColor;
                if (ColorByOffset)
                {
                    if (ao >= OutlierThreshold)
                        c = OutlierColor;
                    else
                    {
                        float t01 = Mathf.Clamp01((ao - NearOffset) * invSpan);
                        c = Color.Lerp(PointColor, FarColor, t01);
                    }
                }
                Gizmos.color = c;
                Gizmos.DrawSphere(pWorld, PointSize);
            }
        }

        void DrawProxyOverlay(Matrix4x4 proxyToWorld)
        {
            var verts = m_proxy.Vertices;
            var tris = m_proxy.Triangles;
            Gizmos.color = ProxyOverlayColor;
            for (int i = 0; i + 2 < tris.Length; i += 3)
            {
                int i0 = tris[i], i1 = tris[i + 1], i2 = tris[i + 2];
                if (i0 < 0 || i1 < 0 || i2 < 0) continue;
                if (i0 >= verts.Length || i1 >= verts.Length || i2 >= verts.Length) continue;
                Vector3 p0 = proxyToWorld.MultiplyPoint3x4(verts[i0]);
                Vector3 p1 = proxyToWorld.MultiplyPoint3x4(verts[i1]);
                Vector3 p2 = proxyToWorld.MultiplyPoint3x4(verts[i2]);
                Gizmos.DrawLine(p0, p1);
                Gizmos.DrawLine(p1, p2);
                Gizmos.DrawLine(p2, p0);
            }
        }
    }
}
