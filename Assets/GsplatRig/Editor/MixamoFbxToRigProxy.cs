// SPDX-License-Identifier: MIT

using System.Collections.Generic;
using System.IO;
using System.Linq;
using Unity.Collections;
using UnityEditor;
using UnityEngine;

namespace Gsplat.Rig.EditorTools
{
    // Bakes a RigProxyAsset from a Mixamo-rigged FBX (Humanoid). One-click menu:
    //   1. Select an imported FBX in the Project window (must have Animation Type = Humanoid).
    //   2. GsplatRig → Bake Rig Proxy from FBX.
    //   3. Output .rigproxy.asset + .rigproxy.bytes lands next to the FBX.
    //
    // Source-agnostic on purpose: this importer only reads SkinnedMeshRenderer + Transform
    // hierarchy + ModelImporter.humanDescription. Any rigged Humanoid FBX works; Mixamo
    // is just the recommended source for the MVP.
    public static class MixamoFbxToRigProxy
    {
        const string k_menuPath = "GsplatRig/Bake Rig Proxy from FBX";

        [MenuItem(k_menuPath, true)]
        static bool ValidateBake()
        {
            return TryGetFbxImporterFromSelection(out _, out _);
        }

        [MenuItem(k_menuPath, false, 100)]
        static void Bake()
        {
            if (!TryGetFbxImporterFromSelection(out var importer, out var assetPath))
            {
                EditorUtility.DisplayDialog(
                    "GsplatRig",
                    "Select an imported FBX (with Animation Type = Humanoid) in the Project window first.",
                    "OK");
                return;
            }

            if (importer.animationType != ModelImporterAnimationType.Human)
            {
                if (!EditorUtility.DisplayDialog(
                        "GsplatRig",
                        $"{Path.GetFileName(assetPath)} is not Humanoid.\n\n" +
                        "The bake will continue, but the resulting RigProxy will have an empty HumanDescription " +
                        "and won't drive Mecanim Humanoid clips. Set Animation Type = Humanoid in the FBX " +
                        "importer first if you want Mixamo / standard Humanoid clip retargeting.",
                        "Continue anyway",
                        "Cancel"))
                {
                    return;
                }
            }

            var fbxRoot = AssetDatabase.LoadAssetAtPath<GameObject>(assetPath);
            if (fbxRoot == null)
            {
                EditorUtility.DisplayDialog("GsplatRig", $"Failed to load FBX at {assetPath}", "OK");
                return;
            }

            var smr = fbxRoot.GetComponentInChildren<SkinnedMeshRenderer>(includeInactive: true);
            if (smr == null || smr.sharedMesh == null)
            {
                EditorUtility.DisplayDialog(
                    "GsplatRig",
                    $"No SkinnedMeshRenderer found in {Path.GetFileName(assetPath)}.",
                    "OK");
                return;
            }

            string defaultName = Path.GetFileNameWithoutExtension(assetPath) + ".rigproxy.asset";
            string defaultDir = Path.GetDirectoryName(assetPath) ?? "Assets";
            string outAssetPath = EditorUtility.SaveFilePanelInProject(
                "Save RigProxyAsset",
                defaultName,
                "asset",
                "Where should the .rigproxy.asset go?",
                defaultDir);
            if (string.IsNullOrEmpty(outAssetPath))
                return;

            BakeInternal(importer, smr, outAssetPath, FindUploadedObj(assetPath), k_defaultObjScale);
        }

        // Headless entry point, mirroring SmplxFitToRigProxy.BakeFromMeta so the Mixamo path can be
        // batch-driven (the menu path needs a Project-window selection and a save dialog).
        //
        // uploadedObjPath: the OBJ that was uploaded to Mixamo, i.e. the output of
        //   Tools/poisson_extract/extract_proxy.py. When supplied, proxy->scan is solved against it
        //   by MixamoProxyAligner and stored on the asset as an exact hint, which keeps the rig
        //   baker off its PCA fallback. Pass null to leave the hint unset (legacy behaviour).
        // sourceObjScale: converts the uploaded OBJ back to scan units. extract_proxy.py defaults to
        //   --output-scale 100 (metres -> centimetres), so the inverse is 0.01.
        public static RigProxyAsset BakeFromFbx(
            string fbxPath,
            string outAssetPath,
            string uploadedObjPath = null,
            float sourceObjScale = k_defaultObjScale)
        {
            if (AssetImporter.GetAtPath(fbxPath) is not ModelImporter importer)
            {
                Debug.LogError($"[GsplatRig] No ModelImporter at '{fbxPath}'.");
                return null;
            }

            var fbxRoot = AssetDatabase.LoadAssetAtPath<GameObject>(fbxPath);
            if (fbxRoot == null)
            {
                Debug.LogError($"[GsplatRig] Failed to load FBX at '{fbxPath}'.");
                return null;
            }

            var smr = fbxRoot.GetComponentInChildren<SkinnedMeshRenderer>(includeInactive: true);
            if (smr == null || smr.sharedMesh == null)
            {
                Debug.LogError($"[GsplatRig] No SkinnedMeshRenderer in '{fbxPath}'.");
                return null;
            }

            uploadedObjPath ??= FindUploadedObj(fbxPath);
            return BakeInternal(importer, smr, outAssetPath, uploadedObjPath, sourceObjScale);
        }

        // Conventional location for the OBJ that was uploaded to Mixamo: same basename, minus the
        // "_rigged" suffix Mixamo appends, under Tools/poisson_extract/mixamo_upload/.
        public static string FindUploadedObj(string fbxAssetPath)
        {
            string stem = Path.GetFileNameWithoutExtension(fbxAssetPath);
            foreach (var suffix in new[] { "_rigged", "_Rigged", "" })
            {
                if (suffix.Length > 0 && !stem.EndsWith(suffix)) continue;
                string bare = suffix.Length > 0 ? stem.Substring(0, stem.Length - suffix.Length) : stem;
                foreach (var candidate in new[] { $"{bare}.obj", $"{bare}_proxy.obj" })
                {
                    string p = Path.GetFullPath(Path.Combine(k_uploadDir, candidate));
                    if (File.Exists(p)) return p;
                }
            }
            return null;
        }

        const string k_uploadDir = "Tools/poisson_extract/mixamo_upload";

        // extract_proxy.py writes centimetres by default (--output-scale 100).
        const float k_defaultObjScale = 0.01f;

        static RigProxyAsset BakeInternal(
            ModelImporter importer,
            SkinnedMeshRenderer smr,
            string outAssetPath,
            string uploadedObjPath,
            float sourceObjScale)
        {
            var mesh = smr.sharedMesh;
            var bones = smr.bones;

            var vertices = mesh.vertices;
            var triangles = mesh.triangles;

            using var bpvNative = mesh.GetBonesPerVertex();
            using var weightsNative = mesh.GetAllBoneWeights();
            var bonesPerVertex = bpvNative.ToArray();
            var weights = weightsNative.ToArray();

            var bindPoses = mesh.bindposes;

            int boneCount = bones != null ? bones.Length : 0;
            if (boneCount == 0)
            {
                EditorUtility.DisplayDialog(
                    "GsplatRig",
                    "SkinnedMeshRenderer has no bones array set. Aborting.",
                    "OK");
                return null;
            }
            if (bindPoses == null || bindPoses.Length != boneCount)
            {
                EditorUtility.DisplayDialog(
                    "GsplatRig",
                    $"bindPoses length ({(bindPoses == null ? 0 : bindPoses.Length)}) does not match bones length ({boneCount}). Aborting.",
                    "OK");
                return null;
            }

            var (boneNames, parentIndices) = ExtractSkeleton(bones);

            var blobData = new RigProxyBlob.Data
            {
                Vertices = vertices,
                Triangles = triangles,
                BonesPerVertex = bonesPerVertex,
                Weights = weights,
                BindPoses = bindPoses,
            };
            byte[] blobBytes = RigProxyBlob.Pack(blobData);

            string outDir = Path.GetDirectoryName(outAssetPath);
            string outBase = Path.GetFileNameWithoutExtension(outAssetPath);
            if (outBase.EndsWith(".rigproxy"))
                outBase = outBase.Substring(0, outBase.Length - ".rigproxy".Length);
            string blobAssetPath = Path.Combine(outDir, outBase + ".rigproxy.bytes").Replace('\\', '/');

            File.WriteAllBytes(blobAssetPath, blobBytes);
            AssetDatabase.ImportAsset(blobAssetPath, ImportAssetOptions.ForceSynchronousImport);

            var blobAsset = AssetDatabase.LoadAssetAtPath<TextAsset>(blobAssetPath);
            if (blobAsset == null)
            {
                EditorUtility.DisplayDialog(
                    "GsplatRig",
                    $"Wrote {blobAssetPath} but Unity didn't import it as a TextAsset. Aborting.",
                    "OK");
                return null;
            }

            // ModelImporter.humanDescription is empty when Avatar Definition = "Create From This Model"
            // (the Humanoid mapping lives only in the auto-generated Avatar sub-asset). Fetch the
            // Avatar from the FBX's sub-assets directly so Phase 4 Mecanim retargeting has what it needs.
            string fbxPath = AssetDatabase.GetAssetPath(importer);
            var humanoidAvatar = AssetDatabase
                .LoadAllAssetsAtPath(fbxPath)
                .OfType<Avatar>()
                .FirstOrDefault(a => a.isValid && a.isHuman);
            if (humanoidAvatar == null)
            {
                Debug.LogWarning(
                    $"[GsplatRig] No valid Humanoid Avatar sub-asset found in {Path.GetFileName(fbxPath)}. " +
                    "Mecanim retargeting (Phase 4) will not work until the FBX importer is set to " +
                    "Animation Type = Humanoid with Avatar Definition = Create From This Model.");
            }

            var asset = ScriptableObject.CreateInstance<RigProxyAsset>();
            asset.Source = RigProxyAsset.SourceKind.MixamoFbx;
            asset.SourceAssetPath = fbxPath;
            asset.VertexCount = vertices.Length;
            asset.TriangleCount = triangles.Length / 3;
            asset.BoneCount = boneCount;
            asset.WeightEntryCount = weights.Length;
            asset.BoneNames = boneNames;
            asset.ParentIndices = parentIndices;
            asset.HumanDescription = importer.humanDescription;
            asset.HumanoidAvatar = humanoidAvatar;
            asset.DataBlob = blobAsset;

            // Solve proxy->scan against the OBJ that was uploaded to Mixamo, rather than leaving the
            // rig baker to guess it with PCA. The uploaded OBJ is the scan's own geometry (scaled),
            // so this recovers only what Mixamo and the FBX importer changed: a recentre and a unit
            // conversion. See MixamoProxyAligner for why the PCA fallback is biased.
            string alignNote;
            if (!string.IsNullOrEmpty(uploadedObjPath) &&
                MixamoProxyAligner.TrySolve(vertices, uploadedObjPath, sourceObjScale, out var align))
            {
                asset.HasProxyToScanHint = true;
                asset.ProxyToScanHint = align.ProxyToScan;
                alignNote = align.Report;

                if (align.RmsError > 0.05f)
                {
                    Debug.LogWarning(
                        $"[GsplatRig] proxy->scan alignment for {outBase} has a high residual " +
                        $"({align.RmsError * 100f:F1} cm RMS). Mixamo may have altered the mesh more than a " +
                        "similarity transform (decimation / hole filling). The bake will still run, but " +
                        "expect the Gaussians to sit off-surface. " + alignNote);
                }
            }
            else
            {
                alignNote = string.IsNullOrEmpty(uploadedObjPath)
                    ? "no uploaded OBJ found -> rig baker will fall back to PCA alignment (biased; " +
                      "put the extract_proxy.py output in Tools/poisson_extract/mixamo_upload/)"
                    : $"alignment against '{Path.GetFileName(uploadedObjPath)}' failed -> PCA fallback";
                Debug.LogWarning($"[GsplatRig] {outBase}: {alignNote}");
            }

            string assetPathRel = outAssetPath.Replace('\\', '/');
            AssetDatabase.CreateAsset(asset, assetPathRel);
            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();

            Debug.Log(
                $"[GsplatRig] Baked RigProxy from {Path.GetFileName(asset.SourceAssetPath)}: " +
                $"{asset.VertexCount} verts, {asset.TriangleCount} tris, {asset.BoneCount} bones, " +
                $"{asset.WeightEntryCount} weight entries, " +
                $"HumanoidAvatar={(humanoidAvatar != null ? humanoidAvatar.name : "<missing>")} " +
                $"→ {assetPathRel} (+ .bytes blob)\n  align: {alignNote}",
                asset);
            EditorGUIUtility.PingObject(asset);
            return asset;
        }

        static bool TryGetFbxImporterFromSelection(out ModelImporter importer, out string assetPath)
        {
            importer = null;
            assetPath = null;

            var obj = Selection.activeObject;
            if (obj == null)
                return false;

            string path = AssetDatabase.GetAssetPath(obj);
            if (string.IsNullOrEmpty(path))
                return false;

            var ext = Path.GetExtension(path).ToLowerInvariant();
            if (ext != ".fbx" && ext != ".obj" && ext != ".dae" && ext != ".gltf" && ext != ".glb")
                return false;

            importer = AssetImporter.GetAtPath(path) as ModelImporter;
            if (importer == null)
                return false;

            assetPath = path;
            return true;
        }

        static (string[] names, int[] parents) ExtractSkeleton(Transform[] bones)
        {
            int n = bones.Length;
            var names = new string[n];
            var parents = new int[n];

            var indexOf = new Dictionary<Transform, int>(n);
            for (int i = 0; i < n; i++)
            {
                names[i] = bones[i] != null ? bones[i].name : $"<null-bone-{i}>";
                if (bones[i] != null)
                    indexOf[bones[i]] = i;
            }

            for (int i = 0; i < n; i++)
            {
                parents[i] = -1;
                if (bones[i] == null) continue;
                var p = bones[i].parent;
                while (p != null)
                {
                    if (indexOf.TryGetValue(p, out int parentIdx))
                    {
                        parents[i] = parentIdx;
                        break;
                    }
                    p = p.parent;
                }
            }

            return (names, parents);
        }
    }
}
