// SPDX-License-Identifier: MIT

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Gsplat.Rig;
using UnityEditor;
using UnityEngine;

namespace Gsplat.Rig.EditorTools
{
    // SMPL-X ingestion path. Reads a rig package exported by Tools/smplx_fit/export_rig.py
    //   <base>.smplxrig.json  — metadata: counts, joint names/parents, Humanoid bone map
    //   <base>.smplxrig.bin   — binary: rest mesh verts/faces, top-4 skin weights,
    //                            per-joint rest world transforms (pos + xyzw quaternion)
    // and produces, next to the json:
    //   <base>.rigproxy.asset (+ .rigproxy.bytes)  — a RigProxyAsset identical in shape to the
    //                                                 Mixamo path's output (Source = SmplxFit)
    //   <base>.smplxskeleton.prefab                 — the joint hierarchy + Animator + Humanoid
    //                                                 Avatar, to drop in the scene as SkeletonRoot
    //
    // Everything is authored in the SAME coordinate frame as the PLY scan (export_rig.py bakes the
    // fit's scale*R + t into the mesh + joints). So when you bake the RiggedGsplat, use the manual
    // proxy->scan override with IDENTITY transform — there is no PCA alignment step to misfire.
    //
    // Usage:
    //   1. Run Tools/smplx_fit/fit_smplx.py then export_rig.py (see Tools/smplx_fit/README.md).
    //   2. Select the <base>.smplxrig.json file in the Project window.
    //   3. GsplatRig -> Bake Rig Proxy from SMPL-X Fit.
    public static class SmplxFitToRigProxy
    {
        const string k_menuPath = "GsplatRig/Bake Rig Proxy from SMPL-X Fit";

        // ---- JSON schema (mirrors export_rig.py) ----
        [Serializable] class HumanBonePair { public string joint; public string bone; }

        [Serializable] class RigMeta
        {
            public string format;
            public int version;
            public string binFile;
            public int vertexCount;
            public int triangleCount;
            public int jointCount;
            public int maxInfluences;
            public string[] jointNames;
            public int[] jointParents;
            public HumanBonePair[] humanBones;
            public float[] proxyToScanR;   // row-major 3x3 (optional)
            public float[] proxyToScanT;   // 3 (optional)
            public int expressionCount;            // 0 = no basis (SXRG v1)
            public int expressionVertCount;
            public float expressionMaxDisplacement;
            public bool hasTposeJoints;            // true = the blob carries a T-pose reference (SXRG v3)
            public string sourceFit;
        }

        // Always enabled. Resolves the .smplxrig.json from the current selection, or falls back
        // to a file picker — so a non-matching selection never silently greys the menu out.
        [MenuItem(k_menuPath, false, 101)]
        static void Bake()
        {
            string metaAssetPath = ResolveMetaAssetPath();
            if (string.IsNullOrEmpty(metaAssetPath))
                return;

            try
            {
                BakeInternal(metaAssetPath);
            }
            catch (Exception e)
            {
                Debug.LogException(e);
                EditorUtility.DisplayDialog("GsplatRig", $"SMPL-X rig import failed:\n{e.Message}", "OK");
            }
            finally
            {
                EditorUtility.ClearProgressBar();
            }
        }

        // Headless entry point. Same work the menu item does, but takes the .smplxrig.json path
        // directly so batch tooling (LhmShowcaseBuilder, `-executeMethod`) can drive it without a
        // Project-window selection or a file picker. Throws on malformed input.
        public static void BakeFromMeta(string metaAssetPath) => BakeInternal(metaAssetPath);

        static void BakeInternal(string metaAssetPath)
        {
            string metaFullPath = Path.GetFullPath(metaAssetPath);
            string dirFull = Path.GetDirectoryName(metaFullPath);
            string dirAsset = Path.GetDirectoryName(metaAssetPath).Replace('\\', '/');

            var meta = JsonUtility.FromJson<RigMeta>(File.ReadAllText(metaFullPath));
            if (meta == null || meta.format != "smplxrig")
                throw new InvalidDataException($"{Path.GetFileName(metaAssetPath)} is not a smplxrig metadata file.");

            string binFull = Path.Combine(dirFull, meta.binFile);
            if (!File.Exists(binFull))
                throw new FileNotFoundException($"Companion binary not found: {meta.binFile}");

            EditorUtility.DisplayProgressBar("SMPL-X Rig Import", "Reading binary blob...", 0.1f);
            ReadBin(binFull, meta,
                out Vector3[] vertices, out int[] triangles,
                out int[] boneIdx4, out float[] boneW4,
                out Vector3[] jointPos, out Quaternion[] jointRot,
                out int exprCount, out int[] exprVertIdx, out Vector3[] exprOffsets,
                out Vector3[] jointPosTpose);

            int J = meta.jointCount;
            int V = meta.vertexCount;
            int mi = meta.maxInfluences;

            // ---- 1) Build the joint hierarchy in the scene (temporary; used to derive bind poses,
            //         the prefab, and the Humanoid Avatar). Authored in scan/PLY world space. ----
            EditorUtility.DisplayProgressBar("SMPL-X Rig Import", "Building skeleton...", 0.3f);
            string baseName = Path.GetFileName(metaAssetPath);
            baseName = StripSuffix(baseName, ".smplxrig.json");

            var root = new GameObject(baseName + "_SmplxSkeleton");
            root.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            root.transform.localScale = Vector3.one;

            var jointGO = new GameObject[J];
            for (int j = 0; j < J; j++)
                jointGO[j] = new GameObject(meta.jointNames[j]);
            for (int j = 0; j < J; j++)
            {
                int p = meta.jointParents[j];
                Transform parent = (p >= 0 && p < J) ? jointGO[p].transform : root.transform;
                jointGO[j].transform.SetParent(parent, worldPositionStays: false);
                jointGO[j].transform.SetPositionAndRotation(jointPos[j], jointRot[j]); // world-space
                jointGO[j].transform.localScale = Vector3.one;
            }

            // ---- 2) Bind poses: proxy-mesh-local (== root-local) -> bone-local at rest.
            //         meshRoot == root (identity), so bindPose[i] = bone.worldToLocalMatrix * root.l2w. ----
            var bindPoses = new Matrix4x4[J];
            Matrix4x4 meshL2W = root.transform.localToWorldMatrix;
            for (int j = 0; j < J; j++)
                bindPoses[j] = jointGO[j].transform.worldToLocalMatrix * meshL2W;

            // ---- 3) Skinning weights -> RigProxyBlob layout (fixed `mi` influences per vertex). ----
            var bonesPerVertex = new byte[V];
            var weights = new BoneWeight1[V * mi];
            for (int v = 0; v < V; v++)
            {
                bonesPerVertex[v] = (byte)mi;
                for (int k = 0; k < mi; k++)
                {
                    weights[v * mi + k] = new BoneWeight1
                    {
                        boneIndex = boneIdx4[v * mi + k],
                        weight = boneW4[v * mi + k],
                    };
                }
            }

            // ---- 4) HumanDescription + Humanoid Avatar (best-effort). ----
            //
            // Built from the T-POSE, not from the pose the rest of this import uses. Unity treats
            // the skeleton's current pose as the character's T-pose and expresses every retargeted
            // clip relative to it, so a rig whose rest pose is the subject's own stance (anything
            // fitted with --fit-pose on a non-T-posed scan) miscalibrates the avatar — measured on
            // a captured A-pose figure, both wrists retargeted across the body's midline, arms folded
            // behind the back, with the avatar still reporting itself valid.
            //
            // The skeleton is posed to the T-pose only for the duration of the avatar build. Bind
            // poses are already computed above, and the prefab is saved afterwards from the restored
            // fitted pose — which has to stay, because it is the pose the Gaussians are bound to.
            EditorUtility.DisplayProgressBar("SMPL-X Rig Import", "Building Humanoid Avatar...", 0.6f);
            bool tposeReference = ApplyTposeIfAvailable(jointGO, jointPosTpose, meta, baseName);
            var humanDescription = BuildHumanDescription(root, jointGO, meta);
            Avatar avatar = null;
            try
            {
                avatar = AvatarBuilder.BuildHumanAvatar(root, humanDescription);
                if (avatar == null || !avatar.isValid)
                {
                    Debug.LogWarning(
                        "[GsplatRig] SMPL-X Humanoid Avatar built but is INVALID. The skeleton prefab " +
                        "still works for manual bone posing; Mecanim Humanoid clip retargeting will not. " +
                        "The skeleton is authored Y-up, so the usual orientation cause is ruled out — " +
                        "check the Console for a specific bone/T-pose complaint from AvatarBuilder.");
                }
                else
                {
                    avatar.name = baseName + "_Avatar";
                }
            }
            catch (Exception e)
            {
                Debug.LogWarning($"[GsplatRig] AvatarBuilder threw; continuing without a Humanoid Avatar. " +
                                 $"Manual bone posing still works. {e.Message}");
            }

            // Back into the fitted pose before anything else reads the hierarchy: the prefab is saved
            // from it, and it is the pose the proxy mesh and the bind poses are in.
            if (tposeReference)
                for (int j = 0; j < J; j++)
                    jointGO[j].transform.SetPositionAndRotation(jointPos[j], jointRot[j]);

            // ---- 5) Pack + write the RigProxy blob, then create the RigProxyAsset. ----
            EditorUtility.DisplayProgressBar("SMPL-X Rig Import", "Writing assets...", 0.85f);
            var blobData = new RigProxyBlob.Data
            {
                Vertices = vertices,
                Triangles = triangles,
                BonesPerVertex = bonesPerVertex,
                Weights = weights,
                BindPoses = bindPoses,
                ExpressionComponentCount = exprCount,
                ExpressionVertIndices = exprVertIdx,
                ExpressionOffsets = exprOffsets,
            };
            byte[] blobBytes = RigProxyBlob.Pack(blobData);

            string rigProxyPath = $"{dirAsset}/{baseName}.rigproxy.asset";
            string blobPath = $"{dirAsset}/{baseName}.rigproxy.bytes";
            File.WriteAllBytes(Path.GetFullPath(blobPath), blobBytes);
            AssetDatabase.ImportAsset(blobPath, ImportAssetOptions.ForceSynchronousImport);
            var blobTextAsset = AssetDatabase.LoadAssetAtPath<TextAsset>(blobPath);
            if (blobTextAsset == null)
                throw new InvalidDataException($"Wrote {blobPath} but Unity didn't import it as a TextAsset.");

            var asset = ScriptableObject.CreateInstance<RigProxyAsset>();
            asset.Source = RigProxyAsset.SourceKind.SmplxFit;
            asset.SourceAssetPath = metaAssetPath;
            asset.VertexCount = V;
            asset.TriangleCount = meta.triangleCount;
            asset.BoneCount = J;
            asset.WeightEntryCount = weights.Length;
            asset.BoneNames = (string[])meta.jointNames.Clone();
            asset.ParentIndices = (int[])meta.jointParents.Clone();
            asset.HumanDescription = humanDescription;
            asset.ExpressionComponentCount = exprCount;
            asset.ExpressionVertCount = exprVertIdx?.Length ?? 0;
            asset.ExpressionMaxDisplacement = meta.expressionMaxDisplacement;
            if (TryBuildProxyToScan(meta, out Matrix4x4 proxyToScan))
            {
                asset.HasProxyToScanHint = true;
                asset.ProxyToScanHint = proxyToScan;
            }
            asset.DataBlob = blobTextAsset;

            AssetDatabase.CreateAsset(asset, rigProxyPath);
            if (avatar != null && avatar.isValid)
            {
                AssetDatabase.AddObjectToAsset(avatar, asset);
                asset.HumanoidAvatar = avatar;
            }
            AssetDatabase.SaveAssets();

            // ---- 6) Wire the Animator on the skeleton root, save the prefab. ----
            var animator = root.AddComponent<Animator>();
            if (avatar != null && avatar.isValid)
                animator.avatar = avatar;

            string prefabPath = $"{dirAsset}/{baseName}.smplxskeleton.prefab";
            PrefabUtility.SaveAsPrefabAsset(root, prefabPath);

            EditorUtility.SetDirty(asset);
            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();

            UnityEngine.Object.DestroyImmediate(root);

            Debug.Log(
                $"[GsplatRig] Imported SMPL-X rig '{baseName}': {V:N0} verts, {meta.triangleCount:N0} tris, " +
                $"{J} joints, top-{mi} weights. " +
                $"Expression={(exprCount > 0 ? $"{exprCount} comps over {exprVertIdx.Length} verts" : "none")}. " +
                $"Avatar={(avatar != null && avatar.isValid ? avatar.name : "<none/invalid>")}.\n" +
                $"  RigProxy: {rigProxyPath}\n  Skeleton prefab: {prefabPath}\n" +
                $"  NEXT: GsplatRig -> Bake Rigged Gsplat, pair this RigProxy with the GsplatAsset for " +
                $"the same subject, and tick 'Use RigProxy's stored proxy->scan (SMPL-X)'. The proxy is " +
                $"authored Y-up; the scan placement is carried by the stored transform.",
                asset);
            EditorGUIUtility.PingObject(asset);
        }

        // Rigid proxy->scan transform from the metadata (scale folded into the mesh):
        //   x_scan = R * x_proxy + t.  Returns false if the metadata omits it (older exports).
        static bool TryBuildProxyToScan(RigMeta meta, out Matrix4x4 m)
        {
            m = Matrix4x4.identity;
            if (meta.proxyToScanR == null || meta.proxyToScanR.Length != 9 ||
                meta.proxyToScanT == null || meta.proxyToScanT.Length != 3)
                return false;

            float[] R = meta.proxyToScanR; // row-major
            float[] t = meta.proxyToScanT;
            m.m00 = R[0]; m.m01 = R[1]; m.m02 = R[2]; m.m03 = t[0];
            m.m10 = R[3]; m.m11 = R[4]; m.m12 = R[5]; m.m13 = t[1];
            m.m20 = R[6]; m.m21 = R[7]; m.m22 = R[8]; m.m23 = t[2];
            m.m30 = 0f;   m.m31 = 0f;   m.m32 = 0f;   m.m33 = 1f;
            return true;
        }

        // Poses the skeleton into the T-pose the rig package carries (SXRG v3), so the Humanoid Avatar
        // is calibrated against it rather than against the subject's fitted stance. Joint rotations
        // are the identity at zero pose, which is exactly what makes it a usable reference. Returns
        // false when the package has no T-pose section — every figure fitted at zero pose (all LHM and
        // Midjourney figures), whose rest pose already IS the T-pose.
        static bool ApplyTposeIfAvailable(GameObject[] jointGO, Vector3[] jointPosTpose, RigMeta meta,
                                          string baseName)
        {
            if (jointPosTpose == null)
            {
                if (meta.hasTposeJoints)
                    Debug.LogWarning($"[GsplatRig] {baseName}: the .smplxrig.json says it has T-pose joints " +
                                     "but the .bin carries none. Re-export the rig package.");
                return false;
            }

            float before = ArmDropDeg(jointGO);
            // Index order is SMPL-X kintree order, so a parent is always placed before its children.
            for (int j = 0; j < jointGO.Length; j++)
                jointGO[j].transform.SetPositionAndRotation(jointPosTpose[j], Quaternion.identity);

            Debug.Log($"[GsplatRig] {baseName}: calibrating the Humanoid Avatar against the rig's T-pose. " +
                      $"Its fitted rest pose hangs the arms {before:F1} deg below horizontal " +
                      $"({ArmDropDeg(jointGO):F1} deg in the T-pose); Unity would otherwise have read the " +
                      "fitted stance as the T-pose and retargeted every Humanoid clip relative to it.");
            return true;
        }

        // How far the upper arms hang below horizontal in whatever pose the skeleton is in now.
        static float ArmDropDeg(GameObject[] jointGO)
        {
            Transform Find(string n) => jointGO.FirstOrDefault(g => g.name == n)?.transform;
            var shoulder = Find("left_shoulder");
            var wrist = Find("left_wrist");
            if (shoulder == null || wrist == null) return 0f;

            Vector3 arm = wrist.position - shoulder.position;
            Vector3 flat = new Vector3(arm.x, 0f, arm.z);
            return arm.sqrMagnitude < 1e-8f || flat.sqrMagnitude < 1e-8f ? 0f : Vector3.Angle(arm, flat);
        }

        static HumanDescription BuildHumanDescription(GameObject root, GameObject[] jointGO, RigMeta meta)
        {
            var skeleton = new List<SkeletonBone>(jointGO.Length + 1)
            {
                new SkeletonBone
                {
                    name = root.name,
                    position = Vector3.zero,
                    rotation = Quaternion.identity,
                    scale = Vector3.one,
                },
            };
            for (int j = 0; j < jointGO.Length; j++)
            {
                var tr = jointGO[j].transform;
                skeleton.Add(new SkeletonBone
                {
                    name = jointGO[j].name,
                    position = tr.localPosition,
                    rotation = tr.localRotation,
                    scale = tr.localScale,
                });
            }

            var human = new List<HumanBone>();
            if (meta.humanBones != null)
            {
                foreach (var pair in meta.humanBones)
                {
                    if (string.IsNullOrEmpty(pair.joint) || string.IsNullOrEmpty(pair.bone)) continue;
                    if (!Enum.TryParse<HumanBodyBones>(pair.bone, out var hbb)) continue;
                    if ((int)hbb < 0 || (int)hbb >= HumanTrait.BoneCount) continue;
                    // HumanBone.humanName must be the canonical HumanTrait name (inserts spaces for
                    // finger bones, e.g. "Left Thumb Proximal"); deriving it from the enum guarantees a match.
                    string humanName = HumanTrait.BoneName[(int)hbb];
                    var hb = new HumanBone { humanName = humanName, boneName = pair.joint };
                    hb.limit.useDefaultValues = true;
                    human.Add(hb);
                }
            }

            return new HumanDescription
            {
                skeleton = skeleton.ToArray(),
                human = human.ToArray(),
                upperArmTwist = 0.5f,
                lowerArmTwist = 0.5f,
                upperLegTwist = 0.5f,
                lowerLegTwist = 0.5f,
                armStretch = 0.05f,
                legStretch = 0.05f,
                feetSpacing = 0.0f,
                hasTranslationDoF = false,
            };
        }

        static void ReadBin(string binFull, RigMeta meta,
            out Vector3[] vertices, out int[] triangles,
            out int[] boneIdx4, out float[] boneW4,
            out Vector3[] jointPos, out Quaternion[] jointRot,
            out int exprCount, out int[] exprVertIdx, out Vector3[] exprOffsets,
            out Vector3[] jointPosTpose)
        {
            using var fs = File.OpenRead(binFull);
            using var r = new BinaryReader(fs);

            var magic = r.ReadBytes(4);
            if (magic.Length != 4 || magic[0] != (byte)'S' || magic[1] != (byte)'X' ||
                magic[2] != (byte)'R' || magic[3] != (byte)'G')
                throw new InvalidDataException("smplxrig.bin: bad magic (expected 'SXRG').");
            uint version = r.ReadUInt32();
            // v1 = body only; v2 appends the sparse facial expression basis; v3 appends the T-pose
            // joint positions used as the Humanoid Avatar's reference pose. Rig packages exported
            // before each of those stay readable.
            if (version != 1 && version != 2 && version != 3)
                throw new InvalidDataException($"smplxrig.bin: unsupported version {version}.");
            int V = r.ReadInt32();
            int F = r.ReadInt32();
            int J = r.ReadInt32();
            if (V != meta.vertexCount || F != meta.triangleCount || J != meta.jointCount)
                throw new InvalidDataException("smplxrig.bin: header counts disagree with the .json metadata.");

            int mi = meta.maxInfluences;

            vertices = new Vector3[V];
            for (int i = 0; i < V; i++)
                vertices[i] = new Vector3(r.ReadSingle(), r.ReadSingle(), r.ReadSingle());

            triangles = new int[F * 3];
            for (int i = 0; i < F * 3; i++)
                triangles[i] = r.ReadInt32();

            boneIdx4 = new int[V * mi];
            for (int i = 0; i < V * mi; i++)
                boneIdx4[i] = r.ReadInt32();

            boneW4 = new float[V * mi];
            for (int i = 0; i < V * mi; i++)
                boneW4[i] = r.ReadSingle();

            jointPos = new Vector3[J];
            for (int j = 0; j < J; j++)
                jointPos[j] = new Vector3(r.ReadSingle(), r.ReadSingle(), r.ReadSingle());

            // Stored as (x, y, z, w) — Unity Quaternion field order.
            jointRot = new Quaternion[J];
            for (int j = 0; j < J; j++)
                jointRot[j] = new Quaternion(r.ReadSingle(), r.ReadSingle(), r.ReadSingle(), r.ReadSingle());

            // ---- v2: sparse facial expression basis ----
            exprCount = 0;
            exprVertIdx = null;
            exprOffsets = null;
            jointPosTpose = null;
            if (version < 2) return;

            int N = r.ReadInt32();
            int M = r.ReadInt32();
            if (N <= 0 || M <= 0)
            {
                // No basis, but a v3 blob still carries the T-pose section after this header.
                ReadTposeJoints(r, version, J, ref jointPosTpose);
                return;
            }
            if (meta.expressionCount != 0 && meta.expressionCount != N)
                throw new InvalidDataException(
                    $"smplxrig.bin: expressionCount {N} disagrees with the .json's {meta.expressionCount}.");

            exprVertIdx = new int[M];
            for (int i = 0; i < M; i++)
            {
                int vi = r.ReadInt32();
                if (vi < 0 || vi >= V)
                    throw new InvalidDataException(
                        $"smplxrig.bin: expression vertex index {vi} out of range [0,{V}).");
                exprVertIdx[i] = vi;
            }

            // Layout is [vert][component][xyz], matching export_rig.py's transpose.
            exprOffsets = new Vector3[M * N];
            for (int i = 0; i < exprOffsets.Length; i++)
                exprOffsets[i] = new Vector3(r.ReadSingle(), r.ReadSingle(), r.ReadSingle());

            exprCount = N;

            ReadTposeJoints(r, version, J, ref jointPosTpose);
        }

        // ---- v3: the same body at ZERO pose, for the Humanoid Avatar's reference pose ----
        //
        // Unity reads whatever pose a skeleton is in as the character's T-pose when it builds the
        // avatar, and every retargeted clip is expressed relative to that. A rig fitted with
        // --fit-pose rests in the subject's own stance, so without this the avatar is calibrated
        // against, for one captured A-pose figure, arms hanging 42 deg below horizontal — which retargets
        // both wrists across the body's midline and reports the avatar valid while doing it.
        // Only rotations of the reference change; positions are read here, and at zero pose every
        // joint's global rotation is the identity by construction.
        static void ReadTposeJoints(BinaryReader r, uint version, int J, ref Vector3[] jointPosTpose)
        {
            if (version < 3) return;
            var t = new Vector3[J];
            for (int j = 0; j < J; j++)
                t[j] = new Vector3(r.ReadSingle(), r.ReadSingle(), r.ReadSingle());
            jointPosTpose = t;
        }

        // Returns a project-relative path to a *.smplxrig.json, or null if the user cancels.
        // Prefers the current selection; otherwise opens a file picker.
        static string ResolveMetaAssetPath()
        {
            if (TryGetMetaPathFromSelection(out string sel))
                return sel;

            string startDir = "Assets/GsplatRig/Fits";
            if (!Directory.Exists(startDir)) startDir = "Assets";
            string abs = EditorUtility.OpenFilePanel(
                "Select a *.smplxrig.json (rig package from export_rig.py)", startDir, "json");
            if (string.IsNullOrEmpty(abs))
                return null;

            abs = abs.Replace('\\', '/');
            if (!abs.EndsWith(".smplxrig.json", StringComparison.OrdinalIgnoreCase))
            {
                EditorUtility.DisplayDialog(
                    "GsplatRig",
                    "Pick the *.smplxrig.json produced by export_rig.py — not the *.smplxfit.json " +
                    "(that's the raw fit) and not the *.smplxrig.bin.",
                    "OK");
                return null;
            }

            string dataPath = Application.dataPath.Replace('\\', '/'); // <project>/Assets
            if (!abs.StartsWith(dataPath, StringComparison.OrdinalIgnoreCase))
            {
                EditorUtility.DisplayDialog(
                    "GsplatRig",
                    "The file must live inside this project's Assets folder so the outputs can be " +
                    "written next to it.",
                    "OK");
                return null;
            }

            string rel = "Assets" + abs.Substring(dataPath.Length);
            // Make sure Unity has imported it (it may be freshly written from the Python side).
            AssetDatabase.ImportAsset(rel, ImportAssetOptions.ForceSynchronousImport);
            return rel;
        }

        static bool TryGetMetaPathFromSelection(out string assetPath)
        {
            assetPath = null;
            var obj = Selection.activeObject;
            if (obj == null) return false;
            string path = AssetDatabase.GetAssetPath(obj);
            if (string.IsNullOrEmpty(path)) return false;
            if (!path.EndsWith(".smplxrig.json", StringComparison.OrdinalIgnoreCase)) return false;
            assetPath = path;
            return true;
        }

        static string StripSuffix(string s, string suffix) =>
            s.EndsWith(suffix, StringComparison.OrdinalIgnoreCase)
                ? s.Substring(0, s.Length - suffix.Length)
                : s;
    }
}
