// SPDX-License-Identifier: MIT

using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;

namespace Gsplat.Rig.EditorTools
{
    // The Microsoft Rocketbox animation library, as this project consumes it.
    //
    // WHY IT EXISTS AT ALL. The night-street crowd scene was built on clips from the
    // de.uhh.hci.ivh.assets.mixamo package. Mixamo's licence permits use but not
    // redistribution, so a sample scene driven by those clips cannot ship in an open-access
    // package — the scene would arrive with every figure frozen in its rest pose and no way for
    // the recipient to fix it. Microsoft Rocketbox (https://github.com/microsoft/Microsoft-Rocketbox)
    // is MIT, so its clips can be redistributed with attribution, and they live INSIDE
    // Assets/GsplatRig/ so that exporting that one folder as a .unitypackage carries them along.
    //
    // WHAT IS DIFFERENT ABOUT THESE FILES, compared with the Mixamo path:
    //
    //   * They are ordinary project assets, not PackageCache. PackageCache is immutable, which is
    //     why ImportMixamoClip has to COPY each clip out into a standalone .anim before it can
    //     force loopTime on. Here the ModelImporter settings persist, so the FBX sub-asset is used
    //     directly and there is no copy, no second GUID, and no chance of the copy going stale.
    //   * Nothing here ships as Generic. Every Rocketbox animation FBX carries the same 3ds Max
    //     biped skeleton (Bip01 ...), which Unity's humanoid auto-mapper handles, so
    //     `animationType = Human` produces a valid Avatar and a muscle-space clip. That is still
    //     CHECKED rather than assumed (VerifyLibrary), because a Generic clip fails silently: the
    //     Animator does nothing at all and the figure stands in rest pose among figures that move.
    //   * They are motion-capture takes, not authored single-cycle loops. Mixamo's clips end where
    //     they began; a Rocketbox "listen" take is ten seconds of a performer listening and its
    //     two ends do not match. Hence loopPose as well as loopTime — that is the setting whose
    //     whole job is to close a loop whose pose does not already close. The residual seam is
    //     measured per clip by the crowd builder and reported, because loopPose reduces a seam, it
    //     does not guarantee one is gone.
    //
    // THE THREE UPSTREAM FOLDERS mean different things and only two are usable here:
    //   _static  nothing extracted, the figure stays on the spot  -> idles, gestures, props
    //   _xy      horizontal travel extracted onto the root        -> walks and runs
    //   _xyz     all three axes extracted                         -> turns, sitting down: NOT used,
    //            because a clip that also moves vertically cannot be looped on the spot.
    // An _xy walk reads as in-place here because its travel is in the root motion channel and every
    // builder runs with applyRootMotion = false — which is not a preference but a requirement:
    // GsplatSkinningBinding builds bone matrices as SkeletonRoot.worldToLocal * bone.localToWorld *
    // bindPose and the Animator sits ON that SkeletonRoot, so root motion is divided straight back
    // out and the splats would never move however convincingly the skeleton walked.
    //
    // Files are fetched by Tools/rocketbox_fetch/fetch_rocketbox_animations.py, which also records
    // which upstream folder each one came from and why it was picked.
    internal static class RocketboxAnimations
    {
        internal const string k_dir = "Assets/GsplatRig/RocketboxAnimations";

        // Loaded clips, by stem. Configuring an importer costs a reimport, and a crowd scene asks
        // for the same clip once per figure that uses it.
        static readonly Dictionary<string, AnimationClip> s_cache =
            new Dictionary<string, AnimationClip>(System.StringComparer.Ordinal);

        internal static void ClearCache() => s_cache.Clear();

        /// <summary>The clip named by an FBX stem in <see cref="k_dir"/>, importer configured for
        /// Humanoid retargeting and looping. Null if the file is absent or yields no clip.</summary>
        internal static AnimationClip Load(string stem)
        {
            if (string.IsNullOrEmpty(stem)) return null;
            if (s_cache.TryGetValue(stem, out var cached) && cached != null) return cached;

            string path = $"{k_dir}/{stem}.fbx";
            if (AssetDatabase.LoadAssetAtPath<Object>(path) == null)
            {
                Debug.LogWarning(
                    $"[Rocketbox] No '{stem}.fbx' under {k_dir}. Run " +
                    "'python Tools/rocketbox_fetch/fetch_rocketbox_animations.py' (and add the clip " +
                    "to its CLIPS list if it is a new one).");
                return null;
            }

            var clip = Configure(path, stem);
            if (clip != null) s_cache[stem] = clip;
            return clip;
        }

        /// <summary>Every stem present in the folder, sorted. Used by the verifier and by anything
        /// that wants to know what the shipped library actually contains.</summary>
        internal static string[] Stems()
        {
            if (!Directory.Exists(k_dir)) return new string[0];
            return Directory.GetFiles(k_dir, "*.fbx", SearchOption.TopDirectoryOnly)
                            .Select(Path.GetFileNameWithoutExtension)
                            .OrderBy(s => s, System.StringComparer.Ordinal)
                            .ToArray();
        }

        // Two reimports at worst, and only ever on the first build after a clip is fetched: the
        // settings live in the .meta from then on.
        //
        // They cannot be collapsed into one. defaultClipAnimations is derived from the model as
        // currently imported, so reading it before the switch to Human returns the clip range of a
        // GENERIC import — take that, write it back as clipAnimations, and the humanoid reimport
        // inherits a clip definition that was never about a humanoid.
        static AnimationClip Configure(string path, string stem)
        {
            var importer = AssetImporter.GetAtPath(path) as ModelImporter;
            if (importer == null)
            {
                Debug.LogWarning($"[Rocketbox] {path} is not a model asset.");
                return null;
            }

            bool dirty = false;
            if (importer.animationType != ModelImporterAnimationType.Human)
            {
                importer.animationType = ModelImporterAnimationType.Human;
                importer.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;
                dirty = true;
            }
            if (!importer.importAnimation) { importer.importAnimation = true; dirty = true; }

            // These FBXs are skeleton-only takes; everything below is either absent or noise, and
            // importing it costs reimport time and clutters the project with empty materials.
            if (importer.materialImportMode != ModelImporterMaterialImportMode.None)
            {
                importer.materialImportMode = ModelImporterMaterialImportMode.None;
                dirty = true;
            }
            if (importer.importBlendShapes) { importer.importBlendShapes = false; dirty = true; }
            if (importer.importVisibility) { importer.importVisibility = false; dirty = true; }
            if (importer.importCameras) { importer.importCameras = false; dirty = true; }
            if (importer.importLights) { importer.importLights = false; dirty = true; }

            if (dirty) importer.SaveAndReimport();

            var defined = importer.clipAnimations;
            var source = defined != null && defined.Length > 0 ? defined : importer.defaultClipAnimations;
            if (source == null || source.Length == 0)
            {
                Debug.LogWarning($"[Rocketbox] {path} defines no animation range.");
                return null;
            }

            var clip = source[0];
            // loopPose, not just loopTime: see the header — these are takes, not cycles.
            //
            // lockRootHeightY ("Bake Into Pose" for Root Transform Position Y) keeps the vertical IN
            // the body pose. Without it the vertical goes to root motion, which applyRootMotion =
            // false discards — so a figure that rises on its toes or drops into a knee bend would do
            // neither. heightFromFeet ("Based Upon: Feet") then measures that height from the feet
            // rather than from the source rig's own root, which is the stabler reference across a
            // library of takes recorded at different times.
            //
            // NEITHER OF THEM GROUNDS THE FIGURE, and it is worth being precise about that because
            // they look like the settings that would. Every retargeted clip stands the figure 3-7 cm
            // ABOVE where its rest pose puts its feet, and these two changed that by 0.2 cm
            // (m_walk_neutral on MJ_overalls-boy: 3.2 cm with the defaults, 3.4 cm with both set).
            // The offset is retargeting, not import: Mecanim normalises hip height by leg length, and
            // the Rocketbox biped's hips do not sit at the same fraction of its leg length as an
            // SMPL-X fit's. Since every figure in these scenes is grounded by an offset measured off
            // its REST pose, the fix belongs at placement — EnvironmentCrowdBuilder measures the
            // delta per figure and clip (WalkMeasurement.FootDrop) and lowers the figure by it.
            if (!clip.loopTime || !clip.loopPose || !clip.heightFromFeet || !clip.lockRootHeightY ||
                clip.name != stem)
            {
                clip.loopTime = true;
                clip.loopPose = true;
                clip.heightFromFeet = true;
                clip.lockRootHeightY = true;
                clip.name = stem;
                importer.clipAnimations = new[] { clip };
                importer.SaveAndReimport();
            }

            var asset = AssetDatabase.LoadAllAssetsAtPath(path)
                                     .OfType<AnimationClip>()
                                     .FirstOrDefault(c => !c.name.StartsWith("__preview__"));
            if (asset == null)
            {
                Debug.LogWarning($"[Rocketbox] {path} imported without an AnimationClip.");
                return null;
            }

            if (!asset.isHumanMotion)
            {
                Debug.LogError(
                    $"[Rocketbox] '{stem}' did not import as a Humanoid (muscle-space) clip, so it " +
                    "cannot retarget onto an SMPL-X rig. The failure is silent at run time — the " +
                    "Animator does nothing and the figure renders frozen in rest pose. Check that " +
                    "Unity built an Avatar from this FBX (its skeleton should auto-map from the " +
                    "Bip01 naming) before using it in a scene.");
            }
            return asset;
        }

        // ------------------------------------------------------------------------ menu

        [MenuItem("GsplatRig/Rocketbox/Verify Animation Library", false, 340)]
        public static void VerifyLibrary()
        {
            var stems = Stems();
            if (stems.Length == 0)
            {
                Debug.LogError(
                    $"[Rocketbox] No FBXs under {k_dir}. Run " +
                    "'python Tools/rocketbox_fetch/fetch_rocketbox_animations.py' first.");
                return;
            }

            ClearCache();
            var rows = new List<string>();
            int human = 0, bad = 0;
            long bytes = 0;

            foreach (string stem in stems)
            {
                bytes += new FileInfo($"{k_dir}/{stem}.fbx").Length;
                var clip = Load(stem);
                if (clip == null) { rows.Add($"  {stem,-32} MISSING CLIP"); bad++; continue; }

                var settings = AnimationUtility.GetAnimationClipSettings(clip);
                if (clip.isHumanMotion) human++; else bad++;
                rows.Add($"  {stem,-32} {clip.length,6:0.00} s  {clip.frameRate,3:0} fps  " +
                         $"human={clip.isHumanMotion,-5} loop={settings.loopTime,-5} " +
                         $"loopPose={settings.loopBlend}");
            }

            AssetDatabase.SaveAssets();
            string message =
                $"[Rocketbox] {stems.Length} clips under {k_dir} ({bytes / 1e6:0.0} MB on disk), " +
                $"{human} Humanoid, {bad} unusable.\n" + string.Join("\n", rows);
            if (bad > 0) Debug.LogError(message); else Debug.Log(message);
        }

        /// <summary>Headless: -executeMethod Gsplat.Rig.EditorTools.RocketboxAnimations.BatchVerify</summary>
        public static void BatchVerify()
        {
            VerifyLibrary();
            if (Application.isBatchMode) EditorApplication.Exit(0);
        }
    }
}
