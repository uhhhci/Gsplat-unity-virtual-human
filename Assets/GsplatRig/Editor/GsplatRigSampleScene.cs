// SPDX-License-Identifier: MIT
//
// Builds the sample scene: a row of copies of the rigged sample figure, each running through the
// same cycle of Rocketbox clips with crossfades, but started at a different point of it and
// switching at a different moment. At any instant every copy is doing something different --
// waving, clapping, laughing, dancing, talking -- which is the point: one rig, one figure, many
// motions, all driven by ordinary Humanoid clips through Mecanim.
//
// Deliberately self-contained. A sample scene that a recipient cannot read end to end in one file
// is not much of a sample.
//
// Menu: GsplatRig -> Sample -> Build Sample Scene

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Animations;
using UnityEngine.Playables;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;

namespace Gsplat.Rig.EditorTools
{
    public static class GsplatRigSampleScene
    {
        const string k_scenePath = "Assets/GsplatRig/Samples/GsplatRigSample.unity";
        const string k_figureDir = "Assets/GsplatRig/SampleFigures";
        const string k_rigDir = "Assets/GsplatRig/MixamoRigs";
        const string k_rigSourceDir = "Assets/GsplatRig/RigSources";
        const string k_generatedDir = "Assets/GsplatRig/Generated";
        const string k_controllerDir = k_generatedDir + "/SampleControllers";
        const string k_skinningCompute = "Assets/GsplatRig/Runtime/Shaders/GsplatSkinning.compute";

        // How many copies stand in the row, and how far apart. 1.4 m leaves room for the dance's
        // arm span without the row getting so wide that the figures print small.
        const int k_copies = 5;
        const float k_spacing = 1.4f;

        // Every clip plays for the same wall-clock time, whatever its own length: a 2 s wave loops
        // three times, a 15 s idle is cut after 6 s. Equal durations are what keep the copies apart
        // (see BuildController).
        const float k_stateSeconds = 6f;
        const float k_crossfadeSeconds = 0.5f;

        // Grounding tolerance: clips that disagree by more than this about foot height get a warning.
        const float k_footSpreadWarn = 0.05f;
        const int k_footSamples = 24;

        // BEGIN SAMPLE CYCLE -- Tools/release/build_public.py checks that every clip named here
        // ships (SAMPLE_ROCKETBOX_CLIPS in public_manifest.py).
        //
        // Showy and calm clips alternate, and the copies start on the EVEN entries, so the scene
        // opens on wave / clap / laugh / dance / talk rather than on five idles.
        //
        // No walks. Root motion is cancelled by the skinning binding (it builds bone matrices
        // relative to the skeleton root, which is where the Animator sits), so a walk plays on the
        // spot, like a treadmill -- fine on its own, odd in a line-up next to figures standing
        // still. The walk clips still ship, for anyone who moves the figure themselves.
        static readonly string[] k_cycle =
        {
            "m_wave_01",                  // wave
            "f_idle_neutral_02",          // idle
            "m_claphands_01",             // clap
            "m_idle_look_around_02",      // look around
            "f_gestic_laugh_loud",        // laugh
            "m_gestic_shrug_02",          // shrug
            "f_dancing_cool",             // dance
            "f_gestic_listen_accept_03",  // listen and nod
            "m_gestic_talk_relaxed_02",   // talk
            "f_cheer_03",                 // cheer
        };
        // END SAMPLE CYCLE

        [MenuItem("GsplatRig/Sample/Build Sample Scene", false, 100)]
        public static void BuildScene()
        {
            var figures = Discover();
            if (figures.Count == 0)
            {
                Debug.LogError(
                    $"[Sample] No rigged figures found. Expected <name>.ply in {k_figureDir} with a " +
                    $"matching <name>_mixamo.riggedgsplat.asset in {k_rigDir}.");
                return;
            }

            var cycle = LoadCycle();
            if (cycle.Count == 0)
            {
                Debug.LogError(
                    "[Sample] No Rocketbox clips resolved. Run GsplatRig -> Rocketbox -> " +
                    "Verify Animation Library first; a clip that imports as Generic cannot drive a " +
                    "Humanoid rig and the figure would stand in its rest pose with no error.");
                return;
            }

            WarnIfSkinningFeatureMissing();

            // Measure every figure under every clip BEFORE NewScene: it unloads unused assets, after
            // which the rig proxy reads back as a fake-null and every measurement would be zero.
            var report = new List<string>();
            foreach (var f in figures)
                Measure(f, cycle, report);

            // Wipe the generated controllers rather than overwriting them: recasting the row would
            // otherwise leave stale controllers behind, and they would ship as assets nothing uses.
            if (AssetDatabase.IsValidFolder(k_controllerDir))
                AssetDatabase.DeleteAsset(k_controllerDir);
            EnsureAssetFolder("Assets/GsplatRig", "Generated");
            EnsureAssetFolder(k_generatedDir, "SampleControllers");

            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

            // NewScene also unloads every asset that no scene references, and a reference held in a
            // C# variable then compares equal to null -- a scene saved through one is saved with a
            // hole in it. Resolve the assets again and carry the measurements across by name.
            var measured = figures.ToDictionary(f => f.Name, StringComparer.Ordinal);
            figures = Discover();
            foreach (var f in figures)
                if (measured.TryGetValue(f.Name, out var m))
                {
                    f.FootDrop = m.FootDrop;
                    f.YawDeg = m.YawDeg;
                }
            cycle = LoadCycle();

            var root = new GameObject("SampleFigures");
            int copies = k_copies;
            float width = (copies - 1) * k_spacing;
            report.Add("");
            report.Add($"  Row of {copies}, each cycling {cycle.Count} clips of {k_stateSeconds:0.#} s " +
                       $"with {k_crossfadeSeconds:0.#} s crossfades:");

            for (int i = 0; i < copies; i++)
            {
                var f = figures[i % figures.Count];
                var go = BuildCopy(f, cycle, i, copies,
                                   new Vector3(-width * 0.5f + i * k_spacing, 0f, 0f), report);
                if (go != null)
                    go.transform.SetParent(root.transform, worldPositionStays: true);
            }

            if (cycle.Count < 2 * copies)
                report.Add($"  NOTE: {cycle.Count} clips for {copies} copies. With fewer than twice as " +
                           "many clips as copies, two copies can briefly play the same clip.");

            BuildEnvironment(width);

            // On a clean tree the Samples folder exists on disk but not in the AssetDatabase, and
            // SaveScene refuses to write into a folder the database does not know ("Parent directory
            // must exist"). Create it through the database, and treat a failed save as fatal rather
            // than logging success over a missing scene -- which is what a clean build once did,
            // shipping a package with no scene in it.
            EnsureAssetFolder("Assets/GsplatRig", "Samples");
            if (!EditorSceneManager.SaveScene(scene, k_scenePath))
                throw new InvalidOperationException($"SaveScene failed for {k_scenePath}");
            // Register the freshly written scene: ExportPackage exports what the database knows.
            AssetDatabase.ImportAsset(k_scenePath, ImportAssetOptions.ForceSynchronousImport);
            AssetDatabase.SaveAssets();

            Debug.Log($"[Sample] Built {k_scenePath} from {figures.Count} figure(s):\n" +
                      string.Join("\n", report));
        }

        // ---- figures ---------------------------------------------------------------------------

        sealed class Figure
        {
            public string Name;
            public GsplatAsset Gsplat;
            public RiggedGsplatAsset Rigged;
            public string FbxPath;

            // Everything below is measured before EditorSceneManager.NewScene runs; see BuildScene.
            public float GroundOffsetY;          // lifts the REST pose onto the floor
            public float FootDrop;               // then lowers it by what the clips add (median)
            public float YawDeg;                 // turns the toes to the camera under Mecanim
        }

        static List<Figure> Discover()
        {
            var result = new List<Figure>();
            if (!Directory.Exists(k_figureDir)) return result;

            foreach (string plyPath in Directory.GetFiles(k_figureDir, "*.ply")
                                                .Select(p => p.Replace('\\', '/'))
                                                .OrderBy(p => p, StringComparer.Ordinal))
            {
                string name = Path.GetFileNameWithoutExtension(plyPath);
                var gsplat = AssetDatabase.LoadAssetAtPath<GsplatAsset>(plyPath);
                var rigged = AssetDatabase.LoadAssetAtPath<RiggedGsplatAsset>(
                    $"{k_rigDir}/{name}_mixamo.riggedgsplat.asset");
                if (gsplat == null || rigged == null)
                {
                    Debug.LogWarning($"[Sample] {name}: no GsplatAsset or no rigged asset; skipped.");
                    continue;
                }

                string fbx = $"{k_rigSourceDir}/{name}/{name}_proxy.fbx";
                if (!File.Exists(fbx) || !EnsureHumanoid(fbx))
                {
                    Debug.LogWarning($"[Sample] {name}: no Humanoid FBX at {fbx}; skipped.");
                    continue;
                }

                result.Add(new Figure
                {
                    Name = name,
                    Gsplat = gsplat,
                    Rigged = rigged,
                    FbxPath = fbx,
                    GroundOffsetY = ComputeGroundOffset(rigged),
                });
            }
            return result;
        }

        // The rig bake needs a valid Humanoid Avatar sub-asset, which only exists once the model is
        // imported as Human. Doing it here saves clicking through the Rig tab.
        static bool EnsureHumanoid(string fbxPath)
        {
            if (AssetImporter.GetAtPath(fbxPath) is not ModelImporter importer)
                return false;

            if (importer.animationType != ModelImporterAnimationType.Human)
            {
                importer.animationType = ModelImporterAnimationType.Human;
                importer.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;
                importer.SaveAndReimport();
            }
            return AssetDatabase.LoadAllAssetsAtPath(fbxPath).OfType<Avatar>()
                                .Any(a => a.isValid && a.isHuman);
        }

        // Measured from the PROXY MESH mapped through ProxyToScanTransform, not from the Gaussians:
        // a few stray splats under the soles would lift the whole figure off the floor.
        static float ComputeGroundOffset(RiggedGsplatAsset rigged)
        {
            if (rigged == null || rigged.RigProxy == null) return 0f;
            if (!rigged.RigProxy.TryLoad(out var proxy) ||
                proxy.Vertices == null || proxy.Vertices.Length == 0) return 0f;

            var m = rigged.ProxyToScanTransform;
            float minY = float.MaxValue;
            foreach (var v in proxy.Vertices)
                minY = Mathf.Min(minY, m.MultiplyPoint3x4(v).y);
            return -minY;
        }

        // ---- measurement -------------------------------------------------------------------------

        // Two things differ per clip and have to be settled once per figure, since every copy plays
        // every clip of the cycle:
        //
        //   FOOT HEIGHT. Mecanim normalises hip height by leg length, and a Rocketbox biped's hips
        //   sit at a different fraction of its leg length than this proxy's, which is worth a few
        //   centimetres -- differently for each clip. The figure is grounded on the MEDIAN clip, so
        //   most clips stand exactly on the floor; the spread is reported and warned about above
        //   k_footSpreadWarn. Only the delta between posed and rest feet is used, which is why it
        //   does not matter that a toe joint is not the sole of a foot.
        //
        //   FACING. Mecanim takes a Humanoid's orientation from its Avatar, not from the rest pose
        //   of the skeleton, so which way the figure faces can only be measured under a clip. It is
        //   read off the TOES, which sit forward of the ankles on any body whatever an export did to
        //   the handedness of the hip axis.
        static void Measure(Figure f, List<AnimationClip> cycle, List<string> report)
        {
            var probe = (GameObject)PrefabUtility.InstantiatePrefab(
                AssetDatabase.LoadAssetAtPath<GameObject>(f.FbxPath));
            try
            {
                probe.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
                var animator = probe.GetComponent<Animator>();
                if (animator == null || animator.avatar == null || !animator.avatar.isHuman)
                {
                    report.Add($"  {f.Name}: no valid Humanoid Avatar; not measured.");
                    return;
                }
                animator.applyRootMotion = false;
                float restY = LowestFootY(animator);

                var drops = new List<float>();
                var facings = new List<float>();
                report.Add($"  {f.Name}: ground {f.GroundOffsetY * 100f:0.0} cm");
                report.Add($"    {"clip",-26} {"length",7} {"loops/state",11} {"foot drop",10} {"toes at",8}");
                foreach (var clip in cycle)
                {
                    Sample(animator, clip, out float lowest, out float facing);
                    float drop = lowest - restY;
                    drops.Add(drop);
                    if (!float.IsNaN(facing)) facings.Add(facing);
                    report.Add($"    {clip.name,-26} {clip.length,6:0.0}s {k_stateSeconds / clip.length,11:0.00} " +
                               $"{drop * 100f,8:+0.0;-0.0}cm {(float.IsNaN(facing) ? "n/a" : $"{facing:0}deg"),8}");
                }

                f.FootDrop = Median(drops);
                float spread = drops.Max() - drops.Min();
                report.Add($"    grounded on the median foot drop {f.FootDrop * 100f:+0.0;-0.0} cm; " +
                           $"clips differ by up to {spread * 100f:0.0} cm");
                if (spread > k_footSpreadWarn)
                    Debug.LogWarning(
                        $"[Sample] {f.Name}: the cycle's clips disagree by {spread * 100f:0.0} cm about foot " +
                        $"height (more than {k_footSpreadWarn * 100f:0} cm), so some clips will float or " +
                        "sink by up to that much. Consider dropping the outlier from k_cycle.");

                if (facings.Count == 0)
                {
                    Debug.LogWarning($"[Sample] {f.Name}: facing could not be measured (no toe joints " +
                                     "in the Avatar); the figure is left unrotated and may face away.");
                    return;
                }
                float facingDeg = Median(facings);
                // The camera stands at -Z looking along +Z, so "facing the camera" is a yaw of 180.
                f.YawDeg = Mathf.DeltaAngle(facingDeg, 180f);
                report.Add($"    toes point at {facingDeg:0.0} deg under Mecanim; turned " +
                           $"{f.YawDeg:+0.0;-0.0} deg to face the camera");
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(probe);
            }
        }

        static void Sample(Animator animator, AnimationClip clip, out float lowest, out float facing)
        {
            lowest = float.MaxValue;
            facing = float.NaN;

            // Nothing renders during a build, so an animator on its default culling mode can decline
            // to evaluate at all and every sample comes back as the rest pose.
            animator.cullingMode = AnimatorCullingMode.AlwaysAnimate;

            var graph = PlayableGraph.Create("Sample.Measure");
            try
            {
                graph.SetTimeUpdateMode(DirectorUpdateMode.Manual);
                var output = AnimationPlayableOutput.Create(graph, "out", animator);
                var playable = AnimationClipPlayable.Create(graph, clip);
                // Foot IK plants the feet on an inferred ground plane, which would overwrite exactly
                // the quantity being measured and report every rig as perfectly grounded.
                playable.SetApplyFootIK(false);
                output.SetSourcePlayable(playable);

                for (int i = 0; i < k_footSamples; i++)
                {
                    playable.SetTime(clip.length * i / k_footSamples);
                    graph.Evaluate(0f);
                    lowest = Mathf.Min(lowest, LowestFootY(animator));
                    if (i == k_footSamples / 2) facing = ToeFacingDeg(animator);
                }
                if (lowest == float.MaxValue) lowest = 0f;
            }
            finally
            {
                if (graph.IsValid()) graph.Destroy();
            }
        }

        static float LowestFootY(Animator animator)
        {
            float y = float.MaxValue;
            foreach (var bone in new[] { HumanBodyBones.LeftFoot, HumanBodyBones.RightFoot,
                                         HumanBodyBones.LeftToes, HumanBodyBones.RightToes })
            {
                var t = animator.GetBoneTransform(bone);
                if (t != null) y = Mathf.Min(y, t.position.y);
            }
            return y == float.MaxValue ? 0f : y;
        }

        // World yaw (deg, 0 = +Z) the toes point at, from the midpoint of the ankles to the midpoint
        // of the toes. NaN when the Avatar maps no toe joints.
        static float ToeFacingDeg(Animator animator)
        {
            var lf = animator.GetBoneTransform(HumanBodyBones.LeftFoot);
            var rf = animator.GetBoneTransform(HumanBodyBones.RightFoot);
            var lt = animator.GetBoneTransform(HumanBodyBones.LeftToes);
            var rt = animator.GetBoneTransform(HumanBodyBones.RightToes);
            if (lf == null || rf == null || lt == null || rt == null) return float.NaN;

            Vector3 fwd = (lt.position + rt.position) * 0.5f - (lf.position + rf.position) * 0.5f;
            fwd.y = 0f;
            return fwd.sqrMagnitude < 1e-8f ? float.NaN : Mathf.Atan2(fwd.x, fwd.z) * Mathf.Rad2Deg;
        }

        static float Median(List<float> values)
        {
            var s = values.OrderBy(v => v).ToList();
            int n = s.Count;
            if (n == 0) return 0f;
            return n % 2 == 1 ? s[n / 2] : 0.5f * (s[n / 2 - 1] + s[n / 2]);
        }

        // ---- one copy ----------------------------------------------------------------------------

        static GameObject BuildCopy(Figure f, List<AnimationClip> cycle, int index, int copies,
                                    Vector3 pos, List<string> report)
        {
            var root = new GameObject($"{f.Name}_{index + 1}");

            var renderer = root.AddComponent<GsplatRenderer>();
            renderer.GsplatAsset = f.Gsplat;
            renderer.SHDegree = 0;   // per-Gaussian SH rotation under skinning is not implemented

            var fbxPrefab = AssetDatabase.LoadAssetAtPath<GameObject>(f.FbxPath);
            var skeleton = (GameObject)PrefabUtility.InstantiatePrefab(fbxPrefab);

            // The FBX carries the Poisson proxy as a visible SkinnedMeshRenderer. We want to see the
            // Gaussians, not the mesh it was rigged through. Re-enable to inspect the proxy itself.
            foreach (var smr in skeleton.GetComponentsInChildren<SkinnedMeshRenderer>(true))
                smr.enabled = false;

            skeleton.name = "Skeleton";
            skeleton.transform.SetParent(root.transform, worldPositionStays: false);
            skeleton.transform.SetLocalPositionAndRotation(Vector3.zero, Quaternion.identity);
            skeleton.transform.localScale = Vector3.one;

            var animator = skeleton.GetComponent<Animator>() ?? skeleton.AddComponent<Animator>();
            animator.enabled = true;
            // Root motion is cancelled by the skinning binding anyway: GsplatSkinningBinding builds
            // bone matrices as SkeletonRoot.worldToLocal * bone.localToWorld * bindPose, and the
            // Animator sits ON the SkeletonRoot, so anything it applies there divides straight out.
            animator.applyRootMotion = false;

            if (animator.avatar == null || !animator.avatar.isHuman)
            {
                Debug.LogWarning($"[Sample] {f.Name}: no valid Humanoid Avatar; Mecanim cannot drive it.");
                UnityEngine.Object.DestroyImmediate(root);
                return null;
            }

            int start = StartIndex(index, copies, cycle.Count);
            float firstSwitch = FirstSwitchSeconds(index, copies);
            animator.runtimeAnimatorController = BuildController(cycle, index, start, firstSwitch);

            // Rotating the ROOT is safe under skinning: the binding's bone matrices are relative to
            // the skeleton root, so a rigid transform on the common parent of renderer and skeleton
            // cancels out. Height: rest pose onto the floor, then down by what the clips add.
            root.transform.SetPositionAndRotation(
                pos + new Vector3(0f, f.GroundOffsetY - f.FootDrop, 0f),
                Quaternion.Euler(0f, f.YawDeg, 0f));

            var binding = root.AddComponent<GsplatSkinningBinding>();
            binding.RiggedAsset = f.Rigged;
            binding.SkinningEnabled = true;
            binding.ForceIdentityBones = false;
            binding.SkeletonRoot = skeleton.transform;
            binding.Mode = GsplatSkinningBinding.SkinningMode.LBS;
            binding.DispatchInLateUpdate = false;
            binding.ClampSHDegreeToZero = false;
            binding.SkinningCompute = AssetDatabase.LoadAssetAtPath<ComputeShader>(k_skinningCompute);

            // Pose the saved scene in the copy's opening clip, so the Scene view shows the row
            // rather than five rest poses -- and read the facing back off the finished object,
            // rather than trusting the arithmetic that produced it.
            PoseAtBuildTime(animator, cycle[start]);
            float readBack = ToeFacingDeg(animator);
            string facingNote = float.IsNaN(readBack)
                ? "facing n/a"
                : $"faces {Mathf.Abs(Mathf.DeltaAngle(readBack, 180f)):0} deg off the camera";

            report.Add($"    copy {index + 1}: opens on {cycle[start].name,-26} first switch at " +
                       $"{firstSwitch,4:0.0} s, {facingNote}");
            return root;
        }

        // Copies start evenly spread over the cycle: with ten clips and five copies, two apart.
        static int StartIndex(int index, int copies, int clipCount) =>
            (int)((long)index * clipCount / copies) % clipCount;

        // Copy i leaves its opening clip i/copies of a state early, so the copies switch one after
        // another instead of all at once.
        static float FirstSwitchSeconds(int index, int copies) =>
            k_stateSeconds * (1f - (float)index / copies);

        // One state per clip, chained in a loop by exit-time transitions, plus -- for every copy but
        // the first -- a shortened opening state that plays the start clip for less than a full
        // state and then joins the loop.
        //
        // Why the copies can never show the same clip at once: every state lasts exactly
        // k_stateSeconds of wall-clock time (exit time = k_stateSeconds / clip length, in the
        // clip's normalised time; Unity fires an exit time above 1 once, after that many loops).
        // So copy i is at cycle index start_i + floor(t / D + i / N) -- one of two neighbours. With
        // starts two apart (ten clips, five copies), those pairs of neighbours never overlap.
        static AnimatorController BuildController(List<AnimationClip> cycle, int index, int start,
                                                  float firstSwitch)
        {
            string path = $"{k_controllerDir}/SampleCopy{index + 1}.controller";
            AssetDatabase.DeleteAsset(path);
            var controller = AnimatorController.CreateAnimatorControllerAtPath(path);
            var sm = controller.layers[0].stateMachine;

            var states = new AnimatorState[cycle.Count];
            for (int k = 0; k < cycle.Count; k++)
            {
                states[k] = sm.AddState($"{k + 1:00} {cycle[k].name}", new Vector3(320f, 60f * k, 0f));
                states[k].motion = cycle[k];
            }
            for (int k = 0; k < cycle.Count; k++)
                Chain(states[k], states[(k + 1) % cycle.Count], cycle[k], k_stateSeconds);

            if (firstSwitch < k_stateSeconds - 1e-3f)
            {
                var opening = sm.AddState($"00 opening: {cycle[start].name}", new Vector3(20f, 60f * start, 0f));
                opening.motion = cycle[start];
                Chain(opening, states[(start + 1) % cycle.Count], cycle[start], firstSwitch);
                sm.defaultState = opening;
            }
            else
            {
                sm.defaultState = states[start];
            }
            return controller;
        }

        static void Chain(AnimatorState from, AnimatorState to, AnimationClip clip, float seconds)
        {
            var t = from.AddTransition(to);
            t.hasExitTime = true;
            t.exitTime = seconds / Mathf.Max(0.01f, clip.length);
            t.hasFixedDuration = true;
            t.duration = k_crossfadeSeconds;
            t.offset = 0f;
            t.interruptionSource = TransitionInterruptionSource.None;
        }

        // Pose the saved scene so the Scene view shows figures rather than a rest-pose lineup.
        // A manual PlayableGraph rather than AnimationMode.SampleAnimationClip, which records and
        // reverts every property it touches.
        static void PoseAtBuildTime(Animator animator, AnimationClip clip)
        {
            animator.cullingMode = AnimatorCullingMode.AlwaysAnimate;
            var graph = PlayableGraph.Create("Sample.Pose");
            try
            {
                graph.SetTimeUpdateMode(DirectorUpdateMode.Manual);
                var output = AnimationPlayableOutput.Create(graph, "out", animator);
                var playable = AnimationClipPlayable.Create(graph, clip);
                playable.SetApplyFootIK(false);
                output.SetSourcePlayable(playable);
                playable.SetTime(clip.length * 0.35f);
                graph.Evaluate(0f);
            }
            finally
            {
                if (graph.IsValid()) graph.Destroy();
            }
        }

        // ---- clips -------------------------------------------------------------------------------

        static List<AnimationClip> LoadCycle()
        {
            var clips = new List<AnimationClip>();
            foreach (string stem in k_cycle)
            {
                var clip = RocketboxAnimations.Load(stem);
                if (clip == null)
                {
                    Debug.LogWarning($"[Sample] {stem} is missing; the cycle continues without it.");
                    continue;
                }
                if (!clip.isHumanMotion)
                {
                    // A Generic clip cannot retarget onto a Humanoid avatar: the Animator simply does
                    // nothing and the figure stands in rest pose with no error anywhere.
                    Debug.LogWarning($"[Sample] {stem} is not Humanoid; skipped.");
                    continue;
                }
                clips.Add(clip);
            }
            return clips;
        }

        // A folder that exists on disk is not necessarily an asset folder yet (a clean build makes
        // the directory before Unity ever starts, and Unity does not import an empty one). Import it
        // if it is there, create it if it is not, and fail if neither leaves a valid asset folder.
        static void EnsureAssetFolder(string parent, string name)
        {
            string path = parent + "/" + name;
            if (AssetDatabase.IsValidFolder(path)) return;
            if (Directory.Exists(path))
                AssetDatabase.ImportAsset(path, ImportAssetOptions.ForceSynchronousImport);
            if (!AssetDatabase.IsValidFolder(path))
                AssetDatabase.CreateFolder(parent, name);
            if (!AssetDatabase.IsValidFolder(path))
                throw new InvalidOperationException($"could not create asset folder {path}");
        }

        // ---- scene furniture ---------------------------------------------------------------------

        static void BuildEnvironment(float width)
        {
            var lightGo = new GameObject("Directional Light");
            var light = lightGo.AddComponent<Light>();
            light.type = LightType.Directional;
            light.intensity = 1.0f;
            lightGo.transform.rotation = Quaternion.Euler(50f, -30f, 0f);

            var camGo = new GameObject("Main Camera");
            camGo.tag = "MainCamera";
            var cam = camGo.AddComponent<Camera>();
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = new Color(0.16f, 0.17f, 0.19f);
            cam.nearClipPlane = 0.05f;

            // Far enough back that the whole row fits the HORIZONTAL field of view, which on 16:9 is
            // much wider than the vertical one Camera.fieldOfView exposes.
            float halfV = cam.fieldOfView * 0.5f * Mathf.Deg2Rad;
            float halfH = Mathf.Atan(Mathf.Tan(halfV) * 16f / 9f);
            float need = (width * 0.5f + 1.0f) / Mathf.Tan(halfH);
            float dist = Mathf.Max(3.0f, need);

            camGo.transform.position = new Vector3(0f, 1.1f, -dist);
            camGo.transform.rotation = Quaternion.identity;
            camGo.AddComponent<FlyCameraController>();

            RenderSettings.ambientMode = AmbientMode.Flat;
            RenderSettings.ambientLight = new Color(0.45f, 0.45f, 0.48f);
        }

        // The skinning pass is a URP RenderFeature. Without it every avatar renders frozen in its
        // rest pose and NOTHING says so -- the splats are simply never deformed.
        static void WarnIfSkinningFeatureMissing()
        {
            if (GraphicsSettings.currentRenderPipeline is not UniversalRenderPipelineAsset)
            {
                Debug.LogWarning("[Sample] The active render pipeline is not URP. The skinning pass " +
                                 "ships as a URP RenderFeature; on Built-in or HDRP you must dispatch " +
                                 "GsplatSkinningBinding yourself.");
                return;
            }

            bool found = Resources.FindObjectsOfTypeAll<ScriptableRendererFeature>()
                                  .Any(f => f is GsplatSkinningURPFeature);
            if (!found)
                Debug.LogWarning(
                    "[Sample] GsplatSkinningURPFeature was not found on any loaded URP renderer. Add " +
                    "it to the renderer used by the active quality level, or every avatar will render " +
                    "frozen in its rest pose with no error.");
        }
    }
}
