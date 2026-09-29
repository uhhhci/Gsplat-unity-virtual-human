// SPDX-License-Identifier: MIT
//
// Headless entry point that turns this project into the distributable .unitypackage.
//
//   Unity -batchmode -quit -projectPath <this project> \
//         -executeMethod Gsplat.Rig.EditorTools.PublicReleaseExporter.BatchExport
//
// Exports Assets/ whole rather than a curated list: the curation already happened when
// Tools/release/build_public.py assembled this project, and a second, divergent list here is
// exactly how a file gets shipped that the manifest says was excluded.

using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;

namespace Gsplat.Rig.EditorTools
{
    public static class PublicReleaseExporter
    {
        const string k_packageName = "GsplatUnity-VirtualHumans";
        const string k_version = "1.0.0";

        public static void BatchExport()
        {
            int failures = 0;
            try
            {
                // Configure the Rocketbox importers (Humanoid + loopTime + loopPose) before anything
                // reads a clip, then build the scenes, then export. Order matters: a clip read
                // before its importer is configured comes back Generic.
                // VerifyLibrary, NOT BatchVerify: BatchVerify is its own headless entry point and
                // ends with EditorApplication.Exit(0), which would kill this process here -- exit
                // code 0, no package, and nothing in the log to say why.
                //
                // Also no AssetDatabase.Refresh() anywhere in this method: under -executeMethod a
                // Refresh can trigger a domain reload, which abandons the rest of the method just as
                // silently. Every import below is synchronous.
                Debug.Log("[Release] 1/3 configuring animation importers");
                RocketboxAnimations.VerifyLibrary();

                Debug.Log("[Release] 2/3 building the sample scene");
                GsplatRigSampleScene.BuildScene();
                AssetDatabase.SaveAssets();

                Debug.Log("[Release] 3/3 exporting the package");

                // ExportPackage exports what the AssetDatabase knows about. The scene was just
                // written by the builder above; make sure it is registered before exporting, and
                // fail loudly if it is not, rather than shipping a package without a scene.
                foreach (string scenePath in new[] { "Assets/GsplatRig/Samples/GsplatRigSample.unity" })
                {
                    AssetDatabase.ImportAsset(scenePath, ImportAssetOptions.ForceSynchronousImport);
                    if (string.IsNullOrEmpty(AssetDatabase.AssetPathToGUID(scenePath)))
                    {
                        Debug.LogError($"[Release] {scenePath} is not in the AssetDatabase after import.");
                        failures++;
                    }
                }

                // The project now lives inside the public git repo, so "next to the project" is no
                // longer a sensible place for a 10 MB artifact that duplicates every file already
                // tracked there. make_release.py passes the destination explicitly.
                string outPath = ArgAfter("-releaseOutput") ?? Path.GetFullPath(Path.Combine(
                    Application.dataPath, "..", $"{k_packageName}-{k_version}.unitypackage"));
                Directory.CreateDirectory(Path.GetDirectoryName(outPath));

                // Recurse only. IncludeDependencies walks references OUT of Assets/ and pulls in
                // whatever Unity package they land in -- measured at ~460 files of
                // com.unity.shadergraph, because Assets/Settings references URP assets that
                // reference it. Those are Unity's to distribute, they collide on import, and
                // exporting Assets/ recursively already covers every project asset; anything
                // outside it the recipient gets from their own manifest.
                AssetDatabase.ExportPackage("Assets", outPath, ExportPackageOptions.Recurse);

                var info = new FileInfo(outPath);
                if (!info.Exists || info.Length == 0)
                {
                    Debug.LogError($"[Release] Export produced nothing at {outPath}");
                    failures++;
                }
                else
                {
                    Debug.Log($"[Release] Exported {outPath} ({info.Length / (1024.0 * 1024.0):0.0} MB)");
                }
            }
            catch (Exception e)
            {
                Debug.LogError($"[Release] Export failed: {e}");
                failures++;
            }

            EditorApplication.Exit(failures == 0 ? 0 : 1);
        }

        static string ArgAfter(string flag)
        {
            var args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length - 1; i++)
                if (string.Equals(args[i], flag, StringComparison.Ordinal))
                    return args[i + 1];
            return null;
        }
    }
}
