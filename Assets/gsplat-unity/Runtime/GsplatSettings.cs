// Copyright (c) 2025 Yize Wu
// SPDX-License-Identifier: MIT

using System;
using System.IO;
#if UNITY_EDITOR
using UnityEditor;
#endif
using UnityEngine;

namespace Gsplat
{
    public class GsplatSettings : ScriptableObject
    {
        const string k_gsplatSettingsResourcesPath = "GsplatSettings";

        const string k_gsplatSettingsPath =
            "Assets/Gsplat/Settings/Resources/" + k_gsplatSettingsResourcesPath + ".asset";

        static GsplatSettings s_instance;

        public static GsplatSettings Instance
        {
            get
            {
                if (s_instance)
                    return s_instance;

                var settings = Resources.Load<GsplatSettings>(k_gsplatSettingsResourcesPath);
#if UNITY_EDITOR
                if (!settings)
                {
                    var assetPath = Path.GetDirectoryName(k_gsplatSettingsPath);
                    if (!Directory.Exists(assetPath))
                        Directory.CreateDirectory(assetPath);

                    settings = CreateInstance<GsplatSettings>();
                    settings.Shader = LoadShaderAsset<Shader>("Runtime/Shaders/Gsplat.shader");
                    settings.ComputeShader = LoadShaderAsset<ComputeShader>("Runtime/Shaders/Gsplat.compute");
                    settings.CompositeShader = LoadShaderAsset<Shader>("Runtime/Shaders/GsplatComposite.shader");
                    settings.GatherShader = LoadShaderAsset<ComputeShader>("Runtime/Shaders/GsplatGather.compute");
                    settings.OnValidate();
                    AssetDatabase.CreateAsset(settings, k_gsplatSettingsPath);
                    AssetDatabase.SaveAssets();
                }
                else if (!settings.CompositeShader || !settings.GatherShader)
                {
                    // Settings assets created before unified cross-object sorting existed have no
                    // reference to its two shaders. Heal them in place, otherwise the compositor
                    // reports itself invalid and the renderer silently falls back to per-object
                    // sorting (and a player build would strip the shaders anyway).
                    if (!settings.CompositeShader)
                        settings.CompositeShader = LoadShaderAsset<Shader>("Runtime/Shaders/GsplatComposite.shader");
                    if (!settings.GatherShader)
                        settings.GatherShader = LoadShaderAsset<ComputeShader>("Runtime/Shaders/GsplatGather.compute");
                    if (settings.CompositeShader || settings.GatherShader)
                    {
                        settings.OnValidate();
                        EditorUtility.SetDirty(settings);
                        AssetDatabase.SaveAssets();
                    }
                }
#endif

                s_instance = settings;
                return s_instance;
            }
        }

#if UNITY_EDITOR
        // The renderer ships both as an embedded folder under Assets/ and as a UPM package, so try
        // both roots rather than assuming one.
        // UnityEngine.Object spelled out: `using System;` makes a bare `Object` ambiguous here.
        static T LoadShaderAsset<T>(string relativePath) where T : UnityEngine.Object
        {
            var asset = AssetDatabase.LoadAssetAtPath<T>(GsplatUtils.k_PackagePath + relativePath);
            if (!asset)
                asset = AssetDatabase.LoadAssetAtPath<T>("Assets/gsplat-unity/" + relativePath);
            return asset;
        }
#endif

        public Shader Shader;
        public ComputeShader ComputeShader;

        [Tooltip("Sort every GsplatRenderer's Gaussians together and draw them in one call, so " +
                 "Gaussians from different objects occlude each other correctly. Turn off to go " +
                 "back to per-object sorting, where inter-object depth is decided by bounds centre " +
                 "and one object is always wholly in front of another.")]
        public bool CompositeSort = true;

        public Shader CompositeShader;
        public ComputeShader GatherShader;

        public uint SplatInstanceSize = 128;
        public bool ShowImportErrors = true;
        public Material[] Materials { get; private set; }
        public Material CompositeMaterial { get; private set; }
        public Mesh Mesh { get; private set; }

        public bool Valid => Materials?.Length != 0 && Mesh && SplatInstanceSize > 0;

        Shader m_prevShader;
        ComputeShader m_prevComputeShader;
        Shader m_prevCompositeShader;
        ComputeShader m_prevGatherShader;
        uint m_prevSplatInstanceSize;

        void CreateMeshInstance()
        {
            var meshPositions = new Vector3[4 * SplatInstanceSize];
            var meshIndices = new int[6 * SplatInstanceSize];
            for (uint i = 0; i < SplatInstanceSize; ++i)
            {
                unsafe
                {
                    meshPositions[i * 4] = new Vector3(-1, -1, *(float*)&i);
                    meshPositions[i * 4 + 1] = new Vector3(1, -1, *(float*)&i);
                    meshPositions[i * 4 + 2] = new Vector3(-1, 1, *(float*)&i);
                    meshPositions[i * 4 + 3] = new Vector3(1, 1, *(float*)&i);
                }

                int b = (int)i * 4;
                Array.Copy(new[] { 0 + b, 1 + b, 2 + b, 1 + b, 3 + b, 2 + b }, 0, meshIndices, i * 6, 6);
            }

            Mesh = new Mesh
            {
                name = "GsplatMeshInstance",
                vertices = meshPositions,
                triangles = meshIndices,
                hideFlags = HideFlags.HideAndDontSave
            };
        }

        void CreateMaterials()
        {
            if (Materials != null)
                foreach (var mat in Materials)
                    DestroyImmediate(mat);

            if (!Shader)
            {
                Materials = null;
                return;
            }

            Materials = new Material[4];
            for (var i = 0; i < 4; ++i)
            {
                Materials[i] = new Material(Shader) { hideFlags = HideFlags.HideAndDontSave };
                Materials[i].EnableKeyword($"SH_BANDS_{i}");
            }
        }

        void CreateCompositeMaterial()
        {
            if (CompositeMaterial)
                DestroyImmediate(CompositeMaterial);

            CompositeMaterial = CompositeShader
                ? new Material(CompositeShader) { hideFlags = HideFlags.HideAndDontSave }
                : null;
        }

        void OnValidate()
        {
            if (Shader != m_prevShader)
            {
                CreateMaterials();
                m_prevShader = Shader;
            }

            if (ComputeShader != m_prevComputeShader)
            {
                GsplatSorter.Instance.InitSorter(ComputeShader);
                m_prevComputeShader = ComputeShader;
            }

            if (CompositeShader != m_prevCompositeShader)
            {
                CreateCompositeMaterial();
                m_prevCompositeShader = CompositeShader;
            }

            if (GatherShader != m_prevGatherShader)
            {
                GsplatCompositor.Instance.InitGatherShader(GatherShader);
                m_prevGatherShader = GatherShader;
            }

            if (SplatInstanceSize != m_prevSplatInstanceSize)
            {
                DestroyImmediate(Mesh);
                CreateMeshInstance();
                m_prevSplatInstanceSize = SplatInstanceSize;
            }
        }

        void OnEnable()
        {
            CreateMaterials();
            m_prevShader = Shader;
            GsplatSorter.Instance.InitSorter(ComputeShader);
            m_prevComputeShader = ComputeShader;

            CreateCompositeMaterial();
            m_prevCompositeShader = CompositeShader;
            GsplatCompositor.Instance.InitGatherShader(GatherShader);
            m_prevGatherShader = GatherShader;

            CreateMeshInstance();
            m_prevSplatInstanceSize = SplatInstanceSize;
        }
    }
}