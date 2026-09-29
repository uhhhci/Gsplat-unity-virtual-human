// SPDX-License-Identifier: MIT
//
// Phase 4 Stage B. Dispatches GsplatSkinning.compute via a URP ScriptableRenderPass at
// RenderPassEvent.BeforeRendering for every camera frame, so the deformed-position writes are
// fenced before the gsplat sort pass (which runs at AfterRenderingOpaques) reads them.
//
// This mirrors GsplatURPFeature.cs (Assets/gsplat-unity/Runtime/SRP/GsplatURPFeature.cs).
//
// Setup (one-time): add this feature to the URP renderer asset in use (the same renderer that has
// the existing Gsplat URP Feature). Project ships with URP 17.4 on Unity 6 so the RenderGraph
// path below is the live one; the legacy Execute() fallback is kept for older Unity versions.

using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
#if UNITY_6000_0_OR_NEWER
using UnityEngine.Rendering.RenderGraphModule;
#endif

namespace Gsplat.Rig
{
    public class GsplatSkinningURPFeature : ScriptableRendererFeature
    {
        public const string k_PassName = "GsplatSkinning";

        class SkinningPass : ScriptableRenderPass
        {
#if UNITY_6000_0_OR_NEWER
            class PassData
            {
                public Camera Camera;
            }

            public override void RecordRenderGraph(RenderGraph renderGraph, ContextContainer frameData)
            {
                var universalCameraData = frameData.Get<UniversalCameraData>();
                Camera cam = universalCameraData.camera;
                if (cam.cameraType == CameraType.Preview || cam.cameraType == CameraType.Reflection)
                    return;
                if (GsplatSkinningRegistry.ActiveBindings.Count == 0) return;

                using var builder = renderGraph.AddUnsafePass(k_PassName, out PassData passData);
                passData.Camera = cam;
                builder.AllowPassCulling(false);

                builder.SetRenderFunc(static (PassData data, UnsafeGraphContext context) =>
                {
                    var cmd = CommandBufferHelpers.GetNativeCommandBuffer(context.cmd);
                    DispatchAll(cmd);

                    // Fence so the gsplat sort pass at AfterRenderingOpaques only reads the
                    // deformed-position buffer after the writes here complete. Mirrors the fence
                    // pattern used at the bottom of GsplatURPFeature.GsplatRenderPass.
                    var fence = cmd.CreateGraphicsFence(
                        GraphicsFenceType.AsyncQueueSynchronisation,
                        SynchronisationStageFlags.AllGPUOperations);
                    cmd.WaitOnAsyncGraphicsFence(fence, SynchronisationStageFlags.ComputeProcessing);
                });
            }
#else
            // Legacy (pre-Unity 6) path.
            public CommandBuffer CommandBuffer;
            public override void Execute(ScriptableRenderContext context, ref RenderingData renderingData)
            {
                var cam = renderingData.cameraData.camera;
                if (cam.cameraType == CameraType.Preview || cam.cameraType == CameraType.Reflection)
                    return;
                if (GsplatSkinningRegistry.ActiveBindings.Count == 0) return;

                DispatchAll(CommandBuffer);
                var fence = CommandBuffer.CreateGraphicsFence(
                    GraphicsFenceType.AsyncQueueSynchronisation,
                    SynchronisationStageFlags.AllGPUOperations);
                CommandBuffer.WaitOnAsyncGraphicsFence(fence, SynchronisationStageFlags.ComputeProcessing);
                context.ExecuteCommandBuffer(CommandBuffer);
            }
#endif

            static void DispatchAll(CommandBuffer cmd)
            {
                foreach (var b in GsplatSkinningRegistry.ActiveBindings)
                {
                    if (b == null || !b.IsActiveAndEnabled) continue;
                    b.DispatchOnCommandBuffer(cmd);
                }
            }
        }

        SkinningPass m_pass;

        public override void Create()
        {
            // TIMING: BeforeRendering — comfortably before the gsplat sort at AfterRenderingOpaques.
            m_pass = new SkinningPass { renderPassEvent = RenderPassEvent.BeforeRendering };
        }

        public override void AddRenderPasses(ScriptableRenderer renderer, ref RenderingData renderingData)
        {
            if (GsplatSkinningRegistry.ActiveBindings.Count == 0) return;
#if !UNITY_6000_0_OR_NEWER
            m_pass.CommandBuffer ??= new CommandBuffer { name = k_PassName };
            m_pass.CommandBuffer.Clear();
#endif
            renderer.EnqueuePass(m_pass);
        }

        protected override void Dispose(bool disposing)
        {
#if !UNITY_6000_0_OR_NEWER
            m_pass?.CommandBuffer?.Dispose();
            if (m_pass != null) m_pass.CommandBuffer = null;
#endif
            m_pass = null;
        }
    }
}
