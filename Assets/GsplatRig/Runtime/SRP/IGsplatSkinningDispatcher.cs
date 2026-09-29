// SPDX-License-Identifier: MIT

using UnityEngine.Rendering;

namespace Gsplat.Rig
{
    // Common surface the GsplatSkinningURPFeature drives, implemented by both skinning bindings:
    //   - GsplatSkinningBinding        (triangle-on-proxy path, Phase 4)
    //   - GsplatDirectSkinningBinding  (direct per-splat "Splat Rig" path)
    // The registry holds these so the URP feature can fence + dispatch all active skinners without
    // knowing which kind they are.
    public interface IGsplatSkinningDispatcher
    {
        bool IsActiveAndEnabled { get; }
        bool ReadyForDispatch { get; }
        void DispatchOnCommandBuffer(CommandBuffer cmd);
    }
}
