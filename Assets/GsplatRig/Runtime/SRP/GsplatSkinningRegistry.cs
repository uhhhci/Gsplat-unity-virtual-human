// SPDX-License-Identifier: MIT

using System.Collections.Generic;

namespace Gsplat.Rig
{
    // Static registry of active skinning dispatchers. Mirrors the GsplatSorter pattern
    // (see Assets/gsplat-unity/Runtime/GsplatSorter.cs): bindings register on enable and
    // unregister on disable so the URP feature can find them without scanning the scene graph
    // each frame. Holds the IGsplatSkinningDispatcher interface so both the triangle-on-proxy
    // binding (GsplatSkinningBinding) and the direct per-splat binding
    // (GsplatDirectSkinningBinding) share one dispatch path.
    public static class GsplatSkinningRegistry
    {
        static readonly HashSet<IGsplatSkinningDispatcher> s_set = new();

        public static IReadOnlyCollection<IGsplatSkinningDispatcher> ActiveBindings => s_set;

        public static void Register(IGsplatSkinningDispatcher b)
        {
            if (b != null) s_set.Add(b);
        }

        public static void Unregister(IGsplatSkinningDispatcher b)
        {
            if (b != null) s_set.Remove(b);
        }
    }
}
