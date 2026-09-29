# Gsplat Unity

A [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) renderer for
Unity, written against Unity's HLSL shader and compute pipeline.

MIT licensed; derived from [gsplat-unity](https://github.com/wuyize25/gsplat-unity) by Yize Wu,
itself derived from [UnityGaussianSplatting](https://github.com/aras-p/UnityGaussianSplatting) by
Aras Pranckevičius — both MIT, notices in `LICENSE.md`. This is the base renderer only: the
separate commercial **3DGS-VFX** pack, which adds sixteen stylised visual effects (dissolve,
glitter, twister, perlin wave, …) on top of the same renderer, is not part of this release and none
of its shader code is included here.

## What it does

- Reads PLY files in the 17-property INRIA layout, including output from
  [World Labs Marble](https://marble.worldlabs.ai/worlds), the original INRIA trainer,
  [gsbox](https://github.com/gotoeasy/gsbox) conversions and [Apple ML-Sharp](https://github.com/apple/ml-sharp).
- Sorts splats by view depth with a GPU radix sort.
- **Sorts across objects.** Every active renderer's Gaussians are gathered into shared world-space
  buffers, sorted once as a union, and drawn in a single call, so a figure standing inside a
  Gaussian environment is interleaved with it rather than drawn wholly in front of or behind it.
  Turn it off at `Project Settings → Gsplat → Composite Sort`.
- Blends correctly against transparent meshes using per-object bounds.

## Requirements

| | |
|---|---|
| Unity | 2021.3 or newer (developed on 6000.4) |
| Render pipeline | Built-in, URP, or HDRP |
| Graphics API | **D3D12 or Vulkan only.** D3D11 and OpenGL will not work. |
| Colour space | **Gamma.** The renderer alpha-blends in gamma space; Linear degrades quality unless the splats were trained for it. |

On Unity 6+ with URP, **Render Graph compatibility mode must be OFF**.

## Setup

1. `Edit → Project Settings → Player → Other Settings`: uncheck *Auto Graphics API for Windows*, then
   put **Vulkan** or **Direct3D12** at the top of the list and remove the rest. Unity restarts.
2. Set colour space to **Gamma** in the same panel.
3. URP only: add **Gsplat URP Feature** to your URP renderer asset.
   HDRP only: add **Gsplat HDRP Pass** as a custom pass. Built-in needs neither.
4. Drop a `.ply` into `Assets/`. It imports to a `GsplatAsset`.
5. Add a `GsplatRenderer` component to a GameObject and assign the asset.

## Layout

```
Runtime/
  GsplatRenderer.cs        MonoBehaviour; per-frame Render() call
  GsplatRendererImpl.cs    owns the five StructuredBuffers and the property block
  GsplatSorter.cs          GPU radix sort + the renderer registry
  GsplatCompositor.cs      unified cross-object sort: gather, global sort, single draw
  SRP/                     URP render feature and HDRP custom pass
  Shaders/                 Gsplat.shader, Gsplat.compute, GsplatGather.compute, GsplatCommon.hlsl
Editor/
  GSplatImporter.cs        PLY -> GsplatAsset
  GsplatSettingsProvider.cs
```
