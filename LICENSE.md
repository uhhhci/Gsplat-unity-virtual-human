MIT License

Copyright (c) 2026 Ke Li

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


---

## Scope of the MIT licence above

It covers the toolkit's **source code**: `Assets/gsplat-unity/` (the renderer), `Assets/GsplatRig/`
(runtime, editor tools, shaders and the Python sidecars under `PythonTools/`), and the project
settings. The renderer is derived work; its upstream MIT notices are reproduced in
`Assets/gsplat-unity/LICENSE.md` and must travel with any copy:

- [gsplat-unity](https://github.com/wuyize25/gsplat-unity) — Copyright (c) 2025 Yize Wu
- [UnityGaussianSplatting](https://github.com/aras-p/UnityGaussianSplatting) — Copyright (c) 2023 Aras Pranckevičius

## Avatar data: research and academic use only

The avatar data is **not** MIT. The 3D Gaussian Splatting figures in `Dataset/`, the sample figure
under `Assets/GsplatRig/SampleFigures/` (its `.ply`, its rig bake under `Assets/GsplatRig/MixamoRigs/`
and `RigSources/`, and its source image), and their source images are licensed for **non-commercial
research and academic use only** under the terms in `Dataset/LICENSE.md` (a draft pending legal
review). See `Dataset/README.md` for provenance and the likeness statement.

## Third-party content bundled with this release

**Microsoft Rocketbox animations** (`Assets/GsplatRig/RocketboxAnimations/`) — MIT, © Microsoft.
See `LICENSE-Microsoft-Rocketbox.md` in that folder for the licence text and the citation the
authors ask for.

## Third-party content NOT included

The SMPL-X body model, AMASS motion data and Mixamo animation clips are not part of this release
and may not be redistributed by us. The SMPL-X scripts are included as source only; see
`Assets/GsplatRig/PythonTools/smplx_fit/README.md`.
