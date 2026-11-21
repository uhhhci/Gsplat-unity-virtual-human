# A Source-Agnostic Unity Toolkit for Rigging and Animating 3D Gaussian Splatting Virtual Humans

![Teaser](teaser.gif)

## Table of Contents

- [Licences](#licences)
- [What is in the box](#what-is-in-the-box)
- [Quick start](#quick-start)
- [How the rigging works](#how-the-rigging-works)
- [Making your own figure](#making-your-own-figure)
- [Sample content and provenance](#sample-content-and-provenance)
- [The SMPL-X path](#the-smpl-x-path)
- [Known limitations](#known-limitations)
- [Notice](#notice)
- [Acknowledgement](#acknowledgement)
- [Citation](#citation)
- [Contact](#contact)

## Licences

| | Licence | Where |
|---|---|---|
| Toolkit source code: renderer, rigging toolkit, editor tools, Python sidecars | MIT | [LICENSE.md](LICENSE.md); upstream renderer notices in `Assets/gsplat-unity/LICENSE.md` |
| Avatar data: the 25 figures in `Dataset/` and the sample figure under `Assets/GsplatRig/SampleFigures/`, with their source images | Research and academic use only, no commercial use (draft, under legal review) | [Dataset/LICENSE.md](Dataset/LICENSE.md) |
| Microsoft Rocketbox animation clips | MIT (© Microsoft) | `Assets/GsplatRig/RocketboxAnimations/LICENSE-Microsoft-Rocketbox.md` |
| SMPL-X model, AMASS motion, Mixamo clips | **Not included.** Obtain them under their own licences | see *The SMPL-X path* below |

## What is in the box

| | |
|---|---|
| `Assets/gsplat-unity/` | The 3DGS renderer. Imports PLY, GPU radix sort, unified cross-object sorting, URP/HDRP/Built-in. |
| `Assets/GsplatRig/` | The rigging toolkit: proxy ingestion, rig bake, runtime GPU skinning, URP skinning pass. |
| `Assets/GsplatRig/SampleFigures/` | The sample 3DGS human, rigged (Mixamo path) and ready to animate. |
| `Assets/GsplatRig/Samples/` | `GsplatRigSample.unity`: a row of copies of the sample figure, each cycling through 10 Rocketbox clips. |
| `Assets/GsplatRig/RocketboxAnimations/` | A representative subset of Microsoft Rocketbox motion (MIT). |
| `Assets/GsplatRig/PythonTools/` | The Python sidecars: Poisson proxy extraction, Rocketbox fetch, SMPL-X fitting and evaluation. |
| `Dataset/` | 25 animatable 3DGS humans (24 stylized, 1 photorealistic) with their generated source images. [Dataset/README.md](Dataset/README.md). |
| [RELEASE_NOTES.md](RELEASE_NOTES.md) | What was left out of the public release, and why. |

## Quick start

1. Open the project in Unity 6000.4.
2. **Graphics API must be D3D12 or Vulkan**, and **colour space must be Gamma** — see
   `Assets/gsplat-unity/README.md`. Nothing renders otherwise.
3. Add **`Gsplat URP Feature`** *and* **`Gsplat Skinning URP Feature`** to your URP renderer asset
   (the shipped `Assets/Settings/PC_Renderer.asset` already has both). Missing the second one fails
   **silently**: every avatar stands frozen in its rest pose.
4. Open `Assets/GsplatRig/Samples/GsplatRigSample.unity` and press **Play**. To rebuild it, for
   example after adding clips, use `GsplatRig → Sample → Build Sample Scene`.

**What the sample scene shows.** Five copies of the sample figure stand in a row. Each has its own
generated `AnimatorController` that plays the same cycle of 10 Rocketbox clips (wave, idle, clap, look around, laugh, shrug, dance, listen and nod, talk, cheer),
6 s each with half-second crossfades, but each copy starts at a different point of the
cycle and switches at a different moment — so at any instant every copy is doing something
different. It is one rig and one figure throughout; all the variety comes from ordinary Humanoid
clips retargeted by Mecanim. The builder grounds and turns the figures itself and prints what it
measured (foot height and facing per clip) to the console.

Navigation in the sample scene: right-drag to look, `WASD` / arrows to move, `Q`/`E` down/up,
`Shift` fast, `Ctrl` slow, scroll to change speed, `R` to reset, `F1` to hide the legend.

## How the rigging works

Each Gaussian is bound to a **triangle** of a rig proxy mesh — host triangle index, barycentric
coordinate, signed normal offset, and a rest-local rotation quaternion — not to bone indices with
vertex weights. That handles off-surface Gaussians (hair, loose clothing, fingers) far better than
nearest-bone LBS, and gives anisotropic Gaussians a correct rotation from the host triangle's
tangent frame.

Per frame, with skinning enabled:

1. `Animator` updates the skeleton transforms.
2. `GsplatSkinningPass` (URP, `BeforeRendering`) dispatches `GsplatSkinning.compute`: LBS- or
   DQS-skin the proxy vertices, then place and rotate every Gaussian from its host triangle.
3. `GsplatRenderPass` (URP, `AfterRenderingOpaques`) gathers every renderer's Gaussians into shared
   world-space buffers, sorts the union once by view depth, and issues one draw call.

Rest-pose buffers stay immutable; skinning writes parallel `Deformed*` buffers. Turn skinning off
and the renderer falls back to the rest pose unchanged.

Two proxy sources are included: **(A)** an SMPL-X fit (source only, see below) and **(B)** a Poisson
mesh auto-rigged by Mixamo (the sample figure's route). The paper's third ingestion path, **(C)
direct per-splat capsule skinning**, is **experimental and not part of this release**.

## Making your own figure

1. Reconstruct or generate a 3DGS human as a PLY. The sample and the dataset were made with
   [LHM](https://github.com/aigc3d/LHM) from a single image; see
   `Assets/GsplatRig/PythonTools/lhm_prompts/` if you want to generate the input image too.
2. Extract a watertight proxy mesh from the Gaussian centres:
   `python Assets/GsplatRig/PythonTools/poisson_extract/extract_proxy.py --ply <scan.ply> --out <proxy.obj>`
3. Upload that OBJ to the [Mixamo Auto-Rigger](https://www.mixamo.com/) and download the rigged FBX.
4. Import the FBX with **Animation Type = Humanoid**, then
   `GsplatRig → Bake Rig Proxy from FBX`. **Keep the uploaded OBJ** — the baker uses it to pin the
   proxy→scan transform exactly. Without it the bake falls back to PCA axis matching, which is the
   documented failure source on this path.
5. `GsplatRig → Bake Rigged Gsplat` to produce the per-Gaussian triangle bindings.
6. Add a `GsplatRenderer` + `GsplatSkinningBinding`, point the binding at the skeleton root, and
   drive the skeleton with any Humanoid clip.

Any figure from `Dataset/` goes through the same steps.

## Sample content and provenance

Figures:

- `LHM500M_woman-photoreal` — Google Gemini image, reconstructed by LHM

Rocketbox clips included in this release:

- `m_wave_01`
- `f_idle_neutral_02`
- `m_claphands_01`
- `m_idle_look_around_02`
- `f_gestic_laugh_loud`
- `m_gestic_shrug_02`
- `f_dancing_cool`
- `f_gestic_listen_accept_03`
- `m_gestic_talk_relaxed_02`
- `f_cheer_03`
- `f_walk_neutral_01` — not in the sample cycle: a walk plays on the spot, because the skinning binding cancels root motion
- `m_walk_neutral` — not in the sample cycle: a walk plays on the spot, because the skinning binding cancels root motion

The full Rocketbox library is 471 clips at
<https://github.com/microsoft/Microsoft-Rocketbox>; fetch more with
`Assets/GsplatRig/PythonTools/rocketbox_fetch/fetch_rocketbox_animations.py`, then
`GsplatRig → Rocketbox → Verify Animation Library`.

Rocketbox clips are motion-capture **takes**, not authored loops, so they are imported with
`loopTime` *and* `loopPose`. Retargeting also stands a figure 3–7 cm off the ground, because Mecanim
normalises hip height by leg length and a Rocketbox biped's hips sit at a different fraction of its
leg length than a fitted proxy's — the sample scene measures that per figure and corrects it at
placement.

## The SMPL-X path

`SmplxFitToRigProxy.cs`, `SmplxPoseDriver.cs` and `PythonTools/smplx_fit/` are included as **source
only**. They implement the alternative proxy source: fit the SMPL-X parametric body model to the
Gaussian cloud instead of auto-rigging a Poisson mesh, which yields 55 joints (per-finger, jaw,
eyes), a clean closed surface, and an exact proxy→scan transform.

**No SMPL-X model files, fitted rigs, fit parameters or motion data are included, and none may be
by us.** SMPL-X is licensed by Max Planck for non-commercial scientific research only
(<https://smpl-x.is.tue.mpg.de/modellicense.html>), and its `.npz` model files are downloaded per
registered user. To use this path, register there, download the model into
`PythonTools/smplx_fit/models_smplx_v1_1/`, and run the fit yourself — the batch script re-fits
the whole dataset in under an hour on a GPU. Whether the fitted *parameter files* may be published
has been asked of the SMPL-X team; see `Dataset/README.md`.

## Known limitations

- **No per-Gaussian SH rotation under skinning.** Skinned avatars are drawn at SH degree 0. If a
  skinned figure looks flatly lit, this is why.
- **Shoulders and armpits are the weak region** of the triangle binding. Mitigations: switch the
  binding to DQS, hand-paint shoulder weights before auto-rigging, or uniform-remesh the proxy.
- **No cloth or hair simulation.** Hair Gaussians follow head triangles rigidly.
- **No per-finger animation on the Mixamo path** — its default body rig has no finger bones.
- **Face animation is not in this release.** Jaw, gaze and expression are implemented on the SMPL-X
  path only, and depend on that model's expression basis.


## Notice

THE TOOLKIT IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
LIMITED TO WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT.
IN NO EVENT SHALL THE COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY ARISING
FROM, OUT OF OR IN CONNECTION WITH THE DATA OR ITS USE.

## Acknowledgement

> 🤖 ** The toolkit was co-piloted with [Claude Code](https://www.anthropic.com/claude) via a human-in-the-loop coding and agentic engineering workflow.** Please be aware that some code was partially authored by Claude Code under maintainer's review and supervision.


## Citation

```bibtex
@inproceedings{li2026gsplatrig,
  author    = {Li, Ke and Steinicke, Frank},
  title     = {A Source-Agnostic Unity Toolkit for Rigging and Animating {3D} {G}aussian {S}platting Virtual Humans},
  booktitle = {Proceedings of the IEEE International Conference on Telepresence},
  year      = {2026},
  publisher = {IEEE},
  note      = {Code and data: \url{https://github.com/uhhhci/Gsplat-unity-virtual-human}}
}
```

## Contact

Ke Li — ke.li@uni-hamburg.de
