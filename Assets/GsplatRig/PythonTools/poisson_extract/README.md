# Poisson Proxy-Mesh Extractor

Extracts a watertight proxy mesh from a 3DGS PLY via screened Poisson reconstruction. The output
`.obj` is uploaded to the [Mixamo Auto-Rigger](https://www.mixamo.com/) to get a rigged FBX, which
the Unity GsplatRig toolkit ingests as a `RigProxyAsset`. This is the rigging path the shipped
sample figure was made with; the SMPL-X path under [../smplx_fit/](../smplx_fit/) is the
higher-quality alternative when the SMPL-X model is available to you.

Backed by [PyMeshLab](https://pymeshlab.readthedocs.io/) (MeshLab's screened Poisson — Kazhdan &
Hoppe 2013).

## Install

```bash
cd Assets/GsplatRig/PythonTools/poisson_extract
python -m venv .venv
.venv\Scripts\activate          # Windows
# or: source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

Tested on Python 3.13 / pymeshlab 2025.7. Python 3.12 should also work.

## Extract a proxy mesh

Recommended Mixamo-ready settings, shown on the shipped sample figure:

```bash
python extract_proxy.py \
    --ply ../../SampleFigures/LHM500M_woman-photoreal.ply \
    --out mixamo_upload/LHM500M_woman-photoreal_proxy.obj \
    --remesh-uniform 0.02
```

On a 40K-Gaussian LHM figure this produces ~18–23K verts / ~35–47K tris in about 30 s. The
bounding box matches the source PLY within ~2%. `mixamo_upload/` already holds the OBJ the sample
figure was rigged from, so a re-bake of the sample can pin the proxy→scan transform exactly.

Tuning knobs:

- `--depth 10` — finer Poisson reconstruction (slower; default 9 is fine for ~40K-Gaussian human
  scans).
- `--density-quantile 0.10` (default) — trim the bottom 10% of Poisson-extrapolated vertices. The
  Poisson algorithm tends to "balloon" out behind/in front of the body silhouette where input points
  are sparse; this culls those regions. `0.05` for milder trimming, `0.20` for a tighter silhouette
  (may cut legitimate hair/finger geometry). **If the feet or lower legs are missing in the output,
  drop this to `0.03–0.05` AND set a floor clip (below)** — foot Gaussians often have low Poisson
  density because of noisy floor-contact normals, but loosening the trim alone tends to let a
  ground-plane reflection through.
- `--clip-axis z --clip-min <height>` — drop input Gaussians below the cut, before Poisson runs.
  For a *captured* scan with a floor in frame, pick the threshold from a histogram of the up-axis
  coordinate (the spike between the soles and the ground). Generated figures need no clip.
- `--clip-keep-x-range MIN,MAX` / `--clip-keep-y-range MIN,MAX` — pair with the clip to keep
  points inside an in-plane box even if they fall below the cut, for a floor patch that is laterally
  offset from the body (one-sided capture).
- `--mirror-x-plane <P> --mirror-source-x MIN,MAX --mirror-z-max Z` — synthesise input points by
  reflecting a well-captured limb onto a sparsely captured one. Only for one-sided captures that
  left a known limb absent; symmetric scans do not need it.
- `--remesh-uniform 0.02` — isotropic remesh to 2 cm target edges. **Strongly recommended** before
  Mixamo upload: irregular triangle density around hair and clothing causes more Gaussian jitter
  under animation. `0` skips it.
- `--output-scale 100` (default) — multiply OBJ vertices by 100 before writing, because Mixamo
  interprets uploads as centimetres and a 3DGS human is in metres. Leave at the default unless your
  PLY is not metric.
- `--normal-k 30` — KNN for normal estimation, only used with `--no-gaussian-normals` (the default
  derives normals from each Gaussian's smallest axis, which is much cleaner).
- `--max-points 200000` — random subsample if the scan has more Gaussians than this.

Sanity check: open the OBJ alongside the PLY in MeshLab. The proxy should hug the body within a
couple of centimetres on the trunk and limbs. Looser around hair and loose clothing is fine — the
runtime triangle binding absorbs normal offsets.

## Mixamo workflow

1. Go to <https://www.mixamo.com/> (free Adobe account; rigged characters are free for any use,
   commercial included — but the *animation clips* may not be redistributed, which is why this
   release ships Microsoft Rocketbox motion instead).
2. **Upload Character** → drop in the `.obj`. Mixamo assumes centimetres; the extractor's default
   output already is.
3. Place the landmarks Mixamo asks for on the front-facing figure: chin, both wrists, both elbows,
   both knees, groin. The figures are in an A-pose rather than a strict T-pose; Mixamo tolerates
   this.
4. **Skeleton settings:** the standard skeleton is enough for body animation (no finger bones).
5. **Next** → wait for the auto-rig.
6. **Download**: **FBX Binary**, **T-pose**, **No animation**. Save it as
   `Assets/GsplatRig/RigSources/<figure>/<figure>_proxy.fbx` — the folder name must equal the
   figure's PLY stem, which is how the sample-scene builder pairs them.

In Unity:

1. Select the imported FBX. Under **Model**, leave **Scale Factor = 1** and **Convert Units** on:
   the cm-scale OBJ → cm-scale FBX → metre-scale mesh in Unity, all automatic.
2. Under **Rig**, set **Animation Type = Humanoid**, **Avatar Definition = Create From This
   Model**, Apply. The green check next to the Avatar confirms a valid Humanoid Avatar.
3. `GsplatRig → Bake Rig Proxy from FBX` produces `<figure>_mixamo.rigproxy.asset` + `.bytes`.
   Keep the uploaded OBJ in `mixamo_upload/`: the baker fits the FBX mesh back onto it to recover
   the exact proxy→scan transform, and falls back to PCA axis matching without it.
4. `GsplatRig → Bake Rigged Gsplat` binds every Gaussian to a proxy triangle.

## Known limitations

- Poisson can leave holes around hair and loose clothing where Gaussian centres are sparse. Mixamo
  does not need a hole-free mesh for landmark placement, but if its auto-rig fails, close the holes
  in MeshLab (Filters → Remeshing → Close Holes) and re-upload.
- For scans that are not close to a T-pose, Mixamo's auto-rigger may complain. Pose-correct in
  Blender before uploading.
- The default Mixamo skeleton has no finger bones. Per-finger animation needs Mixamo's "with
  fingers" preset or hand-authored bones, or the SMPL-X path.
- Poisson proxies of loose clothing fuse limbs to the torso (high genus), which degrades the
  auto-rig's joint placement. The SMPL-X path has no such failure mode.
