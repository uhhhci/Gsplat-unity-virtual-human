"""
Evaluate the accuracy of existing SMPL-X fits against their source 3DGS clouds.

Does *not* re-optimise anything: it reloads each `.smplxfit.json`, runs one SMPL-X
forward pass, places the mesh in the scan frame with the stored (scale, R, t), and
measures point-to-point distances in millimetres. Used to produce the fit-accuracy
table (Table I) in the IEEE Telepresence paper, where the point is that the same
fitter is run unchanged over *captured* scans and *generated* (LHM) figures.

    conda run -n smplx python eval_fit_accuracy.py --csv fit_accuracy.csv
    conda run -n smplx python eval_fit_accuracy.py --fits Fits --ply-dir ../../../../Dataset/ply

Metrics per figure:
  scan2model_mm   mean nearest-vertex distance, scan -> fitted mesh, trimmed at
                  `--trim` (default 0.1) to discard hair / loose clothing / residual
                  floor Gaussians that have no body correspondence by construction.
  model2scan_mm   mean nearest-point distance, fitted mesh -> scan (untrimmed:
                  every body vertex must be explained by the cloud).
  height_m        fitted body height (SMPL-X canonical Y-extent * scale), the length
                  scale the percentages are normalised by.

Determinism: a cloud with at most `--max-points` Gaussians (default 40 000, which is
every LHM figure) is used whole, so the numbers are exactly reproducible. Larger clouds
are subsampled with a fixed seed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fit_smplx import (
    build_smplx,
    load_ply_points,
    remove_ground_plane,
    run_smplx_forward,
    unpack_pose,
)


def find_project_root(start: Path) -> Path:
    """The Unity project root: the nearest ancestor holding ProjectSettings/ProjectVersion.txt.

    This script ships in two layouts — Tools/smplx_fit/ in the internal repo and
    Assets/GsplatRig/PythonTools/smplx_fit/ in the public one — so a fixed number of
    parent hops would be right in one and silently wrong in the other."""
    for p in [start] + list(start.parents):
        if (p / "ProjectSettings" / "ProjectVersion.txt").exists():
            return p
    return start.parents[2]


# Where a fit's source cloud is looked for when --ply-dir is not given, relative to the
# project root. The public layout keeps the released avatars in Dataset/ply and the
# rigged sample under Assets/GsplatRig/SampleFigures.
DEFAULT_PLY_DIRS = [
    Path("Dataset/ply"),
    Path("Assets/GsplatRig/SampleFigures"),
]


def nearest_distances(a: torch.Tensor, b: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """For every point in `a`, the Euclidean distance to the nearest point in `b`."""
    out = []
    for i in range(0, a.shape[0], chunk):
        d = torch.cdist(a[i:i + chunk], b)
        out.append(d.min(dim=1).values)
    return torch.cat(out)


def trimmed_mean(d: torch.Tensor, trim: float) -> float:
    if 0.0 < trim < 1.0:
        k = max(1, int(d.numel() * (1.0 - trim)))
        d = torch.topk(d, k, largest=False).values
    return float(d.mean())


def find_ply(ply_dirs, stem: str) -> Path | None:
    for d in ply_dirs:
        p = d / f"{stem}.ply"
        if p.exists():
            return p
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    root_default = find_project_root(Path(__file__).resolve().parent)
    p.add_argument("--root", type=Path, default=root_default,
                   help="Unity project root (default: auto-detected from this script's location).")
    p.add_argument("--fits", type=Path, default=None,
                   help="Directory of .smplxfit.json files (default <root>/Assets/GsplatRig/Fits).")
    p.add_argument("--ply-dir", type=Path, action="append", default=None,
                   help="Directory holding the source PLYs, by fit stem. Repeatable; relative "
                        "paths are resolved against --root. Default: " +
                        ", ".join(str(d) for d in DEFAULT_PLY_DIRS))
    p.add_argument("--floor-scans", nargs="*", default=[],
                   help="Fit stems of scans captured with a floor in frame. The fitter cropped "
                        "the floor before fitting, so the evaluation crops it too. Generated "
                        "figures have no floor and need nothing here.")
    p.add_argument("--smplx-model-dir", type=Path,
                   default=Path(__file__).resolve().parent / "models_smplx_v1_1" / "models")
    p.add_argument("--trim", type=float, default=0.1)
    p.add_argument("--max-points", type=int, default=40000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--csv", type=Path, default=None)
    p.add_argument("--only", nargs="*", default=None,
                   help="Substrings; only fits whose stem contains one of these are evaluated.")
    args = p.parse_args()

    fits_dir = args.fits or (args.root / "Assets" / "GsplatRig" / "Fits")
    ply_dirs = [(d if d.is_absolute() else args.root / d)
                for d in (args.ply_dir or DEFAULT_PLY_DIRS)]
    floor_scans = set(args.floor_scans)
    device = torch.device(args.device)
    # One model per gender, loaded on first use. Every fit records the model it was solved against
    # ("smplx_model"), and it has to be evaluated against the same one: the gendered models differ in
    # joint placement and proportions, so posing a MALE fit's betas and pose on the NEUTRAL model
    # produces a different body than the one the optimiser actually placed against the cloud.
    models = {}

    def model_for(fit):
        gender = fit.get("smplx_model", "SMPLX_NEUTRAL").replace("SMPLX_", "").lower()
        if gender not in models:
            models[gender] = build_smplx(args.smplx_model_dir, gender, device)
        return models[gender], gender

    rng = np.random.default_rng(0)
    rows = []
    for fit_path in sorted(fits_dir.glob("*.smplxfit.json")):
        stem = fit_path.name[: -len(".smplxfit.json")]
        if args.only and not any(s in stem for s in args.only):
            continue
        ply = find_ply(ply_dirs, stem)
        if ply is None:
            print(f"[skip] {stem}: no source PLY found under "
                  + ", ".join(str(d) for d in ply_dirs))
            continue

        fit = json.load(open(fit_path))
        model, gender = model_for(fit)
        betas = torch.tensor(fit["betas"], device=device, dtype=torch.float32).unsqueeze(0)
        pose = np.asarray(fit["pose"], dtype=np.float32)
        scale = float(fit["scale"])
        R = np.asarray(fit["R"], dtype=np.float32).reshape(3, 3)
        t = np.asarray(fit["t"], dtype=np.float32)

        with torch.no_grad():
            verts_canon = run_smplx_forward(model, betas, unpack_pose(pose, device))
            height_m = float(verts_canon[:, 1].max() - verts_canon[:, 1].min()) * scale
            Rt = torch.tensor(R, device=device)
            verts = scale * (verts_canon @ Rt.T) + torch.tensor(t, device=device)

            pts = load_ply_points(ply)
            if stem in floor_scans:
                pts, _ = remove_ground_plane(pts)
            n_full = len(pts)
            if n_full > args.max_points:
                pts = pts[rng.choice(n_full, args.max_points, replace=False)]
            pts_t = torch.tensor(pts, device=device)

            s2m = nearest_distances(pts_t, verts)
            m2s = nearest_distances(verts, pts_t)

        s2m_mm = trimmed_mean(s2m, args.trim) * 1000.0
        m2s_mm = float(m2s.mean()) * 1000.0
        rows.append(dict(
            figure=stem,
            gender=gender,
            n_gaussians=n_full,
            height_m=height_m,
            scan2model_mm=s2m_mm,
            model2scan_mm=m2s_mm,
            scan2model_pct=100.0 * s2m_mm / (height_m * 1000.0),
            model2scan_pct=100.0 * m2s_mm / (height_m * 1000.0),
        ))
        print(f"{stem:34s} N={n_full:6d}  h={height_m:5.3f} m  "
              f"s2m={s2m_mm:6.2f} mm ({rows[-1]['scan2model_pct']:.2f}%)  "
              f"m2s={m2s_mm:6.2f} mm ({rows[-1]['model2scan_pct']:.2f}%)")

    if not rows:
        print("No fits evaluated. Check --fits and --ply-dir.")
        return

    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
