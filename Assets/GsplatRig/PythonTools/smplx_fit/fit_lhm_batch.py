"""
Batch-fit SMPL-X to every LHM-generated 3DGS PLY and export a Unity rig package for each.

LHM (https://github.com/aigc3d/LHM) emits its Gaussians in **SMPL-X canonical space** — verified
empirically: fitting with an identity initialisation converges to scale=0.995, R=I, t~0 and the
starting Chamfer is already near the final value. That gives this batch two advantages over the
generic `fit_smplx.py` invocation used for captured scans:

  * **Identity init instead of PCA.** The PCA coarse-align is the fragile step for a T-pose figure
    (arm span ~= body height, so the two dominant axes have nearly equal variance and the sign of
    each axis is arbitrary). Since we already know the answer is near-identity, seeding it removes
    the whole failure mode.
  * **No pose optimisation.** LHM's canonical pose IS the SMPL-X zero pose, so `--fit-pose` only
    absorbs hair/clothing noise into a ~2 deg per-joint rest pose. Keeping the rest pose at exactly
    zero means the baked rig's rest state is the canonical one, which is what the AMASS clips assume.

Only `betas` (body shape) and the near-identity similarity transform are actually solved for.

There is also no capture floor in an LHM output, so ground cropping is disabled.

Usage:
    conda run -n smplx python fit_lhm_batch.py
    conda run -n smplx python fit_lhm_batch.py --only woman-photoreal knight-3D
    conda run -n smplx python fit_lhm_batch.py --ply-dir <folder of PLYs> --out-dir Fits

Each run is a fresh optimisation on the GPU, so two runs on the same PLY agree to within the
optimiser's noise floor rather than bit for bit; eval_fit_accuracy.py reports the residuals.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_project_root(start: Path) -> Path:
    """The Unity project root: the nearest ancestor holding ProjectSettings/ProjectVersion.txt.

    This script ships in two layouts -- Tools/smplx_fit/ in the internal repo and
    Assets/GsplatRig/PythonTools/smplx_fit/ in the public one -- so a fixed number of parent
    hops would be right in one and silently wrong in the other."""
    for p in [start] + list(start.parents):
        if (p / "ProjectSettings" / "ProjectVersion.txt").exists():
            return p
    return start.parent.parent


PROJECT = find_project_root(HERE)

# Which folder of PLYs to fit when --ply-dir is not given: the released dataset if this is the
# public layout, the internal LHM figure folder otherwise.
_PLY_DIR_CANDIDATES = [PROJECT / "Dataset" / "ply", PROJECT / "Assets" / "LHM3DGSFigures"]
DEFAULT_PLY_DIR = next((d for d in _PLY_DIR_CANDIDATES if d.exists()), _PLY_DIR_CANDIDATES[0])
DEFAULT_OUT_DIR = PROJECT / "Assets" / "GsplatRig" / "Fits"
DEFAULT_MODEL_DIR = HERE / "models_smplx_v1_1" / "models"

# The near-identity seed. `fit_smplx.py --init-fit` reads betas/pose/scale/R/t from this and
# refines from there instead of running the PCA coarse-align.
IDENTITY_INIT = {
    "smplx_model": "SMPLX_NEUTRAL",
    "betas": [0.0] * 10,
    "pose": [0.0] * 165,
    "scale": 1.0,
    "R": [1, 0, 0, 0, 1, 0, 0, 0, 1],
    "t": [0.0, 0.0, 0.0],
    "scan_asset_guid": None,
}


def run(cmd, cwd):
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=str(cwd))
    if r.returncode != 0:
        raise SystemExit(f"command failed (rc={r.returncode})")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ply-dir", type=Path, default=DEFAULT_PLY_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--smplx-model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--iters", type=int, default=600)
    p.add_argument("--chamfer-trim", type=float, default=0.1,
                   help="Drop this fraction of worst scan->model residuals (hair, loose fabric).")
    p.add_argument("--only", nargs="*", default=None,
                   help="Substrings; only PLYs whose stem contains one of these are processed.")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip a figure whose .smplxrig.json already exists.")
    p.add_argument("--no-debug-mesh", action="store_true")
    args = p.parse_args()

    plys = sorted(args.ply_dir.glob("*.ply"))
    if args.only:
        plys = [f for f in plys if any(s in f.stem for s in args.only)]
    if not plys:
        raise SystemExit(f"No PLYs matched under {args.ply_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        init_path = Path(td) / "identity.smplxfit.json"
        init_path.write_text(json.dumps(IDENTITY_INIT))

        failures = []
        for i, ply in enumerate(plys, 1):
            stem = ply.stem
            fit_json = args.out_dir / f"{stem}.smplxfit.json"
            rig_json = args.out_dir / f"{stem}.smplxrig.json"
            print(f"\n=== [{i}/{len(plys)}] {stem} ===", flush=True)

            if args.skip_existing and rig_json.exists():
                print("  already exported; skipping.")
                continue

            try:
                fit_cmd = [
                    sys.executable, "fit_smplx.py",
                    "--ply", ply,
                    "--out", fit_json,
                    "--smplx-model-dir", args.smplx_model_dir,
                    "--init-fit", init_path,
                    "--no-crop-ground",              # LHM output has no capture floor
                    "--chamfer-trim", args.chamfer_trim,
                    "--iters", args.iters,
                ]
                if not args.no_debug_mesh:
                    fit_cmd.append("--debug-mesh")
                run(fit_cmd, cwd=HERE)

                run([
                    sys.executable, "export_rig.py",
                    "--fit", fit_json,
                    "--smplx-model-dir", args.smplx_model_dir,
                    "--out", args.out_dir / stem,
                ], cwd=HERE)
            except SystemExit as e:
                print(f"  !! FAILED on {stem}: {e}", flush=True)
                failures.append(stem)

    print(f"\nDone. {len(plys) - len(failures)}/{len(plys)} figures exported to {args.out_dir}")
    if failures:
        print("Failed: " + ", ".join(failures))
        return 1
    print("Next: open Unity and run  GsplatRig -> Batch: Build LHM SMPL-X Showcase Scene")
    return 0


if __name__ == "__main__":
    sys.exit(main())
