"""
Crop the floor plane out of a 3DGS PLY, preserving every Gaussian attribute (SH, opacity,
scale, rotation, ...) for the kept points.

Finds the floor as a dense planar slab at one EXTREME of the cloud with the body entirely on
one side (not the densest plane overall — that can be a slab through the body). Then does a
half-space cut: removes everything below `cut` height above the floor plane, so feet/shoes
that rise above the cut are kept.

Only needs numpy + plyfile (the `smplx` conda env has both).

Usage:
    python crop_floor.py --ply <scan>.ply \
                         --out <scan>_nofloor.ply
    python crop_floor.py --ply <in> --margin-frac 0.04 --dry-run   # preview, remove more
"""

import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


def find_floor_plane(pts, thresh, band_frac=0.06):
    """Find the floor: the widest flat surface at an axis extreme whose normal is NOT along the
    thin (depth) axis of the body.

    Decoys this avoids: (1) the body's flat front/back silhouette — a huge planar surface, but its
    normal points along the body's THINNEST axis (depth), so we reject normals ~parallel to it;
    (2) the head/hand caps — high point count but tiny in-plane area, so scoring by in-plane area
    (not count) skips them. Among valid extremes the floor is the largest-area plane. The normal is
    then oriented from the floor toward the global centroid (body on the +side) so 'up' can't invert.
    Returns (normal, d, inlier_mask), or None.
    """
    gc = pts.mean(0)
    extent = np.ptp(pts, axis=0)
    depth_axis = int(np.argmin(extent))          # body's thinnest axis (front-back)
    best = None  # (area, normal, d, centroid)
    for axis in range(3):
        coord = pts[:, axis]
        rng = float(np.ptp(coord))
        if rng < 1e-9:
            continue
        for extreme in (float(coord.max()), float(coord.min())):
            seed = np.abs(coord - extreme) < band_frac * rng
            if int(seed.sum()) < 20:
                continue
            P = pts[seed]
            c = P.mean(0)
            _, _, Vt = np.linalg.svd(P - c)
            nrm = Vt[2]
            if abs(nrm[depth_axis]) > 0.8:       # normal ~ depth axis -> body silhouette, not floor
                continue
            d = -float(nrm @ c)
            m = np.abs(pts @ nrm + d) < thresh
            if int(m.sum()) < 20:
                continue
            Q = pts[m] - pts[m].mean(0)
            sv = np.linalg.svd(Q, compute_uv=False)
            area = float(sv[0] * sv[1])          # in-plane spread (floor = wide, head = small)
            if best is None or area > best[0]:
                best = (area, nrm, d, c)
    if best is None:
        return None
    _, nrm, d, c = best

    # Refine: refit the plane on its own inliers a few times so it locks onto the TRUE (possibly
    # tilted) floor orientation. Otherwise the cut plane isn't parallel to a sloped floor and leaves
    # a wedge of floor on the high side.
    for _ in range(5):
        m = np.abs(pts @ nrm + d) < thresh
        if int(m.sum()) < 20:
            break
        P = pts[m]
        cc = P.mean(0)
        _, _, Vt = np.linalg.svd(P - cc)
        nrm = Vt[2]
        d = -float(nrm @ cc)
        c = cc

    if (gc - c) @ nrm < 0:                        # orient toward the body (global centroid)
        nrm, d = -nrm, -d
    inliers = np.abs(pts @ nrm + d) < thresh
    return nrm, d, inliers


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ply", required=True, type=Path)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--thresh-frac", type=float, default=0.01,
                   help="Floor-plane fit thickness as a fraction of the bbox diagonal.")
    p.add_argument("--margin-frac", type=float, default=0.03,
                   help="Cut height ABOVE the floor plane (fraction of bbox diagonal, default 0.03 "
                        "~ 8cm). Everything below is removed. Higher = removes more (risks feet); "
                        "lower/negative = keeps more floor.")
    p.add_argument("--dry-run", action="store_true", help="Report only; do not write output.")
    args = p.parse_args()

    ply = PlyData.read(str(args.ply))
    v = ply["vertex"].data
    pts = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float64)
    n = len(pts)
    diag = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    thresh = args.thresh_frac * diag

    res = find_floor_plane(pts, thresh)
    if res is None:
        print("No floor-like plane found (no planar slab at an extreme with the body on one side).")
        return 0
    normal, d, inliers = res
    signed = pts @ normal + d
    cut = args.margin_frac * diag
    keep = signed >= cut
    removed = int((~keep).sum())

    print(f"Loaded {n} Gaussians.  bbox diagonal={diag:.3f}")
    print(f"Floor plane: normal=({normal[0]:+.3f},{normal[1]:+.3f},{normal[2]:+.3f})  "
          f"inliers={int(inliers.sum())} ({100*inliers.mean():.1f}%)")
    print(f"Cut {cut:.4f} above plane.  body kept spans signed-dist "
          f"[{signed[keep].min():.3f}, {signed[keep].max():.3f}]")
    print(f"Keeping {int(keep.sum())} Gaussians, removing {removed} floor/below ({100*removed/n:.1f}%).")

    if args.dry_run:
        print("(dry run — nothing written)")
        return 0

    out = args.out or args.ply.with_name(args.ply.stem + "_nofloor.ply")
    el = PlyElement.describe(v[keep], "vertex")
    PlyData([el], text=False, byte_order="<").write(str(out))
    print(f"Wrote {out}  ({int(keep.sum())} Gaussians, all attributes preserved).")
    return 0


if __name__ == "__main__":
    main()
