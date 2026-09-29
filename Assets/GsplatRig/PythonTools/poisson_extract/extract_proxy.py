"""
Extract a watertight proxy mesh from a 3DGS PLY scan via screened Poisson reconstruction.

The output .obj is intended for upload to Mixamo Auto-Rigger (mixamo.com), which
returns a rigged FBX that the Unity GsplatRig toolkit ingests via
MixamoFbxToRigProxy. See ../../Assets/GsplatRig/Runtime/RigProxyAsset.cs.

Pipeline:
    1. Load PLY → centers + per-Gaussian rotation quat + scales + opacity.
    2. Derive per-Gaussian surface normals from each Gaussian's smallest-scale
       axis (much cleaner than KNN normal estimation on the centers).
       Fall back to KNN normals with --no-gaussian-normals.
    3. Optionally filter low-opacity Gaussians (--min-opacity).
    4. Screened Poisson reconstruction via PyMeshLab.
    5. Re-orient faces coherently, drop tiny disconnected components, close holes.
    6. Optional density-quantile trim of remaining Poisson extrapolation.
    7. Optional isotropic remesh to uniform edge length.

Usage:
    python extract_proxy.py \\
        --ply <scan>.ply \\
        --out <scan>_proxy.obj \\
        --remesh-uniform 0.02

See README.md for the Mixamo workflow.
"""

import argparse
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pymeshlab as ml
from plyfile import PlyData


def load_gaussians(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load 3DGS PLY → (positions[N,3], quats[N,4]=(w,x,y,z), scales[N,3] linear, opacity[N] linear)."""
    ply = PlyData.read(str(path))
    v = ply["vertex"]
    positions = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)

    # 3DGS quaternion convention: rot_0=w, rot_1=x, rot_2=y, rot_3=z
    quats = np.stack(
        [v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=-1
    ).astype(np.float32)
    norms = np.linalg.norm(quats, axis=-1, keepdims=True)
    quats = quats / np.clip(norms, 1e-8, None)

    # scales stored in log-space
    scales = np.exp(
        np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=-1).astype(np.float32)
    )

    # opacity stored in logit-space; sigmoid → [0, 1]
    raw_op = np.asarray(v["opacity"]).astype(np.float32)
    opacity = 1.0 / (1.0 + np.exp(-raw_op))

    return positions, quats, scales, opacity


def quats_to_rotmats(quats: np.ndarray) -> np.ndarray:
    """Convert (N, 4) quaternions in (w, x, y, z) order to (N, 3, 3) rotation matrices."""
    w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    n = quats.shape[0]
    R = np.empty((n, 3, 3), dtype=np.float32)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def gaussian_normals(quats: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Per-Gaussian surface normal = world-frame direction of the smallest-scale axis.

    Each Gaussian is an oriented ellipsoid; its flattest direction corresponds to the
    local surface normal. We pick the axis with the smallest exp(scale), rotate it
    by the Gaussian's quaternion, and use that as the input normal for Poisson.
    """
    R = quats_to_rotmats(quats)
    # Axis index of the smallest scale per Gaussian
    k = np.argmin(scales, axis=1)
    # Normal = R[:, :, k_i] for each row i
    rows = np.arange(R.shape[0])
    normals = R[rows, :, k]
    # Normalize (R columns should already be unit length, but guard)
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    return normals / np.clip(norms, 1e-8, None)


def orient_normals_outward(positions: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Flip normals so they point away from the point-cloud centroid.

    Heuristic for body-shaped scans: most surface normals on a roughly-convex body
    point outward from the body's central axis. Anything pointing inward (toward
    the centroid) is likely a misoriented Gaussian; flip it.
    """
    centroid = positions.mean(axis=0)
    to_outside = positions - centroid
    dots = np.einsum("ij,ij->i", normals, to_outside)
    flip = dots < 0
    normals[flip] *= -1
    return normals


def poisson_reconstruct(
    positions: np.ndarray,
    normals: np.ndarray,
    depth: int,
    samples_per_node: float,
    point_weight: float,
) -> ml.MeshSet:
    ms = ml.MeshSet()
    ms.add_mesh(
        ml.Mesh(
            vertex_matrix=positions.astype(np.float64),
            v_normals_matrix=normals.astype(np.float64),
        )
    )
    ms.generate_surface_reconstruction_screened_poisson(
        depth=depth,
        preclean=True,
        samplespernode=samples_per_node,
        pointweight=point_weight,
    )
    return ms


def reorient_faces(ms: ml.MeshSet) -> ml.MeshSet:
    """Coherent face winding. Run once right after Poisson."""
    ms.meshing_re_orient_faces_coherently()
    return ms


def drop_small_components_and_close_holes(
    ms: ml.MeshSet,
    min_component_faces: int,
    max_hole_edges: int,
) -> ml.MeshSet:
    """Topology cleanup. Run AFTER density trim — density trim creates new components/holes."""
    if min_component_faces > 0:
        ms.meshing_remove_connected_component_by_face_number(
            mincomponentsize=min_component_faces, removeunref=True
        )
    if max_hole_edges > 0:
        ms.meshing_close_holes(maxholesize=max_hole_edges, selfintersection=True)
    ms.meshing_remove_unreferenced_vertices()
    return ms


def density_trim(ms: ml.MeshSet, density_quantile: float) -> ml.MeshSet:
    if density_quantile <= 0:
        return ms
    m = ms.current_mesh()
    if not m.has_vertex_scalar():
        return ms
    scalars = m.vertex_scalar_array()
    if len(scalars) == 0:
        return ms
    cutoff = float(np.quantile(scalars, density_quantile))
    ms.compute_selection_by_condition_per_vertex(condselect=f"q < {cutoff}")
    ms.meshing_remove_selected_vertices()
    ms.meshing_remove_unreferenced_vertices()
    return ms


def keep_largest_component(ms: ml.MeshSet) -> ml.MeshSet:
    """Split into connected components, keep only the one with the most faces.

    For humanoid scans the body is always the largest component; this is more robust
    than a fixed face-count threshold against e.g. ground-plane Poisson extrapolation,
    detached hair clumps, or chunks of clothing that survived the upstream cull.
    """
    ms.generate_splitting_by_connected_components(delete_source_mesh=True)
    # generate_splitting_by_connected_components assigns sequential ids starting at 1.
    biggest_id, biggest_faces = -1, -1
    for i in range(1, ms.mesh_number() + 1):
        try:
            m = ms.mesh(i)
            if m.face_number() > biggest_faces:
                biggest_id, biggest_faces = i, m.face_number()
        except Exception:
            continue
    if biggest_id < 0:
        return ms
    # Drop all but the biggest.
    for i in range(1, ms.mesh_number() + 1):
        if i == biggest_id:
            continue
        try:
            ms.set_current_mesh(i)
            ms.delete_current_mesh()
        except Exception:
            continue
    ms.set_current_mesh(biggest_id)
    return ms


def remesh_uniform(ms: ml.MeshSet, target_edge: float) -> ml.MeshSet:
    if target_edge <= 0:
        return ms
    ms.meshing_isotropic_explicit_remeshing(
        targetlen=ml.PureValue(target_edge),
        iterations=3,
        splitflag=True,
        collapseflag=True,
        swapflag=True,
        smoothflag=True,
        reprojectflag=True,
    )
    return ms


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--ply", type=Path, required=True, help="Input 3DGS PLY scan")
    p.add_argument("--out", type=Path, required=True, help="Output OBJ for Mixamo upload")
    p.add_argument("--depth", type=int, default=9, help="Poisson octree depth (default 9; 10 = finer)")
    p.add_argument(
        "--samples-per-node",
        type=float,
        default=3.0,
        help="Poisson samples-per-node (default 3.0; higher = smoother reconstruction)",
    )
    p.add_argument(
        "--point-weight",
        type=float,
        default=4.0,
        help="Poisson point-weight (default 4.0; higher = trust the input points more)",
    )
    p.add_argument(
        "--min-opacity",
        type=float,
        default=0.5,
        help="Drop Gaussians with sigmoid(opacity) below this (default 0.5; 0 disables)",
    )
    p.add_argument(
        "--density-quantile",
        type=float,
        default=0.02,
        help="Drop vertices below this Poisson-density quantile (default 0.02; 0 disables)",
    )
    p.add_argument(
        "--min-component-faces",
        type=int,
        default=500,
        help="Drop disconnected components with fewer faces than this (default 500)",
    )
    p.add_argument(
        "--max-hole-edges",
        type=int,
        default=3000,
        help="Close holes with up to this many boundary edges (default 3000; 0 disables)",
    )
    p.add_argument(
        "--keep-largest-component-only",
        action="store_true",
        default=True,
        help="After all cleanup, keep only the largest connected component (default ON; "
             "robust against ground-plane / floating-debris Poisson artifacts)",
    )
    p.add_argument(
        "--no-keep-largest-component-only",
        dest="keep_largest_component_only",
        action="store_false",
        help="Disable the keep-largest-component pass",
    )
    p.add_argument(
        "--remesh-uniform",
        type=float,
        default=0.0,
        help="Target uniform edge length in scan units (e.g. 0.02 m); 0 disables",
    )
    p.add_argument(
        "--no-gaussian-normals",
        action="store_true",
        help="Fall back to KNN normal estimation (default: use Gaussian rot+scale)",
    )
    p.add_argument(
        "--normal-k",
        type=int,
        default=30,
        help="K nearest neighbours for KNN normal estimation (only with --no-gaussian-normals)",
    )
    p.add_argument(
        "--max-points",
        type=int,
        default=200_000,
        help="Random subsample if scan exceeds this many points (default 200k)",
    )
    p.add_argument(
        "--clip-axis",
        type=str,
        default=None,
        choices=[None, "x", "y", "z"],
        help="Height/up axis for pre-Poisson floor clipping. Set together with --clip-min "
             "to drop input Gaussians below the given coordinate before Poisson runs — kills "
             "ground-plane reconstructions that the density-quantile trim can't separate "
             "from real feet. Coordinate is in PLY-native units (typically metres).",
    )
    p.add_argument(
        "--clip-min",
        type=float,
        default=None,
        help="Drop input Gaussians whose --clip-axis coordinate is below this value, before "
             "normal estimation and Poisson. Typical use: --clip-axis z --clip-min -0.95 to "
             "trim 1-2 cm of ground reflection while preserving the feet.",
    )
    p.add_argument(
        "--clip-keep-x-range",
        type=str,
        default=None,
        metavar="MIN,MAX",
        help="With --clip-axis/--clip-min, ALSO keep points within this X range even if they "
             "fall below the floor clip. Use to preserve real feet while killing a one-sided "
             "ground reflection. Example: --clip-keep-x-range=-0.30,0.30 keeps the body's "
             "X-footprint near the floor and drops everything outside.",
    )
    p.add_argument(
        "--clip-keep-y-range",
        type=str,
        default=None,
        metavar="MIN,MAX",
        help="Same as --clip-keep-x-range but for the Y axis. Both X and Y ranges, if given, "
             "must hold simultaneously (i.e., a 2D box in the floor plane).",
    )
    p.add_argument(
        "--mirror-x-plane",
        type=float,
        default=None,
        help="Mirror selected Gaussians across this X coordinate (PLY units). Use to fill in "
             "a sparsely-captured limb by reflecting the well-captured side. Combine with "
             "--mirror-source-x and --mirror-z-max to scope which points get reflected. "
             "Example: if the two legs sit at X=-0.18 and X=+0.10, mirror plane = -0.04 "
             "reflects the left side (X=+0.10) onto the right side (X=-0.18).",
    )
    p.add_argument(
        "--mirror-source-x",
        type=str,
        default=None,
        metavar="MIN,MAX",
        help="X-range of the source (well-captured) side to be mirrored. Required if "
             "--mirror-x-plane is set. Example: 0.0,0.30 selects the left-leg X column.",
    )
    p.add_argument(
        "--mirror-z-max",
        type=float,
        default=None,
        help="Only mirror points whose Z is below this value (PLY units). Use to mirror just "
             "the lower-body region. Required if --mirror-x-plane is set. Example: -0.7 "
             "mirrors everything below the knees.",
    )
    p.add_argument(
        "--output-scale",
        type=float,
        default=100.0,
        help="Scale OBJ vertices by this factor before writing (default 100, i.e. m -> cm). "
             "Mixamo Auto-Rigger assumes uploaded meshes are in centimetres; a meter-scale "
             "OBJ would be auto-rigged as a 1-2 cm character and the resulting FBX would "
             "import into Unity at 1/100 scale. Setting this to 100 produces a Mixamo-ready "
             "cm-scale OBJ; Unity's default FBX importer (Convert Units ON) will scale back "
             "to meters automatically. Set to 1 to write the OBJ in PLY-native units.",
    )
    args = p.parse_args()

    if not args.ply.exists():
        print(f"error: input PLY not found: {args.ply}", file=sys.stderr)
        return 1

    print(f"[1/6] Loading {args.ply} ...", flush=True)
    positions, quats, scales, opacity = load_gaussians(args.ply)
    print(f"      {len(positions):,} Gaussians", flush=True)

    if args.min_opacity > 0:
        keep = opacity >= args.min_opacity
        if keep.sum() < len(positions):
            positions = positions[keep]
            quats = quats[keep]
            scales = scales[keep]
            opacity = opacity[keep]
            print(f"      {len(positions):,} after opacity >= {args.min_opacity}", flush=True)

    if args.clip_axis is not None and args.clip_min is not None:
        axis_idx = {"x": 0, "y": 1, "z": 2}[args.clip_axis]
        above_cut = positions[:, axis_idx] >= args.clip_min
        # Below-cut points may still be kept if they fall within the X/Y exemption box
        # (preserves real feet while killing a one-sided ground reflection that escapes
        # the body's footprint).
        within_box = np.ones(len(positions), dtype=bool)
        if args.clip_keep_x_range is not None:
            xmin, xmax = (float(s) for s in args.clip_keep_x_range.split(","))
            within_box &= (positions[:, 0] >= xmin) & (positions[:, 0] <= xmax)
        if args.clip_keep_y_range is not None:
            ymin, ymax = (float(s) for s in args.clip_keep_y_range.split(","))
            within_box &= (positions[:, 1] >= ymin) & (positions[:, 1] <= ymax)
        # If no exemption box specified, within_box is all-True → behaves like a pure axis clip.
        no_exemption = args.clip_keep_x_range is None and args.clip_keep_y_range is None
        if no_exemption:
            keep = above_cut
        else:
            keep = above_cut | within_box
        dropped = len(positions) - int(keep.sum())
        if dropped > 0:
            positions = positions[keep]
            quats = quats[keep]
            scales = scales[keep]
            opacity = opacity[keep]
            box_note = ""
            if not no_exemption:
                box_note = " (with X/Y exemption box keeping body-footprint points)"
            print(
                f"      {len(positions):,} after {args.clip_axis} >= {args.clip_min}"
                f"{box_note} (dropped {dropped:,} below the cut, e.g. ground reflection)",
                flush=True,
            )

    if len(positions) > args.max_points:
        idx = np.random.default_rng(0).choice(len(positions), size=args.max_points, replace=False)
        positions = positions[idx]
        quats = quats[idx]
        scales = scales[idx]
        print(f"      subsampled to {len(positions):,}", flush=True)

    if args.no_gaussian_normals:
        print("[2/6] KNN normal estimation ...", flush=True)
        # Use pymeshlab's filter as a one-off via an auxiliary MeshSet
        aux = ml.MeshSet()
        aux.add_mesh(ml.Mesh(vertex_matrix=positions.astype(np.float64)))
        aux.compute_normal_for_point_clouds(k=args.normal_k, smoothiter=0, flipflag=False)
        normals = aux.current_mesh().vertex_normal_matrix().astype(np.float32)
    else:
        print("[2/6] Computing per-Gaussian normals from smallest-scale axis ...", flush=True)
        normals = gaussian_normals(quats, scales)
        normals = orient_normals_outward(positions, normals)

    if args.mirror_x_plane is not None:
        if args.mirror_source_x is None or args.mirror_z_max is None:
            print(
                "error: --mirror-x-plane requires --mirror-source-x and --mirror-z-max",
                file=sys.stderr,
            )
            return 1
        sx_lo, sx_hi = (float(s) for s in args.mirror_source_x.split(","))
        src_mask = (
            (positions[:, 0] >= sx_lo)
            & (positions[:, 0] <= sx_hi)
            & (positions[:, 2] <= args.mirror_z_max)
        )
        n_src = int(src_mask.sum())
        if n_src == 0:
            print(
                f"      mirror skipped: no source points in X[{sx_lo},{sx_hi}] z<={args.mirror_z_max}",
                flush=True,
            )
        else:
            src_pos = positions[src_mask].copy()
            src_nrm = normals[src_mask].copy()
            # Reflect through plane X = mirror_x_plane.
            #   new_x = 2 * P - x
            #   normal X-component flips sign; Y/Z unchanged.
            src_pos[:, 0] = 2.0 * args.mirror_x_plane - src_pos[:, 0]
            src_nrm[:, 0] = -src_nrm[:, 0]
            positions = np.concatenate([positions, src_pos], axis=0)
            normals = np.concatenate([normals, src_nrm], axis=0)
            print(
                f"      mirrored {n_src:,} src points through X={args.mirror_x_plane:.3f}; "
                f"total inputs now {len(positions):,}",
                flush=True,
            )

    print(
        f"[3/6] Poisson reconstruction (depth={args.depth}, "
        f"samples_per_node={args.samples_per_node}, point_weight={args.point_weight}) ...",
        flush=True,
    )
    ms = poisson_reconstruct(
        positions,
        normals,
        depth=args.depth,
        samples_per_node=args.samples_per_node,
        point_weight=args.point_weight,
    )
    ms = reorient_faces(ms)
    m = ms.current_mesh()
    print(f"      {m.vertex_number():,} verts / {m.face_number():,} tris", flush=True)

    if args.density_quantile > 0:
        print(f"[4/6] Density trim (quantile={args.density_quantile}) ...", flush=True)
        ms = density_trim(ms, args.density_quantile)
        m = ms.current_mesh()
        print(f"      {m.vertex_number():,} verts / {m.face_number():,} tris", flush=True)
    else:
        print("[4/6] Density trim skipped (--density-quantile 0)", flush=True)

    print(
        f"[5/6] Topology cleanup (drop components <{args.min_component_faces} faces, "
        f"close holes <={args.max_hole_edges} edges) ...",
        flush=True,
    )
    ms = drop_small_components_and_close_holes(
        ms,
        min_component_faces=args.min_component_faces,
        max_hole_edges=args.max_hole_edges,
    )
    m = ms.current_mesh()
    print(f"      {m.vertex_number():,} verts / {m.face_number():,} tris", flush=True)

    if args.remesh_uniform > 0:
        print(f"      uniform remesh (target_edge={args.remesh_uniform}) ...", flush=True)
        ms = remesh_uniform(ms, args.remesh_uniform)
        m = ms.current_mesh()
        print(f"      {m.vertex_number():,} verts / {m.face_number():,} tris", flush=True)

    if args.keep_largest_component_only:
        ms = keep_largest_component(ms)
        m = ms.current_mesh()
        print(f"      {m.vertex_number():,} verts / {m.face_number():,} tris after keep-largest", flush=True)

    if args.output_scale != 1.0:
        m = ms.current_mesh()
        scaled_verts = m.vertex_matrix() * args.output_scale
        new_mesh = ml.Mesh(vertex_matrix=scaled_verts, face_matrix=m.face_matrix())
        ms.add_mesh(new_mesh, set_as_current=True)
        print(
            f"      output-scale x{args.output_scale:g} applied "
            f"(Mixamo-ready cm if scale=100)",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[6/6] Writing {args.out} ...", flush=True)
    ms.save_current_mesh(str(args.out))
    print("done.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
