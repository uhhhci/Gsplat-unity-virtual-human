"""
Fit a SMPL-X parametric body model to a 3DGS PLY scan.

Outputs a .smplxfit.json file consumed by the Unity GsplatRig toolkit. Designed
to be the minimum viable fitter: it can produce usable rigs for T-pose scans
out of the box, and supports a second pass for relaxed-pose scans that
continues from a T-pose fit (re-using the same betas).

Usage (T-pose):
    python fit_smplx.py \
        --ply <scan>.ply \
        --out Fits/<scan>.smplxfit.json \
        --smplx-model-dir ./models

Usage (relaxed pose, continuing from T-pose result):
    python fit_smplx.py \
        --ply <scan_relaxed>.ply \
        --out Fits/<scan_relaxed>.smplxfit.json \
        --smplx-model-dir ./models \
        --init-fit Fits/<scan>.smplxfit.json \
        --fit-pose

See README.md for landmark hint format and tuning notes.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData


def load_ply_points(path: Path) -> np.ndarray:
    """Load Gaussian centers (x, y, z) from a 3DGS PLY file. Ignores SH, opacity, etc."""
    ply = PlyData.read(str(path))
    v = ply["vertex"]
    return np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)


def remove_ground_plane(points: np.ndarray, thresh_frac: float = 0.01,
                        margin_frac: float = 0.02, **_):
    """Remove the capture floor before fitting (it otherwise tips the PCA coarse-align over and
    drags the Chamfer fit). Uses the robust floor detector from crop_floor (the floor is the widest
    flat surface at an axis extreme whose normal is NOT along the body's thin depth axis — works for
    any scan orientation, not just Y-up), then half-space-cuts everything below the floor + margin.
    Returns (filtered_points, keep_mask).
    """
    from crop_floor import find_floor_plane
    n = len(points)
    diag = float(np.linalg.norm(points.max(0) - points.min(0)))
    res = find_floor_plane(points, thresh_frac * diag)
    if res is None:
        return points, np.ones(n, dtype=bool)
    normal, d, _ = res
    signed = points @ normal + d
    keep = signed >= margin_frac * diag
    return points[keep], keep


def umeyama_similarity(src: np.ndarray, dst: np.ndarray):
    """Closed-form similarity transform (uniform scale + rotation + translation) src -> dst.

    Returns (scale, R, t) such that scale * R @ src.T + t ≈ dst.T.
    """
    assert src.shape == dst.shape and src.shape[1] == 3
    mu_src, mu_dst = src.mean(0), dst.mean(0)
    src_c, dst_c = src - mu_src, dst - mu_dst
    H = src_c.T @ dst_c / len(src)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    var_src = (src_c ** 2).sum() / len(src)
    scale = (S * np.array([1, 1, d])).sum() / var_src
    t = mu_dst - scale * R @ mu_src
    return float(scale), R, t


def pca_axes(points: np.ndarray):
    """Right-handed PCA axes (3 unit vectors as columns) and the centroid."""
    centroid = points.mean(0)
    cov = np.cov((points - centroid).T)
    _, axes = np.linalg.eigh(cov)
    axes = axes[:, ::-1]  # largest variance first
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    return axes, centroid


def coarse_align_pca(scan_pts: np.ndarray, smplx_pts: np.ndarray):
    """Rough initial alignment using PCA axes + variance ratio for scale.

    Heuristic — fine for T-pose scans. For arbitrary poses, use landmarks.
    """
    scan_axes, scan_centroid = pca_axes(scan_pts)
    smplx_axes, smplx_centroid = pca_axes(smplx_pts)
    R = scan_axes @ smplx_axes.T
    scan_var = ((scan_pts - scan_centroid) ** 2).sum() / len(scan_pts)
    smplx_var = ((smplx_pts - smplx_centroid) ** 2).sum() / len(smplx_pts)
    scale = float(np.sqrt(scan_var / max(smplx_var, 1e-9)))
    t = scan_centroid - scale * R @ smplx_centroid
    return scale, R, t


def chamfer_loss(a: torch.Tensor, b: torch.Tensor, chunk: int = 4096, trim: float = 0.0) -> torch.Tensor:
    """Symmetric (mean) point-to-point Chamfer distance between two point sets.

    Chunked along the first set to keep peak memory bounded even for 50k-point scans.

    `trim` (0..1) drops that fraction of the largest a->b residuals before averaging,
    making the loss robust to scan points that have no body correspondence (residual
    floor, bulky clothing, hair). Only the a->b direction is trimmed; the b->a direction
    (every model vertex must still find a scan point) is kept intact so the body can't
    collapse into a dense cluster.
    """
    def one_sided(p, q, do_trim):
        mins = []
        for i in range(0, p.shape[0], chunk):
            d2 = torch.cdist(p[i:i + chunk], q).square()
            mins.append(d2.min(dim=1).values)
        mins = torch.cat(mins)
        if do_trim and 0.0 < trim < 1.0:
            k = max(1, int(mins.numel() * (1.0 - trim)))
            mins = torch.topk(mins, k, largest=False).values
        return mins.mean()
    return one_sided(a, b, True) + one_sided(b, a, False)


def rotation_6d_to_matrix(r6: torch.Tensor) -> torch.Tensor:
    """Continuous 6D rotation representation -> 3x3 matrix (Zhou et al. 2019).

    Avoids singularities of axis-angle / Euler during gradient-based optimization.
    """
    a1, a2 = r6[..., :3], r6[..., 3:]
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = torch.nn.functional.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def matrix_to_6d(R: np.ndarray) -> np.ndarray:
    return np.concatenate([R[:, 0], R[:, 1]], axis=-1)


def build_smplx(model_dir: Path, gender: str, device: torch.device):
    """Instantiate a SMPL-X model. Imports lazily so --help works without smplx installed."""
    try:
        import smplx
    except ImportError as e:
        raise RuntimeError(
            "The 'smplx' package is required. Install with: pip install smplx\n"
            f"Original error: {e}"
        )
    if not model_dir.exists():
        raise FileNotFoundError(
            f"SMPL-X model directory not found: {model_dir}\n"
            "Download SMPLX_NEUTRAL.npz (and optionally MALE/FEMALE) from\n"
            "https://smpl-x.is.tue.mpg.de/ and place them at this directory.\n"
            "Note: SMPL-X is licensed for non-commercial research only."
        )
    return smplx.create(
        str(model_dir),
        model_type="smplx",
        gender=gender,
        use_pca=False,
        flat_hand_mean=True,
        num_betas=10,
    ).to(device)


# 55 joints * 3 axis-angle params, in the canonical SMPL-X order used by the
# `smplx` package's forward(): global_orient (1) + body_pose (21) + jaw + L/R eye + L/R hand (15 each).
N_JOINTS = 55
POSE_DIM = N_JOINTS * 3
BODY_POSE_SLICE = slice(3, 3 + 21 * 3)   # 21 body joints after global root

# body_pose[i] drives joint i+1; joint 0 is the pelvis, carried by global_orient.
BODY_JOINT_NAMES = [
    "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
    "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck",
    "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
]


def pack_pose(global_orient, body_pose, jaw, leye, reye, l_hand, r_hand):
    """Concatenate SMPL-X pose pieces into a single 165-vector (matches Unity schema)."""
    parts = [global_orient, body_pose, jaw, leye, reye, l_hand, r_hand]
    return np.concatenate([p.detach().cpu().numpy().reshape(-1) for p in parts])


def unpack_pose(pose_165: np.ndarray, device: torch.device):
    """Split a 165-vector back into the per-joint tensors `smplx` forward() expects."""
    t = torch.tensor(pose_165, device=device, dtype=torch.float32)
    return dict(
        global_orient=t[0:3].unsqueeze(0),
        body_pose=t[3:3 + 21 * 3].unsqueeze(0),
        jaw_pose=t[3 + 21 * 3:3 + 22 * 3].unsqueeze(0),
        leye_pose=t[3 + 22 * 3:3 + 23 * 3].unsqueeze(0),
        reye_pose=t[3 + 23 * 3:3 + 24 * 3].unsqueeze(0),
        left_hand_pose=t[3 + 24 * 3:3 + 24 * 3 + 15 * 3].unsqueeze(0),
        right_hand_pose=t[3 + 24 * 3 + 15 * 3:].unsqueeze(0),
    )


def run_smplx_forward(model, betas, pose_kwargs):
    """One SMPL-X forward pass. Returns vertices in the model's canonical frame (N, 3)."""
    out = model(
        betas=betas,
        return_verts=True,
        **pose_kwargs,
    )
    return out.vertices[0]


def optimize_fit(
    model,
    scan_pts: torch.Tensor,
    init_scale: float,
    init_R: np.ndarray,
    init_t: np.ndarray,
    init_betas: np.ndarray,
    init_pose: np.ndarray,
    fit_pose: bool,
    iters: int,
    device: torch.device,
    chamfer_trim: float = 0.0,
    frozen_joints=(),
):
    """Joint optimization of (scale, R, t, betas, [pose]) to minimize Chamfer + priors.

    R is parametrized in continuous 6D form (Zhou et al. 2019) to avoid singularities.
    """
    log_scale = torch.tensor(np.log(init_scale), device=device, dtype=torch.float32, requires_grad=True)
    rot6d = torch.tensor(matrix_to_6d(init_R), device=device, dtype=torch.float32, requires_grad=True)
    t_param = torch.tensor(init_t, device=device, dtype=torch.float32, requires_grad=True)
    # Build the (1, 10) tensor first, then mark it a leaf requiring grad. Calling
    # .unsqueeze(0) after requires_grad=True would yield a non-leaf Adam can't optimize.
    betas = torch.tensor(init_betas, device=device, dtype=torch.float32).unsqueeze(0).requires_grad_(True)

    # Body pose is the only meaningful pose for v1; jaw/eyes/hands stay at init.
    pose_t = torch.tensor(init_pose, device=device, dtype=torch.float32)
    body_pose = pose_t[BODY_POSE_SLICE].clone().requires_grad_(fit_pose)

    # Joints Chamfer cannot observe are held at their initial value by zeroing their gradient.
    # Chamfer is a nearest-point metric, so it is blind to rotation about any locally symmetric
    # part: a head is nearly a ball, and rotating it barely moves the surface. Left free, the
    # optimiser will happily park an arbitrary rotation there -- on X-Humans subject 00016 it
    # parked 92 deg at the neck while the Chamfer stayed excellent, which then shows up as the
    # head snapping ~90 deg away from its scanned orientation the moment a clip drives the rig.
    freeze_mask = None
    if frozen_joints:
        idx = [BODY_JOINT_NAMES.index(n) for n in frozen_joints]
        freeze_mask = torch.ones(21, 3, device=device)
        freeze_mask[idx] = 0.0
        freeze_mask = freeze_mask.reshape(-1)

    geom_params = [log_scale, rot6d, t_param, betas]
    pose_params = [body_pose] if fit_pose else []
    optimizer = torch.optim.Adam(
        [
            {"params": geom_params, "lr": 5e-3},
            {"params": pose_params, "lr": 1e-2},
        ]
    )

    for it in range(iters):
        optimizer.zero_grad()
        R = rotation_6d_to_matrix(rot6d)
        scale = log_scale.exp()

        # Compose the pose vector each iteration: body_pose is learned, rest stays at init.
        pose_full = pose_t.clone()
        if fit_pose:
            pose_full = pose_full.clone()
            pose_full[BODY_POSE_SLICE] = body_pose
        pose_kwargs = unpack_pose(pose_full.detach().cpu().numpy(), device)
        if fit_pose:
            pose_kwargs["body_pose"] = body_pose.unsqueeze(0)

        smplx_verts_canonical = run_smplx_forward(model, betas, pose_kwargs)
        smplx_verts_world = scale * (smplx_verts_canonical @ R.T) + t_param

        loss_chamfer = chamfer_loss(scan_pts, smplx_verts_world, trim=chamfer_trim)
        loss_betas = 1e-3 * betas.square().mean()
        loss_pose = 1e-2 * body_pose.square().mean() if fit_pose else torch.tensor(0.0, device=device)
        loss = loss_chamfer + loss_betas + loss_pose

        loss.backward()
        if freeze_mask is not None and body_pose.grad is not None:
            body_pose.grad.mul_(freeze_mask)
        optimizer.step()

        if it % max(iters // 10, 1) == 0 or it == iters - 1:
            print(f"  iter {it:4d}: chamfer={loss_chamfer.item():.5f}  "
                  f"betas={loss_betas.item():.5f}  pose={loss_pose.item():.5f}")

    with torch.no_grad():
        R_final = rotation_6d_to_matrix(rot6d).cpu().numpy()
        scale_final = float(log_scale.exp().item())
        t_final = t_param.cpu().numpy()
        betas_final = betas[0].cpu().numpy()
        pose_final = pose_t.cpu().numpy().copy()
        if fit_pose:
            pose_final[BODY_POSE_SLICE] = body_pose.detach().cpu().numpy()

    return scale_final, R_final, t_final, betas_final, pose_final


def write_debug_mesh(model, betas, pose_full, scale, R, t, device, out_obj_path: Path):
    """Write the fitted SMPL-X mesh as a Wavefront .obj for visual sanity check."""
    with torch.no_grad():
        betas_t = torch.tensor(betas, device=device, dtype=torch.float32).unsqueeze(0)
        pose_kwargs = unpack_pose(pose_full, device)
        verts_canonical = run_smplx_forward(model, betas_t, pose_kwargs).cpu().numpy()
    verts_world = scale * verts_canonical @ R.T + t
    faces = model.faces  # (F, 3)
    with open(out_obj_path, "w") as f:
        for v in verts_world:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for tri in faces:
            f.write(f"f {tri[0] + 1} {tri[1] + 1} {tri[2] + 1}\n")
    print(f"  wrote debug mesh: {out_obj_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ply", required=True, type=Path, help="Input 3DGS PLY scan.")
    p.add_argument("--out", required=True, type=Path, help="Output .smplxfit.json path.")
    p.add_argument("--smplx-model-dir", required=True, type=Path,
                   help="Directory containing SMPLX_{NEUTRAL,MALE,FEMALE}.npz from MPI.")
    p.add_argument("--gender", choices=["neutral", "male", "female"], default="neutral")
    p.add_argument("--init-fit", type=Path, default=None,
                   help="Previous .smplxfit.json to continue from (reuses betas+scale, refines R/t/pose).")
    p.add_argument("--fit-pose", action="store_true",
                   help="Also optimize body pose (21 joints). Use for non-T-pose scans.")
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--debug-mesh", action="store_true", help="Also write a .obj of the fitted SMPL-X mesh.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-scan-points", type=int, default=20000,
                   help="Random subsample of the scan used during optimization (memory bound).")
    p.add_argument("--crop-ground", action=argparse.BooleanOptionalAction, default=True,
                   help="RANSAC-remove the dominant horizontal floor plane before fitting (default on). "
                        "Critical for floor-containing scans: the floor otherwise tips the PCA "
                        "coarse-align over and drags the Chamfer fit toward the ground.")
    p.add_argument("--ground-thresh-frac", type=float, default=0.01,
                   help="Floor-plane inlier thickness as a fraction of the scan bbox diagonal.")
    p.add_argument("--freeze-joints", nargs="*", default=[], choices=BODY_JOINT_NAMES,
                   metavar="JOINT",
                   help="Body joints to hold at their initial pose. Use for joints a nearest-point "
                        "metric cannot observe (e.g. 'neck head' -- a head is nearly a ball, so "
                        "Chamfer barely changes as it rotates and the optimiser parks arbitrary "
                        "rotations there). Default: none, so existing fits are unaffected.")
    p.add_argument("--chamfer-trim", type=float, default=0.0,
                   help="Drop this fraction (0..1) of the largest scan->model residuals from the "
                        "Chamfer loss — robust to residual floor / bulky clothing / hair. Try 0.1.")
    args = p.parse_args()

    device = torch.device(args.device)
    print(f"Loading scan: {args.ply}")
    scan_pts_np = load_ply_points(args.ply)
    print(f"  {len(scan_pts_np)} raw scan points.")
    if args.crop_ground:
        before = len(scan_pts_np)
        scan_pts_np, _ = remove_ground_plane(scan_pts_np, thresh_frac=args.ground_thresh_frac)
        removed = before - len(scan_pts_np)
        if removed:
            print(f"  cropped {removed} ground-plane points ({100 * removed / before:.1f}%).")
        else:
            print("  no dominant horizontal plane found; nothing cropped.")
    if len(scan_pts_np) > args.max_scan_points:
        idx = np.random.default_rng(0).choice(len(scan_pts_np), args.max_scan_points, replace=False)
        scan_pts_np = scan_pts_np[idx]
    print(f"  {len(scan_pts_np)} scan points used for fitting.")
    scan_pts = torch.tensor(scan_pts_np, device=device)

    print(f"Loading SMPL-X model ({args.gender})...")
    model = build_smplx(args.smplx_model_dir, args.gender, device)

    # Canonical T-pose vertices (zero pose, zero betas) for the coarse-alignment heuristic.
    with torch.no_grad():
        zero_betas = torch.zeros(1, 10, device=device)
        zero_pose = unpack_pose(np.zeros(POSE_DIM, dtype=np.float32), device)
        canonical_verts = run_smplx_forward(model, zero_betas, zero_pose).cpu().numpy()

    # Initialize.
    if args.init_fit is not None:
        print(f"Continuing from: {args.init_fit}")
        with open(args.init_fit) as f:
            prev = json.load(f)
        init_scale = float(prev["scale"])
        init_R = np.array(prev["R"], dtype=np.float32).reshape(3, 3)
        init_t = np.array(prev["t"], dtype=np.float32)
        init_betas = np.array(prev["betas"], dtype=np.float32)
        init_pose = np.array(prev["pose"], dtype=np.float32)
    else:
        print("Coarse aligning via PCA + variance ratio...")
        init_scale, init_R, init_t = coarse_align_pca(scan_pts_np, canonical_verts)
        init_betas = np.zeros(10, dtype=np.float32)
        init_pose = np.zeros(POSE_DIM, dtype=np.float32)
        print(f"  init scale={init_scale:.4f}, |t|={np.linalg.norm(init_t):.4f}")

    print(f"Optimizing for {args.iters} iterations (fit_pose={args.fit_pose}"
          + (f", frozen={' '.join(args.freeze_joints)}" if args.freeze_joints else "") + ")...")
    scale, R, t, betas, pose = optimize_fit(
        model, scan_pts, init_scale, init_R, init_t, init_betas, init_pose,
        fit_pose=args.fit_pose, iters=args.iters, device=device,
        chamfer_trim=args.chamfer_trim, frozen_joints=tuple(args.freeze_joints),
    )

    smplx_model_name = f"SMPLX_{args.gender.upper()}"
    fit = {
        "smplx_model": smplx_model_name,
        "betas": betas.tolist(),
        "pose": pose.tolist(),
        "scale": scale,
        "R": R.flatten().tolist(),
        "t": t.tolist(),
        "scan_asset_guid": None,  # Unity importer fills this in when ingesting the file.
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(fit, f, indent=2)
    print(f"Wrote: {args.out}")

    if args.debug_mesh:
        obj_path = args.out.with_suffix(".debug.obj")
        write_debug_mesh(model, betas, pose, scale, R, t, device, obj_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
