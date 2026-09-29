"""
Export a fitted SMPL-X model as a Unity-ingestible rig package.

Consumes a .smplxfit.json (from fit_smplx.py) + the SMPL-X model, and emits:
  <out>.smplxrig.json   — metadata: counts, joint names, parents, Humanoid bone map.
  <out>.smplxrig.bin    — binary blob: rest mesh verts/faces, top-4 skin weights,
                          per-joint rest world transforms (pos + quaternion),
                          (SXRG v3) T-pose joint positions for the Humanoid Avatar,
                          and (SXRG v2) the sparse facial expression basis.

EXPRESSION BASIS
----------------
SMPL-X's `shapedirs` is (10475, 3, 400) = 300 body-shape + 100 **expression** components —
SMPL-X already contains FLAME's expression space, so no separate FLAME model is involved.
The `smplx` package slices them as `expr_dirs = shapedirs[:, :, 300:300+n]`, and this
exporter uses the same slice.

Expression is a per-vertex blendshape applied BEFORE skinning:

    v_shaped = v_rest + sum_k psi_k * E_k[v]        then LBS/DQS exactly as today

It is also extremely local: only ~970 of the 10475 vertices move more than 1 mm under ANY
of the 100 components, so the basis is stored SPARSE (vertex indices + offsets for the
moving vertices only). At the default 10 components that is ~114 KB rather than the 12.6 MB
a dense 100-component basis would cost.

Offsets are emitted in the same scaled proxy frame as the mesh (the fit's `scale` is folded
in), so the runtime can add them straight onto the rest vertices with no further conversion.

Everything is emitted in the SAME coordinate frame as the input PLY scan (the
fit's scale*R + t mapping is baked in here), which the Unity GSplatImporter stores
verbatim — so the exported proxy mesh lands directly on the rendered Gaussians and
the rig bake's proxy->scan transform is identity.

The Unity-side SmplxFitToRigProxy reads these two files and produces a RigProxyAsset
(+ a skeleton prefab with a Humanoid Avatar) identical in shape to the Mixamo path.

Usage:
    python export_rig.py \
        --fit Fits/<figure>.smplxfit.json \
        --smplx-model-dir ./models_smplx_v1_1/models \
        --out Fits/<figure>
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

from fit_smplx import build_smplx, unpack_pose, run_smplx_forward, N_JOINTS


# Canonical SMPL-X joint names in kintree order (0..54). Body (0..21), jaw + eyes
# (22..24), left hand (25..39), right hand (40..54).
SMPLX_JOINT_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "jaw", "left_eye",
    "right_eye",
    "left_index1", "left_index2", "left_index3",
    "left_middle1", "left_middle2", "left_middle3",
    "left_pinky1", "left_pinky2", "left_pinky3",
    "left_ring1", "left_ring2", "left_ring3",
    "left_thumb1", "left_thumb2", "left_thumb3",
    "right_index1", "right_index2", "right_index3",
    "right_middle1", "right_middle2", "right_middle3",
    "right_pinky1", "right_pinky2", "right_pinky3",
    "right_ring1", "right_ring2", "right_ring3",
    "right_thumb1", "right_thumb2", "right_thumb3",
]

# SMPL-X joint name -> Unity HumanBodyBones enum name. Only the bones Unity's Humanoid
# rig understands; unmapped joints (none here) would be skeleton-only. The 15 bones Unity
# *requires* for a valid Humanoid are present (hips, spine, both upper/lower legs + feet,
# both upper/lower arms + hands, head).
HUMAN_BONE_MAP = {
    "pelvis": "Hips",
    "left_hip": "LeftUpperLeg", "right_hip": "RightUpperLeg",
    "left_knee": "LeftLowerLeg", "right_knee": "RightLowerLeg",
    "left_ankle": "LeftFoot", "right_ankle": "RightFoot",
    "left_foot": "LeftToes", "right_foot": "RightToes",
    "spine1": "Spine", "spine2": "Chest", "spine3": "UpperChest",
    "neck": "Neck", "head": "Head",
    "left_collar": "LeftShoulder", "right_collar": "RightShoulder",
    "left_shoulder": "LeftUpperArm", "right_shoulder": "RightUpperArm",
    "left_elbow": "LeftLowerArm", "right_elbow": "RightLowerArm",
    "left_wrist": "LeftHand", "right_wrist": "RightHand",
    "jaw": "Jaw", "left_eye": "LeftEye", "right_eye": "RightEye",
    # Left fingers
    "left_thumb1": "LeftThumbProximal", "left_thumb2": "LeftThumbIntermediate", "left_thumb3": "LeftThumbDistal",
    "left_index1": "LeftIndexProximal", "left_index2": "LeftIndexIntermediate", "left_index3": "LeftIndexDistal",
    "left_middle1": "LeftMiddleProximal", "left_middle2": "LeftMiddleIntermediate", "left_middle3": "LeftMiddleDistal",
    "left_ring1": "LeftRingProximal", "left_ring2": "LeftRingIntermediate", "left_ring3": "LeftRingDistal",
    "left_pinky1": "LeftLittleProximal", "left_pinky2": "LeftLittleIntermediate", "left_pinky3": "LeftLittleDistal",
    # Right fingers
    "right_thumb1": "RightThumbProximal", "right_thumb2": "RightThumbIntermediate", "right_thumb3": "RightThumbDistal",
    "right_index1": "RightIndexProximal", "right_index2": "RightIndexIntermediate", "right_index3": "RightIndexDistal",
    "right_middle1": "RightMiddleProximal", "right_middle2": "RightMiddleIntermediate", "right_middle3": "RightMiddleDistal",
    "right_ring1": "RightRingProximal", "right_ring2": "RightRingIntermediate", "right_ring3": "RightRingDistal",
    "right_pinky1": "RightLittleProximal", "right_pinky2": "RightLittleIntermediate", "right_pinky3": "RightLittleDistal",
}


def swap_lr_bone(name: str) -> str:
    """Swap the Left/Right side of a Unity HumanBodyBones name ('LeftUpperArm' <-> 'RightUpperArm')."""
    if name.startswith("Left"):
        return "Right" + name[len("Left"):]
    if name.startswith("Right"):
        return "Left" + name[len("Right"):]
    return name


def axis_angle_to_matrix(aa: np.ndarray) -> np.ndarray:
    """Rodrigues: axis-angle (3,) -> rotation matrix (3,3)."""
    theta = float(np.linalg.norm(aa))
    if theta < 1e-9:
        return np.eye(3, dtype=np.float64)
    k = aa / theta
    K = np.array([[0.0, -k[2], k[1]],
                  [k[2], 0.0, -k[0]],
                  [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def matrix_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Rotation matrix (3,3) -> quaternion (x, y, z, w). Shepperd's method."""
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return q / np.linalg.norm(q)


def extract_expression_basis(model_dir: Path, gender: str, n_components: int,
                             threshold_m: float, scale: float):
    """Sparse facial expression basis in the scaled proxy frame.

    Returns (vert_indices (M,) int32, offsets (M, n_components, 3) float32, stats dict).

    `threshold_m` selects the vertices worth shipping: a vertex is kept if ANY of the kept
    components displaces it by more than that (metres, in canonical/unscaled units). The
    threshold is applied to the components actually being exported, not all 100 — otherwise
    truncating to 10 components would still drag along vertices only component 87 moves.

    Read straight from the model .npz rather than from the instantiated model: `smplx.create`
    truncates `expr_dirs` to `num_expression_coeffs` (default 10) and drops the expression
    block from `shapedirs` entirely, so asking a default-built model for 20 components would
    silently return 10.
    """
    npz = Path(model_dir) / "smplx" / f"SMPLX_{gender.upper()}.npz"
    if not npz.exists():                       # some layouts omit the nested smplx/ folder
        alt = Path(model_dir) / f"SMPLX_{gender.upper()}.npz"
        if not alt.exists():
            raise FileNotFoundError(f"Cannot find the SMPL-X npz for the expression basis: {npz}")
        npz = alt

    with np.load(str(npz), allow_pickle=True) as d:
        shapedirs = np.asarray(d["shapedirs"], dtype=np.float64)   # (V, 3, 400)

    n_shape = shapedirs.shape[2] - 100
    if n_shape != 300:
        raise ValueError(f"unexpected shapedirs layout {shapedirs.shape}; expected 300 shape + "
                         f"100 expression components")
    if n_components > 100:
        raise ValueError(f"SMPL-X has 100 expression components; {n_components} requested")
    expr_dirs = shapedirs[:, :, 300:300 + n_components]            # (V, 3, N)

    mag = np.linalg.norm(expr_dirs, axis=1)                      # (V, N) metres per unit coeff
    per_vert = mag.max(axis=1)
    keep = np.where(per_vert > threshold_m)[0].astype(np.int32)

    # (M, N, 3), scaled into the proxy frame so the runtime adds it straight to rest verts.
    offsets = (scale * expr_dirs[keep]).transpose(0, 2, 1).astype(np.float32)

    stats = {
        "components": int(n_components),
        "movingVerts": int(len(keep)),
        "totalVerts": int(expr_dirs.shape[0]),
        # Peak displacement for a unit coefficient, in the proxy frame — the number that sets
        # visual expectations. It is millimetres, not centimetres: expression is subtle
        # SHAPING (lips, brows, cheeks). A wide-open mouth comes from the JAW JOINT.
        "maxDisplacementPerUnit": float(scale * per_vert[keep].max()) if len(keep) else 0.0,
        "thresholdMetres": float(threshold_m),
    }
    return keep, offsets, stats


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fit", required=True, type=Path, help="Input .smplxfit.json.")
    p.add_argument("--smplx-model-dir", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path,
                   help="Output path stem; writes <out>.smplxrig.json + <out>.smplxrig.bin.")
    p.add_argument("--max-influences", type=int, default=4,
                   help="Top-N skin weights kept per vertex (Unity runtime caps at 4).")
    p.add_argument("--no-mirror-lr", action="store_true",
                   help="Disable Left/Right Humanoid-bone swapping. SMPL-X is right-handed (anatomical "
                        "left on +X); Unity Humanoid is left-handed (left on -X for a +Z-facing rig). By "
                        "default the L/R bone mapping is swapped so Mecanim retargeting calibrates "
                        "correctly. Pass this only if your scan was authored in a left-handed frame.")
    p.add_argument("--humanoid-jaw", action="store_true",
                   help="Map SMPL-X's jaw joint into the Humanoid bone map. OFF by default, because a "
                        "Humanoid clip that carries no curve for a mapped bone does not leave it alone "
                        "— Mecanim writes the muscle's DEFAULT, which is the middle of its range, not "
                        "the rig's rest pose. No body-motion library here (Mixamo, Rocketbox) animates "
                        "the jaw, so mapping it only bought a constant 10.3 deg of jaw rotation on "
                        "every retargeted figure, which reads as a facial artifact on a captured face. "
                        "The eyes stay mapped: they measure 0.0 deg under the same clips, and mapping "
                        "them keeps Unity's LookAt IK able to drive gaze. SmplxPoseDriver writes jaw "
                        "and eyes directly and never consults the Avatar, so the SMPL-X face path is "
                        "unaffected either way.")
    p.add_argument("--expression-count", type=int, default=10,
                   help="Facial expression components to export (0 disables, writes SXRG v1). "
                        "The first 10 carry 86.5%% of the basis energy, 20 carry 92.6%%.")
    p.add_argument("--expression-threshold-mm", type=float, default=1.0,
                   help="Keep only vertices displaced more than this (mm per unit coefficient) "
                        "by some exported component. 1.0 keeps ~970 of 10475 vertices.")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    mirror_lr = not args.no_mirror_lr

    device = torch.device(args.device)

    with open(args.fit) as f:
        fit = json.load(f)
    betas = np.array(fit["betas"], dtype=np.float32)
    pose = np.array(fit["pose"], dtype=np.float32)
    scale = float(fit["scale"])
    R = np.array(fit["R"], dtype=np.float64).reshape(3, 3)
    t = np.array(fit["t"], dtype=np.float64)
    gender = fit.get("smplx_model", "SMPLX_NEUTRAL").replace("SMPLX_", "").lower()

    print(f"Loading SMPL-X ({gender})...")
    model = build_smplx(args.smplx_model_dir, gender, device)

    betas_t = torch.tensor(betas, device=device, dtype=torch.float32).unsqueeze(0)
    pose_kwargs = unpack_pose(pose, device)
    with torch.no_grad():
        out = model(betas=betas_t, return_verts=True, **pose_kwargs)
        verts_canonical = out.vertices[0].cpu().numpy().astype(np.float64)         # (V, 3)
        joints_canonical = out.joints[0, :N_JOINTS].cpu().numpy().astype(np.float64)  # (55, 3)

        # The same body at ZERO pose, which is SMPL-X's T-pose. Unity reads a skeleton's current
        # pose as the character's T-pose when it builds a Humanoid Avatar, and every retargeted clip
        # is then expressed relative to that reference — so a rig fitted with --fit-pose, whose rest
        # pose is the subject's actual stance, calibrates the avatar against a non-T-pose and every
        # Mixamo clip lands wrong. Measured on a captured figure (an A-pose, arms 42 deg below
        # horizontal): both wrists retargeted onto the WRONG side of the body's midline, i.e. arms
        # folded behind the back, with the avatar still reporting itself valid.
        #
        # Exported alongside the fitted joints, not instead of them: the mesh, the skin weights and
        # the bind poses all have to stay in the fitted pose, because that is the pose the Gaussians
        # were bound to. Only the avatar's reference pose changes.
        joints_tpose_canonical = model(
            betas=betas_t, return_verts=False,
            **unpack_pose(np.zeros_like(pose), device),
        ).joints[0, :N_JOINTS].cpu().numpy().astype(np.float64)

    faces = np.asarray(model.faces, dtype=np.int64)                                # (F, 3)
    lbs = model.lbs_weights.detach().cpu().numpy().astype(np.float64)              # (V, 55)
    parents = model.parents.detach().cpu().numpy().astype(np.int64).copy()        # (55,)
    parents[0] = -1

    V = verts_canonical.shape[0]
    F = faces.shape[0]
    J = N_JOINTS
    assert lbs.shape == (V, J), f"lbs {lbs.shape} != ({V},{J})"

    # ---- Author the proxy mesh + skeleton in SMPL-X's CANONICAL Y-up frame (scan-scaled). ----
    # The scan placement (the fit's rotation R + translation t) is carried SEPARATELY as a rigid
    # proxy->scan transform (scale folded into the mesh). This keeps the skeleton upright and
    # Y-up so Unity builds a well-calibrated Humanoid Avatar — the prerequisite for Mecanim clip
    # retargeting. x_scan = R @ x_proxy + t reproduces the original fit mapping.
    verts_proxy = (scale * verts_canonical).astype(np.float32)        # Y-up, scan-scaled
    joint_pos_proxy = (scale * joints_canonical).astype(np.float32)

    # ---- Per-joint GLOBAL rotation at the fitted ("rest") pose, via forward kinematics, in the
    #      canonical frame (NO R applied — that lives in proxy->scan). SMPL-X rest has identity
    #      local rotations, so a joint's global rotation is the product of local axis-angle
    #      rotations down the kinematic chain. ----
    local_R = [axis_angle_to_matrix(pose[3 * j:3 * j + 3].astype(np.float64)) for j in range(J)]
    global_R = [None] * J
    for j in range(J):
        pj = int(parents[j])
        global_R[j] = local_R[j] if pj < 0 else global_R[pj] @ local_R[j]
    joint_rot_proxy = np.zeros((J, 4), dtype=np.float32)  # (x, y, z, w), canonical frame
    for j in range(J):
        joint_rot_proxy[j] = matrix_to_quat_xyzw(global_R[j]).astype(np.float32)

    # T-pose joint positions for the avatar reference. Rotations are not written: at zero pose every
    # joint's global rotation is the identity by construction, which is the whole point of it.
    joint_pos_tpose = (scale * joints_tpose_canonical).astype(np.float32)
    # Only emitted when the fit actually solved a pose. A figure fitted at zero pose (every LHM and
    # Midjourney figure) already IS its own T-pose, so the section would be a byte-for-byte copy of
    # joint_pos_proxy — and leaving it out keeps those exports identical to the previous version.
    has_tpose = bool(np.abs(pose).max() > 1e-6)

    # ---- Top-N skin weights per vertex, renormalized ----
    n_inf = args.max_influences
    idx4 = np.zeros((V, n_inf), dtype=np.int32)
    w4 = np.zeros((V, n_inf), dtype=np.float32)
    order = np.argsort(-lbs, axis=1)[:, :n_inf]   # descending, top-N
    for v in range(V):
        sel = order[v]
        ws = lbs[v, sel]
        s = ws.sum()
        if s <= 1e-12:
            sel = np.array([0] * n_inf)
            ws = np.zeros(n_inf); ws[0] = 1.0
            s = 1.0
        idx4[v] = sel.astype(np.int32)
        w4[v] = (ws / s).astype(np.float32)

    # ---- Facial expression basis (sparse) ----
    expr_idx, expr_off, expr_stats = (np.zeros(0, np.int32), np.zeros((0, 0, 3), np.float32), None)
    if args.expression_count > 0:
        expr_idx, expr_off, expr_stats = extract_expression_basis(
            args.smplx_model_dir, gender, args.expression_count,
            args.expression_threshold_mm / 1000.0, scale)

    # ---- Write binary blob ----
    # SXRG v2 appends the expression section; v1 is still emitted when there is no basis, so
    # --expression-count 0 reproduces the previous exporter byte for byte. v3 appends the T-pose
    # joint positions, and implies the v2 section (with a zero component count if there is no
    # basis) so the layout stays a straight append.
    out = args.out
    bin_path = out.with_name(out.name + ".smplxrig.bin")
    json_path = out.with_name(out.name + ".smplxrig.json")
    n_expr = int(expr_off.shape[1]) if expr_stats else 0
    sxrg_version = 3 if has_tpose else (2 if n_expr > 0 else 1)
    with open(bin_path, "wb") as fb:
        fb.write(struct.pack("<4sIiii", b"SXRG", sxrg_version, V, F, J))
        fb.write(verts_proxy.tobytes())                       # float32[V*3]  (Y-up proxy frame)
        fb.write(faces.astype(np.int32).tobytes())            # int32[F*3]
        fb.write(idx4.tobytes())                              # int32[V*n_inf]
        fb.write(w4.tobytes())                                # float32[V*n_inf]
        fb.write(joint_pos_proxy.tobytes())                   # float32[J*3]
        fb.write(joint_rot_proxy.tobytes())                   # float32[J*4] (xyzw, canonical)
        if sxrg_version >= 2:
            # int32 componentCount | int32 movingVertCount
            # int32 vertIndex[M] | float32 offsets[M * N * 3]   (offset layout: [vert][comp][xyz])
            fb.write(struct.pack("<ii", n_expr, int(expr_idx.shape[0])))
            fb.write(expr_idx.astype(np.int32).tobytes())
            fb.write(expr_off.astype(np.float32).tobytes())
        if sxrg_version >= 3:
            fb.write(joint_pos_tpose.tobytes())                # float32[J*3], rotations all identity

    meta = {
        "format": "smplxrig",
        "version": sxrg_version,
        "binFile": bin_path.name,
        # Facial expression basis. expressionCount == 0 means the blob carries no expression
        # section (SXRG v1) and the runtime keeps the body-only path.
        "expressionCount": n_expr,
        "expressionVertCount": int(expr_idx.shape[0]),
        "expressionMaxDisplacement": (expr_stats or {}).get("maxDisplacementPerUnit", 0.0),
        # True when the blob carries T-pose joint positions (SXRG v3) for the Humanoid Avatar's
        # reference pose. False means the fitted rest pose already is the T-pose.
        "hasTposeJoints": has_tpose,
        "vertexCount": int(V),
        "triangleCount": int(F),
        "jointCount": int(J),
        "maxInfluences": int(n_inf),
        "jointNames": SMPLX_JOINT_NAMES,
        "jointParents": parents.tolist(),
        # Rigid proxy->scan transform (scale already folded into the proxy mesh):
        #   x_scan = R @ x_proxy + t.  R is row-major 3x3 (the fit's rotation), t is 3.
        "proxyToScanR": R.reshape(-1).tolist(),
        "proxyToScanT": t.tolist(),
        # List-of-pairs (not a dict) so Unity's JsonUtility can parse it. `bone` is a
        # HumanBodyBones enum-member name; the importer resolves it to the exact
        # HumanTrait.BoneName string (which inserts spaces for finger bones).
        # L/R swapped by default to convert SMPL-X right-handed -> Unity left-handed (see --no-mirror-lr).
        "mirrorLR": bool(mirror_lr),
        "humanBones": [{"joint": j, "bone": (swap_lr_bone(b) if mirror_lr else b)}
                       for j, b in HUMAN_BONE_MAP.items()
                       if j != "jaw" or args.humanoid_jaw],
        "sourceFit": str(args.fit.name),
    }
    with open(json_path, "w") as fj:
        json.dump(meta, fj, indent=2)

    print(f"Wrote {json_path}")
    print(f"Wrote {bin_path}")
    print(f"  {V} verts, {F} tris, {J} joints, top-{n_inf} weights.")
    print(f"  proxy mesh bbox (Y-up): min={verts_proxy.min(0)} max={verts_proxy.max(0)}")
    print(f"  proxy->scan |t|={np.linalg.norm(t):.3f}  (rotation carried in proxyToScanR)")
    if has_tpose:
        # How far this subject's fitted rest pose is from a T-pose, i.e. how badly the avatar would
        # have been calibrated without the v3 section.
        def arm_drop(j):
            arm = j[SMPLX_JOINT_NAMES.index("left_wrist")] - j[SMPLX_JOINT_NAMES.index("left_shoulder")]
            flat = np.array([arm[0], 0.0, arm[2]])
            n = np.linalg.norm(arm) * np.linalg.norm(flat)
            return 0.0 if n < 1e-9 else np.degrees(np.arccos(np.clip(arm @ flat / n, -1, 1)))
        print(f"  T-pose reference exported (SXRG v3): the fitted rest pose hangs its arms "
              f"{arm_drop(joints_canonical):.1f} deg below horizontal, the T-pose "
              f"{arm_drop(joints_tpose_canonical):.1f} deg. Unity calibrates the Humanoid Avatar "
              f"from the latter; the mesh and bind poses stay in the fitted pose.")
    else:
        print("  no T-pose section (SXRG v1/v2): the fit's rest pose is already the T-pose.")
    print("  jaw " + ("MAPPED into the Humanoid rig (--humanoid-jaw): expect Mecanim to hold it at its "
                      "muscle default on any clip without a jaw curve."
                      if args.humanoid_jaw else
                      "left out of the Humanoid rig, so Mecanim cannot move it; SmplxPoseDriver still "
                      "drives it for the SMPL-X face path."))
    if expr_stats:
        kb = expr_off.nbytes / 1024.0
        print(f"  expression: {n_expr} components over {expr_stats['movingVerts']} of "
              f"{expr_stats['totalVerts']} verts ({kb:.0f} KB), peak "
              f"{expr_stats['maxDisplacementPerUnit']*1000:.1f} mm per unit coefficient.")
        print(f"    Expression is subtle SHAPING (lips, brows, cheeks) — a wide-open mouth")
        print(f"    comes from the JAW JOINT, not from these.")
    else:
        print("  expression: none (SXRG v1).")


if __name__ == "__main__":
    main()
