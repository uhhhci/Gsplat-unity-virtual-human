"""
Convert a SMPL-X / AMASS pose sequence into a Unity-playable clip for the GsplatRig SMPL-X
skeleton, OR synthesize a simple demo motion (no download needed).

Output (next to your other Fits files):
  <out>.smplxanim.json   — metadata: fps, frame/joint counts, joint names
  <out>.smplxanim.bytes  — binary: per-frame per-joint LOCAL rotations (xyzw) [+ root translation]
                            [+ per-frame expression coefficients, SXAN v2 only]

Played by Assets/GsplatRig/Runtime/SmplxPoseDriver.cs, which sets bone local rotations directly
(SMPL-X axis-angle -> the same quaternion convention the skeleton was built with). This bypasses
Mecanim/Humanoid retargeting entirely, so it is correct by construction for this rig.

Usage (synthetic demo — start here to validate):
    python export_anim.py --demo armswing --out Fits/demo_armswing
Usage (face demo — jaw + gaze, no new runtime code needed):
    python export_anim.py --demo jaw_open --out ../../Assets/GsplatRig/Fits/face_jaw_open
Usage (AMASS SMPL-X motion):
    python export_anim.py --npz path/to/motion.npz --out Fits/walk


FACE ANIMATION — WHAT LIVES WHERE
---------------------------------
SMPL-X splits the face across two completely different mechanisms, and the split decides
which demos need runtime support:

  jaw, gaze   ARE JOINTS (indices 22, 23, 24) and are already carried by every .smplxanim
              clip and already applied by SmplxPoseDriver. They are zero today only because
              AMASS has no face channel. Demos that drive them need NO new runtime code.

  expression  IS NOT A JOINT. It is a per-vertex blendshape applied BEFORE skinning
              (v_shaped = v_rest + sum_k psi_k * E_k). SMPL-X's shapedirs are (10475, 3, 400)
              = 300 shape + 100 expression components — SMPL-X already contains FLAME's
              expression space, so no separate FLAME model is needed. Clips carrying
              expression are written as SXAN **v2**; v1 (no expression) is still emitted
              whenever the motion has none, so existing clips and readers are untouched.

  eyelids     ARE NEITHER. SMPL-X has no eyelid joint, and the expression basis cannot close
              the lids: the best eyelid component displaces 1.62 mm per unit coefficient
              against a 6.5 mm rest gap, and it moves the lips just as much, so it is a whole-
              face expression rather than a blink. `--demo blink` is therefore a *partial*
              lid narrowing, not a closed eye. Do not expect a real blink from this model.
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np

from export_rig import axis_angle_to_matrix, matrix_to_quat_xyzw, SMPLX_JOINT_NAMES

N_JOINTS = 55

# Joint indices (SMPL-X kintree order).
PELVIS, L_HIP, R_HIP, L_KNEE, R_KNEE = 0, 1, 2, 4, 5
NECK, HEAD = 12, 15
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW = 16, 17, 18, 19
JAW, L_EYE, R_EYE = 22, 23, 24

# Number of expression coefficients a face demo writes. The first 10 components carry 86.5%
# of the basis energy (measured on SMPLX_NEUTRAL), and the exporter's default matches.
N_EXPR_DEMO = 10


def poses_to_quats(poses: np.ndarray) -> np.ndarray:
    """(F, 165) axis-angle -> (F, 55, 4) local quaternions (xyzw), same convention as export_rig."""
    F = poses.shape[0]
    quats = np.zeros((F, N_JOINTS, 4), dtype=np.float32)
    for f in range(F):
        for j in range(N_JOINTS):
            aa = poses[f, 3 * j:3 * j + 3].astype(np.float64)
            quats[f, j] = matrix_to_quat_xyzw(axis_angle_to_matrix(aa)).astype(np.float32)
    return quats


def load_amass(npz_path: Path, n_expr: int = N_EXPR_DEMO):
    """Return (poses (F,165), trans (F,3), fps, expr (F,n_expr) or None).

    Handles 'poses' or split part keys. AMASS itself carries no face channel, but SMPL-X
    npz files from face-bearing datasets (BEAT2, TalkSHOW/SHOW, GRAB) do — they store it
    under 'expression' or 'expressions', so read it when present rather than assuming zero.
    """
    d = np.load(str(npz_path), allow_pickle=True)
    keys = set(d.files)
    if "poses" in keys:
        poses = np.asarray(d["poses"], dtype=np.float32)
        if poses.shape[1] >= 165:
            poses = poses[:, :165]
        else:  # SMPL-H (156) or SMPL (72) — keep what we have, zero-fill the rest
            p = np.zeros((poses.shape[0], 165), dtype=np.float32)
            p[:, :poses.shape[1]] = poses
            poses = p
    else:
        F = (d["pose_body"] if "pose_body" in keys else d["root_orient"]).shape[0]
        poses = np.zeros((F, 165), dtype=np.float32)
        if "root_orient" in keys: poses[:, 0:3] = d["root_orient"]
        if "pose_body" in keys:   poses[:, 3:66] = np.asarray(d["pose_body"])[:, :63]
        if "pose_jaw" in keys:    poses[:, 66:69] = d["pose_jaw"]
        if "pose_eye" in keys:    poses[:, 69:75] = np.asarray(d["pose_eye"])[:, :6]
        if "pose_hand" in keys:   poses[:, 75:165] = np.asarray(d["pose_hand"])[:, :90]
    trans = np.asarray(d["trans"], dtype=np.float32) if "trans" in keys \
        else np.zeros((poses.shape[0], 3), dtype=np.float32)
    fps = 30.0
    for k in ("mocap_frame_rate", "mocap_framerate", "frame_rate", "fps"):
        if k in keys:
            fps = float(np.asarray(d[k]).reshape(-1)[0]); break

    expr = None
    for k in ("expression", "expressions", "exp", "expr"):
        if k in keys:
            e = np.asarray(d[k], dtype=np.float32)
            if e.ndim == 2 and e.shape[0] == poses.shape[0]:
                # Pad or truncate to the requested component count. Truncating is safe —
                # the components are ordered by decreasing energy.
                expr = np.zeros((poses.shape[0], n_expr), dtype=np.float32)
                n = min(n_expr, e.shape[1])
                expr[:, :n] = e[:, :n]
            break
    return poses, trans, fps, expr


BODY_DEMOS = ("armswing", "wave", "squat")
FACE_DEMOS = ("jaw_open", "look_around", "blink", "expression", "face_idle")
DEMO_KINDS = BODY_DEMOS + FACE_DEMOS


def _saccade(t01: np.ndarray, targets, hold: float = 0.22):
    """Piecewise-constant gaze targets with a fast (~80 ms) transition — eyes do not pan
    smoothly, they jump. A sine gaze reads as a doll's eyes rolling, which is exactly the
    artifact we would then mistake for a rigging bug."""
    n = len(targets)
    out = np.zeros((len(t01), len(targets[0])), dtype=np.float64)
    for i, u in enumerate(t01):
        s = u * n
        k = int(s) % n
        frac = s - int(s)
        nxt = targets[(k + 1) % n]
        cur = targets[k]
        # hold the target, then blend over the last (1-hold) of the slot
        a = 0.0 if frac < hold else min(1.0, (frac - hold) / max(1e-6, (1.0 - hold)) * 3.0)
        out[i] = (1.0 - a) * np.asarray(cur) + a * np.asarray(nxt)
    return out


def make_demo(kind: str, frames: int = 120, fps: float = 30.0):
    """Synthesize a simple, clearly-visible motion to validate the driver without AMASS.

    Returns (poses (F,165), trans (F,3), fps, expr (F,N_EXPR_DEMO) or None).

    The face kinds exist to prove the face path end to end without a mocap source:
      jaw_open     jaw joint only, chattering open/closed. Needs NO runtime change — the jaw
                   is joint 22 and SmplxPoseDriver already drives it.
      look_around  eye joints only (23, 24), saccading between gaze targets. Also needs no
                   runtime change.
      blink        expression-only, best-effort lid narrowing. Cannot actually close the eye
                   (see the module docstring); included so the artifact is visible and
                   measurable rather than assumed.
      expression   sweeps the first few expression components one at a time — the calibration
                   clip for "is the blendshape path wired up and at what amplitude".
      face_idle    the showcase clip: speech-like jaw, saccading gaze, a live expression, and
                   a small head turn so the face is seen from more than one angle.
    """
    poses = np.zeros((frames, 165), dtype=np.float32)
    expr = None
    t = np.linspace(0.0, 2.0 * np.pi, frames, endpoint=False)
    u = np.linspace(0.0, 1.0, frames, endpoint=False)      # normalised time, for the face kinds

    if kind == "jaw_open":
        # Jaw opening is rotation about +X. 0.45 rad (~26 deg) separates the lips by ~3.1 cm
        # on a fitted figure — a wide "aah", deliberately past conversational range so the
        # mouth-interior gap is unmissable.
        for f in range(frames):
            a = 0.225 * (1.0 - np.cos(3.0 * t[f]))          # 0 .. 0.45 rad, three cycles
            poses[f, 3 * JAW:3 * JAW + 3] = [a, 0, 0]

    elif kind == "look_around":
        # Gaze: yaw about Y, pitch about X, both eyes together (no vergence — the figures are
        # never looked at from close enough for it to matter).
        targets = [(0.0, 0.0), (0.0, 0.45), (0.0, -0.45), (-0.30, 0.0), (0.25, 0.0), (0.0, 0.0)]
        g = _saccade(u, targets)
        for f in range(frames):
            aa = [g[f, 0], g[f, 1], 0.0]
            poses[f, 3 * L_EYE:3 * L_EYE + 3] = aa
            poses[f, 3 * R_EYE:3 * R_EYE + 3] = aa

    elif kind == "blink":
        # Component 2 is the strongest eyelid component in SMPLX_NEUTRAL (1.62 mm/unit on the
        # lids). Driven hard and briefly, in a blink-shaped pulse. It also moves the lips by a
        # similar amount, which is the honest limitation, not a bug.
        expr = np.zeros((frames, N_EXPR_DEMO), dtype=np.float32)
        for f in range(frames):
            phase = (u[f] * 3.0) % 1.0                        # three blinks over the clip
            pulse = np.exp(-((phase - 0.12) / 0.05) ** 2)     # ~100 ms spike
            expr[f, 2] = 3.0 * pulse

    elif kind == "expression":
        # One component at a time, ramped +/- so the direction of each is legible. This is the
        # clip to scrub when calibrating amplitude.
        expr = np.zeros((frames, N_EXPR_DEMO), dtype=np.float32)
        n_show = min(5, N_EXPR_DEMO)
        for f in range(frames):
            s = u[f] * n_show
            k = min(n_show - 1, int(s))
            expr[f, k] = 3.0 * np.sin(2.0 * np.pi * (s - int(s)))

    elif kind == "face_idle":
        # Everything at once, at conversational amplitude: this is the deliverable's clip.
        targets = [(0.0, 0.0), (0.0, 0.30), (-0.15, -0.25), (0.0, 0.0), (0.12, 0.35), (0.0, -0.15)]
        g = _saccade(u, targets)
        expr = np.zeros((frames, N_EXPR_DEMO), dtype=np.float32)
        for f in range(frames):
            # Speech-like jaw: two beating sinusoids so it does not read as a metronome.
            a = 0.11 * (1.0 - np.cos(5.0 * t[f])) + 0.05 * (1.0 - np.cos(11.0 * t[f]))
            poses[f, 3 * JAW:3 * JAW + 3] = [max(0.0, a), 0, 0]

            aa = [g[f, 0], g[f, 1], 0.0]
            poses[f, 3 * L_EYE:3 * L_EYE + 3] = aa
            poses[f, 3 * R_EYE:3 * R_EYE + 3] = aa

            # A slow head turn, so the face is not only ever seen dead-on. Split between neck
            # and head so neither joint hits an implausible angle.
            yaw = 0.22 * np.sin(t[f])
            poses[f, 3 * NECK:3 * NECK + 3] = [0, 0.4 * yaw, 0]
            poses[f, 3 * HEAD:3 * HEAD + 3] = [0.05 * np.sin(2 * t[f]), 0.6 * yaw, 0]

            expr[f, 0] = 1.6 * np.sin(1.5 * t[f])
            expr[f, 1] = 1.2 * np.sin(2.3 * t[f] + 1.0)
            expr[f, 2] = 1.0 * np.sin(0.7 * t[f] + 2.0)

    elif kind == "armswing":
        for f in range(frames):
            s = 0.9 * np.sin(t[f])
            poses[f, 3 * L_SHOULDER:3 * L_SHOULDER + 3] = [0, 0, s]      # raise/lower both arms
            poses[f, 3 * R_SHOULDER:3 * R_SHOULDER + 3] = [0, 0, -s]
            poses[f, 3 * L_ELBOW:3 * L_ELBOW + 3] = [0, 0.4 * (1 - np.cos(t[f])), 0]
            poses[f, 3 * R_ELBOW:3 * R_ELBOW + 3] = [0, -0.4 * (1 - np.cos(t[f])), 0]
    elif kind == "wave":
        for f in range(frames):
            poses[f, 3 * R_SHOULDER:3 * R_SHOULDER + 3] = [0, 0, -1.3]   # right arm up
            poses[f, 3 * R_ELBOW:3 * R_ELBOW + 3] = [0, 0.7 * np.sin(3 * t[f]) - 0.7, 0]  # wave
    elif kind == "squat":
        for f in range(frames):
            s = 0.6 * (1.0 - np.cos(t[f]))   # 0..1.2
            for hip in (L_HIP, R_HIP):
                poses[f, 3 * hip:3 * hip + 3] = [-s, 0, 0]
            for knee in (L_KNEE, R_KNEE):
                poses[f, 3 * knee:3 * knee + 3] = [2.0 * s, 0, 0]
    else:
        raise ValueError(f"unknown demo '{kind}' (choose: {', '.join(DEMO_KINDS)})")
    trans = np.zeros((frames, 3), dtype=np.float32)
    return poses, trans, fps, expr


def write(out: Path, quats: np.ndarray, trans: np.ndarray, fps: float, has_trans: bool,
          expr: np.ndarray = None):
    """Write the .smplxanim pair.

    Emits **SXAN v1** when there is no expression track and **v2** when there is, so every
    existing clip and every existing reader keeps working byte-for-byte. The only difference
    in v2 is one extra int32 (`exprCount`) in the header and an expression section at the end;
    a v2 reader can therefore parse both by branching on the version field alone.

      v1:  '4s' magic | u32 version=1 | i32 F | i32 J | f32 fps | i32 hasTrans
           f32 quats[F*J*4] (xyzw) | f32 trans[F*3] if hasTrans
      v2:  '4s' magic | u32 version=2 | i32 F | i32 J | f32 fps | i32 hasTrans | i32 exprCount
           f32 quats[F*J*4] (xyzw) | f32 trans[F*3] if hasTrans | f32 expr[F*exprCount]
    """
    F, J = quats.shape[0], quats.shape[1]
    n_expr = 0 if expr is None else int(expr.shape[1])
    version = 2 if n_expr > 0 else 1

    jpath = out.with_name(out.name + ".smplxanim.json")
    bpath = out.with_name(out.name + ".smplxanim.bytes")
    with open(bpath, "wb") as fb:
        if version == 1:
            fb.write(struct.pack("<4sIiifi", b"SXAN", 1, F, J, float(fps), 1 if has_trans else 0))
        else:
            fb.write(struct.pack("<4sIiifii", b"SXAN", 2, F, J, float(fps),
                                 1 if has_trans else 0, n_expr))
        fb.write(quats.astype(np.float32).tobytes())               # [F*J*4] xyzw
        if has_trans:
            fb.write(trans.astype(np.float32).tobytes())           # [F*3]
        if n_expr > 0:
            fb.write(expr.astype(np.float32).tobytes())            # [F*n_expr]

    meta = {
        "format": "smplxanim", "version": version, "binFile": bpath.name,
        "fps": float(fps), "frameCount": int(F), "jointCount": int(J),
        "hasTranslation": bool(has_trans), "expressionCount": n_expr,
        "jointNames": SMPLX_JOINT_NAMES,
    }
    with open(jpath, "w") as fj:
        json.dump(meta, fj, indent=2)
    print(f"Wrote {jpath}")
    print(f"Wrote {bpath}")
    print(f"  SXAN v{version}: {F} frames @ {fps:g} fps, {J} joints, "
          f"translation={'yes' if has_trans else 'no'}, expression={n_expr or 'none'}.")

    # Face channels are silently zero in every AMASS clip, so say out loud whether this one
    # actually carries any — a clip that looks fine but animates nothing is the failure mode.
    jaw = np.abs(quats[:, JAW] - np.array([0, 0, 0, 1], dtype=np.float32)).max()
    eye = np.abs(quats[:, [L_EYE, R_EYE]] - np.array([0, 0, 0, 1], dtype=np.float32)).max()
    e_max = 0.0 if expr is None else float(np.abs(expr).max())
    print(f"  face channels: jaw {'ACTIVE' if jaw > 1e-4 else 'zero'}, "
          f"gaze {'ACTIVE' if eye > 1e-4 else 'zero'}, "
          f"expression {'ACTIVE (max |psi| = %.2f)' % e_max if e_max > 1e-4 else 'zero'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--npz", type=Path, help="AMASS/SMPL-X motion .npz.")
    src.add_argument("--demo", choices=list(DEMO_KINDS),
                     help=f"Synthesize a demo motion. Body: {', '.join(BODY_DEMOS)}. "
                          f"Face: {', '.join(FACE_DEMOS)}.")
    p.add_argument("--out", required=True, type=Path, help="Output path stem.")
    p.add_argument("--frames", type=int, default=120, help="Frame count for --demo.")
    p.add_argument("--fps", type=float, default=30.0, help="FPS for --demo.")
    p.add_argument("--no-translation", action="store_true", help="Drop root translation (in-place).")
    p.add_argument("--max-frames", type=int, default=0, help="Truncate AMASS to N frames (0 = all).")
    p.add_argument("--expression-count", type=int, default=N_EXPR_DEMO,
                   help="Expression components to carry. Must be <= the count baked into the "
                        "RigProxyAsset by export_rig.py --expression-count, or the extra "
                        "coefficients have no basis to multiply and are ignored at runtime.")
    p.add_argument("--no-expression", action="store_true",
                   help="Drop the expression track, forcing an SXAN v1 clip.")
    args = p.parse_args()

    if args.demo:
        poses, trans, fps, expr = make_demo(args.demo, frames=args.frames, fps=args.fps)
    else:
        poses, trans, fps, expr = load_amass(args.npz, n_expr=args.expression_count)
        if args.max_frames > 0:
            poses, trans = poses[:args.max_frames], trans[:args.max_frames]
            if expr is not None:
                expr = expr[:args.max_frames]

    if args.no_expression or (expr is not None and not np.any(np.abs(expr) > 1e-6)):
        expr = None                       # an all-zero track buys nothing but a v2 header
    if expr is not None and expr.shape[1] != args.expression_count:
        e = np.zeros((expr.shape[0], args.expression_count), dtype=np.float32)
        n = min(args.expression_count, expr.shape[1])
        e[:, :n] = expr[:, :n]
        expr = e

    has_trans = (not args.no_translation) and bool(np.abs(trans).max() > 1e-6)
    quats = poses_to_quats(poses)
    write(args.out, quats, trans, fps, has_trans, expr)


if __name__ == "__main__":
    main()
