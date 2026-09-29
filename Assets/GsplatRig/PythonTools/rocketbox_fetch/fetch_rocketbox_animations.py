#!/usr/bin/env python3
"""Fetch the Microsoft Rocketbox animation clips this project's sample scenes use.

Microsoft Rocketbox (https://github.com/microsoft/Microsoft-Rocketbox) is MIT licensed,
which is why it is here at all: the Mixamo clips the earlier night-street scene uses are
NOT redistributable, so nothing built on them can ship in an open-access sample package.

The whole library is 471 FBXs / ~1.5 GB, so this pulls only the clips the scenes name.
The files land in Assets/GsplatRig/RocketboxAnimations/, which is inside the GsplatRig
folder on purpose: exporting that folder as a .unitypackage then carries the animations
with the scenes.

    python Tools/rocketbox_fetch/fetch_rocketbox_animations.py            # fetch missing
    python Tools/rocketbox_fetch/fetch_rocketbox_animations.py --force    # re-fetch all
    python Tools/rocketbox_fetch/fetch_rocketbox_animations.py --list     # print the set

Naming: upstream files are '<name>.max.fbx' and live in one of three folders that differ
by how much of the root motion was extracted out of the body:

    all_animations_max_motextr_static   in place, nothing extracted   -> idles, gestures
    all_animations_max_motextr_xy       horizontal travel extracted   -> walks, runs
    all_animations_max_motextr_xyz      all three axes extracted      -> turns, sitting down

We take '_static' for anything a standing figure does and '_xy' for locomotion. The '_xy'
walks still read as in-place under Mecanim because their travel lives in the root motion
channel, and every builder here runs with applyRootMotion = false (see
EnvironmentCrowdBuilder: the Animator sits on the skinning binding's SkeletonRoot, so root
motion is divided straight back out anyway). '_xyz' is deliberately unused — those clips
move vertically as well, so they cannot be looped on the spot.

The '.max' infix is dropped locally: Unity uses the file stem as the asset name, and
'm_walk_neutral.max' is not a name anybody wants to type into a scene definition.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

RAW = ("https://raw.githubusercontent.com/microsoft/Microsoft-Rocketbox/master/"
       "Assets/Animations/all_animations_max_motextr_{folder}/{name}.max.fbx")

DEST = Path(__file__).resolve().parents[2] / "Assets" / "GsplatRig" / "RocketboxAnimations"

# (folder, name). Grouped by what the night-street scene uses them for; the comments are
# the reason a particular one was picked, since most of these have a dozen near-synonyms
# upstream and the choice is otherwise arbitrary.
CLIPS: list[tuple[str, str]] = [
    # -- locomotion ------------------------------------------------------------------
    # Ten gaits rather than one shared walk, which is most of what the library buys.
    # Only some can share a lane: StreetWalker takes each figure's speed from its own
    # clip's stance foot, so two figures on one loop at different speeds close on each
    # other and eventually walk through one another. The speeds are NOT guessable from
    # the names — 'm_walk_neutral' and 'f_walk_neutral_01' measure 1.51 and 1.15 m/s —
    # so run GsplatRig -> Rocketbox -> Measure Walk Clips before casting a lane.
    # Measured on MJ_overalls-boy, m/s: m_stroll 0.75, m_slow 0.78, f_stroll 0.80,
    # f_cool 0.88, f_self-assured 1.02, m_cool 1.06, f_neutral_01 1.15,
    # m_neutral_02 1.44, m_neutral 1.51, f_fast_02 1.84.
    ("xy", "f_walk_neutral_01"),
    ("xy", "m_walk_neutral"),
    ("xy", "m_walk_cool_01"),
    ("xy", "f_walk_stroll_01"),
    ("xy", "m_walk_slow_01"),
    ("xy", "f_walk_fast_02"),
    ("xy", "m_walk_neutral_02"),
    ("xy", "f_walk_self-assured"),
    ("xy", "m_walk_stroll_01"),
    ("xy", "f_walk_cool_01"),

    # -- idles: what a figure does when it is not its turn ---------------------------
    ("static", "m_idle_neutral_01"),        # library fallback, and the build-time pose
    ("static", "f_idle_neutral_02"),
    ("static", "m_idle_look_around_02"),
    ("static", "f_idle_look_around_01"),

    # -- listening: the base clip of everybody in a conversation ---------------------
    ("static", "m_gestic_listen_accept_02"),
    ("static", "f_gestic_listen_accept_03"),
    ("static", "m_gestic_listen_neutral_02"),
    ("static", "m_gestic_listen_deny_04"),
    ("static", "f_gestic_listen_deny_02"),

    # -- holding the floor: the gesture a scheduler hands one member at a time -------
    ("static", "m_gestic_talk_relaxed_02"),
    ("static", "f_gestic_talk_angry_01"),
    ("static", "f_gestic_laugh_loud"),
    ("static", "m_gestic_shrug_02"),

    # -- props and one-off behaviours: the point of the Rocketbox library ------------
    ("static", "m_wave_01"),                # the scheduled greeting
    ("static", "f_dancing_cool"),           # the busker
    ("static", "m_claphands_01"),           # its audience
    ("static", "f_cheer_03"),
    ("static", "f_take_picture"),           # the tourist at the far end
    ("static", "m_cell_phone_talk_01"),     # somebody on the phone in a doorway
]


def fetch(force: bool = False) -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    failed = 0
    for folder, name in CLIPS:
        out = DEST / f"{name}.fbx"
        if out.exists() and not force:
            print(f"  have {out.name}")
            continue
        url = RAW.format(folder=folder, name=name)
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
        except Exception as e:                                    # noqa: BLE001
            print(f"  FAIL {name}: {e}", file=sys.stderr)
            failed += 1
            continue
        # A 404 comes back as an HTML page, not an exception, on some proxies.
        if not data.startswith(b"Kaydara FBX Binary"):
            print(f"  FAIL {name}: not an FBX ({len(data)} bytes)", file=sys.stderr)
            failed += 1
            continue
        out.write_bytes(data)
        print(f"  got  {out.name}  ({len(data) / 1e6:.1f} MB)")
    return failed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="re-download files that exist")
    ap.add_argument("--list", action="store_true", help="print the clip set and exit")
    args = ap.parse_args()

    if args.list:
        for folder, name in CLIPS:
            print(f"{folder:7} {name}")
        return 0

    print(f"Fetching {len(CLIPS)} Rocketbox clips into {DEST}")
    failed = fetch(args.force)
    if failed:
        print(f"{failed} clip(s) failed.", file=sys.stderr)
        return 1
    print("Done. In Unity: GsplatRig -> Rocketbox -> Verify Animation Library.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
