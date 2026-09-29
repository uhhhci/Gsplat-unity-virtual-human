# Rocketbox animation clips

MIT-licensed motion for the crowd scenes — see
[LICENSE-Microsoft-Rocketbox.md](LICENSE-Microsoft-Rocketbox.md) for the licence and the citation
the authors ask for. These files exist so that a sample scene can be **given away**: the Mixamo
clips the original night-street scene runs on may be used but not redistributed.

They live under `Assets/GsplatRig/` rather than in a package so that exporting that one folder as a
`.unitypackage` carries the animations along with the scenes that reference them.

## Adding a clip

1. Add `(folder, name)` to `CLIPS` in
   [`PythonTools/rocketbox_fetch/fetch_rocketbox_animations.py`](../PythonTools/rocketbox_fetch/fetch_rocketbox_animations.py)
   and run it. `folder` is `static` for anything a standing figure does and `xy` for locomotion;
   `xyz` clips also move vertically and cannot be looped on the spot, so they are not used here.
   The full upstream index is at
   <https://github.com/microsoft/Microsoft-Rocketbox/tree/master/Assets/Animations>.
2. In Unity: **GsplatRig → Rocketbox → Verify Animation Library**. That configures the importer
   (Humanoid, loopTime, loopPose) and prints one line per clip. A clip reported `human=False`
   cannot drive an SMPL-X rig and must not be used — the failure is silent at run time, so the
   figure would simply stand in its rest pose among figures that move.
3. Reference it from your scene. The sample scene takes its clip sequence from
   `GsplatRigSampleScene.cs`.

## Why the importer settings are what they are

- **Humanoid, avatar from this model.** Every Rocketbox animation FBX carries the same 3ds Max
  biped skeleton (`Bip01 …`), which Unity's humanoid auto-mapper handles, so each file yields its
  own Avatar and a muscle-space clip that retargets onto the SMPL-X rigs. Verified: 29/29 import as
  Humanoid.
- **loopTime *and* loopPose.** These are motion-capture takes, not authored cycles: a Rocketbox
  "listen" clip is ten seconds of somebody listening and its two ends do not match, where a Mixamo
  idle ends where it began. loopPose is the setting whose job is to close a loop whose pose does not
  already close. It reduces the seam, it does not guarantee one is gone — the crowd builder measures
  the residual per figure and prints it.
- **No copy-out step.** `MixamoVsAmassAnimation.ImportMixamoClip` has to copy each clip into a
  standalone `.anim` because PackageCache is immutable and `SaveAndReimport` there does not persist.
  These are ordinary project assets, so the FBX sub-asset is used directly: one asset, one GUID,
  nothing to go stale.
- **The `.max` infix is dropped.** Upstream files are `<name>.max.fbx`; Unity uses the file stem as
  the asset name, and `m_walk_neutral.max` is not a name worth typing into a scene definition.

## Locomotion is in-place, and not because the clips are

An `_xy` walk travels. It reads as in-place here because its travel lives in the **root motion**
channel and every builder in this project runs with `applyRootMotion = false` — which is a
requirement, not a preference: `GsplatSkinningBinding` builds bone matrices as
`SkeletonRoot.worldToLocal * bone.localToWorld * bindPose` and the `Animator` sits *on* that
`SkeletonRoot`, so root motion is divided straight back out and the splats would never move however
convincingly the skeleton walked. `StreetWalker` moves the figure's root instead.

`EnvironmentCrowdBuilder.MeasureWalk` checks this rather than assuming it, per figure: stance-foot
speed, pelvis drift (is it really in place?), heading wander, loop seam, and how far the clip's
lowest foot sits from where the rest pose puts it (the figure floats or sinks by that much, because
the ground offset is measured off the rest pose).
