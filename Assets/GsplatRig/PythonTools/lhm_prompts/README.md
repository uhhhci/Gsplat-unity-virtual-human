# LHM Input Image — Prompting Guide

Prompts for generating **input images for [LHM](https://github.com/aigc3d/LHM)** (single image →
animatable 3DGS human) in Midjourney, Flux/SDXL, or DALL·E, tuned to what LHM's preprocessing
actually requires.

LHM runs outside Unity (see its repository for setup); this folder is documentation only, nothing
here is executed. Drop the output PLY anywhere under `Assets/` and Unity imports it as a `GsplatAsset`.

---

## 1. Why the prompt has to be constrained

Four hard constraints from LHM's preprocessing. Each one silently degrades or kills a run rather than
raising an error, so it is much cheaper to satisfy them in the prompt than to debug them afterwards.

| Constraint | Where it comes from | Failure mode if violated |
|---|---|---|
| Head-to-toe visible in frame (`visible_ratio > 0.4`) | `infer()` asserts on it inside a bare `except: continue` | **Image silently dropped** — no output, no error. Reads exactly like a crash |
| Detectable frontal face | `crop_face_image` is try/except-wrapped | Prints `w/o head input!` and feeds a black 112×112 patch → mushy, low-detail head |
| `aspect_standard = 5/3`, `max_tgt_size = 896` | preprocessing resize/crop | Wrong aspect ratio wastes pixels to crop; resolution beyond ~900 px on the long side buys nothing |
| Clean subject/background separation | SAM2 / rembg matting | Background fragments get baked in as Gaussians |
| **3-channel RGB, not RGBA** | `crop_face_image` passes the raw array to a 3-channel detector | Raises "expected 3 channels, got 4", caught by a bare `except` → black face patch. Patched locally, but flatten anyway |

`visible_ratio` is the fraction of the person's predicted head-to-toe span that is actually inside the
frame — **vertical crop only**, horizontal does not count. Full body = 1.0, waist-up ≈ 0.55, head crop
= rejected.

Two further constraints come from downstream, i.e. from rigging the result rather than from LHM:

- **Fitted clothing only.** Loose coats, skirts, and flowing fabric produce Gaussians with no stable
  SMPL-X binding; they smear as soon as the rig drives them.
- **Nothing held or trailing.** Capes, weapons, bags, props become body Gaussians and will swing
  rigidly with the nearest bone.

---

## 2. The reusable framing block (Midjourney)

Every prompt below is *subject clause* + this block. Only the subject clause changes.

```
full-length shot, entire body visible from head to feet with clear empty margin
above the head and below the feet, standing upright facing the camera directly,
relaxed A-pose with arms held away from the torso at about 45 degrees, palms
facing forward, fingers separated, legs shoulder-width apart, symmetrical stance,
no limbs crossing or overlapping the body, centered in frame, seamless flat
light-grey studio background, even soft frontal lighting, no cast shadow on the
backdrop, sharp focus, eye-level camera at mid-torso height
--ar 3:5 --v 7 --style raw --s 50 --no closeup, cropped limbs, cropped feet, low angle,
dutch angle, motion blur, depth of field, dramatic shadows, props, multiple people, text
```

### Why these parameters

| Parameter | Reason |
|---|---|
| `--ar 3:5` | Matches `aspect_standard = 5/3` exactly, so preprocessing crops nothing away |
| `--style raw` | Suppresses Midjourney's default "make it a dramatic photograph" bias |
| `--s 50` | Low stylize keeps the prompt literal. High stylize is what produces cropped feet, low angles, and heavy rim shadows — it will fight every constraint in §1 |
| `--v 7` | Current model; ~816×1360 at 3:5, comfortably above LHM's 896 cap |
| `--seed N` | Add a fixed seed for any comparison sweep (see §5) |

A-pose is worth being verbose about. `A-pose` alone is frequently ignored; the explicit
"arms at 45 degrees / palms forward / fingers separated / legs shoulder-width" phrasing is what
actually lands it, and separated limbs are what keeps the SMPL-X fit clean at the armpits.

---

## 3. Category (i) — Full body, HD, head and face matter

Face is used twice: once for the face crop, once for head Gaussian quality. This variant adds explicit
face-legibility clauses.

```
photorealistic full-body studio photograph of a 30-year-old woman with shoulder-length
dark hair pulled back away from the face, neutral relaxed expression, mouth closed,
eyes open looking straight at the camera, face fully unobstructed by hair, wearing a
fitted plain short-sleeve t-shirt and fitted jeans, barefoot,
[FRAMING BLOCK]
```

Interchangeable subject slots that all behave well:

- `athletic man in his 40s, short beard, fitted grey henley and fitted trousers`
- `teenage boy, close-cropped hair, plain fitted hoodie and joggers`
- `elderly woman, grey hair in a bun, plain fitted long-sleeve top and trousers`
- `woman in her 20s, short curly hair, fitted tank top and leggings`

Deliberate choices in the clothing/hair wording:

- **Barefoot or thin flat shoes** — feet are already a known weak region of the pipeline; thick boots
  make the toe area worse.
- **Hair pulled back** — long loose hair is the second-worst region after armpits, and it also
  protects face detection.
- **Plain fabrics** — busy prints alias badly at 896 px and add no geometry.

---

## 4. Category (ii) — Full body, head/face not important

For subjects where the head is covered or non-human: astronauts, robots, armoured figures, mascots.

> ⚠️ A **mirrored or dark visor will fail face detection**, so LHM prints `w/o head input!` and feeds
> the black 112×112 patch. In this category that is acceptable by definition — but it is not a silent
> outcome, so do not read that log line as a bug.
>
> If you would rather avoid the degraded-head path entirely, specify a **clear** visor with the face
> visible. The reconstruction then behaves like category (i) while still reading as a suited character.

**Astronaut (clear visor — recommended):**
```
full-body photograph of an astronaut in a white EVA spacesuit with a clear transparent
visor showing the face, segmented fabric joints at elbows and knees, life-support
backpack, articulated gloves, boots,
[FRAMING BLOCK]
```

**Astronaut (mirrored visor — expect `w/o head input!`):**
```
full-body photograph of an astronaut in a white EVA spacesuit with a gold mirrored
visor, segmented fabric joints at elbows and knees, life-support backpack,
articulated gloves, boots,
[FRAMING BLOCK]
```

**Humanoid robot:**
```
full-body render of a humanoid robot with a matte white ceramic shell and exposed dark
articulated joints at shoulders elbows hips and knees, smooth featureless faceplate,
clean mechanical silhouette,
[FRAMING BLOCK]
```

**Knight in plate armour:**
```
full-body photograph of a medieval knight in articulated steel plate armour, visor
raised showing the face, no cape, no weapon, no shield,
[FRAMING BLOCK]
```

**Costumed mascot:**
```
full-body photograph of a person in a full-body plush animal mascot costume with a
large rounded head, simple flat colours, no accessories, no props,
[FRAMING BLOCK]
```

Note `no cape, no weapon, no shield, no props` in these — see the "nothing held or trailing"
constraint in §1.

---

## 5. Category (iii) — Realism-style sweep

**Hold the subject sentence fixed across every style, and pin `--seed 1234`.** Otherwise Midjourney
changes subject *and* style together and the comparison tells you nothing about style.

Shared subject clause for all of the below:
`of a young man in a plain fitted t-shirt and jeans`

| Style | Leading clause |
|---|---|
| Photorealistic (control) | `photorealistic full-body studio photograph, natural skin texture, neutral colour grading,` |
| Hyperreal | `hyperrealistic full-body render, extreme skin pore and fabric fibre detail, physically based materials,` |
| 3D cartoon | `stylized 3D animated character render, soft rounded proportions, slightly enlarged head, clean subsurface-scattering skin shading, matte simple materials,` |
| Flat 2D / vector | `flat vector illustration character, bold clean outlines, cel shading, limited flat colour palette,` |
| Anime | `anime character illustration, clean line art, cel shading, flat colour blocking,` |
| Claymation | `stop-motion clay animation puppet, visible fingerprint texture in the clay, matte plasticine materials,` |
| Low-poly | `low-poly 3D game character, faceted flat-shaded geometry, sharp polygonal silhouette,` |
| Surreal | `surreal full-body figure with translucent iridescent glass skin and softly glowing internal structure, otherwise normal human anatomy and proportions,` |

Full example:
```
flat vector illustration character, bold clean outlines, cel shading, limited flat
colour palette, of a young man in a plain fitted t-shirt and jeans,
[FRAMING BLOCK] --seed 1234
```

### Notes on specific styles

- **Flat 2D / vector and anime** are the genuinely interesting stress cases — LHM's SMPL-X prior
  assumes real human proportions, so stylized proportions are where you learn the model's limits.
- **Surreal must stay anatomically normal.** Keep the surrealism in *materials* (glass, glow,
  iridescence). A melting, multi-limbed, or non-humanoid figure fails the SMPL-X fit outright and
  produces garbage before it teaches you anything.
- **3D cartoon** with an enlarged head is the mildest proportion deviation — a good first probe before
  going fully flat.

---

## 6. Other image services

### Flux / SDXL / Stable Diffusion

Same positive prompt text. The `--no` list becomes a real negative prompt, and aspect ratio becomes an
explicit resolution:

```
negative: cropped, out of frame, cut off feet, cut off head, close-up, portrait crop,
low angle, sitting, kneeling, walking, running, arms crossed, hands in pockets,
occluded limbs, busy background, patterned background, multiple people, watermark, text

size: 832 x 1216      (≈3:5, long side comfortably covers LHM's 896 cap)
```

### DALL·E / ChatGPT images

No parameter syntax, so fold everything into prose — and **state the aspect ratio explicitly**, since
it defaults to square and a square crop is exactly what eats the feet:

> A 3:5 portrait-orientation image. Full length: the entire body from the top of the head to the soles
> of the feet is inside the frame, with empty margin above the head and below the feet. The person
> stands upright facing the camera in a relaxed A-pose, arms held away from the torso at about 45
> degrees, palms forward, legs shoulder-width apart. Seamless flat light-grey studio background, even
> soft frontal lighting, no shadow on the backdrop. Camera at mid-torso height, eye level, no
> dramatic angle.

---

## 7. Pre-flight checklist

Before spending a ~9-minute inference run:

```bash
python ~/LHM/check_image.py <image>...          # rejects visible_ratio <= 0.4
bash   ~/LHM/make_ply.sh <image> [--name NAME]  # image -> PLY
```

`check_image.py` catches the one failure that otherwise looks like a crash. Beyond that:

- [ ] **Lowercase the file extension.** Directory mode's filter is case-sensitive
      (`.jpg .jpeg .png .webp .JPG`) — a Midjourney-download `.PNG` is skipped without comment.
      Single-file mode has no filter.
- [ ] **Flatten to RGB.** Midjourney and most generators emit RGBA PNGs. The face detector is a
      3-channel model and throws on the 4th, which the caller swallows into a black face patch
      (`w/o head input!`). Patched in this checkout, but flattening keeps you portable:
      `mogrify -alpha off *.png`, or `python -c "from PIL import Image; Image.open('x.png').convert('RGB').save('x.png')"`
- [ ] **Head and both feet inside the frame** with visible margin.
- [ ] **Arms clear of the torso**, no limb crossing another limb.
- [ ] **Face visible and frontal**, unless you have deliberately accepted `w/o head input!` (§4).
- [ ] **Background does not match the clothing colour** — matting needs the contrast.
- [ ] **Single person**, no props, no held objects.
- [ ] Long side ≥ ~900 px; more is wasted.

### Verifying a run actually produced something new

Output is **always exactly 40,000 Gaussians / 2,720,415 bytes** regardless of subject, so file size
proves nothing. Compare md5s:

```bash
md5sum ~/LHM/exps/meshs/video_human_benchmark/human-lrm-500M/*.ply
```

This matters most for the §5 style sweep, where several variants of the same subject are easy to
confuse with each other.

---

## 8. Known-good expectations

A successful run yields a canonical **A/T-pose, Y-up, head at +Y** PLY with origin around chest
height, in the 17-property INRIA layout that
[GSplatImporter.cs](../../../gsplat-unity/Editor/GSplatImporter.cs) reads, at **SH degree 0**
(which conveniently matches the toolkit's forced `SHDegree = 0` for skinned avatars).
