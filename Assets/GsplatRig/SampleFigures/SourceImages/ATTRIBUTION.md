# Sample figure provenance

Every sample figure in this release is a 3D Gaussian Splatting reconstruction produced from a single
generated input image — no real person was captured, and no third-party photograph was used. The
images are kept alongside the figures so the sample documents where it came from.

The reconstruction step is [LHM](https://github.com/aigc3d/LHM) (Large Animatable Human
Reconstruction Model), which turns one image of a person into an animatable 3DGS avatar in SMPL-X
canonical space. LHM is released by its authors under Apache 2.0; the model weights carry their own
terms, which apply to running LHM, not to the outputs shipped here.

### `LHM500M_woman-photoreal.png`

Generated with Google Gemini from the prompt template in Assets/GsplatRig/PythonTools/lhm_prompts/README.md, then reconstructed to 3DGS with LHM. The PNG carries Google's C2PA content credential ("Created by Google Generative AI", SynthID watermark), left intact.

Image generators can produce faces that resemble real people by coincidence; any resemblance is
unintended. If you believe this figure resembles you or someone you represent, write to
<ke.li@uni-hamburg.de>.

The sample figure, its rig bake and its image are **avatar data**, licensed for research and
academic use only under `Dataset/LICENSE.md` — not under the MIT licence that covers the code.
