# Microsoft Rocketbox — licence and attribution

The `*.fbx` files in this folder are animation clips from the **Microsoft Rocketbox** avatar
library, redistributed here unmodified under the MIT licence.

- Source: <https://github.com/microsoft/Microsoft-Rocketbox>, `Assets/Animations/`
- Licence: MIT (reproduced below)
- Fetched by: `Tools/rocketbox_fetch/fetch_rocketbox_animations.py`, which records the exact
  upstream path of every file.

If you publish work that uses these animations, the Rocketbox authors ask that you cite:

> M. Gonzalez-Franco, E. Ofek, Y. Pan, A. Antley, A. Steed, B. Spanlang, A. Maselli,
> D. Banakou, N. Pelechano, S. Orts-Escolano, V. Orvalho, L. Trutoiu, M. Wojcik,
> M. V. Sanchez-Vives, J. Bailenson, M. Slater, J. Lanier.
> *The Rocketbox Library and the Utility of Freely Available Rigged Avatars.*
> Frontiers in Virtual Reality, 2020.

## Why these and not Mixamo

The earlier night-street crowd scene (`Assets/Scenes/NightStreetCrowd.unity`) is driven by clips
from the `de.uhh.hci.ivh.assets.mixamo` package. Mixamo's terms permit use but **not
redistribution**, so that scene cannot be shipped in an open-access sample package: the recipient
would get a scene whose every figure is frozen in its rest pose, with no legal way to supply the
missing motion. Rocketbox is MIT, so `Assets/Scenes/NightStreetCrowdRocketbox.unity` can be
exported and shared as-is, provided this notice travels with it.

## MIT License

Copyright (c) 2020 Microsoft

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
