# Licenses of the demonstrations

The `demo/` directories, `preview*.webp` and `build.yaml` of a case are made from the data below and keep its license. All of them were changed: cut to a time window, resampled to 30 Hz, moved to a common table height, and completed with masses, collision shapes and, where the source has none, a fitted MANO hand. The `case.yaml` and `build.yaml` of each case say what else was changed.

| Source | Cases | License | Creators |
| --- | --- | --- | --- |
| [TopoRetarget](https://github.com/wuji-technology/toporetarget) release v2026.10.23 | `pen_spin_multi_axis` | [MIT](toporetarget-MIT.txt) | Copyright 2026 Wuji Technology |
| [REGRIND](https://github.com/yunhaif/regrind) at `1f38e160` | `screwdriver` | [MIT](regrind-MIT.txt) | The REGRIND authors, CoRL 2026 |
| [DexTaG](https://github.com/UMass-Embodied-AGI/DexTaG), `dextag_trajectories.zip` | `marker_pen`, `hammer` | [MIT](dextag-MIT.txt) | Yang et al., 2026 |
| [DexHOI](https://dexhoi27.github.io), the [dataset](https://huggingface.co/datasets/Leiyao-Cui/DexHOI) at revision `4bd1e189`, and for `pen_spin_fast` the sample `pen-spinning` of the project page | `pen_spin_fast`, `pen_spin_long`, `toss_tennis_ball`, `two_golf_balls`, `nut_twisting` | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): attribution, noncommercial | Leiyao Cui, Lifang Liang, Lecheng Ruan and Zihang Zhao, [arXiv 2611.39826](https://arxiv.org/abs/2611.39826), 2026 |
| [HandQuery](https://github.com/ReconWorldLab/handquery) at `e078118d`, `examples/rubik_cube` | `rubiks_cube` | [Apache-2.0](Apache-2.0.txt) | Gu et al., [arXiv 2611.36369](https://arxiv.org/abs/2611.36369), 2026 |
| [ARCTIC](https://arctic.is.tue.mpg.de), the clip that REGRIND distributes in `data/arctic_demo` | `scissors_right` | [MIT](regrind-MIT.txt) for REGRIND; ARCTIC has [its own terms](https://arctic.is.tue.mpg.de/license.html): non-commercial research, no redistribution | Fan et al., CVPR 2023 |

The hand surfaces in the demonstrations were computed with [MANO](https://mano.is.tue.mpg.de/), which has its own license; the MANO model itself is not part of this repository.

The camera and the lighting in `tools/render.py` follow [h2r-bench](https://github.com/DexRetargetBench/h2r-bench) ([Apache-2.0](Apache-2.0.txt)).

The robot models: Sharpa Wave ([notice](sharpa-NOTICE.txt), [Apache-2.0](Apache-2.0.txt)) and Wuji Hand ([MIT](wuji-hand-MIT.txt)). Its logo in `tools/wuji_logo.png` comes from the same [repository](https://github.com/wuji-technology/wuji-description).
