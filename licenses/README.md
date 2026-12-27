# Licenses of the demonstrations

The `demo/` directories, `preview*.webp` and `build.yaml` of a case are made from the data below and keep its license. All of them were changed: cut to a time window, resampled to 30 Hz, moved to a common table height, and completed with masses, collision shapes and, where the source has none, a fitted MANO hand. The `case.yaml` and `build.yaml` of each case say what else was changed.

| Source | Cases | License | Creators |
| --- | --- | --- | --- |
| [TopoRetarget](https://github.com/wuji-technology/toporetarget) release v2026.10.23 | `pen_spin_multi_axis` | [MIT](toporetarget-MIT.txt) | Copyright 2026 Wuji Technology |
| [REGRIND](https://github.com/yunhaif/regrind) at `1f38e160` | `screwdriver` | [MIT](regrind-MIT.txt) | The REGRIND authors |
| [OakInk2](https://oakink.net/v2) | `handwriting`, `uncap_write_cap`, `pencil_sharpener`, `open_book`, `cut_pear`, `flower_vase`, `bottle_cap`, `lab_bottle`, `lab_procedure`, `light_bulb` | [CC BY-SA 4.0](CC-BY-SA-4.0.txt) | Zhan et al., CVPR 2024 |
| [TACO](https://taco2024.github.io) v1 | `stir_fry`, `screw_toy` | [CC BY 4.0](CC-BY-4.0.txt) | Liu et al., CVPR 2024 |
| [GigaHands](https://huggingface.co/datasets/freddie007/GigaHands) | `flute` | [CC BY-NC 4.0](CC-BY-NC-4.0.txt), not for commercial use | Fu et al., CVPR 2025 |
| [FürElise](https://huggingface.co/datasets/rcwang/for_elise) | `piano` | [CC BY-NC 4.0](CC-BY-NC-4.0.txt), not for commercial use | Wang et al., SIGGRAPH Asia 2024 |
| [ARCTIC](https://arctic.is.tue.mpg.de) | `scissors` | Non-commercial research, no redistribution: the case has no `demo/` | Fan et al., CVPR 2023 |

The hand surfaces in the demonstrations were computed with [MANO](https://mano.is.tue.mpg.de/), which has its own license; the MANO model itself is not part of this repository.

The robot models: Sharpa Wave ([notice](sharpa-NOTICE.txt), [Apache-2.0](Apache-2.0.txt)) and Wuji Hand ([MIT](wuji-hand-MIT.txt)).
