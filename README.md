# Retarget Gallery

Human demonstrations from other papers and datasets, retargeted to robot hands with [LeanRetarget](https://github.com/lean-retarget/lean-retarget).

Every case goes through the same recipe with the same default settings: kinematic retargeting, action retargeting, and reinforcement learning in simulation. What differs from the defaults is written in the case.

<!-- cases -->
| Case | Robot | Human and robot | Pipeline time | AUC10 |
| --- | --- | --- | ---: | ---: |
| [Pen spinning](cases/pen_spin_multi_axis/README.md)<br><sub>TopoRetarget (CoRL 2026)</sub> | Sharpa Wave | ![Pen spinning with the Sharpa Wave](cases/pen_spin_multi_axis/preview.webp) | 6 min (RTX 5090) | 97.3 |
| [Pen spinning](cases/pen_spin_multi_axis/README.md)<br><sub>TopoRetarget (CoRL 2026)</sub> | Wuji Hand 2.2 | ![Pen spinning with the Wuji Hand 2.2](cases/pen_spin_multi_axis/preview-wuji.webp) | 9 min (RTX 5090) | 95.6 |
| [Cutting with scissors](cases/scissors_right/README.md)<br><sub>REGRIND, from ARCTIC (CVPR 2023)</sub> | Sharpa Wave | ![Cutting with scissors with the Sharpa Wave](cases/scissors_right/preview.webp) | 17 min (A800) | 97.7 |
| [Cutting with scissors](cases/scissors_right/README.md)<br><sub>REGRIND, from ARCTIC (CVPR 2023)</sub> | Wuji Hand 2.2 | ![Cutting with scissors with the Wuji Hand 2.2](cases/scissors_right/preview-wuji.webp) | 23 min (A800) | 96.8 |
| [Driving a screw](cases/screwdriver/README.md)<br><sub>REGRIND</sub> | Sharpa Wave | ![Driving a screw with the Sharpa Wave](cases/screwdriver/preview.webp) | 6 min (RTX 5090) | 96.4 |
| [Driving a screw](cases/screwdriver/README.md)<br><sub>REGRIND</sub> | Wuji Hand 2.2 | ![Driving a screw with the Wuji Hand 2.2](cases/screwdriver/preview-wuji.webp) | 7 min (RTX 5090) | 96.0 |
<!-- /cases -->

Pipeline time is the time of `leanretarget run`, from the prepared task to the trained controller, on one GPU of the type in brackets. AUC10 is the tracking accuracy of that controller in the simulation of [DexRetargetBench](https://github.com/DexRetargetBench/h2r-bench); 100 is perfect.

## Run a case

You need [LeanRetarget](https://github.com/lean-retarget/lean-retarget#install) and [h2r-bench](https://github.com/DexRetargetBench/h2r-bench) (with the extras `evaluation` and `preprocess`), by default next to this repository:

```bash
cases/pen_spin_multi_axis/train.sh                # GPU 0; choose another one with GPU=1
ROBOT=vw_free_wuji_hand2_2 cases/pen_spin_multi_axis/train.sh
```

This trains the controller, evaluates it 10 times and writes a video to `runs/<case>`. `LEAN_RETARGET` and `H2R_BENCH` name other locations of the two repositories.

## What a case contains

| File | Content |
| --- | --- |
| `case.yaml` | Title, results, source, license and camera |
| `train.sh` | Starts the case, with its settings if they are not the defaults |
| `demo/` | The human demonstration: hands, objects and scene |
| `build.yaml` | How `demo/` was built from the source: time window, masses, table |
| `preview.webp`, `preview-wuji.webp` | Video of the Sharpa hand and of the Wuji hand |

## Add a case

1. Write a converter in `tools/convert/` that turns the source into a clip (`tools/clip_reader.py` describes the format) and a `build.yaml`. If the source has only hand landmarks, `tools/fit_mano.py` fits a MANO hand to them.
2. Build and look at the demonstration: `tools/build_demo.py <case>`, then `tools/preview_demo.py cases/<case>/demo sheet.jpg`.
3. Add `case.yaml` and `train.sh`, run it, add its video as `preview.webp` and its `results` to `case.yaml`, and run `tools/update_readme.py`.

The tools use h2r-bench as it is; nothing in its checkout is changed. MANO models are needed only to build demonstrations and have [their own license](https://mano.is.tue.mpg.de/).

## Licenses

The code is under the [MIT license](LICENSE). Each demonstration keeps the license of its source: see [licenses](licenses/README.md).
