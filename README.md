# Retarget Gallery

Human demonstrations from other papers and datasets, retargeted to robot hands with [LeanRetarget](https://github.com/lean-retarget/lean-retarget).

![Robot hands in twelve cases of the gallery](banner.webp)

Every case goes through the same recipe with the same default settings: kinematic retargeting, action retargeting, and reinforcement learning in simulation. What differs from the defaults is written in the case. The scores come from the simulation of [DexRetargetBench](https://github.com/DexRetargetBench/h2r-bench), 10 runs per case. They are not leaderboard results: the cases were picked for this gallery, and most physical properties of the objects are nominal values.

<!-- cases -->
| Case | Human and robot | Robot | Successful runs | AUC10 | Pipeline time |
| --- | --- | --- | ---: | ---: | ---: |
| [Pen spinning](cases/pen_spin_multi_axis/README.md)<br><sub>TopoRetarget (CoRL 2026)</sub> | ![Pen spinning](cases/pen_spin_multi_axis/preview.webp) | Sharpa Wave<br>Wuji Hand 2.2 | 30/30 (3 trainings)<br>10/10 | 97.2<br>95.6 | 9 min<br>9 min |
| [Cutting with scissors](cases/scissors/README.md)<br><sub>ARCTIC (CVPR 2023)</sub> | ![Cutting with scissors](cases/scissors/preview.webp) | Sharpa Wave<br>Wuji Hand 2.2 | 20/20 (2 trainings)<br>10/10 | 95.4<br>95.7 | 15 min<br>24 min |
| [Writing by hand](cases/handwriting/README.md)<br><sub>OakInk2 (CVPR 2024)</sub> | ![Writing by hand](cases/handwriting/preview.webp) | Sharpa Wave<br>Wuji Hand 2.2 | 30/30 (3 trainings)<br>10/10 | 96.9<br>97.3 | 10 min<br>10 min |
| [A lab procedure of 38 seconds](cases/lab_procedure/README.md)<br><sub>OakInk2 (CVPR 2024)</sub> | ![A lab procedure of 38 seconds](cases/lab_procedure/preview.webp) | Sharpa Wave | 10/10 | 94.0 | 18 min |
| [Driving a screw](cases/screwdriver/README.md)<br><sub>REGRIND</sub> | ![Driving a screw](cases/screwdriver/preview.webp) | Sharpa Wave<br>Wuji Hand 2.2 | 30/30 (3 trainings)<br>10/10 | 96.3<br>96.0 | 8 min<br>7 min |
| [Sharpening a pencil](cases/pencil_sharpener/README.md)<br><sub>OakInk2 (CVPR 2024)</sub> | ![Sharpening a pencil](cases/pencil_sharpener/preview.webp) | Sharpa Wave<br>Wuji Hand 2.2 | 20/20 (2 trainings)<br>10/10 | 98.9<br>98.8 | 7 min<br>11 min |
| [Playing a recorder](cases/flute/README.md)<br><sub>GigaHands (CVPR 2025)</sub> | ![Playing a recorder](cases/flute/preview.webp) | Sharpa Wave | 20/20 (2 trainings) | 97.5 | 8 min |
| [Opening a book](cases/open_book/README.md)<br><sub>OakInk2 (CVPR 2024)</sub> | ![Opening a book](cases/open_book/preview.webp) | Sharpa Wave<br>Wuji Hand 2.2 | 20/20 (2 trainings)<br>0/10 | 94.1<br>51.5 | 10 min<br>37 min |
| [Cutting a pear](cases/cut_pear/README.md)<br><sub>OakInk2 (CVPR 2024)</sub> | ![Cutting a pear](cases/cut_pear/preview.webp) | Sharpa Wave | 10/10 | 87.4 | 16 min |
| [Opening a bottle](cases/bottle_cap/README.md)<br><sub>OakInk2 (CVPR 2024)</sub> | ![Opening a bottle](cases/bottle_cap/preview.webp) | Sharpa Wave<br>Wuji Hand 2.2 | 10/10<br>10/10 | 93.4<br>93.8 | 10 min<br>12 min |
| [Opening a lab bottle](cases/lab_bottle/README.md)<br><sub>OakInk2 (CVPR 2024)</sub> | ![Opening a lab bottle](cases/lab_bottle/preview.webp) | Sharpa Wave | 10/10 | 95.6 | 10 min |
| [Changing a light bulb](cases/light_bulb/README.md)<br><sub>OakInk2 (CVPR 2024)</sub> | ![Changing a light bulb](cases/light_bulb/preview.webp) | Sharpa Wave | 10/10 | 92.6 | 9 min |
| [Putting a flower into a vase](cases/flower_vase/README.md)<br><sub>OakInk2 (CVPR 2024)</sub> | ![Putting a flower into a vase](cases/flower_vase/preview.webp) | Sharpa Wave | 10/10 | 94.7 | 11 min |
| [Stirring in a pot](cases/stir_fry/README.md)<br><sub>TACO (CVPR 2024)</sub> | ![Stirring in a pot](cases/stir_fry/preview.webp) | Sharpa Wave | 10/10 | 93.8 | 10 min |
| [Screwing on a toy wheel](cases/screw_toy/README.md)<br><sub>TACO (CVPR 2024)</sub> | ![Screwing on a toy wheel](cases/screw_toy/preview.webp) | Sharpa Wave | 10/10 | 93.2 | 12 min |
<!-- /cases -->

"Successful runs" counts the runs in which the objects follow the demonstration in every frame (SR-Obj-Max). AUC10 is the tracking accuracy, 100 is perfect. "Pipeline time" is the time from the demonstration to the trained controller on one RTX 5090.

## What did not work

The same recipe does not solve everything. These are the attempts that failed, with the default settings unless noted:

- **Opening the book with the Wuji hand**: 0 of 10 runs after the full 20,000 iterations. The same demonstration works with the Sharpa hand.
- **Playing the recorder with the Wuji hand**: the hands never learned to hold it in the air; stopped after 18,000 iterations.
- **Playing a ukulele** (GigaHands): the kinematic retargeting found no first frame without a collision, because the convex collision shapes fill the space where the palm lies around the neck.
- **Uncapping a pen, writing, and capping it again** (OakInk2, 18 s): the robot pulls the cap off, but then fails to flip the pen into the writing grip. 0 of 10 runs after 20,000 iterations, and no success in a second training stopped at 27,000. Writing alone works.
- **Good scores are not always success.** Our first light bulb passed every threshold of the benchmark in 10 of 10 runs, but stayed 2 cm above the socket, because the socket had no hole. So we also check what the robot actually did, for example how far it turned a cap; the numbers are in the cases.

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
| `case.yaml` | Title, source, license and camera |
| `train.sh` | Starts the case, with its settings if they are not the defaults |
| `demo/` | The human demonstration: hands, objects and scene. Missing if the license of the source does not allow sharing it |
| `build.yaml` | How `demo/` was built from the source: time window, masses, table |
| `results*.json`, `preview.webp` | Scores and video of our run |

## Add a case

1. Write a converter in `tools/convert/` that turns the source into a clip (`tools/clip_reader.py` describes the format) and a `build.yaml`. If the source has only hand landmarks, `tools/fit_mano.py` fits a MANO hand to them.
2. Build and look at the demonstration: `tools/build_demo.py <case>`, then `tools/preview_demo.py cases/<case>/demo sheet.jpg`.
3. Add `case.yaml` and `train.sh`, run it, copy `results.json` and the video, and run `tools/update_readme.py`.

The tools use h2r-bench as it is; nothing in its checkout is changed. MANO models are needed only to build demonstrations and have [their own license](https://mano.is.tue.mpg.de/).

## Licenses

The code is under the [MIT license](LICENSE). Each demonstration keeps the license of its source, and some of them do not allow commercial use: see [licenses](licenses/README.md).
