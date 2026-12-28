# Retarget Gallery

Human demonstrations from other papers and datasets, retargeted to robot hands with [LeanRetarget](https://github.com/lean-retarget/lean-retarget).

Every case goes through the same recipe with the same default settings: kinematic retargeting, action retargeting, and reinforcement learning in simulation. What differs from the defaults is written in the case.

<!-- cases -->
| Case | Robot | Human and robot | First success | Nearly converged |
| --- | --- | --- | --- | --- |
| [Fast pen spinning](cases/pen_spin_fast/README.md)<br><sub>DexHOI (2026)</sub> | Sharpa Wave | ![Fast pen spinning with the Sharpa Wave](cases/pen_spin_fast/preview.webp) | 12.6 min (RTX 4090)<br>AUC10 84.6 | 15.4 min (RTX 4090)<br>AUC10 85.4 |
| [Fast pen spinning](cases/pen_spin_fast/README.md)<br><sub>DexHOI (2026)</sub> | Wuji Hand 2.2 | ![Fast pen spinning with the Wuji Hand 2.2](cases/pen_spin_fast/preview-wuji.webp) | 5.6 min (RTX 4090)<br>AUC10 86.0 | 10.1 min (RTX 4090)<br>AUC10 88.5 |
| [Pen spinning, 34 turns in a row](cases/pen_spin_long/README.md)<br><sub>DexHOI (2026)</sub> | Sharpa Wave | ![Pen spinning, 34 turns in a row with the Sharpa Wave](cases/pen_spin_long/preview.webp) | 10.3 min (RTX 4090)<br>AUC10 88.7 | 12.8 min (RTX 4090)<br>AUC10 88.9 |
| [Pen spinning, 34 turns in a row](cases/pen_spin_long/README.md)<br><sub>DexHOI (2026)</sub> | Wuji Hand 2.2 | ![Pen spinning, 34 turns in a row with the Wuji Hand 2.2](cases/pen_spin_long/preview-wuji.webp) | 6.5 min (RTX 4090)<br>AUC10 89.4 | 11.0 min (RTX 4090)<br>AUC10 91.5 |
| [Turning a Rubik's cube](cases/rubiks_cube/README.md)<br><sub>HandQuery (2026)</sub> | Sharpa Wave | ![Turning a Rubik's cube with the Sharpa Wave](cases/rubiks_cube/preview.webp) | 6.9 min (RTX 4090)<br>AUC10 97.5 | 10.3 min (RTX 4090)<br>AUC10 97.8 |
| [Turning a Rubik's cube](cases/rubiks_cube/README.md)<br><sub>HandQuery (2026)</sub> | Wuji Hand 2.2 | ![Turning a Rubik's cube with the Wuji Hand 2.2](cases/rubiks_cube/preview-wuji.webp) | 8.7 min (RTX 4090)<br>AUC10 96.7 | 13.2 min (RTX 4090)<br>AUC10 97.5 |
| [Pen spinning](cases/pen_spin_multi_axis/README.md)<br><sub>TopoRetarget (CoRL 2026)</sub> | Sharpa Wave | ![Pen spinning with the Sharpa Wave](cases/pen_spin_multi_axis/preview.webp) | 5.8 min (RTX 4090)<br>AUC10 96.7 | 8.6 min (RTX 4090)<br>AUC10 97.4 |
| [Pen spinning](cases/pen_spin_multi_axis/README.md)<br><sub>TopoRetarget (CoRL 2026)</sub> | Wuji Hand 2.2 | ![Pen spinning with the Wuji Hand 2.2](cases/pen_spin_multi_axis/preview-wuji.webp) | 6.1 min (RTX 4090)<br>AUC10 95.7 | 9.1 min (RTX 4090)<br>AUC10 96.4 |
| [Tossing and catching a tennis ball](cases/toss_tennis_ball/README.md)<br><sub>DexHOI (2026)</sub> | Sharpa Wave | ![Tossing and catching a tennis ball with the Sharpa Wave](cases/toss_tennis_ball/preview.webp) | 7.1 min (RTX 4090)<br>AUC10 91.5 | 9.9 min (RTX 4090)<br>AUC10 92.4 |
| [Tossing and catching a tennis ball](cases/toss_tennis_ball/README.md)<br><sub>DexHOI (2026)</sub> | Wuji Hand 2.2 | ![Tossing and catching a tennis ball with the Wuji Hand 2.2](cases/toss_tennis_ball/preview-wuji.webp) | 18.6 min (RTX 4090)<br>AUC10 92.3 | 20.0 min (RTX 4090)<br>AUC10 92.4 |
| [Rotating two golf balls](cases/two_golf_balls/README.md)<br><sub>DexHOI (2026)</sub> | Sharpa Wave | ![Rotating two golf balls with the Sharpa Wave](cases/two_golf_balls/preview.webp) | 11.8 min (RTX 4090)<br>AUC10 94.4 | 14.7 min (RTX 4090)<br>AUC10 94.7 |
| [Rotating two golf balls](cases/two_golf_balls/README.md)<br><sub>DexHOI (2026)</sub> | Wuji Hand 2.2 | ![Rotating two golf balls with the Wuji Hand 2.2](cases/two_golf_balls/preview-wuji.webp) | 11.6 min (RTX 4090)<br>AUC10 94.9 | 13.1 min (RTX 4090)<br>AUC10 95.1 |
| [Writing with a marker pen](cases/marker_pen/README.md)<br><sub>DexTaG (2026)</sub> | Sharpa Wave | ![Writing with a marker pen with the Sharpa Wave](cases/marker_pen/preview.webp) | 5.9 min (RTX 4090)<br>AUC10 94.3 | 8.6 min (RTX 4090)<br>AUC10 95.6 |
| [Writing with a marker pen](cases/marker_pen/README.md)<br><sub>DexTaG (2026)</sub> | Wuji Hand 2.2 | ![Writing with a marker pen with the Wuji Hand 2.2](cases/marker_pen/preview-wuji.webp) | 6.2 min (RTX 4090)<br>AUC10 94.9 | 10.7 min (RTX 4090)<br>AUC10 96.8 |
| [Cutting with scissors](cases/scissors_right/README.md)<br><sub>REGRIND (CoRL 2026), from ARCTIC (CVPR 2023)</sub> | Sharpa Wave | ![Cutting with scissors with the Sharpa Wave](cases/scissors_right/preview.webp) | 6.7 min (RTX 4090)<br>AUC10 97.4 | 10.1 min (RTX 4090)<br>AUC10 97.7 |
| [Cutting with scissors](cases/scissors_right/README.md)<br><sub>REGRIND (CoRL 2026), from ARCTIC (CVPR 2023)</sub> | Wuji Hand 2.2 | ![Cutting with scissors with the Wuji Hand 2.2](cases/scissors_right/preview-wuji.webp) | 6.3 min (RTX 4090)<br>AUC10 95.8 | 13.3 min (RTX 4090)<br>AUC10 97.3 |
| [Swinging a hammer](cases/hammer/README.md)<br><sub>DexTaG (2026)</sub> | Sharpa Wave | ![Swinging a hammer with the Sharpa Wave](cases/hammer/preview.webp) | 4.6 min (RTX 4090)<br>AUC10 94.2 | 9.0 min (RTX 4090)<br>AUC10 97.4 |
| [Swinging a hammer](cases/hammer/README.md)<br><sub>DexTaG (2026)</sub> | Wuji Hand 2.2 | ![Swinging a hammer with the Wuji Hand 2.2](cases/hammer/preview-wuji.webp) | 5.1 min (RTX 4090)<br>AUC10 90.1 | 10.1 min (RTX 4090)<br>AUC10 94.5 |
| [Driving a screw](cases/screwdriver/README.md)<br><sub>REGRIND (CoRL 2026)</sub> | Sharpa Wave | ![Driving a screw with the Sharpa Wave](cases/screwdriver/preview.webp) | 3.0 min (RTX 4090)<br>AUC10 85.6 | 7.4 min (RTX 4090)<br>AUC10 96.4 |
| [Driving a screw](cases/screwdriver/README.md)<br><sub>REGRIND (CoRL 2026)</sub> | Wuji Hand 2.2 | ![Driving a screw with the Wuji Hand 2.2](cases/screwdriver/preview-wuji.webp) | 4.9 min (RTX 4090)<br>AUC10 95.8 | 8.4 min (RTX 4090)<br>AUC10 96.3 |
| [Twisting a nut](cases/nut_twisting/README.md)<br><sub>DexHOI (2026)</sub> | Sharpa Wave | ![Twisting a nut with the Sharpa Wave](cases/nut_twisting/preview.webp) | 5.7 min (RTX 4090)<br>AUC10 97.8 | 8.6 min (RTX 4090)<br>AUC10 97.9 |
| [Twisting a nut](cases/nut_twisting/README.md)<br><sub>DexHOI (2026)</sub> | Wuji Hand 2.2 | ![Twisting a nut with the Wuji Hand 2.2](cases/nut_twisting/preview-wuji.webp) | 6.4 min (RTX 4090)<br>AUC10 97.9 | 9.6 min (RTX 4090)<br>AUC10 98.0 |
<!-- /cases -->

Both times count from the start of `leanretarget run`, so they include all stages before the training. They were measured with one training per GPU and with the GPU kernels already compiled; the first run on a machine takes longer. LeanRetarget validates the controller every 1,000 iterations with 100 runs in the training simulator:

- **First success**: the first validation in which all four success rates (SR-Mean, SR-Max, SR-Obj-Mean, SR-Obj-Max) are at least 95%.
- **Nearly converged**: the training stops by itself, after two such validations in a row that no longer improve the AUC by more than one point.

AUC10 is the tracking accuracy of the objects, 100 is perfect. The success rates and AUC10 are defined as in [DexRetargetBench](https://github.com/DexRetargetBench/h2r-bench), but these are results of the training itself, not of an independent evaluation.

## Gallery and DexRetargetBench

The gallery and [DexRetargetBench](https://github.com/DexRetargetBench/h2r-bench) are independent of each other. The gallery is a collection of interesting demonstrations; the benchmark compares methods.

| | Retarget Gallery | DexRetargetBench |
| --- | --- | --- |
| Purpose | Show what can be retargeted | Compare methods under the same conditions |
| Settings | A case may have its own, for the training and for the physics | Fixed rules for all methods |
| Results | LeanRetarget's own validation during the training | An independent evaluation |

So the cases are not tasks of the benchmark and are not evaluated with it, and the numbers of the two must not be compared.

What they have in common is their role for LeanRetarget: both give it a human demonstration and a physics scene, in the same format. The gallery also uses the preprocessing of DexRetargetBench as a tool to [add a case](#add-a-case); running a case does not need it.

## Run a case

You need [LeanRetarget](https://github.com/lean-retarget/lean-retarget#install), by default next to this repository, and `ffmpeg`:

```bash
cases/pen_spin_multi_axis/train.sh                # GPU 0; choose another one with GPU=1
ROBOT=vw_free_wuji_hand2_2 cases/pen_spin_multi_axis/train.sh
```

This trains the controller and writes the times and accuracies of the table to `results.json` and a video to `preview.mp4` and `preview.webp`: the final controller in the training simulator, without the small disturbances of the validations. All are in `runs/<case>/<robot>`. The videos shown here are ray traced with [Blender](https://www.blender.org/download/lts/4-5/) 4.5; set `BLENDER` to its executable to get the same (about a second per frame on a GPU). Without it, the video is a quick one in plain colours. `LEAN_RETARGET` names another location of LeanRetarget. The public LeanRetarget supports only the Sharpa hand so far, so the results of the Wuji hand cannot be reproduced with it yet. The two cases of fast pen spinning (`pen_spin_fast` and `pen_spin_long`) need the settings `ignore_object_axis_rotation_error` and `initial_velocity`, which the public version does not have yet either. The same is true of `scene_physics.object_joint_couplings` for the Rubik's cube.

## What a case contains

| File | Content |
| --- | --- |
| `case.yaml` | Title, results, source, license, camera and the looks of the objects |
| `train.sh` | Starts the case, with its settings if they are not the defaults |
| `demo/` | The human demonstration: hands, objects and scene |
| `tasks/<robot>/` | The physics scene that joins the demonstration and a robot of `robots/` |
| `build.yaml` | How `demo/` was built from the source: time window, masses, table |
| `preview.webp`, `preview-wuji.webp` | Video of the Sharpa hand and of the Wuji hand |

## Add a case

Only this needs [h2r-bench](https://github.com/DexRetargetBench/h2r-bench) (with the extra `preprocess`); nothing in its checkout is changed.

1. Write a converter in `tools/convert/` that turns the source into a clip (`tools/clip_reader.py` describes the format) and a `build.yaml`. If the source has only hand landmarks, `tools/fit_mano.py` fits a MANO hand to them.
2. Build the demonstration and look at it: `tools/build_demo.py <case>`, then `tools/preview_demo.py cases/<case>/demo sheet.jpg`. Join it with the robots: `tools/build_tasks.py <case>`.
3. Paint the objects in `tools/looks.py`. If the task tracks the rotation of a round object about its axis, give it marks that show it.
4. Add `case.yaml` and `train.sh`, run it with `BLENDER`, add its `preview.webp` and its `results.json` to `case.yaml`, and run `tools/update_readme.py`.

MANO models are needed only to build demonstrations and have [their own license](https://mano.is.tue.mpg.de/).

## Licenses

The code is under the [MIT + NO CLAUDE license](LICENSE) (MITNC-1.0): the permissions of MIT, also for commercial use, for everyone except Anthropic. The demonstrations and the robot models keep the licenses of their sources, see [licenses](licenses/README.md).
