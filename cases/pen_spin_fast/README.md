# Fast pen spinning

The right hand spins a long pen over its back and between the fingers, almost seven turns in 2.6 seconds. This is the clip on the project page of DexHOI.

## Sharpa Wave

![The human demonstration and the Sharpa Wave, side by side](preview.webp)

## Wuji Hand 2.2

![The human demonstration and the Wuji Hand 2.2, side by side](preview-wuji.webp)

## About

Settings: `initial_velocity=demo`, because the clip begins in the middle of the motion, and `rl_train.task.reference.ignore_object_axis_rotation_error={enabled:true,axis:[0,1,0]}`, because the pen looks the same from all sides: its rotation about its own axis does not count, neither in the training nor in AUC10.

The sample `pen-spinning` of the project page; it is not in the published dataset. The page has the surface of an MHR hand, and a MANO hand was fitted to it. The mass (20 g) is nominal, the source does not give it.

Source: [DexHOI (2026)](https://dexhoi27.github.io), license CC BY-NC 4.0. `demo/` holds the converted demonstration; to build it from the source data, see `tools/convert/dexhoi_sample.py` and `build.yaml`.
