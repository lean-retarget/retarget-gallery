# Pen spinning, 34 turns in a row

The right hand picks up a long pen from the table, spins it 34 times around and between the fingers without a break, and puts it back, in 20 seconds.

## Sharpa Wave

![The human demonstration and the Sharpa Wave, side by side](preview.webp)

## Wuji Hand 2.2

![The human demonstration and the Wuji Hand 2.2, side by side](preview-wuji.webp)

## About

Settings: `rl_train.task.reference.ignore_object_axis_rotation_error={enabled:true,axis:[0,1,0]}`, because the pen looks the same from all sides: its rotation about its own axis does not count, neither in the training nor in AUC10.

Recording subject_004/16_pen_spinning. The mass (20 g) is nominal, the source does not give it.

Source: [DexHOI (2026)](https://dexhoi27.github.io), license CC BY-NC 4.0. `demo/` holds the converted demonstration; to build it from the source data, see `tools/convert/dexhoi.py` and `build.yaml`.
