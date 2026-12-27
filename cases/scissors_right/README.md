# Cutting with scissors

The right hand picks up scissors from the table, puts its fingers through the handles, and opens and closes them.

## Sharpa Wave

![The human demonstration and the Sharpa Wave, side by side](preview.webp)

## Wuji Hand 2.2

![The human demonstration and the Wuji Hand 2.2, side by side](preview-wuji.webp)

## About

Settings: the defaults of LeanRetarget, except for two fingertip weights of the kinematic retargeting (default 1): 0.1 for the little finger and 4 for the index finger.

The robot fingers are too thick to put four of them through the handle as the human does, so the little finger stays outside. The thumb, the middle and the ring finger go through the handles; the index finger stays at the opening. The clip is frames 25 to 185 of the ARCTIC recording s02/scissors_use_01, the ones that REGRIND uses. The left hand and the texture of the scissors were left out. The mass (88 g) is the one of REGRIND; the friction and the damping of the hinge are nominal values. Nothing is cut in the simulation.

Source: [REGRIND (CoRL 2026), from ARCTIC (CVPR 2023)](https://github.com/yunhaif/regrind), license MIT for REGRIND, which distributes this clip; ARCTIC itself is for non-commercial research. `demo/` holds the converted demonstration; to build it from the source data, see `tools/convert/arctic.py` and `build.yaml`.
