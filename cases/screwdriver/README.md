# Driving a screw

The right hand picks up a screwdriver, stands it on its tip and turns it with the fingers, regrasping the handle again and again.

![The human demonstration and the robot, side by side](preview.webp)

## Results

| Robot | Successful runs | SR-Mean | SR-Max | AUC10 | Object error | Training |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Sharpa Wave | 10 of 10 | 100 | 100 | 96.4 | 0.40 cm, 2.9° | 4000 iterations, 6 min |
| Wuji Hand 2.2 | 10 of 10 | 100 | 100 | 96.0 | 0.46 cm, 3.7° | 4000 iterations, 7 min |

Settings: the defaults of LeanRetarget. One training with seed 42 per row.

The source has 21 joint positions and no MANO parameters; the hand was fitted to them (mean fingertip error 0.8 mm). The mass (123 g) is the one of the source. There is no screw in the simulation, the tip stands on the table.

## Source

REGRIND, https://github.com/yunhaif/regrind. License of the data: MIT.

`demo/` holds the converted demonstration.
To build it from the source data, see `tools/convert/regrind.py`; `build.yaml` has the settings.
