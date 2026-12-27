# Pen spinning

The fingers of the right hand keep turning a pen about changing axes, about four and a half turns in 12 seconds, without dropping it.

![The human demonstration and the robot, side by side](preview.webp)

## Results

| Robot | Successful runs | SR-Mean | SR-Max | AUC10 | Object error | Training |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Wuji Hand 2.2 | 10 of 10 | 100 | 100 | 95.6 | 0.23 cm, 5.0° | 5000 iterations, 9 min |
| Sharpa Wave | 10 of 10 | 100 | 100 | 97.2 | 0.16 cm, 3.6° | 5000 iterations, 8 min |

Settings: the defaults of LeanRetarget. One training with seed 42 per row.

The source has 21 hand landmarks and no MANO hand; the hand was fitted to them (mean fingertip error 1.0 mm). The pen weighs 25.5 g according to the source, which did not weigh it.

## Source

TopoRetarget (CoRL 2026), https://github.com/wuji-technology/toporetarget. License of the data: MIT.

`demo/` holds the converted demonstration.
To build it from the source data, see `tools/convert/toporetarget.py`; `build.yaml` has the settings.
