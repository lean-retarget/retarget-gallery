# Pen spinning

The fingers of the right hand keep turning a pen about changing axes, about four and a half turns in 12 seconds, without dropping it.

![The human demonstration and the robot, side by side](preview.webp)

The same demonstration with the Wuji hand:

![The same with the Wuji hand](preview-wuji.webp)

## Results

| Robot | Training seed | Successful runs | SR-Mean | SR-Max | AUC10 | Object error | Training |
| --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| Sharpa Wave | 42 | 10 of 10 | 100 | 100 | 97.2 | 0.16 cm, 3.6° | 5000 iterations, 8 min |
| Sharpa Wave | 1 | 10 of 10 | 100 | 100 | 97.3 | 0.16 cm, 3.4° | 5000 iterations, 6 min |
| Sharpa Wave | 2 | 10 of 10 | 100 | 100 | 97.2 | 0.16 cm, 3.6° | 5000 iterations, 12 min |
| Wuji Hand 2.2 | 42 | 10 of 10 | 100 | 100 | 95.6 | 0.23 cm, 5.0° | 5000 iterations, 9 min |

Settings: the defaults of LeanRetarget.

The source has 21 hand landmarks and no MANO hand; the hand was fitted to them (mean fingertip error 1.0 mm). The pen weighs 25.5 g according to the source, which did not weigh it.

## Source

TopoRetarget (CoRL 2026), https://github.com/wuji-technology/toporetarget. License of the data: MIT.

`demo/` holds the converted demonstration.
To build it from the source data, see `tools/convert/toporetarget.py`; `build.yaml` has the settings.
