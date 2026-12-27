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

The source has 21 hand landmarks and no MANO hand; the hand was fitted to them (mean fingertip error 1.0 mm). This clip is not a lucky one. We trained on 30 of the 40 clips of the source with the same settings, and 276 of 300 runs kept the pen on track in every frame. In 26 clips all ten runs did; the other four are 01/004 (7 of 10), 01/009 (4), 03/006 (3) and 05/005 (2), where the pen leaves the 30 degree limit at some moment. We looked at two of them: 03/006 does so for a single frame, 05/005 turns the pen the wrong way for 1.4 seconds and recovers. The same motion also works with pens of 1.5 and 2 times the diameter (10 of 10 runs each). The pen weighs 25.5 g according to the source, which did not weigh it.

## Source

TopoRetarget (CoRL 2026), https://github.com/wuji-technology/toporetarget. License of the data: MIT.

`demo/` holds the converted demonstration.
To build it from the source data, see `tools/convert/toporetarget.py`; `build.yaml` has the settings.
