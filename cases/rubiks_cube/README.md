# Turning a Rubik's cube

Two hands turn the layers of a Rubik's cube in the air, F' U' U F and then a full turn of D, and put it on the table.

## Sharpa Wave

![The human demonstration and the Sharpa Wave, side by side](preview.webp)

## Wuji Hand 2.2

![The human demonstration and the Wuji Hand 2.2, side by side](preview-wuji.webp)

## About

Settings: the defaults of LeanRetarget, plus `scene_physics.object_joint_couplings={turn_uf:turn_f,turn_df:turn_d,turn_udf:turn_d}`, which keeps the cubies of a layer together.

The first 7.8 s of the example `rubik_cube` of the HandQuery repository, until the hands let go. The repository has four videos and the tracked poses of the 26 cubies; the hands were reconstructed from the videos with its network. In the simulation, the cubies form seven boxes on six hinges, which move as recorded to within 0.1 degrees. Where the tracker snaps a layer into place at the start of the next turn, by up to 12.5 degrees in one frame, the jump is spread over 0.3 s. The inside of the cube is not simulated: nothing blocks a layer while a crossing one is not aligned, but at most 1% of the time both are more than 10 degrees off (12 degrees at most). The mass (75 g), the friction and the damping of the layers are nominal.

Source: [HandQuery (2026)](https://reconworldlab.github.io/handquery), license Apache-2.0. `demo/` holds the converted demonstration; to build it from the source data, see `tools/convert/handquery.py` and `build.yaml`.
