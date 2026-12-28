#!/bin/bash
# Turning a Rubik's cube
# Train and evaluate this case, see tools/run.sh. More LeanRetarget settings can follow as key=value.
# Three hinges of the cube follow the turn of a layer, see tools/convert/handquery.py.
exec "$(dirname "$0")/../../tools/run.sh" "$(dirname "$0")" "+scene_physics.object_joint_couplings={turn_uf:turn_f,turn_df:turn_d,turn_udf:turn_d}" "$@"
