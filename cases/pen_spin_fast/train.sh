#!/bin/bash
# Fast pen spinning
# Train and evaluate this case, see tools/run.sh. More LeanRetarget settings can follow as key=value.
exec "$(dirname "$0")/../../tools/run.sh" "$(dirname "$0")" initial_velocity=demo "rl_train.task.reference.ignore_object_axis_rotation_error={enabled:true,axis:[0,1,0]}" "$@"
