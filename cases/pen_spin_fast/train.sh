#!/bin/bash
# Fast pen spinning
# Train and evaluate this case, see tools/run.sh. More LeanRetarget settings can follow as key=value.
exec "$(dirname "$0")/../../tools/run.sh" "$(dirname "$0")" start_moving=true "rl_train.task.reference.symmetry_axis=[0,1,0]" "$@"
