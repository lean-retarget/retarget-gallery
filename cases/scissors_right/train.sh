#!/bin/bash
# Cutting with scissors
# Train and evaluate this case, see tools/run.sh. More LeanRetarget settings can follow as key=value.
# The little finger stays outside the handle, see README.md.
weights=kinematic.method.objective.geometry.node_weighting.manual_weights
exec "$(dirname "$0")/../../tools/run.sh" "$(dirname "$0")" "$weights.pinky_tip=0.1" "$weights.index_tip=4" "$@"
