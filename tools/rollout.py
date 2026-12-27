"""Run the trained controller once through the task and save its motion, for render.py. Runs with the Python of LeanRetarget.

    CUDA_VISIBLE_DEVICES=0 python tools/rollout.py <directory of leanretarget run> <rollout.npz>

This is a validation of the training (the same simulator and physics rate) with the controller that was delivered, but
without the small disturbances of the objects.
"""

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import yaml

from leanretarget.physics_retarget.tracking.backend.device import configure_process_device
from leanretarget.physics_retarget.tracking.task_spec import load_task_program
from leanretarget.physics_retarget.tracking.training.early_stopping import RATES, Candidate, EarlyStopping
from leanretarget.physics_retarget.tracking.training.validation import Validation


def main():
    stage = next(Path(sys.argv[1]).resolve().glob("*/*-rl_train"))
    logs = stage / "training_logs"
    options = EarlyStopping(**yaml.safe_load((stage / ".hydra/config.yaml").read_text())["rl_train"]["early_stopping"])
    rows = (logs / "validation.jsonl").read_text().splitlines()
    delivered = options.choose([Candidate.from_row(json.loads(row)) for row in rows])
    configure_process_device("mjwarp", "cuda:0")
    validation = Validation(load_task_program(logs / "deployment/task_spec.json"), logs, "cuda:0",
                            {"logger": "none", "max_iterations": 0, "resume_checkpoint": None},
                            replace(options, disturbance=None, num_rollouts=1))
    states, score = [], validation.metrics.score
    validation.metrics.score = lambda state: (states.append(state), score(state))[1]  # keep what is scored
    try:
        flags, auc10, _ = validation.evaluate(Path(delivered.checkpoint))
    finally:
        validation.close()
    np.savez_compressed(sys.argv[2], **states[0])
    print(f"iteration {delivered.iteration}: AUC10 {auc10[0]:.1f},", dict(zip(RATES, flags[0])))


if __name__ == "__main__":
    main()
