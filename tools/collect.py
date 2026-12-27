"""Write <run>/results.json: the h2r-bench scores of a finished run and the time of its training."""

import json
from pathlib import Path
import sys

METRICS = {"sr_mean": "mean_success_rate_pct", "sr_max": "max_success_rate_pct",
           "sr_obj_mean": "object_mean_success_rate_pct", "sr_obj_max": "success_rate_pct",
           "auc10": "add_auc_10_all_pct", "object_position_cm": "object_position_error_cm",
           "object_orientation_deg": "object_orientation_error_deg"}


def main():
    out, batch = Path(sys.argv[1]), Path(sys.argv[2])
    summary = json.loads(sorted(batch.glob("reports/*/summary.json"))[-1].read_text())
    group = summary["groups"][0]
    value = lambda key: group["metrics"].get(key, {}).get("mean")  # noqa: E731
    validation = next(out.glob("train/*/*-rl_train/training_logs/validation.jsonl")).read_text().splitlines()
    result = {
        "robot": group["robot_name"], "task_id": json.loads((out / "task/task.json").read_text())["task_id"],
        "training_seed": group["training_seed"], "seeds": group["n_expected"], "successful": group["n_success"],
        **{name: None if value(key) is None else round(value(key), 2) for name, key in METRICS.items()},
        "motion_s": round(group["sequences"][0]["resources"]["human_s"], 2),
        "iterations": json.loads(validation[-1])["iteration"], "controller_iteration": group["iteration"],
        "pipeline_minutes": round(int((out / "train_seconds.txt").read_text()) / 60, 1),
    }
    (out / "results.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
