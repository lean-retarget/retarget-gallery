"""How long did a training take, and how accurate was the controller? Runs with the Python of LeanRetarget.

    python tools/results.py <directory of leanretarget run>

LeanRetarget validates the controller every 1000 iterations in the training simulator: 100 runs with small disturbances.
`first_success` is the first validation in which all four success rates are at least 95%, `converged` the one after which
the training stopped by itself; its AUC10 is the one of the controller that was delivered. The minutes count from the start
of `leanretarget run` to the result of that validation.
"""

from datetime import datetime
import json
from pathlib import Path
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import yaml

RATES = ("sr_mean", "sr_max", "sr_obj_mean", "sr_obj_max")


def main():
    run = Path(sys.argv[1])
    start = datetime.fromisoformat(json.loads((run / "pipeline_summary.json").read_text())["created_at_utc"]).timestamp()
    stage = next(run.glob("*/*-rl_train"))
    settings = yaml.safe_load((stage / ".hydra/config.yaml").read_text())["rl_train"]
    rows = [json.loads(line) for line in (stage / "training_logs/validation.jsonl").read_text().splitlines()]
    events = EventAccumulator(str(next((stage / "training_logs").glob("events.*.validation"))))
    events.Reload()
    finished = {event.step: event.wall_time for event in events.Scalars("Validation/sr_mean")}
    good = [row for row in rows if min(row[rate] for rate in RATES) >= settings["early_stopping"]["required_success_rate"]]

    def result(row, auc10):
        return dict(iteration=row["iteration"], minutes=round((finished[row["iteration"]] - start) / 60, 1), auc10=round(auc10, 1))

    stopped = good and good[-1] is rows[-1] and rows[-1]["iteration"] < settings["training"]["max_iterations"]
    print(json.dumps(dict(
        first_success=result(good[0], good[0]["auc10_all"]) if good else None,
        converged=result(rows[-1], max(row["auc10_all"] for row in good)) if stopped else None), indent=1))


if __name__ == "__main__":
    main()
