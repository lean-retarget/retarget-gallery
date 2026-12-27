"""Write the case tables of README.md and cases/README files from case.yaml and results*.json.

    python tools/update_readme.py            # needs PyYAML
"""

import json
from pathlib import Path

import yaml

GALLERY = Path(__file__).resolve().parents[1]
ROBOTS = {"vw_free_sharpa_wave": "Sharpa Wave", "vw_free_wuji_hand2_2": "Wuji Hand 2.2"}
START, END = "<!-- cases -->", "<!-- /cases -->"


def number(value, digits=1):
    return "–" if value is None else f"{value:.{digits}f}"


def results(case):
    return [json.loads(path.read_text()) for path in sorted(case.glob("results*.json"), key=lambda p: len(p.name))]


def by_robot(runs):
    """Runs of the same robot together, in the order of their first run; several training seeds make several runs."""
    groups = {}
    for run in runs:
        groups.setdefault(run["robot"], []).append(run)
    return groups


def case_readme(case, info, runs):
    source = info["source"]
    lines = [f"# {info['title']}", "", info["motion"], ""]
    if (case / "preview.webp").exists():
        lines += ["![The human demonstration and the robot, side by side](preview.webp)", ""]
    if (case / "preview-wuji.webp").exists():
        lines += ["The same demonstration with the Wuji hand:", "", "![The same with the Wuji hand](preview-wuji.webp)", ""]
    lines += ["## Results", "", "| Robot | Training seed | Successful runs | SR-Mean | SR-Max | AUC10 | Object error | Training |",
              "| --- | ---: | --- | ---: | ---: | ---: | --- | --- |"]
    for run in sorted(runs, key=lambda r: (list(by_robot(runs)).index(r["robot"]), r.get("training_seed", 42) != 42, r.get("training_seed", 42))):
        error = "–" if run["object_position_cm"] is None else \
            f"{number(run['object_position_cm'], 2)} cm, {number(run['object_orientation_deg'])}°"
        lines.append(
            f"| {ROBOTS[run['robot']]} | {run.get('training_seed', 42)} | {run['successful']} of {run['seeds']} | {number(run['sr_mean'], 0)} | "
            f"{number(run['sr_max'], 0)} | {number(run['auc10'])} | {error} | {run['iterations']} iterations, {run['pipeline_minutes']:.0f} min |")
    lines += ["", f"Settings: {info.get('settings', 'the defaults of LeanRetarget')}.", ""]
    if info.get("notes"):
        lines += [info["notes"], ""]
    lines += ["## Source", "", f"{source['name']}, {source['url']}. License of the data: {source['license']}.", ""]
    lines += ["`demo/` holds the converted demonstration." if (case / "demo").exists() else
              "The license does not allow redistribution, so `demo/` is not included.",
              f"To build it from the source data, see `{source['converter']}`; `build.yaml` has the settings.", ""]
    (case / "README.md").write_text("\n".join(lines))


def main():
    rows = []
    for path in GALLERY.glob("cases/*/case.yaml"):
        info, runs = yaml.safe_load(path.read_text()), results(path.parent)
        if not runs:
            continue
        case_readme(path.parent, info, runs)
        name = path.parent.name
        groups = by_robot(runs)
        cell = lambda text: "<br>".join(text(group) for group in groups.values())  # noqa: E731
        mean = lambda group, key: sum(run[key] for run in group) / len(group)  # noqa: E731
        rows.append(((info.get("order", 99), name), f"| [{info['title']}](cases/{name}/README.md)<br><sub>{info['source']['name']}</sub> | "
                     f"![{info['title']}](cases/{name}/preview.webp) | {'<br>'.join(ROBOTS[robot] for robot in groups)} | "
                     + cell(lambda g: f"{sum(r['successful'] for r in g)}/{sum(r['seeds'] for r in g)}"
                            + (f" ({len(g)} trainings)" if len(g) > 1 else "")) + " | "
                     + cell(lambda g: number(mean(g, "auc10"))) + " | " + cell(lambda g: f"{mean(g, 'pipeline_minutes'):.0f} min") + " |"))
    table = ["| Case | Human and robot | Robot | Successful runs | AUC10 | Pipeline time |", "| --- | --- | --- | ---: | ---: | ---: |"]
    table += [row for _, row in sorted(rows)]
    readme = GALLERY / "README.md"
    text = readme.read_text()
    head, rest = text.split(START)
    readme.write_text(head + START + "\n" + "\n".join(table) + "\n" + END + rest.split(END)[1])
    print(len(rows), "cases")


if __name__ == "__main__":
    main()
