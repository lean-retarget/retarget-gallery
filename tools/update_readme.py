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
    return [json.loads(path.read_text()) for path in sorted(case.glob("results*.json"))]


def case_readme(case, info, runs):
    source = info["source"]
    lines = [f"# {info['title']}", "", info["motion"], ""]
    if (case / "preview.webp").exists():
        lines += ["![The human demonstration and the robot, side by side](preview.webp)", ""]
    lines += ["## Results", "", "| Robot | Successful runs | SR-Mean | SR-Max | AUC10 | Object error | Training |",
              "| --- | --- | ---: | ---: | ---: | --- | --- |"]
    for run in runs:
        lines.append(
            f"| {ROBOTS[run['robot']]} | {run['successful']} of {run['seeds']} | {number(run['sr_mean'], 0)} | "
            f"{number(run['sr_max'], 0)} | {number(run['auc10'])} | {number(run['object_position_cm'], 2)} cm, "
            f"{number(run['object_orientation_deg'])}° | {run['iterations']} iterations, {run['pipeline_minutes']:.0f} min |")
    lines += ["", f"Settings: {info.get('settings', 'the defaults of LeanRetarget')}. One training with seed 42 per row.", ""]
    if info.get("notes"):
        lines += [info["notes"], ""]
    lines += ["## Source", "", f"{source['name']}, {source['url']}. License of the data: {source['license']}.", ""]
    lines += ["`demo/` holds the converted demonstration." if (case / "demo").exists() else
              "The license does not allow redistribution, so `demo/` is not included.",
              f"To build it from the source data, see `{source['converter']}`; `build.yaml` has the settings.", ""]
    (case / "README.md").write_text("\n".join(lines))


def main():
    rows, order = [], {}
    for path in GALLERY.glob("cases/*/case.yaml"):
        info, runs = yaml.safe_load(path.read_text()), results(path.parent)
        if not runs:
            continue
        case_readme(path.parent, info, runs)
        order[path.parent] = (info.get("order", 99), path.parent.name)
        name, main_run = path.parent.name, runs[0]
        robots = ", ".join(ROBOTS[r["robot"]] for r in runs)
        rows.append((order[path.parent], f"| [{info['title']}](cases/{name}/README.md)<br><sub>{info['source']['name']}</sub> | "
                     f"![{info['title']}](cases/{name}/preview.webp) | {robots} | "
                     + "<br>".join(f"{r['successful']}/{r['seeds']}" for r in runs) + " | "
                     + "<br>".join(number(r["auc10"]) for r in runs) + " | "
                     + "<br>".join(f"{r['pipeline_minutes']:.0f} min" for r in runs) + " |"))
        del main_run
    table = ["| Case | Human and robot | Robot | Successful runs | AUC10 | Pipeline time |", "| --- | --- | --- | ---: | ---: | ---: |"]
    table += [row for _, row in sorted(rows)]
    readme = GALLERY / "README.md"
    text = readme.read_text()
    head, rest = text.split(START)
    readme.write_text(head + START + "\n" + "\n".join(table) + "\n" + END + rest.split(END)[1])
    print(len(rows), "cases")


if __name__ == "__main__":
    main()
