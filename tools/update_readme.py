"""Write the case table of README.md and the README of every case from case.yaml and the videos.

    python tools/update_readme.py            # needs PyYAML
"""

from pathlib import Path

import yaml

GALLERY = Path(__file__).resolve().parents[1]
VIDEOS = {"preview.webp": "Sharpa Wave", "preview-wuji.webp": "Wuji Hand 2.2"}
START, END = "<!-- cases -->", "<!-- /cases -->"


def result(entry, gpu):
    minutes = "–" if entry["minutes"] is None else f"{entry['minutes']:.1f} min ({gpu})"
    return f"{minutes}<br>AUC10 {entry['auc10']:.1f}"


def case_readme(case, info, videos):
    source = info["source"]
    lines = [f"# {info['title']}", "", info["motion"], ""]
    for video, robot in videos.items():
        lines += [f"## {robot}", "", f"![The human demonstration and the {robot}, side by side]({video})", ""]
    lines += ["## About", "", f"Settings: {info.get('settings', 'the defaults of LeanRetarget')}.", ""]
    if info.get("notes"):
        lines += [info["notes"], ""]
    lines += [f"Source: [{source['name']}]({source['url']}), license {source['license']}. `demo/` holds the converted demonstration; "
              f"to build it from the source data, see `{source['converter']}` and `build.yaml`.", ""]
    (case / "README.md").write_text("\n".join(lines))


def main():
    rows = []
    for path in GALLERY.glob("cases/*/case.yaml"):
        info, name = yaml.safe_load(path.read_text()), path.parent.name
        videos = {video: robot for video, robot in VIDEOS.items() if (path.parent / video).exists()}
        case_readme(path.parent, info, videos)
        for position, (video, robot) in enumerate(videos.items()):
            results = info["results"][video]
            rows.append(((info.get("order", 99), name, position),
                         f"| [{info['title']}](cases/{name}/README.md)<br><sub>{info['source']['name']}</sub> | {robot} | "
                         f"![{info['title']} with the {robot}](cases/{name}/{video}) | "
                         f"{result(results['first_success'], results['gpu'])} | {result(results['converged'], results['gpu'])} |"))
    table = ["| Case | Robot | Human and robot | First success | Nearly converged |", "| --- | --- | --- | --- | --- |", *(row for _, row in sorted(rows))]
    readme = GALLERY / "README.md"
    head, rest = readme.read_text().split(START)
    readme.write_text(head + START + "\n" + "\n".join(table) + "\n" + END + rest.split(END)[1])
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
