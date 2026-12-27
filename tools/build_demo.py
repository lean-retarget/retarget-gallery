"""Build cases/<case>/demo from the source data, following cases/<case>/build.yaml.

Run it with the Python of an h2r-bench checkout that has the `preprocess` extra, for example

    H2R_MANO_ROOT=... H2R_CLIP_ROOT=... ../h2r-bench/.venv/bin/python tools/build_demo.py pen_spin_multi_axis

build.yaml is a sequence profile of h2r-bench (docs/preprocess.md there). Its first default names the reader: a
dataset of h2r-bench, or `clip` for everything else (clip_reader.py). The scene physics are those of suite v0.4.
Nothing in the h2r-bench checkout is changed.
"""

import argparse
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

GALLERY = Path(__file__).resolve().parents[1]
BASE = {"hrdexdb": "set3-v0.1", "dexcanvas": "set3-v0.1"}  # datasets that suite v0.4 does not have


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case")
    parser.add_argument("--work", type=Path, default=GALLERY / "runs/build", help="cache of h2r-bench packages")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides")
    args = parser.parse_args()
    import h2r_bench.config
    import h2r_bench.preprocess.datasets as datasets

    sys.path.insert(0, str(Path(__file__).parent))
    import clip_reader

    sys.modules["h2r_bench.preprocess.clip"] = clip_reader
    datasets.NAMES += ("clip",)
    case = GALLERY / "cases" / args.case
    text = (case / "build.yaml").read_text()
    dataset = re.search(r"^\s*-\s*/(\w+)/\w+_defaults@_global_", text, re.M).group(1)
    suites = h2r_bench.config.suites_directory()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp) / "gallery"
        base = suites / BASE.get(dataset, "v0.4")
        shutil.copytree(base / "physics", root / "physics")
        (root / "preprocess" / dataset / "sequences").mkdir(parents=True)
        for path in (base / "preprocess").glob("*.yaml"):
            shutil.copy(path, root / "preprocess")
        defaults = GALLERY / "tools/clip_defaults.yaml" if dataset == "clip" else \
            base / "preprocess" / dataset / f"{dataset}_defaults.yaml"
        shutil.copy(defaults, root / "preprocess" / dataset)
        shutil.copy(case / "build.yaml", root / "preprocess" / dataset / "sequences" / f"{args.case}.yaml")
        (root / "preprocess" / dataset / "sequences.yaml").write_text(f"included: ['{args.case}']\n")
        h2r_bench.config.suites_directory = lambda: Path(temp)
        from h2r_bench.preprocess.config import profile_config
        from h2r_bench.preprocess.pipeline import preprocess_human_demo
        from omegaconf import OmegaConf

        overrides = [f"output_root={args.work}", f"collision_cache={args.work / 'collision'}", *args.overrides]
        config = profile_config("gallery", dataset, args.case, overrides)
        built = preprocess_human_demo(OmegaConf.to_container(config, resolve=True))
    from h2r_io.files import read_json

    readiness = read_json(built / "readiness.json")
    print("ready:", readiness["ready"], *readiness["reasons"], *readiness["warnings"], file=sys.stderr)
    if not readiness["ready"]:
        sys.exit(1)
    target = case / "demo"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(built, target)
    print(os.path.relpath(target))


if __name__ == "__main__":
    main()
