"""Join cases/<case>/demo with every robot of robots/, as cases/<case>/tasks/<robot>.

Run it with the Python of h2r-bench, for example ../h2r-bench/.venv/bin/python tools/build_tasks.py pen_spin_multi_axis
"""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

GALLERY = Path(__file__).resolve().parents[1]


def main():
    case = GALLERY / "cases" / sys.argv[1]
    for robot in sorted((GALLERY / "robots").iterdir()):
        with tempfile.TemporaryDirectory() as temp:
            subprocess.run([sys.executable, "-m", "h2r_bench.cli", "prepare-task", "--demo", str(case / "demo"), "--robot", str(robot),
                            "--output", f"{temp}/task"], check=True)
            target = case / "tasks" / robot.name
            target.mkdir(parents=True, exist_ok=True)
            for name in ("task.json", "scene.xml", "compiled.json"):  # demo/ and robot/ are added by run.sh
                shutil.copy(f"{temp}/task/{name}", target)


if __name__ == "__main__":
    main()
