"""Video of the human demonstration next to the robot, from an h2r-bench rollout. Runs with the Python of h2r-bench.

    MUJOCO_GL=egl python tools/render.py <rollout directory> <output.mp4> [--azimuth 90 --elevation -30]
"""

import argparse
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from h2r_bench.evaluation.recording import Recording
from h2r_bench.evaluation.visualization.video_scene import VideoScene, fit_camera

HIDDEN, SKIN = 4, [.93, .76, .66, 1.]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("output")
    parser.add_argument("--task")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--azimuth", type=float, default=90.)
    parser.add_argument("--elevation", type=float, default=-30.)
    parser.add_argument("--size", type=int, nargs=2, default=(640, 560))
    args = parser.parse_args()
    width, height = args.size
    recording = Recording(args.run, args.task)
    camera = dict(distance=None, lookat=None, azimuth=args.azimuth, elevation=args.elevation)
    off = {"enabled": False}
    human = VideoScene(recording, dict(width=width, height=height, references=dict(
        object=off, robot_hand=off, human_hand=dict(enabled=True, rgba=SKIN))))
    robot = VideoScene(recording, dict(width=width, height=height, references=dict(
        object=off, robot_hand=off, human_hand=off)))

    reference, sides = recording.reference, recording.task["hand_sides"]
    points = [reference[f"{side}_vertices_m"][:, ::20].reshape(-1, 3) for side in sides]
    table = recording.task["environment"]["table"]
    objects = human.reference_points()  # includes the table below the objects, which would only make the view wider
    low = min(p[:, 2].min() for p in points)
    points = np.concatenate([*points, objects[objects[:, 2] > low - .12]])
    for scene, robot_visible in ((human, False), (robot, True)):
        model = scene.model
        fitted = fit_camera(points, camera, width, height, float(model.vis.global_.fovy),
                            float(model.vis.map.znear * model.stat.extent))
        for key in ("lookat", "distance", "elevation", "azimuth"):
            setattr(scene.camera, key, fitted[key])
        bodies = set(recording.task["semantics"]["body_names"])
        for geom in range(model.ngeom):
            name = model.body(model.geom_bodyid[geom]).name
            if name in bodies and (not robot_visible or name.split("_")[0] in {"left", "right"} - set(sides)):
                model.geom_group[geom] = HIDDEN
            elif model.geom(geom).name == "table" and low - table["pos_m"][2] > .2:
                model.geom_group[geom] = HIDDEN  # only a nominal floor
        scene.option.geomgroup[HIDDEN] = 0

    arrays, _, _ = recording.load_seed(args.seed)
    fps = recording.frame_hz
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
               f"{2 * width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", args.output]
    font = ImageFont.load_default(size=22)
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    with mujoco.Renderer(human.model, height, width) as left, mujoco.Renderer(robot.model, height, width) as right:
        for index in range(len(arrays["tick"])):
            parts, _, _ = recording.sample_reference(arrays["time_s"][index])
            demo = {**arrays, **{f"object_{part}_pose": {index: np.r_[pose[0], pose[1]]} for part, pose in parts.items()}}
            image = Image.fromarray(np.hstack([human.render(left, demo, index), robot.render(right, arrays, index)]))
            draw = ImageDraw.Draw(image)
            draw.text((16, 12), "Human demonstration", fill=(110, 110, 110), font=font)
            draw.text((width + 16, 12), "Robot in simulation", fill=(110, 110, 110), font=font)
            process.stdin.write(image.tobytes())
    process.stdin.close()
    raise SystemExit(process.wait())


if __name__ == "__main__":
    main()
