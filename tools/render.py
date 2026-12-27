"""Video of the human demonstration next to the robot, from an h2r-bench rollout. Runs with the Python of h2r-bench.

    MUJOCO_GL=egl python tools/render.py <rollout directory> <output.mp4> [--azimuth 90 --elevation -30]
"""

import argparse
from fnmatch import fnmatch
import subprocess
import tempfile

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from h2r_bench.evaluation.recording import Recording
from h2r_bench.evaluation.visualization.video_scene import VideoScene, fit_camera

HIDDEN, SKIN = 4, [.93, .76, .66, 1.]


def pen_path(vertices, poses):
    """Position of the writing end of a long object in every frame, and where it touches the surface below."""
    axis = np.argmax(np.ptp(vertices, axis=0))
    ends = [vertices[np.abs(vertices[:, axis] - limit) < .002].mean(0) for limit in (vertices[:, axis].min(), vertices[:, axis].max())]
    turn = Rotation.from_quat(poses[:, 3:], scalar_first=True)
    tip = min((turn.apply(np.tile(end, (len(poses), 1))) + poses[:, :3] for end in ends), key=lambda p: np.median(p[:, 2]))
    height = np.percentile(tip[:, 2], 10)
    return np.c_[tip[:, :2], np.full(len(tip), height)], tip[:, 2] < height + .004


def draw_ink(scene, path, down, state):
    """Add the strokes until state["index"] to every rendered frame."""
    append = scene.overlays.append

    def with_ink(target):
        append(target)
        for i in range(1, state["index"] + 1):
            if down[i] and down[i - 1] and target.ngeom < target.maxgeom:
                geom = target.geoms[target.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), np.array([.05, .05, .2, 1], np.float32))
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, .0009, path[i - 1], path[i])
                target.ngeom += 1

    scene.overlays.append = with_ink


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("output")
    parser.add_argument("--task")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--azimuth", type=float, default=90.)
    parser.add_argument("--elevation", type=float, default=-30.)
    parser.add_argument("--zoom", type=float, default=1.)
    parser.add_argument("--colors", nargs="*", default=[], metavar="PART=RRGGBB", help="for objects without a texture; PART may hold *")
    parser.add_argument("--ink", metavar="PART", help="show what this pen writes")
    parser.add_argument("--size", type=int, nargs=2, default=(640, 560))
    args = parser.parse_args()
    width, height = args.size
    recording = Recording(args.run, args.task)
    camera = dict(distance=None, lookat=None, azimuth=args.azimuth, elevation=args.elevation)
    off, textures = {"enabled": False}, tempfile.TemporaryDirectory()  # copies of the objects' textures
    human = VideoScene(recording, dict(width=width, height=height, references=dict(
        object=off, robot_hand=off, human_hand=dict(enabled=True, rgba=SKIN))), f"{textures.name}/human")
    robot = VideoScene(recording, dict(width=width, height=height, references=dict(
        object=off, robot_hand=off, human_hand=off)), f"{textures.name}/robot")

    reference, sides = recording.reference, recording.task["hand_sides"]
    # Frame the objects and the hands while they are near an object, without the approach from far away.
    parts = reference["part_pos_m"]
    points = [reference[f"{side}_vertices_m"][:, ::20] for side in sides]
    near = [np.linalg.norm(p.mean(1)[:, None] - parts, axis=-1).min(1) < .22 for p in points]
    points = [p[n].reshape(-1, 3) for p, n in zip(points, near) if n.any()]
    table = recording.task["environment"]["table"]
    top = table["pos_m"][2] + table["size_m"][2] / 2
    objects = human.reference_points()
    low = min(p[:, 2].min() for p in points)
    points = np.concatenate([*points, objects[objects[:, 2] > top + .001]])  # without the corners of the table
    for scene, robot_visible in ((human, False), (robot, True)):
        model = scene.model
        fitted = fit_camera(points, camera, width, height, float(model.vis.global_.fovy),
                            float(model.vis.map.znear * model.stat.extent))
        for key in ("lookat", "distance", "elevation", "azimuth"):
            setattr(scene.camera, key, fitted[key])
        scene.camera.distance /= args.zoom
        bodies = set(recording.task["semantics"]["body_names"])
        for geom in range(model.ngeom):
            name = model.body(model.geom_bodyid[geom]).name
            if name in bodies:  # black gloves would be a silhouette
                material = model.geom_matid[geom]
                color = model.geom_rgba[geom] if material < 0 else model.mat_rgba[material]
                if color[:3].max() < .25:
                    color[:3] = [.38, .41, .46]
            if name in bodies and (not robot_visible or name.split("_")[0] in {"left", "right"} - set(sides)):
                model.geom_group[geom] = HIDDEN
            elif model.geom(geom).name == "table" and low - table["pos_m"][2] > .2:
                model.geom_group[geom] = HIDDEN  # only a nominal floor
        scene.option.geomgroup[HIDDEN] = 0
        for geom, part in scene.object_geoms.items():
            for pattern, color in (item.split("=") for item in args.colors):
                if fnmatch(part, pattern):
                    model.geom_matid[geom] = -1
                    model.geom_rgba[geom] = [*(int(color[i:i + 2], 16) / 255 for i in (0, 2, 4)), 1]

    arrays, _, _ = recording.load_seed(args.seed)
    fps = recording.frame_hz
    state = {"index": 0}
    if args.ink:
        mesh = next(robot.model.geom_dataid[g] for g, part in robot.object_geoms.items() if part == args.ink)
        geom = next(g for g, part in robot.object_geoms.items() if part == args.ink)
        first, number = robot.model.mesh_vertadr[mesh], robot.model.mesh_vertnum[mesh]
        vertices = Rotation.from_quat(robot.model.geom_quat[geom], scalar_first=True).apply(
            robot.model.mesh_vert[first:first + number]) + robot.model.geom_pos[geom]
        sampled = [recording.sample_reference(t)[0][args.ink] for t in arrays["time_s"]]
        draw_ink(human, *pen_path(vertices, np.array([np.r_[p, q] for p, q in sampled])), state)
        draw_ink(robot, *pen_path(vertices, np.asarray(arrays[f"object_{args.ink}_pose"])), state)
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
               f"{2 * width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", args.output]
    font = ImageFont.load_default(size=22)
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    with mujoco.Renderer(human.model, height, width) as left, mujoco.Renderer(robot.model, height, width) as right:
        for index in range(len(arrays["tick"])):
            parts, _, _ = recording.sample_reference(arrays["time_s"][index])
            state["index"] = index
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
