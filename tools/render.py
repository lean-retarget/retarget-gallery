"""Video of the human demonstration next to the robot in the simulation. Runs with the Python of LeanRetarget.

    BLENDER=<blender 4.5> MUJOCO_GL=egl python tools/render.py <rollout.npz of rollout.py> <task> <output.mp4> --looks pen=marker

The videos of the gallery are ray traced by Blender, in the studio of lean-retarget.github.io and with the objects painted by
looks.py; <output>.webp is the one for the README. It takes about a second per picture on a GPU (CUDA_VISIBLE_DEVICES), and the
pictures stay in <output>.frames, so that a render that was stopped goes on where it was, unless something changed. Without BLENDER, MuJoCo draws a quick
video with plain colours.
"""

import argparse
from fnmatch import fnmatch
from itertools import product
import json
import os
from pathlib import Path
import shutil
import subprocess

from h2r_io import load_task
from h2r_io.robot import joint_layout
import mujoco
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

import cube
from looks import LOOKS, rgb

FPS, HIDDEN, SKIN = 30, 5, [.93, .76, .66, 1]
WEBP_WIDTH, WEBP_QUALITY = 1000, 70
CUBE = "rubiks_cube"  # the look of cube.py
PADS = ("elastomer", "thumb_elastomer")  # soft fingertips of the Sharpa hand


class Scene:
    """The scene of the task with the robot, or with the human hands instead of it."""

    def __init__(self, task, width, height, looks, human):
        self.hands = {}  # side: vertices of every frame, faces
        spec = mujoco.MjSpec.from_file(str(task.scene_xml))
        spec.add_texture(name="background", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                         width=32, height=192, rgb1=[1, 1, 1], rgb2=[1, 1, 1])
        light = spec.visual.headlight
        light.ambient, light.diffuse, light.specular = [.45] * 3, [.6] * 3, [.15] * 3
        spec.visual.quality.offsamples, spec.visual.map.shadowclip = 4, 4.
        for direction, diffuse, shadow in (([-.4, -.6, -1], .65, True), ([.5, .3, -1], .25, False)):
            spec.worldbody.add_light(dir=direction, diffuse=[diffuse] * 3, specular=[0] * 3, castshadow=shadow,
                                     type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
        for part, body in task.object_binding["parts"].items():
            if look_of(part, looks) == CUBE:
                self.add_cubies(spec, body)
        plain = spec.compile()
        spec.stat.extent, spec.stat.center = plain.stat.extent, plain.stat.center  # as without the human hands
        for side in task.hand_sides if human else ():
            hand = task.demo.hands[side]
            spec.add_mesh(name=f"human_{side}", uservert=hand.vertices_m[0].ravel(), userface=hand.faces.astype(np.int32).ravel(),
                          inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL, smoothnormal=True)
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"human_{side}", rgba=SKIN, contype=0, conaffinity=0)
            self.hands[side] = hand.vertices_m, hand.faces
        self.model = model = spec.compile()
        self.data = mujoco.MjData(model)
        model.vis.global_.offwidth, model.vis.global_.offheight = width, height
        binding, layout = task.object_binding, joint_layout(task.robot.semantics)
        self.object_bodies = {model.body(body).id: part for part, body in binding["parts"].items()}
        address = lambda joint, width: model.joint(joint).qposadr[0] + np.arange(width)  # noqa: E731
        self.robot_q = np.concatenate([address(name, q.stop - q.start) for name, (q, _) in layout.items()])
        self.roots = [address(root["joint"], 7) for root in binding["roots"].values()]
        self.joints = [address(joint, 1)[0] for joint in binding["joints"].values()]
        robot = set(task.robot.semantics["body_names"])
        idle = {"left", "right"} - set(task.hand_sides)
        self.robot_bodies = {model.body(name).id for name in robot if name.split("_")[0] not in idle}
        for geom in range(model.ngeom):
            body, material = model.body(model.geom_bodyid[geom]).name, model.geom_matid[geom]
            if model.geom(geom).name == "table":
                model.geom_matid[geom], model.geom_rgba[geom] = -1, [.75, .77, .8, 1]
            elif model.geom_contype[geom] or model.geom_conaffinity[geom]:
                model.geom_group[geom] = HIDDEN  # collision shapes
            elif body in robot:
                color = model.geom_rgba[geom] if material < 0 else model.mat_rgba[material]
                if np.ptp(color[:3]) < .15:  # grey for all shells; a black hand would be a silhouette
                    color[:3] = [.38, .41, .46] if color[:3].max() < .25 else [.72, .74, .77]
                if human or body.split("_")[0] in idle:
                    model.geom_group[geom] = HIDDEN
            elif part := self.object_bodies.get(model.geom_bodyid[geom]):
                if (name := look_of(part, looks)) and name != CUBE:
                    model.geom_matid[geom], model.geom_rgba[geom] = -1, [*rgb(LOOKS[name]().main), 1]
        self.looks, self.wuji = looks, "wuji" in task.robot.path.name or any("wuji" in str(path) for path in task.robot.path.glob("assets/*"))
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:], self.option.geomgroup[HIDDEN], self.option.sitegroup[:] = 1, 0, 0
        self.renderer = mujoco.Renderer(model, height, width)

    @staticmethod
    def add_cubies(spec, name):
        """Cubies and stickers instead of the box that the simulation uses for this part of a Rubik's cube."""
        body = spec.body(name)
        box = next(geom for geom in body.geoms if not geom.contype and not geom.conaffinity)
        box.group = HIDDEN
        file = Path(spec.modelfiledir) / spec.meshdir / spec.mesh(box.meshname).file
        for index, (colour, vertices, faces) in enumerate(cube.pieces(np.asarray(trimesh.load(file, process=False).vertices))):
            spec.add_mesh(name=f"{name}_cubies_{index}", uservert=vertices.ravel(), userface=faces.astype(np.int32).ravel())
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_cubies_{index}", rgba=[*rgb(colour), 1], contype=0,
                          conaffinity=0, mass=0, group=2)

    def pose(self, roots, joints, robot_q=None):
        for address, root in zip(self.roots, roots, strict=True):
            self.data.qpos[address] = root
        self.data.qpos[self.joints] = joints
        if robot_q is not None:
            self.data.qpos[self.robot_q] = robot_q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def pose_hands(self, frame):
        self.renderer._gl_context.make_current()  # there are two renderers
        for side, (vertices, faces) in self.hands.items():
            mesh, model = self.model.mesh(f"human_{side}").id, self.model
            points = Rotation.from_quat(model.mesh_quat[mesh], scalar_first=True).inv().apply(vertices[frame] - model.mesh_pos[mesh])
            corners = points[faces]
            flat = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            normals = np.zeros_like(points)
            np.add.at(normals, faces.ravel(), np.repeat(flat, 3, axis=0))
            first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            model.mesh_vert[first:first + count] = points
            start, first_face = model.mesh_normaladr[mesh], model.mesh_faceadr[mesh]
            columns = model.mesh_facenormal[first_face:first_face + len(faces)]
            model.mesh_normal[start + columns.ravel()] = (normals / np.linalg.norm(normals, axis=1, keepdims=True))[faces.ravel()]
            mujoco.mjr_uploadMesh(model, self.renderer._mjr_context, mesh)

    def corners(self, bodies):
        """Corners of the boxes around the visible shapes of these bodies, in the current pose."""
        geoms = [g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in bodies and self.model.geom_group[g] != HIDDEN]
        corners = np.array(list(product((-1, 1), repeat=3)))
        return np.concatenate([(self.model.geom_aabb[g, :3] + corners * self.model.geom_aabb[g, 3:]) @ self.data.geom_xmat[g].reshape(3, 3).T
                               + self.data.geom_xpos[g] for g in geoms])

    def actors(self):
        """Every visible shape for Blender: its body, its material, and its mesh in the frame of the body."""
        model, table = self.model, self.model.geom("table").id
        for g in range(model.ngeom):
            body, mesh = model.geom_bodyid[g], model.geom_dataid[g]
            if model.geom_group[g] == HIDDEN or g == table or body == 0:  # the human hands are in the world body
                continue
            if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                raise ValueError(f"A visible shape without a mesh: {model.geom(g).name or g}")
            points = model.mesh_vert[model.mesh_vertadr[mesh]:][:model.mesh_vertnum[mesh]]
            faces = model.mesh_face[model.mesh_faceadr[mesh]:][:model.mesh_facenum[mesh]]
            points, same = np.unique(points, axis=0, return_inverse=True)  # joins the seams of a texture, which would show as edges
            points, faces = Rotation.from_quat(model.geom_quat[g], scalar_first=True).apply(points) + model.geom_pos[g], same.reshape(-1)[faces]
            look, pad = look_of(self.object_bodies.get(body, ""), self.looks), model.mesh(mesh).name in PADS
            if self.wuji and body not in self.object_bodies:
                name = model.mesh(mesh).name
                look = None if "nail_cap" in name else f"wuji_glove_{name.split('_')[0]}" if "wrist" in name else "wuji_glove"
            color = model.geom_rgba[g] if model.geom_matid[g] < 0 else model.mat_rgba[model.geom_matid[g]]
            if look == CUBE:  # its colours are the ones of the shapes, deeper for the pale view of Blender
                look, color = None, color ** 1.45
            finish = dict(roughness=.52, metallic=0.) if body in self.object_bodies else dict(roughness=.58, metallic=0.) if pad else dict(
                roughness=.34, metallic=.45)
            if self.wuji and not look and body not in self.object_bodies:
                color, finish = np.array([.822, .834, .851]), dict(roughness=.3, metallic=1.)  # the silver nails
            material = dict(look=look) if look else dict(color=np.round(color[:3], 4).tolist(), **finish)
            yield body, dict(name=f"{model.body(body).name} {g}", material=material), points.astype(np.float32), faces.astype(np.int32)

    def image(self, camera):
        self.renderer.update_scene(self.data, camera, self.option)
        return self.renderer.render()


def look_of(part, looks):
    """The last of the PART=LOOK that fits; PART may hold *."""
    return next((look for pattern, look in reversed([item.split("=") for item in looks]) if part and fnmatch(part, pattern)), None)


def close_wrist(vertices, faces):
    """The MANO hand is open at the wrist: close it with a fan around a point in the middle."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, first, count = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    rim = edges[first[count == 1]]
    if not len(rim):
        return vertices, faces
    middle = vertices[:, np.unique(rim)].mean(axis=1, keepdims=True)
    fan = np.column_stack([rim[:, 1], rim[:, 0], np.full(len(rim), vertices.shape[1])])
    return np.concatenate([vertices, middle], axis=1), np.concatenate([faces, fan])


def store(path, arrays):
    """Write the arrays, unless the file has them already. True if it had."""
    if path.exists():
        with np.load(path) as old:
            if set(old.files) == set(arrays) and all(np.array_equal(old[key], values) for key, values in arrays.items()):
                return True
    np.savez(path, **arrays)
    return False


def trace(blender, folder, scenes, poses, hand_frames, camera, table_visible):
    """Render both halves of every frame with Blender. poses: for each half the poses of the task in every frame of the video."""
    folder.mkdir(parents=True, exist_ok=True)
    looks, same, data = {}, {}, dict(looks={}, hands=list(scenes["human"].hands), frames=list(range(len(hand_frames))), lowest=np.inf)
    for half, scene in scenes.items():
        actors = list(scene.actors())
        bodies, arrays = [actor[0] for actor in actors], {}
        placed = np.empty((len(hand_frames), len(actors), 3, 4), dtype=np.float32)
        for frame, pose in enumerate(poses[half]):
            scene.pose(*pose)
            placed[frame, :, :, :3] = scene.data.xmat[bodies].reshape(-1, 3, 3)
            placed[frame, :, :, 3] = scene.data.xpos[bodies]
        for index, (_, _, points, faces) in enumerate(actors):
            arrays |= {f"vertices_{index}": points, f"faces_{index}": faces}
            corners = np.array(list(product(*zip(points.min(0), points.max(0)))))
            data["lowest"] = min(data["lowest"], float((placed[:, index, 2, :3] @ corners.T + placed[:, index, 2, 3:]).min()))
        for side, (vertices, faces) in scene.hands.items():
            vertices, faces = close_wrist(vertices[hand_frames], faces)
            arrays |= {f"hand_{side}_vertices": vertices.astype(np.float32), f"hand_{side}_faces": faces.astype(np.int32)}
            data["lowest"] = min(data["lowest"], float(vertices[..., 2].min()))
        data[half] = [actor for _, actor, _, _ in actors]
        looks |= {actor["material"]["look"]: None for actor in data[half] if "look" in actor["material"]}
        same[half] = store(folder / f"{half}.npz", dict(poses=placed, **arrays))
    for name in looks:  # the AgX view makes colours paler, the exponent makes up for it
        look = LOOKS[name]()
        noise = dict(look.extra.get("noise", {}))
        color = np.where(look.color <= .04045, look.color / 12.92, ((look.color + .055) / 1.055) ** 2.4)
        maps = dict(color=color ** 1.45, roughness=look.roughness,
                    metallic=look.metallic, height=look.height, **({"off": noise.pop("off")} if noise else {}))
        same[name] = store(folder / f"look_{name}.npz", {key: values.astype(np.float32) for key, values in maps.items()})
        data["looks"][name] = dict(mapping=look.mapping, extra=look.extra | ({"noise": noise} if noise else {}))
    human = scenes["human"]
    table, data["size"] = human.model.geom("table").id, [human.renderer.width, human.renderer.height]
    data["table"] = dict(pos=human.data.geom_xpos[table].tolist(), half=human.model.geom_size[table].tolist()) if table_visible else None
    data["camera"] = dict(lookat=camera.lookat.tolist(), distance=camera.distance, azimuth=camera.azimuth, elevation=camera.elevation,
                          fovy=float(human.model.vis.global_.fovy))
    scene_file = folder / "scene.json"
    before, data = json.loads(scene_file.read_text()) if scene_file.exists() else None, json.loads(json.dumps(data))
    for half in scenes:
        used = {actor["material"]["look"] for actor in data[half] if "look" in actor["material"]}
        shown = lambda scene: [scene[key] for key in (half, "hands", "frames", "lowest", "size", "table", "camera")] + [  # noqa: E731
            scene["looks"].get(name) for name in sorted(used)]
        if before is None or shown(before) != shown(data) or not all(same[key] for key in {half} | used):
            shutil.rmtree(folder / half, ignore_errors=True)  # the pictures of another scene
    scene_file.write_text(json.dumps(data))
    script = Path(__file__).with_name("blender_scene.py")
    running = []
    for half in scenes:
        with open(folder / f"{half}.log", "w") as log:
            running.append(subprocess.Popen([blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(script), "--",
                                             str(folder), half], stdout=log, stderr=subprocess.STDOUT))
    if any([process.wait() for process in running]):
        raise SystemExit(f"Blender failed, see the logs in {folder}")


def fit_camera(points, azimuth, elevation, zoom, aspect, fovy):
    """A camera with this direction that sees all points with a margin of 10%."""
    a, e = np.radians([azimuth, elevation])
    basis = np.array([[np.sin(a), -np.cos(a), 0], [-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)],
                      [np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]])
    x, y, z = basis @ points.T
    vertical = np.tan(np.radians(fovy) / 2) * .8
    horizontal = vertical * aspect
    left, right = (x - horizontal * z).max(), (x + horizontal * z).min()
    lower, upper = (y - vertical * z).max(), (y + vertical * z).min()
    eye = min((right - left) / (2 * horizontal), (upper - lower) / (2 * vertical))
    camera, depth = mujoco.MjvCamera(), (z.min() + z.max()) / 2
    camera.lookat = np.array([(left + right) / 2, (lower + upper) / 2, depth]) @ basis
    camera.azimuth, camera.elevation, camera.distance = azimuth, elevation, (depth - eye) / zoom
    return camera


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rollout")
    parser.add_argument("task")
    parser.add_argument("output")
    parser.add_argument("--azimuth", type=float, default=90.)
    parser.add_argument("--elevation", type=float, default=-30.)
    parser.add_argument("--zoom", type=float, default=1.)
    parser.add_argument("--looks", nargs="*", default=[], metavar="PART=LOOK", help="names of looks.py; PART may hold *")
    parser.add_argument("--size", type=int, nargs=2, help="of each half (default 960 840 with Blender, 640 560 without)")
    parser.add_argument("--only", type=int, nargs="*", help="only these frames, as one PNG file each instead of a video")
    args = parser.parse_args()
    blender = os.environ.get("BLENDER")
    width, height = args.size or ((960, 840) if blender else (640, 560))
    task = load_task(args.task)
    states, demo = dict(np.load(args.rollout)), task.demo
    human, robot = (Scene(task, width, height, args.looks, human) for human in (True, False))
    objects = list(demo.objects.values())
    parts = [demo.part_pose(item.root_part) for item in objects if item.root_joint]
    angles = [joint.position_rad for item in objects for joint in item.joints]
    demo_pose = lambda i: ([np.r_[p[i], q[i]] for p, q in parts], [angle[i] for angle in angles])  # noqa: E731

    # Frame the objects, and the hands of both while they are near an object, without the approach from far away.
    times, points = demo.time_s, []
    for i in range(0, len(times), 3):
        human.pose(*demo_pose(i))
        points.append(human.corners(human.object_bodies))
        near = human.data.xpos[list(human.object_bodies)]
        close = [np.linalg.norm(near - vertices[i].mean(0), axis=1).min() < .22 for vertices, _ in human.hands.values()]
        points += [vertices[i, ::20] for (vertices, _), use in zip(human.hands.values(), close) if use]
        if all(close):
            tick = np.abs(states["time_s"] - times[i]).argmin()
            robot.pose(states["object_root_poses"][tick], states["object_q"][tick], states["robot_q"][tick])
            points.append(robot.corners(robot.robot_bodies))
    points = np.concatenate(points)
    table = human.model.geom("table").id
    top = human.data.geom_xpos[table][2] + human.model.geom_size[table][2]
    nominal = points[:, 2].min() - top > .2  # only a nominal floor
    if nominal:
        human.model.geom_group[table] = robot.model.geom_group[table] = HIDDEN
    camera = fit_camera(points, args.azimuth, args.elevation, args.zoom, width / height, float(human.model.vis.global_.fovy))

    clock = np.arange(0, states["time_s"][-1] + 1e-6, 1 / FPS)
    if args.only is not None:
        clock = clock[args.only]
    frames, ticks = ([np.abs(have - time).argmin() for time in clock] for have in (times, states["time_s"]))
    robot_pose = lambda tick: [states[key][tick] for key in ("object_root_poses", "object_q", "robot_q")]  # noqa: E731
    folder = Path(args.output).with_suffix(".frames" if args.only is None else ".only").resolve()
    if blender:
        trace(blender, folder, dict(human=human, robot=robot),
              dict(human=[demo_pose(frame) for frame in frames], robot=[robot_pose(tick) for tick in ticks]), frames, camera, not nominal)

    def halves(index):
        if blender:
            return [np.asarray(Image.open(folder / half / f"{index:05d}.png").convert("RGB")) for half in ("human", "robot")]
        human.pose(*demo_pose(frames[index]))
        human.pose_hands(frames[index])
        robot.pose(*robot_pose(ticks[index]))
        return [human.image(camera), robot.image(camera)]

    def picture(index):
        image = Image.fromarray(np.hstack(halves(index)))
        draw, unit = ImageDraw.Draw(image), width / 640
        font = ImageFont.load_default(size=22 * unit)
        for left, label in ((16, "Human demonstration"), (656, "Robot in simulation")):
            draw.text((left * unit, 12 * unit), label, fill=(110, 110, 110), font=font)
        return image

    if args.only is not None:
        for index, name in enumerate(args.only):
            picture(index).save(Path(args.output).with_suffix(f".{name:05d}.png"))
        shutil.rmtree(folder, ignore_errors=True)
        return
    source = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * width}x{height}", "-r",
              str(FPS), "-i", "-"]
    # Tagged as BT.709, so that white stays exactly white in a browser.
    video = ["-vf", "scale=out_range=tv:out_color_matrix=bt709", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
             "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart"]
    # Every frame by itself: libwebp_anim keeps what changes little from the frame before, and soft shadows leave trails.
    webp = ["-vf", f"scale={WEBP_WIDTH}:-2:flags=lanczos", "-c:v", "libwebp", "-q:v", str(WEBP_QUALITY), "-compression_level", "5", "-loop", "0"]
    outputs = [[*video, args.output], [*webp, str(Path(args.output).with_suffix(".webp"))]]
    encoders = [subprocess.Popen(source + output, stdin=subprocess.PIPE) for output in outputs]
    for index in range(len(clock)):
        pixels = picture(index).tobytes()
        for encoder in encoders:
            encoder.stdin.write(pixels)
    for encoder in encoders:
        encoder.stdin.close()
    raise SystemExit(max(encoder.wait() for encoder in encoders))


if __name__ == "__main__":
    main()
