"""Video of the human demonstration next to the robot in the simulation. Runs with the Python of LeanRetarget.

    MUJOCO_GL=egl python tools/render.py <rollout.npz of rollout.py> <task> <output.mp4> [--azimuth 90 --elevation -30]
"""

import argparse
from fnmatch import fnmatch
from itertools import product
import subprocess

from h2r_io import load_task
from h2r_io.robot import joint_layout
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

FPS, HIDDEN, SKIN = 30, 5, [.93, .76, .66, 1]


class Scene:
    """The scene of the task with the robot, or with the human hands instead of it."""

    def __init__(self, task, width, height, colors, human):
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
                for pattern, color in (item.split("=") for item in colors):
                    if fnmatch(part, pattern):
                        model.geom_matid[geom] = -1
                        model.geom_rgba[geom] = [*(int(color[i:i + 2], 16) / 255 for i in (0, 2, 4)), 1]
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:], self.option.geomgroup[HIDDEN], self.option.sitegroup[:] = 1, 0, 0
        self.renderer = mujoco.Renderer(model, height, width)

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

    def image(self, camera):
        self.renderer.update_scene(self.data, camera, self.option)
        return self.renderer.render()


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
    parser.add_argument("--colors", nargs="*", default=[], metavar="PART=RRGGBB", help="PART may hold *")
    parser.add_argument("--size", type=int, nargs=2, default=(640, 560))
    args = parser.parse_args()
    width, height = args.size
    task = load_task(args.task)
    states, demo = dict(np.load(args.rollout)), task.demo
    human, robot = (Scene(task, width, height, args.colors, human) for human in (True, False))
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
    if points[:, 2].min() - top > .2:  # only a nominal floor
        human.model.geom_group[table] = robot.model.geom_group[table] = HIDDEN
    camera = fit_camera(points, args.azimuth, args.elevation, args.zoom, width / height, float(human.model.vis.global_.fovy))

    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * width}x{height}", "-r",
               str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.output]
    process, font = subprocess.Popen(command, stdin=subprocess.PIPE), ImageFont.load_default(size=22)
    for time in np.arange(0, states["time_s"][-1] + 1e-6, 1 / FPS):
        frame, tick = np.abs(times - time).argmin(), np.abs(states["time_s"] - time).argmin()
        human.pose(*demo_pose(frame))
        human.pose_hands(frame)
        robot.pose(states["object_root_poses"][tick], states["object_q"][tick], states["robot_q"][tick])
        image = Image.fromarray(np.hstack([human.image(camera), robot.image(camera)]))
        draw = ImageDraw.Draw(image)
        draw.text((16, 12), "Human demonstration", fill=(110, 110, 110), font=font)
        draw.text((width + 16, 12), "Robot in simulation", fill=(110, 110, 110), font=font)
        process.stdin.write(image.tobytes())
    process.stdin.close()
    raise SystemExit(process.wait())


if __name__ == "__main__":
    main()
