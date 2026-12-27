"""Fast dexterous motions from DexHOI (Cui et al., 2026), recorded at 400 Hz, license CC BY-NC 4.0.

    hf download Leiyao-Cui/DexHOI --repo-type dataset --local-dir DexHOI \
        --include 'subject_012/16_pen_spinning/hand_reconstruction/*' --include 'subject_012/16_pen_spinning/object_pose/*'
    H2R_MANO_ROOT=... H2R_CLIP_ROOT=... python tools/convert/dexhoi.py DexHOI subject_012/16_pen_spinning pen_spin_fast --window 1.08 6.08

    subject_002/02_tossing_and_catching_tennis_ball toss_tennis_ball             # the other cases
    subject_008/05_in_hand_rotation_two_golf_balls two_golf_balls --window 2.86 9.02
    subject_003/11_nut_twisting_black_nut_standard_grip nut_twisting

The dataset needs an account and the consent to its terms. It has the MANO hand and the pose of every object. A recording
begins and ends with the object at rest; the pauses are cut, or --window chooses a part. What else is changed, because
the simulation needs it:

- Golf balls and ping-pong balls look the same from all sides, so the source has no spin for them. It is estimated: the
  balls roll on the skin and on each other. (The roll of a pen about its own axis is not in the source either; it stays zero.)
- A nut turns on a hinge at a fixed height instead of a thread. The hand is moved by the travel of the nut along the bolt.
"""

import argparse
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
import trimesh

from common import GALLERY, body, build_yaml, fit_hinge, write_clip
from h2r_io import mano

HZ, STEP = 400, 2  # of the source; every second frame is kept
BALLS = {"softball": (.0480, .180), "baseball": (.0365, .145), "tennis_ball": (.0335, .058), "golf_ball": (.02135, .046),
         "pingpong_ball": (.0200, .0027)}  # radius (m) of the scans, mass (kg) of a regulation ball
PEN_MASS, NUT_MASS = .02, .077  # nominal for a pen for pen spinning; steel
COAST = {"black_nut": 65., "silver_nut": 400.}  # deceleration of the released nut in the recordings, rad/s^2


def rolling(surface, centres, radius, hz):
    """Orientations of balls that roll on the hand and on each other without slipping, by least squares in every frame."""
    velocity, moving = np.gradient(surface, 1 / hz, axis=0), [np.gradient(c, 1 / hz, axis=0) for c in centres]
    cross = lambda r: np.array([[0, r[2], -r[1]], [-r[2], 0, r[0]], [r[1], -r[0], 0]])  # noqa: E731  cross(r) @ w = w x r
    count, balls = len(surface), len(centres)
    spin = np.zeros((count, 3 * balls))
    for frame in range(count):
        rows, goals = [.002 * np.eye(3 * balls)], [np.zeros(3 * balls)]
        for ball, centre in enumerate(centres):
            arm = surface[frame] - centre[frame]
            distance = np.linalg.norm(arm, axis=1)
            for i in np.flatnonzero(distance < radius + .003):
                weight = min((radius + .003 - distance[i]) / .003, 2) / 10
                block = np.zeros((3, 3 * balls))
                block[:, 3 * ball:3 * ball + 3] = cross(arm[i] / distance[i] * radius)
                rows.append(weight * block)
                goals.append(weight * (velocity[frame, i] - moving[ball][frame]))
        if balls == 2:
            arm = (centres[1][frame] - centres[0][frame]) / 2
            if np.linalg.norm(arm) < radius + .001:
                rows.append(.2 * np.hstack([cross(arm), cross(arm)]))
                goals.append(.2 * (moving[1][frame] - moving[0][frame]))
        spin[frame] = np.linalg.lstsq(np.concatenate(rows), np.concatenate(goals), rcond=None)[0]
    spin = gaussian_filter1d(spin, .02 * hz, axis=0).reshape(count, balls, 3)
    result = []
    for ball in range(balls):
        turn = [Rotation.identity()]
        for step in spin[:-1, ball] / hz:
            turn.append(Rotation.from_rotvec(step) * turn[-1])
        result.append(Rotation.concatenate(turn))
    return result


def upright(mesh):
    """trimesh builds shapes along z, the objects of the source stand along y."""
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    return mesh


def lathe(vertices, bins=48):
    """Closed surface of revolution about y with the radius profile of the vertices."""
    y, r = vertices[:, 1], np.hypot(vertices[:, 0], vertices[:, 2])
    edges = np.linspace(y.min(), y.max(), bins + 1)
    middle, radii = (edges[1:] + edges[:-1]) / 2, [r[(y >= a - 1e-6) & (y <= b + 1e-6)].max(initial=0) for a, b in zip(edges, edges[1:])]
    known = np.array(radii) > 0
    radii = np.interp(middle, middle[known], np.array(radii)[known])
    line = np.r_[[[0, edges[0]]], np.c_[radii, np.linspace(edges[0], edges[-1], bins)], [[0, edges[-1]]]]
    mesh = upright(trimesh.creation.revolve(line, sections=32))
    mesh.fix_normals()
    return mesh


def scan(folder, name):
    """Vertices of an object model in metres; the model is in the folder of the recording or of another one."""
    path = next(iter(sorted((folder / "object_pose").glob(f"{name}.glb")) or sorted(folder.parents[1].glob(f"*/*/object_pose/{name}.glb"))))
    return np.asarray(trimesh.load(path, force="mesh").vertices) / 1000


def nut_on_bolt(folder, names, position, turn):
    """The nut as a hexagonal prism on a hinge, the bolt and its support as one body, and the travel of the nut along the bolt."""
    nut, bolt = (next(i for i, name in enumerate(names) if part in name) for part in ("_nut", "bolt"))
    scanned = scan(folder, names[bolt])
    place, stand = position[bolt].mean(0), turn[bolt].mean()
    stand = Rotation.align_vectors([[0, 0, 1]], [stand.apply([0, 1, 0])])[0] * stand  # exactly upright
    wide = np.abs(scanned[:, 0]) > .06  # the block below the bolt
    low, high = scanned[wide].min(0), scanned[wide].max(0)
    top = scanned[:, 1].max()
    thread = scanned[(scanned[:, 1] > high[1] + .02) & (np.hypot(scanned[:, 0], scanned[:, 2]) < .03)]
    radius = float(np.percentile(np.hypot(thread[:, 0], thread[:, 2]), 90))
    rod = upright(trimesh.creation.cylinder(radius=radius, height=top - high[1], sections=48))
    rod.apply_translation([0, (top + high[1]) / 2, 0])
    base = trimesh.util.concatenate([trimesh.creation.box(bounds=[low, high]), rod])
    surface = scan(folder, names[nut])
    corner = surface[np.argmax(np.hypot(surface[:, 0], surface[:, 2]))]
    prism = upright(trimesh.creation.cylinder(radius=.023 / np.cos(np.pi / 6), height=.0264, sections=6))
    edge = prism.vertices[np.argmax(np.hypot(prism.vertices[:, 0], prism.vertices[:, 2]))]
    prism.vertices = Rotation.from_euler("y", np.arctan2(edge[2], edge[0]) - np.arctan2(corner[2], corner[0])).apply(prism.vertices)
    travel = stand.inv().apply(position[nut] - place)[:, 1]
    level = (travel.min() + travel.max()) / 2
    relative = (stand.inv() * turn[nut])
    matrix = relative.as_matrix()
    sign = np.sign(np.median(matrix[:, 1, 1]))  # the nut can be on the bolt either way
    angle = np.unwrap(np.arctan2(sign * matrix[:, 0, 2], matrix[:, 0, 0]))
    start = Rotation.from_euler("x", 0 if sign > 0 else 180, degrees=True)
    offset = (Rotation.from_euler("y", -angle[:, None]) * relative * start.inv()).mean().as_euler("yxz")[0]
    exact = stand * Rotation.from_euler("y", angle[:, None] + offset) * start
    correction = np.degrees((exact.inv() * turn[nut]).magnitude().max())
    if correction > 3:
        raise ValueError(f"The nut does not turn about the bolt: {correction:.1f} degrees off")
    print("  largest correction of the nut, deg:", round(correction, 2), "thread radius mm", round(1000 * radius, 1),
          "travel mm", round(1000 * np.ptp(travel), 1), "turns", round(np.abs(np.diff(angle)).sum() / 2 / np.pi, 1))
    count = len(travel)
    parts = {"bolt": (np.tile(place, (count, 1)), Rotation.concatenate([stand] * count), base),
             "nut": (np.tile(place + stand.apply([0, level, 0]), (count, 1)), exact, prism)}
    return parts, travel - level, float((stand.apply(base.vertices) + place)[:, 2].min()), angle


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("recording", help="subject_<nnn>/<task>")
    parser.add_argument("case")
    parser.add_argument("--margin", type=float, nargs=2, default=(.6, .5), help="seconds kept before the object moves and after")
    parser.add_argument("--window", type=float, nargs=2, help="seconds of the recording, instead of the whole motion")
    args = parser.parse_args()
    folder = args.dataset / args.recording
    model = os.environ["H2R_MANO_ROOT"]
    down = np.diag([1., -1, -1])  # the z axis of the source points down
    with np.load(folder / "hand_reconstruction/right_hand_mano.npz") as data:
        assert data["flat_hand_mean"]
        pose, fingers, shape = data["global_pose"].astype(float), data["pose_params"].astype(float), data["shape_params"].astype(float)
    count = len(pose)
    # The pose moves the MANO hand about the origin of the model, h2r-bench about the wrist joint.
    rest = np.zeros((1, 16, 4))
    rest[..., 0] = 1
    import torch
    wrist = mano.model(model, "right")(global_orient=torch.zeros(1, 3), hand_pose=torch.zeros(1, 45),
                                       betas=torch.tensor(shape[None], dtype=torch.float32)).joints[0, 0].detach().numpy()
    quat = np.concatenate([Rotation.from_matrix(down @ pose[:, :3, :3]).as_quat(scalar_first=True)[:, None],
                           Rotation.from_rotvec(fingers.reshape(-1, 3)).as_quat(scalar_first=True).reshape(count, 15, 4)], 1)
    quat[1:] *= np.cumprod(np.where((quat[1:] * quat[:-1]).sum(-1) < 0, -1., 1.), axis=0)[..., None]
    trans = (pose[:, :3, :3] @ wrist + pose[:, :3, 3]) @ down
    files = sorted((folder / "object_pose").glob("*.npz"))
    names = [file.stem for file in files]
    poses = [np.load(file)["Ts_obj_to_world"].astype(float) for file in files]
    position = [p[:, :3, 3] @ down for p in poses]
    turn = [Rotation.from_matrix(down @ p[:, :3, :3]) for p in poses]

    if args.window:
        first, last = (round(HZ * second) for second in args.window)
    else:  # from the first to the last motion of an object: 5 mm or 5 degrees away from where it rests
        away = lambda ends: np.max([np.maximum(np.linalg.norm(p - np.median(p[ends], 0), axis=1) / .005,  # noqa: E731
                                               (r * r[ends].mean().inv()).magnitude() / np.radians(5)) for p, r in zip(position, turn)], 0) > 1
        first = np.flatnonzero(away(slice(0, 80)))[0] - round(HZ * args.margin[0])
        last = np.flatnonzero(away(slice(count - 80, count)))[-1] + round(HZ * args.margin[1])
    resting = [(p[i], r[i]) for p, r in zip(position, turn) for i in range(0, 120, 20)]  # on the table when the recording begins
    window = slice(max(0, first), min(count, last), STEP)
    quat, trans, position, turn = quat[window], trans[window], [p[window] for p in position], [r[window] for r in turn]
    hz, joints, roots, spun = HZ / STEP, None, None, False
    if any("_nut" in name for name in names):
        parts, travel, table, _ = nut_on_bolt(folder, names, position, turn)
        trans = trans - travel[:, None] * [0, 0, 1.]
        name = next(name for name in names if "_nut" in name)
        nut = body(parts["nut"][2], NUT_MASS, "Mass of the solid of the source in steel; inertia of a uniform hexagonal prism")
        bodies = {"bolt": body(parts["bolt"][2], 3., "Nominal: heavy enough to stand still, as in the recording; inertia of the uniform solid mesh"),
                  "nut": nut}
        parts = {key: (p, r.as_quat(scalar_first=True), mesh) for key, (p, r, mesh) in parts.items()}
        joint, deviation, projected = fit_hinge(parts["bolt"][:2], parts["nut"][:2], parts=("bolt", "nut"))
        joint.update(friction=round(nut["inertia_kg_m2"][1][1] * COAST[name], 5), damping=1e-5,
                     basis="Axis of the bolt; friction so that the released nut slows down as in the recording")
        parts["nut"], joints, roots = (*projected, parts["nut"][2]), {"thread": joint}, ["bolt"]
        print("  hinge deviation mm, deg", round(1000 * deviation[0], 3), round(deviation[1], 3), "friction", joint["friction"])
    else:
        vertices = mano.decode(model, "right", quat, trans, shape)["vertices_m"]
        if "pen" in names[0]:
            mesh = lathe(scan(folder, names[0]))
            radius, half = .0068, mesh.extents[1] / 2
            entry = body(mesh, PEN_MASS, "Nominal mass of a pen for pen spinning; inertia of the uniform solid mesh", (radius, half - radius, 1))
            entry["collision_primitive"]["basis"] = "Capsule with the radius of the middle part and the full length; the ends are 2 mm thicker"
            meshes, bodies = [mesh], {"pen": entry}
        else:
            radius, mass = next(value for key, value in BALLS.items() if key in names[0])
            ball = trimesh.creation.icosphere(subdivisions=4, radius=radius)
            keys = ["ball"] if len(names) == 1 else ["ball_a", "ball_b"]
            spun = any(key in names[0] for key in ("golf", "pingpong"))
            if spun:
                turn = rolling(vertices, position, radius, hz)
            bodies = {key: body(ball, mass, "Mass of a regulation ball; inertia of the uniform solid ball", (radius, 1e-4, 1)) for key in keys}
            for entry in bodies.values():
                entry["collision_primitive"]["basis"] = "Sphere, as a capsule of almost no length"
            meshes = [ball] * len(names)
        parts = {key: (p, r.as_quat(scalar_first=True), mesh) for key, p, r, mesh in zip(bodies, position, turn, meshes)}
        shape_of = trimesh.creation.capsule(height=2 * (half - radius), radius=radius).vertices[:, [0, 2, 1]] if "pen" in parts else ball.vertices
        table = float(np.median([(r.apply(shape_of) + p)[:, 2].min() for p, r in resting]))
    vertices = mano.decode(model, "right", quat, trans, shape)["vertices_m"]
    lowest = [round(1000 * float((p[:, 2] - table).min()), 1) for p, _, _ in parts.values()]
    print(args.case, args.recording, f"{len(trans) / hz:.1f} s from {window.start / HZ:.2f} s, table {1000 * table:.1f} mm, hand",
          f"{1000 * (vertices[..., 2].min() - table):.1f} mm above it, lowest object centres {lowest} mm")
    origin = f"DexHOI (revision 4bd1e189), {args.recording}, {window.start / HZ:.2f}-{window.stop / HZ:.2f} s"
    write_clip(Path(os.environ["H2R_CLIP_ROOT"]) / args.case, hz=hz, hands={"right": dict(mano_quat=quat, mano_trans=trans, mano_shape=shape)},
               source=origin, parts=parts, hand_source="MANO parameters of the source, moved to the frame of h2r-bench")
    points = np.concatenate([vertices[::20].reshape(-1, 3), *(p[::20] for p, _, _ in parts.values())])
    build_yaml(GALLERY / "cases" / args.case / "build.yaml", profile=args.case, sequence=args.case, hands=["right"], bodies=bodies, roots=roots,
               scoring=["nut"] if joints else None, joints=joints, window=(0, len(trans)), points=points, height=table, margin=.15,
               evidence=dict(source=origin, table="Bottom of the support of the bolt" if joints else "Lowest point of the resting object",
                             **({"spin": "Not in the source; estimated from rolling on the hand and on the other ball"} if spun else {})))


if __name__ == "__main__":
    main()
