"""The Rubik's cube of HandQuery (Gu et al., 2026): two hands, four calibrated cameras and 26 tracked cubies, Apache-2.0.

    git clone https://github.com/ReconWorldLab/handquery            # and its checkpoint, see its README
    for side in left right; do python handquery/scripts/infer.py --input handquery/examples/rubik_cube/scene.json \
        --ckpt handquery_vitb.pt --mano-root <MANO> --side $side --out hands/$side; done
    H2R_MANO_ROOT=... H2R_CLIP_ROOT=... python tools/convert/handquery.py handquery/examples/rubik_cube hands rubiks_cube

The repository has the videos and the poses of the cubies; the hands come from its network. The recorded turns are F' U' U F and
then a full turn of D. The layers share cubies, so a layer is not one body. But every cubie belongs to one of seven boxes, by the
layers that it ever turns with, and six hinges move them exactly as recorded: three for the turns, and three that follow another
one, because the simulation has no mechanism inside the cube. For example, the box `uf` turns with F and with U: it hangs on
`u`, and its own hinge follows the turn of F. LeanRetarget couples these hinges (FOLLOWS, see train.sh of the case).
"""

import argparse
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
import trimesh

from common import GALLERY, body, build_yaml, write_clip
from h2r_io import mano

MASS = .075  # nominal for a cube of 56 mm
# Box: its parent, the axis and the turn of its hinge, and the ranges of cubies that it covers in x, y and z (-1, 0, 1).
BOXES = {"core": (None, None, None, ((-1, 1), (0, 0), (-1, 0))),
         "u": ("core", 1, "U", ((-1, 1), (1, 1), (-1, 0))), "f": ("core", 2, "F", ((-1, 0), (0, 1), (1, 1))),
         "d": ("core", 1, "D", ((-1, 1), (-1, -1), (-1, 0))), "uf": ("u", 2, "F", ((1, 1), (0, 1), (1, 1))),
         "df": ("f", 1, "D", ((-1, 0), (-1, -1), (1, 1))), "udf": ("uf", 1, "D", ((1, 1), (-1, -1), (1, 1)))}
FOLLOWS = {"turn_uf": "turn_f", "turn_df": "turn_d", "turn_udf": "turn_d"}


def turns(relative, cells, blend):
    """Angles of the layers F, U and D. The tracker snaps a layer into place in one frame when the next turn begins; that jump
    is spread over 2 * blend frames."""
    where = lambda *cell: int(np.flatnonzero((cells == cell).all(1))[0])  # noqa: E731
    one = {"F": relative[:, where(0, 0, 1)], "U": relative[:, where(0, 1, 0)], "D": relative[:, where(0, -1, 0)]}
    angle = {"F": np.arctan2(one["F"][:, 1, 0], one["F"][:, 0, 0]), **{k: np.arctan2(one[k][:, 0, 2], one[k][:, 0, 0]) for k in "UD"}}
    moving = np.linalg.norm(relative - np.eye(3), axis=(2, 3)) > 1e-6
    switches = np.flatnonzero((moving[1:] != moving[:-1]).any(1)) + 1
    time, largest = np.arange(len(relative)), 0.
    for name in angle:
        angle[name] = raw = np.unwrap(angle[name])
        result = raw.copy()
        for frame in switches:
            jump = raw[frame] - raw[frame - 1]
            step = np.clip((time - frame + .5) / (2 * blend) + .5, 0, 1)
            result += jump * (step * step * (3 - 2 * step) - (time >= frame))
            largest = max(largest, abs(np.degrees(jump)))
        angle[name] = result
    print("  switches", switches.tolist(), "largest jump, deg", round(largest, 1))
    return angle


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("example", type=Path, help="examples/rubik_cube of HandQuery")
    parser.add_argument("hands", type=Path, help="<side>/mano_fit.npz of its scripts/infer.py")
    parser.add_argument("case")
    parser.add_argument("--window", type=int, nargs=2, default=(0, 232), help="first frame and the one after the last")
    parser.add_argument("--blend", type=int, default=4)
    parser.add_argument("--smooth", type=float, default=1., help="of the hands, standard deviation in frames")
    args = parser.parse_args()
    hz, model = 29.75, os.environ["H2R_MANO_ROOT"]
    with np.load(args.example / "object/motion.npz", allow_pickle=False) as data:
        cubies, cube = data["part_T_world"].astype(float), data["object_T_world"].astype(float)
    bounds = [trimesh.load(args.example / f"object/meshes/cubie_{i:02d}.ply", process=False).bounds for i in range(26)]
    cells = np.rint([b.mean(0) / .0187 for b in bounds]).astype(int)
    outer, inner = np.max(bounds), max(b[1].max() for b, c in zip(bounds, cells) if (c < 1).all())
    edges = np.array([-outer, -inner, inner, outer])
    relative = np.swapaxes(cube[:, None, :3, :3], 2, 3) @ cubies[..., :3, :3]
    angle = turns(relative, cells, args.blend)

    place = {"core": Rotation.from_matrix(cube[:, :3, :3])}
    parts, bodies, joints, exact = {}, {}, {}, {"core": Rotation.identity(len(cube))}
    raw = turns(relative, cells, 1e-3)
    volume = np.prod([2 * outer] * 3)
    for name, (parent, axis, turn, cover) in BOXES.items():
        if parent:
            unit = np.eye(3)[axis]
            place[name] = place[parent] * Rotation.from_rotvec(angle[turn][:, None] * unit)
            exact[name] = exact[parent] * Rotation.from_rotvec(raw[turn][:, None] * unit)
            low, high = angle[turn].min() - .2, angle[turn].max() + .2
            joints[f"turn_{name}"] = dict(
                type="hinge", parent=parent, child=name, axis=unit.tolist(), origin_m=[0., 0., 0.], rest_pos_m=[0., 0., 0.],
                rest_quat_wxyz=[1., 0., 0., 0.], limits_rad=[round(float(low), 3), round(float(high), 3)],
                friction=0. if f"turn_{name}" in FOLLOWS else .01, damping=0. if f"turn_{name}" in FOLLOWS else .0005, armature=1e-6,
                provenance="benchmark_nominal", basis="Axis of the layer; nominal friction and damping, on the three independent hinges")
        inside = np.all([(c[0] <= cells[:, i]) & (cells[:, i] <= c[1]) for i, c in enumerate(cover)], axis=0)
        error = np.degrees(exact[name].inv().as_matrix()[:, None] @ relative[:, inside] - np.eye(3))
        if np.abs(error).max() > .1:
            raise ValueError(f"The box {name} does not move as its cubies")
        low, high = np.array([[edges[c[0] + 1], edges[c[1] + 2]] for c in cover]).T
        mesh = trimesh.creation.box(bounds=[low, high])
        parts[name] = (cube[:, :3, 3], place[name].as_quat(scalar_first=True), mesh)
        bodies[name] = body(mesh, round(MASS * mesh.volume / volume, 6), "Nominal mass of the cube, shared by volume; inertia of the uniform box")

    hands, points = {}, []
    start, end = args.window
    for side in ("left", "right"):
        with np.load(args.hands / side / "mano_fit.npz", allow_pickle=False) as data:
            fit = {k: data[k].astype(float) for k in ("global_orient", "hand_pose", "joints21", "betas", "verts")}
        pose = np.concatenate([fit["global_orient"][:, None], fit["hand_pose"].reshape(-1, 15, 3)], 1)
        quat = Rotation.from_rotvec(pose.reshape(-1, 3)).as_quat(scalar_first=True).reshape(-1, 16, 4)
        same = mano.decode(model, side, quat, fit["joints21"][:, 0], fit["betas"][0])["vertices_m"]
        if np.abs(same - fit["verts"]).max() > .001:
            raise ValueError("The MANO conventions do not agree")
        quat[1:] *= np.cumprod(np.where((quat[1:] * quat[:-1]).sum(-1, keepdims=True) < 0, -1., 1.), axis=0)
        trans = fit["joints21"][:, 0]
        if args.smooth:
            quat, trans = (gaussian_filter1d(x, args.smooth, axis=0) for x in (quat, trans))
            quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
        hands[side] = dict(mano_quat=quat, mano_trans=trans, mano_shape=fit["betas"][0])
        surface = mano.decode(model, side, quat, trans, fit["betas"][0])["vertices_m"]
        print(" ", side, "smoothing moved the skin by, mm:", (1000 * np.linalg.norm(surface - same, axis=-1)[start:end].max()).round(1))
        points.append(surface[start:end].reshape(-1, 3))
    corners = np.array(np.meshgrid(*[(-outer, outer)] * 3)).reshape(3, -1).T
    cube_points = place["core"].as_matrix() @ corners.T
    cube_points = np.swapaxes(cube_points, 1, 2) + cube[:, None, :3, 3]
    points.append(cube_points[start:end].reshape(-1, 3))
    height = float(cube_points[end - 10:end, :, 2].min())
    origin = "HandQuery at e078118d, examples/rubik_cube"
    write_clip(Path(os.environ["H2R_CLIP_ROOT"]) / args.case, hz=hz, hands=hands, parts=parts, source=origin,
               hand_source="HandQuery (scripts/infer.py with handquery_vitb.pt), from the four videos")
    build_yaml(GALLERY / "cases" / args.case / "build.yaml", profile=args.case, sequence=args.case, hands=["left", "right"], bodies=bodies,
               roots=["core"], joints=joints, scoring=list(BOXES), window=(start, end), points=np.concatenate(points), height=height,
               evidence=dict(source=origin, table="Lowest corner of the cube after it is put down", follows=FOLLOWS))


if __name__ == "__main__":
    main()
