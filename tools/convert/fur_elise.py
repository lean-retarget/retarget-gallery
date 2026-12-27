"""Piano playing from FürElise (Wang et al., SIGGRAPH Asia 2024), license CC BY-NC 4.0 (not for commercial use).

    H2R_MANO_ROOT=... H2R_CLIP_ROOT=... python tools/convert/fur_elise.py <data> piano

<data> holds <piece>_motion.pkl and <piece>_pressed_keys.pkl from dataset/<piece>/ of
https://huggingface.co/datasets/rcwang/for_elise, and keys/<0-87>.obj, the key meshes of its visualizer.

The piano is one object: a base and the keys that the hands can reach, each on a passive hinge with a spring. In the
demonstration a key goes down when the recorded MIDI says so.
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
import safe_pickle

HZ, PRESSED = 59.94, np.pi / 45  # a pressed key turns by 4 degrees, 10 mm at its front, as in the visualizer
# case: piece, start and end in seconds, stiffness of the keys (1 is about 50 g touch weight), description
CASES = {
    "piano": ("057", .2, 14.5, 1., "Chopin, Prelude in A major, Op. 28 No. 7"),
    "piano_firm": ("057", .2, 14.5, 2., "Chopin, Prelude in A major, Op. 28 No. 7"),
    "piano_waltz": ("092", .2, 12., 1., "Chopin, Waltz in D-flat major, Op. 64 No. 1"),
}


def prism(outline, low, high):
    """A closed mesh over a list of rectangles' outline points (counterclockwise), triangulated as a fan of strips."""
    points = np.asarray(outline, dtype=float)
    n = len(points)
    vertices = np.concatenate([np.c_[points, np.full(n, high)], np.c_[points, np.full(n, low)]])
    if n == 4:
        top = [(0, 1, 2), (0, 2, 3)]
    else:  # tail 0-1-6-7, front 2-3-4-5 with 1 and 6 on its rear edge
        top = [(0, 1, 6), (0, 6, 7), (2, 3, 1), (3, 6, 1), (3, 4, 6), (4, 5, 6)]
    faces = [*top, *((c + n, b + n, a + n) for a, b, c in top)]
    for i in range(n):
        k = (i + 1) % n
        faces += [(i, i + n, k), (k, i + n, k + n)]
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    trimesh.repair.fix_normals(mesh)
    if not mesh.is_volume:
        raise ValueError("The key is not a closed solid")
    return mesh


def keyboard(folder):
    """Key shapes made of boxes in the piano frame: x along the keys, y across, z up. The gaps are wider than
    on a piano (3 mm beside the black keys), because the convex collision shapes come out about 1.4 mm thicker: with narrow
    gaps, a white key stays down between its black neighbors."""
    bounds = np.array([trimesh.load(folder / f"{i}.obj", force="mesh").bounds for i in range(88)])
    left, right = -bounds[:, 1, 2], -bounds[:, 0, 2]
    black, gap = bounds[:, 1, 0] < .12, .003
    shapes = []
    for i in range(88):
        x0, x1 = bounds[i, 0, 0], bounds[i, 1, 0]
        low, high = bounds[i, 0, 1], bounds[i, 1, 1]
        a, b = (left[i], right[i]) if black[i] else (left[i] + .0008, right[i] - .0008)
        if black[i]:
            shapes.append(prism([(x0, a), (x1, a), (x1, b), (x0, b)], low, high))
            continue
        ta = right[i - 1] + gap if i and black[i - 1] and right[i - 1] + gap > a else a
        tb = left[i + 1] - gap if i < 87 and black[i + 1] and left[i + 1] - gap < b else b
        x = .0965 + gap
        ta, tb = max(ta, a + 1e-4), min(tb, b - 1e-4)
        shapes.append(prism([(x0, ta), (x, ta), (x, a), (x1, a), (x1, b), (x, b), (x, tb), (x0, tb)], low, high))
    return shapes, black, (left + right) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("case", choices=CASES)
    args = parser.parse_args()
    piece, start, end, touch, title = CASES[args.case]
    window = slice(round(start * HZ), round(end * HZ))
    motion = safe_pickle.load(args.data / f"{piece}_motion.pkl")
    pressed = np.asarray(safe_pickle.load(args.data / f"{piece}_pressed_keys.pkl")) > 0
    model, hands, surface = os.environ["H2R_MANO_ROOT"], {}, []
    import smplx

    for side in ("left", "right"):
        parameters = motion[side]["mano_params"]
        with mano.legacy_mano_pickle():
            source = smplx.MANO(model, is_rhand=side == "right", use_pca=True, num_pca_comps=45, create_transl=False)
        basis = source.np_hand_components if hasattr(source, "np_hand_components") else source.hand_components.numpy()
        fingers = parameters["pose"][window].astype(float) @ basis + source.hand_mean.numpy()
        count = len(fingers)
        quat = np.concatenate([Rotation.from_matrix(parameters["global_rotation"][window]).as_quat(scalar_first=True)[:, None],
                               Rotation.from_rotvec(fingers.reshape(-1, 3)).as_quat(scalar_first=True).reshape(count, 15, 4)], 1)
        quat[1:] *= np.cumprod(np.where((quat[1:] * quat[:-1]).sum(-1) < 0, -1., 1.), axis=0)[..., None]
        vertices = parameters["verts"][window].astype(float)
        decoded = mano.decode(model, side, quat, np.zeros((count, 3)), np.zeros(10))["vertices_m"]
        trans = (vertices - decoded).mean(1)
        print(side, "MANO differs from the source by %.2f mm" % (1000 * np.linalg.norm(decoded + trans[:, None] - vertices, axis=-1).mean()))
        hands[side] = dict(mano_quat=quat, mano_trans=trans, mano_shape=np.zeros(10))
        surface.append(vertices)

    shapes, black, centers = keyboard(args.data / "keys")
    fingers = np.concatenate([s[..., :] for s in surface], 1)
    over = (fingers[..., 0] < .15) & (fingers[..., 2] < .05)
    reach = fingers[..., 1][over]
    keys = [i for i in range(88) if reach.min() - .02 < centers[i] < reach.max() + .02]
    # The MIDI event is the end of the movement: the key starts to move about two frames earlier.
    angle = PRESSED * gaussian_filter1d(np.roll(pressed, -1, axis=0).astype(float), 1.2, axis=0)[window]
    used = [i for i in keys if pressed[window, i].any()]
    missing = [i for i in range(88) if pressed[window, i].any() and i not in keys]
    # how far the hand is from the key at the moment of each press
    distance = []
    for i in used:
        for f in np.flatnonzero(np.diff(pressed[window, i].astype(int)) == 1) + 2:
            f = min(f, count - 1)
            width = np.ptp(shapes[i].vertices[:, 1]) / 2
            above = fingers[f][(abs(fingers[f][:, 1] - centers[i]) < width) & (fingers[f][:, 0] > .01) & (fingers[f][:, 0] < .147)]
            top = shapes[i].vertices[:, 2].max()
            distance.append(1000 * np.min(above[:, 2] - (top - np.sin(PRESSED) * above[:, 0])) if len(above) else np.nan)
    print(f"{title}: {len(keys)} keys ({keys[0]}-{keys[-1]}), {len(used)} played, not modeled: {missing}; "
          f"{int((np.diff(pressed[window].astype(int), axis=0) == 1).sum())} presses")
    print("height of the hand over the pressed key, mm: percentiles 10/50/90", np.nanpercentile(distance, [10, 50, 90]).round(1),
          "no finger over the key:", int(np.isnan(distance).sum()))

    a, b = centers[keys[0]] - .02, centers[keys[-1]] + .02
    base = trimesh.util.concatenate([trimesh.creation.box(bounds=[[-.06, a, -.06], [.15, b, -.034]]),
                                     trimesh.creation.box(bounds=[[-.06, a, -.034], [-.0115, b, .012]])])
    identity = np.tile([1., 0., 0., 0.], (count, 1))
    parts = {"piano": (np.zeros((count, 3)), identity, base)}
    bodies = {"piano": body(base, 20., "Nominal mass, heavy enough not to move")}
    joints, turn = {}, lambda q: Rotation.from_rotvec(np.outer(q, [0, 1, 0]))  # positive angles lower the front
    for i in keys:
        name = f"{'black' if black[i] else 'white'}_{i:02d}"
        origin = np.array([0., centers[i], 0.])
        mesh = shapes[i].copy().apply_translation(-origin)
        parts[name] = (np.tile(origin, (count, 1)), turn(angle[:, i]).as_quat(scalar_first=True), mesh)
        bodies[name] = body(mesh, .05, "Nominal effective mass of a key")
        joints[f"{name}_hinge"] = dict(
            type="hinge", parent="piano", child=name, axis=[0., 1., 0.], origin_m=[0., 0., 0.], rest_pos_m=origin.tolist(),
            rest_quat_wxyz=[1., 0., 0., 0.], limits_rad=[-.001, round(PRESSED + .001, 5)], friction=0., damping=.01, armature=1e-4,
            stiffness=.36 * touch, springref_rad=-.14, provenance="benchmark_nominal",
            basis=f"Travel of the source's visualizer; about {50 * touch:.0f} g touch weight at the front of the key")
    origin = f"FürElise piece {piece} ({title}), {start:g}-{end:g} s"
    write_clip(Path(os.environ["H2R_CLIP_ROOT"]) / args.case, hz=HZ, hands=hands, parts=parts, source=origin,
               hand_source="MANO parameters of the source, PCA coefficients converted to joint rotations")
    np.savez_compressed(Path(os.environ["H2R_CLIP_ROOT"]) / args.case / "pressed.npz", keys=keys, pressed=pressed[window][:, keys], hz=HZ)
    build_yaml(GALLERY / "cases" / args.case / "build.yaml", profile=args.case, sequence=args.case, hands=["left", "right"],
               bodies=bodies, window=(0, count), points=base.vertices, height=-.06, margin=.01, joints=joints, roots=["piano"],
               scoring=list(bodies), evidence=dict(source=origin, table="Under the piano"),
               extra=dict(collision_overrides={"piano": dict(threshold=.05)}))


if __name__ == "__main__":
    main()
