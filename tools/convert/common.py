"""Shared by the converters: write a clip (see ../clip_reader.py) and the build.yaml of a case."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

GALLERY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GALLERY / "tools"))


def write_clip(folder, *, hz, hands, parts, hand_source, source, arrays=None):
    """`hands`: side -> mano_quat, mano_trans, mano_shape; `parts`: name -> (pos (T,3), quat wxyz (T,4), trimesh mesh)."""
    folder = Path(folder)
    (folder / "meshes").mkdir(parents=True, exist_ok=True)
    for name, (_, _, mesh) in parts.items():
        mesh.export(folder / f"meshes/{name}.obj", include_texture=False)
    np.savez_compressed(
        folder / "clip.npz", part_pos_m=np.stack([p for p, _, _ in parts.values()], 1),
        part_quat_wxyz=np.stack([q for _, q, _ in parts.values()], 1),
        **{f"{side}_{name}": value for side, hand in hands.items() for name, value in hand.items()})
    meta = {"hands": list(hands), "hz": hz, "parts": {name: f"meshes/{name}.obj" for name in parts},
            "hand_source": hand_source, "source": source}
    (folder / "clip.json").write_text(json.dumps(meta, indent=1) + "\n")


def body(mesh, mass_kg, basis, capsule=None):
    """Mass, centre of mass and inertia of the uniform solid mesh; `capsule`: (radius, half length, axis index)."""
    solid = mesh if mesh.is_volume else mesh.convex_hull
    scale = mass_kg / solid.volume / solid.density
    digits = lambda x: [float(f"{v:.6g}") + 0. for v in x]  # noqa: E731
    entry = dict(mass_kg=float(mass_kg), com_m=digits(np.where(abs(solid.center_mass) < 1e-7, 0, solid.center_mass)),
                 inertia_kg_m2=[digits(row) for row in np.where(abs(solid.moment_inertia * scale) < 1e-12, 0,
                                                                solid.moment_inertia * scale)],
                 provenance="benchmark_nominal", basis=basis)
    if capsule:
        radius, half, axis = capsule
        quat = Rotation.align_vectors([np.eye(3)[axis]], [[0, 0, 1]])[0].as_quat(scalar_first=True)
        entry["collision_primitive"] = dict(
            type="capsule", radius_m=float(radius), half_length_m=float(half), pos_m=[0., 0., 0.],
            quat_wxyz=[float(v) + 0. for v in quat], basis="Capsule with the radius and the full length of the object")
    return entry


def build_yaml(path, *, dataset="clip", profile, sequence, hands, bodies, window, evidence, height=None, joints=None,
               roots=None, scoring=None, points=None, margin=.3, supports=None, extra=None):
    """Write build.yaml. `points` (N,3) are all hand and object positions; without `height`, the scene has no table in
    the source and gets a floor 0.30 m below the lowest point that only catches a dropped object."""
    import yaml

    low, high = points.min(0), points.max(0)
    number = lambda x: round(float(x), 5) + 0.  # noqa: E731
    table = dict(height_m=number(low[2] - .3 if height is None else height),
                 center_xy_m=[number(x) for x in (low + high)[:2] / 2],
                 size_xy_m=[number(x) for x in (high - low)[:2] + 2 * margin])
    content = dict(
        defaults=[f"/{dataset}/{dataset}_defaults@_global_", "_self_"], profile=profile, sequence=sequence,
        start=int(window[0]), end=int(window[1]), task=dict(hand_sides=list(hands)),
        physical=dict(bodies={name: {"source_id": name, **entry} for name, entry in bodies.items()},
                      roots=roots or list(bodies), joints=joints or {}, scoring_parts=scoring or roots or list(bodies),
                      excluded_source_ids=[], validation=dict(max_fk_position_m=.01, max_fk_rotation_deg=1.,
                                                              max_table_penetration_m=.01)),
        scene=dict(table=table, **({"supports": supports} if supports else {})), evidence=evidence, **(extra or {}))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# @package _global_\n" + yaml.safe_dump(content, sort_keys=False, width=110))


def fit_hinge(parent, child, *, parts, limits_margin=.2, friction=.01, damping=.001):
    """The hinge that best explains how `child` moves relative to `parent`; both are (pos (T,3), quat wxyz (T,4)).

    Returns the joint entry of build.yaml, the largest deviation from an exact hinge (m, deg), and the child poses
    projected onto the hinge.
    """
    turn = [Rotation.from_quat(quat, scalar_first=True) for _, quat in (parent, child)]
    relative, position = turn[0].inv() * turn[1], turn[0].inv().apply(child[0] - parent[0])
    rest = relative[0]
    change = (rest.inv() * relative)
    vectors = change.as_rotvec()
    axis = np.linalg.svd(vectors[np.linalg.norm(vectors, axis=1) > .3], full_matrices=False)[2][0]
    angle = np.unwrap(vectors @ axis)
    if angle[np.argmax(np.abs(angle))] < 0:
        axis, angle = -axis, -angle
    # position(t) = pivot_in_parent - relative(t) * pivot_in_child, solved for both pivots
    count = len(position)
    system = np.zeros((3 * count, 6))
    system[:, :3], system[:, 3:] = np.tile(np.eye(3), (count, 1)), -relative.as_matrix().reshape(-1, 3)
    pivots = np.linalg.lstsq(system, position.ravel(), rcond=None)[0]
    pivot = pivots[3:]
    exact = rest * Rotation.from_rotvec(angle[:, None] * axis)
    place = pivots[:3] - exact.apply(np.tile(pivot, (count, 1)))
    rest_position = pivots[:3] - rest.apply(pivot)
    deviation = (float(np.linalg.norm(place - position, axis=1).max()),
                 float(np.degrees((exact.inv() * relative).magnitude().max())))
    number = lambda x: [float(f"{v:.9g}") + 0. for v in x]  # noqa: E731
    unit = lambda x: number(np.asarray(x) / np.linalg.norm(x))  # noqa: E731
    joint = dict(type="hinge", parent=parts[0], child=parts[1], axis=unit(axis), origin_m=number(pivot),
                 rest_pos_m=number(rest_position), rest_quat_wxyz=unit(rest.as_quat(scalar_first=True)),
                 limits_rad=[round(float(angle.min() - limits_margin), 3), round(float(angle.max() + limits_margin), 3)],
                 friction=friction, damping=damping, armature=0., provenance="benchmark_nominal",
                 basis="Axis and pivot fitted to the recorded motion; nominal friction and damping")
    projected = (turn[0].apply(place) + parent[0], (turn[0] * exact).as_quat(scalar_first=True))
    return joint, deviation, projected
