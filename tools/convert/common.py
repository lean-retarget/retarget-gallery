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
               roots=None, scoring=None, points=None, margin=.3, extra=None):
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
        physical=dict(bodies={name: dict(source_id=name, **entry) for name, entry in bodies.items()},
                      roots=roots or list(bodies), joints=joints or {}, scoring_parts=scoring or roots or list(bodies),
                      excluded_source_ids=[], validation=dict(max_fk_position_m=.01, max_fk_rotation_deg=1.,
                                                              max_table_penetration_m=.01)),
        scene=dict(table=table), evidence=evidence, **(extra or {}))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# @package _global_\n" + yaml.safe_dump(content, sort_keys=False, width=110))
