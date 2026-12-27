"""Household and lab skills from OakInk2 (Zhan et al., CVPR 2024), license CC BY-SA 4.0.

    H2R_OAKINK2_ROOT=... H2R_MANO_ROOT=... H2R_CLIP_ROOT=... python tools/convert/oakink2.py pencil_sharpener

Download the dataset as described in docs/datasets/oakink2.md of h2r-bench. CASES lists the time windows (frames at
120 Hz) and how the recorded objects become bodies: some are joined, some turn on a passive hinge.
"""

import argparse
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from common import GALLERY, body, build_yaml, fit_hinge, write_clip
from h2r_bench.preprocess.oakink2 import dataset
from h2r_bench.preprocess.oakink2.assets import load_mesh, mesh_path
from h2r_io import mano

# bodies: name -> (recorded objects, mass in kg, uniform scale); the first object carries the others
CASES = {
    "pencil_sharpener": dict(
        sequence="scene_02__A005/seq__59d85ed79373889d9390__2023-04-20-09-49-59", window=(1801, 2541),
        bodies={"sharpener": (["O02@0044@00001", "O02@0029@00007"], .35, 1.), "crank": (["O02@0044@00002"], .03, 1.)},
        hinges=[("sharpener", "crank")], note="The pencil is fixed in the sharpener."),
    "light_bulb": dict(
        sequence="scene_02__A008/seq__d447873bf1bc844be9a1__2023-04-23-09-35-30", window=(1545, 3711),
        bodies={"bulb": (["O02@0028@00001"], .06, 1.), "lamp": (["O02@0045@00001", "O02@0045@00002"], 1.5, 1.)},
        carve=[("lamp", 1, "bulb", 1.12)],
        note="The lamp is one rigid body. The thread is not modeled; the socket is a smooth hole, 12% wider than the bulb.",
        extra=dict(collision_overrides={"lamp": dict(threshold=.01, max_convex_hull=80), "bulb": dict(threshold=.03)})),
    "bottle_cap": dict(
        sequence="scene_01__A007/seq__c8881ca3dc9cacb8a200__2023-04-21-10-19-58", window=(691, 1876),
        bodies={"cap": (["O02@0015@00013"], .012, 1.15), "bottle": (["O02@0015@00014"], .2, .97)},
        note="The thread is not modeled. To fit over the neck without touching it, the cap is 15% larger and the bottle 3% smaller.",
        extra=dict(collision_overrides={"cap": dict(threshold=.01, max_convex_hull=48)})),
    "lab_bottle": dict(
        sequence="scene_03__A007/seq__d4caf5e54f1c91438b57__2023-05-15-20-39-39", window=(5688, 7473),
        bodies={"cap": (["O02@0015@00022"], .012, 1.15), "bottle": (["O02@0015@00023"], .2, .97)},
        supports={"shelf": ((.385, -.03), (.14, .24), .1755, .012)},
        note="The other objects are left out, and a plate takes the place of the shelf. The thread is not modeled. To fit over the neck without touching it, the cap is 15% larger and the bottle 3% smaller.",
        extra=dict(collision_overrides={"cap": dict(threshold=.01, max_convex_hull=48)})),
    "lab_procedure": dict(
        sequence="scene_03__A007/seq__d4caf5e54f1c91438b57__2023-05-15-20-39-39", window=(1000, 5564),
        bodies={"bottle": (["O02@0015@00026"], .35, .97), "cap": (["O02@0015@00025"], .01, 1.15), "beaker": (["O02@0011@00003"], .12, 1.)},
        supports={"shelf": ((.385, -.03), (.14, .24), .1745, .012)},
        note="The other objects are left out, and a plate takes the place of the shelf. There is no liquid. The thread is not modeled. To fit over the neck without touching it, the cap is 15% larger and the bottle 3% smaller.",
        extra=dict(collision_overrides={"cap": dict(threshold=.02, max_convex_hull=20), "bottle": dict(max_convex_hull=20), "beaker": dict(max_convex_hull=16)})),
    "lab_two_bottles": dict(
        sequence="scene_03__A007/seq__d4caf5e54f1c91438b57__2023-05-15-20-39-39", window=(1000, 9860),
        bodies={"bottle": (["O02@0015@00026"], .35, .97), "cap": (["O02@0015@00025"], .03, 1.15), "beaker": (["O02@0011@00003"], .12, 1.),
                "bottle_2": (["O02@0015@00023"], .2, .97), "cap_2": (["O02@0015@00022"], .03, 1.15)},
        supports={"shelf": ((.385, -.03), (.14, .24), .1750, .012)},
        note="The other objects are left out, and a plate takes the place of the shelf. There is no liquid. The threads are not modeled. The caps weigh 30 g, about three times a real one, because the simulation became unstable with 10 g. To fit over the necks without touching them, the caps are 15% larger and the bottles 3% smaller.",
        extra=dict(collision_overrides={"cap": dict(threshold=.02, max_convex_hull=20), "bottle": dict(max_convex_hull=20), "beaker": dict(max_convex_hull=16),
                                        "cap_2": dict(threshold=.02, max_convex_hull=20), "bottle_2": dict(max_convex_hull=20)})),
    "handwriting": dict(
        sequence="scene_02__A002/seq__75a7a66ac2f78914752b__2023-04-17-15-15-05", window=(1592, 2769),
        bodies={"pen": (["O02@0029@00001"], .012, 1.)}, note="The left hand holds the cap of the pen, which is left out."),
    "uncap_write_cap": dict(
        sequence="scene_02__A002/seq__75a7a66ac2f78914752b__2023-04-17-15-15-05", window=(1024, 3200),
        bodies={"pen": (["O02@0029@00001"], .012, 1.), "cap": (["O02@0029@00002"], .004, 1.2)},
        note="To slide over the pen without touching it, the cap is 20% larger.",
        extra=dict(collision_overrides={"cap": dict(threshold=.02, max_convex_hull=20)})),
    "open_book": dict(
        sequence="scene_02__A002/seq__4ad1acc8304e637ce76c__2023-04-17-15-42-47", window=(894, 1735),
        bodies={"back": (["O02@0060@00001"], .3, 1.), "cover": (["O02@0060@00002"], .3, 1.)},
        hinges=[("back", "cover")], note="The book has two rigid halves."),
    "flower_vase": dict(
        sequence="scene_02__A001/seq__379379a9898fec9a49dd__2023-04-15-19-14-26", window=(1950, 3680),
        bodies={"flower": (["O02@0081@00001"], .02, 1.), "vase": (["O02@0080@00001"], .5, 1.)},
        note="The flower is rigid.", extra=dict(collision_overrides={"vase": dict(threshold=.01, max_convex_hull=64)})),
    "cut_pear": dict(
        sequence="scene_01__A001/seq__e3cf9b2340d538131f4e__2023-04-27-19-23-39", window=(1540, 2880),
        bodies={"knife": (["O02@0020@00002"], .1, 1.), "half_1": (["O02@0092@00001"], .09, 1.), "half_2": (["O02@0092@00002"], .09, 1.)},
        shrink={"half_1": .94, "half_2": .94},
        supports={"board": ((.085, -.07), (.24, .22), .0275, .0275)},
        note="The pear consists of two halves from the start, which the knife separates. It lies 25 mm above the table all the time, on a board that the source does not list; a box takes its place. Each half is 6% smaller, so that their collision shapes do not overlap at the cut."),
    "cut_paper": dict(
        sequence="scene_02__A002/seq__e1fa69abb1738c8fea90__2023-04-17-14-54-52", window=(805, 3863),
        bodies={"blade_1": (["O02@0035@00001"], .045, 1.), "blade_2": (["O02@0035@00002"], .045, 1.),
                "paper_1": (["O02@0056@00001"], .02, 1.), "paper_2": (["O02@0056@00002"], .02, 1.)},
        hinges=[("blade_1", "blade_2")], note="The paper is rigid and consists of two pieces from the start."),
}


def closed(mesh):
    """The mesh without the duplicate vertices at the seams of its texture."""
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces)
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    return mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case", choices=CASES)
    case = parser.parse_args().case
    spec, root = CASES[case], os.environ["H2R_OAKINK2_ROOT"]
    reference, arrays = dataset.read_sequence(root, spec["sequence"], *spec["window"])
    order = reference["object_geometry"]["part_order"]
    pose = lambda uid: (arrays["part_pos_m"][:, order.index(uid)], arrays["part_quat_wxyz"][:, order.index(uid)])  # noqa: E731

    parts, bodies, pieces = {}, {}, {}
    for name, (objects, mass, scale) in spec["bodies"].items():
        position, quat = pose(objects[0])
        turn = Rotation.from_quat(quat, scalar_first=True)
        meshes = []
        for uid in objects:
            mesh = load_mesh(mesh_path(root, uid)).process()
            if uid != objects[0]:  # joined at the median relative pose
                other = pose(uid)
                relative = turn.inv() * Rotation.from_quat(other[1], scalar_first=True)
                offset = turn.inv().apply(other[0] - position)
                mean = relative.mean()
                moved = np.degrees((mean.inv() * relative).magnitude())
                print(f"{uid} joined to {objects[0]}: moves {1000 * np.linalg.norm(offset - np.median(offset, 0), axis=1).max():.1f} mm,"
                      f" {moved.max():.1f} deg in the recording")
                mesh.apply_transform(np.block([[mean.as_matrix(), np.median(offset, 0)[:, None]], [np.zeros(3), 1]]))
            meshes.append(mesh)
        pieces[name] = meshes
        mesh = trimesh.util.concatenate(meshes)
        mesh.visual = trimesh.visual.ColorVisuals(mesh)
        mesh.apply_scale(scale)
        center = mesh.bounds.mean(0)
        mesh.vertices = center + (mesh.vertices - center) * spec.get("shrink", {}).get(name, 1.)  # about its own center
        parts[name] = (position, quat, mesh)
        solid = meshes[0].copy()
        solid.apply_scale(scale)
        bodies[name] = body(solid, mass, "Nominal mass for its kind; inertia of the uniform solid mesh")
    for name, index, tool, clearance in spec.get("carve", []):  # needs the package manifold3d
        # Remove the space that `tool` passes through, widened by `clearance`, from one of the joined objects.
        turn = Rotation.from_quat(parts[name][1], scalar_first=True).inv()
        relative = turn * Rotation.from_quat(parts[tool][1], scalar_first=True)
        offset = turn.apply(parts[tool][0] - parts[name][0])
        solid, tool_mesh = (closed(m) for m in (pieces[name][index], parts[tool][2]))
        count, before = len(offset), solid.volume
        center = parts[tool][2].center_mass
        widen = np.where(np.arange(3) == np.argmax(tool_mesh.extents), 1., clearance)  # not deeper, only wider
        for frame in np.linspace(count // 5, count - 1, 25).astype(int):
            cutter = trimesh.Trimesh((tool_mesh.vertices - center) * widen + center, tool_mesh.faces)
            cutter.apply_transform(np.block([[relative[frame].as_matrix(), offset[frame][:, None]], [np.zeros(3), 1]]))
            solid = trimesh.boolean.difference([solid, cutter], engine="manifold")
        print(f"carved {name}: volume {1e6 * before:.0f} to {1e6 * solid.volume:.0f} cm3")
        pieces[name][index] = solid
        mesh = trimesh.util.concatenate(pieces[name])
        mesh.visual = trimesh.visual.ColorVisuals(mesh)
        parts[name] = (*parts[name][:2], mesh)
    joints = {}
    for parent, child in spec.get("hinges", []):
        joints[f"{child}_hinge"], deviation, projected = fit_hinge(parts[parent][:2], parts[child][:2], parts=(parent, child))
        parts[child] = (*projected, parts[child][2])
        print(f"hinge {parent}-{child}: deviates {1000 * deviation[0]:.1f} mm, {deviation[1]:.1f} deg from the recording; "
              "limits", joints[f"{child}_hinge"]["limits_rad"])

    hands = {side: {key: arrays[f"{side}_mano_{key}"] for key in ("quat", "trans", "shape")} for side in ("left", "right")}
    # which objects of the recording are left out, and how far they move
    used = {uid for objects, _, _ in spec["bodies"].values() for uid in objects}
    print("left out:", {uid: f"{1000 * np.ptp(pose(uid)[0], axis=0).max():.0f} mm" for uid in order if uid not in used})
    origin = f"OakInk2 {spec['sequence']}, frames {spec['window'][0]}-{spec['window'][1]} at 120 Hz"
    write_clip(Path(os.environ["H2R_CLIP_ROOT"]) / case, hz=dataset.SOURCE_HZ, parts=parts, source=origin,
               hands={side: {f"mano_{key}": value for key, value in hand.items()} for side, hand in hands.items()},
               hand_source="16 wxyz rotations with a flat mean; wrist translation")
    points = [position[::10] for position, _, _ in parts.values()]
    start = [Rotation.from_quat(quat[0], scalar_first=True).apply(mesh.vertices) + position[0] for position, quat, mesh in parts.values()]
    print("lowest points at the start (mm):", {name: round(1000 * float(p[:, 2].min()), 1) for name, p in zip(parts, start)})
    for hand in hands.values():
        points.append(mano.decode(os.environ["H2R_MANO_ROOT"], "left", hand["quat"][::30], hand["trans"][::30],
                                  hand["shape"])["vertices_m"].reshape(-1, 3))
    children = {child for _, child in spec.get("hinges", [])}
    build_yaml(GALLERY / "cases" / case / "build.yaml", profile=case, sequence=case, hands=["left", "right"], bodies=bodies,
               window=(0, len(arrays["time_s"])), points=np.concatenate(points + start), height=spec.get("table", 0.),
               margin=.05, joints=joints, roots=[name for name in bodies if name not in children], scoring=list(bodies),
               supports={name: dict(pos_m=[*center, top - thickness / 2], quat_wxyz=[1., 0., 0., 0.], size_m=[*size, thickness],
                                    basis="Inferred from the constant height of the objects on it")
                         for name, (center, size, top, thickness) in spec.get("supports", {}).items()},
               extra=dict(collision_check=dict(enabled=True, max_penetration_m=spec.get("penetration", .01)), **spec.get("extra", {})),
               evidence=dict(source=origin, note=spec["note"], table="Table top at the source's height 0"))


if __name__ == "__main__":
    main()
