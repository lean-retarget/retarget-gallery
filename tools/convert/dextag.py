"""Tool use with a marker pen or a hammer from DexTaG (Yang et al., 2026), recorded with a tactile glove, MIT license.

    unzip dextag_trajectories.zip          # linked in github.com/UMass-Embodied-AGI/DexTaG
    H2R_MANO_ROOT=... H2R_CLIP_ROOT=... python tools/convert/dextag.py <unzipped>/hammer_mixed/pickles_filtered 20260201_165609_857188 hammer

The data has the human fingertips, and the wrist and the joints of a Wuji hand that follows the human. The MANO hand is
fitted to the fingertips, with the joints of the Wuji hand as weak hints for the rest. The object poses come from video,
so they are smoothed, and held still while the object lies on the table.

The recorded hand and object do not fit exactly. While the glove feels a contact, that fingertip is about 16 mm away from
the pen and 9 mm from the hammer (medians). The hand cannot pick up the thin pen like this, so for the pen the object is
raised to the table of the source (z = 0), and the fingertips are moved to its surface while the glove feels a contact.
"""

import argparse
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
import trimesh

from common import GALLERY, body, build_yaml, write_clip
from fit_mano import fit
from h2r_io import mano
import safe_pickle

HZ, STEP = 60, 2  # of the source; every second frame is kept
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# Mass from the environment of DexTaG; capsules along the object that the fitted hand stays out of: centre, axis, half length,
# radius (m); whether the fingertips are moved to the object.
OBJECTS = {"marker_pen_scanned": ("pen", .03, [((0, 0, 0), (0, 1, 0), .057, .008)], True),
           "hammer_scanned": ("hammer", .25, [((-.003, -.02, 0), (0, 1, 0), .105, .009), ((0, .108, 0), (1, 0, 0), .04, .012)], False)}
# Rows and columns of the fingertips in the tactile map (tactile_pixel_mapping_v5.json of DexTaG), and its noise level.
TOUCH, NOISE = [(10, 14, 0, 4), (19, 22, 6, 10), (20, 23, 14, 18), (19, 22, 23, 25), (16, 18, 27, 31)], 60
# palm_link -> joint origins of the first-generation Wuji hand (right.urdf of DexTaG): xyz, rpy, axis
WUJI = [
    [((.00852444, .0205754, .02871195), (-1.32802444, -.37161353, -.73070047), (0, 1, 0)),
     ((-.0047549, -.00601914, .0141321), (-.57427503, -.23677348, 1.8033977), (0, -1, 0)),
     ((.00026671, -.0009915, .03316562), (.04904945, .01731124, -1.90854043), (0, 1, 0)), ((0, -.00005, .029), (0, 0, 0), (0, 1, 0))],
    *([(xyz, rpy, (0, 1, 0)), ((.0022, 0, .004), (0, 0, 0), (-1, 0, 0)), ((-.0046, .0000156, .0366177), (0, 0, 0), (0, 1, 0)),
       ((0, 0, .029), (0, 0, 0), (0, 1, 0))] for xyz, rpy in (
        ((-.00587009, .02943386, .09191653), (-.11114251, -.07113925, -.21822484)), ((-.01045972, .00746146, .08954351), (-.00048411, -.08726647, .00058387)),
        ((-.00766486, -.01371224, .08442869), (.0899414, -.08343550, .04712663)), ((-.00226865, -.03400111, .07428134), (.19205043, -.09251724, .15767282))))]


def wuji_joints(position, turn, angles):
    """World positions (T, 5, 3, 3) of the three joints of every finger, from its base to its tip."""
    result = np.empty((len(position), 5, 3, 3))
    for finger, chain in enumerate(WUJI):
        rotation, origin, points = turn, position, []
        for joint, (xyz, rpy, axis) in enumerate(chain):
            origin = origin + rotation.apply(xyz)
            rotation = rotation * Rotation.from_euler("xyz", rpy) * Rotation.from_rotvec(angles[:, 4 * finger + joint, None] * np.array(axis, float))
            points.append(origin)
        result[:, finger] = np.stack([points[i] for i in (0, 2, 3)], 1)
    return result


def steady(position, quat, sigma=2.5, blend=15):
    """Smooth poses of the object, constant before it is first moved and after it is put down."""
    quat = quat * np.cumprod(np.where(np.r_[1., (quat[1:] * quat[:-1]).sum(-1)] < 0, -1., 1.))[:, None]
    values = np.c_[position, quat]
    smooth = gaussian_filter1d(values, sigma, axis=0, mode="nearest")
    for part in (slice(None), slice(None, None, -1)):  # the beginning, then the end
        view, source = smooth[part], values[part]
        rest = source[:20].mean(0)
        turn = 2 * np.degrees(np.arccos(np.clip(np.abs(view[:, 3:] @ rest[3:]) / np.linalg.norm(view[:, 3:], axis=1) / np.linalg.norm(rest[3:]), 0, 1)))
        moved = np.flatnonzero((np.linalg.norm(view[:, :3] - rest[:3], axis=1) > .005) | (turn > 4))[0]
        share = np.clip((moved - np.arange(len(view))) / blend, 0, 1)[:, None]
        share = share * share * (3 - 2 * share)
        view[:] = share * rest + (1 - share) * view
    return smooth[:, :3], smooth[:, 3:] / np.linalg.norm(smooth[:, 3:], axis=1, keepdims=True)


def touch(tips, tactile, position, turn, mesh, gap=.004, limit=.025, sigma=6):
    """Displacements (T, 5, 3) that bring the fingertips to the surface of the object while the glove feels a contact.

    They fade in and out over about 0.2 s and are averaged over the frames with a contact.
    """
    result = np.zeros_like(tips)
    for finger, (top, bottom, left, right) in enumerate(TOUCH):
        contact = tactile[:, top:bottom + 1, left:right + 1].max((1, 2)) >= NOISE
        surface, distance, _ = trimesh.proximity.closest_point(mesh, turn.inv().apply(tips[:, finger] - position))
        toward = position + turn.apply(surface) - tips[:, finger]
        step = toward * (np.clip(distance - gap, 0, limit) / np.maximum(distance, 1e-6))[:, None]
        weight = gaussian_filter1d(contact.astype(float), sigma)
        mean = gaussian_filter1d(step * contact[:, None], sigma, axis=0) / np.maximum(weight, 1e-3)[:, None]
        result[:, finger] = mean * np.clip(weight / .5, 0, 1)[:, None]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("clip")
    parser.add_argument("case")
    parser.add_argument("--margin", type=float, nargs=2, default=(1.2, .6), help="seconds kept before the object is lifted and after")
    args = parser.parse_args()
    data = safe_pickle.load(args.folder / f"{args.clip}.pkl")
    source_id, side = data["metadata"]["obj_id"], data["metadata"]["hand_side"]
    name, mass, solids, close = OBJECTS[source_id]
    mesh = trimesh.load(args.folder / f"{source_id}_collision.obj", force="mesh")
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    mesh = max(mesh.split(only_watertight=True), key=lambda m: m.volume)  # the scan of the pen has loose fragments
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces)
    pose = data["object_trajectory"]["pose_matrices"]
    position, quat = steady(pose[:, :3, 3], Rotation.from_matrix(pose[:, :3, :3]).as_quat(scalar_first=True))
    turn = Rotation.from_quat(quat, scalar_first=True)
    lowest = np.array([(r.apply(mesh.vertices[::3]) + p)[:, 2].min() for r, p in zip(turn, position)])
    if close:
        position, lowest = position - [0, 0, lowest[0]], lowest - lowest[0]
    height = lowest[0]
    lifted = np.flatnonzero(lowest > height + .01)
    window = slice(max(0, lifted[0] - round(args.margin[0] * HZ)), min(len(pose), lifted[-1] + round(args.margin[1] * HZ)), STEP)

    hand = data["hand_trajectory"]
    joints = wuji_joints(hand["wrist_positions"], Rotation.from_rotvec(hand["wrist_rotations_aa"]), hand["dof_positions"].astype(float))
    tips = np.stack([data["mano_reference"]["finger_joints"][f"{finger}_tip"] for finger in FINGERS], 1)
    if close:
        moved = touch(tips, data["tactile_map"], position, turn, mesh)
        print("fingertips moved, mm, 95%:", (1000 * np.percentile(np.linalg.norm(moved, axis=-1), 95, axis=0)).round(1).tolist())
        tips, joints = tips + moved, joints + moved[:, :, None] * np.array([0, .5, 1])[:, None]  # the joints follow their fingertip
    landmarks = np.concatenate([hand["wrist_positions"][:, None], np.concatenate([joints, tips[:, :, None]], 2).reshape(-1, 20, 3)], 1)
    weights = np.full(21, .15)
    weights[[4, 8, 12, 16, 20]] = 3.
    position, quat, turn, landmarks = position[window], quat[window], turn[window], landmarks[window]
    model = os.environ["H2R_MANO_ROOT"]
    capsules = [(position + turn.apply(centre), turn.apply(axis), half, radius) for centre, axis, half, radius in solids]
    fitted, report = fit(model, side, landmarks, capsules, weights=weights, hz=HZ / STEP)
    vertices = mano.decode(model, side, fitted["mano_quat"], fitted["mano_trans"], fitted["mano_shape"])["vertices_m"]
    print(args.case, report, "table", round(height, 4), "object below the table, mm:", round(1000 * (height - lowest.min()), 1),
          "hand below the table, mm:", round(1000 * (height - vertices[..., 2].min()), 1), "frames", len(position))
    origin = f"DexTaG, dextag_trajectories.zip, {args.folder.parent.name}/{args.clip}"
    write_clip(Path(os.environ["H2R_CLIP_ROOT"]) / args.case, hz=HZ / STEP, hands={side: fitted}, source=origin, parts={name: (position, quat, mesh)},
               hand_source="Fitted to 5 fingertips and the joints of a Wuji hand (tools/convert/dextag.py); the source has no MANO hand")
    points = np.concatenate([vertices[::5].reshape(-1, 3), position])
    build_yaml(GALLERY / "cases" / args.case / "build.yaml", profile=args.case, sequence=args.case, hands=[side],
               bodies={name: body(mesh, mass, "Mass from the environment of the source; inertia of the uniform solid mesh")},
               window=(0, len(position)), points=points, height=height, margin=.1,
               evidence=dict(source=origin, mano_fit=report["tip_error_mm"], table="Lowest point of the resting object"))


if __name__ == "__main__":
    main()
