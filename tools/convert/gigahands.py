"""Playing instruments from GigaHands (Fu et al., CVPR 2025), license CC BY-NC 4.0 (not for commercial use).

    H2R_MANO_ROOT=... H2R_CLIP_ROOT=... python tools/convert/gigahands.py <data> flute

<data> holds files of https://huggingface.co/datasets/freddie007/GigaHands: meshes/<name>.obj from
object_meta/17_instruments, poses/<object>_p052-instrument_<sequence>.json (the optimized_pose.json of
object_poses/17_instruments), and hands/keypoints_3d_mano_align, the folder of hand_poses/p052-instrument.tar.gz.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from common import GALLERY, body, build_yaml, write_clip
from fit_mano import fit
from h2r_io import mano

HZ = 30.
# case: object, mesh, sequence, frames, mass in kg
CASES = {
    "flute": ("flute_scan", "flute.obj", "0009", (0, None), .4),
    "ukulele": ("ukelele_scan", "ukelele-simplified.obj", "0043", (0, None), .45),
    "ukulele_chords": ("ukelele_scan", "ukelele-simplified.obj", "0041", (0, None), .45),
    "zither": ("zither_scan", "zither.obj", "0082", (0, None), 1.),
    "otamatone": ("otamatone_scan", "otamatone.obj", "0053", (0, None), .25),
    "keyboard": ("keyboard_scan", "keyboard-simplified.obj", "0062", (0, None), 1.5),
}


def up_direction(root):
    """The session stands on one table; the keyboard lies on it, so its thin axis is vertical."""
    pose = json.loads((root / "poses/keyboard_scan_p052-instrument_0062.json").read_text())
    mesh = trimesh.load(root / "meshes/keyboard-simplified.obj", force="mesh", process=False)
    transform = trimesh.bounds.oriented_bounds(mesh)[0]
    extents = mesh.copy().apply_transform(transform).extents
    turn = Rotation.from_quat(pose["000100"]["mesh_rotation"], scalar_first=True)
    up = turn.apply(transform[np.argmin(extents), :3])
    centre = turn.apply(mesh.bounds.mean(0)) + pose["000100"]["mesh_translation"][0]
    hands = np.array(json.loads((root / "hands/keypoints_3d_mano_align/062.json").read_text()))
    return up if (hands.mean((0, 1)) - centre) @ up > 0 else -up


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("case", choices=CASES)
    args = parser.parse_args()
    name, file, sequence, window, mass = CASES[args.case]
    up = up_direction(args.data)
    world = Rotation.align_vectors([[0, 0, 1]], [up])[0]
    poses = json.loads((args.data / f"poses/{name}_p052-instrument_{sequence}.json").read_text())
    keypoints = np.array(json.loads((args.data / f"hands/keypoints_3d_mano_align/{sequence[1:]}.json").read_text()))
    count = min(len(poses), len(keypoints))
    window = slice(window[0], window[1] or count)
    position = np.array([poses[f"{i:06d}"]["mesh_translation"][0] for i in range(count)])[window]
    turn = Rotation.from_quat([poses[f"{i:06d}"]["mesh_rotation"] for i in range(count)], scalar_first=True)[window]
    # The markerless object track jitters by a few millimetres: smooth it with 1.5 frames.
    relative = (turn[0].inv() * turn).as_rotvec()
    turn = world * turn[0] * Rotation.from_rotvec(gaussian_filter1d(relative, 1.5, axis=0))
    position = world.apply(gaussian_filter1d(position, 1.5, axis=0))
    mesh = trimesh.load(args.data / "meshes" / file, force="mesh")
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)

    samples = cKDTree(trimesh.sample.sample_surface(mesh, 50000, seed=0)[0])
    model, hands, points = os.environ["H2R_MANO_ROOT"], {}, []
    for index, side in enumerate(("left", "right")):
        landmarks = world.apply(keypoints[window, 21 * index:21 * index + 21].reshape(-1, 3)).reshape(-1, 21, 3)
        hands[side], report = fit(model, side, landmarks, hz=HZ, offsets=.05)
        vertices = mano.decode(model, side, *(hands[side][k] for k in ("mano_quat", "mano_trans", "mano_shape")))["vertices_m"]
        points.append(vertices[::10].reshape(-1, 3))
        local = np.stack([turn[i].inv().apply(vertices[i] - position[i]) for i in range(0, len(position), 15)])
        distance = samples.query(local[:, ::3].reshape(-1, 3))[0].reshape(len(local), -1)
        print(args.case, side, report["tip_error_mm"], "closest surface distance mm:", (distance.min(1) * 1000).round(1).tolist())
    surface = np.stack([turn[i].apply(mesh.vertices[::20]) + position[i] for i in range(0, len(position), 10)])
    print("up", up.round(3), "frames", len(position), "size mm", (mesh.extents * 1000).round(), "lowest object point",
          surface[..., 2].min().round(3), "travel mm", (np.ptp(position, 0) * 1000).round())
    origin = f"GigaHands p052-instrument sequence {sequence} ({name})"
    write_clip(Path(os.environ["H2R_CLIP_ROOT"]) / args.case, hz=HZ, hands=hands, source=origin,
               parts={"instrument": (position, turn.as_quat(scalar_first=True), mesh)},
               hand_source="Fitted to keypoints_3d_mano_align of the source (tools/fit_mano.py)")
    build_yaml(GALLERY / "cases" / args.case / "build.yaml", profile=args.case, sequence=args.case, hands=list(hands),
               bodies={"instrument": body(mesh, mass, "Nominal mass for its kind; inertia of the uniform solid mesh")},
               window=(0, len(position)), points=np.concatenate([*points, surface.reshape(-1, 3)]),
               extra=dict(collision_overrides={"instrument": dict(threshold=.005, max_convex_hull=128)}),
               evidence=dict(source=origin, table="Nominal floor 0.30 m below the lowest point; the instrument is held"))


if __name__ == "__main__":
    main()
