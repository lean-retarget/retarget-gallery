"""Pen spinning from TopoRetarget (Wu et al., CoRL 2026): 40 captures of one hand and one pen, MIT license.

    curl -LO https://github.com/wuji-technology/toporetarget/releases/download/v2026.10.23/toporetarget-assets.zip
    python tools/convert/toporetarget.py <unpacked>/pen_spin/rawdata 03_continuous_multi_axis/clip_002 pen_spin_multi_axis

writes the clip to $H2R_CLIP_ROOT/<case> and cases/<case>/build.yaml. Pauses before and after the motion are cut.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation
import trimesh

from common import GALLERY, body, build_yaml, write_clip
from fit_mano import fit
from h2r_io import mano


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rawdata", type=Path)
    parser.add_argument("clip", help="<group>/<clip>")
    parser.add_argument("case")
    parser.add_argument("--thickness", type=float, default=1., help="scale the diameter of the pen, for a variant")
    args = parser.parse_args()
    group, name = args.clip.split("/")
    index = json.loads((args.rawdata / group / "index.json").read_text())
    entry, side, hz = index["clips"][name], index["handedness"], float(index["fps"])
    with np.load(args.rawdata / group / entry["raw_npz_path"], allow_pickle=False) as data:
        landmarks, pose = data["mediapipe_landmarks_w"].astype(float), data["object_pose_w"].astype(float)
    assets = args.rawdata / group / "assets" / entry["object_asset"]
    mesh = trimesh.load(next(p for p in (assets / "mesh_med.stl", assets / "mesh.stl") if p.is_file()), force="mesh")
    mass = json.loads((assets / "asset.json").read_text())["mass_kg"]
    axis = int(np.argmax(mesh.extents))
    mesh.apply_transform(np.diag([*(1. if i == axis else args.thickness for i in range(3)), 1.]))
    half, radius = mesh.extents[axis] / 2, .0075 * args.thickness  # both pens have a 15 mm shaft
    rotation = Rotation.from_quat(pose[:, 3:], scalar_first=True)
    along = rotation.apply(np.eye(3)[axis])

    speed = uniform_filter1d(np.r_[0, (rotation[1:] * rotation[:-1].inv()).magnitude()] * hz, int(hz / 2))
    moving = np.flatnonzero(speed > .3)
    start, end = max(0, moving[0] - int(hz / 2)), min(len(pose), moving[-1] + int(hz / 2) + 1)

    model = os.environ["H2R_MANO_ROOT"]
    hand, report = fit(model, side, landmarks, [(pose[:, :3], along, half - .0075, .0075)])
    print(args.case, report["tip_error_mm"], "frames", start, end, "of", len(pose))
    scaled = "" if args.thickness == 1 else f", diameter of the pen times {args.thickness:g}"
    origin = f"TopoRetarget release v2026.10.23, pen_spin/rawdata/{args.clip}{scaled}"
    write_clip(Path(os.environ["H2R_CLIP_ROOT"]) / args.case, hz=hz, hands={side: hand},
               parts={"pen": (pose[:, :3], pose[:, 3:], mesh)}, source=origin,
               hand_source="Fitted to 21 landmarks (tools/fit_mano.py); the source has no MANO hand")
    vertices = mano.decode(model, side, *(hand[k][start:end] for k in ("mano_quat", "mano_trans")), hand["mano_shape"])
    points = np.concatenate([vertices["vertices_m"].reshape(-1, 3),
                             *(pose[start:end, :3] + s * half * along[start:end] for s in (-1, 1))])
    basis = "Mass from asset.json of the source, which is not a weighing; inertia of the uniform solid mesh"
    build_yaml(GALLERY / "cases" / args.case / "build.yaml", profile=args.case, sequence=args.case, hands=[side],
               bodies={"pen": body(mesh, mass, basis, (radius, half - radius, axis))}, window=(start, end), points=points,
               evidence=dict(source=origin, mano_fit=report["tip_error_mm"],
                             table="The source has no table: nominal floor 0.30 m below the lowest point"))


if __name__ == "__main__":
    main()
