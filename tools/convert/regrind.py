"""One hand turning a screwdriver, from REGRIND (github.com/yunhaif/regrind), MIT license.

    B=https://raw.githubusercontent.com/yunhaif/regrind/1f38e160d1f78e5ae2935527a6879c5505db48a4
    curl -LO $B/data/zed_mocap_demo/screwdriver/demo_interp_120fps.h5
    curl -LO $B/source/regrind/regrind/assets/screwdriver/screwdriver.obj
    H2R_MANO_ROOT=... H2R_CLIP_ROOT=... python tools/convert/regrind.py <directory of the two files> screwdriver
"""

import argparse
import os
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from common import GALLERY, body, build_yaml, write_clip
from fit_mano import ORDER, fit
from h2r_io import mano

HZ, MASS = 30., .1233


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("case")
    parser.add_argument("--side", default="right")
    args = parser.parse_args()
    with h5py.File(args.folder / "demo_interp_120fps.h5", "r") as data:
        landmarks = data["mano_joint_coords"][()].astype(float)[:, ORDER]
        position, quat = data["obj_pos"][()].astype(float), data["obj_quat"][()].astype(float)
    mesh = trimesh.load(args.folder / "screwdriver.obj", force="mesh")
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)
    model = os.environ["H2R_MANO_ROOT"]
    hand, report = fit(model, args.side, landmarks, hz=HZ)
    turn = Rotation.from_quat(quat, scalar_first=True)
    lowest = np.array([(r.apply(mesh.vertices) + p)[:, 2].min() for r, p in zip(turn, position)])
    vertices = mano.decode(model, args.side, hand["mano_quat"], hand["mano_trans"], hand["mano_shape"])["vertices_m"]
    print(args.case, args.side, report, "lowest object point mm, every 1 s:", (lowest[::30] * 1000).round(0).tolist(),
          "lowest hand point mm", round(1000 * vertices[..., 2].min(), 1))
    origin = "REGRIND 1f38e160, data/zed_mocap_demo/screwdriver"
    write_clip(Path(os.environ["H2R_CLIP_ROOT"]) / args.case, hz=HZ, hands={args.side: hand}, source=origin,
               parts={"screwdriver": (position, quat, mesh)},
               hand_source="Fitted to 21 joint positions (tools/fit_mano.py); the source has no MANO parameters")
    points = np.concatenate([vertices[::10].reshape(-1, 3), position])
    build_yaml(GALLERY / "cases" / args.case / "build.yaml", profile=args.case, sequence=args.case, hands=[args.side],
               bodies={"screwdriver": body(mesh, MASS, "Mass from the URDF of the source; inertia of the uniform solid mesh")},
               window=(0, len(position)), points=points, height=float(lowest.min()), margin=.1,
               evidence=dict(source=origin, mano_fit=report["tip_error_mm"], table="Lowest point of the screwdriver"))


if __name__ == "__main__":
    main()
