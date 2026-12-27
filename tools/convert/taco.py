"""Two-handed use of a tool on an object from TACO (Liu et al., CVPR 2024), license CC BY 4.0.

    H2R_TACO_ROOT=... H2R_MANO_ROOT=... python tools/convert/taco.py stir_fry

writes cases/<case>/build.yaml; the TACO reader of h2r-bench does the rest. Download the dataset as described in
docs/datasets/taco.md there. CASES: triplet, sequence, mass of the tool and of the target in kg.
"""

import argparse
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from common import GALLERY, body, build_yaml
from h2r_bench.preprocess.quality import VALIDITY_DEFAULTS
from h2r_bench.preprocess.taco import load_mesh, mesh_path, read_sequence

CASES = {
    "screw_toy": ("(screw, screwdriver, toy)", "20231102_067", .1, .3),
    "stir_fry": ("(stir-fry, spatula, pan)", "20231013_013", .08, .6),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case")
    parser.add_argument("--sequence", help="another sequence of the same triplet")
    args = parser.parse_args()
    root = Path(os.environ["H2R_TACO_ROOT"])
    triplet, sequence, *masses = CASES[args.case]
    sequence = args.sequence or sequence
    config = dict(triplet=triplet, sequence=sequence, start=0, end=None, quality=dict(validity=VALIDITY_DEFAULTS))
    reference, arrays = read_sequence(root, config, Path(os.environ["H2R_MANO_ROOT"]))
    names = reference["object_geometry"]["part_order"]
    bodies, points, lowest = {}, [arrays[f"{side}_mano_trans"] for side in ("left", "right")], []
    for i, (role, uid, mass) in enumerate(zip(("tool", "target"), names, masses)):
        mesh = load_mesh(mesh_path(root, uid))
        turn = Rotation.from_quat(arrays["part_quat_wxyz"][:, i], scalar_first=True)
        ends = [turn[f].apply(mesh.vertices) + arrays["part_pos_m"][f, i] for f in (0, -1)]
        lowest.append([float(p[:, 2].min()) for p in ends])
        points += ends
        bodies[role] = dict(source_id=uid, **body(mesh.process(), mass, "Nominal mass for its kind; inertia of the uniform solid mesh"))
        print(role, uid, "size mm", (mesh.extents * 1000).round(), "lowest at start and end", np.round(lowest[-1], 4), "turned %.0f deg"
              % np.degrees((turn[1:] * turn[:-1].inv()).magnitude().sum()))
    build_yaml(GALLERY / "cases" / args.case / "build.yaml", dataset="taco", profile=args.case, sequence=sequence,
               hands=["left", "right"], bodies=bodies, window=(0, len(arrays["time_s"])), points=np.concatenate(points),
               height=min(min(pair) for pair in lowest), margin=.05,
               extra=dict(triplet=triplet, subject="v1", collision_check=dict(enabled=True, max_penetration_m=.015),
                          collision_overrides={names[1]: dict(max_convex_hull=64)} if args.case == "stir_fry" else {}),
               evidence=dict(source=f"TACO v1 {triplet}/{sequence}", table="Lowest object point at the start and the end"))


if __name__ == "__main__":
    main()
