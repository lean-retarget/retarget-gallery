"""Manipulation of articulated objects from ARCTIC (Fan et al., CVPR 2023). The data needs a registration.

    H2R_ARCTIC_ROOT=... python tools/convert/arctic.py s02 scissors_use_01 scissors_right --hands right --window 25 186 \
        --mass .0877 --friction .01 --damping .001

This is the part of the recording that REGRIND (github.com/yunhaif/regrind) uses in data/arctic_demo.
"""

import argparse
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import yaml

from common import GALLERY, body


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("subject")
    parser.add_argument("sequence")
    parser.add_argument("case")
    parser.add_argument("--mass", type=float, help="nominal mass; the inertials of ArtiGrasp without it")
    parser.add_argument("--friction", type=float, default=.03)
    parser.add_argument("--damping", type=float, default=.01)
    parser.add_argument("--margin", type=float, default=.7, help="seconds kept before the object is lifted and after")
    parser.add_argument("--window", type=int, nargs=2, help="first frame and the one after the last; the default keeps the lifted part")
    parser.add_argument("--hands", nargs="+", default=["left", "right"])
    args = parser.parse_args()
    root = Path(os.environ["H2R_ARCTIC_ROOT"])
    motion = np.load(root / "raw_seqs" / args.subject / f"{args.sequence}.object.npy", allow_pickle=False)
    # The recordings begin and end with both hands far away; keep the part from picking up to putting down.
    lifted = np.flatnonzero(motion[:, 6] / 1000 > np.median(motion[:15, 6]) / 1000 + .02)
    start = max(0, lifted[0] - round(30 * args.margin))
    end = min(len(motion), lifted[-1] + round(30 * args.margin))
    motion = motion[start:end]
    folder = root / "meta/object_vtemplates" / args.sequence.split("_")[0]
    meshes = {}
    for part in ("bottom", "top"):
        meshes[part] = trimesh.load_mesh(folder / f"{part}.obj", process=False, skip_materials=True)
        meshes[part].apply_scale(.001)
    turn = Rotation.from_rotvec(motion[:, 1:4])
    hinge = Rotation.from_rotvec(motion[:, :1] * [0, 0, -1])

    def vertices(frame):
        return np.concatenate([turn[frame].apply(meshes["bottom"].vertices),
                               (turn[frame] * hinge[frame]).apply(meshes["top"].vertices)]) + motion[frame, 4:7] / 1000

    height = vertices(0)[:, 2].min()
    resting = np.concatenate([p for p in map(vertices, range(0, len(motion), 10)) if p[:, 2].min() < height + .02])
    low, high = resting.min(0) - .06, resting.max(0) + .06
    number = lambda x: round(float(x), 5) + 0.  # noqa: E731
    content = dict(
        defaults=["/arctic/arctic_defaults@_global_", "_self_"], subject=args.subject, sequence=args.sequence,
        profile=args.case, start=int(args.window[0] if args.window else start),
        end=int(args.window[1] if args.window else end), task=dict(hand_sides=args.hands),
        scene=dict(table=dict(height_m=number(height), center_xy_m=[number(x) for x in (low + high)[:2] / 2],
                              size_xy_m=[number(x) for x in (high - low)[:2]])),
        hinge=dict(friction=args.friction, damping=args.damping),
        evidence=dict(table="Lowest vertex of the first frame; area where the object rests, with a margin of 6 cm"))
    if args.mass:
        volumes = {part: (m if m.is_volume else m.convex_hull).volume for part, m in meshes.items()}
        bodies = {part: body(m, round(args.mass * volumes[part] / sum(volumes.values()), 5),
                             "Nominal mass, shared by volume; inertia of the uniform solid mesh") for part, m in meshes.items()}
        content.update(input=dict(physics_source="benchmark_nominal"), physical=dict(bodies=bodies))
        content["hinge"].update(limits_rad=[number(motion[:, 0].min() - .05), number(motion[:, 0].max() + .05)], armature=0.)
    path = GALLERY / "cases" / args.case / "build.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# @package _global_\n" + yaml.safe_dump(content, sort_keys=False, width=110))
    print(args.case, len(motion), "frames, table", content["scene"]["table"])


if __name__ == "__main__":
    main()
