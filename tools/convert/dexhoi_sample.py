"""The fast pen spinning on the project page of DexHOI (Cui et al., 2026), license CC BY-NC 4.0.

    curl -LO https://dexhoi27.github.io/static/atlas/pen-spinning-scene.js
    H2R_MANO_ROOT=... H2R_CLIP_ROOT=... python tools/convert/dexhoi_sample.py pen-spinning-scene.js pen_spin_fast

This clip is not in the dataset that dexhoi.py reads. The page has the surface of an MHR hand and the pose of the pen at
200 Hz, in the frame of a camera. The MANO hand is fitted to landmarks of that surface. The clip begins and ends in the
middle of the motion.
"""

import argparse
import base64
import gzip
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from common import GALLERY, body, build_yaml, write_clip
from dexhoi import PEN_MASS, lathe
from fit_mano import fit
from h2r_io import mano

HZ = 100.  # of the clip
GRAVITY = (.0242, .7520, .6588)  # in the frame of camera 06, from the camera layout on the project page
# Vertices of the MHR hand around the 21 landmarks (wrist, then thumb to little finger from base to tip). The joints are the
# borders between the parts of the surface that move rigidly.
LANDMARKS = [[16], [47, 100, 503, 887], [252, 299, 342, 346], [580, 586, 621, 635], [761], [506, 509, 514, 851], [2083,
             2089, 2093, 2100], [2179, 2187, 2189, 2199], [2361], [516, 534, 792, 852], [1166, 1171, 1177, 1183], [1261,
             1269, 1272, 1280], [1424], [520, 532, 792, 856], [1450, 1453, 1458, 1475], [1534, 1576, 1587, 1624], [1748],
             [322, 526, 798, 802], [987, 1769, 1780, 1781], [1857, 1863, 1883, 1892], [2048]]


def read(path):
    """Hand surface (T,V,3) and objects (vertices, poses (T,4,4)) of a sample, in metres in the camera frame."""
    text = path.read_text()
    packet = json.loads(text[text.index("=") + 1:].strip().rstrip(";"))
    raw = gzip.decompress(base64.b64decode(packet["data"]))
    array = lambda kind, place: np.frombuffer(raw, kind, place[1], place[0])  # noqa: E731
    hand, count = packet["hand"], packet["frameCount"]
    steps = np.cumsum(array("<u2", hand["deltas"]).reshape(count, -1).astype(np.uint32), 0).astype(np.uint16)
    objects = [(np.array(item["low"]) + array("<u2", item["positions"]).reshape(-1, 3) * item["scale"],
                array("<f4", item["poses"]).reshape(count, 4, 4).transpose(0, 2, 1).astype(float)) for item in packet["objects"]]
    return 400 / packet["step"], np.array(hand["origin"]) + steps.reshape(count, -1, 3) * hand["quantum"], objects


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sample", type=Path)
    parser.add_argument("case")
    args = parser.parse_args()
    hz, surface, objects = read(args.sample)  # the pen consists of three objects that move together
    pose = objects[0][1]

    up = -np.array(GRAVITY) / np.linalg.norm(GRAVITY)
    right = np.cross(np.cross(up, [1, 0, 0]), up)
    world = np.stack([right / np.linalg.norm(right), np.cross(up, right / np.linalg.norm(right)), up])
    middle = pose[:, :3, 3].mean(0)
    grid, times = np.arange(len(surface)) / hz, np.arange(0, (len(surface) - 1) / hz, 1 / HZ)
    at = lambda x: np.stack([np.interp(times, grid, column) for column in x.reshape(len(x), -1).T], 1).reshape(-1, *x.shape[1:])  # noqa: E731
    position = at((pose[:, :3, 3] - middle) @ world.T)
    turn = Slerp(grid, Rotation.from_matrix(world @ pose[:, :3, :3]))(times)
    landmarks = at(np.stack([((surface - middle) @ world.T)[:, ids].mean(1) for ids in LANDMARKS], 1))

    mesh = lathe(np.concatenate([vertices for vertices, _ in objects]))
    radius, half = .0068, mesh.extents[1] / 2
    pen = body(mesh, PEN_MASS, "Nominal mass of a pen for pen spinning; inertia of the uniform solid mesh", (radius, half - radius, 1))
    pen["collision_primitive"]["basis"] = "Capsule with the radius of the middle part and the full length; the ends are 2 mm thicker"
    model = os.environ["H2R_MANO_ROOT"]
    # The source is smooth and the fingers are fast: a quarter of the rate makes the smoothing of the fit 256 times weaker.
    hand, report = fit(model, "right", landmarks, [(position, turn.apply([0, 1, 0]), half - radius, radius)], hz=HZ / 4,
                       threads=int(os.environ.get("OMP_NUM_THREADS", 16)))
    vertices = mano.decode(model, "right", hand["mano_quat"], hand["mano_trans"], hand["mano_shape"])["vertices_m"]
    print(args.case, report, f"{len(times) / HZ:.2f} s")
    origin = "DexHOI, sample pen-spinning of dexhoi27.github.io"
    write_clip(Path(os.environ["H2R_CLIP_ROOT"]) / args.case, hz=HZ, hands={"right": hand}, source=origin,
               parts={"pen": (position, turn.as_quat(scalar_first=True), mesh)},
               hand_source="Fitted to 21 landmarks of the MHR hand of the source (tools/convert/dexhoi_sample.py)")
    points = np.concatenate([vertices[::10].reshape(-1, 3), *(position + s for s in mesh.bounds)])
    build_yaml(GALLERY / "cases" / args.case / "build.yaml", profile=args.case, sequence=args.case, hands=["right"], bodies={"pen": pen},
               window=(0, len(times)), points=points,
               evidence=dict(source=origin, mano_fit=report["tip_error_mm"],
                             table="The table of the source is not used: nominal floor 0.30 m below the lowest point"))


if __name__ == "__main__":
    main()
