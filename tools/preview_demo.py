"""Contact sheet of a human demonstration, to check a case before training. Runs with the Python of h2r-bench.

    MUJOCO_GL=egl python tools/preview_demo.py cases/<case>/demo sheet.jpg [--azimuth 90 --elevation -30]
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("demo", type=Path)
    parser.add_argument("output")
    parser.add_argument("--azimuth", type=float, default=90.)
    parser.add_argument("--elevation", type=float, default=-30.)
    parser.add_argument("--frames", type=int, default=12)
    args = parser.parse_args()
    scene = json.loads((args.demo / "scene.json").read_text())
    reference = json.loads((args.demo / "reference.json").read_text())
    with np.load(args.demo / "reference.npz", allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    order, sides = reference["object_geometry"]["part_order"], reference["task"]["hand_sides"]
    points = np.concatenate([arrays[f"{side}_vertices_m"][:, ::30].reshape(-1, 3) for side in sides]
                            + [arrays["part_pos_m"].reshape(-1, 3)])
    low, high = np.percentile(points, 5, axis=0), np.percentile(points, 95, axis=0)
    camera = mujoco.MjvCamera()
    camera.lookat[:], camera.distance = (low + high) / 2, 1.5 * np.linalg.norm(high - low) + .1
    camera.azimuth, camera.elevation = args.azimuth, args.elevation
    option = mujoco.MjvOption()
    option.geomgroup[:] = 1
    option.geomgroup[5] = 0
    tiles = []
    for frame in np.linspace(0, len(arrays["time_s"]) - 1, args.frames).astype(int):
        spec = mujoco.MjSpec.from_file(str(args.demo / "scene.xml"))
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                         width=32, height=192, rgb1=[1, 1, 1], rgb2=[1, 1, 1])
        spec.visual.headlight.ambient, spec.visual.headlight.diffuse = [.45] * 3, [.6] * 3
        for side in sides:
            spec.add_mesh(name=side, uservert=arrays[f"{side}_vertices_m"][frame].ravel(),
                          userface=arrays[f"{side}_faces"].ravel())
            spec.worldbody.add_geom(name=side, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=side, contype=0, conaffinity=0,
                                    rgba=[.93, .76, .66, 1] if side == "right" else [.75, .8, .93, 1])
        model = spec.compile()
        data = mujoco.MjData(model)
        for item in scene["interaction_objects"].values():
            column = order.index(item["root"]["part"])
            if item["root"]["joint"]:
                data.joint(item["root"]["joint"]).qpos[:] = np.r_[arrays["part_pos_m"][frame, column],
                                                                   arrays["part_quat_wxyz"][frame, column]]
            for joint in item["joints"].values():
                data.joint(joint["mjcf_name"]).qpos[:] = arrays[joint["reference_key"]][frame]
        for geom in range(model.ngeom):  # collision shapes, except the environment
            if (model.geom_contype[geom] or model.geom_conaffinity[geom]) and model.geom_bodyid[geom]:
                model.geom_group[geom] = 5
            if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE:
                model.geom_group[geom] = 5
        mujoco.mj_forward(model, data)
        with mujoco.Renderer(model, 360, 440) as renderer:
            renderer.update_scene(data, camera, option)
            image = Image.fromarray(renderer.render())
        ImageDraw.Draw(image).text((8, 8), f"{arrays['time_s'][frame]:.1f} s", fill=(200, 0, 0))
        tiles.append(np.asarray(image))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    Image.fromarray(np.vstack(rows)).save(args.output, quality=85)


if __name__ == "__main__":
    main()
