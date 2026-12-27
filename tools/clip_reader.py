"""An h2r-bench dataset reader for demonstrations from anywhere, registered by build_demo.py.

A clip is a directory that one of the scripts in convert/ writes:

    clip.json   hands, hz, parts ({name: mesh file}) and where the clip comes from
    clip.npz    <side>_mano_quat (T,16,4), <side>_mano_trans (T,3), <side>_mano_shape (10,),
                part_pos_m (T,P,3), part_quat_wxyz (T,P,4), parts in the order of clip.json
    meshes/     one closed mesh per part, in metres

The world frame has +Z up. The hands follow the MANO convention of h2r-bench (docs/formats.md): absolute wrist
rotation, flat mean pose, and the wrist joint at mano_trans.
"""

import json
from pathlib import Path

import numpy as np

from h2r_bench.preprocess.appearance import validate_display_material
from h2r_bench.preprocess.bundle import frame_window
from h2r_bench.preprocess.datasets import configured_profile as physical_profile, roots  # noqa: F401  (reader interface)
from h2r_bench.preprocess.mano import metadata as mano_metadata, to_common
from h2r_io.files import sha256, write_json


def _clip(root, config):
    return Path(root) / config["sequence"]


def mesh_paths(root, reference):
    folder = Path(root) / reference["sequence"]
    parts = json.loads((folder / "clip.json").read_text())["parts"]
    return {name: folder / file for name, file in parts.items()}


def load_mesh(path):
    import trimesh

    mesh = trimesh.load(path, force="mesh", process=True)
    if len(mesh.faces) < 4 or not np.isfinite(mesh.vertices).all():
        raise ValueError(f"Not a usable mesh: {path}")
    return mesh


def export_visual(source, mesh, path, *, scale=1.0, fallback=None):
    mesh.export(path, include_texture=False)
    info = dict(format="h2r-mesh-appearance-v1", source_mesh_sha256=sha256(source), mesh_sha256=sha256(path),
                unit_to_m=scale, status="untextured", has_source_material=False, has_vertex_colors=False,
                reason="Appearance is not converted")
    if fallback is not None:
        info.update(display_material=validate_display_material(fallback), display_material_source="benchmark_authored")
    write_json(path.with_suffix(".appearance.json"), info)


def extra_inputs(root, source_paths):
    return {}


def read_sequence(root, config, mano_dir):
    folder = _clip(root, config)
    meta = json.loads((folder / "clip.json").read_text())
    names, hands, hz = list(meta["parts"]), meta["hands"], float(meta["hz"])
    with np.load(folder / "clip.npz", allow_pickle=False) as data:
        source = {name: data[name].astype(float) for name in data.files}
    count = len(source["part_pos_m"])
    start, end = frame_window(config["start"], config["end"], count)
    window, ids = slice(start, end), np.arange(start, end, dtype=np.int64)
    quat = source["part_quat_wxyz"][window]
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    quat[1:] *= np.cumprod(np.where((quat[1:] * quat[:-1]).sum(-1) < 0, -1., 1.), axis=0)[..., None]
    arrays = {"source_frame": ids, "source_time_s": ids / hz, "time_s": (ids - start) / hz,
              "part_pos_m": source["part_pos_m"][window], "part_quat_wxyz": quat}
    if arrays["part_pos_m"].shape != (end - start, len(names), 3) or not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Invalid object poses")
    for side in hands:
        arrays[f"{side}_mano_quat"], arrays[f"{side}_mano_trans"] = to_common(
            mano_dir, side, source[f"{side}_mano_quat"][window], source[f"{side}_mano_trans"][window],
            source[f"{side}_mano_shape"], translation="wrist")
        arrays[f"{side}_mano_shape"] = source[f"{side}_mano_shape"]
    reference = dict(format="retarget-gallery-clip-v1", dataset="clip", dataset_revision=None, subject=None,
        sequence=config["sequence"], object=names[0], status="reference_only", source_frame_range=[start, end],
        source_frame_count=count, stop_exclusive=True, source_hz=hz, reference_hz=hz, speed=1.,
        duration_s=float(arrays["time_s"][-1]),
        frame_convention=dict(source="zero-based frames of the clip", clock_basis="uniform, clip.json hz"),
        coordinates=dict(units="metres", quaternion="wxyz", source_up="+z", benchmark_up="+z",
                         source_to_benchmark=np.eye(4).tolist(), benchmark_to_source=np.eye(4).tolist()),
        mano=mano_metadata(sides=hands, source=meta["hand_source"]),
        object_geometry=dict(part_order=names, source_ids={name: name for name in names}, mesh_unit_to_m=1.),
        inputs={name: dict(path=str((folder / name).resolve()), sha256=sha256(folder / name))
                for name in ("clip.json", "clip.npz")},
        evaluation=None)
    return reference, arrays
