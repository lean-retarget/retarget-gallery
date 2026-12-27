"""Fit the MANO hand to 21 hand landmarks per frame: one hand shape, a smooth pose, and little penetration.

Sources often have landmarks only, while an h2r-bench task needs a MANO hand. Used by the scripts in convert/; it
needs the Python of h2r-bench (smplx, torch) and runs on the CPU, about 1 minute per clip.

Landmarks are in the MediaPipe order: wrist, then thumb, index, middle, ring and little finger from base to tip.
Many captures mark the palm on the skin, not at the joints, so the six palm landmarks get a constant offset.
"""

import numpy as np
from h2r_io import mano
from scipy.spatial.transform import Rotation

# h2r joints (16 MANO joints, tips thumb..little) in MediaPipe order
ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
PALM, TIPS = [0, 1, 5, 9, 13, 17], [4, 8, 12, 16, 20]


def fit(model_dir, side, landmarks, capsules=(), *, weights=None, hz=50., iterations=500, penetration=0.003, offsets=0.002, threads=16):
    """`landmarks` (T,21,3) in metres; `capsules` are (centre (T,3), unit axis (T,3), half length, radius) of objects,
    `weights` (21,) of the landmarks (default 1).

    Returns mano_quat (T,16,4), mano_trans (T,3), mano_shape (10,) in the h2r convention and a report in mm.
    """
    import torch
    from smplx.lbs import batch_rodrigues

    torch.set_num_threads(threads)
    torch.manual_seed(0)
    tensor = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
    landmarks = np.asarray(landmarks, dtype=float)
    count, hand = len(landmarks), mano.model(str(model_dir), side)
    base = np.zeros((1, 16, 4))
    base[..., 0] = 1
    rest = mano.decode(model_dir, side, base, np.zeros((1, 3)), np.zeros(10))["joints_m"][0, ORDER]
    palm = [0, 5, 9, 13, 17]
    start = Rotation.concatenate([Rotation.align_vectors(k[palm] - k[palm].mean(0), rest[palm] - rest[palm].mean(0))[0]
                                  for k in landmarks])
    base, target = tensor(start.as_matrix()), tensor(landmarks)
    turn, pose = torch.zeros(count, 3, requires_grad=True), torch.zeros(count, 45, requires_grad=True)
    trans, shape = target[:, 0].clone().requires_grad_(True), torch.zeros(1, 10, requires_grad=True)
    offset = torch.zeros(6, 3, requires_grad=True)
    weights = tensor(np.ones(21) if weights is None else weights)
    rate = (hz / 50) ** 4  # the weights of the accelerations were chosen at 50 Hz
    solids = [(tensor(c), tensor(a), float(h), float(r)) for c, a, h, r in capsules]

    def surface():
        out = hand(global_orient=turn, hand_pose=pose, betas=shape.expand(count, -1))
        root = out.joints[:, :1]
        vertices = torch.einsum("tij,tvj->tvi", base, out.vertices - root) + trans[:, None]
        joints = torch.einsum("tij,tvj->tvi", base, out.joints[:, :16] - root) + trans[:, None]
        return vertices, torch.cat([joints, vertices[:, list(mano.TIP_VERTEX_IDS)]], 1)[:, ORDER]

    optimizer = torch.optim.Adam([dict(params=[turn, pose], lr=.02), dict(params=[trans, offset], lr=.001),
                                  dict(params=[shape], lr=.03)])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iterations, eta_min=1e-4)
    for step in range(iterations):
        vertices, joints = surface()
        wrist = base @ batch_rodrigues(turn)
        goal = target.clone()
        goal[:, PALM] = target[:, PALM] - torch.einsum("tij,pj->tpi", wrist, offset)
        error = (joints - goal) * 1000
        jerk = (joints[2:] - 2 * joints[1:-1] + joints[:-2]) * 1000
        bend = pose[2:] - 2 * pose[1:-1] + pose[:-2]
        loss = ((weights * (torch.sqrt((error ** 2).sum(-1) + 4) - 2)).mean() + rate * .02 * (jerk ** 2).sum(-1).mean()
                + rate * 2 * (bend ** 2).sum(-1).mean() + .01 * (pose ** 2).sum(-1).mean() + .03 * (shape ** 2).sum()
                + offsets * ((offset * 1000) ** 2).sum(-1).mean())
        if step > iterations // 3:
            for centre, axis, half, radius in solids:
                local = vertices - centre[:, None]
                along = (local * axis[:, None]).sum(-1).clamp(-half, half)
                depth = (radius - (local - along[..., None] * axis[:, None]).norm(dim=-1)) * 1000
                loss = loss + penetration * ((depth - 1).clamp(min=0) ** 2).sum(-1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()

    turns = Rotation.from_rotvec(turn.detach().double().numpy())
    fingers = Rotation.from_rotvec(pose.detach().double().numpy().reshape(-1, 3)).as_quat(scalar_first=True)
    quat = np.concatenate([(start * turns).as_quat(scalar_first=True)[:, None], fingers.reshape(count, 15, 4)], 1)
    quat[1:] *= np.cumprod(np.where((quat[1:] * quat[:-1]).sum(-1) < 0, -1., 1.), axis=0)[..., None]
    trans, shape = trans.detach().double().numpy(), shape.detach().double().numpy()[0]
    joints = mano.decode(model_dir, side, quat, trans, shape)["joints_m"][:, ORDER]
    tips = np.linalg.norm(joints[:, TIPS] - landmarks[:, TIPS], axis=-1) * 1000
    report = {"tip_error_mm": {"mean": round(float(tips.mean()), 2), "p95": round(float(np.percentile(tips, 95)), 2),
                               "max": round(float(tips.max()), 2)},
              "palm_offsets_mm": (offset.detach().numpy() * 1000).round(1).tolist()}
    return {"mano_quat": quat, "mano_trans": trans, "mano_shape": shape}, report
