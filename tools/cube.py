"""A Rubik's cube for render.py: draws every part of the case `rubiks_cube` as black cubies with stickers.

The parts are boxes in the frame of the whole cube, so a face of a part is outside, and has stickers, where it lies on the surface
of the cube. The colours are those of the cube in the HandQuery repository.
"""

import numpy as np

HALF, SEAM, BODY = .0282, .00915, "1b1b1d"  # half of the cube, first seam from the middle (metres)
STICKERS = {(0, -1): "e8e8e2", (0, 1): "ffe600", (1, -1): "ff4a00", (1, 1): "c40a12", (2, -1): "0038b0", (2, 1): "008f36"}
ROUND, INSET, THICK = .0011, .0016, .00025  # of the edges of a cubie, from its edge to the sticker, and of the sticker


def rounded_box(low, high, radius, steps=3):
    """A box with round edges: a cube of (2 * steps + 2)^2 points per face, pushed out from the box without the edges."""
    middle, half = (low + high) / 2, (high - low) / 2
    points, faces, count = [], [], 2 * steps + 2
    for axis in range(3):
        for sign in (-1, 1):
            tilt = np.r_[-np.tan(np.linspace(np.pi / 4, 0, steps + 1)), np.tan(np.linspace(0, np.pi / 4, steps + 1))]
            inner = np.r_[-np.ones(steps + 1), np.ones(steps + 1)]
            first, second = (axis + 1) % 3, (axis + 2) % 3
            normal, corner = np.zeros((count, count, 3)), np.zeros((count, count, 3))
            normal[..., axis], normal[..., first], normal[..., second] = sign, tilt[:, None], tilt[None]
            corner[..., axis], corner[..., first], corner[..., second] = sign, inner[:, None], inner[None]
            normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
            grid = np.arange(count * count).reshape(count, count) + sum(map(len, points))
            quads = np.stack([grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]], -1).reshape(-1, 4)
            if sign < 0:
                quads = quads[:, ::-1]
            points.append((middle + corner * (half - radius) + normal * radius).reshape(-1, 3))
            faces += [quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]
    return np.concatenate(points), np.concatenate(faces)


def pieces(vertices):
    """[(colour, vertices, faces)] of the part whose box has these vertices."""
    low, high = vertices.min(0), vertices.max(0)
    edges = np.array([-HALF, -SEAM, SEAM, HALF])
    result = {}
    for cell in np.ndindex(3, 3, 3):
        a, b = edges[list(cell)], edges[np.add(cell, 1)]
        if (a < low - 1e-5).any() or (b > high + 1e-5).any():
            continue
        result.setdefault(BODY, []).append(rounded_box(a + 5e-5, b - 5e-5, ROUND))
        for (axis, sign), colour in STICKERS.items():
            if cell[axis] == 1 + sign:
                start, stop = a + INSET, b - INSET
                start[axis], stop[axis] = sorted((sign * (HALF - THICK), sign * (HALF + THICK)))
                result.setdefault(colour, []).append(rounded_box(start, stop, THICK * .9))
    merged = []
    for colour, shapes in result.items():
        offsets = np.cumsum([0] + [len(points) for points, _ in shapes[:-1]])
        merged.append((colour, np.concatenate([points for points, _ in shapes]), np.concatenate([f + o for (_, f), o in zip(shapes, offsets)])))
    return merged
