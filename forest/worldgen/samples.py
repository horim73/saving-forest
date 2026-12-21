"""Surface probe points shared by the Blender and MuJoCo measurements (identical XY on both sides).

Probes avoid triangle vertices and edges: MuJoCo's ray-vs-hfield test can miss rays that pass exactly
through a grid vertex or along a cell diagonal (observed in mujoco 4.0.1: such rays return the base
plane). Collision is unaffected; only the measurement must use interior points.
"""

from __future__ import annotations

import numpy as np

from .config import Grid

NODE_PROBE_DELTA_M = 1e-4


def node_probes(grid: Grid, delta: float = NODE_PROBE_DELTA_M) -> np.ndarray:
    """(n, n, 2): every node nudged (+2d, +d) into the SE triangle of its NE cell
    (last row/column nudged back into the previous cell)."""
    n = grid.n
    X, Y = grid.mesh()
    ox = np.where(np.arange(n) < n - 1, 2 * delta, -2 * delta)[None, :]
    oy = np.where(np.arange(n) < n - 1, delta, -delta)[:, None]
    return np.stack([X + ox, Y + oy], axis=-1)


def cell_probes(grid: Grid) -> np.ndarray:
    """(n-1, n-1, 2, 2): per cell, a point inside the SE triangle (u=0.7, v=0.3) and inside the
    NW triangle (u=0.3, v=0.7). The two diagonal splits predict different heights there."""
    d = grid.spacing
    X0, Y0 = np.meshgrid(grid.x[:-1], grid.y[:-1])
    se = np.stack([X0 + 0.7 * d, Y0 + 0.3 * d], axis=-1)
    nw = np.stack([X0 + 0.3 * d, Y0 + 0.7 * d], axis=-1)
    return np.stack([se, nw], axis=2)


def alt_diagonal_height(H: np.ndarray, u: float, v: float) -> np.ndarray:
    """Heights at (u, v) in every cell if cells were split along the SE->NW diagonal instead."""
    h00, h10, h01, h11 = H[:-1, :-1], H[:-1, 1:], H[1:, :-1], H[1:, 1:]
    if u + v <= 1.0:  # SW triangle (SW, SE, NW)
        return h00 + u * (h10 - h00) + v * (h01 - h00)
    return h11 + (1 - u) * (h01 - h11) + (1 - v) * (h10 - h11)  # NE triangle
