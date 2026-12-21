"""Step one of finding a can: small things that stick out of the ground.

Works on one depth image. The ground under the leaves and slopes is estimated by removing everything narrower than a window (a
morphological opening on a height grid). What remains above that ground is grouped into clusters, and clusters of the wrong height
or width are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from seeing.cameras import Intrinsics, depth_to_world


@dataclass(frozen=True)
class DetectorParams:
    min_range_m: float = 0.25
    max_range_m: float = 4.0
    ground_cell_m: float = 0.05
    ground_window_m: float = 0.60  # objects narrower than this are not part of the ground
    h_min_m: float = 0.025  # a point this far above the ground belongs to an object
    object_h_min_m: float = 0.035
    object_h_max_m: float = 0.28
    max_extent_m: float = 0.40
    min_points: int = 30
    cluster_cell_m: float = 0.04


@dataclass(frozen=True)
class SmallObject:
    xyz_world: tuple
    bbox: tuple  # pixels: (u0, v0, u1, v1)


def _grid_index(xy, origin, cell):
    return np.floor((xy - origin) / cell).astype(np.int64)


def estimate_ground(points: np.ndarray, p: DetectorParams):
    """Lowest height per grid cell, opened with the window -> (grid origin, cell size, ground heights)."""
    xy, z = points[:, :2], points[:, 2]
    origin = xy.min(axis=0) - p.ground_cell_m
    ij = _grid_index(xy, origin, p.ground_cell_m)
    nx, ny = ij[:, 0].max() + 2, ij[:, 1].max() + 2
    zmin = np.full((ny, nx), np.inf)
    np.minimum.at(zmin, (ij[:, 1], ij[:, 0]), z)
    w = max(3, int(round(p.ground_window_m / p.ground_cell_m)) | 1)
    eroded = ndimage.minimum_filter(zmin, size=w, mode="nearest")
    seen = np.isfinite(eroded)
    opened = ndimage.maximum_filter(np.where(seen, eroded, -np.inf), size=w, mode="nearest")
    return origin, p.ground_cell_m, np.where(np.isfinite(opened), opened, np.nan)


def height_above_ground(points, origin, cell, ground) -> np.ndarray:
    """Height of points above the estimated ground, interpolated between the grid cells that were seen."""
    g = (points[:, :2] - origin) / cell - 0.5
    j0 = np.clip(np.floor(g[:, 0]).astype(int), 0, ground.shape[1] - 2)
    i0 = np.clip(np.floor(g[:, 1]).astype(int), 0, ground.shape[0] - 2)
    a, b = np.clip(g[:, 0] - j0, 0, 1), np.clip(g[:, 1] - i0, 0, 1)
    stack = np.stack([ground[i0, j0], ground[i0, j0 + 1], ground[i0 + 1, j0], ground[i0 + 1, j0 + 1]])
    wts = np.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b])
    ok = np.isfinite(stack)
    wsum = (wts * ok).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        gz = np.where(wsum > 0, (wts * np.where(ok, stack, 0.0)).sum(axis=0) / wsum, np.nan)
    return points[:, 2] - gz


def find_objects(depth: np.ndarray, intr: Intrinsics, T_world_optical: np.ndarray, p: DetectorParams):
    """-> (list of SmallObject, image of heights above the ground or None)."""
    valid = np.isfinite(depth) & (depth >= p.min_range_m) & (depth <= p.max_range_m)
    if valid.sum() < 200:
        return [], None
    rows, cols = np.where(valid)
    pts = depth_to_world(intr, T_world_optical, depth, valid)
    h = height_above_ground(pts, *estimate_ground(pts, p))
    above = np.isfinite(h) & (h > p.h_min_m)
    found = []
    if above.any():
        a_pts, a_h, a_rows, a_cols = pts[above], h[above], rows[above], cols[above]
        ij = _grid_index(a_pts[:, :2], a_pts[:, :2].min(axis=0) - p.cluster_cell_m, p.cluster_cell_m)
        occupied = np.zeros((ij[:, 1].max() + 2, ij[:, 0].max() + 2), dtype=bool)
        occupied[ij[:, 1], ij[:, 0]] = True
        lab, n = ndimage.label(occupied, structure=np.ones((3, 3)))
        label = lab[ij[:, 1], ij[:, 0]]
        order = np.argsort(label, kind="stable")
        bounds = np.searchsorted(label[order], np.arange(1, n + 2))
        for k in range(n):
            idx = order[bounds[k] : bounds[k + 1]]
            if len(idx) < p.min_points:
                continue
            hk, pk = a_h[idx], a_pts[idx]
            hmax = float(np.percentile(hk, 98))
            extent = float(np.linalg.norm(pk[:, :2].max(axis=0) - pk[:, :2].min(axis=0)))
            if not (p.object_h_min_m <= hmax <= p.object_h_max_m) or extent > p.max_extent_m:
                continue
            c = np.median(pk, axis=0)
            u, v = a_cols[idx], a_rows[idx]
            bbox = (int(u.min()), int(v.min()), int(u.max()) + 1, int(v.max()) + 1)
            found.append(SmallObject(tuple(float(x) for x in c), bbox))
    heights = np.full(depth.shape, np.nan, dtype=np.float32)
    heights[rows, cols] = h
    return found, heights
