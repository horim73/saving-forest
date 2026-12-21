"""Slope measurement on the piecewise-linear terrain (SW->NE triangulation)."""

from __future__ import annotations

import numpy as np


def triangle_gradients(H: np.ndarray, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """Gradients (gx, gy) of the two triangles of every cell, shape (n-1, n-1, 2).

    Triangle 0 = SW-SE-NE, triangle 1 = SW-NE-NW (MuJoCo hfield split).
    """
    H = H.astype(np.float64)
    h00 = H[:-1, :-1]
    h10 = H[:-1, 1:]  # east neighbour
    h01 = H[1:, :-1]  # north neighbour
    h11 = H[1:, 1:]
    gx = np.stack([(h10 - h00) / dx, (h11 - h01) / dx], axis=-1)
    gy = np.stack([(h11 - h10) / dx, (h01 - h00) / dx], axis=-1)
    return gx, gy


def triangle_slopes_deg(H: np.ndarray, dx: float) -> np.ndarray:
    gx, gy = triangle_gradients(H, dx)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def cell_max_slope_deg(H: np.ndarray, dx: float) -> np.ndarray:
    return triangle_slopes_deg(H, dx).max(axis=-1)


def slopes_from_triangles(tri_slopes: np.ndarray) -> np.ndarray:
    """Cell max from an externally measured (n-1, n-1, 2) triangle slope array."""
    return tri_slopes.max(axis=-1)


def footprint_slope_deg(H: np.ndarray, dx: float, footprint_m: float) -> tuple[np.ndarray, float]:
    """Least-squares plane slope over a square robot footprint, evaluated for every window.

    Returns (slopes, offset) where window (i, j) is centred at node (i, j) + offset (in cells).
    """
    m = int(round(footprint_m / dx)) + 1
    off = (np.arange(m) - (m - 1) / 2.0) * dx
    denom = m * float((off**2).sum())
    n0, n1 = H.shape
    o0, o1 = n0 - m + 1, n1 - m + 1
    gx = np.zeros((o0, o1))
    gy = np.zeros((o0, o1))
    H = H.astype(np.float64)
    for a in range(m):
        for b in range(m):
            win = H[a : a + o0, b : b + o1]
            gx += off[b] * win
            gy += off[a] * win
    gx /= denom
    gy /= denom
    return np.degrees(np.arctan(np.hypot(gx, gy))), (m - 1) / 2.0


def trail_sample_table(trails, half: float) -> np.ndarray:
    """Rows: trail_idx, k, s, xc, yc, xl, yl, xr, yr, edge_offset (edge points at +/-(w/2 - 0.1)).

    Points are kept 1 mm inside the world so ray probes never graze the terrain border."""
    from .geometry import tangents_normals

    rows = []
    lim = half - 1e-3
    for ti, t in enumerate(trails):
        pts = t.pts
        s = t.s
        _, nrm = tangents_normals(pts)
        off = t.width / 2.0 - 0.1
        left = np.clip(pts + nrm * off, -lim, lim)
        right = np.clip(pts - nrm * off, -lim, lim)
        c = np.clip(pts, -lim, lim)
        for k in range(len(pts)):
            rows.append([ti, k, s[k], c[k, 0], c[k, 1], left[k, 0], left[k, 1], right[k, 0], right[k, 1], off])
    return np.array(rows, dtype=np.float64)


def trail_grade_cross(table: np.ndarray, zc: np.ndarray, zl: np.ndarray, zr: np.ndarray, names: list[str], baseline_m: float = 1.0) -> dict:
    """Per-trail along-grade (over ``baseline_m``) and cross-slope (edge to edge) statistics in degrees."""
    out = {}
    for ti, name in enumerate(names):
        sel = table[:, 0] == ti
        s = table[sel, 2]
        z = zc[sel]
        l = zl[sel]
        r = zr[sel]
        width_pts = np.hypot(table[sel, 5] - table[sel, 7], table[sel, 6] - table[sel, 8])
        if len(s) < 3:
            continue
        step = max(1, int(round(baseline_m / max(s[1] - s[0], 1e-9))))
        ds = s[step:] - s[:-step]
        grade = np.degrees(np.arctan(np.abs(z[step:] - z[:-step]) / np.maximum(ds, 1e-9)))
        cross = np.degrees(np.arctan(np.abs(l - r) / np.maximum(width_pts, 1e-6)))
        out[name] = {
            "grade_max_deg": float(grade.max()),
            "grade_p99_deg": float(np.percentile(grade, 99)),
            "grade_mean_deg": float(grade.mean()),
            "cross_max_deg": float(cross.max()),
            "cross_p99_deg": float(np.percentile(cross, 99)),
            "cross_mean_deg": float(cross.mean()),
            "worst_grade_at": [float(table[sel, 3][np.argmax(grade)]), float(table[sel, 4][np.argmax(grade)])],
            "worst_cross_at": [float(table[sel, 3][np.argmax(cross)]), float(table[sel, 4][np.argmax(cross)])],
        }
    return out
