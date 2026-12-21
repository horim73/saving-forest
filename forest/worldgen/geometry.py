"""Geometry helpers: SVG paths, polylines, distance fields, filters, surface sampling."""

from __future__ import annotations

import re

import numpy as np

from .config import Grid

# --------------------------------------------------------------------------- SVG paths


def parse_svg_path(d: str) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Parse an SVG path made of M/L/Q/T commands into quadratic Bezier segments (p0, ctrl, p1)."""
    tokens = re.findall(r"[MLQT]|-?\d+(?:\.\d+)?", d)
    segs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    cur = None
    last_ctrl = None
    cmd = None
    i = 0

    def num(k):
        return float(tokens[k])

    while i < len(tokens):
        tok = tokens[i]
        if tok in "MLQT":
            cmd = tok
            i += 1
            continue
        if cmd == "M":
            cur = np.array([num(i), num(i + 1)])
            last_ctrl = None
            i += 2
            cmd = "L"
        elif cmd == "L":
            p = np.array([num(i), num(i + 1)])
            segs.append((cur, (cur + p) / 2.0, p))
            cur, last_ctrl = p, None
            i += 2
        elif cmd == "Q":
            c = np.array([num(i), num(i + 1)])
            p = np.array([num(i + 2), num(i + 3)])
            segs.append((cur, c, p))
            cur, last_ctrl = p, c
            i += 4
        elif cmd == "T":
            c = 2.0 * cur - last_ctrl if last_ctrl is not None else cur.copy()
            p = np.array([num(i), num(i + 1)])
            segs.append((cur, c, p))
            cur, last_ctrl = p, c
            i += 2
        else:
            raise ValueError(f"unsupported SVG path token sequence near {tok!r}")
    return segs


def sample_quadratic_segments(segs, per_segment: int = 64) -> np.ndarray:
    pts = []
    for k, (p0, c, p1) in enumerate(segs):
        t = np.linspace(0.0, 1.0, per_segment)
        if k > 0:
            t = t[1:]
        b = ((1 - t) ** 2)[:, None] * p0 + (2 * t * (1 - t))[:, None] * c + (t**2)[:, None] * p1
        pts.append(b)
    return np.concatenate(pts, axis=0)


def cubic_bezier(p0, c0, c1, p1, n: int = 64) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c0 + 3 * (1 - t) * t**2 * c1 + t**3 * p1


# --------------------------------------------------------------------------- polylines


def arc_length(pts: np.ndarray) -> np.ndarray:
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def resample_polyline(pts: np.ndarray, spacing: float) -> np.ndarray:
    s = arc_length(pts)
    total = s[-1]
    n = max(2, int(round(total / spacing)) + 1)
    s_new = np.linspace(0.0, total, n)
    return np.stack([np.interp(s_new, s, pts[:, 0]), np.interp(s_new, s, pts[:, 1])], axis=1)


def tangents_normals(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.gradient(pts, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    nrm = np.stack([-t[:, 1], t[:, 0]], axis=1)  # left normal
    return t, nrm


def nearest_point_on_polyline(pts: np.ndarray, q: np.ndarray) -> tuple[float, int, float, np.ndarray]:
    """Return (distance, segment index, t in segment, closest point)."""
    a = pts[:-1]
    b = pts[1:]
    ab = b - a
    l2 = np.maximum((ab**2).sum(1), 1e-12)
    t = np.clip(((q - a) * ab).sum(1) / l2, 0.0, 1.0)
    c = a + t[:, None] * ab
    d = np.linalg.norm(c - q, axis=1)
    k = int(np.argmin(d))
    return float(d[k]), k, float(t[k]), c[k]


def polyline_intersections(A: np.ndarray, B: np.ndarray) -> list[tuple[int, float, int, float]]:
    """All proper segment intersections: (segment index in A, t, segment index in B, u)."""
    p = A[:-1][:, None, :]
    r = (A[1:] - A[:-1])[:, None, :]
    q = B[:-1][None, :, :]
    s = (B[1:] - B[:-1])[None, :, :]
    rxs = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
    qp = q - p
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qp[..., 0] * s[..., 1] - qp[..., 1] * s[..., 0]) / rxs
        u = (qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]) / rxs
    hit = (np.abs(rxs) > 1e-12) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    return [(int(i), float(t[i, j]), int(j), float(u[i, j])) for i, j in np.argwhere(hit)]


def chaikin(pts: np.ndarray, rounds: int = 2) -> np.ndarray:
    """Corner-cutting smoothing that keeps the end points."""
    for _ in range(rounds):
        q = 0.75 * pts[:-1] + 0.25 * pts[1:]
        r = 0.25 * pts[:-1] + 0.75 * pts[1:]
        mid = np.empty((2 * len(q), 2))
        mid[0::2] = q
        mid[1::2] = r
        pts = np.vstack([pts[:1], mid, pts[-1:]])
    return pts


# --------------------------------------------------------------------------- shapes / distance fields


def ellipse_norm(X, Y, cx, cy, rx, ry, rot_deg=0.0) -> np.ndarray:
    """Normalised elliptical distance (1.0 on the ellipse boundary)."""
    a = np.radians(rot_deg)
    c, s = np.cos(a), np.sin(a)
    dx = X - cx
    dy = Y - cy
    u = c * dx + s * dy
    v = -s * dx + c * dy
    return np.sqrt((u / rx) ** 2 + (v / ry) ** 2)


def ellipse_angle(X, Y, cx, cy, rot_deg=0.0) -> np.ndarray:
    a = np.radians(rot_deg)
    c, s = np.cos(a), np.sin(a)
    dx = X - cx
    dy = Y - cy
    return np.arctan2(-s * dx + c * dy, c * dx + s * dy)


def rect_sdf(X, Y, xmin, xmax, ymin, ymax, radius=0.0) -> np.ndarray:
    """Signed distance to an axis-aligned (optionally rounded) rectangle; negative inside."""
    cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
    hx = (xmax - xmin) / 2.0 - radius
    hy = (ymax - ymin) / 2.0 - radius
    qx = np.abs(X - cx) - hx
    qy = np.abs(Y - cy) - hy
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside - radius


def polyline_field(pts: np.ndarray, xs: np.ndarray, ys: np.ndarray, radius: float, values: dict | None = None):
    """Distance from grid points (xs x ys) to a polyline, within ``radius``.

    Returns (dist, interpolated values) where dist is +inf outside the band. ``values`` maps
    names to per-vertex arrays that are linearly interpolated along the closest segment.
    """
    ny, nx = len(ys), len(xs)
    dx = xs[1] - xs[0]
    dist = np.full((ny, nx), np.inf)
    vals = {k: np.zeros((ny, nx)) for k in (values or {})}
    x0, y0 = xs[0], ys[0]
    for k in range(len(pts) - 1):
        a, b = pts[k], pts[k + 1]
        j0 = max(0, int(np.floor((min(a[0], b[0]) - radius - x0) / dx)))
        j1 = min(nx, int(np.ceil((max(a[0], b[0]) + radius - x0) / dx)) + 1)
        i0 = max(0, int(np.floor((min(a[1], b[1]) - radius - y0) / dx)))
        i1 = min(ny, int(np.ceil((max(a[1], b[1]) + radius - y0) / dx)) + 1)
        if j1 <= j0 or i1 <= i0:
            continue
        X, Y = np.meshgrid(xs[j0:j1], ys[i0:i1])
        ab = b - a
        l2 = max(float(ab @ ab), 1e-12)
        t = np.clip(((X - a[0]) * ab[0] + (Y - a[1]) * ab[1]) / l2, 0.0, 1.0)
        d = np.hypot(X - (a[0] + t * ab[0]), Y - (a[1] + t * ab[1]))
        sub = dist[i0:i1, j0:j1]
        better = (d < sub) & (d <= radius)
        if not better.any():
            continue
        sub[better] = d[better]
        for name, arr in (values or {}).items():
            v = arr[k] + t * (arr[k + 1] - arr[k])
            vals[name][i0:i1, j0:j1][better] = v[better]
    return dist, vals


# --------------------------------------------------------------------------- filters


def gaussian_kernel(sigma: float) -> np.ndarray:
    r = max(1, int(np.ceil(3.0 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return k / k.sum()


def gaussian_blur(a: np.ndarray, sigma_cells: float) -> np.ndarray:
    if sigma_cells <= 0:
        return a.astype(np.float64, copy=True)
    k = gaussian_kernel(sigma_cells)
    r = len(k) // 2
    p = np.pad(a.astype(np.float64), ((r, r), (0, 0)), mode="edge")
    out = np.zeros(a.shape)
    for i, w in enumerate(k):
        out += w * p[i : i + a.shape[0]]
    p = np.pad(out, ((0, 0), (r, r)), mode="edge")
    out2 = np.zeros(a.shape)
    for i, w in enumerate(k):
        out2 += w * p[:, i : i + a.shape[1]]
    return out2


def gaussian_blur_1d(v: np.ndarray, sigma_samples: float) -> np.ndarray:
    if sigma_samples <= 0 or len(v) < 3:
        return v.astype(np.float64, copy=True)
    k = gaussian_kernel(sigma_samples)
    r = len(k) // 2
    p = np.pad(v.astype(np.float64), (r, r), mode="edge")
    return np.convolve(p, k, mode="valid")


def dilate(mask: np.ndarray, radius_cells: float) -> np.ndarray:
    """Binary dilation with a disc (pure numpy shifts)."""
    r = int(np.ceil(radius_cells))
    out = mask.copy()
    n0, n1 = mask.shape
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if di * di + dj * dj > radius_cells * radius_cells or (di == 0 and dj == 0):
                continue
            src = mask[max(0, -di) : n0 - max(0, di), max(0, -dj) : n1 - max(0, dj)]
            out[max(0, di) : n0 - max(0, -di), max(0, dj) : n1 - max(0, -dj)] |= src
    return out


def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, dtype=np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# --------------------------------------------------------------------------- surface sampling


def sample_surface(H: np.ndarray, grid: Grid, x, y) -> np.ndarray:
    """Exact height of the piecewise-linear terrain (SW->NE diagonal split) at world (x, y)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    fi, fj = grid.to_index(x, y)
    n = H.shape[0]
    i = np.clip(np.floor(fi).astype(np.int64), 0, n - 2)
    j = np.clip(np.floor(fj).astype(np.int64), 0, n - 2)
    v = np.clip(fi - i, 0.0, 1.0)  # north fraction
    u = np.clip(fj - j, 0.0, 1.0)  # east fraction
    h00 = H[i, j]
    h10 = H[i, j + 1]  # east
    h01 = H[i + 1, j]  # north
    h11 = H[i + 1, j + 1]
    se = h00 + u * (h10 - h00) + v * (h11 - h10)  # triangle SW-SE-NE (u >= v)
    nw = h00 + v * (h01 - h00) + u * (h11 - h01)  # triangle SW-NE-NW (u < v)
    return np.where(u >= v, se, nw)
