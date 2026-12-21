"""Step two of finding a can: does the visible surface fit a drink can, and how does the can lie?

A can is a cylinder of known radius and length, so only its centre and axis are unknown. Three fits are made. The first is an
infinite cylinder around likely axes; it is always available and gives a first idea. The other two know the length of the can as
well: one picks the best of a few axis directions, the other optimises centre and axis together and is used for low objects,
that is, for cans that lie on the ground.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from seeing.cameras import depth_to_world
from seeing.objects import find_objects

RADIUS_M, LENGTH_M = 0.033, 0.115
# a cluster is kept when the fit is this good and the object has the size of a can
KEEP = dict(rms_max=0.010, inliers_min=0.70, points_min=60, height_min=0.035, height_max=0.13, extent_max=0.40)
CAN_MAX_VISIBLE_LENGTH_M = 0.135
BOTTLE_MIN_VISIBLE_LENGTH_M = 0.150


@dataclass(frozen=True)
class CylinderFit:
    centre: np.ndarray
    axis: np.ndarray
    rms_m: float  # distance of the points from the surface
    inliers: float  # fraction of the points that agree with it
    length_m: float  # visible length along the axis
    ok: bool


def _plane_basis(axis):
    a = axis / np.linalg.norm(axis)
    h = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(a, h)
    u /= np.linalg.norm(u)
    return a, u, np.cross(a, u)


def _fit_circle(q, radius, c0, iters=25, inlier_m=0.006):
    """Centre of a circle of known radius through points q; points that stay far off are ignored."""
    c = np.array(c0, dtype=float)
    inl = np.ones(len(q), dtype=bool)
    for it in range(iters):
        d = q - c
        r = np.linalg.norm(d, axis=1)
        res = r - radius
        if it >= 3:
            inl = np.abs(res) < max(inlier_m, 2.5 * np.median(np.abs(res)))
            if inl.sum() < 12:
                inl[:] = True
        J = -(d[inl] / np.maximum(r[inl], 1e-9)[:, None])
        step, *_ = np.linalg.lstsq(J, -res[inl], rcond=None)
        c += step
        if np.linalg.norm(step) < 1e-7:
            break
    res = np.linalg.norm(q - c, axis=1) - radius
    return c, float(np.sqrt(np.mean(res[inl] ** 2))), float(inl.mean())


def _circle_across(P, mean, axis, camera_pos):
    """Fit the circle seen along `axis`, starting behind the visible surface. None if the centre lands in front of it."""
    a, u, v = _plane_basis(axis)
    q = np.c_[(P - mean) @ u, (P - mean) @ v]
    view = mean - np.asarray(camera_pos)
    view2 = np.array([view @ u, view @ v])
    n = np.linalg.norm(view2)
    c0 = q.mean(axis=0) + (view2 / n * RADIUS_M * 0.7 if n > 1e-6 else 0.0)
    c, rms, frac = _fit_circle(q, RADIUS_M, c0)
    if n > 1e-6 and (c - q.mean(axis=0)) @ (view2 / n) < 0:
        return None
    lo, hi = np.percentile((P - mean) @ a, [1, 99])
    return a, mean + c[0] * u + c[1] * v + 0.5 * (lo + hi) * a, rms, frac, float(hi - lo)


def fit_cylinder(points, camera_pos) -> CylinderFit:
    P = np.asarray(points, dtype=float)
    if len(P) < 30:
        return CylinderFit(P.mean(axis=0) if len(P) else np.zeros(3), np.array([0, 0, 1.0]), np.inf, 0.0, 0.0, False)
    mean = P.mean(axis=0)
    _, _, Vt = np.linalg.svd(P - mean, full_matrices=False)
    best = None
    for axis in (Vt[0], Vt[1], Vt[2], np.array([0.0, 0.0, 1.0])):
        fit = _circle_across(P, mean, axis, camera_pos)
        if fit is None:
            continue
        a, centre, rms, frac, length = fit
        score = rms / max(frac, 1e-3)
        if best is None or score < best[0]:
            best = (score, CylinderFit(centre, a, rms, frac, length, bool(rms < 0.004 and frac > 0.5)))
    return CylinderFit(mean, np.array([0, 0, 1.0]), np.inf, 0.0, 0.0, False) if best is None else best[1]


def _thin(points, limit):
    """Finite points, evenly thinned to at most `limit`; None if too few are left."""
    P = np.asarray(points, float)
    P = P[np.isfinite(P).all(1)]
    if len(P) < 30:
        return None
    return P[np.linspace(0, len(P) - 1, limit, dtype=int)] if len(P) > limit else P


def _standing_height(axis_z):
    """Height of a can whose axis has vertical part axis_z."""
    return LENGTH_M * axis_z + 2 * RADIUS_M * np.sqrt(max(0.0, 1 - axis_z * axis_z))


def fit_can_axes(points, camera_pos, height):
    """Best of a few axis directions, scored by the surface distance and by how well the can's height matches."""
    P = _thin(points, 1800)
    if P is None:
        return None
    mean = P.mean(0)
    _, _, V = np.linalg.svd(P - mean, full_matrices=False)
    axes = [*V, np.array([0.0, 0.0, 1.0])]
    axes += [np.r_[v[:2] / np.linalg.norm(v[:2]), 0.0] for v in V if np.linalg.norm(v[:2]) > 1e-5]
    best = None
    for axis in axes:
        fit = _circle_across(P, mean, axis, camera_pos)
        if fit is None:
            continue
        a, centre, rms, frac, length = fit
        if length > LENGTH_M + 0.020:
            continue
        height_penalty = max(abs(float(height) - _standing_height(abs(float(a[2])))) - 0.008, 0.0)
        extent_penalty = max(0.055 - length, 0.0) if height < 0.09 else 0.0
        score = rms / max(frac, 0.001) + 0.5 * height_penalty + 0.2 * extent_penalty
        if best is None or score < best[0]:
            best = (score, CylinderFit(centre, a, rms, frac, length, bool(rms < 0.004 and frac > 0.7)))
    return None if best is None else best[1]


def fit_lying_can(points, camera_pos, height):
    """Centre and axis together, by least squares on the distance to a closed cylinder that rests on the ground."""
    P = _thin(points, 1000)
    if P is None:
        return None
    mean = P.mean(0)
    _, _, V = np.linalg.svd(P - mean, full_matrices=False)
    ground = float(np.percentile(P[:, 2], 98) - height)
    root_n = np.sqrt(len(P))
    best = None
    seeds = [*V] + [np.r_[v[:2] / np.linalg.norm(v[:2]), 0.0] for v in V if np.linalg.norm(v[:2]) > 1e-4]
    for seed in seeds:
        a, u, v = _plane_basis(seed)

        def unpack(x):
            axis = a + x[3] * u + x[4] * v
            return x[:3], axis / np.linalg.norm(axis)

        def residual(x):
            centre, axis = unpack(x)
            D = P - centre
            along = D @ axis
            rad = np.sqrt(np.maximum(0.0, np.sum(D * D, 1) - along * along))
            q = np.c_[rad - RADIUS_M, np.abs(along) - LENGTH_M / 2]
            sdf = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(np.maximum(q[:, 0], q[:, 1]), 0)
            z = abs(axis[2])
            support = LENGTH_M / 2 * z + RADIUS_M * np.sqrt(max(0, 1 - z * z))
            return np.r_[sdf, (centre[2] - support - ground) * root_n * 0.3, (2 * support - height) * root_n * 0.15]

        away = mean - np.asarray(camera_pos)
        away /= max(np.linalg.norm(away), 1e-9)
        x0 = np.r_[mean + away * 0.02, 0.0, 0.0]
        lo, hi = np.r_[mean - 0.12, -1.0, -1.0], np.r_[mean + 0.12, 1.0, 1.0]
        x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
        res = least_squares(residual, x0, bounds=(lo, hi), loss="soft_l1", f_scale=0.003, max_nfev=55)
        centre, axis = unpack(res.x)
        rr = residual(res.x)
        score = float(np.sqrt(np.mean(rr**2)))
        if best is None or score < best[0]:
            rms = float(np.sqrt(np.mean(rr[: len(P)] ** 2)))
            frac = float(np.mean(np.abs(rr[: len(P)]) < 0.006))
            span = np.percentile((P - centre) @ axis, [1, 99])
            best = (score, CylinderFit(centre, axis, rms, frac, float(span[1] - span[0]), bool(rms < 0.004 and frac > 0.7)))
    return None if best is None else best[1]


def _object_points(points, heights, obj, h_min):
    """Points and heights of one cluster, without neighbours that share its image rectangle."""
    u0, v0, u1, v1 = obj.bbox
    h = heights[v0:v1, u0:u1]
    sub = np.isfinite(h) & (h > h_min)
    pts, h = points[v0:v1, u0:u1][sub], h[sub]
    near = np.linalg.norm(pts[:, :2] - np.array(obj.xyz_world[:2]), axis=1) < 0.22
    return (pts[near], h[near]) if near.sum() >= 30 else (pts, h)


def measure_objects(depth, intr, T_world_optical, params):
    """Every small object of a depth image with its best cylinder fit, as dicts."""
    objects, heights = find_objects(depth, intr, T_world_optical, params)
    if not objects:
        return []
    points = depth_to_world(intr, T_world_optical, depth)
    camera = T_world_optical[:3, 3]
    out = []
    for obj in objects:
        pts, h = _object_points(points, heights, obj, params.h_min_m)
        fit = fit_cylinder(pts, camera)
        height = float(np.percentile(h, 98))
        extent = float(np.linalg.norm(pts[:, :2].max(0) - pts[:, :2].min(0))) if len(pts) else 0
        centre = fit.centre
        if 0.035 <= height <= 0.14 and extent <= 0.22:
            can = fit_lying_can(pts, camera, height) if height < 0.09 else fit_can_axes(pts, camera, height)
            if can is not None and can.ok:
                fit, centre = can, can.centre
                z = abs(float(can.axis[2]))
                support = 0.0575 * z + 0.033 * np.sqrt(max(0.0, 1 - z * z))
                centre[2] = float(np.percentile(pts[:, 2], 98) - height) + support  # the can rests on the ground
        trusted = bool(fit.ok or (fit.rms_m < 0.01 and fit.inliers > 0.7))
        xyz = np.asarray(centre if trusted else np.array(obj.xyz_world), float)
        out.append(dict(xyz=xyz, trusted=trusted, fit=fit, height=height, extent=extent, n_points=int(len(pts))))
    return out


def is_can_sized(o) -> bool:
    fit = o["fit"]
    return (
        fit.rms_m < KEEP["rms_max"]
        and fit.inliers > KEEP["inliers_min"]
        and o["n_points"] >= KEEP["points_min"]
        and KEEP["height_min"] <= o["height"] <= KEEP["height_max"]
        and o["extent"] <= KEEP["extent_max"]
    )


def name_of(length_m) -> str:
    """can | bottle | litter, from the visible length."""
    if not np.isfinite(length_m) or length_m <= 0:
        return "litter"
    if length_m >= BOTTLE_MIN_VISIBLE_LENGTH_M:
        return "bottle"
    return "can" if length_m <= CAN_MAX_VISIBLE_LENGTH_M else "litter"
