"""Collider metadata for future MuJoCo integration and robot-obstruction records.

Colliders are a property of the *variant* (tree-local frame, origin on the trunk axis at nominal
ground contact, Z up). They are computed once from the skeleton + the shared trunk surface model
and are independent of LOD: no LOD switch can change physical geometry.
"""

from __future__ import annotations

import math

import numpy as np

from .trunk import surface_radius

N_THETA = 72


def _axis_at(pts: np.ndarray, z: float) -> np.ndarray:
    zz = pts[:, 2]
    return np.array([np.interp(z, zz, pts[:, 0]), np.interp(z, zz, pts[:, 1]), z])


def trunk_surface_points(pts, rad, flare, phase, z_lo, z_hi, dz=0.05):
    """Surface samples of the trunk model (same formula Blender meshes) in [z_lo, z_hi]."""
    zz = pts[:, 2]
    zs = np.arange(z_lo, z_hi + 1e-9, dz)
    th = np.linspace(0, 2 * np.pi, N_THETA, endpoint=False)
    out = []
    for z in zs:
        c = _axis_at(pts, z)
        r_ax = float(np.interp(z, zz, rad))
        rs = surface_radius(r_ax, z, th, flare, phase)
        out.append(np.stack([c[0] + rs * np.cos(th), c[1] + rs * np.sin(th), np.full_like(th, z)], axis=1))
    return np.concatenate(out)


def seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def _dp_split(axis_pts: np.ndarray, tol: float, max_segs: int = 3) -> list[int]:
    """Douglas-Peucker breakpoints (indices) on the trunk axis, at most max_segs segments."""
    idx = [0, len(axis_pts) - 1]
    while len(idx) - 1 < max_segs:
        best, best_i = 0.0, None
        for a, b in zip(idx[:-1], idx[1:]):
            if b - a < 2:
                continue
            d = seg_dist(axis_pts[a + 1 : b], axis_pts[a], axis_pts[b])
            k = int(np.argmax(d))
            if d[k] > best:
                best, best_i = float(d[k]), a + 1 + k
        if best_i is None or best <= tol:
            break
        idx = sorted(idx + [best_i])
    return idx


def fit_trunk_colliders(pts, rad, flare, phase, sink, first_branch_z, height, band=(0.2, 1.5)):
    """Capsule chain: a base capsule over the flare/robot band, then 1-2 capsules up the bole."""
    caps = []
    # --- base capsules: the flare and the robot band in 4 stacked capsules, so the lobed flare is
    # covered without over-inflating the thinner trunk above it. Each radius covers every surface
    # sample of its band within 1.95 cm (at least the 95th percentile of the distance to the axis).
    z1 = 0.25  # ground contact / root collar capsule, then the band in three steps
    zs_ = np.linspace(z1, band[1], 4)  # the flare taper continues above z1: three shorter capsules
    breaks = [(-sink, 0.0, z1)] + [(float(zs_[i]), float(zs_[i]), float(zs_[i + 1])) for i in range(3)]
    for k, (za, zs0, zb) in enumerate(breaks):
        a, b = _axis_at(pts, za), _axis_at(pts, zb)
        surf = trunk_surface_points(pts, rad, flare, phase, zs0, zb, dz=0.01)
        d = seg_dist(surf, a, b)
        r = max(float(np.percentile(d, 95)), float(d.max()) - 0.0195)
        caps.append({"type": "capsule", "role": "trunk_base" if k == 0 else "trunk_band", "fromto": [*a.tolist(), *b.tolist()], "radius": r})
    # --- bole capsules up to max(first live branch, 3 m), capped at 0.6 H
    z_top = float(min(max(first_branch_z, 3.0), 0.6 * height))
    zs = np.arange(band[1], z_top + 1e-9, 0.1)
    axis = np.array([_axis_at(pts, z) for z in zs])
    r_mid = float(np.interp(0.5 * (band[1] + z_top), pts[:, 2], rad))
    br = _dp_split(axis, 0.5 * r_mid)
    for i0, i1 in zip(br[:-1], br[1:]):
        s = trunk_surface_points(pts, rad, flare, phase, zs[i0], zs[i1])
        dd = seg_dist(s, axis[i0], axis[i1])
        caps.append({"type": "capsule", "role": "trunk", "fromto": [*axis[i0].tolist(), *axis[i1].tolist()],
                     "radius": float(dd.max()) + 0.005})
    for c in caps:
        c["fromto"] = [round(v, 5) for v in c["fromto"]]
        c["radius"] = round(c["radius"], 5)
    return caps


def fit_extra_stem(pts, rad, flare, phase, z_top, role="trunk_fork"):
    """Capsule chain for a second level-0 stem (twin stem / fork) from its base up to z_top."""
    zz = pts[:, 2]
    if zz[0] >= z_top:
        return []
    zs = np.arange(zz[0], min(z_top, zz[-1]) + 1e-9, 0.1)
    if len(zs) < 2:
        return []
    axis = np.array([_axis_at(pts, z) for z in zs])
    r_mid = float(np.interp(0.5 * (zs[0] + zs[-1]), zz, rad))
    br = _dp_split(axis, 0.5 * r_mid)
    caps = []
    for i0, i1 in zip(br[:-1], br[1:]):
        s = trunk_surface_points(pts, rad, flare, phase, zs[i0], zs[i1])
        dd = seg_dist(s, axis[i0], axis[i1])
        caps.append({"type": "capsule", "role": role, "fromto": [round(v, 5) for v in [*axis[i0].tolist(), *axis[i1].tolist()]],
                     "radius": round(float(dd.max()) + 0.005, 5)})
    return caps


def containment(caps, surf_pts) -> dict:
    """Distance of surface points outside the colliders (>0 = uncovered) and mean over-coverage."""
    best = np.full(len(surf_pts), np.inf)
    for c in caps:
        f = np.array(c["fromto"])
        d = seg_dist(surf_pts, f[:3], f[3:]) - c["radius"]
        best = np.minimum(best, d)
    return {
        "max_outside_m": float(best.max()),
        "mean_overcoverage_m": float(-best[best < 0].mean()) if np.any(best < 0) else 0.0,
        "n_points": int(len(surf_pts)),
    }


def obstruction_records(tree_arrays: dict, gen: dict, robot: dict) -> dict:
    """Woody branches (live or dead) and foliage inside the robot obstruction band."""
    lo, hi = gen["obstruction_band_m"]
    r_sub, r_rec = gen["substantial_branch_radius_m"], gen["recorded_branch_radius_m"]
    off = tree_arrays["stem_offset"]
    pts, rad = tree_arrays["pts"], tree_arrays["rad"]
    kinds = {0: "trunk", 1: "branch", 2: "twig", 3: "stub"}
    trunk = pts[off[0] : off[1]]
    woody = []
    for sid in range(1, len(off) - 1):
        if int(tree_arrays["stem_kind"][sid]) == 0:  # second stems of twins/forks are covered by colliders
            continue
        p, r = pts[off[sid] : off[sid + 1]], rad[off[sid] : off[sid + 1]]
        m = (p[:, 2] >= lo) & (p[:, 2] <= hi) & (r >= r_rec)
        if not np.any(m):
            continue
        q = p[m]
        ax = np.array([_axis_at(trunk, z)[:2] for z in q[:, 2]])
        reach = float(np.hypot(*(q[:, :2] - ax).T).max())
        rmax = float(r[m].max())
        rec = {
            "stem_id": sid,
            "level": int(tree_arrays["stem_level"][sid]),
            "kind": kinds[int(tree_arrays["stem_kind"][sid])],
            "max_radius_m": round(rmax, 4),
            "z_range_m": [round(float(q[:, 2].min()), 3), round(float(q[:, 2].max()), 3)],
            "reach_from_trunk_axis_m": round(reach, 3),
            "substantial": bool(rmax >= r_sub),
            "polyline": np.round(q, 3).tolist(),
        }
        if rec["substantial"]:  # recorded for information only, not an active collider
            rec["review_capsule"] = {"fromto": [*np.round(q[0], 4).tolist(), *np.round(q[-1], 4).tolist()],
                                     "radius": round(rmax, 4)}
        woody.append(rec)
    soft = []
    for key in ("leaf", "shoot"):
        if f"{key}_pos" not in tree_arrays:
            continue
        fp = tree_arrays[f"{key}_pos"]
        m = fp[:, 2] <= hi
        if np.any(m):
            ax = np.array([_axis_at(trunk, z)[:2] for z in fp[m, 2]])
            rr = np.hypot(*(fp[m, :2] - ax).T)
            soft.append({"type": "foliage_band", "source": key, "count": int(m.sum()),
                         "z_min_m": round(float(fp[m, 2].min()), 3), "z_max_m": round(float(min(fp[m, 2].max(), hi)), 3),
                         "radius_m": round(float(np.percentile(rr, 98)), 3), "physics": "none (navigation cost only)"})
    for w in woody:
        if not w["substantial"]:
            soft.append({"type": "thin_branch", "stem_id": w["stem_id"], "z_range_m": w["z_range_m"],
                         "reach_m": w["reach_from_trunk_axis_m"], "physics": "none (navigation cost only)"})
    return {
        "band_m": [lo, hi],
        "robot_envelope_ref": {k: robot[k] for k in ("length_m", "width_m", "height_m", "clearance_margin_m")},
        "substantial_radius_m": r_sub,
        "woody": woody,
        "n_woody": len(woody),
        "n_substantial": sum(w["substantial"] for w in woody),
        "soft_obstacles": soft,
        "status": "recorded for future physical collision review (the placement and physics steps); not active colliders",
    }


def mujoco_geoms(caps, friction=(0.9, 0.005, 0.0001)) -> list[dict]:
    return [{"type": "capsule", "fromto": c["fromto"], "size": [c["radius"]], "friction": list(friction),
             "contype": 1, "conaffinity": 1, "role": c["role"]} for c in caps]


def angle_deg(v) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, v))))
