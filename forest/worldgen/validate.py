"""Terrain constraint evaluation shared by the numpy, Blender and MuJoCo checks.

``evaluate_surface`` takes node heights of a surface (the saved heightfield, the real Blender
mesh vertices, or heights ray-cast from the compiled MuJoCo hfield) and reports every layout
criterion. Trail grade / cross-slope can use directly measured heights (ray casts) instead of
re-interpolating the node grid.
"""

from __future__ import annotations

import numpy as np

from .config import Grid
from .geometry import ellipse_norm, sample_surface
from .slope import footprint_slope_deg, trail_grade_cross, triangle_slopes_deg
from .zones import ZONE_CHALLENGE, ZONE_NAMES

HIST_BINS = [0, 5, 10, 15, 20, 25, 90]


def _crit(name, value, limit, op, unit="deg"):
    ok = {"<=": value <= limit + 1e-9, ">=": value >= limit - 1e-9}[op] if op != "in" else (limit[0] - 1e-9 <= value <= limit[1] + 1e-9)
    return {"name": name, "value": float(value), "limit": limit, "op": op, "unit": unit, "pass": bool(ok)}


def evaluate_surface(
    H: np.ndarray,
    grid: Grid,
    cell_zone: np.ndarray,
    cfg: dict,
    trail_table: np.ndarray,
    trail_names: list[str],
    trail_heights: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    tri_slopes: np.ndarray | None = None,
    label: str = "numpy",
    challenge_defs: list[dict] | None = None,
) -> dict:
    lim = cfg["terrain"]["slope_limits_deg"]
    env = cfg["robot_envelope"]
    dx = grid.spacing
    H = np.asarray(H, dtype=np.float64)
    tri = tri_slopes if tri_slopes is not None else triangle_slopes_deg(H, dx)
    S = tri.max(axis=-1)

    zones = {}
    for code, name in ZONE_NAMES.items():
        m = cell_zone == code
        if not m.any():
            continue
        s = S[m]
        zones[name] = {
            "cells": int(m.sum()),
            "area_m2": float(m.sum() * dx * dx),
            "max_deg": float(s.max()),
            "p99_deg": float(np.percentile(s, 99)),
            "mean_deg": float(s.mean()),
            "histogram": np.histogram(s, bins=HIST_BINS)[0].tolist(),
        }

    if trail_heights is None:
        zc = sample_surface(H, grid, trail_table[:, 3], trail_table[:, 4])
        zl = sample_surface(H, grid, trail_table[:, 5], trail_table[:, 6])
        zr = sample_surface(H, grid, trail_table[:, 7], trail_table[:, 8])
    else:
        zc, zl, zr = trail_heights
    trails = trail_grade_cross(trail_table, zc, zl, zr, trail_names)

    fs, _ = footprint_slope_deg(H, dx, env["footprint_m"])
    outside = cell_zone != ZONE_CHALLENGE

    challenge_zones = []
    if challenge_defs:
        Xc, Yc = grid.cell_mesh()
        for z in challenge_defs:
            m = (ellipse_norm(Xc, Yc, z["center"][0], z["center"][1], z["radius_m"][0], z["radius_m"][1], z["rotation_deg"]) <= 1.0) & (cell_zone == ZONE_CHALLENGE)
            if m.any():
                challenge_zones.append(
                    {
                        "name": z["name"],
                        "max_deg": float(S[m].max()),
                        "area_over_general_m2": float((S[m] > lim["general"]).sum() * dx * dx),
                        "area_m2": float(m.sum() * dx * dx),
                    }
                )
    zmin, zmax = float(H.min()), float(H.max())
    grade_max = max(v["grade_max_deg"] for v in trails.values())
    cross_max = max(v["cross_max_deg"] for v in trails.values())
    criteria = [
        _crit("elevation_range_m", zmax - zmin, [cfg["terrain"]["range_min_m"], cfg["terrain"]["range_max_m"]], "in", "m"),
        _crit("cabin_pad_max_slope", zones["cabin_pad"]["max_deg"], lim["cabin_pad"], "<="),
        _crit("clearing_max_slope", zones["clearing"]["max_deg"], lim["clearing"], "<="),
        _crit("trail_tread_max_slope", zones["trail"]["max_deg"], lim["trail_total"], "<="),
        _crit("trail_grade_max", grade_max, lim["trail_grade"], "<="),
        _crit("trail_cross_slope_max", cross_max, lim["trail_cross"], "<="),
        _crit("general_terrain_max_slope", zones["general"]["max_deg"], lim["general"], "<="),
        _crit("max_slope_outside_challenge_zones", float(S[outside].max()), lim["general"], "<="),
        _crit("challenge_zone_max_slope", zones.get("challenge", {"max_deg": 0.0})["max_deg"], lim["challenge"], "<="),
        _crit("global_max_slope", float(S.max()), lim["global"], "<="),
        _crit("traversable_fraction_le_general", float((S <= lim["general"] + 1e-9).mean()), lim["traversable_fraction_min"], ">=", "fraction"),
        _crit("robot_footprint_max_slope", float(fs.max()), env["max_slope_deg"], "<="),
    ]
    return {
        "surface": label,
        "elevation": {"min_m": zmin, "max_m": zmax, "range_m": zmax - zmin},
        "zones": zones,
        "histogram_bins_deg": HIST_BINS,
        "histogram_all": np.histogram(S, bins=HIST_BINS)[0].tolist(),
        "footprint_slope": {"baseline_m": env["footprint_m"], "max_deg": float(fs.max()), "p99_deg": float(np.percentile(fs, 99))},
        "challenge_zones": challenge_zones,
        "trails": trails,
        "criteria": criteria,
        "all_pass": all(c["pass"] for c in criteria),
    }


def criteria_table(report: dict) -> str:
    lines = [f"{'criterion':38s} {'value':>10s}  {'limit':>14s}  result", "-" * 74]
    for c in report["criteria"]:
        lim = c["limit"]
        lim_s = f"[{lim[0]:g}, {lim[1]:g}]" if isinstance(lim, list) else f"{c['op']} {lim:g}"
        val = f"{c['value']:.4f}" if c["unit"] == "fraction" else f"{c['value']:.3f}"
        lines.append(f"{c['name']:38s} {val:>10s}  {lim_s:>14s}  {'PASS' if c['pass'] else 'FAIL'}")
    return "\n".join(lines)
