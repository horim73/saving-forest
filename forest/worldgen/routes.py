"""Robot-envelope accessibility checks on the terrain grid.

Blocked = building footprints (cabin, annex, porch, steps, ramp) + any node whose robot-footprint
slope exceeds the envelope's max slope; obstacles are inflated by half the robot width plus the
clearance margin. Reachability is an 8-connected flood fill from the robot dock.
Trees/rocks are added to the occupancy in placement and physics.
"""

from __future__ import annotations

import numpy as np

from .cabin_spec import CabinSpec
from .config import Grid
from .geometry import dilate, rect_sdf
from .slope import footprint_slope_deg


def _step8(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    out[1:, 1:] |= mask[:-1, :-1]
    out[1:, :-1] |= mask[:-1, 1:]
    out[:-1, 1:] |= mask[1:, :-1]
    out[:-1, :-1] |= mask[1:, 1:]
    return out


def flood(free: np.ndarray, seed_ij: tuple[int, int]) -> np.ndarray:
    """Steps (8-connected) from the seed to every reachable free node; -1 where unreachable."""
    steps = np.full(free.shape, -1, dtype=np.int32)
    if not free[seed_ij]:
        return steps
    reach = np.zeros(free.shape, dtype=bool)
    reach[seed_ij] = True
    steps[seed_ij] = 0
    k = 0
    while True:
        k += 1
        new = _step8(reach) & free
        added = new & ~reach
        if not added.any():
            break
        steps[added] = k
        reach = new
    return steps


def _node(grid: Grid, p) -> tuple[int, int]:
    fi, fj = grid.to_index(p[0], p[1])
    n = grid.n
    return int(np.clip(round(float(fi)), 0, n - 1)), int(np.clip(round(float(fj)), 0, n - 1))


def _nearest_free(grid: Grid, free: np.ndarray, p, radius_m: float = 1.5):
    i, j = _node(grid, p)
    r = int(np.ceil(radius_m / grid.spacing))
    best = None
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            a, b = i + di, j + dj
            if 0 <= a < free.shape[0] and 0 <= b < free.shape[1] and free[a, b]:
                d = di * di + dj * dj
                if best is None or d < best[0]:
                    best = (d, (a, b))
    return None if best is None else best[1]


def occupancy(H: np.ndarray, grid: Grid, cabin: CabinSpec, cfg: dict, extra_blocked: np.ndarray | None = None):
    env = cfg["robot_envelope"]
    X, Y = grid.mesh()
    blocked = np.zeros(H.shape, dtype=bool)
    for r in cabin.footprints:
        blocked |= rect_sdf(X, Y, r.xmin, r.xmax, r.ymin, r.ymax) <= 0.0
    fs, off = footprint_slope_deg(H, grid.spacing, env["footprint_m"])
    o = int(np.floor(off))
    slope_node = np.zeros(H.shape)
    slope_node[o : o + fs.shape[0], o : o + fs.shape[1]] = fs
    too_steep = slope_node > env["max_slope_deg"]
    blocked |= too_steep
    if extra_blocked is not None:
        blocked |= extra_blocked
    inflate = env["width_m"] / 2.0 + env["clearance_margin_m"]
    free = ~dilate(blocked, inflate / grid.spacing)
    return free, blocked, int(too_steep.sum())


def route_check(H: np.ndarray, grid: Grid, cabin: CabinSpec, zones, network: dict, cfg: dict,
                extra_blocked: np.ndarray | None = None) -> dict:
    """extra_blocked: obstacle nodes (tree colliders) added before the envelope inflation."""
    free, blocked, steep_nodes = occupancy(H, grid, cabin, cfg, extra_blocked=extra_blocked)
    dock = _nearest_free(grid, free, cabin.dock)
    steps = flood(free, dock) if dock else np.full(H.shape, -1, dtype=np.int32)
    dx = grid.spacing
    half = grid.half

    sources = []
    for e in network["exits"]:
        p = np.array(e["point"], dtype=float)
        inward = -np.sign(p) * (np.abs(p) >= half - 1e-6)
        sources.append((f"exit:{e['trail']}", p + inward * 0.6))
    for z in zones.litter:
        sources.append((f"litter:{z['name']}", np.array(z["center"])))
    for g in zones.glades:
        sources.append((f"glade:{g['name']}", np.array(g["center"])))
    sources.append(("porch_front", np.array(cabin.porch_front)))

    results = []
    for name, p in sources:
        node = _nearest_free(grid, free, p)
        ok = node is not None and steps[node] >= 0
        results.append(
            {
                "source": name,
                "point": [float(p[0]), float(p[1])],
                "reachable": bool(ok),
                "grid_steps": int(steps[node]) if ok else None,
                "approx_path_m": float(steps[node] * dx) if ok else None,
            }
        )

    # loop around the cabin: N->S connectivity through the east half and through the west half
    X, Y = grid.mesh()
    bdist = np.min([rect_sdf(X, Y, r.xmin, r.xmax, r.ymin, r.ymax) for r in cabin.footprints], axis=0)
    ring = free & (bdist <= 7.0)
    north = (0.0, cabin.main.ymax + 2.0)
    south = (0.0, cabin.steps.ymin - 1.5)
    loop = {}
    for side, region in (("east", ring & (X >= -0.3)), ("west", ring & (X <= 0.3))):
        a = _nearest_free(grid, region, north, 1.0)
        b = _nearest_free(grid, region, south, 1.0)
        ok = a is not None and b is not None and flood(region, a)[b] >= 0
        loop[side] = bool(ok)

    all_ok = all(r["reachable"] for r in results) and all(loop.values()) and dock is not None
    return {
        "envelope": cfg["robot_envelope"],
        "dock": list(cabin.dock),
        "dock_node_free": dock is not None,
        "blocked_nodes": int(blocked.sum()),
        "too_steep_nodes": steep_nodes,
        "free_fraction": float(free.mean()),
        "reachable_fraction_of_free": float((steps >= 0).sum() / max(free.sum(), 1)),
        "sources": results,
        "loop_around_cabin": loop,
        "all_pass": bool(all_ok),
        "_free": free,
        "_steps": steps,
    }
