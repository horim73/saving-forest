"""Terrain heightfield synthesis with zone-aware slope constraints.

Pipeline (one round; an outer loop re-runs it to hit the target elevation range):
  1. base relief: four SVG hills + fBm + swale + micro relief
  2. vertical rescale to the target range (the only rescale; everything after is final units)
  3. flat cabin pad + softened home clearing
  4. trail longitudinal profiles (smoothed, grade-clamped, pinned at junctions / yard targets)
  5. trail corridors: flat treads + adaptive shoulders
  6. two-sided slope relaxation of all non-fixed nodes with per-zone limits
  7. crease smoothing, then a triangle-level repair loop against the validation limits
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .cabin_spec import CabinSpec
from .config import Grid, norm_to_world, svg_len_to_world, svg_to_world
from .geometry import (
    dilate,
    ellipse_norm,
    gaussian_blur,
    gaussian_blur_1d,
    polyline_field,
    rect_sdf,
    resample_polyline,
    sample_surface,
    smoothstep,
)
from .noise import fbm
from .slope import triangle_slopes_deg
from .trails import Trail
from .zones import ZONE_CHALLENGE, ZONE_CLEARING, ZONE_GENERAL, ZONE_PAD, ZONE_TRAIL, Zones, challenge_norm, clearing_norm

LIPSCHITZ_8N_FACTOR = 1.0 / np.cos(np.pi / 8.0)  # max |grad| / max 8-neighbour directional derivative
REPAIR_MARGIN_DEG = 0.1  # repair aims this far below each validation limit (float32 / hfield headroom)


@dataclass
class TerrainResult:
    H: np.ndarray  # final float32 heightfield, min = 0
    pad_height: float
    prescale: float
    rounds: int
    fixed: np.ndarray
    node_masks: dict
    cell_zone: np.ndarray
    cell_limit: np.ndarray
    stats: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- stage 1: base relief


def compose_base(cfg: dict, grid: Grid) -> np.ndarray:
    tc = cfg["terrain"]
    seed = int(cfg["world"]["seed"])
    X, Y = grid.mesh()
    H = np.zeros_like(X)
    for k, hill in enumerate(tc["hills"]):
        c = svg_to_world(np.array(hill["svg_center_px"]), cfg)
        rx, ry = svg_len_to_world(np.array(hill["svg_radius_px"]), cfg) * tc["hill_radius_scale"]
        d = ellipse_norm(X, Y, c[0], c[1], rx, ry, hill["rotation_deg"])
        d = d * (1.0 + 0.12 * fbm(X / 11.0, Y / 11.0, seed + 70 + k, octaves=2, gain=0.5))
        H += hill["height_m"] * np.clip(1.0 - d * d, 0.0, 1.0) ** 2
    for z in cfg["zones"].get("challenge", []):  # local spurs that make challenge zones genuinely steep
        k = float(z.get("knoll_m", 0.0))
        if k <= 0.0:
            continue
        c = norm_to_world(np.array(z["center"]), cfg)
        rx, ry = (0.9 * r for r in z["radius_m"])
        d = ellipse_norm(X, Y, c[0], c[1], rx, ry, z.get("rotation_deg", 0.0))
        H += k * np.clip(1.0 - d * d, 0.0, 1.0) ** 2
    sw = tc["swale"]
    pts = resample_polyline(norm_to_world(np.array(sw["points"]), cfg), 0.5)
    dist, _ = polyline_field(pts, grid.x, grid.y, sw["half_width_m"] + 0.5)
    H -= sw["depth_m"] * np.clip(1.0 - (dist / sw["half_width_m"]) ** 2, 0.0, 1.0) ** 2
    lam = tc["fbm_wavelength_m"]
    H += tc["fbm_amplitude_m"] * fbm(X / lam, Y / lam, seed + 21, octaves=tc["fbm_octaves"], gain=tc["fbm_gain"])
    lm = tc["micro_wavelength_m"]
    H += tc["micro_amplitude_m"] * fbm(X / lm, Y / lm, seed + 31, octaves=2, gain=0.5)
    return H


# --------------------------------------------------------------------------- trails


def clamp_profile(z: np.ndarray, s: np.ndarray, pins: list[tuple[int, float]], max_grade: float) -> tuple[np.ndarray, bool]:
    """Largest-preserving 1D Lipschitz projection with pinned samples."""
    z = z.astype(np.float64).copy()
    lb = np.full_like(z, -np.inf)
    ub = np.full_like(z, np.inf)
    for idx, val in pins:
        lb = np.maximum(lb, val - max_grade * np.abs(s - s[idx]))
        ub = np.minimum(ub, val + max_grade * np.abs(s - s[idx]))
    infeasible = bool(np.any(lb > ub + 1e-9))
    if infeasible:
        mid = 0.5 * (lb + ub)
        lb = np.where(lb > ub, mid, lb)
        ub = np.where(lb > ub, mid, ub)
    z = np.clip(z, lb, ub)
    n = len(z)
    for _ in range(200):
        old = z.copy()
        for i in range(1, n):
            d = max_grade * (s[i] - s[i - 1])
            z[i] = min(max(z[i], z[i - 1] - d), z[i - 1] + d)
        for i in range(n - 2, -1, -1):
            d = max_grade * (s[i + 1] - s[i])
            z[i] = min(max(z[i], z[i + 1] - d), z[i + 1] + d)
        z = np.clip(z, lb, ub)
        for idx, val in pins:
            z[idx] = val
        if np.max(np.abs(z - old)) < 1e-10:
            break
    return z, infeasible


def compute_profiles(trails: list[Trail], H: np.ndarray, grid: Grid, cfg: dict, pad_h: float) -> dict:
    tc = cfg["trails"]
    L = np.tan(np.radians(cfg["terrain"]["solver_targets_deg"]["trail_grade"]))
    Hs = gaussian_blur(H, 2.0 / grid.spacing)
    by_name = {}
    report = {}
    for t in trails:  # already ordered main -> loop -> yard
        s = t.s
        nat = sample_surface(Hs, grid, t.pts[:, 0], t.pts[:, 1])
        spacing = max(s[1] - s[0], 1e-6)
        z = gaussian_blur_1d(nat, tc["profile_smoothing_m"] / spacing)
        pins = []
        for idx, info in ((0, t.start), (len(s) - 1, t.end)):
            if info["type"] == "junction" and info["parent"] in by_name:
                par = by_name[info["parent"]]
                pins.append((idx, float(np.interp(info["parent_s"], par.s, par.z))))
            elif info["type"] == "target":
                pins.append((idx, pad_h))
        used = {p[0] for p in pins}
        for c in t.crossings:  # mid-trail crossings share the earlier trail's height
            if c["other"] not in by_name:
                continue
            idx = int(np.argmin(np.abs(s - c["trail_s"])))
            if idx in used:
                continue
            par = by_name[c["other"]]
            pins.append((idx, float(np.interp(c["other_s"], par.s, par.z))))
            used.add(idx)
        t.z, infeasible = clamp_profile(z, s, pins, L)
        by_name[t.name] = t
        report[t.name] = {"pins": len(pins), "infeasible_pins": infeasible, "max_cut_fill_m": float(np.max(np.abs(t.z - nat)))}
    return report


def blend_corridors(H: np.ndarray, trails: list[Trail], grid: Grid, cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tc = cfg["trails"]
    tan_gen = np.tan(np.radians(cfg["terrain"]["solver_targets_deg"]["general"]))
    n = grid.n
    wsum = np.zeros((n, n))
    tsum = np.zeros((n, n))
    amax = np.zeros((n, n))
    tread = np.zeros((n, n), dtype=bool)
    edge_dist = np.full((n, n), np.inf)
    nearest = np.full((n, n), -1, dtype=np.int16)
    for ti, t in enumerate(trails):
        hw = t.width / 2.0
        dist, vals = polyline_field(t.pts, grid.x, grid.y, hw + tc["shoulder_max_m"], {"z": t.z})
        zc = vals["z"]
        near = np.isfinite(dist)
        dz = np.where(near, zc - H, 0.0)
        shoulder = np.clip(np.abs(dz) * 1.5 / tan_gen, tc["shoulder_min_m"], tc["shoulder_max_m"])
        alpha = np.where(near, 1.0 - smoothstep(0.0, 1.0, (dist - hw) / shoulder), 0.0)
        inside = near & (dist <= hw)
        dep = tc["tread_depression_m"] * 0.5 * (1.0 + np.cos(np.pi * np.clip(dist / hw, 0.0, 1.0)))
        target = zc - np.where(inside, dep, 0.0)
        w2 = alpha**2
        wsum += w2
        tsum += w2 * np.where(near, target, 0.0)
        amax = np.maximum(amax, alpha)
        tread |= near & (dist <= hw + 0.3)
        ed = np.where(near, dist - hw, np.inf)
        better = ed < edge_dist
        edge_dist[better] = ed[better]
        nearest[better] = ti
    blended = np.where(wsum > 0, tsum / np.maximum(wsum, 1e-12), H)
    H = H * (1.0 - amax) + blended * amax
    return H, tread, edge_dist, nearest


# --------------------------------------------------------------------------- constraint solving


_OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _neighbour_limits(tan_lim: np.ndarray, dx: float):
    """Per-offset pair limits min(L_p, L_q) * |p - q| (inf across the border)."""
    n0, n1 = tan_lim.shape
    Lp = np.full((n0 + 2, n1 + 2), np.inf)
    Lp[1:-1, 1:-1] = tan_lim
    out = []
    for di, dj in _OFFS:
        d = dx * (np.sqrt(2.0) if (di and dj) else 1.0)
        out.append(np.minimum(tan_lim, Lp[1 + di : n0 + 1 + di, 1 + dj : n1 + 1 + dj]) * d)
    return out


def _envelope(H: np.ndarray, free: np.ndarray, pair_lims, sign: float, max_iter: int, tol: float):
    """sign=+1: upper envelope (cut), h <= min(h_q + lim); sign=-1: lower envelope (fill)."""
    n0, n1 = H.shape
    H = H.copy()
    it = 0
    for it in range(1, max_iter + 1):
        Hp = np.pad(H, 1, mode="constant", constant_values=np.nan)
        cand = H.copy()
        for (di, dj), lim in zip(_OFFS, pair_lims):
            nb = Hp[1 + di : n0 + 1 + di, 1 + dj : n1 + 1 + dj]
            cand = np.fmin(cand, nb + lim) if sign > 0 else np.fmax(cand, nb - lim)
        new = np.where(free, cand, H)
        change = float(np.max(np.abs(new - H)))
        H = new
        if change < tol:
            break
    return H, it


def max_pair_violation(H: np.ndarray, pair_lims) -> float:
    n0, n1 = H.shape
    Hp = np.pad(H, 1, mode="constant", constant_values=np.nan)
    worst = 0.0
    for (di, dj), lim in zip(_OFFS, pair_lims):
        nb = Hp[1 + di : n0 + 1 + di, 1 + dj : n1 + 1 + dj]
        v = np.abs(H - nb) - lim
        worst = max(worst, float(np.nanmax(v)))
    return worst


def relax_slopes(H: np.ndarray, fixed: np.ndarray, tan_lim: np.ndarray, dx: float, max_iter: int = 3000, tol: float = 1e-6):
    """Zone-aware slope limiting of the non-fixed nodes.

    Computes the 'cut' solution max(upper(H), fill-from-fixed) and the 'fill' solution
    min(lower(H), cut-from-fixed); both are min(L_p, L_q)-Lipschitz on 8-neighbour pairs and
    consistent with the fixed nodes, so their average is too. Averaging balances cut and fill
    so hills keep their volume instead of turning into cones or plateaus.
    """
    free = ~fixed
    lims = _neighbour_limits(tan_lim, dx)
    up, it1 = _envelope(H, free, lims, +1, max_iter, tol)
    cut, it2 = _envelope(up, free, lims, -1, max_iter, tol)
    lo, it3 = _envelope(H, free, lims, -1, max_iter, tol)
    fill, it4 = _envelope(lo, free, lims, +1, max_iter, tol)
    out = 0.5 * (cut + fill)
    return out, it1 + it2 + it3 + it4, max_pair_violation(out, lims)


def repair_triangles(H: np.ndarray, cell_limit: np.ndarray, locked: np.ndarray, dx: float, max_rounds: int = 400):
    """Local Laplacian smoothing at vertices of cells whose triangle slope exceeds the cell limit."""
    H = H.copy()
    rounds = 0
    viol_count = 0
    for rounds in range(1, max_rounds + 1):
        S = triangle_slopes_deg(H, dx).max(axis=-1)
        viol = S > cell_limit
        viol_count = int(viol.sum())
        if viol_count == 0:
            return H, rounds - 1, 0
        v = np.zeros(H.shape, dtype=bool)
        v[:-1, :-1] |= viol
        v[1:, :-1] |= viol
        v[:-1, 1:] |= viol
        v[1:, 1:] |= viol
        v = dilate(v, 1.5) & ~locked
        Hp = np.pad(H, 1, mode="edge")
        lap = (
            Hp[:-2, :-2] + Hp[:-2, 1:-1] + Hp[:-2, 2:] + Hp[1:-1, :-2] + Hp[1:-1, 2:] + Hp[2:, :-2] + Hp[2:, 1:-1] + Hp[2:, 2:]
        ) / 8.0
        H = np.where(v, 0.5 * H + 0.5 * lap, H)
    return H, rounds, viol_count


# --------------------------------------------------------------------------- zones on the grid


def zone_rasters(grid: Grid, zones: Zones, cabin: CabinSpec, trails: list[Trail], cfg: dict) -> dict:
    """Cell-centre zone labels + validation limits, and node-level solver masks."""
    lim = cfg["terrain"]["slope_limits_deg"]
    Xc, Yc = grid.cell_mesh()
    pad = cabin.pad
    pad_cell = rect_sdf(Xc, Yc, pad.xmin, pad.xmax, pad.ymin, pad.ymax, cabin.pad_corner_radius) <= 0.0
    trail_cell = np.zeros(Xc.shape, dtype=bool)
    for t in trails:
        d, _ = polyline_field(t.pts, grid.xc, grid.yc, t.width / 2.0)
        trail_cell |= np.isfinite(d)
    clear_cell = clearing_norm(Xc, Yc, zones.clearing) <= 1.0
    chall_cell = challenge_norm(Xc, Yc, zones.challenge) <= 1.0
    zone = np.full(Xc.shape, ZONE_GENERAL, dtype=np.uint8)
    zone[chall_cell] = ZONE_CHALLENGE
    zone[clear_cell] = ZONE_CLEARING
    zone[trail_cell] = ZONE_TRAIL
    zone[pad_cell] = ZONE_PAD
    limit = np.full(Xc.shape, float(lim["general"]))
    limit[zone == ZONE_CHALLENGE] = lim["challenge"]
    limit[zone == ZONE_CLEARING] = lim["clearing"]
    limit[zone == ZONE_TRAIL] = lim["trail_total"]
    limit[zone == ZONE_PAD] = lim["cabin_pad"]
    limit = np.minimum(limit, lim["global"])
    return {"cell_zone": zone, "cell_limit": limit}


# --------------------------------------------------------------------------- main entry


def _one_round(cfg, grid, zones, cabin, trails, prescale, timings, challenge_target):
    tc = cfg["terrain"]
    tgt = tc["solver_targets_deg"]
    dx = grid.spacing
    X, Y = grid.mesh()

    t0 = time.perf_counter()
    H = compose_base(cfg, grid)
    H = (H - H.min()) * (tc["target_range_m"] / (H.max() - H.min())) * prescale
    timings["compose_s"] = time.perf_counter() - t0

    # cabin pad + home clearing
    pad = cabin.pad
    pad_sdf = rect_sdf(X, Y, pad.xmin, pad.xmax, pad.ymin, pad.ymax, cabin.pad_corner_radius)
    pad_h = float(np.median(H[pad_sdf <= 0.0]))
    beta = smoothstep(0.0, 1.0, np.clip(pad_sdf / zones.clearing["blend_m"], 0.0, 1.0))
    H = pad_h + (H - pad_h) * beta

    # trails
    t0 = time.perf_counter()
    prof_report = compute_profiles(trails, H, grid, cfg, pad_h)
    H, tread, edge_dist, nearest = blend_corridors(H, trails, grid, cfg)
    timings["trails_s"] = time.perf_counter() - t0

    # solver limits on nodes
    deg = np.full(H.shape, tgt["general"])
    deg[challenge_norm(X, Y, zones.challenge, grow_m=-0.3) <= 1.0] = challenge_target
    deg[clearing_norm(X, Y, zones.clearing, grow_m=0.3) <= 1.0] = tgt["clearing"]
    tan_lim = np.tan(np.radians(deg)) / LIPSCHITZ_8N_FACTOR
    pad_fixed = pad_sdf <= 0.3
    H[pad_fixed] = pad_h
    fixed = pad_fixed | tread

    t0 = time.perf_counter()
    H, iters, maxv = relax_slopes(H, fixed, tan_lim, dx)
    timings["relax_s"] = time.perf_counter() - t0
    timings["relax_iterations"] = iters
    timings["relax_residual_m"] = maxv

    # crease smoothing of free nodes away from fixed ones
    free_inner = ~dilate(fixed, 2.0)
    H = np.where(free_inner, gaussian_blur(H, tc["crease_smoothing_m"] / dx), H)

    zr = zone_rasters(grid, zones, cabin, trails, cfg)
    t0 = time.perf_counter()
    H, rep_rounds, rep_left = repair_triangles(H, zr["cell_limit"] - REPAIR_MARGIN_DEG, pad_fixed, dx)
    timings["repair_s"] = time.perf_counter() - t0
    timings["repair_rounds"] = rep_rounds
    timings["repair_unresolved_cells"] = rep_left

    node_masks = {
        "pad_sdf": pad_sdf,
        "tread_fixed": tread,
        "trail_edge_dist": edge_dist,
        "trail_nearest": nearest,
        "clearing_norm": clearing_norm(X, Y, zones.clearing),
        "challenge_norm": challenge_norm(X, Y, zones.challenge),
    }
    return H, pad_h, fixed, node_masks, zr, prof_report


def generate_terrain(cfg: dict, grid: Grid, zones: Zones, cabin: CabinSpec, trails: list[Trail]) -> TerrainResult:
    tc = cfg["terrain"]
    tgt = tc["solver_targets_deg"]
    lim = tc["slope_limits_deg"]
    target = float(tc["target_range_m"])
    frac_needed = float(lim["traversable_fraction_min"]) + 0.002
    prescale = 1.0
    rounds_log = []
    result = None
    for rnd in range(1, int(tc["max_rescale_rounds"]) + 1):
        # steep-area budget: lower the challenge-zone target until >= 98 % (+margin) of cells are <= general
        chal = float(tgt["challenge"])
        while True:
            timings: dict = {}
            H, pad_h, fixed, node_masks, zr, prof = _one_round(cfg, grid, zones, cabin, trails, prescale, timings, chal)
            frac = float((triangle_slopes_deg(H, grid.spacing).max(axis=-1) <= lim["general"]).mean())
            if frac >= frac_needed or chal <= tgt["general"] + 0.5:
                break
            chal = max(chal - 0.75, float(tgt["general"]) + 0.5)
        zmin = float(H.min())
        rng = float(H.max() - zmin)
        rounds_log.append({"round": rnd, "prescale": prescale, "range_m": rng, "challenge_target_deg": chal, "traversable_fraction": frac, **timings})
        result = (H - zmin, pad_h - zmin, fixed, node_masks, zr, prof, prescale, rnd, zmin)
        if abs(rng - target) <= 0.15:
            break
        prescale *= target / rng
    H, pad_h, fixed, node_masks, zr, prof, prescale, rnd, zmin = result
    for t in trails:  # profiles were computed in this round's (pre-shift) frame
        t.z = t.z - zmin
    H32 = H.astype(np.float32)
    H32 -= H32.min()
    return TerrainResult(
        H=H32,
        pad_height=float(pad_h),
        prescale=prescale,
        rounds=rnd,
        fixed=fixed,
        node_masks=node_masks,
        cell_zone=zr["cell_zone"],
        cell_limit=zr["cell_limit"],
        stats={"rounds": rounds_log, "profiles": prof},
    )


ZONE_ORDER = [ZONE_GENERAL, ZONE_CHALLENGE, ZONE_CLEARING, ZONE_TRAIL, ZONE_PAD]
