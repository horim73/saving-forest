"""Deterministic placement of physically relevant trees (pure numpy + stdlib).

Inputs (single source of truth, never modified here):
    forest/config/world.toml  [world], [zones], [cabin], [terrain.hills], [placement]
    forest/exports/layout/    heightfield.npy / .json, trails.json  (stage-1 layout, layout)
    forest/assets/asset_catalog.json   (tree library tree variants: dimensions, colliders, LOD collections)

Output: forest/exports/layout/placements.json (written by scripts/generate_placements.py).

Method
    1. Hard-core candidates: Bridson Poisson-disk over the square with r = trunk_spacing_m (2.2 m), so every
       pair of trunks is at least 2.2 m apart by construction.
    2. Site constraints per candidate (trail-edge / clearing / glade / pad / litter-zone / boundary clearances
       measured from the scaled, tilted collider footprint).
    3. Ecological fields: conifer weight from the hill footprints (+ fBm, suppressed near openings), birch share
       from the distance to trail / clearing / glade edges and swale moisture, and an fBm log-normal clumping
       field. The canopy is an inhomogeneous thinning of the candidates (a hard-core process with clumped
       intensity), then a greedy species-pair spacing pass (beech needs more room); the intensity scale is
       calibrated so the realised density matches target_per_ha over the forested area.
    4. Young trees: a second hard-core candidate set (2.2 m from every trunk, canopy included), favoured in
       canopy gaps and on edge bands; species follow the local canopy with a pioneer-birch share.
    5. Pose: z = exact SW->NE heightfield surface at the trunk centre (after rounding x, y), yaw 0-360 deg,
       uniform scale ±15 %, tilt <= 3 deg (edge trees lean toward the opening), quaternion stored wxyz.
       Colliders (tree library, tree-local, LOD-independent) are transformed into the world frame per instance.

All randomness comes from numpy PCG64 streams seeded by SeedSequence([world.seed, seed_stream, stream id]).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import GENERATOR_VERSION
from .cabin_spec import CabinSpec, build_cabin_spec
from .config import REPO_ROOT, Grid, config_hash, make_grid, norm_to_world, svg_len_to_world, svg_to_world
from .geometry import ellipse_norm, polyline_field, rect_sdf, sample_surface, smoothstep
from .noise import fbm
from .zones import Zones, build_zones, clearing_norm

CATALOG_PATH = REPO_ROOT / "forest" / "assets" / "asset_catalog.json"
SCHEMA = "saving_forest.placements/1"
SPECIES = ("birch", "beech", "spruce")
STREAMS = {"canopy_candidates": 1, "canopy_draws": 2, "young_candidates": 3, "young_draws": 4, "pose": 5}


# --------------------------------------------------------------------------- inputs


def placement_config_hash(cfg: dict) -> str:
    blob = json.dumps({"world": cfg["world"], "placement": cfg["placement"]}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _rng(cfg: dict, stream: str) -> np.random.Generator:
    ss = np.random.SeedSequence([int(cfg["world"]["seed"]), int(cfg["placement"]["seed_stream"]), STREAMS[stream]])
    return np.random.default_rng(ss)


def _noise_seed(cfg: dict, k: int) -> int:
    return int(cfg["world"]["seed"]) + int(cfg["placement"]["seed_stream"]) + k


@dataclass
class TrailLine:
    name: str
    pts: np.ndarray
    width: float


@dataclass
class Context:
    cfg: dict
    grid: Grid
    H: np.ndarray
    meta: dict
    zones: Zones
    cabin: CabinSpec
    trails: list[TrailLine]
    catalog: dict
    variants: dict  # variant id -> derived asset record (footprint radius, colliders, ...)


def variant_records(catalog: dict, band_m: float) -> dict:
    """Per-variant placement data derived from the tree library catalog (tree-local frame)."""
    out = {}
    for vid, v in sorted(catalog["variants"].items()):
        cols = v["colliders"]
        foot = 0.0
        for c in cols:
            f = np.asarray(c["fromto"], dtype=np.float64).reshape(2, 3)
            for p in f:
                if p[2] <= band_m:
                    foot = max(foot, float(math.hypot(p[0], p[1])) + float(c["radius"]))
            # a capsule crossing the band top: horizontal extent at the crossing
            if (f[0, 2] - band_m) * (f[1, 2] - band_m) < 0:
                t = (band_m - f[0, 2]) / (f[1, 2] - f[0, 2])
                q = f[0] + t * (f[1] - f[0])
                foot = max(foot, float(math.hypot(q[0], q[1])) + float(c["radius"]))
        d = v["dimensions_stage_a"]
        out[vid] = {
            "id": vid,
            "species": v["species"],
            "age_class": v["age_class"],
            "form": v["form"],
            "semantic_id": int(v["sf_semantic_id"]),
            "height_m": float(d["height_m"]),
            "crown_radius_m": float(d["crown_radius_m"]),
            "crown_base_m": float(d["crown_base_m"]),
            "base_sink_m": float(d["base_sink_m"]),
            "footprint_r_m": foot,
            "base_radius_m": float(cols[0]["radius"]),
            "colliders": cols,
            "lod_collections": [v["lods"][f"LOD{k}"]["collection"] for k in range(4)],
            "lod_tris": [int(v["lods"][f"LOD{k}"]["tris"]) for k in range(4)],
            "skeleton_sha256": v["skeleton_sha256"],
            "soft_ground_foliage": v["species"] == "spruce" and v["age_class"] == "young",
        }
    return out


def load_context(cfg: dict, layout_dir: Path, catalog_path: Path = CATALOG_PATH) -> Context:
    from .io import heightfield_hash

    layout_dir = Path(layout_dir)
    H = np.load(layout_dir / "heightfield.npy")
    meta = json.loads((layout_dir / "heightfield.json").read_text())
    if heightfield_hash(H) != meta["heightfield_sha16"]:
        raise ValueError("heightfield.npy does not match heightfield.json")
    if meta["config_hash"] != config_hash(cfg):
        raise ValueError("layout was generated from a different world.toml (layout config hash mismatch)")
    tj = json.loads((layout_dir / "trails.json").read_text())
    trails = [TrailLine(t["name"], np.asarray(t["points"], dtype=np.float64), float(t["width_m"])) for t in tj["trails"]]
    catalog = json.loads(Path(catalog_path).read_text())
    return Context(
        cfg=cfg,
        grid=make_grid(cfg),
        H=H,
        meta=meta,
        zones=build_zones(cfg),
        cabin=build_cabin_spec(cfg),
        trails=trails,
        catalog=catalog,
        variants=variant_records(catalog, float(cfg["placement"]["footprint_band_m"])),
    )


# --------------------------------------------------------------------------- geometry fields


def poisson_disk(rng: np.random.Generator, lo: float, hi: float, r: float, k: int = 30) -> np.ndarray:
    """Bridson Poisson-disk samples in the square [lo, hi]^2 with minimum distance r (deterministic)."""
    cell = r / math.sqrt(2.0)
    n = int(math.ceil((hi - lo) / cell))
    grid = -np.ones((n, n), dtype=np.int64)
    pts: list[tuple[float, float]] = []

    def gi(p):
        return min(int((p[0] - lo) / cell), n - 1), min(int((p[1] - lo) / cell), n - 1)

    def ok(p):
        if not (lo <= p[0] <= hi and lo <= p[1] <= hi):
            return False
        a, b = gi(p)
        for i in range(max(a - 2, 0), min(a + 3, n)):
            for j in range(max(b - 2, 0), min(b + 3, n)):
                q = grid[i, j]
                if q >= 0:
                    dx = pts[q][0] - p[0]
                    dy = pts[q][1] - p[1]
                    if dx * dx + dy * dy < r * r:
                        return False
        return True

    p0 = (float(rng.uniform(lo, hi)), float(rng.uniform(lo, hi)))
    pts.append(p0)
    grid[gi(p0)] = 0
    active = [0]
    while active:
        a = int(rng.integers(len(active)))
        base = pts[active[a]]
        rad = np.sqrt(rng.uniform(r * r, 4 * r * r, k))
        ang = rng.uniform(0.0, 2 * math.pi, k)
        placed = False
        for rr, th in zip(rad, ang):
            p = (base[0] + float(rr) * math.cos(th), base[1] + float(rr) * math.sin(th))
            if ok(p):
                pts.append(p)
                grid[gi(p)] = len(pts) - 1
                active.append(len(pts) - 1)
                placed = True
                break
        if not placed:
            active.pop(a)
    return np.asarray(pts, dtype=np.float64)


def segment_distance(P: np.ndarray, line: np.ndarray):
    """Distance from points P (N, 2) to a polyline; returns (dist, nearest point (N, 2))."""
    A = line[:-1]
    B = line[1:]
    AB = B - A
    L2 = np.maximum((AB**2).sum(1), 1e-12)
    t = ((P[:, None, :] - A[None]) * AB[None]).sum(-1) / L2[None]
    t = np.clip(t, 0.0, 1.0)
    Q = A[None] + t[..., None] * AB[None]
    d2 = ((P[:, None, :] - Q) ** 2).sum(-1)
    k = np.argmin(d2, axis=1)
    idx = np.arange(len(P))
    return np.sqrt(d2[idx, k]), Q[idx, k]


def trail_edge(ctx: Context, P: np.ndarray):
    """Signed distance from P to the nearest trail tread edge (negative on the tread) and the nearest tread point."""
    best = np.full(len(P), np.inf)
    near = np.zeros_like(P)
    for t in ctx.trails:
        d, q = segment_distance(P, t.pts)
        e = d - t.width / 2.0
        m = e < best
        best[m] = e[m]
        near[m] = q[m]
    return best, near


def opening_fields(ctx: Context, P: np.ndarray) -> dict:
    """Distances (m) to the edges of trails, the home clearing and the glades + the direction to the nearest opening."""
    te, tnear = trail_edge(ctx, P)
    c = ctx.zones.clearing
    cn = clearing_norm(P[:, 0], P[:, 1], c)
    mean_r = float(np.mean(c["radius_m"]))
    ce = (cn - 1.0) * mean_r  # approximate metric distance outside the organic clearing edge
    ge = np.full(len(P), np.inf)
    gnear = np.zeros_like(P)
    for g in ctx.zones.glades:
        d = np.hypot(P[:, 0] - g["center"][0], P[:, 1] - g["center"][1]) - g["radius_m"]
        m = d < ge
        ge[m] = d[m]
        gnear[m] = np.asarray(g["center"])
    edge = np.minimum(np.minimum(te, ce), ge)
    # direction toward the nearest opening (for phototropic lean)
    cc = np.asarray(c["center"])
    target = np.where((te <= np.minimum(ce, ge))[:, None], tnear, np.where((ce <= ge)[:, None], cc, gnear))
    v = target - P
    n = np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-9)
    return {"trail_edge": te, "clearing_edge": ce, "clearing_norm": cn, "glade_edge": ge, "edge": edge,
            "to_opening": v / n[:, None]}


def hill_norm(ctx: Context, P: np.ndarray) -> np.ndarray:
    tc = ctx.cfg["terrain"]
    out = np.full(len(P), np.inf)
    for hill in tc["hills"]:
        c = svg_to_world(np.array(hill["svg_center_px"]), ctx.cfg)
        rx, ry = svg_len_to_world(np.array(hill["svg_radius_px"]), ctx.cfg) * tc["hill_radius_scale"]
        out = np.minimum(out, ellipse_norm(P[:, 0], P[:, 1], c[0], c[1], rx, ry, hill["rotation_deg"]))
    return out


def swale_moisture(ctx: Context, P: np.ndarray) -> np.ndarray:
    sw = ctx.cfg["terrain"]["swale"]
    from .geometry import resample_polyline

    pts = resample_polyline(norm_to_world(np.array(sw["points"]), ctx.cfg), 0.5)
    d, _ = segment_distance(P, pts)
    return np.clip(1.0 - d / (2.0 * sw["half_width_m"]), 0.0, 1.0)


def ecology_fields(ctx: Context, P: np.ndarray, op: dict) -> dict:
    z = ctx.cfg["placement"]["zoning"]
    lam = z["conifer_noise_wavelength_m"]
    hn = hill_norm(ctx, P) + z["conifer_noise"] * fbm(P[:, 0] / lam, P[:, 1] / lam, _noise_seed(ctx.cfg, 11), octaves=3)
    e0, e1 = z["conifer_hill_norm"]
    conifer = smoothstep(e0, e1, hn)  # e0 > e1: weight 0 at the footprint edge, 1 in the core
    o0, o1 = z["conifer_opening_m"]
    floor = z["conifer_opening_floor"]
    conifer = conifer * (floor + (1.0 - floor) * smoothstep(o0, o1, op["edge"]))
    b0, b1 = z["birch_edge_m"]
    s_edge, s_int = z["birch_share"]
    lamb = z["birch_noise_wavelength_m"]
    birch = s_int + (s_edge - s_int) * (1.0 - smoothstep(b0, b1, op["edge"]))
    birch = birch + z["birch_moist_bonus"] * swale_moisture(ctx, P)
    birch = birch + z["birch_noise"] * fbm(P[:, 0] / lamb, P[:, 1] / lamb, _noise_seed(ctx.cfg, 12), octaves=2)
    birch = np.clip(birch, 0.03, 0.97)
    probs = np.stack([(1 - conifer) * birch, (1 - conifer) * (1 - birch), conifer], axis=1)  # birch, beech, spruce
    return {"conifer": conifer, "birch_share": birch, "probs": probs}


def clump_field(ctx: Context, P: np.ndarray, wavelength: float, contrast: float, seed_k: int) -> np.ndarray:
    f = fbm(P[:, 0] / wavelength, P[:, 1] / wavelength, _noise_seed(ctx.cfg, seed_k), octaves=3, gain=0.5)
    return np.exp(contrast * f / max(float(np.std(f)), 1e-9) * 0.5)


def site_ok(ctx: Context, P: np.ndarray, foot_r: np.ndarray, op: dict) -> tuple[np.ndarray, dict]:
    """Hard site constraints for trunks with collider footprint radius foot_r (scaled + tilt allowance)."""
    pc = ctx.cfg["placement"]
    cl = pc["clearances"]
    half = ctx.grid.half
    m = {}
    m["boundary"] = (np.abs(P[:, 0]) <= half - pc["boundary_margin_m"]) & (np.abs(P[:, 1]) <= half - pc["boundary_margin_m"])
    m["trail"] = op["trail_edge"] - foot_r >= cl["trail_edge_m"]
    c = ctx.zones.clearing
    m["clearing"] = clearing_norm(P[:, 0], P[:, 1], c, grow_m=0.0) > 1.0
    m["clearing"] &= clearing_norm(P[:, 0], P[:, 1], c, grow_m=cl["clearing_edge_m"]) > 1.0
    m["clearing"] &= op["clearing_edge"] - foot_r >= cl["clearing_edge_m"]
    m["glade"] = op["glade_edge"] - foot_r >= cl["glade_edge_m"]
    pad = ctx.cabin.pad
    m["pad"] = rect_sdf(P[:, 0], P[:, 1], pad.xmin, pad.xmax, pad.ymin, pad.ymax, ctx.cabin.pad_corner_radius) - foot_r >= cl["pad_edge_m"]
    lit = np.full(len(P), np.inf)
    for z in ctx.zones.litter:
        lit = np.minimum(lit, np.hypot(P[:, 0] - z["center"][0], P[:, 1] - z["center"][1]) - z["radius_m"])
    m["litter"] = lit - foot_r >= cl["litter_zone_edge_m"]
    ok = np.ones(len(P), dtype=bool)
    for v in m.values():
        ok &= v
    return ok, m


# --------------------------------------------------------------------------- pose


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def pose_quaternion(yaw_deg: float, tilt_deg: float, tilt_azimuth_deg: float) -> tuple[float, float, float, float]:
    """q = q_tilt * q_yaw (wxyz). Tilt rotates the +Z axis toward the horizontal azimuth (deg CCW from +X)."""
    hy = math.radians(yaw_deg) / 2
    qy = (math.cos(hy), 0.0, 0.0, math.sin(hy))
    az = math.radians(tilt_azimuth_deg)
    ax = (-math.sin(az), math.cos(az))  # rotation axis perpendicular to the lean direction (right-hand rule)
    ht = math.radians(tilt_deg) / 2
    qt = (math.cos(ht), ax[0] * math.sin(ht), ax[1] * math.sin(ht), 0.0)
    q = quat_mul(qt, qy)
    n = math.sqrt(sum(c * c for c in q))
    q = tuple(c / n for c in q)
    if q[0] < 0:
        q = tuple(-c for c in q)
    return q


def quat_matrix(q) -> np.ndarray:
    w, x, y, z = (float(c) for c in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def world_colliders(rec: dict, location, quat, scale: float) -> list[dict]:
    R = quat_matrix(quat)
    t = np.asarray(location, dtype=np.float64)
    out = []
    for c in rec["colliders"]:
        f = np.asarray(c["fromto"], dtype=np.float64).reshape(2, 3)
        w = (R @ (scale * f.T)).T + t
        out.append({"type": "capsule", "role": c["role"], "fromto": [round(float(v), 5) for v in w.reshape(-1)],
                    "radius": round(float(c["radius"]) * scale, 5)})
    return out


# --------------------------------------------------------------------------- selection


def _greedy_spacing(P: np.ndarray, order: np.ndarray, sp: np.ndarray, fixed: np.ndarray | None = None,
                    fixed_sp: np.ndarray | None = None) -> np.ndarray:
    """Accept points in `order` if every accepted (and fixed) point is at least max(sp_a, sp_b) away."""
    keep = np.zeros(len(P), dtype=bool)
    acc_p: list[np.ndarray] = []
    acc_s: list[float] = []
    if fixed is not None and len(fixed):
        acc_p = list(fixed)
        acc_s = list(fixed_sp)
    for i in order:
        if acc_p:
            A = np.asarray(acc_p)
            d = np.hypot(A[:, 0] - P[i, 0], A[:, 1] - P[i, 1])
            if np.any(d < np.maximum(np.asarray(acc_s), sp[i]) - 1e-9):
                continue
        keep[i] = True
        acc_p.append(P[i])
        acc_s.append(float(sp[i]))
    return keep


def forested_area_m2(ctx: Context, foot_r: float, res: float = 0.5) -> float:
    half = ctx.grid.half
    c = np.arange(-half + res / 2, half, res)
    X, Y = np.meshgrid(c, c)
    P = np.stack([X.ravel(), Y.ravel()], axis=1)
    op = opening_fields(ctx, P)
    ok, _ = site_ok(ctx, P, np.full(len(P), foot_r), op)
    return float(ok.sum()) * res * res


def _tilt_allowance(band: float, tilt_max_deg: float) -> float:
    return band * math.sin(math.radians(tilt_max_deg))


def select_canopy(ctx: Context) -> dict:
    pc = ctx.cfg["placement"]
    cc = pc["canopy"]
    half = ctx.grid.half
    r = float(pc["trunk_spacing_m"])
    rng_c = _rng(ctx.cfg, "canopy_candidates")
    P = poisson_disk(rng_c, -half, half, r)
    op = opening_fields(ctx, P)
    mature = [v for v in ctx.variants.values() if v["age_class"] == "mature"]
    smax = pc["variation"]["scale"][1]
    foot = max(v["footprint_r_m"] for v in mature) * smax + _tilt_allowance(pc["footprint_band_m"], pc["variation"]["tilt_max_deg"])
    ok, _ = site_ok(ctx, P, np.full(len(P), foot), op)
    P, op = P[ok], {k: v[ok] for k, v in op.items()}
    eco = ecology_fields(ctx, P, op)
    clump = clump_field(ctx, P, cc["clump_wavelength_m"], cc["clump_contrast"], 21)
    clump = clump / clump.mean()
    stand = np.array([cc["stand_density_per_ha"][s] for s in SPECIES], dtype=np.float64) / 1e4
    dens = (eco["probs"] * stand[None]).sum(1) * clump  # trees per m^2 before calibration
    area = forested_area_m2(ctx, foot)
    lam_c = len(P) / area
    target = cc["target_per_ha"] * area / 1e4
    rng = _rng(ctx.cfg, "canopy_draws")
    u_keep = rng.uniform(size=len(P))
    u_species = rng.uniform(size=len(P))
    priority = rng.permutation(len(P))
    # species: inverse CDF of the local probabilities
    cdf = np.cumsum(eco["probs"], axis=1)
    sp_idx = np.minimum((u_species[:, None] > cdf).sum(1), 2)
    sp_space = np.array([cc["min_spacing_m"][SPECIES[k]] for k in sp_idx])
    scale = target / max((dens / lam_c).sum(), 1e-9)  # initial guess, refined by the calibration rounds
    history = []
    best = None
    for _ in range(int(cc["calibration_rounds"])):
        p = np.clip(scale * dens / lam_c, 0.0, 1.0)
        thin = u_keep < p
        order = priority[thin[priority]]
        k = _greedy_spacing(P, order, sp_space)
        n = int(k.sum())
        history.append({"scale": float(scale), "count": n})
        if best is None or abs(n - target) < abs(int(best.sum()) - target):
            best = k
        if n == 0:
            break
        scale *= target / n
    keep = best
    return {"P": P[keep], "op": {k: v[keep] for k, v in op.items()}, "species": sp_idx[keep], "clump": clump[keep],
            "eco": {k: v[keep] for k, v in eco.items()}, "area_m2": area, "candidates": int(len(P)),
            "candidate_density_per_ha": lam_c * 1e4, "target": target, "calibration": history, "footprint_r_m": foot}


def select_young(ctx: Context, canopy_P: np.ndarray, canopy_species: np.ndarray) -> dict:
    pc = ctx.cfg["placement"]
    yc = pc["young"]
    half = ctx.grid.half
    r = float(pc["trunk_spacing_m"])
    P = poisson_disk(_rng(ctx.cfg, "young_candidates"), -half, half, r)
    d_canopy = np.min(np.hypot(P[:, None, 0] - canopy_P[None, :, 0], P[:, None, 1] - canopy_P[None, :, 1]), axis=1)
    P = P[d_canopy >= r]
    op = opening_fields(ctx, P)
    young = [ctx.variants[v] for v in yc["variants"].values()]
    foot = max(v["footprint_r_m"] for v in young) * pc["variation"]["scale"][1] + _tilt_allowance(pc["footprint_band_m"], pc["variation"]["tilt_max_deg"])
    ok, _ = site_ok(ctx, P, np.full(len(P), foot), op)
    P, op = P[ok], {k: v[ok] for k, v in op.items()}
    eco = ecology_fields(ctx, P, op)
    D = np.hypot(P[:, None, 0] - canopy_P[None, :, 0], P[:, None, 1] - canopy_P[None, :, 1])
    near = np.argmin(D, axis=1)
    gap = D[np.arange(len(P)), near] >= yc["gap_radius_m"]
    e0, e1 = yc["edge_m"]
    edge_band = (op["edge"] >= e0) & (op["edge"] <= e1)
    w = clump_field(ctx, P, ctx.cfg["placement"]["canopy"]["clump_wavelength_m"] * 0.6, yc["clump_contrast"], 31)
    w = w / w.mean() * np.where(gap, yc["gap_boost"], 1.0) * np.where(edge_band, yc["edge_boost"], 1.0)
    area = forested_area_m2(ctx, foot)
    target = yc["target_per_ha"] * area / 1e4
    rng = _rng(ctx.cfg, "young_draws")
    u_keep = rng.uniform(size=len(P))
    u_species = rng.uniform(size=len(P))
    u_pioneer = rng.uniform(size=len(P))
    # species: mostly the nearest canopy tree's species (regeneration), mixed with the site probabilities
    local = np.zeros_like(eco["probs"])
    local[np.arange(len(P)), canopy_species[near]] = 1.0
    probs = 0.6 * local + 0.4 * eco["probs"]
    cdf = np.cumsum(probs, axis=1)
    sp_idx = np.minimum((u_species[:, None] > cdf).sum(1), 2)
    pioneer = (gap | edge_band) & (u_pioneer < yc["pioneer_birch"])
    sp_idx = np.where(pioneer, 0, sp_idx)
    # young spruce: ground-reaching foliage keeps off the trail edge
    sv = ctx.variants[yc["variants"]["spruce"]]
    soft_r = sv["crown_radius_m"] * pc["variation"]["scale"][1]
    bad_soft = (sp_idx == 2) & (op["trail_edge"] - soft_r < pc["clearances"]["soft_foliage_trail_m"])
    sp_idx = np.where(bad_soft, 0, sp_idx)  # becomes a birch sapling instead (keeps the site, clears the trail)
    lam = w / w.sum() * len(P)  # relative weights, mean 1
    scale = target / len(P)
    history = []
    best = None
    for _ in range(int(yc["calibration_rounds"])):
        k = u_keep < np.clip(scale * lam, 0.0, 1.0)
        n = int(k.sum())
        history.append({"scale": float(scale), "count": n})
        if best is None or abs(n - target) < abs(int(best.sum()) - target):
            best = k
        if n == 0:
            break
        scale *= target / n
    keep = best
    return {"P": P[keep], "op": {k: v[keep] for k, v in op.items()}, "species": sp_idx[keep], "gap": gap[keep],
            "edge_band": edge_band[keep], "area_m2": area, "candidates": int(len(P)), "target": target,
            "calibration": history, "footprint_r_m": foot, "pioneer": pioneer[keep]}


def choose_variants(ctx: Context, P: np.ndarray, species: np.ndarray, clump: np.ndarray, rng: np.random.Generator) -> list[str]:
    cc = ctx.cfg["placement"]["canopy"]
    sup = cc["suppressed"]
    out: list[str] = []
    placed: list[tuple[np.ndarray, str]] = []
    for i in range(len(P)):
        sp = SPECIES[species[i]]
        names = sorted(cc["variants"][sp])
        w = np.array([cc["variants"][sp][n] for n in names], dtype=np.float64)
        for k, n in enumerate(names):
            if n == sup["variant"]:
                w[k] *= 1.0 + (sup["dense_boost"] - 1.0) * float(np.clip(clump[i] - 1.0, 0.0, 1.0)) * 2.0
            for q, used in placed:
                if used == n and math.hypot(q[0] - P[i, 0], q[1] - P[i, 1]) < sup["repeat_radius_m"]:
                    w[k] *= sup["repeat_penalty"]
        w = w / w.sum()
        name = names[int(np.searchsorted(np.cumsum(w), rng.uniform(), side="right").clip(0, len(names) - 1))]
        out.append(name)
        placed.append((P[i], name))
    return out


# --------------------------------------------------------------------------- main entry


def place_trees(ctx: Context) -> dict:
    pc = ctx.cfg["placement"]
    var = pc["variation"]
    canopy = select_canopy(ctx)
    young = select_young(ctx, canopy["P"], canopy["species"])
    rng = _rng(ctx.cfg, "pose")
    # canopy processed south->north then west->east for deterministic, spatially coherent naming
    order_c = np.lexsort((canopy["P"][:, 0], canopy["P"][:, 1]))
    order_y = np.lexsort((young["P"][:, 0], young["P"][:, 1]))
    canopy_variants = choose_variants(ctx, canopy["P"][order_c], canopy["species"][order_c], canopy["clump"][order_c], rng)
    young_variants = [pc["young"]["variants"][SPECIES[s]] for s in young["species"][order_y]]
    groups = [("canopy", canopy, order_c, canopy_variants), ("young", young, order_y, young_variants)]
    trees = []
    counters: dict[str, int] = {}
    idx = 0
    for layer, sel, order, variants in groups:
        for k, i in enumerate(order):
            vid = variants[k]
            rec = ctx.variants[vid]
            idx += 1
            x, y = (round(float(c), 4) for c in sel["P"][i])
            z = round(float(sample_surface(ctx.H, ctx.grid, x, y)), 6)
            yaw = round(float(rng.uniform(0.0, 360.0)), 3)
            s = round(float(rng.uniform(*var["scale"])), 4)
            edge_d = float(sel["op"]["edge"][i])
            lean_w = 1.0 - smoothstep(0.0, var["edge_lean_m"], edge_d)
            u_t, u_a = rng.uniform(), rng.uniform()
            if lean_w > 0.0 and u_a < 0.5 + 0.5 * lean_w:  # edge trees mostly lean toward the opening
                d = sel["op"]["to_opening"][i]
                az = math.degrees(math.atan2(d[1], d[0])) + float(rng.normal(0.0, 25.0))
                tilt = var["tilt_max_deg"] * math.sqrt(0.35 + 0.65 * u_t) * (0.5 + 0.5 * lean_w)
            else:
                az = float(rng.uniform(0.0, 360.0))
                tilt = var["tilt_max_deg"] * math.sqrt(u_t) * 0.7
            az = round(az % 360.0, 3)
            tilt = round(min(tilt, var["tilt_max_deg"]), 4)
            q = tuple(round(c, 6) for c in pose_quaternion(yaw, tilt, az))  # = the JSON precision (dump_json ndigits 6)
            sp = rec["species"]
            counters[sp] = counters.get(sp, 0) + 1
            name = f"TREE_{sp}_v{vid.split('_v')[1]}_{idx:04d}"
            geoms = world_colliders(rec, (x, y, z), q, s)
            trees.append(
                {
                    "name": name,
                    "sf_id": name,
                    "sf_instance_id": idx,
                    "sf_class": "tree",
                    "sf_semantic_id": rec["semantic_id"],
                    "species": sp,
                    "variant": vid,
                    "age_class": rec["age_class"],
                    "layer": layer,
                    "location": [x, y, z],
                    "rotation_quat_wxyz": list(q),
                    "scale": s,
                    "yaw_deg": yaw,
                    "tilt_deg": tilt,
                    "tilt_azimuth_deg": az,
                    "lod_collections": rec["lod_collections"],
                    "height_m": round(rec["height_m"] * s, 3),
                    "crown_radius_m": round(rec["crown_radius_m"] * s, 3),
                    "base_sink_m": round(rec["base_sink_m"] * s, 4),
                    "footprint_r_m": round(rec["footprint_r_m"] * s, 4),
                    "site": {
                        "trail_edge_m": round(float(sel["op"]["trail_edge"][i]), 3),
                        "opening_edge_m": round(edge_d, 3),
                    },
                    "sf_physics": {
                        "type": "static",
                        "collider_source": f"asset_catalog.json#variants/{vid}/colliders (scaled by instance pose)",
                        "friction": [0.9, 0.005, 0.0001],
                        "geoms_world": geoms,
                        "soft_obstacle": (
                            {"type": "ground_foliage_disc", "radius_m": round(rec["crown_radius_m"] * s, 3),
                             "physics": "none (navigation cost only)"} if rec["soft_ground_foliage"] else None
                        ),
                    },
                }
            )
    stats = {
        "canopy": {k: v for k, v in canopy.items() if k in ("area_m2", "candidates", "candidate_density_per_ha", "target", "calibration", "footprint_r_m")},
        "young": {k: v for k, v in young.items() if k in ("area_m2", "candidates", "target", "calibration", "footprint_r_m")},
        "young_gap_fraction": float(young["gap"].mean()) if len(young["gap"]) else 0.0,
        "young_edge_fraction": float(young["edge_band"].mean()) if len(young["edge_band"]) else 0.0,
        "young_pioneer_fraction": float(young["pioneer"].mean()) if len(young["pioneer"]) else 0.0,
    }
    return {"trees": trees, "selection": stats}


# --------------------------------------------------------------------------- obstacles + routes


def collider_obstacle_raster(ctx: Context, trees: list[dict], band: tuple[float, float], soft: bool = False) -> np.ndarray:
    """Grid nodes covered by tree colliders within the height band above local ground (and soft foliage discs)."""
    g = ctx.grid
    blocked = np.zeros(ctx.H.shape, dtype=bool)
    for t in trees:
        x0, y0, z0 = t["location"]
        reach = t["footprint_r_m"] + 1.0
        if soft and t["sf_physics"]["soft_obstacle"]:
            reach = max(reach, t["sf_physics"]["soft_obstacle"]["radius_m"] + 0.5)
        j0 = max(int(math.floor((x0 - reach + g.half) / g.spacing)), 0)
        j1 = min(int(math.ceil((x0 + reach + g.half) / g.spacing)), g.n - 1)
        i0 = max(int(math.floor((y0 - reach + g.half) / g.spacing)), 0)
        i1 = min(int(math.ceil((y0 + reach + g.half) / g.spacing)), g.n - 1)
        xs = g.x[j0 : j1 + 1]
        ys = g.y[i0 : i1 + 1]
        X, Y = np.meshgrid(xs, ys)
        Z = ctx.H[i0 : i1 + 1, j0 : j1 + 1].astype(np.float64)
        hit = np.zeros(X.shape, dtype=bool)
        for c in t["sf_physics"]["geoms_world"]:
            f = np.asarray(c["fromto"]).reshape(2, 3)
            a, b, r = f[0], f[1], c["radius"]
            # sample the capsule axis densely; a node is blocked if a sample in the band lies within r horizontally
            n = max(2, int(np.linalg.norm(b - a) / 0.05) + 1)
            S = a[None] + np.linspace(0, 1, n)[:, None] * (b - a)[None]
            for s in S:
                hz = s[2] - Z  # height of the axis sample above the local ground at each node
                inband = (hz + r >= band[0]) & (hz - r <= band[1])
                hit |= inband & ((X - s[0]) ** 2 + (Y - s[1]) ** 2 <= r * r)
        if soft and t["sf_physics"]["soft_obstacle"]:
            rr = t["sf_physics"]["soft_obstacle"]["radius_m"]
            hit |= (X - x0) ** 2 + (Y - y0) ** 2 <= rr * rr
        blocked[i0 : i1 + 1, j0 : j1 + 1] |= hit
    return blocked


def route_recheck(ctx: Context, trees: list[dict], layout_dir: Path, obstacles: list[dict] | None = None) -> dict:
    """Robot route re-check. Modes: trees only (trunks; + young-spruce soft foliage) and, with obstacles,
    trees + rock / log / stump proxies (+ soft foliage and stump root flares). Pockets = free nodes unreachable from
    the dock (artificial barriers would show up here)."""
    from .obstacles import obstacle_raster
    from .routes import occupancy, route_check

    network = json.loads((Path(layout_dir) / "trails.json").read_text())["network"]
    band = tuple(ctx.cfg["placement"]["routes"]["obstacle_band_m"])
    step = float(ctx.cfg["robot_envelope"]["step_height_m"])
    out = {}
    H = ctx.H.astype(np.float64)
    base = route_check(H, ctx.grid, ctx.cabin, ctx.zones, network, ctx.cfg)
    tread = np.zeros(ctx.H.shape, dtype=bool)
    for t in ctx.trails:
        d, _ = polyline_field(t.pts, ctx.grid.x, ctx.grid.y, t.width / 2.0)
        tread |= np.isfinite(d) & (d <= max(t.width / 2.0 - 0.45, 0.2))  # tread core the robot centre uses
    free_base, _, _ = occupancy(H, ctx.grid, ctx.cabin, ctx.cfg)
    core = tread & free_base
    modes = [("trunks", False, False), ("trunks_and_soft_foliage", True, False)]
    if obstacles is not None:
        modes += [("trees_and_obstacles", False, True), ("trees_obstacles_and_soft", True, True)]
    cell = ctx.grid.spacing**2
    for mode, soft, with_obs in modes:
        extra = collider_obstacle_raster(ctx, trees, band, soft=soft)
        n_tree = int(extra.sum())
        if with_obs:
            ob = obstacle_raster(ctx, obstacles, band, step, soft=soft)
            extra = extra | ob
        rc = route_check(H, ctx.grid, ctx.cabin, ctx.zones, network, ctx.cfg, extra_blocked=extra)
        free = rc.pop("_free")
        steps = rc.pop("_steps")
        rc["tree_blocked_nodes"] = n_tree
        if with_obs:
            rc["obstacle_blocked_nodes"] = int(ob.sum())
            rc["isolated_free_m2"] = round(float((free & (steps < 0)).sum() * cell), 3)
        rc["trail_core_nodes"] = int(core.sum())
        rc["trail_core_free_fraction"] = float(free[core].mean()) if core.any() else 1.0
        detours = []
        for a, b in zip(base["sources"], rc["sources"]):
            if a["approx_path_m"] and b["approx_path_m"]:
                detours.append(b["approx_path_m"] / a["approx_path_m"])
        rc["max_path_ratio_vs_no_trees"] = float(max(detours)) if detours else None
        out[mode] = rc
    out["no_trees_reference"] = {"all_pass": base["all_pass"], "free_fraction": base["free_fraction"]}
    out["obstacle_band_m"] = list(band)
    out["step_height_m"] = step
    out["all_pass"] = all(out[m]["all_pass"] and out[m]["trail_core_free_fraction"] >= 1.0 for m, _, _ in modes)
    return out


# --------------------------------------------------------------------------- statistics + output


def nearest_neighbour(P: np.ndarray) -> np.ndarray:
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    np.fill_diagonal(D, np.inf)
    return D.min(1)


def summarise(ctx: Context, result: dict) -> dict:
    trees = result["trees"]
    sel = result["selection"]
    P = np.array([t["location"][:2] for t in trees])
    nn = nearest_neighbour(P)
    surf = []
    R = np.array([t["footprint_r_m"] for t in trees])
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]) - R[:, None] - R[None, :]
    np.fill_diagonal(D, np.inf)
    surf = D.min(1)
    by_layer: dict = {}
    for layer in ("canopy", "young"):
        ts = [t for t in trees if t["layer"] == layer]
        area = sel[layer]["area_m2"]
        by_layer[layer] = {
            "count": len(ts),
            "forested_area_m2": round(area, 1),
            "density_per_ha_forested": round(len(ts) / area * 1e4, 1),
            "density_per_ha_world": round(len(ts) / (ctx.grid.size**2) * 1e4, 1),
            "by_species": {s: sum(t["species"] == s for t in ts) for s in SPECIES},
            "by_variant": {v: sum(t["variant"] == v for t in ts) for v in sorted({t["variant"] for t in ts})},
        }
    # Clark-Evans aggregation index of the canopy (R < 1 clumped, 1 random, > 1 regular)
    can = np.array([t["location"][:2] for t in trees if t["layer"] == "canopy"])
    lam = len(can) / sel["canopy"]["area_m2"]
    ce = float(nearest_neighbour(can).mean() / (0.5 / math.sqrt(lam))) if len(can) > 1 else None
    tri = {"LOD%d" % k: int(sum(ctx.variants[t["variant"]]["lod_tris"][k] for t in trees)) for k in range(4)}
    return {
        "counts": {"total": len(trees), **{k: v["count"] for k, v in by_layer.items()}},
        "layers": by_layer,
        "spacing": {
            "min_centre_to_centre_m": round(float(nn.min()), 4),
            "mean_nearest_neighbour_m": round(float(nn.mean()), 3),
            "min_collider_surface_gap_m": round(float(surf.min()), 4),
            "clark_evans_canopy": round(ce, 3) if ce is not None else None,
        },
        "variation": {
            "scale_range": [min(t["scale"] for t in trees), max(t["scale"] for t in trees)],
            "tilt_max_deg": max(t["tilt_deg"] for t in trees),
        },
        "clearance": {
            "min_trail_edge_to_footprint_m": round(min(t["site"]["trail_edge_m"] - t["footprint_r_m"] for t in trees), 4),
        },
        "instanced_triangles_if_all_at_lod": tri,
        "selection": sel,
    }


def build_placements(cfg: dict, layout_dir: Path, catalog_path: Path = CATALOG_PATH, routes: bool = True,
                     with_obstacles: bool = True) -> dict:
    ctx = load_context(cfg, layout_dir, catalog_path)
    result = place_trees(ctx)
    doc = {
        "schema": SCHEMA,
        "generator_version": GENERATOR_VERSION,
        "placement_version": cfg["placement"]["version"],
        "seed": int(cfg["world"]["seed"]),
        "placement_config_hash": placement_config_hash(cfg),
        "layout_config_hash": ctx.meta["config_hash"],
        "heightfield_sha16": ctx.meta["heightfield_sha16"],
        "tree_variants": {v: {"skeleton_sha256": r["skeleton_sha256"], "footprint_r_m": round(r["footprint_r_m"], 4),
                              "lod_collections": r["lod_collections"], "lod_tris": r["lod_tris"]}
                          for v, r in ctx.variants.items()},
        "conventions": {
            "units": "m, degrees",
            "frame": "Z up, +X east, +Y north; origin cabin centre; z = 0 lowest terrain point",
            "location": "trunk axis at nominal ground contact; z = exact SW->NE heightfield surface at (x, y)",
            "rotation": "rotation_quat_wxyz = q_tilt * q_yaw; tilt_azimuth_deg = lean direction CCW from +X",
            "scale": "uniform; colliders scale with it",
            "instancing": "link SRC_TREE_<variant>_LOD<k> from forest/assets/library/trees.blend; LOD is render-only",
            "colliders": "sf_physics.geoms_world = tree library variant capsules transformed by the instance pose (MuJoCo fromto + radius)",
        },
        "summary": summarise(ctx, result),
        "trees": result["trees"],
    }
    obstacles = None
    if with_obstacles and "obstacles" in cfg:  # Rocks, logs, stumps placed after the frozen trees
        from .obstacles import obstacle_config_hash, obstacle_summary, place_obstacles

        res = place_obstacles(ctx, result["trees"])
        obstacles = res["obstacles"]
        doc["obstacle_version"] = cfg["obstacles"]["version"]
        doc["obstacle_config_hash"] = obstacle_config_hash(cfg)
        doc["obstacle_variants"] = res["variants"]
        doc["obstacle_conventions"] = {
            "origin": "XY = variant bounding-box centre; z = scan ground plane; location z = highest pose with every "
                      "ground-contact point at or below the terrain, minus a burial",
            "instancing": "link SRC_<CLASS>_<variant> from forest/assets/library/obstacles.blend",
            "colliders": "sf_physics.geoms_world: rock = convex mesh (vertices_world, or mesh + pos/quat/scale), "
                         "log = capsules, stump = cylinder (root flare = soft footprint)",
        }
        doc["obstacle_summary"] = obstacle_summary(obstacles, res["variants"])
        doc["obstacles"] = obstacles
    if routes:
        doc["routes"] = route_recheck(ctx, result["trees"], layout_dir, obstacles)
    return doc
