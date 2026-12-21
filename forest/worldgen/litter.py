"""Litter zones and items (pure numpy, deterministic).

Placement (world.toml [litter]):
  * zone item counts: items_total spread over the 8 layout litter zones with seeded density jitter (sums exactly);
  * positions: uniform in each zone disc (radius - zone_edge_m), accepted only on grid nodes that the robot reaches from
    the dock in the CONSERVATIVE vegetation route mode (trees + obstacles + soft foliage + vegetation discs, all
    inflated by the robot envelope). Every other route mode blocks a subset, so each item is reachable in all five modes;
  * spacing >= min_spacing_m; type / variant / state from the configured mixes.
Pose: rests on the exact SW->NE heightfield surface (geometry.sample_surface). Lying items: cylinder axis in the local
tangent plane, centre = contact + n * r; upright / crushed cans: axis = surface normal, centre = contact + n * h / 2.
The contact error (gap / penetration along the support line or rim) is measured and recorded.
Physics values (exported by physics/world_model.py): free-joint cylinder collider, mass from the plan (bottle 15 g, can 13 g),
thin-walled closed-cylinder inertia, friction. No item is taller than the robot step height, so litter adds no
route obstacle (the accepted route results stay exact).
Output: forest/exports/litter/litter_manifest.json (+ litter_map.png by scripts/generate_litter.py).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .config import REPO_ROOT
from .geometry import sample_surface

LITTER_DIR = REPO_ROOT / "forest" / "exports" / "litter"
SCHEMA = "saving_forest.litter/1"
SEMANTIC = {"bottle": 50, "can": 51}


def litter_config_hash(cfg: dict) -> str:
    blob = json.dumps({k: cfg[k] for k in ("world", "zones", "litter")}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _rng(cfg: dict, k: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(cfg["world"]["seed"]), int(cfg["litter"]["seed_stream"]), k]))


def _pick(rng, table: dict) -> str:
    keys = sorted(table)
    w = np.array([table[k] for k in keys], dtype=np.float64)
    return keys[int(np.searchsorted(np.cumsum(w / w.sum()), rng.uniform(), side="right").clip(0, len(keys) - 1))]


def thin_cylinder_inertia(m: float, r: float, h: float) -> list[float]:
    """Closed thin-walled cylinder (side + two end discs), axis = local Z: [Ixx, Iyy, Izz] about the centre."""
    a_side, a_cap = 2 * math.pi * r * h, math.pi * r * r
    ms = m * a_side / (a_side + 2 * a_cap)
    mc = m - ms
    izz = ms * r * r + mc * r * r / 2
    ixx = ms * (r * r / 2 + h * h / 12) + mc * (r * r / 4 + (h / 2) ** 2)
    return [round(ixx, 10), round(ixx, 10), round(izz, 10)]


def surface_normal(H, grid, x: float, y: float, d: float = 0.1) -> np.ndarray:
    zx = (sample_surface(H, grid, x + d, y) - sample_surface(H, grid, x - d, y)) / (2 * d)
    zy = (sample_surface(H, grid, x, y + d) - sample_surface(H, grid, x, y - d)) / (2 * d)
    n = np.array([-zx, -zy, 1.0])
    return n / np.linalg.norm(n)


def frame_quat(xa: np.ndarray, za: np.ndarray) -> tuple[float, float, float, float]:
    """Unit quaternion (w, x, y, z) of the rotation whose local X / Z axes map to xa / za (orthonormalised)."""
    z = za / np.linalg.norm(za)
    x = xa - z * (xa @ z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], 1)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = (0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        v = [0.0, 0.0, 0.0]
        v[i] = 0.25 * s
        v[j] = (R[j, i] + R[i, j]) / s
        v[k] = (R[k, i] + R[i, k]) / s
        q = ((R[k, j] - R[j, k]) / s, *v)
    q = np.asarray(q)
    q = q / np.linalg.norm(q)
    return tuple(float(c) for c in (q if q[0] >= 0 else -q))


def contact_error(H, grid, center, axis, n, r, h, pose) -> dict:
    """Signed distance of the support points to the terrain (positive = gap, negative = penetration), metres."""
    pts = []
    if pose == "lying":
        for t in np.linspace(-h / 2, h / 2, 9):
            pts.append(center - n * r + axis * t)
    else:
        u = np.cross(axis, [1.0, 0.0, 0.0])
        if np.linalg.norm(u) < 1e-6:
            u = np.cross(axis, [0.0, 1.0, 0.0])
        u = u / np.linalg.norm(u)
        v = np.cross(axis, u)
        for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
            pts.append(center - axis * h / 2 + r * (math.cos(a) * u + math.sin(a) * v))
    d = [float(p[2] - sample_surface(H, grid, float(p[0]), float(p[1]))) for p in pts]
    return {"min_m": round(min(d), 5), "max_m": round(max(d), 5)}


def conservative_reach(cfg: dict, layout_dir: Path):
    """steps-from-dock grid in the most conservative vegetation route mode (as scripts/check_vegetation_sensitivity.py)."""
    from .routes import route_check
    from .vegetation import VEG_DIR, VegContext, _base_soft_extra, soft_raster

    vc = VegContext(cfg, Path(layout_dir))
    soft = json.loads((VEG_DIR / "soft_obstacles.json").read_text())["discs"]
    network = json.loads((Path(layout_dir) / "trails.json").read_text())["network"]
    ctx = vc.ctx
    rc = route_check(ctx.H.astype(np.float64), ctx.grid, ctx.cabin, ctx.zones, network, cfg,
                     extra_blocked=_base_soft_extra(vc) | soft_raster(vc, soft))
    sources = {s["source"]: s["reachable"] for s in rc["sources"]}
    return ctx, rc["_steps"], sources


def generate_litter(cfg: dict, layout_dir: Path, out_dir: Path = LITTER_DIR) -> dict:
    lc = cfg["litter"]
    ctx, steps, sources = conservative_reach(cfg, layout_dir)
    H, grid = ctx.H.astype(np.float64), ctx.grid
    zones = ctx.zones.litter
    # zone counts: jittered weights -> largest-remainder rounding to exactly items_total
    rng = _rng(cfg, 1)
    w = 1.0 + lc["zone_weight_jitter"] * (2 * rng.uniform(size=len(zones)) - 1)
    raw = w / w.sum() * lc["items_total"]
    counts = np.floor(raw).astype(int)
    for k in np.argsort(-(raw - counts))[: lc["items_total"] - counts.sum()]:
        counts[k] += 1
    items, zrecs = [], []
    idx = 0
    rng_p = _rng(cfg, 2)
    rng_t = _rng(cfg, 3)
    rng_o = _rng(cfg, 4)
    for zi, (z, cnt) in enumerate(zip(zones, counts)):
        cx, cy = z["center"]
        rmax = z["radius_m"] - lc["zone_edge_m"]
        placed: list[np.ndarray] = []
        tries = 0
        zone_items = []
        while len(placed) < cnt and tries < 5000:
            tries += 1
            a, rr = rng_p.uniform(0, 2 * math.pi), rmax * math.sqrt(rng_p.uniform())
            p = np.array([cx + rr * math.cos(a), cy + rr * math.sin(a)])
            i, j = int(round((p[1] + grid.half) / grid.spacing)), int(round((p[0] + grid.half) / grid.spacing))  # nearest node
            if not (0 <= i < H.shape[0] and 0 <= j < H.shape[1]) or steps[i, j] < 0:
                continue
            if any(np.hypot(*(p - q)) < lc["min_spacing_m"] for q in placed):
                continue
            placed.append(p)
            typ = _pick(rng_t, lc["type_mix"])
            if typ == "bottle":
                variant, state, dims, pose = _pick(rng_t, lc["bottle_variants"]), "intact", lc["bottle"], "lying"
            else:
                col, state = _pick(rng_t, lc["can_colorways"]), _pick(rng_t, lc["can_states"])
                variant = f"{col}_{state}"
                dims = lc["can_crushed"] if state == "crushed" else lc["can"]
                pose = "crushed" if state == "crushed" else ("upright" if rng_t.uniform() < lc["can_upright_share"] else "lying")
            r, h, m = dims["radius_m"], dims["height_m"], dims["mass_kg"]
            n = surface_normal(H, grid, float(p[0]), float(p[1]))
            yaw = rng_o.uniform(0, 2 * math.pi)
            dirh = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            ground = np.array([p[0], p[1], sample_surface(H, grid, float(p[0]), float(p[1]))])
            if pose == "lying":
                axis = dirh - n * (dirh @ n)
                axis = axis / np.linalg.norm(axis)
                center = ground + n * r
                q = frame_quat(n, axis)              # local Z = cylinder axis, local X = surface normal
            else:
                axis = n
                center = ground + n * h / 2
                q = frame_quat(dirh, n)
            idx += 1
            name = f"LITTER_{typ}_{idx:04d}"
            rec = {
                "name": name, "sf_id": name, "sf_instance_id": idx, "sf_class": "litter", "sf_semantic_id": SEMANTIC[typ],
                "type": typ, "variant": f"{typ}_{variant}", "state": state, "pose": pose, "zone": z["name"],
                "location": [round(float(c), 6) for c in center], "rotation_quat_wxyz": [round(c, 6) for c in q],
                "dims_m": {"radius": r, "height": h}, "height_above_ground_m": round(float(2 * r if pose == "lying" else h), 4),
                "contact": contact_error(H, grid, center, axis, n, r, h, pose),
                "surface_slope_deg": round(math.degrees(math.acos(float(n[2]))), 3),
                "reach_steps_from_dock": int(steps[i, j]), "reach_path_m": round(float(steps[i, j] * grid.spacing), 2),
                "sf_physics": {"type": "free_joint", "geom": "cylinder", "size_mujoco": [r, h / 2], "mass_kg": m,
                               "inertia_diag_kgm2": thin_cylinder_inertia(m, r, h), "friction_proposal": lc["friction_proposal"],
                               "status": "exported by physics/world_model.py"},
            }
            items.append(rec)
            zone_items.append(name)
        zrecs.append({"name": z["name"], "center": [round(float(cx), 4), round(float(cy), 4)], "radius_m": z["radius_m"],
                      "items": zone_items, "count": len(zone_items), "requested": int(cnt),
                      "density_per_m2": round(len(zone_items) / (math.pi * z["radius_m"] ** 2), 4),
                      "type_mix": {t: sum(1 for it in items if it["zone"] == z["name"] and it["type"] == t) for t in ("bottle", "can")},
                      "randomization": {"type_mix": lc["type_mix"], "bottle_variants": lc["bottle_variants"], "can_colorways": lc["can_colorways"],
                                        "can_states": lc["can_states"], "edge_m": lc["zone_edge_m"], "min_spacing_m": lc["min_spacing_m"]},
                      "route_source_reachable_conservative": bool(sources.get(f"litter:{z['name']}", False)),
                      "sf_class": "litter_zone", "sf_physics": "none"})
    man = {
        "schema": SCHEMA, "version": lc["version"], "litter_config_hash": litter_config_hash(cfg),
        "items": items, "zones": zrecs,
        "totals": {"items": len(items), "bottles": sum(it["type"] == "bottle" for it in items), "cans": sum(it["type"] == "can" for it in items),
                   "by_pose": {p: sum(it["pose"] == p for it in items) for p in ("lying", "upright", "crushed")},
                   "by_variant": {v: sum(it["variant"] == v for it in items) for v in sorted({it["variant"] for it in items})}},
        "placement_rule": "reachable from the dock in the conservative vegetation route mode (=> all five modes)",
        "max_height_above_ground_m": max(it["height_above_ground_m"] for it in items),
        "step_height_m": cfg["robot_envelope"]["step_height_m"],
        "physics": "exported by physics/world_model.py as free bodies",
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "litter_manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    return man
