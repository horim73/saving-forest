"""Deterministic, visual-only vegetation placement (pure numpy + stdlib; importable inside Blender).

Inputs (frozen, never modified): world.toml [vegetation] (+ layout / zones / robot envelope), the stage-1 layout
(heightfield, trails, masks), placements.json (482 trees, 83 obstacles), the vegetation catalog.
Outputs: forest/exports/vegetation/ - per layer: <layer>_{ids,pos,quat,scale,variant,tier,tint}.npy, fields/*.npy,
vegetation_manifest.json (hashes, counts, tiers, diagnostics, soft obstacles, routes).

Fields (0.5 m raster; ESTIMATED / PROCEDURAL PROXIES unless stated):
    light        1 - crown cover. Cover = 1 - prod(1 - opacity_species * disc(crown radius)), a vertical-projection
                 estimate (not a radiative measurement), blurred by a penumbra sigma.
    share_*      species shares of the crown cover (birch / beech / spruce), blurred (estimated).
    moisture     procedural proxy: swale proximity + topographic lows of the measured heightfield.
    slope        measured (heightfield gradient).
    deadwood     distance to the obstacle footprints (measured from placements.json).
Points: per layer a jittered grid of candidates (one per cell; deterministic from the stable id), thinned by an
ecological density, fBm clumping, then hard exclusions that depend on the plant's height. Ids are stable
(layer | sub-generator | i | j); tiers are nested subsets by a hash of the id (u < threshold).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .config import REPO_ROOT, make_grid
from .geometry import gaussian_blur, rect_sdf, resample_polyline, sample_surface, smoothstep
from .noise import fbm
from .zones import clearing_norm

VEG_DIR = REPO_ROOT / "forest" / "exports" / "vegetation"
VEG_CATALOG = REPO_ROOT / "forest" / "assets" / "vegetation_catalog.json"
LAYER_CODES = {"L1_litter": 1, "L2_debris": 2, "L3_moss": 3, "L4_grass": 4, "L4_forb": 5, "L5_fern": 6, "L6_shrub": 7, "L7_sapling": 8}
SEMANTIC = {"L1_litter": 40, "L2_debris": 41, "L3_moss": 42, "L4_grass": 43, "L4_forb": 43, "L5_fern": 44, "L6_shrub": 45, "L7_sapling": 46}
# vertical influence of the terrain normal (1 = lie on the ground, 0 = upright)
ALIGN = {"L1_litter": 1.0, "L2_debris": 1.0, "L3_moss": 1.0, "L4_grass": 0.6, "L4_forb": 0.7, "L5_fern": 0.8, "L6_shrub": 0.25, "L7_sapling": 0.1}
TALL = ("L5_fern", "L6_shrub", "L7_sapling")


# --------------------------------------------------------------------------- variants


def procedural_variants(cfg: dict) -> dict[str, dict]:
    """Nominal dimensions of the procedural assets (forest/blender/build_vegetation_procedural.py builds exactly these)."""
    pc = cfg["vegetation"]["procedural"]
    out = {}
    for sp in ("birch", "beech", "needle"):
        for k in range(1, 7):
            out[f"litter_{sp}_c{k:02d}"] = {"layer": "L1_litter", "height": 0.05, "radius": pc["litter_cluster_m"] / 2, "kind": sp}
    for name, h, n in (("lawn", pc["grass_height_m"]["lawn"], 3), ("woodland", pc["grass_height_m"]["woodland"], 4),
                       ("tussock", pc["grass_height_m"]["tussock"], 2)):
        for k in range(1, n + 1):
            out[f"grass_{name}_v{k:02d}"] = {"layer": "L4_grass", "height": round(h * (0.85 + 0.1 * k), 4), "radius": 0.12 if name == "lawn" else 0.18,
                                            "kind": name}
    for k, r in enumerate(pc["moss_patch_radius_m"], start=1):
        out[f"moss_patch_v{k:02d}"] = {"layer": "L3_moss", "height": 0.05, "radius": r, "kind": "moss"}
    for name in ("hazel", "bramble"):
        h0, h1 = pc[f"{name}_height_m"]
        r0, r1 = pc[f"{name}_radius_m"]
        for k in range(4):
            f = k / 3
            out[f"{name}_v{k + 1:02d}"] = {"layer": "L6_shrub", "height": round(h0 + f * (h1 - h0), 4), "radius": round(r0 + f * (r1 - r0), 4),
                                         "kind": name}
    return out


LIBRARY_LAYERS = {  # plant library parts used per layer (shrub_02 kept sparsely as an edge sprig)
    "L2_debris": ["dry_branches_"], "L4_forb": ["nettle_", "dandelion_01_", "weed_02_", "shrub_03_", "shrub_04_"],
    "L5_fern": ["fern_02_"], "L6_shrub": ["shrub_02_"], "L7_sapling": ["fir_sapling_", "pine_sapling_small_"],
}


PROC_CATALOG = REPO_ROOT / "forest" / "assets" / "vegetation_procedural_catalog.json"


def variant_table(cfg: dict, catalog: dict) -> dict[str, list[dict]]:
    """Per layer, the ordered list of variants: name, collection prefix, height and footprint radius. Procedural shrubs use
    the dimensions measured on the built mesh (vegetation_procedural_catalog.json) when it exists."""
    table: dict[str, list[dict]] = {k: [] for k in LAYER_CODES}
    built = json.loads(PROC_CATALOG.read_text())["variants"] if PROC_CATALOG.exists() else {}
    for name, v in sorted(procedural_variants(cfg).items()):
        h, r = v["height"], v["radius"]
        if v["layer"] == "L6_shrub" and name in built:
            d = built[name]["levels"]["L0"]["dims_m"]
            h, r = d["height"], d["radius"]
        table[v["layer"]].append({"name": name, "source": "procedural", "collection": f"SRC_VEGP_{name}", "height": h,
                                  "radius": r, "kind": v["kind"]})
    for part, p in sorted(catalog["parts"].items()):
        for layer, prefixes in LIBRARY_LAYERS.items():
            if any(part.startswith(pre) for pre in prefixes):
                d = p["dimensions_m"]
                table[layer].append({"name": part, "source": "library", "collection": f"SRC_VEG_{part}", "height": d["z_max"],
                                     "radius": round(0.5 * max(d["x"], d["y"]), 4), "kind": p["asset"]})
        if part.startswith("root_cluster_02_"):
            d = p["dimensions_m"]
            table["L2_debris"].append({"name": part, "source": "library", "collection": f"SRC_VEG_{part}", "height": d["z_max"],
                                       "radius": round(0.5 * max(d["x"], d["y"]), 4), "kind": "root"})
    return table


# --------------------------------------------------------------------------- hashing


def _mix(x: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser on uint64 arrays (wrap-around arithmetic)."""
    x = x.astype(np.uint64)
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return x


def uhash(ids: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Uniform [0, 1) from (id, stream k, seed); independent per k."""
    with np.errstate(over="ignore"):
        x = _mix(ids ^ _mix(np.full(ids.shape, (seed * 1000003 + k * 7919 + 1), dtype=np.uint64)))
    return (x >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)


def make_ids(layer: str, sub: int, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    return (np.uint64(LAYER_CODES[layer]) << np.uint64(56)) | (np.uint64(sub) << np.uint64(48)) | \
        (i.astype(np.uint64) << np.uint64(24)) | j.astype(np.uint64)


# --------------------------------------------------------------------------- context + fields


class VegContext:
    def __init__(self, cfg: dict, layout_dir: Path):
        from .placement import load_context

        self.cfg = cfg
        self.vc = cfg["vegetation"]
        self.ctx = load_context(cfg, layout_dir)
        self.layout_dir = Path(layout_dir)
        self.grid = make_grid(cfg)
        self.H = self.ctx.H
        self.doc = json.loads((self.layout_dir / "placements.json").read_text())
        self.trees = self.doc["trees"]
        self.obstacles = self.doc["obstacles"]
        self.catalog = json.loads(VEG_CATALOG.read_text())
        self.table = variant_table(cfg, self.catalog)
        self.seed = int(cfg["world"]["seed"]) * 10 + int(self.vc["seed_stream"])
        self.half = self.grid.half
        self.trails = json.loads((self.layout_dir / "trails.json").read_text())["trails"]
        m = self.layout_dir / "masks"
        self.edge_mask = np.load(m / "node_trail_edge_dist.npy").astype(np.float64)
        self.nearest_mask = np.load(m / "node_trail_nearest.npy")
        self.yard_idx = {k for k, t in enumerate(self.trails) if t["class"] == "yard"}
        self.fields = self._fields()

    # -- raster helpers
    def _raster(self):
        r = float(self.vc["field_res_m"])
        c = np.arange(-self.half + r / 2, self.half, r)
        return r, c

    def sample(self, name: str, P: np.ndarray) -> np.ndarray:
        r, c = self._raster()
        F = self.fields[name]
        fx = np.clip((P[:, 0] - c[0]) / r, 0, len(c) - 1.000001)
        fy = np.clip((P[:, 1] - c[0]) / r, 0, len(c) - 1.000001)
        j0, i0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
        u, v = fx - j0, fy - i0
        return (F[i0, j0] * (1 - u) * (1 - v) + F[i0, j0 + 1] * u * (1 - v) + F[i0 + 1, j0] * (1 - u) * v + F[i0 + 1, j0 + 1] * u * v)

    def node_sample(self, A: np.ndarray, P: np.ndarray) -> np.ndarray:
        g = self.grid
        fi, fj = g.to_index(P[:, 0], P[:, 1])
        i0 = np.clip(np.floor(fi).astype(int), 0, g.n - 2)
        j0 = np.clip(np.floor(fj).astype(int), 0, g.n - 2)
        v, u = np.clip(fi - i0, 0, 1), np.clip(fj - j0, 0, 1)
        return A[i0, j0] * (1 - u) * (1 - v) + A[i0, j0 + 1] * u * (1 - v) + A[i0 + 1, j0] * (1 - u) * v + A[i0 + 1, j0 + 1] * u * v

    def _fields(self) -> dict:
        r, c = self._raster()
        X, Y = np.meshgrid(c, c)
        n = len(c)
        op = self.vc["species_opacity"]
        logT = np.zeros((n, n))
        sp_cov = {s: np.zeros((n, n)) for s in ("birch", "beech", "spruce")}
        for t in self.trees:
            x, y = t["location"][:2]
            R = float(t["crown_radius_m"])
            o = op[t["species"]] * (self.vc["young_opacity_factor"] if t["layer"] == "young" else 1.0)
            j0, j1 = max(int((x - R * 1.2 - c[0]) / r), 0), min(int((x + R * 1.2 - c[0]) / r) + 2, n)
            i0, i1 = max(int((y - R * 1.2 - c[0]) / r), 0), min(int((y + R * 1.2 - c[0]) / r) + 2, n)
            d = np.hypot(X[i0:i1, j0:j1] - x, Y[i0:i1, j0:j1] - y)
            disc = 1.0 - smoothstep(0.8 * R, 1.15 * R, d)
            a = o * disc
            logT[i0:i1, j0:j1] += np.log(np.clip(1.0 - a, 1e-4, 1.0))
            sp_cov[t["species"]][i0:i1, j0:j1] += a
        cover = gaussian_blur(1.0 - np.exp(logT), self.vc["penumbra_sigma_m"] / r)
        tot = sum(sp_cov.values()) + 1e-6
        shares = {s: gaussian_blur(v / tot * (tot > 0.02), self.vc["species_sigma_m"] / r) for s, v in sp_cov.items()}
        norm = sum(shares.values()) + 1e-9
        P = np.stack([X.ravel(), Y.ravel()], 1)
        from .placement import swale_moisture

        Hs = sample_surface(self.H, self.grid, X, Y)
        low = gaussian_blur(Hs, 8.0 / r) - Hs  # > 0 in local hollows
        moist = np.clip(0.65 * swale_moisture(self.ctx, P).reshape(n, n) + 0.35 * smoothstep(-0.05, 0.25, low), 0, 1)
        e = 0.75
        gx = (sample_surface(self.H, self.grid, X + e, Y) - sample_surface(self.H, self.grid, X - e, Y)) / (2 * e)
        gy = (sample_surface(self.H, self.grid, X, Y + e) - sample_surface(self.H, self.grid, X, Y - e)) / (2 * e)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        dead = np.full((n, n), 99.0)
        from .obstacles import point_poly_dist

        for o in self.obstacles:
            F = np.asarray(o["footprint_xy"])
            lo, hi = F.min(0) - 4, F.max(0) + 4
            jj = (c >= lo[0]) & (c <= hi[0])
            ii = (c >= lo[1]) & (c <= hi[1])
            if not (ii.any() and jj.any()):
                continue
            sx, sy = np.meshgrid(c[jj], c[ii])
            d = point_poly_dist(np.stack([sx.ravel(), sy.ravel()], 1), F).reshape(sx.shape)
            dead[np.ix_(ii, jj)] = np.minimum(dead[np.ix_(ii, jj)], d)
        return {"light": 1.0 - cover, "cover": cover, "share_birch": shares["birch"] / norm, "share_beech": shares["beech"] / norm,
                "share_spruce": shares["spruce"] / norm, "moisture": moist, "slope_deg": slope, "deadwood_dist": dead}

    # -- per-point geometry
    def trail_edge(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Signed distance to the nearest trail tread edge (layout mask, bilinear) and whether that trail is a yard."""
        te = self.node_sample(self.edge_mask, P)
        return te, self.yard_edge(P) < 0.0

    def yard_edge(self, P: np.ndarray) -> np.ndarray:
        """Exact signed distance to the yard treads (the short gravel links inside the clearing)."""
        out = np.full(len(P), 99.0)
        for k in self.yard_idx:
            t = self.trails[k]
            line = np.asarray(t["points"], dtype=np.float64)
            lo, hi = line.min(0) - t["width_m"], line.max(0) + t["width_m"]
            m = np.flatnonzero((P[:, 0] >= lo[0]) & (P[:, 0] <= hi[0]) & (P[:, 1] >= lo[1]) & (P[:, 1] <= hi[1]))
            A, B = line[:-1], line[1:]
            AB = B - A
            for c in range(0, len(m), 5000):
                idx = m[c : c + 5000]
                Q = P[idx]
                tt = np.clip(((Q[:, None] - A[None]) * AB[None]).sum(-1) / np.maximum((AB**2).sum(1), 1e-12)[None], 0, 1)
                d = np.sqrt(((Q[:, None] - (A[None] + tt[..., None] * AB[None])) ** 2).sum(-1)).min(1) - t["width_m"] / 2
                out[idx] = np.minimum(out[idx], d)
        return out

    def tree_gap(self, P: np.ndarray) -> np.ndarray:
        """Distance from P to the nearest trunk collider footprint (bucketed exact computation)."""
        TP = np.array([t["location"][:2] for t in self.trees])
        TR = np.array([t["footprint_r_m"] for t in self.trees])
        out = np.full(len(P), 99.0)
        cell = 4.0
        bi = np.floor((P + self.half) / cell).astype(int)
        key = bi[:, 0] * 1000 + bi[:, 1]
        order = np.argsort(key, kind="stable")
        ks = key[order]
        for t, (x, y) in enumerate(TP):
            cx, cy = int((x + self.half) // cell), int((y + self.half) // cell)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    kk = (cx + dx) * 1000 + (cy + dy)
                    a, b = np.searchsorted(ks, kk), np.searchsorted(ks, kk, side="right")
                    if a == b:
                        continue
                    idx = order[a:b]
                    d = np.hypot(P[idx, 0] - x, P[idx, 1] - y) - TR[t]
                    out[idx] = np.minimum(out[idx], d)
        return out

    def obstacle_gap(self, P: np.ndarray) -> np.ndarray:
        from .obstacles import point_poly_dist

        out = np.full(len(P), 99.0)
        for o in self.obstacles:
            F = np.asarray(o["footprint_xy"])
            lo, hi = F.min(0) - 2.0, F.max(0) + 2.0
            m = (P[:, 0] >= lo[0]) & (P[:, 0] <= hi[0]) & (P[:, 1] >= lo[1]) & (P[:, 1] <= hi[1])
            if m.any():
                out[m] = np.minimum(out[m], point_poly_dist(P[m], F))
        return out

    def zone_info(self, P: np.ndarray) -> dict:
        z = self.ctx.zones
        cab = self.ctx.cabin
        pad = cab.pad
        lit = np.full(len(P), 99.0)
        for lz in z.litter:
            lit = np.minimum(lit, np.hypot(P[:, 0] - lz["center"][0], P[:, 1] - lz["center"][1]) - lz["radius_m"])
        glade = np.full(len(P), 99.0)
        for g in z.glades:
            glade = np.minimum(glade, np.hypot(P[:, 0] - g["center"][0], P[:, 1] - g["center"][1]) / g["radius_m"])
        dock = np.minimum(np.hypot(P[:, 0] - cab.dock[0], P[:, 1] - cab.dock[1]), np.hypot(P[:, 0] - cab.ramp_front[0], P[:, 1] - cab.ramp_front[1]))
        return {"litter": lit, "glade_norm": glade, "dock": dock,
                "pad": rect_sdf(P[:, 0], P[:, 1], pad.xmin, pad.xmax, pad.ymin, pad.ymax, cab.pad_corner_radius),
                "clearing_norm": clearing_norm(P[:, 0], P[:, 1], z.clearing)}


# --------------------------------------------------------------------------- generators


def _grid_candidates(vc: VegContext, layer: str, cell: float, sub: int = 0):
    n = int(math.ceil(2 * vc.half / cell))
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    i, j = i.ravel(), j.ravel()
    ids = make_ids(layer, sub, i, j)
    jx, jy = uhash(ids, 1, vc.seed), uhash(ids, 2, vc.seed)
    P = np.stack([-vc.half + (j + 0.1 + 0.8 * jx) * cell, -vc.half + (i + 0.1 + 0.8 * jy) * cell], 1)
    m = (np.abs(P) <= vc.half - vc.vc["boundary_margin_m"]).all(1)
    return ids[m], P[m]


def _clump(vc: VegContext, P: np.ndarray, wavelength: float, contrast: float, k: int) -> np.ndarray:
    f = fbm(P[:, 0] / wavelength, P[:, 1] / wavelength, vc.seed + 31 * k, octaves=3)
    return np.exp(contrast * f / max(float(np.std(f)), 1e-9) * 0.5)


def _keep(vc, ids, density, cell):
    return uhash(ids, 3, vc.seed) < np.clip(density * cell * cell, 0, 1)


def _pick(vc, ids, weights: np.ndarray, k: int = 4) -> np.ndarray:
    """Weighted variant choice per point (weights N x V, rows need not be normalised)."""
    cdf = np.cumsum(weights, 1)
    u = uhash(ids, k, vc.seed) * cdf[:, -1]
    return np.minimum((u[:, None] > cdf).sum(1), weights.shape[1] - 1)


def _variant_weights(table: list[dict], N: int, rule) -> np.ndarray:
    W = np.zeros((N, len(table)))
    for v, var in enumerate(table):
        W[:, v] = rule(var)
    return W


def gen_litter(vc: VegContext):
    lc = vc.vc["litter"]
    ids, P = _grid_candidates(vc, "L1_litter", lc["cell_m"])
    sb, sbe, ss = (vc.sample(f"share_{s}", P) for s in ("birch", "beech", "spruce"))
    cover = vc.sample("cover", P)
    d = lc["density_per_m2"]
    dens = cover * (d["birch"] * sb + d["beech"] * sbe + d["spruce"] * ss) + d["open"] * (1 - cover)
    dens = dens * _clump(vc, P, lc["clump_wavelength_m"], lc["clump_contrast"], 1)
    k = _keep(vc, ids, dens, lc["cell_m"])
    ids, P, sb, sbe, ss, cover = ids[k], P[k], sb[k], sbe[k], ss[k], cover[k]
    tab = vc.table["L1_litter"]
    W = _variant_weights(tab, len(P), lambda v: {"birch": sb, "beech": sbe, "needle": ss}[v["kind"]] ** 2 + 0.01)
    return ids, P, _pick(vc, ids, W)


def gen_debris(vc: VegContext):
    dc = vc.vc["debris"]
    tab = vc.table["L2_debris"]
    br = [k for k, v in enumerate(tab) if v["kind"] == "dry_branches_medium_01"]
    roots = [k for k, v in enumerate(tab) if v["kind"] == "root"]
    ids, P = _grid_candidates(vc, "L2_debris", dc["branch_cell_m"])
    dead = vc.sample("deadwood_dist", P)
    dens = dc["branch_density_per_m2"] * vc.sample("cover", P) * (1 + (dc["branch_near_deadwood_boost"] - 1) * (dead < 2.0))
    k = _keep(vc, ids, dens, dc["branch_cell_m"])
    ids, P = ids[k], P[k]
    var = np.array(br)[np.minimum((uhash(ids, 4, vc.seed) * len(br)).astype(int), len(br) - 1)]
    # surface roots at the bases of mature trees, pointing outward
    rid, rP, rv, ryaw = [], [], [], []
    for t_i, t in enumerate(vc.trees):
        if t["layer"] != "canopy":
            continue
        tid = np.array([t_i], dtype=np.uint64)
        n = int(uhash(make_ids("L2_debris", 1, tid, np.array([0])), 5, vc.seed)[0] * (dc["roots_per_mature_tree"][1] + 1))
        for kk in range(n):
            pid = make_ids("L2_debris", 1, tid, np.array([kk + 1]))
            a = uhash(pid, 6, vc.seed)[0] * 2 * math.pi
            gap = dc["root_gap_m"][0] + uhash(pid, 7, vc.seed)[0] * (dc["root_gap_m"][1] - dc["root_gap_m"][0])
            vi = roots[int(uhash(pid, 8, vc.seed)[0] * len(roots)) % len(roots)]
            dist = t["footprint_r_m"] + gap + tab[vi]["radius"] * 0.6
            rid.append(pid[0])
            rP.append([t["location"][0] + dist * math.cos(a), t["location"][1] + dist * math.sin(a)])
            rv.append(vi)
            ryaw.append(math.degrees(a))
    ids = np.concatenate([ids, np.array(rid, dtype=np.uint64)])
    P = np.concatenate([P, np.array(rP).reshape(-1, 2)])
    var = np.concatenate([var, np.array(rv, dtype=int)])
    yaw = np.concatenate([np.full(len(var) - len(ryaw), np.nan), np.array(ryaw)])
    return ids, P, var, yaw


def gen_moss(vc: VegContext):
    mc = vc.vc["moss"]
    tab = vc.table["L3_moss"]
    ids, P = _grid_candidates(vc, "L3_moss", mc["cell_m"])
    ss, moist, light = vc.sample("share_spruce", P), vc.sample("moisture", P), vc.sample("light", P)
    dead = vc.sample("deadwood_dist", P)
    dens = mc["density_per_m2"] * (0.15 + mc["spruce_weight"] * ss * (1 - light) + mc["moisture_weight"] * moist)
    dens = dens * (1 + (mc["deadwood_boost"] - 1) * (dead < mc["deadwood_band_m"]))
    k = _keep(vc, ids, dens, mc["cell_m"])
    ids, P = ids[k], P[k]
    var = np.minimum((uhash(ids, 4, vc.seed) * len(tab)).astype(int), len(tab) - 1)
    # skirts along the obstacle contact lines (deadwood integration)
    sid, sP = [], []
    for oi, o in enumerate(vc.obstacles):
        F = np.asarray(o["footprint_xy"])
        perim = resample_polyline(np.vstack([F, F[:1]]), mc["skirt_spacing_m"])[:-1]
        c = F.mean(0)
        for kk, q in enumerate(perim):
            pid = make_ids("L3_moss", 2, np.array([oi]), np.array([kk]))[0]
            out = (q - c) / max(np.linalg.norm(q - c), 1e-6)
            sid.append(pid)
            sP.append(q + out * (0.08 + 0.2 * uhash(np.array([pid], dtype=np.uint64), 5, vc.seed)[0]))
    ids = np.concatenate([ids, np.array(sid, dtype=np.uint64)])
    P = np.concatenate([P, np.array(sP).reshape(-1, 2)])
    var = np.concatenate([var, np.minimum((uhash(np.array(sid, dtype=np.uint64), 4, vc.seed) * len(tab)).astype(int), len(tab) - 1)])
    return ids, P, var


def gen_grass(vc: VegContext):
    gc = vc.vc["grass"]
    tab = vc.table["L4_grass"]
    ids, P = _grid_candidates(vc, "L4_grass", gc["cell_m"])
    light, sbe = vc.sample("light", P), vc.sample("share_beech", P)
    te, _ = vc.trail_edge(P)
    z = vc.zone_info(P)
    e0, e1 = gc["edge_band_m"]
    edge = (te >= e0) & (te <= e1)
    dens = gc["density_per_m2"] * light ** gc["light_exponent"] * (1 - gc["beech_suppression"] * sbe * (1 - light))
    dens = dens * np.where(edge, gc["edge_boost"], 1.0)
    lawn = z["clearing_norm"] <= 1.0
    dens = np.where(lawn, gc["lawn_density_per_m2"], dens) * _clump(vc, P, gc["clump_wavelength_m"], gc["clump_contrast"], 4)
    k = _keep(vc, ids, dens, gc["cell_m"])
    ids, P, lawn, light, te = ids[k], P[k], lawn[k], light[k], te[k]
    W = _variant_weights(tab, len(P), lambda v: {"lawn": np.where(lawn | (te < 1.2), 1.0, 0.35),
                                                 "woodland": np.where(lawn, 0.0, 0.15 + 0.45 * (1 - light)) * (te >= 0.6),
                                                 "tussock": np.where(lawn, 0.0, light) * (te >= 0.6)}[v["kind"]])
    return ids, P, _pick(vc, ids, W)


def gen_forb(vc: VegContext):
    fc = vc.vc["forb"]
    tab = vc.table["L4_forb"]
    ids, P = _grid_candidates(vc, "L4_forb", fc["cell_m"])
    light, moist, sbe = vc.sample("light", P), vc.sample("moisture", P), vc.sample("share_beech", P)
    z = vc.zone_info(P)
    te, _ = vc.trail_edge(P)
    edge = np.clip(1 - te / 6.0, 0, 1)
    dens = fc["density_per_m2"] * (0.15 + light) * (1 - 0.7 * sbe * (1 - light)) * _clump(vc, P, 5.0, 1.0, 5)
    k = _keep(vc, ids, dens, fc["cell_m"])
    ids, P, light, moist, edge, cl = ids[k], P[k], light[k], moist[k], edge[k], z["clearing_norm"][k] <= 1.0
    W = _variant_weights(tab, len(P), lambda v: {
        "nettle_plant": moist * (1 - np.abs(light - 0.5)) * 2.0 * ~cl,
        "dandelion_01": light * (edge + 2.0 * cl),
        "weed_plant_02": 0.3 + edge,
        "shrub_03": light * 0.8 * ~cl,
        "shrub_04": (1 - light) * 0.7 * ~cl}[v["kind"]] + 1e-6)
    return ids, P, _pick(vc, ids, W)


def gen_fern(vc: VegContext):
    fc = vc.vc["fern"]
    tab = vc.table["L5_fern"]
    ids, P = _grid_candidates(vc, "L5_fern", fc["cell_m"])
    light, moist, sbe = vc.sample("light", P), vc.sample("moisture", P), vc.sample("share_beech", P)
    dead = vc.sample("deadwood_dist", P)
    dens = fc["density_per_m2"] * (1 - light) * (0.45 + moist) * (1 - fc["beech_suppression"] * sbe)
    dens = dens * (1 + (fc["deadwood_boost"] - 1) * (dead < 1.5)) * _clump(vc, P, fc["clump_wavelength_m"], fc["clump_contrast"], 6)
    k = _keep(vc, ids, dens, fc["cell_m"])
    ids, P = ids[k], P[k]
    return ids, P, np.minimum((uhash(ids, 4, vc.seed) * len(tab)).astype(int), len(tab) - 1)


def gen_shrub(vc: VegContext):
    sc = vc.vc["shrub"]
    tab = vc.table["L6_shrub"]
    ids, P = _grid_candidates(vc, "L6_shrub", sc["cell_m"])
    light, moist = vc.sample("light", P), vc.sample("moisture", P)
    sb, sbe, ss = (vc.sample(f"share_{s}", P) for s in ("birch", "beech", "spruce"))
    te, _ = vc.trail_edge(P)
    z = vc.zone_info(P)
    e0, e1 = sc["edge_band_m"]
    edge = ((te >= e0) & (te <= e1)) | ((z["clearing_norm"] > 1.0) & (z["clearing_norm"] < 1.6)) | ((z["glade_norm"] > 1.0) & (z["glade_norm"] < 1.8))
    hz = sc["hazel_density_per_m2"] * (sb + 0.6 * sbe) * (0.3 + light) * np.where(edge, 2.2, 0.6)
    bb = sc["bramble_density_per_m2"] * light * (0.5 + moist) * (1 - ss) * np.where(edge, 2.0, 0.5)
    s2 = sc["shrub02_density_per_m2"] * np.where(edge, 1.0, 0.2) * (1 - ss)
    dens = hz + bb + s2
    k = _keep(vc, ids, dens, sc["cell_m"])
    ids, P, hz, bb, s2 = ids[k], P[k], hz[k], bb[k], s2[k]
    W = _variant_weights(tab, len(P), lambda v: {"hazel": hz, "bramble": bb, "shrub_02": s2}[v["kind"]] + 1e-9)
    return ids, P, _pick(vc, ids, W)


def gen_sapling(vc: VegContext):
    sc = vc.vc["sapling"]
    tab = vc.table["L7_sapling"]
    ids, P = _grid_candidates(vc, "L7_sapling", sc["cell_m"])
    light, ss = vc.sample("light", P), vc.sample("share_spruce", P)
    l0, l1 = sc["light_band"]
    dens = sc["density_per_m2"] * (0.2 + ss) * ((light >= l0) & (light <= l1))
    k = _keep(vc, ids, dens, sc["cell_m"])
    ids, P, ss = ids[k], P[k], ss[k]
    W = _variant_weights(tab, len(P), lambda v: (0.3 + ss) if v["kind"] == "fir_sapling" else (1.0 - 0.6 * ss))
    return ids, P, _pick(vc, ids, W)


GENERATORS = {"L1_litter": gen_litter, "L2_debris": gen_debris, "L3_moss": gen_moss, "L4_grass": gen_grass,
              "L4_forb": gen_forb, "L5_fern": gen_fern, "L6_shrub": gen_shrub, "L7_sapling": gen_sapling}


# --------------------------------------------------------------------------- exclusions + pose


def exclusions(vc: VegContext, layer: str, ids: np.ndarray, P: np.ndarray, h: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, dict]:
    """Keep mask (and per-rule rejection counts) for points of one layer with heights h and footprint radii r."""
    zc = vc.vc["zones"]
    te, yard = vc.trail_edge(P)
    z = vc.zone_info(P)
    ids_keep = np.ones(len(P), dtype=bool)
    why = {}

    def rule(name, bad):
        nonlocal ids_keep
        why[name] = int((bad & ids_keep).sum())
        ids_keep &= ~bad

    flat = layer == "L1_litter"
    tall = layer in TALL
    shrubby = layer in ("L6_shrub", "L7_sapling")
    short_grass = (layer == "L4_grass") & (h <= 0.15)
    rule("yard_tread", yard & (te < 0.0))
    rule("tread_non_litter", (te < 0.0) & (not flat) & ~(short_grass & (te >= -zc["tread_core_margin_m"])))
    rule("shoulder_height", (te >= 0.0) & (te < zc["shoulder_m"]) & (h > zc["shoulder_max_h_m"]))
    rule("shoulder_tall_layer", (te < zc["shoulder_m"]) & tall)
    rule("no_shrub_band", (te < zc["no_shrub_m"]) & shrubby)
    rule("shoulder_branch", (te < zc["shoulder_m"] + 0.3) & (layer == "L2_debris") & (h > 0.15))
    rule("pad", z["pad"] < zc["pad_margin_m"])
    rule("dock", z["dock"] < zc["dock_clear_m"])
    allowed_in_lz = flat or layer == "L3_moss"
    rule("litter_zone", (z["litter"] < zc["litter_zone_margin_m"]) & ~(allowed_in_lz | ((layer == "L4_grass") & (h <= zc["litter_zone_max_h_m"]))))
    rule("clearing", (z["clearing_norm"] <= 1.0) & ((h > zc["clearing_max_h_m"]) | (layer in ("L2_debris", "L5_fern", "L6_shrub", "L7_sapling"))))
    rule("glade_core", (z["glade_norm"] < zc["glade_core_frac"]) & shrubby)
    gap = zc["tall_tree_gap_m"] if layer in ("L6_shrub", "L7_sapling") else zc["tree_gap_m"]
    rule("tree", vc.tree_gap(P) < gap + (r if tall else 0.0))
    rule("obstacle", vc.obstacle_gap(P) < zc["obstacle_gap_m"] + (r if tall else 0.0))
    if layer in ("L6_shrub", "L7_sapling"):
        rule("slope", vc.sample("slope_deg", P) > zc["max_slope_tall_deg"])
    # thinning (not hard exclusions): litter on treads and in litter zones
    keep_u = uhash(ids, 9, vc.seed)  # stable per point id
    if flat:
        core = te < -zc["tread_core_margin_m"]
        band = (te < 0) & ~core
        thin = (core & (keep_u >= zc["tread_litter_keep"][0])) | (band & (keep_u >= zc["tread_litter_keep"][1]))
        thin |= (z["litter"] < zc["litter_zone_margin_m"]) & (keep_u >= zc["litter_zone_litter_keep"])
        rule("litter_thinning", thin)
    return ids_keep, why


def quat_align_yaw(normal: np.ndarray, align: float, yaw: np.ndarray) -> np.ndarray:
    u = (1 - align) * np.array([0, 0, 1.0]) + align * normal
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    axis = np.stack([-u[:, 1], u[:, 0], np.zeros(len(u))], 1)  # z x u
    s = np.linalg.norm(axis, axis=1)
    ang = np.arctan2(s, u[:, 2])
    axis = np.where(s[:, None] > 1e-12, axis / np.maximum(s, 1e-12)[:, None], np.array([1.0, 0, 0]))
    qa = np.concatenate([np.cos(ang / 2)[:, None], axis * np.sin(ang / 2)[:, None]], 1)
    qy = np.stack([np.cos(yaw / 2), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2)], 1)
    w1, x1, y1, z1 = qa.T
    w2, x2, y2, z2 = qy.T
    q = np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                  w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def terrain_normal(vc: VegContext, P: np.ndarray) -> np.ndarray:
    e = 0.3
    gx = (sample_surface(vc.H, vc.grid, P[:, 0] + e, P[:, 1]) - sample_surface(vc.H, vc.grid, P[:, 0] - e, P[:, 1])) / (2 * e)
    gy = (sample_surface(vc.H, vc.grid, P[:, 0], P[:, 1] + e) - sample_surface(vc.H, vc.grid, P[:, 0], P[:, 1] - e)) / (2 * e)
    n = np.stack([-gx, -gy, np.ones(len(P))], 1)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


LAYER_SCALE_KEY = {"L1_litter": "litter", "L2_debris": "debris", "L3_moss": "moss", "L4_grass": "grass", "L4_forb": "forb",
                   "L5_fern": "fern", "L6_shrub": "shrub", "L7_sapling": "sapling"}


def build_layer(vc: VegContext, layer: str) -> dict:
    res = GENERATORS[layer](vc)
    ids, P, var = res[0], res[1], res[2].astype(int)
    yaw_fixed = res[3] if len(res) > 3 else np.full(len(ids), np.nan)
    tab = vc.table[layer]
    s0, s1 = vc.vc[LAYER_SCALE_KEY[layer]]["scale"]
    scale = s0 + (s1 - s0) * uhash(ids, 10, vc.seed)
    h = np.array([tab[v]["height"] for v in var]) * scale
    r = np.array([tab[v]["radius"] for v in var]) * scale
    keep, why = exclusions(vc, layer, ids, P, h, r)
    ids, P, var, scale, h, r, yaw_fixed = ids[keep], P[keep], var[keep], scale[keep], h[keep], r[keep], yaw_fixed[keep]
    order = np.argsort(ids, kind="stable")  # canonical order = stable id order
    ids, P, var, scale, h, r, yaw_fixed = ids[order], P[order], var[order], scale[order], h[order], r[order], yaw_fixed[order]
    z = sample_surface(vc.H, vc.grid, P[:, 0], P[:, 1])
    yaw = np.where(np.isnan(yaw_fixed), uhash(ids, 11, vc.seed) * 2 * math.pi, np.radians(np.nan_to_num(yaw_fixed)))
    quat = quat_align_yaw(terrain_normal(vc, P), ALIGN[layer], yaw)
    tier = uhash(ids, 12, vc.seed)
    tint = uhash(ids, 13, vc.seed)
    pos = np.c_[P, z]
    return {"ids": ids.astype(np.uint64), "pos": pos.astype(np.float32), "quat": quat.astype(np.float32), "scale": scale.astype(np.float32),
            "variant": var.astype(np.uint16), "tier": tier.astype(np.float32), "tint": tint.astype(np.float32),
            "_height": h, "_radius": r, "_rejected": why}


# --------------------------------------------------------------------------- soft obstacles + routes


def soft_threshold(vc: VegContext, layer: str) -> float:
    """Height above which a plant of this layer is a soft obstacle (herbaceous layers use 0.45 m)."""
    if layer in vc.vc.get("herbaceous_layers", []):
        return float(vc.vc["herbaceous_soft_height_m"])
    return float(vc.vc["soft_height_m"])


def soft_obstacles(vc: VegContext, layers: dict) -> dict:
    lim = float(vc.vc["soft_height_m"])
    soft_layers = set(vc.vc["soft_layers"])
    out = {"height_threshold_m": lim, "herbaceous_threshold_m": soft_threshold(vc, "L4_grass"), "layers": sorted(soft_layers),
           "by_layer": {}, "discs": []}
    for layer, L in layers.items():
        m = (L["_height"] > soft_threshold(vc, layer)) & (layer in soft_layers)
        out["by_layer"][layer] = int(m.sum())
        for p, rr, hh, i in zip(L["pos"][m], L["_radius"][m], L["_height"][m], L["ids"][m]):
            out["discs"].append([round(float(p[0]), 4), round(float(p[1]), 4), round(float(rr), 4), round(float(hh), 4), layer, int(i)])
    return out


def soft_raster(vc: VegContext, discs: list) -> np.ndarray:
    g = vc.grid
    B = np.zeros(vc.H.shape, dtype=bool)
    for x, y, r, _, _, _ in discs:
        j0, j1 = max(int((x - r + g.half) / g.spacing), 0), min(int((x + r + g.half) / g.spacing) + 1, g.n - 1)
        i0, i1 = max(int((y - r + g.half) / g.spacing), 0), min(int((y + r + g.half) / g.spacing) + 1, g.n - 1)
        X, Y = np.meshgrid(g.x[j0 : j1 + 1], g.y[i0 : i1 + 1])
        B[i0 : i1 + 1, j0 : j1 + 1] |= (X - x) ** 2 + (Y - y) ** 2 <= r * r
    return B


def _base_soft_extra(vc: VegContext) -> np.ndarray:
    from .obstacles import obstacle_raster
    from .placement import collider_obstacle_raster

    band = tuple(vc.cfg["placement"]["routes"]["obstacle_band_m"])
    step = float(vc.cfg["robot_envelope"]["step_height_m"])
    return collider_obstacle_raster(vc.ctx, vc.trees, band, soft=True) | obstacle_raster(vc.ctx, vc.obstacles, band, step, soft=True)


def repair_pockets(vc: VegContext, layers: dict, max_rounds: int = 6, limit_m2: float = 1.0) -> dict:
    """Conservative-navigation repair inside the vegetation layer only: soft plants whose robot-inflated discs border an enclosed,
    unreachable pocket are made non-obstructing (ferns shrunk below the soft height; woody plants removed)."""
    from .geometry import dilate
    from .routes import route_check

    ctx = vc.ctx
    network = json.loads((vc.layout_dir / "trails.json").read_text())["network"]
    H = ctx.H.astype(np.float64)
    base = _base_soft_extra(vc)
    env = vc.cfg["robot_envelope"]
    inflate = env["width_m"] / 2 + env["clearance_margin_m"]
    lim = float(vc.vc["soft_height_m"])
    log = {"rounds": [], "shrunk": {}, "removed": {}}
    for rnd in range(max_rounds):
        soft = soft_obstacles(vc, layers)
        rc = route_check(H, ctx.grid, ctx.cabin, ctx.zones, network, vc.cfg, extra_blocked=base | soft_raster(vc, soft["discs"]))
        pockets = rc["_free"] & (rc["_steps"] < 0)
        area = float(pockets.sum() * ctx.grid.spacing**2)
        log["rounds"].append({"round": rnd, "isolated_m2": round(area, 3), "soft": len(soft["discs"])})
        if area <= limit_m2:
            break
        near = dilate(pockets, (inflate + 0.3) / ctx.grid.spacing)
        g = ctx.grid
        for layer in vc.vc["soft_layers"]:
            L = layers[layer]
            if not len(L["ids"]):
                continue
            fi, fj = g.to_index(L["pos"][:, 0], L["pos"][:, 1])
            i = np.clip(np.round(fi).astype(int), 0, g.n - 1)
            j = np.clip(np.round(fj).astype(int), 0, g.n - 1)
            lim = soft_threshold(vc, layer)
            hit = (L["_height"] > lim) & near[i, j]
            # discs larger than the node spacing: also test the disc rim toward the pocket
            for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                xi, xj = g.to_index(L["pos"][:, 0] + L["_radius"] * np.cos(ang), L["pos"][:, 1] + L["_radius"] * np.sin(ang))
                hit |= (L["_height"] > lim) & near[np.clip(np.round(xi).astype(int), 0, g.n - 1), np.clip(np.round(xj).astype(int), 0, g.n - 1)]
            if not hit.any():
                continue
            if layer in ("L5_fern", "L4_grass", "L4_forb"):  # shrink below the layer's soft height (stays visible)
                f = (lim * 0.98) / L["_height"][hit]
                new_scale = L["scale"][hit] * f
                ok = new_scale >= 0.5
                idx = np.flatnonzero(hit)
                L["scale"][idx[ok]] = new_scale[ok].astype(np.float32)
                L["_height"][idx[ok]] *= f[ok]
                L["_radius"][idx[ok]] *= f[ok]
                log["shrunk"][layer] = log["shrunk"].get(layer, 0) + int(ok.sum())
                drop = np.zeros(len(L["ids"]), dtype=bool)
                drop[idx[~ok]] = True
            else:
                drop = hit
            if drop.any():
                for key in ("ids", "pos", "quat", "scale", "variant", "tier", "tint", "_height", "_radius"):
                    L[key] = L[key][~drop]
                log["removed"][layer] = log["removed"].get(layer, 0) + int(drop.sum())
    log["final_isolated_m2"] = log["rounds"][-1]["isolated_m2"]
    return log


def routes_with_vegetation(vc: VegContext, discs: list) -> dict:
    from .obstacles import obstacle_raster
    from .placement import collider_obstacle_raster, route_recheck
    from .routes import route_check

    ctx = vc.ctx
    base = route_recheck(ctx, vc.trees, vc.layout_dir, vc.obstacles)  # the 4 placement modes (unchanged inputs)
    band = tuple(vc.cfg["placement"]["routes"]["obstacle_band_m"])
    step = float(vc.cfg["robot_envelope"]["step_height_m"])
    extra = collider_obstacle_raster(ctx, vc.trees, band, soft=True) | obstacle_raster(ctx, vc.obstacles, band, step, soft=True)
    veg = soft_raster(vc, discs)
    network = json.loads((vc.layout_dir / "trails.json").read_text())["network"]
    H = ctx.H.astype(np.float64)
    rc = route_check(H, ctx.grid, ctx.cabin, ctx.zones, network, vc.cfg, extra_blocked=extra | veg)
    free, steps = rc.pop("_free"), rc.pop("_steps")
    core_ref = base["trunks"]
    rc["vegetation_soft_nodes"] = int(veg.sum())
    rc["isolated_free_m2"] = round(float((free & (steps < 0)).sum() * ctx.grid.spacing**2), 3)
    from .geometry import polyline_field
    from .routes import occupancy

    tread = np.zeros(ctx.H.shape, dtype=bool)
    for t in ctx.trails:
        d, _ = polyline_field(t.pts, ctx.grid.x, ctx.grid.y, t.width / 2.0)
        tread |= np.isfinite(d) & (d <= max(t.width / 2.0 - 0.45, 0.2))
    free_base, _, _ = occupancy(H, ctx.grid, ctx.cabin, vc.cfg)
    core = tread & free_base
    rc["trail_core_free_fraction"] = float(free[core].mean())
    det = [b["approx_path_m"] / a["approx_path_m"] for a, b in zip(core_ref["sources"], rc["sources"]) if a["approx_path_m"] and b["approx_path_m"]]
    rc["max_path_ratio_vs_trees_only"] = float(max(det)) if det else None
    base["trees_obstacles_soft_and_vegetation"] = rc
    base["all_pass"] = base["all_pass"] and rc["all_pass"] and rc["trail_core_free_fraction"] >= 1.0 and rc["isolated_free_m2"] <= 1.0
    return base


# --------------------------------------------------------------------------- main entry + output


def vegetation_config_hash(cfg: dict) -> str:
    blob = json.dumps({k: cfg[k] for k in ("world", "placement", "obstacles", "vegetation")}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_vegetation(cfg: dict, layout_dir: Path, out_dir: Path = VEG_DIR, routes: bool = True) -> dict:
    vc = VegContext(cfg, layout_dir)
    out_dir = Path(out_dir)
    (out_dir / "fields").mkdir(parents=True, exist_ok=True)
    layers = {layer: build_layer(vc, layer) for layer in LAYER_CODES}
    repair = repair_pockets(vc, layers) if routes else None
    files = {}
    for name, F in sorted(vc.fields.items()):
        p = out_dir / "fields" / f"{name}.npy"
        np.save(p, F.astype(np.float32), allow_pickle=False)
        files[f"fields/{name}.npy"] = _sha(p)
    tiers = vc.vc["tiers"]
    summary = {}
    for layer, L in layers.items():
        for key in ("ids", "pos", "quat", "scale", "variant", "tier", "tint"):
            p = out_dir / f"{layer}_{key}.npy"
            np.save(p, L[key], allow_pickle=False)
            files[p.name] = _sha(p)
        tab = vc.table[layer]
        summary[layer] = {
            "count": int(len(L["ids"])),
            "tiers": {"cinematic": int(len(L["ids"])), **{t: int((L["tier"] < th[layer]).sum()) for t, th in tiers.items()}},
            "by_variant": {tab[v]["name"]: int((L["variant"] == v).sum()) for v in range(len(tab))},
            "height_m": [round(float(L["_height"].min()), 3), round(float(L["_height"].max()), 3)] if len(L["ids"]) else None,
            "rejected": L["_rejected"],
        }
    soft = soft_obstacles(vc, layers)
    manifest = {
        "schema": "saving_forest.vegetation/1",
        "version": vc.vc["version"],
        "seed": int(cfg["world"]["seed"]),
        "vegetation_config_hash": vegetation_config_hash(cfg),
        "inputs": {"heightfield_sha16": vc.ctx.meta["heightfield_sha16"], "placements_sha256": _sha(layout_dir / "placements.json"),
                   "vegetation_catalog_sha256": _sha(VEG_CATALOG)},
        "physics": "none: visual-only vegetation (no MuJoCo geoms); tall plants recorded as soft obstacles",
        "fields_note": "light/cover/share_*: estimated vertical crown projection with species opacity; moisture: procedural "
                       "proxy (swale + topographic lows); slope and deadwood_dist: measured from the frozen layout/placements",
        "variants": {layer: tab for layer, tab in vc.table.items()},
        "layers": summary,
        "totals": {"cinematic": sum(s["count"] for s in summary.values()),
                   **{t: sum(s["tiers"][t] for s in summary.values()) for t in tiers}},
        "soft_obstacles": {"height_threshold_m": soft["height_threshold_m"], "by_layer": soft["by_layer"], "count": len(soft["discs"])},
        "files": files,
    }
    (out_dir / "soft_obstacles.json").write_text(json.dumps(soft, separators=(",", ":"), sort_keys=True) + "\n")
    manifest["files"]["soft_obstacles.json"] = _sha(out_dir / "soft_obstacles.json")
    if routes:
        manifest["pocket_repair"] = repair
        manifest["routes"] = _clean_routes(routes_with_vegetation(vc, soft["discs"]))
    (out_dir / "vegetation_manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return {"manifest": manifest, "layers": layers, "vc": vc, "soft": soft}


def _clean_routes(r: dict) -> dict:
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if not str(k).startswith("_")}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating,)):
            return round(float(o), 6)
        if isinstance(o, float):
            return round(o, 6)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o

    return clean(r)
