"""Visual-only forest edge and distant background beyond the 100 m world square (pure numpy).

Three products, all outside the world square, all `sf_physics = "none"`, none in placements.json:

L8  backdrop trees      real instances of the 13 existing tree variants on the base scene Backdrop_Ring surface, from
                        0.8 m to 38 m beyond the edge. Species zoning continues the world ecology (placement.
                        ecology_fields) plus outer spruce stands; stand density varies (no uniform wall); trunks keep
                        clear of the exiting trail continuations (the base scene formula); world trees near the edge join the
                        spacing test so the band continues the forest instead of doubling it.
L8u edge understory     grass / forbs / ferns / shrubs / saplings continue the density and variant mix of the 6 m world
                        strip next to them and fade out by 14 m beyond the edge (no visible seam at the edge).
L9  treeline shell      one opaque, low-poly canopy surface from 33 m to 220 m beyond the edge (crown field: spruce
                        cones and broadleaf domes on a jittered grid, the same species zoning). No alpha -> it costs
                        no transparent bounces and closes every remaining sightline to the bare backdrop.

Heights come from the exported Backdrop_Ring mesh (exact barycentric interpolation of its triangles = a ray cast).
Every output is deterministic (SeedSequence([world.seed, backdrop.seed_stream, k])) and hashed in a manifest.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .config import REPO_ROOT
from .geometry import smoothstep
from .noise import fbm
from .placement import SPECIES, Context, _greedy_spacing, choose_variants, ecology_fields, opening_fields, poisson_disk, pose_quaternion

BACKDROP_DIR = REPO_ROOT / "forest" / "exports" / "backdrop"
SCHEMA = "saving_forest.backdrop/1"
UNDERSTORY_CODE = {"L4_grass": 1, "L4_forb": 2, "L5_fern": 3, "L6_shrub": 4, "L7_sapling": 5}


def backdrop_config_hash(cfg: dict) -> str:
    blob = json.dumps({k: cfg[k] for k in ("world", "placement", "backdrop")}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _rng(cfg: dict, k: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(cfg["world"]["seed"]), int(cfg["backdrop"]["seed_stream"]), k]))


def _nseed(cfg: dict, k: int) -> int:
    return int(cfg["world"]["seed"]) + int(cfg["backdrop"]["seed_stream"]) + k


# --------------------------------------------------------------------------- surface


class Surface:
    """Exact height of the Backdrop_Ring triangles at (x, y) (NaN where the ring does not cover the point)."""

    def __init__(self, V: np.ndarray, T: np.ndarray, cell: float = 4.0):
        self.V = np.asarray(V, dtype=np.float64)
        self.T = np.asarray(T, dtype=np.int64)
        self.cell = cell
        self.lo = float(self.V[:, :2].min()) - 1.0
        n = int(math.ceil((float(self.V[:, :2].max()) + 1.0 - self.lo) / cell)) + 1
        self.n = n
        tri = self.V[self.T][:, :, :2]
        a = np.floor((tri.min(1) - self.lo) / cell).astype(int)
        b = np.floor((tri.max(1) - self.lo) / cell).astype(int)
        bins: dict[int, list[int]] = {}
        for t in range(len(self.T)):
            for i in range(a[t, 1], b[t, 1] + 1):
                for j in range(a[t, 0], b[t, 0] + 1):
                    bins.setdefault(i * n + j, []).append(t)
        self.bins = {k: np.asarray(v, dtype=np.int64) for k, v in bins.items()}

    @classmethod
    def load(cls, path: Path) -> "Surface":
        d = np.load(path)
        return cls(d["vertices"], d["triangles"])

    def z(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 2)
        out = np.full(len(P), np.nan)
        key = np.floor((P[:, 1] - self.lo) / self.cell).astype(int) * self.n + np.floor((P[:, 0] - self.lo) / self.cell).astype(int)
        order = np.argsort(key, kind="stable")
        ks, starts = np.unique(key[order], return_index=True)
        for k, s, e in zip(ks, starts, list(starts[1:]) + [len(order)]):
            tris = self.bins.get(int(k))
            if tris is None:
                continue
            idx = order[s:e]
            A, B, C = (self.V[self.T[tris, c]] for c in range(3))
            q = P[idx][:, None, :]
            v0, v1, v2 = (B - A)[None, :, :2], (C - A)[None, :, :2], q - A[None, :, :2]
            den = v0[..., 0] * v1[..., 1] - v1[..., 0] * v0[..., 1]
            den = np.where(np.abs(den) < 1e-12, 1e-12, den)
            u = (v2[..., 0] * v1[..., 1] - v1[..., 0] * v2[..., 1]) / den
            v = (v0[..., 0] * v2[..., 1] - v2[..., 0] * v0[..., 1]) / den
            inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
            hit = inside.any(1)
            first = np.argmax(inside, axis=1)
            zz = A[first, 2] + u[np.arange(len(idx)), first] * (B[first, 2] - A[first, 2]) + v[np.arange(len(idx)), first] * (C[first, 2] - A[first, 2])
            out[idx[hit]] = zz[hit]
        return out


# --------------------------------------------------------------------------- shared fields


def edge_distance(P: np.ndarray, half: float) -> np.ndarray:
    """Chebyshev distance beyond the world square (negative inside)."""
    return np.max(np.abs(P), axis=1) - half


def trail_continuation(P: np.ndarray, layout_dir: Path, half: float) -> np.ndarray:
    """Distance to the edge of the visual trail continuations outside the world (formula of forest/blender/common/backdrop.py;
    negative = on the continued tread). The continuation narrows by 0.12 m per m after 12 m and fades out."""
    tj = json.loads((Path(layout_dir) / "trails.json").read_text())
    width = {t["name"]: t["width_m"] for t in tj["trails"]}
    out = np.full(len(P), 99.0)
    for e in tj["network"]["exits"]:
        p = np.array(e["point"])
        o = np.sign(p) * (np.abs(p) >= half - 1e-6)
        o = o / max(np.linalg.norm(o), 1e-9)
        rel = P - p
        along = rel @ o
        lat = np.abs(rel @ np.array([-o[1], o[0]]))
        dtr = lat - width.get(e["trail"], 2.4) / 2 + np.clip(along - 12.0, 0, None) * 0.12
        out = np.where(along >= -0.5, np.minimum(out, dtr), out)
    return out


_STRIP_CACHE: dict = {}


def edge_conifer_share(ctx: Context, P: np.ndarray) -> np.ndarray:
    """Spruce share of the world trees in the outer strip next to each point (along-edge gaussian smoothing): the
    hill zoning ends at the world edge, the stands it produced do not."""
    tc = ctx.cfg["backdrop"]["trees"]
    half = ctx.grid.half
    key = (id(ctx), tc["edge_strip_m"], tc["edge_smooth_m"])
    if key not in _STRIP_CACHE:
        doc = json.loads((REPO_ROOT / "forest" / "exports" / "layout" / "placements.json").read_text())
        W = np.asarray([t["location"][:2] for t in doc["trees"]], dtype=np.float64)
        spruce = np.asarray([t["species"] == "spruce" for t in doc["trees"]], dtype=np.float64)
        m = -edge_distance(W, half) <= tc["edge_strip_m"]
        _STRIP_CACHE[key] = (_perimeter(W[m], half), spruce[m])
    s_w, sp_w = _STRIP_CACHE[key]
    s = _perimeter(P, half)
    L = 8 * half
    d = np.abs(s[:, None] - s_w[None, :])
    d = np.minimum(d, L - d)
    w = np.exp(-0.5 * (d / tc["edge_smooth_m"]) ** 2)
    return (w * sp_w[None, :]).sum(1) / np.maximum(w.sum(1), 1e-9)


def outer_ecology(ctx: Context, P: np.ndarray, op: dict, d_edge: np.ndarray) -> dict:
    """World ecology (hills, openings, swale, noise) extended outward + the edge stands continued + outer spruce
    stands beyond the edge."""
    tc = ctx.cfg["backdrop"]["trees"]
    eco = ecology_fields(ctx, P, op)
    cont = edge_conifer_share(ctx, P) * (1.0 - smoothstep(tc["edge_continuation_m"][0], tc["edge_continuation_m"][1], d_edge))
    lam = tc["conifer_patch_wavelength_m"]
    f = fbm(P[:, 0] / lam, P[:, 1] / lam, _nseed(ctx.cfg, 1), octaves=3, gain=0.5)
    f = f / max(float(np.std(f)), 1e-9) * 0.25 + 0.35  # stable spread independent of the noise amplitude
    patch = smoothstep(tc["conifer_patch"][0], tc["conifer_patch"][1], f) * tc["conifer_patch_max"]
    patch = patch * smoothstep(tc["conifer_patch_ramp_m"][0], tc["conifer_patch_ramp_m"][1], d_edge)
    conifer = np.maximum(np.maximum(eco["conifer"], patch), cont)
    birch = eco["birch_share"]
    probs = np.stack([(1 - conifer) * birch, (1 - conifer) * (1 - birch), conifer], axis=1)
    return {"conifer": conifer, "birch_share": birch, "probs": probs}


def stand_density(cfg: dict, P: np.ndarray) -> np.ndarray:
    tc = cfg["backdrop"]["trees"]
    lam = tc["stand_wavelength_m"]
    f = fbm(P[:, 0] / lam, P[:, 1] / lam, _nseed(cfg, 2), octaves=3, gain=0.5)
    w = np.exp(tc["stand_contrast"] * f / max(float(np.std(f)), 1e-9) * 0.5)
    w = w / w.mean()
    return tc["stand_floor"] + (1 - tc["stand_floor"]) * w


# --------------------------------------------------------------------------- L8 trees


def place_backdrop_trees(ctx: Context, surf: Surface, world_trees: list[dict], layout_dir: Path) -> dict:
    cfg = ctx.cfg
    tc = cfg["backdrop"]["trees"]
    pc = cfg["placement"]
    half = ctx.grid.half
    d0, d1 = tc["band_m"]
    R = half + d1
    r = float(pc["trunk_spacing_m"])

    def candidates(k):
        P = poisson_disk(_rng(cfg, k), -R, R, r)
        de = edge_distance(P, half)
        dtr = trail_continuation(P, layout_dir, half)
        ok = (de >= d0) & (de <= d1) & (dtr >= tc["trail_clearance_m"])
        return P[ok], de[ok], dtr[ok]

    band_area = (2 * R) ** 2 - (2 * (half + d0)) ** 2
    # world trees next to the edge take part in the spacing test (fixed) -> the band continues the stand
    wt = [t for t in world_trees if edge_distance(np.asarray([t["location"][:2]]), half)[0] >= -tc["world_tree_reach_m"]]
    fixed = np.asarray([t["location"][:2] for t in wt], dtype=np.float64).reshape(-1, 2)
    fixed_sp = np.asarray([pc["canopy"]["min_spacing_m"][t["species"]] if t["age_class"] == "mature" else r for t in wt])

    # canopy
    P, de, dtr = candidates(1)
    op = opening_fields(ctx, P)
    op["edge"] = np.minimum(op["edge"], np.maximum(dtr, 0.0))
    eco = outer_ecology(ctx, P, op, de)
    dens = stand_density(cfg, P)
    rng = _rng(cfg, 3)
    u_keep, u_sp, prio = rng.uniform(size=len(P)), rng.uniform(size=len(P)), rng.permutation(len(P))
    sp_idx = np.minimum((u_sp[:, None] > np.cumsum(eco["probs"], axis=1)).sum(1), 2)
    sp_space = np.array([pc["canopy"]["min_spacing_m"][SPECIES[k]] for k in sp_idx])
    target = tc["canopy_per_ha"] * band_area / 1e4
    scale, best, hist = target / max(dens.sum(), 1e-9), None, []
    for _ in range(int(pc["canopy"]["calibration_rounds"])):
        keep = u_keep < np.clip(scale * dens, 0, 1)
        k = _greedy_spacing(P, prio[keep[prio]], sp_space, fixed, fixed_sp)
        n = int(k.sum())
        hist.append({"scale": float(scale), "count": n})
        if best is None or abs(n - target) < abs(int(best.sum()) - target):
            best = k
        if n == 0:
            break
        scale *= target / n
    can = {"P": P[best], "de": de[best], "dtr": dtr[best], "species": sp_idx[best], "clump": dens[best]}

    # young (regeneration): mostly the nearest canopy species, favoured in sparse stands and along the continuations
    P, de, dtr = candidates(4)
    allc = np.concatenate([can["P"], fixed]) if len(fixed) else can["P"]
    dmin = np.min(np.hypot(P[:, None, 0] - allc[None, :, 0], P[:, None, 1] - allc[None, :, 1]), axis=1)
    ok = dmin >= r
    P, de, dtr = P[ok], de[ok], dtr[ok]
    op = opening_fields(ctx, P)
    op["edge"] = np.minimum(op["edge"], np.maximum(dtr, 0.0))
    eco = outer_ecology(ctx, P, op, de)
    D = np.hypot(P[:, None, 0] - can["P"][None, :, 0], P[:, None, 1] - can["P"][None, :, 1])
    near = np.argmin(D, axis=1)
    local = np.zeros_like(eco["probs"])
    local[np.arange(len(P)), can["species"][near]] = 1.0
    probs = 0.6 * local + 0.4 * eco["probs"]
    rng = _rng(cfg, 5)
    u_keep, u_sp = rng.uniform(size=len(P)), rng.uniform(size=len(P))
    y_sp = np.minimum((u_sp[:, None] > np.cumsum(probs, axis=1)).sum(1), 2)
    w = (1.6 - 0.6 * np.clip(stand_density(cfg, P), 0, 1.6) / 1.6) * np.where(dtr < 8.0, 1.6, 1.0)
    w = w / w.mean()
    target_y = tc["young_per_ha"] * band_area / 1e4
    keep = u_keep < np.clip(target_y / len(P) * w, 0, 1)
    yng = {"P": P[keep], "de": de[keep], "dtr": dtr[keep], "species": y_sp[keep]}

    # variants, poses (same rules as the world: scale / tilt jitter), heights from the backdrop surface
    rng = _rng(cfg, 6)
    var = pc["variation"]
    trees = []
    groups = []
    oc = np.lexsort((can["P"][:, 0], can["P"][:, 1]))
    oy = np.lexsort((yng["P"][:, 0], yng["P"][:, 1]))
    cv = choose_variants(ctx, can["P"][oc], can["species"][oc], can["clump"][oc], rng)
    yv = [pc["young"]["variants"][SPECIES[s]] for s in yng["species"][oy]]
    groups = [("canopy", can, oc, cv), ("young", yng, oy, yv)]
    idx = 0
    for layer, sel, order, variants in groups:
        Z = surf.z(sel["P"][order])
        for k, i in enumerate(order):
            vid = variants[k]
            rec = ctx.variants[vid]
            idx += 1
            x, y = (round(float(c), 4) for c in sel["P"][i])
            z = float(Z[k])
            if not np.isfinite(z):
                raise ValueError(f"backdrop tree at ({x}, {y}) is not on the backdrop surface")
            yaw = round(float(rng.uniform(0.0, 360.0)), 3)
            s = round(float(rng.uniform(*var["scale"])), 4)
            tilt = round(float(var["tilt_max_deg"] * math.sqrt(rng.uniform()) * 0.7), 4)
            az = round(float(rng.uniform(0.0, 360.0)), 3)
            q = tuple(round(c, 6) for c in pose_quaternion(yaw, tilt, az))
            sp = rec["species"]
            name = f"BACKDROP_TREE_{sp}_v{vid.split('_v')[1]}_{idx:04d}"
            trees.append({
                "name": name, "sf_id": name, "sf_instance_id": idx, "sf_class": "backdrop_tree", "sf_semantic_id": rec["semantic_id"],
                "species": sp, "variant": vid, "age_class": rec["age_class"], "layer": layer,
                "location": [x, y, round(z, 6)], "rotation_quat_wxyz": list(q), "scale": s, "yaw_deg": yaw, "tilt_deg": tilt,
                "tilt_azimuth_deg": az, "lod_collections": rec["lod_collections"], "height_m": round(rec["height_m"] * s, 3),
                "crown_radius_m": round(rec["crown_radius_m"] * s, 3),
                "edge_distance_m": round(float(sel["de"][i]), 3), "trail_continuation_m": round(float(sel["dtr"][i]), 3),
                "sf_physics": "none",
            })
    if len(trees) > tc["max_trees"]:
        raise ValueError(f"{len(trees)} backdrop trees > budget {tc['max_trees']}")
    stats = {"band_area_m2": round(band_area, 1), "canopy_target": round(target, 1), "canopy": int(len(can["P"])),
             "young_target": round(target_y, 1), "young": int(len(yng["P"])), "calibration": hist,
             "world_trees_fixed": int(len(fixed))}
    return {"trees": trees, "stats": stats}


# --------------------------------------------------------------------------- L8u edge understory


def _perimeter(P: np.ndarray, half: float) -> np.ndarray:
    """Perimeter coordinate (m, counter-clockwise from the SW corner) of the nearest point on the world boundary."""
    ax, ay = np.abs(P[:, 0]), np.abs(P[:, 1])
    side = np.where(ax >= ay, np.where(P[:, 0] > 0, 1, 3), np.where(P[:, 1] > 0, 2, 0))  # S, E, N, W (Chebyshev-nearest)
    q = np.clip(P, -half, half)
    x, y = q[:, 0], q[:, 1]
    L = 2 * half
    return np.select([side == 0, side == 1, side == 2], [x + half, L + y + half, 2 * L + half - x], 3 * L + half - y)


def place_edge_understory(ctx: Context, surf: Surface, trees: list[dict], veg_dir: Path, layout_dir: Path) -> dict:
    cfg = ctx.cfg
    uc = cfg["backdrop"]["understory"]
    half = ctx.grid.half
    f0, f1 = uc["fade_m"]
    perim = 8 * half
    bt = np.asarray([t["location"][:2] for t in trees]).reshape(-1, 2)
    bt_r = np.asarray([0.25 * t["scale"] for t in trees])
    man = json.loads((veg_dir / "vegetation_manifest.json").read_text())
    out, stats = {}, {}
    for li, layer in enumerate(uc["layers"]):
        A = {k: np.load(veg_dir / f"{layer}_{k}.npy") for k in ("pos", "quat", "scale", "variant", "tint")}
        e_in = -edge_distance(A["pos"][:, :2].astype(np.float64), half)
        strip = e_in <= uc["strip_m"]
        S = A["pos"][strip, :2].astype(np.float64)
        s_strip = _perimeter(S, half)
        # along-edge density of the strip (per m^2), wrapped gaussian smoothing on 1 m bins
        bins = int(perim)
        h = np.bincount(np.floor(s_strip).astype(int) % bins, minlength=bins).astype(np.float64) / uc["strip_m"]
        g = np.arange(-int(3 * uc["smooth_m"]), int(3 * uc["smooth_m"]) + 1)
        kern = np.exp(-0.5 * (g / uc["smooth_m"]) ** 2)
        kern /= kern.sum()
        rho = np.zeros(bins)
        for o, w in zip(g, kern):
            rho += w * np.roll(h, o)
        rmax = float(rho.max()) if len(rho) else 0.0
        if rmax <= 0:
            continue
        rng = _rng(cfg, 100 + li)
        Rr = half + f1
        n = int(rng.poisson(rmax * (2 * Rr) ** 2))  # uniform over the whole square; the world interior is dropped
        P = rng.uniform(-Rr, Rr, size=(n, 2))
        de = edge_distance(P, half)
        P, de = P[de > 0.05], de[de > 0.05]
        s = _perimeter(P, half)
        fade = 1.0 - smoothstep(f0, f1, de)
        u = rng.uniform(size=len(P))
        keep = u < rho[np.floor(s).astype(int) % bins] / rmax * fade
        P, de, s = P[keep], de[keep], s[keep]
        # variant / scale / tint / tilt from a random strip plant near the same edge position (species continuity)
        order = np.argsort(s_strip)
        ss = s_strip[order]
        pick_rng = _rng(cfg, 200 + li)
        j = np.searchsorted(ss, s) + pick_rng.integers(-3, 4, size=len(s))
        src = order[np.clip(j, 0, len(order) - 1)]
        idx_strip = np.flatnonzero(strip)[src]
        tab = man["variants"][layer]
        var = A["variant"][idx_strip].astype(np.int32)
        sc = A["scale"][idx_strip].astype(np.float32)
        h_m = np.asarray([tab[int(v)]["height"] for v in var]) * sc
        rad = np.asarray([tab[int(v)]["radius"] for v in var]) * sc
        dtr = trail_continuation(P, layout_dir, half)
        ok = dtr >= uc["trail_clear_m"][layer]
        if layer in ("L4_grass", "L4_forb"):
            ok |= (dtr >= 0.0) & (h_m <= 0.3)
        if len(bt):
            dt = np.min(np.hypot(P[:, None, 0] - bt[None, :, 0], P[:, None, 1] - bt[None, :, 1]) - bt_r[None, :], axis=1)
            ok &= dt >= uc["trunk_gap_m"] + 0.5 * rad
        Z = surf.z(P)
        ok &= np.isfinite(Z)
        P, Z, var, sc, idx_strip, de = P[ok], Z[ok], var[ok], sc[ok], idx_strip[ok], de[ok]
        yaw = pick_rng.uniform(0, 2 * np.pi, size=len(P))
        qz = np.stack([np.cos(yaw / 2), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2)], 1)
        qs = A["quat"][idx_strip].astype(np.float64)  # wxyz: yaw about world Z, then the source tilt
        w1, x1, y1, z1 = qz.T
        w2, x2, y2, z2 = qs.T
        quat = np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)
        o = np.lexsort((P[:, 0], P[:, 1]))
        k = np.arange(len(P), dtype=np.uint64)
        ids = (np.uint64(0xBD) << np.uint64(56)) | (np.uint64(UNDERSTORY_CODE[layer]) << np.uint64(48)) | k
        tier = _rng(cfg, 300 + li).uniform(size=len(P))
        out[layer] = {"ids": ids, "pos": np.column_stack([P, Z])[o].astype(np.float32), "quat": quat[o].astype(np.float32),
                      "scale": sc[o].astype(np.float32), "variant": var[o].astype(np.int32), "tier": tier.astype(np.float32),
                      "tint": A["tint"][idx_strip][o].astype(np.float32)}
        stats[layer] = {"points": int(len(P)), "strip_points": int(strip.sum()), "strip_density_max_per_m2": round(rmax, 4),
                        "max_edge_distance_m": round(float(de.max()), 3) if len(de) else 0.0}
    return {"layers": out, "stats": stats}


# --------------------------------------------------------------------------- L9 shell


def build_shell(ctx: Context, surf: Surface) -> dict:
    cfg = ctx.cfg
    sc = cfg["backdrop"]["shell"]
    half = ctx.grid.half
    N = int(sc["segments"])
    # ring distances: front edge (ground), front top, then growing radial steps to the outer edge.
    # finishing (front_recess_m > 0): the ground line of the front is recessed behind the canopy front, so the front is a sloping
    # canopy underside (faces down-inward: little direct sun, like a real stand interior) instead of a vertical sunlit
    # wall, and the L8 trunks between the canopy front and the recessed ground line stand in front of it. 0 = backdrop.
    recess = float(sc.get("front_recess_m", 0.0))
    d = [sc["inner_m"] + recess, sc["inner_m"] + sc["front_m"]]
    step = sc["near_step_m"]
    while d[-1] < sc["outer_m"]:
        d.append(min(d[-1] + step, sc["outer_m"]))
        step *= sc["growth"]
    d = np.asarray(d)
    frac = np.arange(N) / N
    pts, dist = [], []
    for dk in d:
        r = half + dk
        s = frac * 8 * r
        side = np.minimum((s // (2 * r)).astype(int), 3)
        t = s - side * 2 * r
        x = np.select([side == 0, side == 1, side == 2], [-r + t, r, r - t], -r)
        y = np.select([side == 0, side == 1, side == 2], [-r, -r + t, r], r - t)
        pts.append(np.stack([x, y], 1))
        dist.append(np.full(N, dk))
    P = np.concatenate(pts)
    dist = np.concatenate(dist)
    ground = surf.z(P)
    for k in range(1, 40):  # the ring's 125 / 250-vertex rings chamfer the corners: sample slightly inward there
        bad = ~np.isfinite(ground)
        if not bad.any():
            break
        ground[bad] = surf.z(P[bad] * (1 - 0.002 * k))
    if not np.all(np.isfinite(ground)):
        raise ValueError("treeline shell vertices outside the backdrop surface")

    # crown field: jittered grid, species from the extended zoning, per-species height / radius / profile
    c = sc["crown_cell_m"]
    Rmax = half + sc["outer_m"] + 2 * c
    nc = int(math.ceil(2 * Rmax / c))
    rng = _rng(cfg, 400)
    gi, gj = np.meshgrid(np.arange(nc), np.arange(nc), indexing="ij")
    C = np.stack([-Rmax + (gj.ravel() + rng.uniform(0.15, 0.85, nc * nc)) * c, -Rmax + (gi.ravel() + rng.uniform(0.15, 0.85, nc * nc)) * c], 1)
    de_c = edge_distance(C, half)
    op = opening_fields(ctx, C)
    eco = outer_ecology(ctx, C, op, de_c)
    pr = eco["probs"] * np.array([1.0, 1.0, sc["spruce_weight"]])[None, :]  # = the realised L8 / world species mix
    pr = pr / pr.sum(1, keepdims=True)
    u = rng.uniform(size=len(C))
    csp = np.minimum((u[:, None] > np.cumsum(pr, axis=1)).sum(1), 2)
    mature = {s: [v for v in ctx.variants.values() if v["species"] == s and v["age_class"] == "mature"] for s in SPECIES}
    Hs = np.array([np.mean([v["height_m"] for v in mature[s]]) for s in SPECIES])
    Rs = np.array([np.mean([v["crown_radius_m"] for v in mature[s]]) for s in SPECIES])
    Bs = np.array([np.mean([v["crown_base_m"] for v in mature[s]]) for s in SPECIES])
    lam = sc["height_wavelength_m"]
    stand_h = 1.0 + sc["height_variation"] * fbm(C[:, 0] / lam, C[:, 1] / lam, _nseed(cfg, 3), octaves=2)
    CH = Hs[csp] * sc["height_scale"] * rng.uniform(0.86, 1.1, size=len(C)) * stand_h
    CR = Rs[csp] * rng.uniform(0.85, 1.15, size=len(C)) * np.where(csp == 1, 0.58, 0.85)  # closed-stand crowns are narrower than the solitaire assets
    amp = CR * np.asarray(sc["relief_per_radius"])[csp]  # exposed crown relief above the closed canopy
    CB = CH - amp
    # height = max over the 3x3 neighbouring crowns of the crown profile (spruce cone, broadleaf dome)
    vi = np.floor((P[:, 1] + Rmax) / c).astype(int)
    vj = np.floor((P[:, 0] + Rmax) / c).astype(int)
    best_h = np.full(len(P), -1.0)
    best_t = np.zeros(len(P))
    best_s = np.zeros(len(P), dtype=int)
    best_k = np.zeros(len(P), dtype=int)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            k = np.clip(vi + di, 0, nc - 1) * nc + np.clip(vj + dj, 0, nc - 1)
            rho = np.hypot(P[:, 0] - C[k, 0], P[:, 1] - C[k, 1]) / CR[k]
            cone = CB[k] + amp[k] * np.clip(1 - rho, 0, 1) ** 1.2
            dome = CB[k] + amp[k] * np.sqrt(np.clip(1 - rho ** 2, 0, 1))
            h = np.where(rho < 1, np.where(csp[k] == 2, cone, dome), -1.0)
            better = h > best_h
            best_h = np.where(better, h, best_h)
            best_t = np.where(better, np.clip(1 - rho, 0, 1), best_t)
            best_s = np.where(better, csp[k], best_s)
            best_k = np.where(better, k, best_k)
    crown_rand = rng.uniform(size=len(C))[best_k]  # per-crown tone (one value per crown, not per vertex)
    floor = sc["crown_floor_m"]
    gap = best_h < floor
    height = np.where(gap, floor, best_h)
    crown_t = np.where(gap, 0.0, 0.35 + 0.65 * best_t)
    ring = np.repeat(np.arange(len(d)), N)
    height = np.where(ring == 0, -0.6, np.where(ring == 1, 0.85 * height, height))
    crown_t = np.where(ring <= 1, 0.0, crown_t)
    interior = (ring <= 1).astype(np.float32)  # front wall: the dark stand interior seen between the L8 trunks
    Z = ground + height
    V = np.column_stack([P, Z])
    faces = []
    for k in range(len(d) - 1):
        a, b = k * N, (k + 1) * N
        i = np.arange(N)
        i1 = (i + 1) % N
        faces.append(np.stack([a + i, a + i1, b + i1], 1))
        faces.append(np.stack([a + i, b + i1, b + i], 1))
    F = np.concatenate(faces).astype(np.int32)
    # orient: ground-level front faces look inward, the canopy faces up
    e1, e2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
    nrm = np.cross(e1, e2)
    cen = V[F].mean(1)
    inward = -(cen[:, :2] / np.linalg.norm(cen[:, :2], axis=1, keepdims=True))
    want = np.where(np.abs(nrm[:, 2]) >= 0.3 * np.linalg.norm(nrm, axis=1), nrm[:, 2] > 0, (nrm[:, :2] * inward).sum(1) > 0)
    front = np.arange(len(F)) < 2 * N  # ring 0 -> 1: the front (a recessed underside faces inward and down, not up)
    want = np.where(front, (nrm[:, :2] * inward).sum(1) > 0, want)
    F[~want] = F[~want][:, [0, 2, 1]]
    if len(F) > sc["max_tris"]:
        raise ValueError(f"treeline shell {len(F)} triangles > budget {sc['max_tris']}")
    attrs = {"sf_species": best_s.astype(np.int32), "sf_crown_t": crown_t.astype(np.float32),
             "sf_edge_dist": dist.astype(np.float32), "sf_canopy_h": height.astype(np.float32),
             "sf_crown_rand": crown_rand.astype(np.float32), "sf_interior": interior}
    return {"vertices": V.astype(np.float32), "triangles": F, "attrs": attrs,
            "stats": {"vertices": int(len(V)), "triangles": int(len(F)), "rings": int(len(d)), "segments": N,
                      "inner_m": float(d[:2].min()), "outer_m": float(d[-1]), "crowns": int(len(C)),
                      "front_ground_m": float(d[0]), "front_top_m": float(d[1]),
                      "species_share": {SPECIES[k]: round(float((best_s[ring > 1] == k).mean()), 3) for k in range(3)},
                      "canopy_height_m": [round(float(height[ring > 1].min()), 2), round(float(height[ring > 1].max()), 2)]}}


def _square_ring_points(half: float, dk: float, N: int) -> np.ndarray:
    r = half + dk
    s = np.arange(N) / N * 8 * r
    side = np.minimum((s // (2 * r)).astype(int), 3)
    t = s - side * 2 * r
    x = np.select([side == 0, side == 1, side == 2], [-r + t, r, r - t], -r)
    y = np.select([side == 0, side == 1, side == 2], [-r, -r + t, r], r - t)
    return np.stack([x, y], 1)


def build_shell_floor(ctx: Context, surf: Surface) -> dict | None:
    """With a recessed front, the backdrop ground under the shell canopy is
    seen between the L8 trunks; the camera-only shell casts no shadow, so that ground would read as a sunlit strip.
    This thin layer (floor_lift_m above the backdrop surface) carries the shaded stand floor from floor_fade_m before
    the canopy front (alpha fade) to just beyond the recessed ground line. None when front_recess_m = 0."""
    sc = ctx.cfg["backdrop"]["shell"]
    recess = float(sc.get("front_recess_m", 0.0))
    if recess <= 0:
        return None
    half, N = ctx.grid.half, int(sc["segments"])
    top = sc["inner_m"] + sc["front_m"]
    d0, d1 = top - sc["floor_fade_m"], sc["inner_m"] + recess + 0.5
    d = np.linspace(d0, d1, int(math.ceil((d1 - d0) / sc["floor_step_m"])) + 1)
    P = np.concatenate([_square_ring_points(half, dk, N) for dk in d])
    ground = surf.z(P)
    for k in range(1, 40):
        bad = ~np.isfinite(ground)
        if not bad.any():
            break
        ground[bad] = surf.z(P[bad] * (1 - 0.002 * k))
    if not np.all(np.isfinite(ground)):
        raise ValueError("shell floor vertices outside the backdrop surface")
    V = np.column_stack([P, ground + sc["floor_lift_m"]])
    faces = []
    for k in range(len(d) - 1):
        a, b = k * N, (k + 1) * N
        i = np.arange(N)
        i1 = (i + 1) % N
        faces.append(np.stack([a + i, a + i1, b + i1], 1))
        faces.append(np.stack([a + i, b + i1, b + i], 1))
    F = np.concatenate(faces).astype(np.int32)
    e1, e2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
    down = np.cross(e1, e2)[:, 2] < 0
    F[down] = F[down][:, [0, 2, 1]]
    dist = np.repeat(d, N)
    fade = np.clip((dist - d0) / sc["floor_fade_m"], 0.0, 1.0)
    return {"vertices": V.astype(np.float32), "triangles": F,
            "attrs": {"sf_edge_dist": dist.astype(np.float32), "sf_fade": fade.astype(np.float32)},
            "stats": {"vertices": int(len(V)), "triangles": int(len(F)), "rings": int(len(d)), "edge_distance_m": [round(float(d0), 3),
                      round(float(d1), 3)], "lift_m": float(sc["floor_lift_m"]), "fade_m": float(sc["floor_fade_m"])}}


# --------------------------------------------------------------------------- entry


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def generate_backdrop(cfg: dict, layout_dir: Path, veg_dir: Path, out_dir: Path = BACKDROP_DIR) -> dict:
    from .placement import load_context

    out_dir = Path(out_dir)
    ctx = load_context(cfg, layout_dir)
    surf = Surface.load(REPO_ROOT / cfg["backdrop"]["surface"])
    world = json.loads((Path(layout_dir) / "placements.json").read_text())
    tr = place_backdrop_trees(ctx, surf, world["trees"], layout_dir)
    us = place_edge_understory(ctx, surf, tr["trees"], veg_dir, layout_dir)
    sh = build_shell(ctx, surf)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "understory").mkdir(exist_ok=True)
    files = {}
    p = out_dir / "backdrop_trees.json"
    p.write_text(json.dumps({"schema": SCHEMA, "trees": tr["trees"]}, indent=1, sort_keys=True) + "\n")
    files["backdrop_trees.json"] = _sha(p)
    for layer, data in us["layers"].items():
        for k, arr in data.items():
            q = out_dir / "understory" / f"{layer}_{k}.npy"
            np.save(q, arr)
            files[f"understory/{layer}_{k}.npy"] = _sha(q)
    p = out_dir / "treeline_shell.npz"
    with open(p, "wb") as fh:  # np.savez_compressed embeds zip timestamps: write an uncompressed, fixed-order archive
        np.savez(fh, vertices=sh["vertices"], triangles=sh["triangles"], **sh["attrs"])
    files["treeline_shell.npz"] = hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in
                                                          (sh["vertices"], sh["triangles"], *[sh["attrs"][k] for k in sorted(sh["attrs"])]))).hexdigest()
    fl = build_shell_floor(ctx, surf)
    if fl is not None:
        p = out_dir / "treeline_floor.npz"
        with open(p, "wb") as fh:
            np.savez(fh, vertices=fl["vertices"], triangles=fl["triangles"], **fl["attrs"])
        files["treeline_floor.npz"] = hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in
                                                              (fl["vertices"], fl["triangles"], *[fl["attrs"][k] for k in sorted(fl["attrs"])]))).hexdigest()
    species = {s: sum(1 for t in tr["trees"] if t["species"] == s) for s in SPECIES}
    manifest = {
        "schema": SCHEMA,
        "version": cfg["backdrop"]["version"],
        "backdrop_config_hash": backdrop_config_hash(cfg),
        "surface_sha256": _sha(REPO_ROOT / cfg["backdrop"]["surface"]),
        "trees": {**tr["stats"], "total": len(tr["trees"]), "species": species,
                  "variants": {v: sum(1 for t in tr["trees"] if t["variant"] == v) for v in sorted({t["variant"] for t in tr["trees"]})},
                  "edge_distance_m": [min(t["edge_distance_m"] for t in tr["trees"]), max(t["edge_distance_m"] for t in tr["trees"])],
                  "min_trail_continuation_m": min(t["trail_continuation_m"] for t in tr["trees"])},
        "understory": us["stats"],
        "understory_total": int(sum(v["points"] for v in us["stats"].values())),
        "shell": sh["stats"],
        **({"shell_floor": fl["stats"]} if fl is not None else {}),
        "files": files,
        "physics": "none (visual only; outside the world square; not in placements.json)",
    }
    (out_dir / "backdrop_manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest
