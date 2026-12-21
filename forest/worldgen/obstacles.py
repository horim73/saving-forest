"""Deterministic placement of rocks, fallen logs and stumps (pure numpy + stdlib).

Runs after the finished tree placement (worldgen.placement) on the same context (heightfield, trails, zones, cabin).
Inputs: world.toml [obstacles], forest/assets/obstacle_catalog.json (built by
forest/blender/build_obstacle_library.py from the pinned Poly Haven models).

Rules
    Rocks   clusters on terrain-supported sites (slope, hill flanks, the rocky challenge spurs, the swale) — an anchor
            (boulder or large moss rock) with 2-5 touching satellites — plus a few singles; sizes by target footprint
            radius, random yaw, partial alignment to the terrain normal + jitter, partial burial.
    Logs    lie on the ground along the contour on slopes (axis slope <= 12 deg, cross slope <= 15 deg), pitch / roll
            follow the fitted terrain plane; ~40 % lie beside a standing tree (fallen neighbour), pointing away from it.
    Stumps  sparse, inside stands (away from openings), more in the spruce stands; vertical.
Every candidate: footprint polygon clearances (trails, clearing, glades, cabin pad, litter zones, boundary, trees,
other obstacles), z = the highest position at which every ground-contact point of the posed mesh is at or below the
exact terrain surface, minus a small burial (never floating). Collision proxies (catalog, local frame) are posed into
the world frame.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .config import REPO_ROOT
from .geometry import rect_sdf, sample_surface, smoothstep
from .noise import fbm
from .placement import Context, hill_norm, opening_fields, poisson_disk, quat_matrix, swale_moisture, trail_edge
from .zones import challenge_norm, clearing_norm

OBSTACLE_CATALOG = REPO_ROOT / "forest" / "assets" / "obstacle_catalog.json"
CLASS_PREFIX = {"rock": "ROCK", "log": "LOG", "stump": "STUMP"}
STREAMS = {"rock_sites": 11, "rocks": 12, "logs": 13, "stumps": 14}


def obstacle_config_hash(cfg: dict) -> str:
    blob = json.dumps({"world": cfg["world"], "placement": cfg["placement"], "obstacles": cfg["obstacles"]},
                      sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _rng(cfg: dict, stream: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(cfg["world"]["seed"]), int(cfg["obstacles"]["seed_stream"]), STREAMS[stream]]))


def load_obstacle_catalog(path: Path = OBSTACLE_CATALOG) -> dict:
    cat = json.loads(Path(path).read_text())
    for v in cat["variants"].values():
        v["_contact"] = np.asarray(v["contact_local"], dtype=np.float64)
        v["_foot"] = np.asarray(v["footprint_xy_local"], dtype=np.float64)
    return cat


# --------------------------------------------------------------------------- 2D geometry


def point_in_poly(P: np.ndarray, poly: np.ndarray) -> np.ndarray:
    x, y = P[:, 0][:, None], P[:, 1][:, None]
    x0, y0 = poly[:, 0][None], poly[:, 1][None]
    x1, y1 = np.roll(poly[:, 0], -1)[None], np.roll(poly[:, 1], -1)[None]
    cond = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / np.where(y1 - y0 == 0, 1e-12, y1 - y0) + x0)
    return (cond.sum(1) % 2) == 1


def point_poly_dist(P: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Signed distance from points to a polygon boundary (negative inside)."""
    A = poly
    B = np.roll(poly, -1, axis=0)
    AB = B - A
    t = np.clip(((P[:, None] - A[None]) * AB[None]).sum(-1) / np.maximum((AB**2).sum(1), 1e-12)[None], 0, 1)
    Q = A[None] + t[..., None] * AB[None]
    d = np.sqrt(((P[:, None] - Q) ** 2).sum(-1)).min(1)
    return np.where(point_in_poly(P, poly), -d, d)


def poly_poly_dist(a: np.ndarray, b: np.ndarray) -> float:
    """Distance between two polygons (<= 0 when they overlap)."""
    da = point_poly_dist(a, b)
    db = point_poly_dist(b, a)
    m = float(min(da.min(), db.min()))
    return m


# --------------------------------------------------------------------------- pose


def quat_from_matrix(R: np.ndarray) -> tuple[float, float, float, float]:
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = (0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            q = ((R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s)
        elif i == 1:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            q = ((R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s)
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            q = ((R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s)
    q = np.asarray(q)
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return tuple(float(c) for c in q)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rot_align(u: np.ndarray) -> np.ndarray:
    """Rotation taking +Z onto unit vector u (minimal rotation)."""
    z = np.array([0, 0, 1.0])
    v = np.cross(z, u)
    c = float(z @ u)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1.0 / (1.0 + c))


def terrain_plane(ctx: Context, XY: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares plane through the terrain under the points: (unit normal, max slope deg)."""
    Z = sample_surface(ctx.H, ctx.grid, XY[:, 0], XY[:, 1]).astype(np.float64)
    A = np.c_[XY, np.ones(len(XY))]
    (a, b, _), *_ = np.linalg.lstsq(A, Z, rcond=None)
    n = np.array([-a, -b, 1.0])
    n /= np.linalg.norm(n)
    return n, math.degrees(math.acos(n[2]))


def pose_object(ctx: Context, v: dict, xy, yaw: float, scale: float, align: float, embed: float,
                jitter: np.ndarray | None = None) -> dict:
    """Pose a catalog variant at (x, y): orientation, then the highest z with every contact point <= terrain - embed."""
    R0 = rot_z(yaw)
    if jitter is not None:
        R0 = jitter @ R0
    foot0 = (R0[:2, :2] @ (scale * v["_foot"]).T).T + np.asarray(xy)
    n, slope = terrain_plane(ctx, np.vstack([foot0, np.asarray(xy)[None]]))
    u = (1 - align) * np.array([0, 0, 1.0]) + align * n
    R = rot_align(u / np.linalg.norm(u)) @ R0
    q = tuple(round(c, 6) for c in quat_from_matrix(R))
    R = quat_matrix(q)  # use exactly the stored (rounded) rotation downstream
    x, y = (round(float(c), 4) for c in xy)
    s = round(float(scale), 4)
    C = (R @ (s * v["_contact"]).T).T
    Tz = sample_surface(ctx.H, ctx.grid, x + C[:, 0], y + C[:, 1])
    z = round(float(np.min(Tz - C[:, 2]) - embed), 6)
    Cw = C + np.array([x, y, z])
    gap = Cw[:, 2] - sample_surface(ctx.H, ctx.grid, Cw[:, 0], Cw[:, 1])  # <= 0: in contact / embedded
    F = np.c_[s * v["_foot"], np.zeros(len(v["_foot"]))]
    Fw = (R @ F.T).T[:, :2] + np.array([x, y])
    return {"location": [x, y, z], "q": q, "R": R, "scale": s, "footprint": Fw, "terrain_slope_deg": slope,
            "contact_gap_max_m": float(gap.max()), "contact_embed_max_m": float(-gap.min())}


def world_proxy(v: dict, pose: dict) -> list[dict]:
    R, s, t = pose["R"], pose["scale"], np.asarray(pose["location"])
    p = v["proxy"]
    if p["type"] == "mesh_convex_hull":
        W = (R @ (s * np.asarray(p["vertices_local"])).T).T + t
        return [{"type": "mesh", "mesh": v["id"], "mesh_scale": s, "pos": pose["location"], "quat_wxyz": list(pose["q"]),
                 "vertices_world": [[round(float(c), 5) for c in w] for w in W]}]
    out = []
    for g in p["geoms"]:
        f = np.asarray(g["fromto"]).reshape(2, 3)
        w = (R @ (s * f).T).T + t
        out.append({"type": g["type"], "role": g.get("role", g["type"]), "fromto": [round(float(c), 5) for c in w.reshape(-1)],
                    "radius": round(float(g["radius"]) * s, 5)})
    return out


# --------------------------------------------------------------------------- site checks


class Sites:
    def __init__(self, ctx: Context, trees: list[dict]):
        self.ctx = ctx
        oc = ctx.cfg["obstacles"]
        self.cl = oc["clearances"]
        self.margin = oc["boundary_margin_m"]
        self.tree_xy = np.array([t["location"][:2] for t in trees])
        self.tree_r = np.array([t["footprint_r_m"] for t in trees])
        self.placed: list[dict] = []  # {"poly", "cluster"}

    def check(self, poly: np.ndarray, cluster: int | None = None, assoc_tree: int | None = None) -> tuple[bool, str]:
        ctx, cl = self.ctx, self.cl
        half = ctx.grid.half
        if np.any(np.abs(poly) > half - self.margin):
            return False, "boundary"
        te, _ = trail_edge(ctx, poly)
        if te.min() < cl["trail_edge_m"]:
            return False, "trail"
        c = ctx.zones.clearing
        if np.any(clearing_norm(poly[:, 0], poly[:, 1], c, grow_m=cl["clearing_edge_m"]) <= 1.0):
            return False, "clearing"
        for g in ctx.zones.glades:
            if np.any(np.hypot(*(poly - g["center"]).T) < g["radius_m"] + cl["glade_edge_m"]):
                return False, "glade"
        for z in ctx.zones.litter:
            if point_poly_dist(np.asarray([z["center"]]), poly)[0] < z["radius_m"] + cl["litter_zone_edge_m"]:
                return False, "litter"
        pad = ctx.cabin.pad
        if np.any(rect_sdf(poly[:, 0], poly[:, 1], pad.xmin, pad.xmax, pad.ymin, pad.ymax, ctx.cabin.pad_corner_radius) < cl["pad_edge_m"]):
            return False, "pad"
        ctr = poly.mean(0)
        near = np.hypot(*(self.tree_xy - ctr).T) < 8.0
        if near.any():
            d = point_poly_dist(self.tree_xy[near], poly) - self.tree_r[near]
            need = np.full(d.shape, cl["tree_gap_m"])
            if assoc_tree is not None:  # global tree index of the tree a log lies beside
                need[np.flatnonzero(near) == assoc_tree] = cl["tree_gap_associated_m"]
            if np.any(d < need):
                return False, "tree"
        for o in self.placed:
            if np.hypot(*(o["poly"].mean(0) - ctr)) > 12.0:
                continue
            need = cl["cluster_gap_m"] if (cluster is not None and o["cluster"] == cluster) else cl["obstacle_gap_m"]
            if poly_poly_dist(poly, o["poly"]) < need:
                return False, "obstacle"
        return True, "ok"

    def add(self, poly: np.ndarray, cluster: int | None = None):
        self.placed.append({"poly": poly, "cluster": cluster})


def _record(ctx: Context, cls: str, v: dict, pose: dict, extra: dict) -> dict:
    return {
        "class": cls,
        "variant": v["id"],
        "family": v["family"],
        "sf_class": cls,
        "sf_semantic_id": int(v["sf_semantic_id"]),
        "location": pose["location"],
        "rotation_quat_wxyz": list(pose["q"]),
        "scale": pose["scale"],
        "collection": v["collection"],
        "height_m": round(float(v["dimensions_m"]["z_max"]) * pose["scale"], 3),
        "footprint_xy": [[round(float(c), 4) for c in p] for p in pose["footprint"]],
        "terrain_slope_deg": round(pose["terrain_slope_deg"], 3),
        "contact": {"max_gap_m": round(pose["contact_gap_max_m"], 6), "max_embed_m": round(pose["contact_embed_max_m"], 4)},
        "sf_physics": {"type": "static", "proxy": v["proxy"]["type"], "friction": [0.9, 0.005, 0.0001],
                       "geoms_world": world_proxy(v, pose),
                       "soft_obstacle": ({"type": "root_flare_footprint", "height_m": 0.15, "physics": "none (navigation cost only)"}
                                         if cls == "stump" else None)},
        **extra,
    }


# --------------------------------------------------------------------------- rocks


def place_rocks(ctx: Context, cat: dict, sites: Sites, trees: list[dict]) -> list[dict]:
    rc = ctx.cfg["obstacles"]["rocks"]
    att = int(ctx.cfg["obstacles"]["attempts"])
    rng = _rng(ctx.cfg, "rocks")
    half = ctx.grid.half
    rocks = {k: v for k, v in cat["variants"].items() if v["class"] == "rock"}
    large = sorted(k for k, v in rocks.items() if v["family"] == "mossset" and v["footprint_r_m"] >= 1.0)
    allm = sorted(k for k, v in rocks.items() if v["family"] == "mossset")
    boulder = sorted(k for k, v in rocks.items() if v["family"] == "boulder")
    out = []

    # cluster sites: hard-core candidates scored by terrain support
    C = poisson_disk(_rng(ctx.cfg, "rock_sites"), -half + 4, half - 4, rc["cluster_spacing_m"])
    g = 0.5
    sl = np.degrees(np.arctan(np.hypot(
        (sample_surface(ctx.H, ctx.grid, C[:, 0] + g, C[:, 1]) - sample_surface(ctx.H, ctx.grid, C[:, 0] - g, C[:, 1])) / (2 * g),
        (sample_surface(ctx.H, ctx.grid, C[:, 0], C[:, 1] + g) - sample_surface(ctx.H, ctx.grid, C[:, 0], C[:, 1] - g)) / (2 * g))))
    w = rc["site_weights"]
    s0, s1 = rc["slope_ramp_deg"]
    hn = hill_norm(ctx, C)
    score = (w["slope"] * smoothstep(s0, s1, sl) + w["hill"] * (1 - smoothstep(0.4, 1.05, hn))
             * smoothstep(0.15, 0.45, hn)  # flanks, not the very summit
             + w["challenge"] * (challenge_norm(C[:, 0], C[:, 1], ctx.zones.challenge) <= 1.4)
             + w["swale"] * swale_moisture(ctx, C)
             + w["noise"] * (0.5 + 0.5 * fbm(C[:, 0] / 20, C[:, 1] / 20, int(ctx.cfg["world"]["seed"]) + 4011, octaves=2)))
    order = np.argsort(-(score + 0.25 * rng.uniform(size=len(C))))
    n_clusters = 0
    for ci in order:
        if n_clusters >= rc["clusters"]:
            break
        cx, cy = C[ci]
        members = []
        for _ in range(att):  # anchor
            vid = boulder[0] if rng.uniform() < rc["anchor_boulder_share"] else large[int(rng.integers(len(large)))]
            v = rocks[vid]
            tr = rng.uniform(*rc["anchor_r_m"])
            sc = float(np.clip(tr / v["footprint_r_m"], *rc["scale_limits"]))
            xy = (cx + rng.normal(0, 1.5), cy + rng.normal(0, 1.5))
            pose = _rock_pose(ctx, v, xy, sc, rc, rng)
            ok = _exposed(ctx, v, pose, rc) and sites.check(pose["footprint"], cluster=n_clusters)[0]
            if ok:
                members.append((vid, v, pose, "anchor"))
                sites.add(pose["footprint"], cluster=n_clusters)
                break
        if not members:
            continue
        anchor = members[0][2]
        a_r = float(np.max(np.hypot(*(anchor["footprint"] - anchor["location"][:2]).T)))
        n_sat = int(rng.integers(rc["satellites"][0], rc["satellites"][1] + 1))
        for _ in range(n_sat):
            for _ in range(att):
                vid = allm[int(rng.integers(len(allm)))]
                v = rocks[vid]
                tr = rng.uniform(*rc["satellite_r_m"])
                sc = float(np.clip(tr / v["footprint_r_m"], *rc["scale_limits"]))
                ang = rng.uniform(0, 2 * math.pi)
                d = a_r + tr + rng.uniform(*rc["satellite_ring_m"])
                xy = (anchor["location"][0] + d * math.cos(ang), anchor["location"][1] + d * math.sin(ang))
                pose = _rock_pose(ctx, v, xy, sc, rc, rng)
                ok = _exposed(ctx, v, pose, rc) and sites.check(pose["footprint"], cluster=n_clusters)[0]
                if ok:
                    members.append((vid, v, pose, "satellite"))
                    sites.add(pose["footprint"], cluster=n_clusters)
                    break
        for vid, v, pose, role in members:
            out.append(_record(ctx, "rock", v, pose, {"cluster": n_clusters, "role": role}))
        n_clusters += 1

    # singles: weighted toward supported terrain but anywhere in the forest
    n = 0
    for _ in range(att * rc["singles"]):
        if n >= rc["singles"]:
            break
        xy = rng.uniform(-half + 2, half - 2, 2)
        hn1 = hill_norm(ctx, xy[None])[0]
        if rng.uniform() > 0.35 + 0.65 * (1 - smoothstep(0.3, 1.2, hn1)):
            continue
        vid = allm[int(rng.integers(len(allm)))]
        v = rocks[vid]
        tr = rng.uniform(*rc["single_r_m"])
        sc = float(np.clip(tr / v["footprint_r_m"], *rc["scale_limits"]))
        pose = _rock_pose(ctx, v, xy, sc, rc, rng)
        ok = _exposed(ctx, v, pose, rc) and sites.check(pose["footprint"])[0]
        if ok:
            sites.add(pose["footprint"])
            out.append(_record(ctx, "rock", v, pose, {"cluster": None, "role": "single"}))
            n += 1
    return out


def _exposed(ctx: Context, v: dict, pose: dict, rc: dict) -> bool:
    """A rock must stay visibly above the ground (no buried 'pebbles')."""
    top = pose["location"][2] + float(v["dimensions_m"]["z_max"]) * pose["scale"]
    vis = top - float(sample_surface(ctx.H, ctx.grid, *pose["location"][:2]))
    return vis >= max(rc["min_exposure_m"], rc["min_exposure_frac"] * float(v["dimensions_m"]["z_max"]) * pose["scale"])


def _rock_pose(ctx, v, xy, sc, rc, rng):
    yaw = rng.uniform(0, 2 * math.pi)
    align = rng.uniform(*rc["normal_align"])
    jt = math.radians(rng.uniform(0, rc["jitter_tilt_deg"]))
    ja = rng.uniform(0, 2 * math.pi)
    J = rot_align(np.array([math.sin(jt) * math.cos(ja), math.sin(jt) * math.sin(ja), math.cos(jt)]))
    embed = rng.uniform(*rc["embed_frac"]) * sc * float(v["dimensions_m"]["z_max"])
    return pose_object(ctx, v, xy, yaw, sc, align, embed, jitter=J)


# --------------------------------------------------------------------------- logs


def _gradient(ctx: Context, xy) -> np.ndarray:
    g = 0.75
    x, y = xy
    dzdx = (sample_surface(ctx.H, ctx.grid, x + g, y) - sample_surface(ctx.H, ctx.grid, x - g, y)) / (2 * g)
    dzdy = (sample_surface(ctx.H, ctx.grid, x, y + g) - sample_surface(ctx.H, ctx.grid, x, y - g)) / (2 * g)
    return np.array([float(dzdx), float(dzdy)])


def place_logs(ctx: Context, cat: dict, sites: Sites, trees: list[dict]) -> list[dict]:
    lc = ctx.cfg["obstacles"]["logs"]
    att = int(ctx.cfg["obstacles"]["attempts"])
    rng = _rng(ctx.cfg, "logs")
    half = ctx.grid.half
    names = sorted(lc["variant_weights"])
    wts = np.array([lc["variant_weights"][n] for n in names])
    wts = wts / wts.sum()
    canopy = [i for i, t in enumerate(trees) if t["layer"] == "canopy"]
    out = []
    n_assoc_target = int(round(lc["count"] * lc["associated_share"]))
    for k in range(lc["count"]):
        assoc = k < n_assoc_target
        for _ in range(att * 3):
            vid = names[int(np.searchsorted(np.cumsum(wts), rng.uniform(), side="right").clip(0, len(names) - 1))]
            v = cat["variants"][vid]
            sc = float(rng.uniform(*lc["scale"][vid]))
            L = float(v["dimensions_m"]["x"]) * sc
            ti = None
            if assoc:
                ti = canopy[int(rng.integers(len(canopy)))]
                t = trees[ti]
                ang = rng.uniform(0, 2 * math.pi)
                d = t["footprint_r_m"] + rng.uniform(*lc["associated_gap_m"]) + L / 2
                xy = np.array(t["location"][:2]) + d * np.array([math.cos(ang), math.sin(ang)])
                yaw = ang + rng.normal(0, math.radians(15))  # pointing away from the tree it fell beside
            else:
                xy = rng.uniform(-half + 3, half - 3, 2)
                gr = _gradient(ctx, xy)
                sl = math.degrees(math.atan(np.linalg.norm(gr)))
                if sl > 3.0:
                    contour = math.atan2(gr[1], gr[0]) + math.pi / 2
                    yaw = contour + math.radians(rng.uniform(-lc["contour_bias_deg"], lc["contour_bias_deg"])) + (math.pi if rng.uniform() < 0.5 else 0)
                else:
                    yaw = rng.uniform(0, 2 * math.pi)
            if any(np.hypot(*(np.array(o["location"][:2]) - xy)) < lc["spacing_m"] for o in out):
                continue
            pose = pose_object(ctx, v, xy, yaw, sc, align=1.0, embed=rng.uniform(*lc["embed_m"]))
            ax = pose["R"][:, 0]
            axis_slope = math.degrees(math.asin(min(1.0, abs(ax[2]))))
            ay = pose["R"][:, 1]
            cross_slope = math.degrees(math.asin(min(1.0, abs(ay[2]))))
            if axis_slope > lc["max_axis_slope_deg"] or cross_slope > lc["max_cross_slope_deg"]:
                continue
            ok, _ = sites.check(pose["footprint"], assoc_tree=ti)
            if not ok:
                continue
            sites.add(pose["footprint"])
            out.append(_record(ctx, "log", v, pose, {"associated_tree": trees[ti]["name"] if ti is not None else None,
                                                    "axis_slope_deg": round(axis_slope, 3), "cross_slope_deg": round(cross_slope, 3),
                                                    "length_m": round(L, 3)}))
            break
    return out


# --------------------------------------------------------------------------- stumps


def place_stumps(ctx: Context, cat: dict, sites: Sites, trees: list[dict], conifer_at) -> list[dict]:
    sc_ = ctx.cfg["obstacles"]["stumps"]
    att = int(ctx.cfg["obstacles"]["attempts"])
    rng = _rng(ctx.cfg, "stumps")
    half = ctx.grid.half
    names = sorted(k for k, v in cat["variants"].items() if v["class"] == "stump")
    out = []
    for _ in range(att * sc_["count"] * 3):
        if len(out) >= sc_["count"]:
            break
        xy = rng.uniform(-half + 2, half - 2, 2)
        op = opening_fields(ctx, xy[None])
        if op["edge"][0] < sc_["interior_edge_m"]:
            continue
        cw = float(conifer_at(xy[None])[0])
        if rng.uniform() > (1.0 + (sc_["conifer_weight"] - 1.0) * cw) / sc_["conifer_weight"]:
            continue
        if any(np.hypot(*(np.array(o["location"][:2]) - xy)) < sc_["spacing_m"] for o in out):
            continue
        vid = names[int(rng.integers(len(names)))]
        v = cat["variants"][vid]
        pose = pose_object(ctx, v, xy, rng.uniform(0, 2 * math.pi), rng.uniform(*sc_["scale"]), align=0.0,
                           embed=rng.uniform(*sc_["embed_m"]))
        if pose["terrain_slope_deg"] > sc_["max_slope_deg"]:
            continue
        ok, _ = sites.check(pose["footprint"])
        if not ok:
            continue
        sites.add(pose["footprint"])
        out.append(_record(ctx, "stump", v, pose, {}))
    return out


# --------------------------------------------------------------------------- main entry


def place_obstacles(ctx: Context, trees: list[dict], catalog_path: Path = OBSTACLE_CATALOG) -> dict:
    from .placement import ecology_fields

    cat = load_obstacle_catalog(catalog_path)
    sites = Sites(ctx, trees)

    def conifer_at(P):
        return ecology_fields(ctx, P, opening_fields(ctx, P))["conifer"]

    rocks = place_rocks(ctx, cat, sites, trees)
    logs = place_logs(ctx, cat, sites, trees)
    stumps = place_stumps(ctx, cat, sites, trees, conifer_at)
    objs = []
    iid = 1000
    for cls, group in (("rock", rocks), ("log", logs), ("stump", stumps)):
        group = sorted(group, key=lambda o: (o["location"][1], o["location"][0]))  # south -> north naming
        for k, o in enumerate(group, start=1):
            iid += 1
            v = cat["variants"][o["variant"]]
            nn = o["variant"].rsplit("_v", 1)[1]
            name = f"{CLASS_PREFIX[cls]}_{v['family']}_v{nn}_{k:04d}"
            objs.append({"name": name, "sf_id": name, "sf_instance_id": iid, **o})
    objs = relocate_for_visibility(ctx, cat, trees, objs)  # placement final refinement (identity-preserving)
    variants = {k: {"class": v["class"], "collection": v["collection"], "tris": v["tris"], "source_sha256": v["source"]["file_sha256"],
                    "proxy": v["proxy"]["type"], "footprint_r_m": v["footprint_r_m"]}
                for k, v in sorted(cat["variants"].items())}
    return {"obstacles": objs, "variants": variants, "catalog": cat}


def obstacle_summary(objs: list[dict], variants: dict) -> dict:
    by_cls = {c: [o for o in objs if o["class"] == c] for c in ("rock", "log", "stump")}
    return {
        "counts": {c: len(v) for c, v in by_cls.items()} | {"total": len(objs)},
        "by_variant": {k: sum(o["variant"] == k for o in objs) for k in sorted(variants)},
        "rock_clusters": len({o["cluster"] for o in by_cls["rock"] if o["cluster"] is not None}),
        "rock_roles": {r: sum(o["role"] == r for o in by_cls["rock"]) for r in ("anchor", "satellite", "single")},
        "logs_associated_with_trees": sum(o["associated_tree"] is not None for o in by_cls["log"]),
        "colliders": {"total": sum(len(o["sf_physics"]["geoms_world"]) for o in objs),
                      **{c: sum(len(o["sf_physics"]["geoms_world"]) for o in v) for c, v in by_cls.items()}},
        "contact": {"max_gap_m": max(o["contact"]["max_gap_m"] for o in objs),
                    "max_embed_m_by_class": {c: max((o["contact"]["max_embed_m"] for o in v), default=None) for c, v in by_cls.items()}},
        "relocated_for_visibility": sorted(o["name"] for o in objs if o.get("relocation")),
        "instanced_tris": int(sum(variants[o["variant"]]["tris"] for o in objs)),
        "unique_tris_used": int(sum(variants[k]["tris"] for k in {o["variant"] for o in objs})),
    }


# --------------------------------------------------------------------------- navigation raster


def hull_order(P: np.ndarray) -> np.ndarray:
    """2D convex hull (monotone chain, CCW) of points P -> ordered hull points."""
    pts = sorted(map(tuple, np.round(P, 9)))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def obstacle_raster(ctx: Context, objs: list[dict], band: tuple[float, float], step: float, soft: bool = False) -> np.ndarray:
    """Grid nodes blocked by obstacle proxies that rise above the robot step height within the height band
    (plus, with soft=True, the stump root-flare footprints)."""
    g = ctx.grid
    blocked = np.zeros(ctx.H.shape, dtype=bool)
    for o in objs:
        F = np.asarray(o["footprint_xy"])
        lo = F.min(0) - 1.0
        hi = F.max(0) + 1.0
        j0, j1 = max(int((lo[0] + g.half) / g.spacing), 0), min(int((hi[0] + g.half) / g.spacing) + 1, g.n - 1)
        i0, i1 = max(int((lo[1] + g.half) / g.spacing), 0), min(int((hi[1] + g.half) / g.spacing) + 1, g.n - 1)
        X, Y = np.meshgrid(g.x[j0 : j1 + 1], g.y[i0 : i1 + 1])
        Z = ctx.H[i0 : i1 + 1, j0 : j1 + 1].astype(np.float64)
        N = np.c_[X.ravel(), Y.ravel()]
        hit = np.zeros(X.shape, dtype=bool)
        for geom in o["sf_physics"]["geoms_world"]:
            if geom["type"] == "mesh":
                W = np.asarray(geom["vertices_world"])
                h = W[:, 2] - sample_surface(ctx.H, g, W[:, 0], W[:, 1])
                if h.max() > step:
                    hit |= point_in_poly(N, hull_order(W[:, :2])).reshape(X.shape)
                continue
            f = np.asarray(geom["fromto"]).reshape(2, 3)
            r = geom["radius"]
            n = max(2, int(np.linalg.norm(f[1] - f[0]) / 0.05) + 1)
            for s in f[0][None] + np.linspace(0, 1, n)[:, None] * (f[1] - f[0])[None]:
                if geom["type"] == "cylinder":
                    top = f[:, 2].max() - Z
                    cond = top > step
                else:
                    cond = ((s[2] + r - Z) > step) & ((s[2] - r - Z) < band[1])
                hit |= cond & ((X - s[0]) ** 2 + (Y - s[1]) ** 2 <= r * r)
        if soft and o["sf_physics"]["soft_obstacle"]:
            hit |= point_in_poly(N, F).reshape(X.shape)
        blocked[i0 : i1 + 1, j0 : j1 + 1] |= hit
    return blocked


# --------------------------------------------------------------------------- placement final visibility refinement


class View:
    """Pinhole review camera (Blender: horizontal sensor fit, 16:9)."""

    def __init__(self, v: dict, vr: dict):
        self.name = v["name"]
        self.eye = np.asarray(v["eye"], dtype=np.float64)
        f = np.asarray(v["target"], dtype=np.float64) - self.eye
        self.f = f / np.linalg.norm(f)
        r = np.cross(self.f, [0.0, 0.0, 1.0])
        self.r = r / np.linalg.norm(r)
        self.u = np.cross(self.r, self.f)
        self.tx = vr["sensor_mm"] / 2 / v["lens_mm"]
        self.ty = self.tx / vr["aspect"]
        self.margin = vr["fov_margin"]

    def in_frame(self, P: np.ndarray) -> np.ndarray:
        d = P - self.eye
        z = d @ self.f
        return (z > 0.5) & (np.abs(d @ self.r) <= self.tx * self.margin * z) & (np.abs(d @ self.u) <= self.ty * self.margin * z)


def _seg_point_dist(Q: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((Q - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
    return np.linalg.norm(Q - (a + t[:, None] * ab), axis=1)


def line_of_sight(ctx: Context, eye: np.ndarray, P: np.ndarray, trees: list[dict], others: list[dict]) -> bool:
    """True if the segment eye -> P is clear of the terrain, tree colliders, young-tree crowns and other obstacles."""
    L = float(np.linalg.norm(P - eye))
    n = max(3, int(L / 0.1))
    S = eye[None] + np.linspace(0, 1, n)[:, None] * (P - eye)[None]
    S = S[np.linalg.norm(S - P, axis=1) > 0.25]  # stop short of the object's own surface
    if len(S) == 0:
        return True
    if np.any(sample_surface(ctx.H, ctx.grid, S[:, 0], S[:, 1]) > S[:, 2] + 0.01):
        return False
    lo, hi = S[:, :2].min(0) - 4.0, S[:, :2].max(0) + 4.0
    for t in trees:
        x, y, z = t["location"]
        if not (lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]):
            continue
        for g in t["sf_physics"]["geoms_world"]:
            f = np.asarray(g["fromto"]).reshape(2, 3)
            if np.any(_seg_point_dist(S, f[0], f[1]) < g["radius"]):
                return False
        if t["layer"] == "young":  # dense young crowns occlude low sightlines (mature crowns start above the eye)
            rr = 0.7 * t["crown_radius_m"]
            zb = z + 0.35 * t["height_m"] if t["species"] != "spruce" else z
            inside = (np.hypot(S[:, 0] - x, S[:, 1] - y) < rr) & (S[:, 2] > zb) & (S[:, 2] < z + t["height_m"])
            if inside.any():
                return False
    for o in others:
        F = np.asarray(o["footprint_xy"])
        c = F.mean(0)
        if not (lo[0] - 2 <= c[0] <= hi[0] + 2 and lo[1] - 2 <= c[1] <= hi[1] + 2):
            continue
        top = o["location"][2] + o["height_m"]
        m = S[:, 2] < top
        if m.any() and point_in_poly(S[m, :2], F).any():
            return False
    return True


def _sample_points(v: dict, pose: dict) -> np.ndarray:
    """Top of the object + four footprint points at mid height (world frame)."""
    R, s, t = pose["R"], pose["scale"], np.asarray(pose["location"])
    zt = float(v["dimensions_m"]["z_max"])
    F = v["_foot"]
    idx = np.linspace(0, len(F) - 1, 4).astype(int)
    pts = [np.array([0.0, 0.0, 0.85 * zt])] + [np.array([F[i, 0] * 0.8, F[i, 1] * 0.8, 0.5 * zt]) for i in idx]
    return (R @ (s * np.array(pts)).T).T + t


def _trail_tangent(ctx: Context, xy: np.ndarray) -> float:
    best = (np.inf, 0.0)
    for tr in ctx.trails:
        A, B = tr.pts[:-1], tr.pts[1:]
        AB = B - A
        t = np.clip(((xy - A) * AB).sum(1) / np.maximum((AB**2).sum(1), 1e-12), 0, 1)
        d = np.linalg.norm(A + t[:, None] * AB - xy, axis=1)
        k = int(np.argmin(d))
        if d[k] < best[0]:
            best = (float(d[k]), math.atan2(AB[k, 1], AB[k, 0]))
    return best[1]


def relocate_for_visibility(ctx: Context, cat: dict, trees: list[dict], objs: list[dict]) -> list[dict]:
    """Move a few existing single rocks / free logs to natural trail-edge positions inside the review views.
    Identity (name, ids, variant, scale, role) is kept; the original pose is recorded under 'relocation'."""
    vr = ctx.cfg["obstacles"].get("visibility_refinement")
    if not vr or not vr.get("enabled"):
        return objs
    rc = ctx.cfg["obstacles"]["rocks"]
    lc = ctx.cfg["obstacles"]["logs"]
    rng = np.random.default_rng(np.random.SeedSequence([int(ctx.cfg["world"]["seed"]), int(vr["seed_stream"])]))
    by_id = {o["sf_instance_id"]: i for i, o in enumerate(objs)}
    rocks = sorted((o for o in objs if o["class"] == "rock" and o["role"] == "single" and o["height_m"] >= vr["rock_min_height_m"]),
                   key=lambda o: o["sf_instance_id"])
    logs = sorted((o for o in objs if o["class"] == "log" and o["associated_tree"] is None), key=lambda o: o["sf_instance_id"])
    used: set[int] = set()
    moved_xy: list[np.ndarray] = []
    out = list(objs)
    for vdef in vr["views"]:
        view = View(vdef, vr)
        for cls, pool, quota in (("rock", rocks, vdef["rocks"]), ("log", logs, vdef["logs"])):
            n_done = 0
            for o in pool:
                if n_done >= quota:
                    break
                if o["sf_instance_id"] in used:
                    continue
                v = cat["variants"][o["variant"]]
                i = by_id[o["sf_instance_id"]]
                others = [x for j, x in enumerate(out) if j != i]
                sites = Sites(ctx, trees)
                for x in others:
                    sites.add(np.asarray(x["footprint_xy"]), x.get("cluster"))
                best = None
                hfov = math.atan(view.tx * view.margin)
                fwd = math.atan2(view.f[1], view.f[0])
                for _ in range(int(vr["candidates"])):
                    dist = rng.uniform(*vr["distance_m"])
                    ang = fwd + rng.uniform(-hfov, hfov)
                    xy = view.eye[:2] + dist * np.array([math.cos(ang), math.sin(ang)])
                    if any(np.hypot(*(xy - m)) < vr["min_spacing_m"] for m in moved_xy):
                        continue
                    if cls == "rock":
                        pose = _rock_pose(ctx, v, xy, o["scale"], rc, rng)
                        if not _exposed(ctx, v, pose, rc):
                            continue
                    else:
                        yaw = _trail_tangent(ctx, xy) + math.radians(rng.uniform(-vr["log_yaw_jitter_deg"], vr["log_yaw_jitter_deg"]))
                        pose = pose_object(ctx, v, xy, yaw, o["scale"], align=1.0, embed=rng.uniform(*lc["embed_m"]))
                        ax, ay = pose["R"][:, 0], pose["R"][:, 1]
                        if (math.degrees(math.asin(min(1.0, abs(ax[2])))) > lc["max_axis_slope_deg"]
                                or math.degrees(math.asin(min(1.0, abs(ay[2])))) > lc["max_cross_slope_deg"]):
                            continue
                    F = pose["footprint"]
                    te = float(trail_edge(ctx, F)[0].min())
                    band = vdef.get("edge_band_m", vr["edge_band_m"])  # per-view override (documented in world.toml)
                    if not (band[0] <= te <= band[1]):
                        continue
                    if not sites.check(F)[0]:
                        continue
                    S = _sample_points(v, pose)
                    if not view.in_frame(S).all():
                        continue
                    vis = float(np.mean([line_of_sight(ctx, view.eye, p, trees, others) for p in S]))
                    if vis < vr["min_visible"]:
                        continue
                    score = vis - 0.01 * abs(float(np.linalg.norm(np.asarray(pose["location"]) - view.eye)) - 14.0)
                    if best is None or score > best[0]:
                        best = (score, pose, vis, te)
                if best is None:
                    continue
                _, pose, vis, te = best
                extra = {k: o[k] for k in ("cluster", "role", "associated_tree", "length_m") if k in o}
                if cls == "log":
                    ax, ay = pose["R"][:, 0], pose["R"][:, 1]
                    extra["axis_slope_deg"] = round(math.degrees(math.asin(min(1.0, abs(ax[2])))), 3)
                    extra["cross_slope_deg"] = round(math.degrees(math.asin(min(1.0, abs(ay[2])))), 3)
                rec = _record(ctx, cls, v, pose, extra)
                rec = {"name": o["name"], "sf_id": o["sf_id"], "sf_instance_id": o["sf_instance_id"], **rec}
                rec["relocation"] = {
                    "reason": f"placement visibility refinement: natural trail-edge position inside the {view.name} review view",
                    "view": view.name,
                    "from_location": o["location"], "from_rotation_quat_wxyz": o["rotation_quat_wxyz"],
                    "from_footprint_centroid": [round(float(c), 4) for c in np.asarray(o["footprint_xy"]).mean(0)],
                    "trail_edge_m": round(te, 4),
                    "camera_distance_m": round(float(np.linalg.norm(np.asarray(pose["location"]) - view.eye)), 3),
                    "visible_fraction": round(vis, 3),
                }
                out[i] = rec
                used.add(o["sf_instance_id"])
                moved_xy.append(np.asarray(pose["location"][:2]))
                n_done += 1
    return out
