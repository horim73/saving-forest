"""Rocks, fallen logs and stumps: provenance, determinism, unchanged trees, exclusions, transforms, terrain
contact, collision proxies (MuJoCo), ecology rules and route preservation.

Runs on the saved placements.json / obstacle_catalog.json and recomputes independently where practical. Blender
results come from forest/exports/validation/forest_report.json (skipped if build_forest.py was not run).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import tomllib

import numpy as np
import pytest

from forest.worldgen.config import DEFAULT_LAYOUT_DIR, REPO_ROOT, config_hash, load_config, make_grid
from forest.worldgen.geometry import rect_sdf, sample_surface
from forest.worldgen.placement import build_placements, load_context, placement_config_hash
from forest.worldgen.zones import build_zones, clearing_norm

LAYOUT = DEFAULT_LAYOUT_DIR
PLACEMENTS = LAYOUT / "placements.json"
ASSETS = REPO_ROOT / "forest" / "assets"
CATALOG = ASSETS / "obstacle_catalog.json"
FROZEN_TREES_SHA256 = "344c36274e4df5609cadf5c0dd89e49ab03eaa27a5b7822cce72f968220725ca"
FROZEN_TREE_CONFIG = "811f5e40ebd47b74"
SLUGS = ["rock_moss_set_01", "rock_moss_set_02", "boulder_01", "dead_tree_trunk", "dead_tree_trunk_02", "tree_stump_01", "tree_stump_02"]
NAME_RE = re.compile(r"^(ROCK|LOG|STUMP)_([a-z]+)_v(\d{2})_(\d{4})$")
SEMANTIC = {"rock": 30, "log": 31, "stump": 32}

pytestmark = pytest.mark.skipif(not (PLACEMENTS.exists() and CATALOG.exists()), reason="run the obstacle pipeline")


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def doc():
    return json.loads(PLACEMENTS.read_text())


@pytest.fixture(scope="module")
def obs(doc):
    return doc["obstacles"]


@pytest.fixture(scope="module")
def cat():
    return json.loads(CATALOG.read_text())


@pytest.fixture(scope="module")
def ctx(cfg):
    return load_context(cfg, LAYOUT)


def _R(q):
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _pose(o, P):
    return (_R(o["rotation_quat_wxyz"]) @ (o["scale"] * np.asarray(P, dtype=np.float64)).T).T + np.asarray(o["location"])


def _seg_dist(P, line):
    A, B = line[:-1], line[1:]
    AB = B - A
    t = np.clip(((P[:, None] - A[None]) * AB[None]).sum(-1) / np.maximum((AB**2).sum(1), 1e-12)[None], 0, 1)
    return np.sqrt(((P[:, None] - (A[None] + t[..., None] * AB[None])) ** 2).sum(-1)).min(1)


def _poly_dist(P, poly):
    """Signed distance from points to a polygon (negative inside)."""
    A, B = poly, np.roll(poly, -1, axis=0)
    AB = B - A
    t = np.clip(((P[:, None] - A[None]) * AB[None]).sum(-1) / np.maximum((AB**2).sum(1), 1e-12)[None], 0, 1)
    d = np.sqrt(((P[:, None] - (A[None] + t[..., None] * AB[None])) ** 2).sum(-1)).min(1)
    x, y = P[:, :1], P[:, 1:2]
    x0, y0, x1, y1 = A[None, :, 0], A[None, :, 1], B[None, :, 0], B[None, :, 1]
    inside = ((((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / np.where(y1 == y0, 1e-12, y1 - y0) + x0)).sum(1) % 2) == 1
    return np.where(inside, -d, d)


# --------------------------------------------------------------------------- provenance


def test_pinned_sources_and_licenses():
    src = tomllib.loads((ASSETS / "asset_sources.toml").read_text())
    pins = {a["slug"]: a for a in src["assets"] if a.get("group") == "obstacles"}
    assert sorted(pins) == sorted(SLUGS), "placement pins changed (no substitutions without documentation)"
    lic = (ASSETS / "LICENSES.md").read_text()
    checks = json.loads((ASSETS / "asset_checksums.json").read_text())
    for s, a in pins.items():
        assert a["source"] == "poly_haven" and a["license"] == "CC0" and a["type"] == "model" and a["resolution"] == "2k"
        rec = checks[f"poly_haven/{s}"]
        assert rec["author"] == a["author"] and rec["group"] == "obstacles"
        assert f"{s}_2k.blend" in rec["files"] and sum(k.startswith("textures/") for k in rec["files"]) == 3
        assert s in lic and a["author"].split(" (")[0] in lic


# --------------------------------------------------------------------------- trees unchanged + determinism


def test_trees_are_unchanged(cfg, doc):
    blob = json.dumps(doc["trees"], sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(blob).hexdigest() == FROZEN_TREES_SHA256, "the approved 482-tree distribution changed"
    assert doc["placement_config_hash"] == placement_config_hash(cfg) == FROZEN_TREE_CONFIG
    assert config_hash(cfg) == "ef5dad116a9f0ebf"


def test_obstacle_stream_changes_obstacles_only(cfg, doc):
    other = json.loads(json.dumps(cfg))
    other["obstacles"]["seed_stream"] += 1
    alt = build_placements(other, LAYOUT, routes=False)
    assert alt["trees"] == doc["trees"]
    a = {tuple(o["location"][:2]) for o in doc["obstacles"]}
    b = {tuple(o["location"][:2]) for o in alt["obstacles"]}
    assert len(a & b) < 0.1 * len(a)


# --------------------------------------------------------------------------- counts, names, ecology


def test_counts_names_metadata(doc, obs, cat):
    s = doc["obstacle_summary"]
    assert s["counts"] == {"rock": 60, "log": 14, "stump": 9, "total": 83}
    assert s["rock_clusters"] == 10 and s["rock_roles"]["anchor"] == 10
    ids = set()
    for o in obs:
        m = NAME_RE.match(o["name"])
        assert m and m.group(1) == o["class"].upper() and m.group(2) == o["family"]
        assert o["variant"].endswith(f"_v{m.group(3)}") and o["collection"] == cat["variants"][o["variant"]]["collection"]
        assert o["sf_id"] == o["name"] and o["sf_class"] == o["class"] and o["sf_semantic_id"] == SEMANTIC[o["class"]]
        ids.add(o["sf_instance_id"])
    tree_ids = {t["sf_instance_id"] for t in doc["trees"]}
    assert len(ids) == len(obs) and not (ids & tree_ids)


def test_rocks_on_supported_terrain_in_clusters(cfg, ctx, obs):
    g = make_grid(cfg)
    rocks = [o for o in obs if o["class"] == "rock"]

    def slope(P):
        e = 0.75
        dx = (sample_surface(ctx.H, g, P[:, 0] + e, P[:, 1]) - sample_surface(ctx.H, g, P[:, 0] - e, P[:, 1])) / (2 * e)
        dy = (sample_surface(ctx.H, g, P[:, 0], P[:, 1] + e) - sample_surface(ctx.H, g, P[:, 0], P[:, 1] - e)) / (2 * e)
        return np.degrees(np.arctan(np.hypot(dx, dy)))

    R = np.array([o["location"][:2] for o in rocks])
    rng = np.random.default_rng(0)
    Q = rng.uniform(-48, 48, (4000, 2))
    assert np.median(slope(R)) > np.median(slope(Q)), "rocks should favour supported (sloping) terrain"
    by = {}
    for o in rocks:
        if o["cluster"] is not None:
            by.setdefault(o["cluster"], []).append(np.array(o["location"][:2]))
    for c, P in by.items():
        P = np.array(P)
        assert len(P) >= 2 and np.max(np.hypot(*(P - P.mean(0)).T)) < 6.0, f"cluster {c} is not compact"
    heights = [o["height_m"] for o in rocks]
    assert max(heights) / min(heights) > 3.0, "varied rock sizes"


def test_logs_lie_on_the_ground_along_contours(ctx, obs):
    logs = [o for o in obs if o["class"] == "log"]
    assert 0.3 <= sum(o["associated_tree"] is not None for o in logs) / len(logs) <= 0.5
    for o in logs:
        assert o["axis_slope_deg"] <= 12.0 and o["cross_slope_deg"] <= 15.0
        ax = _R(o["rotation_quat_wxyz"])[:, 0]
        assert abs(math.degrees(math.asin(abs(ax[2]))) - o["axis_slope_deg"]) < 0.01


def test_stumps_sparse_vertical_inside_stands(obs):
    stumps = [o for o in obs if o["class"] == "stump"]
    P = np.array([o["location"][:2] for o in stumps])
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    np.fill_diagonal(D, np.inf)
    assert D.min() >= 7.0
    for o in stumps:
        assert _R(o["rotation_quat_wxyz"])[2, 2] > 0.99999 and o["terrain_slope_deg"] <= 10.0


# --------------------------------------------------------------------------- exclusions


def test_exclusion_zones_and_clearances(cfg, ctx, doc, obs):
    zones = build_zones(cfg)
    cl = cfg["obstacles"]["clearances"]
    tj = json.loads((LAYOUT / "trails.json").read_text())["trails"]
    half = cfg["world"]["size_m"] / 2
    worst = {"trail": np.inf, "tree": np.inf, "obstacle": np.inf}
    trees = doc["trees"]
    TP = np.array([t["location"][:2] for t in trees])
    TR = np.array([t["footprint_r_m"] for t in trees])
    for o in obs:
        F = np.asarray(o["footprint_xy"])
        assert np.all(np.abs(F) <= half - cfg["obstacles"]["boundary_margin_m"] + 1e-6)
        for tr in tj:
            worst["trail"] = min(worst["trail"], float((_seg_dist(F, np.asarray(tr["points"])) - tr["width_m"] / 2).min()))
        assert np.all(clearing_norm(F[:, 0], F[:, 1], zones.clearing) > 1.0), f"{o['name']} in the home clearing"
        for g in zones.glades:
            assert np.all(np.hypot(*(F - g["center"]).T) >= g["radius_m"] + cl["glade_edge_m"]), f"{o['name']} in {g['name']}"
        assert len(zones.litter) == 8
        for z in zones.litter:
            assert _poly_dist(np.asarray([z["center"]]), F)[0] >= z["radius_m"] + cl["litter_zone_edge_m"] - 1e-6, f"{o['name']} in {z['name']}"
        pad = ctx.cabin.pad
        assert np.all(rect_sdf(F[:, 0], F[:, 1], pad.xmin, pad.xmax, pad.ymin, pad.ymax, ctx.cabin.pad_corner_radius) >= cl["pad_edge_m"])
        for r in ctx.cabin.footprints:  # cabin, annex, porch, steps, ramp
            assert np.all(rect_sdf(F[:, 0], F[:, 1], r.xmin, r.xmax, r.ymin, r.ymax) > cl["pad_edge_m"])
        d = _poly_dist(TP, F) - TR
        if o["class"] == "log" and o["associated_tree"]:
            k = next(i for i, t in enumerate(trees) if t["name"] == o["associated_tree"])
            assert d[k] >= cl["tree_gap_associated_m"] - 1e-6
            d = np.delete(d, k)
        worst["tree"] = min(worst["tree"], float(d.min()))
    for i, a in enumerate(obs):
        Fa = np.asarray(a["footprint_xy"])
        for b in obs[i + 1 :]:
            Fb = np.asarray(b["footprint_xy"])
            if np.hypot(*(Fa.mean(0) - Fb.mean(0))) > 12:
                continue
            gap = min(_poly_dist(Fa, Fb).min(), _poly_dist(Fb, Fa).min())
            same = a["class"] == b["class"] == "rock" and a["cluster"] is not None and a["cluster"] == b["cluster"]
            assert gap >= (cl["cluster_gap_m"] if same else cl["obstacle_gap_m"]) - 1e-6, f"{a['name']} / {b['name']} gap {gap:.3f}"
            if not same:
                worst["obstacle"] = min(worst["obstacle"], float(gap))
    assert worst["trail"] >= cl["trail_edge_m"] - 1e-6, worst
    assert worst["tree"] >= cl["tree_gap_m"] - 1e-6, worst


# --------------------------------------------------------------------------- transforms, contact, proxies


def test_transforms_and_proxies_match_catalog(obs, cat):
    for o in obs:
        v = cat["variants"][o["variant"]]
        q = np.asarray(o["rotation_quat_wxyz"])
        assert abs(np.linalg.norm(q) - 1) < 1e-5
        assert np.allclose(_pose(o, np.c_[np.asarray(v["footprint_xy_local"]), np.zeros(len(v["footprint_xy_local"]))])[:, :2],
                           o["footprint_xy"], atol=2e-4)
        geoms = o["sf_physics"]["geoms_world"]
        p = v["proxy"]
        if p["type"] == "mesh_convex_hull":
            assert len(geoms) == 1 and geoms[0]["type"] == "mesh" and 4 <= len(p["vertices_local"]) <= 128
            assert np.allclose(_pose(o, p["vertices_local"]), geoms[0]["vertices_world"], atol=2e-5)
        else:
            assert len(geoms) == len(p["geoms"])
            for gl, gw in zip(p["geoms"], geoms):
                assert np.allclose(_pose(o, np.asarray(gl["fromto"]).reshape(2, 3)).reshape(-1), gw["fromto"], atol=2e-5)
                assert abs(gw["radius"] - gl["radius"] * o["scale"]) < 2e-5 and gw["type"] == gl["type"]
        assert (o["sf_physics"]["soft_obstacle"] is not None) == (o["class"] == "stump")


def test_proxy_quality_in_robot_band(cat):
    """Proxies cover the mesh where the robot can hit it (above the step height)."""
    for vid, v in cat["variants"].items():
        pc = v["proxy_check"]
        assert pc["band_inside_fraction_2cm"] >= 0.92, vid
        assert pc["outside_5cm_above_step_fraction"] <= 0.005, vid
        assert pc["outside_5cm_above_step_max_m"] <= 0.10, vid


def test_terrain_contact_no_floating(cfg, ctx, obs, cat):
    g = make_grid(cfg)
    for o in obs:
        v = cat["variants"][o["variant"]]
        C = _pose(o, v["contact_local"])
        gap = C[:, 2] - sample_surface(ctx.H, g, C[:, 0], C[:, 1])
        assert gap.max() <= 1e-6, f"{o['name']} floats {gap.max():.4f} m above the terrain"
        embed = -gap.min()
        full = (v["dimensions_m"]["z_max"] - v["dimensions_m"]["z_min"]) * o["scale"]  # whole scanned rock incl. its buried base
        # rocks resting on slopes bury their uphill outline (measured median 0.24, max 0.50 of the full scanned height);
        # 0.6 is a gross cap, the visible-exposure check below is the real guard against buried rocks
        limit = {"rock": 0.6 * full, "log": 0.15, "stump": 0.25}[o["class"]]
        assert embed <= limit, f"{o['name']} buried {embed:.3f} m"
        top = o["location"][2] + v["dimensions_m"]["z_max"] * o["scale"]
        vis = top - float(sample_surface(ctx.H, g, *o["location"][:2]))
        assert vis >= (0.12 if o["class"] == "rock" else 0.1), f"{o['name']} hidden in the ground ({vis:.3f} m visible)"


def test_proxies_in_mujoco(ctx, doc, obs, tmp_path):
    """Hfield + tree capsules + obstacle proxies compile; vertical rays hit each obstacle's proxy before the terrain;
    no obstacle proxy penetrates a tree collider."""
    mujoco = pytest.importorskip("mujoco")
    from forest.worldgen.mujoco_export import write_hfield_bin

    info = write_hfield_bin(ctx.H, tmp_path / "terrain_hfield.bin")
    half = ctx.grid.half
    assets, geoms = [], []
    for t in doc["trees"]:
        for k, g in enumerate(t["sf_physics"]["geoms_world"]):
            geoms.append(f'<geom name="{t["name"]}_{k}" type="capsule" fromto="{" ".join(map(str, g["fromto"]))}" size="{g["radius"]}"/>')
    for o in obs:
        for k, g in enumerate(o["sf_physics"]["geoms_world"]):
            n = f'{o["name"]}_{k}'
            if g["type"] == "mesh":
                assets.append(f'<mesh name="{n}" vertex="{" ".join(" ".join(map(str, v)) for v in g["vertices_world"])}"/>')
                geoms.append(f'<geom name="{n}" type="mesh" mesh="{n}"/>')
            else:
                geoms.append(f'<geom name="{n}" type="{g["type"]}" fromto="{" ".join(map(str, g["fromto"]))}" size="{g["radius"]}"/>')
    xml = (f'<mujoco><asset><hfield name="terrain" file="terrain_hfield.bin" size="{half} {half} {info["elevation_range"]:.6f} 1.0"/>'
           f'{"".join(assets)}</asset><worldbody><geom name="terrain" type="hfield" hfield="terrain"/>{"".join(geoms)}</worldbody></mujoco>')
    (tmp_path / "w.xml").write_text(xml)
    m = mujoco.MjModel.from_xml_path(str(tmp_path / "w.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    n_obs = sum(len(o["sf_physics"]["geoms_world"]) for o in obs)
    assert m.ngeom == 1 + n_obs + sum(len(t["sf_physics"]["geoms_world"]) for t in doc["trees"])
    gid = np.zeros(1, dtype=np.int32)
    for o in obs:
        g = o["sf_physics"]["geoms_world"][0]
        if g["type"] == "mesh":
            W = np.asarray(g["vertices_world"])
            top = W[np.argmax(W[:, 2])]
            p = np.array([top[0], top[1], top[2] + 2.0])
        else:
            f = np.asarray(g["fromto"]).reshape(2, 3)
            c = f.mean(0)
            p = np.array([c[0], c[1], f[:, 2].max() + g["radius"] + 2.0])
        mujoco.mj_ray(m, d, p, np.array([0, 0, -1.0]), None, 1, -1, gid)
        assert m.geom(int(gid[0])).name.startswith(o["name"]), f"ray above {o['name']} hit {m.geom(int(gid[0])).name}"
    # penetration: every obstacle proxy vs every tree collider within 6 m
    names = [m.geom(i).name for i in range(m.ngeom)]
    tree_geoms = [i for i, n in enumerate(names) if n.startswith("TREE_")]
    ft = np.zeros(6)
    worst = np.inf
    for i, n in enumerate(names):
        if not n.startswith(("ROCK_", "LOG_", "STUMP_")):
            continue
        for j in tree_geoms:
            if np.hypot(*(d.geom_xpos[i][:2] - d.geom_xpos[j][:2])) < 6.0:
                worst = min(worst, mujoco.mj_geomDistance(m, d, i, j, 2.0, ft))
    assert worst >= 0.0, f"an obstacle proxy penetrates a tree collider ({worst:.3f} m)"


# --------------------------------------------------------------------------- routes + Blender


def test_routes_with_obstacles(doc):
    r = doc["routes"]
    assert r["all_pass"]
    for mode in ("trunks", "trunks_and_soft_foliage", "trees_and_obstacles", "trees_obstacles_and_soft"):
        x = r[mode]
        assert sum(s["reachable"] for s in x["sources"]) == len(x["sources"]) == 16, mode
        assert all(x["loop_around_cabin"].values()) and x["trail_core_free_fraction"] == 1.0
        assert x["max_path_ratio_vs_no_trees"] <= 1.25
    for mode in ("trees_and_obstacles", "trees_obstacles_and_soft"):
        assert r[mode]["obstacle_blocked_nodes"] > 0
        assert r[mode]["isolated_free_m2"] <= 1.0, "an obstacle created an enclosed, unreachable pocket"


# --------------------------------------------------------------------------- placement final visibility refinement


def test_relocated_objects_visible_and_within_rules(cfg, ctx, doc, obs):
    from forest.worldgen.obstacles import View, _sample_points, line_of_sight, load_obstacle_catalog

    vr = cfg["obstacles"]["visibility_refinement"]
    views = {v["name"]: (View(v, vr), v) for v in vr["views"]}
    cat = load_obstacle_catalog()
    moved = [o for o in obs if o.get("relocation")]
    for o in moved:
        view, vdef = views[o["relocation"]["view"]]
        band = vdef.get("edge_band_m", vr["edge_band_m"])
        te = o["relocation"]["trail_edge_m"]
        assert cfg["obstacles"]["clearances"]["trail_edge_m"] <= band[0] <= te <= band[1]
        v = cat["variants"][o["variant"]]
        pose = {"R": _R(o["rotation_quat_wxyz"]), "scale": o["scale"], "location": o["location"]}
        S = _sample_points(v, pose)
        assert view.in_frame(S).all(), f"{o['name']} not inside the {view.name} frame"
        others = [x for x in obs if x is not o]
        vis = np.mean([line_of_sight(ctx, view.eye, p, doc["trees"], others) for p in S])
        assert vis >= vr["min_visible"], f"{o['name']} visible fraction {vis:.2f}"
        lo, hi = vr["distance_m"]
        assert lo <= o["relocation"]["camera_distance_m"] <= hi
    P = np.array([o["location"][:2] for o in moved])
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    np.fill_diagonal(D, np.inf)
    assert D.min() >= vr["min_spacing_m"]
    assert sum(o["relocation"]["view"] == "trail_a" for o in moved) >= 3
