"""Procedural forest population: determinism, geometry, clearances, asset references, colliders, routes.

Checks run on the saved forest/exports/layout/placements.json and are recomputed independently where
practical (trail distances, ground heights, collider transforms, MuJoCo ray casts). Blender results are read from
forest/exports/validation/forest_forest_report.json and skipped if build_forest.py has not been run.
"""

from __future__ import annotations

import json
import math
import re

import numpy as np
import pytest

from forest.worldgen.config import DEFAULT_LAYOUT_DIR, REPO_ROOT, config_hash, load_config, make_grid
from forest.worldgen.geometry import rect_sdf, sample_surface
from forest.worldgen.io import dump_json, heightfield_hash, sha256_file
from forest.worldgen.placement import build_placements, hill_norm, load_context, placement_config_hash, pose_quaternion
from forest.worldgen.zones import build_zones, clearing_norm

LAYOUT = DEFAULT_LAYOUT_DIR
PLACEMENTS = LAYOUT / "placements.json"
CATALOG = REPO_ROOT / "forest" / "assets" / "asset_catalog.json"
CANONICAL_HF = "503da326883e920b"
CANONICAL_LAYOUT_CFG = "ef5dad116a9f0ebf"
NAME_RE = re.compile(r"^TREE_(birch|beech|spruce)_v(\d{2})_(\d{4})$")
SEMANTIC = {"birch": 20, "beech": 21, "spruce": 22}

pytestmark = pytest.mark.skipif(not PLACEMENTS.exists(), reason="run scripts/generate_placements.py")


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def doc():
    return json.loads(PLACEMENTS.read_text())


@pytest.fixture(scope="module")
def trees(doc):
    return doc["trees"]


@pytest.fixture(scope="module")
def ctx(cfg):
    return load_context(cfg, LAYOUT)


@pytest.fixture(scope="module")
def catalog():
    return json.loads(CATALOG.read_text())


def _quat_matrix(q):
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _seg_dist(P, line):
    A, B = line[:-1], line[1:]
    AB = B - A
    t = np.clip(((P[:, None] - A[None]) * AB[None]).sum(-1) / np.maximum((AB**2).sum(1), 1e-12)[None], 0, 1)
    Q = A[None] + t[..., None] * AB[None]
    return np.sqrt(((P[:, None] - Q) ** 2).sum(-1)).min(1)


# --------------------------------------------------------------------------- preservation + determinism


def test_layout_and_terrain_preserved(cfg, doc):
    manifest = json.loads((LAYOUT / "layout_manifest.json").read_text())
    assert config_hash(cfg) == manifest["config_hash"] == CANONICAL_LAYOUT_CFG, "placement config leaked into the layout hash"
    assert manifest["heightfield_sha16"] == doc["heightfield_sha16"] == CANONICAL_HF
    for rel, sha in manifest["files"].items():  # every stage-1 file is byte-identical to its manifest entry
        assert sha256_file(LAYOUT / rel) == sha, f"layout file changed: {rel}"
    assert heightfield_hash(np.load(LAYOUT / "heightfield.npy")) == CANONICAL_HF


def test_placement_config_is_separate_from_layout_hash(cfg):
    tweaked = json.loads(json.dumps(cfg))
    tweaked["placement"]["canopy"]["target_per_ha"] = 400
    assert config_hash(tweaked) == config_hash(cfg)
    assert placement_config_hash(tweaked) != placement_config_hash(cfg)


def test_placements_regenerate_byte_identical(cfg, doc, tmp_path):
    """Seed 20261121: an in-process regeneration reproduces the saved placements.json byte for byte."""
    assert doc["seed"] == 20261121 == cfg["world"]["seed"]
    assert doc["placement_config_hash"] == placement_config_hash(cfg)
    out = dump_json(build_placements(cfg, LAYOUT), tmp_path / "placements.json")
    assert out.read_bytes() == PLACEMENTS.read_bytes()


def test_different_stream_gives_different_forest(cfg, trees):
    other = json.loads(json.dumps(cfg))
    other["placement"]["seed_stream"] = cfg["placement"]["seed_stream"] + 1
    alt = build_placements(other, LAYOUT, routes=False)["trees"]
    a = {tuple(t["location"][:2]) for t in trees}
    b = {tuple(t["location"][:2]) for t in alt}
    assert len(a & b) < 0.05 * len(a)


# --------------------------------------------------------------------------- counts, density, ecology


def test_counts_and_densities(doc, trees):
    s = doc["summary"]
    assert s["counts"]["total"] == len(trees)
    can = s["layers"]["canopy"]
    yng = s["layers"]["young"]
    assert 400 <= can["density_per_ha_forested"] <= 500  # plan §1: about 400-500 canopy trees / ha
    assert 200 <= yng["density_per_ha_forested"] <= 300  # about 250 young trees / ha
    assert can["count"] == sum(t["layer"] == "canopy" for t in trees)


def test_all_thirteen_variants_used_in_their_layer(trees, catalog):
    used = {t["variant"] for t in trees}
    assert used == set(catalog["variants"])
    for t in trees:
        assert (t["layer"] == "young") == (catalog["variants"][t["variant"]]["age_class"] == "young")


def test_species_zoning(ctx, trees):
    can = [t for t in trees if t["layer"] == "canopy"]
    P = np.array([t["location"][:2] for t in can])
    hn = hill_norm(ctx, P)
    sp = np.array([t["species"] for t in can])
    core, low = hn < 0.6, hn > 1.0
    assert (sp[core] == "spruce").mean() >= 0.7, "conifer stands on the hills"
    assert (sp[low] == "spruce").mean() <= 0.15, "deciduous lowland"
    edge = np.array([t["site"]["opening_edge_m"] for t in can])
    assert np.median(edge[sp == "birch"]) < np.median(edge[sp == "beech"]), "birch on trail / clearing rims, beech inside"
    for s in ("birch", "beech", "spruce"):
        assert 0.12 <= (sp == s).mean() <= 0.6, f"{s} share {(sp == s).mean():.2f}"


def test_clumping_is_not_a_lattice(doc):
    ce = doc["summary"]["spacing"]["clark_evans_canopy"]
    assert 0.9 <= ce <= 1.5  # hard-core (2.2 m) + fBm clumping: between random and regular, as in natural stands


# --------------------------------------------------------------------------- geometry + clearances


def test_trunk_spacing(trees):
    P = np.array([t["location"][:2] for t in trees])
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    np.fill_diagonal(D, np.inf)
    assert D.min() >= 2.2 - 1e-6
    for i, t in enumerate(trees):  # species pair spacing (beech needs more room)
        if t["species"] == "beech" and t["layer"] == "canopy":
            others = [j for j, u in enumerate(trees) if u["layer"] == "canopy" and j != i]
            assert D[i, others].min() >= 3.4 - 1e-6


def _footprint_points(t, band=1.5):
    """Collider axis samples within band m above the trunk origin, with their radii (world frame)."""
    pts, rad = [], []
    z0 = t["location"][2]
    for g in t["sf_physics"]["geoms_world"]:
        f = np.asarray(g["fromto"]).reshape(2, 3)
        for u in np.linspace(0, 1, 12):
            p = f[0] + u * (f[1] - f[0])
            if p[2] - z0 <= band:
                pts.append(p[:2])
                rad.append(g["radius"])
    return np.array(pts), np.array(rad)


def test_trail_clearance_from_colliders(cfg, trees):
    tj = json.loads((LAYOUT / "trails.json").read_text())["trails"]
    worst = np.inf
    for t in trees:
        P, R = _footprint_points(t)
        for tr in tj:
            d = _seg_dist(P, np.asarray(tr["points"])) - tr["width_m"] / 2 - R
            worst = min(worst, float(d.min()))
    assert worst >= cfg["placement"]["clearances"]["trail_edge_m"] - 1e-3, f"trunk collider {worst:.3f} m from a trail edge"


def test_zone_exclusions(cfg, ctx, trees):
    zones = build_zones(cfg)
    half = cfg["world"]["size_m"] / 2
    P = np.array([t["location"][:2] for t in trees])
    R = np.array([t["footprint_r_m"] for t in trees])
    assert np.all(clearing_norm(P[:, 0], P[:, 1], zones.clearing) > 1.0), "tree in the home clearing"
    for g in zones.glades:
        assert np.all(np.hypot(*(P - g["center"]).T) - R >= g["radius_m"]), f"tree in {g['name']}"
    for z in zones.litter:
        assert np.all(np.hypot(*(P - z["center"]).T) - R >= z["radius_m"]), f"tree in {z['name']}"
    pad = ctx.cabin.pad
    assert np.all(rect_sdf(P[:, 0], P[:, 1], pad.xmin, pad.xmax, pad.ymin, pad.ymax, ctx.cabin.pad_corner_radius) - R >= 2.0)
    for r in ctx.cabin.footprints:
        assert np.all(rect_sdf(P[:, 0], P[:, 1], r.xmin, r.xmax, r.ymin, r.ymax) > 2.0), f"tree on the cabin {r.name}"
    assert np.all(np.abs(P) <= half - cfg["placement"]["boundary_margin_m"])
    for t in trees:  # every collider stays inside the heightfield footprint
        f = np.asarray([g["fromto"] for g in t["sf_physics"]["geoms_world"]]).reshape(-1, 3)
        assert np.all(np.abs(f[:, :2]) < half)


def test_ground_alignment_and_no_floating_trunks(cfg, ctx, trees):
    g = make_grid(cfg)
    H = ctx.H
    worst_gap = np.inf
    for t in trees:
        x, y, z = t["location"]
        assert abs(float(sample_surface(H, g, x, y)) - z) <= 1e-6, f"{t['name']} not on the terrain"
        base = t["sf_physics"]["geoms_world"][0]
        assert base["role"] == "trunk_base"
        f = np.asarray(base["fromto"]).reshape(2, 3)
        bottom = f[0] if f[0][2] < f[1][2] else f[1]
        ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ring = np.stack([bottom[0] + base["radius"] * np.cos(ang), bottom[1] + base["radius"] * np.sin(ang)], 1)
        ground = sample_surface(H, g, ring[:, 0], ring[:, 1])
        worst_gap = min(worst_gap, float((ground - bottom[2]).min()))
    assert worst_gap >= 0.0, f"a trunk base sits {worst_gap:.3f} m above the terrain on one side (floating)"


def test_pose_variation_within_asset_contract(trees):
    for t in trees:
        assert 0.85 <= t["scale"] <= 1.15
        assert 0.0 <= t["tilt_deg"] <= 3.0
        q = np.asarray(t["rotation_quat_wxyz"])
        assert abs(np.linalg.norm(q) - 1.0) < 1e-6
        ref = pose_quaternion(t["yaw_deg"], t["tilt_deg"], t["tilt_azimuth_deg"])
        assert np.allclose(q, ref, atol=6e-7)
        up = _quat_matrix(q)[:, 2]
        assert math.degrees(math.acos(min(1.0, up[2]))) <= t["tilt_deg"] + 1e-4
    yaws = np.array([t["yaw_deg"] for t in trees])
    assert yaws.min() < 20 and yaws.max() > 340


# --------------------------------------------------------------------------- assets + colliders


def test_asset_references(doc, trees, catalog):
    ids = set()
    for k, t in enumerate(trees, start=1):
        m = NAME_RE.match(t["name"])
        assert m, t["name"]
        assert m.group(1) == t["species"] and f"{t['species']}_v{m.group(2)}" == t["variant"]
        assert int(m.group(3)) == t["sf_instance_id"] == k
        assert t["sf_id"] == t["name"] and t["sf_class"] == "tree"
        assert t["sf_semantic_id"] == SEMANTIC[t["species"]] == catalog["variants"][t["variant"]]["sf_semantic_id"]
        cv = catalog["variants"][t["variant"]]
        assert t["lod_collections"] == [cv["lods"][f"LOD{k}"]["collection"] for k in range(4)]
        assert all(c.startswith(f"SRC_TREE_{t['variant']}_LOD") for c in t["lod_collections"])  # never the parent
        ids.add(t["sf_id"])
    assert len(ids) == len(trees)
    for v, rec in doc["tree_variants"].items():
        assert rec["skeleton_sha256"] == catalog["variants"][v]["skeleton_sha256"], "tree library asset changed after placement"


def test_world_colliders_are_catalog_capsules_under_the_pose(trees, catalog):
    for t in trees:
        cols = catalog["variants"][t["variant"]]["colliders"]
        geoms = t["sf_physics"]["geoms_world"]
        assert len(geoms) == len(cols)
        R = _quat_matrix(t["rotation_quat_wxyz"])
        for c, g in zip(cols, geoms):
            f = np.asarray(c["fromto"]).reshape(2, 3)
            w = (R @ (t["scale"] * f.T)).T + np.asarray(t["location"])
            assert np.allclose(w.reshape(-1), g["fromto"], atol=2e-5)
            assert abs(g["radius"] - c["radius"] * t["scale"]) < 2e-5
            assert g["role"] == c["role"] and g["type"] == "capsule"
        soft = t["sf_physics"]["soft_obstacle"]
        assert (soft is not None) == (t["variant"] == "spruce_v11")


def test_colliders_in_mujoco(ctx, trees, tmp_path):
    """Terrain hfield + every tree capsule compiles; horizontal rays hit each sampled trunk at its collider surface."""
    mujoco = pytest.importorskip("mujoco")
    from forest.worldgen.mujoco_export import write_hfield_bin

    info = write_hfield_bin(ctx.H, tmp_path / "terrain_hfield.bin")
    half = ctx.grid.half
    geoms = []
    for i, t in enumerate(trees):
        for k, g in enumerate(t["sf_physics"]["geoms_world"]):
            ft = " ".join(f"{v:.5f}" for v in g["fromto"])
            geoms.append(f'<geom name="{t["name"]}_{k}" type="capsule" fromto="{ft}" size="{g["radius"]:.5f}"/>')
    xml = f"""<mujoco><asset><hfield name="terrain" file="terrain_hfield.bin" size="{half} {half} {info['elevation_range']:.6f} 1.0"/></asset>
<worldbody><geom name="terrain" type="hfield" hfield="terrain"/>{''.join(geoms)}</worldbody></mujoco>"""
    (tmp_path / "forest.xml").write_text(xml)
    m = mujoco.MjModel.from_xml_path(str(tmp_path / "forest.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert m.ngeom == 1 + sum(len(t["sf_physics"]["geoms_world"]) for t in trees)
    rng = np.random.default_rng(3)
    gid = np.zeros(1, dtype=np.int32)
    for i in rng.choice(len(trees), 40, replace=False):
        t = trees[i]
        x, y, z = t["location"]
        g = t["sf_physics"]["geoms_world"]
        h = z + 0.5  # robot-height ray toward the trunk axis at 0.5 m above ground
        axis = next(np.asarray(c["fromto"]).reshape(2, 3) for c in g if min(c["fromto"][2], c["fromto"][5]) <= h <= max(c["fromto"][2], c["fromto"][5]))
        u = (h - axis[0, 2]) / (axis[1, 2] - axis[0, 2])
        c = axis[0] + u * (axis[1] - axis[0])
        start = np.array([c[0] + 1.0, c[1], h])
        dist = mujoco.mj_ray(m, d, start, np.array([-1.0, 0.0, 0.0]), None, 1, -1, gid)
        assert m.geom(int(gid[0])).name.startswith(t["name"]), f"ray hit {m.geom(int(gid[0])).name}, expected {t['name']}"
        r = max(c_["radius"] for c_ in g if min(c_["fromto"][2], c_["fromto"][5]) - c_["radius"] <= h <= max(c_["fromto"][2], c_["fromto"][5]) + c_["radius"])
        assert 1.0 - r - 0.02 <= dist <= 1.0 + 1e-6


# --------------------------------------------------------------------------- routes


def test_route_traversability_with_trunks(doc):
    r = doc["routes"]
    assert r["all_pass"]
    for mode in ("trunks", "trunks_and_soft_foliage"):
        m = r[mode]
        assert all(s["reachable"] for s in m["sources"]), [s["source"] for s in m["sources"] if not s["reachable"]]
        assert all(m["loop_around_cabin"].values())
        assert m["trail_core_free_fraction"] == 1.0
        assert m["tree_blocked_nodes"] > 0
        assert m["max_path_ratio_vs_no_trees"] <= 1.25
    srcs = {s["source"] for s in r["trunks"]["sources"]}
    assert sum(s.startswith("litter:") for s in srcs) == 8 and sum(s.startswith("exit:") for s in srcs) >= 4


# --------------------------------------------------------------------------- Blender + render settings


