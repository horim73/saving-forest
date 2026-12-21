"""Deterministic visual-only vegetation placement: preservation, determinism, identities, tiers, exclusions,
ecology, soft obstacles, ground contact, budgets and the 16 routes in all five modes."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from forest.worldgen.config import DEFAULT_LAYOUT_DIR, load_config, make_grid
from forest.worldgen.geometry import rect_sdf, sample_surface
from forest.worldgen.vegetation import LAYER_CODES, VEG_DIR, generate_vegetation

MANIFEST = VEG_DIR / "vegetation_manifest.json"
pytestmark = pytest.mark.skipif(not MANIFEST.exists(), reason="run scripts/generate_vegetation.py")


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def man():
    return json.loads(MANIFEST.read_text())


@pytest.fixture(scope="module")
def L(man):
    out = {}
    for layer in LAYER_CODES:
        d = {k: np.load(VEG_DIR / f"{layer}_{k}.npy") for k in ("ids", "pos", "quat", "scale", "variant", "tier", "tint")}
        tab = man["variants"][layer]
        d["h"] = np.array([tab[v]["height"] for v in d["variant"]]) * d["scale"]
        d["r"] = np.array([tab[v]["radius"] for v in d["variant"]]) * d["scale"]
        out[layer] = d
    return out


@pytest.fixture(scope="module")
def doc():
    return json.loads((DEFAULT_LAYOUT_DIR / "placements.json").read_text())


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _seg_dist(P, line):
    out = np.full(len(P), np.inf)
    A, B = line[:-1], line[1:]
    for k in range(0, len(P), 4000):
        Q = P[k : k + 4000]
        AB = B - A
        t = np.clip(((Q[:, None] - A[None]) * AB[None]).sum(-1) / np.maximum((AB**2).sum(1), 1e-12)[None], 0, 1)
        out[k : k + 4000] = np.sqrt(((Q[:, None] - (A[None] + t[..., None] * AB[None])) ** 2).sum(-1)).min(1)
    return out


def _trail_edge_exact(P, trails, yard=False):
    best = np.full(len(P), np.inf)
    for t in trails:
        if (t["class"] == "yard") != yard and yard:
            continue
        best = np.minimum(best, _seg_dist(P, np.asarray(t["points"])) - t["width_m"] / 2)
    return best


# --------------------------------------------------------------------------- preservation + determinism


def test_regeneration_byte_identical(cfg, man, tmp_path):
    r = generate_vegetation(cfg, DEFAULT_LAYOUT_DIR, tmp_path)
    assert r["manifest"]["files"] == man["files"]
    for name, sha in man["files"].items():
        assert _sha(VEG_DIR / name) == sha, name


def test_stable_identities_and_tiers(man, L):
    for layer, d in L.items():
        ids = d["ids"]
        assert len(np.unique(ids)) == len(ids)
        assert np.all(ids[1:] > ids[:-1]), f"{layer}: canonical order = ascending stable id (uint64 compare)"
        assert np.all((ids >> np.uint64(56)) == LAYER_CODES[layer])
        n = len(ids)
        assert all(len(d[k]) == n for k in ("pos", "quat", "scale", "variant", "tier", "tint"))
        tiers = man["layers"][layer]["tiers"]
        th = load_config()["vegetation"]["tiers"]
        assert th["interactive"][layer] <= th["preview"][layer] <= 1.0
        assert tiers["interactive"] == int((d["tier"] < th["interactive"][layer]).sum())
        assert tiers["interactive"] <= tiers["preview"] <= tiers["cinematic"] == n
    assert man["totals"]["cinematic"] <= 1_000_000 and man["totals"]["interactive"] <= 150_000


# --------------------------------------------------------------------------- pose + contact


def test_ground_contact_and_pose(cfg, L):
    g = make_grid(cfg)
    H = np.load(DEFAULT_LAYOUT_DIR / "heightfield.npy")
    for layer, d in L.items():
        P = d["pos"].astype(np.float64)
        assert np.all(np.abs(P[:, 2] - sample_surface(H, g, P[:, 0], P[:, 1])) <= 1e-3), layer
        assert np.allclose(np.linalg.norm(d["quat"], axis=1), 1.0, atol=1e-5)
        up = 1 - 2 * (d["quat"][:, 1] ** 2 + d["quat"][:, 2] ** 2)  # z of the rotated +Z axis
        assert np.all(up > np.cos(np.radians(25))), f"{layer}: plant tilted more than 25 deg"
        assert np.all(np.abs(P[:, :2]) <= 50.0)


# --------------------------------------------------------------------------- exclusions (independent recomputation)


def test_trail_rules(cfg, L, man):
    zc = cfg["vegetation"]["zones"]
    trails = json.loads((DEFAULT_LAYOUT_DIR / "trails.json").read_text())["trails"]
    main = [t for t in trails if t["class"] != "yard"]
    yard = [t for t in trails if t["class"] == "yard"]
    for layer, d in L.items():
        if not len(d["ids"]):
            continue
        P = d["pos"][:, :2].astype(np.float64)
        if layer == "L1_litter":
            P, h = P[::20], d["h"][::20]
        else:
            h = d["h"]
        te = np.minimum(_trail_edge_exact(P, main), _trail_edge_exact(P, yard))
        tol = 0.05  # flat layers use the layout's 0.2 m distance mask (bilinear)
        if layer != "L1_litter":
            inside = te < -tol
            assert np.all(~inside | ((layer == "L4_grass") & (h <= 0.15))), f"{layer}: non-litter plant on a trail tread"
        sh = (te >= tol) & (te < zc["shoulder_m"] - tol)
        assert np.all(h[sh] <= zc["shoulder_max_h_m"] + 1e-6), f"{layer}: plant taller than 0.3 m within 1.2 m of a trail edge"
        if layer in ("L5_fern", "L6_shrub", "L7_sapling"):
            assert te.min() >= zc["shoulder_m"] - tol, f"{layer} within the 1.2 m trail clearance"
        if layer in ("L6_shrub", "L7_sapling"):
            assert te.min() >= zc["no_shrub_m"] - tol
        yd = _trail_edge_exact(P, yard)
        assert not np.any(yd < -tol), f"{layer}: vegetation on the yard tread"


def test_zone_rules(cfg, L, doc):
    from forest.worldgen.cabin_spec import build_cabin_spec
    from forest.worldgen.obstacles import point_poly_dist
    from forest.worldgen.zones import build_zones, clearing_norm

    zc = cfg["vegetation"]["zones"]
    zones = build_zones(cfg)
    cab = build_cabin_spec(cfg)
    TP = np.array([t["location"][:2] for t in doc["trees"]])
    TR = np.array([t["footprint_r_m"] for t in doc["trees"]])
    for layer, d in L.items():
        if not len(d["ids"]):
            continue
        sl = slice(None, None, 15) if layer == "L1_litter" else slice(None)
        P, h, r = d["pos"][sl, :2].astype(np.float64), d["h"][sl], d["r"][sl]
        pad = cab.pad
        assert np.all(rect_sdf(P[:, 0], P[:, 1], pad.xmin, pad.xmax, pad.ymin, pad.ymax, cab.pad_corner_radius) >= zc["pad_margin_m"] - 1e-6)
        dock = np.minimum(np.hypot(*(P - cab.dock).T), np.hypot(*(P - cab.ramp_front).T))
        assert dock.min() >= zc["dock_clear_m"] - 1e-6
        for z in zones.litter:
            inz = np.hypot(*(P - z["center"]).T) < z["radius_m"] + zc["litter_zone_margin_m"]
            if layer not in ("L1_litter", "L3_moss"):
                assert np.all(h[inz] <= zc["litter_zone_max_h_m"] + 1e-6), f"{layer} too tall in {z['name']}"
        cl = clearing_norm(P[:, 0], P[:, 1], zones.clearing) <= 1.0
        assert np.all(h[cl] <= zc["clearing_max_h_m"] + 1e-6)
        if layer in ("L2_debris", "L5_fern", "L6_shrub", "L7_sapling"):
            assert not cl.any()
        # trunks: never inside a trunk collider footprint (tall plants keep their crown radius + gap)
        D = np.min(np.hypot(P[:, None, 0] - TP[None, :, 0], P[:, None, 1] - TP[None, :, 1]) - TR[None], axis=1) if len(P) < 60000 else None
        if D is not None:
            need = zc["tall_tree_gap_m"] + r if layer in ("L6_shrub", "L7_sapling") else (zc["tree_gap_m"] + (r if layer == "L5_fern" else 0))
            assert np.all(D >= need - 1e-6), f"{layer} too close to a trunk"
        og = np.full(len(P), np.inf)
        for o in doc["obstacles"]:
            F = np.asarray(o["footprint_xy"])
            m = (np.abs(P - F.mean(0)) < 8).all(1)
            if m.any():
                og[m] = np.minimum(og[m], point_poly_dist(P[m], F))
        tall_r = r if layer in ("L5_fern", "L6_shrub", "L7_sapling") else 0
        assert np.all(og >= zc["obstacle_gap_m"] + tall_r - 1e-6), f"{layer} inside / against an obstacle"


# --------------------------------------------------------------------------- ecology


def test_species_dependent_ecology(man, L):
    from forest.worldgen.vegetation import VegContext

    vc = VegContext(load_config(), DEFAULT_LAYOUT_DIR)
    tabs = man["variants"]
    lit = L["L1_litter"]
    kinds = np.array([tabs["L1_litter"][v]["kind"] for v in lit["variant"]])
    P = lit["pos"][:, :2]
    ss = vc.sample("share_spruce", P)
    assert ss[kinds == "needle"].mean() > 0.6 and ss[kinds != "needle"].mean() < 0.25, "needle litter under spruce, leaves under broadleaves"
    sbe = vc.sample("share_beech", P)
    sb = vc.sample("share_birch", P)
    assert sbe[kinds == "beech"].mean() > sbe[kinds == "birch"].mean() and sb[kinds == "birch"].mean() > sb[kinds == "beech"].mean()
    light = {k: vc.sample("light", L[k]["pos"][:, :2]).mean() for k in ("L4_grass", "L5_fern")}
    assert light["L4_grass"] > light["L5_fern"] + 0.2, "grass in light, ferns in shade"
    beech_dense = (vc.sample("share_beech", L["L4_grass"]["pos"][:, :2]) > 0.7) & (vc.sample("cover", L["L4_grass"]["pos"][:, :2]) > 0.7)
    assert beech_dense.mean() < 0.05, "deep beech shade is nearly free of grass"
    assert vc.sample("share_spruce", L["L7_sapling"]["pos"][:, :2]).mean() > 0.3
    moss_d = vc.sample("deadwood_dist", L["L3_moss"]["pos"][:, :2])
    assert (moss_d < 1.2).mean() > 0.3, "moss concentrates around deadwood and rocks"
    sh_kinds = [tabs["L6_shrub"][v]["kind"] for v in L["L6_shrub"]["variant"]]
    assert {"hazel", "bramble"} <= set(sh_kinds), "procedural hazel and bramble shrubs are used"


# --------------------------------------------------------------------------- soft obstacles + routes


def test_soft_obstacles(cfg, man, L):
    soft = json.loads((VEG_DIR / "soft_obstacles.json").read_text())
    vcfg = cfg["vegetation"]
    layers = set(vcfg["soft_layers"])

    def lim(k):  # Option B: herbaceous layers use 0.45 m, woody / dense layers keep 0.3 m
        return vcfg["herbaceous_soft_height_m"] if k in vcfg["herbaceous_layers"] else vcfg["soft_height_m"]

    assert vcfg["herbaceous_soft_height_m"] == 0.45 and vcfg["soft_height_m"] == 0.3
    assert {"L2_debris", "L5_fern", "L6_shrub", "L7_sapling", "L4_grass", "L4_forb"} == layers
    expect = sum(int(((d["h"] > lim(k)) & (k in layers)).sum()) for k, d in L.items())
    assert len(soft["discs"]) == expect == man["soft_obstacles"]["count"]
    assert all(dsc[4] in layers and dsc[3] >= lim(dsc[4]) - 1e-4 for dsc in soft["discs"])  # heights stored rounded to 1e-4
    for k in ("L2_debris", "L5_fern"):  # woody / dense plants > 0.3 m stay soft obstacles (not covered by the 0.45 m rule)
        assert all(dsc[3] > 0.3 - 1e-4 for dsc in soft["discs"] if dsc[4] == k)
    assert all(L["L6_shrub"]["h"] > lim("L6_shrub")) and all(L["L7_sapling"]["h"] > lim("L7_sapling")), "every shrub / sapling is a soft obstacle"


def test_routes_all_modes(man):
    r = man["routes"]
    modes = ("trunks", "trunks_and_soft_foliage", "trees_and_obstacles", "trees_obstacles_and_soft", "trees_obstacles_soft_and_vegetation")
    for mode in modes:
        x = r[mode]
        assert sum(s["reachable"] for s in x["sources"]) == len(x["sources"]) == 16, mode
        assert all(x["loop_around_cabin"].values()) and x["trail_core_free_fraction"] == 1.0, mode
        assert x.get("isolated_free_m2", 0.0) <= 1.0, mode
    assert r["all_pass"] and man["pocket_repair"]["final_isolated_m2"] <= 1.0
