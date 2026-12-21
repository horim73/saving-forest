"""The generated trees: shape, size, colliders and how they are built.

Recompute from saved outputs where possible (Stage A skeletons are regenerated in-process for the
determinism check). Blender/MuJoCo-dependent results are read from their saved reports and skipped
if those steps have not been run.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

from forest.treegen.catalog import content_hash, to_arrays
from forest.treegen.growth import generate
from forest.treegen.params import load_trees
from forest.worldgen.config import config_hash, load_config

REPO = Path(__file__).resolve().parents[2]
ASSETS = REPO / "forest" / "assets"
TREES = REPO / "forest" / "exports" / "trees"
CATALOG = ASSETS / "asset_catalog.json"
MATURE = ["birch_v01", "birch_v02", "birch_v03", "birch_v04", "beech_v01", "beech_v02", "beech_v03",
          "spruce_v01", "spruce_v02", "spruce_v03"]
YOUNG = ["birch_v11", "beech_v11", "spruce_v11"]
ALL = MATURE + YOUNG
# two finished trees that must not change; processors round differently, so their sizes are compared and not their bytes
FINISHED = {"birch_v01": {"height_m": 17.374, "dbh_m": 0.2734, "crown_base_m": 7.866, "crown_diameter_m": 6.061, "n_stems": 5764},
            "beech_v01": {"height_m": 25.343, "dbh_m": 0.426, "crown_base_m": 10.735, "crown_diameter_m": 11.641, "n_stems": 15988}}

# mature trees grown in a forest, checked on the generated trees
RANGES = {
    "birch": {"height": (16.0, 22.6), "dbh": (0.18, 0.30), "crown_base_frac": (0.45, 0.60), "crown_d": (4.0, 7.0)},
    "beech": {"height": (22.0, 28.6), "dbh": (0.35, 0.55), "crown_base_frac": (0.35, 0.50), "crown_d": (8.0, 12.0)},
    "spruce": {"height": (24.0, 30.6), "dbh": (0.30, 0.45), "crown_base_frac": (0.15, 0.35), "crown_d": (4.0, 6.0)},
}
YOUNG_RANGES = {  # young trees (scaling check)
    "birch": {"height": (5.0, 8.6), "dbh": (0.05, 0.09)},
    "beech": {"height": (6.0, 10.6), "dbh": (0.06, 0.12)},
    "spruce": {"height": (4.0, 8.6), "dbh": (0.06, 0.12), "crown_base_max_m": 0.5},
}


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rec(vid):
    p = TREES / vid / "tree.json"
    if not p.exists():
        pytest.skip(f"{vid} not generated (run scripts/generate_trees.py)")
    return json.loads(p.read_text())


# --------------------------------------------------------------------------- configuration / preservation


def test_tree_params_live_outside_world_config():
    world = tomllib.loads((REPO / "forest" / "config" / "world.toml").read_text())
    assert "trees" not in world and "species" not in world, "D1: tree parameters must not be in world.toml"
    manifest = json.loads((REPO / "forest" / "exports" / "layout" / "layout_manifest.json").read_text())
    assert manifest["config_hash"] == config_hash(load_config()), "world.toml / layout config hash changed"
    assert manifest["heightfield_sha16"] == "503da326883e920b"


# --------------------------------------------------------------------------- Stage A


@pytest.mark.parametrize("vid", ALL)
def test_stage_a_is_deterministic(vid):
    # an independent in-process regeneration must reproduce the saved run byte-for-byte
    h = content_hash(to_arrays(generate(load_trees(), vid)))
    assert _rec(vid)["skeleton_sha256"] == h, "not deterministic, or the saved skeleton is stale"


@pytest.mark.parametrize("vid", FINISHED)
def test_finished_trees_unchanged(vid):
    measured = _rec(vid)["measured_stage_a"]
    assert {k: measured[k] for k in FINISHED[vid]} == pytest.approx(FINISHED[vid], abs=0.002)


@pytest.mark.parametrize("vid", YOUNG)
def test_young_class_dimensions(vid):
    rec = _rec(vid)
    r = YOUNG_RANGES[rec["species"]]
    m = rec["measured_stage_a"]
    assert rec["age_class"] == "young"
    assert r["height"][0] <= m["height_m"] <= r["height"][1]
    assert r["dbh"][0] <= m["dbh_m"] <= r["dbh"][1]
    if "crown_base_max_m" in r:
        assert m["crown_base_m"] <= r["crown_base_max_m"], "young spruce crown should reach the ground"


@pytest.mark.parametrize("vid", MATURE)
def test_dimensions_within_species_ranges(vid):
    rec = _rec(vid)
    r = RANGES[rec["species"]]
    m = rec["measured_stage_a"]
    assert r["height"][0] <= m["height_m"] <= r["height"][1]
    assert r["dbh"][0] <= m["dbh_m"] <= r["dbh"][1]
    assert r["crown_base_frac"][0] <= m["crown_base_m"] / m["height_m"] <= r["crown_base_frac"][1]
    assert r["crown_d"][0] <= m["crown_diameter_m"] <= r["crown_d"][1]
    assert abs(m["dbh_m"] - rec["targets"]["dbh_target_m"]) < 0.002


@pytest.mark.parametrize("vid", ALL)
def test_radii_taper_and_junctions(vid):
    with np.load(TREES / vid / "skeleton.npz") as z:
        off, R, par, pidx, kind = z["stem_offset"], z["rad"], z["stem_parent"], z["stem_pidx"], z["stem_kind"]
    for s in range(len(off) - 1):
        r = R[off[s] : off[s + 1]]
        if kind[s] != 3:  # live stems: never thicker toward the tip (pipe model)
            assert np.all(np.diff(r) <= 1e-9), f"stem {s} thickens toward its tip"
        if par[s] >= 0:
            pr = R[off[par[s]] : off[par[s] + 1]]
            assert r[0] <= 0.8 * np.interp(pidx[s], np.arange(len(pr)), pr) + 1e-9


# --------------------------------------------------------------------------- colliders / obstructions


@pytest.mark.parametrize("vid", ALL)
def test_colliders_cover_trunk_model(vid):
    rec = _rec(vid)
    n_extra = sum(c["role"] == "trunk_fork" for c in rec["colliders"])
    assert 4 <= len(rec["colliders"]) - n_extra <= 7  # 4 flare/band capsules + 1-3 bole capsules
    if rec.get("fork") and rec["fork"]["z_m"] < 1.5:
        assert n_extra >= 1, "a low twin stem needs its own capsules"
    assert all(c["type"] == "capsule" and c["radius"] > 0 for c in rec["colliders"])
    cc = rec["collider_containment_model"]
    assert cc["max_outside_m"] <= 0.02 + 1e-6, "trunk surface more than 2 cm outside the colliders"
    assert cc["mean_overcoverage_m"] <= 0.03
    base = rec["colliders"][0]["fromto"]
    assert base[2] <= -rec["measured_stage_a"]["base_sink_m"] + 1e-4, "base capsule must reach below ground"


@pytest.mark.parametrize("vid", ALL)
def test_colliders_on_actual_blender_mesh_and_lod_independent(vid):
    if not CATALOG.exists():
        pytest.skip("library not built")
    cat = json.loads(CATALOG.read_text())["variants"]
    if vid not in cat:
        pytest.skip("variant not in library")
    c = cat[vid]
    assert c["collider_check_mesh"]["trunk_band_vertices"] > 100
    assert c["collider_check_mesh"]["collider_max_outside_m"] <= 0.02 + 1e-6
    assert c["colliders"] == _rec(vid)["colliders"], "catalog colliders differ from Stage A"
    for lod in c["lods"].values():  # LODs carry geometry only; colliders exist once per variant
        assert "colliders" not in lod


@pytest.mark.parametrize("vid", ALL)
def test_low_branch_obstruction_records(vid):
    rec = _rec(vid)
    ob = rec["obstructions"]
    lo, hi = ob["band_m"]
    assert "not active colliders" in ob["status"]
    for w in ob["woody"]:
        z = np.array(w["polyline"])[:, 2]
        assert z.min() >= lo - 1e-6 and z.max() <= hi + 1e-6
        assert w["substantial"] == (w["max_radius_m"] >= ob["substantial_radius_m"])
        assert ("review_capsule" in w) == w["substantial"]
    assert ob["n_substantial"] == sum(w["substantial"] for w in ob["woody"])


# --------------------------------------------------------------------------- library budgets


# --------------------------------------------------------------------------- provenance


def test_sources_are_cc0_and_checksummed():
    pins = [a for a in tomllib.loads((ASSETS / "asset_sources.toml").read_text())["assets"] if a["group"] == "trees"]
    assert len(pins) == 10
    lic = (ASSETS / "LICENSES.md").read_text()
    book = json.loads((ASSETS / "asset_checksums.json").read_text())
    for a in pins:
        assert a["license"] == "CC0"
        assert a["slug"] in lic, f"{a['slug']} missing from LICENSES.md"
        key = f"{a['source']}/{a['slug']}"
        assert key in book and book[key]["files"], f"no checksums for {key}"
        d = ASSETS / "downloads" / a["source"] / a["slug"]
        if d.exists():
            for rel, info in book[key]["files"].items():
                if rel.endswith((".jpg", ".png")):
                    assert _sha(d / rel) == info["sha256"], f"{key}/{rel} changed since download"


# --------------------------------------------------------------------------- measurements of the finished trees
