"""Procedural vegetation library, world integration (parity, existing content), budgets, render settings
and preservation of the accepted placement evidence."""

from __future__ import annotations

import json

import pytest

from forest.worldgen.config import REPO_ROOT
from forest.worldgen.vegetation import VEG_DIR

ASSETS = REPO_ROOT / "forest" / "assets"
PROC_CAT = ASSETS / "vegetation_procedural_catalog.json"
PLANT_CATALOG = ASSETS / "vegetation_catalog.json"
MANIFEST = VEG_DIR / "vegetation_manifest.json"
pytestmark = pytest.mark.skipif(not (PROC_CAT.exists() and MANIFEST.exists()), reason="run the vegetation pipeline")


@pytest.fixture(scope="module")
def proc():
    return json.loads(PROC_CAT.read_text())


@pytest.fixture(scope="module")
def man():
    return json.loads(MANIFEST.read_text())


def test_every_used_variant_exists_in_a_library(man, proc):
    plants = json.loads(PLANT_CATALOG.read_text())
    for layer, tab in man["variants"].items():
        for v in tab:
            if v["source"] == "procedural":
                assert v["name"] in proc["variants"]
            else:
                assert v["name"] in plants["parts"]
    sh = [v for v in man["variants"]["L6_shrub"]]
    assert {v["kind"] for v in sh} >= {"hazel", "bramble", "shrub_02"}, "shrub_02 is kept in the catalog alongside the procedural shrubs"


def test_geometry_and_instance_budgets(man, proc):
    plants = json.loads(PLANT_CATALOG.read_text())
    trees = json.loads((ASSETS / "asset_catalog.json").read_text())
    obst = json.loads((ASSETS / "obstacle_catalog.json").read_text())
    tree_tris = sum(v["lods"][f"LOD{k}"]["tris"] for v in trees["variants"].values() for k in range(4))
    obst_tris = obst["budget"]["unique_tris"]
    veg = 0
    for layer, tab in man["variants"].items():
        for v in tab:
            rec = proc["variants"][v["name"]]["levels"] if v["source"] == "procedural" else plants["parts"][v["name"]]["levels"]
            veg += rec["L0"]["tris"] + rec["L1"]["tris"]
    assert tree_tris + obst_tris + veg <= 4_000_000, f"unique triangles {tree_tris + obst_tris + veg}"
    assert man["totals"]["cinematic"] <= 1_000_000 and man["totals"]["interactive"] <= 150_000


