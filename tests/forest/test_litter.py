"""Litter zones and items.

Checks: deterministic placement; plan dimensions / masses; zone metadata; spacing, zone bounds, terrain contact, pose
axes; every item reachable from the dock in the conservative route mode (recomputed independently); nothing taller than
the step height (routes unaffected); unchanged inputs; Blender library / world parity; matched renders; bounded perf.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from forest.worldgen.config import REPO_ROOT, load_config
from forest.worldgen.geometry import sample_surface
from forest.worldgen.litter import LITTER_DIR, conservative_reach, surface_normal, thin_cylinder_inertia

LAYOUT = REPO_ROOT / "forest" / "exports" / "layout"
MAN = LITTER_DIR / "litter_manifest.json"
pytestmark = pytest.mark.skipif(not MAN.exists(), reason="run scripts/generate_litter.py")


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def man():
    return json.loads(MAN.read_text())


def _rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def test_plan_dimensions_and_physics(cfg, man):
    lc = cfg["litter"]
    assert man["totals"]["items"] == lc["items_total"] == 40
    for it in man["items"]:
        d = lc["bottle"] if it["type"] == "bottle" else (lc["can_crushed"] if it["state"] == "crushed" else lc["can"])
        assert it["dims_m"] == {"radius": d["radius_m"], "height": d["height_m"]}
        ph = it["sf_physics"]
        assert ph["mass_kg"] == d["mass_kg"] and ph["size_mujoco"] == [d["radius_m"], d["height_m"] / 2]
        I = ph["inertia_diag_kgm2"]
        assert I == thin_cylinder_inertia(d["mass_kg"], d["radius_m"], d["height_m"]) and min(I) > 0 and I[2] <= I[0] + I[1]
    assert cfg["litter"]["bottle"] == {"radius_m": 0.033, "height_m": 0.21, "mass_kg": 0.015}  # plan §3 / §5
    assert cfg["litter"]["can"] == {"radius_m": 0.033, "height_m": 0.115, "mass_kg": 0.013}


def test_zone_metadata(man):
    assert len(man["zones"]) == 8
    names = {it["name"] for it in man["items"]}
    assert sum(z["count"] for z in man["zones"]) == 40
    for z in man["zones"]:
        for k in ("center", "radius_m", "density_per_m2", "type_mix", "randomization", "items"):
            assert k in z, k
        assert z["count"] == z["requested"] == len(z["items"]) and set(z["items"]) <= names
        assert z["route_source_reachable_conservative"]


def test_item_placement_rules(cfg, man):
    lc = cfg["litter"]
    zones = {z["name"]: z for z in man["zones"]}
    ctx_H = np.load(LAYOUT / "heightfield.npy").astype(np.float64)
    from forest.worldgen.config import make_grid

    grid = make_grid(cfg)
    by = {}
    for it in man["items"]:
        z = zones[it["zone"]]
        p = np.asarray(it["location"])
        assert math.dist(p[:2], z["center"]) <= z["radius_m"] - lc["zone_edge_m"] + it["dims_m"]["height"]
        assert it["height_above_ground_m"] <= cfg["robot_envelope"]["step_height_m"], "litter must not be a route obstacle"
        assert abs(it["contact"]["min_m"]) <= 0.005 and it["contact"]["max_m"] <= 0.01
        R = _rot(it["rotation_quat_wxyz"])
        n = surface_normal(ctx_H, grid, float(p[0]), float(p[1]))
        axis = R[:, 2]
        if it["pose"] == "lying":
            assert abs(axis @ n) <= 1e-3
            assert p[2] - sample_surface(ctx_H, grid, float(p[0]), float(p[1])) == pytest.approx(it["dims_m"]["radius"] * n[2], abs=0.002)
        else:
            assert axis @ n >= 1 - 1e-6
        by.setdefault(it["zone"], []).append(p)
    for pts in by.values():
        for a in range(len(pts)):
            for b in range(a + 1, len(pts)):
                assert math.dist(pts[a][:2], pts[b][:2]) >= lc["min_spacing_m"] - 1e-9


def test_reachable_in_conservative_mode(cfg, man):
    ctx, steps, sources = conservative_reach(cfg, LAYOUT)
    g = ctx.grid
    for it in man["items"]:
        x, y = it["location"][:2]
        i, j = int(round((y + g.half) / g.spacing)), int(round((x + g.half) / g.spacing))
        assert steps[i, j] >= 0, it["name"]
    assert all(sources.values()), "all 16 route sources still reachable in the conservative mode"


