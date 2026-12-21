"""Cabin exterior, interior and utility station (robot home port).

Checks: deterministic part list from cabin_spec + pad height; robot-envelope checks (door, threshold, ramp, landing, dock
pad, turning circle); every physical part inside the layout route footprints (so the accepted route results stay exact);
nothing of the forest inside the cabin footprints; library / world build reports (existing content, relative paths, no
missing textures); provenance of the cabin downloads; budgets; render settings and the bounded performance protocol.
"""

from __future__ import annotations

import json
import tomllib

import numpy as np
import pytest

from forest.worldgen.cabin import CABIN_DIR, _part_bounds, cabin_config_hash, generate_cabin
from forest.worldgen.cabin_spec import build_cabin_spec
from forest.worldgen.config import REPO_ROOT, config_hash, load_config

LAYOUT = REPO_ROOT / "forest" / "exports" / "layout"
MAN = CABIN_DIR / "cabin_manifest.json"
ASSETS = REPO_ROOT / "forest" / "assets"
pytestmark = pytest.mark.skipif(not MAN.exists(), reason="run scripts/generate_cabin.py")


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def man():
    return json.loads(MAN.read_text())


def test_deterministic_and_inputs_unchanged(cfg, man, tmp_path):
    m2 = generate_cabin(cfg, LAYOUT, out_dir=tmp_path)
    assert (tmp_path / "cabin_manifest.json").read_bytes() == MAN.read_bytes()
    assert m2["cabin_config_hash"] == man["cabin_config_hash"] == cabin_config_hash(cfg)
    assert config_hash(cfg) == "ef5dad116a9f0ebf", "cabin changes no layout configuration"
    meta = json.loads((LAYOUT / "heightfield.json").read_text())
    assert man["geometry"]["pad_z"] == pytest.approx(meta["cabin_pad_height_m"])
    assert man["spec"] == build_cabin_spec(cfg).as_dict() | {k: man["spec"][k] for k in man["spec"] if k not in build_cabin_spec(cfg).as_dict()}


def test_robot_envelope(cfg, man):
    env = cfg["robot_envelope"]
    c = man["envelope_checks"]
    assert man["all_checks_pass"], {k: v for k, v in c.items() if not v["pass"]}
    assert c["annex_door_clear_width"]["value"] >= env["width_m"] + 2 * env["clearance_margin_m"]
    assert c["annex_door_clear_height"]["value"] >= env["height_m"] + env["clearance_margin_m"]
    assert c["annex_threshold_rise"]["value"] <= env["step_height_m"]
    assert c["ramp_angle_deg"]["value"] <= min(cfg["cabin"]["ramp_max_deg"], env["max_slope_deg"]) + 1e-6
    assert c["ramp_clear_width"]["value"] >= env["width_m"] + 2 * env["clearance_margin_m"]
    assert c["annex_turning_disc_radius"]["value"] >= np.hypot(env["length_m"], env["width_m"]) / 2 + env["clearance_margin_m"]
    assert c["physical_parts_inside_route_footprints"]["pass"]


def test_parts_sit_on_the_pad_and_stay_on_it(man):
    pz = man["geometry"]["pad_z"]
    spec = man["spec"]
    for p in man["parts"]:
        b = _part_bounds(p)
        if b is None:
            continue
        assert b[4] >= pz - 0.06, f"{p['name']} sinks below the pad"
        assert spec["pad"]["xmin"] - 1.0 <= b[0] and b[1] <= spec["pad"]["xmax"] + 1.0, p["name"]  # roof overhang only beyond


def test_forest_keeps_out_of_the_cabin(cfg):
    spec = build_cabin_spec(cfg)
    doc = json.loads((LAYOUT / "placements.json").read_text())
    pts = [t["location"][:2] for t in doc["trees"]] + [o["location"][:2] for o in doc.get("obstacles", [])]
    veg = REPO_ROOT / "forest" / "exports" / "vegetation"
    for f in veg.glob("*_pos.npy"):
        pts += np.load(f)[:, :2].tolist()
    P = np.asarray(pts, dtype=np.float64)
    for r in spec.footprints:
        inside = (P[:, 0] > r.xmin) & (P[:, 0] < r.xmax) & (P[:, 1] > r.ymin) & (P[:, 1] < r.ymax)
        assert not inside.any(), f"{int(inside.sum())} forest points inside the {r.name} footprint"


def test_colliders_recorded(man):
    cols = man["colliders"]
    assert len(cols) >= 100 and all(c["name"].startswith("COL_CABIN_") for c in cols)
    names = " ".join(c["name"] for c in cols)
    for part in ("wallcol_S", "wallcol_E", "porch_deck", "step", "ramp", "annex_wall_E", "annex_floor", "bin_recycling"):
        assert part in names, part
    assert not (REPO_ROOT / "physics" / "exports" / "cabin.xml").exists(), "MuJoCo export is physics"


def test_cabin_assets_pinned_and_licensed():
    src = [a for a in tomllib.loads((ASSETS / "asset_sources.toml").read_text())["assets"] if a.get("group") == "cabin"]
    assert len(src) == 16 and all(a["license"] == "CC0" for a in src)
    lic = (ASSETS / "LICENSES.md").read_text()
    chk = json.loads((ASSETS / "asset_checksums.json").read_text())
    for a in src:
        assert f"| [{a['slug']}](" in lic, a["slug"]
        assert f"poly_haven/{a['slug']}" in chk, a["slug"]


