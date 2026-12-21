"""Terrain constraints on the FINAL saved heightfield, layout validity, determinism,
MuJoCo hfield alignment, and (if present) the Blender surface measurement."""

from __future__ import annotations

import json

import numpy as np
import pytest

from forest.worldgen.config import load_config, make_grid
from forest.worldgen.geometry import sample_surface
from forest.worldgen.io import heightfield_hash
from forest.worldgen.mujoco_export import read_hfield_bin, write_hfield_bin
from forest.worldgen.pipeline import generate, write_outputs
from forest.worldgen.slope import trail_grade_cross, triangle_slopes_deg
from forest.worldgen.validate import evaluate_surface
from forest.worldgen.zones import ZONE_CHALLENGE, ZONE_CLEARING, ZONE_GENERAL, ZONE_PAD, ZONE_TRAIL


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def built(cfg, tmp_path_factory):
    out = tmp_path_factory.mktemp("layout_a")
    lay = generate(cfg)
    write_outputs(lay, out)
    return lay, out


@pytest.fixture(scope="session")
def saved(built):
    """Everything re-loaded from disk: tests validate the files, not in-memory state."""
    _, out = built
    H = np.load(out / "heightfield.npy")
    meta = json.loads((out / "heightfield.json").read_text())
    zone = np.load(out / "masks" / "cell_zone.npy")
    table = np.load(out / "samples" / "trail_table.npy")
    trails = json.loads((out / "trails.json").read_text())
    return {"H": H, "meta": meta, "zone": zone, "table": table, "trails": trails, "dir": out}


def test_every_layout_criterion_passes(built):
    lay, _ = built
    failed = [c["name"] for c in lay.validation["criteria"] if not c["pass"]]
    assert not failed, f"failed criteria: {failed}"


def test_saved_file_is_the_validated_surface(built, saved, cfg):
    lay, _ = built
    assert saved["H"].dtype == np.float32
    assert np.array_equal(saved["H"], lay.H)
    assert saved["meta"]["heightfield_sha16"] == heightfield_hash(saved["H"])
    rep = evaluate_surface(
        saved["H"], make_grid(cfg), saved["zone"], cfg, saved["table"], [t["name"] for t in saved["trails"]["trails"]]
    )
    assert rep["all_pass"], [c for c in rep["criteria"] if not c["pass"]]


def test_elevation_range_after_rescaling(saved, cfg):
    H = saved["H"].astype(np.float64)
    assert H.min() == 0.0
    rng = H.max() - H.min()
    assert cfg["terrain"]["range_min_m"] <= rng <= cfg["terrain"]["range_max_m"]
    assert abs(saved["meta"]["elevation_range_m"] - rng) < 1e-5


def test_zone_slope_limits_recomputed_from_file(saved, cfg):
    """Independent recomputation of every triangle slope from the saved array."""
    lim = cfg["terrain"]["slope_limits_deg"]
    S = triangle_slopes_deg(saved["H"], cfg["world"]["grid_spacing_m"]).max(axis=-1)
    z = saved["zone"]
    assert S[z == ZONE_PAD].max() <= lim["cabin_pad"]
    assert S[z == ZONE_TRAIL].max() <= lim["trail_total"]
    assert S[z == ZONE_CLEARING].max() <= lim["clearing"]
    assert S[z == ZONE_GENERAL].max() <= lim["general"]
    assert S[z != ZONE_CHALLENGE].max() <= lim["general"]
    assert S.max() <= lim["global"]
    assert (S <= lim["general"]).mean() >= lim["traversable_fraction_min"]


def test_challenge_zones_are_genuinely_challenging(built, cfg):
    lay, _ = built
    lim = cfg["terrain"]["slope_limits_deg"]
    zones = lay.validation["challenge_zones"]
    assert len(zones) == len(cfg["zones"]["challenge"])
    for z in zones:
        assert lim["general"] < z["max_deg"] <= lim["challenge"], z


def test_trail_grade_and_cross_slope_from_file(saved, cfg):
    lim = cfg["terrain"]["slope_limits_deg"]
    g = make_grid(cfg)
    T = saved["table"]
    zc = sample_surface(saved["H"], g, T[:, 3], T[:, 4])
    zl = sample_surface(saved["H"], g, T[:, 5], T[:, 6])
    zr = sample_surface(saved["H"], g, T[:, 7], T[:, 8])
    st = trail_grade_cross(T, zc, zl, zr, [t["name"] for t in saved["trails"]["trails"]])
    assert len(st) == len(saved["trails"]["trails"])
    for name, s in st.items():
        assert s["grade_max_deg"] <= lim["trail_grade"], (name, s)
        assert s["cross_max_deg"] <= lim["trail_cross"], (name, s)


def test_cabin_pad_is_flat_and_level(built, saved, cfg):
    lay, _ = built
    g = make_grid(cfg)
    pad = lay.cabin.pad
    xs = np.linspace(pad.xmin + 2.6, pad.xmax - 2.6, 25)
    ys = np.linspace(pad.ymin + 2.6, pad.ymax - 2.6, 25)
    X, Y = np.meshgrid(xs, ys)
    z = sample_surface(saved["H"], g, X.ravel(), Y.ravel())
    assert np.ptp(z) < 1e-4
    assert abs(z.mean() - lay.terrain.pad_height) < 1e-4


def test_trail_network(built):
    lay, _ = built
    net = lay.network
    assert net["graph_connected"], net["graph_components"]
    assert len(net["exits"]) == 4
    names = {t.name for t in lay.trails}
    assert {"A_west", "A_east", "B_north", "B_south", "C"} <= names
    targets = {t.end.get("target") for t in lay.trails if t.end["type"] == "target"}
    assert {"porch_front", "ramp_front"} <= targets
    for c in net["crossings"]:  # crossings are pinned to the same height on both trails
        a = next(t for t in lay.trails if t.name == c["trail"])
        b = next(t for t in lay.trails if t.name == c["other"])
        assert abs(np.interp(c["trail_s"], a.s, a.z) - np.interp(c["other_s"], b.s, b.z)) < 0.05


def test_robot_routes(built):
    lay, _ = built
    r = lay.routes
    unreachable = [s["source"] for s in r["sources"] if not s["reachable"]]
    assert not unreachable
    assert r["loop_around_cabin"] == {"east": True, "west": True}


def test_layout_is_deterministic(cfg, built, tmp_path_factory):
    _, out_a = built
    out_b = tmp_path_factory.mktemp("layout_b")
    write_outputs(generate(load_config()), out_b)
    a = json.loads((out_a / "layout_manifest.json").read_text())
    b = json.loads((out_b / "layout_manifest.json").read_text())
    assert a["files"] == b["files"]
    assert a["heightfield_sha16"] == b["heightfield_sha16"]


def test_hfield_binary_roundtrip(saved, tmp_path):
    info = write_hfield_bin(saved["H"], tmp_path / "t.bin")
    data = read_hfield_bin(tmp_path / "t.bin")
    assert data.shape == saved["H"].shape
    assert data.min() == 0.0 and data.max() == 1.0
    back = info["z_min"] + data.astype(np.float64) * info["elevation_range"]
    assert np.max(np.abs(back - saved["H"])) < 2e-6


def test_surface_sampler_matches_sw_ne_split(cfg):
    g = make_grid(cfg)
    rng = np.random.default_rng(0)
    H = rng.normal(size=(g.n, g.n)).astype(np.float32)
    i, j = 37, 91
    x0, y0 = g.x[j], g.y[i]
    d = g.spacing
    assert np.isclose(sample_surface(H, g, x0 + d / 2, y0 + d / 2), (H[i, j] + H[i + 1, j + 1]) / 2)
    assert np.isclose(sample_surface(H, g, x0 + 0.75 * d, y0 + 0.25 * d), H[i, j] + 0.75 * (H[i, j + 1] - H[i, j]) + 0.25 * (H[i + 1, j + 1] - H[i, j + 1]))


def test_world_size_is_configurable():
    small = load_config(overrides={"world": {"size_m": 80.0, "grid_spacing_m": 0.4}})
    lay = generate(small)
    assert lay.grid.n == 201
    assert lay.validation["all_pass"], [c for c in lay.validation["criteria"] if not c["pass"]]


def test_mujoco_hfield_matches_heightfield(saved, tmp_path):
    mujoco = pytest.importorskip("mujoco")
    meta = saved["meta"]
    info = write_hfield_bin(saved["H"], tmp_path / "terrain.bin")
    half = meta["half_extent_m"]
    xml = f"""<mujoco><asset><hfield name="t" file="terrain.bin" size="{half} {half} {info['elevation_range']} 1"/></asset>
    <worldbody><geom type="hfield" hfield="t"/></worldbody></mujoco>"""
    (tmp_path / "m.xml").write_text(xml)
    m = mujoco.MjModel.from_xml_path(str(tmp_path / "m.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    g = make_grid(load_config())
    rng = np.random.default_rng(1)
    pts = rng.uniform(-half + 0.05, half - 0.05, size=(400, 2))
    gid = np.zeros(1, dtype=np.int32)
    top = meta["z_max_m"] + 5.0
    zr = np.array([top - mujoco.mj_ray(m, d, np.array([x, y, top]), np.array([0, 0, -1.0]), None, 1, -1, gid) for x, y in pts])
    zn = sample_surface(saved["H"], g, pts[:, 0], pts[:, 1])
    assert np.max(np.abs(zr - zn)) < 1e-4


