"""Standalone environment physics (MuJoCo export + validation receipts). Fast checks only; the bounded dynamic
suite is scripts/check_physics_world.py (its report is verified here against the current export)."""

from __future__ import annotations

import hashlib
import json

import mujoco
import numpy as np
import pytest

from physics.world_model import CABIN, HFIELD, LITTER, OUT, PHYS, XML_NAME, load, load_physics_config

MAN = OUT / "physics_manifest.json"
pytestmark = pytest.mark.skipif(not (OUT / XML_NAME).exists(), reason="run scripts/export_physics_world.py")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def man():
    return json.loads(MAN.read_text())


def test_compiles_with_expected_counts(man):
    m = mujoco.MjModel.from_xml_path(str(OUT / XML_NAME))
    c = man["counts"]
    assert c == {"trees": 482, "tree_geoms": 2721, "obstacles": 83, "obstacle_geoms": 113, "cabin_geoms": 130, "boundary_walls": 4,
                 "litter_bodies": 40, "cabin_records": 131, "cabin_degenerate_skipped": 1}
    assert m.nbody == 41 and m.nq == 40 * 7 and m.ngeom == man["model"]["ngeom"]
    assert abs(man["litter"]["total_mass_kg"] - (26 * 0.015 + 14 * 0.013)) < 1e-9


def test_litter_bodies_match_the_litter_manifest(man):
    m, d = load((OUT / XML_NAME).read_text())
    lit = json.loads(LITTER.read_text())["items"]
    for it in lit:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, it["name"])
        assert b > 0 and np.allclose(d.xpos[b], it["location"], atol=1e-9)
        assert 1 - abs(d.xquat[b] @ np.asarray(it["rotation_quat_wxyz"])) <= 1e-6
        assert m.body_mass[b] == pytest.approx(it["sf_physics"]["mass_kg"])
        I = m.body_inertia[b]
        assert np.all(I > 0) and I[0] + I[1] >= I[2]
        assert np.allclose(m.body_ipos[b], 0.0)
        assert m.body_jntnum[b] == 1 and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE


def test_litter_contact_settings():
    pc = load_physics_config()
    m, d = load((OUT / XML_NAME).read_text())
    for g in range(m.ngeom):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if n.startswith("LITTER_"):
            assert m.geom_priority[g] == pc["litter"]["priority"] == 1 and m.geom_condim[g] == pc["litter"]["condim"] == 6
            assert np.allclose(m.geom_friction[g], pc["litter"]["friction"])
    assert pc["litter"]["friction"][2] / 0.033 == pytest.approx(0.15, abs=0.005), "rolling resistance c_rr 0.15 (documented estimate)"


def test_refined_ground_is_the_same_surface(man):
    from physics.world_model import read_hfield, refine_hfield

    pc = load_physics_config()
    k = pc["terrain"]["hfield_refinement"]
    assert k == 4 and man["outputs"]["hfield_used"] == f"terrain_hfield_x{k}.bin"
    coarse = read_hfield()
    blob = (OUT / man["outputs"]["hfield_used"]).read_bytes()
    n = np.frombuffer(blob[:8], dtype=np.int32)
    fine = np.frombuffer(blob[8:], dtype=np.float32).reshape(int(n[0]), int(n[1]))
    assert np.array_equal(fine[::k, ::k], coarse), "coarse nodes must be bit-identical to the frozen terrain binary"
    assert np.array_equal(fine, refine_hfield(coarse, k))
    i, j = 123, 457  # an interior fine node inside a coarse SE triangle: exact planar interpolation
    ci, cj, v, u = i // k, j // k, (i % k) / k, (j % k) / k
    if u >= v:
        z = coarse[ci, cj] + u * (coarse[ci, cj + 1] - coarse[ci, cj]) + v * (coarse[ci + 1, cj + 1] - coarse[ci, cj + 1])
        assert abs(float(fine[i, j]) - z) < 1e-6
    assert sha(PHYS / HFIELD) == man["inputs"]["heightfield_bin"], "the frozen binary itself is unchanged"


def test_tool_rack_flush_on_wall():
    m, d = load((OUT / XML_NAME).read_text())
    rk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "COL_CABIN_tool_rack_01")
    wl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "COL_CABIN_annex_wall_S_01")
    assert abs(mujoco.mj_geomDistance(m, d, rk, wl, 0.1, np.zeros(6))) <= 1e-6, "rack touches the wall: no gap, no penetration"
    part = next(p for p in json.loads(CABIN.read_text())["parts"] if p["name"] == "CABIN_tool_rack_01")
    assert np.allclose(d.geom_xpos[rk], part["center"], atol=1e-6) and np.allclose(2 * m.geom_size[rk], part["size"], atol=1e-6)
    assert json.loads(CABIN.read_text())["version"] == "1.0"


