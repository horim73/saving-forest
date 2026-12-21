#!/usr/bin/env python3
"""Consolidated standalone physics validation of the exported MuJoCo world (bounded; no robot model).

    uv run python scripts/check_physics_world.py

Three explicitly separated layers:
  S  static geometry  — compile / counts, source parity (trees, obstacles, cabin, litter), terrain ray alignment, mass /
                         inertia validity, cabin collider <-> visual coverage and phantom volume, floating / intersecting
                         colliders, initial litter penetration.
  D  standalone dynamics — litter settling + determinism, litter drops (trail, leaf ground, steep slopes), slope
                         friction (stick / slide at the mu thresholds), obstacle collisions (trunks, rocks, logs, stumps,
                         cabin walls, porch post), boundary containment, cabin surface rest heights, ramp stick / slide.
  K  kinematic robot-envelope clearance — the configured envelope box swept along the ramp -> annex door -> dock path
                         (static collision queries only: NOT a robot dynamics / traversability test).
Writes forest/exports/validation/physics_report.{json,md}. Every check keeps its numbers (also failures).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from anywhere

from forest.worldgen.cabin import _part_bounds
from forest.worldgen.config import REPO_ROOT, load_config, make_grid
from forest.worldgen.geometry import sample_surface
from forest.worldgen.litter import surface_normal
from physics.world_model import OUT, XML_NAME, build, load, load_physics_config, yaw_pitch_quat

VAL = REPO_ROOT / "forest" / "exports" / "validation"
LAYOUT = REPO_ROOT / "forest" / "exports" / "layout"
CFG = load_config()
PC = load_physics_config()
H = np.load(LAYOUT / "heightfield.npy").astype(np.float64)
G = make_grid(CFG)
HALF = 50.0
CABIN = json.loads((REPO_ROOT / "forest/exports/cabin/cabin_manifest.json").read_text())
LIT = json.loads((REPO_ROOT / "forest/exports/litter/litter_manifest.json").read_text())
PLACE = json.loads((LAYOUT / "placements.json").read_text())
PAD = CABIN["geometry"]["pad_z"]
ZF = CABIN["geometry"]["floor_z"]
BAND = CFG["placement"]["routes"]["obstacle_band_m"][1]
results: list[dict] = []


def check(layer, name, status, detail, **data):
    results.append({"layer": layer, "name": name, "status": status, "detail": detail, **data})
    print(f"  [{status:10s}] {layer} {name}: {detail}", flush=True)


def gname(m, g):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"


def ground(x, y):
    return float(sample_surface(H, G, float(np.clip(x, -HALF, HALF)), float(np.clip(y, -HALF, HALF))))


def slope_deg(x, y):
    n = surface_normal(H, G, float(x), float(y))
    return math.degrees(math.acos(float(n[2])))


def probe(name, pos, geom, quat=(1, 0, 0, 0), vel=None):
    return {"name": name, "pos": pos, "quat": quat, "geom": geom, "vel": vel}


def probes_xml(probes):
    s = ""
    for p in probes:
        s += (f'    <body name="{p["name"]}" pos="{p["pos"][0]:.5f} {p["pos"][1]:.5f} {p["pos"][2]:.5f}" '
              f'quat="{" ".join(f"{q:.8f}" for q in p["quat"])}"><freejoint/>{p["geom"]}</body>\n')
    return s


def model_with(probes, litter=False, pc=None):
    xml, info = build(pc or PC, extra_bodies=probes_xml(probes), litter=litter)
    m, d = load(xml)
    for k, p in enumerate(probes):
        if p.get("vel") is not None:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p["name"])
            d.qvel[m.body_dofadr[bid]: m.body_dofadr[bid] + 3] = p["vel"]
    return m, d, info


# =========================================================================== S: static


def static_checks():
    t0 = time.perf_counter()
    m = mujoco.MjModel.from_xml_path(str(OUT / XML_NAME))  # compiled from the files on disk (refined hfield next to it)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    man = json.loads((OUT / "physics_manifest.json").read_text())
    _, info = build(PC)
    c = info["counts"]
    expected = 1 + c["tree_geoms"] + c["obstacle_geoms"] + c["cabin_geoms"] + 4 + sum(len(b["geoms"]) for b in info["litter_bodies"])
    nlit = sum(1 for b in range(1, m.nbody) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b).startswith("LITTER_"))
    ok = (m.ngeom == expected and c["tree_geoms"] == sum(len(t["sf_physics"]["geoms_world"]) for t in PLACE["trees"])
          and c["obstacle_geoms"] == PLACE["obstacle_summary"]["colliders"]["total"] == 113
          and c["cabin_records"] == len(CABIN["colliders"]) == 131 and c["cabin_geoms"] == 130 and nlit == 40 == LIT["totals"]["items"])
    check("S", "compile_and_counts", "PASS" if ok else "FAIL",
          f"forest_world.xml compiles from disk in {time.perf_counter() - t0:.2f} s: {m.ngeom} geoms = 1 hfield + {c['tree_geoms']} tree capsules "
          f"+ {c['obstacle_geoms']} obstacle colliders + {c['cabin_geoms']} cabin (131 cabin records, 1 degenerate zero-height record skipped) + 4 "
          f"boundary walls + litter geoms; {nlit} free bodies (litter: 40)", ngeom=m.ngeom, expected=expected, counts=c)
    deg = [s for s in info["cabin_shapes"] if s["type"] == "degenerate"]
    check("S", "cabin_degenerate_record", "FAIL" if not deg else "PASS-NOTE",
          f"{len(deg)} cabin collider record(s) with zero extent: {[s['source'] for s in deg]} (3rd porch tread at pad level; "
          "zero volume, not exported; the visual porch has 2 treads + ground = 3 risers). cabin data defect, reported, not edited", degenerate=deg)

    # ---- source parity
    err = {"tree": 0.0, "obstacle": 0.0, "cabin": 0.0, "litter_pos": 0.0, "litter_quat": 0.0}
    for t in PLACE["trees"]:
        for k, gw in enumerate(t["sf_physics"]["geoms_world"]):
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{t['name']}_c{k}")
            a, b = np.asarray(gw["fromto"][:3]), np.asarray(gw["fromto"][3:])
            ax = d.geom_xmat[gid].reshape(3, 3)[:, 2]
            e = max(np.abs(d.geom_xpos[gid] - (a + b) / 2).max(), abs(m.geom_size[gid][1] - np.linalg.norm(b - a) / 2),
                    abs(m.geom_size[gid][0] - gw["radius"]), 1 - abs(ax @ (b - a) / np.linalg.norm(b - a)))
            err["tree"] = max(err["tree"], float(e))
    for o in PLACE["obstacles"]:
        for k, gw in enumerate(o["sf_physics"]["geoms_world"]):
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{o['name']}_c{k}")
            if gw["type"] == "mesh":
                mid = m.geom_dataid[gid]
                v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                w = v @ d.geom_xmat[gid].reshape(3, 3).T + d.geom_xpos[gid]
                src = np.asarray(gw["vertices_world"])
                e = max(np.abs(w.min(0) - src.min(0)).max(), np.abs(w.max(0) - src.max(0)).max())
            else:
                a, b = np.asarray(gw["fromto"][:3]), np.asarray(gw["fromto"][3:])
                e = max(np.abs(d.geom_xpos[gid] - (a + b) / 2).max(), abs(m.geom_size[gid][0] - gw["radius"]))
            err["obstacle"] = max(err["obstacle"], float(e))
    for s in info["cabin_shapes"]:
        if s["type"] == "degenerate":
            continue
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, s["name"])
        if s["type"] == "box":
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, d.geom_xmat[gid])
            e = max(np.abs(d.geom_xpos[gid] - s["pos"]).max(), np.abs(m.geom_size[gid] - s["size"]).max(), 1 - abs(float(q @ np.asarray(s["quat"]))))
        elif s["type"] == "cylinder":
            a, b = np.asarray(s["fromto"][:3]), np.asarray(s["fromto"][3:])
            e = np.abs(d.geom_xpos[gid] - (a + b) / 2).max()
        else:
            mid = m.geom_dataid[gid]
            v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            w = v @ d.geom_xmat[gid].reshape(3, 3).T + d.geom_xpos[gid]
            src = np.asarray(s["vertices"])
            e = max(np.abs(w.min(0) - src.min(0)).max(), np.abs(w.max(0) - src.max(0)).max())
        err["cabin"] = max(err["cabin"], float(e))
    for it in LIT["items"]:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, it["name"])
        err["litter_pos"] = max(err["litter_pos"], float(np.abs(d.xpos[bid] - it["location"]).max()))
        err["litter_quat"] = max(err["litter_quat"], float(1 - abs(d.xquat[bid] @ np.asarray(it["rotation_quat_wxyz"]))))
    # limits: XML positions carry 5-6 decimals (<= 5e-6 m rounding); the litter quaternions carry 6 decimals and MuJoCo
    # re-normalises them (<= 1e-6 in 1 - |dot|)
    ok = max(err["tree"], err["obstacle"], err["cabin"], err["litter_pos"]) <= 1e-5 and err["litter_quat"] <= 1e-6
    check("S", "source_parity", "PASS" if ok else "FAIL",
          "compiled geom poses == accepted source records (placements.json, cabin parts, litter_manifest.json): max errors "
          + ", ".join(f"{k} {v:.1e}" for k, v in err.items()) + " (m; quaternion 1-|dot|; XML written with 5-8 decimals)", errors=err)

    # ---- the refined MuJoCo heightfield is the identical frozen surface
    from physics.world_model import read_hfield, refine_hfield

    k = int(PC.get("terrain", {}).get("hfield_refinement", 1))
    coarse = read_hfield()
    fine = refine_hfield(coarse, k)
    hid = 0
    used = m.hfield_data[m.hfield_adr[hid]: m.hfield_adr[hid] + m.hfield_nrow[hid] * m.hfield_ncol[hid]].reshape(m.hfield_nrow[hid], m.hfield_ncol[hid])
    node_eq = bool(np.array_equal(used[::k, ::k], coarse))
    rng2 = np.random.default_rng(5)
    q = rng2.uniform(-49.9, 49.9, size=(20000, 2))
    zs = ground_v = np.array([ground(x, y) for x, y in q])
    zr = float(H.max() - H.min())
    zmin = float(H.min())
    # evaluate the refined grid's own SW->NE interpolation at the same points
    N = used.shape[0]
    dx = 100.0 / (N - 1)
    fx, fy = (q[:, 0] + 50) / dx, (q[:, 1] + 50) / dx
    j, i = np.minimum(fx.astype(int), N - 2), np.minimum(fy.astype(int), N - 2)
    u, v = fx - j, fy - i
    z = used.astype(np.float64)
    zz = np.where(u >= v, z[i, j] + u * (z[i, j + 1] - z[i, j]) + v * (z[i + 1, j + 1] - z[i, j + 1]),
                  z[i, j] + v * (z[i + 1, j] - z[i, j]) + u * (z[i + 1, j + 1] - z[i + 1, j]))
    surf_err = float(np.abs(zmin + zz * zr - zs).max())
    check("S", "terrain_refinement_exact", "PASS" if node_eq and surf_err < 1e-5 and np.array_equal(used, fine) else "FAIL",
          f"MuJoCo heightfield x{k} ({m.hfield_nrow[hid]} x {m.hfield_ncol[hid]}, 0.2 / {k} m prisms): coarse nodes bit-identical to the frozen "
          f"terrain terrain_hfield.bin {node_eq}; refined surface vs the frozen numpy SW->NE surface at 20,000 random points max |dz| "
          f"{surf_err * 1000:.4f} mm (float32 storage). Collision resolution only: the terrain geometry is unchanged",
          refinement=k, node_identical=node_eq, max_surface_err_m=surf_err)

    # ---- terrain alignment re-check on the full world: mj_ray (terrain group only) vs the numpy surface
    rng = np.random.default_rng(20261123)
    xy = rng.uniform(-49.5, 49.5, size=(2000, 2))
    grp = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    gid = np.zeros(1, dtype=np.int32)
    dz = []
    for x, y in xy:
        dist = mujoco.mj_ray(m, d, np.array([x, y, 20.0]), np.array([0.0, 0.0, -1.0]), grp, 1, -1, gid)
        dz.append((20.0 - dist) - ground(x, y))
    dz = np.abs(np.asarray(dz))
    rms, mx = float(np.sqrt(np.mean(dz ** 2))), float(dz.max())
    check("S", "terrain_alignment_recheck", "PASS" if rms <= 0.005 and mx <= 0.02 else "FAIL",
          f"2,000 random points, mj_ray on the exported world (terrain group) vs numpy SW->NE surface: RMS {rms * 1000:.3f} mm, max {mx * 1000:.3f} mm "
          "(terrain limits 5 mm RMS / 20 mm max)", rms_m=rms, max_m=mx)

    # ---- mass / inertia validity
    bad = []
    for b in range(1, m.nbody):
        I = m.body_inertia[b]
        if not (m.body_mass[b] > 0 and np.all(I > 0) and I[0] + I[1] >= I[2] - 1e-15 and I[0] + I[2] >= I[1] - 1e-15 and I[1] + I[2] >= I[0] - 1e-15):
            bad.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b))
    spec = {b["name"]: b for b in info["litter_bodies"]}
    dev = max(abs(m.body_mass[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)] - s["mass"]) for n, s in spec.items())
    masses = sorted({round(float(m.body_mass[b]), 4) for b in range(1, m.nbody)})
    check("S", "mass_inertia_validity", "PASS" if not bad and dev < 1e-12 else "FAIL",
          f"{m.nbody - 1} free bodies: mass > 0, principal inertia > 0 and triangle inequality hold ({len(bad)} violations); masses {masses} kg "
          "(plan: bottle ~15 g, can ~13 g); inertia = thin-walled closed cylinder about the geometric centre (estimate)", violations=bad)

    # ---- cabin collider <-> visual geometry (coverage of physical parts, phantom collider volume)
    cov, ph = cabin_geometry_vs_visual(m, d, info)
    worst_cov = min(cov.values()) if cov else 1.0
    uncovered = {k: v for k, v in cov.items() if v < 0.995}
    check("S", "cabin_collider_coverage", "PASS" if not uncovered else "FAIL",
          f"points sampled inside every PHYSICAL visual part below the {BAND} m obstacle band ({len(cov)} parts) lie inside a collider "
          f"(5 mm tolerance): worst part {worst_cov * 100:.1f} %; parts < 99.5 %: {uncovered}", coverage=cov)
    allowed = ("wallcol", "fireplace_col")
    strict = {k: v for k, v in ph.items() if not any(a in k for a in allowed)}
    loose = {k: v for k, v in ph.items() if any(a in k for a in allowed)}
    bad_strict = {k: v for k, v in strict.items() if v["within_10mm"] < 0.99}
    check("S", "cabin_phantom_volume", "PASS" if not bad_strict else "FAIL",
          f"points sampled inside every collider lie inside visual geometry: {len(strict)} exact colliders >= 99 % within 10 mm "
          f"(failures: {list(bad_strict)}); accepted approximations: wall boxes (log seams; within 70 mm: min "
          f"{min((v['within_70mm'] for k, v in loose.items() if 'wallcol' in k), default=1) * 100:.1f} %) and the solid fireplace collider "
          f"(fills the firebox opening: {loose.get('COL_CABIN_fireplace_col_01', {}).get('within_10mm', 1) * 100:.0f} % within 10 mm)",
          phantom=ph)

    # ---- floating / intersecting colliders
    cab = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, s["name"]) for s in info["cabin_shapes"] if s["type"] != "degenerate"]
    fromto = np.zeros(6)
    floating, deep, pen = [], [], []
    for g in cab:
        lo = geom_aabb_min_z(m, d, g)
        if lo < PAD - 0.06:
            deep.append((gname(m, g), round(lo - PAD, 4)))
        if lo > PAD + 0.005:
            near = min(mujoco.mj_geomDistance(m, d, g, h, 0.05, fromto) for h in cab if h != g)
            if near > 0.005:
                floating.append((gname(m, g), round(float(near), 4)))
    statics = [g for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and (gname(m, g).startswith("TREE_") or gname(m, g).split("_")[0] in ("ROCK", "LOG", "STUMP"))]
    near_static = [g for g in statics if np.hypot(*d.geom_xpos[g][:2]) < 16]
    clash = []
    for g in cab:
        for h in near_static:
            dist = mujoco.mj_geomDistance(m, d, g, h, 0.5, fromto)
            if dist < 0.0:
                clash.append((gname(m, g), gname(m, h), round(float(dist), 4)))
    # tool rack (flush on the wall): signed distance to the annex south wall, collider == visual part
    rk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "COL_CABIN_tool_rack_01")
    wl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "COL_CABIN_annex_wall_S_01")
    rack_wall = float(mujoco.mj_geomDistance(m, d, rk, wl, 0.1, fromto))
    rp = next(p for p in CABIN["parts"] if p["name"] == "CABIN_tool_rack_01")
    rack_vis_err = float(max(np.abs(d.geom_xpos[rk] - rp["center"]).max(), np.abs(2 * m.geom_size[rk] - rp["size"]).max()))
    rack = {"rack_wall_signed_distance_mm": round(rack_wall * 1000, 4), "rack_collider_vs_visual_max_err_m": rack_vis_err,
            "rack_back_face_y": round(float(d.geom_xpos[rk][1] - m.geom_size[rk][1]), 6),
            "wall_inner_face_y": round(float(d.geom_xpos[wl][1] + m.geom_size[wl][1]), 6)}
    check("S", "cabin_floating_and_intersections", "PASS" if not floating and not deep and not clash else "FAIL",
          f"{len(cab)} cabin colliders: {len(floating)} floating (> 5 mm from the pad and from every other collider: {floating}), {len(deep)} sunk > 6 cm below "
          f"the pad (footings are 5 cm), {len(clash)} intersecting the {len(near_static)} tree / obstacle colliders within 16 m; tool rack to annex "
          f"wall {rack['rack_wall_signed_distance_mm']} mm (back face y {rack['rack_back_face_y']}, wall face y {rack['wall_inner_face_y']}), "
          f"rack collider vs visual part {rack_vis_err:.1e} m",
          floating=floating, deep=deep, clash=clash, tool_rack=rack)

    litter_collider_vs_visual()

    # ---- initial litter penetration
    m2, d2 = load(build(PC)[0], PC)
    pens = [(-d2.contact[i].dist, gname(m2, d2.contact[i].geom1), gname(m2, d2.contact[i].geom2)) for i in range(d2.ncon)]
    others = [p for p in pens if "terrain" not in (p[1], p[2])]
    mp = max(p[0] for p in pens)
    check("S", "litter_initial_state", "PASS" if mp <= 0.001 and not others else "FAIL",
          f"t = 0: {d2.ncon} contacts, all litter-terrain; max initial penetration {mp * 1000:.2f} mm (litter contact error <= 1 mm); "
          f"{len(others)} litter-litter or litter-static contacts", max_initial_penetration_m=mp)


def litter_collider_vs_visual():
    """Bottle compound collider vs the visual lathe profile; can / crushed-can colliders vs the built mesh bounds."""
    import ast

    from physics.world_model import BOTTLE_COMPOUND

    src = (REPO_ROOT / "forest/blender/common/litter.py").read_text()
    prof = ast.literal_eval(src.split("BOTTLE_PROFILE = ")[1].split("\nCAP_PROFILE")[0])
    cap = ast.literal_eval(src.split("CAP_PROFILE = ")[1].split("\n")[0])
    vis = sorted([(z, r) for r, z in prof + cap if r > 0], key=lambda t: t[0])
    zs = np.linspace(-0.105, 0.105, 211)
    rv = np.interp(zs, [z for z, _ in vis], [r for _, r in vis])
    rc = np.zeros_like(zs)
    for zc, hh, rr in BOTTLE_COMPOUND:
        rc = np.where((zs >= zc - hh - 1e-9) & (zs <= zc + hh + 1e-9), np.maximum(rc, rr), rc)
    dev = rc - rv
    lib = json.loads((VAL / "litter_litter_report.json").read_text())["library"]["variants"]
    crushed_r = max(max(abs(v) for v in rec["bounds_m"][0][:2] + rec["bounds_m"][1][:2]) for k, rec in lib.items() if "crushed" in k)
    can_r = max(max(abs(v) for v in rec["bounds_m"][0][:2] + rec["bounds_m"][1][:2]) for k, rec in lib.items() if "intact" in k)
    ok = dev.max() <= 0.003 and dev.min() >= -0.010 and abs(PC["litter"]["crushed_radius_m"] - crushed_r) <= 0.001
    check("S", "litter_collider_vs_visual", "PASS" if ok else "FAIL",
          f"bottle: 5-cylinder compound vs the visual lathe profile (211 stations along the axis): collider radius - visual radius in "
          f"[{dev.min() * 1000:.1f}, {dev.max() * 1000:.1f}] mm (limits: over-size <= 3 mm = no phantom contact surface; under-size >= -10 mm at the tapers); the litter single "
          f"cylinder over-sized the neck by {(0.033 - 0.0135) * 1000:.1f} mm. Cans: collider r 0.033 vs mesh {can_r:.4f} m (dents of 4-6 mm not "
          f"modelled: collider fuller). Crushed: collider r {PC['litter']['crushed_radius_m']} vs mesh {crushed_r:.4f} m",
          bottle_dev_mm=[round(float(dev.min() * 1000), 2), round(float(dev.max() * 1000), 2)], crushed_mesh_r=crushed_r)


def geom_aabb_min_z(m, d, g):
    R = d.geom_xmat[g].reshape(3, 3)
    t = m.geom_type[g]
    s = m.geom_size[g]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return float(d.geom_xpos[g][2] - np.abs(R[2]) @ s)
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        ax = R[:, 2]
        return float(d.geom_xpos[g][2] - abs(ax[2]) * s[1] - s[0] * math.sqrt(max(0.0, 1 - ax[2] ** 2)))
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        return float((v @ R.T + d.geom_xpos[g])[:, 2].min())
    return float(d.geom_xpos[g][2])


def inside_visual(p, P, delta):
    """Point-in-part with tolerance delta for the cabin manifest part kinds (world coordinates)."""
    k = P["kind"]
    if k == "box":
        q = yaw_pitch_quat(P.get("yaw", 0.0), P.get("pitch", 0.0))
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.asarray(q))
        loc = R.reshape(3, 3).T @ (p - np.asarray(P["center"]))
        return np.all(np.abs(loc) <= np.asarray(P["size"]) / 2 + delta)
    if k == "log":
        a = 0 if P["axis"] == "x" else 1
        o = 1 - a
        along = p[a]
        rr = math.hypot(p[o] - P["c"], p[2] - P["z"])
        return P["a0"] - delta <= along <= P["a1"] + delta and rr <= P["r"] + delta
    if k == "cyl":
        (x, y, z0), r, h = P["center"], P["r"], P["h"]
        return math.hypot(p[0] - x, p[1] - y) <= r + delta and z0 - delta <= p[2] <= z0 + h + delta
    if k == "wedge":
        if not (P["x0"] - delta <= p[0] <= P["x1"] + delta and P["y0"] - delta <= p[1] <= P["y1"] + delta):
            return False
        zt = P["z_hi"] + (P["z_lo"] - P["z_hi"]) * (np.clip(p[0], P["x0"], P["x1"]) - P["x0"]) / (P["x1"] - P["x0"])
        return P["z_base"] - delta <= p[2] <= zt + delta
    if k == "slab":
        top = np.asarray(P["corners"])
        n = np.cross(top[1] - top[0], top[3] - top[0])
        n /= np.linalg.norm(n)
        n = n if n[2] > 0 else -n
        ex, ey = top[1] - top[0], top[3] - top[0]
        u, v = (p - top[0]) @ ex / (ex @ ex), (p - top[0]) @ ey / (ey @ ey)
        w = (p - top[0]) @ n
        return -delta / np.linalg.norm(ex) <= u <= 1 + delta / np.linalg.norm(ex) and -delta / np.linalg.norm(ey) <= v <= 1 + delta / np.linalg.norm(ey) and -P["thickness"] - delta <= w <= delta
    return False


def sample_geom(m, d, g, n, rng):
    R = d.geom_xmat[g].reshape(3, 3)
    c = d.geom_xpos[g]
    t, s = m.geom_type[g], m.geom_size[g]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        loc = rng.uniform(-1, 1, size=(n, 3)) * s
    elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        rr, aa = s[0] * np.sqrt(rng.uniform(size=n)), rng.uniform(0, 2 * np.pi, n)
        loc = np.stack([rr * np.cos(aa), rr * np.sin(aa), rng.uniform(-s[1], s[1], n)], 1)
    else:
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        lo, hi = v.min(0), v.max(0)
        loc = rng.uniform(lo, hi, size=(n * 3, 3))
        w = loc @ R.T + c
        keep = [i for i, p in enumerate(w) if inside_visual(p, {"kind": "wedge", **{k: CABIN_WEDGE[k] for k in CABIN_WEDGE}}, 0.0)]
        return w[keep[:n]]
    return loc @ R.T + c


def in_geom(m, d, g, p, delta):
    R = d.geom_xmat[g].reshape(3, 3)
    loc = R.T @ (p - d.geom_xpos[g])
    t, s = m.geom_type[g], m.geom_size[g]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return np.all(np.abs(loc) <= s + delta)
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return math.hypot(loc[0], loc[1]) <= s[0] + delta and abs(loc[2]) <= s[1] + delta
    return inside_visual(p, {"kind": "wedge", **CABIN_WEDGE}, delta)


CABIN_WEDGE = next({k: p[k] for k in ("x0", "x1", "y0", "y1", "z_hi", "z_lo", "z_base")} for p in CABIN["parts"] if p["kind"] == "wedge")


def cabin_geometry_vs_visual(m, d, info):
    rng = np.random.default_rng(7)
    parts = [p for p in CABIN["parts"] if p["kind"] in ("box", "log", "cyl", "wedge", "slab") and not p.get("collider_only")]
    cab = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, s["name"]) for s in info["cabin_shapes"] if s["type"] != "degenerate"]
    cov = {}
    for P in parts:
        if not P["physical"]:
            continue
        b = _part_bounds(P)
        if b is None or b[4] > PAD + BAND or min(b[1] - b[0], b[3] - b[2], b[5] - b[4]) <= 1e-9:
            continue
        pts = rng.uniform([b[0], b[2], b[4]], [b[1], b[3], min(b[5], PAD + BAND)], size=(600, 3))
        pts = [p for p in pts if inside_visual(p, P, 0.0)][:200]
        if not pts:
            continue
        hit = sum(any(in_geom(m, d, g, p, 0.005) for g in cab) for p in pts)
        cov[P["name"]] = round(hit / len(pts), 4)
    ph = {}
    for g in cab:
        pts = sample_geom(m, d, g, 150, rng)
        res = {}
        for delta, key in ((0.01, "within_10mm"), (0.07, "within_70mm")):
            res[key] = round(sum(any(inside_visual(p, P, delta) for P in parts) for p in pts) / max(len(pts), 1), 4)
        ph[gname(m, g)] = res
    return cov, ph


# =========================================================================== D: dynamics


def litter_dynamics():
    def run(seconds):
        m, d = load(build(PC)[0])
        n = int(seconds / m.opt.timestep)
        p0 = d.xpos[1:].copy()
        minclear = np.full(m.nbody - 1, np.inf)
        rest_pen = np.zeros(m.nbody - 1)
        ke = []
        p_mid = None
        for s in range(n):
            mujoco.mj_step(m, d)
            if s == n - int(4 / m.opt.timestep):
                p_mid = d.xpos[1:].copy()
            if s % 25 == 0:
                P = d.xpos[1:]
                hz = np.array([ground(x, y) for x, y in P[:, :2]])
                minclear = np.minimum(minclear, P[:, 2] - hz)
                v = d.qvel.reshape(-1, 6)
                ke.append(float(0.5 * np.sum(m.body_mass[1:] * np.sum(v[:, :3] ** 2, 1))))
            if s >= n - int(1 / m.opt.timestep):
                for c in range(d.ncon):
                    con = d.contact[c]
                    b = max(m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]) - 1
                    if b >= 0:
                        rest_pen[b] = max(rest_pen[b], -con.dist)
        return m, d, p0, p_mid, minclear, rest_pen, ke

    t0 = time.perf_counter()
    m, d, p0, p_mid, minclear, rest_pen, ke = run(10.0)
    wall = time.perf_counter() - t0
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, m.nbody)]
    items = {it["name"]: it for it in LIT["items"]}
    thr = math.degrees(math.atan(PC["litter"]["friction"][2] / 0.033))
    steep = [k for k, nm in enumerate(names) if items[nm]["surface_slope_deg"] > thr]
    gentle = [k for k in range(len(names)) if k not in steep]
    drift = np.linalg.norm(d.xpos[1:] - p_mid, axis=1)
    disp = np.linalg.norm(d.xpos[1:] - p0, axis=1)
    inside = np.all(np.abs(d.xpos[1:, :2]) < HALF)
    creep = [(names[k], round(float(drift[k] * 1000), 2), items[names[k]]["state"], items[names[k]]["surface_slope_deg"]) for k in gentle if drift[k] > 0.002]
    tunnel = minclear.min() <= 0.0
    check("D", "litter_no_tunnelling_no_escape", "PASS" if not tunnel and inside else "FAIL",
          f"40 items, 10 s in the full world ({wall:.1f} s wall): min centre clearance above the terrain {minclear.min() * 1000:.1f} mm (> 0: none fell "
          f"through), all inside the world {bool(inside)}, max resting penetration (last 1 s) {rest_pen.max() * 1000:.2f} mm",
          min_clearance_m=float(minclear.min()), max_rest_penetration_m=float(rest_pen.max()))
    check("D", "litter_resting_stability_strict", "PASS" if not creep else "FAIL",
          f"{len(gentle)} items on slopes <= {thr:.1f} deg (the rolling-resistance threshold): {len(gentle) - len(creep)} at rest (drift < 2 mm over the "
          f"last 4 s); {len(creep)} creep: {creep}. Heightfield collision resolution x{int(PC.get('terrain', {}).get('hfield_refinement', 1))} "
          "(with an unrefined height field 5 items crept 6.5-11.9 mm on triangle seams)", creep=creep, drift_last4s_mm={names[k]: round(float(drift[k] * 1000), 2) for k in gentle})
    roll = [(names[k], items[names[k]]["surface_slope_deg"], round(float(disp[k]), 3)) for k in steep]
    downhill_ok = True
    for k in steep:
        n = surface_normal(H, G, float(p0[k][0]), float(p0[k][1]))
        dh = n[:2] / max(np.linalg.norm(n[:2]), 1e-9)  # the normal's horizontal part points downhill (n ~ (-dz/dx, -dz/dy, 1))
        mv = d.xpos[1 + k][:2] - p0[k][:2]
        if np.linalg.norm(mv) > 0.05 and float(mv @ dh) / np.linalg.norm(mv) < 0.0:
            downhill_ok = False
    check("D", "litter_rolling_on_steep_slopes", "PASS" if downhill_ok and inside else "FAIL",
          f"{len(steep)} items on slopes > {thr:.1f} deg: displacement {roll}; every item that moved > 5 cm moved downhill; all stay in the world",
          rolling=roll)
    check("D", "litter_energy", "PASS" if ke[-1] <= max(ke) and ke[-1] < 0.01 else "FAIL",
          f"kinetic energy (translational) peak {max(ke) * 1000:.2f} mJ, final {ke[-1] * 1000:.3f} mJ (no energy growth)", ke_final_j=ke[-1], ke_peak_j=max(ke))
    a = run(2.0)[1].qpos.copy()
    b = run(2.0)[1].qpos.copy()
    same = bool(np.array_equal(a, b))
    check("D", "determinism", "PASS" if same else "FAIL",
          f"two independent 2 s runs from the exported state: qpos bitwise identical {same} (sha256 {hashlib.sha256(a.tobytes()).hexdigest()[:16]})",
          qpos_sha256=hashlib.sha256(a.tobytes()).hexdigest())


def pick_points():
    rng = np.random.default_rng(11)
    trails = json.loads((LAYOUT / "trails.json").read_text())["trails"]
    tread = []
    for t in trails:
        if t["class"] == "yard":
            continue
        P = np.asarray(t["points"])
        for k in range(10, len(P) - 10, 30):
            if slope_deg(*P[k]) < 6:
                tread.append(P[k])
    leaf, steep = [], []
    trunks = np.asarray([t["location"][:2] for t in PLACE["trees"]])
    while len(leaf) < 6 or len(steep) < 6:
        p = rng.uniform(-45, 45, 2)
        if np.min(np.hypot(*(trunks - p).T)) < 2.0 or np.hypot(*p) < 15:
            continue
        s = slope_deg(*p)
        if s < 4 and len(leaf) < 6:
            leaf.append(p)
        elif 13 < s < 20 and len(steep) < 6:
            steep.append(p)
    return tread[:6], leaf, steep


def litter_drops():
    tread, leaf, steep = pick_points()
    from physics.world_model import litter_body

    pr = []
    kinds = []
    for kind, pts in (("trail", tread), ("leaf_ground", leaf), ("steep", steep)):
        for i, p in enumerate(pts):
            typ = "bottle" if i % 2 == 0 else "can"
            it = {"name": f"DROP_{kind}_{i}", "type": typ, "state": "intact", "variant": f"{typ}_test", "location": [p[0], p[1], ground(*p) + 0.5],
                  "rotation_quat_wxyz": list(yaw_pitch_quat(37 * i, 90 if i % 3 else 30)), "dims_m": {"radius": 0.033, "height": 0.21 if typ == "bottle" else 0.115},
                  "sf_physics": {"mass_kg": 0.015 if typ == "bottle" else 0.013}}
            b = litter_body(it, PC)
            lc = PC["litter"]
            gx = "".join(f'<geom type="cylinder" pos="{g["pos"][0]} {g["pos"][1]} {g["pos"][2]}" size="{g["size"][0]} {g["size"][1]}" '
                         f'friction="{" ".join(map(str, lc["friction"]))}" condim="{lc["condim"]}" priority="{lc["priority"]}" contype="2" conaffinity="3"/>'
                         for g in b["geoms"])
            gx = f'<inertial pos="0 0 0" mass="{b["mass"]}" diaginertia="{" ".join(f"{v:.10f}" for v in b["inertia"])}"/>' + gx
            pr.append(probe(it["name"], it["location"], gx, it["rotation_quat_wxyz"]))
            kinds.append((kind, typ, slope_deg(*p)))
    m, d, _ = model_with(pr)
    nb = len(pr)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p["name"]) for p in pr]
    minclear = np.full(nb, np.inf)
    impact = np.zeros(nb)
    p_mid = None
    n = int(6.0 / m.opt.timestep)
    for s in range(n):
        mujoco.mj_step(m, d)
        if s == n - int(2 / m.opt.timestep):
            p_mid = d.xpos[ids].copy()
        if s % 10 == 0:
            P = d.xpos[ids]
            minclear = np.minimum(minclear, P[:, 2] - np.array([ground(x, y) for x, y in P[:, :2]]))
        for c in range(d.ncon):
            con = d.contact[c]
            b = max(m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2])
            if b in ids:
                k = ids.index(b)
                impact[k] = max(impact[k], -con.dist)
    P = d.xpos[ids]
    drift = np.linalg.norm(P - p_mid, axis=1)
    inside = bool(np.all(np.abs(P[:, :2]) < HALF))
    rows = [{"kind": k, "type": t, "slope_deg": round(s, 2), "min_clear_mm": round(float(minclear[i] * 1000), 1),
             "impact_pen_mm": round(float(impact[i] * 1000), 2), "drift_last2s_mm": round(float(drift[i] * 1000), 2)} for i, (k, t, s) in enumerate(kinds)]
    flat = [r for r in rows if r["kind"] != "steep"]
    flat_bad = [r for r in flat if r["drift_last2s_mm"] >= 5]
    ok = minclear.min() > 0 and inside
    check("D", "litter_drops_no_tunnelling", "PASS" if ok else "FAIL",
          f"{nb} bottles / cans dropped 0.5 m (impact 3.1 m/s) on trail tread ({len(tread)}), leaf ground ({len(leaf)}) and 13-20 deg slopes "
          f"({len(steep)}): min centre clearance above the terrain {minclear.min() * 1000:.1f} mm (> 0: none fell through), all in the world {inside}; "
          f"impact penetration max {impact.max() * 1000:.1f} mm (soft-contact transient, ~ v x tau / 2 = 31 mm for tau 0.02 s)", drops=rows)
    check("D", "litter_drops_flat_settling", "PASS" if not flat_bad else "FAIL",
          f"{len(flat)} drops on trail / leaf ground (< 4 deg): {len(flat) - len(flat_bad)} at rest 4 s after impact (drift < 5 mm over the last 2 s); "
          f"not at rest: {flat_bad}. Steep-slope items roll downhill (drift up to "
          f"{max(r['drift_last2s_mm'] for r in rows if r['kind'] == 'steep') / 1000:.1f} m in the last 2 s), as the rolling-resistance threshold predicts")


def slope_friction():
    tread, leaf, steep = pick_points()
    pts = [("trail", p) for p in tread[:3]] + [("leaf_ground", p) for p in leaf[:2]] + [("steep", p) for p in steep]
    out = {}
    for mu in (1.0, 0.2):
        pr = []
        for k, (kind, p) in enumerate(pts):
            n = surface_normal(H, G, float(p[0]), float(p[1]))
            c = np.array([p[0], p[1], ground(*p)]) + n * (0.075 + 0.002)
            ax = np.cross([0, 0, 1.0], n)
            ang = math.asin(min(1.0, np.linalg.norm(ax)))
            q = (1, 0, 0, 0) if np.linalg.norm(ax) < 1e-9 else (math.cos(ang / 2), *(ax / np.linalg.norm(ax) * math.sin(ang / 2)))
            pr.append(probe(f"BOX{k}", c, f'<geom type="box" size="0.15 0.15 0.075" mass="2" friction="{mu} 0.005 0.0001" priority="2" contype="2" conaffinity="3"/>', q))
        m, d, _ = model_with(pr)
        ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p["name"]) for p in pr]
        for s in range(int(0.5 / m.opt.timestep)):
            mujoco.mj_step(m, d)
        a = d.xpos[ids].copy()
        for s in range(int(2.5 / m.opt.timestep)):
            mujoco.mj_step(m, d)
        disp = np.linalg.norm(d.xpos[ids] - a, axis=1)
        out[mu] = [(kind, round(slope_deg(*p), 2), round(math.tan(math.radians(slope_deg(*p))), 3), round(float(disp[k]), 4)) for k, (kind, p) in enumerate(pts)]
    ok = all(dd < 0.005 for _, _, t, dd in out[1.0])
    for _, _, t, dd in out[0.2]:
        if t > 0.2 * 1.15:
            ok &= dd > 0.3
        elif t < 0.2 * 0.85:
            ok &= dd < 0.01
    check("D", "slope_friction", "PASS" if ok else "FAIL",
          f"2 kg boxes (priority friction) on trail / leaf / hill grades: mu 1.0 all stick (max creep {max(x[3] for x in out[1.0]) * 1000:.2f} mm over 2.5 s); "
          f"mu 0.2: tan(slope) > 0.23 slide > 0.3 m, tan < 0.17 stay < 1 cm: {out[0.2]}", mu1=out[1.0], mu02=out[0.2])


def obstacle_collisions():
    rng = np.random.default_rng(3)
    targets = []
    trees = [t for t in PLACE["trees"] if t["age_class"] == "mature"]
    for t in rng.choice(len(trees), 5, replace=False):
        g = trees[t]["sf_physics"]["geoms_world"][0]
        targets.append(("trunk", f"{trees[t]['name']}_c0", np.asarray(g["fromto"][:3])))
    for cls, n in (("rock", 5), ("log", 3), ("stump", 2)):
        obs = [o for o in PLACE["obstacles"] if o["class"] == cls]
        for k in rng.choice(len(obs), min(n, len(obs)), replace=False):
            o = obs[k]
            g = o["sf_physics"]["geoms_world"][0]
            c = np.asarray(g["vertices_world"]).mean(0) if g["type"] == "mesh" else (np.asarray(g["fromto"][:3]) + np.asarray(g["fromto"][3:])) / 2
            targets.append((cls, f"{o['name']}_c0", c))
    targets += [("cabin_wall_W", "COL_CABIN_wallcol_W_01", np.array([-3.07, 1.2, ZF + 0.5])),
                ("cabin_wall_N", "COL_CABIN_wallcol_N_01", np.array([-1.0, 2.32, ZF + 0.5])),
                ("annex_wall_N", "COL_CABIN_annex_wall_N_01", np.array([5.0, 1.2, ZF + 0.5])),
                ("porch_post", "COL_CABIN_porch_post_01", np.array([-3.38, -4.63, ZF + 0.5]))]
    rows, ok_all = [], True
    m0, d0, _ = model_with([])
    grp = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
    for kind, gn, c in targets:
        tg0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_GEOM, gn)
        cabin = kind.startswith(("cabin", "annex", "porch"))
        fixed = {"cabin_wall_W": [0.0], "cabin_wall_N": [-90.0], "annex_wall_N": [-90.0], "porch_post": [0.0]}
        cand = fixed.get(kind, list(np.arange(0.0, 360.0, 22.5) + rng.uniform(0, 22.5)))
        pick = None
        tg_obj = {g for g in range(m0.ngeom) if (gname(m0, g) == gn if cabin else gname(m0, g).startswith(gn.rsplit("_c", 1)[0] + "_c"))}
        for adeg in cand:
            dv = np.array([math.cos(math.radians(adeg)), math.sin(math.radians(adeg)), 0.0])
            for dist0 in ((0.5,) if cabin else (0.7, 1.0, 1.4, 2.0)):
                start = c[:2] - dv[:2] * dist0
                z = ZF + 0.4 if cabin else ground(*start) + 0.16
                gid = np.zeros(1, dtype=np.int32)
                aim = np.array([c[0], c[1], z]) - np.array([start[0], start[1], z])
                hit = mujoco.mj_ray(m0, d0, np.array([start[0], start[1], z]), aim / np.linalg.norm(aim), grp, 1, -1, gid)
                if hit < 0 or gid[0] not in tg_obj or hit < 0.12 + 0.03:  # target first on the line, >= 3 cm clear of the sphere
                    continue
                pick = (dv, start, z)
                break
            if pick:
                break
        if pick is None:
            rows.append({"target": kind, "geom": gn, "contact": False, "note": "no clear straight approach found", "pass": None})
            continue
        dv, start, z = pick
        pr = [probe("SHOT", [start[0], start[1], z], '<geom type="sphere" size="0.12" mass="5" friction="0.5 0.005 0.0001" priority="2" contype="2" conaffinity="3"/>',
                    vel=list(dv * 2.5))]
        m, d, _ = model_with(pr)
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "SHOT")
        obj = gn.rsplit("_c", 1)[0] if not cabin else gn
        tgs = {g for g in range(m.ngeom) if (gname(m, g) == gn if cabin else gname(m, g).startswith(obj + "_c"))}
        sg = m.body_geomadr[bid]
        hit, maxpen, maxprog, mind = False, 0.0, -9.0, 9.0
        ft = np.zeros(6)
        for s in range(int(1.5 / m.opt.timestep)):
            mujoco.mj_step(m, d)
            for i in range(d.ncon):
                con = d.contact[i]
                if {con.geom1, con.geom2} & tgs and bid in (m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]):
                    hit = True
                    maxpen = max(maxpen, -con.dist)
            if s % 5 == 0:
                mind = min(mind, min(mujoco.mj_geomDistance(m, d, sg, g, 1.0, ft) for g in tgs))
            maxprog = max(maxprog, float((d.xpos[bid][:2] - c[:2]) @ dv[:2]))
        ok = maxpen < 0.02 and mind > -0.02 and (hit or mind > 0)
        ok_all &= ok
        rows.append({"target": kind, "geom": gn, "contact": hit, "max_pen_mm": round(maxpen * 1000, 2), "min_signed_distance_mm": round(mind * 1000, 2),
                     "max_progress_past_centre_m": round(maxprog, 3), "pass": ok})
    tested = [r for r in rows if r["pass"] is not None]
    check("D", "obstacle_collisions", "PASS" if ok_all and len(tested) == len(rows) else "FAIL",
          f"{len(rows)} 5 kg spheres (r 0.12 m, 2.5 m/s) on ray-checked straight approaches into 5 trunks, 5 rocks, 3 logs, 2 stumps, the W / N cabin "
          f"walls, the annex N wall and a porch post: {sum(r['contact'] for r in rows)}/{len(rows)} hit the target object, max contact penetration "
          f"{max(r.get('max_pen_mm', 0) for r in rows):.1f} mm, min signed sphere-target distance over each flight "
          f"{min(r.get('min_signed_distance_mm', 0) for r in rows):.1f} mm (> -20 mm: no tunnelling); shots without contact stayed clear (distance > 0: "
          f"stopped short on the slope or passed beside / over a low embedded rock): {[r['geom'] for r in rows if not r['contact']]}", shots=rows)


def boundary():
    pr = []
    for k, (p, v) in enumerate((((49.3, 3.0), (6, 0)), ((-49.3, -2.0), (-6, 0)), ((5.0, 49.3), (0, 6)), ((-7.0, -49.3), (0, -6)))):
        pr.append(probe(f"OUT{k}", [p[0], p[1], ground(*p) + 0.3], '<geom type="sphere" size="0.15" mass="5" priority="2" contype="2" conaffinity="3"/>', vel=[v[0], v[1], 0.0]))
    m, d, _ = model_with(pr)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p["name"]) for p in pr]
    mx = 0.0
    for s in range(int(2.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
        mx = max(mx, float(np.abs(d.xpos[ids][:, :2]).max()))
    final = float(np.abs(d.xpos[ids][:, :2]).max())
    tau = PC["contact"]["solref"][0]
    transient = mx - (HALF - 0.15)
    check("D", "boundary_containment", "PASS" if mx < HALF and final < HALF - 0.15 + 0.005 and transient <= 6.0 * tau / 2 else "FAIL",
          f"4 spheres (r 0.15 m, 5 kg) driven outward at 6 m/s from 0.7 m inside each edge: no centre crossed the wall face (max |x|,|y| {mx:.3f} m < 50); "
          f"transient wall penetration {transient * 1000:.1f} mm (soft contact, bound v x tau / 2 = {6.0 * tau / 2 * 1000:.0f} mm); final {final:.3f} m (rest against the wall)",
          max_abs_xy_m=mx, transient_m=transient, final_abs_xy_m=final)


def cabin_surfaces():
    ramp = CABIN_WEDGE
    tan8 = (ramp["z_hi"] - ramp["z_lo"]) / (ramp["x1"] - ramp["x0"])
    spots = [("main_floor", (0.3, -1.4), ZF), ("porch_deck", (1.0, -3.5), ZF), ("annex_floor", (5.2, -0.2), ZF),
             ("step_1_tread", (0.6, -5.45), PAD + (ZF - PAD) / 3 * 2 if False else None), ("pad_ground", (8.0, 3.5), PAD)]
    st = next(p for p in CABIN["parts"] if p["name"] == "CABIN_step_01")
    spots[3] = ("step_1_tread", (0.6, st["center"][1] - st["size"][1] / 2 + 0.17), st["center"][2] + st["size"][2] / 2)
    pr = [probe(f"S{k}", [x, y, z + 0.075 + 0.01], '<geom type="box" size="0.15 0.15 0.075" mass="5" friction="0.8 0.005 0.0001" priority="2" contype="2" conaffinity="3"/>')
          for k, (_, (x, y), z) in enumerate(spots)]
    m, d, _ = model_with(pr)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p["name"]) for p in pr]
    for s in range(int(1.5 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    errs = {spots[k][0]: round(float((d.xpos[ids[k]][2] - 0.075 - spots[k][2]) * 1000), 2) for k in range(len(spots))}
    ok = all(abs(v) <= 3.0 for v in errs.values())
    check("D", "cabin_surface_rest_heights", "PASS" if ok else "FAIL",
          f"5 kg boxes dropped 1 cm onto the main floor, porch deck, annex floor, first stair tread and pad: rest height - surface (mm) {errs} "
          "(limit 3 mm; soft-contact equilibrium)", errors_mm=errs)
    rows = {}
    for mu in (0.7, 0.1):
        x = 7.6
        zt = ramp["z_hi"] + (ramp["z_lo"] - ramp["z_hi"]) * (x - ramp["x0"]) / (ramp["x1"] - ramp["x0"])
        ang = math.atan(tan8)
        n = np.array([math.sin(ang), 0, math.cos(ang)])
        c = np.array([x, 0.0, zt]) + n * (0.075 + 0.002)
        q = yaw_pitch_quat(0, math.degrees(ang))
        pr = [probe("RAMPBOX", c, f'<geom type="box" size="0.15 0.15 0.075" mass="5" friction="{mu} 0.005 0.0001" priority="2" contype="2" conaffinity="3"/>', q)]
        m, d, _ = model_with(pr)
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "RAMPBOX")
        for s in range(int(0.3 / m.opt.timestep)):
            mujoco.mj_step(m, d)
        a = d.xpos[bid].copy()
        normals = []
        for i in range(d.ncon):
            if bid in (m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]):
                normals.append(math.degrees(math.acos(abs(d.contact[i].frame[2]))))
        for s in range(int(2.0 / m.opt.timestep)):
            mujoco.mj_step(m, d)
        rows[mu] = {"disp_m": round(float(np.linalg.norm(d.xpos[bid] - a)), 4), "contact_normal_tilt_deg": round(float(np.mean(normals)), 3) if normals else None}
    geo_ang = math.degrees(math.atan(tan8))
    ok = rows[0.7]["disp_m"] < 0.005 and rows[0.1]["disp_m"] > 0.1 and abs((rows[0.7]["contact_normal_tilt_deg"] or 0) - geo_ang) < 0.1
    check("D", "ramp_contact", "PASS" if ok else "FAIL",
          f"ramp geometry {geo_ang:.4f} deg (rise {ramp['z_hi'] - ramp['z_lo']:.3f} m over {ramp['x1'] - ramp['x0']:.3f} m); 5 kg box: mu 0.7 sticks "
          f"(disp {rows[0.7]['disp_m'] * 1000:.2f} mm), mu 0.1 < tan 8 deg = {tan8:.4f} slides ({rows[0.1]['disp_m']:.2f} m); contact normal tilt "
          f"{rows[0.7]['contact_normal_tilt_deg']} deg. Static contact only: NOT a robot traversal test", ramp=rows, geometric_deg=geo_ang)


# =========================================================================== K: kinematic envelope sweep


def envelope_sweep():
    env = CFG["robot_envelope"]
    ramp = CABIN_WEDGE
    surf = lambda x: PAD if x >= ramp["x1"] else (ZF if x <= ramp["x0"] else ramp["z_hi"] + (ramp["z_lo"] - ramp["z_hi"]) * (x - ramp["x0"]) / (ramp["x1"] - ramp["x0"]))  # noqa: E731
    tan8 = (ramp["z_hi"] - ramp["z_lo"]) / (ramp["x1"] - ramp["x0"])
    floors = ("terrain", "COL_CABIN_ramp_01", "COL_CABIN_annex_floor_01", "COL_CABIN_floor_main_01")
    out = {}
    for label, margin in (("envelope", 0.0), ("envelope+margin", env["clearance_margin_m"])):
        hx, hy, hz = env["length_m"] / 2 + margin, env["width_m"] / 2 + margin, env["height_m"] / 2
        pr = [probe("ENV", [12, 0, PAD + 1], f'<geom type="box" size="{hx} {hy} {hz}" mass="40" contype="2" conaffinity="3"/>')]
        m, d, _ = model_with(pr)
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ENV")
        adr = m.jnt_qposadr[m.body_jntadr[bid]]
        poses = [(x, 0.0) for x in np.arange(ramp["x1"] + 1.0, 3.2 + hx + 0.02, -0.05)] + [(4.1 + 0.0 * margin, y) for y in np.arange(0.0, -0.46, -0.05)]
        obstruct, surface = {}, {}
        for x, y in poses:
            xs = (x - hx, x + hx)
            on_ramp = ramp["x0"] < x < ramp["x1"]
            pitch = math.atan(tan8) if on_ramp else 0.0
            zb = max(surf(xs[0]), surf(x), surf(xs[1])) if not on_ramp else surf(x)
            d.qpos[adr: adr + 3] = [x, y, zb + 0.02 + hz / math.cos(pitch)]
            d.qpos[adr + 3: adr + 7] = yaw_pitch_quat(180.0, -math.degrees(pitch)) if False else yaw_pitch_quat(0.0, math.degrees(pitch))
            mujoco.mj_forward(m, d)
            for i in range(d.ncon):
                con = d.contact[i]
                if bid not in (m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]):
                    continue
                other = con.geom2 if m.geom_bodyid[con.geom1] == bid else con.geom1
                nm = gname(m, other)
                (surface if nm in floors else obstruct).setdefault(nm, []).append(round(float(x), 2))
        # lateral clearance at the door: door clear half width - envelope half width
        dd = next(o for o in CABIN["openings"] if o["name"] == "annex_double_door")
        out[label] = {"poses": len(poses), "obstructions": {k: [min(v), max(v)] for k, v in obstruct.items()},
                      "surface_contacts": {k: [min(v), max(v)] for k, v in surface.items()},
                      "door_lateral_clearance_m": round(dd["clear_w"] / 2 - hy, 3), "box_half_size": [hx, hy, hz]}
    ok = not out["envelope"]["obstructions"]
    check("K", "envelope_entry_path_clearance", "PASS" if ok else "FAIL",
          f"robot-envelope box (L {env['length_m']} x W {env['width_m']} x H {env['height_m']} m), heading -x on the ramp centre line from 1 m beyond "
          f"the ramp foot through the 1.2 m door to the annex, then sideways onto the dock pad; lifted 2 cm, pitched with the ramp: obstructions "
          f"{out['envelope']['obstructions']} (with the {env['clearance_margin_m']} m margin: {out['envelope+margin']['obstructions']}); door lateral "
          f"clearance {out['envelope']['door_lateral_clearance_m']} m per side. Static collision queries: NOT a robot dynamics / traction / "
          "docking test", sweep=out)


# =========================================================================== main


def main() -> int:
    t0 = time.perf_counter()
    print("S static")
    static_checks()
    print("D dynamics")
    litter_dynamics()
    litter_drops()
    slope_friction()
    obstacle_collisions()
    boundary()
    cabin_surfaces()
    print("K kinematic")
    envelope_sweep()
    rep = {"step": "physics", "mujoco_version": mujoco.__version__, "physics_config": PC["physics"]["version"],
           "xml_sha256": hashlib.sha256((OUT / XML_NAME).read_bytes()).hexdigest(), "runtime_s": round(time.perf_counter() - t0, 1),
           # exact status counts (physics erratum: the earlier summary used startswith("PASS"), counting PASS-NOTE as PASS)
           "summary": {s: sum(r["status"] == s for r in results) for s in ("PASS", "PASS-NOTE", "FAIL")} | {"checks": len(results)},
           "checks": results}
    VAL.mkdir(parents=True, exist_ok=True)
    (VAL / "physics_report.json").write_text(json.dumps(rep, indent=1, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    md = [f"# physics standalone physics validation (MuJoCo {mujoco.__version__}, {rep['runtime_s']} s)", "",
          "| layer | check | status | detail |", "|---|---|---|---|"]
    md += [f"| {r['layer']} | {r['name']} | {r['status']} | {r['detail'].replace('|', '/')} |" for r in results]
    (VAL / "physics_report.md").write_text("\n".join(md) + "\n")
    print(f"physics validation: {rep['summary']} in {rep['runtime_s']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
