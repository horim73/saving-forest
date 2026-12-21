#!/usr/bin/env python3
"""Standalone MuJoCo check of each tree variant's collider metadata (no world, no terrain).

    uv run python scripts/check_tree_colliders.py [birch_v01 ...]

For every variant: a flat plane + the variant's static capsule colliders (tree-local frame, exactly as
in tree.json / asset_catalog.json). Tests:
  * the model compiles;
  * a 0.15 m sphere and a 0.3 m box (free bodies) driven horizontally at the trunk from 8 directions at
    0.4-0.6 m height make contact with a tree geom and never end up on the far side (no pass-through);
  * contact normal points away from the trunk axis.
Writes forest/exports/validation/trees/<variant>_colliders.xml and colliders_mujoco.json.
Canonical physics/exports/** is never touched.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
TREES = REPO / "forest" / "exports" / "trees"
OUT = REPO / "forest" / "exports" / "validation" / "trees"


def xml_for(rec: dict, body: str, start, vel_dir) -> str:
    geoms = []
    for i, g in enumerate(rec["mujoco"]["geoms"]):
        ft = " ".join(f"{v:.5f}" for v in g["fromto"])
        fr = " ".join(str(v) for v in g["friction"])
        geoms.append(f'<geom name="tree_{i}" type="capsule" fromto="{ft}" size="{g["size"][0]:.5f}" friction="{fr}" '
                     f'contype="{g["contype"]}" conaffinity="{g["conaffinity"]}" rgba="0.6 0.4 0.2 1"/>')
    shape = '<geom name="probe" type="sphere" size="0.15" mass="2.0" friction="0.02 0.005 0.0001"/>' if body == "sphere" else \
            '<geom name="probe" type="box" size="0.15 0.15 0.15" mass="4.0" friction="0.02 0.005 0.0001"/>'
    sx, sy, sz = start
    return f"""<mujoco model="{rec['id']}_colliders">
  <option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="ground" type="plane" size="20 20 0.1" friction="0.02 0.005 0.0001"/>  <!-- low: probes must reach the trunk -->
    {chr(10).join('    ' + g for g in geoms)}
    <body name="probe" pos="{sx:.4f} {sy:.4f} {sz:.4f}">
      <freejoint/>
      {shape}
    </body>
  </worldbody>
</mujoco>
"""


def run(rec: dict) -> dict:
    tree_geoms = len(rec["mujoco"]["geoms"])
    base = np.array(rec["colliders"][0]["fromto"][:3])  # trunk base (axis)
    results = []
    ok = True
    for body in ("sphere", "box"):
        for k in range(8):
            az = 2 * math.pi * k / 8
            d = np.array([math.cos(az), math.sin(az), 0.0])
            z = 0.4 if body == "sphere" else 0.6
            start = np.array([base[0], base[1], 0.0]) + d * 1.6 + np.array([0, 0, z])
            xml = xml_for(rec, body, start, -d)
            m = mujoco.MjModel.from_xml_string(xml)
            dat = mujoco.MjData(m)
            dat.qvel[:3] = -d * 3.0  # 3 m/s toward the trunk
            gid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"tree_{i}") for i in range(tree_geoms)]
            pid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "probe")
            hit, n_ok = False, True
            min_signed = np.inf
            for _ in range(1000):
                mujoco.mj_step(m, dat)
                pos = dat.qpos[:3]
                rel = pos[:2] - base[:2]
                min_signed = min(min_signed, float(rel @ d[:2]))  # < 0 would mean the probe crossed the axis
                for c in dat.contact[: dat.ncon]:
                    if pid in (c.geom1, c.geom2) and (c.geom1 in gid or c.geom2 in gid):
                        hit = True
                        nrm = np.array(c.frame[:3]) * (1 if c.geom2 == pid else -1)  # normal toward the probe
                        if float(nrm[:2] @ d[:2]) < 0.2:
                            n_ok = False
            passed = hit and min_signed > 0.0 and n_ok
            ok &= passed
            results.append({"probe": body, "azimuth_deg": 45 * k, "contact": hit, "min_signed_axis_dist_m": round(min_signed, 4),
                            "normal_outward": n_ok, "pass": passed})
        if body == "sphere":
            (OUT / f"{rec['id']}_colliders.xml").write_text(xml_for(rec, body, start, -d))
    return {"variant": rec["id"], "n_tree_geoms": tree_geoms, "compiled": True, "all_pass": ok, "probes": results,
            "mujoco_version": mujoco.__version__}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    vids = sys.argv[1:] or sorted(p.name for p in TREES.iterdir() if (p / "tree.json").exists())
    report = {}
    ok = True
    for vid in vids:
        rec = json.loads((TREES / vid / "tree.json").read_text())
        r = run(rec)
        report[vid] = r
        ok &= r["all_pass"]
        n_pass = sum(p["pass"] for p in r["probes"])
        print(f"{vid}: {r['n_tree_geoms']} capsules, {n_pass}/{len(r['probes'])} probe runs pass (contact, no pass-through, outward normal)")
    (OUT / "colliders_mujoco.json").write_text(json.dumps(report, indent=1) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
