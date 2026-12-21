#!/usr/bin/env python3
"""Write the forest as a MuJoCo scene.

    uv run python scripts/export_physics_world.py

Writes physics/exports/world/{forest_world.xml, terrain_hfield_x4.bin, physics_manifest.json}. The manifest lists what is in the scene, the
values used and the hashes of all inputs and outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from anywhere

from physics.world_model import CABIN, CFG, HFIELD, LAYOUT, LITTER, OUT, PHYS, XML_NAME, build, load_physics_config, sha, write_ground


def main() -> int:
    pc = load_physics_config()
    hname = write_ground().name
    xml, info = build(pc)
    (OUT / XML_NAME).write_text(xml)
    m = mujoco.MjModel.from_xml_path(str(OUT / XML_NAME))  # compile from the files on disk, as a consumer would
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    lit_mass = sum(b["mass"] for b in info["litter_bodies"])
    man = {
        "schema": "saving_forest.physics/1", "version": pc["physics"]["version"],
        "physics_config_sha256": sha(CFG),
        "inputs": {"heightfield_bin": sha(PHYS / HFIELD), "heightfield_json": sha(LAYOUT / "heightfield.json"),
                   "placements": sha(LAYOUT / "placements.json"), "cabin_manifest": sha(CABIN), "litter_manifest": sha(LITTER)},
        "outputs": {"xml": sha(OUT / XML_NAME), "hfield_copy": sha(OUT / HFIELD), "hfield_used": hname, "hfield_used_sha256": sha(OUT / hname)},
        "hfield_copy_identical": sha(OUT / HFIELD) == sha(PHYS / HFIELD),
        "mujoco_version": mujoco.__version__,
        "model": {"ngeom": m.ngeom, "nbody": m.nbody, "nq": m.nq, "nv": m.nv, "nmesh": m.nmesh, "contacts_at_t0": d.ncon},
        "counts": info["counts"],
        "litter": {"bodies": len(info["litter_bodies"]), "total_mass_kg": round(lit_mass, 4),
                   "geoms": sum(len(b["geoms"]) for b in info["litter_bodies"]),
                   "per_item": [{k: b[k] for k in ("name", "type", "state", "mass", "inertia", "com")} | {"geoms": b["geoms"]} for b in info["litter_bodies"]]},
        "cabin_colliders": [{k: v for k, v in s.items() if k != "vertices"} for s in info["cabin_shapes"]],
        "boundary": {"inner_faces_m": 50.0, "top_z_m": info["boundary_top_z"], "bottom_z_m": info["boundary_bottom_z"]},
        "parameters": pc,
        "frame": "Z up, +X east, +Y north, metres; identical to Blender and the numpy layout",
        "scope": "the forest without a robot",
    }
    (OUT / "physics_manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True, default=float) + "\n")
    print(json.dumps({k: man[k] for k in ("model", "counts")}, indent=1), "\nlitter", man["litter"]["bodies"], "bodies,",
          man["litter"]["total_mass_kg"], "kg; hfield copy identical:", man["hfield_copy_identical"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
