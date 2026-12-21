"""Populate the world .blend with the trees of placements.json.

Run (headless, after scripts/generate_placements.py):
    "$BLENDER" -b --factory-startup --python forest/blender/build_forest.py

Opens forest/blender/saving_forest_world.blend (the base scene world: terrain, backdrop, skirt, lighting, cameras),
replaces the contents of 20_Trees with one collection-instance empty per placement (20_Trees_Canopy,
20_Trees_Young) and, from obstacle, the contents of 30_Obstacles with rock / log / stump instances linked from
forest/assets/library/obstacles.blend (30_Obstacles_Rocks/_Logs/_Stumps), and saves it back. Nothing else in the scene is modified; the canonical terrain is verified
before saving (vertex z == heightfield). The base scene file is copied once to
forest/exports/archive/before_forest/saving_forest_world.blend before the first placement save.

Outputs:
    forest/blender/saving_forest_world.blend         (populated)
    forest/exports/validation/forest_forest_report.json (transform / ground / library checks, budgets)
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "."))

from forest.blender.common.collections import scaffold_all  # noqa: E402
from forest.blender.common.forest import (  # noqa: E402
    clear_trees,
    load_placements,
    obstacle_objects,
    populate,
    populate_obstacles,
    tree_objects,
    verify_ground,
    verify_obstacles,
    verify_transforms,
)
from forest.blender.common.terrain import measure_vertex_z  # noqa: E402
from forest.worldgen.io import heightfield_hash  # noqa: E402

LAYOUT = REPO / "forest" / "exports" / "layout"
WORLD = REPO / "forest" / "blender" / "saving_forest_world.blend"
BACKUP = REPO / "forest" / "exports" / "archive" / "before_forest" / "saving_forest_world.blend"
REPORT = REPO / "forest" / "exports" / "validation" / "forest_forest_report.json"


def main() -> int:
    t0 = time.perf_counter()
    if not BACKUP.exists():
        BACKUP.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(WORLD, BACKUP)
        print(f"  backed up the base scene world to {BACKUP.relative_to(REPO)}")
    bpy.ops.wm.open_mainfile(filepath=str(WORLD))
    H = np.load(LAYOUT / "heightfield.npy")
    meta = json.loads((LAYOUT / "heightfield.json").read_text())
    doc = load_placements()
    report: dict = {"step": "placement", "pass": True, "issues": []}
    if doc["heightfield_sha16"] != meta["heightfield_sha16"] or heightfield_hash(H) != meta["heightfield_sha16"]:
        raise SystemExit("placements.json / layout heightfield mismatch: regenerate placements")
    terrain = bpy.data.objects["Terrain_Visual"]
    vz_err = float(np.max(np.abs(measure_vertex_z(terrain).astype(np.float64) - H.astype(np.float64))))
    report["terrain_vertex_z_max_err_m"] = vz_err
    if vz_err > 1e-5:
        report["pass"] = False
        report["issues"].append(f"terrain vertex z error {vz_err:.2e}")

    cols = scaffold_all()
    removed = clear_trees(cols["20_Trees"])
    objs = populate(doc, cols["20_Trees"], default_lod=2)
    removed += clear_trees(cols["30_Obstacles"])  # Rocks / logs / stumps (same idempotent rebuild)
    obst = populate_obstacles(doc, cols["30_Obstacles"])
    # saved default for the viewport / generic use: LOD2 (cameras switch LODs at render time, render_forest.py)
    bpy.context.view_layer.update()
    report["removed_previous_objects"] = removed
    report["transforms"] = verify_transforms(tree_objects(), doc)
    report["ground"] = verify_ground(terrain, tree_objects())
    report["obstacles"] = verify_obstacles(obstacle_objects(), doc, terrain)
    if not report["obstacles"]["pass"]:
        report["pass"] = False
        report["issues"].append("obstacle check failed")
    libs = sorted({bpy.path.relpath(lib.filepath) if lib.filepath.startswith("/") else lib.filepath for lib in bpy.data.libraries})
    report["libraries"] = libs
    report["library_relative"] = all(p.startswith("//") for p in libs)
    for key in ("transforms", "ground"):
        if not report[key]["pass"]:
            report["pass"] = False
            report["issues"].append(f"{key} check failed")
    if not report["library_relative"]:
        report["pass"] = False
        report["issues"].append("tree library is not linked by a relative path")
    report["placements"] = {
        "placement_version": doc["placement_version"],
        "placement_config_hash": doc["placement_config_hash"],
        "heightfield_sha16": doc["heightfield_sha16"],
        "n_trees": len(doc["trees"]),
    }
    report["collections"] = {c.name: len(c.objects) for c in cols["20_Trees"].children}
    report["collections"].update({c.name: len(c.objects) for c in cols["30_Obstacles"].children})
    report["placements"]["n_obstacles"] = len(doc.get("obstacles", []))
    report["placements"]["obstacle_config_hash"] = doc.get("obstacle_config_hash")
    unique = {}
    for v, rec in doc["tree_variants"].items():
        unique[v] = sum(rec["lod_tris"])
    report["unique_tree_tris_all_lods"] = int(sum(unique.values()))
    report["transparent_max_bounces_note"] = "render_forest.py sets 32 per trees.toml [render]; common/lighting.py.setup_cycles keeps 16 for base-scene"
    bpy.context.scene.cycles.transparent_max_bounces = 32  # saved default for any later render of the populated world
    bpy.ops.wm.save_as_mainfile(filepath=str(WORLD), compress=True)
    Path(str(WORLD) + "1").unlink(missing_ok=True)
    report["runtime_s"] = round(time.perf_counter() - t0, 1)
    report["blend_size_mb"] = round(WORLD.stat().st_size / 2**20, 2)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    t = report["transforms"]["max_errors"]
    print(f"  trees {len(objs)}  transform err loc {t['location_m']:.2e} rot {t['rotation']:.2e} matrix {t['matrix']:.2e}"
          f"  ground err {report['ground']['max_abs_err_m']:.2e}  libs {libs}")
    ob = report["obstacles"]
    print(f"  obstacles {len(obst)}  matrix err {ob['max_errors']['matrix']:.2e}  proxy err {ob['max_errors']['proxy_m']:.2e}  "
          f"source bbox err {ob['max_errors']['source_bbox_m']:.2e}  contact gap (Blender mesh) max {ob['contact_gap_blender_max_m']:.4f} m")
    print(f"placement build_forest {'PASS' if report['pass'] else 'ISSUES ' + str(report['issues'])} — {report['runtime_s']} s")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
