"""Add the visual-only forest edge and distant background to the world .blend.

Run (headless, after scripts/generate_backdrop.py):
    "$BLENDER" -b --factory-startup --python forest/blender/build_backdrop_vegetation.py

Opens forest/blender/saving_forest_world.blend, verifies the existing content (terrain vertex z; 482 trees and 83
obstacles: names, matrices, LOD sources; the vegetation objects; the Backdrop_Ring mesh), replaces
60_Backdrop/61_Backdrop_Vegetation (L8 trees, L8u understory, L9 shell), checks parity / opacity / azimuth coverage,
and saves. The world without them is copied once to forest/exports/archive/before_backdrop/.
Report: forest/exports/validation/restrained_backdrop_report.json
"""

from __future__ import annotations

import hashlib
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

from build_vegetation import forest_signature  # noqa: E402

from forest.blender.common.backdrop_veg import (
    BD_DIR,
    ROOT,
    SUBS,
    backdrop_tree_objects,
    boundary_loops,
    build_shell,
    build_shell_floor,  # noqa: E402
    clear_collection,
    load_trees,
    load_understory,
    max_azimuth_gap_deg,
    populate_trees,
    shell_camera_only,
    shell_is_opaque,
    tree_parity,
    understory_parity,
)
from forest.blender.common.collections import get_or_create, scaffold_all  # noqa: E402
from forest.blender.common.forest import link_lod_collections, load_placements  # noqa: E402
from forest.blender.common.terrain import measure_vertex_z  # noqa: E402
from forest.blender.common.vegetation import LAYERS, build_layer_object  # noqa: E402

WORLD = REPO / "forest" / "blender" / "saving_forest_world.blend"
BACKUP = REPO / "forest" / "exports" / "archive" / "before_backdrop" / "saving_forest_world.blend"
REPORT = REPO / "forest" / "exports" / "validation" / "restrained_backdrop_report.json"
LAYOUT = REPO / "forest" / "exports" / "layout"
VEG_DIR = REPO / "forest" / "exports" / "vegetation"


def mesh_sig(o) -> str:
    me = o.data
    co = np.zeros(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    return hashlib.sha256(co.tobytes() + np.array(o.matrix_world, dtype=np.float64).tobytes()).hexdigest()


def veg_sig() -> str:
    h = hashlib.sha256()
    for o in sorted((o for o in bpy.data.objects if o.library is None and o.name.startswith("VEG_")), key=lambda o: o.name):
        h.update(o.name.encode())
        h.update(str(len(o.data.vertices)).encode())
        co = np.zeros(len(o.data.vertices) * 3, dtype=np.float32)
        o.data.vertices.foreach_get("co", co)
        h.update(co.tobytes())
    return h.hexdigest()


def main() -> int:
    t0 = time.perf_counter()
    if not BACKUP.exists():
        BACKUP.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(WORLD, BACKUP)
    bpy.ops.wm.open_mainfile(filepath=str(WORLD))
    report: dict = {"step": "backdrop", "pass": True, "issues": []}
    before = {"forest": forest_signature(), "vegetation": veg_sig(), "backdrop_ring": mesh_sig(bpy.data.objects["Backdrop_Ring"]),
              "terrain": mesh_sig(bpy.data.objects["Terrain_Visual"])}
    H = np.load(LAYOUT / "heightfield.npy")
    vz = float(np.max(np.abs(measure_vertex_z(bpy.data.objects["Terrain_Visual"]).astype(np.float64) - H)))
    cols = scaffold_all()
    root = get_or_create(ROOT, cols["60_Backdrop"])
    clear_collection(root)
    subs = {k: get_or_create(v, root) for k, v in SUBS.items()}
    # L8 trees: same linked LOD collections as 20_Trees
    doc = load_placements()
    lods = link_lod_collections(doc)
    trees = load_trees()
    populate_trees(trees, subs["trees"], lods)
    # L8u understory: the vegetation node group and variant wrappers
    # reuse the vegetation wrapper collections and node group as saved (re-creating them would detach the VEG_ layers)
    wrappers = {(layer, k): bpy.data.collections[f"VEGV_{layer}_L{k}"] for layer in LAYERS for k in (0, 1)}
    ng = bpy.data.node_groups["SF_VegInstancer"]
    uobjs = {}
    for layer in json.loads((BD_DIR / "backdrop_manifest.json").read_text())["understory"]:
        data = load_understory(layer)
        if data is None or not len(data["ids"]):
            continue
        o = build_layer_object(layer, data, subs["understory"], wrappers, ng, prefix="BVEG_")
        o["sf_class"] = f"backdrop_vegetation_{layer}"
        uobjs[layer] = o
    shell = build_shell(subs["shell"])
    floor = build_shell_floor(subs["shell"])  # finishing (none when [backdrop.shell] front_recess_m = 0)
    bpy.context.view_layer.update()
    if floor is not None:
        Vf = np.array([v.co[:] for v in floor.data.vertices])
        report["shell_floor"] = {"triangles": len(floor.data.polygons), "camera_only": shell_camera_only(floor),
                                 "min_edge_distance_m": float((np.max(np.abs(Vf[:, :2]), 1) - 50.0).min())}
    report["tree_parity"] = tree_parity(backdrop_tree_objects(), trees)
    report["understory_parity"] = understory_parity(uobjs)
    V = np.array([v.co[:] for v in shell.data.vertices])
    Fs = np.array([p.vertices[:] for p in shell.data.polygons])
    report["shell"] = {"triangles": len(shell.data.polygons), "vertices": len(shell.data.vertices),
                       "opaque_material": shell_is_opaque(shell.data.materials[0]), "camera_only": shell_camera_only(shell),
                       "max_azimuth_gap_deg": max_azimuth_gap_deg(V), "boundary_loops": boundary_loops(Fs), "min_edge_distance_m": float((np.max(np.abs(V[:, :2]), 1) - 50.0).min())}
    after = {"forest": forest_signature(), "vegetation": veg_sig(), "backdrop_ring": mesh_sig(bpy.data.objects["Backdrop_Ring"]),
             "terrain": mesh_sig(bpy.data.objects["Terrain_Visual"])}
    report["content_before"], report["content_after"] = before, after
    report["terrain_vertex_z_max_err_m"] = vz
    # nothing physical: every new object is sf_physics = none and lies outside the world square
    new = list(root.all_objects)
    report["new_objects"] = len(new)
    report["new_objects_physics_none"] = all(o.get("sf_physics") == "none" for o in new)
    inside = [o.name for o in new if o.type == "EMPTY" and max(abs(o.location.x), abs(o.location.y)) <= 50.0]
    report["inside_world_square"] = inside
    checks = [
        (before == after, "existing content changed (forest / vegetation / backdrop ring / terrain)"),
        (before["forest"]["objects"] == 565, "forest object count != 565"),
        (vz <= 1e-5, "terrain vertex z changed"),
        (report["tree_parity"]["pass"], "L8 tree parity"),
        (all(r["pass"] for r in report["understory_parity"].values()), "L8u understory parity"),
        (report["shell"]["opaque_material"], "shell material not opaque"),
        (report["shell"]["camera_only"], "shell must be camera-only (no shadow / indirect occlusion of the world)"),
        (report["shell"]["boundary_loops"] == 2 and report["shell"]["max_azimuth_gap_deg"] <= 2.0,
         "shell is not a closed ring around the world (boundary loops / azimuth gap)"),
        (report["shell"]["triangles"] <= 50000, "shell over budget"),
        (floor is None or (report["shell_floor"]["camera_only"] and report["shell_floor"]["min_edge_distance_m"] > 0),
         "finishing shell floor must be camera-only and outside the world square"),
        (report["new_objects_physics_none"], "new object without sf_physics = none"),
        (not inside, "backdrop object inside the world square"),
    ]
    for ok, msg in checks:
        if not ok:
            report["pass"] = False
            report["issues"].append(msg)
    report["libraries"] = sorted({lib.filepath for lib in bpy.data.libraries})
    report["library_relative"] = all(p.startswith("//") for p in report["libraries"])
    report["backdrop_manifest_sha256"] = hashlib.sha256((BD_DIR / "backdrop_manifest.json").read_bytes()).hexdigest()
    bpy.ops.wm.save_as_mainfile(filepath=str(WORLD), compress=True)
    Path(str(WORLD) + "1").unlink(missing_ok=True)
    report["blend_mb"] = round(WORLD.stat().st_size / 2**20, 2)
    report["runtime_s"] = round(time.perf_counter() - t0, 1)
    REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: report[k] for k in ("tree_parity", "understory_parity", "shell", "new_objects")}, indent=1))
    print(f"backdrop build_backdrop_vegetation {'PASS' if report['pass'] else 'ISSUES ' + str(report['issues'])} — "
          f"{report['runtime_s']} s, existing content unchanged {before == after}, blend {report['blend_mb']} MB")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
