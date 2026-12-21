"""Add the visual-only vegetation (vegetation-placement points) to the world .blend.

Run (headless, after scripts/generate_vegetation.py and the two vegetation libraries):
    "$BLENDER" -b --factory-startup --python forest/blender/build_vegetation.py

Opens forest/blender/saving_forest_world.blend, verifies that the frozen content is untouched (terrain vertex z,
482 trees, 83 obstacles: names and matrices), replaces 40_Vegetation_Visual with one point-cloud object per layer
(SF_VegInstancer Geometry Nodes, cinematic tier, no culling in the saved file) and the variant wrapper collections under
99_Asset_Sources, checks instance parity against the vegetation-placement arrays, and saves. The world without vegetation is copied once to
forest/exports/archive/before_vegetation/. Report: forest/exports/validation/vegetation_report.json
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

from forest.blender.common.collections import get_or_create, scaffold_all  # noqa: E402
from forest.blender.common.forest import clear_trees, obstacle_objects, tree_objects  # noqa: E402
from forest.blender.common.terrain import measure_vertex_z  # noqa: E402
from forest.blender.common.vegetation import LAYERS, VEG_DIR, build_layer_object, link_variants, load_layer, node_group, parity  # noqa: E402

WORLD = REPO / "forest" / "blender" / "saving_forest_world.blend"
BACKUP = REPO / "forest" / "exports" / "archive" / "before_vegetation" / "saving_forest_world.blend"
REPORT = REPO / "forest" / "exports" / "validation" / "vegetation_report.json"
LAYOUT = REPO / "forest" / "exports" / "layout"


def frozen_signature() -> dict:
    """Names + rounded world matrices of every tree and obstacle instance (must be identical before / after)."""
    h = hashlib.sha256()
    n = 0
    for o in tree_objects() + obstacle_objects():
        h.update(o.name.encode())
        h.update(np.round(np.array(o.matrix_world), 6).tobytes())
        h.update(str(o.instance_collection.name if o.instance_collection else "").encode())
        n += 1
    return {"objects": n, "sha256": h.hexdigest()}


def main() -> int:
    t0 = time.perf_counter()
    if not BACKUP.exists():
        BACKUP.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(WORLD, BACKUP)
    bpy.ops.wm.open_mainfile(filepath=str(WORLD))
    manifest = json.loads((VEG_DIR / "vegetation_manifest.json").read_text())
    report: dict = {"step": "ground-cover/shrub", "pass": True, "issues": []}
    before = frozen_signature()
    H = np.load(LAYOUT / "heightfield.npy")
    vz = float(np.max(np.abs(measure_vertex_z(bpy.data.objects["Terrain_Visual"]).astype(np.float64) - H)))
    cols = scaffold_all()
    clear_trees(cols["40_Vegetation_Visual"])  # idempotent: removes earlier vegetation objects / sub-collections
    src_root = cols["99_Asset_Sources"]
    wrappers = link_variants(manifest, src_root)
    for lc in bpy.context.view_layer.layer_collection.children:
        if lc.collection.name == "99_Asset_Sources":
            lc.exclude = True
    ng = node_group()
    objs = {}
    for layer in LAYERS:
        sub = get_or_create(f"40_Veg_{layer}", cols["40_Vegetation_Visual"])
        objs[layer] = build_layer_object(layer, load_layer(layer), sub, wrappers, ng)
    bpy.context.view_layer.update()
    report["parity"] = parity(objs, manifest)
    for layer, o in objs.items():  # light viewport: the dense layers are evaluated at render time only
        if layer in ("L1_litter", "L4_grass", "L3_moss"):
            o.modifiers["SF_VegInstancer"].show_viewport = False
    after = frozen_signature()
    report["frozen_before"], report["frozen_after"] = before, after
    report["terrain_vertex_z_max_err_m"] = vz
    if before != after or before["objects"] != 565:
        report["pass"] = False
        report["issues"].append("frozen trees / obstacles changed")
    if vz > 1e-5:
        report["pass"] = False
        report["issues"].append("terrain vertex z changed")
    bad = [k for k, r in report["parity"].items() if not r["pass"]]
    if bad:
        report["pass"] = False
        report["issues"].append(f"parity failed: {bad}")
    report["manifest"] = {"vegetation_config_hash": manifest["vegetation_config_hash"], "totals": manifest["totals"]}
    report["libraries"] = sorted({lib.filepath for lib in bpy.data.libraries})
    report["library_relative"] = all(p.startswith("//") for p in report["libraries"])
    bpy.ops.wm.save_as_mainfile(filepath=str(WORLD), compress=True)
    Path(str(WORLD) + "1").unlink(missing_ok=True)
    report["blend_mb"] = round(WORLD.stat().st_size / 2**20, 2)
    report["runtime_s"] = round(time.perf_counter() - t0, 1)
    REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    for k, r in report["parity"].items():
        print(f"  {k:11s} points {r['points']:7d} instances {r['instances']:7d} pos {r.get('max_pos_err_m', -1):.1e} "
              f"rot {r.get('max_rot_err_sampled', -1):.1e} var {r.get('variant_mismatch', -1)} {'PASS' if r['pass'] else 'FAIL'}")
    print(f"vegetation build_vegetation {'PASS' if report['pass'] else 'ISSUES ' + str(report['issues'])} — {report['runtime_s']} s, "
          f"frozen {after['objects']} objects unchanged {before == after}, blend {report['blend_mb']} MB")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
