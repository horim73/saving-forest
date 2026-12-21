"""Link the cabin library (forest/assets/library/cabin.blend) into the world .blend as 10_Cabin.

    "$BLENDER" -b --factory-startup --python forest/blender/build_cabin.py

10_Cabin/{10_Cabin_Exterior, 10_Cabin_Interior, 10_Cabin_Utility} each hold one empty instancing the linked
SRC_CABIN_<group> collection at the identity transform (the parts are built in world coordinates). Verifies that the
frozen content is untouched (terrain, 565 trees/obstacles, vegetation, Backdrop_Ring, backdrop vegetation) and
archives the world without it once to forest/exports/archive/before_cabin/. Report:
forest/exports/validation/cabin_cabin_report.json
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

from build_backdrop_vegetation import mesh_sig, veg_sig  # noqa: E402
from build_vegetation import frozen_signature  # noqa: E402

from forest.blender.common.collections import get_or_create, scaffold_all  # noqa: E402

WORLD = REPO / "forest" / "blender" / "saving_forest_world.blend"
LIB = REPO / "forest" / "assets" / "library" / "cabin.blend"
BACKUP = REPO / "forest" / "exports" / "archive" / "before_cabin" / "saving_forest_world.blend"
REPORT = REPO / "forest" / "exports" / "validation" / "cabin_cabin_report.json"
GROUPS = ("Exterior", "Interior", "Utility")


def backdrop_sig() -> str:
    h = hashlib.sha256()
    root = bpy.data.collections.get("61_Backdrop_Vegetation")
    for o in sorted(root.all_objects, key=lambda o: o.name) if root else []:
        h.update(o.name.encode())
        h.update(np.round(np.array(o.matrix_world), 6).tobytes())
    return h.hexdigest()


def main() -> int:
    t0 = time.perf_counter()
    if not BACKUP.exists():
        BACKUP.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(WORLD, BACKUP)
    bpy.ops.wm.open_mainfile(filepath=str(WORLD))
    rep: dict = {"step": "cabin", "pass": True, "issues": []}

    def sig():
        return {"forest": frozen_signature(), "vegetation": veg_sig(), "backdrop_ring": mesh_sig(bpy.data.objects["Backdrop_Ring"]),
                "terrain": mesh_sig(bpy.data.objects["Terrain_Visual"]), "backdrop_vegetation": backdrop_sig()}

    before = sig()
    cols = scaffold_all()
    root = cols["10_Cabin"]
    rep["10_Cabin_before"] = sorted(o.name for o in root.all_objects)
    for ch in list(root.children):  # idempotent rebuild of the cabin sub-collections only
        if ch.name.startswith("10_Cabin_"):
            for o in list(ch.objects):
                bpy.data.objects.remove(o, do_unlink=True)
            bpy.data.collections.remove(ch)
    want = [f"SRC_CABIN_{g}" for g in GROUPS]
    missing = [n for n in want if n not in bpy.data.collections]
    if missing:
        with bpy.data.libraries.load(str(LIB), link=True, relative=True) as (src, dst):
            dst.collections = missing
    objs = []
    for g in GROUPS:
        sub = get_or_create(f"10_Cabin_{g}", root)
        o = bpy.data.objects.new(f"CABIN_{g}", None)
        o.instance_type = "COLLECTION"
        o.instance_collection = bpy.data.collections[f"SRC_CABIN_{g}"]
        o["sf_id"] = f"CABIN_{g}"
        o["sf_class"] = "cabin"
        o["sf_semantic_id"] = {"Exterior": 60, "Interior": 61, "Utility": 62}[g]
        o["sf_physics"] = "colliders recorded in forest/exports/cabin/cabin_manifest.json (MuJoCo export: physics)"
        sub.objects.link(o)
        objs.append(o)
    bpy.context.view_layer.update()
    after = sig()
    rep["frozen_before"], rep["frozen_after"] = before, after
    deps = bpy.context.evaluated_depsgraph_get()
    n_inst = sum(1 for i in deps.object_instances if i.is_instance and i.parent is not None and i.parent.original.name.startswith("CABIN_"))
    rep["cabin_instances_evaluated"] = n_inst
    rep["libraries"] = sorted({lib.filepath for lib in bpy.data.libraries})
    rep["library_relative"] = all(p.startswith("//") for p in rep["libraries"])
    man = json.loads((REPO / "forest" / "exports" / "cabin" / "cabin_manifest.json").read_text())
    rep["manifest_sha256"] = hashlib.sha256((REPO / "forest" / "exports" / "cabin" / "cabin_manifest.json").read_bytes()).hexdigest()
    rep["library_sha256"] = hashlib.sha256(LIB.read_bytes()).hexdigest()
    for ok, msg in ((before == after, "frozen content changed"), (before["forest"]["objects"] == 565, "frozen forest count != 565"),
                    (n_inst > 300, "cabin collection instances not evaluated"), (rep["library_relative"], "absolute library path")):
        if not ok:
            rep["pass"] = False
            rep["issues"].append(msg)
    bpy.ops.wm.save_as_mainfile(filepath=str(WORLD), compress=True)
    Path(str(WORLD) + "1").unlink(missing_ok=True)
    rep["blend_mb"] = round(WORLD.stat().st_size / 2**20, 2)
    rep["runtime_s"] = round(time.perf_counter() - t0, 1)
    REPORT.write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    print(f"cabin build_cabin {'PASS' if rep['pass'] else 'ISSUES ' + str(rep['issues'])}: {n_inst} instances, frozen unchanged {before == after}, "
          f"10_Cabin before {rep['10_Cabin_before']}, blend {rep['blend_mb']} MB")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
