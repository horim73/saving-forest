"""Build the litter library and place the items / zones in the world .blend.

    "$BLENDER" -b --factory-startup --python forest/blender/build_litter.py

1. forest/assets/library/litter.blend: 12 procedural source collections SRC_LITTER_<variant> (exact plan sizes).
2. World: 50_Litter/50_Litter_Items (one empty per item, LITTER_<type>_<NNNN>, instancing the linked variant; transform
   verbatim from litter_manifest.json) and 50_Litter/50_Litter_Zones (one empty per zone with radius / density /
   type-mix / randomisation properties). The existing content (terrain, forest, vegetation, backdrop, cabin) is verified
   unchanged; the world without them is archived once to forest/exports/archive/before_litter/.
Report: forest/exports/validation/litter_report.json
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
from mathutils import Quaternion, Vector

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "."))

from build_backdrop_vegetation import mesh_sig, veg_sig  # noqa: E402
from build_cabin import backdrop_sig  # noqa: E402
from build_vegetation import forest_signature  # noqa: E402

from forest.blender.common.collections import get_or_create, scaffold_all  # noqa: E402
from forest.blender.common.litter import build_variants, mesh_bounds, tri_count  # noqa: E402

WORLD = REPO / "forest" / "blender" / "saving_forest_world.blend"
LIB = REPO / "forest" / "assets" / "library" / "litter.blend"
MAN = REPO / "forest" / "exports" / "litter" / "litter_manifest.json"
BACKUP = REPO / "forest" / "exports" / "archive" / "before_litter" / "saving_forest_world.blend"
REPORT = REPO / "forest" / "exports" / "validation" / "litter_report.json"


def cabin_sig() -> str:
    h = hashlib.sha256()
    for o in sorted((o for o in bpy.data.objects if o.name.startswith("CABIN_") and o.library is None), key=lambda o: o.name):
        h.update(o.name.encode())
        h.update(str(o.instance_collection.name if o.instance_collection else "").encode())
        h.update(np.round(np.array(o.matrix_world), 6).tobytes())
    return h.hexdigest()


def build_library() -> dict:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    root = bpy.data.collections.new("SRC_LITTER")
    bpy.context.scene.collection.children.link(root)
    cols = build_variants(root)
    info = {"variants": {k: {"collection": c.name, "bounds_m": mesh_bounds(c)} for k, c in cols.items()}, "unique_tris": tri_count(cols)}
    LIB.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(LIB), compress=True)
    Path(str(LIB) + "1").unlink(missing_ok=True)
    info["library_sha256"] = hashlib.sha256(LIB.read_bytes()).hexdigest()
    return info


def main() -> int:
    t0 = time.perf_counter()
    lib = build_library()
    if not BACKUP.exists():
        BACKUP.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(WORLD, BACKUP)
    bpy.ops.wm.open_mainfile(filepath=str(WORLD))
    man = json.loads(MAN.read_text())
    rep: dict = {"step": "litter", "pass": True, "issues": [], "library": lib}

    def sig():
        return {"forest": forest_signature(), "vegetation": veg_sig(), "backdrop_ring": mesh_sig(bpy.data.objects["Backdrop_Ring"]),
                "terrain": mesh_sig(bpy.data.objects["Terrain_Visual"]), "backdrop_vegetation": backdrop_sig(), "cabin": cabin_sig()}

    before = sig()
    cols = scaffold_all()
    root = cols["50_Litter"]
    rep["50_Litter_before"] = sorted(o.name for o in root.all_objects)
    for ch in list(root.children):
        if ch.name.startswith("50_Litter_"):
            for o in list(ch.objects):
                bpy.data.objects.remove(o, do_unlink=True)
            bpy.data.collections.remove(ch)
    want = sorted({f"SRC_LITTER_{it['variant']}" for it in man["items"]})
    missing = [n for n in want if n not in bpy.data.collections]
    if missing:
        with bpy.data.libraries.load(str(LIB), link=True, relative=True) as (src, dst):
            dst.collections = missing
    items = get_or_create("50_Litter_Items", root)
    zones = get_or_create("50_Litter_Zones", root)
    for it in man["items"]:
        o = bpy.data.objects.new(it["name"], None)
        o.instance_type = "COLLECTION"
        o.instance_collection = bpy.data.collections[f"SRC_LITTER_{it['variant']}"]
        o.location = Vector(it["location"])
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = Quaternion(it["rotation_quat_wxyz"])
        o.empty_display_size = 0.05
        o.pass_index = it["sf_semantic_id"]
        for k in ("sf_id", "sf_instance_id", "sf_class", "sf_semantic_id", "variant", "state", "pose", "zone"):
            o[k if k.startswith("sf_") else f"sf_{k}"] = it[k]
        o["sf_physics"] = json.dumps(it["sf_physics"], sort_keys=True)
        items.objects.link(o)
    for z in man["zones"]:
        o = bpy.data.objects.new(z["name"].upper().replace("LITTER_ZONE", "LITTER_ZONE"), None)
        o.empty_display_type = "CIRCLE"
        o.empty_display_size = z["radius_m"]
        cx, cy = z["center"]
        it0 = next((i for i in man["items"] if i["zone"] == z["name"]), None)
        o.location = Vector((cx, cy, it0["location"][2] if it0 else 0.0))
        o["sf_id"] = z["name"]
        o["sf_class"] = "litter_zone"
        o["sf_physics"] = "none"
        o["sf_radius_m"] = z["radius_m"]
        o["sf_density_per_m2"] = z["density_per_m2"]
        o["sf_type_mix"] = json.dumps(z["randomization"]["type_mix"])
        o["sf_randomization"] = json.dumps(z["randomization"], sort_keys=True)
        o["sf_items"] = json.dumps(z["items"])
        o.hide_render = True
        zones.objects.link(o)
    bpy.context.view_layer.update()
    after = sig()
    rep["content_before"], rep["content_after"] = before, after
    # parity: world transforms == manifest
    err_p, err_q = 0.0, 0.0
    for it in man["items"]:
        o = bpy.data.objects[it["name"]]
        err_p = max(err_p, float((o.matrix_world.translation - Vector(it["location"])).length))
        err_q = max(err_q, float(1 - abs(o.matrix_world.to_quaternion().dot(Quaternion(it["rotation_quat_wxyz"])))))
    deps = bpy.context.evaluated_depsgraph_get()
    n_inst = sum(1 for i in deps.object_instances if i.is_instance and i.parent is not None and i.parent.original.name.startswith("LITTER_"))
    rep.update({"items": len(man["items"]), "zones": len(man["zones"]), "max_pos_err_m": err_p, "max_rot_err": err_q,
                "evaluated_instances": n_inst, "libraries": sorted({lib.filepath for lib in bpy.data.libraries})})
    rep["library_relative"] = all(p.startswith("//") for p in rep["libraries"])
    rep["manifest_sha256"] = hashlib.sha256(MAN.read_bytes()).hexdigest()
    for ok, msg in ((before == after, "existing content changed"), (before["forest"]["objects"] == 565, "forest objects != 565"),
                    (err_p <= 1e-5 and err_q <= 1e-6, "transform parity"), (n_inst >= len(man["items"]), "instances not evaluated"),
                    (rep["library_relative"], "absolute library path")):
        if not ok:
            rep["pass"] = False
            rep["issues"].append(msg)
    bpy.ops.wm.save_as_mainfile(filepath=str(WORLD), compress=True)
    Path(str(WORLD) + "1").unlink(missing_ok=True)
    rep["blend_mb"] = round(WORLD.stat().st_size / 2**20, 2)
    rep["runtime_s"] = round(time.perf_counter() - t0, 1)
    REPORT.write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    print(f"litter build_litter {'PASS' if rep['pass'] else 'ISSUES ' + str(rep['issues'])}: {len(man['items'])} items, {n_inst} instances, "
          f"pos err {err_p:.1e}, existing content unchanged {before == after}, 50_Litter before {rep['50_Litter_before']}, lib tris {lib['unique_tris']}")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
