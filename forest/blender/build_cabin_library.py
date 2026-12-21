"""Build forest/assets/library/cabin.blend from forest/exports/cabin/cabin_manifest.json.

    "$BLENDER" -b --factory-startup --python forest/blender/build_cabin_library.py

Collections: SRC_CABIN_Exterior / SRC_CABIN_Interior / SRC_CABIN_Utility (linked into the world as 10_Cabin
instances) and SRC_CABIN_Props (hidden prop sources). Texture paths stay relative to the gitignored downloads, as for the
tree / obstacle / vegetation libraries. Report: forest/exports/cabin/cabin_library_report.json
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import bpy

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "."))

from forest.blender.common.cabin import build  # noqa: E402

MAN = REPO / "forest" / "exports" / "cabin" / "cabin_manifest.json"
LIB = REPO / "forest" / "assets" / "library" / "cabin.blend"
REPORT = REPO / "forest" / "exports" / "cabin" / "cabin_library_report.json"


def main() -> int:
    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    man = json.loads(MAN.read_text())
    scene = bpy.context.scene
    groups = {}
    for g in ("Exterior", "Interior", "Utility"):
        c = bpy.data.collections.new(f"SRC_CABIN_{g}")
        scene.collection.children.link(c)
        groups[g] = c
    props = bpy.data.collections.new("SRC_CABIN_Props")
    scene.collection.children.link(props)
    made = build(man, groups, props)
    for lc in bpy.context.view_layer.layer_collection.children:
        if lc.collection.name == "SRC_CABIN_Props":
            lc.exclude = True
    LIB.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(LIB), compress=True, relative_remap=True)
    Path(str(LIB) + "1").unlink(missing_ok=True)
    missing = sorted({im.filepath for im in bpy.data.images if im.source == "FILE" and not Path(bpy.path.abspath(im.filepath)).exists()})
    prop_tris = 0
    prop_dims = {}
    for c in props.children:
        prop_dims[c.name] = [round(v, 3) for v in c["sf_dims_m"]]
        for o in c.objects:
            if o.type == "MESH":
                o.data.calc_loop_triangles()
                prop_tris += len(o.data.loop_triangles)
    rep = {"made": made, "prop_unique_tris": prop_tris, "unique_tris_total": made["tris"] + prop_tris, "prop_dims_m": prop_dims,
           "missing_images": missing, "images": len(bpy.data.images),
           "manifest_sha256": hashlib.sha256(MAN.read_bytes()).hexdigest(), "blend_mb": round(LIB.stat().st_size / 2**20, 2),
           "library_sha256": hashlib.sha256(LIB.read_bytes()).hexdigest(), "runtime_s": round(time.perf_counter() - t0, 1),
           "pass": not missing}
    REPORT.write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    print("CABIN_LIBRARY", json.dumps({k: rep[k] for k in ("made", "prop_unique_tris", "missing_images", "blend_mb", "pass")}))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
