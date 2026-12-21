"""Mirror the physics boundary walls and cabin colliders as hidden Blender proxies in 90_Physics_Proxies.

    "$BLENDER" -b --factory-startup --python forest/blender/build_physics_proxies.py

Reads physics/exports/world/physics_manifest.json (the exported shapes) and writes two joined, wire-displayed, never
rendered meshes: COL_BOUNDARY_WALLS (4 boxes) and COL_CABIN_COLLIDERS (130 boxes / cylinders / ramp wedge), plus
COL_LITTER_ITEMS (40 collider sets at their litter poses). The frozen scene content is verified unchanged; the world without them
is archived once to forest/exports/archive/before_proxies/. Report: forest/exports/validation/proxy_report.json
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "."))

from build_backdrop_vegetation import mesh_sig, veg_sig  # noqa: E402
from build_cabin import backdrop_sig  # noqa: E402
from build_litter import cabin_sig  # noqa: E402
from build_vegetation import frozen_signature  # noqa: E402

from forest.blender.common.collections import scaffold_all  # noqa: E402

WORLD = REPO / "forest" / "blender" / "saving_forest_world.blend"
MAN = REPO / "physics" / "exports" / "world" / "physics_manifest.json"
BACKUP = REPO / "forest" / "exports" / "archive" / "before_proxies" / "saving_forest_world.blend"
REPORT = REPO / "forest" / "exports" / "validation" / "proxy_report.json"


def box(c, half, R):
    V = [np.asarray(c) + R @ np.array([sx * half[0], sy * half[1], sz * half[2]]) for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
    F = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    return V, F


def cyl(a, b, r, seg=16):
    a, b = np.asarray(a), np.asarray(b)
    ax = (b - a) / np.linalg.norm(b - a)
    u = np.cross(ax, [0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.cross(ax, [1.0, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    V = [p + r * (math.cos(t) * u + math.sin(t) * v) for p in (a, b) for t in np.linspace(0, 2 * math.pi, seg, endpoint=False)]
    F = [(k, (k + 1) % seg, seg + (k + 1) % seg, seg + k) for k in range(seg)] + [tuple(range(seg - 1, -1, -1)), tuple(range(seg, 2 * seg))]
    return V, F


def joined(name, pieces, col):
    V, F = [], []
    for pv, pf in pieces:
        o = len(V)
        V += [tuple(map(float, p)) for p in pv]
        F += [tuple(i + o for i in f) for f in pf]
    me = bpy.data.meshes.new(name)
    me.from_pydata(V, [], F)
    me.update()
    ob = bpy.data.objects.new(name, me)
    ob.display_type = "WIRE"
    ob.hide_render = True
    ob["sf_class"] = "physics_proxy"
    ob["sf_physics"] = "proxy of physics/exports/world/forest_world.xml"
    col.objects.link(ob)
    return ob, len(pieces)


def main() -> int:
    if not BACKUP.exists():
        BACKUP.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(WORLD, BACKUP)
    bpy.ops.wm.open_mainfile(filepath=str(WORLD))
    man = json.loads(MAN.read_text())

    def sig():
        return {"forest": frozen_signature(), "vegetation": veg_sig(), "backdrop_ring": mesh_sig(bpy.data.objects["Backdrop_Ring"]),
                "terrain": mesh_sig(bpy.data.objects["Terrain_Visual"]), "backdrop_vegetation": backdrop_sig(), "cabin": cabin_sig(),
                "litter": sorted((o.name, tuple(round(v, 6) for v in o.matrix_world.translation)) for o in bpy.data.objects if o.name.startswith("LITTER_") and o.library is None)}

    before = sig()
    col = scaffold_all()["90_Physics_Proxies"]
    for o in [o for o in col.all_objects if o.name.startswith("COL_")]:
        bpy.data.objects.remove(o, do_unlink=True)
    b = man["boundary"]
    h = 50.0
    t = man["parameters"]["boundary"]["thickness_m"] / 2
    zc, hz = (b["top_z_m"] + b["bottom_z_m"]) / 2, (b["top_z_m"] - b["bottom_z_m"]) / 2
    I3 = np.eye(3)
    walls = [box((h + t, 0, zc), (t, h + 2 * t, hz), I3), box((-h - t, 0, zc), (t, h + 2 * t, hz), I3),
             box((0, h + t, zc), (h + 2 * t, t, hz), I3), box((0, -h - t, zc), (h + 2 * t, t, hz), I3)]
    ob_w, nw = joined("COL_BOUNDARY_WALLS", walls, col)
    pieces = []
    for s in man["cabin_colliders"]:
        if s["type"] == "box":
            R = np.array(Quaternion(s["quat"]).to_matrix())
            pieces.append(box(s["pos"], s["size"], R))
        elif s["type"] == "cylinder":
            pieces.append(cyl(s["fromto"][:3], s["fromto"][3:], s["size"][0]))
        elif s["type"] == "mesh":
            cab = json.loads((REPO / "forest/exports/cabin/cabin_manifest.json").read_text())
            w = next(p for p in cab["parts"] if p["kind"] == "wedge")
            V = [(w["x0"], w["y0"], w["z_base"]), (w["x1"], w["y0"], w["z_base"]), (w["x1"], w["y1"], w["z_base"]), (w["x0"], w["y1"], w["z_base"]),
                 (w["x0"], w["y0"], w["z_hi"]), (w["x1"], w["y0"], w["z_lo"]), (w["x1"], w["y1"], w["z_lo"]), (w["x0"], w["y1"], w["z_hi"])]
            pieces.append((V, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (3, 0, 4, 7), (1, 2, 6, 5)]))
    ob_c, nc = joined("COL_CABIN_COLLIDERS", pieces, col)
    lit = json.loads((REPO / "forest/exports/litter/litter_manifest.json").read_text())
    pos = {it["name"]: it for it in lit["items"]}
    lp = []
    for li in man["litter"]["per_item"]:
        it = pos[li["name"]]
        R = np.array(Quaternion(it["rotation_quat_wxyz"]).to_matrix())
        c = np.asarray(it["location"])
        for g in li["geoms"]:
            ctr = c + R @ np.asarray(g["pos"])
            ax = R[:, 2]
            lp.append(cyl(ctr - ax * g["size"][1], ctr + ax * g["size"][1], g["size"][0], seg=12))
    ob_l, nl = joined("COL_LITTER_ITEMS", lp, col)
    bpy.context.view_layer.update()
    after = sig()
    rep = {"pass": before == after, "frozen_before_equals_after": before == after, "boundary_boxes": nw, "cabin_colliders": nc,
           "litter_collider_cylinders": nl, "physics_manifest_sha256": hashlib.sha256(MAN.read_bytes()).hexdigest()}
    bpy.ops.wm.save_as_mainfile(filepath=str(WORLD), compress=True)
    Path(str(WORLD) + "1").unlink(missing_ok=True)
    rep["blend_mb"] = round(WORLD.stat().st_size / 2**20, 2)
    REPORT.write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    print("physics proxies", rep)
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
