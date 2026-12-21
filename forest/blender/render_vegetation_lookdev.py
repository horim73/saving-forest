"""Isolated look-dev tiles of the vegetation library (never the world .blend; nothing is saved).

Run (headless):
    "$BLENDER" -b --factory-startup --disable-autoexec --python forest/blender/render_vegetation_lookdev.py -- [--samples 48]

Empty scene: one flat 40 x 12 m forest-floor patch (the base scene terrain material with plain-woodland attributes), the
base scene sunny lighting, 32 transparent bounces. Per asset, all parts (L0) are laid out in a row with a 1.75 m human and
the robot envelope for scale. One comparison tile shows source vs L0 vs L1 for the decimated sapling and root parts.
Outputs: forest/exports/renders/plants/tiles/<tile>.png + tiles.json (layout, triangles, timings).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import bpy
from mathutils import Vector

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "."))

from forest.blender.common.lighting import set_view_mode, setup_cycles, setup_lighting  # noqa: E402
from forest.blender.common.materials import build_terrain_material  # noqa: E402

LIB = REPO / "forest" / "assets" / "library" / "vegetation.blend"
CAT = REPO / "forest" / "assets" / "vegetation_catalog.json"
DL = REPO / "forest" / "assets" / "downloads" / "poly_haven"
OUT = REPO / "forest" / "exports" / "renders" / "plants" / "tiles"
ROBOT = tomllib.loads((REPO / "forest" / "config" / "world.toml").read_text())["robot_envelope"]


def parse():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--tiles", nargs="*", default=None)
    return ap.parse_args(argv)


def ground():
    me = bpy.data.meshes.new("LD_Ground")
    h = (20.0, 6.0)
    v = [(-h[0], -h[1], 0), (h[0], -h[1], 0), (h[0], h[1], 0), (-h[0], h[1], 0)]
    me.from_pydata(v, [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new(name="UVMap")
    for li, vi in enumerate(me.polygons[0].vertices):
        uv.data[li].uv = (v[vi][0], v[vi][1])
    for name, val in (("sf_trail_edge_dist", 25.0), ("sf_pad_sdf", 25.0), ("sf_clearing_norm", 3.0), ("sf_slope_deg", 2.0),
                      ("sf_moisture", 0.35), ("sf_canopy_cover", 0.8), ("sf_north", 0.3)):
        a = me.attributes.new(name, "FLOAT", "POINT")
        a.data.foreach_set("value", [val] * 4)
    o = bpy.data.objects.new("LD_Ground", me)
    bpy.context.scene.collection.objects.link(o)
    me.materials.append(build_terrain_material("SF_Terrain_LookDev"))


def flat(name, rgb):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*rgb, 1)
    return m


def scale_refs(x):
    objs = []
    bpy.ops.mesh.primitive_cylinder_add(radius=0.2, depth=1.55, location=(x, 0.6, 0.775))
    objs.append(bpy.context.object)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.11, location=(x, 0.6, 1.64))
    objs.append(bpy.context.object)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, -0.9, ROBOT["height_m"] / 2))
    b = bpy.context.object
    b.scale = (ROBOT["length_m"], ROBOT["width_m"], ROBOT["height_m"])
    objs.append(b)
    grey, orange = flat("LD_Grey", (0.5, 0.5, 0.5)), flat("LD_Robot", (0.75, 0.45, 0.12))
    for o in objs[:2]:
        o.data.materials.append(grey)
    b.data.materials.append(orange)
    return objs


def link(cnames):
    with bpy.data.libraries.load(str(LIB), link=True, relative=True) as (src, dst):
        dst.collections = [n for n in cnames if n not in bpy.data.collections]
    return {n: bpy.data.collections[n] for n in cnames}


def instance(col, loc):
    o = bpy.data.objects.new(f"I_{col.name}", None)
    o.instance_type = "COLLECTION"
    o.instance_collection = col
    o.location = loc
    bpy.context.scene.collection.objects.link(o)
    return o


def append_source(slug, objname):
    with bpy.data.libraries.load(str(DL / slug / f"{slug}_2k.blend"), link=False) as (src, dst):
        dst.objects = [objname]
    o = dst.objects[0]
    bpy.context.scene.collection.objects.link(o)
    return o


def camera(row_w, row_h):
    cam = bpy.data.objects.get("LD_Cam") or bpy.data.objects.new("LD_Cam", bpy.data.cameras.new("LD_Cam"))
    if cam.name not in bpy.context.scene.collection.objects:
        bpy.context.scene.collection.objects.link(cam)
    cam.data.lens = 35
    d = max(row_w * 0.75, row_h * 3.0, 0.8)  # small forbs need a close camera
    cx = row_w / 2
    cam.location = Vector((cx, -d, max(row_h * 0.75, 0.6) + d * 0.18))
    tgt = Vector((cx, 0.0, max(row_h * 0.38, 0.12)))
    cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam
    return cam


def main() -> int:
    args = parse()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    cat = json.loads(CAT.read_text())
    ground()
    setup_lighting("sunny", scene)
    set_view_mode(scene, "ground")
    setup_cycles(scene, "preview")
    scene.cycles.samples = args.samples
    scene.cycles.transparent_max_bounces = 32
    scene.render.resolution_x, scene.render.resolution_y = 800, 450
    OUT.mkdir(parents=True, exist_ok=True)
    by_asset: dict[str, list] = {}
    for part, p in cat["parts"].items():
        by_asset.setdefault(p["asset"], []).append(p)
    tiles = {slug: [(p["part"], "L0") for p in parts] for slug, parts in by_asset.items()}
    for part in ("fir_sapling_a", "pine_sapling_small_a", "root_cluster_02_d"):
        tiles[f"compare_{part}"] = part  # source vs L0 vs L1 of a decimated part
    log = {}
    for tile, items in tiles.items():
        if args.tiles and tile not in args.tiles:
            continue
        made = []
        x = 0.0
        hmax = 0.0
        if not isinstance(items, str):
            for part, lvl in items:
                p = cat["parts"][part]
                col = link([p["levels"][lvl]["collection"]])[p["levels"][lvl]["collection"]]
                w = max(p["dimensions_m"]["x"], 0.05)
                if p["asset"] == "moss_01":
                    w = 0.05
                made.append(instance(col, (x + w / 2, 0.0, 0.0)))
                x += w + (0.02 if p["asset"] == "moss_01" else 0.25)
                hmax = max(hmax, p["dimensions_m"]["z_max"])
            info = {"parts": [i[0] for i in items], "tris_L0": sum(cat["parts"][i[0]]["levels"]["L0"]["tris"] for i in items)}
        else:  # source vs L0 vs L1 for decimated parts
            info = {"rows": []}
            for part in (items,):
                p = cat["parts"][part]
                src = append_source(p["asset"], p["source_object"])
                bb_w = p["dimensions_m"]["x"]
                # place the source with its own recentring (same as the library processing)
                src.location = Vector(src.location) + Vector((x + bb_w / 2 + p["recentre_xy_m"][0], p["recentre_xy_m"][1], 0))
                made.append(src)
                cols = link([p["levels"]["L0"]["collection"], p["levels"]["L1"]["collection"]])
                made.append(instance(cols[p["levels"]["L0"]["collection"]], (x + bb_w * 1.5 + 0.3, 0, 0)))
                made.append(instance(cols[p["levels"]["L1"]["collection"]], (x + bb_w * 2.5 + 0.6, 0, 0)))
                info["rows"].append({"part": part, "order": ["source", "L0", "L1"], "tris": [p["source_tris_evaluated"],
                                     p["levels"]["L0"]["tris"], p["levels"]["L1"]["tris"]]})
                x += bb_w * 3 + 1.4
                hmax = max(hmax, p["dimensions_m"]["z_max"])
        refs = scale_refs(x + 0.4) if hmax > 0.5 else []
        cam = camera(x + (0.8 if refs else 0.0), max(hmax, 0.25))
        path = OUT / f"{tile}.png"
        scene.render.filepath = str(path)
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        info.update({"elapsed_s": round(time.perf_counter() - t0, 1), "path": str(path.relative_to(REPO)), "samples": args.samples,
                     "camera": [round(c, 3) for c in cam.location], "row_width_m": round(x, 3), "max_height_m": round(hmax, 3)})
        log[tile] = info
        print(f"  tile {tile}: {info['elapsed_s']} s")
        for o in made + refs:
            bpy.data.objects.remove(o, do_unlink=True)
    (OUT / "tiles.json").write_text(json.dumps(log, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
