"""Tree instances from placements.json (stdlib + numpy + bpy only).

Every tree is one empty that instances a *linked* SRC_TREE_<variant>_LOD<k> collection from
forest/assets/library/trees.blend (never the parent collection). The transform comes verbatim from
placements.json (location, rotation_quat_wxyz, uniform scale). LOD selection only swaps instance_collection
per camera at render time: it never touches transforms, colliders or the world placements.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

REPO = Path(__file__).resolve().parents[3]
LIB = REPO / "forest" / "assets" / "library" / "trees.blend"
PLACEMENTS = REPO / "forest" / "exports" / "layout" / "placements.json"
LAYER_COLLECTIONS = {"canopy": "20_Trees_Canopy", "young": "20_Trees_Young"}


def load_placements(path: Path = PLACEMENTS) -> dict:
    return json.loads(Path(path).read_text())


def link_lod_collections(doc: dict, lib: Path = LIB) -> dict[str, bpy.types.Collection]:
    """Link every SRC_TREE_<variant>_LOD<k> used by the placements (relative library path)."""
    want = sorted({c for v in doc["tree_variants"].values() for c in v["lod_collections"]})
    missing = [n for n in want if n not in bpy.data.collections]
    if missing:
        with bpy.data.libraries.load(str(lib), link=True, relative=True) as (src, dst):
            absent = [n for n in missing if n not in src.collections]
            if absent:
                raise RuntimeError(f"tree library lacks collections: {absent}")
            dst.collections = missing
    return {n: bpy.data.collections[n] for n in want}


def clear_trees(root: bpy.types.Collection) -> int:
    """Remove every object and child collection under 20_Trees (idempotent rebuilds)."""
    n = 0

    def walk(col):
        nonlocal n
        for ch in list(col.children):
            walk(ch)
            bpy.data.collections.remove(ch)
        for o in list(col.objects):
            bpy.data.objects.remove(o, do_unlink=True)
            n += 1

    walk(root)
    return n


def lod_for_distance(d: float, bands) -> int:
    for k, b in enumerate(bands):
        if d < b:
            return k
    return len(bands)


def populate(doc: dict, root: bpy.types.Collection, default_lod: int = 2) -> list[bpy.types.Object]:
    lods = link_lod_collections(doc)
    subs = {}
    for layer, name in LAYER_COLLECTIONS.items():
        col = bpy.data.collections.new(name)
        root.children.link(col)
        subs[layer] = col
    objs = []
    for t in doc["trees"]:
        o = bpy.data.objects.new(t["name"], None)
        o.instance_type = "COLLECTION"
        o.instance_collection = lods[t["lod_collections"][default_lod]]
        o.location = Vector(t["location"])
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = Quaternion(t["rotation_quat_wxyz"])
        o.scale = (t["scale"],) * 3
        o.empty_display_size = 0.5
        o.display_type = "BOUNDS"  # light viewport: instanced trees drawn as bounds
        o.pass_index = int(t["sf_semantic_id"])
        o["sf_id"] = t["sf_id"]
        o["sf_instance_id"] = int(t["sf_instance_id"])
        o["sf_class"] = t["sf_class"]
        o["sf_semantic_id"] = int(t["sf_semantic_id"])
        o["sf_physics"] = json.dumps(t["sf_physics"], sort_keys=True)
        o["sf_variant"] = t["variant"]
        o["sf_layer"] = t["layer"]
        o["sf_lod"] = default_lod
        o["sf_height_m"] = float(t["height_m"])
        subs[t["layer"]].objects.link(o)
        objs.append(o)
    return objs


def tree_objects() -> list[bpy.types.Object]:
    """Local tree instance empties (the linked library source objects also carry sf_class = 'tree')."""
    objs = (o for o in bpy.data.objects
            if o.library is None and o.instance_type == "COLLECTION" and "sf_instance_id" in o and o.get("sf_class") == "tree")
    return sorted(objs, key=lambda o: o["sf_instance_id"])


def axis_distance(cam_loc: Vector, o: bpy.types.Object) -> float:
    """Distance from the camera to the tree's vertical axis segment [z, z + height] (horizontal distance for a
    ground camera, the tree library switch-distance definition)."""
    x, y, z = o.location
    h = float(o.get("sf_height_m", 20.0))
    dz = 0.0 if z <= cam_loc.z <= z + h else min(abs(cam_loc.z - z), abs(cam_loc.z - z - h))
    return math.hypot(math.hypot(cam_loc.x - x, cam_loc.y - y), dz)


def assign_lods(cam: bpy.types.Object, objs, bands, doc: dict, force: int | None = None, max_lod: int = 3) -> dict:
    """Render-only LOD switch by distance to the camera. Returns LOD counts and instanced triangles."""
    link_lod_collections(doc)  # LODs without users are not kept in the saved .blend: (re)link on demand
    by_name = {t["name"]: t for t in doc["trees"]}
    loc = cam.matrix_world.translation
    counts = [0, 0, 0, 0]
    tris = 0
    for o in objs:
        k = force if force is not None else min(lod_for_distance(axis_distance(loc, o), bands), max_lod)
        t = by_name[o.name]
        col = bpy.data.collections[t["lod_collections"][k]]
        if o.instance_collection != col:
            o.instance_collection = col
        o["sf_lod"] = k
        counts[k] += 1
        tris += int(doc["tree_variants"][t["variant"]]["lod_tris"][k])
    return {"lod_counts": counts, "instanced_tris": tris}


def verify_transforms(objs, doc: dict) -> dict:
    """Objects in the .blend == placements.json (names, variants, location, rotation, scale, LOD source)."""
    by_name = {o.name: o for o in objs}
    errs = {"location_m": 0.0, "rotation": 0.0, "scale": 0.0, "matrix": 0.0}
    issues = []
    for t in doc["trees"]:
        o = by_name.get(t["name"])
        if o is None:
            issues.append(f"missing {t['name']}")
            continue
        errs["location_m"] = max(errs["location_m"], (o.location - Vector(t["location"])).length)
        q = Quaternion(t["rotation_quat_wxyz"]).normalized()
        errs["rotation"] = max(errs["rotation"], abs(o.rotation_quaternion.normalized().rotation_difference(q).angle))
        errs["scale"] = max(errs["scale"], max(abs(s - t["scale"]) for s in o.scale))
        M = np.array(o.matrix_world)
        R = np.array(q.to_matrix()) * t["scale"]
        E = np.eye(4)
        E[:3, :3] = R
        E[:3, 3] = t["location"]
        errs["matrix"] = max(errs["matrix"], float(np.abs(M - E).max()))
        if o.instance_collection is None or o.instance_collection.name not in t["lod_collections"]:
            issues.append(f"{t['name']}: instance collection {o.instance_collection} not a LOD of {t['variant']}")
        if o.instance_collection is not None and o.instance_collection.library is None:
            issues.append(f"{t['name']}: instance collection is local, expected a library link")
        for key in ("sf_id", "sf_class", "sf_semantic_id"):
            if o.get(key) != t[key]:
                issues.append(f"{t['name']}: {key} {o.get(key)!r} != {t[key]!r}")
        if json.loads(o["sf_physics"]) != t["sf_physics"]:
            issues.append(f"{t['name']}: sf_physics differs")
    extra = sorted(set(by_name) - {t["name"] for t in doc["trees"]})
    if extra:
        issues.append(f"extra tree objects: {extra[:5]}")
    ok = not issues and errs["location_m"] <= 1e-5 and errs["rotation"] <= 1e-5 and errs["scale"] <= 1e-6 and errs["matrix"] <= 2e-5
    return {"pass": ok, "n_objects": len(objs), "n_placements": len(doc["trees"]), "max_errors": errs, "issues": issues[:20]}


def verify_ground(terrain: bpy.types.Object, objs) -> dict:
    """Trunk origins vs the actual Blender terrain mesh (BVH ray cast straight down at each trunk centre)."""
    from mathutils.bvhtree import BVHTree

    deps = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(terrain, deps)
    mw = terrain.matrix_world
    inv = mw.inverted()
    errs = []
    for o in objs:
        x, y, z = o.location
        hit = bvh.ray_cast(inv @ Vector((x, y, 100.0)), (inv.to_3x3() @ Vector((0, 0, -1))).normalized(), 500.0)
        if hit[0] is None:
            errs.append(float("inf"))
            continue
        errs.append(abs((mw @ hit[0]).z - z))
    e = np.asarray(errs)
    return {"pass": bool(np.all(e <= 1e-4)), "max_abs_err_m": float(e.max()), "mean_abs_err_m": float(e.mean()), "n": int(len(e))}


# --------------------------------------------------------------------------- obstacles (rocks, logs, stumps)

OBST_LIB = REPO / "forest" / "assets" / "library" / "obstacles.blend"
OBST_CATALOG = REPO / "forest" / "assets" / "obstacle_catalog.json"
OBST_COLLECTIONS = {"rock": "30_Obstacles_Rocks", "log": "30_Obstacles_Logs", "stump": "30_Obstacles_Stumps"}


def link_obstacle_collections(doc: dict, lib: Path = OBST_LIB) -> dict[str, bpy.types.Collection]:
    want = sorted({o["collection"] for o in doc.get("obstacles", [])})
    missing = [n for n in want if n not in bpy.data.collections]
    if missing:
        with bpy.data.libraries.load(str(lib), link=True, relative=True) as (src, dst):
            absent = [n for n in missing if n not in src.collections]
            if absent:
                raise RuntimeError(f"obstacle library lacks collections: {absent}")
            dst.collections = missing
    return {n: bpy.data.collections[n] for n in want}


def populate_obstacles(doc: dict, root: bpy.types.Collection) -> list[bpy.types.Object]:
    cols = link_obstacle_collections(doc)
    subs = {}
    for cls, name in OBST_COLLECTIONS.items():
        col = bpy.data.collections.new(name)
        root.children.link(col)
        subs[cls] = col
    objs = []
    for t in doc.get("obstacles", []):
        o = bpy.data.objects.new(t["name"], None)
        o.instance_type = "COLLECTION"
        o.instance_collection = cols[t["collection"]]
        o.location = Vector(t["location"])
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = Quaternion(t["rotation_quat_wxyz"])
        o.scale = (t["scale"],) * 3
        o.empty_display_size = 0.3
        o.pass_index = int(t["sf_semantic_id"])
        o["sf_id"] = t["sf_id"]
        o["sf_instance_id"] = int(t["sf_instance_id"])
        o["sf_class"] = t["sf_class"]
        o["sf_semantic_id"] = int(t["sf_semantic_id"])
        o["sf_physics"] = json.dumps(t["sf_physics"], sort_keys=True)
        o["sf_variant"] = t["variant"]
        subs[t["class"]].objects.link(o)
        objs.append(o)
    return objs


def obstacle_objects() -> list[bpy.types.Object]:
    objs = (o for o in bpy.data.objects
            if o.library is None and o.instance_type == "COLLECTION" and o.get("sf_class") in OBST_COLLECTIONS)
    return sorted(objs, key=lambda o: o["sf_instance_id"])


def verify_obstacles(objs, doc: dict, terrain: bpy.types.Object) -> dict:
    """.blend obstacles == placements.json; visual (instanced source mesh) and physics proxies share one transform;
    every ground-contact point is at or below the actual Blender terrain mesh (BVH ray cast)."""
    from mathutils.bvhtree import BVHTree

    cat = json.loads(OBST_CATALOG.read_text())["variants"]
    by_name = {o.name: o for o in objs}
    deps = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(terrain, deps)
    errs = {"matrix": 0.0, "proxy_m": 0.0, "source_bbox_m": 0.0}
    gaps, issues = [], []
    for t in doc.get("obstacles", []):
        o = by_name.get(t["name"])
        if o is None:
            issues.append(f"missing {t['name']}")
            continue
        q = Quaternion(t["rotation_quat_wxyz"]).normalized()
        E = np.eye(4)
        E[:3, :3] = np.array(q.to_matrix()) * t["scale"]
        E[:3, 3] = t["location"]
        M = np.array(o.matrix_world)
        errs["matrix"] = max(errs["matrix"], float(np.abs(M - E).max()))
        v = cat[t["variant"]]
        # physics proxy recomputed through the Blender object matrix
        p = v["proxy"]
        if p["type"] == "mesh_convex_hull":
            L = np.c_[np.array(p["vertices_local"]), np.ones(len(p["vertices_local"]))]
            W = (M @ L.T).T[:, :3]
            errs["proxy_m"] = max(errs["proxy_m"], float(np.abs(W - np.array(t["sf_physics"]["geoms_world"][0]["vertices_world"])).max()))
        else:
            for g_loc, g_w in zip(p["geoms"], t["sf_physics"]["geoms_world"]):
                F = np.c_[np.array(g_loc["fromto"]).reshape(2, 3), np.ones(2)]
                W = (M @ F.T).T[:, :3]
                errs["proxy_m"] = max(errs["proxy_m"], float(np.abs(W.reshape(-1) - np.array(g_w["fromto"])).max()))
        # the instanced visual source mesh is the catalogued one (bbox in the local frame)
        src = next(iter(o.instance_collection.objects))
        bb = np.array([c[:] for c in src.bound_box])
        d = v["dimensions_m"]
        errs["source_bbox_m"] = max(errs["source_bbox_m"], abs(float(np.ptp(bb[:, 0])) - d["x"]), abs(float(np.ptp(bb[:, 1])) - d["y"]),
                                    abs(float(bb[:, 2].min()) - d["z_min"]), abs(float(bb[:, 2].max()) - d["z_max"]))
        if o.instance_collection.library is None:
            issues.append(f"{t['name']}: local instance collection, expected a library link")
        C = np.c_[np.array(v["contact_local"]), np.ones(len(v["contact_local"]))]
        for w in (M @ C.T).T[:, :3]:
            hit = bvh.ray_cast(Vector((w[0], w[1], 200.0)), Vector((0, 0, -1)), 500.0)
            gaps.append(float("inf") if hit[0] is None else w[2] - (terrain.matrix_world @ hit[0]).z)
        if json.loads(o["sf_physics"]) != t["sf_physics"]:
            issues.append(f"{t['name']}: sf_physics differs")
    extra = sorted(set(by_name) - {t["name"] for t in doc.get("obstacles", [])})
    if extra:
        issues.append(f"extra obstacle objects: {extra[:5]}")
    g = np.asarray(gaps) if gaps else np.zeros(1)
    ok = (not issues and errs["matrix"] <= 2e-5 and errs["proxy_m"] <= 2e-4 and errs["source_bbox_m"] <= 2e-3 and float(g.max()) <= 1e-4)
    return {"pass": ok, "n_objects": len(objs), "n_placements": len(doc.get("obstacles", [])), "max_errors": errs,
            "contact_gap_blender_max_m": float(g.max()), "contact_points": int(len(g)), "issues": issues[:20]}
