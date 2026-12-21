"""Build the untextured terrain in Blender from the layout and MEASURE the real Blender surface.

Run (headless):
    "$BLENDER" -b --factory-startup --python forest/blender/build_terrain_only.py -- [--render] [--samples 64]

Outputs:
    forest/blender/terrain_only.blend                 (terrain mesh + context proxies + cameras)
    forest/exports/validation/blender_surface.npz     (vertex z, triangle slopes, BVH ray-cast heights)
    forest/exports/validation/blender_surface.json    (summary)
    forest/exports/renders/terrain/*.png           (with --render: clay visualisation)

The measurement reads back what Blender actually stores/evaluates (vertex coordinates, polygon
normals, BVH ray casts on the evaluated object) so the MuJoCo check can compare real surfaces.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from forest.worldgen.config import Grid  # noqa: E402  (numpy-only modules)
from forest.worldgen.geometry import sample_surface  # noqa: E402
from forest.worldgen.io import heightfield_hash  # noqa: E402
from forest.worldgen.samples import cell_probes, node_probes  # noqa: E402
from forest.worldgen.zones import ZONE_NAMES  # noqa: E402

LAYOUT = REPO / "forest" / "exports" / "layout"
VALID = REPO / "forest" / "exports" / "validation"
RENDERS = REPO / "forest" / "exports" / "renders" / "terrain"


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--blend-out", type=Path, default=REPO / "forest" / "blender" / "terrain_only.blend")
    return ap.parse_args(argv)


def get_collection(name: str, parent=None):
    col = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    parent = parent or bpy.context.scene.collection
    if col.name not in parent.children:
        parent.children.link(col)
    return col


def build_terrain_mesh(H: np.ndarray, meta: dict) -> bpy.types.Object:
    n = H.shape[0]
    dx = meta["grid_spacing_m"]
    half = meta["half_extent_m"]
    xs = -half + np.arange(n) * dx
    X, Y = np.meshgrid(xs, xs)
    co = np.stack([X, Y, H.astype(np.float64)], axis=-1).reshape(-1, 3).astype(np.float32)

    v = np.arange(n * n, dtype=np.int64).reshape(n, n)
    sw, se, ne, nw = v[:-1, :-1], v[:-1, 1:], v[1:, 1:], v[1:, :-1]
    t0 = np.stack([sw, se, ne], axis=-1)  # SW-SE-NE
    t1 = np.stack([sw, ne, nw], axis=-1)  # SW-NE-NW  (MuJoCo hfield split)
    tris = np.stack([t0, t1], axis=2).reshape(-1, 3).astype(np.int32)
    nf = tris.shape[0]

    mesh = bpy.data.meshes.new("Terrain_Visual")
    mesh.vertices.add(n * n)
    mesh.vertices.foreach_set("co", co.ravel())
    mesh.loops.add(nf * 3)
    mesh.loops.foreach_set("vertex_index", tris.ravel())
    mesh.polygons.add(nf)
    mesh.polygons.foreach_set("loop_start", np.arange(0, nf * 3, 3, dtype=np.int32))
    mesh.update(calc_edges=True)
    try:
        mesh.shade_smooth()
    except AttributeError:
        mesh.polygons.foreach_set("use_smooth", np.ones(nf, dtype=bool))
    obj = bpy.data.objects.new("Terrain_Visual", mesh)
    return obj, tris


def zone_vertex_colors(meta: dict, mesh) -> None:
    """Visual-only colour attribute: zones + slope tint (for the layout clay renders)."""
    m = LAYOUT / "masks"
    pad = np.load(m / "node_pad_sdf.npy") <= 0.0
    trail = np.load(m / "node_trail_edge_dist.npy") <= 0.0
    clearing = np.load(m / "node_clearing_norm.npy") <= 1.0
    chall = np.load(m / "node_challenge_norm.npy") <= 1.0
    H = np.load(LAYOUT / "heightfield.npy").astype(np.float64)
    gy, gx = np.gradient(H, meta["grid_spacing_m"])
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    # linear-space colours (AgX display): deep forest green on flats -> olive/ochre on slopes
    t = np.clip(slope / 18.0, 0, 1)[..., None]
    col = (1 - t) * np.array([0.045, 0.105, 0.030]) + t * np.array([0.190, 0.150, 0.045])
    col = np.where(chall[..., None], col * 0.45 + np.array([0.32, 0.075, 0.03]) * 0.55, col)
    col = np.where(clearing[..., None], np.array([0.11, 0.17, 0.045]), col)
    col = np.where(trail[..., None], np.array([0.36, 0.28, 0.16]), col)
    col = np.where(pad[..., None], np.array([0.30, 0.235, 0.14]), col)
    rgba = np.concatenate([col, np.ones(col.shape[:2] + (1,))], axis=-1).reshape(-1, 4).astype(np.float32)
    attr = mesh.color_attributes.new("sf_zone_color", "FLOAT_COLOR", "POINT")
    attr.data.foreach_set("color", rgba.ravel())
    # numeric masks kept on the mesh for later Geometry Nodes scattering
    for name, arr in (("sf_trail_edge_dist", np.load(m / "node_trail_edge_dist.npy")), ("sf_clearing_norm", np.load(m / "node_clearing_norm.npy"))):
        a = mesh.attributes.new(name, "FLOAT", "POINT")
        a.data.foreach_set("value", arr.astype(np.float32).ravel())


def measure(obj, tris_expected: np.ndarray, H: np.ndarray, meta: dict) -> dict:
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    n = H.shape[0]
    nv, nf = len(me.vertices), len(me.polygons)
    co = np.zeros(nv * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    vidx = np.zeros(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", vidx)
    lstart = np.zeros(nf, dtype=np.int32)
    me.polygons.foreach_get("loop_start", lstart)
    tri_v = vidx[(lstart[:, None] + np.arange(3)[None, :])]
    topology_ok = bool(np.array_equal(tri_v, tris_expected)) and nv == n * n
    normals = np.zeros(nf * 3, dtype=np.float32)
    me.polygons.foreach_get("normal", normals)
    normals = normals.reshape(-1, 3).astype(np.float64)
    tri_slopes = np.degrees(np.arccos(np.clip(np.abs(normals[:, 2]), 0, 1))).reshape(n - 1, n - 1, 2)
    ev.to_mesh_clear()

    bvh = BVHTree.FromObject(obj, deps)
    top = float(H.max()) + 10.0
    down = Vector((0.0, 0.0, -1.0))

    def cast(xy: np.ndarray) -> np.ndarray:
        out = np.full(len(xy), np.nan)
        for k, (x, y) in enumerate(xy):
            hit = bvh.ray_cast(Vector((float(x), float(y), top)), down)
            if hit[0] is not None:
                out[k] = hit[0].z
        return out

    half = meta["half_extent_m"]
    dx = meta["grid_spacing_m"]
    xs = -half + np.arange(n) * dx
    grid = Grid(size=meta["size_m"], spacing=dx)
    t0 = time.perf_counter()
    rnd = np.load(LAYOUT / "samples" / "random_xy.npy")
    table = np.load(LAYOUT / "samples" / "trail_table.npy")
    ray_random = cast(rnd)
    ray_tc = cast(table[:, 3:5])
    ray_tl = cast(table[:, 5:7])
    ray_tr = cast(table[:, 7:9])
    # identical probe sets to the MuJoCo check: nodes nudged into triangle interiors, 2 points per cell
    ray_nodes = cast(node_probes(grid).reshape(-1, 2)).reshape(n, n)
    ray_cells = cast(cell_probes(grid).reshape(-1, 2)).reshape(n - 1, n - 1, 2)
    t_rays = time.perf_counter() - t0

    vertex_z = co[:, 2].reshape(n, n)
    return {
        "arrays": {
            "heightfield_sha16": np.array(heightfield_hash(H)),
            "topology_sw_ne": np.array(topology_ok),
            "vertex_z": vertex_z,
            "vertex_xy_max_err": np.array(float(max(np.max(np.abs(co[:, 0] - np.tile(xs, n))), np.max(np.abs(co[:, 1] - np.repeat(xs, n)))))),
            "tri_slopes_deg": tri_slopes.astype(np.float32),
            "ray_random_z": ray_random,
            "ray_trail_center_z": ray_tc,
            "ray_trail_left_z": ray_tl,
            "ray_trail_right_z": ray_tr,
            "ray_nodes_z": ray_nodes,
            "ray_cells_z": ray_cells,
        },
        "summary": {
            "blender_version": bpy.app.version_string,
            "vertices": nv,
            "triangles": nf,
            "topology_sw_ne": topology_ok,
            "vertex_z_max_abs_err_vs_heightfield_m": float(np.max(np.abs(vertex_z.astype(np.float64) - H))),
            "ray_node_probes_max_abs_err_vs_heightfield_m": float(np.nanmax(np.abs(ray_nodes - sample_surface(H, grid, *node_probes(grid).reshape(-1, 2).T).reshape(n, n)))),
            "ray_misses": int(sum(np.isnan(a).sum() for a in (ray_nodes, ray_cells, ray_random, ray_tc, ray_tl, ray_tr))),
            "blender_tri_slope_max_deg": float(tri_slopes.max()),
            "rays_cast": int(ray_nodes.size + ray_cells.size + len(rnd) + 3 * len(table)),
            "ray_time_s": round(t_rays, 2),
        },
    }


# ------------------------------------------------------------------------------------ visualisation


def setup_render(samples: int):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = True
        scene.cycles.device = "GPU"
    except Exception as exc:  # pragma: no cover - CPU fallback
        print("Metal unavailable, CPU render:", exc)
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = True
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = -0.4
    for want in ("AgX - Medium High Contrast", "Medium High Contrast", "AgX - Punchy", "Punchy"):
        try:
            scene.view_settings.look = want
            print("layout render look:", want)
            break
        except TypeError:
            continue

    world = bpy.data.worlds.new("Terrain_World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    sky = nt.nodes.new("ShaderNodeTexSky")
    try:
        sky.sky_type = "NISHITA"
        sky.sun_elevation = math.radians(38)
        sky.sun_rotation = math.radians(135)
    except Exception:
        pass
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.22

    sun = bpy.data.lights.new("Terrain_Sun", "SUN")
    sun.energy = 2.6
    sun.angle = math.radians(1.0)
    sun.color = (1.0, 0.96, 0.9)
    so = bpy.data.objects.new("Terrain_Sun", sun)
    so.rotation_euler = (math.radians(52), 0.0, math.radians(-40))
    return so


def clay_material():
    mat = bpy.data.materials.new("Terrain_TerrainZones")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    attr = nt.nodes.new("ShaderNodeVertexColor")
    attr.layer_name = "sf_zone_color"
    # 0.5 m contour lines from object-space Z (true meters even when the object is exaggerated)
    tex = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    div = nt.nodes.new("ShaderNodeMath")
    div.operation = "DIVIDE"
    div.inputs[1].default_value = 0.5
    frac = nt.nodes.new("ShaderNodeMath")
    frac.operation = "PINGPONG"
    frac.inputs[1].default_value = 0.5
    line = nt.nodes.new("ShaderNodeMath")
    line.operation = "LESS_THAN"
    line.inputs[1].default_value = 0.035
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["B"].default_value = (0.35, 0.33, 0.28, 1.0)
    nt.links.new(tex.outputs["Object"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], div.inputs[0])
    nt.links.new(div.outputs[0], frac.inputs[0])
    nt.links.new(frac.outputs[0], line.inputs[0])
    nt.links.new(line.outputs[0], mix.inputs["Factor"])
    nt.links.new(attr.outputs["Color"], mix.inputs["A"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.92
    return mat


def add_context_proxies(col, pad_z: float):
    """Simple boxes for scale (NOT physics; real cabin comes in cabin)."""
    zones = json.loads((LAYOUT / "zones.json").read_text())
    cab = zones["cabin"]
    mat = bpy.data.materials.new("Terrain_ContextBox")
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.42, 0.27, 0.17, 1)
    for key, h in (("main", 3.2), ("annex", 2.4), ("porch", 0.35), ("steps", 0.18), ("ramp", 0.18)):
        r = cab[key]
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        o = bpy.context.active_object
        o.name = f"Terrain_context_{key}"
        o.scale = (r["xmax"] - r["xmin"], r["ymax"] - r["ymin"], h)
        o.location = ((r["xmin"] + r["xmax"]) / 2, (r["ymin"] + r["ymax"]) / 2, pad_z + h / 2)
        o.data.materials.append(mat)
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)


def add_camera(col, name, loc, target, lens=35.0, ortho_scale=None):
    cam = bpy.data.cameras.new(name)
    cam.clip_end = 1000
    if ortho_scale:
        cam.type = "ORTHO"
        cam.ortho_scale = ortho_scale
    else:
        cam.lens = lens
    o = bpy.data.objects.new(name, cam)
    o.location = loc
    d = Vector(target) - Vector(loc)
    o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    col.objects.link(o)
    return o


def render(cam, path: Path, res):
    scene = bpy.context.scene
    scene.camera = cam
    scene.render.resolution_x, scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(path)
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    return round(time.perf_counter() - t0, 1)


# ------------------------------------------------------------------------------------ main


def main():
    args = parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    H = np.load(LAYOUT / "heightfield.npy")
    meta = json.loads((LAYOUT / "heightfield.json").read_text())
    assert meta["heightfield_sha16"] == heightfield_hash(H), "heightfield.json does not match heightfield.npy"

    terrain_col = get_collection("00_Terrain")
    obj, tris = build_terrain_mesh(H, meta)
    terrain_col.objects.link(obj)
    obj["sf_id"] = "terrain"
    obj["sf_class"] = "terrain"
    obj["sf_semantic_id"] = 1
    obj["sf_heightfield_sha16"] = meta["heightfield_sha16"]
    obj["sf_physics"] = json.dumps(
        {"type": "hfield", "file": "physics/exports/terrain_hfield.bin", "size": [meta["half_extent_m"], meta["half_extent_m"], meta["elevation_range_m"], 1.0], "pos": [0, 0, 0]}
    )
    zone_vertex_colors(meta, obj.data)

    t0 = time.perf_counter()
    res = measure(obj, tris, H.astype(np.float64), meta)
    res["summary"]["measure_time_s"] = round(time.perf_counter() - t0, 2)
    VALID.mkdir(parents=True, exist_ok=True)
    np.savez(VALID / "blender_surface.npz", **res["arrays"])
    print("BLENDER_MEASURE", json.dumps(res["summary"]))

    # viewing setup is always saved in the .blend; images are only rendered with --render
    obj.data.materials.append(clay_material())
    ctx_col = get_collection("Terrain_Context_NotPhysics")
    add_context_proxies(ctx_col, meta["cabin_pad_height_m"])
    light_col = get_collection("70_Lighting")
    light_col.objects.link(setup_render(args.samples))
    cam_col = get_collection("80_Cameras")
    cams = {
        "oblique_true_scale": (add_camera(cam_col, "CAM_Oblique", (-62, -78, 58), (2, 2, 0), lens=30), (1600, 1000)),
        "topdown_ortho": (add_camera(cam_col, "CAM_TopDown", (0, 0, 60), (0, 0, 0), ortho_scale=101), (1200, 1200)),
        "low_oblique_from_se": (add_camera(cam_col, "CAM_LowOblique", (58, -52, 14), (-4, 4, 1.0), lens=28), (1600, 900)),
    }
    bpy.context.scene.camera = cams["oblique_true_scale"][0]
    renders = {}
    if args.render:
        RENDERS.mkdir(parents=True, exist_ok=True)
        for name, (cam, rres) in cams.items():
            renders[name] = render(cam, RENDERS / f"{name}.png", rres)
        # 3x vertical exaggeration view (visualisation only — object scale reverted before saving)
        obj.scale.z = 3.0
        for o in ctx_col.objects:
            o.location.z = o.location.z - meta["cabin_pad_height_m"] + 3.0 * meta["cabin_pad_height_m"]
        renders["oblique_3x_vertical"] = render(cams["oblique_true_scale"][0], RENDERS / "oblique_3x_vertical.png", (1600, 1000))
        obj.scale.z = 1.0
        for o in ctx_col.objects:
            o.location.z = o.location.z - 3.0 * meta["cabin_pad_height_m"] + meta["cabin_pad_height_m"]
        bpy.context.scene.camera = cams["oblique_true_scale"][0]
        print("BLENDER_RENDERS", json.dumps(renders))

    summary = dict(res["summary"])
    summary["renders_s"] = renders
    summary["zone_names"] = ZONE_NAMES
    (VALID / "blender_surface.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    args.blend_out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.blend_out), compress=True)
    print("saved", args.blend_out)


if __name__ == "__main__":
    main()
