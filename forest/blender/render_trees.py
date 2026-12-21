"""tree library look-dev renders of individual trees (separate file; never the world .blend).

Run (headless):
    "$BLENDER" -b --factory-startup --python forest/blender/render_trees.py -- \
        [--variants birch_v01 ...] [--views tt d05_up d15 ...] [--quality draft|preview] [--res-scale 1.0]

The trees are *linked* from forest/assets/library/trees.blend and placed as collection instances
(the same mechanism placement will use). Ground = a flat look-dev patch with the base scene forest-floor material;
lighting = the base scene sunny / misty rigs. Outputs:
    forest/exports/renders/c3a/<variant>/<view>.png
    forest/exports/renders/c3a/render_log.json      (time, Cycles peak memory, RSS, triangles)
    forest/blender/tree_lookdev.blend
"""

from __future__ import annotations

import argparse
import json
import math
import re
import resource
import sys
import time
import tomllib
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "."))

from forest.blender.common.lighting import derived_record, set_view_mode, setup_cycles, setup_lighting  # noqa: E402
from forest.blender.common.materials import build_terrain_material  # noqa: E402
from forest.blender.common.tree_materials import set_season  # noqa: E402

LIB = REPO / "forest" / "assets" / "library" / "trees.blend"
OUT = REPO / "forest" / "exports" / "renders" / "c3a"
LOOKDEV = REPO / "forest" / "blender" / "tree_lookdev.blend"
TREES = REPO / "forest" / "exports" / "trees"
CFG = tomllib.loads((REPO / "forest" / "config" / "trees.toml").read_text())

ALL_VIEWS = ["tt", "d05_up", "d15", "d40", "d100", "bark", "crown_backlit", "top", "misty",
             "season_early_autumn", "season_peak_autumn", "collider", "mask_side", "mask_top"]

_stats = {"last": ""}


def _stats_handler(stats):
    _stats["last"] = stats if isinstance(stats, str) else str(stats)


def peak_mb() -> float | None:
    m = re.search(r"Peak[: ]+([\d.]+)\s*([MG])", _stats["last"])
    if not m:
        return None
    v = float(m.group(1))
    return v * 1024 if m.group(2) == "G" else v


def parse():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--views", nargs="*", default=ALL_VIEWS)
    ap.add_argument("--quality", default="preview", choices=["draft", "preview"])
    ap.add_argument("--res-scale", type=float, default=1.0)
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--transparent-bounces", type=int, default=0, help="override (default 16 from sf.lighting.setup_cycles)")
    ap.add_argument("--out", default=str(OUT))
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- scene


def clean():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)


def ground_patch(size=800.0):
    h = size / 2
    verts = [(-h, -h, 0.0), (h, -h, 0.0), (h, h, 0.0), (-h, h, 0.0)]
    me = bpy.data.meshes.new("LD_Ground")
    me.from_pydata(verts, [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new(name="UVMap")
    for li, vi in enumerate(me.polygons[0].vertices):
        uv.data[li].uv = (verts[vi][0], verts[vi][1])  # meters, as the base scene terrain
    # Plain woodland floor (no trail, no pad, not in the clearing)
    for name, val in (("sf_trail_edge_dist", 25.0), ("sf_pad_sdf", 25.0), ("sf_clearing_norm", 3.0), ("sf_slope_deg", 2.0),
                      ("sf_moisture", 0.35), ("sf_canopy_cover", 0.8), ("sf_north", 0.3)):
        a = me.attributes.new(name, "FLOAT", "POINT")
        a.data.foreach_set("value", [val] * 4)
    o = bpy.data.objects.new("LD_Ground", me)
    bpy.context.scene.collection.objects.link(o)
    me.materials.append(build_terrain_material("SF_Terrain_LookDev"))
    return o


def flat_mat(name, rgb, emission=0.0, alpha=1.0):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if emission:
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (*rgb, 1)
        em.inputs["Strength"].default_value = emission
        tp = nt.nodes.new("ShaderNodeBsdfTransparent")
        mx = nt.nodes.new("ShaderNodeMixShader")
        mx.inputs[0].default_value = alpha
        nt.links.new(tp.outputs[0], mx.inputs[1])
        nt.links.new(em.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], out.inputs["Surface"])
    else:
        bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bs.inputs["Base Color"].default_value = (*rgb, 1)
        bs.inputs["Roughness"].default_value = 0.6
        nt.links.new(bs.outputs[0], out.inputs["Surface"])
    return m


def scale_props(at=(3.2, -2.2)):
    """1.75 m human-scale figure and the configured robot envelope box (visual reference only)."""
    rob = tomllib.loads((REPO / "forest" / "config" / "world.toml").read_text())["robot_envelope"]
    objs = []
    bpy.ops.mesh.primitive_cylinder_add(radius=0.22, depth=1.31, location=(at[0], at[1], 0.655 + 0.0))
    body = bpy.context.object
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.12, location=(at[0], at[1], 1.63))
    head = bpy.context.object
    for o in (body, head):
        o.data.materials.append(flat_mat("LD_Scale_Grey", (0.55, 0.55, 0.55)))
        o.name = "LD_Human_1p75m"
        objs.append(o)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(at[0] + 1.3, at[1] + 0.2, rob["height_m"] / 2))
    box = bpy.context.object
    box.scale = (rob["length_m"], rob["width_m"], rob["height_m"])
    box.name = "LD_Robot_Envelope"
    box.data.materials.append(flat_mat("LD_Robot", (0.75, 0.45, 0.12)))
    objs.append(box)
    return objs


def link_tree(vid, name_suffix="LOOKDEV"):
    """Link SRC_TREE_<vid>_LOD<k> (never the parent collection) and place one instance per LOD at the origin."""
    with bpy.data.libraries.load(str(LIB), link=True, relative=True) as (src, dst):
        want = [n for n in src.collections if n.startswith(f"SRC_TREE_{vid}_LOD")]
        dst.collections = [n for n in want if n not in bpy.data.collections]
    insts = {}
    for k in range(4):
        col = bpy.data.collections.get(f"SRC_TREE_{vid}_LOD{k}")
        if col is None:
            continue
        inst = bpy.data.objects.new(f"TREE_{vid}_{name_suffix}_LOD{k}", None)
        inst.instance_type = "COLLECTION"
        inst.instance_collection = col
        bpy.context.scene.collection.objects.link(inst)
        insts[k] = inst
    return insts


def set_instance_var(value: float) -> None:
    """Per-instance colour/season variation (Object Info random) — off for single-variant look-dev views."""
    for m in bpy.data.materials:
        if m.node_tree is not None and (n := m.node_tree.nodes.get("SF_InstanceVar")) is not None:
            n.outputs[0].default_value = value


def capsule_mesh(name, a, b, r, mat):
    a, b = Vector(a), Vector(b)
    d = b - a
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=d.length, vertices=32, location=(a + b) / 2)
    cyl = bpy.context.object
    cyl.rotation_mode = "QUATERNION"
    cyl.rotation_quaternion = d.to_track_quat("Z", "Y")
    objs = [cyl]
    for p in (a, b):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=p, segments=24, ring_count=12)
        objs.append(bpy.context.object)
    for o in objs:
        o.data.materials.append(mat)
        o.name = name
    return objs


def collider_overlay(rec):
    objs = []
    mat = flat_mat("LD_Collider", (1.0, 0.1, 0.05), emission=1.2, alpha=0.22)
    for i, c in enumerate(rec["colliders"]):
        f = c["fromto"]
        objs += capsule_mesh(f"COL_{rec['id']}_{i}", f[:3], f[3:], c["radius"], mat)
    om = flat_mat("LD_Obstruction", (1.0, 0.75, 0.0), emission=3.0, alpha=0.9)
    for w in rec["obstructions"]["woody"]:
        pl = w["polyline"]
        for p0, p1 in zip(pl[:-1], pl[1:]):
            objs += capsule_mesh(f"OBS_{rec['id']}_{w['stem_id']}", p0, p1, max(w["max_radius_m"], 0.01) * 1.3, om)
    return objs


# --------------------------------------------------------------------------- cameras


def camera(name, loc, target, lens=35.0, ortho=None):
    cam = bpy.data.cameras.new(name)
    cam.lens = lens
    cam.clip_start = 0.05
    cam.clip_end = 3000.0
    if ortho:
        cam.type = "ORTHO"
        cam.ortho_scale = ortho
    o = bpy.data.objects.new(name, cam)
    bpy.context.scene.collection.objects.link(o)
    o.location = loc
    d = Vector(target) - Vector(loc)
    o.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    return o


def sun_azimuth() -> float:
    rec = derived_record()
    return math.radians(rec["sun_azimuth_deg_ccw_from_east"])


def view_specs(vid, rec):
    m = rec["measured_stage_a"]
    H, cb = m["height_m"], m["crown_base_m"]
    D = m["crown_diameter_m"]
    az_sun = sun_azimuth()
    front = az_sun + math.radians(150)  # camera roughly with the sun behind-left: lit, readable form
    def pos(dist, az, z):
        return (dist * math.cos(az), dist * math.sin(az), z)
    specs = {}
    fit = lambda h, lens, sensor=36.0: h / (sensor / lens) * 1.12  # noqa: E731 distance to fit height h (vertical sensor)
    for k in range(8):
        az = front + math.radians(45 * k)
        dist = max(fit(H, 50.0, 24.0 * 1.0), 1.4 * D)
        specs[f"tt_{45 * k:03d}"] = dict(loc=pos(dist, az, H * 0.42), tgt=(0, 0, H * 0.47), lens=50, res=(540, 810), mode="studio",
                                         light="sunny", samples=40)
    specs["d05_up"] = dict(loc=pos(5.0, front, 1.6), tgt=(0, 0, cb + 0.35 * (H - cb)), lens=18, res=(960, 720), mode="ground", light="sunny")
    specs["d15"] = dict(loc=pos(15.0, front, 1.6), tgt=(0, 0, H * 0.45), lens=20, res=(720, 960), mode="ground", light="sunny")
    specs["d40"] = dict(loc=pos(40.0, front, 1.6), tgt=(0, 0, H * 0.48), lens=40, res=(720, 960), mode="ground", light="sunny")
    specs["d100"] = dict(loc=pos(100.0, front, 1.6), tgt=(0, 0, H * 0.48), lens=105, res=(720, 960), mode="ground", light="sunny")
    specs["bark"] = dict(loc=pos(1.25, front, 1.35), tgt=(0, 0, 1.15), lens=35, res=(960, 640), mode="ground", light="sunny")
    specs["crown_backlit"] = dict(loc=pos(0.35 * D + 2.0, az_sun + math.pi, 1.6), tgt=(0.5 * math.cos(az_sun), 0.5 * math.sin(az_sun), cb + 0.6 * (H - cb)),
                                  lens=24, res=(960, 640), mode="ground", light="sunny")
    specs["top"] = dict(loc=(0, 0, H + 40), tgt=(0, 0, 0), ortho=D * 1.35, res=(800, 800), mode="studio", light="sunny")
    specs["top_L2"] = dict(specs["top"], lod=2)  # overhead LOD checks (aerial views use LOD2/LOD3)
    specs["top_L3"] = dict(specs["top"], lod=3)
    specs["misty"] = dict(loc=pos(32.0, math.radians(-43) + math.pi, 1.6), tgt=(0, 0, H * 0.45), lens=35, res=(720, 960), mode="ground", light="misty")
    specs["ground_only"] = dict(specs["d15"], no_tree=True)  # memory baseline (tree hidden)
    specs["season_early_autumn"] = dict(specs["d40"], season="early_autumn")
    specs["season_peak_autumn"] = dict(specs["d40"], season="peak_autumn")
    specs["collider"] = dict(loc=pos(4.2, front, 1.5), tgt=(0, 0, 0.8), lens=24, res=(960, 640), mode="ground", light="sunny", overlay=True)
    for k, d in enumerate(CFG["lod"]["bands_m"], start=1):  # LOD k-1 vs LOD k at the switch distance
        # a fixed ground camera (35 mm, 960x540) so the tree has its true on-screen size at the switch distance
        tz = min(H * 0.48, 1.6 + 0.35 * d)
        base = dict(loc=pos(d, front, 1.6), tgt=(0, 0, tz), lens=35.0, res=(960, 540), light="sunny", samples=64)
        for j in sorted({0, k - 1, k}):  # LOD0 reference at every switch distance (c3a-3)
            specs[f"lod{k}_d{int(d)}_L{j}"] = dict(base, mode="ground", lod=j)
            specs[f"lod{k}_d{int(d)}_L{j}_mask"] = dict(base, mode="mask", lod=j, samples=16)
    specs["eevee_lod1"] = dict(specs["d40"], lod=1, engine="eevee")
    side = max(H, D) * 1.08
    specs["mask_side"] = dict(loc=pos(300.0, front, H * 0.5), tgt=(0, 0, H * 0.5), ortho=side, res=(512, 512), mode="mask", light="sunny", samples=16)
    specs["mask_side_90"] = dict(loc=pos(300.0, front + math.pi / 2, H * 0.5), tgt=(0, 0, H * 0.5), ortho=side, res=(512, 512), mode="mask", light="sunny", samples=16)
    specs["mask_top"] = dict(loc=(0, 0, H + 50), tgt=(0, 0, 0), ortho=D * 1.2, res=(512, 512), mode="mask", light="sunny", samples=16)
    return specs


def expand(views):
    out = []
    for v in views:
        if v == "tt":
            out += [f"tt_{45 * k:03d}" for k in range(8)]
        elif v == "mask_side":
            out += ["mask_side", "mask_side_90"]
        else:
            out.append(v)
    return out


# --------------------------------------------------------------------------- repetition + real terrain

WORLD_BLEND = REPO / "forest" / "blender" / "saving_forest_world.blend"


def _variants_of(species, age="mature"):
    out = []
    for v in CFG["variants"]:
        if v["species"] != species or not (TREES / v["id"] / "tree.json").exists():
            continue
        if v.get("overrides", {}).get("age_class", "mature") == age:
            out.append(v["id"])
    return out


def _render(scene, cam, path, res, samples, log, key, extra):
    scene.camera = cam
    scene.render.resolution_x, scene.render.resolution_y = res
    scene.cycles.samples = samples
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    log[key] = {"elapsed_s": round(time.perf_counter() - t0, 1), "resolution": list(res), "samples": samples,
                "process_peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2),
                "path": str(path.relative_to(REPO)), **extra}
    print(f"  {key}: {log[key]['elapsed_s']}s")


def repetition_views(scene, out_root, log, hide):
    """12 jittered instances per species (yaw, +-15 % scale, <= 3 deg tilt, per-instance colour) - look-dev only."""
    rng = np.random.default_rng(20261122)
    spacing = {"birch": 8.0, "beech": 11.0, "spruce": 7.0}
    for o in hide:
        o.hide_render = True
    setup_lighting("sunny", scene)
    set_view_mode(scene, "ground")
    set_instance_var(1.0)
    set_season(CFG["render"]["seasons"][CFG["render"]["default_season"]])
    for sp, dx in spacing.items():
        vids = _variants_of(sp)
        made = []
        Hmax = max(json.loads((TREES / v / "tree.json").read_text())["measured_stage_a"]["height_m"] for v in vids)
        for i in range(12):
            vid = vids[int(rng.integers(0, len(vids)))]
            insts = link_tree(vid, name_suffix=f"REP{i:02d}")
            for k, inst in insts.items():
                if k == 0:
                    inst.location = ((i - 5.5) * dx + rng.normal(0, 0.8), rng.normal(0, 1.5), 0.0)
                    sc = float(rng.uniform(0.85, 1.15))
                    inst.scale = (sc, sc, sc)
                    tilt = math.radians(float(rng.uniform(0, 3.0)))
                    taz = float(rng.uniform(0, 2 * math.pi))
                    inst.rotation_euler = (tilt * math.cos(taz), tilt * math.sin(taz), float(rng.uniform(0, 2 * math.pi)))
                    made.append(inst)
                else:
                    bpy.data.objects.remove(inst, do_unlink=True)
        width = 12 * dx
        dist = width * 0.95
        cam = camera(f"CAM_rep_{sp}", (0, -dist, 1.6), (0, 0, Hmax * 0.42), lens=30)
        setup_cycles(scene, "preview")
        scene.cycles.transparent_max_bounces = CFG["render"].get("transparent_max_bounces", 16)
        _render(scene, cam, out_root / "repetition" / f"{sp}_row.png", (2400, 800), 96, log, f"repetition/{sp}_row",
                {"instances": [o.instance_collection.name for o in made], "lod": 0, "instance_var": 1.0})
        for o in made:
            bpy.data.objects.remove(o, do_unlink=True)
    set_instance_var(0.0)


def terrain_views(scene, out_root, log, hide):
    """Trees on the canonical base scene terrain (linked read-only from the world .blend) along trail A, from the
    base scene trail camera pose. Look-dev only: nothing is written to the world .blend, layout or manifest."""
    from forest.blender.common.cameras import _ground_z, _trail_pose

    for o in hide:
        o.hide_render = True
    with bpy.data.libraries.load(str(WORLD_BLEND), link=True, relative=True) as (src, dst):
        dst.objects = [n for n in ("Terrain_Visual", "Backdrop_Ring") if n in src.objects]
    terr = []
    for o in dst.objects:
        if o is not None:
            scene.collection.objects.link(o)
            terr.append(o)
    tr = next(t for t in json.loads((REPO / "forest/exports/layout/trails.json").read_text())["trails"] if t["name"] == "A_east")
    P = np.array(tr["points"])[:, :2]
    s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    cam_loc, cam_tgt = _trail_pose("A_east", 0.80, 0.42, eye=1.6, tgt_h=1.0)
    rng = np.random.default_rng(7)
    # 15-35 m ahead of the camera (trail fraction 0.80 -> 0.42), both sides, mixed species and LODs by distance
    plan = [("birch_v02", 0.62, 1), ("beech_v01", 0.58, -1), ("birch_v04", 0.55, -1), ("spruce_v02", 0.47, 1),
            ("beech_v03", 0.44, -1), ("birch_v01", 0.66, -1), ("spruce_v01", 0.40, -1), ("birch_v03", 0.52, 1),
            ("spruce_v03", 0.36, 1), ("beech_v02", 0.33, -1)]
    bands = CFG["lod"]["bands_m"]
    made = []
    for vid, frac, side in plan:
        if not (TREES / vid / "tree.json").exists():
            continue
        x = frac * s_[-1]
        c = np.array([np.interp(x, s_, P[:, 0]), np.interp(x, s_, P[:, 1])])
        c2 = np.array([np.interp(x + 0.5, s_, P[:, 0]), np.interp(x + 0.5, s_, P[:, 1])])
        t = (c2 - c) / max(np.linalg.norm(c2 - c), 1e-6)
        nrm = np.array([-t[1], t[0]]) * side
        off = 1.2 + 1.3 + float(rng.uniform(1.5, 6.0))  # trail half width + 1.3 m trunk clearance + margin
        xy = c + nrm * off
        z = _ground_z(float(xy[0]), float(xy[1]))
        d = math.dist(cam_loc[:2], xy)
        lod = 0 if d < bands[0] else (1 if d < bands[1] else (2 if d < bands[2] else 3))
        insts = link_tree(vid, name_suffix=f"TERRAIN_{len(made):02d}")
        for k, inst in insts.items():
            if k == lod:
                inst.location = (float(xy[0]), float(xy[1]), z)
                inst.rotation_euler = (0, 0, float(rng.uniform(0, 2 * math.pi)))
                sc = float(rng.uniform(0.9, 1.1))
                inst.scale = (sc, sc, sc)
                made.append((vid, inst, round(d, 1), lod))
            else:
                bpy.data.objects.remove(inst, do_unlink=True)
    cam_tgt = (cam_tgt[0], cam_tgt[1], cam_tgt[2] + 4.0)  # tilt up a little: crowns in frame
    cam = camera("CAM_terrain_trailA", cam_loc, cam_tgt, lens=22)
    set_instance_var(1.0)
    set_season(CFG["render"]["seasons"][CFG["render"]["default_season"]])
    for preset in ("sunny", "misty"):
        setup_lighting(preset, scene)
        set_view_mode(scene, "ground")
        setup_cycles(scene, "preview")
        scene.cycles.transparent_max_bounces = CFG["render"].get("transparent_max_bounces", 16)
        _render(scene, cam, out_root / "terrain" / f"trail_a_{preset}.png", (1280, 720), 128, log, f"terrain/trail_a_{preset}",
                {"trees": [{"variant": v, "distance_m": d, "lod": l, "location": [round(a, 3) for a in i.location]} for v, i, d, l in made],
                 "terrain": "Terrain_Visual + Backdrop_Ring linked read-only from saving_forest_world.blend", "camera": "base scene trail A pose"})
    for _, inst, _, _ in made:
        bpy.data.objects.remove(inst, do_unlink=True)
    for o in terr:
        scene.collection.objects.unlink(o)
    set_instance_var(0.0)


# --------------------------------------------------------------------------- main


def main() -> int:
    args = parse()
    vids = args.variants if args.variants is not None else [v["id"] for v in CFG["variants"] if (TREES / v["id"] / "tree.json").exists()]
    out_root = Path(args.out)
    clean()
    scene = bpy.context.scene
    bpy.app.handlers.render_stats.append(_stats_handler)
    ground = ground_patch()
    props = scale_props()
    log_path = out_root / "render_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    seasons = CFG["render"]["seasons"]
    run_id = time.strftime("%Y%m%dT%H%M%S")
    current_light: dict = {}
    for vid in vids:
        rec = json.loads((TREES / vid / "tree.json").read_text())
        insts = link_tree(vid)
        specs = view_specs(vid, rec)
        overlay = []
        for view in expand(args.views):
            if view not in specs:
                continue
            sp = specs[view]
            if current_light.get("preset") != sp["light"]:  # rebuilding the world reloads the 4k HDRIs
                setup_lighting(sp["light"], scene)
                current_light["preset"] = sp["light"]
            setup_cycles(scene, "interactive" if sp.get("engine") == "eevee" else ("draft" if args.quality == "draft" else "preview"))
            scene.render.use_persistent_data = True  # keep synced scene/texture data between views
            if sp.get("samples"):
                scene.cycles.samples = sp["samples"]
            if args.samples:
                scene.cycles.samples = args.samples
            scene.cycles.transparent_max_bounces = args.transparent_bounces or CFG["render"].get("transparent_max_bounces", 16)
            mask = sp["mode"] == "mask"
            set_view_mode(scene, "studio" if sp["mode"] in ("studio", "mask") else "ground")
            scene.render.film_transparent = mask
            ground.hide_render = mask
            for o in props:
                o.hide_render = mask or view == "top"
            set_season(seasons[sp.get("season", CFG["render"]["default_season"])])
            if sp.get("overlay") and not overlay:
                overlay = collider_overlay(rec)
            for o in overlay:
                o.hide_render = not sp.get("overlay", False)
            for k, inst in insts.items():
                inst.hide_render = bool(sp.get("no_tree", False)) or k != sp.get("lod", 0)
            set_instance_var(float(sp.get("instance_var", 0.0)))
            cam = camera(f"CAM_{vid}_{view}", sp["loc"], sp["tgt"], sp.get("lens", 35.0), sp.get("ortho"))
            scene.camera = cam
            rx, ry = sp["res"]
            scene.render.resolution_x, scene.render.resolution_y = int(rx * args.res_scale), int(ry * args.res_scale)
            scene.render.image_settings.color_mode = "RGBA" if mask else "RGB"
            od = out_root / vid
            od.mkdir(parents=True, exist_ok=True)
            scene.render.filepath = str(od / f"{view}.png")
            _stats["last"] = ""
            t0 = time.perf_counter()
            bpy.ops.render.render(write_still=True)
            dt = time.perf_counter() - t0
            log[f"{vid}/{view}"] = {
                "seq": len([k for k in log if log[k].get("run") == run_id]), "run": run_id,
                "elapsed_s": round(dt, 1), "samples": scene.cycles.samples,
                "resolution": [scene.render.resolution_x, scene.render.resolution_y], "lighting": sp["light"],
                "mode": sp["mode"], "season": sp.get("season", CFG["render"]["default_season"]),
                "camera_location": [round(v, 3) for v in sp["loc"]], "lens_mm": sp.get("lens"), "ortho_scale": sp.get("ortho"),
                "transparent_max_bounces": scene.cycles.transparent_max_bounces, "lod": sp.get("lod", 0),
                "engine": scene.render.engine,
                "process_peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2),
                "path": str((od / f"{view}.png").relative_to(REPO)) if (od / f"{view}.png").is_relative_to(REPO) else str(od / f"{view}.png"),
            }
            print(f"  {vid}/{view}: {dt:.1f}s")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(json.dumps(log, indent=1, sort_keys=True) + "\n")
        for o in overlay:
            bpy.data.objects.remove(o, do_unlink=True)
        for inst in insts.values():
            inst.hide_render = True
            inst.hide_viewport = True
    hide = [ground, *props]
    if "repetition" in args.views:
        repetition_views(scene, out_root, log, hide)
        log_path.write_text(json.dumps(log, indent=1, sort_keys=True) + "\n")
    if "terrain" in args.views:
        terrain_views(scene, out_root, log, hide)
        log_path.write_text(json.dumps(log, indent=1, sort_keys=True) + "\n")
    for o in hide:
        o.hide_render = False
    if out_root == OUT:
        bpy.ops.wm.save_as_mainfile(filepath=str(LOOKDEV), compress=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
