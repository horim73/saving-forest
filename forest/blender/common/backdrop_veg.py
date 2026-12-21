"""Visual-only forest edge and distant background in the world .blend (60_Backdrop / 61_Backdrop_Vegetation).

    61_L8_Trees        BACKDROP_TREE_* empties instancing the *linked* SRC_TREE_<variant>_LOD<k> collections (the same
                       library as 20_Trees; no new unique geometry). Transforms verbatim from backdrop_trees.json.
    61_L8u_Understory  BVEG_<layer> point clouds with the vegetation SF_VegInstancer node group and the vegetation variant wrappers.
    61_L9_Shell        Treeline_Shell: one opaque mesh (no alpha in its material) with sf_species / sf_crown_t / ...

Everything carries sf_physics = "none". Render-time helpers (never saved): distance LODs (trees.toml bands, render-only
cap) and distance culling for the L8 trees, the vegetation view settings for the understory, and the restrained haze override.
"""

from __future__ import annotations

import json
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

REPO = Path(__file__).resolve().parents[3]
BD_DIR = REPO / "forest" / "exports" / "backdrop"
ROOT = "61_Backdrop_Vegetation"
SUBS = {"trees": "61_L8_Trees", "understory": "61_L8u_Understory", "shell": "61_L9_Shell"}
SHELL_NAME = "Treeline_Shell"
SHELL_MAT = "SF_TreelineShell"
FLOOR_NAME = "Treeline_Shell_Floor"  # finishing shade floor under the recessed shell front
FLOOR_MAT = "SF_TreelineFloor"
# linear base colours of the shell per species (birch, beech, spruce): calibrated against LOD2 crowns at 60-100 m
SHELL_COLORS = ((0.120, 0.165, 0.040), (0.085, 0.140, 0.030), (0.036, 0.066, 0.034))


def load_trees() -> list[dict]:
    return json.loads((BD_DIR / "backdrop_trees.json").read_text())["trees"]


def load_understory(layer: str) -> dict | None:
    p = BD_DIR / "understory" / f"{layer}_ids.npy"
    if not p.exists():
        return None
    return {k: np.load(BD_DIR / "understory" / f"{layer}_{k}.npy") for k in ("ids", "pos", "quat", "scale", "variant", "tier", "tint")}


def clear_collection(col: bpy.types.Collection) -> None:
    for o in list(col.all_objects):
        data = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        if isinstance(data, bpy.types.Mesh) and data.users == 0:
            bpy.data.meshes.remove(data)
    for ch in list(col.children):
        clear_collection(ch)
        bpy.data.collections.remove(ch)


def populate_trees(trees: list[dict], col: bpy.types.Collection, lods: dict, default_lod: int = 2) -> list:
    objs = []
    for t in trees:
        o = bpy.data.objects.new(t["name"], None)
        o.instance_type = "COLLECTION"
        o.instance_collection = lods[t["lod_collections"][default_lod]]
        o.location = Vector(t["location"])
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = Quaternion(t["rotation_quat_wxyz"])
        o.scale = (t["scale"],) * 3
        o.empty_display_size = 0.5
        o.display_type = "BOUNDS"
        o.pass_index = int(t["sf_semantic_id"])
        o["sf_id"] = t["sf_id"]
        o["sf_instance_id"] = int(t["sf_instance_id"])
        o["sf_class"] = "backdrop_tree"
        o["sf_semantic_id"] = int(t["sf_semantic_id"])
        o["sf_physics"] = "none"
        o["sf_variant"] = t["variant"]
        o["sf_backdrop_layer"] = t["layer"]
        o["sf_lod"] = default_lod
        o["sf_height_m"] = float(t["height_m"])
        col.objects.link(o)
        objs.append(o)
    return objs


def backdrop_tree_objects() -> list:
    objs = (o for o in bpy.data.objects if o.library is None and o.get("sf_class") == "backdrop_tree")
    return sorted(objs, key=lambda o: o["sf_instance_id"])


def backdrop_understory_objects() -> dict:
    return {o["sf_layer"]: o for o in bpy.data.objects if o.library is None and o.name.startswith("BVEG_") and "sf_layer" in o}


# Stand-interior trunks on the shell front, per species (birch, beech, spruce), linear albedo in the interior shade
SHELL_TRUNK_COLORS = ((0.15, 0.145, 0.13), (0.06, 0.056, 0.05), (0.018, 0.014, 0.011))  # round 2: shaded bark
SHELL_TRUNK_SPACING_M = 1.7   # mean trunk spacing along the front (closed stand seen 40-60 m away)
SHELL_TRUNK_HALF_W = 0.11     # half-width as a fraction of the spacing (~0.37 m trunks)
SHELL_TRUNK_SPACING2_M = 2.9  # round 2: a second, wider-spaced trunk layer breaks the regular rhythm


def front_interior_color(nt, sp_attr, sp_half):
    """finishing front (sf_interior = 1) colour: the dark stand interior with vertical trunk structure instead of one flat tone.

    Trunks = 1D Voronoi cells along the perimeter angle (lines of constant angle are radial, so they stand upright on the
    recessed underside seen from inside the world). Depth t (0 = canopy front, 1 = recessed ground line, from sf_edge_dist
    and world.toml [backdrop.shell]) fades the trunks in below the crown underside and darkens toward the ground."""
    import tomllib

    sc = tomllib.loads((REPO / "forest" / "config" / "world.toml").read_text())["backdrop"]["shell"]
    top = sc["inner_m"] + sc["front_m"]
    ground = sc["inner_m"] + sc.get("front_recess_m", 0.0)
    N, Lk = nt.nodes.new, nt.links.new
    tc = N("ShaderNodeTexCoord")
    sxyz = N("ShaderNodeSeparateXYZ")
    Lk(tc.outputs["Object"], sxyz.inputs["Vector"])
    ang = N("ShaderNodeMath")
    ang.operation = "ARCTAN2"
    Lk(sxyz.outputs["Y"], ang.inputs[0])
    Lk(sxyz.outputs["X"], ang.inputs[1])
    arc = N("ShaderNodeMath")  # metres along the front (radius ~ half + 38 m)
    arc.operation = "MULTIPLY"
    arc.inputs[1].default_value = 88.0
    Lk(ang.outputs[0], arc.inputs[0])
    vor = N("ShaderNodeTexVoronoi")
    vor.voronoi_dimensions = "1D"
    vor.feature = "F1"
    vor.inputs["Scale"].default_value = 1.0 / SHELL_TRUNK_SPACING_M
    if "Randomness" in vor.inputs:
        vor.inputs["Randomness"].default_value = 1.0
    Lk(arc.outputs[0], vor.inputs["W"])
    stripe1 = N("ShaderNodeMapRange")  # 1 inside a trunk, soft 25 % edge
    stripe1.inputs["From Min"].default_value = SHELL_TRUNK_HALF_W * 0.75
    stripe1.inputs["From Max"].default_value = SHELL_TRUNK_HALF_W * 1.25
    stripe1.inputs["To Min"].default_value, stripe1.inputs["To Max"].default_value = 1.0, 0.0
    Lk(vor.outputs["Distance"], stripe1.inputs["Value"])
    keep = N("ShaderNodeMath")  # round 2: about 40 % of the first layer's trunks drop out (cell colour = per-trunk random)
    keep.operation = "GREATER_THAN"
    keep.inputs[1].default_value = 0.4
    Lk(vor.outputs["Color"], keep.inputs[0])
    s1 = N("ShaderNodeMath")
    s1.operation = "MULTIPLY"
    Lk(stripe1.outputs["Result"], s1.inputs[0])
    Lk(keep.outputs[0], s1.inputs[1])
    vor2 = N("ShaderNodeTexVoronoi")
    vor2.voronoi_dimensions = "1D"
    vor2.feature = "F1"
    vor2.inputs["Scale"].default_value = 1.0 / SHELL_TRUNK_SPACING2_M
    off = N("ShaderNodeMath")
    off.operation = "ADD"
    off.inputs[1].default_value = 37.3
    Lk(arc.outputs[0], off.inputs[0])
    Lk(off.outputs[0], vor2.inputs["W"])
    stripe2 = N("ShaderNodeMapRange")  # thinner trunks
    stripe2.inputs["From Min"].default_value, stripe2.inputs["From Max"].default_value = 0.035, 0.06
    stripe2.inputs["To Min"].default_value, stripe2.inputs["To Max"].default_value = 1.0, 0.0
    Lk(vor2.outputs["Distance"], stripe2.inputs["Value"])
    stripe = N("ShaderNodeMath")
    stripe.operation = "MAXIMUM"
    Lk(s1.outputs[0], stripe.inputs[0])
    Lk(stripe2.outputs["Result"], stripe.inputs[1])
    ed = N("ShaderNodeAttribute")
    ed.attribute_name = "sf_edge_dist"
    depth = N("ShaderNodeMapRange")
    depth.inputs["From Min"].default_value, depth.inputs["From Max"].default_value = top, max(ground, top + 0.1)
    Lk(ed.outputs["Fac"], depth.inputs["Value"])
    vis = N("ShaderNodeMapRange")  # no trunks in the crown underside (t < 0.15), full from t = 0.35
    vis.inputs["From Min"].default_value, vis.inputs["From Max"].default_value = 0.15, 0.35
    Lk(depth.outputs["Result"], vis.inputs["Value"])
    tone = N("ShaderNodeTexNoise")  # trunk-to-trunk brightness (some in light, some in shade)
    tone.noise_dimensions = "1D"
    tone.inputs["Scale"].default_value = 0.9
    Lk(arc.outputs[0], tone.inputs["W"])
    tmap = N("ShaderNodeMapRange")
    tmap.inputs["From Min"].default_value, tmap.inputs["From Max"].default_value = 0.35, 0.65
    tmap.inputs["To Min"].default_value, tmap.inputs["To Max"].default_value = 0.35, 1.0
    Lk(tone.outputs["Fac"], tmap.inputs["Value"])
    m_a = N("ShaderNodeMath")
    m_a.operation = "MULTIPLY"
    Lk(stripe.outputs[0], m_a.inputs[0])
    Lk(vis.outputs["Result"], m_a.inputs[1])
    mask = N("ShaderNodeMath")
    mask.operation = "MULTIPLY"
    Lk(m_a.outputs[0], mask.inputs[0])
    Lk(tmap.outputs["Result"], mask.inputs[1])
    gramp = N("ShaderNodeValToRGB")  # stand-interior tone per species (the backdrop 30 % front tone)
    gramp.color_ramp.interpolation = "CONSTANT"
    tramp = N("ShaderNodeValToRGB")  # trunk albedo per species
    tramp.color_ramp.interpolation = "CONSTANT"
    for rp, cols in ((gramp, [tuple(0.3 * c for c in col) for col in SHELL_COLORS]), (tramp, SHELL_TRUNK_COLORS)):
        el = rp.color_ramp.elements
        el[0].position, el[0].color = 0.0, (*cols[0], 1.0)
        el[1].position, el[1].color = 0.25, (*cols[1], 1.0)
        e = el.new(0.75)
        e.color = (*cols[2], 1.0)
        Lk(sp_half.outputs[0], rp.inputs["Fac"])
    dark = N("ShaderNodeMapRange")  # deeper = darker (the stand interior recedes into shade)
    dark.inputs["To Min"].default_value, dark.inputs["To Max"].default_value = 1.0, 0.55
    Lk(depth.outputs["Result"], dark.inputs["Value"])
    gscale = N("ShaderNodeVectorMath")
    gscale.operation = "SCALE"
    Lk(gramp.outputs["Color"], gscale.inputs[0])
    Lk(dark.outputs["Result"], gscale.inputs["Scale"])
    mix = N("ShaderNodeMix")
    mix.data_type = "RGBA"
    Lk(mask.outputs[0], mix.inputs["Factor"])
    Lk(gscale.outputs["Vector"], mix.inputs["A"])
    Lk(tramp.outputs["Color"], mix.inputs["B"])
    return mix.outputs["Result"]


def shell_material() -> bpy.types.Material:
    mat = bpy.data.materials.get(SHELL_MAT) or bpy.data.materials.new(SHELL_MAT)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N = nt.nodes.new
    out = N("ShaderNodeOutputMaterial")
    bsdf = N("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.85
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.25
    sp = N("ShaderNodeAttribute")
    sp.attribute_name = "sf_species"
    ct = N("ShaderNodeAttribute")
    ct.attribute_name = "sf_crown_t"
    # species colour: constant ramp over species / 2 (0 birch, 0.5 beech, 1 spruce)
    half = N("ShaderNodeMath")
    half.operation = "MULTIPLY"
    half.inputs[1].default_value = 0.5
    nt.links.new(sp.outputs["Fac"], half.inputs[0])
    ramp = N("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.0, (*SHELL_COLORS[0], 1.0)
    els[1].position, els[1].color = 0.25, (*SHELL_COLORS[1], 1.0)
    e = els.new(0.75)
    e.color = (*SHELL_COLORS[2], 1.0)
    nt.links.new(half.outputs[0], ramp.inputs["Fac"])
    # self-shading: crown tops lit, gaps / lower crowns dark
    shade = N("ShaderNodeMapRange")
    shade.inputs["From Min"].default_value, shade.inputs["From Max"].default_value = 0.0, 1.0
    shade.inputs["To Min"].default_value, shade.inputs["To Max"].default_value = 0.38, 1.0
    nt.links.new(ct.outputs["Fac"], shade.inputs["Value"])
    # leafy break-up: Voronoi leaf clumps (~0.9 m) shade the crowns and drive the bump; low-frequency noise varies value
    tc = N("ShaderNodeTexCoord")
    n1 = N("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 0.08
    n1.inputs["Detail"].default_value = 3.0
    vor = N("ShaderNodeTexVoronoi")
    vor.feature = "F1"
    vor.inputs["Scale"].default_value = 1.7
    if "Randomness" in vor.inputs:
        vor.inputs["Randomness"].default_value = 1.0
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    cr = N("ShaderNodeAttribute")
    cr.attribute_name = "sf_crown_rand"
    mix = N("ShaderNodeMath")  # per-crown tone (70 %) + low-frequency stand tone (30 %)
    mix.operation = "MULTIPLY_ADD"
    mix.inputs[1].default_value = 0.7
    n1s = N("ShaderNodeMath")
    n1s.operation = "MULTIPLY"
    n1s.inputs[1].default_value = 0.3
    nt.links.new(n1.outputs["Fac"], n1s.inputs[0])
    nt.links.new(cr.outputs["Fac"], mix.inputs[0])
    nt.links.new(n1s.outputs[0], mix.inputs[2])
    var = N("ShaderNodeMapRange")
    var.inputs["To Min"].default_value, var.inputs["To Max"].default_value = 0.72, 1.3
    nt.links.new(mix.outputs[0], var.inputs["Value"])
    clump = N("ShaderNodeMapRange")  # clump centres lit, clump edges in shadow
    clump.inputs["From Min"].default_value, clump.inputs["From Max"].default_value = 0.0, 0.75
    clump.inputs["To Min"].default_value, clump.inputs["To Max"].default_value = 1.06, 0.72
    nt.links.new(vor.outputs["Distance"], clump.inputs["Value"])
    m1 = N("ShaderNodeVectorMath")
    m1.operation = "SCALE"
    nt.links.new(ramp.outputs["Color"], m1.inputs[0])
    mul = N("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    nt.links.new(shade.outputs["Result"], mul.inputs[0])
    nt.links.new(var.outputs["Result"], mul.inputs[1])
    it = N("ShaderNodeAttribute")
    it.attribute_name = "sf_interior"
    flat = N("ShaderNodeMix")  # front wall: clump shading off
    flat.data_type = "FLOAT"
    nt.links.new(it.outputs["Fac"], flat.inputs["Factor"])
    nt.links.new(clump.outputs["Result"], flat.inputs["A"])
    flat.inputs["B"].default_value = 1.0
    mul2 = N("ShaderNodeMath")
    mul2.operation = "MULTIPLY"
    nt.links.new(mul.outputs[0], mul2.inputs[0])
    nt.links.new(flat.outputs["Result"], mul2.inputs[1])
    dark = N("ShaderNodeMapRange")  # front wall (stand interior) at 30 % of the canopy tone
    dark.inputs["To Min"].default_value, dark.inputs["To Max"].default_value = 1.0, 0.3
    nt.links.new(it.outputs["Fac"], dark.inputs["Value"])
    mul3 = N("ShaderNodeMath")
    mul3.operation = "MULTIPLY"
    nt.links.new(mul2.outputs[0], mul3.inputs[0])
    nt.links.new(dark.outputs["Result"], mul3.inputs[1])
    nt.links.new(mul3.outputs[0], m1.inputs["Scale"])
    front = front_interior_color(nt, sp, half)  # Trunk-structured stand interior on the (recessed) front
    fmix = N("ShaderNodeMix")
    fmix.data_type = "RGBA"
    nt.links.new(it.outputs["Fac"], fmix.inputs["Factor"])
    nt.links.new(m1.outputs["Vector"], fmix.inputs["A"])
    nt.links.new(front, fmix.inputs["B"])
    nt.links.new(fmix.outputs["Result"], bsdf.inputs["Base Color"])
    inv = N("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    nt.links.new(vor.outputs["Distance"], inv.inputs[1])
    bump = N("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.5
    nt.links.new(inv.outputs[0], bump.inputs["Height"])
    bstr = N("ShaderNodeMapRange")  # no leaf-clump relief on the front wall (it read as masonry from the trails)
    bstr.inputs["To Min"].default_value, bstr.inputs["To Max"].default_value = 0.6, 0.0
    nt.links.new(it.outputs["Fac"], bstr.inputs["Value"])
    nt.links.new(bstr.outputs["Result"], bump.inputs["Strength"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    return mat


def floor_material() -> bpy.types.Material:
    """The stand floor in the shell canopy's shade (dark litter with low-frequency variation), alpha-faded in
    over floor_fade_m (sf_fade) so the backdrop ground darkens gradually under the canopy front. One transparent layer."""
    mat = bpy.data.materials.get(FLOOR_MAT) or bpy.data.materials.new(FLOOR_MAT)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N, Lk = nt.nodes.new, nt.links.new
    out, bsdf, tr, mix = N("ShaderNodeOutputMaterial"), N("ShaderNodeBsdfPrincipled"), N("ShaderNodeBsdfTransparent"), N("ShaderNodeMixShader")
    bsdf.inputs["Roughness"].default_value = 1.0
    if "Specular IOR Level" in bsdf.inputs:  # round 3: no grazing-angle sky reflection (it read as a pale line at 50 m)
        bsdf.inputs["Specular IOR Level"].default_value = 0.0
    tc, nz, ramp = N("ShaderNodeTexCoord"), N("ShaderNodeTexNoise"), N("ShaderNodeValToRGB")
    nz.inputs["Scale"].default_value = 0.35
    nz.inputs["Detail"].default_value = 4.0
    Lk(tc.outputs["Object"], nz.inputs["Vector"])
    el = ramp.color_ramp.elements
    el[0].position, el[0].color = 0.3, (0.016, 0.014, 0.010, 1.0)
    el[1].position, el[1].color = 0.7, (0.034, 0.030, 0.020, 1.0)
    Lk(nz.outputs["Fac"], ramp.inputs["Fac"])
    Lk(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    fa = N("ShaderNodeAttribute")
    fa.attribute_name = "sf_fade"
    sm = N("ShaderNodeMapRange")  # smoothstep fade
    sm.interpolation_type = "SMOOTHSTEP"
    Lk(fa.outputs["Fac"], sm.inputs["Value"])
    Lk(sm.outputs["Result"], mix.inputs["Fac"])
    Lk(tr.outputs[0], mix.inputs[1])
    Lk(bsdf.outputs[0], mix.inputs[2])
    Lk(mix.outputs[0], out.inputs["Surface"])
    return mat


def build_shell_floor(col: bpy.types.Collection) -> bpy.types.Object | None:
    p = BD_DIR / "treeline_floor.npz"
    if not p.exists():
        return None
    d = np.load(p)
    V, F = d["vertices"].astype(np.float32), d["triangles"].astype(np.int32)
    me = bpy.data.meshes.new(FLOOR_NAME)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    me.loops.add(len(F) * 3)
    me.polygons.add(len(F))
    me.loops.foreach_set("vertex_index", F.ravel())
    me.polygons.foreach_set("loop_start", np.arange(0, 3 * len(F), 3, dtype=np.int32))
    me.update(calc_edges=True)
    me.validate(verbose=False)
    for name in ("sf_edge_dist", "sf_fade"):
        a = me.attributes.new(name, "FLOAT", "POINT")
        a.data.foreach_set("value", d[name].astype(np.float32))
    me.materials.append(floor_material())
    o = bpy.data.objects.new(FLOOR_NAME, me)
    for attr in ("visible_shadow", "visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter"):
        setattr(o, attr, False)  # camera-only, like the shell: never changes the lighting of the world square
    o.visible_camera = True
    o["sf_id"] = "treeline_shell_floor"
    o["sf_class"] = "backdrop_shell"
    o["sf_semantic_id"] = 92
    o["sf_physics"] = "none"
    o.pass_index = 92
    col.objects.link(o)
    return o


def build_shell(col: bpy.types.Collection) -> bpy.types.Object:
    d = np.load(BD_DIR / "treeline_shell.npz")
    V, F = d["vertices"].astype(np.float32), d["triangles"].astype(np.int32)
    me = bpy.data.meshes.new(SHELL_NAME)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    me.loops.add(len(F) * 3)
    me.polygons.add(len(F))
    me.loops.foreach_set("vertex_index", F.ravel())
    me.polygons.foreach_set("loop_start", np.arange(0, 3 * len(F), 3, dtype=np.int32))
    me.update(calc_edges=True)
    me.validate(verbose=False)
    try:
        me.shade_smooth()
    except AttributeError:
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
    for name in ("sf_species", "sf_crown_t", "sf_edge_dist", "sf_canopy_h", "sf_crown_rand", "sf_interior"):
        arr = d[name]
        typ = "INT" if arr.dtype.kind == "i" else "FLOAT"
        a = me.attributes.new(name, typ, "POINT")
        a.data.foreach_set("value", arr.astype(np.int32 if typ == "INT" else np.float32))
    me.materials.append(shell_material())
    o = bpy.data.objects.new(SHELL_NAME, me)
    # camera-only background (a distance simplification, render-side): the shell must not change the accepted lighting
    # of the world square (an opaque 25 m wall would occlude the low-angle skylight that real, gappy distant forest
    # lets through). The L8 trees and the L8u understory stay fully physical in the render.
    for attr in ("visible_shadow", "visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter"):
        setattr(o, attr, False)
    o.visible_camera = True
    o["sf_id"] = "treeline_shell"
    o["sf_class"] = "backdrop_shell"
    o["sf_semantic_id"] = 92
    o["sf_physics"] = "none"
    o.pass_index = 92
    col.objects.link(o)
    return o


# --------------------------------------------------------------------------- render-time (never saved)


def set_backdrop_view(cam, on: bool, bands, max_lod: int, cull_m: float, lod_tris: dict) -> dict:
    """Show / hide 61_Backdrop_Vegetation; L8 LODs by the axis distance (trees.toml bands, cap) + distance culling."""
    from .forest import axis_distance, lod_for_distance

    root = bpy.data.collections.get(ROOT)
    trees = backdrop_tree_objects()
    shell = bpy.data.objects.get(SHELL_NAME)
    if shell is not None:
        shell.hide_render = not on
    floor = bpy.data.objects.get(FLOOR_NAME)
    if floor is not None:
        floor.hide_render = not on
    for o in backdrop_understory_objects().values():
        o.hide_render = not on
    counts, tris, culled = [0, 0, 0, 0], 0, 0
    loc = cam.matrix_world.translation
    by_name = {t["name"]: t for t in load_trees()} if on else {}
    for o in trees:
        if not on:
            o.hide_render = True
            continue
        dist = axis_distance(loc, o)
        if dist > cull_m:
            o.hide_render = True
            culled += 1
            continue
        o.hide_render = False
        k = min(lod_for_distance(dist, bands), max_lod)
        col = bpy.data.collections[by_name[o.name]["lod_collections"][k]]
        if o.instance_collection != col:
            o.instance_collection = col
        counts[k] += 1
        tris += int(lod_tris[o["sf_variant"]][k])
    if root is not None:
        root.hide_render = not on
    return {"backdrop": on, "backdrop_lod_counts": counts, "backdrop_tree_tris": tris, "backdrop_trees_culled": culled,
            "backdrop_trees_rendered": int(sum(counts)), "shell_tris": len(shell.data.polygons) if (on and shell) else 0}


def apply_haze(preset: str, haze_cfg: dict) -> dict | None:
    """Restrained backdrop override of the SF_Atmosphere density / colour for one lighting preset (render-time only)."""
    cfg = haze_cfg.get(preset)
    mat = bpy.data.materials.get("SF_Atmosphere")
    if not cfg or mat is None:
        return None
    vol = next(n for n in mat.node_tree.nodes if n.type == "PRINCIPLED_VOLUME")
    vol.inputs["Density"].default_value = float(cfg["fog_density"])
    vol.inputs["Color"].default_value = (*cfg["fog_color"], 1.0)
    return {"fog_density": float(cfg["fog_density"]), "fog_color": list(cfg["fog_color"])}


def understory_parity(objs: dict) -> dict:
    """Evaluated BVEG instances == the backdrop understory arrays (cinematic tier, no culling)."""
    deps = bpy.context.evaluated_depsgraph_get()
    pts: dict[str, list] = {k: [] for k in objs}
    for inst in deps.object_instances:
        if inst.is_instance and inst.parent is not None and inst.parent.original.name.startswith("BVEG_"):
            pts[inst.parent.original["sf_layer"]].append(tuple(inst.matrix_world.translation))
    out = {}
    for layer, o in objs.items():
        d = load_understory(layer)
        P = np.asarray(pts[layer]).reshape(-1, 3)
        ok = len(P) == len(d["pos"])
        err = None
        if ok and len(P):
            a = P[np.lexsort((P[:, 1], P[:, 0]))]
            b = d["pos"].astype(np.float64)
            b = b[np.lexsort((b[:, 1], b[:, 0]))]
            err = float(np.max(np.abs(a - b)))
            ok = err <= 1e-4
        out[layer] = {"points": int(len(d["pos"])), "instances": int(len(P)), "max_pos_err_m": err, "pass": bool(ok)}
    return out


def tree_parity(objs, trees: list[dict]) -> dict:
    by = {t["name"]: t for t in trees}
    issues = []
    for o in objs:
        t = by.get(o.name)
        if t is None:
            issues.append(f"{o.name}: not in backdrop_trees.json")
            continue
        if (Vector(t["location"]) - o.location).length > 1e-4 or abs(o.scale[0] - t["scale"]) > 1e-6:
            issues.append(f"{o.name}: transform mismatch")
        if o.instance_collection is None or o.instance_collection.library is None:
            issues.append(f"{o.name}: instance collection not a library link")
    return {"objects": len(objs), "records": len(trees), "issues": issues[:20], "pass": not issues and len(objs) == len(trees)}


def shell_camera_only(o) -> bool:
    return bool(o.visible_camera and not any(getattr(o, a) for a in ("visible_shadow", "visible_diffuse", "visible_glossy",
                                                                       "visible_transmission", "visible_volume_scatter")))


def shell_is_opaque(mat) -> bool:
    nodes = mat.node_tree.nodes
    bsdf = [n for n in nodes if n.type == "BSDF_PRINCIPLED"]
    no_alpha = all(not b.inputs["Alpha"].is_linked and b.inputs["Alpha"].default_value >= 1.0 for b in bsdf)
    no_transp = not any(n.type in ("BSDF_TRANSPARENT", "MIX_SHADER") for n in nodes)
    return bool(bsdf) and no_alpha and no_transp


def max_azimuth_gap_deg(V: np.ndarray) -> float:
    """Largest azimuth step between neighbouring shell vertices seen from the world centre (closed ring -> small)."""
    a = np.unique(np.round(np.degrees(np.arctan2(V[:, 1], V[:, 0])) % 360, 6))
    return float(np.max(np.diff(np.r_[a, a[0] + 360.0])))


def boundary_loops(F: np.ndarray) -> int:
    """Number of closed boundary loops of a triangle mesh (an annulus enclosing the world has exactly 2)."""
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, c = np.unique(E, axis=0, return_counts=True)
    b = u[c == 1]
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, c2 in b:
        parent[find(int(a))] = find(int(c2))
    return len({find(int(a)) for a in b.ravel()})
