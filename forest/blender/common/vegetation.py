"""Visual-only vegetation instancing in the world .blend (stdlib + numpy + bpy).

One point-cloud mesh object per layer (VEG_<layer> in 40_Vegetation_Visual/40_Veg_<layer>) carries the vegetation-placement arrays as
point attributes (veg_rot quaternion, veg_scale, veg_variant, veg_tier, veg_tint). A shared Geometry Nodes group
(SF_VegInstancer) keeps points with veg_tier < threshold, optionally culls by camera distance / view cone (render-only,
set per view by render_forest.py; off in the saved file), splits L0 / L1 by distance, and instances the variant
collections (VEGV_<layer>_L<k>: wrapper children VEGV_<layer>_L<k>_<idx> sorted by index -> pick by veg_variant).
No physics: sf_physics = "none" on every vegetation object.
"""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[3]
VEG_DIR = REPO / "forest" / "exports" / "vegetation"
LIB_C40 = REPO / "forest" / "assets" / "library" / "vegetation.blend"
LIB_PROC = REPO / "forest" / "assets" / "library" / "vegetation_procedural.blend"
LAYERS = ["L1_litter", "L2_debris", "L3_moss", "L4_grass", "L4_forb", "L5_fern", "L6_shrub", "L7_sapling"]
GROUND = ["L1_litter", "L2_debris", "L3_moss", "L4_grass", "L4_forb"]   # ground-cover
MID = ["L5_fern", "L6_shrub", "L7_sapling"]                              # shrub
SEMANTIC = {"L1_litter": 40, "L2_debris": 41, "L3_moss": 42, "L4_grass": 43, "L4_forb": 43, "L5_fern": 44, "L6_shrub": 45, "L7_sapling": 46}
# render-only culling distances (m; 0 = never culled) and the L0 -> L1 switch distance
CULL_M = {"L1_litter": 22.0, "L2_debris": 45.0, "L3_moss": 35.0, "L4_grass": 45.0, "L4_forb": 40.0, "L5_fern": 70.0, "L6_shrub": 0.0, "L7_sapling": 0.0}
LOD_M = {"L1_litter": 10.0, "L2_debris": 20.0, "L3_moss": 15.0, "L4_grass": 15.0, "L4_forb": 15.0, "L5_fern": 25.0, "L6_shrub": 25.0, "L7_sapling": 25.0}
SOCKETS = ["Variants L0", "Variants L1", "Tier Threshold", "Camera Position", "Camera Forward", "Cull Distance", "Cull Cos", "LOD Distance"]


def load_layer(layer: str) -> dict:
    return {k: np.load(VEG_DIR / f"{layer}_{k}.npy") for k in ("ids", "pos", "quat", "scale", "variant", "tier", "tint")}


def node_group() -> bpy.types.NodeTree:
    ng = bpy.data.node_groups.get("SF_VegInstancer")
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new("SF_VegInstancer", "GeometryNodeTree")
    it = ng.interface
    it.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    it.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    for name, typ, dv in (("Variants L0", "NodeSocketCollection", None), ("Variants L1", "NodeSocketCollection", None),
                          ("Tier Threshold", "NodeSocketFloat", 1.0), ("Camera Position", "NodeSocketVector", None),
                          ("Camera Forward", "NodeSocketVector", None), ("Cull Distance", "NodeSocketFloat", 0.0),
                          ("Cull Cos", "NodeSocketFloat", -2.0), ("LOD Distance", "NodeSocketFloat", 0.0)):
        s = it.new_socket(name=name, in_out="INPUT", socket_type=typ)
        if dv is not None:
            s.default_value = dv
    N, Lk = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    m2p = N.new("GeometryNodeMeshToPoints")
    Lk.new(gi.outputs["Geometry"], m2p.inputs["Mesh"])

    def named(name, dtype):
        n = N.new("GeometryNodeInputNamedAttribute")
        n.data_type = dtype
        n.inputs["Name"].default_value = name
        return n

    def math(op, a, b=None):
        n = N.new("ShaderNodeMath")
        n.operation = op
        Lk.new(a, n.inputs[0])
        if b is not None:
            if isinstance(b, (int, float)):
                n.inputs[1].default_value = b
            else:
                Lk.new(b, n.inputs[1])
        return n.outputs[0]

    tier = named("veg_tier", "FLOAT")
    drop_tier = math("GREATER_THAN", tier.outputs["Attribute"], gi.outputs["Tier Threshold"])  # kept: u <= t (u == t has measure 0)
    pos = N.new("GeometryNodeInputPosition")
    rel = N.new("ShaderNodeVectorMath")
    rel.operation = "SUBTRACT"
    Lk.new(pos.outputs[0], rel.inputs[0])
    Lk.new(gi.outputs["Camera Position"], rel.inputs[1])
    ln = N.new("ShaderNodeVectorMath")
    ln.operation = "LENGTH"
    Lk.new(rel.outputs[0], ln.inputs[0])
    dist = ln.outputs["Value"]
    nrm = N.new("ShaderNodeVectorMath")
    nrm.operation = "NORMALIZE"
    Lk.new(rel.outputs[0], nrm.inputs[0])
    dot = N.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    Lk.new(nrm.outputs[0], dot.inputs[0])
    Lk.new(gi.outputs["Camera Forward"], dot.inputs[1])
    far = math("MULTIPLY", math("GREATER_THAN", dist, gi.outputs["Cull Distance"]), math("GREATER_THAN", gi.outputs["Cull Distance"], 0.0))
    outside = math("LESS_THAN", dot.outputs["Value"], gi.outputs["Cull Cos"])
    drop = math("MAXIMUM", math("MAXIMUM", drop_tier, far), outside)
    dele = N.new("GeometryNodeDeleteGeometry")
    dele.domain = "POINT"
    Lk.new(m2p.outputs["Points"], dele.inputs["Geometry"])
    Lk.new(drop, dele.inputs["Selection"])
    lod1 = math("MULTIPLY", math("GREATER_THAN", dist, gi.outputs["LOD Distance"]), math("GREATER_THAN", gi.outputs["LOD Distance"], 0.0))
    sep = N.new("GeometryNodeSeparateGeometry")
    sep.domain = "POINT"
    Lk.new(dele.outputs["Geometry"], sep.inputs["Geometry"])
    Lk.new(lod1, sep.inputs["Selection"])
    join = N.new("GeometryNodeJoinGeometry")
    rot = named("veg_rot", "QUATERNION")
    scl = named("veg_scale", "FLOAT")
    var = named("veg_variant", "INT")
    for out_name, col_socket in (("Inverted", "Variants L0"), ("Selection", "Variants L1")):
        ci = N.new("GeometryNodeCollectionInfo")
        ci.transform_space = "ORIGINAL"
        ci.inputs["Separate Children"].default_value = True
        ci.inputs["Reset Children"].default_value = True
        Lk.new(gi.outputs[col_socket], ci.inputs["Collection"])
        iop = N.new("GeometryNodeInstanceOnPoints")
        Lk.new(sep.outputs[out_name], iop.inputs["Points"])
        Lk.new(ci.outputs["Instances"], iop.inputs["Instance"])
        iop.inputs["Pick Instance"].default_value = True
        Lk.new(var.outputs["Attribute"], iop.inputs["Instance Index"])
        Lk.new(rot.outputs["Attribute"], iop.inputs["Rotation"])
        Lk.new(scl.outputs["Attribute"], iop.inputs["Scale"])
        Lk.new(iop.outputs["Instances"], join.inputs["Geometry"])
    Lk.new(join.outputs["Geometry"], go.inputs["Geometry"])
    return ng


def socket_ids(ng) -> dict:
    return {s.name: s.identifier for s in ng.interface.items_tree if s.item_type == "SOCKET" and s.in_out == "INPUT"}


def set_input(mod, ids: dict, name: str, value) -> None:
    """Blender 5.x: Geometry Nodes modifier inputs live in modifier.properties.inputs.<identifier>.value."""
    getattr(mod.properties.inputs, ids[name]).value = value


def get_input(mod, ids: dict, name: str):
    return getattr(mod.properties.inputs, ids[name]).value


def link_variants(manifest: dict, sources_root: bpy.types.Collection) -> dict:
    """Wrapper collections VEGV_<layer>_L<k> -> children VEGV_<layer>_L<k>_<idx> (each holding the linked source)."""
    need_c40 = sorted({f"{v['collection']}_L{k}" for layer in LAYERS for v in manifest["variants"][layer] if v["source"] == "library" for k in (0, 1)})
    need_proc = sorted({f"{v['collection']}_L{k}" for layer in LAYERS for v in manifest["variants"][layer] if v["source"] == "procedural" for k in (0, 1)})
    for lib, need in ((LIB_C40, need_c40), (LIB_PROC, need_proc)):
        missing = [n for n in need if n not in bpy.data.collections]
        if missing:
            with bpy.data.libraries.load(str(lib), link=True, relative=True) as (src, dst):
                absent = [n for n in missing if n not in src.collections]
                if absent:
                    raise RuntimeError(f"{lib.name} lacks {absent[:5]}")
                dst.collections = list(missing)
    out = {}
    for layer in LAYERS:
        for k in (0, 1):
            name = f"VEGV_{layer}_L{k}"
            old = bpy.data.collections.get(name)
            if old is not None:
                for ch in list(old.children):
                    bpy.data.collections.remove(ch)
                bpy.data.collections.remove(old)
            w = bpy.data.collections.new(name)
            sources_root.children.link(w)
            for idx, v in enumerate(manifest["variants"][layer]):
                c = bpy.data.collections.new(f"{name}_{idx:03d}")
                w.children.link(c)
                c.children.link(bpy.data.collections[f"{v['collection']}_L{k}"])
            out[(layer, k)] = w
    return out


def build_layer_object(layer: str, data: dict, parent: bpy.types.Collection, wrappers: dict, ng, prefix: str = "VEG_") -> bpy.types.Object:
    n = len(data["ids"])
    me = bpy.data.meshes.new(f"{prefix}{layer}")
    me.vertices.add(n)
    me.vertices.foreach_set("co", data["pos"].astype(np.float32).ravel())
    for name, typ, arr in (("veg_rot", "QUATERNION", data["quat"].astype(np.float32).ravel()), ("veg_scale", "FLOAT", data["scale"]),
                           ("veg_variant", "INT", data["variant"].astype(np.int32)), ("veg_tier", "FLOAT", data["tier"]),
                           ("veg_tint", "FLOAT", data["tint"])):
        a = me.attributes.new(name, typ, "POINT")
        a.data.foreach_set("value", arr)
    hi = (data["ids"] >> np.uint64(32)).astype(np.int64).astype(np.int32)
    lo = (data["ids"] & np.uint64(0xFFFFFFFF)).astype(np.int64)
    lo = np.where(lo >= 2**31, lo - 2**32, lo).astype(np.int32)
    for name, arr in (("veg_id_hi", hi), ("veg_id_lo", lo)):
        a = me.attributes.new(name, "INT", "POINT")
        a.data.foreach_set("value", arr)
    o = bpy.data.objects.new(f"{prefix}{layer}", me)
    parent.objects.link(o)
    mod = o.modifiers.new("SF_VegInstancer", "NODES")
    mod.node_group = ng
    ids = socket_ids(ng)
    set_input(mod, ids, "Variants L0", wrappers[(layer, 0)])
    set_input(mod, ids, "Variants L1", wrappers[(layer, 1)])
    set_input(mod, ids, "Tier Threshold", 1.0)
    o["sf_class"] = f"vegetation_{layer}"
    o["sf_semantic_id"] = SEMANTIC[layer]
    o["sf_physics"] = "none"
    o["sf_layer"] = layer
    o["sf_points"] = n
    o.pass_index = SEMANTIC[layer]
    return o


def set_view(objs: dict, cam, tier_thresholds: dict | None, cull: bool, layers_on: list) -> None:
    """Render-time settings (not saved): tier threshold per layer, culling and LOD by the camera, layer visibility."""
    ng = bpy.data.node_groups["SF_VegInstancer"]
    ids = socket_ids(ng)
    loc = cam.matrix_world.translation
    fwd = (cam.matrix_world.to_3x3() @ __import__("mathutils").Vector((0, 0, -1))).normalized()
    import math as _m

    half = _m.atan(cam.data.sensor_width / 2 / cam.data.lens) if cam.data.type == "PERSP" else _m.pi
    cos_lim = _m.cos(min(half + _m.radians(15), _m.pi)) if cull else -2.0
    for layer, o in objs.items():
        o.hide_render = layer not in layers_on
        mod = o.modifiers["SF_VegInstancer"]
        set_input(mod, ids, "Tier Threshold", 1.0 if tier_thresholds is None else float(tier_thresholds[layer]))
        set_input(mod, ids, "Camera Position", tuple(loc))
        set_input(mod, ids, "Camera Forward", tuple(fwd))
        set_input(mod, ids, "Cull Distance", CULL_M[layer] if cull else 0.0)
        set_input(mod, ids, "Cull Cos", cos_lim)
        set_input(mod, ids, "LOD Distance", LOD_M[layer] if cull else 0.0)
        o.update_tag()


def veg_objects() -> dict:
    return {o["sf_layer"]: o for o in bpy.data.objects if o.library is None and "sf_layer" in o and o.name.startswith("VEG_")}


def parity(objs: dict, manifest: dict) -> dict:
    """Evaluated instances == the vegetation-placement arrays (cinematic tier, no culling): count, position, rotation, scale, variant."""
    from mathutils import Quaternion

    deps = bpy.context.evaluated_depsgraph_get()
    res = {}
    var_obj = {layer: [f"{v['collection']}_L0" for v in manifest["variants"][layer]] for layer in LAYERS}
    rows = {layer: [] for layer in objs}
    for inst in deps.object_instances:
        if not inst.is_instance or inst.parent is None:
            continue
        par = inst.parent.original
        if par.name.startswith("VEG_") and par.get("sf_layer") in rows:
            rows[par["sf_layer"]].append((np.array(inst.matrix_world), inst.object.original.name))
    for layer, o in objs.items():
        data = load_layer(layer)
        got = rows[layer]
        r = {"points": int(len(data["ids"])), "instances": len(got)}
        if len(got) == len(data["ids"]) and got:
            M = np.array([g[0] for g in got])
            perr = float(np.abs(M[:, :3, 3] - data["pos"]).max())
            S = np.linalg.norm(M[:, :3, :3], axis=1)[:, 0]
            serr = float(np.abs(S - data["scale"]).max())
            qerr = 0.0
            for k in range(0, len(got), max(1, len(got) // 500)):
                R = M[k, :3, :3] / data["scale"][k]
                q = Quaternion(data["quat"][k].tolist()).to_matrix()
                qerr = max(qerr, float(np.abs(np.array(q) - R).max()))
            vbad = sum(1 for k, g in enumerate(got) if g[1] != var_obj[layer][int(data["variant"][k])])
            r.update({"max_pos_err_m": perr, "max_scale_err": serr, "max_rot_err_sampled": qerr, "variant_mismatch": vbad})
        r["pass"] = (r["instances"] == r["points"]) and r.get("max_pos_err_m", 0) <= 1e-4 and r.get("max_scale_err", 0) <= 1e-5 \
            and r.get("max_rot_err_sampled", 0) <= 1e-4 and r.get("variant_mismatch", 0) == 0
        res[layer] = r
    return res
