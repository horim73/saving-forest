"""Crossed-card impostors baked from LOD0 (6 vertical cards every 30 deg + 1 horizontal card).

The bake renders the LOD1 tree orthographically under a uniform white sky (no sun, Standard view
transform) so the tiles hold an albedo-like, softly occluded colour; the impostor material re-lights
them with an up-facing normal. 14 triangles per tree, one 2688x768 RGBA atlas per variant.
Visual only; colliders are untouched (they belong to the variant, not to a LOD).
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

from .lighting import setup_cycles
from .materials import G, _sock

TILE_W, TILE_H = 384, 768
VIEWS_DEG = (0.0, 30.0, 60.0, 90.0, 120.0, 150.0)  # 15 deg steps were tested in c3a-3 and spilled more
N_TILES = len(VIEWS_DEG) + 1
import tomllib as _toml  # noqa: E402

_IMP = _toml.loads((Path(__file__).resolve().parents[3] / "forest/config/trees.toml").read_text())["lod"].get("impostor", {})
FADE = tuple(_IMP.get("fade", (0.90, 0.985)))  # |incoming . normal| fade window per card
ALPHA_GAIN = float(_IMP.get("alpha_gain", 1.0))  # compensates the edge thinning of a minified silhouette


def _camera(scene, loc, target, ortho):
    cam = bpy.data.cameras.new("SF_ImpostorCam")
    cam.type = "ORTHO"
    cam.ortho_scale = ortho
    cam.clip_start, cam.clip_end = 0.1, 1000.0
    o = bpy.data.objects.new("SF_ImpostorCam", cam)
    scene.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    scene.camera = o
    return o


def bake_impostor(vid: str, objs, height: float, crown_d: float, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    sc = bpy.data.scenes.new(f"SF_IMPOSTOR_{vid}")
    for o in objs:
        sc.collection.objects.link(o)
    world = bpy.data.worlds.new("SF_ImpostorWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    sc.world = world
    setup_cycles(sc, "draft")
    sc.cycles.samples = 48
    sc.cycles.transparent_max_bounces = 32
    sc.render.film_transparent = True
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    S = max(height + 0.4, 2.0 * crown_d) * 1.04
    zc = S / 2.0 - 0.3
    S_top = crown_d * 1.15
    tiles = []
    tmp = Path(tempfile.mkdtemp(prefix="sf_imp_"))
    jobs = [("v%d" % i, a) for i, a in enumerate(VIEWS_DEG)] + [("top", None)]
    for name, ang in jobs:
        if ang is None:
            sc.render.resolution_x, sc.render.resolution_y = TILE_W, TILE_W
            cam = _camera(sc, (0, 0, height + 50.0), (0, 0, 0), S_top)
        else:
            a = math.radians(ang)
            sc.render.resolution_x, sc.render.resolution_y = TILE_W, TILE_H
            cam = _camera(sc, (200 * math.cos(a), 200 * math.sin(a), zc), (0, 0, zc), S)
        p = tmp / f"{name}.png"
        sc.render.filepath = str(p)
        with bpy.context.temp_override(scene=sc):
            bpy.ops.render.render(write_still=True, scene=sc.name)
        img = bpy.data.images.load(str(p))
        px = np.array(img.pixels[:], dtype=np.float32).reshape(img.size[1], img.size[0], 4)
        tiles.append(px)
        bpy.data.images.remove(img)
        bpy.data.objects.remove(cam, do_unlink=True)
    nv = len(VIEWS_DEG)
    atlas = np.zeros((TILE_H, TILE_W * N_TILES, 4), np.float32)
    for i in range(nv):
        atlas[:, i * TILE_W : (i + 1) * TILE_W] = tiles[i]
    atlas[TILE_H - TILE_W :, nv * TILE_W :] = tiles[nv]  # pixel rows are bottom-up: top tile in the upper half
    # bleed colour into transparent texels (no dark fringes when filtered)
    a = atlas[..., 3:4]
    col = atlas[..., :3]
    mean = (col * a).sum(axis=(0, 1)) / max(float(a.sum()), 1e-6)
    atlas[..., :3] = np.where(a > 0.02, col, mean)
    path = out_dir / f"{vid}_impostor.png"
    im = bpy.data.images.new(f"IMPOSTOR_{vid}", TILE_W * N_TILES, TILE_H, alpha=True)
    im.pixels[:] = atlas.ravel()
    im.filepath_raw = str(path)
    im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)
    for o in objs:
        sc.collection.objects.unlink(o)
    bpy.data.scenes.remove(sc)
    bpy.data.worlds.remove(world)
    info = {"views_deg": list(VIEWS_DEG), "ortho_scale_m": round(S, 4), "center_z_m": round(zc, 4), "top_scale_m": round(S_top, 4),
            "top_card_z_m": round(0.6 * height, 3), "tiles": f"{len(VIEWS_DEG)} vertical {TILE_W}x{TILE_H} + top {TILE_W}x{TILE_W} in a {TILE_W * N_TILES}x{TILE_H} atlas",
            "bake": "Cycles 48 spp, uniform white sky, Standard view transform, LOD1 geometry"}
    return path, info


def impostor_mesh(name: str, atlas_path: Path, info: dict):
    S, zc, St, ztop = info["ortho_scale_m"], info["center_z_m"], info["top_scale_m"], info["top_card_z_m"]
    verts, faces, uvs = [], [], []
    for i, ang in enumerate(info["views_deg"]):
        a = math.radians(ang)
        d = Vector((math.cos(a), math.sin(a), 0.0))
        right = (-d).cross(Vector((0, 0, 1))).normalized()
        c = Vector((0.0, 0.0, zc))
        quad = [c - right * (S / 4) - Vector((0, 0, S / 2)), c + right * (S / 4) - Vector((0, 0, S / 2)),
                c + right * (S / 4) + Vector((0, 0, S / 2)), c - right * (S / 4) + Vector((0, 0, S / 2))]
        b = len(verts)
        verts += [tuple(v) for v in quad]
        faces.append((b, b + 1, b + 2, b + 3))
        u0, u1 = i / N_TILES, (i + 1) / N_TILES
        uvs += [(u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0)]
    b = len(verts)
    h = St / 2
    # top tile: camera up = +Y, right = +X
    verts += [(-h, -h, ztop), (h, -h, ztop), (h, h, ztop), (-h, h, ztop)]
    faces.append((b, b + 1, b + 2, b + 3))
    ut = (N_TILES - 1) / N_TILES
    vt = 1.0 - TILE_W / TILE_H
    uvs += [(ut, vt), (1.0, vt), (1.0, 1.0), (ut, 1.0)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    uv = me.uv_layers.new(name="UVMap")
    for li, l in enumerate(me.loops):
        uv.data[li].uv = uvs[l.vertex_index]
    me.update()
    mat = bpy.data.materials.new(f"SF_Impostor_{name}")
    mat.use_nodes = True
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    nt = mat.node_tree
    nt.nodes.clear()
    g = G(nt)
    out = g.n("ShaderNodeOutputMaterial")
    tex = g.n("ShaderNodeTexImage", interpolation="Linear")
    img = bpy.data.images.load(str(atlas_path), check_existing=True)
    img.name = f"IMPOSTOR_{name}"
    tex.image = img
    g.link(g.n("ShaderNodeUVMap", uv_map="UVMap").outputs["UV"], tex.inputs["Vector"])
    bs = g.n("ShaderNodeBsdfPrincipled")
    from .tree_materials import _scale_col
    # c3a-3: separate gains for the vertical cards (side views) and the top card (aerial views)
    def _oattr(name):
        at = g.n("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name=name)
        return at.outputs["Fac"] if "Fac" in at.outputs else at.outputs["Factor"]
    geo_n = g.n("ShaderNodeNewGeometry")
    nz = g.n("ShaderNodeSeparateXYZ")
    g.link(geo_n.outputs["True Normal"], nz.inputs[0])
    is_top = g.smooth(g.math("ABSOLUTE", nz.outputs[2]), 0.5, 0.9)
    gain = g.mix(is_top, _oattr("sf_lod_gain"), _oattr("sf_lod_gain_top"), kind="FLOAT")
    g.link(_scale_col(g, tex.outputs["Color"], gain), bs.inputs["Base Color"])
    bs.inputs["Roughness"].default_value = 1.0
    _sock(bs.inputs, "Specular IOR Level").default_value = 0.2
    up = g.n("ShaderNodeCombineXYZ")
    up.inputs[2].default_value = 1.0
    g.link(up.outputs[0], bs.inputs["Normal"])  # re-lit as a sky-facing volume, independent of card angle
    # crossed-card fade: each card fades out as it turns edge-on (|incoming . normal| small), so the top card
    # is only seen from above and the vertical cards blend smoothly between viewing angles
    geo = g.n("ShaderNodeNewGeometry")
    dot = g.n("ShaderNodeVectorMath", operation="DOT_PRODUCT")
    g.link(geo.outputs["Incoming"], dot.inputs[0])
    g.link(geo.outputs["True Normal"], dot.inputs[1])
    facing = g.smooth(g.math("ABSOLUTE", _sock(dot.outputs, "Value")), FADE[0], FADE[1])
    # c3a-3: alpha gain compensates the edge thinning of a minified, alpha-tested silhouette at 100 m+
    alpha = g.math("MINIMUM", g.math("MULTIPLY", g.math("MULTIPLY", tex.outputs["Alpha"], facing), ALPHA_GAIN), 1.0)
    tp = g.n("ShaderNodeBsdfTransparent")
    mix = g.n("ShaderNodeMixShader")
    g.link(alpha, mix.inputs[0])
    g.link(tp.outputs[0], mix.inputs[1])
    g.link(bs.outputs[0], mix.inputs[2])
    g.link(mix.outputs[0], out.inputs["Surface"])
    return me, mat
