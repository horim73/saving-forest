"""tree library bark and foliage materials (numpy-free node building; uses common.materials.G).

Bark: textured barks use the stem UV in meters (u around, v along) at the texture's physical tile
size; the u seam is blended with a second lookup at u - circumference (attribute sf_circ), so there is
no visible seam and no stretching. Birch is procedural (white, lenticels, black diamond scars from
the sf_junction attribute) fading into scanned black fissured bark (Bark001) near the base.
Foliage: atlas colour/opacity/normal/roughness, translucency for backlight, and a render-only season
control (Value node "SF_Season") that turns leaves patchily: per scaffold-branch tag + per-leaf hash
+ crown exposure. Season never changes geometry.
"""

from __future__ import annotations

from pathlib import Path

import bpy

from .materials import G, _sock

REPO = Path(__file__).resolve().parents[3]
DL = REPO / "forest" / "assets" / "downloads"
LIB_TEX = REPO / "forest" / "assets" / "library" / "textures"


def _img(path: Path, non_color: bool):
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
    return img


def _tex(g, img, vec, interp="Linear"):
    t = g.n("ShaderNodeTexImage", interpolation=interp)
    t.image = img
    g.link(vec, t.inputs["Vector"])
    return t


def _new_mat(name):
    old = bpy.data.materials.get(name)
    if old:
        bpy.data.materials.remove(old)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    if hasattr(m, "surface_render_method"):
        m.surface_render_method = "DITHERED"
    m.use_backface_culling = False
    return m


def bark_maps(key: str) -> dict:
    if key.startswith("acg:"):
        slug = key[4:]
        d = DL / "ambientcg" / slug
        return {"diff": d / f"{slug}_2K-JPG_Color.jpg", "nor": d / f"{slug}_2K-JPG_NormalGL.jpg", "rough": d / f"{slug}_2K-JPG_Roughness.jpg"}
    d = DL / "poly_haven" / key
    return {"diff": d / f"{key}_diff_2k.jpg", "nor": d / f"{key}_nor_gl_2k.jpg", "rough": d / f"{key}_rough_2k.jpg"}


def _uv_meters(g):
    uvn = g.n("ShaderNodeUVMap", uv_map="UVMap")
    return uvn.outputs["UV"]


def _seamless_bark(g, key: str, size_m: float):
    """Returns (color, normal_color, rough) sockets of a bark texture with the u-seam blended."""
    maps = bark_maps(key)
    uv = _uv_meters(g)
    circ = g.attr("sf_circ")
    sep = g.n("ShaderNodeSeparateXYZ")
    g.link(uv, sep.inputs[0])
    u, v = sep.outputs[0], sep.outputs[1]

    def vec(uu):
        c = g.n("ShaderNodeCombineXYZ")
        g._in(c, 0, g.math("DIVIDE", uu, size_m))
        g._in(c, 1, g.math("DIVIDE", v, size_m))
        return c.outputs[0]

    va, vb = vec(u), vec(g.math("SUBTRACT", u, circ))
    blend_w = g.math("MINIMUM", g.math("MULTIPLY", circ, 0.3), 0.25)
    start = g.math("SUBTRACT", circ, blend_w)
    rr = g.n("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP", clamp=True)
    g._in(rr, "Value", u)
    g._in(rr, "From Min", start)
    g._in(rr, "From Max", circ)
    fac = _sock(rr.outputs, "Result")
    out = {}
    for k, nc in (("diff", False), ("nor", True), ("rough", True)):
        img = _img(maps[k], nc)
        a = _tex(g, img, va).outputs["Color"]
        b = _tex(g, img, vb).outputs["Color"]
        out[k] = g.mix(fac, a, b)
    return out


def _bsdf_out(g, color, rough, normal_col, normal_strength=1.0, extra_normal=None):
    out = g.n("ShaderNodeOutputMaterial")
    bs = g.n("ShaderNodeBsdfPrincipled")
    g.link(color, bs.inputs["Base Color"])
    g._in(bs, "Roughness", rough)
    nm = g.n("ShaderNodeNormalMap", uv_map="UVMap")
    nm.inputs["Strength"].default_value = normal_strength
    g.link(normal_col, nm.inputs["Color"])
    nrm = nm.outputs["Normal"]
    if extra_normal is not None:
        bump = g.n("ShaderNodeBump")
        bump.inputs["Strength"].default_value = extra_normal[1]
        bump.inputs["Distance"].default_value = 0.002
        g.link(extra_normal[0], bump.inputs["Height"])
        g.link(nrm, bump.inputs["Normal"])
        nrm = bump.outputs["Normal"]
    g.link(nrm, bs.inputs["Normal"])
    _sock(bs.inputs, "Specular IOR Level").default_value = 0.35
    g.link(bs.outputs[0], out.inputs["Surface"])
    return bs


def _obj_pos(g):
    tc = g.n("ShaderNodeTexCoord")
    return tc.outputs["Object"]


def _scaled(g, vec, sx, sy, sz):
    m = g.n("ShaderNodeVectorMath", operation="MULTIPLY")
    g.link(vec, m.inputs[0])
    m.inputs[1].default_value = (sx, sy, sz)
    return m.outputs[0]


def _noise(g, vec, scale, detail=2.0, rough=0.5, w=None):
    t = g.n("ShaderNodeTexNoise", noise_dimensions="3D")
    g.link(vec, t.inputs["Vector"])
    t.inputs["Scale"].default_value = scale
    t.inputs["Detail"].default_value = detail
    t.inputs["Roughness"].default_value = rough
    return t.outputs["Fac"]


def _rgb(g, rgb):
    c = g.n("ShaderNodeRGB")
    c.outputs[0].default_value = (*rgb, 1.0)
    return c.outputs[0]


def _hsv(g, col, h=0.5, s=1.0, v=1.0):
    n = g.n("ShaderNodeHueSaturation")
    g._in(n, "Hue", h)
    g._in(n, "Saturation", s)
    g._in(n, "Value", v)
    g.link(col, n.inputs["Color"])
    return n.outputs["Color"]


def _z(g):
    sep = g.n("ShaderNodeSeparateXYZ")
    g.link(_obj_pos(g), sep.inputs[0])
    return sep.outputs[2]


def _north(g):
    """World-space normal . +Y (north) -> moss/lichen side; stays north after instance rotation."""
    geo = g.n("ShaderNodeNewGeometry")
    dot = g.n("ShaderNodeVectorMath", operation="DOT_PRODUCT")
    g.link(geo.outputs["Normal"], dot.inputs[0])
    dot.inputs[1].default_value = (0.0, 1.0, 0.0)
    return _sock(dot.outputs, "Value")


# --------------------------------------------------------------------------- bark


def birch_bark(name="SF_Bark_birch"):
    m = _new_mat(name)
    g = G(m.node_tree)
    p = _obj_pos(g)
    z = _z(g)
    # white base with soft warm/grey variation
    var = _noise(g, _scaled(g, p, 3.0, 3.0, 0.8), 1.0, 3.0, 0.6)
    white = g.mix(var, _rgb(g, (0.80, 0.79, 0.74)), _rgb(g, (0.70, 0.69, 0.66)))
    # horizontal lenticels: noise stretched around the stem, thresholded into thin dark dashes
    len_n = _noise(g, _scaled(g, p, 22.0, 22.0, 190.0), 1.0, 1.0, 0.4)
    lent = g.smooth(len_n, 0.64, 0.72)
    col = g.mix(g.math("MULTIPLY", lent, 0.85), white, _rgb(g, (0.20, 0.17, 0.15)))
    # irregular dark patches (more toward the base) + black diamond scars below branches
    patch_n = _noise(g, _scaled(g, p, 4.0, 4.0, 1.6), 1.6, 4.0, 0.65)
    low = g.smooth(z, 6.0, 1.5)  # 1 near the base, 0 above ~6 m
    patch = g.smooth(g.math("ADD", patch_n, g.math("MULTIPLY", low, 0.18)), 0.66, 0.70)
    scar = g.smooth(g.math("ADD", g.attr("sf_junction"), g.math("MULTIPLY", g.math("SUBTRACT", patch_n, 0.5), 0.6)), 0.25, 0.45)
    dark = g.math("MAXIMUM", g.math("MULTIPLY", patch, 0.9), scar)
    col = g.mix(dark, col, _rgb(g, (0.06, 0.055, 0.05)))
    # thin branches: dark red-brown grey (birch twigs are not white)
    thin = g.smooth(g.attr("sf_radius"), 0.035, 0.012)
    col = g.mix(thin, col, _rgb(g, (0.17, 0.12, 0.10)))
    # black fissured lower trunk: scanned Bark001, height mask with noise (0.6 - 2.2 m)
    sb = _seamless_bark(g, "acg:Bark001", 1.0)
    hmask_n = _noise(g, _scaled(g, p, 1.5, 1.5, 0.5), 1.0, 3.0, 0.6)
    hm = g.smooth(g.math("ADD", z, g.math("MULTIPLY", g.math("SUBTRACT", hmask_n, 0.5), 2.2)), 1.7, 0.9)
    base_col = _hsv(g, sb["diff"], 0.5, 0.55, 0.55)
    col = g.mix(hm, col, base_col)
    nrm = g.mix(hm, _rgb(g, (0.5, 0.5, 1.0)), sb["nor"])
    # weathered dead stubs: grey
    col = g.mix(g.attr("sf_dead"), col, _hsv(g, col, 0.5, 0.2, 0.7))
    rough = g.mix(hm, 0.55, g.math("MULTIPLY", sb["rough"], 1.0), kind="FLOAT")
    peel = _noise(g, _scaled(g, p, 10.0, 10.0, 60.0), 1.0, 2.0, 0.5)
    hgt = g.math("ADD", g.math("MULTIPLY", lent, -0.6), g.math("MULTIPLY", peel, 0.4))
    _bsdf_out(g, lod_gain(g, col), rough, nrm, 1.0, extra_normal=(hgt, 0.35))
    m["sf_bark"] = "procedural + ambientCG Bark001 (CC0)"
    return m


def textured_bark(name, key, size_m, hue=0.5, sat=1.0, val=1.0, moss=0.0, lichen=0.0, tint=None, lift=None):
    m = _new_mat(name)
    g = G(m.node_tree)
    sb = _seamless_bark(g, key, size_m)
    col = _hsv(g, sb["diff"], hue, sat, val)
    if tint is not None:
        col = g.mix(0.25, col, _rgb(g, tint), blend="MULTIPLY")
    if lift is not None:  # pull toward a target albedo (beech: smooth silver-grey) keeping the scan's detail
        col = g.mix(lift[1], col, _rgb(g, lift[0]))
    p = _obj_pos(g)
    z = _z(g)
    if lichen:
        ln = _noise(g, _scaled(g, p, 14.0, 14.0, 9.0), 1.0, 3.0, 0.6)
        col = g.mix(g.math("MULTIPLY", g.smooth(ln, 0.66, 0.72), lichen), col, _rgb(g, (0.50, 0.53, 0.46)))
        mot = _noise(g, _scaled(g, p, 1.2, 1.2, 0.5), 1.0, 2.0, 0.5)
        col = g.mix(g.math("MULTIPLY", g.smooth(mot, 0.42, 0.72), 0.55), col, _hsv(g, col, 0.5, 0.85, 0.58))
    if moss:
        mn = _noise(g, _scaled(g, p, 3.0, 3.0, 1.5), 1.0, 4.0, 0.6)
        side = g.smooth(_north(g), 0.15, 0.85)
        low = g.smooth(z, 1.8, 0.1)
        mm = g.math("MULTIPLY", g.math("MULTIPLY", side, low), g.smooth(mn, 0.35, 0.6))
        col = g.mix(g.math("MULTIPLY", mm, moss), col, _rgb(g, (0.10, 0.15, 0.04)))
    col = g.mix(g.attr("sf_dead"), col, _hsv(g, col, 0.5, 0.3, 0.75))
    _bsdf_out(g, lod_gain(g, col), sb["rough"], sb["nor"], 1.0)
    m["sf_bark"] = key
    return m


def bark_material(species: str):
    if species == "birch":
        return birch_bark()
    if species == "beech":
        # smooth silver-grey: Chinese hackberry scan, desaturated + brightened, lichen mottling, north moss
        return textured_bark("SF_Bark_beech", "chinese_hackberry_bark", 1.8, hue=0.5, sat=0.15, val=1.0, moss=0.55, lichen=0.45,
                             lift=((0.40, 0.40, 0.38), 0.32))
    # spruce: Poly Haven pine_bark at a finer plate scale, toward reddish-grey
    return textured_bark("SF_Bark_spruce", "pine_bark", 1.1, hue=0.49, sat=0.45, val=0.85, moss=0.4)


# --------------------------------------------------------------------------- foliage

LEAF_STYLE = {
    # hue/sat/val correction of the atlas, autumn colours A/B, translucency tint strength
    "birch": {"h": 0.566, "s": 1.30, "v": 0.98, "autumn_a": (0.80, 0.62, 0.10), "autumn_b": (0.72, 0.50, 0.08)},
    "beech": {"h": 0.505, "s": 1.05, "v": 1.08, "autumn_a": (0.78, 0.50, 0.09), "autumn_b": (0.55, 0.24, 0.06)},
}


def lod_gain(g, col):
    """Multiply by the object's sf_lod_gain (1.0 on LOD0; calibrated per species for LOD1-3)."""
    at = g.n("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name="sf_lod_gain")
    fac = at.outputs["Fac"] if "Fac" in at.outputs else at.outputs["Factor"]
    return _scale_col(g, col, fac)


def _scale_col(g, col, fac):
    m = g.n("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    g._in(m, "Factor", 1.0)
    g._in(m, "A", col)
    cc = g.n("ShaderNodeCombineColor")
    for i in range(3):
        g.link(fac, cc.inputs[i])
    g.link(cc.outputs[0], _sock(m.inputs, "B"))
    return _sock(m.outputs, "Result")


def _instance_term(g, scale):
    """(Object Info random - 0.5) * scale * SF_InstanceVar; 0 when the variation control is off."""
    oi = g.n("ShaderNodeObjectInfo")
    var = g.nt.nodes.get("SF_InstanceVar")
    if var is None:
        var = g.n("ShaderNodeValue")
        var.name = var.label = "SF_InstanceVar"
        var.outputs[0].default_value = 1.0  # placement instances vary; single-variant look-dev sets 0
    return g.math("MULTIPLY", g.math("MULTIPLY", g.math("SUBTRACT", oi.outputs["Random"], 0.5), scale), var.outputs[0])


def _season_turn(g, season_node, rnd):
    """1 = turned. score in ~[0,1]: scaffold-branch tag + per-leaf hash + interior (exposed leaves turn first)."""
    tag, ex = g.attr("sf_tag"), g.attr("sf_exposure")
    interior = g.math("SUBTRACT", 1.0, g.math("MINIMUM", ex, 1.0))
    score = g.math("ADD", g.math("ADD", g.math("MULTIPLY", tag, 0.5), g.math("MULTIPLY", rnd, 0.3)), g.math("MULTIPLY", interior, 0.2))
    score = g.math("ADD", score, _instance_term(g, 0.16))  # per-instance phenology offset (render-only)
    s = season_node.outputs[0]
    rr = g.n("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP", clamp=True)
    g._in(rr, "Value", score)
    g._in(rr, "From Min", g.math("SUBTRACT", s, 0.06))
    g._in(rr, "From Max", g.math("ADD", s, 0.06))
    g._in(rr, "To Min", 1.0)
    g._in(rr, "To Max", 0.0)
    return _sock(rr.outputs, "Result")


def _foliage_out(g, col, alpha, rough, normal_col, translucency=0.35, nstrength=0.6):
    out = g.n("ShaderNodeOutputMaterial")
    bs = g.n("ShaderNodeBsdfPrincipled")
    g.link(col, bs.inputs["Base Color"])
    g._in(bs, "Roughness", rough)
    _sock(bs.inputs, "Specular IOR Level").default_value = 0.4
    nm = g.n("ShaderNodeNormalMap", uv_map="UVMap")
    nm.inputs["Strength"].default_value = nstrength
    g.link(normal_col, nm.inputs["Color"])
    g.link(nm.outputs["Normal"], bs.inputs["Normal"])
    tr = g.n("ShaderNodeBsdfTranslucent")
    g.link(_hsv(g, col, 0.5, 1.25, 1.15), tr.inputs["Color"])
    g.link(nm.outputs["Normal"], tr.inputs["Normal"])
    mix = g.n("ShaderNodeMixShader")
    mix.inputs[0].default_value = translucency
    g.link(bs.outputs[0], mix.inputs[1])
    g.link(tr.outputs[0], mix.inputs[2])
    tp = g.n("ShaderNodeBsdfTransparent")
    am = g.n("ShaderNodeMixShader")
    g._in(am, 0, alpha)
    g.link(tp.outputs[0], am.inputs[1])
    g.link(mix.outputs[0], am.inputs[2])
    g.link(am.outputs[0], out.inputs["Surface"])


def leaf_material(species: str, season_t: float):
    """Spray-card foliage: <species>_spray_atlas_{color,opacity,normal,leafid}.png (CC0 scans on twigs)."""
    st = LEAF_STYLE[species]
    m = _new_mat(f"SF_Leaf_{species}")
    g = G(m.node_tree)
    uv = _uv_meters(g)
    tex = lambda k, nc: _tex(g, _img(LIB_TEX / f"{species}_spray_atlas_{k}.png", nc), uv).outputs["Color"]  # noqa: E731
    col, alpha, nor = tex("color", False), tex("opacity", True), tex("normal", True)
    leafid = tex("leafid", True)
    alpha = g.smooth(alpha, 0.35, 0.6)
    # per-leaf random = fract(card random + leaf id in the spray)
    rnd = g.math("FRACT", g.math("ADD", g.attr("sf_leaf_rand"), g.math("MULTIPLY", leafid, 3.17)))
    tag, ex = g.attr("sf_tag"), g.attr("sf_exposure")
    hue = g.math("ADD", st["h"], g.math("ADD", g.math("MULTIPLY", g.math("SUBTRACT", tag, 0.5), 0.02),
                                        g.math("MULTIPLY", g.math("SUBTRACT", rnd, 0.5), 0.015)))
    val = g.math("MULTIPLY", st["v"], g.math("ADD", 0.78, g.math("MULTIPLY", g.math("MINIMUM", ex, 1.0), 0.28)))
    val = g.math("MULTIPLY", val, g.math("ADD", 0.9, g.math("MULTIPLY", rnd, 0.2)))
    hue = g.math("ADD", hue, _instance_term(g, 0.03))
    val = g.math("MULTIPLY", val, g.math("ADD", 1.0, _instance_term(g, 0.16)))
    green = _hsv(g, col, hue, st["s"], val)
    season = g.n("ShaderNodeValue")
    season.name = season.label = "SF_Season"
    season.outputs[0].default_value = season_t
    turn = _season_turn(g, season, rnd)
    bw = g.n("ShaderNodeRGBToBW")
    g.link(col, bw.inputs[0])
    lum = g.math("MULTIPLY", _sock(bw.outputs, "Val"), 1.9)
    aut = g.mix(g.smooth(rnd, 0.3, 0.9), _rgb(g, st["autumn_a"]), _rgb(g, st["autumn_b"]))
    autm = g.n("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    g._in(autm, "Factor", 1.0)
    g._in(autm, "A", aut)
    cl = g.n("ShaderNodeCombineColor")
    for i in range(3):
        g.link(lum, cl.inputs[i])
    g.link(cl.outputs[0], _sock(autm.inputs, "B"))
    final = lod_gain(g, g.mix(turn, green, _sock(autm.outputs, "Result")))
    # the twig inside the atlas (dark, low saturation) must not be recoloured: keep it via luminance mask
    _foliage_out(g, final, alpha, 0.5, nor, translucency=0.38)
    m["sf_season_default"] = season_t
    return m


def shoot_material(season_t: float):
    m = _new_mat("SF_Shoot_spruce")
    g = G(m.node_tree)
    uv = _uv_meters(g)
    col = _tex(g, _img(LIB_TEX / "spruce_shoot_atlas_color.png", False), uv).outputs["Color"]
    alpha = _tex(g, _img(LIB_TEX / "spruce_shoot_atlas_opacity.png", True), uv).outputs["Color"]
    rnd, ex = g.attr("sf_leaf_rand"), g.attr("sf_exposure")
    # c3a-2: darker, slightly bluer Norway-spruce foliage; interior shoots darker still
    val = g.math("MULTIPLY", g.math("ADD", 0.66, g.math("MULTIPLY", g.math("MINIMUM", ex, 1.0), 0.26)), g.math("ADD", 0.9, g.math("MULTIPLY", rnd, 0.2)))
    val = g.math("MULTIPLY", val, g.math("ADD", 1.0, _instance_term(g, 0.14)))
    hue = g.math("ADD", g.math("ADD", 0.507, g.math("MULTIPLY", g.math("SUBTRACT", rnd, 0.5), 0.02)), _instance_term(g, 0.012))
    col = lod_gain(g, _hsv(g, col, hue, 0.92, val))
    season = g.n("ShaderNodeValue")
    season.name = season.label = "SF_Season"
    season.outputs[0].default_value = season_t
    flat = _rgb(g, (0.5, 0.5, 1.0))
    _foliage_out(g, col, g.smooth(alpha, 0.3, 0.6), 0.55, flat, translucency=0.22, nstrength=0.0)
    m["sf_season_default"] = season_t
    return m


def set_season(value: float) -> None:
    for m in bpy.data.materials:
        if m.node_tree is None:
            continue
        n = m.node_tree.nodes.get("SF_Season")
        if n is not None:
            n.outputs[0].default_value = value
