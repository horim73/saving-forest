"""Ground materials for Saving Forest.

Design
    * Coordinates: mesh UV map "UVMap" = world XY in meters (terrain + backdrop) or wall meters (skirt).
      Every layer is scaled by 1 / its physical size (asset_sources.toml `size_m`).
    * Layer node group per texture: two decorrelated lookups (scale 1 and 0.71, offset) blended by a
      world-locked noise -> breaks tiling; outputs colour, tangent normal colour, roughness, AO, height.
    * Height blending: transitions follow each texture's displacement map (leaves overlap gravel,
      moss fills hollows) instead of linear fades.
    * Masks: sf_trail_edge_dist (noise-jittered edges), sf_pad_sdf, sf_clearing_norm, sf_moisture,
      sf_north, plus multi-scale world-locked noise. Nothing depends on the camera.
    * Surface detail: blended tangent normal map -> Bump from the blended height (visual only,
      distance <= 2 cm; geometry is never displaced).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import bpy

REPO = Path(__file__).resolve().parents[3]
DOWNLOADS = REPO / "forest" / "assets" / "downloads" / "poly_haven"
SOURCES = REPO / "forest" / "assets" / "asset_sources.toml"

BUMP_DISTANCE_M = 0.015  # visual bump depth (plan: no shader displacement beyond 2 cm)
UV = "UVMap"

# per-layer grading (hue, saturation, value, brightness multiplier) — tuned against references 2.x
GRADES = {
    "forest_floor": (0.5, 0.85, 0.50),
    "forest_leaves_02": (0.505, 1.0, 0.72),
    "leaves_forest_ground": (0.49, 1.0, 0.85),
    "forrest_ground_01": (0.52, 1.0, 0.55),
    "brown_mud_leaves_01": (0.5, 0.95, 0.75),
    "stony_dirt_path": (0.5, 0.90, 1.7),
    "leaf_scattered_gravel": (0.5, 0.80, 1.5),
    "gravel_floor": (0.5, 0.55, 0.80),
    "excavated_soil_wall": (0.5, 0.90, 0.75),
}


# --------------------------------------------------------------------------- helpers


def texture_sizes() -> dict[str, float]:
    with open(SOURCES, "rb") as fh:
        cat = tomllib.load(fh)
    return {a["slug"]: float(a["size_m"]) for a in cat["assets"] if "size_m" in a}


def _map_file(slug: str, key: str) -> Path | None:
    d = DOWNLOADS / slug
    if not d.is_dir():
        return None
    for p in sorted(d.iterdir()):
        n = p.name.lower()
        if p.suffix.lower() in (".jpg", ".png", ".exr") and f"_{key}_" in n:
            return p
    return None


def _maps(slug: str) -> dict[str, Path | None]:
    return {
        "color": _map_file(slug, "diff") or _map_file(slug, "diffuse"),
        "normal": _map_file(slug, "nor_gl"),
        "arm": _map_file(slug, "arm"),
        "disp": _map_file(slug, "disp"),
    }


def _sock(sockets, name: str):
    """First enabled socket with this name (Mix/Map Range nodes carry hidden per-type twins)."""
    for s in sockets:
        if s.name == name and s.enabled:
            return s
    return sockets[name]


class G:
    """Tiny node-building helper bound to one node tree."""

    def __init__(self, nt):
        self.nt = nt
        self.y = 0

    def n(self, kind, **props):
        node = self.nt.nodes.new(kind)
        for k, v in props.items():
            setattr(node, k, v)
        return node

    def link(self, a, b):
        self.nt.links.new(a, b)

    def _in(self, node, key, value):
        sock = _sock(node.inputs, key) if isinstance(key, str) else node.inputs[key]
        if hasattr(value, "is_output") or hasattr(value, "links"):
            self.link(value, sock)
        else:
            sock.default_value = value

    def math(self, op, a, b=None, clamp=False):
        m = self.n("ShaderNodeMath", operation=op, use_clamp=clamp)
        self._in(m, 0, a)
        if b is not None:
            self._in(m, 1, b)
        return m.outputs[0]

    def mix(self, fac, a, b, kind="RGBA", blend="MIX"):
        m = self.n("ShaderNodeMix", data_type=kind)
        if kind == "RGBA":
            m.blend_type = blend
        self._in(m, "Factor", fac)
        self._in(m, "A", a)
        self._in(m, "B", b)
        return _sock(m.outputs, "Result")

    def smooth(self, x, lo, hi, invert=False):
        r = self.n("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP", clamp=True)
        self._in(r, "Value", x)
        self._in(r, "From Min", lo)
        self._in(r, "From Max", hi)
        self._in(r, "To Min", 1.0 if invert else 0.0)
        self._in(r, "To Max", 0.0 if invert else 1.0)
        return _sock(r.outputs, "Result")

    def attr(self, name):
        a = self.n("ShaderNodeAttribute", attribute_name=name)
        return a.outputs["Fac"] if "Fac" in a.outputs else a.outputs["Factor"]

    def noise(self, vec, scale_m, detail=3.0, rough=0.55, seed_offset=(0.0, 0.0, 0.0)):
        """World-locked noise with features of roughly `scale_m` meters (vector = UV meters)."""
        add = self.n("ShaderNodeVectorMath", operation="ADD")
        self.link(vec, add.inputs[0])
        add.inputs[1].default_value = seed_offset
        t = self.n("ShaderNodeTexNoise", noise_dimensions="3D")
        self.link(add.outputs[0], t.inputs["Vector"])
        t.inputs["Scale"].default_value = 1.0 / scale_m
        t.inputs["Detail"].default_value = detail
        t.inputs["Roughness"].default_value = rough
        return t.outputs["Fac"]


def _iface(ng, name, io, kind):
    return ng.interface.new_socket(name, in_out=io, socket_type=kind)


# --------------------------------------------------------------------------- node groups


LAYER_OUTPUTS = [("Color", "NodeSocketColor"), ("NormalCol", "NodeSocketColor"), ("Rough", "NodeSocketFloat"),
                 ("AO", "NodeSocketFloat"), ("Height", "NodeSocketFloat")]


def layer_group(slug: str, size_m: float, antitile: bool = True):
    """Node group sampling one Poly Haven PBR set at true physical scale."""
    name = f"SF_Layer_{slug}"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng = bpy.data.node_groups.new(name, "ShaderNodeTree")
    _iface(ng, "UV", "INPUT", "NodeSocketVector")
    _iface(ng, "Breakup", "INPUT", "NodeSocketFloat")
    for n, k in LAYER_OUTPUTS:
        _iface(ng, n, "OUTPUT", k)
    ng["sf_size_m"] = size_m
    ng["sf_slug"] = slug
    g = G(ng)
    gi = g.n("NodeGroupInput")
    go = g.n("NodeGroupOutput")
    maps = _maps(slug)

    def lookup(scale_mult, offset, rot90=False):
        mp = g.n("ShaderNodeMapping", vector_type="POINT")
        g.link(gi.outputs["UV"], mp.inputs["Vector"])
        s = 1.0 / (size_m * scale_mult)
        mp.inputs["Scale"].default_value = (s, s, 1.0)
        if hasattr(offset, "is_output"):
            g.link(offset, mp.inputs["Location"])  # per-cell random offset (texture bombing)
        else:
            mp.inputs["Location"].default_value = (*offset, 0.0)
        if rot90:
            mp.inputs["Rotation"].default_value = (0.0, 0.0, 1.5707963267948966)
        mp["sf_uv_scale_per_m"] = s
        out = {}
        for key, cs in (("color", "sRGB"), ("normal", "Non-Color"), ("arm", "Non-Color"), ("disp", "Non-Color")):
            p = maps[key]
            if p is None:
                out[key] = None
                continue
            img = bpy.data.images.load(str(p), check_existing=True)
            img.colorspace_settings.name = cs
            tex = g.n("ShaderNodeTexImage", image=img, interpolation="Linear", extension="REPEAT")
            tex["sf_map"] = key
            g.link(mp.outputs[0], tex.inputs["Vector"])
            out[key] = tex.outputs["Color"]
            if key == "normal" and rot90:
                # texture rotated -90 deg in world -> tangent normal (nx, ny) becomes (ny, -nx)
                sep = g.n("ShaderNodeSeparateColor")
                g.link(tex.outputs["Color"], sep.inputs["Color"])
                comb = g.n("ShaderNodeCombineColor")
                g.link(sep.outputs["Green"], comb.inputs["Red"])
                g.link(g.math("SUBTRACT", 1.0, sep.outputs["Red"]), comb.inputs["Green"])
                g.link(sep.outputs["Blue"], comb.inputs["Blue"])
                out[key] = comb.outputs["Color"]
        return out

    if antitile:
        # Voronoi texture bombing: each world cell (~1.2 tiles) gets a random texture offset (grid A);
        # a second, shifted cell grid (B, rotated 90 deg) covers A's cell borders.
        cell = 1.2 * size_m

        def cells(shift):
            add = g.n("ShaderNodeVectorMath", operation="ADD")
            g.link(gi.outputs["UV"], add.inputs[0])
            add.inputs[1].default_value = (shift[0] * cell, shift[1] * cell, 0.0)
            vor = g.n("ShaderNodeTexVoronoi", voronoi_dimensions="2D", feature="F1")
            g.link(add.outputs[0], vor.inputs["Vector"])
            vor.inputs["Scale"].default_value = 1.0 / cell
            off = g.n("ShaderNodeVectorMath", operation="SCALE")
            g.link(vor.outputs["Color"], off.inputs[0])
            off.inputs["Scale"].default_value = 17.0
            return add, off.outputs[0]

        add_a, off_a = cells((0.0, 0.0))
        _, off_b = cells((0.37, 0.71))
        edge = g.n("ShaderNodeTexVoronoi", voronoi_dimensions="2D", feature="DISTANCE_TO_EDGE")
        g.link(add_a.outputs[0], edge.inputs["Vector"])
        edge.inputs["Scale"].default_value = 1.0 / cell
        a = lookup(1.0, off_a)
        b = lookup(1.0, off_b, rot90=True)
        fac = g.smooth(edge.outputs["Distance"], 0.13, 0.03)  # 0 inside A cells -> 1 at A borders

        def pick(key, kind="RGBA"):
            if a[key] is None:
                return None
            return g.mix(fac, a[key], b[key], kind)
    else:
        a = lookup(1.0, (0.0, 0.0))

        def pick(key, kind="RGBA"):
            return a[key]

    col = pick("color")
    hsv = g.n("ShaderNodeHueSaturation")
    h, s, v = GRADES.get(slug, (0.5, 1.0, 1.0))
    hsv.inputs["Hue"].default_value = h
    hsv.inputs["Saturation"].default_value = s
    hsv.inputs["Value"].default_value = v
    g.link(col, hsv.inputs["Color"])
    g.link(hsv.outputs["Color"], go.inputs["Color"])
    nor = pick("normal")
    if nor is not None:
        g.link(nor, go.inputs["NormalCol"])
    else:
        go.inputs["NormalCol"].default_value = (0.5, 0.5, 1.0, 1.0)
    arm = pick("arm")
    if arm is not None:
        sep = g.n("ShaderNodeSeparateColor")
        g.link(arm, sep.inputs["Color"])
        g.link(sep.outputs["Green"], go.inputs["Rough"])
        g.link(sep.outputs["Red"], go.inputs["AO"])
    else:
        go.inputs["Rough"].default_value = 0.9
        go.inputs["AO"].default_value = 1.0
    disp = pick("disp")
    if disp is not None:
        sepd = g.n("ShaderNodeSeparateColor")
        g.link(disp, sepd.inputs["Color"])
        g.link(sepd.outputs["Red"], go.inputs["Height"])
    else:
        go.inputs["Height"].default_value = 0.5
    return ng


def height_blend_group():
    """Height-lerp of two layers: mask 0 -> A, 1 -> B, transitions follow the height maps."""
    name = "SF_HeightBlend"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng = bpy.data.node_groups.new(name, "ShaderNodeTree")
    for p in ("A", "B"):
        for n, k in LAYER_OUTPUTS:
            _iface(ng, f"{p}{n}", "INPUT", k)
    _iface(ng, "Mask", "INPUT", "NodeSocketFloat")
    _iface(ng, "Contrast", "INPUT", "NodeSocketFloat")
    for n, k in LAYER_OUTPUTS:
        _iface(ng, n, "OUTPUT", k)
    g = G(ng)
    gi = g.n("NodeGroupInput")
    go = g.n("NodeGroupOutput")
    m = gi.outputs["Mask"]
    ha = g.math("ADD", gi.outputs["AHeight"], g.math("SUBTRACT", 1.0, m))
    hb = g.math("ADD", gi.outputs["BHeight"], m)
    top = g.math("SUBTRACT", g.math("MAXIMUM", ha, hb), gi.outputs["Contrast"])
    wa = g.math("MAXIMUM", g.math("SUBTRACT", ha, top), 0.0)
    wb = g.math("MAXIMUM", g.math("SUBTRACT", hb, top), 0.0)
    t = g.math("DIVIDE", wb, g.math("ADD", g.math("ADD", wa, wb), 1e-5))
    # hard limits so a mask of exactly 0 / 1 always returns pure A / B
    t = g.math("MULTIPLY", t, g.smooth(m, 0.0, 0.02))
    t = g.math("MAXIMUM", t, g.smooth(m, 0.98, 1.0))
    for n, k in LAYER_OUTPUTS:
        kind = "RGBA" if k == "NodeSocketColor" else "FLOAT"
        g.link(g.mix(t, gi.outputs[f"A{n}"], gi.outputs[f"B{n}"], kind), go.inputs[n])
    return ng


# --------------------------------------------------------------------------- terrain material


class _Layer:
    def __init__(self, g, slug, size, uv, breakup, antitile=True):
        self.node = g.n("ShaderNodeGroup", node_tree=layer_group(slug, size, antitile))
        g.link(uv, self.node.inputs["UV"])
        g.link(breakup, self.node.inputs["Breakup"])
        self.out = {n: self.node.outputs[n] for n, _ in LAYER_OUTPUTS}


def _hb(g, a: dict, b: dict, mask, contrast=0.18) -> dict:
    node = g.n("ShaderNodeGroup", node_tree=height_blend_group())
    for n, _ in LAYER_OUTPUTS:
        g.link(a[n], node.inputs[f"A{n}"])
        g.link(b[n], node.inputs[f"B{n}"])
    g._in(node, "Mask", mask)
    node.inputs["Contrast"].default_value = contrast
    return {n: node.outputs[n] for n, _ in LAYER_OUTPUTS}


def _finish(g, out_node, s: dict, wet=None):
    """Shared shading tail: AO, wetness, normal map -> bump, roughness -> Principled BSDF."""
    bsdf = g.n("ShaderNodeBsdfPrincipled")
    col = g.mix(0.55, s["Color"], s["AO"], blend="MULTIPLY")
    rough = g.math("MAXIMUM", s["Rough"], 0.72)  # dry forest floor: no grazing-angle glints
    if wet is not None:
        col = g.mix(g.math("MULTIPLY", wet, 0.4), col, (0.6, 0.55, 0.5, 1.0), blend="MULTIPLY")  # <= ~18 % darker
        rough = g.math("MAXIMUM", g.math("SUBTRACT", rough, g.math("MULTIPLY", wet, 0.2)), 0.6)
    g.link(col, bsdf.inputs["Base Color"])
    g.link(rough, bsdf.inputs["Roughness"])
    nm = g.n("ShaderNodeNormalMap", space="TANGENT", uv_map=UV)
    nm.inputs["Strength"].default_value = 1.0
    g.link(s["NormalCol"], nm.inputs["Color"])
    bump = g.n("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.6
    bump.inputs["Distance"].default_value = BUMP_DISTANCE_M
    g.link(s["Height"], bump.inputs["Height"])
    g.link(nm.outputs["Normal"], bump.inputs["Normal"])
    g.link(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Specular IOR Level"].default_value = 0.25
    g.link(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    return bsdf


def build_terrain_material(name: str = "SF_Terrain") -> bpy.types.Material:
    """Forest-floor material for Terrain_Visual and the backdrop ring (same attributes on both)."""
    old = bpy.data.materials.get(name)
    if old:
        bpy.data.materials.remove(old)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    g = G(nt)
    out = g.n("ShaderNodeOutputMaterial")
    sizes = texture_sizes()
    uvn = g.n("ShaderNodeUVMap", uv_map=UV)
    uv = uvn.outputs["UV"]

    big = g.noise(uv, 22.0, 3.0, 0.5, (11.3, 4.1, 0.0))
    mid = g.noise(uv, 5.0, 4.0, 0.55, (3.7, 19.2, 1.0))
    mid2 = g.noise(uv, 7.5, 3.0, 0.5, (41.0, 2.2, 2.0))
    small = g.noise(uv, 1.1, 2.0, 0.5, (7.0, 7.0, 3.0))
    jit = g.noise(uv, 0.7, 2.0, 0.6, (13.0, 29.0, 4.0))
    breakup = g.noise(uv, 3.3, 2.0, 0.5, (5.5, 1.5, 5.0))

    def L(slug, antitile=True):
        return _Layer(g, slug, sizes[slug], uv, breakup, antitile).out

    trail = g.attr("sf_trail_edge_dist")
    pad = g.attr("sf_pad_sdf")
    clear = g.attr("sf_clearing_norm")
    moist = g.attr("sf_moisture")
    north = g.attr("sf_north")

    # --- forest floor: olive woodland ground <-> dense leaf litter <-> bare soil patches
    patches = g.math("ADD", g.math("MULTIPLY", big, 0.7), g.math("MULTIPLY", mid, 0.3))
    s = _hb(g, L("forest_leaves_02"), L("leaves_forest_ground"), g.smooth(patches, 0.38, 0.62), contrast=0.32)
    s = _hb(g, s, L("forest_floor"), g.math("MULTIPLY", g.smooth(mid2, 0.64, 0.76), 0.6))

    # --- moss on wet / shaded ground, greener in the home clearing
    moss_m = g.math("ADD", g.math("MULTIPLY", moist, 0.7), g.math("MULTIPLY", north, 0.3))
    moss_m = g.math("MULTIPLY", g.smooth(moss_m, 0.45, 0.8), g.smooth(g.noise(uv, 3.0, 4.0, 0.6, (61.0, 5.0, 6.0)), 0.47, 0.68))
    in_clear = g.smooth(g.math("ADD", clear, g.math("MULTIPLY", g.math("SUBTRACT", mid, 0.5), 0.25)), 0.8, 1.05, invert=True)
    moss_m = g.math("MAXIMUM", moss_m, g.math("MULTIPLY", in_clear, 0.55))
    s = _hb(g, s, L("forrest_ground_01"), moss_m)

    # --- mud in the wettest hollows / swale
    mud_m = g.math("MULTIPLY", g.smooth(g.math("ADD", moist, g.math("MULTIPLY", g.math("SUBTRACT", small, 0.5), 0.5)), 0.84, 0.97),
                   g.smooth(mid2, 0.5, 0.62))
    s = _hb(g, s, L("brown_mud_leaves_01"), mud_m)

    # --- trails: compacted shoulder -> leafy gravel edge -> grey gravel core (noise-jittered edges)
    tj = g.math("ADD", trail, g.math("MULTIPLY", g.math("SUBTRACT", jit, 0.5), 0.5))
    s = _hb(g, s, L("stony_dirt_path"), g.math("MULTIPLY", g.smooth(tj, -0.1, 0.3, invert=True), 0.6))
    core = g.smooth(tj, -0.7, -0.15, invert=True)
    s = _hb(g, s, L("gravel_floor"), core, contrast=0.12)
    leafy = g.math("MULTIPLY", g.smooth(g.math("ADD", small, g.math("MULTIPLY", mid, 0.5)), 0.72, 0.95), 0.75)
    # sparse leaves blown onto the path: a mask <= 0.45 lets only individual leaf tops through
    s = _hb(g, s, L("leaves_forest_ground"), g.math("MULTIPLY", g.math("MULTIPLY", leafy, core), 0.6), contrast=0.05)

    # --- cabin yard: compacted dirt with gravel patches
    yard = _hb(g, L("stony_dirt_path"), L("gravel_floor"), g.math("MULTIPLY", g.smooth(mid, 0.55, 0.7), 0.6))
    pj = g.math("ADD", pad, g.math("MULTIPLY", g.math("SUBTRACT", mid, 0.5), 1.2))
    s = _hb(g, s, yard, g.smooth(pj, -0.8, 0.5, invert=True))

    # --- large-scale tonal variation (world-locked, view independent)
    tone = g.n("ShaderNodeHueSaturation")
    tone.inputs["Hue"].default_value = 0.5
    g.link(g.math("ADD", 0.64, g.math("MULTIPLY", g.math("ADD", big, g.math("MULTIPLY", mid2, 0.5)), 0.26)), tone.inputs["Value"])
    g.link(g.math("ADD", 0.78, g.math("MULTIPLY", mid2, 0.2)), tone.inputs["Saturation"])
    tone.inputs["Hue"].default_value = 0.493
    g.link(s["Color"], tone.inputs["Color"])
    s = dict(s)
    s["Color"] = tone.outputs["Color"]
    wet = g.math("MULTIPLY", g.smooth(moist, 0.55, 0.95), g.smooth(trail, 0.0, 0.8))
    _finish(g, out, s, wet=wet)
    mat["sf_standard"] = True
    return mat


# --------------------------------------------------------------------------- diorama skirt


def build_diorama_material(name: str = "SF_Diorama_Soil") -> bpy.types.Material:
    """Soil-cut wall: subsoil texture at true scale + dark humus band + leaf lip at the top edge.

    Uses the skirt's UV map (u = meters along the wall, v = z in meters) and its sf_depth attribute
    (meters below the terrain edge)."""
    old = bpy.data.materials.get(name)
    if old:
        bpy.data.materials.remove(old)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    g = G(nt)
    out = g.n("ShaderNodeOutputMaterial")
    sizes = texture_sizes()
    uv = g.n("ShaderNodeUVMap", uv_map=UV).outputs["UV"]
    breakup = g.noise(uv, 2.5, 2.0, 0.5, (2.0, 9.0, 0.0))
    soil = _Layer(g, "excavated_soil_wall", sizes["excavated_soil_wall"], uv, breakup).out
    litter = _Layer(g, "leaves_forest_ground", sizes["leaves_forest_ground"], uv, breakup).out
    depth = g.attr("sf_depth")
    wob = g.math("MULTIPLY", g.math("SUBTRACT", g.noise(uv, 0.6, 3.0, 0.6, (1.0, 1.0, 1.0)), 0.5), 0.12)
    dj = g.math("ADD", depth, wob)
    humus = g.mix(g.smooth(dj, 0.45, 0.12, invert=False), soil["Color"], (0.035, 0.024, 0.015, 1.0), blend="MULTIPLY")
    humus = g.mix(g.math("MULTIPLY", g.smooth(dj, 0.5, 0.1), 0.75), soil["Color"], humus)
    s = dict(soil)
    s["Color"] = humus
    s = _hb(g, s, litter, g.smooth(dj, 0.09, 0.02), contrast=0.1)
    _finish(g, out, s)
    mat["sf_standard"] = True
    return mat
