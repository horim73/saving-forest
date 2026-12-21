"""Blender builders for the cabin part list (forest/exports/cabin/cabin_manifest.json).

Every mesh is built in world coordinates (object at the identity transform), so box-projected textures use world-scale
tiling (Poly Haven physical tile sizes from asset_sources.toml). Logs carry real UVs (grain along the log).
Props are appended once from the Poly Haven .blend files into hidden SRC_CABIN_PROP_<slug> collections and placed as
collection instances anchored at their base centre (instance_offset).
"""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

REPO = Path(__file__).resolve().parents[3]
DL = REPO / "forest" / "assets" / "downloads" / "poly_haven"
SOURCES = tomllib.loads((REPO / "forest" / "assets" / "asset_sources.toml").read_text())["assets"]
TILE = {a["slug"]: float(a.get("size_m", 2.0)) for a in SOURCES if a.get("type") == "texture"}


# --------------------------------------------------------------------------- colour helpers


def kelvin_rgb(k: float) -> tuple[float, float, float]:
    """Approximate blackbody sRGB (Tanner Helland fit), returned linear for Blender light colours."""
    t = k / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    c = [min(max(v, 0.0), 255.0) / 255.0 for v in (r, g, b)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


# --------------------------------------------------------------------------- materials


def _img(path: Path, non_color: bool):
    img = bpy.data.images.load(str(path), check_existing=True)
    if non_color:
        img.colorspace_settings.name = "Non-Color"
    return img


def _map(slug: str, key: str) -> Path | None:
    for ext in ("jpg", "png", "exr"):
        p = DL / slug / f"{slug}_{key}_2k.{ext}"
        if p.exists():
            return p
    return None


def pbr(name: str, slug: str, *, uv: bool = False, tint=(1.0, 1.0, 1.0), sat: float = 1.0, value: float = 1.0,
        rough_add: float = 0.0, normal: float = 1.0, scale: float = 1.0) -> bpy.types.Material:
    """Texture material. uv=False: box projection in object (= world) space at the physical tile size."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = _pbr_nodes(nt, slug, uv=uv, tint=tint, sat=sat, value=value, rough_add=rough_add, normal=normal, scale=scale)
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def _pbr_nodes(nt, slug: str, *, uv: bool = False, tint=(1.0, 1.0, 1.0), sat: float = 1.0, value: float = 1.0,
               rough_add: float = 0.0, normal: float = 1.0, scale: float = 1.0):
    """The pbr() node graph inside an existing node tree; returns its Principled BSDF."""
    N, Lk = nt.nodes.new, nt.links.new
    bsdf = N("ShaderNodeBsdfPrincipled")
    tc = N("ShaderNodeTexCoord")
    mp = N("ShaderNodeMapping")
    s = 1.0 / (TILE.get(slug, 2.0) * scale)
    mp.inputs["Scale"].default_value = (s, s, s)
    Lk(tc.outputs["UV" if uv else "Object"], mp.inputs["Vector"])

    def tex(key, non_color):
        p = _map(slug, key)
        if p is None:
            return None
        t = N("ShaderNodeTexImage")
        t.image = _img(p, non_color)
        if not uv:
            t.projection = "BOX"
            t.projection_blend = 0.2
        Lk(mp.outputs["Vector"], t.inputs["Vector"])
        return t

    d = tex("diff", False)
    hsv = N("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value = sat
    hsv.inputs["Value"].default_value = value
    Lk(d.outputs["Color"], hsv.inputs["Color"])
    mul = N("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    mul.inputs["B"].default_value = (*tint, 1.0)
    Lk(hsv.outputs["Color"], mul.inputs["A"])
    Lk(mul.outputs["Result"], bsdf.inputs["Base Color"])
    r = tex("rough", True)
    if r is not None:
        add = N("ShaderNodeMath")
        add.operation = "ADD"
        add.use_clamp = True
        add.inputs[1].default_value = rough_add
        Lk(r.outputs["Color"], add.inputs[0])
        Lk(add.outputs[0], bsdf.inputs["Roughness"])
    n = tex("nor_gl", True)
    if n is not None:
        nm = N("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = normal
        Lk(n.outputs["Color"], nm.inputs["Color"])
        Lk(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return bsdf


def flat(name: str, color, rough: float = 0.6, metal: float = 0.0, emit=None, emit_strength: float = 0.0,
         transmission: float = 0.0, noise: float = 0.0, noise_scale: float = 6.0) -> bpy.types.Material:
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = _flat_nodes(nt, color, rough=rough, metal=metal, emit=emit, emit_strength=emit_strength, transmission=transmission,
                       noise=noise, noise_scale=noise_scale)
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def _flat_nodes(nt, color, rough: float = 0.6, metal: float = 0.0, emit=None, emit_strength: float = 0.0,
                transmission: float = 0.0, noise: float = 0.0, noise_scale: float = 6.0):
    """The flat() node graph inside an existing node tree; returns its Principled BSDF."""
    N, Lk = nt.nodes.new, nt.links.new
    bsdf = N("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if transmission:
        bsdf.inputs["Transmission Weight"].default_value = transmission
        bsdf.inputs["IOR"].default_value = 1.45
    if emit is not None:
        bsdf.inputs["Emission Color"].default_value = (*emit, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emit_strength
    if noise:
        tc, nz, ramp = N("ShaderNodeTexCoord"), N("ShaderNodeTexNoise"), N("ShaderNodeMix")
        nz.inputs["Scale"].default_value = noise_scale
        nz.inputs["Detail"].default_value = 6.0
        Lk(tc.outputs["Object"], nz.inputs["Vector"])
        ramp.data_type = "RGBA"
        ramp.inputs["A"].default_value = tuple(c * (1 - noise) for c in color) + (1.0,)
        ramp.inputs["B"].default_value = tuple(min(c * (1 + noise), 1.0) for c in color) + (1.0,)
        Lk(nz.outputs["Fac"], ramp.inputs["Factor"])
        Lk(ramp.outputs["Result"], bsdf.inputs["Base Color"])
    return bsdf


def by_normal(name: str, up, down, z_threshold: float) -> bpy.types.Material:
    """One material, two surfaces split by the world-space normal (objects sit at the identity transform):
    faces with normal z > z_threshold get `up`, the rest `down`. up / down = ("pbr" | "flat", args, kwargs)."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N, Lk = nt.nodes.new, nt.links.new
    out = N("ShaderNodeOutputMaterial")
    b = [(_pbr_nodes if kind == "pbr" else _flat_nodes)(nt, *a, **kw) for kind, a, kw in (up, down)]
    geo, sep, gt, mix = N("ShaderNodeNewGeometry"), N("ShaderNodeSeparateXYZ"), N("ShaderNodeMath"), N("ShaderNodeMixShader")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = z_threshold
    Lk(geo.outputs["Normal"], sep.inputs["Vector"])
    Lk(sep.outputs["Z"], gt.inputs[0])
    Lk(gt.outputs[0], mix.inputs["Fac"])
    Lk(b[1].outputs[0], mix.inputs[1])
    Lk(b[0].outputs[0], mix.inputs[2])
    Lk(mix.outputs[0], out.inputs["Surface"])
    return mat


def painting_material() -> bpy.types.Material:
    """A small framed landscape (procedural: sky / far hills / meadow bands, no texture)."""
    mat = bpy.data.materials.get("CABIN_extra_painting") or bpy.data.materials.new("CABIN_extra_painting")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N, Lk = nt.nodes.new, nt.links.new
    out, bsdf = N("ShaderNodeOutputMaterial"), N("ShaderNodeBsdfPrincipled")
    Lk(bsdf.outputs[0], out.inputs["Surface"])
    tc, sep, nz, add, ramp = N("ShaderNodeTexCoord"), N("ShaderNodeSeparateXYZ"), N("ShaderNodeTexNoise"), N("ShaderNodeMath"), N("ShaderNodeValToRGB")
    Lk(tc.outputs["Generated"], sep.inputs["Vector"])
    nz.inputs["Scale"].default_value = 3.0
    nz.inputs["Detail"].default_value = 4.0
    Lk(tc.outputs["Generated"], nz.inputs["Vector"])
    add.operation = "MULTIPLY_ADD"
    add.inputs[1].default_value = 0.18
    Lk(nz.outputs["Fac"], add.inputs[0])
    Lk(sep.outputs["Z"], add.inputs[2])
    el = ramp.color_ramp.elements
    el[0].position, el[0].color = 0.12, (0.06, 0.09, 0.03, 1)
    el[1].position, el[1].color = 0.95, (0.42, 0.52, 0.62, 1)
    for pos, col in ((0.42, (0.14, 0.2, 0.06, 1)), (0.55, (0.1, 0.13, 0.12, 1)), (0.7, (0.55, 0.58, 0.55, 1))):
        e = el.new(pos)
        e.color = col
    Lk(add.outputs[0], ramp.inputs["Fac"])
    Lk(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.7
    return mat


def rug_material() -> bpy.types.Material:
    mat = bpy.data.materials.get("CABIN_rug") or bpy.data.materials.new("CABIN_rug")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N, Lk = nt.nodes.new, nt.links.new
    out, bsdf = N("ShaderNodeOutputMaterial"), N("ShaderNodeBsdfPrincipled")
    Lk(bsdf.outputs[0], out.inputs["Surface"])
    tc, wave, ramp = N("ShaderNodeTexCoord"), N("ShaderNodeTexWave"), N("ShaderNodeValToRGB")
    wave.inputs["Scale"].default_value = 2.2
    wave.inputs["Distortion"].default_value = 1.5
    wave.bands_direction = "Y"
    Lk(tc.outputs["Object"], wave.inputs["Vector"])
    el = ramp.color_ramp.elements
    el[0].color = (0.25, 0.05, 0.03, 1)
    el[1].color = (0.55, 0.38, 0.18, 1)
    e = el.new(0.5)
    e.color = (0.12, 0.10, 0.08, 1)
    Lk(wave.outputs["Fac"], ramp.inputs["Fac"])
    Lk(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.95
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.4
    return mat


def material_table() -> dict:
    return {
        "log": pbr("CABIN_log", "wood_trunk_wall", uv=True, tint=(1.0, 0.92, 0.82), value=1.15),
        "log_post": pbr("CABIN_log_post", "wood_trunk_wall", tint=(1.0, 0.92, 0.82), value=1.1),
        "firewood": pbr("CABIN_firewood", "wood_trunk_wall", uv=True, tint=(1.05, 0.95, 0.85), value=1.25, scale=0.5),
        "stone": pbr("CABIN_stone", "rustic_stone_wall"),
        "slate": pbr("CABIN_slate", "roof_slates_02", tint=(0.55, 0.57, 0.6), sat=0.6, value=0.75),
        "floor_planks": pbr("CABIN_floor", "old_wood_floor", value=1.25),
        "deck": pbr("CABIN_deck", "wood_floor_deck", sat=0.45, value=0.8, tint=(0.95, 0.88, 0.8), rough_add=0.15),
        "planks": pbr("CABIN_planks", "raw_plank_wall", sat=0.7, value=0.75),
        "trim": pbr("CABIN_trim", "raw_plank_wall", sat=0.5, value=0.35, tint=(0.75, 0.65, 0.55)),
        "door": pbr("CABIN_door", "raw_plank_wall", sat=0.8, value=0.32, tint=(0.85, 0.62, 0.42)),
        "endgrain": pbr("CABIN_endgrain", "old_wood_floor", value=1.6, tint=(1.1, 0.95, 0.75)),
        "glass": flat("CABIN_glass", (0.85, 0.9, 0.88), rough=0.03, transmission=1.0),
        "soot": flat("CABIN_soot", (0.03, 0.025, 0.02), rough=0.95, noise=0.4),
        "embers": flat("CABIN_embers", (0.1, 0.03, 0.01), rough=0.9, emit=(1.0, 0.32, 0.05), emit_strength=6.0),
        "concrete": flat("CABIN_concrete", (0.36, 0.35, 0.33), rough=0.85, noise=0.18, noise_scale=3.0),
        "steel": flat("CABIN_steel", (0.55, 0.56, 0.58), rough=0.35, metal=1.0),
        "iron": flat("CABIN_iron", (0.06, 0.06, 0.06), rough=0.5, metal=1.0),
        "rubber_mat": flat("CABIN_rubber", (0.04, 0.04, 0.045), rough=0.9, noise=0.2),
        "safety_yellow": flat("CABIN_safety_yellow", (0.85, 0.6, 0.02), rough=0.6),
        "charger": flat("CABIN_charger", (0.12, 0.13, 0.14), rough=0.45),
        "charger_light": flat("CABIN_charger_light", (0.05, 0.4, 0.1), rough=0.3, emit=(0.1, 1.0, 0.25), emit_strength=8.0),
        "bin_blue": flat("CABIN_bin_blue", (0.03, 0.15, 0.55), rough=0.45),
        "bin_grey": flat("CABIN_bin_grey", (0.18, 0.18, 0.18), rough=0.5),
        "bin_green": flat("CABIN_bin_green", (0.05, 0.3, 0.07), rough=0.45),
        "label": flat("CABIN_label", (0.92, 0.92, 0.9), rough=0.6),
        "rug": rug_material(),
        "blanket": flat("CABIN_blanket", (0.35, 0.06, 0.05), rough=0.95, noise=0.15, noise_scale=20.0),
        "linen": flat("CABIN_linen", (0.75, 0.72, 0.65), rough=0.9),
        "cat_bed": flat("CABIN_cat_bed", (0.45, 0.3, 0.18), rough=0.95, noise=0.2, noise_scale=30.0),
        "sisal": flat("CABIN_sisal", (0.62, 0.5, 0.32), rough=0.95, noise=0.35, noise_scale=60.0),
        "candle": flat("CABIN_candle", (0.9, 0.85, 0.72), rough=0.5, emit=(1.0, 0.6, 0.25), emit_strength=2.0),
        # finishing polish (visual only; see MATERIAL_OVERRIDES / finishing_polish_parts)
        "slate_sarking": by_normal("CABIN_extra_slate_sarking",  # roof slabs: slate on top, sawn sarking boards underneath
                                   ("pbr", ("roof_slates_02",), dict(tint=(0.55, 0.57, 0.6), sat=0.6, value=0.75)),
                                   ("pbr", ("raw_plank_wall",), dict(sat=0.65, value=0.42, tint=(0.95, 0.8, 0.62))), -0.3),
        "annex_slab": by_normal("CABIN_extra_annex_slab",  # annex floor: sealed dark concrete on top, a stone plinth like the cabin footing
                                ("flat", ((0.105, 0.1, 0.092),), dict(rough=0.7, noise=0.22, noise_scale=2.5)),
                                ("pbr", ("rustic_stone_wall",), dict(value=0.85)), 0.5),
        "annex_planks": pbr("CABIN_extra_annex_planks", "raw_plank_wall", sat=0.75, value=0.46, tint=(0.92, 0.76, 0.6)),
        "painting": painting_material(),
        "ceramic": flat("CABIN_extra_ceramic", (0.42, 0.37, 0.29), rough=0.35, noise=0.1, noise_scale=12.0),  # round 2: darker glaze
        "crock": flat("CABIN_extra_crock", (0.2, 0.11, 0.055), rough=0.4, noise=0.15, noise_scale=10.0),
        "enamel": flat("CABIN_extra_enamel", (0.03, 0.14, 0.09), rough=0.25),
        "doormat": flat("CABIN_extra_doormat", (0.2, 0.14, 0.08), rough=0.95, noise=0.35, noise_scale=40.0),
    }


# --------------------------------------------------------------------------- finishing visual polish (no manifest change)

FINISHING_VERSION = "1.0"
# per-part material overrides: the cabin part list (and so the physics inputs) stays byte-identical
MATERIAL_OVERRIDES = {
    "CABIN_annex_floor_01": "annex_slab",          # the pale concrete plinth / floor strip (cabin limitation)
    "CABIN_roof_N_01": "slate_sarking",            # the slate back face seen from inside (cabin limitation)
    "CABIN_roof_S_01": "slate_sarking",
    "CABIN_porch_roof_01": "slate_sarking",
    "CABIN_annex_roof_01": "slate_sarking",
}
MATERIAL_OVERRIDE_PREFIX = {"CABIN_annex_wall_": "annex_planks"}  # stain the annex boards toward the log tone
# round 2: the 120 W annex area light (2.1 m above an 8 m2 room) blew out the floor and back wall in daylight; same
# colour (4000 K) and position, lower power. Visual only (lights are not in the physics model).
LIGHT_WATTS = {"CABIN_annex_light_01": 45.0}
TRIM_PROUD_M = 0.004  # trim on a wall face stands this far out (below the physics 5 mm collider-coverage tolerance)


def finishing_material_key(p: dict) -> str:
    if p["name"] in MATERIAL_OVERRIDES:
        return MATERIAL_OVERRIDES[p["name"]]
    for pre, key in MATERIAL_OVERRIDE_PREFIX.items():
        if p["name"].startswith(pre):
            return key
    return p["material"]


def finishing_polish_parts(man: dict) -> list[dict]:
    """finishing visual-only parts (sf_physics none, never colliders, not in cabin_manifest.json). Placed from the manifest:
    trim on the annex east corners and eaves (above the 3.53 m door clear height), and small interior décor resting on
    existing furniture / hanging on walls inside the main cabin (no robot route enters it)."""
    parts = {q["name"]: q for q in man["parts"]}
    a = man["spec"]["annex"]
    zf = parts["CABIN_floor_main_01"]["center"][2] + parts["CABIN_floor_main_01"]["size"][2] / 2
    roof = np.asarray(parts["CABIN_annex_roof_01"]["corners"])
    x0r, x1r = roof[:, 0].min(), roof[:, 0].max()
    y1r = roof[:, 1].max()
    z_hi, z_lo = roof[roof[:, 0] == x0r, 2].max(), roof[roof[:, 0] == x1r, 2].max()
    wn = parts["CABIN_annex_wall_N_01"]
    zw0, zw1 = wn["center"][2] - wn["size"][2] / 2, z_lo - 0.12
    out = []

    def box(name, group, mat, center, size, pitch=0.0):
        out.append({"name": f"CABIN_extra_{name}", "group": group, "material": mat, "kind": "box", "center": [float(c) for c in center],
                    "size": [float(c) for c in size], "pitch": float(pitch), "collider": False, "physical": False})

    def cyl(name, group, mat, center, r, h):
        out.append({"name": f"CABIN_extra_{name}", "group": group, "material": mat, "kind": "cyl", "center": [float(c) for c in center],
                    "r": float(r), "h": float(h), "collider": False, "physical": False})

    def lathe(name, group, mat, center, profile):  # r / h = bounding cylinder (for the clearance test)
        out.append({"name": f"CABIN_extra_{name}", "group": group, "material": mat, "kind": "lathe", "center": [float(c) for c in center],
                    "profile": [[float(r), float(z)] for r, z in profile], "r": float(max(r for r, _ in profile)),
                    "h": float(max(z for _, z in profile)), "collider": False, "physical": False})

    def jar(r, h):  # body, shoulder, neck, closed top
        return [(0.0, 0.0), (r * 0.85, 0.0), (r, 0.03), (r, h * 0.78), (r * 0.72, h * 0.9), (r * 0.62, h * 0.92), (r * 0.62, h), (0.0, h)]

    # annex: corner boards on the two free (east) corners, 0.12 m wide on each face, TRIM_PROUD_M proud
    t, w, zc, hz = TRIM_PROUD_M, 0.12, (zw0 + zw1) / 2, zw1 - zw0
    for k, sy in enumerate((1.0, -1.0)):
        yc = sy * a["ymax"]
        box(f"annex_corner_E_{k + 1:02d}", "Utility", "trim", (a["xmax"] + t / 2, yc - sy * w / 2, zc), (t, w, hz))
        box(f"annex_corner_{'N' if sy > 0 else 'S'}_{k + 1:02d}", "Utility", "trim", (a["xmax"] - w / 2, yc + sy * t / 2, zc), (w, t, hz))
    # annex eaves: fascia under the east eave, barge boards under the two rakes (above the 3.53 m door clear height)
    box("annex_fascia_E_01", "Utility", "trim", (x1r + 0.0125, 0.0, z_lo - 0.08), (0.025, 2 * y1r + 0.05, 0.2))
    pitch = math.degrees(math.atan2(z_hi - z_lo, x1r - x0r))
    for k, sy in enumerate((1.0, -1.0)):
        box(f"annex_barge_{k + 1:02d}", "Utility", "trim", ((x0r + x1r) / 2, sy * (y1r + 0.0125), (z_hi + z_lo) / 2 - 0.08),
            (math.hypot(x1r - x0r, z_hi - z_lo), 0.025, 0.2), pitch)
    # main cabin interior: a framed landscape on the south wall between window_SW and the front door
    yi = -(parts["CABIN_wallcol_S_01"]["center"][1] * -1 - parts["CABIN_wallcol_S_01"]["size"][1] / 2)  # inner face y
    box("picture_frame_01", "Interior", "trim", (-0.97, yi + 0.015, zf + 1.42), (0.62, 0.03, 0.47))
    box("picture_canvas_01", "Interior", "painting", (-0.97, yi + 0.032, zf + 1.42), (0.52, 0.004, 0.37))
    # kitchenette: pot and kettle on the counter, a cutting board, jars on the shelf (clear of window_NE)
    kt = parts["CABIN_kitchen_top_01"]
    zk = kt["center"][2] + kt["size"][2] / 2
    cyl("pot_01", "Interior", "iron", (2.35, 1.86, zk), 0.12, 0.13)
    cyl("pot_lid_01", "Interior", "iron", (2.35, 1.86, zk + 0.13), 0.125, 0.012)
    cyl("kettle_01", "Interior", "enamel", (2.68, 1.97, zk), 0.085, 0.15)
    box("cutting_board_01", "Interior", "endgrain", (1.15, 1.9, zk + 0.01), (0.42, 0.28, 0.02))
    sh = parts["CABIN_kitchen_shelf_01"]
    zs = sh["center"][2] + sh["size"][2] / 2
    for k, (x, r, h, m) in enumerate(((0.86, 0.045, 0.15, "ceramic"), (0.98, 0.05, 0.11, "crock"), (1.1, 0.04, 0.17, "ceramic"),
                                      (2.3, 0.05, 0.12, "crock"), (2.43, 0.045, 0.16, "ceramic"), (2.56, 0.04, 0.1, "crock"))):
        lathe(f"jar_{k + 1:02d}", "Interior", m, (x, sh["center"][1], zs), jar(r, h))
    # dining table: a bowl and a jug; mantel: a clock and two jars; a mat inside the front door
    dt = parts["CABIN_dining_top_01"]
    zd = dt["center"][2] + dt["size"][2] / 2
    lathe("bowl_01", "Interior", "crock", (1.65, 0.75, zd), [(0.0, 0.0), (0.06, 0.0), (0.105, 0.03), (0.125, 0.07), (0.118, 0.072),
                                                              (0.098, 0.035), (0.055, 0.01), (0.0, 0.01)])
    lathe("jug_01", "Interior", "ceramic", (2.2, 0.58, zd), [(0.0, 0.0), (0.05, 0.0), (0.062, 0.06), (0.058, 0.13), (0.04, 0.17),
                                                             (0.044, 0.2), (0.0, 0.195)])
    mt = parts["CABIN_mantel_01"]
    zm = mt["center"][2] + mt["size"][2] / 2
    box("mantel_clock_01", "Interior", "door", (mt["center"][0], -0.5, zm + 0.11), (0.12, 0.22, 0.22))
    lathe("mantel_jar_01", "Interior", "ceramic", (mt["center"][0], 0.48, zm), jar(0.04, 0.14))
    lathe("mantel_jar_02", "Interior", "crock", (mt["center"][0], 0.64, zm), jar(0.035, 0.1))
    box("door_mat_01", "Interior", "doormat", (0.0, yi + 0.4, zf + 0.006), (0.8, 0.5, 0.012))
    return out


# --------------------------------------------------------------------------- meshes


def _mesh_object(name: str, verts, faces, mat, col, uvs=None, smooth=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    if uvs is not None:
        uvl = me.uv_layers.new(name="UVMap")
        vi = np.zeros(len(me.loops), dtype=np.int32)
        me.loops.foreach_get("vertex_index", vi)
        uvl.data.foreach_set("uv", np.asarray(uvs, dtype=np.float32)[vi].ravel())
    me.validate(verbose=False)
    me.update()
    if smooth:
        try:
            me.shade_smooth()
        except AttributeError:
            pass
    if mat is not None:
        me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    col.objects.link(o)
    return o


def box_geom(center, size, yaw=0.0, pitch=0.0):
    sx, sy, sz = (s / 2 for s in size)
    V = np.array([[x, y, z] for z in (-sz, sz) for y in (-sy, sy) for x in (-sx, sx)], dtype=np.float64)
    R = np.array(Matrix.Rotation(math.radians(yaw), 3, "Z") @ Matrix.Rotation(math.radians(pitch), 3, "Y"))
    V = V @ R.T + np.asarray(center)
    F = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    return V, F


def log_geom(axis, a0, a1, c, z, r, seg=16):
    V, F, UV = [], [], []
    ang = np.linspace(0, 2 * np.pi, seg + 1)
    for t, a in enumerate((a0, a1)):
        for k, th in enumerate(ang):
            u, w = r * math.cos(th), r * math.sin(th)
            V.append((a, c + u, z + w) if axis == "x" else (c + u, a, z + w))
            UV.append((k / seg * 2 * math.pi * r, a))
    n = seg + 1
    for k in range(seg):
        F.append((k, k + 1, n + k + 1, n + k))
    # end caps (fans; the ends show cut end-grain with the same material)
    for t in (0, 1):
        cidx = len(V)
        a = (a0, a1)[t]
        V.append((a, c, z) if axis == "x" else (c, a, z))
        UV.append((0.0, a))
        for k in range(seg):
            i0, i1 = t * n + k, t * n + k + 1
            F.append((cidx, i1, i0) if t == 0 else (cidx, i0, i1))
    return V, F, UV


def cyl_geom(center, r, h, seg=24):
    cx, cy, cz = center
    V = [(cx + r * math.cos(2 * math.pi * k / seg), cy + r * math.sin(2 * math.pi * k / seg), cz + dz) for dz in (0.0, h) for k in range(seg)]
    F = [(k, (k + 1) % seg, seg + (k + 1) % seg, seg + k) for k in range(seg)]
    F += [tuple(range(seg - 1, -1, -1)), tuple(range(seg, 2 * seg))]
    return V, F


def torus_geom(center, R, r, seg=32, rs=10):
    cx, cy, cz = center
    V, F = [], []
    for i in range(seg):
        a = 2 * math.pi * i / seg
        for j in range(rs):
            b = 2 * math.pi * j / rs
            V.append((cx + (R + r * math.cos(b)) * math.cos(a), cy + (R + r * math.cos(b)) * math.sin(a), cz + r * math.sin(b)))
    for i in range(seg):
        for j in range(rs):
            F.append((i * rs + j, ((i + 1) % seg) * rs + j, ((i + 1) % seg) * rs + (j + 1) % rs, i * rs + (j + 1) % rs))
    return V, F


def slab_geom(corners, t):
    top = np.asarray(corners, dtype=np.float64)
    n = np.cross(top[1] - top[0], top[3] - top[0])
    n = n / np.linalg.norm(n)
    if n[2] < 0:
        n = -n
    bot = top - n * t
    V = np.vstack([top, bot])
    F = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    return V, F


def lathe_geom(center, profile, seg=24):
    """A turned shape from an (r, z) profile (z above the base centre); r = 0 ends become a fan to the axis."""
    cx, cy, cz = center
    V, F, rings = [], [], []
    for r, z in profile:
        if r <= 1e-9:
            rings.append([len(V)])
            V.append((cx, cy, cz + z))
        else:
            rings.append(list(range(len(V), len(V) + seg)))
            V += [(cx + r * math.cos(2 * math.pi * k / seg), cy + r * math.sin(2 * math.pi * k / seg), cz + z) for k in range(seg)]
    for a, b in zip(rings[:-1], rings[1:]):
        for k in range(seg):
            k1 = (k + 1) % seg
            if len(a) == 1:
                F.append((a[0], b[k1], b[k]))
            elif len(b) == 1:
                F.append((a[k], a[k1], b[0]))
            else:
                F.append((a[k], a[k1], b[k1], b[k]))
    return V, F


def wedge_geom(p):
    x0, x1, y0, y1, zh, zl, zb = p["x0"], p["x1"], p["y0"], p["y1"], p["z_hi"], p["z_lo"], p["z_base"]
    V = [(x0, y0, zb), (x1, y0, zb), (x1, y1, zb), (x0, y1, zb), (x0, y0, zh), (x1, y0, zl), (x1, y1, zl), (x0, y1, zh)]
    F = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (3, 0, 4, 7), (1, 2, 6, 5)]
    return V, F


# --------------------------------------------------------------------------- props


def prop_source(slug: str, root: bpy.types.Collection) -> bpy.types.Collection:
    name = f"SRC_CABIN_PROP_{slug}"
    col = bpy.data.collections.get(name)
    if col is not None:
        return col
    col = bpy.data.collections.new(name)
    root.children.link(col)
    path = DL / slug / f"{slug}_2k.blend"
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        dst.objects = [n for n in src.objects if "stash" not in n.lower()]  # skip Poly Haven helper meshes
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for o in dst.objects:
        if o is None:
            continue
        col.objects.link(o)
        if o.type == "MESH":
            M = np.array(o.matrix_world)
            co = np.zeros(len(o.data.vertices) * 3)
            o.data.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
            lo, hi = np.minimum(lo, co.min(0)), np.maximum(hi, co.max(0))
    col.instance_offset = (float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2), float(lo[2]))
    col["sf_dims_m"] = [float(v) for v in hi - lo]
    col["sf_source"] = f"poly_haven/{slug} (CC0)"
    return col


# --------------------------------------------------------------------------- build


def build(man: dict, groups: dict, prop_root: bpy.types.Collection) -> dict:
    mats = material_table()
    made = {"meshes": 0, "props": 0, "lights": 0, "labels": 0, "tris": 0}
    polish = finishing_polish_parts(man)
    made["finishing_polish_parts"] = [{k: p[k] for k in ("name", "group", "material", "kind", "center", "size", "pitch", "r", "h", "profile") if k in p}
                               for p in polish]
    made["finishing_material_overrides"] = {p["name"]: finishing_material_key(p) for p in man["parts"] if finishing_material_key(p) != p["material"]}
    made["finishing_version"] = FINISHING_VERSION
    made["finishing_light_overrides_w"] = {k: [next(p["watts"] for p in man["parts"] if p["name"] == k), v] for k, v in LIGHT_WATTS.items()}
    for p in [*man["parts"], *polish]:
        if p.get("collider_only"):
            continue
        col = groups[p["group"]]
        k = p["kind"]
        mat = mats.get(finishing_material_key(p))
        o = None
        if k == "box":
            V, F = box_geom(p["center"], p["size"], p.get("yaw", 0.0), p.get("pitch", 0.0))
            o = _mesh_object(p["name"], V, F, mat, col)
        elif k == "log":
            V, F, UV = log_geom(p["axis"], p["a0"], p["a1"], p["c"], p["z"], p["r"])
            o = _mesh_object(p["name"], V, F, mat, col, uvs=UV, smooth=True)
        elif k == "wedge":
            V, F = wedge_geom(p)
            o = _mesh_object(p["name"], V, F, mat, col)
        elif k == "slab":
            V, F = slab_geom(p["corners"], p["thickness"])
            o = _mesh_object(p["name"], V, F, mat, col)
        elif k == "cyl":
            V, F = cyl_geom(p["center"], p["r"], p["h"])
            o = _mesh_object(p["name"], V, F, mat, col, smooth=False)
        elif k == "lathe":
            V, F = lathe_geom(p["center"], p["profile"])
            o = _mesh_object(p["name"], V, F, mat, col, smooth=True)
        elif k == "torus":
            V, F = torus_geom(p["center"], p["R"], p["r"])
            o = _mesh_object(p["name"], V, F, mat, col, smooth=True)
        elif k == "prop":
            src = prop_source(p["slug"], prop_root)
            o = bpy.data.objects.new(p["name"], None)
            o.instance_type = "COLLECTION"
            o.instance_collection = src
            o.location = Vector(p["location"])
            o.rotation_euler = (0.0, math.radians(p.get("tilt", 0.0)), math.radians(p.get("yaw", 0.0)))
            col.objects.link(o)
            o["sf_slug"] = p["slug"]
            made["props"] += 1
        elif k == "light":
            ld = bpy.data.lights.new(p["name"], p["type"])
            ld.color = kelvin_rgb(p["kelvin"])
            ld.energy = LIGHT_WATTS.get(p["name"], p["watts"])
            if p["type"] == "AREA":
                ld.size = p.get("size", 1.0)
            else:
                ld.shadow_soft_size = p.get("radius", 0.05)
            o = bpy.data.objects.new(p["name"], ld)
            o.location = Vector(p["location"])
            col.objects.link(o)
            made["lights"] += 1
        elif k == "label":
            cu = bpy.data.curves.new(p["name"], "FONT")
            cu.body = p["text"]
            cu.size = p["size"]
            cu.align_x = "CENTER"
            cu.extrude = 0.002
            o = bpy.data.objects.new(p["name"], cu)
            o.location = Vector(p["location"])
            o.rotation_euler = (math.radians(90.0), 0.0, math.radians(p.get("yaw", 0.0)))
            o.data.materials.append(flat("CABIN_label_ink", (0.02, 0.02, 0.02), rough=0.5))
            col.objects.link(o)
            plate_V, plate_F = box_geom((p["location"][0], p["location"][1] - 0.004, p["location"][2] + 0.02), (0.42, 0.006, 0.12))
            _mesh_object(p["name"] + "_plate", plate_V, plate_F, mats["label"], col)
            made["labels"] += 1
        if o is not None:
            o["sf_id"] = p["name"]
            o["sf_class"] = "cabin"
            o["sf_semantic_id"] = 60 if p["group"] == "Exterior" else (61 if p["group"] == "Interior" else 62)
            o["sf_physics"] = "collider (physics, cabin_manifest.json)" if p.get("collider") else "none"
            o["sf_group"] = p["group"]
            if p["name"].startswith("CABIN_extra_"):
                o["sf_finishing_polish"] = FINISHING_VERSION
            if o.type == "MESH":
                made["meshes"] += 1
                made["tris"] += sum(len(f.vertices) - 2 for f in o.data.polygons)
    return made
