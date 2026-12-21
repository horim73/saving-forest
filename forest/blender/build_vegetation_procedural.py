"""Procedural vegetation assets (isolated library; CC0 by construction + existing CC0 atlases).

Run (headless):
    "$BLENDER" -b --factory-startup --disable-autoexec --python forest/blender/build_vegetation_procedural.py

Builds exactly the variants of forest.worldgen.vegetation.procedural_variants (names, nominal heights / radii):
    litter_{birch,beech,needle}_cNN  3D litter clusters: dead-leaf cards cut from the ambientCG LeafSet006 / LeafSet024
                                     atlases (tree library downloads) and dead needle-twig cards from the tree library spruce shoot atlas
    grass_{lawn,woodland,tussock}_vNN opaque tapered grass blades (no alpha), colour from blade attributes
    moss_patch_vNN                   patches assembled from the plant-library moss strands (vegetation.blend)
    hazel_vNN                        multi-stem hazel-like shrubs: arching stems, irregular side branches and twigs,
                                     leaf cards (LeafSet024) only along the twigs (no spherical crowns)
    bramble_vNN                      arching cane mounds with trifoliate leaf clusters (LeafSet024, darker green)
Levels: L0, and L1 (about half the leaves, coarser tubes). Geometry is generated with numpy from fixed seeds
(sha256 of the variant name), so rebuilds are identical. Nothing in the world .blend, layout or physics is touched.
Outputs: forest/assets/library/vegetation_procedural.blend, forest/assets/vegetation_procedural_catalog.json
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from forest.worldgen.config import load_config  # noqa: E402
from forest.worldgen.vegetation import procedural_variants  # noqa: E402

OUT = REPO / "forest" / "assets" / "library" / "vegetation_procedural.blend"
CATALOG = REPO / "forest" / "assets" / "vegetation_procedural_catalog.json"
VEG_LIB = REPO / "forest" / "assets" / "library" / "vegetation.blend"
ACG = REPO / "forest" / "assets" / "downloads" / "ambientcg"
ATLAS_JSON = REPO / "forest" / "exports" / "trees" / "atlases"
SPRUCE_TEX = REPO / "forest" / "assets" / "library" / "textures"


def rng_for(name: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha256(f"c4-proc:{name}".encode()).hexdigest()[:16], 16))


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- mesh accumulation


class MeshAcc:
    def __init__(self):
        self.V, self.F, self.UV, self.M, self.attr = [], [], [], [], {}
        self.n = 0

    def add(self, verts, faces, uvs=None, mat=0, attrs=None):
        verts = np.asarray(verts, dtype=np.float64)
        self.V.append(verts)
        for f in faces:
            self.F.append([self.n + i for i in f])
            self.M.append(mat)
            self.UV.append([uvs[i] for i in f] if uvs is not None else [(0.0, 0.0)] * len(f))
        for k, v in (attrs or {}).items():
            self.attr.setdefault(k, []).append(np.broadcast_to(np.asarray(v, dtype=np.float64), (len(verts),)).copy())
        for k in self.attr:
            if attrs is None or k not in attrs:
                pass
        self.n += len(verts)

    def build(self, name: str, mats: list):
        V = np.concatenate(self.V) if self.V else np.zeros((0, 3))
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(v) for v in V], [], self.F)
        uv = me.uv_layers.new(name="UVMap")
        flat = [c for face in self.UV for corner in face for c in corner]
        uv.data.foreach_set("uv", flat)
        me.polygons.foreach_set("material_index", self.M)
        for k, parts in self.attr.items():
            vals = np.concatenate(parts)
            if len(vals) == len(V):
                a = me.attributes.new(k, "FLOAT", "POINT")
                a.data.foreach_set("value", vals.astype(np.float32))
        for m in mats:
            me.materials.append(m)
        me.update()
        return me


def tube(acc: MeshAcc, pts: np.ndarray, radii: np.ndarray, sides: int, mat: int, vscale: float = 1.0):
    """Tube along a polyline; parallel-transported frames."""
    pts = np.asarray(pts, dtype=np.float64)
    T = np.gradient(pts, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    up = np.array([0, 0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    N = np.cross(T[0], up)
    N /= np.linalg.norm(N)
    verts, uvs = [], []
    for k, (p, t, r) in enumerate(zip(pts, T, radii)):
        N = N - t * (N @ t)
        N /= np.linalg.norm(N) + 1e-12
        B = np.cross(t, N)
        for s in range(sides):
            a = 2 * math.pi * s / sides
            verts.append(p + r * (math.cos(a) * N + math.sin(a) * B))
            uvs.append((s / sides, k * vscale))
    faces = []
    for k in range(len(pts) - 1):
        for s in range(sides):
            a, b = k * sides + s, k * sides + (s + 1) % sides
            faces.append([a, b, b + sides, a + sides])
    acc.add(verts, faces, uvs, mat)


def leaf_card(acc: MeshAcc, leaf: dict, base: np.ndarray, axis: np.ndarray, normal: np.ndarray, L: float, mat: int,
              curl: float = 0.0, attrs=None):
    """Leaf polygon from an atlas analysis entry (s along the blade from the petiole, w across; in leaf lengths)."""
    axis = axis / np.linalg.norm(axis)
    side = np.cross(normal, axis)
    side /= np.linalg.norm(side) + 1e-12
    nrm = np.cross(axis, side)
    poly = np.asarray(leaf["poly_sw"])
    bu, au, su, lu = (np.asarray(leaf["base_uv"]), np.asarray(leaf["axis_uv"]), np.asarray(leaf["side_uv"]), leaf["length_uv"])
    verts, uvs = [], []
    for s, w in poly:
        verts.append(base + axis * s * L + side * w * L + nrm * curl * L * (s * s * 0.6 + abs(w) * 0.8))
        uv = bu + au * s * lu + su * w * lu
        uvs.append((float(uv[0]), float(uv[1])))
    n = len(poly)
    acc.add(verts, [[0, k, k + 1] for k in range(1, n - 1)], uvs, mat, attrs)


# --------------------------------------------------------------------------- materials


def _img(path: Path, colorspace: str):
    im = bpy.data.images.load(str(path), check_existing=True)
    im.colorspace_settings.name = colorspace
    return im


def mat_leaf(name, color_p, alpha_p, hue=0.5, sat=1.0, val=1.0, translucent=0.3, dead_palette=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tc = nt.nodes.new("ShaderNodeTexImage")
    tc.image = _img(color_p, "sRGB")
    ta = nt.nodes.new("ShaderNodeTexImage")
    ta.image = _img(alpha_p, "Non-Color")
    tint = nt.nodes.new("ShaderNodeAttribute")
    tint.attribute_type = "INSTANCER"
    tint.attribute_name = "veg_tint"
    if dead_palette:
        bw = nt.nodes.new("ShaderNodeRGBToBW")
        nt.links.new(tc.outputs["Color"], bw.inputs[0])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        cr = ramp.color_ramp
        cr.elements[0].position, cr.elements[0].color = 0.0, (*dead_palette[0], 1)
        cr.elements[1].position, cr.elements[1].color = 1.0, (*dead_palette[-1], 1)
        for k, c in enumerate(dead_palette[1:-1], start=1):
            e = cr.elements.new(k / (len(dead_palette) - 1))
            e.color = (*c, 1)
        nt.links.new(tint.outputs["Fac"], ramp.inputs[0])
        mul = nt.nodes.new("ShaderNodeMix")
        mul.data_type = "RGBA"
        mul.blend_type = "MULTIPLY"
        mul.inputs[0].default_value = 1.0
        lum = nt.nodes.new("ShaderNodeMath")
        lum.operation = "MULTIPLY_ADD"
        lum.inputs[1].default_value = 2.2
        lum.inputs[2].default_value = 0.35
        nt.links.new(bw.outputs[0], lum.inputs[0])
        comb = nt.nodes.new("ShaderNodeCombineColor")
        for k in range(3):
            nt.links.new(lum.outputs[0], comb.inputs[k])
        nt.links.new(ramp.outputs["Color"], mul.inputs[6])
        nt.links.new(comb.outputs[0], mul.inputs[7])
        col = mul.outputs[2]
    else:
        hs = nt.nodes.new("ShaderNodeHueSaturation")
        h = nt.nodes.new("ShaderNodeMath")
        h.operation = "MULTIPLY_ADD"
        h.inputs[1].default_value = 0.05
        h.inputs[2].default_value = hue - 0.025
        nt.links.new(tint.outputs["Fac"], h.inputs[0])
        nt.links.new(h.outputs[0], hs.inputs["Hue"])
        hs.inputs["Saturation"].default_value = sat
        v = nt.nodes.new("ShaderNodeMath")
        v.operation = "MULTIPLY_ADD"
        v.inputs[1].default_value = 0.3 * val
        v.inputs[2].default_value = 0.85 * val
        nt.links.new(tint.outputs["Fac"], v.inputs[0])
        nt.links.new(v.outputs[0], hs.inputs["Value"])
        nt.links.new(tc.outputs["Color"], hs.inputs["Color"])
        col = hs.outputs["Color"]
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.6
    nt.links.new(col, bsdf.inputs["Base Color"])
    tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(col, tr.inputs["Color"])
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = translucent
    nt.links.new(bsdf.outputs[0], mix.inputs[1])
    nt.links.new(tr.outputs[0], mix.inputs[2])
    tp = nt.nodes.new("ShaderNodeBsdfTransparent")
    am = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(ta.outputs["Color"], am.inputs[0])
    nt.links.new(tp.outputs[0], am.inputs[1])
    nt.links.new(mix.outputs[0], am.inputs[2])
    nt.links.new(am.outputs[0], out.inputs["Surface"])
    return m


def mat_grass(name, base, tip, dry):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    av = nt.nodes.new("ShaderNodeAttribute")
    av.attribute_name = "blade_v"
    ar = nt.nodes.new("ShaderNodeAttribute")
    ar.attribute_name = "blade_rand"
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*base, 1)
    ramp.color_ramp.elements[1].color = (*tip, 1)
    nt.links.new(av.outputs["Fac"], ramp.inputs[0])
    mixd = nt.nodes.new("ShaderNodeMix")
    mixd.data_type = "RGBA"
    nt.links.new(ar.outputs["Fac"], mixd.inputs[0])
    nt.links.new(ramp.outputs["Color"], mixd.inputs[6])
    mixd.inputs[7].default_value = (*dry, 1)
    pw = nt.nodes.new("ShaderNodeMath")
    pw.operation = "POWER"
    pw.inputs[1].default_value = 2.5  # v2: more dry / yellowing blades
    nt.links.new(ar.outputs["Fac"], pw.inputs[0])
    nt.links.new(pw.outputs[0], mixd.inputs[0])
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.55
    nt.links.new(mixd.outputs[2], bsdf.inputs["Base Color"])
    tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(mixd.outputs[2], tr.inputs["Color"])
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = 0.3
    nt.links.new(bsdf.outputs[0], mix.inputs[1])
    nt.links.new(tr.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return m


def mat_bark(name, rgb):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 40.0
    mixc = nt.nodes.new("ShaderNodeMix")
    mixc.data_type = "RGBA"
    mixc.inputs[6].default_value = (*rgb, 1)
    mixc.inputs[7].default_value = (*(c * 0.6 for c in rgb), 1)
    nt.links.new(noise.outputs["Fac"], mixc.inputs[0])
    nt.links.new(mixc.outputs[2], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.8
    return m


# --------------------------------------------------------------------------- generators


def gen_litter(name, kind, rng, leaves, level):
    acc = MeshAcc()
    R = 0.11
    n = {"birch": (5, 8), "beech": (4, 7), "needle": (3, 5)}[kind]
    count = int(rng.integers(n[0], n[1] + 1))
    if level == 1:
        count = max(2, count // 2)
    for k in range(count):
        leaf = leaves[int(rng.integers(len(leaves)))]
        L = {"birch": rng.uniform(0.045, 0.07), "beech": rng.uniform(0.06, 0.095), "needle": rng.uniform(0.07, 0.12)}[kind]
        a = rng.uniform(0, 2 * math.pi)
        rr = R * math.sqrt(rng.uniform(0, 1))
        base = np.array([rr * math.cos(a), rr * math.sin(a), 0.002 + 0.004 * k])
        yaw = rng.uniform(0, 2 * math.pi)
        tilt = rng.uniform(0, 0.25)
        axis = np.array([math.cos(yaw), math.sin(yaw), rng.uniform(-0.15, 0.25)])
        normal = np.array([tilt * math.cos(yaw + 1.3), tilt * math.sin(yaw + 1.3), 1.0])
        leaf_card(acc, leaf, base, axis, normal, L, 0, curl=rng.uniform(0.05, 0.25) * (0.3 if kind == "needle" else 1.0))
    return acc


def gen_grass(name, kind, H, rng, level):
    acc = MeshAcc()
    nb = {"lawn": 42, "woodland": 60, "tussock": 85}[kind]
    rb = {"lawn": 0.05, "woodland": 0.09, "tussock": 0.08}[kind]
    w0 = {"lawn": 0.0035, "woodland": 0.006, "tussock": 0.004}[kind]
    if level == 1:
        nb = nb // 2
    segs = 4 if level == 0 else 3
    for b in range(nb):
        a = rng.uniform(0, 2 * math.pi)
        r = rb * math.sqrt(rng.uniform(0, 1))
        base = np.array([r * math.cos(a), r * math.sin(a), -0.005])
        h = H * rng.uniform(0.3, 1.0) ** 0.8
        lean = rng.uniform(0.2, 0.85 if kind != "tussock" else 1.1)  # v2: softer, drooping blades
        d = np.array([math.cos(a + rng.normal(0, 0.6)), math.sin(a + rng.normal(0, 0.6)), 0.0])
        sd = np.cross(d, [0, 0, 1.0])
        verts, uvs, vv = [], [], []
        br = rng.uniform(0, 1)
        for s in range(segs + 1):
            t = s / segs
            p = base + np.array([0, 0, h * (t - lean * 0.45 * t * t)]) + d * (lean * h * (0.35 * t + 0.65 * t * t))
            w = w0 * (1 - t) ** 0.8 if s < segs else 0.0
            verts += [p - sd * w, p + sd * w]
            uvs += [(0.0, t), (1.0, t)]
            vv += [t, t]
        faces = [[2 * s, 2 * s + 1, 2 * s + 3, 2 * s + 2] for s in range(segs - 1)] + [[2 * (segs - 1), 2 * (segs - 1) + 1, 2 * segs]]
        verts = verts[: 2 * segs] + [verts[2 * segs]]
        uvs = uvs[: 2 * segs] + [uvs[2 * segs]]
        vv = vv[: 2 * segs] + [1.0]
        acc.add(verts, faces, uvs, 0, {"blade_v": vv, "blade_rand": [br] * len(verts)})
    return acc


def _branch_points(p0, d, length, n, droop, rng, wobble=0.15):
    pts = [np.asarray(p0, dtype=np.float64)]
    d = np.asarray(d, dtype=np.float64) / np.linalg.norm(d)
    step = length / n
    for _ in range(n):
        d = d + np.array([0, 0, -droop]) * step + rng.normal(0, wobble, 3) * step
        d /= np.linalg.norm(d)
        pts.append(pts[-1] + d * step)
    return np.array(pts)


def gen_hazel(name, H, R, rng, leaves, level):
    acc = MeshAcc()
    sides = 5 if level == 0 else 3
    leaf_keep = 1.0 if level == 0 else 0.45
    nst = int(rng.integers(9, 16))
    twigs = []
    for s in range(nst):
        a = 2 * math.pi * s / nst + rng.normal(0, 0.25)
        lean = math.radians(rng.uniform(5, 22))  # v2: natural crown width ~ catalogued radius (no strong squeeze)
        base = np.array([0.12 * math.cos(a), 0.12 * math.sin(a), -0.03])
        d = np.array([math.sin(lean) * math.cos(a), math.sin(lean) * math.sin(a), math.cos(lean)])
        L = H * rng.uniform(0.7, 1.08) / math.cos(lean * 0.7)
        pts = _branch_points(base, d, L, 9 if level == 0 else 6, droop=rng.uniform(0.15, 0.45), rng=rng, wobble=0.12)
        r0 = rng.uniform(0.012, 0.022)
        tube(acc, pts, np.linspace(r0, r0 * 0.25, len(pts)), sides, 1, 0.3)
        # side branches on the upper part, irregular spacing / length (no symmetric crowns)
        for k in range(1, len(pts) - 1):
            if rng.uniform() > 0.85:
                continue
            t = k / (len(pts) - 1)
            out = np.array([math.cos(a + rng.normal(0, 0.9)), math.sin(a + rng.normal(0, 0.9)), rng.uniform(0.35, 0.95)])
            bl = rng.uniform(0.2, 0.55) * (1.15 - 0.5 * t) * (H / 2.5)
            bp = _branch_points(pts[k], out, bl, 4, droop=rng.uniform(0.2, 0.7), rng=rng, wobble=0.25)
            tube(acc, bp, np.linspace(r0 * 0.35, 0.003, len(bp)), max(3, sides - 1), 1, 0.3)
            twigs.append(bp)
            for _ in range(int(rng.integers(2, 6))):
                q = bp[int(rng.integers(1, len(bp)))]
                td = np.array([rng.normal(), rng.normal(), rng.uniform(0, 0.8)])
                tp = _branch_points(q, td, rng.uniform(0.12, 0.35), 2, 0.3, rng, 0.3)
                twigs.append(tp)
        twigs.append(pts[len(pts) // 3 :])
    for tp in twigs:  # leaves along the twigs (alternate), facing up-out, petiole on the twig
        seglen = np.r_[0, np.cumsum(np.linalg.norm(np.diff(tp, axis=0), axis=1))]
        tot = seglen[-1]
        s = rng.uniform(0.0, 0.05)
        while s < tot:
            if rng.uniform() < leaf_keep:
                p = np.array([np.interp(s, seglen, tp[:, c]) for c in range(3)])
                k = min(int(np.searchsorted(seglen, s)), len(tp) - 1)
                tdir = tp[k] - tp[max(k - 1, 0)] if k > 0 else tp[1] - tp[0]
                tdir /= np.linalg.norm(tdir) + 1e-9
                side = np.cross(tdir, [0, 0, 1.0])
                side = side / (np.linalg.norm(side) + 1e-9) * (1 if rng.uniform() < 0.5 else -1)
                axis = side + tdir * 0.5 + np.array([0, 0, rng.uniform(-0.3, 0.2)])
                normal = np.array([rng.normal(0, 0.35), rng.normal(0, 0.35), 1.0])
                leaf_card(acc, leaves[int(rng.integers(len(leaves)))], p, axis, normal, rng.uniform(0.085, 0.13), 0, curl=rng.uniform(0, 0.12))
            s += rng.uniform(0.02, 0.04)
    return acc


def gen_bramble(name, H, R, rng, leaves, level):
    acc = MeshAcc()
    sides = 4 if level == 0 else 3
    keep = 1.0 if level == 0 else 0.45
    nc = int(rng.integers(8, 15))
    for c in range(nc):
        a = 2 * math.pi * c / nc + rng.normal(0, 0.35)
        u = np.array([math.cos(a), math.sin(a), 0.0])
        apex_r = R * rng.uniform(0.25, 0.55)
        tip_r = R * rng.uniform(0.7, 1.0)
        h = H * rng.uniform(0.6, 1.0)
        P0 = u * 0.05 + np.array([0, 0, -0.02])
        P1 = u * apex_r + np.array([0, 0, h * 2.0])  # quadratic Bezier apex ~ h (normalisation stays ~1)
        P2 = u * tip_r + np.array([0, 0, 0.02])
        t = np.linspace(0, 1, 12 if level == 0 else 7)[:, None]
        pts = (1 - t) ** 2 * P0 + 2 * (1 - t) * t * P1 + t**2 * P2 + rng.normal(0, 0.015, (len(t), 3)) * np.array([1, 1, 0.3])
        tube(acc, pts, np.full(len(pts), rng.uniform(0.005, 0.009)), sides, 1, 0.5)
        seglen = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        s = seglen[-1] * 0.15
        while s < seglen[-1] * 0.92:
            if rng.uniform() < keep:
                p = np.array([np.interp(s, seglen, pts[:, k]) for k in range(3)])
                for f in range(3):  # trifoliate cluster
                    ang = a + rng.normal(0, 0.4) + (f - 1) * 0.9
                    axis = np.array([math.cos(ang), math.sin(ang), rng.uniform(-0.4, 0.1)])
                    normal = np.array([rng.normal(0, 0.3), rng.normal(0, 0.3), 1.0])
                    leaf_card(acc, leaves[int(rng.integers(len(leaves)))], p, axis, normal, rng.uniform(0.06, 0.095), 0, curl=0.1)
            s += rng.uniform(0.05, 0.09)
    return acc


def normalise(me, H: float, R: float | None):
    """Scale so the variant's height (and radius) equal the catalogued nominal values exactly."""
    V = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3)
    zmax = V[:, 2].max()
    rmax = np.hypot(V[:, 0], V[:, 1]).max()
    sz = H / zmax if zmax > 1e-6 else 1.0
    sr = (R / rmax) if (R and rmax > 1e-6) else sz
    V[:, 2] *= sz
    V[:, :2] *= sr
    me.vertices.foreach_set("co", V.ravel())
    me.update()
    return {"scale_z": round(sz, 4), "scale_xy": round(sr, 4)}


def moss_patch(name, R, rng, strands, mats, level):
    """Strand copies scattered in a disc (density falls off toward an irregular edge)."""
    V_all, F_all, UV_all, off = [], [], [], 0
    n = int(2400 * math.pi * R * R) if level == 0 else int(900 * math.pi * R * R)
    edge = 1.0 + 0.25 * np.sin(np.arange(7)[None] * 0 + 0)  # placeholder (overwritten below)
    harm = rng.uniform(0, 2 * math.pi, 4)
    for _ in range(n):
        a = rng.uniform(0, 2 * math.pi)
        rr = R * math.sqrt(rng.uniform(0, 1))
        er = R * (0.8 + 0.2 * sum(math.sin((k + 2) * a + harm[k]) / (k + 1) for k in range(4)))
        if rr > er:
            continue
        sv, sf, suv = strands[int(rng.integers(len(strands)))]
        yaw = rng.uniform(0, 2 * math.pi)
        c, s = math.cos(yaw), math.sin(yaw)
        sc = rng.uniform(0.8, 1.3) * (1.0 - 0.35 * (rr / max(er, 1e-6)) ** 2)
        V = sv * sc
        V = V @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        V += np.array([rr * math.cos(a), rr * math.sin(a), -0.003])
        V_all.append(V)
        F_all += [[off + i for i in f] for f in sf]
        UV_all += suv
        off += len(V)
    me = bpy.data.meshes.new(name)
    V = np.concatenate(V_all)
    me.from_pydata([tuple(v) for v in V], [], F_all)
    uv = me.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", [c for face in UV_all for corner in face for c in corner])
    for m in mats:
        me.materials.append(m)
    me.update()
    return me


# --------------------------------------------------------------------------- main


def tris(me) -> int:
    return sum(len(p.vertices) - 2 for p in me.polygons)


def mesh_hash(me) -> str:
    V = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get("co", V)
    h = hashlib.sha256(np.round(V, 6).tobytes())
    L = np.zeros(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", L)
    h.update(L.tobytes())
    return h.hexdigest()


def main() -> int:
    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    cfg = load_config()
    variants = procedural_variants(cfg)
    root = bpy.data.collections.new("99_Asset_Sources")
    bpy.context.scene.collection.children.link(root)
    L6 = json.loads((ATLAS_JSON / "LeafSet006.json").read_text())["leaves"]
    L24 = json.loads((ATLAS_JSON / "LeafSet024.json").read_text())["leaves"]
    SP = json.loads((ATLAS_JSON / "spruce_shoot_atlas.json").read_text())["cards"]["leaves"]
    c6, a6 = ACG / "LeafSet006" / "LeafSet006_2K-JPG_Color.jpg", ACG / "LeafSet006" / "LeafSet006_2K-JPG_Opacity.jpg"
    c24, a24 = ACG / "LeafSet024" / "LeafSet024_2K-JPG_Color.jpg", ACG / "LeafSet024" / "LeafSet024_2K-JPG_Opacity.jpg"
    csp, asp = SPRUCE_TEX / "spruce_shoot_atlas_color.png", SPRUCE_TEX / "spruce_shoot_atlas_opacity.png"
    M = {
        "litter_birch": mat_leaf("VEGP_litter_birch", c6, a6, dead_palette=[(0.62, 0.42, 0.13), (0.46, 0.27, 0.09), (0.30, 0.19, 0.10), (0.22, 0.18, 0.14)]),
        "litter_beech": mat_leaf("VEGP_litter_beech", c24, a24, dead_palette=[(0.55, 0.28, 0.09), (0.40, 0.20, 0.07), (0.27, 0.15, 0.07), (0.20, 0.14, 0.10)]),
        "litter_needle": mat_leaf("VEGP_litter_needle", csp, asp, dead_palette=[(0.46, 0.26, 0.11), (0.34, 0.20, 0.10), (0.24, 0.17, 0.11)]),
        "leaf_hazel": mat_leaf("VEGP_leaf_hazel", c24, a24, hue=0.5, sat=1.0, val=0.9),
        "leaf_bramble": mat_leaf("VEGP_leaf_bramble", c24, a24, hue=0.505, sat=1.05, val=0.62),  # LeafSet006 source colour is not green
        "bark_hazel": mat_bark("VEGP_bark_hazel", (0.33, 0.27, 0.21)),
        "cane_bramble": mat_bark("VEGP_cane_bramble", (0.28, 0.14, 0.13)),
        "grass_lawn": mat_grass("VEGP_grass_lawn", (0.09, 0.17, 0.04), (0.30, 0.40, 0.12), (0.55, 0.50, 0.28)),
        "grass_woodland": mat_grass("VEGP_grass_woodland", (0.07, 0.13, 0.04), (0.30, 0.36, 0.13), (0.52, 0.46, 0.27)),
        "grass_tussock": mat_grass("VEGP_grass_tussock", (0.16, 0.22, 0.07), (0.55, 0.50, 0.26), (0.62, 0.55, 0.32)),
    }
    # moss strands from the plant library (L0 meshes)
    with bpy.data.libraries.load(str(VEG_LIB), link=False) as (src, dst):
        dst.meshes = [n for n in src.meshes if n.startswith("SRC_VEG_moss_strand_") and n.endswith("_L0")]
    strands, moss_mats = [], []
    for me in dst.meshes:
        V = np.zeros(len(me.vertices) * 3)
        me.vertices.foreach_get("co", V)
        F = [list(p.vertices) for p in me.polygons]
        uvl = me.uv_layers.active.data
        UV = [[tuple(uvl[li].uv) for li in p.loop_indices] for p in me.polygons]
        strands.append((V.reshape(-1, 3), F, UV))
        if not moss_mats and me.materials:
            moss_mats = [me.materials[0]]
    rec = {}
    for name, v in sorted(variants.items()):
        rng_seed = name
        levels = {}
        for level in (0, 1):
            rng = rng_for(f"{rng_seed}:{level if v['layer'] == 'L3_moss' else 0}")
            if v["layer"] == "L1_litter":
                leaves = {"birch": L6, "beech": L24, "needle": SP}[v["kind"]]
                acc = gen_litter(name, v["kind"], rng, leaves, level)
                me = acc.build(f"SRC_VEGP_{name}_L{level}", [M[f"litter_{v['kind']}"]])
                norm = None
            elif v["layer"] == "L4_grass":
                acc = gen_grass(name, v["kind"], v["height"], rng, level)
                me = acc.build(f"SRC_VEGP_{name}_L{level}", [M[f"grass_{v['kind']}"]])
                norm = normalise(me, v["height"], None)
            elif v["layer"] == "L3_moss":
                me = moss_patch(f"SRC_VEGP_{name}_L{level}", v["radius"], rng, strands, moss_mats, level)
                norm = None
            elif v["kind"] == "hazel":
                acc = gen_hazel(name, v["height"], v["radius"], rng, L24, level)
                me = acc.build(f"SRC_VEGP_{name}_L{level}", [M["leaf_hazel"], M["bark_hazel"]])
                norm = normalise(me, v["height"], None)  # uniform: no leaf distortion; built radius is catalogued
            else:
                acc = gen_bramble(name, v["height"], v["radius"], rng, L24, level)
                me = acc.build(f"SRC_VEGP_{name}_L{level}", [M["leaf_bramble"], M["cane_bramble"]])
                norm = normalise(me, v["height"], None)  # uniform: no leaf distortion; built radius is catalogued
            cname = f"SRC_VEGP_{name}_L{level}"
            col = bpy.data.collections.new(cname)
            root.children.link(col)
            o = bpy.data.objects.new(cname, me)
            col.objects.link(o)
            o["sf_class"] = f"vegetation_{v['layer']}"
            o["sf_physics"] = "none"
            V = np.zeros(len(me.vertices) * 3)
            me.vertices.foreach_get("co", V)
            V = V.reshape(-1, 3)
            levels[f"L{level}"] = {"collection": cname, "tris": tris(me), "verts": len(me.vertices), "mesh_sha256": mesh_hash(me),
                                   "dims_m": {"height": round(float(V[:, 2].max()), 4), "radius": round(float(np.hypot(V[:, 0], V[:, 1]).max()), 4),
                                              "z_min": round(float(V[:, 2].min()), 4)},
                                   "normalisation": norm, "materials": [m.name for m in me.materials]}
        rec[name] = {"layer": v["layer"], "kind": v["kind"], "nominal_height_m": v["height"], "nominal_radius_m": v["radius"], "levels": levels}
    images = {}
    for im in bpy.data.images:
        if im.filepath and im.users:
            p = Path(bpy.path.abspath(im.filepath)).resolve()
            images[im.name] = {"path": str(p.relative_to(REPO)), "sha256": sha(p), "px": list(im.size)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT), compress=True, relative_remap=True)
    Path(str(OUT) + "1").unlink(missing_ok=True)
    budget = {"variants": len(rec), "unique_tris_L0": sum(r["levels"]["L0"]["tris"] for r in rec.values()),
              "unique_tris_L1": sum(r["levels"]["L1"]["tris"] for r in rec.values()), "build_s": round(time.perf_counter() - t0, 1),
              "library_mb": round(OUT.stat().st_size / 2**20, 2)}
    cat = {"schema": "saving_forest.vegetation_procedural/1", "library_blend": str(OUT.relative_to(REPO)),
           "sources": {"leaf_atlases": "ambientCG LeafSet006 / LeafSet024 (CC0, tree library downloads)", "needle_atlas": "tree library procedural spruce shoot atlas",
                       "moss": "plant-library moss_01 strands (vegetation.blend)", "geometry": "procedural, CC0 by construction"},
           "images": images, "variants": rec, "budget": budget}
    CATALOG.write_text(json.dumps(cat, indent=1, sort_keys=True) + "\n")
    print(f"VEG_PROC variants {len(rec)} L0 {budget['unique_tris_L0']} L1 {budget['unique_tris_L1']} {budget['build_s']} s images {len(images)}")
    for n, r in rec.items():
        l0 = r["levels"]["L0"]
        print(f"  {n:22s} L0 {l0['tris']:6d} L1 {r['levels']['L1']['tris']:6d}  h {l0['dims_m']['height']:.3f} (nom {r['nominal_height_m']})  r {l0['dims_m']['radius']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
