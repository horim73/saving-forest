"""Procedural litter meshes (exact plan dimensions) and their placement in the world .blend.

Local frame of every variant: cylinder axis = local +Z, origin at the cylinder centre (the manifest's location and
rotation_quat_wxyz map this frame onto the world). Bottles: 500 mL PET, r 0.033 m, h 0.21 m (lathe body + label band +
cap). Cans: 330 mL, r 0.033 m, h 0.115 m (lathe with necked top), dented (two deterministic dents) or crushed (axially
squashed to 0.035 m with folds). Purely visual; the physical size and mass are in litter_manifest.json.
"""

from __future__ import annotations

import math

import bpy
import numpy as np

SEG = 32
BOTTLE_PROFILE = [(0.0, -0.105), (0.026, -0.105), (0.031, -0.102), (0.033, -0.097), (0.033, 0.040), (0.0325, 0.050),
                  (0.029, 0.064), (0.022, 0.076), (0.0155, 0.084), (0.0135, 0.088), (0.0135, 0.091)]
CAP_PROFILE = [(0.0, 0.0905), (0.015, 0.0905), (0.015, 0.105), (0.0, 0.105)]
LABEL_PROFILE = [(0.0334, -0.045), (0.0334, 0.022)]
CAN_PROFILE = [(0.0, -0.0535), (0.020, -0.0505), (0.026, -0.0575), (0.0305, -0.0565), (0.033, -0.051), (0.033, 0.044),
               (0.0315, 0.050), (0.0272, 0.0555), (0.0272, 0.0575), (0.024, 0.0575), (0.0235, 0.0555), (0.0, 0.0555)]
BOTTLE_TINT = {"clear": (0.92, 0.96, 0.95), "green": (0.22, 0.58, 0.3), "blue": (0.35, 0.55, 0.88)}
CAN_COLOR = {"red": (0.6, 0.03, 0.03), "blue": (0.03, 0.12, 0.5), "green": (0.04, 0.32, 0.08)}


def lathe(profile, seg=SEG, close_top=False, deform=None):
    V, F = [], []
    rings = []
    for r, z in profile:
        if r <= 1e-9:
            rings.append([len(V)])
            V.append(deform(0.0, 0.0, z, 0.0) if deform is not None else (0.0, 0.0, z))
            continue
        idx = []
        for k in range(seg):
            a = 2 * math.pi * k / seg
            x, y, zz = r * math.cos(a), r * math.sin(a), z
            if deform is not None:
                x, y, zz = deform(x, y, zz, a)
            idx.append(len(V))
            V.append((x, y, zz))
        rings.append(idx)
    for A, B in zip(rings[:-1], rings[1:]):
        if len(A) == 1 and len(B) > 1:
            F += [(A[0], B[k], B[(k + 1) % seg]) for k in range(seg)]
        elif len(B) == 1 and len(A) > 1:
            F += [(A[k], B[0], A[(k + 1) % seg]) for k in range(seg)]
        elif len(A) > 1:
            F += [(A[k], A[(k + 1) % seg], B[(k + 1) % seg], B[k]) for k in range(seg)]
    if close_top and len(rings[-1]) > 1:
        F.append(tuple(reversed(rings[-1])))
    return V, F


def _obj(name, V, F, mat, col, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata(V, [], F)
    me.validate(verbose=False)
    me.update()
    if smooth:
        me.shade_smooth()
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    col.objects.link(o)
    return o


def _principled(name):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out, b = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(b.outputs[0], out.inputs["Surface"])
    return mat, nt, b


def pet(name, tint):
    mat, nt, b = _principled(name)
    b.inputs["Base Color"].default_value = (*tint, 1.0)
    b.inputs["Transmission Weight"].default_value = 1.0
    b.inputs["IOR"].default_value = 1.57
    b.inputs["Roughness"].default_value = 0.12
    return mat


def flat(name, color, rough=0.5, metal=0.0):
    mat, nt, b = _principled(name)
    b.inputs["Base Color"].default_value = (*color, 1.0)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    return mat


def label_mat(name, color):
    """Printed paper label: colour band with a white stripe (object-space Z)."""
    mat, nt, b = _principled(name)
    N, L = nt.nodes.new, nt.links.new
    tc, sep, ramp = N("ShaderNodeTexCoord"), N("ShaderNodeSeparateXYZ"), N("ShaderNodeValToRGB")
    L(tc.outputs["Object"], sep.inputs[0])
    mr = N("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = -0.045, 0.022
    L(sep.outputs["Z"], mr.inputs["Value"])
    L(mr.outputs["Result"], ramp.inputs["Fac"])
    ramp.color_ramp.interpolation = "CONSTANT"
    e = ramp.color_ramp.elements
    e[0].color = (*color, 1)
    e[1].position, e[1].color = 0.62, (0.85, 0.85, 0.82, 1)
    e2 = e.new(0.8)
    e2.color = (*color, 1)
    L(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.55
    return mat


def can_mat(name, color):
    """Printed aluminium: colour on the body, bare metal on the necks / ends, a light stripe."""
    mat, nt, b = _principled(name)
    N, L = nt.nodes.new, nt.links.new
    tc, sep = N("ShaderNodeTexCoord"), N("ShaderNodeSeparateXYZ")
    L(tc.outputs["Object"], sep.inputs[0])
    ab = N("ShaderNodeMath")
    ab.operation = "ABSOLUTE"
    L(sep.outputs["Z"], ab.inputs[0])
    lt = N("ShaderNodeMath")
    lt.operation = "LESS_THAN"
    lt.inputs[1].default_value = 0.043
    L(ab.outputs[0], lt.inputs[0])
    stripe = N("ShaderNodeMath")
    stripe.operation = "LESS_THAN"
    stripe.inputs[1].default_value = 0.006
    ab2 = N("ShaderNodeMath")
    ab2.operation = "ABSOLUTE"
    sub = N("ShaderNodeMath")
    sub.operation = "SUBTRACT"
    sub.inputs[1].default_value = 0.012
    L(sep.outputs["Z"], sub.inputs[0])
    L(sub.outputs[0], ab2.inputs[0])
    L(ab2.outputs[0], stripe.inputs[0])
    c1 = N("ShaderNodeMix")
    c1.data_type = "RGBA"
    c1.inputs["A"].default_value = (*color, 1)
    c1.inputs["B"].default_value = (0.9, 0.9, 0.88, 1)
    L(stripe.outputs[0], c1.inputs["Factor"])
    c2 = N("ShaderNodeMix")
    c2.data_type = "RGBA"
    c2.inputs["A"].default_value = (0.75, 0.76, 0.78, 1)
    L(c1.outputs["Result"], c2.inputs["B"])
    L(lt.outputs[0], c2.inputs["Factor"])
    L(c2.outputs["Result"], b.inputs["Base Color"])
    rough = N("ShaderNodeMapRange")
    rough.inputs["To Min"].default_value, rough.inputs["To Max"].default_value = 0.22, 0.35
    L(lt.outputs[0], rough.inputs["Value"])
    L(rough.outputs["Result"], b.inputs["Roughness"])
    b.inputs["Metallic"].default_value = 1.0
    return mat


def dent(x, y, z, a, dents):
    r = math.hypot(x, y)
    if r < 0.03:
        return x, y, z
    d = 0.0
    for a0, z0, depth, wa, wz in dents:
        da = (a - a0 + math.pi) % (2 * math.pi) - math.pi
        d += depth * math.exp(-0.5 * ((da / wa) ** 2 + ((z - z0) / wz) ** 2))
    s = (r - d) / r
    return x * s, y * s, z


def crush(x, y, z, a, h_out=0.035, r_out=0.038):
    """Axial crush: height 0.115 -> 0.035; the wall bulges and folds (deterministic in the angle)."""
    t = (z + 0.0575) / 0.115  # 0..1 along the original can
    zz = -h_out / 2 + t * h_out + 0.004 * math.sin(7 * a) * math.sin(math.pi * t)
    r = math.hypot(x, y)
    if r < 1e-6:
        return x, y, zz
    fold = 1.0 + (r_out / 0.033 - 1.0) * math.sin(math.pi * t) + 0.07 * math.sin(5 * a + 3 * t) * math.sin(math.pi * t)
    return x * fold, y * fold, zz


def build_variants(root) -> dict:
    """12 source collections SRC_LITTER_<variant> (hidden), returns name -> collection."""
    out = {}
    cap = flat("LITTER_cap", (0.05, 0.25, 0.65), rough=0.4)
    for v, tint in BOTTLE_TINT.items():
        col = bpy.data.collections.new(f"SRC_LITTER_bottle_{v}")
        root.children.link(col)
        V, F = lathe(BOTTLE_PROFILE)
        _obj(f"LITTER_SRC_bottle_{v}_body", V, F, pet(f"LITTER_pet_{v}", tint), col)
        V, F = lathe(CAP_PROFILE)
        _obj(f"LITTER_SRC_bottle_{v}_cap", V, F, cap, col)
        V, F = lathe(LABEL_PROFILE)
        _obj(f"LITTER_SRC_bottle_{v}_label", V, F, label_mat(f"LITTER_label_{v}", (0.7, 0.08, 0.06) if v != "blue" else (0.1, 0.2, 0.6)), col)
        out[f"bottle_{v}"] = col
    for c, color in CAN_COLOR.items():
        m = can_mat(f"LITTER_can_{c}", color)
        for state in ("intact", "dented", "crushed"):
            col = bpy.data.collections.new(f"SRC_LITTER_can_{c}_{state}")
            root.children.link(col)
            if state == "intact":
                V, F = lathe(CAN_PROFILE)
            elif state == "dented":
                seed = sum(map(ord, c))
                dents = [((seed % 7) * 0.9, 0.012, 0.006, 0.45, 0.018), ((seed % 5) * 1.3 + 2.0, -0.025, 0.004, 0.35, 0.012)]
                V, F = lathe(CAN_PROFILE, deform=lambda x, y, z, a: dent(x, y, z, a, dents))
            else:
                V, F = lathe(CAN_PROFILE, seg=40, deform=crush)
            _obj(f"LITTER_SRC_can_{c}_{state}", V, F, m, col)
            out[f"can_{c}_{state}"] = col
    return out


def tri_count(cols: dict) -> int:
    n = 0
    for col in cols.values():
        for o in col.objects:
            o.data.calc_loop_triangles()
            n += len(o.data.loop_triangles)
    return n


def mesh_bounds(col) -> list:
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for o in col.objects:
        co = np.zeros(len(o.data.vertices) * 3)
        o.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        lo, hi = np.minimum(lo, co.min(0)), np.maximum(hi, co.max(0))
    return [[round(float(v), 4) for v in lo], [round(float(v), 4) for v in hi]]
