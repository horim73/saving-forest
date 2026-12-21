"""Numpy tubes for wood, alpha-fitted leaf cards, crossed spruce spray cards.

Reads Stage A outputs (forest/exports/trees/<variant>/{skeleton.npz,tree.json} and
forest/exports/trees/atlases/*.json). numpy + bpy only (no Pillow).

Wood: generalized cylinders with rotation-minimizing frames; UV u = arc around the circumference in
meters (attribute sf_circ = circumference, used by the bark shader to blend the seam), v = arc length
in meters (+ a random per-stem offset). The trunk carries the shared flare model (treegen.trunk) so the
mesh surface is exactly the surface the colliders were fitted to.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[3]
TREES = REPO / "forest" / "exports" / "trees"

import sys  # noqa: E402

sys.path.insert(0, str(REPO))
from forest.treegen.trunk import flare_factor  # noqa: E402

MAX_SIDES = {0: 28, 1: 10, 2: 4, 3: 3}
EDGE_TARGET_M = 0.014
RING_STEP_M = {0: 0.10, 1: 0.20, 2: 0.30, 3: 0.30}
WOOD_MAX_LEVEL = {"birch": 3, "beech": 3, "spruce": 1}


def load_variant(vid: str):
    with np.load(TREES / vid / "skeleton.npz") as z:
        arrays = {k: z[k] for k in z.files}
    rec = json.loads((TREES / vid / "tree.json").read_text())
    return arrays, rec


def _resample(pts, rad, step):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    a = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(2, int(math.ceil(a[-1] / step)) + 1)
    x = np.linspace(0.0, a[-1], n)
    return np.stack([np.interp(x, a, pts[:, i]) for i in range(3)], axis=1), np.interp(x, a, rad), x


def _frames(pts):
    """Rotation-minimizing (double reflection) frames; N0 = world X projected (keeps theta ~ azimuth)."""
    n = len(pts)
    T = np.diff(pts, axis=0)
    T = np.vstack([T, T[-1:]])
    T /= np.linalg.norm(T, axis=1, keepdims=True).clip(1e-9)
    N = np.zeros_like(T)
    ref = np.array([1.0, 0.0, 0.0]) if abs(T[0, 0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    N[0] = ref - T[0] * (ref @ T[0])
    N[0] /= np.linalg.norm(N[0])
    for i in range(n - 1):
        v1 = pts[i + 1] - pts[i]
        c1 = v1 @ v1
        if c1 < 1e-18:
            N[i + 1] = N[i]
            continue
        rL = N[i] - (2.0 / c1) * (v1 @ N[i]) * v1
        tL = T[i] - (2.0 / c1) * (v1 @ T[i]) * v1
        v2 = T[i + 1] - tL
        c2 = v2 @ v2
        N[i + 1] = rL - (2.0 / c2) * (v2 @ rL) * v2 if c2 > 1e-18 else rL
    B = np.cross(T, N)
    return T, N, B


def _mesh_from(name, verts, polys_flat, poly_sizes, uvs, point_attrs: dict, smooth=True):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", np.ascontiguousarray(verts, dtype=np.float32).ravel())
    nl = len(polys_flat)
    me.loops.add(nl)
    me.loops.foreach_set("vertex_index", np.ascontiguousarray(polys_flat, dtype=np.int32))
    me.polygons.add(len(poly_sizes))
    starts = np.concatenate([[0], np.cumsum(poly_sizes)[:-1]]).astype(np.int32)
    me.polygons.foreach_set("loop_start", starts)
    me.polygons.foreach_set("use_smooth", np.full(len(poly_sizes), smooth, dtype=bool))
    uv = me.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", np.ascontiguousarray(uvs, dtype=np.float32).ravel())
    for k, v in point_attrs.items():
        a = me.attributes.new(k, "FLOAT", "POINT")
        a.data.foreach_set("value", np.ascontiguousarray(v, dtype=np.float32))
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    return me


# --------------------------------------------------------------------------- wood


def build_wood(name, arrays, rec, species, min_radius, rng_seed=0, max_sides=None, ring_step=None, max_level=None):
    max_sides = max_sides or MAX_SIDES
    ring_step = ring_step or RING_STEP_M
    max_level = WOOD_MAX_LEVEL[species] if max_level is None else max_level
    off, P, R = arrays["stem_offset"], arrays["pts"], arrays["rad"]
    lv, kind, tag = arrays["stem_level"], arrays["stem_kind"], arrays["stem_tag"]
    parent, pidx = arrays["stem_parent"], arrays["stem_pidx"]
    flare, phase = rec["trunk_model"]["flare"], rec["trunk_model"]["flare_phase"]
    rng = np.random.default_rng(rng_seed)
    V, F, S, UV = [], [], [], []
    A = {k: [] for k in ("sf_circ", "sf_level", "sf_radius", "sf_tag", "sf_dead", "sf_junction")}
    base = 0
    n_stems = len(off) - 1
    # junction scars (birch "black diamonds"): child attachment points on level 0/1 parents
    scars: dict[int, list] = {}
    for sid in range(1, n_stems):
        p = int(parent[sid])
        if lv[p] <= 1 and R[off[sid]] >= 0.012:
            scars.setdefault(p, []).append(sid)
    meshed = 0
    for sid in range(n_stems):
        if lv[sid] > max_level and kind[sid] != 3:
            continue
        pts, rad = P[off[sid] : off[sid + 1]], R[off[sid] : off[sid + 1]]
        if rad.max() < min_radius and sid != 0:  # the trunk is always meshed (young trees at low LOD)
            continue
        pts, rad, arc = _resample(pts, rad, ring_step[int(lv[sid])])
        m = int(np.clip(round(2 * math.pi * rad.max() / EDGE_TARGET_M), 3, max_sides[int(lv[sid])]))
        T, N, B = _frames(pts)
        th = np.linspace(0.0, 2 * math.pi, m + 1)  # seam duplicated (u wraps)
        ring_dir = np.cos(th)[None, :, None] * N[:, None, :] + np.sin(th)[None, :, None] * B[:, None, :]
        r = np.repeat(rad[:, None], m + 1, axis=1)
        if lv[sid] == 0:
            az = np.arctan2(ring_dir[..., 1], ring_dir[..., 0])
            r = r * flare_factor(pts[:, 2:3], az, flare, phase)
        elif len(r) > 2:
            r[1] *= 1.10  # soft branch collar
        verts = pts[:, None, :] + ring_dir * r[..., None]
        nr = len(pts)
        idx = base + np.arange(nr * (m + 1)).reshape(nr, m + 1)
        a, b = idx[:-1, :-1], idx[:-1, 1:]
        c, d = idx[1:, 1:], idx[1:, :-1]
        quads = np.stack([a, b, c, d], axis=-1).reshape(-1, 4)
        circ = 2 * math.pi * rad
        voff = rng.random() * 10.0
        u = th[None, :] / (2 * math.pi) * circ[:, None]
        v = np.repeat((arc + voff)[:, None], m + 1, axis=1)
        uv_pt = np.stack([u, v], axis=-1).reshape(-1, 2)
        UV.append(uv_pt[quads.ravel() - base])
        V.append(verts.reshape(-1, 3))
        F.append(quads.ravel())
        S.append(np.full(len(quads), 4))
        npt = nr * (m + 1)
        A["sf_circ"].append(np.repeat(circ, m + 1))
        A["sf_level"].append(np.full(npt, float(lv[sid])))
        A["sf_radius"].append(np.repeat(rad, m + 1))
        A["sf_tag"].append(np.full(npt, float(tag[sid])))
        A["sf_dead"].append(np.full(npt, 1.0 if kind[sid] == 3 else 0.0))
        jn = np.zeros(npt)
        vflat = verts.reshape(-1, 3)
        for cid in scars.get(sid, []):
            cp = P[off[cid]]
            cdir = P[min(off[cid] + 1, off[cid + 1] - 1)] - cp
            k = int(np.argmin(np.linalg.norm(pts - cp, axis=1)))
            rc = float(R[off[cid]])
            t_loc = T[k]
            out = cdir - t_loc * (cdir @ t_loc)
            out /= max(np.linalg.norm(out), 1e-9)
            centre = pts[k] + out * rad[k] - t_loc * (0.9 * rc)  # just below the branch
            lo, hi = max(0, k - 6), min(nr, k + 4)
            sel = idx[lo:hi].ravel() - base
            dvec = vflat[sel] - centre
            along = dvec @ t_loc
            across = np.linalg.norm(dvec - np.outer(along, t_loc), axis=1)
            w = np.clip(1.0 - (np.abs(along) / (1.9 * rc) + across / (2.6 * rc)), 0.0, 1.0)  # diamond
            jn[sel] = np.maximum(jn[sel], w)
        A["sf_junction"].append(jn)
        base += npt
        meshed += 1
    verts = np.concatenate(V)
    me = _mesh_from(name, verts, np.concatenate(F), np.concatenate(S), np.concatenate(UV),
                    {k: np.concatenate(v) for k, v in A.items()})
    return me, {"stems_meshed": meshed, "verts": len(verts), "tris": int(2 * np.concatenate(S).size)}


# --------------------------------------------------------------------------- foliage


def build_leaves(name, arrays, atlas: dict, bend=0.10, cup=0.06, card_shape="hex"):
    pos, d, n = arrays["leaf_pos"], arrays["leaf_dir"], arrays["leaf_nrm"]
    size = arrays["leaf_size"]
    leaves = atlas["leaves"]
    k = arrays["leaf_atlas_idx"] % len(leaves)
    sw = np.array([lf["poly_sw"] for lf in leaves])  # (L, nv, 2)
    if card_shape == "quad":  # bounding rectangle of the fitted card: 2 tris (used by LOD2)
        lo, hi = sw.min(axis=1), sw.max(axis=1)
        sw = np.stack([np.stack([lo[:, 0], hi[:, 1]], 1), np.stack([lo[:, 0], lo[:, 1]], 1),
                       np.stack([hi[:, 0], lo[:, 1]], 1), np.stack([hi[:, 0], hi[:, 1]], 1)], axis=1)
        # keep the hexagon's winding (counter-clockwise in uv)
        e1, e2 = sw[0, 1] - sw[0, 0], sw[0, 2] - sw[0, 1]
        if e1[0] * e2[1] - e1[1] * e2[0] < 0:
            sw = sw[:, ::-1]
    nv = sw.shape[1]
    base_uv = np.array([lf["base_uv"] for lf in leaves])
    ax_uv = np.array([lf["axis_uv"] for lf in leaves])
    sd_uv = np.array([lf["side_uv"] for lf in leaves])
    ln_uv = np.array([lf["length_uv"] for lf in leaves])
    s, w = sw[k, :, 0], sw[k, :, 1]  # (M, nv)
    X = np.cross(n, d)
    L = size[:, None]
    off_n = (-bend * s**2 + cup * w**2 * 4.0) * L
    verts = pos[:, None, :] + d[:, None, :] * (s * L)[..., None] + X[:, None, :] * (w * L)[..., None] + n[:, None, :] * off_n[..., None]
    uv = base_uv[k][:, None, :] + ax_uv[k][:, None, :] * (s * ln_uv[k][:, None])[..., None] + sd_uv[k][:, None, :] * (w * ln_uv[k][:, None])[..., None]
    M = len(pos)
    loops = np.arange(M * nv)
    attrs = {
        "sf_leaf_rand": np.repeat(arrays["leaf_rand"], nv),
        "sf_tag": np.repeat(arrays["leaf_tag"], nv),
        "sf_crown_h": np.repeat(arrays["leaf_crown_h"], nv),
        "sf_exposure": np.repeat(np.clip(arrays["leaf_exposure"], 0, 1.5), nv),
    }
    me = _mesh_from(name, verts.reshape(-1, 3), loops, np.full(M, nv), uv.reshape(-1, 2), attrs, smooth=False)
    return me, {"cards": M, "verts": M * nv, "tris": M * (nv - 2)}


def build_shoots(name, arrays, atlas: dict, cross_deg=72.0, card_scale=1.0, cross_all=True, card_shape="quad", centered=False):
    """Spruce spray cards (c3a-2): alpha-fitted hexagons from the shoot atlas rows (4 tris each), two crossed
    cards per spray (bottle-brush volume from every side). The hexagons cut the transparent card area ~40 %
    and the bare crown interior removes hidden layers, which keeps alpha depth within 16 bounces."""
    pos, d, n = arrays["shoot_pos"], arrays["shoot_dir"], arrays["shoot_nrm"]
    L = arrays["shoot_length"]
    age, rnd, ex = arrays["shoot_age"], arrays["shoot_rand"], arrays["shoot_exposure"]
    hang = arrays["shoot_hanging"] > 0.5
    cards = atlas["cards"]["leaves"]
    row = np.where(age < 0.18, 0, np.where((age > 0.7) & (ex < 0.6), 3, np.where(rnd < 0.5, 1, 2)))
    sw = np.array([c["poly_sw"] for c in cards])
    if card_shape == "quad":  # tight bounding rectangle of the fitted hexagon: 2 tris per card
        lo, hi = sw.min(axis=1), sw.max(axis=1)
        sw = np.stack([np.stack([lo[:, 0], lo[:, 1]], 1), np.stack([hi[:, 0], lo[:, 1]], 1),
                       np.stack([hi[:, 0], hi[:, 1]], 1), np.stack([lo[:, 0], hi[:, 1]], 1)], axis=1)
        if np.cross(sw[0, 1] - sw[0, 0], sw[0, 2] - sw[0, 1]) < 0:
            sw = sw[:, ::-1]
    nv = sw.shape[1]
    base_uv = np.array([c["base_uv"] for c in cards])
    ax_uv = np.array([c["axis_uv"] for c in cards])
    sd_uv = np.array([c["side_uv"] for c in cards])
    ln_uv = np.array([c["length_uv"] for c in cards])
    V, UV, keys = [], [], []
    for j, ang in enumerate((0.0, math.radians(cross_deg))):
        sel = np.arange(len(pos)) if (j == 0 or cross_all) else np.nonzero(hang)[0]
        c, s_ = math.cos(ang), math.sin(ang)
        nn = n[sel] * c + np.cross(d[sel], n[sel]) * s_
        X = np.cross(nn, d[sel])
        k = row[sel]
        ss, ww = sw[k, :, 0], sw[k, :, 1]
        Ls = (L[sel] * card_scale)[:, None]
        # LOD0 cards grow forward from the segment start; LOD1+ enlarged cards grow about their centre (no spill)
        half = 0.5 * (L[sel] * card_scale if centered else L[sel])
        base = pos[sel] - d[sel] * half[:, None]
        v = base[:, None, :] + d[sel][:, None, :] * (ss * Ls)[..., None] + X[:, None, :] * (ww * Ls)[..., None]
        uv = base_uv[k][:, None, :] + ax_uv[k][:, None, :] * (ss * ln_uv[k][:, None])[..., None] + sd_uv[k][:, None, :] * (ww * ln_uv[k][:, None])[..., None]
        V.append(v)
        UV.append(uv)
        keys.append(sel)
    verts, uvs, idx = np.concatenate(V), np.concatenate(UV), np.concatenate(keys)
    M = len(verts)
    rep = lambda a: np.repeat(a[idx], nv)  # noqa: E731
    attrs = {"sf_age": rep(age), "sf_leaf_rand": rep(rnd), "sf_tag": rep(arrays["shoot_tag"]),
             "sf_crown_h": rep(arrays["shoot_crown_h"]), "sf_exposure": rep(np.clip(ex, 0, 1.5))}
    me = _mesh_from(name, verts.reshape(-1, 3), np.arange(M * nv), np.full(M, nv), uvs.reshape(-1, 2), attrs, smooth=False)
    return me, {"cards": int(M), "verts": int(M * nv), "tris": int(M * (nv - 2)), "crossed": int(hang.sum())}


# --------------------------------------------------------------------------- LODs

# Wood detail per LOD (sides / ring spacing / deepest level / thinnest meshed radius)
LOD_WOOD = {
    1: {"max_sides": {0: 12, 1: 6, 2: 4, 3: 3}, "ring_step": {0: 0.3, 1: 0.4, 2: 0.5, 3: 0.5}, "max_level": 2, "min_radius": 0.015},
    2: {"max_sides": {0: 8, 1: 3, 2: 3, 3: 3}, "ring_step": {0: 0.6, 1: 1.0, 2: 1.0, 3: 1.0}, "max_level": 1, "min_radius": 0.03},
}


def nested_keep(n: int, k: float) -> np.ndarray:
    """Deterministic nested subset: card i is kept at reduction k if frac(i*phi) < 1/k. Higher k -> strict
    subset of lower k (LOD2 cards are a subset of LOD1 cards), unbiased w.r.t. the colour hashes."""
    h = np.modf(np.arange(n) * 0.6180339887498949)[0]
    return h < 1.0 / k


def subset(arrays: dict, prefix: str, keep: np.ndarray) -> dict:
    out = dict(arrays)
    for k, v in arrays.items():
        if k.startswith(prefix + "_") and len(v) == len(keep):
            out[k] = v[keep]
    return out


def mesh_stats(obj) -> dict:
    me = obj.data
    sizes = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("loop_total", sizes)
    return {"verts": len(me.vertices), "polys": len(me.polygons), "tris": int((sizes - 2).sum())}
