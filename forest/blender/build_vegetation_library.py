"""Isolated, optimized vegetation asset library from the pinned Poly Haven downloads.

Run (headless, after fetch_assets.py --group vegetation and scripts/build_vegetation_asset_manifest.py):
    "$BLENDER" -b --factory-startup --disable-autoexec --python forest/blender/build_vegetation_library.py

The originals in forest/assets/downloads/poly_haven/<slug>/ are never modified. Mesh objects are *appended*
(data only: no texts, worlds or scripts are carried over; worlds are removed), one append per source file. Every
part (plant) is processed the same way:
    - the evaluated mesh is used (author modifiers applied: Geometry Nodes auto-smooth, Displace, Decimate,
      Weighted Normal);
    - the object transform is baked in;
    - XY is recentred on the bounding-box centre; the authored ground plane z = 0 is kept.
Levels per part:
    L0 (near) - author LOD0 when it is within the per-part triangle cap, else a Decimate (collapse) of LOD0 to the cap;
    L1 (far)  - the author's lower LOD (LOD2) when shipped, else a Decimate (collapse) of L0 to ~25 %.
Decimated meshes record their surface deviation from the source (BVH nearest-surface distance of source vertices).
Outputs (isolated; nothing in the world .blend, layout or physics is touched):
    forest/assets/library/vegetation.blend           collections SRC_VEG_<part>_L<k> under 99_Asset_Sources
    forest/assets/vegetation_catalog.json            parts, levels, triangles before/after, methods, hashes,
                                                          deviations, dimensions, materials, textures, budgets
    forest/assets/library/textures/vegetation/*.png  derived 8-bit textures (hero 2k colour/normal, else 1k / 512)
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

REPO = Path(__file__).resolve().parents[2]
DL = REPO / "forest" / "assets" / "downloads" / "poly_haven"
LIB = REPO / "forest" / "assets" / "library" / "vegetation.blend"
CATALOG = REPO / "forest" / "assets" / "vegetation_catalog.json"
MANIFEST = REPO / "forest" / "assets" / "provenance" / "vegetation_asset_manifest.json"
STEP_HEIGHT = 0.15  # world.toml [robot_envelope] step_height_m

# slug -> (layer, per-part L0 triangle cap, parts: list of (part id, L0 source object, L1 source object or None))
ASSETS = {
    "fern_02": ("L5_fern", 30000, [(f"fern_02_{c}", f"fern_02_{c}", None) for c in "abcd"]),
    "shrub_02": ("L6_shrub", 30000, [(f"shrub_02_{c}", f"shrub_02_{c}_LOD0", f"shrub_02_{c}_LOD2") for c in "abcd"]),
    "shrub_03": ("L4_forb", 12000, [(f"shrub_03_{c}", f"shrub_03_{c}_LOD0", f"shrub_03_{c}_LOD2") for c in "abcd"]),
    "shrub_04": ("L4_forb", 12000, [(f"shrub_04_{c}", f"shrub_04_{c}_LOD0", f"shrub_04_{c}_LOD2") for c in "abcd"]),
    "nettle_plant": ("L4_forb", 12000, [(f"nettle_{k}", f"nettle_plant_{k}_LOD0", f"nettle_plant_{k}_LOD2")
                                        for k in ("medium_a", "medium_b", "small_a", "small_b", "tall_a", "tall_b")]),
    "weed_plant_02": ("L4_forb", 12000, [(f"weed_02_{c}", f"weed_plant_02_{c}_LOD0", f"weed_plant_02_{c}_LOD2") for c in "abcde"]),
    "dandelion_01": ("L4_forb", 12000, [(f"dandelion_01_{c}", f"dandelion_01_{c}_LOD0", f"dandelion_01_{c}_LOD2") for c in "abcde"]),
    "moss_01": ("L3_moss", 200, [(f"moss_strand_{c}", f"moss_strand_{c}_LOD0", f"moss_strand_{c}_LOD2") for c in "abcdefghij"]
                + [(f"moss_strand_tall_{c}", f"moss_strand_tall_{c}_LOD0", f"moss_strand_tall_{c}_LOD2") for c in "ab"]),
    "dry_branches_medium_01": ("L2_debris", 30000, [(f"dry_branches_{c}", f"dry_branches_medium_01_{c}", None) for c in "abc"]),
    # part "a" excluded after the plant-library test renders: a 1.45 x 2.28 m piece that renders as a flat brown soil slab, 0.17 m tall
    # (above the 0.15 m step height). The seven small root pieces b-h (0.05-0.14 m) are kept.
    "root_cluster_02": ("L2_roots", 20000, [(f"root_cluster_02_{c}", f"root_cluster_02_{c}", None) for c in "bcdefgh"]),
    "fir_sapling": ("L7_sapling", 30000, [(f"fir_sapling_{c}", f"fir_sapling_{c}", None) for c in "abc"]),
    "pine_sapling_small": ("L7_sapling", 30000, [(f"pine_sapling_small_{c}", f"pine_sapling_small_{c}", None) for c in "abc"]),
}
L1_FRACTION = 0.25


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tris(me) -> int:
    return sum(len(p.vertices) - 2 for p in me.polygons)


def verts(me) -> np.ndarray:
    V = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get("co", V)
    return V.reshape(-1, 3)


def mesh_hash(me) -> str:
    """Content hash of the processed mesh: vertex positions (rounded 1e-6), loops, polygons, first UV layer."""
    h = hashlib.sha256()
    h.update(np.round(verts(me), 6).astype(np.float64).tobytes())
    L = np.zeros(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", L)
    h.update(L.tobytes())
    S = np.zeros(len(me.polygons), dtype=np.int64)
    me.polygons.foreach_get("loop_start", S)
    h.update(S.tobytes())
    if me.uv_layers:
        U = np.zeros(len(me.loops) * 2)
        me.uv_layers[0].data.foreach_get("uv", U)
        h.update(np.round(U, 6).tobytes())
    return h.hexdigest()


def evaluated_copy(o, name: str):
    deps = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(o.evaluated_get(deps), preserve_all_data_layers=True, depsgraph=deps)
    me.name = name
    me.transform(o.matrix_world)
    return me


def decimate(me, ratio: float, name: str):
    tmp = bpy.data.objects.new("__dec", me.copy())
    bpy.context.scene.collection.objects.link(tmp)
    mod = tmp.modifiers.new("dec", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = ratio
    mod.use_collapse_triangulate = True
    out = evaluated_copy(tmp, name)  # tmp has identity transform
    bpy.data.objects.remove(tmp, do_unlink=True)
    return out


def deviation(src_me, dst_me, n: int = 20000) -> dict:
    """Distance from source vertices to the optimized surface (m)."""
    V = verts(src_me)
    if len(V) > n:
        V = V[np.linspace(0, len(V) - 1, n).astype(int)]
    bvh = BVHTree.FromPolygons([tuple(v.co) for v in dst_me.vertices], [tuple(p.vertices) for p in dst_me.polygons])
    d = np.array([bvh.find_nearest(tuple(v))[3] for v in V])
    return {"mean_m": round(float(d.mean()), 5), "p95_m": round(float(np.percentile(d, 95)), 5), "max_m": round(float(d.max()), 5)}


def link_level(root, part: str, k: int, me, layer: str) -> str:
    cname = f"SRC_VEG_{part}_L{k}"
    col = bpy.data.collections.new(cname)
    root.children.link(col)
    o = bpy.data.objects.new(cname, me)
    col.objects.link(o)
    o["sf_class"] = f"vegetation_{layer}"
    o["sf_physics"] = "none"
    o["sf_variant"] = part
    o["sf_level"] = k
    return cname


# --------------------------------------------------------------------------- texture optimization
# Derived textures only (the originals in downloads/ are never touched): 8-bit PNG, box-downsampled by an integer
# factor, single channel for data maps. Hero assets keep 2k colour and normal maps. Budget: vegetation textures <= 400 MB
# additional Cycles memory.
TEX_OUT = REPO / "forest" / "assets" / "library" / "textures" / "vegetation"
HERO = {"fern_02", "shrub_02", "fir_sapling", "pine_sapling_small"}


def _png(path: Path, arr: np.ndarray) -> None:
    """Deterministic PNG writer (8-bit grey or RGB; filter 0; zlib level 9). arr rows are top -> bottom."""
    import struct
    import zlib

    h, w = arr.shape[:2]
    ctype = 0 if arr.ndim == 2 else 2
    raw = b"".join(b"\x00" + arr[r].tobytes() for r in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
    data += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    path.write_bytes(data)


def _lin_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def _texture_plan(stem: str) -> tuple[str, str, int]:
    """(asset slug, kind colour|normal|grey, target px) from an original file stem like fir_sapling_twigs_diff_2k."""
    slug = next(s for s in sorted(ASSETS, key=len, reverse=True) if stem.startswith(s))
    hero = slug in HERO
    if "_nor_gl" in stem:
        return slug, "normal", 2048 if hero else 1024
    if "_diff" in stem:
        return slug, "colour", 2048 if hero else 1024
    if "_alpha" in stem:
        return slug, "grey", 1024
    return slug, "grey", 1024 if hero else 512  # rough / mask / disp


def optimize_textures() -> dict:
    TEX_OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for im in list(bpy.data.images):
        if not im.filepath or im.users == 0:
            continue
        src = Path(bpy.path.abspath(im.filepath)).resolve()
        if "downloads" not in src.parts:
            continue
        stem = src.stem
        slug, kind, target = _texture_plan(stem)
        cs = im.colorspace_settings.name
        fresh = bpy.data.images.load(str(src), check_existing=False)
        fresh.colorspace_settings.name = cs
        w, h = fresh.size
        px = np.empty(w * h * 4, dtype=np.float32)
        fresh.pixels.foreach_get(px)
        px = px.reshape(h, w, 4)[::-1]  # Blender rows are bottom -> top
        is_float = fresh.is_float
        bpy.data.images.remove(fresh)
        if kind == "colour" and is_float and cs == "sRGB":
            px[..., :3] = _lin_to_srgb(px[..., :3])  # float buffers are scene-linear; store sRGB-encoded bytes
        k = w // target
        if k > 1:
            px = px[: target * k, : target * k].reshape(target, k, target, k, 4).mean(axis=(1, 3))
        arr = np.clip(np.round(px * 255.0), 0, 255).astype(np.uint8)
        arr = arr[..., :3] if kind in ("colour", "normal") else arr[..., 0]
        name = f"{stem.rsplit('_2k', 1)[0]}_{target}.png"
        dst = TEX_OUT / name
        _png(dst, np.ascontiguousarray(arr))
        new = bpy.data.images.load(str(dst), check_existing=False)
        new.colorspace_settings.name = cs
        new.name = name
        for m in bpy.data.materials:
            if m.node_tree is None:
                continue
            trees = [m.node_tree] + [n.node_tree for n in m.node_tree.nodes if n.type == "GROUP" and n.node_tree]
            for nt in trees:
                for n in nt.nodes:
                    if n.type == "TEX_IMAGE" and n.image == im:
                        n.image = new
        out[name] = {
            "source": str(src.relative_to(REPO)), "source_sha256": sha256(src), "source_px": [w, h],
            "source_float_buffer": is_float, "colorspace": cs, "kind": kind, "asset": slug,
            "path": str(dst.relative_to(REPO)), "sha256": sha256(dst), "px": [target, target],
            "channels": 3 if kind in ("colour", "normal") else 1,
            "method": f"box downsample x{k}; 8-bit PNG ({'RGB' if arr.ndim == 3 else 'grey'})"
                      + ("; linear->sRGB re-encode" if kind == "colour" and is_float and cs == "sRGB" else ""),
            "cycles_bytes_est": target * target * (4 if arr.ndim == 3 else 1),
            "source_cycles_bytes_est": w * h * 4 * (4 if is_float else 1),
        }
        bpy.data.images.remove(im)
    return out


def main() -> int:
    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    root = bpy.data.collections.new("99_Asset_Sources")
    bpy.context.scene.collection.children.link(root)
    manifest = json.loads(MANIFEST.read_text())["assets"]
    parts_out, assets_out = {}, {}
    for slug, (layer, cap, parts) in ASSETS.items():
        src = DL / slug / f"{slug}_2k.blend"
        names = sorted({p[1] for p in parts} | {p[2] for p in parts if p[2]})
        with bpy.data.libraries.load(str(src), link=False) as (data_from, data_to):
            missing = [n for n in names if n not in data_from.objects]
            if missing:
                raise RuntimeError(f"{slug}: {missing} not in the source file")
            data_to.objects = names  # objects + meshes + materials + images; never texts / worlds / scripts
        objs = {o.name: o for o in data_to.objects}
        for o in objs.values():  # evaluate author modifiers in the scene, then drop the appended objects
            bpy.context.scene.collection.objects.link(o)
        bpy.context.view_layer.update()
        a_src_tris, a_out_tris = 0, 0
        for part, o0, o1 in parts:
            src0 = evaluated_copy(objs[o0], f"{part}_src")
            V = verts(src0)
            cx, cy = (V[:, 0].min() + V[:, 0].max()) / 2, (V[:, 1].min() + V[:, 1].max()) / 2
            T = Matrix.Translation((-cx, -cy, 0.0))
            src0.transform(T)
            t_src = tris(src0)
            if t_src <= cap:
                L0, m0 = src0.copy(), {"method": "author LOD0 (evaluated)", "ratio": 1.0}
            else:
                L0 = decimate(src0, cap / t_src, f"{part}_L0")
                m0 = {"method": "Decimate collapse (triangulate) of author LOD0", "ratio": round(cap / t_src, 5),
                      "deviation": deviation(src0, L0)}
            L0.name = f"SRC_VEG_{part}_L0"
            if o1:
                L1 = evaluated_copy(objs[o1], f"SRC_VEG_{part}_L1")
                V1 = verts(L1)
                c1 = ((V1[:, 0].min() + V1[:, 0].max()) / 2, (V1[:, 1].min() + V1[:, 1].max()) / 2)
                L1.transform(Matrix.Translation((-c1[0], -c1[1], 0.0)))  # author LODs are laid out separately
                m1 = {"method": f"author LOD2 ({o1}, evaluated)", "deviation": deviation(L0, L1)}
            else:
                L1 = decimate(L0, L1_FRACTION, f"SRC_VEG_{part}_L1")
                m1 = {"method": "Decimate collapse (triangulate) of L0", "ratio": L1_FRACTION, "deviation": deviation(L0, L1)}
            V0 = verts(L0)
            dims = {"x": round(float(np.ptp(V0[:, 0])), 4), "y": round(float(np.ptp(V0[:, 1])), 4),
                    "z_min": round(float(V0[:, 2].min()), 4), "z_max": round(float(V0[:, 2].max()), 4)}
            levels = {}
            for k, (me, meth) in enumerate(((L0, m0), (L1, m1))):
                cname = link_level(root, part, k, me, layer)
                levels[f"L{k}"] = {"collection": cname, "tris": tris(me), "verts": len(me.vertices), "mesh_sha256": mesh_hash(me),
                                   "materials": [m.name for m in me.materials if m], **meth}
            parts_out[part] = {
                "part": part, "asset": slug, "layer": layer, "source_object": o0, "source_lod_object": o1,
                "source_tris_evaluated": t_src, "recentre_xy_m": [round(-cx, 6), round(-cy, 6)], "dimensions_m": dims,
                "above_step_height": dims["z_max"] > STEP_HEIGHT, "levels": levels,
            }
            a_src_tris += t_src
            a_out_tris += levels["L0"]["tris"]
            bpy.data.meshes.remove(src0)
        for o in list(objs.values()):
            bpy.data.objects.remove(o, do_unlink=True)
        assets_out[slug] = {"layer": layer, "parts": [p[0] for p in parts], "l0_cap_tris": cap,
                            "source_blend_sha256": sha256(src),
                            "manifest_blend_sha256": manifest[slug]["files"][f"{slug}_2k.blend"]["sha256"],
                            "source_tris_parts": a_src_tris, "l0_tris_parts": a_out_tris}
    # clean up: no worlds, texts or orphan data in the library
    for t in list(bpy.data.texts):
        bpy.data.texts.remove(t)
    for w in list(bpy.data.worlds):
        bpy.data.worlds.remove(w)
    for me in list(bpy.data.meshes):
        if me.users == 0:
            bpy.data.meshes.remove(me)
    textures = optimize_textures()
    images = {}
    for im in list(bpy.data.images):
        if im.users == 0:
            bpy.data.images.remove(im)
            continue
        if not im.filepath:
            continue
        p = Path(bpy.path.abspath(im.filepath)).resolve()
        px = list(im.size)
        t = textures.get(im.name, {})
        images[im.name] = {"path": str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p), "exists": p.exists(),
                           "px": px, "colorspace": im.colorspace_settings.name, "derived": bool(t),
                           "cycles_bytes_est": int(t.get("cycles_bytes_est", px[0] * px[1] * 4))}
    LIB.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(LIB), compress=True, relative_remap=True)
    Path(str(LIB) + "1").unlink(missing_ok=True)
    budget = {
        "unique_tris_L0": int(sum(p["levels"]["L0"]["tris"] for p in parts_out.values())),
        "unique_tris_L1": int(sum(p["levels"]["L1"]["tris"] for p in parts_out.values())),
        "source_tris_evaluated": int(sum(p["source_tris_evaluated"] for p in parts_out.values())),
        "texture_files": len(images),
        "texture_cycles_mb_est": round(sum(i["cycles_bytes_est"] for i in images.values()) / 2**20, 1),
        "texture_cycles_mb_est_source": round(sum(t["source_cycles_bytes_est"] for t in textures.values()) / 2**20, 1),
        "texture_budget_mb": 400,
        "texture_disk_mb": round(sum((REPO / t["path"]).stat().st_size for t in textures.values()) / 2**20, 2),
        "texture_estimate_note": "Cycles estimate: RGB 8-bit = 4 B/px, grey 8-bit = 1 B/px; float sources 16 B/px. "
                                 "To be confirmed with measured Cycles memory at ground-cover.",
        "parts": len(parts_out), "build_s": round(time.perf_counter() - t0, 1),
        "library_mb": round(LIB.stat().st_size / 2**20, 2),
    }
    budget["unique_tris_all_levels"] = budget["unique_tris_L0"] + budget["unique_tris_L1"]
    cat = {
        "schema": "saving_forest.vegetation_catalog/1", "step": "plant-library",
        "library_blend": str(LIB.relative_to(REPO)), "manifest": str(MANIFEST.relative_to(REPO)),
        "conventions": {"units": "m", "up": "+Z", "origin": "XY = bounding-box centre of L0; z = 0 = the scan's ground plane",
                        "levels": "L0 near / L1 far (render-only choice)", "physics": "none (visual only; soft obstacles tracked in vegetation-placement)",
                        "instancing": "link SRC_VEG_<part>_L<k> from the library"},
        "assets": assets_out, "parts": parts_out, "images": images, "textures": textures, "budget": budget,
    }
    CATALOG.write_text(json.dumps(cat, indent=1, sort_keys=True) + "\n")
    miss = [k for k, v in images.items() if not v["exists"]]
    print(f"VEG_LIBRARY parts {len(parts_out)} L0 {budget['unique_tris_L0']} L1 {budget['unique_tris_L1']} "
          f"source {budget['source_tris_evaluated']} images {len(images)} missing {miss} {budget['build_s']} s  "
          f"textures {budget['texture_cycles_mb_est']} MB est (source {budget['texture_cycles_mb_est_source']} MB, budget 400)")
    for part, p in parts_out.items():
        l0, l1 = p["levels"]["L0"], p["levels"]["L1"]
        dv = l0.get("deviation", {})
        print(f"  {part:24s} src {p['source_tris_evaluated']:7d} -> L0 {l0['tris']:6d} ({l0['method'][:14]}"
              f"{', dev p95 %.4f max %.4f' % (dv['p95_m'], dv['max_m']) if dv else ''}) L1 {l1['tris']:6d}  "
              f"h {p['dimensions_m']['z_max']:.2f} m")
    return 0 if not miss else 1


if __name__ == "__main__":
    sys.exit(main())
