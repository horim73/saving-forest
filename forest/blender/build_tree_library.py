"""Build the reusable tree asset library from the Stage A skeletons.

Run (headless):
    "$BLENDER" -b --factory-startup --python forest/blender/build_tree_library.py -- [birch_v01 beech_v01 ...]

Outputs:
    forest/assets/library/trees.blend           (source collections SRC_TREE_<variant> under 99_Asset_Sources)
    forest/assets/asset_catalog.json            (per-variant dimensions, budgets, colliders, provenance)
    forest/exports/validation/c3a/library_build_report.json

Measurements are taken on the actual Blender meshes (not the skeleton): triangle counts, bounding
box height, DBH from trunk vertices at 1.3 m, collider containment of every trunk vertex in the robot
band (0.2-1.5 m), texture memory of every image the materials load. Never touches the world .blend.
"""

from __future__ import annotations

import hashlib
import json
import math
import resource
import sys
import time
import tomllib
from pathlib import Path

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "."))

from forest.blender.common.impostor import bake_impostor, impostor_mesh  # noqa: E402
from forest.blender.common.tree_materials import bark_material, leaf_material, shoot_material  # noqa: E402
from forest.blender.common.trees import (  # noqa: E402
    LOD_WOOD,
    TREES,
    build_leaves,
    build_shoots,
    build_wood,
    load_variant,
    mesh_stats,
    nested_keep,
    subset,
)
from forest.treegen.colliders import seg_dist  # noqa: E402

LIB = REPO / "forest" / "assets" / "library"
BLEND_OUT = LIB / "trees.blend"
CATALOG = REPO / "forest" / "assets" / "asset_catalog.json"
REPORT = REPO / "forest" / "exports" / "validation" / "c3a" / "library_build_report.json"
IMPOSTOR_DIR = LIB / "textures" / "impostors"


def _args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return argv


def _clean():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)


def _col(name, parent):
    c = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    if c.name not in [ch.name for ch in parent.children]:
        parent.children.link(c)
    return c


def _obj(name, me, mat, col, props):
    o = bpy.data.objects.new(name, me)
    me.materials.append(mat)
    col.objects.link(o)
    for k, v in props.items():
        o[k] = v
    return o


def _image_memory(mats) -> dict:
    imgs = {}
    for m in mats:
        for n in m.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image is not None:
                im = n.image
                w, h = im.size
                ch = im.channels
                imgs[im.name] = {"px": [w, h], "channels": ch, "colorspace": im.colorspace_settings.name,
                                 "path": bpy.path.abspath(im.filepath).replace(str(REPO) + "/", ""),
                                 "cycles_bytes_byte4": int(w * h * 4)}
    total = sum(v["cycles_bytes_byte4"] for v in imgs.values())
    return {"images": imgs, "total_mb_byte4": round(total / 2**20, 1)}


def _silhouette_keep(exposure, k, gamma, factor):
    """Keep probability p_i proportional to 0.2 + exposure^gamma (outline cards survive), normalised to an average
    of 1/k; each kept card grows by sqrt(1/p_i) * factor, so it carries the cover of the cards it replaces
    (outline cards grow little, hidden interior cards grow more). Deterministic golden-ratio hash."""
    e = np.clip(exposure, 0.0, 1.2)
    w = 0.2 + e ** gamma
    p = np.clip(w / (k * w.mean()), 1e-3, 1.0)
    for _ in range(4):  # renormalise after clipping so the expected count stays n/k
        p = np.clip(p * (len(p) / k) / p.sum(), 1e-3, 1.0)
    h = np.modf(np.arange(len(p)) * 0.6180339887498949)[0]
    keep = h < p
    grow = np.sqrt(1.0 / p) * factor
    return keep, np.maximum(grow, 1.0)


def _pull_inward(pos, exposure, dist, arrays):
    """Move enlarged outer cards toward the crown centroid by the amount they grew, so the outline of the
    reduced card set stays where the full set's outline was (inner cards, low exposure, barely move)."""
    key = "leaf_pos" if "leaf_pos" in arrays else "shoot_pos"
    c = arrays[key].mean(axis=0)
    v = c[None, :] - pos
    v /= np.linalg.norm(v, axis=1, keepdims=True).clip(1e-6)
    w = np.clip(exposure, 0.0, 1.0)
    return pos + v * (dist * w)[:, None]


def measure_mesh(wood_obj, rec) -> dict:
    me = wood_obj.data
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(float)
    lvl = np.empty(len(me.vertices), dtype=np.float32)
    me.attributes["sf_level"].data.foreach_get("value", lvl)
    trunk = co[lvl == 0]
    band = trunk[(trunk[:, 2] >= 0.2) & (trunk[:, 2] <= 1.5)]
    best = np.full(len(band), np.inf)
    for c in rec["colliders"]:
        f = np.array(c["fromto"])
        best = np.minimum(best, seg_dist(band, f[:3], f[3:]) - c["radius"])
    ring = trunk[np.abs(trunk[:, 2] - 1.3) < 0.06]
    cxy = ring[:, :2].mean(axis=0)
    dbh = 2.0 * float(np.hypot(*(ring[:, :2] - cxy).T).mean())
    return {
        "trunk_band_vertices": int(len(band)),
        "collider_max_outside_m": round(float(best.max()), 4),
        "collider_mean_overcoverage_m": round(float(-best[best < 0].mean()), 4),
        "dbh_mesh_m": round(dbh, 4),
        "wood_z_min_m": round(float(co[:, 2].min()), 3),
        "wood_z_max_m": round(float(co[:, 2].max()), 3),
    }


def main() -> int:
    t_all = time.perf_counter()
    cfg = tomllib.loads((REPO / "forest" / "config" / "trees.toml").read_text())
    vids = _args() or [v["id"] for v in cfg["variants"] if (TREES / v["id"] / "skeleton.npz").exists()]
    _clean()
    scene = bpy.context.scene
    src = _col("99_Asset_Sources", scene.collection)
    season = cfg["render"]["seasons"][cfg["render"]["default_season"]]
    catalog = json.loads(CATALOG.read_text()) if CATALOG.exists() else {"variants": {}}
    report = {"variants": {}, "budgets": cfg["budgets"]}
    atlas_dir = TREES / "atlases"
    mats_by_species = {}
    for vid in vids:
        t0 = time.perf_counter()
        arrays, rec = load_variant(vid)
        sp = rec["species"]
        spc = cfg["species"][sp]
        if sp not in mats_by_species:
            mats = {"bark": bark_material(sp)}
            if sp == "spruce":
                mats["foliage"] = shoot_material(season)
            else:
                mats["foliage"] = leaf_material(sp, season)
            mats_by_species[sp] = mats
        mats = mats_by_species[sp]
        col = _col(f"SRC_TREE_{vid}", src)
        lod0 = _col(f"SRC_TREE_{vid}_LOD0", col)
        props = {"sf_class": "tree", "sf_semantic_id": rec["sf_semantic_id"], "sf_variant": vid, "sf_species": sp,
                 "sf_physics": json.dumps({"colliders": rec["colliders"], "lod_independent": True})}
        seed = int(hashlib.sha256(vid.encode()).hexdigest()[:8], 16)  # deterministic (hash() is salted per process)
        wme, wst = build_wood(f"TREE_{vid}_LOD0_wood", arrays, rec, sp, spc["twig_min_radius_m"], rng_seed=seed)
        wood = _obj(f"TREE_{vid}_LOD0_wood", wme, mats["bark"], lod0, {**props, "sf_part": "wood", "sf_lod": 0, "sf_lod_gain": 1.0})
        if sp == "spruce":
            ad = json.loads((atlas_dir / "spruce_shoot_atlas.json").read_text())
            fme, fst = build_shoots(f"TREE_{vid}_LOD0_foliage", arrays, ad, card_scale=spc.get("shoot_card_scale", 1.0))
        else:
            ad = json.loads((atlas_dir / f"{sp}_spray.json").read_text())
            fme, fst = build_leaves(f"TREE_{vid}_LOD0_foliage", arrays, ad, bend=0.10 if sp == "birch" else 0.05, cup=0.0)
        fol = _obj(f"TREE_{vid}_LOD0_foliage", fme, mats["foliage"], lod0, {**props, "sf_part": "foliage", "sf_lod": 0, "sf_lod_gain": 1.0})
        for o in (wood, fol):
            o.pass_index = rec["sf_semantic_id"]
        col["sf_variant"] = vid
        col["sf_semantic_id"] = rec["sf_semantic_id"]
        # ---- LOD1/LOD2: same skeleton, fewer/thicker wood rings, nested card subsets scaled to keep cover area
        lods_info = {}
        lodcfg = cfg["lod"]["reduction"][sp]
        lod_objs = {}
        for lod in (1, 2):
            lw = dict(LOD_WOOD[lod])
            spo = cfg["lod"].get(f"lod{lod}_species", {}).get(sp, {})  # c3a-3 per-species LOD overrides
            if "wood_max_level" in spo:
                lw["max_level"] = spo["wood_max_level"]
            lc = _col(f"SRC_TREE_{vid}_LOD{lod}", col)
            wm, _ = build_wood(f"TREE_{vid}_LOD{lod}_wood", arrays, rec, sp, max(lw["min_radius"], spc["twig_min_radius_m"]), rng_seed=seed,
                               max_sides=lw["max_sides"], ring_step=lw["ring_step"], max_level=lw["max_level"])
            k = float(lodcfg[lod - 1])
            caf = cfg["lod"]["card_area_factor"]
            grow_f = math.sqrt(k) * spo.get("card_area_factor", caf[lod - 1] if isinstance(caf, list) else caf)
            pull = spo.get("inward_pull", cfg["lod"].get("inward_pull", [0.0, 0.0])[lod - 1])  # c3a-3: outline preservation
            shape = cfg["lod"].get("broadleaf_card_shape", ["hex", "hex"])[lod - 1]
            sil = spo.get("silhouette_gamma")  # c3a-3: silhouette-preserving decimation (LOD2)
            if sp == "spruce":
                if sil:
                    keep, g_i = _silhouette_keep(arrays["shoot_exposure"], k, sil, spo["card_area_factor"])
                    a2 = subset(arrays, "shoot", keep)
                    a2["shoot_length"] = a2["shoot_length"] * g_i[keep]
                    sc = spc.get("shoot_card_scale", 1.0)
                    if pull:
                        a2["shoot_pos"] = _pull_inward(a2["shoot_pos"], a2["shoot_exposure"],
                                                       0.5 * arrays["shoot_length"][keep] * sc * (g_i[keep] - 1.0) * pull, arrays)
                    fm, fs_ = build_shoots(f"TREE_{vid}_LOD{lod}_foliage", a2, ad, card_scale=sc, centered=True)
                    grow_f = float(np.mean(g_i[keep]))
                else:
                    keep = nested_keep(len(arrays["shoot_pos"]), k)
                    a2 = subset(arrays, "shoot", keep)
                    if pull:
                        sc = spc.get("shoot_card_scale", 1.0)
                        a2["shoot_pos"] = _pull_inward(a2["shoot_pos"], a2["shoot_exposure"],
                                                       0.5 * a2["shoot_length"] * sc * (grow_f - 1.0) * pull, arrays)
                    fm, fs_ = build_shoots(f"TREE_{vid}_LOD{lod}_foliage", a2, ad,
                                           card_scale=spc.get("shoot_card_scale", 1.0) * grow_f, centered=True)
            elif sil:
                keep, g_i = _silhouette_keep(arrays["leaf_exposure"], k, sil, spo["card_area_factor"])
                a2 = subset(arrays, "leaf", keep)
                gk = g_i[keep]
                a2["leaf_pos"] = a2["leaf_pos"] - a2["leaf_dir"] * (0.5 * a2["leaf_size"] * (gk - 1.0))[:, None]
                if pull:
                    a2["leaf_pos"] = _pull_inward(a2["leaf_pos"], a2["leaf_exposure"], 0.5 * a2["leaf_size"] * (gk - 1.0) * pull, arrays)
                a2["leaf_size"] = a2["leaf_size"] * gk
                fm, fs_ = build_leaves(f"TREE_{vid}_LOD{lod}_foliage", a2, ad, bend=0.0, cup=0.0, card_shape=shape)
                grow_f = float(np.mean(gk))
            else:
                keep = nested_keep(len(arrays["leaf_pos"]), k)
                a2 = subset(arrays, "leaf", keep)
                # enlarge about the card centre (half a spray length forward of its base): no spill past the crown
                a2["leaf_pos"] = a2["leaf_pos"] - a2["leaf_dir"] * (0.5 * a2["leaf_size"] * (grow_f - 1.0))[:, None]
                if pull:
                    a2["leaf_pos"] = _pull_inward(a2["leaf_pos"], a2["leaf_exposure"],
                                                  0.5 * a2["leaf_size"] * (grow_f - 1.0) * pull, arrays)
                a2["leaf_size"] = a2["leaf_size"] * grow_f
                fm, fs_ = build_leaves(f"TREE_{vid}_LOD{lod}_foliage", a2, ad, bend=0.0, cup=0.0, card_shape=shape)
            gain = float(cfg["lod"]["gain"][sp][lod - 1])
            wo = _obj(f"TREE_{vid}_LOD{lod}_wood", wm, mats["bark"], lc, {**props, "sf_part": "wood", "sf_lod": lod, "sf_lod_gain": gain})
            fo = _obj(f"TREE_{vid}_LOD{lod}_foliage", fm, mats["foliage"], lc, {**props, "sf_part": "foliage", "sf_lod": lod, "sf_lod_gain": gain})
            for o in (wo, fo):
                o.pass_index = rec["sf_semantic_id"]
            t = mesh_stats(wo)["tris"] + mesh_stats(fo)["tris"]
            bud = cfg["budgets"]["library"][f"lod{lod}_tris"]
            lods_info[f"LOD{lod}"] = {"collection": lc.name, "tris": t, "budget_tris": bud, "within_budget": t <= bud,
                                      "foliage_cards": fs_["cards"], "card_reduction": k, "card_scale": round(grow_f, 3)}
            lod_objs[lod] = (wo, fo)
        # ---- LOD3: crossed impostor (6 vertical cards + 1 horizontal)
        m_ = rec["measured_stage_a"]
        # c3a-3: bake from LOD0 (the reference look; LOD0 objects carry gain 1.0) -> no inherited LOD1 error
        atlas_path, imp_info = bake_impostor(vid, (wood, fol), m_["height_m"], m_["crown_diameter_m"], IMPOSTOR_DIR)
        imp_info["baked_from"] = "LOD0"
        lc3 = _col(f"SRC_TREE_{vid}_LOD3", col)
        im_me, im_mat = impostor_mesh(f"TREE_{vid}_LOD3_impostor", atlas_path, imp_info)
        io = _obj(f"TREE_{vid}_LOD3_impostor", im_me, im_mat, lc3, {**props, "sf_part": "impostor", "sf_lod": 3,
                                                                     "sf_lod_gain": float(cfg["lod"]["gain"][sp][2]),
                                                                     "sf_lod_gain_top": float(cfg["lod"].get("gain_top", {}).get(sp, 1.0))})
        io.pass_index = rec["sf_semantic_id"]
        t3 = mesh_stats(io)["tris"]
        lods_info["LOD3"] = {"collection": lc3.name, "tris": t3, "budget_tris": cfg["budgets"]["library"]["lod3_tris"],
                             "within_budget": t3 <= cfg["budgets"]["library"]["lod3_tris"], "impostor": imp_info,
                             "texture": str(atlas_path.relative_to(REPO))}
        dt = time.perf_counter() - t0
        ws, fs = mesh_stats(wood), mesh_stats(fol)
        mm = measure_mesh(wood, rec)
        fco = np.empty(len(fol.data.vertices) * 3, dtype=np.float32)
        fol.data.vertices.foreach_get("co", fco)
        height_mesh = float(max(fco[2::3].max(), mm["wood_z_max_m"]))
        tris = ws["tris"] + fs["tris"]
        budget = cfg["budgets"]["library"]["lod0_tris"][sp]
        texmem = _image_memory([mats["bark"], mats["foliage"]])
        entry = {
            "id": vid, "species": sp, "latin": rec["latin"], "sf_semantic_id": rec["sf_semantic_id"],
            "generator_version": rec["generator_version"], "skeleton_sha256": rec["skeleton_sha256"],
            "collection": col.name, "lods": {"LOD0": {"collection": lod0.name, "wood_tris": ws["tris"], "foliage_tris": fs["tris"],
                                                      "tris": tris, "budget_tris": budget, "within_budget": tris <= budget,
                                                      "foliage_cards": fst["cards"]}, **lods_info},
            "lod_bands_m": cfg["lod"]["bands_m"], "instance_collections": "instance SRC_TREE_<id>_LOD<k>, never the parent",
            "age_class": rec.get("age_class", "mature"), "form": rec.get("form", "single stem"),
            "dimensions_mesh": {"height_m": round(height_mesh, 3), "dbh_m": mm["dbh_mesh_m"],
                                "base_sink_m": rec["measured_stage_a"]["base_sink_m"], "z_min_m": mm["wood_z_min_m"]},
            "dimensions_stage_a": rec["measured_stage_a"],
            "colliders": rec["colliders"], "collider_check_mesh": {k: mm[k] for k in ("trunk_band_vertices", "collider_max_outside_m", "collider_mean_overcoverage_m")},
            "obstructions_summary": {"n_woody": rec["obstructions"]["n_woody"], "n_substantial": rec["obstructions"]["n_substantial"],
                                     "detail": f"forest/exports/trees/{vid}/tree.json#obstructions"},
            "materials": {"bark": mats["bark"].name, "foliage": mats["foliage"].name},
            "texture_memory": texmem,
            "build_s": round(dt, 2),
        }
        catalog["variants"][vid] = entry
        report["variants"][vid] = {"build_s": round(dt, 2), "tris": tris, "within_budget": tris <= budget,
                                   "lod_tris": {k: v["tris"] for k, v in lods_info.items()},
                                   "collider_max_outside_m": mm["collider_max_outside_m"], "dbh_mesh_m": mm["dbh_mesh_m"],
                                   "height_mesh_m": round(height_mesh, 3), "texture_mb": texmem["total_mb_byte4"]}
        print(f"{vid}: {dt:.1f}s LOD0 wood {ws['tris']} + foliage {fs['tris']} = {tris} tris (budget {budget}); LODs "
              f"{ {k: v['tris'] for k, v in lods_info.items()} }; "
              f"collider outside {mm['collider_max_outside_m']*100:.2f} cm; DBH mesh {mm['dbh_mesh_m']:.3f}; textures {texmem['total_mb_byte4']} MB")
    # library-wide texture memory (shared materials counted once)
    allmats = [m for d in mats_by_species.values() for m in d.values()]
    report["library_texture_memory"] = _image_memory(allmats)["total_mb_byte4"]
    report["library_tris_total"] = sum(v["tris"] + sum(v["lod_tris"].values()) for v in report["variants"].values())
    report["library_tris_lod0"] = sum(v["tris"] for v in report["variants"].values())
    imp_mb = sum(round(i.size[0] * i.size[1] * 4 / 2**20, 1) for i in bpy.data.images if i.name.startswith("IMPOSTOR_"))
    report["library_texture_memory"] = round(report["library_texture_memory"] + imp_mb, 1)
    report["impostor_texture_mb"] = imp_mb
    LIB.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT), compress=True)
    bpy.ops.file.make_paths_relative()  # textures referenced relative to the library (no packing)
    bpy.ops.wm.save_mainfile(compress=True)
    report["blend_mb"] = round(BLEND_OUT.stat().st_size / 2**20, 1)
    report["total_s"] = round(time.perf_counter() - t_all, 1)
    report["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2)
    catalog["library_blend"] = str(BLEND_OUT.relative_to(REPO))
    catalog["conventions"] = {"units": "m", "up": "+Z", "origin": "trunk axis at nominal ground contact (z=0); trunk continues to -base_sink_m",
                              "colliders": "per variant, LOD-independent, tree-local frame", "naming": "instances TREE_<species>_v<NN>_<NNNN> (placement)"}
    CATALOG.write_text(json.dumps(catalog, indent=1, sort_keys=True) + "\n")
    # provenance of the baked impostor atlases (derived from the CC0-derived library itself)
    dpath = REPO / "forest" / "assets" / "derived_trees.json"
    drec = json.loads(dpath.read_text()) if dpath.exists() else {}
    outs = {}
    for f in sorted(IMPOSTOR_DIR.glob("*_impostor.png")):
        outs[f.name] = {"path": str(f.relative_to(REPO)), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    drec["textures/impostors"] = {"kind": "derived texture (orthographic Cycles bakes of each variant's LOD1)",
                                  "script": "forest/blender/common/impostor.py:bake_impostor",
                                  "sources": "forest/assets/library/trees.blend LOD1 meshes + the textures recorded above",
                                  "outputs": outs, "license": "CC0 (derived from CC0 and procedural inputs)"}
    dpath.write_text(json.dumps(drec, indent=1, sort_keys=True) + "\n")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(f"library: {report['library_tris_total']} tris, textures {report['library_texture_memory']} MB, "
          f"{report['blend_mb']} MB .blend, {report['total_s']} s, peak RSS {report['peak_rss_gb']} GB")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
