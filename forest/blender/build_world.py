"""Terrain materials, trail blending, backdrop ring, diorama skirt, lighting, renders.

True-scale height-blended PBR ground, watertight terrain-following skirt and
backdrop, HDRI with a measured matched sun, bounded atmosphere, per-view studio/ground modes,
per-render ground masks for image checks, extended build report.

Run (headless):
    "$BLENDER" -b --factory-startup --python forest/blender/build_world.py -- \
        [--quality draft|preview|cinematic|none] [--views base_trail_a base_misty] [--res-scale 0.5] [--out-dir DIR]

Outputs:
    forest/blender/saving_forest_world.blend
    forest/exports/renders/base/<view>.png + <view>_ground_mask.npy (default out dir)
    forest/exports/renders/render_log.json        (cumulative; only for the default out dir)
    forest/exports/validation/base_build_report.json

The canonical terrain mesh is built exactly as in the layout (vertex z == heightfield); everything
added here is visual only (UVs, attributes, materials, backdrop, skirt, lights).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "."))

from forest.blender.common.backdrop import build_backdrop_ring, build_diorama_skirt  # noqa: E402
from forest.blender.common.cameras import RENDER_PRESETS, setup_cameras  # noqa: E402
from forest.blender.common.collections import link_to, scaffold_all  # noqa: E402
from forest.blender.common.lighting import set_view_mode, setup_cycles, setup_lighting  # noqa: E402
from forest.blender.common.materials import build_diorama_material, build_terrain_material, texture_sizes  # noqa: E402
from forest.blender.common.terrain import bake_semantic_attributes, build_terrain_mesh, measure_vertex_z  # noqa: E402
from forest.worldgen.io import heightfield_hash  # noqa: E402

LAYOUT = REPO / "forest" / "exports" / "layout"
RENDERS = REPO / "forest" / "exports" / "renders"
VALID = REPO / "forest" / "exports" / "validation"
BLEND_OUT = REPO / "forest" / "blender" / "saving_forest_world.blend"
REQUIRED_ATTRS = ["sf_trail_edge_dist", "sf_clearing_norm", "sf_pad_sdf", "sf_slope_deg", "sf_moisture", "sf_canopy_cover", "sf_north"]
MASK_W = 192  # ground-mask ray grid width (height follows the aspect ratio)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="base-scene")
    ap.add_argument("--quality", default="preview", choices=["draft", "preview", "cinematic", "interactive", "none"])
    ap.add_argument("--preset", default="both", help="accepted for scripts/build_all.sh compatibility; each view defines its own lighting")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--views", nargs="*", default=None)
    ap.add_argument("--res-scale", type=float, default=1.0)
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=None)
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- audit


def material_audit(mat) -> dict:
    sizes = texture_sizes()
    layers, colorspaces = {}, {}
    for node in mat.node_tree.nodes:
        if node.type == "GROUP" and node.node_tree and "sf_slug" in node.node_tree:
            ng = node.node_tree
            slug = ng["sf_slug"]
            scales = sorted({round(n["sf_uv_scale_per_m"], 6) for n in ng.nodes if n.type == "MAPPING" and "sf_uv_scale_per_m" in n})
            layers[slug] = {"size_m": sizes[slug], "uv_scales_per_m": scales}
            for n in ng.nodes:
                if n.type == "TEX_IMAGE" and n.image is not None:
                    colorspaces[n.image.name] = {"map": n.get("sf_map"), "colorspace": n.image.colorspace_settings.name}
    uses_zone_color = any(n.type == "ATTRIBUTE" and n.attribute_name == "sf_zone_color" for n in mat.node_tree.nodes)
    out = next(n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL")
    bumps = [n.inputs["Distance"].default_value for n in mat.node_tree.nodes if n.type == "BUMP"]
    normal_maps = [n.uv_map for n in mat.node_tree.nodes if n.type == "NORMAL_MAP"]
    return {
        "layers": layers,
        "images": colorspaces,
        "uses_debug_zone_color": uses_zone_color,
        "displacement_socket_linked": bool(out.inputs["Displacement"].is_linked),
        "displacement_method": getattr(mat, "displacement_method", "BUMP"),
        "bump_distances_m": bumps,
        "normal_map_uv": normal_maps,
    }


def validate(obj, H, meta) -> dict:
    report: dict = {"step": "base-scene", "pass": True, "issues": []}
    vz = measure_vertex_z(obj)
    err = float(np.max(np.abs(vz.astype(np.float64) - H.astype(np.float64))))
    report["vertex_z_max_err_m"] = err
    if err > 1e-5:
        report["pass"] = False
        report["issues"].append(f"vertex z max error {err:.2e} m")
    present = [a.name for a in obj.data.attributes]
    report["attributes_present"] = [a for a in REQUIRED_ATTRS if a in present]
    report["attributes_missing"] = [a for a in REQUIRED_ATTRS if a not in present]
    if report["attributes_missing"]:
        report["pass"] = False
        report["issues"].append(f"missing attributes {report['attributes_missing']}")
    report["terrain_uv_maps"] = [uv.name for uv in obj.data.uv_layers]
    report["terrain_vertices"] = len(obj.data.vertices)
    report["terrain_triangles"] = len(obj.data.polygons)
    if not obj.data.materials:
        report["pass"] = False
        report["issues"].append("terrain has no material")
    else:
        report["material"] = material_audit(obj.data.materials[0])
        report["material_tex_nodes"] = len(report["material"]["images"])
    report["heightfield_sha16"] = meta["heightfield_sha16"]
    return report


# --------------------------------------------------------------------------- ground mask


def ground_mask(scene, cam_obj, objs, width: int) -> np.ndarray:
    """True where a camera ray hits terrain / backdrop / skirt (False = sky or studio background).
    Row 0 = top of the image."""
    deps = bpy.context.evaluated_depsgraph_get()
    trees = [BVHTree.FromObject(o, deps) for o in objs if not o.hide_render]
    rx, ry = scene.render.resolution_x, scene.render.resolution_y
    hgt = max(1, round(width * ry / rx))
    frame = [cam_obj.matrix_world @ v for v in cam_obj.data.view_frame(scene=scene)]  # TR, BR, BL, TL
    tr, br, bl, tl = frame
    origin = cam_obj.matrix_world.translation
    fwd = (cam_obj.matrix_world.to_3x3() @ Vector((0, 0, -1))).normalized()
    mask = np.zeros((hgt, width), dtype=bool)
    for r in range(hgt):
        v = (r + 0.5) / hgt
        left = tl.lerp(bl, v)
        right = tr.lerp(br, v)
        for c in range(width):
            p = left.lerp(right, (c + 0.5) / width)
            if cam_obj.data.type == "ORTHO":
                o, d = p - fwd * 500.0, fwd
            else:
                o, d = origin, (p - origin).normalized()
            for t in trees:
                if t.ray_cast(o, d, 5000.0)[0] is not None:
                    mask[r, c] = True
                    break
    return mask


def render_view(scene, view, cfg, out_dir, quality, res_scale, samples, objs) -> dict:
    info = setup_lighting(cfg["lighting"], scene)
    setup_cycles(scene, quality)
    if samples:
        scene.cycles.samples = samples
    mode = cfg.get("view_mode", "ground")
    set_view_mode(scene, mode)
    studio = mode == "studio"
    objs["backdrop"].hide_render = studio
    objs["skirt"].hide_render = not studio
    rx, ry = cfg["resolution"]
    scene.render.resolution_x, scene.render.resolution_y = max(16, int(rx * res_scale)), max(16, int(ry * res_scale))
    cam = bpy.data.objects[cfg["camera"]]
    scene.camera = cam
    out = out_dir / f"{view}.png"
    scene.render.filepath = str(out)
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    elapsed = round(time.perf_counter() - t0, 1)
    mask = ground_mask(scene, cam, [objs["terrain"], objs["backdrop"], objs["skirt"]], MASK_W)
    np.save(out_dir / f"{view}_ground_mask.npy", mask)
    return {
        "camera": cfg["camera"],
        "lighting": cfg["lighting"],
        "view_mode": mode,
        "quality": quality,
        "samples": scene.cycles.samples,
        "resolution": [scene.render.resolution_x, scene.render.resolution_y],
        "elapsed_s": elapsed,
        "path": str(out.relative_to(REPO)) if out.is_relative_to(REPO) else str(out),
        "ground_mask": f"{view}_ground_mask.npy",
        "ground_fraction": float(mask.mean()),
        "exposure": info["exposure"],
        "look": info["look"],
        "camera_location": list(cam.location),
    }


# --------------------------------------------------------------------------- main


def main() -> int:
    t_start = time.perf_counter()
    args = parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    H = np.load(LAYOUT / "heightfield.npy")
    meta = json.loads((LAYOUT / "heightfield.json").read_text())
    assert meta["heightfield_sha16"] == heightfield_hash(H), "heightfield mismatch"
    seed = meta.get("seed", 20261121)
    print(f"base scene build_world.py — quality {args.quality}")

    cols = scaffold_all()
    terrain, _ = build_terrain_mesh(H, meta)
    link_to(terrain, cols["00_Terrain"])
    bake_semantic_attributes(terrain, H, meta, seed=seed)
    ground = build_terrain_material("SF_Terrain")
    terrain.data.materials.clear()
    terrain.data.materials.append(ground)

    backdrop, backdrop_info = build_backdrop_ring(H, meta, terrain, ground, cols["60_Backdrop"], seed)
    skirt, skirt_info = build_diorama_skirt(H, meta, build_diorama_material("SF_Diorama_Soil"), cols["65_Diorama"])
    setup_cameras(cols["80_Cameras"], meta)
    lighting = {p: setup_lighting(p) for p in ("misty", "sunny")}  # leaves 'sunny' active in the .blend
    set_view_mode(bpy.context.scene, "ground")
    setup_cycles(bpy.context.scene, "preview" if args.quality == "none" else args.quality)

    report = validate(terrain, H, meta)
    report["backdrop"] = backdrop_info
    report["skirt"] = skirt_info
    report["lighting"] = lighting
    for name, info in (("backdrop", backdrop_info), ("skirt", skirt_info)):
        if info["seam_max_abs_err_m"] > 1e-6:
            report["pass"] = False
            report["issues"].append(f"{name} seam error {info['seam_max_abs_err_m']:.2e} m")
    print(f"  validation: {'PASS' if report['pass'] else 'FAIL'} {report['issues']}")

    BLEND_OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT), compress=True)
    Path(str(BLEND_OUT) + "1").unlink(missing_ok=True)

    default_out = args.out_dir is None
    out_dir = args.out_dir or (RENDERS / "c2")
    if args.quality != "none" and not args.no_render:
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = RENDERS / "render_log.json"
        log = json.loads(log_path.read_text()) if log_path.exists() else {}
        objs = {"terrain": terrain, "backdrop": backdrop, "skirt": skirt}
        renders = {}
        for view, cfg in RENDER_PRESETS.items():
            if args.views and view not in args.views:
                continue
            print(f"  rendering {view} …")
            renders[view] = render_view(bpy.context.scene, view, cfg, out_dir, args.quality, args.res_scale, args.samples, objs)
            print(f"    {renders[view]['elapsed_s']} s, ground {renders[view]['ground_fraction']:.2f}")
        if default_out:
            for view, entry in renders.items():
                log[f"c2/{view}"] = entry
            log_path.write_text(json.dumps(log, indent=2, sort_keys=True) + "\n")
            report["renders"] = {f"c2/{k}": v for k, v in renders.items()}
        (out_dir / "render_summary.json").write_text(json.dumps(renders, indent=2, sort_keys=True) + "\n")

    report["runtime_s"] = round(time.perf_counter() - t_start, 1)
    if default_out:
        VALID.mkdir(parents=True, exist_ok=True)
        old = VALID / "base_build_report.json"
        prev = json.loads(old.read_text()) if old.exists() else {}
        if "renders" not in report and "renders" in prev and prev.get("step") == "base-scene":
            report["renders"] = prev["renders"]
        old.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    print(f"base scene {'PASS' if report['pass'] else 'ISSUES'} — {report['runtime_s']} s")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
