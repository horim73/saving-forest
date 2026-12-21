"""Early visual step renders of the populated forest (reads the world .blend; never saves it).

Run (headless, after build_forest.py):
    "$BLENDER" -b --factory-startup --python forest/blender/render_forest.py -- \
        [--views aerial_top oblique trail_a trail_c_se walk] [--quality draft|preview] [--res-scale 1.0] [--samples N]

Per view: LODs are assigned by the distance from the camera to each tree's vertical axis (trees.toml [lod]
bands; render-only — transforms, colliders and placements never change), the base scene lighting preset is applied,
transparent bounces are raised to 32 (trees.toml [render]), the default season and per-instance colour variation
(SF_InstanceVar = 1) are set. Cameras for the placement views are created in memory from the trail polylines.

Outputs:
    forest/exports/renders/c3b/<view>.png, walk/walk_<NN>.png
    forest/exports/renders/c3b/render_log.json    (time, Cycles peak, process RSS, LOD counts, triangles)
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
import tomllib
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "."))

from forest.blender.common.backdrop_veg import apply_haze, backdrop_understory_objects, set_backdrop_view  # noqa: E402
from forest.blender.common.cameras import _ground_z, _trail_pose  # noqa: E402
from forest.blender.common.forest import OBST_CATALOG, assign_lods, load_placements, obstacle_objects, tree_objects  # noqa: E402
from forest.blender.common.lighting import set_view_mode, setup_cycles, setup_lighting  # noqa: E402
from forest.blender.common.tree_materials import set_season  # noqa: E402

WORLD = REPO / "forest" / "blender" / "saving_forest_world.blend"
OUT = REPO / "forest" / "exports" / "renders" / "c3b"
TREES_CFG = tomllib.loads((REPO / "forest" / "config" / "trees.toml").read_text())
BANDS = TREES_CFG["lod"]["bands_m"]
TRANSPARENT = int(TREES_CFG["render"]["transparent_max_bounces"])
WALK_FRAMES = 8
BD_CFG = tomllib.loads((REPO / "forest" / "config" / "world.toml").read_text())["backdrop"]
LOD_TRIS = {k: [int(v["lods"][f"LOD{i}"]["tris"]) for i in range(4)]
            for k, v in json.loads((REPO / "forest" / "assets" / "asset_catalog.json").read_text())["variants"].items()}

def parse():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", nargs="*", default=["aerial_top", "oblique", "trail_a", "trail_b_nw", "walk"])
    ap.add_argument("--quality", default="preview", choices=["draft", "preview"])
    ap.add_argument("--res-scale", type=float, default=1.0)
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--walk-frames", type=int, nargs="*", default=None, help="subset of walk frame indices")
    ap.add_argument("--max-lod", type=int, default=3, help="render-only LOD cap (diagnostics; 3 = trees.toml bands as-is)")
    ap.add_argument("--transparent-bounces", type=int, default=0, help="override trees.toml [render] (diagnostics)")
    ap.add_argument("--tag", default="", help="suffix for output names / log keys (diagnostic variants)")
    ap.add_argument("--hide-obstacles", action="store_true", help="render-only: hide 30_Obstacles (obstacle before/after)")
    ap.add_argument("--hide-trees", action="store_true", help="render-only: hide 20_Trees (obstacle distribution view)")
    ap.add_argument("--veg", default="off", choices=["off", "ground", "all"], help="vegetation layers (render-only switch)")
    ap.add_argument("--veg-tier", default="cinematic", choices=["cinematic", "preview", "interactive"])
    ap.add_argument("--no-veg-cull", action="store_true", help="disable the render-only distance / view-cone culling")
    ap.add_argument("--engine", default="cycles", choices=["cycles", "eevee"], help="eevee = the interactive preset")
    ap.add_argument("--obstacle-placements", default=None,
                    help="render-only: re-pose obstacles in memory from another placements.json (matched 'before' views)")
    ap.add_argument("--backdrop", default="off", choices=["off", "on"],
                    help="backdrop visual-only edge / background (61_Backdrop_Vegetation); off = without it")
    ap.add_argument("--backdrop-parts", nargs="*", default=["trees", "understory", "shell"],
                    help="diagnostics: which backdrop parts to show with --backdrop on")
    ap.add_argument("--haze", default="standard", choices=["standard", "restrained"], help="restrained = restrained world.toml [backdrop.haze] override")
    ap.add_argument("--litter", default="on", choices=["on", "off"], help="litter items (50_Litter); off = without them")
    ap.add_argument("--cabin", default="on", choices=["on", "off"], help="cabin (10_Cabin); off = without it")
    ap.add_argument("--lighting-profile", default=None,
                    help="lighting-profile render-time lighting / exposure / atmosphere profile (TOML); none = the default look")
    ap.add_argument("--out", default=str(OUT))
    return ap.parse_args(argv)


def camera(name, loc, target, lens=35.0, ortho=None):
    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    cam = bpy.data.cameras.new(name)
    cam.lens = lens
    cam.clip_start = 0.05
    cam.clip_end = 3000.0
    if ortho:
        cam.type = "ORTHO"
        cam.ortho_scale = ortho
    o = bpy.data.objects.new(name, cam)
    bpy.context.scene.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return o


def _veg_field(name):
    return np.load(REPO / "forest" / "exports" / "vegetation" / "fields" / f"{name}.npy")


def _field_at(F, x, y, r=0.5):
    n = F.shape[0]
    j = int(np.clip((x + 50) / r, 0, n - 1))
    i = int(np.clip((y + 50) / r, 0, n - 1))
    return float(F[i, j])


def species_views(doc) -> dict:
    """For each species: the trail-edge camera (eye 1.6 m) whose 8-20 m view into the forest has the highest mean share."""
    shares = {s: _veg_field(f"share_{s}") for s in ("birch", "beech", "spruce")}
    cover = _veg_field("cover")
    trails = [t for t in json.loads((REPO / "forest" / "exports" / "layout" / "trails.json").read_text())["trails"] if t["class"] != "yard"]
    trunks = [(t["location"][0], t["location"][1], t["footprint_r_m"]) for t in doc["trees"]]
    best = {}
    for t in trails:
        P = np.asarray(t["points"])
        for k in range(2, len(P) - 2, 3):
            p, d = P[k], P[k + 1] - P[k - 1]
            d = d / (np.linalg.norm(d) + 1e-9)
            for side in (1, -1):
                nrm = np.array([-d[1], d[0]]) * side
                look = nrm * 0.85 + d * 0.5
                look = look / np.linalg.norm(look)
                cam = p + nrm * (t["width_m"] / 2 - 0.3)
                if np.any(np.abs(cam) > 47):
                    continue
                samples = [cam + look * r for r in np.linspace(8, 20, 7)]
                if any(np.any(np.abs(q) > 49) for q in samples):
                    continue
                blocked = any(math.hypot(x - c, y - e) < r + 0.5 for x, y, r in trunks
                              for c, e in [cam + look * 2.5, cam + look * 5.0])
                if blocked:
                    continue
                cv = np.mean([_field_at(cover, *q) for q in samples])
                for sp, F in shares.items():
                    sc = np.mean([_field_at(F, *q) for q in samples]) * (0.5 + cv)
                    if sp not in best or sc > best[sp][0]:
                        best[sp] = (sc, cam.copy(), look.copy())
    out = {}
    for sp, (sc, cam, look) in best.items():
        tgt = cam + look * 12
        out[f"understory_{sp}"] = {"cam": (f"CAM_C4_Understory_{sp}", (cam[0], cam[1], _ground_z(*cam) + 1.5),
                                           (tgt[0], tgt[1], _ground_z(*tgt) + 1.2), 24.0),
                                   "mode": "ground", "light": "sunny", "res": (1280, 720), "samples": 128, "score": round(float(sc), 3)}
    return out


def hazel_closeup(doc):
    veg = REPO / "forest" / "exports" / "vegetation"
    man = json.loads((veg / "vegetation_manifest.json").read_text())
    tab = man["variants"]["L6_shrub"]
    pos = np.load(veg / "L6_shrub_pos.npy")
    var = np.load(veg / "L6_shrub_variant.npy")
    trails = [t for t in json.loads((REPO / "forest" / "exports" / "layout" / "trails.json").read_text())["trails"] if t["class"] != "yard"]
    trunks = [(t["location"][0], t["location"][1], t["footprint_r_m"]) for t in doc["trees"]]
    cands = []
    for k in range(len(pos)):
        if tab[int(var[k])]["kind"] != "hazel":
            continue
        q = pos[k, :2].astype(np.float64)
        for t in trails:
            P = np.asarray(t["points"])
            j = int(np.argmin(np.hypot(*(P - q).T)))
            dist = float(np.hypot(*(P[j] - q)))
            cam = P[j]
            ok = not any(math.hypot(x - u, y - v) < r + 0.4 for x, y, r in trunks for u, v in [cam + (q - cam) * f for f in (0.3, 0.6)])
            if ok and dist < 9:
                cands.append((dist, k, cam))
    if not cands:
        return None
    dist, k, cam = min(cands, key=lambda c: c[0])
    q = pos[k]
    h = tab[int(var[k])]["height"]
    return {"cam": ("CAM_C4_Shrub_Closeup", (cam[0], cam[1], _ground_z(*cam) + 1.5), (float(q[0]), float(q[1]), float(q[2]) + 0.45 * h), 30.0),
            "mode": "ground", "light": "sunny", "res": (1280, 720), "samples": 128, "target_shrub": int(k)}


def view_specs() -> dict:
    specs = {
        # full-forest overviews (studio background as the base scene aerial / diorama views)
        "aerial_top": {"camera": "CAM_Aerial_TopDown", "mode": "studio", "light": "sunny", "res": (1200, 1200), "samples": 96},
        "oblique": {"camera": "CAM_Oblique_Diorama", "mode": "studio", "light": "sunny", "res": (1440, 960), "samples": 96},
    }
    # trail A: the base scene trail-A pose (A_east 0.80 -> 0.42, eye 1.6 m), framed for the canopy as the tree library terrain look-dev
    loc, tgt = _trail_pose("A_east", 0.80, 0.42, eye=1.6, tgt_h=1.0)
    specs["trail_a"] = {"cam": ("CAM_C3b_Trail_A", loc, (tgt[0], tgt[1], tgt[2] + 4.0), 22.0), "mode": "ground",
                        "light": "sunny", "res": (1280, 720), "samples": 128}
    # first variation attempt (kept for the record): looks into the sun (azimuth -34 deg) -> backlit, rejected
    loc, _ = _trail_pose("C", 0.66, 0.70, eye=1.6, tgt_h=1.0)
    tgt = (34.0, -34.0, _ground_z(34.0, -34.0) + 6.0)
    specs["trail_c_se"] = {"cam": ("CAM_C3b_Trail_C_SE", loc, tgt, 22.0), "mode": "ground", "light": "sunny",
                           "res": (1280, 720), "samples": 128}
    # variation (sun behind the camera): trail B north looking WNW across beech / birch to the NW-hill spruce stand
    loc, _ = _trail_pose("B_north", 0.45, 0.50, eye=1.6, tgt_h=1.0)
    tgt = (-30.0, 37.0, _ground_z(-30.0, 37.0) + 5.0)
    specs["trail_b_nw"] = {"cam": ("CAM_C3b_Trail_B_NW", loc, tgt, 22.0), "mode": "ground", "light": "sunny",
                           "res": (1280, 720), "samples": 128}
    # The tallest rock-cluster anchor, camera 7 m away on the sun side (sun azimuth -34 deg), eye 1.6 m
    doc = load_placements()
    anchors = [o for o in doc.get("obstacles", []) if o.get("role") == "anchor"]
    trunks = [(t["location"][0], t["location"][1], t["footprint_r_m"] + 0.6) for t in doc["trees"]]

    def clear(ax, ay, cx, cy):  # no trunk within 0.6 m of the camera -> rock sightline
        for x, y, r in trunks:
            dx, dy = cx - ax, cy - ay
            u = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
            if math.hypot(ax + u * dx - x, ay + u * dy - y) < r:
                return False
        return True

    pick = None
    for a in sorted(anchors, key=lambda o: -o["height_m"]):  # tallest anchor with an unobstructed sun-side view
        ax, ay = a["location"][:2]
        for daz in (25.0, 0.0, 50.0, -25.0, 75.0):
            az = math.radians(-34.0 + daz)
            cx, cy = ax + 7.0 * math.cos(az), ay + 7.0 * math.sin(az)
            if abs(cx) < 49 and abs(cy) < 49 and clear(ax, ay, cx, cy):
                pick = (a, cx, cy)
                break
        if pick:
            break
    if pick:
        a, cx, cy = pick
        ax, ay = a["location"][:2]
        specs["obstacle_closeup"] = {"cam": ("CAM_C3b_Obstacle_Closeup", (cx, cy, _ground_z(cx, cy) + 1.6),
                                             (ax, ay, _ground_z(ax, ay) + 0.4), 28.0),
                                     "mode": "ground", "light": "sunny", "res": (1280, 720), "samples": 128, "target": a["name"]}
    # A relocated log of the trail-A view, seen from the nearest trail point at eye height
    moved = [o for o in doc.get("obstacles", []) if o.get("relocation") and o["relocation"]["view"] == "trail_a" and o["class"] == "log"]
    if moved:
        lg = min(moved, key=lambda o: o["sf_instance_id"])
        c = np.asarray(lg["footprint_xy"]).mean(0)
        trails = json.loads((REPO / "forest" / "exports" / "layout" / "trails.json").read_text())["trails"]
        best = None
        for t in trails:
            P = np.asarray(t["points"])
            d = np.hypot(*(P - c).T)
            k = int(np.argmin(d))
            if best is None or d[k] < best[0]:
                best = (float(d[k]), P[k], P[min(k + 1, len(P) - 1)] - P[max(k - 1, 0)])
        _, q, tan = best
        tan = tan / np.linalg.norm(tan)
        side = 1.0 if (c - q) @ np.array([-tan[1], tan[0]]) > 0 else -1.0
        cam_xy = q - 2.5 * tan * np.sign((c - q) @ tan or 1.0) - 0.3 * side * np.array([-tan[1], tan[0]])
        specs["relocated_closeup"] = {"cam": ("CAM_C3b_Relocated_Closeup", (cam_xy[0], cam_xy[1], _ground_z(*cam_xy) + 1.6),
                                              (c[0], c[1], _ground_z(*c) + 0.3), 26.0),
                                      "mode": "ground", "light": "sunny", "res": (1280, 720), "samples": 128, "target": lg["name"]}
    # From a trail edge looking into the stand richest in one species (vegetation-placement fields)
    specs.update(species_views(doc))
    # The hazel nearest a trail with an unobstructed view from the trail centre
    hz = hazel_closeup(doc)
    if hz:
        specs["shrub_closeup"] = hz
    # Looking out of the world along the trail exits and from the yard
    for key, trail, f0, f1, tgt_h, lens in (("horizon_a_west", "A_west", 0.34, 0.0, 6.0, 24.0),
                                            ("horizon_b_north", "B_north", 0.34, 0.0, 6.0, 24.0),
                                            ("depth_a_east", "A_east", 0.30, 1.0, 5.0, 30.0)):
        loc, tgt = _trail_pose(trail, f0, f1, eye=1.6, tgt_h=1.0)
        d = np.array(tgt[:2]) - np.array(loc[:2])
        far = np.array(tgt[:2]) + d / np.linalg.norm(d) * 40.0  # aim 40 m beyond the exit (horizon in frame)
        specs[key] = {"cam": (f"CAM_C4_4_{key}", loc, (far[0], far[1], loc[2] + tgt_h - 1.0), lens), "mode": "ground",
                      "light": "sunny", "res": (1280, 720), "samples": 128}
    yloc = (1.0, -9.0)
    specs["yard_boundary"] = {"cam": ("CAM_C4_4_yard_boundary", (yloc[0], yloc[1], _ground_z(*yloc) + 1.6),
                                      (-12.0, -62.0, _ground_z(-10.0, -49.5) + 7.0), 24.0),
                              "mode": "ground", "light": "sunny", "res": (1280, 720), "samples": 128}
    sloc = (1.8, 40.0)  # above the canopy over the north trail exit: the band, the shell and the distant treeline
    specs["treeline_silhouette"] = {"cam": ("CAM_C4_4_treeline_silhouette", (sloc[0], sloc[1], _ground_z(*sloc) + 33.0),
                                            (10.0, 190.0, _ground_z(*sloc) + 16.0), 30.0),
                                    "mode": "ground", "light": "sunny", "res": (1280, 720), "samples": 128}
    # The east glade (sunlit meadow) from its west rim, sun from the right-behind
    gl, _ = _trail_pose("A_east", 0.38, 0.5, eye=1.6, tgt_h=1.0)  # on the trail tread at the glade's north rim
    specs["glade_east"] = {"cam": ("CAM_C4_5_glade_east", gl, (32.0, -9.0, _ground_z(32.0, -9.0) + 2.0), 24.0),
                           "mode": "ground", "light": "sunny", "res": (1280, 720), "samples": 128}
    # cabin views (references 6 and 7) and the robot home port
    pz = json.loads((REPO / "forest" / "exports" / "layout" / "heightfield.json").read_text())["cabin_pad_height_m"]
    zf = pz + 0.35
    specs["cabin_exterior"] = {"cam": ("CAM_C5_Cabin_Exterior", (-6.8, -13.6, pz + 1.7), (0.6, -2.6, pz + 2.3), 26.0),
                               "mode": "ground", "light": "sunny", "res": (1280, 720), "samples": 128}
    specs["cabin_interior"] = {"cam": ("CAM_C5_Cabin_Interior", (2.7, -0.55, zf + 1.5), (-2.9, 0.45, zf + 0.85), 18.0),
                               "mode": "ground", "light": "sunny", "res": (1280, 720), "samples": 128}
    specs["utility_station"] = {"cam": ("CAM_C5_Utility_Station", (11.2, -2.0, pz + 1.5), (4.6, 0.1, zf + 0.75), 26.0),
                                "mode": "ground", "light": "sunny", "res": (1280, 720), "samples": 128}
    # A close-up of litter_zone_03 (B south / south glade) and a wider view of litter_zone_02 (A east)
    lm = REPO / "forest" / "exports" / "litter" / "litter_manifest.json"
    if lm.exists():
        lit = json.loads(lm.read_text())["items"]
        from itertools import combinations

        for key, zone, dist, eye, lens, az in (("litter_closeup", "litter_zone_03", 1.5, 0.85, 35.0, -34.0),
                                               ("litter_zone", "litter_zone_02", 4.2, 1.5, 30.0, -110.0)):
            pts = np.array([i["location"] for i in lit if i["zone"] == zone])
            if key == "litter_closeup":  # the tightest three-item cluster, front-lit (camera on the sun side)
                tri = min(combinations(range(len(pts)), 3), key=lambda t: max(np.linalg.norm(pts[a, :2] - pts[b, :2])
                                                                              for a, b in combinations(t, 2)))
                c = pts[list(tri)].mean(0)
            else:
                c = pts.mean(0)
            a = math.radians(az)
            cam_xy = (c[0] + dist * math.cos(a), c[1] + dist * math.sin(a))
            specs[key] = {"cam": (f"CAM_C6_{key}", (cam_xy[0], cam_xy[1], _ground_z(*cam_xy) + eye), (c[0], c[1], c[2] + 0.05), lens),
                          "mode": "ground", "light": "sunny", "res": (1280, 720), "samples": 128, "zone": zone}
    # walkthrough: trail A west, from near the west edge toward the home clearing; look 10 m ahead
    for k in range(WALK_FRAMES):
        f0 = 0.08 + k * (0.78 - 0.08) / (WALK_FRAMES - 1)
        loc, tgt = _trail_pose("A_west", f0, min(f0 + 0.24, 1.0), eye=1.6, tgt_h=2.6)
        specs[f"walk/walk_{k:02d}"] = {"cam": (f"CAM_C3b_Walk_{k:02d}", loc, tgt, 24.0), "mode": "ground", "light": "sunny",
                                      "res": (800, 450), "samples": 48, "walk": k}
    return specs


def machine_load() -> dict:
    """1/5/15-min load average and the CPU used by every non-Blender process (sum of ps %CPU)."""
    import os
    import subprocess

    other = 0.0
    try:
        out = subprocess.run(["ps", "-Ao", "pcpu=,comm="], capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and "Blender" not in parts[1]:
                other += float(parts[0])
    except Exception:  # pragma: no cover
        other = -1.0
    return {"loadavg": [round(x, 2) for x in os.getloadavg()], "other_cpu_pct": round(other, 1)}


def main() -> int:
    args = parse()
    out = Path(args.out)
    bpy.ops.wm.open_mainfile(filepath=str(WORLD))
    scene = bpy.context.scene
    doc = load_placements()
    objs = tree_objects()
    assert len(objs) == len(doc["trees"]), "world .blend is out of date: run build_forest.py"
    obst = obstacle_objects()
    assert len(obst) == len(doc.get("obstacles", [])), "world .blend obstacles are out of date: run build_forest.py"
    if args.obstacle_placements:  # matched before/after: same scene, obstacle poses from an archived placements.json
        from mathutils import Quaternion
        alt = {o["name"]: o for o in json.loads(Path(args.obstacle_placements).read_text())["obstacles"]}
        assert set(alt) == {o.name for o in obst}, "--obstacle-placements must contain the same obstacle identities"
        for o in obst:
            a = alt[o.name]
            o.location = Vector(a["location"])
            o.rotation_quaternion = Quaternion(a["rotation_quat_wxyz"])
            o.scale = (a["scale"],) * 3
    from forest.blender.common.vegetation import GROUND, LAYERS, set_view, veg_objects

    vobjs = veg_objects()
    veg_layers = [] if args.veg == "off" else (GROUND if args.veg == "ground" else LAYERS)
    tiers = None if args.veg_tier == "cinematic" else tomllib.loads((REPO / "forest" / "config" / "world.toml").read_text())["vegetation"]["tiers"][args.veg_tier]
    for o in vobjs.values():
        o.hide_render = True
        o.modifiers["SF_VegInstancer"].show_viewport = True  # evaluate in background renders
    for o in obst:  # render-only visibility switches (nothing is saved)
        o.hide_render = args.hide_obstacles
    for o in objs:
        o.hide_render = args.hide_trees
    obst_tris = 0
    if obst and not args.hide_obstacles:
        ocat = json.loads(OBST_CATALOG.read_text())["variants"]
        obst_tris = sum(int(ocat[o["sf_variant"]]["tris"]) for o in obst)
    for m in bpy.data.materials:  # per-instance colour / season variation on (library default 1; set explicitly)
        if m.node_tree is not None and (n := m.node_tree.nodes.get("SF_InstanceVar")) is not None:
            n.outputs[0].default_value = 1.0
    season = TREES_CFG["render"]["default_season"]
    set_season(TREES_CFG["render"]["seasons"][season])
    log_path = out / "render_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    specs = view_specs()
    wanted = []
    for v in args.views:
        if v == "walk":
            ks = args.walk_frames if args.walk_frames is not None else range(WALK_FRAMES)
            wanted += [f"walk/walk_{k:02d}" for k in ks]
        else:
            wanted.append(v)
    import forest.blender.common.lighting_profile as lp

    prof = lp.load(args.lighting_profile)
    current_light = None
    haze = None
    light_info = {}
    for view in wanted:
        sp = specs[view]
        if sp["light"] != current_light:
            setup_lighting(sp["light"], scene)  # rebuilding the world reloads the HDRI: only when the preset changes
            current_light = sp["light"]
            haze = apply_haze(sp["light"], BD_CFG["haze"]) if args.haze == "restrained" else None
            light_info = lp.apply_preset(scene, sp["light"], prof)  # after the base scene preset and the backdrop haze
        set_view_mode(scene, sp["mode"])
        bpy.data.objects["Backdrop_Ring"].hide_render = sp["mode"] == "studio"
        bpy.data.objects["Diorama_Skirt"].hide_render = sp["mode"] != "studio"
        setup_cycles(scene, "interactive" if args.engine == "eevee" else args.quality)
        scene.cycles.transparent_max_bounces = args.transparent_bounces or TRANSPARENT
        cycles_info = lp.apply_cycles(scene, prof)
        scene.render.use_persistent_data = True
        scene.cycles.samples = args.samples or (sp["samples"] if args.quality == "preview" else max(16, sp["samples"] // 4))
        rx, ry = sp["res"]
        scene.render.resolution_x, scene.render.resolution_y = int(rx * args.res_scale), int(ry * args.res_scale)
        scene.render.image_settings.color_mode = "RGB"
        cam = bpy.data.objects[sp["camera"]] if "camera" in sp else camera(sp["cam"][0], sp["cam"][1], sp["cam"][2], sp["cam"][3])
        scene.camera = cam
        bpy.context.view_layer.update()
        lods = assign_lods(cam, objs, BANDS, doc, max_lod=args.max_lod)
        for o in bpy.data.objects:  # litter switch (render-only)
            if o.name.startswith("LITTER_") and o.instance_type == "COLLECTION" and o.library is None:
                o.hide_render = args.litter == "off"
        for o in bpy.data.objects:  # cabin switch (render-only)
            if o.name.startswith("CABIN_") and o.instance_type == "COLLECTION" and o.library is None:
                o.hide_render = args.cabin == "off"
        bd_on = args.backdrop == "on" and sp["mode"] != "studio"
        bd_info = set_backdrop_view(cam, bd_on, BANDS, args.max_lod, float(BD_CFG["trees"]["render_cull_m"]), LOD_TRIS)
        bobjs = backdrop_understory_objects()
        if bobjs:
            set_view(bobjs, cam, tiers, cull=(not args.no_veg_cull), layers_on=list(bobjs) if bd_on else [])
        if bd_on and set(args.backdrop_parts) != {"trees", "understory", "shell"}:  # diagnostics only
            from forest.blender.common.backdrop_veg import SHELL_NAME, backdrop_tree_objects
            if "trees" not in args.backdrop_parts:
                for o in backdrop_tree_objects():
                    o.hide_render = True
            if "understory" not in args.backdrop_parts:
                for o in bobjs.values():
                    o.hide_render = True
            if "shell" not in args.backdrop_parts:
                bpy.data.objects[SHELL_NAME].hide_render = True
                if bpy.data.objects.get("Treeline_Shell_Floor") is not None:  # finishing shade floor belongs to the shell
                    bpy.data.objects["Treeline_Shell_Floor"].hide_render = True
        bd_info["backdrop_parts"] = sorted(args.backdrop_parts) if bd_on else []
        bd_info["haze"] = args.haze
        bd_info["haze_override"] = haze
        veg_info = {}
        if vobjs:
            set_view(vobjs, cam, tiers, cull=(not args.no_veg_cull) and bool(veg_layers), layers_on=veg_layers)
            bpy.context.view_layer.update()
            deps = bpy.context.evaluated_depsgraph_get()
            counts = {}
            for inst in deps.object_instances:
                if inst.is_instance and inst.parent is not None and inst.parent.original.name.startswith("VEG_"):
                    lay = inst.parent.original.get("sf_layer")
                    if lay in veg_layers:
                        counts[lay] = counts.get(lay, 0) + 1
            veg_info = {"veg": args.veg, "veg_tier": args.veg_tier, "veg_cull": (not args.no_veg_cull) and bool(veg_layers),
                        "veg_instances_rendered": counts, "veg_instances_total": int(sum(counts.values()))}
            if bd_on:
                bcounts = {}
                for inst in deps.object_instances:
                    if inst.is_instance and inst.parent is not None and inst.parent.original.name.startswith("BVEG_"):
                        lay = inst.parent.original.get("sf_layer")
                        bcounts[lay] = bcounts.get(lay, 0) + 1
                bd_info["backdrop_understory_rendered"] = bcounts
                bd_info["backdrop_understory_total"] = int(sum(bcounts.values()))
        view_key = f"{view}{args.tag}"
        path = out / f"{view_key}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(path)
        print(f"C3B_VIEW_START {view_key}", flush=True)
        load_start = machine_load()
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        elapsed = round(time.perf_counter() - t0, 1)
        load_end = machine_load()
        log[view_key] = {
            "elapsed_s": elapsed,
            "max_lod": args.max_lod,
            **veg_info,
            **bd_info,
            "lighting_profile": None if prof is None else {"path": prof["_path"], "sha256": prof["_sha256"],
                                                           "applied": light_info, "cycles": cycles_info},
            "cabin": args.cabin,
            "litter": args.litter,
            "view_exposure": scene.view_settings.exposure, "view_look": scene.view_settings.look,
            "diffuse_bounces": scene.cycles.diffuse_bounces, "transmission_bounces": scene.cycles.transmission_bounces,
            "load_start": load_start,
            "load_end": load_end,
            "engine": args.engine,
            "obstacles_rendered": 0 if args.hide_obstacles else len(obst),
            "trees_rendered": 0 if args.hide_trees else len(objs),
            "obstacle_instanced_tris": obst_tris,
            "resolution": [scene.render.resolution_x, scene.render.resolution_y],
            "samples": scene.cycles.samples,
            "quality": args.quality,
            "light": sp["light"],
            "view_mode": sp["mode"],
            "camera": cam.name,
            "camera_location": [round(c, 3) for c in cam.matrix_world.translation],
            "lens_mm": round(cam.data.lens, 1) if cam.data.type == "PERSP" else None,
            "transparent_max_bounces": scene.cycles.transparent_max_bounces,
            "season": season,
            "cycles_peak_mb": None,  # see the --debug-cycles log
            "process_peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2),
            "path": str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path),
            **lods,
        }
        print(f"  {view_key}: {elapsed}s  LOD {lods['lod_counts']}  tris {lods['instanced_tris'] / 1e6:.1f}M", flush=True)
        print(f"C3B_VIEW_DONE {view_key}", flush=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(log, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
