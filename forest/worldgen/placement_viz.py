"""placement map (Pillow; not importable inside Blender)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .config import load_config, make_grid
from .viz import CABIN_C, GLADE_C, INK, LITTER_C, MUTED, TRAIL_C, TRAIL_EDGE, _Canvas, _terrain_rgb, font
from .zones import build_zones, clearing_edge_polygon

SPECIES_C = {"birch": (236, 214, 92), "beech": (226, 128, 46), "spruce": (40, 96, 70)}
OBSTACLE_C = {"rock": (150, 150, 158), "log": (150, 92, 44), "stump": (92, 58, 30)}
TRUNK_C = {"birch": (250, 250, 244), "beech": (120, 120, 116), "spruce": (66, 44, 30)}


def placement_map(doc: dict, layout_dir: Path, path: Path, cfg: dict | None = None, blocked: np.ndarray | None = None) -> Path:
    cfg = cfg or load_config()
    g = make_grid(cfg)
    H = np.load(Path(layout_dir) / "heightfield.npy")
    cv = _Canvas(g.size, map_px=1100, panel=470)
    rgb = _terrain_rgb(H, g.spacing, cv.map_px) * 0.55 + 255 * 0.45  # washed terrain so the crowns read
    cv.paste_map(rgb)
    f_t, f_s, f_b, f_m = font(30, True), font(15), font(17, True), font(16)
    zones = build_zones(cfg)

    ov = Image.new("RGBA", cv.img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.polygon(cv.pts(clearing_edge_polygon(zones.clearing)), fill=(252, 246, 220, 170), outline=(150, 130, 90, 255))
    for z in zones.glades:
        x, y = cv.w2p(*z["center"])
        r = z["radius_m"] * cv.ppm
        od.ellipse([x - r, y - r, x + r, y + r], fill=(*GLADE_C, 150), outline=(150, 130, 90, 255))
    if blocked is not None:  # route occupancy overlay (robot-inflated tree footprints)
        b = np.zeros((*blocked.shape, 4), dtype=np.uint8)
        b[blocked] = (200, 40, 40, 110)
        im = Image.fromarray(b[::-1]).resize((cv.map_px, cv.map_px), Image.NEAREST)
        ov.paste(im, (cv.ml, cv.mt), im)
    cv.img.paste(ov, (0, 0), ov)

    d = ImageDraw.Draw(cv.img)
    tj = json.loads((Path(layout_dir) / "trails.json").read_text())
    for t in tj["trails"]:
        pts = cv.pts(np.asarray(t["points"])[::2])
        w = max(3, int(round(t["width_m"] * cv.ppm)))
        d.line(pts, fill=TRAIL_EDGE, width=w + 4, joint="curve")
    for t in tj["trails"]:
        pts = cv.pts(np.asarray(t["points"])[::2])
        w = max(2, int(round(t["width_m"] * cv.ppm)))
        d.line(pts, fill=TRAIL_C, width=w, joint="curve")
    for z in zones.litter:
        x, y = cv.w2p(*z["center"])
        r = z["radius_m"] * cv.ppm
        d.ellipse([x - r, y - r, x + r, y + r], outline=LITTER_C, width=3)
    x0, y0 = cv.w2p(-3.5, 2.75)
    x1, y1 = cv.w2p(3.5, -2.75)
    d.rectangle([x0, y0, x1, y1], fill=CABIN_C)

    trees = doc["trees"]
    crowns = Image.new("RGBA", cv.img.size, (0, 0, 0, 0))
    cd = ImageDraw.Draw(crowns)
    for layer, alpha in (("canopy", 95), ("young", 150)):
        for t in trees:
            if t["layer"] != layer:
                continue
            x, y = cv.w2p(t["location"][0], t["location"][1])
            r = t["crown_radius_m"] * cv.ppm
            col = SPECIES_C[t["species"]]
            cd.ellipse([x - r, y - r, x + r, y + r], fill=(*col, alpha if layer == "canopy" else 70),
                       outline=(*[int(c * 0.6) for c in col], 200), width=1)
    cv.img.paste(crowns, (0, 0), crowns)
    d = ImageDraw.Draw(cv.img)
    for t in trees:
        x, y = cv.w2p(t["location"][0], t["location"][1])
        r = max(2.0, t["footprint_r_m"] * cv.ppm) if t["layer"] == "canopy" else 2.2
        d.ellipse([x - r, y - r, x + r, y + r], fill=TRUNK_C[t["species"]], outline=INK, width=1)
    ob = doc.get("obstacles", [])
    for o in ob:
        poly = cv.pts(np.asarray(o["footprint_xy"]))
        d.polygon(poly, fill=OBSTACLE_C[o["class"]], outline=INK)
    cv.frame(d, f_s)
    cv.north_arrow(d, f_b)
    cv.scale_bar(d, f_s)
    s = doc["summary"]
    d.text((cv.ml, 40), "Saving Forest — placement (trees + obstacles)" if ob else "Saving Forest — placement tree placement", fill=INK, font=f_t)
    d.text((cv.ml, 78), f"seed {doc['seed']}  ·  placement {doc['placement_version']}  ·  config {doc['placement_config_hash']}  ·  "
                        f"heightfield {doc['heightfield_sha16']}", fill=MUTED, font=f_s)

    px, py = cv.panel_x, cv.mt
    lines = [("Legend", f_b, INK)]
    d.text((px, py), "Legend", fill=INK, font=f_b)
    py += 30
    for sp in ("birch", "beech", "spruce"):
        d.ellipse([px, py, px + 22, py + 22], fill=SPECIES_C[sp], outline=INK)
        d.text((px + 32, py + 2), f"{sp}: crown (scaled) + trunk footprint", fill=INK, font=f_m)
        py += 30
    d.text((px, py), "small dots / faint crowns = young layer", fill=MUTED, font=f_s)
    py += 22
    d.text((px, py), "yellow rings = litter zones (tree-free)", fill=MUTED, font=f_s)
    py += 22
    if ob:
        for c in ("rock", "log", "stump"):
            d.rectangle([px, py + 2, px + 16, py + 16], fill=OBSTACLE_C[c], outline=INK)
            d.text((px + 24, py), f"{c} footprint ({sum(o['class'] == c for o in ob)})", fill=INK, font=f_s)
            py += 22
    if blocked is not None:
        d.text((px, py), "red = robot-inflated tree obstacles", fill=MUTED, font=f_s)
        py += 22
    py += 18
    d.text((px, py), "Counts", fill=INK, font=f_b)
    py += 28
    for layer in ("canopy", "young"):
        L = s["layers"][layer]
        d.text((px, py), f"{layer}: {L['count']}  ({L['density_per_ha_forested']:.0f}/ha forested)", fill=INK, font=f_m)
        py += 24
        d.text((px + 16, py), "  ".join(f"{k} {v}" for k, v in L["by_species"].items()), fill=MUTED, font=f_s)
        py += 26
    py += 8
    d.text((px, py), "Spacing / clearance", fill=INK, font=f_b)
    py += 28
    sp = s["spacing"]
    for txt in (f"min trunk spacing {sp['min_centre_to_centre_m']:.3f} m (>= 2.2)",
                f"mean nearest neighbour {sp['mean_nearest_neighbour_m']:.2f} m",
                f"min collider gap {sp['min_collider_surface_gap_m']:.2f} m",
                f"min trail-edge clearance {s['clearance']['min_trail_edge_to_footprint_m']:.2f} m (>= 1.2)",
                f"Clark-Evans R (canopy) {sp['clark_evans_canopy']:.2f}"):
        d.text((px, py), txt, fill=INK, font=f_s)
        py += 22
    if "routes" in doc:
        py += 14
        d.text((px, py), "Route re-check (robot envelope)", fill=INK, font=f_b)
        py += 28
        for mode in [m for m in ("trunks", "trunks_and_soft_foliage", "trees_and_obstacles", "trees_obstacles_and_soft") if m in doc["routes"]]:
            r = doc["routes"][mode]
            n_ok = sum(x["reachable"] for x in r["sources"])
            d.text((px, py), f"{mode}: {n_ok}/{len(r['sources'])} sources, loop {all(r['loop_around_cabin'].values())}, "
                             f"{'PASS' if r['all_pass'] else 'FAIL'}", fill=INK, font=f_s)
            py += 22
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv.img.save(path)
    return path
