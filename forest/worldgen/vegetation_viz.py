"""vegetation placement maps (Pillow; not importable inside Blender)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .viz import INK, MUTED, font

LAYER_C = {"L1_litter": (176, 120, 70), "L2_debris": (120, 80, 50), "L3_moss": (120, 170, 60), "L4_grass": (200, 210, 90),
           "L4_forb": (230, 200, 60), "L5_fern": (40, 150, 70), "L6_shrub": (20, 90, 40), "L7_sapling": (10, 60, 70)}


def _canvas(px=1100):
    img = Image.new("RGB", (px + 420, px + 120), (246, 243, 236))
    return img, ImageDraw.Draw(img), (lambda x, y: (60 + (x + 50) * px / 100, 90 + (50 - y) * px / 100)), px


def _bg(d, w2p, px, vc, trails):
    for t in trails:
        pts = [w2p(*p) for p in np.asarray(t["points"])[::2]]
        d.line(pts, fill=(225, 215, 190), width=max(2, int(t["width_m"] * px / 100)))
    for o in vc.obstacles:
        d.polygon([w2p(*p) for p in o["footprint_xy"]], outline=(90, 90, 100))
    for tr in vc.trees:
        x, y = w2p(*tr["location"][:2])
        r = max(1.5, tr["footprint_r_m"] * px / 100)
        d.ellipse([x - r, y - r, x + r, y + r], fill=INK)
    for z in vc.ctx.zones.litter:
        x, y = w2p(*z["center"])
        r = z["radius_m"] * px / 100
        d.ellipse([x - r, y - r, x + r, y + r], outline=(236, 190, 40), width=2)


def vegetation_maps(result: dict, out_dir: Path) -> list[Path]:
    vc, layers, m = result["vc"], result["layers"], result["manifest"]
    trails = vc.trails
    out = []
    # 1) light field + layer points (sub-sampled for the low layers)
    img, d, w2p, px = _canvas()
    L = (np.clip(vc.fields["light"][::-1], 0, 1) * 160 + 70).astype(np.uint8)
    img.paste(Image.fromarray(np.stack([L, L, L], -1)).resize((px, px)), (60, 90))
    d = ImageDraw.Draw(img)
    _bg(d, w2p, px, vc, trails)
    for layer in ("L1_litter", "L3_moss", "L4_grass", "L4_forb", "L2_debris", "L5_fern", "L7_sapling", "L6_shrub"):
        P = layers[layer]["pos"]
        step = 25 if layer == "L1_litter" else (4 if layer == "L4_grass" else 1)
        rr = {"L6_shrub": 5, "L7_sapling": 4, "L5_fern": 2.5}.get(layer, 1.2)
        for x, y, _ in P[::step]:
            q = w2p(float(x), float(y))
            d.ellipse([q[0] - rr, q[1] - rr, q[0] + rr, q[1] + rr], fill=LAYER_C[layer])
    d.text((60, 30), "Saving Forest — vegetation placement (light field = grey)", fill=INK, font=font(28, True))
    y = 100
    for layer, c in LAYER_C.items():
        d.rectangle([px + 90, y, px + 108, y + 18], fill=c)
        s = m["layers"][layer]
        d.text((px + 118, y), f"{layer}: {s['count']:,}  (int {s['tiers']['interactive']:,})", fill=INK, font=font(16))
        y += 28
    d.text((px + 90, y + 10), f"total cinematic {m['totals']['cinematic']:,}", fill=INK, font=font(16, True))
    d.text((px + 90, y + 34), f"preview {m['totals']['preview']:,} · interactive {m['totals']['interactive']:,}", fill=MUTED, font=font(15))
    d.text((px + 90, y + 58), "litter every 25th point, grass every 4th", fill=MUTED, font=font(14))
    p = Path(out_dir) / "vegetation_map.png"
    img.save(p)
    out.append(p)
    # 2) soft obstacles + species shares
    img, d, w2p, px = _canvas()
    sh = np.stack([vc.fields["share_birch"], vc.fields["share_beech"], vc.fields["share_spruce"]], -1)[::-1]
    col = (sh @ np.array([[236, 214, 92], [226, 128, 46], [40, 96, 70]], dtype=float)) * vc.fields["cover"][::-1, :, None] \
        + 235 * (1 - vc.fields["cover"][::-1, :, None])
    img.paste(Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)).resize((px, px)), (60, 90))
    d = ImageDraw.Draw(img)
    _bg(d, w2p, px, vc, trails)
    soft = json.loads((Path(out_dir) / "soft_obstacles.json").read_text())
    for x, y_, r, h, layer, _ in soft["discs"]:
        a, b = w2p(x - r, y_ + r), w2p(x + r, y_ - r)
        d.ellipse([a[0], a[1], b[0], b[1]], outline=(200, 30, 30), width=2 if layer in ("L6_shrub", "L7_sapling") else 1)
    d.text((60, 30), "vegetation-placement soft obstacles (red) over species shares x canopy cover", fill=INK, font=font(28, True))
    y = 100
    for k, v in m["soft_obstacles"]["by_layer"].items():
        if v:
            d.text((px + 90, y), f"{k}: {v}", fill=INK, font=font(16))
            y += 26
    if "routes" in m:
        r = m["routes"]["trees_obstacles_soft_and_vegetation"]
        d.text((px + 90, y + 12), f"conservative route mode: {sum(s['reachable'] for s in r['sources'])}/16, "
                                  f"loop {all(r['loop_around_cabin'].values())}", fill=INK, font=font(16, True))
        d.text((px + 90, y + 38), f"trail core free {r['trail_core_free_fraction']:.3f}, isolated {r['isolated_free_m2']} m2", fill=INK, font=font(15))
    d.text((px + 90, y + 66), "birch = yellow, beech = orange, spruce = green", fill=MUTED, font=font(14))
    p = Path(out_dir) / "soft_obstacle_map.png"
    img.save(p)
    out.append(p)
    return out
