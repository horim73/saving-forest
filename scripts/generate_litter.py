#!/usr/bin/env python3
"""Place the litter items in the 8 litter zones, write the manifest and map, run the hard checks.

    uv run python scripts/generate_litter.py

Writes forest/exports/litter/{litter_manifest.json, litter_map.png}. Reads the frozen layout, placements,
vegetation and soft-obstacle outputs; writes nothing else.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from anywhere

from forest.worldgen.config import REPO_ROOT, load_config
from forest.worldgen.litter import LITTER_DIR, generate_litter
from forest.worldgen.viz import INK, MUTED, font

LAYOUT = REPO_ROOT / "forest" / "exports" / "layout"
COL = {"bottle": (40, 120, 200), "can": (200, 60, 40)}


def litter_map(man: dict) -> None:
    px = 900
    img = Image.new("RGB", (px + 360, px + 90), (246, 243, 236))
    d = ImageDraw.Draw(img)
    w2p = lambda x, y: (30 + (x + 50) * px / 100, 70 + (50 - y) * px / 100)  # noqa: E731
    for t in json.loads((LAYOUT / "trails.json").read_text())["trails"]:
        d.line([w2p(*p) for p in t["points"][::2]], fill=(215, 200, 170), width=max(2, int(t["width_m"] * px / 100)))
    for t in json.loads((LAYOUT / "placements.json").read_text())["trees"]:
        x, y = w2p(*t["location"][:2])
        d.ellipse([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=(150, 160, 140))
    d.rectangle([w2p(-50, 50), w2p(50, -50)], outline=INK)
    for z in man["zones"]:
        (cx, cy), r = z["center"], z["radius_m"]
        d.ellipse([w2p(cx - r, cy + r), w2p(cx + r, cy - r)], outline=(230, 170, 0), width=2)
        d.text(w2p(cx + r, cy + r), f"{z['name'][-2:]}: {z['count']}", fill=INK, font=font(13, True))
    for it in man["items"]:
        x, y = w2p(*it["location"][:2])
        d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=COL[it["type"]])
    d.text((30, 20), f"litter: {man['totals']['items']} items in 8 zones (blue bottles, red cans); all reachable in the conservative route mode",
           fill=INK, font=font(17, True))
    # zoom of one zone
    z = man["zones"][2]
    S, ox, oy = 38, px + 180, 260
    d.text((px + 50, 70), f"{z['name']} (zoom, 1 m grid)", fill=INK, font=font(15, True))
    for k in range(-4, 5):
        d.line([(ox + k * S, oy - 4 * S), (ox + k * S, oy + 4 * S)], fill=(225, 222, 214))
        d.line([(ox - 4 * S, oy + k * S), (ox + 4 * S, oy + k * S)], fill=(225, 222, 214))
    d.ellipse([ox - 4 * S, oy - 4 * S, ox + 4 * S, oy + 4 * S], outline=(230, 170, 0), width=2)
    for it in man["items"]:
        if it["zone"] != z["name"]:
            continue
        x = ox + (it["location"][0] - z["center"][0]) * S
        y = oy - (it["location"][1] - z["center"][1]) * S
        r = it["dims_m"]["radius"] * S
        d.ellipse([x - max(r, 3), y - max(r, 3), x + max(r, 3), y + max(r, 3)], fill=COL[it["type"]])
        d.text((x + 5, y - 6), f"{it['variant']} ({it['pose']})", fill=MUTED, font=font(10))
    y = 480
    for k, v in man["totals"]["by_variant"].items():
        d.text((px + 50, y), f"{k}: {v}", fill=INK, font=font(13))
        y += 19
    img.save(LITTER_DIR / "litter_map.png")


def checks(cfg, man) -> list[str]:
    issues = []
    lc = cfg["litter"]
    if man["totals"]["items"] != lc["items_total"]:
        issues.append(f"{man['totals']['items']} items != {lc['items_total']}")
    for z in man["zones"]:
        if z["count"] != z["requested"]:
            issues.append(f"{z['name']}: placed {z['count']} of {z['requested']}")
    by = {}
    for it in man["items"]:
        by.setdefault(it["zone"], []).append(it)
        if it["height_above_ground_m"] > man["step_height_m"]:
            issues.append(f"{it['name']} taller than the step height")
        if it["contact"]["min_m"] < -0.005 or it["contact"]["min_m"] > 0.005:
            issues.append(f"{it['name']}: contact error {it['contact']}")
        if it["reach_steps_from_dock"] < 0:
            issues.append(f"{it['name']} unreachable")
    for zn, lst in by.items():
        for a in range(len(lst)):
            for b in range(a + 1, len(lst)):
                if math.dist(lst[a]["location"][:2], lst[b]["location"][:2]) < lc["min_spacing_m"] - 1e-9:
                    issues.append(f"{lst[a]['name']} / {lst[b]['name']} too close")
    return issues


def main() -> int:
    cfg = load_config()
    man = generate_litter(cfg, LAYOUT)
    litter_map(man)
    print(json.dumps(man["totals"]), "max height", man["max_height_above_ground_m"])
    print("contact min/max", min(i["contact"]["min_m"] for i in man["items"]), max(i["contact"]["max_m"] for i in man["items"]))
    print("zones", [(z["name"][-2:], z["count"]) for z in man["zones"]])
    issues = checks(cfg, man)
    for i in issues:
        print("  FAIL", i)
    print("ALL LITTER CHECKS PASS" if not issues else "LITTER CHECKS FAILED")
    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())
