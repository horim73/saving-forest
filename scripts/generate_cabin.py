#!/usr/bin/env python3
"""Generate the cabin part list, physics collider records and robot-envelope checks; draw the plan view.

    uv run python scripts/generate_cabin.py

Writes forest/exports/cabin/{cabin_manifest.json, cabin_plan.png}. Reads world.toml and heightfield.json only;
writes nothing in the layout, placements, vegetation, backdrop or physics outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from anywhere

from forest.worldgen.cabin import CABIN_DIR, _part_bounds, generate_cabin
from forest.worldgen.config import REPO_ROOT, load_config
from forest.worldgen.viz import INK, MUTED, font

LAYOUT = REPO_ROOT / "forest" / "exports" / "layout"
COL = {"Exterior": (150, 110, 70), "Interior": (90, 120, 170), "Utility": (60, 150, 90)}


def plan(man: dict) -> None:
    S, ox, oy = 70, 470, 470
    img = Image.new("RGB", (1500, 1000), (246, 243, 236))
    d = ImageDraw.Draw(img)
    w2p = lambda x, y: (ox + x * S, oy - y * S)  # noqa: E731
    for k, r in man["spec"].items():
        if isinstance(r, dict) and "xmin" in r and k != "pad":
            d.rectangle([w2p(r["xmin"], r["ymax"]), w2p(r["xmax"], r["ymin"])], outline=(200, 60, 60), width=2)
    pz = man["geometry"]["pad_z"]
    for p in sorted(man["parts"], key=lambda p: (_part_bounds(p) or (0,) * 6)[5]):
        b = _part_bounds(p)
        if b is None or p.get("collider_only"):
            continue
        c = COL[p["group"]]
        if b[4] > pz + 0.85:
            c = tuple(int(0.35 * v + 0.65 * 246) for v in c)
        d.rectangle([w2p(b[0], b[3]), w2p(b[1], b[2])], fill=c if p["physical"] else None, outline=c)
    dp = man["dock_pad"]
    cx, cy = dp["center"]
    d.rectangle([w2p(cx - dp["size"][0] / 2, cy + dp["size"][1] / 2), w2p(cx + dp["size"][0] / 2, cy - dp["size"][1] / 2)], outline=(230, 180, 0), width=3)
    t = man["envelope_checks"]["annex_turning_disc_radius"]
    (tx, ty), r = t["at"], t["limit"]
    d.ellipse([w2p(tx - r, ty + r), w2p(tx + r, ty - r)], outline=(230, 120, 0), width=2)
    dx, dy = man["spec"]["dock"]
    d.ellipse([w2p(dx - 0.15, dy + 0.15), w2p(dx + 0.15, dy - 0.15)], fill=(200, 40, 40))
    d.text((20, 15), "cabin plan (red: layout route footprints; filled: physical below 0.85 m; pale: above the obstacle band)", fill=INK, font=font(18, True))
    y = 60
    for k, v in man["envelope_checks"].items():
        d.text((1080, y), f"{'PASS' if v['pass'] else 'FAIL'}  {k}: {v.get('value')}", fill=INK if v["pass"] else (200, 30, 30), font=font(13))
        y += 22
    d.text((1080, y + 10), "orange disc: robot turning circle\nyellow: dock pad   red dot: route dock", fill=MUTED, font=font(13))
    img.save(CABIN_DIR / "cabin_plan.png")


def main() -> int:
    man = generate_cabin(load_config(), LAYOUT)
    plan(man)
    for k, v in man["envelope_checks"].items():
        print(f"  {'PASS' if v['pass'] else 'FAIL'}  {k}: {v.get('value')}  (limit {v.get('limit')})")
    print(json.dumps(man["counts"]))
    print("ALL CABIN CHECKS PASS" if man["all_checks_pass"] else "CABIN CHECKS FAILED")
    return 0 if man["all_checks_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
