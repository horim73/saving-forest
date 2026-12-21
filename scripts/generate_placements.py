#!/usr/bin/env python3
"""Place the physically relevant trees and write forest/exports/layout/placements.json.

Usage:
    uv run python scripts/generate_placements.py [--layout forest/exports/layout] [--no-map] [--no-routes]

Reads world.toml [placement], the stage-1 layout (heightfield, trails) and the tree library asset catalog. Writes
    forest/exports/layout/placements.json         (trees, obstacles, poses, world-frame colliders, summaries, route re-check)
    forest/exports/layout/placement_map.png       (species / crowns / trunks / rocks / logs / stumps / route occupancy)
The stage-1 layout files and layout_manifest.json are not touched. Exit 0 only if every placement check passes.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from anywhere

from forest.worldgen.config import DEFAULT_LAYOUT_DIR, load_config
from forest.worldgen.io import dump_json
from forest.worldgen.placement import build_placements, collider_obstacle_raster, load_context


def checks(doc: dict) -> list[tuple[str, bool, str]]:
    s = doc["summary"]
    out = [
        ("trunk spacing >= 2.2 m", s["spacing"]["min_centre_to_centre_m"] >= 2.2 - 1e-6, f"{s['spacing']['min_centre_to_centre_m']:.4f} m"),
        ("trail clearance >= 1.2 m", s["clearance"]["min_trail_edge_to_footprint_m"] >= 1.2, f"{s['clearance']['min_trail_edge_to_footprint_m']:.3f} m"),
        ("canopy 400-500 / ha (forested)", 400 <= s["layers"]["canopy"]["density_per_ha_forested"] <= 500, f"{s['layers']['canopy']['density_per_ha_forested']:.1f}"),
        ("young 200-300 / ha (forested)", 200 <= s["layers"]["young"]["density_per_ha_forested"] <= 300, f"{s['layers']['young']['density_per_ha_forested']:.1f}"),
        ("tilt <= 3 deg", s["variation"]["tilt_max_deg"] <= 3.0, f"{s['variation']['tilt_max_deg']:.3f}"),
        ("scale within ±15 %", 0.85 <= s["variation"]["scale_range"][0] and s["variation"]["scale_range"][1] <= 1.15, str(s["variation"]["scale_range"])),
    ]
    if "obstacles" in doc:
        o = doc["obstacle_summary"]
        out += [
            ("obstacles placed (rocks / logs / stumps)", all(o["counts"][c] > 0 for c in ("rock", "log", "stump")),
             f"{o['counts']['rock']} / {o['counts']['log']} / {o['counts']['stump']}, {o['rock_clusters']} rock clusters"),
            ("no floating obstacle (contact points <= terrain)", o["contact"]["max_gap_m"] <= 0.0, f"max contact gap {o['contact']['max_gap_m']:.4f} m"),
            ("one or more colliders per obstacle", all(len(x["sf_physics"]["geoms_world"]) >= 1 for x in doc["obstacles"]), f"{o['colliders']['total']} proxies"),
        ]
    if "routes" in doc:
        r = doc["routes"]
        for mode in [m for m in ("trunks", "trunks_and_soft_foliage", "trees_and_obstacles", "trees_obstacles_and_soft") if m in r]:
            m = r[mode]
            out.append((f"routes ({mode})", m["all_pass"] and m["trail_core_free_fraction"] >= 1.0 and m.get("isolated_free_m2", 0.0) <= 1.0,
                        f"{sum(x['reachable'] for x in m['sources'])}/{len(m['sources'])} sources, loop {m['loop_around_cabin']}, "
                        f"trail core free {m['trail_core_free_fraction']:.4f}, max detour x{m['max_path_ratio_vs_no_trees']:.3f}"
                        + (f", isolated free {m['isolated_free_m2']} m2" if "isolated_free_m2" in m else "")))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT_DIR)
    ap.add_argument("--no-map", action="store_true")
    ap.add_argument("--no-routes", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    cfg = load_config()
    doc = build_placements(cfg, args.layout, routes=not args.no_routes)
    out = dump_json(doc, args.layout / "placements.json")
    dt = time.perf_counter() - t0
    if not args.no_map:
        from forest.worldgen.placement_viz import placement_map

        ctx = load_context(cfg, args.layout)
        band = tuple(cfg["placement"]["routes"]["obstacle_band_m"])
        blocked = collider_obstacle_raster(ctx, doc["trees"], band, soft=True)
        if "obstacles" in doc:
            from forest.worldgen.obstacles import obstacle_raster

            blocked |= obstacle_raster(ctx, doc["obstacles"], band, float(cfg["robot_envelope"]["step_height_m"]), soft=True)
        placement_map(doc, args.layout, args.layout / "placement_map.png", cfg, blocked=blocked)
    s = doc["summary"]
    print(f"placements -> {out}  ({dt:.1f} s)")
    if "obstacle_summary" in doc:
        print(f"  obstacles {doc['obstacle_summary']['counts']}")
    for layer in ("canopy", "young"):
        L = s["layers"][layer]
        print(f"  {layer:7s} {L['count']:4d}  {L['density_per_ha_forested']:6.1f}/ha forested  {L['by_species']}")
    ok = True
    for name, passed, val in checks(doc):
        ok &= passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {val}")
    print("ALL PLACEMENT CHECKS PASS" if ok else "SOME PLACEMENT CHECKS FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
