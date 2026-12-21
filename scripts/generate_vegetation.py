#!/usr/bin/env python3
"""Deterministic visual-only vegetation placement -> forest/exports/vegetation/.

    uv run python scripts/generate_vegetation.py [--out forest/exports/vegetation] [--no-routes] [--no-maps]

Reads world.toml [vegetation], the frozen layout, placements.json and the vegetation catalog; writes per-layer .npy
arrays, fields, soft_obstacles.json, vegetation_manifest.json (hashes, counts, tiers, exclusion diagnostics, 5 route
modes) and maps (vegetation_map.png, soft_obstacle_map.png). Exit 0 only if every hard check passes.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from anywhere

from forest.worldgen.config import DEFAULT_LAYOUT_DIR, load_config
from forest.worldgen.vegetation import VEG_DIR, generate_vegetation


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=VEG_DIR)
    ap.add_argument("--no-routes", action="store_true")
    ap.add_argument("--no-maps", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    r = generate_vegetation(load_config(), DEFAULT_LAYOUT_DIR, a.out, routes=not a.no_routes)
    m = r["manifest"]
    dt = time.perf_counter() - t0
    if not a.no_maps:
        from forest.worldgen.vegetation_viz import vegetation_maps

        for p in vegetation_maps(r, a.out):
            print(f"  wrote {p}")
    print(f"vegetation placement -> {a.out}  ({dt:.1f} s)  config {m['vegetation_config_hash']}")
    for k, v in m["layers"].items():
        print(f"  {k:11s} {v['count']:7d}  tiers {v['tiers']}  h {v['height_m']}")
    print(f"  totals {m['totals']}  soft obstacles {m['soft_obstacles']['count']} {m['soft_obstacles']['by_layer']}")
    ok = m["totals"]["cinematic"] <= 1_000_000 and m["totals"]["interactive"] <= 150_000
    if "routes" in m:
        for mode, x in m["routes"].items():
            if isinstance(x, dict) and "sources" in x:
                good = x["all_pass"] and x["trail_core_free_fraction"] >= 1.0 and x.get("isolated_free_m2", 0.0) <= 1.0
                ok &= good
                print(f"  [{'PASS' if good else 'FAIL'}] routes {mode}: {sum(s['reachable'] for s in x['sources'])}/{len(x['sources'])}, "
                      f"loop {x['loop_around_cabin']}, core {x['trail_core_free_fraction']:.4f}, isolated {x.get('isolated_free_m2', 0.0)} m2")
    print("ALL VEGETATION-PLACEMENT CHECKS PASS" if ok else "SOME VEGETATION-PLACEMENT CHECKS FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
