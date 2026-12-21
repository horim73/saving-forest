#!/usr/bin/env python3
"""Stage 1: generate the Saving Forest layout (terrain, trails, zones, masks, validation, maps).

Usage:
    uv run python scripts/generate_layout.py [--config forest/config/world.toml] [--out forest/exports/layout]

Exit code 0 only if every layout criterion passes on the final saved heightfield.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from anywhere

from forest.worldgen.config import DEFAULT_CONFIG, DEFAULT_LAYOUT_DIR, load_config
from forest.worldgen.pipeline import generate, write_outputs
from forest.worldgen.validate import criteria_table


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=DEFAULT_LAYOUT_DIR)
    ap.add_argument("--no-images", action="store_true", help="skip PNG maps (faster)")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    layout = generate(cfg)
    files = write_outputs(layout, args.out, images=not args.no_images)
    dt = time.perf_counter() - t0

    v = layout.validation
    print(f"Saving Forest layout  ->  {args.out}")
    print(f"  grid {layout.grid.n}x{layout.grid.n} @ {layout.grid.spacing} m   seed {cfg['world']['seed']}")
    print(f"  trails: {', '.join(t.name for t in layout.trails)}")
    print(f"  elevation range {v['elevation']['range_m']:.3f} m, cabin pad z {layout.terrain.pad_height:.3f} m")
    for r in layout.terrain.stats["rounds"]:
        print(f"  solver round {r['round']}: prescale {r['prescale']:.4f}, range {r['range_m']:.3f} m, "
              f"envelope iters {r['relax_iterations']}, repair rounds {r['repair_rounds']} (unresolved {r['repair_unresolved_cells']})")
    print()
    print(criteria_table(v))
    print()
    rt = layout.routes
    bad = [s["source"] for s in rt["sources"] if not s["reachable"]]
    print(f"  routes: {sum(s['reachable'] for s in rt['sources'])}/{len(rt['sources'])} sources reach the dock"
          f"{' (unreachable: ' + ', '.join(bad) + ')' if bad else ''}; loop around cabin {rt['loop_around_cabin']}")
    print(f"  wrote {len(files)} files in {dt:.1f} s")
    print("ALL LAYOUT CHECKS PASS" if v["all_pass"] else "SOME LAYOUT CHECKS FAIL")
    return 0 if v["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
