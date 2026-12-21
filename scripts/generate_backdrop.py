#!/usr/bin/env python3
"""Generate the visual-only forest edge and distant background (L8 trees, L8u edge understory, L9 shell).

    uv run python scripts/generate_backdrop.py

Needs forest/exports/backdrop/backdrop_ring_mesh.npz (forest/blender/export_backdrop_surface.py).
Writes forest/exports/backdrop/{backdrop_trees.json, understory/*.npy, treeline_shell.npz, backdrop_manifest.json,
backdrop_map.png} and runs the hard checks (outside the world square, on the surface, off the trail continuations,
budgets). Nothing inside the world square, no layout file and no physics file is written.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from anywhere

from forest.worldgen.backdrop import BACKDROP_DIR, Surface, edge_distance, generate_backdrop, trail_continuation
from forest.worldgen.config import REPO_ROOT, load_config
from forest.worldgen.vegetation import VEG_DIR

LAYOUT = REPO_ROOT / "forest" / "exports" / "layout"


def checks(cfg, man) -> list[str]:
    bc = cfg["backdrop"]
    half = cfg["world"]["size_m"] / 2 if "size_m" in cfg["world"] else 50.0
    issues = []
    trees = json.loads((BACKDROP_DIR / "backdrop_trees.json").read_text())["trees"]
    P = np.asarray([t["location"] for t in trees])
    de = edge_distance(P[:, :2], half)
    if de.min() < bc["trees"]["band_m"][0] - 1e-6:
        issues.append(f"backdrop tree inside the band start: {de.min():.3f} m")
    surf = Surface.load(REPO_ROOT / bc["surface"])
    dz = np.abs(surf.z(P[:, :2]) - P[:, 2])
    if not np.all(dz <= 0.01):
        issues.append(f"backdrop tree off the surface: {np.nanmax(dz):.4f} m")
    dtr = trail_continuation(P[:, :2], LAYOUT, half)
    if dtr.min() < bc["trees"]["trail_clearance_m"] - 1e-6:
        issues.append(f"backdrop tree on a trail continuation: {dtr.min():.3f} m")
    if len(trees) > bc["trees"]["max_trees"]:
        issues.append(f"{len(trees)} trees > {bc['trees']['max_trees']}")
    for layer in bc["understory"]["layers"]:
        p = BACKDROP_DIR / "understory" / f"{layer}_pos.npy"
        if not p.exists():
            continue
        U = np.load(p).astype(np.float64)
        if len(U) and edge_distance(U[:, :2], half).min() <= 0.0:
            issues.append(f"{layer}: understory inside the world square")
        if len(U) and np.nanmax(np.abs(surf.z(U[:, :2]) - U[:, 2])) > 0.01:
            issues.append(f"{layer}: understory off the surface")
    sh = np.load(BACKDROP_DIR / "treeline_shell.npz")
    if edge_distance(sh["vertices"][:, :2].astype(np.float64), half).min() < bc["shell"]["inner_m"] - 1e-3:
        issues.append("shell reaches inside its inner edge")
    if len(sh["triangles"]) > bc["shell"]["max_tris"]:
        issues.append("shell over its triangle budget")
    return issues


def main() -> int:
    cfg = load_config()
    man = generate_backdrop(cfg, LAYOUT, VEG_DIR)
    print(json.dumps({k: man[k] for k in ("trees", "understory", "understory_total", "shell")}, indent=1))
    try:
        from forest.worldgen.backdrop_viz import backdrop_map

        backdrop_map(cfg)
    except ImportError:
        pass
    issues = checks(cfg, man)
    for i in issues:
        print("  FAIL", i)
    print("ALL BACKDROP CHECKS PASS" if not issues else "BACKDROP CHECKS FAILED")
    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())
