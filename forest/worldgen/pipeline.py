"""Stage 1: generate the world layout and write it to forest/exports/layout/."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import GENERATOR_VERSION
from .cabin_spec import CabinSpec, build_cabin_spec
from .config import Grid, config_hash, make_grid
from .io import dump_json, heightfield_hash, save_npy, sha256_file
from .routes import route_check
from .slope import trail_sample_table
from .terrain import TerrainResult, generate_terrain
from .trails import Trail, build_trails, trail_graph_connected
from .validate import evaluate_surface
from .zones import ZONE_NAMES, Zones, build_zones

N_RANDOM_SAMPLES = 2000


@dataclass
class Layout:
    cfg: dict
    grid: Grid
    zones: Zones
    cabin: CabinSpec
    trails: list[Trail]
    network: dict
    terrain: TerrainResult
    validation: dict
    routes: dict
    trail_table: np.ndarray
    random_xy: np.ndarray
    timings: dict

    @property
    def H(self) -> np.ndarray:
        return self.terrain.H

    @property
    def trail_names(self) -> list[str]:
        return [t.name for t in self.trails]


def random_samples(grid: Grid, seed: int, n: int = N_RANDOM_SAMPLES) -> np.ndarray:
    rng = np.random.default_rng(seed + 9001)
    lim = grid.half - 0.05
    return rng.uniform(-lim, lim, size=(n, 2))


def generate(cfg: dict) -> Layout:
    t0 = time.perf_counter()
    grid = make_grid(cfg)
    zones = build_zones(cfg)
    cabin = build_cabin_spec(cfg)
    trails, network = build_trails(cfg, grid, zones, cabin)
    connected, comps = trail_graph_connected(trails)
    network["graph_connected"] = connected
    network["graph_components"] = comps
    t1 = time.perf_counter()
    terrain = generate_terrain(cfg, grid, zones, cabin, trails)
    t2 = time.perf_counter()
    table = trail_sample_table(trails, grid.half)
    validation = evaluate_surface(
        terrain.H, grid, terrain.cell_zone, cfg, table, [t.name for t in trails], label="numpy_heightfield", challenge_defs=zones.challenge
    )
    validation["criteria"].append(
        {"name": "trail_graph_connected", "value": float(connected), "limit": 1.0, "op": ">=", "unit": "bool", "pass": bool(connected)}
    )
    routes = route_check(terrain.H.astype(np.float64), grid, cabin, zones, network, cfg)
    validation["criteria"].append(
        {"name": "robot_routes_and_cabin_loop", "value": float(routes["all_pass"]), "limit": 1.0, "op": ">=", "unit": "bool", "pass": bool(routes["all_pass"])}
    )
    validation["all_pass"] = all(c["pass"] for c in validation["criteria"])
    t3 = time.perf_counter()
    timings = {"trails_s": t1 - t0, "terrain_s": t2 - t1, "validation_s": t3 - t2, "total_s": t3 - t0}
    return Layout(cfg, grid, zones, cabin, trails, network, terrain, validation, routes, table, random_samples(grid, int(cfg["world"]["seed"])), timings)


def heightfield_meta(layout: Layout) -> dict:
    g = layout.grid
    H = layout.H
    cfg = layout.cfg
    return {
        "generator_version": GENERATOR_VERSION,
        "config_hash": config_hash(cfg),
        "seed": int(cfg["world"]["seed"]),
        "heightfield_sha16": heightfield_hash(H),
        "units": "meters",
        "frame": {"up": "+Z", "east": "+X", "north": "+Y", "origin": "cabin center (XY); z=0 lowest terrain point"},
        "array_layout": "H[i, j]: row i = south->north (y = -half + i*dx), column j = west->east (x = -half + j*dx)",
        "triangulation": "each cell split along SW->NE diagonal (MuJoCo hfield convention)",
        "size_m": g.size,
        "half_extent_m": g.half,
        "grid_spacing_m": g.spacing,
        "nrow": int(H.shape[0]),
        "ncol": int(H.shape[1]),
        "z_min_m": float(H.min()),
        "z_max_m": float(H.max()),
        "elevation_range_m": float(H.max() - H.min()),
        "cabin_pad_height_m": layout.terrain.pad_height,
        "prescale": layout.terrain.prescale,
        "rounds": layout.terrain.rounds,
        "dtype": "float32",
    }


def write_outputs(layout: Layout, out_dir: Path, images: bool = True) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    H = layout.H
    tr = layout.terrain

    files.append(save_npy(H, out_dir / "heightfield.npy"))
    meta = heightfield_meta(layout)
    files.append(dump_json(meta, out_dir / "heightfield.json"))

    files.append(
        dump_json(
            {"trails": [t.as_dict() for t in layout.trails], "network": layout.network, "profiles": tr.stats["profiles"]},
            out_dir / "trails.json",
            ndigits=4,
        )
    )
    files.append(
        dump_json(
            {
                "zones": layout.zones.as_dict(),
                "cabin": layout.cabin.as_dict(),
                "zone_codes": {str(k): v for k, v in ZONE_NAMES.items()},
                "robot_envelope": layout.cfg["robot_envelope"],
            },
            out_dir / "zones.json",
        )
    )

    m = out_dir / "masks"
    nm = tr.node_masks
    files.append(save_npy(tr.cell_zone.astype(np.uint8), m / "cell_zone.npy"))
    files.append(save_npy(tr.cell_limit.astype(np.float32), m / "cell_limit_deg.npy"))
    files.append(save_npy(tr.fixed, m / "node_solver_fixed.npy"))
    files.append(save_npy(nm["pad_sdf"].astype(np.float32), m / "node_pad_sdf.npy"))
    files.append(save_npy(np.minimum(nm["trail_edge_dist"], 99.0).astype(np.float32), m / "node_trail_edge_dist.npy"))
    files.append(save_npy(nm["trail_nearest"].astype(np.int16), m / "node_trail_nearest.npy"))
    files.append(save_npy(np.minimum(nm["clearing_norm"], 99.0).astype(np.float32), m / "node_clearing_norm.npy"))
    files.append(save_npy(np.minimum(nm["challenge_norm"], 99.0).astype(np.float32), m / "node_challenge_norm.npy"))

    s = out_dir / "samples"
    files.append(save_npy(layout.random_xy, s / "random_xy.npy"))
    files.append(save_npy(layout.trail_table, s / "trail_table.npy"))

    solver = [{k: v for k, v in r.items() if not k.endswith("_s")} for r in tr.stats["rounds"]]  # no wall-clock times
    files.append(dump_json({"terrain_solver": solver, **layout.validation}, out_dir / "validation_numpy.json"))
    files.append(dump_json(layout.routes, out_dir / "route_report.json"))

    if images:
        from . import viz  # Pillow: not available inside Blender

        files.append(viz.save_heightfield_png16(H, out_dir / "heightfield_16bit.png"))
        files.append(viz.layout_map(layout, out_dir / "layout_map.png"))
        files.append(viz.slope_report_image(layout, out_dir / "slope_report.png"))

    manifest = {
        "generator_version": GENERATOR_VERSION,
        "config_hash": meta["config_hash"],
        "heightfield_sha16": meta["heightfield_sha16"],
        "files": {str(p.relative_to(out_dir)): sha256_file(p) for p in sorted(files)},
    }
    files.append(dump_json(manifest, out_dir / "layout_manifest.json"))
    return files
