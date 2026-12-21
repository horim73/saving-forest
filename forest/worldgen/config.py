"""Configuration loading and the world grid."""

from __future__ import annotations

import copy
import hashlib
import json
import tomllib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "forest" / "config" / "world.toml"
DEFAULT_LAYOUT_DIR = REPO_ROOT / "forest" / "exports" / "layout"


def _deep_merge(base: dict, overrides: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Load world.toml, optionally deep-merging ``overrides`` (used by tests)."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "rb") as fh:
        cfg = tomllib.load(fh)
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    return cfg


# World.toml sections that do not feed the stage-1 layout (terrain, trails, zones, routes). They are
# excluded from the layout config hash so adding or tuning them leaves every layout output byte-identical;
# placements.json carries its own hash over these sections (worldgen.placement.placement_config_hash).
NON_LAYOUT_SECTIONS = ("placement", "obstacles", "vegetation", "backdrop", "litter")


def config_hash(cfg: dict) -> str:
    """Hash of the layout-relevant configuration (everything except NON_LAYOUT_SECTIONS)."""
    layout_cfg = {k: v for k, v in cfg.items() if k not in NON_LAYOUT_SECTIONS}
    blob = json.dumps(layout_cfg, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


@dataclass(frozen=True)
class Grid:
    """Square heightfield grid centred on the origin.

    Node (i, j) sits at x = -half + j*dx, y = -half + i*dx.
    """

    size: float
    spacing: float

    @property
    def half(self) -> float:
        return self.size / 2.0

    @property
    def n(self) -> int:
        return int(round(self.size / self.spacing)) + 1

    @cached_property
    def x(self) -> np.ndarray:
        return -self.half + np.arange(self.n) * self.spacing

    @cached_property
    def y(self) -> np.ndarray:
        return -self.half + np.arange(self.n) * self.spacing

    @cached_property
    def xc(self) -> np.ndarray:
        """Cell-centre x coordinates (n-1)."""
        return self.x[:-1] + self.spacing / 2.0

    @cached_property
    def yc(self) -> np.ndarray:
        return self.y[:-1] + self.spacing / 2.0

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(self.x, self.y)

    def cell_mesh(self) -> tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(self.xc, self.yc)

    def to_index(self, x, y):
        """Fractional (row, col) indices for world coordinates."""
        return (np.asarray(y) + self.half) / self.spacing, (np.asarray(x) + self.half) / self.spacing


def make_grid(cfg: dict) -> Grid:
    size = float(cfg["world"]["size_m"])
    spacing = float(cfg["world"]["grid_spacing_m"])
    cells = size / spacing
    if abs(cells - round(cells)) > 1e-9:
        raise ValueError(f"size_m ({size}) must be an integer multiple of grid_spacing_m ({spacing})")
    return Grid(size=size, spacing=spacing)


def svg_to_world(px, cfg: dict) -> np.ndarray:
    """Convert layout-map SVG pixel coordinates (y down) to world meters (y north)."""
    svg = cfg["layout"]["svg"]
    cx, cy = svg["center_px"]
    hp = float(svg["half_extent_px"])
    half = float(cfg["world"]["size_m"]) / 2.0
    p = np.asarray(px, dtype=np.float64)
    out = np.empty_like(p)
    out[..., 0] = (p[..., 0] - cx) / hp * half
    out[..., 1] = (cy - p[..., 1]) / hp * half
    return out


def svg_len_to_world(length_px, cfg: dict) -> np.ndarray:
    hp = float(cfg["layout"]["svg"]["half_extent_px"])
    half = float(cfg["world"]["size_m"]) / 2.0
    return np.asarray(length_px, dtype=np.float64) / hp * half


def norm_to_world(p, cfg: dict) -> np.ndarray:
    return np.asarray(p, dtype=np.float64) * float(cfg["world"]["size_m"]) / 2.0
