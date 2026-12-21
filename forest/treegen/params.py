"""Load tree parameters (forest/config/trees.toml) and the robot envelope (read-only, world.toml)."""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TREES_TOML = REPO_ROOT / "forest" / "config" / "trees.toml"
WORLD_TOML = REPO_ROOT / "forest" / "config" / "world.toml"


def load_trees(path: Path | None = None) -> dict:
    with open(path or TREES_TOML, "rb") as fh:
        return tomllib.load(fh)


def load_robot_envelope() -> dict:
    """The configurable robot envelope from world.toml (read-only; the tree generator never writes world.toml)."""
    with open(WORLD_TOML, "rb") as fh:
        return tomllib.load(fh)["robot_envelope"]


def variant(cfg: dict, vid: str) -> dict:
    for v in cfg["variants"]:
        if v["id"] == vid:
            return v
    raise KeyError(f"unknown tree variant {vid!r}")


def params_hash(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]
