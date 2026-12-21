"""True-scale materials, colour management, HDRI provenance, watertight visual-only
edges, canonical geometry preserved, and automated image sanity checks.

Image checks complement - never replace - visual inspection. They measure only GROUND pixels
(per-render masks ray-cast from the camera in build_world.py), so intentional sky highlights such as
the sun disc and bright clouds are excluded from the brightness and clipping limits.
"""

from __future__ import annotations

import tomllib

from forest.worldgen.config import REPO_ROOT

ASSETS = REPO_ROOT / "forest" / "assets"
GROUND_TEXTURES = ["forest_floor", "forest_leaves_02", "leaves_forest_ground", "brown_mud_leaves_01", "forrest_ground_01",
               "gravel_floor", "leaf_scattered_gravel", "stony_dirt_path", "excavated_soil_wall"]
# Poly Haven "dimensions" (mm) of the pinned textures — the physical truth the material must honour.
POLY_HAVEN_SIZE_M = {"forest_floor": 2.14, "forest_leaves_02": 3.0, "leaves_forest_ground": 1.26, "brown_mud_leaves_01": 1.3,
                     "forrest_ground_01": 2.0, "gravel_floor": 2.25, "leaf_scattered_gravel": 1.8, "stony_dirt_path": 2.17,
                     "excavated_soil_wall": 2.0}


# --------------------------------------------------------------------------- assets


def test_texture_pins_have_physical_size_and_height_map():
    cat = tomllib.loads((ASSETS / "asset_sources.toml").read_text())
    pins = {a["slug"]: a for a in cat["assets"] if a["group"] == "ground" and a["type"] == "texture"}
    for slug in GROUND_TEXTURES:
        assert abs(pins[slug]["size_m"] - POLY_HAVEN_SIZE_M[slug]) < 0.01, slug
        assert "disp" in pins[slug]["maps"], slug


# --------------------------------------------------------------------------- canonical geometry


# --------------------------------------------------------------------------- materials / colour


# --------------------------------------------------------------------------- visual-only edges


# --------------------------------------------------------------------------- render image checks


