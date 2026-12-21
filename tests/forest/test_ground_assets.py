"""Asset manifest integrity, semantic mask coverage, build report validation.

These tests check files that exist after running:
    uv run python scripts/fetch_assets.py --group ground  (optional — skips if not downloaded)
    "$BLENDER" -b --factory-startup --python forest/blender/build_world.py -- ...

Tests that require downloaded assets or the Blender build output are auto-skipped
when the files are absent (like the terrain Blender test) so that `uv run pytest`
still passes after a fresh clone before assets are fetched.
"""

from __future__ import annotations

import tomllib

import numpy as np
import pytest

from forest.worldgen.config import DEFAULT_LAYOUT_DIR, REPO_ROOT

ASSETS = REPO_ROOT / "forest" / "assets"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _layout_ok() -> bool:
    return (DEFAULT_LAYOUT_DIR / "heightfield.npy").exists() and (DEFAULT_LAYOUT_DIR / "masks" / "node_trail_edge_dist.npy").exists()


# ---------------------------------------------------------------------------
# asset_sources.toml integrity
# ---------------------------------------------------------------------------


def test_asset_sources_toml_exists():
    assert (ASSETS / "asset_sources.toml").exists(), "forest/assets/asset_sources.toml is missing"


def test_asset_sources_toml_is_valid_toml():
    with open(ASSETS / "asset_sources.toml", "rb") as fh:
        catalogue = tomllib.load(fh)
    assert "assets" in catalogue, "asset_sources.toml must have an [[assets]] table"


def test_asset_sources_base_entries():
    """All expected base scene assets are listed in the catalogue."""
    with open(ASSETS / "asset_sources.toml", "rb") as fh:
        catalogue = tomllib.load(fh)
    c2 = [a for a in catalogue["assets"] if a.get("group") == "ground"]
    slugs = {a["slug"] for a in c2}
    expected = {
        "forest_floor", "forest_leaves_02", "leaves_forest_ground",
        "brown_mud_leaves_01", "forrest_ground_01",
        "gravel_floor", "leaf_scattered_gravel", "stony_dirt_path",
        "excavated_soil_wall",
        "kloofendal_48d_partly_cloudy_puresky",
        "kloofendal_misty_morning_puresky",
    }
    missing = expected - slugs
    assert not missing, f"Missing base scene asset entries in asset_sources.toml: {missing}"


def test_asset_sources_all_have_required_fields():
    with open(ASSETS / "asset_sources.toml", "rb") as fh:
        catalogue = tomllib.load(fh)
    for a in catalogue["assets"]:
        for field in ("source", "slug", "group", "license"):
            assert field in a, f"Asset entry {a.get('slug', '?')} missing field {field!r}"
        assert a["license"] == "CC0", f"Non-CC0 asset found: {a['slug']}"
        assert a["source"] in ("poly_haven", "ambientcg"), f"Unknown source {a['source']!r}"


def test_every_downloaded_asset_is_credited():
    sources = tomllib.loads((ASSETS / "asset_sources.toml").read_text())
    rows = {line.split("](")[0].removeprefix("| ["): line for line in (ASSETS / "LICENSES.md").read_text().splitlines() if "](" in line}
    for a in sources["assets"]:  # everyone whose work is downloaded is named
        assert a["slug"] in rows and (a["source"] != "poly_haven" or f"| {a['author']} |" in rows[a["slug"]]), a["slug"]


# ---------------------------------------------------------------------------
# downloaded assets (skipped if not fetched)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# layout masks coverage (require layout to have been generated)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _layout_ok(), reason="Layout not generated yet")
def test_trail_edge_dist_covers_world():
    """Verify that trail_edge_dist has negative values (trail pixels) and positive ones (off-trail)."""
    d = np.load(DEFAULT_LAYOUT_DIR / "masks" / "node_trail_edge_dist.npy")
    assert d.shape[0] == d.shape[1], "trail_edge_dist should be square"
    assert d.min() < 0.0, "No negative values in trail_edge_dist — trail mask might be empty"
    assert d.max() > 1.0, "Max trail_edge_dist is very small — mask seems wrong"


@pytest.mark.skipif(not _layout_ok(), reason="Layout not generated yet")
def test_clearing_norm_has_inside_pixels():
    c = np.load(DEFAULT_LAYOUT_DIR / "masks" / "node_clearing_norm.npy")
    assert (c < 1.0).any(), "No pixels inside the clearing (norm < 1.0)"


@pytest.mark.skipif(not _layout_ok(), reason="Layout not generated yet")
def test_pad_sdf_has_inside_pixels():
    p = np.load(DEFAULT_LAYOUT_DIR / "masks" / "node_pad_sdf.npy")
    assert (p < 0.0).any(), "No negative values in pad_sdf — cabin pad mask seems empty"


@pytest.mark.skipif(not _layout_ok(), reason="Layout not generated yet")
def test_all_masks_match_heightfield_shape():
    H = np.load(DEFAULT_LAYOUT_DIR / "heightfield.npy")
    mask_names = [
        "node_trail_edge_dist.npy", "node_clearing_norm.npy",
        "node_pad_sdf.npy", "node_challenge_norm.npy",
    ]
    for name in mask_names:
        m = np.load(DEFAULT_LAYOUT_DIR / "masks" / name)
        assert m.shape == H.shape, f"{name} shape {m.shape} != heightfield shape {H.shape}"


# ---------------------------------------------------------------------------
# base scene build report (skipped if Blender build hasn't run)
# ---------------------------------------------------------------------------


