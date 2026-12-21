"""These tests look at the generated forest. Only its small files are in the repository, so the forest has to be built first."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILT = (ROOT / "forest/exports/layout/masks", ROOT / "forest/exports/trees", ROOT / "forest/exports/vegetation")


def pytest_collection_modifyitems(items):
    if all(p.is_dir() for p in BUILT):
        return
    for item in items:
        if Path(item.fspath).parent == Path(__file__).parent:
            item.add_marker(pytest.mark.skip(reason="build the forest first: uv run python scripts/build_physics.py"))
