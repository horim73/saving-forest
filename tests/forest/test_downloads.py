"""The downloaded textures and plant models must be the files that were used, not newer ones with the same name."""

import json
import tomllib

from scripts.fetch_assets import ASSET_SOURCES, CHECKSUMS, check_downloads

ASSET = {"source": "poly_haven", "slug": "stone", "group": "ground", "resolution": "2k", "license": "CC0", "author": "Someone"}


def test_changed_and_missing_downloads_are_reported(tmp_path):
    folder, book = tmp_path / "poly_haven" / "stone", tmp_path / "checksums.json"
    folder.mkdir(parents=True)
    (folder / "a.jpg").write_bytes(b"color")
    (folder / "b.jpg").write_bytes(b"height")
    assert check_downloads([ASSET], tmp_path, book) == []  # new: added to the list
    first = book.read_text()
    assert set(json.loads(first)["poly_haven/stone"]["files"]) == {"a.jpg", "b.jpg"}

    (folder / "a.jpg").write_bytes(b"other color")
    (folder / "b.jpg").unlink()
    assert check_downloads([ASSET], tmp_path, book) == ["poly_haven/stone/a.jpg", "poly_haven/stone/b.jpg"]
    assert book.read_text() == first, "a changed download must not change the list"


def test_every_asset_has_published_checksums():
    with open(ASSET_SOURCES, "rb") as f:
        assets = tomllib.load(f)["assets"]
    book = json.loads(CHECKSUMS.read_text())
    assert {f"{a['source']}/{a['slug']}" for a in assets} == set(book)
    assert all(entry["files"] for entry in book.values())
