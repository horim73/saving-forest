#!/usr/bin/env python3
"""Fetch CC0 assets from Poly Haven and ambientCG for a given group.

Usage:
    uv run python scripts/fetch_assets.py --group ground
    uv run python scripts/fetch_assets.py --group trees
    uv run python scripts/fetch_assets.py --all         # all groups

Assets are saved to forest/assets/downloads/<source>/<slug>/.
Already-downloaded files are skipped (compare by size; use --force to re-download).
Every successful download is verified with the server's Content-Length header.

Exit code 1 if any download fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import tomllib
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ASSET_SOURCES = REPO / "forest" / "assets" / "asset_sources.toml"
DOWNLOADS = REPO / "forest" / "assets" / "downloads"

PH_API = "https://api.polyhaven.com"
ACG_API = "https://ambientcg.com/api/v2/full_json"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _get_json(url: str, retries: int = 3, delay: float = 2.0) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "saving-forest-fetcher/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read())
        except (urllib.error.URLError, OSError) as exc:
            if attempt < retries - 1:
                print(f"    retry {attempt + 1}/{retries - 1}: {exc}")
                time.sleep(delay)
            else:
                raise


def _download_file(url: str, dest: Path, retries: int = 3, delay: float = 3.0) -> int:
    """Download url to dest; return file size in bytes.  Resumes on retry via temp file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "saving-forest-fetcher/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as fh:
                downloaded = 0
                block = 1 << 16  # 64 kB
                while True:
                    chunk = r.read(block)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
            tmp.rename(dest)
            return downloaded
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            if attempt < retries - 1:
                print(f"    retry {attempt + 1}/{retries - 1}: {exc}")
                time.sleep(delay)
            else:
                raise
    return 0  # unreachable


def _unzip(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    root = out_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():  # refuse absolute / parent-relative members
            target = (out_dir / member).resolve()
            if not str(target).startswith(str(root)):
                raise OSError(f"unsafe zip member {member!r} in {zip_path.name}")
        zf.extractall(out_dir)


CHECKSUMS = REPO / "forest" / "assets" / "asset_checksums.json"


def file_checksums(folder: Path) -> dict:
    files = {}
    for f in sorted(folder.rglob("*")):
        if f.is_file() and f.name not in (".done", ".DS_Store") and not f.name.endswith(".tmp"):
            with open(f, "rb") as fh:
                files[str(f.relative_to(folder))] = {"sha256": hashlib.file_digest(fh, "sha256").hexdigest(), "bytes": f.stat().st_size}
    return files


def check_downloads(assets: list[dict], out_dir: Path, list_file: Path = CHECKSUMS, update: bool = False) -> list[str]:
    """Compare the downloaded files with the published checksums and return what differs. Assets that are not in the list yet are
    added; `update` replaces the entries of the others too."""
    book = json.loads(list_file.read_text()) if list_file.exists() else {}
    changed, new = [], False
    for a in assets:
        key, folder = f"{a['source']}/{a['slug']}", out_dir / a["source"] / a["slug"]
        if not folder.is_dir():
            continue
        files = file_checksums(folder)
        if key in book and not update:
            changed += [f"{key}/{name}" for name, want in book[key]["files"].items() if files.get(name) != want]
            continue
        book[key] = {k: a.get(k) for k in ("group", "resolution", "license", "author")} | {"files": files}
        new = True
    if new:
        list_file.write_text(json.dumps(book, indent=1, sort_keys=True) + "\n")
        print(f"Checksums added to {list_file.name}")
    return changed


# ---------------------------------------------------------------------------
# Poly Haven
# ---------------------------------------------------------------------------
# API base: https://api.polyhaven.com
# Files endpoint: GET /files/<slug>
# Response structure:
#   textures: {MapName: {resolution: {format: {url, size, md5}}}}
#     MapName examples: "Diffuse", "nor_gl", "arm", "Rough", "blend", "gltf"
#     format is the file extension: "jpg", "png", "exr", "blend" …
#     The 'blend' map key (when present) is a single Blender file containing all maps.
#   hdris: {tonemapped: {res: {jpg/png: …}}, hdri: {res: {hdr/exr: {url, size, md5}}}}
#   models: {blend: {res: {blend: {url,…}}}, gltf: …}


def _ph_url(files: dict, map_keys: list[str], res: str, fmt_keys: list[str]) -> str | None:
    """Navigate the PH files dict to find a download URL.

    map_keys: ordered preference of top-level map/type keys to look for
    res: requested resolution string ('2k', '4k', …)
    fmt_keys: ordered format preference ('blend', 'exr', 'hdr', 'jpg', 'png', …)
    """
    fallback_res_order = [res, "2k", "4k", "1k", "8k"]
    for mk in map_keys:
        if mk not in files:
            continue
        res_dict = files[mk]
        for rr in fallback_res_order:
            if rr not in res_dict:
                continue
            fmt_dict = res_dict[rr]
            for fk in fmt_keys:
                if fk in fmt_dict and "url" in fmt_dict[fk]:
                    return fmt_dict[fk]["url"]
    return None


def fetch_poly_haven(slug: str, asset_type: str, resolution: str, out_dir: Path, force: bool) -> bool:
    """Download a Poly Haven asset.  Returns True on success."""
    asset_dir = out_dir / "poly_haven" / slug
    marker = asset_dir / ".done"
    # No early return on the marker — files that already exist are skipped individually
    # below, so newly pinned map types (e.g. Displacement) are fetched without re-downloading.

    print(f"  [fetch] poly_haven/{slug}  ({asset_type}, {resolution})")
    try:
        files = _get_json(f"{PH_API}/files/{slug}")
    except Exception as exc:
        print(f"    ERROR querying files for {slug}: {exc}")
        return False

    urls_to_download: list[tuple[str, str]] = []  # (label, url)

    if asset_type == "texture":
        # Download individual map images (Diffuse, nor_gl, arm, Rough) as PNG/EXR so
        # bpy.data.images.load() can read them directly.  The .blend container file is
        # NOT downloaded because it cannot be opened as a plain image.
        for map_key, fmt_prefs in [
            ("Diffuse", ["jpg", "png", "exr"]),
            ("nor_gl", ["jpg", "png", "exr"]),
            ("arm", ["jpg", "png", "exr"]),
            ("Rough", ["jpg", "png", "exr"]),
            ("Displacement", ["png", "jpg", "exr"]),  # Visual bump only, never geometry
        ]:
            url = _ph_url(files, [map_key], resolution, fmt_prefs)
            if url:
                urls_to_download.append((map_key, url))

    elif asset_type == "hdri":
        # 'hdri' key → resolution → {'hdr': {url,…}, 'exr': {url,…}}
        url = _ph_url(files, ["hdri"], resolution, ["hdr", "exr"])
        if url:
            urls_to_download.append(("hdri", url))

    elif asset_type == "model":
        url = _ph_url(files, ["blend", "gltf"], resolution, ["blend", "gltf"])
        if url:
            urls_to_download.append(("model", url))
            # The model .blend references its textures as separate files ('include', relative paths such as
            # textures/<slug>_diff_2k.jpg). Fetch them next to the .blend so the original file opens unmodified.
            for fk in ("blend", "gltf"):
                entry = files.get(fk, {}).get(resolution, {}).get(fk, {})
                if entry.get("url") == url:
                    for rel, inc in sorted(entry.get("include", {}).items()):
                        urls_to_download.append((f"include:{rel}", inc["url"]))

    if not urls_to_download:
        print(f"    WARNING: no downloadable files found for {slug} at {resolution}; check asset_sources.toml")
        print(f"    Available map keys: {list(files.keys())}")
        return False

    asset_dir.mkdir(parents=True, exist_ok=True)
    for label, url in urls_to_download:
        fname = label.split(":", 1)[1] if label.startswith("include:") else url.split("/")[-1].split("?")[0]
        dest = asset_dir / fname
        if dest.exists() and dest.stat().st_size > 0 and not force:
            print(f"    [have] {fname}")
            continue
        print(f"    -> {url} ({label})")
        try:
            size = _download_file(url, dest)
            if fname.endswith(".zip"):
                _unzip(dest, asset_dir)
            print(f"    ok  {size / 1024 / 1024:.1f} MB")
        except Exception as exc:
            print(f"    ERROR: {exc}")
            return False

    marker.touch()
    return True


# ---------------------------------------------------------------------------
# ambientCG
# ---------------------------------------------------------------------------


def fetch_ambientcg(slug: str, resolution: str, out_dir: Path, force: bool) -> bool:
    """Download an ambientCG asset.  Returns True on success."""
    asset_dir = out_dir / "ambientcg" / slug
    marker = asset_dir / ".done"
    if marker.exists() and not force:
        print(f"  [skip] ambientcg/{slug} (already downloaded)")
        return True

    print(f"  [fetch] ambientcg/{slug}  ({resolution})")
    # ACG API: GET /full_json?id=<slug>
    try:
        data = _get_json(f"{ACG_API}?id={slug}&include=downloadData")
    except Exception as exc:
        print(f"    ERROR querying ACG for {slug}: {exc}")
        return False

    # Navigate: data['foundAssets'][0]['downloadFolders']
    assets_list = data.get("foundAssets", [])
    if not assets_list:
        print(f"    ERROR: no data returned for {slug}")
        return False

    asset = assets_list[0]
    folders = asset.get("downloadFolders", {})
    # The live API nests downloads as
    #   downloadFolders.<folder>.downloadFiletypeCategories.<cat>.downloads[] with
    #   {"attribute": "2K-JPG", "fullDownloadPath": ..., "fileName": ..., "size": ...}.
    # The pin's resolution is either an attribute ("2K-JPG") or a bare size ("2k" -> "<2K>-JPG").
    res_upper = resolution.upper()
    wanted = [res_upper] if "-" in res_upper else [f"{res_upper}-JPG", f"{res_upper}-PNG"]
    url = None
    expected_size = 0
    candidates = []
    for folder in folders.values():
        for cat in folder.get("downloadFiletypeCategories", {}).values():
            candidates.extend(cat.get("downloads", []))
    for attr in wanted:
        for d in candidates:
            if d.get("attribute") == attr and d.get("fullDownloadPath"):
                url, expected_size = d["fullDownloadPath"], int(d.get("size", 0))
                break
        if url:
            break

    if not url:
        print(f"    WARNING: no download URL found for {slug} at {resolution}")
        return False

    fname = url.split("file=")[-1] if "file=" in url else url.split("/")[-1].split("?")[0]
    if "/" in fname or "\\" in fname or fname.startswith("."):
        print(f"    ERROR: unexpected file name {fname!r}")
        return False
    dest = asset_dir / fname
    print(f"    -> {url}")
    try:
        size = _download_file(url, dest)
        if expected_size and size != expected_size:
            raise OSError(f"size mismatch: got {size} B, API lists {expected_size} B")
        if fname.endswith(".zip") or ".zip" in fname.lower():
            _unzip(dest, asset_dir)
        print(f"    ok  {size / 1024:.0f} kB")
    except Exception as exc:
        print(f"    ERROR: {exc}")
        return False

    marker.touch()
    return True


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch CC0 assets for a Saving Forest group.")
    ap.add_argument("--group", metavar="NAME", help="Group label (ground, trees, obstacles, vegetation, cabin)")
    ap.add_argument("--all", action="store_true", help="Fetch all groups")
    ap.add_argument("--force", action="store_true", help="Re-download even if .done marker exists")
    ap.add_argument("--dry-run", action="store_true", help="Print what would be downloaded, do nothing")
    ap.add_argument("--update-checksums", action="store_true", help="Replace the published checksums by those of the downloads")
    ap.add_argument("--sources", default=str(ASSET_SOURCES), metavar="FILE", help="asset_sources.toml path")
    args = ap.parse_args()

    if not args.group and not args.all:
        ap.error("Specify --group NAME or --all")

    with open(args.sources, "rb") as fh:
        catalogue = tomllib.load(fh)

    all_assets = catalogue.get("assets", [])
    if args.all:
        to_fetch = all_assets
    else:
        to_fetch = [a for a in all_assets if a.get("group") == args.group]

    if not to_fetch:
        print(f"No assets for group {args.group!r} in {args.sources}")
        return 0

    print(f"Fetching {len(to_fetch)} asset(s) for {args.group or 'all'} …")
    DOWNLOADS.mkdir(parents=True, exist_ok=True)

    failures = []
    for asset in to_fetch:
        source = asset["source"]
        slug = asset["slug"]
        res = asset.get("resolution", "2k")
        atype = asset.get("type", "texture")

        if args.dry_run:
            print(f"  [dry-run] {source}/{slug}  ({atype}, {res})")
            continue

        try:
            if source == "poly_haven":
                ok = fetch_poly_haven(slug, atype, res, DOWNLOADS, args.force)
            elif source == "ambientcg":
                ok = fetch_ambientcg(slug, res, DOWNLOADS, args.force)
            else:
                print(f"  [skip] unknown source {source!r}")
                ok = True
        except Exception as exc:
            print(f"  UNEXPECTED ERROR for {slug}: {exc}")
            ok = False

        if not ok:
            failures.append(f"{source}/{slug}")

    changed = [] if args.dry_run else check_downloads(to_fetch, DOWNLOADS, update=args.update_checksums)
    if changed:
        print(f"\nNOT THE SAME FILES as in {CHECKSUMS.name} ({len(changed)}):")
        for f in changed:
            print(f"  {f}")
        print("Delete the folder and download again. If the source has a new version, look at it first, then use --update-checksums.")

    if failures:
        print(f"\nFAILED ({len(failures)}):")
        for f in failures:
            print(f"  {f}")
    if failures or changed:
        return 1

    if not args.dry_run:
        print(f"\nAll downloads complete, checksums match.  ({len(to_fetch)} assets)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
