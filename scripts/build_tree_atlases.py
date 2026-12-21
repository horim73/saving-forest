#!/usr/bin/env python3
"""Analyse the CC0 leaf atlases and paint the procedural spruce shoot atlas.

    uv run python scripts/build_tree_atlases.py

Outputs:
  forest/exports/trees/atlases/<LeafSetNNN>.json      (per-leaf alpha-fitted card geometry + UVs)
  forest/assets/library/textures/spruce_shoot_atlas_{color,opacity}.png
  forest/assets/derived_trees.json                     (provenance: sources + SHA-256 of inputs/outputs)
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from forest.treegen.atlas import analyze_grid_atlas, analyze_leaf_atlas, build_spray_atlas, paint_needle_atlas  # noqa: E402
from forest.treegen.params import load_trees  # noqa: E402

ACG = REPO / "forest" / "assets" / "downloads" / "ambientcg"
ATLAS_OUT = REPO / "forest" / "exports" / "trees" / "atlases"
TEX_OUT = REPO / "forest" / "assets" / "library" / "textures"
DERIVED = REPO / "forest" / "assets" / "derived_trees.json"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    cfg = load_trees()
    ATLAS_OUT.mkdir(parents=True, exist_ok=True)
    record = json.loads(DERIVED.read_text()) if DERIVED.exists() else {}
    used = sorted({sp["leaf_atlas"] for sp in cfg["species"].values() if "leaf_atlas" in sp})
    petiole = cfg["atlases"]
    for slug in used:
        op = ACG / slug / f"{slug}_2K-JPG_Opacity.jpg"
        res = analyze_leaf_atlas(op, petiole[slug]["petiole_side"])
        res["slug"] = slug
        res["opacity_sha256"] = sha(op)
        (ATLAS_OUT / f"{slug}.json").write_text(json.dumps(res, indent=1) + "\n")
        record[f"leaf_cards/{slug}"] = {
            "kind": "derived data (card geometry + UVs, no new pixels)",
            "script": "scripts/build_tree_atlases.py",
            "source": f"forest/assets/downloads/ambientcg/{slug}/{op.name}",
            "source_sha256": res["opacity_sha256"],
            "output": f"forest/exports/trees/atlases/{slug}.json",
            "license": "CC0 (derived from ambientCG CC0)",
        }
        print(f"{slug}: {res['n_leaves']} leaves")
    # deciduous leaf sprays: real CC0 leaf scans composited onto procedural twigs, then card-fitted
    for sp_name, sp in cfg["species"].items():
        if "leaf_atlas" not in sp:
            continue
        slug = sp["leaf_atlas"]
        d = ACG / slug
        lj = json.loads((ATLAS_OUT / f"{slug}.json").read_text())
        info = build_spray_atlas(sp_name, lj, d / f"{slug}_2K-JPG_Color.jpg", d / f"{slug}_2K-JPG_Opacity.jpg",
                                 d / f"{slug}_2K-JPG_NormalGL.jpg", TEX_OUT, leaf_len_m=sum(sp["leaf_length_m"]) / 2)
        cards = analyze_grid_atlas(TEX_OUT / info["files"]["opacity"], info["grid"], info["cell_px"])
        cards.update({"slug": f"{sp_name}_spray", "spray": info})
        (ATLAS_OUT / f"{sp_name}_spray.json").write_text(json.dumps(cards, indent=1) + "\n")
        record[f"textures/{sp_name}_spray_atlas"] = {
            "kind": "derived texture (CC0 leaf scans composited on procedural twigs)",
            "script": "forest/treegen/atlas.py:build_spray_atlas",
            "sources": [f"forest/assets/downloads/ambientcg/{slug}/{slug}_2K-JPG_{m}.jpg" for m in ("Color", "Opacity", "NormalGL")],
            "source_sha256": {m: sha(d / f"{slug}_2K-JPG_{m}.jpg") for m in ("Color", "Opacity", "NormalGL")},
            "outputs": {n: {"path": f"forest/assets/library/textures/{n}", "sha256": sha(TEX_OUT / n)} for n in info["files"].values()},
            "license": "CC0 (derived from ambientCG CC0)",
        }
        print(f"{sp_name} spray atlas: {cards['n_leaves']} sprays, alpha mean {info['alpha_mean']}")
    nd = paint_needle_atlas(TEX_OUT)
    # c3a-2: alpha-fitted hexagon per spray row (cuts transparent card area -> fewer alpha layers per ray)
    rows_px = (nd["size_px"][0], nd["size_px"][1] // len(nd["rows"]))
    nd["cards"] = analyze_grid_atlas(TEX_OUT / nd["opacity"], (1, len(nd["rows"])), rows_px, base_px=(12, None))
    (ATLAS_OUT / "spruce_shoot_atlas.json").write_text(json.dumps(nd, indent=1) + "\n")
    record["textures/spruce_shoot_atlas"] = {
        "kind": "procedural texture (own work)",
        "script": "forest/treegen/atlas.py:paint_needle_atlas",
        "source": "none (procedural)",
        "outputs": {n: {"path": f"forest/assets/library/textures/{n}", "sha256": sha(TEX_OUT / n)}
                    for n in (nd["color"], nd["opacity"])},
        "license": "CC0 (Saving Forest procedural)",
    }
    DERIVED.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(f"spruce shoot atlas: {nd['size_px']} -> {TEX_OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
