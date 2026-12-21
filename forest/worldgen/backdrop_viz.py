"""backdrop map (Pillow; not importable inside Blender): world square, L8 trees, edge understory, L9 shell."""

from __future__ import annotations

import json

import numpy as np
from PIL import Image, ImageDraw

from .backdrop import BACKDROP_DIR
from .config import REPO_ROOT
from .viz import INK, MUTED, font

SP_C = {"birch": (205, 170, 40), "beech": (60, 150, 60), "spruce": (20, 70, 80)}
US_C = {"L4_grass": (200, 210, 90), "L4_forb": (230, 200, 60), "L5_fern": (40, 150, 70), "L6_shrub": (20, 90, 40), "L7_sapling": (10, 60, 70)}


def backdrop_map(cfg: dict, px: int = 1100, extent: float = 100.0):
    img = Image.new("RGB", (px + 380, px + 110), (246, 243, 236))
    d = ImageDraw.Draw(img)
    w2p = lambda x, y: (40 + (x + extent) * px / (2 * extent), 80 + (extent - y) * px / (2 * extent))  # noqa: E731
    sh = np.load(BACKDROP_DIR / "treeline_shell.npz")
    V, F, s = sh["vertices"], sh["triangles"], sh["sf_species"]
    inner = cfg["backdrop"]["shell"]["inner_m"]
    half = 50.0
    for f in F[::1]:
        c = V[f, :2].mean(0)
        if np.max(np.abs(c)) > extent:
            continue
        col = tuple(int(0.55 * a + 0.45 * 246) for a in SP_C[("birch", "beech", "spruce")[int(s[f[0]])]])
        d.polygon([w2p(*V[k, :2]) for k in f], fill=col)
    d.rectangle([w2p(-half, half), w2p(half, -half)], fill=(236, 232, 222), outline=INK, width=2)
    lay = json.loads((REPO_ROOT / "forest" / "exports" / "layout" / "trails.json").read_text())
    for t in lay["trails"]:
        d.line([w2p(*p) for p in np.asarray(t["points"])[::2]], fill=(205, 190, 160), width=max(2, int(t["width_m"] * px / (2 * extent))))
    for layer, c in US_C.items():
        p = BACKDROP_DIR / "understory" / f"{layer}_pos.npy"
        if p.exists():
            for x, y, _ in np.load(p)[::1]:
                X, Y = w2p(x, y)
                d.point((X, Y), fill=c)
    trees = json.loads((BACKDROP_DIR / "backdrop_trees.json").read_text())["trees"]
    for t in trees:
        X, Y = w2p(*t["location"][:2])
        r = max(1.5, t["crown_radius_m"] * px / (2 * extent) * 0.45)
        d.ellipse([X - r, Y - r, X + r, Y + r], fill=SP_C[t["species"]], outline=(30, 30, 30) if t["age_class"] == "mature" else None)
    for k, lab in ((half, "world edge"), (half + inner, f"L9 shell front ({inner:.0f} m)"), (half + cfg["backdrop"]["trees"]["band_m"][1], "L8 band end")):
        d.rectangle([w2p(-k, k), w2p(k, -k)], outline=(150, 40, 40) if k != half else INK, width=1)
    d.text((40, 20), f"backdrop (visual only, no physics): {len(trees)} L8 trees, edge understory, L9 shell", fill=INK, font=font(22, True))
    y = 100
    for sp, c in SP_C.items():
        d.ellipse([px + 70, y, px + 84, y + 14], fill=c)
        d.text((px + 92, y - 2), f"{sp}: {sum(1 for t in trees if t['species'] == sp)} trees", fill=INK, font=font(16))
        y += 26
    for layer, c in US_C.items():
        d.rectangle([px + 72, y + 3, px + 82, y + 11], fill=c)
        d.text((px + 92, y - 2), f"understory {layer}", fill=INK, font=font(16))
        y += 26
    d.text((px + 70, y + 10), "shell tint = species of the\nwinning crown (L9)\nred lines: shell front, band end", fill=MUTED, font=font(15))
    out = BACKDROP_DIR / "backdrop_map.png"
    img.save(out)
    return out
