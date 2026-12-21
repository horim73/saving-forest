"""Leaf-atlas analysis and the procedural spruce needle-shoot atlas (Stage A, needs Pillow -> uv only).

* analyze_leaf_atlas(): segments every leaf in an ambientCG LeafSet opacity map and fits an
  alpha-fitted convex card of at most 6 vertices (4 triangles) that contains the leaf: the convex
  hull of the leaf pixels is reduced greedily by removing the edge whose removal (extending its two
  neighbouring edges to their intersection) adds the least area. Each card stores its vertices in the
  leaf frame (s from petiole base to tip, w lateral, in units of leaf length).
* paint_needle_atlas(): paints Norway-spruce sprays (brown twig axes + needles that radiate around
  them, projected) at 2x supersampling — own procedural work, no external source.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .rng import make_rng

PETIOLE_DIRS = {"left": (-1.0, 0.0), "right": (1.0, 0.0), "down": (0.0, -1.0), "up": (0.0, 1.0)}
MAX_VERTS = 6


def _components(mask: np.ndarray, min_px: int) -> list[np.ndarray]:
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps = []
    for r0, c0 in zip(*np.nonzero(mask)):
        if seen[r0, c0]:
            continue
        q = deque([(r0, c0)])
        seen[r0, c0] = True
        pix = []
        while q:
            r, c = q.popleft()
            pix.append((r, c))
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < h and 0 <= cc < w and mask[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    q.append((rr, cc))
        if len(pix) >= min_px:
            comps.append(np.array(pix))
    return comps


def _hull(p: np.ndarray) -> np.ndarray:
    """Convex hull (Andrew's monotone chain), counter-clockwise."""
    pts = sorted(set(map(tuple, p.tolist())))
    if len(pts) < 3:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for q in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1])


def _line_x(p1, p2, p3, p4):
    d1, d2 = p2 - p1, p4 - p3
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-12:
        return None
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
    return p1 + t * d1


def _reduce_polygon(poly: np.ndarray, k: int) -> np.ndarray:
    """Greedy enclosing k-gon: repeatedly drop the edge whose removal adds the least area."""
    poly = [np.asarray(v, dtype=float) for v in poly]
    while len(poly) > k:
        n = len(poly)
        best = None
        for i in range(n):  # remove edge (i, i+1): extend edges (i-1, i) and (i+1, i+2)
            a, b, c, d = poly[i - 1], poly[i], poly[(i + 1) % n], poly[(i + 2) % n]
            x = _line_x(a, b, c, d)
            if x is None:
                continue
            # the intersection must lie beyond b and c (edges converge outward), else the area explodes
            if np.dot(x - b, b - a) < 0 or np.dot(x - c, c - d) < 0:
                continue
            add = 0.5 * abs((c[0] - b[0]) * (x[1] - b[1]) - (c[1] - b[1]) * (x[0] - b[0]))
            if best is None or add < best[0]:
                best = (add, i, x)
        if best is None:
            break
        _, i, x = best
        j = (i + 1) % n
        poly[i] = x
        del poly[j]
    return np.array(poly)


def analyze_leaf_atlas(opacity_path: Path, petiole_side: str, res: int = 512) -> dict:
    img = Image.open(opacity_path).convert("L").resize((res, res), Image.BILINEAR)
    mask = np.asarray(img, dtype=np.float32) / 255.0 > 0.3
    hint = np.array(PETIOLE_DIRS[petiole_side])
    leaves = []
    for pix in _components(mask, min_px=int(0.002 * res * res)):
        uv = np.stack([(pix[:, 1] + 0.5) / res, 1.0 - (pix[:, 0] + 0.5) / res], axis=1)
        c = uv.mean(axis=0)
        evals, evecs = np.linalg.eigh(np.cov((uv - c).T))
        ax = evecs[:, np.argmax(evals)]
        if float(ax @ hint) > 0:  # the axis points from the petiole (base) to the tip
            ax = -ax
        side = np.array([-ax[1], ax[0]])  # +w = left of the axis
        t = (uv - c) @ ax
        tmin, tmax = float(t.min()), float(t.max())
        ln = tmax - tmin
        s = (t - tmin) / ln
        w = ((uv - c) @ side) / ln
        # pixel corners (not centres) so the card covers whole texels, plus a 1-texel safety pad
        half = 0.5 / res
        corners = np.concatenate([uv + np.array([dx, dy]) for dx in (-half, half) for dy in (-half, half)])
        hull = _hull(np.round(corners * res * 2) / (res * 2))
        cen = hull.mean(axis=0)
        hull = cen + (hull - cen) * (1.0 + 1.0 / (res * np.linalg.norm(hull - cen, axis=1, keepdims=True).clip(1e-6)))
        poly = _reduce_polygon(hull, MAX_VERTS)
        area_poly = 0.5 * abs(np.dot(poly[:, 0], np.roll(poly[:, 1], 1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], 1)))
        base = c + ax * tmin
        sw = np.stack([((poly - base) @ ax) / ln, ((poly - base) @ side) / ln], axis=1)
        leaves.append({
            "base_uv": [round(float(v), 6) for v in base],
            "axis_uv": [round(float(v), 6) for v in ax],
            "side_uv": [round(float(v), 6) for v in side],
            "length_uv": round(ln, 6),
            "poly_sw": np.round(sw, 5).tolist(),  # convex, counter-clockwise in uv
            "area_px": int(len(pix)),
            "card_area_ratio": round(float(area_poly * res * res / len(pix)), 3),
        })
    leaves.sort(key=lambda d: (-round(d["base_uv"][1], 1), d["base_uv"][0]))
    return {"source_opacity": str(opacity_path.name), "analysis_res": res, "petiole_side": petiole_side,
            "n_leaves": len(leaves), "leaves": leaves}


# --------------------------------------------------------------------------- spruce shoots

ROWS = [  # (name, needle density, colour age 0 young .. 1 old, brown fraction, needle length scale)
    ("young", 1.00, 0.10, 0.00, 0.85),
    ("mature_a", 1.00, 0.70, 0.00, 1.00),
    ("mature_b", 0.90, 0.85, 0.02, 1.00),
    ("old", 0.60, 1.00, 0.10, 0.95),
]
YOUNG = np.array([0.30, 0.47, 0.15])   # c3a-2: darker, bluer Norway-spruce greens
MATURE = np.array([0.055, 0.12, 0.085])
BROWN = np.array([0.36, 0.24, 0.11])
TWIG = np.array([0.45, 0.28, 0.14])
CARD_L, CARD_W = 0.26, 0.12  # one row = one spray card (m)


def _shoot(dr, rng, p0, d, length, px_per_m, dens, age, brown_frac, lscale, ss, needles_out):
    """Collect needles along one shoot (p0 + d * x) into needles_out; returns the twig segment."""
    n = int(dens * length / 0.00042)  # spruce: ~240 needles per 10 cm, all around the shoot
    nrm = (-d[1], d[0])
    for _ in range(n):
        x = length * rng.random()
        phi = rng.random() * 2 * math.pi
        tilt = math.radians(rng.uniform(40, 66))
        L = rng.uniform(0.012, 0.020) * lscale * px_per_m * (0.8 + 0.2 * (1 - x / length))
        along = math.cos(tilt) * L
        lat = math.sin(tilt) * L * math.sin(phi)
        depth = math.sin(tilt) * math.cos(phi)
        bx, by = p0[0] + d[0] * x * px_per_m, p0[1] + d[1] * x * px_per_m
        tip = (bx + d[0] * along + nrm[0] * lat, by + d[1] * along + nrm[1] * lat)
        col = YOUNG * (1 - age) + MATURE * age
        if rng.random() < brown_frac:
            col = BROWN
        shade = 0.70 + 0.40 * (0.5 + 0.5 * depth) + rng.normal(0, 0.05)
        needles_out.append((depth, (bx, by), tip, col * shade))
    return (p0, (p0[0] + d[0] * length * px_per_m, p0[1] + d[1] * length * px_per_m))


def paint_needle_atlas(out_dir: Path, width: int = 1024, ss: int = 2, seed: str = "c3a-1") -> dict:
    """Four spray rows (young / mature A / mature B / old): a main shoot with alternate side shoots."""
    rng = make_rng("spruce-needle-atlas", seed)
    row_h = int(round(width * CARD_W / CARD_L))
    W, RH = width * ss, row_h * ss
    rgba = Image.new("RGBA", (W, RH * len(ROWS)), (0, 0, 0, 0))
    dr = ImageDraw.Draw(rgba)
    px_per_m = (W - 24 * ss) / CARD_L
    for r, (name, dens, age, brown_frac, lscale) in enumerate(ROWS):
        y0 = r * RH + RH / 2
        p_main = (12 * ss, y0)
        needles, twigs = [], []
        twigs.append(_shoot(dr, rng, p_main, (1.0, 0.0), CARD_L * 0.97, px_per_m, dens, age, brown_frac, lscale, ss, needles))
        k = 0
        for x in np.arange(0.014, 0.218, 0.0145):  # alternate side shoots, shorter toward the tip
            k += 1
            sgn = 1 if k % 2 else -1
            a = math.radians(rng.uniform(38, 55)) * sgn
            d = (math.cos(a), math.sin(a))
            L = (0.085 - 0.30 * x) * rng.uniform(0.75, 1.1)
            L = min(L, (0.5 * CARD_W - 0.019) / max(abs(math.sin(a)), 0.3))  # stay inside the row (no bleed)
            p0 = (p_main[0] + x * px_per_m, y0)
            sa = min(age + 0.1, 1.0)
            twigs.append(_shoot(dr, rng, p0, d, L, px_per_m, dens * 0.9, sa, brown_frac, lscale * 0.9, ss, needles))
        needles.sort(key=lambda t: t[0])
        tw = tuple(int(255 * v) for v in TWIG) + (255,)
        drawn = False
        for depth, b, tip, col in needles:
            if not drawn and depth > 0:
                for a0, a1 in twigs:
                    dr.line([a0, a1], fill=tw, width=int(2.6 * ss))
                drawn = True
            nx, ny = -(tip[1] - b[1]), tip[0] - b[0]
            nl = math.hypot(nx, ny) or 1.0
            hw = 2.7 * ss
            nx, ny = nx / nl * hw, ny / nl * hw
            c8 = tuple(int(255 * float(np.clip(v, 0, 1))) for v in col) + (255,)
            dr.polygon([(b[0] + nx, b[1] + ny), (b[0] - nx, b[1] - ny), tip], fill=c8)
        if not drawn:
            for a0, a1 in twigs:
                dr.line([a0, a1], fill=tw, width=int(2.6 * ss))
    img = rgba.resize((width, row_h * len(ROWS)), Image.LANCZOS)
    a = np.asarray(img).astype(np.float32) / 255.0
    color = a[..., :3] / np.maximum(a[..., 3:4], 1e-3)  # un-premultiply the downsample blend
    # dilate colour into transparent texels (avoids dark fringes when filtering)
    col_img = Image.fromarray((np.clip(color, 0, 1) * 255).astype(np.uint8))
    alpha = Image.fromarray((a[..., 3] * 255).astype(np.uint8))
    bg = col_img.resize((width // 16, row_h * len(ROWS) // 16), Image.BOX).resize(col_img.size, Image.BILINEAR)
    filled = Image.composite(col_img, bg, alpha)
    out_dir.mkdir(parents=True, exist_ok=True)
    p_col, p_op = out_dir / "spruce_shoot_atlas_color.png", out_dir / "spruce_shoot_atlas_opacity.png"
    filled.save(p_col)
    alpha.save(p_op)
    H = row_h * len(ROWS)
    rows = []
    for r, (name, *_rest) in enumerate(ROWS):
        rows.append({"name": name, "v_min": round(1.0 - (r + 1) * row_h / H, 6), "v_max": round(1.0 - r * row_h / H, 6)})
    return {"color": p_col.name, "opacity": p_op.name, "size_px": [width, H], "card_length_m": CARD_L,
            "card_width_m": CARD_W, "rows": rows, "source": "procedural (no external assets)"}


# --------------------------------------------------------------------------- deciduous leaf sprays

SPRAY_STYLE = {
    # spray length (m), leaves per spray, leaf angle to twig (deg), foreshortening range, distichous, twig colour
    "birch": {"spray_m": 0.20, "n_leaves": (6, 9), "angle": (28, 62), "fore": (0.55, 1.0), "distichous": False,
              "twig": (0.20, 0.13, 0.10), "curve": 0.10, "leaf_scale": (0.85, 1.1)},
    "beech": {"spray_m": 0.26, "n_leaves": (10, 13), "angle": (30, 64), "fore": (0.8, 1.0), "distichous": True,
              "twig": (0.30, 0.22, 0.16), "curve": 0.05, "leaf_scale": (1.0, 1.2)},
}


def _leaf_sprites(atlas_json: dict, color: Image.Image, opacity: Image.Image, normal: Image.Image, px_len: int = 360):
    """Each atlas leaf resampled into an upright sprite: base at the left-centre, tip toward +x."""
    W, H = color.size
    rgba = color.convert("RGB").copy()
    rgba.putalpha(opacity.convert("L"))
    sprites = []
    for lf in atlas_json["leaves"]:
        b, ax, sd, ln = (np.array(lf["base_uv"]), np.array(lf["axis_uv"]), np.array(lf["side_uv"]), lf["length_uv"])
        poly = np.array(lf["poly_sw"])
        wmax = float(np.abs(poly[:, 1]).max())
        hgt = int(round(2 * wmax * px_len)) + 4
        # output (x, y) -> uv = b + ax*(x/px_len)*ln + sd*((hgt/2 - y)/px_len)*ln -> input pixel (u*W, (1-v)*H)
        a_ = np.array([ax[0] * ln / px_len * W, -sd[0] * ln / px_len * W])
        d_ = np.array([-ax[1] * ln / px_len * H, sd[1] * ln / px_len * H])
        c0 = (b[0] + sd[0] * (hgt / 2) / px_len * ln) * W
        f0 = (1.0 - (b[1] + sd[1] * (hgt / 2) / px_len * ln)) * H
        coeffs = (a_[0], a_[1], c0, d_[0], d_[1], f0)
        size = (int(px_len * 1.02), hgt)
        sp_rgba = rgba.transform(size, Image.AFFINE, coeffs, resample=Image.BICUBIC)
        sp_nrm = normal.convert("RGB").transform(size, Image.AFFINE, coeffs, resample=Image.BICUBIC)
        # tangent-space normals follow the sprite's rotation: atlas (+x=right,+y=up) -> sprite axes
        n = np.asarray(sp_nrm, dtype=np.float32) / 127.5 - 1.0
        ux = np.array([ax[0], ax[1]])  # sprite +x direction in atlas uv
        uy = np.array([sd[0], sd[1]])  # sprite +y (up) direction in atlas uv
        nx = n[..., 0] * ux[0] + n[..., 1] * ux[1]
        ny = n[..., 0] * uy[0] + n[..., 1] * uy[1]
        n2 = np.stack([nx, ny, n[..., 2]], axis=-1)
        sprites.append((sp_rgba, n2))
    return sprites


def _rot_normals(n: np.ndarray, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    out = n.copy()
    out[..., 0] = n[..., 0] * c - n[..., 1] * s
    out[..., 1] = n[..., 0] * s + n[..., 1] * c
    return out


def build_spray_atlas(species: str, leaf_json: dict, color_p: Path, opacity_p: Path, normal_p: Path, out_dir: Path,
                      leaf_len_m: float, cell=(1024, 768), grid=(2, 3), seed="c3a-1") -> dict:
    """Composite `grid` sprays (twig + real CC0 leaf scans) into colour / opacity / normal / leaf-id maps."""
    st = SPRAY_STYLE[species]
    rng = make_rng("spray-atlas", species, seed)
    sprites = _leaf_sprites(leaf_json, Image.open(color_p), Image.open(opacity_p), Image.open(normal_p))
    cw, ch = cell
    AW, AH = cw * grid[0], ch * grid[1]
    col_acc = np.zeros((AH, AW, 3), np.float32)
    a_acc = np.zeros((AH, AW), np.float32)
    n_acc = np.zeros((AH, AW, 3), np.float32)
    n_acc[..., 2] = 1.0
    id_acc = np.zeros((AH, AW), np.float32)
    px_per_m = (cw - 240) / st["spray_m"]  # twig base at x=40; leaves overhang the tip
    twig_rgb = np.array(st["twig"], np.float32)
    for gi in range(grid[0] * grid[1]):
        ox, oy = (gi % grid[0]) * cw, (gi // grid[0]) * ch
        x0, x1 = 40, cw - 200
        yc = ch / 2
        curve = st["curve"] * ch * (rng.random() - 0.5) * 2
        def twig_y(x):  # noqa: E306
            t = (x - x0) / (x1 - x0)
            return yc + curve * 4 * t * (1 - t)
        # twig (drawn into all maps as an opaque brown line)
        twig = Image.new("L", (cw, ch), 0)
        dr = ImageDraw.Draw(twig)
        xs = np.linspace(x0, x0 + 0.86 * (x1 - x0), 24)
        for k in range(len(xs) - 1):
            wpx = 5.0 - 3.0 * k / len(xs)
            dr.line([(xs[k], twig_y(xs[k])), (xs[k + 1], twig_y(xs[k + 1]))], fill=255, width=max(2, int(wpx)))
        tw = np.asarray(twig, np.float32) / 255.0
        sl = (slice(oy, oy + ch), slice(ox, ox + cw))
        col_acc[sl] = col_acc[sl] * (1 - tw[..., None]) + twig_rgb * tw[..., None]
        a_acc[sl] = np.maximum(a_acc[sl], tw)
        nl = int(rng.integers(st["n_leaves"][0], st["n_leaves"][1] + 1))
        order = []
        for k in range(nl):
            t = 0.08 + 0.86 * (k + 0.5 * rng.random()) / nl
            side = 1 if (k % 2 == 0) else -1
            ang = rng.uniform(*st["angle"]) * side
            if k == nl - 1:
                ang = rng.uniform(-12, 12)  # terminal leaf continues the twig
                t = 0.80 + 0.05 * rng.random()
            order.append((rng.random(), t, ang, k))
        order.sort()
        for _, t, ang, k in order:
            spr_rgba, spr_n = sprites[int(rng.integers(0, len(sprites)))]
            scale = leaf_len_m * rng.uniform(*st["leaf_scale"]) * px_per_m / spr_rgba.size[0]
            fore = rng.uniform(*st["fore"])
            w = max(4, int(spr_rgba.size[0] * scale))
            h = max(4, int(spr_rgba.size[1] * scale * fore))
            im = spr_rgba.resize((w, h), Image.LANCZOS)
            nimg = Image.fromarray(((spr_n * 0.5 + 0.5).clip(0, 1) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
            # rotate about the petiole (left-centre); PIL rotates counter-clockwise for positive angles
            pad = Image.new("RGBA", (2 * w, 2 * w), (0, 0, 0, 0))
            pad.paste(im, (w, w - h // 2))
            pad = pad.rotate(ang, resample=Image.BICUBIC, center=(w, w))
            npad = Image.new("RGB", (2 * w, 2 * w), (128, 128, 255))
            npad.paste(nimg, (w, w - h // 2))
            npad = npad.rotate(ang, resample=Image.BILINEAR, center=(w, w), fillcolor=(128, 128, 255))
            px = x0 + t * (x1 - x0)
            py = twig_y(px)
            X, Y = int(round(px - w)), int(round(py - w))
            arr = np.asarray(pad, np.float32) / 255.0
            narr = _rot_normals(np.asarray(npad, np.float32) / 127.5 - 1.0, ang)  # image y is down: CCW in image
            narr[..., 1] = narr[..., 1]
            # clip to the cell
            xa, ya = max(0, X), max(0, Y)
            xb, yb = min(cw, X + 2 * w), min(ch, Y + 2 * w)
            if xa >= xb or ya >= yb:
                continue
            sub = arr[ya - Y : yb - Y, xa - X : xb - X]
            nsub = narr[ya - Y : yb - Y, xa - X : xb - X]
            al = sub[..., 3]
            tsl = (slice(oy + ya, oy + yb), slice(ox + xa, ox + xb))
            col_acc[tsl] = col_acc[tsl] * (1 - al[..., None]) + sub[..., :3] * al[..., None]
            n_acc[tsl] = n_acc[tsl] * (1 - al[..., None]) + nsub * al[..., None]
            id_acc[tsl] = np.where(al > 0.5, rng.random(), id_acc[tsl])
            a_acc[tsl] = a_acc[tsl] + al * (1 - a_acc[tsl])
    # dilate colour into transparent texels (no dark fringes under filtering)
    col_img = Image.fromarray((col_acc.clip(0, 1) * 255).astype(np.uint8))
    alpha = Image.fromarray((a_acc.clip(0, 1) * 255).astype(np.uint8))
    blur = col_img.resize((AW // 32, AH // 32), Image.BOX).resize((AW, AH), Image.BILINEAR)
    col_img = Image.composite(col_img, blur, alpha)
    nn = n_acc / np.linalg.norm(n_acc, axis=-1, keepdims=True).clip(1e-6)
    nrm_img = Image.fromarray(((nn * 0.5 + 0.5).clip(0, 1) * 255).astype(np.uint8))
    id_img = Image.fromarray((id_acc.clip(0, 1) * 255).astype(np.uint8))
    out_dir.mkdir(parents=True, exist_ok=True)
    names = {k: f"{species}_spray_atlas_{k}.png" for k in ("color", "opacity", "normal", "leafid")}
    col_img.save(out_dir / names["color"])
    alpha.save(out_dir / names["opacity"])
    nrm_img.save(out_dir / names["normal"])
    id_img.save(out_dir / names["leafid"])
    return {"species": species, "files": names, "size_px": [AW, AH], "grid": list(grid), "cell_px": list(cell),
            "spray_length_m": st["spray_m"], "px_per_m": px_per_m, "twig_base_px": [40, None], "alpha_mean": round(float(a_acc.mean()), 4)}


def analyze_grid_atlas(opacity_path: Path, grid, cell, base_px=(40, None), res_div: int = 2) -> dict:
    """One alpha-fitted card per atlas cell (a spray may be several connected components).
    Leaf frame: base = twig start (left-centre of the cell), axis = +u, side = +v."""
    a = np.asarray(Image.open(opacity_path).convert("L"), dtype=np.float32) / 255.0
    H, W = a.shape
    cw, ch = cell
    out = []
    for gi in range(grid[0] * grid[1]):
        ox, oy = (gi % grid[0]) * cw, (gi // grid[0]) * ch
        sub = a[oy : oy + ch : res_div, ox : ox + cw : res_div] > 0.3
        rr, cc = np.nonzero(sub)
        px = np.stack([ox + cc * res_div, oy + rr * res_div], axis=1).astype(float)
        corners = np.concatenate([px + np.array([dx, dy]) for dx in (-res_div, res_div) for dy in (-res_div, res_div)])
        uv = np.stack([corners[:, 0] / W, 1.0 - corners[:, 1] / H], axis=1)
        hull = _hull(np.round(uv * 4096) / 4096)
        poly = _reduce_polygon(hull, MAX_VERTS)
        base = np.array([(ox + base_px[0]) / W, 1.0 - (oy + ch / 2) / H])
        ln = float(((poly[:, 0] - base[0]) * W).max()) / W  # length along +u to the furthest card vertex
        ax, side = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        # leaf-frame units are the spray length in uv-u; v distances are scaled by the atlas aspect
        sw = np.stack([(poly[:, 0] - base[0]) / ln, (poly[:, 1] - base[1]) * (H / W) / ln], axis=1)
        area_poly = 0.5 * abs(np.dot(poly[:, 0], np.roll(poly[:, 1], 1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], 1))) * W * H
        out.append({"base_uv": base.round(6).tolist(), "axis_uv": ax.tolist(), "side_uv": [0.0, round(W / H, 6)],
                    "length_uv": round(ln, 6), "poly_sw": np.round(sw, 5).tolist(),
                    "card_area_ratio": round(float(area_poly / max(sub.sum() * res_div * res_div, 1)), 3)})
    return {"source_opacity": opacity_path.name, "grid": list(grid), "cell_px": list(cell), "n_leaves": len(out), "leaves": out}
