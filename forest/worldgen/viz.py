"""Pillow-based maps (layout map, slope report). Not importable inside Blender (no Pillow there)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import svg_len_to_world, svg_to_world
from .zones import ZONE_CHALLENGE, ZONE_CLEARING, ZONE_GENERAL, ZONE_NAMES, ZONE_PAD, ZONE_TRAIL, clearing_edge_polygon

_FONT_CANDIDATES = [
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "DejaVuSans.ttf",
]

INK = (38, 42, 36)
MUTED = (104, 110, 98)
PAPER = (246, 243, 236)
PASS_C = (46, 125, 70)
FAIL_C = (196, 52, 40)
TRAIL_C = (232, 220, 190)
TRAIL_EDGE = (120, 98, 66)
YARD_C = (210, 206, 196)
CABIN_C = (112, 72, 46)
ANNEX_C = (146, 100, 66)
PORCH_C = (176, 136, 96)
RAMP_C = (150, 152, 142)
DOCK_C = (40, 110, 190)
CHALL_C = (214, 82, 48)
LITTER_C = (236, 190, 40)
GLADE_C = (244, 236, 170)
CLEAR_C = (252, 246, 220)
SLOPE_BANDS = [(0, 5, (34, 139, 76)), (5, 10, (132, 196, 96)), (10, 15, (226, 214, 104)), (15, 20, (240, 152, 58)), (20, 90, (206, 44, 38))]
ZONE_ORDER = [ZONE_PAD, ZONE_TRAIL, ZONE_CLEARING, ZONE_GENERAL, ZONE_CHALLENGE]


def font(size: int, bold: bool = False):
    for path in _FONT_CANDIDATES:
        try:
            if path.endswith(".ttc"):
                return ImageFont.truetype(path, size, index=1 if bold else 0)
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def save_heightfield_png16(H: np.ndarray, path: Path) -> Path:
    """16-bit grayscale, north up (image row 0 = north edge), black = z_min, white = z_max."""
    H = np.asarray(H, dtype=np.float64)
    data = (H - H.min()) / max(H.max() - H.min(), 1e-12)
    arr = np.round(data * 65535.0).astype(np.uint16)[::-1]
    Image.fromarray(np.ascontiguousarray(arr)).save(path)
    return Path(path)


def hillshade(H: np.ndarray, dx: float, azimuth: float = 315.0, altitude: float = 38.0, zf: float = 2.5) -> np.ndarray:
    gy, gx = np.gradient(H.astype(np.float64) * zf, dx)  # rows = north, cols = east
    n = np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    az, alt = np.radians(azimuth), np.radians(altitude)
    light = np.array([np.sin(az) * np.cos(alt), np.cos(az) * np.cos(alt), np.sin(alt)])
    return np.clip(n @ light, 0.0, 1.0)


def _ramp(t: np.ndarray) -> np.ndarray:
    stops = [
        (0.00, (86, 118, 74)),
        (0.30, (118, 146, 86)),
        (0.55, (152, 160, 100)),
        (0.80, (178, 170, 122)),
        (1.00, (204, 190, 150)),
    ]
    out = np.zeros(t.shape + (3,))
    for (t0, c0), (t1, c1) in zip(stops[:-1], stops[1:]):
        m = (t >= t0) & (t <= t1)
        f = ((t - t0) / (t1 - t0))[..., None]
        out[m] = (np.array(c0) * (1 - f) + np.array(c1) * f)[m]
    return out


class _Canvas:
    def __init__(self, size_m: float, map_px: int = 1000, panel: int = 460):
        self.size_m = size_m
        self.half = size_m / 2.0
        self.ppm = map_px / size_m
        self.map_px = map_px
        self.ml, self.mt, self.mb, self.gap = 84, 118, 84, 40
        self.panel_x = self.ml + map_px + self.gap
        self.W = self.panel_x + panel
        self.Hh = self.mt + map_px + self.mb
        self.img = Image.new("RGB", (self.W, self.Hh), PAPER)

    def w2p(self, x, y):
        return (self.ml + (x + self.half) * self.ppm, self.mt + (self.half - y) * self.ppm)

    def pts(self, arr):
        return [self.w2p(float(p[0]), float(p[1])) for p in arr]

    def paste_map(self, rgb: np.ndarray):
        self.img.paste(Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)), (self.ml, self.mt))

    def frame(self, draw: ImageDraw.ImageDraw, f_small):
        x0, y0 = self.ml, self.mt
        x1, y1 = self.ml + self.map_px, self.mt + self.map_px
        draw.rectangle([x0 - 1, y0 - 1, x1, y1], outline=INK, width=2)
        step = 10 if self.size_m <= 120 else 20
        for v in np.arange(-self.half, self.half + 1e-6, step):
            px, _ = self.w2p(v, 0)
            _, py = self.w2p(0, v)
            draw.line([px, y1, px, y1 + 7], fill=INK, width=1)
            draw.line([x0 - 7, py, x0, py], fill=INK, width=1)
            draw.text((px, y1 + 10), f"{v:g}", fill=MUTED, font=f_small, anchor="mt")
            draw.text((x0 - 10, py), f"{v:g}", fill=MUTED, font=f_small, anchor="rm")
        draw.text(((x0 + x1) / 2, y1 + 34), "x  (meters, +east)", fill=MUTED, font=f_small, anchor="mt")
        draw.text((x0 - 10, y0 - 12), "y (m, +north)", fill=MUTED, font=f_small, anchor="rb")

    def north_arrow(self, draw, f):
        cx, cy = self.ml + self.map_px - 34, self.mt + 40
        draw.polygon([(cx, cy - 22), (cx - 11, cy + 12), (cx, cy + 5), (cx + 11, cy + 12)], fill=(255, 255, 255), outline=INK)
        draw.polygon([(cx, cy - 22), (cx - 11, cy + 12), (cx, cy + 5)], fill=INK)
        draw.text((cx, cy - 26), "N", fill=INK, font=f, anchor="mb", stroke_width=3, stroke_fill=(255, 255, 255))

    def scale_bar(self, draw, f):
        x0, y0 = self.ml + 22, self.mt + self.map_px - 30
        L = 20 * self.ppm
        for k in range(4):
            c = INK if k % 2 == 0 else (255, 255, 255)
            draw.rectangle([x0 + k * L / 4, y0, x0 + (k + 1) * L / 4, y0 + 7], fill=c, outline=INK)
        draw.text((x0, y0 - 4), "0", fill=INK, font=f, anchor="mb", stroke_width=3, stroke_fill=(255, 255, 255))
        draw.text((x0 + L, y0 - 4), "20 m", fill=INK, font=f, anchor="mb", stroke_width=3, stroke_fill=(255, 255, 255))


def _upscale(arr: np.ndarray, px: int, resample=Image.BILINEAR) -> np.ndarray:
    return np.asarray(Image.fromarray(arr.astype(np.float32), mode="F").resize((px, px), resample))


def _terrain_rgb(H: np.ndarray, dx: float, px: int) -> np.ndarray:
    Hn = H[::-1].astype(np.float64)
    t = (Hn - Hn.min()) / max(Hn.max() - Hn.min(), 1e-9)
    shade = hillshade(H, dx)[::-1]
    rgb = _ramp(t) * (0.52 + 0.62 * shade[..., None])
    up = np.stack([_upscale(rgb[..., c], px) for c in range(3)], axis=-1)
    hu = _upscale(Hn, px)
    for step, k in ((0.25, 0.84), (1.0, 0.6)):
        lv = np.floor(hu / step)
        edge = np.zeros(hu.shape, dtype=bool)
        edge[:, :-1] |= lv[:, :-1] != lv[:, 1:]
        edge[:-1, :] |= lv[:-1, :] != lv[1:, :]
        up[edge] *= k
    return up


def _thin(p: np.ndarray, k: int = 3) -> np.ndarray:
    idx = np.unique(np.r_[np.arange(0, len(p), k), len(p) - 1])
    return p[idx]


def _draw_trails(draw, cv, layout, scale_w: float = 1.0):
    for t in sorted(layout.trails, key=lambda t: -t.rank):
        pts = cv.pts(_thin(t.pts))
        w = max(3, int(round(t.width * cv.ppm * scale_w)))
        draw.line(pts, fill=TRAIL_EDGE, width=w + 4, joint="curve")
    for t in sorted(layout.trails, key=lambda t: -t.rank):
        pts = cv.pts(_thin(t.pts))
        w = max(2, int(round(t.width * cv.ppm * scale_w)))
        draw.line(pts, fill=YARD_C if t.cls == "yard" else TRAIL_C, width=w, joint="curve")


def _draw_cabin(draw, cv, cabin):
    for r, c in ((cabin.porch, PORCH_C), (cabin.steps, PORCH_C), (cabin.ramp, RAMP_C), (cabin.annex, ANNEX_C), (cabin.main, CABIN_C)):
        x0, y0 = cv.w2p(r.xmin, r.ymax)
        x1, y1 = cv.w2p(r.xmax, r.ymin)
        draw.rectangle([x0, y0, x1, y1], fill=c, outline=(60, 40, 28), width=2)
    # roof ridge hint
    m = cabin.main
    a = cv.w2p(m.xmin, 0.0)
    b = cv.w2p(m.xmax, 0.0)
    draw.line([a, b], fill=(160, 120, 90), width=2)
    dx_, dy_ = cv.w2p(*cabin.dock)
    draw.polygon([(dx_, dy_ - 9), (dx_ + 9, dy_), (dx_, dy_ + 9), (dx_ - 9, dy_)], fill=DOCK_C, outline=(255, 255, 255))


def layout_map(layout, path: Path) -> Path:
    cfg = layout.cfg
    g = layout.grid
    H = layout.H
    cv = _Canvas(g.size)
    cv.paste_map(_terrain_rgb(H, g.spacing, cv.map_px))
    f_t, f_s, f_m, f_b, f_l = font(30, True), font(15), font(17), font(17, True), font(14)

    # translucent zone layer
    ov = Image.new("RGBA", cv.img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for z in layout.zones.challenge:
        th = np.linspace(0, 2 * np.pi, 120)
        rx, ry = z["radius_m"]
        a = np.radians(z["rotation_deg"])
        u, v = rx * np.cos(th), ry * np.sin(th)
        poly = np.stack([z["center"][0] + np.cos(a) * u - np.sin(a) * v, z["center"][1] + np.sin(a) * u + np.cos(a) * v], 1)
        od.polygon(cv.pts(poly), fill=CHALL_C + (70,), outline=CHALL_C + (255,), width=3)
    od.polygon(cv.pts(clearing_edge_polygon(layout.zones.clearing)), fill=CLEAR_C + (70,), outline=CLEAR_C + (255,), width=3)
    pad = layout.cabin.pad
    x0, y0 = cv.w2p(pad.xmin, pad.ymax)
    x1, y1 = cv.w2p(pad.xmax, pad.ymin)
    od.rounded_rectangle([x0, y0, x1, y1], radius=layout.cabin.pad_corner_radius * cv.ppm, fill=(226, 206, 160, 120), outline=(150, 120, 80, 255), width=2)
    for gl in layout.zones.glades:
        cx, cy = cv.w2p(*gl["center"])
        r = gl["radius_m"] * cv.ppm
        od.ellipse([cx - r, cy - r, cx + r, cy + r], fill=GLADE_C + (80,), outline=GLADE_C + (255,), width=3)
    for lz in layout.zones.litter:
        cx, cy = cv.w2p(*lz["center"])
        r = lz["radius_m"] * cv.ppm
        od.ellipse([cx - r, cy - r, cx + r, cy + r], fill=LITTER_C + (60,), outline=LITTER_C + (255,), width=2)
    cv.img = Image.alpha_composite(cv.img.convert("RGBA"), ov).convert("RGB")
    draw = ImageDraw.Draw(cv.img)

    _draw_trails(draw, cv, layout)
    _draw_cabin(draw, cv, layout.cabin)

    halo = {"stroke_width": 3, "stroke_fill": (255, 255, 255)}
    for k, lz in enumerate(layout.zones.litter):
        cx, cy = cv.w2p(*lz["center"])
        draw.rectangle([cx - 3, cy - 6, cx + 3, cy + 6], fill=LITTER_C, outline=(110, 80, 20))
        draw.text((cx + 8, cy - 8), f"L{k + 1}", fill=(110, 80, 20), font=f_l, **halo)
    for gl in layout.zones.glades:
        cx, cy = cv.w2p(*gl["center"])
        draw.text((cx, cy + gl["radius_m"] * cv.ppm + 4), gl["name"].replace("_", " "), fill=INK, font=f_l, anchor="mt", **halo)
    for z in layout.zones.challenge:
        cx, cy = cv.w2p(*z["center"])
        draw.text((cx, cy), "challenge\n15–20°", fill=(150, 40, 20), font=f_l, anchor="mm", align="center", **halo)
    # hills: label the local peak
    X, Y = g.mesh()
    for hill in cfg["terrain"]["hills"]:
        c = svg_to_world(np.array(hill["svg_center_px"]), cfg)
        r = float(np.max(svg_len_to_world(np.array(hill["svg_radius_px"]), cfg)))
        m = np.hypot(X - c[0], Y - c[1]) <= r
        k = np.argmax(np.where(m, H, -np.inf))
        i, j = np.unravel_index(k, H.shape)
        px, py = cv.w2p(g.x[j], g.y[i])
        draw.polygon([(px, py - 8), (px - 7, py + 5), (px + 7, py + 5)], fill=INK)
        draw.text((px, py + 8), f"{hill['name']} hill  z={H[i, j]:.1f} m", fill=INK, font=f_l, anchor="mt", **halo)
    # trail labels at mid points
    for t in layout.trails:
        if t.cls == "yard":
            continue
        p = t.pts[len(t.pts) // 2]
        draw.text(cv.w2p(*p), t.name.replace("_", "-"), fill=(70, 52, 30), font=f_b, anchor="mm", **halo)
    for e in layout.network["exits"]:
        p = np.array(e["point"], dtype=float)
        inward = -np.sign(p) * (np.abs(p) >= g.half - 1e-6)
        px, py = cv.w2p(*p)
        draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=INK)
        lx, ly = cv.w2p(*(p + inward * 4.5))
        draw.text((lx, ly), f"exit {e['trail'].replace('_', '-')}", fill=INK, font=f_l, anchor="mm", **halo)
    draw.text(cv.w2p(0.0, -0.2), "CABIN", fill=(255, 240, 220), font=f_l, anchor="mm")
    draw.text((cv.w2p(*layout.cabin.dock)[0] + 12, cv.w2p(*layout.cabin.dock)[1]), "dock", fill=DOCK_C, font=f_l, anchor="lm", **halo)

    cv.frame(draw, f_s)
    cv.north_arrow(draw, f_b)
    cv.scale_bar(draw, f_s)

    # header
    seed = cfg["world"]["seed"]
    draw.text((cv.ml, 28), "Saving Forest — World Layout", fill=INK, font=f_t)
    draw.text(
        (cv.ml, 68),
        f"{g.size:g} m × {g.size:g} m   ·   grid {g.spacing:g} m ({g.n}×{g.n})   ·   seed {seed}   ·   step layout (terrain + layout)",
        fill=MUTED,
        font=f_m,
    )

    # side panel
    x = cv.panel_x
    y = cv.mt
    draw.text((x, y), "Legend", fill=INK, font=f_b)
    y += 30
    items = [
        ("line", TRAIL_C, "Main trail 2.4 m / loop 1.8 m"),
        ("line", YARD_C, "Yard path (gravel) 2.0 m"),
        ("rect", CABIN_C, "Cabin 7 × 5.5 m"),
        ("rect", ANNEX_C, "Utility annex (robot home port)"),
        ("rect", PORCH_C, "Porch + steps (south)"),
        ("rect", RAMP_C, "Robot ramp ≤ 8°"),
        ("diamond", DOCK_C, "Robot dock target"),
        ("rect", (226, 206, 160), "Flat cabin pad ≤ 3°"),
        ("rect", CLEAR_C, "Home clearing ≤ 8°"),
        ("rect", GLADE_C, "Glade (tree-free later)"),
        ("rect", CHALL_C, "Challenge slope zone 15–20°"),
        ("rect", LITTER_C, "Litter zone (8, from layout map)"),
        ("contour", INK, "Contours 0.25 m / 1 m"),
    ]
    for kind, c, label in items:
        if kind == "line":
            draw.line([x, y + 9, x + 34, y + 9], fill=TRAIL_EDGE, width=10)
            draw.line([x, y + 9, x + 34, y + 9], fill=c, width=6)
        elif kind == "diamond":
            draw.polygon([(x + 17, y), (x + 26, y + 9), (x + 17, y + 18), (x + 8, y + 9)], fill=c)
        elif kind == "contour":
            draw.line([x, y + 6, x + 34, y + 6], fill=(120, 120, 110), width=1)
            draw.line([x, y + 13, x + 34, y + 13], fill=(70, 70, 60), width=2)
        else:
            draw.rectangle([x, y + 1, x + 34, y + 17], fill=c, outline=(90, 80, 60))
        draw.text((x + 46, y + 9), label, fill=INK, font=f_s, anchor="lm")
        y += 26

    v = layout.validation
    y += 14
    draw.text((x, y), "Terrain (final heightfield)", fill=INK, font=f_b)
    y += 28
    el = v["elevation"]
    for line in (
        f"Elevation range  {el['range_m']:.2f} m   (z from 0 to {el['max_m']:.2f} m)",
        f"Cabin pad  z = {layout.terrain.pad_height:.2f} m",
        f"Trail network: {len([t for t in layout.trails if t.cls != 'yard'])} trails + {len([t for t in layout.trails if t.cls == 'yard'])} yard paths, {len(layout.network['exits'])} exits",
    ):
        draw.text((x, y), line, fill=INK, font=f_s)
        y += 22
    y += 12
    draw.text((x, y), "Checks (numpy surface)", fill=INK, font=f_b)
    y += 28
    nice = {
        "elevation_range_m": "Elevation range 4–6 m",
        "cabin_pad_max_slope": "Cabin pad ≤ 3°",
        "clearing_max_slope": "Home clearing ≤ 8°",
        "trail_tread_max_slope": "Trail tread ≤ 10°",
        "trail_grade_max": "Trail grade ≤ 10°",
        "trail_cross_slope_max": "Trail cross-slope ≤ 5°",
        "general_terrain_max_slope": "General terrain ≤ 15°",
        "max_slope_outside_challenge_zones": "Outside challenge zones ≤ 15°",
        "challenge_zone_max_slope": "Challenge zones ≤ 20°",
        "global_max_slope": "Everywhere ≤ 20°",
        "traversable_fraction_le_general": "Area ≤ 15° ≥ 98 %",
        "robot_footprint_max_slope": "Robot-footprint slope ≤ 20°",
        "trail_graph_connected": "Trail graph connected",
        "robot_routes_and_cabin_loop": "Robot routes + loop around cabin",
    }
    for c in v["criteria"]:
        val = c["value"]
        if c["unit"] == "deg":
            vs = f"{val:.2f}°"
        elif c["unit"] == "m":
            vs = f"{val:.2f} m"
        elif c["unit"] == "fraction":
            vs = f"{val * 100:.2f} %"
        else:
            vs = "yes" if val >= 1 else "no"
        draw.text((x, y), nice.get(c["name"], c["name"]), fill=INK, font=f_s)
        draw.text((x + 300, y), vs, fill=INK, font=f_s, anchor="ra")
        draw.text((x + 318, y), "PASS" if c["pass"] else "FAIL", fill=PASS_C if c["pass"] else FAIL_C, font=font(15, True))
        y += 22
    cv.img.save(path)
    return Path(path)


def slope_report_image(layout, path: Path) -> Path:
    g = layout.grid
    H = layout.H
    v = layout.validation
    cv = _Canvas(g.size, panel=520)
    f_t, f_s, f_m, f_b = font(30, True), font(15), font(17), font(17, True)
    from .slope import cell_max_slope_deg

    S = cell_max_slope_deg(H, g.spacing)[::-1]
    rgb = np.zeros(S.shape + (3,))
    for lo, hi, c in SLOPE_BANDS:
        m = (S >= lo) & (S < hi)
        rgb[m] = c
    shade = hillshade(H, g.spacing)[::-1][:-1, :-1]
    rgb = rgb * (0.78 + 0.3 * shade[..., None])
    up = np.asarray(Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((cv.map_px, cv.map_px), Image.NEAREST)).astype(np.float64)
    zone = np.asarray(Image.fromarray(layout.terrain.cell_zone[::-1]).resize((cv.map_px, cv.map_px), Image.NEAREST))
    edge = np.zeros(zone.shape, dtype=bool)
    edge[:, :-1] |= zone[:, :-1] != zone[:, 1:]
    edge[:-1, :] |= zone[:-1, :] != zone[1:, :]
    up[edge] = (30, 30, 30)
    cv.paste_map(up)
    draw = ImageDraw.Draw(cv.img)
    _draw_cabin(draw, cv, layout.cabin)
    cv.frame(draw, f_s)
    cv.north_arrow(draw, f_b)
    draw.text((cv.ml, 28), "Saving Forest — Slope Report (final terrain, numpy surface)", fill=INK, font=f_t)
    draw.text((cv.ml, 68), "Per-cell max of the two SW-NE triangles · dark lines = zone boundaries (pad, trails, clearing, challenge)", fill=MUTED, font=f_m)

    x = cv.panel_x
    y = cv.mt
    draw.text((x, y), "Slope bands", fill=INK, font=f_b)
    y += 28
    for lo, hi, c in SLOPE_BANDS:
        draw.rectangle([x, y, x + 30, y + 16], fill=c, outline=(60, 60, 60))
        draw.text((x + 40, y + 8), f"{lo}–{hi}°" if hi < 90 else f"> {lo}°", fill=INK, font=f_s, anchor="lm")
        y += 23
    y += 12
    draw.text((x, y), "Per zone", fill=INK, font=f_b)
    y += 28
    hdr = ["zone", "area", "max", "p99", "limit", ""]
    cols = [x, x + 110, x + 205, x + 270, x + 335, x + 390]
    for cx, h in zip(cols, hdr):
        draw.text((cx, y), h, fill=MUTED, font=f_s)
    y += 22
    limits = layout.cfg["terrain"]["slope_limits_deg"]
    lim_of = {"general": limits["general"], "challenge": limits["challenge"], "clearing": limits["clearing"], "trail": limits["trail_total"], "cabin_pad": limits["cabin_pad"]}
    total = sum(z["cells"] for z in v["zones"].values())
    for code in ZONE_ORDER:
        name = ZONE_NAMES[code]
        z = v["zones"].get(name)
        if not z:
            continue
        ok = z["max_deg"] <= lim_of[name] + 1e-9
        row = [name.replace("_", " "), f"{100 * z['cells'] / total:.1f} %", f"{z['max_deg']:.2f}°", f"{z['p99_deg']:.2f}°", f"{lim_of[name]:g}°"]
        for cx, t in zip(cols, row):
            draw.text((cx, y), t, fill=INK, font=f_s)
        draw.text((cols[5], y), "PASS" if ok else "FAIL", fill=PASS_C if ok else FAIL_C, font=font(15, True))
        # stacked distribution bar
        y += 21
        hist = np.array(z["histogram"], dtype=float)
        hist = hist / max(hist.sum(), 1)
        bx = x
        for frac, (_, _, c) in zip(hist, SLOPE_BANDS + [(25, 90, (120, 0, 0))]):
            w = frac * 440
            if w > 0:
                draw.rectangle([bx, y, bx + w, y + 9], fill=c)
            bx += w
        y += 20
    y += 10
    draw.text((x, y), "Trails (grade over 1 m · cross-slope edge-to-edge)", fill=INK, font=f_b)
    y += 28
    cols2 = [x, x + 130, x + 215, x + 300, x + 385]
    for cx, h in zip(cols2, ["trail", "length", "grade max", "cross max", ""]):
        draw.text((cx, y), h, fill=MUTED, font=f_s)
    y += 22
    for t in layout.trails:
        st = v["trails"].get(t.name)
        if not st:
            continue
        ok = st["grade_max_deg"] <= limits["trail_grade"] + 1e-9 and st["cross_max_deg"] <= limits["trail_cross"] + 1e-9
        for cx, txt in zip(cols2, [t.name.replace("_", "-"), f"{t.length:.1f} m", f"{st['grade_max_deg']:.2f}°", f"{st['cross_max_deg']:.2f}°"]):
            draw.text((cx, y), txt, fill=INK, font=f_s)
        draw.text((cols2[4], y), "PASS" if ok else "FAIL", fill=PASS_C if ok else FAIL_C, font=font(15, True))
        y += 21
    y += 10
    tf = [c for c in v["criteria"] if c["name"] == "traversable_fraction_le_general"][0]
    draw.text((x, y), f"Area ≤ 15°: {tf['value'] * 100:.2f} %  (need ≥ 98 %)", fill=INK, font=f_s)
    y += 22
    draw.text((x, y), f"Robot-footprint (1 m plane fit) max: {v['footprint_slope']['max_deg']:.2f}°", fill=INK, font=f_s)
    cv.img.save(path)
    return Path(path)
