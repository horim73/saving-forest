"""Derive a sun-less copy of the sunny HDRI and measure its sun for a matched sun lamp.

The original Poly Haven HDRIs are never modified. This writes:
    forest/assets/downloads/derived/<slug>_nosun_4k.hdr   (gitignored, reproducible)
    forest/assets/derived_hdri.json                       (derivation record, tracked)

Method (deterministic):
  1. Load the original equirectangular HDR (linear Rec.709).
  2. Sun centroid = luminance-weighted mean direction of pixels brighter than SUN_THRESHOLD.
     Measured profile: 0-1 deg carries ~3.2 irradiance units, the 1-8 deg halo only ~0.28.
  3. Every pixel within SUN_RADIUS_DEG of the centroid is replaced by the mean colour of the
     FILL_RING_DEG annulus.
  4. The removed energy  E_c = sum((L_c - fill_c) * dOmega)  becomes the sun lamp's irradiance;
     its direction is the luminance-weighted centroid of the sun pixels.
Blender equirect convention (cycles kernel): u = 0.5 - atan2(y, x) / 2pi,  v = 0.5 + elevation / pi.

Run:  "$BLENDER" -b --factory-startup --python forest/blender/derive_hdri.py
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "forest" / "assets" / "downloads" / "poly_haven"
OUT = REPO / "forest" / "assets" / "downloads" / "derived"
RECORD = REPO / "forest" / "assets" / "derived_hdri.json"
SLUG = "kloofendal_48d_partly_cloudy_puresky"
SUN_THRESHOLD = 50.0  # luminance used only to locate the sun disc centroid
SUN_RADIUS_DEG = 3.0  # everything within this angle is the sun disc + inner halo (removed)
FILL_RING_DEG = (3.0, 4.5)  # replaced by the mean sky colour of this annulus
LUM = np.array([0.2126, 0.7152, 0.0722])


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    src = next((SRC / SLUG).glob("*.hdr"))
    img = bpy.data.images.load(str(src))
    img.colorspace_settings.name = "Linear Rec.709"
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    rgb = px[..., :3].astype(np.float64)
    lum = rgb @ LUM

    rows = (np.arange(h) + 0.5) / h  # v (row 0 = bottom in Blender)
    elev = (rows - 0.5) * math.pi
    domega = (2 * math.pi / w) * (math.pi / h) * np.cos(elev)  # per-row pixel solid angle
    cols = (np.arange(w) + 0.5) / w
    az = (0.5 - cols) * 2 * math.pi  # atan2(y, x)
    EL, AZ = np.meshgrid(elev, az, indexing="ij")
    dirs = np.stack([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)], -1)

    core = lum > SUN_THRESHOLD
    wgt = (lum * domega[:, None])[core]
    d = (dirs[core] * wgt[:, None]).sum(0)
    d /= np.linalg.norm(d)
    ang = np.degrees(np.arccos(np.clip(dirs @ d, -1, 1)))
    sun = ang < SUN_RADIUS_DEG
    sky_max_outside = float(lum[~sun].max())
    ring = (ang >= FILL_RING_DEG[0]) & (ang < FILL_RING_DEG[1])
    fill = rgb[ring].mean(0)
    removed = ((rgb[sun] - fill) * domega[:, None].repeat(w, 1)[sun][:, None]).sum(0)  # irradiance per channel
    rgb_out = rgb.copy()
    rgb_out[sun] = fill
    strength = float(removed @ LUM)
    color = removed / max(strength, 1e-9)
    color = color / max(color.max(), 1e-9)  # Blender light colour, max channel 1

    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / f"{SLUG}_nosun_4k.hdr"
    out = bpy.data.images.new(dst.stem, w, h, alpha=True, float_buffer=True)
    out.colorspace_settings.name = "Linear Rec.709"
    buf = np.concatenate([rgb_out, np.ones((h, w, 1))], -1).astype(np.float32)
    out.pixels.foreach_set(buf.ravel())
    out.filepath_raw = str(dst)
    out.file_format = "HDR"
    out.save()

    elevation = math.degrees(math.asin(d[2]))
    azimuth_from_x = math.degrees(math.atan2(d[1], d[0]))
    rec = {
        SLUG: {
            "source": str(src.relative_to(REPO)),
            "source_sha256": sha256(src),
            "derived": str(dst.relative_to(REPO)),
            "derived_sha256": sha256(dst),
            "method": f"pixels within {SUN_RADIUS_DEG} deg of the sun centroid replaced by the mean of the {FILL_RING_DEG} deg annulus; removed energy -> sun lamp",
            "script": "forest/blender/derive_hdri.py",
            "sun_threshold_luminance": SUN_THRESHOLD,
            "sun_radius_deg": SUN_RADIUS_DEG,
            "sky_max_luminance_outside_sun": sky_max_outside,
            "sun_pixels": int(sun.sum()),
            "sun_direction_world": [float(v) for v in d],
            "sun_elevation_deg": elevation,
            "sun_azimuth_deg_ccw_from_east": azimuth_from_x,
            "sun_irradiance_strength": strength,
            "sun_color_linear": [float(c) for c in color],
            "fill_color_linear": [float(c) for c in fill],
            "sky_irradiance_upper_hemisphere_after": float(((rgb_out @ LUM) * domega[:, None] * np.maximum(dirs[..., 2], 0)).sum()),
        }
    }
    RECORD.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    print("DERIVED", json.dumps(rec[SLUG], indent=1))


if __name__ == "__main__":
    main()
