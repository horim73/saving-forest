"""Named camera setup for Saving Forest scenes.

All cameras defined in the implementation plan, plus a helper to pick them by preset.
Camera names:
    CAM_Aerial_TopDown, CAM_Oblique_Diorama,
    CAM_Trail_A_Ground, CAM_Trail_B_Bend, CAM_Hill_Conifers,
    CAM_Clearing_Litter, CAM_Cabin_Exterior, CAM_Cabin_Interior,
    CAM_Utility_Station, CAM_Misty_Hero
"""

from __future__ import annotations

import json
from pathlib import Path

import bpy
from mathutils import Vector

LAYOUT = Path(__file__).resolve().parents[3] / "forest" / "exports" / "layout"


def _add_or_replace(name: str, col: bpy.types.Collection,
                    loc: tuple, target: tuple,
                    lens: float = 35.0, ortho_scale: float | None = None,
                    clip_end: float = 500.0) -> bpy.types.Object:
    old = bpy.data.objects.get(name)
    if old:
        bpy.data.objects.remove(old, do_unlink=True)
    old_cam = bpy.data.cameras.get(name)
    if old_cam:
        bpy.data.cameras.remove(old_cam)

    cam = bpy.data.cameras.new(name)
    # Never clip inside the atmosphere / backdrop (radius 390 m): a clipped ray skips the haze
    # behind the clip distance and shows up as sharp-edged haze-free panels in the sky.
    cam.clip_end = max(clip_end, 2000.0)
    if ortho_scale is not None:
        cam.type = "ORTHO"
        cam.ortho_scale = ortho_scale
    else:
        cam.type = "PERSP"
        cam.lens = lens

    obj = bpy.data.objects.new(name, cam)
    obj.location = Vector(loc)
    d = Vector(target) - Vector(loc)
    obj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    col.objects.link(obj)
    return obj


# --- base-scene: terrain-aware ground cameras (eye height above the LOCAL terrain, looking along trails) ----


def _ground_z(x: float, y: float) -> float:
    import sys

    import numpy as np

    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo / "src"))
    from forest.worldgen.config import load_config, make_grid
    from forest.worldgen.geometry import sample_surface

    H = np.load(LAYOUT / "heightfield.npy")
    return float(sample_surface(H, make_grid(load_config()), x, y))


def _trail_pose(name: str, frac_from: float, frac_to: float, eye: float, tgt_h: float):
    import numpy as np

    tr = next(t for t in json.loads((LAYOUT / "trails.json").read_text())["trails"] if t["name"] == name)
    P = np.array(tr["points"])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    a = np.array([np.interp(frac_from * s[-1], s, P[:, k]) for k in range(2)])
    b = np.array([np.interp(frac_to * s[-1], s, P[:, k]) for k in range(2)])
    return (a[0], a[1], _ground_z(*a) + eye), (b[0], b[1], _ground_z(*b) + tgt_h)


def _ground_pose(xy, target_xy, eye: float, tgt_h: float):
    return (xy[0], xy[1], _ground_z(*xy) + eye), (target_xy[0], target_xy[1], _ground_z(*target_xy) + tgt_h)


def setup_cameras(col: bpy.types.Collection, meta: dict) -> dict[str, bpy.types.Object]:
    """Create all canonical cameras.  Returns name→object mapping."""
    pad_z = meta.get("cabin_pad_height_m", 1.13)

    cameras: dict[str, bpy.types.Object] = {}

    # Aerial top-down orthographic (tiny planet and layout map render)
    cameras["CAM_Aerial_TopDown"] = _add_or_replace(
        "CAM_Aerial_TopDown", col,
        loc=(0, 0, 65), target=(0, 0, 0),
        ortho_scale=104, clip_end=200,
    )

    # Oblique diorama (reference 3 — reveals soil-cut block sides)
    cameras["CAM_Oblique_Diorama"] = _add_or_replace(
        "CAM_Oblique_Diorama", col,
        loc=(-74, -92, 62), target=(2, 4, -1.0),
        lens=30, clip_end=800,
    )

    # Trail A ground level (east of clearing, looking west)
    loc, tgt = _trail_pose("A_east", 0.80, 0.42, eye=1.6, tgt_h=1.0)  # On the trail, eye height
    cameras["CAM_Trail_A_Ground"] = _add_or_replace("CAM_Trail_A_Ground", col, loc=loc, target=tgt, lens=30, clip_end=400)

    # Trail B bend (looking south along the trail with the clearing visible)
    loc, tgt = _trail_pose("B_north", 0.22, 0.62, eye=1.7, tgt_h=0.9)  # base-scene
    cameras["CAM_Trail_B_Bend"] = _add_or_replace("CAM_Trail_B_Bend", col, loc=loc, target=tgt, lens=30, clip_end=400)

    # Hill conifer stand (looking west from the NE hill — reference 1 / 4)
    cameras["CAM_Hill_Conifers"] = _add_or_replace(
        "CAM_Hill_Conifers", col,
        loc=(36, 28, pad_z + 5.5), target=(4, 6, pad_z + 2.0),
        lens=35, clip_end=250,
    )

    # Clearing litter (low angle above a litter zone)
    cameras["CAM_Clearing_Litter"] = _add_or_replace(
        "CAM_Clearing_Litter", col,
        loc=(-8, -15, pad_z + 1.2), target=(0, -3, pad_z + 0.3),
        lens=50, clip_end=120,
    )

    # Cabin exterior — looking at the front porch from the south (reference 6)
    cameras["CAM_Cabin_Exterior"] = _add_or_replace(
        "CAM_Cabin_Exterior", col,
        loc=(-3, -20, pad_z + 2.8), target=(0, -4, pad_z + 1.8),
        lens=35, clip_end=120,
    )

    # Cabin interior (reference 7, looking toward the fireplace)
    cameras["CAM_Cabin_Interior"] = _add_or_replace(
        "CAM_Cabin_Interior", col,
        loc=(2, -1, pad_z + 0.35 + 1.5), target=(-2, 1, pad_z + 0.35 + 1.2),
        lens=24, clip_end=30,
    )

    # Utility station / robot dock
    cameras["CAM_Utility_Station"] = _add_or_replace(
        "CAM_Utility_Station", col,
        loc=(14, 2, pad_z + 2.5), target=(7, 0, pad_z + 0.6),
        lens=28, clip_end=60,
    )

    # Misty hero shot (references 5.1, 5.2 — sunbeams through morning fog)
    loc, tgt = _trail_pose("C", 0.12, 0.30, eye=1.7, tgt_h=1.6)  # Down loop C toward the low sun's side
    cameras["CAM_Misty_Hero"] = _add_or_replace("CAM_Misty_Hero", col, loc=loc, target=tgt, lens=32, clip_end=400)

    return cameras


# Which cameras to use, resolution, samples
RENDER_PRESETS: dict[str, dict] = {
    "base_aerial": {
        "view_mode": "studio",  # Studio = block on grey, no backdrop/atmosphere
        "camera": "CAM_Aerial_TopDown",
        "resolution": (1200, 1200),
        "lighting": "sunny",
        "quality": "preview",
    },
    "base_trail_a": {
        "view_mode": "ground",  # Studio = block on grey, no backdrop/atmosphere
        "camera": "CAM_Trail_A_Ground",
        "resolution": (960, 540),
        "lighting": "sunny",
        "quality": "preview",
    },
    "base_trail_b": {
        "view_mode": "ground",  # Studio = block on grey, no backdrop/atmosphere
        "camera": "CAM_Trail_B_Bend",
        "resolution": (960, 540),
        "lighting": "sunny",
        "quality": "preview",
    },
    "base_diorama": {
        "view_mode": "studio",  # Studio = block on grey, no backdrop/atmosphere
        "camera": "CAM_Oblique_Diorama",
        "resolution": (1200, 800),
        "lighting": "sunny",
        "quality": "preview",
    },
    "base_misty": {
        "view_mode": "ground",  # Studio = block on grey, no backdrop/atmosphere
        "camera": "CAM_Misty_Hero",
        "resolution": (960, 540),
        "lighting": "misty",
        "quality": "preview",
    },
}
