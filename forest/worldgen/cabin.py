"""Cabin exterior, interior and utility station as a deterministic part list (pure python / numpy).

Everything derives from cabin_spec.py (world.toml [cabin]) and the flattened pad height in heightfield.json, so the
building matches the footprints that the layout route check already blocks. Output: forest/exports/cabin/
cabin_manifest.json, consumed by forest/blender/build_cabin_library.py (visuals) and, later, by physics (colliders).

Part kinds (world coordinates, metres, Z up; yaw in degrees about +Z):
    box       center, size, [yaw]                    log     axis x|y, a0, a1 (along the axis), c (other axis), z, r
    wedge     x0, x1, y0, y1, z_hi (at x0), z_lo (at x1), z_base   (the annex ramp)
    slab      4 top corners (CCW), thickness         cyl     center (base), r, h
    torus     center, R, r                            prop    slug, location, yaw, target size
    label     text, location, yaw, size               light   type, location, kelvin, watts, [radius]
Every part has: name (CABIN_*), group (Exterior | Interior | Utility), material, physical (blocks a robot below
obstacle_band top) and collider (exported for physics). Lights and labels are never physical.

Robot-envelope checks (world.toml [robot_envelope]) cover the annex door, threshold, ramp, landing, dock pad and a
turning circle; a footprint check proves that every physical part below the route obstacle band lies inside the layout
route footprints (main, porch, steps, annex, ramp), so the accepted route results stay exact.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .cabin_spec import Rect, build_cabin_spec
from .config import REPO_ROOT

CABIN_DIR = REPO_ROOT / "forest" / "exports" / "cabin"
SCHEMA = "saving_forest.cabin/1"

LOG_R = 0.13          # log radius
COURSE = 0.22         # course spacing (logs overlap the course below by 2r - COURSE; chinking fills the seam)
NOTCH = 0.30          # saddle-notch extension of the log ends beyond the crossing wall's outer face
COURSES = 11          # wall courses up to the eave
PITCH_DEG = 38.0
OVERHANG = 0.5
ROOF_T = 0.18


def cabin_config_hash(cfg: dict) -> str:
    blob = json.dumps({k: cfg[k] for k in ("world", "cabin", "robot_envelope")}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _r(v):
    return [_r(x) for x in v] if isinstance(v, (list, tuple)) else round(float(v), 5)


class Parts:
    def __init__(self):
        self.items: list[dict] = []
        self.count: dict[str, int] = {}

    def add(self, kind: str, base: str, group: str, material: str, physical: bool, collider: bool | None = None, **kw):
        k = self.count.get(base, 0) + 1
        self.count[base] = k
        rec = {"name": f"CABIN_{base}_{k:02d}", "kind": kind, "group": group, "material": material, "physical": physical,
               "collider": physical if collider is None else collider}
        rec.update({key: (_r(v) if isinstance(v, (int, float, list, tuple)) and not isinstance(v, bool) else v) for key, v in kw.items()})
        self.items.append(rec)
        return rec


def _split(a0: float, a1: float, gaps: list[tuple[float, float]]) -> list[tuple[float, float]]:
    segs = [(a0, a1)]
    for g0, g1 in gaps:
        nxt = []
        for s0, s1 in segs:
            if g1 <= s0 or g0 >= s1:
                nxt.append((s0, s1))
                continue
            if g0 > s0:
                nxt.append((s0, g0))
            if g1 < s1:
                nxt.append((g1, s1))
        segs = nxt
    return [s for s in segs if s[1] - s[0] > 0.05]


def build_parts(cfg: dict, pad_z: float) -> dict:
    spec = build_cabin_spec(cfg)
    m, an, po, st, ra = spec.main, spec.annex, spec.porch, spec.steps, spec.ramp
    z0 = pad_z
    zf = z0 + spec.floor_height
    P = Parts()
    # wall centre lines: log ends (incl. the notch extension) end exactly on the footprint boundary
    wx = m.xmax - NOTCH - LOG_R
    wy = m.ymax - NOTCH - LOG_R
    ix, iy = wx - LOG_R, wy - LOG_R                           # inner log faces
    z_eave = zf + LOG_R + (COURSES - 1) * COURSE + LOG_R     # top of the top course
    rise = (wy + LOG_R + OVERHANG) * math.tan(math.radians(PITCH_DEG))
    z_ridge = z_eave + (wy + LOG_R) * math.tan(math.radians(PITCH_DEG))

    door_front = {"name": "front_door", "wall": "S", "c": 0.0, "w": 0.9, "z0": zf, "z1": zf + 2.05, "clear_w": 0.9, "clear_h": 2.0}
    door_inner = {"name": "annex_inner_door", "wall": "E", "c": 0.55, "w": 0.9, "z0": zf, "z1": zf + 2.0, "clear_w": 0.9, "clear_h": 1.95}
    windows = [{"name": "window_SW", "wall": "S", "c": -2.0, "w": 1.0, "z0": zf + 0.9, "z1": zf + 2.0},
               {"name": "window_SE", "wall": "S", "c": 2.0, "w": 1.0, "z0": zf + 0.9, "z1": zf + 2.0},
               {"name": "window_NW", "wall": "N", "c": -1.6, "w": 0.9, "z0": zf + 1.0, "z1": zf + 1.9},
               {"name": "window_NE", "wall": "N", "c": 1.7, "w": 0.9, "z0": zf + 1.15, "z1": zf + 1.9},
               {"name": "window_E", "wall": "E", "c": -1.75, "w": 0.7, "z0": zf + 1.0, "z1": zf + 1.9},
               {"name": "window_W_N", "wall": "W", "c": 1.55, "w": 0.6, "z0": zf + 1.0, "z1": zf + 1.8},
               {"name": "window_W_S", "wall": "W", "c": -1.55, "w": 0.6, "z0": zf + 1.0, "z1": zf + 1.8}]
    openings = [door_front, door_inner] + windows
    frame = 0.08

    # ---- stone footing under the main walls (floor height) and the floor
    for nm, c, s in (("S", (0, -wy, (z0 - 0.05 + zf) / 2), (2 * wx + 2 * LOG_R, 2 * LOG_R + 0.06, zf - z0 + 0.05)),
                     ("N", (0, wy, (z0 - 0.05 + zf) / 2), (2 * wx + 2 * LOG_R, 2 * LOG_R + 0.06, zf - z0 + 0.05)),
                     ("W", (-wx, 0, (z0 - 0.05 + zf) / 2), (2 * LOG_R + 0.06, 2 * wy, zf - z0 + 0.05)),
                     ("E", (wx, 0, (z0 - 0.05 + zf) / 2), (2 * LOG_R + 0.06, 2 * wy, zf - z0 + 0.05))):
        P.add("box", f"footing_{nm}", "Exterior", "stone", True, center=c, size=s)
    P.add("box", "floor_main", "Interior", "floor_planks", True, center=(0, 0, zf - 0.06), size=(2 * ix, 2 * iy, 0.12))

    # ---- log walls: alternating courses (E/W walls half a course higher), split at openings
    walls = {"S": ("x", -wy), "N": ("x", wy), "W": ("y", -wx), "E": ("y", wx)}
    for wname, (axis, c) in walls.items():
        offs = 0.0 if wname in ("S", "N") else COURSE / 2
        ext = m.xmax if axis == "x" else m.ymax
        for k in range(COURSES):
            z = zf + LOG_R + k * COURSE + offs
            if z + LOG_R > z_eave + 1e-6:
                continue
            gaps = []
            for o in openings:
                if o["wall"] == wname and z + LOG_R * 0.6 > o["z0"] and z - LOG_R * 0.6 < o["z1"]:
                    gaps.append((o["c"] - o["w"] / 2 - frame, o["c"] + o["w"] / 2 + frame))
            for a0, a1 in _split(-ext, ext, gaps):
                P.add("log", f"log_{wname}", "Exterior", "log", z < zf + 0.85 + LOG_R, axis=axis, a0=a0, a1=a1, c=c, z=z, r=LOG_R,
                      collider=False)
    # wall colliders: solid boxes to the eave with gaps at the two doors only
    for wname, (axis, c) in walls.items():
        ext = m.xmax if axis == "x" else m.ymax
        gaps = [(o["c"] - o["w"] / 2 - frame, o["c"] + o["w"] / 2 + frame) for o in (door_front, door_inner) if o["wall"] == wname]
        for a0, a1 in _split(-ext + NOTCH, ext - NOTCH, gaps):
            mid, ln = (a0 + a1) / 2, a1 - a0
            cen = (mid, c, (zf + z_eave) / 2) if axis == "x" else (c, mid, (zf + z_eave) / 2)
            siz = (ln, 2 * LOG_R, z_eave - zf) if axis == "x" else (2 * LOG_R, ln, z_eave - zf)
            P.add("box", f"wallcol_{wname}", "Exterior", "none", True, center=cen, size=siz, collider_only=True)
    # gables (E/W): shortening log courses up to the ridge
    t = math.tan(math.radians(PITCH_DEG))
    k = 0
    z = z_eave + LOG_R
    while z < z_ridge - 0.12:
        half = (z_ridge - z) / t
        for gx in (-wx, wx):
            P.add("log", "gable_log", "Exterior", "log", False, axis="y", a0=-half, a1=half, c=gx, z=z, r=LOG_R)
        z += COURSE
        k += 1
    # ridge and purlin logs
    for yy, zz in ((0.0, z_ridge - 0.05), (wy * 0.5, z_ridge - 0.5 * wy * t - 0.05), (-wy * 0.5, z_ridge - 0.5 * wy * t - 0.05)):
        P.add("log", "purlin", "Exterior", "log", False, axis="x", a0=-(wx + OVERHANG), a1=wx + OVERHANG, c=yy, z=zz - 0.12, r=0.12)
    # ---- roof (two slate slabs) + fascia
    xr0, xr1 = -(wx + LOG_R + OVERHANG), wx + LOG_R + OVERHANG
    ye = wy + LOG_R + OVERHANG
    z_low = z_ridge - ye * t
    for sgn, nm in ((1, "N"), (-1, "S")):
        corners = [(xr0, 0.0, z_ridge + 0.02), (xr1, 0.0, z_ridge + 0.02), (xr1, sgn * ye, z_low), (xr0, sgn * ye, z_low)]
        if sgn < 0:
            corners = corners[::-1]
        P.add("slab", f"roof_{nm}", "Exterior", "slate", False, collider=True, corners=corners, thickness=ROOF_T)
        P.add("box", f"fascia_{nm}", "Exterior", "planks", False, center=(0, sgn * (ye + 0.02), z_low - 0.08), size=(xr1 - xr0, 0.04, 0.22))
    P.add("box", "ridge_cap", "Exterior", "slate", False, center=(0, 0, z_ridge + 0.12), size=(xr1 - xr0, 0.22, 0.06))
    # ---- interior fireplace + chimney stack (inside the west wall; rises through the roof near the gable)
    fx0 = -ix
    # fireplace with a real opening (back, jambs, lintel, base); one solid collider box for physics
    P.add("box", "fireplace_col", "Interior", "none", True, center=(fx0 + 0.36, 0, zf + 0.75), size=(0.72, 1.7, 1.5), collider_only=True)
    P.add("box", "fireplace_back", "Interior", "stone", False, center=(fx0 + 0.15, 0, zf + 0.75), size=(0.3, 1.7, 1.5))
    for sgn in (1, -1):
        P.add("box", "fireplace_jamb", "Interior", "stone", False, center=(fx0 + 0.51, sgn * 0.625, zf + 0.75), size=(0.42, 0.45, 1.5))
    P.add("box", "fireplace_lintel", "Interior", "stone", False, center=(fx0 + 0.51, 0, zf + 1.125), size=(0.42, 0.8, 0.75))
    P.add("box", "fireplace_base", "Interior", "stone", False, center=(fx0 + 0.51, 0, zf + 0.05), size=(0.42, 0.8, 0.1))
    P.add("box", "firebox", "Interior", "soot", False, center=(fx0 + 0.315, 0, zf + 0.42), size=(0.03, 0.8, 0.65))
    for k, (yy, rr) in enumerate(((-0.12, 0.05), (0.1, 0.045))):
        P.add("log", "fire_log", "Interior", "firewood", False, axis="y", a0=yy - 0.2, a1=yy + 0.2, c=fx0 + 0.45 + 0.08 * k, z=zf + 0.1 + rr + 0.02 * k, r=rr)
    P.add("box", "mantel", "Interior", "planks", False, center=(fx0 + 0.78, 0, zf + 1.5), size=(0.22, 1.9, 0.12))
    P.add("box", "hearth", "Interior", "stone", True, center=(fx0 + 0.95, 0, zf + 0.05), size=(0.5, 1.9, 0.1))
    P.add("box", "chimney", "Exterior", "stone", False, collider=True, center=(fx0 + 0.3, 0, (zf + 1.5 + z_ridge + 0.9) / 2),
          size=(0.6, 0.8, z_ridge + 0.9 - zf - 1.5))
    P.add("box", "chimney_cap", "Exterior", "stone", False, center=(fx0 + 0.3, 0, z_ridge + 0.95), size=(0.75, 0.95, 0.1))
    # ---- ceiling tie beams
    for bx in (-2.0, -0.6, 0.8, 2.2):
        P.add("log", "tie_beam", "Interior", "log", False, axis="y", a0=-wy, a1=wy, c=bx, z=z_eave - 0.1, r=0.1)
    # ---- windows (frame + glass) and doors
    for o in windows + [door_front]:
        w, zc, h = o["w"], (o["z0"] + o["z1"]) / 2, o["z1"] - o["z0"]
        ax, c = walls[o["wall"]]
        def at(u, du=0.0):  # point on the wall at along-coordinate u (du: offset normal to the wall)
            return (u, c + du, zc) if ax == "x" else (c + du, u, zc)
        def sz(a, n, hh):
            return (a, n, hh) if ax == "x" else (n, a, hh)
        if o["name"] != "front_door":
            P.add("box", "window_glass", "Exterior", "glass", False, center=at(o["c"]), size=sz(w, 0.02, h))
            for u in (o["c"] - w / 2 - frame / 2, o["c"] + w / 2 + frame / 2):
                P.add("box", "window_frame", "Exterior", "trim", False, center=at(u), size=sz(frame, 2 * LOG_R + 0.04, h + 2 * frame))
            for zz in (o["z0"] - frame / 2, o["z1"] + frame / 2):
                P.add("box", "window_frame", "Exterior", "trim", False, center=(at(o["c"])[0], at(o["c"])[1], zz) if ax == "x"
                      else (at(o["c"])[0], at(o["c"])[1], zz), size=sz(w + 2 * frame, 2 * LOG_R + 0.06, frame))
            P.add("box", "window_mullion", "Exterior", "trim", False, center=at(o["c"]), size=sz(0.04, 0.05, h))
            P.add("box", "window_mullion", "Exterior", "trim", False, center=at(o["c"]), size=sz(w, 0.05, 0.04))
    # front door: plank leaf with a glazed upper panel, frame
    d = door_front
    P.add("box", "front_door_leaf", "Exterior", "door", True, center=(d["c"], -wy, zf + 0.6), size=(d["w"], 0.06, 1.2))
    P.add("box", "front_door_glass", "Exterior", "glass", False, center=(d["c"], -wy, zf + 1.6), size=(d["w"] - 0.16, 0.03, 0.7))
    P.add("box", "front_door_rail", "Exterior", "door", False, center=(d["c"], -wy, zf + 1.98), size=(d["w"], 0.06, 0.1))
    for u in (d["c"] - d["w"] / 2 + 0.05, d["c"] + d["w"] / 2 - 0.05):
        P.add("box", "front_door_stile", "Exterior", "door", False, center=(u, -wy, zf + 1.6), size=(0.1, 0.06, 0.7))
    for u in (d["c"] - d["w"] / 2 - frame / 2, d["c"] + d["w"] / 2 + frame / 2):
        P.add("box", "door_frame", "Exterior", "trim", False, center=(u, -wy, zf + 1.04), size=(frame, 2 * LOG_R + 0.04, 2.08))
    P.add("box", "door_frame", "Exterior", "trim", False, center=(d["c"], -wy, d["z1"] + frame / 2), size=(d["w"] + 2 * frame, 2 * LOG_R + 0.06, frame))
    # interior door main <-> annex (open, leaf swung into the main room against the east wall)
    d = door_inner
    P.add("box", "inner_door_leaf", "Interior", "door", False, center=(ix - 0.45, d["c"] + d["w"] / 2 + 0.03, zf + 0.99), size=(0.88, 0.05, 1.96))

    # ---- porch: deck, posts, railings, shed roof, steps
    py0, py1 = po.ymin, -wy - LOG_R
    P.add("box", "porch_deck", "Exterior", "deck", True, center=(0, (py0 + py1) / 2, zf - 0.05), size=(po.xmax - po.xmin, py1 - py0, 0.1))
    P.add("box", "porch_skirt", "Exterior", "planks", True, center=(0, (py0 + py1) / 2, (z0 + zf - 0.1) / 2),
          size=(po.xmax - po.xmin - 0.1, py1 - py0 - 0.1, zf - 0.1 - z0))
    z_proof_lo = zf + 2.25
    posts = [(-3.38, py0 + 0.12), (-1.08, py0 + 0.12), (1.08, py0 + 0.12), (3.38, py0 + 0.12)]
    for x, y in posts:
        P.add("box", "porch_post", "Exterior", "log_post", True, center=(x, y, (zf + z_proof_lo) / 2), size=(0.16, 0.16, z_proof_lo - zf))
    for xa, xb in ((-3.38, -1.08), (1.08, 3.38)):
        for zz, hh in ((zf + 0.92, 0.07), (zf + 0.12, 0.06)):
            P.add("box", "porch_rail", "Exterior", "trim", True, center=((xa + xb) / 2, py0 + 0.12, zz), size=(xb - xa, 0.06, hh))
        n = int((xb - xa) / 0.14)
        for i in range(1, n):
            P.add("box", "porch_baluster", "Exterior", "trim", True, center=(xa + i * (xb - xa) / n, py0 + 0.12, zf + 0.52), size=(0.035, 0.035, 0.76))
    for xs in (-3.38, 3.38):
        P.add("box", "porch_rail", "Exterior", "trim", True, center=(xs, (py0 + 0.12 + py1) / 2, zf + 0.92), size=(0.06, py1 - py0 - 0.12, 0.07))
        n = int((py1 - py0 - 0.12) / 0.14)
        for i in range(1, n):
            P.add("box", "porch_baluster", "Exterior", "trim", True, center=(xs, py0 + 0.12 + i * (py1 - py0 - 0.12) / n, zf + 0.52),
                  size=(0.035, 0.035, 0.76))
    yr0 = py0 - 0.35
    pr_lo = z_proof_lo + 0.1
    pr_hi = z_eave - 0.05
    P.add("slab", "porch_roof", "Exterior", "slate", False, collider=True,
          corners=[(-3.75, py1, pr_hi), (-3.75, yr0, pr_lo), (3.75, yr0, pr_lo), (3.75, py1, pr_hi)], thickness=0.12)
    P.add("log", "porch_beam", "Exterior", "log", False, axis="x", a0=-3.6, a1=3.6, c=py0 + 0.12, z=z_proof_lo + 0.04, r=0.1)
    for i in range(3):  # 3 treads from the deck down to the pad
        tz = zf - (i + 1) * (zf - z0) / 3
        y1 = st.ymax - i * (st.ymax - st.ymin) / 3
        P.add("box", "step", "Exterior", "deck", True, center=(0, (st.ymin + y1) / 2, (z0 + tz) / 2 + 0.0), size=(st.xmax - st.xmin, y1 - st.ymin, tz - z0 + 0.0),
              riser_m=(zf - z0) / 3)
    # porch dressing (inside the porch footprint): firewood stack, chopping block + hatchet, bench, lantern
    for row in range(4):
        for j in range(5 - (row % 2)):
            P.add("log", "firewood", "Exterior", "firewood", True, axis="y", a0=-4.35, a1=-3.95, c=-3.05 + j * 0.115 + (row % 2) * 0.058,
                  z=zf + 0.055 + row * 0.1, r=0.055)
    P.add("cyl", "chopping_block", "Exterior", "endgrain", True, center=(-2.35, -4.25, zf), r=0.22, h=0.42)
    P.add("prop", "hatchet", "Exterior", "prop", False, slug="hatchet", location=(-2.35, -4.25, zf + 0.42), yaw=20.0, tilt=-25.0, target=0.29)
    P.add("box", "bench_seat", "Exterior", "planks", True, center=(1.9, -wy - LOG_R - 0.3, zf + 0.44), size=(1.5, 0.38, 0.06))
    for bx in (1.25, 2.55):
        P.add("box", "bench_leg", "Exterior", "planks", True, center=(bx, -wy - LOG_R - 0.3, zf + 0.21), size=(0.08, 0.34, 0.42))
    P.add("prop", "porch_lantern", "Exterior", "prop", False, slug="Lantern_01", location=(0.75, -wy - LOG_R - 0.12, zf + 1.85), yaw=180.0, target=0.29)

    # ---- utility annex (lean-to, plank walls) — the robot home port
    ax0 = wx + LOG_R
    ax1 = an.xmax
    ay = an.ymax
    wt = 0.1
    z_a_hi, z_a_lo = zf + 2.55, zf + 2.25
    dd = {"name": "annex_double_door", "wall": "AE", "c": 0.0, "w": spec.door_clear_width, "z0": zf, "z1": zf + 2.05,
          "clear_w": spec.door_clear_width, "clear_h": 2.0, "threshold_rise_m": 0.0}
    P.add("box", "annex_floor", "Utility", "concrete", True, center=((ax0 + ax1) / 2, 0, (z0 + zf) / 2), size=(ax1 - ax0, 2 * ay, zf - z0))
    for sgn, nm in ((1, "N"), (-1, "S")):
        P.add("box", f"annex_wall_{nm}", "Utility", "planks", True, center=((ax0 + ax1) / 2, sgn * (ay - wt / 2), (zf + z_a_lo) / 2 + 0.0),
              size=(ax1 - ax0, wt, z_a_lo - zf + 0.15))
    for y0_, y1_ in ((-ay, -dd["w"] / 2 - frame), (dd["w"] / 2 + frame, ay)):
        P.add("box", "annex_wall_E", "Utility", "planks", True, center=(ax1 - wt / 2, (y0_ + y1_) / 2, (zf + z_a_lo) / 2), size=(wt, y1_ - y0_, z_a_lo - zf))
    P.add("box", "annex_wall_E_head", "Utility", "planks", False, center=(ax1 - wt / 2, 0, (dd["z1"] + frame + z_a_lo) / 2),
          size=(wt, dd["w"] + 2 * frame, z_a_lo - dd["z1"] - frame))
    for u in (-dd["w"] / 2 - frame / 2, dd["w"] / 2 + frame / 2):
        P.add("box", "annex_door_frame", "Utility", "trim", True, center=(ax1 - wt / 2, u, zf + 1.06), size=(wt + 0.04, frame, 2.12))
    P.add("box", "annex_door_frame", "Utility", "trim", False, center=(ax1 - wt / 2, 0, dd["z1"] + frame / 2), size=(wt + 0.04, dd["w"] + 2 * frame, frame))
    P.add("box", "annex_threshold", "Utility", "steel", False, center=(ax1 - wt / 2, 0, zf - 0.004), size=(wt + 0.04, dd["w"], 0.008))
    for sgn in (1, -1):  # double door, both leaves open inward against the jambs (90 deg)
        P.add("box", "annex_door_leaf", "Utility", "door", True, center=(ax1 - wt - 0.3, sgn * (dd["w"] / 2 + 0.03), zf + 1.0), size=(0.6, 0.05, 2.0))
    P.add("slab", "annex_roof", "Utility", "slate", False, collider=True,
          corners=[(ax0 - 0.05, -ay - 0.3, z_a_hi), (ax1 + 0.35, -ay - 0.3, z_a_lo), (ax1 + 0.35, ay + 0.3, z_a_lo), (ax0 - 0.05, ay + 0.3, z_a_hi)][::-1],
          thickness=0.12)
    # ramp (wedge) with kerbs
    P.add("wedge", "ramp", "Utility", "deck", True, x0=ra.xmin, x1=ra.xmax, y0=ra.ymin, y1=ra.ymax, z_hi=zf, z_lo=z0, z_base=z0 - 0.02)
    kerb = 0.05
    L = ra.xmax - ra.xmin
    ang = math.degrees(math.atan((zf - z0) / L))
    for sgn in (1, -1):
        P.add("box", "ramp_kerb", "Utility", "trim", True, center=((ra.xmin + ra.xmax) / 2, sgn * (ra.ymax - kerb / 2), (zf + z0) / 2 + 0.03),
              size=((L - 0.06 * math.sin(math.radians(ang))) / math.cos(math.radians(ang)) - 0.004, kerb, 0.06), pitch=ang, kerb_m=kerb)
    # utility interior: dock pad + charger, three sorting bins, unloading chute, tool rack, lights
    dock = {"center": ((ax0 + 0.15 + 0.75), -0.45), "size": (1.4, 0.8)}
    P.add("box", "dock_pad", "Utility", "rubber_mat", False, center=(dock["center"][0], dock["center"][1], zf + 0.006), size=(*dock["size"], 0.012))
    P.add("box", "dock_pad_border", "Utility", "safety_yellow", False, center=(dock["center"][0], dock["center"][1], zf + 0.004),
          size=(dock["size"][0] + 0.1, dock["size"][1] + 0.1, 0.008))
    P.add("box", "charger", "Utility", "charger", True, center=(ax0 + 0.08, -0.45, zf + 0.45), size=(0.16, 0.36, 0.5))
    P.add("box", "charger_contact", "Utility", "charger_light", False, center=(ax0 + 0.165, -0.45, zf + 0.3), size=(0.01, 0.2, 0.04))
    bins = []
    for i, (nm, mat) in enumerate((("RECYCLING", "bin_blue"), ("LANDFILL", "bin_grey"), ("COMPOST", "bin_green"))):
        bx = ax0 + 1.62 + i * 0.6
        by = ay - wt - 0.3
        bins.append((bx - 0.26, bx + 0.26, by - 0.28, by + 0.28))
        P.add("box", f"bin_{nm.lower()}", "Utility", mat, True, center=(bx, by, zf + 0.42), size=(0.52, 0.56, 0.84))
        P.add("box", f"bin_lid_{nm.lower()}", "Utility", mat, False, center=(bx, by, zf + 0.86), size=(0.55, 0.59, 0.04))
        P.add("label", f"bin_label_{nm.lower()}", "Utility", "label", False, text=nm, location=(bx, by - 0.285, zf + 0.62), yaw=0.0, size=0.075)
    P.add("box", "chute", "Utility", "steel", False, center=(ax0 + 2.22, ay - wt - 0.18, zf + 1.3), size=(1.5, 0.36, 0.05), pitch=-12.0)
    P.add("box", "chute_hopper", "Utility", "steel", False, center=(ax0 + 2.22, ay - wt - 0.25, zf + 1.55), size=(1.5, 0.5, 0.35))
    # The 0.06 m deep rack is mounted flush on the annex south wall
    # (back face = wall inner face -ay + wt). The hanging tools
    # move with the rack (rigid assembly translation, -10 mm in y); nothing else changes.
    rack_y = -ay + wt + 0.03
    P.add("box", "tool_rack", "Utility", "planks", True, center=(ax0 + 2.0, rack_y, zf + 1.3), size=(1.4, 0.06, 0.9))
    for i in range(5):
        P.add("box", "tool_handle", "Utility", "endgrain", False, center=(ax0 + 1.45 + i * 0.27, rack_y + 0.06, zf + 1.1), size=(0.035, 0.035, 1.0))
    P.add("prop", "annex_lantern", "Utility", "prop", False, slug="Lantern_01", location=(ax1 + 0.25, 0.95, zf + 2.0), yaw=90.0, target=0.29)
    P.add("light", "annex_light", "Utility", "none", False, type="AREA", location=((ax0 + ax1) / 2, 0, z_a_lo - 0.15), kelvin=4000, watts=120, size=1.0)

    # ---- interior furnishing (main room; props from Poly Haven, rest procedural)
    I = "Interior"
    P.add("box", "rug", I, "rug", False, center=(-0.75, 0.0, zf + 0.006), size=(2.4, 1.7, 0.012))
    P.add("prop", "sofa", I, "prop", False, slug="Sofa_01", location=(0.45, 0.0, zf), yaw=-90.0, target=1.57)
    P.add("prop", "armchair", I, "prop", False, slug="ArmChair_01", location=(-1.0, 1.35, zf), yaw=-30.0, target=0.85)
    P.add("prop", "armchair", I, "prop", False, slug="ArmChair_01", location=(-1.0, -1.35, zf), yaw=210.0, target=0.85)
    P.add("prop", "rocking_chair", I, "prop", False, slug="Rockingchair_01", location=(-1.95, -1.55, zf), yaw=217.0, target=0.83)
    P.add("box", "coffee_table", I, "planks", False, center=(-0.75, 0.0, zf + 0.42), size=(1.0, 0.6, 0.06))
    for tx in (-1.18, -0.32):
        for ty in (-0.24, 0.24):
            P.add("box", "coffee_table_leg", I, "planks", False, center=(tx, ty, zf + 0.2), size=(0.06, 0.06, 0.4))
    # dining table + two benches (procedural; WoodenTable_01 is a 0.55 m low table and stands on the porch)
    P.add("box", "dining_top", I, "planks", False, center=(1.85, 0.7, zf + 0.75), size=(1.4, 0.8, 0.05))
    for tx in (1.25, 2.45):
        P.add("box", "dining_trestle", I, "planks", False, center=(tx, 0.7, zf + 0.36), size=(0.08, 0.6, 0.72))
    for by in (0.12, 1.28):
        P.add("box", "dining_bench", I, "planks", False, center=(1.85, by, zf + 0.44), size=(1.3, 0.3, 0.05))
        for tx in (1.32, 2.38):
            P.add("box", "dining_bench_leg", I, "planks", False, center=(tx, by, zf + 0.21), size=(0.06, 0.26, 0.42))
    P.add("prop", "oil_lamp", I, "prop", False, slug="vintage_oil_lamp", location=(fx0 + 0.95, -0.72, zf + 0.1), yaw=0.0, target=0.8)
    P.add("prop", "porch_table", "Exterior", "prop", False, slug="WoodenTable_01", location=(1.9, -3.75, zf), yaw=0.0, target=1.8)
    P.add("box", "kitchen_counter", I, "planks", False, center=(1.75, iy - 0.3, zf + 0.45), size=(2.2, 0.6, 0.9))
    P.add("box", "kitchen_top", I, "stone", False, center=(1.75, iy - 0.3, zf + 0.92), size=(2.26, 0.64, 0.05))
    P.add("box", "kitchen_shelf", I, "planks", False, center=(1.75, iy - 0.12, zf + 1.75), size=(2.0, 0.24, 0.04))
    P.add("prop", "bookshelf", I, "prop", False, slug="Shelf_01", location=(-0.55, iy - 0.14, zf), yaw=0.0, target=2.08)
    for sz_, zz in ((0.0, 0.42), (0.0, 0.95), (0.0, 1.47)):
        P.add("prop", "books", I, "prop", False, slug="book_encyclopedia_set_01", location=(-0.55, iy - 0.16, zf + zz), yaw=0.0, target=0.55)
    P.add("box", "bed_frame", I, "planks", False, center=(2.0, -iy + 0.55, zf + 0.22), size=(1.95, 1.0, 0.44))
    P.add("box", "bed_mattress", I, "blanket", False, center=(2.0, -iy + 0.55, zf + 0.5), size=(1.9, 0.95, 0.16))
    P.add("box", "bed_pillow", I, "linen", False, center=(2.78, -iy + 0.55, zf + 0.62), size=(0.3, 0.6, 0.12))
    P.add("torus", "cat_bed", I, "cat_bed", False, center=(fx0 + 1.45, 1.1, zf + 0.07), R=0.24, r=0.07)
    P.add("cyl", "cat_bed_cushion", I, "linen", False, center=(fx0 + 1.45, 1.1, zf + 0.01), r=0.22, h=0.05)
    P.add("box", "scratch_post_base", I, "rug", False, center=(-2.55, 1.75, zf + 0.025), size=(0.45, 0.45, 0.05))
    P.add("cyl", "scratch_post", I, "sisal", False, center=(-2.55, 1.75, zf + 0.05), r=0.06, h=0.85)
    P.add("box", "scratch_post_top", I, "rug", False, center=(-2.55, 1.75, zf + 0.92), size=(0.38, 0.38, 0.04))
    P.add("prop", "plant", I, "prop", False, slug="potted_plant_01", location=(-2.55, -1.85, zf), yaw=30.0, target=1.0)
    # chandelier + lights (2700 K, the fire warmer)
    P.add("torus", "chandelier_ring", I, "iron", False, center=(-0.75, 0.0, z_eave - 0.35), R=0.45, r=0.02)
    for i in range(6):
        a = i * math.pi / 3
        loc = (-0.75 + 0.45 * math.cos(a), 0.45 * math.sin(a), z_eave - 0.3)
        P.add("cyl", "candle", I, "candle", False, center=loc, r=0.015, h=0.08)
        P.add("light", "chandelier_light", I, "none", False, type="POINT", location=(loc[0], loc[1], loc[2] + 0.1), kelvin=2700, watts=18, radius=0.02)
    P.add("light", "fire_light", I, "none", False, type="POINT", location=(fx0 + 0.5, 0, zf + 0.3), kelvin=1900, watts=120, radius=0.12)
    P.add("box", "fire_embers", I, "embers", False, center=(fx0 + 0.47, 0, zf + 0.11), size=(0.3, 0.6, 0.02))
    P.add("light", "lamp_light", I, "none", False, type="POINT", location=(fx0 + 0.95, -0.72, zf + 0.62), kelvin=2700, watts=20, radius=0.03)
    P.add("light", "porch_light", "Exterior", "none", False, type="POINT", location=(0.75, -wy - LOG_R - 0.12, zf + 1.72), kelvin=2700, watts=15, radius=0.03)

    geo = {"pad_z": z0, "floor_z": zf, "eave_z": z_eave, "ridge_z": z_ridge, "wall_centre": [wx, wy], "inner_face": [ix, iy],
           "annex_x": [ax0, ax1], "annex_y": [-ay, ay], "annex_roof_z": [z_a_hi, z_a_lo], "roof_pitch_deg": PITCH_DEG,
           "overhang_m": OVERHANG, "log_radius_m": LOG_R, "course_m": COURSE, "notch_m": NOTCH}
    return {"spec": spec, "parts": P.items, "openings": openings + [dd], "dock_pad": dock, "bins": bins, "geometry": geo}


# --------------------------------------------------------------------------- envelope / footprint checks


def _part_bounds(p: dict) -> tuple[float, float, float, float, float, float] | None:
    k = p["kind"]
    if k == "box":
        (cx, cy, cz), (sx, sy, sz) = p["center"], p["size"]
        a = math.radians(p.get("pitch", 0.0))  # pitch: rotation about +Y (positive = the +X end goes down)
        hx = abs(sx / 2 * math.cos(a)) + abs(sz / 2 * math.sin(a))
        hz = abs(sx / 2 * math.sin(a)) + abs(sz / 2 * math.cos(a))
        return cx - hx, cx + hx, cy - sy / 2, cy + sy / 2, cz - hz, cz + hz
    if k == "log":
        r = p["r"]
        if p["axis"] == "x":
            return p["a0"], p["a1"], p["c"] - r, p["c"] + r, p["z"] - r, p["z"] + r
        return p["c"] - r, p["c"] + r, p["a0"], p["a1"], p["z"] - r, p["z"] + r
    if k == "wedge":
        return p["x0"], p["x1"], p["y0"], p["y1"], p["z_base"], p["z_hi"]
    if k == "cyl":
        (cx, cy, cz), r = p["center"], p["r"]
        return cx - r, cx + r, cy - r, cy + r, cz, cz + p["h"]
    if k == "slab":
        xs, ys, zs = zip(*p["corners"])
        return min(xs), max(xs), min(ys), max(ys), min(zs) - p["thickness"], max(zs)
    if k == "torus":
        (cx, cy, cz), R, r = p["center"], p["R"], p["r"]
        return cx - R - r, cx + R + r, cy - R - r, cy + R + r, cz - r, cz + r
    return None


def _inside_union(b, rects: list[Rect], tol=1e-6) -> bool:
    """Axis-aligned box (x0, x1, y0, y1) covered by the union of rects (sampled on a 2 cm grid)."""
    x0, x1, y0, y1 = b
    nx, ny = max(2, int((x1 - x0) / 0.02) + 1), max(2, int((y1 - y0) / 0.02) + 1)
    for i in range(nx):
        x = x0 + (x1 - x0) * i / (nx - 1)
        for j in range(ny):
            y = y0 + (y1 - y0) * j / (ny - 1)
            if not any(r.xmin - tol <= x <= r.xmax + tol and r.ymin - tol <= y <= r.ymax + tol for r in rects):
                return False
    return True


def envelope_checks(cfg: dict, built: dict) -> dict:
    env = cfg["robot_envelope"]
    spec = built["spec"]
    geo = built["geometry"]
    w, L, h = env["width_m"], env["length_m"], env["height_m"]
    mgn, step = env["clearance_margin_m"], env["step_height_m"]
    dd = next(o for o in built["openings"] if o["name"] == "annex_double_door")
    inner = next(o for o in built["openings"] if o["name"] == "annex_inner_door")
    kerb = next(p for p in built["parts"] if p["name"].startswith("CABIN_ramp_kerb"))["kerb_m"]
    ramp_clear = (spec.ramp.ymax - spec.ramp.ymin) - 2 * kerb
    ax0, ax1 = geo["annex_x"]
    ay0, ay1 = geo["annex_y"]
    wall_t = 0.1
    free_x = (ax0, ax1 - wall_t)
    free_y = (ay0 + wall_t + 0.1, ay1 - wall_t)  # tool rack (0.1 incl. handles) on the south wall
    bins = built["bins"]
    # largest turning disc on a 2 cm grid of centres: clear of walls, rack and bins
    best = (0.0, None)
    need = math.hypot(L, w) / 2 + mgn
    x = free_x[0]
    while x <= free_x[1]:
        y = free_y[0]
        while y <= free_y[1]:
            r = min(x - free_x[0], free_x[1] - x, y - free_y[0], free_y[1] - y)
            for bx0, bx1, by0, by1 in bins:
                dx = max(bx0 - x, 0, x - bx1)
                dy = max(by0 - y, 0, y - by1)
                r = min(r, math.hypot(dx, dy))
            if r > best[0]:
                best = (r, (round(x, 3), round(y, 3)))
            y += 0.02
        x += 0.02
    dock = built["dock_pad"]
    dpx0, dpx1 = dock["center"][0] - dock["size"][0] / 2, dock["center"][0] + dock["size"][0] / 2
    dpy0, dpy1 = dock["center"][1] - dock["size"][1] / 2, dock["center"][1] + dock["size"][1] / 2
    dock_clear_of_bins = all(dpx1 <= b[0] or dpx0 >= b[1] or dpy1 <= b[2] or dpy0 >= b[3] for b in bins)
    landing = ax1 - wall_t - ax0
    checks = {
        "annex_door_clear_width": {"value": dd["clear_w"], "limit": w + 2 * mgn, "pass": dd["clear_w"] >= w + 2 * mgn},
        "annex_door_clear_height": {"value": dd["clear_h"], "limit": h + mgn, "pass": dd["clear_h"] >= h + mgn},
        "annex_threshold_rise": {"value": dd["threshold_rise_m"], "limit": step, "pass": dd["threshold_rise_m"] <= step},
        "ramp_angle_deg": {"value": round(spec.ramp_angle_deg, 4), "limit": min(cfg["cabin"]["ramp_max_deg"], env["max_slope_deg"]),
                           "pass": spec.ramp_angle_deg <= min(cfg["cabin"]["ramp_max_deg"], env["max_slope_deg"]) + 1e-9},
        "ramp_clear_width": {"value": round(ramp_clear, 4), "limit": w + 2 * mgn, "pass": ramp_clear >= w + 2 * mgn},
        "ramp_foot_lip": {"value": 0.0, "limit": step, "pass": True, "note": "ramp foot at pad height (pad flat to 1e-6 m)"},
        "annex_landing_depth": {"value": round(landing, 4), "limit": L + 2 * mgn, "pass": landing >= L + 2 * mgn},
        "dock_pad_size": {"value": list(dock["size"]), "limit": [L + 2 * 0.15 * 0, w + 2 * mgn], "pass": dock["size"][0] >= L and dock["size"][1] >= w + 2 * mgn},
        "dock_pad_clear_of_bins": {"value": dock_clear_of_bins, "pass": dock_clear_of_bins},
        "annex_turning_disc_radius": {"value": round(best[0], 3), "at": best[1], "limit": round(need, 4), "pass": best[0] >= need},
        "inner_door_clear_width": {"value": inner["clear_w"], "limit": w + 2 * mgn, "pass": inner["clear_w"] >= w + 2 * mgn,
                                   "note": "informational: main room <-> annex"},
        "porch_step_riser": {"value": round((spec.floor_height) / 3, 4), "limit": None, "pass": True,
                             "note": "human steps (3 risers); the robot uses the annex ramp"},
    }
    # every physical part reaching into the route obstacle band lies inside the layout route footprints
    band_top = cfg["placement"]["routes"]["obstacle_band_m"][1] if "routes" in cfg["placement"] else 0.85
    outside = []
    for p in built["parts"]:
        if not p["physical"]:
            continue
        b = _part_bounds(p)
        if b is None or b[4] > geo["pad_z"] + band_top:
            continue
        if not _inside_union(b[:4], list(spec.footprints)):
            outside.append(p["name"])
    checks["physical_parts_inside_route_footprints"] = {"value": len(outside), "outside": outside[:20], "band_top_m": band_top,
                                                        "pass": not outside}
    return checks


def colliders(built: dict) -> list[dict]:
    """Oriented boxes for every collider part (logs are covered by the wall boxes)."""
    out = []
    for p in built["parts"]:
        if not p.get("collider"):
            continue
        b = _part_bounds(p)
        if b is None:
            continue
        rec = {"name": p["name"].replace("CABIN_", "COL_CABIN_"), "source": p["name"], "kind": "box"}
        if p["kind"] == "box":
            rec.update(center=p["center"], size=p["size"], yaw_deg=p.get("yaw", 0.0), pitch_deg=p.get("pitch", 0.0))
        elif p["kind"] == "wedge":
            L = p["x1"] - p["x0"]
            ang = math.degrees(math.atan((p["z_hi"] - p["z_lo"]) / L))
            rec.update(kind="wedge", x0=p["x0"], x1=p["x1"], y0=p["y0"], y1=p["y1"], z_hi=p["z_hi"], z_lo=p["z_lo"], z_base=p["z_base"],
                       slope_deg=_r(ang))
        else:
            x0, x1, y0, y1, z0, z1 = b
            rec.update(center=_r([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]), size=_r([x1 - x0, y1 - y0, z1 - z0]), yaw_deg=0.0,
                       pitch_deg=0.0, approx="axis-aligned bounds" if p["kind"] != "slab" else "slab bounds")
        out.append(rec)
    return out


def generate_cabin(cfg: dict, layout_dir: Path, out_dir: Path = CABIN_DIR) -> dict:
    meta = json.loads((Path(layout_dir) / "heightfield.json").read_text())
    built = build_parts(cfg, float(meta["cabin_pad_height_m"]))
    checks = envelope_checks(cfg, built)
    cols = colliders(built)
    spec = built["spec"]
    man = {
        "schema": SCHEMA,
        "version": "1.0",  # tool rack flush on the annex wall
        "cabin_config_hash": cabin_config_hash(cfg),
        "spec": spec.as_dict(),
        "geometry": built["geometry"],
        "openings": built["openings"],
        "dock_pad": built["dock_pad"],
        "parts": built["parts"],
        "colliders": cols,
        "envelope_checks": checks,
        "all_checks_pass": all(c["pass"] for c in checks.values()),
        "counts": {"parts": len(built["parts"]), "physical": sum(p["physical"] for p in built["parts"]), "colliders": len(cols),
                   "props": sum(p["kind"] == "prop" for p in built["parts"]), "lights": sum(p["kind"] == "light" for p in built["parts"]),
                   "by_group": {g: sum(p["group"] == g for p in built["parts"]) for g in ("Exterior", "Interior", "Utility")}},
        "physics": "solid parts are exported by physics/world_model.py",
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "cabin_manifest.json"
    p.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    man["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return man
