"""The map the robot plans on: ground height and slope, everything solid that could be in the way, and the home station.

This is prior knowledge, like a map a ranger would give the robot. Cans are never read from here; the robot has to see them.
All coordinates are world metres: x east, y north, origin at the cabin.
"""

from __future__ import annotations

import json
import math
import struct
import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np

from physics.world_model import write_ground
from robot.paths import ROOT_KEEPOUTS, TERRAIN_KEEPOUTS, TRAILS, WORLD_HEIGHTS, WORLD_XML, ZONES
from walking.route_planner import RouteMap

HEIGHT_RANGE_M = 4.978214  # highest minus lowest point of the terrain
GRID_M = 0.05  # spacing of the height samples
HOME_XY = (11.0, 0.0)  # the first dock
STATION_BOX = (-0.3745, 0.265, 0.2655, 0.755)  # x0, y0, x1, y1 relative to HOME_XY
STATION_APPROACH = (13.6, 0.6)  # every way home ends here, east of the station and between its two docks
MAX_SLOPE_DEG = 8.0
BODY_RADIUS_M = 0.441  # half width of the walking robot with its sideways sway
CAN_AVOID_M = 0.50  # body radius plus half a can
OBSTACLE_BAND_M = 0.70  # solids that start higher above the ground than this do not block the robot


# ---------------------------------------------------------------------- ground
class Terrain:
    """Bilinear-free height lookup: every grid cell is two triangles, split from south-west to north-east as in MuJoCo."""

    def __init__(self, heights, spacing=GRID_M):
        self.z, self.d = heights, float(spacing)
        self.nrow, self.ncol = heights.shape
        self.x0 = -0.5 * (self.ncol - 1) * self.d
        self.y0 = -0.5 * (self.nrow - 1) * self.d

    def height(self, x, y):
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        u, v = (x - self.x0) / self.d, (y - self.y0) / self.d
        j = np.clip(np.floor(u).astype(int), 0, self.ncol - 2)
        i = np.clip(np.floor(v).astype(int), 0, self.nrow - 2)
        fx, fy = np.clip(u - j, 0, 1), np.clip(v - i, 0, 1)
        z00, z01, z10, z11 = self.z[i, j], self.z[i, j + 1], self.z[i + 1, j], self.z[i + 1, j + 1]
        lower = z00 + fx * (z01 - z00) + fy * (z11 - z01)
        return np.where(fx >= fy, lower, z00 + fy * (z10 - z00) + fx * (z11 - z10))

    def slope_deg(self, x, y, h=0.25):
        gx = (self.height(x + h, y) - self.height(x - h, y)) / (2 * h)
        gy = (self.height(x, y + h) - self.height(x, y - h)) / (2 * h)
        return np.degrees(np.arctan(np.hypot(gx, gy)))


@lru_cache(maxsize=1)
def terrain() -> Terrain:
    if not WORLD_HEIGHTS.exists():  # 16 MB, made from the height grid of the layout
        write_ground()
    raw = WORLD_HEIGHTS.read_bytes()
    nrow, ncol = struct.unpack("<ii", raw[:8])
    unit = np.frombuffer(raw, dtype="<f4", count=nrow * ncol, offset=8).reshape(nrow, ncol)
    return Terrain(unit.astype(np.float64) * HEIGHT_RANGE_M + 0.0)


def z_at(x, y) -> float:
    return float(terrain().height(x, y))


# ---------------------------------------------------------------------- solids
def _numbers(text):
    return np.array(text.split(), float)


def _quat_mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _hull(P):
    """Convex outline of points in the plane."""
    P = sorted(set(map(tuple, np.round(P, 4))))
    if len(P) <= 2:
        return np.array(P)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def chain(points):
        out = []
        for p in points:
            while len(out) >= 2 and cross(out[-2], out[-1], p) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]

    return np.array(chain(P) + chain(reversed(P)))


def _surface_points(g, meshes):
    """Points on a box, cylinder, ellipsoid, sphere or mesh of the world file."""
    kind = g.get("type")
    if kind == "mesh":
        return meshes[g.get("mesh")]
    size = _numbers(g.get("size"))
    if kind == "cylinder":
        size = np.array([size[0], size[0], size[1]])
    elif kind == "sphere":
        size = np.array([size[0]] * 3)
    size = np.resize(size, 3)
    R = _quat_mat(_numbers(g.get("quat"))) if g.get("quat") else np.eye(3)
    unit = np.array([[a, b, c] for a in np.linspace(-1, 1, 5) for b in np.linspace(-1, 1, 5) for c in (-1, 1)])
    return _numbers(g.get("pos", "0 0 0")) + (unit * size) @ R.T


def solid_segments() -> np.ndarray:
    """Every solid near the ground as line segments with a radius: rows of x1, y1, x2, y2, r."""
    ground = terrain()
    root = ET.parse(WORLD_XML).getroot()
    meshes = {m.get("name"): _numbers(m.get("vertex")).reshape(-1, 3) for m in root.iter("mesh") if m.get("vertex")}
    segments = []
    for g in root.find("worldbody").findall("geom"):
        name = g.get("name", "")
        if name == "terrain" or name.startswith("BOUNDARY"):
            continue
        if g.get("fromto"):  # trunks, logs and roots are capsules
            a, b = _numbers(g.get("fromto")).reshape(2, 3)
            r = float(g.get("size").split()[0])
            k = max(2, int(np.linalg.norm(b - a) / 0.10) + 1)
            P = np.array([a + s * (b - a) for s in np.linspace(0, 1, k)])
            h = ground.height(P[:, 0], P[:, 1])
            low = (P[:, 2] - r <= h + OBSTACLE_BAND_M) & (P[:, 2] + r >= h - 0.05)
            if low.any():
                Q = P[low]
                segments.append([Q[0, 0], Q[0, 1], Q[-1, 0], Q[-1, 1], r])
        elif g.get("type") in ("mesh", "box", "cylinder", "sphere", "ellipsoid"):
            P = _surface_points(g, meshes)
            if float(P[:, 2].min()) > float(ground.height(*P[:, :2].mean(0))) + OBSTACLE_BAND_M:
                continue
            outline = _hull(P[:, :2])
            for p, q in zip(outline, np.roll(outline, -1, axis=0)):
                segments.append([p[0], p[1], q[0], q[1], 0.03])
    segments += [[x, y, x, y, r] for x, y, r in json.loads(ROOT_KEEPOUTS.read_text())["discs"]]
    segments += [list(map(float, s)) for s in json.loads(TERRAIN_KEEPOUTS.read_text())["segments"]]
    return np.array(segments, float)


# ---------------------------------------------------------------------- routes
def station_box():
    return [STATION_BOX[0] + HOME_XY[0], STATION_BOX[1] + HOME_XY[1], STATION_BOX[2] + HOME_XY[0], STATION_BOX[3] + HOME_XY[1]]


@lru_cache(maxsize=1)
def route_map() -> RouteMap:
    trails = [(np.asarray(t["points"], float), float(t.get("width_m", 2.0))) for t in json.loads(TRAILS.read_text())["trails"]]
    m = RouteMap(terrain().slope_deg, solid_segments(), trails, max_slope_deg=MAX_SLOPE_DEG, body_radius_m=BODY_RADIUS_M)
    b = station_box()
    X, Y = np.meshgrid(m.centres, m.centres)
    m.station = (X >= b[0] - 0.4) & (X <= b[2] + 0.4) & (Y >= b[1] - 0.4) & (Y <= b[3] + 0.4)
    m.blocked = m.blocked | m.station
    return m


def slope_at(x, y) -> float:
    m = route_map()
    return float(m.slope[m.cell(x, y)])


@lru_cache(maxsize=1)
def reachable() -> np.ndarray:
    """Cells the robot can walk to from its first dock."""
    m = route_map()
    start = m.nearest_free(HOME_XY[0] + 1.5, HOME_XY[1])
    seen = np.zeros_like(m.blocked)
    stack = [start]
    seen[start] = True
    while stack:
        i, j = stack.pop()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a, b = i + di, j + dj
                if 0 <= a < m.n and 0 <= b < m.n and not seen[a, b] and not m.blocked[a, b]:
                    seen[a, b] = True
                    stack.append((a, b))
    return seen


def route(a, b, avoid_xy=(), max_leg_m=4.0, free_end_m=0.6):
    """Route from a to b that keeps clear of the cans in avoid_xy (except right at its two ends)."""
    m = route_map()
    extra = None
    if len(avoid_xy):
        X, Y = np.meshgrid(m.centres, m.centres)
        extra = np.zeros_like(m.blocked)
        for x, y in avoid_xy:
            extra |= (X - x) ** 2 + (Y - y) ** 2 <= CAN_AVOID_M**2
        for x, y in (a[:2], b[:2]):
            extra &= ~((X - x) ** 2 + (Y - y) ** 2 <= free_end_m**2)
    return m.route(tuple(a[:2]), tuple(b[:2]), max_leg_m=max_leg_m, extra_blocked=extra)


def with_headings(points):
    """Route points after the first, each with the heading of the leg that leads to it."""
    return [(float(q[0]), float(q[1]), math.atan2(q[1] - p[1], q[0] - p[0])) for p, q in zip(points[:-1], points[1:])]


def path_is_clear(points, step=0.1):
    """True if a straight walk through the points stays clear of solids, steep ground and the station."""
    m = route_map()
    for a, b in zip(points[:-1], points[1:]):
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / step) + 1)
        for s in np.linspace(0, 1, n):
            c = m.cell(a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1]))
            if m.clear[c] < BODY_RADIUS_M or m.slope[c] > MAX_SLOPE_DEG or m.station[c]:
                return False
    return True


def is_open_ground(x, y) -> bool:
    """A place to stop and look around: reachable, 0.8 m clear of everything and at most 6 degrees steep."""
    m = route_map()
    c = m.cell(x, y)
    return bool(reachable()[c] and m.clear[c] >= 0.8 and m.slope[c] <= 6.0)


# ---------------------------------------------------------------------- zones
def zones():
    return json.loads(ZONES.read_text())["zones"]


def zone_viewpoints(zone, spacing, radius=6.0):
    """Scan points of a zone on a triangular grid."""
    cx, cy = zone["centre"]
    out = []
    for row in range(-3, 4):
        for col in range(-3, 4):
            x = cx + spacing * (col + 0.5 * (row % 2))
            y = cy + spacing * row * math.sqrt(3) / 2
            if math.hypot(x - cx, y - cy) <= radius and is_open_ground(x, y):
                out.append((round(x, 3), round(y, 3)))
    return out
