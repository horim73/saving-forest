"""Which part of the forest floor the robot has already looked at."""

from __future__ import annotations

import math

import numpy as np

from walking import forest_map

HEADINGS = 16


class Coverage:
    def __init__(self, range_m, bearing_max_deg):
        self.map = forest_map.route_map()
        self.reachable = forest_map.reachable()
        self.seen = np.zeros_like(self.map.blocked)
        self.solid = self.map.clear <= 0.0
        X, Y = np.meshgrid(self.map.centres, self.map.centres)
        self.zones = {
            z["name"]: ((X - z["centre"][0]) ** 2 + (Y - z["centre"][1]) ** 2 <= 6.5**2) & self.reachable
            for z in forest_map.zones()
        }
        self.range = range_m[1]
        half = math.radians(bearing_max_deg)
        distances = np.arange(range_m[0], range_m[1] + 1e-9, self.map.cell_m / 2)
        self.rays = [(b, distances) for b in np.linspace(-half, half, 21)]

    def _visible_cells(self, x, y, yaw):
        """Cells inside the view from a pose; a solid hides what is behind it."""
        for b, distances in self.rays:
            c, s = math.cos(yaw + b), math.sin(yaw + b)
            for r in distances:
                cell = self.map.cell(x + r * c, y + r * s)
                if self.solid[cell]:
                    break
                yield cell

    def observe(self, x, y, yaw):
        for cell in self._visible_cells(x, y, yaw):
            self.seen[cell] = True

    def seen_fraction(self, x, y, yaw):
        """How much of the view from this pose is known already (1.0 if there is nothing to see)."""
        n = s = 0
        for cell in self._visible_cells(x, y, yaw):
            if self.reachable[cell]:
                n += 1
                s += bool(self.seen[cell])
        return s / n if n else 1.0

    def seen_all_around(self, xy, threshold):
        return min(self.seen_ahead(xy, 0.0, HEADINGS, 2.0 * math.pi / HEADINGS)) >= threshold

    def seen_ahead(self, xy, yaw, looks, step):
        """Seen fraction of a series of looks: the first at `yaw`, each next one turned by `step`."""
        angles = (yaw + k * step for k in range(looks))
        return [self.seen_fraction(float(xy[0]), float(xy[1]), math.atan2(math.sin(a), math.cos(a))) for a in angles]

    def gain(self, xy):
        """Area in m2 that a full turn at this place could add, not counting what solids hide."""
        X, Y = np.meshgrid(self.map.centres, self.map.centres)
        disc = (X - xy[0]) ** 2 + (Y - xy[1]) ** 2 <= self.range**2
        return float((disc & self.reachable & ~self.seen).sum() * self.map.cell_m**2)

    def stats(self):
        known = self.seen & self.reachable
        area = self.map.cell_m**2
        return dict(
            reachable_area_m2=round(float(self.reachable.sum() * area), 1),
            seen_area_m2=round(float(known.sum() * area), 1),
            seen_fraction=round(float(known.sum() / max(self.reachable.sum(), 1)), 4),
            zones={k: round(float((self.seen & m).sum() / max(m.sum(), 1)), 3) for k, m in self.zones.items()},
        )
