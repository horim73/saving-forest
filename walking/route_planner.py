"""Shortest-path planning on a 25 cm grid of the forest.

A cell is blocked when a solid is closer than the robot is wide, when the ground is too steep, or at the edge of the world. The
cheapest path prefers flat ground and the hiking trails. The path is then straightened into a few long legs.
"""

from __future__ import annotations

import heapq
import math

import numpy as np


def _distance(X, Y, s):
    """Distance from grid points to a line segment x1, y1, x2, y2."""
    x1, y1, x2, y2 = s[:4]
    dx, dy = x2 - x1, y2 - y1
    L2 = dx * dx + dy * dy
    if L2 < 1e-12:
        return np.hypot(X - x1, Y - y1)
    t = np.clip(((X - x1) * dx + (Y - y1) * dy) / L2, 0, 1)
    return np.hypot(X - (x1 + t * dx), Y - (y1 + t * dy))


class RouteMap:
    HALF = 50.0  # the world is 100 m x 100 m

    def __init__(
        self, slope_deg, segments, trails, max_slope_deg, body_radius_m, soft_slope_deg=5.0, trail_factor=0.75, cell_m=0.25
    ):
        self.cell_m, self.soft_slope = cell_m, soft_slope_deg
        n = self.n = int(round(2 * self.HALF / cell_m))
        self.centres = -self.HALF + cell_m * (np.arange(n) + 0.5)
        X, Y = self.X, self.Y = np.meshgrid(self.centres, self.centres)  # row = y, column = x
        self.slope = slope_deg(X, Y)
        self.clear = np.full((n, n), np.inf)  # distance to the nearest solid, exact near solids
        for s in segments:
            w = self._window(s, s[4] + body_radius_m + cell_m)
            if w:
                self.clear[w] = np.minimum(self.clear[w], _distance(X[w], Y[w], s) - s[4])
        edge = (np.abs(X) > 49.0) | (np.abs(Y) > 49.0)
        self.blocked = (self.clear < body_radius_m) | (self.slope > max_slope_deg) | edge
        on_trail = np.zeros((n, n), bool)
        for points, width in trails:
            for p, q in zip(points[:-1], points[1:]):
                s = [p[0], p[1], q[0], q[1]]
                w = self._window(s, 0.5 * width)
                if w:
                    on_trail[w] |= _distance(X[w], Y[w], s) <= 0.5 * width
        penalty = 1.0 + np.clip((self.slope - soft_slope_deg) / 3.0, 0, None) ** 2
        self.cost = penalty * np.where(on_trail, trail_factor, 1.0)

    def _window(self, s, r):
        """Slices of the grid around a segment, or None if it lies outside."""
        lo = lambda v: max(0, int((v - r + self.HALF) / self.cell_m))  # noqa: E731
        hi = lambda v: min(self.n, int((v + r + self.HALF) / self.cell_m) + 1)  # noqa: E731
        j0, j1 = lo(min(s[0], s[2])), hi(max(s[0], s[2]))
        i0, i1 = lo(min(s[1], s[3])), hi(max(s[1], s[3]))
        return (slice(i0, i1), slice(j0, j1)) if j0 < j1 and i0 < i1 else None

    def cell(self, x, y):
        i = int(np.clip((y + self.HALF) / self.cell_m, 0, self.n - 1))
        return i, int(np.clip((x + self.HALF) / self.cell_m, 0, self.n - 1))

    def xy(self, i, j):
        return float(self.centres[j]), float(self.centres[i])

    def nearest_free(self, x, y, rmax=3.0, blocked=None):
        blocked = self.blocked if blocked is None else blocked
        i, j = self.cell(x, y)
        if not blocked[i, j]:
            return i, j
        k = int(rmax / self.cell_m)
        best = None
        for di in range(-k, k + 1):
            for dj in range(-k, k + 1):
                a, b = i + di, j + dj
                if 0 <= a < self.n and 0 <= b < self.n and not blocked[a, b]:
                    d = di * di + dj * dj
                    if best is None or d < best[0]:
                        best = (d, a, b)
        return None if best is None else best[1:]

    def _astar(self, a, b, blocked):
        start, goal = self.nearest_free(*a, blocked=blocked), self.nearest_free(*b, blocked=blocked)
        if start is None or goal is None:
            return None
        n, cost, diag = self.n, self.cost, math.sqrt(2)
        steps = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1), (-1, -1, diag), (-1, 1, diag), (1, -1, diag), (1, 1, diag)]
        cheapest = float(cost.min())

        def bound(c):
            return cheapest * math.hypot(c[0] - goal[0], c[1] - goal[1])

        reached, parent, done = {start: 0.0}, {}, set()
        queue = [(bound(start), start)]
        while queue:
            _, c = heapq.heappop(queue)
            if c in done:
                continue
            if c == goal:
                break
            done.add(c)
            for di, dj, length in steps:
                i, j = c[0] + di, c[1] + dj
                if not (0 <= i < n and 0 <= j < n) or blocked[i, j]:
                    continue
                if di and dj and (blocked[c[0] + di, c[1]] or blocked[c[0], c[1] + dj]):
                    continue  # no cutting of blocked corners
                g = reached[c] + length * 0.5 * (cost[c] + cost[i, j])
                if g < reached.get((i, j), 1e18):
                    reached[(i, j)] = g
                    parent[(i, j)] = c
                    heapq.heappush(queue, (g + bound((i, j)), (i, j)))
        if goal not in reached:
            return None
        path = [goal]
        while path[-1] != start:
            path.append(parent[path[-1]])
        return path[::-1]

    def _straight(self, a, b, blocked):
        """True if the straight line between two cells is free and not too steep."""
        k = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2) + 1
        for t in np.linspace(0, 1, k + 1):
            i, j = int(round(a[0] + t * (b[0] - a[0]))), int(round(a[1] + t * (b[1] - a[1])))
            if blocked[i, j] or self.slope[i, j] > self.soft_slope + 2.0:
                return False
        return True

    def route(self, a, b, max_leg_m, extra_blocked=None):
        """-> dict(ok, points, length_m). Points run from a to b in legs of at most max_leg_m."""
        blocked = self.blocked if extra_blocked is None else self.blocked | extra_blocked
        cells = self._astar(a, b, blocked)
        if cells is None:
            return dict(ok=False)
        keep, k = [cells[0]], 0
        while k < len(cells) - 1:
            m = len(cells) - 1
            while m > k + 1:
                leg = math.hypot(cells[m][0] - cells[k][0], cells[m][1] - cells[k][1]) * self.cell_m
                if leg <= max_leg_m and self._straight(cells[k], cells[m], blocked):
                    break
                m -= 1
            keep.append(cells[m])
            k = m
        P = np.array([self.xy(*c) for c in keep])
        P[0], P[-1] = a, b
        length = float(np.sum(np.hypot(*np.diff(P, axis=0).T)))
        return dict(ok=True, points=P.round(3).tolist(), length_m=round(length, 2))
