"""Seeded, vectorised gradient (Perlin) noise and fBm."""

from __future__ import annotations

import numpy as np


def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


class Perlin2D:
    """Classic 2D gradient noise with a seeded permutation; output roughly in [-1, 1]."""

    def __init__(self, seed: int):
        rng = np.random.default_rng(seed)
        p = rng.permutation(256)
        self.perm = np.concatenate([p, p]).astype(np.int64)
        ang = rng.uniform(0.0, 2.0 * np.pi, 256)
        self.grad = np.stack([np.cos(ang), np.sin(ang)], axis=-1)

    def __call__(self, x, y) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        x0 = np.floor(x)
        y0 = np.floor(y)
        fx = x - x0
        fy = y - y0
        xi = x0.astype(np.int64) & 255
        yi = y0.astype(np.int64) & 255
        xi1 = (xi + 1) & 255
        yi1 = (yi + 1) & 255

        def dot(ix, iy, dx, dy):
            g = self.grad[self.perm[self.perm[ix] + iy] & 255]
            return g[..., 0] * dx + g[..., 1] * dy

        n00 = dot(xi, yi, fx, fy)
        n10 = dot(xi1, yi, fx - 1.0, fy)
        n01 = dot(xi, yi1, fx, fy - 1.0)
        n11 = dot(xi1, yi1, fx - 1.0, fy - 1.0)
        u = _fade(fx)
        v = _fade(fy)
        val = (n00 * (1 - u) + n10 * u) * (1 - v) + (n01 * (1 - u) + n11 * u) * v
        return val * 1.41421356


def fbm(x, y, seed: int, octaves: int = 4, gain: float = 0.5, lacunarity: float = 2.0) -> np.ndarray:
    """Fractal sum of rotated Perlin octaves, normalised so the amplitude sum is 1."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rng = np.random.default_rng(seed)
    total = np.zeros(np.broadcast(x, y).shape)
    amp, freq, norm = 1.0, 1.0, 0.0
    for k in range(octaves):
        theta = rng.uniform(0, 2 * np.pi)
        ox, oy = rng.uniform(-1000, 1000, 2)
        c, s = np.cos(theta), np.sin(theta)
        xr = (c * x - s * y) * freq + ox
        yr = (s * x + c * y) * freq + oy
        total += amp * Perlin2D(seed * 101 + k)(xr, yr)
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / norm


def noise1d(t, seed: int) -> np.ndarray:
    """Smooth 1D noise in roughly [-1, 1] (a slice through 2D Perlin noise)."""
    t = np.asarray(t, dtype=np.float64)
    return Perlin2D(seed)(t, np.full_like(t, 0.37))
