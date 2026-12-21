"""Small vector helpers (numpy only)."""

from __future__ import annotations

import math

import numpy as np

UP = np.array([0.0, 0.0, 1.0])


def norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


def perp(t: np.ndarray) -> np.ndarray:
    """A unit vector perpendicular to t, preferring the horizontal one."""
    a = np.cross(t, UP)
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(t, np.array([1.0, 0.0, 0.0]))
    return norm(a)


def rotate(v: np.ndarray, axis: np.ndarray, ang: float) -> np.ndarray:
    """Rodrigues rotation of v about unit axis by ang radians."""
    c, s = math.cos(ang), math.sin(ang)
    return v * c + np.cross(axis, v) * s + axis * float(np.dot(axis, v)) * (1.0 - c)


def smoothstep(x, lo, hi):
    t = np.clip((np.asarray(x, dtype=float) - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)
