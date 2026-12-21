"""Shared trunk surface model: axis radius x root-flare lobes.

Stage A (colliders) and Stage B (Blender mesher) both call surface_radius(), so the collider fit
describes exactly the surface that Blender builds.
"""

from __future__ import annotations

import numpy as np


def flare_factor(z, theta, flare: dict, phase: float) -> np.ndarray:
    """Multiplicative radius factor >= 1 near the ground; 1 high up. z in meters above z=0."""
    z = np.maximum(np.asarray(z, dtype=float), 0.0)
    base = flare["amp"] * np.exp(-z / flare["height_m"])
    lobes = 1.0 + flare["lobe_amp"] * np.cos(flare["lobes"] * np.asarray(theta, dtype=float) + phase)
    return 1.0 + base * lobes


def surface_radius(r_axis, z, theta, flare: dict, phase: float) -> np.ndarray:
    return np.asarray(r_axis, dtype=float) * flare_factor(z, theta, flare, phase)


def max_flare_factor(flare: dict) -> float:
    return 1.0 + flare["amp"] * (1.0 + flare["lobe_amp"])
