"""Deterministic random generators: PCG64 seeded from sha256 of a tag tuple."""

from __future__ import annotations

import hashlib

import numpy as np


def seed_from(*parts) -> int:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:16], "little")


def make_rng(*parts) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(seed_from(*parts)))


def u(rng: np.random.Generator, lohi) -> float:
    lo, hi = lohi
    return float(lo + (hi - lo) * rng.random())
