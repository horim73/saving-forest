"""Deterministic file output helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def _clean(obj, ndigits: int = 6):
    if isinstance(obj, dict):
        return {str(k): _clean(v, ndigits) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_clean(v, ndigits) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist(), ndigits)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not np.isfinite(v):
            return None
        return round(v, ndigits)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def dump_json(obj, path: Path, ndigits: int = 6) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj, ndigits), indent=2, sort_keys=True) + "\n")
    return path


def save_npy(arr: np.ndarray, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr, allow_pickle=False)
    return path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def heightfield_hash(H: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(H, dtype=np.float32).tobytes()).hexdigest()[:16]
