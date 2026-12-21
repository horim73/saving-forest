"""MuJoCo hfield export (no mujoco import needed to write files).

MuJoCo facts verified by probe (mujoco 4.0.1):
  * custom binary hfield = int32 nrow, int32 ncol, float32 data[nrow*ncol], row-major
  * row 0 is y = -size[1] (south), column 0 is x = -size[0] (west)  -> identical to H[i, j]
  * file data is re-normalised to [0, 1] on load; surface z = geom_z + data * size[2]
  * each cell is split along the SW->NE diagonal
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def normalized_hfield(H: np.ndarray) -> tuple[np.ndarray, float, float]:
    H = np.asarray(H, dtype=np.float64)
    zmin = float(H.min())
    rng = float(H.max() - zmin)
    return ((H - zmin) / rng).astype(np.float32), zmin, rng


def write_hfield_bin(H: np.ndarray, path: Path) -> dict:
    data, zmin, rng = normalized_hfield(H)
    nrow, ncol = data.shape
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        np.array([nrow, ncol], dtype=np.int32).tofile(fh)
        np.ascontiguousarray(data).tofile(fh)
    return {"file": path.name, "nrow": nrow, "ncol": ncol, "z_min": zmin, "elevation_range": rng}


def read_hfield_bin(path: Path) -> np.ndarray:
    with open(path, "rb") as fh:
        nrow, ncol = np.fromfile(fh, dtype=np.int32, count=2)
        data = np.fromfile(fh, dtype=np.float32, count=int(nrow) * int(ncol))
    return data.reshape(int(nrow), int(ncol))


def hfield_size(half_x: float, half_y: float, elevation_range: float, base_thickness: float) -> list[float]:
    return [half_x, half_y, elevation_range, base_thickness]
