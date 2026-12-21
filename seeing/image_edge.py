"""Ignore a can that is cut off by the edge of the image: half a can gives a wrong centre and a wrong axis."""

from __future__ import annotations

import numpy as np

from seeing.can_shape import LENGTH_M, RADIUS_M

_RING = [(np.cos(a), np.sin(a)) for a in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)]


def outline_px(xyz, axis, T_world_optical, intr):
    """Pixels of both end rings of a can, or None if part of it is behind the camera."""
    a = np.asarray(axis, float)
    a = a / max(np.linalg.norm(a), 1e-12)
    ref = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(a, ref)
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    c = np.asarray(xyz, float)
    P = np.array([c + s * LENGTH_M / 2 * a + RADIUS_M * (cu * u + sv * v) for s in (-1.0, 1.0) for cu, sv in _RING])
    Q = (np.linalg.inv(np.asarray(T_world_optical, float)) @ np.c_[P, np.ones(len(P))].T).T
    if np.any(Q[:, 2] <= 1e-6):
        return None
    return np.c_[intr.fx * Q[:, 0] / Q[:, 2] + intr.cx, intr.fy * Q[:, 1] / Q[:, 2] + intr.cy]


def edge_gap_px(outline, intr) -> float:
    """Distance from the outline to the nearest image edge; negative when the outline leaves the image."""
    lo, hi = outline.min(0), outline.max(0)
    return float(min(lo[0], lo[1], float(intr.width) - 1.0 - hi[0], float(intr.height) - 1.0 - hi[1]))


def whole_cans(detections, frames, mounts, margin_px):
    """Drop the cans whose outline reaches the edge of the camera image they were seen in."""
    intrinsics = {m.name: m.intrinsics for m in mounts}
    keep = []
    for x in detections:
        frame = frames.get(x.camera)
        if x.class_guess == "can" and frame is not None:
            px = outline_px(x.world_xyz, x.axis, frame.T_world_optical, intrinsics[x.camera])
            if px is None or edge_gap_px(px, intrinsics[x.camera]) < margin_px:
                continue
        keep.append(x)
    return keep
