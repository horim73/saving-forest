"""The two depth cameras of the robot and the geometry between pixels, trunk and world.

Camera frames are optical frames: x right, y down, z forward. Both cameras sit at the same point under the robot's nose: one looks
ahead to find cans, the other looks steeply down at the ground in front of the feet, where a can lies when it is grasped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LINK_FROM_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # link frame: x forward, z up


def quat_to_R(q_wxyz) -> np.ndarray:
    w, x, y, z = np.asarray(q_wxyz, dtype=float) / np.linalg.norm(q_wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def make_T(R, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole camera. The centre of the pixel in column c, row r is at (c + 0.5, r + 0.5)."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_vfov(cls, width: int, height: int, vfov_deg: float) -> Intrinsics:
        f = (height / 2.0) / np.tan(np.radians(vfov_deg) / 2.0)
        return cls(width, height, float(f), float(f), width / 2.0, height / 2.0)

    @property
    def vfov_deg(self) -> float:
        return float(np.degrees(2 * np.arctan(self.height / 2.0 / self.fy)))

    def as_tuple(self):
        return self.width, self.height, self.fx, self.fy, self.cx, self.cy

    def backproject(self, u, v, z) -> np.ndarray:
        u, v, z = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float), np.asarray(z, float))
        return np.stack([(u - self.cx) / self.fx * z, (v - self.cy) / self.fy * z, z], axis=-1)

    def pixel_centres(self):
        return np.meshgrid(np.arange(self.width) + 0.5, np.arange(self.height) + 0.5)


@dataclass(frozen=True)
class CameraMount:
    name: str
    T_trunk_optical: np.ndarray
    intrinsics: Intrinsics


def depth_to_world(intr: Intrinsics, T_world_optical, depth, mask=None) -> np.ndarray:
    """World points of a depth image (all pixels, or only those in `mask`)."""
    u, v = intr.pixel_centres()
    if mask is not None:
        u, v, depth = u[mask], v[mask], np.asarray(depth)[mask]
    pts = np.asarray(intr.backproject(u, v, depth), dtype=float)
    return pts @ T_world_optical[:3, :3].T + T_world_optical[:3, 3]


MOUNT_POINT = np.array([0.38, -0.005, 0.04])  # trunk frame, metres
DOWN_CAMERA_QUAT = np.array([0.887, 0.0, 0.462, 0.0])  # orientation of the camera link in BinWalker's robot model
SEARCH_PITCH_DEG = 20.0

SEARCH_CAMERA = CameraMount(
    "search",
    make_T(rot_y(np.radians(SEARCH_PITCH_DEG)) @ LINK_FROM_OPTICAL, MOUNT_POINT),
    Intrinsics.from_vfov(640, 480, 42.0),
)
DOWN_CAMERA = CameraMount(
    "down",
    make_T(quat_to_R(DOWN_CAMERA_QUAT) @ LINK_FROM_OPTICAL, MOUNT_POINT),
    Intrinsics.from_vfov(640, 480, 45.0),
)
