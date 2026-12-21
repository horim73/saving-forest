"""Where the gripper is for given joint angles, and which joint angles bring it to a wanted place."""

from dataclasses import dataclass
from functools import lru_cache

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from robot.state import ARM, JAW

# The pinch point: where the middle of a can should sit between the two pads, in the frame of the last arm link.
PINCH_POINT = np.array([0.19624066505906643, 0.0002745047744899294, 0.022392860802112162])
JOINT_MARGIN = 0.02  # rad kept free at both ends of every joint
WRIST_TILT = np.radians(20.0)
CAN_RADIUS, CAN_HALF_LENGTH = 0.033, 0.0575
JAW_OPEN, JAW_REST = -1.3, -0.4


@lru_cache(maxsize=2)
def scratch(model):
    """A second state of the same scene, used only for "what if" questions; the simulation itself is never touched."""
    return mujoco.MjData(model)


@dataclass
class Solution:
    q: np.ndarray
    ok: bool


class ArmKinematics:
    def __init__(self, model, joint_margin=JOINT_MARGIN):
        self.m, self.d = model, scratch(model)
        self.link = model.body("link06").id
        joints = [model.joint(f"joint{i}").id for i in range(1, 7)]
        self.lo = model.jnt_range[joints, 0] + joint_margin
        self.hi = model.jnt_range[joints, 1] - joint_margin

    def pinch(self, robot_qpos, q, jaw=-0.97):
        """Pinch point and gripper orientation in the world."""
        self.d.qpos[:26] = np.asarray(robot_qpos)[:26]
        self.d.qpos[ARM] = q
        self.d.qpos[JAW] = jaw
        mujoco.mj_kinematics(self.m, self.d)
        R = self.d.xmat[self.link].reshape(3, 3).copy()
        return self.d.xpos[self.link] + R @ PINCH_POINT, R

    def solve(self, robot_qpos, xyz, R, start):
        """Joint angles that put the pinch point at `xyz` with orientation `R`, searched from `start`."""
        xyz, R = np.asarray(xyz, float), np.asarray(R, float)

        def error(q):
            p, r = self.pinch(robot_qpos, q)
            return np.r_[10 * (p - xyz), 0.3 * Rotation.from_matrix(R @ r.T).as_rotvec()]

        first = np.clip(start, self.lo + 1e-5, self.hi - 1e-5)
        q = least_squares(error, first, bounds=(self.lo, self.hi), max_nfev=160, xtol=1e-9, ftol=1e-9, gtol=1e-9).x
        p, r = self.pinch(robot_qpos, q)
        distance = float(np.linalg.norm(p - xyz))
        angle = float(np.degrees(Rotation.from_matrix(R @ r.T).magnitude()))
        inside = float(np.minimum(q - self.lo + 0.02, self.hi - q + 0.02).min()) >= 0.02 - 1e-8
        return Solution(q, distance <= 0.001 and angle <= 1.0 and inside)

    def slack(self, q):
        """Distance of the joint closest to its limit, rad."""
        return float(np.minimum(q - self.lo, self.hi - q).min())


def grip_orientation(can_axis, heading):
    """Orientation of the gripper for a lying can: fingers from above, tilted 20 degrees, pads across the can.

    The can has no front or back; its axis is taken in the direction the robot faces, so the wrist always turns the
    same way.
    """
    a = np.asarray(can_axis, float).copy()
    if a.shape != (3,) or not np.isfinite(a).all() or np.linalg.norm(a) < 1e-9:
        raise ValueError("invalid can axis")
    a /= np.linalg.norm(a)
    if abs(a[2]) > 0.25:
        raise ValueError("the can is not lying down")
    if a[0] * heading[0] + a[1] * heading[1] < 0:
        a = -a
    side = np.cross([0.0, 0.0, 1.0], a)
    side /= np.linalg.norm(side)
    x = -np.cos(WRIST_TILT) * np.array([0.0, 0.0, 1.0]) + np.sin(WRIST_TILT) * side
    x -= a * (x @ a)
    x /= np.linalg.norm(x)
    return np.column_stack((x, a, np.cross(x, a)))


def frame_along(axis):
    """Some right-handed frame whose third direction is `axis` (a can looks the same from all sides)."""
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    x = np.cross(np.eye(3)[np.argmin(abs(axis))], axis)
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(axis, x), axis))


def can_height(axis_z):
    """Half the vertical extent of a can whose axis has this vertical component."""
    return CAN_HALF_LENGTH * abs(axis_z) + CAN_RADIUS * np.sqrt(max(0, 1 - axis_z**2))


def ease(x):
    """Smooth step from 0 to 1 without a jump in speed or acceleration."""
    x = float(np.clip(x, 0, 1))
    return x * x * x * (10 + x * (-15 + 6 * x))


def ease_with_cruise(x, ends=0.2):
    """Smooth step that speeds up and slows down in the first and last part and moves evenly in between."""
    x = min(1.0, max(0.0, x))
    peak = 1.0 / (1.0 - ends)

    def ramp(u):
        return u**4 * (2.5 + u * (-3.0 + u))

    if x < ends:
        return peak * ends * ramp(x / ends)
    if x > 1.0 - ends:
        return 1.0 - peak * ends * ramp((1.0 - x) / ends)
    return peak * (ends / 2.0 + x - ends)
