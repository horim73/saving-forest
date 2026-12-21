"""Where the parts of the robot sit in the state of the simulation, and a few readings that many modules need."""

import json
import math

import mujoco
import numpy as np

from robot.paths import BIN

BASE_POS, BASE_QUAT = slice(0, 3), slice(3, 7)  # of qpos: trunk position and orientation (w, x, y, z)
LEGS, ARM, JAW, BIN_Q = slice(7, 19), slice(19, 25), 25, 26  # of qpos
LEGS_V, ARM_V, JAW_V, BIN_V = slice(6, 18), slice(18, 24), 24, 25  # of qvel; the first six are the trunk
LEG_MOTORS, ARM_MOTORS, JAW_MOTOR, BIN_MOTOR = slice(0, 12), slice(12, 18), 18, 19  # of ctrl
FEET = ("FL", "FR", "RL", "RR")
JAW_KP = 5.0  # N m / rad, the spring constant of the gripper motor; its damping is 1 N m s / rad

BIN_CFG = json.loads(BIN.read_text())


def rotation(quat):
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, np.asarray(quat, float))
    return mat.reshape(3, 3)


def projected_gravity(quat):
    """Direction of gravity in the frame of the trunk, as an inertial sensor on the robot would measure it."""
    q = np.asarray(quat, dtype=np.float64)
    w, v = q[0], q[1:]
    g = np.array([0.0, 0.0, -1.0])
    return g * (2 * w * w - 1) - 2 * w * np.cross(v, g) + 2 * v * np.dot(v, g)


def yaw_of(quat):
    R = rotation(quat)
    return math.atan2(R[1, 0], R[0, 0])


def trunk_pose(d):
    """(x, y, heading) of the trunk."""
    return float(d.qpos[0]), float(d.qpos[1]), yaw_of(d.qpos[BASE_QUAT])


def tilt_deg(R):
    """Angle between the trunk and the vertical."""
    return math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))


def hold_bin(m, d, angle=0.0):
    """Command the bin angle."""
    lo, hi = m.actuator_ctrlrange[BIN_MOTOR]
    d.ctrl[BIN_MOTOR] = min(hi, max(lo, float(angle)))


def free_joint(m, body):
    """First index of a free body in qpos and in qvel."""
    j = m.body_jntadr[m.body(body).id]
    return int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])


def hinge_limits(m):
    """(index in qpos, lowest, highest) of every limited joint."""
    hinge = mujoco.mjtJoint.mjJNT_HINGE
    return [(int(m.jnt_qposadr[j]), *m.jnt_range[j]) for j in range(m.njnt) if m.jnt_limited[j] and m.jnt_type[j] == hinge]


def beyond_limits(d, limits):
    """How far the worst joint is outside its range (0 if none is)."""
    return max((max(lo - d.qpos[q], d.qpos[q] - hi, 0.0) for q, lo, hi in limits), default=0.0)
