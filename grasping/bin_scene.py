"""Distances between the arm, the held can, the bin and the cans already in it, for planned arm positions."""

import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from grasping.kinematics import CAN_HALF_LENGTH, CAN_RADIUS, JAW_OPEN, ArmKinematics, can_height
from robot.bin import INTERIOR
from robot.state import ARM, BIN_Q, JAW, free_joint, rotation

# Smallest distances allowed while a can is carried, m.
ARM_BIN, GRIP_BIN, ARM_BODY, CAN_BIN, CAN_BODY = 0.015, 0.015, 0.010, 0.020, 0.010
LANDING_MARGIN = 0.010  # between a can on the bin floor and the walls
STORED_CLEAR, LANDING_CLEAR = 0.010, 0.004  # between a new can and the stored ones: on the way, and once it lies
JAW_STEP = 0.005


class BinScene:
    def __init__(self, model, data, can, stored, held, jaw):
        """`held` is the pose of the can relative to the pinch point: (position, orientation)."""
        self.m, self.arm = model, ArmKinematics(model)
        self.d = self.arm.d
        self.qpos, self.jaw = data.qpos.copy(), float(jaw)
        self.qpos[BIN_Q] = 0.0
        self.held = held
        self.address = free_joint(model, can)[0]
        self.trunk_pos, self.trunk_R = self.qpos[:3].copy(), rotation(self.qpos[3:7])
        solid = [g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]
        body = {g: model.body(model.geom_bodyid[g]).name for g in solid}
        self.bin = [g for g in solid if body[g] == "bin_col" and model.geom(g).name.startswith("bin_col")]
        self.grip = [g for g in solid if body[g] in ("link06", "gripperMover")]
        self.arm_parts = [g for g in solid if body[g].startswith("link0") and body[g] != "link06"]
        self.arm_moving = [g for g in self.arm_parts if body[g] != "link00"]
        self.legs = [g for g in solid if body[g].split("_")[-1] in ("hip", "thigh", "calf")]
        self.trunk = [g for g in solid if body[g] == "trunk"]
        self.can = model.geom(can + "_geom").id
        stored_bodies = {model.body(n).id for n in stored}
        self.stored = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in stored_bodies]
        self.stored_cans = [self._centre_line(data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3)) for g in self.stored]

    # ---- places and distances -------------------------------------------------------------------------------------------
    def can_pose(self, q):
        """Centre and orientation of the held can when the arm is at q."""
        p, R = self.arm.pinch(self.qpos, q, self.jaw)
        return p + R @ self.held[0], R @ self.held[1]

    def set(self, q, jaw, can=None):
        """Put arm, jaw and can into the scratch scene; without a can pose the can is taken out of the way."""
        d, a = self.d, self.address
        d.qpos[:] = self.qpos
        d.qpos[ARM], d.qpos[JAW] = q, jaw
        d.qpos[a : a + 7] = [0, 0, -10, 1, 0, 0, 0]
        if can is not None:
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, np.asarray(can[1], float).ravel())
            d.qpos[a : a + 7] = [*can[0], *quat]
        mujoco.mj_kinematics(self.m, d)

    def distance(self, A, B, far=0.2):
        unused = np.zeros(6)
        return min((mujoco.mj_geomDistance(self.m, self.d, a, b, far, unused) for a in A for b in B), default=far)

    def clear_with_can(self, q):
        self.set(q, self.jaw, self.can_pose(q))
        body = self.trunk + self.legs
        return (
            self.distance(self.arm_parts, self.bin) >= ARM_BIN
            and self.distance(self.grip, self.bin) >= GRIP_BIN
            and self.distance(self.arm_moving + self.grip, body) >= ARM_BODY
            and self.distance([self.can], self.bin) >= CAN_BIN
            and self.distance([self.can], self.arm_parts + body) >= CAN_BODY
        )

    def way_clear(self, qa, qb, step=0.01):
        qa, qb = np.asarray(qa, float), np.asarray(qb, float)
        n = max(11, int(np.max(np.abs(qb - qa)) / step) + 1)
        return all(self.clear_with_can(qa + s * (qb - qa)) for s in np.linspace(0, 1, n))

    def ways_clear(self, points):
        return all(self.way_clear(a, b, step=0.004) for a, b in zip(points[:-1], points[1:]))

    def can_open(self, q):
        """Can the jaw open here without touching the bin?"""
        for jaw in np.linspace(self.jaw, JAW_OPEN, 9):
            self.set(q, jaw)
            if min(self.distance(self.grip, self.bin), self.distance(self.arm_parts, self.bin)) < GRIP_BIN:
                return False
        return True

    def can_open_beside_stored(self, q):
        n = max(2, int(np.ceil(abs(JAW_OPEN - self.jaw) / JAW_STEP)) + 1)
        for jaw in np.linspace(self.jaw, JAW_OPEN, n):
            self.set(q, jaw)
            if self.distance(self.grip, self.stored, 0.05) < STORED_CLEAR:
                return False
        return True

    def fall(self, q):
        """Let the can drop straight down from here. Returns (lands freely inside the bin, height of the drop)."""
        p, R = self.can_pose(q)
        floor = (self.trunk_pos + self.trunk_R @ np.array([0, 0, INTERIOR["z"][0]]))[2]
        heights = np.linspace(p[2], floor + can_height(R[2, 2]) + 0.002, 60)
        drop = float(p[2] - heights[-1])
        for z in heights:
            self.set(q, JAW_OPEN, (np.array([p[0], p[1], z]), R))
            still_touching = -0.001 if p[2] - z < 0.005 else 0.0
            if self.distance([self.can], self.grip + self.arm_parts) < still_touching:
                return False, drop
            if self.distance([self.can], self.bin) <= 0.0:
                return False, drop
        at = self.trunk_R.T @ (np.array([p[0], p[1], floor]) - self.trunk_pos)
        axis = self.trunk_R.T @ R[:, 2]
        half = CAN_HALF_LENGTH * np.abs(axis) + CAN_RADIUS * np.sqrt(np.maximum(0, 1 - axis * axis))
        x, y = INTERIOR["x"], INTERIOR["y"]
        margin = min(at[0] - half[0] - x[0], x[1] - at[0] - half[0], at[1] - half[1] - y[0], y[1] - at[1] - half[1])
        return margin >= LANDING_MARGIN, drop

    # ---- cans already in the bin ----------------------------------------------------------------------------------------
    @staticmethod
    def _centre_line(p, R):
        axis = R[:, 2] / np.linalg.norm(R[:, 2])
        return p - CAN_HALF_LENGTH * axis, p + CAN_HALF_LENGTH * axis

    def gap_to_stored(self, p, R):
        a, b = self._centre_line(np.asarray(p, float), np.asarray(R, float))
        return min((segment_distance(a, b, *line) - 2 * CAN_RADIUS for line in self.stored_cans), default=1.0)

    # ---- the grip -------------------------------------------------------------------------------------------------------
    def press_against_pad(self, q, overlap=0.0005, most=0.002):
        """The camera's estimate may leave the can a little off or inside the fixed pad. Shift it along the direction of
        contact until it presses into the pad by a fixed small amount; larger corrections are not believed."""
        first, turn = np.asarray(self.held[0], float).copy(), self.held[1]
        R = self.arm.pinch(self.qpos, q, self.jaw)[1]
        pads = [g for g in self.grip if self.m.body(self.m.geom_bodyid[g]).name == "link06"]

        def gap(p):
            self.held = (p, turn)
            self.set(q, self.jaw, self.can_pose(q))
            best = (1.0, None)
            for g in pads:
                line = np.zeros(6)
                v = float(mujoco.mj_geomDistance(self.m, self.d, self.can, g, 0.05, line))
                if v < best[0]:
                    best = (v, line)
            return best

        p = first.copy()
        g, line = gap(p)
        for _ in range(4):
            if line is None or abs(g + overlap) <= 2e-6:
                break
            n = line[:3] - line[3:]
            length = float(np.linalg.norm(n))
            if length < 1e-9:
                break
            step = R.T @ (n / length) * (-overlap - g)
            p = min((p + step, p - step), key=lambda x: abs(gap(x)[0] + overlap))
            g, line = gap(p)
        good = line is not None and abs(g + overlap) <= 2e-5 and np.linalg.norm(p - first) <= most
        self.held = (p if good else first, turn)

    def turning(self, qa, qb, profile, n):
        """Integral of the squared turning speed of the gripper along a motion of one second: a measure of how much the can
        creeps in the pads."""
        turns = [self.arm.pinch(self.qpos, qa + profile(t) * (qb - qa), self.jaw)[1] for t in np.linspace(0, 1, n + 1)]
        steps = (Rotation.from_matrix(b @ a.T).magnitude() for a, b in zip(turns[:-1], turns[1:]))
        return float(sum((angle * n) ** 2 / n for angle in steps))


def segment_distance(p1, q1, p2, q2):
    """Shortest distance between two line segments."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    c, b = d1 @ r, d1 @ d2
    det = a * e - b * b
    s = np.clip((b * f - c * e) / det, 0.0, 1.0) if det > 1e-12 else 0.0
    t = (b * s + f) / e
    if t < 0.0:
        t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
    elif t > 1.0:
        t, s = 1.0, np.clip((b - c) / a, 0.0, 1.0)
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


def yaw_axis(yaw_deg):
    y = math.radians(yaw_deg)
    return np.array([math.cos(y), math.sin(y), 0.0])
