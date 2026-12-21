"""Tests about the bin and the station: is a can inside, is it lying still, is the robot docked."""

import math

import numpy as np

from robot.state import BIN_CFG, BIN_Q, rotation

INTERIOR = BIN_CFG["interior_trunk_m"]


def in_bin(p, trunk_pos, trunk_R, bin_angle):
    """Is a can centre inside the bin? The point is turned back by the tilt of the bin first."""
    q = np.asarray(trunk_R).T @ (np.asarray(p, float) - np.asarray(trunk_pos, float))
    H = np.array(BIN_CFG["hinge"]["pos_trunk_m"])
    d = q - H
    c, s = math.cos(bin_angle), math.sin(bin_angle)
    u = H + np.array([d[0], c * d[1] - s * d[2], s * d[1] + c * d[2]])
    x, y, z = INTERIOR["x"], INTERIOR["y"], INTERIOR["z"]
    return bool(x[0] <= u[0] <= x[1] and y[0] <= u[1] <= y[1] and z[0] <= u[2] <= z[1] + 0.12)


def can_in_bin(d, address, trunk_R=None):
    R = rotation(d.qpos[3:7]) if trunk_R is None else trunk_R
    return in_bin(d.qpos[address : address + 3], d.qpos[:3], R, float(d.qpos[BIN_Q]))


def in_station(p, centre_xy, yaw, floor_z=0.0):
    """Is a can centre inside the station (heights relative to the ground under it)?"""
    st, r = BIN_CFG["station"], BIN_CFG["can"]["radius_m"]
    c, s = math.cos(yaw), math.sin(yaw)
    ex, ey = p[0] - centre_xy[0], p[1] - centre_xy[1]
    lx, ly = c * ex + s * ey, -s * ex + c * ey
    inside = abs(lx) <= st["opening_x_m"] / 2 - r and abs(ly) <= st["opening_y_m"] / 2 - r
    return bool(inside and st["floor_z_m"] <= p[2] - floor_z <= st["rim_z_m"])


def dock_error(pose, dock):
    """(forward, left, angle) of the robot relative to a dock."""
    c, s = math.cos(dock[2]), math.sin(dock[2])
    ex, ey = pose[0] - dock[0], pose[1] - dock[1]
    return c * ex + s * ey, -s * ex + c * ey, (pose[2] - dock[2] + math.pi) % (2 * math.pi) - math.pi


def is_docked(error):
    tol = BIN_CFG["dock_tolerance"]
    x, y, yaw = error
    return bool(abs(x) <= tol["x_m"] and -tol["y_farther_m"] <= y <= tol["y_closer_m"] and abs(yaw) <= tol["yaw_rad"])


class RestWatch:
    """Speed of a can measured over a window: a single reading would catch every small vibration."""

    def __init__(self):
        self.window_s = BIN_CFG["settle"]["window_s"]
        self.samples = []

    def add(self, d, address, trunk_R=None):
        """Take a reading: relative to the trunk if its orientation is given, else relative to the ground."""
        q = d.qpos
        p, R = q[address : address + 3].copy(), rotation(q[address + 3 : address + 7])
        if trunk_R is not None:
            p, R = trunk_R.T @ (p - q[:3]), trunk_R.T @ R
        self.samples.append((float(d.time), p, R))
        while len(self.samples) > 2 and self.samples[-1][0] - self.samples[1][0] >= self.window_s - 1e-9:
            self.samples.pop(0)

    def speeds(self):
        """(m/s, rad/s), or None before one window has passed."""
        if len(self.samples) < 2 or self.samples[-1][0] - self.samples[0][0] < self.window_s - 1e-9:
            return None
        t1, p1, R1 = self.samples[-1]
        t0, p0, R0 = max((s for s in self.samples if t1 - s[0] >= self.window_s - 1e-9), key=lambda s: s[0])
        turned = math.acos(max(-1.0, min(1.0, (float(np.trace(R0.T @ R1)) - 1.0) / 2.0)))
        return float(np.linalg.norm(p1 - p0)) / (t1 - t0), turned / (t1 - t0)

    def at_rest(self):
        v = self.speeds()
        limit = BIN_CFG["settle"]
        return v is not None and v[0] <= limit["lin_m_s"] and v[1] <= limit["ang_rad_s"]
