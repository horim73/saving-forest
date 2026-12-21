"""The robot's memory of the cans it has seen: detections of one can, from many looks, end up in one entry."""

import math

import numpy as np

OBSTACLE = ("seen", "grasp_refused")  # a can that is still on the ground must be walked around


def axis_yaw(axes):
    """Mean direction of several can axes (an axis has no front, so opposite directions count as the same)."""
    A = np.asarray(axes, float)[:, :2]
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-9)
    _, V = np.linalg.eigh(A.T @ A)
    v = V[:, -1]
    return math.atan2(v[1], v[0])


class CanEstimate:
    """Position and direction of the one can the robot is walking up to, from its latest detections."""

    def __init__(self, need=3, spread_m=0.05, assoc_m=0.15):
        self.need, self.spread, self.assoc = need, spread_m, assoc_m
        self.obs = []

    def add(self, xyz, axis):
        p = np.asarray(xyz, float)
        if self.obs and np.linalg.norm(p[:2] - self.centre()[:2]) > self.assoc:
            return False
        self.obs.append((p, np.asarray(axis, float)))
        self.obs = self.obs[-5:]
        return True

    def centre(self):
        return np.median(np.array([o[0] for o in self.obs[-3:]]), axis=0)

    def ready(self):
        if len(self.obs) < self.need:
            return False
        P = np.array([o[0] for o in self.obs[-self.need :]])
        return bool(np.max(np.linalg.norm(P - P.mean(0), axis=1)) <= self.spread)

    def estimate(self):
        return self.centre(), axis_yaw([o[1] for o in self.obs[-self.need :]])


class CanMap:
    """Entries are dicts: id, xy (median), obs (last six detections), t (last seen), status.

    Status: seen | collected | grasp_refused (still there, but the arm could not take it) | absent (the spot was seen empty).
    """

    def __init__(self, assoc_m=0.20):
        self.assoc = assoc_m
        self.cans = []

    def add(self, t, xyz, axis):
        p = np.asarray(xyz, float)
        for c in self.cans:
            if np.linalg.norm(p[:2] - c["xy"]) <= self.assoc:
                c["obs"].append((p, np.asarray(axis, float)))
                c["obs"] = c["obs"][-6:]
                c["t"] = t
                c["xy"] = np.median(np.array([o[0][:2] for o in c["obs"]]), axis=0)
                return c
        c = dict(id=len(self.cans), xy=p[:2].copy(), obs=[(p, np.asarray(axis, float))], t=t, status="seen")
        self.cans.append(c)
        return c

    def get(self, can_id):
        return next((c for c in self.cans if int(c["id"]) == int(can_id)), None)

    def consistent(self, c, need=3, spread=0.05):
        """Confirmed: the last three detections agree to 5 cm."""
        if len(c["obs"]) < need:
            return False
        P = np.array([o[0] for o in c["obs"][-need:]])
        return bool(np.max(np.linalg.norm(P - P.mean(0), axis=1)) <= spread)

    def axis_yaw(self, c):
        return axis_yaw([o[1] for o in c["obs"][-3:]])

    def remove_near(self, xy, r=0.25):
        for c in self.cans:
            if c["status"] == "seen" and np.linalg.norm(c["xy"] - np.asarray(xy[:2])) <= r:
                c["status"] = "collected"

    def obstacles(self, exclude=None):
        return [c["xy"].tolist() for c in self.cans if c["status"] in OBSTACLE and c is not exclude]

    def summary(self):
        return [
            dict(id=c["id"], xy=[round(float(v), 4) for v in c["xy"]], n=len(c["obs"]), status=c["status"], t=round(c["t"], 2))
            for c in self.cans
        ]
