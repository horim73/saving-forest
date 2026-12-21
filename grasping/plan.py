"""The approach to a lying can: three points on a line, the joint angles that reach them, and a check of the way between."""

import math

import numpy as np

from grasping.kinematics import JAW_OPEN, grip_orientation
from robot.state import ARM, JAW, yaw_of

# Along the gripper's own forward direction, relative to the can centre: the approach starts 12 mm before it and may
# go on until 6 mm past it. The pads touch somewhere in between.
SEEK_START, SEEK_END = -0.012, 0.006
ABOVE = 0.04  # height above the start of the approach, and height of the lift
REACH_SPEED, ARM_SPEED = 1.0, 0.25  # rad/s, highest joint speed: free reach, and near the can
FIRST_GUESS = np.array(
    [-1.5190300206368696, 2.791599128449972, -1.1380755723374507, -0.0843060037254126, -0.002981334626443675, 1.6231176010882207]
)


class PlanError(ValueError):
    """The arm cannot do this from here."""


class Unreachable(PlanError):
    pass


class Unsafe(PlanError):
    pass


def travel_time(a, b, speed=ARM_SPEED, least=0.3):
    return max(least, 1.875 * float(np.max(np.abs(np.asarray(b) - np.asarray(a)))) / speed)


class GraspPlan:
    def __init__(self, arm, qpos, centre, axis, checker):
        self.arm, self.checker = arm, checker
        self.centre = np.asarray(centre, float)
        self.axis = np.asarray(axis, float) / np.linalg.norm(axis)
        yaw = yaw_of(qpos[3:7])
        self.R = grip_orientation(self.axis, (math.cos(yaw), math.sin(yaw)))
        start = self.centre + self.R[:, 2] * SEEK_START
        self.points = {
            "PREGRASP": start + [0, 0, ABOVE],
            "DESCEND": start,
            "SEEK": self.centre + self.R[:, 2] * SEEK_END,
        }
        self.start_arm, self.start_jaw = np.array(qpos[ARM]), float(qpos[JAW])
        q, guess, self.slack = self.start_arm, FIRST_GUESS, math.inf
        self.check("OPEN", qpos, q, q, self.start_jaw, JAW_OPEN)
        for phase in ("PREGRASP", "DESCEND", "SEEK"):
            solution = arm.solve(qpos, self.points[phase], self.R, guess)
            if not solution.ok:
                raise Unreachable(f"unreachable: {phase}")
            self.check(phase, qpos, q, solution.q, JAW_OPEN, JAW_OPEN)
            q = guess = solution.q
            self.slack = min(self.slack, arm.slack(q))

    def check(self, phase, qpos, qa, qb, jaw_a, jaw_b):
        if self.checker is not None and not self.checker.ok(phase, qpos, qa, qb, jaw_a, jaw_b, self.R):
            raise Unsafe(f"unsafe path: {phase}")

    def segment(self, phase, qpos, start, jaw=JAW_OPEN):
        """(from, to, seconds) for one phase, planned again from where the robot really stands now."""
        if phase == "LIFT":
            point = self.arm.pinch(qpos, start, jaw)[0] + [0, 0, ABOVE]
        else:
            point = self.points[phase]
        solution = self.arm.solve(qpos, point, self.R, start)
        if not solution.ok:
            raise Unreachable(f"no longer reachable: {phase}")
        self.check(phase, qpos, start, solution.q, jaw, jaw)
        speed, least = (REACH_SPEED, 0.3) if phase == "PREGRASP" else (ARM_SPEED, 1.5 if phase == "LIFT" else 0.3)
        return np.asarray(start).copy(), solution.q.copy(), travel_time(start, solution.q, speed, least)

    def check_jaw_at_start(self, qpos):
        """Opening the jaw at the pose where the arm started; the same motion is used to close it again afterwards."""
        self.check("OPEN", qpos, self.start_arm, self.start_arm, JAW_OPEN, self.start_jaw)

