"""Before the robot walks up to a can: could the arm take it from the place where the robot would stand?

First the complete grasp is planned from the ideal stance. Then the same question is asked for the stances the robot really ends up in
(a little turned, a little too far away, leaning with the ground), and the final distance is trimmed if that helps.
"""

import json
import math

import mujoco
import numpy as np

from grasping.collector import JOINT_MARGIN
from grasping.kinematics import ArmKinematics
from grasping.path_checker import PathChecker
from grasping.plan import GraspPlan, PlanError, Unreachable
from robot.paths import STANCE_MODEL
from robot.state import BASE_QUAT, free_joint, rotation, yaw_of
from walking.approach import STAND_HEIGHT_M
from walking.forest_map import z_at
from walking.walk import GraspEnvelope

PITCH_ERROR, HEIGHT_ERROR = math.radians(0.25), 0.001
MOSTLY = 0.7  # part of the leaning stances for which the arm must still reach


def turned(yaw, pitch=0.0, roll=0.0):
    """Orientation (w, x, y, z): first the heading, then pitch, then roll."""
    q, out = np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(4)
    for axis, angle in (((0, 0, 1), yaw), ((0, 1, 0), pitch), ((1, 0, 0), roll)):
        mujoco.mju_mulQuat(out, q, np.r_[math.cos(angle / 2), math.sin(angle / 2) * np.asarray(axis, float)])
        q = out.copy()
    return q


class ReachCheck:
    def __init__(self, model, data, cans, goal_forward_m, trims_m):
        self.m, self.live, self.forward, self.trims = model, data, goal_forward_m, trims_m
        self.arm = ArmKinematics(model, JOINT_MARGIN)
        self.cans = {n: free_joint(model, n)[0] for n in cans}
        self.stored = []  # cans in the bin; the mission keeps this up to date
        self.home = model.key("home").qpos.copy()
        self.envelope, self.stance = GraspEnvelope(), json.loads(STANCE_MODEL.read_text())
        roll = self.stance["roll_deg"]
        self.leans = [
            (pitch, math.radians(r - roll), dz)
            for pitch in (-PITCH_ERROR, 0.0, PITCH_ERROR)
            for r in self.stance["roll_range_deg"]
            for dz in (-HEIGHT_ERROR, HEIGHT_ERROR)
        ]

    # ---- the question the approach asks -----------------------------------------------------------------------------------
    def __call__(self, centre, can_yaw, goal):
        """goal = (x, y, heading) of the robot. -> dict(feasible, trim_m, score, slack_rad) or dict(feasible=False, why)."""
        centre = np.asarray(centre, float)
        x, y, heading = goal
        ideal = self.standing_at(x, y, STAND_HEIGHT_M + z_at(x, y), turned(heading))
        why = self.plan(ideal, centre, self.lying_axis(centre, can_yaw))
        if why is not None and not isinstance(why, Unreachable):
            return dict(feasible=False, why=str(why))
        margin = self._margin(centre, can_yaw, heading)
        if why is not None and not (margin["planned"] == 1.0 and margin["reached"] >= MOSTLY):
            return dict(feasible=False, why=str(why))
        return dict(margin, feasible=True)

    def plan(self, qpos, centre, axis):
        """Plan a whole grasp from this state. -> None if it works, else the error."""
        try:
            checker = PathChecker(self.m, qpos, centre, axis, self._nearest_can(qpos, centre), self.stored)
            GraspPlan(self.arm, qpos, centre, axis, checker)
        except PlanError as error:
            return error
        return None

    def _nearest_can(self, qpos, centre):
        """The planner moves one can of the scene to the place where the camera saw it; any will do, the nearest is natural."""
        return min(self.cans, key=lambda n: float(np.linalg.norm(qpos[self.cans[n] : self.cans[n] + 2] - centre[:2])))

    @staticmethod
    def lying_axis(xy, yaw, h=0.06):
        """Direction of a can that lies on the slope of the ground."""
        c, s = math.cos(yaw), math.sin(yaw)
        dz = z_at(xy[0] + h * c, xy[1] + h * s) - z_at(xy[0] - h * c, xy[1] - h * s)
        v = np.array([2 * h * c, 2 * h * s, dz])
        return v / np.linalg.norm(v)

    # ---- the stances that really happen -----------------------------------------------------------------------------------
    def _margin(self, centre, can_yaw, heading):
        """Try each trim of the final distance and keep the best."""
        best = None
        for trim in self.trims:
            planned, reached, slack = self._try_stances(centre, can_yaw, heading, trim)
            score = round(0.5 * (planned + reached), 4)
            if best is None or (score, slack) > (best["score"], best["slack_rad"]):
                best = dict(trim_m=trim, planned=planned, reached=reached, score=score, slack_rad=slack)
            if score >= 1.0:
                break
        if best["score"] == 0.0:
            best["trim_m"] = 0.0
        return best

    def _try_stances(self, centre, can_yaw, heading, trim):
        """-> (part of the stances with a complete plan, part of the leaning stances within reach, smallest joint slack)."""
        axis, stance = self.lying_axis(centre, can_yaw), self.stance
        planned = reached = total = 0
        slack, beside = 9.0, stance["beside_m"]
        for turn_deg in stance["yaw_offset_deg"]:
            for short in stance["short_by_m"]:
                total += 1
                forward, yaw = self.forward + trim + short, heading + math.radians(turn_deg)
                if (forward, beside, -turn_deg) not in self.envelope:
                    slack = 0.0
                    continue
                c, s = math.cos(yaw), math.sin(yaw)
                x, y = centre[0] - (c * forward - s * beside), centre[1] - (s * forward + c * beside)
                pitch, roll, z = self.leaning(x, y, yaw)
                level = self.standing_at(x, y, z, turned(yaw, pitch, roll))
                planned += self.plan(level, centre, axis) is None
                slack = min(slack, self._joint_slack(level, centre, axis) or 0.0)
                for dp, dr, dz in self.leans:
                    state = self.standing_at(x, y, z + dz, turned(yaw, pitch + dp, roll + dr))
                    reached += self._joint_slack(state, centre, axis) is not None
        return planned / total, reached / (total * len(self.leans)), round(slack, 3)

    def _joint_slack(self, qpos, centre, axis):
        """Joint angles only, without looking at the scene. -> distance of the worst joint to its limit, None if out of reach."""
        try:
            return GraspPlan(self.arm, qpos, centre, axis, None).slack
        except ValueError:
            return None

    def leaning(self, x, y, yaw):
        """Pitch, roll and height of the trunk when the robot stands here: a plane through the ground under the four feet."""
        c, s, stance = math.cos(yaw), math.sin(yaw), self.stance
        feet = stance["feet_trunk_xy_m"]
        ground = np.array([z_at(x + c * fx - s * fy, y + s * fx + c * fy) for fx, fy in feet])
        slope, _, height = np.linalg.lstsq(np.array([[fx, fy, 1.0] for fx, fy in feet]), ground, rcond=None)[0]
        pitch = stance["pitch_of_ground_slope"] * -math.atan(slope)
        return pitch, math.radians(stance["roll_deg"]), float(height) + stance["height_above_feet_m"]

    # ---- states of the whole scene ----------------------------------------------------------------------------------------
    def standing_at(self, x, y, z, quat):
        """The scene as it is now, with the robot in its home pose at another place and the stored cans still in its bin."""
        q = self.live.qpos.copy()
        q[:26] = self.home[:26]
        q[:3], q[BASE_QUAT] = (x, y, z), quat
        self._carry_cans(q, self.live.qpos)
        return q

    def shifted(self, qpos, forward):
        """A measured state moved along its own heading. Height and pitch change with the ground, everything else is kept."""
        q = np.asarray(qpos, float).copy()
        yaw = yaw_of(q[BASE_QUAT])
        x, y = q[0] + forward * math.cos(yaw), q[1] + forward * math.sin(yaw)
        pitch0, _, z0 = self.leaning(q[0], q[1], yaw)
        pitch1, _, z1 = self.leaning(x, y, yaw)
        quat, half = np.zeros(4), (pitch1 - pitch0) / 2
        mujoco.mju_mulQuat(quat, q[BASE_QUAT], np.array([math.cos(half), 0.0, math.sin(half), 0.0]))
        q[:3], q[BASE_QUAT] = (x, y, q[2] + z1 - z0), quat
        self._carry_cans(q, qpos)
        return q

    def _carry_cans(self, q, old):
        """Move the stored cans with the trunk, from its pose in `old` to its pose in `q`."""
        R0, R1 = rotation(old[BASE_QUAT]), rotation(q[BASE_QUAT])
        back, turn = np.zeros(4), np.zeros(4)
        mujoco.mju_negQuat(back, old[BASE_QUAT])
        mujoco.mju_mulQuat(turn, q[BASE_QUAT], back)
        for n in self.stored:
            a, quat = self.cans[n], np.zeros(4)
            q[a : a + 3] = q[:3] + R1 @ (R0.T @ (old[a : a + 3] - old[:3]))
            mujoco.mju_mulQuat(quat, turn, old[a + 3 : a + 7])
            q[a + 3 : a + 7] = quat
