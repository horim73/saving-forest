"""Picks up one lying can: open, reach, go down, creep until the pads touch, close, hold, lift.

One call per simulation step. The arm follows checked straight lines in joint space; around the first touch every reading
(tool position, pad forces, slip) has a limit, and crossing one stops the attempt.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from grasping.kinematics import JAW_OPEN, JAW_REST, ArmKinematics, ease, frame_along
from grasping.path_checker import AXIS_ERROR, POSITION_ERROR, PathChecker
from grasping.plan import SEEK_START, GraspPlan, PlanError
from grasping.touch import (
    FORCE_LONG,
    FORCE_MAX,
    FORCE_SUM_MAX,
    GRIP_MIN,
    NO_CONTACT,
    SAMPLE_GAP,
    SLIP_MAX,
    SLIP_SPEED_MAX,
    SUPPORT_LOST,
    TOOL_ERROR,
    TOOL_STILL,
    ContactSearch,
    ReadyWatch,
    Steady,
)
from robot.state import ARM, JAW, rotation

JOINT_MARGIN = 0.01  # rad; the usual margin of 0.02 is just reached at the normal stance
TRACK_EVERY, LOOK_EVERY = 0.5, 0.15  # s between camera looks while reaching, and just before the approach
KEEP_LOOK_S, KEEP_LOOK_M, KEEP_LOOK_RAD = 30.0, 0.01, np.radians(1)  # an earlier look stays valid while the robot stands still
FOLLOW_M, BLEND_S, MAX_FOLLOWS = 0.0002, 0.5, 60  # the approach line is planned again when the robot has swayed this far
PRESS_ON = 0.0006  # m the fixed pad moves on after the first touch, so that it keeps touching
MAX_REPLANS, MAX_WAITS, TRUNK_STILL = 6, 4, 0.0004  # retries of the approach; trunk speed (m/s) at which it may start
FULL_TORQUE, HOLD_TORQUE, KP = 1.0, 0.4, 5.0  # N m on the jaw; its spring constant
JAW_TRAVEL = 0.035  # rad the jaw may close further than where it first touched
TARGET_MOVED = "the can is not where it was"
CLOSE_UNSAFE, PRESS_UNSAFE = "closing the jaw here is not safe", "pressing on here is not safe"
TIMEOUT, LIFT_LEAST = 75.0, 0.03  # s for everything; m the can must rise


def soft_step(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


@dataclass(frozen=True)
class Look:
    t: float
    centre: np.ndarray
    axis: np.ndarray


class Collector:
    def __init__(self, model, data, centre, axis, can, stored, grip):
        self.m, self.d, self.grip = model, data, grip
        self.arm = ArmKinematics(model, JOINT_MARGIN)
        self.checker = PathChecker(model, data.qpos, centre, axis, can, stored)
        self.plan = GraspPlan(self.arm, data.qpos, centre, axis, self.checker)
        self.q, self.jaw = np.array(data.qpos[ARM]), float(data.qpos[JAW])
        self.phase, self.failed, self.done = "OPEN", None, False
        self.t0 = self.started = self.last = None
        self.path = None  # (from, to, seconds) of the arm motion being driven
        self.steady = Steady(0.1)
        self.ready = self.search = None
        self.anchor = None  # jaw angle at which the moving pad first touched
        self.force_steps, self.follows, self.replans, self.waits = 0, 0, 0, 0
        self.blend = self.press = self.seek_state = None
        self.rise0 = None
        self.trunk = []  # recent trunk positions
        self.seen, self.track_t, self.look_t, self.target, self.touched = None, -1e9, -1e9, None, False

    # ---- one step -------------------------------------------------------------------------------------------------------
    def update(self, forces, slip, slip_speed, rise, perceive):
        """Arm angles and jaw angle to command. `forces` are on the fixed and the moving pad, `rise` is the height gained."""
        if self.failed:
            return self.q.copy(), self.jaw
        t = float(self.d.time)
        fixed, moving = (float(f) for f in forces)
        self._look_around(t, max(fixed, moving), perceive)
        now = self.d.qpos.copy()
        tool, _ = self.arm.pinch(now, now[ARM], now[JAW])
        speed = self._tool_speed(tool)
        self.trunk.append((t, now[:3].copy()))
        while len(self.trunk) > 2 and self.trunk[1][0] < t - 0.4:
            self.trunk.pop(0)
        try:
            self._move_reference(t, now)
        except (ValueError, RuntimeError) as error:
            return self._stop(f"the approach line could not follow the robot: {error}")
        jaw_now = float(now[JAW])
        error = float(np.linalg.norm(tool - self.arm.pinch(now, self.q, self.jaw)[0]))
        wrong = self._limit_crossed(t, now, fixed, moving, slip, slip_speed, error)
        if wrong:
            return self._stop(wrong)
        kept = self.q.copy(), self.jaw
        try:
            self._advance(t, now, jaw_now, fixed, moving, speed, error, rise)
        except (ValueError, RuntimeError) as problem:
            self.q, self.jaw = kept
            return self._stop(str(problem))
        return self.q.copy(), self.jaw

    def _stop(self, why):
        self.failed, self.phase = why, "STOP"
        return self.q.copy(), self.jaw

    def _enter(self, phase, t):
        self.phase, self.t0, self.steady = phase, t, Steady(1.0 if phase == "LIFT_HOLD" else 0.1)

    def _drive(self, phase, t, now, jaw=JAW_OPEN):
        self.path = self.plan.segment(phase, now, self.q, jaw)
        self._enter(phase, t)

    def _tool_speed(self, tool):
        jac = np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, self.d, jac, None, tool, self.arm.link)
        return float(np.linalg.norm(jac @ self.d.qvel))

    def _limit_crossed(self, t, now, fixed, moving, slip, slip_speed, error):
        if not np.isfinite([t, fixed, moving, slip, slip_speed]).all() or not np.isfinite(now).all():
            return "not a number"
        if self.last is not None and not 0 < t - self.last <= SAMPLE_GAP:
            return "missing readings"
        if np.max(np.abs(now[ARM] - self.q)) > 0.05:
            return "the arm does not follow"
        if max(fixed, moving) > FORCE_MAX or fixed + moving > FORCE_SUM_MAX:
            return "too much force"
        self.force_steps = self.force_steps + 1 if max(fixed, moving) > FORCE_LONG else 0
        if self.force_steps > 5:
            return "too much force for too long"
        if self.started is None:
            self.started = self.t0 = t
        if t - self.started > TIMEOUT:
            return "the grasp took too long"
        self.last = t
        if self.phase in ("OPEN", "PREGRASP", "DESCEND", "READY") and max(fixed, moving) > 0:
            return "a pad touched something too early"
        if self.phase in ("SEEK", "CLOSE", "HOLD", "LIFT", "LIFT_HOLD", "HELD"):
            if error > TOOL_ERROR:
                return "the gripper is more than 1 mm off its line"
            if slip > SLIP_MAX or slip_speed > SLIP_SPEED_MAX:
                return "the can slips"
        if self.phase in ("HOLD", "LIFT", "LIFT_HOLD", "HELD") and min(fixed, moving) < GRIP_MIN:
            return "a pad lost the can"
        return None

    # ---- the phases -----------------------------------------------------------------------------------------------------
    def _advance(self, t, now, jaw, fixed, moving, speed, error, rise):
        elapsed = t - self.t0
        if self.phase == "OPEN":
            self.jaw = self.plan.start_jaw + ease(elapsed / 2.0) * (JAW_OPEN - self.plan.start_jaw)
            open_now = elapsed >= 2 and abs(jaw - JAW_OPEN) <= 0.1 and error <= TOOL_ERROR and speed <= TOOL_STILL
            if self.steady(t, open_now):
                self._drive("PREGRASP", t, now)
            elif elapsed >= 4:
                raise RuntimeError("the jaw did not open")
        elif self.phase in ("PREGRASP", "DESCEND", "LIFT"):
            self._follow_path(t, elapsed, now, jaw, speed)
        elif self.phase == "READY":
            if self.ready.update(t, error, speed, jaw - JAW_OPEN):
                self._start_seek(t, now)
        elif self.phase in ("SEEK", "CLOSE"):
            self._seek_or_close(t, now, jaw, fixed, moving, speed, rise)
        elif self.phase == "HOLD":
            self._hold(t, jaw)
            if elapsed >= 1.0:
                self._drive("LIFT", t, now, jaw)
        elif self.phase == "LIFT_HOLD":
            self._hold(t, jaw)
            if self.steady(t, speed <= TOOL_STILL):
                if rise - self.rise0 < LIFT_LEAST:
                    raise RuntimeError("the can did not come up")
                self._enter("HELD", t)
                self.done = True
            elif elapsed >= 2.0:
                raise RuntimeError("the lifted can does not come to rest")
        elif self.phase == "HELD":
            self._hold(t, jaw)

    def _follow_path(self, t, elapsed, now, jaw, speed):
        qa, qb, T = self.path
        lifting = self.phase == "LIFT"
        self.q = qa + ease(elapsed / T) * (qb - qa)
        if lifting:
            self._hold(t, jaw)
        if elapsed < T:
            return
        end = self.arm.pinch(now, qb, self.jaw)[0]
        tool = self.arm.pinch(now, now[ARM], jaw)[0]
        there = np.linalg.norm(tool - end) <= TOOL_ERROR and speed <= TOOL_STILL and (lifting or abs(jaw - JAW_OPEN) <= 0.1)
        arrived = self.steady(t, there)
        if elapsed >= T + 2:
            raise RuntimeError("the arm did not arrive")
        if not arrived:
            return
        if self.phase == "PREGRASP":
            self._drive("DESCEND", t, now)
        elif self.phase == "DESCEND":
            self._enter("READY", t)
            self.ready = ReadyWatch()
        else:
            self._enter("LIFT_HOLD", t)

    def _start_seek(self, t, now):
        """Plan the approach line from where the robot stands now. If it still sways, or a check fails, go down again."""
        if self.target is None:
            raise RuntimeError("the can was not seen again before the approach")
        off = np.linalg.norm(self.target.centre - self.plan.centre)
        if off > POSITION_ERROR or abs(self.target.axis @ self.plan.axis) < np.cos(AXIS_ERROR):
            raise RuntimeError(TARGET_MOVED)
        try:
            if self.waits < MAX_WAITS and self._trunk_speed() > TRUNK_STILL:
                self.waits += 1
                raise PlanError("the robot still sways")
            self._drive("SEEK", t, now)
        except PlanError:
            if self.replans >= MAX_REPLANS:
                raise
            self.replans += 1
            self._drive("DESCEND", t, now)
            return
        self.seek_state = now.copy()
        self.search = ContactSearch(SEEK_START, 0.006)

    def _trunk_speed(self):
        t, p = self.trunk[-1]
        old = [s for s in self.trunk if t - s[0] >= 0.2]
        return float(np.linalg.norm(p - old[-1][1])) / (t - old[-1][0]) if old else 0.0

    def _on_line(self, offset):
        qa, qb, _ = self.path
        return qa + (offset - SEEK_START) / (self.search.end - SEEK_START) * (qb - qa)

    def _seek_or_close(self, t, now, jaw, fixed, moving, speed, rise):
        if self._sway(now, jaw) > 0.001:
            raise RuntimeError("the robot moved during the approach")
        state = self.search.update(t, fixed, moving, speed, jaw - JAW_OPEN)
        if state == "SEEK":
            self.q = self._on_line(self.search.offset)
            return
        first = self.phase == "SEEK"
        if first:
            self._check_closing(now, jaw, CLOSE_UNSAFE)
            self._enter("CLOSE", t)
        if moving > 0 and self.anchor is None:
            self.anchor = jaw
        if self.anchor is None:
            self.jaw = min(jaw + FULL_TORQUE / KP, JAW_REST)
        else:
            self._hold(t, jaw)
        if first:
            before, offset = self.q, min(self.search.end, self.search.offset + PRESS_ON)
            self.q = self._on_line(offset)
            try:
                self._check_closing(now, jaw, PRESS_UNSAFE)
            except RuntimeError as error:
                self.q = before
                self._stop(str(error))
            self.press = (t, offset)
        elif state == "READY":
            if self.anchor is None:
                raise RuntimeError("the moving pad never touched")
            self.rise0 = rise
            self._enter("HOLD", t)

    def _check_closing(self, now, jaw, why):
        if not self.checker.ok("CLOSE", now, self.q, self.q, jaw, JAW_REST, self.plan.R):
            raise RuntimeError(why)

    def _hold(self, t, jaw):
        """Squeeze with a constant torque; a little more once the can is off the ground."""
        torque = HOLD_TORQUE
        if self.phase in ("LIFT", "LIFT_HOLD"):
            more = soft_step((t - self.t0 - self.grip["lift_delay_s"]) / self.grip["lift_ramp_s"]) if self.phase == "LIFT" else 1.0
            torque += (self.grip["lift_Nm"] - HOLD_TORQUE) * more
        self.jaw = min(jaw + torque / KP, self.anchor + JAW_TRAVEL + torque / KP)

    # ---- keeping the approach line in place while the robot sways ---------------------------------------------------------
    def _sway(self, now, jaw):
        """How far the pinch point has moved because the robot moved, with the arm angles unchanged."""
        return float(np.linalg.norm(self.arm.pinch(now, self.q, jaw)[0] - self.arm.pinch(self.seek_state, self.q, jaw)[0]))

    def _move_reference(self, t, now):
        if self.phase == "SEEK" and self.search.phase == "SEEK":
            if self.blend is not None:
                t0, (qa0, qb0), (qa1, qb1) = self.blend
                w = ease(min(1.0, (t - t0) / BLEND_S))
                self.path = (qa0 + w * (qa1 - qa0), qb0 + w * (qb1 - qb0), None)
                if w >= 1:
                    self.blend = None
            elif self._sway(now, float(now[JAW])) > FOLLOW_M:
                self._follow_robot(t, now)
        elif self.phase == "CLOSE" and self.anchor is None:
            t0, offset = self.press
            self.press = (t, min(self.search.end, offset + ContactSearch.SPEED * max(0.0, t - t0)))
            self.q = self._on_line(self.press[1])

    def _follow_robot(self, t, now):
        """Joint angles for the same line in the world, from the new trunk position; blended in over half a second."""
        if self.follows >= MAX_FOLLOWS:
            raise RuntimeError("too often")
        old, new = self.path[:2], []
        for q in old:
            point, R = self.arm.pinch(self.seek_state, q, JAW_OPEN)
            solution = self.arm.solve(now, point, R, q)
            if not solution.ok:
                raise RuntimeError("out of reach")
            new.append(solution.q)
        self.plan.check("SEEK", now, new[0], new[1], JAW_OPEN, JAW_OPEN)
        self.blend = (t, old, tuple(new))
        self.seek_state = now.copy()
        self.follows += 1

    # ---- looking --------------------------------------------------------------------------------------------------------
    def _look_around(self, t, force, perceive):
        """Look at the can while reaching. Just before the approach the arm may hide it; then the last good look counts."""
        self.touched |= force > 0
        if self.phase in ("OPEN", "PREGRASP", "DESCEND") and t - self.track_t >= TRACK_EVERY - 1e-9:
            self.track_t = t
            self._look(t, perceive)
        waited = self.phase == "READY" and self.ready.started is not None and t - self.ready.started >= 0.1 - 1e-10
        if waited and t - self.look_t > LOOK_EVERY - 1e-9:
            self.look_t = t
            look, agrees = self._look(t, perceive)
            self.target = look if look is not None else self._remembered(t)

    def _look(self, t, perceive):
        near = [d for d in perceive() if d.class_guess == "can" and self._distance(d) <= 0.05]
        if not near:
            return None, False
        best = min(near, key=self._distance)
        axis = np.asarray(best.axis, float) / np.linalg.norm(best.axis)
        look = Look(t, np.asarray(best.world_xyz, float), axis)
        angle = np.arccos(min(1.0, abs(float(axis @ self.plan.axis))))
        agrees = self._distance(best) <= POSITION_ERROR and angle <= AXIS_ERROR
        if agrees:
            self.seen = (look, self.d.qpos[:7].copy())
        return look, agrees

    def _distance(self, detection):
        return float(np.linalg.norm(np.asarray(detection.world_xyz, float) - self.plan.centre))

    def _remembered(self, t):
        if self.seen is None or self.touched:
            return None
        look, base = self.seen
        now = self.d.qpos[:7]
        turned = np.arccos(np.clip((np.trace(rotation(base[3:7]).T @ rotation(now[3:7])) - 1) / 2, -1, 1))
        moved = np.linalg.norm(now[:3] - base[:3])
        still = t - look.t <= KEEP_LOOK_S and moved <= KEEP_LOOK_M and turned <= KEEP_LOOK_RAD
        return look if still else None

    # ---- what the others need to know -----------------------------------------------------------------------------------
    @property
    def step_name(self):
        """The phase as the safety limits see it: everything before the first touch is the approach."""
        early = ("OPEN", "PREGRASP", "DESCEND", "READY", "SEEK")
        return "APPROACH" if self.phase in early else "LIFT_HOLD" if self.phase == "HELD" else self.phase

    def held_can(self):
        """Pose of the can relative to the pinch point, from the camera's estimate corrected by the first touch."""
        q = self.d.qpos
        p, R = self.arm.pinch(q, q[ARM], float(q[JAW]))
        return R.T @ (self.checker.centre - p), R.T @ frame_along(self.plan.axis)


# What can be undone: the attempt failed before the jaw held the can, so the arm can go back up and leave it where it is.
UNDO = {NO_CONTACT: "SEEK", CLOSE_UNSAFE: "SEEK", TARGET_MOVED: "READY", PRESS_UNSAFE: "CLOSE", SUPPORT_LOST: "CLOSE"}
