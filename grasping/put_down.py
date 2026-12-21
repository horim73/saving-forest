"""What to do when a grasp does not work out: leave the can where it was and bring the arm back to where it started.

PutDown: the can is held, but no place in the bin passes the checks, or the can sits too far out in the jaw.
Retreat: the attempt failed before the jaw held the can.

Both end with the arm at its first pose, so the robot can step a little and try again.
"""

import numpy as np

from grasping.collector import CLOSE_UNSAFE, HOLD_TORQUE, JAW_TRAVEL, KP, PRESS_UNSAFE, SUPPORT_LOST, UNDO
from grasping.kinematics import JAW_OPEN, ease
from grasping.path_checker import PAD_OVERLAP, SAMPLES
from grasping.plan import ABOVE, PlanError, travel_time
from grasping.touch import GRIP_MIN, TOOL_STILL, Steady
from robot.state import ARM, JAW

LEFT_TO_GO = 0.15  # part of the lift that is left when the jaw opens: the can drops the last 6 mm
HOME_SPEED, HOME_TOL = 0.5, 0.015  # rad/s, rad
BACK_OFF = 0.002  # m the fixed pad moves away from the can before the arm goes up


class ArmReturn:
    """Drives checked legs one after the other and closes the jaw to its first angle at the end."""

    gives_back_can = True

    def __init__(self, t, plan):
        self.plan, self.failed, self.done = plan, None, False
        self.t0, self.steady, self.legs, self.trim = t, Steady(0.1), [], 0.0

    def _enter(self, phase, stage, t, hold_s=0.1):
        self.phase, self.stage, self.t0, self.steady = phase, stage, t, Steady(hold_s)

    def update(self, t, arm_q, jaw, forces, tool_speed):
        if not self.done:
            self._step(t, t - self.t0, np.asarray(arm_q, float), float(jaw), forces, tool_speed)
        return self.q.copy(), self.jaw

    def _quiet(self, t, arm_q, tool_speed, target):
        return self.steady(t, float(np.max(np.abs(arm_q - target))) <= 0.01 and tool_speed <= TOOL_STILL)

    def _next_leg(self, t):
        if self.legs:
            stage, self.start, self.end, self.T = self.legs.pop(0)
            self._enter("SETTLE" if stage == "BACK_OFF" else "RETREAT", stage, t)
        else:
            self._enter("RETREAT", "CLOSE_JAW", t, 0.2)

    def _drive_leg(self, t, elapsed, arm_q, tool_speed):
        self.q = self.start + ease(min(1.0, elapsed / self.T)) * (self.end - self.start)
        self.jaw = JAW_OPEN
        if elapsed < self.T:
            return
        if self._quiet(t, arm_q, tool_speed, self.end):
            self._next_leg(t)
        elif elapsed >= self.T + 2.0:
            raise RuntimeError(f"the arm did not arrive ({self.stage})")

    def _close_jaw(self, t, elapsed, arm_q, jaw, tool_speed):
        """Close to the first angle; a small correction takes out what friction leaves."""
        want = self.plan.start_jaw
        self.q = self.plan.start_arm.copy()
        self.jaw = JAW_OPEN + ease(min(1.0, elapsed / 2.0)) * (want - JAW_OPEN) + self.trim
        if elapsed < 2.0:
            return
        self.trim = float(np.clip(self.trim + 0.004 * (want - jaw), -0.08, 0.08))
        off = max(float(np.max(np.abs(arm_q - self.plan.start_arm))), abs(jaw - want))
        if self.steady(t, off <= HOME_TOL and tool_speed <= TOOL_STILL):
            self.done = True
            self._enter("PUT_DOWN_DONE", "DONE", t)
        elif elapsed >= 8.0:
            raise RuntimeError("the arm did not come home")


class PutDown(ArmReturn):
    def __init__(self, t, collector):
        super().__init__(t, collector.plan)
        self.c, self.d, self.anchor = collector, collector.d, collector.anchor
        self.low, high, T = collector.path  # the lift, driven backwards
        now = self.d.qpos.copy()
        arm, jaw = collector.arm, float(now[JAW])
        step = arm.pinch(now, high, jaw)[0] - arm.pinch(now, self.low, jaw)[0]
        if np.max(np.abs(collector.q - high)) > 1e-6 or not 0.035 <= step[2] <= 0.045 or np.linalg.norm(step[:2]) > 0.005:
            raise PlanError("the lift cannot be driven backwards")
        self.plan.check("LIFT", now, self.low, high, jaw, jaw)
        self.q, self.jaw, self.jaw_held = collector.q.copy(), jaw, jaw
        self.high, self.target, self.T = self.q.copy(), self.low + LEFT_TO_GO * (high - self.low), max(1.5, T)
        self._enter("LOWER", "LOWER", t)

    def _step(self, t, elapsed, arm_q, jaw, forces, tool_speed):
        hold = min(jaw + HOLD_TORQUE / KP, self.anchor + JAW_TRAVEL + HOLD_TORQUE / KP)
        if self.stage in ("LOWER", "ARRIVE") and min(forces) < GRIP_MIN:
            raise RuntimeError("a pad lost the can while putting it down")
        if self.stage == "LOWER":
            self.q, self.jaw = self.high + ease(min(1.0, elapsed / self.T)) * (self.target - self.high), hold
            if elapsed >= self.T:
                self._enter("ARRIVE", "ARRIVE", t, 0.2)
        elif self.stage == "ARRIVE":
            self.q, self.jaw = self.target.copy(), hold
            if self._quiet(t, arm_q, tool_speed, self.target):
                self.opened_from = jaw
                self._enter("RELEASE", "RELEASE", t)
            elif elapsed > 3.0:
                raise RuntimeError("the arm did not come to rest before the release")
        elif self.stage == "RELEASE":
            self.jaw = self.opened_from + ease(min(1.0, elapsed / 0.6)) * (JAW_OPEN - self.opened_from)
            if elapsed >= 0.8:
                self._enter("SETTLE", "SETTLE", t)
        elif self.stage == "SETTLE":
            self.jaw = JAW_OPEN
            if elapsed >= 1.0:
                if abs(jaw - JAW_OPEN) > 0.1:
                    raise RuntimeError("the jaw did not open")
                self._plan_way_back()
                self._next_leg(t)
        elif self.stage == "CLOSE_JAW":
            self._close_jaw(t, elapsed, arm_q, jaw, tool_speed)
        else:
            self._drive_leg(t, elapsed, arm_q, tool_speed)

    def _plan_way_back(self):
        """Back along the approach line, up, and home."""
        arm, plan, now = self.c.arm, self.plan, self.d.qpos.copy()
        point = arm.pinch(now, self.q, JAW_OPEN)[0]
        z = plan.R[:, 2]
        back = float((point - plan.points["DESCEND"]) @ z)
        if not -0.002 <= back <= 0.03:
            raise PlanError("the gripper is not on the approach line")
        q0 = self.q.copy()
        q1 = self._solve(now, point - z * max(0.0, back), q0)
        q2 = self._solve(now, plan.points["PREGRASP"], q1)
        ways = [("BACK_OFF", q0, q1), ("RISE", q1, q2), ("HOME", q2, plan.start_arm)]
        self._check_way_back(now, ways)
        plan.check_jaw_at_start(now)
        self.legs = [(n, a, b, travel_time(a, b, HOME_SPEED) if n == "HOME" else travel_time(a, b)) for n, a, b in ways]

    def _solve(self, now, point, start):
        solution = self.c.arm.solve(now, point, self.plan.R, start)
        if not solution.ok:
            raise PlanError("no way back for the arm")
        return solution.q

    def _check_way_back(self, now, ways):
        """The pads may touch the can only while they leave it. Errors that contradict the last touch are left out."""
        checker, looked = self.c.checker, 0
        for state in checker.cases(now):
            fixed = checker.look(state, self.low, self.jaw_held, "LIFT")[1]
            if fixed > 0 or fixed < -PAD_OVERLAP:
                continue
            looked += 1
            for k, (name, a, b) in enumerate(ways):
                for u in np.linspace(0.0, 1.0, SAMPLES):
                    wrong, fixed, moving, _ = checker.look(state, a + u * (b - a), JAW_OPEN, "DESCEND" if k else "SEEK")
                    if wrong or ((k or u == 1.0) and min(fixed, moving) <= 0):
                        raise PlanError(f"unsafe way back: {name}")
        if not looked:
            raise PlanError("unsafe way back")


class Retreat(ArmReturn):
    def __init__(self, t, collector):
        super().__init__(t, collector.plan)
        why, plan, arm = collector.failed, collector.plan, collector.arm
        now = collector.d.qpos.copy()
        jaw, q = float(now[JAW]), collector.q.copy()
        self.touching = why in (CLOSE_UNSAFE, PRESS_UNSAFE, SUPPORT_LOST)
        self.jaw_from = jaw if why == SUPPORT_LOST else None  # partly closed: open it first
        if self.jaw_from is None and (collector.anchor is not None or abs(jaw - JAW_OPEN) > 0.1):
            raise PlanError("the jaw is not open")
        if self.jaw_from is not None and not -1.32 <= jaw <= -0.5:
            raise PlanError("the jaw is closed")
        if np.max(np.abs(now[ARM] - q)) > 0.05:
            raise PlanError("the arm is not at its reference")

        def at(angles):
            return arm.pinch(now, angles, JAW_OPEN)[0]

        ways, q0, down = [], q, plan.points["DESCEND"]
        if UNDO[why] == "READY":
            if np.linalg.norm(at(q) - down) > 0.04:
                raise PlanError("the arm is not above the can")
        else:
            a, b, _ = collector.path
            part = float((q - a) @ (b - a)) / float((b - a) @ (b - a))
            line = a + part * (b - a)
            if not -1e-6 <= part <= 1.0 + 1e-6 or np.max(np.abs(q - line)) > 0.01 or np.linalg.norm(at(q) - at(line)) > 0.001:
                raise PlanError("the arm is not on the approach line")
            length = float(np.linalg.norm(at(b) - at(a)))
            if np.linalg.norm(at(a) - down) > 0.01 or np.linalg.norm(at(q) - at(a)) > 0.08 or length < 0.012:
                raise PlanError("the approach line does not start above the can")
            if self.touching:
                q0 = a + max(0.0, part - BACK_OFF / length) * (b - a)
                ways.append(("BACK_OFF", q, q0))
        up = self._solve(arm, now, at(q0) + [0.0, 0.0, ABOVE], q0)
        over = self._solve(arm, now, plan.points["PREGRASP"], up)
        if max(np.max(np.abs(up - q0)), np.max(np.abs(over - up))) > 0.6:
            raise PlanError("the arm would swing on the way back")
        plan.check("PREGRASP", now, plan.start_arm, over, JAW_OPEN, JAW_OPEN)
        plan.check_jaw_at_start(now)
        ways += [("RISE", q0, up), ("SHIFT", up, over), ("HOME", over, plan.start_arm)]
        self.legs = [(n, a, b, travel_time(a, b)) for n, a, b in ways]
        self.q, self.jaw = q, JAW_OPEN if self.jaw_from is None else jaw
        self._enter("RELEASE", "WAIT", t)

    def _solve(self, arm, now, point, start):
        solution = arm.solve(now, point, self.plan.R, start)
        if not solution.ok:
            raise PlanError("no way back for the arm")
        return solution.q

    def _step(self, t, elapsed, arm_q, jaw, forces, tool_speed):
        force = max(forces)
        if self.touching and self.stage in ("WAIT", "OPEN_JAW", "BACK_OFF", "CLEAR"):
            if force > 10.0:
                raise RuntimeError("the pad presses on the can while backing off")
        elif self.stage != "CLOSE_JAW" and force > 0.0:
            raise RuntimeError("a pad touched something on the way back")
        if self.stage == "WAIT":
            if elapsed >= 0.2:
                if self.jaw_from is None:
                    self._next_leg(t)
                else:
                    self._enter("SETTLE", "OPEN_JAW", t)
        elif self.stage == "OPEN_JAW":
            self.jaw = self.jaw_from + ease(min(1.0, elapsed / 1.5)) * (JAW_OPEN - self.jaw_from)
            if elapsed >= 1.5:
                off = float(np.max(np.abs(arm_q - self.q)))
                if self.steady(t, abs(jaw - JAW_OPEN) <= 0.1 and off <= 0.01 and tool_speed <= TOOL_STILL):
                    self.jaw = JAW_OPEN
                    self._next_leg(t)
                elif elapsed >= 4.0:
                    raise RuntimeError("the jaw did not open again")
        elif self.stage == "BACK_OFF":
            self.q = self.start + ease(min(1.0, elapsed / self.T)) * (self.end - self.start)
            self.jaw = JAW_OPEN
            if elapsed >= self.T:
                self._enter("SETTLE", "CLEAR", t)
        elif self.stage == "CLEAR":
            off = float(np.max(np.abs(arm_q - self.q)))
            if self.steady(t, force <= 0.0 and off <= 0.01 and tool_speed <= TOOL_STILL):
                self._next_leg(t)
            elif elapsed >= 1.5:
                raise RuntimeError("the pad still touches the can")
        elif self.stage == "CLOSE_JAW":
            self._close_jaw(t, elapsed, arm_q, jaw, tool_speed)
        else:
            self._drive_leg(t, elapsed, arm_q, tool_speed)
