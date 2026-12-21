"""Empties the bin into the station: check the dock, tip the bin, wait, close it, and look where the cans ended up.

The robot must stand still at the dock with the bin shut before anything moves, and may not walk away before the bin is measured
shut again.
"""

import math
import time

import mujoco
import numpy as np

from grasping.collector import soft_step
from robot.bin import RestWatch, can_in_bin, dock_error, in_station, is_docked
from robot.state import ARM, BIN_CFG, BIN_MOTOR, BIN_Q, BIN_V, free_joint, hold_bin, trunk_pose
from walking.forest_map import z_at

SEQ, OPEN = BIN_CFG["sequence"], BIN_CFG["hinge"]["dump_rad"]
BIN_TORQUE_MAX = 3.0  # N m
TRUNK_LOWEST = 0.20  # m above the ground
EXTRA_REST = 5.0  # s more to wait if the cans still move
SAMPLE_EVERY = 5  # simulation steps between two contact checks


def dock_beside(station_xy, yaw):
    """Where the trunk stands when the station is in the right place beside it."""
    x, y = BIN_CFG["station"]["centre_in_trunk_at_dock_m"]
    c, s = math.cos(yaw), math.sin(yaw)
    return station_xy[0] - (c * x - s * y), station_xy[1] - (s * x + c * y), yaw


class TipSequence:
    """CHECK, PARK the arm, TIP, WAIT, CLOSE, SHUT (measured), HOME, DONE. `failed` says why it gave up."""

    def __init__(self, dock):
        self.dock, self.phase, self.failed, self.problem = dock, "CHECK", None, None
        self.angle, self.arm = 0.0, None
        self.t0 = self.shut_since = None

    def _enter(self, phase, t):
        self.phase, self.t0, self.shut_since = phase, t, None
        if phase == "CLOSE":
            self.opened_to = self.angle

    def _fail(self, why):
        self.phase, self.failed = "FAILED", why

    def step(self, t, d, tilt):
        """Updates `angle` (of the bin) and `arm`, the targets for the next step."""
        arm, angle = d.qpos[ARM].copy(), float(d.qpos[BIN_Q])
        speed, elapsed = float(np.linalg.norm(d.qvel[:3])), 0.0 if self.t0 is None else t - self.t0
        self.arm = arm if self.arm is None else self.arm
        parked = np.max(np.abs(arm - SEQ["arm_park_q"])) <= SEQ["arm_tol_rad"]
        if tilt > SEQ["max_trunk_tilt_rad"]:
            self._fail("the robot tilts")
        elif self.phase != "CHECK" and speed > 4 * SEQ["max_trunk_speed_m_s"]:
            self._fail("the robot moves")
        elif self.phase in ("TIP", "WAIT", "CLOSE") and not parked:
            self._fail("the arm is in the way")
        elif self.phase == "CHECK":
            self._check(t, d, angle, speed, arm)
        elif self.phase in ("PARK", "HOME"):
            self._move_arm(t, elapsed, arm)
        elif self.phase == "TIP":
            self.angle = OPEN * soft_step(elapsed / SEQ["tilt_up_s"])
            if elapsed >= SEQ["tilt_up_s"] and angle >= OPEN - 0.05:
                self._enter("WAIT", t)
            elif elapsed > SEQ["phase_timeout_factor"] * SEQ["tilt_up_s"]:
                self.problem = "the bin did not open"  # closing it is still the safe direction
                self._enter("CLOSE", t)
        elif self.phase == "WAIT" and elapsed >= SEQ["dwell_s"]:
            self._enter("CLOSE", t)
        elif self.phase == "CLOSE":
            self.angle = self.opened_to * (1 - soft_step(elapsed / SEQ["tilt_down_s"]))
            if elapsed >= SEQ["tilt_down_s"]:
                self.angle = 0.0
                self._enter("SHUT", t)
        elif self.phase == "SHUT":
            if not is_shut(d):
                self.shut_since = None
            elif self.shut_since is None:
                self.shut_since = t
            if self.shut_since is not None and t - self.shut_since >= SEQ["closed_hold_s"]:
                self.arm_from = arm
                self._enter("HOME", t)
            elif elapsed > 5.0:
                self._fail("the bin did not close")

    def _check(self, t, d, angle, speed, arm):
        if not is_docked(dock_error(trunk_pose(d), self.dock)):
            self._fail("not docked")
        elif speed > SEQ["max_trunk_speed_m_s"]:
            self._fail("the robot does not stand still")
        elif abs(angle) > SEQ["bin_closed_rad"]:
            self._fail("the bin was open")
        else:
            self.arm_from = arm
            self._enter("PARK", t)

    def _move_arm(self, t, elapsed, arm):
        target = np.array(SEQ["arm_park_q" if self.phase == "PARK" else "arm_home_q"])
        T = max(float(np.max(np.abs(self.arm_from - target))) / SEQ["arm_speed_rad_s"], 1e-3)
        self.arm = self.arm_from + soft_step(elapsed / T) * (target - self.arm_from)
        if elapsed >= T and np.max(np.abs(arm - target)) <= SEQ["arm_tol_rad"]:
            if self.phase == "PARK":
                self._enter("TIP", t)
            elif self.problem:
                self._fail(self.problem)
            else:
                self._enter("DONE", t)
        elif elapsed > SEQ["phase_timeout_factor"] * T + 2.0:
            self._fail("the arm did not arrive")


def is_shut(d):
    return abs(float(d.qpos[BIN_Q])) <= SEQ["bin_closed_rad"] and abs(float(d.qvel[BIN_V])) <= SEQ["bin_closed_rate_rad_s"]


class Touches:
    """Contacts that must not happen while the bin is tipped."""

    def __init__(self, m, cans):
        name = [m.geom(g).name or "" for g in range(m.ngeom)]
        self.robot = (m.body_rootid == m.body("trunk").id)[m.geom_bodyid]
        self.bin = np.array([n.startswith("bin_col") for n in name])
        self.station = np.array([n.startswith("station_") for n in name])
        self.can = np.isin(m.geom_bodyid, [m.body(n).id for n in cans])
        self.can_on_robot = self.robot_on_station = False

    def look(self, d):
        for k in range(d.ncon):
            c = d.contact[k]
            if c.dist > 0:
                continue
            for a, b in ((int(c.geom1), int(c.geom2)), (int(c.geom2), int(c.geom1))):
                self.can_on_robot |= bool(self.can[a] and self.robot[b] and not self.bin[b])
                self.robot_on_station |= bool(self.robot[a] and self.station[b])


def run_unload(m, d, controller, stored, cans, station, limits, step, kinematic=False):
    """stored: cans in the bin. cans: all cans of the scene. station: dict(xy, yaw, z). -> result dict with a verdict."""
    mujoco.mj_kinematics(m, d)
    controller.arm_target = d.qpos[ARM].copy()
    address = {n: free_joint(m, n)[0] for n in stored}
    sequence = TipSequence(dock_beside(station["xy"], station["yaw"]))
    touches, trunk = Touches(m, cans), m.body("trunk").id
    before, after = {n: RestWatch() for n in stored}, {n: RestWatch() for n in stored}
    start, wall = float(d.time), time.monotonic()
    phase, since, stop, ready, torque = "STAND", start, None, True, 0.0
    for i in range(int(limits["max_sim_steps"])):
        t, R = float(d.time), d.xmat[trunk].reshape(3, 3).copy()
        tilt = math.acos(max(-1.0, min(1.0, R[2, 2])))
        x, y, z = (float(v) for v in d.xpos[trunk])
        if tilt > SEQ["max_trunk_tilt_rad"]:
            stop = "the robot tilts"
        elif z - z_at(x, y) < TRUNK_LOWEST:
            stop = "the robot sinks"
        elif time.monotonic() - wall > limits["max_wall_s"]:
            stop = "wall_time"
        if stop:
            break
        if phase == "STAND":
            for n, a in address.items():
                before[n].add(d, a, R)
            if t - start >= limits["stand_s"]:
                ready = all(can_in_bin(d, a, R) and before[n].at_rest() for n, a in address.items())
                if not ready and not kinematic:
                    break
                phase = "TIP"
        if phase == "TIP":
            sequence.step(t, d, tilt)
            if sequence.arm is not None:
                controller.arm_target = np.asarray(sequence.arm, float)
            if sequence.phase in ("DONE", "FAILED"):
                phase, since = "REST", t
        elif phase == "REST":
            for n, a in address.items():
                after[n].add(d, a)
            waited = t - since - limits["final_s"]
            if waited >= 0 and (waited >= EXTRA_REST or all(w.at_rest() for w in after.values())):
                phase = "END"
                break
        controller.control(d, 0.0, 0.0)
        hold_bin(m, d, sequence.angle)
        if i % SAMPLE_EVERY == 0:
            touches.look(d)
            torque = max(torque, abs(float(d.actuator_force[BIN_MOTOR])))
        step(m, d)
    if phase != "END" and stop is None and ready:
        stop = "step_budget"
    delivered, left = [], []
    for n, a in address.items():
        # The referee: the true position of the cans, read from the simulator.
        out = not can_in_bin(d, a) and after[n].at_rest() and in_station(d.qpos[a : a + 3], station["xy"], station["yaw"], station["z"])
        (delivered if out else left).append(n)
    checks = dict(
        bin_emptied_and_shut=sequence.phase == "DONE" and is_shut(d),
        bin_motor_not_overloaded=torque <= BIN_TORQUE_MAX,
        standing=float(np.linalg.norm(d.qvel[:3])) <= SEQ["max_trunk_speed_m_s"],
        station_not_touched=not touches.robot_on_station,
        cans_at_rest_before=ready,
        cans_in_the_station=not left,
        cans_only_touched_the_bin=not touches.can_on_robot,
    )
    if kinematic:  # the stand-in for the simulator tips the bin but no can falls
        checks = {k: checks[k] for k in ("bin_emptied_and_shut",)}
    failed = next((k for k, ok in checks.items() if not ok), None)
    verdict = f"STOPPED:{stop}" if stop else "PASS" if failed is None else f"FAIL:{failed}"
    return dict(
        verdict=verdict,
        stop=[stop] if stop else None,
        problem=sequence.failed,
        delivered=delivered,
        left=left,
        t_start=start,
        t_end=float(d.time),
    )
