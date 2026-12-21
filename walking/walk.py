"""Run one walk: the supervisor decides, the controller moves the legs, the safety limits watch every simulation step."""

import json
import math
import time

import mujoco
import numpy as np

from robot.bin import RestWatch, can_in_bin, dock_error, is_docked
from robot.paths import GRASP_ENVELOPE
from robot.state import (
    ARM,
    BIN_CFG,
    BIN_MOTOR,
    BIN_Q,
    FEET,
    JAW,
    beyond_limits,
    free_joint,
    hinge_limits,
    hold_bin,
    rotation,
    tilt_deg,
    trunk_pose,
)
from walking.contacts import ContactSorter
from walking.forest_map import z_at
from walking.geometry import in_box, relative
from walking.safety import Limits, SafetyMonitor

STATIC = ("TREE_", "ROCK_", "LOG_", "STUMP_", "COL_", "BOUNDARY_")  # names of the solids of the forest


class GraspEnvelope:
    """The places of a can in front of the robot from which a grasp was planned successfully (a table on a grid)."""

    def __init__(self):
        rows = json.loads(GRASP_ENVELOPE.read_text())["rows"]
        self.ok = {(round(r["x"], 3), round(r["y"], 3), round(r["yaw_deg"])): r["ok"] for r in rows}
        self.axes = [sorted({k[i] for k in self.ok}) for i in range(3)]

    def __contains__(self, place):
        """place = (forward, left, angle in degrees)."""
        if not all(grid[0] <= v <= grid[-1] for v, grid in zip(place, self.axes)):
            return False
        return bool(self.ok.get(tuple(min(grid, key=lambda u: abs(u - v)) for v, grid in zip(place, self.axes)), False))


class Watch:
    """Everything that is checked after each simulation step of a walk."""

    def __init__(self, m, limits, cans, stored):
        self.m, self.cans, self.stored = m, cans, {n: free_joint(m, n)[0] for n in stored}
        self.walk_limits = limits["walk"]
        self.monitor = SafetyMonitor(m.nu, float(m.opt.timestep), Limits(**limits["safety"]))
        self.contacts = ContactSorter(m)
        self.robot = set(np.flatnonzero(self.contacts.robot).tolist())
        names = [m.geom(g).name or "" for g in range(m.ngeom)]
        self.station = {g for g, n in enumerate(names) if n.startswith("station_")}
        self.solids = {g for g, n in enumerate(names) if n.startswith(STATIC)}
        self.bin_walls = {g for g in self.robot if names[g].startswith("bin_col")}
        bodies = {m.body(n).id: n for n in cans}
        self.can_geoms = {g: bodies[int(b)] for g, b in enumerate(m.geom_bodyid) if int(b) in bodies}
        self.joints = hinge_limits(m)
        self.rest = {n: RestWatch() for n in stored}
        self.lost = {}  # stored cans that left the bin, with the time

    def _touching(self, d):
        """Steps of the body and of the feet against solids, and contacts that end a walk at once."""
        body = foot = 0
        hard = set()
        for k in range(d.ncon):
            c = d.contact[k]
            if c.dist > 0:
                continue
            for a, b in ((int(c.geom1), int(c.geom2)), (int(c.geom2), int(c.geom1))):
                if a not in self.robot:
                    continue
                if b in self.solids:
                    foot += a in self.contacts.feet
                    body += a not in self.contacts.feet
                elif b in self.station:
                    hard.add("touched_station")
                elif b in self.can_geoms and not (self.can_geoms[b] in self.stored and a in self.bin_walls):
                    hard.add("touched_can")
        return body, foot, hard

    def step(self, d, request, i):
        """-> names of the limits that were crossed in this step."""
        m, t = self.m, float(d.time)
        R = rotation(d.qpos[3:7])
        if i % 5 == 0:
            for n, a in self.stored.items():
                self.rest[n].add(d, a, R)
        feet, on_ground, on_itself, deepest = self.contacts.classify(d)
        static_body, static_foot, hard = self._touching(d)
        lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
        force = d.actuator_force
        at_limit = (request < lo) | (request > hi) | (force <= lo + 1e-8) | (force >= hi - 1e-8)
        bin_range = m.actuator_forcerange[BIN_MOTOR]
        at_limit[BIN_MOTOR] = not bin_range[0] + 1e-8 < force[BIN_MOTOR] < bin_range[1] - 1e-8
        x, y = float(d.qpos[0]), float(d.qpos[1])
        tilt = tilt_deg(R)
        bad = self.monitor.update(
            t=t,
            finite=all(np.isfinite(v).all() for v in (d.qpos, d.qvel, request, force)),
            warnings=int(np.sum(d.warning.number)),
            height_above_terrain=float(d.qpos[2]) - z_at(x, y),
            upright_cos=float(R[2, 2]),
            tilt_deg=tilt,
            solver_capped=bool(d.solver_niter[0] >= m.opt.iterations),
            penetration=deepest,
            speed_xy=float(np.linalg.norm(d.qvel[:2])),
            yaw_rate=float(d.qvel[5]),
            saturated=at_limit,
            joint_excess=beyond_limits(d, self.joints),
            n_nonfoot_terrain=on_ground,
            n_self=on_itself,
            n_feet=len(feet),
            n_static_body=static_body,
            n_static_foot=static_foot,
            n_litter=0,  # only for grasping; while walking, touching a can ends the mission at once (see `_touching`)
            inside_map=in_box((x, y), self.walk_limits["bounds"], -self.monitor.L.map_margin_m),
        )
        if tilt > self.walk_limits["trunk_tilt_stop_deg"]:
            bad.append("trunk_tilt_while_walking")
        if abs(d.qpos[BIN_Q]) > BIN_CFG["sequence"]["walk_stop_bin_rad"]:
            bad.append("bin_open_while_walking")
        bad += sorted(hard)
        if i % 5 == 0 or bad:
            for n, a in self.stored.items():
                if not can_in_bin(d, a, R):
                    bad.append("can_left_the_bin")
                    self.lost.setdefault(n, t)
        return sorted(set(bad))


def _judge(m, d, sup, watch, envelope, stop, kinematic):
    """Compare the end of the walk with what it was for.

    This is the referee, not the robot: it reads the true position of the cans from the simulator. Its verdict also decides what
    happens next. A can that does not really lie where the arm can take it is not grasped, even if the cameras say it does.
    """
    mujoco.mj_kinematics(m, d)
    pose, R = trunk_pose(d), rotation(d.qpos[3:7])
    feet = set(FEET) if kinematic else watch.contacts.classify(d)[0]
    standing = tilt_deg(R) <= 10.0 and len(feet) == 4 and float(np.linalg.norm(d.qvel[:3])) <= 0.05
    kept = not watch.lost and all(can_in_bin(d, a, R) for a in watch.stored.values())
    checks = dict(no_stop=stop is None, finished=sup.phase == "DONE", standing=standing)
    facts = dict(pose=list(pose))
    if sup.mode == "APPROACH":
        name = None
        if sup.can is not None:
            away = {n: float(np.linalg.norm(d.xpos[m.body(n).id][:2] - np.asarray(sup.can[:2]))) for n in watch.cans}
            name = min(away, key=away.get)
            b = m.body(name).id
            axis = d.xmat[b].reshape(3, 3)[:, 2]
            x, y, angle = relative(pose, d.xpos[b][:2], math.atan2(axis[1], axis[0]))
            facts.update(can_name=name, can_error_m=away[name], can_relative=[x, y, math.degrees(angle)])
        checks.update(
            can_can_be_grasped=name is not None and tuple(facts["can_relative"]) in envelope,
            can_seen_at_the_end=sup.final_relative is not None,
            can_where_it_was_seen=name is not None and facts["can_error_m"] <= 0.05,
            cans_kept=kept,
        )
    else:
        error = None if sup.dock is None else dock_error(pose, sup.dock)
        facts.update(dock_error=None if error is None else list(error))
        checks.update(
            docked=error is not None and is_docked(error),
            cans_kept=kept,
            cans_at_rest=all(w.at_rest() for w in watch.rest.values()),
            arm_at_home=float(np.max(np.abs(d.qpos[ARM] - m.key("home").qpos[ARM]))) <= 0.05,
        )
    if kinematic:  # the stand-in for the simulator says nothing about standing still
        checks.pop("standing")
        checks.pop("cans_at_rest", None)
    return checks, facts


def run_walk(m, d, ctl, limits, sup, step, cans, stored=(), perception=None, envelope=None, jaw_rest=None, kinematic=False):
    """limits: dict(walk, safety). cans: all can bodies of the scene. stored: those in the bin. -> result dict."""
    ctl.arm_target, ctl.gripper_target = d.qpos[ARM].copy(), float(d.qpos[JAW])
    watch = Watch(m, limits, cans, stored)
    dt = float(m.opt.timestep)
    speed = yaw_rate = 0.0
    stop, t_start, wall = ["step_budget"], float(d.time), time.monotonic()
    for i in range(int(limits["walk"]["max_sim_steps"])):
        if ctl.step_num % 10 == 0:
            t, pose = float(d.time), trunk_pose(d)
            if sup.wants_perception(t):
                sup.perceive(t, pose, perception.perceive(), perception.last)
            speed, yaw_rate = sup.update(t, pose)
            if sup.phase in ("DONE", "FAILED"):
                stop = None
                break
        if jaw_rest is not None:  # the jaw returns to its rest position while the robot starts walking
            target, most = jaw_rest["target_rad"], jaw_rest["rate_rad_s"] * dt
            ctl.gripper_target += max(-most, min(most, target - ctl.gripper_target))
            sup.jaw_ready = ctl.gripper_target == target and abs(float(d.qpos[JAW]) - target) <= jaw_rest["ready_tol_rad"]
        ctl.control(d, speed, yaw_rate)
        hold_bin(m, d)
        request = d.ctrl.copy()
        step(m, d)
        bad = watch.step(d, request, i)
        if bad:
            stop = bad
            break
        if i % 500 == 0 and time.monotonic() - wall >= limits["walk"]["max_wall_s"]:
            stop = ["wall_time"]
            break
    checks, facts = _judge(m, d, sup, watch, envelope, stop, kinematic)
    failed = next((k for k, ok in checks.items() if not ok), None)
    verdict = "STOPPED:" + stop[0] if stop else ("PASS" if failed is None else "FAIL:" + failed)
    return dict(
        verdict=verdict,
        stop=stop,
        checks=checks,
        t_start=t_start,
        t_end=float(d.time),
        steps=i + 1,
        supervisor=sup.summary(),
        facts=facts,
    )
