"""One grasp from start to end: look at the can, pick it up, put it in the bin, bring the arm back.

The loop asks the current stage for the wanted arm and jaw angles, drives the motors, takes one simulation step and checks
every limit. One crossed limit ends the mission. Refusals are different: if a check says no before anything has gone wrong, the arm
returns to its first pose and the result says so, and the mission may try again.
"""

import math
import time
from dataclasses import dataclass

import mujoco
import numpy as np

from grasping.arm_drive import ArmDrive
from grasping.bin_scene import BinScene
from grasping.collector import UNDO, Collector
from grasping.kinematics import JAW_REST
from grasping.path_checker import FIXED_PADS
from grasping.place import Retract, SettleWatch, Store, choose_place
from grasping.plan import PlanError
from grasping.put_down import PutDown, Retreat
from grasping.touch import FORCE_LONG, FORCE_MAX, FORCE_SUM_MAX, GRIP_MIN, SLIP_MAX, SLIP_SPEED_MAX
from robot.bin import can_in_bin
from robot.state import ARM, BASE_QUAT, BIN_MOTOR, FEET, JAW, JAW_KP, beyond_limits, free_joint, hinge_limits, rotation, tilt_deg
from walking.forest_map import z_at
from walking.safety import Limits, SafetyMonitor

HELD = ("HOLD", "LIFT", "LIFT_HOLD", "TRANSFER", "LINK", "LOWER", "ARRIVE")  # both pads must hold the can
LETTING_GO = ("RELEASE", "SETTLE", "DONE")  # the can may touch arm and bin
PAD_DEPTH_MAX = 0.003  # m the pads may press into the can
FLOOR_PRESS_MAX = 3.5 * 0.013 * 9.81  # N, 3.5 times the weight of a can: more means the gripper presses it into the ground
ROLL_MAX = 0.004  # m


@dataclass
class Retries:
    """How often one mission may put a can down or retreat from a failed attempt."""

    put_downs: int = 3
    retreats: int = 4
    loose_seats: int = 7


class Sensors:
    """Reads one simulation step: forces on the pads, contacts that must not happen, and the limits of the body.

    Most of this comes straight from the simulator and is exact: the force of every contact, and the true pose of the can, from which
    `slip` is computed. A real gripper would need force and tactile sensors for it, and would measure less well.
    """

    def __init__(self, m, d, can, stored, limits, read_force):
        self.m, self.limits, self.read_force = m, limits, read_force
        trunk, self.link = m.body("trunk").id, m.body("link06").id
        body_of, name = m.geom_bodyid, [m.geom(g).name or "" for g in range(m.ngeom)]
        self.can, self.can_address = m.body(can).id, free_joint(m, can)[0]
        self.stored = {m.body(n).id: free_joint(m, n)[0] for n in stored}
        self.body_of = body_of
        self.robot = (m.body_rootid == trunk)[body_of]
        self.arm = np.array([self._below(int(b), m.body("link00").id) for b in body_of])
        self.bin = np.array([n.startswith("bin_col") for n in name])
        box = int(mujoco.mjtGeom.mjGEOM_BOX)
        self.fixed_pad = {g for g in range(m.ngeom) if name[g] in FIXED_PADS or (body_of[g] == self.link and m.geom_type[g] == box)}
        self.moving_pad = {m.geom("wedge_pad").id}
        self.feet, self.ground = {m.geom(n).id for n in FEET}, m.geom("terrain").id
        self.joints = hinge_limits(m)
        self.monitor = SafetyMonitor(m.nu, float(m.opt.timestep), Limits(**limits["safety"]))
        self.forces, self.slip, self.max_slip, self.in_link = np.zeros(2), 0.0, 0.0, []
        self.held_from = None  # pose of the can in the gripper when the hold began
        self.can_on_ground = self.supported = 0.0
        self.long, self.steps, self.standing = np.zeros(2, int), 0, False

    def _below(self, b, root):
        while b > 0:
            if b == root:
                return True
            b = int(self.m.body_parentid[b])
        return False

    def can_in_gripper(self, d):
        return d.xmat[self.link].reshape(3, 3).T @ (d.qpos[self.can_address : self.can_address + 3] - d.xpos[self.link])

    def slip_speed(self):
        return float(np.linalg.norm(self.in_link[-1] - self.in_link[-51]) / 0.1) if len(self.in_link) > 50 else 0.0

    def _contacts(self, d, phase, retracting):
        m, force = self.m, np.zeros(6)
        self.forces = np.zeros(2)
        pressed = self.can_on_ground = self.supported = deepest = pad_depth = 0.0
        ok, on_bin = True, 0
        count = dict(ground=0, itself=0, static_body=0, static_foot=0, litter=0)
        feet = set()
        for k in range(d.ncon):
            c = d.contact[k]
            if c.efc_address < 0:
                continue
            self.read_force(m, d, k, force)
            ok &= bool(np.isfinite(force).all())
            push = abs(float(force[0]))
            a, b = int(c.geom1), int(c.geom2)
            bodies = int(self.body_of[a]), int(self.body_of[b])
            deepest = max(deepest, -float(c.dist))
            if self.can in bodies:
                other_geom, other_body = (b, bodies[1]) if bodies[0] == self.can else (a, bodies[0])
                if other_geom == self.ground:
                    self.can_on_ground += push
                    # The solver sometimes reports the lower side of a thin contact as the upper one; such a contact pulls.
                    up = float(c.frame[2]) * (1.0 if bodies[1] == self.can else -1.0)
                    pressed += -push if up < -0.9 else push
                elif self.bin[other_geom] or other_body in self.stored:
                    self.supported += push
            ra, rb = bool(self.robot[a]), bool(self.robot[b])
            if ra and rb:
                on_bin += bool(self.bin[a] or self.bin[b])
                count["itself"] += not (self.arm[a] and self.arm[b])
                continue
            if not (ra or rb):
                continue
            mine, other = (a, b) if ra else (b, a)
            if other == self.ground:
                if mine in self.feet:
                    feet.add(mine)
                else:
                    count["ground"] += 1
            elif int(self.body_of[other]) == self.can:
                if mine in self.fixed_pad or mine in self.moving_pad:
                    self.forces[0 if mine in self.fixed_pad else 1] += float(force[0])
                    pad_depth = max(pad_depth, -float(c.dist))
                else:
                    in_bin = self.bin[mine] and (phase in LETTING_GO or retracting)
                    count["litter"] += not (in_bin or (self.arm[mine] and phase in LETTING_GO))
            elif not (int(self.body_of[other]) in self.stored and self.bin[mine]):
                count["static_foot" if mine in self.feet else "static_body"] += 1
        return ok, pressed, deepest, pad_depth, on_bin, count, feet

    def step(self, d, request, phase, arm_target, seeking, retracting):
        """-> names of the limits that were crossed in this step."""
        m = self.m
        ok, pressed, deepest, pad_depth, on_bin, count, feet = self._contacts(d, phase, retracting)
        R = rotation(d.qpos[BASE_QUAT])
        tilt = tilt_deg(R)
        self.standing = tilt <= 10 and len(feet) == 4
        most = 0.999 * np.max(np.abs(m.actuator_ctrlrange), axis=1)
        at_limit = (np.abs(request) >= most) | (np.abs(d.actuator_force) >= most)
        at_limit[BIN_MOTOR] = abs(float(d.actuator_force[BIN_MOTOR])) >= 0.999 * float(m.actuator_forcerange[BIN_MOTOR, 1])
        values = (d.qpos, d.qvel, d.qacc, request, d.actuator_force, d.qfrc_actuator, d.qfrc_bias, self.forces)
        bad = self.monitor.update(
            t=float(d.time),
            finite=ok and all(np.isfinite(v).all() for v in values),
            warnings=int(np.sum(d.warning.number)),
            height_above_terrain=float(d.qpos[2]) - z_at(float(d.qpos[0]), float(d.qpos[1])),
            upright_cos=float(R[2, 2]),
            tilt_deg=tilt,
            solver_capped=bool(d.solver_niter[0] >= m.opt.iterations),
            penetration=deepest,
            speed_xy=float(np.linalg.norm(d.qvel[:2])),
            yaw_rate=float(d.qvel[5]),
            saturated=at_limit,
            joint_excess=beyond_limits(d, self.joints),
            n_nonfoot_terrain=count["ground"],
            n_self=count["itself"],
            n_feet=len(feet),
            n_static_body=count["static_body"],
            n_static_foot=count["static_foot"],
            n_litter=count["litter"],
            inside_map=bool(np.linalg.norm(d.qpos[:2] - self.limits["centre_xy"]) < self.limits["radius_m"]),
        )
        self.long = np.where(self.forces > FORCE_LONG, self.long + 1, 0)
        hips = np.abs(d.qpos[[7, 10, 13, 16]])
        rules = dict(
            arm_against_bin=on_bin > 0,
            robot_touched_something=any(count.values()),
            can_left_the_bin=self.steps % 5 == 0 and not all(can_in_bin(d, a, R) for a in self.stored.values()),
            arm_does_not_follow=d.time >= 2 and np.max(np.abs(d.qpos[ARM] - arm_target)) > 0.05,
            fixed_pad_touched_too_early=self.forces[0] > 0 and not (phase in ("CLOSE", *HELD, *LETTING_GO) or seeking),
            moving_pad_touched_too_early=self.forces[1] > 0 and phase not in ("CLOSE", *HELD, *LETTING_GO),
            hips_too_far_out=np.max(hips[:2]) > 0.44 or np.max(hips) >= 0.586,
            pads_pressed_too_long=np.max(self.long) > 5,
            pads_pressed_too_hard=self.forces.sum() > FORCE_SUM_MAX or np.max(self.forces) > FORCE_MAX,
            pads_too_deep=pad_depth > PAD_DEPTH_MAX,
            can_pressed_into_the_ground=phase in ("APPROACH", "CLOSE", "HOLD") and pressed > FLOOR_PRESS_MAX,
        )
        self.steps += 1
        if self.held_from is not None:
            now = self.can_in_gripper(d)
            self.slip = float(np.linalg.norm(now - self.held_from))
            if phase in HELD:
                self.in_link.append(now)
                self.max_slip = max(self.max_slip, self.slip)
                rules["can_slipped"] = self.slip > SLIP_MAX
                rules["can_slips_too_fast"] = self.slip_speed() > SLIP_SPEED_MAX
                rules["grip_too_weak"] = np.min(self.forces) < GRIP_MIN
        return bad + [name for name, crossed in rules.items() if crossed]


class Grasp:
    def __init__(self, m, d, controller, eyes, can, stored, limits, config, retries, read_force):
        self.m, self.d, self.config, self.limits, self.retries = m, d, config, limits, retries
        self.can, self.stored, self.controller, self.eyes = can, list(stored), controller, eyes
        self.sensors = Sensors(m, d, can, stored, limits, read_force)
        self.drive = ArmDrive(m, config["arm"])
        self.start = float(d.time)
        self.first_pose = d.qpos[ARM.start : JAW + 1].copy()
        self.q, self.jaw = d.qpos[ARM].copy(), JAW_REST
        self.phase, self.since = "STAND", self.start
        self.events = []
        self.looks, self.last_look = [], -1.0
        self.collector = self.store = self.retract = self.settle = self.place = None
        self.jaw_touch, self.pressed, self.touch_point = None, False, None
        self.refusal, self.loose_seat, self.success = None, False, False
        controller.arm_target = self.q.copy()

    def _enter(self, phase):
        if phase != self.phase:
            self.phase, self.since = phase, float(self.d.time)
            self.events.append((round(self.since, 3), phase))

    def _tool_speed(self):
        d, link = self.d, self.sensors.link
        point, _ = self.collector.arm.pinch(d.qpos, d.qpos[ARM], float(d.qpos[JAW]))
        jac = np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, d, jac, None, point, link)
        return float(np.linalg.norm(jac @ d.qvel))

    # ---- the stages of a grasp ------------------------------------------------------------------------------------------
    def plan_step(self):
        """Decide the wanted arm and jaw angles for the next step. Returns True when the grasp is over."""
        t = float(self.d.time)
        if self.phase == "STAND" and t - self.since >= self.config["stand_s"]:
            self._enter("PERCEIVE")
        if self.phase == "PERCEIVE" and t - self.last_look >= 0.2:
            self._look(t)
        if self.collector is not None and self.store is None:
            self._collect(t)
        if self.store is not None and self.retract is None and self._put_away(t):
            return True
        return self.retract is not None and self._bring_back(t)

    def _look(self, t):
        self.last_look = t
        found = self.eyes.perceive()
        away = [float(np.linalg.norm(np.asarray(x.world_xyz)[:2] - self.d.qpos[:2])) for x in found]
        near = [x for x, r in zip(found, away) if x.class_guess == "can" and 0.35 < r < 0.85]
        self.looks += near[:1]
        if len(self.looks) >= 3:
            centre, axis = self.target()
            grip = self.config["grip"]
            self.collector = Collector(self.m, self.d, centre, axis, self.can, self.stored, grip)
            self.height = float(self.d.qpos[self.sensors.can_address + 2])
            self._enter("APPROACH")
        elif t - self.since > 3.0:
            raise RuntimeError("the can was not seen from here")

    def target(self):
        """Middle and direction of the can from the last three looks, which must agree."""
        P = np.array([x.world_xyz for x in self.looks[-3:]])
        A = np.array([x.axis for x in self.looks[-3:]])
        if np.max(np.linalg.norm(P - P.mean(0), axis=1)) > 0.015:
            raise RuntimeError("the looks at the can disagree")
        axis = np.linalg.eigh(A.T @ A)[1][:, -1]
        if np.min(np.abs(A @ axis)) < math.cos(math.radians(10)):
            raise RuntimeError("the looks at the can disagree about its direction")
        return np.median(P, axis=0), axis

    def _collect(self, t):
        c, s, d = self.collector, self.sensors, self.d
        rise = float(d.qpos[s.can_address + 2]) - self.height
        self.q, self.jaw = c.update(s.forces, s.slip, s.slip_speed(), rise, self.eyes.perceive)
        phase, angle, grip = c.step_name, float(d.qpos[JAW]), self.config["grip"]
        if phase == "CLOSE" and self.jaw_touch is None and angle >= grip["slow_from_jaw_rad"]:
            self.jaw = min(self.jaw, angle + grip["slow_Nm"] / JAW_KP)  # the last bit of closing is gentle
        self.pressed |= s.forces[1] > 0
        if self.pressed and phase in ("CLOSE", "HOLD"):
            self.jaw = min(self.jaw, angle + grip["ground_Nm"] / JAW_KP)  # hold lightly while the can lies on the ground
        if c.failed:
            self._retreat(t)
        self._enter(phase)
        if phase == "HOLD" and s.held_from is None:
            s.held_from = s.can_in_gripper(d)
            self.held = self._held_can()
        if c.done:
            self._choose_place(t)

    def _retreat(self, t):
        """The attempt failed. If the jaw does not hold the can yet, go back up and leave it where it is."""
        c = self.collector
        allowed = UNDO.get(c.failed) is not None and self.retries.retreats > 0
        if not allowed:
            raise RuntimeError(c.failed)
        try:
            self.store = Retreat(t, c)
        except PlanError as error:
            raise RuntimeError(f"{c.failed} (no way back: {error})") from error
        self.retries.retreats -= 1

    def _held_can(self):
        """Pose of the can in the gripper. Closing the jaw rolls the can along the ground by a few millimetres."""
        p, R = self.collector.held_can()
        if self.touch_point is None:
            return p, R
        q = self.d.qpos
        now, turn = self.collector.arm.pinch(q, q[ARM], float(q[JAW]))
        side = np.cross([0.0, 0.0, 1.0], self.collector.plan.axis)
        side /= np.linalg.norm(side)
        rolled = side * float(side @ (now - self.touch_point))
        if np.linalg.norm(rolled) > ROLL_MAX:
            raise RuntimeError("the can rolled too far while the jaw closed")
        return p + turn.T @ rolled, R

    def _choose_place(self, t):
        c, d = self.collector, self.d
        jaw, limit = float(d.qpos[JAW]), self.start + self.config["time_s"]
        seat = self.config["seat"]
        loose = seat["mm_per_rad"] * c.anchor + seat["mm"] >= seat["far_out_mm"]  # the can sits near the tips of the jaw
        scene = BinScene(self.m, d, self.can, self.stored, self.held, jaw)
        scene.press_against_pad(d.qpos[ARM].copy())
        loose = loose and self.retries.loose_seats > 0 and self._can_be_put_down(jaw)
        self.place = choose_place(scene, c.q, self.config["carry"]["path"])
        if self.place is None or loose:
            if self.place is not None:
                self.retries.loose_seats -= 1
                self.loose_seat = True
            if self.retries.put_downs <= 0:
                raise RuntimeError("no safe place for the can, and it may not be put down again")
            self.store = PutDown(t, c)
            self.retries.put_downs -= 1
        else:
            until = min(limit - self.config["time_margin_s"], t + self.config["carry_s"])
            self.store = Store(t, c.q, c.anchor, self.place, self.config["carry"], until - t, limit - 0.3 - t)
        self._enter(self.store.phase)

    def _can_be_put_down(self, jaw):
        a, b, _ = self.collector.path
        try:
            self.collector.plan.check("LIFT", self.d.qpos.copy(), a, b, jaw, jaw)
        except PlanError:
            return False
        return True

    def _put_away(self, t):
        d, s = self.d, self.sensors
        self.q, self.jaw = self.store.update(t, d.qpos[ARM].copy(), float(d.qpos[JAW]), s.forces, self._tool_speed())
        self._enter(self.store.phase)
        if self.store.gives_back_can:
            return self.store.done
        if self.phase in LETTING_GO:
            self.settle = self.settle or SettleWatch(t)
            self.settle.update(t, self._can_speed(), can_in_bin(d, s.can_address), s.can_on_ground > 0)
            if self.store.done and self.settle.done:
                if self.settle.state != "at rest" or not self._can_is_stored():
                    return True
                home = self.m.key("home").qpos[ARM]
                self.retract = Retract(t, self.place, home, self.config["retract"])
                self._enter(self.retract.phase)
        return False

    def _bring_back(self, t):
        self.q, self.jaw = self.retract.update(t, self.d.qpos[ARM].copy(), self._tool_speed())
        self._enter(self.retract.phase)
        if self.retract.done:
            home = self.m.key("home").qpos[ARM]
            self.success = self._can_is_stored() and float(np.max(np.abs(self.d.qpos[ARM] - home))) <= 0.05
        return self.retract.done

    def _can_speed(self):
        v = free_joint(self.m, self.can)[1]
        return float(np.linalg.norm(self.d.qvel[v : v + 3]))

    def _can_is_stored(self):
        """The referee: the true position of the cans, read from the simulator."""
        s = self.sensors
        inside = all(can_in_bin(self.d, a) for a in (s.can_address, *s.stored.values()))
        return bool(inside and s.supported > 0 and self._can_speed() <= 0.02 and s.can_on_ground == 0 and s.standing)

    # ---- one step of the simulation -------------------------------------------------------------------------------------
    def simulate(self, step):
        """Drive the motors for one step. -> names of the limits that were crossed."""
        m, d, s = self.m, self.d, self.sensors
        early = self.collector is not None and self.phase == "APPROACH"
        if self.drive.note_touch(np.max(s.forces)) and self.collector is not None:
            self.touch_point = self.collector.arm.pinch(d.qpos, d.qpos[ARM], float(d.qpos[JAW]))[0]
        free = early and self.collector.phase != "SEEK"
        lifted = self.phase not in ("APPROACH", "CLOSE", "HOLD")
        self.drive.command(d, self.controller, self.q, self.jaw, free, lifted)
        request = d.ctrl.copy()
        if not all(np.isfinite(v).all() for v in (request, d.qpos, d.qvel, d.qacc)):
            return ["not_a_number"]
        if np.any(request < m.actuator_ctrlrange[:, 0] - 1e-9) or np.any(request > m.actuator_ctrlrange[:, 1] + 1e-9):
            return ["motor_request_out_of_range"]
        step(m, d)
        mujoco.mj_kinematics(m, d)
        bad = s.step(d, request, self.phase, self.q, early and self.collector.phase == "SEEK", self.retract is not None)
        if self.phase == "CLOSE" and s.forces[1] > 0 and self.jaw_touch is None:
            self.jaw_touch = float(d.qpos[JAW])
        return bad

    def run(self, step):
        stop, wall = ["step_budget"], time.monotonic()
        try:
            for _ in range(int(self.limits["max_sim_steps"])):
                if time.monotonic() - wall > self.limits["max_wall_s"]:
                    stop = ["wall_time"]
                    break
                if self.plan_step():
                    stop = None
                    break
                bad = self.simulate(step)
                if bad:
                    stop = bad
                    break
        except PlanError as error:  # refused before the arm moved
            stop, self.refusal = None if self.phase == "PERCEIVE" else [str(error)], str(error)
        except (ValueError, RuntimeError) as error:
            stop = [str(error)]
        if stop is None and self.store is not None and self.store.gives_back_can:
            self.refusal = self.collector.failed or "the can was put down again"
        return self._result(stop)

    def _result(self, stop):
        verdict = "STOPPED:" + stop[0] if stop else "PASS" if self.success else "FAIL"
        if self.refusal and not stop:
            verdict = "REFUSED"
        moved = float(np.max(np.abs(self.d.qpos[ARM.start : JAW + 1] - self.first_pose)))
        return dict(
            verdict=verdict,
            stop=stop,
            refusal=self.refusal if not stop else None,
            loose_seat=self.loose_seat,
            arm_back=moved <= 0.02,
            target=None if len(self.looks) < 3 else self.target(),
            max_slip_mm=round(1000 * self.sensors.max_slip, 3),
            phases=self.events,
            t_start=self.start,
            t_end=float(self.d.time),
        )


def run_grasp(m, d, controller, eyes, can, stored, limits, config, retries, step, read_force=mujoco.mj_contactForce):
    """eyes: looks with the cameras (see seeing/perception.py). can: name of the can to take. stored: cans in the bin.
    limits: dict(max_sim_steps, max_wall_s, centre_xy, radius_m, safety). -> result dict with a verdict."""
    return Grasp(m, d, controller, eyes, can, stored, limits, config, retries, read_force).run(step)
