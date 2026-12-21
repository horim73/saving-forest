"""A stand-in for the physics, to run through a whole mission in minutes and without a simulation.

Nothing here is physics. The robot glides over the ground exactly as commanded, the arm follows its commands with some lag, and a can
sticks to the gripper once both pads touch it. Cameras, maps, planning, checks and decisions are the real ones. A dry run shows that
the program works and what it decides; it says nothing about slipping, falling or walking.
"""

import math

import mujoco
import numpy as np

from robot.state import (
    ARM,
    ARM_V,
    BASE_QUAT,
    BIN_MOTOR,
    BIN_Q,
    BIN_V,
    FEET,
    JAW,
    JAW_KP,
    JAW_MOTOR,
    JAW_V,
    LEGS,
    free_joint,
    rotation,
    yaw_of,
)
from walking.forest_map import z_at

TRUNK_HEIGHT = 0.3408  # m above the ground
FOOT_DEPTH = 0.0005  # m the lowest foot is pressed into the ground, so that it counts as touching
REFIT_EVERY = 125  # steps between two fits of the legs to the ground
STATION_SPOTS = ((-0.15, -0.1), (0.15, -0.1), (-0.15, 0.1), (0.15, 0.1), (0.0, 0.0))


class PlainController:
    """Remembers the commands; no policy and no motors."""

    def __init__(self, model):
        home = model.key("home").qpos
        self.arm_target, self.gripper_target = home[ARM].copy(), float(home[JAW])
        self.step_num, self.command = 1, (0.0, 0.0)

    def control(self, d, speed=0.0, yaw_rate=0.0):
        self.command = (float(speed), float(yaw_rate))
        d.ctrl[:BIN_MOTOR] = 0
        self.step_num += 1


def turned(quat, angle):
    """Turn an orientation about the vertical."""
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.array([math.cos(angle / 2), 0, 0, math.sin(angle / 2)]), quat)
    return out


class DryRun:
    kinematic = True
    forward = staticmethod(mujoco.mj_fwdPosition)

    def __init__(self):
        self.ctl, self.stored, self.pose, self.placed = None, [], None, 0

    def controller(self, model):
        self.ctl = PlainController(model)
        return self.ctl

    def carry(self, stored):
        self.stored, self.pose = list(stored), None  # a new walk begins

    # ---- walking ------------------------------------------------------------------------------------------------------------
    def _start_walk(self, m, d):
        yaw, R = yaw_of(d.qpos[BASE_QUAT]), rotation(d.qpos[BASE_QUAT])
        self.pose, self.legs, self.riders = [float(d.qpos[0]), float(d.qpos[1]), yaw], None, []
        for n in self.stored:
            a = free_joint(m, n)[0]
            self.riders.append((a, R.T @ (d.qpos[a : a + 3] - d.qpos[:3]), d.qpos[a + 3 : a + 7].copy(), yaw))

    @staticmethod
    def _foot_gap(m, d, geom):
        p = d.geom_xpos[geom]
        return p[2] - m.geom_size[geom][0] - z_at(p[0], p[1])

    def _fit_legs(self, m, d):
        """Bend every leg until its foot just touches the ground: three nested grids over thigh and calf."""
        d.qpos[LEGS] = m.key("home").qpos[LEGS]
        mujoco.mj_kinematics(m, d)
        for foot in FEET:
            g = m.geom(foot).id
            calf = int(m.geom_bodyid[g])
            j = [int(m.jnt_qposadr[m.body_jntadr[b]]) for b in (int(m.body_parentid[calf]), calf)]
            at, best = (d.qpos[j[0]], d.qpos[j[1]]), None
            for wide_thigh, wide_calf, n in ((0.15, 0.3, 16), (0.02, 0.04, 8), (0.003, 0.006, 8)):
                for a in np.linspace(-wide_thigh, wide_thigh, n):
                    for b in np.linspace(-wide_calf, wide_calf, n):
                        d.qpos[j] = at[0] + a, at[1] + b
                        mujoco.mj_kinematics(m, d)
                        error = abs(self._foot_gap(m, d, g) + FOOT_DEPTH)
                        if best is None or error < best[0]:
                            best = (error, at[0] + a, at[1] + b)
                at = best[1:]
            d.qpos[j] = at
        self.legs = d.qpos[LEGS].copy()

    def walk_step(self, m, d):
        if self.pose is None:
            self._start_walk(m, d)
        dt, (speed, yaw_rate), (x, y, yaw) = m.opt.timestep, self.ctl.command, self.pose
        yaw += yaw_rate * dt
        x, y = x + speed * math.cos(yaw) * dt, y + speed * math.sin(yaw) * dt
        self.pose = [x, y, yaw]
        d.qpos[:7] = [x, y, TRUNK_HEIGHT + z_at(x, y), math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        if self.legs is None or int(d.time / dt) % REFIT_EVERY == 0:
            self._fit_legs(m, d)
        d.qpos[LEGS], d.qpos[JAW] = self.legs, self.ctl.gripper_target
        mujoco.mj_kinematics(m, d)
        d.qpos[2] -= min(self._foot_gap(m, d, m.geom(f).id) for f in FEET) + FOOT_DEPTH
        d.qvel[:] = 0
        d.qvel[0], d.qvel[1], d.qvel[5] = speed * math.cos(yaw), speed * math.sin(yaw), yaw_rate
        R, now = rotation(d.qpos[BASE_QUAT]), yaw_of(d.qpos[BASE_QUAT])
        for a, p, quat, yaw0 in self.riders:
            d.qpos[a : a + 3], d.qpos[a + 3 : a + 7] = d.qpos[:3] + R @ p, turned(quat, now - yaw0)
        d.time += dt
        mujoco.mj_fwdPosition(m, d)

    # ---- grasping and unloading ---------------------------------------------------------------------------------------------
    def grasp(self, can):
        stand_in = DryGrasp(self.ctl, can)
        return stand_in.step, stand_in.contact_force

    @staticmethod
    def unload_step(m, d):
        """Only the bin moves, a little behind its command."""
        dt, angle = m.opt.timestep, d.qpos[BIN_Q]
        new = angle + (d.ctrl[BIN_MOTOR] - angle) * (dt / 0.15)
        d.qvel[BIN_V], d.qpos[BIN_Q] = (new - angle) / dt, new
        d.time += dt
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)

    def delivered(self, m, d, cans, station):
        """Put the tipped cans into the station, five per layer."""
        for n in cans:
            a, (dx, dy) = free_joint(m, n)[0], STATION_SPOTS[self.placed % 5]
            x, y = station["xy"]
            d.qpos[a : a + 3] = [x + dx, y + dy, station["z"] + 0.053 + 0.07 * (self.placed // 5)]
            self.placed += 1
        mujoco.mj_fwdPosition(m, d)


class DryGrasp:
    """The robot stands and sways a little; the arm lags behind its command and stops short of it because of friction."""

    SWAY_AFTER, SWAY_M_S, SWAY_RAD_S = 20.0, 7e-5, 1.2e-4

    def __init__(self, controller, can):
        self.ctl, self.can, self.base = controller, can, None
        self.touched_at = self.jaw_stop = self.stopped_at = self.held = None
        self.pressed, self.falling, self.released = 0.0, 0.0, False

    def _start(self, m, d):
        mujoco.mj_fwdPosition(m, d)
        self.base, self.legs, self.start = d.qpos[:7].copy(), d.qpos[LEGS].copy(), float(d.time)
        self.a = free_joint(m, self.can)[0]
        self.link, self.pad = m.body("link06").id, m.geom("wedge_pad").id
        self.geom, self.lowest_jaw = m.geom(self.can + "_geom").id, m.jnt_range[m.joint("jointGripper").id][0]
        self.mass = np.zeros((m.nv, m.nv))
        name = [m.geom(g).name or "" for g in range(m.ngeom)]
        self.fixed = {g for g in range(m.ngeom) if "GripperStator" in name[g] or m.geom_bodyid[g] == self.link}
        self.carries = {g for g in range(m.ngeom) if name[g] == "terrain" or name[g].startswith(("bin_col", "can_"))}

    def _sway(self, d):
        if self.stopped_at is None and self.jaw_stop is not None:
            self.stopped_at = d.time
        t = max(0.0, min(d.time, self.stopped_at or d.time) - self.start - self.SWAY_AFTER)
        yaw = yaw_of(self.base[BASE_QUAT])
        d.qpos[:3] = self.base[:3] + t * self.SWAY_M_S * np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        d.qpos[BASE_QUAT], d.qpos[LEGS] = turned(self.base[BASE_QUAT], t * self.SWAY_RAD_S), self.legs

    def _move_arm(self, m, d):
        wanted_jaw = d.qpos[JAW] + (d.ctrl[JAW_MOTOR] + d.qvel[JAW_V]) / JAW_KP
        mujoco.mj_fullM(m, d, self.mass)
        stiff, error = 1 + np.diag(self.mass)[ARM_V], self.ctl.arm_target - d.qpos[ARM]
        push = stiff * 100.0 * np.abs(error) - m.dof_frictionloss[ARM_V]
        speed = np.where(push > 0, push * np.sign(error) / (stiff * 10.0 + m.dof_damping[ARM_V]), 0.0)
        d.qpos[ARM] += speed * m.opt.timestep
        jaw = float(np.clip(d.qpos[JAW] + np.clip(wanted_jaw - d.qpos[JAW], -0.002, 0.002), self.lowest_jaw, 0.0))
        if self.jaw_stop is not None and not self.released:
            jaw = min(jaw, self.jaw_stop)
        d.qpos[JAW] = jaw
        return jaw

    def step(self, m, d):
        if self.base is None:
            self._start(m, d)
        a = self.a
        self._sway(d)
        jaw = self._move_arm(m, d)
        if self.held is not None and not self.released:
            mujoco.mj_kinematics(m, d)
            R, quat = d.xmat[self.link].reshape(3, 3), np.zeros(4)
            mujoco.mju_mat2Quat(quat, (R @ self.held[1]).ravel())
            d.qpos[a : a + 3], d.qpos[a + 3 : a + 7] = d.xpos[self.link] + R @ self.held[0], quat
            self.released = jaw < -1.2
        elif self.released:
            self.falling += 9.81 * m.opt.timestep
            d.qpos[a + 2] -= self.falling * m.opt.timestep
        d.qvel[:], d.qacc[:] = 0, 0
        d.time += m.opt.timestep
        mujoco.mj_fwdPosition(m, d)
        self._touch(m, d, jaw)

    def _touch(self, m, d, jaw):
        a, fixed, moving, lift = self.a, False, False, 0.0
        self.pressed = 0.0
        for k in range(d.ncon):
            c = d.contact[k]
            pair = {int(c.geom1), int(c.geom2)}
            if self.geom not in pair or c.dist >= 0:
                continue
            other = (pair - {self.geom}).pop()
            if other == self.pad:
                moving, self.pressed = True, max(self.pressed, -float(c.dist))
            elif other in self.fixed:
                fixed = True
            if self.released and other in self.carries:
                lift = max(lift, -float(c.dist))
        if lift > 0:  # the falling can lands
            self.falling = 0.0
            d.qpos[a + 2] += lift - 1e-4
            mujoco.mj_fwdPosition(m, d)
        if moving and self.jaw_stop is None:
            self.jaw_stop = jaw + 0.01
        if fixed and self.stopped_at is None:
            self.stopped_at = d.time
        if moving and fixed and self.held is None:
            R = d.xmat[self.link].reshape(3, 3)
            self.held = (R.T @ (d.qpos[a : a + 3] - d.xpos[self.link]), R.T @ rotation(d.qpos[a + 3 : a + 7]))

    def contact_force(self, m, d, k, out):
        """A force that grows with the overlap. Shortly after the first touch the fixed pad loses the can for a tenth of a second."""
        c = d.contact[k]
        pair, depth = {int(c.geom1), int(c.geom2)}, max(0.0, -float(c.dist))
        on_link = self.geom in pair and any(m.geom_bodyid[g] == self.link for g in pair)
        if on_link and not self.released:
            depth = max(depth, self.pressed)
        if on_link and depth > 0 and self.touched_at is None:
            self.touched_at = d.time
        lost = self.touched_at is not None and 0.004 < d.time - self.touched_at < 0.104 and self.jaw_stop is None
        if lost and self.pad not in pair:
            depth = 0.0
        out[:] = 0
        out[0] = min(1.2, 2000.0 * depth)
