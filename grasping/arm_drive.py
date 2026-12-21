"""Turns the wanted arm and jaw angles into motor commands that follow them closely.

The position controller of the arm lags behind a moving reference and settles a little beside a resting one. Two small terms take
most of that out: a slow integrator, and a feed-forward from the speed and acceleration of the reference.
"""

import mujoco
import numpy as np

from robot.state import ARM, ARM_V, JAW, JAW_KP, JAW_MOTOR, JAW_V, hold_bin


class ArmDrive:
    def __init__(self, model, config):
        self.m, self.integral, self.forward = model, config["integrator"], config["feed_forward"]
        self.offset = np.zeros(6)
        self.touched = self.lifted = False  # the integrator rests while the pads feel for the can, and starts afresh with the lift
        self.last_q = self.last_speed = None
        self.mass = np.zeros((model.nv, model.nv))

    def note_touch(self, force):
        """Returns True at the very first touch."""
        first = force > 0 and not self.touched
        self.touched |= first
        return first

    def command(self, d, controller, q, jaw, free, lifted):
        """free: the arm moves without the can near. lifted: the can is held and leaves the ground."""
        dt = self.m.opt.timestep
        if self.touched and lifted and not self.lifted:
            self.lifted = True
            self.offset = np.zeros(6)
        if not self.touched or self.lifted:
            error = q - d.qpos[ARM]
            if np.max(np.abs(error)) < self.integral["band_rad"]:
                most = self.integral["clamp_rad"]
                self.offset = np.clip(self.offset + error * dt / self.integral["tau_s"], -most, most)
        extra = np.zeros(6)
        if (self.lifted or (free and not self.touched)) and self.last_q is not None:
            extra = self._forward(d, (q - self.last_q) / dt, dt)
        self.last_q = q.copy()
        controller.arm_target = q + self.offset + extra
        controller.control(d, 0.0, 0.0)
        d.ctrl[JAW_MOTOR] = JAW_KP * (jaw - d.qpos[JAW]) - d.qvel[JAW_V]
        hold_bin(self.m, d)

    def _forward(self, d, speed, dt):
        c = self.forward
        if np.max(np.abs(speed)) > c["jump_rad_s"]:  # a step in the reference, not a motion
            self.last_speed, speed = None, np.zeros(6)
        most = c["accel_max_rad_s2"]
        accel = np.zeros(6) if self.last_speed is None else np.clip((speed - self.last_speed) / dt, -most, most)
        self.last_speed = speed
        mujoco.mj_fullM(self.m, d, self.mass)
        M = self.mass[ARM_V, ARM_V]
        friction = self.m.dof_frictionloss[ARM_V] * np.tanh(speed / c["friction_rad_s"])
        torque = M @ accel + self.m.dof_damping[ARM_V] * speed + friction
        extra = c["kd"] / c["kp"] * speed + np.linalg.solve(np.eye(6) + M, torque) / c["kp"]
        return np.clip(extra, -c["max_rad"], c["max_rad"])
