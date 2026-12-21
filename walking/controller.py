"""The controller of the whole robot: legs by a learned policy, arm and jaw by position control.

A walking command goes through three filters before the policy sees it:

  speed governor (tilted ground)  ->  gait switch (which policy)  ->  corner braking (stop before turning)

and the arm and the jaw hold the targets that the grasping code writes into `arm_target` and `gripper_target`.
"""

from __future__ import annotations

from robot.binwalker_policy import Controller
from robot.settings import SETTINGS
from robot.state import ARM, BASE_QUAT, JAW, JAW_KP, JAW_MOTOR, JAW_V
from walking.corner_braking import CornerBraking
from walking.gait_switch import GaitSwitch, TunedGait
from walking.terrain_speed import SpeedGovernor


class WalkingController(Controller):
    def __init__(self, model):
        super().__init__(model)
        cfg = SETTINGS["walking"]
        home = model.key("home").qpos
        self.arm_target = home[ARM].copy()
        self.gripper_target = float(home[JAW])
        self.policy.step_freq = cfg["gait_step_freq_hz"]
        self.gait = GaitSwitch(self.policy.policy, TunedGait(), cfg["gait_switch"], model.opt.timestep)
        self.policy.policy = self.gait
        self.governor = SpeedGovernor(cfg["terrain_speed"], model.opt.timestep)
        self.braking = CornerBraking(**cfg["corner_braking"])

    def control(self, data, speed=0.0, yaw_rate=0.0):
        speed = self.governor.step(data.qpos[BASE_QUAT], speed, yaw_rate)
        self.gait.command(speed)
        speed, yaw_rate = self.braking(float(data.time), float(speed), float(yaw_rate))
        super().control(data, speed, yaw_rate)
        data.ctrl[JAW_MOTOR] = JAW_KP * (self.gripper_target - data.qpos[JAW]) - data.qvel[JAW_V]
