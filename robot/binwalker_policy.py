"""BinWalker's walking policy, run on the CPU against the simulated robot.

The observation and the action processing are BinWalker's own class (robot/third_party/binwalker, BSD-3-Clause), loaded unchanged.
Two things differ from the original program: the direction of gravity is computed with numpy only, and the settings are read
without building BinWalker's training configuration objects.
"""

import ast
import copy
from types import SimpleNamespace

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

from robot.paths import BINWALKER
from robot.state import ARM, ARM_MOTORS, ARM_V, JAW, JAW_KP, JAW_MOTOR, JAW_V, LEG_MOTORS, LEGS, LEGS_V, projected_gravity, rotation

POLICY_EVERY = 10  # simulation steps of 2 ms between two decisions of the policy: 50 per second
KP_LEG, KD_LEG, KP_ARM, KD_ARM = 21.5, 3.5, 100.0, 10.0  # N m / rad and N m s / rad; the legs as in BinWalker
JAW_AT_REST = 0.1  # rad


def configuration():
    raw = yaml.load((BINWALKER / "policy/env.yaml").read_text(), Loader=yaml.BaseLoader)
    env = {k: float(raw[k]) for k in ("action_scale", "desired_clip_actions")}
    env.update({k: int(raw[k]) for k in ("history_length", "single_observation_space")})
    for k in ("use_clock_signal", "use_filter_actions", "use_observation_history"):
        env[k] = raw[k].lower() == "true"
    env["sim"] = {"dt": float(raw["sim"]["dt"])}
    env["decimation"] = int(raw["decimation"])
    return SimpleNamespace(
        training_locomotion_env=env,
        use_vision=False,
        locomotion_policy_folder_path=str(BINWALKER / "policy"),
        Kp_walking=KP_LEG,
        Kd_walking=KD_LEG,
        Kp_stand_up_and_down=25.0,
        Kd_stand_up_and_down=2.0,
    )


def session(path):
    """One-thread ONNX session: the same input always gives the same output."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def _binwalker_class():
    source = BINWALKER / "locomotion_policy_wrapper.py"
    cls = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef))
    scope = dict(np=np, mujoco=mujoco, copy=copy, config=configuration(), ort=SimpleNamespace(InferenceSession=session), torch=None)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), "exec"), scope)
    return scope["LocomotionPolicyWrapper"]


class WalkingPolicy(_binwalker_class()):
    def _get_projected_gravity(self, quat_wxyz):
        return projected_gravity(quat_wxyz)


class Controller:
    """Leg targets from the policy at 50 Hz, joint torques at the simulation rate."""

    def __init__(self, model):
        self.model = model
        self.policy = WalkingPolicy(model)
        self.leg_target = model.key("home").qpos[LEGS].copy()
        self.arm_target = np.zeros(6)
        self.step_num = 1
        self.kp = self.kd = self.kpa = self.kda = 0.0
        self.mass = np.zeros((model.nv, model.nv))

    def control(self, data, speed=0.0, yaw_rate=0.0):
        m, q, v = self.model, data.qpos, data.qvel
        if self.step_num % POLICY_EVERY == 0:
            R = rotation(q[3:7])
            yaw = np.arctan2(R[1, 0], R[0, 0])
            c, s = np.cos(yaw), np.sin(yaw)
            heading = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            self.leg_target = self.policy.compute_control(
                base_pos=q[:3],
                base_ori_euler_xyz=np.zeros(3),
                base_quat_wxyz=q[3:7],
                base_lin_vel=R.T @ v[:3],
                base_ang_vel=v[3:6],
                heading_orientation_SO3=heading,
                joints_pos_leg=q[LEGS],
                joints_vel_leg=v[LEGS_V],
                ref_base_lin_vel=heading @ np.array([speed, 0.0, 0.0]),
                ref_base_ang_vel=np.array([0.0, 0.0, yaw_rate]),
                ref_pose_command=np.zeros(2),
                joints_pos_arm=q[ARM] + np.array([1.57, 0.0, 0.0, 0.0, 0.0, 0.0]),
            )
            self.kp, self.kd, self.kpa, self.kda = KP_LEG, KD_LEG, KP_ARM, KD_ARM
            maximum = m.actuator_ctrlrange[LEG_MOTORS, 1] * 0.95
            self.leg_target = np.clip(
                self.leg_target,
                q[LEGS] + (-maximum + self.kd * v[LEGS_V]) / self.kp,
                q[LEGS] + (maximum + self.kd * v[LEGS_V]) / self.kp,
            )
        data.ctrl[LEG_MOTORS] = self.kp * (self.leg_target - q[LEGS]) - self.kd * v[LEGS_V]
        pd = self.kpa * (self.arm_target - q[ARM]) - self.kda * v[ARM_V]
        mujoco.mj_fullM(m, data, self.mass)  # the arm: PD control, scaled by its inertia, plus gravity compensation
        data.ctrl[ARM_MOTORS] = pd + self.mass[ARM_V, ARM_V] @ pd + data.qfrc_bias[ARM_V]
        data.ctrl[JAW_MOTOR] = JAW_KP * (JAW_AT_REST - q[JAW]) - v[JAW_V]
        self.step_num += 1
