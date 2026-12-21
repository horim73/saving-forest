"""The scene for a mission: forest, robot, station and cans in one MuJoCo model. Nothing is simulated here."""

import json

import mujoco
import numpy as np
import pytest

from grasping.kinematics import ArmKinematics, grip_orientation
from robot.build_scene import build_scene, start_data
from robot.paths import ROOT
from robot.settings import mission_settings
from walking.forest_map import z_at

LAYOUT = ROOT / "deciding/layouts/seven_cans.json"
GRASP_POSE = np.array([0.0, 1.5, -1.2, -0.3, 0.0, 0.0])


@pytest.fixture(scope="module")
def model():
    return build_scene(LAYOUT)


@pytest.fixture(scope="module")
def data(model):
    return start_data(model, mission_settings()["mission"]["start_dock"])


def test_all_parts_are_there(model):
    names = {model.geom(i).name for i in range(model.ngeom)}
    assert len({n.rsplit("_c", 1)[0] for n in names if n.startswith("TREE_")}) == 482
    cans = json.loads(LAYOUT.read_text())["cans"]
    assert all(model.body(c["name"]).id > 0 for c in cans)
    assert [model.actuator(i).name for i in range(model.nu)][-2:] == ["motorGripper", "bin_tilt_act"]


def test_cans_lie_on_the_ground(model, data):
    mujoco.mj_kinematics(model, data)
    for c in json.loads(LAYOUT.read_text())["cans"]:
        x, y, z = data.body(c["name"]).xpos
        assert 0.02 < z - z_at(x, y) < 0.045  # a lying can: its centre is one radius, 33 mm, above the ground


def test_the_robot_starts_on_its_feet_and_touches_nothing_else(model, data):
    mujoco.mj_forward(model, data)
    assert data.qpos[2] - z_at(*data.qpos[:2]) == pytest.approx(0.35, abs=0.1)
    ground = model.geom("terrain").id
    for c in data.contact:
        pair = {int(c.geom1), int(c.geom2)}
        moving = [g for g in pair if model.body_rootid[model.geom_bodyid[g]] == model.body_rootid[model.body("link06").id]]
        assert not moving or pair - set(moving) <= {ground}
        assert c.dist > -0.02


def test_the_arm_reaches_the_point_it_is_asked_for(model, data):
    arm = ArmKinematics(model)
    point, R = arm.pinch(data.qpos, GRASP_POSE)
    s = arm.solve(data.qpos, point, R, GRASP_POSE + 0.1)
    again, _ = arm.pinch(data.qpos, s.q)
    assert s.ok and np.linalg.norm(again - point) < 0.001


def test_the_gripper_takes_a_can_across_from_above():
    for yaw in np.linspace(0, 2 * np.pi, 9):
        axis = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        R = grip_orientation(axis, [1.0, 0.0])
        assert np.allclose(R.T @ R, np.eye(3)) and np.linalg.det(R) == pytest.approx(1.0)
        assert abs(R[:, 1] @ axis) == pytest.approx(1.0)
        assert R[2, 0] < -0.9  # the fingers point down
