"""The robot on its own legs: the real walking networks and the real simulator, for a few seconds."""

import mujoco
import numpy as np
import pytest

from grasping.unload import run_unload
from robot.bin import INTERIOR, can_in_bin
from robot.build_scene import build_scene, start_data, station_z
from robot.paths import GAIT, ROOT
from robot.settings import mission_settings
from robot.state import BASE_QUAT, free_joint, rotation
from walking.contacts import ContactSorter
from walking.controller import WalkingController
from walking.forest_map import z_at
from walking.gait_switch import GaitSwitch, TunedGait

DOCK = mission_settings()["mission"]["start_dock"]
SWITCH = mission_settings()["walking"]["gait_switch"]


@pytest.fixture(scope="module")
def model():
    return build_scene(ROOT / "deciding/layouts/seven_cans.json")


@pytest.fixture
def robot(model):
    data = start_data(model, DOCK)
    mujoco.mj_forward(model, data)
    return data, WalkingController(model)


def simulate(model, data, controller, seconds, speed=0.0, yaw_rate=0.0):
    """-> for every step: height of the trunk above the ground, is the tuned gait on"""
    rows = []
    for _ in range(round(seconds / model.opt.timestep)):
        controller.control(data, speed, yaw_rate)
        mujoco.mj_step(model, data)
        rows.append((data.qpos[2] - z_at(*data.qpos[:2]), controller.gait.is_walking))
    return np.array(rows)


def test_both_networks_load_and_are_not_the_same(robot):
    gait = robot[1].gait
    assert type(gait.standing).__name__ == "InferenceSession" and isinstance(gait.walking, TunedGait) and GAIT.exists()
    size = gait.standing.get_inputs()[0].shape[-1]
    assert gait.walking.actor.forward(np.zeros((1, size)))[0].shape[-1] == 12
    feed = dict(obs=np.random.default_rng(0).normal(0, 0.3, (1, size)).astype(np.float32))
    slow, fast = gait.standing.run(None, feed)[0], gait.walking.run(None, feed)[0]
    assert slow.shape == fast.shape == (1, 12) and np.isfinite(slow).all() and np.isfinite(fast).all()
    assert 0.01 < np.abs(slow - fast).max()


def test_the_gait_switch_has_a_margin_and_a_hold_time():
    gait = GaitSwitch("original", "tuned", SWITCH, dt=0.002)
    hold = round(SWITCH["hold_s"] / 0.002)
    gait.command(0.299)
    assert not gait.is_walking
    gait.command(-0.30)
    assert gait.is_walking  # the size of the command counts, not its direction
    for _ in range(3 * hold):
        gait.command(0.28)
    assert gait.is_walking  # between the two limits nothing changes
    for _ in range(hold - 2):
        gait.command(0.0)
    assert gait.is_walking
    gait.command(0.28)  # starts the hold time again
    for _ in range(hold - 2):
        gait.command(0.0)
    assert gait.is_walking
    for _ in range(4):
        gait.command(0.0)
    assert not gait.is_walking


def test_it_stands_walks_and_stops(model, robot):
    data, controller = robot
    standing = simulate(model, data, controller, 2.0)
    assert np.hypot(*(data.qpos[:2] - DOCK[:2])) < 0.05 and not standing[:, 1].any()
    x = data.qpos[0]
    walking = simulate(model, data, controller, 4.0, speed=0.6)
    assert 0.6 * 0.75 < (data.qpos[0] - x) / 4.0 < 0.6 * 1.25
    assert walking[:, 1].all()
    stopping = simulate(model, data, controller, 3.0)
    assert not stopping[-1, 1] and np.linalg.norm(data.qvel[:2]) < 0.05
    assert np.vstack([standing, walking, stopping])[:, 0].min() > 0.25  # the trunk never sank
    feet, on_ground, on_itself, deepest = ContactSorter(model).classify(data)
    assert len(feet) == 4 and on_ground == on_itself == 0 and deepest < 0.02


def test_it_creeps_and_turns_with_the_original_policy(model, robot):
    data, controller = robot
    rows = simulate(model, data, controller, 2.0, speed=0.16)
    rows = np.vstack([rows, simulate(model, data, controller, 2.0, yaw_rate=0.5)])
    assert not rows[:, 1].any() and rows[:, 0].min() > 0.25
    assert abs(2 * np.arctan2(data.qpos[6], data.qpos[3])) > 0.5


def test_the_bin_empties_into_the_station(model, robot):
    """Two cans are laid into the bin. It tips, they fall and end up lying still inside the blue box."""
    data, controller = robot
    settings, bin_cans = mission_settings(), ["can_0", "can_1"]
    R = rotation(data.qpos[BASE_QUAT])
    for name, y in zip(bin_cans, (-0.05, 0.05), strict=True):
        a = free_joint(model, name)[0]
        inside = [np.mean(INTERIOR["x"]), np.mean(INTERIOR["y"]) + y, INTERIOR["z"][0] + 0.05]
        data.qpos[a : a + 7] = [*(data.qpos[:3] + R @ inside), np.sqrt(0.5), 0, np.sqrt(0.5), 0]  # lying, along the robot
    simulate(model, data, controller, 2.0)
    assert all(can_in_bin(data, free_joint(model, n)[0]) for n in bin_cans)
    centre = settings["mission"]["station_centre_xy"]
    station = dict(xy=centre, yaw=DOCK[2], z=station_z())
    all_cans = [f"can_{i}" for i in range(7)]
    result = run_unload(model, data, controller, bin_cans, all_cans, station, settings["unload"], mujoco.mj_step)
    assert (result["verdict"], result["delivered"], result["left"]) == ("PASS", bin_cans, [])
