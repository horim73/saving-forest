"""A crossed limit has to end the mission, all the way from the simulation step up to the decision graph."""

import json
from types import SimpleNamespace

import gap
import numpy as np
import pytest

import deciding.mission as mission_module
from deciding.mission import Mission
from deciding.tools import MOVES, ForestTools
from robot.paths import GRAPH
from robot.settings import SETTINGS
from walking.safety import Limits, SafetyMonitor

LIMITS = SETTINGS["limits"]["safety"]
GOOD = dict(
    t=10.0,
    finite=True,
    warnings=0,
    height_above_terrain=0.35,
    upright_cos=1.0,
    tilt_deg=2.0,
    solver_capped=False,
    penetration=0.001,
    speed_xy=0.5,
    yaw_rate=0.1,
    saturated=np.zeros(20, bool),
    joint_excess=0.0,
    n_nonfoot_terrain=0,
    n_self=0,
    n_feet=2,
    n_static_body=0,
    n_static_foot=0,
    n_litter=0,
    inside_map=True,
)


def steps_until_stop(steps=2000, **change):
    monitor = SafetyMonitor(20, 0.002, Limits(**LIMITS))
    for i in range(1, steps + 1):
        bad = monitor.update(**dict(GOOD, **change))
        if bad:
            return i, bad
    return None, []


def test_normal_walking_does_not_stop():
    assert steps_until_stop() == (None, [])


@pytest.mark.parametrize(
    "change, name",
    [
        (dict(finite=False), "not_a_number"),
        (dict(warnings=1), "mujoco_warning"),
        (dict(height_above_terrain=LIMITS["fall_height_above_terrain_m"] - 0.001), "fall"),
        (dict(upright_cos=LIMITS["fall_upright_cos"] - 0.001), "fall"),
        (dict(tilt_deg=LIMITS["tilt_deg"] + 0.1), "trunk_tilt"),
        (dict(solver_capped=True), "solver_did_not_converge"),
        (dict(penetration=LIMITS["penetration_m"] + 1e-4), "penetration"),
        (dict(speed_xy=LIMITS["speed_xy_m_s"] + 0.01), "too_fast"),
        (dict(yaw_rate=-LIMITS["yaw_rate_rad_s"] - 0.01), "too_fast"),
        (dict(joint_excess=LIMITS["joint_excess_rad"] + 1e-4), "joint_beyond_range"),
        (dict(inside_map=False), "left_the_map"),
    ],
)
def test_some_limits_stop_at_once(change, name):
    assert steps_until_stop(**change) == (1, [name])


@pytest.mark.parametrize(
    "change, name, steps",
    [
        (dict(n_nonfoot_terrain=1), "body_on_ground", LIMITS["nonfoot_terrain_steps"]),
        (dict(n_self=1), "self_collision", LIMITS["self_contact_steps"]),
        (dict(n_static_body=1), "body_against_tree_or_rock", LIMITS["static_body_steps"]),
        (dict(n_static_foot=1), "foot_against_tree_or_rock", LIMITS["static_foot_steps"]),
        (dict(n_litter=1), "touched_litter", LIMITS["litter_steps"]),
        (dict(n_feet=0), "no_foot_on_ground", round(LIMITS["no_support_s"] / 0.002) + 1),
        (dict(saturated=np.eye(20, dtype=bool)[3]), "motor_at_its_limit", round(LIMITS["saturation_s"] / 0.002) + 1),
    ],
)
def test_other_limits_need_to_last(change, name, steps):
    assert steps_until_stop(**change) == (steps, [name])


class OneCan:
    """Stands in for the mission: one can close by. `grasp_verdict` is how the grasp ends."""

    def __init__(self, grasp_verdict):
        self.rules, self.started, self.d = dict(max_trips=14, wall_limit_s=1e9, capacity=4), 0.0, SimpleNamespace(time=0.0)
        self.stored, self.afield, self.grasp_verdict, self.done = [], True, grasp_verdict, []
        self.map = SimpleNamespace(remove_near=lambda xy: None)
        self.unload_result = dict(verdict="PASS", problem=None), 1

    def options(self):
        cans = [] if self.stored or self.done.count("grasp") else [dict(kind="collect", can=0, route_m=3.0, slope_deg=1.0, unblocks=0, ok=True)]
        return dict(options=cans, stored=len(self.stored), full=False, docked=not self.afield, calls=1)

    def approach(self, can, looks):
        self.done.append("approach")
        return True, dict(facts=dict(can_name="can_0")), SimpleNamespace(target=dict(id=0), can=(0, 0)), None

    def grasp(self, name):
        self.done.append("grasp")
        if self.grasp_verdict == "PASS":
            self.stored.append(name)
        return dict(verdict=self.grasp_verdict, max_slip_mm=0.1)

    def go_home(self):
        self.done.append("home")
        self.afield = False
        return True, dict(verdict="PASS", facts=dict(dock_error=[0.0, 0.0, 0.0]))

    def unload(self):
        self.done.append("unload")
        cans, self.stored = self.stored, []
        return cans, dict(verdict="PASS", problem=None)


def play(mission, tmp_path):
    tools = ForestTools(mission, tmp_path / "decisions.jsonl")
    result = gap.execute(GRAPH, tools, inputs={}, trace_dir=tmp_path / "graph", checkpoints="off", max_node_workers=1)
    log = [json.loads(line)["tool"].removeprefix("forest.") for line in (tmp_path / "decisions.jsonl").read_text().splitlines()]
    return tools, result, log


def test_the_graph_brings_a_can_home(tmp_path):
    mission = OneCan("PASS")
    tools, result, log = play(mission, tmp_path)
    assert mission.done == ["approach", "grasp", "home", "unload"] and tools.delivered == ["can_0"]
    assert log[-1] == "finish" and result.success


def test_an_unknown_outcome_ends_the_mission(tmp_path):
    mission = OneCan("PASS")
    mission.approach = lambda can, looks: (False, None, None, "stopped")  # a tool that breaks instead of answering
    with pytest.raises(TypeError):
        raise play(mission, tmp_path)[0].error
    assert mission.done == []


def test_nothing_moves_after_a_safety_stop(tmp_path):
    mission = OneCan("STOPPED:pad_force")
    tools, result, log = play(mission, tmp_path)
    assert mission.done == ["approach", "grasp"]  # it does not even walk home
    assert log == ["options", "approach_can", "grasp_store"]
    assert tools.end == "grasp:STOPPED:pad_force" and not result.success
    for name in MOVES:
        with pytest.raises(RuntimeError, match="no motion after a stop"):
            tools._guarded(name, lambda: None)(None)


def test_a_can_that_stays_in_the_bin_stays_on_the_list(monkeypatch):
    """Otherwise the next walk would miss the delivered cans, or not watch the one that is still on board."""
    mission = Mission.__new__(Mission)
    mission.stored, mission.dock, mission.cans = ["can_0", "can_1", "can_2"], [11.0, 0.0, 0.0], []
    mission.rules, mission.cfg = dict(station_centre_xy=[0.0, 0.0]), dict(unload={})
    mission.m, mission.d = None, SimpleNamespace(qpos=np.zeros(27))
    mission.controller, mission.ledger = SimpleNamespace(), []
    mission.sim = SimpleNamespace(unload_step=None, kinematic=False, delivered=lambda *a: None)
    mission._carry, mission._record = lambda: None, lambda *a, **kw: None
    result = dict(verdict="FAIL:cans_in_the_station", delivered=["can_0", "can_2"], left=["can_1"])
    monkeypatch.setattr(mission_module, "run_unload", lambda *a: result)
    monkeypatch.setattr(mission_module, "station_z", lambda: 0.0)
    assert mission.unload()[0] == ["can_0", "can_2"]
    assert mission.stored == ["can_1"]
