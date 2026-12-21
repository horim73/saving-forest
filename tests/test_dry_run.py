"""One can from the decision to the station without physics: cameras, map, routes, grasp plan and unloading work together.

The robot is moved along its commands and the can sticks to the gripper, so this shows nothing about walking, grip or falling cans.
tests/test_physics_mission.py does that. The expected calls and times come from the research code this repository was made from.
"""

import json

import mujoco
import pytest

EXPECTED = [
    ("options", None, 0.0),
    ("goto_scan", "scanned", 52.838),
    ("options", None, 52.838),
    ("approach_can", "lost", 60.738),  # on the way it sees that the can is somewhere else
    ("options", None, 60.738),
    ("approach_can", "ready", 101.958),
    ("grasp_store", "held", 169.302),
    ("options", None, 169.302),
    ("return_home", "docked", 227.418),
    ("unload", "delivered", 243.090),
    ("options", None, 243.090),
    ("finish", "done", 243.090),
]


@pytest.mark.slow
def test_one_can_from_start_to_end(short_mission, monkeypatch, tmp_path):
    def no_physics(*args, **kw):
        raise AssertionError("a dry run must not simulate")

    for name in ("mj_step", "mj_step1", "mj_step2"):
        monkeypatch.setattr(mujoco, name, no_physics)
    calls, summary = short_mission(dry=True)
    assert [(c["tool"].removeprefix("forest."), c["answer"].get("outcome")) for c in calls] == [e[:2] for e in EXPECTED]
    # every platform renders the depth images a little differently, so the times get some room
    assert [c["t"][1] for c in calls] == pytest.approx([e[2] for e in EXPECTED], abs=3.0)
    assert summary["delivered"] == ["can_2"] and summary["trips"] == 1
    segments = json.loads((tmp_path / "run/ledger.json").read_text())["segments"]
    verdicts = [(s["segment"], s["verdict"] == "PASS") for s in segments]
    assert verdicts == [("scan", True), ("approach", False), ("approach", True), ("grasp", True), ("return", True), ("unload", True)]
