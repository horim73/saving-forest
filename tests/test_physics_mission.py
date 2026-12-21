"""The start of the mission in the film with everything real: walking networks, contacts, grip, cans that can slip and fall.

Tiny differences between processors grow in a simulation with contacts, so the test does not ask for the same numbers. It asks that
the robot finds a can, picks it up, brings it home and empties the bin, without a safety stop.
"""

import numpy as np
import pytest

from robot.settings import SETTINGS


@pytest.mark.slow
def test_the_robot_brings_cans_home(short_mission, tmp_path):
    calls, summary = short_mission(dry=False)
    outcomes = [(c["tool"].removeprefix("forest."), c["answer"].get("outcome")) for c in calls]
    for c, (tool, outcome) in zip(calls, outcomes, strict=True):  # shown in the log of the automatic tests, to compare processors
        print(f"{c['t'][0]:9.3f} s to {c['t'][1]:9.3f} s  {tool} {outcome or ''}")
    held = [c["args"]["handle"] for c in calls if c["answer"].get("outcome") == "held"]
    assert held and sorted(summary["delivered"]) == sorted(held)
    assert outcomes[-4:-2] == [("return_home", "docked"), ("unload", "delivered")]
    assert summary["end"] == "max_decisions"  # a safety stop would be the reason here
    motion = np.load(tmp_path / "run/motion.npz")
    assert len(motion["time"]) == len(motion["qpos"]) and motion["time"][-1] == pytest.approx(summary["time_s"], abs=0.05)
    steps = np.linalg.norm(np.diff(motion["qpos"][:, :2], axis=0), axis=1) / np.diff(motion["time"])
    assert steps.max() < SETTINGS["limits"]["safety"]["speed_xy_m_s"]
