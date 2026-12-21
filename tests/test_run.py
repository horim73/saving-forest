"""The records of a mission: the summary when the graph fails, and playing the motion back."""

import json
import runpy
import shutil
import sys

import gap
import numpy as np
import pytest
from gap.runtime.execute import ExecutionResult
from PIL import Image

import deciding.run as mission_run
from robot.build_scene import build_scene
from robot.paths import ROOT
from robot.state import free_joint


@pytest.mark.parametrize("error", [None, RuntimeError("a node failed")])
def test_a_failing_graph_still_leaves_a_summary(tmp_path, monkeypatch, error):
    result = ExecutionResult(False, "failure", {}, None, [], error, 0.0)
    monkeypatch.setattr(gap, "execute", lambda *a, **kw: result)
    summary = mission_run.run_mission(ROOT / "deciding/layouts/seven_cans.json", tmp_path / "run", dry=True)
    assert summary["end"] == ("graph: a node failed" if error else "graph: failure")
    assert json.loads((tmp_path / "run/summary.json").read_text())["delivered"] == []
    assert (tmp_path / "run/layout.json").exists()


def test_a_replay_shows_the_cans(tmp_path, monkeypatch):
    layout, picture = ROOT / "deciding/layouts/seven_cans.json", tmp_path / "start.png"
    shutil.copy(layout, tmp_path / "layout.json")
    model = build_scene(layout)
    start = model.key("home").qpos.copy() if model.nkey else model.qpos0.copy()
    can = free_joint(model, "can_0")[0]
    start[can : can + 3] = start[:3] + [0.0, 0.0, 1.0]  # right above the robot, where the camera looks
    np.savez(tmp_path / "motion.npz", time=np.zeros(1), qpos=start[None])
    monkeypatch.setattr(sys, "argv", ["replay_mission.py", str(tmp_path), "--picture", "0", str(picture)])
    runpy.run_path(str(ROOT / "scripts/replay_mission.py"), run_name="__main__")
    r, g, b = np.moveaxis(np.asarray(Image.open(picture)).astype(int), 2, 0)
    assert ((r > 100) & (g < 60) & (b < 60)).sum() > 50
