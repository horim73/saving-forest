"""The summary of a mission that the graph ends without giving a reason."""

import json

import gap
import pytest

import deciding.run as mission_run
from robot.paths import ROOT


@pytest.mark.parametrize("error", [None, RuntimeError("a node failed")])
def test_a_failing_graph_still_leaves_a_summary(tmp_path, monkeypatch, error):
    result = gap.runtime.execute.ExecutionResult(False, "failure", {}, None, [], error, 0.0)
    monkeypatch.setattr(gap, "execute", lambda *a, **kw: result)
    summary = mission_run.run_mission(ROOT / "deciding/layouts/seven_cans.json", tmp_path / "run", dry=True)
    assert summary["end"] == ("graph: a node failed" if error else "graph: failure")
    assert json.loads((tmp_path / "run/summary.json").read_text())["delivered"] == []
    assert (tmp_path / "run/layout.json").exists()
