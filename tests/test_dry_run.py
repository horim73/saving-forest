"""One can from the decision to the station: the whole chain of cameras, map, routes, grasp plan and unloading, without physics.

The expected calls and times come from the research code this repository was made from, run on the same layout.
"""

import json
import shutil

import mujoco
import pytest

import deciding.run as mission_run
from robot.paths import GRAPH, ROOT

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


def test_one_can_from_start_to_end(tmp_path, monkeypatch):
    def no_physics(*args, **kw):
        raise AssertionError("a dry run must not simulate")

    for name in ("mj_step", "mj_step1", "mj_step2"):
        monkeypatch.setattr(mujoco, name, no_physics)
    graph = tmp_path / "graph"
    shutil.copytree(GRAPH, graph)
    workflow = json.loads((graph / "workflow.json").read_text())
    workflow["subgraphs"]["decide_sg"]["nodes"]["choose"]["inputs"]["policy"]["max_decisions"] = 3  # go home after the first can
    (graph / "workflow.json").write_text(json.dumps(workflow))
    monkeypatch.setattr(mission_run, "GRAPH", graph)

    summary = mission_run.run_mission(ROOT / "deciding/layouts/seven_cans.json", tmp_path / "run", dry=True)

    calls = [json.loads(line) for line in (tmp_path / "run/decisions.jsonl").read_text().splitlines()]
    assert [(c["tool"].removeprefix("forest."), c["answer"].get("outcome")) for c in calls] == [e[:2] for e in EXPECTED]
    # every platform renders the depth images a little differently, so the times get some room
    assert [c["t"][1] for c in calls] == pytest.approx([e[2] for e in EXPECTED], abs=3.0)
    assert summary["delivered"] == ["can_2"] and summary["trips"] == 1
