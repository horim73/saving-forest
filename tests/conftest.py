"""What the two short missions have in common."""

import json
import shutil

import pytest

import deciding.run as mission_run
from robot.paths import GRAPH, ROOT


@pytest.fixture
def short_mission(tmp_path, monkeypatch):
    """Runs the mission of the film, but goes home after three decisions. -> (calls of the graph, summary)"""

    def run(dry):
        graph = tmp_path / "graph"
        shutil.copytree(GRAPH, graph)
        workflow = json.loads((graph / "workflow.json").read_text())
        workflow["subgraphs"]["decide_sg"]["nodes"]["choose"]["inputs"]["policy"]["max_decisions"] = 3
        (graph / "workflow.json").write_text(json.dumps(workflow))
        monkeypatch.setattr(mission_run, "GRAPH", graph)
        summary = mission_run.run_mission(ROOT / "deciding/layouts/seven_cans.json", tmp_path / "run", dry=dry)
        return [json.loads(line) for line in (tmp_path / "run/decisions.jsonl").read_text().splitlines()], summary

    return run
