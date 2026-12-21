"""Run one mission from start to end: build the scene, start the decision graph, let it call the tools."""

import json
import math
from pathlib import Path

from deciding.dry_run import DryRun
from deciding.mission import Mission, plain
from deciding.simulator import Physics
from deciding.tools import ForestTools
from robot.build_scene import build_scene, start_data
from robot.paths import GRAPH
from robot.settings import mission_settings


def run_mission(layout: Path, out: Path, dry: bool, settings=None) -> dict:
    """layout: where the cans lie. out: new folder for the records. dry: no physics, see deciding/dry_run.py. -> summary"""
    import gap  # Graph-as-Policy: runs the decision graph

    out = Path(out)
    out.mkdir(parents=True)
    settings = settings or mission_settings()
    if dry:  # how deep a can sits between the jaws comes out of the physics; the stand-in would fail this check for no reason
        settings["grasp"]["seat"]["far_out_mm"] = math.inf
    model = build_scene(Path(layout))
    data = start_data(model, settings["mission"]["start_dock"])
    simulator = DryRun() if dry else Physics()
    simulator.forward(model, data)
    mission = Mission(model, data, settings, simulator, out)
    tools = ForestTools(mission, out / "decisions.jsonl")
    try:
        result = gap.execute(GRAPH, tools, inputs={}, trace_dir=out / "graph", checkpoints="off", max_node_workers=1)
    finally:
        mission.close()
    if tools.error is not None:
        raise tools.error
    summary = dict(
        dry=dry,
        end=tools.end or f"graph:{result.status}",
        delivered=tools.delivered,
        cans=len(mission.cans),
        trips=tools.trip,
        decisions=mission.calls,
        time_s=round(float(data.time), 3),
        seen=mission.coverage.stats(),
        map=mission.map.summary(),
        far_places=mission.far_places.summary(),
        missing=mission.missing.log,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=plain) + "\n")
    return summary
