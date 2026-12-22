"""Run one mission from start to end: build the scene, start the decision graph, let it call the tools."""

import json
import math
import platform
import shutil
import time
from pathlib import Path

import mujoco
import numpy as np

from deciding.dry_run import DryRun
from deciding.mission import Mission, plain
from deciding.simulator import Physics
from deciding.tools import ForestTools
from robot.build_scene import build_scene, start_data
from robot.paths import GRAPH
from robot.settings import mission_settings


def run_mission(layout: Path, out: Path, dry: bool, settings=None, view=None) -> dict:
    """layout: where the cans lie. out: new folder for the records. dry: no physics, see deciding/dry_run.py.
    view: a LiveView that shows the physics while it runs (deciding/live_view.py), or None. -> summary"""
    if dry and view is not None:
        raise ValueError("a dry run has no physics to watch")
    import gap  # Graph-as-Policy: runs the decision graph

    out = Path(out)
    out.mkdir(parents=True)
    shutil.copy(layout, out / "layout.json")
    settings = settings or mission_settings()
    if dry:  # how deep a can sits between the jaws comes out of the physics; the stand-in would fail this check for no reason
        settings["grasp"]["seat"]["far_out_mm"] = math.inf
    model = build_scene(Path(layout))
    data = start_data(model, settings["mission"]["start_dock"])
    simulator = DryRun() if dry else Physics()
    simulator.forward(model, data)
    mission = Mission(model, data, settings, simulator, out)
    tools = ForestTools(mission, out / "decisions.jsonl")
    if view is not None:

        def status():
            done = len(tools.delivered)
            collected = len(set(tools.delivered) | set(mission.stored))
            return dict(tool=tools.doing, collected=collected, delivered=done, cans=len(mission.cans))

        view.attach(model, data, status)
        simulator.watch = view
    try:
        result = gap.execute(GRAPH, tools, inputs={}, trace_dir=out / "graph", checkpoints="off", max_node_workers=1)
    finally:
        mission.close()
        if not dry:
            simulator.save_motion(out / "motion.npz")
    if tools.error is not None:
        raise tools.error
    summary = dict(
        dry=dry,
        wall_s=round(time.monotonic() - mission.started),
        made_with=dict(python=platform.python_version(), mujoco=mujoco.__version__, numpy=np.__version__, machine=platform.platform()),
        end=tools.end or f"graph: {result.error or result.exit_status}",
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
