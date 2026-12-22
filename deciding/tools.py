"""The tools the decision graph may call.

The graph (deciding/graph/workflow.json) never touches the simulator. It calls the seven tools below. Each one runs a complete, guarded
piece of work and answers with one word, the outcome, plus a few numbers:

  forest.options       what could be done next from where the robot stands
  forest.goto_scan     walk to one scan point and look around
  forest.approach_can  walk up to one mapped can until it can be grasped
  forest.grasp_store   grasp that can and put it in the bin on the robot's back
  forest.return_home   walk home and stand at the dump station
  forest.unload        tip the bin into the station
  forest.finish        record why the graph ended the mission

After a safety stop no tool may move the robot again. Every call is written to decisions.jsonl with its arguments, times and answer.
"""

from __future__ import annotations

import functools
import inspect
import json
import math
import time
from pathlib import Path

from walking import forest_map
from walking.approach import distance

MOVES = ("forest.goto_scan", "forest.approach_can", "forest.grasp_store", "forest.return_home", "forest.unload")
LOST = ("not_confirmed", "target_not_seen_again", "no_target_found", "no_route")  # the can was not found again; it is not out of reach


class ForestTools:
    def __init__(self, mission, log_path: Path):
        from gap_core.tools import ToolRegistry

        self.mission, self.log_path = mission, Path(log_path)
        self.trip, self.calls = 0, 0
        self.delivered, self.end = [], None
        self.doing = None  # the tool that is running, for the live viewer
        self.target = None  # map entry of the can in front of the robot, and where the cameras saw it last
        self.stopped = None  # reason of a safety stop
        self.error = None  # an unexpected exception
        self.tool_registry = ToolRegistry()
        for name, fn, summary in (
            ("options", self.options, "What could be done next, with distance, time, slope and load."),
            ("goto_scan", self.goto_scan, "Walk to a scan point and look around: scanned | actionable | blocked | budget | stopped."),
            ("approach_can", self.approach_can, "Walk up to a mapped can: ready | refused | lost | budget | stopped."),
            ("grasp_store", self.grasp_store, "Grasp the can and store it: held | refused | refused_loaded | stopped."),
            ("return_home", self.return_home, "Walk home and dock: docked | failed."),
            ("unload", self.unload, "Tip the bin into the station: delivered | not_delivered | nothing | stopped."),
            ("finish", self.finish, "Record why the graph ended the mission."),
        ):
            name = "forest." + name
            self.tool_registry.register_callable(name, self._guarded(name, fn), summary=summary, requires_ctx=True)

    # ---- guard and log -----------------------------------------------------------------------------------------------------
    def _now(self):
        return round(float(self.mission.d.time), 3)

    def _guarded(self, name, fn):
        @functools.wraps(fn)
        def call(ctx, **args):
            if self.error is not None:
                raise RuntimeError(f"an earlier tool failed: {self.error!r}")
            if name in MOVES and self.stopped:
                raise RuntimeError(f"no motion after a stop: {self.stopped}")
            start, wall = self._now(), time.monotonic()
            self.calls += 1
            row = dict(call=self.calls, tool=name, args=args)
            self.doing = name
            try:
                answer = fn(**args)
            except BaseException as error:
                self.error = error
                self._log(row, t=[start, self._now()], error=repr(error))
                raise
            finally:
                self.doing = None
            shown = {k: v for k, v in answer.items() if k != "options"}
            self._log(row, t=[start, self._now()], wall_s=round(time.monotonic() - wall, 2), answer=shown)
            return answer

        ctx = inspect.Parameter("ctx", inspect.Parameter.POSITIONAL_OR_KEYWORD)
        signature = inspect.signature(fn)
        call.__signature__ = signature.replace(parameters=[ctx, *signature.parameters.values()])
        return call

    def _log(self, row, **more):
        with self.log_path.open("a") as f:
            f.write(json.dumps(dict(row, **more), default=str) + "\n")

    def _stop(self, doing, result):
        self.stopped = self.end = f"{doing}:{result['verdict']}"
        return dict(outcome="stopped", verdict=result["verdict"])

    # ---- the tools ---------------------------------------------------------------------------------------------------------
    def options(self) -> dict:
        mission = self.mission
        out = mission.options()
        end = None
        if self.trip >= mission.rules["max_trips"]:
            end = "max_trips"
        elif time.monotonic() - mission.started > mission.rules["wall_limit_s"]:
            end = "wall_time"
        return dict(out, end=end, trip=self.trip, delivered=len(self.delivered))

    def _worth_stopping_for(self, steepest):
        """Test for a newly mapped can that could be collected right away. It ends a scan early."""
        mission = self.mission

        def test(c, pose=None):
            if c["status"] != "seen" or c["id"] in mission.unreachable | mission.nofit or not mission.map.consistent(c):
                return False
            if forest_map.slope_at(float(c["xy"][0]), float(c["xy"][1])) > steepest:
                return False
            return pose is None or distance(c["xy"], pose) <= mission.cfg["approach"]["select_max_range_m"]

        return test

    def goto_scan(
        self, viewpoint: str, looks: int = 0, stop_on_actionable: bool = True, stop_slope_max_deg: float = 90.0
    ) -> dict:
        mission = self.mission
        room = len(mission.stored) < mission.rules["capacity"]
        stop_new = self._worth_stopping_for(float(stop_slope_max_deg)) if stop_on_actionable and room else None
        result, sup, why = mission.scan(viewpoint, looks or None, stop_new)
        if result is None:
            return dict(outcome="blocked", why=why)
        if result["stop"] is not None:
            return self._stop("scan", result)
        if why is not None:
            return dict(outcome="budget" if why == "budget" else "blocked", why=why)
        if sup.fault != "no_target_found":  # the normal end of a scan: it was not looking for a can to approach
            mission.note("scan failed", viewpoint=viewpoint, fault=sup.fault)
            mission.viewpoint(viewpoint)["nofit"] = True
            return dict(outcome="blocked", why=sup.fault)
        if sup.stopped_for:
            return dict(outcome="actionable", cans=len(mission.map.cans), can=sup.stopped_for["can"], looks=sup.stopped_for["looks_done"])
        return dict(outcome="scanned", cans=len(mission.map.cans))

    def approach_can(self, can: int, looks: int = 1) -> dict:
        mission = self.mission
        ready, result, sup, why = mission.approach(can, max(1, int(looks)))
        if ready:
            self.target = sup
            return dict(outcome="ready", handle=result["facts"]["can_name"])
        if why == "stopped":
            return dict(self._stop("approach", result), handle="")
        if why == "budget":
            return dict(outcome="budget", why=why, handle="")
        mission.note("approach failed", can=can, why=why)
        return dict(outcome="lost" if why in LOST else "refused", why=why, handle="")

    def _refused(self, can, refused=True):
        """Mark a can the arm could not take; it stays an obstacle, but is not offered again."""
        c = self.mission.map.get(can)
        if c["status"] in ("seen", "grasp_refused"):
            c["status"] = "grasp_refused" if refused else "seen"
        (self.mission.unreachable.add if refused else self.mission.unreachable.discard)(can)

    def _grasp_once(self, handle):
        """-> (answer, result). A refusal is only a refusal if the arm is back where it started; anything else is a stop."""
        mission, can = self.mission, self.target.target["id"]
        result = mission.grasp(handle)
        if result["verdict"] == "PASS":
            mission.map.remove_near(self.target.can[:2])
            return dict(outcome="held", load=len(mission.stored), max_slip_mm=result["max_slip_mm"]), result
        if result["verdict"] == "REFUSED" and result["arm_back"]:
            self._refused(can)
            mission.note("grasp refused", can=can, why=result["refusal"])
            return dict(outcome="refused_loaded" if mission.stored else "refused", why=result["refusal"]), result
        return self._stop("grasp", result), result

    def grasp_store(self, handle: str) -> dict:
        """One grasp. If the arm finds no way to the can, the robot steps a little closer and tries once more."""
        mission, can = self.mission, self.target.target["id"]
        answer, result = self._grasp_once(handle)
        if not answer["outcome"].startswith("refused"):
            return answer
        plan, why = mission.plan_restance(result, can)
        if plan is None:
            return dict(answer, second_try=why)
        self._refused(can, False)
        sup, moved = mission.restance(plan)
        if moved["verdict"] != "PASS":
            self._refused(can)
            if moved["stop"] is not None:
                return self._stop("step closer", moved)
            return dict(answer, second_try=sup.fault)
        self.target = sup
        return dict(self._grasp_once(handle)[0], second_try="done")

    def return_home(self) -> dict:
        mission = self.mission
        if not mission.afield:
            return dict(outcome="docked", dock_error_m=None)
        loaded = bool(mission.stored)
        docked, result = mission.go_home()
        if not docked:
            return dict(self._stop("return", result), outcome="failed")
        if not loaded:
            self._trip_done()
        error = result["facts"]["dock_error"]
        return dict(outcome="docked", dock_error_m=round(math.hypot(error[0], error[1]), 4))

    def unload(self) -> dict:
        mission = self.mission
        load = list(mission.stored)
        if not load:
            return dict(outcome="nothing", delivered=len(self.delivered))
        cans, result = mission.unload()
        self.delivered += [n for n in cans if n not in self.delivered]
        if result["verdict"].startswith("STOPPED"):
            return dict(self._stop("unload", result), delivered=len(self.delivered))
        self._trip_done()
        complete = result["verdict"] == "PASS"
        if not complete:
            mission.note("unload incomplete", left=[n for n in load if n not in cans], why=result["problem"])
        return dict(outcome="delivered" if complete else "not_delivered", delivered=len(self.delivered), tipped=cans)

    def _trip_done(self):
        self.trip, self.target = self.trip + 1, None

    def finish(self, reason: str) -> dict:
        self.end = self.end or str(reason)
        return dict(outcome="done", end=self.end)
