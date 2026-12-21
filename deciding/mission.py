"""One cleaning mission: what the robot knows, what it could do next, and the four things it can do.

  options()           everything that could be done next, with distance, time and risk
  scan(viewpoint)     walk to a place and look around
  approach(can)       walk up to one mapped can
  grasp(can)          pick it up and put it in the bin
  go_home(), unload()

The mission does not choose. It offers options to the decision graph (deciding/graph) and carries out what the graph asks for.
What it knows about the place of a can comes from the cameras. The simulator gives it its own position, the forces on the gripper, and
the verdict on every piece of work (docs/limits.md lists everything that is not sensed).
"""

import json
import math
import time

import numpy as np

from deciding.far_places import FarPlaces
from deciding.refusals import RefusalMemory
from grasping.grasp import Retries, run_grasp
from grasping.reach_check import ReachCheck
from grasping.unload import run_unload
from robot.build_scene import station_z
from robot.state import ARM, JAW, trunk_pose
from seeing.image_edge import whole_cans
from seeing.missing_cans import MissingCans
from seeing.perception import PerceptionService
from walking import forest_map
from walking.approach import ApproachSupervisor, distance
from walking.can_map import CanMap
from walking.coverage import Coverage
from walking.geometry import in_box, relative
from walking.return_home import ReturnSupervisor
from walking.standoff import standoff
from walking.walk import run_walk


def plain(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


class Eyes:
    """The cameras during one walk or grasp. Every look also updates what the mission knows about the forest floor."""

    def __init__(self, mission, walking):
        self.mission, self.walking = mission, walking

    @property
    def last(self):
        return self.mission.cameras.last

    def perceive(self):
        mis = self.mission
        found = mis.cameras.perceive()
        pose = trunk_pose(mis.d)
        mis.coverage.observe(*pose)
        if self.walking:
            found = whole_cans(found, self.last, mis.cameras.mounts, margin_px=0.0)
            mis.far_places.update(found, pose, mis.cfg["approach"]["perception"])
        return found


class Mission:
    def __init__(self, model, data, settings, simulator, out):
        """simulator: takes the simulation steps (see deciding/simulator.py). out: folder for the records."""
        self.m, self.d, self.cfg, self.sim, self.out = model, data, settings, simulator, out
        rules = self.rules = settings["mission"]
        self.controller = simulator.controller(model)
        self.cans = sorted(model.body(b).name for b in range(model.nbody) if model.body(b).name.startswith("can_"))
        approach = settings["approach"]
        self.reach = ReachCheck(model, data, self.cans, approach["goal_rel"][0], rules["trims_m"])
        self.cameras = PerceptionService(model, data)
        view = approach["perception"]
        self.coverage = Coverage(view["range_m"], view["bearing_max_deg"])
        zones = [z for z in forest_map.zones() if z["name"] in rules["zones"]]
        self.far_places, self.missing = FarPlaces(zones), MissingCans()
        self.viewpoints = [
            dict(name=f"{z['name'][-2:]}_v{i}", xy=xy, zone=z["name"], visited=False, nofit=False, place=None)
            for z in zones
            for i, xy in enumerate(forest_map.zone_viewpoints(z, rules["viewpoint_spacing_m"]))
        ]
        self.map, self.refusals, self.retries = CanMap(), RefusalMemory(), Retries()
        self.stored = []  # cans in the bin
        self.dock, self.afield = list(rules["start_dock"]), False
        self.unreachable = set()  # cans that were refused for good
        self.nofit = set()  # cans for which there is no way or no time
        self.tried_unconfirmed = set()
        self.not_found, self.offered_again = set(), set()  # confirmed cans that were not seen again from nearby
        self.restanced = set()
        self.calls, self.ledger, self.notes = 0, [], []
        self.started = time.monotonic()

    # ---- records ----------------------------------------------------------------------------------------------------------
    def note(self, what, **row):
        self.notes.append(dict(t=round(float(self.d.time), 1), what=what, **row))

    def _record(self, segment, result, **row):
        self.ledger.append(dict(segment=segment, verdict=result["verdict"], t_start=result["t_start"], t_end=result["t_end"], **row))
        records = dict(segments=self.ledger, notes=self.notes)
        (self.out / "ledger.json").write_text(json.dumps(records, indent=1, default=plain) + "\n")

    # ---- times and ways -----------------------------------------------------------------------------------------------------
    def _here(self):
        return float(self.d.qpos[0]), float(self.d.qpos[1])

    def _exit(self):
        """The way out of the station from the dock the robot stands at."""
        exits = self.rules["exits"]
        return [tuple(w) for w in min(exits, key=lambda e: distance(e["dock"], self.dock))["waypoints"]]

    def _origin(self):
        """Where the next walk really begins: behind the station if the robot is docked."""
        return self._here() if self.afield else self._exit()[-1][:2]

    @staticmethod
    def _way(a, b):
        """Length of the way in metres, None if there is none."""
        r = forest_map.route(a, b)
        return r["length_m"] if r.get("ok") else None

    def _walk_s(self, metres):
        return metres / self.rules["times"]["walk_m_s"]

    def _time_for(self, way_there, looks, xy, grasp=True):
        """Seconds to walk there, look around, take a can if there is one, and bring it home. None if there is no way back."""
        T, back = self.rules["times"], self._way(xy, forest_map.STATION_APPROACH)
        if way_there is None or back is None:
            return None
        take = T["approach_s"] + T["grasp_s"] if grasp else 0.0
        return self._walk_s(way_there) + looks * (T["look_s"] + T["turn_s"]) + take + self._walk_s(back) + T["dock_s"] + T["unload_s"]

    def _end_time(self):
        return self.rules["time_limit_s"] - self.rules["times"]["reserve_s"]

    def standoff(self, can, here):
        return standoff(can, here, self.map, self.cfg["approach"], self.rules["station_box"])

    # ---- what could be done next --------------------------------------------------------------------------------------------
    def options(self):
        self.calls += 1
        out = self._options()
        useful = any(o["ok"] for o in out["options"] if o["kind"] != "home")
        if self.not_found and not self.stored and not self.afield and not useful:
            # Nothing else is left: try the confirmed cans once more that were not found when the robot came near.
            for can in sorted(self.not_found):
                self.unreachable.discard(can)
                self.note("offered again", can=can)
            self.offered_again |= self.not_found
            self.not_found = set()
            out = self._options()
        return out

    def _options(self):
        self.far_places.add_scan_points(self.map, self.viewpoints, self._here())
        self.refusals.reopen(self.map, self.unreachable)
        known = self.rules["known_ground"]
        for v in self.viewpoints:
            if not v["visited"] and not v["nofit"] and self.coverage.seen_all_around(v["xy"], known):
                v["visited"] = True
        here, docked = self._origin(), not self.afield
        T, full = self.rules["times"], len(self.stored) >= self.rules["capacity"]
        remaining, out = self._end_time() - float(self.d.time), []

        def offer(kind, xy, looks, **row):
            way = self._way(here, xy)
            t = self._time_for(way, looks, xy)
            if t is None:
                return False
            t += T["undock_s"] if docked else 0.0
            ok = bool(t * T["slowdown"] <= remaining and not full)
            out.append(dict(kind=kind, route_m=round(way, 1), time_s=round(t, 1), ok=ok, **row))
            return True

        for c in self.map.cans:
            confirmed = self.map.consistent(c)
            if c["status"] != "seen" or c["id"] in self.unreachable | self.nofit:
                continue
            if not confirmed and c["id"] in self.tried_unconfirmed:
                continue
            stand = self.standoff(c, here)
            if stand is not None:
                slope = round(forest_map.slope_at(*(float(v) for v in c["xy"])), 3)
                blocked = self.refusals.unblocks(c["id"], self.unreachable)
                kind, looks = ("collect", 1) if confirmed else ("verify", 2)
                offer(kind, stand, looks, can=c["id"], slope_deg=slope, unblocks=blocked)
        todo = [v for v in self.viewpoints if not v["visited"] and not v["nofit"]]
        for v in sorted(todo, key=lambda v: distance(v["xy"], here))[: self.rules["viewpoints_offered"]]:
            gain = round(self.coverage.gain(v["xy"]), 1)
            v["nofit"] = not offer("explore", v["xy"], T["scan_looks"], viewpoint=v["name"], gain_m2=gain)
        way = self._way(self._here(), forest_map.STATION_APPROACH)
        out.append(dict(kind="home", route_m=None if way is None else round(way, 1), ok=self.afield))
        return dict(options=out, stored=len(self.stored), full=full, docked=docked, calls=self.calls, remaining_s=round(remaining, 1))

    # ---- walking ------------------------------------------------------------------------------------------------------------
    def _carry(self):
        """Tell everyone who needs to know which cans are in the bin."""
        self.reach.stored = list(self.stored)
        self.sim.carry(self.stored)

    def _run_walk(self, supervisor, **kw):
        self._carry()
        return run_walk(
            self.m,
            self.d,
            self.controller,
            self.cfg["limits"],
            supervisor,
            self.sim.walk_step,
            self.cans,
            stored=self.stored,
            envelope=self.reach.envelope,
            kinematic=self.sim.kinematic,
            **kw,
        )

    def _walk(self, kind, places, **options):
        """Visit places (name, xy, looks), then approach a can if options["only"] names one. -> (supervisor, result, tour)"""
        tour, before = [], self._origin()
        for name, xy, looks in places:
            way = self._way(before, xy)
            if way is not None:
                tour.append(dict(name=name, xy=tuple(xy), looks=looks, route_m=way))
                before = xy

        def in_time(t, k):
            need = self._time_for(tour[k]["route_m"], tour[k]["looks"], tour[k]["xy"])
            return need is not None and t + need * self.rules["times"]["slowdown"] <= self._end_time()

        cfg = dict(
            self.cfg["approach"],
            exit_route=[] if self.afield else self._exit(),
            station_box=self.rules["station_box"],
            undock_away_m=self.rules["undock_away_m"],
            map_bounds=self.cfg["limits"]["walk"]["bounds"],
        )
        if self.afield:
            cfg["undock_m"] = 0.0
        sup = ApproachSupervisor(
            cfg,
            float(self.d.time),
            self.map,
            tour,
            self.coverage,
            self.missing,
            in_time=in_time,
            reach=self.reach,
            slope_at=forest_map.slope_at,
            loaded=bool(self.stored),
            **options,
        )
        result = self._run_walk(sup, perception=Eyes(self, walking=True), jaw_rest=self.cfg["limits"]["jaw_rest"])
        self.afield = True
        cut = sup.stopped_for
        if not (cut and cut["looks_done"] < cut["looks_planned"]):  # a scan that was cut short is offered again
            for v in self.viewpoints:
                v["visited"] |= v["name"] in sup.visited
        self.unreachable |= {r["id"] for r in sup.refused if r["why"] in ("out_of_reach", "lane_blocked") and "id" in r}
        seen = self.coverage.stats()["seen_fraction"]
        recorded, fault = result, sup.fault
        if kind == "scan" and fault == "no_target_found" and result["stop"] is None and sup.visited:
            recorded, fault = dict(result, verdict="PASS"), None  # the normal end of a scan: it was not looking for a can to approach
        self._record(kind, recorded, can=options.get("only"), fault=fault, visited=len(sup.visited), stored=len(self.stored), seen=seen)
        return sup, result, tour

    def viewpoint(self, name):
        return next((v for v in self.viewpoints if v["name"] == name), None)

    def scan(self, name, looks=None, stop_new=None):
        """Look around at a viewpoint. -> (result or None, supervisor or None, why it did not work or None)"""
        v = self.viewpoint(name)
        if v is None:
            return None, None, "unknown_viewpoint"
        looks, options = int(looks or self.rules["times"]["scan_looks"]), {}
        place = None if v["place"] is None else self.far_places.places[v["place"]]
        if place is not None:  # a can may lie there: two looks in its direction are enough
            looks, options = self.rules["far_place_looks"], dict(aim_at=dict(id=-1 - place["id"], xy=place["xy"]))
        sup, result, tour = self._walk("scan", [(name, v["xy"], looks)], stop_new=stop_new, **options)
        why = None
        if result["stop"] is None and not sup.visited:
            v["nofit"] = True
            why = "budget" if tour else "no_route"
        if place is not None:
            v["visited"], place["state"] = True, "checked"
        return result, sup, why

    def approach(self, can, looks=1):
        """Walk up to a can. -> (True or False, result or None, supervisor or None, why not)"""
        can, c = int(can), self.map.get(can)
        if c is None or c["status"] != "seen":
            return False, None, None, "unknown_can"
        stand = self.standoff(c, self._origin())
        if stand is None:
            self.unreachable.add(can)
            return False, None, None, "no_standoff"
        confirmed = self.map.consistent(c)
        sup, result, tour = self._walk("approach", [(f"can{can}", stand, looks)], only=can)
        if result["verdict"] == "PASS":
            return True, result, sup, None
        if result["stop"] is not None:
            return False, result, sup, "stopped"
        why = self._why_no_approach(can, confirmed, sup, tour)
        if can in sup.why_not:
            self.refusals.record(can, sup.why_not[can], sup.in_the_way.get(can, []))
        if why == "no_target_found" and confirmed and can in self.unreachable and can not in self.offered_again:
            self.not_found.add(can)
        return False, result, sup, why

    def _why_no_approach(self, can, confirmed, sup, tour):
        nothing_found = sup.fault == "no_target_found"
        if not sup.visited and nothing_found:
            self.nofit.add(can)
            return "budget" if tour else "no_route"
        if not confirmed:
            self.tried_unconfirmed.add(can)
        if confirmed or not nothing_found:
            self.unreachable.add(can)
        reason = next((r["why"] for r in reversed(sup.refused) if r.get("id") == can), None)
        return reason or (sup.fault if confirmed else "not_confirmed")

    def go_home(self):
        """Walk home and dock; if the robot ends up beside the dock, step away and try once more. -> (True or False, result)"""
        for attempt in range(1 + self.rules["max_redocks"]):
            again = attempt > 0
            way = dict(ok=False) if again else forest_map.route(self._here(), forest_map.STATION_APPROACH, self.map.obstacles())
            margin = self.cfg["approach"]["selection"]["station_margin_m"]
            cfg = dict(
                self.cfg["return"],
                station_box=self.rules["station_box"],
                obstacles_xy=[o for o in self.map.obstacles() if not in_box(o, self.rules["station_box"], margin)],
                route=forest_map.with_headings(way["points"]) if way["ok"] else [],
                undock_m=self.rules["redock_undock_m"] if again else 0.0,
                undock_away_m=self.rules["undock_away_m"],
            )
            sup = ReturnSupervisor(cfg, float(self.d.time), slope_at=forest_map.slope_at, loaded=bool(self.stored))
            result = self._run_walk(sup)
            self._record("return", result, fault=sup.fault, dock_error=result["facts"].get("dock_error"), stored=len(self.stored))
            if result["verdict"] == "PASS":
                self.dock, self.afield = list(sup.dock), False
                return True, result
            if result["verdict"] != "FAIL:docked":
                break
        return False, result

    # ---- grasping -------------------------------------------------------------------------------------------------------------
    def grasp(self, name):
        """Pick up the can in front of the robot. `name` is the body of the scene that lies there. -> result"""
        self._carry()
        G = self.cfg["grasp"]
        limits = dict(G["limits"], centre_xy=np.array(self._here()), safety=self.cfg["limits"]["safety"])
        eyes = Eyes(self, walking=False)
        step, read_force = self.sim.grasp(name)
        result = run_grasp(self.m, self.d, self.controller, eyes, name, self.stored, limits, G, self.retries, step, read_force)
        row = {k: result[k] for k in ("refusal", "loose_seat", "max_slip_mm", "phases")}
        self._record("grasp", result, can=name, stored=len(self.stored), **row)
        if result["verdict"] == "PASS":
            self.stored.append(name)
        return result

    def plan_restance(self, grasp, can):
        """The arm could not take the can from here. Would it work from a few centimetres closer? -> (plan or None, why not)"""
        R, T = self.rules["restance"], self.rules["times"]
        if grasp["loose_seat"]:
            return None, "can_seated_too_far_out"
        if can is None or can in self.restanced:
            return None, "already_tried"
        if grasp["target"] is None:
            return None, "can_not_seen"
        way = self._way(self._here(), forest_map.STATION_APPROACH)
        if way is None:
            return None, "budget"
        need = R["time_s"] + T["grasp_s"] + self._walk_s(way) + T["dock_s"] + T["unload_s"]
        if float(self.d.time) + need * T["slowdown"] > self._end_time():
            return None, "budget"
        centre, axis = grasp["target"]
        q = self.d.qpos.copy()
        x, y, angle = relative(trunk_pose(self.d), centre[:2], math.atan2(axis[1], axis[0]))
        run, best = [], []
        for i in range(1, R["steps"] + 2):
            step = i * R["step_m"]
            works = i <= R["steps"] and (x - step, y, math.degrees(angle)) in self.reach.envelope
            if works and self.reach.plan(self.reach.shifted(q, step), centre, axis) is None:
                run.append(step)
                continue
            best, run = (run if len(run) > len(best) else best), []
        if len(best) < R["min_run"]:
            return None, "no_better_place"
        step = 0.5 * (best[0] + best[-1])  # the middle of the longest stretch of places that work
        return dict(can=can, goal_x=x - step - R["stop_offset_m"], timeout_s=R["timeout_s"]), None

    def restance(self, plan):
        """Step a little closer to the same can. -> (supervisor, result)"""
        self.restanced.add(plan["can"])
        sup, result, _ = self._walk("restance", [], only=plan["can"], restance=plan)
        return sup, result

    def unload(self):
        """Tip the bin into the station. -> (names of the delivered cans, result)"""
        self._carry()
        self.controller.gripper_target = float(self.d.qpos[JAW])
        self.controller.arm_target = self.d.qpos[ARM].copy()
        x, y = self.rules["station_centre_xy"]
        station = dict(xy=(x, y), yaw=float(self.dock[2]), z=station_z())
        limits = self.cfg["unload"]
        result = run_unload(
            self.m, self.d, self.controller, self.stored, self.cans, station, limits, self.sim.unload_step, self.sim.kinematic
        )
        passed = result["verdict"] == "PASS"
        delivered = list(self.stored) if self.sim.kinematic and passed else result["delivered"]
        self._record("unload", result, delivered=delivered, left=[n for n in self.stored if n not in delivered])
        self.sim.delivered(self.m, self.d, delivered, station)
        self.stored = [n for n in self.stored if n not in delivered]
        return delivered, result

    def close(self):
        self.cameras.close()
