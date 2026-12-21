"""Walk to a place, look for cans, pick one and stand in front of it so that the arm can reach it.

The phases, in order:

  STAND -> UNDOCK -> EXIT          leave the dock (only when the robot is docked)
  TRANSIT                          follow the route to the next viewpoint; plan again if a can turns up on it
  AIM / SCAN_LOOK / SCAN_TURN      look around; views that are already known are skipped
  SELECT                           choose the nearest can that can be reached safely
  REPOSITION / FACE / PERCEIVE     walk around it if needed, turn to it, look at it again
  LANE -> STAND_END -> DONE        a short straight run-up, then stand still for the arm
"""

import math

import numpy as np

from walking import forest_map
from walking.can_map import OBSTACLE, CanEstimate
from walking.geometry import (
    can_goal,
    fwd,
    in_box,
    lane_targets,
    relative,
    seg_box_clearance,
    seg_point_clearance,
    undock_target,
    wrap,
)
from walking.supervisor import WalkSupervisor

STAND_HEIGHT_M = 0.3401  # height of the trunk above the ground while the arm works
REACH_WINDOW_M = (-0.305, -0.284)  # height of a can below the trunk that the arm reaches best
VIEWPOINT_CLEAR_M = 1.0  # stay this far from a can while looking around ...
VIEWPOINT_MOVE_M = 1.2  # ... and move the viewpoint to this distance if a can turns out to lie there
BIN_AREA = ((-0.2565, 0.1474), (-0.1816, 0.1820))  # the inside of the bin seen from above, trunk frame, plus 3 cm


def bearing(pose, xy):
    return wrap(math.atan2(float(xy[1]) - pose[1], float(xy[0]) - pose[0]) - pose[2])


def distance(a, b):
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


class ApproachSupervisor(WalkSupervisor):
    mode = "APPROACH"

    def __init__(self, cfg, t0, canmap, tour, coverage, missing, *, in_time=None, reach=None, **options):
        """tour: viewpoints to visit, dicts with name, xy and looks.

        in_time(t, k): is there time for viewpoint k?  reach(xyz, axis, goal): can the arm take it from there?  Options: only (id of
        the one can to approach; without it nothing is approached), stop_new (test for a can that ends a scan), aim_at (dict(id,
        xy): look at this point first), restance (plan for a small step forward), slope_at, loaded.
        """
        self.only = options.pop("only", None)
        self.stop_new = options.pop("stop_new", None)
        self.aim_at = options.pop("aim_at", None)
        self.restance = options.pop("restance", None)
        super().__init__(cfg, t0, **options)
        self.map, self.tour, self.coverage, self.missing = canmap, tour, coverage, missing
        self.in_time, self.reach = in_time or (lambda t, k: True), reach
        self.goal_rel = tuple(cfg["goal_rel"])  # where the can must lie at the end: (forward, left, angle)
        self.exits = [tuple(w) for w in cfg["exit_route"]]
        self.next_look = t0
        self.k = -1  # index of the current viewpoint
        self.route, self.waypoint = [], None
        self.aim, self.aimed, self.skip_checked = None, False, False
        self.scan = None
        self.target, self.heading, self.detour, self.est = None, None, [], CanEstimate()
        self.known = None  # cans that already met stop_new when the walk began
        self.trims = {}  # small change of the final distance per can, chosen by the reach check
        self.trim = 0.0
        self.visited, self.refused, self.reach_log = [], [], []
        self.why_not = {}  # can id -> why it was not selected
        self.in_the_way = {}  # can id -> ids of the cans that kept the robot from it
        self.stopped_for = None

    @property
    def nominal(self):
        return self.goal_rel[:2]

    def _careful(self, nominal, timeout_s):
        steer = super()._careful(nominal, timeout_s)
        steer.turn_max = max(steer.turn_min, self.cfg["fine_turn_max_rad_s"])
        steer.fine_speed = max(steer.min_speed, self.cfg["fine_speed_m_s"])
        return steer

    # ------------------------------------------------------------------ seeing
    def wants_perception(self, t):
        looking = ("TRANSIT", "REPOSITION", "SCAN_LOOK", "PERCEIVE", "LANE", "STAND_END")
        return self.phase in looking and t >= self.next_look

    def perceive(self, t, pose, detections, frames):
        phase = self.phase
        if self.stop_new is not None and self.known is None:
            self.known = {c["id"] for c in self.map.cans if self.stop_new(c)}
        self._add_to_map(t, pose, [x for x in detections if not (self.loaded and self._in_bin(pose, x.world_xyz))])
        if self.phase == "TRANSIT" and self.waypoint is not None:
            self._clear_the_route(t, pose)
        if self.phase == "TRANSIT" and 0 <= self.k < len(self.tour):
            self._clear_the_viewpoint(t, pose)
        if self.stop_new is not None and self.stopped_for is None and self.phase == "SCAN_LOOK":
            self._stop_for_new_can(t, pose)
        self.missing.update(self.map.cans, t, pose, frames, self.cfg["perception"], phase)

    @staticmethod
    def _in_bin(pose, xyz):
        """A can that the robot carries is no can on the ground."""
        dx, dy = xyz[0] - pose[0], xyz[1] - pose[1]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        u, v = c * dx + s * dy, -s * dx + c * dy
        return BIN_AREA[0][0] <= u <= BIN_AREA[0][1] and BIN_AREA[1][0] <= v <= BIN_AREA[1][1]

    def _add_to_map(self, t, pose, detections):
        gate = self.cfg["perception"]
        self.next_look = t + gate["period_s"]
        used = False
        for x in detections:
            xyz, axis = [float(v) for v in x.world_xyz], [float(v) for v in x.axis]
            if x.class_guess != "can" or not gate["range_m"][0] <= distance(xyz, pose) <= gate["range_m"][1]:
                continue
            if abs(bearing(pose, xyz)) > math.radians(gate["bearing_max_deg"]):
                continue
            can = self.map.add(t, xyz, axis)
            if self.phase != "SCAN_LOOK" and can is self.target and not used:
                used = self.est.add(xyz, axis)
        if not used:
            return
        if self.phase == "LANE" and self._on_last_stage():  # keep correcting the target while walking up to it
            centre, axis = self.est.estimate()
            self.can = (float(centre[0]), float(centre[1]), axis)
            self.steer.target = self.can[:2]
        if self.phase == "STAND_END":
            centre, axis = self.est.estimate()
            self.final_relative = relative(pose, centre[:2], axis)

    def _cans_on_ground(self):
        return [tuple(float(v) for v in c["xy"]) for c in self.map.cans if c["status"] in OBSTACLE]

    def _clear_the_route(self, t, pose):
        """A can lies on the route: plan a new one, or give this viewpoint up."""
        cans = self._cans_on_ground()
        path = [tuple(pose[:2]), self.waypoint[:2], *[w[:2] for w in self.route]]
        legs = list(zip(path[:-1], path[1:]))
        near = forest_map.CAN_AVOID_M
        if not any(min(seg_point_clearance(a, b, c) for a, b in legs) < near and distance(c, pose) > 0.6 for c in cans):
            return
        self._route_to_viewpoint(t, pose, cans, "transit_blocked_by_can")

    def _clear_the_viewpoint(self, t, pose):
        """A can lies where the robot wants to look around: move the viewpoint a little, or give it up."""
        v, cans = self.tour[self.k], self._cans_on_ground()
        near = [c for c in cans if distance(c, v["xy"]) < VIEWPOINT_CLEAR_M]
        if not near:
            return
        c = min(near, key=lambda c: distance(c, v["xy"]))
        towards_robot = math.atan2(pose[1] - c[1], pose[0] - c[0])
        for da in (0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5):
            a = towards_robot + da
            q = (c[0] + VIEWPOINT_MOVE_M * math.cos(a), c[1] + VIEWPOINT_MOVE_M * math.sin(a))
            if min(distance(q, o) for o in cans) < VIEWPOINT_CLEAR_M or not forest_map.path_is_clear([tuple(pose[:2]), q]):
                continue
            r = forest_map.route(pose[:2], q, cans)
            if r["ok"]:
                self.tour[self.k] = dict(v, xy=[round(q[0], 3), round(q[1], 3)])
                self.route = forest_map.with_headings(r["points"])
                self._next_waypoint(t, pose)
                return
        self._next_viewpoint(t, pose)

    def _stop_for_new_can(self, t, pose):
        new = [c for c in self.map.cans if c["id"] not in self.known and self.stop_new(c, pose)]
        if new:
            c = min(new, key=lambda c: distance(c["xy"], pose))
            self.stopped_for = dict(t=round(t, 2), can=c["id"], looks_done=self.scan["done"], looks_planned=self.scan["n"])
            self.scan["n"] = self.scan["done"]

    # ------------------------------------------------------------------ walking
    def _step(self, t, pose):
        if self.phase != "SCAN_LOOK":
            self.skip_checked = False
            if self.phase != "AIM":
                self.aimed = False
        return getattr(self, "_" + self.phase.lower())(t, pose)

    def _stand(self, t, pose):
        waited, g = t - self.t0, self.cfg
        if waited >= g["jaw_ready_timeout_s"] and not self.jaw_ready:
            self._fail(t, "jaw_not_ready")
        elif waited >= g["stand0_s"] and self.jaw_ready:
            if g["undock_m"] > 0:
                self._go(t, "UNDOCK")
                self.steer = self._careful(self.nominal, 30.0)
                ahead = g["undock_m"] + self.nominal[0]
                self.steer.start(t, undock_target(pose, ahead, self.nominal[1], g["station_box"], g["undock_away_m"]))
            else:
                self._next_exit(t, pose)
        return 0.0, 0.0

    def _undock(self, t, pose):
        return self._follow(t, pose, self._next_exit)

    _exit = _undock

    def _next_exit(self, t, pose):
        """Around the station first, then to the viewpoints."""
        if self.restance is not None:
            self._start_restance(t, pose)
        elif self.exits:
            w = self.exits.pop(0)
            self.steer = self._cruise(last=not self.exits, loaded=False, timeout_s=self.cfg["exit_timeout_s"])
            self.steer.start(t, fwd(w, self.nominal))
            self._go(t, "EXIT", waypoint=list(w))
        else:
            self._next_viewpoint(t, pose)

    def _next_viewpoint(self, t, pose):
        self.k += 1
        if self.k >= len(self.tour) or not self.in_time(t, self.k):
            self.k -= 1
            self._fail(t, "no_target_found")
            return
        self._route_to_viewpoint(t, pose, self._cans_on_ground(), "no_route_around_cans")

    def _route_to_viewpoint(self, t, pose, cans, why_not):
        v = self.tour[self.k]
        r = forest_map.route(pose[:2], v["xy"], cans)
        if r["ok"]:
            self.route = forest_map.with_headings(r["points"])
            self._next_waypoint(t, pose)
        else:
            self.refused.append(dict(viewpoint=v["name"], why=why_not, t=round(t, 2)))
            self._next_viewpoint(t, pose)

    def _next_waypoint(self, t, pose):
        if self.route:
            w = self.route.pop(0)
            self.steer = self._cruise(last=not self.route)
            self._walk_to(t, w, "TRANSIT")
            return
        target = self._point_to_aim_at()
        if target is None:
            self._start_scan(t, pose)
            return
        err, scan = bearing(pose, target["xy"]), self.cfg["scan"]
        self.aim = dict(target, t0=t, timeout_s=abs(err) / scan["rate_rad_s"] + scan["turn_timeout_s"])
        self._go(t, "AIM", at=target["id"])

    def _walk_to(self, t, w, phase):
        self.waypoint = tuple(w)
        self.steer.start(t, w[:2])
        self._go(t, phase, waypoint=list(w))

    def _transit(self, t, pose):
        return self._follow(t, pose, self._next_waypoint)

    # ------------------------------------------------------------------ looking around
    def _point_to_aim_at(self):
        """The first look goes straight at the can or place the robot came for."""
        if self.aim_at is not None or self.only is None:
            return self.aim_at
        c = self.map.get(self.only)
        return dict(id=c["id"], xy=[float(v) for v in c["xy"]]) if c is not None and c["status"] == "seen" else None

    def _aim(self, t, pose):
        scan, err = self.cfg["scan"], bearing(pose, self.aim["xy"])
        if abs(err) <= scan["lead_rad"] or t - self.aim["t0"] >= self.aim["timeout_s"]:
            self.aim, self.aimed = None, True
            self._start_scan(t, pose)
            return 0.0, 0.0
        return 0.0, math.copysign(scan["rate_rad_s"], err)

    def _start_scan(self, t, pose):
        v = self.tour[self.k]
        self.visited.append(v["name"])
        self.scan = dict(n=int(v["looks"]), done=1, yaw0=None, stand=(round(pose[0], 3), round(pose[1], 3)))
        self._go(t, "SCAN_LOOK", viewpoint=v["name"])

    def _scan_look(self, t, pose):
        """Stand still for one look. A view that is known already is skipped, unless the robot aimed at something."""
        scan = self.cfg["scan"]
        if not self.skip_checked and not self.aimed:
            left = self.scan["n"] - self.scan["done"]
            seen = self.coverage.seen_ahead(pose[:2], pose[2], left + 1, scan["step_rad"]) if left >= 1 else []
            if seen and min(seen) >= scan["skip_seen_fraction"]:
                self._go(t, "SELECT", nothing_new_in=left)
                return 0.0, 0.0
            if self.coverage.seen_fraction(*pose) >= scan["skip_seen_fraction"]:
                return self._look_done(t, pose)
            self.skip_checked = True
        if t - self.t0 >= scan["look_s"]:
            return self._look_done(t, pose, turn_now=False)
        return 0.0, 0.0

    def _look_done(self, t, pose, turn_now=True):
        if self.scan["done"] >= self.scan["n"]:
            self._go(t, "SELECT")
            return 0.0, 0.0
        self.scan["yaw0"] = pose[2]
        self._go(t, "SCAN_TURN")
        return self._scan_turn(t, pose) if turn_now else (0.0, 0.0)

    def _scan_turn(self, t, pose):
        scan = self.cfg["scan"]
        turned = abs(wrap(pose[2] - self.scan["yaw0"]))
        if turned >= scan["step_rad"] - scan["lead_rad"] or t - self.t0 >= scan["turn_timeout_s"]:
            self.scan["done"] += 1
            self._go(t, "SCAN_LOOK")
            return 0.0, 0.0
        return 0.0, scan["rate_rad_s"]

    # ------------------------------------------------------------------ choosing a can
    def _select(self, t, pose):
        """The nearest can that passes every test becomes the target; otherwise go on to the next viewpoint."""
        chosen = None
        for c in sorted(self.map.cans, key=lambda c: distance(c["xy"], pose)):
            chosen, why = self._consider(t, c, pose)
            self.why_not[c["id"]] = why
            if chosen:
                break
        if not chosen:
            self._next_viewpoint(t, pose)
            return 0.0, 0.0
        self.target, self.heading, self.detour = chosen
        self.est = CanEstimate()
        if self.detour:
            self._next_detour(t, pose)
        else:
            self._go(t, "FACE", can=self.target["id"])
        return 0.0, 0.0

    def _consider(self, t, c, pose):
        """-> ((can, heading at the end, detour points), None) or (None, reason)."""
        g, rule = self.cfg, self.cfg["selection"]
        clear = rule["min_obstacle_clear_m"]
        if c["id"] != self.only:
            return None, "not_requested"
        if c["status"] != "seen":
            return None, c["status"]
        if in_box(c["xy"], g["station_box"], rule["station_margin_m"]):
            return None, "in_station"
        if distance(c["xy"], pose) > g["select_max_range_m"]:
            return None, "too_far"
        if not self.map.consistent(c):
            return None, "not_confirmed"
        end, why = self._choose_end(c)
        if end is None:
            self.refused.append(dict(id=c["id"], why=why, t=round(t, 2)))
            return None, why
        goal, start = end["goal"], end["lane_start"]
        others = [o for o in self.map.obstacles(exclude=c) if not in_box(o, g["station_box"], rule["station_margin_m"])]
        detour = []
        if seg_point_clearance(pose[:2], start, c["xy"]) < clear:  # the straight way would step on the can itself
            detour = self._way_around(c, pose, start, clear)
            if not detour:
                return None, "no_way_around_can"
        path = [tuple(pose[:2]), *[w[:2] for w in detour], tuple(start), tuple(goal[:2])]
        legs = list(zip(path[:-1], path[1:]))
        if min([seg_point_clearance(a, b, o) for a, b in legs for o in others] + [9.0]) < clear:
            self._remember_blockers(c, [self.scan["stand"], *path[1:]], clear)
            return None, "lane_blocked_by_can"
        if min([distance(o, c["xy"]) for o in others] + [9.0]) < rule["min_can_isolation_m"]:
            self._remember_blockers(c, [tuple(c["xy"])] * 2, rule["min_can_isolation_m"])
            return None, "other_can_within_reach"
        if min(seg_box_clearance(a, b, g["station_box"]) for a, b in legs) < rule["min_station_clear_m"]:
            return None, "lane_near_station"
        if not all(in_box(p, g["map_bounds"], -rule["map_margin_m"]) for p in path):
            return None, "lane_outside_map"
        if not forest_map.path_is_clear(path[:-1]):
            return None, "path_blocked"
        return (c, goal[2], detour), None

    def _remember_blockers(self, c, path, clear):
        """Which cans would have to be collected first? The mission offers this can again once one of them is gone."""
        legs = list(zip(path[:-1], path[1:]))
        others = [o for o in self.map.cans if o["status"] == "seen" and o is not c]
        margin = clear + self.cfg["selection"]["blocker_margin_m"]
        self.in_the_way[c["id"]] = [
            o["id"] for o in others if min(seg_point_clearance(a, b, o["xy"]) for a, b in legs) < margin
        ]

    def _way_around(self, c, pose, start, clear):
        """A point beside the can from which the start of the lane can be reached without stepping on the can."""
        axis = self.map.axis_yaw(c)
        found = []
        for side in (1.0, -1.0):
            p = (c["xy"][0] - side * 1.4 * math.sin(axis), c["xy"][1] + side * 1.4 * math.cos(axis))
            if min(seg_point_clearance(pose[:2], p, c["xy"]), seg_point_clearance(p, start, c["xy"])) < clear:
                continue
            if forest_map.path_is_clear([pose[:2], p, start]):
                found.append((distance(p, pose) + distance(start, p), p))
        if not found:
            return []
        x, y = min(found)[1]
        return [(x, y, math.atan2(y - pose[1], x - pose[0]))]

    def _choose_end(self, c):
        """A lying can may be approached from either end. -> (dict(goal, lane_start), None) or (None, reason)."""
        z = float(np.median([o[0][2] for o in c["obs"]]))
        axis = self.map.axis_yaw(c)
        ends = []
        for towards in (axis, axis + math.pi):
            gx, gy, th = goal = can_goal(c["xy"], axis, towards, self.goal_rel)
            L = self.cfg["lane_stages_m"][0]
            start = (gx - L * math.cos(th), gy - L * math.sin(th))
            clear = forest_map.path_is_clear([start, (gx, gy)])
            plan = self.reach((float(c["xy"][0]), float(c["xy"][1]), z), axis, goal) if clear else None
            height = z - (forest_map.z_at(gx, gy) + STAND_HEIGHT_M)
            ends.append(dict(goal=goal, lane_start=start, height=height, clear=clear, plan=plan))
        self.reach_log.append(dict(id=c["id"], ends=[dict(clear=e["clear"], **(e["plan"] or {})) for e in ends]))
        good = [e for e in ends if e["plan"] and e["plan"]["feasible"]]
        if not good:
            return None, "out_of_reach" if any(e["clear"] for e in ends) else "lane_blocked"
        middle = 0.5 * sum(REACH_WINDOW_M)
        best = min(good, key=lambda e: abs(round(e["height"], 4) - middle))
        margin = max(good, key=lambda e: e["plan"]["score"])
        if margin["plan"]["score"] > best["plan"]["score"]:
            best = margin
        self.trims[c["id"]] = best["plan"]["trim_m"]
        return best, None

    # ------------------------------------------------------------------ walking up to the can
    def _next_detour(self, t, pose):
        if self.detour:
            w = self.detour.pop(0)
            self.steer = self._cruise(last=not self.detour)
            self.steer.p["cruise"] = min(self.steer.p["cruise"], self.cfg["reposition_speed_m_s"])
            self._walk_to(t, w, "REPOSITION")
        else:
            self.est = CanEstimate()
            self._go(t, "FACE", after="reposition")

    def _reposition(self, t, pose):
        return self._follow(t, pose, self._next_detour)

    def _face(self, t, pose):
        face, err = self.cfg["face"], bearing(pose, self.target["xy"])
        if abs(err) <= face["tol_rad"]:
            self._go(t, "PERCEIVE")
        elif t - self.t0 >= face["timeout_s"]:
            self._fail(t, "face_timeout")
        else:
            return 0.0, math.copysign(face["rate_rad_s"], err)
        return 0.0, 0.0

    def _perceive(self, t, pose):
        if self.est.ready():
            self._plan_lane(t, pose)
        elif t - self.t0 >= self.cfg["perceive_timeout_s"]:
            self._fail(t, "target_not_seen_again")
        return 0.0, 0.0

    def _plan_lane(self, t, pose):
        ahead, left, angle = self.goal_rel
        if self.restance is not None:
            self.trim = round(self.restance["goal_x"] - ahead, 4)
            self.goal_rel, heading = (self.restance["goal_x"], left, angle), pose[2]
        else:
            self.trim = self.trims.get(self.target["id"], 0.0)
            self.goal_rel, heading = (ahead + self.trim, left, angle), self.heading
        centre, axis = self.est.estimate()
        self.can = (float(centre[0]), float(centre[1]), axis)
        goal = can_goal(self.can[:2], axis, heading, self.goal_rel)
        lane = lane_targets(goal, (pose[0], pose[1], heading), self.nominal, self.cfg["lane_stages_m"])
        if self.restance is not None:
            lane["targets"] = []  # only the last few centimetres
        self._enter_lane(t, lane, can=list(self.can), goal=list(goal))

    def _final_target(self):
        return self.can[:2]

    def _lane(self, t, pose):
        return self._follow(t, pose, self._stage_done)

    def _start_restance(self, t, pose):
        """The arm could not plan from here: face the same can again and stand a little closer."""
        c = self.map.get(self.restance["can"])
        if c is None:
            self._fail(t, "restance_target_missing")
            return
        self.cfg = dict(self.cfg, stage_timeout_s=[self.restance["timeout_s"]])
        self.target, self.heading, self.est = c, pose[2], CanEstimate()
        self._go(t, "FACE", after="restance")

    def summary(self):
        return dict(
            super().summary(),
            target=None if self.target is None else self.target["id"],
            visited=self.visited,
            refused=self.refused,
            why_not=self.why_not,
            reach=self.reach_log,
            trim_m=self.trim,
            stopped_for=self.stopped_for,
            cans=self.map.summary(),
        )
