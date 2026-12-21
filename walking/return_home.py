"""Walk home and stand at a dock with a precision of a few centimetres.

The route ends a few metres from the station. There the robot picks the dock with the shortest clear way, walks down a straight
lane towards it and corrects two habits of the gait: it walks slightly sideways (the measured direction of travel is steered, not
the heading), and it always ends up a little beside the point it aims for (the mean of past errors is subtracted).
"""

import math

from walking.geometry import fwd, lane_targets, seg_box_clearance, seg_point_clearance, undock_target, wrap
from walking.supervisor import WalkSupervisor


def choose_dock(docks, pose, cfg):
    """The dock whose lane starts nearest, among those that keep clear of the station and of cans on the ground."""
    best = None
    for dock in docks:
        start = lane_targets(dock, pose, cfg["nominal"], cfg["lane_stages_m"])["prelane"]
        path = [tuple(pose[:2]), tuple(start), tuple(dock[:2])]
        legs = list(zip(path[:-1], path[1:]))
        to_can = min([seg_point_clearance(a, b, o) for a, b in legs for o in cfg["obstacles_xy"]] + [9.0])
        if seg_box_clearance(pose[:2], start, cfg["station_box"]) < cfg["min_station_clear_m"]:
            continue
        if to_can < cfg["min_obstacle_clear_m"]:
            continue
        walk = math.hypot(start[0] - pose[0], start[1] - pose[1])
        if best is None or walk < best[0]:
            best = (walk, dock)
    return None if best is None else best[1]


class ReturnSupervisor(WalkSupervisor):
    mode = "RETURN"

    def __init__(self, cfg, t0, **kw):
        super().__init__(cfg, t0, **kw)
        self.nominal = tuple(cfg["nominal"])
        self.route = [tuple(w) for w in cfg["route"]]
        self.docked = bool(cfg["undock_m"])  # a second try starts at the dock: step away from it first
        self.aim = None  # the dock, shifted by the usual docking error
        self.slip = 0.0  # angle between the heading and the direction of travel
        self.track = []
        self.speed = 0.0

    def _step(self, t, pose):
        if self.phase == "STAND":
            if t - self.t0 >= self.cfg["stand0_s"]:
                if self.docked:
                    self._undock(t, pose)
                else:
                    self._next_leg(t, pose)
            return 0.0, 0.0
        if self.phase in ("UNDOCK", "TRANSIT"):
            return self._follow(t, pose, self._next_leg)
        if self.phase == "LANE":
            if self.stage >= 1:
                self.steer.target = self._point_ahead(pose)
                pose = self._travel_pose(t, pose)
            speed, yaw_rate = self._follow(t, pose, self._stage_done)
            self.speed = speed
            return speed, yaw_rate
        if self.phase == "ALIGN":
            align = self.cfg["final_align"]
            err = wrap(self.aim[2] - pose[2])
            if abs(err) <= align["tol_rad"] or t - self.t0 >= align["timeout_s"]:
                self._go(t, "STAND_END", yaw_err=err)
                return 0.0, 0.0
            return 0.0, math.copysign(align["rate_rad_s"], err)
        raise RuntimeError(self.phase)

    def _undock(self, t, pose):
        g, (ahead, left) = self.cfg, self.nominal
        self.docked = False
        self._go(t, "UNDOCK")
        self.steer = self._careful(self.nominal, 30.0)
        self.steer.start(t, undock_target(pose, g["undock_m"] + ahead, left, g["station_box"], g["undock_away_m"]))

    def _next_leg(self, t, pose):
        if self.route:
            w = self.route.pop(0)
            self.steer = self._cruise(last=not self.route)
            self.steer.start(t, w[:2])
            self._go(t, "TRANSIT", waypoint=list(w))
            return
        g = self.cfg
        self.dock = choose_dock([tuple(d["pose"]) for d in g["docks"]], pose, g)
        if self.dock is None:
            self._fail(t, "no_clear_dock_lane")
            return
        # aim beside the dock by the usual error, so that the robot ends up on it
        ex, ey, eth = next(d["usual_error"] for d in g["docks"] if tuple(d["pose"]) == self.dock)
        gx, gy, th = self.dock
        c, s = math.cos(th), math.sin(th)
        self.aim = (gx - (c * ex - s * ey), gy - (s * ex + c * ey), wrap(th - eth))
        self._enter_lane(t, lane_targets(self.aim, pose, self.nominal, g["lane_stages_m"]), dock=list(self.dock))

    def _final_target(self):
        return self.lane["final"]

    def _lane_done(self, t):
        self._go(t, "ALIGN", slip_rad=self.slip)

    def _point_ahead(self, pose):
        """A point on the lane a little ahead of the robot: steering for it pulls the robot onto the line."""
        gx, gy, th = self.aim
        c, s = math.cos(th), math.sin(th)
        along = (pose[0] - gx) * c + (pose[1] - gy) * s
        ahead = min(self.cfg["lookahead_m"], self.nominal[0] - along)
        return fwd((gx + along * c, gy + along * s, th), (ahead, self.nominal[1]))

    def _travel_pose(self, t, pose):
        """The pose with the heading replaced by the measured direction of travel."""
        g = self.cfg["course"]
        if self.speed < g["min_speed_m_s"]:  # turning or nearly stopped: nothing to measure
            self.track = []
            return (pose[0], pose[1], pose[2] + self.slip)
        self.track.append((t, *pose))
        self.track = [p for p in self.track if t - p[0] <= g["window_s"]]
        t0, x0, y0, _ = self.track[0]
        dx, dy = pose[0] - x0, pose[1] - y0
        if t - t0 >= 0.8 * g["window_s"] and math.hypot(dx, dy) >= g["min_travel_m"]:
            mean = math.atan2(sum(math.sin(p[3]) for p in self.track), sum(math.cos(p[3]) for p in self.track))
            slip = max(-g["max_rad"], min(g["max_rad"], wrap(math.atan2(dy, dx) - mean)))
            self.slip += g["alpha"] * (slip - self.slip)
        return (pose[0], pose[1], pose[2] + self.slip)
