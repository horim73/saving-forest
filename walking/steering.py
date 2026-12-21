"""Steering laws: turn a pose and a target point into a walking command (forward speed, yaw rate).

Two laws are used. CruiseTarget covers ground: it speeds up gently, slows on steep ground and turns in place only for sharp
corners. ApproachTarget is the careful one: it stops the robot so that a point (a can, a dock) sits at a chosen place in front of
the trunk. Both are plain arithmetic on (x, y, yaw); neither knows about the simulator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# command modes
ALIGN, TRACK, REACHED, STAND = "ALIGN", "TRACK", "REACHED", "STAND"
# status of a steering law
IDLE, RUNNING, ARRIVED, FAILED = "IDLE", "RUNNING", "ARRIVED", "FAILED"


def wrap(a: float) -> float:
    """Angle in (-pi, pi]."""
    a = math.fmod(a + math.pi, 2.0 * math.pi)
    if a <= 0.0:
        a += 2.0 * math.pi
    return a - math.pi


@dataclass
class Command:
    vx: float
    yaw_rate: float
    mode: str
    index: int
    dist_m: float = float("nan")
    heading_err_rad: float = float("nan")


def in_trunk_frame(pose, target_xy):
    """World point -> (forward, left) in the frame of the trunk."""
    x, y, yaw = pose
    dx, dy = target_xy[0] - x, target_xy[1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy


CRUISE_DEFAULTS = dict(
    cruise=0.16,
    min_speed=0.05,
    approach_speed=0.08,
    accel_m_s2=0.10,
    track_yaw_max=0.30,
    k_yaw=1.0,
    turn_max=0.40,
    turn_min=0.10,
    align_enter_rad=0.60,
    align_exit_rad=0.15,
    pass_tol_m=0.30,
    final_tol_m=0.15,
    slow_radius_m=0.60,
    slope_full_deg=4.0,
    slope_stop_deg=8.0,
    slope_min_frac=0.5,
    timeout_s=90.0,
)


class CruiseTarget:
    """Walk to a point at cruise speed. A point that is not the last of its route is passed without slowing down."""

    def __init__(self, final=True, slope_at=None, **kw):
        unknown = set(kw) - set(CRUISE_DEFAULTS)
        if unknown:
            raise TypeError(f"unknown CruiseTarget parameters {sorted(unknown)}")
        self.p = dict(CRUISE_DEFAULTS, **kw)
        self.final = final
        self.slope_at = slope_at
        self.status, self.reason, self.t0, self.target, self.info = IDLE, "", 0.0, None, {}
        self.v, self.t_last, self.mode = 0.0, None, TRACK

    @property
    def timeout_s(self):
        return self.p["timeout_s"]

    def start(self, t, target_xy):
        self.status, self.reason, self.t0 = RUNNING, "", t
        self.target = (float(target_xy[0]), float(target_xy[1]))
        self.t_last, self.mode = t, TRACK

    def _speed_limit(self, pose):
        """Cruise speed, reduced on steep ground."""
        p = self.p
        v = p["cruise"]
        if self.slope_at is not None:
            slope = float(self.slope_at(pose[0], pose[1]))
            if slope > p["slope_full_deg"]:
                span = max(1e-6, p["slope_stop_deg"] - p["slope_full_deg"])
                v *= 1 - (1 - p["slope_min_frac"]) * min(1.0, (slope - p["slope_full_deg"]) / span)
        return v

    def tick(self, t, pose) -> Command:
        if self.status != RUNNING:
            return Command(0.0, 0.0, STAND, 0)
        p = self.p
        dt = max(0.0, t - (self.t_last if self.t_last is not None else t))
        self.t_last = t
        dx, dy = self.target[0] - pose[0], self.target[1] - pose[1]
        dist = math.hypot(dx, dy)
        e = wrap(math.atan2(dy, dx) - pose[2])
        self.info = dict(dist=dist, bearing_err=e)
        if dist <= (p["final_tol_m"] if self.final else p["pass_tol_m"]):
            self.status = ARRIVED
            self.v = 0.0 if self.final else self.v
            return Command(0.0, 0.0, REACHED, 0, dist, e)
        if t - self.t0 >= p["timeout_s"]:
            self.status, self.reason = FAILED, "timeout"
            return Command(0.0, 0.0, STAND, 0)
        if self.mode == ALIGN and abs(e) < p["align_exit_rad"]:
            self.mode = TRACK
        elif self.mode != ALIGN and abs(e) > p["align_enter_rad"]:
            self.mode = ALIGN
        if self.mode == ALIGN:
            self.v = 0.0
            rate = math.copysign(min(p["turn_max"], max(p["turn_min"], p["k_yaw"] * abs(e))), e)
            return Command(0.0, rate, ALIGN, 0, dist, e)
        want = self._speed_limit(pose)
        if self.final and dist < p["slow_radius_m"]:
            want = min(want, max(p["approach_speed"], want * dist / p["slow_radius_m"]))
        want *= max(0.0, math.cos(e))  # slow down while the heading is off
        want = max(p["min_speed"], want)
        self.v = min(want, self.v + p["accel_m_s2"] * dt) if want > self.v else want
        rate = max(-p["track_yaw_max"], min(p["track_yaw_max"], p["k_yaw"] * e))
        return Command(max(p["min_speed"], self.v), rate, TRACK, 0, dist, e)


class ApproachTarget:
    """Walk until `target` sits at `nominal` = (forward, left) in the trunk frame.

    Without a lane the forward speed is proportional to the distance left and capped at `fine_speed`. `follow_lane` switches to the
    lane law used on the way to a can or a dock: intermediate points are passed at a constant speed with a loose tolerance, and on
    the last stage the speed follows a braking curve, v = sqrt(2 a d), so the robot does not crawl.
    """

    def __init__(
        self,
        nominal=(0.5408, -0.0135),
        fine_speed=0.08,
        min_speed=0.05,
        tol_x_m=0.02,
        tol_yaw_rad=0.04,
        k_x=0.5,
        k_yaw=1.0,
        yaw_max=0.10,
        turn_min=0.08,
        turn_max=0.15,
        turn_only_above_rad=0.25,
        timeout_s=20.0,
    ):
        self.nominal = nominal
        self.fine_speed, self.min_speed = fine_speed, min_speed
        self.tol_x, self.tol_yaw = tol_x_m, tol_yaw_rad
        self.k_x, self.k_yaw = k_x, k_yaw
        self.yaw_max, self.turn_min, self.turn_max = yaw_max, turn_min, turn_max
        self.turn_only = turn_only_above_rad
        self.timeout_s = timeout_s
        self.status, self.reason, self.t0, self.target, self.info = IDLE, "", 0.0, None, {}
        self.lane, self.last_stage, self.lane_speed = None, True, 0.0

    def start(self, t, target_xy):
        self.status, self.reason, self.t0, self.target = RUNNING, "", t, tuple(target_xy)

    def follow_lane(self, lane: dict, last_stage: bool):
        self.lane, self.last_stage, self.lane_speed = lane, bool(last_stage), 0.0

    def errors(self, pose):
        """(distance still to walk, sideways error, bearing error) of the target against its nominal place."""
        cx, cy = in_trunk_frame(pose, self.target)
        nx, ny = self.nominal
        return cx - nx, cy - ny, wrap(math.atan2(cy, cx) - math.atan2(ny, nx))

    def _forward_speed(self, ex, tol_x):
        lane = self.lane
        if lane is None:
            return min(self.fine_speed, max(self.min_speed, self.k_x * ex))
        if not self.last_stage:
            return lane["v_lane"]
        left = max(0.0, ex - tol_x - self.lane_speed * lane["lag_s"])
        return min(lane["v_lane"], max(self.min_speed, math.sqrt(2.0 * lane["a_dec"] * left)))

    def tick(self, t, pose) -> Command:
        if self.status != RUNNING:
            return Command(0.0, 0.0, STAND, 0)
        ex, ey, b = self.errors(pose)
        self.info = dict(ex=ex, ey=ey, bearing_err=b)
        passing = self.lane is not None and not self.last_stage
        tol_x = self.lane["via_tol_m"] if passing else self.tol_x
        tol_yaw = self.lane["via_tol_rad"] if passing else self.tol_yaw
        if ex <= tol_x and abs(b) <= tol_yaw:
            self.status = ARRIVED
            return Command(0.0, 0.0, REACHED, 0, ex, b)
        if t - self.t0 >= self.timeout_s:
            self.status, self.reason = FAILED, "timeout"
            return Command(0.0, 0.0, STAND, 0)
        if ex > tol_x and abs(b) <= self.turn_only:
            vx = self._forward_speed(ex, tol_x)
            self.lane_speed = vx
            rate = 0.0 if abs(b) < 0.02 else max(-self.yaw_max, min(self.yaw_max, self.k_yaw * b))
            return Command(vx, rate, TRACK, 0, ex, b)
        self.lane_speed = 0.0
        rate = math.copysign(min(self.turn_max, max(self.turn_min, self.k_yaw * abs(b))), b)
        return Command(0.0, rate, ALIGN, 0, ex, b)
