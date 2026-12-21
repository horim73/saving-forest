"""What approaching a can and returning home have in common: walking a lane, standing still, giving up.

A supervisor is a small state machine. At every policy step the runner gives it the time and the pose and gets back a walking
command. `phase` names what it is doing, `log` records every change of phase, and `fault` says why it gave up.
"""

import math

from robot.settings import SETTINGS
from walking.steering import ApproachTarget, CruiseTarget

LANE = SETTINGS["walking"]["lane"]


class WalkSupervisor:
    mode = None  # APPROACH or RETURN

    def __init__(self, cfg, t0, slope_at=None, loaded=False):
        """cfg: settings of this walk. slope_at(x, y): ground slope in degrees. loaded: there are cans in the bin."""
        self.cfg, self.slope_at, self.loaded = cfg, slope_at, bool(loaded)
        self.phase, self.t0, self.log, self.fault = "STAND", t0, [], None
        self.can = None  # (x, y, axis direction) of the target can
        self.dock = None
        self.lane = None
        self.stage = 0  # which target of the lane is next
        self.steer = None  # the steering law in use
        self.final_relative = None  # where the can lies at the end, as the cameras see it: (forward, left, angle)
        self.jaw_ready = True  # set by the runner while the jaw moves to its rest position
        self._turn = (0.0, None)

    # ------------------------------------------------------------------ helpers
    def _go(self, t, phase, **why):
        self.log.append(dict(t=round(t, 3), frm=self.phase, to=phase, **why))
        self.phase, self.t0 = phase, t

    def _fail(self, t, why, **kw):
        self.fault = why
        self._go(t, "FAILED", reason=why, **kw)

    def _gentle_turn(self, t, speed, yaw_rate):
        """Turning on the spot starts slowly and speeds up at a bounded rate."""
        slew = self.cfg["turn_slew"]
        before, t_before = self._turn
        if abs(speed) <= 1e-6 and yaw_rate != 0.0:
            limit = float(slew["start_rad_s"])
            if t_before is not None and before * yaw_rate > 0:
                limit = max(limit, abs(before) + float(slew["accel_rad_s2"]) * max(0.0, t - t_before))
            if abs(yaw_rate) > limit:
                yaw_rate = math.copysign(limit, yaw_rate)
        self._turn = (yaw_rate, t)
        return speed, yaw_rate

    def _careful(self, nominal, timeout_s):
        """The slow steering law that ends with a point exactly at `nominal` in front of the trunk."""
        return ApproachTarget(nominal=tuple(nominal), timeout_s=timeout_s)

    def _cruise(self, last, loaded=None, **override):
        """The fast steering law. Between the points of one route it does not slow down."""
        c = dict(self.cfg["cruise"], timeout_s=self.cfg["transit_timeout_s"])
        speed = c.pop("cruise_loaded")
        if self.loaded if loaded is None else loaded:
            c["cruise"] = speed
        c.update(override)
        steer = CruiseTarget(final=last, slope_at=self.slope_at, **c)
        if isinstance(self.steer, CruiseTarget) and not self.steer.final:
            steer.v = self.steer.v
        return steer

    def _follow(self, t, pose, arrived):
        """One tick of the current steering law; calls arrived(t, pose) at the target."""
        cmd = self.steer.tick(t, pose)
        if self.steer.status == "ARRIVED":
            arrived(t, pose)
            return 0.0, 0.0
        if self.steer.status == "FAILED":
            self._fail(t, f"{self.phase.lower()}_{self.steer.reason}")
            return 0.0, 0.0
        return float(cmd.vx), float(cmd.yaw_rate)

    # ------------------------------------------------------------------ the lane
    nominal = None  # where the final target must end up in front of the trunk: (forward, left)

    def _final_target(self):
        raise NotImplementedError

    def _enter_lane(self, t, lane, **why):
        self.lane = lane
        self._go(t, "LANE", **why)
        self.stage = 0
        self._start_stage(t)

    def _on_last_stage(self):
        return self.stage >= len(self.lane["targets"])

    def _start_stage(self, t):
        timeouts = self.cfg["stage_timeout_s"]
        self.steer = self._careful(self.nominal, timeouts[min(self.stage, len(timeouts) - 1)])
        self.steer.start(t, self._final_target() if self._on_last_stage() else self.lane["targets"][self.stage])
        self.steer.follow_lane(LANE, last_stage=self._on_last_stage())

    def _stage_done(self, t, pose):
        self.log.append(dict(t=round(t, 3), stage=self.stage, arrived=True))
        if self._on_last_stage():
            self._lane_done(t)
        else:
            self.stage += 1
            self._start_stage(t)

    def _lane_done(self, t):
        self._go(t, "STAND_END")

    # ------------------------------------------------------------------ one step
    def _step(self, t, pose):
        raise NotImplementedError

    def update(self, t, pose):
        """-> (forward speed, yaw rate) for the next policy step."""
        if self.phase in ("DONE", "FAILED"):
            return self._gentle_turn(t, 0.0, 0.0)
        if self.phase == "STAND_END":
            if t - self.t0 >= self.cfg["stand_end_s"]:
                self._go(t, "DONE")
            return self._gentle_turn(t, 0.0, 0.0)
        return self._gentle_turn(t, *self._step(t, pose))

    def wants_perception(self, t):
        return False

    def summary(self):
        return dict(
            mode=self.mode,
            phase=self.phase,
            fault=self.fault,
            log=self.log,
            can=None if self.can is None else list(self.can),
            dock=None if self.dock is None else list(self.dock),
            final_relative=None if self.final_relative is None else list(self.final_relative),
        )
