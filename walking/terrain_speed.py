"""Walk slower on tilted ground, using only what the robot feels.

The speed limit comes from the tilt of the trunk (as an onboard inertial sensor would measure it) and from the commanded yaw
rate. The tilt estimate reacts fast when the trunk tilts and recovers slowly, and the limit itself falls at a bounded rate, so the
gait never sees a jump. The governor can only lower a commanded speed, never raise it.
"""

from __future__ import annotations

import math

import numpy as np

from robot.state import projected_gravity


def felt_tilt_deg(quat_wxyz):
    """Tilt of the trunk from the measured direction of gravity."""
    g = projected_gravity(quat_wxyz)
    return math.degrees(math.acos(max(-1.0, min(1.0, -g[2] / max(1e-12, float(np.linalg.norm(g)))))))


class SpeedGovernor:
    def __init__(self, cfg, dt):
        self.cfg, self.dt = cfg, float(dt)
        self.tilt = None
        self.cap = None

    def _limit(self, yaw_rate):
        c, tilt = self.cfg, self.tilt
        if tilt <= c["tilt_full_deg"]:
            v = c["v_flat"]
        elif tilt >= c["tilt_slow_deg"]:
            v = c["v_slope"]
        else:
            v = c["v_flat"] - (c["v_flat"] - c["v_slope"]) * (tilt - c["tilt_full_deg"]) / (c["tilt_slow_deg"] - c["tilt_full_deg"])
        return min(v, c["v_turn"]) if abs(yaw_rate) >= c["turn_rad_s"] else v

    def step(self, quat_wxyz, speed, yaw_rate):
        c = self.cfg
        now = felt_tilt_deg(quat_wxyz)
        if self.tilt is None:
            self.tilt = now
        else:
            tau = c["attack_s"] if now > self.tilt else c["release_s"]
            self.tilt += (1.0 if tau <= 0 else min(1.0, self.dt / tau)) * (now - self.tilt)
        target = self._limit(yaw_rate)
        if self.cap is not None and target < self.cap:
            target = max(target, self.cap - c["decel_m_s2"] * self.dt)
        self.cap = target
        return math.copysign(self.cap, speed) if abs(speed) > self.cap else speed
