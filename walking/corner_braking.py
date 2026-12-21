"""Brake before turning on the spot.

A steering law may ask for "stop and turn" in a single control step. A walking robot cannot do that: it kept its momentum and
drove a foot into the ground at the corner. This filter ramps the forward speed down first, holds still for a moment so that all
four feet can be placed, and only then lets the turn through. Gentle speed changes and slow commands pass unchanged.
"""

from __future__ import annotations


class CornerBraking:
    def __init__(self, decel_m_s2, settle_s, v_brake_m_s, v_stop_m_s):
        self.decel, self.settle_s = float(decel_m_s2), float(settle_s)
        self.v_brake, self.v_stop = float(v_brake_m_s), float(v_stop_m_s)
        self.v, self.t, self.phase, self.t_settle = 0.0, None, "PASS", None

    def __call__(self, t, vx, yaw_rate):
        dt = 0.0 if self.t is None else max(0.0, t - self.t)
        self.t = t
        if self.phase == "SETTLE":
            if t - self.t_settle < self.settle_s:
                return 0.0, 0.0
            self.phase = "PASS"
        ramp = self.v - self.decel * dt
        if self.phase == "PASS" and vx < ramp - 1e-9 and self.v > self.v_brake:
            self.phase = "BRAKE"
        if self.phase == "BRAKE":
            if vx >= ramp:  # the request is above the ramp again: follow it
                self.phase = "PASS"
            else:
                stopping = abs(vx) <= 1e-6
                v = max(0.0, ramp)
                if stopping and v <= self.v_stop:
                    self.phase, self.t_settle, self.v = "SETTLE", t, 0.0
                    return 0.0, 0.0
                self.v = v
                return v, (0.0 if stopping else yaw_rate)
        self.v = max(0.0, vx)
        return vx, yaw_rate
