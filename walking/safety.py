"""When to stop: every limit that ends a mission while the robot walks.

The monitor looks at each simulation step and returns the names of the limits that were crossed. One name is enough to stop. Limits
with a duration only trip when the condition lasts that long.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Limits:
    fall_height_above_terrain_m: float
    fall_upright_cos: float
    tilt_deg: float
    settle_s: float  # tilt and torque are not judged in the first seconds of a mission
    penetration_m: float
    speed_xy_m_s: float
    yaw_rate_rad_s: float
    saturation_s: float
    joint_excess_rad: float
    nonfoot_terrain_steps: int
    self_contact_steps: int
    no_support_s: float
    static_body_steps: int
    static_foot_steps: int
    litter_steps: int
    map_margin_m: float


class SafetyMonitor:
    def __init__(self, nu: int, dt: float, limits: Limits):
        self.L, self.dt = limits, dt
        self.saturated = np.zeros(nu, dtype=int)
        self.count = {}

    def _lasting(self, key, condition):
        """Number of steps in a row for which the condition held."""
        self.count[key] = self.count.get(key, 0) + 1 if condition else 0
        return self.count[key]

    def update(
        self,
        *,
        t,
        finite,
        warnings,
        height_above_terrain,
        upright_cos,
        tilt_deg,
        solver_capped,
        penetration,
        speed_xy,
        yaw_rate,
        saturated,
        joint_excess,
        n_nonfoot_terrain,
        n_self,
        n_feet,
        n_static_body,
        n_static_foot,
        n_litter,
        inside_map,
    ) -> list:
        L, bad = self.L, []
        if not finite:
            bad.append("not_a_number")
        if warnings:
            bad.append("mujoco_warning")
        if height_above_terrain < L.fall_height_above_terrain_m or upright_cos < L.fall_upright_cos:
            bad.append("fall")
        if t >= L.settle_s and tilt_deg > L.tilt_deg:
            bad.append("trunk_tilt")
        if solver_capped:
            bad.append("solver_did_not_converge")
        if penetration > L.penetration_m:
            bad.append("penetration")
        if speed_xy > L.speed_xy_m_s or abs(yaw_rate) > L.yaw_rate_rad_s:
            bad.append("too_fast")
        if t >= L.settle_s:
            self.saturated = np.where(np.asarray(saturated, dtype=bool), self.saturated + 1, 0)
            if self.saturated.max() * self.dt > L.saturation_s + 1e-12:
                bad.append("motor_at_its_limit")
        if joint_excess > L.joint_excess_rad:
            bad.append("joint_beyond_range")
        if self._lasting("body_on_ground", n_nonfoot_terrain) >= L.nonfoot_terrain_steps:
            bad.append("body_on_ground")
        if self._lasting("self", n_self) >= L.self_contact_steps:
            bad.append("self_collision")
        if self._lasting("in_the_air", n_feet == 0) * self.dt > L.no_support_s + 1e-12:
            bad.append("no_foot_on_ground")
        if self._lasting("static_body", n_static_body) >= L.static_body_steps:
            bad.append("body_against_tree_or_rock")
        if self._lasting("static_foot", n_static_foot) >= L.static_foot_steps:
            bad.append("foot_against_tree_or_rock")
        if self._lasting("litter", n_litter) >= L.litter_steps:
            bad.append("touched_litter")
        if not inside_map:
            bad.append("left_the_map")
        return bad
