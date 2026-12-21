"""Notice when a can is no longer where the map says it is.

A can may roll away after the robot saw it. When a mapped can should be in full view, well inside the image, close enough and with
nothing in front of it, and is still not detected twice, its entry in the map is marked `absent`. Seeing it again brings it back.
"""

from __future__ import annotations

import math

import numpy as np

from robot.settings import SETTINGS
from seeing.image_edge import edge_gap_px, outline_px
from seeing.perception import MOUNTS, PARAMS
from walking.geometry import wrap

CFG = SETTINGS["seeing"]["missing_cans"]


def in_plain_view(xyz, axis, frame, mount) -> bool:
    intr = mount.intrinsics
    px = outline_px(xyz, axis, frame.T_world_optical, intr)
    if px is None or edge_gap_px(px, intr) < CFG["margin_px"]:
        return False
    Q = np.linalg.inv(np.asarray(frame.T_world_optical, float)) @ np.r_[np.asarray(xyz, float), 1.0]
    if float(np.linalg.norm(Q[:3])) > PARAMS[mount.name].max_range_m - CFG["range_margin_m"]:
        return False
    u, v = intr.fx * Q[0] / Q[2] + intr.cx, intr.fy * Q[1] / Q[2] + intr.cy
    z = float(np.asarray(frame.depth)[int(round(v)), int(round(u))])
    return math.isfinite(z) and z > 0 and z >= float(Q[2]) - CFG["occlusion_tol_m"]


class MissingCans:
    """Counts, per can, how often it was in plain view and not detected."""

    def __init__(self):
        self.misses = {}
        self.log = []

    def update(self, cans, t, pose, frames, gates, phase):
        """One look: `cans` are map entries, already updated with the detections of this look (entry time == t)."""
        for c in cans:
            key = c["id"]
            if c["t"] == t:
                if c["status"] == "absent":
                    c["status"] = "seen"
                    self.log.append(dict(t=round(t, 3), can=key, event="seen_again"))
                self.misses.pop(key, None)
                continue
            if phase not in CFG["phases"] or c["status"] != "seen":
                continue
            P = np.median(np.array([o[0] for o in c["obs"]], float), axis=0)
            axis = np.asarray(c["obs"][-1][1], float)
            dx, dy = P[0] - pose[0], P[1] - pose[1]
            bearing = wrap(math.atan2(dy, dx) - pose[2])
            if not gates["range_m"][0] <= math.hypot(dx, dy) <= CFG["max_range_m"]:
                continue
            if abs(bearing) > math.radians(gates["bearing_max_deg"] - CFG["bearing_margin_deg"]):
                continue
            if not any(in_plain_view(P, axis, frames[m.name], m) for m in MOUNTS if m.name in frames):
                continue
            self.misses[key] = self.misses.get(key, 0) + 1
            if self.misses[key] >= CFG["min_misses"]:
                c["status"] = "absent"
                self.log.append(dict(t=round(t, 3), can=key, event="gone", xy=[round(float(v), 4) for v in c["xy"]]))
