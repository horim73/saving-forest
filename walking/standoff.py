"""Where to stop first when walking up to a can: about 2 m away, on open ground, with a free way to one end of the can."""

import math

from walking import forest_map
from walking.approach import STAND_HEIGHT_M, VIEWPOINT_CLEAR_M, distance
from walking.geometry import can_goal, in_box, seg_point_clearance

RINGS_M = (2.0, 1.8, 2.4)
DIRECTIONS = 16


def _ring(xy, r):
    for k in range(DIRECTIONS):
        a = 2 * math.pi * k / DIRECTIONS
        p = (xy[0] + r * math.cos(a), xy[1] + r * math.sin(a))
        if forest_map.is_open_ground(*p):
            yield round(p[0], 3), round(p[1], 3)


def nearest_standoff(xy, here):
    """The point on the first usable ring that is nearest to the robot, or None."""
    for r in RINGS_M:
        points = list(_ring(xy, r))
        if points:
            return min(points, key=lambda p: distance(p, here))
    return None


def _free_ends(p, ends, target, others, clear, target_clear):
    """How good is standing at p: sum of the weights of the can's ends that can be reached in a straight walk."""
    if any(distance(p, o) < VIEWPOINT_CLEAR_M for o in [*others, target]):
        return 0
    n = 0
    for start, goal, weight in ends:
        past_target = seg_point_clearance(p, start, target)
        if past_target < min(target_clear, distance(start, target) - 1e-9):
            continue
        if all(min(seg_point_clearance(p, start, o), seg_point_clearance(start, goal, o)) >= clear for o in others):
            n += weight
    return n


def standoff(can, here, canmap, cfg, station_box):
    """Standoff point for a mapped can. The nearest one is kept unless another can is in the way and a better place exists."""
    rule = cfg["selection"]
    base = nearest_standoff(can["xy"], here)
    others = [
        tuple(float(v) for v in o)
        for o in canmap.obstacles(exclude=can)
        if not in_box(o, station_box, rule["station_margin_m"])
    ]
    if base is None or not others:
        return base
    target, axis = tuple(float(v) for v in can["xy"]), canmap.axis_yaw(can)
    z = sorted(float(o[0][2]) for o in can["obs"])[len(can["obs"]) // 2]
    ends = []
    for towards in (axis, axis + math.pi):
        gx, gy, th = can_goal(target, axis, towards, cfg["goal_rel"])
        L = cfg["lane_stages_m"][0]
        low = z - (forest_map.z_at(gx, gy) + STAND_HEIGHT_M) < rule["low_end_m"]  # hard for the arm to reach
        ends.append(((gx - L * math.cos(th), gy - L * math.sin(th)), (gx, gy), 1 if low else 2))
    clear = rule["min_obstacle_clear_m"]

    def score(p):
        return _free_ends(p, ends, target, others, clear + rule["standoff_margin_m"], clear)

    before, wanted = score(base), max(e[2] for e in ends)
    if before >= wanted:
        return base
    better = [(-score(p), distance(p, here), p) for r in RINGS_M for p in _ring(target, r)]
    better = [b for b in better if -b[0] > before and -b[0] >= wanted]
    return min(better, key=lambda b: b[:2])[2] if better else base
