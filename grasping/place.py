"""Puts a held can into the bin: choose a free place, carry the can there without letting it creep in the pads, let go,
bring the arm back.

Places were searched beforehand (grasping/tables/placements.json). Here each one is checked again with the real stance, the
real can in the pads and the cans that are already in the bin.
"""

import json
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from grasping.bin_scene import LANDING_CLEAR, STORED_CLEAR, segment_distance, yaw_axis
from grasping.collector import HOLD_TORQUE, JAW_TRAVEL, KP, soft_step
from grasping.kinematics import CAN_HALF_LENGTH, CAN_RADIUS, JAW_OPEN, ease, ease_with_cruise
from grasping.touch import GRIP_MIN, TOOL_STILL, Steady
from robot.paths import PLACEMENTS

EMPTY_BIN_CHECKS, FLOOR_CHECKS, PILE_CHECKS = 6, 10, 8
CREEP_LIMIT = 1.35  # a place may cost this much more creep than the best one
SCREEN_SLACK = 0.005  # m, the quick look at a place may be this optimistic; the full check decides
PILE_DROP_MAX = 0.040  # m, longest gap between a released can and the pile below it
STEP_DOWN = 0.005  # m between two points of a way down
CREEP_PER_TURN = 5.8  # mm s / rad^2, measured: creep of a held can per unit of `turning`
LOWER_SPEED, LINK_SPEED, SEGMENT_LEAST = 0.06, 0.25, 3.0  # m/s, rad/s, s
GRAVITY = np.array([0.0, 0.0, -9.81])


@dataclass
class Place:
    via: np.ndarray | None  # a pose on the way that keeps the arm away from the bin
    way_down: list
    creep: tuple  # how much the can would creep on the way there and from the via on
    path: dict | None = field(default=None)  # the faster way there, if one was found

    @property
    def depth(self):
        return STEP_DOWN * (len(self.way_down) - 1)


def choose_place(scene, q, config):
    """The first place that passes every check, or None. Free floor first; if there is none, on top of the pile."""
    table = json.loads(PLACEMENTS.read_text())
    q, vias = np.asarray(q, float), [np.asarray(v, float) for v in table["vias"]]
    rows = table["places"]
    if scene.stored:
        place = _beside_stored(scene, q, rows, vias, table["usual"])
    else:
        checked = (_checked(scene, q, row, vias) for row in rows[: table["usual"]][:EMPTY_BIN_CHECKS])
        place = next((p for p in checked if p is not None), None)
    if place is not None:
        place.path = faster_path(scene, q, place, config)
    return place


def _checked(scene, q, row, vias):
    down = [np.asarray(w, float) for w in row["way_down"]]
    via = None if row["via"] is None else vias[row["via"]]
    ok = (
        scene.way_clear(q, down[0] if via is None else via)
        and (via is None or scene.way_clear(via, down[0]))
        and scene.ways_clear(down)
        and scene.can_open(down[-1])
        and scene.fall(down[-1])[0]
    )
    if not ok:
        return None
    first = scene.turning(q, down[0] if via is None else via, ease_with_cruise, 400)
    second = 0.0 if via is None else scene.turning(via, down[0], ease_with_cruise, 200)
    return Place(via, down, (CREEP_PER_TURN * first, CREEP_PER_TURN * second))


def _gaps(scene, row):
    """Quick look without the arm: gap to the stored cans at the release and once the can lies on the floor."""
    axis = scene.trunk_R @ yaw_axis(row["yaw_deg"])
    p = scene.trunk_pos + scene.trunk_R @ np.asarray(row["centre"], float)

    def gap(at):
        a, b = at - CAN_HALF_LENGTH * axis, at + CAN_HALF_LENGTH * axis
        return min(segment_distance(a, b, *line) - 2 * CAN_RADIUS for line in scene.stored_cans)

    return gap(p), gap(p - [0, 0, row["drop_m"]])


def _beside_stored(scene, q, rows, vias, usual):
    limit = CREEP_LIMIT * rows[0]["creep_mm"]
    usable = [(i, row, *_gaps(scene, row)) for i, row in enumerate(rows) if i < usual or row["creep_mm"] <= limit]
    done = {}

    def look(i, row):
        if i not in done:
            place = _checked(scene, q, row, vias)
            gaps = None if place is None else [scene.gap_to_stored(*scene.can_pose(w)) for w in place.way_down]
            done[i] = place, gaps
        return done[i]

    slack = SCREEN_SLACK
    free = [(i, row) for i, row, low, land in usable if low >= STORED_CLEAR - slack and land >= LANDING_CLEAR - slack]
    for i, row in free[:FLOOR_CHECKS]:
        place, gaps = look(i, row)
        if place is None or min(gaps) < STORED_CLEAR:
            continue
        p, R = scene.can_pose(place.way_down[-1])
        landed = p - [0, 0, scene.fall(place.way_down[-1])[1]]
        if scene.gap_to_stored(landed, R) >= LANDING_CLEAR and scene.can_open_beside_stored(place.way_down[-1]):
            return place

    best, best_cut = None, None
    for i, row, _, _ in sorted(usable, key=lambda u: (-u[2], u[0]))[:PILE_CHECKS]:
        place, gaps = look(i, row)
        if place is None:
            continue
        last = next((k for k, g in enumerate(gaps) if g < STORED_CLEAR), len(gaps)) - 1  # stop above the pile
        cut = len(gaps) - 1 - last
        if last < 1 or (best is not None and cut >= best_cut) or gaps[last] > PILE_DROP_MAX:
            continue
        end = place.way_down[last]
        if scene.can_open(end) and scene.fall(end)[0] and scene.can_open_beside_stored(end):
            best, best_cut = Place(place.via, place.way_down[: last + 1], place.creep), cut
    return best


# ---- a faster way to the place -------------------------------------------------------------------------------------------
# The can lies loosely in the pads and creeps when the gripper turns. Turning the wrist while the arm moves slowly, and
# swinging fast with the wrist still, keeps the creep below a budget in much less time.
def faster_path(scene, q, place, config):
    aim = place.way_down[0] if place.via is None else place.via
    p = config["wrist_path"]
    lift_off = np.concatenate([q[:3] + p[0] * (aim[:3] - q[:3]), p[2:5]])
    swing_end = np.concatenate([q[:3] + p[1] * (aim[:3] - q[:3]), p[5:8]])
    for point in (lift_off, swing_end):
        if np.any(point < scene.arm.lo) or np.any(point > scene.arm.hi):
            return None
    points = [q, lift_off, swing_end, aim]
    if not all(scene.way_clear(a, b) for a, b in zip(points[:-1], points[1:])):
        return None
    height = scene.can_pose(q)[0][2]
    if min(scene.can_pose(q + s * (lift_off - q))[0][2] for s in np.linspace(0, 1, 41)) - height < -0.003:
        return None  # the can would come down before it is clear
    if scene.stored:
        for a, b in zip(points[:-1], points[1:]):
            if any(scene.gap_to_stored(*scene.can_pose(a + s * (b - a))) < STORED_CLEAR for s in np.linspace(0, 1, 41)):
                return None
    if place.via is not None:
        points.append(place.way_down[0])
    legs = list(zip(points[:-1], points[1:]))
    least = [max(0.6, 1.25 * float(np.max(np.abs(b - a))) / config["speed_rad_s"]) for a, b in legs]
    if place.via is not None:
        a, b = legs[-1]
        least[-1] = max(least[-1], SEGMENT_LEAST, 1.875 * float(np.max(np.abs(b - a))) / LINK_SPEED)
    times = _share_time(scene, legs, np.array(least), config)
    return None if times is None else dict(points=[lift_off, swing_end], times=times)


def _share_time(scene, legs, least, config):
    """Shortest times whose expected creep, plus a safety part, stays within the budget. Lengths in m."""
    fitted = np.asarray(config["creep_offsets_mm_s"], float)[: len(legs)]
    drift = np.array([-config["creep_ms"] * 1e-3 * _pull(scene, a, b)[:2] + f * 1e-3 for (a, b), f in zip(legs, fitted)])
    doubt = np.array([config["creep_doubt"] * float(np.linalg.norm(f)) * 1e-3 for f in fitted])
    budget = config["creep_budget_mm"] * 1e-3

    def left(T):
        return (budget - float(np.linalg.norm((drift / T[:, None]).sum(0)) + (doubt / T).sum())) * 1e3

    if left(least) >= 0:
        return least
    best = None
    for stretch in (1.0, 1.5, 3.0, 8.0):
        r = minimize(
            lambda T: float(T.sum()),
            least * stretch,
            constraints=[dict(type="ineq", fun=left)],
            bounds=[(v, 300.0) for v in least],
            method="SLSQP",
        )
        if r.success and left(r.x) >= -1e-6 and (best is None or r.fun < best.fun):
            best = r
    return None if best is None else np.asarray(best.x, float)


def _pull(scene, qa, qb, n=120):
    """Path of the can relative to the turning gripper, in m rad: the sideways pull on the pads. Independent of the speed."""
    total, dx = np.zeros(3), 1.0 / n
    states = []
    for s in np.linspace(0, 1, n + 1):
        q = qa + ease_with_cruise(s) * (qb - qa)
        states.append((scene.can_pose(q)[0], scene.arm.pinch(scene.qpos, q, scene.jaw)[1]))
    for (p0, R0), (p1, R1) in zip(states[:-1], states[1:]):
        dR = R0.T @ R1
        angle = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
        axis = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        length = np.linalg.norm(axis)
        turn = np.zeros(3) if length < 1e-12 else axis / length * angle / dx
        total += np.cross(turn, R0.T @ (p1 - p0) / dx) * dx
    return total


# ---- driving it ----------------------------------------------------------------------------------------------------------
class Grip:
    """Squeeze torque while carrying: firm, firmer if the jaw closes further (the can slips), back to normal at the end."""

    def __init__(self, config, duration, anchor):
        self.c, self.duration, self.anchor = config, duration, anchor
        self.first, self.slipping, self.boost, self.last = None, 0, None, None

    def jaw(self, t, elapsed, jaw):
        c = self.c
        dt = 0.0 if self.last is None else min(0.05, max(0.0, t - self.last))
        self.last = t
        ease_off = soft_step((self.duration - elapsed) / min(c["ramp_s"], self.duration / 2))
        torque = c["squeeze_Nm"]
        if self.boost is None and elapsed >= min(c["ramp_s"], self.duration / 2) + c["settle_s"] and ease_off >= 1.0:
            self.first = jaw if self.first is None else self.first
            self.slipping = self.slipping + 1 if jaw - self.first > c["slip_on_rad"] else 0
            if self.slipping >= c["slip_steps"]:
                self.boost = torque
        if self.boost is not None:
            self.boost = min(c["squeeze_max_Nm"], self.boost + c["rate_Nm_s"] * dt)
            torque = max(torque, self.boost)
        return hold_jaw(jaw, self.anchor, HOLD_TORQUE + (torque - HOLD_TORQUE) * ease_off)


def hold_jaw(jaw, anchor, torque=HOLD_TORQUE):
    return min(jaw + torque / KP, anchor + JAW_TRAVEL + torque / KP)


class Store:
    """TRANSFER, LINK (from the via on), LOWER, ARRIVE, RELEASE, SETTLE, DONE."""

    gives_back_can = False

    def __init__(self, t, q, anchor, place, config, time_left, wait_left):
        """`time_left`: until when the can must be down; `wait_left`: until when the whole grasp must be over."""
        self.anchor, self.done = anchor, False
        self.end = t + wait_left
        first = np.asarray(q, float).copy()
        down = np.asarray(place.way_down, float)
        aim = down[0] if place.via is None else place.via
        T_lower = max(SEGMENT_LEAST, 1.875 * place.depth / LOWER_SPEED)
        T_there, T_link = self._slow_times(first, place, time_left - T_lower)
        legs = [("TRANSFER", T_there, first, aim)]
        if place.via is not None:
            legs.append(("LINK", T_link, aim, down[0]))
        fast = place.path
        if fast is not None and sum(fast["times"]) <= T_there + T_link - config["path"]["gain_least_s"]:
            points = [first, *fast["points"], aim] + ([down[0]] if place.via is not None else [])
            names = ["TRANSFER"] * 3 + (["LINK"] if place.via is not None else [])
            legs = list(zip(names, fast["times"], points[:-1], points[1:]))
        self.legs = [(name, T, self._straight(a, b)) for name, T, a, b in legs]
        self.grip = Grip(config["grip"], sum(leg[1] for leg in self.legs), anchor)
        self.legs.append(("LOWER", T_lower, self._way_down(down)))
        self.k, self.q, self.q_low, self.jaw = 0, first, down[-1].copy(), None
        self._enter("TRANSFER", t)

    @staticmethod
    def _straight(a, b):
        return lambda x: a + ease_with_cruise(x) * (b - a)

    @staticmethod
    def _way_down(points):
        if len(points) < 3:
            return lambda x: points[0] + ease(x) * (points[-1] - points[0])
        curve = CubicSpline(np.linspace(0.0, 1.0, len(points)), points, axis=0)
        return lambda x: curve(ease(x))

    @staticmethod
    def _slow_times(q, place, available):
        """Use all the time there is: the slower the arm turns, the less the can creeps."""
        aim = place.way_down[0] if place.via is None else place.via
        there_least = max(1.0, 1.875 * float(np.max(np.abs(aim - q))) / 0.25)
        if place.via is None:
            return max(there_least, available), 0.0
        link_least = max(SEGMENT_LEAST, 1.875 * float(np.max(np.abs(place.way_down[0] - place.via))) / LINK_SPEED)
        a, b = (math.sqrt(max(k, 1e-9)) for k in place.creep)
        link = max(link_least, available - available * a / (a + b))
        return max(there_least, available - link), link

    def _enter(self, phase, t):
        self.phase, self.t0, self.steady = phase, t, Steady(0.2, slack=0.0)

    def update(self, t, arm_q, jaw, forces, tool_speed):
        elapsed = t - self.t0
        if self.phase in ("TRANSFER", "LINK", "LOWER", "ARRIVE") and min(forces) < GRIP_MIN:
            raise RuntimeError(f"a pad lost the can ({self.phase})")
        if self.phase in ("TRANSFER", "LINK", "LOWER"):
            phase, T, way = self.legs[self.k]
            self.q = np.asarray(way(min(1.0, elapsed / T)), float)
            if phase == "LOWER":
                self.jaw = hold_jaw(jaw, self.anchor)
            else:
                self.jaw = self.grip.jaw(t, sum(leg[1] for leg in self.legs[: self.k]) + elapsed, jaw)
            if elapsed >= T:
                self.k += 1
                self._enter(self.legs[self.k][0] if self.k < len(self.legs) else "ARRIVE", t)
        elif self.phase == "ARRIVE":
            self.q, self.jaw = self.q_low.copy(), hold_jaw(jaw, self.anchor)
            off = float(np.max(np.abs(np.asarray(arm_q) - self.q_low)))
            if self.steady(t, off <= 0.01 and tool_speed <= TOOL_STILL):
                self.opened_from = jaw
                self._enter("RELEASE", t)
            elif elapsed > 3.0:
                raise RuntimeError("the arm did not come to rest above the bin")
        elif self.phase == "RELEASE":
            self.jaw = self.opened_from + ease(elapsed / 0.6) * (JAW_OPEN - self.opened_from)
            if elapsed >= 0.8:
                self.settle = max(0.5, min(2.0, self.end - t))
                self._enter("SETTLE", t)
        elif self.phase == "SETTLE":
            self.jaw = JAW_OPEN
            if elapsed >= self.settle:
                self.done = True
                self._enter("DONE", t)
        return self.q.copy(), self.jaw


class Retract:
    """COLUMN_UP out of the bin, LINK_BACK over the via, HOME, SETTLE_HOME, STAND, DONE."""

    def __init__(self, t, place, home, config):
        up = [np.asarray(w, float) for w in place.way_down][::-1]
        self.home, self.done, self.jaw = np.asarray(home, float).copy(), False, JAW_OPEN
        self.stand_s = config["stand_s"]
        self.legs = [("COLUMN_UP", max(1.0, 1.875 * place.depth / config["column_m_s"]), up)]
        stops = [up[-1]] + ([] if place.via is None else [np.asarray(place.via, float)]) + [self.home]
        for name, a, b in zip(["LINK_BACK", "HOME"][-len(stops) + 1 :], stops[:-1], stops[1:]):
            T = max(0.3, 1.875 * float(np.max(np.abs(b - a))) / config["speed_rad_s"])
            self.legs.append((name, T, [a, b]))
        self.k, self.q = 0, up[0].copy()
        self._enter("COLUMN_UP", t)

    def _enter(self, phase, t):
        self.phase, self.t0, self.steady = phase, t, Steady(0.5, slack=0.0)

    def update(self, t, arm_q, tool_speed):
        elapsed = t - self.t0
        if self.k < len(self.legs):
            _, T, points = self.legs[self.k]
            along = ease(min(1.0, elapsed / T)) * (len(points) - 1)
            i = min(int(along), len(points) - 2)
            self.q = points[i] + (along - i) * (points[i + 1] - points[i])
            if elapsed >= T:
                self.k += 1
                self._enter(self.legs[self.k][0] if self.k < len(self.legs) else "SETTLE_HOME", t)
        elif self.phase == "SETTLE_HOME":
            self.q = self.home.copy()
            off = float(np.max(np.abs(np.asarray(arm_q) - self.home)))
            if self.steady(t, off <= 0.02 and tool_speed <= TOOL_STILL):
                self._enter("STAND", t)
            elif elapsed > 3.0:
                raise RuntimeError("the arm did not come home")
        elif self.phase == "STAND" and elapsed >= self.stand_s:
            self.done = True
            self._enter("DONE", t)
        return self.q.copy(), self.jaw


class SettleWatch:
    """After the release: has the can come to rest in the bin?"""

    SPEED, QUIET_S, TIMEOUT = 0.02, 2.0, 10.0

    def __init__(self, t):
        self.t0, self.quiet_since, self.state = t, None, "moving"

    @property
    def done(self):
        return self.state != "moving"

    def update(self, t, speed, inside, on_ground):
        if self.done:
            return
        if speed > self.SPEED:
            self.quiet_since = None
        elif self.quiet_since is None:
            self.quiet_since = t
        if not inside or on_ground:
            self.state = "outside the bin"
        elif self.quiet_since is not None and t - self.quiet_since >= self.QUIET_S:
            self.state = "at rest"
        elif t - self.t0 >= self.TIMEOUT:
            self.state = "still moving"
