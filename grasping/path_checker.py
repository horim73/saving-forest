"""Checks a planned arm motion against the whole scene before the arm moves.

The camera's estimate of a can may be off by up to 5 mm and 3 degrees, so every motion is checked for the estimate itself
and for the eight combinations of largest errors.
"""

import itertools
import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from grasping.kinematics import ArmKinematics, can_height, frame_along
from robot.state import ARM, FEET, JAW, free_joint

POSITION_ERROR, AXIS_ERROR = 0.005, math.radians(3)
SAMPLES, CLOSE_SAMPLES = 81, 181  # positions checked along a motion
PAD_OVERLAP = 0.003  # the pads are soft: they may press this deep into the can
SUPPORT_MAX = 0.003  # a can seen this deep in the ground is lifted onto it
TOUCH = 0.00005  # overlap that counts as touching
GAP_TOLERANCE, SHIFT_MAX, SHIFT_PASSES, SHIFT_CLOSED = 0.001, 0.005, 6, 2e-5
FIXED_PADS = ("derived_z1_GripperStator_col_1", "derived_z1_GripperStator_col_2")


def can_state(qpos, address, centre, axis):
    """Copy of the state with the can placed as the camera saw it."""
    p = np.asarray(qpos).copy()
    quat = Rotation.from_matrix(frame_along(axis)).as_quat()
    p[address : address + 7] = [*centre, *quat[[3, 0, 1, 2]]]
    return p


class PathChecker:
    def __init__(self, model, qpos, centre, axis, can, stored=()):
        self.m, self.arm = model, ArmKinematics(model)
        self.d = self.arm.d
        self.centre, self.axis = np.asarray(centre, float), np.asarray(axis, float)
        self.address = free_joint(model, can)[0]
        self.can, self.ground = model.geom(can + "_geom").id, model.geom("terrain").id
        self.moving_pad = model.geom("wedge_pad").id
        box, link = int(mujoco.mjtGeom.mjGEOM_BOX), model.body("link06").id
        self.fixed_pads = {
            g
            for g in range(model.ngeom)
            if model.geom(g).name in FIXED_PADS or (model.geom_bodyid[g] == link and model.geom_type[g] == box)
        }
        self.pads = self.fixed_pads | {self.moving_pad}
        self.feet = {model.geom(n).id for n in FEET}
        self.robot = model.body_rootid[model.geom_bodyid] == model.body("trunk").id
        stored_bodies = [model.body(n).id for n in stored]
        self.stored = np.isin(model.geom_bodyid, stored_bodies)
        self.bin = np.array([(model.geom(g).name or "").startswith("bin_col") for g in range(model.ngeom)])
        self.shift = None  # correction of the can position once the fixed pad touches it
        self.refused = False
        # Neighbouring parts of the robot overlap a little by design; only more overlap than at the start counts.
        start = self._as_seen(qpos)
        self.d.qpos[:] = start
        self.arm.pinch(start, start[ARM], start[JAW])
        mujoco.mj_collision(model, self.d)
        self.own_overlap = {
            tuple(sorted((int(c.geom1), int(c.geom2)))): float(c.dist)
            for c in self.d.contact
            if self.robot[c.geom1] and self.robot[c.geom2]
        }

    def _as_seen(self, qpos):
        return can_state(qpos, self.address, self.centre, self.axis)

    def _depth_in_ground(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_collision(self.m, self.d)
        pair = {self.can, self.ground}
        return max((-float(c.dist) for c in self.d.contact if {int(c.geom1), int(c.geom2)} == pair), default=0.0)

    def cases(self, qpos):
        """States with the can as seen, then with the eight combinations of largest errors, always resting on the ground."""
        a = self.address
        seen = self._as_seen(qpos)
        w, x, y, z = (float(v) for v in seen[3:7])
        heading = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        c, s = math.cos(heading), math.sin(heading)
        turn0 = Rotation.from_quat(seen[a + 3 : a + 7][[1, 2, 3, 0]])
        height0 = can_height(turn0.apply([0, 0, 1])[2])
        depth0 = lift = None
        for i, j, k in [(0, 0, 0), *itertools.product((-1, 1), repeat=3)]:
            dx, dy, angle = i * POSITION_ERROR, j * POSITION_ERROR, k * AXIS_ERROR
            p = seen.copy()
            p[a : a + 2] += [c * dx - s * dy, s * dx + c * dy]
            turn = Rotation.from_rotvec([-s * angle, c * angle, angle]) * turn0
            p[a + 3 : a + 7] = turn.as_quat()[[3, 0, 1, 2]]
            p[a + 2] += can_height(turn.apply([0, 0, 1])[2]) - height0
            if depth0 is None:
                depth0 = max(0.0, self._depth_in_ground(p))
                lift = depth0 if depth0 <= SUPPORT_MAX else 0.0
            else:
                for _ in range(3):
                    extra = self._depth_in_ground(p) - depth0
                    if extra <= 1e-6:
                        break
                    p[a + 2] += extra
            p[a + 2] += lift
            yield p

    def look(self, qpos, q, jaw, phase):
        """(what is wrong or None, gap to the fixed pad, gap to the moving pad, pinch point) for one arm position."""
        self.d.qpos[:] = qpos
        point, _ = self.arm.pinch(qpos, q, jaw)
        mujoco.mj_collision(self.m, self.d)
        wrong = next(filter(None, (self._wrong(c, phase) for c in self.d.contact if c.dist < 0)), None)
        gap = lambda g: float(mujoco.mj_geomDistance(self.m, self.d, g, self.can, 0.1, np.zeros(6)))
        return wrong, min(gap(g) for g in self.fixed_pads), gap(self.moving_pad), point

    def _wrong(self, contact, phase):
        a, b, dist = int(contact.geom1), int(contact.geom2), float(contact.dist)
        if self.can in (a, b):
            other = b if a == self.can else a
            if other in self.pads and phase in ("SEEK", "CLOSE", "LIFT") and dist >= -PAD_OVERLAP:
                return None
            if other == self.ground and dist >= -0.0001:
                return None
            return "the can is hit"
        if (self.stored[a] and self.bin[b]) or (self.stored[b] and self.bin[a]):
            return None  # stored cans lie in the bin
        if self.robot[a] and self.robot[b]:
            if dist >= self.own_overlap.get(tuple(sorted((a, b))), 0) - 0.0001:
                return None
            return "the robot hits itself"
        if self.robot[a] or self.robot[b]:
            mine, other = (a, b) if self.robot[a] else (b, a)
            if mine in self.feet and other == self.ground:
                return None
            return "the robot hits the scene"
        return None

    def ok(self, phase, qpos, qa, qb, jaw_a, jaw_b, R):
        """True if the straight joint motion qa -> qb is safe and has the contact this phase needs."""
        qa, qb = np.asarray(qa), np.asarray(qb)
        if phase in ("CLOSE", "LIFT") and self.refused:
            return False
        if phase == "CLOSE" and self.shift is None and not self._register_contact(qpos, qa, jaw_a, R):
            self.refused = True
            return False
        checked = 0
        for state in self.cases(qpos):
            if phase in ("CLOSE", "LIFT"):  # leave out errors that the touching pad has already ruled out
                _, fixed, _, _ = self.look(state, qa, jaw_a, phase)
                if fixed > 0 or fixed < -PAD_OVERLAP:
                    continue
            if self._first_failure(phase, state, qa, qb, jaw_a, jaw_b):
                return False
            checked += 1
        return checked > 0

    def _first_failure(self, phase, state, qa, qb, jaw_a, jaw_b):
        a = self.address
        held = state[a : a + 3] - self.arm.pinch(state, qa, jaw_a)[0]
        last = None
        for u in np.linspace(0, 1, CLOSE_SAMPLES if phase == "CLOSE" else SAMPLES):
            q, jaw = qa + u * (qb - qa), jaw_a + u * (jaw_b - jaw_a)
            if phase == "LIFT":
                state[a : a + 3] = self.arm.pinch(state, q, jaw)[0] + held
            wrong, fixed, moving, point = self.look(state, q, jaw, phase)
            if wrong:
                return wrong
            if phase == "SEEK":
                if last is not None and np.linalg.norm(point - last[0]) / (u - last[1]) * 0.0009 / 0.018 > 0.001:
                    return "the gripper would move too fast"
                if moving <= 0 and fixed > 0:
                    return "the moving pad touches first"
                if fixed <= 0:
                    return None
            elif phase == "CLOSE":
                if fixed > 0:
                    return "the fixed pad loses the can"
                if moving <= 0:
                    return None
            elif phase in ("OPEN", "PREGRASP", "DESCEND") and min(fixed, moving) <= 0:
                return "a pad touches too early"
            last = (point.copy(), u)
        return "the pads never touch the can" if phase in ("SEEK", "CLOSE") else None

    def _register_contact(self, qpos, q, jaw, R):
        """The fixed pad touches the can, which tells where the can really is: move the estimate until they just touch."""
        z = np.asarray(R, float)[:, 2]
        gap = lambda: self.look(self._as_seen(qpos), q, jaw, "CLOSE")[1]
        g = gap()
        self.shift = 0.0
        if 0 < g <= GAP_TOLERANCE:
            self.shift = g + TOUCH
            self.centre = self.centre - z * self.shift
            return True
        if g >= -GAP_TOLERANCE:
            return True
        if -g > SHIFT_MAX:
            return False
        first, depth0 = self.centre.copy(), self._depth_in_ground(self._as_seen(qpos))
        for _ in range(SHIFT_PASSES):
            self.centre = self.centre - z * (g + TOUCH)
            extra = self._depth_in_ground(self._as_seen(qpos)) - depth0
            if extra > 1e-6:
                self.centre = self.centre + np.array([0.0, 0.0, extra])
            g = gap()
            if abs(g + TOUCH) <= SHIFT_CLOSED:
                break
        moved = float(np.linalg.norm(self.centre - first))
        if moved > SHIFT_MAX or abs(g + TOUCH) > SHIFT_CLOSED:
            self.centre = first
            return False
        self.shift = float((first - self.centre) @ z)
        return True
