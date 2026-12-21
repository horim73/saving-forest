"""Sorts every contact of the robot into a class that the safety checks understand."""

from __future__ import annotations

import numpy as np

from robot.state import FEET


class ContactSorter:
    """Reads the contacts of one simulation step.

    Two parts of the arm that touch each other are not counted: neighbouring links overlap a little by design. Contacts with cans
    on the ground, solids and the station are checked in walking/walk.py.
    """

    def __init__(self, m):
        self.robot = (m.body_rootid == m.body("trunk").id)[m.geom_bodyid]
        self.terrain = m.geom("terrain").id
        self.feet = {m.geom(n).id for n in FEET}
        shoulder = m.jnt_bodyid[m.joint("joint1").id]
        arm_bodies = {b for b in range(m.nbody) if self._below(m, b, shoulder)}
        self.arm = np.array([m.geom_bodyid[g] in arm_bodies for g in range(m.ngeom)])

    @staticmethod
    def _below(m, b, root):
        while b > 0:
            if b == root:
                return True
            b = m.body_parentid[b]
        return False

    def classify(self, d):
        """-> (feet on the terrain, other robot parts on the terrain, robot on itself, deepest penetration)."""
        feet, n_terrain, n_self, deepest = set(), 0, 0, 0.0
        for k in range(d.ncon):
            c = d.contact[k]
            if c.efc_address < 0:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            deepest = max(deepest, -float(c.dist))
            r1, r2 = bool(self.robot[g1]), bool(self.robot[g2])
            if not (r1 or r2):
                continue
            mine, other = (g1, g2) if r1 else (g2, g1)
            if r1 and r2:
                n_self += not (self.arm[g1] and self.arm[g2])
            elif other == self.terrain:
                if mine in self.feet:
                    feet.add(mine)
                else:
                    n_terrain += 1
        return feet, n_terrain, n_self, deepest
