"""Two walking policies behind one interface.

The original BinWalker policy is used whenever the robot stands, turns on the spot or creeps: every grasp was developed on the way
that policy stands. While the robot really walks, a version of it that was fine-tuned for faster walking takes over. The switch
has a margin between "on" and "off" and a short hold time, so it does not flicker.
"""

from __future__ import annotations

import numpy as np

from robot.paths import GAIT
from walking.policy_network import MLP


class TunedGait:
    """The fine-tuned policy with the call signature of an ONNX session."""

    def __init__(self):
        self.actor = MLP.load(np.load(GAIT), "actor_")

    def run(self, _names, feed):
        return [self.actor.forward(np.asarray(feed["obs"], np.float64))[0][None].astype(np.float32)]


class GaitSwitch:
    def __init__(self, standing, walking, cfg, dt):
        self.standing, self.walking, self.cfg, self.dt = standing, walking, cfg, float(dt)
        self.is_walking, self.slow_s = False, 0.0

    def command(self, speed):
        """Tell the switch the commanded forward speed of this control step."""
        speed = abs(float(speed))
        if speed >= self.cfg["v_on_m_s"]:
            self.is_walking, self.slow_s = True, 0.0
        elif speed < self.cfg["v_off_m_s"]:
            self.slow_s += self.dt
            if self.is_walking and self.slow_s >= self.cfg["hold_s"]:
                self.is_walking = False
        else:
            self.slow_s = 0.0

    def run(self, names, feed):
        return (self.walking if self.is_walking else self.standing).run(names, feed)
