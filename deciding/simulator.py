"""The physics simulator as the mission sees it: something that takes one step at a time."""

import mujoco
import numpy as np

from walking.controller import WalkingController

RECORD_EVERY_S = 0.04


class Physics:
    kinematic = False  # True for the stand-in without physics, see deciding/dry_run.py
    forward = staticmethod(mujoco.mj_forward)
    watch = None  # called after every step with the data, only to look: the live viewer, see deciding/live_view.py

    def __init__(self):
        self.times, self.positions = [], []

    def step(self, m, d):
        mujoco.mj_step(m, d)
        if not self.times or d.time - self.times[-1] >= RECORD_EVERY_S - 1e-6:
            self.times.append(float(d.time))
            self.positions.append(d.qpos.astype(np.float32))
        if self.watch is not None:
            self.watch(d)

    walk_step = unload_step = step

    def save_motion(self, path):
        """Where everything was, 25 times per second. scripts/replay_mission.py plays it."""
        np.savez_compressed(path, time=np.array(self.times), qpos=np.array(self.positions))

    def controller(self, model):
        return WalkingController(model)

    def grasp(self, can):
        """-> (step function, function that reads the force of a contact)"""
        return self.step, mujoco.mj_contactForce

    def carry(self, stored):
        """The cans in the bin stay there by themselves."""

    def delivered(self, m, d, cans, station):
        """The cans have fallen into the station by themselves."""
