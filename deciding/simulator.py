"""The physics simulator as the mission sees it: something that takes one step at a time."""

import mujoco

from walking.controller import WalkingController


class Physics:
    kinematic = False  # True for the stand-in without physics, see deciding/dry_run.py
    walk_step = unload_step = staticmethod(mujoco.mj_step)

    forward = staticmethod(mujoco.mj_forward)

    def controller(self, model):
        return WalkingController(model)

    def grasp(self, can):
        """-> (step function, function that reads the force of a contact)"""
        return mujoco.mj_step, mujoco.mj_contactForce

    def carry(self, stored):
        """The cans in the bin stay there by themselves."""

    def delivered(self, m, d, cans, station):
        """The cans have fallen into the station by themselves."""
