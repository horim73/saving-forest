"""Watch a mission in MuJoCo's own viewer while the physics runs: `scripts/run_mission.py --live`.

The window gets its own copy of the model and the data. After a physics step the copy is refreshed from the mission, at most 30 times
per second of real time. The text in the corner is written by a thread of its own, because MuJoCo's set_texts waits until the window
has drawn it; written after every picture, it held up the physics more than 50 times over. Nothing done in the window, such as dragging a body or changing a setting in its side panels, reaches the
simulation, and the steps, controllers, decisions, safety checks and records stay exactly the same as without the window. Closing the
window ends only the window: the mission goes on and still writes all its records.

The text in the corner also shows the pace the computer actually reaches when it falls behind the chosen one: the open window shares
the graphics chip with the robot's depth camera, which then renders more slowly.

Keys, besides MuJoCo's own: Enter switches between following the robot and a free camera (Esc also frees it), - and = make the
mission slower or faster. Tab and Shift+Tab show MuJoCo's side panels.
"""

from __future__ import annotations

import copy
import math
import sys
import threading
import time

import mujoco

FRAME_S = 1 / 30  # real time between two pictures
TEXT_S = 0.25  # real time between two updates of the text
RATE_S = 2.0  # real time over which the pace actually reached is measured
SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 0.0)  # simulated seconds per real second; 0: as fast as the computer can
SLOWER, FASTER, CAMERA = (45, 333), (61, 334), (257, 335)  # GLFW key codes: - and keypad -, = and keypad +, Enter and keypad Enter
TASKS = {
    "forest.options": "deciding",
    "forest.goto_scan": "walking to a lookout point",
    "forest.approach_can": "walking up to a can",
    "forest.grasp_store": "picking up a can",
    "forest.return_home": "walking home",
    "forest.unload": "emptying the bin",
    "forest.finish": "finishing",
}


def needs_mjpython() -> bool:
    """On macOS only the mjpython launcher that comes with MuJoCo can open the window."""
    from mujoco import viewer

    return sys.platform == "darwin" and getattr(viewer, "_MJPYTHON", None) is None


class LiveView:
    """speed: simulated seconds per real second, 0 for as fast as possible. launch, clock and sleep are replaced in the tests."""

    def __init__(self, speed=1.0, launch=None, clock=time.monotonic, sleep=time.sleep):
        if not speed >= 0:
            raise ValueError(f"speed must be 0 or more, not {speed}")
        self.speed, self.launch, self.clock, self.sleep = float(speed), launch, clock, sleep
        self.viewer, self.closed, self.ended, self.new_pace = None, False, None, False
        self.shown_time, self.reached = 0.0, None  # reached: simulated seconds per real second, measured

    def attach(self, model, data, status):
        """Open the window. model, data: the mission's own, never changed here. status() -> dict(tool, collected, delivered, cans)."""
        if self.launch is None:
            from mujoco import viewer

            self.launch = viewer.launch_passive
        self.model = copy.deepcopy(model)
        # MuJoCo hides the group of the cans, because the invisible collision shapes of the robot are in it too.
        for g in range(self.model.ngeom):
            if self.model.geom(g).name.startswith("can_"):
                self.model.geom_group[g] = 1
        self.model.site_group[:] = 5  # no markers
        self.data = mujoco.MjData(self.model)
        mujoco.mj_copyData(self.data, self.model, data)
        self.status = status
        self.viewer = self.launch(self.model, self.data, key_callback=self.key, show_left_ui=False, show_right_ui=False)
        cam = self.viewer.cam
        cam.distance, cam.elevation, cam.azimuth = 2.6, -25.0, 140.0
        self.follow(True)
        self.restart_pace(data.time)
        self.rate_sim, self.rate_wall = float(data.time), self.clock()
        self.show(data)
        threading.Thread(target=self.write_texts, args=(self.viewer,), daemon=True).start()

    # ---- after every physics step --------------------------------------------------------------------------------------
    def __call__(self, d):
        if self.viewer is None:
            return
        if self.new_pace:
            self.new_pace = False
            self.restart_pace(d.time)
            self.rate_sim, self.rate_wall, self.reached = float(d.time), self.clock(), None
        now = self.clock()
        if self.speed > 0:
            ahead = (d.time - self.sim0) / self.speed - (now - self.wall0)
            if ahead > 0.005:
                self.sleep(ahead)
                now = self.clock()
            elif ahead < -0.25:  # the computer can't keep up: go on from here instead of racing to catch up later
                self.restart_pace(d.time)
        if now - self.rate_wall >= RATE_S:
            self.reached = (d.time - self.rate_sim) / (now - self.rate_wall)
            self.rate_sim, self.rate_wall = float(d.time), now
        if now - self.last_frame >= FRAME_S:
            self.last_frame = now
            self.show(d)

    def restart_pace(self, sim_time):
        self.sim0, self.wall0, self.last_frame = float(sim_time), self.clock(), -math.inf

    def show(self, d):
        if not self.viewer.is_running():
            self.viewer, self.closed = None, True
            print("The viewer was closed. The mission goes on without it.", flush=True)
            return
        with self.viewer.lock():
            mujoco.mj_copyData(self.data, self.model, d)
        self.shown_time = float(d.time)
        self.viewer.sync()

    def write_texts(self, viewer):
        """The text in the corner, until the window is closed."""
        while viewer.is_running():
            viewer.set_texts(self.overlay(self.shown_time))
            time.sleep(TEXT_S)

    def overlay(self, t):
        s = self.status()
        task = self.ended or TASKS.get(s["tool"], "deciding")
        pace = "as fast as possible" if self.speed == 0 else f"{self.speed:g}x real time"
        if self.reached is not None and not self.ended and (self.speed == 0 or self.reached < 0.9 * self.speed):
            pace += f", now {self.reached:.2g}x"  # what the computer manages
        camera = "following the robot" if self.following() else "free"
        left = "Time\nTask\nCollected\nDelivered\nPace\nCamera"
        right = (
            f"{t:.1f} s\n{task}\n{s['collected']} of {s['cans']}\n{s['delivered']} of {s['cans']}\n{pace}   (- and =)\n{camera}   (Enter)"
        )
        return (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right)

    # ---- keys and camera, called from the window ------------------------------------------------------------------------
    def key(self, keycode):
        if keycode in CAMERA:
            self.follow(not self.following())
        elif keycode in SLOWER + FASTER:
            i = SPEEDS.index(self.speed) if self.speed in SPEEDS else SPEEDS.index(1.0)
            i = min(max(i + (1 if keycode in FASTER else -1), 0), len(SPEEDS) - 1)
            self.speed, self.new_pace = SPEEDS[i], True  # the next step starts the new pace

    def following(self):
        return self.viewer is not None and self.viewer.cam.type == mujoco.mjtCamera.mjCAMERA_TRACKING

    def follow(self, on):
        cam = self.viewer.cam
        if on:
            cam.type, cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, self.model.body("trunk").id
        else:
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    # ---- after the mission -------------------------------------------------------------------------------------------------
    def hold(self, summary):
        """Keep the last picture until the window is closed."""
        if self.viewer is None or not self.viewer.is_running():
            return
        self.ended, self.shown_time = f"ended: {summary['end']}", float(summary["time_s"])
        self.viewer.set_texts(self.overlay(self.shown_time))
        print("The mission has ended. Close the viewer window to quit.", flush=True)
        while self.viewer.is_running():
            self.viewer.sync()
            self.sleep(0.1)
