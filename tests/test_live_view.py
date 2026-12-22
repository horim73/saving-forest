"""The live viewer of scripts/run_mission.py --live: it may only look.

A stand-in replaces MuJoCo's window, so these tests also run without a screen. The stand-in does what a person in the window could
do: it drags the robot and changes the model of the window. None of that may reach the mission.
"""

import contextlib
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from deciding.live_view import CAMERA, FASTER, SLOWER, LiveView
from deciding.simulator import Physics
from robot.build_scene import build_scene, start_data
from robot.settings import mission_settings

ROOT = Path(__file__).resolve().parents[1]
STATUS = dict(tool="forest.grasp_store", collected=3, delivered=2, cans=7)


class Window:
    """Stand-in for the handle of mujoco.viewer.launch_passive."""

    def __init__(self, model, data, open_frames=10**9, **_):
        self.m, self.d, self.cam = model, data, mujoco.MjvCamera()
        self.open_frames, self.frames, self.texts = open_frames, 0, None

    def is_running(self):
        return self.frames < self.open_frames

    def lock(self):
        return contextlib.nullcontext()

    def set_texts(self, texts):
        self.texts = texts

    def sync(self):
        self.frames += 1
        self.d.xfrc_applied[1] = 500.0  # someone drags the robot in the window
        self.d.qpos[2] += 1.0
        self.m.opt.gravity[:] = 0.0  # and turns off gravity in the side panel


class Clock:
    """Real time that passes by `tick` seconds at every look, and by every sleep."""

    def __init__(self, tick):
        self.now, self.tick, self.slept = 0.0, tick, []

    def __call__(self):
        self.now += self.tick
        return self.now

    def sleep(self, s):
        self.slept.append(s)
        self.now += s


def scene():
    model = build_scene(ROOT / "deciding/layouts/seven_cans.json")
    data = start_data(model, mission_settings()["mission"]["start_dock"])
    mujoco.mj_forward(model, data)
    return model, data


def view(speed=0.0, tick=0.005, **window):
    windows = []

    def launch(m, d, **kw):
        windows.append(Window(m, d, **window, **kw))
        return windows[-1]

    clock = Clock(tick)
    return LiveView(speed, launch=launch, clock=clock, sleep=clock.sleep), windows, clock


def run(steps, live=None):
    model, data = scene()
    sim = Physics()
    if live is not None:
        live.attach(model, data, lambda: STATUS)
        sim.watch = live
    for _ in range(steps):
        data.ctrl[:] = 0.3 * np.sin(data.time * 5)  # any motion with contacts
        sim.step(model, data)
    return model, data, sim


def test_the_window_never_changes_the_simulation():
    live, windows, _ = view()
    _, alone, sim_alone = run(400)
    model, watched, sim_watched = run(400, live)
    assert windows[0].frames > 1
    assert alone.time == watched.time
    for field in ("qpos", "qvel", "act", "ctrl", "xfrc_applied", "sensordata"):
        assert np.array_equal(getattr(alone, field), getattr(watched, field)), field
    assert np.array_equal(np.array(sim_alone.positions), np.array(sim_watched.positions))  # the recorded motion
    assert model.opt.gravity[2] == pytest.approx(-9.81)
    assert all(model.geom_group[g] != 1 for g in range(model.ngeom) if model.geom(g).name.startswith("can_"))


def test_closing_the_window_lets_the_mission_go_on(capsys):
    live, windows, _ = view(open_frames=2)
    _, data, sim = run(300, live)
    assert live.viewer is None and live.closed and windows[0].frames == 2
    assert data.time == pytest.approx(300 * 0.002) and len(sim.positions) > 10
    assert "goes on without it" in capsys.readouterr().out
    live.hold(dict(end="max_decisions", time_s=0.6))  # returns at once, nothing to keep open


def test_the_pace():
    live, _, clock = view(speed=1.0, tick=0.0)
    model, data = scene()
    live.attach(model, data, lambda: STATUS)
    data.time += 0.5  # half a simulated second, no real time passed
    live(data)
    assert clock.slept == [pytest.approx(0.5)]
    live.key(FASTER[0])  # =: twice as fast, from the next step on
    live(data)
    data.time += 1.0
    live(data)
    assert live.speed == 2.0 and clock.slept[-1] == pytest.approx(0.5)
    for _ in range(9):
        live.key(FASTER[0])
    assert live.speed == 0.0  # as fast as possible: no more waiting
    live(data)
    data.time += 1.0
    live(data)
    assert len(clock.slept) == 2
    for _ in range(20):
        live.key(SLOWER[0])
    assert live.speed == 0.25
    live(data)
    clock.now += 100.0  # the computer fell far behind: go on from here, no racing to catch up
    data.time += 0.01
    live(data)
    assert len(clock.slept) == 2
    data.time += 0.01
    live(data)
    assert len(clock.slept) == 3 and clock.slept[-1] == pytest.approx(0.04)


def test_the_overlay_says_when_the_computer_falls_behind():
    live, _, clock = view(speed=1.0, tick=0.0)
    model, data = scene()
    live.attach(model, data, lambda: STATUS)
    assert live.overlay(data.time)[3].splitlines()[4].startswith("1x real time   ")
    clock.now += 2.0  # two real seconds for half a simulated second
    data.time += 0.5
    live(data)
    assert live.overlay(data.time)[3].splitlines()[4].startswith("1x real time, now 0.25x")
    live.key(FASTER[0])  # a new pace starts a new measurement
    live(data)
    assert "now" not in live.overlay(data.time)[3]


def test_camera_and_overlay():
    live, windows, _ = view()
    model, data = scene()
    live.attach(model, data, lambda: STATUS)
    cam = windows[0].cam
    assert cam.type == mujoco.mjtCamera.mjCAMERA_TRACKING and cam.trackbodyid == model.body("trunk").id
    live.key(CAMERA[0])
    assert cam.type == mujoco.mjtCamera.mjCAMERA_FREE
    data.time = 412.34
    text = live.overlay(data.time)[3]
    assert text.splitlines()[:4] == ["412.3 s", "picking up a can", "3 of 7", "2 of 7"] and "free" in text
    live.key(CAMERA[0])
    assert cam.type == mujoco.mjtCamera.mjCAMERA_TRACKING
    assert "following the robot" in live.overlay(data.time)[3]
    windows[0].open_frames = windows[0].frames + 3
    live.hold(dict(end="max_decisions", time_s=412.3))  # keeps showing the end until the window closes
    assert "ended: max_decisions" in windows[0].texts[3]


def test_the_script_refuses_what_cannot_work():
    def script(*args):
        return subprocess.run([sys.executable, "scripts/run_mission.py", *args], cwd=ROOT, capture_output=True, text=True)

    r = script("--live", "--dry")
    assert r.returncode == 2 and "dry run has none" in r.stderr
    r = script("--live", "--speed", "-1")
    assert r.returncode == 2 and "--speed" in r.stderr
    if sys.platform == "darwin":  # plain python can't open the window there
        r = script("--live")
        assert r.returncode == 2 and "mjpython" in r.stderr
