#!/usr/bin/env python3
"""Play the recorded motion of a mission in MuJoCo's own viewer.

    uv run python scripts/replay_mission.py runs/<name>              Linux
    uv run mjpython scripts/replay_mission.py runs/<name>            macOS
    uv run python scripts/replay_mission.py runs/<name> --picture 170 can.png       one picture, without a window

Only a mission with physics records its motion (motion.npz). Nothing is simulated here.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def follow(camera, trunk):
    camera.lookat[:] = trunk
    camera.distance, camera.elevation, camera.azimuth = 2.6, -25, 140


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path, help="folder of a mission")
    p.add_argument("--start", type=float, default=0.0, help="second of the mission to start at")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--picture", nargs=2, metavar=("SECOND", "FILE"))
    a = p.parse_args()
    import mujoco
    import numpy as np

    from robot.build_scene import build_scene

    motion = np.load(a.run / "motion.npz")
    times, positions = motion["time"], motion["qpos"]
    model = build_scene(a.run / "layout.json")
    # MuJoCo hides the group of the cans, because the invisible collision shapes of the robot are in it too.
    for g in range(model.ngeom):
        if model.geom(g).name.startswith("can_"):
            model.geom_group[g] = 1
    model.site_group[:] = 5  # no markers
    data = mujoco.MjData(model)

    def show(second):
        data.qpos[:] = positions[min(np.searchsorted(times, second), len(times) - 1)]
        mujoco.mj_forward(model, data)

    if a.picture:
        from PIL import Image

        show(float(a.picture[0]))
        camera = mujoco.MjvCamera()
        follow(camera, data.qpos[:3])
        with mujoco.Renderer(model, 480, 640) as renderer:
            renderer.update_scene(data, camera)
            Image.fromarray(renderer.render()).save(a.picture[1])
        return
    import mujoco.viewer

    second = a.start
    with mujoco.viewer.launch_passive(model, data) as viewer:
        follow(viewer.cam, positions[np.searchsorted(times, second)][:3])
        while viewer.is_running() and second < times[-1]:
            show(second)
            viewer.cam.lookat[:] = data.qpos[:3]  # the camera follows the robot; turn and zoom with the mouse
            viewer.sync()
            time.sleep(0.04)
            second += 0.04 * a.speed


if __name__ == "__main__":
    main()
