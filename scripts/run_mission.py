#!/usr/bin/env python3
"""Run a cleaning mission.

    uv run python scripts/run_mission.py                 the full physics simulation
    uv run python scripts/run_mission.py --dry           a dry run: every decision, no physics
    uv run mjpython scripts/run_mission.py --live        the physics simulation in a window, on macOS
    uv run python scripts/run_mission.py --live          the same on Linux with a graphical desktop

Without a window it takes between 10 and 60 minutes, depending on the computer. Needs the forest model, see scripts/build_physics.py.
The records go to runs/<name>, the same with or without the window.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry", action="store_true", help="no physics: the robot moves exactly as commanded")
    p.add_argument("--layout", type=Path, default=ROOT / "deciding/layouts/seven_cans.json", help="where the cans lie")
    p.add_argument("--out", type=Path, help="new folder for the records")
    p.add_argument("--live", action="store_true", help="watch the physics in MuJoCo's viewer while the mission runs")
    p.add_argument("--speed", type=float, default=1.0, help="with --live: simulated seconds per real second, 0 = as fast as possible")
    a = p.parse_args()
    view = None
    if a.live:
        from deciding.live_view import LiveView, needs_mjpython

        if a.dry:
            p.error("--live shows the physics, and a dry run has none")
        if a.speed < 0:
            p.error("--speed must be 0 or more")
        if needs_mjpython():
            p.error("on macOS the window needs MuJoCo's launcher: uv run mjpython scripts/run_mission.py --live")
        view = LiveView(a.speed)
    from deciding.run import run_mission

    out = a.out or ROOT / "runs" / f"{a.layout.stem}_{'dry_' if a.dry else ''}{time.strftime('%Y%m%d_%H%M%S')}"
    s = run_mission(a.layout, out, a.dry, view=view)
    print(f"{len(s['delivered'])} of {s['cans']} cans delivered in {s['time_s']:.0f} s ({s['trips']} trips, {s['end']}). Records: {out}")
    if view is not None:
        view.hold(s)
    return 0 if len(s["delivered"]) == s["cans"] else 1


if __name__ == "__main__":
    sys.exit(main())
