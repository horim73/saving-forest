#!/usr/bin/env python3
"""Build the forest from its settings: layout, cabin, trees, plants, litter and the MuJoCo scene. Takes about two minutes.

    uv run python scripts/build_physics.py

Every step checks its own result and stops the build if a check fails. The same settings give the
same files; on another kind of processor the last digits can differ.
"""

import subprocess
import sys
import time
from pathlib import Path

STEPS = (
    "generate_layout.py",  # hills, trails, zones
    "generate_cabin.py",
    "generate_trees.py",  # thirteen tree models
    "generate_placements.py",  # where trees, rocks, logs and stumps stand
    "generate_vegetation.py",
    "generate_litter.py",
    "export_physics_world.py",
)


def main() -> int:
    here = Path(__file__).resolve().parent
    for script in STEPS:
        start = time.time()
        run = subprocess.run([sys.executable, str(here / script)], cwd=here.parent, capture_output=True, text=True)
        print(f"{script:28s} {'ok' if run.returncode == 0 else 'FAILED'}  {time.time() - start:5.1f} s", flush=True)
        if run.returncode:
            print(run.stdout[-4000:], run.stderr[-4000:], sep="\n")
            return run.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
