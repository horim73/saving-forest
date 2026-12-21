#!/usr/bin/env python3
"""Build the detailed forest in Blender, for pictures only. The mission doesn't need it.

    uv run python scripts/fetch_assets.py --all     # textures and plant models, 1.2 GB
    uv run python scripts/build_physics.py
    uv run python scripts/build_pictures.py

Writes forest/blender/saving_forest_world.blend. Set BLENDER to the program if it is not on the PATH; made with Blender 5.3.
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAC = "/Applications/Blender.app/Contents/MacOS/Blender"
STEPS = (
    "scripts/build_tree_atlases.py",  # textures of leaves and needles
    "forest/blender/derive_hdri.py",  # sky without the sun, which becomes a lamp
    "forest/blender/build_tree_library.py",
    "forest/blender/build_obstacle_library.py",
    "forest/blender/build_vegetation_library.py",
    "forest/blender/build_vegetation_procedural.py",
    "forest/blender/build_cabin_library.py",
    "forest/blender/build_world.py",  # ground, sky, light and cameras; the next steps add to this file
    "forest/blender/export_backdrop_surface.py",
    "scripts/generate_backdrop.py",
    "forest/blender/build_forest.py",
    "forest/blender/build_vegetation.py",
    "forest/blender/build_backdrop_vegetation.py",
    "forest/blender/build_cabin.py",
    "forest/blender/build_litter.py",
)


def main() -> int:
    blender = os.environ.get("BLENDER") or shutil.which("blender") or MAC
    if not Path(blender).exists():
        print("Blender was not found. Set BLENDER to the path of the program.")
        return 1
    for step in STEPS:
        in_blender = step.startswith("forest/blender/")
        options = ["-b", "--factory-startup", "--python-exit-code", "1", "--python"]
        command = [blender, *options, step] if in_blender else [sys.executable, step]
        if step.endswith("build_world.py"):
            command += ["--", "--quality", "none"]  # no test pictures
        start = time.time()
        run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        print(f"{Path(step).name:32s} {'ok' if run.returncode == 0 else 'FAILED'}  {time.time() - start:5.0f} s", flush=True)
        if run.returncode:
            print(run.stdout[-4000:], run.stderr[-4000:], sep="\n")
            return run.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
