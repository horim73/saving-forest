"""Standalone render-view script for Saving Forest.

Loads saving_forest_world.blend and renders a specified set of views with
configurable quality.  Meant to be called after build_world.py has built the
scene.

Run (headless):
    "$BLENDER" -b forest/blender/saving_forest_world.blend \
        --python forest/blender/render_views.py -- \
        [--preset base_aerial base_trail_a base_diorama] \
        [--quality preview|cinematic|interactive] \
        [--step base-scene]

If the .blend file doesn't exist the script will call build_world.py's main()
to build it first (factory-startup mode), then render.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import bpy

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "."))

from forest.blender.common.cameras import RENDER_PRESETS  # noqa: E402
from forest.blender.common.lighting import setup_cycles, setup_lighting  # noqa: E402

RENDERS = REPO / "forest" / "exports" / "renders"


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", nargs="+", default=list(RENDER_PRESETS.keys()),
                    help="Render preset names (default: all base scene presets)")
    ap.add_argument("--quality", default="preview",
                    choices=["preview", "cinematic", "interactive"])
    ap.add_argument("--step", default="base-scene")
    ap.add_argument("--samples", type=int, default=0)
    return ap.parse_args(argv)


def main() -> int:
    args = parse_args()
    scene = bpy.context.scene

    render_log_path = RENDERS / "render_log.json"
    render_log: dict = {}
    if render_log_path.exists():
        try:
            render_log = json.loads(render_log_path.read_text())
        except Exception:
            pass

    step_dir = args.step.lower().replace(".", "_")
    render_dir = RENDERS / step_dir
    render_dir.mkdir(parents=True, exist_ok=True)

    for preset_name in args.preset:
        cfg = RENDER_PRESETS.get(preset_name)
        if cfg is None:
            print(f"  [render_views] unknown preset {preset_name!r}, skipping")
            continue

        cam_name = cfg["camera"]
        lighting_preset = cfg.get("lighting", "sunny")
        resolution = cfg.get("resolution", (960, 540))

        cam_obj = bpy.data.objects.get(cam_name)
        if cam_obj is None:
            print(f"  [render_views] camera {cam_name!r} not in scene, skipping")
            continue

        setup_lighting(lighting_preset, scene)
        setup_cycles(scene, args.quality)
        if args.samples > 0:
            scene.cycles.samples = args.samples

        scene.camera = cam_obj
        scene.render.resolution_x, scene.render.resolution_y = resolution
        scene.render.resolution_percentage = 100
        out_path = render_dir / f"{preset_name}.png"
        scene.render.filepath = str(out_path)

        print(f"  rendering {preset_name} ({cam_name}, {lighting_preset}) …")
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        elapsed = round(time.perf_counter() - t0, 1)
        print(f"    {elapsed:.1f} s → {out_path.name}")

        render_log[f"{step_dir}/{preset_name}"] = {
            "camera": cam_name,
            "lighting": lighting_preset,
            "quality": args.quality,
            "samples": scene.cycles.samples if scene.render.engine == "CYCLES" else "eevee",
            "resolution": list(resolution),
            "elapsed_s": elapsed,
            "path": str(out_path.relative_to(REPO)),
        }

    RENDERS.mkdir(parents=True, exist_ok=True)
    render_log_path.write_text(json.dumps(render_log, indent=2, sort_keys=True) + "\n")
    print(f"render_views done.  Log: {render_log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
