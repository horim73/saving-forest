# Running it

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Everything here runs on a laptop CPU. The robot's cameras are rendered by MuJoCo, so the machine needs working OpenGL. On a Linux machine without a screen, set `MUJOCO_GL=egl` or `MUJOCO_GL=osmesa`.

```bash
uv sync
uv run python scripts/build_physics.py
uv run pytest
```

`uv sync` installs the Python packages, including the Graph-as-Policy runner at a fixed commit. `build_physics.py` computes the layout, the trees and every solid object, and writes the MuJoCo forest to `physics/exports/world/`. It takes about two minutes and gives the same files every time. On another kind of processor the last digits can differ.

## Run a mission

```bash
uv run python scripts/run_mission.py --dry
```

A dry run goes through a whole mission without physics. The robot glides along its commands and a can sticks to the gripper once both pads touch it. The cameras, the map, the planning, the checks and the decisions are the real ones. It takes about an hour on a laptop and shows what the program does and decides. It says nothing about whether a grasp would hold, and it skips the one check that depends on that: how deep the can sits between the jaws.

Leave out `--dry` to simulate the physics:

```bash
uv run python scripts/run_mission.py
```

This takes a lot longer than the time it simulates. The mission in the film covers about 18 minutes and took about 50 minutes on a cluster node.

Every run writes a folder in `runs/` with the decisions (`decisions.jsonl`), what each piece of work did (`ledger.json`) and a summary (`summary.json`).

## Build the forest you see

The Blender scene needs [Blender](https://www.blender.org/) 5.3 and the CC0 textures and models, which are downloaded and not stored here:

```bash
uv run python scripts/fetch_assets.py
```

The scripts in `forest/blender/` then build the scene step by step. [Forest](forest.md) lists the order.

## Change something

- `deciding/config/mission.json` holds the settings of the mission: speeds, camera limits, grip strength, time limits.
- `deciding/graph/workflow.json` holds the decision graph and the numbers its rules use.
- `deciding/layouts/` says where the cans lie. Copy the file, move the cans, and pass it with `--layout`.
- `forest/config/world.toml` holds everything about the forest: hills, trails, trees, rocks, logs, cabin.
