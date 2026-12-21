# Running it

You need [uv](https://docs.astral.sh/uv/), which also installs the right Python (3.11). Everything runs on a laptop processor, without a GPU. MuJoCo draws the images of the robot's cameras, so the machine needs working OpenGL. On a Linux machine without a screen, set `MUJOCO_GL=egl` or `MUJOCO_GL=osmesa`.

```bash
uv sync --locked
uv run python scripts/build_physics.py
```

`uv sync` installs the exact versions from `uv.lock`, including the Graph-as-Policy runner at a fixed commit. `build_physics.py` computes the layout, the trees and every solid object, and writes the MuJoCo forest to `physics/exports/world/`. It takes one to two minutes and gives the same files every time. On another kind of processor the last digits can differ.

## Run a mission

```bash
uv run python scripts/run_mission.py
```

This is the mission in the pictures: seven cans, full physics, both walking networks and the simulated cameras. It covers about 18 minutes of simulated time and took 12 minutes on an Apple M5 laptop and 50 minutes on a cluster node with x86 processors.

Every run writes a new folder in `runs/`:

| File | What is in it |
|---|---|
| `summary.json` | cans delivered, trips, time, how the mission ended, software versions |
| `decisions.jsonl` | every call of the decision graph: what it could see, what it chose and why |
| `ledger.json` | what each piece of work did, with the measured errors and slips |
| `motion.npz` (physics runs only) | position of every joint and every can, 25 times per second |
| `layout.json` | where the cans lay |
| `graph/` | the trace that Graph-as-Policy writes itself |

A mission has limits on real time, not only on simulated time: 99 minutes for the whole mission, 60 for one walk, 20 for one grasp and 15 for one unloading. They stop a run that hangs. On a computer several times slower than a laptop they can end a good run too early. They are in `deciding/config/mission.json`.

## Play it back

```bash
uv run python scripts/replay_mission.py runs/your-run-folder        # Linux
uv run mjpython scripts/replay_mission.py runs/your-run-folder      # macOS
```

Replace `your-run-folder` with the output folder printed by the mission command. Dry runs do not write `motion.npz` and cannot be replayed this way.

This opens MuJoCo's viewer and moves the robot along the recorded motion. `--start 600` begins at a later second and `--speed 4` plays faster. With `--picture 170 can.png` it saves one picture instead of opening a window.

![Three moments of a replay: holding the first can, back at the cabin, emptying the bin for the second time](images/replay.jpg)

*Seconds 130, 555 and 1127 of the run from this repository.*

## Run the decisions without physics

```bash
uv run python scripts/run_mission.py --dry
```

In a dry run the robot glides along its commands, and a can sticks to the gripper once both pads touch it. The cameras, the map, the planning, the checks and the decisions are the real ones. It shows what the program does and decides. It says nothing about whether the robot would stay on its feet or a grasp would hold, and it skips the one check that depends on that: how deep the can sits between the jaws. It took 18 minutes on an Apple M5 laptop. Planning the grasps is most of that.

## Tests

```bash
uv run pytest -m "not slow"     # about two minutes
uv run pytest                   # with a short mission, once with physics and once without: about 15 minutes
```

The tests need the forest from `build_physics.py`. The slow ones walk with the real networks, pick up cans and bring them home. Three scripts check the forest itself: `check_terrain_in_mujoco.py`, `check_tree_colliders.py` and `check_physics_world.py`.

## The same mission again

The pictures show a run from 10 December 2026 on a Linux cluster, made with an earlier arrangement of this code. On 21 December the mission was run again on a Mac, from a fresh clone of this repository and without access to anything outside of it.

| | First run | Run from this repository |
|---|---|---|
| Cans delivered | 7 of 7 | 7 of 7 |
| First trip, second trip | 4 cans, 3 cans | 4 cans, 3 cans |
| Order of the cans | 3, 2, 6, 5, then 0, 4, 1 | the same |
| Decisions of the graph | 12 | 12, the same ones |
| Safety stops | 0 | 0 |
| Pickups that needed a second try | 0 | 1 (can 0) |
| Largest slip of a can in the gripper | 1.16 mm | 1.17 mm |
| Distance walked | 127.1 m | 127.2 m |
| Simulated time | 1,093.6 s | 1,136.0 s |
| Real time | 50 min, saving much more data | 12 min |
| Computer | x86-64, Linux | Apple M5, macOS 27.2 |
| Python, MuJoCo, NumPy | 3.11.18, 4.0.1, 2.4.6 | the same |

The two runs do not match to the last digit. Floating-point differences between platforms can grow in a simulation with contacts; these runs do not isolate every source of divergence. The robots were less than 1 mm apart for the first 38 seconds and never more than 4 cm away from each other's path.

The difference in time comes from two pickups. The fourth can was put away 6 seconds faster. At the fifth can, the check before closing the gripper refused, so the arm went back, the robot stepped closer and the second try worked. That cost 49 seconds. The run doesn't record which part of that check failed. Repeating the check afterwards gives a likely reason: at the can's true position the grasp is fine, but if the camera's estimate is 1 or 2 mm off in the wrong direction, the check refuses. That is true at the other cans too, so a second try can happen at any of them.

## Build the forest you see

The detailed forest in the pictures is made with [Blender](https://www.blender.org/). [Forest](forest.md#how-the-picture-is-made) has the commands. The mission doesn't need it.

## Change something

- `deciding/config/mission.json` holds the settings of the mission: speeds, camera limits, grip strength, time limits.
- `deciding/graph/workflow.json` holds the decision graph and the numbers its rules use.
- `deciding/layouts/` says where the cans lie. Copy the file, move the cans, and pass it with `--layout`.
- `forest/config/world.toml` holds everything about the forest: hills, trails, trees, rocks, logs, cabin.
