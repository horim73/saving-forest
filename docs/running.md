# Running it

## First-time setup

Use a terminal on macOS or Linux. You need Git, `curl` and [uv](https://docs.astral.sh/uv/getting-started/installation/). `uv` installs Python 3.11 and the Python dependencies for this project. Blender is optional; the mission does not need it.

On **macOS**, check whether Git is available:

```bash
git --version
```

If it is missing, install Apple's Command Line Tools, which include Git, and finish the installer before continuing:

```bash
xcode-select --install
```

On **Ubuntu or Debian Linux**, install Git and `curl` if needed. On other distributions, use their package manager:

```bash
sudo apt-get update
sudo apt-get install git curl
```

Install `uv` on either platform if you do not already have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new terminal after installation so `uv` is on your path. Then clone the repository and build the physics environment:

```bash
git clone https://github.com/horim73/saving-forest.git
cd saving-forest
uv sync --locked
uv run python scripts/build_physics.py
```

If you already have a checkout, open a terminal in that folder and start at `uv sync --locked`.

The locked install uses the versions in `uv.lock`, including the Graph-as-Policy runner at a fixed commit. `build_physics.py` generates the layout and solid objects and writes the MuJoCo forest to `physics/exports/world/`. The build takes one to two minutes. Repeated builds on the same platform were reported to produce identical files; another processor can differ in the last digits.

MuJoCo needs working OpenGL to render the robot's depth cameras, even when no window is open. A dedicated GPU is not required. For an interactive replay on Linux, use a graphical desktop with working OpenGL drivers. On a headless Linux machine, the mission can use `MUJOCO_GL=egl` with a compatible driver or `MUJOCO_GL=osmesa` with OSMesa installed. Neither creates an interactive desktop; copy the completed run folder to a machine with a display to use the viewer.

## Run a mission

```bash
SF_RUN="runs/inspection_$(date +%Y%m%d_%H%M%S)"
uv run python scripts/run_mission.py --out "$SF_RUN"
```

This is the mission in the pictures: seven cans, full physics, both walking networks and the simulated cameras. It covers about 18 minutes of simulated time and took 12 minutes on an Apple M5 laptop and 50 minutes on a cluster node with x86 processors.

The command runs without an interactive window and writes to the new folder stored in `SF_RUN`. To watch the robot while it runs, see [Watch it live](#watch-it-live). Keep the same terminal open for the replay commands. The output path is also printed after `Records:` at the end. Without `--out`, the script chooses a timestamped folder in `runs/`. Use a new folder for each run; an existing output directory is rejected.

The output files are:

| File | What is in it |
|---|---|
| `summary.json` | cans delivered, trips, time, how the mission ended, software versions |
| `decisions.jsonl` | every tool call of the decision graph, in order, with its arguments and outcome |
| `ledger.json` | each task’s outcome, with measured errors and slips |
| `motion.npz` (physics runs only) | position of every joint and every can, 25 times per second |
| `layout.json` | where the cans lay |
| `graph/` | the trace that Graph-as-Policy writes itself, including the rule behind each choice |

The time limits in `deciding/config/mission.json` include real elapsed time: 99 minutes for the whole mission, 60 for one walk, about 20 for one grasp and 15 for one unloading. These limits stop a stalled run, but on a slow computer they can also end a mission that is still making progress.

## Watch it live

`--live` opens MuJoCo's viewer while the mission runs. On **macOS**, start it with the `mjpython` launcher installed with MuJoCo:

```bash
SF_RUN="runs/live_$(date +%Y%m%d_%H%M%S)"
uv run mjpython scripts/run_mission.py --live --out "$SF_RUN"
```

On **Linux with a graphical desktop**:

```bash
SF_RUN="runs/live_$(date +%Y%m%d_%H%M%S)"
uv run python scripts/run_mission.py --live --out "$SF_RUN"
```

With plain `python` on macOS, the script stops before the mission starts and prints the `mjpython` command. A computer without a desktop can't open the window; run the mission without `--live` and replay it later on a computer with a display.

The window opens close to the robot and follows it. The corner shows the simulated time, the current task, the cans collected so far (in the bin or already delivered), the cans delivered and the pace.

| Key or mouse | What it does |
|---|---|
| drag, scroll | rotate the camera, zoom |
| Enter | switch between following the robot and a free camera (Esc also frees it) |
| `=` and `-` | faster and slower: 0.25, 0.5, 1, 2, 4, 8 or 16 times real time, or as fast as the computer can |
| Tab, Shift+Tab | MuJoCo's side panels |

The mission starts with real time as its target pace (`--speed 1`); how closely it keeps that pace depends on the computer. `--speed 4` starts four times faster, and `--speed 0` starts as fast as the computer can. When the computer can't keep the chosen pace, the mission runs as fast as it can, and the corner shows the pace it reaches, for example `1x real time, now 0.5x`.

The window shows a copy of the simulation. Dragging a body or changing a setting in MuJoCo's side panels changes only what you see, not the mission. The window does not change the physics, walking networks, decisions or safety checks. On the same Mac, a short mission and the full mission each recorded identical motion, decisions and task outcomes with and without the window. The window does slow the computer down, though, and the mission's real-time limits count elapsed time, so on a slower computer a run with the window could reach a limit that the same run without it would not.

The window does cost speed. MuJoCo redraws it at every screen refresh, detailed ground included, and it shares the graphics chip with the robot's depth camera, which renders about half as fast while the window is open. On an Apple M5 laptop, a short mission at full speed took 503 seconds with the window and 205 seconds without it. With the window open, expect the mission to fall behind real time while the robot walks and looks for cans, and to take longer than the 19 minutes it covers in simulation. For the quickest result, run without `--live` and replay the run afterwards.

Closing the window doesn't stop the mission. The terminal prints that the mission goes on, and it finishes and saves its records as usual. When the mission ends with the window still open, the window keeps the last picture and the terminal waits until you close it. To stop a mission, press Ctrl+C in the terminal.

## Inspect the results

In the same terminal where you ran the mission:

```bash
printf '%s\n' "$SF_RUN"
ls "$SF_RUN"
uv run python -m json.tool "$SF_RUN/summary.json"
head -n 5 "$SF_RUN/decisions.jsonl"
```

In `summary.json`, `delivered` lists the cans that reached the box, `cans` gives the total, `trips` counts the trips and `time_s` is simulated time. `wall_s` is elapsed real time, and `end` explains why the mission finished. `decisions` counts the times the graph chose what to do next. `decisions.jsonl` has one line for each of those choices and one for each task the robot then carried out, so the full mission has 12 decisions and 33 lines. Check those together: a completed process does not necessarily mean every can was delivered. The mission command returns exit code 1 if fewer than all cans were delivered.

Read `decisions.jsonl` for the decision sequence and `ledger.json` for individual task outcomes, including refused pickups and measured errors. Compare the results with [the recorded runs](#the-same-mission-again), allowing for differences in timing or an extra pickup attempt.

## Play it back

On **macOS**, use the `mjpython` launcher installed with MuJoCo:

```bash
uv run mjpython scripts/replay_mission.py "$SF_RUN"
```

On **Linux with a graphical desktop**:

```bash
uv run python scripts/replay_mission.py "$SF_RUN"
```

Drag to rotate the camera and scroll to zoom. The camera follows the robot. The viewer plays recorded positions; it does not simulate a new mission. Dry runs do not write `motion.npz` and cannot be replayed this way.

To jump to 600 seconds of simulated time and play at four times normal speed, close the viewer and use the command for your platform:

```bash
# macOS
uv run mjpython scripts/replay_mission.py "$SF_RUN" --start 600 --speed 4
```

```bash
# Linux
uv run python scripts/replay_mission.py "$SF_RUN" --start 600 --speed 4
```

Choose a starting time within your recording and a positive playback speed. Leave out the options to replay from the beginning at normal speed. To save an image at 170 seconds instead of opening the viewer, use this on either platform:

```bash
uv run python scripts/replay_mission.py "$SF_RUN" --picture 170 can.png
```

`SF_RUN` is a shell variable, so a new terminal will not remember it. From the repository root, list the saved runs and set it to the folder you want to inspect:

```bash
ls -dt runs/*/
printf 'Paste the run folder path: '
read -r SF_RUN
```

Paste the folder path printed by the mission, without surrounding quotes. Then use the replay command for your platform. A copied run needs both `motion.npz` and `layout.json`; keep the whole output folder together.

![Three moments of a replay: holding the first can, back at the cabin, emptying the bin for the second time](images/replay.jpg)

*Seconds 130, 555 and 1127 of the run from this repository.*

### Physics replay and the cinematic forest

MuJoCo's viewer shows the robot, cans and collision geometry used by the simulation. It does not show the detailed Blender trees, textures or decorative plants seen in the cinematic forest. Those pictures and the film used recorded motion in a separate browser viewer, which is not included in this repository. You can [build the Blender forest](forest.md#how-the-picture-is-made), but that alone does not reproduce the cinematic replay.

## Run the decisions without physics

```bash
uv run python scripts/run_mission.py --dry
```

In a dry run, the robot moves exactly as commanded, and a can sticks to the gripper once both pads touch it. This lets you follow the cameras, mapping, planning and decisions without simulating physical motion. It cannot test whether the robot stays on its feet or whether a grasp holds. The grasp-seating check, which measures how deeply the can sits between the jaws, is skipped.

A dry run still plans the grasps, so it is not necessarily faster: the recorded run took 18 minutes on an Apple M5 laptop, mostly spent planning.

## Tests

```bash
uv run pytest -m "not slow"     # about two minutes
uv run pytest                   # with a short mission, once with physics and once without: about 15 minutes
```

The tests need the forest from `build_physics.py`. The slow tests run short missions that pick up cans and bring them home, using the walking networks to move the legs. Three scripts check the forest itself: `check_terrain_in_mujoco.py`, `check_tree_colliders.py` and `check_physics_world.py`.

## The same mission again

The pictures show a run from 10 December 2026 on a Linux cluster, made before the code was reorganized for this repository. On 21 December the mission was run again on a Mac, from a fresh clone of this repository and without access to anything outside of it.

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

The two runs differ slightly. Floating-point rounding can affect contacts and let small differences grow, though this comparison does not establish every cause. The robot positions were less than 1 mm apart for the first 38 seconds, and the paths stayed within 4 cm of each other.

Two pickups account for most of the time difference. The fourth can was put away 6 seconds faster. At the fifth can, a check rejected the motion before the gripper closed. The arm withdrew, the robot stepped closer and the second attempt worked. That added 49 seconds.

The run did not record which part of the check failed. Repeating the check afterwards suggested a possible explanation: it passed at the can’s true position, but could refuse when the camera estimate was 1 or 2 mm off in the wrong direction. Similar refusals occurred in checks at other cans. A small estimation error is therefore a plausible cause, not a confirmed diagnosis of that attempt.

## Build the forest you see

The detailed forest in the pictures is made with [Blender](https://www.blender.org/). Follow the commands in [Forest](forest.md#how-the-picture-is-made) to build it. Blender is not needed to run the mission.

## Change something

- `deciding/config/mission.json` holds the settings of the mission: speeds, camera limits, grip strength, time limits.
- `deciding/graph/workflow.json` holds the decision graph and the numbers its rules use.
- `deciding/layouts/` contains the can layouts. Copy a layout file, change the can positions and pass the copy with `--layout`.
- `forest/config/world.toml` holds everything about the forest: hills, trails, trees, rocks, logs, cabin.
