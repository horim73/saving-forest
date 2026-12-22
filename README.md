# Saving Forest

I’m a college student studying math, and I’ve always been curious about what robots are capable of and how we can use them to make the world a little better.

One day, I came across a news story about how much trash people leave behind in forests. It was sad to see, especially considering how much forests give us. They absorb carbon dioxide, help protect our water and soil, and provide a home for countless living things. And on top of all that, they’re beautiful.

So I thought, what if I built a robot that could help clean them up?

This was my first simulation-based robotics project, and I wanted to use it as an opportunity to learn how different parts of robotics work together, from walking and perception to manipulation and decision-making.

![The Saving Forest poster: the robot with its arm and bin in the simulated forest, near the cabin](docs/images/poster.jpg)

<table>
<tr><th colspan="2">In short</th></tr>
<tr><td><strong>What the robot does</strong></td><td>It walks through a simulated forest, finds cans with its depth cameras, picks them up with its arm, carries up to four at a time and empties its bin at a cabin. In the mission shown here it brought home seven of seven cans in two trips.</td></tr>
<tr><td><strong>Built for this project</strong></td><td>The forest and its physics, finding the cans, the map and the routes, picking up, storing and unloading, the decision rules and the safety checks.</td></tr>
<tr><td><strong>Adapted from others</strong></td><td>The robot model and its walking controller come from <a href="https://github.com/iit-DLSLab/trash-collection-isaaclab">BinWalker</a> (IIT). A second walking controller is included for faster travel; <a href="docs/walking.md">Walking</a> explains what the records say about its training and what remains unverified. <a href="https://github.com/graph-robots/graph-as-policy">Graph-as-Policy</a> (UC Berkeley) runs the decision graph.</td></tr>
<tr><td><strong>What it shows, and what it doesn't</strong></td><td>A complete mission in <a href="https://mujoco.org/">MuJoCo</a> without a restart or human intervention, followed by a rerun from this repository. These two runs do not give a success rate. Everything happened in simulation, which supplies the robot’s position and other information. More under <a href="#11-limitations">Limitations</a>.</td></tr>
<tr><td><strong>How it was made</strong></td><td>I stayed involved throughout the project, with substantial help from AI assistants in writing code and running experiments. More in <a href="docs/ai_assistance.md">How AI was used</a>.</td></tr>
</table>

[Run it](#quick-start) · [How the systems fit together](#the-pieces-in-one-picture) · [Results](#8-how-it-ended) · [Limitations](#11-limitations) · [Technical documentation](docs/README.md)

## Quick start

You need Git and [uv](https://docs.astral.sh/uv/) on macOS or Linux. [First-time setup](docs/running.md#first-time-setup) includes installation commands. `uv` installs Python 3.11 and the project dependencies. The mission needs working OpenGL for its depth cameras, but no dedicated GPU or Blender installation.

```bash
git clone https://github.com/horim73/saving-forest.git
cd saving-forest
uv sync --locked
uv run python scripts/build_physics.py
SF_RUN="runs/inspection_$(date +%Y%m%d_%H%M%S)"
uv run python scripts/run_mission.py --out "$SF_RUN"
```

The physics build takes about a minute. The recorded full mission took about 12 minutes on an Apple M5 laptop, covering about eighteen minutes in simulation. Keep this terminal open: `SF_RUN` holds the output folder for [replaying and inspecting your run](#9-see-it-yourself).

## The mission

Our robot leaves the cabin, looks around for cans, picks them up one by one and drops them into the bin on its back. It brings home four cans, heads back out for the other three and empties the bin again.

![The robot picks up its first can](docs/images/grasp.webp)

*The first pickup. The motion comes from the physics simulation and is played back here in the detailed forest. The whole mission covers about eighteen minutes of simulated time.*

## The pieces, in one picture

Picking up a can sounds simple. But once I started thinking about everything our robot would have to do on its own, there were a surprising number of problems to solve. Getting the parts to work together was a challenge of its own.

Take just one example: a can lying next to a tree. The robot first has to recognize it and estimate how far away it is. Then it needs a place to stand where the arm can reach without hitting the tree, even if the ground is uneven. After the pickup, it still has to move the can into the bin on its back without dropping it.

And once the can is in the bin, should it look for another one or head back to the cabin?

That one pickup depends on perception, walking, manipulation and decisions working together. These are the seven parts of the project and how they pass work to each other.

![The seven parts of the project and how they hand work to each other](docs/images/pieces.jpg)

![The simulated forest, with a trail between birch and beech trees](docs/images/forest_render.jpg)

## 1. Building the forest

At first, I hoped to eventually take what I built into a real forest. I thought that if the simulated forest looked realistic enough, with detailed trees and high-resolution textures, the robot's visual experience would be closer to reality and it would transfer more easily.

As I learned more about sim-to-real transfer, I realized that this was too simple. A forest can look convincing to me while leaving out things that matter to the robot. A depth camera might return noisy distances, or a small calibration error might put a can a few millimeters away from where the robot thinks it is. For a system that uses color images, lighting, shadows and visual appearance matter too. Visual realism can be useful, but its value depends on what the perception system actually sees and uses.

Then there is what happens when the robot touches something. A small change in a slope or the ground's friction can change how a foot lands. A heavier can, a more slippery surface or a different contact response can change whether a grasp holds. Physical motors also have delays, friction and limits that may differ from the actuator model. Better textures alone cannot account for those differences.

One approach I became interested in is [domain randomization](https://openai.com/index/generalizing-from-simulation/): varying conditions during training so a controller does not depend on one exact simulated world. That could mean changing terrain, friction, object mass, camera noise or lighting, depending on the task. I would also want to test across different environments. Those are directions for further work here, not techniques I implemented and validated as a sim-to-real pipeline.

For this project, the distinction between the two forests matters. Blender builds the detailed forest shown in the pictures. Our robot actually sees depth images rendered by MuJoCo from the physics scene; it does not see Blender's textures, lighting or decorative vegetation.

![The plan of the forest seen from above: trails, cabin and the eight litter zones](docs/images/world_plan.jpg)

Python lays out the hills, trails, cabin, trees, rocks, logs and cans. Blender and MuJoCo use that shared layout, so the visible forest and its solid ground and obstacles line up.

I eventually kept the project in simulation, but I still wanted the robot's actions to have physical consequences: a foot could slip on a slope, a can could fall from the gripper, and carrying several cans would add a load. And honestly, I still wanted to make a beautiful forest because I thought it would be cool to build one.

![The finished forest from above, with the cabin in the middle](docs/images/forest_aerial.jpg)

## 2. Making it physical

Grasping gave me a concrete way to think about those physical consequences. If our robot barely caught the edge of a can, could it lift it and hold on all the way to the bin?

![The same spot in Blender on the left and in MuJoCo on the right](docs/images/looks_vs_physics.jpg)

*The same spot in Blender and MuJoCo. A tree can look pretty simple and still get in the way.*

MuJoCo calculates how the robot and the can move as the gripper closes. Nothing glues the can to the gripper. The can has weight, and friction affects whether the fingers can hold on to it. If it slips, it can fall.

![The gripper closing on a can](docs/images/grip_closeup.jpg)

### How a replay works

During a mission with physics, the simulation saves the motion of the robot and the cans in a file called `motion.npz`. [`scripts/replay_mission.py`](scripts/replay_mission.py) plays it back in MuJoCo’s viewer, so I can move the camera around and watch the same pickup from another angle without running the whole mission again.

The pictures of the robot in the detailed forest were made the same way, from recorded motion. I used a browser viewer for them that isn’t part of this repository yet.

## 3. The robot

At first, I wanted to use a humanoid. Then I pictured trying to get it to walk up and down an uneven trail, bend down, pick up a can and get back up again. A dog-like robot with an arm made more sense to me.

![The robot with its parts labelled: arm, gripper, depth cameras, bin and legs](docs/images/robot_sheet.jpg)

I used the robot model and trained walking controller from [BinWalker](https://github.com/iit-DLSLab/trash-collection-isaaclab), a project by the Dynamic Legged Systems lab at the Italian Institute of Technology. The Unitree AlienGo carries a six-joint Unitree Z1 arm, a gripper and a bin. For this project the bin got a hinge and a motor, so it can tip and empty itself. Two simulated depth cameras sit at the front.

The bin rides on our robot’s back because I thought it would be pretty inconvenient for it to walk all the way back to the cabin every time it picked up a single can.

![The robot from three sides](docs/images/robot_views.jpg)

## 4. How does the robot find a can?

One thing that confused me was seeing a can right in front of our robot and watching it refuse to pick it up. In some runs, the robot had marked the center of the can a few millimeters too low on its map. The gripper would have hit the can as it opened, so the robot stopped before trying the grasp.

![How a depth image becomes a can on the map, in five steps](docs/images/seeing_steps.jpg)

MuJoCo gives our robot its own position. Its depth camera measures how far away each visible surface is. The code turns those measurements into points in 3D, removes the ground and groups the remaining points.

If a group looks like a cylinder the size of a can, the robot estimates where the center is and which way the can is lying. It saves that on its map and takes another look before reaching. That map comes from the camera estimates, though later checks also use the cans’ true positions from the simulator.

## 5. Walking and finding the way

Two neural networks move the legs, and they take turns:

- **BinWalker’s original controller** runs whenever our robot stands, turns on the spot or creeps into position. The grasps were developed for the posture this controller holds.
- **A second controller**, described in the development records as further training from BinWalker’s, runs when our robot walks faster. It takes over when the commanded speed reaches 0.30 m/s and switches back once the speed has stayed below 0.27 m/s for 0.3 seconds.

With an empty bin on flat ground, the robot is commanded to cruise at 0.75 m/s. That is a target speed, not a measured maximum. [Walking](docs/walking.md) explains the settings and what remains uncertain about the second controller’s training.

The rest was figuring out where to send our robot, how fast it should walk with cans on its back and, surprisingly, where it should stop.

Getting as close as possible to a can sounds like a good idea until it’s underneath the robot. The arm is mounted up front, so the robot needs to stop a little short, face the can and leave the gripper enough room to open.

![The planned route and the path the robot walked, drawn on its map](docs/images/walking_route.jpg)

*The dashed line shows the plan. The solid green line shows where the robot actually walked.*

The simulator supplies the ground and obstacle map; the robot does not build it from its cameras. The planner marks obstacles and steep ground as off-limits and leaves room around them. It plans a route through the remaining space. The robot follows that route one point at a time, then turns to line up with the can. The two networks take care of moving the legs.

## 6. Picking up a can and storing it

Try putting a can in your backpack while you’re still wearing it. That’s pretty much what I was asking our robot to do, sometimes on a slope.

| Component | Method | Purpose |
|---|---|---|
| Finding cans | Depth images, ground removal, cylinder fitting | Estimate where a can is and which way it lies |
| Path planning | A* algorithm | Find a traversable route around obstacles |
| Locomotion, slow | BinWalker's original reinforcement learning policy | Stand, turn on the spot, creep into position |
| Locomotion, fast | A second network, reported as a fine-tuned BinWalker policy | Handle faster travel, with speed-based switching |
| Arm motion planning | Inverse Kinematics (IK) with collision checks | Calculate joint angles needed to reach a target |
| Arm control | PD (Proportional-Derivative) control with gravity compensation | Track desired joint positions using position and velocity feedback |
| Gripper control | Torque control with slip feedback | Grip a little harder when a can starts to slip |
| Manipulation | Programmed, sequential motion planning | Execute reaching, grasping, lifting, transferring and releasing |
| High-level decision-making | Fixed rules in a graph, run by Graph-as-Policy (GaP) | Decide which task to execute next |

![Six steps of a pickup: reach, grip, lift, over the bin, let go, empty the bin](docs/images/grasp_steps.jpg)

Our robot looks at the can again, reaches down and closes the gripper around it. Once it has a hold, the arm lifts the can, swings it over the bin, lowers it inside and lets go. Then it pulls back so the robot can walk again.

The checks continue through the whole pickup. If the can slips too far or the arm pushes into the ground, the robot stops. Some of these checks, such as how far a can has slipped, read exact values from the simulator. A real robot would have to measure them.

![The bin tips over the blue box at the cabin](docs/images/bin_tip.jpg)

*Back at the cabin, the bin tips over the blue box, empties and closes again.*

## 7. How does the robot decide what to do next?

Say our robot already has three cans on its back. There’s room for one more, but the next can is all the way across the forest. Is it even worth walking over there? This kind of question excited me the most while working on the project.

At first, I thought it would make sense to always fill up the bin before returning home. But what if there are three more cans near that fourth can? Our robot would have to walk all the way across the forest, pick up one can, return home, and walk all the way back to the same area again. Wouldn't it make more sense to empty the bin first and collect all four cans in a single trip?

Once I started thinking about distance, energy, carrying capacity and the risk of failure, choosing the next can became an optimization problem. When I looked into it, I found that it is close to the **Capacitated Vehicle Routing Problem (CVRP)**.

Our robot does not solve that problem. It follows a rule of thumb: with cans on its back, anything more than about 30 m away waits for the next trip. That limits long detours while carrying cans, but it only looks at the next step. It can miss a better plan for the whole mission.

I chose Graph-as-Policy (GaP), developed at UC Berkeley, because I wanted to follow how our robot made a decision. If it went home with three cans and room for another, I wanted to see which rule sent it home and whether that made sense.

The decision process is a graph: each node is a task, and each arrow leads to the next step based on how that task ended.

GaP is the framework: it defines what a graph looks like and runs it. The graph itself, its rules and the tools it calls were written for this project and live in [`deciding/`](deciding/). GaP can also let a language model generate graphs. That isn’t used here, and no language model runs during a mission.

![The decision graph and its rules in order](docs/images/decisions.png)

### The order matters

- If the bin has four cans, go home and empty it.
- Pick the nearest can on gentle ground first. Then consider cans on a slight slope. If the robot is already carrying cans, a long detour can wait.
- If there’s a place the robot hasn’t visited that would let it see new ground, go take a look.
- If only steep spots are left, try the gentlest one with an empty bin.
- When there’s nothing else it can reach, go home, unload anything left and finish.

The rules stay fixed throughout the run. The graph picks the next task and never moves a joint. The walking, grasping and unloading code handles the movement and checks whether it’s safe to continue. A safety stop ends the mission. The graph can’t override it.

The project also explored reinforcement learning for this step. The development records describe fast tests without physics where it didn’t beat a planner that looks ahead. [Deciding](docs/deciding.md) has more on that.

## 8. How it ended

For me, the best part was watching our robot empty its bin and turn around to go get the rest. It brought home four cans on the first trip and three on the second. By the time it finished, all seven cans were in the box at the cabin and about eighteen minutes had passed in simulation.

The mission was run again from a fresh copy of this repository, on a different kind of computer:

| | First run (the pictures) | Run from this repository |
|---|---|---|
| Cans delivered | 7 of 7 | 7 of 7 |
| Cans per trip | 4, then 3 | 4, then 3 |
| Safety stops | 0 | 0 |
| Pickups that needed a second try | 0 | 1 |
| Simulated time | 1,093.6 s | 1,136.0 s |
| Computer | x86 Linux server, 50 minutes | Apple M5 laptop, 12 minutes |

Both runs use the same forest with the cans in the same places. The rerun shows that the code here completed that mission again, with one extra pickup attempt. Two runs don’t show how often it works.

## 9. See it yourself

Start with [Quick start](#quick-start) to install the dependencies, build the physics environment and run the full mission. It runs without an interactive window and saves the result. In the same terminal, check where your files went:

```bash
printf '%s\n' "$SF_RUN"
ls "$SF_RUN"
uv run python -m json.tool "$SF_RUN/summary.json"
```

The summary lists the delivered cans, number of trips, simulated time and reason the mission ended. `decisions.jsonl` records the graph’s tool calls in order, with their arguments and outcomes; `ledger.json` records task outcomes. The script also prints the output path after `Records:` when it finishes.

To watch the robot while the physics runs, add `--live`. On **macOS**:

```bash
SF_RUN="runs/live_$(date +%Y%m%d_%H%M%S)"
uv run mjpython scripts/run_mission.py --live --out "$SF_RUN"
```

On **Linux with a graphical desktop**, use `uv run python` instead of `uv run mjpython`. MuJoCo's window follows the robot and shows the simulated time, the current task, and how many cans have been collected and delivered. Real time is its target pace; how closely it keeps that pace depends on the computer. Closing the window doesn't stop the mission. In the runs compared on the same Mac, the records matched runs without `--live`; the window does slow the computer, and the real-time limits still apply. [Running it](docs/running.md#watch-it-live) explains the controls and the speed.

Open the recorded motion on **macOS**:

```bash
uv run mjpython scripts/replay_mission.py "$SF_RUN"
```

On **Linux with a graphical desktop**:

```bash
uv run python scripts/replay_mission.py "$SF_RUN"
```

Drag in the viewer to rotate the camera and scroll to zoom. To start at 600 seconds and play four times faster, close the viewer and rerun the command with `--start 600 --speed 4`. [Running it](docs/running.md#play-it-back) has complete examples and explains how to reopen a run from a new terminal.

Both windows show the MuJoCo physics scene. The cinematic forest in the pictures and film uses the detailed Blender environment and a separate browser viewer that is not included here. The replay lets you inspect the recorded motion; it does not run the mission again.

Keep an eye on the last trip. Even with room for one more can, our robot takes another look around, finds nothing new and heads home.

## 10. What’s in this repository

If you’re curious about why the robot went home with three cans, I’d start with [`deciding/`](deciding/). If you want to see how it got them into the bin, start with [`grasping/`](grasping/).

- [`forest/`](forest/) generates the layout and builds the Blender scene.
- [`physics/`](physics/) builds the MuJoCo forest and checks how it lines up with the layout.
- [`robot/`](robot/) puts the robot together in simulation. The BinWalker files and license are in [`robot/third_party/binwalker/`](robot/third_party/binwalker/).
- [`seeing/`](seeing/) finds cans in depth images and estimates where they are.
- [`walking/`](walking/) builds the map, plans routes and follows them.
- [`grasping/`](grasping/) controls the arm, gripper and bin and checks each movement.
- [`deciding/`](deciding/) contains the decision graph, its rules, the tools it can call and the settings of the mission.
- [`docs/`](docs/README.md) has a page for each part of the project, with the numbers and the details this page leaves out.
- [`scripts/`](scripts/) contains the scripts for running the different parts. The checks are in [`tests/`](tests/).

## 11. Limitations

**Simulation to reality (Sim-to-Real)**

Everything here happened in simulation. I haven’t tested this robot on hardware, so I don’t yet know how well it would work in a real forest.

I’m especially interested in the software side: agentic robotics, reinforcement learning, robot learning, motion planning and autonomous decision-making. I also want to work with hardware. I’d like to explore how a system developed in simulation transfers to a real robot, and how measurements from that robot can improve the simulation before trying again (real-to-sim-to-real).

**Grasping and manipulation efficiency**

Picking up a single can takes more than a minute. The manipulation code uses inverse kinematics, feedback control, and a programmed sequence of movements.

Much of that time goes into carrying the can to the bin on the robot’s back. If the arm moves too fast, the can can slip far enough to fail a check.

I’m still curious how much faster the arm could move before the can starts slipping. Better trajectories, different controllers or learned manipulation might help. I’d like to study how other researchers handle that tradeoff between speed and a reliable grasp.

**Partial autonomy**

Our robot searches for cans, chooses which ones to collect, plans routes and returns home. It does all of that with help from information the simulator supplies.

MuJoCo tells it exactly where it is and which way it faces. In a real forest, it would have to estimate that from sensors and account for errors that build up as it moves. That problem is called localization.

The robot also starts with a finished map of the ground and the trees, its depth images have no noise, and some safety checks read the true position of a can. [Limits](docs/limits.md) lists everything our robot is given.

**Generalizability**

The mission shown here was selected because it was fast, complete and had no safety stops. In other runs the robot stopped at a safety check or brought home fewer cans. Collecting all seven cans in this layout, even with the successful rerun, doesn’t tell us how it would do in another forest, on different ground or with the cans scattered elsewhere.

---

## 12. How AI was used

AI assistants contributed substantially to writing code and running experiments. I stayed involved from the original idea onward, exploring approaches, making technical decisions, evaluating results and choosing which problems to investigate next. [How AI was used](docs/ai_assistance.md) gives a little more context.

## 13. Thanks and credits

I’m especially grateful to the Dynamic Legged Systems lab at the Italian Institute of Technology for sharing BinWalker. Being able to start with a robot that could already walk meant I could spend my time figuring out how to get it to clean up the forest.

- [BinWalker](https://github.com/iit-DLSLab/trash-collection-isaaclab) provided the robot model, the bin and the original walking controller. The AlienGo and the Z1 arm were designed by [Unitree Robotics](https://www.unitree.com/). See Giulio Turrisi and coauthors, [BinWalker: Development and Field Evaluation of a Quadruped Manipulator Platform for Sustainable Litter Collection](https://doi.org/10.1109/AIM65483.2026.11658311), AIM 2026.
- [Graph-as-Policy](https://github.com/graph-robots/graph-as-policy) from UC Berkeley runs the decision graph. See Kaiyuan Chen and coauthors, [GaP: A Graph-as-Policy Multi-Agent Self-Learning Harness for Variational Automation (VA) Tasks](https://arxiv.org/abs/2607.05369), CoRL 2026.
- I used [MuJoCo](https://mujoco.org/) for physics, [Blender](https://www.blender.org/) to build the visual forest and [Three.js](https://threejs.org/) to play recorded motion back for the pictures.
- Thanks to the artists who shared the tree and texture assets under CC0. Their credits are in [`forest/assets/LICENSES.md`](forest/assets/LICENSES.md).

## License

The code of this project is under the [MIT License](LICENSE). The writing and images are under [CC BY 4.0](LICENSE-docs). Third-party code, models and assets keep their own licenses. See [`THIRD_PARTY.md`](THIRD_PARTY.md) for details.

If you use this project, [`CITATION.cff`](CITATION.cff) has the citation. Please cite BinWalker too if you use the robot.
