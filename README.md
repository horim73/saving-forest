# Saving Forest

Saving Forest is a simulated four-legged robot that finds cans in a forest, picks them up with an arm and carries them back to a cabin.

I’m an Applied Mathematics undergraduate at UC Berkeley. I love forests, and after watching a news story about all the trash people leave behind, I thought, what if I made a robot that could clean it up? This project gave me a way to explore how walking, perception, manipulation and decision-making fit together.

![The robot in the forest after delivering seven of seven cans](docs/images/poster.jpg)

| In short | |
|---|---|
| **What the robot does** | It walks through a simulated forest, finds cans with its depth cameras, picks them up with its arm, carries up to four at a time and empties its bin at a cabin. In the mission shown here it brought home seven of seven cans in two trips. |
| **Built for this project** | The forest and its physics, finding the cans, the map and the routes, picking up, storing and unloading, the decision rules and the safety checks. |
| **Adapted from others** | The robot model and its walking controller come from [BinWalker](https://github.com/iit-DLSLab/trash-collection-isaaclab) (IIT). A second walking controller is included for faster travel; its reported training history and remaining provenance limits are explained in [Walking](docs/walking.md). [Graph-as-Policy](https://github.com/graph-robots/graph-as-policy) (UC Berkeley) runs the decision graph. |
| **What it shows, and what it doesn't** | One complete mission in [MuJoCo](https://mujoco.org/), without a restart or a human helping, and the same mission run again from this repository. It is not a success rate, nothing ran on a real robot, and the simulator tells the robot where it is. More under [Limitations](#11-limitations). |
| **How it was made** | I directed the project. AI coding assistants wrote most of the code. More in [How AI was used](docs/ai_assistance.md). |

[Run it](#quick-start) · [How the systems fit together](#the-pieces-in-one-picture) · [Results](#8-how-it-ended) · [Limitations](#11-limitations) · [Technical documentation](docs/README.md)

## Quick start

You need [uv](https://docs.astral.sh/uv/) on macOS or Linux. A GPU isn’t needed.

```bash
git clone https://github.com/horim73/saving-forest.git
cd saving-forest
uv sync --locked                         # install the Python packages
uv run python scripts/build_physics.py   # compute the forest, about a minute
uv run python scripts/run_mission.py     # run the whole mission with physics
```

The mission takes about 12 minutes on an Apple M5 laptop. [Running it](docs/running.md) explains shorter runs, the output files, the tests and how to play a run back.

## The mission

Our robot leaves the cabin, looks around for cans, picks them up one by one and drops them into the bin on its back. It brings home four cans, heads back out for the other three and empties the bin again.

![The robot picks up its first can](docs/images/grasp.webp)

*The first pickup. The motion comes from the physics simulation and is played back here in the detailed forest. The whole mission covers about eighteen minutes of simulated time.*

## The pieces, in one picture

Let’s say our robot sees a can right next to a tree. Where should it stand so it can reach the can without walking into the tree? And once it picks it up, should it look for another one or head back to the cabin?

Those are the kinds of questions I had to answer to get the whole thing working. Here’s how the seven pieces fit together.

![The seven parts of the project and how they hand work to each other](docs/images/pieces.jpg)

![The simulated forest, with a trail between birch and beech trees](docs/images/forest_render.jpg)

## 1. Building the forest

At first, I thought the more realistic I made the forest look, the better our robot would do in a real one. Then I started thinking about what would happen if the ground were a little more slippery, a can were heavier or the camera were slightly off. I’d want to vary those things and test them before making any claims about a real robot. (Randomizing how the forest looks is something I still want to study, too.)

I still wanted a good looking forest, though. I love forests, so why not? I also wanted to learn how to go from making individual trees to building a whole place our robot could walk through.

![The plan of the forest seen from above: trails, cabin and the eight litter zones](docs/images/world_plan.jpg)

Python lays out the hills, trails, cabin, trees, rocks, logs and cans. Blender uses that plan to build the forest you see. MuJoCo, the physics simulator, uses the same plan to put solid ground under the robot’s feet and obstacles in its way.

![The finished forest from above, with the cabin in the middle](docs/images/forest_aerial.jpg)

## 2. Making it physical

I wanted to understand what happened when the robot actually touched things. What if our robot barely caught the edge of a can? Would it still be able to lift it? Would the can slip out halfway to the bin?

![The same spot in Blender on the left and in MuJoCo on the right](docs/images/looks_vs_physics.jpg)

*The same spot in Blender and MuJoCo. A tree can look pretty simple and still get in the way.*

MuJoCo calculates how the robot and the can move as the gripper closes. Nothing glues the can to the gripper. The can has weight, and friction affects whether the fingers can hold on to it. If it slips, it can fall.

![The gripper closing on a can](docs/images/grip_closeup.jpg)

### How a replay works

During a mission, the simulation saves the motion of the robot and the cans in a file called `motion.npz`. [`scripts/replay_mission.py`](scripts/replay_mission.py) plays it back in MuJoCo’s viewer, so I can move the camera around and watch the same pickup from another angle without running the whole mission again.

The pictures of the robot in the detailed forest were made the same way, from recorded motion. I used a browser viewer for them that isn’t part of this repository yet.

## 3. The robot

At first, I wanted to use a humanoid. Then I pictured trying to get it to walk up and down an uneven trail, bend down, pick up a can and get back up again. A dog-like robot with an arm made more sense to me.

![The robot with its parts labelled: arm, gripper, depth cameras, bin and legs](docs/images/robot_sheet.jpg)

I used the robot model and trained walking controller from [BinWalker](https://github.com/iit-DLSLab/trash-collection-isaaclab), a project by the Dynamic Legged Systems lab at the Italian Institute of Technology. The Unitree AlienGo carries a six-joint Unitree Z1 arm, a gripper and a bin. For this project the bin got a hinge and a motor, so it can tip and empty itself. Two simulated depth cameras sit at the front.

The bin rides on its back, since walking all the way back to the cabin every time you picked up one can sounded horrible for our robot.

![The robot from three sides](docs/images/robot_views.jpg)

## 4. How does the robot find a can?

One thing that confused me was seeing a can right in front of our robot and watching it refuse to pick it up. In some runs, the robot had marked the center of the can a few millimeters too low on its map. The gripper would have hit the can as it opened, so the robot stopped before trying the grasp.

![How a depth image becomes a can on the map, in five steps](docs/images/seeing_steps.jpg)

MuJoCo gives our robot its own position. Its can map comes from depth images, though later checks also use the cans’ true positions from the simulator. Its depth camera measures how far away each visible surface is. The code turns those measurements into points in 3D, removes the ground and groups the remaining points.

If a group looks like a cylinder the size of a can, the robot estimates where the center is and which way the can is lying. It saves that on its map and takes another look before reaching.

## 5. Walking and finding the way

Two neural networks move the legs, and they take turns:

- **BinWalker’s original controller** runs whenever our robot stands, turns on the spot or creeps into position. Every pickup was worked out on the way this controller stands.
- **A second controller**, described in the development records as further training from BinWalker’s, runs when our robot walks faster. It takes over when the commanded speed reaches 0.30 m/s and gives back once the speed has stayed below 0.27 m/s for 0.3 seconds. The commanded cruising speed on flat ground is 0.75 m/s when the bin is empty. This is a target, not a measured speed limit. [Walking](docs/walking.md) separates the runtime settings from the reported training history.

The rest was figuring out where to send our robot, how fast it should walk with cans on its back and, surprisingly, where it should stop.

Getting as close as possible to a can sounds like a good idea until it’s underneath the robot. The arm is mounted up front, so the robot needs to stop a little short, face the can and leave the gripper enough room to open.

![The planned route and the path the robot walked, drawn on its map](docs/images/walking_route.jpg)

*The dashed line shows the plan. The solid green line shows where the robot actually walked.*

The simulator supplies a map of the ground, the trees and everything else that is solid; the robot does not build this map from its cameras. It blocks obstacles and steep ground on that map and leaves some room around them. It plans a route through the remaining space, follows it one point at a time and turns to line up with the can. The two networks take care of moving the legs.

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

Say our robot already has three cans on its back. There’s room for one more, but the next can is all the way across the forest. Is it even worth walking over there? This kind of question actually excited me the most when working on this project. At first, I thought it would make sense to always fill up the bin before returning home. However, what if there are three more cans near that fourth can? Our robot would have to walk all the way across the forest, pick up one can, return home, and walk all the way back to the same area again. Wouldn't it make more sense to empty the bin first and collect all four cans in a single trip?

This made me realize that even something as simple as picking up trash becomes an interesting optimization problem when you start accounting for distance, energy, carrying capacity, and the risk of failure. When I searched for it, I found that it is close to a well-known problem called the **Capacitated Vehicle Routing Problem (CVRP)**.

Our robot does not solve that problem. It follows a rule of thumb: with cans on its back, anything more than 30 m away waits for the next trip. That limits long detours while carrying cans, but it only looks at the next step. It can miss a better plan for the whole mission.

For our robot’s high-level decision-making policy, I decided to use Graph-as-Policy (GaP), developed at UC Berkeley. One of the main reasons I chose this approach was that I wanted to understand exactly why our robot made certain decisions. For example, if our robot decided to return home with three cans despite having room for another one, I wanted to be able to trace back its reasoning and determine whether that decision actually made sense.

With GaP, I was able to represent the robot’s decision-making process as a graph, where each node represents a task and each arrow determines what happens next based on the outcome of that task.

GaP is the framework: it defines what a graph looks like and runs it. The graph itself, its rules and the tools it calls were written for this project and live in [`deciding/`](deciding/). GaP can also let a language model generate graphs. That isn’t used here, and no language model runs during a mission.

![The decision graph and its rules in order](docs/images/decisions.png)

### The order matters

- If the bin has four cans, go home and empty it.
- Pick the nearest can on gentle ground first. Then consider cans on a slight slope. If the robot is already carrying cans, a long detour can wait.
- If there’s a place the robot hasn’t visited that would let it see new ground, go take a look.
- If only steep spots are left, try the gentlest one with an empty bin.
- When there’s nothing else it can reach, go home, unload anything left and finish.

The rules stay fixed throughout the run. The graph picks the next task and never moves a joint. The walking, grasping and unloading code handles the movement and checks whether it’s safe to continue. A safety stop ends the mission. The graph can’t override it.

The project also explored reinforcement learning for this step. In fast tests without physics, it didn’t beat a planner that looks ahead, so the mission uses fixed rules. [Deciding](docs/deciding.md) has more on that.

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

Both runs use the same forest with the cans in the same places, so the second one shows that the code here does what the first run did. Two runs don’t show how often it works.

## 9. See it yourself

Run the mission with the commands under [Quick start](#quick-start). It writes a folder with every decision and the reason for it (`decisions.jsonl`), a summary and the recorded motion. Replace `your-run-folder` below with the folder printed at the end of the run, then play it back:

```bash
uv run python scripts/replay_mission.py runs/your-run-folder     # Linux
uv run mjpython scripts/replay_mission.py runs/your-run-folder   # macOS
```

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

Saving Forest was my first simulation-based robotics project, and my main purpose was to learn and familiarize myself with the different components of robotics. Everything in this project happened in simulation, so I cannot guarantee how well our robot would perform in a real-world environment.

Although I am personally more interested in the software side of robotics, particularly agentic robotics, reinforcement learning, robot learning, motion planning, and autonomous decision-making, I really want to work with actual hardware in my future projects and explore both Sim-to-Real and Real-to-Sim-to-Real approaches.

**Grasping and manipulation efficiency**

One thing you might have noticed is how long it takes our robot to pick up a single can: more than a minute. The manipulation code uses inverse kinematics, feedback control, and a programmed sequence of movements.

Much of that time goes into carrying the can to the bin on the robot’s back. The current controller limits slip during that movement; simply speeding it up can make the grasp fail.

I am still curious about how much further I could improve this process through better trajectory planning, controller design, or even learning-based manipulation. I would also like to study how other researchers have approached similar problems and achieved faster and more reliable grasping.

**Partial autonomy**

Although our robot can independently search for cans, decide which ones to collect, plan its route, and return home, there are still some aspects of its autonomy that rely on information provided by the simulator.

For example, MuJoCo provides our robot with its exact position and orientation, which simplifies navigation considerably. In a real forest, the robot would have to estimate its own position using sensor measurements while accounting for uncertainty and accumulated errors. This is a separate robotics problem known as localization.

The robot also starts with a finished map of the ground and the trees, its depth images have no noise, and some safety checks read the true position of a can. [Limits](docs/limits.md) lists everything our robot is given.

**Generalizability**

Lastly, this page shows one successful mission in one simulated forest. While our robot successfully collected all seven cans in this particular mission, this alone does not guarantee the same performance across different environments, terrain conditions, and litter distributions. This mission was selected because it was fast, complete and had no safety stops. In other runs the robot stopped at a safety check or brought home fewer cans.

---

## 12. How AI was used

I directed this project: I chose what to build, decided which experiments to run and judged the results. AI coding assistants, mainly Claude, wrote most of the code and ran most of the experiments under my direction. No AI language model runs inside the robot. [How AI was used](docs/ai_assistance.md) says who did what.

## 13. Thanks and credits

I’m especially grateful to the Dynamic Legged Systems lab at the Italian Institute of Technology for sharing BinWalker. Being able to start with a robot that could already walk meant I could spend my time figuring out how to get it to clean up the forest.

- [BinWalker](https://github.com/iit-DLSLab/trash-collection-isaaclab) provided the robot model, the bin and the walking controller that both of our robot’s controllers come from. The AlienGo and the Z1 arm were designed by [Unitree Robotics](https://www.unitree.com/). See Giulio Turrisi and coauthors, [BinWalker: Development and Field Evaluation of a Quadruped Manipulator Platform for Sustainable Litter Collection](https://doi.org/10.1109/AIM65483.2026.11658311), AIM 2026.
- [Graph-as-Policy](https://github.com/graph-robots/graph-as-policy) from UC Berkeley runs the decision graph. See Kaiyuan Chen and coauthors, [GaP: A Graph-as-Policy Multi-Agent Self-Learning Harness for Variational Automation (VA) Tasks](https://arxiv.org/abs/2607.05369), CoRL 2026.
- I used [MuJoCo](https://mujoco.org/) for physics, [Blender](https://www.blender.org/) to build the visual forest and [Three.js](https://threejs.org/) to play recorded motion back for the pictures.
- Thanks to the artists who shared the tree and texture assets under CC0. Their credits are in [`forest/assets/LICENSES.md`](forest/assets/LICENSES.md).

## License

The code of this project is under the [MIT License](LICENSE). The writing and images are under [CC BY 4.0](LICENSE-docs). Third-party code, models and assets keep their own licenses. See [`THIRD_PARTY.md`](THIRD_PARTY.md) for details.

If you use this project, [`CITATION.cff`](CITATION.cff) has the citation. Please cite BinWalker too if you use the robot.
