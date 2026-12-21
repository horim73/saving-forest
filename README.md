# Saving Forest

I love forests, and after watching a news story about all the trash people leave behind, I thought, what if I made a robot that could clean it up? Saving Forest is my attempt at that in simulation, with a four-legged robot, an arm and a bin on its back.

![The robot in the forest after delivering seven of seven cans](docs/images/poster.jpg)

## Watch it first

Watch our robot leave the cabin, look around for cans, pick them up one by one and drop them into the bin on its back. It brings home four cans, heads back out for the other three and empties the bin again.

![The robot picks up its first can](docs/images/grasp.webp)

*The first pickup. The film condenses about eighteen minutes of simulated time into two minutes.*

## The pieces, in one picture

Let’s say our robot sees a can right next to a tree. Where should it stand so it can reach the can without walking into the tree? And once it picks it up, should it look for another one or head back to the cabin?

Those are the kinds of questions I had to answer to get the whole thing working. Here’s how the seven pieces fit together.

![The seven parts of the project and how they hand work to each other](docs/images/pieces.jpg)

![The simulated forest, with a trail between birch and beech trees](docs/images/forest_render.jpg)

## 1. Building the forest

At first, I thought the more realistic I made the forest look, the better our robot would do in a real one. Then I started thinking about what would happen if the ground were a little more slippery, a can were heavier or the camera were slightly off. I’d want to vary those things and test them before making any claims about a real robot (But randomization of visual environment for sim-to-real is a further study topic for me)

I still wanted a good looking forest, though. I love forests, so why not? I also wanted to learn how to go from making individual trees to building a whole place our robot could walk through.

![The plan of the forest seen from above: trails, cabin and the eight litter zones](docs/images/world_plan.jpg)

I used Python to lay out the hills, trails, cabin, trees, rocks, logs and cans. Blender uses that plan to build the forest you see. MuJoCo, the physics simulator, uses the same plan to put solid ground under the robot’s feet and obstacles in its way.

![The finished forest from above, with the cabin in the middle](docs/images/forest_aerial.jpg)

## 2. Making it physical

I wanted the forest to look good, but I also really wanted to make sure that physics fidelity is accurate in our virtual environment. Some of the questions regarding physics were : know what would happen if our robot barely caught the edge of a can. Would it still be able to lift it? Would the can slip out halfway to the bin?

![The same spot in Blender on the left and in MuJoCo on the right](docs/images/looks_vs_physics.jpg)

*The same spot in Blender and MuJoCo. A tree can look pretty simple and still get in the way.*

MuJoCo calculates how the robot and the can move as the gripper closes. The can has weight, and friction affects whether the fingers can hold on to it. If it slips, it can fall.

![The gripper closing on a can](docs/images/grip_closeup.jpg)

### How the replay works

During the mission, the simulation saves the robot’s motion and the positions of objects in files called `trace.npz`. The 3D viewer uses Three.js to replay that motion in the detailed forest. That’s how I can move the camera around and watch the same pickup from another angle without running the whole mission again.

## 3. The robot

At first, I wanted to use a humanoid. Then I pictured trying to get it to walk up and down an uneven trail, bend down, pick up a can and get back up again. A dog-like robot with an arm made more sense to me.

![The robot with its parts labelled: arm, gripper, depth cameras, bin and legs](docs/images/robot_sheet.jpg)

I used the robot model and trained walking controller from [BinWalker](https://github.com/iit-DLSLab/trash-collection-isaaclab), a project by the Dynamic Legged Systems lab at the Italian Institute of Technology. The Unitree AlienGo carries a six-joint Unitree Z1 arm, a gripper, depth cameras and a bin that tips to empty itself.

I also put the bin on its back since trivially walking all the way back to the cabin every time you picked up one can sounded horrible for our robot.

![The robot from three sides](docs/images/robot_views.jpg)

## 4. How does the robot find a can?

One thing that confused me was seeing a can right in front of our robot and watching it refuse to pick it up. In some runs, the robot had marked the center of the can a few millimeters too low on its map. The gripper would have hit the can as it opened, so the robot stopped before trying the grasp.

![How a depth image becomes a can on the map, in five steps](docs/images/seeing_steps.jpg)

MuJoCo gives our robot its own position. It has to figure out where the cans are. Its depth camera measures how far away each visible surface is. The code turns those measurements into points in 3D, removes the ground and groups the remaining points.

If a group looks like a cylinder the size of a can, the robot estimates where the center is and which way the can is lying. It saves that on its map and takes another look before reaching.

## 5. Walking and finding the way

I kept BinWalker’s trained walking controller. My part was figuring out where to send our robot, how fast it should walk with cans on its back and, surprisingly, where it should stop.

Getting as close as possible to a can sounds like a good idea until it’s underneath the robot. The arm is mounted up front, so the robot needs to stop a little short, face the can and leave the gripper enough room to open.

![The planned route and the path the robot walked, drawn on its map](docs/images/walking_route.jpg)

*The dashed line shows the plan. The solid green line shows where the robot actually walked.*

The robot marks obstacles and steep ground on a map and leaves some room around them. It plans a route through the remaining space, follows it one point at a time and turns to line up with the can. The walking controller takes care of moving the legs.

## 6. Picking up a can and storing it

Try putting a can in your backpack while you’re still wearing it. That’s pretty much what I was asking our robot to do, sometimes on a slope.

| Component | Method | Purpose |
|---|---|---|
| Path planning | A* algorithm | Find a traversable route around obstacles |
| Locomotion | BinWalker's pretrained reinforcement learning policy | Coordinate the robot's four legs |
| Arm motion planning | Inverse Kinematics (IK) | Calculate joint angles needed to reach a target |
| Arm control | PD (Proportional-Derivative) control | Track desired joint positions using position and velocity feedback |
| Gripper control | Torque control with slip feedback | Adjust gripping strength to prevent cans from slipping |
| Manipulation | Programmed, sequential motion planning | Execute reaching, grasping, lifting, transferring and releasing |
| High-level decision-making | Graph-as-Policy (GaP) | Decide which task to execute next |

![Six steps of a pickup: reach, grip, lift, over the bin, let go, empty the bin](docs/images/grasp_steps.jpg)

Our robot looks at the can again, reaches down and closes the gripper around it. Once it has a hold, the arm lifts the can, swings it over the bin, lowers it inside and lets go. Then it pulls back so the robot can walk again.

The checks continue through the whole pickup. If the can slips or the arm pushes into the ground, the robot stops.

![The bin tips over the blue box at the cabin](docs/images/bin_tip.jpg)

*Back at the cabin, the bin tips over the blue box, empties and closes again.*

## 7. How does the robot decide what to do next?

Say our robot already has three cans on its back. There’s room for one more, but the next can is all the way across the forest. Is it even worth walking over there? This kind of question actually excited me the most when working on this project. At first, I thought it would make sense to always fill up the bin before returning home. However, what if there are three more cans near that fourth can? Our robot would have to walk all the way across the forest, pick up one can, return home, and walk all the way back to the same area again. Wouldn't it make more sense to empty the bin first and collect all four cans in a single trip?

This made me realize that even something as simple as picking up trash becomes an interesting optimization problem when you start accounting for distance, energy, carrying capacity, and the risk of failure. When I searched up theres similar thing addressed as : **Capacitated Vehicle Routing Problem (CVRP)**,

For our robot’s high-level decision-making policy, I decided to use Graph-as-Policy (GaP), developed at UC Berkeley. One of the main reasons I chose this approach was that I wanted to understand exactly why our robot made certain decisions. For example, if our robot decided to return home with three cans despite having room for another one, I wanted to be able to trace back its reasoning and determine whether that decision actually made sense.

With GaP, I was able to represent the robot’s decision-making process as a graph, where each node represents a task and each arrow determines what happens next based on the outcome of that task.

![The decision graph and its rules in order](docs/images/decisions.png)

### The order matters

- If the bin has four cans, go home and empty it.
- Pick the nearest can on gentle ground first. Then consider cans on a slight slope. If the robot is already carrying cans, a long detour can wait.
- If there’s a place the robot hasn’t visited that would let it see new ground, go take a look.
- If only steep spots are left, try the gentlest one with an empty bin.
- When there’s nothing else it can reach, go home, unload anything left and finish.

The rules stay fixed throughout the run. GaP picks the next task. The walking, grasping and unloading code handles the movement and checks whether it’s safe to continue. A safety stop ends the mission. The graph can’t override it.

## 8. How it ended

For me, the best part was watching our robot empty its bin and turn around to go get the rest. It brought home four cans on the first trip and three on the second. By the time it finished, all seven cans were in the box at the cabin and about eighteen minutes had passed in simulation.

## 9. See it yourself

Look for the two-minute film under **Releases** on GitHub. Keep an eye on the last trip. Even with room for one more can, our robot takes another look around, finds nothing new and heads home.

## 10. What’s in this repository

If you’re curious about why the robot went home with three cans, I’d start with [`deciding/`](deciding/). If you want to see how it got them into the bin, start with [`grasping/`](grasping/).

- [`forest/`](forest/) generates the layout and builds the Blender scene.
- [`physics/`](physics/) builds the MuJoCo forest and checks how it lines up with the layout.
- [`robot/`](robot/) puts the robot together in simulation. The BinWalker files and license are in [`robot/third_party/binwalker/`](robot/third_party/binwalker/).
- [`seeing/`](seeing/) finds cans in depth images and estimates where they are.
- [`walking/`](walking/) builds the map, plans routes and follows them.
- [`grasping/`](grasping/) controls the arm, gripper and bin and checks each movement.
- [`deciding/`](deciding/) contains the GaP graph and the rules for choosing the next task.
- [`docs/`](docs/) has a page for each part of the project and the images in this README.
- [`scripts/`](scripts/) contains the scripts for running the different parts. The checks are in [`tests/`](tests/).

## 11. Limitations

**Simulation to reality (Sim-to-Real)**

Saving Forest was my first simulation-based robotics project, and my main purpose was to learn and familiarize myself with the different components of robotics. Everything in this project happened in simulation, so I cannot guarantee how well our robot would perform in a real-world environment.

Although I am personally more interested in the software side of robotics, particularly agentic robotics, reinforcement learning, robot learning, motion planning, and autonomous decision-making, I really want to work with actual hardware in my future projects and explore both Sim-to-Real and Real-to-Sim-to-Real approaches.

**Grasping and manipulation efficiency**

One thing you might have noticed while watching the video is how long it takes our robot to pick up a single can. For manipulation, I primarily relied on inverse kinematics, feedback control, and a programmed sequence of movements.

Interestingly, one of the biggest bottlenecks was transferring the can from the ground to the bin on the robot’s back. When I experimented with faster movements, the can would sometimes slip beyond the acceptable threshold.

I am still curious about how much further I could improve this process through better trajectory planning, controller design, or even learning-based manipulation. I would also like to study how other researchers have approached similar problems and achieved faster and more reliable grasping.

**Partial autonomy**

Although our robot can independently search for cans, decide which ones to collect, plan its route, and return home, there are still some aspects of its autonomy that rely on information provided by the simulator.

For example, MuJoCo provides our robot with its exact position and orientation, which simplifies navigation considerably. In a real forest, the robot would have to estimate its own position using sensor measurements while accounting for uncertainty and accumulated errors. This is a separate robotics problem known as localization.

**Generalizability**

Lastly, the video demonstrates one successful mission in one simulated forest. While our robot successfully collected all seven cans in this particular mission, this alone does not guarantee the same performance across different environments, terrain conditions, and litter distributions.

---

## 12. Thanks and credits

I’m especially grateful to the Dynamic Legged Systems lab at the Italian Institute of Technology for sharing BinWalker. Being able to start with a robot that could already walk meant I could spend my time figuring out how to get it to clean up the forest.

- [BinWalker](https://github.com/iit-DLSLab/trash-collection-isaaclab) provided the robot model, bin and trained walking controller. See Giulio Turrisi and coauthors, [BinWalker: Development and Field Evaluation of a Quadruped Manipulator Platform for Sustainable Litter Collection](https://doi.org/10.1109/AIM65483.2026.11658311), AIM 2026.
- [Graph-as-Policy](https://github.com/graph-robots/graph-as-policy) from UC Berkeley runs the decision graph I wrote.
- I used [MuJoCo](https://mujoco.org/) for physics, [Blender](https://www.blender.org/) to build the visual forest and [Three.js](https://threejs.org/) for the browser replay.
- Thanks to the artists who shared the tree and texture assets under CC0. Their credits are in [`forest/assets/LICENSES.md`](forest/assets/LICENSES.md).
- The film uses “Coffee Time” (cute vlog music).

## License

My code is under the [MIT License](LICENSE). My writing, images and film are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party code, models, assets and music keep their own licenses. See [`THIRD_PARTY.md`](THIRD_PARTY.md) for details.
