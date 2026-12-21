# Walking

![The planned route and the walked path](images/walking_route.jpg)

## The map and the route

[`walking/forest_map.py`](../walking/forest_map.py) knows the ground, everything solid and the station. The robot doesn't build this map, it is given. Cans are never read from it. [`walking/route_planner.py`](../walking/route_planner.py) puts a 25 cm grid over it, blocks cells that are too close to something solid or too steep, and finds the cheapest path with A*. Flat ground and trails cost less.

## Two gaits

The legs are moved by two neural networks that take turns. The one in charge sets the target angles of the twelve leg joints 50 times per second, and a PD controller turns them into torques 500 times per second.

- **BinWalker's original policy** runs whenever the robot stands, turns on the spot or creeps. Every grasp was developed on the way that policy stands.
- **A second network** handles faster travel. Its weights are in `walking/models/tuned_gait.npz`.

[`walking/gait_switch.py`](../walking/gait_switch.py) chooses between them by the commanded speed. The tuned one takes over at 0.30 m/s. The original one comes back after the speed has been below 0.27 m/s for 0.3 seconds. In between, nothing changes, so the two don't flicker back and forth.

| Commanded speed | |
|---|---|
| Empty, on flat ground | 0.75 m/s |
| With cans on board | 0.60 m/s |
| Trunk tilts more than about 4° to 7° | goes down to 0.36 m/s |
| Last stretch to a can | 0.25 m/s and slower |

### What is known about the faster controller

The repository contains the inference code and weights in `walking/models/tuned_gait.npz`. Development records describe PPO training in MuJoCo starting from BinWalker's policy, with rewards for tracking velocity, keeping the trunk level and limiting foot penetration. The previous audit reports that the shipped actor weights match the final training checkpoint.

That checkpoint match does not independently establish the complete training history. The training program and logs are not included here, so the initialization chain, training budget and reported posture changes cannot be reproduced from this repository. Treat those as reported provenance, not a verified training recipe.

The runtime choice is explicit: faster travel uses the second network, while standing and the final approach use the original network on which the grasps were developed.

## Between the plan and the legs

Three filters sit between the plan and the legs ([`walking/controller.py`](../walking/controller.py)): slow down when the trunk tilts, choose the gait, and brake before turning on the spot. The last one exists because a steering law can ask a robot to stop within a fiftieth of a second, and a walking robot can't. It kept its momentum and drove a foot into the ground at the corner.

## The last meter

[`walking/approach.py`](../walking/approach.py) walks up to a can. Before that, [`grasping/reach_check.py`](../grasping/reach_check.py) plans the complete grasp from the place where the robot would stand, and again for the places where it really ends up: a little turned, a little too far away, leaning with the ground. If the arm could not do it, the robot doesn't walk there.

[`walking/return_home.py`](../walking/return_home.py) does the same for the station. It has to stop within a few centimeters, or the cans miss the box.

## When to stop

[`walking/safety.py`](../walking/safety.py) looks at every simulation step: tilt, speed, motors at their limit, contacts with anything but the feet, how deep a contact is. Some limits allow a short moment, such as ten steps for a leg that brushes the ground. When a limit is crossed, the mission ends.

## Where mission time goes

Cruising speed is only one part of mission time. The robot also stops, turns, scans and transfers cans to its bin. Comparing those phases across repeated runs would help establish which change saves the most time.
