# Walking

![The planned route and the walked path](images/walking_route.jpg)

## The map and the route

[`walking/forest_map.py`](../walking/forest_map.py) knows the ground, everything solid and the station. Cans are never read from it. [`walking/route_planner.py`](../walking/route_planner.py) puts a 25 cm grid over it, blocks cells that are too close to something solid or too steep, and finds the cheapest path with A*. Flat ground and trails cost less.

## Two gaits

The legs are moved by neural networks, one step command 50 times per second.

- **BinWalker's own policy** runs whenever the robot stands, turns on the spot or creeps. Every grasp was developed on the way that policy stands.
- **A version of it that I trained further** takes over above 0.3 m/s ([`walking/gait_switch.py`](../walking/gait_switch.py)). It walks faster. The file `walking/models/tuned_gait.npz` holds its weights.

Three filters sit between the plan and the legs ([`walking/controller.py`](../walking/controller.py)): slow down when the trunk tilts, choose the gait, and brake before turning on the spot. The last one exists because a steering law can ask a robot to stop within a fiftieth of a second, and a walking robot can't. It kept its momentum and drove a foot into the ground at the corner.

## The last meter

[`walking/approach.py`](../walking/approach.py) walks up to a can. Before that, [`grasping/reach_check.py`](../grasping/reach_check.py) plans the complete grasp from the place where the robot would stand, and again for the places where it really ends up: a little turned, a little too far away, leaning with the ground. If the arm could not do it, the robot doesn't walk there.

[`walking/return_home.py`](../walking/return_home.py) does the same for the station. It has to stop within a few centimeters, or the cans miss the box.

## When to stop

[`walking/safety.py`](../walking/safety.py) looks at every simulation step: tilt, speed, motors at their limit, contacts with anything but the feet, how deep a contact is. One crossed limit ends the mission.

## What I learned

The robot was never slow because its legs were slow. It lost time stopping, turning and looking. Planning fewer stops saved more than walking faster.
