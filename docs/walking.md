# Walking

![The planned route and the walked path](images/walking_route.jpg)

## The map and the route

[`walking/forest_map.py`](../walking/forest_map.py) knows the ground, everything solid and the station. The robot doesn't build this map, it is given. Cans are never read from it. [`walking/route_planner.py`](../walking/route_planner.py) puts a 25 cm grid over it, blocks cells that are too close to something solid or too steep, and finds the cheapest path with A*. Flat ground and trails cost less.

## Two gaits

The legs are moved by two neural networks that take turns. The one in charge sets the target angles of the twelve leg joints 50 times per second, and a PD controller turns them into torques 500 times per second.

- **BinWalker's original policy** runs whenever the robot stands, turns on the spot or creeps. Every grasp was developed on the way that policy stands.
- **A version of it that I trained further** walks faster. Its weights are in `walking/models/tuned_gait.npz`.

[`walking/gait_switch.py`](../walking/gait_switch.py) chooses between them by the commanded speed. The tuned one takes over at 0.30 m/s. The original one comes back after the speed has been below 0.27 m/s for 0.3 seconds. In between, nothing changes, so the two don't flicker back and forth.

| Commanded speed | |
|---|---|
| Empty, on flat ground | 0.75 m/s |
| With cans on board | 0.60 m/s |
| Trunk tilts more than about 4° to 7° | goes down to 0.36 m/s |
| Last stretch to a can | 0.25 m/s and slower |

### How the tuned policy was trained

It started from BinWalker's weights and was trained with PPO in MuJoCo, on the same robot with the bin on its back. It was rewarded for following the commanded speed and turning rate with a level trunk, and for not pressing its feet deep into the ground. The commanded speed rose from 0.55 to 1.0 m/s during the training. It took 8.5 million steps of the policy in three rounds, about six hours on one processor core. The first two rounds walked fast enough but leaned by about 2°, which was too much on slopes, so the third round put more weight on a level trunk.

This policy stands about 13 mm taller than the original, and the arm then doesn't reach every can. That is the reason for the switch.

## Between the plan and the legs

Three filters sit between the plan and the legs ([`walking/controller.py`](../walking/controller.py)): slow down when the trunk tilts, choose the gait, and brake before turning on the spot. The last one exists because a steering law can ask a robot to stop within a fiftieth of a second, and a walking robot can't. It kept its momentum and drove a foot into the ground at the corner.

## The last meter

[`walking/approach.py`](../walking/approach.py) walks up to a can. Before that, [`grasping/reach_check.py`](../grasping/reach_check.py) plans the complete grasp from the place where the robot would stand, and again for the places where it really ends up: a little turned, a little too far away, leaning with the ground. If the arm could not do it, the robot doesn't walk there.

[`walking/return_home.py`](../walking/return_home.py) does the same for the station. It has to stop within a few centimeters, or the cans miss the box.

## When to stop

[`walking/safety.py`](../walking/safety.py) looks at every simulation step: tilt, speed, motors at their limit, contacts with anything but the feet, how deep a contact is. Some limits allow a short moment, such as ten steps for a leg that brushes the ground. When a limit is crossed, the mission ends.

## What I learned

The robot was never slow because its legs were slow. It lost time stopping, turning and looking. Planning fewer stops saved more than walking faster.
