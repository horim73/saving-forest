# Walking

![The planned route and the walked path](images/walking_route.jpg)

## The map and the route

[`walking/forest_map.py`](../walking/forest_map.py) provides the ground and obstacle map, including the unloading station. This map is supplied to the robot; can locations come from its depth cameras.

[`walking/route_planner.py`](../walking/route_planner.py) overlays a 25 cm grid, blocks cells that are too steep or too close to obstacles, and uses A* to find the lowest-cost route. Flat ground and trails have lower costs, so the planner favors them.

## Two gaits

Two neural networks take turns controlling the legs. The active network sets target angles for the twelve leg joints 50 times per second. A PD controller uses those targets to compute motor torques 500 times per second.

- **BinWalker's original policy** runs whenever the robot stands, turns on the spot or creeps. The grasps were developed for the posture this policy holds.
- **A second network** handles faster travel. Its weights are in `walking/models/tuned_gait.npz`.

[`walking/gait_switch.py`](../walking/gait_switch.py) chooses between them by the commanded speed. The tuned one takes over at 0.30 m/s. The original one comes back after the speed has been below 0.27 m/s for 0.3 seconds. Between those thresholds, the current network stays active. That prevents repeated switching when the command hovers near a threshold.

| Situation | Commanded speed |
|---|---|
| Empty, on flat ground | 0.75 m/s |
| With cans on board | 0.60 m/s |
| Trunk tilt rises from 4° to 7° | decreases toward 0.36 m/s |
| Last stretch to a can | 0.25 m/s and slower |

### What is known about the faster controller

The code to run the faster controller is included, along with its weights in `walking/models/tuned_gait.npz`. Development records describe PPO training in MuJoCo starting from BinWalker's policy, with rewards for tracking velocity, keeping the trunk level and limiting foot penetration. The previous audit reports that the shipped actor weights match the final training checkpoint.

Matching the final weights does not tell us how each training stage was run. The training program and logs are not included, so this repository cannot establish the full sequence, the training budget or the reported posture changes. Those details remain based on the development records; the training cannot be reproduced here.

The switch in the current code is clear: faster travel uses the second network; standing and the final approach use the original network on which the grasps were developed.

## Between the plan and the legs

Before sending commands to the legs, [`walking/controller.py`](../walking/controller.py) limits speed when the trunk tilts, chooses the gait and brakes before a turn on the spot.

A command can drop to zero within a fiftieth of a second, but the robot still has momentum. During development, abrupt stops at corners could drive a foot into the ground. Braking gives it time to slow down before turning.

## The last meter

Before [`walking/approach.py`](../walking/approach.py) walks up to a can, [`grasping/reach_check.py`](../grasping/reach_check.py) plans the complete grasp from the proposed stopping place. It also checks nearby poses: a little turned, a little too far away, or leaning with the ground. If the arm cannot complete the grasp in those checks, the robot does not choose that stopping place.

[`walking/return_home.py`](../walking/return_home.py) handles the approach to the station. The robot has to stop within a few centimeters of the planned position to tip the cans into the box.

## When to stop

At every simulation step, [`walking/safety.py`](../walking/safety.py) checks tilt, speed, motor saturation, non-foot contacts and penetration depth. Some limits allow brief contact, such as ten steps for a leg brushing the ground. Crossing a limit ends the mission.

## Where mission time goes

Cruising speed is only one part of mission time. The robot also stops, turns, scans and transfers cans to its bin. Timing each phase across repeated runs would help show where the robot spends its time and which changes are worth trying.
