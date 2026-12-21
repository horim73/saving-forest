# Limits

## What the results show

**It is one mission.** The pictures show one run, picked because it was fast, complete and had no problems. In other runs the robot stopped at a safety check, lost a can or brought home fewer cans. There is no completed statistical evaluation of this version, so there is no success rate here.

**It is a simulation.** Nothing here was tested on a real robot. Contacts, friction, motors and cameras are models, and these two runs do not measure sensitivity to those assumptions.

**It has been run again once from this repository.** The code was reorganized after the first run. From a fresh copy, on another kind of processor, the robot delivered the same seven cans in the same order. It needed a second try for one can and took 42 seconds longer ([the comparison](running.md#the-same-mission-again)).

**The cans are all alike.** One size, one weight (13 g), not crushed, lying on their side. The detector knows the size of a can and would not recognize other litter.

**One robot, one forest.** The settings were tuned for this robot in this forest. The mission takes place in one of its eight litter zones.

## What the simulator gives the robot

Some things come straight from the simulator, exact and without noise. A real robot would have to measure or estimate each of them.

| What | Used for |
|---|---|
| Position, heading and speed of the robot | walking, planning, placing sightings on the map |
| The map: ground, trees, rocks, logs, cabin, the litter zones and the box | planning routes and choosing places to look from |
| Depth images without noise | finding cans |
| Exact joint angles and velocities | controller feedback, arm planning and removing the robot's own body from the depth images |
| Contact geometry, penetration depths and actuator forces | collision and safety checks |
| The force of every contact | closing the gripper, noticing the ground, the safety checks |
| The true position of the can in the gripper | noticing that it slips or has not left the ground |
| The true positions of the cans in the bin | choosing a free place for the next one |
| The true position of the can the robot walked to | judging whether the robot stands close enough to start the grasp |
| The true positions of the cans after unloading | counting what was delivered |

The can map and initial grasp target come from depth estimates. Simulator truth still affects whether an approach is accepted, how the grasp is monitored, where a can is stored and whether delivery counts. Camera-based detection therefore does not make the whole mission independent of ground truth.

## What the checks do not cover

**A safety stop ends the run.** The robot has no way to recover from one by itself.

**Unloading has fewer checks than walking and grasping.** While the bin tips, only the tilt and height of the trunk and the time are watched.

**The arm may touch itself.** Contacts between two parts of the arm are not counted.

**There are time limits on the clock.** A mission ends early if it takes longer than 99 minutes of real time. On a very slow computer that can happen before all cans are home.

## What is not in this repository

**The training of the faster walking network.** Its weights are here and [Walking](walking.md) explains the reported provenance and what remains unverified, but the training program is not included.

**The viewer behind the pictures.** The pictures of the robot in the detailed forest were made with a browser viewer that is not included. `scripts/replay_mission.py` plays a mission back in MuJoCo's viewer.

**The recorded runs from the development.** Only the settings and the can layout of the mission in the pictures are here.

**Plants are only visible.** Grass, ferns and leaves exist in Blender, not in the physics, and the robot's simulated cameras don't see them.
