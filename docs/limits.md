# Limits

## What the results show

**One selected mission.** The pictures show a run chosen because it was fast, complete and had no safety stops. Other development runs stopped at a safety check, lost a can or brought home fewer cans. This version has no completed statistical evaluation, so there is no success rate to report.

**Simulation only.** Nothing here was tested on a real robot. The contacts, friction, motors and cameras are modeled. The two runs do not tell us what would happen with different friction, motor behavior or camera noise.

**One rerun from this repository.** The code was reorganized after the first run. From a fresh copy, on another kind of processor, the robot delivered the same seven cans in the same order. It needed a second try for one can and took 42 seconds longer ([the comparison](running.md#the-same-mission-again)).

**One kind of litter.** All cans have the same dimensions, weigh 13 g, are uncrushed and start on their sides. The detector fits that known can shape; it is not designed to recognize other litter.

**One robot, one forest.** The settings were tuned for this robot in this forest. The mission takes place in one of its eight litter zones.

**Vegetation is visual only.** Grass, ferns and leaves appear in Blender, but are absent from the physics model and the robot’s simulated camera images.

## What the simulator gives the robot

The robot receives the following information directly from the simulation, without sensor noise. On hardware, each input would need to come from a measurement, an estimate or a supplied map.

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

The can map and initial grasp target come from depth estimates. Later steps also use the simulator’s true values: they help decide whether the robot is close enough to grasp, whether the can is slipping, where it can fit in the bin and whether it reached the box. Finding cans with cameras is only part of the mission.

## What the checks do not cover

**A safety stop ends the run.** The robot has no way to recover from one by itself.

**Unloading has fewer checks than walking and grasping.** While the bin tips, the checks cover only trunk tilt, trunk height and time.

**The arm may touch itself.** Contacts between two parts of the arm are not counted.

**Real-time limits can end a mission.** A mission ends early if it takes longer than 99 minutes of real time. On a very slow computer that can happen before all cans are home.

## What is not in this repository

**The training of the faster walking network.** The weights are included, but the training program is not. [Walking](walking.md) explains what the records say about training and what remains unverified.

**The viewer behind the pictures.** The pictures of the robot in the detailed forest were made with a browser viewer that is not included. `scripts/replay_mission.py` plays a mission back in MuJoCo's viewer.

**The recorded runs from the development.** Only the settings and the can layout of the mission in the pictures are here.
