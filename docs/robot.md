# Robot

![The robot with its parts labelled](images/robot_sheet.jpg)

The robot is [BinWalker](https://github.com/iit-DLSLab/trash-collection-isaaclab), developed by the Dynamic Legged Systems lab at the Italian Institute of Technology: a Unitree AlienGo with a Unitree Z1 arm, a gripper and a bin. The hinge and motor that tip the bin were added for Saving Forest. The files from BinWalker and their license are in [`robot/third_party/binwalker/`](../robot/third_party/binwalker/). That folder also lists the changes made for this project.

| File | What it does |
|---|---|
| `robot/models/robot_with_bin.xml` | the robot as MuJoCo sees it: 20 motors (12 legs, 6 arm, 1 gripper, 1 bin) |
| `robot/build_scene.py` | puts the robot, the blue box and the cans into the forest |
| `robot/binwalker_policy.py` | runs BinWalker's walking policy: 50 commands per second to the legs |
| `robot/state.py`, `robot/bin.py` | read positions out of the simulation, test whether a can is in the bin |
| `robot/settings.py`, `robot/paths.py` | the settings file and the names of all files |

## What the robot knows, and what it is given

It finds the cans with its own depth cameras. Its own position and heading, a map of the ground and everything solid, and the place of the box at the cabin are given to it. Some checks during a grasp also read exact values from the simulator. A physical robot would need sensors and estimation methods for these inputs. [Limits](limits.md) has the full list.

## The bin

The robot carries at most four cans. Where it lets go of a can comes from a table that was computed beforehand, and the place is checked again before every use with the cans that are already inside ([Grasping](grasping.md)). A can falls the last bit and may end up on top of the others. At the cabin the robot stops next to the blue box and the bin tips over its edge.
