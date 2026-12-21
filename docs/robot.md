# Robot

![The robot with its parts labelled](images/robot_sheet.jpg)

The robot model comes from [BinWalker](https://github.com/iit-DLSLab/trash-collection-isaaclab), developed by the Dynamic Legged Systems lab at the Italian Institute of Technology: a Unitree AlienGo with a Unitree Z1 arm, a gripper and a bin. The hinge and motor that tip the bin were added for Saving Forest.

The files from BinWalker and their license are in [`robot/third_party/binwalker/`](../robot/third_party/binwalker/). That folder also lists the changes made for this project.

| File | What it does |
|---|---|
| `robot/models/robot_with_bin.xml` | the robot as MuJoCo sees it: 20 motors (12 legs, 6 arm, 1 gripper, 1 bin) |
| `robot/build_scene.py` | puts the robot, the blue box and the cans into the forest |
| `robot/binwalker_policy.py` | runs BinWalker's walking policy: 50 commands per second to the legs |
| `robot/state.py`, `robot/bin.py` | read positions out of the simulation, test whether a can is in the bin |
| `robot/settings.py`, `robot/paths.py` | the settings file and the names of all files |

## What the robot knows, and what it is given

It finds cans with its depth cameras. The simulator supplies the robot’s position and heading, the ground and obstacle map, and the box’s location at the cabin. Some grasp checks also read exact values from the simulator. A physical robot would have to measure or estimate those values. [Limits](limits.md) has the full list.

## The bin

The robot carries at most four cans. Before releasing one, it chooses a position from a precomputed table and checks that there is room among the cans already inside ([Grasping](grasping.md)). The can falls the last bit, so it may land on top of another can rather than exactly where it was released. At the cabin, the robot stops beside the blue box and tips the bin over its edge.
