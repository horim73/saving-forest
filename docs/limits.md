# Limits

**It is one mission.** The film shows one run, picked because it was fast, complete and had no recoveries. In other runs the robot stopped on a safety check, lost a can or brought home fewer cans. I did not finish a statistical evaluation, so there is no success rate here.

**It is a simulation.** Nothing here was tested on a real robot.

**The robot is given its position.** It also has a map of the ground and the trees, and knows where the station is. It finds the cans itself.

**Plants are only visible.** Grass, ferns and leaves exist in Blender, not in the physics, and the robot's simulated cameras don't see them.

**The cans are all alike.** One size, one weight, not crushed, lying on their side.

**A safety stop ends the run.** The robot has no way to recover from one by itself.

**The code was reorganized for this repository.** The film was made with an earlier arrangement of the same code. I checked that both make the same decisions at the same times in a dry run, without physics. I did not run the physics again after the reorganization.
