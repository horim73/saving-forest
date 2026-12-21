# Grasping

![Six steps of a pickup](images/grasp_steps.jpg)

## Pick up

1. **Look again.** The can may be a few millimeters from where the map says it is.
2. **Plan** ([`plan.py`](../grasping/plan.py)). The approach follows three points on a line toward the can. Inverse kinematics gives the arm’s joint angles at those points, and the paths between them are checked for collisions with the ground, the robot and the can ([`path_checker.py`](../grasping/path_checker.py)). Each motion is checked at the estimated can pose and at eight poses representing errors in that estimate.
3. **Go down and creep.** The last few millimeters are slow, at about 1 mm per second, until the fixed pad touches the can.
4. **Close and hold** ([`touch.py`](../grasping/touch.py)). Both pads must maintain contact force for a tenth of a second.
5. **Lift.** If the can starts to creep between the pads, the grip gets a little stronger.
6. **Store** ([`place.py`](../grasping/place.py)). Choose a free place in the bin, carry the can there, let go, bring the arm back.

A grasp takes about 65 seconds in the demonstrated sequence. Most of that time goes into carrying the can to the bin.

## Say no early

A refused grasp and a safety stop lead to different outcomes. If a check rejects a motion before it happens, the arm can put the can down or retreat ([`put_down.py`](../grasping/put_down.py)), and the robot can step a little closer and try again. If a safety limit is crossed during motion, the mission ends.

## Unload

[`unload.py`](../grasping/unload.py) checks that the robot is at the station, tips the bin, waits, closes it and checks where the cans landed. A can counts as delivered only if it lies still inside the blue box.

![The bin tips over the blue box](images/bin_tip.jpg)

## Slip and grip placement

What happens if the robot only catches the edge of a can? Even with more gripping force, the can might still slip out. Before carrying it, the controller checks how far the can sits between the pads.

The wrist’s orientation also matters while the arm moves toward the bin. The carry path limits motion where slipping is a concern. A faster transfer would need testing with the same slip checks in place.
