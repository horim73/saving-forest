# Grasping

![Six steps of a pickup](images/grasp_steps.jpg)

## Pick up

1. **Look again.** The can may be a few millimeters from where the map says it is.
2. **Plan** ([`plan.py`](../grasping/plan.py)). Three points on a line lead to the can. Inverse kinematics gives the joint angles, and the way between is checked against the ground, the robot and the can ([`path_checker.py`](../grasping/path_checker.py)). Every motion is checked for the estimate itself and for eight cases where the estimate is wrong.
3. **Go down and creep.** The last few millimeters are slow, at about 1 mm per second, until the fixed pad touches the can.
4. **Close and hold** ([`touch.py`](../grasping/touch.py)). Both pads have to press for a tenth of a second.
5. **Lift.** If the can starts to creep between the pads, the grip gets a little stronger.
6. **Store** ([`place.py`](../grasping/place.py)). Choose a free place in the bin, carry the can there, let go, bring the arm back.

One grasp takes about 65 seconds. Most of that is carrying the can to the bin.

## Say no early

There is a difference between *no* and *stop*. If a check says no before anything has gone wrong, the arm puts the can down or goes back ([`put_down.py`](../grasping/put_down.py)), and the robot steps a little closer and tries again. If a limit is crossed while something moves, the mission ends.

## Unload

[`unload.py`](../grasping/unload.py) checks that the robot stands at the station, tips the bin, waits, closes it and then looks where the cans ended up. A can counts as delivered only if it lies still inside the blue box.

![The bin tips over the blue box](images/bin_tip.jpg)

## Slip and grip placement

The carry path accounts for wrist orientation and limits motion where slip is a concern. Faster transfer needs testing with the same slip checks active.

The depth of the can between the pads matters as well as grip force. The controller checks seating before carrying; increasing force alone does not establish that a shallow grasp will hold.
