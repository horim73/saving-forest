# Physics

![The same spot in Blender and MuJoCo](images/looks_vs_physics.jpg)

[`physics/world_model.py`](../physics/world_model.py) turns the layout into a MuJoCo scene:

- the ground is a height field, refined four times (5 cm cells) without changing its surface;
- trunks, low branches, logs and stumps are capsules, rocks are convex meshes, the cabin is made of boxes;
- a wall stands around the edge of the world.

`scripts/build_physics.py` runs every step that is needed for it. The same input gives the same file, byte for byte.

## One surface, three programs

A height field cell can be split into two triangles in two ways. MuJoCo splits from south-west to north-east. Python and Blender do the same here, so a height means the same thing in all three. `scripts/check_terrain_in_mujoco.py` measures the ground with rays and compares it with the layout.

## The can

A can weighs 13 g, with a radius of 33 mm and a length of 115 mm. The two flat pads on the fixed half of the gripper touch it with a softer contact than everything else, like rubber pads ([`robot/build_scene.py`](../robot/build_scene.py)).

## What I learned

**A contact can point the wrong way.** For a long time the robot stopped for no visible reason: the force between a can and the ground looked far too large, or a leg seemed to be deep inside a log. The cause was the accuracy setting for contacts between two convex shapes. With MuJoCo's default (`ccd_tolerance = 1e-6`), a few contacts came out with the wrong direction. With `1e-10` they did not. That one line is in `robot/build_scene.py`.

**A light can is hard to hold.** With 13 g there is almost no weight to press it against anything. Small errors in the arm push it away or squeeze it into the ground, so most of the grasping code is about touching it gently.
