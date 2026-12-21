# Physics

![The same spot in Blender and MuJoCo](images/looks_vs_physics.jpg)

[`physics/world_model.py`](../physics/world_model.py) turns the layout into a MuJoCo scene:

- the ground is a height field, refined four times (5 cm cells) without changing its surface;
- trunks, low branches, logs and stumps are capsules, rocks are convex meshes, the cabin is made of boxes;
- a wall stands around the edge of the world.

`scripts/build_physics.py` builds the layout and its physics model. The previous audit reported byte-identical files when rebuilding on the same platform. On a different processor, floating-point rounding can change the last digits.

## One surface, three programs

A height field cell can be split into two triangles in two ways. MuJoCo splits from south-west to north-east. Python and Blender use the same split here, so all three agree on the ground height at a given point. `scripts/check_terrain_in_mujoco.py` measures the ground with rays and compares it with the layout.

## The can

A can weighs 13 g, with a radius of 33 mm and a length of 115 mm. The two flat pads on the fixed half of the gripper use softer contact settings than the other surfaces, to model rubber pads ([`robot/build_scene.py`](../robot/build_scene.py)).

## Contact modeling

Development records describe stops where the can seemed to press far too hard against the ground, or a leg appeared to sink into a log. They trace those cases to the accuracy setting for contacts between convex shapes: with `ccd_tolerance = 1e-6`, some contact directions were wrong; with `1e-10`, those cases no longer occurred. The setting is in `robot/build_scene.py`.

At 13 g, a can is easy to nudge out of place. A small error in the arm’s position can push it away or press it into the ground. The grasping sequence approaches slowly and checks the contact forces as the fingers close.
