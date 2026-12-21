# Forest

![The plan of the forest](images/world_plan.jpg)

The forest is 100 m × 100 m with a cabin in the middle. It has about 5 m of height difference, trails, small clearings, 482 trees, 83 rocks, logs and stumps, and eight zones where litter may lie.

Everything starts from one file, [`forest/config/world.toml`](../forest/config/world.toml), and one random seed. Python turns that into a layout. Blender and MuJoCo both read that layout, so what you see and what the robot touches stay in the same place.

## How the layout is made

1. **Hills.** A few large hills, one shallow drainage line and some noise. A solver then lowers slopes until every limit holds: 10° on trails, 15° in general, up to 20° only in three marked places.
2. **Trails and zones.** The trails connect the cabin with the edges. The litter zones sit on ground the robot can walk on.
3. **Trees.** Thirteen tree models (birch, beech, spruce) are grown branch by branch. They are placed by species: conifers on the hills, birch at the edges, beech in the low ground.
4. **Rocks, logs, stumps.** Placed with distance to trails, trees and each other.
5. **Checks.** After every step the script checks the saved files, not the numbers in memory. One check drives a robot-sized shape along all 16 routes from the edge of the map to the cabin.

| Script | Writes |
|---|---|
| `scripts/generate_layout.py` | terrain, trails, zones |
| `scripts/generate_cabin.py` | cabin parts |
| `scripts/generate_trees.py` | the thirteen tree models and their solid shapes |
| `scripts/generate_placements.py` | where trees, rocks, logs and stumps stand |
| `scripts/generate_vegetation.py`, `generate_litter.py`, `generate_backdrop.py` | grass, ferns and leaves; bottles and cans; the forest edge |

## How the picture is made

The Blender scripts read the layout and build the scene. Grass, ferns, leaves and moss exist only in Blender. The robot walks through them as if they were not there.

Run them in this order with `blender -b --factory-startup --python forest/blender/<script>`:

`build_tree_library.py`, `build_obstacle_library.py`, `build_vegetation_library.py`, `build_vegetation_procedural.py`, `build_cabin_library.py`, then `build_world.py`, `build_forest.py`, `build_vegetation.py`, `build_backdrop_vegetation.py`, `build_cabin.py`, `build_litter.py`. `render_views.py` renders pictures.

The textures, plant models and sky are CC0. [`forest/assets/LICENSES.md`](../forest/assets/LICENSES.md) names every author.

## What I learned

A forest that looks right and a forest that a robot can walk through are two different checks. Trees that looked well spaced from above left gaps too narrow for the robot. Checking routes with the robot's real width caught that early.
