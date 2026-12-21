# Forest

![The plan of the forest](images/world_plan.jpg)

The forest is 100 m × 100 m with a cabin in the middle. It has about 5 m of height difference, trails, small clearings, 482 trees, 83 rocks, logs and stumps, and eight zones where litter may lie.

Python generates the layout from [`forest/config/world.toml`](../forest/config/world.toml) and one random seed. Blender and MuJoCo both read the result, so what you see and what the robot touches stay in the same place.

## How the layout is made

1. **Hills.** A few large hills, one shallow drainage line and some noise. A solver adjusts the terrain to keep slopes within the limits: 10° on trails, 15° in general, up to 20° only in three marked places.
2. **Trails and zones.** The trails connect the cabin with the edges of the forest. The litter zones sit on ground the robot can walk on.
3. **Trees.** Thirteen tree models (birch, beech, spruce) are grown branch by branch. They are placed by species: conifers on the hills, birch at the edges, beech in the low ground.
4. **Rocks, logs, stumps.** Placed with space around trails, trees and each other.
5. **Checks.** After every step the script checks the saved files, not the numbers in memory. One check drives a robot-sized shape along all 16 routes from the edge of the map to the cabin.

| Script | Writes |
|---|---|
| `scripts/generate_layout.py` | terrain, trails, zones |
| `scripts/generate_cabin.py` | cabin parts |
| `scripts/generate_trees.py` | the thirteen tree models and their solid shapes |
| `scripts/generate_placements.py` | where trees, rocks, logs and stumps stand |
| `scripts/generate_vegetation.py`, `generate_litter.py`, `generate_backdrop.py` | grass, ferns and leaves; bottles and cans; the forest edge |

## How the picture is made

The Blender scripts read the layout and build the scene. Grass, ferns, leaves and moss appear in the pictures, but are absent from the physics world and the robot’s camera images.

To build it yourself you need [Blender](https://www.blender.org/) (the scene was built with version 5.3) and about 2 GB of free space:

```bash
uv run python scripts/fetch_assets.py --all     # textures and plant models, 1.2 GB
uv run python scripts/build_physics.py
uv run python scripts/build_pictures.py         # about 5 minutes on an Apple M5 laptop
```

The asset download checks each file against its recorded checksum. After the build commands finish, the scene is in `forest/blender/saving_forest_world.blend`. The command below renders the README’s forest view at a smaller resolution (1280 x 720), taking about 5 minutes more:

```bash
blender -b --factory-startup --python forest/blender/render_forest.py
```

On 21 December 2026 the forest was built this way from an empty folder. The picture shows the same scene as the one in the README, apart from small differences in render noise. These steps build the visual scene; you can run the mission without them.

The textures, plant models and sky are CC0. [`forest/assets/LICENSES.md`](../forest/assets/LICENSES.md) names every author.

## Checking clearance

A gap between trees can look wide from above and still be too narrow for the robot. The route checks use a robot-sized shape to test that clearance.
