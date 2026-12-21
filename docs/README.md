# How it works, part by part

Start with [Running it](running.md) if you want to try a mission. The pages below explain how each part works and point to the code.

| Page | What it covers | Code |
|---|---|---|
| [Forest](forest.md) | the layout, the trees and the Blender scene | [`forest/`](../forest/) |
| [Physics](physics.md) | the same forest as solid ground and obstacles | [`physics/`](../physics/) |
| [Robot](robot.md) | the robot, its bin, the station and the settings | [`robot/`](../robot/) |
| [Seeing](seeing.md) | from a depth image to a can on the map | [`seeing/`](../seeing/) |
| [Walking](walking.md) | the map, the route, the gaits, the last meter | [`walking/`](../walking/) |
| [Grasping](grasping.md) | pick up, store, unload | [`grasping/`](../grasping/) |
| [Deciding](deciding.md) | the decision graph and its rules | [`deciding/`](../deciding/) |
| [Limits](limits.md) | what this project does not show, and what the robot is given | |
| [How AI was used](ai_assistance.md) | AI assistance and my involvement | |

Lengths are in meters, masses in kilograms, times in seconds and angles in radians, except where a name ends in `_deg`. Those angles are in degrees. The coordinate origin is at the cabin: x points east, y north and z up.
