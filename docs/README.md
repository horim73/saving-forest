# How it works, part by part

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
| [How AI was used](ai_assistance.md) | who did what | |

[Running it](running.md) explains how to install everything, build the forest, run a mission and play it back.

Two conventions hold everywhere. Units are meters, kilograms, seconds and radians (degrees where a name ends in `_deg`). Coordinates are x east, y north, z up, with the origin at the cabin.
