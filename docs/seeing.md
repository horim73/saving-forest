# Seeing

![From a depth image to a can on the map](images/seeing_steps.jpg)

Two depth cameras sit under the robot's nose. One looks ahead to find cans. The other looks down at the can during a grasp.

1. **Depth image to points** ([`seeing/cameras.py`](../seeing/cameras.py)). Every pixel becomes a point in 3D. Pixels that show the robot's own arm and legs are removed.
2. **Remove the ground** ([`seeing/objects.py`](../seeing/objects.py)). A local height filter estimates the ground beneath small objects, including on slopes. Points above that surface are grouped, and groups of the wrong height or width are dropped.
3. **Fit a can** ([`seeing/can_shape.py`](../seeing/can_shape.py)). The can’s dimensions are known, so the code fits a cylinder by adjusting its center and orientation. It keeps the best fit and a confidence score.
4. **Remember it** ([`walking/can_map.py`](../walking/can_map.py)). Sightings of the same can from different places end up in one entry of the map.

Two more rules came from things that went wrong:

- **Cut-off cans** ([`seeing/image_edge.py`](../seeing/image_edge.py)). A can cut off by the edge of the image can give a wrong center estimate. Those sightings are ignored.
- **Missing cans** ([`seeing/missing_cans.py`](../seeing/missing_cans.py)). A can may roll away after the robot saw it. If a mapped can should be in full view but is missing in two checks, it is marked as absent.

## Far away

Sightings up to 3.2 m away can enter the can map if they pass the detector’s checks. Between 3.2 m and 6 m, the robot needs a closer look: three consistent sightings can make that spot a place to visit ([`deciding/far_places.py`](../deciding/far_places.py)).

If every existing viewpoint has been visited or ruled out, the code can consider a single distant sighting. The spot still has to fall within a mission zone, have a suitable place to stand and fit the limit on how many distant spots can be checked.

## Why the robot looks again

The gripper has only a few millimeters of room around a can. A center estimate that looks right in a picture can still put the fingers in the wrong place. The robot looks again before reaching and tests the planned motion against sampled errors of up to 5 mm and 3°. These checks cover several possible mistakes in the estimate, but not every possible error.
