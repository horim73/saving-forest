# Seeing

![From a depth image to a can on the map](images/seeing_steps.jpg)

Two depth cameras sit under the robot's nose. One looks ahead to find cans. The other looks down to where a can lies when it is grasped.

1. **Depth image to points** ([`seeing/cameras.py`](../seeing/cameras.py)). Every pixel becomes a point in 3D. Pixels that show the robot's own arm and legs are removed.
2. **Take the ground away** ([`seeing/objects.py`](../seeing/objects.py)). Everything narrower than a small window stands out from the ground, even on a slope. The points that remain are grouped, and groups of the wrong height or width are dropped.
3. **Fit a can** ([`seeing/can_shape.py`](../seeing/can_shape.py)). The size of a can is known, so only its center and direction are open. The code fits a cylinder and keeps the best fit with a confidence.
4. **Remember it** ([`walking/can_map.py`](../walking/can_map.py)). Sightings of the same can from different places end up in one entry of the map.

Two more rules came from things that went wrong:

- **Cut-off cans** ([`seeing/image_edge.py`](../seeing/image_edge.py)). Half a can at the edge of the image gives a wrong center. Those sightings are ignored.
- **Missing cans** ([`seeing/missing_cans.py`](../seeing/missing_cans.py)). A can may roll away after the robot saw it. If a mapped can should be in full view and isn't, twice, it is marked as absent.

## Far away

Up to 3.2 m a sighting is good enough for the map. Between 3.2 m and 6 m it is not, but it is good enough to be curious: three consistent sightings can make that spot a place to visit ([`deciding/far_places.py`](../deciding/far_places.py)).

If every existing viewpoint has been visited or ruled out, the code can consider a single distant sighting. Zone, clearance and maximum-check limits still apply.

## Why the robot looks again

The gripper has only a few millimeters of room around a can. An estimate that looks perfect on a picture can still be too far off to grasp. So the robot looks again right before it reaches, and it plans for an error of up to 5 mm and 3° during the grasp checks. Passing those sampled checks is not a guarantee for every possible error.
