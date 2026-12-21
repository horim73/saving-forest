"""Places where something looked like a can from too far away to trust it.

Detections between 3.2 m and 6 m are too rough for the can map, but good enough to go and have a closer look. When a place was
sighted three times at the same spot, it becomes a scan point of its own.
"""

from __future__ import annotations

import math

from robot.settings import SETTINGS
from walking.approach import bearing, distance
from walking.standoff import nearest_standoff

CFG = SETTINGS["seeing"]["far_places"]


class FarPlaces:
    def __init__(self, zones):
        self.zones = zones
        self.places = []  # dicts: id, xy, sightings, state (sighted | scan_point | checked | mapped | outside_zone | no_standoff)

    def update(self, detections, pose, gates):
        """Collect the detections of one look that lie beyond the range of the can map."""
        for x in detections:
            if x.class_guess != "can" or not x.fit_ok or x.confidence < CFG["min_confidence"]:
                continue
            xy = (float(x.world_xyz[0]), float(x.world_xyz[1]))
            if not gates["range_m"][1] < distance(xy, pose) <= CFG["max_range_m"]:
                continue
            if abs(bearing(pose, xy)) > math.radians(gates["bearing_max_deg"]):
                continue
            p = next((p for p in self.places if distance(p["xy"], xy) <= 0.3), None)
            if p is None:
                p = dict(id=len(self.places), seen_at=[], sightings=0, state="sighted", xy=xy, point=None)
                self.places.append(p)
            p["seen_at"] = (p["seen_at"] + [xy])[-6:]
            p["sightings"] += 1
            p["xy"] = tuple(sum(o[i] for o in p["seen_at"]) / len(p["seen_at"]) for i in (0, 1))

    @staticmethod
    def _steady(place):
        """The last three sightings agree to 5 cm."""
        last = place["seen_at"][-3:]
        if len(last) < 3:
            return False
        middle = tuple(sum(p[i] for p in last) / 3 for i in (0, 1))
        return all(distance(p, middle) <= 0.05 for p in last)

    def add_scan_points(self, canmap, viewpoints, here):
        """Turn sighted places into viewpoints. When nothing else is left to scan, a single sighting is enough."""
        self._add(canmap, viewpoints, here, trust_all=False)
        if all(v["visited"] or v["nofit"] for v in viewpoints):
            self._add(canmap, viewpoints, here, trust_all=True)

    def _add(self, canmap, viewpoints, here, trust_all):
        for p in self.places:
            if any(distance(c["xy"], p["xy"]) <= 0.5 for c in canmap.cans):  # it is a mapped can by now
                if p["state"] in ("sighted", "scan_point"):
                    p["state"] = "mapped"
                    for v in viewpoints:
                        v["visited"] |= v["place"] == p["id"]
                continue
            if p["state"] != "sighted" or not (trust_all or self._steady(p)):
                continue
            zone = next((z for z in self.zones if distance(z["centre"], p["xy"]) <= z["radius_m"]), None)
            if zone is None:
                p["state"] = "outside_zone"
                continue
            if sum(q["point"] is not None for q in self.places) >= CFG["max_checks"]:
                continue
            stand = nearest_standoff(p["xy"], here)
            if stand is None:
                p["state"] = "no_standoff"
                continue
            p["state"], p["point"] = "scan_point", f"{zone['name'][-2:]}_far{p['id']}"
            viewpoints.append(
                dict(name=p["point"], xy=stand, zone=zone["name"], visited=False, nofit=False, place=p["id"])
            )

    def summary(self):
        return [
            dict(id=p["id"], xy=[round(v, 3) for v in p["xy"]], sightings=p["sightings"], state=p["state"]) for p in self.places
        ]
