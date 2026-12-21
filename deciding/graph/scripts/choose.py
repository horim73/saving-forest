"""The decision of the robot: what to do next. One decision is taken after every finished piece of work.

It sees only what the robot knows: the cans it has mapped with its cameras, the slope of the ground there, the length of the way, the time
left and the load on board. In order of preference, among the options that fit the remaining time:

  1  the bin is full                    -> go home
  2  the nearest can on gentle ground   -> collect it. A can that blocks the way to another one counts as a little closer.
  3  the nearest can on steeper ground  -> collect it. These come later in a trip, so that few cans are on board when a grasp is risky.
  4  the nearest unexplored viewpoint that would show new ground -> look around
  5  a can on very steep ground, only with an empty bin
  6  nothing of that                    -> go home and unload; if already at home, finish

With cans on board, places more than 30 m away are left for the next trip. That is a simple rule of thumb. It does not plan the trips
as a whole, so it does not find the shortest way to collect everything. The reason of every decision goes into the log.

A mapped can that has not been seen three times at the same spot is looked at twice before the robot walks up to it.
"""

from __future__ import annotations

from typing import TypedDict


class Output(TypedDict):
    route: str  # go | stop
    action: str  # collect | explore | home, or empty when the mission ends
    can: int  # map number of the can to collect, else -1
    viewpoint: str  # name of the viewpoint to explore, else empty
    looks: int  # how often to look (0: the usual number)
    slope_max: float  # a scan ends early for a new can on ground up to this slope
    end: str  # why the mission ends
    why: str  # the rule that decided


def _go(action, slope_max, why, can=-1, viewpoint="", looks=1):
    return Output(
        route="go", action=action, can=int(can), viewpoint=viewpoint, looks=int(looks), slope_max=float(slope_max), end="", why=why
    )


def decide(r: dict, policy: dict) -> Output:
    loaded, afield = r["stored"] > 0, not r["docked"]
    gentle, steep = float(policy["gentle_slope_deg"]), float(policy["steep_slope_deg"])

    def stop(end):
        return Output(route="stop", action="", can=-1, viewpoint="", looks=0, slope_max=gentle, end=end, why=end)

    def home(why):
        return _go("home", gentle, why) if afield else stop(why)

    if r["end"]:
        return home(r["end"])
    if r["calls"] > policy["max_decisions"]:
        return home("max_decisions")
    if r["full"]:
        return home("bin_full")

    known = [o for o in r["options"] if o["kind"] != "home"]
    in_time = [o for o in known if o["ok"]]
    # What is on board goes home first if the next place is far away.
    possible = [o for o in in_time if not loaded or o["route_m"] <= policy["loaded_leg_max_m"]]
    cans = [o for o in possible if o["kind"] in ("collect", "verify")]

    def nearness(o):
        return o["route_m"] - policy["unblock_bonus_m"] * min(o["unblocks"], 2), o["slope_deg"]

    for low, high, name in ((-1e9, gentle, "gentle"), (gentle, steep, "steep")):
        here = [o for o in cans if low < o["slope_deg"] <= high + 1e-9]
        for kind, looks in (("collect", 1), ("verify", policy["verify_looks"])):
            some = [o for o in here if o["kind"] == kind]
            if some:
                return _go("collect", high, f"nearest_{name}_{kind}", can=min(some, key=nearness)["can"], looks=looks)

    def worth_it(o):
        return o["kind"] != "explore" or o["gain_m2"] >= policy["explore_min_gain_m2"]

    unexplored = [o for o in possible if o["kind"] == "explore" and worth_it(o)]
    if unexplored:
        v = min(unexplored, key=lambda o: o["route_m"])
        return _go("explore", gentle, "nearest_viewpoint", viewpoint=v["viewpoint"], looks=0)
    if cans and not loaded:
        c = min(cans, key=lambda o: (o["slope_deg"], o["route_m"]))
        return _go("collect", steep, "last_resort", can=c["can"], looks=1 if c["kind"] == "collect" else policy["verify_looks"])
    # Nothing can be done now. Say why, so that the log does not call the forest clean while something is left.
    if cans:
        return home("too_steep_with_a_load")
    if any(worth_it(o) for o in in_time):
        return home("too_far_with_a_load")
    if any(worth_it(o) for o in known):
        return home("not_enough_time")
    return home("nothing_left_to_do")


def run(ctx, policy: dict) -> Output:
    return decide(ctx.tool("forest.options"), policy)
