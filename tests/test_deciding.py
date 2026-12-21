"""The rules in deciding/graph/scripts/choose.py, one test for each, and the graph around them."""

import json
import sys

from robot.paths import GRAPH

sys.path.insert(0, str(GRAPH / "scripts"))
from choose import decide

WORKFLOW = json.loads((GRAPH / "workflow.json").read_text())
POLICY = WORKFLOW["subgraphs"]["decide_sg"]["nodes"]["choose"]["inputs"]["policy"]


def can(number, route_m, slope_deg, kind="collect", unblocks=0, ok=True):
    return dict(kind=kind, can=number, route_m=route_m, slope_deg=slope_deg, unblocks=unblocks, ok=ok)


def viewpoint(name, route_m, gain_m2, ok=True):
    return dict(kind="explore", viewpoint=name, route_m=route_m, gain_m2=gain_m2, ok=ok)


def choose(*options, stored=0, docked=False, calls=5, end=None):
    return decide(dict(options=list(options), stored=stored, full=stored == 4, docked=docked, calls=calls, end=end), POLICY)


def test_a_full_bin_goes_home_first():
    assert choose(can(1, 0.5, 1.0), stored=4)["action"] == "home"


def test_the_nearest_can_on_gentle_ground():
    assert choose(can(1, 6.0, 1.0), can(2, 3.0, 1.5), can(3, 1.0, 3.0))["can"] == 2


def test_steeper_ground_comes_later():
    d = choose(can(3, 1.0, 3.0), viewpoint("a", 0.5, 20.0))
    assert (d["can"], d["why"]) == (3, "nearest_steep_collect")


def test_a_can_in_the_way_goes_first_when_it_is_nearly_as_close():
    assert choose(can(1, 3.0, 1.0), can(2, 4.0, 1.0, unblocks=1))["can"] == 2
    assert choose(can(1, 3.0, 1.0), can(2, 5.0, 1.0, unblocks=1))["can"] == 1


def test_a_can_seen_only_briefly_is_looked_at_twice():
    d = choose(can(1, 3.0, 1.0, kind="verify"))
    assert (d["action"], d["looks"]) == ("collect", 2)


def test_explore_only_where_there_is_something_new_to_see():
    d = choose(viewpoint("near", 2.0, 0.4), viewpoint("far", 9.0, 12.0))
    assert (d["action"], d["viewpoint"]) == ("explore", "far")


def test_very_steep_ground_only_with_an_empty_bin():
    assert choose(can(1, 2.0, 5.0))["why"] == "last_resort"
    assert choose(can(1, 2.0, 5.0), stored=1)["action"] == "home"


def test_the_load_goes_home_before_a_long_walk():
    assert choose(can(1, 31.0, 1.0), stored=1)["action"] == "home"
    assert choose(can(1, 31.0, 1.0), stored=0)["action"] == "collect"


def test_too_late_is_not_an_option():
    assert choose(can(1, 2.0, 1.0, ok=False))["action"] == "home"


def test_the_mission_ends_at_home():
    assert choose()["action"] == "home"
    assert choose(docked=True)["route"] == "stop"
    assert choose(can(1, 1.0, 1.0), docked=True, calls=POLICY["max_decisions"] + 1)["end"] == "max_decisions"
    assert choose(can(1, 1.0, 1.0), end="stopped")["action"] == "home"


def test_every_answer_of_a_tool_leads_somewhere():
    for name, edge in WORKFLOW["conditional_edges"].items():
        assert set(edge["mapping"].values()) <= set(WORKFLOW["nodes"]), name
        assert edge["mapping"]["error"] == "halted", name
        assert edge["mapping"].get("stopped", "halted") == "halted", f"{name}: nothing moves after a safety stop"
