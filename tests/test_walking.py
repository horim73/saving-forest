"""Routes, corners and the memory of cans."""

import numpy as np
import pytest

from deciding.refusals import RefusalMemory
from walking.can_map import CanEstimate, CanMap
from walking.corner_braking import CornerBraking
from walking.route_planner import RouteMap

LYING = [1.0, 0.0, 0.0]


def flat(x, y):
    return np.zeros_like(x)


def test_a_route_goes_around_a_wall():
    wall = [[0.0, -5.0, 0.0, 5.0, 0.1]]  # x1, y1, x2, y2, radius
    world = RouteMap(flat, wall, [], max_slope_deg=8.0, body_radius_m=0.5)
    r = world.route((-5.0, 0.0), (5.0, 0.0), max_leg_m=4.0)
    P = np.array(r["points"])
    assert r["ok"] and r["length_m"] > 14.0  # 10 m straight through the wall, about 15 m around it
    assert np.hypot(*np.diff(P, axis=0).T).max() <= 4.5
    for p, q in zip(P[:-1], P[1:]):
        for s in np.linspace(0, 1, 50):
            x, y = p + s * (q - p)
            assert np.hypot(x, max(abs(y) - 5.0, 0.0)) > 0.3


def test_no_route_across_steep_ground():
    def ridge(x, y):
        return np.where(np.abs(x) < 1.0, 20.0, 0.0)

    world = RouteMap(ridge, [], [], max_slope_deg=8.0, body_radius_m=0.5)
    assert not world.route((-5.0, 0.0), (5.0, 0.0), max_leg_m=4.0)["ok"]


def test_the_robot_brakes_before_it_turns_on_the_spot():
    brake = CornerBraking(decel_m_s2=0.5, settle_s=0.2, v_brake_m_s=0.2, v_stop_m_s=0.05)
    assert brake(0.0, 0.5, 0.0) == (0.5, 0.0)
    speeds, turned_at = [], None
    for k in range(1, 200):
        t = 0.02 * k
        v, turn = brake(t, 0.0, 0.6)  # the steering asks for "stop and turn" at once
        speeds.append(v)
        if turn:
            turned_at = t
            break
        assert v == 0.0 or turn == 0.0
    assert max(-np.diff([0.5, *speeds])) <= 0.5 * 0.02 + 0.05 + 1e-9
    assert turned_at == pytest.approx(0.5 / 0.5 + 0.2, abs=0.15)


def test_many_looks_at_one_can_make_one_entry():
    m = CanMap()
    a = m.add(0.0, [1.00, 2.00, 0.0], LYING)
    assert not m.consistent(a)
    for t, x in ((1.0, 1.01), (2.0, 0.99)):
        assert m.add(t, [x, 2.0, 0.0], LYING) is a
    b = m.add(3.0, [1.5, 2.0, 0.0], LYING)
    assert m.consistent(a) and len(m.cans) == 2
    assert len(m.obstacles(exclude=b)) == 1
    m.remove_near([1.0, 2.0])
    assert (a["status"], b["status"]) == ("collected", "seen")


def test_an_estimate_ignores_another_can():
    e = CanEstimate()
    for x in (0.0, 0.01, 0.005):
        assert e.add([x, 0.0, 0.0], LYING)
    assert not e.add([0.3, 0.0, 0.0], LYING)
    assert e.ready()


def test_a_blocked_can_comes_back_when_its_neighbour_is_gone():
    m, memory = CanMap(), RefusalMemory()
    first, second = m.add(0.0, [0, 0, 0], LYING), m.add(0.0, [0.4, 0, 0], LYING)
    unreachable = {second["id"]}
    memory.record(second["id"], "lane_blocked_by_can", [first["id"]])
    assert memory.unblocks(first["id"], unreachable) == 1
    memory.reopen(m, unreachable)
    assert unreachable
    first["status"] = "collected"
    memory.reopen(m, unreachable)
    assert not unreachable
