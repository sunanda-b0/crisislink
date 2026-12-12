from __future__ import annotations

import numpy as np
from shapely.geometry import box

from crisislink.allocation.cvrptw import Job, Team, solve
from crisislink.allocation.roads import RoadGraph, TravelTimes, haversine_km
from crisislink.common.config import load_config


def grid_graph(zones=None) -> RoadGraph:
    """A 1 x 5 line of nodes 0.01 deg (~1.1 km) apart along longitude, plus a detour."""
    lat = np.array([12.9, 12.9, 12.9, 12.9, 12.9, 12.92, 12.92])
    lon = np.array([77.60, 77.61, 77.62, 77.63, 77.64, 77.61, 77.63])
    src = np.array([0, 1, 2, 3, 1, 5, 6])
    dst = np.array([1, 2, 3, 4, 5, 6, 3])
    km = haversine_km(lat[src], lon[src], lat[dst], lon[dst])
    node_fl = np.zeros(len(lat), bool)
    flooded = np.zeros(len(src), bool)
    if zones is not None:
        node_fl[2] = True  # node 2 sits in the flood
        flooded = node_fl[src] | node_fl[dst]
    return RoadGraph(lat, lon, src, dst, km, flooded, node_fl)


def test_road_teams_detour_around_flood() -> None:
    zone = box(77.615, 12.895, 77.625, 12.905)
    tt_dry = TravelTimes(grid_graph())
    tt = TravelTimes(grid_graph(zone), zone)
    lat, lon = np.array([12.9, 12.9, 12.9]), np.array([77.60, 77.64, 77.62])
    dry = tt_dry.minutes(lat, lon, 60, boats=False)
    wet = tt.minutes(lat, lon, 60, boats=False)
    boat = tt.minutes(lat, lon, 60, boats=True)
    assert wet[0, 1] > dry[0, 1] + 1  # detour through nodes 5-6
    assert np.isinf(wet[0, 2])  # the flooded point: boats only
    assert np.isfinite(boat[0, 2]) and boat[0, 1] == dry[0, 1]


def test_solver_prefers_high_priority_and_respects_capacity() -> None:
    cfg = load_config().allocation
    teams = [Team("b1", "boat", 0, 0, 0, 120)]
    jobs = [Job("low", 0, 0, 2, 0.1), Job("high", 0, 0, 2, 0.9), Job("big", 0, 0, 30, 0.5)]
    m = np.array([[0, 10, 10, 5], [10, 0, 1, 9], [10, 1, 0, 9], [5, 9, 9, 0]], float)
    plan = solve(teams, jobs, 0, {"boat": m}, cfg, time_limit_s=1)
    order = [j for j, _ in plan.routes["b1"]]
    # boat seats 8: "big" (30 people) is a full load on its own, so it cannot join
    assert order[:2] == ["high", "low"] or order == ["big"]
    assert set(order) | set(plan.dropped) == {"low", "high", "big"}
    arrivals = dict(plan.routes["b1"])
    if "high" in arrivals and "low" in arrivals:
        assert arrivals["high"] < arrivals["low"]


def test_unreachable_job_is_dropped() -> None:
    cfg = load_config().allocation
    teams = [Team("a1", "ambulance", 0, 0, 0, 120)]
    m = np.array([[0, np.inf], [np.inf, 0]])
    plan = solve(teams, [Job("x", 0, 0, 1, 1.0)], 0, {"ambulance": m}, cfg, time_limit_s=1)
    assert plan.dropped == ["x"] and plan.routes["a1"] == []
