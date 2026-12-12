"""Rescue allocation as a capacitated VRP with time windows and priorities (spec Layer 6).

One solve plans routes for every free team from its current position and time:

- arc cost: travel minutes of that team's mode (road teams cannot enter flood zones,
  boats can; ``roads.TravelTimes``); all costs are in 1/100 minute;
- capacity: people carried per trip (boat seats etc.); a family larger than the
  biggest vehicle counts as a full load (the rest are picked up on a later visit);
- time: a team's route may not run past its shift end; service takes
  ``default_service_minutes``;
- priority: each served incident adds ``response_weight * priority * arrival_minutes``
  to the cost, so urgent incidents are reached first, and leaving an incident unserved
  costs ``drop_penalty_scale * priority`` (the "maximise priority served minus travel"
  objective of the spec, written as a minimisation).

Routes are open: a team ends at its last incident (a hand-off to the nearest shelter is
not modelled). Solved with OR-Tools routing (guided local search, time-limited).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from crisislink.common.config import AllocationConfig

BIG = 10**7


@dataclass(frozen=True)
class Team:
    id: str
    type: str
    lat: float
    lon: float
    free_at: float  # minute the team can start a new route
    shift_end: float  # minute the team must stop


@dataclass(frozen=True)
class Job:
    id: str
    lat: float
    lon: float
    people: int
    priority: float  # 0..1


@dataclass
class Plan:
    routes: dict[str, list[tuple[str, float]]] = field(default_factory=dict)  # (job, arrival)
    dropped: list[str] = field(default_factory=list)
    objective: int = 0


def travel_matrices(teams: list[Team], jobs: list[Job], tt, cfg: AllocationConfig):
    """Per vehicle type: minutes between [team starts..., jobs...]."""
    lat = np.array([t.lat for t in teams] + [j.lat for j in jobs])
    lon = np.array([t.lon for t in teams] + [j.lon for j in jobs])
    out = {}
    for vt in {t.type for t in teams}:
        spec = cfg.vehicle_types[vt]
        out[vt] = tt.minutes(lat, lon, spec.speed_kmph, boats=spec.graph == "water")
    return out


def solve(
    teams: list[Team],
    jobs: list[Job],
    now: float,
    minutes: dict[str, np.ndarray],
    cfg: AllocationConfig,
    response_weight: float = 1.0,
    time_limit_s: float | None = None,
) -> Plan:
    """Plan routes. ``minutes[type][i, j]`` covers teams first, then jobs (see above)."""
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    plan = Plan(routes={t.id: [] for t in teams})
    if not jobs or not teams:
        plan.dropped = [j.id for j in jobs]
        return plan
    nv, nj = len(teams), len(jobs)
    end = nv + nj  # one shared dummy end node (open routes)
    n_nodes = end + 1
    starts = list(range(nv))
    man = pywrapcp.RoutingIndexManager(n_nodes, nv, starts, [end] * nv)
    routing = pywrapcp.RoutingModel(man)
    service = cfg.default_service_minutes
    horizon = int(max(t.shift_end for t in teams) - now) + 1

    def leg(vt: str):
        m = minutes[vt]
        mat = np.full((n_nodes, n_nodes), 0, dtype=np.int64)
        core = np.where(np.isfinite(m), np.ceil(m), BIG).astype(np.int64)
        mat[:end, :end] = core
        mat[end, :] = BIG
        mat[:, end] = 0
        svc = np.zeros(n_nodes, dtype=np.int64)
        svc[nv:end] = int(round(service))
        return mat, svc

    cost_cb, time_cb = {}, {}
    for vt in {t.type for t in teams}:
        mat, svc = leg(vt)

        def travel(i, j, mat=mat):  # cost unit: 1/100 minute, like the penalties
            return int(min(mat[man.IndexToNode(i), man.IndexToNode(j)], BIG) * 100)

        def timed(i, j, mat=mat, svc=svc):
            a = man.IndexToNode(i)
            return int(min(mat[a, man.IndexToNode(j)] + svc[a], BIG))

        cost_cb[vt] = routing.RegisterTransitCallback(travel)
        time_cb[vt] = routing.RegisterTransitCallback(timed)
    for v, t in enumerate(teams):
        routing.SetArcCostEvaluatorOfVehicle(cost_cb[t.type], v)

    routing.AddDimensionWithVehicleTransits(
        [time_cb[t.type] for t in teams], horizon, horizon, False, "time"
    )
    tdim = routing.GetDimensionOrDie("time")
    for v, t in enumerate(teams):
        start = tdim.CumulVar(routing.Start(v))
        start.SetMin(int(max(0, t.free_at - now)))
        tdim.CumulVar(routing.End(v)).SetMax(int(max(0, t.shift_end - now)))

    max_cap = max(cfg.vehicle_types[t.type].capacity for t in teams)
    demand = [0] * n_nodes
    for k, j in enumerate(jobs):
        demand[nv + k] = int(min(max(j.people, 1), max_cap))
    dem_cb = routing.RegisterUnaryTransitCallback(lambda i: demand[man.IndexToNode(i)])
    caps = [cfg.vehicle_types[t.type].capacity for t in teams]
    routing.AddDimensionWithVehicleCapacity(dem_cb, 0, caps, True, "load")

    for k, j in enumerate(jobs):
        idx = man.NodeToIndex(nv + k)
        # teams that cannot reach the job at all, or cannot carry its load
        banned = [
            v
            for v, t in enumerate(teams)
            if not np.isfinite(minutes[t.type][:nv, nv + k]).any()
            or not np.isfinite(minutes[t.type][v, nv + k])
        ]
        if banned:
            routing.VehicleVar(idx).RemoveValues(banned)
        weight = int(round(response_weight * j.priority * 100))
        if weight:
            tdim.SetCumulVarSoftUpperBound(idx, 0, weight)
        routing.AddDisjunction([idx], int(round(cfg.drop_penalty_scale * j.priority * 100)) + 1)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    )
    params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    params.time_limit.FromMilliseconds(
        int(1000 * (time_limit_s if time_limit_s is not None else cfg.solver_time_limit_seconds))
    )
    sol = routing.SolveWithParameters(params)
    if sol is None:
        plan.dropped = [j.id for j in jobs]
        return plan
    plan.objective = int(sol.ObjectiveValue())
    served = set()
    for v, t in enumerate(teams):
        i = routing.Start(v)
        while not routing.IsEnd(i):
            node = man.IndexToNode(i)
            if node >= nv:
                arrive = now + sol.Min(tdim.CumulVar(i))
                plan.routes[t.id].append((jobs[node - nv].id, float(arrive)))
                served.add(node - nv)
            i = sol.Value(routing.NextVar(i))
    plan.dropped = [j.id for k, j in enumerate(jobs) if k not in served]
    return plan
