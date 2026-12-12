from __future__ import annotations

import numpy as np
import pandas as pd

from crisislink.common.config import load_config
from crisislink.nlp.rules import Entity
from crisislink.simulator.engine import Simulation, World
from crisislink.simulator.scenario import Scenario


def toy(policy: str, dedup: bool = True):
    """Base at point 0; incidents at points 1-3, 1.1 km apart in a line."""
    cfg = load_config()
    lat = np.array([12.90, 12.91, 12.92, 12.93])
    lon = np.full(4, 77.70)
    km = np.abs(lat[:, None] - lat[None, :]) * 111.0
    world = World(lat, lon, {True: km, False: km})
    cards = pd.DataFrame({
        "card_id": ["A", "B", "C"], "actionable": ["true"] * 3,
        "category": ["other", "rescue", "rescue"], "critical": [False, True, True],
        "people_n": [1, 3, 2], "lat": lat[1:], "lon": lon[1:],
    })  # fmt: skip
    vul = [Entity("VULNERABLE", 0, 4, "ajji")]
    frame = pd.DataFrame({
        "message_id": ["m1", "m2", "m3", "m4"], "card_id": ["A", "B", "B", "C"],
        "minute": [1.0, 1.0, 2.0, 1.0], "p_actionable": [0.6, 0.99, 0.99, 0.9],
        "entities": [[], vul, vul, []], "lat": [lat[1], lat[2], lat[2], lat[3]],
        "lon": [lon[1], lon[2], lon[2], lon[3]],
        "text": ["water on road", "help ajji 9845012345", "help ajji", "boat beku"],
        "category_pred": ["other", "rescue", "rescue", "rescue"],
        "place": ["P1", "P2", "P2", "P3"],
    })  # fmt: skip
    emb = np.eye(4)[[0, 1, 1, 2]]  # m2 and m3 are the same text
    sc = Scenario(cards=cards, messages=frame[["message_id", "card_id", "minute"]])
    return Simulation(cfg, sc, frame, emb, world, {"ndrf_team": [0]}, np.array([1, 2, 2, 3]),
                      {"ndrf_team": 1}, policy, dedup)  # fmt: skip


def test_dedup_merges_reposts() -> None:
    sim = toy("fcfs")
    res = sim.run()
    assert res["incidents_opened"] == 3
    assert res["actionable_rescued"] == 3 and res["wasted_dispatches"] == 0
    res_nd = toy("fcfs", dedup=False).run()
    assert res_nd["incidents_opened"] == 4 and res_nd["wasted_duplicate"] == 1


def test_priority_serves_urgent_first() -> None:
    fcfs, prio = toy("fcfs"), toy("priority")
    fcfs.run()
    prio.run()
    first = {s.policy: s.stops[0]["incident"] for s in (fcfs, prio)}
    assert first["fcfs"] == 0  # oldest message (card A, not critical)
    assert first["priority"] != 0  # vulnerable, high-urgency card B first


def test_optimised_and_static_run() -> None:
    for policy in ("optimised", "static"):
        res = toy(policy).run()
        assert res["actionable_rescued"] == 3
