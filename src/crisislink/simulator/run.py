"""Build the world once, then run policies and ablations (Phases 7 and 9).

Spec ablations:
1. first-come-first-served vs priority vs priority + optimised routing;
2. with vs without dedup (wasted trips);
3. English-only vs multilingual classifier on the Kannada messages;
4. static assignment vs rolling-horizon re-optimisation.
Each runs on several scenario seeds (synthetic messages, reposts and noise change; the
real messages and cards do not).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from crisislink.common.config import Config
from crisislink.common.logging_setup import get_logger
from crisislink.geocoding.gazetteer import DEFAULT_CITY

log = get_logger(__name__)

# (name, policy, dedup, urgency run)
RUNS = (
    ("fcfs", "fcfs", True, None),
    ("priority", "priority", True, None),
    ("optimised", "optimised", True, None),
    ("optimised_no_dedup", "optimised", False, None),
    ("fcfs_no_dedup", "fcfs", False, None),
    ("static", "static", True, None),
    ("optimised_en_only_model", "optimised", True, "en_only"),
    # oracle NLP: the true actionable label instead of the classifier, to separate
    # dispatch quality from classification errors
    ("fcfs_oracle_nlp", "fcfs", True, "oracle"),
    ("priority_oracle_nlp", "priority", True, "oracle"),
    ("optimised_oracle_nlp", "optimised", True, "oracle"),
    ("static_oracle_nlp", "static", True, "oracle"),
    ("optimised_oracle_nlp_no_dedup", "optimised", False, "oracle"),
)
ORACLE = "oracle"


def road_world(cfg: Config, city: str = DEFAULT_CITY):
    """The city's road graph (cached), flood zones and travel-time helper."""
    from crisislink.allocation.roads import (
        RoadGraph,
        TravelTimes,
        build_flood_zones,
        build_graph,
        graph_cache,
        load_flood_zones,
        osm_file,
        zones_file,
    )

    data = cfg.path("data")
    c = cfg.city(city)
    raw = osm_file(data, city, "roads")
    if not raw.is_file():
        raise FileNotFoundError(f"{raw}: run `python -m crisislink fetch-roads --city {city}`")
    zones_path = zones_file(data, city)
    if not zones_path.is_file():
        zones_path.parent.mkdir(parents=True, exist_ok=True)
        fc = build_flood_zones(raw, c.flood_water, c.bbox)
        fc["properties"]["city"], fc["properties"]["flood"] = c.name, c.flood_note
        zones_path.write_text(json.dumps(fc), encoding="utf-8")
    zones = load_flood_zones(zones_path)
    cache = graph_cache(data, city)
    if cache.is_file() and cache.stat().st_mtime > max(
        raw.stat().st_mtime, zones_path.stat().st_mtime
    ):
        graph = RoadGraph.load(cache)
    else:
        graph = build_graph(raw, zones)
        graph.save(cache)
    return TravelTimes(graph, zones), zones


class Base(NamedTuple):
    lat: float
    lon: float
    name: str


def osm_services(cfg: Config, amenity: str, city: str = DEFAULT_CITY) -> list[Base]:
    """Named OSM services of one kind (D48). Hospitals: those tagged ``emergency=yes``."""
    from crisislink.allocation.roads import osm_file

    path = osm_file(cfg.path("data"), city, "services")
    if not path.is_file():
        raise FileNotFoundError(f"{path}: run `python -m crisislink fetch-services --city {city}`")
    out = []
    for e in json.loads(path.read_text(encoding="utf-8"))["elements"]:
        t = e.get("tags", {})
        if t.get("amenity") != amenity or not t.get("name"):
            continue
        if amenity == "hospital" and t.get("emergency") != "yes":
            continue
        lat, lon = (e["lat"], e["lon"]) if "lat" in e else (e["center"]["lat"], e["center"]["lon"])
        out.append(Base(float(lat), float(lon), t["name"]))
    return out


def team_bases(
    cfg: Config, tt, zones, geo, teams: dict[str, int] | None = None, city: str = DEFAULT_CITY
) -> dict[str, list[Base]]:
    """Road bases snapped to the dry road network: with ``depot_source: osm`` the real
    services of each type nearest the flood zones, one per team (D48); else the named
    places in ``depots`` (P6-4). Boats: dry road nearest the centre of each of the largest
    flood zones (boats are trailered to the water's edge)."""
    from shapely.geometry import Point

    eng = cfg.simulation.engine
    out: dict[str, list[Base]] = {}

    def snapped(lat: float, lon: float, name: str) -> Base:
        node, _ = tt.snap(np.array([lat]), np.array([lon]), boats=False)
        return Base(float(tt.g.lat[node[0]]), float(tt.g.lon[node[0]]), name)

    def staging(k: int, name: str) -> list[Base]:
        """Dry road nearest the centre of each of the ``k`` largest flood zones."""
        polys = list(zones.geoms) if zones.geom_type == "MultiPolygon" else [zones]
        polys = sorted(polys, key=lambda p: -p.area)[:k]
        return [snapped(p.centroid.y, p.centroid.x, name) for p in polys]

    if eng.depot_source == "osm":
        for vt, amenity in eng.depot_amenity.items():
            n = (teams or {}).get(vt, 3)
            cands = [
                b
                for b in osm_services(cfg, amenity, city)
                if not zones.contains(Point(b.lon, b.lat))
            ]
            cands.sort(key=lambda b: zones.distance(Point(b.lon, b.lat)))
            seen, pts = set(), []
            for b in cands:  # one base per station, skipping duplicate names
                if b.name.lower() not in seen:
                    seen.add(b.name.lower())
                    pts.append(snapped(b.lat, b.lon, b.name))
                if len(pts) == n:
                    break
            if not pts:  # e.g. no fire station mapped in Guwahati (D49)
                log.warning("no OSM %s in %s: %s teams start at the flood edge", amenity, city, vt)
                pts = staging(n, f"staging point (no {amenity.replace('_', ' ')} mapped)")
            out[vt] = pts
    else:
        for vt, names in eng.depots.items():
            pts = []
            for name in names:
                m = geo.resolve(name)
                if m is None:
                    raise ValueError(f"depot {name!r} not in the gazetteer")
                pts.append(snapped(m.lat, m.lon, name))
            out[vt] = pts
    out["boat"] = staging(eng.boat_staging, "boat staging (flood edge)")
    return out


def simulate(
    cfg: Config, scenario_name: str, seeds: list[int], runs=RUNS
) -> tuple[pd.DataFrame, dict[str, Any]]:
    from crisislink.simulator.engine import Simulation, build_world
    from crisislink.simulator.pipeline import Pipeline
    from crisislink.simulator.scenario import build

    sc_cfg = cfg.simulation.scenarios[scenario_name]
    tt, zones = road_world(cfg)
    extra = tuple(sorted({r[3] for r in runs if r[3] and r[3] != ORACLE}))
    pipe = Pipeline(cfg, extra_runs=extra)
    bases = team_bases(cfg, tt, zones, pipe.geo, sc_cfg.teams)
    rows, info = [], {"bases": bases, "seeds": {}}
    for seed in seeds:
        sc = build(cfg, sc_cfg.model_copy(update={"seed": seed}))
        t0 = time.perf_counter()
        proc = pipe.process(sc.messages)
        total = time.perf_counter() - t0
        act = dict(zip(sc.cards["card_id"], sc.cards["actionable"] == "true", strict=True))
        proc.frame[f"p_actionable__{ORACLE}"] = [
            1.0 if act.get(c, False) else 0.0 for c in proc.frame["card_id"]
        ]
        n = len(sc.messages)
        world, base_idx, msg_point = build_world(cfg, proc.frame, tt, bases)
        info["seeds"][seed] = {
            "messages": n,
            "origin": sc.messages["origin"].value_counts().to_dict(),
            "pipeline_seconds": {k: round(v, 3) for k, v in proc.seconds.items()},
            "latency_ms_per_message": round(1000 * total / n, 2),
            "throughput_msgs_per_s": round(n / total, 1),
            "messages_without_place": int(proc.frame["lat"].isna().sum()),
        }
        for name, policy, dedup, urun in runs:
            col = f"p_actionable__{urun}" if urun else "p_actionable"
            t0 = time.perf_counter()
            sim = Simulation(cfg, sc, proc.frame, proc.emb, world, base_idx, msg_point,
                             sc_cfg.teams, policy, dedup, col)  # fmt: skip
            res = sim.run()
            res.update(run=name, seed=seed, scenario=scenario_name,
                       sim_seconds=round(time.perf_counter() - t0, 1))  # fmt: skip
            log.info("%s seed %d %s: %s", scenario_name, seed, name,
                     {k: res[k] for k in ("critical_rescued", "critical_mean_response",
                                          "people_rescued", "wasted_dispatches")})  # fmt: skip
            rows.append(res)
    return pd.DataFrame(rows), info


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "critical_within_target", "critical_mean_response", "critical_rescued",
        "unserved_critical", "people_rescued", "actionable_rescued",
        "actionable_mean_response", "dispatches", "wasted_dispatches", "incidents_opened",
        "actionable_cards_detected",
    ]  # fmt: skip
    g = df.groupby("run", sort=False)[metrics]
    mean, sd = g.mean().round(2), g.std().round(2)
    out = mean.copy()
    for m in metrics:
        out[m] = [
            f"{a} ± {b}" if not np.isnan(b) else f"{a}" for a, b in zip(mean[m], sd[m], strict=True)
        ]
    return out.reset_index()


def headlines(df: pd.DataFrame) -> dict[str, float]:
    """Spec headline: change vs FCFS in critical response time and wasted dispatches,
    averaged over seeds; with the classifier and with oracle NLP."""

    def by(run: str) -> pd.DataFrame:
        return df[df["run"] == run].set_index("seed")

    out = {}
    for tag, sfx in (("classifier", ""), ("oracle_nlp", "_oracle_nlp")):
        base, opt = by("fcfs" + sfx), by("optimised" + sfx)
        nodd = by(f"optimised{sfx}_no_dedup")
        out[f"{tag}_critical_response_reduction_vs_fcfs"] = round(
            float((1 - opt["critical_mean_response"] / base["critical_mean_response"]).mean()), 3
        )
        out[f"{tag}_critical_within_target_fcfs"] = round(
            float(base["critical_within_target"].mean()), 3
        )
        out[f"{tag}_critical_within_target_optimised"] = round(
            float(opt["critical_within_target"].mean()), 3
        )
        out[f"{tag}_wasted_dispatch_reduction_from_dedup"] = round(
            float(
                (1 - opt["wasted_dispatches"] / nodd["wasted_dispatches"].replace(0, np.nan)).mean()
            ),
            3,
        )
    return out


def run(cfg: Config, results: Path, scenario: str = "bengaluru_acceptance",
        seeds: list[int] | None = None) -> dict[str, Any]:  # fmt: skip
    seeds = seeds or [7, 8, 9]
    df, info = simulate(cfg, scenario, seeds)
    results.mkdir(parents=True, exist_ok=True)
    df.to_csv(results / "simulation_runs.csv", index=False)
    summary = summarise(df)
    summary.to_csv(results / "simulation_summary.csv", index=False)
    headline = headlines(df)
    report = {"scenario": scenario, "seeds": seeds, "headline": headline, **info,
              "summary": summary.to_dict(orient="records")}  # fmt: skip
    (results / "simulation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    log.info("\n%s", summary.to_string(index=False))
    return report


WEIGHT_SETS = {
    "default": None,  # configs/priority.yaml
    "equal": dict(urgency=0.2, vulnerability=0.2, people=0.2, confirmations=0.2, waiting=0.2),
    "no_vulnerability": dict(urgency=0.45, vulnerability=0.0, people=0.25, confirmations=0.12,
                             waiting=0.18),
    "no_waiting": dict(urgency=0.41, vulnerability=0.24, people=0.24, confirmations=0.11,
                       waiting=0.0),
    "urgency_heavy": dict(urgency=0.6, vulnerability=0.15, people=0.1, confirmations=0.05,
                          waiting=0.1),
}  # fmt: skip


def sensitivity(cfg: Config, results: Path, scenario: str = "bengaluru_acceptance",
                seeds: list[int] | None = None) -> pd.DataFrame:  # fmt: skip
    """Priority-weight sensitivity (configs/priority.yaml says the weights are design
    choices): the optimised policy with each weight set, classifier and oracle NLP."""
    from crisislink.common.config import PriorityWeights

    seeds = seeds or [7, 8, 9]
    rows = []
    for name, w in WEIGHT_SETS.items():
        c = cfg
        if w is not None:
            pr = cfg.priority.model_copy(update={"weights": PriorityWeights(**w)})
            c = cfg.model_copy(update={"priority": pr})
        runs = (("optimised", "optimised", True, None),
                ("optimised_oracle_nlp", "optimised", True, ORACLE))  # fmt: skip
        df, _ = simulate(c, scenario, seeds, runs)
        rows.append(df.assign(weights=name))
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(results / "priority_sensitivity_runs.csv", index=False)
    summary = (
        out.groupby(["run", "weights"], sort=False)[
            ["critical_within_target", "critical_mean_response", "critical_rescued",
             "people_rescued"]
        ].mean().round(3).reset_index()
    )  # fmt: skip
    summary.to_csv(results / "priority_sensitivity.csv", index=False)
    log.info("\n%s", summary.to_string(index=False))
    return summary
