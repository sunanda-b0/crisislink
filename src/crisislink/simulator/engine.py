"""Replay simulator: messages arrive over time, teams are dispatched by a policy.

Per tick (``tick_minutes``):
1. new messages arrive; those with urgency >= ``actionable_threshold`` become reports.
   With dedup on, a report joins the earliest incident it links to (same rule as
   ``dedup.incidents``: text, place and time all close); otherwise it opens a new one.
2. scheduled team arrivals happen;
3. the policy dispatches teams:
   - ``fcfs``: each free team goes to the oldest waiting incident it can reach;
   - ``priority``: the same, highest priority score first (Layer 5);
   - ``optimised``: every ``reoptimize_interval_minutes`` the free teams and all waiting
     incidents are planned with the CVRPTW model (rolling horizon, Layer 6);
   - ``static``: every interval only NEW incidents are planned, onto every team after its
     queued trips; a planned incident is never re-planned (spec ablation 4).
A trip visits its stops, then returns to the team's base to unload; the team is then free.

Scoring uses the scenario truth, which the system never sees: a stop rescues a card when
the incident's reports come mostly from that card, the card is actionable, the incident's
point is within ``serve_radius_km`` of the card's true point, and the card was not
rescued before. Every other stop is a wasted dispatch.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from crisislink.allocation.cvrptw import Job, Team, solve
from crisislink.allocation.roads import haversine_km
from crisislink.common.config import Config
from crisislink.dedup.incidents import Thresholds
from crisislink.priority.score import breakdown, incident_features
from crisislink.simulator.scenario import Scenario

POLICIES = ("fcfs", "priority", "optimised", "static")


@dataclass
class Incident:
    id: int
    members: list[int]
    point: int | None  # index into the point table; None = no usable place
    first_minute: float
    status: str = "waiting"  # waiting | planned | served | rejected
    planned_once: bool = False
    verified: bool = False
    people_override: int | None = None


@dataclass
class TeamState:
    id: str
    type: str
    capacity: int
    speed: float
    boats: bool
    home: int
    point: int
    free_at: float = 0.0
    log: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class World:
    points_lat: np.ndarray
    points_lon: np.ndarray
    km: dict[bool, np.ndarray]  # boats? -> road km between points (inf = unreachable)

    def add(self, lat: float, lon: float, tt) -> int:
        """Append a point (a live message), with road km to every existing point."""
        n = len(self.points_lat)
        for boats in (True, False):
            row = tt.row_km(lat, lon, self.points_lat, self.points_lon, boats)
            km = np.full((n + 1, n + 1), np.inf)
            km[:n, :n] = self.km[boats]
            km[n, :n] = km[:n, n] = row
            km[n, n] = 0
            self.km[boats] = km
        self.points_lat = np.r_[self.points_lat, lat]
        self.points_lon = np.r_[self.points_lon, lon]
        return n


def build_world(
    cfg: Config, frame: pd.DataFrame, tt, depots: dict[str, list[tuple[float, float]]]
) -> tuple[World, dict[str, list[int]], np.ndarray]:
    """Point table = team bases, then every message point. Returns the world, base point
    indices per vehicle type, and each message's point index (-1 = no place)."""
    base_lat, base_lon, base_idx = [], [], {}
    for vt, pts in depots.items():
        base_idx[vt] = []
        for b in pts:  # (lat, lon) or run.Base(lat, lon, name)
            la, lo = b[0], b[1]
            base_idx[vt].append(len(base_lat))
            base_lat.append(la)
            base_lon.append(lo)
    has = frame["lat"].notna().to_numpy()
    msg_point = np.full(len(frame), -1)
    msg_point[has] = len(base_lat) + np.arange(has.sum())
    lat = np.r_[base_lat, frame.loc[has, "lat"].to_numpy()]
    lon = np.r_[base_lon, frame.loc[has, "lon"].to_numpy()]
    km = {b: tt.minutes(lat, lon, 60.0, boats=b) for b in (True, False)}  # 60 km/h: min = km
    return World(lat, lon, km), base_idx, msg_point


class Simulation:
    def __init__(
        self,
        cfg: Config,
        scenario: Scenario,
        frame: pd.DataFrame,
        emb: np.ndarray,
        world: World,
        bases: dict[str, list[int]],
        msg_point: np.ndarray,
        teams: dict[str, int],
        policy: str,
        dedup: bool = True,
        urgency_col: str = "p_actionable",
        require_verification: bool = False,
    ):
        if policy not in POLICIES:
            raise ValueError(f"policy {policy!r} not in {POLICIES}")
        self.cfg, self.eng = cfg, cfg.simulation.engine
        self.sc, self.f, self.emb, self.w = scenario, frame, emb, world
        self.msg_point, self.policy, self.dedup = msg_point, policy, dedup
        self.ucol = urgency_col
        self.require_verification = require_verification  # dashboard: a person verifies first
        d = cfg.app.dedup
        self.th = Thresholds(d.text_threshold, d.distance_km, d.window_minutes)
        self.teams: list[TeamState] = []
        for vt, n in teams.items():
            spec = cfg.allocation.vehicle_types[vt]
            for k in range(n):
                home = bases[vt][k % len(bases[vt])]
                self.teams.append(TeamState(f"{vt}{k + 1}", vt, spec.capacity, spec.speed_kmph,
                                            spec.graph == "water", home, home))  # fmt: skip
        self.max_cap = max(t.capacity for t in self.teams)
        self.incidents: list[Incident] = []
        self.msg_incident = np.full(len(frame), -1)
        self.events: list[tuple[float, int, str]] = []  # (arrival, incident, team)
        self.stops: list[dict[str, Any]] = []
        last = float(frame["minute"].max()) if len(frame) else math.nan
        self.end = last + self.eng.tail_minutes if math.isfinite(last) else math.inf  # live: open
        self.below_threshold: list[int] = []  # messages the classifier did not flag (for review)
        self.order = self.f.sort_values("minute", kind="stable").index.to_list()
        self.now, self._tick, self._k, self._last_plan = 0.0, 0, 0, -math.inf

    # -- helpers -----------------------------------------------------------------------

    def minutes(self, team: TeamState, a: int, b: int) -> float:
        return float(self.w.km[team.boats][a, b]) * 60.0 / team.speed

    def people(self, inc: Incident) -> int:
        if inc.people_override is not None:
            return inc.people_override
        f = incident_features([1.0], [self.f.at[m, "entities"] for m in inc.members], [0.0])
        return f.people

    def priority(self, inc: Incident, now: float) -> dict[str, float]:
        rows = self.f.loc[inc.members]
        feats = incident_features(
            rows[self.ucol].tolist(), rows["entities"].tolist(), rows["minute"].tolist()
        )
        if inc.people_override is not None:
            feats = replace(feats, people=inc.people_override)
        return breakdown(feats, now, self.cfg.priority)

    def dispatchable(self, inc: Incident) -> bool:
        return (
            inc.status == "waiting"
            and inc.point is not None
            and (inc.verified or not self.require_verification)
        )

    def can_serve(self, team: TeamState, inc: Incident) -> bool:
        if inc.point is None or not math.isfinite(self.w.km[team.boats][team.home, inc.point]):
            return False
        return team.capacity >= min(self.people(inc), self.max_cap)

    def dispatch(self, team: TeamState, incs: list[Incident], start: float) -> None:
        t, here = max(start, team.free_at), team.point
        svc = self.cfg.allocation.default_service_minutes
        for inc in incs:
            t += self.minutes(team, here, inc.point)
            self.events.append((t, inc.id, team.id))
            inc.status = "planned"
            t += svc
            here = inc.point
        t += self.minutes(team, here, team.home) + svc  # back to base, unload
        team.log.append({"start": start, "stops": [i.id for i in incs], "free_at": t})
        team.free_at, team.point = t, team.home

    # -- per tick ----------------------------------------------------------------------

    def ingest(self, idx: int, force: bool = False) -> None:
        """Turn message ``idx`` into a report: join a linked incident or open a new one.
        ``force`` = a person marked it as a request although the classifier did not."""
        row = self.f.loc[idx]
        if not force and row[self.ucol] < self.eng.actionable_threshold:
            self.below_threshold.append(idx)
            return
        if idx in self.below_threshold:
            self.below_threshold.remove(idx)
        pt = int(self.msg_point[idx])
        if self.dedup and pt >= 0:
            prev = [j for j in np.flatnonzero(self.msg_incident >= 0) if self.msg_point[j] >= 0]
            if prev:
                prev_a = np.array(prev)
                cos = self.emb[prev_a] @ self.emb[idx]
                q = self.msg_point[prev_a]
                dist = haversine_km(self.w.points_lat[pt], self.w.points_lon[pt],
                                    self.w.points_lat[q], self.w.points_lon[q])  # fmt: skip
                gap = np.abs(self.f.loc[prev_a, "minute"].to_numpy() - row["minute"])
                link = (cos >= self.th.text) & (dist <= self.th.km) & (gap <= self.th.minutes)
                if link.any():
                    inc = self.incidents[self.msg_incident[prev_a[np.flatnonzero(link)[0]]]]
                    inc.members.append(idx)
                    self.msg_incident[idx] = inc.id
                    return
        inc = Incident(len(self.incidents), [idx], pt if pt >= 0 else None, float(row["minute"]))
        self.incidents.append(inc)
        self.msg_incident[idx] = inc.id

    def arrivals(self, now: float) -> None:
        due = [e for e in self.events if e[0] <= now]
        self.events = [e for e in self.events if e[0] > now]
        for t, iid, tid in due:
            self.incidents[iid].status = "served"
            self.stops.append({"minute": t, "incident": iid, "team": tid})

    def greedy(self, now: float, by_priority: bool) -> None:
        free = [t for t in self.teams if t.free_at <= now]
        waiting = [i for i in self.incidents if self.dispatchable(i)]
        if by_priority:
            waiting.sort(key=lambda i: -self.priority(i, now)["score"])
        else:
            waiting.sort(key=lambda i: i.first_minute)
        for inc in waiting:
            options = [t for t in free if self.can_serve(t, inc)]
            if not options:
                continue
            team = min(options, key=lambda t: self.minutes(t, t.point, inc.point))
            self.dispatch(team, [inc], now)
            free.remove(team)
            if not free:
                break

    def plan(self, now: float, static: bool) -> None:
        if static:
            teams = self.teams
            jobs = [i for i in self.incidents if self.dispatchable(i) and not i.planned_once]
        else:
            teams = [t for t in self.teams if t.free_at <= now]
            jobs = [i for i in self.incidents if self.dispatchable(i)]
        if not teams or not jobs:
            return
        idx = [t.point for t in teams] + [i.point for i in jobs]
        mins = {}
        for vt in {t.type for t in teams}:
            spec = self.cfg.allocation.vehicle_types[vt]
            km = self.w.km[spec.graph == "water"][np.ix_(idx, idx)]
            mins[vt] = km * 60.0 / spec.speed_kmph
        shift_end = self.end + 600 if math.isfinite(self.end) else now + 24 * 60
        tm = [Team(t.id, t.type, 0, 0, max(now, t.free_at), shift_end) for t in teams]
        jb = [Job(str(i.id), 0, 0, self.people(i), self.priority(i, now)["score"]) for i in jobs]
        p = solve(tm, jb, now, mins, self.cfg.allocation, time_limit_s=self.eng.solver_seconds)
        by_id = {str(i.id): i for i in jobs}
        for t in teams:
            route = [by_id[j] for j, _ in p.routes.get(t.id, [])]
            if route:
                self.dispatch(t, route, now)
        for i in jobs:
            i.planned_once = True

    # -- live messages (API / Telegram) ---------------------------------------------

    def add_message(self, row: pd.DataFrame, emb: np.ndarray, tt) -> int:
        """Add one processed message (a ``Pipeline.process`` row) arriving now."""
        idx = len(self.f)
        row = row.assign(minute=float(self.now))
        self.f = (
            pd.concat([self.f, row], ignore_index=True)
            if len(self.f)
            else row.reset_index(drop=True)
        )
        self.emb = np.vstack([self.emb, emb]) if len(self.emb) else np.asarray(emb)
        lat, lon = float(row["lat"].iloc[0]), float(row["lon"].iloc[0])
        pt = self.w.add(lat, lon, tt) if math.isfinite(lat) and math.isfinite(lon) else -1
        self.msg_point = np.r_[self.msg_point, pt].astype(int)
        self.msg_incident = np.r_[self.msg_incident, -1].astype(int)
        self.ingest(idx)
        return idx

    def set_place(self, inc: Incident, lat: float, lon: float, tt) -> None:
        """A person supplied the place of an incident (e.g. no place found in the text)."""
        inc.point = self.w.add(lat, lon, tt)

    def advance(self, until: float) -> None:
        """Run ticks up to minute ``until`` (the API steps the clock with this)."""
        step = self.eng.tick_minutes
        interval = self.cfg.allocation.reoptimize_interval_minutes
        while (now := self._tick * step) <= min(until, self.end):
            while self._k < len(self.order) and self.f.at[self.order[self._k], "minute"] <= now:
                self.ingest(self.order[self._k])
                self._k += 1
            self.arrivals(now)
            if self.policy in ("fcfs", "priority"):
                self.greedy(now, by_priority=self.policy == "priority")
            elif now - self._last_plan >= interval:
                self.plan(now, static=self.policy == "static")
                self._last_plan = now
            self.now = now
            self._tick += 1

    def run(self) -> dict[str, Any]:
        self.advance(self.end)
        self.arrivals(math.inf)
        return self.score()

    # -- truth -------------------------------------------------------------------------

    def score(self) -> dict[str, Any]:
        cards = self.sc.cards.set_index("card_id")
        first_msg = (
            self.sc.messages[self.sc.messages["card_id"] != ""].groupby("card_id")["minute"].min()
        )
        rescued: dict[str, float] = {}
        wasted = Counter()
        for s in sorted(self.stops, key=lambda s: s["minute"]):
            inc = self.incidents[s["incident"]]
            ids = [c for c in self.f.loc[inc.members, "card_id"] if c]
            if not ids:
                wasted["false_alarm"] += 1
                continue
            card_id = Counter(ids).most_common(1)[0][0]
            card = cards.loc[card_id]
            if card["actionable"] != "true":
                wasted["not_actionable"] += 1
                continue
            if np.isfinite(card["lat"]):
                d = haversine_km(card["lat"], card["lon"], self.w.points_lat[inc.point],
                                 self.w.points_lon[inc.point])  # fmt: skip
                if d > self.eng.serve_radius_km:
                    wasted["wrong_place"] += 1
                    continue
            if card_id in rescued:
                wasted["duplicate"] += 1
                continue
            rescued[card_id] = s["minute"] - first_msg[card_id]

        act = cards[cards["actionable"] == "true"]
        crit = act[act["critical"]]
        target = self.eng.critical_target_minutes
        resp_c = [rescued[c] for c in crit.index if c in rescued]
        resp_a = [rescued[c] for c in act.index if c in rescued]
        reported = set(self.f.loc[self.msg_incident >= 0, "card_id"]) - {""}
        no_place = {
            c
            for i in self.incidents
            if i.point is None
            for c in self.f.loc[i.members, "card_id"]
            if c
        } - set(rescued)
        return {
            "policy": self.policy,
            "dedup": self.dedup,
            "urgency": self.ucol,
            "actionable_cards": len(act),
            "critical_cards": len(crit),
            "critical_rescued": len(resp_c),
            "critical_within_target": sum(r <= target for r in resp_c) / max(len(crit), 1),
            "critical_mean_response": float(np.mean(resp_c)) if resp_c else math.nan,
            "actionable_rescued": len(resp_a),
            "actionable_mean_response": float(np.mean(resp_a)) if resp_a else math.nan,
            "people_rescued": int(
                act.loc[[c for c in act.index if c in rescued], "people_n"].sum()
            ),
            "people_total": int(act["people_n"].sum()),
            "unserved_critical": len(crit) - len(resp_c),
            "dispatches": len(self.stops),
            "wasted_dispatches": int(sum(wasted.values())),
            **{f"wasted_{k}": v for k, v in sorted(wasted.items())},
            "incidents_opened": len(self.incidents),
            "actionable_cards_detected": len(reported & set(act.index)),
            "cards_without_place": len(no_place & set(act.index)),
        }
