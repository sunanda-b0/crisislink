"""FastAPI service behind the command dashboard (spec Layer 7, Phase 8).

One in-memory session runs the whole pipeline (NLP, geocoding, dedup, priority, OR-Tools
allocation) in one of two modes:

- ``replay``: a prepared scenario, with a clock the dashboard advances;
- ``live``: starts empty, the clock follows real time, and messages arrive through
  ``POST /api/messages`` (dashboard box, other apps) or the Telegram bot
  (``crisislink.ingestion.telegram``). A message the classifier does not flag is not
  dropped: it waits in a review list, where a person can turn it into an incident.
 Officials
verify, reject or edit each incident before a team can be sent
(``require_verification``). Every correction is appended to
``data/feedback/corrections.csv`` as a new labelled example (the spec's feedback loop);
that file is not committed (message text).

Run: ``python -m crisislink serve`` and open http://127.0.0.1:8000.
Phone numbers in message text are masked before they leave the server.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from crisislink.common.privacy import mask_text
from crisislink.nlp.rules import vulnerable_label
from crisislink.priority.score import explain
from crisislink.simulator.engine import Simulation

FRONTEND = Path(__file__).resolve().parents[3] / "frontend"
FEEDBACK_FIELDS = [
    "time_utc", "message_id", "text", "action", "actionable", "category", "people", "place",
]  # fmt: skip


@dataclass
class Session:
    sim: Simulation
    flood_zones: dict[str, Any]
    feedback_path: Path
    lock: threading.Lock
    pipeline: Any = None  # simulator.pipeline.Pipeline; needed for live messages
    tt: Any = None  # allocation.roads.TravelTimes; needed for live messages
    live: bool = False
    started: float = 0.0  # time.time() when the live clock started
    _ids: Any = None
    base_names: dict[str, str] = field(default_factory=dict)  # team id -> base (D48)
    city: Any = None  # common.config.CityConfig (D49)

    def replan_now(self) -> None:
        """A person changed what may be dispatched: plan at the next tick, not in 10 min."""
        self.sim._last_plan = -math.inf
        self.tick()

    def live_minute(self) -> float:
        return (time.time() - self.started) / 60.0

    def tick(self) -> None:
        """Live mode: move the simulation clock to real time."""
        if self.live:
            self.sim.advance(self.live_minute())

    def add_message(
        self,
        text: str,
        source: str = "api",
        lat: float | None = None,
        lon: float | None = None,
    ) -> dict[str, Any]:
        """Run one new message through the pipeline and into the incident list.
        ``lat``/``lon`` (e.g. a Telegram location pin) override the geocoder."""
        if self.pipeline is None or self.tt is None:
            raise RuntimeError("this session cannot take live messages")
        if self._ids is None:
            self._ids = itertools.count(1)
        mid = f"{source}-{next(self._ids)}"
        msgs = pd.DataFrame({"message_id": [mid], "text": [text]})
        proc = self.pipeline.process(msgs)  # outside the lock would race on the encoder
        row = proc.frame.assign(card_id="", origin=source)
        if lat is not None and lon is not None:
            row = row.assign(lat=float(lat), lon=float(lon), place="shared location")
        self.tick()
        idx = self.sim.add_message(row, proc.emb, self.tt)
        inc_id = int(self.sim.msg_incident[idx])
        return {
            "message_id": mid,
            "incident": inc_id if inc_id >= 0 else None,
            "p_actionable": round(float(row[self.sim.ucol].iloc[0]), 3),
            "place": row["place"].iloc[0],
            "needs_review": inc_id < 0,
        }

    # -- views -------------------------------------------------------------------------

    def point(self, idx: int | None) -> list[float] | None:
        if idx is None:
            return None
        return [float(self.sim.w.points_lat[idx]), float(self.sim.w.points_lon[idx])]

    def incident_view(self, inc) -> dict[str, Any]:
        sim, f = self.sim, self.sim.f
        pr = sim.priority(inc, sim.now)
        team = next((s["team"] for s in sim.stops if s["incident"] == inc.id), None)
        arrival = next((s["minute"] for s in sim.stops if s["incident"] == inc.id), None)
        if team is None:
            planned = [e for e in sim.events if e[1] == inc.id]
            team = planned[0][2] if planned else None
        eta = arrival
        if eta is None:  # planned, not yet arrived: when the team is due
            planned = [e[0] for e in sim.events if e[1] == inc.id]
            eta = min(planned) if planned else None
        cats = Counter(f.loc[inc.members, "category_pred"])
        places = [p for p in f.loc[inc.members, "place"] if isinstance(p, str) and p]
        vulnerable = sorted(
            {
                vulnerable_label(e.text)
                for ents in (f.loc[inc.members, "entities"] if "entities" in f else [])
                if isinstance(ents, list)
                for e in ents
                if e.type == "VULNERABLE"
            }
        )
        return {
            "id": inc.id,
            "point": self.point(inc.point),
            "status": inc.status,
            "verified": inc.verified,
            "first_minute": round(inc.first_minute, 1),
            "reports": len(inc.members),
            "people": sim.people(inc),
            "category": cats.most_common(1)[0][0] if cats else "",
            "priority": round(pr["score"], 3),
            "breakdown": {k: round(v, 3) for k, v in pr.items() if k != "score"},
            "explain": explain(pr),
            "team": team,
            "arrival": round(arrival, 1) if arrival is not None else None,
            "eta": round(eta, 1) if eta is not None else None,  # D53: plain-language view
            "place": Counter(places).most_common(1)[0][0] if places else "",
            "vulnerable": vulnerable,
            "waiting": round(
                max(0.0, (arrival if arrival is not None else sim.now) - inc.first_minute), 1
            ),
            "messages": [
                {
                    "id": f.at[m, "message_id"],
                    "minute": round(float(f.at[m, "minute"]), 1),
                    "text": mask_text(str(f.at[m, "text"])),
                    "lang": f.at[m, "lang_detected"] if "lang_detected" in f else "",
                    "place": f.at[m, "place"],
                    "p_actionable": round(float(f.at[m, sim.ucol]), 3),
                }
                for m in inc.members
            ],
        }

    def message_view(self, m: int) -> dict[str, Any]:
        f = self.sim.f
        return {
            "index": int(m),
            "id": f.at[m, "message_id"],
            "minute": round(float(f.at[m, "minute"]), 1),
            "text": mask_text(str(f.at[m, "text"])),
            "place": f.at[m, "place"],
            "p_actionable": round(float(f.at[m, self.sim.ucol]), 3),
            "lang": f.at[m, "lang_detected"] if "lang_detected" in f else "",
        }

    def team_view(self, t) -> dict[str, Any]:
        trip = t.log[-1] if t.log and t.log[-1]["free_at"] > self.sim.now else None
        route = []
        if trip:
            route = [self.point(t.home)]
            route += [self.point(self.sim.incidents[i].point) for i in trip["stops"]]
            route.append(self.point(t.home))
        return {
            "id": t.id,
            "type": t.type,
            "base": self.point(t.home),
            "base_name": self.base_names.get(t.id, ""),
            "busy": trip is not None,
            "free_at": round(t.free_at, 1),
            "route": route,
            "stops": trip["stops"] if trip else [],
        }

    def city_view(self) -> dict[str, Any] | None:
        c = self.city
        if c is None:
            return None
        return {"name": c.name, "state": c.state, "bbox": list(c.bbox), "flood": c.flood_note}

    def state(self) -> dict[str, Any]:
        sim = self.sim
        incs = [self.incident_view(i) for i in sim.incidents]
        served = [i for i in incs if i["status"] == "served"]
        waits = [i["arrival"] - i["first_minute"] for i in served if i["arrival"] is not None]
        return {
            "now": sim.now,
            "end": sim.end,
            "policy": sim.policy,
            "require_verification": sim.require_verification,
            "summary": {
                "messages_received": len(sim.f) if self.live else int(sim._k),
                "open_incidents": sum(i["status"] in ("waiting", "planned") for i in incs),
                "awaiting_verification": sum(
                    i["status"] == "waiting" and not i["verified"] for i in incs
                ),
                "served": len(served),
                "people_reached": int(sum(i["people"] for i in served)),
                "mean_response_minutes": round(float(np.mean(waits)), 1) if waits else None,
                "teams_busy": sum(t.free_at > sim.now for t in sim.teams),
                "teams": len(sim.teams),
            },
            "incidents": sorted(incs, key=lambda i: -i["priority"]),
            # messages the classifier did not flag, most request-like first (top 30)
            "review": sorted(
                (self.message_view(m) for m in sim.below_threshold),
                key=lambda v: -v["p_actionable"],
            )[:30],
            "review_total": len(sim.below_threshold),
            "live": self.live,
            "started_at": self.started if self.live else None,  # epoch s: minute 0 of the clock
            "city": self.city_view(),
            "teams": [self.team_view(t) for t in sim.teams],
        }

    # -- actions -----------------------------------------------------------------------

    def feedback(self, inc, action: str, **labels: Any) -> None:
        self.feedback_path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.feedback_path.exists()
        with self.feedback_path.open("a", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FEEDBACK_FIELDS)
            if new:
                w.writeheader()
            for m in inc.members:
                w.writerow({
                    "time_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                    "message_id": self.sim.f.at[m, "message_id"],
                    "text": self.sim.f.at[m, "text"],
                    "action": action,
                    **{k: labels.get(k, "") for k in ("actionable", "category", "people", "place")},
                })  # fmt: skip


class StepRequest(BaseModel):
    minutes: float = Field(default=10, gt=0, le=240)


class EditRequest(BaseModel):
    people: int | None = Field(default=None, ge=1, le=10_000)
    category: str | None = None
    place: str | None = Field(default=None, max_length=200)  # typed by the operator


class CityRequest(BaseModel):
    city: str = Field(pattern=r"^[a-z_]{1,40}$")


class MessageRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    source: str = Field(default="api", pattern=r"^[a-z_]{1,20}$")
    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)


class Hub:
    """The live sessions of several cities (D51). One is active: the dashboard shows it and
    new messages (API, Telegram) go to it. A city's session is built the first time it is
    chosen and kept, so switching back finds its incidents as they were."""

    def __init__(
        self,
        sessions: dict[str, Session],
        active: str,
        builder: Callable[[str], Session] | None = None,
        cities: dict[str, str] | None = None,
    ):
        self.sessions = dict(sessions)
        self.active = active
        self.builder = builder
        self.cities = cities or {k: (s.city.name if s.city else k) for k, s in sessions.items()}
        self._build_lock = threading.Lock()

    @classmethod
    def single(cls, session: Session) -> Hub:
        key = session.city.name.lower() if session.city else "city"
        return cls({key: session}, key)

    @property
    def current(self) -> Session:
        return self.sessions[self.active]

    def switch(self, key: str) -> Session:
        if key not in self.cities:
            raise KeyError(f"unknown city {key!r}")
        with self._build_lock:  # one build at a time; other requests keep the old city
            if key not in self.sessions:
                if self.builder is None:
                    raise ValueError("this server runs one city (replay mode)")
                self.sessions[key] = self.builder(key)
            self.active = key
        return self.current

    def view(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "switchable": self.builder is not None,
            "cities": [
                {"key": k, "name": n, "loaded": k in self.sessions} for k, n in self.cities.items()
            ],
        }


def create_app(target: Session | Hub):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="CrisisLink", version="0.1")
    hub = target if isinstance(target, Hub) else Hub.single(target)

    if hub.current.live:

        def clock() -> None:  # keeps dispatch going between dashboard refreshes
            while True:
                time.sleep(5)
                session = hub.current
                with session.lock:
                    session.tick()

        threading.Thread(target=clock, name="clock", daemon=True).start()

    def incident(iid: int):
        session = hub.current
        if not 0 <= iid < len(session.sim.incidents):
            raise HTTPException(404, f"no incident {iid}")
        return session.sim.incidents[iid]

    @app.get("/api/state")
    def state() -> dict[str, Any]:
        session = hub.current
        with session.lock:
            session.tick()
            return session.state()

    @app.post("/api/messages")
    def new_message(req: MessageRequest) -> dict[str, Any]:
        session = hub.current
        if session.pipeline is None:
            raise HTTPException(409, "this session does not take new messages")
        with session.lock:
            return session.add_message(req.text, req.source, req.lat, req.lon)

    @app.post("/api/review/{index}/promote")
    def promote(index: int) -> dict[str, Any]:
        session = hub.current
        with session.lock:
            if index not in session.sim.below_threshold:
                raise HTTPException(404, f"message {index} is not waiting for review")
            session.sim.ingest(index, force=True)
            inc = session.sim.incidents[int(session.sim.msg_incident[index])]
            session.feedback(inc, "promote", actionable="true")
            session.replan_now()
            return session.incident_view(inc)

    @app.get("/api/flood-zones")
    def flood_zones() -> dict[str, Any]:
        session = hub.current
        return session.flood_zones

    @app.post("/api/step")
    def step(req: StepRequest) -> dict[str, Any]:
        session = hub.current
        if session.live:
            raise HTTPException(409, "live mode: the clock follows real time")
        with session.lock:
            session.sim.advance(session.sim.now + req.minutes)
            return session.state()

    @app.post("/api/incidents/{iid}/verify")
    def verify(iid: int) -> dict[str, Any]:
        session = hub.current
        with session.lock:
            inc = incident(iid)
            inc.verified = True
            session.feedback(inc, "verify", actionable="true")
            session.replan_now()
            return session.incident_view(inc)

    @app.post("/api/incidents/{iid}/reject")
    def reject(iid: int) -> dict[str, Any]:
        session = hub.current
        with session.lock:
            inc = incident(iid)
            if inc.status == "served":
                raise HTTPException(409, "already served")
            inc.status = "rejected"
            session.sim.events = [e for e in session.sim.events if e[1] != iid]
            session.feedback(inc, "reject", actionable="false")
            return session.incident_view(inc)

    @app.post("/api/incidents/{iid}/edit")
    def edit(iid: int, req: EditRequest) -> dict[str, Any]:
        session = hub.current
        cats = session.sim.cfg.label_mapping.categories
        if req.category is not None and req.category not in cats:
            raise HTTPException(422, f"category must be one of {cats}")
        with session.lock:
            inc = incident(iid)
            if req.place:
                if session.pipeline is None or session.tt is None:
                    raise HTTPException(409, "this session cannot geocode")
                m = session.pipeline.geo.resolve(req.place)
                if m is None:
                    raise HTTPException(422, f"place {req.place!r} not found in the gazetteer")
                session.sim.set_place(inc, m.lat, m.lon, session.tt)
            if req.people is not None:
                inc.people_override = req.people
            session.feedback(inc, "edit", actionable="true", category=req.category or "",
                             people=req.people or "", place=req.place or "")  # fmt: skip
            session.replan_now()
            return session.incident_view(inc)

    @app.post("/api/verify-all")
    def verify_all() -> dict[str, int]:
        session = hub.current
        with session.lock:
            todo = [i for i in session.sim.incidents if i.status == "waiting" and not i.verified]
            for inc in todo:
                inc.verified = True
                session.feedback(inc, "verify", actionable="true")
            session.replan_now()
            return {"verified": len(todo)}

    @app.get("/api/cities")
    def cities() -> dict[str, Any]:
        return hub.view()

    @app.post("/api/city")
    def switch_city(req: CityRequest) -> dict[str, Any]:
        try:
            hub.switch(req.city)  # first time: loads the city's map (15-30 s)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return hub.view()

    if FRONTEND.is_dir():

        @app.middleware("http")
        async def revalidate(request, call_next):  # a changed dashboard shows on reload
            resp = await call_next(request)
            if not request.url.path.startswith("/api/"):
                resp.headers["Cache-Control"] = "no-cache"
            return resp

        app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(FRONTEND / "index.html")

    return app


def build_session(
    cfg,
    scenario: str = "bengaluru_small",
    policy: str = "optimised",
    verify: bool = True,
    live: bool = False,
    city: str = "bengaluru",
    pipe: Any = None,
) -> Session:
    """Heavy: loads models and the road graph. Replay: runs the pipeline on the whole
    scenario first. Live: starts with no messages and the scenario's team mix."""
    from crisislink.allocation.roads import zones_file
    from crisislink.simulator.engine import build_world
    from crisislink.simulator.pipeline import Pipeline
    from crisislink.simulator.run import road_world, team_bases
    from crisislink.simulator.scenario import Scenario, build

    c = cfg.city(city)
    if not live and city != "bengaluru":
        raise ValueError("replay scenarios are Bengaluru messages: use live mode for other cities")
    sc_cfg = cfg.simulation.scenarios[scenario]
    tt, zones = road_world(cfg, city)
    # another city reuses the loaded models: only the place names change (D51)
    pipe = Pipeline(cfg, city=city) if pipe is None else pipe.for_city(cfg, city)
    bases = team_bases(cfg, tt, zones, pipe.geo, sc_cfg.teams, city=city)
    if live:
        empty = pd.DataFrame({"message_id": pd.Series(dtype=str), "text": pd.Series(dtype=str)})
        proc = pipe.process(empty)
        frame = proc.frame.assign(card_id="", origin="", minute=0.0)
        emb = np.zeros((0, 0), dtype=np.float32)
        sc = Scenario(cards=pd.DataFrame(columns=["card_id"]), messages=frame)
    else:
        sc = build(cfg, sc_cfg)
        proc = pipe.process(sc.messages)
        frame, emb = proc.frame, proc.emb
    world, base_idx, msg_point = build_world(cfg, frame, tt, bases)
    sim = Simulation(cfg, sc, frame, emb, world, base_idx, msg_point, sc_cfg.teams,
                     policy, dedup=True, require_verification=verify)  # fmt: skip
    data = cfg.path("data")
    zones_json = json.loads(zones_file(data, city).read_text("utf-8"))
    names = {f"{vt}{k + 1}": getattr(bases[vt][k % len(bases[vt])], "name", "")
             for vt, n in sc_cfg.teams.items() for k in range(n)}  # fmt: skip
    return Session(sim, zones_json, data / "feedback" / "corrections.csv", threading.Lock(),
                   pipeline=pipe, tt=tt, live=live, started=time.time(),
                   base_names=names, city=c)  # fmt: skip
