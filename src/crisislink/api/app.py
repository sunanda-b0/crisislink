"""FastAPI service behind the command dashboard (spec Layer 7, Phase 8).

One in-memory session replays a scenario through the whole pipeline (NLP, geocoding,
dedup, priority, OR-Tools allocation) with a clock the dashboard advances. Officials
verify, reject or edit each incident before a team can be sent
(``require_verification``). Every correction is appended to
``data/feedback/corrections.csv`` as a new labelled example (the spec's feedback loop);
that file is not committed (message text).

Run: ``python -m crisislink serve`` and open http://127.0.0.1:8000.
Phone numbers in message text are masked before they leave the server.
"""

from __future__ import annotations

import csv
import json
import threading
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from crisislink.common.privacy import mask_text
from crisislink.priority.score import explain
from crisislink.simulator.engine import Simulation

FRONTEND = Path(__file__).resolve().parents[3] / "frontend"
FEEDBACK_FIELDS = ["time_utc", "message_id", "text", "action", "actionable", "category", "people"]


@dataclass
class Session:
    sim: Simulation
    flood_zones: dict[str, Any]
    feedback_path: Path
    lock: threading.Lock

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
        cats = Counter(f.loc[inc.members, "category_pred"])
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
            "busy": trip is not None,
            "free_at": round(t.free_at, 1),
            "route": route,
            "stops": trip["stops"] if trip else [],
        }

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
                "messages_received": int(sim._k),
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
                    **{k: labels.get(k, "") for k in ("actionable", "category", "people")},
                })  # fmt: skip


class StepRequest(BaseModel):
    minutes: float = Field(default=10, gt=0, le=240)


class EditRequest(BaseModel):
    people: int | None = Field(default=None, ge=1, le=10_000)
    category: str | None = None


def create_app(session: Session):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="CrisisLink", version="0.1")

    def incident(iid: int):
        if not 0 <= iid < len(session.sim.incidents):
            raise HTTPException(404, f"no incident {iid}")
        return session.sim.incidents[iid]

    @app.get("/api/state")
    def state() -> dict[str, Any]:
        with session.lock:
            return session.state()

    @app.get("/api/flood-zones")
    def flood_zones() -> dict[str, Any]:
        return session.flood_zones

    @app.post("/api/step")
    def step(req: StepRequest) -> dict[str, Any]:
        with session.lock:
            session.sim.advance(session.sim.now + req.minutes)
            return session.state()

    @app.post("/api/incidents/{iid}/verify")
    def verify(iid: int) -> dict[str, Any]:
        with session.lock:
            inc = incident(iid)
            inc.verified = True
            session.feedback(inc, "verify", actionable="true")
            return session.incident_view(inc)

    @app.post("/api/incidents/{iid}/reject")
    def reject(iid: int) -> dict[str, Any]:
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
        cats = session.sim.cfg.label_mapping.categories
        if req.category is not None and req.category not in cats:
            raise HTTPException(422, f"category must be one of {cats}")
        with session.lock:
            inc = incident(iid)
            if req.people is not None:
                inc.people_override = req.people
            session.feedback(inc, "edit", actionable="true", category=req.category or "",
                             people=req.people or "")  # fmt: skip
            return session.incident_view(inc)

    @app.post("/api/verify-all")
    def verify_all() -> dict[str, int]:
        with session.lock:
            todo = [i for i in session.sim.incidents if i.status == "waiting" and not i.verified]
            for inc in todo:
                inc.verified = True
                session.feedback(inc, "verify", actionable="true")
            return {"verified": len(todo)}

    if FRONTEND.is_dir():
        app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(FRONTEND / "index.html")

    return app


def build_session(
    cfg, scenario: str = "bengaluru_small", policy: str = "optimised", verify: bool = True
) -> Session:
    """Heavy: loads models, the road graph and runs the pipeline on the whole scenario."""
    from crisislink.simulator.engine import build_world
    from crisislink.simulator.pipeline import Pipeline
    from crisislink.simulator.run import road_world, team_bases
    from crisislink.simulator.scenario import build

    sc_cfg = cfg.simulation.scenarios[scenario]
    tt, zones = road_world(cfg)
    pipe = Pipeline(cfg)
    bases = team_bases(cfg, tt, zones, pipe.geo)
    sc = build(cfg, sc_cfg)
    proc = pipe.process(sc.messages)
    world, base_idx, msg_point = build_world(cfg, proc.frame, tt, bases)
    sim = Simulation(cfg, sc, proc.frame, proc.emb, world, base_idx, msg_point, sc_cfg.teams,
                     policy, dedup=True, require_verification=verify)  # fmt: skip
    data = cfg.path("data")
    zones_json = json.loads((data / "flood_zones" / "flood_zones.geojson").read_text("utf-8"))
    return Session(sim, zones_json, data / "feedback" / "corrections.csv", threading.Lock())
