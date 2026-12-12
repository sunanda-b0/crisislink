from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from crisislink.api.app import Session, create_app
from crisislink.common.config import load_config
from crisislink.ingestion.telegram import TelegramBot
from crisislink.nlp.rules import Entity
from crisislink.simulator.engine import Simulation, World
from crisislink.simulator.pipeline import Processed
from crisislink.simulator.scenario import Scenario

PLACES = {"bellandur": (12.93, 77.68), "varthur": (12.94, 77.74)}


class FakePipeline:
    """Flags messages containing 'help'; finds the places in PLACES."""

    geo = SimpleNamespace(
        resolve=lambda name: (
            SimpleNamespace(lat=PLACES[name.lower()][0], lon=PLACES[name.lower()][1])
            if name.lower() in PLACES
            else None
        )
    )

    def process(self, msgs: pd.DataFrame) -> Processed:
        rows = []
        for t in msgs["text"]:
            hit = next((k for k in PLACES if k in t.lower()), None)
            lat, lon = PLACES[hit] if hit else (np.nan, np.nan)
            rows.append(
                {
                    "p_actionable": 0.9 if "help" in t.lower() else 0.1,
                    "category_pred": "rescue",
                    "entities": [Entity("VULNERABLE", 0, 4, "ajji")] if "ajji" in t else [],
                    "lat": lat,
                    "lon": lon,
                    "place": hit or "",
                    "lang_detected": "en",
                    "clean": t,
                }
            )
        out = pd.concat([msgs.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
        emb = np.tile(np.array([[1.0, 0.0]]), (len(msgs), 1))
        return Processed(out, emb, {})


class FakeRoads:
    def row_km(self, lat, lon, others_lat, others_lon, boats):
        return (
            np.abs(np.asarray(others_lat) - lat) * 111 + np.abs(np.asarray(others_lon) - lon) * 108
        )


def live_session(tmp_path: Path) -> Session:
    cfg = load_config()
    world = World(
        np.array([12.95]), np.array([77.70]), {True: np.zeros((1, 1)), False: np.zeros((1, 1))}
    )
    cols = {
        c: pd.Series(dtype=object) for c in ("message_id", "text", "card_id", "entities", "place")
    }
    frame = pd.DataFrame(
        {
            **cols,
            "minute": pd.Series(dtype=float),
            "p_actionable": pd.Series(dtype=float),
            "lat": pd.Series(dtype=float),
            "lon": pd.Series(dtype=float),
        }
    )
    sc = Scenario(cards=pd.DataFrame(columns=["card_id"]), messages=frame)
    sim = Simulation(
        cfg,
        sc,
        frame,
        np.zeros((0, 0)),
        world,
        {"boat": [0]},
        np.zeros(0, int),
        {"boat": 1},
        "optimised",
        require_verification=True,
    )
    return Session(
        sim,
        {"type": "FeatureCollection", "features": []},
        tmp_path / "fb.csv",
        threading.Lock(),
        pipeline=FakePipeline(),
        tt=FakeRoads(),
        live=True,
        city=cfg.city("bengaluru"),
    )


def test_live_messages_review_and_place(tmp_path: Path) -> None:
    session = live_session(tmp_path)
    c = TestClient(create_app(session))
    r = c.post("/api/messages", json={"text": "help, ajji stuck in Bellandur 9845012345"}).json()
    assert r["incident"] == 0 and r["place"] == "bellandur" and not r["needs_review"]
    dup = c.post("/api/messages", json={"text": "pls share: help ajji Bellandur"}).json()
    assert dup["incident"] == 0  # same place, time, text: one incident
    r2 = c.post("/api/messages", json={"text": "water entering our street"}).json()
    assert r2["incident"] is None and r2["needs_review"]
    s = c.get("/api/state").json()
    assert s["live"] and s["review_total"] == 1 and "9845012345" not in str(s)
    inc = c.post(f"/api/review/{s['review'][0]['index']}/promote").json()
    assert inc["point"] is None  # no place in the text
    assert c.post(f"/api/incidents/{inc['id']}/edit", json={"place": "Atlantis"}).status_code == 422
    fixed = c.post(f"/api/incidents/{inc['id']}/edit", json={"place": "Varthur"}).json()
    assert fixed["point"] == [12.94, 77.74]
    assert c.post("/api/step", json={"minutes": 5}).status_code == 409  # real-time clock
    fb = (tmp_path / "fb.csv").read_text(encoding="utf-8")
    assert "promote" in fb and "Varthur" in fb


def test_telegram_bot(tmp_path: Path) -> None:
    session = live_session(tmp_path)
    sent: list[dict] = []

    def http(url: str, params: dict) -> dict:
        if url.endswith("getUpdates"):
            return {
                "ok": True,
                "result": [
                    {
                        "update_id": 5,
                        "message": {"chat": {"id": 42}, "text": "help, 3 people on the roof"},
                    },
                    {
                        "update_id": 6,
                        "message": {
                            "chat": {"id": 42},
                            "location": {"latitude": 12.94, "longitude": 77.74},
                        },
                    },
                    {"update_id": 7, "message": {"chat": {"id": 43}, "voice": {}}},
                    {"update_id": 8, "message": {"chat": {"id": 43}, "text": "/start"}},
                    {
                        "update_id": 9,
                        "message": {
                            "chat": {"id": 42},
                            "location": {"latitude": 12.97, "longitude": 77.60},
                        },
                    },
                    {
                        "update_id": 10,
                        "message": {
                            "chat": {"id": 42},
                            "location": {"latitude": 19.07, "longitude": 72.88},
                        },
                    },
                ],
            }
        sent.append(params)
        return {"ok": True}

    bot = TelegramBot(session, "TOKEN", http=http)
    n_messages = len(session.sim.f)
    assert bot.poll_once() == 6 and bot.offset == 11
    assert len(session.sim.f) == n_messages + 1  # /start and pins are not new messages
    inc = session.sim.incidents[0]
    w = session.sim.w
    # the second pin, within the hour, replaced the first: the sender's GPS wins (D47)
    assert inc.point is not None
    assert (
        abs(w.points_lat[inc.point] - 12.97) < 1e-9 and abs(w.points_lon[inc.point] - 77.60) < 1e-9
    )
    texts = [p["text"] for p in sent]
    assert "#0" in texts[0] and "location" in texts[0].lower()
    assert texts[1].startswith("Location added to request #0")
    assert "Voice notes" in texts[2]
    assert texts[3].startswith("CrisisLink flood help")
    assert texts[4].startswith("Location added to request #0")
    assert "outside the area" in texts[5] and "(Bengaluru)" in texts[5]
    assert "ಲೊಕೇಶನ್" in texts[1]  # Bengaluru: English + Kannada replies


def test_telegram_replies_follow_the_city(tmp_path: Path) -> None:
    session = live_session(tmp_path)
    session.city = load_config().city("chennai")
    bot = TelegramBot(session, "TOKEN", http=lambda url, params: {"ok": True})
    welcome = bot.say("welcome")
    assert "(Chennai)" in welcome and "ಲೊಕೇಶನ್" not in welcome  # no Kannada outside Karnataka
    assert bot._location(1, 12.97, 77.60).startswith("This location is outside")  # Bengaluru pin
    assert session.city_view()["name"] == "Chennai"


def test_city_switch_keeps_each_city(tmp_path: Path) -> None:
    from crisislink.api.app import Hub

    cfg = load_config()
    built = []

    def build(key: str) -> Session:
        built.append(key)
        s = live_session(tmp_path)
        s.city = cfg.city(key)
        return s

    hub = Hub({"bengaluru": live_session(tmp_path)}, "bengaluru", builder=build,
              cities={"bengaluru": "Bengaluru", "chennai": "Chennai"})  # fmt: skip
    c = TestClient(create_app(hub))
    assert (
        c.post("/api/messages", json={"text": "help, ajji stuck in Bellandur"}).json()["incident"]
        == 0
    )
    v = c.post("/api/city", json={"city": "chennai"}).json()
    assert v["active"] == "chennai" and built == ["chennai"]
    st = c.get("/api/state").json()
    assert st["city"]["name"] == "Chennai" and st["incidents"] == []  # its own incident list
    assert c.post("/api/city", json={"city": "mumbai"}).status_code == 404
    bot = TelegramBot(hub, "TOKEN", http=lambda url, params: {"ok": True})
    assert "(Chennai)" in bot.say("welcome")  # Telegram follows the dashboard's city
    c.post("/api/city", json={"city": "bengaluru"})
    assert len(c.get("/api/state").json()["incidents"]) == 1 and built == ["chennai"]
    assert c.get("/api/cities").json()["cities"][1]["loaded"]


def test_dashboard_files_are_revalidated(tmp_path: Path) -> None:
    c = TestClient(create_app(live_session(tmp_path)))
    assert c.get("/static/app.js").headers["cache-control"] == "no-cache"


def test_incident_view_speaks_plainly(tmp_path: Path) -> None:
    from crisislink.nlp.rules import vulnerable_label

    assert [vulnerable_label(w) for w in ("ಮಕ್ಕಳು", "ajji", "pregnant", "deaf")] == [
        "children", "elderly", "pregnant", "disabled",
    ]  # fmt: skip
    session = live_session(tmp_path)
    c = TestClient(create_app(session))
    c.post("/api/messages", json={"text": "help, ajji stuck in Bellandur"})
    inc = c.get("/api/state").json()["incidents"][0]
    assert inc["place"] == "bellandur" and inc["waiting"] >= 0 and "eta" in inc
    assert c.get("/api/state").json()["summary"]["messages_received"] == 1
