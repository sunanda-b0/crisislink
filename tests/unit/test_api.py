from __future__ import annotations

import threading
from pathlib import Path

from fastapi.testclient import TestClient
from tests.unit.test_simulator import toy

from crisislink.api.app import Session, create_app


def client(tmp_path: Path) -> tuple[TestClient, Session]:
    sim = toy("optimised")
    sim.require_verification = True
    zones = {"type": "FeatureCollection", "features": []}
    session = Session(sim, zones, tmp_path / "feedback.csv", threading.Lock())
    return TestClient(create_app(session)), session


def test_state_step_and_verification(tmp_path: Path) -> None:
    c, session = client(tmp_path)
    assert c.get("/api/flood-zones").json()["features"] == []
    s = c.post("/api/step", json={"minutes": 15}).json()
    assert s["summary"]["awaiting_verification"] == 3
    assert s["summary"]["served"] == 0 and s["summary"]["teams_busy"] == 0  # nothing verified
    top = s["incidents"][0]
    assert top["priority"] >= s["incidents"][-1]["priority"]
    assert set(top["breakdown"]) == {
        "urgency",
        "vulnerability",
        "people",
        "confirmations",
        "waiting",
    }
    assert c.post(f"/api/incidents/{top['id']}/verify").json()["verified"]
    s = c.post("/api/step", json={"minutes": 120}).json()
    served = [i for i in s["incidents"] if i["status"] == "served"]
    assert [i["id"] for i in served] == [top["id"]]
    assert (tmp_path / "feedback.csv").read_text(encoding="utf-8").count("verify") >= 1
    assert "9845012345" not in str(s) and "XXXXXXXX45" in str(s)  # phones masked


def test_reject_edit_and_errors(tmp_path: Path) -> None:
    c, _ = client(tmp_path)
    c.post("/api/step", json={"minutes": 5})
    assert c.post("/api/incidents/0/reject").json()["status"] == "rejected"
    assert c.post("/api/incidents/1/edit", json={"people": 7}).json()["people"] == 7
    assert c.post("/api/incidents/1/edit", json={"category": "nonsense"}).status_code == 422
    assert c.post("/api/incidents/99/verify").status_code == 404
    assert c.post("/api/verify-all").json()["verified"] == 2  # 1 and 2; 0 is rejected
    rows = (tmp_path / "feedback.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("time_utc,message_id,text,action")
