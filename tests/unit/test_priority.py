from __future__ import annotations

import pytest

from crisislink.common.config import load_config
from crisislink.nlp.rules import Entity
from crisislink.priority.score import (
    IncidentFeatures,
    breakdown,
    explain,
    incident_features,
    people_count,
)


def ent(t: str, text: str) -> Entity:
    return Entity(t, 0, len(text), text)


def test_people_count() -> None:
    assert people_count([ent("PEOPLE_COUNT", "ಮೂರು ಮಕ್ಕಳು")]) == 3
    assert people_count([ent("PEOPLE_COUNT", "naalku jana"), ent("PEOPLE_COUNT", "60 flats")]) == 60
    assert people_count([ent("PEOPLE_COUNT", "9876543210")]) is None
    assert people_count([ent("VULNERABLE", "2 kids")]) is None


def test_incident_features_combine_reports() -> None:
    second = [ent("PEOPLE_COUNT", "4 people"), ent("VULNERABLE", "ಅಜ್ಜಿ")]
    f = incident_features([0.2, 0.9], [[ent("PEOPLE_COUNT", "4 jana")], second], [30, 10])
    assert f == IncidentFeatures(urgency=0.9, vulnerable=True, people=4, reports=2, first_minute=10)
    with pytest.raises(ValueError):
        incident_features([], [], [])


def test_breakdown_sums_and_bounds() -> None:
    cfg = load_config().priority
    top = IncidentFeatures(1.0, True, 10_000, 99, 0)
    b = breakdown(top, now=10_000, cfg=cfg)
    assert b["score"] == pytest.approx(1.0)
    low = IncidentFeatures(0.0, False, 1, 1, 0)
    b0, b1 = breakdown(low, now=0, cfg=cfg), breakdown(low, now=90, cfg=cfg)
    assert b1["score"] > b0["score"]  # waiting raises priority
    assert sum(v for k, v in b1.items() if k != "score") == pytest.approx(b1["score"])
    assert explain(b1).startswith(f"{b1['score']:.2f} = ")
