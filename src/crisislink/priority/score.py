"""Explainable incident priority (spec Layer 5, configs/priority.yaml).

    priority = w_u * U + w_v * V + w_p * log(P + 1) / log(max_people + 1)
             + w_c * min(C, max_conf) / max_conf + w_w * min(T, max_wait) / max_wait

U  urgency: highest model probability among the incident's messages that the request
   is actionable (someone needs help now);
V  vulnerability: 1 when any message mentions children, elderly, pregnant, disabled or
   sick people (rule entities, VULNERABLE), else 0;
P  people: the largest people count in any message (reports of one family repeat the
   same number, so counts are not added); 1 when no count is given;
C  confirmations: number of reports merged into the incident;
T  waiting: minutes since the first report. It grows until the incident is served, so a
   low-priority request is never starved.

Every term lies in [0, 1] and the weights sum to 1, so the score is in [0, 1] and the
breakdown (one value per term) adds up to it.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

from crisislink.common.config import PriorityConfig
from crisislink.nlp.rules import Entity
from crisislink.preprocessing.clean import clean_text

TERMS = ("urgency", "vulnerability", "people", "confirmations", "waiting")
_NUM = re.compile(r"\d+")
MAX_PLAUSIBLE_PEOPLE = 500  # larger numbers are phone digits, years or flat numbers


@dataclass(frozen=True)
class IncidentFeatures:
    urgency: float
    vulnerable: bool
    people: int
    reports: int
    first_minute: float


def people_count(entities: Iterable[Entity]) -> int | None:
    """Largest number in the PEOPLE_COUNT marks ("ಮೂರು ಮಕ್ಕಳು" -> 3, "60 flats" -> 60)."""
    counts = [
        int(n)
        for e in entities
        if e.type == "PEOPLE_COUNT"
        for n in _NUM.findall(clean_text(e.text))
        if 0 < int(n) <= MAX_PLAUSIBLE_PEOPLE
    ]
    return max(counts) if counts else None


def incident_features(
    urgencies: list[float], entities: list[list[Entity]], minutes: list[float]
) -> IncidentFeatures:
    """Combine an incident's member messages (parallel lists, one item per message)."""
    if not urgencies:
        raise ValueError("an incident needs at least one message")
    counts = [c for ents in entities if (c := people_count(ents)) is not None]
    return IncidentFeatures(
        urgency=float(max(urgencies)),
        vulnerable=any(e.type == "VULNERABLE" for ents in entities for e in ents),
        people=max(counts) if counts else 1,
        reports=len(urgencies),
        first_minute=float(min(minutes)),
    )


def breakdown(f: IncidentFeatures, now: float, cfg: PriorityConfig) -> dict[str, float]:
    """Weighted term values (they sum to the score) plus ``score``."""
    w, n = cfg.weights, cfg.normalisation
    wait = max(0.0, now - f.first_minute)
    raw = {
        "urgency": min(max(f.urgency, 0.0), 1.0),
        "vulnerability": 1.0 if f.vulnerable else 0.0,
        "people": min(math.log(f.people + 1) / math.log(n.max_people + 1), 1.0),
        "confirmations": min(f.reports, n.max_confirmations) / n.max_confirmations,
        "waiting": min(wait, n.max_waiting_minutes) / n.max_waiting_minutes,
    }
    terms = {k: getattr(w, k) * raw[k] for k in TERMS}
    terms["score"] = sum(terms.values())
    return terms


def explain(terms: dict[str, float]) -> str:
    """One line for the dashboard: largest contributions first."""
    parts = sorted(((v, k) for k, v in terms.items() if k != "score"), reverse=True)
    return f"{terms['score']:.2f} = " + " + ".join(f"{k} {v:.2f}" for v, k in parts if v > 0)
