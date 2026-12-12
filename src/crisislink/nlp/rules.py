"""Rule-based entity extraction (spec Layer 3, task C: "regex for phone numbers and counts").

Finds the spec's entity types in raw message text, with character offsets:

- ``PHONE``         Indian mobile numbers;
- ``PEOPLE_COUNT``  a number followed by a people word ("6 ಜನ", "naalku jana"), or a
                    people-count word on its own ("ಮೂವರು", "ibru");
- ``VULNERABLE``    elderly, children, pregnant and disabled people, and ages of 60+;
- ``NEED``          what is asked for (food, medicine, boat, ambulance, ...);
- ``LOCATION``      places from ``data/gazetteer/aliases.csv``.

``PERSON`` (for name masking) is not found by rules; the model in Phase 3 does that.

Span conventions (also the gold-set guideline, D32):
- Kannada words carry case endings, so a Kannada span is the whole word
  ("ಬೆಳ್ಳಂದೂರಲ್ಲಿ"). Latin spans are the name only ("Bellandur" in "Bellandur alli").
- "ಮೂರು ಮಕ್ಕಳು": ``PEOPLE_COUNT`` is the number, ``VULNERABLE`` the people word.
  Spans never overlap.

These rules are the pre-marker for the gold entity check, so their scores on that set are
biased upwards (P2-5).
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from crisislink.preprocessing.clean import NUMBER_WORDS

ENTITY_TYPES = ("LOCATION", "PEOPLE_COUNT", "VULNERABLE", "NEED", "PHONE", "PERSON")

_TOKEN = re.compile(r"[\wऀ-ॿಀ-೿‌‍+]+")
_PHONE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")
_AGE = re.compile(r"(?<!\d)([6-9]\d|1[01]\d)\s*\+?\s*(?:years?|yrs|age|ವರ್ಷ\w*|varsha\w*)", re.I)

# Token prefixes (Kannada words take endings) and whole Latin words.
PEOPLE_WORDS = ("ಜನ", "ಮಂದಿ", "ವರ್ಕರ್ಸ್", "ಕಾರ್ಮಿಕ", "jana", "people", "persons", "members",
                "workers", "families")  # fmt: skip
# A number followed by one of these is a time or age, not a head count ("8 ತಿಂಗಳ ಮಗು").
UNIT_WORDS = ("ತಿಂಗಳ", "ವರ್ಷ", "ಗಂಟೆ", "ದಿನ", "month", "year", "yrs", "hour", "day", "gante",
              "dina", "varsha", "minute", "metre", "meter", "km", "floor", "inch")  # fmt: skip
COUNT_WORDS = ("ಮೂವರು", "ಇಬ್ಬರ", "ನಾಲ್ವರು", "ಐವರು", "ibru", "ibbaru", "moovaru", "naalvaru")
VULNERABLE_KN = ("ಅಜ್ಜಿ", "ಅಜ್ಜ", "ತಾತ", "ಮಕ್ಕಳ", "ಮಗು", "ಮಗುವ", "ಗರ್ಭಿಣಿ", "ಕಿವುಡ", "ವಯಸ್ಸಾದ",
                 "ವೃದ್ಧ", "ಮುದುಕ", "ಅಂಗವಿಕಲ")  # fmt: skip
VULNERABLE_LATIN = ("ajji", "ajja", "thatha", "makkalu", "magu", "baby", "babies", "child",
                    "children", "kids", "kid", "pregnant", "pregnancy", "elderly", "disabled",
                    "wheelchair", "deaf", "blind", "bedridden", "infant")  # fmt: skip
# plain English label of a VULNERABLE word, for the dashboard (D53); first prefix wins
VULNERABLE_LABELS = (
    ("children", ("ಮಕ್ಕಳ", "ಮಗು", "makkal", "magu", "baby", "babies", "child", "kid", "infant")),
    ("elderly", ("ಅಜ್ಜ", "ತಾತ", "ವಯಸ್ಸಾದ", "ವೃದ್ಧ", "ಮುದುಕ", "ajj", "thatha", "elderly", "aged")),
    ("pregnant", ("ಗರ್ಭಿಣಿ", "pregnan")),
    ("disabled", ("ಕಿವುಡ", "ಅಂಗವಿಕಲ", "disabled", "wheelchair", "deaf", "blind", "bedridden")),
)


def vulnerable_label(word: str) -> str:
    w = word.lower()
    for label, prefixes in VULNERABLE_LABELS:
        if w.startswith(prefixes):
            return label
    return "elderly" if any(c.isdigit() for c in w) else w  # "75 years": an age of 60+


NEED_KN = ("ಊಟ", "ಮಾತ್ರೆ", "ಔಷಧ", "ಡಾಕ್ಟರ್", "ಆಂಬುಲೆನ್ಸ್", "ದೋಣಿ", "ಹಾಲು", "ಆಹಾರ")
NEED_LATIN = ("food", "oota", "medicine", "medicines", "tablets", "insulin", "inhaler", "doctor",
              "ambulance", "boat", "boats", "shelter", "generator", "oxygen", "dialysis", "milk",
              "blanket", "blankets", "tarpaulin", "transport", "tanker")  # fmt: skip
NEED_PHRASES = (
    "drinking water",
    "kudiyoke neeru",
    "ಕುಡಿಯೋ ನೀರ",
    "ಕುಡಿಯೋಕೆ ನೀರ",
    "rescue team",
    "medical help",
    "safe place",
    "relief camp",
    "first aid",
)

_ORDER = {"PHONE": 0, "LOCATION": 1, "PEOPLE_COUNT": 2, "VULNERABLE": 3, "NEED": 4}


@dataclass(frozen=True)
class Entity:
    type: str
    start: int
    end: int
    text: str


def _is_number(tok: str) -> bool:
    return tok.isdigit() or tok.lower() in NUMBER_WORDS


def _starts(tok: str, stems: tuple[str, ...]) -> bool:
    return any(tok.startswith(s) for s in stems)


@lru_cache(maxsize=4)
def load_aliases(path: Path) -> tuple[list[str], list[str]]:
    """Latin aliases (longest first) and Kannada stems from the gazetteer alias file."""
    latin, kannada = set(), set()
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            (latin if row["script"] == "latin" else kannada).add(row["alias"].strip())
    return sorted(latin, key=len, reverse=True), sorted(kannada, key=len, reverse=True)


def _phrase_spans(text: str, phrases, etype: str) -> list[Entity]:
    out = []
    for ph in phrases:
        # a phrase ending in Kannada runs on to the end of the word (case endings)
        tail = r"[\u0c80-\u0cff]*" if "\u0c80" <= ph[-1] <= "\u0cff" else r"(?!\w)"
        for m in re.finditer(rf"(?<!\w){re.escape(ph)}{tail}", text, re.I):
            out.append(Entity(etype, m.start(), m.end(), m.group(0)))
    return out


def extract(text: str, aliases: tuple[list[str], list[str]] | None = None) -> list[Entity]:
    """Entities in ``text``, sorted by position, never overlapping."""
    found: list[Entity] = [
        Entity("PHONE", m.start(), m.end(), m.group(0)) for m in _PHONE.finditer(text)
    ]
    latin_alias, kn_alias = aliases or ([], [])
    found += _phrase_spans(text, latin_alias, "LOCATION")
    toks = list(_TOKEN.finditer(text))
    for i, m in enumerate(toks):
        tok, low = m.group(0), m.group(0).lower()
        if kn_alias and _starts(tok, tuple(kn_alias)):
            found.append(Entity("LOCATION", m.start(), m.end(), tok))
        if _starts(low, COUNT_WORDS):
            found.append(Entity("PEOPLE_COUNT", m.start(), m.end(), tok))
        if _is_number(tok):
            nxt = toks[i + 1 : i + 3]  # allow one word in between ("5 chikka makkalu")
            for n in nxt:
                nt = n.group(0).lower()
                if _starts(nt, UNIT_WORDS):
                    break
                if _starts(nt, PEOPLE_WORDS):
                    found.append(
                        Entity("PEOPLE_COUNT", m.start(), n.end(), text[m.start() : n.end()])
                    )
                    break
                if _starts(nt, VULNERABLE_KN) or nt in VULNERABLE_LATIN:
                    found.append(Entity("PEOPLE_COUNT", m.start(), m.end(), tok))
                    break
        if _starts(tok, VULNERABLE_KN) or low in VULNERABLE_LATIN:
            found.append(Entity("VULNERABLE", m.start(), m.end(), tok))
        if _starts(tok, NEED_KN) or low in NEED_LATIN:
            found.append(Entity("NEED", m.start(), m.end(), tok))
    for m in _AGE.finditer(text):
        found.append(Entity("VULNERABLE", m.start(), m.end(), m.group(0)))
    found += _phrase_spans(text, NEED_PHRASES, "NEED")
    return _resolve(found)


def _resolve(found: list[Entity]) -> list[Entity]:
    """Drop overlaps: higher-ranked type first, then the longer span."""
    keep: list[Entity] = []
    for e in sorted(found, key=lambda e: (_ORDER.get(e.type, 9), -(e.end - e.start), e.start)):
        if all(e.end <= k.start or e.start >= k.end for k in keep):
            keep.append(e)
    return sorted(keep, key=lambda e: e.start)
