from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from crisislink.data.entities import apply_check, premark, read_entity_check
from crisislink.data.gold import GoldError
from crisislink.nlp.rules import extract, load_aliases

ALIASES = (["Bellandur lake", "Bellandur", "Hope Farm junction"], ["ಬೆಳ್ಳಂದೂರ"])


def found(text: str) -> list[tuple[str, str]]:
    return [(e.type, e.text) for e in extract(text, ALIASES)]


def test_phone_count_vulnerable_need() -> None:
    out = found("Naavu 5 jana, ibru makkalu. Food beku. Call 90000 00000")
    assert ("PEOPLE_COUNT", "5 jana") in out
    assert ("PEOPLE_COUNT", "ibru") in out
    assert ("VULNERABLE", "makkalu") in out
    assert ("NEED", "Food") in out
    assert ("PHONE", "90000 00000") in out


def test_kannada_words_keep_their_endings() -> None:
    out = found("ಬೆಳ್ಳಂದೂರಲ್ಲಿ ಅಜ್ಜಿಗೆ 85 ವರ್ಷ, ಮೂರು ಮಕ್ಕಳು. ಕುಡಿಯೋ ನೀರೂ ಇಲ್ಲ")
    assert ("LOCATION", "ಬೆಳ್ಳಂದೂರಲ್ಲಿ") in out
    assert ("VULNERABLE", "ಅಜ್ಜಿಗೆ") in out
    assert ("VULNERABLE", "85 ವರ್ಷ") in out
    # "ಮೂರು ಮಕ್ಕಳು": number is the count, the people word is vulnerable
    assert ("PEOPLE_COUNT", "ಮೂರು") in out and ("VULNERABLE", "ಮಕ್ಕಳು") in out
    assert ("NEED", "ಕುಡಿಯೋ ನೀರೂ") in out


def test_time_and_age_are_not_counts() -> None:
    out = found("8 ತಿಂಗಳ ಮಗು, 3 hours aagide, 7 months pregnancy")
    assert not [e for e in out if e[0] == "PEOPLE_COUNT"]
    assert ("VULNERABLE", "ಮಗು") in out


def test_longest_location_wins_and_no_overlaps() -> None:
    ents = extract("Bellandur lake hatra, Hope Farm junction", ALIASES)
    assert [e.text for e in ents if e.type == "LOCATION"] == [
        "Bellandur lake",
        "Hope Farm junction",
    ]
    for a, b in zip(ents, ents[1:], strict=False):
        assert a.end <= b.start


def test_load_aliases(tmp_path: Path) -> None:
    p = tmp_path / "aliases.csv"
    p.write_text(
        "place,kind,alias,script\nX,locality,Hoodi,latin\nX,locality,ಹೂಡಿ,kannada\n",
        encoding="utf-8",
    )
    assert load_aliases(p) == (["Hoodi"], ["ಹೂಡಿ"])


def test_apply_check(tmp_path: Path) -> None:
    aliases = tmp_path / "aliases.csv"
    aliases.write_text("place,kind,alias,script\nB,locality,Bellandur,latin\n", encoding="utf-8")
    msgs = pd.DataFrame(
        {
            "message_id": ["M1", "M2", "M3"],
            "text": [
                "Bellandur alli rescue team kalisi, ajji ide",
                "rescue team ge thanks",
                "Chennai inda call madi",
            ],
        }
    )
    marks = premark(msgs, aliases)
    check_csv = tmp_path / "check.csv"
    pd.DataFrame(
        [
            {"message_id": "M1", "action": "add", "type": "NEED", "text": "rescue team"},  # dup
            {"message_id": "M2", "action": "remove", "type": "NEED", "text": "Rescue Team"},
            {"message_id": "M3", "action": "add", "type": "LOCATION", "text": "Chennai"},
            {"message_id": "M3", "action": "add", "type": "NEED", "text": "missing words"},
        ]
    ).to_csv(check_csv, index=False)
    out, rep = apply_check(msgs, marks, read_entity_check(check_csv))
    got = {(r.message_id, r.type, r.text, r.origin) for r in out.itertuples()}
    assert ("M1", "NEED", "rescue team", "rule") in got  # already marked: kept as rule
    assert ("M1", "VULNERABLE", "ajji", "rule") in got
    assert not [g for g in got if g[0] == "M2"]
    assert ("M3", "LOCATION", "Chennai", "checker") in got
    assert rep["checked"] == 3 and rep["checker_added"] == 1
    assert rep["problems"] == ["M3: 'missing words' is not in the message"]
    assert rep["rule_precision_biased"] == pytest.approx(3 / 4, abs=1e-3)


def test_read_entity_check_rejects_bad_type(tmp_path: Path) -> None:
    p = tmp_path / "c.csv"
    pd.DataFrame([{"message_id": "M1", "action": "add", "type": "PLACE", "text": "x"}]).to_csv(
        p, index=False
    )
    with pytest.raises(GoldError):
        read_entity_check(p)
