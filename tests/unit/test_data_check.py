from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from crisislink.data.check import (
    SHEET_COLUMNS,
    agreement,
    cohen_kappa,
    load_gold_messages,
    make_check_sheets,
    read_check_sheet,
    read_returned_checks,
    write_agreement,
)
from crisislink.data.gold import GoldError

CATS = [
    "rescue",
    "medical",
    "food_water",
    "shelter",
    "infrastructure_damage",
    "missing_person",
    "other",
]


def cards() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "card_id": ["C001", "C002", "C003"],
            "actionable": ["True", "True", "False"],
            "category": ["rescue", "food_water", "other"],
        }
    )


def write_team(gold: Path) -> None:
    gold.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "message_id": ["T1-001", "T1-002", "T1-003", "F1-001"],
            "writer_id": ["team_1", "team_1", "team_1", "friend_1"],
            "card_id": ["C001", "C002", "C003", "C001"],
            "role": ["A", "A", "A", "B"],
            "text": ["boat beku", "oota illa", "praying", "ajji stuck"],
            "script": ["kannada_latin"] * 4,
        }
    ).to_csv(gold / "team_messages.csv", index=False)


def returned(path: Path, answers: dict[str, tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "No": i,
            "message_id": mid,
            "Message": "x",
            "Asking for help? (yes/no)": a,
            "Main need": c,
            "Notes": "",
        }
        for i, (mid, (a, c)) in enumerate(answers.items(), 1)
    ]
    pd.DataFrame(rows, columns=SHEET_COLUMNS).to_csv(path, index=False, encoding="utf-8-sig")


def test_cohen_kappa_known_values() -> None:
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
    # textbook example: po = 0.7, pe = 0.5 -> 0.4
    a = ["y"] * 5 + ["n"] * 5
    b = ["y"] * 4 + ["n"] + ["y"] * 2 + ["n"] * 3
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert math.isnan(cohen_kappa(["a", "a"], ["a", "a"]))


def test_load_gold_messages_joins_card_labels(tmp_path: Path) -> None:
    write_team(tmp_path)
    m = load_gold_messages(tmp_path, cards())
    assert len(m) == 4
    assert m.set_index("message_id").loc["F1-001", "card_category"] == "rescue"


def test_load_gold_messages_rejects_unknown_card(tmp_path: Path) -> None:
    write_team(tmp_path)
    with pytest.raises(GoldError, match="unknown cards"):
        load_gold_messages(tmp_path, cards()[cards()["card_id"] != "C003"])


def test_check_sheets_are_blind_and_shuffled(tmp_path: Path) -> None:
    write_team(tmp_path)
    m = load_gold_messages(tmp_path, cards())
    paths = make_check_sheets(m, ["C1", "C2"], tmp_path / "check", seed=1)
    a = pd.read_csv(paths[0], encoding="utf-8-sig", dtype=str, keep_default_na=False)
    b = pd.read_csv(paths[1], encoding="utf-8-sig", dtype=str, keep_default_na=False)
    assert list(a.columns) == SHEET_COLUMNS
    assert set(a["message_id"]) == set(m["message_id"]) == set(b["message_id"])
    assert "category" not in " ".join(a.columns).lower()  # card labels not shown
    assert (a["Asking for help? (yes/no)"] == "").all()
    with pytest.raises(GoldError):
        make_check_sheets(m, ["C1", "C1"], tmp_path / "check", seed=1)


def test_read_check_sheet_validates_answers(tmp_path: Path) -> None:
    p = tmp_path / "C1.csv"
    returned(
        p, {"T1-001": ("Yes", "Rescue"), "T1-002": ("maybe", "food_water"), "T1-003": ("no", "x")}
    )
    df, problems = read_check_sheet(p, CATS)
    assert list(df["message_id"]) == ["T1-001"]
    assert bool(df.iloc[0]["actionable"]) and df.iloc[0]["category"] == "rescue"
    assert len(problems) == 2


def test_agreement_end_to_end(tmp_path: Path) -> None:
    gold = tmp_path / "gold"
    write_team(gold)
    m = load_gold_messages(gold, cards())
    ret = gold / "check" / "returned"
    returned(
        ret / "C1.csv",
        {
            "T1-001": ("yes", "rescue"),
            "T1-002": ("yes", "food water"),
            "T1-003": ("no", "other"),
            "F1-001": ("yes", "rescue"),
        },
    )
    returned(
        ret / "C2.csv",
        {
            "T1-001": ("yes", "rescue"),
            "T1-002": ("yes", "shelter"),
            "T1-003": ("no", "other"),
        },
    )
    sheets, problems = read_returned_checks(ret, CATS)
    assert problems == []
    out, report = agreement(m, sheets)
    status = out.set_index("message_id")["label_status"]
    assert status.to_dict() == {
        "T1-001": "agreed",
        "T1-002": "disputed",
        "T1-003": "agreed",
        "F1-001": "unchecked",
    }
    final = out.set_index("message_id")
    assert final.loc["T1-001", "category"] == "rescue" and bool(final.loc["T1-001", "actionable"])
    assert pd.isna(final.loc["T1-002", "category"])  # disputed: no final label
    assert report["checked_by_both"] == 3 and report["agreed"] == 2
    assert report["kappa_actionable"] == 1.0
    assert report["agreed_labels_match_card"]["category"] == 1.0
    labels = write_agreement(out, report, gold, tmp_path / "results")
    assert labels.is_file() and (tmp_path / "results" / "gold_agreement.json").is_file()


def test_agreement_needs_two_sheets() -> None:
    with pytest.raises(GoldError, match="exactly two"):
        agreement(pd.DataFrame(), {"C1": pd.DataFrame()})


def test_card_labels_are_marked_unverified(tmp_path: Path) -> None:
    from crisislink.data.check import card_labels

    write_team(tmp_path)
    out = card_labels(load_gold_messages(tmp_path, cards())).set_index("message_id")
    assert (out["label_status"] == "card_unverified").all()
    assert bool(out.loc["T1-001", "actionable"]) and out.loc["T1-001", "category"] == "rescue"
    assert not bool(out.loc["T1-003", "actionable"])


def write_single(path: Path, rows: list[tuple[str, str, str]], checker: str = "team_1") -> None:
    pd.DataFrame(
        [
            {"message_id": m, "checker_id": checker, "actionable": a, "category": c}
            for m, a, c in rows
        ]
    ).to_csv(path, index=False, encoding="utf-8")


def test_single_check_confirms_and_disputes(tmp_path: Path) -> None:
    from crisislink.data.check import read_single_check, single_check

    write_team(tmp_path)
    m = load_gold_messages(tmp_path, cards())
    p = tmp_path / "single.csv"
    write_single(
        p,
        [
            ("T1-001", "True", "rescue"),
            ("T1-002", "True", "shelter"),
            ("T1-003", "False", "other"),
        ],
    )
    out, report = single_check(m, read_single_check(p, CATS))
    final = out.set_index("message_id")
    assert final["label_status"].to_dict() == {
        "T1-001": "confirmed",
        "T1-002": "disputed",
        "T1-003": "confirmed",
        "F1-001": "card_unverified",
    }
    # a disputed row keeps the card label; the checker's answer sits beside it
    assert final.loc["T1-002", "category"] == "food_water"
    assert final.loc["T1-002", "checker_team_1"] == "yes/shelter"
    assert final.loc["F1-001", "checker_team_1"] == ""
    assert report["checked"] == 3 and report["confirmed"] == 2
    assert report["checker_wrote"] == 3
    assert report["raw_agreement_actionable"] == 1.0
    assert report["disputes"] == [
        {"message_id": "T1-002", "card": "yes/food_water", "checker": "yes/shelter"}
    ]


def test_read_single_check_rejects_bad_files(tmp_path: Path) -> None:
    from crisislink.data.check import read_single_check

    p = tmp_path / "single.csv"
    write_single(p, [("T1-001", "True", "rescue"), ("T1-001", "False", "other")])
    with pytest.raises(GoldError, match="twice"):
        read_single_check(p, CATS)
    write_single(p, [("T1-001", "maybe", "rescue")])
    with pytest.raises(GoldError, match="invalid"):
        read_single_check(p, CATS)
    pd.DataFrame(
        {
            "message_id": ["a", "b"],
            "checker_id": ["x", "y"],
            "actionable": ["True", "True"],
            "category": ["rescue", "rescue"],
        }
    ).to_csv(p, index=False)
    with pytest.raises(GoldError, match="one checker"):
        read_single_check(p, CATS)
