from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from crisislink.data.gold import (
    CARD_COLUMNS,
    PACK_COLUMNS,
    TYPED_AS,
    GoldError,
    assign_packs,
    collect,
    load_cards,
    summary,
    write_packs,
)

CATS = [
    "rescue",
    "medical",
    "food_water",
    "shelter",
    "infrastructure_damage",
    "missing_person",
    "other",
]


def card(cid: str, category: str = "rescue", role_b: str = "", **kw) -> dict:
    row = dict.fromkeys(CARD_COLUMNS, "")
    row.update(
        card_id=cid,
        category=category,
        actionable="true" if category != "other" else "false",
        locality="Varthur",
        situation=f"situation {cid}",
        minute="10",
        role_b=role_b,
        minute_b="20" if role_b else "",
    )
    row.update(kw)
    return row


def write_cards(path: Path, rows: list[dict]) -> Path:
    pd.DataFrame(rows, columns=CARD_COLUMNS).to_csv(path, index=False, encoding="utf-8")
    return path


@pytest.fixture
def cards(tmp_path: Path) -> pd.DataFrame:
    rows = [card(f"C{i:03d}", role_b=f"neighbour {i}") for i in range(1, 7)]
    rows += [card(f"C{i:03d}", category="other") for i in range(7, 11)]
    rows.append(card("C011", near_of="C001"))
    return load_cards(write_cards(tmp_path / "cards.csv", rows), CATS)


# --------------------------------------------------------------------------- cards


def test_project_cards_are_valid(cfg, repo_root: Path) -> None:
    real = load_cards(
        repo_root / "data" / "gold" / "scenario_cards.csv", cfg.label_mapping.categories
    )
    assert len(real) == 100
    assert (real["role_b"] != "").sum() >= 50
    assert set(real["category"]) == set(cfg.label_mapping.categories)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"category": "food"}, "unknown category"),
        ({"actionable": "yes"}, "actionable"),
        ({"minute": ""}, "minute is required"),
        ({"role_b": "x", "minute_b": ""}, "go together"),
        ({"role_b": "x", "minute_b": "5"}, "before minute"),
        ({"near_of": "C999"}, "near_of"),
        ({"card_id": "17"}, "C001"),
    ],
)
def test_bad_cards_rejected(tmp_path: Path, change: dict, message: str) -> None:
    path = write_cards(tmp_path / "c.csv", [card("C001", **change), card("C002")])
    with pytest.raises(GoldError, match=message):
        load_cards(path, CATS)


# --------------------------------------------------------------------------- packs


def test_assign_packs_splits_pairs_and_balances(cards: pd.DataFrame) -> None:
    a = assign_packs(cards, ["W1", "W2", "W3"], seed=1)
    assert len(a) == 6 * 2 + 5  # paired cards appear twice
    pairs = a[a["card_id"].isin([f"C{i:03d}" for i in range(1, 7)])]
    assert (pairs.groupby("card_id")["writer_id"].nunique() == 2).all()
    sizes = a.groupby("writer_id").size()
    assert sizes.max() - sizes.min() <= 1
    b_rows = a[a["role"] == "B"]
    assert b_rows["situation"].str.startswith("neighbour").all()
    for _, part in a.groupby("writer_id"):
        assert sorted(part["order"]) == list(range(1, len(part) + 1))


def test_assign_packs_is_seeded(cards: pd.DataFrame) -> None:
    one = assign_packs(cards, ["W1", "W2"], seed=7)
    assert one.equals(assign_packs(cards, ["W1", "W2"], seed=7))
    assert not one.equals(assign_packs(cards, ["W1", "W2"], seed=8))


@pytest.mark.parametrize("writers", [["W1"], ["W1", "W1"], ["W1", "bad id"]])
def test_assign_packs_rejects_bad_writers(cards: pd.DataFrame, writers: list[str]) -> None:
    with pytest.raises(GoldError):
        assign_packs(cards, writers, seed=1)


def test_write_packs_has_bom_and_blank_columns(cards: pd.DataFrame, tmp_path: Path) -> None:
    a = assign_packs(cards, ["W1", "W2"], seed=1)
    paths = write_packs(a, tmp_path / "packs")
    assert {p.name for p in paths} == {"W1.csv", "W2.csv"}
    raw = (tmp_path / "packs" / "W1.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM so Excel shows Kannada
    sheet = pd.read_csv(tmp_path / "packs" / "W1.csv", encoding="utf-8-sig", keep_default_na=False)
    assert list(sheet.columns) == PACK_COLUMNS
    assert (sheet["Your message"] == "").all()
    assert (tmp_path / "packs" / "assignment.csv").is_file()


# --------------------------------------------------------------------------- collection


def fill(
    pack: Path, out: Path, messages: dict[str, tuple[str, str]], encoding: str = "utf-8-sig"
) -> None:
    sheet = pd.read_csv(pack, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    for i, code in enumerate(sheet["Code"]):
        if code in messages:
            sheet.loc[i, "Your message"], sheet.loc[i, "Typed as (1-5)"] = messages[code]
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(out, index=False, encoding=encoding)


def test_collect_merges_labels_and_reports_problems(cards: pd.DataFrame, tmp_path: Path) -> None:
    a = assign_packs(cards, ["W1", "W2"], seed=3)
    write_packs(a, tmp_path / "packs")
    w1 = a[a["writer_id"] == "W1"]["code"].tolist()
    w2 = a[a["writer_id"] == "W2"]["code"].tolist()
    msgs1 = {code: ("ನೀರು ಬರ್ತಿದೆ, pls help", "3") for code in w1}
    msgs1[w1[0]] = ("neeru jaasti aagide", "9")  # bad typed-as value
    fill(tmp_path / "packs" / "W1.csv", tmp_path / "returned" / "W1.csv", msgs1)
    fill(tmp_path / "packs" / "W2.csv", tmp_path / "returned" / "W2.csv", {w2[0]: ("help", "5")})

    gold, problems = collect(tmp_path / "returned", cards, a)
    assert len(gold) == (len(w1) - 1) + 1
    assert any("must be 1-5" in p for p in problems)
    assert any(p.startswith("W2:") and "blank" in p for p in problems)
    row = gold[gold["writer_id"] == "W1"].iloc[0]
    assert row["typed_as"] == "kannada_english_mix"
    assert row["text"] == "ನೀರು ಬರ್ತಿದೆ, pls help"  # Kannada survives the round trip
    assert row["message_id"] == f"W1-{row['code']}"
    assert row["label_status"] == "card" and row["entities"] == "[]"
    b = gold[gold["role"] == "B"]
    if len(b):  # role B uses minute_b
        assert (b["minute"] == 20).all()


def test_collect_rejects_non_utf8(cards: pd.DataFrame, tmp_path: Path) -> None:
    a = assign_packs(cards, ["W1", "W2"], seed=3)
    write_packs(a, tmp_path / "packs")
    (tmp_path / "returned").mkdir()
    (tmp_path / "returned" / "W1.csv").write_bytes("No,Code\n1,C001-A,\xe9\n".encode("latin-1"))
    with pytest.raises(GoldError, match="UTF-8"):
        collect(tmp_path / "returned", cards, a)


def test_collect_needs_returned_sheets(cards: pd.DataFrame, tmp_path: Path) -> None:
    (tmp_path / "returned").mkdir()
    with pytest.raises(GoldError, match="no returned sheets"):
        collect(tmp_path / "returned", cards, assign_packs(cards, ["W1", "W2"], seed=1))


def test_summary_counts_pairs_and_kannada(cards: pd.DataFrame, tmp_path: Path) -> None:
    a = assign_packs(cards, ["W1", "W2"], seed=3)
    write_packs(a, tmp_path / "packs")
    for w in ["W1", "W2"]:
        codes = a[a["writer_id"] == w]["code"]
        fill(
            tmp_path / "packs" / f"{w}.csv",
            tmp_path / "returned" / f"{w}.csv",
            {c: ("msg", "1" if w == "W1" else "5") for c in codes},
        )
    gold, problems = collect(tmp_path / "returned", cards, a)
    s = summary(gold)
    assert not problems
    assert s["messages"] == len(a) and s["duplicate_pairs"] == 6
    assert 0 < s["kannada_share"] < 1


def test_project_role_b_texts_stand_alone(cfg, repo_root: Path) -> None:
    """A role-B writer sees only their own text, so it must say where it happens."""
    real = load_cards(
        repo_root / "data" / "gold" / "scenario_cards.csv", cfg.label_mapping.categories
    )
    paired = real[(real["role_b"] != "") & (real["locality"] != "")]
    missing = [
        r.card_id
        for r in paired.itertuples()
        if r.locality.lower() not in r.role_b.lower() and r.landmark.lower() not in r.role_b.lower()
    ]
    assert not missing, f"role_b text names neither locality nor landmark: {missing}"


def test_project_team_messages_are_consistent(cfg, repo_root: Path) -> None:
    """Chat-collected messages point at real cards, and no writer has both roles of a card."""
    real = load_cards(
        repo_root / "data" / "gold" / "scenario_cards.csv", cfg.label_mapping.categories
    )
    msgs = pd.read_csv(
        repo_root / "data" / "gold" / "team_messages.csv", dtype=str, keep_default_na=False
    )
    assert msgs["message_id"].is_unique
    assert set(msgs["card_id"]) <= set(real["card_id"])
    assert set(msgs["role"]) <= {"A", "B"}
    assert set(msgs["script"]) <= set(TYPED_AS.values())
    assert (msgs["text"].str.strip() != "").all()
    assert not msgs.duplicated(["writer_id", "card_id"]).any()
    has_b = set(real.loc[real["role_b"] != "", "card_id"])
    assert set(msgs.loc[msgs["role"] == "B", "card_id"]) <= has_b
