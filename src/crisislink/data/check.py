"""Blind label check of the human-written gold messages (Phase 1b, D22 / D26).

Two people label every gold message on their own, without seeing the scenario-card
labels or each other's answers. Their agreement (Cohen's kappa) is reported, and the
final label is the one both gave. Messages where they disagree are listed for a third
look; card labels are only compared, never used to settle a disagreement.

Flow::

    make-check-sheets --checkers C1 C2   -> data/gold/check/C1.csv, C2.csv
    (checkers fill the last three columns, export as UTF-8 CSV to data/gold/check/returned/)
    check-agreement                      -> data/gold/gold_labels.csv
                                            evaluation/results/gold_agreement.json

With only one checker available (D30), ``single-check`` compares that person's blind answers
(``data/gold/check/single_check.csv``) with the card labels instead.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crisislink.data.gold import GoldError

YES, NO = "yes", "no"
SHEET_COLUMNS = ["No", "message_id", "Message", "Asking for help? (yes/no)", "Main need", "Notes"]
_ID = re.compile(r"^[A-Za-z0-9_-]+$")


def load_gold_messages(gold_dir: Path, cards: pd.DataFrame) -> pd.DataFrame:
    """All human-written gold messages with their card labels.

    Reads ``team_messages.csv`` (chat-collected) and, when present, ``gold_messages.csv``
    (from writer packs). Returns ``message_id, writer_id, card_id, role, text,
    card_actionable, card_category``.
    """
    frames = []
    team = gold_dir / "team_messages.csv"
    if team.is_file():
        frames.append(pd.read_csv(team, dtype=str, keep_default_na=False))
    packs = gold_dir / "gold_messages.csv"
    if packs.is_file():
        frames.append(pd.read_csv(packs, dtype=str, keep_default_na=False))
    if not frames:
        raise GoldError(f"no gold messages in {gold_dir}")
    cols = ["message_id", "writer_id", "card_id", "role", "text"]
    msgs = pd.concat([f[cols] for f in frames], ignore_index=True)
    if not msgs["message_id"].is_unique:
        raise GoldError("message_id is not unique across the gold files")
    labels = cards[["card_id", "actionable", "category"]].rename(
        columns={"actionable": "card_actionable", "category": "card_category"}
    )
    out = msgs.merge(labels, on="card_id", how="left", validate="many_to_one")
    if out["card_category"].isna().any():
        bad = sorted(out.loc[out["card_category"].isna(), "card_id"].unique())
        raise GoldError(f"messages point at unknown cards: {bad}")
    return out


def make_check_sheets(
    msgs: pd.DataFrame, checkers: list[str], out_dir: Path, seed: int
) -> list[Path]:
    """One blind sheet per checker: message text only, in a different order for each."""
    if len(set(checkers)) < 2:
        raise GoldError("need at least two different checkers")
    bad = [c for c in checkers if not _ID.match(c)]
    if bad:
        raise GoldError(f"checker ids may use letters, digits, _ and - only: {bad}")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, checker in enumerate(checkers):
        order = np.random.default_rng(seed + i).permutation(len(msgs))
        sheet = pd.DataFrame(
            {
                "No": range(1, len(msgs) + 1),
                "message_id": msgs["message_id"].to_numpy()[order],
                "Message": msgs["text"].to_numpy()[order],
                "Asking for help? (yes/no)": "",
                "Main need": "",
                "Notes": "",
            }
        )
        path = out_dir / f"{checker}.csv"
        sheet.to_csv(path, index=False, encoding="utf-8-sig")
        paths.append(path)
    return paths


def read_check_sheet(path: Path, categories: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """A returned sheet -> ``message_id, actionable, category, notes`` plus problems.

    ``actionable`` is True/False, ``category`` one of ``categories``; rows with a missing
    or invalid answer are dropped and listed in the problems.
    """
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise GoldError(
            f"{path.name} is not UTF-8. Export it again: Google Sheets 'Download > CSV', "
            "or Excel 'Save as > CSV UTF-8'."
        ) from exc
    missing = [c for c in SHEET_COLUMNS if c not in df.columns]
    if missing:
        raise GoldError(f"{path.name}: missing columns {missing}")
    problems: list[str] = []
    ans = df["Asking for help? (yes/no)"].str.strip().str.lower()
    cat = df["Main need"].str.strip().str.lower().str.replace(" ", "_").str.replace("/", "_")
    ok = pd.Series(True, index=df.index)
    for i in df.index:
        mid = df.at[i, "message_id"]
        if ans[i] not in (YES, NO):
            problems.append(f"{path.name} {mid}: 'Asking for help?' must be yes or no")
            ok[i] = False
        if cat[i] not in categories:
            problems.append(f"{path.name} {mid}: 'Main need' must be one of {categories}")
            ok[i] = False
    out = pd.DataFrame(
        {
            "message_id": df["message_id"].str.strip(),
            "actionable": ans == YES,
            "category": cat,
            "notes": df["Notes"].fillna("").str.strip(),
        }
    )[ok]
    return out.reset_index(drop=True), problems


def cohen_kappa(a: list[Any] | pd.Series, b: list[Any] | pd.Series) -> float:
    """Cohen's kappa for two raters' labels on the same items (nan if undefined)."""
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("raters must label the same items")
    n = len(a)
    if n == 0:
        return float("nan")
    labels = sorted(set(a) | set(b), key=str)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pe = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    if pe == 1:
        return float("nan")
    return (po - pe) / (1 - pe)


def agreement(
    msgs: pd.DataFrame, sheets: dict[str, pd.DataFrame]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Combine two checkers' answers into final labels and an agreement report."""
    if len(sheets) != 2:
        raise GoldError(f"need exactly two returned sheets, got {sorted(sheets)}")
    (c1, s1), (c2, s2) = sorted(sheets.items())
    both = s1.merge(s2, on="message_id", suffixes=("_1", "_2"))
    both = msgs.merge(both, on="message_id", how="left")
    done = both["actionable_1"].notna() & both["actionable_2"].notna()
    d = both[done]
    act_agree = d["actionable_1"] == d["actionable_2"]
    cat_agree = d["category_1"] == d["category_2"]
    agreed = act_agree & cat_agree

    out = both[["message_id", "writer_id", "card_id", "role", "text"]].copy()
    out["actionable"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
    out["category"] = pd.Series(pd.NA, index=out.index, dtype="string")
    idx = d.index[agreed]
    out.loc[idx, "actionable"] = d.loc[idx, "actionable_1"].astype(bool)
    out.loc[idx, "category"] = d.loc[idx, "category_1"]
    out["label_status"] = "unchecked"
    out.loc[d.index[agreed], "label_status"] = "agreed"
    out.loc[d.index[~agreed], "label_status"] = "disputed"
    out[f"checker_{c1}"] = both["actionable_1"].map({True: YES, False: NO}).fillna("") + (
        "/" + both["category_1"].fillna("")
    ).where(both["category_1"].notna(), "")
    out[f"checker_{c2}"] = both["actionable_2"].map({True: YES, False: NO}).fillna("") + (
        "/" + both["category_2"].fillna("")
    ).where(both["category_2"].notna(), "")

    card_act = d["card_actionable"].str.lower() == "true"
    agreed_rows = d[agreed]
    report = {
        "checkers": [c1, c2],
        "messages": len(msgs),
        "checked_by_both": int(done.sum()),
        "kappa_actionable": round(cohen_kappa(d["actionable_1"], d["actionable_2"]), 3),
        "kappa_category": round(cohen_kappa(d["category_1"], d["category_2"]), 3),
        "raw_agreement_actionable": round(float(act_agree.mean()), 3) if len(d) else None,
        "raw_agreement_category": round(float(cat_agree.mean()), 3) if len(d) else None,
        "agreed": int(agreed.sum()),
        "disputed": int((~agreed).sum()),
        "agreed_labels_match_card": {
            "actionable": round(float((agreed_rows["actionable_1"] == card_act[agreed]).mean()), 3)
            if len(agreed_rows)
            else None,
            "category": round(
                float((agreed_rows["category_1"] == agreed_rows["card_category"]).mean()), 3
            )
            if len(agreed_rows)
            else None,
        },
    }
    return out, report


def read_returned_checks(
    returned_dir: Path, categories: list[str]
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Every ``<checker>.csv`` in ``returned_dir`` -> answers per checker, plus problems."""
    sheets, problems = {}, []
    for path in sorted(returned_dir.glob("*.csv")):
        df, probs = read_check_sheet(path, categories)
        sheets[path.stem] = df
        problems.extend(probs)
    return sheets, problems


def write_agreement(out: pd.DataFrame, report: dict[str, Any], gold_dir: Path, results: Path):
    """Write ``gold_labels.csv`` and ``gold_agreement.json``."""
    labels_path = gold_dir / "gold_labels.csv"
    out.to_csv(labels_path, index=False, encoding="utf-8")
    results.mkdir(parents=True, exist_ok=True)
    (results / "gold_agreement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return labels_path


def read_single_check(path: Path, categories: list[str]) -> pd.DataFrame:
    """Answers from the one-person chat check (D30): ``message_id, checker_id, actionable,
    category``."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    need = ["message_id", "checker_id", "actionable", "category"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise GoldError(f"{path.name}: missing columns {missing}")
    if not df["message_id"].is_unique:
        raise GoldError(f"{path.name}: a message was answered twice")
    if df["checker_id"].nunique() != 1:
        raise GoldError(
            f"{path.name}: expected one checker, got {sorted(df['checker_id'].unique())}"
        )
    bad_act = ~df["actionable"].isin(["True", "False"])
    bad_cat = ~df["category"].isin(categories)
    if bad_act.any() or bad_cat.any():
        raise GoldError(
            f"{path.name}: invalid answers for {list(df.loc[bad_act | bad_cat, 'message_id'])}"
        )
    df["actionable"] = df["actionable"] == "True"
    return df[need]


def single_check(msgs: pd.DataFrame, answers: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare one blind checker with the card labels (D30).

    The card is treated as the second rater. Where the checker and the card agree on both
    fields the label is ``confirmed``; otherwise it is ``disputed``. A disputed row keeps the
    card label (one person's reading does not override the card), and the checker's answer
    is kept beside it so results can be reported on confirmed rows only.
    """
    checker = str(answers["checker_id"].iloc[0])
    both = msgs.merge(answers.drop(columns="checker_id"), on="message_id", how="left")
    done = both["actionable"].notna()
    card_act = both["card_actionable"].str.lower() == "true"
    d = both[done]
    chk_act = d["actionable"].astype(bool)
    act_agree = chk_act == card_act[done]
    cat_agree = d["category"] == d["card_category"]
    agreed = act_agree & cat_agree

    out = both[["message_id", "writer_id", "card_id", "role", "text"]].copy()
    out["actionable"] = card_act.astype("boolean")
    out["category"] = both["card_category"].astype("string")
    out["label_status"] = "card_unverified"
    out.loc[d.index[agreed], "label_status"] = "confirmed"
    out.loc[d.index[~agreed], "label_status"] = "disputed"
    out[f"checker_{checker}"] = both["actionable"].map({True: YES, False: NO}).fillna("") + (
        "/" + both["category"].fillna("")
    ).where(done, "")

    writers = both.loc[done, "writer_id"]
    by_writer = {
        w: {
            "checked": int((writers == w).sum()),
            "agree_both": round(float(agreed[writers == w].mean()), 3),
        }
        for w in sorted(writers.unique())
    }
    disputed = d[~agreed]
    report = {
        "method": "one blind checker vs scenario-card labels (D30)",
        "checker": checker,
        "checker_wrote": int((msgs["writer_id"] == checker).sum()),
        "messages": len(msgs),
        "checked": int(done.sum()),
        "raw_agreement_actionable": round(float(act_agree.mean()), 3),
        "raw_agreement_category": round(float(cat_agree.mean()), 3),
        "kappa_actionable": round(cohen_kappa(chk_act, card_act[done]), 3),
        "kappa_category": round(cohen_kappa(d["category"], d["card_category"]), 3),
        "confirmed": int(agreed.sum()),
        "disputed": int((~agreed).sum()),
        "by_writer": by_writer,
        "disputes": [
            {
                "message_id": r.message_id,
                "card": f"{'yes' if str(r.card_actionable).lower() == 'true' else 'no'}"
                f"/{r.card_category}",
                "checker": f"{'yes' if r.actionable else 'no'}/{r.category}",
            }
            for r in disputed.itertuples()
        ],
    }
    return out, report


def card_labels(msgs: pd.DataFrame) -> pd.DataFrame:
    """Gold labels taken from the scenario cards, marked as not checked by people (D29).

    Same columns as the ``agreement`` output, so a later blind check can replace them.
    """
    out = msgs[["message_id", "writer_id", "card_id", "role", "text"]].copy()
    out["actionable"] = (msgs["card_actionable"].str.lower() == "true").astype("boolean")
    out["category"] = msgs["card_category"].astype("string")
    out["label_status"] = "card_unverified"
    return out
