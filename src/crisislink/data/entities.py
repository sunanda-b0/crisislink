"""Gold entity marks for the Kannada messages (D32).

1. ``premark-entities``: the rule extractor (``crisislink.nlp.rules``) marks every message
   -> ``data/gold/entities_premarked.csv``.
2. One person checks each message's marks and answers ``ok``, or adds and removes marks
   -> ``data/gold/check/entity_check.csv`` (``message_id, action, type, text``).
3. ``entities-from-check`` applies the answers -> ``data/gold/entities.csv`` (final marks,
   with ``origin`` rule or checker) and ``evaluation/results/gold_entities.json``.

The checker starts from the rule marks, so the rules' scores on this set are biased upwards
(P2-5): use it to test other extractors (the Phase 3 model), not the rules.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from crisislink.data.gold import GoldError
from crisislink.nlp.rules import ENTITY_TYPES, extract, load_aliases

COLUMNS = ["message_id", "type", "start", "end", "text", "origin"]
ACTIONS = ("ok", "add", "remove")


def premark(msgs: pd.DataFrame, aliases_path: Path) -> pd.DataFrame:
    """Rule marks for every message (``message_id``, ``text`` columns)."""
    aliases = load_aliases(aliases_path)
    rows = [
        {
            "message_id": r.message_id,
            "type": e.type,
            "start": e.start,
            "end": e.end,
            "text": e.text,
            "origin": "rule",
        }  # fmt: skip
        for r in msgs.itertuples()
        for e in extract(r.text, aliases)
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


def read_entity_check(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [c for c in ("message_id", "action", "type", "text") if c not in df.columns]
    if missing:
        raise GoldError(f"{path.name}: missing columns {missing}")
    bad = df[~df["action"].isin(ACTIONS) | (df["action"].ne("ok") & ~df["type"].isin(ENTITY_TYPES))]
    if len(bad):
        raise GoldError(f"{path.name}: invalid rows {bad.index.tolist()}")
    return df


def _spans(text: str, needle: str) -> list[tuple[int, int]]:
    """Every occurrence of ``needle``; a Kannada needle runs on to the end of its word."""
    tail = r"[ಀ-೿]*" if needle and "ಀ" <= needle[-1] <= "೿" else ""
    pat = re.compile(rf"(?<![\wಀ-೿]){re.escape(needle)}{tail}", re.I)
    return [(m.start(), m.end()) for m in pat.finditer(text)]


def apply_check(
    msgs: pd.DataFrame, marks: pd.DataFrame, check: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Final marks: rule marks minus removals plus additions, and a summary report.

    ``remove`` drops every rule mark of that type whose text matches (case-insensitive).
    ``add`` marks every occurrence of the text in the message, unless it overlaps a mark.
    Messages without any answer are left out of the final set.
    """
    text = msgs.set_index("message_id")["text"]
    unknown = sorted(set(check["message_id"]) - set(text.index))
    if unknown:
        raise GoldError(f"answers for unknown messages: {unknown}")
    checked = set(check["message_id"])
    out = marks[marks["message_id"].isin(checked)].copy()
    problems: list[str] = []

    for r in check[check["action"] == "remove"].itertuples():
        hit = (
            (out["message_id"] == r.message_id)
            & (out["type"] == r.type)
            & (out["text"].str.lower() == r.text.lower())
        )
        if not hit.any():
            problems.append(f"{r.message_id}: nothing to remove for {r.type} {r.text!r}")
        out = out[~hit]

    added = []
    for r in check[check["action"] == "add"].itertuples():
        spans = _spans(text[r.message_id], r.text)
        if not spans:
            problems.append(f"{r.message_id}: {r.text!r} is not in the message")
        for s, e in spans:
            same = out[out["message_id"] == r.message_id]
            if ((same["start"] == s) & (same["end"] == e) & (same["type"] == r.type)).any():
                continue  # already marked exactly like this: keep the rule mark

            if ((same["start"] < e) & (same["end"] > s)).any():
                # replace an overlapping rule mark (e.g. a longer or retyped span)
                out = out[
                    ~((out["message_id"] == r.message_id) & (out["start"] < e) & (out["end"] > s))
                ]
            row = {"message_id": r.message_id, "type": r.type, "start": s, "end": e,
                   "text": text[r.message_id][s:e], "origin": "checker"}  # fmt: skip
            out = pd.concat([out, pd.DataFrame([row])], ignore_index=True)
            added.append(row)

    out = out.sort_values(["message_id", "start"]).reset_index(drop=True)
    rule_in_checked = marks[marks["message_id"].isin(checked)]
    kept = out[out["origin"] == "rule"]
    report = {
        "messages": int(len(text)),
        "checked": len(checked),
        "rule_marks": int(len(rule_in_checked)),
        "rule_marks_kept": int(len(kept)),
        "checker_added": len(added),
        "final_marks": int(len(out)),
        "final_by_type": out["type"].value_counts().sort_index().to_dict(),
        "rule_precision_biased": round(len(kept) / len(rule_in_checked), 3)
        if len(rule_in_checked)
        else None,
        "rule_recall_biased": round(len(kept) / len(out), 3) if len(out) else None,
        "note": "The checker started from the rule marks; rule scores here are biased (P2-5).",
        "problems": problems,
    }
    return out[COLUMNS], report
