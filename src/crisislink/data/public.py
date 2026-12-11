"""Unify the public datasets into one labelled table (Phase 1).

Output: ``data/processed/public.parquet``, one row per message, with columns

==============  ===========================================================================
id              stable row id (``crisislext26:<tweet id>``, ``humaid:<split>:<row>``)
source          dataset key (``humaid``, ``crisislext26``)
event           disaster event, when the source gives it
split           ``train`` / ``dev`` / ``test``
text            tweet text, unchanged (cleaning is Phase 2)
source_label    original labels, ``field=label`` joined by `` | ``
actionable      task A label: True / False / <NA> (unknown, masked in training)
category        task B label: a CrisisLink category or <NA>
weak_category   keyword-rule need type for actionable rows without a category (weak label)
informative     auxiliary label: True / False / <NA>
lossy           the label mapping lost information for this row
==============  ===========================================================================

Exact duplicates (same text after removing ``RT @user:``, URLs, mentions, case and
punctuation) are removed across both sources. When copies sit in different splits the
test copy is kept, then dev, so no test message also appears in training.
A JSON report of what was dropped is written next to the table.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crisislink.common.config import Config, DatasetSpec, SourceMapping, WeakCategoryConfig
from crisislink.common.logging_setup import get_logger

log = get_logger(__name__)

COLUMNS = [
    "id",
    "source",
    "event",
    "split",
    "text",
    "source_label",
    "actionable",
    "category",
    "weak_category",
    "informative",
    "lossy",
]
SPLIT_RANK = {"test": 0, "dev": 1, "train": 2}


class UnmappedLabelError(ValueError):
    """A source label has no rule in ``configs/label_mapping.yaml``."""


# --------------------------------------------------------------------------- readers


def read_humaid(raw_dir: Path) -> pd.DataFrame:
    """HumAID-all parquet files -> columns ``id, event, split, text, class_label``."""
    frames = []
    for split, fname in [("train", "train"), ("dev", "validation"), ("test", "test")]:
        df = pd.read_parquet(raw_dir / "humaid" / f"{fname}.parquet")
        df = df.rename(columns={"tweet_text": "text"})
        df["split"] = split
        df["id"] = [f"humaid:{split}:{i}" for i in range(len(df))]
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["event"] = pd.NA  # the all-events release has no event column
    return out[["id", "event", "split", "text", "class_label"]]


def read_disaster_response(raw_dir: Path, fields: list[str]) -> pd.DataFrame:
    """Figure Eight Disaster Response Messages -> ``id, event, split, text`` + label fields.

    ``text`` is the English message (the dataset's translation of the original SMS /
    tweet / news text). Label columns are 0/1 (``related`` also 2 = maybe), read as strings
    so they match the keys in ``configs/label_mapping.yaml``.
    """
    frames = []
    for split, fname in [("train", "train"), ("dev", "validation"), ("test", "test")]:
        df = pd.read_parquet(raw_dir / "disaster_response" / f"{fname}.parquet")
        df = df.rename(columns={"message": "text"})
        df["split"] = split
        df["id"] = [f"disaster_response:{split}:{i}" for i in range(len(df))]
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["event"] = pd.NA  # no event column; messages are mostly from the 2010 Haiti earthquake
    for f in fields:
        out[f] = out[f].astype(str)
    return out[["id", "event", "split", "text", *fields]]


def read_crisislext26(raw_dir: Path, spec: DatasetSpec, seed: int) -> pd.DataFrame:
    """CrisisLexT26 zip -> columns ``id, event, split, text, informativeness, information_type``.

    Read straight from the archive (nothing is extracted). Events in ``spec.test_events``
    form the test split; ``spec.dev_fraction`` of the remaining rows (seeded) form dev.
    """
    zpath = raw_dir / spec.files[0].path
    frames = []
    with zipfile.ZipFile(zpath) as zf:
        for name in sorted(zf.namelist()):
            if name.startswith("__MACOSX") or not name.endswith("-tweets_labeled.csv"):
                continue
            event = name.split("/")[-2]
            df = pd.read_csv(
                io.BytesIO(zf.read(name)), dtype=str, encoding="utf-8", encoding_errors="replace"
            )
            df.columns = [c.strip() for c in df.columns]
            df["event"] = event
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no *-tweets_labeled.csv files in {zpath}")
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(
        columns={
            "Tweet ID": "tweet_id",
            "Tweet Text": "text",
            "Informativeness": "informativeness",
            "Information Type": "information_type",
        }
    )
    for col in ["informativeness", "information_type", "text"]:
        df[col] = df[col].str.strip()
    df["id"] = "crisislext26:" + df["tweet_id"].str.strip().str.strip("'")

    unknown_events = set(spec.test_events) - set(df["event"])
    if unknown_events:
        raise ValueError(f"crisislext26 test_events not in the data: {sorted(unknown_events)}")
    df["split"] = np.where(df["event"].isin(spec.test_events), "test", "train")
    if spec.dev_fraction:
        rng = np.random.default_rng(seed)
        train_idx = df.index[df["split"] == "train"].to_numpy()
        n_dev = round(len(train_idx) * spec.dev_fraction)
        df.loc[rng.choice(train_idx, size=n_dev, replace=False), "split"] = "dev"
    return df[["id", "event", "split", "text", "informativeness", "information_type"]]


# --------------------------------------------------------------------------- mapping


def apply_mapping(df: pd.DataFrame, source: str, mapping: SourceMapping) -> pd.DataFrame:
    """Add CrisisLink labels to ``df`` using the rules for ``source``.

    Rows whose label rule says ``drop`` are removed. Two fields giving different values
    for ``actionable`` or ``informative`` is a configuration error. Different categories
    are an error too, unless the source sets ``category_priority`` (multi-label sources):
    then the highest-priority category wins, and the row is marked lossy when two
    categories other than ``other`` competed.

    Raises:
        UnmappedLabelError: a label value has no rule (lists every unmapped value).
    """
    missing: dict[str, list[str]] = {}
    for field, rules in mapping.fields.items():
        values = set(df[field].dropna().unique()) - set(rules)
        if df[field].isna().any():
            values.add("<empty>")
        if values:
            missing[field] = sorted(values)
    if missing:
        raise UnmappedLabelError(
            f"{source}: labels without a rule in configs/label_mapping.yaml: {missing}"
        )

    out = df.copy()
    drop = pd.Series(False, index=out.index)
    lossy = pd.Series(False, index=out.index)
    priority = mapping.category_priority
    single_keys = (
        ("actionable", "informative") if priority else ("actionable", "category", "informative")
    )
    labels: dict[str, pd.Series] = {
        k: pd.Series(pd.NA, index=out.index, dtype="object")
        for k in ("actionable", "category", "informative")
    }
    category_candidates: list[pd.Series] = []
    for field, rules in mapping.fields.items():
        col = out[field]
        drop |= col.map(lambda v, r=rules: r[v].drop)
        lossy |= col.map(lambda v, r=rules: r[v].lossy)
        if priority:
            category_candidates.append(col.map(lambda v, r=rules: r[v].category))
        for key in single_keys:
            current = labels[key]
            new = col.map(lambda v, r=rules, k=key: getattr(r[v], k))
            both = (current.notna() & new.notna()).to_numpy(dtype=bool)
            if both.any() and (current[both] != new[both]).any():
                raise ValueError(f"{source}: fields disagree on {key!r} for some rows")
            labels[key] = current.where(current.notna(), new)

    if priority:
        rank = {cat: i for i, cat in enumerate(priority)}
        cands = pd.concat(category_candidates, axis=1)
        ranks = cands.apply(lambda c: c.map(rank))
        best = ranks.min(axis=1)
        labels["category"] = best.map(lambda r: priority[int(r)] if pd.notna(r) else pd.NA)
        specific = cands.apply(lambda row: len({c for c in row if pd.notna(c)} - {"other"}), axis=1)
        lossy |= specific > 1

    out["actionable"] = labels["actionable"].astype("boolean")
    out["informative"] = labels["informative"].astype("boolean")
    out["category"] = labels["category"].astype("string")
    out["lossy"] = lossy.astype(bool)
    out["source"] = source
    out["source_label"] = out[list(mapping.fields)].apply(
        lambda row: " | ".join(f"{f}={row[f]}" for f in mapping.fields), axis=1
    )
    return out.loc[~drop].reset_index(drop=True)


def _keyword_pattern(words: list[str]) -> re.Pattern[str]:
    alternatives = "|".join(re.escape(w.lower()) for w in sorted(words, key=len, reverse=True))
    return re.compile(rf"(?<!\w)(?:{alternatives})")


def assign_weak_category(df: pd.DataFrame, weak: WeakCategoryConfig | None) -> pd.DataFrame:
    """Set ``weak_category`` for actionable rows with no category, by keyword rules."""
    out = df.copy()
    out["weak_category"] = pd.Series(pd.NA, index=out.index, dtype="string")
    if weak is None:
        return out
    target = out["actionable"].fillna(False).astype(bool) & out["category"].isna()
    if not target.any():
        return out
    patterns = {cat: _keyword_pattern(words) for cat, words in weak.keywords.items()}
    texts = out.loc[target, "text"].str.lower()

    def pick(text: str) -> Any:
        hits = [cat for cat, pat in patterns.items() if pat.search(text)]
        return hits[0] if len(hits) == 1 else pd.NA

    out.loc[target, "weak_category"] = texts.map(pick).astype("string")
    return out


# --------------------------------------------------------------------------- dedup

_RT = re.compile(r"^\s*rt\s+@\w+:?\s*", re.IGNORECASE)
_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION = re.compile(r"@\w+")
_NON_WORD = re.compile(r"[\W_]+", re.UNICODE)


def dedup_key(text: str) -> str:
    """Normalised text for exact-duplicate detection (retweets, copies with other links)."""
    t = _RT.sub("", text or "")
    t = _URL.sub(" ", t)
    t = _MENTION.sub(" ", t)
    return _NON_WORD.sub(" ", t.lower()).strip()


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Drop empty texts and exact duplicates; keep the test copy, then dev, then train."""
    out = df.copy()
    out["_key"] = out["text"].fillna("").map(dedup_key)
    empty = out["_key"] == ""
    out = out.loc[~empty]
    out["_rank"] = out["split"].map(SPLIT_RANK)
    out = out.sort_values(["_rank", "source", "id"], kind="stable")
    dup = out.duplicated("_key", keep="first")
    dropped = out.loc[dup]
    report = {
        "empty_text_dropped": int(empty.sum()),
        "duplicates_dropped": int(dup.sum()),
        "duplicates_dropped_by_source_split": {
            f"{s}/{sp}": int(n)
            for (s, sp), n in dropped.groupby(["source", "split"]).size().items()
        },
    }
    out = out.loc[~dup].drop(columns=["_key", "_rank"])
    return out.sort_values("id", kind="stable").reset_index(drop=True), report


# --------------------------------------------------------------------------- pipeline


def build_public(cfg: Config) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read, label-map and deduplicate every configured public dataset."""
    raw_dir = cfg.path("data") / "raw"
    lm = cfg.label_mapping
    readers = {
        "humaid": lambda spec: read_humaid(raw_dir),
        "crisislext26": lambda spec: read_crisislext26(raw_dir, spec, cfg.app.seed),
        "disaster_response": lambda spec: read_disaster_response(
            raw_dir, list(lm.sources["disaster_response"].fields)
        ),
    }
    frames, report = [], {"sources": {}}
    for name, spec in cfg.app.datasets.items():
        if name not in readers:
            raise KeyError(f"no reader for dataset {name!r}")
        if name not in lm.sources:
            raise KeyError(f"dataset {name!r} has no entry in configs/label_mapping.yaml")
        raw = readers[name](spec)
        mapped = apply_mapping(raw, name, lm.sources[name])
        report["sources"][name] = {"rows_read": len(raw), "rows_after_drop": len(mapped)}
        frames.append(mapped)
    df = pd.concat(frames, ignore_index=True)
    df = assign_weak_category(df, lm.weak_category)
    df, dedup_report = deduplicate(df)
    report.update(dedup_report)
    report["rows_final"] = len(df)
    return df[COLUMNS], report


def prepare_public(cfg: Config) -> Path:
    """Build the table and write ``data/processed/public.parquet`` plus its report."""
    df, report = build_public(cfg)
    out_dir = cfg.path("data") / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "public.parquet"
    df.to_parquet(path, index=False)
    (out_dir / "public_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("wrote %s (%d rows)", path, len(df))
    return path
