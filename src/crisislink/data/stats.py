"""Evaluation step ``dataset_stats``: tables describing the unified public dataset.

Writes to ``evaluation/results/``:

* ``dataset_overview.csv``   rows, actionable / informative counts per source and split
* ``dataset_categories.csv`` category counts (``<unknown>`` = no label) per source and split
* ``dataset_weak_categories.csv`` weak need types given to actionable rows without a category
* ``dataset_label_mapping.csv`` every source label, its CrisisLink labels and row count
* ``dataset_dedup.json``     what deduplication removed
* ``dataset_languages.csv``  rows per source, split and language (after ``prepare-multilingual``)
* ``multilingual_test.csv``  real non-English dev/test messages: labels per language
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from crisislink.common.config import Config
from crisislink.common.logging_setup import get_logger

log = get_logger(__name__)
UNKNOWN = "<unknown>"


def _tri_counts(s: pd.Series, name: str) -> dict[str, int]:
    return {
        f"{name}_true": int((s == True).sum()),  # noqa: E712 - nullable boolean
        f"{name}_false": int((s == False).sum()),  # noqa: E712
        f"{name}_unknown": int(s.isna().sum()),
    }


def overview(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (source, split), g in df.groupby(["source", "split"], sort=True):
        rows.append(
            {
                "source": source,
                "split": split,
                "rows": len(g),
                **_tri_counts(g["actionable"], "actionable"),
                **_tri_counts(g["informative"], "informative"),
                "lossy_rows": int(g["lossy"].sum()),
            }
        )
    return pd.DataFrame(rows)


def category_counts(df: pd.DataFrame, column: str = "category") -> pd.DataFrame:
    cat = df[column].astype("object").where(df[column].notna(), UNKNOWN)
    table = (
        df.assign(_cat=cat)
        .groupby(["source", "split", "_cat"])
        .size()
        .rename("rows")
        .reset_index()
        .rename(columns={"_cat": column})
    )
    return table


def label_mapping_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["source", "source_label", "actionable", "category", "informative", "lossy"]
    g = df[cols].astype("object").where(df[cols].notna(), UNKNOWN)
    return g.groupby(cols).size().rename("rows").reset_index().sort_values(["source", "rows"])


def multilingual_summary(m: pd.DataFrame) -> pd.DataFrame:
    """Rows and label counts per source, split and language of the multilingual set."""
    rows = []
    for (source, split, lang), g in m.groupby(["source", "split", "lang"], sort=True):
        rows.append(
            {
                "source": source,
                "split": split,
                "lang": lang,
                "rows": len(g),
                **_tri_counts(g["actionable"], "actionable"),
                "with_category": int(g["category"].notna().sum()),
            }
        )
    return pd.DataFrame(rows)


def run(cfg: Config, results: Path) -> None:
    processed = cfg.path("data") / "processed"
    path = processed / "public.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m crisislink fetch-data` and "
            "`python -m crisislink prepare-data` first."
        )
    df = pd.read_parquet(path)
    overview(df).to_csv(results / "dataset_overview.csv", index=False)
    category_counts(df).to_csv(results / "dataset_categories.csv", index=False)
    weak = df[df["actionable"].fillna(False) & df["category"].isna()]
    category_counts(weak, "weak_category").to_csv(
        results / "dataset_weak_categories.csv", index=False
    )
    label_mapping_table(df).to_csv(results / "dataset_label_mapping.csv", index=False)
    report = processed / "public_report.json"
    if report.is_file():
        shutil.copyfile(report, results / "dataset_dedup.json")
    else:
        (results / "dataset_dedup.json").write_text(json.dumps({}), encoding="utf-8")
    languages = processed / "languages.parquet"
    if languages.is_file():
        lang = df[["id", "source", "split"]].merge(pd.read_parquet(languages), on="id")
        lang.groupby(["source", "split", "lang"]).size().rename("rows").reset_index().to_csv(
            results / "dataset_languages.csv", index=False
        )
    multi = processed / "multilingual.parquet"
    if multi.is_file():
        multilingual_summary(pd.read_parquet(multi)).to_csv(
            results / "multilingual_test.csv", index=False
        )
    log.info("dataset_stats: %d rows summarised", len(df))
