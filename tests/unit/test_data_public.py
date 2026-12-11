from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from crisislink.common.config import (
    DatasetSpec,
    LabelMappingConfig,
    SourceMapping,
    WeakCategoryConfig,
)
from crisislink.data import stats
from crisislink.data.public import (
    COLUMNS,
    UnmappedLabelError,
    apply_mapping,
    assign_weak_category,
    build_public,
    dedup_key,
    deduplicate,
    prepare_public,
    read_crisislext26,
    read_disaster_response,
)

# --------------------------------------------------------------------------- fixtures

CLX_HEADER = "Tweet ID, Tweet Text, Information Source, Information Type, Informativeness\n"


def clx_csv(rows: list[tuple[str, str, str, str]]) -> bytes:
    body = "".join(f'{i},"{t}",Media,{typ},{inf}\n' for i, t, typ, inf in rows)
    return (CLX_HEADER + body).encode("utf-8")


def write_clx_zip(path: Path, events: dict[str, list[tuple[str, str, str, str]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        for event, rows in events.items():
            zf.writestr(f"CrisisLexT26/{event}/{event}-tweets_labeled.csv", clx_csv(rows))
            zf.writestr(f"__MACOSX/CrisisLexT26/{event}/._x-tweets_labeled.csv", b"junk")


def write_humaid(raw: Path, rows: dict[str, list[tuple[str, str]]]) -> None:
    (raw / "humaid").mkdir(parents=True, exist_ok=True)
    for fname, data in rows.items():
        pd.DataFrame(data, columns=["tweet_text", "class_label"]).to_parquet(
            raw / "humaid" / f"{fname}.parquet", index=False
        )


CLX_EVENTS = {
    "2013_Alberta_floods": [
        (
            "101",
            "Bridge on 4th street washed away",
            "Infrastructure and utilities",
            "Related and informative",
        ),
        ("102", "lol nice weather", "Not labeled", "Not related"),
    ],
    "2013_Boston_bombings": [
        (
            str(200 + i),
            f"Boston report number {i}",
            "Other Useful Information",
            "Related - but not informative",
        )
        for i in range(10)
    ],
}

HUMAID = {
    "train": [
        ("Family stranded on roof at Aluva, please send a boat", "requests_or_urgent_needs"),
        ("Please donate to the relief fund", "requests_or_urgent_needs"),
        ("Thoughts and prayers", "sympathy_and_support"),
        ("Not sure", "dont_know_cant_judge"),
        (
            "RT @news: Bridge on 4th street washed away https://t.co/x",
            "infrastructure_and_utility_damage",
        ),
    ],
    "validation": [("Roads closed downtown", "caution_and_advice")],
    "test": [("Thoughts and prayers!!", "sympathy_and_support")],
}


DRM_LABELS = [
    "related",
    "request",
    "search_and_rescue",
    "medical_help",
    "medical_products",
    "missing_people",
    "food",
    "water",
    "shelter",
    "infrastructure_related",
]


def drm_row(text: str, **labels: int) -> dict:
    return {"message": text, "genre": "direct", **{k: labels.get(k, 0) for k in DRM_LABELS}}


DRM = {
    "train": [
        drm_row(
            "We are trapped and need food and water",
            related=1,
            request=1,
            search_and_rescue=1,
            food=1,
            water=1,
        ),
        drm_row("We need food and water in Delma", related=1, request=1, food=1, water=1),
        drm_row("Is the radio working", related=0),
        drm_row("Maybe about the quake", related=2),
        drm_row("The government met today", related=1),
    ],
    "validation": [drm_row("Need a doctor in Carrefour", related=1, request=1, medical_help=1)],
    "test": [drm_row("Bridge closed to traffic", related=1, infrastructure_related=1)],
}


def write_drm(raw: Path, rows: dict[str, list[dict]]) -> None:
    (raw / "disaster_response").mkdir(parents=True, exist_ok=True)
    for fname, data in rows.items():
        pd.DataFrame(data).to_parquet(raw / "disaster_response" / f"{fname}.parquet", index=False)


@pytest.fixture
def raw_project(cfg):
    raw = cfg.path("data") / "raw"
    write_humaid(raw, HUMAID)
    write_drm(raw, DRM)
    write_clx_zip(raw / "crisislext26" / "CrisisLexT26-v1.0.zip", CLX_EVENTS)
    test_events = ["2013_Alberta_floods"]
    cfg.app.datasets["crisislext26"].test_events = test_events
    return cfg


# --------------------------------------------------------------------------- mapping


def mapping(**rules) -> SourceMapping:
    return SourceMapping.model_validate({"fields": {"label": rules}})


def test_apply_mapping_labels_drops_and_flags() -> None:
    m = mapping(
        req={"actionable": True, "category": None, "lossy": True},
        news={"actionable": False, "category": "other"},
        junk={"drop": True},
    )
    df = pd.DataFrame({"label": ["req", "news", "junk"], "text": ["a", "b", "c"]})
    out = apply_mapping(df, "src", m)
    assert list(out["label"]) == ["req", "news"]
    assert out["actionable"].tolist() == [True, False]
    assert out["category"].isna().tolist() == [True, False]
    assert out["lossy"].tolist() == [True, False]
    assert out["source_label"].tolist() == ["label=req", "label=news"]
    assert out["informative"].isna().all()


def test_apply_mapping_rejects_unmapped_labels() -> None:
    df = pd.DataFrame({"label": ["known", "new_label", None]})
    with pytest.raises(UnmappedLabelError, match=r"new_label.*|<empty>"):
        apply_mapping(df, "src", mapping(known={"category": "other"}))


def test_apply_mapping_detects_conflicting_fields() -> None:
    m = SourceMapping.model_validate(
        {"fields": {"a": {"x": {"actionable": True}}, "b": {"y": {"actionable": False}}}}
    )
    with pytest.raises(ValueError, match="disagree"):
        apply_mapping(pd.DataFrame({"a": ["x"], "b": ["y"]}), "src", m)


def test_two_fields_combine() -> None:
    m = SourceMapping.model_validate(
        {"fields": {"a": {"x": {"actionable": False}}, "b": {"y": {"category": "other"}}}}
    )
    out = apply_mapping(pd.DataFrame({"a": ["x"], "b": ["y"]}), "src", m)
    assert out.loc[0, "actionable"] == False  # noqa: E712
    assert out.loc[0, "category"] == "other"
    assert out.loc[0, "source_label"] == "a=x | b=y"


def test_category_priority_picks_most_urgent_and_flags_lossy() -> None:
    m = SourceMapping.model_validate(
        {
            "category_priority": ["rescue", "food_water", "other"],
            "fields": {
                "base": {"1": {"category": "other"}},
                "sar": {"0": {}, "1": {"category": "rescue"}},
                "food": {"0": {}, "1": {"category": "food_water"}},
                "water": {"0": {}, "1": {"category": "food_water"}},
            },
        }
    )
    df = pd.DataFrame(
        {
            "base": ["1", "1", "1", "1"],
            "sar": ["1", "0", "0", "0"],
            "food": ["1", "1", "0", "1"],
            "water": ["0", "1", "0", "0"],
        }
    )
    out = apply_mapping(df, "src", m)
    assert out["category"].tolist() == ["rescue", "food_water", "other", "food_water"]
    # rescue vs food_water competed -> lossy; food+water and X vs other are not
    assert out["lossy"].tolist() == [True, False, False, False]


def test_category_priority_must_cover_used_categories() -> None:
    with pytest.raises(ValidationError, match="missing categories"):
        SourceMapping.model_validate(
            {"category_priority": ["other"], "fields": {"f": {"x": {"category": "rescue"}}}}
        )


def test_label_mapping_config_rejects_unknown_category() -> None:
    with pytest.raises(ValidationError, match="unknown category"):
        LabelMappingConfig.model_validate(
            {
                "categories": ["rescue", "other"],
                "sources": {"s": {"fields": {"f": {"x": {"category": "food"}}}}},
            }
        )


def test_project_label_mapping_covers_every_source(cfg) -> None:
    assert set(cfg.app.datasets) <= set(cfg.label_mapping.sources)


# --------------------------------------------------------------------------- weak labels

WEAK = WeakCategoryConfig(
    keywords={"rescue": ["stranded", "evacuat"], "food_water": ["food", "drinking water"]}
)


def test_weak_category_single_match_only() -> None:
    df = pd.DataFrame(
        {
            "text": [
                "Family STRANDED near lake",
                "need food and drinking water",
                "stranded and no food",  # two categories -> ambiguous
                "please help",
                "evacuation needed",  # prefix match
                "stranded",  # not actionable -> untouched
            ],
            "actionable": pd.array([True, True, True, True, True, False], dtype="boolean"),
            "category": pd.array([None] * 6, dtype="string"),
        }
    )
    out = assign_weak_category(df, WEAK)
    assert out["weak_category"].tolist()[:2] == ["rescue", "food_water"]
    assert out["weak_category"].isna().tolist()[2:4] == [True, True]
    assert out.loc[4, "weak_category"] == "rescue"
    assert pd.isna(out.loc[5, "weak_category"])


def test_weak_category_matches_word_start_only() -> None:
    df = pd.DataFrame(
        {
            "text": ["seafood festival"],
            "actionable": pd.array([True], dtype="boolean"),
            "category": pd.array([None], dtype="string"),
        }
    )
    assert pd.isna(assign_weak_category(df, WEAK).loc[0, "weak_category"])


# --------------------------------------------------------------------------- dedup


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("RT @user: Water rising in Bellandur! https://t.co/abc", "water rising in bellandur"),
        ("@ndrf help   at Varthur!!", "help at varthur"),
        ("ಬೆಳ್ಳಂದೂರು ನೀರು!", "ಬೆಳ್ಳಂದೂರು ನೀರು"),  # Kannada letters are kept
    ],
)
def test_dedup_key(a: str, b: str) -> None:
    assert dedup_key(a) == dedup_key(b)


def test_deduplicate_keeps_test_copy_and_drops_empty() -> None:
    df = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "source": ["s", "s", "t", "s"],
            "split": ["train", "test", "dev", "train"],
            "text": [
                "Help at Varthur",
                "RT @x: help at varthur",
                "help at Varthur!",
                "https://t.co/z",
            ],
        }
    )
    out, report = deduplicate(df)
    assert out["id"].tolist() == ["b"]
    assert report["duplicates_dropped"] == 2
    assert report["empty_text_dropped"] == 1
    assert report["duplicates_dropped_by_source_split"] == {"s/train": 1, "t/dev": 1}


# --------------------------------------------------------------------------- readers + pipeline


def test_read_crisislext26_splits_by_event(tmp_path: Path) -> None:
    write_clx_zip(tmp_path / "clx" / "x.zip", CLX_EVENTS)
    spec = DatasetSpec(
        description="d",
        homepage="h",
        licence="l",
        files=[{"url": "u", "path": "clx/x.zip", "sha256": "0" * 64}],
        test_events=["2013_Alberta_floods"],
        dev_fraction=0.2,
    )
    df = read_crisislext26(tmp_path, spec, seed=1)
    assert len(df) == 12  # __MACOSX junk ignored
    assert set(df.loc[df.event == "2013_Alberta_floods", "split"]) == {"test"}
    boston = df[df.event == "2013_Boston_bombings"]
    assert (boston["split"] == "dev").sum() == 2 and (boston["split"] == "train").sum() == 8
    assert df["id"].iloc[0].startswith("crisislext26:")
    # seeded: same split twice
    assert read_crisislext26(tmp_path, spec, seed=1)["split"].equals(df["split"])


def test_read_crisislext26_rejects_unknown_test_event(tmp_path: Path) -> None:
    write_clx_zip(tmp_path / "x.zip", CLX_EVENTS)
    spec = DatasetSpec(
        description="d",
        homepage="h",
        licence="l",
        files=[{"url": "u", "path": "x.zip", "sha256": "0" * 64}],
        test_events=["nope"],
    )
    with pytest.raises(ValueError, match="nope"):
        read_crisislext26(tmp_path, spec, seed=1)


def test_read_disaster_response(tmp_path: Path) -> None:
    write_drm(tmp_path, DRM)
    df = read_disaster_response(tmp_path, DRM_LABELS)
    assert len(df) == 7
    assert df["split"].value_counts().to_dict() == {"train": 5, "dev": 1, "test": 1}
    assert df["related"].tolist()[:4] == ["1", "1", "0", "2"]  # strings, to match YAML keys
    assert df["id"].iloc[0] == "disaster_response:train:0"


def test_project_mapping_on_disaster_response(cfg, tmp_path: Path) -> None:
    write_drm(tmp_path, DRM)
    m = cfg.label_mapping.sources["disaster_response"]
    out = apply_mapping(read_disaster_response(tmp_path, list(m.fields)), "disaster_response", m)
    by_text = out.set_index("text")
    assert "Maybe about the quake" not in by_text.index  # related = 2 dropped
    trapped = by_text.loc["We are trapped and need food and water"]
    assert trapped["category"] == "rescue" and trapped["actionable"] == True  # noqa: E712
    assert trapped["lossy"] == True  # noqa: E712
    delma = by_text.loc["We need food and water in Delma"]
    assert delma["category"] == "food_water" and delma["lossy"] == False  # noqa: E712
    assert by_text.loc["Is the radio working", "actionable"] == False  # noqa: E712
    assert by_text.loc["The government met today", "category"] == "other"
    assert by_text.loc["Need a doctor in Carrefour", "category"] == "medical"


def test_build_public_end_to_end(raw_project) -> None:
    df, report = build_public(raw_project)
    assert set(df["source"]) == {"humaid", "crisislext26", "disaster_response"}
    assert list(df.columns) == COLUMNS
    assert report["sources"]["humaid"] == {"rows_read": 7, "rows_after_drop": 6}
    # train "Thoughts and prayers" duplicates the test copy -> train copy dropped
    prayers = df[df.text.str.startswith("Thoughts")]
    assert prayers["split"].tolist() == ["test"]
    # HumAID retweet of the bridge duplicates the CrisisLexT26 test tweet -> HumAID train dropped
    bridge = df[df.text.str.contains("Bridge on")]
    assert bridge["source"].tolist() == ["crisislext26"] and bridge["split"].tolist() == ["test"]
    boat = df[df.text.str.contains("boat")].iloc[0]
    assert boat["actionable"] == True and boat["weak_category"] == "rescue"  # noqa: E712
    donate = df[df.text.str.contains("donate")].iloc[0]
    assert pd.isna(donate["weak_category"])
    clx_unrelated = df[df.text == "lol nice weather"].iloc[0]
    assert clx_unrelated["actionable"] == False and pd.isna(clx_unrelated["category"])  # noqa: E712


def test_prepare_and_stats(raw_project, tmp_path: Path) -> None:
    path = prepare_public(raw_project)
    assert path.is_file()
    results = tmp_path / "results"
    results.mkdir()
    stats.run(raw_project, results)
    overview = pd.read_csv(results / "dataset_overview.csv")
    assert overview["rows"].sum() == len(pd.read_parquet(path))
    assert {"source", "split", "actionable_true", "lossy_rows"} <= set(overview.columns)
    cats = pd.read_csv(results / "dataset_categories.csv")
    assert stats.UNKNOWN in set(cats["category"])
    assert json.loads((results / "dataset_dedup.json").read_text())["duplicates_dropped"] >= 2
    for name in ["dataset_weak_categories.csv", "dataset_label_mapping.csv"]:
        assert (results / name).is_file()


def test_stats_without_prepared_data_explains(cfg, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="prepare-data"):
        stats.run(cfg, tmp_path)
