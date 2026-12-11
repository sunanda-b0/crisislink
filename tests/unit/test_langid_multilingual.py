from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from crisislink.data import stats
from crisislink.data.multilingual import (
    build_multilingual,
    creole_or_french,
    detect_original_lang,
    read_drm_originals,
)
from crisislink.preprocessing.langid import UND, clean_for_langid, detect, script_lang


class FakeLid:
    """Stands in for fastText: returns a fixed answer per keyword."""

    def __init__(self, answers: dict[str, tuple[str, float]], default=("en", 0.99)) -> None:
        self.answers, self.default, self.seen = answers, default, []

    def predict(self, text: str) -> tuple[str, float]:
        self.seen.append(text)
        for key, ans in self.answers.items():
            if key in text:
                return ans
        return self.default


# --------------------------------------------------------------------------- langid


def test_clean_for_langid_drops_urls_mentions_and_rt() -> None:
    assert clean_for_langid("RT @a: piove   forte http://t.co/x #Sardegna") == (
        "piove forte Sardegna"
    )


def test_script_rule_recognises_kannada_and_devanagari() -> None:
    assert script_lang("ನಮ್ಮ ಮನೆಗೆ ನೀರು ಬಂದಿದೆ pls help") == "kn"
    assert script_lang("हमारे घर में पानी आ गया") == "hi"
    assert script_lang("water in our house") is None


def test_detect_uses_script_then_model_then_und() -> None:
    lid = FakeLid({"alluvione": ("it", 0.97), "maybe": ("de", 0.3)})
    assert detect("ನಮ್ಮ ಮನೆಗೆ ನೀರು ಬಂದಿದೆ", lid) == "kn"
    assert lid.seen == []  # script decided, model not asked
    assert detect("alluvione in Sardegna oggi", lid) == "it"
    assert detect("maybe some words here", lid) == UND  # low probability
    assert detect("ok http://t.co/x", lid) == UND  # too short


# --------------------------------------------------------------------------- creole / french


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Mwen bezwen manje ak dlo pou fanmi mwen", "ht"),
        ("Nou pa jwenn anyen depi 3 jou", "ht"),
        ("Je suis dans le besoin, nous avons faim", "fr"),
        ("J'aimerais avoir les informations", "fr"),
        ("Merci beaucoup", None),
    ],
)
def test_creole_or_french(text: str, expected: str | None) -> None:
    assert creole_or_french(text) == expected


def test_original_fallback_only_trusts_en_fr_es() -> None:
    lid = FakeLid({"please": ("en", 0.95), "enfomasyon": ("tr", 0.9), "vagy": ("fr", 0.5)})
    assert detect_original_lang("help us please now", lid) == "en"
    assert detect_original_lang("ta renmen byen enfomasyon", lid) == UND
    assert detect_original_lang("vagy ok", lid) == UND  # below 0.8
    assert detect_original_lang("Mwen bezwen dlo", FakeLid({})) == "ht"


# --------------------------------------------------------------------------- build


def write_drm(raw: Path) -> None:
    (raw / "disaster_response").mkdir(parents=True, exist_ok=True)
    data = {
        "train": [("We need water", "Nou bezwen dlo tanpri")],
        "validation": [("Send food", "Voye manje pou nou tanpri")],
        "test": [
            ("We need tents", "Nou bezwen tant pou fanmi yo"),
            ("Thanks", "Thanks"),  # original equals message -> skipped
            ("Help please", ""),  # no original
            ("We are hungry", "Nous avons faim, je suis dans le besoin"),
        ],
    }
    for fname, rows in data.items():
        pd.DataFrame(rows, columns=["message", "original"]).to_parquet(
            raw / "disaster_response" / f"{fname}.parquet", index=False
        )


def public_rows() -> pd.DataFrame:
    rows = [
        ("crisislext26:1", "crisislext26", "test", "Alluvione in Sardegna", False, "other"),
        ("crisislext26:2", "crisislext26", "test", "Flooding in Alberta today", False, "other"),
        ("crisislext26:3", "crisislext26", "train", "Inondazione a Genova", False, "other"),
        ("disaster_response:train:0", "disaster_response", "train", "x", True, "food_water"),
        ("disaster_response:dev:0", "disaster_response", "dev", "x", True, "food_water"),
        ("disaster_response:test:0", "disaster_response", "test", "x", True, "shelter"),
        ("disaster_response:test:3", "disaster_response", "test", "x", True, "food_water"),
    ]
    df = pd.DataFrame(rows, columns=["id", "source", "split", "text", "actionable", "category"])
    df["event"] = pd.NA
    df["weak_category"] = pd.NA
    df["informative"] = True
    df["lossy"] = False
    df["actionable"] = df["actionable"].astype("boolean")
    return df


def test_read_drm_originals_skips_empty_and_identical(tmp_path: Path) -> None:
    write_drm(tmp_path)
    o = read_drm_originals(tmp_path)
    assert set(o["id"]) == {
        "disaster_response:train:0",
        "disaster_response:dev:0",
        "disaster_response:test:0",
        "disaster_response:test:3",
    }


def test_build_multilingual_keeps_held_out_non_english(tmp_path: Path) -> None:
    write_drm(tmp_path)
    pub = public_rows()
    langs = pd.Series(["it", "en", "it", "en", "en", "en", "en"])
    out, report = build_multilingual(pub, read_drm_originals(tmp_path), langs, FakeLid({}))
    assert list(out["id"]) == [
        "crisislext26:1",
        "disaster_response:dev:0:original",
        "disaster_response:test:0:original",
        "disaster_response:test:3:original",
    ]
    drm = out[out["source"] == "disaster_response"].set_index("id")
    assert drm.loc["disaster_response:test:0:original", "lang"] == "ht"
    assert drm.loc["disaster_response:test:3:original", "lang"] == "fr"
    assert drm.loc["disaster_response:test:0:original", "category"] == "shelter"  # labels kept
    assert drm.loc["disaster_response:test:0:original", "text"].startswith("Nou bezwen")
    assert set(out["origin"]) == {"tweet", "sms_original"}
    assert report["rows"] == 4
    assert report["by_source_split_lang"]["disaster_response/test/ht"] == 1


def test_multilingual_summary_counts() -> None:
    m = pd.DataFrame(
        {
            "source": ["s", "s", "s"],
            "split": ["test"] * 3,
            "lang": ["ht", "ht", "it"],
            "actionable": pd.array([True, False, pd.NA], dtype="boolean"),
            "category": ["rescue", None, None],
        }
    )
    t = stats.multilingual_summary(m).set_index("lang")
    assert t.loc["ht", "rows"] == 2 and t.loc["ht", "actionable_true"] == 1
    assert t.loc["it", "actionable_unknown"] == 1 and t.loc["ht", "with_category"] == 1
