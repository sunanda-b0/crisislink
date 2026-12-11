from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crisislink.preprocessing.clean import (
    clean_text,
    drop_exact_retweets,
    romanised_key,
    strip_emoji,
)
from crisislink.preprocessing.langid import KN_LATN, UND, detect, romanised_kannada


class FakeLID:
    def predict(self, text: str) -> tuple[str, float]:
        return "en", 0.9


def test_clean_text_spec_steps() -> None:
    assert clean_text("RT @abc: Two boats needed!! 🙏🙏 http://x.co/1 #flood @ndrf") == (
        "2 boats needed!! flood @user"
    )
    # Kannada digits and number words, incl. vowel signs inside the word
    assert clean_text("ನಾವು ಮೂವರು ಇದ್ದೀವಿ ೧೨ ಗಂಟೆ, ಇಬ್ಬರೂ ಮಕ್ಕಳು") == "ನಾವು 3 ಇದ್ದೀವಿ 12 ಗಂಟೆ, 2 ಮಕ್ಕಳು"
    assert clean_text("Naavu 5 jana, ibru chikka makkalu") == "naavu 5 jana, 2 chikka makkalu"
    # whole words only
    assert clean_text("someone tone ondura") == "someone tone ondura"
    assert clean_text("ಮೂರುವರೆ") == "ಮೂರುವರೆ"


def test_strip_emoji_keeps_letters_of_every_script() -> None:
    assert strip_emoji("ok 👍🏽 ❤️ ನೀರು é ü").split() == ["ok", "ನೀರು", "é", "ü"]


def test_drop_exact_retweets() -> None:
    df = pd.DataFrame(
        {
            "split": ["train", "train", "train", "dev", "train", "test", "train"],
            "clean": ["a", "a", "b", "b", "", "c", "d"],
        }
    )
    out, rep = drop_exact_retweets(df)
    assert list(out["clean"]) == ["a", "b", "c", "d"]
    assert list(out["split"]) == ["train", "dev", "test", "train"]
    assert rep == {
        "train_rows": 5,
        "dropped_repeat_in_train": 1,
        "dropped_also_in_dev_or_test": 1,
        "dropped_empty": 1,
        "train_rows_kept": 2,
    }


def test_romanised_key_merges_spelling_variants() -> None:
    assert romanised_key("neeru jaasti aagide") == romanised_key("neru jasti agide")
    assert romanised_key("Yaaradru madthira") == romanised_key("aradru madtira")
    assert romanised_key("ನೀರು") == "ನೀರು"


def test_romanised_kannada_detection() -> None:
    assert romanised_kannada("Namma mane alli neeru bandide, help madi please")
    assert not romanised_kannada("Please send help, the water is rising near our home")
    assert not romanised_kannada("illa beku")  # two words are not enough
    assert detect("Namma mane alli neeru bandide, yaaradru help madi", FakeLID()) == KN_LATN
    assert detect("ನಮ್ಮ ಮನೆ ಒಳಗೆ ನೀರು", FakeLID()) == "kn"
    assert detect("help", FakeLID()) == UND


def test_binary_scores() -> None:
    from crisislink.nlp.baselines import binary_scores

    s = binary_scores(pd.Series([True, True, False, False]), np.array([True, False, False, True]))
    assert s["precision"] == 0.5 and s["recall"] == 0.5 and s["f1"] == 0.5
    assert s["macro_f1"] == 0.5 and s["accuracy"] == 0.5
    neg = binary_scores(pd.Series([False] * 4), np.array([True, False, False, False]))
    assert "f1" not in neg and neg["false_positive_rate"] == 0.25


def test_category_scores_only_present_classes() -> None:
    from crisislink.nlp.baselines import category_scores

    cats = ["rescue", "medical", "other"]
    s, pc = category_scores(
        pd.Series(["rescue", "rescue", "other"]), np.array(["rescue", "medical", "other"]), cats
    )
    assert s["classes"] == 2
    assert s["rescue_recall"] == 0.5
    assert s["macro_f1"] == pytest.approx((2 / 3 + 1.0) / 2, abs=1e-4)
    assert [r["class"] for r in pc] == ["rescue", "other"]


def test_task_target_weak_category() -> None:
    from crisislink.common.config import BaselineRun
    from crisislink.nlp.baselines import task_target

    df = pd.DataFrame(
        {
            "category": pd.Series(["rescue", None], dtype="string"),
            "weak_category": pd.Series([None, "food_water"], dtype="string"),
        }
    )
    assert task_target(df, "category", BaselineRun()).isna().sum() == 1
    filled = task_target(df, "category", BaselineRun(weak_category=True))
    assert list(filled) == ["rescue", "food_water"]
