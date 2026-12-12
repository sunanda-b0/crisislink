"""D52: synthetic training messages (training only)."""

from __future__ import annotations

import pandas as pd

from crisislink.common.config import load_config
from crisislink.data import synthetic


def test_generate_balanced_and_disjoint_from_gold(monkeypatch) -> None:
    names = {
        "bengaluru:kannada": ["ಬೆಳ್ಳಂದೂರು"], "bengaluru:latin": ["Bellandur"],
        "bengaluru:devanagari": ["बेल्लंदूर"], "chennai:tamil": ["வேளச்சேரி"],
        "chennai:latin": ["Velachery"], "chennai:devanagari": [],
    }  # fmt: skip
    monkeypatch.setattr(synthetic, "place_names", lambda cfg: names)
    cfg = load_config()
    df = synthetic.generate(cfg, per_lang=200)
    assert set(df["lang"]) == {"kn", "kn-Latn", "ta", "hi"}
    for _, g in df.groupby("lang"):
        assert g["actionable"].any() and (~g["actionable"]).any()  # requests and look-alikes
    assert df["id"].str.startswith("syn-").all() and df["text"].is_unique
    gold = cfg.path("data") / "gold" / "team_messages.csv"
    if gold.is_file():  # the test set must stay independent
        texts = set(pd.read_csv(gold, dtype=str)["text"])
        assert not texts & set(df["text"])
