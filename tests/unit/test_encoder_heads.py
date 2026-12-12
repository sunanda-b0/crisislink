from __future__ import annotations

import numpy as np
import pandas as pd

from crisislink.common.config import BaselineRun, EncoderHeadsConfig
from crisislink.nlp.encoder_heads import Embeddings, fewshot_predictions, fit_run

CATS = ["rescue", "food_water", "other"]


def toy(seed: int = 0):
    """Vectors where dimension 0 carries 'actionable' and dims 1-3 the category."""
    rng = np.random.default_rng(seed)
    rows, table = [], {}
    for split, n in (("train", 120), ("dev", 30)):
        for i in range(n):
            cat = CATS[i % 3]
            act = cat != "other"
            v = rng.normal(0, 0.1, 8)
            v[0] += 1.0 if act else -1.0
            v[1 + CATS.index(cat)] += 1.0
            rid = f"{split}{i}"
            table[rid] = v
            rows.append({"id": rid, "split": split, "lang": "en" if i % 4 else "es",
                         "actionable": act, "category": cat, "informative": act})  # fmt: skip
    public = pd.DataFrame(rows)
    for c in ("actionable", "informative"):
        public[c] = public[c].astype("boolean")
    public["category"] = public["category"].astype("string")
    public["weak_category"] = pd.Series(pd.NA, index=public.index, dtype="string")
    gold = public[public["split"] == "dev"].head(20).copy()
    gold["id"] = [f"g{i}" for i in range(len(gold))]
    for i, rid in enumerate(gold["id"]):
        table[rid] = table[f"dev{i}"]
    gold["card_id"] = [f"C{i // 2}" for i in range(len(gold))]
    return public, gold, Embeddings(table)


def cfg() -> EncoderHeadsConfig:
    return EncoderHeadsConfig(
        encoders=["x"], lr_c=[0.1, 1.0], runs={"all": BaselineRun()}, main_run="all",
        fewshot_folds=4,
    )  # fmt: skip


def test_fit_run_learns_separable_data() -> None:
    public, _, emb = toy()
    models, sel = fit_run(BaselineRun(), public, emb, cfg(), CATS, seed=1)
    assert set(models) == {"actionable", "category", "informative"}
    assert sel["actionable"]["dev_macro_f1"] > 0.9
    assert sel["category"]["dev_macro_f1"] > 0.9
    _, sel_en = fit_run(BaselineRun(train_langs="en"), public, emb, cfg(), CATS, seed=1)
    assert sel_en["actionable"]["train_rows"] == 90  # 120 train rows, 1 in 4 is Spanish


def test_fewshot_predicts_every_gold_row_once() -> None:
    public, gold, emb = toy()
    _, sel = fit_run(BaselineRun(), public, emb, cfg(), CATS, seed=1)
    preds = fewshot_predictions(public, gold, emb, sel, cfg(), seed=1)
    assert len(preds["actionable"]) == len(gold) == len(preds["category"])
    assert preds["actionable"].dtype == bool
    assert (preds["category"] == gold["category"].to_numpy()).mean() > 0.9
