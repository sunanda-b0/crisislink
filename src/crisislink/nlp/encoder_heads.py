"""Frozen multilingual encoders + logistic-regression heads (Phase 3, D33).

For each encoder in ``encoder_heads.encoders``:

1. embed every training, dev and test message once (``crisislink.nlp.encoders``);
2. per run (training languages, weak categories) and task, fit a class-balanced logistic
   regression for each C and keep the best by dev macro-F1;
3. score on the same test sets as the Phase 2 baselines (``baselines.eval_sets``);
4. Kannada few-shot (spec Phase 2.4, "add a small amount of Kannada data"): split the 61 gold
   messages into folds grouped by scenario card (messages about the same incident stay in
   one fold), add the other folds to training with a higher sample weight, predict the
   held-out fold. Every gold message is predicted once by a model that never saw it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crisislink.common.config import BaselineRun, Config, EncoderHeadsConfig
from crisislink.common.logging_setup import get_logger
from crisislink.nlp.baselines import (
    BINARY,
    TASKS,
    EvalSet,
    _dev_score,
    drop_exact_retweets,
    eval_sets,
    load_public,
    score_sets,
    task_target,
)
from crisislink.nlp.encoders import embed_corpus
from crisislink.preprocessing.clean import clean_text

log = get_logger(__name__)


def _lr(c: float, seed: int):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=seed)


class Embeddings:
    """Lookup of cached vectors by message id."""

    def __init__(self, table: dict[str, np.ndarray]) -> None:
        self.table = table

    def __call__(self, ids: pd.Series) -> np.ndarray:
        return np.stack([self.table[i] for i in ids]).astype(np.float32)


def fit_run(
    run: BaselineRun,
    public: pd.DataFrame,
    emb: Embeddings,
    hc: EncoderHeadsConfig,
    categories: list[str],
    seed: int,
    synthetic: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    train = public[public["split"] == "train"]
    dev = public[public["split"] == "dev"]
    if run.train_langs == "en":
        train, dev = train[train["lang"] == "en"], dev[dev["lang"] == "en"]
    if run.synthetic:  # training only; C is still chosen on the public dev set (D52)
        if synthetic is None:
            raise ValueError("run asks for synthetic data but none was given")
        train = pd.concat([train, synthetic], ignore_index=True)
    x_tr, x_dv = emb(train["id"]), emb(dev["id"])
    models, selection = {}, {}
    for task in TASKS:
        y_tr, y_dv = task_target(train, task, run), task_target(dev, task, run)
        m_tr, m_dv = y_tr.notna().to_numpy(), y_dv.notna().to_numpy()
        ytr = y_tr[m_tr].astype(bool if task in BINARY else str).to_numpy()
        best, tried = None, []
        for c in hc.lr_c:
            model = _lr(c, seed).fit(x_tr[m_tr], ytr)
            score = _dev_score(task, y_dv[m_dv], model.predict(x_dv[m_dv]), categories)
            tried.append({"C": c, "dev_macro_f1": round(score, 4)})
            if best is None or score > best[0]:
                best = (score, c, model)
        assert best is not None
        models[task] = best[2]
        selection[task] = {
            "C": best[1],
            "dev_macro_f1": round(best[0], 4),
            "train_rows": int(m_tr.sum()),
            "tried": tried,
        }
    return models, selection


def fewshot_predictions(
    public: pd.DataFrame,
    gold: pd.DataFrame,
    emb: Embeddings,
    selection: dict[str, Any],
    hc: EncoderHeadsConfig,
    seed: int,
) -> dict[str, np.ndarray]:
    """Out-of-fold predictions on the gold set with gold folds added to training."""
    from sklearn.model_selection import GroupKFold

    train = public[public["split"] == "train"]
    x_tr = emb(train["id"])
    x_gold = emb(gold["id"])
    folds = GroupKFold(n_splits=hc.fewshot_folds)
    preds: dict[str, np.ndarray] = {}
    for task in ("actionable", "category"):
        y_tr = train[task]
        m = y_tr.notna().to_numpy()
        kind = bool if task in BINARY else str
        y_gold = gold[task].astype(kind).to_numpy()
        out = np.empty(len(gold), dtype=object)
        for tr_idx, te_idx in folds.split(x_gold, y_gold, groups=gold["card_id"]):
            x = np.vstack([x_tr[m], x_gold[tr_idx]])
            y = np.concatenate([y_tr[m].astype(kind).to_numpy(), y_gold[tr_idx]])
            w = np.concatenate([np.ones(m.sum()), np.full(len(tr_idx), hc.fewshot_weight)])
            model = _lr(selection[task]["C"], seed).fit(x, y, sample_weight=w)
            out[te_idx] = model.predict(x_gold[te_idx])
        preds[task] = out.astype(bool) if task in BINARY else out.astype(str)
    return preds


def run(cfg: Config, results: Path) -> dict[str, Any]:
    import joblib

    hc = cfg.app.encoder_heads
    if hc is None:
        raise ValueError("configs/default.yaml has no 'encoder_heads' section")
    categories = cfg.label_mapping.categories
    seed = cfg.app.seed

    public, _ = drop_exact_retweets(load_public(cfg))
    sets = eval_sets(cfg, public)
    gold_set = next(s for s in sets if s.name == "kannada_gold")
    cards = pd.read_csv(cfg.path("data") / "gold" / "team_messages.csv", dtype=str)
    gold = gold_set.frame.merge(
        cards[["message_id", "card_id"]].rename(columns={"message_id": "id"}), on="id"
    )
    corpus = pd.concat(
        [public[["id", "clean"]]] + [s.frame[["id", "clean"]] for s in sets], ignore_index=True
    ).drop_duplicates("id")

    rows, per_class, gold_preds, report = [], [], [], {"encoders": {}}
    model_dir = cfg.path("models") / "encoder_heads"
    model_dir.mkdir(parents=True, exist_ok=True)
    for key in hc.encoders:
        t0 = time.time()
        emb = Embeddings(embed_corpus(cfg, key, corpus, hc.max_length, hc.batch_size))
        enc_report: dict[str, Any] = {"embed_seconds": round(time.time() - t0), "runs": {}}
        for name, r in hc.runs.items():
            models, selection = fit_run(r, public, emb, hc, categories, seed)
            enc_report["runs"][name] = {"settings": r.model_dump(), "tasks": selection}
            log.info("%s/%s: %s", key, name, {t: s["dev_macro_f1"] for t, s in selection.items()})

            def predict_fn(df: pd.DataFrame, models=models, emb=emb) -> dict[str, np.ndarray]:
                x = emb(df["id"])
                return {t: m.predict(x) for t, m in models.items()}

            r_rows, r_pc, r_gp = score_sets(f"{key}/{name}", predict_fn, sets, categories)
            rows += r_rows
            per_class += r_pc
            gold_preds.append(r_gp)
            joblib.dump(models, model_dir / f"{key}__{name}.joblib", compress=3)
            if name == hc.main_run:
                main_selection = selection

        fs = fewshot_predictions(public, gold, emb, main_selection, hc, seed)
        order = dict(zip(gold["id"], range(len(gold)), strict=True))

        def fs_fn(df: pd.DataFrame, fs=fs, order=order) -> dict[str, np.ndarray]:
            idx = [order[i] for i in df["id"]]
            return {t: fs[t][idx] for t in fs}

        fs_set = EvalSet("kannada_gold", gold, gold_set.groups)
        f_rows, f_pc, f_gp = score_sets(f"{key}/fewshot", fs_fn, [fs_set], categories)
        rows += f_rows
        per_class += f_pc
        gold_preds.append(f_gp)
        report["encoders"][key] = enc_report

    results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(results / "encoder_heads_scores.csv", index=False)
    pd.DataFrame(per_class).to_csv(results / "encoder_heads_per_class.csv", index=False)
    pd.concat(gold_preds).to_csv(results / "encoder_heads_gold_predictions.csv", index=False)
    (results / "encoder_heads.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_synthetic(cfg: Config, results: Path) -> dict[str, Any]:
    """D52: does synthetic Indian-language training data help? For each encoder in
    ``synthetic_encoders``, train the main run with and without the synthetic messages
    (same C grid, same public dev set) and score both on every test set. The gold set is
    only scored, never used to choose anything."""
    import joblib

    from crisislink.data.synthetic import load as load_synthetic

    hc = cfg.app.encoder_heads
    if hc is None:
        raise ValueError("configs/default.yaml has no 'encoder_heads' section")
    categories = cfg.label_mapping.categories
    seed = cfg.app.seed
    public, _ = drop_exact_retweets(load_public(cfg))
    sets = eval_sets(cfg, public)
    syn = load_synthetic(cfg)
    syn["clean"] = syn["text"].map(clean_text)
    syn["split"] = "train"
    corpus = pd.concat(
        [public[["id", "clean"]], syn[["id", "clean"]]] + [s.frame[["id", "clean"]] for s in sets],
        ignore_index=True,
    ).drop_duplicates("id")
    base = hc.runs[hc.main_run]
    rows, report = [], {"synthetic_rows": len(syn), "by_lang": syn["lang"].value_counts().to_dict()}
    model_dir = cfg.path("models") / "encoder_heads"
    for key in hc.synthetic_encoders:
        emb = Embeddings(embed_corpus(cfg, key, corpus, hc.max_length, hc.batch_size))
        for name, run in (
            (hc.main_run, base),
            (f"{hc.main_run}_synth", base.model_copy(update={"synthetic": True})),
        ):
            models, selection = fit_run(run, public, emb, hc, categories, seed, synthetic=syn)
            report[f"{key}/{name}"] = selection

            def predict_fn(df: pd.DataFrame, models=models, emb=emb) -> dict[str, np.ndarray]:
                x = emb(df["id"])
                return {t: m.predict(x) for t, m in models.items()}

            r_rows, _, _ = score_sets(f"{key}/{name}", predict_fn, sets, categories)
            rows += r_rows
            if run.synthetic:
                joblib.dump(models, model_dir / f"{key}__{name}.joblib", compress=3)
    results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(results / "synthetic_training_scores.csv", index=False)
    (results / "synthetic_training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
