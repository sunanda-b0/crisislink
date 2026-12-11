"""TF-IDF + linear-model baselines with scores per language (spec Phase 2.1).

Three tasks, each trained only on rows where its label is known (null = masked, D1):

- ``actionable``  task A, binary: a request for help;
- ``category``    task B, 7 classes (``label_mapping.categories``);
- ``informative`` auxiliary, binary.

Features: word 1-2-grams plus character 2-5-grams (``char_wb``) of ``clean_text``. Models:
logistic regression and a linear SVM, both with balanced class weights; C is chosen on the
dev split by macro-F1. Each run in ``baselines.runs`` changes one thing (training languages,
weak category labels, romanised spelling key).

Test sets, each scored overall and per group:

- ``public_test``: the public test split, per source dataset and per language;
- ``multilingual_test``: real non-English messages (D28), per language;
- ``kannada_gold``: the 61 human-written Kannada messages (D30), per script, on all rows
  and on the 55 rows where the blind checker agreed with the card.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crisislink.common.config import BaselineRun, BaselinesConfig, Config
from crisislink.common.logging_setup import get_logger
from crisislink.preprocessing.clean import clean_text, drop_exact_retweets, romanised_key

log = get_logger(__name__)

TASKS = ("actionable", "category", "informative")
BINARY = ("actionable", "informative")
GOLD_LANG = {"kannada_script": "kn", "kannada_english_mix": "kn", "kannada_latin": "kn-Latn"}


# --------------------------------------------------------------------------- metrics


def binary_scores(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    """Precision / recall / F1 of the positive class, macro-F1 and accuracy.

    With no positives in ``y_true`` (e.g. tweets labelled only "not a request"), F1 is
    undefined and the false-positive rate is reported instead.
    """
    from sklearn.metrics import f1_score, precision_recall_fscore_support

    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(y_pred, dtype=bool)
    out: dict[str, Any] = {"n": int(len(y)), "positives": int(y.sum())}
    out["accuracy"] = round(float((y == p).mean()), 4) if len(y) else None
    if y.sum() == 0:
        out["false_positive_rate"] = round(float(p.mean()), 4) if len(y) else None
        return out
    prec, rec, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    out |= {
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
    }
    if (~y).sum():
        out["macro_f1"] = round(float(f1_score(y, p, average="macro", zero_division=0)), 4)
    return out


def category_scores(
    y_true: pd.Series, y_pred: np.ndarray, categories: list[str]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Macro-F1 over the classes present in ``y_true``, plus per-class P/R/F1."""
    from sklearn.metrics import precision_recall_fscore_support

    y = np.asarray(y_true, dtype=object)
    p = np.asarray(y_pred, dtype=object)
    present = [c for c in categories if (y == c).any()]
    out: dict[str, Any] = {"n": int(len(y)), "classes": len(present)}
    out["accuracy"] = round(float((y == p).mean()), 4) if len(y) else None
    if not present:
        return out, []
    prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=present, zero_division=0)
    out["macro_f1"] = round(float(np.mean(f1)), 4)
    per_class = [
        {
            "class": c,
            "support": int(s),
            "precision": round(float(a), 4),
            "recall": round(float(b), 4),
            "f1": round(float(f), 4),
        }
        for c, a, b, f, s in zip(present, prec, rec, f1, sup, strict=True)
    ]
    if "rescue" in present:
        out["rescue_recall"] = next(r["recall"] for r in per_class if r["class"] == "rescue")
    return out, per_class


def bootstrap_ci(
    y_true: np.ndarray, y_pred: np.ndarray, metric, n: int = 1000, seed: int = 42
) -> list[float]:
    """95% percentile bootstrap interval of ``metric(y_true, y_pred)`` (small test sets)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        vals.append(metric(y_true[i], y_pred[i]))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def _recall(y: np.ndarray, p: np.ndarray) -> float:
    return float((y & p).sum() / y.sum()) if y.sum() else float("nan")


def _f1(y: np.ndarray, p: np.ndarray) -> float:
    tp = (y & p).sum()
    return float(2 * tp / (y.sum() + p.sum())) if (y.sum() + p.sum()) else float("nan")


def _macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    f = []
    for c in np.unique(y):
        tp = ((y == c) & (p == c)).sum()
        f.append(2 * tp / ((y == c).sum() + (p == c).sum()))
    return float(np.mean(f))


# --------------------------------------------------------------------------- data


@dataclass
class EvalSet:
    name: str
    frame: pd.DataFrame  # columns: id, clean, lang, task labels, plus group columns
    groups: list[str]  # columns to break scores down by


def load_public(cfg: Config) -> pd.DataFrame:
    """public.parquet with language and cleaned text."""
    processed = cfg.path("data") / "processed"
    public = pd.read_parquet(processed / "public.parquet")
    langs = pd.read_parquet(processed / "languages.parquet")
    df = public.merge(langs, on="id", how="left", validate="one_to_one")
    df["lang"] = df["lang"].fillna("und")
    df["clean"] = df["text"].map(clean_text)
    return df


def load_gold(cfg: Config) -> pd.DataFrame:
    """The Kannada gold messages with their labels (D29/D30)."""
    gold_dir = cfg.path("data") / "gold"
    msgs = pd.read_csv(gold_dir / "team_messages.csv", dtype=str, keep_default_na=False)
    labels = pd.read_csv(gold_dir / "gold_labels.csv", dtype=str, keep_default_na=False)
    df = msgs[["message_id", "writer_id", "text", "script"]].merge(
        labels[["message_id", "actionable", "category", "label_status"]],
        on="message_id",
        validate="one_to_one",
    )
    df = df.rename(columns={"message_id": "id"})
    df["actionable"] = (df["actionable"].str.lower() == "true").astype("boolean")
    df["category"] = df["category"].astype("string")
    df["informative"] = pd.Series(pd.NA, index=df.index, dtype="boolean")
    df["lang"] = df["script"].map(GOLD_LANG).fillna("und")
    df["clean"] = df["text"].map(clean_text)
    return df


def eval_sets(cfg: Config, public: pd.DataFrame) -> list[EvalSet]:
    processed = cfg.path("data") / "processed"
    test = public[public["split"] == "test"]
    multi = pd.read_parquet(processed / "multilingual.parquet")
    multi = multi[multi["split"] == "test"].copy()
    multi["clean"] = multi["text"].map(clean_text)
    gold = load_gold(cfg)
    gold["checked"] = np.where(gold["label_status"] == "confirmed", "confirmed", "disputed")
    return [
        EvalSet("public_test", test, ["source", "lang"]),
        EvalSet("multilingual_test", multi, ["lang", "origin"]),
        EvalSet("kannada_gold", gold, ["lang", "checked", "writer_id"]),
    ]


def task_target(df: pd.DataFrame, task: str, run: BaselineRun) -> pd.Series:
    """The label column for ``task`` (weak categories fill gaps when the run asks)."""
    y = df[task]
    if task == "category" and run.weak_category and "weak_category" in df:
        y = y.fillna(df["weak_category"])
    return y


# --------------------------------------------------------------------------- models


def make_vectorizer(bc: BaselinesConfig):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion

    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=tuple(bc.word_ngrams),
                    min_df=2,
                    sublinear_tf=True,
                    max_features=bc.max_word_features,
                    token_pattern=r"(?u)[\wऀ-ॿಀ-೿]+",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=tuple(bc.char_ngrams),
                    min_df=3,
                    sublinear_tf=True,
                    max_features=bc.max_char_features,
                ),
            ),
        ]
    )


def candidates(bc: BaselinesConfig, seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC

    for c in bc.lr_c:
        yield (
            "lr",
            c,
            LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=seed),
        )
    for c in bc.svm_c:
        yield "svm", c, LinearSVC(C=c, class_weight="balanced", random_state=seed)


def _dev_score(task: str, y: pd.Series, pred: np.ndarray, categories: list[str]) -> float:
    if task in BINARY:
        s = binary_scores(y.astype(bool), pred)
        return s.get("macro_f1") or 0.0
    return category_scores(y.astype(str), pred, categories)[0].get("macro_f1") or 0.0


def _fit_predict_mask(y: pd.Series) -> np.ndarray:
    return y.notna().to_numpy()


def train_run(
    name: str,
    run: BaselineRun,
    public: pd.DataFrame,
    bc: BaselinesConfig,
    categories: list[str],
    seed: int,
) -> dict[str, Any]:
    """Fit the vectoriser and pick the best model per task on dev. Returns fitted parts."""
    train = public[public["split"] == "train"]
    dev = public[public["split"] == "dev"]
    if run.train_langs == "en":
        train, dev = train[train["lang"] == "en"], dev[dev["lang"] == "en"]
    key = romanised_key if run.romanised_key else (lambda t: t)
    t0 = time.time()
    vec = make_vectorizer(bc)
    x_train = vec.fit_transform(train["clean"].map(key))
    x_dev = vec.transform(dev["clean"].map(key))
    log.info("%s: %d train rows, %d features (%.0fs)", name, x_train.shape[0], x_train.shape[1],
             time.time() - t0)  # fmt: skip

    models: dict[str, Any] = {}
    selection: dict[str, Any] = {}
    for task in TASKS:
        y_tr, y_dv = task_target(train, task, run), task_target(dev, task, run)
        m_tr, m_dv = _fit_predict_mask(y_tr), _fit_predict_mask(y_dv)
        ytr = y_tr[m_tr].astype(bool if task in BINARY else str).to_numpy()
        tried = []
        best = None
        for kind, c, model in candidates(bc, seed):
            model.fit(x_train[m_tr], ytr)
            score = _dev_score(task, y_dv[m_dv], model.predict(x_dev[m_dv]), categories)
            tried.append({"model": kind, "C": c, "dev_macro_f1": round(score, 4)})
            if best is None or score > best[0]:
                best = (score, kind, c, model)
        assert best is not None
        models[task] = best[3]
        selection[task] = {
            "model": best[1],
            "C": best[2],
            "dev_macro_f1": round(best[0], 4),
            "train_rows": int(m_tr.sum()),
            "dev_rows": int(m_dv.sum()),
            "tried": tried,
        }
        log.info("%s/%s: best %s C=%s dev macro-F1 %.3f", name, task, best[1], best[2], best[0])
    return {"vectorizer": vec, "key": run.romanised_key, "models": models, "selection": selection}


def predict(fitted: dict[str, Any], texts: pd.Series) -> dict[str, np.ndarray]:
    key = romanised_key if fitted["key"] else (lambda t: t)
    x = fitted["vectorizer"].transform(texts.map(key))
    return {task: m.predict(x) for task, m in fitted["models"].items()}


def score_sets(
    run_name: str,
    predict_fn: Callable[[pd.DataFrame], dict[str, np.ndarray]],
    sets: list[EvalSet],
    categories: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], pd.DataFrame]:
    """Scores per (set, group, task), per-class rows, and gold predictions.

    ``predict_fn`` maps an eval frame to predictions per task (any model family).
    """
    rows: list[dict[str, Any]] = []
    per_class: list[dict[str, Any]] = []
    gold_pred = pd.DataFrame()
    for es in sets:
        df = es.frame
        preds = predict_fn(df)
        if es.name == "kannada_gold":
            gold_pred = pd.DataFrame(
                {
                    "id": df["id"].to_numpy(),
                    "run": run_name,
                    "actionable_true": df["actionable"].to_numpy(),
                    "actionable_pred": preds["actionable"],
                    "category_true": df["category"].to_numpy(),
                    "category_pred": preds["category"],
                    "label_status": df["label_status"].to_numpy(),
                }
            )
        groups: list[tuple[str, str, np.ndarray]] = [("all", "all", np.ones(len(df), bool))]
        for g in es.groups:
            for v in sorted(df[g].dropna().unique()):
                groups.append((g, str(v), (df[g] == v).to_numpy()))
        for gcol, gval, gmask in groups:
            for task in TASKS:
                y = df[task]
                m = gmask & y.notna().to_numpy()
                if not m.any():
                    continue
                base = {"run": run_name, "set": es.name, "group": gcol, "value": gval,
                        "task": task}  # fmt: skip
                small = es.name == "kannada_gold"  # 61 rows: report 95% bootstrap intervals
                if task in BINARY:
                    yb = y[m].astype(bool).to_numpy()
                    pb = preds[task][m].astype(bool)
                    sc = binary_scores(pd.Series(yb), pb)
                    if small and yb.any():
                        sc["recall_ci95"] = bootstrap_ci(yb, pb, _recall)
                        sc["f1_ci95"] = bootstrap_ci(yb, pb, _f1)
                    rows.append(base | sc)
                else:
                    yc = y[m].astype(str).to_numpy()
                    s, pc = category_scores(pd.Series(yc), preds[task][m], categories)
                    if small:
                        s["macro_f1_ci95"] = bootstrap_ci(yc, preds[task][m].astype(str), _macro_f1)
                    rows.append(base | s)
                    per_class.extend(base | r for r in pc)
    return rows, per_class, gold_pred


def run(cfg: Config, results: Path) -> dict[str, Any]:
    """Train every configured run, score it on every test set and write the results."""
    import joblib

    bc = cfg.app.baselines
    if bc is None:
        raise ValueError("configs/default.yaml has no 'baselines' section")
    categories = cfg.label_mapping.categories
    seed = cfg.app.seed

    public = load_public(cfg)
    public, dedup = drop_exact_retweets(public)
    log.info("exact repeats dropped from train: %s", dedup)
    sets = eval_sets(cfg, public)

    all_rows, all_pc, gold_preds, selection = [], [], [], {}
    model_dir = cfg.path("models") / "baselines"
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, r in bc.runs.items():
        fitted = train_run(name, r, public, bc, categories, seed)
        selection[name] = {"settings": r.model_dump(), "tasks": fitted["selection"]}
        rows, pc, gp = score_sets(
            name, lambda df, f=fitted: predict(f, df["clean"]), sets, categories
        )
        all_rows += rows
        all_pc += pc
        gold_preds.append(gp)
        if name == bc.main_run:
            joblib.dump(fitted, model_dir / f"{name}.joblib", compress=3)

    results.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(all_rows)
    scores.to_csv(results / "baselines_scores.csv", index=False)
    pd.DataFrame(all_pc).to_csv(results / "baselines_per_class.csv", index=False)
    pd.concat(gold_preds).to_csv(results / "baselines_gold_predictions.csv", index=False)
    report = {
        "train_dedup": dedup,
        "eval_sets": {es.name: len(es.frame) for es in sets},
        "selection": selection,
    }
    (results / "baselines.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
