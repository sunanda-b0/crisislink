"""Dedup evaluation on the real Kannada gold set (spec Phase 3: "tune similarity and
distance thresholds ... on a held-out set of labelled duplicate pairs").

Truth: messages written from the same scenario card describe the same incident
(61 messages, 53 incidents, 8 cross-writer pairs). Cards marked ``near_of`` another card
are different incidents near the same place: hard negatives.

Inputs per message, all produced by the pipeline (no gold shortcuts):
- point: rule place mentions -> geocoder (Phase 4);
- arrival minute: the card's ``minute`` (writer A) or ``minute_b`` (writer B);
- text: sentence embedding of the cleaned text.

There is only one small labelled set, so thresholds are chosen with card-grouped
cross-validation: tuned on the other folds, scored on the held-out fold. The in-sample
grid is reported too, marked optimistic.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crisislink.common.config import Config
from crisislink.common.logging_setup import get_logger
from crisislink.dedup.incidents import Thresholds, bcubed, cluster, pairwise_scores
from crisislink.preprocessing.clean import clean_text

log = get_logger(__name__)

NO_LIMIT = 1e9


def gold_frame(cfg: Config) -> pd.DataFrame:
    """Gold messages with truth incident, geocoded point and arrival minute."""
    from crisislink.geocoding.gazetteer import build_gazetteer
    from crisislink.geocoding.geocoder import Geocoder
    from crisislink.nlp.rules import extract, load_aliases

    data = cfg.path("data")
    gold = data / "gold"
    msgs = pd.read_csv(gold / "team_messages.csv", dtype=str, keep_default_na=False)
    cards = pd.read_csv(gold / "scenario_cards.csv", dtype=str, keep_default_na=False)
    msgs = msgs.merge(cards[["card_id", "minute", "minute_b", "near_of"]], on="card_id")
    msgs["minute"] = np.where(msgs["role"] == "B", msgs["minute_b"], msgs["minute"]).astype(float)

    raw = sorted((data / "raw" / "osm").glob("*.json"))
    aliases_path = data / "gazetteer" / "aliases.csv"
    geo = Geocoder(build_gazetteer(raw, aliases_path))
    rule_aliases = load_aliases(aliases_path)
    lat, lon, place = [], [], []
    for text in msgs["text"]:
        m = geo.geocode([e.text for e in extract(text, rule_aliases) if e.type == "LOCATION"])
        lat.append(m.lat if m else np.nan)
        lon.append(m.lon if m else np.nan)
        place.append(m.name if m else "")
    msgs["lat"], msgs["lon"], msgs["place"] = lat, lon, place
    msgs["clean"] = msgs["text"].map(clean_text)
    msgs["truth"] = pd.factorize(msgs["card_id"])[0]
    return msgs


def embed(cfg: Config, key: str, texts: list[str]) -> np.ndarray:
    if key == "tfidf_char":
        from sklearn.feature_extraction.text import TfidfVectorizer

        x = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit_transform(texts)
        return x.toarray()  # rows are L2-normalised already
    from crisislink.nlp.encoders import Encoder, download

    hc = cfg.app.encoder_heads
    max_length = hc.max_length if hc else 64  # same as the classifier heads and simulator
    return Encoder(key, download(cfg, key), max_length=max_length).encode(texts)


def score(df: pd.DataFrame, emb: np.ndarray | None, th: Thresholds) -> dict[str, Any]:
    pred = cluster(emb, df["lat"].to_numpy(), df["lon"].to_numpy(), df["minute"].to_numpy(), th)
    truth = df["truth"].to_numpy()
    return {
        "pred": pred,
        "pairwise": pairwise_scores(truth, pred),
        "bcubed": bcubed(truth, pred),
        "incidents": int(len(set(pred))),
    }


def grid(cfg: Config, text: bool = True) -> list[Thresholds]:
    d = cfg.app.dedup
    texts = d.grid_text if text else [0.0]
    return [Thresholds(*t) for t in itertools.product(texts, d.grid_km, d.grid_minutes)]


def best(df: pd.DataFrame, emb: np.ndarray | None, ths: list[Thresholds]) -> Thresholds:
    """Highest B-cubed F1; ties go to the stricter setting (fewer wrong merges)."""
    scored = [(score(df, emb, th)["bcubed"]["f1"], -th.km, -th.minutes, th.text, th) for th in ths]
    return max(scored, key=lambda s: s[:4])[4]


def cross_validated(
    df: pd.DataFrame, emb: np.ndarray | None, ths: list[Thresholds], folds: int, seed: int
) -> dict[str, Any]:
    """Card-grouped CV. Fold k's thresholds are tuned on the other folds; then the WHOLE
    set is clustered with them (so wrong merges across folds can still happen), and only
    fold k's messages (B-cubed) and pairs (pairwise) are scored with that clustering.
    A pair whose messages sit in two folds is scored with the lower fold's thresholds."""
    from sklearn.model_selection import StratifiedGroupKFold

    has_pair = df.groupby("card_id")["card_id"].transform("size").gt(1).astype(int)
    split = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    truth = df["truth"].to_numpy()
    n = len(df)
    fold = np.empty(n, dtype=int)
    preds, chosen = [], []
    for k, (tr, te) in enumerate(split.split(df, has_pair, groups=df["card_id"])):
        fold[te] = k
        th = best(df.iloc[tr], None if emb is None else emb[tr], ths)
        chosen.append(th.__dict__)
        preds.append(score(df, emb, th)["pred"])

    iu, ju = np.triu_indices(n, k=1)
    pair_fold = np.minimum(fold[iu], fold[ju])
    t_same = truth[iu] == truth[ju]
    p_same = np.array(
        [preds[f][i] == preds[f][j] for i, j, f in zip(iu, ju, pair_fold, strict=True)]
    )
    tp = int((t_same & p_same).sum())
    fp = int((~t_same & p_same).sum())
    fn = int((t_same & ~p_same).sum())
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    b_p, b_r = np.empty(n), np.empty(n)
    for i in range(n):
        p = preds[fold[i]]
        same_p, same_t = p == p[i], truth == truth[i]
        both = (same_p & same_t).sum()
        b_p[i], b_r[i] = both / same_p.sum(), both / same_t.sum()
    bp, br = float(b_p.mean()), float(b_r.mean())
    return {
        "pairwise": {"precision": prec, "recall": rec,
                     "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                     "tp": tp, "fp": fp, "fn": fn},
        "bcubed": {"precision": bp, "recall": br, "f1": 2 * bp * br / (bp + br)},
        "chosen_per_fold": chosen,
    }  # fmt: skip


def hard_negatives(df: pd.DataFrame, pred: np.ndarray) -> dict[str, int]:
    """near_of card pairs that are both in the gold set, and how many were merged."""
    card_pred = dict(zip(df["card_id"], pred, strict=True))
    pairs = [
        (c, n)
        for c, n in df[["card_id", "near_of"]].drop_duplicates().itertuples(index=False)
        if n and n in card_pred
    ]
    merged = sum(card_pred[c] == card_pred[n] for c, n in pairs)
    return {"pairs_in_gold": len(pairs), "wrongly_merged": int(merged)}


def _row(name: str, res: dict[str, Any]) -> dict[str, Any]:
    pw, b3 = res["pairwise"], res["bcubed"]
    return {
        "setting": name,
        "pair_precision": round(pw["precision"], 3),
        "pair_recall": round(pw["recall"], 3),
        "pair_f1": round(pw["f1"], 3),
        "bcubed_precision": round(b3["precision"], 3),
        "bcubed_recall": round(b3["recall"], 3),
        "bcubed_f1": round(b3["f1"], 3),
        "tp": pw["tp"],
        "fp": pw["fp"],
        "fn": pw["fn"],
    }


def run(cfg: Config, results: Path) -> dict[str, Any]:
    d = cfg.app.dedup
    df = gold_frame(cfg)
    log.info(
        "dedup gold: %d messages, %d incidents, %d without a place",
        len(df),
        df["truth"].nunique(),
        int(df["lat"].isna().sum()),
    )
    keys = [d.embedding_model, *d.compare_models, "tfidf_char"]
    embs = {k: embed(cfg, k, df["clean"].tolist()) for k in keys}
    seed = cfg.app.seed

    rows, report = [], {"messages": len(df), "incidents": int(df["truth"].nunique())}
    report["messages_without_place"] = int(df["lat"].isna().sum())
    truth = df["truth"].to_numpy()
    none = np.arange(len(df))
    rows.append(_row("no_dedup", {"pairwise": pairwise_scores(truth, none),
                                  "bcubed": bcubed(truth, none)}))  # fmt: skip

    default = Thresholds(d.text_threshold, d.distance_km, d.window_minutes)
    main = embs[d.embedding_model]
    res = score(df, main, default)
    rows.append(_row(f"{d.embedding_model}_config", res))
    report["config"] = {"thresholds": default.__dict__, **hard_negatives(df, res["pred"])}

    for key in keys:
        cv = cross_validated(df, embs[key], grid(cfg), d.cv_folds, seed)
        rows.append(_row(f"{key}_cv", cv))
        report[f"{key}_cv_chosen"] = cv["chosen_per_fold"]
        th = best(df, embs[key], grid(cfg))
        res = score(df, embs[key], th)
        rows.append(_row(f"{key}_in_sample_best", res))
        report[f"{key}_in_sample_best"] = {"thresholds": th.__dict__,
                                           **hard_negatives(df, res["pred"])}  # fmt: skip

    # ablations: place + time only; text only (no place or time limit)
    cv = cross_validated(df, None, grid(cfg, text=False), d.cv_folds, seed)
    rows.append(_row("place_time_only_cv", cv))
    text_only = [Thresholds(t, NO_LIMIT, NO_LIMIT) for t in d.grid_text]
    cv = cross_validated(df, main, text_only, d.cv_folds, seed)
    rows.append(_row(f"{d.embedding_model}_text_only_cv", cv))

    # cosine of true pairs vs other pairs, per encoder
    same = truth[:, None] == truth[None, :]
    iu = np.triu_indices(len(df), k=1)
    report["cosine"] = {
        k: {
            "true_pairs_median": round(float(np.median((e @ e.T)[iu][same[iu]])), 3),
            "other_pairs_p95": round(float(np.percentile((e @ e.T)[iu][~same[iu]], 95)), 3),
        }
        for k, e in embs.items()
    }
    gaps = [
        abs(g["minute"].iloc[0] - g["minute"].iloc[1])
        for _, g in df.groupby("card_id")
        if len(g) == 2
    ]
    report["true_pair_gap_minutes"] = sorted(float(x) for x in gaps)

    table = pd.DataFrame(rows)
    results.mkdir(parents=True, exist_ok=True)
    table.to_csv(results / "dedup_scores.csv", index=False)
    report["scores"] = rows
    (results / "dedup.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    log.info("\n%s", table.to_string(index=False))
    return report
