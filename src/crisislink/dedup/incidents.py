"""Spatio-temporal text clustering of help messages into incidents (spec Layer 5).

Two messages are linked when all three hold:
- text: cosine similarity of their sentence embeddings >= ``text``;
- place: geocoded points within ``km`` (a message with no place is never linked);
- time: arrival gap within ``minutes``.

This is DBSCAN on one combined distance,
``max((1 - cos) / (1 - text), dist / km, gap / minutes)``, with ``eps = 1`` and
``min_samples = 1``. Each cluster is one incident, and its number of reports is the
confirmation signal used by the priority score.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EARTH_KM = 6371.0088


@dataclass(frozen=True)
class Thresholds:
    text: float
    km: float
    minutes: float


def distance_km_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Haversine distances; NaN coordinates give inf (no place, never linked)."""
    la, lo = np.radians(lat)[:, None], np.radians(lon)[:, None]
    a = np.sin((la - la.T) / 2) ** 2 + np.cos(la) * np.cos(la.T) * np.sin((lo - lo.T) / 2) ** 2
    d = 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return np.where(np.isnan(d), np.inf, d)


def combined_distance(
    emb: np.ndarray | None,
    lat: np.ndarray,
    lon: np.ndarray,
    minute: np.ndarray,
    th: Thresholds,
) -> np.ndarray:
    """Pairwise distance where <= 1 means "same incident". ``emb=None`` ignores text."""
    parts = [distance_km_matrix(lat, lon) / th.km]
    gap = np.abs(minute[:, None] - minute[None, :])
    parts.append(gap / th.minutes)
    if emb is not None:
        cos = np.clip(emb @ emb.T, -1, 1)
        parts.append((1 - cos) / max(1 - th.text, 1e-9))
    d = np.maximum.reduce(parts)
    np.fill_diagonal(d, 0)
    return d


def cluster(
    emb: np.ndarray | None,
    lat: np.ndarray,
    lon: np.ndarray,
    minute: np.ndarray,
    th: Thresholds,
) -> np.ndarray:
    """Incident label per message (0..k-1)."""
    from sklearn.cluster import DBSCAN

    n = len(minute)
    if n == 0:
        return np.zeros(0, dtype=int)
    d = combined_distance(emb, lat, lon, minute, th)
    d = np.where(np.isfinite(d), d, 1e6)
    return DBSCAN(eps=1.0, min_samples=1, metric="precomputed").fit_predict(d)


# -- metrics -----------------------------------------------------------------------------


def _same(labels: np.ndarray) -> np.ndarray:
    lab = np.asarray(labels)
    m = lab[:, None] == lab[None, :]
    return m[np.triu_indices(len(lab), k=1)]


def pairwise_scores(truth: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Precision/recall/F1 over all message pairs ("same incident" = positive)."""
    t, p = _same(truth), _same(pred)
    tp, fp, fn = int((t & p).sum()), int((~t & p).sum()), int((t & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def bcubed(truth: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """B-cubed precision/recall/F1 (Bagga & Baldwin 1998), averaged over messages."""
    t, p = np.asarray(truth), np.asarray(pred)
    st, sp = t[:, None] == t[None, :], p[:, None] == p[None, :]
    both = (st & sp).sum(1)
    prec = float(np.mean(both / sp.sum(1)))
    rec = float(np.mean(both / st.sum(1)))
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


# -- incidents ---------------------------------------------------------------------------


def make_incidents(msgs: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """One row per incident from messages with ``message_id, lat, lon, minute``.

    The point is the mean of the members' points; the arrival is the first report.
    """
    df = msgs.assign(incident=labels)
    out = df.groupby("incident").agg(
        first_minute=("minute", "min"),
        last_minute=("minute", "max"),
        reports=("message_id", "size"),
        lat=("lat", "mean"),
        lon=("lon", "mean"),
        message_ids=("message_id", lambda s: "|".join(s)),
    )
    return out.reset_index()
