from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crisislink.dedup.incidents import (
    Thresholds,
    bcubed,
    cluster,
    distance_km_matrix,
    make_incidents,
    pairwise_scores,
)

TH = Thresholds(text=0.5, km=0.3, minutes=60)


def unit(*rows: list[float]) -> np.ndarray:
    e = np.array(rows, dtype=float)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def test_all_three_conditions_needed() -> None:
    emb = unit([1, 0], [1, 0.1], [1, 0], [1, 0], [0, 1])
    lat = np.array([12.93, 12.9301, 12.95, 12.93, 12.93])  # 3rd is ~2 km away
    lon = np.array([77.68, 77.6801, 77.68, 77.68, 77.68])
    minute = np.array([0, 20, 10, 300, 15])  # 4th arrives 5 h later
    lab = cluster(emb, lat, lon, minute, TH)
    assert lab[0] == lab[1]  # same text, place, time
    assert len({lab[0], lab[2], lab[3], lab[4]}) == 4  # far / late / different text


def test_no_place_never_links() -> None:
    emb = unit([1, 0], [1, 0])
    lab = cluster(emb, np.array([np.nan, 12.9]), np.array([np.nan, 77.6]), np.zeros(2), TH)
    assert lab[0] != lab[1]
    assert np.isinf(distance_km_matrix(np.array([np.nan, 1.0]), np.array([0.0, 0.0]))[0, 1])


def test_text_ignored_when_no_embeddings() -> None:
    lab = cluster(None, np.array([12.9, 12.9]), np.array([77.6, 77.6]), np.array([0, 5]), TH)
    assert lab[0] == lab[1]


def test_metrics() -> None:
    truth = np.array([0, 0, 1, 2])
    assert pairwise_scores(truth, truth)["f1"] == 1.0
    singletons = np.arange(4)
    pw = pairwise_scores(truth, singletons)
    assert (pw["tp"], pw["fn"], pw["recall"]) == (0, 1, 0.0)
    b3 = bcubed(truth, singletons)
    assert b3["precision"] == 1.0 and b3["recall"] == pytest.approx(0.75)
    allone = np.zeros(4)
    assert bcubed(truth, allone)["recall"] == 1.0
    assert pairwise_scores(truth, allone)["fp"] == 5


def test_make_incidents() -> None:
    msgs = pd.DataFrame({"message_id": ["a", "b", "c"], "lat": [1.0, 3.0, 5.0],
                         "lon": [2.0, 2.0, 2.0], "minute": [10.0, 5.0, 7.0]})  # fmt: skip
    inc = make_incidents(msgs, np.array([0, 0, 1]))
    first = inc.iloc[0]
    assert (first.reports, first.first_minute, first.lat, first.message_ids) == (2, 5.0, 2.0, "a|b")
