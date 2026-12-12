"""Geocoding accuracy on the Kannada gold messages (spec: % within 500 m / 1 km).

Truth: each message's scenario card names the place (landmark, else locality); its point
comes from the gazetteer through the hand-checked ``osm_name`` links in
``data/gazetteer/aliases.csv``. The geocoder only sees the message's own place mentions,
so the test is whether messy mentions ("ಬೆಳ್ಳಂದೂರಲ್ಲಿ", "Bellanduru", "Hope Farm junction")
reach the right place. Two inputs are scored:

- ``gold_mentions``: the checked LOCATION marks (``data/gold/entities.csv``);
- ``rule_mentions``: what the rule extractor finds (end to end);
- ``gold_mentions_osm_only``: checked marks, gazetteer without the hand-made aliases.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crisislink.common.config import Config
from crisislink.geocoding.gazetteer import build_gazetteer, common_words, places_file
from crisislink.geocoding.geocoder import KIND_WORDS, Geocoder, km, prefer_area
from crisislink.nlp.rules import extract, load_aliases


def place_point(gz: pd.DataFrame, aliases: pd.DataFrame, place: str) -> tuple[float, float] | None:
    row = aliases[aliases["place"].str.lower() == place.lower()]
    target = row["osm_name"].iloc[0] if len(row) else place
    if not target:
        return None
    pts = gz[gz["name"].str.lower() == target.lower()].drop_duplicates("place_id")
    if pts.empty:
        return None
    words = set(target.lower().split())
    pts = prefer_area(pts, {KIND_WORDS[w] for w in words if w in KIND_WORDS})
    lat, lon = pts["lat"].median(), pts["lon"].median()
    near = [km(lat, lon, r.lat, r.lon) <= 1.5 for r in pts.itertuples()]
    pts = pts[near] if any(near) else pts
    return float(pts["lat"].mean()), float(pts["lon"].mean())


def summarise(df: pd.DataFrame) -> dict[str, Any]:
    err = df["error_km"]
    n = len(df)
    return {
        "messages": n,
        "resolved": int(err.notna().sum()),
        "within_500m": round(float((err <= 0.5).sum() / n), 3) if n else None,
        "within_1km": round(float((err <= 1.0).sum() / n), 3) if n else None,
        "median_error_km": round(float(err.median()), 3) if err.notna().any() else None,
    }


def run(cfg: Config, results: Path) -> dict[str, Any]:
    data = cfg.path("data")
    raw = [places_file(data)]
    if not raw:
        raise FileNotFoundError("no OSM extract: run `python -m crisislink fetch-gazetteer`")
    aliases_path = data / "gazetteer" / "aliases.csv"
    gz = build_gazetteer(raw, aliases_path)
    gz.to_parquet(data / "gazetteer" / "gazetteer.parquet", index=False)
    aliases = pd.read_csv(aliases_path, dtype=str, keep_default_na=False)
    geo = Geocoder(gz, common_words=common_words(data))
    # Ablation: OSM names only. aliases.csv was partly written after reading the gold
    # messages (P4-1), so the score with aliases is optimistic.
    geo_osm = Geocoder(build_gazetteer(raw, None))

    gold = data / "gold"
    msgs = pd.read_csv(gold / "team_messages.csv", dtype=str, keep_default_na=False)
    cards = pd.read_csv(gold / "scenario_cards.csv", dtype=str, keep_default_na=False)
    labels = pd.read_csv(gold / "gold_labels.csv", dtype=str, keep_default_na=False)
    ents = pd.read_csv(gold / "entities.csv", dtype=str, keep_default_na=False)
    msgs = msgs.merge(cards[["card_id", "locality", "landmark"]], on="card_id")
    msgs = msgs.merge(labels[["message_id", "actionable"]], on="message_id")
    rule_aliases = load_aliases(aliases_path)

    rows = []
    for r in msgs.itertuples():
        truth_name = r.landmark or r.locality
        truth = place_point(gz, aliases, truth_name) or place_point(gz, aliases, r.locality)
        gold_m = ents[(ents["message_id"] == r.message_id) & (ents["type"] == "LOCATION")]["text"]
        rule_m = [e.text for e in extract(r.text, rule_aliases) if e.type == "LOCATION"]
        runs = (
            ("gold_mentions", list(gold_m), geo),
            ("rule_mentions", rule_m, geo),
            ("gold_mentions_osm_only", list(gold_m), geo_osm),
            # D47: place names found by scanning the text for any gazetteer name
            ("scan_mentions", geo.find_mentions(r.text), geo),
        )
        for source, mentions, g in runs:
            m = g.geocode(mentions)
            err = km(truth[0], truth[1], m.lat, m.lon) if (m and truth) else np.nan
            rows.append({
                "message_id": r.message_id, "source": source, "script": r.script,
                "writer_id": r.writer_id, "actionable": r.actionable, "truth_place": truth_name,
                "truth_found": truth is not None, "mentions": " | ".join(mentions),
                "matched": m.name if m else "", "level": m.level if m else None,
                "method": m.method if m else "",
                "error_km": round(err, 3) if err == err else np.nan,
            })  # fmt: skip
    out = pd.DataFrame(rows)
    results.mkdir(parents=True, exist_ok=True)
    out.to_csv(results / "geocoding_gold.csv", index=False, encoding="utf-8")

    scored = out[out["truth_found"]]
    report: dict[str, Any] = {
        "gazetteer": {
            "names": int(len(gz)),
            "places": int(gz["place_id"].nunique()),
            "kannada_names": int((gz["script"] == "kannada").sum()),
        },  # fmt: skip
        "messages_without_card_place": int(
            (out.loc[out["source"] == "gold_mentions", "truth_place"] == "").sum()
        ),
        "truth_not_in_gazetteer": sorted(
            out.loc[~out["truth_found"] & (out["truth_place"] != ""), "truth_place"]
            .unique()
            .tolist()
        ),
    }
    for source, df in scored.groupby("source"):
        report[source] = {
            "all": summarise(df),
            "with_place_mention": summarise(df[df["mentions"] != ""]),
            "actionable": summarise(df[df["actionable"].str.lower() == "true"]),
            "by_script": {k: summarise(g) for k, g in df.groupby("script")},
        }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (results / "geocoding.json").write_text(text, encoding="utf-8")
    return report
