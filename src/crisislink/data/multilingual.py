"""Real non-English test data and per-row languages (Phase 1b, D23).

Outputs in ``data/processed/``:

* ``languages.parquet``          ``id, lang`` for every row of ``public.parquet``
  (language of ``text``), so training can be restricted to English for the
  cross-lingual experiment.
* ``multilingual.parquet``       real non-English messages with labels: the dev and test
  rows of CrisisLexT26 whose tweet is not English, and the original-language text of the
  Disaster Response dev and test messages (mostly Haitian Creole SMS, Haiti 2010).
  Same label columns as ``public.parquet`` plus ``lang`` and ``origin``.
* ``multilingual_report.json``   counts and method notes.

Tweets use the shared language ID (``crisislink.preprocessing.langid``: script rule, then
fastText lid.176). fastText does poorly on the unaccented, misspelled Creole SMS (it
spreads them over ~30 languages), so Disaster Response originals are first sorted into
Creole / French by function words (``creole_or_french``); undecided ones fall back to
fastText, kept only if it says English, French or Spanish with probability >= 0.8.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from crisislink.common.config import Config
from crisislink.common.logging_setup import get_logger
from crisislink.preprocessing.langid import UND, Predictor, clean_for_langid, detect

log = get_logger(__name__)

LABEL_COLUMNS = ["actionable", "category", "weak_category", "informative", "lossy"]
OUT_COLUMNS = ["id", "source", "event", "split", "lang", "origin", "text", *LABEL_COLUMNS]
ORIGINAL_FALLBACK = frozenset({"en", "fr", "es"})
_TOKEN = re.compile(r"[a-zà-ÿ']+")

# Frequent function / everyday words that the two languages do not share.
CREOLE = frozenset(
    [
        "mwen",
        "nou",
        "yo",
        "pa",
        "ki",
        "nan",
        "pou",
        "gen",
        "ak",
        "li",
        "bezwen",
        "manje",
        "dlo",
        "kote",
        "konnye",
        "kounye",
        "yon",
        "ap",
        "kay",
        "tanpri",
        "paske",
        "pral",
        "fanmi",
        "jodi",
        "moun",
        "anpil",
        "poko",
        "toujou",
        "ede",
        "voye",
        "lan",
        "sou",
        "konn",
        "kap",
        "kijan",
        "kisa",
        "kounya",
        "ankò",
        "mezi",
        "deja",
        "pwoblem",
        "lajan",
        "travay",
        "lekol",
    ]
)
FRENCH = frozenset(
    [
        "je",
        "nous",
        "vous",
        "les",
        "des",
        "est",
        "une",
        "avec",
        "dans",
        "pour",
        "que",
        "qui",
        "sont",
        "mais",
        "pas",
        "suis",
        "cette",
        "aux",
        "du",
        "au",
        "il",
        "elle",
        "ils",
        "sur",
        "par",
        "été",
        "avons",
        "avez",
        "mon",
        "votre",
        "notre",
        "leur",
        "très",
    ]
)


def creole_or_french(text: str | None) -> str | None:
    """``ht`` or ``fr`` when function words clearly point one way (2+ more), else None."""
    tokens = _TOKEN.findall((text or "").lower())
    ht = sum(t in CREOLE for t in tokens)
    fr = sum(t in FRENCH or t.startswith("j'") for t in tokens)
    if ht >= 2 and ht >= fr + 2:
        return "ht"
    if fr >= 2 and fr >= ht + 2:
        return "fr"
    return None


def detect_original_lang(text: str | None, lid: Predictor) -> str:
    """Language of a Disaster Response original: Creole/French rule, then a strict fallback.

    In a spot check, fastText and langdetect labelled Creole they could not place as
    English, Tagalog, Norwegian, Vietnamese and others, so the fallback only accepts a
    confident English, French or Spanish.
    """
    decided = creole_or_french(text)
    if decided:
        return decided
    t = clean_for_langid(text)
    if not t:
        return UND
    lang, prob = lid.predict(t)
    return lang if lang in ORIGINAL_FALLBACK and prob >= 0.8 else UND


def read_drm_originals(raw_dir: Path) -> pd.DataFrame:
    """Disaster Response ``original`` text, keyed by the same ids as ``public.parquet``."""
    frames = []
    for split, fname in [("train", "train"), ("dev", "validation"), ("test", "test")]:
        df = pd.read_parquet(raw_dir / "disaster_response" / f"{fname}.parquet")
        frames.append(
            pd.DataFrame(
                {
                    "id": [f"disaster_response:{split}:{i}" for i in range(len(df))],
                    "original": df["original"].fillna("").str.strip(),
                    "message": df["message"].fillna("").str.strip(),
                }
            )
        )
    out = pd.concat(frames, ignore_index=True)
    keep = (out["original"] != "") & (out["original"].str.lower() != out["message"].str.lower())
    return out.loc[keep, ["id", "original"]].reset_index(drop=True)


def build_multilingual(
    public: pd.DataFrame, originals: pd.DataFrame, languages: pd.Series, lid: Predictor
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Real non-English dev/test rows from the public table and the DRM originals.

    ``languages`` is the language of ``public.text``, aligned with ``public``.
    """
    pub = public.assign(lang=languages.to_numpy())
    held_out = pub["split"].isin(["dev", "test"])

    tweets = pub[held_out & (pub["source"] == "crisislext26") & ~pub["lang"].isin(["en", UND])]
    tweets = tweets.assign(origin="tweet")

    drm = pub[held_out & (pub["source"] == "disaster_response")].drop(columns=["text", "lang"])
    drm = drm.merge(originals, on="id", how="inner").rename(columns={"original": "text"})
    drm["lang"] = [detect_original_lang(t, lid) for t in drm["text"]]
    drm = drm[~drm["lang"].isin(["en", UND])]
    drm = drm.assign(origin="sms_original", id=drm["id"] + ":original")

    out = pd.concat([tweets, drm], ignore_index=True)[OUT_COLUMNS]
    out = out.sort_values(["source", "split", "id"], kind="stable").reset_index(drop=True)
    report = {
        "rows": len(out),
        "by_source_split_lang": {
            f"{s}/{sp}/{lg}": int(n)
            for (s, sp, lg), n in out.groupby(["source", "split", "lang"]).size().items()
        },
        "method": (
            "tweets: script rule then fastText lid.176 (prob >= 0.5, >= 3 words); "
            "Disaster Response originals: Creole/French function-word rule, then fastText "
            "only for en/fr/es with prob >= 0.8"
        ),
    }
    return out, report


def prepare_multilingual(cfg: Config) -> Path:
    """Write ``languages.parquet``, ``multilingual.parquet`` and the report."""
    from crisislink.preprocessing.langid import load_langid

    processed = cfg.path("data") / "processed"
    public_path = processed / "public.parquet"
    if not public_path.is_file():
        raise FileNotFoundError(f"{public_path} not found. Run `prepare-data` first.")
    public = pd.read_parquet(public_path)
    lid = load_langid(cfg)
    langs = pd.Series([detect(t, lid) for t in public["text"]], index=public.index)
    pd.DataFrame({"id": public["id"], "lang": langs}).to_parquet(
        processed / "languages.parquet", index=False
    )
    originals = read_drm_originals(cfg.path("data") / "raw")
    out, report = build_multilingual(public, originals, langs, lid)
    path = processed / "multilingual.parquet"
    out.to_parquet(path, index=False)
    (processed / "multilingual_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    log.info("wrote %s (%d rows)", path, len(out))
    return path
