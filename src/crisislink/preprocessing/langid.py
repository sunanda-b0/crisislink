"""Language identification (D4, P0-1).

1. Unicode script: text that is mostly Kannada script is ``kn``, mostly Devanagari ``hi``.
2. Otherwise fastText ``lid.176.ftz`` (176 languages, incl. Haitian Creole ``ht``).
   Below ``min_prob``, or with fewer than ``min_words`` words, the result is ``und``.

Romanised Kannada ("neeru jaasti aagide") is not recognised yet: fastText has no Latin-
script Kannada class. D4 plans a char n-gram classifier for it in Phase 2.

The fastText wheel calls ``np.array(..., copy=False)``, which NumPy 2 rejects, so
``LangID`` calls the low-level predictor directly.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Protocol

from crisislink.common.config import Config, DatasetFile

UND = "und"
_STRIP = re.compile(r"\bRT\s+@\w+:?|https?://\S+|www\.\S+|@\w+|#|\bRT\b", re.IGNORECASE)
_WORD = re.compile(r"[^\W\d_]{2,}", re.UNICODE)
_SPACE = re.compile(r"\s+")
SCRIPTS = {"KANNADA": "kn", "DEVANAGARI": "hi"}


class Predictor(Protocol):
    def predict(self, text: str) -> tuple[str, float]: ...


def clean_for_langid(text: str | None) -> str:
    """Drop URLs, mentions, ``#`` and ``RT`` and squash whitespace."""
    return _SPACE.sub(" ", _STRIP.sub(" ", text or "")).strip()


def script_lang(text: str, share: float = 0.5) -> str | None:
    """``kn`` / ``hi`` when that script makes up at least ``share`` of the letters."""
    letters = [c for c in text if c.isalpha() or unicodedata.category(c) in ("Mn", "Mc")]
    if not letters:
        return None
    for script, lang in SCRIPTS.items():
        n = sum(unicodedata.name(c, "").startswith(script) for c in letters)
        if n / len(letters) >= share:
            return lang
    return None


class LangID:
    """fastText language ID with the script rule in front."""

    def __init__(self, model_path: Path) -> None:
        import fasttext

        fasttext.FastText.eprint = lambda *a, **k: None  # silence load warning
        self._model = fasttext.load_model(str(model_path))

    def predict(self, text: str) -> tuple[str, float]:
        """Best fastText label and its probability for already-cleaned text."""
        prob, label = self._model.f.predict(text + "\n", 1, 0.0, "replace")[0]
        return label.removeprefix("__label__"), float(prob)


def detect(text: str | None, lid: Predictor, min_prob: float = 0.5, min_words: int = 3) -> str:
    """Language code of ``text`` (ISO 639-1 where it exists) or ``und``."""
    t = clean_for_langid(text)
    by_script = script_lang(t)
    if by_script:
        return by_script
    if len(_WORD.findall(t)) < min_words:
        return UND
    lang, prob = lid.predict(t)
    return lang if prob >= min_prob else UND


def ensure_lid_model(cfg: Config) -> Path:
    """Download the configured language-ID model into ``models/`` (checksum verified)."""
    from crisislink.data.fetch import fetch_file

    spec = cfg.app.model(cfg.app.preprocessing.langid_model)
    if spec.source != "url" or not (spec.url and spec.sha256 and spec.path):
        raise ValueError(f"{spec.id}: langid model needs url, sha256 and path in the config")
    return fetch_file(
        DatasetFile(url=spec.url, path=spec.path, sha256=spec.sha256), cfg.path("models")
    )


def load_langid(cfg: Config) -> LangID:
    return LangID(ensure_lid_model(cfg))
