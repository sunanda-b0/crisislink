"""Language identification (D4, P0-1).

1. Unicode script: text that is mostly Kannada script is ``kn``, mostly Devanagari ``hi``.
2. Otherwise fastText ``lid.176.ftz`` (176 languages, incl. Haitian Creole ``ht``).
   Below ``min_prob``, or with fewer than ``min_words`` words, the result is ``und``.

Between the two, romanised Kannada ("neeru jaasti aagide") is ``kn-Latn`` when at least
three different common Kannada words from ``ROMAN_KANNADA`` appear (D31). fastText has no
Latin-script Kannada class, and D4's char n-gram classifier needs training data that does
not exist yet (P2-2).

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
KN_LATN = "kn-Latn"

# Common romanised Kannada words (spelling variants included). Chosen to avoid English,
# French, Creole, Italian, Spanish and Tagalog words: on the 126,861 public rows and the
# 3,100 non-English test rows, three matches never occur (Phase 2, D31).
ROMAN_KANNADA = frozenset(
    [
        "illa",
        "ilva",
        "beku",
        "beda",
        "madi",
        "maadi",
        "madbeku",
        "madakke",
        "madthira",
        "madbahuda",
        "alli",
        "illi",
        "alle",
        "ide",
        "idhe",
        "ideya",
        "idare",
        "iddare",
        "idivi",
        "iddini",
        "idini",
        "iddivi",
        "nanna",
        "namma",
        "nam",
        "naanu",
        "naavu",
        "navu",
        "yaaradru",
        "yaradru",
        "yaaru",
        "agthilla",
        "aagthilla",
        "agthide",
        "aagthide",
        "hatra",
        "hathra",
        "hathira",
        "neeru",
        "neer",
        "mane",
        "maneli",
        "manege",
        "tumba",
        "thumba",
        "kooda",
        "swalpa",
        "jana",
        "makkalu",
        "magu",
        "magalu",
        "appa",
        "amma",
        "ajji",
        "anta",
        "antha",
        "agide",
        "aagide",
        "bandide",
        "bandidare",
        "hogbedi",
        "hogakke",
        "barakke",
        "helthidare",
        "helidru",
        "sikkidre",
        "illige",
        "ivattu",
        "iga",
        "eega",
        "naale",
        "ondu",
        "eradu",
        "ibru",
        "ibbaru",
        "nodi",
        "nodidira",
        "nodde",
        "agbahudu",
        "banni",
        "heli",
        "kalisi",
        "karkondu",
        "hogbeku",
        "agalla",
        "agolla",
        "enu",
        "yenu",
        "yen",
        "hege",
        "houdu",
        "howdu",
        "sakku",
        "aadre",
        "adre",
        "aadru",
        "bere",
        "bartha",
        "bartide",
        "ansutte",
        "kelage",
        "mele",
        "olage",
        "horage",
        "horagade",
    ]
)
_LATIN_WORD = re.compile(r"[a-z]+")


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


def romanised_kannada(text: str, min_matches: int = 3) -> bool:
    """True when ``text`` uses at least ``min_matches`` different ``ROMAN_KANNADA`` words."""
    return len(set(_LATIN_WORD.findall(text.lower())) & ROMAN_KANNADA) >= min_matches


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
    if romanised_kannada(t):
        return KN_LATN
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
