"""Place mention -> coordinates (spec Layer 4, Phase 4, D34).

Matching, for one mention, in order (first that finds anything wins):

1. exact name (case-insensitive) in the gazetteer;
2. spelling key: romanised spelling key, final "u" dropped ("Bellanduru" = "Bellandur"),
   "kere" = "lake", generic words removed ("junction", "circle", "bus stop");
3. Kannada stem: a Kannada name minus its final vowel sign is a prefix of the mention
   word ("ಮಹದೇವಪುರ" in "ಮಹದೇವಪುರದಲ್ಲಿ"), so case endings do not matter;
4. transliteration: a Kannada mention without a stem match loses its case ending and is
   written in Latin letters, then compared by spelling key ("ಪನತ್ತೂರು" -> "Panathur");
5. fuzzy: character n-gram cosine >= ``min_fuzzy`` on spelling keys (0.05 lower for
   transliterated Kannada).

Among the places found, a kind word in the mention ("lake", "road", "gate") picks that kind.
Without one, a bare name means the area if an area or locality has that name ("Hebbal" is
the suburb, not the bus stop called Hebbal); then the lowest level wins. Same-named places within
``cluster_km`` become their centre; further apart, the one nearest the message's other
places wins (hierarchical context). A message's point is its most specific resolved mention.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd

from crisislink.preprocessing.clean import romanised_key
from crisislink.preprocessing.translit import strip_case_ending, transliterate

GENERIC = {"junction", "circle", "cross", "bus", "stop", "stand", "signal", "near", "the",
           "towards", "main", "hatra", "ಹತ್ರ"}  # fmt: skip
KIND_WORDS = {
    "lake": "lake", "kere": "lake", "ಕೆರೆ": "lake", "road": "road", "rd": "road",
    "ರಸ್ತೆ": "road", "gate": "bus_stop", "station": "station", "layout": "layout",
}  # fmt: skip
_PAREN = re.compile(r"\([^)]*\)")
# Indic scripts: Devanagari .. Malayalam (Kannada is U+0C80-U+0CFF, unchanged by D49)
_INDIC = "\u0900-\u0d7f"
_WORDS = re.compile(rf"[a-z0-9]+|[{_INDIC}]+")
_KN_TAIL = re.compile(r"[ಾ-್ೕೖ]+$")  # trailing vowel signs / virama
_KEEP_MARKS = ("ANUSVARA", "CANDRABINDU", "VISARGA")  # part of the stem, like Kannada ಂ


def _is_kannada(s: str) -> bool:
    return any("ಀ" <= c <= "೿" for c in s)


def _is_indic(s: str) -> bool:
    return any("\u0900" <= c <= "\u0d7f" for c in s)


def spelling_key(name: str) -> str:
    words = _WORDS.findall(_PAREN.sub(" ", name.lower()))
    out = []
    for w in words:
        if w in GENERIC:
            continue
        w = KIND_WORDS.get(w, w) if w in ("kere", "ಕೆರೆ") else w
        if w.isascii() and w.isalpha():
            # "oo"/"uu" and "ee"/"ii" spell the same long vowels (Hoodi = ಹೂಡಿ = huudi)
            w = w.replace("oo", "u").replace("uu", "u").replace("ee", "i").replace("ii", "i")
            w = romanised_key(w)
            if len(w) > 4 and w.endswith("u") and w[-2] not in "aeiou":
                w = w[:-1]
        out.append(w)
    return " ".join(out)


def kannada_stem(name: str) -> str:
    """First word of a Kannada name without its final vowel sign ("ಬೆಳ್ಳಂದೂರು" -> "ಬೆಳ್ಳಂದೂರ")."""
    first = name.split()[0] if name.split() else name
    return _KN_TAIL.sub("", first)


def native_stem(name: str) -> str:
    """``kannada_stem`` for any Indic script (D49): the first word without its trailing
    vowel signs / virama, so a case ending still matches ("வேளச்சேரி" -> "வேளச்சேர",
    found in "வேளச்சேரியில்")."""
    if _is_kannada(name):
        return kannada_stem(name)
    first = name.split()[0] if name.split() else name
    end = len(first)
    while end and unicodedata.category(first[end - 1]).startswith("M"):
        if any(k in unicodedata.name(first[end - 1], "") for k in _KEEP_MARKS):
            break
        end -= 1
    return first[:end]


def prefer_area(cands: pd.DataFrame, wanted: set[str] | None = None) -> pd.DataFrame:
    """The places a mention most likely means (shared by the geocoder and the evaluation)."""
    # a bare name (no kind word) means the area / locality
    pick = cands[cands["kind"].isin(wanted)] if wanted else cands[cands["level"] >= 2]
    if pick.empty:
        pick = cands
    return pick[pick["level"] == pick["level"].min()]


def km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p = math.pi / 180
    dlat, dlon = (lat2 - lat1) * p, (lon2 - lon1) * p
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin(dlon / 2) ** 2
    return 12742 * math.asin(math.sqrt(a))


@dataclass
class Match:
    mention: str
    lat: float
    lon: float
    level: int
    kind: str
    name: str
    method: str
    candidates: pd.DataFrame  # every point of the chosen kind/name, for context re-ranking


SCAN_MAX_WORDS = 4  # longest place name looked for in free text
SCAN_MIN_CHARS = 5  # shorter spelling keys ("hal", "ito") match too much
SCAN_NATIVE_LEVEL = 2  # native-script names scanned only for areas, stations (not "ಸರ್ಕಾರಿ ಶಾಲೆ")


class Geocoder:
    def __init__(
        self,
        gazetteer: pd.DataFrame,
        min_fuzzy: float = 0.8,
        cluster_km: float = 1.5,
        common_words: set[str] | frozenset[str] = frozenset(),
    ):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.gz = gazetteer.copy()
        self.gz["exact"] = self.gz["name"].str.lower().str.strip()
        self.gz["key"] = self.gz["name"].map(spelling_key)
        # stems only from one-word native-script names: "ಬೆಳ್ಳಂದೂರು ಕೆರೆ" must not match
        # "ಬೆಳ್ಳಂದೂರಲ್ಲಿ" (Kannada since Phase 4; every Indic script since D49)
        one_word = (self.gz["script"] != "latin") & (self.gz["name"].str.split().str.len() == 1)
        self.gz["stem"] = np.where(one_word, self.gz["name"].map(native_stem), "")
        self.min_fuzzy = min_fuzzy
        self.cluster_km = cluster_km
        keys = self.gz["key"].drop_duplicates()
        self._keys = keys.to_numpy()
        self._vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit(self._keys)
        self._kmat = self._vec.transform(self._keys)
        kn = self.gz[self.gz["stem"].str.len() >= 3]
        self._stems = sorted(set(kn["stem"]), key=len, reverse=True)
        self._build_scan(common_words)

    def _build_scan(self, common: set[str] | frozenset[str]) -> None:
        """Names that ``find_mentions`` looks for in free text (D47). A Latin name needs one
        word that is not common English (``common``), so the bus stops "Central" and "High
        School" are not found in every message; native-script names (Kannada, Tamil,
        Assamese, ...) only for areas and stations."""
        keys, stems = set(), set()
        for name, key, script, kind, level, stem in self.gz[
            ["name", "key", "script", "kind", "level", "stem"]
        ].itertuples(index=False):
            if len(key.replace(" ", "")) < SCAN_MIN_CHARS:
                continue
            if script != "latin":
                if level >= SCAN_NATIVE_LEVEL or kind == "station":
                    keys.add(key)
                    if len(stem) >= 4:
                        stems.add(stem)
                continue
            words = [w for w in _WORDS.findall(name.lower()) if w not in GENERIC]
            if any(w.isalpha() and w not in common for w in words):
                keys.add(key)
        self._scan_keys = keys
        self._scan_stems = sorted(stems, key=len, reverse=True)

    def find_mentions(self, text: str) -> list[str]:
        """Gazetteer place names written in ``text``, longest first at each position.

        A fallback for messages where the rule extractor (hand-made aliases) finds no place:
        any named area, station, layout or road of the loaded city can then be found."""
        spans = [(m.start(), m.end()) for m in _WORDS.finditer(text.lower())]
        out, i = [], 0
        while i < len(spans):
            if text[spans[i][0] : spans[i][1]].lower() in GENERIC:  # "near", "the": not a start
                i += 1
                continue
            for n in range(min(SCAN_MAX_WORDS, len(spans) - i), 0, -1):
                phrase = text[spans[i][0] : spans[i + n - 1][1]]
                if spelling_key(phrase) in self._scan_keys:
                    out.append(phrase)
                    i += n
                    break
            else:
                word = text[spans[i][0] : spans[i][1]]
                if _is_indic(word) and any(word.startswith(s) for s in self._scan_stems):
                    out.append(word)  # with a case ending ("ವಾಜರಹಳ್ಳಿಯಲ್ಲಿ")
                i += 1
        return out

    # ---------------------------------------------------------------- one mention
    def candidates(self, mention: str) -> tuple[pd.DataFrame, str]:
        exact = self.gz[self.gz["exact"] == mention.lower().strip()]
        if len(exact):
            return exact, "exact"
        key = spelling_key(mention)
        if key:
            hit = self.gz[self.gz["key"] == key]
            if len(hit):
                return hit, "spelling"
        if _is_indic(mention):
            first = mention.split()[0]
            for stem in self._stems:
                if first.startswith(stem):
                    return self.gz[self.gz["stem"] == stem], "kannada_stem"
        if _is_kannada(mention):
            # Kannada-only spelling: drop case endings, transliterate, match English names
            key = spelling_key(
                " ".join(transliterate(strip_case_ending(w)) for w in mention.split())
            )
            hit = self.gz[self.gz["key"] == key]
            if key and len(hit):
                return hit, "translit"
        if key:
            sims = (self._kmat @ self._vec.transform([key]).T).toarray().ravel()
            best = int(sims.argmax())
            # transliterated Kannada is noisier: a slightly lower bar (P4-3)
            bar = self.min_fuzzy - 0.05 if _is_kannada(mention) else self.min_fuzzy
            if sims[best] >= bar:
                return self.gz[self.gz["key"] == self._keys[best]], f"fuzzy:{sims[best]:.2f}"
        return self.gz.iloc[0:0], "none"

    def resolve(self, mention: str) -> Match | None:
        cands, method = self.candidates(mention)
        if cands.empty:
            return None
        words = set(_WORDS.findall(mention.lower()))
        wanted = {KIND_WORDS[w] for w in words if w in KIND_WORDS}
        pick = prefer_area(cands, wanted)
        lat, lon = self._centre(pick)
        top = pick.iloc[0]
        return Match(mention, lat, lon, int(top["level"]), str(top["kind"]), str(top["canonical"]),
                     method, pick)  # fmt: skip

    def _centre(self, pts: pd.DataFrame, near: tuple[float, float] | None = None):
        pts = pts.drop_duplicates("place_id")
        if near is not None:
            d = [km(near[0], near[1], r.lat, r.lon) for r in pts.itertuples()]
            r = pts.iloc[int(np.argmin(d))]
            return float(r.lat), float(r.lon)
        lat, lon = float(pts["lat"].median()), float(pts["lon"].median())
        close = [km(lat, lon, r.lat, r.lon) <= self.cluster_km for r in pts.itertuples()]
        sub = pts[close] if any(close) else pts
        return float(sub["lat"].mean()), float(sub["lon"].mean())

    # ---------------------------------------------------------------- one message
    def geocode(self, mentions: list[str]) -> Match | None:
        """The message's point: its most specific mention, kept near the coarser ones."""
        found = [m for m in (self.resolve(x) for x in mentions) if m is not None]
        if not found:
            return None
        found.sort(key=lambda m: m.level)
        best, coarse = found[0], found[-1]
        if best is not coarse and km(best.lat, best.lon, coarse.lat, coarse.lon) > 3:
            best.lat, best.lon = self._centre(best.candidates, near=(coarse.lat, coarse.lon))
            best.method += "+context"
        return best
