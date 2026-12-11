"""Text cleaning for every model (spec Layer 2, Phase 2).

``clean_text`` does what the spec lists:

- removes links and the ``RT @user:`` prefix, and replaces other @mentions with ``@user``;
- removes emojis and other pictographs (kept: letters, digits and punctuation of every script);
- writes Kannada and Devanagari digits as ``0-9``;
- turns number words into digits ("two" -> 2, "ಮೂರು" -> 3, "eradu" -> 2), whole words only;
- NFC-normalises, lower-cases Latin letters and collapses whitespace.

``drop_exact_retweets`` removes training rows whose cleaned text repeats another training
row or any dev/test row, so a retweet cannot be in both train and test.

``romanised_key`` gives romanised Kannada a consistent spelling ("neeru jaasti aagide" and
"neru jasti agide" get the same key). It replaces transliteration with IndicXlit, which does
not install on Windows (D4, P2-1); Phase 2 tests it as an ablation.
"""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
_RT = re.compile(r"^\s*RT\s+@\w+:?\s*", re.I)
_MENTION = re.compile(r"@\w+")
_SPACE = re.compile(r"\s+")
# \w misses Indic vowel signs (category M), so whole Kannada/Devanagari blocks are added.
_WORD = re.compile(r"[\w\u0900-\u097f\u0c80-\u0cff]+")

# Kannada (U+0CE6..) and Devanagari (U+0966..) digits.
_DIGITS = {ord(c): str(i) for i, c in enumerate("೦೧೨೩೪೫೬೭೮೯")}
_DIGITS |= {ord(c): str(i) for i, c in enumerate("०१२३४५६७८९")}

# Number words, whole words only. Kannada and romanised Kannada include the common
# "people" forms (ಇಬ್ಬರು / ibbaru = two people). Ambiguous short words are left out.
NUMBER_WORDS: dict[str, str] = {
    # English
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
    "twelve": "12", "fifteen": "15", "twenty": "20", "thirty": "30", "fifty": "50",
    "hundred": "100",
    # Kannada script
    "ಒಂದು": "1", "ಎರಡು": "2", "ಮೂರು": "3", "ನಾಲ್ಕು": "4", "ಐದು": "5", "ಆರು": "6",
    "ಏಳು": "7", "ಎಂಟು": "8", "ಒಂಬತ್ತು": "9", "ಹತ್ತು": "10", "ಇಪ್ಪತ್ತು": "20",
    "ಐವತ್ತು": "50", "ನೂರು": "100", "ಇಬ್ಬರು": "2", "ಇಬ್ಬರೂ": "2", "ಮೂವರು": "3",
    "ನಾಲ್ವರು": "4", "ಐವರು": "5",
    # Romanised Kannada
    "ondu": "1", "eradu": "2", "yeradu": "2", "mooru": "3", "muru": "3",
    "naalku": "4", "nalku": "4", "aidu": "5", "aaru": "6", "elu": "7", "yelu": "7",
    "entu": "8", "yentu": "8", "ombattu": "9", "hattu": "10", "ippattu": "20",
    "nooru": "100", "ibbaru": "2", "ibru": "2", "moovaru": "3", "naalvaru": "4",
}  # fmt: skip


def _is_pictograph(ch: str) -> bool:
    if ch in "‍️︎⃣":  # joiners and emoji variation selectors
        return True
    cat = unicodedata.category(ch)
    return cat == "So" or (cat == "Sk" and 0x1F3FB <= ord(ch) <= 0x1F3FF)


def strip_emoji(text: str) -> str:
    return "".join(" " if _is_pictograph(c) else c for c in text)


def _numbers(text: str) -> str:
    return _WORD.sub(lambda m: NUMBER_WORDS.get(m.group(0).lower(), m.group(0)), text)


def clean_text(text: str) -> str:
    """Cleaned text for models (see module docstring)."""
    t = unicodedata.normalize("NFC", str(text))
    t = _RT.sub("", t)
    t = _URL.sub(" ", t)
    t = _MENTION.sub("@user", t)
    t = t.replace("#", " ")
    t = strip_emoji(t)
    t = t.translate(_DIGITS)
    t = _numbers(t)
    return _SPACE.sub(" ", t).strip().lower()


def drop_exact_retweets(df: pd.DataFrame, text_col: str = "clean") -> tuple[pd.DataFrame, dict]:
    """Drop training rows whose cleaned text repeats (another train row or any dev/test row).

    Rows with ``split != "train"`` are never dropped. Returns the frame and counts.
    """
    train = df["split"] == "train"
    held_out = set(df.loc[~train, text_col])
    in_eval = train & df[text_col].isin(held_out)
    # among train rows only: NaN-out the others so they never count as a first occurrence
    repeat = train & ~in_eval & df[text_col].where(train).duplicated(keep="first")
    empty = train & (df[text_col].str.len() == 0)
    drop = in_eval | repeat | empty
    report = {
        "train_rows": int(train.sum()),
        "dropped_repeat_in_train": int((repeat & ~empty).sum()),
        "dropped_also_in_dev_or_test": int(in_eval.sum()),
        "dropped_empty": int(empty.sum()),
        "train_rows_kept": int((train & ~drop).sum()),
    }
    return df[~drop].reset_index(drop=True), report


# Spelling key for romanised Kannada. Order matters: long vowels and aspirates first.
_ROMAN_RULES = [
    (re.compile(r"([aeiou])\1+"), r"\1"),  # aa -> a, ee -> e, oo -> o
    (re.compile(r"(?<=[bcdgjkptl])h"), ""),  # th -> t, dh -> d, kh -> k, bh -> b
    (re.compile(r"w"), "v"),
    (re.compile(r"z"), "j"),
    (re.compile(r"y(?=[aeiou])", re.I), ""),  # yaaru / aaru, yelu / elu
    (re.compile(r"([b-df-hj-np-tv-z])\1+"), r"\1"),  # double consonants
]


def romanised_key(text: str) -> str:
    """Consistent spelling of Latin-script words (see module docstring). Other scripts pass."""

    def key(m: re.Match[str]) -> str:
        w = m.group(0)
        if not w.isascii():
            return w
        w = w.lower()
        for pat, rep in _ROMAN_RULES:
            w = pat.sub(rep, w)
        return w

    return _WORD.sub(key, text)
