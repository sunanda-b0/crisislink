"""Rule-based Kannada script -> Latin letters (D35).

A plain letter-by-letter scheme (close to the common "Baraha" typing style: long vowels
doubled, retroflex and dental letters not told apart). It is used to compare Kannada-script
place names with English-letter names ("ಪನತ್ತೂರು" -> "panattuuru" ~ "Panathur"). IndicXlit,
the learned transliterator, does not install on Windows (D4).

``strip_case_ending`` removes common Kannada case endings from a place word first
("ಕಾಸವನಹಳ್ಳಿಯ" -> "ಕಾಸವನಹಳ್ಳಿ").
"""

from __future__ import annotations

VOWELS = {"ಅ": "a", "ಆ": "aa", "ಇ": "i", "ಈ": "ii", "ಉ": "u", "ಊ": "uu", "ಋ": "ru", "ಎ": "e",
          "ಏ": "ee", "ಐ": "ai", "ಒ": "o", "ಓ": "oo", "ಔ": "au"}  # fmt: skip
CONSONANTS = {"ಕ": "k", "ಖ": "kh", "ಗ": "g", "ಘ": "gh", "ಙ": "n", "ಚ": "ch", "ಛ": "chh",
              "ಜ": "j", "ಝ": "jh", "ಞ": "n", "ಟ": "t", "ಠ": "th", "ಡ": "d", "ಢ": "dh",
              "ಣ": "n", "ತ": "t", "ಥ": "th", "ದ": "d", "ಧ": "dh", "ನ": "n", "ಪ": "p",
              "ಫ": "ph", "ಬ": "b", "ಭ": "bh", "ಮ": "m", "ಯ": "y", "ರ": "r", "ಱ": "r",
              "ಲ": "l", "ವ": "v", "ಶ": "sh", "ಷ": "sh", "ಸ": "s", "ಹ": "h", "ಳ": "l",
              "ೞ": "l", "ಫ಼": "f"}  # fmt: skip
SIGNS = {"ಾ": "aa", "ಿ": "i", "ೀ": "ii", "ು": "u", "ೂ": "uu", "ೃ": "ru", "ೆ": "e", "ೇ": "ee",
         "ೈ": "ai", "ೊ": "o", "ೋ": "oo", "ೌ": "au"}  # fmt: skip
VIRAMA, ANUSVARA, VISARGA, NUKTA = "್", "ಂ", "ಃ", "಼"
DIGITS = {c: str(i) for i, c in enumerate("೦೧೨೩೪೫೬೭೮೯")}

# Longest first. Locative, ablative, dative and genitive endings seen on place names.
CASE_ENDINGS = ("ಿನಲ್ಲಿ", "ದಲ್ಲಿ", "ಯಲ್ಲಿ", "ನಲ್ಲಿ", "ಲ್ಲಿ", "ದಿಂದ", "ಯಿಂದ", "ಿಂದ", "ಕ್ಕೆ",
                "ಿಗೆ", "ಗೆ", "ಿನ", "ದ", "ಯ")  # fmt: skip
# After these the name's own final "ು" was replaced ("ಗುಂಜೂರಿನ" <- "ಗುಂಜೂರು"); put it back.
ADD_U = ("ಿನಲ್ಲಿ", "ಲ್ಲಿ", "ಿಂದ", "ಿಗೆ", "ಿನ")


def transliterate(text: str) -> str:
    out: list[str] = []
    chars = [c for c in text if c != NUKTA]
    for i, c in enumerate(chars):
        nxt = chars[i + 1] if i + 1 < len(chars) else ""
        if c in CONSONANTS:
            out.append(CONSONANTS[c])
            if nxt not in SIGNS and nxt != VIRAMA:
                out.append("a")  # inherent vowel
        elif c in SIGNS:
            out.append(SIGNS[c])
        elif c in VOWELS:
            out.append(VOWELS[c])
        elif c == ANUSVARA:
            out.append("m" if nxt in ("ಪ", "ಬ", "ಮ", "") or not nxt.strip() else "n")
        elif c == VISARGA:
            out.append("h")
        elif c == VIRAMA:
            continue
        else:
            out.append(DIGITS.get(c, c))
    return "".join(out)


def strip_case_ending(word: str, min_left: int = 3) -> str:
    for end in CASE_ENDINGS:
        if word.endswith(end) and len(word) - len(end) >= min_left:
            stem = word[: -len(end)]
            return stem + "ು" if end in ADD_U and stem[-1] not in SIGNS else stem
    return word
