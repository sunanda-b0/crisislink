"""Masking of personal data (phone numbers, emails, names) for logs and the dashboard.

Phone numbers and emails are found with regular expressions. Names cannot be found
reliably with regexes, so :func:`mask_text` masks only names it is given (for example
a sender name from Telegram). NER-based name masking is added in Phase 3.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# Indian mobile numbers: optional +91 / 91 / 0 prefix, then 10 digits starting 6-9,
# allowing one space or hyphen inside (e.g. "98450 12345", "+91-9845012345").
_MOBILE = r"(?:\+?91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}"
# Bengaluru landlines: optional 0, then 80, then 8 digits ("080-2345 6789", "08023456789").
_LANDLINE = r"0?80[\s-]?\d{4}[\s-]?\d{4}"
PHONE_RE = re.compile(rf"(?<![\d+])(?:{_MOBILE}|{_LANDLINE})(?!\d)")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")

MASK_CHAR = "X"


def mask_phone(phone: str, keep_last: int = 2) -> str:
    """Mask all but the last ``keep_last`` digits: ``"9845012345"`` -> ``"XXXXXXXX45"``."""
    digits = re.sub(r"\D", "", phone)
    keep = digits[-keep_last:] if keep_last > 0 else ""
    return MASK_CHAR * (len(digits) - len(keep)) + keep


def mask_name(name: str) -> str:
    """Keep the first letter of each word: ``"Ramesh Kumar"`` -> ``"R***** K****"``."""
    return " ".join(w[0] + "*" * (len(w) - 1) if w else w for w in name.split(" "))


def mask_email(email: str) -> str:
    """``"ravi.k@example.com"`` -> ``"r***@example.com"``."""
    user, _, domain = email.partition("@")
    return f"{user[:1]}***@{domain}"


def mask_text(text: str, names: Iterable[str] = ()) -> str:
    """Mask phone numbers, emails and the given ``names`` inside free text."""
    if not text:
        return text
    out = PHONE_RE.sub(lambda m: mask_phone(m.group(0)), text)
    out = EMAIL_RE.sub(lambda m: mask_email(m.group(0)), out)
    for name in sorted({n.strip() for n in names if n and n.strip()}, key=len, reverse=True):
        out = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", mask_name(name), out, flags=re.IGNORECASE)
    return out


def contains_pii(text: str) -> bool:
    """True if ``text`` contains something that looks like a phone number or email."""
    return bool(PHONE_RE.search(text) or EMAIL_RE.search(text))
