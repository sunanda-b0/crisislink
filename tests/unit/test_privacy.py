from __future__ import annotations

import pytest

from crisislink.common.privacy import contains_pii, mask_name, mask_phone, mask_text


@pytest.mark.parametrize(
    "text",
    [
        "call 9845012345 now",
        "call +91 9845012345 now",
        "call +91-98450-12345 now",
        "call 98450 12345 now",
        "call 09845012345 now",
        "office 080-2345 6789",
        "office 08023456789",
    ],
)
def test_phone_numbers_are_masked(text: str) -> None:
    out = mask_text(text)
    assert not contains_pii(out), out
    assert out.startswith(text.split()[0])  # surrounding text kept


def test_mask_keeps_last_two_digits() -> None:
    assert mask_phone("+91 98450 12345") == "XXXXXXXXXX45"
    assert mask_text("ph 9845012345.") == "ph XXXXXXXX45."


@pytest.mark.parametrize(
    "text",
    [
        "15 people stuck near Bellandur",
        "water level 3 feet, 2 kids, 1 elderly",
        "pincode 560103",
        "ward 150",
        "time 2024-09-05 14:30",
    ],
)
def test_counts_pincodes_and_dates_are_not_masked(text: str) -> None:
    assert mask_text(text) == text


def test_names_are_masked_case_insensitive_whole_word() -> None:
    out = mask_text(
        "Ramesh Kumar needs help; ramesh is on roof. Rameshwaram ok",
        names=["Ramesh Kumar", "Ramesh"],
    )
    assert "Ramesh Kumar" not in out
    assert "ramesh is" not in out
    assert "Rameshwaram" in out  # not a whole-word match


def test_mask_name() -> None:
    assert mask_name("Ramesh Kumar") == "R***** K****"


def test_email_masked() -> None:
    assert mask_text("mail ravi.k@example.com") == "mail r***@example.com"


def test_kannada_text_untouched() -> None:
    text = "ಬೆಳ್ಳಂದೂರು ಬಳಿ ನೀರು ತುಂಬಿದೆ, 5 ಜನ ಸಿಕ್ಕಿಹಾಕಿಕೊಂಡಿದ್ದಾರೆ"
    assert mask_text(text) == text


def test_empty() -> None:
    assert mask_text("") == ""
