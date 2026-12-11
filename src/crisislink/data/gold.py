"""Human-written gold set (Phase 1b, CHANGELOG D2 and D19).

Kannada speakers write flood messages from short scenario cards. The cards are in
``data/gold/scenario_cards.csv``; each one describes a situation, never the wording.

Workflow::

    python -m crisislink make-writer-packs --writers W1 W2 W3 W4
        -> data/gold/packs/W1.csv ... (one sheet per writer) + assignment.csv
    (writers fill in their sheet; save each returned sheet as data/gold/returned/W1.csv ...)
    python -m crisislink collect-gold
        -> data/gold/gold_messages.csv

Cards with a ``role_b`` go to two different writers: one writes as the person in the
situation (role A), the other as someone else reporting the same situation (role B).
Those two messages are a true duplicate pair for testing deduplication. Cards with
``near_of`` describe a different situation close to another card: hard negatives.

Labels in ``gold_messages.csv`` come from the card (``label_status = card``). Two people
then check every message against its labels, because a writer may not have written
everything the card says.
"""

from __future__ import annotations

import itertools
import random
import re
from pathlib import Path
from typing import Any

import pandas as pd

from crisislink.common.logging_setup import get_logger

log = get_logger(__name__)

CARD_COLUMNS = [
    "card_id",
    "category",
    "actionable",
    "locality",
    "landmark",
    "people",
    "vulnerable",
    "needs",
    "minute",
    "situation",
    "role_b",
    "minute_b",
    "near_of",
]
# How a writer typed the message: the code they enter -> stored value.
TYPED_AS = {
    "1": "kannada_script",
    "2": "kannada_latin",
    "3": "kannada_english_mix",
    "4": "hindi_or_hinglish",
    "5": "english",
}
# Column headers of a writer's sheet.
PACK_COLUMNS = ["No", "Code", "Situation", "Your message", "Typed as (1-5)"]
GOLD_COLUMNS = [
    "message_id",
    "writer_id",
    "code",
    "card_id",
    "role",
    "incident_id",
    "minute",
    "text",
    "typed_as",
    "actionable",
    "category",
    "people",
    "vulnerable",
    "needs",
    "locality",
    "landmark",
    "near_of",
    "entities",
    "label_status",
]
_CARD_ID = re.compile(r"^C\d{3}$")


class GoldError(ValueError):
    """Bad scenario cards, packs or returned sheets."""


# --------------------------------------------------------------------------- cards


def load_cards(path: Path, categories: list[str]) -> pd.DataFrame:
    """Read and validate the scenario cards. Raises :class:`GoldError` listing every problem."""
    cards = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if list(cards.columns) != CARD_COLUMNS:
        raise GoldError(f"{path}: columns must be {CARD_COLUMNS}, got {list(cards.columns)}")
    problems: list[str] = []
    ids = set(cards["card_id"])
    if cards["card_id"].duplicated().any():
        problems.append(
            f"duplicate card_id: {sorted(cards.loc[cards.card_id.duplicated(), 'card_id'])}"
        )
    for _, c in cards.iterrows():
        cid = c["card_id"]
        if not _CARD_ID.match(cid):
            problems.append(f"{cid!r}: card_id must look like C001")
        if c["category"] not in categories:
            problems.append(f"{cid}: unknown category {c['category']!r}")
        if c["actionable"] not in ("true", "false"):
            problems.append(f"{cid}: actionable must be true or false")
        if not c["situation"].strip():
            problems.append(f"{cid}: empty situation")
        for col in ("minute", "people"):
            if c[col] and not c[col].isdigit():
                problems.append(f"{cid}: {col} must be a whole number")
        if not c["minute"]:
            problems.append(f"{cid}: minute is required")
        if bool(c["role_b"].strip()) != bool(c["minute_b"]):
            problems.append(f"{cid}: role_b and minute_b go together")
        both_times = c["minute"].isdigit() and c["minute_b"].isdigit()
        if both_times and int(c["minute_b"]) < int(c["minute"]):
            problems.append(f"{cid}: minute_b is before minute")
        if c["near_of"] and (c["near_of"] not in ids or c["near_of"] == cid):
            problems.append(f"{cid}: near_of {c['near_of']!r} is not another card")
    if problems:
        raise GoldError(f"{path}: " + "; ".join(problems))
    return cards


# --------------------------------------------------------------------------- packs


def assign_packs(cards: pd.DataFrame, writers: list[str], seed: int) -> pd.DataFrame:
    """Give every card slot to a writer: ``writer_id, order, code, card_id, role, situation``.

    Role A and role B of a paired card always go to different writers. Load is balanced
    across writers within each category, then overall, and the order inside each pack is
    shuffled (seeded).
    """
    if len(writers) < 2:
        raise GoldError("need at least 2 writers (paired cards go to two different people)")
    if len(set(writers)) != len(writers):
        raise GoldError(f"writer ids must be unique: {writers}")
    for w in writers:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", w):
            raise GoldError(f"writer id {w!r}: use letters, digits, - or _")

    rng = random.Random(seed)
    paired = cards.loc[cards["role_b"].str.strip() != ""]
    singles = cards.loc[cards["role_b"].str.strip() == ""]
    load = dict.fromkeys(writers, 0)
    cat_load: dict[tuple[str, str], int] = {}
    combos = list(itertools.combinations(writers, 2))
    rows: list[dict[str, Any]] = []

    def add(writer: str, card: pd.Series, role: str) -> None:
        text = card["situation"] if role == "A" else card["role_b"]
        rows.append(
            {
                "writer_id": writer,
                "code": f"{card['card_id']}-{role}",
                "card_id": card["card_id"],
                "role": role,
                "situation": text,
            }
        )
        load[writer] += 1
        key = (writer, card["category"])
        cat_load[key] = cat_load.get(key, 0) + 1

    def cost(writer: str, card: pd.Series) -> tuple[int, int]:
        return cat_load.get((writer, card["category"]), 0), load[writer]

    def pair_cost(pair: tuple[str, str], card: pd.Series) -> tuple[int, int]:
        (ca, la), (cb, lb) = cost(pair[0], card), cost(pair[1], card)
        return ca + cb, la + lb

    paired_order = list(paired.index)
    rng.shuffle(paired_order)
    for i in paired_order:
        card = cards.loc[i]
        rng.shuffle(combos)
        a, b = min(combos, key=lambda pair, c=card: pair_cost(pair, c))
        if rng.random() < 0.5:
            a, b = b, a
        add(a, card, "A")
        add(b, card, "B")

    single_order = list(singles.index)
    rng.shuffle(single_order)
    for i in single_order:
        card = cards.loc[i]
        best = min(cost(w, card)[::-1] for w in writers)  # overall load first for singles
        writer = rng.choice([w for w in writers if cost(w, card)[::-1] == best])
        add(writer, card, "A")

    out = pd.DataFrame(rows)
    parts = []
    for w in writers:
        part = out[out["writer_id"] == w].sample(frac=1, random_state=rng.randrange(2**31))
        parts.append(part.assign(order=range(1, len(part) + 1)))
    cols = ["writer_id", "order", "code", "card_id", "role", "situation"]
    return pd.concat(parts, ignore_index=True)[cols]


def write_packs(assignment: pd.DataFrame, out_dir: Path) -> list[Path]:
    """One CSV per writer (UTF-8 with BOM, so Excel shows Kannada) + ``assignment.csv``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for writer, part in assignment.groupby("writer_id", sort=False):
        sheet = pd.DataFrame(
            {
                PACK_COLUMNS[0]: part["order"].to_numpy(),
                PACK_COLUMNS[1]: part["code"].to_numpy(),
                PACK_COLUMNS[2]: part["situation"].to_numpy(),
                PACK_COLUMNS[3]: "",
                PACK_COLUMNS[4]: "",
            }
        )
        path = out_dir / f"{writer}.csv"
        sheet.to_csv(path, index=False, encoding="utf-8-sig")
        paths.append(path)
    assignment.to_csv(out_dir / "assignment.csv", index=False, encoding="utf-8")
    return paths


# --------------------------------------------------------------------------- collection


def read_returned(path: Path) -> pd.DataFrame:
    """Read one returned writer sheet. It must still be UTF-8 (Kannada is lost otherwise)."""
    try:
        sheet = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise GoldError(
            f"{path.name} is not UTF-8. Export it again: Google Sheets 'Download > CSV', "
            "or Excel 'Save as > CSV UTF-8'."
        ) from exc
    missing = [c for c in PACK_COLUMNS if c not in sheet.columns]
    if missing:
        raise GoldError(f"{path.name}: missing columns {missing}")
    return sheet


def collect(
    returned_dir: Path, cards: pd.DataFrame, assignment: pd.DataFrame
) -> tuple[pd.DataFrame, list[str]]:
    """Merge returned sheets with card labels. Returns (gold rows, problems to fix or note).

    Blank messages are skipped and reported. A code not assigned to that writer, or a
    bad "typed as" value, is reported and the row skipped.
    """
    card_by_id = cards.set_index("card_id")
    rows, problems = [], []
    files = sorted(returned_dir.glob("*.csv"))
    if not files:
        raise GoldError(f"no returned sheets in {returned_dir}")
    for path in files:
        writer = path.stem
        assigned = set(assignment.loc[assignment["writer_id"] == writer, "code"])
        if not assigned:
            problems.append(f"{path.name}: writer {writer!r} is not in assignment.csv, skipped")
            continue
        sheet = read_returned(path)
        blank = 0
        for _, r in sheet.iterrows():
            code, text, typed = (
                r["Code"].strip(),
                r["Your message"].strip(),
                r["Typed as (1-5)"].strip(),
            )
            if code not in assigned:
                problems.append(f"{writer}: code {code!r} was not assigned to this writer")
                continue
            if not text:
                blank += 1
                continue
            if typed not in TYPED_AS:
                problems.append(f"{writer} {code}: 'Typed as' must be 1-5, got {typed!r}")
                continue
            card_id, role = code.split("-")
            c = card_by_id.loc[card_id]
            rows.append(
                {
                    "message_id": f"{writer}-{code}",
                    "writer_id": writer,
                    "code": code,
                    "card_id": card_id,
                    "role": role,
                    "incident_id": card_id,
                    "minute": int(c["minute_b"] if role == "B" else c["minute"]),
                    "text": text,
                    "typed_as": TYPED_AS[typed],
                    "actionable": c["actionable"],
                    "category": c["category"],
                    "people": c["people"],
                    "vulnerable": c["vulnerable"],
                    "needs": c["needs"],
                    "locality": c["locality"],
                    "landmark": c["landmark"],
                    "near_of": c["near_of"],
                    "entities": "[]",
                    "label_status": "card",
                }
            )
        if blank:
            problems.append(f"{writer}: {blank} of {len(assigned)} messages still blank")
    gold = pd.DataFrame(rows, columns=GOLD_COLUMNS)
    return gold.sort_values(["writer_id", "code"], ignore_index=True), problems


def summary(gold: pd.DataFrame) -> dict[str, Any]:
    """Counts worth checking before labelling: languages, categories, duplicate pairs."""
    pairs = gold.groupby("card_id")["role"].nunique()
    return {
        "messages": len(gold),
        "writers": int(gold["writer_id"].nunique()),
        "typed_as": gold["typed_as"].value_counts().to_dict(),
        "kannada_share": round(gold["typed_as"].str.startswith("kannada").mean(), 3)
        if len(gold)
        else 0.0,
        "category": gold["category"].value_counts().to_dict(),
        "duplicate_pairs": int((pairs == 2).sum()),
    }
