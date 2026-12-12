"""Flood scenario for the replay simulator (spec Phase 5 "simulation", our Phase 7).

The scenario is the 100 Bengaluru scenario cards (``data/gold/scenario_cards.csv``):
each card is one ground-truth situation with a place, a people count, vulnerable people,
needs and an arrival minute (30-715, about 12 hours), scaled to ``duration_minutes``.
Messages, by origin (the ``origin`` column):

- ``real``: the 61 human-written Kannada messages for 53 cards (D29/D30);
- ``synthetic``: one template message for each of the other 47 cards, in English,
  Kannada or romanised Kannada (D39). Templates were written for this simulator and are
  never used as test data for the NLP models;
- ``repost``: "please share" forwards of an actionable card's first message by other
  people, a few minutes to an hour later (the spec's duplicate problem);
- ``noise``: real public tweets labelled not actionable (``public.parquet`` test split),
  filling the stream up to ``n_messages``.

Ground truth per card: a point (the card's landmark, else locality, via the gazetteer and
the hand-checked aliases), ``critical`` (actionable rescue or medical card), people and
vulnerability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from crisislink.common.config import Config, ScenarioConfig

CARD_SPAN = 715.0  # last card minute

VULN = {  # card value -> (English, Kannada, romanised Kannada)
    "elderly": ("my old grandmother", "ವಯಸ್ಸಾದ ಅಜ್ಜಿ", "vayassada ajji"),
    "child": ("small kids", "ಚಿಕ್ಕ ಮಕ್ಕಳು", "chikka makkalu"),
    "infant": ("a baby", "ಪುಟ್ಟ ಮಗು", "putta magu"),
    "pregnant": ("a pregnant woman", "ಗರ್ಭಿಣಿ", "garbhini"),
    "disabled": ("my father in a wheelchair", "ವೀಲ್‌ಚೇರ್‌ನಲ್ಲಿರುವ ಅಪ್ಪ", "wheelchair alli iro appa"),
}
NEED = {
    "rescue": ("please send rescue", "ದಯವಿಟ್ಟು ರಕ್ಷಣೆಗೆ ಬನ್ನಿ", "dayavittu rescue ge banni"),
    "boat": ("we need a boat", "ದೋಣಿ ಬೇಕು", "boat beku"),
    "food": ("no food since morning", "ಬೆಳಿಗ್ಗೆಯಿಂದ ಊಟ ಇಲ್ಲ", "beliggeyinda oota illa"),
    "water": ("no drinking water", "ಕುಡಿಯೋ ನೀರು ಇಲ್ಲ", "kudiyo neeru illa"),
    "medicine": ("need medicines urgently", "ಔಷಧಿ ಬೇಕು", "medicine beku"),
    "doctor": ("need a doctor", "ಡಾಕ್ಟರ್ ಬೇಕು", "doctor beku"),
    "ambulance": ("send an ambulance", "ಆಂಬುಲೆನ್ಸ್ ಕಳಿಸಿ", "ambulance kalisi"),
    "shelter": ("need a place to stay", "ಉಳಿಯೋಕೆ ಜಾಗ ಬೇಕು", "ulkolloke jaaga beku"),
    "find person": ("my brother is missing", "ನನ್ನ ತಮ್ಮ ಕಾಣ್ತಿಲ್ಲ", "nanna tamma kaantilla"),
}
ACTIONABLE_TEMPLATES = (
    "Water is inside our house near {place}. {n} people here with {vuln}. {need}. {phone}",
    "ನಾವು {place} ಹತ್ತಿರ ಇದೀವಿ, ಮನೆ ಒಳಗೆ ನೀರು ಬಂದಿದೆ. {n} ಜನ ಇದೀವಿ, {vuln} ಇದಾರೆ. {need}. {phone}",
    "naavu {place} hattira ideevi, mane olage neeru bandide. {n} jana, {vuln} ide. {need}. {phone}",
)
INFO_TEMPLATES = (
    "Road near {place} is flooded, traffic is very slow. Avoid this route.",
    "{place} ಹತ್ತಿರ ರಸ್ತೆ ಮೇಲೆ ನೀರು ನಿಂತಿದೆ, ಟ್ರಾಫಿಕ್ ಜಾಮ್ ಆಗಿದೆ.",
    "{place} hattira road mele neeru nintide, traffic jam aagide.",
)
REPOST_PREFIX = ("Please share: ", "ದಯವಿಟ್ಟು ಶೇರ್ ಮಾಡಿ: ", "pls share urgent: ", "Fwd: ")
LANGS = ("en", "kn", "kn-Latn")


@dataclass
class Scenario:
    cards: pd.DataFrame  # truth per card: card_id, lat, lon, critical, people, vulnerable...
    messages: pd.DataFrame  # message_id, card_id ('' = noise), minute, text, origin, lang


def _fake_phone(rng: np.random.Generator) -> str:
    return "9" + "".join(str(d) for d in rng.integers(0, 10, 9))


def _card_place(card: pd.Series) -> str:
    return card["landmark"] or card["locality"]


def template_message(card: pd.Series, lang: int, rng: np.random.Generator) -> str:
    place = _card_place(card) or "our street"
    if card["actionable"] != "true":
        return INFO_TEMPLATES[lang].format(place=place)
    vul = [v for v in card["vulnerable"].split("|") if v in VULN]
    needs = [n for n in card["needs"].split("|") if n in NEED] or ["rescue"]
    default = ("family", "ಮನೆಯವರು", "maneyavaru")[lang]
    return ACTIONABLE_TEMPLATES[lang].format(
        place=place,
        n=card["people"] or "2",
        vuln=VULN[vul[0]][lang] if vul else default,
        need=NEED[needs[0]][lang],
        phone=_fake_phone(rng),
    )


def truth_cards(cfg: Config) -> pd.DataFrame:
    """Cards with their true point (NaN when the card names no findable place)."""
    from crisislink.geocoding.evaluate import place_point
    from crisislink.geocoding.gazetteer import build_gazetteer

    data = cfg.path("data")
    cards = pd.read_csv(data / "gold" / "scenario_cards.csv", dtype=str, keep_default_na=False)
    raw = sorted((data / "raw" / "osm").glob("east_bengaluru*.json"))
    gz = build_gazetteer(raw, data / "gazetteer" / "aliases.csv")
    aliases = pd.read_csv(data / "gazetteer" / "aliases.csv", dtype=str, keep_default_na=False)
    pts = []
    for c in cards.itertuples():
        p = None
        if c.landmark:
            p = place_point(gz, aliases, c.landmark)
        if p is None and c.locality:
            p = place_point(gz, aliases, c.locality)
        pts.append(p or (np.nan, np.nan))
    cards["lat"] = [p[0] for p in pts]
    cards["lon"] = [p[1] for p in pts]
    # critical = life at risk: an actionable rescue or medical card. Vulnerability is left
    # out on purpose: it is an input of the priority score being evaluated.
    act = cards["actionable"] == "true"
    cards["critical"] = act & cards["category"].isin(["rescue", "medical"])
    cards["people_n"] = pd.to_numeric(cards["people"], errors="coerce").fillna(1).astype(int)
    return cards


def build(cfg: Config, sc: ScenarioConfig) -> Scenario:
    rng = np.random.default_rng(sc.seed)
    scale = sc.duration_minutes / CARD_SPAN
    cards = truth_cards(cfg)
    if sc.n_incidents is not None and sc.n_incidents < len(cards):
        cards = cards.sample(sc.n_incidents, random_state=sc.seed).sort_values("card_id")
    data = cfg.path("data")
    gold = pd.read_csv(data / "gold" / "team_messages.csv", dtype=str, keep_default_na=False)
    gold = gold[gold["card_id"].isin(cards["card_id"])]

    rows = []
    by_card = cards.set_index("card_id")
    for m in gold.itertuples():
        c = by_card.loc[m.card_id]
        minute = float(c["minute_b"] if m.role == "B" and c["minute_b"] else c["minute"])
        lang = "kn-Latn" if m.script == "kannada_latin" else "kn"
        rows.append((m.message_id, m.card_id, minute * scale, m.text, "real", lang))
    for c in cards[~cards["card_id"].isin(gold["card_id"])].itertuples():
        card = by_card.loc[c.card_id]
        k = int(rng.integers(0, 3))
        rows.append((f"S-{c.card_id}", c.card_id, float(c.minute) * scale,
                     template_message(card, k, rng), "synthetic", LANGS[k]))  # fmt: skip
    first = pd.DataFrame(
        rows, columns=["message_id", "card_id", "minute", "text", "origin", "lang"]
    )
    first = first.sort_values("minute").drop_duplicates("card_id")

    reposts = []
    for m in first.itertuples():
        if by_card.loc[m.card_id, "actionable"] != "true":
            continue
        for r in range(int(rng.poisson(1.0))):
            prefix = REPOST_PREFIX[int(rng.integers(len(REPOST_PREFIX)))]
            delay = float(rng.uniform(5, 60)) * max(scale, 0.25)
            reposts.append((f"R-{m.message_id}-{r}", m.card_id, m.minute + delay,
                            prefix + m.text, "repost", m.lang))  # fmt: skip
    rows += reposts

    n_noise = max(0, sc.n_messages - len(rows))
    if n_noise:
        pub = pd.read_parquet(
            data / "processed" / "public.parquet", columns=["id", "split", "text", "actionable"]
        )
        pool = pub[(pub["split"] == "test") & (pub["actionable"] == False)]  # noqa: E712
        pick = pool.sample(n_noise, random_state=sc.seed)
        mins = rng.uniform(0, sc.duration_minutes, n_noise)
        for (_, p), t in zip(pick.iterrows(), mins, strict=True):
            rows.append((f"N-{p['id']}", "", float(t), p["text"], "noise", "public"))
    msgs = pd.DataFrame(rows, columns=["message_id", "card_id", "minute", "text", "origin", "lang"])
    msgs = msgs.sort_values(["minute", "message_id"]).reset_index(drop=True)
    return Scenario(cards=cards.reset_index(drop=True), messages=msgs)
