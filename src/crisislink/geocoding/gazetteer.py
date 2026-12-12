"""Bengaluru gazetteer from OpenStreetMap (spec Layer 4, Phase 4, D34).

``fetch-gazetteer`` downloads named places in Bengaluru from the Overpass API (public
mirrors, retried with back-off) into ``data/raw/osm/bengaluru_places.json``. ``build_gazetteer``
turns that into one row per (place, name variant) with coordinates and a level:

- level 1, landmark: bus stops, stations, junctions, layouts, tech parks, roads;
- level 2, locality: neighbourhoods, quarters, hamlets, villages, lakes;
- level 3, area: suburbs, towns, ward and PIN-code areas.

Name variants: ``name``, ``name:en``, ``name:kn``, ``alt_name``, ``old_name`` and the
hand-made aliases in ``data/gazetteer/aliases.csv``. Map data (c) OpenStreetMap
contributors, ODbL 1.0.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from crisislink.common.logging_setup import get_logger

log = get_logger(__name__)

DEFAULT_CITY = "bengaluru"


def places_file(data: Path, city: str = DEFAULT_CITY) -> Path:
    """The city's gazetteer extract (not its roads extract, which shares OSM way ids)."""
    return data / "raw" / "osm" / f"{city}_places.json"


def bbox_filter(bbox: tuple[float, float, float, float]) -> str:
    """Overpass bounding-box filter, "(south,west,north,east)"."""
    return "({},{},{},{})".format(*bbox)


COMMON_FILE = "common_words.txt"
COMMON_MIN_COUNT = 20  # a word in >= 20 public crisis messages is common, not a place


def common_words(data: Path) -> frozenset[str]:
    """Words frequent in the public crisis messages (D47), cached in data/interim/.

    The free-text place scan skips gazetteer names made only of these ("Central", "High
    School", "Florence" from Hurricane Florence). Built from word counts only; no message
    text is stored."""
    import re
    from collections import Counter

    out = data / "interim" / COMMON_FILE
    if out.is_file():
        return frozenset(out.read_text(encoding="utf-8").split())
    public = data / "processed" / "public.parquet"
    if not public.is_file():
        log.warning("%s missing: place scan without a common-word filter", public)
        return frozenset()
    counts: Counter[str] = Counter()
    for text in pd.read_parquet(public, columns=["text"])["text"]:
        counts.update(set(re.findall(r"[a-z]+", str(text).lower())))
    words = sorted(w for w, c in counts.items() if c >= COMMON_MIN_COUNT)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(words), encoding="utf-8")
    return frozenset(words)


MIRRORS = (
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)


def places_query(bbox: tuple[float, float, float, float]) -> str:
    _B = bbox_filter(bbox)
    return f"""[out:json][timeout:180];
(
  node["place"~"^(suburb|neighbourhood|locality|village|quarter|hamlet|town)$"]{_B};
  way["place"~"^(suburb|neighbourhood|locality|village|quarter)$"]{_B};
  relation["place"~"^(suburb|neighbourhood|locality|village|quarter)$"]{_B};
  way["natural"="water"]["name"]{_B};
  relation["natural"="water"]["name"]{_B};
  relation["water"~"lake|reservoir"]["name"]{_B};
  node["highway"="bus_stop"]["name"]{_B};
  node["railway"~"^(station|halt)$"]["name"]{_B};
  way["landuse"~"^(residential|commercial)$"]["name"]{_B};
  node["junction"]["name"]{_B};
  node["highway"="traffic_signals"]["name"]{_B};
  way["highway"~"^(primary|secondary|trunk|tertiary)$"]["name"]{_B};
  relation["boundary"="administrative"]["admin_level"~"^(9|10)$"]["name"]{_B};
);
out center tags;"""


LEVEL_LANDMARK, LEVEL_LOCALITY, LEVEL_AREA = 1, 2, 3

# Name variants read from OSM: English, the Indian languages, and alternative names (D49).
INDIAN_LANGS = ("kn", "ta", "te", "ml", "hi", "mr", "bn", "as", "gu", "pa", "or")
NAME_TAGS = ("name", "name:en", *(f"name:{c}" for c in INDIAN_LANGS), "alt_name", "old_name")
# Unicode blocks of the Indian scripts, in code-point order.
SCRIPTS = (
    ("devanagari", "\u0900", "\u097f"), ("bengali", "\u0980", "\u09ff"),
    ("gurmukhi", "\u0a00", "\u0a7f"), ("gujarati", "\u0a80", "\u0aff"),
    ("oriya", "\u0b00", "\u0b7f"), ("tamil", "\u0b80", "\u0bff"),
    ("telugu", "\u0c00", "\u0c7f"), ("kannada", "\u0c80", "\u0cff"),
    ("malayalam", "\u0d00", "\u0d7f"),
)  # fmt: skip


def script_of(name: str) -> str:
    """The Indian script most of ``name``'s letters are in, else "latin"."""
    counts: dict[str, int] = {}
    for c in name:
        for script, lo, hi in SCRIPTS:
            if lo <= c <= hi:
                counts[script] = counts.get(script, 0) + 1
                break
    return max(counts, key=counts.__getitem__) if counts else "latin"


def fetch_osm(
    out: Path,
    retries: int = 6,
    user_agent: str = "crisislink-research/0.1",
    query: str = "",
) -> Path:
    """Run ``query`` on the Overpass mirrors with exponential back-off; save JSON + metadata."""
    import urllib.parse
    import urllib.request

    data = urllib.parse.urlencode({"data": query}).encode()
    wait = 15.0
    last = ""
    for attempt in range(retries):
        for url in MIRRORS:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": user_agent})
            try:
                with urllib.request.urlopen(req, timeout=400) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                if body.get("elements"):
                    body["crisislink"] = {
                        "server": url,
                        "fetched_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                        "query": query,
                    }
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
                    return out
                last = f"{url}: empty result"
            except Exception as exc:  # noqa: BLE001 - busy servers fail in many ways
                last = f"{url}: {exc}"
            log.warning("overpass attempt %d failed: %s", attempt + 1, last)
        time.sleep(wait)
        wait *= 2
    raise RuntimeError(f"Overpass mirrors unavailable: {last}")


def _kind(tags: dict[str, str]) -> tuple[str, int]:
    place = tags.get("place")
    if place in ("suburb", "town"):
        return place, LEVEL_AREA
    if place:
        return place, LEVEL_LOCALITY
    if tags.get("boundary") in ("administrative", "postal_code"):
        return "ward", LEVEL_AREA
    if tags.get("natural") == "water" or tags.get("water"):
        return "lake", LEVEL_LOCALITY  # lakes are kilometres wide: locality-level precision
    if tags.get("highway") == "bus_stop":
        return "bus_stop", LEVEL_LANDMARK
    if tags.get("railway"):
        return "station", LEVEL_LANDMARK
    if tags.get("highway") in ("primary", "secondary", "trunk", "tertiary"):
        return "road", LEVEL_LANDMARK
    if tags.get("landuse"):
        return "layout", LEVEL_LANDMARK
    return "landmark", LEVEL_LANDMARK


def build_gazetteer(raw_files: list[Path], aliases_path: Path | None = None) -> pd.DataFrame:
    """One row per (OSM element, name variant): ``place_id, name, script, kind, level,
    lat, lon, canonical``. Roads are merged per name (many short OSM ways)."""
    seen: dict[str, dict[str, Any]] = {}
    for f in raw_files:
        for e in json.loads(f.read_text(encoding="utf-8"))["elements"]:
            seen[f"{e['type']}/{e['id']}"] = e
    rows = []
    for pid, e in seen.items():
        tags = e.get("tags", {})
        lat = e.get("lat", e.get("center", {}).get("lat"))
        lon = e.get("lon", e.get("center", {}).get("lon"))
        if lat is None or not tags.get("name"):
            continue
        kind, level = _kind(tags)
        canonical = tags.get("name:en") or tags["name"]
        names = {tags.get(k) for k in NAME_TAGS}
        for alt in (tags.get("alt_name") or "").split(";"):
            names.add(alt.strip())
        for n in filter(None, names):
            rows.append({"place_id": pid, "name": n, "kind": kind, "level": level,
                         "lat": float(lat), "lon": float(lon), "canonical": canonical})  # fmt: skip
    gz = pd.DataFrame(rows)
    # roads: one point per road name (mean of its pieces), so "Yemalur Main Road" is one place
    roads = gz[gz["kind"] == "road"]
    if len(roads):
        agg = roads.groupby(["canonical", "name"], as_index=False).agg(
            lat=("lat", "mean"), lon=("lon", "mean"), place_id=("place_id", "first")
        )
        agg["kind"], agg["level"] = "road", LEVEL_LANDMARK
        gz = pd.concat([gz[gz["kind"] != "road"], agg], ignore_index=True)
    if aliases_path and aliases_path.is_file():
        gz = _add_aliases(gz, aliases_path)
    gz["script"] = gz["name"].map(script_of)
    return gz.drop_duplicates(["place_id", "name"]).reset_index(drop=True)


def _add_aliases(gz: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Hand-made aliases attach to the OSM places whose name is the alias row's ``osm_name``
    (empty: no OSM place, e.g. the whole city)."""
    al = pd.read_csv(path, dtype=str, keep_default_na=False)
    extra = []
    by_name = gz.assign(key=gz["name"].str.lower())
    for r in al.itertuples():
        target = getattr(r, "osm_name", r.place)
        if not target:
            continue
        hit = by_name[by_name["key"] == target.lower()]
        for h in hit.drop_duplicates("place_id").itertuples():
            extra.append({"place_id": h.place_id, "name": r.alias, "kind": h.kind,
                          "level": h.level, "lat": h.lat, "lon": h.lon,
                          "canonical": h.canonical})  # fmt: skip
    return pd.concat([gz, pd.DataFrame(extra)], ignore_index=True) if extra else gz
