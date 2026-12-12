from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from crisislink.geocoding.gazetteer import build_gazetteer
from crisislink.geocoding.geocoder import Geocoder, kannada_stem, km, spelling_key
from crisislink.preprocessing.translit import strip_case_ending, transliterate


def test_transliterate_and_case_endings() -> None:
    assert transliterate("ಪನತ್ತೂರು") == "panattuuru"
    assert transliterate("ಬೆಂಗಳೂರು") == "bengaluuru"
    assert strip_case_ending("ಕಾಸವನಹಳ್ಳಿಯ") == "ಕಾಸವನಹಳ್ಳಿ"
    assert strip_case_ending("ಗುಂಜೂರಿನ") == "ಗುಂಜೂರು"
    assert strip_case_ending("ಮಹದೇವಪುರದಲ್ಲಿ") == "ಮಹದೇವಪುರ"
    assert strip_case_ending("ಬೆಳ್ಳಂದೂರಲ್ಲಿ") == "ಬೆಳ್ಳಂದೂರು"
    assert strip_case_ending("ಹೂಡಿ") == "ಹೂಡಿ"


def test_spelling_key_merges_variants() -> None:
    assert spelling_key("Bellanduru") == spelling_key("Bellandur")
    assert spelling_key("Hope Farm junction") == spelling_key("Hope Farm")
    assert spelling_key("Hoodi") == spelling_key(transliterate("ಹೂಡಿ"))
    assert spelling_key("Varthur kere") == spelling_key("Varthur Lake")
    assert kannada_stem("ಬೆಳ್ಳಂದೂರು") == "ಬೆಳ್ಳಂದೂರ"


def test_km() -> None:
    assert km(12.9, 77.6, 12.9, 77.6) == 0
    assert km(12.9, 77.6, 13.0, 77.6) == pytest.approx(11.1, abs=0.1)


def node(i, lat, lon, **tags):
    return {"type": "node", "id": i, "lat": lat, "lon": lon, "tags": tags}


def osm(tmp_path: Path) -> Path:
    els = [
        node(1, 12.93, 77.68, place="suburb", name="Bellanduru", **{"name:kn": "ಬೆಳ್ಳಂದೂರು"}),
        node(2, 12.936, 77.661, natural="water", name="Bellandur Lake",
             **{"name:kn": "ಬೆಳ್ಳಂದೂರು ಕೆರೆ"}),
        node(3, 12.91, 77.68, highway="bus_stop", name="Bellanduru Gate"),
        node(4, 12.95, 77.70, place="suburb", name="Panathur"),
        node(5, 13.04, 77.59, place="suburb", name="Hebbal"),
        node(6, 13.035, 77.597, highway="bus_stop", name="Hebbal"),
        node(7, 12.92, 77.67, place="quarter", name="Kariyammana Agrahara"),
    ]  # fmt: skip
    p = tmp_path / "osm.json"
    p.write_text(json.dumps({"elements": els}), encoding="utf-8")
    return p


def test_geocoder_matching_rules(tmp_path: Path) -> None:
    gz = build_gazetteer([osm(tmp_path)])
    assert set(gz["script"]) == {"latin", "kannada"}
    geo = Geocoder(gz)
    assert geo.resolve("Bellandur").name == "Bellanduru"  # spelling key
    assert geo.resolve("ಬೆಳ್ಳಂದೂರಲ್ಲಿ").name == "Bellanduru"  # stem, not the lake
    assert geo.resolve("Bellandur lake").kind == "lake"  # kind word
    assert geo.resolve("Bellandur gate").kind == "bus_stop"
    m = geo.resolve("ಪನತ್ತೂರು")  # no Kannada name in OSM: transliteration
    assert m.name == "Panathur" and m.method == "translit"
    assert geo.resolve("Hebbal").kind == "suburb"  # bare name = the area, not the bus stop
    assert geo.resolve("Chennai") is None
    # message level: most specific place; the lake is locality-level, so the quarter wins
    best = geo.geocode(["Kariyammana Agrahara", "Bellandur lake"])
    assert best.name == "Kariyammana Agrahara"


def test_aliases_attach_by_osm_name(tmp_path: Path) -> None:
    al = tmp_path / "aliases.csv"
    pd.DataFrame(
        [
            {"place": "Bellandur", "kind": "locality", "alias": "Bellandoor", "script": "latin",
             "osm_name": "Bellanduru"},
            {"place": "Bengaluru", "kind": "city", "alias": "Bangalore", "script": "latin",
             "osm_name": ""},
        ]
    ).to_csv(al, index=False)  # fmt: skip
    gz = build_gazetteer([osm(tmp_path)], al)
    row = gz[gz["name"] == "Bellandoor"]
    assert len(row) == 1 and row["canonical"].iloc[0] == "Bellanduru"
    assert gz[gz["name"] == "Bangalore"].empty


def test_find_mentions_scans_free_text(tmp_path: Path) -> None:
    """D47: a place missing from the hand-made aliases is still found in the text."""
    els = json.loads(osm(tmp_path).read_text(encoding="utf-8"))["elements"]
    els += [
        node(8, 12.877, 77.545, railway="station", name="Vajarahalli",
             **{"name:kn": "ವಾಜರಹಳ್ಳಿ"}),
        node(9, 12.95, 77.60, highway="bus_stop", name="Central"),
        node(10, 12.96, 77.61, highway="bus_stop", name="High School"),
    ]  # fmt: skip
    p = tmp_path / "osm2.json"
    p.write_text(json.dumps({"elements": els}), encoding="utf-8")
    geo = Geocoder(build_gazetteer([p]), common_words={"central", "high", "school", "water"})
    assert geo.find_mentions("water in house at Vajarahalli, 3 stuck") == ["Vajarahalli"]
    assert geo.find_mentions("ವಾಜರಹಳ್ಳಿಯಲ್ಲಿ ಮನೆಗೆ ನೀರು") == ["ವಾಜರಹಳ್ಳಿಯಲ್ಲಿ"]
    assert geo.find_mentions("near Bellandur lake") == ["Bellandur lake"]  # longest name
    # names made only of common words are not looked for
    assert geo.find_mentions("stuck in the high school near central") == []
    m = geo.geocode(geo.find_mentions("help at vajarahalli"))
    assert m is not None and abs(m.lat - 12.877) < 1e-6


def test_script_of_and_native_stems() -> None:
    from crisislink.geocoding.gazetteer import script_of
    from crisislink.geocoding.geocoder import native_stem

    assert script_of("ವಾಜರಹಳ್ಳಿ") == "kannada"
    assert script_of("வேளச்சேரி") == "tamil"
    assert script_of("গুৱাহাটী") == "bengali"  # Assamese is written in the Bengali script
    assert script_of("Velachery") == "latin"
    assert native_stem("ಬೆಳ್ಳಂದೂರು") == kannada_stem("ಬೆಳ್ಳಂದೂರು")  # Kannada unchanged (D49)
    assert native_stem("வேளச்சேரி") == "வேளச்சேர"
    assert native_stem("গুৱাহাটী") == "গুৱাহাট"


def test_find_mentions_in_tamil_and_assamese(tmp_path: Path) -> None:
    els = [
        node(1, 12.98, 80.22, place="suburb", name="Velachery", **{"name:ta": "வேளச்சேரி"}),
        node(2, 26.18, 91.75, place="suburb", name="Chandmari", **{"name:as": "চান্দমাৰী"}),
    ]
    p = tmp_path / "osm.json"
    p.write_text(json.dumps({"elements": els}), encoding="utf-8")
    geo = Geocoder(build_gazetteer([p]))
    # Tamil "in Velachery" (case ending on the name), Assamese "in Chandmari"
    m = geo.geocode(geo.find_mentions("வேளச்சேரியில் வீட்டில் தண்ணீர், 4 பேர் சிக்கியுள்ளோம்"))
    assert m is not None and abs(m.lat - 12.98) < 1e-6
    m = geo.geocode(geo.find_mentions("চান্দমাৰীত পানী সোমাইছে, সহায় লাগে"))
    assert m is not None and abs(m.lat - 26.18) < 1e-6
