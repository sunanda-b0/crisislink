"""D48: road teams start at real OSM services nearest the flood zones."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Point

from crisislink.common.config import load_config
from crisislink.simulator.run import team_bases


class FakeTT:
    """Snaps every point to itself."""

    def __init__(self) -> None:
        self.g = SimpleNamespace(lat=np.zeros(0), lon=np.zeros(0))

    def snap(self, lat, lon, boats):
        self.g.lat, self.g.lon = np.asarray(lat), np.asarray(lon)
        return np.array([0]), np.array([0.0])


def test_osm_bases_nearest_named_services(tmp_path: Path) -> None:
    def el(i, lat, lon, **tags):
        return {"type": "node", "id": i, "lat": lat, "lon": lon, "tags": tags}

    els = [
        el(1, 12.95, 77.70, amenity="fire_station", name="Near FS"),
        el(2, 13.10, 77.50, amenity="fire_station", name="Far FS"),
        el(3, 12.93, 77.68, amenity="fire_station"),  # unnamed: skipped
        el(4, 12.94, 77.69, amenity="hospital", name="ER Hospital", emergency="yes"),
        el(5, 12.931, 77.681, amenity="hospital", name="Clinic"),  # no emergency: skipped
        el(6, 12.930, 77.680, amenity="fire_station", name="Inside FS"),  # in the flood
    ]
    osm = tmp_path / "raw" / "osm"
    osm.mkdir(parents=True)
    (osm / "bengaluru_services.json").write_text(json.dumps({"elements": els}), "utf-8")
    eng = SimpleNamespace(
        depot_source="osm",
        depot_amenity={"ndrf_team": "fire_station", "ambulance": "hospital"},
        depots={},
        boat_staging=1,
    )
    cfg = SimpleNamespace(path=lambda key: tmp_path, simulation=SimpleNamespace(engine=eng))
    zones = Point(77.68, 12.93).buffer(0.005)
    bases = team_bases(cfg, FakeTT(), zones, None, {"ndrf_team": 2, "ambulance": 1})
    assert [b.name for b in bases["ndrf_team"]] == ["Near FS", "Far FS"]
    assert [b.name for b in bases["ambulance"]] == ["ER Hospital"]
    assert len(bases["boat"]) == 1


def test_flood_zones_from_a_named_river(tmp_path: Path) -> None:
    from crisislink.allocation.roads import build_flood_zones, load_flood_zones

    way = {
        "type": "way",
        "id": 1,
        "tags": {"waterway": "river", "name": "Adyar River"},
        "geometry": [{"lat": 13.00, "lon": 80.20}, {"lat": 13.01, "lon": 80.25}],
    }
    raw = tmp_path / "roads.json"
    raw.write_text(json.dumps({"elements": [way]}), encoding="utf-8")
    fc = build_flood_zones(raw, ["adyar"], (12.85, 80.00, 13.25, 80.33))
    out = tmp_path / "z.geojson"
    out.write_text(json.dumps(fc), encoding="utf-8")
    zones = load_flood_zones(out)
    assert zones.contains(Point(80.225, 13.005))  # on the river
    assert not zones.contains(Point(80.225, 13.05))  # ~5 km away
    with pytest.raises(ValueError):
        build_flood_zones(raw, ["cooum"], (12.85, 80.00, 13.25, 80.33))


def test_city_config() -> None:
    cfg = load_config()
    c = cfg.city("chennai")
    assert c.language == "ta" and c.contains(13.08, 80.27) and not c.contains(12.97, 77.59)
    with pytest.raises(ValueError):
        cfg.city("atlantis")
