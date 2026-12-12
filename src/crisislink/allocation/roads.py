"""Road graph, flood zones and travel times (spec Layer 6, Phase 6).

Data: OpenStreetMap roads (service roads left out) and water bodies for one city of
``configs/cities.yaml`` (D49), from Overpass (``fetch-roads --city``), (c) OpenStreetMap
contributors, ODbL 1.0. OSMnx is not used: its compiled dependencies are blocked on this
laptop (Smart App Control), and a plain networkx graph is enough here.

Flood zones (D38): there is no public hazard polygon for the 2022 Bengaluru floods, so
the zones are an approximation built from map data: the named lakes of the spec's three
flood areas (Bellandur, Varthur, and the Mahadevapura lakes), buffered by
``lake_buffer_m``, plus storm-water drains and streams within ``drain_radius_km`` of
those lakes, buffered by ``drain_buffer_m``. Other cities (D49) name their own water in
``flood_water``: lakes, and rivers or canals (centre lines buffered by ``river_buffer_m``,
e.g. the Adyar in Chennai, the Brahmaputra in Guwahati). The polygons are written to
``data/flood_zones/<city>.geojson`` with that provenance.

Vehicles:
- road vehicles (ambulance, NDRF team) use the graph without flooded segments;
- boats use every segment, at boat speed (driven on a trailer to the water's edge and
  then on flooded streets; a simplification).
A point inside a flood zone, or farther than ``max_snap_km`` from a usable node, is
unreachable for road vehicles: a stranded house can only be reached by boat.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from crisislink.common.logging_setup import get_logger

log = get_logger(__name__)

DRIVABLE = (
    "motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|"
    "motorway_link|trunk_link|primary_link|secondary_link|tertiary_link"
)
EARTH_KM = 6371.0088


def osm_file(data: Path, city: str, kind: str) -> Path:
    """``data/raw/osm/<city>_<kind>.json``; kind = places, roads or services (D49)."""
    return data / "raw" / "osm" / f"{city}_{kind}.json"


def zones_file(data: Path, city: str) -> Path:
    return data / "flood_zones" / f"{city}.geojson"


def graph_cache(data: Path, city: str) -> Path:
    return data / "interim" / f"road_graph_{city}.npz"


def roads_query(bbox: tuple[float, float, float, float]) -> str:
    from crisislink.geocoding.gazetteer import bbox_filter

    _B = bbox_filter(bbox)
    return f"""[out:json][timeout:300];
(
  way["highway"~"^({DRIVABLE})$"]{_B};
  way["natural"="water"]{_B};
  relation["natural"="water"]{_B};
  way["waterway"~"^(river|stream|canal|drain)$"]{_B};
);
out geom qt;"""


def services_query(bbox: tuple[float, float, float, float]) -> str:
    from crisislink.geocoding.gazetteer import bbox_filter

    _B = bbox_filter(bbox)
    return f"""[out:json][timeout:180];
(
  nwr["amenity"~"^(fire_station|hospital)$"]{_B};
  nwr["emergency"="ambulance_station"]{_B};
);
out center tags;"""


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def fetch_services(out: Path, bbox: tuple[float, float, float, float]) -> Path:
    """Fire stations, hospitals and ambulance stations (team bases, D48)."""
    from crisislink.geocoding.gazetteer import fetch_osm

    return fetch_osm(out, query=services_query(bbox))


def fetch_roads(out: Path, bbox: tuple[float, float, float, float]) -> Path:
    from crisislink.geocoding.gazetteer import fetch_osm

    return fetch_osm(out, query=roads_query(bbox))


def _elements(raw: Path) -> list[dict[str, Any]]:
    return json.loads(raw.read_text(encoding="utf-8"))["elements"]


# -- flood zones -------------------------------------------------------------------------


def _to_metres(lat0: float):
    """Local equirectangular projection (good to <0.1% over 20 km)."""
    kx = np.radians(1) * EARTH_KM * 1000 * np.cos(np.radians(lat0))
    ky = np.radians(1) * EARTH_KM * 1000
    return kx, ky


def build_flood_zones(
    raw: Path,
    flood_water: list[str] | tuple[str, ...],
    bbox: tuple[float, float, float, float],
    lake_buffer_m: float = 250.0,
    drain_buffer_m: float = 120.0,
    drain_radius_km: float = 1.5,
    river_buffer_m: float = 300.0,
) -> dict[str, Any]:
    """GeoJSON FeatureCollection of approximate flood zones (see module docstring).

    Water areas (lakes, river banks) whose name contains one of ``flood_water`` are buffered
    by ``lake_buffer_m``; named river and canal centre lines by ``river_buffer_m`` (D49); drains
    and streams near them by ``drain_buffer_m``."""
    from shapely.geometry import LineString, Polygon, mapping
    from shapely.ops import polygonize, transform, unary_union

    lat0 = (bbox[0] + bbox[2]) / 2
    lon0 = (bbox[1] + bbox[3]) / 2
    kx, ky = _to_metres(lat0)
    keys = tuple(k.lower() for k in flood_water)

    def fwd(x, y):
        return ((np.asarray(x) - lon0) * kx, (np.asarray(y) - lat0) * ky)

    def back(x, y):
        return (np.asarray(x) / kx + lon0, np.asarray(y) / ky + lat0)

    lakes, rivers, drains = [], [], []
    for el in _elements(raw):
        tags = el.get("tags", {})
        # the main name may be in the local script ("கூவம் ஆறு"): check the English one too
        name = " / ".join(tags[t] for t in ("name", "name:en") if tags.get(t)).lower()
        named = any(k in name for k in keys)
        if el["type"] == "way" and "geometry" in el:
            pts = [(g["lon"], g["lat"]) for g in el["geometry"]]
            if tags.get("natural") == "water" and len(pts) >= 4 and pts[0] == pts[-1]:
                if named:
                    lakes.append((name, transform(fwd, Polygon(pts))))
            elif tags.get("waterway") in ("river", "canal") and named and len(pts) >= 2:
                rivers.append((name, transform(fwd, LineString(pts))))
            elif "waterway" in tags and len(pts) >= 2:
                drains.append(transform(fwd, LineString(pts)))
        elif el["type"] == "relation" and tags.get("natural") == "water" and named:
            # a river bank's outer ring is often split over many ways: join them first
            lines = [
                LineString([(g["lon"], g["lat"]) for g in m["geometry"]])
                for m in el.get("members", [])
                if m.get("role") == "outer" and len(m.get("geometry", [])) >= 2
            ]
            for poly in polygonize(unary_union(lines)) if lines else []:
                lakes.append((name, transform(fwd, poly)))
    if not lakes and not rivers:
        raise ValueError(f"no water named like {list(keys)} in the OSM extract")
    water = unary_union([p.buffer(0) for _, p in lakes] + [r.buffer(1) for _, r in rivers])
    near = water.buffer(drain_radius_km * 1000)
    parts = [unary_union([p.buffer(0) for _, p in lakes]).buffer(lake_buffer_m)] if lakes else []
    parts += [r.buffer(river_buffer_m) for _, r in rivers]
    parts += [d.intersection(near).buffer(drain_buffer_m) for d in drains if d.intersects(near)]
    s, w, n, e = bbox  # whole ways come back: keep only the city's area
    area = transform(fwd, Polygon([(w, s), (e, s), (e, n), (w, n)]))
    zone = transform(back, unary_union(parts).intersection(area).simplify(20))
    polys = list(zone.geoms) if zone.geom_type == "MultiPolygon" else [zone]
    names = sorted({n for n, _ in lakes} | {n for n, _ in rivers})
    feats = [
        {"type": "Feature", "properties": {"zone": i}, "geometry": mapping(p)}
        for i, p in enumerate(polys)
    ]
    return {
        "type": "FeatureCollection",
        "properties": {
            "source": "approximation from OpenStreetMap water and drains (ODbL); not a hazard map",
            "lakes": names,
            "lake_buffer_m": lake_buffer_m,
            "river_buffer_m": river_buffer_m,
            "drain_buffer_m": drain_buffer_m,
            "drain_radius_km": drain_radius_km,
        },
        "features": feats,
    }


def load_flood_zones(path: Path):
    from shapely.geometry import shape
    from shapely.ops import unary_union

    fc = json.loads(path.read_text(encoding="utf-8"))
    return unary_union([shape(f["geometry"]) for f in fc["features"]])


# -- graph -------------------------------------------------------------------------------


@dataclass
class RoadGraph:
    """Undirected road graph in CSR form: node coordinates and edge lengths in km."""

    lat: np.ndarray
    lon: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    km: np.ndarray
    flooded: np.ndarray  # bool per edge
    node_flooded: np.ndarray  # bool per node

    def matrix(self, boats: bool):
        """Sparse adjacency (km) for scipy's shortest paths."""
        from scipy.sparse import coo_matrix

        keep = np.ones(len(self.km), bool) if boats else ~self.flooded
        n = len(self.lat)
        s, d, w = self.src[keep], self.dst[keep], self.km[keep]
        return coo_matrix((np.r_[w, w], (np.r_[s, d], np.r_[d, s])), shape=(n, n)).tocsr()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.__dict__)

    @classmethod
    def load(cls, path: Path) -> RoadGraph:
        z = np.load(path)
        return cls(**{k: z[k] for k in cls.__dataclass_fields__})


def build_graph(raw: Path, zones=None) -> RoadGraph:
    """Graph from OSM ways (``out geom``): consecutive way points become edges; points
    shared by ways (same coordinates) become junctions. Only the largest connected
    component is kept."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    index: dict[tuple[float, float], int] = {}
    src, dst = [], []
    for el in _elements(raw):
        if el["type"] != "way" or "highway" not in el.get("tags", {}):
            continue
        ids = []
        for g in el.get("geometry", []):
            key = (round(g["lat"], 7), round(g["lon"], 7))
            ids.append(index.setdefault(key, len(index)))
        src += ids[:-1]
        dst += ids[1:]
    coords = np.array(list(index), dtype=float)
    lat, lon = coords[:, 0], coords[:, 1]
    src_a, dst_a = np.array(src), np.array(dst)
    keep = src_a != dst_a
    src_a, dst_a = src_a[keep], dst_a[keep]
    n = len(lat)
    adj = coo_matrix((np.ones(len(src_a)), (src_a, dst_a)), shape=(n, n))
    _, comp = connected_components(adj, directed=False)
    main = comp == np.bincount(comp).argmax()
    new_id = np.cumsum(main) - 1
    e_keep = main[src_a] & main[dst_a]
    src_a, dst_a = new_id[src_a[e_keep]], new_id[dst_a[e_keep]]
    lat, lon = lat[main], lon[main]
    km = haversine_km(lat[src_a], lon[src_a], lat[dst_a], lon[dst_a])
    node_fl = np.zeros(len(lat), bool)
    if zones is not None:
        from shapely import contains_xy

        node_fl = contains_xy(zones, lon, lat)
    # an edge is flooded when either end or its midpoint is inside a zone
    flooded = node_fl[src_a] | node_fl[dst_a]
    if zones is not None:
        from shapely import contains_xy

        mid = contains_xy(zones, (lon[src_a] + lon[dst_a]) / 2, (lat[src_a] + lat[dst_a]) / 2)
        flooded |= mid
    log.info(
        "road graph: %d nodes, %d edges (%.0f km), %.1f%% of edges flooded",
        len(lat), len(km), km.sum(), 100 * flooded.mean() if len(km) else 0,
    )  # fmt: skip
    return RoadGraph(lat, lon, src_a, dst_a, km, flooded, node_fl)


class TravelTimes:
    """Shortest-path travel minutes between arbitrary points, per vehicle mode."""

    def __init__(self, graph: RoadGraph, zones=None, max_snap_km: float = 0.5):
        from scipy.spatial import cKDTree

        self.g = graph
        self.zones = zones
        self.max_snap_km = max_snap_km
        self._csr = {b: graph.matrix(b) for b in (True, False)}
        kx = np.cos(np.radians(np.mean(graph.lat)))
        self._kx = kx
        self._xy = np.c_[graph.lon * kx, graph.lat]
        self._tree = {
            True: cKDTree(self._xy),
            False: cKDTree(self._xy[self._dry_nodes()]),
        }
        self._dry_index = np.flatnonzero(self._dry_nodes())

    def _dry_nodes(self) -> np.ndarray:
        """Nodes of the largest component left after flooded segments are removed (the
        "mainland" where depots are). Dry pockets cut off by water count as islands."""
        from scipy.sparse.csgraph import connected_components

        _, comp = connected_components(self._csr[False], directed=False)
        ok = ~self.g.flooded
        touched = np.zeros(len(self.g.lat), bool)
        touched[self.g.src[ok]] = True
        touched[self.g.dst[ok]] = True
        main = np.bincount(comp[touched]).argmax()
        return touched & (comp == main)

    def snap(self, lat: np.ndarray, lon: np.ndarray, boats: bool) -> tuple[np.ndarray, np.ndarray]:
        """Nearest usable node and the straight-line distance to it (km)."""
        q = np.c_[np.asarray(lon) * self._kx, np.asarray(lat)]
        _, idx = self._tree[boats].query(q)
        node = idx if boats else self._dry_index[idx]
        d = haversine_km(np.asarray(lat), np.asarray(lon), self.g.lat[node], self.g.lon[node])
        return node, d

    def minutes(self, lat, lon, speed_kmph: float, boats: bool) -> np.ndarray:
        """Matrix [i, j] of travel minutes from point i to point j; inf = unreachable.

        Off-graph legs (point to nearest node) are counted at the same speed."""
        from scipy.sparse.csgraph import dijkstra

        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        node, snap = self.snap(lat, lon, boats)
        uniq, inv = np.unique(node, return_inverse=True)
        dist = dijkstra(self._csr[boats], directed=False, indices=uniq)[:, uniq]
        km = dist[inv][:, inv] + snap[:, None] + snap[None, :]
        km[np.diag_indices_from(km)] = 0
        bad = snap > self.max_snap_km
        if not boats and self.zones is not None:
            from shapely import contains_xy

            bad |= contains_xy(self.zones, lon, lat)  # inside a flood zone: boats only
        km[bad, :] = np.inf
        km[:, bad] = np.inf
        np.fill_diagonal(km, 0)
        return km / speed_kmph * 60

    def row_km(self, lat: float, lon: float, others_lat, others_lon, boats: bool) -> np.ndarray:
        """Road km from one new point to each of ``others`` (inf = unreachable). Used to grow
        the point table one live message at a time: one Dijkstra instead of a full matrix."""
        from scipy.sparse.csgraph import dijkstra

        o_lat, o_lon = np.asarray(others_lat, float), np.asarray(others_lon, float)
        node, snap = self.snap(np.array([lat]), np.array([lon]), boats)
        o_node, o_snap = self.snap(o_lat, o_lon, boats)
        dist = dijkstra(self._csr[boats], directed=False, indices=int(node[0]))
        km = dist[o_node] + snap[0] + o_snap
        bad_o = o_snap > self.max_snap_km
        bad_new = bool(snap[0] > self.max_snap_km)
        if not boats and self.zones is not None:
            from shapely import contains_xy

            bad_o |= contains_xy(self.zones, o_lon, o_lat)
            bad_new |= bool(contains_xy(self.zones, np.array([lon]), np.array([lat]))[0])
        km[bad_o] = np.inf
        if bad_new:
            km[:] = np.inf
        return km
