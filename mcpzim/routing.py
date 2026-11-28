"""StreetZim routing: parse SZRG binary graphs and run A* shortest paths.

The binary layout mirrors streetzim's ``routing-data/graph.bin`` as produced by
``create_osm_zim.py`` (and the Swift reader in ``swift/MCPZimKit/SZRGGraph.swift``):

* v2 — edge = (target, dist_dm, speed<<24 | geom24, name), geometry inline.
* v3 — edge = (target, speed<<24 | dist_dm24, geom_u32, name), geometry inline.
* v4 — v3 plus a trailing class/access u32 per edge (read and ignored).
* v5 — v4 edges, but the geometry tables move to a companion
  ``routing-data/graph-geoms.bin`` (SZGM v1). Without it, route polylines fall
  back to node coordinates.

Very large builds split ``graph.bin`` (and the SZGM companion) into byte-range
chunks listed by ``routing-data/graph-chunk-manifest.json``; see
:func:`reassemble_chunked`.

The A* cost and heuristic match the JavaScript viewer so results are identical
to what the map UI would return.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import logging
import math
import struct
import sys
import threading
from array import array
from dataclasses import dataclass, field
from typing import Sequence

from .library import OpenZim

log = logging.getLogger(__name__)


EARTH_R_M = 6_371_000.0
_SPEED_CEILING_KMH = 100.0  # heuristic fallback for graphs with no usable speeds.
_NO_GEOM = 0xFFFFFF  # v2's 24-bit "no geometry" sentinel (v3+ use 0xFFFFFFFF).
SUPPORTED_SZRG_VERSIONS = (2, 3, 4, 5)

# A request point further than this from every graph node is not "near a road
# in this map" — it is outside the area the ZIM covers. Snapping it anyway
# produced confident routes that started hundreds of kilometres from the user.
MAX_SNAP_M = 25_000.0
# With several maps loaded, a map whose roads pass within this distance of
# both endpoints is preferred over one that only reaches them within
# MAX_SNAP_M — otherwise a trip near the edge of a small city map was routed
# on that map's edge roads instead of on the country map that contains it.
STRICT_SNAP_M = 2_000.0

GRAPH_PATH = "routing-data/graph.bin"
GRAPH_CHUNK_MANIFEST = "routing-data/graph-chunk-manifest.json"
GEOMS_PATH = "routing-data/graph-geoms.bin"
GEOMS_CHUNK_MANIFEST = "routing-data/graph-geoms-chunk-manifest.json"

# Same hard caps as SZRGChunked.swift: a hostile manifest must not be able to
# drive an allocation before any payload has been read.
MAX_CHUNKS = 256
MAX_CHUNK_BYTES = 2 * 1024 * 1024 * 1024
MAX_TOTAL_BYTES = 4 * 1024 * 1024 * 1024


class OutsideCoverageError(ValueError):
    """A route endpoint is too far from any road in the chosen graph."""

    def __init__(self, endpoint: str, lat: float, lon: float, snap_m: float, zim_name: str = ""):
        self.endpoint = endpoint
        self.lat = lat
        self.lon = lon
        self.snap_m = snap_m
        self.zim_name = zim_name
        where = zim_name or "the loaded map"
        distance = "" if math.isinf(snap_m) else f": the nearest road is {snap_m / 1000:.1f} km away"
        super().__init__(
            f"{endpoint} ({lat}, {lon}) is outside the area covered by {where}{distance}. "
            f"Load a streetzim covering that area, or pick a point inside the map."
        )

# Typecodes for the graph's index arrays. 'I'/'i' are C unsigned int/int, which
# CPython gives as 4 bytes on every platform we ship on — exactly the width of
# the on-disk SZRG uint32 fields, so they represent every index the format can
# express (a million-node graph tops out near 2**20, four decimal orders of
# headroom). 'L'/'l' are the widened fallbacks in case a build ever hands back a
# narrow int; 'q'/'Q' would double the footprint the perf review asked us to cut.
_IDX_U32 = "I" if array("I").itemsize >= 4 else "L"
_IDX_I32 = "i" if array("i").itemsize >= 4 else "l"


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres."""
    rlat1 = math.radians(lat1)
    rlat2 = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_R_M * math.asin(math.sqrt(a))


def _decode_varint(data: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    result = 0
    while True:
        if pos >= len(data):
            raise ValueError("varint truncated: read past end of buffer")
        b = data[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift >= 64:
            raise ValueError("varint too long")


def _zigzag_decode(n: int) -> int:
    return (n >> 1) ^ -(n & 1)


def _le_array(typecode: str, blob, pos: int, count: int, label: str) -> array:
    """``count`` little-endian 4-byte ints at ``pos`` as a typed array.

    Reads straight from the buffer (no boxed per-value tuple) and checks the
    table fits first, so a forged count fails as "truncated" instead of
    allocating.
    """
    nbytes = 4 * count
    if count < 0 or pos + nbytes > len(blob):
        raise ValueError(f"truncated {label}: need {nbytes} bytes at offset {pos}, have {len(blob) - pos}")
    out = array(typecode)
    out.frombytes(memoryview(blob)[pos : pos + nbytes])
    if sys.byteorder != "little":
        out.byteswap()
    return out


def _check_offsets(offsets: array, limit: int, label: str) -> None:
    """An offset table must be non-decreasing and stay within ``limit``."""
    prev = 0
    for i, off in enumerate(offsets):
        if off < prev or off > limit:
            raise ValueError(f"{label} offset out of range at {i}: {off} (limit {limit})")
        prev = off


@dataclass
class Graph:
    """Parsed SZRG v2 routing graph, kept entirely in memory."""

    num_nodes: int
    num_edges: int
    # Parallel arrays so we can use tight Python loops / array lookups.
    # Typed `array`s rather than lists: a boxed Python scalar costs 24-32 B
    # against the 1-8 B stored here, and the A* relaxation loop walks
    # edge_targets/edge_dist_m/edge_speed_kmh once per edge per request — the
    # perf review measured ~4x RSS and poor cache locality on the million-node
    # city graphs this parser is aimed at (perf review, routing.py:103).
    # Coordinates and distances stay float64 ('d'): the wire format is e7-encoded
    # (1e-7 deg ~= 1 cm) and float32's ~7 significant digits cannot hold
    # 180.0000001 — its ULP near +/-180 deg is ~1.5e-5 deg (~1.7 m), which would
    # both coarsen the source data and change the 7-decimal polyline that
    # Route.to_dict emits.
    lat: array                  # degrees, 'd'
    lon: array                  # degrees, 'd'
    adj_offsets: array          # 'I', len == num_nodes + 1
    edge_targets: array         # 'I'
    edge_dist_m: array          # metres, 'd'
    edge_speed_kmh: array       # 'B' — the field is one whole byte on the wire
    edge_geom_idx: array        # 'i' (signed: -1 means "no polyline")
    edge_name_idx: array        # 'I', 0 for unnamed
    names: list[str]            # names[0] == "" (sentinel)
    geoms: list[array]          # polyline flattened to lat, lon, lat, lon ...
    # Fastest edge in the graph; the A* heuristic divides by this, so it must be
    # >= every edge speed to stay admissible (speeds decode from a full byte).
    max_speed_kmh: float = _SPEED_CEILING_KMH
    # Lazily-built uniform grid over (lat, lon) for nearest_node; guarded by
    # _grid_lock because graphs are cached and shared across server threads.
    _grid: dict[tuple[int, int], array] | None = field(default=None, repr=False, compare=False)
    _grid_cell_deg: float = field(default=0.0, repr=False, compare=False)
    _grid_bbox: tuple[int, int, int, int] = field(default=(0, 0, 0, 0), repr=False, compare=False)
    _grid_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @classmethod
    def parse(cls, blob, geoms_blob=None) -> "Graph":
        """Parse an SZRG v2–v5 graph from ``blob`` (bytes-like).

        ``geoms_blob`` is the SZGM companion of a v5 graph and is ignored for
        other versions. A v5 graph without a usable companion still routes;
        its polylines fall back to node coordinates. Raises ``ValueError`` for
        anything truncated or self-inconsistent.
        """
        if len(blob) < 32:
            raise ValueError("graph.bin too small")
        magic, version, num_nodes, num_edges, num_geoms, geom_bytes, num_names, names_bytes = (
            struct.unpack_from("<4s7I", blob, 0)
        )
        if magic != b"SZRG":
            raise ValueError(f"bad magic {magic!r}")
        if version not in SUPPORTED_SZRG_VERSIONS:
            raise ValueError(
                f"unsupported SZRG version {version} (supported: "
                f"{', '.join(map(str, SUPPORTED_SZRG_VERSIONS))})"
            )
        # A geometry can be shared by several directed edges, but a valid
        # writer never emits more geometries than edges.
        if num_geoms > num_edges:
            raise ValueError(f"geometry count {num_geoms} exceeds edge count {num_edges}")

        pos = 32

        # Node array is [lat_e7, lon_e7] pairs, read straight into a typed
        # array and converted by generator so a million-node graph never
        # materialises a boxed intermediate.
        nodes = _le_array(_IDX_I32, blob, pos, 2 * num_nodes, "node table")
        pos += 8 * num_nodes
        lat = array("d", (v / 1e7 for v in nodes[0::2]))
        lon = array("d", (v / 1e7 for v in nodes[1::2]))
        del nodes

        adj_offsets = _le_array(_IDX_U32, blob, pos, num_nodes + 1, "adjacency offsets")
        pos += 4 * (num_nodes + 1)
        # A* walks adj[n]..adj[n+1] for every node it expands; validate the
        # table once here so a corrupt one can't index past the edge arrays.
        _check_offsets(adj_offsets, num_edges, "adjacency")

        stride = 5 if version >= 4 else 4  # u32 words per edge record
        edges = _le_array(_IDX_U32, blob, pos, stride * num_edges, "edge table")
        pos += 4 * stride * num_edges
        edge_targets = edges[0::stride]
        word1 = edges[1::stride]
        word2 = edges[2::stride]
        edge_name_idx = edges[3::stride]
        del edges
        if version == 2:
            # (target, dist_dm, speed<<24 | geom24, name)
            edge_dist_m = array("d", (v / 10.0 for v in word1))
            edge_speed_kmh = array("B", ((v >> 24) & 0xFF for v in word2))
            edge_geom_idx = array(
                _IDX_I32,
                ((v & 0x00FFFFFF) if (v & 0x00FFFFFF) != _NO_GEOM else -1 for v in word2),
            )
        else:
            # (target, speed<<24 | dist_dm24, geom_u32, name[, class_access])
            edge_dist_m = array("d", ((v & 0x00FFFFFF) / 10.0 for v in word1))
            edge_speed_kmh = array("B", ((v >> 24) & 0xFF for v in word1))
            # 0xFFFFFFFF is "no geometry"; anything else past the geometry
            # table can't be drawn either, so both map to -1.
            edge_geom_idx = array(_IDX_I32, (v if v < num_geoms else -1 for v in word2))
        del word1, word2
        for i, t in enumerate(edge_targets):
            if t >= num_nodes:
                raise ValueError(f"edge {i} targets node {t}, but the graph has {num_nodes} nodes")

        if version != 5:
            geom_offsets = _le_array(_IDX_U32, blob, pos, num_geoms + 1, "geometry offsets")
            pos += 4 * (num_geoms + 1)
            if pos + geom_bytes > len(blob):
                raise ValueError("truncated geometry blob")
            geoms = cls._decode_geoms(memoryview(blob)[pos : pos + geom_bytes], geom_offsets)
            pos += geom_bytes
        else:
            if geom_bytes != 0:
                raise ValueError("SZRG v5 header must declare geomBytes=0 (geometry lives in graph-geoms.bin)")
            geoms = []
            if geoms_blob is not None:
                try:
                    geoms = cls._parse_szgm(geoms_blob, num_geoms)
                except (ValueError, struct.error) as exc:
                    # Routing only needs nodes and edges; a bad companion costs
                    # polyline fidelity, not the route.
                    log.warning("ignoring unusable graph-geoms.bin: %s", exc)
                    geoms = []

        name_offsets = _le_array(_IDX_U32, blob, pos, num_names + 1, "name offsets")
        pos += 4 * (num_names + 1)
        if pos + names_bytes > len(blob):
            raise ValueError("truncated names blob")
        _check_offsets(name_offsets, names_bytes, "name")
        names_view = memoryview(blob)[pos : pos + names_bytes]
        pos += names_bytes
        names = [
            bytes(names_view[name_offsets[i] : name_offsets[i + 1]]).decode("utf-8", "replace")
            for i in range(num_names)
        ]

        return cls(
            num_nodes=num_nodes,
            num_edges=num_edges,
            lat=lat,
            lon=lon,
            adj_offsets=adj_offsets,
            edge_targets=edge_targets,
            edge_dist_m=edge_dist_m,
            edge_speed_kmh=edge_speed_kmh,
            edge_geom_idx=edge_geom_idx,
            edge_name_idx=edge_name_idx,
            names=names,
            geoms=geoms,
            max_speed_kmh=float(max(edge_speed_kmh, default=0) or _SPEED_CEILING_KMH),
        )

    @classmethod
    def _decode_geoms(cls, geom_view, geom_offsets: array) -> list[array]:
        """Decode every polyline in a geometry blob.

        Each polyline is flattened to a typed ``lat, lon, lat, lon …`` array
        for the same reason as the node arrays: a list of (lat, lon) tuples
        boxes three objects per vertex.
        """
        _check_offsets(geom_offsets, len(geom_view), "geometry")
        return [
            array(
                "d",
                (v for pt in cls._decode_geom(geom_view, geom_offsets[i], geom_offsets[i + 1]) for v in pt),
            )
            for i in range(len(geom_offsets) - 1)
        ]

    @classmethod
    def _parse_szgm(cls, blob, expected_geoms: int) -> list[array]:
        """SZGM v1 companion: magic, version, numGeoms, geomBytes, offsets, blob."""
        if len(blob) < 16:
            raise ValueError(f"graph-geoms.bin too small ({len(blob)} bytes)")
        magic, version, num_geoms, geom_bytes = struct.unpack_from("<4s3I", blob, 0)
        if magic != b"SZGM":
            raise ValueError(f"graph-geoms.bin has bad magic {magic!r}")
        if version != 1:
            raise ValueError(f"graph-geoms.bin version {version} is not supported")
        if num_geoms != expected_geoms:
            raise ValueError(f"graph-geoms.bin has {num_geoms} geometries; graph.bin expects {expected_geoms}")
        offsets = _le_array(_IDX_U32, blob, 16, num_geoms + 1, "SZGM geometry offsets")
        base = 16 + 4 * (num_geoms + 1)
        if base + geom_bytes > len(blob):
            raise ValueError("truncated SZGM geometry blob")
        return cls._decode_geoms(memoryview(blob)[base : base + geom_bytes], offsets)

    @staticmethod
    def _decode_geom(blob, start: int, end: int) -> list[tuple[float, float]]:
        if end <= start:
            return []
        if end - start < 8:
            raise ValueError("truncated geometry header")
        # Bound the varint reader to this polyline so a malformed one fails
        # instead of running on into the next polyline's bytes.
        blob = memoryview(blob)[:end]
        lon0_e7, lat0_e7 = struct.unpack_from("<ii", blob, start)
        pos = start + 8
        pts: list[tuple[float, float]] = [(lat0_e7 / 1e7, lon0_e7 / 1e7)]
        lat_e7 = lat0_e7
        lon_e7 = lon0_e7
        while pos < end:
            raw_dlon, pos = _decode_varint(blob, pos)
            raw_dlat, pos = _decode_varint(blob, pos)
            lon_e7 += _zigzag_decode(raw_dlon)
            lat_e7 += _zigzag_decode(raw_dlat)
            pts.append((lat_e7 / 1e7, lon_e7 / 1e7))
        return pts

    def name(self, idx: int) -> str:
        if idx <= 0 or idx >= len(self.names) + 1:
            return ""
        # ``names`` is 0-indexed but idx==0 is the unnamed sentinel in the on-disk
        # name offset table — the JS reader returns "" for 0 and we match that.
        if idx >= len(self.names):
            return ""
        return self.names[idx]

    def _ensure_grid(self) -> None:
        """Bucket every node into a uniform lat/lon grid, once, lazily.

        Cell size targets a few dozen nodes per cell so a nearest_node query
        touches a handful of buckets instead of scanning the whole node table
        (city/country graphs run to millions of nodes; plan_route calls
        nearest_node twice per request).
        """
        if self._grid is not None:
            return
        with self._grid_lock:
            if self._grid is not None:
                return
            lats = self.lat
            lons = self.lon
            n = self.num_nodes
            if n:
                lat_span = max(lats) - min(lats)
                lon_span = max(lons) - min(lons)
                # ~16 nodes per cell on average; clamp so degenerate extents
                # (single street, one node) still produce a sane cell size.
                cell = math.sqrt(max(lat_span * lon_span, 1e-12) / max(n / 16.0, 1.0))
                cell = min(max(cell, 1e-4), 1.0)
            else:
                cell = 1.0
            grid: dict[tuple[int, int], array] = {}
            for i in range(n):
                key = (int(math.floor(lats[i] / cell)), int(math.floor(lons[i] / cell)))
                bucket = grid.get(key)
                if bucket is None:
                    bucket = array(_IDX_U32)
                    grid[key] = bucket
                bucket.append(i)
            self._grid_cell_deg = cell
            if grid:
                self._grid_bbox = (
                    min(k[0] for k in grid),
                    max(k[0] for k in grid),
                    min(k[1] for k in grid),
                    max(k[1] for k in grid),
                )
            self._grid = grid

    def has_edge_segment_within(self, meters: float, lat: float, lon: float) -> bool:
        """True when some edge's straight segment passes within ``meters``.

        Mirrors ``SZRGGraph.hasEdgeSegment`` in the Swift reader:
        equirectangular projection around the query point, longitude wrapped
        across the antimeridian, edges whose endpoints both lie far north or
        south of the point skipped cheaply.
        """
        if not (math.isfinite(lat) and math.isfinite(lon)) or self.num_nodes == 0:
            return False
        m_lat = 111_195.0
        m_lon = m_lat * math.cos(math.radians(lat))
        limit2 = meters * meters
        window = meters / m_lat * 1.5 + 1
        lats, lons = self.lat, self.lon
        offsets, targets = self.adj_offsets, self.edge_targets
        n = self.num_nodes

        def project(i: int) -> tuple[float, float]:
            dlon = lons[i] - lon
            if dlon > 180:
                dlon -= 360
            elif dlon < -180:
                dlon += 360
            return (lats[i] - lat) * m_lat, dlon * m_lon

        for src in range(n):
            start, end = offsets[src], offsets[src + 1]
            if start >= end:
                continue
            lat_a = lats[src]
            for e in range(start, end):
                dst = targets[e]
                if dst >= n:
                    continue
                lat_b = lats[dst]
                if min(lat_a, lat_b) > lat + window or max(lat_a, lat_b) < lat - window:
                    continue
                ax, ay = project(src)
                bx, by = project(dst)
                dx, dy = bx - ax, by - ay
                len2 = dx * dx + dy * dy
                t = 0.0 if len2 <= 0 else min(1.0, max(0.0, -(ax * dx + ay * dy) / len2))
                px, py = ax + t * dx, ay + t * dy
                if px * px + py * py <= limit2:
                    return True
        return False

    def nearest_node(self, lat: float, lon: float) -> int:
        """Closest node to (lat, lon), wrapping across the antimeridian.

        Near ±180° the closest road can sit on the other side of the date
        line (179.9995 vs -179.999 is ~100 m), which the grid, keyed on raw
        longitude, never visits; also search from the wrapped longitude and
        keep the nearer hit.
        """
        best = self._nearest_node_grid(lat, lon)
        if best < 0 or abs(lon) < 170.0:
            return best
        other = self._nearest_node_grid(lat, lon - 360.0 if lon > 0 else lon + 360.0)
        if other >= 0 and other != best and (
            haversine_m(lat, lon, self.lat[other], self.lon[other])
            < haversine_m(lat, lon, self.lat[best], self.lon[best])
        ):
            return other
        return best

    def _nearest_node_grid(self, lat: float, lon: float) -> int:
        """Closest node by equirectangular squared distance via a grid index.

        Same argmin as the old full scan (the cos(lat) correction is hoisted
        out once), but only nodes in expanding rings of grid cells around the
        query are examined; rings stop as soon as their minimum possible
        distance exceeds the best hit.
        """
        if self.num_nodes == 0:
            return -1
        self._ensure_grid()
        grid = self._grid
        assert grid is not None
        cell = self._grid_cell_deg
        cos_lat = math.cos(math.radians(lat))
        lats = self.lat
        lons = self.lon

        best_i = -1
        best_d = math.inf
        ci = int(math.floor(lat / cell))
        cj = int(math.floor(lon / cell))
        # Ring r can only contain points at least (r-1)*cell degrees away in
        # lat or lon; in the scaled metric that is (r-1)*cell*cos_lat, so once
        # that bound exceeds best_d no further ring can win. Rings are clipped
        # to the populated bounding box so far-away queries terminate.
        min_ci, max_ci, min_cj, max_cj = self._grid_bbox
        max_ring = max(abs(ci - min_ci), abs(ci - max_ci), abs(cj - min_cj), abs(cj - max_cj))
        bound_scale = cell * max(cos_lat, 1e-6)
        for r in range(max_ring + 1):
            if best_i >= 0:
                lb = (r - 1) * bound_scale
                if lb > 0 and lb * lb > best_d:
                    break
            lo_i, hi_i = ci - r, ci + r
            lo_j, hi_j = cj - r, cj + r
            for gi in range(max(lo_i, min_ci), min(hi_i, max_ci) + 1):
                on_i_edge = gi == lo_i or gi == hi_i
                for gj in range(max(lo_j, min_cj), min(hi_j, max_cj) + 1):
                    if not on_i_edge and gj != lo_j and gj != hi_j:
                        continue  # interior cell, visited in an earlier ring
                    bucket = grid.get((gi, gj))
                    if bucket is None:
                        continue
                    for i in bucket:
                        dlat = lats[i] - lat
                        dlon = (lons[i] - lon) * cos_lat
                        d = dlat * dlat + dlon * dlon
                        if d < best_d:
                            best_d = d
                            best_i = i
        return best_i


@dataclass
class RoadSegment:
    """A run of consecutive edges sharing a single street name."""

    name: str
    distance_m: float
    duration_s: float

    def to_dict(self) -> dict:
        return {
            "name": self.name or "(unnamed road)",
            "distance_m": round(self.distance_m, 1),
            "duration_s": round(self.duration_s, 1),
        }


@dataclass
class Route:
    origin: tuple[float, float]
    destination: tuple[float, float]
    origin_node: int
    destination_node: int
    distance_m: float
    duration_s: float
    roads: list[RoadSegment]
    polyline: list[tuple[float, float]]  # (lat, lon) vertices

    def to_dict(self, *, include_polyline: bool = True) -> dict:
        d = {
            "origin": {"lat": self.origin[0], "lon": self.origin[1]},
            "destination": {"lat": self.destination[0], "lon": self.destination[1]},
            "origin_node": self.origin_node,
            "destination_node": self.destination_node,
            "distance_m": round(self.distance_m, 1),
            "distance_km": round(self.distance_m / 1000.0, 3),
            "duration_s": round(self.duration_s, 1),
            "duration_min": round(self.duration_s / 60.0, 1),
            "roads": [r.to_dict() for r in self.roads],
            "turn_by_turn": [
                f"{r.name or '(unnamed road)'} for {r.distance_m / 1000:.2f} km"
                f" (~{r.duration_s / 60:.1f} min)"
                for r in self.roads
            ],
        }
        if include_polyline:
            d["polyline"] = [[round(lat, 7), round(lon, 7)] for lat, lon in self.polyline]
        return d


def astar(graph: Graph, origin: int, goal: int) -> Route | None:
    """Shortest travel-time path using A* with a haversine / max-edge-speed heuristic.

    Raises ``ValueError`` ("corrupt routing graph …") when the graph's
    adjacency or edge targets point outside its own arrays.
    """
    num_nodes = graph.num_nodes
    num_edges = len(graph.edge_targets)
    if not (0 <= origin < num_nodes and 0 <= goal < num_nodes):
        raise ValueError(f"node index out of range (origin={origin}, goal={goal}, nodes={num_nodes})")
    if len(graph.adj_offsets) != num_nodes + 1:
        raise ValueError(
            f"corrupt routing graph: {len(graph.adj_offsets)} adjacency offsets for {num_nodes} nodes"
        )
    if origin == goal:
        return Route(
            origin=(graph.lat[origin], graph.lon[origin]),
            destination=(graph.lat[goal], graph.lon[goal]),
            origin_node=origin,
            destination_node=goal,
            distance_m=0.0,
            duration_s=0.0,
            roads=[],
            polyline=[(graph.lat[origin], graph.lon[origin])],
        )

    goal_lat = graph.lat[goal]
    goal_lon = graph.lon[goal]
    # Admissible ceiling: no edge in this graph is faster than max_speed_kmh.
    speed_ceiling_mps = graph.max_speed_kmh / 3.6

    def h(node: int) -> float:
        return haversine_m(graph.lat[node], graph.lon[node], goal_lat, goal_lon) / speed_ceiling_mps

    came_from: dict[int, tuple[int, int]] = {}  # node -> (prev, edge_idx)
    g_score: dict[int, float] = {origin: 0.0}
    open_heap: list[tuple[float, int, int, float]] = []
    heapq.heappush(open_heap, (h(origin), 0, origin, 0.0))
    counter = 1

    adj = graph.adj_offsets
    targets = graph.edge_targets
    dists = graph.edge_dist_m
    speeds = graph.edge_speed_kmh

    while open_heap:
        _, _, current, cur_g = heapq.heappop(open_heap)
        if cur_g > g_score.get(current, math.inf):
            continue  # stale entry — a better path to ``current`` was pushed later.
        if current == goal:
            return _reconstruct_route(graph, origin, goal, came_from)
        start, end = adj[current], adj[current + 1]
        if start > end or end > num_edges:
            # Graph.parse validates this table; a Graph assembled any other
            # way must still fail as a corrupt graph, not an IndexError.
            raise ValueError(f"corrupt routing graph: adjacency of node {current} is [{start}, {end})")
        for e in range(start, end):
            speed = speeds[e] or 1  # guard — never divide by zero.
            cost = dists[e] * 3.6 / speed
            neigh = targets[e]
            if neigh >= num_nodes:
                raise ValueError(f"corrupt routing graph: edge {e} targets missing node {neigh}")
            tentative = cur_g + cost
            if tentative < g_score.get(neigh, math.inf):
                g_score[neigh] = tentative
                came_from[neigh] = (current, e)
                heapq.heappush(open_heap, (tentative + h(neigh), counter, neigh, tentative))
                counter += 1
    return None


def _reconstruct_route(
    graph: Graph,
    origin: int,
    goal: int,
    came_from: dict[int, tuple[int, int]],
) -> Route:
    # Walk back: collect (prev_node, edge_idx, this_node) in reverse.
    rev: list[tuple[int, int, int]] = []
    node = goal
    while node != origin:
        prev, edge = came_from[node]
        rev.append((prev, edge, node))
        node = prev
    rev.reverse()

    polyline: list[tuple[float, float]] = [(graph.lat[origin], graph.lon[origin])]
    roads: list[RoadSegment] = []
    total_m = 0.0
    total_s = 0.0

    for prev, edge, this in rev:
        dist_m = graph.edge_dist_m[edge]
        speed = graph.edge_speed_kmh[edge] or 1
        dur_s = dist_m * 3.6 / speed
        total_m += dist_m
        total_s += dur_s

        gi = graph.edge_geom_idx[edge]
        if gi >= 0 and gi < len(graph.geoms) and graph.geoms[gi]:
            pts = graph.geoms[gi]  # flat lat, lon, lat, lon ...
            n_pts = len(pts) // 2
            prev_pt = (graph.lat[prev], graph.lon[prev])
            # Polylines are stored in forward-edge direction; reverse if this edge
            # goes the other way (endpoint test on the first/last point).
            if _dist2((pts[0], pts[1]), prev_pt) > _dist2((pts[-2], pts[-1]), prev_pt):
                order = range(n_pts - 2, -1, -1)
            else:
                order = range(1, n_pts)
            # Both ranges drop the vertex that duplicates the run so far, matching
            # the old ``pts[1:]`` / ``list(reversed(pts))[1:]``; a 1-point polyline
            # yields an empty range either way.
            polyline.extend((pts[2 * k], pts[2 * k + 1]) for k in order)
        else:
            polyline.append((graph.lat[this], graph.lon[this]))

        name = graph.name(graph.edge_name_idx[edge])
        if roads and roads[-1].name == name:
            roads[-1].distance_m += dist_m
            roads[-1].duration_s += dur_s
        else:
            roads.append(RoadSegment(name=name, distance_m=dist_m, duration_s=dur_s))

    return Route(
        origin=(graph.lat[origin], graph.lon[origin]),
        destination=(graph.lat[goal], graph.lon[goal]),
        origin_node=origin,
        destination_node=goal,
        distance_m=total_m,
        duration_s=total_s,
        roads=roads,
        polyline=polyline,
    )


def _dist2(a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


class RouterCache:
    """Lazily decodes and caches the Graph for each streetzim ZIM."""

    def __init__(self) -> None:
        self._graphs: dict[str, Graph] = {}
        # Graphs that failed to load. Without this, every route request —
        # and, with several maps loaded, every request that falls through to
        # this map — re-read (up to 4 GB, with a sha256), re-parsed and
        # failed again.
        self._failures: dict[str, ValueError] = {}
        self._lock = threading.Lock()

    def graph_for(self, zim: OpenZim) -> Graph:
        key = str(zim.path.resolve())
        with self._lock:
            g = self._graphs.get(key)
            if g is not None:
                return g
            failure = self._failures.get(key)
            if failure is not None:
                raise failure
        try:
            return self._load(zim, key)
        except ValueError as exc:
            with self._lock:
                self._failures[key] = exc
            raise

    def _load(self, zim: OpenZim, key: str) -> Graph:
        blob = _read_graph_bin(zim)
        geoms_blob = None
        if _szrg_version(blob) == 5:
            try:
                geoms_blob = _read_routing_blob(zim, GEOMS_PATH, GEOMS_CHUNK_MANIFEST)
            except ValueError as exc:
                log.warning("%s: ignoring unreadable route geometry companion: %s", zim.path.name, exc)
        try:
            g = Graph.parse(blob, geoms_blob)
        except (struct.error, IndexError, ValueError) as exc:
            raise ValueError(f"corrupt routing graph in {zim.path.name}: {exc}") from exc
        del blob, geoms_blob
        with self._lock:
            g = self._graphs.setdefault(key, g)
        log.info("loaded routing graph from %s: %d nodes, %d edges", zim.path.name, g.num_nodes, g.num_edges)
        return g


def _szrg_version(blob) -> int:
    return struct.unpack_from("<I", blob, 4)[0] if len(blob) >= 8 else 0


def _read_entry(zim: OpenZim, path: str) -> bytes | None:
    """Bytes of entry ``path`` (following a redirect), or None if absent."""
    with zim.lock:
        try:
            entry = zim.archive.get_entry_by_path(path)
        except KeyError:
            return None
        if getattr(entry, "is_redirect", False):
            entry = entry.get_redirect_entry()
        return bytes(entry.get_item().content)


def reassemble_chunked(manifest_bytes, loader) -> bytearray:
    """Concatenate a chunked routing blob, verifying it like the Swift reader
    (``SZRGChunked.reassembleChunked``) does.

    The manifest is ``{"schema": 1, "total_bytes": N, "sha256": "…" (optional),
    "chunks": [{"path": "graph-chunk-0000.bin", "bytes": n}, …]}``.
    ``loader(path)`` returns a chunk's bytes, or None if it is missing. Torn or
    mismatched uploads raise ``ValueError`` rather than yield a corrupt graph.
    """
    try:
        m = json.loads(bytes(manifest_bytes).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"chunk manifest is not valid JSON: {exc}") from exc
    if not isinstance(m, dict):
        raise ValueError("chunk manifest is not a JSON object")
    if m.get("schema") != 1:
        raise ValueError(f"unsupported chunk manifest schema {m.get('schema')!r}")
    total = m.get("total_bytes")
    chunks = m.get("chunks")
    if not _is_count(total) or total > MAX_TOTAL_BYTES:
        raise ValueError(f"chunk manifest total_bytes {total!r} outside [0, {MAX_TOTAL_BYTES}]")
    if not isinstance(chunks, list) or len(chunks) > MAX_CHUNKS:
        raise ValueError(f"chunk manifest must list at most {MAX_CHUNKS} chunks")
    declared = 0
    for ch in chunks:
        if not isinstance(ch, dict) or not isinstance(ch.get("path"), str):
            raise ValueError(f"malformed chunk entry {ch!r}")
        if not _is_count(ch.get("bytes")) or ch["bytes"] > MAX_CHUNK_BYTES:
            raise ValueError(f"chunk {ch['path']} bytes {ch.get('bytes')!r} outside [0, {MAX_CHUNK_BYTES}]")
        declared += ch["bytes"]
    # Checked before any chunk is read, so a manifest that lies about its
    # total can't make us buffer gigabytes first.
    if declared != total:
        raise ValueError(f"chunk sizes sum to {declared} bytes but total_bytes is {total}")
    out = bytearray()
    for ch in chunks:
        data = loader(ch["path"])
        if data is None:
            raise ValueError(f"chunk {ch['path']} is missing from the ZIM")
        if len(data) != ch["bytes"]:
            raise ValueError(f"chunk {ch['path']} is {len(data)} bytes; the manifest says {ch['bytes']}")
        out += data
    expected_sha = m.get("sha256")
    if expected_sha is not None:
        got = hashlib.sha256(out).hexdigest()
        if not isinstance(expected_sha, str) or got != expected_sha.lower():
            raise ValueError(f"reassembled graph sha256 mismatch: manifest={expected_sha} got={got}")
    return out


def _is_count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _read_routing_blob(zim: OpenZim, primary: str, manifest_path: str):
    """The single-entry blob if present, else the reassembled chunked one, else None."""
    blob = _read_entry(zim, primary)
    if blob is not None:
        return blob
    manifest = _read_entry(zim, manifest_path)
    if manifest is None:
        return None
    # Chunk paths are relative to the manifest's own directory.
    directory = manifest_path.rsplit("/", 1)[0] + "/" if "/" in manifest_path else ""
    return reassemble_chunked(manifest, lambda name: _read_entry(zim, directory + name))


def _read_graph_bin(zim: OpenZim):
    try:
        blob = _read_routing_blob(zim, GRAPH_PATH, GRAPH_CHUNK_MANIFEST)
    except ValueError as exc:
        raise ValueError(f"corrupt routing graph in {zim.path.name}: {exc}") from exc
    if blob is None:
        # ValueError is what the rest of this module raises for unusable graph
        # data (see graph_for's "corrupt routing graph").
        raise ValueError(
            f"no route data in {zim.path.name}: neither routing-data/graph.bin nor"
            " routing-data/graph-chunk-manifest.json is present (a graph.json-only or"
            " spatial-only streetzim is not routable here — rebuild it with SZRG routing data)"
        )
    return blob


def snap(
    graph: Graph, endpoint: str, lat: float, lon: float, zim_name: str = "",
    max_snap_m: float = MAX_SNAP_M,
) -> int:
    """Nearest graph node to (lat, lon).

    Raises :class:`OutsideCoverageError` when that node is more than
    ``MAX_SNAP_M`` away (or the graph has no nodes): the point is outside the
    area the graph covers, and routing from the edge of the map would invent
    a route the user can't drive.
    """
    node = graph.nearest_node(lat, lon)
    if node < 0:
        raise OutsideCoverageError(endpoint, lat, lon, math.inf, zim_name)
    snap_m = haversine_m(lat, lon, graph.lat[node], graph.lon[node])
    # Nodes are junctions only: on a long rural road the nearest junction can
    # be far while the road passes right by. Before refusing, accept a point
    # within the tolerance of some edge's straight segment (tolerant pass
    # only — it is an O(edges) scan, on this failure path alone).
    if snap_m > max_snap_m and not (
        max_snap_m >= MAX_SNAP_M and graph.has_edge_segment_within(max_snap_m, lat, lon)
    ):
        raise OutsideCoverageError(endpoint, lat, lon, snap_m, zim_name)
    return node


def plan_route(
    zim: OpenZim | None,
    graph: Graph,
    origin_lat: float,
    origin_lon: float,
    dest_lat: float,
    dest_lon: float,
    max_snap_m: float = MAX_SNAP_M,
) -> Route | None:
    """Route between two points on ``graph``.

    Raises :class:`OutsideCoverageError` when either endpoint is further than
    ``MAX_SNAP_M`` from every road in the graph. Returns None when both are
    covered but no road path joins them.
    """
    zim_name = zim.path.name if zim is not None else ""
    origin = snap(graph, "origin", origin_lat, origin_lon, zim_name, max_snap_m)
    goal = snap(graph, "destination", dest_lat, dest_lon, zim_name, max_snap_m)
    route = astar(graph, origin, goal)
    if route is None:
        return None
    # Swap in the user's actual request coords so the response reflects them.
    route.origin = (origin_lat, origin_lon)
    route.destination = (dest_lat, dest_lon)
    return route


__all__ = [
    "Graph",
    "MAX_SNAP_M",
    "STRICT_SNAP_M",
    "OutsideCoverageError",
    "Route",
    "RoadSegment",
    "RouterCache",
    "astar",
    "haversine_m",
    "plan_route",
    "reassemble_chunked",
    "snap",
]


# -- helpers exposed for tests ------------------------------------------------

def encode_graph_v2(
    *,
    nodes: Sequence[tuple[float, float]],
    edges: Sequence[tuple[int, int, float, int, int]],
    names: Sequence[str],
    geoms: Sequence[Sequence[tuple[float, float]]] = (),
) -> bytes:
    """Produce a minimal SZRG v2 blob for tests.

    ``edges`` items are (src, dst, dist_m, speed_kmh, name_idx) — geometry indexing
    is not supported here; edges written by this helper always carry the ``no-geom``
    sentinel. ``names`` must have ``""`` at index 0.
    """
    if names and names[0] != "":
        raise ValueError("names[0] must be '' (unnamed sentinel)")

    num_nodes = len(nodes)
    num_edges = len(edges)
    num_geoms = len(geoms)
    num_names = len(names)

    # Build CSR adjacency.
    bucket: list[list[tuple[int, int, int, int]]] = [[] for _ in range(num_nodes)]
    for src, dst, dist_m, speed_kmh, name_idx in edges:
        bucket[src].append((dst, int(round(dist_m * 10)), speed_kmh, name_idx))
    adj_offsets = [0]
    flat_edges: list[tuple[int, int, int, int]] = []
    for b in bucket:
        flat_edges.extend(b)
        adj_offsets.append(len(flat_edges))

    # Geom blob.
    geom_offsets = [0]
    geom_parts: list[bytes] = []
    for g in geoms:
        if not g:
            geom_offsets.append(geom_offsets[-1])
            continue
        lat0, lon0 = g[0]
        buf = bytearray(struct.pack("<ii", int(round(lon0 * 1e7)), int(round(lat0 * 1e7))))
        prev_lat_e7 = int(round(lat0 * 1e7))
        prev_lon_e7 = int(round(lon0 * 1e7))
        for lat, lon in g[1:]:
            lat_e7 = int(round(lat * 1e7))
            lon_e7 = int(round(lon * 1e7))
            buf.extend(_varint(_zigzag_encode(lon_e7 - prev_lon_e7)))
            buf.extend(_varint(_zigzag_encode(lat_e7 - prev_lat_e7)))
            prev_lat_e7 = lat_e7
            prev_lon_e7 = lon_e7
        geom_parts.append(bytes(buf))
        geom_offsets.append(geom_offsets[-1] + len(buf))
    geom_blob = b"".join(geom_parts)
    # Pad to multiple of 4.
    pad = (-len(geom_blob)) & 3
    geom_blob += b"\x00" * pad
    geom_bytes = len(geom_blob)

    # Names blob.
    name_offsets = [0]
    name_parts: list[bytes] = []
    for s in names:
        enc = s.encode("utf-8")
        name_parts.append(enc)
        name_offsets.append(name_offsets[-1] + len(enc))
    names_blob = b"".join(name_parts)
    names_bytes = len(names_blob)

    out = bytearray()
    out.extend(struct.pack("<4s7I", b"SZRG", 2, num_nodes, num_edges, num_geoms, geom_bytes, num_names, names_bytes))
    for lat, lon in nodes:
        out.extend(struct.pack("<ii", int(round(lat * 1e7)), int(round(lon * 1e7))))
    out.extend(struct.pack(f"<{num_nodes + 1}I", *adj_offsets))
    for dst, dist_dm, speed_kmh, name_idx in flat_edges:
        speed_geom = ((speed_kmh & 0xFF) << 24) | _NO_GEOM
        out.extend(struct.pack("<IIII", dst, dist_dm, speed_geom, name_idx))
    out.extend(struct.pack(f"<{num_geoms + 1}I", *geom_offsets))
    out.extend(geom_blob)
    out.extend(struct.pack(f"<{num_names + 1}I", *name_offsets))
    out.extend(names_blob)
    return bytes(out)


def _zigzag_encode(n: int) -> int:
    return (n << 1) ^ (n >> 31) if n >= 0 else (n << 1) ^ (n >> 63)


def _varint(n: int) -> bytes:
    if n < 0:
        raise ValueError("varint expects non-negative")
    buf = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            buf.append(b | 0x80)
        else:
            buf.append(b)
            return bytes(buf)
