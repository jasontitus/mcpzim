"""StreetZim routing: parse SZRG binary graphs and run A* shortest paths.

The binary layout mirrors streetzim's ``routing-data/graph.bin`` as produced by
``create_osm_zim.py`` (and the Swift reader in ``swift/MCPZimKit/SZRGGraph.swift``):

* v2 — edge = (target, dist_dm, speed<<24 | geom24, name), geometry inline.
* v3 — edge = (target, speed<<24 | dist_dm24, geom_u32, name), geometry inline.
* v4 — v3 plus a trailing ``class_access`` u32 per edge (road class, access
  bits; see below).
* v5 — v4 edges, but the geometry tables move to a companion
  ``routing-data/graph-geoms.bin`` (SZGM v1). Without it, route polylines fall
  back to node coordinates.

Very large builds split ``graph.bin`` (and the SZGM companion) into byte-range
chunks listed by ``routing-data/graph-chunk-manifest.json``; see
:func:`reassemble_chunked`. Country-sized streetzims ship the spatial cell
layout instead (SZCI v3 index + SZRC v2 cells, with turn restrictions); that
lives in :mod:`mcpzim.spatial` and is chosen by :class:`RouterCache`.

Search semantics follow streetzim's reference router
(``streetzim/routing/astar.py``, ``spatial_astar.py``) and its viewer, and are
checked against them by ``tests/test_streetzim_parity.py``:

* an edge with speed 0 (a walk/bike record against a one-way) or one closed to
  motor vehicles (``class_access`` bit 9, or road class 16..20: path,
  footway, cycleway, pedestrian, steps) is never driven;
* edge cost is ``dist_m / (speed_kmh / 3.6)``; the heuristic is haversine
  over 100 km/h, the fastest speed streetzim's builder assigns (raised, never
  lowered, for a graph that claims faster edges);
* endpoints snap like the viewer (:meth:`Graph.snap_node`): planar distance
  with longitude scaled by cos(lat), only vertices a car can leave, and among
  the nearest few the first that reaches the road network.
"""

from __future__ import annotations

import bisect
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
# Fastest speed a route assumes on any edge (same as the Swift router):
# anything above real motorway limits is a tagging error, and one such edge
# must not weaken the A* heuristic for every route.
MAX_ROUTE_SPEED_KMH = 140
# The A* heuristic divides the straight-line distance by this speed:
# streetzim's fastest SPEED (motorway, 100 km/h; streetzim/routing/build.py),
# as in its reference router and viewer. A graph with faster edges raises it
# (up to MAX_ROUTE_SPEED_KMH) so the heuristic stays admissible.
HEURISTIC_SPEED_KMH = 100.0

# class_access (v4/v5 and spatial cells; streetzim docs/formats.md):
# bits 0..4 road class ordinal, bit 9 no motor vehicles, bit 11 the stored
# geometry runs against the edge. Classes 16..20 (path, footway, cycleway,
# pedestrian, steps) are never drivable either: graphs built before bit 9
# existed carry them at walking speed.
NO_MOTOR_BIT = 0x200
REVERSED_GEOM_BIT = 0x800
NO_MOTOR_ORD_MIN, NO_MOTOR_ORD_MAX = 16, 20
# Graph.edge_flags bits (one byte per edge, derived from class_access).
EDGE_NO_MOTOR = 0x01
EDGE_REVERSED_GEOM = 0x02

# Snap rules (streetzim routing-worker.js SNAP_*, spatial.SpatialGraph
# .nearest_node): keep the SNAP_CANDIDATES nearest car-ok vertices and take
# the first from which a bounded forward search reaches SNAP_MIN_REACH
# nodes, at most SNAP_MAX_EXTRA_M further than the nearest; failing that the
# SNAP_CANDIDATES_WIDE nearest within SNAP_WIDE_EXTRA_M; failing that the
# nearest. Distances are in e7 degrees (1 m ~ 90 units).
SNAP_CANDIDATES = 6
SNAP_CANDIDATES_WIDE = 48
SNAP_WIDE_EXTRA_M = 150
SNAP_MIN_REACH = 32
SNAP_MAX_EXTRA_M = 1000
_E7_PER_M = 90

GRAPH_PATH = "routing-data/graph.bin"
GRAPH_CHUNK_MANIFEST = "routing-data/graph-chunk-manifest.json"
GEOMS_PATH = "routing-data/graph-geoms.bin"
GEOMS_CHUNK_MANIFEST = "routing-data/graph-geoms-chunk-manifest.json"
CELLS_INDEX_PATH = "routing-data/graph-cells-index.bin"

# Same hard caps as SZRGChunked.swift: a hostile manifest must not be able to
# drive an allocation before any payload has been read.
MAX_CHUNKS = 256
MAX_CHUNK_BYTES = 2 * 1024 * 1024 * 1024
MAX_TOTAL_BYTES = 4 * 1024 * 1024 * 1024


def is_no_motor(class_access: int) -> bool:
    """Whether an edge with this ``class_access`` word is closed to cars."""
    if class_access & NO_MOTOR_BIT:
        return True
    return NO_MOTOR_ORD_MIN <= (class_access & 0x1F) <= NO_MOTOR_ORD_MAX


def e7(deg: float) -> int:
    """Degrees as the formats' e7 integer, rounded like JavaScript's Math.round."""
    return int(math.floor(deg * 1e7 + 0.5))


def wrap_lon(lon: float) -> float:
    """A longitude continued past ±180° (geometry blobs do that) back into range."""
    if lon > 180.0:
        return lon - 360.0
    if lon < -180.0:
        return lon + 360.0
    return lon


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
    """Great-circle distance in metres.

    Written exactly as streetzim's reference router and viewer write it (the
    atan2 form, the same order of operations), so A* sees bit-identical
    heuristic values and breaks ties the same way.
    """
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return EARTH_R_M * 2.0 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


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
    # Fastest drivable edge in the graph; the A* heuristic divides by at least
    # this, so it stays >= every edge speed (speeds decode from a full byte).
    max_speed_kmh: float = _SPEED_CEILING_KMH
    # One byte per edge, EDGE_* bits derived from v4/v5 class_access (all
    # zero for v2/v3, which carry no class_access word).
    edge_flags: array = field(default_factory=lambda: array("B"))
    has_class_access: bool = False
    # Lazily-built "a drivable edge ends here" bitmap for the destination
    # snap rule (one byte per node).
    _car_incoming: bytearray | None = field(default=None, repr=False, compare=False)
    # Lazily-built uniform grid over (lat, lon) for nearest_node; guarded by
    # _grid_lock because graphs are cached and shared across server threads.
    _grid: dict[tuple[int, int], array] | None = field(default=None, repr=False, compare=False)
    _grid_cell_deg: float = field(default=0.0, repr=False, compare=False)
    _grid_bbox: tuple[int, int, int, int] = field(default=(0, 0, 0, 0), repr=False, compare=False)
    _grid_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _lon_extent: tuple[float, float] | None = field(default=None, repr=False, compare=False)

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
        if stride == 5:
            edge_flags = array(
                "B",
                (
                    # is_no_motor, inlined: this runs once per edge at load.
                    (EDGE_NO_MOTOR if (ca & NO_MOTOR_BIT or NO_MOTOR_ORD_MIN <= (ca & 0x1F) <= NO_MOTOR_ORD_MAX) else 0)
                    | (EDGE_REVERSED_GEOM if ca & REVERSED_GEOM_BIT else 0)
                    for ca in edges[4::stride]
                ),
            )
        else:
            edge_flags = array("B", bytes(num_edges))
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
            max_speed_kmh=float(
                max(
                    (s for s, f in zip(edge_speed_kmh, edge_flags) if not f & EDGE_NO_MOTOR),
                    default=0,
                )
                or _SPEED_CEILING_KMH
            ),
            edge_flags=edge_flags,
            has_class_access=stride == 5,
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

    def nearest_node(self, lat: float, lon: float) -> int:
        """Closest node to (lat, lon), wrapping across the antimeridian.

        A plain nearest-vertex lookup (any vertex, footways included); routes
        snap with :meth:`snap_node`, which applies streetzim's rules.

        Near ±180° the closest road can sit on the other side of the date
        line (179.9995 vs -179.999 is ~100 m), which the grid, keyed on raw
        longitude, never visits; also search from the wrapped longitude and
        keep the nearer hit.
        """
        best = self._nearest_node_grid(lat, lon)
        if best < 0 or abs(lon) < 170.0 or not self._reaches_opposite_meridian(lon):
            return best
        other = self._nearest_node_grid(lat, lon - 360.0 if lon > 0 else lon + 360.0)
        if other >= 0 and other != best and (
            haversine_m(lat, lon, self.lat[other], self.lon[other])
            < haversine_m(lat, lon, self.lat[best], self.lon[best])
        ):
            return other
        return best

    def _reaches_opposite_meridian(self, lon: float) -> bool:
        """Whether the graph has nodes within 1° of the other side of ±180°.

        Maps that only approach the date line (New Zealand, Kamchatka) don't,
        and the wrapped search would walk thousands of empty grid rings.
        """
        if self._lon_extent is None:
            self._lon_extent = (min(self.lon), max(self.lon)) if len(self.lon) else (0.0, 0.0)
        lo, hi = self._lon_extent
        if not len(self.lon):
            return False
        return (lo < -179.0) if lon > 0 else (hi > 179.0)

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

    # -- snapping (streetzim's rules) -----------------------------------------

    def node_latlon(self, node: int) -> tuple[float, float]:
        return self.lat[node], self.lon[node]

    def _drivable(self, e: int) -> bool:
        return self.edge_speed_kmh[e] != 0 and not self.edge_flags[e] & EDGE_NO_MOTOR

    def _car_ok(self, node: int) -> tuple[bool, bool]:
        """(usable as a car snap target, edgeless) for ``node``.

        A vertex whose every real out-edge is closed to cars (a footway
        vertex beside the road) is not usable. One with no real out-edge at
        all — speed-0 records against a one-way don't count — is the end of
        a one-way: usable, and marked edgeless for the destination rule.
        """
        adj = self.adj_offsets
        real = 0
        for e in range(adj[node], adj[node + 1]):
            if self.edge_speed_kmh[e] == 0:
                continue
            real += 1
            if not self.edge_flags[e] & EDGE_NO_MOTOR:
                return True, False
        return real == 0, real == 0

    def _shortlist(self, lat_e7: int, lon_e7: int, width: int, bound: float) -> list[tuple[float, int, bool]]:
        """The ``width`` nearest car-ok vertices within ``bound`` (squared e7
        planar distance), ascending, as (dist, node, edgeless); ties keep scan
        order. Near ±180° the wrapped side of the graph is searched too."""
        cos_lat = max(0.05, math.cos(math.radians(lat_e7 / 1e7)))
        found = self._shortlist_grid(lat_e7, lon_e7, width, bound, cos_lat)
        lon = lon_e7 / 1e7
        if abs(lon) >= 170.0 and self._reaches_opposite_meridian(lon):
            shift = -3_600_000_000 if lon > 0 else 3_600_000_000
            other = self._shortlist_grid(lat_e7, lon_e7 + shift, width, bound, cos_lat)
            seen: set[int] = set()
            merged = []
            for item in sorted(found + other, key=lambda t: t[0]):
                if item[1] not in seen:
                    seen.add(item[1])
                    merged.append(item)
            found = merged[:width]
        return found

    def _shortlist_grid(
        self, lat_e7: int, lon_e7: int, width: int, bound: float, cos_lat: float
    ) -> list[tuple[float, int, bool]]:
        if self.num_nodes == 0:
            return []
        self._ensure_grid()
        grid = self._grid
        assert grid is not None
        cell = self._grid_cell_deg
        lats = self.lat
        lons = self.lon
        best_d: list[float] = []
        best: list[tuple[float, int, bool]] = []
        worst = bound
        ci = int(math.floor(lat_e7 / 1e7 / cell))
        cj = int(math.floor(lon_e7 / 1e7 / cell))
        min_ci, max_ci, min_cj, max_cj = self._grid_bbox
        max_ring = max(abs(ci - min_ci), abs(ci - max_ci), abs(cj - min_cj), abs(cj - max_cj))
        # Ring r holds only points at least (r - 1) cells away in latitude or
        # (cos-scaled) longitude, so it can't beat the width-th best once that
        # bound passes it.
        bound_scale = cell * 1e7 * cos_lat

        def consider(i: int) -> None:
            nonlocal worst
            dlat = round(lats[i] * 1e7) - lat_e7
            dlon = (round(lons[i] * 1e7) - lon_e7) * cos_lat
            d = dlat * dlat + dlon * dlon
            if d >= worst:
                return
            ok, edgeless = self._car_ok(i)
            if not ok:
                return
            # bisect_right: equal distances keep scan order.
            k = bisect.bisect_right(best_d, d)
            best_d.insert(k, d)
            best.insert(k, (d, i, edgeless))
            if len(best) > width:
                best_d.pop()
                best.pop()
            if len(best) == width:
                worst = best_d[-1]

        # A sparse graph (few usable vertices, wide extent) would walk
        # millions of empty rings before the shortlist fills: past this many
        # grid cells a plain scan of every node is cheaper.
        cell_budget = 4 * len(grid) + 1024
        examined = 0
        for r in range(max_ring + 1):
            lb = (r - 1) * bound_scale
            if lb > 0 and lb * lb > worst:
                return best
            lo_i, hi_i = ci - r, ci + r
            lo_j, hi_j = cj - r, cj + r
            for gi in range(max(lo_i, min_ci), min(hi_i, max_ci) + 1):
                if gi == lo_i or gi == hi_i:
                    cols = range(max(lo_j, min_cj), min(hi_j, max_cj) + 1)
                else:  # interior rows: only the ring's two side cells
                    cols = [gj for gj in ((lo_j, hi_j) if r else (lo_j,)) if min_cj <= gj <= max_cj]
                for gj in cols:
                    examined += 1
                    bucket = grid.get((gi, gj))
                    if bucket is not None:
                        for i in bucket:
                            consider(i)
            if examined > cell_budget:
                best_d.clear()
                best.clear()
                worst = bound
                for i in range(self.num_nodes):
                    consider(i)
                return best
        return best

    def _reaches_at_least(self, node: int, limit: int) -> bool:
        """Bounded forward search over drivable edges: True once ``limit``
        distinct nodes (``node`` included) are reachable."""
        adj = self.adj_offsets
        targets = self.edge_targets
        seen = {node}
        queue = [node]
        head = 0
        while head < len(queue):
            if len(seen) >= limit:
                return True
            cur = queue[head]
            head += 1
            for e in range(adj[cur], adj[cur + 1]):
                if not self._drivable(e):
                    continue
                t = targets[e]
                if t not in seen and t < self.num_nodes:
                    seen.add(t)
                    queue.append(t)
                    if len(seen) >= limit:
                        return True
        return len(seen) >= limit

    def _has_drivable_incoming(self, node: int) -> bool:
        """Some drivable edge ends at ``node``. (streetzim's spatial snapper
        only looks in the node's own cell; a monolithic graph has no cells, so
        every edge counts.)"""
        if self._car_incoming is None:
            with self._grid_lock:
                if self._car_incoming is None:
                    marks = bytearray(self.num_nodes)
                    n = self.num_nodes
                    for t, speed, fl in zip(self.edge_targets, self.edge_speed_kmh, self.edge_flags):
                        if speed and not fl & EDGE_NO_MOTOR and t < n:
                            marks[t] = 1
                    self._car_incoming = marks
        return bool(self._car_incoming[node])

    def snap_node(self, lat: float, lon: float, mode: str = "origin") -> int:
        """The vertex streetzim's viewer would route from (``mode="origin"``)
        or to (``mode="dest"``) for a tap at (lat, lon); -1 if the graph has
        no vertex a car can use."""
        return snap_with_rules(self, e7(lat), e7(lon), mode)


def snap_with_rules(graph, lat_e7: int, lon_e7: int, mode: str) -> int:
    """streetzim's snap (``SpatialGraph.nearest_node`` / routing-worker.js
    ``snapNearestNode``) over any graph offering ``_shortlist``,
    ``_reaches_at_least`` and a destination-incoming test.

    The nearest SNAP_CANDIDATES car-ok vertices first: the first from which
    a car reaches SNAP_MIN_REACH nodes wins, if it is at most
    SNAP_MAX_EXTRA_M further than the nearest (a pier or private-drive
    fragment beside the road loses to the road). With ``mode="dest"`` an
    edgeless vertex a drivable edge enters (the end of a one-way spur) is
    accepted too. Only when none of those qualifies, the SNAP_CANDIDATES_WIDE
    nearest within SNAP_WIDE_EXTRA_M (a big station's platform fragments);
    and failing that the nearest vertex.
    """
    for_dest = mode == "dest"
    fallback = -1
    prev: list[tuple[float, int, bool]] | None = None
    for width, extra_m in ((SNAP_CANDIDATES, SNAP_MAX_EXTRA_M), (SNAP_CANDIDATES_WIDE, SNAP_WIDE_EXTRA_M)):
        start = 0
        if prev is not None:
            # The wide pass: the first pass's candidates come first again (and
            # all failed), so start after them, scanning only inside the limit.
            lim = math.sqrt(prev[0][0]) + extra_m * _E7_PER_M
            if len(prev) < SNAP_CANDIDATES or math.sqrt(prev[-1][0]) > lim:
                break
            best = graph._shortlist(lat_e7, lon_e7, width, lim * lim * (1 + 1e-9) + 1)
            start = len(prev)
        else:
            best = graph._shortlist(lat_e7, lon_e7, width, math.inf)
        prev = best
        if not best:
            return -1
        if fallback < 0:
            fallback = best[0][1]
        limit_r = math.sqrt(best[0][0]) + extra_m * _E7_PER_M
        for dist, node, edgeless in best[start:]:
            if math.sqrt(dist) > limit_r:
                break
            if graph._reaches_at_least(node, SNAP_MIN_REACH):
                return node
            if for_dest and edgeless and graph._has_drivable_incoming(node):
                return node
    return fallback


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
    # Graph vertices the route passes, origin_node first (not serialised).
    node_sequence: list[int] = field(default_factory=list)
    # Where the endpoints snapped to: the coordinates of origin_node and
    # destination_node (origin / destination keep the request's points).
    snapped_origin: tuple[float, float] | None = None
    snapped_destination: tuple[float, float] | None = None
    # Whether the graph carried turn restrictions the search obeyed.
    turn_restrictions: bool = False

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
        if self.snapped_origin is not None:
            d["snapped_origin"] = {"lat": round(self.snapped_origin[0], 7), "lon": round(self.snapped_origin[1], 7)}
        if self.snapped_destination is not None:
            d["snapped_destination"] = {
                "lat": round(self.snapped_destination[0], 7),
                "lon": round(self.snapped_destination[1], 7),
            }
        d["turn_restrictions"] = self.turn_restrictions
        if include_polyline:
            d["polyline"] = [[round(lat, 7), round(lon, 7)] for lat, lon in self.polyline]
        return d


def heuristic_speed_mps(max_edge_speed_kmh: float) -> float:
    """The A* heuristic's speed: HEURISTIC_SPEED_KMH, raised to the graph's
    fastest (clamped) edge if that is faster, so it never over-estimates."""
    return max(HEURISTIC_SPEED_KMH, min(float(MAX_ROUTE_SPEED_KMH), max_edge_speed_kmh)) / 3.6


def astar(graph: Graph, origin: int, goal: int) -> Route | None:
    """Fastest car route between two vertices of a monolithic graph.

    A line-for-line port of streetzim's reference router
    (``streetzim/routing/astar.find_route``): closed set, ``(f, counter,
    node)`` heap entries, cost ``dist_m / (speed / 3.6)``, haversine
    heuristic over :func:`heuristic_speed_mps`; edges with speed 0 or closed
    to motor vehicles are skipped. Search state is sparse (dicts), so a short
    route on a million-node graph allocates nothing per node.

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
            node_sequence=[origin],
        )

    lats = graph.lat
    lons = graph.lon
    end_lat = lats[goal]
    end_lon = lons[goal]
    heur_mps = heuristic_speed_mps(graph.max_speed_kmh)
    adj = graph.adj_offsets
    targets = graph.edge_targets
    dists = graph.edge_dist_m
    speeds = graph.edge_speed_kmh
    flags = graph.edge_flags
    if len(flags) != num_edges:
        flags = bytes(num_edges)
    max_speed = MAX_ROUTE_SPEED_KMH

    inf = math.inf
    gscore: dict[int, float] = {origin: 0.0}
    came_from: dict[int, tuple[int, int]] = {}  # node -> (prev, edge_idx)
    closed: set[int] = set()
    h0 = haversine_m(lats[origin], lons[origin], end_lat, end_lon) / heur_mps
    counter = 0
    heap: list[tuple[float, int, int]] = [(h0, counter, origin)]
    heappush = heapq.heappush
    heappop = heapq.heappop
    _sin = math.sin
    _cos = math.cos
    _atan2 = math.atan2
    _sqrt = math.sqrt
    _radians = math.radians
    _cos_end_lat = math.cos(math.radians(end_lat))
    _r_earth_2 = EARTH_R_M * 2.0

    while heap:
        _, _, current = heappop(heap)
        if current == goal:
            break
        if current in closed:
            continue
        closed.add(current)
        current_g = gscore[current]
        start, end = adj[current], adj[current + 1]
        if start > end or end > num_edges:
            # Graph.parse validates this table; a Graph assembled any other
            # way must still fail as a corrupt graph, not an IndexError.
            raise ValueError(f"corrupt routing graph: adjacency of node {current} is [{start}, {end})")
        for e in range(start, end):
            target = targets[e]
            if target >= num_nodes:
                raise ValueError(f"corrupt routing graph: edge {e} targets missing node {target}")
            if target in closed:
                continue
            speed = speeds[e]
            if speed == 0 or flags[e] & EDGE_NO_MOTOR:
                continue
            cost = dists[e] / (min(speed, max_speed) / 3.6)
            new_g = current_g + cost
            if new_g < gscore.get(target, inf):
                gscore[target] = new_g
                came_from[target] = (current, e)
                t_lat = lats[target]
                # Inlined haversine, in the reference router's exact form.
                dlat = _radians(end_lat - t_lat)
                dlon = _radians(end_lon - lons[target])
                shd = _sin(dlat * 0.5)
                shdlon = _sin(dlon * 0.5)
                a = shd * shd + _cos(_radians(t_lat)) * _cos_end_lat * shdlon * shdlon
                h = _r_earth_2 * _atan2(_sqrt(a), _sqrt(1 - a)) / heur_mps
                counter += 1
                heappush(heap, (new_g + h, counter, target))

    if goal not in gscore:
        return None
    return _reconstruct_route(graph, origin, goal, came_from, gscore[goal])


def _reconstruct_route(
    graph: Graph,
    origin: int,
    goal: int,
    came_from: dict[int, tuple[int, int]],
    total_s: float,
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
    flags = graph.edge_flags if len(graph.edge_flags) == len(graph.edge_targets) else None

    for prev, edge, this in rev:
        dist_m = graph.edge_dist_m[edge]
        dur_s = dist_m / (min(MAX_ROUTE_SPEED_KMH, graph.edge_speed_kmh[edge]) / 3.6)
        total_m += dist_m

        gi = graph.edge_geom_idx[edge]
        if gi >= 0 and gi < len(graph.geoms) and graph.geoms[gi]:
            pts = graph.geoms[gi]  # flat lat, lon, lat, lon ...
            n_pts = len(pts) // 2
            if graph.has_class_access and flags is not None:
                # streetzim stores each direction's geometry in that direction
                # (interior points only); bit 11 marks the one exception.
                backwards = bool(flags[edge] & EDGE_REVERSED_GEOM)
                order = range(n_pts - 1, -1, -1) if backwards else range(n_pts)
            else:
                prev_pt = (graph.lat[prev], graph.lon[prev])
                # Older builds stored a polyline in forward-edge direction;
                # reverse it when this edge goes the other way (endpoint test).
                if _dist2((pts[0], pts[1]), prev_pt) > _dist2((pts[-2], pts[-1]), prev_pt):
                    order = range(n_pts - 1, -1, -1)
                else:
                    order = range(n_pts)
            polyline.extend((pts[2 * k], wrap_lon(pts[2 * k + 1])) for k in order)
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
        polyline=dedupe_polyline(polyline),
        node_sequence=[origin] + [this for _prev, _edge, this in rev],
    )


def dedupe_polyline(polyline: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Drop consecutive repeats (a geometry that also lists the edge's ends)."""
    out: list[tuple[float, float]] = []
    for pt in polyline:
        if not out or out[-1] != pt:
            out.append(pt)
    return out


def _dist2(a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


class RouterCache:
    """Lazily decodes and caches the routing graph for each streetzim ZIM.

    A ZIM with the spatial layout (``routing-data/graph-cells-index.bin``,
    what streetzim's production builds ship, and the only layout carrying
    turn restrictions) gets a :class:`mcpzim.spatial.SpatialGraph`, which
    keeps only the index resident and reads cells as routes reach them —
    as streetzim's viewer probes the spatial index first. Otherwise, or when
    the index is a legacy version this server can't read and a monolithic
    graph is also present, the monolithic :class:`Graph`.
    """

    def __init__(self, *, cell_cache_bytes: int | None = None) -> None:
        self._graphs: dict[str, object] = {}
        self._cell_cache_bytes = cell_cache_bytes
        # Graphs that failed to load. Without this, every route request —
        # and, with several maps loaded, every request that falls through to
        # this map — re-read (up to 4 GB, with a sha256), re-parsed and
        # failed again.
        self._failures: dict[str, ValueError] = {}
        self._lock = threading.Lock()

    def graph_for(self, zim: OpenZim):
        """The zim's :class:`Graph` or :class:`mcpzim.spatial.SpatialGraph`."""
        key = str(zim.path.resolve())
        with self._lock:
            g = self._graphs.get(key)
            if g is not None:
                return g
            failure = self._failures.get(key)
            if failure is not None:
                # A fresh exception each time: re-raising the stored one grew
                # its traceback on every call.
                raise ValueError(str(failure))
        try:
            return self._load(zim, key)
        except ValueError as exc:
            with self._lock:
                self._failures[key] = exc
            raise

    def _load(self, zim: OpenZim, key: str):
        spatial_error: ValueError | None = None
        index = _read_entry(zim, CELLS_INDEX_PATH) if getattr(zim, "archive", None) is not None else None
        if index is not None:
            from .spatial import SpatialGraph, cell_path

            try:
                sg = SpatialGraph(
                    index,
                    lambda cid: _read_entry(zim, cell_path(cid)),
                    name=zim.path.name,
                    max_resident_bytes=self._cell_cache_bytes,
                )
            except (struct.error, IndexError, ValueError) as exc:
                spatial_error = ValueError(f"unusable spatial routing index in {zim.path.name}: {exc}")
                log.warning("%s; trying a monolithic graph", spatial_error)
            else:
                del index
                with self._lock:
                    g = self._graphs.setdefault(key, sg)
                log.info(
                    "opened spatial routing graph in %s: %d nodes, %d edges, %d cells",
                    zim.path.name, sg.num_nodes, sg.num_edges, sg.num_cells,
                )
                return g
        try:
            blob = _read_graph_bin(zim)
        except NoRouteDataError:
            if spatial_error is not None:
                raise spatial_error from None
            raise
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


class NoRouteDataError(ValueError):
    """The ZIM carries no routing graph this server can read."""


def _read_graph_bin(zim: OpenZim):
    try:
        blob = _read_routing_blob(zim, GRAPH_PATH, GRAPH_CHUNK_MANIFEST)
    except ValueError as exc:
        raise ValueError(f"corrupt routing graph in {zim.path.name}: {exc}") from exc
    if blob is None:
        # ValueError is what the rest of this module raises for unusable graph
        # data (see graph_for's "corrupt routing graph").
        raise NoRouteDataError(
            f"no route data in {zim.path.name}: none of routing-data/graph-cells-index.bin,"
            " routing-data/graph.bin or routing-data/graph-chunk-manifest.json is present"
            " (a graph.json-only streetzim is not routable here — rebuild it with streetzim's"
            " current routing data)"
        )
    return blob


def snap(
    graph, endpoint: str, lat: float, lon: float, zim_name: str = "",
    max_snap_m: float = MAX_SNAP_M,
) -> int:
    """The graph vertex a route from (``endpoint="origin"``) or to (any other
    endpoint name) the point (lat, lon) uses, by streetzim's snap rules
    (:func:`snap_with_rules`). ``graph`` is a :class:`Graph` or a
    :class:`mcpzim.spatial.SpatialGraph`.

    Raises :class:`OutsideCoverageError` when that vertex is more than
    ``max_snap_m`` away (or the graph has no vertex a car can use): the point
    is outside the area the graph covers, and routing from the edge of the map
    would invent a route the user can't drive.
    """
    node = graph.snap_node(lat, lon, "origin" if endpoint == "origin" else "dest")
    if node < 0:
        raise OutsideCoverageError(endpoint, lat, lon, math.inf, zim_name)
    nlat, nlon = graph.node_latlon(node)
    snap_m = haversine_m(lat, lon, nlat, nlon)
    # Measured to the nearest junction: routing a point on a long rural road
    # from a far junction would report a wrong trip, so it is refused instead.
    if snap_m > max_snap_m:
        raise OutsideCoverageError(endpoint, lat, lon, snap_m, zim_name)
    return node


def plan_route(
    zim: OpenZim | None,
    graph,
    origin_lat: float,
    origin_lon: float,
    dest_lat: float,
    dest_lon: float,
    max_snap_m: float = MAX_SNAP_M,
) -> Route | None:
    """Route between two points on ``graph`` (a monolithic :class:`Graph` or
    a :class:`mcpzim.spatial.SpatialGraph`, whose turn restrictions are
    obeyed).

    Raises :class:`OutsideCoverageError` when either endpoint is further than
    ``MAX_SNAP_M`` from every road in the graph. Returns None when both are
    covered but no road path joins them.
    """
    zim_name = zim.path.name if zim is not None else ""
    origin = snap(graph, "origin", origin_lat, origin_lon, zim_name, max_snap_m)
    goal = snap(graph, "destination", dest_lat, dest_lon, zim_name, max_snap_m)
    if getattr(graph, "is_spatial", False):
        from .spatial import find_route_spatial

        route = find_route_spatial(graph, origin, goal)
    else:
        route = astar(graph, origin, goal)
    if route is None:
        return None
    route.snapped_origin = graph.node_latlon(origin)
    route.snapped_destination = graph.node_latlon(goal)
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
    "is_no_motor",
    "plan_route",
    "reassemble_chunked",
    "snap",
    "snap_with_rules",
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
