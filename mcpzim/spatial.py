"""Spatial streetzim routing graphs: an SZCI v3 index plus SZRC v2 cells.

Country-sized streetzims (everything streetzim's production wrappers build)
ship no ``routing-data/graph.bin``. The graph is split into 0.1° cells
instead (``build_spatial`` in streetzim's ``streetzim/routing/spatial.py``):

* ``routing-data/graph-cells-index.bin`` — SZCI v3: node / edge / name
  counts, the cell scale, one 24-byte record per cell (lat/lon cell key,
  ``base_node``, node / edge / geometry counts) and the name table. Nodes are
  numbered cell-major, so a node's cell is a binary search on ``base_node``.
* ``routing-data/graph-cell-NNNNN.bin`` — SZRC v2: the cell's node
  coordinates, its CSR adjacency, its edges (5 × u32: global target,
  speed << 24 | dist_dm, cell-local geometry, name, class_access), its
  geometries and, after them, an optional SZTR trailer with the turn
  restrictions whose first via node is in this cell.

:class:`SpatialGraph` keeps only the index resident and reads cells from the
ZIM as a search reaches them, holding at most ``max_resident_bytes`` of them
(least recently used out first). :func:`find_route_spatial` is a port of
streetzim's reference router (``streetzim/routing/spatial_astar.py``, which
its viewer's worker mirrors) for cars: turn restrictions (via-node and
via-way, NO and ONLY), the 45 s U-turn penalty that keeps detours honest, and
the second-arrival states that keep it optimal near a restriction. The
differential tests (``tests/test_streetzim_parity.py``) replay graphs built by
streetzim's current builder and compare snapped nodes and routes with its
reference implementation.

Legacy spatial layouts (SZCI v1/v2 with a region-wide coordinate table,
SZRC v1) are refused with a clear error; :class:`mcpzim.routing.RouterCache`
then falls back to a monolithic graph if the ZIM has one.
"""

from __future__ import annotations

import bisect
import heapq
import logging
import math
import struct
import threading
from array import array
from collections import OrderedDict
from collections.abc import Callable

from .routing import (
    _IDX_I32,
    _IDX_U32,
    EARTH_R_M,
    MAX_ROUTE_SPEED_KMH,
    REVERSED_GEOM_BIT,
    Graph,
    RoadSegment,
    Route,
    _check_offsets,
    _le_array,
    dedupe_polyline,
    e7,
    haversine_m,
    heuristic_speed_mps,
    is_no_motor,
    snap_with_rules,
    wrap_lon,
)

log = logging.getLogger(__name__)

SZCI_MAGIC = b"SZCI"
SZCI_VERSION = 3
SZRC_MAGIC = b"SZRC"
SZRC_VERSION = 2
SZTR_MAGIC = b"SZTR"
SZTR_VERSION = 1
NO_GEOM = 0xFFFFFFFF

# SZTR flags: bit 0 ONLY (else NO), bit 1 binds cars, bit 2 binds bikes.
TURN_ONLY = 1
TURN_CAR = 2
# Turning straight back (u -> v -> u) costs this much by car unless v has no
# other way on (streetzim restrictions.U_TURN_PENALTY_S["drive"]). It steers
# the search and is not part of the reported time.
U_TURN_PENALTY_S = 45.0
# Second arrivals at a node are only kept within this many steps of a
# restriction (spatial_astar.TAINT_HOPS).
TAINT_HOPS = 16
# Longest restriction path kept. streetzim writes [u, v, w] for a via node and
# the junctions along the via ways otherwise - a handful of nodes; a longer
# path is not real data and would make the search quadratic in its length.
MAX_TURN_PATH = 64

# Cells resident at once. streetzim's viewer keeps 64-384 MB; one 0.1° cell
# of a dense city is a few MB.
DEFAULT_CELL_CACHE_BYTES = 128 * 1024 * 1024
# A cell scale outside this range is not one streetzim writes (10 = 0.1°).
MAX_CELL_SCALE = 1_000_000

_E7_TURN = 3_600_000_000  # 360° in e7 units


class UnsupportedSpatialFormat(ValueError):
    """The spatial index is a layout this reader does not handle."""


def cell_path(cell_id: int) -> str:
    return f"routing-data/graph-cell-{cell_id:05d}.bin"


def _signed(v: int) -> int:
    return v - (1 << 32) if v >= 1 << 31 else v


class SpatialIndex:
    """The parsed SZCI v3 index: counts, cell table and names."""

    def __init__(self, blob) -> None:
        if len(blob) < 32:
            raise ValueError(f"graph-cells-index.bin too small ({len(blob)} bytes)")
        magic, version = struct.unpack_from("<4sI", blob, 0)
        if magic != SZCI_MAGIC:
            raise ValueError(f"graph-cells-index.bin has bad magic {magic!r}")
        if version != SZCI_VERSION:
            raise UnsupportedSpatialFormat(
                f"spatial routing index SZCI v{version} is not supported (only v{SZCI_VERSION};"
                " v1/v2 are legacy layouts with a region-wide coordinate table)"
            )
        (num_nodes, num_edges, num_names, names_bytes, num_cells) = struct.unpack_from("<5I", blob, 8)
        (cell_scale,) = struct.unpack_from("<i", blob, 28)
        if not 1 <= cell_scale <= MAX_CELL_SCALE:
            raise ValueError(f"cell scale {cell_scale} outside [1, {MAX_CELL_SCALE}]")
        if num_cells > num_nodes:
            raise ValueError(f"{num_cells} cells for {num_nodes} nodes")
        pos = 32
        table = _le_array(_IDX_U32, blob, pos, 6 * num_cells, "cell table")
        pos += 24 * num_cells
        self.cell_lat = array(_IDX_I32, (_signed(v) for v in table[0::6]))
        self.cell_lon = array(_IDX_I32, (_signed(v) for v in table[1::6]))
        self.base_node = table[2::6]
        self.node_count = table[3::6]
        self.edge_count = table[4::6]
        self.geom_count = table[5::6]
        del table
        expect = 0
        for cid in range(num_cells):
            if self.base_node[cid] != expect:
                raise ValueError(f"cell {cid} starts at node {self.base_node[cid]}, expected {expect}")
            if self.node_count[cid] == 0:
                raise ValueError(f"cell {cid} is empty")
            expect += self.node_count[cid]
        if expect != num_nodes:
            raise ValueError(f"cells hold {expect} nodes; the header says {num_nodes}")
        if sum(self.edge_count) != num_edges:
            raise ValueError(f"cells hold {sum(self.edge_count)} edges; the header says {num_edges}")
        self.name_offsets = _le_array(_IDX_U32, blob, pos, num_names + 1, "name offsets")
        pos += 4 * (num_names + 1)
        if pos + names_bytes > len(blob):
            raise ValueError("truncated names blob")
        _check_offsets(self.name_offsets, names_bytes, "name")
        self.names_blob = bytes(memoryview(blob)[pos : pos + names_bytes])
        self.version = version
        self.num_nodes = num_nodes
        self.num_edges = num_edges
        self.num_names = num_names
        self.num_cells = num_cells
        self.cell_scale = cell_scale

    def cell_at(self) -> dict[tuple[int, int], int]:
        """(lat index, lon index) -> cell id, built on first use."""
        at = self.__dict__.get("_cell_at")
        if at is None:
            at = {(la, lo): cid for cid, (la, lo) in enumerate(zip(self.cell_lat, self.cell_lon))}
            self._cell_at = at
        return at

    def cell_of_node(self, node: int) -> int:
        cid = bisect.bisect_right(self.base_node, node) - 1
        if cid < 0 or node >= self.base_node[cid] + self.node_count[cid]:
            return -1
        return cid

    def name(self, idx: int) -> str:
        if idx <= 0 or idx >= self.num_names:
            return ""
        return self.names_blob[self.name_offsets[idx] : self.name_offsets[idx + 1]].decode("utf-8", "replace")


class SpatialCell:
    """One parsed SZRC v2 cell."""

    __slots__ = (
        "cell_id", "base", "node_count", "coords", "adj", "edges", "geom_offsets",
        "geom_blob", "turns", "_roots", "nbytes",
    )

    def __init__(self, buf, index: SpatialIndex, cell_id: int) -> None:
        if len(buf) < 28:
            raise ValueError(f"cell is too small ({len(buf)} bytes)")
        magic, version, cid, n, e, g, geom_bytes = struct.unpack_from("<4s6I", buf, 0)
        if magic != SZRC_MAGIC:
            raise ValueError(f"bad magic {magic!r}")
        if version != SZRC_VERSION:
            raise UnsupportedSpatialFormat(f"SZRC v{version} cells are not supported (only v{SZRC_VERSION})")
        if cid != cell_id:
            raise ValueError(f"cell says it is cell {cid}")
        if n != index.node_count[cell_id] or e != index.edge_count[cell_id]:
            raise ValueError(
                f"cell holds {n} nodes / {e} edges; the index says"
                f" {index.node_count[cell_id]} / {index.edge_count[cell_id]}"
            )
        pos = 28
        self.coords = _le_array(_IDX_I32, buf, pos, 2 * n, "cell coordinates")
        pos += 8 * n
        self.adj = _le_array(_IDX_U32, buf, pos, n + 1, "cell adjacency")
        pos += 4 * (n + 1)
        _check_offsets(self.adj, e, "cell adjacency")
        self.edges = _le_array(_IDX_U32, buf, pos, 5 * e, "cell edges")
        pos += 20 * e
        num_nodes = index.num_nodes
        for i, t in enumerate(self.edges[0::5]):
            if t >= num_nodes:
                raise ValueError(f"edge {i} targets node {t}, but the graph has {num_nodes} nodes")
        self.geom_offsets = _le_array(_IDX_U32, buf, pos, g + 1, "cell geometry offsets")
        pos += 4 * (g + 1)
        if pos + geom_bytes > len(buf):
            raise ValueError("truncated cell geometry blob")
        _check_offsets(self.geom_offsets, geom_bytes, "cell geometry")
        self.geom_blob = bytes(memoryview(buf)[pos : pos + geom_bytes])
        pos += geom_bytes
        self.turns = _parse_sztr(buf, pos, num_nodes)
        self._roots: dict[tuple[int, int], list[int]] | None = None
        self.cell_id = cell_id
        self.base = index.base_node[cell_id]
        self.node_count = n
        # Restriction paths live as tuples of Python ints, ~10x their bytes.
        self.nbytes = len(buf) + 40 * sum(len(p) + 2 for _f, p in self.turns)

    def turn_roots(self) -> dict[tuple[int, int], list[int]]:
        """(path[0], path[1]) -> the restriction records starting there."""
        if self._roots is None:
            roots: dict[tuple[int, int], list[int]] = {}
            for i, (flags, path) in enumerate(self.turns):
                if flags:  # flags 0 binds no one (and may be a short path)
                    roots.setdefault((path[0], path[1]), []).append(i)
            self._roots = roots
        return self._roots

    def geometry(self, local_idx: int) -> list[tuple[float, float]]:
        """Interior points (lat, lon) of a cell-local geometry; [] if none."""
        if local_idx >= len(self.geom_offsets) - 1:
            return []  # NO_GEOM, or an index past the table
        try:
            return Graph._decode_geom(
                self.geom_blob, self.geom_offsets[local_idx], self.geom_offsets[local_idx + 1]
            )
        except ValueError:
            return []  # a bad polyline costs the drawing, not the route


def _parse_sztr(buf, off: int, num_nodes: int) -> list[tuple[int, tuple[int, ...]]]:
    """The SZTR trailer at ``off`` as [(flags, node path)]; [] when absent.

    Layout: "SZTR", u32 version, u32 R, u32 P, u32 offsets[R + 1], u8
    flags[R] padded to 4, u32 pool[P]. A path shorter than three nodes can't
    be a turn, and one longer than ``MAX_TURN_PATH`` or with a repeated
    consecutive node is not one streetzim writes (and would make the search
    quadratic); such a record is kept (so record numbers stay put) with
    flags 0, which binds no one.
    """
    if len(buf) < off + 16 or bytes(buf[off : off + 4]) != SZTR_MAGIC:
        return []
    version, r, p = struct.unpack_from("<3I", buf, off + 4)
    if version != SZTR_VERSION:
        return []
    pos = off + 16
    if pos + 4 * (r + 1) + r + (-r % 4) + 4 * p > len(buf):
        raise ValueError("truncated turn-restriction trailer")
    offsets = _le_array(_IDX_U32, buf, pos, r + 1, "turn-restriction offsets")
    pos += 4 * (r + 1)
    _check_offsets(offsets, p, "turn-restriction")
    flags = bytes(buf[pos : pos + r])
    pos += r + (-r % 4)
    pool = _le_array(_IDX_U32, buf, pos, p, "turn-restriction nodes")
    for v in pool:
        if v >= num_nodes:
            raise ValueError(f"turn restriction names node {v}, but the graph has {num_nodes} nodes")
    out = []
    for i in range(r):
        path = tuple(pool[offsets[i] : offsets[i + 1]])
        usable = 3 <= len(path) <= MAX_TURN_PATH and all(
            a != b for a, b in zip(path, path[1:])
        )
        out.append((flags[i] if usable else 0, path))
    return out


class SpatialGraph:
    """A spatial routing graph: the index resident, cells loaded on demand.

    ``loader(cell_id)`` returns the bytes of ``graph-cell-NNNNN.bin`` or None
    when the entry is missing. Thread-safe: graphs are cached and shared by
    the server's request threads.
    """

    is_spatial = True
    # Speeds streetzim's builder assigns top out at 100 km/h; the heuristic
    # can't know a cell's speeds before loading it, so it assumes exactly that.
    max_speed_kmh = 100.0

    def __init__(
        self,
        index_blob,
        loader: Callable[[int], bytes | None],
        *,
        name: str = "",
        max_resident_bytes: int | None = None,
    ) -> None:
        self.index = SpatialIndex(index_blob)
        self._loader = loader
        self.zim_name = name
        self.max_resident_bytes = max_resident_bytes or DEFAULT_CELL_CACHE_BYTES
        self._cells: OrderedDict[int, SpatialCell] = OrderedDict()
        self._resident = 0
        self._lock = threading.Lock()
        self.cell_loads = 0  # diagnostics: cells read from the ZIM so far

    @property
    def num_nodes(self) -> int:
        return self.index.num_nodes

    @property
    def num_edges(self) -> int:
        return self.index.num_edges

    @property
    def num_cells(self) -> int:
        return self.index.num_cells

    @property
    def resident_bytes(self) -> int:
        return self._resident

    def name(self, idx: int) -> str:
        return self.index.name(idx)

    def cell_of_node(self, node: int) -> int:
        return self.index.cell_of_node(node)

    def cell(self, cell_id: int) -> SpatialCell:
        with self._lock:
            c = self._cells.get(cell_id)
            if c is not None:
                self._cells.move_to_end(cell_id)
                return c
        where = self.zim_name or "the routing graph"
        buf = self._loader(cell_id)
        if buf is None:
            raise ValueError(f"routing cell {cell_id} is missing from {where}")
        try:
            c = SpatialCell(buf, self.index, cell_id)
        except (struct.error, ValueError) as exc:
            raise ValueError(f"corrupt routing cell {cell_id} in {where}: {exc}") from exc
        del buf
        with self._lock:
            have = self._cells.get(cell_id)
            if have is not None:  # another thread loaded it meanwhile
                self._cells.move_to_end(cell_id)
                return have
            self._cells[cell_id] = c
            self._resident += c.nbytes
            self.cell_loads += 1
            while self._resident > self.max_resident_bytes and len(self._cells) > 1:
                _cid, old = self._cells.popitem(last=False)
                self._resident -= old.nbytes
        return c

    def _node_cell(self, node: int) -> SpatialCell:
        cid = self.index.cell_of_node(node)
        if cid < 0:
            raise ValueError(f"node index out of range ({node}, nodes={self.num_nodes})")
        return self.cell(cid)

    def node_e7(self, node: int) -> tuple[int, int]:
        c = self._node_cell(node)
        local = node - c.base
        return c.coords[2 * local], c.coords[2 * local + 1]

    def node_latlon(self, node: int) -> tuple[float, float]:
        lat_e7, lon_e7 = self.node_e7(node)
        return lat_e7 / 1e7, lon_e7 / 1e7

    # -- snapping (spatial.SpatialGraph.nearest_node, drive mode) --------------

    def snap_node(self, lat: float, lon: float, mode: str = "origin") -> int:
        """The vertex streetzim's viewer routes from (``mode="origin"``) or to
        (``mode="dest"``) for a tap at (lat, lon); -1 if there is none."""
        return snap_with_rules(self, e7(lat), e7(lon), mode)

    def _cells_by_distance(self, lat_e7: int, lon_e7: int, cos_lat: float) -> list[tuple[float, int]]:
        idx = self.index
        scale = idx.cell_scale
        out = []
        for cid in range(idx.num_cells):
            la = idx.cell_lat[cid]
            lo = idx.cell_lon[cid]
            lat_min = (la * 10_000_000) // scale
            lat_max = ((la + 1) * 10_000_000) // scale
            lon_min = (lo * 10_000_000) // scale
            lon_max = ((lo + 1) * 10_000_000) // scale
            dlat = lat_min - lat_e7 if lat_e7 < lat_min else (lat_e7 - lat_max if lat_e7 > lat_max else 0)
            dlon = _gap(lon_e7, lon_min, lon_max)
            # Across the antimeridian the short way round (no-op elsewhere).
            dlon = min(dlon, _gap(lon_e7 - _E7_TURN, lon_min, lon_max), _gap(lon_e7 + _E7_TURN, lon_min, lon_max))
            dlon *= cos_lat
            out.append((dlat * dlat + dlon * dlon, cid))
        out.sort()
        return out

    def _shortlist(self, lat_e7: int, lon_e7: int, width: int, bound: float) -> list[tuple[float, int, bool]]:
        """The ``width`` nearest car-ok vertices within ``bound``, ascending
        (dist, node, edgeless); ties keep scan order (nearer cell first, then
        ascending node)."""
        cos_lat = max(0.05, math.cos(math.radians(lat_e7 / 1e7)))
        best_d: list[float] = []
        best: list[tuple[float, int, bool]] = []
        worst = bound
        for lower_bound, cid in self._cells_by_distance(lat_e7, lon_e7, cos_lat):
            if lower_bound > worst:
                break
            cell = self.cell(cid)
            coords = cell.coords
            adj = cell.adj
            edges = cell.edges
            for local in range(cell.node_count):
                dlat = coords[2 * local] - lat_e7
                dl = coords[2 * local + 1] - lon_e7
                if dl > 1_800_000_000:
                    dl -= _E7_TURN
                elif dl < -1_800_000_000:
                    dl += _E7_TURN
                dlon = dl * cos_lat
                dist = dlat * dlat + dlon * dlon
                if dist >= worst:
                    continue
                real = 0
                car_ok = False
                for ei in range(adj[local], adj[local + 1]):
                    if edges[5 * ei + 1] >> 24 == 0:
                        continue  # walk/bike record against a one-way: absent
                    real += 1
                    if not is_no_motor(edges[5 * ei + 4]):
                        car_ok = True
                        break
                if real == 0:
                    car_ok = True  # the end of a one-way: a fine destination
                if not car_ok:
                    continue
                k = bisect.bisect_right(best_d, dist)
                best_d.insert(k, dist)
                best.insert(k, (dist, cell.base + local, real == 0))
                if len(best) > width:
                    best_d.pop()
                    best.pop()
                if len(best) == width:
                    worst = best_d[-1]
        return best

    def edges_of(self, node: int):
        """(cell, first edge, end edge) of ``node``'s out-edges."""
        c = self._node_cell(node)
        local = node - c.base
        return c, c.adj[local], c.adj[local + 1]

    def _reaches_at_least(self, node: int, limit: int) -> bool:
        seen = {node}
        queue = [node]
        head = 0
        while head < len(queue):
            if len(seen) >= limit:
                return True
            cur = queue[head]
            head += 1
            c, lo, hi = self.edges_of(cur)
            edges = c.edges
            for ei in range(lo, hi):
                sd = edges[5 * ei + 1]
                if sd >> 24 == 0 or is_no_motor(edges[5 * ei + 4]):
                    continue
                t = edges[5 * ei]
                if t not in seen:
                    seen.add(t)
                    queue.append(t)
                    if len(seen) >= limit:
                        return True
        return len(seen) >= limit

    def _has_drivable_incoming(self, node: int) -> bool:
        """A drivable edge in ``node``'s own cell ends at it (the viewer's
        ``_hasDrivableIncomingInOwnCell``)."""
        c = self._node_cell(node)
        edges = c.edges
        for ei in range(len(edges) // 5):
            if edges[5 * ei] != node:
                continue
            if edges[5 * ei + 1] >> 24 == 0 or is_no_motor(edges[5 * ei + 4]):
                continue
            return True
        return False


def _gap(v: int, lo: int, hi: int) -> int:
    return lo - v if v < lo else (v - hi if v > hi else 0)


def find_route_spatial(
    g: SpatialGraph,
    start: int,
    end: int,
    *,
    max_pops: int | None = None,
    turn_restrictions: bool = True,
    uturn_penalty_s: float | None = None,
) -> Route | None:
    """Fastest car route from vertex ``start`` to ``end``, obeying the turn
    restrictions the cells carry.

    A port of streetzim's ``spatial_astar.find_route_spatial`` (drive mode),
    kept statement for statement so routes match it exactly. A search state
    is a node; a *virtual* state (ids from ``num_nodes`` up), a node plus the
    restriction paths the route is part-way along; or an *alt* state (ids
    ``-(node + 2)``), a node's best arrival from a neighbour other than its
    best arrival's, kept within ``TAINT_HOPS`` of a restriction because the
    U-turn penalty depends on where a node was reached from. At a path's last
    via node a NO record bans its last step and an ONLY record allows only
    that step (unless the car can't take it). Turning straight back costs
    ``U_TURN_PENALTY_S`` unless there is no other way on; the penalty is left
    out of the reported duration.

    Returns None when no drivable path exists, or when more than
    ``max_pops`` states leave the queue (as the reference does). Raises
    ``ValueError`` for a node outside the graph or a corrupt / missing cell.
    """
    return _spatial_search(
        g, start, end, max_pops=max_pops, weight=1.0,
        turn_restrictions=turn_restrictions, uturn_penalty_s=uturn_penalty_s,
    )[1]


def _spatial_search(
    g: SpatialGraph,
    start: int,
    end: int,
    *,
    max_pops: int | None,
    weight: float,
    turn_restrictions: bool = True,
    uturn_penalty_s: float | None = None,
) -> tuple[str, Route | None]:
    """:func:`find_route_spatial` with its heuristic multiplied by
    ``weight`` (1 = admissible). Returns ("found", route), ("unreachable",
    None) when the open set runs dry, or ("bailed", None) past ``max_pops``.
    """
    num_nodes = g.num_nodes
    if not (0 <= start < num_nodes and 0 <= end < num_nodes):
        raise ValueError(f"node index out of range (origin={start}, goal={end}, nodes={num_nodes})")
    mbit = TURN_CAR if turn_restrictions else 0
    uturn = U_TURN_PENALTY_S if turn_restrictions else 0.0
    if uturn_penalty_s is not None and turn_restrictions:
        uturn = uturn_penalty_s
    if start == end:
        pt = g.node_latlon(start)
        return "found", Route(
            origin=pt, destination=pt, origin_node=start, destination_node=end, distance_m=0.0,
            duration_s=0.0, roads=[], polyline=[pt], node_sequence=[start],
            turn_restrictions=turn_restrictions,
        )

    # The heuristic is multiplied by weight, as the viewer's worker does; at
    # weight 1 it is the reference's exact floating-point value.
    heur_mps = heuristic_speed_mps(g.max_speed_kmh)
    end_lat_e7, end_lon_e7 = g.node_e7(end)
    end_lat = end_lat_e7 / 1e7
    end_lon = end_lon_e7 / 1e7
    max_speed = MAX_ROUTE_SPEED_KMH

    inf = math.inf
    gscore: dict[int, float] = {start: 0.0}
    prev: dict[int, int] = {}
    prev_edge: dict[int, tuple] = {}
    closed: set[int] = set()
    vg: dict[int, float] = {}
    vprev: dict[int, int] = {}
    vprev_edge: dict[int, tuple] = {}
    vclosed: set[int] = set()
    vnode: list[int] = []
    vmatch: list[tuple] = []
    vkey: dict[tuple, int] = {}

    def node_of(sid: int) -> int:
        if sid < 0:
            return -sid - 2
        return sid if sid < num_nodes else vnode[sid - num_nodes]

    def g_of(sid: int) -> float:
        return gscore.get(sid, inf) if 0 <= sid < num_nodes else vg.get(sid, inf)

    def prev_of(sid: int) -> int:
        return prev.get(sid, -1) if 0 <= sid < num_nodes else vprev.get(sid, -1)

    def main_back(node: int) -> int:
        p = prev.get(node, -1)
        return node_of(p) if p >= 0 else -1

    def tainted(sid: int) -> bool:
        for _ in range(TAINT_HOPS):
            if sid == -1:
                return False
            if sid >= num_nodes:
                return True  # a virtual state
            sid = vprev.get(sid, -1) if sid < 0 else prev.get(sid, -1)
        return False

    saw_turns = False

    def cell_turns(node: int):
        nonlocal saw_turns
        cid = g.cell_of_node(node)
        if cid < 0:
            return None, None
        cell = g.cell(cid)
        if not cell.turns:
            return None, None
        saw_turns = True
        return cid, cell

    def h_of(node: int) -> float:
        t_lat_e7, t_lon_e7 = g.node_e7(node)
        return haversine_m(t_lat_e7 / 1e7, t_lon_e7 / 1e7, end_lat, end_lon) / heur_mps * weight

    start_lat_e7, start_lon_e7 = g.node_e7(start)
    h0 = haversine_m(start_lat_e7 / 1e7, start_lon_e7 / 1e7, end_lat, end_lon) / heur_mps * weight
    heap: list[tuple[float, int, int]] = [(h0, 0, start)]
    heappush = heapq.heappush
    heappop = heapq.heappop
    counter = 0
    _sin = math.sin
    _cos = math.cos
    _atan2 = math.atan2
    _sqrt = math.sqrt
    _radians = math.radians
    _cos_end_lat = math.cos(math.radians(end_lat))
    _r_earth_2 = EARTH_R_M * 2.0

    goal = -1
    pops = 0
    while heap:
        _, _, cur_sid = heappop(heap)
        pops += 1
        if max_pops is not None and pops > max_pops:
            return "bailed", None
        current = node_of(cur_sid)
        if current == end:
            goal = cur_sid
            break
        alt_to = -1
        if cur_sid < 0:
            if cur_sid in vclosed:
                continue
            alt_to = main_back(current)
            if alt_to < 0 or node_of(vprev[cur_sid]) == alt_to:
                continue  # no longer a different neighbour: nothing to add
            vclosed.add(cur_sid)
            match: tuple = ()
        elif cur_sid < num_nodes:
            if cur_sid in closed:
                continue
            closed.add(cur_sid)
            match = ()
        else:
            if cur_sid in vclosed or (
                current in closed and main_back(current) == node_of(vprev.get(cur_sid, -1))
            ):
                continue
            vclosed.add(cur_sid)
            match = vmatch[cur_sid - num_nodes]

        current_g = g_of(cur_sid)
        cell, e_lo, e_hi = g.edges_of(current)
        edges = cell.edges
        if cell.turns:
            saw_turns = True

        # Restrictions in force at this node.
        bans: set[int] | None = None
        only: set[int] | None = None
        cont: dict[int, list] = {}
        for mcid, ri, pos in match:
            flags, path = g.cell(mcid).turns[ri]
            if pos == len(path) - 2:
                if flags & TURN_ONLY:
                    only = {path[-1]} if only is None else only & {path[-1]}
                else:
                    bans = {path[-1]} if bans is None else bans | {path[-1]}
            else:
                cont.setdefault(path[pos + 1], []).append((mcid, ri, pos + 1))
        usable = []
        for ei in range(e_lo, e_hi):
            b = 5 * ei
            speed_dist = edges[b + 1]
            class_access = edges[b + 4]
            speed = speed_dist >> 24
            if is_no_motor(class_access) or speed == 0:
                continue
            dist_m = (speed_dist & 0xFFFFFF) / 10.0
            cost = dist_m / (min(speed, max_speed) / 3.6)
            usable.append((edges[b], cost, cost, dist_m, edges[b + 2], edges[b + 3], class_access))
        if only is not None and not any(u[0] in only for u in usable):
            only = None  # the allowed turn is closed to cars
        back = prev_of(cur_sid)
        back = node_of(back) if back >= 0 else -1
        cur_tainted = bool(uturn) and tainted(cur_sid)
        other_exit = uturn and any(u[0] != back for u in usable)

        for target, cost, time_s, dist_m, geom_local, name_idx, class_access in usable:
            if alt_to >= 0 and target != alt_to:
                continue
            if bans is not None and target in bans:
                continue
            if only is not None and target not in only:
                continue
            penalty = uturn if (target == back and other_exit) else 0.0
            # The state reached: plain, or virtual if a restriction path
            # continues or starts on this step.
            m2 = cont.get(target, [])
            if mbit:
                tcid, tcell = cell_turns(target)
                if tcell is not None:
                    roots = tcell.turn_roots().get((current, target))
                    if roots:
                        m2 = m2 + [(tcid, ri, 1) for ri in roots if tcell.turns[ri][0] & mbit]
            if m2:
                if target in closed and main_back(target) == current:
                    continue  # dominated: the closed plain state came the same way
                key = (target, tuple(sorted(m2)))
                t_sid = vkey.get(key)
                if t_sid is None:
                    t_sid = num_nodes + len(vnode)
                    vkey[key] = t_sid
                    vnode.append(target)
                    vmatch.append(key[1])
                if t_sid in vclosed:
                    continue
            else:
                t_sid = target
                new_g = current_g + cost + penalty
                rec = (dist_m, geom_local, name_idx, class_access, time_s, penalty)
                if uturn and (cur_tainted or tainted(prev.get(target, -1))):
                    mb = main_back(target)
                    t_g = gscore.get(target, inf)
                    if target not in closed and new_g < t_g:
                        # The arrival being replaced may become the alt.
                        if t_g < inf and mb != current:
                            alt_sid = -(target + 2)
                            if alt_sid not in vclosed:
                                vg[alt_sid] = t_g
                                vprev[alt_sid] = prev.get(target, -1)
                                vprev_edge[alt_sid] = prev_edge.get(target)
                                counter += 1
                                heappush(heap, (t_g + h_of(target), counter, alt_sid))
                    elif current != mb and new_g < t_g + uturn:
                        alt_sid = -(target + 2)
                        old = vprev.get(alt_sid, -1)
                        if alt_sid not in vclosed and (
                            new_g < vg.get(alt_sid, inf) or (old >= 0 and node_of(old) == mb)
                        ):
                            vg[alt_sid] = new_g
                            vprev[alt_sid] = cur_sid
                            vprev_edge[alt_sid] = rec
                            counter += 1
                            heappush(heap, (new_g + h_of(target), counter, alt_sid))
                        continue
                if target in closed:
                    continue
            new_g = current_g + cost + penalty
            if new_g < g_of(t_sid):
                rec = (dist_m, geom_local, name_idx, class_access, time_s, penalty)
                if 0 <= t_sid < num_nodes:
                    gscore[t_sid] = new_g
                    prev[t_sid] = cur_sid
                    prev_edge[t_sid] = rec
                else:
                    vg[t_sid] = new_g
                    vprev[t_sid] = cur_sid
                    vprev_edge[t_sid] = rec
                t_lat_e7, t_lon_e7 = g.node_e7(target)
                t_lat = t_lat_e7 / 1e7
                t_lon = t_lon_e7 / 1e7
                # Inlined haversine, in the reference router's exact form.
                dlat = _radians(end_lat - t_lat)
                dlon = _radians(end_lon - t_lon)
                shd = _sin(dlat * 0.5)
                shdlon = _sin(dlon * 0.5)
                a = shd * shd + _cos(_radians(t_lat)) * _cos_end_lat * shdlon * shdlon
                h = _r_earth_2 * _atan2(_sqrt(a), _sqrt(1 - a)) / heur_mps * weight
                counter += 1
                heappush(heap, (new_g + h, counter, t_sid))

    if goal == -1:
        return "unreachable", None

    # Walk back from the goal state.
    node_rev = [end]
    edge_rev: list[tuple] = []
    sid = goal
    total_dist = 0.0
    steps_left = len(gscore) + len(vg) + 2
    while sid != start:
        pe = prev_edge.get(sid) if 0 <= sid < num_nodes else vprev_edge.get(sid)
        steps_left -= 1
        if pe is None or steps_left < 0:
            return "unreachable", None
        total_dist += pe[0]
        edge_rev.append(pe)
        sid = prev_of(sid)
        node_rev.append(node_of(sid))
    nodes = node_rev[::-1]
    recs = edge_rev[::-1]

    polyline: list[tuple[float, float]] = [g.node_latlon(start)]
    roads: list[RoadSegment] = []
    for i, (dist_m, geom_local, name_idx, class_access, time_s, _penalty) in enumerate(recs):
        if geom_local != NO_GEOM:
            pts = g._node_cell(nodes[i]).geometry(geom_local)
            if class_access & REVERSED_GEOM_BIT:
                pts = pts[::-1]
            polyline.extend((lat, wrap_lon(lon)) for lat, lon in pts)
        polyline.append(g.node_latlon(nodes[i + 1]))
        name = g.name(name_idx)
        if roads and roads[-1].name == name:
            roads[-1].distance_m += dist_m
            roads[-1].duration_s += time_s
        else:
            roads.append(RoadSegment(name=name, distance_m=dist_m, duration_s=time_s))

    penalties = sum(pe[5] for pe in recs)
    return "found", Route(
        origin=g.node_latlon(start),
        destination=g.node_latlon(end),
        origin_node=start,
        destination_node=end,
        distance_m=total_dist,
        duration_s=g_of(goal) - penalties,
        roads=roads,
        polyline=dedupe_polyline(polyline),
        node_sequence=nodes,
        # True only when a cell the search expanded carried restriction data
        # (cells built before streetzim shipped restrictions have none).
        turn_restrictions=turn_restrictions and saw_turns,
    )


# The viewer worker's strategy chain (routing-worker.js
# findRouteSpatialFiltered, POP_LIMIT_FULL_*), as the Swift engine runs it.
OPTIMAL_MAX_KM = 200.0
WEIGHTED_MAX_KM = 800.0
SPATIAL_BUDGETS = {"optimal": 500_000, "weighted": 400_000, "greedy": 500_000}
# streetzim DEST_COMPONENT_LIMIT.
DEST_COMPONENT_LIMIT = 20_000


class RouteSearchExhausted(ValueError):
    """Every pass of the strategy chain ran out of budget."""


def route_spatial(
    g: SpatialGraph, start: int, end: int, *, budgets: dict[str, int] | None = None
) -> Route | None:
    """The fastest car route as the viewer's worker finds it on spatial data:

    1. admissible A* (weight 1), only for crow-fly <= 200 km, 500k pops: the
       guaranteed fastest route (identical to :func:`find_route_spatial`);
    2. after a bail (or a skipped pass 1): :func:`dest_component_closed` - a
       destination in a pocket no drivable edge enters is "no route" at once;
    3. weighted A* x1.25, 400k pops, skipped above 800 km;
    4. greedy A* x1.875, 500k pops.

    A pass that empties its open set proves there is no route. Returns None
    for no route; raises :class:`RouteSearchExhausted` when every pass bails,
    so one request can't sweep a whole country's cells.
    """
    b = {**SPATIAL_BUDGETS, **(budgets or {})}
    olat, olon = g.node_latlon(start)
    dlat, dlon = g.node_latlon(end)
    crow_km = haversine_m(olat, olon, dlat, dlon) / 1000.0

    def run(weight: float, limit: int):
        status, route = _spatial_search(g, start, end, max_pops=limit, weight=weight)
        return route, status != "bailed"

    if crow_km <= OPTIMAL_MAX_KM:
        route, done = run(1.0, b["optimal"])
        if done:
            return route
    if dest_component_closed(g, start, end):
        return None
    if crow_km <= WEIGHTED_MAX_KM:
        route, done = run(1.25, b["weighted"])
        if done:
            return route
    route, done = run(1.875, b["greedy"])
    if done:
        return route
    raise RouteSearchExhausted(
        f"the route search gave up after {b['greedy']:,} road junctions without reaching the "
        f"destination ({crow_km:.0f} km away as the crow flies); try a nearer destination "
        "or split the trip at a town along the way"
    )


def dest_component_closed(g: SpatialGraph, start: int, end: int) -> bool:
    """The worker's ``destComponentClosed``: is ``end`` in a pocket no
    drivable edge enters (a ferry-only island, a road cut at the extract
    edge)? A forward drivable BFS from it; if that exhausts below
    ``DEST_COMPONENT_LIMIT`` nodes without meeting ``start``, the cells the
    pocket touches and their neighbours are scanned for a drivable edge
    entering it. A one-way sink has an entrance and is not closed."""
    seen = {end}
    queue = [end]
    head = 0
    cids: set[int] = set()
    while head < len(queue):
        if len(seen) >= DEST_COMPONENT_LIMIT:
            return False
        cur = queue[head]
        head += 1
        if cur == start:
            return False
        cids.add(g.cell_of_node(cur))
        c, lo, hi = g.edges_of(cur)
        edges = c.edges
        for ei in range(lo, hi):
            if edges[5 * ei + 1] >> 24 == 0 or is_no_motor(edges[5 * ei + 4]):
                continue
            t = edges[5 * ei]
            if t not in seen:
                seen.add(t)
                queue.append(t)
                if len(seen) >= DEST_COMPONENT_LIMIT:
                    return False
    if start in seen:
        return False
    # An edge is stored in its source node's cell, so an entrance from across
    # a cell boundary lives in a neighbouring cell.
    at = g.index.cell_at()
    idx = g.index
    for cid in list(cids):
        la, lo = idx.cell_lat[cid], idx.cell_lon[cid]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nid = at.get((la + dy, lo + dx))
                if nid is not None:
                    cids.add(nid)
    for cid in cids:
        cell = g.cell(cid)
        edges = cell.edges
        for local in range(cell.node_count):
            if cell.base + local in seen:
                continue
            for ei in range(cell.adj[local], cell.adj[local + 1]):
                if edges[5 * ei] not in seen:
                    continue
                if edges[5 * ei + 1] >> 24 != 0 and not is_no_motor(edges[5 * ei + 4]):
                    return False  # an entrance from outside
    return True


__all__ = [
    "SpatialGraph",
    "SpatialIndex",
    "UnsupportedSpatialFormat",
    "cell_path",
    "RouteSearchExhausted",
    "dest_component_closed",
    "find_route_spatial",
    "route_spatial",
]
