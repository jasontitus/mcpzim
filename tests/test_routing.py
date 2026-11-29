import hashlib
import json
import logging
import struct
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from mcpzim.routing import (
    MAX_SNAP_M,
    Graph,
    OutsideCoverageError,
    RouterCache,
    astar,
    encode_graph_v2,
    haversine_m,
    plan_route,
    reassemble_chunked,
    _decode_varint,
    _zigzag_decode,
)
from mcpzim.routing import _varint, _zigzag_encode


# ---------------------------------------------------------------------------
# low-level codecs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, 1, -1, 2, -2, 127, -127, 128, -128, 65535, -65535, 1_000_000, -1_000_000])
def test_zigzag_roundtrip(n):
    assert _zigzag_decode(_zigzag_encode(n)) == n


@pytest.mark.parametrize("n", [0, 1, 127, 128, 16384, 2_000_000_000])
def test_varint_roundtrip(n):
    enc = _varint(n)
    # Trailing byte must have the continuation bit cleared.
    assert enc[-1] & 0x80 == 0
    decoded, pos = _decode_varint(enc, 0)
    assert decoded == n
    assert pos == len(enc)


# ---------------------------------------------------------------------------
# graph parse / round-trip
# ---------------------------------------------------------------------------


def _grid_graph():
    """4-node unit-equator grid:
        B(0, 0.01) --- C(0.01, 0.01)
          |                |
        A(0, 0)    --- D(0.01, 0)
    Edge naming intentionally has A->B->C sharing one name and A->D->C
    sharing another, at different speeds, so we can check coalescing.
    """
    nodes = [(0.0, 0.0), (0.0, 0.01), (0.01, 0.01), (0.01, 0.0)]
    names = ["", "North Rd", "West Rd"]  # names[0] must be "".
    d = haversine_m(0.0, 0.0, 0.0, 0.01)
    edges = [
        (0, 1, d, 50, 1),
        (1, 2, d, 50, 1),
        (0, 3, d, 30, 2),
        (3, 2, d, 30, 2),
    ]
    return nodes, names, d, edges


def test_header_magic_and_counts():
    nodes, names, _, edges = _grid_graph()
    blob = encode_graph_v2(nodes=nodes, edges=edges, names=names)
    magic, version, numNodes, numEdges, numGeoms, _, numNames, _ = struct.unpack_from("<4s7I", blob, 0)
    assert magic == b"SZRG"
    assert version == 2
    assert numNodes == 4
    assert numEdges == 4
    assert numGeoms == 0
    assert numNames == 3


def test_graph_parse_roundtrip():
    nodes, names, d, edges = _grid_graph()
    blob = encode_graph_v2(nodes=nodes, edges=edges, names=names)
    g = Graph.parse(blob)
    assert g.num_nodes == 4
    assert g.num_edges == 4
    # Adjacency: node 0 has two outgoing edges, nodes 1 and 3 have one each.
    assert g.adj_offsets[1] - g.adj_offsets[0] == 2
    # Distance should match within sub-decimeter rounding.
    for e_dist in g.edge_dist_m:
        assert abs(e_dist - d) < 0.2
    # Speeds decoded intact.
    assert sorted(g.edge_speed_kmh) == [30, 30, 50, 50]
    # Names[1] through names[2] preserved.
    assert g.names[1:] == ["North Rd", "West Rd"]


# ---------------------------------------------------------------------------
# A*
# ---------------------------------------------------------------------------


def test_astar_prefers_faster_route_and_coalesces_by_name():
    nodes, names, d, edges = _grid_graph()
    blob = encode_graph_v2(nodes=nodes, edges=edges, names=names)
    g = Graph.parse(blob)

    route = astar(g, 0, 2)  # A -> C
    assert route is not None

    # Both candidate routes are 2*d metres but one is 50 km/h and one is 30.
    # A* must pick the 50 km/h ("North Rd") path.
    assert [r.name for r in route.roads] == ["North Rd"]
    assert pytest.approx(route.distance_m, rel=1e-3) == 2 * d
    # 2*d m / (50/3.6) s = 2*d * 0.072 s ≈ 160 s.
    assert route.duration_s == pytest.approx(2 * d * 3.6 / 50, rel=1e-3)


def test_astar_returns_none_for_unreachable():
    # Two disjoint components: 0 <-> 1, 2 <-> 3.
    names = [""]
    d = haversine_m(0, 0, 0, 0.001)
    nodes = [(0.0, 0.0), (0.0, 0.001), (1.0, 1.0), (1.0, 1.001)]
    edges = [
        (0, 1, d, 50, 0),
        (1, 0, d, 50, 0),
        (2, 3, d, 50, 0),
        (3, 2, d, 50, 0),
    ]
    g = Graph.parse(encode_graph_v2(nodes=nodes, edges=edges, names=names))
    assert astar(g, 0, 2) is None


def test_astar_zero_length_origin_equals_goal():
    nodes, names, _, edges = _grid_graph()
    g = Graph.parse(encode_graph_v2(nodes=nodes, edges=edges, names=names))
    route = astar(g, 0, 0)
    assert route is not None
    assert route.distance_m == 0.0
    assert route.roads == []


def test_nearest_node_picks_closest_by_haversine():
    nodes, names, _, edges = _grid_graph()
    g = Graph.parse(encode_graph_v2(nodes=nodes, edges=edges, names=names))
    # A point right next to node C.
    assert g.nearest_node(0.0099, 0.0099) == 2
    assert g.nearest_node(0.0, 0.0) == 0


# ---------------------------------------------------------------------------
# geometry decode
# ---------------------------------------------------------------------------


def test_geom_decoder_roundtrip():
    # Build a 3-point polyline blob by hand using the same varint/zigzag codecs.
    pts = [(10.0, 20.0), (10.0001, 20.0002), (10.0003, 20.0001)]
    # First: lon0, lat0 as int32 absolute.
    prev_lat = int(round(pts[0][0] * 1e7))
    prev_lon = int(round(pts[0][1] * 1e7))
    buf = bytearray(struct.pack("<ii", prev_lon, prev_lat))
    for lat, lon in pts[1:]:
        lat_e7 = int(round(lat * 1e7))
        lon_e7 = int(round(lon * 1e7))
        buf.extend(_varint(_zigzag_encode(lon_e7 - prev_lon)))
        buf.extend(_varint(_zigzag_encode(lat_e7 - prev_lat)))
        prev_lat = lat_e7
        prev_lon = lon_e7

    decoded = Graph._decode_geom(bytes(buf), 0, len(buf))
    assert len(decoded) == 3
    for (got_lat, got_lon), (exp_lat, exp_lon) in zip(decoded, pts):
        assert abs(got_lat - exp_lat) < 1e-7
        assert abs(got_lon - exp_lon) < 1e-7


def test_geom_decoder_rejects_a_short_header():
    with pytest.raises(ValueError, match="truncated geometry header"):
        Graph._decode_geom(b"\x00" * 16, 0, 5)


# ---------------------------------------------------------------------------
# SZRG v3 / v4 / v5, the SZGM companion, chunked graphs, corrupt graphs
# ---------------------------------------------------------------------------


def _geom_blob(geoms):
    offsets, parts = [0], []
    for g in geoms:
        lat0, lon0 = g[0]
        plat, plon = int(round(lat0 * 1e7)), int(round(lon0 * 1e7))
        buf = bytearray(struct.pack("<ii", plon, plat))
        for lat, lon in g[1:]:
            la, lo = int(round(lat * 1e7)), int(round(lon * 1e7))
            buf += _varint(_zigzag_encode(lo - plon)) + _varint(_zigzag_encode(la - plat))
            plat, plon = la, lo
        parts.append(bytes(buf))
        offsets.append(offsets[-1] + len(buf))
    return offsets, b"".join(parts)


def encode_graph(version, *, nodes, edges, names, geoms=()):
    """Test-only SZRG v2–v5 encoder mirroring swift/MCPZimKit/SZRGGraph.swift.

    ``edges`` items are (src, dst, dist_m, speed_kmh, name_idx, geom_idx), with
    geom_idx -1 for "no geometry". Returns (graph_bin, graph_geoms_bin_or_None).
    """
    bucket = [[] for _ in nodes]
    for src, dst, dist_m, speed, name_idx, geom_idx in edges:
        bucket[src].append((dst, int(round(dist_m * 10)), speed, name_idx, geom_idx))
    adj, flat = [0], []
    for b in bucket:
        flat.extend(b)
        adj.append(len(flat))
    geom_offsets, geom_blob = _geom_blob(geoms)
    name_offsets, name_parts = [0], []
    for s in names:
        enc = s.encode("utf-8")
        name_parts.append(enc)
        name_offsets.append(name_offsets[-1] + len(enc))
    names_blob = b"".join(name_parts)

    inline_geom_bytes = 0 if version == 5 else len(geom_blob)
    out = bytearray(
        struct.pack(
            "<4s7I", b"SZRG", version, len(nodes), len(flat), len(geoms), inline_geom_bytes,
            len(names), len(names_blob),
        )
    )
    for lat, lon in nodes:
        out += struct.pack("<ii", int(round(lat * 1e7)), int(round(lon * 1e7)))
    out += struct.pack(f"<{len(adj)}I", *adj)
    for dst, dist_dm, speed, name_idx, geom_idx in flat:
        if version == 2:
            g24 = 0xFFFFFF if geom_idx < 0 else geom_idx
            out += struct.pack("<IIII", dst, dist_dm, (speed << 24) | g24, name_idx)
        else:
            g32 = 0xFFFFFFFF if geom_idx < 0 else geom_idx
            out += struct.pack("<IIII", dst, (speed << 24) | dist_dm, g32, name_idx)
            if version >= 4:
                out += struct.pack("<I", 0x15)  # class/access word, ignored by the router
    companion = None
    if version == 5:
        companion = (
            struct.pack("<4s3I", b"SZGM", 1, len(geoms), len(geom_blob))
            + struct.pack(f"<{len(geom_offsets)}I", *geom_offsets)
            + geom_blob
        )
    else:
        out += struct.pack(f"<{len(geom_offsets)}I", *geom_offsets) + geom_blob
    out += struct.pack(f"<{len(name_offsets)}I", *name_offsets) + names_blob
    return bytes(out), companion


def _curvy_graph():
    """A -> B along a road with a bend (geometry 0), B -> C straight, plus a
    slow A -> C shortcut the router must not prefer."""
    nodes = [(0.0, 0.0), (0.0, 0.01), (0.01, 0.01)]
    names = ["", "Bend Rd", "Main St", "Slow Ln"]
    d = haversine_m(0.0, 0.0, 0.0, 0.01)
    geoms = [[(0.0, 0.0), (0.002, 0.005), (0.0, 0.01)]]
    edges = [
        (0, 1, d, 60, 1, 0),
        (1, 2, d, 60, 2, -1),
        (0, 2, 2 * d, 10, 3, -1),
    ]
    return nodes, names, geoms, edges


def _encoded(version):
    nodes, names, geoms, edges = _curvy_graph()
    return encode_graph(version, nodes=nodes, edges=edges, names=names, geoms=geoms)


@pytest.mark.parametrize("version", [2, 3, 4, 5])
def test_every_supported_version_parses_and_routes_identically(version):
    blob, companion = _encoded(version)
    g = Graph.parse(blob, companion)
    assert (g.num_nodes, g.num_edges) == (3, 3)
    assert g.names[1:] == ["Bend Rd", "Main St", "Slow Ln"]
    route = astar(g, 0, 2)
    assert [r.name for r in route.roads] == ["Bend Rd", "Main St"]
    assert route.distance_m == pytest.approx(2 * haversine_m(0, 0, 0, 0.01), abs=0.2)
    # The bend's interior vertex comes from the geometry table (inline for
    # v2–v4, the SZGM companion for v5).
    assert any(abs(lat - 0.002) < 1e-9 for lat, _ in route.polyline)


def test_v3_distance_and_speed_share_one_word():
    g = Graph.parse(_encoded(3)[0])
    assert list(g.edge_speed_kmh) == [60, 10, 60]
    assert g.edge_dist_m[0] == pytest.approx(haversine_m(0, 0, 0, 0.01), abs=0.1)
    assert list(g.edge_geom_idx) == [0, -1, -1]


def test_v5_without_companion_routes_on_node_coordinates():
    route = astar(Graph.parse(_encoded(5)[0]), 0, 2)
    assert [r.name for r in route.roads] == ["Bend Rd", "Main St"]
    assert route.polyline == [(0.0, 0.0), (0.0, 0.01), (0.01, 0.01)]


def test_v5_with_mismatched_companion_still_routes(caplog):
    bad = struct.pack("<4s3I", b"SZGM", 1, 7, 0) + struct.pack("<8I", *([0] * 8))
    with caplog.at_level(logging.WARNING, logger="mcpzim.routing"):
        g = Graph.parse(_encoded(5)[0], bad)
    assert "graph-geoms.bin" in caplog.text
    assert [r.name for r in astar(g, 0, 2).roads] == ["Bend Rd", "Main St"]


def test_v5_header_must_not_carry_inline_geometry():
    blob = bytearray(_encoded(5)[0])
    struct.pack_into("<I", blob, 20, 4)  # geomBytes
    with pytest.raises(ValueError, match="geomBytes=0"):
        Graph.parse(bytes(blob))


def test_unsupported_version_is_named():
    blob = bytearray(_encoded(4)[0])
    struct.pack_into("<I", blob, 4, 6)
    with pytest.raises(ValueError, match="unsupported SZRG version 6"):
        Graph.parse(bytes(blob))


ADJ_AT = 32 + 8 * 3  # adjacency offsets follow the 3-node table
EDGES_AT = ADJ_AT + 4 * 4  # then the edge records


@pytest.mark.parametrize("version", [2, 4])
@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda b: struct.pack_into("<I", b, EDGES_AT, 99), "targets node 99"),
        (lambda b: struct.pack_into("<I", b, ADJ_AT + 4, 50), "adjacency offset out of range"),
        (lambda b: struct.pack_into("<I", b, ADJ_AT + 8, 0), "adjacency offset out of range"),
        (lambda b: struct.pack_into("<I", b, 8, 10**8), "truncated node table"),
        (lambda b: struct.pack_into("<I", b, 16, 4), "geometry count 4 exceeds edge count 3"),
    ],
)
def test_corrupt_graphs_fail_as_value_errors(version, mutate, message):
    blob = bytearray(_encoded(version)[0])
    mutate(blob)
    with pytest.raises(ValueError, match=message):
        Graph.parse(bytes(blob))


@pytest.mark.parametrize("version", [2, 3, 5])
def test_truncated_graph_is_a_value_error_not_struct_error(version):
    blob = _encoded(version)[0]
    for cut in (40, EDGES_AT + 10, len(blob) - 3):
        with pytest.raises(ValueError):
            Graph.parse(blob[:cut])


def test_astar_reports_corruption_instead_of_index_error():
    g = Graph.parse(_encoded(2)[0])
    g.edge_targets[0] = 1000
    with pytest.raises(ValueError, match="corrupt routing graph"):
        astar(g, 0, 2)
    g2 = Graph.parse(_encoded(2)[0])
    g2.adj_offsets[1] = 1000
    with pytest.raises(ValueError, match="corrupt routing graph"):
        astar(g2, 0, 2)
    with pytest.raises(ValueError, match="node index out of range"):
        astar(g2, 0, 17)


# -- chunked layout -----------------------------------------------------------


def _manifest(chunks, payload, *, sha=True):
    m = {
        "schema": 1,
        "total_bytes": len(payload),
        "chunks": [{"path": name, "bytes": len(data)} for name, data in chunks],
    }
    if sha:
        m["sha256"] = hashlib.sha256(payload).hexdigest()
    return json.dumps(m).encode()


def _split(payload, n=3, prefix="graph-chunk"):
    size = -(-len(payload) // n)
    return [(f"{prefix}-{i:04d}.bin", payload[i * size : (i + 1) * size]) for i in range(n)]


def test_reassemble_chunked_round_trip():
    payload = bytes(range(256)) * 5
    chunks = _split(payload)
    store = dict(chunks)
    assert bytes(reassemble_chunked(_manifest(chunks, payload), store.get)) == payload
    assert bytes(reassemble_chunked(_manifest(chunks, payload, sha=False), store.get)) == payload


def _drop_chunk(manifest, store):
    del store["graph-chunk-0001.bin"]
    return manifest


def _shorten_chunk(manifest, store):
    store["graph-chunk-0002.bin"] = b"x"
    return manifest


@pytest.mark.parametrize(
    "tamper, message",
    [
        (lambda m, s: {**m, "schema": 2}, "schema"),
        (lambda m, s: {**m, "total_bytes": m["total_bytes"] + 1}, "sum to"),
        (lambda m, s: {**m, "total_bytes": -1}, "total_bytes"),
        (lambda m, s: {**m, "total_bytes": True}, "total_bytes"),
        (lambda m, s: {**m, "chunks": m["chunks"] * 200}, "at most 256"),
        (lambda m, s: {**m, "chunks": [{"path": 3, "bytes": 1}]}, "malformed chunk"),
        (lambda m, s: {**m, "sha256": "0" * 64}, "sha256 mismatch"),
        (_drop_chunk, "missing"),
        (_shorten_chunk, "manifest says"),
    ],
)
def test_reassemble_chunked_rejects_torn_or_hostile_manifests(tamper, message):
    payload = bytes(range(256)) * 5
    chunks = _split(payload)
    store = dict(chunks)
    manifest = tamper(json.loads(_manifest(chunks, payload)), store)
    with pytest.raises(ValueError, match=message):
        reassemble_chunked(json.dumps(manifest).encode(), store.get)


def test_reassemble_chunked_rejects_non_json():
    with pytest.raises(ValueError, match="not valid JSON"):
        reassemble_chunked(b"\xff not json", lambda name: None)


class _Entry:
    def __init__(self, data):
        self.is_redirect = False
        self._data = data

    def get_item(self):
        return SimpleNamespace(content=self._data)


class _Archive:
    def __init__(self, files):
        self.files = files

    def get_entry_by_path(self, path):
        if path not in self.files:
            raise KeyError(path)
        return _Entry(self.files[path])


def _zim(files, name="streetzim_test.zim"):
    return SimpleNamespace(path=Path("/nonexistent") / name, lock=threading.Lock(), archive=_Archive(files))


def _chunked_files(data, prefix):
    chunks = _split(data, prefix=prefix)
    files = {f"routing-data/{name}": part for name, part in chunks}
    files[f"routing-data/{prefix}-manifest.json"] = _manifest(chunks, data)
    return files


def test_router_cache_loads_a_chunked_v5_graph_and_chunked_companion():
    blob, companion = _encoded(5)
    files = {**_chunked_files(blob, "graph-chunk"), **_chunked_files(companion, "graph-geoms-chunk")}
    g = RouterCache().graph_for(_zim(files))
    route = astar(g, 0, 2)
    assert [r.name for r in route.roads] == ["Bend Rd", "Main St"]
    assert any(abs(lat - 0.002) < 1e-9 for lat, _ in route.polyline)


def test_router_cache_loads_a_single_entry_v5_companion():
    blob, companion = _encoded(5)
    files = {"routing-data/graph.bin": blob, "routing-data/graph-geoms.bin": companion}
    route = astar(RouterCache().graph_for(_zim(files)), 0, 2)
    assert any(abs(lat - 0.002) < 1e-9 for lat, _ in route.polyline)


def test_router_cache_reports_a_torn_chunked_graph_as_corrupt():
    blob = _encoded(4)[0]
    files = _chunked_files(blob, "graph-chunk")
    del files["routing-data/graph-chunk-0002.bin"]
    with pytest.raises(ValueError, match="corrupt routing graph in streetzim_test.zim: chunk .* missing"):
        RouterCache().graph_for(_zim(files))


def test_router_cache_without_any_graph_says_what_is_missing():
    with pytest.raises(ValueError, match="no route data in streetzim_test.zim"):
        RouterCache().graph_for(_zim({"routing-data/graph.json": b"{}"}))


# -- coverage / snap limit ------------------------------------------------------


def test_plan_route_rejects_endpoints_outside_the_map():
    g = Graph.parse(_encoded(2)[0])
    zim = _zim({}, name="streetzim_square.zim")

    ok = plan_route(zim, g, 0.001, 0.0, 0.0101, 0.0101)
    assert ok is not None and ok.origin == (0.001, 0.0)

    with pytest.raises(OutsideCoverageError) as far_origin:
        plan_route(zim, g, 40.0, 60.0, 0.01, 0.01)
    assert far_origin.value.endpoint == "origin"
    assert "outside the area covered by streetzim_square.zim" in str(far_origin.value)

    with pytest.raises(OutsideCoverageError) as far_dest:
        plan_route(zim, g, 0.0, 0.0, 4.5, 0.0)  # ~500 km north
    assert far_dest.value.endpoint == "destination"
    assert far_dest.value.snap_m > MAX_SNAP_M

    # Just inside the limit still routes from the nearest road.
    lat_inside = (MAX_SNAP_M - 500) / 111_195.0
    assert plan_route(zim, g, -lat_inside, 0.0, 0.01, 0.01) is not None


def test_nearest_node_wraps_the_antimeridian():
    # 179.9995 and -179.999 are ~160 m apart; 179.0 is ~106 km away. The
    # grid is keyed on raw longitude, so the wrap needs its own search —
    # without it the 25 km snap limit called this point "outside the map".
    from mcpzim.routing import snap

    blob = encode_graph_v2(nodes=[(-17.0, -179.999), (-17.0, 179.0)], edges=[], names=[""])
    g = Graph.parse(blob)
    assert g.nearest_node(-17.0, 179.9995) == 0
    assert g.nearest_node(-17.0, 179.1) == 1
    assert snap(g, "origin", -17.0, 179.9995) == 0


def test_router_cache_remembers_a_graph_that_failed_to_load(monkeypatch):
    from pathlib import Path

    from mcpzim import routing

    reads = []

    def broken_read(zim):
        reads.append(zim)
        return b"SZRG" + b"\x00" * 4  # too short to parse

    monkeypatch.setattr(routing, "_read_graph_bin", broken_read)

    class _Zim:
        path = Path("/nonexistent/broken.zim")

    cache = routing.RouterCache()
    for _ in range(3):
        with pytest.raises(ValueError, match="broken.zim"):
            cache.graph_for(_Zim())
    assert len(reads) == 1


def test_point_beside_a_long_road_far_from_any_junction_is_refused():
    # Distance is measured to junctions. Routing this point from the far
    # junction would report a wrong (here 0 m) trip, so it is refused.
    from mcpzim.routing import OutsideCoverageError, plan_route

    nodes = [(0.0, 0.0), (0.0, 0.7194)]
    edges = [(0, 1, 80_000.0, 100, 1), (1, 0, 80_000.0, 100, 1)]
    g = Graph.parse(encode_graph_v2(nodes=nodes, edges=edges, names=["", "Stuart Hwy"]))
    with pytest.raises(OutsideCoverageError):
        plan_route(None, g, 0.001, 0.3597, 0.0, 0.7194)


def test_route_speeds_are_clamped_like_the_swift_router():
    from mcpzim.routing import MAX_ROUTE_SPEED_KMH

    g = Graph.parse(encode_graph_v2(nodes=[(0.0, 0.0), (0.0, 0.1)], edges=[(0, 1, 14_000.0, 255, 0)], names=[""]))
    route = astar(g, 0, 1)
    assert route.duration_s == pytest.approx(14_000 * 3.6 / MAX_ROUTE_SPEED_KMH, abs=0.5)


def test_antimeridian_search_is_skipped_for_maps_that_do_not_cross_it():
    # New Zealand reaches 178°E but never -179°: no wrapped search.
    g = Graph.parse(encode_graph_v2(nodes=[(-41.0, 174.0), (-37.0, 178.5)], edges=[], names=[""]))
    assert g.nearest_node(-37.0, 178.4) == 1
    assert not g._reaches_opposite_meridian(178.4)
