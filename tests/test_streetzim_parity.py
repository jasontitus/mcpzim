"""Differential tests against streetzim's own reference router.

Every graph here was built by streetzim's current builder
(``tests/fixtures/streetzim/generate.py``: ``extract_routing_graph`` then
``build_spatial`` with the resolved turn restrictions), and every expected
answer is what streetzim's reference implementation returned for it:
``SpatialGraph.nearest_node`` for the snapped endpoints,
``spatial_astar.find_route_spatial`` for spatial routes (turn restrictions,
U-turn penalty) and ``astar.find_route`` for monolithic ones. mcpzim must
reproduce node sequences exactly and durations to the last bit, on both the
monolithic ``graph.bin`` and the SZCI v3 / SZRC v2 cells.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from mcpzim.routing import (
    EDGE_NO_MOTOR,
    Graph,
    OutsideCoverageError,
    RouterCache,
    astar,
    haversine_m,
    plan_route,
)
from mcpzim.spatial import (
    MAX_TURN_PATH,
    RouteSearchExhausted,
    SpatialGraph,
    UnsupportedSpatialFormat,
    dest_component_closed,
    find_route_spatial,
    route_spatial,
)
from tests.test_routing import _zim

FIXTURES = Path(__file__).parent / "fixtures" / "streetzim"
CASES = sorted(p.name for p in FIXTURES.iterdir() if (p / "expected.json").is_file())


def _expected(case):
    return json.loads((FIXTURES / case / "expected.json").read_text())


def _cells(case):
    d = FIXTURES / case / "cells"
    return {int(p.stem.split("-")[-1]): p.read_bytes() for p in d.glob("graph-cell-*.bin")}


def _index(case):
    return (FIXTURES / case / "cells" / "graph-cells-index.bin").read_bytes()


def _spatial(case, **kw):
    cells = _cells(case)
    return SpatialGraph(_index(case), cells.get, **kw)


def _mono(case):
    return Graph.parse((FIXTURES / case / "graph.bin").read_bytes())


QUERIES = [(case, name) for case in CASES for name in sorted(_expected(case)["queries"])]


def _ids(param):
    return f"{param[0]}:{param[1]}"


@pytest.fixture(scope="module")
def graphs():
    return {case: (_mono(case), _spatial(case), _expected(case)) for case in CASES}


def test_fixtures_cover_what_the_router_must_get_right(graphs):
    """The fixture set exercises each rule at least once (so a regeneration
    that lost one would be caught here, not silently pass)."""
    restricted = snapped_away = long_pairs = unreachable = 0
    for g, _sg, exp in graphs.values():
        assert exp["generator"] == "tests/fixtures/streetzim/generate.py"
        for q in exp["queries"].values():
            restricted += q["restricted"]
            snapped_away += (q["raw_spatial_origin"] != q["spatial_origin"]) + (
                q["raw_spatial_dest"] != q["spatial_dest"]
            )
            if q["spatial"] and q["spatial"]["dist_m"] > 20_000:
                long_pairs += 1
            unreachable += q["spatial"] is None and q["mono"] is not None
    assert restricted >= 5 and snapped_away >= 3 and long_pairs >= 2 and unreachable >= 2
    town = graphs["town"][2]
    assert len(town["restrictions"]) == 3 and any(len(p) == 4 for _f, p in town["restrictions"])  # a via way
    # Footway / steps / pedestrian ways and one-way contraflow records (speed 0) are in the graph.
    g = graphs["town"][0]
    assert any(f & EDGE_NO_MOTOR for f in g.edge_flags)
    assert any(s == 0 for s in g.edge_speed_kmh)
    # Across the antimeridian streetzim joins the two road ends into one vertex.
    am = graphs["antimeridian"][0]
    assert am.num_nodes == 7 and any(abs(lon) == 180.0 for lon in am.lon)


@pytest.mark.parametrize("param", QUERIES, ids=_ids)
def test_monolithic_snap_and_route_match_streetzim(graphs, param):
    case, name = param
    g, _sg, exp = graphs[case]
    q = exp["queries"][name]
    olat, olon, dlat, dlon = q["query"]
    assert g.snap_node(olat, olon, "origin") == q["mono_origin"]
    assert g.snap_node(dlat, dlon, "dest") == q["mono_dest"]
    route = astar(g, q["mono_origin"], q["mono_dest"])
    want = q["mono"]
    if want is None:
        assert route is None
        return
    assert route.node_sequence == want["nodes"]
    assert route.duration_s == want["time_s"]
    assert route.distance_m == pytest.approx(want["dist_m"], abs=1e-6)
    assert route.turn_restrictions is False


@pytest.mark.parametrize("param", QUERIES, ids=_ids)
def test_spatial_snap_and_route_match_streetzim(graphs, param):
    case, name = param
    _g, sg, exp = graphs[case]
    q = exp["queries"][name]
    olat, olon, dlat, dlon = q["query"]
    assert sg.snap_node(olat, olon, "origin") == q["spatial_origin"]
    assert sg.snap_node(dlat, dlon, "dest") == q["spatial_dest"]
    route = find_route_spatial(sg, q["spatial_origin"], q["spatial_dest"])
    want = q["spatial"]
    if want is None:
        assert route is None
        return
    assert route.node_sequence == want["nodes"]
    assert route.duration_s == want["time_s"]
    assert route.distance_m == pytest.approx(want["dist_m"], abs=1e-6)


@pytest.mark.parametrize("param", QUERIES, ids=_ids)
def test_plan_route_end_to_end_matches_streetzim(graphs, param):
    """Coordinates in, route out: snap (origin and destination rules), the
    snap limit, A*, on both layouts."""
    case, name = param
    g, sg, exp = graphs[case]
    q = exp["queries"][name]
    for graph, kind in ((g, "mono"), (sg, "spatial")):
        route = plan_route(None, graph, *q["query"])
        want = q[kind]
        if want is None:
            assert route is None, kind
            continue
        assert route.node_sequence == want["nodes"], kind
        assert route.duration_s == want["time_s"], kind
        assert route.origin == tuple(q["query"][:2])
        assert route.snapped_origin == graph.node_latlon(want["nodes"][0])
        assert route.snapped_destination == graph.node_latlon(want["nodes"][-1])
        d = route.to_dict()
        # Spatial only, and only when a cell the search expanded carries
        # restrictions: certainly so if one the route runs through does.
        if kind == "mono" or not exp["restrictions"]:
            assert d["turn_restrictions"] is False
        elif any(graph.cell(graph.cell_of_node(n)).turns for n in want["nodes"]):
            assert d["turn_restrictions"] is True
        assert all(-180.0 <= lon <= 180.0 for _lat, lon in d["polyline"])
        assert d["polyline"][0] == [round(v, 7) for v in graph.node_latlon(want["nodes"][0])]
        assert d["polyline"][-1] == [round(v, 7) for v in graph.node_latlon(want["nodes"][-1])]


def test_routes_only_drive_drivable_edges(graphs):
    """Every step of every expected route has a car-usable edge (speed > 0,
    not closed to motor vehicles): footways, steps and one-ways' contraflow
    records are never driven."""
    for case, (g, _sg, exp) in graphs.items():
        for q in exp["queries"].values():
            if not q["mono"]:
                continue
            seq = q["mono"]["nodes"]
            for a, b in zip(seq, seq[1:]):
                assert any(
                    g.edge_targets[e] == b and g.edge_speed_kmh[e] and not g.edge_flags[e] & EDGE_NO_MOTOR
                    for e in range(g.adj_offsets[a], g.adj_offsets[a + 1])
                ), (case, a, b)


@pytest.mark.parametrize("case", CASES)
def test_spatial_routes_survive_cell_eviction(case):
    """A one-byte cell budget evicts on every miss; routes don't change."""
    exp = _expected(case)
    sg = _spatial(case, max_resident_bytes=1)
    for q in exp["queries"].values():
        route = find_route_spatial(sg, q["spatial_origin"], q["spatial_dest"])
        assert (route is None) == (q["spatial"] is None)
        if route is not None:
            assert route.node_sequence == q["spatial"]["nodes"]
        assert len(sg._cells) <= 1
    if exp["num_cells"] > 1:
        assert sg.cell_loads > exp["num_cells"]


def test_restriction_free_spatial_search_is_the_monolithic_one(graphs):
    for _g, sg, exp in graphs.values():
        to_mono = exp["spatial_to_mono"]
        for q in exp["queries"].values():
            free = find_route_spatial(sg, q["spatial_origin"], q["spatial_dest"], turn_restrictions=False)
            if q["mono"] is None:
                assert free is None
                continue
            assert [to_mono[n] for n in free.node_sequence] == q["mono"]["nodes"]
            assert free.duration_s == q["mono"]["time_s"]


def test_long_pair_takes_the_motorway(graphs):
    _g, sg, exp = graphs["town"]
    for name in ("long_pair", "long_pair_reverse"):
        route = plan_route(None, sg, *exp["queries"][name]["query"])
        assert "A8" in [r.name for r in route.roads]
        assert route.distance_m > 25_000
        assert route.duration_s == pytest.approx(sum(r.duration_s for r in route.roads))


def test_antimeridian_route_crosses_and_stays_in_range(graphs):
    g, sg, exp = graphs["antimeridian"]
    q = exp["queries"]["across_east"]["query"]
    for graph in (g, sg):
        route = plan_route(None, graph, *q)
        assert route.distance_m == pytest.approx(exp["queries"]["across_east"]["mono"]["dist_m"])
        lons = [lon for _lat, lon in route.polyline]
        assert min(lons) < -179.99 and max(lons) > 179.99  # both sides
        # A tap a few metres from the joined vertex, on the -180 side, snaps to it.
        node = graph.snap_node(-16.80002, -179.99998, "origin")
        assert abs(graph.node_latlon(node)[1]) == 180.0


# -- RouterCache, ZIM layouts ---------------------------------------------------


def _spatial_files(case):
    files = {"routing-data/graph-cells-index.bin": _index(case)}
    for cid, data in _cells(case).items():
        files[f"routing-data/graph-cell-{cid:05d}.bin"] = data
    return files


def test_router_cache_prefers_the_spatial_layout():
    files = _spatial_files("town")
    files["routing-data/graph.bin"] = (FIXTURES / "town" / "graph.bin").read_bytes()
    g = RouterCache().graph_for(_zim(files))
    assert isinstance(g, SpatialGraph)
    q = _expected("town")["queries"]["no_left_turn"]
    assert plan_route(None, g, *q["query"]).duration_s == q["spatial"]["time_s"]


def test_router_cache_spatial_only_zim():
    g = RouterCache().graph_for(_zim(_spatial_files("random-12")))
    assert isinstance(g, SpatialGraph) and g.num_cells == 4


def _legacy_index(version):
    blob = bytearray(_index("town"))
    struct.pack_into("<I", blob, 4, version)
    return bytes(blob)


def test_legacy_spatial_index_falls_back_to_graph_bin():
    files = {
        "routing-data/graph-cells-index.bin": _legacy_index(2),
        "routing-data/graph.bin": (FIXTURES / "town" / "graph.bin").read_bytes(),
    }
    assert isinstance(RouterCache().graph_for(_zim(files)), Graph)


def test_legacy_spatial_index_alone_is_reported():
    with pytest.raises(UnsupportedSpatialFormat, match="SZCI v1 is not supported"):
        SpatialGraph(_legacy_index(1), lambda cid: None)
    with pytest.raises(ValueError, match="SZCI v1 is not supported"):
        RouterCache().graph_for(_zim({"routing-data/graph-cells-index.bin": _legacy_index(1)}))


def test_missing_cell_fails_as_a_value_error():
    files = _spatial_files("town")
    del files["routing-data/graph-cell-00001.bin"]
    g = RouterCache().graph_for(_zim(files))
    q = _expected("town")["queries"]["long_pair"]["query"]
    with pytest.raises(ValueError, match="routing cell 1 is missing from streetzim_test.zim"):
        plan_route(None, g, *q)


def test_snap_limit_still_applies_to_spatial_graphs():
    sg = _spatial("town")
    with pytest.raises(OutsideCoverageError) as exc:
        plan_route(None, sg, 44.5, 7.4, 43.7, 7.4)
    assert exc.value.endpoint == "origin" and exc.value.snap_m > 25_000


# -- hostile spatial input ------------------------------------------------------


def _mutated_index(mutate):
    blob = bytearray(_index("town"))
    mutate(blob)
    return bytes(blob)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda b: b.__setitem__(slice(0, 4), b"XXXX"), "bad magic"),
        (lambda b: struct.pack_into("<I", b, 8, 10**6), "cells hold 56 nodes"),
        (lambda b: struct.pack_into("<I", b, 24, 10**6), "cells for"),
        (lambda b: struct.pack_into("<I", b, 24, 9), "truncated cell table|start at|starts at"),
        (lambda b: struct.pack_into("<i", b, 28, 0), "cell scale"),
        (lambda b: struct.pack_into("<I", b, 32 + 8, 3), "cell 0 starts at node 3"),
        (lambda b: struct.pack_into("<I", b, 32 + 12, 0), "cell 0 is empty"),
        (lambda b: struct.pack_into("<I", b, 32 + 16, 10**6), "edges"),
        (lambda b: struct.pack_into("<I", b, 20, 10**7), "truncated names blob"),
        (lambda b: b.__delitem__(slice(100, None)), "truncated"),
    ],
)
def test_corrupt_spatial_index_is_a_value_error(mutate, message):
    with pytest.raises(ValueError, match=message):
        SpatialGraph(_mutated_index(mutate), lambda cid: None)


def _cell_with_turns():
    cells = _cells("town")
    sg = SpatialGraph(_index("town"), cells.get)
    for cid, data in cells.items():
        if sg.cell(cid).turns:
            return cid, data
    raise AssertionError("no cell carries restrictions")


def _mutated_cell(mutate):
    cid, data = _cell_with_turns()
    blob = bytearray(data)
    mutate(blob)
    cells = _cells("town")
    cells[cid] = bytes(blob)
    return cid, SpatialGraph(_index("town"), cells.get)


def _sztr_at(blob):
    return bytes(blob).index(b"SZTR")


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda b: b.__setitem__(slice(0, 4), b"SZRX"), "bad magic"),
        (lambda b: struct.pack_into("<I", b, 4, 1), "SZRC v1 cells are not supported"),
        (lambda b: struct.pack_into("<I", b, 8, 77), "says it is cell 77"),
        (lambda b: struct.pack_into("<I", b, 12, 999), "the index says"),
        (lambda b: struct.pack_into("<I", b, 24, 10**6), "truncated cell geometry blob"),
        (lambda b: b.__delitem__(slice(40, None)), "truncated"),
        # first edge target, after header + coords + adjacency
        (lambda b: struct.pack_into(
            "<I", b, 28 + 8 * struct.unpack_from("<I", b, 12)[0] + 4 * (struct.unpack_from("<I", b, 12)[0] + 1),
            10**6), "targets node 1000000"),
        (lambda b: struct.pack_into("<I", b, 28 + 8 * struct.unpack_from("<I", b, 12)[0] + 4, 10**6),
         "cell adjacency offset out of range"),
        (lambda b: struct.pack_into("<I", b, _sztr_at(b) + 8, 10**6), "truncated turn-restriction"),
        (lambda b: b.__delitem__(slice(len(b) - 2, None)), "truncated turn-restriction"),
        (lambda b: struct.pack_into("<I", b, len(b) - 4, 10**6), "names node 1000000"),
    ],
)
def test_corrupt_cell_is_a_value_error(mutate, message):
    cid, sg = _mutated_cell(mutate)
    with pytest.raises(ValueError, match=f"corrupt routing cell {cid}.*{message}|{message}"):
        sg.cell(cid)


def test_unknown_sztr_version_is_ignored_like_the_reference():
    cid, sg = _mutated_cell(lambda b: struct.pack_into("<I", b, _sztr_at(b) + 4, 2))
    assert sg.cell(cid).turns == []


def _with_trailer(records):
    """The town's restriction cell with its SZTR trailer replaced by ``records``
    [(flags, path)]."""
    cid, data = _cell_with_turns()
    blob = data[: _sztr_at(data)]
    offsets, pool = [0], []
    for _f, path in records:
        pool.extend(path)
        offsets.append(len(pool))
    r = len(records)
    flags = bytes(f for f, _p in records) + bytes(-r % 4)
    blob += b"SZTR" + struct.pack("<3I", 1, r, len(pool))
    blob += struct.pack(f"<{r + 1}I", *offsets) + flags + struct.pack(f"<{len(pool)}I", *pool)
    cells = _cells("town")
    cells[cid] = blob
    return cid, SpatialGraph(_index("town"), cells.get)


def _cell_nodes(sg, cid):
    base = sg.index.base_node[cid]
    return base, base + sg.index.node_count[cid]


def _unrestricted(q):
    """The town route for ``q`` with the restriction cell's trailer emptied."""
    _cid, sg = _with_trailer([])
    return find_route_spatial(sg, q["spatial_origin"], q["spatial_dest"]).node_sequence


def test_short_restriction_paths_bind_no_one_and_do_not_crash():
    q = _expected("town")["queries"]["no_left_turn"]
    want = _unrestricted(q)
    lo, _hi = _cell_nodes(_spatial("town"), _cell_with_turns()[0])
    for records in ([(6, ())], [(6, (lo,))], [(6, (lo, lo + 1))], [(6, ()), (6, (lo,))]):
        cid, sg = _with_trailer(records)
        assert sg.cell(cid).turn_roots() == {}
        route = find_route_spatial(sg, q["spatial_origin"], q["spatial_dest"])
        assert route.node_sequence == want  # nothing restricts it


def test_hostile_restriction_paths_are_ignored_not_quadratic():
    """A restriction looping a-b-a-b... (or longer than any real one) once
    made the search quadratic in its length; such records now bind no one."""
    q = _expected("town")["queries"]["no_left_turn"]
    want = _unrestricted(q)
    a, b = want[0], want[1]
    loop = (a, b) * 4000
    long_path = tuple(want) * (MAX_TURN_PATH // len(want) + 1)
    repeat = (a, a, b)
    cid, sg = _with_trailer([(6, loop), (6, long_path), (6, repeat)])
    assert [f for f, _p in sg.cell(cid).turns] == [0, 0, 0]
    route = find_route_spatial(sg, q["spatial_origin"], q["spatial_dest"])
    assert route.node_sequence == want


def test_restriction_memory_is_counted_against_the_cache_budget():
    q = _expected("town")["queries"]["no_left_turn"]
    path = tuple(_unrestricted(q)[:3])
    cid, sg = _with_trailer([(6, path)] * 2000)
    _cid2, lean = _with_trailer([(6, path)])
    assert sg.cell(cid).nbytes - lean.cell(cid).nbytes >= 40 * 5 * 1999


def test_exhausted_search_budget_is_reported_not_swept():
    q = _expected("town")["queries"]["long_pair"]
    sg = _spatial("town")
    with pytest.raises(RouteSearchExhausted, match="gave up"):
        route_spatial(sg, q["spatial_origin"], q["spatial_dest"],
                      budgets={"optimal": 2, "weighted": 2, "greedy": 2})
    # The reference router's own budget: None past max_pops.
    assert find_route_spatial(sg, q["spatial_origin"], q["spatial_dest"], max_pops=2) is None
    route = route_spatial(sg, q["spatial_origin"], q["spatial_dest"])
    assert route.node_sequence == q["spatial"]["nodes"]


@pytest.mark.parametrize("param", QUERIES, ids=_ids)
def test_pocket_check_never_closes_a_reachable_destination(graphs, param):
    case, name = param
    _g, sg, exp = graphs[case]
    q = exp["queries"][name]
    o, d = q["spatial_origin"], q["spatial_dest"]
    closed = dest_component_closed(sg, o, d)
    if q["spatial"] is not None:
        assert closed is False
        return
    # No route: tiny budgets end as "no route" (a closed pocket) or as an
    # exhausted search, never as a route; the default budgets prove it.
    try:
        assert route_spatial(sg, o, d, budgets={"optimal": 1, "weighted": 1, "greedy": 1}) is None
    except RouteSearchExhausted:
        assert not closed  # a closed pocket answers before any budget runs out
    assert route_spatial(sg, o, d) is None


# -- end to end through a real ZIM ------------------------------------------------


def test_server_routes_on_a_spatial_only_streetzim(tmp_path):
    pytest.importorskip("libzim.writer")
    from libzim.writer import Creator

    from mcpzim.library import scan_paths
    from mcpzim.server import build_server
    from tests.test_server_e2e import _call, _Item, _metadata

    path = tmp_path / "streetzim_town.zim"
    with Creator(str(path)) as c:
        c.set_mainpath("index.html")
        c.add_item(_Item("index.html", "Map", "<html><body>map</body></html>"))
        c.add_item(_Item("map-config.json", "cfg", "{}", mime="application/json", front=False))
        for entry, data in _spatial_files("town").items():
            c.add_item(_Item(entry, entry, data, mime="application/octet-stream", front=False))
        _metadata(c, Name="streetzim_town", Title="Town", Tags="streetzim")
    library = scan_paths([path])
    assert [z.info.has_routing for z in library] == [True]
    server = build_server(library)
    exp = _expected("town")["queries"]
    q = exp["no_left_turn"]
    out = _call(server, "plan_driving_route", origin_lat=q["query"][0], origin_lon=q["query"][1],
                dest_lat=q["query"][2], dest_lon=q["query"][3], include_polyline=True)
    assert out["zim"] == "streetzim_town.zim"
    assert out["duration_s"] == round(q["spatial"]["time_s"], 1)
    assert out["duration_s"] > round(q["mono"]["time_s"], 1)  # the banned left turn costs a detour
    assert out["turn_restrictions"] is True
    assert out["origin_node"] == q["spatial_origin"] and out["destination_node"] == q["spatial_dest"]
    assert set(out["snapped_origin"]) == {"lat", "lon"}
    assert haversine_m(out["polyline"][0][0], out["polyline"][0][1], *q["query"][:2]) < 50
    # The tiny service fragment beside the grid is not where the route starts.
    f = exp["fragment_snap"]
    out = _call(server, "plan_driving_route", origin_lat=f["query"][0], origin_lon=f["query"][1],
                dest_lat=f["query"][2], dest_lon=f["query"][3])
    assert out["origin_node"] == f["spatial_origin"] != f["raw_spatial_origin"]
