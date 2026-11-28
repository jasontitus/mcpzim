"""Regenerate the streetzim routing fixtures and their oracle answers.

NOT imported by the test suite. Needs a streetzim checkout and pyosmium:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/path/to/streetzim \
        /path/to/python-with-osmium-and-numpy tests/fixtures/streetzim/generate.py

For every case below it writes a tiny OSM extract with ``osmium.SimpleWriter``,
builds it with streetzim's current builder (``extract_routing_graph``, which
also resolves the turn-restriction relations), and writes

* ``<case>/graph.bin``          -- the monolithic SZRG v4 graph,
* ``<case>/cells/``             -- ``build_spatial(..., cell_scale=10,
                                   restrictions=...)``: the SZCI v3 index and
                                   the SZRC v2 cells (with SZTR trailers),
* ``<case>/expected.json``      -- what streetzim's reference implementation
                                   answers for each query: the snapped nodes
                                   (``SpatialGraph.nearest_node``, origin and
                                   destination rules), the spatial route with
                                   turn restrictions
                                   (``spatial_astar.find_route_spatial``) and
                                   the monolithic route
                                   (``astar.find_route``, no restrictions:
                                   graph.bin carries none).

Monolithic and spatial graphs number nodes differently; ``expected.json``
gives both numberings for every snapped node and route.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import osmium

from streetzim.routing import restrictions as tr
from streetzim.routing.astar import find_route
from streetzim.routing.build import extract_routing_graph
from streetzim.routing.reader import load_from_file
from streetzim.routing.spatial import build_spatial, spatial_graph_from_memory
from streetzim.routing.spatial_astar import find_route_spatial

HERE = Path(__file__).resolve().parent


class Osm:
    """A small OSM extract: nodes by name, ways, restriction relations."""

    def __init__(self):
        self.nodes: dict[str, tuple[float, float]] = {}   # name -> (lat, lon)
        self.ways: list[tuple[str, list[str], dict]] = []
        self.relations: list[tuple[dict, list[tuple[str, str, str]]]] = []

    def node(self, name, lat, lon):
        assert name not in self.nodes, name
        self.nodes[name] = (round(lat, 7), round(lon, 7))
        return name

    def way(self, wname, nodes, **tags):
        assert all(n in self.nodes for n in nodes), (wname, nodes)
        self.ways.append((wname, list(nodes), tags))
        return wname

    def restriction(self, kind, frm, via, to):
        """`via` is a node name, or a list of way names (via ways)."""
        members = [("w", frm, "from")]
        if isinstance(via, str):
            members.append(("n", via, "via"))
        else:
            members.extend(("w", w, "via") for w in via)
        members.append(("w", to, "to"))
        self.relations.append(({"restriction": kind}, members))

    def write(self, path):
        nid = {k: i + 1 for i, k in enumerate(self.nodes)}
        wid = {w[0]: 1000 + i for i, w in enumerate(self.ways)}
        with osmium.SimpleWriter(str(path)) as wr:
            for k, (lat, lon) in self.nodes.items():
                wr.add_node(osmium.osm.mutable.Node(id=nid[k], location=(lon, lat), version=1))
            for name, ns, tags in self.ways:
                wr.add_way(osmium.osm.mutable.Way(id=wid[name], nodes=[nid[n] for n in ns],
                                                  tags=tags, version=1))
            for i, (tags, members) in enumerate(self.relations):
                ms = [(t, (nid if t == "n" else wid)[m], role) for t, m, role in members]
                wr.add_relation(osmium.osm.mutable.Relation(
                    id=50_000 + i, members=ms, tags={"type": "restriction", **tags}, version=1))


# ---------------------------------------------------------------------------
# cases
# ---------------------------------------------------------------------------

def town():
    """A 6x6 street grid straddling four 0.1-degree cells, with a one-way
    row, a footway diagonal and steps the car must not take, a footway-only
    plaza and a tiny service-road fragment the snapper must not pick, a
    one-way spur ending in a sink (destination rule), three turn
    restrictions (via node no_left_turn, only_straight_on, a via-way
    no_right_turn), and a motorway / primary pair to a second town 28 km
    east (the long pair, several cells)."""
    o = Osm()
    lat0, lon0, step = 43.695, 7.395, 0.002
    G = {}
    for y in range(6):
        for x in range(6):
            G[x, y] = o.node(f"g{x}{y}", lat0 + y * step, lon0 + x * step)
    for y in range(6):
        for x in range(5):
            tags = {"highway": "residential", "name": f"Row {y} Street"}
            if y == 2:
                tags["oneway"] = "yes"          # eastbound only
            if y == 0:
                tags["highway"] = "tertiary"
            o.way(f"h{x}{y}", [G[x, y], G[x + 1, y]], **tags)
    for x in range(6):
        for y in range(5):
            tags = {"highway": "residential", "name": f"Column {x} Avenue"}
            if x in (3, 4):
                tags["highway"] = "secondary"
            o.way(f"v{x}{y}", [G[x, y], G[x, y + 1]], **tags)
    # A footway diagonal (with a bend) and steps: never for cars.
    o.node("fd", lat0 + 1.6 * step, lon0 + 1.4 * step)
    o.way("diag", [G[0, 0], "fd", G[3, 3]], highway="footway", name="Diagonal Walk")
    o.way("stairs", [G[1, 5], G[4, 2]], highway="steps")
    # A footway-only plaza off the north-east corner.
    for i, (dy, dx) in enumerate(((0.8, 0.5), (1.1, 0.9), (0.7, 1.2))):
        o.node(f"p{i}", lat0 + (5 + dy) * step, lon0 + (5 + dx) * step)
    o.way("plaza", ["p0", "p1", "p2", "p0"], highway="pedestrian", name="Plaza")
    o.way("plaza_steps", [G[5, 5], "p0"], highway="steps")
    # A three-node service fragment, joined to nothing, west of the grid.
    for i in range(3):
        o.node(f"f{i}", lat0 + (2.5 + i * 0.4) * step, lon0 - 0.7 * step)
    o.way("fragment", ["f0", "f1", "f2"], highway="service")
    # A one-way spur east of g52, ending in a sink.
    o.node("k", lat0 + 2 * step, lon0 + 6.2 * step)
    o.way("spur", [G[5, 2], "k"], highway="service", oneway="yes", name="Drop-off Lane")
    # Turn restrictions.
    o.restriction("no_left_turn", "v32", G[3, 3], "h23")       # north on col 3, then west
    o.restriction("only_straight_on", "h14", G[2, 4], "h24")   # east on row 4 at g24
    o.restriction("no_right_turn", "v40", ["v41"], "h42")      # g40 -> g41 -> g42 -> g52
    # Second town, 28 km east, and two ways there.
    lat1, lon1 = 43.700, 7.750
    B = {}
    for y in range(3):
        for x in range(3):
            B[x, y] = o.node(f"b{x}{y}", lat1 + y * step, lon1 + x * step)
    for y in range(3):
        for x in range(2):
            o.way(f"bh{x}{y}", [B[x, y], B[x + 1, y]], highway="residential", name=f"Rue {y}")
    for x in range(3):
        for y in range(2):
            o.way(f"bv{x}{y}", [B[x, y], B[x, y + 1]], highway="residential", name=f"Avenue {x}")
    # Motorway: two carriageways with an exit half way, links at both ends.
    o.node("m0e", 43.6930, 7.4150)
    o.node("m0w", 43.6935, 7.4150)
    o.node("mme", 43.6930, 7.5800)
    o.node("mmw", 43.6935, 7.5800)
    o.node("m1e", 43.6990, 7.7400)
    o.node("m1w", 43.6995, 7.7400)
    for i, f in enumerate((0.25, 0.5, 0.75)):
        o.node(f"se{i}", 43.6928, 7.4150 + f * (7.58 - 7.415))
        o.node(f"sw{i}", 43.6937, 7.4150 + f * (7.58 - 7.415))
        o.node(f"te{i}", 43.6930 + f * 0.006, 7.58 + f * (7.74 - 7.58))
        o.node(f"tw{i}", 43.6935 + f * 0.006, 7.58 + f * (7.74 - 7.58))
    o.way("mot_e1", ["m0e", "se0", "se1", "se2", "mme"], highway="motorway", name="A8")
    o.way("mot_e2", ["mme", "te0", "te1", "te2", "m1e"], highway="motorway", name="A8")
    o.way("mot_w2", ["m1w", "tw2", "tw1", "tw0", "mmw"], highway="motorway", name="A8")
    o.way("mot_w1", ["mmw", "sw2", "sw1", "sw0", "m0w"], highway="motorway", name="A8")
    o.way("link_a_on", [G[5, 0], "m0e"], highway="motorway_link", oneway="yes")
    o.way("link_a_off", ["m0w", G[5, 1]], highway="motorway_link", oneway="yes")
    o.way("link_b_off", ["m1e", B[0, 0]], highway="motorway_link", oneway="yes")
    o.way("link_b_on", [B[0, 1], "m1w"], highway="motorway_link", oneway="yes")
    o.node("vil", 43.7300, 7.5800)
    o.way("exit_e", ["mme", "vil"], highway="trunk_link", oneway="yes")
    o.way("exit_w", ["vil", "mmw"], highway="trunk_link", oneway="yes")
    o.way("village", ["vil", "mme"], highway="trunk", oneway="-1", name="Village Road")
    # A slower primary road between the towns.
    o.node("pr1", 43.7200, 7.5000)
    o.node("pr2", 43.7250, 7.6500)
    o.way("primary", [G[5, 3], "pr1", "vil", "pr2", B[0, 2]], highway="primary", name="D6007")

    def at(name, dlat=0.0, dlon=0.0):
        lat, lon = o.nodes[name]
        return [round(lat + dlat, 7), round(lon + dlon, 7)]

    q = {
        "no_left_turn": at("g31") + at("g13"),
        "no_left_turn_reverse": at("g13") + at("g31"),
        "only_straight_on": at("g04") + at("g25"),
        "via_way_no_right": at("g40") + at("g53"),
        "one_way_row": at("g52") + at("g02"),
        "footway_shortcut": at("g00") + at("g33"),
        "steps_shortcut": at("g15") + at("g42"),
        "plaza_snap": at("p1") + at("g11"),
        "plaza_dest": at("g11") + at("p2", 0.0001, 0.0),
        "fragment_snap": at("f1") + at("g35"),
        "sink_dest": at("g00") + at("k"),
        "sink_origin": at("k") + at("g00"),
        "long_pair": at("g11", 0.0003, -0.0002) + at("b22", -0.0002, 0.0001),
        "long_pair_reverse": at("b11") + at("g44"),
        "same_point": at("g22") + at("g22", 0.00001, 0.0),
    }
    rnd = random.Random(2024)
    for i in range(8):
        q[f"random_{i}"] = [round(lat0 - 0.001 + rnd.random() * 0.012, 7),
                            round(lon0 - 0.001 + rnd.random() * 0.012, 7),
                            round(lat0 - 0.001 + rnd.random() * 0.012, 7),
                            round(lon0 - 0.001 + rnd.random() * 0.012, 7)]
    return o, q, None


CLASSES = ["residential"] * 6 + ["tertiary"] * 3 + ["secondary"] * 2 + ["service"] * 2 + [
    "footway", "steps", "path", "cycleway", "pedestrian", "living_street", "unclassified", "track"]


def random_grid(seed):
    """A 7x7 grid straddling a cell corner: random road classes (footway,
    steps, path, cycleway, pedestrian among them), one-ways both ways,
    access=no, missing streets, bends, and random via-node turn
    restrictions (no_* and only_*)."""
    rnd = random.Random(seed)
    o = Osm()
    W = H = 7
    lat0 = 43.7 - 3 * 0.0011 + rnd.uniform(-0.0004, 0.0004)
    lon0 = 7.4 - 3 * 0.0015 + rnd.uniform(-0.0004, 0.0004)
    for y in range(H):
        for x in range(W):
            o.node(f"n{x}_{y}", lat0 + y * 0.0011 + rnd.uniform(-0.0002, 0.0002),
                   lon0 + x * 0.0015 + rnd.uniform(-0.0002, 0.0002))
    segs = []      # (way name, a, b)
    for y in range(H):
        for x in range(W):
            for (x2, y2) in ((x + 1, y), (x, y + 1)):
                if x2 >= W or y2 >= H or rnd.random() < 0.08:
                    continue
                a, b = f"n{x}_{y}", f"n{x2}_{y2}"
                tags = {"highway": rnd.choice(CLASSES), "name": f"Street {rnd.randrange(12)}"}
                r = rnd.random()
                if r < 0.12:
                    tags["oneway"] = "yes"
                elif r < 0.17:
                    tags["oneway"] = "-1"
                if rnd.random() < 0.04:
                    tags["access"] = "no"
                nodes = [a, b]
                if rnd.random() < 0.3:
                    (la, loa), (lb, lob) = o.nodes[a], o.nodes[b]
                    mid = o.node(f"s{x}_{y}_{x2}_{y2}", (la + lb) / 2 + rnd.uniform(-0.0002, 0.0002),
                                 (loa + lob) / 2 + rnd.uniform(-0.0002, 0.0002))
                    nodes = [a, mid, b]
                wname = f"w{x}_{y}_{x2}_{y2}"
                o.way(wname, nodes, **tags)
                segs.append((wname, a, b))
    by_node = {}
    for w, a, b in segs:
        by_node.setdefault(a, []).append(w)
        by_node.setdefault(b, []).append(w)
    kinds = ["no_left_turn", "no_right_turn", "no_straight_on", "no_u_turn", "only_straight_on",
             "only_left_turn"]
    vias = sorted(by_node)
    rnd.shuffle(vias)
    for v in vias[:14]:
        ws = by_node[v]
        if len(ws) < 2:
            continue
        frm, to = rnd.sample(ws, 2)
        o.restriction(rnd.choice(kinds), frm, v, to)
    q = {}
    for i in range(14):
        q[f"random_{i}"] = [round(lat0 - 0.0005 + rnd.random() * 0.0076, 7),
                            round(lon0 - 0.0005 + rnd.random() * 0.0100, 7),
                            round(lat0 - 0.0005 + rnd.random() * 0.0076, 7),
                            round(lon0 - 0.0005 + rnd.random() * 0.0100, 7)]
    return o, q, None


def antimeridian():
    """A road OSM splits at the antimeridian (one way ends on a node at
    180, the next starts on another node at -180), built for an area that
    crosses it: streetzim joins the two ends into one graph vertex."""
    o = Osm()
    o.node("w0", -16.80, 179.990)
    o.node("w1", -16.80, 179.995)
    o.node("e180", -16.80, 180.0)
    o.node("w180", -16.80, -180.0)
    o.node("e1", -16.80, -179.995)
    o.node("e0", -16.80, -179.990)
    o.node("wn", -16.795, 179.995)
    o.node("en", -16.795, -179.995)
    o.way("west", ["w0", "w1", "e180"], highway="primary", name="Kings Road")
    o.way("east", ["w180", "e1", "e0"], highway="primary", name="Kings Road")
    o.way("wside", ["w1", "wn"], highway="residential", name="West Lane")
    o.way("eside", ["e1", "en"], highway="residential", name="East Lane")
    q = {
        "across_east": [-16.8001, 179.9905, -16.7951, -179.9951],
        "across_west": [-16.7949, -179.9949, -16.8, 179.99],
    }
    return o, q, (179.95, -16.9, 180.05, -16.7)


CASES = {
    "town": town,
    "random-11": lambda: random_grid(11),
    "random-12": lambda: random_grid(12),
    "random-13": lambda: random_grid(13),
    "antimeridian": antimeridian,
}


# ---------------------------------------------------------------------------
# build + oracle
# ---------------------------------------------------------------------------

def build(name, o, queries, bbox, out_root):
    out = out_root / name
    if out.exists():
        shutil.rmtree(out)
    (out / "cells").mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        os.environ["STREETZIM_NODE_LOC_DIR"] = str(tmp)
        pbf = tmp / "x.osm.pbf"
        o.write(pbf)
        (tmp / "g").mkdir()
        kw = {"bbox": list(bbox), "precut": True} if bbox else {}
        path = extract_routing_graph(str(pbf), str(tmp / "g"), **kw)
        records = tr.read_sidecar(path)
        shutil.copyfile(path, out / "graph.bin")
    g = load_from_file(out / "graph.bin")
    build_spatial(g, cell_scale=10, output_dir=out / "cells", restrictions=records)
    idx = (out / "cells" / "graph-cells-index.bin").read_bytes()
    cells = {int(p.stem.split("-")[-1]): p.read_bytes()
             for p in (out / "cells").glob("graph-cell-*.bin")}
    sg = spatial_graph_from_memory(idx, cells)

    mono_of = {}
    for n in range(g.num_nodes):
        key = (int(g.nodes_scaled[2 * n]), int(g.nodes_scaled[2 * n + 1]))
        assert key not in mono_of, "fixture junctions need unique coordinates"
        mono_of[key] = n
    spatial_to_mono = [mono_of[sg.node_coords_e7(n)] for n in range(sg.num_nodes)]

    def e7(v):
        return int(round(v * 1e7))

    results = {}
    for qname, (olat, olon, dlat, dlon) in queries.items():
        so = sg.nearest_node(e7(olat), e7(olon), "origin")
        sd = sg.nearest_node(e7(dlat), e7(dlon), "dest")
        rec = {
            "query": [olat, olon, dlat, dlon],
            "spatial_origin": so, "spatial_dest": sd,
            "mono_origin": spatial_to_mono[so], "mono_dest": spatial_to_mono[sd],
            # The plain nearest vertices, to show where the snap rules moved an endpoint.
            "raw_spatial_origin": sg.nearest_node(e7(olat), e7(olon), raw=True),
            "raw_spatial_dest": sg.nearest_node(e7(dlat), e7(dlon), raw=True),
        }
        r = find_route_spatial(sg, so, sd)
        free = find_route_spatial(sg, so, sd, turn_restrictions=False)
        m = find_route(g, spatial_to_mono[so], spatial_to_mono[sd])
        rec["spatial"] = None if r is None else {
            "nodes": r.node_sequence, "time_s": r.total_time_s, "dist_m": r.total_dist_m}
        rec["mono"] = None if m is None else {
            "nodes": m.node_sequence, "time_s": m.total_time_s, "dist_m": m.total_dist_m}
        # Restriction-free spatial and monolithic searches are the same A*.
        assert (free is None) == (m is None), qname
        if free is not None:
            assert [spatial_to_mono[n] for n in free.node_sequence] == m.node_sequence, qname
            assert free.total_time_s == m.total_time_s, qname
        rec["restricted"] = (r is None) != (m is None) or (
            r is not None and [spatial_to_mono[n] for n in r.node_sequence] != m.node_sequence)
        results[qname] = rec

    try:
        rev = subprocess.run(["git", "-C", str(Path(extract_routing_graph.__code__.co_filename).parent),
                              "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        rev = "unknown"
    expected = {
        "generator": "tests/fixtures/streetzim/generate.py",
        "streetzim": rev,
        "case": name,
        "num_nodes": g.num_nodes,
        "num_edges": g.num_edges,
        "num_cells": sg._index.num_cells,
        "restrictions": [[f, p] for f, p in records],
        "spatial_to_mono": spatial_to_mono,
        "queries": results,
    }
    (out / "expected.json").write_text(json.dumps(expected, indent=1, sort_keys=True) + "\n")
    restricted = sum(1 for r in results.values() if r["restricted"])
    sizes = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{name}: {g.num_nodes} nodes, {g.num_edges} edges, {sg._index.num_cells} cells, "
          f"{len(records)} restrictions, {len(results)} queries ({restricted} changed by "
          f"restrictions), {sizes} bytes")


def main(argv):
    out_root = Path(argv[1]) if len(argv) > 1 else HERE
    for name, make in CASES.items():
        o, q, bbox = make()
        build(name, o, q, bbox, out_root)


if __name__ == "__main__":
    main(sys.argv)
