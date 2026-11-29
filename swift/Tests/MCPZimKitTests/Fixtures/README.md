# Streetzim routing fixtures

`../StreetzimFixtures.swift` is generated. It holds small routing graphs
written by **streetzim's own builder** and the answers of **streetzim's
reference routers** for them; `../StreetzimDifferentialTests.swift` checks
MCPZimKit's readers, snapper and routers against those answers.

Generated from streetzim `203250a`:

| piece | streetzim code |
|---|---|
| `graph` — monolithic `routing-data/graph.bin` | `streetzim.routing.build.extract_routing_graph` (SZRG v4, walk/bike bits and turn restrictions on, as production builds) |
| `index` + `cells` — `graph-cells-index.bin`, `graph-cell-NNNNN.bin` | `streetzim.routing.spatial.build_spatial(cell_scale=10, restrictions=…)` (SZCI v3 + SZRC v2, SZTR trailers) |
| `mono` answers | `streetzim.routing.astar.find_route` |
| `spatial` answers | `streetzim.routing.spatial_astar.find_route_spatial` (turn restrictions, 45 s U-turn penalty) |
| snapped nodes (`ms`/`me`/`ss`/`se`) | `streetzim.routing.spatial.SpatialGraph.nearest_node` (`origin` / `dest`), asserted equal to the worker's snap; `ms`/`me` are the same vertices in monolithic numbering |
| `worker` and `budgets` answers | `resources/viewer/routing-worker.js` under node: snap + strategy chain, default and shrunken `popLimits` |

Cases: `handmade` (a town with a no-left-turn and an only-straight-on
restriction, steps, a footway-only vertex, a one-way bridge, a private
four-node fragment, a one-way sink, an unreachable island, a ~267 km
motorway/trunk pair to a second town, and streetzim's own plus-junction
restriction test, where the 45 s U-turn penalty decides the route) and `random_1` … `random_4` (random
7×7 towns: random road classes including footway, steps, path, cycleway and
pedestrian, one-ways in both directions, `access=no`, shape points, random
turn restrictions; random query points).

## Regenerate

Needs a streetzim checkout, its Python toolchain (osmium, numpy) and node.
Extract `gen.py` below and run it:

```sh
STREETZIM=/path/to/streetzim
mkdir -p /tmp/szgen
awk '/^```python$/{f=1;next} /^```$/{f=0} f' README.md > /tmp/szgen/gen.py
PYTHONPATH=$STREETZIM python /tmp/szgen/gen.py "$STREETZIM" ../StreetzimFixtures.swift
```

(`NODE=/path/to/node` if node is not `/opt/node22/bin/node`.) Before
writing, the script asserts that the Python snapper and the worker agree on
every snap, and that the spatial router with restrictions off equals the
monolithic router.

## gen.py

```python
"""Generate streetzim routing fixtures + oracle answers for MCPZimKit's
differential tests (swift/Tests/MCPZimKitTests/StreetzimFixtures.swift).

Run with streetzim's toolchain:

    STREETZIM=/path/to/streetzim
    PYTHONPATH=$STREETZIM /opt/szvenv/bin/python gen.py $STREETZIM OUT.swift

Everything below the fixture bytes comes from streetzim's own code:
  * graphs:    streetzim.routing.build.extract_routing_graph (SZRG v4,
               walk/bike bits and turn restrictions on, as production builds)
  * cells:     streetzim.routing.spatial.build_spatial (SZCI v3 + SZRC v2,
               SZTR trailers), cell_scale=10
  * oracles:   streetzim.routing.astar.find_route (monolithic),
               streetzim.routing.spatial_astar.find_route_spatial (spatial,
               turn restrictions + U-turn penalty),
               streetzim.routing.spatial.SpatialGraph.nearest_node (snaps),
               resources/viewer/routing-worker.js under node (strategy chain).
"""
from __future__ import annotations

import base64
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

STREETZIM = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2])
sys.path.insert(0, str(STREETZIM))

import osmium  # noqa: E402

from streetzim.routing import restrictions as tr  # noqa: E402
from streetzim.routing.astar import find_route, is_no_motor  # noqa: E402
from streetzim.routing.build import extract_routing_graph  # noqa: E402
from streetzim.routing.reader import load_from_file  # noqa: E402
from streetzim.routing.spatial import build_spatial, spatial_graph_from_memory  # noqa: E402
from streetzim.routing.spatial_astar import find_route_spatial  # noqa: E402

NODE = os.environ.get("NODE", "/opt/node22/bin/node")
WORKER = STREETZIM / "resources" / "viewer" / "routing-worker.js"

# ---------------------------------------------------------------------------
# PBF construction
# ---------------------------------------------------------------------------


class Pbf:
    def __init__(self, lon0, lat0, unit):
        self.lon0, self.lat0, self.unit = lon0, lat0, unit
        self.nodes = {}       # name -> (id, lon, lat)
        self.ways = {}        # name -> (id, [node names], tags)
        self.rels = []        # (tags, [(type, name, role)])

    def node(self, name, x, y):
        nid = len(self.nodes) + 1
        self.nodes[name] = (nid, round(self.lon0 + x * self.unit, 7),
                            round(self.lat0 + y * self.unit, 7))
        return name

    def way(self, wname, names, **tags):
        self.ways[wname] = (10_000 + len(self.ways), list(names), dict(tags))
        return wname

    def rel(self, tags, members):
        self.rels.append((tags, members))

    def e7(self, name):
        _id, lon, lat = self.nodes[name]
        return (round(lat * 1e7), round(lon * 1e7))

    def write(self, path):
        with osmium.SimpleWriter(str(path)) as wr:
            for _k, (nid, lon, lat) in sorted(self.nodes.items(), key=lambda kv: kv[1][0]):
                wr.add_node(osmium.osm.mutable.Node(id=nid, location=(lon, lat), version=1))
            for _k, (wid, ns, tags) in sorted(self.ways.items(), key=lambda kv: kv[1][0]):
                wr.add_way(osmium.osm.mutable.Way(
                    id=wid, nodes=[self.nodes[n][0] for n in ns], tags=tags, version=1))
            for i, (tags, members) in enumerate(self.rels):
                ms = [(t, (self.nodes[n][0] if t == "n" else self.ways[n][0]), role)
                      for t, n, role in members]
                wr.add_relation(osmium.osm.mutable.Relation(
                    id=1000 + i, members=ms, tags={"type": "restriction", **tags}, version=1))


def build(pbf: Pbf, work: Path):
    work.mkdir(parents=True, exist_ok=True)
    os.environ["STREETZIM_NODE_LOC_DIR"] = str(work)
    p = work / "x.osm.pbf"
    pbf.write(p)
    (work / "g").mkdir(exist_ok=True)
    path = extract_routing_graph(str(p), str(work / "g"))
    g = load_from_file(path)
    records = tr.read_sidecar(path)
    cells_dir = work / "routing-data"
    build_spatial(g, cell_scale=10, output_dir=cells_dir, restrictions=records)
    idx = (cells_dir / "graph-cells-index.bin").read_bytes()
    cells = {int(q.stem.split("-")[-1]): q.read_bytes()
             for q in sorted(cells_dir.glob("graph-cell-*.bin"))}
    sg = spatial_graph_from_memory(idx, cells)
    return Path(path).read_bytes(), g, records, idx, cells, sg, work


# ---------------------------------------------------------------------------
# Oracle helpers
# ---------------------------------------------------------------------------


def decode_geom(blob, start, end):
    lon, lat = struct.unpack_from("<ii", blob, start)
    pts = [(lat, lon)]
    i = start + 8
    while i < end:
        vals = []
        for _ in range(2):
            raw = shift = 0
            while True:
                b = blob[i]
                i += 1
                raw |= (b & 0x7F) << shift
                shift += 7
                if not b & 0x80:
                    break
            vals.append((raw >> 1) ^ -(raw & 1))
        lon += vals[0]
        lat += vals[1]
        pts.append((lat, lon))
    return pts


def drive_cost(sd, ca):
    sp = sd >> 24
    if sp == 0 or is_no_motor(ca):
        return None
    return ((sd & 0xFFFFFF) / 10.0) / (sp / 3.6)


def coalesce_names(names):
    out = []
    for n in names:
        if out and out[-1] == n:
            continue
        out.append(n)
    return out


def mono_route_json(g, r):
    if r is None:
        return None
    names = []
    poly = [list(map(int, (g.nodes_scaled[2 * r.node_sequence[0]],
                           g.nodes_scaled[2 * r.node_sequence[0] + 1])))]
    for ei, v in zip(r.edge_sequence, r.node_sequence[1:]):
        names.append(g.get_name(g.edge_name_idx(ei)))
        gi = g.edge_geom_idx(ei)
        ca = g.edge_class_access(ei)
        if gi != g.no_geom:
            pts = decode_geom(g.geom_blob, int(g.geom_offsets[gi]), int(g.geom_offsets[gi + 1]))
            if ca & 0x800:
                pts.reverse()
            poly.extend([list(p) for p in pts])
        poly.append([int(g.nodes_scaled[2 * v]), int(g.nodes_scaled[2 * v + 1])])
    return {"t": r.total_time_s, "d": r.total_dist_m, "n": r.node_sequence,
            "names": coalesce_names(names), "poly": poly}


def spatial_route_json(sg, r):
    if r is None:
        return None
    names = []
    poly = [list(sg.node_coords_e7(r.node_sequence[0]))]
    # Recover each step's edge (the cheapest drivable u -> v edge; the
    # fixtures have no parallel edges with different geometry).
    for u, v in zip(r.node_sequence, r.node_sequence[1:]):
        best = None
        for k, (t, sd, gl, ni, ca) in enumerate(sg.edges_of_node(u)):
            if t != v:
                continue
            c = drive_cost(sd, ca)
            if c is not None and (best is None or c < best[0]):
                best = (c, gl, ni, ca)
        assert best is not None, (u, v)
        _c, gl, ni, ca = best
        names.append(sg.get_name(ni))
        if gl != 0xFFFFFFFF:
            cell = sg._ensure_cell(sg._index.cell_for_node(u))
            pts = decode_geom(cell.geom_blob, int(cell.geom_offsets[gl]), int(cell.geom_offsets[gl + 1]))
            if ca & 0x800:
                pts.reverse()
            poly.extend([list(p) for p in pts])
        poly.append(list(sg.node_coords_e7(v)))
    return {"t": r.total_time_s, "d": r.total_dist_m, "n": r.node_sequence,
            "names": coalesce_names(names), "poly": poly}


DRIVER_JS = r"""
const fs = require('fs');
const vm = require('vm');
const path = require('path');
const workerPath = process.argv[1];
const dataDir = process.argv[2];
const pairs = JSON.parse(process.argv[3]);
const configs = JSON.parse(process.argv[4] || '[]');
function arrayBufferFor(buf) {
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}
global.performance = { now: () => Date.now() };
global.fetch = async function(url) {
  const p = new URL(url).pathname;
  let buf;
  try { buf = fs.readFileSync(p); }
  catch (e) { return { ok: false, status: 404, headers: { get: () => null } }; }
  return { ok: true, status: 200, headers: { get: () => null },
           arrayBuffer: async () => arrayBufferFor(buf) };
};
console.warn = function() {};
const results = [];
let cur = -1, st = null, msgId = 0, profile = null;
const timer = setTimeout(() => { console.error('timeout'); process.exit(2); }, 120000);
function post(m) { self.onmessage({ data: m }); }
function next() {
  cur++;
  if (cur >= pairs.length) { clearTimeout(timer); console.log(JSON.stringify(results)); return; }
  const p = pairs[cur];
  st = { a: null, b: null };
  profile = null;
  post({ cmd: 'snap', id: ++msgId, lat: p[0], lon: p[1], mode: 'origin' }); st.idA = msgId;
  post({ cmd: 'snap', id: ++msgId, lat: p[2], lon: p[3], mode: 'dest' }); st.idB = msgId;
}
global.self = {
  postMessage(msg) {
    if (msg.type === 'ready') next();
    else if (msg.type === 'init-error') { console.error(msg.error); process.exit(3); }
    else if (msg.type === 'route-profile') profile = msg;
    else if (msg.type === 'snap-done') {
      if (msg.error) { console.error(msg.error); process.exit(4); }
      if (msg.id === st.idA) st.a = msg;
      if (msg.id === st.idB) st.b = msg;
      if (st.a && st.b) post({ cmd: 'route', id: ++msgId, start: st.a.node, end: st.b.node,
                               options: configs[cur] || {} });
    } else if (msg.type === 'route-done') {
      const r = msg.result;
      results.push({ start: st.a.node, end: st.b.node, ok: msg.ok, error: msg.error || null,
                     time: r ? r.time : null, distance: r ? r.distance : null,
                     phases: profile ? profile.phases.map(ph => ({ label: ph.label, pops: ph.pops, bailed: !!ph.bailed })) : [] });
      next();
    }
  },
};
vm.runInThisContext(fs.readFileSync(workerPath, 'utf8'), { filename: workerPath });
post({ cmd: 'init', baseUrl: 'file://' + path.resolve(dataDir) + '/' });
"""


def run_worker(work: Path, queries, configs=None):
    pairs = [[o[0] / 1e7, o[1] / 1e7, d[0] / 1e7, d[1] / 1e7] for o, d in queries]
    res = subprocess.run([NODE, "-e", DRIVER_JS, str(WORKER), str(work), json.dumps(pairs),
                          json.dumps(configs or [])],
                         check=True, capture_output=True, text=True)
    return json.loads(res.stdout.strip().splitlines()[-1])


def coord_map(g, sg):
    by = {}
    for i in range(g.num_nodes):
        by[(int(g.nodes_scaled[2 * i]), int(g.nodes_scaled[2 * i + 1]))] = i
    return [by[sg.node_coords_e7(s)] for s in range(sg.num_nodes)]


def oracle_case(name, pbf, work, queries, labels, budgets=()):
    graph_bytes, g, records, idx, cells, sg, work = build(pbf, work)
    s2m = coord_map(g, sg)
    worker = run_worker(work, queries)
    out_q = []
    for (o, d), lab, w in zip(queries, labels, worker):
        ss = sg.nearest_node(o[0], o[1], "origin")
        se = sg.nearest_node(d[0], d[1], "dest")
        assert (ss, se) == (w["start"], w["end"]), (name, lab, ss, se, w)
        ms, me = s2m[ss], s2m[se]
        mr = find_route(g, ms, me)
        sr = find_route_spatial(sg, ss, se)
        # The optimal spatial pass without restrictions must equal the
        # monolithic optimum (same graph, same costs).
        nr = find_route_spatial(sg, ss, se, turn_restrictions=False)
        assert (nr is None) == (mr is None), (name, lab)
        if nr is not None:
            assert abs(nr.total_time_s - mr.total_time_s) < 1e-6, (name, lab, nr.total_time_s, mr.total_time_s)
        assert w["ok"], w
        out_q.append({
            "label": lab, "o": list(o), "d": list(d),
            "ms": ms, "me": me, "ss": ss, "se": se,
            "mono": mono_route_json(g, mr),
            "spatial": spatial_route_json(sg, sr),
            "worker": None if w["time"] is None else {"t": w["time"], "d": w["distance"],
                                                       "phases": [p["label"] for p in w["phases"]]},
        })
    # The worker's strategy chain under shrunken pop budgets
    # (options.popLimits): which passes run, and what they return.
    out_b = []
    if budgets:
        bw = run_worker(work, [(o, d) for _l, o, d, _p in budgets],
                        [{"popLimits": pl} for _l, _o, _d, pl in budgets])
        for (lab, o, d, pl), w in zip(budgets, bw):
            assert w["ok"], w
            out_b.append({"label": lab, "o": list(o), "d": list(d), "popLimits": pl,
                          "ss": w["start"], "se": w["end"],
                          "t": w["time"], "dist": w["distance"],
                          "phases": [[ph["label"], ph["bailed"]] for ph in w["phases"]]})
    meta = {"restrictions": len(records), "nodes": g.num_nodes, "edges": g.num_edges,
            "cells": len(cells), "version": g.version}
    return {
        "name": name,
        "graph": base64.b64encode(graph_bytes).decode(),
        "index": base64.b64encode(idx).decode(),
        "cells": {str(k): base64.b64encode(v).decode() for k, v in cells.items()},
        "expected": {"meta": meta, "queries": out_q, "budgets": out_b},
    }, g, sg


# ---------------------------------------------------------------------------
# Hand-built town: every rule the tests target
# ---------------------------------------------------------------------------


def handmade(work: Path):
    rnd = random.Random(5)
    p = Pbf(7.40, 43.70, 0.001)

    def j(v):          # break Manhattan ties: no two paths of equal cost
        return v + rnd.uniform(-0.15, 0.15)

    # Town A: 5x5 junction grid, one way per segment.
    for i in range(5):
        for k in range(5):
            p.node(f"G{i}{k}", j(2 * i), j(2 * k))
    for i in range(5):
        for k in range(5):
            if i < 4:
                p.way(f"h{i}{k}", [f"G{i}{k}", f"G{i+1}{k}"],
                      highway="primary" if k == 0 else "residential",
                      name="Shore Road" if k == 0 else f"Row {k}")
            if k < 4:
                p.way(f"v{i}{k}", [f"G{i}{k}", f"G{i}{k+1}"],
                      highway="tertiary" if i == 4 else "residential",
                      name="East Avenue" if i == 4 else f"Column {i}")
    # no_left_turn: arriving at G22 from the south (G21), no turn west (G12).
    p.rel({"restriction": "no_left_turn"},
          [("w", "v21", "from"), ("n", "G22", "via"), ("w", "h12", "to")])
    # only_straight_on: from G03 east through G13, only on to G23.
    p.rel({"restriction": "only_straight_on"},
          [("w", "h03", "from"), ("n", "G13", "via"), ("w", "h13", "to")])
    # Upper town: steps up from G44, cars go round (2+ km).
    p.node("U1", 8.2, 8.4)
    p.node("U2", 8.0, 11.0)
    p.node("U3", 14.0, 11.0)
    p.node("U4", 14.0, 0.2)
    p.way("steps", ["G44", "U1"], highway="steps")
    p.way("u12", ["U1", "U2"], highway="residential", name="Hill Lane")
    p.way("u23", ["U2", "U3"], highway="residential", name="Hill Lane")
    p.way("u34", ["U3", "U4"], highway="residential", name="Ridge Road")
    p.way("u4g", ["U4", "G40"], highway="residential", name="Ridge Road")
    # Footway-only vertex west of G02.
    p.node("F1", -1.6, 4.1)
    p.node("F2", -1.7, 6.3)
    p.way("fw1", ["G02", "F1"], highway="footway")
    p.way("fw2", ["F1", "F2"], highway="footway")
    p.way("fw3", ["F2", "G03"], highway="path")
    # One-way bridge east; the way back is a long southern loop.
    p.node("R1", 16.0, 4.2)
    p.node("E1", 19.0, 4.1)
    p.node("E2", 19.2, 2.0)
    p.node("E3", 21.0, 2.1)
    p.node("E4", 21.1, 4.0)
    p.node("S1", 19.1, -40.0)
    p.node("S2", 16.1, -40.2)
    p.way("r1", ["G42", "R1"], highway="residential", name="Bridge Street")
    p.way("bridge", ["R1", "E1"], highway="residential", name="Bridge Street", oneway="yes")
    p.way("e12", ["E1", "E2"], highway="residential", name="Quay")
    p.way("e23", ["E2", "E3"], highway="residential", name="Quay")
    p.way("e34", ["E3", "E4"], highway="residential", name="Quay")
    p.way("e41", ["E4", "E1"], highway="residential", name="Quay")
    p.node("Sm", 19.4, -20.0)          # shape point (no junction)
    p.way("south1", ["E2", "Sm", "S1"], highway="tertiary", name="Long Road")
    p.way("south2", ["S1", "S2"], highway="tertiary", name="Long Road")
    p.node("Sm2", 12.0, -18.0)
    p.way("south3", ["S2", "Sm2", "G40"], highway="tertiary", name="Long Road")
    # Four-node private fragment south-west of G00 (closer than the grid).
    for n, (x, y) in {"P1": (-2.0, -2.0), "P2": (-1.2, -2.1), "P3": (-1.1, -1.3), "P4": (-2.1, -1.2)}.items():
        p.node(n, x, y)
    for a, b in (("P1", "P2"), ("P2", "P3"), ("P3", "P4"), ("P4", "P1")):
        p.way(f"p{a}{b}", [a, b], highway="service", access="private")
    # One-way spur north of G14 ending at K: a car sink.
    p.node("K", 2.1, 9.6)
    p.way("spur", ["G14", "K"], highway="service", oneway="yes")
    # Island 3 km east, no road to it.
    for i in range(3):
        for k in range(3):
            p.node(f"I{i}{k}", j(50 + 2 * i), j(2 * k))
    for i in range(3):
        for k in range(3):
            if i < 2:
                p.way(f"ih{i}{k}", [f"I{i}{k}", f"I{i+1}{k}"], highway="residential", name="Island Road")
            if k < 2:
                p.way(f"iv{i}{k}", [f"I{i}{k}", f"I{i}{k+1}"], highway="residential", name="Island Road")
    # streetzim's own turn-restriction test junction (tests/test_routing_turns.py):
    # a plus junction XV with a slow ring through the arm ends. No left from
    # the south arm to the west arm: the U-turn penalty makes the ring the
    # better way than straight on and back.
    plus = {"XV": (0, 0), "XS": (0, -1), "XN": (0, 1), "XE": (1, 0), "XW": (-1, 0),
            "XSW": (-2, -2), "XNW": (-2, 2), "XNE": (2, 2), "XSE": (2, -2), "XP": (-3, 3)}
    for n, (x, y) in plus.items():
        p.node(n, 100 + x, 100 + y)
    for w, ns in {"xs": ["XS", "XV"], "xn": ["XV", "XN"], "xe": ["XV", "XE"], "xw": ["XW", "XV"]}.items():
        p.way(w, ns, highway="residential", name="Cross Street")
    for w, ns in {"xr1a": ["XS", "XSW"], "xr1b": ["XSW", "XW"], "xr2": ["XW", "XNW", "XN"],
                  "xr3a": ["XN", "XNE"], "xr3b": ["XNE", "XE"], "xr4a": ["XE", "XSE"],
                  "xr4b": ["XSE", "XS"], "xp": ["XNW", "XP"]}.items():
        p.way(w, ns, highway="service", name="Ring")
    p.rel({"restriction": "no_left_turn"}, [("w", "xs", "from"), ("n", "XV", "via"), ("w", "xw", "to")])
    # Town B ~ 267 km north: motorway (with shape points) and a slower trunk.
    for i in range(3):
        for k in range(3):
            p.node(f"B{i}{k}", j(2 * i), j(2400 + 2 * k))
    for i in range(3):
        for k in range(3):
            if i < 2:
                p.way(f"bh{i}{k}", [f"B{i}{k}", f"B{i+1}{k}"], highway="residential", name="High Street")
            if k < 2:
                p.way(f"bv{i}{k}", [f"B{i}{k}", f"B{i}{k+1}"], highway="residential", name="High Street")
    p.node("MA", 10.0, -3.0)
    p.node("MB", 6.0, 2396.0)
    for n, (x, y) in {"m1": (30, 500), "m2": (60, 1200), "m3": (40, 1900)}.items():
        p.node(n, x, y)
    p.way("lnkA", ["G40", "MA"], highway="motorway_link", name="A8 slip")
    p.way("mway", ["MA", "m1", "m2", "m3", "MB"], highway="motorway", name="Autoroute A8", ref="A8")
    p.way("lnkB", ["MB", "B20"], highway="motorway_link", name="A8 slip")
    p.node("TA", -3.0, 0.0)
    p.node("TB", -3.0, 2400.0)
    p.node("t1", -300.0, 1200.0)
    p.way("trA", ["G00", "TA"], highway="trunk", name="N7")
    p.way("trunk", ["TA", "t1", "TB"], highway="trunk", name="N7")
    p.way("trB", ["TB", "B00"], highway="trunk", name="N7")

    def q(a, b):
        return (p.e7(a), p.e7(b))

    def at(x, y):
        return (round((43.70 + y * 0.001) * 1e7), round((7.40 + x * 0.001) * 1e7))

    queries, labels = [], []

    def add(label, o, d):
        labels.append(label)
        queries.append((o, d))

    add("no_left_turn", *q("G21", "G12"))
    add("left_turn_other_way", *q("G12", "G21"))
    add("only_straight_on", *q("G03", "G14"))
    add("steps_are_not_for_cars", *q("U2", "G44"))
    add("snap_off_footway_vertex", at(-1.6, 4.1), p.e7("G24"))
    add("one_way_bridge_wrong_way", *q("E1", "G42"))
    add("one_way_bridge_right_way", *q("G42", "E3"))
    add("snap_off_private_fragment", at(-1.6, -1.6), p.e7("G33"))
    add("dest_one_way_sink", p.e7("G00"), p.e7("K"))
    add("origin_one_way_sink", p.e7("K"), p.e7("G00"))
    add("long_distance", p.e7("G22"), p.e7("B11"))
    add("long_distance_back", p.e7("B02"), p.e7("G31"))
    add("island_unreachable", p.e7("G22"), p.e7("I11"))
    add("same_point", p.e7("G11"), p.e7("G11"))
    add("uturn_penalty_ring", *q("XS", "XW"))
    add("uturn_ring_back", *q("XW", "XS"))
    add("uturn_east_west", *q("XE", "XW"))
    rr = random.Random(11)
    for n in range(6):
        add(f"town_{n}", at(rr.uniform(0, 8), rr.uniform(0, 8)), at(rr.uniform(0, 8), rr.uniform(0, 8)))
    budgets = [
        ("island_closed_pocket", p.e7("G22"), p.e7("I11"), {"fullOptimal": 5}),
        ("sink_is_not_a_closed_pocket", p.e7("G00"), p.e7("K"), {"fullOptimal": 3}),
        ("weighted_after_optimal_bails", p.e7("G00"), p.e7("G44"), {"fullOptimal": 4}),
        ("greedy_after_weighted_bails", p.e7("G22"), p.e7("B11"),
         {"fullWeighted": 3, "fullGreedy": 500000}),
        ("every_pass_bails", p.e7("G00"), p.e7("G44"),
         {"fullOptimal": 2, "fullWeighted": 2, "fullGreedy": 2}),
    ]
    return oracle_case("handmade", p, work, queries, labels, budgets)


# ---------------------------------------------------------------------------
# Random towns
# ---------------------------------------------------------------------------

CLASSES = (["residential"] * 8 + ["tertiary"] * 3
           + ["primary", "secondary", "service", "unclassified", "living_street", "track",
              "motorway", "footway", "steps", "path", "cycleway", "pedestrian"])


def random_town(seed, work: Path, n=7):
    rnd = random.Random(seed)
    lon0 = rnd.uniform(-120, 120)
    lat0 = rnd.uniform(-55, 60)
    p = Pbf(lon0, lat0, 0.04)    # 0.04 deg spacing: many 0.1 deg cells
    for i in range(n):
        for k in range(n):
            p.node(f"N{i}_{k}", i + rnd.uniform(-0.3, 0.3), k + rnd.uniform(-0.3, 0.3))
    seg = {}

    def add_way(a, b, wname):
        hw = rnd.choice(CLASSES)
        tags = {"highway": hw, "name": rnd.choice(["Main St", "Oak Ave", "Elm Rd", "Hill Way"])}
        r = rnd.random()
        if r < 0.08:
            tags["oneway"] = "yes"
        elif r < 0.12:
            tags["oneway"] = "-1"
        if rnd.random() < 0.05:
            tags["access"] = "no"
        nodes = [a, b]
        if rnd.random() < 0.4:      # a shape point -> geometry
            mid = p.node(f"m{wname}", *(lambda xa, ya, xb, yb: (
                (xa + xb) / 2 + rnd.uniform(-0.15, 0.15), (ya + yb) / 2 + rnd.uniform(-0.15, 0.15)))(
                *_xy(p, a), *_xy(p, b)))
            nodes = [a, mid, b]
        p.way(wname, nodes, **tags)
        seg[wname] = (a, b, tags)

    for i in range(n):
        for k in range(n):
            if i + 1 < n and rnd.random() > 0.08:
                add_way(f"N{i}_{k}", f"N{i+1}_{k}", f"h{i}_{k}")
            if k + 1 < n and rnd.random() > 0.08:
                add_way(f"N{i}_{k}", f"N{i}_{k+1}", f"v{i}_{k}")
    # Random restrictions at junctions between two segments meeting there.
    by_node = {}
    for w, (a, b, _t) in seg.items():
        by_node.setdefault(a, []).append(w)
        by_node.setdefault(b, []).append(w)
    vias = [v for v, ws in by_node.items() if len(ws) >= 3]
    rnd.shuffle(vias)
    kinds = ["no_left_turn", "no_right_turn", "no_straight_on", "only_straight_on",
             "only_left_turn", "no_u_turn"]
    for v in vias[:6]:
        fw, tw = rnd.sample(by_node[v], 2)
        kind = rnd.choice(kinds)
        if kind == "no_u_turn":
            tw = fw
        p.rel({"restriction": kind}, [("w", fw, "from"), ("n", v, "via"), ("w", tw, "to")])

    def pt():
        x, y = rnd.uniform(-0.2, n - 0.8), rnd.uniform(-0.2, n - 0.8)
        return (round((lat0 + y * 0.04) * 1e7), round((lon0 + x * 0.04) * 1e7))

    queries = [(pt(), pt()) for _ in range(12)]
    labels = [f"seed{seed}_{i}" for i in range(12)]
    return oracle_case(f"random_{seed}", p, work, queries, labels)


def _xy(p, name):
    _id, lon, lat = p.nodes[name]
    return ((lon - p.lon0) / p.unit, (lat - p.lat0) / p.unit)


# ---------------------------------------------------------------------------


def swift_string(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def main():
    tmp = Path(tempfile.mkdtemp(prefix="szswift-"))
    try:
        cases = []
        c, g, sg = handmade(tmp / "handmade")
        cases.append(c)
        for seed in (1, 2, 3, 4):
            c, g, sg = random_town(seed, tmp / f"r{seed}")
            cases.append(c)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    git = subprocess.run(["git", "-C", str(STREETZIM), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    lines = [
        "// SPDX-License-Identifier: MIT",
        "//",
        "// GENERATED by the gen.py in Fixtures/README.md from streetzim " + git + " -- do not edit.",
        "// Routing graphs written by streetzim's own builder (SZRG v4 graph.bin and",
        "// SZCI v3 + SZRC v2 cells with SZTR turn-restriction trailers) and the",
        "// answers of streetzim's reference routers for them. See",
        "// Fixtures/README.md to regenerate.",
        "",
        "enum StreetzimFixtures {",
        "    struct Case {",
        "        let name: String",
        "        let graph: String",
        "        let index: String",
        "        let cells: [Int: String]",
        "        let expected: String",
        "    }",
        "",
        "    static let all: [Case] = [",
    ]
    for c in cases:
        lines.append("        Case(")
        lines.append(f"            name: {swift_string(c['name'])},")
        lines.append(f"            graph: {swift_string(c['graph'])},")
        lines.append(f"            index: {swift_string(c['index'])},")
        lines.append("            cells: [")
        for k, v in c["cells"].items():
            lines.append(f"                {k}: {swift_string(v)},")
        lines.append("            ],")
        lines.append(f"            expected: {swift_string(json.dumps(c['expected'], separators=(',', ':')))}")
        lines.append("        ),")
    lines.append("    ]")
    lines.append("}")
    OUT.write_text("\n".join(lines) + "\n")
    for c in cases:
        e = c["expected"]
        print(c["name"], e["meta"], "bytes:", len(c["graph"]) + len(c["index"]) + sum(len(v) for v in c["cells"].values()))
        for bb in e["budgets"]:
            print("   budget", bb["label"], bb["t"], bb["phases"])
        for qq in e["queries"]:
            print("  ", qq["label"], "mono", None if qq["mono"] is None else round(qq["mono"]["t"], 2),
                  "spatial", None if qq["spatial"] is None else round(qq["spatial"]["t"], 2),
                  "worker", None if qq["worker"] is None else (round(qq["worker"]["t"], 2), qq["worker"]["phases"]))


if __name__ == "__main__":
    main()
```
