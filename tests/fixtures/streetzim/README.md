# streetzim routing fixtures

Small routing graphs built by streetzim's **current builder**, with the
answers of streetzim's **reference router**, for the differential tests in
`tests/test_streetzim_parity.py`.

Each case directory holds:

| file | what |
| --- | --- |
| `graph.bin` | the monolithic SZRG v4 graph from `extract_routing_graph` |
| `cells/graph-cells-index.bin`, `cells/graph-cell-NNNNN.bin` | the same graph split by `build_spatial(cell_scale=10, restrictions=…)`: SZCI v3 index, SZRC v2 cells, SZTR turn-restriction trailers |
| `expected.json` | per query: the snapped origin / destination (`SpatialGraph.nearest_node`, origin and destination rules, plus the plain nearest vertex), the spatial route (`spatial_astar.find_route_spatial`, turn restrictions on) and the monolithic route (`astar.find_route`); nodes in both numberings (`spatial_to_mono`) |

Cases:

* `town` — a 6×6 grid across four cells with a one-way row, a footway
  diagonal and steps (never for cars), a footway-only plaza and a three-node
  service fragment (the snapper must not pick them), a one-way spur ending in
  a sink (destination rule), three turn restrictions (via-node
  `no_left_turn`, `only_straight_on`, a via-way `no_right_turn`) and a
  motorway / primary pair to a second town 28 km east (long pairs).
* `random-11`, `random-12`, `random-13` — seeded 7×7 grids across a cell
  corner: random road classes (footway, steps, path, cycleway, pedestrian
  among them), one-ways both ways, `access=no`, missing streets, bends and
  random via-node restrictions.
* `antimeridian` — a road OSM splits at ±180°, built for an area that
  crosses it (streetzim joins the two ends into one vertex).

## Regenerating

`generate.py` (in this folder) writes the OSM extracts, runs the builder and
the reference router, and rewrites every case. It needs a streetzim checkout
and pyosmium + numpy; the test suite never imports it.

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/path/to/streetzim \
    /path/to/python-with-osmium tests/fixtures/streetzim/generate.py
```

The output is deterministic; `expected.json` records the streetzim commit it
was generated with. After a streetzim routing change, regenerate and run the
parity tests: a difference is either a streetzim behaviour change for mcpzim
to follow, or an mcpzim bug.
