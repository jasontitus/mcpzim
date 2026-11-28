# How MCPZimChat consumes the streetzim ZIM

Reference for the streetzim-generator developer so data format decisions are
aware of the client contract on the other end. Everything below is offline,
single-process, pure Swift (no HTTP, no runtime network).

## Entries we read

| Entry path | Consumer | Purpose |
| --- | --- | --- |
| `routing-data/graph.bin` | `SZRGGraph.parse` (`swift/Sources/MCPZimKit/SZRGGraph.swift`) | Monolithic CSR routing graph (what streetzim's plain `--routing` writes: SZRG v4): node `lat`/`lon`, adjacency offsets, edge arrays (`target`, `distMeters`, `speedKmh`, `geomIdx`, `nameIdx`, and the low 16 bits of `class_access` — class ordinal, one-way, roundabout, no-motor, reversed-geometry), name table, per-edge polyline blob. Zero-copy parsed against `Data.withUnsafeBytes`. Supports SZRG v2 / v3 / v4 (inline geoms) and v5 (split — see below). Carries no turn restrictions (streetzim ships those only in spatial cells). |
| `routing-data/graph.bin` (**no geoms**) | same | `ZimService` parses with `decodeGeoms: false` (`SZRGGraph.parse(_:geomsData:decodeGeoms:)`): skips the polyline blob entirely. Saves ~600 MB on country-scale graphs. Route polylines then fall back to node-sequence lat/lons. With geoms decoded, each edge's polyline is origin node + its interior points (reversed when `class_access` bit 11 is set) + target node, as the viewer draws it. For v5 split ZIMs decoded geoms also need `routing-data/graph-geoms.bin` as `geomsData`. |
| `routing-data/graph-cells-index.bin` | `SZCIIndex.parse` (`SZRGSpatial.swift`), via `ZimService.loadSpatialGraph` | The spatial layout (`--spatial-chunk-scale`, what streetzim's production builds ship). **SZCI v3** (current writer): header, 24-byte cell records with each cell's `base_node` (nodes are numbered cell-major and every cell owns a contiguous node range — validated to tile `0..<N` exactly), names; no node table. Legacy **v1** (inline node table) and **v2** (node table sharded into `routing-data/nodes-scaled-NNN.bin`, assembled by `ZimService.loadNodeShards` with its byte-grounded count checks) still load. Probed first: a ZIM with this entry routes on the spatial path. |
| `routing-data/graph-cell-NNNNN.bin` | `SZRCCell.parse`, lazily through the `SpatialGraph` actor | One cell. **SZRC v2** (with SZCI v3): inline coordinates, local CSR, stride-5 edges (global targets, cell-local geometry index), geometry blob, then an optional **SZTR** trailer of turn restrictions (node paths, NO/ONLY, car/bike bits) for the restrictions whose first via node is in the cell. Legacy **SZRC v1** (global node list, coordinates from the v1/v2 node table). A cell that disagrees with the index (version pairing, node count, cell id) is refused; every count is bounded by the bytes present. Resident cells are an LRU budgeted at 64 MB, as in the viewer's worker. |
| `routing-data/graph-geoms.bin` (**v5 only**) | `SZRGGraph.parseSZGMGeoms` | SZGM v1 companion carrying the geom_offsets + zigzag-varint polyline blob that v5 hoists out of graph.bin. Only opened when the caller asks for decoded geometries. |
| `routing-data/graph-chunk-manifest.json` + `routing-data/graph-chunk-NNNN.bin` | `SZRGChunked.reassembleChunked` | Byte-range split of graph.bin for continent-scale ZIMs. Manifest validates schema (== 1), each chunk's declared byte count, total bytes, and sha256 of the reassembled buffer. Same layout applies to `graph-geoms-chunk-manifest.json` + `graph-geoms-chunk-NNNN.bin` for the v5 companion. `ZimService.loadGraph` tries the single-file primary first and only falls back to the chunked layout when the primary entry is missing, so old ZIMs keep working unchanged. |
| `routing-data/graph.bin` or `routing-data/graph-chunk-manifest.json` presence | `classifyZim` (`ZimReader.swift`) | Either triggers `ZimKind.streetzim` classification. |
| `search-data/manifest.json` | `ZimService.loadManifest` → `StreetzimSearch.Manifest` (Python `SearchManifest`) | `{total, word_rule?, chunks: {leaf → count}, sub_chunks?, char_split?, char_ranges?}`. Decides which leaves a query reads ([Search contract](#search-contract-verified-against-streetzim) below), and enumerates chunks for `near_places`' full scan. |
| `search-data/<leaf>.json` | `ZimService.loadMatchingChunk` (geocode: raw-byte LRU, decoded 128 records at a time, matches kept), `ZimService.loadChunk` (`near_places` full scan) | Array of search records `[{n, t, s, l, a, o, …}, …]` ([fields](#records)). |
| `category-index/manifest.json` | `ZimService.loadCategoryManifest` | `{"total", "categories": {slug → count}, "category_shards"?: {slug → geo meta}, "chips": {id → {label, count, bytes, sub_chunks?, layout?, shards?}}}`. Drives `near_places`' fast path + `categoryVocabulary()`. |
| `category-index/chip-<id>.json`, `chip-<id>-<suffix>.json` | `ZimService.categoryFiles` + `loadCategoryChunk` | The web Find-page chips, one pre-filtered list per chip (`cloud/chip_rules.py`: food, bars, hotels, museums, landmarks, parks, libraries, health, shops, fuel — `food` merged the old restaurants + cafes chips on 2026-09-16). A chip over 2 MiB is geographic shards: `sub_chunks` (suffixes `g000`…) aligned with `shards[i] = [s, w, n, e, count, bytes]` (`w > e` crosses ±180, null bbox = records without coordinates); before 2026-09-15 big chips were name-hash buckets listed in `sub_chunks`. `near_places` reads only the geo shards whose great-circle lower bound is within the radius (the viewer's `CHIP_SHARDS` bound), every bucket of a hash-split chip, or the single file. New `--no-llm-bundle` ZIMs ship these **instead of** the old `category-index/{poi,addr,street}.json` LLM bundle. |
| `category-index/<slug>.json`, `<slug>-<suffix>.json` | `ZimService.categoryFiles` + `loadCategoryChunk` | Per-type record arrays (light web set: place/park/water/airport/peak/admin). One over 8 MB is geo-sharded like a chip, listed under `category_shards` (then `<slug>.json` does not exist). Old ZIMs also shipped the `poi`/`addr`/`street` "LLM bundle"; mcpzim reads it only as a legacy fallback. |
| `map-config.json` (presence only) | `classifyZim` | Another classification signal for `streetzim`. We don't read contents. |

## What the tools do with that data

| Tool | streetzim pieces it touches |
| --- | --- |
| `plan_driving_route(origin_lat, origin_lon, dest_lat, dest_lon, zim?)` | Spatial index if present (else `graph.bin`) → snap origin/dest by streetzim's rules (below) → A* → returns distance, duration, polyline, `roads` list grouped by road name, and a simple `turn_by_turn` array of `"<road> for X km (~Y min)"` strings. |
| `geocode(query, limit, kinds?, zim?)` | `manifest.json` + the leaves the map viewer reads for the query (`StreetzimSearch.Manifest.plan`); matched and ranked as the viewer does (`StreetzimSearch.formsContain` / `textScore` / `rank`, no proximity). |
| `route_from_places(origin, destination, zim?)` | `geocode` twice, then `plan_driving_route`. If `zim` is missing or not a loaded filename, falls through every loaded streetzim and picks the first one where both endpoints resolve — so a DC query finds the DC streetzim even with a baltics one also loaded. |
| `near_places(lat, lon, radius_km, kinds?, limit, zim?)` | Three-layer fast path, newest first: (1) **chips** — maps each `kind` to its `category-index/chip-<id>.json` via `ZimService.chipsForKind` (the web Find-page data) and reads only those; a broad kind (`restaurant`) returns the whole chip, a niche one (`pizza`) narrows within it; (2) **light categories** — `kinds=["place"]` → `category-index/place.json`; (3) **legacy poi bundle** — only on old ZIMs that still ship `poi.json`. A generic query (no `kinds`) or a kind with no chip falls through to scanning **every** `search-data/*.json` chunk (the web search-box data) by haversine distance. So new `--no-llm-bundle` ZIMs answer "restaurants near me" from one chip file, not an O(N) scan, and never depend on the removed LLM bundle. |
| `list_libraries` | ZIM metadata (`Name`, `Title`, `Description`, `Language`, `Creator`, `Publisher`, `Date`, `Tags`, `Counter`) + the classification bit from above. |

## Routing rules (parity with streetzim)

The engine reproduces streetzim's reference routers, and
`swift/Tests/MCPZimKitTests/StreetzimDifferentialTests.swift` checks it
against them on graphs written by streetzim's own builder (fixtures and
their generator in `swift/Tests/MCPZimKitTests/Fixtures/README.md`):

- **Drivable edges** (streetzim `isNoMotor()` / `modes.py` `edge_cost`):
  speed byte non-zero (0 marks a walk/bike record against a one-way) and
  neither `class_access` bit 9 nor a class ordinal 16–20 (path, footway,
  cycleway, pedestrian, steps — graphs built before bit 9 carry those at
  3–15 km/h). Every A*, BFS and snap test uses this predicate. Cost is
  `dist_m / (speed / 3.6)` seconds.
- **Snapping** (`SpatialGraph.nearest_node`, the worker's
  `snapNearestNode`): planar distance with longitude scaled by cos(lat);
  only vertices a car can leave, or edgeless ones; the first of the 6
  nearest whose forward drivable BFS reaches 32 nodes within 1 km of the
  nearest, else of the 48 nearest within 150 m; a destination also accepts
  an edgeless vertex that a drivable edge in its own cell enters (the end of
  a one-way spur); otherwise the nearest. Monolithic graphs get the same
  rules (incoming edge from anywhere). Additionally, longitudes wrap across
  the antimeridian.
- **Monolithic graphs** (`aStar`): plain admissible A*, no pop budget,
  heuristic ceiling = the graph's fastest drivable edge (≤ 100 km/h on
  streetzim graphs). Same optimum as `streetzim.routing.astar.find_route`.
- **Spatial graphs** (`aStarSpatial`): `spatial_astar.find_route_spatial`
  for cars — SZTR turn restrictions (NO bans the last step, ONLY allows only
  it when a car may take it; via-node and via-way paths), a 45 s U-turn
  penalty unless the node has no other way on (steers the search, not
  reported), second arrivals within 16 junctions of a restriction, sparse
  open-addressing state. Heuristic haversine ÷ 100 km/h (streetzim's fastest
  class).
- **Strategy chain** (`routeSpatial`, the worker's
  `findRouteSpatialFiltered`): admissible pass only up to 200 km crow-fly
  (500k pops); after a bail (or a skipped admissible pass) a destination in
  a pocket no drivable edge enters answers "no route" at once
  (`destComponentClosed`); weighted ×1.25 (400k pops, skipped above
  800 km); greedy ×1.875 (500k pops). An exhausted open set ends the chain
  as "no route".
- **Not ported:** the worker's two-pass highway-tier fallback (reached only
  after all three passes bail), its pocket re-snap, and walking / cycling
  profiles.

## Search contract (verified against streetzim)

Verified against streetzim `203250a` (2026-11): the writer
(`cloud/search_shards.py`, the search passes `_search_bucket` /
`_search_emit_chunks` in `streetzim/zim_writer.py`, `cloud/chip_shards.py`,
`cloud/chip_rules.py`), its reader of record, the map viewer
(`resources/viewer/src/index/300-search.js`, `230-chip-shards.js`), its docs
(`docs/search-records.md`, `docs/search-prefix-locality.md`,
`docs/find-chip-shards.md`) and its tests (`tests/search_*_js.test.mjs`,
`tests/test_search_*.py`). `tests/fixtures/streetzim/search_generate.py`
(needs a streetzim checkout; not run by the tests) regenerates the tables
`StreetzimSearchParityTests` (Swift) and `tests/test_streetzim_search_parity.py`
(Python) check: keys for 95 names in every script, the fold over every
Unicode 3.2 code point, and real search-data written by streetzim's own
passes (character, tier, range and hash leaves; a pre-2026-09-16 hash split,
flat and tree-shaped; a word-rule-1 ZIM; exact-name streets behind hundreds of
POIs; a leaf hash-split two levels deep; places before their admin areas, as
builds write them; hot first words; old two-key hash fan-outs) with the leaves and the ranked
results the viewer gives for 137 queries.

### Records

`n` name, `t` type (`place`, `poi`, `street`, `water`, `park`, `peak`,
`airport`, `building`, `area`, `addr`, `admin`), `s` subtype, `a`/`o`
lat/lon (5 dp), `l` location label. Optional: `nn` own-script name ("北京大学"
beside `n` "Peking University"), `nl` English name of a build in another
language, `ln` `{lang: name}` names in other languages (`""` means "same as
`nn`"), `w`/`wsrc`/`q` Wikipedia/Wikidata, `ws`/`p`/`soc`/`brand`/`wd`/`cat`/
`source` (Overture), and for `admin` records `al` (admin_level 2–10), `bb`
(bbox), `alt` (other names), `osm`. Unknown keys are ignored. A record is
indexed and matched under every one of its names (`record_names`: `n`, `nn`,
`nl`, `alt`, `ln`).

### Fold and keys

* **Fold** (writer `norm`, viewer `SEARCH_SHARDS.fold`): NFKD, drop every code
  point whose canonical combining class is not 0, lowercase (Python's
  `str.lower`, including final-sigma). Not "strip every mark": Indic vowel
  signs and Thai vowels (class 0) stay. Consequences readers must reproduce:
  "أحمد"/"إمارة"/"آمل" fold to a bare alef (`u627`), "ガ" to "カ", "ｶﾞ" to "カ",
  Hangul syllables to jamo ("서울" → `u1109`), "ﬁ" to "fi", "Ｔｏｋｙｏ" to
  "tokyo", "①" to "1", "İ" to "i"; "ł", "ø", "đ", "ß" have no decomposition
  and stay ("Lodz" does not find "Łódź" on the map either).
* **Words** (`words(folded, rule)`): manifest `word_rule` absent = rule 1
  (every ZIM before 2026-10): runs of letters/digits; `2`: marks continue a
  word but never start one. Only Thai, Lao, Khmer, Myanmar, Indic, Tibetan,
  Javanese/Balinese names differ between the rules.
* **Keys** (`prefix_key`): `u<hex>` of a non-ASCII first code point, else
  two characters of `[a-z0-9_]` (anything else, a non-ASCII second
  character, or a missing one → `_`). A record is filed under the key of its
  whole name's first two folded characters (spaces as `_`: "45 Broadway" →
  `45`) and under the key of every word of 2+ characters, for each of its
  names. Every writer keyed folded text (before 2026-09-03 the whole-name key
  was taken from the raw name's first two characters, which differs only
  for names stored decomposed), so a reader computes one key per word — no
  "raw codepoint" candidate.
* **Leaf names**: `{key}` (plain), `{key}-{h}…` (FNV-1a name-hash split,
  16 buckets per level, one hex digit, up to depth 5; a level where ≥ 75 %
  of records share a bucket is split by record index instead, so only the
  first level is predictable — `Geocoder.subBucketFor` hashes the raw `n`),
  `{key}~{path}~{tier}` (character paths: one token per code point after the
  key — an ASCII character, `u<hex>`, the terminal `_e`, or a range
  `r<lo>.<hi>` of sibling code points; a key starting with `u`, even ASCII
  `un`, paths from the word's second code point), and hash children of
  those (`ca~r~r~a-3`). Tiers: `c` place/airport/peak/park/water/admin,
  `p` POI and anything else, `s` streets, `a` addresses.
* **Manifest**: `sub_chunks[key]` is the exact leaf union of a split key
  (older united-states/europe ZIMs shipped `[]` with the fan-out one level
  down, reachable only by scanning names under `key-` / `key~`);
  `char_split[key]` (no ranges) or `char_ranges[key]` (with ranges) lists the
  declared paths.

### Which leaves a query reads (viewer `getPrefixes`)

For each word of the folded query (2+ code points; 2+ UTF-16 units under
rule 1) and then for the whole folded query (whitespace as `_`): if the key
has declared paths, the leaves of every path that is a prefix of the typed
tokens or that they are a prefix of (range tokens match by code point), tier
`c`, then `p`, then `s`, and `a` only when the query has an ASCII digit and
4+ ASCII word characters; a typed path matching no declared path means no
records. Otherwise every leaf of the key (`expandPrefix`). When the targeted
leaves give fewer than 5 results the viewer re-reads every leaf of the same
keys (mid-word hits).

### Matching and ranking (viewer `_szFormsContain`, `_szTextScore`, `scoreResults`)

A record matches when one of its folded names (`n`, `nn`, `nl`, `ln`; for
`admin` also `alt`, "<name> <s>" and "<s> of <name>", matched word by word
with "of/de/du/des/del/di/la/le/the" skippable) contains the folded query;
addresses only when the query has a digit. Score: per query word +10 at a
word start, +1; +50 when a form is the query (not for an `ln`-only name);
+25 when a form starts with it; type bonus admin 25, place 20, airport 15,
peak/park 10, water/poi 5, building 3; place subtype city 200, county 80,
region 60, town 30, suburb 10, village 8, neighbourhood 4; admin_level 2:
200 … 10: 10. Same `n` at the same point counts once, and an `admin` record
hides a non-admin record with its name and point. The viewer multiplies by a
proximity factor; mcpzim has no map view and ranks by the text score, ties
in reading order.

### How mcpzim reads them (and where it deliberately differs)

The viewer streams every leaf of `getPrefixes` in a desktop browser.
`geocode` (`DefaultZimService.searchPair`, Python `Geocoder.search`) reads
exactly the same leaves and ranks exactly as the viewer does, so **on any
ZIM where no read budget is reached its results are the viewer's** (the
parity tests check this on every fixture):

1. **First pass:** every group `getPrefixes` reads (each query word's
   targeted leaves or whole prefix, and the whole query's), within 96 MB.
2. **Re-read**, when that gives fewer than 5 results and some group was
   targeted (as in `doSearchWords`; not when the plan names no leaf at all,
   where the viewer shows "no results" at once): every leaf of the same
   prefixes, minus those already read, within 48 MB, merged with the first
   pass.

Matches are the viewer's `streamFilterChunks` + `scoreResults`
(`BestMatches`): the first 20,000 matches in the viewer's reading order (its
`MAX_RESULTS`), deduplicated on name and point (a place at an admin area's
name and point is dropped without counting as that copy, so the area listed
after it is kept), ordered by score with ties in the viewer's leaf order —
not the order leaves were read in. A match is held as its score, a locator
(leaf, index) and its dedup key (~40 bytes in Swift: a full set of 25,000
measured at 2.5–3.1 MB of RSS, against ~90 MB when decoded records were kept; Python
7 MB against 29 MB); the winning records are re-read from their leaves at
the end. Reading stops, exactly, once the 20,000 matches are held and every
unread leaf comes later in the viewer's order than the 20,000th match's
leaf: the viewer stops fetching there, so nothing it reads after can change
its answer. No other early stop is provably exact (any later leaf can hold
a higher-scoring or tie-winning record).

The budgets therefore only matter on a ZIM where a pass does not fit (a
continent's hot prefix); there leaves are read most precise first, so
results degrade toward the exact name: the whole query's group, then the
targeted groups smallest first (by manifest record counts), then the
untargeted ones (a 2-character word's whole prefix; an old hash fan-out with
the branch an exact name hashes to first); inside a group, the smallest
leaves first (a leaf the writer never had to split is where a rare name
sits: "Main Street"'s 2 streets before 16 hash leaves of "Main Street Deli
N"). On one ZIM every query variant (`geocodeVariants`, Swift) is answered
from one scan of each leaf. Other deliberate differences:

* No proximity factor (no map centre).
* `kinds=["addr"]` reads addresses, and plans the `a` tier of a split
  prefix, without a digit in the query.
* A leaf hash-split two levels deep (`ca~r~r~e~s-3-a`, every first-level
  bucket split again, so no `ca~r~r~e~s-3` chunk) is resolved: every
  ancestor of a hash leaf is registered. The viewer's `_hashParents`
  registers only the immediate parent and reads nothing there (so it shows
  no results); the parity tables use the viewer with that patched and record
  what the real one reads and returns (`realLeaves`, `realResults`).
* `sub_chunks` chains deeper than 32 levels (the writer nests at most 5)
  are malformed and not followed.
* On a pre-2026-09-16 hash-split prefix the branch an exact name hashes to
  is read first, but reading no longer stops at the first exact match (a
  same-name city elsewhere outranks it in the viewer).
* A "…, <place>" qualifier (`geocodeVariants`) is compared under the
  writer's fold and, as before the fold changed, under Foundation's
  diacritic folding (", Tromso" still matches "Tromsø" where Foundation
  folds ø).
* Not supported, as in the current viewer: one-character queries reading
  every chunk that starts with the character; the pre-`u<hex>` layout that
  filed every non-ASCII name under `__`; `_add_search_in_memory` ZIMs (small
  builds and tests) that keyed `name.lower()[:2]` with non-ASCII kept
  literally (`zü`).

## Model-facing trimming (what the LLM actually sees)

The raw route payload is 50+ KB for country-scale trips. We trim it inside
`ChatSession.trimForModel(...)` before handing to Gemma 4:

- `polyline` → `{points: N, first: [lat,lon], last: [lat,lon]}` (the UI still
  gets the full array from the untrimmed tool trace — used by the MapKit/
  WKWebView route overlay).
- `turn_by_turn` → first 20 items + `turn_by_turn_total` count.
- `roads` → same, first 20 + `roads_total`.
- Distance reformatted to the host locale (`"104.8 mi"` on US, `"168.6 km"`
  elsewhere); duration reformatted to `"2h 32m"`.
- For `search`: cap at top 10 hits; for `get_article`: cap at 24 KB of text.

So anything you pack into a record beyond `name/type/subtype/location/lat/lon`
we'll happily forward or use, but short, skim-friendly strings serve Gemma 4
better than raw HTML or long metadata blobs.

## Classification signals (so the tool-picker on the LLM side knows what to call)

`classifyZim` checks, in order:

1. `routing-data/graph.bin` or `routing-data/graph.json` entry present → streetzim.
2. `map-config.json` present → streetzim.
3. Name/filename prefix `"streetzim"` / `"street_"` → streetzim.
4. Tag `"streetzim"` → streetzim.

Any of those will flip the ZIM into the streetzim tool set. Currently they're
mutually equivalent; if one is cheaper to emit than the others, that's fine.

## Asks that would unlock new offline-only capabilities

Prioritized by ROI for the MCP agent, not necessarily by your cost:

1. **`streetzim-meta.json`** — single small file with:
   - bbox (minLat, minLon, maxLat, maxLon),
   - display name for the covered region,
   - generator date,
   - `hasRouting`, `hasSatellite`, `hasWikidata` flags,
   - POI count per category,
   - geom graph size (nodes, edges), address count.

   Lets us surface a `zim_info` tool so the agent can reason "does this ZIM
   cover my query area?" before calling anything expensive. We'd also use
   `hasSatellite` to decide whether to expose the satellite toggle in the
   WKWebView.

2. **Wikipedia/Wikidata cross-refs on POI records** — see the dedicated
   "Cross-ZIM linking" section below for the full field spec.

3. ~~**Category index**~~ — ✅ **SHIPPED.** streetzim now emits
   `category-index/manifest.json` + per-kind `category-index/chip-<id>.json`
   (11 Find-page chips: restaurants, cafes, …) and light
   `category-index/<slug>.json` categories. `near_places` reads only the
   relevant chip(s) instead of scanning every prefix — one file read for
   broad queries like *"top museums near me"*. The earlier `poi`/`addr`/
   `street` "LLM bundle" was retired (`--no-llm-bundle`); mcpzim reads the
   same chips the web Find page uses. Mapping lives in
   `ZimService.chipsForKind`, mirroring streetzim `cloud/chip_rules.py`.

Lower priority:

4. **Boundary polygons** (`boundaries/*.geojson`) — polygon-in-polygon for
   *"what neighborhood is this?"*. Already expressible via vector tiles if
   we render a WKWebView; lower urgency on the native tool path.

5. **Coarse LLM-friendly elevation grid** — we can stick with your vector
   tiles for visual; only worth exposing as a tool if we get questions like
   *"is this route hilly?"*.

## Cross-ZIM linking (streetzim ↔ Wikipedia) — data spec

The high-value agent flow we want to unlock is:

> User: *"tell me about this neighborhood"*
> Agent: calls `near_places(lat, lon, radius)` → gets N POIs each carrying
> a Wikipedia article path → calls `get_article` on each against the
> locally-loaded Wikipedia ZIM → synthesises a summary across all of them.

This works entirely offline (streetzim ZIM + Wikipedia ZIM on the same
device), but needs the streetzim generator to surface the linkage already
present in the OSM source. Concretely:

### Fields needed on POI records (in `search-data/<prefix>.json` chunks)

Add the following **optional** string fields alongside the existing
`name / type / subtype / location / lat / lon`:

| Field | Source | Example | Notes |
| --- | --- | --- | --- |
| `wikipedia` | OSM tag `wikipedia` | `"en:Lincoln_Memorial"` | Keep the `<lang>:<Article_Title>` form — mirrors OSM exactly, no normalization needed. |
| `wikidata` | OSM tag `wikidata` | `"Q162458"` | Future-proof for switching Wikipedia languages / editions. |

Same thing applies to rows in **category-index files** (when/if those ship)
so we don't lose the cross-ref in the faster path.

The build-time cost is trivial — `osmium tags-filter` already produces
tag-dict output, so adding two more columns is the 4-line change mentioned
in the team's feedback.

### Fields useful at the ZIM-meta level (`streetzim-meta.json`)

| Flag | Purpose |
| --- | --- |
| `hasWikidata` | Already on the team's do-soon list. Lets us conditionally emit the chaining instruction in the LLM tool preamble. |
| `wikiCrossRefCount` | Optional. How many POIs carry a `wikipedia` tag. If small (say <50), the agent can budget one `get_article` per hit without blowing context. |
| `wikipediaLang` | e.g. `"en"`. Saves the agent from parsing `wikipedia` strings to guess the ZIM edition. |

### Path format conventions we'll rely on

- `wikipedia` uses the raw OSM format (`<lang>:<Title>`). We'll split once
  at the first `:`, URL-unescape the right-hand side, and map to our
  Wikipedia ZIM path (`A/<Title>`) on our end.
- Don't normalise underscores vs. spaces — the ZIM's own URL table will
  do the right thing when we ask `get_article`.
- If multiple Wikipedia tags exist (`wikipedia=en:X;de:Y`), emit them
  all in the `wikipedia` field as a `;`-separated list so we can pick the
  one whose edition we have locally. Multi-language users will care.

### Edge cases / non-goals

- **No need to validate** that the article exists on HF, Wikipedia, or
  anywhere else. We check existence locally via `ZimReader.read(path:)`
  when the agent is about to cite it. A dead link is a non-event.
- **No need to dedupe** wiki paths across POIs. The agent will, because
  it's cheap.
- **Don't embed article text** in streetzim — the whole point is that the
  Wikipedia ZIM is a separate artifact; duplicating would double the
  on-disk footprint.

### How we'll consume it

Once those fields are present:

1. `MCPToolAdapter.encodePlace` starts forwarding `wikipedia` / `wikidata`
   to the model — one-line change, no new schema.
2. `near_places` trimForModel surfaces `wiki_paths: [string]` (unique,
   preserved order) in the top-level of the result so Gemma sees "these
   articles are available" in one glance.
3. System-turn prompt fragment (appended only when `hasWikidata`):
   > *"If a result includes a `wikipedia` field, you may call `get_article`
   > with `path: "A/" + title_after_colon` to read the full article and
   > synthesise."*
4. Optional: a higher-level `summarize_area(lat, lon, radius_km)` tool
   that hides the fan-out. If your model is too small to orchestrate the
   chain reliably, this single tool does it server-side (client-side in
   our case, but same idea). We won't implement it until we've watched
   Gemma try the raw chain a few times.

## Current route rendering

SwiftUI MapKit polyline + origin/destination markers, pulled from the
untrimmed tool payload in `ToolCallTrace.rawResult`. We're about to swap
this for a `WKWebView` that embeds your viewer's zoom, layer toggles and
(when available) satellite tiles, so users get parity with what a browser
on the ZIM gets. The WKWebView will use a custom `WKURLSchemeHandler` that
serves ZIM entries via `LibzimReader.read(path:)` — no HTTP server needed.
Any additional tile or style endpoint your viewer reaches at runtime
(`/api/tiles/…`, etc.) needs to resolve to a ZIM entry path for this to
work offline.
