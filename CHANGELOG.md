# Changelog

Notable changes to Zimfo (the iOS/macOS app), its engine MCPZimKit, and the
`mcpzim` Python MCP server. Earlier history is in `git log`.

## Unreleased (2026-11-28)

A reliability and usability pass across the whole repository, and a rework
of routing and place search so both engines behave like streetzim's own
router and map viewer. App-side Swift changes were verified on Linux only
(the MCPZimKit test suite through a patched overlay); **the iOS/macOS app
needs a Mac build before release.**

### Routing (app and Python server)

Both engines now follow streetzim's routing rules. Each is tested against
graphs built by streetzim's own builder, with expected answers from its
reference router and the viewer's routing worker.

- **Current maps route again.** The app reads the spatial index streetzim
  writes today (SZCI v3 cells with inline coordinates); before, every such
  map had no routing. The Python server reads SZRG v2–v5 graphs, chunked
  graphs and spatial-only maps.
- **Cars stay on car roads.** Footways, steps, cycleways and other ways
  closed to motor vehicles are never driven, and one-way streets are only
  driven one way. Both used to be allowed.
- **Turn restrictions are obeyed** on maps that carry them (no-left-turn,
  only-straight-on, via-way restrictions), with streetzim's U-turn penalty.
- **Better start and end points.** An endpoint snaps to a junction a car
  can actually leave (or, for a destination, reach), not a footpath, a
  private fragment or the end of a one-way spur.
- **The right map for the trip.** With several maps loaded, the trip is
  routed on a map that covers both ends, closely covered maps first. A
  point more than 25 km from every road is reported as outside the map
  instead of being snapped to the map's edge. Maps that reach across the
  ±180° line route across it.
- **Bounded searches.** Route searches follow the viewer's budgets: exact
  up to 200 km, then faster approximate passes. A destination in a closed
  pocket (a ferry-only island) answers "no route" at once. A search that
  exhausts every budget says so instead of sweeping a whole country.
- Route polylines follow each road's geometry in the right direction, end
  to end.
- Python results gain `snapped_origin`, `snapped_destination` and
  `turn_restrictions` fields (additive).
- Hardened against malformed map data: forged cell indexes, short or
  looping turn-restriction records and corrupt cells fail cleanly instead
  of crashing the app or hanging. The app's map-data cache keeps to its
  64 MB budget under concurrent routes.

### Place search and geocoding (app and Python server)

Search reads streetzim's index the way streetzim writes it and the map
viewer searches it. On any map where the reading budgets below are not hit,
results match the viewer's.

- **Names in every script are found.** Lookups use the writer's own keys,
  so Korean, Arabic, Japanese kana, full-width and ligature names, and
  "Zürich", "École", "İstanbul" no longer miss. Greek final sigma matches.
- **Every name of a place is searched**, not only the main one: "Genf",
  "Ginevra", "北京大学", "City of Alexandria", "Arlington County".
- **Viewer ranking**: word-start matches, exact and prefix names, type and
  admin-level bonuses, duplicates merged, and an admin area shown in place
  of the town at the same point.
- **Big maps stay fast.** Reading is limited to 96 MB of index (plus 48 MB
  for a second pass when fewer than 5 results turn up), most specific index
  parts first, and stops at the viewer's 20,000-match cap. Matches are held
  compactly: a large result set takes about 3 MB in the app.
- **Location qualifiers**: "Springfield, IL", "Palo Alto, CA", "Munich, DE"
  resolve; region codes expand to the names the map records use, and a real
  qualifier ("…, Salinas") is still a hard filter.
- **"Restaurants near me" works on current maps.** Large category files
  (geo-sharded) and the merged "food" category are read; category files
  split by name are read too.
- Article search interleaves results across loaded archives (title hits,
  then full-text hits, then maps) and no longer repeats the page title in
  snippets.

### Zimfo app

Conversation
- Ordinary turns are no longer hijacked by follow-up heuristics: picks like
  "take me to the second one" work; "is there a pharmacy near me" and
  "pizza nearby" search the right category; "the bridge that collapsed in
  Baltimore" is a new subject; "which galaxies are nearby" goes to the
  model; "Is the universe open or closed?" is answered.
- Questions that need a location, a map or a library that isn't there, and
  route errors, get a direct answer instead of a long model loop ending in
  "I don't see an answer to that". The Mac says to name the place, since it
  has no location fix.
- Tool arguments from small models are read as sent: native integers,
  quoted numbers, a single string for a list, `from`/`to` aliases. Missing
  or invalid arguments return an error naming the problem instead of a
  confident wrong answer (e.g. a route from 0, 0).
- `distance_to`, `route_status` and `what_is_here` results are rendered;
  numeric 0 and 1 are no longer shown to the model as `false`/`true`.

Stability
- Stop works while a turn waits on its prompt build; a second turn can no
  longer start inside the first; a model chosen during another download no
  longer leaves both in memory.
- External archives whose bookmarks fail to resolve on one launch are kept
  (and retried) instead of being deleted from the library.
- Voice: no double sends from a late recognizer result; one recognizer at a
  time; offline first use falls back to the system voice; playback can't
  hang after an audio route change; a refused send says why.
- llama.cpp output no longer turns multi-byte characters split across
  tokens into U+FFFD.

Downloads, sharing and Siri
- The download catalog matches the current Kiwix and StreetZIM pages (all
  Wikipedia editions and all 134 map regions); stale pinned URLs replaced.
- Downloads the system cancelled come back as resumable; download errors
  are readable; a failed catalog load retries on the next visit.
- Nearby Sharing reports a lost source and offers Reconnect, and explains a
  denied Local Network permission.
- Siri directions check for a map first and speak route errors.
- Session logs are excluded from device backups.

### Python MCP server (`mcpzim`)

- Works on current releases: `mcp` held to 1.x (≥ 1.23; 2.x removed
  FastMCP), python-libzim 3 and 4.
- HTTP transports are stateless with JSON responses, so one-shot POSTs
  (curl, the Android sample) work; `--host 0.0.0.0` no longer answers every
  client with 421.
- `get_article` pages long articles (`max_chars`, `offset`, `next_offset`)
  and tolerates near-miss paths; redirect chains are bounded.
- Clearer errors for unknown archives, invalid coordinates and non-routing
  maps; a map that failed to load is not re-read on every request.

### Release tooling

- `ios/scripts/testflight-upload.sh` tells outcomes apart: exit 3 means the
  upload was accepted and only internal-group assignment failed (re-run the
  printed command; don't upload again); exit 4 means App Store Connect
  rejected the build (upload a new one).
- `mcp-deploy-verify.sh` no longer reports a rejected install as success;
  `mcp-report.sh` runs on macOS awk; `logpipe/ingest.sh` reports bucket
  errors instead of "no logs yet".

### Documentation and privacy

- The privacy policy, site, README and `docs/APP_PRIVACY_DISCLOSURE.md` now
  describe the opt-in "Share debug logs for analysis" upload accurately.
- `docs/STREETZIM_CONSUMPTION.md` documents the routing rules and the
  search contract as verified against streetzim, and every deliberate
  difference from the viewer.
- The TestFlight runbook names the gate lines the upload actually prints;
  `HOW_TO_BUILD.md`'s broken code fence is fixed.

### Known differences from streetzim

- Not ported: the viewer's last-resort highway fallback, its pocket
  re-snap, and walking/cycling routes. Python does not read the legacy
  SZCI v1/v2 spatial layouts (it uses `graph.bin` when present).
- Maps without a spatial index snap with the spatial rules, not the
  viewer's plain nearest-road snap.
- Same-named roundabouts and slip roads merge into one turn-list entry.
- Search has no map-centre proximity factor, resolves deeply split index
  leaves the viewer can't, and can differ from the viewer only where a
  reading budget is reached.
