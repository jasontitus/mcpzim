// SPDX-License-Identifier: MIT
//
// Regressions from the 2026-11 reliability review: routes computed on a map
// that does not contain the endpoints, an inadmissible A* heuristic on fast
// roads, geocoder misses for accented / dotted / "City, ST" queries, search
// that only ever consulted one archive, and the Siri knowledge path.

import XCTest
@testable import MCPZimKit

final class RoutingAndLookupReliabilityTests: XCTestCase {

    // MARK: - Fixtures

    /// Serves a fixed set of entries; counts reads per path.
    private final class FixtureReader: ZimReader, @unchecked Sendable {
        let store: [String: (title: String, mime: String, content: Data)]
        let kind: ZimKind
        let titleHits: [ZimSearchHit]
        let existenceOnly: Set<String>
        private(set) var reads: [String: Int] = [:]

        init(kind: ZimKind,
             entries: [String: (title: String, mime: String, content: Data)] = [:],
             titleHits: [ZimSearchHit] = [],
             existenceOnly: Set<String> = []) {
            self.kind = kind
            self.store = entries
            self.titleHits = titleHits
            self.existenceOnly = existenceOnly
        }
        var metadata: ZimMetadata { ZimMetadata(name: "fixture") }
        var hasFullTextIndex: Bool { false }
        var hasTitleIndex: Bool { true }
        var hasRoutingData: Bool { kind == .streetzim }
        func read(path: String) throws -> ZimEntry? {
            reads[path, default: 0] += 1
            guard let e = store[path] else { return nil }
            return ZimEntry(path: path, title: e.title, mimetype: e.mime, content: e.content)
        }
        func readMainPage() throws -> ZimEntry? { nil }
        func searchTitles(query: String, limit: Int) throws -> [ZimSearchHit] {
            Array(titleHits.prefix(limit))
        }
        func hasEntry(path: String) -> Bool {
            existenceOnly.contains(path) || store[path] != nil
        }
    }

    private static func json(_ s: String) -> (title: String, mime: String, content: Data) {
        (title: "", mime: "application/json", content: Data(s.utf8))
    }

    /// A 2×2 street grid (~1.1 km a side) anchored at (lat, lon).
    private static func gridMap(lat: Double, lon: Double, bbox: Bool) -> FixtureReader {
        let nodes: [(Double, Double)] = [
            (lat, lon), (lat, lon + 0.01), (lat + 0.01, lon + 0.01), (lat + 0.01, lon),
        ]
        let d = haversineMeters(lat, lon, lat, lon + 0.01)
        let edges: [(Int, Int, Double, Int, Int)] = [
            (0, 1, d, 50, 1), (1, 2, d, 50, 1), (0, 3, d, 30, 2), (3, 2, d, 30, 2),
        ]
        let blob = encodeGraphV2(nodes: nodes, edges: edges, names: ["", "North Rd", "West Rd"])
        var entries: [String: (title: String, mime: String, content: Data)] = [
            "routing-data/graph.bin": (title: "", mime: "application/octet-stream", content: blob),
        ]
        if bbox {
            entries["streetzim-meta.json"] = json(
                #"{"bbox":{"minLat":\#(lat - 0.05),"minLon":\#(lon - 0.05),"maxLat":\#(lat + 0.05),"maxLon":\#(lon + 0.05)}}"#)
        }
        return FixtureReader(kind: .streetzim, entries: entries)
    }

    private func route(_ svc: DefaultZimService, from o: (Double, Double), to d: (Double, Double),
                       zim: String? = nil) async throws -> Route {
        try await svc.planDrivingRoute(RouteRequest(
            originLat: o.0, originLon: o.1, destLat: d.0, destLon: d.1, zim: zim))
    }

    // MARK: - Route coverage

    func testRouteFromOutsideTheOnlyMapIsRefusedNotSnapped() async throws {
        // GPS ~500 km from the map: the origin used to snap to the map's
        // nearest corner and return a confident 1 km route.
        let svc = DefaultZimService(readers: [(name: "bay.zim", reader: Self.gridMap(lat: 0, lon: 0, bbox: false))])
        do {
            _ = try await route(svc, from: (4.5, 0), to: (0.01, 0.01))
            XCTFail("route from outside the map was accepted")
        } catch ZimServiceError.routeOutsideCoverage(let name) {
            XCTAssertEqual(name, "bay.zim")
        }
        // Same with the map pinned explicitly.
        do {
            _ = try await route(svc, from: (0, 0), to: (4.5, 0), zim: "bay.zim")
            XCTFail("route to outside the map was accepted")
        } catch ZimServiceError.routeOutsideCoverage { }
        // And inside the map it still routes.
        let ok = try await route(svc, from: (0, 0), to: (0.01, 0.01))
        XCTAssertEqual(ok.roads.map(\.name), ["North Rd"])
    }

    func testUnpinnedRouteUsesTheMapThatCoversTheTrip() async throws {
        // The first loaded map used to be picked regardless of coordinates.
        for bbox in [true, false] {
            let svc = DefaultZimService(readers: [
                (name: "first.zim", reader: Self.gridMap(lat: 0, lon: 0, bbox: bbox)),
                (name: "second.zim", reader: Self.gridMap(lat: 10, lon: 10, bbox: bbox)),
            ])
            let r = try await route(svc, from: (10, 10), to: (10.01, 10.01))
            XCTAssertEqual(r.origin.lat, 10, accuracy: 1e-6, "bbox=\(bbox)")
            XCTAssertEqual(r.roads.map(\.name), ["North Rd"])
        }
    }

    func testMapWhoseBBoxExcludesTheTripIsNeverLoaded() async throws {
        let far = Self.gridMap(lat: 0, lon: 0, bbox: true)
        let near = Self.gridMap(lat: 10, lon: 10, bbox: true)
        let svc = DefaultZimService(readers: [(name: "far.zim", reader: far), (name: "near.zim", reader: near)])
        _ = try await route(svc, from: (10, 10), to: (10.01, 10.01))
        XCTAssertEqual(far.reads["routing-data/graph.bin"] ?? 0, 0)
    }

    func testTripOutsideEveryDeclaredBBoxIsReported() async throws {
        let svc = DefaultZimService(readers: [(name: "only.zim", reader: Self.gridMap(lat: 0, lon: 0, bbox: true))])
        do {
            _ = try await route(svc, from: (40, 40), to: (40.01, 40.01))
            XCTFail("expected routeOutsideCoverage")
        } catch let error as ZimServiceError {
            guard case .routeOutsideCoverage = error else { return XCTFail("got \(error)") }
            XCTAssertTrue(error.localizedDescription.contains("outside the area covered"),
                          error.localizedDescription)
        }
    }

    // MARK: - A* admissibility

    func testAStarTakesTheMotorwayWhenItIsFasterThan100KmH() throws {
        // Direct 13 km at 110 km/h (425 s) vs 1 km + 12 km at 130 km/h
        // (360 s). With the heuristic capped at 100 km/h, h(M) overestimated
        // and A* settled on the slower direct road.
        let nodes: [(Double, Double)] = [(0, 0), (0, 0.00001), (0, 0.1169)]
        let edges: [(Int, Int, Double, Int, Int)] = [
            (0, 2, 13_000, 110, 1),
            (0, 1, 1_000, 130, 2),
            (1, 2, 12_000, 130, 2),
        ]
        let graph = try SZRGGraph.parse(encodeGraphV2(nodes: nodes, edges: edges,
                                                      names: ["", "Old Road", "Motorway"]))
        let r = try XCTUnwrap(aStar(graph: graph, origin: 0, goal: 2))
        XCTAssertEqual(r.roads.map(\.name), ["Motorway"])
        XCTAssertEqual(r.durationSeconds, 360, accuracy: 0.5)
    }

    func testMonolithicNearestNodeWrapsTheAntimeridian() throws {
        let nodes: [(Double, Double)] = [(-16.8, 179.95), (-16.8, -179.9995)]
        let graph = try SZRGGraph.parse(encodeGraphV2(nodes: nodes, edges: [], names: [""]))
        XCTAssertEqual(graph.nearestNode(lat: -16.8, lon: 179.9999), 1)
        XCTAssertEqual(graph.nearestNode(lat: -16.8, lon: 179.96), 0)
    }

    // MARK: - Geocoder keys and matching

    func testPrefixKeysFollowCodepointsNotGraphemes() {
        // streetzim's writer keys the FOLDED name (cloud/search_shards.py
        // prefix_key: NFKD, combining marks dropped, lowercase), and so did
        // every older writer. "İ" folds to "i", decomposed and precomposed
        // accents both vanish. These used to pin "i_", "ue5", "ue9" and
        // "z_": keys of the raw codepoint, which no writer emits
        // (StreetzimSearchParityTests checks the writer's own keys).
        XCTAssertEqual(Geocoder.normalizePrefix("İstanbul"), "is")
        XCTAssertEqual(Geocoder.normalizePrefix("e\u{301}cole"), Geocoder.normalizePrefix("école"))
        XCTAssertEqual(Geocoder.normalizePrefix("A\u{30A}lesund"), "al")
        XCTAssertEqual(Geocoder.prefixCandidates("A\u{30A}lesund"), ["al"])
        XCTAssertEqual(Geocoder.normalizePrefix("New York"), "ne")
        XCTAssertEqual(Geocoder.normalizePrefix("東京"), "u6771")
        XCTAssertEqual(Geocoder.normalizePrefix("École"), "ec")
        XCTAssertEqual(Geocoder.normalizePrefix("Zürich"), "zu")
        XCTAssertEqual(Geocoder.normalizePrefix("a"), "a_")
        XCTAssertEqual(Geocoder.normalizePrefix(""), "__")
    }

    func testPrefixCandidatesAreTheWritersKeyOnly() {
        // There is no second, "literal" key: the writer never keyed raw
        // accented codepoints.
        XCTAssertEqual(Geocoder.prefixCandidates("École"), ["ec"])
        XCTAssertEqual(Geocoder.prefixCandidates("Zürich"), ["zu"])
        XCTAssertEqual(Geocoder.prefixCandidates("Boston"), ["bo"])
        XCTAssertEqual(Geocoder.prefixCandidates("東京"), ["u6771"])
    }

    func testRankIgnoresDiacriticsAndToleratesDegenerateArguments() {
        let records: [[String: Any]] = [
            ["n": "Montréal", "t": "place", "a": 45.5, "o": -73.6],
            ["n": "Main Street", "t": "street", "a": 1.0, "o": 1.0],
            ["n": "Main Street", "t": "street", "a": 2.0, "o": 2.0],
        ]
        XCTAssertEqual(Geocoder.rank(records: records, query: "Montreal", limit: 5).map(\.name), ["Montréal"])
        // Negative limit used to trap in `prefix(_:)`.
        XCTAssertEqual(Geocoder.rank(records: records, query: "main", limit: -1).count, 0)
        // `kinds: []` is "no filter", as in the Python geocoder.
        XCTAssertEqual(Geocoder.rank(records: records, query: "main", limit: 5, kinds: []).count, 2)
        // Equal scores keep file order.
        XCTAssertEqual(Geocoder.rank(records: records, query: "main", limit: 5).map(\.lat), [1.0, 2.0])
    }

    private func placesService() -> DefaultZimService {
        let reader = FixtureReader(kind: .streetzim, entries: [
            "search-data/manifest.json": Self.json(#"{"chunks":{"mo":1,"pa":1,"ec":1,"un":1}}"#),
            "search-data/mo.json": Self.json(#"[{"n":"Montréal","t":"place","s":"city","a":45.5,"o":-73.6,"l":"Québec"}]"#),
            "search-data/pa.json": Self.json(#"[{"n":"Palo Alto","t":"place","s":"city","a":37.44,"o":-122.14,"l":"California"}]"#),
            "search-data/ec.json": Self.json(#"[{"n":"École Polytechnique","t":"poi","s":"university","a":48.71,"o":2.21,"l":"Palaiseau"}]"#),
            "search-data/un.json": Self.json(#"[{"n":"Union Square Cafe","t":"poi","s":"cafe","a":37.788,"o":-122.407,"l":"San Francisco"}]"#),
        ])
        return DefaultZimService(readers: [(name: "osm.zim", reader: reader)])
    }

    func testGeocodeFindsAccentedNamesFromPlainSpelling() async throws {
        let hits = try await placesService().geocode(query: "Montreal", limit: 3, zim: nil, kinds: nil)
        XCTAssertEqual(hits.map(\.name), ["Montréal"])
    }

    func testGeocodeReachesTheFoldedBucketForAnAccentedQuery() async throws {
        // A writer that strips diacritics files "École…" under "ec"; the
        // literal key "ue9" is absent from this manifest.
        let hits = try await placesService().geocode(query: "École Polytechnique", limit: 1, zim: nil, kinds: nil)
        XCTAssertEqual(hits.first?.name, "École Polytechnique")
    }

    func testGeocodeAcceptsStateCodeQualifierAndStrayWhitespace() async throws {
        let svc = placesService()
        // "CA" yields no checkable keyword; it used to reject every record.
        for q in ["Palo Alto, CA", "Palo Alto, California"] {
            let hits = try await svc.geocode(query: q, limit: 1, zim: nil, kinds: nil)
            XCTAssertEqual(hits.first?.name, "Palo Alto", q)
        }
        // Trailing whitespace made the full query look like a stripped
        // variant with an empty qualifier.
        let padded = try await svc.geocode(query: "Union Square Cafe \n", limit: 1, zim: nil, kinds: nil)
        XCTAssertEqual(padded.first?.name, "Union Square Cafe")
        // A real qualifier is still a hard constraint.
        let wrongTown = try await svc.geocode(query: "Palo Alto, Nevada", limit: 1, zim: nil, kinds: nil)
        XCTAssertTrue(wrongTown.isEmpty)
    }

    func testGeocodeClampsAbsurdLimits() async throws {
        let svc = placesService()
        for limit in [-1, 0, Int.max] {
            let hits = try await svc.geocode(query: "Palo Alto", limit: limit, zim: nil, kinds: nil)
            XCTAssertEqual(hits.map(\.name), ["Palo Alto"], "limit \(limit)")
        }
    }

    // MARK: - Search across archives

    private static func article(_ title: String, _ body: String) -> (title: String, mime: String, content: Data) {
        (title: title, mime: "text/html", content: Data(body.utf8))
    }

    func testSearchDrawsFromEveryArticleArchive() async throws {
        let wiki = FixtureReader(kind: .wikipedia, entries: [
            "Aspirin": Self.article("Aspirin", "<p>Aspirin is a medication.</p>"),
            "Aspirin_(album)": Self.article("Aspirin (album)", "<p>An album.</p>"),
            "Aspirin_poisoning": Self.article("Aspirin poisoning", "<p>Overdose.</p>"),
        ], titleHits: [
            ZimSearchHit(path: "Aspirin", title: "Aspirin"),
            ZimSearchHit(path: "Aspirin_(album)", title: "Aspirin (album)"),
            ZimSearchHit(path: "Aspirin_poisoning", title: "Aspirin poisoning"),
        ])
        let med = FixtureReader(kind: .mdwiki, entries: [
            "Aspirin": Self.article("Aspirin", "<p>Aspirin, also known as ASA.</p>"),
        ], titleHits: [ZimSearchHit(path: "Aspirin", title: "Aspirin")])
        let map = FixtureReader(kind: .streetzim, titleHits: [ZimSearchHit(path: "index.html", title: "Map")])
        let svc = DefaultZimService(readers: [
            (name: "wiki.zim", reader: wiki), (name: "med.zim", reader: med), (name: "map.zim", reader: map),
        ])
        let hits = try await svc.search(query: "aspirin", limit: 3, kind: nil)
        XCTAssertEqual(hits.map(\.zim), ["wiki.zim", "med.zim", "wiki.zim"])
        XCTAssertEqual(hits.map(\.path), ["Aspirin", "Aspirin", "Aspirin_(album)"])
        XCTAssertEqual(hits[1].snippet, "Aspirin, also known as ASA.")
        // The map archive only fills slots the article archives leave empty.
        let more = try await svc.search(query: "aspirin", limit: 10, kind: nil)
        XCTAssertEqual(more.last?.zim, "map.zim")
        XCTAssertEqual(more.count, 5)
        // A single archive keeps its own order.
        let wikiOnly = try await svc.search(query: "aspirin", limit: 10, kind: .wikipedia)
        XCTAssertEqual(wikiOnly.map(\.path), ["Aspirin", "Aspirin_(album)", "Aspirin_poisoning"])
    }

    func testSearchSnippetSkipsTheRepeatedTitle() async throws {
        let html = "<html><head><title>Duet</title></head><body><h1>Duet</h1><p>A duet is a composition for two performers.</p><h2>History</h2><p>Later.</p></body></html>"
        let wiki = FixtureReader(kind: .wikipedia, entries: ["Duet": Self.article("Duet", html)],
                                 titleHits: [ZimSearchHit(path: "Duet", title: "Duet")])
        let svc = DefaultZimService(readers: [(name: "wiki.zim", reader: wiki)])
        let hits = try await svc.search(query: "duet", limit: 1, kind: nil)
        let hit = try XCTUnwrap(hits.first)
        XCTAssertEqual(hit.snippet, "A duet is a composition for two performers.")
    }

    // MARK: - Launch prewarm

    func testPrewarmProbesTheSpatialIndexWithoutReadingIt() async {
        let spatial = FixtureReader(
            kind: .streetzim,
            entries: ["search-data/manifest.json": Self.json(#"{"chunks":{}}"#)],
            existenceOnly: ["routing-data/graph-cells-index.bin"])
        let svc = DefaultZimService(readers: [(name: "country.zim", reader: spatial)])
        await svc.prewarmStreetzims()
        XCTAssertEqual(spatial.reads["routing-data/graph-cells-index.bin"] ?? 0, 0)
    }

    // MARK: - Second review pass

    func testRegionCodesAreAHardConstraintNotADroppedOne() async throws {
        let reader = FixtureReader(kind: .streetzim, entries: [
            "search-data/manifest.json": Self.json(#"{"chunks":{"sp":2,"un":2}}"#),
            "search-data/sp.json": Self.json(#"[{"n":"Springfield","t":"place","a":42.1,"o":-72.6,"l":"Massachusetts, United States"},{"n":"Springfield","t":"place","a":39.8,"o":-89.6,"l":"Illinois, United States"}]"#),
            "search-data/un.json": Self.json(#"[{"n":"Union Square","t":"place","a":37.788,"o":-122.407,"l":"San Francisco, California"},{"n":"Union Square","t":"place","a":40.736,"o":-73.991,"l":"New York, New York"}]"#),
        ])
        let svc = DefaultZimService(readers: [(name: "us.zim", reader: reader)])
        func first(_ q: String) async throws -> Place? {
            try await svc.geocode(query: q, limit: 1, zim: nil, kinds: nil).first
        }
        let il = try await first("Springfield, IL")
        XCTAssertEqual(il?.lat, 39.8)
        let ma = try await first("Springfield, MA")
        XCTAssertEqual(ma?.lat, 42.1)
        for q in ["Union Square, NY", "Union Square in NY", "Union Square, NYC"] {
            let hit = try await first(q)
            XCTAssertEqual(hit?.lat, 40.736, q)
        }
        // A qualifier that can't be checked must not empty the answer.
        let unknownCode = try await first("Springfield, QX")
        XCTAssertNotNil(unknownCode)
    }

    func testCountryCodesAndCityOnlyLocationsDoNotLoseTheAnswer() async throws {
        let reader = FixtureReader(kind: .streetzim, entries: [
            "search-data/manifest.json": Self.json(#"{"chunks":{"mu":1,"jo":1,"sp":1}}"#),
            "search-data/mu.json": Self.json(#"[{"n":"Munich","t":"place","a":48.14,"o":11.58,"l":"Bavaria, Germany"}]"#),
            "search-data/jo.json": Self.json(#"[{"n":"Joe's Diner","t":"poi","a":37.44,"o":-122.15,"l":"Palo Alto"}]"#),
            "search-data/sp.json": Self.json(#"[{"n":"Springfield","t":"place","a":39.8,"o":-89.6,"l":"Springfield, IL"}]"#),
        ])
        let svc = DefaultZimService(readers: [(name: "w.zim", reader: reader)])
        for q in ["Munich, DE", "Munich, BY", "Joe's Diner, CA", "Springfield, IL"] {
            let hits = try await svc.geocode(query: q, limit: 1, zim: nil, kinds: nil)
            XCTAssertEqual(hits.count, 1, q)
        }
    }

    func testTitleHitsOutrankAnotherArchivesBodyHits() async throws {
        final class BodyOnly: ZimReader, @unchecked Sendable {
            var metadata: ZimMetadata { ZimMetadata(name: "med") }
            var kind: ZimKind { .mdwiki }
            var hasFullTextIndex: Bool { true }
            var hasTitleIndex: Bool { true }
            var hasRoutingData: Bool { false }
            private(set) var fullTextCalls = 0
            func read(path: String) throws -> ZimEntry? { nil }
            func readMainPage() throws -> ZimEntry? { nil }
            func searchTitles(query: String, limit: Int) throws -> [ZimSearchHit] { [] }
            func searchFullText(query: String, limit: Int) throws -> [ZimSearchHit] {
                fullTextCalls += 1
                return (0..<limit).map { ZimSearchHit(path: "Unrelated_\($0)", title: "Unrelated \($0)") }
            }
        }
        let wiki = FixtureReader(kind: .wikipedia, titleHits: (0..<20).map {
            ZimSearchHit(path: "Napoleon_\($0)", title: "Napoleon \($0)")
        })
        let med = BodyOnly()
        let map = FixtureReader(kind: .streetzim, titleHits: [ZimSearchHit(path: "index.html", title: "Map")])
        let svc = DefaultZimService(readers: [
            (name: "wiki.zim", reader: wiki), (name: "med.zim", reader: med), (name: "map.zim", reader: map),
        ])
        let hits = try await svc.search(query: "what is napoleon", limit: 5, kind: nil)
        XCTAssertEqual(hits.map(\.zim), Array(repeating: "wiki.zim", count: 5))
        // Title hits filled the page: no full-text pass, no map search.
        XCTAssertEqual(med.fullTextCalls, 0)
        XCTAssertEqual(map.reads.count, 0)
    }

    func testRoutedSpeedsAreClampedSoOneBadEdgeCannotDominate() throws {
        // A 255 km/h edge is a tagging error; route time and the heuristic
        // assume at most 140 km/h.
        let nodes: [(Double, Double)] = [(0, 0), (0, 0.1)]
        let graph = try SZRGGraph.parse(encodeGraphV2(nodes: nodes, edges: [(0, 1, 14_000, 255, 1)], names: ["", "Bad"]))
        let r = try XCTUnwrap(aStar(graph: graph, origin: 0, goal: 1))
        XCTAssertEqual(r.durationSeconds, 14_000 * 3.6 / 140, accuracy: 0.5)
    }

    func testPointJustOutsideATightBBoxStillRoutesUnpinned() async throws {
        // bbox is the grid ±0.05°; 0.08° is outside it but within the
        // 25 km snap tolerance of the grid's roads.
        let svc = DefaultZimService(readers: [(name: "m.zim", reader: Self.gridMap(lat: 0, lon: 0, bbox: true))])
        let r = try await route(svc, from: (-0.08, 0), to: (0.01, 0.01))
        XCTAssertEqual(r.roads.map(\.name).last, "North Rd")
    }

    func testPointFarFromAnyJunctionIsRefusedNotRoutedFromAFarJunction() async throws {
        // One 80 km edge with no interior node: its midpoint is 40 km from
        // both junctions. Routing it from a junction reported a wrong trip
        // (0 m here), so it is refused.
        let nodes: [(Double, Double)] = [(0, 0), (0, 0.7194)]
        let blob = encodeGraphV2(nodes: nodes, edges: [(0, 1, 80_000, 100, 1), (1, 0, 80_000, 100, 1)],
                                 names: ["", "Stuart Hwy"])
        let reader = FixtureReader(kind: .streetzim, entries: [
            "routing-data/graph.bin": (title: "", mime: "application/octet-stream", content: blob),
        ])
        let svc = DefaultZimService(readers: [(name: "outback.zim", reader: reader)])
        do {
            _ = try await route(svc, from: (0.001, 0.3597), to: (0, 0.7194))
            XCTFail("a point 40 km from any junction was routed")
        } catch ZimServiceError.routeOutsideCoverage { }
    }

    func testDisconnectedOnOneMapFallsThroughToTheNext() async throws {
        // first.zim covers both ends but has no edges joining them.
        let nodes: [(Double, Double)] = [(10, 10), (10.01, 10.01)]
        let island = encodeGraphV2(nodes: nodes, edges: [], names: [""])
        let first = FixtureReader(kind: .streetzim, entries: [
            "routing-data/graph.bin": (title: "", mime: "application/octet-stream", content: island),
        ])
        let svc = DefaultZimService(readers: [
            (name: "first.zim", reader: first),
            (name: "second.zim", reader: Self.gridMap(lat: 10, lon: 10, bbox: false)),
        ])
        let r = try await route(svc, from: (10, 10), to: (10.01, 10.01))
        XCTAssertEqual(r.roads.map(\.name), ["North Rd"])
    }

    func testDecomposedInputKeysLikeThePrecomposedName() {
        XCTAssertEqual(Geocoder.normalizePrefix("Ae\u{301}roport"), Geocoder.normalizePrefix("Aéroport"))
        // The writer files "Aéroport" under its folded start "ae" (this
        // pinned "a_", the key of "a" + a non-ASCII second character).
        XCTAssertEqual(Geocoder.normalizePrefix("Aéroport"), "ae")
        XCTAssertEqual(Geocoder.matchKey("東京タワー"), "東京タワー")
    }

    // MARK: - Siri knowledge path

    func testOpeningHoursGuardOnlyCatchesOpeningHoursQuestions() {
        for live in ["Is the Louvre open?", "Are banks open on Sundays?", "Is it open right now?",
                     "is the museum open until 9", "Is Safeway open today?",
                     "What time is the Louvre open?", "When is Safeway open?", "How late is Target open?",
                     "Is the museum open Sunday?", "Is Walmart open 24 hours?", "is costco open christmas day"] {
            XCTAssertTrue(OfflineKnowledge.needsLiveData(live), live)
        }
        for archival in ["What is an open cluster?", "Who is the winner of the US Open?",
                         "What is the Open Door policy?", "Is an open cluster a galaxy?",
                         "When was the Louvre opened?", "Is the universe open or closed?",
                         "When does the cervix open during labor?", "Is an open fracture serious?",
                         "Is the heart open during bypass surgery?", "Is the US Open played on clay?",
                         "Is the French Open a Grand Slam?", "When do tulips open?",
                         "When are kittens' eyes open?", "Is the North Pole open water?",
                         "When is the Olympics opening ceremony?", "When did the Panama Canal open?"] {
            XCTAssertFalse(OfflineKnowledge.needsLiveData(archival), archival)
        }
    }

    func testMdwikiOnlyLibraryStillOffersFuzzyMatches() async throws {
        let med = FixtureReader(kind: .mdwiki, entries: [
            "Acetylsalicylic_acid": Self.article("Acetylsalicylic acid",
                "<p>Acetylsalicylic acid is a medication used to reduce pain.</p>"),
        ], titleHits: [ZimSearchHit(path: "Acetylsalicylic_acid", title: "Acetylsalicylic acid")])
        let knowledge = OfflineKnowledge(service: DefaultZimService(readers: [(name: "mdwiki.zim", reader: med)]))
        let resolution = try await knowledge.resolve(topic: "acetylsalicylic")
        guard case .choices(let choices) = resolution else { return XCTFail("got \(resolution)") }
        XCTAssertEqual(choices.map(\.path), ["Acetylsalicylic_acid"])
    }
}
