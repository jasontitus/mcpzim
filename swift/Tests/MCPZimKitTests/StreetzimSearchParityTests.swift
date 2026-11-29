// SPDX-License-Identifier: MIT
//
// Parity with streetzim's search, from tables streetzim itself produced
// (StreetzimSearchParityData.swift, written by
// tests/fixtures/streetzim/search_generate.py from the writer
// `cloud/search_shards.py` + `streetzim/zim_writer.py` and the map viewer
// `resources/viewer/src/index/300-search.js`, 230-chip-shards.js):
//
//   * fold, words, the keys the writer files a name under, FNV buckets;
//   * the fold over every code point Unicode 3.2 assigned (block hashes);
//   * for real search-data (written by streetzim's search passes with tiny
//     split thresholds: character paths, tiers, ranges, hash leaves; a
//     pre-2026-09-16 hash-split prefix, flat and tree-shaped; a word-rule-1
//     ZIM), the leaves the viewer reads per query and the results it ranks;
//   * every record found by each of its names;
//   * near_places on geographic chip/category shards.

import Foundation
import XCTest

@testable import MCPZimKit

final class StreetzimSearchParityTests: XCTestCase {
    typealias D = StreetzimSearchParityData

    private final class FixtureReader: ZimReader, @unchecked Sendable {
        let store: [String: Data]
        private let lock = NSLock()
        private var paths: [String] = []
        init(_ files: [String: String]) { store = files.mapValues { Data($0.utf8) } }
        var metadata: ZimMetadata { ZimMetadata(name: "osm-fixture") }
        var kind: ZimKind { .streetzim }
        var hasFullTextIndex: Bool { false }
        var hasTitleIndex: Bool { false }
        var hasRoutingData: Bool { true }
        func read(path: String) throws -> ZimEntry? {
            lock.lock(); paths.append(path); lock.unlock()
            guard let d = store[path] else { return nil }
            return ZimEntry(path: path, title: path, mimetype: "application/json", content: d)
        }
        func readMainPage() throws -> ZimEntry? { nil }
        func reads(prefix: String) -> [String] {
            lock.lock(); defer { lock.unlock() }
            return paths.filter { $0.hasPrefix(prefix) }
        }
    }

    private func service(_ fixture: String) -> (DefaultZimService, FixtureReader) {
        let r = FixtureReader(D.fixtures[fixture]!)
        return (DefaultZimService(readers: [(name: "osm-fixture.zim", reader: r)]), r)
    }

    private func fnv32(_ s: String) -> UInt32 {
        var h: UInt32 = 0x811C9DC5
        for b in s.utf8 { h = (h ^ UInt32(b)) &* 0x01000193 }
        return h
    }

    // MARK: - Keys

    func testFoldWordsKeysAndBucketsAreTheWriters() {
        for r in D.names {
            let folded = StreetzimSearch.fold(r.n)
            XCTAssertEqual(folded, r.fold, "fold \(r.n.debugDescription)")
            XCTAssertEqual(StreetzimSearch.words(folded, rule: 1), r.words1, "words rule 1 \(r.n.debugDescription)")
            XCTAssertEqual(StreetzimSearch.words(folded, rule: 2), r.words2, "words rule 2 \(r.n.debugDescription)")
            XCTAssertEqual(Geocoder.normalizePrefix(r.n), r.whole, "whole-name key \(r.n.debugDescription)")
            for (rule, want) in [(1, r.keys1), (2, r.keys2)] {
                // prefixes_for: the whole name's first two characters, and
                // each word of 2+ code points.
                var keys: Set<String> = [Geocoder.normalizePrefix(r.n)]
                for w in StreetzimSearch.words(folded, rule: rule) where w.unicodeScalars.count >= 2 {
                    keys.insert(StreetzimSearch.keyFor(folded: w))
                }
                XCTAssertEqual(keys.sorted(), want, "keys rule \(rule) \(r.n.debugDescription)")
            }
            XCTAssertEqual(Geocoder.subBucketFor(name: r.n), r.fnv16, "FNV bucket \(r.n.debugDescription)")
            XCTAssertEqual(fnv32(r.n), r.fnv32, "FNV-1a \(r.n.debugDescription)")
        }
    }

    func testFoldMatchesTheWriterOnEveryUnicode32CodePoint() {
        var bad: [String] = []
        for row in D.foldBlocks {
            let block = row[0]
            var h: UInt32 = 0x811C9DC5
            var count: UInt32 = 0
            for c in (block << 8)..<((block + 1) << 8) {
                guard let s = Unicode.Scalar(c), let age = s.properties.age,
                      age.major < 3 || (age.major == 3 && age.minor <= 2) else { continue }
                let cat = s.properties.generalCategory
                if cat == .privateUse || cat == .surrogate || cat == .unassigned { continue }
                for b in StreetzimSearch.fold(String(Character(s))).utf8 + [0] { h = (h ^ UInt32(b)) &* 0x01000193 }
                count += 1
            }
            if count != row[1] || h != row[2] {
                bad.append(String(format: "U+%04X..: %u/%u code points, hash %08x/%08x", block << 8, count, row[1], h, row[2]))
            }
        }
        XCTAssertEqual(bad, [], "blocks whose fold differs from the writer's")
    }

    func testFoldExamples() {
        // Spot checks of what the tables pin, readable at a glance.
        XCTAssertEqual(StreetzimSearch.fold("ΟΔΟΣ ΕΡΜΟΥ"), "οδος ερμου")     // final sigma
        XCTAssertEqual(StreetzimSearch.fold("أحمد"), "احمد")                 // hamza folds off
        XCTAssertEqual(StreetzimSearch.fold("ｶﾞｿﾘﾝ"), "カソリン")             // NFKD, dakuten dropped
        XCTAssertEqual(StreetzimSearch.fold("Łódź"), "łodz")                 // ł has no decomposition
        XCTAssertEqual(StreetzimSearch.fold("कोलकाता"), "कोलकाता")           // class-0 vowel signs stay
        XCTAssertEqual(Geocoder.normalizePrefix("서울"), "u1109")             // Hangul → leading jamo
        XCTAssertEqual(Geocoder.normalizePrefix("İstanbul"), "is")
        XCTAssertEqual(Geocoder.normalizePrefix("Zu\u{308}rich"), "zu")
    }

    // MARK: - Leaves

    func testLeavesReadPerQueryAreTheViewers() throws {
        for (fixture, queries) in D.queries {
            let manifest = try XCTUnwrap(StreetzimSearch.Manifest(
                data: Data(D.fixtures[fixture]!["search-data/manifest.json"]!.utf8)))
            for q in queries {
                let plan = manifest.plan(query: q.q)
                XCTAssertEqual(plan.leaves, q.leaves, "\(fixture) \(q.q.debugDescription): targeted leaves")
                XCTAssertEqual(plan.targeted, q.targeted, "\(fixture) \(q.q.debugDescription): targeted")
                XCTAssertEqual(manifest.plan(query: q.q, noTargeting: true).leaves, q.wholeLeaves,
                               "\(fixture) \(q.q.debugDescription): whole-prefix leaves")
            }
        }
    }

    // MARK: - Matching and ranking

    func testGeocodeRanksLikeTheViewer() async throws {
        for (fixture, queries) in D.queries {
            let (svc, _) = service(fixture)
            for q in queries {
                let hits = try await svc.geocode(query: q.q, limit: 15, zim: nil, kinds: nil)
                let got = hits.map { "\($0.name)|\($0.kind)|\($0.lat)|\($0.lon)" }
                let want = q.results.map { "\($0.n)|\($0.t)|\($0.a)|\($0.o)" }
                XCTAssertEqual(got, want, "\(fixture) \(q.q.debugDescription)")
            }
        }
    }

    func testTextScoresAreTheViewers() throws {
        for (fixture, queries) in D.queries {
            var records: [String: [String: Any]] = [:]
            for (path, text) in D.fixtures[fixture]! where path != "search-data/manifest.json"
                && path.hasPrefix("search-data/") {
                for rec in try XCTUnwrap(JSONSerialization.jsonObject(with: Data(text.utf8)) as? [[String: Any]]) {
                    // Format coordinates as Double, like the expected
                    // results: JSON 1.0 arrives as an NSNumber that prints
                    // "1", which never matched "1.0" (whole-degree records
                    // such as the "Zeta" admin rows were never found).
                    func coord(_ value: Any?) -> String {
                        (value as? NSNumber).map { "\($0.doubleValue)" } ?? ""
                    }
                    records["\(rec["n"] as? String ?? "")|\(rec["t"] as? String ?? "")|\(coord(rec["a"]))|\(coord(rec["o"]))"] = rec
                }
            }
            for q in queries {
                let query = StreetzimSearch.Query(q.q)
                for r in q.results {
                    let rec = try XCTUnwrap(records["\(r.n)|\(r.t)|\(r.a)|\(r.o)"], "\(r.n) in \(fixture)")
                    XCTAssertTrue(StreetzimSearch.formsContain(rec, query), "\(q.q) matches \(r.n)")
                    XCTAssertEqual(StreetzimSearch.textScore(rec, query), r.score, "\(fixture) \(q.q) → \(r.n)")
                }
            }
        }
    }

    /// Every name the writer filed a record under finds that record from
    /// the query a user would type: the name itself.
    func testEveryRecordIsFoundByEachOfItsNames() async throws {
        for fixture in D.queries.keys.sorted() {
            let files = D.fixtures[fixture]!
            var records: [[String: Any]] = []
            var seen = Set<String>()
            for (path, text) in files.sorted(by: { $0.key < $1.key })
            where path.hasPrefix("search-data/") && path != "search-data/manifest.json" {
                for rec in try XCTUnwrap(JSONSerialization.jsonObject(with: Data(text.utf8)) as? [[String: Any]]) {
                    let key = "\(rec["n"] as? String ?? "")|\(rec["a"] ?? "")|\(rec["o"] ?? "")"
                    if seen.insert(key).inserted { records.append(rec) }
                }
            }
            let (svc, _) = service(fixture)
            // The deep fixture is 900 near-identical streets behind 256 hash
            // leaves: a sample of them is enough.
            let step = fixture == "deep" ? 45 : (fixture == "rue" || fixture == "mainstreet" ? 10 : 1)
            for rec in Swift.stride(from: 0, to: records.count, by: step).map({ records[$0] }) {
                let n = rec["n"] as? String ?? ""
                let a = StreetzimSearch.doubleValue(rec["a"])!, o = StreetzimSearch.doubleValue(rec["o"])!
                for name in StreetzimSearch.recordNames(rec) where !name.isEmpty {
                    let kinds: [String]? = (rec["t"] as? String) == "addr" ? ["addr"] : nil
                    let hits = try await svc.geocode(query: name, limit: 200, zim: nil, kinds: kinds)
                    XCTAssertTrue(hits.contains { $0.name == n && $0.lat == a && $0.lon == o },
                                  "\(fixture): \(n.debugDescription) not found by \(name.debugDescription)")
                }
            }
        }
    }

    func testExactSingleResultLookupStillFindsTheCity() async throws {
        // nearNamedPlace's lookup (limit 1, exact names only) on a
        // character-split prefix: the city is in the targeted place tier.
        let (svc, reader) = service("current")
        let hit = try await svc.nearNamedPlace(place: "caracas", radiusKm: 5, limit: 10,
                                               kinds: ["cafe"], zim: nil)
        XCTAssertEqual(hit.resolved.kind, "place")
        XCTAssertEqual(hit.resolved.lat, 10.4806, accuracy: 1e-9)
        XCTAssertFalse(reader.reads(prefix: "search-data/ca~").contains { $0.hasSuffix("~a-0.json") },
                       "no address leaf is read for a name without a digit")
    }

    // MARK: - Chips

    func testNearPlacesReadsOnlyTheGeoShardsInRange() async throws {
        let cat = try XCTUnwrap(JSONSerialization.jsonObject(
            with: Data(D.fixtures["current"]!["category-index/manifest.json"]!.utf8)) as? [String: Any])
        for c in D.chipCases {
            for (base, want) in c.entries {
                let files = DefaultZimService.categoryFiles(manifest: cat, slug: base,
                                                            lat: c.lat, lon: c.lon, radiusKm: c.km)
                if let shards = want.shards {
                    XCTAssertEqual(files, shards.map { "\(base)-\($0)" }, "\(base) around \(c.lat),\(c.lon) \(c.km) km")
                } else {
                    XCTAssertEqual(files, [base], base)
                }
            }
            for (kind, base) in [("food", "chip-food"), ("place", "place")] {
                let (svc, reader) = service("current")
                let r = try await svc.nearPlaces(lat: c.lat, lon: c.lon, radiusKm: c.km, limit: 100,
                                                 kinds: [kind], zim: nil, hasWiki: false)
                XCTAssertEqual(r.results.map(\.place.name).sorted(), c.entries[base]!.near,
                               "\(kind) around \(c.lat),\(c.lon) \(c.km) km")
                let read = reader.reads(prefix: "category-index/\(base)").map {
                    String($0.dropFirst("category-index/".count).dropLast(".json".count))
                }
                XCTAssertEqual(read, (c.entries[base]!.shards ?? []).map { "\(base)-\($0)" },
                               "\(kind): only the shards in range are read")
                XCTAssertTrue(reader.reads(prefix: "search-data/").isEmpty, "\(kind): no search-data scan")
            }
        }
    }

    func testRestaurantAndCafeKindsNarrowWithinTheMergedFoodChip() async throws {
        let (svc, _) = service("current")
        let cafes = try await svc.nearPlaces(lat: 10.48, lon: -66.9, radiusKm: 5, limit: 50,
                                             kinds: ["cafe"], zim: nil, hasWiki: false)
        XCTAssertEqual(cafes.results.map(\.place.name).sorted(), ["Café Caracas", "Cara Mia"])
        let restaurants = try await svc.nearPlaces(lat: 10.48, lon: -66.9, radiusKm: 5, limit: 50,
                                                   kinds: ["restaurant"], zim: nil, hasWiki: false)
        XCTAssertEqual(restaurants.results.map(\.place.name), ["Caracas"])
    }
}

// MARK: - Review regressions: budgets, caps, depth, odd input

extension StreetzimSearchParityTests {
    private func viewer(_ fixture: String, _ q: String) -> D.Query {
        D.queries[fixture]!.first { $0.q == q }!
    }

    private func leafReads(_ reader: FixtureReaderProbe) -> Set<String> {
        Set(reader.paths(prefix: "search-data/").filter { $0 != "search-data/manifest.json" }
            .map { String($0.dropFirst("search-data/".count).dropLast(".json".count)) })
    }

    func testFallbackMergesWithTheTargetedMatchesEvenWhenItsBudgetRunsOut() async throws {
        // "Catedral": one targeted leaf, one result (< 5), so the viewer
        // re-reads the whole prefix. A re-read budget too small to reach the
        // targeted leaf again used to REPLACE its match with nothing.
        let (svc, _) = probeService("current")
        await svc.setSearchByteBudgets(first: 96 << 20, fallback: 1)
        let hits = try await svc.geocode(query: "Catedral", limit: 15, zim: nil, kinds: nil)
        XCTAssertEqual(hits.map(\.name), viewer("current", "Catedral").results.map(\.n))
        XCTAssertEqual(hits.map(\.name), ["Catedral de Caracas"])
    }

    func testNoMatchCapHidesTheExactNameStreetsBehindHundredsOfPOIs() async throws {
        // 210 "Main Street Deli N" POIs (tier p) before two streets named
        // "Main Street" (tier s): the viewer ranks the streets first, and a
        // 200-match stop after tier p used to return delis.
        let (svc, _) = probeService("mainstreet")
        let hits = try await svc.geocode(query: "Main Street", limit: 2, zim: nil, kinds: nil)
        XCTAssertEqual(hits.map { "\($0.name)|\($0.kind)" },
                       viewer("mainstreet", "Main Street").results.prefix(2).map { "\($0.n)|\($0.t)" })
        XCTAssertEqual(hits.map(\.kind), ["street", "street"])
    }

    func testUntargetableWordsAreReadLikeTheViewerReadsThem() async throws {
        // "St" in "Main St" has no third character: the viewer reads all of
        // "st" and lists Germain Street after the six Main Streets, even
        // though the targeted "main" leaves alone give 6 results. Likewise
        // every word's hash fan-out on a pre-2026-09-16 ZIM.
        for (fixture, query) in [("germain", "Main St"), ("legacy_two", "Main Street")] {
            let (svc, _) = probeService(fixture)
            let hits = try await svc.geocode(query: query, limit: 15, zim: nil, kinds: nil)
            XCTAssertEqual(hits.map { "\($0.name)|\($0.kind)" },
                           viewer(fixture, query).results.map { "\($0.n)|\($0.t)" }, fixture)
            XCTAssertEqual(hits.last?.name, "Germain Street", fixture)
        }
    }

    func testATightBudgetReadsTheWholeQueryGroupFirst() async throws {
        // Hundreds of "Rue <x>": "rue" targets 29 leaves, "rue_de_la_paix"
        // one. With room for one leaf, it is the whole query's.
        let (svc, reader) = probeService("rue")
        await svc.setSearchByteBudgets(first: 1, fallback: 0)
        let hits = try await svc.geocode(query: "Rue de la Paix", limit: 3, zim: nil, kinds: nil)
        XCTAssertEqual(hits.map(\.name), ["Rue de la Paix"])
        XCTAssertEqual(leafReads(reader), ["ru~e~_~d~s"])
    }

    func testAnAdminAreaAfterItsPlaceIsKept() async throws {
        // Real builds append admin areas after the places: the place at an
        // area's name and point is dropped, the area kept.
        let (svc, _) = probeService("adminorder")
        for q in ["Monaco", "Zeta"] {
            let hits = try await svc.geocode(query: q, limit: 15, zim: nil, kinds: nil)
            XCTAssertEqual(hits.map { "\($0.name)|\($0.kind)|\($0.lat)" },
                           viewer("adminorder", q).results.map { "\($0.n)|\($0.t)|\($0.a)" })
            XCTAssertTrue(hits.allSatisfy { $0.kind == "admin" } && !hits.isEmpty)
        }
    }

    func testNoLeafForWhatWasTypedMeansNoResults() async throws {
        // The viewer shows "no results" at once when getPrefixes names no
        // leaf, without its whole-prefix re-read.
        XCTAssertEqual(viewer("arena", "arac").leaves, [])
        let (svc, _) = probeService("arena")
        let none = try await svc.geocode(query: "arac", limit: 5, zim: nil, kinds: nil)
        XCTAssertEqual(none.map(\.name), [])
        let some = try await svc.geocode(query: "carac", limit: 5, zim: nil, kinds: nil)
        XCTAssertEqual(some.map(\.name), ["Caracas Arena"])
    }

    func testQueryVariantsShareOneScanOfEachLeaf() async throws {
        // "Caracas, Chacao" tries the whole text, then "Caracas" (in Chacao): both
        // variants' leaves are decoded once, in one pass over the ZIM.
        let (svc, _) = probeService("current")
        let hits = try await svc.geocode(query: "Caracas, Chacao", limit: 5, zim: nil, kinds: nil)
        XCTAssertEqual(hits.first.map { "\($0.name)|\($0.kind)" }, "Caracas|poi")
        XCTAssertTrue(hits.allSatisfy { $0.location == "Chacao" })
        let m = try XCTUnwrap(StreetzimSearch.Manifest(data: Data(D.fixtures["current"]!["search-data/manifest.json"]!.utf8)))
        var leaves = Set<String>()
        for q in ["Caracas, Chacao", "Caracas"] {
            leaves.formUnion(m.plan(query: q).leaves)
            leaves.formUnion(m.plan(query: q, noTargeting: true).leaves)
        }
        let scans = await svc.searchLeafScanCount()
        XCTAssertLessThanOrEqual(scans, leaves.count)
    }

    func testBestMatchesIsTheViewersScoreResultsInAnyReadOrder() {
        // Random records (admin areas, places at their points, copies in
        // several leaves) read leaf by leaf in a random order rank exactly as
        // the viewer's scoreResults over its own leaf order, with its stream
        // cap (scaled down).
        var rng = SplitMix(seed: 7)
        let q = StreetzimSearch.Query("zeta")
        let names = ["Zeta", "Zeta Park", "Old Zeta", "Zetaville"]
        let types = ["admin", "place", "poi", "street", "place"]
        for _ in 0..<600 {
            let leaves = (0..<Int(rng.next() % 6 + 1)).map { "L\($0)" }
            var data: [String: [[String: Any]]] = [:]
            for l in leaves {
                data[l] = (0..<Int(rng.next() % 31)).map { _ in
                    ["n": names[Int(rng.next() % 4)], "t": types[Int(rng.next() % 5)],
                     "s": ["city", "town", ""][Int(rng.next() % 3)], "al": [2, 8, 10][Int(rng.next() % 3)],
                     "a": Double(rng.next() % 4), "o": 0.0, "id": Int(rng.next() % 1_000_000_000)]
                }
            }
            let cap = [5, 17, 1000][Int(rng.next() % 3)]
            let limit = [1, 3, 15][Int(rng.next() % 3)]
            let stream = Array(leaves.flatMap { data[$0]! }.prefix(cap))
            let want = StreetzimSearch.rank(stream, q, limit: limit).map { stream[$0.index]["id"] as! Int }
            let bm = StreetzimSearch.BestMatches(query: q, cap: cap)
            for (i, l) in leaves.enumerated() { bm.order[l] = i }
            var readOrder = leaves
            for i in stride(from: readOrder.count - 1, to: 0, by: -1) {
                readOrder.swapAt(i, Int(rng.next() % UInt64(i + 1)))
            }
            for l in readOrder { for (i, r) in data[l]!.enumerated() { bm.add(r, leaf: l, index: i) } }
            XCTAssertEqual(bm.ranked(limit: limit).map { data[$0.leaf]![$0.index]["id"] as! Int }, want)
        }
    }

    func testALeafSplitTwoLevelsDeepIsFound() async throws {
        // Every first-level bucket of ca~r~r~e~s is split again (no
        // ca~r~r~e~s-0 chunk). The real viewer resolves nothing there; we
        // register every ancestor of a hash leaf.
        let row = viewer("deep", "Carrera Siete")
        XCTAssertEqual(row.realLeaves, [], "the table shows the viewer's gap")
        XCTAssertFalse(row.leaves.isEmpty)
        let m = try XCTUnwrap(StreetzimSearch.Manifest(data: Data(D.fixtures["deep"]!["search-data/manifest.json"]!.utf8)))
        XCTAssertEqual(m.plan(query: "Carrera Siete").leaves, row.leaves)
        let (svc, _) = probeService("deep")
        await svc.setSearchByteBudgets(first: 96 << 20, fallback: 0)
        let hits = try await svc.geocode(query: "Carrera Siete 15", limit: 1, zim: nil, kinds: nil)
        XCTAssertEqual(hits.map(\.name), ["Carrera Siete 15"])
    }

    func testAMalformedSubChunksChainIsCutNotRecursedToDeath() {
        // A 1000-deep sub_chunks chain overflowed a 512 KB thread stack
        // (an iOS crash); the writer never nests past 5 levels, so the
        // expansion stops at 32 and the chain reads as nothing.
        var sub: [String: Any] = [:]
        var k = "ab"
        for _ in 0..<1000 { sub[k] = [k + "-0"]; k += "-0" }
        let m = StreetzimSearch.Manifest(json: ["chunks": [k: 1], "sub_chunks": sub])
        let done = DispatchSemaphore(value: 0)
        let out = Locked<(leaves: [String]?, resolved: [String]?)>((nil, nil))
        let t = Thread {
            let leaves = m.plan(query: "abc").leaves
            let resolved = m.resolveLeaf("ab")
            out.withLock { $0 = (leaves, resolved) }
            done.signal()
        }
        t.stackSize = 512 * 1024
        t.start()
        done.wait()
        out.withLock { got in
            XCTAssertEqual(got.leaves, [])
            XCTAssertEqual(got.resolved, [])
        }
    }

    func testKindsAddrReadsTheAddressTierWithoutADigit() async throws {
        let m = try XCTUnwrap(StreetzimSearch.Manifest(data: Data(D.fixtures["current"]!["search-data/manifest.json"]!.utf8)))
        XCTAssertFalse(m.plan(query: "Carrera").leaves.contains { $0.contains("~a-") })
        XCTAssertTrue(m.plan(query: "Carrera", addresses: true).leaves.contains { $0.contains("~a-") })
        let (svc, _) = probeService("current")
        let hits = try await svc.geocode(query: "Carrera", limit: 50, zim: nil, kinds: ["addr"])
        XCTAssertFalse(hits.isEmpty)
        XCTAssertTrue(hits.allSatisfy { $0.kind == "addr" })
        XCTAssertTrue(hits.contains { $0.name == "Carrera 7 # 10-13" })
    }

    func testQualifierKeepsTheFoundationFoldedMatch() throws {
        // The writer's fold leaves ø and ł alone; Foundation's diacritic
        // folding (Geocoder.matchKey before the change; Apple platforms)
        // takes them to o and l. A qualifier matches under either.
        let q = try XCTUnwrap(DefaultZimService.LocationQualifier("Tromso"))
        let legacy = DefaultZimService.LocationQualifier.legacyFold("Tromsø, Troms")
        XCTAssertEqual(q.matches(["l": "Tromsø, Troms"]), legacy.contains("tromso"))
        XCTAssertTrue(try XCTUnwrap(DefaultZimService.LocationQualifier("Montreal")).matches(["l": "Montréal, Québec"]))
        XCTAssertFalse(try XCTUnwrap(DefaultZimService.LocationQualifier("Salinas")).matches(["l": "Monterey"]))
    }
}

/// A fixture reader that records which entries were read.
final class FixtureReaderProbe: ZimReader, @unchecked Sendable {
    let store: [String: Data]
    private let lock = NSLock()
    private var reads: [String] = []
    init(_ files: [String: String]) { store = files.mapValues { Data($0.utf8) } }
    var metadata: ZimMetadata { ZimMetadata(name: "osm-fixture") }
    var kind: ZimKind { .streetzim }
    var hasFullTextIndex: Bool { false }
    var hasTitleIndex: Bool { false }
    var hasRoutingData: Bool { true }
    func read(path: String) throws -> ZimEntry? {
        lock.lock(); reads.append(path); lock.unlock()
        guard let d = store[path] else { return nil }
        return ZimEntry(path: path, title: path, mimetype: "application/json", content: d)
    }
    func readMainPage() throws -> ZimEntry? { nil }
    func paths(prefix: String) -> [String] {
        lock.lock(); defer { lock.unlock() }
        return reads.filter { $0.hasPrefix(prefix) }
    }
}

extension StreetzimSearchParityTests {
    func probeService(_ fixture: String) -> (DefaultZimService, FixtureReaderProbe) {
        let r = FixtureReaderProbe(StreetzimSearchParityData.fixtures[fixture]!)
        return (DefaultZimService(readers: [(name: "osm-fixture.zim", reader: r)]), r)
    }
}

/// A seeded generator (tests only).
struct SplitMix {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
}

// MARK: - Third review: compact matches, the cap's early stop, read order

extension StreetzimSearchParityTests {
    /// Resident bytes (Linux /proc), or nil where that cannot be read. The
    /// records are built before the first reading, so the difference is
    /// what the match set itself takes.
    private func heapInUse() -> Int? {
        guard let statm = try? String(contentsOfFile: "/proc/self/statm", encoding: .utf8),
              let pages = statm.split(separator: " ").dropFirst().first.flatMap({ Int($0) }) else { return nil }
        return pages * 4096
    }

    func testAFullMatchSetIsCompact() throws {
        // 25,000 matches (the most a set holds before trimming to 20,000)
        // of realistic records: the set keeps locators and keys, not the
        // decoded records (it used to hold them all, ~90 MB per set).
        let q = StreetzimSearch.Query("Main Street")
        var records: [[String: Any]] = []
        for i in 0..<25_000 {
            records.append(["n": "Main Street Pizza \(i)", "t": "poi", "s": "restaurant",
                            "a": 40 + Double(i) / 1e5, "o": -75.0,
                            "l": "Springfield, Sangamon County, Illinois, United States",
                            "w": "en:Main_Street_Pizza_\(i)", "q": "Q\(i)",
                            "ln": ["de": "Hauptstrasse Pizza \(i)"]])
        }
        let before = heapInUse()
        let bm = StreetzimSearch.BestMatches(query: q)
        bm.order = ["L": 0]
        for (i, r) in records.enumerated() { bm.add(r, leaf: "L", index: i) }
        let after = heapInUse()
        XCTAssertEqual(bm.count, 25_000)
        if let before, let after {
            let mb = Double(after - before) / 1_048_576
            print("STREETZIM full match set: \(String(format: "%.2f", mb)) MB for 25,000 matches")
            XCTAssertLessThan(mb, 5, "a full set of matches must stay small")
        }
        XCTAssertEqual(bm.ranked(limit: 1).first?.index, 0)
    }

    func testReadingStopsOnceTheViewersMatchCapIsFull() async throws {
        // The viewer stops fetching after MAX_RESULTS (20,000) matches; once
        // that many are held and every unread leaf comes later in its order,
        // nothing can change the answer. With the cap at 10, "Main Street"
        // reads a handful of its 50 leaves and still gives the viewer's
        // answer for that cap.
        let fixture = "mainstreet", query = "Main Street"
        let row = viewer(fixture, query)
        let files = D.fixtures[fixture]!
        let q = StreetzimSearch.Query(query)
        var stream: [[String: Any]] = []
        for leaf in row.leaves {
            let recs = try JSONSerialization.jsonObject(with: Data((files["search-data/\(leaf).json"] ?? "[]").utf8)) as! [[String: Any]]
            stream += recs.filter { ($0["t"] as? String) != "addr" && StreetzimSearch.formsContain($0, q) }
        }
        let capped = Array(stream.prefix(10))
        let want = StreetzimSearch.rank(capped, q, limit: 3).map { capped[$0.index]["n"] as! String }
        let (svc, reader) = probeService(fixture)
        await svc.setSearchMatchCap(10)
        let hits = try await svc.geocode(query: query, limit: 3, zim: nil, kinds: nil)
        XCTAssertEqual(hits.map(\.name), want)
        let read = leafReads(reader)
        XCTAssertLessThan(read.count, row.leaves.count / 4, "read \(read.count) of \(row.leaves.count)")
    }

    func testATightBudgetReadsTheWholeQuerysSmallestLeafFirst() async throws {
        // "Main Street": the whole query's leaves hold 2 streets (tier s,
        // one small leaf) and 200 delis (tier p, 16 hash leaves). With room
        // for one leaf, the smallest, the streets', is the one read.
        let (svc, reader) = probeService("mainstreet")
        await svc.setSearchByteBudgets(first: 1, fallback: 0)
        let hits = try await svc.geocode(query: "Main Street", limit: 3, zim: nil, kinds: nil)
        XCTAssertEqual(hits.map(\.kind), ["street", "street"])
        XCTAssertEqual(leafReads(reader).count, 1)
    }
}
