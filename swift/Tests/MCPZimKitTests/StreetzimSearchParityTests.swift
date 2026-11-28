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
                    records["\(rec["n"] as? String ?? "")|\(rec["t"] as? String ?? "")|\(rec["a"] ?? "")|\(rec["o"] ?? "")"] = rec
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
        for fixture in ["current", "nogroup", "legacy_flat", "legacy_tree", "rule1"] {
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
            for rec in records {
                let n = rec["n"] as? String ?? ""
                let a = StreetzimSearch.doubleValue(rec["a"])!, o = StreetzimSearch.doubleValue(rec["o"])!
                for name in StreetzimSearch.recordNames(rec) where !name.isEmpty {
                    let kinds = (rec["t"] as? String) == "addr" ? ["addr"] : nil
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
