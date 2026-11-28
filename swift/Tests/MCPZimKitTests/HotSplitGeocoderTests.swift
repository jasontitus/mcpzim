// SPDX-License-Identifier: MIT

import Foundation
import XCTest
@testable import MCPZimKit

final class HotSplitGeocoderTests: XCTestCase {
    private final class TrackingReader: ZimReader, @unchecked Sendable {
        private let store: [String: Data]
        private let lock = NSLock()
        private var paths: [String] = []

        init(store: [String: Data]) { self.store = store }
        var metadata: ZimMetadata { ZimMetadata(name: "osm-test") }
        var kind: ZimKind { .streetzim }
        var hasFullTextIndex: Bool { false }
        var hasTitleIndex: Bool { false }
        var hasRoutingData: Bool { true }

        func read(path: String) throws -> ZimEntry? {
            lock.lock(); paths.append(path); lock.unlock()
            guard let data = store[path] else { return nil }
            return ZimEntry(path: path, title: path,
                            mimetype: "application/json", content: data)
        }
        func readMainPage() throws -> ZimEntry? { nil }

        func searchChunkReads() -> [String] {
            lock.lock(); defer { lock.unlock() }
            return paths.filter {
                $0.hasPrefix("search-data/st-") && $0.hasSuffix(".json")
            }
        }
    }

    private func fixture() throws -> (DefaultZimService, TrackingReader, Int) {
        let leaves = (0..<16).flatMap { first in
            (0..<16).map { second in "st-\(String(first, radix: 16))-\(String(second, radix: 16))" }
        }
        let targetBucket = Geocoder.subBucketFor(name: "Stanford University")
        let targetLeaf = "st-\(String(targetBucket, radix: 16))-f"
        var chunks = Dictionary(uniqueKeysWithValues: leaves.map { ($0, 1) })
        chunks[targetLeaf] = 1
        let manifest: [String: Any] = [
            "chunks": chunks,
            "sub_chunks": ["st": leaves],
        ]
        var store: [String: Data] = [
            "search-data/manifest.json": try JSONSerialization.data(withJSONObject: manifest),
        ]
        for leaf in leaves {
            let records: [[String: Any]] = leaf == targetLeaf ? [[
                "n": "Stanford University", "t": "poi", "s": "university",
                "a": 37.4275, "o": -122.1697, "l": "Stanford, California",
            ]] : [[
                "n": "Street fixture \(leaf)", "t": "street",
                "a": 0.0, "o": 0.0,
            ]]
            store["search-data/\(leaf).json"] = try JSONSerialization.data(
                withJSONObject: records)
        }
        let reader = TrackingReader(store: store)
        return (DefaultZimService(readers: [("osm-test", reader)]), reader, targetBucket)
    }

    // These used to stop at the first exact name in the predicted branch
    // (16 of 256 leaves read). That is not always the viewer's answer (a
    // same-name city in another leaf outranks a POI), and results must be
    // the viewer's whenever the read budget is not reached, so every leaf
    // is now read; the predicted branch is still read first, which is what
    // survives when a continent's fan-out does not fit the budget.
    func testExactCanonicalNameReadsPredictedFirstLevelBranchFirst() async throws {
        let (service, reader, bucket) = try fixture()
        let hits = try await service.geocode(
            query: "Stanford University", limit: 1, zim: nil,
            kinds: ["place", "poi"])
        XCTAssertEqual(hits.first?.name, "Stanford University")
        let reads = reader.searchChunkReads()
        // Every leaf once (the winner's leaf may be read again to
        // materialise it, once the leaf cache has evicted it).
        XCTAssertEqual(Set(reads).count, 256)
        XCTAssertTrue(reads.prefix(16).allSatisfy {
            $0.hasPrefix("search-data/st-\(String(bucket, radix: 16))-")
        })
    }

    func testExactNameSurvivesABudgetThatFitsOnlyItsBranch() async throws {
        let (service, reader, bucket) = try fixture()
        // Each leaf is one small record: a budget of ~16 leaves' bytes.
        let leafBytes = try JSONSerialization.data(withJSONObject: [[
            "n": "Street fixture st-0-0", "t": "street", "a": 0.0, "o": 0.0]]).count
        await service.setSearchByteBudgets(first: leafBytes * 16, fallback: 0)
        let hits = try await service.geocode(
            query: "Stanford University", limit: 1, zim: nil, kinds: ["place", "poi"])
        XCTAssertEqual(hits.first?.name, "Stanford University")
        XCTAssertTrue(reader.searchChunkReads().allSatisfy {
            $0.hasPrefix("search-data/st-\(String(bucket, radix: 16))-")
        })
    }

    func testLowercaseVoiceQueryTriesTitleCaseBranchBeforeFullFanout() async throws {
        let (service, reader, bucket) = try fixture()
        let hits = try await service.geocode(
            query: "stanford university", limit: 1, zim: nil,
            kinds: ["place", "poi"])
        XCTAssertEqual(hits.first?.name, "Stanford University")
        let lower = String(Geocoder.subBucketFor(name: "stanford university"), radix: 16)
        let reads = reader.searchChunkReads()
        XCTAssertTrue(reads.prefix(16).allSatisfy {
            $0.hasPrefix("search-data/st-\(lower)-") || $0.hasPrefix("search-data/st-\(String(bucket, radix: 16))-")
        }, "lowercase hash branch, then the title-case one, first: \(reads.prefix(40))")
    }

    func testNamedAreaFindsCityPastHundredsOfStreetMatches() async throws {
        let leaves = ["sa-0", "sa-1"]
        let streets: [[String: Any]] = (0..<250).map {
            ["n": "Salinas Drive \($0)", "t": "street", "a": 34.29, "o": -119.16]
        } + [["n": "Salinas", "t": "poi", "s": "shop", "a": 33.0, "o": -117.0]]
        let city: [[String: Any]] = [["n": "Salinas", "t": "place", "s": "city",
                                    "a": 36.6744, "o": -121.6550]]
        let store: [String: Data] = [
            "search-data/manifest.json": try JSONSerialization.data(withJSONObject:
                ["chunks": ["sa-0": 251, "sa-1": 1], "sub_chunks": ["sa": leaves]]),
            "search-data/sa-0.json": try JSONSerialization.data(withJSONObject: streets),
            "search-data/sa-1.json": try JSONSerialization.data(withJSONObject: city),
        ]
        let service = DefaultZimService(readers: [("osm-test", TrackingReader(store: store))])
        let hit = try await service.nearNamedPlace(place: "salinas", radiusKm: 5,
                                                   limit: 10, kinds: ["cafe"], zim: nil)
        XCTAssertEqual(hit.resolved.kind, "place")
        XCTAssertEqual(hit.resolved.lat, 36.6744, accuracy: 0.0001)
        XCTAssertEqual(hit.resolved.lon, -121.6550, accuracy: 0.0001)
        do {
            _ = try await service.nearNamedPlace(place: "Salinas Dr", radiusKm: 5,
                                                 limit: 10, kinds: ["cafe"], zim: nil)
            XCTFail("A partial street name must not silently become the search area")
        } catch { /* An unavailable exact area must fail explicitly. */ }
    }

    func testPrioritizationPreservesEveryLeafForSubstringFallback() {
        let leaves = (0..<16).flatMap { first in
            (0..<16).map { second in "st-\(String(first, radix: 16))-\(String(second, radix: 16))" }
        }
        let ordered = Geocoder.prioritizeSubChunkLeaves(
            leaves, prefix: "st", query: "Stanford University")
        XCTAssertEqual(Set(ordered), Set(leaves))
        XCTAssertEqual(ordered.count, leaves.count)
        let bucket = String(Geocoder.subBucketFor(name: "Stanford University"), radix: 16)
        XCTAssertTrue(ordered.prefix(16).allSatisfy { $0.hasPrefix("st-\(bucket)-") })
    }
}
