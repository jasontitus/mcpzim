// SPDX-License-Identifier: MIT
//
// Differential tests against streetzim's own reference implementation.
// The graphs in StreetzimFixtures.swift were written by streetzim's builder
// (SZRG v4 graph.bin; SZCI v3 index + SZRC v2 cells with SZTR turn
// restrictions), and the expected answers come from streetzim's reference
// routers: streetzim.routing.astar.find_route (monolithic),
// spatial_astar.find_route_spatial (spatial, turn restrictions + U-turn
// penalty), SpatialGraph.nearest_node (snapping) and the viewer's
// routing-worker.js run under node (the strategy chain). Regenerate with
// Fixtures/README.md.

import Foundation
import XCTest
@testable import MCPZimKit

final class StreetzimDifferentialTests: XCTestCase {

    // MARK: - Fixture decoding

    struct Expected: Decodable {
        struct Meta: Decodable {
            let restrictions: Int
            let nodes: Int
            let edges: Int
            let cells: Int
            let version: Int
        }
        struct RouteAnswer: Decodable {
            let t: Double
            let d: Double
            let n: [Int]
            let names: [String]
            let poly: [[Int]]
        }
        struct WorkerAnswer: Decodable {
            let t: Double
            let d: Double
            let phases: [String]
        }
        struct Query: Decodable {
            let label: String
            let o: [Int]
            let d: [Int]
            let ms: Int
            let me: Int
            let ss: Int
            let se: Int
            let mono: RouteAnswer?
            let spatial: RouteAnswer?
            let worker: WorkerAnswer?
        }
        struct Budget: Decodable {
            struct Limits: Decodable {
                let fullOptimal: Int?
                let fullWeighted: Int?
                let fullGreedy: Int?
            }
            let label: String
            let o: [Int]
            let d: [Int]
            let popLimits: Limits
            let ss: Int
            let se: Int
            let t: Double?
            let dist: Double?
            let phases: [[Phase]]
        }
        /// `["A* full optimal", true]` — a label and whether it bailed.
        enum Phase: Decodable {
            case label(String)
            case bailed(Bool)
            init(from decoder: Decoder) throws {
                let c = try decoder.singleValueContainer()
                if let b = try? c.decode(Bool.self) { self = .bailed(b) } else {
                    self = .label(try c.decode(String.self))
                }
            }
        }
        let meta: Meta
        let queries: [Query]
        let budgets: [Budget]
    }

    struct Loaded {
        let name: String
        let graphData: Data
        let indexData: Data
        let cellData: [Int: Data]
        let expected: Expected
    }

    static let cases: [Loaded] = StreetzimFixtures.all.map { c in
        Loaded(
            name: c.name,
            graphData: Data(base64Encoded: c.graph)!,
            indexData: Data(base64Encoded: c.index)!,
            cellData: c.cells.mapValues { Data(base64Encoded: $0)! },
            expected: try! JSONDecoder().decode(Expected.self, from: Data(c.expected.utf8)))
    }

    private func lat(_ e7: [Int]) -> Double { Double(e7[0]) / 1e7 }
    private func lon(_ e7: [Int]) -> Double { Double(e7[1]) / 1e7 }

    private func spatialGraph(_ c: Loaded, cacheLimit: Int = 64) throws -> (SpatialGraph, SZCIIndex) {
        let idx = try SZCIIndex.parse(c.indexData)
        let cells = c.cellData
        let g = SpatialGraph(index: idx, cacheLimit: cacheLimit) { cid in
            guard let d = cells[cid] else { throw SZCIError.cellNotFound(cid) }
            return d
        }
        return (g, idx)
    }

    private func assertClose(_ a: Double, _ b: Double, rel: Double = 1e-9,
                             _ msg: String, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertLessThanOrEqual(abs(a - b), max(1e-9, rel * max(abs(a), abs(b))),
                                 "\(msg): \(a) vs \(b)", file: file, line: line)
    }

    private func assertPolyline(_ got: [(lat: Double, lon: Double)], _ want: [[Int]],
                                _ msg: String, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(got.count, want.count, "\(msg): polyline length", file: file, line: line)
        for (g, w) in zip(got, want) {
            XCTAssertEqual(g.lat, Double(w[0]) / 1e7, accuracy: 1e-9, msg, file: file, line: line)
            XCTAssertEqual(g.lon, Double(w[1]) / 1e7, accuracy: 1e-9, msg, file: file, line: line)
        }
    }

    // MARK: - Fixture sanity

    func testFixturesCoverTheRulesUnderTest() throws {
        XCTAssertGreaterThanOrEqual(Self.cases.count, 5)
        let hand = try XCTUnwrap(Self.cases.first { $0.name == "handmade" })
        XCTAssertEqual(hand.expected.meta.version, 4, "builder writes SZRG v4")
        XCTAssertGreaterThanOrEqual(hand.expected.meta.restrictions, 2)
        let labels = Set(hand.expected.queries.map(\.label))
        for l in ["no_left_turn", "steps_are_not_for_cars", "one_way_bridge_wrong_way",
                  "snap_off_footway_vertex", "long_distance", "island_unreachable",
                  "dest_one_way_sink"] {
            XCTAssertTrue(labels.contains(l), l)
        }
        // At least one query whose answer the restriction changes.
        let q = try XCTUnwrap(hand.expected.queries.first { $0.label == "no_left_turn" })
        XCTAssertGreaterThan(q.spatial!.t, q.mono!.t)
    }

    // MARK: - Monolithic (graph.bin, SZRG v4)

    func testMonolithicGraphParsesCurrentBuilderOutput() throws {
        for c in Self.cases {
            let g = try SZRGGraph.parse(c.graphData)
            XCTAssertEqual(g.numNodes, c.expected.meta.nodes, c.name)
            XCTAssertEqual(g.numEdges, c.expected.meta.edges, c.name)
            XCTAssertEqual(g.edgeClassAccess.count, g.numEdges, c.name)
        }
    }

    func testMonolithicSnapsMatchOracle() throws {
        for c in Self.cases {
            let g = try SZRGGraph.parse(c.graphData, decodeGeoms: false)
            for q in c.expected.queries {
                XCTAssertEqual(g.nearestNode(lat: lat(q.o), lon: lon(q.o), mode: .origin), q.ms,
                               "\(c.name)/\(q.label) origin snap")
                XCTAssertEqual(g.nearestNode(lat: lat(q.d), lon: lon(q.d), mode: .destination), q.me,
                               "\(c.name)/\(q.label) destination snap")
            }
        }
    }

    func testMonolithicRoutesMatchOracle() throws {
        for c in Self.cases {
            let g = try SZRGGraph.parse(c.graphData, decodeGeoms: true)
            for q in c.expected.queries {
                let tag = "\(c.name)/\(q.label)"
                let r = aStar(graph: g, origin: q.ms, goal: q.me)
                guard let want = q.mono else {
                    XCTAssertNil(r, "\(tag): oracle finds no route"); continue
                }
                guard let r else { XCTFail("\(tag): no route, oracle \(want.t) s"); continue }
                assertClose(r.durationSeconds, want.t, "\(tag) seconds")
                assertClose(r.distanceMeters, want.d, rel: 1e-9, "\(tag) metres")
                XCTAssertEqual(r.nodeSequence, want.n, "\(tag) nodes")
                XCTAssertEqual(r.roads.map(\.name), want.names, "\(tag) roads")
                assertPolyline(r.polyline, want.poly, "\(tag) polyline")
            }
        }
    }

    // MARK: - Spatial (SZCI v3 + SZRC v2 + SZTR)

    func testSpatialIndexV3AndCellsParse() async throws {
        for c in Self.cases {
            let idx = try SZCIIndex.parse(c.indexData)
            XCTAssertEqual(idx.version, 3, c.name)
            XCTAssertEqual(idx.numNodes, c.expected.meta.nodes, c.name)
            XCTAssertEqual(idx.numCells, c.expected.meta.cells, c.name)
            XCTAssertTrue(idx.nodesScaled.isEmpty, "v3 has no region-wide coordinate table")
            var turns = 0
            for (cid, data) in c.cellData {
                let cell = try SZRCCell.parse(data, baseNode: Int(idx.cellBaseNode[cid]))
                XCTAssertEqual(cell.version, 2)
                XCTAssertEqual(cell.nodeCount, Int(idx.cellNodeCount[cid]))
                turns += cell.turns.count
            }
            XCTAssertEqual(turns, c.expected.meta.restrictions, "\(c.name): SZTR records")
        }
    }

    func testSpatialSnapsMatchOracle() async throws {
        for c in Self.cases {
            let (g, _) = try spatialGraph(c)
            for q in c.expected.queries {
                let s = await nearestNodeSpatial(graph: g, lat: lat(q.o), lon: lon(q.o), mode: .origin)
                let e = await nearestNodeSpatial(graph: g, lat: lat(q.d), lon: lon(q.d), mode: .destination)
                XCTAssertEqual(s, q.ss, "\(c.name)/\(q.label) origin snap")
                XCTAssertEqual(e, q.se, "\(c.name)/\(q.label) destination snap")
            }
        }
    }

    func testSpatialOptimalPassMatchesOracleWithTurnRestrictions() async throws {
        for c in Self.cases {
            let (g, idx) = try spatialGraph(c)
            for q in c.expected.queries {
                let tag = "\(c.name)/\(q.label)"
                let r = await aStarSpatial(graph: g, index: idx, origin: q.ss, goal: q.se,
                                           greedyWeight: 1.0, popLimit: 1_000_000)
                guard let want = q.spatial else {
                    XCTAssertNil(r, "\(tag): oracle finds no route"); continue
                }
                guard let r else { XCTFail("\(tag): no route, oracle \(want.t) s"); continue }
                assertClose(r.durationSeconds, want.t, "\(tag) seconds")
                assertClose(r.distanceMeters, want.d, rel: 1e-9, "\(tag) metres")
                XCTAssertEqual(r.nodeSequence, want.n, "\(tag) nodes")
                XCTAssertEqual(r.roads.map(\.name), want.names, "\(tag) roads")
                assertPolyline(r.polyline, want.poly, "\(tag) polyline")
            }
        }
    }

    func testSpatialStrategyChainMatchesWorker() async throws {
        for c in Self.cases {
            let (g, idx) = try spatialGraph(c)
            for q in c.expected.queries {
                let tag = "\(c.name)/\(q.label)"
                let (r, phases) = await routeSpatialChain(graph: g, index: idx,
                                                          origin: q.ss, goal: q.se)
                guard let want = q.worker else {
                    XCTAssertNil(r, "\(tag): worker finds no route"); continue
                }
                guard let r else { XCTFail("\(tag): no route, worker \(want.t) s"); continue }
                assertClose(r.durationSeconds, want.t, rel: 1e-9, "\(tag) seconds")
                assertClose(r.distanceMeters, want.d, rel: 1e-9, "\(tag) metres")
                if q.ss != q.se {
                    XCTAssertEqual(phases.map(\.label), want.phases, "\(tag) passes")
                }
            }
        }
    }

    func testSpatialStrategyChainUnderShrunkenBudgetsMatchesWorker() async throws {
        let hand = try XCTUnwrap(Self.cases.first { $0.name == "handmade" })
        let (g, idx) = try spatialGraph(hand)
        XCTAssertFalse(hand.expected.budgets.isEmpty)
        for b in hand.expected.budgets {
            var budgets = SpatialRouteBudgets.worker
            if let v = b.popLimits.fullOptimal { budgets.optimal = v }
            if let v = b.popLimits.fullWeighted { budgets.weighted = v }
            if let v = b.popLimits.fullGreedy { budgets.greedy = v }
            let (r, phases) = await routeSpatialChain(graph: g, index: idx, origin: b.ss,
                                                      goal: b.se, budgets: budgets)
            // The worker's phases, up to its two-pass fallback (not ported).
            var want: [(String, Bool)] = []
            for p in b.phases {
                guard case .label(let l) = p[0], case .bailed(let bailed) = p[1] else { continue }
                if l.contains("highway-only") { break }
                want.append((l, bailed))
            }
            XCTAssertEqual(phases.map(\.label), want.map(\.0), "\(b.label) passes")
            XCTAssertEqual(phases.map(\.bailed), want.map(\.1), "\(b.label) bails")
            if let t = b.t {
                let r = try XCTUnwrap(r, b.label)
                assertClose(r.durationSeconds, t, rel: 1e-9, "\(b.label) seconds")
                assertClose(r.distanceMeters, b.dist!, rel: 1e-9, "\(b.label) metres")
            } else {
                XCTAssertNil(r, b.label)
            }
        }
    }

    /// The SZCI v3 path through the service: no node-shard reads, coordinates
    /// from the cells, the same route the viewer's worker draws.
    func testZimServicePlansSpatialV3RoutesLikeTheWorker() async throws {
        for c in Self.cases {
            var store: [String: Data] = ["routing-data/graph-cells-index.bin": c.indexData]
            for (cid, d) in c.cellData {
                store[String(format: "routing-data/graph-cell-%05d.bin", cid)] = d
            }
            let svc = DefaultZimService(readers: [(name: "\(c.name).zim", reader: FixtureReader(store))])
            for q in c.expected.queries where q.label != "same_point" {
                let tag = "\(c.name)/\(q.label)"
                do {
                    let r = try await svc.planDrivingRoute(RouteRequest(
                        originLat: lat(q.o), originLon: lon(q.o),
                        destLat: lat(q.d), destLon: lon(q.d)))
                    let want = try XCTUnwrap(q.worker, "\(tag): worker finds no route")
                    assertClose(r.durationSeconds, want.t, rel: 1e-9, "\(tag) seconds")
                    XCTAssertEqual(r.originNode, q.ss, tag)
                    XCTAssertEqual(r.destinationNode, q.se, tag)
                } catch ZimServiceError.noRoute {
                    XCTAssertNil(q.worker, "\(tag): worker routes \(q.worker?.t ?? 0) s")
                } catch ZimServiceError.routeOutsideCoverage {
                    // An endpoint more than 25 km from any road: no answer either way.
                    XCTAssertTrue(q.worker == nil || q.ss == q.se, tag)
                }
            }
        }
    }

    func testZimServicePlansMonolithicRoutesLikeTheOracle() async throws {
        for c in Self.cases {
            let svc = DefaultZimService(readers: [(name: "\(c.name).zim",
                reader: FixtureReader(["routing-data/graph.bin": c.graphData]))])
            for q in c.expected.queries where q.label != "same_point" {
                let tag = "\(c.name)/\(q.label)"
                do {
                    let r = try await svc.planDrivingRoute(RouteRequest(
                        originLat: lat(q.o), originLon: lon(q.o),
                        destLat: lat(q.d), destLon: lon(q.d)))
                    let want = try XCTUnwrap(q.mono, "\(tag): oracle finds no route")
                    assertClose(r.durationSeconds, want.t, "\(tag) seconds")
                    XCTAssertEqual(r.nodeSequence, want.n, tag)
                } catch ZimServiceError.noRoute {
                    XCTAssertNil(q.mono, tag)
                }
            }
        }
    }

    // MARK: - Hand-picked rules, spelled out

    func testCarsNeverUseStepsFootwaysOrDriveAgainstAOneWay() throws {
        let hand = try XCTUnwrap(Self.cases.first { $0.name == "handmade" })
        let g = try SZRGGraph.parse(hand.graphData, decodeGeoms: false)
        for label in ["steps_are_not_for_cars", "one_way_bridge_wrong_way", "snap_off_footway_vertex"] {
            let q = try XCTUnwrap(hand.expected.queries.first { $0.label == label })
            let r = try XCTUnwrap(aStar(graph: g, origin: q.ms, goal: q.me), label)
            for (u, v) in zip(r.nodeSequence, r.nodeSequence.dropFirst()) {
                let s = Int(g.adjOffsets[u]), e = Int(g.adjOffsets[u + 1])
                let usable = (s..<e).contains { k in
                    Int(g.edgeTargets[k]) == v && g.edgeSpeedKmh[k] != 0
                        && !isNoMotor(g.edgeClassAccess[k])
                }
                XCTAssertTrue(usable, "\(label): \(u)->\(v) is not drivable")
            }
        }
    }

    func testLegacySpatialSnapStillWorksWithoutCells() throws {
        // `nearestNodeSpatial(index:)` only knows the v1/v2 node table; on a
        // v3 index (no table) it reports "no node" instead of trapping.
        let hand = try XCTUnwrap(Self.cases.first { $0.name == "handmade" })
        let idx = try SZCIIndex.parse(hand.indexData)
        XCTAssertEqual(nearestNodeSpatial(index: idx, lat: 43.7, lon: 7.4), -1)
    }
}

/// Minimal streetzim reader over in-memory routing entries.
final class FixtureReader: ZimReader, @unchecked Sendable {
    private let store: [String: Data]
    init(_ store: [String: Data]) { self.store = store }
    var metadata: ZimMetadata { ZimMetadata(name: "fixture") }
    var kind: ZimKind { .streetzim }
    var hasFullTextIndex: Bool { false }
    var hasTitleIndex: Bool { false }
    var hasRoutingData: Bool { true }
    func read(path: String) throws -> ZimEntry? {
        store[path].map { ZimEntry(path: path, title: path,
                                   mimetype: "application/octet-stream", content: $0) }
    }
    func readMainPage() throws -> ZimEntry? { nil }
}
