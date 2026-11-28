// SPDX-License-Identifier: MIT
//
// SZCI v3 / SZRC v2 / SZTR readers on forged input: every count is checked
// against the bytes present before anything is allocated or indexed, and a
// node table that does not tile 0..<numNodes is refused (the binary search
// and `base + local` ids depend on it).

import Foundation
import XCTest
@testable import MCPZimKit

final class SZCIv3HostileInputTests: XCTestCase {

    private func u32(_ d: inout Data, _ v: UInt32) {
        var le = v.littleEndian
        withUnsafeBytes(of: &le) { d.append(contentsOf: $0) }
    }
    private func i32(_ d: inout Data, _ v: Int32) { u32(&d, UInt32(bitPattern: v)) }

    /// SZCI v3: header + 24-byte cell records + names.
    private func index(numNodes: UInt32, cells: [(lat: Int32, lon: Int32, base: UInt32, nodes: UInt32)],
                       names: [String] = [""]) -> Data {
        var d = Data("SZCI".utf8)
        u32(&d, 3); u32(&d, numNodes); u32(&d, 0)
        u32(&d, UInt32(names.count))
        let blob = names.joined().data(using: .utf8)!
        u32(&d, UInt32(blob.count)); u32(&d, UInt32(cells.count)); i32(&d, 10)
        for c in cells {
            i32(&d, c.lat); i32(&d, c.lon); u32(&d, c.base); u32(&d, c.nodes); u32(&d, 0); u32(&d, 0)
        }
        var off: UInt32 = 0
        u32(&d, 0)
        for n in names { off += UInt32(n.utf8.count); u32(&d, off) }
        d.append(blob)
        return d
    }

    /// SZRC v2 with `nodes` coordinates, edges `(local source, target)`, and
    /// optional raw trailer bytes after the (empty) geometry blob.
    private func cell(id: UInt32, coords: [(Int32, Int32)], edges: [(Int, UInt32)],
                      trailer: Data = Data()) -> Data {
        var d = Data("SZRC".utf8)
        u32(&d, 2); u32(&d, id); u32(&d, UInt32(coords.count)); u32(&d, UInt32(edges.count))
        u32(&d, 0); u32(&d, 0)
        for (la, lo) in coords { i32(&d, la); i32(&d, lo) }
        var adj = [UInt32](repeating: 0, count: coords.count + 1)
        for (s, _) in edges { adj[s + 1] += 1 }
        for i in 1..<adj.count { adj[i] += adj[i - 1] }
        for a in adj { u32(&d, a) }
        for (_, t) in edges.sorted(by: { $0.0 < $1.0 }) {
            u32(&d, t); u32(&d, (50 << 24) | 1000); u32(&d, 0xFFFF_FFFF); u32(&d, 0); u32(&d, 11)
        }
        u32(&d, 0)              // geom_offsets[0]
        d.append(trailer)
        return d
    }

    private func sztr(r: UInt32, p: UInt32, offsets: [UInt32], flags: [UInt8], pool: [UInt32]) -> Data {
        var d = Data("SZTR".utf8)
        u32(&d, 1); u32(&d, r); u32(&d, p)
        for o in offsets { u32(&d, o) }
        d.append(contentsOf: flags)
        d.append(contentsOf: [UInt8](repeating: 0, count: (4 - flags.count % 4) % 4))
        for v in pool { u32(&d, v) }
        return d
    }

    func testV3IndexParsesNodeRangesAndResolvesCells() throws {
        let idx = try SZCIIndex.parse(index(numNodes: 5, cells: [
            (lat: 437, lon: 74, base: 0, nodes: 2), (lat: 437, lon: 75, base: 2, nodes: 3)]))
        XCTAssertEqual(idx.version, 3)
        XCTAssertTrue(idx.nodesScaled.isEmpty)
        XCTAssertEqual((0..<5).map { idx.cellForNode($0) }, [0, 0, 1, 1, 1])
        XCTAssertNil(idx.cellForNode(5))
        XCTAssertNil(idx.cellForNode(-1))
        XCTAssertEqual(idx.cellForCoords(latE7: 437_100_000, lonE7: 75_200_000), 1)
    }

    func testV3IndexRejectsNodeRangesThatDoNotTile() {
        let forged: [[(lat: Int32, lon: Int32, base: UInt32, nodes: UInt32)]] = [
            [(lat: 0, lon: 0, base: 1, nodes: 2)],                                     // gap at 0
            [(lat: 0, lon: 0, base: 0, nodes: 2), (lat: 0, lon: 1, base: 1, nodes: 1)], // overlap
            [(lat: 0, lon: 0, base: 0, nodes: 0xFFFF_FFFF)],                            // past numNodes
            [(lat: 0, lon: 0, base: 0, nodes: 1)],                                     // short of numNodes
        ]
        for cells in forged {
            XCTAssertThrowsError(try SZCIIndex.parse(index(numNodes: 2, cells: cells)), "\(cells)")
        }
    }

    func testV3IndexRejectsCellCountPastTheBuffer() {
        var d = index(numNodes: 0, cells: [])
        d.replaceSubrange(24..<28, with: [0xFF, 0xFF, 0xFF, 0x0F])   // numCells
        XCTAssertThrowsError(try SZCIIndex.parse(d))
    }

    func testV2CellParsesCoordinatesAndTurnTrailer() throws {
        let trailer = sztr(r: 2, p: 6, offsets: [0, 3, 6], flags: [3, 2], pool: [4, 2, 3, 2, 3, 4])
        let c = try SZRCCell.parse(cell(id: 1, coords: [(10, 20), (30, 40), (50, 60)],
                                        edges: [(0, 3), (1, 4)], trailer: trailer), baseNode: 2)
        XCTAssertEqual(c.version, 2)
        XCTAssertEqual(c.baseNode, 2)
        XCTAssertEqual(c.localIdx(for: 3), 1)
        XCTAssertNil(c.localIdx(for: 1))
        XCTAssertNil(c.localIdx(for: 5))
        XCTAssertEqual(c.coordE7(local: 2)?.lat, 50)
        XCTAssertEqual(c.turns, [TurnRestriction(flags: 3, path: [4, 2, 3]),
                                 TurnRestriction(flags: 2, path: [2, 3, 4])])
        XCTAssertTrue(c.turns[0].isOnly)
        XCTAssertEqual(c.turnRoots[SZRCCell.rootKey(4, 2)], [0])
    }

    func testTurnTrailerWithForgedCountsIsRejected() {
        let coords: [(Int32, Int32)] = [(0, 0)]
        // R and P far beyond the bytes present.
        XCTAssertThrowsError(try SZRCCell.parse(cell(id: 0, coords: coords, edges: [],
            trailer: sztr(r: 0x0FFF_FFFF, p: 3, offsets: [0, 3], flags: [2], pool: [1, 0, 1]))))
        XCTAssertThrowsError(try SZRCCell.parse(cell(id: 0, coords: coords, edges: [],
            trailer: sztr(r: 1, p: 0x0FFF_FFFF, offsets: [0, 3], flags: [2], pool: [1, 0, 1]))))
        // Offsets past the pool or running backwards.
        XCTAssertThrowsError(try SZRCCell.parse(cell(id: 0, coords: coords, edges: [],
            trailer: sztr(r: 1, p: 3, offsets: [0, 9], flags: [2], pool: [1, 0, 1]))))
        XCTAssertThrowsError(try SZRCCell.parse(cell(id: 0, coords: coords, edges: [],
            trailer: sztr(r: 2, p: 3, offsets: [0, 3, 1], flags: [2, 2], pool: [1, 0, 1]))))
    }

    func testUnknownOrAbsentTrailerMeansNoRestrictions() throws {
        var other = sztr(r: 1, p: 3, offsets: [0, 3], flags: [2], pool: [1, 0, 1])
        other.replaceSubrange(4..<8, with: [9, 0, 0, 0])    // SZTR version 9
        let c1 = try SZRCCell.parse(cell(id: 0, coords: [(0, 0)], edges: [], trailer: other))
        XCTAssertTrue(c1.turns.isEmpty)
        let c2 = try SZRCCell.parse(cell(id: 0, coords: [(0, 0)], edges: [], trailer: Data([1, 2, 3])))
        XCTAssertTrue(c2.turns.isEmpty)
    }

    func testCellThatDisagreesWithTheIndexIsRefused() async throws {
        let idx = try SZCIIndex.parse(index(numNodes: 2, cells: [(lat: 0, lon: 0, base: 0, nodes: 2)]))
        // Three nodes where the index promised two; then a legacy v1 cell.
        let wrongCount = cell(id: 0, coords: [(0, 0), (0, 1), (0, 2)], edges: [])
        let g1 = SpatialGraph(index: idx) { _ in wrongCount }
        do { _ = try await g1.cell(id: 0); XCTFail("accepted a mismatched cell") } catch {}
        var v1 = Data("SZRC".utf8)
        for v: UInt32 in [1, 0, 2, 0, 0, 0, 0, 1, 0, 0, 0, 0] { u32(&v1, v) }
        let g2 = SpatialGraph(index: idx) { _ in v1 }
        do { _ = try await g2.cell(id: 0); XCTFail("accepted SZRC v1 under SZCI v3") } catch {}
        let ok = SpatialGraph(index: idx) { _ in self.cell(id: 0, coords: [(5, 6), (7, 8)], edges: [(0, 1)]) }
        let c = try await ok.nodeCoordE7(1)
        XCTAssertEqual(c?.lat, 7)
        let e = try await ok.edgesOfNode(0)
        XCTAssertEqual(e.map(\.target), [1])
    }

    func testEdgeTargetsPastTheGraphAreIgnoredByTheRouter() async throws {
        let idx = try SZCIIndex.parse(index(numNodes: 2, cells: [(lat: 0, lon: 0, base: 0, nodes: 2)]))
        let data = cell(id: 0, coords: [(0, 0), (0, 10_000)], edges: [(0, 0xFFFF_FFF0), (0, 1)])
        let g = SpatialGraph(index: idx) { _ in data }
        let r = await routeSpatial(graph: g, index: idx, origin: 0, goal: 1)
        XCTAssertEqual(r?.nodeSequence, [0, 1])
        XCTAssertEqual(r?.distanceMeters ?? 0, 100, accuracy: 1e-9)
    }

    func testSnapperIgnoresVerticesOnlyFootwaysLeave() async throws {
        // Node 0 is nearest but its only out-edge is a footway (class 17);
        // node 1 is edgeless (accepted as a candidate, a fallback).
        var d = Data("SZRC".utf8)
        for v: UInt32 in [2, 0, 2, 1, 0, 0] { u32(&d, v) }
        i32(&d, 0); i32(&d, 0); i32(&d, 0); i32(&d, 500)
        for a: UInt32 in [0, 1, 1] { u32(&d, a) }
        for v: UInt32 in [1, (5 << 24) | 500, 0xFFFF_FFFF, 0, 17] { u32(&d, v) }
        u32(&d, 0)
        let idx = try SZCIIndex.parse(index(numNodes: 2, cells: [(lat: 0, lon: 0, base: 0, nodes: 2)]))
        let g = SpatialGraph(index: idx) { _ in d }
        let n = await nearestNodeSpatial(graph: g, lat: 0, lon: 0, mode: .origin)
        XCTAssertEqual(n, 1)
    }
}
