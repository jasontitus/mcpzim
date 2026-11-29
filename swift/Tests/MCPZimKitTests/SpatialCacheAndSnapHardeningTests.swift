// Regression tests for the spatial snapper and cell cache: a forged cell
// index once trapped the snapper (Int64 overflow); a cell evicted while a
// task awaited it left an orphan timestamp that switched eviction off.
import Foundation
import XCTest
@testable import MCPZimKit

final class SpatialSnapHardeningTests: XCTestCase {
    private func u32(_ d: inout Data, _ v: UInt32) {
        var le = v.littleEndian
        withUnsafeBytes(of: &le) { d.append(contentsOf: $0) }
    }
    private func i32(_ d: inout Data, _ v: Int32) { u32(&d, UInt32(bitPattern: v)) }

    private func index(numNodes: UInt32, scale: Int32,
                       cells: [(lat: Int32, lon: Int32, base: UInt32, nodes: UInt32)]) -> Data {
        var d = Data("SZCI".utf8)
        u32(&d, 3); u32(&d, numNodes); u32(&d, 0)
        u32(&d, 1); u32(&d, 0); u32(&d, UInt32(cells.count)); i32(&d, scale)
        for c in cells {
            i32(&d, c.lat); i32(&d, c.lon); u32(&d, c.base); u32(&d, c.nodes); u32(&d, 0); u32(&d, 0)
        }
        u32(&d, 0); u32(&d, 0)
        return d
    }

    /// A forged cell latitude index: the snapper squared the cell-bound
    /// distance as Int64, which overflowed and trapped.
    func testForgedCellLatitudeIndexDoesNotTrapTheSnapper() async throws {
        let idx = try SZCIIndex.parse(index(numNodes: 1, scale: 10, cells: [
            (lat: 2_000_000_000, lon: 0, base: 0, nodes: 1)]))
        let g = SpatialGraph(index: idx) { _ in throw SZCIError.cellNotFound(0) }
        let n = await nearestNodeSpatial(graph: g, lat: 0, lon: 0)
        XCTAssertEqual(n, -1)
    }
}

final class SpatialCacheHardeningTests: XCTestCase {
    private func u32(_ d: inout Data, _ v: UInt32) {
        var le = v.littleEndian
        withUnsafeBytes(of: &le) { d.append(contentsOf: $0) }
    }
    private func i32(_ d: inout Data, _ v: Int32) { u32(&d, UInt32(bitPattern: v)) }

    func makeIndex(_ k: Int) -> Data {
        var d = Data("SZCI".utf8)
        u32(&d, 3); u32(&d, UInt32(k)); u32(&d, 0)
        u32(&d, 1); u32(&d, 0); u32(&d, UInt32(k)); i32(&d, 10)
        for c in 0..<k {
            i32(&d, 400); i32(&d, Int32(c)); u32(&d, UInt32(c)); u32(&d, 1); u32(&d, 0); u32(&d, 0)
        }
        u32(&d, 0); u32(&d, 0)
        return d
    }
    func makeCell(_ id: Int) -> Data {
        var d = Data("SZRC".utf8)
        u32(&d, 2); u32(&d, UInt32(id)); u32(&d, 1); u32(&d, 0); u32(&d, 0); u32(&d, 0)
        i32(&d, 400_500_000); i32(&d, Int32(id) * 1_000_000 + 500_000)
        u32(&d, 0); u32(&d, 0)   // adj
        u32(&d, 0)               // geom offsets
        return d
    }

    /// Concurrent same-cell waiters under a tight byte budget: does the
    /// cache stay within budget afterwards?
    func testConcurrentWaitersLeaveTheByteBudgetEnforced() async throws {
        let k = 400
        let idx = try SZCIIndex.parse(makeIndex(k))
        let cells = (0..<k).map { makeCell($0) }
        let g = SpatialGraph(index: idx, cacheLimit: 4096, maxResidentBytes: 1) { cid in
            try await Task.sleep(nanoseconds: UInt64.random(in: 0...200_000))
            return cells[cid]
        }
        await withTaskGroup(of: Void.self) { grp in
            for i in 0..<6000 {
                grp.addTask {
                    _ = try? await g.cell(id: (i * 7919) % 40)
                }
            }
        }
        // Quiescent: sequential loads of fresh cells must evict down to 1.
        for c in 100..<400 { _ = try await g.cell(id: c) }
        let n = await g.cellsLoaded
        XCTAssertLessThanOrEqual(n, 1)
    }
}

final class CellLoadGate: @unchecked Sendable {
    private let lock = NSLock()
    private var open = false
    private var waiters: [CheckedContinuation<Void, Never>] = []
    func wait() async {
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            lock.lock()
            if open { lock.unlock(); c.resume(); return }
            waiters.append(c)
            lock.unlock()
        }
    }
    func release() {
        lock.lock(); open = true; let w = waiters; waiters = []; lock.unlock()
        for c in w { c.resume() }
    }
}

extension SpatialCacheHardeningTests {
    func testCellEvictedWhileAwaitedDoesNotStopEviction() async throws {
        var worst = 0
        for trial in 0..<100 {
            let k = 64
            let idx = try SZCIIndex.parse(makeIndex(k))
            let cells = (0..<k).map { makeCell($0) }
            let gate = CellLoadGate()
            let g = SpatialGraph(index: idx, cacheLimit: 4096, maxResidentBytes: 1) { cid in
                if cid < 2 { await gate.wait() }
                return cells[cid]
            }
            let a = Task(priority: .high) { _ = try? await g.cell(id: 0) }
            try await Task.sleep(nanoseconds: 2_000_000)
            let b = Task(priority: .background) { _ = try? await g.cell(id: 0) }
            let c = Task(priority: .high) { _ = try? await g.cell(id: 1) }
            try await Task.sleep(nanoseconds: 2_000_000)
            gate.release()
            _ = await (a.value, b.value, c.value)
            for cc in 2..<k { _ = try await g.cell(id: cc) }
            let n = await g.cellsLoaded
            worst = max(worst, n)
        }
        XCTAssertLessThanOrEqual(worst, 1)
    }
}

final class TurnTrailerHardeningTests: XCTestCase {
    private func trailer(_ records: [(UInt8, [UInt32])]) -> [UInt8] {
        var d: [UInt8] = Array("SZTR".utf8)
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        let pool = records.flatMap { $0.1 }
        u32(1); u32(UInt32(records.count)); u32(UInt32(pool.count))
        var off: UInt32 = 0
        u32(0)
        for r in records { off += UInt32(r.1.count); u32(off) }
        d.append(contentsOf: records.map { $0.0 })
        d.append(contentsOf: [UInt8](repeating: 0, count: (4 - records.count % 4) % 4))
        pool.forEach(u32)
        return d
    }

    /// Paths streetzim never writes — too short, a looping a-b-a-b… chain that
    /// once made the search quadratic in its length, a repeated node — are
    /// dropped; a real via-node and via-way restriction is kept.
    func testUnrealRestrictionPathsAreDropped() throws {
        let loop = [UInt32](repeating: 0, count: 8000).enumerated().map { UInt32($0.offset % 2) }
        let records: [(UInt8, [UInt32])] = [
            (6, [1, 2]), (6, loop), (6, [3, 3, 4]),
            (6, [1, 2, 3]), (7, [1, 2, 5, 6, 7]),
            (6, Array(0..<UInt32(TurnRestriction.maxPathNodes + 1))),
        ]
        let bytes = trailer(records)
        let turns = try bytes.withUnsafeBytes { try SZRCCell.parseTurnTrailer($0, at: 0) }
        XCTAssertEqual(turns.map(\.path), [[1, 2, 3], [1, 2, 5, 6, 7]])
        XCTAssertEqual(turns.map(\.flags), [6, 7])
    }
}
