// SPDX-License-Identifier: MIT
//
// Spatial-chunked routing graph support: SZCI index (eager) + SZRC per-
// cell edge/geom buffers (lazy). Mirrors the reference reader in
// streetzim/routing/spatial.py and the viewer's routing-worker.js — same
// on-disk layout, same cell-of-node arithmetic, same local indices.
//
// Formats read (streetzim docs/formats.md):
//   * SZCI v3 + SZRC v2 — what streetzim writes today: nodes numbered
//     cell-major, each cell owns a contiguous node range, coordinates live
//     in the cells, and a cell may end in an SZTR turn-restriction trailer.
//   * SZCI v1 (inline node table) / v2 (node table sharded into
//     nodes-scaled-NNN.bin) + SZRC v1 (global node list) — read-only
//     legacy layouts still in published continent ZIMs.
//
// Concurrency: ``SpatialGraph`` is an actor so cell loads serialise per
// instance — we never fire two overlapping fetches for the same cell.
// Callers that need to route multiple concurrent requests should hold
// the graph as a shared reference; the actor semantics handle the rest.

import Foundation


/// One outbound edge from a node in a spatial graph. Mirrors the flat
/// stride-5 layout inside an SZRC cell — we unpack into fields here
/// rather than a `SIMD5` (stdlib only provides SIMD2/3/4/8 etc.).
public struct SpatialEdge: Sendable, Hashable {
    public let target: UInt32
    public let speedDist: UInt32
    public let geomLocal: UInt32
    public let nameIdx: UInt32
    public let classAccess: UInt32

    /// Convenience: unpack the speed (top 8 bits) and distance in meters
    /// (bottom 24 bits, in decimetres) as v4/v5 SZRG does.
    public var speedKmh: UInt8 { UInt8((speedDist >> 24) & 0xFF) }
    public var distanceMeters: Double { Double(speedDist & 0x00FFFFFF) / 10.0 }
    public var isRoundabout: Bool { (classAccess >> 8) & 1 != 0 }
    public var isLink: Bool {
        let cls = classAccess & 0x1F
        return cls == 2 || cls == 4 || cls == 6 || cls == 8 || cls == 10
    }
}


public enum SZCIError: Error, CustomStringConvertible {
    case badMagic(String)
    case unsupportedVersion(UInt32, String)
    case truncated(String)
    case cellNotFound(Int)
    case cellIDMismatch(expected: Int, got: Int)

    public var description: String {
        switch self {
        case .badMagic(let m): return "SZCI/SZRC bad magic: \(m)"
        case .unsupportedVersion(let v, let kind): return "Unsupported \(kind) version \(v)"
        case .truncated(let s): return "truncated \(s)"
        case .cellNotFound(let cid): return "cell \(cid) not in ZIM"
        case .cellIDMismatch(let expected, let got):
            return "SZRC cell_id mismatch: expected \(expected), got \(got)"
        }
    }
}


/// Bounds-check a declared length BEFORE looping over it. Parse inputs
/// come from ZIM blobs that may be corrupt or adversarial — a raw
/// `UInt32` count of 0xFFFFFFFF would otherwise overflow Int when
/// multiplied by element stride or walk past the buffer end. Throws
/// `SZCIError.truncated` with a descriptive label on overflow or
/// insufficient remaining bytes, so the caller can skip the ZIM
/// gracefully instead of trapping.
@inline(__always)
internal func requireBytes(
    _ count: Int, perEntry: Int, remaining: Int, label: String
) throws {
    if count < 0 {
        throw SZCIError.truncated("\(label): negative count \(count)")
    }
    let (needed, overflow) = count.multipliedReportingOverflow(by: perEntry)
    if overflow || needed > remaining {
        throw SZCIError.truncated(
            "\(label): needs \(count)×\(perEntry) bytes, have \(remaining)"
        )
    }
}


/// Cross-check the SZCI **v2** sharded-node header. v1's node table lives in
/// the SZCI blob, so `requireBytes(numNodes, perEntry: 8, …)` bounds it by
/// bytes that are demonstrably there; v2 moved the table out to
/// `nodes-scaled-NNN.bin`, which left `numNodes` completely unchecked at parse
/// time and feeding a `[Int32](count: numNodes * 2)` pre-read allocation —
/// ~34 GB at 0xFFFFFFFF, i.e. an OOM jetsam on the routing path of a ZIM that
/// arrived over P2P nearby-share (DS4 medium 2026-08-13).
///
/// The shard geometry is the only cross-check available without a reader: the
/// writer emits exactly `ceil(numNodes / nodesPerShard)` shards and places
/// shard *i* at element offset `i * nodesPerShard * 2`, so any other triple is
/// forged. Products are overflow-checked because `numNodeShards ×
/// nodesPerShard` at 0xFFFFFFFF each is ~1.8e19 — past `Int.max`, which traps.
/// `ZimService.loadNodeShards` then re-grounds the count in the shards' real
/// byte counts before it allocates.
@inline(__always)
internal func requireShardGeometry(
    numNodes: Int, numNodeShards: Int, nodesPerShard: Int
) throws {
    if numNodes == 0 {
        guard numNodeShards == 0 else {
            throw SZCIError.truncated(
                "SZCI v2 node shards: \(numNodeShards) shards declared for 0 nodes")
        }
        return
    }
    guard numNodes > 0, numNodeShards >= 1, nodesPerShard >= 1 else {
        throw SZCIError.truncated(
            "SZCI v2 node shards: \(numNodes) nodes in \(numNodeShards)×\(nodesPerShard)")
    }
    let (capacity, capOverflow) =
        numNodeShards.multipliedReportingOverflow(by: nodesPerShard)
    let (priorCapacity, priorOverflow) =
        (numNodeShards - 1).multipliedReportingOverflow(by: nodesPerShard)
    guard !capOverflow, !priorOverflow,
          numNodes <= capacity, numNodes > priorCapacity
    else {
        throw SZCIError.truncated(
            "SZCI v2 node shards: \(numNodes) nodes is not ceil-consistent "
            + "with \(numNodeShards)×\(nodesPerShard)")
    }
}


/// Eager-loaded spatial index. Mirrors `SZCIIndex` in streetzim's
/// streetzim/routing/spatial.py.
///
/// Three layouts (docs/formats.md in streetzim):
///   * v1 — node table inline (source node order), 20-byte cell records.
///   * v2 — node table sharded into `routing-data/nodes-scaled-NNN.bin`
///          (40-byte header), 20-byte cell records.
///   * v3 — what streetzim writes today: NO node table. Nodes are numbered
///          cell-major, each cell owns the contiguous range
///          `cellBaseNode[c] ..< cellBaseNode[c] + cellNodeCount[c]`, and the
///          coordinates live in the SZRC v2 cell payloads (24-byte records).
public struct SZCIIndex: Sendable {
    public let version: UInt32
    public let numNodes: Int
    public let numEdges: Int
    public let numNames: Int
    public let numCells: Int
    /// Degrees-per-cell scaling factor. 1 ⇒ 1° cells; 10 ⇒ 0.1° cells.
    public let cellScale: Int32
    /// v2 sharded-node metadata (both 0 for v1, which inlines the nodes).
    public let numNodeShards: Int
    public let nodesPerShard: Int
    /// Global nodes in source order: index 2*n is lat_e7, 2*n+1 is lon_e7.
    /// v1 fills this at parse; v2 leaves it EMPTY until `loadNodeShards`
    /// assembles it from the routing-data/nodes-scaled-NNN.bin shards; v3
    /// never has one (coordinates come from the cells).
    public var nodesScaled: [Int32]
    /// Parallel arrays of cell metadata.
    public let cellLatIdx: [Int32]
    public let cellLonIdx: [Int32]
    /// v3: first global node id of each cell (empty for v1/v2).
    public let cellBaseNode: [UInt32]
    public let cellNodeCount: [UInt32]
    public let cellEdgeCount: [UInt32]
    public let cellGeomCount: [UInt32]
    /// (lat_cell_idx, lon_cell_idx) → cell_id lookup.
    public let cellIdByKey: [Int64: Int]

    /// Names table. Held as bytes + offsets to defer UTF-8 decoding to
    /// the few names a routing request actually emits.
    public let nameOffsets: [UInt32]
    public let namesBlob: [UInt8]

    /// True for SZCI v3: coordinates live in the cells.
    public var hasCellCoordinates: Bool { version == 3 }

    public func name(_ idx: UInt32) -> String {
        let i = Int(idx)
        guard i > 0, i < numNames else { return "" }
        let s = Int(nameOffsets[i])
        let e = Int(nameOffsets[i + 1])
        // nameOffsets are raw from an untrusted SZCI; a crafted offset past
        // the blob (or non-monotonic) would drive the UnsafeBufferPointer read
        // out of bounds of namesBlob (DS4 medium). Treat as empty. (e > s also
        // covers the previous e == s empty-name case.)
        guard e > s, s >= 0, e <= namesBlob.count else { return "" }
        return namesBlob.withUnsafeBufferPointer { bp -> String in
            let slice = UnsafeBufferPointer(start: bp.baseAddress!.advanced(by: s),
                                             count: e - s)
            return String(decoding: slice, as: UTF8.self)
        }
    }

    /// The cell owning a global node. v3: binary search over the cells'
    /// node ranges (validated contiguous at parse). v1/v2: the node's
    /// coordinate bucket, matching Python cell_of() floor semantics.
    public func cellForNode(_ nodeIdx: Int) -> Int? {
        guard nodeIdx >= 0, nodeIdx < numNodes else { return nil }
        if version == 3 {
            var lo = 0, hi = numCells
            while lo < hi {
                let mid = (lo + hi) >> 1
                if Int(cellBaseNode[mid]) <= nodeIdx { lo = mid + 1 } else { hi = mid }
            }
            let cid = lo - 1
            guard cid >= 0, nodeIdx < Int(cellBaseNode[cid]) + Int(cellNodeCount[cid]) else {
                return nil
            }
            return cid
        }
        guard nodeIdx * 2 + 1 < nodesScaled.count else { return nil }
        return cellForCoords(latE7: nodesScaled[nodeIdx * 2], lonE7: nodesScaled[nodeIdx * 2 + 1])
    }

    /// Cell id holding a coordinate, or nil when that cell is empty.
    public func cellForCoords(latE7: Int32, lonE7: Int32) -> Int? {
        // Python: (lat_e7 * scale) // 10_000_000. Swift's integer / rounds
        // toward zero, so apply explicit floor to match on negatives.
        let latCell = floorDiv(Int64(latE7) * Int64(cellScale), 10_000_000)
        let lonCell = floorDiv(Int64(lonE7) * Int64(cellScale), 10_000_000)
        guard let la = Int32(exactly: latCell), let lo = Int32(exactly: lonCell) else { return nil }
        return cellIdByKey[Self.encodeKey(lat: la, lon: lo)]
    }

    /// Coordinate of a node from the v1/v2 node table (nil for v3, whose
    /// coordinates are in the cells — see `SpatialGraph.nodeCoordE7`).
    public func tableCoordE7(_ node: Int) -> (lat: Int32, lon: Int32)? {
        guard node >= 0, node * 2 + 1 < nodesScaled.count else { return nil }
        return (nodesScaled[node * 2], nodesScaled[node * 2 + 1])
    }

    @inline(__always)
    static func encodeKey(lat: Int32, lon: Int32) -> Int64 {
        // Pack two signed 32s into a 64-bit key — cheaper than
        // allocating a (Int32, Int32) tuple as a dictionary key.
        return (Int64(lat) << 32) | Int64(UInt32(bitPattern: lon))
    }
}


/// One OSM turn restriction as a node path (streetzim
/// streetzim/routing/restrictions.py): `[u, v, w]` for a via node,
/// `[u, a, …, b, w]` for via ways. NO bans the last step; ONLY allows only
/// it. Stored in the SZRC cell holding `path[1]`.
public struct TurnRestriction: Sendable, Equatable {
    public static let onlyBit: UInt8 = 1   // else NO
    public static let carBit: UInt8 = 2
    public static let bikeBit: UInt8 = 4
    /// Longest path kept. streetzim writes `[u, v, w]` or the junctions along
    /// the via ways — a handful of nodes; a longer path is not real data and
    /// would make the search quadratic in its length.
    public static let maxPathNodes = 64
    public let flags: UInt8
    public let path: [UInt32]
    public var isOnly: Bool { flags & Self.onlyBit != 0 }
    public var bindsCars: Bool { flags & Self.carBit != 0 }
}


/// One parsed SZRC cell. Immutable once constructed; safe to share.
public struct SZRCCell: Sendable {
    public let cellId: Int
    /// SZRC version: 1 (global node list; coords in the SZCI v1/v2 table)
    /// or 2 (coords inline; nodes are `baseNode ..< baseNode + nodeCount`).
    public let version: UInt32
    public let baseNode: Int
    public let nodeCount: Int
    public let edgeCount: Int
    public let geomCount: Int
    public let cellNodesGlobal: [UInt32]      // v1 only, sorted ascending
    public let nodesScaled: [Int32]           // v2 only: lat_e7, lon_e7 per local node
    public let cellAdj: [UInt32]              // length nodeCount + 1
    public let edges: [UInt32]                // stride 5: target, speed_dist, geom_local, name, class_access
    public let geomOffsets: [UInt32]          // length geomCount + 1
    public let geomBlob: [UInt8]
    /// SZTR trailer: restrictions whose first via node is in this cell.
    public let turns: [TurnRestriction]
    /// (path[0], path[1]) → indices into `turns`, for the router.
    let turnRoots: [UInt64: [Int]]
    /// Approximate resident size, for the graph's byte budget.
    public let byteCount: Int

    /// Returns the local position of `globalNodeIdx` in this cell, or
    /// nil if the cell doesn't own that node.
    public func localIdx(for globalNodeIdx: UInt32) -> Int? {
        if version == 2 {
            let local = Int(globalNodeIdx) - baseNode
            return local >= 0 && local < nodeCount ? local : nil
        }
        var lo = 0
        var hi = cellNodesGlobal.count
        while lo < hi {
            let mid = (lo + hi) >> 1
            let v = cellNodesGlobal[mid]
            if v < globalNodeIdx { lo = mid + 1 }
            else if v > globalNodeIdx { hi = mid }
            else { return mid }
        }
        return nil
    }

    /// Global node id of a local index.
    @inline(__always)
    public func globalNode(local: Int) -> Int {
        version == 2 ? baseNode + local : Int(cellNodesGlobal[local])
    }

    /// Inline coordinate of a local node (SZRC v2 only).
    @inline(__always)
    public func coordE7(local: Int) -> (lat: Int32, lon: Int32)? {
        guard version == 2, local >= 0, local < nodeCount else { return nil }
        return (nodesScaled[local * 2], nodesScaled[local * 2 + 1])
    }

    @inline(__always)
    static func rootKey(_ a: UInt32, _ b: UInt32) -> UInt64 { UInt64(a) << 32 | UInt64(b) }

    /// Decode a cell-local geom index to [(lat, lon)] points. Zigzag-
    /// varint format, identical to SZRG/SZGM polyline blobs.
    public func decodeGeom(localIdx gi: Int) throws -> [(lat: Double, lon: Double)] {
        // geomOffsets are raw UInt32 from an untrusted SZRC cell; validate the
        // index and the resulting window against the blob before any pointer
        // read, or a crafted offset drives readInt32LE/readVarintLE out of
        // bounds of geomBlob (DS4 high finding 2026-08-03; reachable per route
        // edge via SpatialGraph.decodeGeomForEdge).
        guard gi >= 0, gi + 1 < geomOffsets.count else {
            throw SZCIError.truncated("geom index \(gi) out of range (\(geomOffsets.count) offsets)")
        }
        let start = Int(geomOffsets[gi])
        let end = Int(geomOffsets[gi + 1])
        if end <= start { return [] }
        guard start >= 0, end <= geomBlob.count, end - start >= 8 else {
            throw SZCIError.truncated("geom window [\(start)..\(end)] exceeds blob \(geomBlob.count)")
        }
        return try geomBlob.withUnsafeBufferPointer { bp -> [(lat: Double, lon: Double)] in
            let base = UnsafeRawBufferPointer(bp)
            let lon0 = SZRGInt.readInt32LE(base, at: start)
            let lat0 = SZRGInt.readInt32LE(base, at: start + 4)
            var pts: [(lat: Double, lon: Double)] = [(Double(lat0) / 1e7, Double(lon0) / 1e7)]
            if end - start <= 8 { return pts }
            var lonE7 = lon0
            var latE7 = lat0
            var i = start + 8
            while i < end {
                let (dlonRaw, ni1) = SZRGInt.readVarintLE(base, at: i, end: end)
                let dlon = zigzagDecode(dlonRaw)
                let (dlatRaw, ni2) = SZRGInt.readVarintLE(base, at: ni1, end: end)
                let dlat = zigzagDecode(dlatRaw)
                // A malformed varint delta outside Int32 range would trap
                // `Int32(_:)`; reject it as truncated instead.
                guard let dlonI = Int32(exactly: dlon), let dlatI = Int32(exactly: dlat) else {
                    throw SZCIError.truncated("geom delta")
                }
                lonE7 &+= dlonI
                latE7 &+= dlatI
                pts.append((Double(latE7) / 1e7, Double(lonE7) / 1e7))
                i = ni2
            }
            return pts
        }
    }
}


/// Actor-protected lazy graph: eager SZCI index + cache of fetched cells.
public actor SpatialGraph {
    public let index: SZCIIndex

    private var cells: [Int: SZRCCell] = [:]
    private var inFlight: [Int: Task<SZRCCell, Error>] = [:]
    /// Monotonic access counter: each hit/load stamps the cell's entry
    /// in `accessTime`. O(1) touch on hit; eviction pays one O(cells)
    /// min-scan on miss when the cache is full. Earlier revision used an
    /// `lru: [Int]` with `firstIndex(of:) + remove(at:)` on every hit,
    /// which is O(n) per access — A* hammers the same cells thousands
    /// of times per route so that added up.
    private var accessTime: [Int: UInt64] = [:]
    private var clock: UInt64 = 0
    private let cacheLimit: Int
    /// Byte budget for resident cells (the viewer's worker keeps 64 MB):
    /// streetzim's scale-10 v3 cells are small and a long route touches
    /// hundreds of them, legacy 1° cells can be tens of MB each — a cell
    /// count alone suits neither.
    private let maxResidentBytes: Int
    private var residentBytes = 0

    /// Caller-supplied async fetcher. Receives a cell_id, returns the
    /// raw SZRC bytes. Typically wraps a libzim read or HTTP fetch.
    private let fetch: @Sendable (Int) async throws -> Data

    public init(
        index: SZCIIndex,
        cacheLimit: Int = 32,
        maxResidentBytes: Int = 64 * 1024 * 1024,
        fetch: @escaping @Sendable (Int) async throws -> Data
    ) {
        precondition(cacheLimit > 0,
                     "SpatialGraph cacheLimit must be > 0 (got \(cacheLimit))")
        self.index = index
        self.cacheLimit = cacheLimit
        self.maxResidentBytes = max(1, maxResidentBytes)
        self.fetch = fetch
    }

    /// The immutable cell owning `globalNodeIdx`, or nil when the node is
    /// outside every cell. One actor hop hands back the whole cell so hot
    /// callers (the A* pop loop, which expands up to `popLimit` nodes per
    /// route) can walk the flat stride-5 edge array directly instead of
    /// paying an actor hop plus a fresh `[SpatialEdge]` materialisation
    /// per expansion.
    public func cell(containingNode globalNodeIdx: Int) async throws -> SZRCCell? {
        guard let cid = index.cellForNode(globalNodeIdx) else { return nil }
        return try await ensureCell(cid)
    }

    /// Cell by id (nil when out of range).
    public func cell(id cid: Int) async throws -> SZRCCell? {
        guard cid >= 0, cid < index.numCells else { return nil }
        return try await ensureCell(cid)
    }

    /// A node's coordinate: from the v1/v2 node table, or (v3) from the
    /// cell that owns it, which this loads.
    public func nodeCoordE7(_ node: Int) async throws -> (lat: Int32, lon: Int32)? {
        if !index.hasCellCoordinates { return index.tableCoordE7(node) }
        guard let cid = index.cellForNode(node) else { return nil }
        let cell = try await ensureCell(cid)
        return cell.coordE7(local: node - cell.baseNode)
    }

    /// Returns the list of outbound edges for a global node. Fetches +
    /// parses the owning cell on first access.
    public func edgesOfNode(_ globalNodeIdx: Int) async throws -> [SpatialEdge] {
        guard let cid = index.cellForNode(globalNodeIdx) else { return [] }
        let cell = try await ensureCell(cid)
        guard let local = cell.localIdx(for: UInt32(globalNodeIdx)) else { return [] }
        let eStart = Int(cell.cellAdj[local])
        let eEnd = Int(cell.cellAdj[local + 1])
        guard eStart >= 0, eStart <= eEnd, eEnd <= cell.edgeCount else {
            throw SZCIError.truncated(
                "cell adjacency [\(eStart)..\(eEnd)] exceeds \(cell.edgeCount) edges")
        }
        var out: [SpatialEdge] = []
        out.reserveCapacity(eEnd - eStart)
        for ei in eStart..<eEnd {
            let base = ei * 5
            guard cell.edges[base] < UInt32(index.numNodes) else { continue }
            out.append(SpatialEdge(
                target: cell.edges[base],
                speedDist: cell.edges[base + 1],
                geomLocal: cell.edges[base + 2],
                nameIdx: cell.edges[base + 3],
                classAccess: cell.edges[base + 4]
            ))
        }
        return out
    }

    /// Decode polyline for an edge whose source is `globalNodeIdx`.
    /// Returns nil for the NO_GEOM sentinel.
    public func decodeGeomForEdge(
        sourceNode globalNodeIdx: Int,
        geomLocal: UInt32
    ) async throws -> [(lat: Double, lon: Double)]? {
        if geomLocal == 0xFFFFFFFF { return nil }
        guard let cid = index.cellForNode(globalNodeIdx) else { return nil }
        let cell = try await ensureCell(cid)
        return try cell.decodeGeom(localIdx: Int(geomLocal))
    }

    // MARK: - Cell cache

    public var cellsLoaded: Int { cells.count }

    private func ensureCell(_ cid: Int) async throws -> SZRCCell {
        if let c = cells[cid] {
            clock &+= 1
            accessTime[cid] = clock
            return c
        }
        if let pending = inFlight[cid] {
            let cell = try await pending.value
            // Touch on wait-hit so concurrent waiters keep the cell warm, but
            // only while it is still cached: it may have been evicted while
            // this task waited, and a timestamp for an uncached cell would
            // be an orphan the eviction scan keeps picking.
            if cells[cid] != nil {
                clock &+= 1
                accessTime[cid] = clock
            }
            return cell
        }
        // Detached so the fetch I/O + parse CPU run OFF this actor's
        // executor: an unstructured `Task {}` here inherits actor
        // isolation, which serialised every cell load behind the actor —
        // concurrent routes waiting on *different* cells paid the sum of
        // their fetch latencies instead of the max. `inFlight` still
        // dedups concurrent same-cell loads.
        let fetcher = self.fetch
        let idx = self.index
        let task = Task.detached { @Sendable () async throws -> SZRCCell in
            let data = try await fetcher(cid)
            let v3 = idx.hasCellCoordinates
            let base = v3 && cid >= 0 && cid < idx.cellBaseNode.count ? Int(idx.cellBaseNode[cid]) : 0
            let cell = try SZRCCell.parse(data, baseNode: base)
            if cell.cellId != cid {
                throw SZCIError.cellIDMismatch(expected: cid, got: cell.cellId)
            }
            // SZRC v2 carries coordinates and needs SZCI v3's node ranges;
            // SZRC v1 needs the v1/v2 node table. A mismatched pair, or a
            // node count that disagrees with the index, would index the
            // wrong nodes — reject it.
            if v3 {
                guard cell.version == 2, cid < idx.cellNodeCount.count,
                      cell.nodeCount == Int(idx.cellNodeCount[cid]) else {
                    throw SZCIError.truncated(
                        "SZRC v\(cell.version) cell \(cid) does not match SZCI v3 node range")
                }
            } else if cell.version != 1 {
                throw SZCIError.truncated("SZRC v\(cell.version) cell in an SZCI v\(idx.version) graph")
            }
            return cell
        }
        inFlight[cid] = task
        do {
            let cell = try await task.value
            inFlight[cid] = nil
            if cells[cid] == nil {
                cells[cid] = cell
                residentBytes += cell.byteCount
            }
            clock &+= 1
            accessTime[cid] = clock
            evict(keeping: cid)
            return cell
        } catch {
            inFlight[cid] = nil
            throw error
        }
    }

    /// Drop least-recently-used cells while over the count or byte budget,
    /// never the cell just loaded.
    private func evict(keeping keep: Int) {
        while cells.count > 1, cells.count > cacheLimit || residentBytes > maxResidentBytes {
            // O(resident cells) scan, only on a miss past the budget.
            var evict = -1
            var oldest = UInt64.max
            for (k, t) in accessTime where t < oldest && k != keep {
                oldest = t
                evict = k
            }
            guard evict >= 0 else { return }
            accessTime[evict] = nil
            // An orphaned timestamp (no cell behind it): drop it and keep
            // looking rather than give up evicting for good.
            guard let c = cells.removeValue(forKey: evict) else { continue }
            residentBytes -= c.byteCount
        }
    }
}


// MARK: - Parsers

public extension SZCIIndex {
    static func parse(_ data: Data) throws -> SZCIIndex {
        guard data.count >= 32 else { throw SZCIError.truncated("SZCI header") }
        return try data.withUnsafeBytes { raw -> SZCIIndex in
            if !compareMagic(raw, bytes: [0x53, 0x5A, 0x43, 0x49] /* "SZCI" */) {
                throw SZCIError.badMagic("expected SZCI")
            }
            let version = SZRGInt.readUInt32LE(raw, at: 4)
            // v1 inlines the node table; v2 shards it into
            // nodes-scaled-NNN.bin; v3 (streetzim's current writer) has no
            // node table at all — cells carry the coordinates.
            if version != 1 && version != 2 && version != 3 {
                throw SZCIError.unsupportedVersion(version, "SZCI")
            }
            let numNodes = Int(SZRGInt.readUInt32LE(raw, at: 8))
            let numEdges = Int(SZRGInt.readUInt32LE(raw, at: 12))
            let numNames = Int(SZRGInt.readUInt32LE(raw, at: 16))
            let namesBytes = Int(SZRGInt.readUInt32LE(raw, at: 20))
            let numCells = Int(SZRGInt.readUInt32LE(raw, at: 24))
            let cellScale = SZRGInt.readInt32LE(raw, at: 28)
            // cells per degree. `cellForCoords` narrows lat*scale/1e7 to Int32,
            // and a non-positive scale maps every node to one bogus cell. Real
            // builds use single or double digits; reject anything a crafted
            // index could abuse.
            guard cellScale >= 1, cellScale <= 100_000 else {
                throw SZCIError.truncated("SZCI cell scale \(cellScale) out of range")
            }

            // Each declared-size field below drives a loop over an
            // attacker-controllable count. Validate the total bytes
            // needed stays inside the buffer BEFORE looping, using
            // overflow-safe multiplication — a crafted `numNodes =
            // 0xFFFFFFFF` otherwise either traps on Int overflow or
            // walks off the end of `raw`.
            var off = 32
            var numNodeShards = 0
            var nodesPerShard = 0
            var nodes: [Int32] = []
            if version == 1 {
                try requireBytes(numNodes, perEntry: 8, remaining: raw.count - off,
                                 label: "nodes")
                nodes.reserveCapacity(numNodes * 2)
                for _ in 0..<(numNodes * 2) {
                    nodes.append(SZRGInt.readInt32LE(raw, at: off))
                    off += 4
                }
            } else if version == 2 {
                // v2: two extra header u32s (num_node_shards, nodes_per_shard),
                // then NO inline nodes — `loadNodeShards` fills `nodesScaled`
                // from routing-data/nodes-scaled-NNN.bin before routing.
                guard raw.count >= 40 else { throw SZCIError.truncated("SZCI v2 header") }
                numNodeShards = Int(SZRGInt.readUInt32LE(raw, at: 32))
                nodesPerShard = Int(SZRGInt.readUInt32LE(raw, at: 36))
                off = 40
                // v1 gets its bound from `requireBytes` above; v2's node table
                // isn't in this blob, so the shard triple is what stands
                // between an untrusted `numNodes` and the allocation in
                // `loadNodeShards`.
                try requireShardGeometry(numNodes: numNodes,
                                         numNodeShards: numNodeShards,
                                         nodesPerShard: nodesPerShard)
            }

            let cellRecord = version == 3 ? 24 : 20
            try requireBytes(numCells, perEntry: cellRecord, remaining: raw.count - off,
                             label: "cells")
            var cellLat = [Int32](); cellLat.reserveCapacity(numCells)
            var cellLon = [Int32](); cellLon.reserveCapacity(numCells)
            var cellBase = [UInt32](); if version == 3 { cellBase.reserveCapacity(numCells) }
            var cellNC = [UInt32](); cellNC.reserveCapacity(numCells)
            var cellEC = [UInt32](); cellEC.reserveCapacity(numCells)
            var cellGC = [UInt32](); cellGC.reserveCapacity(numCells)
            var keyToId: [Int64: Int] = [:]
            keyToId.reserveCapacity(numCells)
            // v3 node ranges must tile 0 ..< numNodes in cell order: the
            // binary search in `cellForNode` and every `base + local` id
            // assume it, and the writer guarantees it. A forged table (gaps,
            // overlaps, a range past numNodes) is rejected here.
            var nextBase = 0
            for cid in 0..<numCells {
                let la = SZRGInt.readInt32LE(raw, at: off)
                let lo = SZRGInt.readInt32LE(raw, at: off + 4)
                var p = off + 8
                if version == 3 {
                    let base = SZRGInt.readUInt32LE(raw, at: p)
                    p += 4
                    guard Int(base) == nextBase else {
                        throw SZCIError.truncated(
                            "SZCI v3 cell \(cid) starts at node \(base), expected \(nextBase)")
                    }
                    cellBase.append(base)
                }
                let nc = SZRGInt.readUInt32LE(raw, at: p)
                let ec = SZRGInt.readUInt32LE(raw, at: p + 4)
                let gc = SZRGInt.readUInt32LE(raw, at: p + 8)
                if version == 3 {
                    nextBase += Int(nc)
                    guard nextBase <= numNodes else {
                        throw SZCIError.truncated("SZCI v3 cell \(cid) runs past \(numNodes) nodes")
                    }
                }
                cellLat.append(la); cellLon.append(lo)
                cellNC.append(nc); cellEC.append(ec); cellGC.append(gc)
                keyToId[encodeKey(lat: la, lon: lo)] = cid
                off += cellRecord
            }
            if version == 3 && nextBase != numNodes {
                throw SZCIError.truncated(
                    "SZCI v3 cells hold \(nextBase) nodes, header says \(numNodes)")
            }

            try requireBytes(numNames + 1, perEntry: 4, remaining: raw.count - off,
                             label: "name offsets")
            var nameOffsets = [UInt32](); nameOffsets.reserveCapacity(numNames + 1)
            for _ in 0...numNames {
                nameOffsets.append(SZRGInt.readUInt32LE(raw, at: off))
                off += 4
            }
            try requireBytes(namesBytes, perEntry: 1, remaining: raw.count - off,
                             label: "names blob")
            // Single bulk copy (memcpy path) instead of a byte-append loop.
            let namesBlob = [UInt8](raw[off ..< off + namesBytes])

            return SZCIIndex(
                version: version,
                numNodes: numNodes,
                numEdges: numEdges,
                numNames: numNames,
                numCells: numCells,
                cellScale: cellScale,
                numNodeShards: numNodeShards,
                nodesPerShard: nodesPerShard,
                nodesScaled: nodes,
                cellLatIdx: cellLat,
                cellLonIdx: cellLon,
                cellBaseNode: cellBase,
                cellNodeCount: cellNC,
                cellEdgeCount: cellEC,
                cellGeomCount: cellGC,
                cellIdByKey: keyToId,
                nameOffsets: nameOffsets,
                namesBlob: namesBlob
            )
        }
    }
}


public extension SZRCCell {
    /// Parse one SZRC cell. `baseNode` is the cell's first global node id
    /// from the SZCI v3 index (`cellBaseNode[cellId]`); SZRC v2 numbers its
    /// nodes from it. Ignored for v1, which lists global ids.
    static func parse(_ data: Data, baseNode: Int = 0) throws -> SZRCCell {
        guard data.count >= 28 else { throw SZCIError.truncated("SZRC header") }
        return try data.withUnsafeBytes { raw -> SZRCCell in
            if !compareMagic(raw, bytes: [0x53, 0x5A, 0x52, 0x43] /* "SZRC" */) {
                throw SZCIError.badMagic("expected SZRC")
            }
            let version = SZRGInt.readUInt32LE(raw, at: 4)
            if version != 1 && version != 2 {
                throw SZCIError.unsupportedVersion(version, "SZRC")
            }
            let cellId = Int(SZRGInt.readUInt32LE(raw, at: 8))
            let nodeCount = Int(SZRGInt.readUInt32LE(raw, at: 12))
            let edgeCount = Int(SZRGInt.readUInt32LE(raw, at: 16))
            let geomCount = Int(SZRGInt.readUInt32LE(raw, at: 20))
            let geomBytes = Int(SZRGInt.readUInt32LE(raw, at: 24))
            var off = 28

            var cellNodes = [UInt32]()
            var coords = [Int32]()
            if version == 1 {
                try requireBytes(nodeCount, perEntry: 4, remaining: raw.count - off,
                                 label: "cell nodes")
                cellNodes.reserveCapacity(nodeCount)
                for _ in 0..<nodeCount {
                    cellNodes.append(SZRGInt.readUInt32LE(raw, at: off))
                    off += 4
                }
            } else {
                // v2: coordinates inline, (lat_e7, lon_e7) per local node.
                try requireBytes(nodeCount, perEntry: 8, remaining: raw.count - off,
                                 label: "cell coords")
                guard baseNode >= 0 else { throw SZCIError.truncated("negative cell base node") }
                coords.reserveCapacity(nodeCount * 2)
                for _ in 0..<(nodeCount * 2) {
                    coords.append(SZRGInt.readInt32LE(raw, at: off))
                    off += 4
                }
            }
            try requireBytes(nodeCount + 1, perEntry: 4, remaining: raw.count - off,
                             label: "cell adj")
            var cellAdj = [UInt32](); cellAdj.reserveCapacity(nodeCount + 1)
            for _ in 0...nodeCount {
                cellAdj.append(SZRGInt.readUInt32LE(raw, at: off))
                off += 4
            }
            try requireBytes(edgeCount, perEntry: 20, remaining: raw.count - off,
                             label: "cell edges")
            guard cellAdj.first == 0,
                  cellAdj.last == UInt32(edgeCount),
                  zip(cellAdj, cellAdj.dropFirst()).allSatisfy({ $0 <= $1 }),
                  cellAdj.allSatisfy({ $0 <= UInt32(edgeCount) })
            else {
                throw SZCIError.truncated("invalid cell adjacency offsets")
            }
            var edges = [UInt32](); edges.reserveCapacity(edgeCount * 5)
            for _ in 0..<(edgeCount * 5) {
                edges.append(SZRGInt.readUInt32LE(raw, at: off))
                off += 4
            }
            try requireBytes(geomCount + 1, perEntry: 4, remaining: raw.count - off,
                             label: "geom offsets")
            var geomOffsets = [UInt32](); geomOffsets.reserveCapacity(geomCount + 1)
            for _ in 0...geomCount {
                geomOffsets.append(SZRGInt.readUInt32LE(raw, at: off))
                off += 4
            }
            try requireBytes(geomBytes, perEntry: 1, remaining: raw.count - off,
                             label: "geom blob")
            // Single bulk copy (memcpy path) instead of a byte-append loop.
            let geomBlob = [UInt8](raw[off ..< off + geomBytes])
            off += geomBytes

            let turns = try parseTurnTrailer(raw, at: off)
            var roots: [UInt64: [Int]] = [:]
            for (i, t) in turns.enumerated() {
                roots[rootKey(t.path[0], t.path[1]), default: []].append(i)
            }

            return SZRCCell(
                cellId: cellId,
                version: version,
                baseNode: version == 2 ? baseNode : 0,
                nodeCount: nodeCount,
                edgeCount: edgeCount,
                geomCount: geomCount,
                cellNodesGlobal: cellNodes,
                nodesScaled: coords,
                cellAdj: cellAdj,
                edges: edges,
                geomOffsets: geomOffsets,
                geomBlob: geomBlob,
                turns: turns,
                turnRoots: roots,
                // Each restriction is its own array (plus its root entry).
                byteCount: data.count + 64 + turns.count * 96
            )
        }
    }

    /// The optional SZTR trailer after the geometry blob (streetzim
    /// restrictions.pack): "SZTR", u32 version=1, u32 R, u32 P,
    /// u32 offsets[R+1], u8 flags[R] padded to 4, u32 pool[P]. No trailer
    /// (or another version, as Python's `unpack`) means no restrictions.
    /// Counts are checked against the bytes present before anything is
    /// allocated; offsets must be monotonic within the pool. Paths shorter
    /// than three nodes have no turn and are dropped, as are paths longer
    /// than `TurnRestriction.maxPathNodes` or with a node repeated back to
    /// back (never written by streetzim; they would make the search
    /// quadratic).
    internal static func parseTurnTrailer(_ raw: UnsafeRawBufferPointer, at start: Int) throws -> [TurnRestriction] {
        guard raw.count - start >= 16,
              compareMagic(UnsafeRawBufferPointer(rebasing: raw[start...]),
                           bytes: [0x53, 0x5A, 0x54, 0x52] /* "SZTR" */),
              SZRGInt.readUInt32LE(raw, at: start + 4) == 1 else { return [] }
        let r = Int(SZRGInt.readUInt32LE(raw, at: start + 8))
        let p = Int(SZRGInt.readUInt32LE(raw, at: start + 12))
        var off = start + 16
        try requireBytes(r + 1, perEntry: 4, remaining: raw.count - off, label: "SZTR offsets")
        var offsets = [Int](); offsets.reserveCapacity(r + 1)
        for _ in 0...r { offsets.append(Int(SZRGInt.readUInt32LE(raw, at: off))); off += 4 }
        let flagBytes = r + ((4 - r % 4) % 4)
        try requireBytes(flagBytes, perEntry: 1, remaining: raw.count - off, label: "SZTR flags")
        let flagsAt = off
        off += flagBytes
        try requireBytes(p, perEntry: 4, remaining: raw.count - off, label: "SZTR pool")
        guard offsets.first == 0, offsets.last.map({ $0 <= p }) == true,
              zip(offsets, offsets.dropFirst()).allSatisfy({ $0 <= $1 }) else {
            throw SZCIError.truncated("SZTR offsets not monotonic within the pool")
        }
        var out: [TurnRestriction] = []
        out.reserveCapacity(r)
        for i in 0..<r {
            let a = offsets[i], b = offsets[i + 1]
            guard b - a >= 3, b - a <= TurnRestriction.maxPathNodes else { continue }
            var path = [UInt32](); path.reserveCapacity(b - a)
            for k in a..<b { path.append(SZRGInt.readUInt32LE(raw, at: off + k * 4)) }
            // A node repeated back to back is no turn streetzim writes.
            guard zip(path, path.dropFirst()).allSatisfy({ $0 != $1 }) else { continue }
            out.append(TurnRestriction(flags: raw[flagsAt + i], path: path))
        }
        return out
    }
}


// MARK: - Shared low-level helpers

enum SZRGInt {
    @inline(__always)
    static func readUInt32LE(_ raw: UnsafeRawBufferPointer, at pos: Int) -> UInt32 {
        return UInt32(raw[pos])
            | (UInt32(raw[pos + 1]) << 8)
            | (UInt32(raw[pos + 2]) << 16)
            | (UInt32(raw[pos + 3]) << 24)
    }

    @inline(__always)
    static func readInt32LE(_ raw: UnsafeRawBufferPointer, at pos: Int) -> Int32 {
        return Int32(bitPattern: readUInt32LE(raw, at: pos))
    }

    @inline(__always)
    static func readVarintLE(_ raw: UnsafeRawBufferPointer, at pos: Int, end: Int) -> (UInt64, Int) {
        var shift: UInt64 = 0
        var result: UInt64 = 0
        var i = pos
        while i < end {
            let b = raw[i]
            i += 1
            result |= UInt64(b & 0x7F) << shift
            if (b & 0x80) == 0 { return (result, i) }
            shift += 7
            if shift >= 64 { return (result, i) }
        }
        return (result, i)
    }
}


@inline(__always)
private func compareMagic(_ raw: UnsafeRawBufferPointer, bytes: [UInt8]) -> Bool {
    for i in 0..<bytes.count {
        if raw[i] != bytes[i] { return false }
    }
    return true
}

@inline(__always)
private func zigzagDecode(_ n: UInt64) -> Int64 {
    Int64(bitPattern: n >> 1) ^ -(Int64(bitPattern: n & 1))
}

/// Floor division for Int64 — equivalent to Python's // operator. Swift's
/// built-in / rounds toward zero, which would place e.g. -122.001 in the
/// wrong cell for cell_of() calls.
@inline(__always)
private func floorDiv(_ a: Int64, _ b: Int64) -> Int64 {
    let q = a / b
    let r = a % b
    if (r != 0) && ((r < 0) != (b < 0)) {
        return q - 1
    }
    return q
}
