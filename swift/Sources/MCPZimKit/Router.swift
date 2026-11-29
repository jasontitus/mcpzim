// SPDX-License-Identifier: MIT
//
// Driving-time A* over streetzim routing graphs, at parity with streetzim's
// reference routers (streetzim docs/routing.md):
//
//   * Monolithic `graph.bin` (SZRG v2–v5): `aStar` — streetzim's
//     streetzim/routing/astar.py `find_route` (the viewer's main-thread
//     router): plain A*, no pop budget, no turn restrictions (a monolithic
//     graph carries none — streetzim ships them only in spatial cells).
//   * Spatial cells (SZCI v1/v2/v3 + SZRC v1/v2): `aStarSpatial` —
//     streetzim/routing/spatial_astar.py `find_route_spatial`: turn
//     restrictions (SZTR) and the 45 s U-turn penalty, sparse state; and
//     `routeSpatial` — the strategy chain of the viewer's routing-worker.js
//     `findRouteSpatialFiltered`.
//
// Edges a car may use (streetzim `isNoMotor()` / modes.py `edge_cost`): a
// non-zero speed (0 marks a walk/bike record against a one-way) and neither
// class_access bit 9 nor a class ordinal 16..20 (path, footway, cycleway,
// pedestrian, steps). Cost = metres / (km/h / 3.6). Speeds are capped at
// `maxRouteSpeedKmh` (streetzim's builder never writes more than 100 km/h,
// so the cap changes nothing on its graphs).

import Foundation

public struct RoadSegment: Equatable, Sendable {
    public let name: String
    public let distanceMeters: Double
    public let durationSeconds: Double
}

public struct Route: Sendable {
    public let origin: (lat: Double, lon: Double)
    public let destination: (lat: Double, lon: Double)
    public let originNode: Int
    public let destinationNode: Int
    public let distanceMeters: Double
    public let durationSeconds: Double
    public let roads: [RoadSegment]
    public let polyline: [(lat: Double, lon: Double)]
    /// Graph nodes along the route, origin first (graph numbering: source
    /// order on a monolithic graph, cell-major on SZCI v3).
    public var nodeSequence: [Int] = []

    public var distanceKilometers: Double { distanceMeters / 1000 }
    public var durationMinutes: Double { durationSeconds / 60 }

    public var turnByTurn: [String] {
        roads.map { r in
            let name = r.name.isEmpty ? "(unnamed road)" : r.name
            return String(format: "%@ for %.2f km (~%.1f min)",
                          name,
                          r.distanceMeters / 1000,
                          r.durationSeconds / 60)
        }
    }
}

/// Fastest speed a route assumes on any edge. Real motorway limits top out
/// around 130–140 km/h; anything above is a tagging error.
let maxRouteSpeedKmh = 140.0

/// Edge speed as routed, for an edge with a non-zero speed byte: at most
/// `maxRouteSpeedKmh`. (Speed 0 is not a slow road but a record cars never
/// use; callers skip those before costing.)
@inline(__always) func routeSpeedKmh(_ raw: UInt8) -> Double {
    min(maxRouteSpeedKmh, max(1.0, Double(raw)))
}

/// Seconds to drive `meters` at `speed` km/h, in streetzim's operation
/// order (`dist_m / (speed / 3.6)`) so sums match its routers bit for bit.
@inline(__always) func driveSeconds(_ meters: Double, _ speed: UInt8) -> Double {
    meters / (routeSpeedKmh(speed) / 3.6)
}

/// class_access bit 11: the geometry is stored for the other direction.
let geomReversedBit: UInt32 = 0x800

// MARK: - Monolithic A*

/// Driving-time A* search on a monolithic graph.
///
/// - Edge cost (seconds) = `distance_m / (speed_kmh / 3.6)`, drivable edges
///   only (see the file header).
/// - Admissible heuristic: haversine / the graph's fastest drivable edge
///   (≤ 100 km/h on streetzim graphs; streetzim's fixed 100 km/h is the same
///   bound or looser). Same optimum as streetzim's `find_route`.
/// - Node-indexed arrays, not dictionaries: memory is proportional to the
///   graph, allocated per search, with no per-node hashing.
public func aStar(graph: SZRGGraph, origin: Int, goal: Int) -> Route? {
    guard !Task.isCancelled, origin >= 0, goal >= 0,
          origin < graph.numNodes, goal < graph.numNodes else { return nil }
    if origin == goal {
        var r = Route(
            origin: (graph.lat[origin], graph.lon[origin]),
            destination: (graph.lat[goal], graph.lon[goal]),
            originNode: origin,
            destinationNode: goal,
            distanceMeters: 0,
            durationSeconds: 0,
            roads: [],
            polyline: [(graph.lat[origin], graph.lon[origin])]
        )
        r.nodeSequence = [origin]
        return r
    }

    let goalLat = graph.lat[goal]
    let goalLon = graph.lon[goal]
    // Tighter ceiling on slow (city) graphs = stronger h = fewer pops;
    // admissible because no drivable edge is faster than the ceiling.
    let speedCeilingMps = min(maxRouteSpeedKmh, max(1.0, graph.maxDrivableSpeedKmh)) / 3.6

    func heuristic(_ node: Int) -> Double {
        haversineMeters(graph.lat[node], graph.lon[node], goalLat, goalLon) / speedCeilingMps
    }

    let n = graph.numNodes
    var gScore = [Double](repeating: .infinity, count: n)
    var cameFromPrev = [Int32](repeating: -1, count: n)
    var cameFromEdge = [Int32](repeating: -1, count: n)
    gScore[origin] = 0
    var open = MinHeap<QueueItem>()
    var counter = 0
    open.push(QueueItem(f: heuristic(origin), g: 0, tiebreaker: counter, node: origin))
    counter += 1

    while let current = open.pop() {
        if Task.isCancelled { return nil }
        if current.node == goal {
            return reconstructRoute(
                graph: graph, origin: origin, goal: goal,
                cameFromPrev: cameFromPrev, cameFromEdge: cameFromEdge,
                totalSeconds: gScore[goal]
            )
        }
        let curG = gScore[current.node]
        // Guard against stale entries left in the heap after a better path was found.
        if current.g > curG { continue }

        let start = Int(graph.adjOffsets[current.node])
        let end = Int(graph.adjOffsets[current.node + 1])
        // adjOffsets/edgeTargets come straight from the untrusted graph.bin;
        // clamp the CSR edge window and skip targets past the node arrays so a
        // crafted graph can't drive an out-of-bounds read (DS4 medium).
        guard start >= 0, start <= end, end <= graph.numEdges else { continue }
        for e in start..<end {
            let target = Int(graph.edgeTargets[e])
            if target >= graph.numNodes { continue }
            guard graph.isDrivable(e) else { continue }
            let tentative = curG + driveSeconds(graph.edgeDistMeters[e], graph.edgeSpeedKmh[e])
            if tentative < gScore[target] {
                gScore[target] = tentative
                cameFromPrev[target] = Int32(current.node)
                cameFromEdge[target] = Int32(e)
                open.push(QueueItem(f: tentative + heuristic(target), g: tentative, tiebreaker: counter, node: target))
                counter += 1
            }
        }
    }
    return nil
}

private func reconstructRoute(
    graph: SZRGGraph,
    origin: Int,
    goal: Int,
    cameFromPrev: [Int32],
    cameFromEdge: [Int32],
    totalSeconds: Double
) -> Route {
    var reversed: [(prev: Int, edge: Int, this: Int)] = []
    var node = goal
    while node != origin {
        let prev = Int(cameFromPrev[node])
        let edge = Int(cameFromEdge[node])
        guard prev >= 0, edge >= 0 else { break }
        reversed.append((prev: prev, edge: edge, this: node))
        node = prev
    }
    // streetzim sums the distance goal → origin.
    var totalMeters = 0.0
    for step in reversed { totalMeters += graph.edgeDistMeters[step.edge] }
    reversed.reverse()

    var polyline: [(lat: Double, lon: Double)] = [(graph.lat[origin], graph.lon[origin])]
    var roads: [RoadSegment] = []
    var nodes = [origin]

    for step in reversed {
        let dist = graph.edgeDistMeters[step.edge]
        let seconds = driveSeconds(dist, graph.edgeSpeedKmh[step.edge])
        nodes.append(step.this)

        // A geometry holds the edge's interior points, stored in its own
        // direction unless class_access bit 11 says otherwise (streetzim
        // docs/formats.md); the endpoints are the edge's two nodes.
        let geomIdx = graph.edgeGeomIdx[step.edge]
        if geomIdx >= 0 && Int(geomIdx) < graph.geoms.count {
            let pts = graph.geoms[Int(geomIdx)]
            if UInt32(graph.classAccess(step.edge)) & geomReversedBit != 0 {
                polyline.append(contentsOf: pts.reversed())
            } else {
                polyline.append(contentsOf: pts)
            }
        }
        polyline.append((graph.lat[step.this], graph.lon[step.this]))

        let name = graph.name(graph.edgeNameIdx[step.edge])
        if var last = roads.last, last.name == name {
            roads.removeLast()
            last = RoadSegment(
                name: last.name,
                distanceMeters: last.distanceMeters + dist,
                durationSeconds: last.durationSeconds + seconds
            )
            roads.append(last)
        } else {
            roads.append(RoadSegment(name: name, distanceMeters: dist, durationSeconds: seconds))
        }
    }

    var route = Route(
        origin: (graph.lat[origin], graph.lon[origin]),
        destination: (graph.lat[goal], graph.lon[goal]),
        originNode: origin,
        destinationNode: goal,
        distanceMeters: totalMeters,
        durationSeconds: totalSeconds,
        roads: roads,
        polyline: polyline
    )
    route.nodeSequence = nodes
    return route
}

// MARK: - Spatial (SZCI/SZRC) A*

/// streetzim's heuristic speed: SPEED's fastest class (motorway, 100 km/h)
/// in streetzim/routing/build.py — admissible on every graph it builds.
let spatialHeuristicMps = 100.0 / 3.6
/// U-turn (u → v → u) penalty by car when v has another way on
/// (restrictions.U_TURN_PENALTY_S["drive"]). It steers the search and is
/// not part of the reported time.
let uTurnPenaltySeconds = 45.0
/// A second arrival is kept only within this many steps of a restriction
/// state (spatial_astar TAINT_HOPS).
let taintHops: UInt8 = 16

/// streetzim's `haversine_m` (streetzim/routing/astar.py) in its exact
/// operation order, so heuristic values — and therefore pop order — match
/// the reference router.
@inline(__always)
func pyHaversineM(_ lat1: Double, _ lon1: Double, _ lat2: Double, _ lon2: Double) -> Double {
    let rad = Double.pi / 180
    let dlat = (lat2 - lat1) * rad
    let dlon = (lon2 - lon1) * rad
    let s1 = sin(dlat / 2), s2 = sin(dlon / 2)
    let a = s1 * s1 + cos(lat1 * rad) * cos(lat2 * rad) * (s2 * s2)
    return 6_371_000.0 * 2.0 * atan2(a.squareRoot(), (1 - a).squareRoot())
}

/// The same distance as spatial_astar's inlined loop computes it (a
/// different association of the cos·cos·sin² product).
@inline(__always)
func pyHaversineInlineM(_ tLat: Double, _ tLon: Double, _ endLat: Double, _ endLon: Double,
                        cosEndLat: Double) -> Double {
    let rad = Double.pi / 180
    let shd = sin((endLat - tLat) * rad * 0.5)
    let shdlon = sin((endLon - tLon) * rad * 0.5)
    let a = shd * shd + cos(tLat * rad) * cosEndLat * shdlon * shdlon
    return (6_371_000.0 * 2.0) * atan2(a.squareRoot(), (1 - a).squareRoot())
}

/// Nearest graph node to (lat, lon) — linear scan over the SZCI v1/v2 node
/// table, no drivability rules. Kept for callers that hold only an index;
/// routing snaps with `nearestNodeSpatial(graph:lat:lon:mode:)`, which
/// applies streetzim's rules and also reads SZCI v3 (where this returns -1:
/// there is no node table).
public func nearestNodeSpatial(index: SZCIIndex, lat: Double, lon: Double) -> Int {
    // lat/lon arrive from LLM-controlled MCP args; the Int32 conversion traps
    // beyond ~±214.7°, so reject out-of-range coords up front (the caller
    // already treats -1 as "no node" → noRoute) (DS4 medium).
    guard let latE7 = Int32(exactly: (lat * 1e7).rounded()),
          let lonE7 = Int32(exactly: (lon * 1e7).rounded()) else { return -1 }
    let nodes = index.nodesScaled
    var best = -1
    var bestDist = Double.infinity
    var i = 0
    let n = nodes.count
    let cosLat = cos(lat * .pi / 180)
    while i + 1 < n {
        // Int64: an Int32 diff traps on antimeridian-spanning data (>214.7°).
        let dlat = Double(Int64(nodes[i]) - Int64(latE7))
        var dlonRaw = abs(Double(Int64(nodes[i + 1]) - Int64(lonE7)))
        if dlonRaw > 1.8e9 { dlonRaw = 3.6e9 - dlonRaw }   // shorter way round
        let dlon = dlonRaw * cosLat
        let d = dlat * dlat + dlon * dlon
        if d < bestDist { bestDist = d; best = i / 2 }
        i += 2
    }
    return best
}

/// Per-search view of the graph's cells: a few recently used cells kept
/// locally so the hot loop skips the actor hop; everything else goes to the
/// graph's own (byte-budgeted) cache.
final class SpatialCellCursor {
    let graph: SpatialGraph
    let index: SZCIIndex
    private var recent: [(cid: Int, cell: SZRCCell)] = []
    private let keep = 8
    private(set) var failed = false

    init(graph: SpatialGraph, index: SZCIIndex) {
        self.graph = graph
        self.index = index
    }

    func cell(_ cid: Int) async -> SZRCCell? {
        if let i = recent.lastIndex(where: { $0.cid == cid }) {
            if i != recent.count - 1 { recent.append(recent.remove(at: i)) }
            return recent[recent.count - 1].cell
        }
        do {
            guard let c = try await graph.cell(id: cid) else { return nil }
            recent.append((cid, c))
            if recent.count > keep { recent.removeFirst() }
            return c
        } catch {
            failed = true
            return nil
        }
    }

    func cellOf(_ node: Int) async -> (cid: Int, cell: SZRCCell)? {
        guard let cid = index.cellForNode(node), let c = await cell(cid) else { return nil }
        return (cid, c)
    }

    func coordE7(_ node: Int) async -> (lat: Int32, lon: Int32)? {
        if !index.hasCellCoordinates { return index.tableCoordE7(node) }
        guard let (_, c) = await cellOf(node) else { return nil }
        return c.coordE7(local: node - c.baseNode)
    }

    func coordDeg(_ node: Int) async -> (lat: Double, lon: Double)? {
        guard let c = await coordE7(node) else { return nil }
        return (Double(c.lat) / 1e7, Double(c.lon) / 1e7)
    }
}

/// Open-addressing hash from search-state id to typed-array columns (the
/// worker's `NodeTable`): ~21 B per slot, power-of-two capacity at ≤ 50 %
/// load. Memory follows the states a search touches, not the graph.
struct SpatialStateTable {
    private static let empty = Int32.min
    private(set) var keys: [Int32]
    var g: [Double]
    var prev: [Int32]
    var prevEi: [Int32]
    var closed: [Bool]
    private(set) var count = 0
    private var mask: Int

    init(capacity: Int = 1 << 12) {
        var cap = 16
        while cap < capacity { cap <<= 1 }
        keys = [Int32](repeating: Self.empty, count: cap)
        g = [Double](repeating: .infinity, count: cap)
        prev = [Int32](repeating: -1, count: cap)
        prevEi = [Int32](repeating: -1, count: cap)
        closed = [Bool](repeating: false, count: cap)
        mask = cap - 1
    }

    @inline(__always) private func slot0(_ k: Int32) -> Int {
        var x = UInt32(bitPattern: k) &* 0x9E37_79B1
        x ^= x >> 15
        return Int(x) & mask
    }

    func find(_ k: Int32) -> Int {
        var i = slot0(k)
        while true {
            let v = keys[i]
            if v == k { return i }
            if v == Self.empty { return -1 }
            i = (i + 1) & mask
        }
    }

    /// Slot for `k`, inserting it (g = ∞, no predecessor) when absent.
    mutating func slot(_ k: Int32) -> Int {
        let f = find(k)
        if f >= 0 { return f }
        if (count + 1) * 2 > keys.count { grow() }
        var i = slot0(k)
        while keys[i] != Self.empty { i = (i + 1) & mask }
        keys[i] = k
        count += 1
        return i
    }

    private mutating func grow() {
        let old = (keys, g, prev, prevEi, closed)
        let cap = keys.count * 2
        keys = [Int32](repeating: Self.empty, count: cap)
        g = [Double](repeating: .infinity, count: cap)
        prev = [Int32](repeating: -1, count: cap)
        prevEi = [Int32](repeating: -1, count: cap)
        closed = [Bool](repeating: false, count: cap)
        mask = cap - 1
        for j in 0..<old.0.count where old.0[j] != Self.empty {
            var i = slot0(old.0[j])
            while keys[i] != Self.empty { i = (i + 1) & mask }
            keys[i] = old.0[j]; g[i] = old.1[j]; prev[i] = old.2[j]
            prevEi[i] = old.3[j]; closed[i] = old.4[j]
        }
    }
}

/// One restriction path a route is part-way along: (cell holding it,
/// record index, position of the current node in the path).
struct TurnMatch: Hashable, Comparable {
    let cid: Int32
    let ri: Int32
    let pos: Int32
    static func < (a: TurnMatch, b: TurnMatch) -> Bool {
        (a.cid, a.ri, a.pos) < (b.cid, b.ri, b.pos)
    }
}

private struct VirtualKey: Hashable {
    let node: Int32
    let matches: [TurnMatch]
}

private struct SpatialQueueItem: Comparable {
    let f: Double
    let seq: Int
    let sid: Int32
    static func < (a: SpatialQueueItem, b: SpatialQueueItem) -> Bool {
        a.f != b.f ? a.f < b.f : a.seq < b.seq
    }
}

enum SpatialSearchOutcome {
    case found(Route)
    /// The open set ran dry: no route exists (for this edge set).
    case unreachable
    /// The pop budget ran out first.
    case bailed
    case cancelled
}

/// One A* pass over a spatial graph: streetzim's `find_route_spatial`
/// (streetzim/routing/spatial_astar.py) for cars, with a heuristic weight
/// and a pop budget as the worker's `findRouteSpatialAStar`.
///
/// Search states (encoded in an Int32): plain = node id; virtual = numNodes
/// + k, a node plus the restriction paths the route is part-way along;
/// alt = altBase + node, a node's second-best arrival from another
/// neighbour (so the U-turn penalty, which depends on where a node was
/// reached from, stays exact near restrictions). At a path's last via node
/// a NO record bans its last step and an ONLY record allows only that step
/// (when a car may take it at all). The rules — including which arrivals
/// count as "the neighbour came from" — follow the Python reference line
/// by line; see the comments there.
func spatialSearch(
    cursor: SpatialCellCursor, origin: Int, goal: Int,
    greedyWeight: Double, popLimit: Int, turnRestrictions: Bool = true
) async -> SpatialSearchOutcome {
    let index = cursor.index
    let numNodes = index.numNodes
    let altBase: Int32 = 0x4000_0000
    guard origin >= 0, goal >= 0, origin < numNodes, goal < numNodes,
          numNodes < Int(altBase) else { return .unreachable }
    if Task.isCancelled { return .cancelled }
    guard let goalE7 = await cursor.coordE7(goal), let originE7 = await cursor.coordE7(origin) else {
        return .unreachable
    }
    let endLat = Double(goalE7.lat) / 1e7, endLon = Double(goalE7.lon) / 1e7
    let cosEndLat = cos(endLat * (Double.pi / 180))
    let uturn = turnRestrictions ? uTurnPenaltySeconds : 0
    let mbit: UInt8 = turnRestrictions ? TurnRestriction.carBit : 0

    if origin == goal {
        let c = (Double(originE7.lat) / 1e7, Double(originE7.lon) / 1e7)
        var r = Route(origin: c, destination: c, originNode: origin,
                      destinationNode: goal, distanceMeters: 0, durationSeconds: 0,
                      roads: [], polyline: [c])
        r.nodeSequence = [origin]
        return .found(r)
    }

    let N = Int32(numNodes)
    var table = SpatialStateTable()
    var heap = MinHeap<SpatialQueueItem>()
    var seq = 0
    var vNode: [Int32] = []
    var vMatch: [[TurnMatch]] = []
    var vKey: [VirtualKey: Int32] = [:]
    var penOf: [Int32: Double] = [:]
    var taintOf: [Int32: UInt8] = [:]

    @inline(__always) func isAlt(_ s: Int32) -> Bool { s >= altBase }
    @inline(__always) func isVirtual(_ s: Int32) -> Bool { s >= N && s < altBase }
    /// spatial_astar `node_of` (-1 for "none").
    @inline(__always) func nodeOf(_ s: Int32) -> Int32 {
        if s < 0 { return -1 }
        if s >= altBase { return s - altBase }
        return s < N ? s : vNode[Int(s - N)]
    }
    /// The reference's `x >= 0 ? node_of(x) : -1` on a predecessor: alt
    /// states are negative ids there, so an alt predecessor reads as none.
    @inline(__always) func backNode(_ s: Int32) -> Int32 {
        (s < 0 || isAlt(s)) ? -1 : nodeOf(s)
    }
    func gOf(_ s: Int32) -> Double {
        let i = table.find(s)
        return i < 0 ? .infinity : table.g[i]
    }
    func prevOf(_ s: Int32) -> Int32 {
        let i = table.find(s)
        return i < 0 ? -1 : table.prev[i]
    }
    func isClosed(_ s: Int32) -> Bool {
        let i = table.find(s)
        return i >= 0 && table.closed[i]
    }
    /// `main_back(node)`: the neighbour the node's plain state came from.
    func mainBack(_ node: Int32) -> Int32 { backNode(prevOf(node)) }
    func tainted(_ s: Int32) -> Bool { s >= 0 && (isVirtual(s) || taintOf[s] != nil) }
    func setTaint(_ s: Int32, from: Int32) {
        var t: UInt8 = 0
        if isVirtual(from) { t = 1 } else if let f = taintOf[from] { t = f + 1 }
        if t > 0 && t < taintHops { taintOf[s] = t } else if !taintOf.isEmpty { taintOf[s] = nil }
    }
    func setPen(_ s: Int32, _ p: Double) {
        if p != 0 { penOf[s] = p } else if !penOf.isEmpty { penOf[s] = nil }
    }
    func h(_ lat: Double, _ lon: Double) -> Double {
        pyHaversineInlineM(lat, lon, endLat, endLon, cosEndLat: cosEndLat)
            / spatialHeuristicMps * greedyWeight
    }
    func hAlt(_ node: Int) async -> Double {
        guard let c = await cursor.coordDeg(node) else { return .infinity }
        return pyHaversineM(c.lat, c.lon, endLat, endLon) / spatialHeuristicMps * greedyWeight
    }

    let s0 = table.slot(Int32(origin))
    table.g[s0] = 0
    let oLat = Double(originE7.lat) / 1e7, oLon = Double(originE7.lon) / 1e7
    heap.push(SpatialQueueItem(f: pyHaversineM(oLat, oLon, endLat, endLon) / spatialHeuristicMps * greedyWeight,
                               seq: seq, sid: Int32(origin)))
    seq += 1

    struct Usable {
        let target: Int32
        let cost: Double
        let ei: Int32
    }

    var pops = 0
    var goalSid: Int32 = -1
    while let item = heap.pop() {
        pops += 1
        if pops > popLimit { return .bailed }
        if pops & 1023 == 0, Task.isCancelled { return .cancelled }
        let curSid = item.sid
        let current = nodeOf(curSid)
        if Int(current) == goal { goalSid = curSid; break }
        let cs = table.find(curSid)
        guard cs >= 0, !table.closed[cs] else { continue }
        var altTo: Int32 = -1
        var match: [TurnMatch] = []
        if isAlt(curSid) {
            altTo = mainBack(current)
            if altTo < 0 || nodeOf(table.prev[cs]) == altTo { continue }
        } else if isVirtual(curSid) {
            // A closed plain state here dominates this virtual one when it
            // came the same way (its moves are a superset, its g no larger).
            if isClosed(current) && mainBack(current) == nodeOf(table.prev[cs]) { continue }
            match = vMatch[Int(curSid - N)]
        }
        table.closed[cs] = true
        let curG = table.g[cs]

        guard let (cid, cell) = await cursor.cellOf(Int(current)),
              let local = cell.localIdx(for: UInt32(current)) else {
            if cursor.failed { return .unreachable }
            continue
        }

        // Restrictions in force here.
        var bans: [Int32]? = nil
        var only: [Int32]? = nil
        var cont: [Int32: [TurnMatch]] = [:]
        for m in match {
            guard let mc = await cursor.cell(Int(m.cid)), Int(m.ri) < mc.turns.count else { continue }
            let rec = mc.turns[Int(m.ri)]
            let path = rec.path
            if Int(m.pos) == path.count - 2 {
                let last = Int32(truncatingIfNeeded: path[path.count - 1])
                if rec.isOnly {
                    only = only == nil ? [last] : only!.filter { $0 == last }
                } else {
                    bans = (bans ?? []) + [last]
                }
            } else {
                let nx = Int32(truncatingIfNeeded: path[Int(m.pos) + 1])
                cont[nx, default: []].append(TurnMatch(cid: m.cid, ri: m.ri, pos: m.pos + 1))
            }
        }

        let eStart = Int(cell.cellAdj[local]), eEnd = Int(cell.cellAdj[local + 1])
        var usable: [Usable] = []
        usable.reserveCapacity(eEnd - eStart)
        for ei in eStart..<eEnd {
            let b = ei * 5
            let target = cell.edges[b]
            guard target < UInt32(numNodes) else { continue }
            let sd = cell.edges[b + 1]
            guard isDrivableEdge(speedDist: sd, classAccess: cell.edges[b + 4]) else { continue }
            let cost = driveSeconds(Double(sd & 0x00FF_FFFF) / 10.0, UInt8(sd >> 24))
            usable.append(Usable(target: Int32(target), cost: cost, ei: Int32(ei)))
        }
        if let o = only, !usable.contains(where: { o.contains($0.target) }) {
            only = nil     // the allowed turn is closed to cars
        }
        let back = backNode(table.prev[cs])
        let curTainted = uturn > 0 && tainted(curSid)
        let otherExit = uturn > 0 && usable.contains { $0.target != back }

        for u in usable {
            let target = u.target
            if altTo >= 0 && target != altTo { continue }
            if let b = bans, b.contains(target) { continue }
            if let o = only, !o.contains(target) { continue }
            let penalty = (target == back && otherExit) ? uturn : 0
            // The state reached: plain, or virtual if a restriction path
            // continues or starts on this step.
            var m2 = cont[target] ?? []
            if mbit != 0 {
                let tcell: SZRCCell?
                let tcid: Int
                if index.hasCellCoordinates, Int(target) - cell.baseNode >= 0,
                   Int(target) - cell.baseNode < cell.nodeCount {
                    tcell = cell; tcid = cid
                } else if let (c2, cc) = await cursor.cellOf(Int(target)) {
                    tcell = cc; tcid = c2
                } else { tcell = nil; tcid = -1 }
                if let tc = tcell, !tc.turns.isEmpty,
                   let roots = tc.turnRoots[SZRCCell.rootKey(UInt32(current), UInt32(target))] {
                    for ri in roots where tc.turns[ri].flags & mbit != 0 {
                        m2.append(TurnMatch(cid: Int32(tcid), ri: Int32(ri), pos: 1))
                    }
                }
            }
            var tSid: Int32
            if !m2.isEmpty {
                if isClosed(target) && mainBack(target) == current { continue }
                let key = VirtualKey(node: target, matches: m2.sorted())
                if let v = vKey[key] {
                    tSid = v
                } else {
                    guard Int(N) + vNode.count < Int(altBase) else { return .bailed }
                    tSid = N + Int32(vNode.count)
                    vKey[key] = tSid
                    vNode.append(target)
                    vMatch.append(key.matches)
                }
                if isClosed(tSid) { continue }
            } else {
                tSid = target
                let newG = curG + u.cost + penalty
                let tPrev = prevOf(target)
                if uturn > 0 && (curTainted || tainted(tPrev)) {
                    let mb = backNode(tPrev)
                    let tg = gOf(target)
                    let altSid = altBase + target
                    if !isClosed(target) && newG < tg {
                        // The arrival being replaced may become the alt.
                        if tg < .infinity && mb != current && !isClosed(altSid) {
                            let ts = table.find(target)
                            let pPrev = table.prev[ts], pEi = table.prevEi[ts]
                            let pPen = penOf[target] ?? 0
                            let a = table.slot(altSid)
                            table.g[a] = tg; table.prev[a] = pPrev; table.prevEi[a] = pEi
                            setTaint(altSid, from: pPrev)
                            setPen(altSid, pPen)
                            heap.push(SpatialQueueItem(f: tg + (await hAlt(Int(target))), seq: seq, sid: altSid))
                            seq += 1
                        }
                    } else if current != mb && newG < tg + uturn {
                        let old = prevOf(altSid)
                        if !isClosed(altSid) && (newG < gOf(altSid) || (backNode(old) >= 0 && nodeOf(old) == mb)) {
                            let a = table.slot(altSid)
                            table.g[a] = newG; table.prev[a] = curSid; table.prevEi[a] = u.ei
                            setTaint(altSid, from: curSid)
                            setPen(altSid, penalty)
                            heap.push(SpatialQueueItem(f: newG + (await hAlt(Int(target))), seq: seq, sid: altSid))
                            seq += 1
                        }
                        continue
                    }
                }
                if isClosed(target) { continue }
            }
            let newG = curG + u.cost + penalty
            if newG < gOf(tSid) {
                let ts = table.slot(tSid)
                table.g[ts] = newG
                table.prev[ts] = curSid
                table.prevEi[ts] = u.ei
                if uturn > 0 { setTaint(tSid, from: curSid) }
                setPen(tSid, penalty)
                let tc: (lat: Int32, lon: Int32)?
                if index.hasCellCoordinates, Int(target) - cell.baseNode >= 0,
                   Int(target) - cell.baseNode < cell.nodeCount {
                    tc = cell.coordE7(local: Int(target) - cell.baseNode)
                } else {
                    tc = await cursor.coordE7(Int(target))
                }
                guard let tcoord = tc else { continue }
                heap.push(SpatialQueueItem(
                    f: newG + h(Double(tcoord.lat) / 1e7, Double(tcoord.lon) / 1e7),
                    seq: seq, sid: tSid))
                seq += 1
            }
        }
    }
    guard goalSid >= 0 else { return Task.isCancelled ? .cancelled : .unreachable }

    // Reconstruct goal → origin.
    struct Step { let source: Int; let cid: Int; let ei: Int; let to: Int }
    var steps: [Step] = []
    var sid = goalSid
    var penalties = 0.0
    var totalMeters = 0.0
    var guardSteps = 0
    while sid != Int32(origin) {
        guardSteps += 1
        let slot = table.find(sid)
        guard slot >= 0, guardSteps <= table.count + 1 else { return .unreachable }
        let p = table.prev[slot], ei = Int(table.prevEi[slot])
        guard p >= 0, ei >= 0 else { return .unreachable }
        penalties += penOf[sid] ?? 0
        let source = Int(nodeOf(p))
        guard let (scid, scell) = await cursor.cellOf(source), ei < scell.edgeCount else { return .unreachable }
        totalMeters += Double(scell.edges[ei * 5 + 1] & 0x00FF_FFFF) / 10.0
        steps.append(Step(source: source, cid: scid, ei: ei, to: Int(nodeOf(sid))))
        sid = p
    }
    steps.reverse()

    guard let oc = await cursor.coordDeg(origin), let gc = await cursor.coordDeg(goal) else {
        return .unreachable
    }
    var polyline: [(lat: Double, lon: Double)] = [oc]
    var roads: [RoadSegment] = []
    var nodes = [origin]
    for st in steps {
        guard let scell = await cursor.cell(st.cid) else { return .unreachable }
        let b = st.ei * 5
        let sd = scell.edges[b + 1], geomLocal = scell.edges[b + 2]
        let nameIdx = scell.edges[b + 3], ca = scell.edges[b + 4]
        let dist = Double(sd & 0x00FF_FFFF) / 10.0
        let seconds = driveSeconds(dist, UInt8(sd >> 24))
        nodes.append(st.to)
        if geomLocal != 0xFFFF_FFFF, let pts = try? scell.decodeGeom(localIdx: Int(geomLocal)) {
            polyline.append(contentsOf: ca & geomReversedBit != 0 ? pts.reversed() : pts)
        }
        if let to = await cursor.coordDeg(st.to) { polyline.append(to) }
        let name = index.name(nameIdx)
        if var last = roads.last, last.name == name {
            roads.removeLast()
            last = RoadSegment(name: last.name,
                               distanceMeters: last.distanceMeters + dist,
                               durationSeconds: last.durationSeconds + seconds)
            roads.append(last)
        } else {
            roads.append(RoadSegment(name: name, distanceMeters: dist, durationSeconds: seconds))
        }
    }
    var route = Route(origin: oc, destination: gc,
                      originNode: origin, destinationNode: goal,
                      distanceMeters: totalMeters,
                      durationSeconds: gOf(goalSid) - penalties,
                      roads: roads, polyline: polyline)
    route.nodeSequence = nodes
    return .found(route)
}

/// One A* pass (see `spatialSearch`): nil when it bails on `popLimit`, is
/// cancelled, or no route exists.
func aStarSpatial(
    graph: SpatialGraph, index: SZCIIndex,
    origin: Int, goal: Int,
    greedyWeight: Double, popLimit: Int,
    turnRestrictions: Bool = true
) async -> Route? {
    let cursor = SpatialCellCursor(graph: graph, index: index)
    if case .found(let r) = await spatialSearch(
        cursor: cursor, origin: origin, goal: goal, greedyWeight: greedyWeight,
        popLimit: popLimit, turnRestrictions: turnRestrictions) {
        return r
    }
    return nil
}

/// Pop budgets of the strategy chain (routing-worker.js
/// POP_LIMIT_FULL_*). Tests shrink them as the worker's options.popLimits.
public struct SpatialRouteBudgets: Sendable {
    public var optimal = 500_000
    public var weighted = 400_000
    public var greedy = 500_000
    public static let worker = SpatialRouteBudgets()
}

/// A pass the chain ran, labelled as the worker labels it.
struct SpatialPhase: Equatable {
    let label: String
    let bailed: Bool
}

/// The worker's `findRouteSpatialFiltered` (full graph, cars):
///
///   1. admissible A* (heuristic ÷ 100 km/h, weight 1), only for crow-fly
///      ≤ 200 km, 500k pops — the guaranteed fastest route;
///   2. if a pass bailed (or 1 was skipped): `destComponentClosed` — a
///      destination in a pocket no drivable edge enters ends the chain with
///      "no route" instead of two more full budgets;
///   3. weighted A* ×1.25, 400k pops, skipped above 800 km crow-fly;
///   4. greedy A* ×1.875, 500k pops.
///
/// A pass that exhausts its open set proves the destination unreachable and
/// ends the chain. The worker's last resort — the two-pass highway-tier
/// router, reached only after every pass above bailed — is not ported.
func routeSpatialChain(graph: SpatialGraph, index: SZCIIndex,
                       origin: Int, goal: Int,
                       budgets: SpatialRouteBudgets = .worker) async -> (Route?, [SpatialPhase]) {
    var phases: [SpatialPhase] = []
    guard !Task.isCancelled else { return (nil, phases) }
    let cursor = SpatialCellCursor(graph: graph, index: index)
    guard let o = await cursor.coordDeg(origin), let g = await cursor.coordDeg(goal) else {
        return (nil, phases)
    }
    let crowKm = haversineMeters(o.lat, o.lon, g.lat, g.lon) / 1000
    let skipOptimal = crowKm > 200
    let skipWeighted = crowKm > 800

    func run(_ weight: Double, _ limit: Int, _ label: String) async -> (Route?, stop: Bool) {
        let out = await spatialSearch(cursor: cursor, origin: origin, goal: goal,
                                      greedyWeight: weight, popLimit: limit)
        switch out {
        case .found(let r):
            phases.append(SpatialPhase(label: label, bailed: false)); return (r, true)
        case .unreachable:
            phases.append(SpatialPhase(label: label, bailed: false)); return (nil, true)
        case .bailed:
            phases.append(SpatialPhase(label: label, bailed: true)); return (nil, false)
        case .cancelled:
            return (nil, true)
        }
    }

    if !skipOptimal {
        let (r, stop) = await run(1.0, budgets.optimal, "A* full optimal")
        if stop { return (r, phases) }
    }
    if await destComponentClosed(cursor: cursor, origin: origin, goal: goal) {
        return (nil, phases)
    }
    if !skipWeighted {
        let (r, stop) = await run(1.25, budgets.weighted, "A* full greedy×1.25")
        if stop { return (r, phases) }
    }
    let (r, _) = await run(1.875, budgets.greedy, "A* full greedy×1.875")
    return (r, phases)
}

/// The strategy chain (`routeSpatialChain`); nil when there is no route or
/// every pass ran out of budget.
func routeSpatial(graph: SpatialGraph, index: SZCIIndex,
                  origin: Int, goal: Int) async -> Route? {
    await routeSpatialChain(graph: graph, index: index, origin: origin, goal: goal).0
}

/// streetzim DEST_COMPONENT_LIMIT.
let destComponentLimit = 20_000

/// The worker's `destComponentClosed`: is the destination in a pocket no
/// search can enter? A bounded forward BFS from it over drivable edges; if
/// that exhausts below `destComponentLimit` nodes without touching the
/// origin, the cells the pocket touches (and their neighbours) are scanned
/// for a drivable edge entering it from outside. Only a pocket with no
/// entrance (a ferry-only island, a road cut at the extract boundary) is
/// closed; a one-way sink has an entrance and routes normally.
func destComponentClosed(cursor: SpatialCellCursor, origin: Int, goal: Int) async -> Bool {
    let index = cursor.index
    var seen: Set<Int> = [goal]
    var queue = [goal]
    var head = 0
    var cids = Set<Int>()
    while head < queue.count {
        if seen.count >= destComponentLimit || Task.isCancelled { return false }
        let cur = queue[head]; head += 1
        if cur == origin { return false }
        guard let (cid, cell) = await cursor.cellOf(cur) else { continue }
        cids.insert(cid)
        guard let local = cell.localIdx(for: UInt32(cur)) else { continue }
        for ei in Int(cell.cellAdj[local])..<Int(cell.cellAdj[local + 1]) {
            let b = ei * 5
            guard isDrivableEdge(speedDist: cell.edges[b + 1], classAccess: cell.edges[b + 4]) else { continue }
            let t = Int(cell.edges[b])
            guard t < index.numNodes else { continue }
            if seen.insert(t).inserted {
                queue.append(t)
                if seen.count >= destComponentLimit { return false }
            }
        }
    }
    if seen.contains(origin) { return false }
    // An edge lives in its SOURCE node's cell, so an entrance from across a
    // cell boundary is in a neighbouring cell: scan those too.
    let scale = Double(index.cellScale)
    for c in Array(cids) {
        for dy in -1...1 {
            for dx in -1...1 {
                let la = Double(index.cellLatIdx[c]) + Double(dy)
                let lo = Double(index.cellLonIdx[c]) + Double(dx)
                // Math.round in the worker: half up.
                let latE7 = ((la + 0.5) * 1e7 / scale + 0.5).rounded(.down)
                let lonE7 = ((lo + 0.5) * 1e7 / scale + 0.5).rounded(.down)
                if let a = Int32(exactly: latE7), let b = Int32(exactly: lonE7),
                   let nid = index.cellForCoords(latE7: a, lonE7: b) {
                    cids.insert(nid)
                }
            }
        }
    }
    for c in cids {
        guard let cell = await cursor.cell(c) else { continue }
        for local in 0..<cell.nodeCount {
            if seen.contains(cell.globalNode(local: local)) { continue }
            for ei in Int(cell.cellAdj[local])..<Int(cell.cellAdj[local + 1]) {
                let b = ei * 5
                guard seen.contains(Int(cell.edges[b])) else { continue }
                if isDrivableEdge(speedDist: cell.edges[b + 1], classAccess: cell.edges[b + 4]) {
                    return false   // an entrance from outside: enterable
                }
            }
        }
    }
    return true
}

// MARK: - Tiny binary min-heap

private struct QueueItem: Comparable {
    let f: Double
    /// g at push time — lets the pop loop detect stale entries exactly
    /// (`item.g > gScore[node]`) without recomputing the heuristic.
    let g: Double
    let tiebreaker: Int
    let node: Int

    static func < (lhs: QueueItem, rhs: QueueItem) -> Bool {
        if lhs.f != rhs.f { return lhs.f < rhs.f }
        return lhs.tiebreaker < rhs.tiebreaker
    }
}

private struct MinHeap<T: Comparable> {
    private var items: [T] = []
    var isEmpty: Bool { items.isEmpty }

    mutating func push(_ x: T) {
        items.append(x)
        siftUp(items.count - 1)
    }

    mutating func pop() -> T? {
        guard !items.isEmpty else { return nil }
        items.swapAt(0, items.count - 1)
        let top = items.removeLast()
        if !items.isEmpty { siftDown(0) }
        return top
    }

    private mutating func siftUp(_ start: Int) {
        var i = start
        while i > 0 {
            let parent = (i - 1) / 2
            if items[i] < items[parent] {
                items.swapAt(i, parent)
                i = parent
            } else {
                return
            }
        }
    }

    private mutating func siftDown(_ start: Int) {
        var i = start
        let n = items.count
        while true {
            let l = 2 * i + 1
            let r = 2 * i + 2
            var smallest = i
            if l < n && items[l] < items[smallest] { smallest = l }
            if r < n && items[r] < items[smallest] { smallest = r }
            if smallest == i { return }
            items.swapAt(i, smallest)
            i = smallest
        }
    }
}
