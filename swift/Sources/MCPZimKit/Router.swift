// SPDX-License-Identifier: MIT
//
// A* driving-time router for streetzim graphs. Edge cost matches streetzim's
// JS viewer (resources/viewer/index.html `findRoute`); the monolithic
// router's heuristic ceiling is the graph's fastest edge (clamped to
// `maxRouteSpeedKmh`) rather than the viewer's fixed 100 km/h, which is
// inadmissible on motorway graphs. The spatial router mirrors the viewer.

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

/// Driving-time A* search.
///
/// - Cost of a single edge (seconds) = `distance_m / (speed_kmh / 3.6)`.
/// - Admissible heuristic assumes no road is faster than the graph's true
///   max edge speed, giving `haversine / (max/3.6)`.
/// Fastest speed a route assumes on any edge. Real motorway limits top out
/// around 130–140 km/h; anything above is a tagging error.
let maxRouteSpeedKmh = 140.0

/// Edge speed as routed: at least 1 km/h (0 means unknown), at most
/// `maxRouteSpeedKmh`.
@inline(__always) func routeSpeedKmh(_ raw: UInt8) -> Double {
    min(maxRouteSpeedKmh, max(1.0, Double(raw)))
}

public func aStar(graph: SZRGGraph, origin: Int, goal: Int) -> Route? {
    guard !Task.isCancelled, origin >= 0, goal >= 0,
          origin < graph.numNodes, goal < graph.numNodes else { return nil }
    if origin == goal {
        return Route(
            origin: (graph.lat[origin], graph.lon[origin]),
            destination: (graph.lat[goal], graph.lon[goal]),
            originNode: origin,
            destinationNode: goal,
            distanceMeters: 0,
            durationSeconds: 0,
            roads: [],
            polyline: [(graph.lat[origin], graph.lon[origin])]
        )
    }

    let goalLat = graph.lat[goal]
    let goalLon = graph.lon[goal]
    // Tighter ceiling on slow (city) graphs = stronger h = fewer pops;
    // admissible because no edge is faster than the ceiling. Capping the
    // heuristic at 100 km/h while edges ran at 110–130 overestimated the
    // remaining time and returned the slower direct road instead of the
    // motorway. Edge speeds are clamped to `maxRouteSpeedKmh` instead (in
    // cost AND heuristic, so it stays admissible): one mis-tagged 255 km/h
    // edge anywhere in a country must not weaken every search.
    let speedCeilingMps = min(maxRouteSpeedKmh, max(1.0, graph.maxSpeedKmh)) / 3.6

    func heuristic(_ node: Int) -> Double {
        haversineMeters(graph.lat[node], graph.lon[node], goalLat, goalLon) / speedCeilingMps
    }

    // Node-indexed arrays instead of `[Int: …]` dictionaries. For a
    // 200K-node visit (cross-metro route) this drops ~80 MB of hash-
    // table overhead and keeps cache locality while still letting us
    // use `Double.infinity` / `-1` as the "unvisited" sentinel.
    // .infinity pre-fills a contiguous Float64 array — cheap on modern
    // ARM and lets the inner loop avoid dictionary hashing entirely.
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
                cameFromPrev: cameFromPrev, cameFromEdge: cameFromEdge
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
            let dist = graph.edgeDistMeters[e]
            let speed = routeSpeedKmh(graph.edgeSpeedKmh[e])
            let edgeCost = dist * 3.6 / speed
            let tentative = curG + edgeCost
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
    cameFromEdge: [Int32]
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
    reversed.reverse()

    var polyline: [(lat: Double, lon: Double)] = [(graph.lat[origin], graph.lon[origin])]
    var roads: [RoadSegment] = []
    var totalMeters = 0.0
    var totalSeconds = 0.0

    for step in reversed {
        let dist = graph.edgeDistMeters[step.edge]
        let speed = routeSpeedKmh(graph.edgeSpeedKmh[step.edge])
        let seconds = dist * 3.6 / speed
        totalMeters += dist
        totalSeconds += seconds

        let geomIdx = graph.edgeGeomIdx[step.edge]
        if geomIdx >= 0 && Int(geomIdx) < graph.geoms.count,
           !graph.geoms[Int(geomIdx)].isEmpty {
            let pts = graph.geoms[Int(geomIdx)]
            let prevLL = (graph.lat[step.prev], graph.lon[step.prev])
            let forward = distSq(pts.first!, prevLL) <= distSq(pts.last!, prevLL)
            let oriented = forward ? pts : Array(pts.reversed())
            polyline.append(contentsOf: oriented.dropFirst())
        } else {
            polyline.append((graph.lat[step.this], graph.lon[step.this]))
        }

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

    return Route(
        origin: (graph.lat[origin], graph.lon[origin]),
        destination: (graph.lat[goal], graph.lon[goal]),
        originNode: origin,
        destinationNode: goal,
        distanceMeters: totalMeters,
        durationSeconds: totalSeconds,
        roads: roads,
        polyline: polyline
    )
}

// MARK: - Spatial (SZCI/SZRC) async A*
//
// Mirrors the streetzim JS viewer's `findRouteSpatialAStar` /
// `findRouteSpatialFiltered` (resources/viewer/index.html). Required for
// large-country ZIMs built with `--spatial-chunk-scale`: those ship no
// monolithic graph.bin (it wouldn't fit in mobile RAM) — the routing graph
// is a lazily-fetched cell grid behind `SpatialGraph`. Same 80 km/h
// heuristic ceiling, greedy weights, pop limits, and crow-distance
// thresholds as the viewer, so on-device routes match the map UI.

/// Nearest graph node to (lat, lon) — linear scan over the eager node
/// table by equirectangular squared distance. Longitude differences are
/// scaled by cos(lat) (a degree of longitude at 60°N is half a degree of
/// latitude on the ground; unscaled, the scan prefers a node 100 m north
/// over one 60 m east) and wrapped across the antimeridian.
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

private struct SpatialPrevEdge {
    let source: Int
    let speedDist: UInt32
    let geomLocal: UInt32
    let nameIdx: UInt32
}

/// Core spatial A* (mirrors `findRouteSpatialAStar`, highwayOnly=false).
/// `greedyWeight` 1.0 = optimal; >1 inflates the heuristic for a faster,
/// slightly-suboptimal search on long routes. Returns nil if it exceeds
/// `popLimit` (caller retries greedier) or no path exists. Sparse Maps so
/// memory scales with nodes VISITED, not the graph's millions.
func aStarSpatial(
    graph: SpatialGraph, index: SZCIIndex,
    origin: Int, goal: Int,
    greedyWeight: Double, popLimit: Int
) async -> Route? {
    guard !Task.isCancelled else { return nil }
    @inline(__always) func coord(_ node: Int) -> (lat: Double, lon: Double) {
        (Double(index.nodesScaled[node * 2]) / 1e7,
         Double(index.nodesScaled[node * 2 + 1]) / 1e7)
    }
    let goalC = coord(goal)
    let speedCeil = 80.0 / 3.6   // mirror the JS viewer's heuristic ceiling
    @inline(__always) func heur(_ node: Int) -> Double {
        let c = coord(node)
        return haversineMeters(c.lat, c.lon, goalC.lat, goalC.lon) / speedCeil
    }
    if origin == goal {
        let c = coord(origin)
        return Route(origin: c, destination: c, originNode: origin,
                     destinationNode: goal, distanceMeters: 0, durationSeconds: 0,
                     roads: [], polyline: [c])
    }

    var gScore: [Int: Double] = [origin: 0]
    var prevEdge: [Int: SpatialPrevEdge] = [:]
    var closed = Set<Int>()
    var open = MinHeap<QueueItem>()
    var counter = 0
    open.push(QueueItem(f: heur(origin), g: 0, tiebreaker: counter, node: origin)); counter += 1
    var pops = 0
    // One-cell memo: pops cluster spatially, so most expansions live in
    // the cell of the previous pop. Walking the cell's flat stride-5 edge
    // array directly skips the per-expansion actor hop + [SpatialEdge]
    // materialisation that used to run up to popLimit times per route.
    var cachedCid = Int.min
    var cachedCell: SZRCCell?

    while let item = open.pop() {
        if Task.isCancelled { return nil }
        let current = item.node
        pops += 1
        if pops > popLimit { return nil }
        if current == goal { break }
        if closed.contains(current) { continue }
        let curG = gScore[current] ?? .infinity
        // Stale entry — a better path to this node was relaxed after the push.
        if item.g > curG { continue }
        closed.insert(current)
        guard let cid = index.cellForNode(current) else { continue }
        if cid != cachedCid {
            do { cachedCell = try await graph.cell(containingNode: current) } catch { return nil }
            cachedCid = cid
        }
        guard let cell = cachedCell,
              let local = cell.localIdx(for: UInt32(current)) else { continue }
        let eStart = Int(cell.cellAdj[local])
        let eEnd = Int(cell.cellAdj[local + 1])
        guard eStart >= 0, eStart <= eEnd, eEnd <= cell.edgeCount else {
            return nil
        }
        for ei in eStart..<eEnd {
            let base = ei * 5
            let target = Int(cell.edges[base])
            // `target` is a raw node id from the untrusted SZRC cell; guard it
            // before coord()/cellForNode() index index.nodesScaled (DS4 medium).
            if target >= index.numNodes { continue }
            if closed.contains(target) { continue }
            let speedDist = cell.edges[base + 1]
            let speed = Double((speedDist >> 24) & 0xFF)
            if speed == 0 { continue }
            let cost = (Double(speedDist & 0x00FF_FFFF) / 10.0) * 3.6 / speed
            let tentative = curG + cost
            if tentative < (gScore[target] ?? .infinity) {
                gScore[target] = tentative
                prevEdge[target] = SpatialPrevEdge(
                    source: current, speedDist: speedDist,
                    geomLocal: cell.edges[base + 2], nameIdx: cell.edges[base + 3])
                let c = coord(target)
                let h = haversineMeters(c.lat, c.lon, goalC.lat, goalC.lon)
                    / speedCeil * greedyWeight
                open.push(QueueItem(f: tentative + h, g: tentative, tiebreaker: counter, node: target))
                counter += 1
            }
        }
    }

    guard let totalSeconds = gScore[goal], prevEdge[goal] != nil else { return nil }
    // Reconstruct goal → origin, then forward.
    var rev: [(pe: SpatialPrevEdge, node: Int)] = []
    var node = goal
    while node != origin {
        guard let pe = prevEdge[node] else { break }
        rev.append((pe, node))
        node = pe.source
    }
    rev.reverse()

    var polyline: [(lat: Double, lon: Double)] = [coord(origin)]
    var roads: [RoadSegment] = []
    var totalMeters = 0.0
    for (pe, thisNode) in rev {
        let speed = max(1.0, Double((pe.speedDist >> 24) & 0xFF))
        let dist = Double(pe.speedDist & 0x00FFFFFF) / 10.0
        let seconds = dist * 3.6 / speed
        totalMeters += dist
        // A zero-length geom decodes to `[]` (non-nil): fall back to the
        // edge's end node rather than appending nothing and leaving a hole
        // in the line. Orient by the nearer endpoint, as the monolithic
        // path does, in case the stored geometry runs target → source.
        if let pts = try? await graph.decodeGeomForEdge(
                sourceNode: pe.source, geomLocal: pe.geomLocal),
           let first = pts.first, let last = pts.last {
            let prev = coord(pe.source)
            let forward = distSq(first, prev) <= distSq(last, prev)
            polyline.append(contentsOf: (forward ? pts : Array(pts.reversed())).dropFirst())
        } else {
            polyline.append(coord(thisNode))
        }
        let name = index.name(pe.nameIdx)
        if var last = roads.last, last.name == name {
            roads.removeLast()
            last = RoadSegment(name: last.name,
                               distanceMeters: last.distanceMeters + dist,
                               durationSeconds: last.durationSeconds + seconds)
            roads.append(last)
        } else {
            roads.append(RoadSegment(name: name, distanceMeters: dist,
                                     durationSeconds: seconds))
        }
    }

    return Route(origin: coord(origin), destination: coord(goal),
                 originNode: origin, destinationNode: goal,
                 distanceMeters: totalMeters, durationSeconds: totalSeconds,
                 roads: roads, polyline: polyline)
}

/// Optimal-then-greedy wrapper (mirrors `findRouteSpatialFiltered`,
/// highwayOnly=false): try the admissible search under a pop budget, fall
/// back to a greedy search on bail/skip so long routes still return.
func routeSpatial(graph: SpatialGraph, index: SZCIIndex,
                  origin: Int, goal: Int) async -> Route? {
    guard !Task.isCancelled else { return nil }
    func coord(_ n: Int) -> (Double, Double) {
        (Double(index.nodesScaled[n * 2]) / 1e7, Double(index.nodesScaled[n * 2 + 1]) / 1e7)
    }
    let o = coord(origin), g = coord(goal)
    let crowKm = haversineMeters(o.0, o.1, g.0, g.1) / 1000
    if crowKm <= 800 {
        if let r = await aStarSpatial(graph: graph, index: index, origin: origin,
                                      goal: goal, greedyWeight: 1.0, popLimit: 200_000) {
            return r
        }
    }
    return await aStarSpatial(graph: graph, index: index, origin: origin,
                              goal: goal, greedyWeight: 1.5, popLimit: 400_000)
}

private func distSq(_ a: (lat: Double, lon: Double), _ b: (lat: Double, lon: Double)) -> Double {
    let dla = a.lat - b.lat
    let dlo = a.lon - b.lon
    return dla * dla + dlo * dlo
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
