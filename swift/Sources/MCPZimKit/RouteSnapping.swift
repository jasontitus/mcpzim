// SPDX-License-Identifier: MIT
//
// Snapping a request point to a routing-graph vertex, by streetzim's rules.
// Reference: `SpatialGraph.nearest_node` in streetzim/routing/spatial.py,
// which mirrors `SpatialGraph.prototype.snapNearestNode` in the viewer's
// resources/viewer/routing-worker.js (streetzim docs/routing.md, "Snapping
// and non-drivable edges"):
//
//   * distance is planar in 1e-7° units with longitude scaled by cos(lat)
//     (floored at 0.05);
//   * a vertex is a candidate when a car can leave it (some out-edge with a
//     non-zero speed that is not closed to motor vehicles) or when it has no
//     real out-edge at all (speed-0 walk/bike records against a one-way do
//     not count);
//   * among the SNAP_CANDIDATES (6) nearest candidates, the first whose
//     bounded forward BFS over drivable edges reaches SNAP_MIN_REACH (32)
//     nodes wins, if it is at most SNAP_MAX_EXTRA_M (1 km) further than the
//     nearest. If none does, the SNAP_CANDIDATES_WIDE (48) nearest within
//     SNAP_WIDE_EXTRA_M (150 m) of the nearest get the same test;
//   * as a destination, an edgeless candidate that a drivable edge in its
//     own cell enters (the end of a one-way spur) is accepted too;
//   * otherwise the nearest candidate. Ties keep scan order (nearer cell
//     first, then ascending local index; ascending node id on a monolithic
//     graph).
//
// Deliberate addition: longitude differences wrap across the antimeridian
// (streetzim's snappers do not), so a tap at 179.9999° finds the vertex at
// -179.9995° 60 m away. Elsewhere the result is identical.

import Foundation

/// Which end of a route is being snapped — the destination rule accepts a
/// one-way sink the origin rule must not.
public enum SnapMode: Sendable {
    case origin
    case destination
}

/// class_access bit 9: closed to motor vehicles (OSM access, or a class in
/// streetzim's NO_MOTOR_HIGHWAY).
let noMotorBit: UInt32 = 0x200

/// streetzim's `isNoMotor()` / `is_no_motor`: bit 9, or a class ordinal
/// 16..20 (path, footway, cycleway, pedestrian, steps) — graphs built before
/// bit 9 existed carry those in the car graph at 3–15 km/h. Every car A*,
/// BFS and snapper uses this predicate.
@inline(__always)
public func isNoMotor(_ classAccess: UInt32) -> Bool {
    if classAccess & noMotorBit != 0 { return true }
    let ord = classAccess & 0x1F
    return ord >= 16 && ord <= 20
}

/// `isNoMotor` on a monolithic graph's 16-bit `edgeClassAccess`.
@inline(__always)
public func isNoMotor(_ classAccess: UInt16) -> Bool { isNoMotor(UInt32(classAccess)) }

/// A spatial edge a car may use (`edgeUsable(travel='drive', …)`).
@inline(__always)
func isDrivableEdge(speedDist: UInt32, classAccess: UInt32) -> Bool {
    (speedDist >> 24) != 0 && !isNoMotor(classAccess)
}

enum SnapRules {
    static let candidates = 6
    static let candidatesWide = 48
    static let wideExtraM = 150.0
    static let minReach = 32
    static let maxExtraM = 1000.0
    /// ~90 e7 units per metre, the constant streetzim uses.
    static let e7PerMetre = 90.0
}

/// The 1e-7° longitude difference the short way round.
@inline(__always)
func wrappedLonDeltaE7(_ a: Int64, _ b: Int64) -> Int64 {
    var d = a - b
    if d > 1_800_000_000 { d -= 3_600_000_000 } else if d < -1_800_000_000 { d += 3_600_000_000 }
    return d
}

@inline(__always)
func snapCosLat(_ latE7: Int32) -> Double {
    max(0.05, cos(Double(latE7) / 1e7 * (Double.pi / 180)))
}

/// Ascending shortlist with streetzim's "insert after equal distances" rule
/// (Python `bisect_right`).
struct SnapShortlist {
    var dist: [Double] = []
    var node: [Int] = []
    var edgeless: [Bool] = []
    let width: Int
    var worstKept: Double

    init(width: Int, bound: Double = .infinity) {
        self.width = width
        self.worstKept = bound
    }

    mutating func offer(_ d: Double, node n: Int, edgeless e: Bool) {
        // bisect_right: first index whose value is > d.
        var lo = 0, hi = dist.count
        while lo < hi {
            let mid = (lo + hi) >> 1
            if d < dist[mid] { hi = mid } else { lo = mid + 1 }
        }
        let k = lo
        dist.insert(d, at: k); node.insert(n, at: k); edgeless.insert(e, at: k)
        if dist.count > width { dist.removeLast(); node.removeLast(); edgeless.removeLast() }
        if dist.count == width { worstKept = dist[dist.count - 1] }
    }
}

/// The candidate status of a vertex from its out-edges: nil when a car may
/// not leave it, else whether it is edgeless (no real out-edge).
@inline(__always)
func snapCandidateStatus(edgeCount: Int, speedDist: (Int) -> UInt32,
                         classAccess: (Int) -> UInt32) -> Bool? {
    var real = 0
    for k in 0..<edgeCount {
        if speedDist(k) >> 24 == 0 { continue }
        real += 1
        if !isNoMotor(classAccess(k)) { return false }
    }
    return real == 0 ? true : nil
}

/// The two passes of the pick (6 within 1 km, then 48 within 150 m):
/// `(width, extraMetres)`.
private let snapPasses = [(SnapRules.candidates, SnapRules.maxExtraM),
                          (SnapRules.candidatesWide, SnapRules.wideExtraM)]

/// The wide pass's scan bound from pass 1's shortlist, or nil when pass 1
/// already holds every candidate inside the wide limit (no wide pass).
private func widePassBound(_ p: SnapShortlist, extraM: Double) -> Double? {
    let lim2 = p.dist[0].squareRoot() + extraM * SnapRules.e7PerMetre
    if p.dist.count < SnapRules.candidates || p.dist[p.dist.count - 1].squareRoot() > lim2 {
        return nil
    }
    return lim2 * lim2 * (1 + 1e-9) + 1
}

/// The pick for a layout whose scan and BFS are synchronous (monolithic).
func snapPick(
    mode: SnapMode,
    shortlist: (Int, Double) -> SnapShortlist,
    reaches: (Int) -> Bool,
    entered: (Int) -> Bool
) -> Int {
    var fallback = -1
    var prev: SnapShortlist?
    for (k, extraM) in snapPasses {
        var start = 0
        let best: SnapShortlist
        if let p = prev {
            // The wide pass: pass 1's candidates are its first ones and all
            // failed, so start after them, and scan only inside its limit.
            guard let bound = widePassBound(p, extraM: extraM) else { break }
            best = shortlist(k, bound)
            start = p.dist.count
        } else {
            best = shortlist(k, .infinity)
        }
        prev = best
        if best.dist.isEmpty { return -1 }
        if fallback < 0 { fallback = best.node[0] }
        let limitR = best.dist[0].squareRoot() + extraM * SnapRules.e7PerMetre
        for i in start..<best.dist.count {
            if best.dist[i].squareRoot() > limitR { break }
            if reaches(best.node[i]) { return best.node[i] }
            if mode == .destination, best.edgeless[i], entered(best.node[i]) { return best.node[i] }
        }
    }
    return fallback
}

/// The same pick for the spatial layout, whose scans load cells.
func snapPickAsync(
    mode: SnapMode,
    shortlist: (Int, Double) async -> SnapShortlist,
    reaches: (Int) async -> Bool,
    entered: (Int) async -> Bool
) async -> Int {
    var fallback = -1
    var prev: SnapShortlist?
    for (k, extraM) in snapPasses {
        var start = 0
        let best: SnapShortlist
        if let p = prev {
            guard let bound = widePassBound(p, extraM: extraM) else { break }
            best = await shortlist(k, bound)
            start = p.dist.count
        } else {
            best = await shortlist(k, .infinity)
        }
        prev = best
        if best.dist.isEmpty { return -1 }
        if fallback < 0 { fallback = best.node[0] }
        let limitR = best.dist[0].squareRoot() + extraM * SnapRules.e7PerMetre
        for i in start..<best.dist.count {
            if best.dist[i].squareRoot() > limitR { break }
            if Task.isCancelled { return fallback }
            if await reaches(best.node[i]) { return best.node[i] }
            if mode == .destination, best.edgeless[i], await entered(best.node[i]) {
                return best.node[i]
            }
        }
    }
    return fallback
}

// MARK: - Monolithic graph

func monolithicSnap(_ g: SZRGGraph, latE7: Int32, lonE7: Int32, mode: SnapMode) -> Int {
    let n = g.numNodes
    guard n > 0 else { return -1 }
    let cosLat = snapCosLat(latE7)
    let qLat = Int64(latE7), qLon = Int64(lonE7)
    // Candidate status once per node would cost a pass over every edge for
    // a one-off snap; it is computed lazily inside the scan instead.
    func status(_ v: Int) -> Bool? {
        let s = Int(g.adjOffsets[v]), e = Int(g.adjOffsets[v + 1])
        guard s >= 0, s <= e, e <= g.numEdges else { return nil }
        return snapCandidateStatus(edgeCount: e - s,
                                   speedDist: { UInt32(g.edgeSpeedKmh[s + $0]) << 24 },
                                   classAccess: { UInt32(g.classAccess(s + $0)) })
    }
    func scan(_ width: Int, _ bound: Double) -> SnapShortlist {
        var list = SnapShortlist(width: width, bound: bound)
        for v in 0..<n {
            let vLat = Int64((g.lat[v] * 1e7).rounded())
            let vLon = Int64((g.lon[v] * 1e7).rounded())
            let dlat = Double(vLat - qLat)
            let dlon = Double(wrappedLonDeltaE7(vLon, qLon)) * cosLat
            let d = dlat * dlat + dlon * dlon
            if d >= list.worstKept { continue }
            guard let edgeless = status(v) else { continue }
            list.offer(d, node: v, edgeless: edgeless)
        }
        return list
    }
    func reaches(_ v: Int) -> Bool {
        var seen: Set<Int> = [v]
        var queue = [v]
        var head = 0
        while head < queue.count {
            if seen.count >= SnapRules.minReach { return true }
            let cur = queue[head]; head += 1
            let s = Int(g.adjOffsets[cur]), e = Int(g.adjOffsets[cur + 1])
            guard s >= 0, s <= e, e <= g.numEdges else { continue }
            for k in s..<e where g.isDrivable(k) {
                let t = Int(g.edgeTargets[k])
                guard t < n else { continue }
                if seen.insert(t).inserted {
                    queue.append(t)
                    if seen.count >= SnapRules.minReach { return true }
                }
            }
        }
        return seen.count >= SnapRules.minReach
    }
    func entered(_ v: Int) -> Bool {
        // No cells here: any drivable edge into v (one linear pass).
        let target = UInt32(v)
        for k in 0..<g.numEdges where g.edgeTargets[k] == target && g.isDrivable(k) { return true }
        return false
    }
    return snapPick(mode: mode, shortlist: scan, reaches: reaches, entered: entered)
}

// MARK: - Spatial graph

/// Snap (lat, lon) to a vertex of a spatial graph (any SZCI version),
/// loading only the cells that can hold a better candidate than the ones
/// already found. -1 when there is none.
public func nearestNodeSpatial(graph: SpatialGraph, lat: Double, lon: Double,
                               mode: SnapMode = .origin) async -> Int {
    // lat/lon arrive from LLM-controlled MCP args; the Int32 conversion traps
    // beyond ~±214.7°, so reject out-of-range coords up front.
    guard let latE7 = Int32(exactly: (lat * 1e7).rounded()),
          let lonE7 = Int32(exactly: (lon * 1e7).rounded()) else { return -1 }
    let index = graph.index
    let scale = Int64(index.cellScale)
    let cosLat = snapCosLat(latE7)
    let qLat = Int64(latE7), qLon = Int64(lonE7)

    // Cells by the lower bound of their distance (streetzim sorts the
    // (bound, cell id) tuples).
    var order: [(Double, Int)] = []
    order.reserveCapacity(index.numCells)
    for cid in 0..<index.numCells {
        let la = Int64(index.cellLatIdx[cid]), lo = Int64(index.cellLonIdx[cid])
        let latMin = floorDivI64(la * 10_000_000, scale)
        let latMax = floorDivI64((la + 1) * 10_000_000, scale)
        let lonMin = floorDivI64(lo * 10_000_000, scale)
        let lonMax = floorDivI64((lo + 1) * 10_000_000, scale)
        let dlat = qLat < latMin ? latMin - qLat : (qLat > latMax ? qLat - latMax : 0)
        var dlonI: Int64 = .max
        for shift: Int64 in [0, 3_600_000_000, -3_600_000_000] {
            let q = qLon + shift
            let d = q < lonMin ? lonMin - q : (q > lonMax ? q - lonMax : 0)
            dlonI = min(dlonI, d)
        }
        let dlon = Double(dlonI) * cosLat
        // Squared in Double: a forged cell index far from the query would
        // overflow Int64 (and trap) if squared as an integer.
        let dlatD = Double(dlat)
        order.append((dlatD * dlatD + dlon * dlon, cid))
    }
    order.sort { $0.0 != $1.0 ? $0.0 < $1.0 : $0.1 < $1.1 }

    func cell(_ cid: Int) async -> SZRCCell? { try? await graph.cell(id: cid) }

    func scan(_ width: Int, _ bound: Double) async -> SnapShortlist {
        var list = SnapShortlist(width: width, bound: bound)
        for (lower, cid) in order {
            if lower > list.worstKept { break }
            guard let c = await cell(cid) else { continue }
            for local in 0..<c.nodeCount {
                let coord: (lat: Int32, lon: Int32)?
                if c.version == 2 {
                    coord = c.coordE7(local: local)
                } else {
                    coord = index.tableCoordE7(c.globalNode(local: local))
                }
                guard let (vLat, vLon) = coord else { continue }
                let dlat = Double(Int64(vLat) - qLat)
                let dlon = Double(wrappedLonDeltaE7(Int64(vLon), qLon)) * cosLat
                let d = dlat * dlat + dlon * dlon
                if d >= list.worstKept { continue }
                let s = Int(c.cellAdj[local]), e = Int(c.cellAdj[local + 1])
                guard let edgeless = snapCandidateStatus(
                    edgeCount: e - s,
                    speedDist: { c.edges[(s + $0) * 5 + 1] },
                    classAccess: { c.edges[(s + $0) * 5 + 4] }) else { continue }
                list.offer(d, node: c.globalNode(local: local), edgeless: edgeless)
            }
        }
        return list
    }

    func reaches(_ v: Int) async -> Bool {
        var seen: Set<Int> = [v]
        var queue = [v]
        var head = 0
        while head < queue.count {
            if seen.count >= SnapRules.minReach { return true }
            let cur = queue[head]; head += 1
            guard let c = try? await graph.cell(containingNode: cur),
                  let local = c.localIdx(for: UInt32(cur)) else { continue }
            for k in Int(c.cellAdj[local])..<Int(c.cellAdj[local + 1]) {
                let b = k * 5
                guard isDrivableEdge(speedDist: c.edges[b + 1], classAccess: c.edges[b + 4]) else { continue }
                let t = Int(c.edges[b])
                guard t < index.numNodes else { continue }
                if seen.insert(t).inserted {
                    queue.append(t)
                    if seen.count >= SnapRules.minReach { return true }
                }
            }
        }
        return seen.count >= SnapRules.minReach
    }

    func entered(_ v: Int) async -> Bool {
        // Own cell only, as streetzim: deterministic and one cell's scan.
        guard let c = try? await graph.cell(containingNode: v) else { return false }
        let target = UInt32(v)
        for k in 0..<c.edgeCount where c.edges[k * 5] == target {
            if isDrivableEdge(speedDist: c.edges[k * 5 + 1], classAccess: c.edges[k * 5 + 4]) {
                return true
            }
        }
        return false
    }

    return await snapPickAsync(mode: mode, shortlist: { await scan($0, $1) },
                               reaches: { await reaches($0) }, entered: { await entered($0) })
}

@inline(__always)
func floorDivI64(_ a: Int64, _ b: Int64) -> Int64 {
    let q = a / b
    let r = a % b
    return (r != 0 && ((r < 0) != (b < 0))) ? q - 1 : q
}
