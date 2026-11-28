// SPDX-License-Identifier: MIT
//
// Parser for streetzim's SZRG binary routing graph (entry
// "routing-data/graph.bin" inside the ZIM). Byte layout mirrors the writer in
// streetzim/create_osm_zim.py and the JS reader in resources/viewer/index.html.
// All multi-byte integers are little-endian.
//
// Supports:
//   * v2 / v3 / v4 — everything inline in one buffer (legacy path).
//   * v5           — "split" layout. Main buffer has nodes/edges/names only;
//                    geom_offsets + geom_blob move to a companion entry
//                    "routing-data/graph-geoms.bin" (SZGM v1). A caller can
//                    parse with `geomsData: nil` to skip geoms (what mcpzim
//                    does today), or pass the SZGM buffer to hydrate them.
//   * chunked      — either graph.bin or graph-geoms.bin can be split into
//                    N byte-range entries plus a JSON manifest. See
//                    `reassembleChunked(manifest:loader:)`.
//
// The parser is zero-copy: it reads everything via `Data.withUnsafeBytes`
// into raw pointers and offsets, never slicing `Data` itself. The earlier
// `subdata(in:)`-based implementation allocated a fresh `Data` per polyline
// segment, which for a country-scale routing graph (millions of segments)
// blew resident memory up by 100× the input size.

import Foundation

public enum SZRGError: Error, CustomStringConvertible {
    case tooSmall
    case badMagic([UInt8])
    case unsupportedVersion(UInt32)
    case truncated(String)
    /// Richer variant that carries enough context (pos / size / section /
    /// parsed header) to diagnose format drift — e.g. an unexpected
    /// edge-stride on a future SZRG version.
    case truncatedAt(String, pos: Int, size: Int, header: String)
    /// SZGM companion buffer doesn't agree with the main graph's numGeoms
    /// or has an unrecognised header. Signals a mis-paired upload.
    case companionMismatch(String)
    /// Chunked-layout reassembly failed: manifest missing a field, chunk
    /// payload disagreed with the manifest, or sha256 didn't match.
    case chunkedReassembly(String)

    public var description: String {
        switch self {
        case .tooSmall: return "graph.bin too small"
        case .badMagic(let b): return "bad magic \(b)"
        case .unsupportedVersion(let v): return "unsupported SZRG version \(v)"
        case .truncated(let s): return "truncated \(s)"
        case .truncatedAt(let s, let pos, let size, let hdr):
            return "truncated \(s) at pos=\(pos) size=\(size) header=[\(hdr)]"
        case .companionMismatch(let m): return "SZGM companion mismatch: \(m)"
        case .chunkedReassembly(let m): return "chunked reassembly: \(m)"
        }
    }
}

public struct SZRGGraph: Sendable {
    public let lat: [Double]
    public let lon: [Double]
    public let adjOffsets: [UInt32]
    public let edgeTargets: [UInt32]
    public let edgeDistMeters: [Double]
    public let edgeSpeedKmh: [UInt8]
    public let edgeGeomIdx: [Int32]
    public let edgeNameIdx: [UInt32]
    public let names: [String]
    public let geoms: [[(lat: Double, lon: Double)]]
    /// Fastest edge speed in the graph, computed once at parse. Lets the
    /// A* heuristic use a tight admissible ceiling on slow city graphs.
    public let maxSpeedKmh: Double

    public var numNodes: Int { lat.count }
    public var numEdges: Int { edgeTargets.count }

    public func name(_ idx: UInt32) -> String {
        let i = Int(idx)
        guard i > 0, i < names.count else { return "" }
        return names[i]
    }

    /// Rough lower bound on the parsed graph's steady-state footprint —
    /// sum of the fixed-stride arrays. Excludes `names` (Swift String
    /// overhead per entry) and `geoms` (skipped when parsed with
    /// `decodeGeoms=false`). Useful for attributing the `+2 GB on graph
    /// load` memory spike to the specific arrays driving it.
    public var estimatedBytes: Int {
        let n = numNodes, e = numEdges
        return 8 * n  // lat Double
             + 8 * n  // lon Double
             + 4 * (n + 1)  // adjOffsets UInt32
             + 4 * e  // edgeTargets UInt32
             + 8 * e  // edgeDistMeters Double
             + 1 * e  // edgeSpeedKmh UInt8
             + 4 * e  // edgeGeomIdx Int32
             + 4 * e  // edgeNameIdx UInt32
    }

    /// Parse the binary routing graph. When `decodeGeoms` is `false` the
    /// per-edge polyline blob is skipped entirely — on a country-scale
    /// graph (Baltics, 977 MB ZIM) that saves ~600 MB of Swift tuples and
    /// around 3 s of parse time. Routing still works because A* only needs
    /// node lat/lon + edge distances; the LLM-facing `polyline` field in
    /// the route result falls back to node-sequence coordinates.
    ///
    /// For SZRG v5 (split layout) the per-edge polyline blob lives in a
    /// separate `routing-data/graph-geoms.bin` (SZGM v1) entry. If you
    /// want decoded polylines, pass that companion buffer as `geomsData`;
    /// otherwise leave it `nil` and geoms come back as empty placeholders.
    public static func parse(
        _ data: Data,
        geomsData: Data? = nil,
        decodeGeoms: Bool = true
    ) throws -> SZRGGraph {
        guard data.count >= 32 else { throw SZRGError.tooSmall }
        return try data.withUnsafeBytes { raw -> SZRGGraph in
            var p = RawCursor(base: raw, count: data.count, pos: 0)
            try p.expectMagic([0x53, 0x5A, 0x52, 0x47])
            let version = try p.readU32()
            // v2: edge = (target_u32, dist_dm_u32_full, (speed<<24|geom24)_u32, name_u32)
            //     — geom index capped at 2^24 ≈ 16.78 M, which truncates
            //     continental-scale graphs (Japan, Europe).
            // v3: edge = (target_u32, (speed<<24|dist_dm24)_u32, geom_u32_full, name_u32)
            //     — speed/dist are packed instead, geom widened to full u32
            //     (0xFFFFFFFF = no geom). Everything outside the edge record
            //     is identical to v2.
            // v4: same 4 u32s as v3 + one trailing class_access_u32 per edge.
            //     Bits 0..4 encode a road-class ordinal (motorway / footway /
            //     …), bits 5..7 are access-override flags (foot=no, bicycle=no,
            //     oneway). The rest is reserved. Routing here still only
            //     consumes (dist, speed, geom, name), so we skip-parse the
            //     extra u32 — enough to make v4 ZIMs load. When road-class
            //     warnings graduate out of the design doc in
            //     streetzim/docs/driving-mode-road-class-warnings.md, widen
            //     the graph struct to carry it.
            // v5: same edge layout as v4, but geom_offsets + geom_blob are
            //     hoisted out of this buffer into a companion SZGM entry
            //     (see `parseSZGM`). The in-header geomBytes field is 0 as
            //     a sentinel; numGeoms still holds the real count so edge
            //     `geom_idx` values stay meaningful.
            guard version == 2 || version == 3 || version == 4 || version == 5 else {
                throw SZRGError.unsupportedVersion(version)
            }
            let numNodes = Int(try p.readU32())
            let numEdges = Int(try p.readU32())
            let numGeoms = Int(try p.readU32())
            let geomBytes = Int(try p.readU32())
            let numNames = Int(try p.readU32())
            let namesBytes = Int(try p.readU32())
            let headerStr = "v=\(version) nodes=\(numNodes) edges=\(numEdges) "
                + "geoms=\(numGeoms) geomBytes=\(geomBytes) "
                + "names=\(numNames) namesBytes=\(namesBytes) size=\(data.count)"

            func requireTable(_ count: Int, stride: Int, label: String) throws {
                let (bytes, overflow) = count.multipliedReportingOverflow(by: stride)
                guard !overflow, count >= 0, bytes <= data.count - p.pos else {
                    throw SZRGError.truncatedAt(
                        label, pos: p.pos, size: data.count, header: headerStr)
                }
            }

            // A geometry can be referenced by multiple directed edges, but a
            // valid writer never emits more geometry records than edges. This
            // also prevents a forged v5 header from allocating billions of
            // empty Swift arrays even though no geometry table is inline.
            guard numGeoms <= numEdges else {
                throw SZRGError.truncatedAt(
                    "geometry count exceeds edge count",
                    pos: p.pos, size: data.count, header: headerStr)
            }

            // Nodes — lat/lon in 1e-7 degrees.
            try requireTable(numNodes, stride: 8, label: "nodes")
            var lat = [Double](); lat.reserveCapacity(numNodes)
            var lon = [Double](); lon.reserveCapacity(numNodes)
            for _ in 0..<numNodes {
                let latE7 = try p.readI32()
                let lonE7 = try p.readI32()
                lat.append(Double(latE7) / 1e7)
                lon.append(Double(lonE7) / 1e7)
            }

            try requireTable(numNodes + 1, stride: 4, label: "adjacency offsets")
            var adjOffsets = [UInt32](); adjOffsets.reserveCapacity(numNodes + 1)
            for _ in 0...numNodes { adjOffsets.append(try p.readU32()) }

            try requireTable(
                numEdges, stride: version >= 4 ? 20 : 16, label: "edges")
            var edgeTargets = [UInt32](); edgeTargets.reserveCapacity(numEdges)
            var edgeDistMeters = [Double](); edgeDistMeters.reserveCapacity(numEdges)
            var edgeSpeedKmh = [UInt8](); edgeSpeedKmh.reserveCapacity(numEdges)
            var edgeGeomIdx = [Int32](); edgeGeomIdx.reserveCapacity(numEdges)
            var edgeNameIdx = [UInt32](); edgeNameIdx.reserveCapacity(numEdges)
            for _ in 0..<numEdges {
                let target = try p.readU32()
                if version == 2 {
                    let distDm = try p.readU32()
                    let speedGeom = try p.readU32()
                    let nameIdx = try p.readU32()
                    edgeTargets.append(target)
                    edgeDistMeters.append(Double(distDm) / 10.0)
                    edgeSpeedKmh.append(UInt8((speedGeom >> 24) & 0xFF))
                    let geomIdx24 = speedGeom & 0x00FFFFFF
                    edgeGeomIdx.append(geomIdx24 == 0xFFFFFF ? -1 : Int32(geomIdx24))
                    edgeNameIdx.append(nameIdx)
                } else {
                    // v3 / v4 / v5: speed+dist packed together, geom_idx
                    // gets a full u32. v4+v5 add a trailing class_access
                    // u32 we don't consume yet — read + discard so the
                    // cursor lands at the next edge.
                    let speedDist = try p.readU32()
                    let geom = try p.readU32()
                    let nameIdx = try p.readU32()
                    if version == 4 || version == 5 { _ = try p.readU32() }
                    edgeTargets.append(target)
                    let distDm24 = speedDist & 0x00FFFFFF
                    edgeDistMeters.append(Double(distDm24) / 10.0)
                    edgeSpeedKmh.append(UInt8((speedDist >> 24) & 0xFF))
                    edgeGeomIdx.append(geom == 0xFFFFFFFF ? -1 : Int32(bitPattern: geom))
                    edgeNameIdx.append(nameIdx)
                }
            }

            // Geometry offsets + blob. For v2/v3/v4 they're inline; for v5
            // they live in the SZGM companion (parsed below). We declare
            // the in-main variables up front so the control flow reads
            // linearly for all paths.
            let posAfterEdges = p.pos
            var geomOffsets: [UInt32] = []
            var inlineGeomBase = 0
            if version != 5 {
                try requireTable(numGeoms + 1, stride: 4, label: "geometry offsets")
                geomOffsets.reserveCapacity(numGeoms + 1)
                for _ in 0...numGeoms { geomOffsets.append(try p.readU32()) }
                inlineGeomBase = p.pos
                do {
                    try p.advance(geomBytes)
                } catch {
                    throw SZRGError.truncatedAt(
                        "geomBlob (posAfterEdges=\(posAfterEdges))",
                        pos: p.pos, size: data.count, header: headerStr
                    )
                }
            } else if geomBytes != 0 {
                // v5 header must advertise geomBytes=0 — anything else
                // hints at a writer/parser drift.
                throw SZRGError.truncatedAt(
                    "v5 header geomBytes expected 0",
                    pos: p.pos, size: data.count, header: headerStr
                )
            }

            // Name offsets + blob.
            try requireTable(numNames + 1, stride: 4, label: "name offsets")
            var nameOffsets = [UInt32](); nameOffsets.reserveCapacity(numNames + 1)
            for _ in 0...numNames { nameOffsets.append(try p.readU32()) }
            let namesBase = p.pos
            do {
                try p.advance(namesBytes)
            } catch {
                throw SZRGError.truncatedAt(
                    "namesBlob",
                    pos: p.pos, size: data.count, header: headerStr
                )
            }

            // Decode polylines.
            //
            //  * v2/v3/v4 + decodeGeoms=true  → decode against `raw` (in-main blob)
            //  * v5 + decodeGeoms=true + geomsData provided → decode against SZGM
            //  * anything else → empty placeholders so indices line up
            var geoms: [[(lat: Double, lon: Double)]] = []
            if decodeGeoms && version != 5 {
                geoms.reserveCapacity(numGeoms)
                for g in 0..<numGeoms {
                    let start = inlineGeomBase + Int(geomOffsets[g])
                    let end = inlineGeomBase + Int(geomOffsets[g + 1])
                    // geomOffsets values are raw from the untrusted graph.bin;
                    // only the blob's total length was advance-checked. Reject
                    // offsets past the geom blob (or non-monotonic) before
                    // decodeGeom builds a cursor bounded only by `end` (DS4 med).
                    guard start >= inlineGeomBase, end >= start,
                          end <= inlineGeomBase + geomBytes else {
                        throw SZRGError.truncated("geom offset out of range at \(g)")
                    }
                    geoms.append(try Self.decodeGeom(raw, start: start, end: end))
                }
            } else if decodeGeoms && version == 5, let gdata = geomsData {
                geoms = try parseSZGMGeoms(gdata, expectedGeoms: numGeoms)
            } else {
                geoms = Array(repeating: [], count: numGeoms)
            }

            // Decode names — construct a Swift `String` from each bounded
            // slice. Each string allocates (Swift strings are not zero-copy
            // over an external buffer), but the *blob itself* never gets
            // copied.
            var names: [String] = []
            names.reserveCapacity(numNames)
            for n in 0..<numNames {
                let s = namesBase + Int(nameOffsets[n])
                let e = namesBase + Int(nameOffsets[n + 1])
                // The offsets are raw UInt32 from the file; only the blob's
                // total length was advanced-checked, not each entry. A
                // crafted/corrupt graph.bin with an offset past the blob (or
                // a non-monotonic pair) would make the UnsafeBufferPointer
                // read out of bounds of `data` (DS4 high finding 2026-08-03).
                // Reject before dereferencing — streetzims are downloaded
                // content, so treat their offset table as untrusted.
                guard s >= namesBase, e >= s,
                      e <= namesBase + namesBytes else {
                    throw SZRGError.truncated(
                        "names offset out of range at \(n): [\(s)..\(e)] vs [\(namesBase)..\(namesBase + namesBytes)]")
                }
                let bytesPointer = raw.baseAddress!.advanced(by: s).assumingMemoryBound(to: UInt8.self)
                let length = e - s
                let buffer = UnsafeBufferPointer(start: bytesPointer, count: length)
                names.append(String(decoding: buffer, as: UTF8.self))
            }

            return SZRGGraph(
                lat: lat,
                lon: lon,
                adjOffsets: adjOffsets,
                edgeTargets: edgeTargets,
                edgeDistMeters: edgeDistMeters,
                edgeSpeedKmh: edgeSpeedKmh,
                edgeGeomIdx: edgeGeomIdx,
                edgeNameIdx: edgeNameIdx,
                names: names,
                geoms: geoms,
                maxSpeedKmh: Double(edgeSpeedKmh.max() ?? 0)
            )
        }
    }

    /// Parse just the SZGM (graph-geoms) v1 companion buffer, returning the
    /// decoded `[[lat, lon]]` polyline array in geom-index order. Used by
    /// the main `parse` when it's given both `data` + `geomsData` for v5,
    /// and exposed publicly so callers can also hydrate geoms lazily on a
    /// pre-parsed `SZRGGraph` (not currently supported on the struct — the
    /// main use case today is "eager attach at load time").
    public static func parseSZGMGeoms(
        _ data: Data,
        expectedGeoms: Int
    ) throws -> [[(lat: Double, lon: Double)]] {
        guard data.count >= 16 else {
            throw SZRGError.companionMismatch("too small (\(data.count) B)")
        }
        return try data.withUnsafeBytes { raw -> [[(lat: Double, lon: Double)]] in
            var p = RawCursor(base: raw, count: data.count, pos: 0)
            try p.expectMagic([0x53, 0x5A, 0x47, 0x4D])  // "SZGM"
            let version = try p.readU32()
            guard version == 1 else {
                throw SZRGError.companionMismatch("SZGM version \(version) unsupported")
            }
            let numGeoms = Int(try p.readU32())
            let geomBytes = Int(try p.readU32())
            if numGeoms != expectedGeoms {
                throw SZRGError.companionMismatch(
                    "numGeoms \(numGeoms) != SZRG header \(expectedGeoms)"
                )
            }
            let (offsetBytes, overflow) = (numGeoms + 1)
                .multipliedReportingOverflow(by: 4)
            guard !overflow, offsetBytes <= data.count - p.pos else {
                throw SZRGError.companionMismatch("truncated geometry offset table")
            }
            var offsets = [UInt32](); offsets.reserveCapacity(numGeoms + 1)
            for _ in 0...numGeoms { offsets.append(try p.readU32()) }
            let base = p.pos
            try p.advance(geomBytes)

            var geoms: [[(lat: Double, lon: Double)]] = []
            geoms.reserveCapacity(numGeoms)
            for g in 0..<numGeoms {
                let start = base + Int(offsets[g])
                let end = base + Int(offsets[g + 1])
                // Offsets are raw from the untrusted SZGM buffer; validate
                // against the geom blob before decodeGeom reads past it.
                guard start >= base, end >= start, end <= base + geomBytes else {
                    throw SZRGError.truncated("SZGM geom offset out of range at \(g)")
                }
                geoms.append(try Self.decodeGeom(raw, start: start, end: end))
            }
            return geoms
        }
    }

    /// Decode one delta-encoded polyline from raw bytes. `start` and `end`
    /// are byte offsets into `raw`; no allocation happens here beyond the
    /// returned `[(lat, lon)]` array.
    static func decodeGeom(
        _ raw: UnsafeRawBufferPointer,
        start: Int,
        end: Int
    ) throws -> [(lat: Double, lon: Double)] {
        if end <= start { return [] }
        guard end - start >= 8 else {
            throw SZRGError.truncated("geom header")
        }
        var cursor = RawCursor(base: raw, count: end, pos: start)
        let lon0 = try cursor.readI32()
        let lat0 = try cursor.readI32()
        var points: [(lat: Double, lon: Double)] = [(Double(lat0) / 1e7, Double(lon0) / 1e7)]
        points.reserveCapacity(8) // small buckets amortize; arrays grow as needed.
        var lonE7 = lon0
        var latE7 = lat0
        while cursor.pos < end {
            let dlon = Self.zigzagDecode(try cursor.readVarint())
            let dlat = Self.zigzagDecode(try cursor.readVarint())
            // A malformed varint can decode a delta outside Int32 range;
            // `Int32(_:)` would trap, so reject it as truncated instead.
            guard let dlonI = Int32(exactly: dlon), let dlatI = Int32(exactly: dlat) else {
                throw SZRGError.truncated("geom delta")
            }
            lonE7 &+= dlonI
            latE7 &+= dlatI
            points.append((Double(latE7) / 1e7, Double(lonE7) / 1e7))
        }
        return points
    }

    static func zigzagDecode(_ n: UInt64) -> Int64 {
        Int64(bitPattern: n >> 1) ^ -(Int64(bitPattern: n & 1))
    }

    /// True when some edge's straight segment (source node → target node)
    /// passes within `meters` of (lat, lon). Used only after the nearest
    /// JUNCTION was too far: graphs are contracted, so a long rural road is
    /// one edge whose interior has no node. O(edges), on that failure path
    /// only; equirectangular projection around the query point.
    public func hasEdgeSegment(within meters: Double, ofLat lat: Double, lon: Double) -> Bool {
        guard lat.isFinite, lon.isFinite, numNodes > 0 else { return false }
        let mPerDegLat = 111_195.0
        let mPerDegLon = mPerDegLat * cos(lat * .pi / 180)
        let limit2 = meters * meters
        @inline(__always) func project(_ i: Int) -> (Double, Double) {
            var dLon = lon - self.lon[i]
            if dLon > 180 { dLon -= 360 } else if dLon < -180 { dLon += 360 }
            return ((self.lat[i] - lat) * mPerDegLat, -dLon * mPerDegLon)
        }
        let window = meters / mPerDegLat * 1.5 + 1   // degrees; cheap reject
        for src in 0..<numNodes {
            let start = Int(adjOffsets[src]), end = Int(adjOffsets[src + 1])
            guard start >= 0, start <= end, end <= numEdges else { continue }
            for e in start..<end {
                let dst = Int(edgeTargets[e])
                guard dst < numNodes else { continue }
                // Skip edges whose endpoints are both far on the same side.
                let latA = self.lat[src], latB = self.lat[dst]
                if min(latA, latB) > lat + window || max(latA, latB) < lat - window { continue }
                let (ax, ay) = project(src), (bx, by) = project(dst)
                let dx = bx - ax, dy = by - ay
                let len2 = dx * dx + dy * dy
                var t = len2 > 0 ? -(ax * dx + ay * dy) / len2 : 0
                t = min(1, max(0, t))
                let px = ax + t * dx, py = ay + t * dy
                if px * px + py * py <= limit2 { return true }
            }
        }
        return false
    }

    /// Linear-scan nearest node by equirectangular squared distance — the
    /// same argmin as haversine at street-graph scales (the cos(lat)
    /// correction is hoisted out once), with no trig or sqrt per node.
    /// plan_driving_route calls this twice per request; if the plain scan
    /// still profiles hot on country-scale graphs, swap in a k-d tree.
    public func nearestNode(lat: Double, lon: Double) -> Int {
        var best = -1
        var bestD = Double.infinity
        let cosLat = cos(lat * .pi / 180)
        let lats = self.lat
        let lons = self.lon
        for i in 0..<numNodes {
            let dLat = lats[i] - lat
            // Wrap across the antimeridian: 179.9999 and -179.9995 are 60 m
            // apart, not 360° (Fiji, Chukotka, the Aleutians).
            var dLonDeg = abs(lons[i] - lon)
            if dLonDeg > 180 { dLonDeg = 360 - dLonDeg }
            let dLon = dLonDeg * cosLat
            let d = dLat * dLat + dLon * dLon
            if d < bestD { bestD = d; best = i }
        }
        return best
    }
}

// MARK: - Raw cursor over UnsafeRawBufferPointer

private struct RawCursor {
    let base: UnsafeRawBufferPointer
    let count: Int
    var pos: Int

    mutating func expectMagic(_ expected: [UInt8]) throws {
        guard pos + expected.count <= count else { throw SZRGError.truncated("magic") }
        for i in 0..<expected.count {
            if base[pos + i] != expected[i] {
                let actual = Array(base[pos..<pos + expected.count])
                throw SZRGError.badMagic(actual)
            }
        }
        pos += expected.count
    }

    mutating func advance(_ n: Int) throws {
        guard pos + n <= count else { throw SZRGError.truncated("advance") }
        pos += n
    }

    mutating func readU32() throws -> UInt32 {
        let end = pos + 4
        guard end <= count else { throw SZRGError.truncated("u32") }
        // Little-endian: base[0] is LSB.
        let v = UInt32(base[pos])
            | UInt32(base[pos + 1]) << 8
            | UInt32(base[pos + 2]) << 16
            | UInt32(base[pos + 3]) << 24
        pos = end
        return v
    }

    mutating func readI32() throws -> Int32 {
        Int32(bitPattern: try readU32())
    }

    mutating func readVarint() throws -> UInt64 {
        var shift: UInt64 = 0
        var result: UInt64 = 0
        while true {
            guard pos < count else { throw SZRGError.truncated("varint") }
            let b = base[pos]
            pos += 1
            result |= UInt64(b & 0x7F) << shift
            if (b & 0x80) == 0 { return result }
            shift += 7
            if shift >= 64 { throw SZRGError.truncated("varint too long") }
        }
    }
}

// MARK: - Great-circle distance

public func haversineMeters(_ lat1: Double, _ lon1: Double, _ lat2: Double, _ lon2: Double) -> Double {
    let R = 6_371_000.0
    let rlat1 = lat1 * .pi / 180
    let rlat2 = lat2 * .pi / 180
    let dlat = (lat2 - lat1) * .pi / 180
    let dlon = (lon2 - lon1) * .pi / 180
    let a = sin(dlat / 2) * sin(dlat / 2)
        + cos(rlat1) * cos(rlat2) * sin(dlon / 2) * sin(dlon / 2)
    return 2 * R * asin(min(1.0, sqrt(a)))
}
