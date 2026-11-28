// SPDX-License-Identifier: MIT
//
// In-process Swift service API. Apps that host a local LLM (Swift-Gemma4-Core,
// MLX-Swift-based apps, or anything else) can register a `ZimService` as the
// tool backend directly, without paying JSON-RPC encode/decode cost per call.
// For LAN / cross-process scenarios, wrap this with MCPZimServerKit instead.

import Foundation

public struct ArticleResult: Sendable {
    public let zim: String
    public let path: String
    public let title: String
    public let mimetype: String
    public let text: String
    public let bytes: Int
}

public struct SearchHitResult: Sendable {
    public let zim: String
    public let kind: ZimKind
    public let path: String
    public let title: String
    public let snippet: String
    public init(
        zim: String, kind: ZimKind, path: String,
        title: String, snippet: String
    ) {
        self.zim = zim
        self.kind = kind
        self.path = path
        self.title = title
        self.snippet = snippet
    }
}

public struct InventoryEntry: Sendable {
    public let name: String
    public let kind: ZimKind
    public let metadata: ZimMetadata
    public let hasRoutingData: Bool
}

public struct InventoryResult: Sendable {
    public let zims: [InventoryEntry]
    public let capabilities: [String]
}

public struct RouteRequest: Sendable {
    public let originLat: Double
    public let originLon: Double
    public let destLat: Double
    public let destLon: Double
    public let zim: String?
    public init(originLat: Double, originLon: Double, destLat: Double, destLon: Double, zim: String? = nil) {
        self.originLat = originLat
        self.originLon = originLon
        self.destLat = destLat
        self.destLon = destLon
        self.zim = zim
    }
}

/// Result of a `nearPlaces` scan. Carries the top-N nearest records AND
/// the overall subtype breakdown within the search radius, so the UI can
/// surface a summary like "20 cafes, 10 bars, 5 attractions" — and then
/// let the user drill into any of those categories — without re-scanning.
public struct NearPlacesResult: Sendable {
    public let totalInRadius: Int
    /// subtype (preferred) or kind (fallback) → count of records that
    /// fell inside the radius. Sorted descending is the caller's job.
    public let breakdown: [String: Int]
    public let results: [(place: Place, distanceMeters: Double)]
    /// True when the search was NOT performed in full: the map is too large
    /// to scan every record for a query with no specific kind, so an empty
    /// result means "not searched", not "nothing here". Callers must not
    /// report it as zero places.
    public let scanSkipped: Bool
    public init(totalInRadius: Int, breakdown: [String: Int], results: [(place: Place, distanceMeters: Double)],
                scanSkipped: Bool = false) {
        self.totalInRadius = totalInRadius
        self.breakdown = breakdown
        self.results = results
        self.scanSkipped = scanSkipped
    }
}

public enum ZimServiceError: Error, CustomStringConvertible {
    case unknownZim(String)
    case noStreetzim
    case outsideMapCoverage(String)
    case placeIndexUnavailable(String)
    case noMatch(String)
    case notFound(String)
    case noRoute
    /// A route endpoint lies outside the road network of the named map
    /// (the nearest road is implausibly far away, or the map's bbox excludes
    /// the point). Distinct from `.outsideMapCoverage`, whose wording is
    /// about searching for nearby places.
    case routeOutsideCoverage(String)

    public var description: String {
        switch self {
        case .unknownZim(let n): return "unknown zim \(n)"
        case .noStreetzim: return "no streetzim ZIM with routing data is loaded"
        case .outsideMapCoverage(let name):
            return "The search location is outside the coverage of the loaded map \(name). Load a map covering that area to search for nearby places."
        case .placeIndexUnavailable(let name):
            return "I couldn't read the nearby-place index in \(name). Check that the offline map is fully downloaded, then reload it and try again."
        case .noMatch(let q): return "could not resolve \(q)"
        case .notFound(let p): return "not found: \(p)"
        case .noRoute: return "no route found"
        case .routeOutsideCoverage(let name):
            return "That trip starts or ends outside the area covered by the loaded map \(name). Load a map that covers both places to get directions."
        }
    }
}

// So Siri/App Intents and `localizedDescription` show the readable text
// above rather than "The operation couldn't be completed (ZimServiceError …)".
extension ZimServiceError: LocalizedError {
    public var errorDescription: String? { description }
}

/// Cheap lat/lon rejection window for a radius scan, derived once so the
/// per-record test is two subtractions instead of haversine's six
/// transcendentals.
///
/// It must never reject a record `haversineMeters` would have accepted, so
/// every bound is derived from that exact function (sphere R = 6 371 000 m,
/// `d = 2R·asin(√a)`, `a = sin²(Δφ/2) + cos φ₁ cos φ₂ sin²(Δλ/2)`):
///
/// * Latitude — `sin²(Δφ/2) ≤ a ≤ sin²(d/2R)`, and both half-angles live in
///   [0, π/2] where sin is increasing, so `|Δφ| ≤ d/R` exactly. That is
///   `d / 111 194.9` degrees; dividing by 111 000 instead can only widen the
///   window.
/// * Longitude — `cos φ₁ cos φ₂ sin²(Δλ/2) ≤ a`, and once the latitude gate
///   has passed, both latitudes are within `Δφmax` of the centre, so
///   `√(cos φ₁ cos φ₂) ≥ cos(|centreLat| + Δφmax)`. Hence
///   `|sin(Δλ/2)| ≤ sin(d/2R) / cos(|centreLat| + Δφmax)`. When that ratio
///   reaches 1 — a window touching a pole, or a radius near half the globe —
///   longitude is unconstrained and the gate turns itself off.
///
/// Both gates fail open: a NaN/absurd radius or coordinate compares false and
/// falls through to the haversine, which decides as it always did.
struct RadiusBoundingBox {
    private let centerLat: Double
    private let centerLon: Double
    private let maxLatDelta: Double
    private let maxLonDelta: Double

    init(centerLat: Double, centerLon: Double, radiusMeters: Double) {
        var latDelta = Double.infinity
        var lonDelta = Double.infinity
        // 111 000 < the sphere's 111 194.9 m per degree of latitude, so this
        // over-estimates Δφmax rather than under-estimating it.
        let degrees = radiusMeters / 111_000.0
        if degrees.isFinite, degrees >= 0, degrees < 180 {
            latDelta = degrees
            let worstLat = min(90.0, abs(centerLat) + degrees)
            let cosWorst = cos(worstLat * .pi / 180)
            let halfChord = sin(radiusMeters / (2 * 6_371_000.0))
            // `degrees < 180` keeps radiusMeters/(2R) inside sin's increasing
            // branch, so halfChord is a genuine bound and not a fold-back.
            if cosWorst > 1e-9, halfChord.isFinite, halfChord >= 0 {
                let ratio = halfChord / cosWorst
                if ratio < 1 {
                    // A hair of slack absorbs libm rounding in sin/asin — the
                    // window may only ever be too wide.
                    lonDelta = 2 * asin(ratio) * 180 / .pi * 1.000_001
                }
            }
        }
        self.centerLat = centerLat
        self.centerLon = centerLon
        self.maxLatDelta = latDelta
        self.maxLonDelta = lonDelta
    }

    @inline(__always)
    func mayBeWithin(lat: Double, lon: Double) -> Bool {
        if abs(lat - centerLat) > maxLatDelta { return false }
        // Antimeridian: two points a degree apart across ±180 differ by ~359
        // in raw longitude, and rejecting them would drop real in-radius hits.
        var deltaLon = abs(lon - centerLon)
        if deltaLon > 180 { deltaLon = 360 - deltaLon }
        return !(deltaLon > maxLonDelta)
    }
}

/// Host-facing service. Concrete implementations live in-app; MCPZimServerKit
/// adapts this interface to JSON-RPC.
public protocol ZimService: Sendable {
    func inventory() async throws -> InventoryResult
    func search(query: String, limit: Int, kind: ZimKind?) async throws -> [SearchHitResult]
    func article(path: String, zim: String?) async throws -> ArticleResult
    func articleSections(path: String, zim: String?) async throws -> (zim: String, title: String, sections: [ArticleSection])
    func articleSection(path: String, section: String, zim: String?) async throws -> (zim: String, title: String, section: ArticleSection)
    func articleByTitle(title: String, zim: String?, section: String?) async throws -> (zim: String, path: String, title: String, section: ArticleSection)
    func mainPage(zim: String?) async throws -> [ArticleResult]

    // Streetzim-only. Implementations may throw `.noStreetzim` if unavailable;
    // MCPZimServerKit uses those throws to decide whether to register the tool.
    func planDrivingRoute(_ req: RouteRequest) async throws -> Route
    func geocode(query: String, limit: Int, zim: String?, kinds: [String]?) async throws -> [Place]
    func nearPlaces(lat: Double, lon: Double, radiusKm: Double, limit: Int, kinds: [String]?, zim: String?, hasWiki: Bool) async throws -> NearPlacesResult
    func nearNamedPlace(place: String, radiusKm: Double, limit: Int, kinds: [String]?, zim: String?) async throws -> (resolved: Place, result: NearPlacesResult)
    func zimInfo(zim: String?) async throws -> [[String: Any]]
    func routeFromPlaces(origin: String, destination: String, zim: String?) async throws -> (resolved: (origin: Place, destination: Place), route: Route, zimUsed: String?)
}

/// Default pure-Swift implementation. Constructed from a list of `ZimReader`s
/// supplied by the host app — the reader implementations are where libzim
/// (via CoreKiwix.xcframework or a pure-Swift port) actually lives.
public actor DefaultZimService: ZimService {
    private let readers: [(name: String, reader: ZimReader)]
    private var graphs: [String: SZRGGraph] = [:]
    private var spatialGraphs: [String: SpatialGraph] = [:]
    private var chunks: [String: [String: [[String: Any]]]] = [:]
    /// LRU bookkeeping for `chunks` (most-recently-used last) plus the total
    /// record count currently pinned. The cache used to be unbounded — every
    /// prefix a session's geocode/nearPlaces calls ever touched stayed
    /// resident forever, the exact monotonic growth observed jetsamming the
    /// app at 5.4 GB RSS. Eviction keeps repeat-query speed while bounding
    /// the pin to one full-scan's worth of records.
    private var chunkLRU: [(zim: String, prefix: String)] = []
    private var cachedChunkRecords = 0
    /// Raw search shards, byte-budgeted separately from decoded category chunks.
    private struct LeafKey: Hashable {
        let zim: String
        let leaf: String
    }
    private var leafChunks: [LeafKey: Data] = [:]
    private var leafLRU: [LeafKey] = []
    private var cachedLeafBytes = 0
    private var manifests: [String: [String: Int]] = [:]
    /// zim → parsed category-index/manifest.json.
    private var categoryManifests: [String: [String: Any]] = [:]
    /// zim → parsed `search-data/manifest.json` (leaves, sub_chunks, char
    /// paths, word rule), absent when the ZIM ships none.
    private var searchManifests: [String: StreetzimSearch.Manifest] = [:]
    /// Cached streetzim bbox (minLat, minLon, maxLat, maxLon), loaded
    /// lazily from `streetzim-meta.json`. `nil` entry means "tried and
    /// the file wasn't there" — older streetzims don't ship the meta.
    private var bboxes: [String: (minLat: Double, minLon: Double, maxLat: Double, maxLon: Double)?] = [:]
    /// Last few article bodies + parsed sections — see `ArticleCache`.
    private let articleCache = ArticleCache()
    /// Search-snippet LRU: one rendered lead line per (zim, path,
    /// maxChars). Search over-fetches candidates (limit×2 per variant)
    /// and the title / FTS / kind-fallback passes overlap heavily
    /// within a turn, so the same lead was stripped many times per
    /// query. Values are ≤ maxChars characters — the whole cache is
    /// bytes, not MB.
    private var snippetCache: [String: String] = [:]
    private var snippetLRU: [String] = []
    private static let maxCachedSnippets = 64

    /// Optional log sink the host sets to surface slow-step progress in the
    /// UI debug pane. Thread-safe on the actor.
    public var logger: (@Sendable (String) -> Void)?

    public init(readers: [(name: String, reader: ZimReader)]) {
        self.readers = readers
    }

    public func setLogger(_ logger: (@Sendable (String) -> Void)?) {
        self.logger = logger
    }

    /// Pre-load the routing graph + search manifest for every loaded
    /// streetzim, off the hot path. The first "directions to X" query
    /// otherwise pays a ~1.2 s graph.bin read+parse — call this at
    /// app start so that cost lands while the user is still reading
    /// the empty-state. Safe to call multiple times; each graph load
    /// is cached after the first hit.
    public func prewarmStreetzims() async {
        for pair in streetzimReaders {
            _ = try? loadManifest(pair: pair)
            _ = try? loadGraph(pair: pair)
        }
    }

    private func log(_ msg: String) {
        logger?(msg)
    }

    /// Defence-in-depth guard on the streetzim `w` record field.
    ///
    /// Contract: `w` is a Wikipedia tag (`en:HP_Garage`,
    /// `fr:Tour_Eiffel`), never a URL. A pre-fa6208b bug in
    /// streetzim's Overture-places enrichment wrote POI website URLs
    /// into `w` for any POI that had no OSM wiki tag. Every
    /// downstream consumer (`articleByTitle`, `near_places(hasWiki)`,
    /// the `"wikipedia"` field we forward to the LLM) treats that
    /// value as a title-shaped tag — a URL there mismatches the tag
    /// parser, makes `has_wiki` queries false-positive the record,
    /// and ultimately drops the excerpt silently.
    ///
    /// streetzim has been fixed (field renamed to `ws`), but an
    /// older ZIM file left on a user's device would still carry the
    /// collision. Strip any value that contains `://` at ingest so
    /// those stale records degrade gracefully to "no wiki tag" instead
    /// of misbehaving. Everything that's not URL-shaped — plain
    /// titles, language-prefixed tags, underscored or spaced —
    /// passes through unchanged.
    static func sanitizedWikiTag(_ raw: String?) -> String? {
        guard let raw, !raw.isEmpty else { return nil }
        if raw.contains("://") { return nil }
        return raw
    }

    private func timed<T>(_ label: String, _ block: () throws -> T) rethrows -> T {
        let t0 = Date()
        let memBefore = Double(MemoryStats.physFootprintBytes()) / 1_048_576
        let result = try block()
        let dt = Date().timeIntervalSince(t0)
        let memAfter = Double(MemoryStats.physFootprintBytes()) / 1_048_576
        log(String(format: "%@ · %.2fs · Δmem=%+.1f MB", label, dt, memAfter - memBefore))
        return result
    }

    private var streetzimReaders: [(name: String, reader: ZimReader)] {
        readers.filter { $0.reader.kind == .streetzim && $0.reader.hasRoutingData }
    }

    public func inventory() -> InventoryResult {
        let entries = readers.map { pair in
            InventoryEntry(
                name: pair.name,
                kind: pair.reader.kind,
                metadata: pair.reader.metadata,
                hasRoutingData: pair.reader.hasRoutingData
            )
        }
        var caps: Set<String> = []
        if !readers.isEmpty {
            caps.formUnion(["search", "get_article", "list_libraries"])
        }
        if readers.contains(where: { [.wikipedia, .mdwiki, .generic].contains($0.reader.kind) }) {
            caps.insert("encyclopedia")
        }
        if readers.contains(where: { $0.reader.kind == .mdwiki }) { caps.insert("medical") }
        if readers.contains(where: { $0.reader.kind == .wikipedia }) { caps.insert("general_knowledge") }
        if !streetzimReaders.isEmpty {
            caps.formUnion(["plan_route", "geocode", "maps"])
        }
        return InventoryResult(zims: entries, capabilities: caps.sorted())
    }

    public func search(query: String, limit: Int, kind: ZimKind?) async throws -> [SearchHitResult] {
        // Natural-language queries ("origin of pizza", "why is plasma
        // important") score poorly on libzim's bare BM25 — we see
        // `Pizza Hut` and Wikipedia admin pages at the top instead of
        // `History of pizza` / `Plasma (physics)`. Fix by running
        // several passes and merging:
        //   1. Title-suggest on the keyword core.
        //   2. FTS on each query variant (reformulated phrasings).
        // Title hits go first so the semantic reranker (applied
        // downstream in ChatSession) has better candidates to pick
        // from. Wikipedia-namespace noise pages are filtered out.
        let variants = Self.queryVariants(of: query)
        let keywordQuery = Self.keywordCore(of: query)
        let overfetch = max(limit * 2, 10)
        // Interleave across archives, in tiers. Filling sequentially let
        // whichever archive the directory listing returned first take every
        // slot, so with Wikipedia + mdwiki loaded only one was searched.
        // But a second archive's full-text body hits must not outrank the
        // first archive's title hits, so:
        //   1. title hits of every article archive, round-robin;
        //   2. full-text hits, round-robin — only searched if tier 1 left
        //      slots open (the early exit of perf fix B8);
        //   3. map archives, only if slots remain after the article ones.
        // Snippets are rendered only for the hits kept.
        typealias Candidate = (zim: String, reader: ZimReader, path: String, title: String)
        let eligible = readers.filter { kind == nil || $0.reader.kind == kind }
        let articleArchives = eligible.filter { $0.reader.kind != .streetzim }
        let mapArchives = eligible.filter { $0.reader.kind == .streetzim }
        var seen = Set<String>()
        var picked: [Candidate] = []

        func hits(_ pair: (name: String, reader: ZimReader), _ batch: [ZimSearchHit]) -> [Candidate] {
            batch.compactMap { h in
                guard !Self.isNoisePath(h.path),
                      !seen.contains("\(pair.name)\t\(h.path)") else { return nil }
                return (pair.name, pair.reader, h.path, h.title)
            }
        }
        func roundRobin(_ lists: [[Candidate]]) {
            var round = 0
            while picked.count < limit {
                var took = false
                for list in lists where round < list.count {
                    let c = list[round]
                    if seen.insert("\(c.zim)\t\(c.path)").inserted {
                        picked.append(c)
                        if picked.count >= limit { return }
                    }
                    took = true
                }
                if !took { return }
                round += 1
            }
        }
        func titleTier(_ archives: [(name: String, reader: ZimReader)]) {
            roundRobin(archives.map { pair in
                hits(pair, (try? pair.reader.searchTitles(query: keywordQuery, limit: overfetch)) ?? [])
            })
        }
        func fullTextTier(_ archives: [(name: String, reader: ZimReader)]) {
            for variant in variants where picked.count < limit {
                roundRobin(archives.map { pair in
                    hits(pair, (try? pair.reader.search(query: variant, limit: overfetch)) ?? [])
                })
            }
        }
        titleTier(articleArchives)
        if picked.count < limit { fullTextTier(articleArchives) }
        if picked.count < limit, !mapArchives.isEmpty {
            titleTier(mapArchives)
            if picked.count < limit { fullTextTier(mapArchives) }
        }
        return picked.map { c in
            SearchHitResult(
                zim: c.zim, kind: c.reader.kind, path: c.path, title: c.title,
                snippet: leadSnippet(from: c.reader, zim: c.zim, path: c.path, maxChars: 220))
        }
    }

    /// Generate a couple of reformulated variants for natural-language
    /// queries so we can union the BM25 result sets. Empirically:
    ///   "origin of pizza" → ["origin of pizza", "pizza history", "pizza"]
    ///   "why is plasma important" → ["why is plasma important", "plasma", "plasma physics"]
    /// Keep the original first so the reranker still has the raw
    /// keyword signal.
    private static func queryVariants(of q: String) -> [String] {
        var out: [String] = [q]
        let lower = q.lowercased()
        func push(_ s: String) {
            let t = s.trimmingCharacters(in: .whitespacesAndNewlines)
            if !t.isEmpty, !out.contains(t) { out.append(t) }
        }
        // "origin(s) of X" / "history of X" → "X history"
        if let m = lower.range(of: #"^(?:origin|origins|history)\s+of\s+(?:the\s+)?(.+)$"#,
                               options: .regularExpression) {
            let tail = String(lower[m]).replacingOccurrences(
                of: #"^(?:origin|origins|history)\s+of\s+(?:the\s+)?"#,
                with: "", options: .regularExpression
            )
            push(tail + " history")
            push(tail)
        }
        // "why is X (important|useful|significant)" / "how does X work" / "what is X"
        if let m = lower.range(of: #"^(?:why\s+is|how\s+does|what\s+is)\s+(.+?)(?:\s+(?:important|useful|significant|work|used\s+for))?$"#,
                               options: .regularExpression) {
            let inner = String(lower[m])
                .replacingOccurrences(of: #"^(?:why\s+is|how\s+does|what\s+is)\s+"#,
                                      with: "", options: .regularExpression)
                .replacingOccurrences(of: #"\s+(?:important|useful|significant|work|used\s+for)$"#,
                                      with: "", options: .regularExpression)
            push(inner)
        }
        // Always include a bare keyword-core fallback.
        let core = Self.keywordCore(of: q)
        if core != q { push(core) }
        return out
    }

    /// Strip Wikipedia's namespace pages (AfD, reference desk, etc.)
    /// — the search index happily returns them and they push real
    /// encyclopedic articles off the top.
    private static func isNoisePath(_ path: String) -> Bool {
        if path.hasPrefix("Wikipedia:") { return true }
        if path.hasPrefix("Wikipedia%3A") { return true }
        if path.hasPrefix("User:") { return true }
        if path.hasPrefix("Talk:") { return true }
        if path.hasPrefix("Help:") { return true }
        if path.hasPrefix("Portal:") { return true }
        if path.hasPrefix("Category:") { return true }
        if path.hasPrefix("Template:") { return true }
        if path.hasPrefix("File:") { return true }
        if path.hasPrefix("Special:") { return true }
        return false
    }

    /// Strip stopwords + common question prefixes so natural-language
    /// queries survive the title index. "origin of pizza" → "pizza
    /// origin"; "why is plasma important" → "plasma important"; "what
    /// is aspirin used for" → "aspirin used". Order-preserving.
    private static func keywordCore(of q: String) -> String {
        let stop: Set<String> = [
            "the", "a", "an", "and", "or", "of", "is", "are", "was",
            "were", "be", "been", "to", "for", "in", "on", "at",
            "with", "about", "why", "what", "how", "when", "where",
            "which", "who", "does", "do", "did", "can", "could",
            "would", "should", "me", "my", "i", "you", "your",
            "its", "it", "as", "by", "this", "that", "these", "those",
            "tell", "give", "show",
        ]
        let lowered = q.lowercased()
        let tokens = lowered.split(whereSeparator: { !$0.isLetter && !$0.isNumber })
        let kept = tokens.filter { !stop.contains(String($0)) }
        let core = kept.joined(separator: " ").trimmingCharacters(in: .whitespaces)
        return core.isEmpty ? q : core
    }

    /// Grab the opening of an article body and collapse it to a
    /// single plain-text line. Used to populate search snippets —
    /// keeps the model from picking a tangentially-named hit.
    private func leadSnippet(from reader: ZimReader, zim: String, path: String, maxChars: Int) -> String {
        let cacheKey = "\(zim)\t\(path)\t\(maxChars)"
        if let cached = snippetCache[cacheKey] {
            touchSnippet(cacheKey)
            return cached
        }
        let snippet = renderLeadSnippet(from: reader, path: path, maxChars: maxChars)
        cacheSnippet(cacheKey, snippet)
        return snippet
    }

    private func renderLeadSnippet(from reader: ZimReader, path: String, maxChars: Int) -> String {
        guard let entry = try? reader.read(path: path) else { return "" }
        // Lead-only fast path: the lead lives before the first <h2>/<h3>,
        // so strip just that prefix instead of parsing (and strip-HTMLing)
        // EVERY section of the body — this runs per candidate hit on the
        // search hot path (overfetch ≈ limit×2 per variant).
        var lead = Self.leadPrefixHTML(of: entry.content)
            .map(ArticleSections.leadText(fromLeadHTML:)) ?? ""
        if lead.isEmpty {
            // No prose before the first heading (or undecodable prefix):
            // fall back to the bounded full parse, whose first section is
            // then the first named one — matching the pre-fast-path output.
            guard let html = String(data: entry.content, encoding: .utf8)
            else { return "" }
            let cap = 64 * 1024
            let head = html.count > cap ? String(html.prefix(cap)) : html
            lead = ArticleSections.parse(html: head).first?.text ?? ""
        }
        if lead.isEmpty { return "" }
        let singleLine = lead
            .replacingOccurrences(of: "\n", with: " ")
            .replacingOccurrences(of: "  ", with: " ")
        if singleLine.count <= maxChars { return singleLine }
        return String(singleLine.prefix(maxChars)) + "…"
    }

    /// Raw-UTF-8 scan for the first `<h2`/`<h3`, returning the decoded
    /// prefix before it (capped — a `maxChars`-sized snippet never needs
    /// more). Nil when the prefix isn't valid UTF-8.
    static func leadPrefixHTML(of content: Data, capBytes: Int = 64 * 1024) -> String? {
        content.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> String? in
            let bytes = raw.bindMemory(to: UInt8.self)
            let limit = min(bytes.count, capBytes)
            var cut = limit
            if limit >= 3 {
                let lt = UInt8(ascii: "<")
                for i in 0..<(limit - 2) where bytes[i] == lt {
                    let tag = bytes[i + 1] | 0x20   // ASCII lowercase
                    guard tag == UInt8(ascii: "h"),
                          bytes[i + 2] == UInt8(ascii: "2")
                              || bytes[i + 2] == UInt8(ascii: "3")
                    else { continue }
                    cut = i
                    break
                }
            }
            // Never split a multi-byte UTF-8 sequence at the byte cap.
            while cut > 0, cut < bytes.count, bytes[cut] & 0xC0 == 0x80 {
                cut -= 1
            }
            guard cut > 0 else { return "" }
            return String(bytes: bytes[0..<cut], encoding: .utf8)
        }
    }

    private func touchSnippet(_ key: String) {
        guard let idx = snippetLRU.firstIndex(of: key),
              idx != snippetLRU.count - 1
        else { return }
        snippetLRU.append(snippetLRU.remove(at: idx))
    }

    private func cacheSnippet(_ key: String, _ snippet: String) {
        if snippetCache.updateValue(snippet, forKey: key) == nil {
            snippetLRU.append(key)
            while snippetLRU.count > Self.maxCachedSnippets {
                snippetCache.removeValue(forKey: snippetLRU.removeFirst())
            }
        } else {
            touchSnippet(key)
        }
    }

    public func article(path: String, zim: String?) async throws -> ArticleResult {
        let targets = readers.filter { zim == nil || $0.name == zim }
        if targets.isEmpty { throw ZimServiceError.unknownZim(zim ?? "<any>") }
        for pair in targets {
            if let cached = await cachedArticle(pair: pair, path: path) {
                return ArticleResult(
                    zim: pair.name,
                    path: cached.path,
                    title: cached.title,
                    mimetype: cached.mimetype,
                    text: cached.html,
                    bytes: cached.bytes
                )
            }
        }
        throw ZimServiceError.notFound(path)
    }

    /// Cache-through read of one article body; nil when `path` isn't
    /// in this reader.
    private func cachedArticle(
        pair: (name: String, reader: ZimReader), path: String
    ) async -> ArticleCache.Entry? {
        if let hit = await articleCache.entry(zim: pair.name, path: path) {
            return hit
        }
        guard let entry = try? pair.reader.read(path: path) else { return nil }
        let stored = ArticleCache.Entry(
            path: entry.path,
            title: entry.title,
            mimetype: entry.mimetype,
            html: String(data: entry.content, encoding: .utf8) ?? "",
            bytes: entry.content.count,
            sections: nil
        )
        await articleCache.store(zim: pair.name, path: path, entry: stored)
        return stored
    }

    /// Parsed sections for an already-fetched body, reusing (and
    /// back-filling) the article cache — so a fetch+parse pair like
    /// `sectionsByTitle` costs one read and one parse instead of two
    /// of each.
    private func cachedSections(zim: String, path: String, html: String) async -> [ArticleSection] {
        if let cached = await articleCache.entry(zim: zim, path: path)?.sections {
            return cached
        }
        let sections = ArticleSections.parse(html: html)
        await articleCache.setSections(sections, zim: zim, path: path)
        return sections
    }

    /// Parse an article into ordered sections and return their
    /// titles (ready to be shown to the user or to the model before
    /// asking it to pick sections to read).
    public func articleSections(path: String, zim: String?) async throws -> (zim: String, title: String, sections: [ArticleSection]) {
        let article = try await article(path: path, zim: zim)
        let sections = await cachedSections(zim: article.zim, path: path, html: article.text)
        return (article.zim, article.title, sections)
    }

    /// Fetch just one section of an article. Keeps prompts tiny and
    /// KV-cache allocation predictable regardless of how large the
    /// underlying article is.
    public func articleSection(path: String, section: String, zim: String?) async throws -> (zim: String, title: String, section: ArticleSection) {
        let parsed = try await articleSections(path: path, zim: zim)
        guard let hit = ArticleSections.find(section, in: parsed.sections) else {
            throw ZimServiceError.notFound("section \"\(section)\" in \(path)")
        }
        return (parsed.zim, parsed.title, hit)
    }

    /// Look up a Wikipedia-family article by title. Accepts both a
    /// bare title ("HP Garage") and the OSM-style wiki tag
    /// ("en:HP Garage") that the streetzim stores on each POI.
    /// Searches the ZIM's title index (libzim `suggestTitles`) which
    /// handles redirects and approximate matches. Default `section`
    /// is "lead" — a reasonable summary.
    /// Capitalise the first letter of each space-separated word,
    /// preserving the case of all non-initial letters. Used by
    /// `articleByTitle` to build Title Case direct-path candidates
    /// without running through `String.capitalized` (which lowercases
    /// interior letters and breaks acronyms like "iPhone" → "Iphone").
    static func wordCapitalize(_ s: String) -> String {
        s.split(separator: " ", omittingEmptySubsequences: false)
            .map { w -> String in
                guard let first = w.first else { return String(w) }
                return String(first).uppercased() + w.dropFirst()
            }
            .joined(separator: " ")
    }

    private static let wikipediaLanguagePrefixes: Set<String> = [
        "ar", "cs", "da", "de", "el", "en", "es", "fi", "fr", "he",
        "hi", "hu", "id", "it", "ja", "ko", "nl", "no", "pl", "pt",
        "ro", "ru", "sv", "th", "tr", "uk", "vi", "zh",
    ]

    public func articleByTitle(title: String, zim: String?, section: String? = "lead")
        async throws -> (zim: String, path: String, title: String, section: ArticleSection)
    {
        try await lookupArticleTitle(title: title, zim: zim, section: section,
                                     allowLeadingArticleRetry: true)
    }

    private func lookupArticleTitle(title: String, zim: String?, section: String?,
                                    allowLeadingArticleRetry: Bool)
        async throws -> (zim: String, path: String, title: String, section: ArticleSection)
    {
        // Strip language prefix if present (e.g. "en:HP Garage" → "HP Garage").
        let cleanedTitle: String = {
            if let r = title.range(of: ":"), r.lowerBound != title.startIndex {
                let prefix = String(title[..<r.lowerBound])
                // Strip only a known lowercase Wikipedia language tag. A
                // generic 2–3 letter rule corrupts legitimate titles such as
                // "TV: The Movie" and "US: The Book".
                if Self.wikipediaLanguagePrefixes.contains(prefix) {
                    return String(title[r.upperBound...])
                }
            }
            return title
        }()
        // Wikipedia titles in OSM use underscores for spaces; libzim
        // suggest accepts either, but let's also prepare a spaced form.
        let withSpaces = cleanedTitle.replacingOccurrences(of: "_", with: " ")

        // Candidate readers — Wikipedia-family for the full article set,
        // plus any streetzim that bundled the article inline. A streetzim
        // copy matters OFFLINE: kiwix can't deep-link across ZIMs, so a
        // streetzim that wants narratable articles carries its own at
        // `wiki-article/<Title>` (streetzim --bundle-wiki-articles, option B).
        let candidates: [(name: String, reader: ZimReader)] = readers.filter { pair in
            guard pair.reader.kind == .wikipedia || pair.reader.kind == .mdwiki else { return false }
            if let zim, pair.name != zim { return false }
            return true
        }
        let bundled: [(name: String, reader: ZimReader)] = readers.filter { pair in
            guard pair.reader.kind == .streetzim else { return false }
            if let zim, pair.name != zim { return false }
            return true
        }
        guard !candidates.isEmpty || !bundled.isEmpty else {
            throw ZimServiceError.notFound("no Wikipedia or streetzim article ZIM loaded")
        }

        // Wikipedia ZIMs store articles at predictable paths derived
        // from the title — usually `A/Title_With_Underscores` (classic
        // Kiwix layout) or just `Title_With_Underscores`. Since the
        // OSM `wikipedia=` tag is the actual Wikipedia article title,
        // we can go directly from tag → path without an index lookup.
        // Two orders of magnitude faster than `searchTitles` and
        // guaranteed to hit the exact article (no fuzzy-match drift).
        // Fall back to `searchTitles` only if every direct-path
        // variant misses.
        let underscored = withSpaces.replacingOccurrences(of: " ", with: "_")
        // Wikipedia canonicalises article paths in Title Case
        // (`A/North_Korea`, not `A/north_korea`). Voice input and the
        // lowercase fast-path titles both miss the raw-case paths, and
        // the `searchTitles` suggester fallback below is slower + has
        // been observed to miss on big ZIMs. Try Title Case variants
        // up-front so "north korea" still resolves without paying the
        // suggester round-trip.
        let titleCased = Self.wordCapitalize(withSpaces)
        let titleCasedUnderscored = titleCased.replacingOccurrences(of: " ", with: "_")
        let titleForms = [underscored, withSpaces, titleCasedUnderscored, titleCased]
        // Wikipedia/mdwiki store at `A/<Title>` (classic Kiwix) or bare
        // `<Title>`; a streetzim option-B bundle stores at
        // `wiki-article/<Title>`.
        var wikiPaths: [String] = []
        for t in titleForms { wikiPaths.append("A/\(t)"); wikiPaths.append(t) }
        let bundlePaths = titleForms.map { "wiki-article/\($0)" }

        // Probe Wikipedia/mdwiki first (complete + current), then any
        // streetzim-bundled copy. Identical parse/return path for both.
        let probes = candidates.map { ($0, wikiPaths) } + bundled.map { ($0, bundlePaths) }
        for (pair, pathSet) in probes {
            for candidate in pathSet {
                if let entry = await cachedArticle(pair: pair, path: candidate) {
                    let sections = await cachedSections(
                        zim: pair.name, path: candidate, html: entry.html)
                    let wantSection = section ?? "lead"
                    let found = ArticleSections.find(wantSection, in: sections)
                        ?? sections.first
                    guard let sec = found else {
                        throw ZimServiceError.notFound("no sections in \(candidate)")
                    }
                    return (pair.name, candidate, entry.title, sec)
                }
            }
        }
        // Fallback: fuzzy title suggest. Handles redirects, title
        // drift, minor casing differences — slower but catches the
        // cases the direct path missed.
        for pair in candidates {
            if let hit = (try? pair.reader.searchTitles(query: withSpaces, limit: 12))?
                .first(where: { EntityResolutionPolicy.sameTitle($0.title, withSpaces) }) {
                let parsed = try await articleSections(path: hit.path, zim: pair.name)
                let wantSection = section ?? "lead"
                let found = ArticleSections.find(wantSection, in: parsed.sections)
                    ?? parsed.sections.first
                guard let sec = found else {
                    throw ZimServiceError.notFound("no sections in \(hit.path)")
                }
                return (parsed.zim, hit.path, parsed.title, sec)
            }
        }
        // Spoken requests often prepend a grammatical article. Preserve an
        // actual title beginning with "The" by trying it FIRST; only an exact
        // miss may retry without that prefix. Never fuzzy-open another entity.
        let trimmed = withSpaces.trimmingCharacters(in: .whitespacesAndNewlines)
        if allowLeadingArticleRetry, trimmed.lowercased().hasPrefix("the ") {
            return try await lookupArticleTitle(title: String(trimmed.dropFirst(4)),
                zim: zim, section: section, allowLeadingArticleRetry: false)
        }
        throw ZimServiceError.notFound("title \"\(cleanedTitle)\" not found in any Wikipedia ZIM")
    }

    public func mainPage(zim: String?) async throws -> [ArticleResult] {
        var out: [ArticleResult] = []
        for pair in readers {
            if let zim, pair.name != zim { continue }
            if let entry = try? pair.reader.readMainPage() {
                out.append(ArticleResult(
                    zim: pair.name,
                    path: entry.path,
                    title: entry.title,
                    mimetype: entry.mimetype,
                    text: String(data: entry.content, encoding: .utf8) ?? "",
                    bytes: entry.content.count
                ))
            }
        }
        return out
    }

    /// Farthest a request coordinate may be from the graph node it snaps to.
    /// Without a limit, a GPS fix outside the map snaps to the map's nearest
    /// edge node and the reply is a confident route that starts somewhere
    /// the user is not. 25 km tolerates rural roads and coarse geocodes.
    static let maxRouteSnapMeters = 25_000.0

    public func planDrivingRoute(_ req: RouteRequest) async throws -> Route {
        let candidates = routeCandidates(for: req)
        guard !candidates.isEmpty else {
            if streetzimReaders.isEmpty { throw ZimServiceError.noStreetzim }
            // Every loaded map declares a bbox and none covers both ends.
            throw ZimServiceError.routeOutsideCoverage(streetzimReaders[0].name)
        }
        var lastError: Error = ZimServiceError.noRoute
        var sawBothEndsOnAMap = false
        for pair in candidates {
            // aStar returns nil when cancelled; don't load the next map's
            // graph (cached for the session) for a turn the user stopped.
            try Task.checkCancellation()
            do {
                return try await planDrivingRoute(req, on: pair)
            } catch ZimServiceError.routeOutsideCoverage(let name) {
                log("plan_driving_route: endpoints outside \(name); trying next map")
                // "No road between them" from a map that had both ends is
                // the truer answer than a later map's "outside coverage".
                if !sawBothEndsOnAMap { lastError = ZimServiceError.routeOutsideCoverage(name) }
            } catch ZimServiceError.noRoute where candidates.count > 1 {
                // Both ends on this map but not connected (an island, a
                // fragment): another covering map may still join them.
                log("plan_driving_route: no route on \(pair.name); trying next map")
                sawBothEndsOnAMap = true
                lastError = ZimServiceError.noRoute
            }
        }
        throw lastError
    }

    /// Maps to try for a route, best first. A pinned, loaded streetzim is
    /// used alone. Otherwise maps whose bbox holds both endpoints come
    /// first, then maps that declare no bbox; a map whose bbox excludes an
    /// endpoint is skipped without loading its (possibly huge) graph.
    private func routeCandidates(for req: RouteRequest) -> [(name: String, reader: ZimReader)] {
        let all = streetzimReaders
        if let name = req.zim, !name.isEmpty {
            if let match = all.first(where: { $0.name == name }) { return [match] }
            log("ignoring zim='\(name)' for plan_driving_route (no matching streetzim loaded)")
        }
        var covering: [(name: String, reader: ZimReader)] = []
        var unknown: [(name: String, reader: ZimReader)] = []
        // Pad each bbox by the snap tolerance: a user just past a map's edge
        // (a border, a bridge, a ferry queue) is still routable on it, as
        // the snap check would accept, and a tight bbox must not refuse them.
        func padded(_ box: (minLat: Double, minLon: Double, maxLat: Double, maxLon: Double))
            -> (minLat: Double, minLon: Double, maxLat: Double, maxLon: Double)
        {
            let dLat = Self.maxRouteSnapMeters / 111_000
            let midLat = (box.minLat + box.maxLat) / 2
            let dLon = dLat / max(0.01, cos(min(89, abs(midLat)) * .pi / 180))
            return (box.minLat - dLat, box.minLon - dLon, box.maxLat + dLat, box.maxLon + dLon)
        }
        for pair in all {
            guard let raw = loadBBox(pair: pair) else { unknown.append(pair); continue }
            let box = padded(raw)
            if bboxContains(box, lat: req.originLat, lon: req.originLon),
               bboxContains(box, lat: req.destLat, lon: req.destLon) {
                covering.append(pair)
            }
        }
        return covering + unknown
    }

    private func planDrivingRoute(
        _ req: RouteRequest, on pair: (name: String, reader: ZimReader)
    ) async throws -> Route {
        // Measured to the nearest junction (graph node). A point on a long
        // junction-free rural road can therefore be refused; routing it from
        // that far junction instead would report a wrong trip, which is
        // worse than an honest refusal.
        func checkSnap(origin o: (lat: Double, lon: Double),
                       destination d: (lat: Double, lon: Double)) throws {
            let originGap = haversineMeters(req.originLat, req.originLon, o.lat, o.lon)
            let destGap = haversineMeters(req.destLat, req.destLon, d.lat, d.lon)
            guard originGap <= Self.maxRouteSnapMeters, destGap <= Self.maxRouteSnapMeters else {
                log("plan_driving_route: nearest roads in \(pair.name) are \(Int(originGap)) m / \(Int(destGap)) m from the endpoints")
                throw ZimServiceError.routeOutsideCoverage(pair.name)
            }
        }
        // Spatial (SZCI/SZRC) ZIMs — built with --spatial-chunk-scale, what
        // streetzim's production builds ship, and the only layout whose
        // routing graph fits a large country in mobile RAM — have no
        // monolithic graph.bin. Route via the async cell-based A* and the
        // viewer worker's strategy chain. `cachedSpatialGraph` returns nil for
        // ordinary monolithic ZIMs, which fall through to the sync path.
        // Both layouts snap by streetzim's rules (car-usable vertices, the
        // forward-reach shortlist, the one-way-sink rule for destinations).
        if let spatial = try cachedSpatialGraph(for: pair) {
            let index = spatial.index
            let origin = await nearestNodeSpatial(graph: spatial, lat: req.originLat,
                                                  lon: req.originLon, mode: .origin)
            let goal = await nearestNodeSpatial(graph: spatial, lat: req.destLat,
                                                lon: req.destLon, mode: .destination)
            try Task.checkCancellation()
            guard origin >= 0, goal >= 0 else { throw ZimServiceError.noRoute }
            // Check the snap before searching: an out-of-area endpoint would
            // otherwise spend the whole pop budget before failing. SZCI v3
            // keeps coordinates in the cells (the snap just loaded them).
            func nodeCoord(_ n: Int) async throws -> (lat: Double, lon: Double) {
                guard let c = try await spatial.nodeCoordE7(n) else { throw ZimServiceError.noRoute }
                return (Double(c.lat) / 1e7, Double(c.lon) / 1e7)
            }
            try checkSnap(origin: try await nodeCoord(origin), destination: try await nodeCoord(goal))
            guard let route = await routeSpatial(graph: spatial, index: index,
                                                 origin: origin, goal: goal)
            else { throw ZimServiceError.noRoute }
            return route
        }
        let graph = try loadGraph(pair: pair)
        let origin = graph.nearestNode(lat: req.originLat, lon: req.originLon, mode: .origin)
        let goal = graph.nearestNode(lat: req.destLat, lon: req.destLon, mode: .destination)
        guard origin >= 0, goal >= 0 else { throw ZimServiceError.noRoute }
        try checkSnap(origin: (graph.lat[origin], graph.lon[origin]),
                      destination: (graph.lat[goal], graph.lon[goal]))
        guard let route = aStar(graph: graph, origin: origin, goal: goal) else {
            throw ZimServiceError.noRoute
        }
        return route
    }

    /// Memoized `loadSpatialGraph` — parses the SZCI index once per ZIM
    /// (names + cell metadata; on legacy v1/v2 also the node table, tens of
    /// MB) and reuses the actor (its cell cache warms across routes).
    /// Returns nil for monolithic ZIMs. Cells are budgeted by bytes, as the
    /// viewer's worker (64 MB): a long route over streetzim's 0.1° v3 cells
    /// touches hundreds of small cells, so a cell count would thrash.
    private func cachedSpatialGraph(for pair: (name: String, reader: ZimReader)) throws -> SpatialGraph? {
        if let cached = spatialGraphs[pair.name] { return cached }
        guard let g = try loadSpatialGraph(zimName: pair.name, cacheLimit: 4096,
                                           maxResidentBytes: 64 * 1024 * 1024)
        else { return nil }
        spatialGraphs[pair.name] = g
        return g
    }

    public func geocode(query: String, limit: Int, zim: String?, kinds: [String]?) async throws -> [Place] {
        // Literal "lat,lon" (from "my location" substitution, or a user
        // pasting coords) short-circuits the streetzim index: return a
        // synthetic Place so route_from_places / near_places can proceed
        // without needing a matching POI in the ZIM.
        if let p = Self.parseLatLon(query) {
            return [p]
        }
        return try await geocodeResolved(query: query, limit: limit, zim: zim, kinds: kinds).map(\.place)
    }

    /// Parse strings like "37.44121,-122.15530" or "37.44,-122.15" into
    /// a synthetic `Place`. Accepts an optional space after the comma.
    /// Returns nil unless both halves are valid decimal degrees.
    static func parseLatLon(_ s: String) -> Place? {
        let trimmed = s.trimmingCharacters(in: .whitespaces)
        let parts = trimmed.split(separator: ",", maxSplits: 1, omittingEmptySubsequences: true)
        guard parts.count == 2,
              let lat = Double(parts[0].trimmingCharacters(in: .whitespaces)),
              let lon = Double(parts[1].trimmingCharacters(in: .whitespaces)),
              (-90...90).contains(lat), (-180...180).contains(lon)
        else { return nil }
        return Place(
            name: String(format: "%.5f, %.5f", lat, lon),
            kind: "here", lat: lat, lon: lon
        )
    }

    /// Same as `geocode` but also tells the caller which streetzim produced
    /// each hit. `nearNamedPlace` uses this so the follow-on `nearPlaces`
    /// call runs against the zim that actually matched — otherwise a nil
    /// `zim` arg makes `pickStreetzim` fall back to `candidates.first`,
    /// which is almost never the right one.
    private func geocodeResolved(query: String, limit: Int, zim: String?, kinds: [String]?, exactNameOnly: Bool = false) async throws
        -> [(place: Place, zim: String)]
    {
        // If a valid streetzim is pinned, use only it; otherwise try every
        // loaded streetzim until one returns results. Models routinely
        // guess the wrong zim (`wikipedia_en_*.zim`) — we recover by
        // fanning out instead of resolving to an empty answer.
        let candidates: [(name: String, reader: ZimReader)]
        if let zim, let match = streetzimReaders.first(where: { $0.name == zim }) {
            candidates = [match]
        } else {
            if let zim, !zim.isEmpty {
                log("geocode: '\(zim)' is not a loaded streetzim; fanning out across \(streetzimReaders.count) streetzim(s)")
            }
            candidates = streetzimReaders
        }
        guard !candidates.isEmpty else { throw ZimServiceError.noStreetzim }

        // Try progressively looser variants of the query. Models often
        // add a city/state disambiguator ("Union Square, San Francisco")
        // that the streetzim's prefix index doesn't carry, but the
        // primary name ("Union Square") resolves cleanly.
        let filterSet: Set<String>? = kinds.flatMap { $0.isEmpty ? nil : Set($0) }
        // Callers pass tool arguments through verbatim, so `query` may carry
        // stray whitespace; every "is this the full query?" test below must
        // compare against the trimmed form the variants are built from.
        let query = query.trimmingCharacters(in: .whitespacesAndNewlines)
        // Backstop for unclamped callers: `limit * 8` below overflows on a
        // huge value and a negative one makes no sense.
        let limit = max(1, min(limit, 200))
        // Every variant is answered from one scan of each ZIM's leaves (a
        // leaf two variants need is decoded once), then the first variant
        // with results wins, ZIM by ZIM, in the order a one-at-a-time loop
        // would have chosen.
        let variants = Self.geocodeVariants(of: query).map { attempt -> SearchJob in
            var qualifier: LocationQualifier?
            if attempt != query {
                // A stripped city qualifier remains a hard constraint.
                // "Union Square, San Francisco" must not become any Union
                // Square, and "Springfield, IL" must not become Springfield,
                // Massachusetts.
                let suffix = String(query.dropFirst(attempt.count))
                    .replacingOccurrences(of: #"^[,\s]*(?:in\s+)?"#, with: "", options: [.regularExpression, .caseInsensitive])
                qualifier = LocationQualifier(suffix)
            }
            return SearchJob(attempt: attempt, qualifier: qualifier, kinds: filterSet,
                             limit: limit, exactNameOnly: exactNameOnly)
        }
        var answered: [String: [[Place]]] = [:]
        for (vi, job) in variants.enumerated() {
            for pair in candidates {
                if answered[pair.name] == nil {
                    _ = try loadManifest(pair: pair)
                    let manifest = searchManifests[pair.name].flatMap { $0.isEmpty ? nil : $0 }
                    answered[pair.name] = try searchPair(
                        pair: pair, manifest: manifest,
                        jobs: variants.map { $0.fresh(cap: searchMatchCap) })
                }
                let found = answered[pair.name]![vi]
                if !found.isEmpty {
                    if job.attempt != query {
                        log("geocode fallback: '\(query)' → '\(job.attempt)' matched in \(pair.name)")
                    }
                    return found.map { ($0, pair.name) }
                }
            }
        }
        return []
    }

    /// Bytes of search leaves the first pass of a geocode may read (the
    /// leaves the viewer reads first) and the few-results whole-prefix
    /// re-read after it: a hot prefix on a continent is GBs.
    static let maxFirstPassBytes = 96 * 1024 * 1024
    static let maxWholePrefixFallbackBytes = 48 * 1024 * 1024
    private var searchByteBudgets = (first: maxFirstPassBytes, fallback: maxWholePrefixFallbackBytes)

    /// Tests: shrink the geocode read budgets to exercise them on small data.
    func setSearchByteBudgets(first: Int, fallback: Int) {
        searchByteBudgets = (first, fallback)
    }

    /// The viewer's match cap (`MAX_RESULTS`); tests shrink it.
    private var searchMatchCap = StreetzimSearch.BestMatches.viewerCap
    func setSearchMatchCap(_ cap: Int) { searchMatchCap = cap }

    /// One query variant's search state on one ZIM.
    final class SearchJob {
        let attempt: String
        let q: StreetzimSearch.Query
        let qualifier: LocationQualifier?
        let kinds: Set<String>?
        let limit: Int
        let exactNameOnly: Bool
        let includeAddrs: Bool
        let best: StreetzimSearch.BestMatches
        /// A qualifier with no keyword of its own only narrows when
        /// something satisfies it: the unqualified best, for that case.
        let unqualified: StreetzimSearch.BestMatches?
        /// The leaves the viewer reads for this variant: only records from
        /// them count, whichever variant's plan had a leaf read.
        var allowed = Set<String>()

        let cap: Int

        init(attempt: String, qualifier: LocationQualifier?, kinds: Set<String>?, limit: Int, exactNameOnly: Bool,
             cap: Int = StreetzimSearch.BestMatches.viewerCap) {
            self.cap = cap
            self.attempt = attempt
            q = StreetzimSearch.Query(attempt)
            self.qualifier = qualifier
            self.kinds = kinds
            self.limit = limit
            self.exactNameOnly = exactNameOnly
            includeAddrs = q.hasDigit || (kinds?.contains("addr") ?? false)
            let query = q
            best = StreetzimSearch.BestMatches(query: query, cap: cap)
            unqualified = (qualifier?.strict ?? true) ? nil : StreetzimSearch.BestMatches(query: query, cap: cap)
        }

        func fresh(cap: Int) -> SearchJob {
            SearchJob(attempt: attempt, qualifier: qualifier, kinds: kinds, limit: limit,
                      exactNameOnly: exactNameOnly, cap: cap)
        }

        var wantsAddrs: Bool { kinds?.contains("addr") ?? false }

        /// The viewer's streaming filter, plus `kinds` and exact names.
        func accepts(_ rec: [String: Any]) -> Bool {
            let t = (rec["t"] as? String) ?? ""
            if !includeAddrs && t == "addr" { return false }
            if let kinds, !kinds.contains(t) { return false }
            guard StreetzimSearch.formsContain(rec, q) else { return false }
            return !exactNameOnly || StreetzimSearch.hasExactName(rec, q)
        }

        func add(_ rec: [String: Any], leaf: String, index: Int) {
            unqualified?.add(rec, leaf: leaf, index: index)
            if let qualifier, !qualifier.matches(rec) { return }
            best.add(rec, leaf: leaf, index: index)
        }

        /// The winners' locators (records are re-read from their leaves).
        func winners() -> [StreetzimSearch.BestMatches.Match] {
            let top = best.ranked(limit: limit)
            if top.isEmpty, let unqualified { return unqualified.ranked(limit: limit) }
            return top
        }

        /// Viewer positions past which no leaf can change this variant's
        /// answer: both sets hold the viewer's 20,000 matches before them.
        var capPosition: Int? {
            guard let b = best.capLeafPosition() else { return nil }
            guard let unqualified else { return b }
            guard let u = unqualified.capLeafPosition() else { return nil }
            return max(b, u)
        }
    }

    /// Each variant's answer from one ZIM, as the map viewer would rank it.
    ///
    /// The viewer reads, per query word and for the whole query, the leaves
    /// its characters target or the whole prefix (`Manifest.groups`; the
    /// first pass), and when that gives fewer than 5 results with any
    /// targeting, every leaf of the same prefixes (the re-read). Here both
    /// passes read exactly the viewer's leaves and rank exactly as it does,
    /// with ties in its reading order, so on any ZIM where the budgets are
    /// not reached the results are the viewer's. The budgets (96 MB for the
    /// first pass, 48 MB for the re-read) only decide what is left out when a
    /// pass does not fit; to degrade toward the most precise leaves, they
    /// are read in this order: the whole query's group, then the targeted
    /// groups smallest first, then the untargeted ones (a 2-character word's
    /// whole prefix, an old hash fan-out with the branch an exact name
    /// hashes to first) smallest first; re-read leaves already read are not
    /// read again, and the re-read merges with the first pass. Results are
    /// a bounded best-of set (`BestMatches`).
    private func searchPair(
        pair: (name: String, reader: ZimReader), manifest: StreetzimSearch.Manifest?,
        jobs: [SearchJob]
    ) throws -> [[Place]] {
        // Leaf → the variants that have taken its records already.
        var consumed: [String: Set<ObjectIdentifier>] = [:]
        // Per variant: the viewer position past which nothing can change
        // its answer (its 20,000-match cap is full before it).
        var capPositions: [ObjectIdentifier: Int] = [:]

        func readLeaves(_ leaves: [String], budget: Int) throws {
            var bytes = 0
            for leaf in leaves {
                let done = consumed[leaf] ?? []
                let readers = jobs.filter { job in
                    guard job.allowed.contains(leaf), !done.contains(ObjectIdentifier(job)) else { return false }
                    // The viewer stops fetching at 20,000 matches: a leaf it
                    // would reach only after that cannot change the answer.
                    if let cap = capPositions[ObjectIdentifier(job)],
                       (job.best.order[leaf] ?? Int.max / 2) > cap { return false }
                    return true
                }
                guard !readers.isEmpty else { continue }
                guard bytes < budget else {
                    log("geocode: stopped at the \(budget >> 20) MB search budget with \(consumed.count) leaves read")
                    return
                }
                consumed[leaf, default: []].formUnion(readers.map { ObjectIdentifier($0) })
                // Which variants accept each kept record, decided once: the
                // scan calls `where` for a batch, then `each` for its kept
                // records in the same order.
                var accepted: [[SearchJob]] = []
                var next = 0
                try autoreleasepool {
                    try scanChunk(pair: pair, leaf: leaf, bytesRead: &bytes, where: { rec in
                        let takers = readers.filter { $0.accepts(rec) }
                        if takers.isEmpty { return false }
                        accepted.append(takers)
                        return true
                    }) { rec, i in
                        for job in accepted[next] { job.add(rec, leaf: leaf, index: i) }
                        next += 1
                        if next == accepted.count { accepted.removeAll(keepingCapacity: true); next = 0 }
                    }
                }
                for job in readers { capPositions[ObjectIdentifier(job)] = job.capPosition }
            }
        }

        /// The winning records, re-read from their leaves (the leaf cache
        /// usually still holds them), as Places in rank order.
        func materialize(_ job: SearchJob) throws -> [Place] {
            let winners = job.winners()
            var byLeaf: [String: Set<Int>] = [:]
            for w in winners { byLeaf[w.leaf, default: []].insert(w.index) }
            var records: [String: [Int: [String: Any]]] = [:]
            for (leaf, idx) in byLeaf {
                var ignored = 0
                guard let data = try leafData(pair: pair, leaf: leaf, bytesRead: &ignored) else { continue }
                records[leaf] = try FilteredPlaceJSON.records(data, at: idx)
            }
            return winners.compactMap { w in records[w.leaf]?[w.index].map(Geocoder.place) }
        }

        guard let manifest else {
            // Legacy build without a manifest: the whole query's key, directly.
            var leaves: [String] = []
            for job in jobs {
                let key = Geocoder.normalizePrefix(job.attempt)
                job.allowed = [key]
                if !leaves.contains(key) { leaves.append(key) }
            }
            try readLeaves(leaves, budget: searchByteBudgets.first)
            return try jobs.map(materialize)
        }

        func order(_ groups: [StreetzimSearch.Manifest.Group]) -> [String: Int] {
            var o: [String: Int] = [:]
            for g in groups { for l in g.leaves where o[l] == nil { o[l] = o.count } }
            return o
        }
        func readingOrder(_ groups: [StreetzimSearch.Manifest.Group], query: String) -> [String] {
            func size(_ g: StreetzimSearch.Manifest.Group) -> Int {
                g.leaves.reduce(0) { $0 &+ max(1, manifest.chunks[$1] ?? 1) }
            }
            let whole = groups.filter(\.whole)
            let targeted = groups.filter { !$0.whole && $0.targeted }.sorted { size($0) < size($1) }
            let rest = groups.filter { !$0.whole && !$0.targeted }.sorted { size($0) < size($1) }
            var out: [String] = []
            var seen = Set<String>()
            for g in whole + targeted + rest {
                // An old hash fan-out: the branch an exact name hashes to
                // first. Character leaves: every one covers what was typed,
                // so the smallest first (by manifest record count): a leaf
                // the writer never had to split is where a rare name sits,
                // the hot hash-split ones hold the many near-misses ("Main
                // Street": its 2 streets' leaf before 16 leaves of delis).
                let leaves = !g.targeted && g.leaves.contains(where: { $0.contains("-") && !$0.contains("~") })
                    ? Geocoder.prioritizeHashLeaves(g.leaves, query: query)
                    : g.leaves.enumerated().sorted {
                        let x = manifest.chunks[$0.element] ?? 0, y = manifest.chunks[$1.element] ?? 0
                        return x != y ? x < y : $0.offset < $1.offset
                    }.map(\.element)
                for l in leaves where seen.insert(l).inserted { out.append(l) }
            }
            return out
        }

        // First pass: the viewer's leaves for every variant.
        var plans: [(groups: [StreetzimSearch.Manifest.Group], targeted: Bool)] = []
        var first: [String] = []
        var firstSeen = Set<String>()
        for job in jobs {
            let groups = manifest.groups(query: job.attempt, addresses: job.wantsAddrs ? true : nil)
            let targeted = groups.contains { $0.targeted }
            plans.append((groups, targeted))
            let o = order(groups)
            job.allowed = Set(o.keys)
            job.best.order = o
            job.unqualified?.order = o
            for l in readingOrder(groups, query: job.attempt) where firstSeen.insert(l).inserted { first.append(l) }
        }
        try readLeaves(first, budget: searchByteBudgets.first)

        // The re-read, for the variants the viewer would re-read for.
        var again: [String] = []
        var againSeen = Set<String>()
        // (Not when the plan named no leaf at all: the viewer then shows "no
        // results" at once.)
        for (job, plan) in zip(jobs, plans)
        where plan.targeted && !job.allowed.isEmpty && !job.exactNameOnly && job.best.ranked(limit: 5).count < 5 {
            let groups = manifest.groups(query: job.attempt, noTargeting: true,
                                         addresses: job.wantsAddrs ? true : nil)
            // The viewer's results then come from its whole-prefix read.
            var o = order(groups)
            for l in job.allowed where o[l] == nil { o[l] = o.count }
            job.allowed.formUnion(o.keys)
            job.best.order = o
            job.unqualified?.order = o
            capPositions[ObjectIdentifier(job)] = job.capPosition
            for l in readingOrder(groups, query: job.attempt) where againSeen.insert(l).inserted { again.append(l) }
        }
        if !again.isEmpty { try readLeaves(again, budget: searchByteBudgets.fallback) }
        return try jobs.map(materialize)
    }

    /// Keep only records whose location satisfies a stripped qualifier.
    ///
    /// Region codes ("CA", "IL", "NY", "UK", "NYC") are expanded to the names
    /// record locations use ("California, United States"), since
    /// `questionKeywords` drops anything shorter than three letters; the
    /// raw code also counts when a location spells it ("Springfield, IL").
    /// When nothing satisfies a qualifier that has no checkable keyword of
    /// its own (a code this table doesn't know, a city-only location), the
    /// candidates are kept as they were — the qualifier can't be checked,
    /// so it must not empty the answer.
    static func applyQualifier(_ suffix: String, to records: [[String: Any]]) -> [[String: Any]] {
        guard let qualifier = LocationQualifier(suffix) else { return records }
        let filtered = records.filter { qualifier.matches($0) }
        // A real keyword ("…, Salinas") stays a hard constraint.
        if qualifier.strict { return filtered }
        return filtered.isEmpty ? records : filtered
    }

    /// A stripped "…, <qualifier>" a record's location must satisfy (see
    /// `applyQualifier`). Compared under the writer's fold and, as before
    /// the fold changed, under Foundation's diacritic folding, which on
    /// Apple platforms also takes "ø" to "o" and "ł" to "l": ", Tromso" must
    /// keep matching "Tromsø" (the writer's fold leaves ø alone).
    struct LocationQualifier {
        let code: String
        let strict: Bool
        private let codeIsWord: Bool
        private let keywordSets: [(fold: (String) -> String, alternatives: [[String]])]

        init?(_ suffix: String) {
            let code = suffix.trimmingCharacters(in: .whitespacesAndNewlines)
                .replacingOccurrences(of: ".", with: "").lowercased()
            guard !code.isEmpty else { return nil }
            self.code = code
            let rawKeywords = ArticleHeuristics.questionKeywords(suffix)
            strict = !rawKeywords.isEmpty
            codeIsWord = code.count <= 3 && code.allSatisfy(\.isLetter)
            keywordSets = [Geocoder.matchKey, LocationQualifier.legacyFold].map { fold in
                var alternatives = (DefaultZimService.regionAbbreviations[code] ?? []).map { LocationQualifier.words($0, fold) }
                let keywords = rawKeywords.map(fold)
                if !keywords.isEmpty { alternatives.append(keywords) }
                return (fold, alternatives)
            }
        }

        static func words(_ s: String, _ fold: (String) -> String) -> [String] {
            fold(s).split(whereSeparator: { !$0.isLetter && !$0.isNumber }).map(String.init)
        }

        /// Geocoder.matchKey before it became the writer's fold.
        static func legacyFold(_ text: String) -> String {
            let lower = text.lowercased()
            guard lower.unicodeScalars.contains(where: { ($0.value >= 0xC0 && $0.value <= 0x52F) || ($0.value >= 0x1E00 && $0.value <= 0x1FFF) })
            else { return lower }
            return lower.folding(options: [.diacriticInsensitive], locale: nil)
        }

        func matches(_ record: [String: Any]) -> Bool {
            let raw = (record["l"] as? String) ?? ""
            for set in keywordSets {
                let location = set.fold(raw)
                if codeIsWord, Self.words(location, { $0 }).contains(code) { return true }
                if set.alternatives.contains(where: { alt in alt.allSatisfy { location.contains($0) } }) { return true }
            }
            return false
        }
    }

    /// Region codes models append to place names, mapped to the spellings
    /// streetzim record locations carry. Ambiguous codes list every reading.
    static let regionAbbreviations: [String: [String]] = {
        let us: [String: String] = [
            "al": "alabama", "ak": "alaska", "az": "arizona", "ar": "arkansas", "ca": "california",
            "co": "colorado", "ct": "connecticut", "de": "delaware", "fl": "florida", "ga": "georgia",
            "hi": "hawaii", "id": "idaho", "il": "illinois", "in": "indiana", "ia": "iowa",
            "ks": "kansas", "ky": "kentucky", "la": "louisiana", "me": "maine", "md": "maryland",
            "ma": "massachusetts", "mi": "michigan", "mn": "minnesota", "ms": "mississippi",
            "mo": "missouri", "mt": "montana", "ne": "nebraska", "nv": "nevada",
            "nh": "new hampshire", "nj": "new jersey", "nm": "new mexico", "ny": "new york",
            "nc": "north carolina", "nd": "north dakota", "oh": "ohio", "ok": "oklahoma",
            "or": "oregon", "pa": "pennsylvania", "ri": "rhode island", "sc": "south carolina",
            "sd": "south dakota", "tn": "tennessee", "tx": "texas", "ut": "utah", "vt": "vermont",
            "va": "virginia", "wa": "washington", "wv": "west virginia", "wi": "wisconsin",
            "wy": "wyoming", "dc": "district of columbia", "pr": "puerto rico",
        ]
        var map = us.mapValues { [$0] }
        // Codes that are also common country codes get both readings.
        map["de"] = ["delaware", "germany", "deutschland"]
        map["in"] = ["indiana", "india"]
        map["ga"] = ["georgia", "gabon"]
        map["al"] = ["alabama", "albania"]
        map["ar"] = ["arkansas", "argentina"]
        map["co"] = ["colorado", "colombia"]
        map["pa"] = ["pennsylvania", "panama"]
        map["me"] = ["maine", "montenegro"]
        for (code, name) in ["fr": "france", "it": "italy", "es": "spain", "mx": "mexico",
                             "br": "brazil", "jp": "japan", "cn": "china", "au": "australia",
                             "nz": "new zealand", "ie": "ireland", "ch": "switzerland",
                             "at": "austria", "nl": "netherlands", "be": "belgium",
                             "pt": "portugal", "se": "sweden", "no": "norway", "dk": "denmark",
                             "fi": "finland", "pl": "poland", "cr": "costa rica", "by": "bavaria"] {
            map[code] = map[code].map { $0 + [name] } ?? [name]
        }
        map["ca"] = ["california", "canada"]
        map["la"] = ["louisiana", "los angeles"]
        map["dc"] = ["district of columbia", "washington"]
        map["nyc"] = ["new york"]
        map["sf"] = ["san francisco"]
        map["uk"] = ["united kingdom", "england", "scotland", "wales", "northern ireland"]
        map["usa"] = ["united states"]
        map["us"] = ["united states"]
        for (code, name) in ["on": "ontario", "qc": "quebec", "bc": "british columbia",
                             "ab": "alberta", "mb": "manitoba", "ns": "nova scotia"] {
            map[code] = [name]
        }
        return map
    }()

    /// Ordered set of geocoder queries to try — full query first, then
    /// progressively-stripped versions. Splits on "," (typical city /
    /// state suffix) and " in " (natural-language phrasings from TTS
    /// like "Union Square in San Francisco"). Keeps the left-most
    /// fragment only, since that's almost always the venue name.
    /// Internal (not private) so tests can pin the ordering contract.
    static func geocodeVariants(of query: String) -> [String] {
        var seen = Set<String>()
        var out: [String] = []
        func push(_ s: String) {
            let t = s.trimmingCharacters(in: .whitespacesAndNewlines)
            if t.isEmpty || seen.contains(t) { return }
            seen.insert(t); out.append(t)
        }
        push(query)
        if let c = query.range(of: ",") {
            push(String(query[..<c.lowerBound]))
        }
        if let c = query.range(of: " in ", options: [.caseInsensitive]) {
            push(String(query[..<c.lowerBound]))
        }
        // Never remove arbitrary name tokens. A shortened name is a search
        // suggestion, not permission to adopt another place's coordinates.
        return out
    }

    /// Find places within `radiusKm` of `(lat, lon)`. Scans the streetzim's
    /// prefix-chunked place index in full on first call (results are cached
    /// per-ZIM inside the existing `chunks` map). Returns up to `limit`
    /// nearest matches, optionally filtered by OSM-style kinds (e.g.
    /// `["amenity"]` or subtype strings like `["restaurant", "cafe"]`).
    public func nearPlaces(
        lat: Double, lon: Double,
        radiusKm: Double,
        limit: Int,
        kinds: [String]?,
        zim: String?,
        hasWiki: Bool = false
    ) async throws -> NearPlacesResult {
        guard let pair = try pickStreetzim(zim, containing: (lat: lat, lon: lon)) else {
            throw ZimServiceError.noStreetzim
        }
        // Bbox guard: if the zim advertises coverage and the query point
        // falls outside, bail out before loading any chunk. This is the
        // difference between a 4-second / 1 GB no-op scan of a country-
        // scale ZIM and an explicit coverage error.
        if let bbox = loadBBox(pair: pair), !bboxContains(bbox, lat: lat, lon: lon) {
            log("nearPlaces: (\(lat), \(lon)) is outside \(pair.name) bbox — coverage unavailable")
            throw ZimServiceError.outsideMapCoverage(pair.name)
        }
        // Default filter: `poi` + `place` when the caller didn't pin a
        // specific set. "What's around X" almost never means "addresses"
        // or "street names" (which swamp the real answers in OSM data),
        // so we opt those out by default. Explicit `kinds: ["addr"]`
        // still works when the caller actually wants addresses.
        //
        // `isGeneric` (no kind pinned) routes straight to the search-data
        // scan below, which is the exact data the web search box reads —
        // there's no single kind-partitioned file that answers "what's
        // around me", and scanning loads everything in radius regardless.
        let isGeneric = (kinds?.isEmpty ?? true)
        let effectiveKinds: Set<String>
        if let kinds, !kinds.isEmpty {
            // Canonicalize common phrasings ("drugstore" → "pharmacy")
            // BEFORE fan-out, not just inside `chipsFor` — the chip
            // lookup, the niche/broad decision, and scanRecords' subtype
            // filter must all see the same term. Mapping only at chip
            // lookup would send "drugstore" to the health chip but then
            // return the WHOLE chip (the AFA0ECA1 "211 hospitals" shape),
            // because nicheChipKinds and the filter still saw "drugstore".
            effectiveKinds = Set(kinds.map {
                let k = $0.lowercased()
                return Self.kindSynonyms[k] ?? k
            })
        } else {
            effectiveKinds = ["poi", "place"]
        }
        let radiusM = radiusKm * 1000
        var hits: [(Place, Double)] = []

        // Fast path: read only the kind-partitioned index files the web
        // viewer (`places.html`) itself uses, instead of scanning every
        // search-data prefix chunk (~1 GB resident on country ZIMs).
        // Source of truth for the chip ↔ kind mapping is streetzim's
        // `cloud/chip_rules.py`; `Self.chipsForKind` mirrors it.
        //
        // Three index layers, newest first:
        //   1. `category-index/chip-{id}.json` — common place kinds
        //      (restaurants, cafés, … 11 chips). The web data new
        //      `--no-llm-bundle` ZIMs ship; replaces the old poi blob.
        //   2. `category-index/{place,park,water,…}.json` — light web
        //      categories listed in the manifest's `categories` map.
        //   3. `category-index/{poi,addr,street}.json` — the heavy "LLM
        //      bundle" OLD ZIMs shipped (omitted by `--no-llm-bundle`).
        //      Kept only as a fallback for already-installed old ZIMs.
        // Generic ("what's around me") queries skip all of this and scan
        // search-data, which sees every record regardless of kind.
        if !isGeneric, let catManifest = loadCategoryManifest(pair: pair) {
            let chipsMap = catManifest["chips"] as? [String: Any] ?? [:]
            let availableChips = Set(chipsMap.keys.map { $0.lowercased() })
            let categories = catManifest["categories"] as? [String: Any] ?? [:]
            let availableCats = Set(categories.keys.map { $0.lowercased() })

            // Plan the index files to read as (slug, applyKindFilter).
            var plan: [(slug: String, filter: Bool)] = []

            // 1. Chips. A "broad" kind (restaurant → restaurants chip)
            //    returns the whole chip, matching the web's chip-tap
            //    behaviour; a "niche" kind (pizza → restaurants chip)
            //    narrows within it via scanRecords' subtype/name filter.
            var chipFilter: [String: Bool] = [:]
            for kind in effectiveKinds {
                let chips = Self.chipsFor(kind)
                guard !chips.isEmpty else { continue }
                for c in chips where availableChips.contains(c) {
                    // The merged Food & Drink chip (streetzim 2026-09-16)
                    // holds restaurants AND cafés, so every kind but "food"
                    // itself narrows within it.
                    let niche = Self.nicheChipKinds.contains(kind)
                        || (c == Self.mergedFoodChip && kind != "food")
                    if niche { if chipFilter[c] == nil { chipFilter[c] = true } }
                    else { chipFilter[c] = false }
                }
            }
            for (c, f) in chipFilter { plan.append(("chip-\(c)", f)) }

            // 2. Direct category hits (place, park, water, airport, peak),
            //    minus any a chip already covers (parks).
            for slug in effectiveKinds.intersection(availableCats) {
                if slug == "park" && chipFilter["parks"] != nil { continue }
                plan.append((slug, false))
            }

            // 3. Legacy POI bundle — only for old ZIMs that ship `poi.json`
            //    and no chips. New ZIMs intentionally lack it.
            if availableChips.isEmpty,
               availableCats.contains("poi"),
               effectiveKinds.intersection(availableCats).isEmpty {
                let poiish: Set<String> = ["amenity", "tourism", "shop", "leisure", "historic", "poi", "place"]
                for slug in poiish.intersection(availableCats) { plan.append((slug, true)) }
            }

            if !plan.isEmpty {
                let joined = plan.map { $0.slug }.sorted().joined(separator: ",")
                log("nearPlaces via category-index: \(joined) in \(pair.name)")
                for item in plan {
                    // A chip or category over ~2 MiB ships as geographic
                    // shards (`sub_chunks` + `shards` bboxes): read only the
                    // shards the radius can reach. Older name-hash buckets
                    // are read whole; one failed bucket counts as empty, as
                    // in the viewer, but an index none of whose files reads
                    // is unavailable, not empty.
                    let files = Self.categoryFiles(manifest: catManifest, slug: item.slug,
                                                   lat: lat, lon: lon, radiusKm: radiusKm)
                    var readable = files.isEmpty
                    for file in files {
                        guard let recs = loadCategoryChunk(pair: pair, slug: file) else {
                            log("nearPlaces: advertised category-index/\(file) could not be read in \(pair.name)")
                            continue
                        }
                        readable = true
                        scanRecords(recs, filter: effectiveKinds, applyKindFilter: item.filter,
                                    centerLat: lat, centerLon: lon,
                                    radiusMeters: radiusM,
                                    requireWiki: hasWiki, hits: &hits)
                    }
                    guard readable else { throw ZimServiceError.placeIndexUnavailable(pair.name) }
                }
                return summarize(hits: hits, limit: limit)
            }
        }

        // Fallback: scan the prefix-chunked search-data — the web search
        // box's own data. Covers generic queries, kinds with no chip, and
        // older streetzims that predate the category index entirely.
        //
        // SAFETY GUARD (prevents jetsam): a full scan loads EVERY chunk into
        // memory. On a statewide ZIM that's tens of millions of records →
        // multi-GB → the app gets jetsammed (observed: 453 chunks loaded,
        // 5.4 GB RSS, crash on "nearest coffee shop"). So refuse the full
        // scan when the ZIM ships chips (the chips ARE the place data — a
        // query that matched no chip must NOT drag in the entire index) or
        // when search-data is very large. Specific kinds hit chips above;
        // this only changes unmapped-kind / generic queries on big ZIMs,
        // which now return the chip/category hits gathered so far (possibly
        // empty) instead of crashing the app.
        let manifest = try loadManifest(pair: pair)
        // Saturating: a corrupt manifest count must not trap the sum, and a
        // negative one must not hide a huge real total under the cap.
        let totalRecords = manifest.values.reduce(0) { $0 &+ max(0, min($1, 1 << 40)) }
        if totalRecords > Self.maxFullScanRecords {
            log("nearPlaces: search-data has \(totalRecords) records (> "
                + "\(Self.maxFullScanRecords) cap) — skipping the full scan to "
                + "avoid OOM; returning \(hits.count) chip/category hit(s) from "
                + "\(pair.name). Specific kinds hit a chip and don't need this.")
            if !isGeneric, hits.isEmpty {
                try nearPlacesNameSearchFallback(
                    pair: pair, kinds: effectiveKinds,
                    centerLat: lat, centerLon: lon, radiusMeters: radiusM,
                    requireWiki: hasWiki, hits: &hits)
            }
            let summary = summarize(hits: hits, limit: limit)
            // Empty after skipping the full scan: an unperformed search, not
            // "none found" — for a generic query AND for a specific kind with
            // no chip (ATM, bank, school), whose records were never read. The
            // adapter words the two cases differently.
            guard hits.isEmpty else { return summary }
            return NearPlacesResult(totalInRadius: summary.totalInRadius,
                                    breakdown: summary.breakdown,
                                    results: summary.results,
                                    scanSkipped: true)
        }
        log("nearPlaces full scan: \(manifest.count) chunk(s) in \(pair.name)")
        let prefixes = manifest.isEmpty ? [] : Array(manifest.keys)
        for prefix in prefixes {
            let records = try loadChunk(pair: pair, prefix: prefix)
            scanRecords(records, filter: effectiveKinds, applyKindFilter: true,
                        centerLat: lat, centerLon: lon,
                        radiusMeters: radiusM,
                        requireWiki: hasWiki, hits: &hits)
        }
        // Even a completed full scan finds nothing for a kind the subtype /
        // synonym filters don't know ("go cart place") — the venue is only
        // discoverable by NAME. Same bounded fallback as the guard path.
        if !isGeneric, hits.isEmpty {
            try nearPlacesNameSearchFallback(
                pair: pair, kinds: effectiveKinds,
                centerLat: lat, centerLon: lon, radiusMeters: radiusM,
                requireWiki: hasWiki, hits: &hits)
        }
        return summarize(hits: hits, limit: limit)
    }

    /// Budgets for `nearPlacesNameSearchFallback`: chunk/leaf loads bound
    /// time (a hot prefix can span 256 leaves — never walk them all for a
    /// best-effort fallback), the match cap bounds accumulation. Small on
    /// purpose: this path must stay "a few chunks", never a full scan.
    static let maxFallbackChunkLoads = 48
    static let maxFallbackMatches = 200

    /// Content words shorter than a name-search term or too generic to be
    /// one — "place" as a substring would match half the index by name.
    private static let fallbackFillerWords: Set<String> = [
        "place", "places", "near", "nearby", "the", "a", "an", "and", "of",
    ]

    /// Bounded last-resort NAME search for `near_places` kinds that map to
    /// no chip: load ONLY the search-data prefix chunks selected by the
    /// kind phrase's own words (the same manifest/sub-chunk machinery
    /// `geocodeResolved` uses) and keep in-radius poi/place records whose
    /// name contains a term. Field evidence 2026-08-03: near_places(kinds:
    /// ["go cart place"]) on the statewide California ZIM matched no chip
    /// and the OOM guard (correctly) refused the full scan → 0 hits in
    /// 2 ms with no fallback attempted, even though "Go Cart Raceway"-
    /// style records sit in the name index. When this also misses, the
    /// result stays a clean fast empty — never a full scan.
    private func nearPlacesNameSearchFallback(
        pair: (name: String, reader: ZimReader),
        kinds: Set<String>,
        centerLat: Double, centerLon: Double,
        radiusMeters: Double,
        requireWiki: Bool,
        hits: inout [(Place, Double)]
    ) throws {
        var loadBudget = Self.maxFallbackChunkLoads
        _ = try loadManifest(pair: pair)
        // Only kinds with no chip are eligible — mapped kinds already had
        // their shot at the partitioned index / synonym filters.
        for kind in kinds.sorted() where Self.chipsFor(kind).isEmpty {
            // Terms, most-specific first: the full phrase, each content
            // word (≥3 chars, filler dropped), then the filler-stripped
            // phrase spaced and compacted ("go cart place" → "go cart",
            // "gocart"). No spelling variants (kart≠cart) on purpose —
            // literal containment only, same semantics as the geocoder.
            var terms: [String] = []
            var seenTerms = Set<String>()
            func addTerm(_ t: String) {
                let v = t.lowercased()
                guard v.count >= 3, terms.count < 4,
                      seenTerms.insert(v).inserted else { return }
                terms.append(v)
            }
            let words = kind.lowercased()
                .split(whereSeparator: { $0.isWhitespace }).map(String.init)
            addTerm(kind)
            for w in words where w.count >= 3 && !Self.fallbackFillerWords.contains(w) {
                addTerm(w)
            }
            let kept = words.filter { !Self.fallbackFillerWords.contains($0) }
            if kept != words { addTerm(kept.joined(separator: " ")) }
            if kept.count > 1 { addTerm(kept.joined()) }

            var prefixesTried: [String] = []
            var found = 0
            for term in terms {
                let prefix = Geocoder.normalizePrefix(term)
                let q = StreetzimSearch.Query(term)
                // The leaves the viewer reads for the whole term (character
                // targeting and tiers on a split prefix; every leaf of a
                // hash fan-out), or the key itself on a legacy build.
                let leaves: [String]
                if let sm = searchManifests[pair.name], !sm.isEmpty {
                    leaves = sm.plan(query: term, wholeNameOnly: true).leaves
                } else {
                    leaves = [prefix]   // legacy build, no manifest — try direct
                }
                if leaves.isEmpty { continue }   // prefix absent → no read at all
                if !prefixesTried.contains(prefix) { prefixesTried.append(prefix) }
                for leaf in leaves {
                    guard loadBudget > 0, hits.count < Self.maxFallbackMatches else { break }
                    loadBudget -= 1
                    // Same memory discipline as geocodeResolved: drain the
                    // multi-MB parsed shard per leaf, retain only the name
                    // matches. Streets/addresses are excluded for the same
                    // reason the default kind filter excludes them — a name
                    // hit on "Descartes Street" answers nothing.
                    let matches: [[String: Any]] = try autoreleasepool {
                        var ignored = 0
                        return try loadMatchingChunk(pair: pair, leaf: leaf, bytesRead: &ignored) { rec in
                            let t = ((rec["t"] as? String) ?? "").lowercased()
                            guard t == "poi" || t == "place" else { return false }
                            return StreetzimSearch.formsContain(rec, q)
                        }
                    }
                    let before = hits.count
                    scanRecords(matches, filter: [], applyKindFilter: false,
                                centerLat: centerLat, centerLon: centerLon,
                                radiusMeters: radiusMeters,
                                requireWiki: requireWiki, hits: &hits)
                    found += hits.count - before
                }
            }
            log("nearPlaces: kind '\(kind)' unmapped — name-search fallback "
                + "over prefixes \(prefixesTried) found \(found)")
        }
    }

    /// Compute breakdown-by-subtype + top-N-by-distance from an
    /// in-radius hit list. Subtype is preferred (e.g. "cafe", "bar");
    /// if a record is subtype-less we fall back to its kind.
    private func summarize(hits: [(Place, Double)], limit: Int) -> NearPlacesResult {
        // Dedup: the merged OSM + Overture data lists the same venue more
        // than once — e.g. "Peet's Coffee" twice on the same corner — so the
        // model narrated "Peet's, Peet's, Douce France, Douce France…" and
        // the count was inflated. Collapse by name + ~11 m coordinate cell,
        // keeping the nearest instance (we iterate distance-ascending). Two
        // same-name venues a block apart stay distinct (different cell).
        struct DedupKey: Hashable {
            let name: String
            let cellLat: Int32
            let cellLon: Int32
        }
        let sorted = hits.sorted { $0.1 < $1.1 }
        var seen = Set<DedupKey>()
        seen.reserveCapacity(sorted.count)
        var totalDeduped = 0
        var breakdown: [String: Int] = [:]
        let topCap = max(1, limit)
        var top: [(Place, Double)] = []
        for (p, d) in sorted {
            let key = DedupKey(
                name: p.name.lowercased(),
                cellLat: Int32((p.lat * 1e4).rounded()),
                cellLon: Int32((p.lon * 1e4).rounded())
            )
            guard seen.insert(key).inserted else { continue }
            totalDeduped += 1
            breakdown[p.subtype.isEmpty ? p.kind : p.subtype, default: 0] += 1
            if top.count < topCap { top.append((p, d)) }
        }
        return NearPlacesResult(
            totalInRadius: totalDeduped,
            breakdown: breakdown,
            results: top
        )
    }

    private func scanRecords(
        _ records: [[String: Any]],
        filter: Set<String>, applyKindFilter: Bool,
        centerLat: Double, centerLon: Double,
        radiusMeters: Double,
        requireWiki: Bool = false,
        hits: inout [(Place, Double)]
    ) {
        // Expand synonyms once so every record doesn't repeat the
        // work. For each literal filter term, pull in the subtype
        // targets AND name-keyword patterns from userFacingKindSynonyms.
        var expandedSubtypes: Set<String> = filter
        var nameKeywords: [String] = []
        for term in filter {
            if let syn = Self.userFacingKindSynonyms[term] {
                expandedSubtypes.formUnion(syn.subtypes)
                nameKeywords.append(contentsOf: syn.nameKeywords)
            }
        }
        let strictVenueKind = !filter.isEmpty && filter.isSubset(of: ["bar", "pub", "nightclub", "coffee", "cafe"])
        let drinkingVenues: Set<String> = ["bar", "pub", "cocktail_bar", "sports_bar", "wine_bar",
            "beer_bar", "dive_bar", "tiki_bar", "karaoke_bar", "brewpub", "taproom", "bar_and_grill"]
        var venueSubtypes = Set<String>()
        if filter.contains("bar") { venueSubtypes.formUnion(drinkingVenues) }
        if filter.contains("pub") { venueSubtypes.formUnion(["pub", "brewpub"]) }
        if filter.contains("nightclub") { venueSubtypes.insert("nightclub") }
        if !filter.isDisjoint(with: ["coffee", "cafe"]) { venueSubtypes.formUnion(["cafe", "coffee_shop"]) }
        let needKeywordFallback = !nameKeywords.isEmpty
        // A museum/gallery name can refine a coarse tourism record, but
        // cannot turn an explicitly tagged cafe/shop into a museum.
        let keywordParents: Set<String> = !filter.isEmpty && filter.isSubset(of: ["museum", "gallery"])
            ? ["amenity", "tourism", "attraction", "historic", "poi"]
            : Self.genericParentSubtypes
        // Computed once per scan, not per record — see RadiusBoundingBox.
        let bbox = RadiusBoundingBox(centerLat: centerLat, centerLon: centerLon,
                                     radiusMeters: radiusMeters)
        for rec in records {
            guard let rlat = (rec["a"] as? Double) ?? (rec["lat"] as? Double),
                  let rlon = (rec["o"] as? Double) ?? (rec["lon"] as? Double),
                  // A corrupt record can pass the bbox and haversine tests
                  // (lon + 360° wraps to "0 m away") and then trap in
                  // summarize's Int32 narrowing. Real coordinates are bounded.
                  (-90.0...90.0).contains(rlat), (-180.0...180.0).contains(rlon)
            else { continue }
            // A chip/category load or full search-data scan walks up to
            // `maxFullScanRecords` (500k) records for a radius of a few km,
            // where >99% of a country-scale ZIM is nowhere near the centre;
            // paying haversine's 6 transcendentals on all of them was the
            // scan's dominant cost (DS4 perf medium 2026-08-13). Two
            // subtractions reject those first.
            guard bbox.mayBeWithin(lat: rlat, lon: rlon) else { continue }
            let d = haversineMeters(centerLat, centerLon, rlat, rlon)
            guard d <= radiusMeters else { continue }
            if requireWiki {
                let wiki = Self.sanitizedWikiTag(rec["w"] as? String) ?? ""
                let wikidata = rec["q"] as? String ?? ""
                if wiki.isEmpty && wikidata.isEmpty { continue }
            }
            if applyKindFilter && strictVenueKind {
                let subtype = ((rec["s"] as? String) ?? (rec["subtype"] as? String) ?? "").lowercased()
                let kind = ((rec["t"] as? String) ?? (rec["type"] as? String) ?? "").lowercased()
                // Shared chips contain retail alcohol/breweries and plain
                // bakeries. Membership or suggestive names cannot establish
                // the requested venue type. Prefer the recorded subtype.
                let recorded = subtype.isEmpty || ["poi", "amenity"].contains(subtype) ? kind : subtype
                guard venueSubtypes.contains(recorded) else { continue }
            }
            if applyKindFilter && !strictVenueKind {
                let kind = ((rec["t"] as? String) ?? (rec["type"] as? String) ?? "").lowercased()
                let subtype = ((rec["s"] as? String) ?? (rec["subtype"] as? String) ?? "").lowercased()
                // Exact membership — the original OSM-style check.
                var subtypeMatch = expandedSubtypes.contains(kind)
                    || expandedSubtypes.contains(subtype)
                // Component-split match for Overture places' convention
                // of `<thing>_<category>` (pizza_restaurant,
                // italian_restaurant, food_court, coffee_shop, …).
                // Without this, a query for "restaurant" matched only
                // OSM's bare `restaurant` subtype and skipped every
                // Overture-enriched row. Any underscore-separated
                // component that's already in expandedSubtypes means
                // the record counts — so "pizza" matches
                // `pizza_restaurant` and "restaurant" does too.
                if !subtypeMatch, subtype.contains("_") {
                    for part in subtype.split(separator: "_") {
                        if expandedSubtypes.contains(String(part)) {
                            subtypeMatch = true
                            break
                        }
                    }
                }
                if !subtypeMatch {
                    // Name-keyword fallback. Covers two cases:
                    //   • OSM tags a record `amenity=restaurant` but
                    //     streetzim kept subtype=="amenity".
                    //     "Sushi House" still reads as a restaurant.
                    //   • User queries a niche cuisine ("pizza") and
                    //     the record's subtype is a generic bucket
                    //     like `restaurant` or `fast_food`.
                    //     "Round Table Pizza" (subtype=restaurant)
                    //     should match; "Round Table Sushi" (same
                    //     subtype) shouldn't.
                    //
                    // We require TWO things to accept:
                    //   (a) the subtype is a known generic parent —
                    //       specific subtypes like `italian_restaurant`
                    //       weren't matched by the set or the
                    //       component-split, so they genuinely aren't
                    //       about this cuisine and shouldn't sneak
                    //       through on a name keyword.
                    //   (b) the record's NAME contains at least one
                    //       keyword from the synonym's nameKeywords.
                    if needKeywordFallback,
                       keywordParents.contains(subtype)
                    {
                        let name = ((rec["n"] as? String) ?? (rec["name"] as? String) ?? "").lowercased()
                        var kw = false
                        for key in nameKeywords {
                            if name.contains(key) { kw = true; break }
                        }
                        if !kw { continue }
                    } else {
                        continue
                    }
                }
            }
            let p = Place(
                name: (rec["n"] as? String) ?? (rec["name"] as? String) ?? "",
                kind: (rec["t"] as? String) ?? (rec["type"] as? String) ?? "",
                lat: rlat, lon: rlon,
                subtype: (rec["s"] as? String) ?? (rec["subtype"] as? String) ?? "",
                location: (rec["l"] as? String) ?? (rec["location"] as? String) ?? "",
                wiki: Self.sanitizedWikiTag(rec["w"] as? String),
                wikidata: rec["q"] as? String,
                website: Geocoder.nonEmpty(rec["ws"] as? String),
                phone: Geocoder.nonEmpty(rec["p"] as? String),
                brand: Geocoder.nonEmpty(rec["brand"] as? String)
            )
            hits.append((p, d))
        }
    }

    // MARK: - Category-index helpers (streetzim ≥ a485ce3)

    private func loadCategoryManifest(pair: (name: String, reader: ZimReader)) -> [String: Any]? {
        if let cached = categoryManifests[pair.name] { return cached }
        guard let entry = try? pair.reader.read(path: "category-index/manifest.json"),
              let json = try? JSONSerialization.jsonObject(with: entry.content) as? [String: Any]
        else { return nil }
        categoryManifests[pair.name] = json
        return json
    }

    private func loadCategoryChunk(pair: (name: String, reader: ZimReader), slug: String) -> [[String: Any]]? {
        let cacheKey = "__cat__:\(slug)"
        if let cached = chunks[pair.name]?[cacheKey] {
            touchChunk(zim: pair.name, prefix: cacheKey)
            return cached
        }
        guard let entry = try? pair.reader.read(path: "category-index/\(slug).json"),
              let decoded = (try? JSONSerialization.jsonObject(with: entry.content)) as? [[String: Any]]
        else { return nil }
        cacheChunk(zim: pair.name, prefix: cacheKey, records: decoded)
        return decoded
    }

    /// The union of category slugs exposed by every loaded streetzim —
    /// drawn from `category-index/manifest.json` when present. Used by
    /// tool adapters to pin the `kinds` parameter to a known vocabulary
    /// so the model doesn't invent slugs or pass `kinds=[]`.
    public func categoryVocabulary() -> [String] {
        var set: Set<String> = []
        for pair in streetzimReaders {
            if let manifest = loadCategoryManifest(pair: pair),
               let categories = manifest["categories"] as? [String: Any]
            {
                for key in categories.keys { set.insert(key.lowercased()) }
            }
        }
        // Also expose common user-facing food / POI synonyms. They
        // aren't in the streetzim's literal category slugs, but
        // `scanRecords`'s filter-expansion maps them to real subtypes
        // (e.g. "restaurant" → amenity-with-food-name + fast_food).
        // Without this the schema's `enum` doesn't contain
        // "restaurant", "bar", etc., so the model is more likely to
        // invent strings that fall through filtering.
        set.formUnion(Self.userFacingKindSynonyms.keys)
        return set.sorted()
    }

    /// Synonym table mapping common English POI kinds to the
    /// {subtype} set or {name-keyword} patterns in the streetzim. Used
    /// by `scanRecords` to expand a caller's `kinds` filter so that
    /// "restaurant" matches real records even when the data tags them
    /// as generic `amenity` with a food-like name.
    static let userFacingKindSynonyms: [String: (subtypes: Set<String>, nameKeywords: [String])] = [
        "restaurant":   (subtypes: ["restaurant", "fast_food", "food_court"],
                         nameKeywords: ["restaurant", "pizzeria", "pizza", "bistro",
                                        "taqueria", "sushi", "ramen", "noodle",
                                        "taverna", "kitchen", "grill", "diner",
                                        "steakhouse", "burger", "bbq", "curry",
                                        "tacos", "chicken", "seafood", "thai",
                                        "vietnamese", "mexican", "italian",
                                        "chinese", "korean", "japanese"]),
        "food":         (subtypes: ["restaurant", "fast_food", "food_court", "cafe", "bar", "pub"],
                         nameKeywords: ["pizzeria", "pizza", "bistro", "sushi",
                                        "ramen", "taqueria", "kitchen", "grill"]),
        "cafe":         (subtypes: ["cafe"], nameKeywords: ["cafe", "coffee", "café"]),
        "coffee":       (subtypes: ["cafe"], nameKeywords: ["coffee", "cafe", "café",
                                                              "espresso", "roaster"]),
        "bar":          (subtypes: ["bar", "pub"], nameKeywords: ["bar", "pub", "tavern"]),
        "pub":          (subtypes: ["bar", "pub"], nameKeywords: ["pub", "tavern"]),
        "store":        (subtypes: ["shop", "clothing_store", "grocery"], nameKeywords: []),
        "shop":         (subtypes: ["shop", "clothing_store", "grocery"], nameKeywords: []),
        "groceries":    (subtypes: ["grocery"], nameKeywords: ["market", "grocery"]),
        "supermarket":  (subtypes: ["grocery"], nameKeywords: ["market", "supermarket"]),
        "gas":          (subtypes: ["fuel"], nameKeywords: ["gas station", "shell", "chevron", "76"]),
        "pharmacy":     (subtypes: ["pharmacy"], nameKeywords: ["pharmacy", "cvs", "walgreens"]),
        "hotel":        (subtypes: ["lodging", "hotel"], nameKeywords: ["hotel", "inn", "motel", "lodge"]),
        "lodging":      (subtypes: ["lodging", "hotel"], nameKeywords: ["hotel", "inn", "motel"]),
        "atm":          (subtypes: ["bank"], nameKeywords: ["atm"]),
        "bank":         (subtypes: ["bank"], nameKeywords: ["bank", "chase", "wells fargo",
                                                              "bank of america", "citibank"]),
        "hospital":     (subtypes: ["hospital"], nameKeywords: ["hospital", "medical center",
                                                                  "emergency"]),
        "park":         (subtypes: ["park"], nameKeywords: ["park"]),
        "school":       (subtypes: ["school"], nameKeywords: ["school", "academy"]),
        "church":       (subtypes: ["place_of_worship"], nameKeywords: ["church", "mosque",
                                                                          "temple", "synagogue"]),
        // Museum-family synonyms. Name keywords kept deliberately tight
        // (only unambiguous words) because the subtype="amenity"
        // fallback otherwise sweeps in false positives — e.g., a
        // keyword of "heritage" matched "Heritage Park Dental" (a
        // dentist's office) and surfaced it as the #1 museum.
        "museum":       (subtypes: ["museum"], nameKeywords: ["museum"]),
        "gallery":      (subtypes: ["gallery"], nameKeywords: ["gallery"]),
        "attraction":   (subtypes: ["tourism", "museum", "gallery", "viewpoint",
                                     "attraction", "zoo", "theme_park"],
                         nameKeywords: ["museum", "gallery", "zoo"]),
        "landmark":     (subtypes: ["tourism", "historic", "monument", "memorial"],
                         nameKeywords: ["memorial", "monument"]),
        "zoo":          (subtypes: ["zoo", "tourism"], nameKeywords: ["zoo", "aquarium"]),
        "library":      (subtypes: ["library"], nameKeywords: ["library"]),
        // Niche-cuisine / format synonyms.
        //
        // `subtypes` is DELIBERATELY EMPTY for these. We never want a
        // "pizza near me" query to match every restaurant in the set
        // — it should only match:
        //   1. Overture-style `pizza_restaurant` / `pizza_takeout` /
        //      etc.  Caught by the underscore-component-split matcher
        //      in `nearPlaces`: "pizza" is already in expandedSubtypes
        //      (from the user's raw filter) so any compound subtype
        //      whose components include "pizza" passes.
        //   2. Records whose subtype is a generic bucket
        //      (`restaurant`, `fast_food`, `cafe`, `amenity`, …) AND
        //      whose NAME contains one of the keywords — e.g. OSM's
        //      plain `restaurant` subtype on "Round Table Pizza".
        //      Driven by `nameKeywords` + the broadened
        //      generic-bucket fallback in `nearPlaces`.
        // An empty `subtypes` set keeps us honest — we only accept
        // evidence-backed matches.
        "pizza":        (subtypes: [], nameKeywords: ["pizza", "pizzeria"]),
        "pizzeria":     (subtypes: [], nameKeywords: ["pizza", "pizzeria"]),
        "sushi":        (subtypes: [], nameKeywords: ["sushi"]),
        "burger":       (subtypes: [], nameKeywords: ["burger"]),
        "ramen":        (subtypes: [], nameKeywords: ["ramen", "noodle"]),
        "taco":         (subtypes: [], nameKeywords: ["taco", "tacos", "taqueria"]),
        "tacos":        (subtypes: [], nameKeywords: ["taco", "tacos", "taqueria"]),
        "bbq":          (subtypes: [], nameKeywords: ["bbq", "barbecue", "smokehouse"]),
        "thai":         (subtypes: [], nameKeywords: ["thai"]),
        "indian":       (subtypes: [], nameKeywords: ["indian", "curry"]),
        "mexican":      (subtypes: [], nameKeywords: ["mexican", "taqueria"]),
        "italian":      (subtypes: [], nameKeywords: ["italian", "pizzeria", "trattoria"]),
        "chinese":      (subtypes: [], nameKeywords: ["chinese"]),
        "japanese":     (subtypes: [], nameKeywords: ["japanese", "sushi", "ramen"]),
        "korean":       (subtypes: [], nameKeywords: ["korean"]),
        "vietnamese":   (subtypes: [], nameKeywords: ["vietnamese", "pho"]),
        "vegan":        (subtypes: [], nameKeywords: ["vegan", "vegetarian"]),
        "vegetarian":   (subtypes: [], nameKeywords: ["vegan", "vegetarian"]),
        "bakery":       (subtypes: ["bakery"], nameKeywords: ["bakery", "patisserie"]),
        "ice_cream":    (subtypes: ["ice_cream"], nameKeywords: ["ice cream", "gelato", "frozen yogurt"]),
        "diner":        (subtypes: [], nameKeywords: ["diner"]),
        "brunch":       (subtypes: [], nameKeywords: ["brunch", "breakfast"]),
        "breakfast":    (subtypes: [], nameKeywords: ["brunch", "breakfast"]),
    ]

    /// Generic OSM / OMT / Overture subtype buckets that don't carry
    /// enough specificity on their own — when the user's query is a
    /// niche like "pizza" or "sushi" we require the record's NAME to
    /// back up the claim before matching. Records with a specific
    /// subtype (`italian_restaurant`, `coffee_shop`, …) don't need
    /// the name check — the subtype already answers the question.
    static let genericParentSubtypes: Set<String> = [
        "amenity", "restaurant", "fast_food", "food_court",
        "cafe", "shop", "tourism", "attraction", "leisure",
        "historic", "landuse", "poi",
    ]

    /// Maps a user-facing `kinds` term to the streetzim Find-page chip
    /// file(s) that hold its records (`category-index/chip-{id}.json`).
    /// MIRRORS streetzim's `cloud/chip_rules.py` (the build-time source of
    /// truth for the 11 chips). New `--no-llm-bundle` ZIMs ship these chip
    /// files — the same web data `places.html` loads — in place of the old
    /// `category-index/poi.json` LLM bundle. A term absent here has no chip
    /// and falls through to the search-data scan. Keep in sync with
    /// chip_rules.py's `CHIP_RULES`.
    static let chipsForKind: [String: [String]] = {
        // streetzim merged Restaurants and Cafés into one "food" chip
        // (Food & Drink, 2026-09-16; cloud/chip_rules.py). ZIMs built since
        // ship only `chip-food`, older ones `chip-restaurants`/`chip-cafes`:
        // list both and `nearPlaces` takes whichever the manifest declares.
        legacyChipsForKind.mapValues { chips in
            chips.contains(where: { $0 == "restaurants" || $0 == "cafes" }) ? chips + [mergedFoodChip] : chips
        }
    }()

    /// The Food & Drink chip of current ZIMs (restaurants + cafés).
    static let mergedFoodChip = "food"

    /// The category-index files to read for a chip (`chip-<id>`) or a
    /// light category (`<slug>`) around a point: the single file, every
    /// name-hash bucket `<base>-<suffix>`, or — for a geographic layout
    /// (`layout: "geo"`, `shards[i] = [s, w, n, e, count, bytes]` aligned
    /// with `sub_chunks`) — only the shards whose great-circle lower bound
    /// is within the radius (streetzim `cloud/chip_shards.py`, the viewer's
    /// `CHIP_SHARDS`). Shards of records without coordinates (null bbox)
    /// are skipped: nothing in them can be within a radius.
    static func categoryFiles(manifest: [String: Any], slug: String,
                              lat: Double, lon: Double, radiusKm: Double) -> [String] {
        let isChip = slug.hasPrefix("chip-")
        let wanted = isChip ? String(slug.dropFirst(5)) : slug
        let table = (manifest[isChip ? "chips" : "category_shards"] as? [String: Any]) ?? [:]
        guard let key = table.keys.first(where: { $0 == wanted })
                ?? table.keys.first(where: { $0.lowercased() == wanted.lowercased() }) else {
            return [slug]
        }
        let base = isChip ? "chip-\(key)" : key
        guard let meta = table[key] as? [String: Any],
              let subs = (meta["sub_chunks"] as? [Any])?.compactMap({ $0 as? String }), !subs.isEmpty
        else { return [base] }
        if (meta["layout"] as? String) == "geo", let rows = meta["shards"] as? [Any], rows.count == subs.count {
            return zip(subs, rows).compactMap { suffix, row in
                guard let r = row as? [Any], r.count >= 4,
                      let s = StreetzimSearch.doubleValue(r[0]), let w = StreetzimSearch.doubleValue(r[1]),
                      let n = StreetzimSearch.doubleValue(r[2]), let e = StreetzimSearch.doubleValue(r[3])
                else { return nil }
                return GeoShards.boxLowerBoundKm(lat: lat, lon: lon, s: s, w: w, n: n, e: e) <= radiusKm
                    ? "\(base)-\(suffix)" : nil
            }
        }
        return subs.map { "\(base)-\($0)" }
    }

    /// Chip ids per kind on ZIMs built before the Food & Drink merge.
    private static let legacyChipsForKind: [String: [String]] = [
        // restaurants
        "restaurant": ["restaurants"], "fast_food": ["restaurants"],
        "food_court": ["restaurants"], "diner": ["restaurants"],
        "food": ["restaurants", "cafes", "bars"],
        "pizza": ["restaurants"], "pizzeria": ["restaurants"],
        "sushi": ["restaurants"], "burger": ["restaurants"],
        "ramen": ["restaurants"], "taco": ["restaurants"], "tacos": ["restaurants"],
        "bbq": ["restaurants"], "thai": ["restaurants"], "indian": ["restaurants"],
        "mexican": ["restaurants"], "italian": ["restaurants"],
        "chinese": ["restaurants"], "japanese": ["restaurants"],
        "korean": ["restaurants"], "vietnamese": ["restaurants"],
        "vegan": ["restaurants"], "vegetarian": ["restaurants"],
        "brunch": ["restaurants"], "breakfast": ["restaurants"],
        "ice_cream": ["restaurants", "cafes"],
        // cafés
        "cafe": ["cafes"], "coffee": ["cafes"], "bakery": ["cafes"],
        // bars
        "bar": ["bars"], "pub": ["bars"], "beer": ["bars"], "nightclub": ["bars"],
        // hotels
        "hotel": ["hotels"], "lodging": ["hotels"], "motel": ["hotels"],
        "hostel": ["hotels"],
        // museums / landmarks
        "museum": ["museums"], "gallery": ["museums"],
        "attraction": ["museums", "landmarks"],
        "landmark": ["landmarks"], "monument": ["landmarks"],
        "memorial": ["landmarks"], "historic": ["landmarks"],
        // parks
        "park": ["parks"],
        // libraries
        "library": ["libraries"],
        // health
        "hospital": ["health"], "pharmacy": ["health"], "clinic": ["health"],
        "doctor": ["health"], "doctors": ["health"], "dentist": ["health"],
        "health": ["health"], "veterinary": ["health"], "vet": ["health"],
        // shops
        "shop": ["shops"], "store": ["shops"], "groceries": ["shops"],
        "grocery": ["shops"], "supermarket": ["shops"], "mall": ["shops"],
        "convenience": ["shops"],
        // fuel
        "gas": ["fuel"], "fuel": ["fuel"], "charging": ["fuel"],
        "charging_station": ["fuel"], "ev": ["fuel"],
    ]

    /// Max search-data records `near_places` will full-scan before giving
    /// up (to stay well under the iOS jetsam ceiling — a statewide ZIM has
    /// tens of millions). Chips serve specific kinds without scanning; this
    /// only bounds the generic / no-chip fallback.
    static let maxFullScanRecords = 500_000

    /// Common user phrasings → the canonical `chipsForKind` term they
    /// mean. Consulted by `chipsFor` and by `nearPlaces`' kind
    /// canonicalization so field phrasings land on the existing 11 chips
    /// instead of falling through to the (correctly) OOM-guarded — and
    /// thus empty — search-data scan. Values MUST be `chipsForKind` keys
    /// and never other synonym keys: both call sites apply the map
    /// exactly once. Kept small: only phrasings that unambiguously mean
    /// an existing chip belong here; anything else is served by the
    /// name-search fallback instead.
    static let kindSynonyms: [String: String] = [
        // fuel
        "petrol": "fuel", "petrol station": "fuel", "gasoline": "fuel",
        // health
        "drugstore": "pharmacy", "chemist": "pharmacy",
        "er": "hospital", "emergency room": "hospital",
        "urgent care": "clinic",
        // cafes
        "coffee house": "cafe", "coffeehouse": "cafe",
        "coffee shop": "coffee", "coffee_shop": "coffee",
        // bars
        "tavern": "bar", "boozer": "bar",
        // hotels
        "inn": "hotel", "bnb": "hotel", "b&b": "hotel",
        "bed and breakfast": "hotel",
        // museums
        "art gallery": "gallery",
        // parks
        "playground": "park", "garden": "park", "gardens": "park",
        // shops
        "bookstore": "shop", "bookshop": "shop", "market": "shop",
    ]

    /// Resolve a (possibly multi-word) `kinds` term to chip id(s),
    /// tolerating the phrasings models actually emit. Tries the term as-is,
    /// its synonym, the underscore form (`ice cream`→`ice_cream`), then
    /// each word (`coffee shop`→`coffee`→cafes, `gas station`→`gas`→fuel).
    /// Without this, a two-word kind missed every chip and fell through to
    /// the search-data scan — which jetsams the app on a statewide ZIM.
    static func chipsFor(_ kind: String) -> [String] {
        let k = kind.lowercased()
        if let c = chipsForKind[k] { return c }
        // Synonyms sit between the exact and word-split passes on
        // purpose: "bed and breakfast" must land on hotels via its
        // synonym before the word-split sees "breakfast" and misroutes
        // it to restaurants.
        if let canonical = kindSynonyms[k], let c = chipsForKind[canonical] { return c }
        let underscored = k.replacingOccurrences(of: " ", with: "_")
        if let c = chipsForKind[underscored] { return c }
        for word in k.split(separator: " ") {
            if let c = chipsForKind[String(word)] { return c }
        }
        return []
    }

    /// Kinds that should NARROW within their chip rather than return the
    /// whole chip — e.g. "pizza" maps to the restaurants chip but the user
    /// wants only pizza places, so scanRecords applies its subtype/name
    /// filter. Broad kinds (restaurant, cafe, hotel, …) are absent here and
    /// return the chip's full nearby slice, matching the web chip tap.
    static let nicheChipKinds: Set<String> = [
        "pizza", "pizzeria", "sushi", "burger", "ramen", "taco", "tacos",
        "bbq", "thai", "indian", "mexican", "italian", "chinese", "japanese",
        "korean", "vietnamese", "vegan", "vegetarian", "diner", "brunch",
        "breakfast", "bakery", "ice_cream",
        // Health-chip members. Unlike the restaurants chip — whose broad
        // term "restaurant" legitimately means the whole chip — the health
        // chip bundles distinct things (hospital, pharmacy, dentist, …)
        // with no single headline kind. Asking for "hospital" must return
        // hospitals only, NOT the whole chip, so each specific member
        // narrows via scanRecords' subtype filter. ("health" itself stays
        // broad = the whole chip.) Without this, near_places(kinds=
        // ["hospital"]) returned hospital(104)+dentist(87)+pharmacy(20)
        // and the caption read "Found 211 hospitals".
        "hospital", "pharmacy", "clinic", "doctor", "doctors", "dentist",
        "veterinary", "vet",
        // The museums chip includes landmarks and other tourism records.
        // Keep subtype/name evidence instead of labeling the entire chip.
        "museum", "gallery",
        // These share a chip with retail alcohol and production breweries.
        "bar", "pub", "nightclub", "coffee", "cafe",
    ]

    /// Return the streetzim `streetzim-meta.json` block (if present) for
    /// each loaded streetzim — or for just the named one. Streetzims
    /// built before generator commit a485ce3 don't ship this file; those
    /// entries are omitted rather than failing the call.
    public func zimInfo(zim: String?) async throws -> [[String: Any]] {
        let targets = readers.filter { zim == nil || $0.name == zim }
        var out: [[String: Any]] = []
        for pair in targets {
            guard let entry = try? pair.reader.read(path: "streetzim-meta.json"),
                  let json = try? JSONSerialization.jsonObject(with: entry.content) as? [String: Any]
            else { continue }
            var row = json
            row["zim"] = pair.name
            out.append(row)
        }
        return out
    }

    /// One-shot "what's near <text place>" convenience: geocode the
    /// place then nearPlaces at its lat/lon. The model can now call this
    /// with a single utterance-sized argument and get a useful answer
    /// without needing to chain tools itself.
    public func nearNamedPlace(
        place: String, radiusKm: Double, limit: Int,
        kinds: [String]?, zim: String?
    ) async throws -> (resolved: Place, result: NearPlacesResult) {
        // A named search area should prefer the settlement over a same-name
        // shop or street. Never silently substitute a longer substring match.
        var hits = try await geocodeResolved(query: place, limit: 1, zim: zim,
                                             kinds: ["place"], exactNameOnly: true)
        if hits.isEmpty {
            hits = try await geocodeResolved(query: place, limit: 1, zim: zim,
                                            kinds: nil, exactNameOnly: true)
        }
        guard let first = hits.first else { throw ZimServiceError.noMatch(place) }
        // Pin `nearPlaces` to the zim that resolved the name. Without this,
        // a nil/stale `zim` would send the follow-up scan against the wrong
        // streetzim and — on older ZIMs without a category-index — load
        // every prefix chunk (gigabytes, seconds).
        let result = try await nearPlaces(
            lat: first.place.lat, lon: first.place.lon,
            radiusKm: radiusKm, limit: limit,
            kinds: kinds, zim: first.zim,
            hasWiki: false
        )
        return (first.place, result)
    }

    public func routeFromPlaces(origin: String, destination: String, zim: String?) async throws
        -> (resolved: (origin: Place, destination: Place), route: Route, zimUsed: String?)
    {
        let streetzimNames = Set(streetzimReaders.map(\.name))
        let resolvedPreference: String? = {
            guard let zim, !zim.isEmpty else { return nil }
            if streetzimNames.contains(zim) { return zim }
            log("ignoring zim='\(zim)' (no matching streetzim loaded); trying all")
            return nil
        }()

        if let zim = resolvedPreference {
            return try await resolveAndRoute(origin: origin, destination: destination, zim: zim)
        }
        let candidates = streetzimReaders
        guard !candidates.isEmpty else { throw ZimServiceError.noStreetzim }
        var lastError: Error?
        var coverageError: Error?
        for pair in candidates {
            do {
                log("trying streetzim \(pair.name) for \(origin) → \(destination)")
                return try await resolveAndRoute(origin: origin, destination: destination, zim: pair.name)
            } catch {
                // A map where both places resolved but the trip fell outside
                // it says more than a later map that can't find the names.
                if case ZimServiceError.routeOutsideCoverage = error { coverageError = error }
                lastError = error
                continue
            }
        }
        throw coverageError ?? lastError ?? ZimServiceError.noMatch("\(origin) / \(destination)")
    }

    private func resolveAndRoute(origin: String, destination: String, zim: String) async throws
        -> (resolved: (origin: Place, destination: Place), route: Route, zimUsed: String?)
    {
        let oHits = try await geocode(query: origin, limit: 1, zim: zim, kinds: nil)
        let dHits = try await geocode(query: destination, limit: 1, zim: zim, kinds: nil)
        guard let o = oHits.first else { throw ZimServiceError.noMatch(origin) }
        guard let d = dHits.first else { throw ZimServiceError.noMatch(destination) }
        let route = try await planDrivingRoute(RouteRequest(
            originLat: o.lat, originLon: o.lon,
            destLat: d.lat, destLon: d.lon,
            zim: zim
        ))
        return ((origin: o, destination: d), route: route, zimUsed: zim)
    }

    // MARK: - Internal loaders

    private func pickStreetzim(_ zim: String?) throws -> (name: String, reader: ZimReader)? {
        try pickStreetzim(zim, containing: nil)
    }

    /// Like `pickStreetzim(_:)` but prefers a streetzim whose bbox
    /// contains `coord` when no valid zim name was passed. This avoids
    /// running a bare-lat/lon query against the alphabetically-first zim
    /// when a better-fitting one is loaded.
    private func pickStreetzim(
        _ zim: String?,
        containing coord: (lat: Double, lon: Double)?
    ) throws -> (name: String, reader: ZimReader)? {
        let candidates = streetzimReaders
        if candidates.isEmpty { return nil }
        if let name = zim, !name.isEmpty {
            if let match = candidates.first(where: { $0.name == name }) {
                return match
            }
            log("ignoring zim='\(name)' for streetzim tool (no matching streetzim loaded)")
        }
        if let coord {
            if let match = candidates.first(where: { pair in
                guard let bbox = loadBBox(pair: pair) else { return false }
                return bboxContains(bbox, lat: coord.lat, lon: coord.lon)
            }) {
                return match
            }
        }
        return candidates.first
    }

    /// True when (lat, lon) falls within the inclusive bbox. Does not
    /// handle antimeridian crossing — streetzim bboxes don't today.
    private func bboxContains(
        _ box: (minLat: Double, minLon: Double, maxLat: Double, maxLon: Double),
        lat: Double, lon: Double
    ) -> Bool {
        lat >= box.minLat && lat <= box.maxLat &&
            lon >= box.minLon && lon <= box.maxLon
    }

    private func loadBBox(pair: (name: String, reader: ZimReader))
        -> (minLat: Double, minLon: Double, maxLat: Double, maxLon: Double)?
    {
        if let cached = bboxes[pair.name] { return cached }
        guard let entry = try? pair.reader.read(path: "streetzim-meta.json"),
              let json = try? JSONSerialization.jsonObject(with: entry.content) as? [String: Any],
              let bb = json["bbox"] as? [String: Any],
              let minLat = (bb["minLat"] as? Double) ?? (bb["min_lat"] as? Double),
              let minLon = (bb["minLon"] as? Double) ?? (bb["min_lon"] as? Double),
              let maxLat = (bb["maxLat"] as? Double) ?? (bb["max_lat"] as? Double),
              let maxLon = (bb["maxLon"] as? Double) ?? (bb["max_lon"] as? Double)
        else {
            bboxes[pair.name] = .some(nil)
            return nil
        }
        let box = (minLat: minLat, minLon: minLon, maxLat: maxLat, maxLon: maxLon)
        bboxes[pair.name] = .some(box)
        return box
    }

    private func loadGraph(pair: (name: String, reader: ZimReader)) throws -> SZRGGraph {
        if let cached = graphs[pair.name] { return cached }
        // Spatial ZIMs can't be fed into the sync `aStar(graph:…)` code
        // path — they require async cell loading. Detect up front and
        // point callers at the new spatial API instead of silently
        // degrading (or worse, throwing a vague "no graph.bin" error).
        // `hasEntry`, not `read`: reading the spatial index here only to throw
        // it away cost a full index decode on every launch prewarm.
        if pair.reader.hasEntry(path: "routing-data/graph-cells-index.bin") {
            log("\(pair.name) uses the spatial SZCI layout — the current "
                + "ZimService A* path is monolithic; use `loadSpatialGraph` "
                + "+ the async spatial router instead, or repackage this ZIM "
                + "without --spatial-chunk-scale.")
            throw ZimServiceError.noStreetzim
        }
        let memStart = MemoryStats.physFootprintMB()
        log("loading routing-data/graph.bin from \(pair.name)…")
        // Prefer the single-entry layout. If it's missing, fall back to
        // the chunked layout — large regions (Japan, Europe) split the
        // graph across N byte-range entries to side-step libzim's per-
        // cluster size ceiling.
        let graphBytes: Data = try timed("read graph.bin") {
            try Self.readRoutingBlob(
                reader: pair.reader,
                primary: "routing-data/graph.bin",
                manifest: "routing-data/graph-chunk-manifest.json"
            )
        }
        log(String(format: "graph.bin = %.1f MB, parsing (skip geoms)…", Double(graphBytes.count) / 1_048_576))
        // Skip per-edge polyline decoding — A* only reads node positions
        // and edge distances. Saves ~600 MB on country-scale graphs. Any
        // client that wants precise polylines can reparse with decodeGeoms=true
        // (and attach the SZGM companion for v5 split ZIMs).
        let g = try timed("parse graph") {
            try SZRGGraph.parse(graphBytes, geomsData: nil, decodeGeoms: false)
        }
        let memAfter = MemoryStats.physFootprintMB()
        let est = g.estimatedBytes
        log(String(
            format: "graph: %d nodes · %d edges · est=%.0f MB · Δmem=%+.0f MB (parse→steady)",
            g.numNodes, g.numEdges, Double(est) / 1_048_576, memAfter - memStart
        ))
        graphs[pair.name] = g
        return g
    }

    /// Load a lazy, cell-based spatial graph from a ZIM that carries the
    /// SZCI index. Returns ``nil`` when the ZIM is monolithic (caller
    /// should fall back to the sync ``loadGraph`` / ``aStar`` path).
    ///
    /// The returned actor eager-holds only the SZCI index (names + cell
    /// metadata; legacy v1/v2 indexes also hold the node table — ~150 MB on
    /// Japan-scale ZIMs — while SZCI v3, what streetzim writes today, keeps
    /// coordinates in the cells). Cell buffers fetch lazily via
    /// ``pair.reader.read(path:)`` as the router and snapper walk into
    /// them; ``cacheLimit`` (cells) and ``maxResidentBytes`` bound the LRU.
    public func loadSpatialGraph(
        zimName: String,
        cacheLimit: Int = 32,
        maxResidentBytes: Int = 64 * 1024 * 1024
    ) throws -> SpatialGraph? {
        guard let pair = readers.first(where: { $0.name == zimName }) else {
            throw ZimServiceError.unknownZim(zimName)
        }
        guard let indexEntry = try pair.reader.read(path: "routing-data/graph-cells-index.bin")
        else {
            return nil
        }
        var idx = try SZCIIndex.parse(indexEntry.content)
        // SZCI v2 shards the node table out of the index — assemble it from
        // routing-data/nodes-scaled-NNN.bin before routing (nearestNode and
        // the A* heuristic both read node coords). v1 already inlined it;
        // v3 has none (coordinates come with each cell).
        if idx.version == 2 {
            idx.nodesScaled = try Self.loadNodeShards(idx, reader: pair.reader)
        }
        log(String(format: "spatial index loaded from %@: v%d · %d nodes · %d edges · %d cells",
                   pair.name, idx.version, idx.numNodes, idx.numEdges, idx.numCells))
        let reader = pair.reader
        return SpatialGraph(index: idx, cacheLimit: cacheLimit,
                            maxResidentBytes: maxResidentBytes) { cellId in
            // Cell file names: 5-digit zero-pad. Match the writer in
            // streetzim/cloud/repackage_zim.py `_emit_spatial_graph`.
            let path = String(format: "routing-data/graph-cell-%05d.bin", cellId)
            guard let entry = try reader.read(path: path) else {
                throw SZCIError.cellNotFound(cellId)
            }
            return entry.content
        }
    }

    /// Assemble the SZCI v2 node table from its
    /// `routing-data/nodes-scaled-NNN.bin` shards (3-digit zero-pad). Each
    /// shard holds up to `nodesPerShard` nodes × 8 bytes (lat_e7, lon_e7 as
    /// little-endian Int32); shard `i` lands at element offset
    /// `i * nodesPerShard * 2`. Mirrors the JS viewer's `loadNodeShards`.
    ///
    /// Every count here comes from an untrusted header — ZIMs arrive over P2P
    /// nearby-share, and this runs on the routing path. `numNodes` alone used
    /// to size the buffer, so 0xFFFFFFFF asked for ~34 GB (OOM jetsam) and
    /// `shard * nodesPerShard * 2 * 4` trapped on Int overflow before any
    /// bound was consulted (DS4 medium 2026-08-13). `SZCIIndex.parse` has
    /// already rejected shard triples that aren't ceil-consistent; what's left
    /// is to ground the count in bytes the archive actually carries, which is
    /// the v2 equivalent of v1's "needs N×8 bytes, have M". Probing the first
    /// and last shard pins it exactly: non-final shards are full, so
    /// `(shards-1) × nodesPerShard + lastShardNodes` IS `numNodes`, and a
    /// forged count can't survive without shipping the bytes to back it.
    private static func loadNodeShards(_ idx: SZCIIndex, reader: ZimReader) throws -> [Int32] {
        let nodeCount = idx.numNodes
        let shardCount = idx.numNodeShards
        let perShard = idx.nodesPerShard
        if nodeCount == 0 { return [] }
        // `%03d` below can only name 1000 shards, so a larger claim is forged
        // by construction — reject it before it multiplies into an offset.
        guard shardCount >= 1, shardCount <= 1000, perShard >= 1 else {
            throw SZCIError.truncated(
                "SZCI v2: \(shardCount) node shards × \(perShard) unusable "
                + "(nodes-scaled-%03d.bin names at most 1000)")
        }

        func readShard(_ i: Int) throws -> Data {
            let name = String(format: "routing-data/nodes-scaled-%03d.bin", i)
            guard let entry = try reader.read(path: name) else {
                throw SZCIError.truncated("SZCI v2: missing node shard \(name)")
            }
            guard entry.content.count % 8 == 0 else {
                throw SZCIError.truncated(
                    "SZCI v2: node shard \(i) is \(entry.content.count) B, not a multiple of 8")
            }
            return entry.content
        }

        let firstShard = try readShard(0)
        let lastShard = shardCount == 1 ? firstShard : try readShard(shardCount - 1)
        let lastNodes = lastShard.count / 8
        let impliedNodes = shardCount == 1
            ? lastNodes
            : (shardCount - 1) * perShard + lastNodes
        guard shardCount == 1 || firstShard.count / 8 == perShard,
              lastNodes >= 1, lastNodes <= perShard,
              impliedNodes == nodeCount
        else {
            throw SZCIError.truncated(
                "SZCI v2: header claims \(nodeCount) nodes but the shards carry "
                + "\(impliedNodes)")
        }

        var combined = [Int32](repeating: 0, count: nodeCount * 2)
        try combined.withUnsafeMutableBytes { rawDst in
            for shard in 0..<shardCount {
                let content: Data
                switch shard {
                case 0: content = firstShard
                case shardCount - 1: content = lastShard
                default: content = try readShard(shard)
                }
                // Overflow-checked even though the geometry checks above make
                // the product safe: this arithmetic is the one place a header
                // value reaches an unchecked `*`, and a trap here is a crash,
                // not a skipped ZIM.
                let (elements, elemOverflow) =
                    shard.multipliedReportingOverflow(by: perShard)
                let (byteOffset, byteOverflow) =
                    elements.multipliedReportingOverflow(by: 8)
                // A short middle shard would zero-fill a hole in the table
                // instead of failing, i.e. silently place nodes at (0, 0) —
                // so the full-shard invariant is enforced here too, not only
                // on the probed pair.
                let expectedNodes = shard == shardCount - 1 ? lastNodes : perShard
                guard !elemOverflow, !byteOverflow,
                      byteOffset >= 0, byteOffset <= rawDst.count,
                      content.count / 8 == expectedNodes,
                      content.count <= rawDst.count - byteOffset
                else {
                    throw SZCIError.truncated("SZCI v2: node shard \(shard) overruns node table")
                }
                // File bytes are little-endian Int32; on (LE) ARM a raw copy
                // into the Int32-backed buffer is the correct value.
                content.copyBytes(to: UnsafeMutableRawBufferPointer(
                    rebasing: rawDst[byteOffset ..< byteOffset + content.count]))
            }
        }
        return combined
    }

    /// Read a routing-graph-sized blob from a ZIM. If ``primary`` isn't an
    /// entry but ``manifest`` is, reassemble the chunked layout.
    /// ``SZRGError.noStreetzim``-style failures propagate as regular
    /// ``ZimServiceError.noStreetzim`` so upstream fallback logic is
    /// undisturbed.
    private static func readRoutingBlob(
        reader: ZimReader,
        primary: String,
        manifest manifestPath: String
    ) throws -> Data {
        if let entry = try reader.read(path: primary) {
            return entry.content
        }
        guard let manifest = try reader.read(path: manifestPath) else {
            throw ZimServiceError.noStreetzim
        }
        // Manifest lists chunk paths relative to its own directory.
        let dir: String
        if let slash = manifestPath.lastIndex(of: "/") {
            dir = String(manifestPath[..<manifestPath.index(after: slash)])
        } else {
            dir = ""
        }
        return try SZRGChunked.reassembleChunked(manifest: manifest.content) { chunkName in
            guard let ch = try reader.read(path: dir + chunkName) else {
                throw SZRGError.chunkedReassembly(
                    "chunk entry \(dir + chunkName) not found in ZIM"
                )
            }
            return ch.content
        }
    }

    private func loadManifest(pair: (name: String, reader: ZimReader)) throws -> [String: Int] {
        if let cached = manifests[pair.name] { return cached }
        log("loading search-data/manifest.json from \(pair.name)…")
        guard let entry = try pair.reader.read(path: "search-data/manifest.json") else {
            manifests[pair.name] = [:]
            return [:]
        }
        // A manifest that does not parse is treated like an empty one: the
        // key is read directly, as on a legacy ZIM without a manifest.
        let parsed = (try? JSONSerialization.jsonObject(with: entry.content)) as? [String: Any] ?? [:]
        let manifest = StreetzimSearch.Manifest(json: parsed)
        searchManifests[pair.name] = manifest
        manifests[pair.name] = manifest.chunks
        return manifest.chunks
    }

    /// Every leaf the viewer would read for a whole prefix (`expandPrefix`:
    /// a plain chunk, its sub_chunks, recursive or tree-shaped fan-out).
    /// Empty when the prefix holds nothing. `loadManifest(pair:)` must have
    /// run first.
    func subChunkLeaves(
        pair: (name: String, reader: ZimReader), prefix: String
    ) -> [String] {
        guard let m = searchManifests[pair.name] else { return [] }
        var seen = Set<String>()
        var out: [String] = []
        m.expand(prefix, seen: &seen, into: &out)
        return out
    }

    private func loadChunk(
        pair: (name: String, reader: ZimReader), prefix: String
    ) throws -> [[String: Any]] {
        if let cached = chunks[pair.name]?[prefix] {
            touchChunk(zim: pair.name, prefix: prefix)
            return cached
        }
        log("loading search-data/\(prefix).json from \(pair.name)…")
        guard let entry = try pair.reader.read(path: "search-data/\(prefix).json") else {
            return []
        }
        let parsed = (try? JSONSerialization.jsonObject(with: entry.content)) as? [[String: Any]] ?? []
        cacheChunk(zim: pair.name, prefix: prefix, records: parsed)
        return parsed
    }

    /// Cache raw JSON, whose byte size is measurable. Decode only small
    /// batches, retaining matching rows rather than every shard dictionary.
    /// `loadMatchingChunk` without collecting: each kept record (and its
    /// index in the leaf) goes to `each`.
    private func scanChunk(
        pair: (name: String, reader: ZimReader), leaf: String, bytesRead: inout Int,
        where keep: ([String: Any]) -> Bool, each: ([String: Any], Int) throws -> Void
    ) throws {
        guard let data = try leafData(pair: pair, leaf: leaf, bytesRead: &bytesRead) else { return }
        searchLeafScans += 1
        try FilteredPlaceJSON.scan(data, where: keep, each: each)
    }

    /// Search leaves decoded by geocodes so far (tests: a leaf several query
    /// variants need is decoded once per ZIM).
    private var searchLeafScans = 0
    func searchLeafScanCount() -> Int { searchLeafScans }

    private func loadMatchingChunk(
        pair: (name: String, reader: ZimReader), leaf: String, bytesRead: inout Int,
        where keep: ([String: Any]) -> Bool
    ) throws -> [[String: Any]] {
        guard let data = try leafData(pair: pair, leaf: leaf, bytesRead: &bytesRead) else { return [] }
        return try FilteredPlaceJSON.matching(data, where: keep)
    }

    /// A search leaf's raw bytes, through the byte-budgeted LRU.
    private func leafData(
        pair: (name: String, reader: ZimReader), leaf: String, bytesRead: inout Int
    ) throws -> Data? {
        try Task.checkCancellation()
        let key = LeafKey(zim: pair.name, leaf: leaf)
        let data: Data
        if let cached = leafChunks[key] {
            touchLeaf(key)
            data = cached
        } else {
            log("loading search-data/\(leaf).json from \(pair.name)…")
            let owned: Data? = try autoreleasepool {
                guard let entry = try pair.reader.read(path: "search-data/\(leaf).json") else { return nil }
                // libzim exposes a zero-copy slice whose owner can be an
                // entire decompressed cluster. Cache our own exact-size bytes,
                // not a slice that silently pins a much larger allocation.
                return entry.content.withUnsafeBytes { Data($0) }
            }
            guard let owned else { return nil }
            data = owned
            while !leafLRU.isEmpty && (cachedLeafBytes + data.count > Self.maxCachedLeafBytes
                || leafLRU.count >= Self.maxCachedLeaves) {
                let victim = leafLRU.removeFirst()
                if let evicted = leafChunks.removeValue(forKey: victim) { cachedLeafBytes -= evicted.count }
            }
            if data.count <= Self.maxCachedLeafBytes {
                leafChunks[key] = data
                leafLRU.append(key)
                cachedLeafBytes += data.count
            }
        }
        bytesRead += data.count
        return data
    }

    // MARK: - Chunk-cache LRU

    /// Budget on total records the chunk cache may pin: one full-scan's
    /// worth. A second ZIM's scan (or a long geocode session) evicts the
    /// least-recently-used chunks instead of accumulating without bound.
    static let maxCachedChunkRecords = maxFullScanRecords

    /// Raw-byte + leaf-count budgets for the fan-out leaf cache — small
    /// enough that even a session of hot-prefix geocodes stays tens of
    /// MB, not the multi-GB an unbounded shard cache once reached.
    static let maxCachedLeafBytes = 24 * 1024 * 1024
    static let maxCachedLeaves = 64

    private func touchLeaf(_ key: LeafKey) {
        guard let idx = leafLRU.firstIndex(of: key),
              idx != leafLRU.count - 1
        else { return }
        leafLRU.append(leafLRU.remove(at: idx))
    }

    private func touchChunk(zim: String, prefix: String) {
        guard let idx = chunkLRU.firstIndex(where: { $0.zim == zim && $0.prefix == prefix }),
              idx != chunkLRU.count - 1
        else { return }
        let key = chunkLRU.remove(at: idx)
        chunkLRU.append(key)
    }

    private func cacheChunk(zim: String, prefix: String, records: [[String: Any]]) {
        if chunks[zim]?[prefix] != nil {
            touchChunk(zim: zim, prefix: prefix)
            return
        }
        chunks[zim, default: [:]][prefix] = records
        chunkLRU.append((zim, prefix))
        // Empty chunks still count 1 so a flood of misses can't grow the
        // bookkeeping arrays unboundedly.
        cachedChunkRecords += max(records.count, 1)
        while cachedChunkRecords > Self.maxCachedChunkRecords, chunkLRU.count > 1 {
            let victim = chunkLRU.removeFirst()
            if let evicted = chunks[victim.zim]?.removeValue(forKey: victim.prefix) {
                cachedChunkRecords -= max(evicted.count, 1)
                log("chunk cache evicted \(victim.zim)/\(victim.prefix) (\(evicted.count) records)")
            }
        }
    }
}
