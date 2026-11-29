// SPDX-License-Identifier: MIT
//
// Transport-agnostic MCP tool adapter.
//
// Exposes the seven MCPZim tools — four core plus three streetzim-only — as
// JSON schemas plus a single async JSON dispatch entrypoint. Host apps plug
// this into whatever transport they use:
//
//   * OpenAI-style function calling (just feed `toolList` into the model call).
//   * The official Swift MCP SDK (register each tool with `Server.addTool`,
//     forwarding the args dict to `dispatch(tool:args:)`).
//   * Direct in-process Swift calls (skip this file entirely and use
//     `ZimService` directly).
//
// Keeping this transport-agnostic means MCPZimKit has zero external deps and
// upgrades to the Swift MCP SDK don't ripple into this package's API.

import Foundation
import os

public struct MCPTool: Sendable {
    public let name: String
    public let description: String
    /// JSON Schema for the tool's input, encoded as `Data` (UTF-8 JSON).
    /// Transport wrappers that want a `[String: Any]` can `JSONSerialization`
    /// decode this on the way out.
    public let inputSchemaJSON: Data
}

public struct MCPToolRegistry: Sendable {
    public let tools: [MCPTool]
}

/// Which slice of the tool catalogue to publish. The full surface exposes
/// raw-coordinate tools (`near_places`, `geocode`, `plan_driving_route`)
/// which are convenient for programmatic callers but a persistent footgun
/// for an LLM — the model routinely passes text where coordinates go, or
/// defaults lat/lon to 0. The conversational surface hides those and
/// keeps only tools that take free-text names.
public enum ToolSurface: Sendable {
    case conversational
    case full
}

/// Snapshot of the host's "current location" at tool-dispatch time. Supplied
/// by the host via `HostStateProvider` so tools like `what_is_here` don't
/// need iOS frameworks in the pure-Swift MCPZimKit layer.
public struct LocationSnapshot: Sendable {
    public let lat: Double
    public let lon: Double
    public init(lat: Double, lon: Double) {
        self.lat = lat; self.lon = lon
    }
}

/// Snapshot of an active driving route. Mirrors the minimum `ActiveRoute`
/// shape the host tracks — enough to answer "how much longer?" without
/// re-running the routing graph. Host converts its own state into this
/// shape inside `HostStateProvider`.
public struct RouteSnapshot: Sendable {
    public struct Coordinate: Sendable {
        public let lat: Double
        public let lon: Double
        public init(lat: Double, lon: Double) {
            self.lat = lat; self.lon = lon
        }
    }
    public let origin: Coordinate
    public let destination: Coordinate
    public let originName: String
    public let destinationName: String
    public let totalDistanceMeters: Double
    public let totalDurationSeconds: Double
    /// Polyline vertices; parallel to `cumulativeDistanceMeters`.
    public let polyline: [Coordinate]
    /// Cumulative path distance up to each polyline index.
    /// `.last == totalDistanceMeters`.
    public let cumulativeDistanceMeters: [Double]
    public let turnByTurn: [String]

    public init(
        origin: Coordinate, destination: Coordinate,
        originName: String, destinationName: String,
        totalDistanceMeters: Double, totalDurationSeconds: Double,
        polyline: [Coordinate],
        cumulativeDistanceMeters: [Double],
        turnByTurn: [String]
    ) {
        self.origin = origin
        self.destination = destination
        self.originName = originName
        self.destinationName = destinationName
        self.totalDistanceMeters = totalDistanceMeters
        self.totalDurationSeconds = totalDurationSeconds
        self.polyline = polyline
        self.cumulativeDistanceMeters = cumulativeDistanceMeters
        self.turnByTurn = turnByTurn
    }
}

extension RouteSnapshot {
    /// Snap `current` to the nearest polyline vertex, then derive how much
    /// of the route is left. Same math the iOS host's `RouteProgress` runs;
    /// duplicated here so MCPZimKit doesn't depend on the iOS-side type.
    public func remaining(at current: Coordinate)
        -> (remainingMeters: Double, remainingSeconds: Double, fractionDone: Double)
    {
        guard polyline.count >= 2 else {
            return (totalDistanceMeters, totalDurationSeconds, 0)
        }
        // Only the argmin matters here, so rank by equirectangular squared
        // distance with the fixed GPS origin's cos hoisted out — the old
        // per-vertex haversine re-ran sin/cos/asin against the constant
        // origin for every vertex of a city-drive polyline on each
        // "how much longer?" call.
        var bestIdx = 0
        var bestD = Double.infinity
        let cosLat = cos(current.lat * .pi / 180)
        for (i, p) in polyline.enumerated() {
            let dLat = p.lat - current.lat
            let dLon = (p.lon - current.lon) * cosLat
            let d = dLat * dLat + dLon * dLon
            if d < bestD { bestD = d; bestIdx = i }
        }
        let covered = bestIdx < cumulativeDistanceMeters.count
            ? cumulativeDistanceMeters[bestIdx] : 0
        let remainingMeters = max(0, totalDistanceMeters - covered)
        let fraction = totalDistanceMeters > 0
            ? 1.0 - (remainingMeters / totalDistanceMeters) : 0
        let remainingSeconds = totalDurationSeconds * (1.0 - fraction)
        return (remainingMeters, remainingSeconds, fraction)
    }

    static func haversineMetersApprox(
        _ lat1: Double, _ lon1: Double, _ lat2: Double, _ lon2: Double
    ) -> Double {
        let R = 6_371_000.0
        let rlat1 = lat1 * .pi / 180
        let rlat2 = lat2 * .pi / 180
        let dlat = (lat2 - lat1) * .pi / 180
        let dlon = (lon2 - lon1) * .pi / 180
        let a = sin(dlat / 2) * sin(dlat / 2)
            + cos(rlat1) * cos(rlat2) * sin(dlon / 2) * sin(dlon / 2)
        return 2 * R * asin(min(1.0, sqrt(a)))
    }
}

/// Snapshot the host feeds in at dispatch time. Either field may be nil —
/// tools that need a missing piece (e.g. `route_status` with no active
/// route) return a clear error instead of failing.
public struct HostStateSnapshot: Sendable {
    public let activeRoute: RouteSnapshot?
    public let currentLocation: LocationSnapshot?
    public init(activeRoute: RouteSnapshot?, currentLocation: LocationSnapshot?) {
        self.activeRoute = activeRoute
        self.currentLocation = currentLocation
    }
}

/// Host-supplied closure for pulling "current world state" into a tool
/// call. When nil, `route_status` / `what_is_here` are still registered
/// but reject with a clear error so the model learns to stop calling
/// them. Mark sendable since actors dispatch it on arbitrary executors.
public typealias HostStateProvider = @Sendable () async -> HostStateSnapshot

/// Optional post-processor for `search` tool hits. Takes the user's
/// query text + the BM25-ranked hit list and returns a possibly-
/// reordered (and possibly-shortened) list. Hosted outside MCPZimKit
/// so downstream callers can plug in platform-specific rerankers
/// (e.g. `NLContextualEmbedding` on Apple platforms) without pulling
/// those dependencies into this package.
public typealias HitReranker = @Sendable (_ query: String, _ hits: [SearchHitResult]) async -> [SearchHitResult]

public actor MCPToolAdapter {
    /// Routed to `os.Logger` so diagnostics surface via
    /// `idevicesyslog` (plain `print` goes to stderr and is dropped
    /// by the device side). Host streamers see
    /// `Tool.MCPToolAdapter.…` when filtering.
    static let toolLog = Logger(
        subsystem: "org.mcpzim.MCPZimChat",
        category: "MCPToolAdapter"
    )

    private let service: any ZimService
    private let hasStreetzim: Bool
    private let surface: ToolSurface
    /// Category slugs advertised by the loaded streetzim(s), cached at
    /// construction time. Surfaced into the `kinds` parameter schema so
    /// MCP clients see the exact OSM vocabulary their data supports.
    private let categoryVocabulary: [String]

    /// Installed by the host if a semantic reranker is available. When
    /// set, we over-fetch BM25 candidates and let the reranker choose
    /// the top K — the model then sees the semantically-closest hits
    /// first, not just the keyword-densest.
    private var hitReranker: HitReranker?

    /// Optional closure the host installs so location-aware tools
    /// (`route_status`, `what_is_here`) can read the latest active
    /// route + GPS fix at dispatch time. Nil means the tools still
    /// register (so model behaviour doesn't branch on host identity)
    /// but reject with a clear error.
    private var hostStateProvider: HostStateProvider?

    public init(
        service: any ZimService,
        hasStreetzim: Bool,
        surface: ToolSurface = .full,
        categoryVocabulary: [String] = [],
        hostStateProvider: HostStateProvider? = nil
    ) {
        self.service = service
        self.hasStreetzim = hasStreetzim
        self.surface = surface
        self.categoryVocabulary = categoryVocabulary
        self.hostStateProvider = hostStateProvider
    }

    /// Install (or clear) a semantic reranker. Passing `nil` drops
    /// back to plain BM25 order.
    public func installHitReranker(_ reranker: HitReranker?) {
        self.hitReranker = reranker
    }

    /// Install (or clear) the host-state provider. Called post-construction
    /// because the host usually builds the adapter before its route /
    /// location state actors are wired up.
    public func installHostStateProvider(_ provider: HostStateProvider?) {
        self.hostStateProvider = provider
    }

    public static func from(
        service: any ZimService,
        surface: ToolSurface = .full,
        hostStateProvider: HostStateProvider? = nil
    ) async -> MCPToolAdapter {
        let inventory = (try? await service.inventory()) ?? InventoryResult(zims: [], capabilities: [])
        let hasStreetzim = inventory.zims.contains { $0.kind == .streetzim && $0.hasRoutingData }
        let vocab: [String]
        if let concrete = service as? DefaultZimService {
            vocab = await concrete.categoryVocabulary()
        } else {
            vocab = []
        }
        return MCPToolAdapter(
            service: service,
            hasStreetzim: hasStreetzim,
            surface: surface,
            categoryVocabulary: vocab,
            hostStateProvider: hostStateProvider
        )
    }

    /// Built once and cached: hosts read `registry`/`toolList` every LLM
    /// turn, and rebuilding re-serialised every dynamic schema
    /// (JSONSerialization with .sortedKeys) for data that is immutable
    /// after init.
    private var registryCache: MCPToolRegistry?

    public var registry: MCPToolRegistry {
        if let cached = registryCache { return cached }
        let built = buildRegistry()
        registryCache = built
        return built
    }

    private func buildRegistry() -> MCPToolRegistry {
        // Phase-B tool cull (2026-04-23): the model's declared menu is now
        // 10 tools (down from 21). Pruned tools kept their dispatch
        // handlers, so existing transcripts / retained conversations that
        // still reference them continue to work — they're just no longer
        // declared, so the model doesn't see them in the system turn.
        // Memory win: ~1-2 k fewer tokens in the preamble; peak RSS drops
        // ~500 MB on our 3-turn eval scenarios. See ON_DEVICE_MODEL_REPORT
        // and EXTENDED_CONTEXT_EVAL.md for the Phase A data that drove this.
        //
        // Dropped (dispatch-only from here):
        //   list_libraries, get_article, list_article_sections,
        //   get_article_by_title, get_main_page, zim_info,
        //   near_named_place, nearby_stories_at_place,
        //   plan_driving_route, show_map, geocode
        //
        // Merged behaviour:
        //   - near_places now accepts optional `place` (free-text). When
        //     set, the adapter geocodes internally — the model doesn't need
        //     a separate `near_named_place` tool.
        //   - nearby_stories same treatment for the Wikipedia-linked variant.
        var tools: [MCPTool] = [
            MCPTool(
                name: "search",
                description:
                    "Keyword full-text search across every loaded ZIM — use "
                    + "ONLY when you don't already know the article's title. "
                    + "If the user named the entity (\"tell me about Palo "
                    + "Alto\", \"read the HP Garage article\") call "
                    + "`article_overview` / `narrate_article` DIRECTLY with "
                    + "`title` set to the entity — don't waste a round-trip "
                    + "on search first. Pass SHORT KEYWORDS (article titles, "
                    + "proper nouns), not full sentences. "
                    + "Good: `query=\"Aspirin\"`, `query=\"Marie Curie\"`. "
                    + "Bad: `query=\"what is aspirin used for\"`. "
                    + "For LOCATION questions (\"what's in X\", \"near X\", "
                    + "\"around X\") prefer `near_places` with a `place` arg. "
                    + "Returns paths, titles, AND a ~200-char snippet from "
                    + "each hit's lead paragraph. READ THE SNIPPETS before "
                    + "picking — the top BM25 match isn't always the "
                    + "topically-closest one.",
                inputSchemaJSON: Self.searchSchema
            ),
            MCPTool(
                name: "get_article_section",
                description: "Fetch an article's content. Pass `section` to get "
                    + "just one named section, or omit / pass `section: \"lead\"` "
                    + "to get the introduction. Use after deciding from a "
                    + "search hit or `article_overview` response which "
                    + "section you want. Pass `title` (e.g. \"Palo Alto\") "
                    + "OR `path` (e.g. \"A/Palo_Alto\") — either works.",
                inputSchemaJSON: Self.articleSectionSchema
            ),
            MCPTool(
                name: "article_overview",
                description:
                    "THE tool for SINGLE-ENTITY encyclopedic queries — "
                    + "one subject, one article: \"tell me about X\", "
                    + "\"what is X\", \"give me an overview of X\", \"who "
                    + "is X\". Pass `title` DIRECTLY with the entity "
                    + "name. Returns the lead + a few major narrative "
                    + "sections + the full outline "
                    + "(`available_sections`) so you can pick a "
                    + "follow-up `get_article_section` without a "
                    + "separate list call. "
                    + "**NOT** for multi-entity questions (\"A vs B\", "
                    + "\"relations between X and Y\", \"compare X with "
                    + "Y\") — those go to `compare_articles` with "
                    + "`titles: [A, B]`. "
                    + "**NOT** for location-scoped \"what's around X\" "
                    + "/ \"interesting stories about X\" / \"things to "
                    + "see in X\" — those are `nearby_stories(place:)` "
                    + "(Wikipedia-linked places) or `near_places` "
                    + "(general place search). The difference: "
                    + "`article_overview(title: \"Palo Alto\")` returns "
                    + "the Wikipedia page about Palo Alto; "
                    + "`nearby_stories(place: \"Palo Alto\")` returns "
                    + "Wikipedia excerpts for places IN Palo Alto. "
                    + "**NOT** for \"where am I\" (use `what_is_here`). "
                    + "**NOT** for \"read me the article aloud\" (use "
                    + "`narrate_article`).",
                inputSchemaJSON: Self.articleOverviewSchema
            ),
            MCPTool(
                name: "compare_articles",
                description:
                    "THE tool for ANY two-entity question: comparisons "
                    + "(\"how is X different from Y\", \"compare X and Y\"), "
                    + "relations (\"how have A and B gotten along\", "
                    + "\"relations between A and B\"), diffs, contrasts. "
                    + "Pass `titles: [A, B]` (2–4 entities). Internally "
                    + "probes for a dedicated Wikipedia relations article "
                    + "(\"A–B relations\", \"Foreign relations of A\") "
                    + "when exactly 2 titles are given — for e.g. "
                    + "countries / organizations that have one — and "
                    + "returns that. Otherwise pulls each entity's lead + "
                    + "top narrative sections in a side-by-side payload. "
                    + "Pass `section` to align on a named topic "
                    + "(e.g. `section=\"History\"`). Use this instead of "
                    + "calling `article_overview` twice.",
                inputSchemaJSON: Self.compareArticlesSchema
            ),
            MCPTool(
                name: "narrate_article",
                description:
                    "THE tool for \"read me the article\" / \"read "
                    + "aloud\" / \"recite the article about X\" / "
                    + "\"read the full piece\" — the user wants to "
                    + "HEAR the Wikipedia article body verbatim. "
                    + "**NOT** for \"tell me something interesting\" "
                    + "(that's `nearby_stories` if location-scoped, or "
                    + "`article_overview` if topic-scoped). **NOT** "
                    + "for \"tell me about X\" (that's "
                    + "`article_overview`). Pass `title` directly. "
                    + "Returns the full article body cleaned for "
                    + "narration; the host streams it straight to TTS "
                    + "with no model summarisation afterward.",
                inputSchemaJSON: Self.narrateArticleSchema
            ),
        ]
        if hasStreetzim {
            tools.append(contentsOf: [
                MCPTool(
                    name: "route_from_places",
                    description:
                        "Plan a driving route between two free-text place names "
                        + "(or \"my location\" as the origin). Returns distance, "
                        + "duration, polyline, and turn-by-turn instructions. "
                        + "The host renders the map automatically — no need for "
                        + "a separate \"show the map\" call.",
                    inputSchemaJSON: Self.routeFromPlacesSchema
                ),
                MCPTool(
                    name: "near_places",
                    description:
                        Self.nearPlacesProtocolBlurb
                        + " Pass `place` (free-text) for \"what's around "
                        + "<place>\" — the tool geocodes internally. Omit "
                        + "`place` and pass explicit `lat`/`lon` (or just "
                        + "rely on the user's current coordinates from the "
                        + "system preamble) for \"what's around me\" / "
                        + "\"nearest ___\" queries.",
                    inputSchemaJSON: Self.nearPlacesSchema(vocabulary: categoryVocabulary)
                ),
                MCPTool(
                    name: "locate",
                    description:
                        "Resolve a SINGLE named place — a venue, landmark, "
                        + "hospital, school, business, or address — to its "
                        + "location and show it on the map. THE tool for "
                        + "\"where is <X>?\" / \"show me <X>\" / \"find <X>\" "
                        + "/ \"take me to <X>\" when X names a specific place. "
                        + "Centers the map on the resolved place and drops a "
                        + "labeled pin. Use this — NOT `near_places` (which "
                        + "answers \"what's NEAR X\" with a list) and NOT "
                        + "`article_overview` / `get_article_section` (those "
                        + "fetch Wikipedia articles, not map locations). Pass "
                        + "the full place name as `place`.",
                    inputSchemaJSON: Self.locateSchema
                ),
                // Composite "tell me something interesting" tool — wraps
                // near_places(has_wiki=true) + parallel lead-paragraph
                // fetches so the model gets story-ready excerpts on one
                // call instead of stitching together N article fetches.
                MCPTool(
                    name: "nearby_stories",
                    description:
                        "THE tool for \"tell me something interesting "
                        + "about where I am\" / \"tell me something "
                        + "interesting about <place>\" / \"stories "
                        + "about this neighborhood\" / \"history of "
                        + "downtown Portland\" / \"what's notable "
                        + "around here\". Returns 3–5 story-ready "
                        + "Wikipedia excerpts (~1–2 paragraphs each) "
                        + "from places tagged with a Wikipedia "
                        + "article. Pass `place` (free-text) for a "
                        + "named location; omit `place` to anchor on "
                        + "the user's current GPS. Optional `kinds` "
                        + "narrows the category (museums, parks, "
                        + "historic sites). "
                        + "**NOT** for \"tell me about <topic>\" "
                        + "without a location (use "
                        + "`article_overview`). **NOT** for \"read me "
                        + "the article\" (use `narrate_article`).",
                    inputSchemaJSON: Self.nearbyStoriesSchema(vocabulary: categoryVocabulary)
                ),
                MCPTool(
                    name: "what_is_here",
                    description:
                        "Answer ONLY these exact questions: \"where am I?\" / "
                        + "\"what neighborhood is this?\" / \"what city am "
                        + "I in?\". Reverse-geocodes the USER'S CURRENT GPS "
                        + "to the nearest named place (admin / neighborhood "
                        + "/ city) and pulls its Wikipedia lead if there "
                        + "is one. DO NOT use for \"tell me about <named "
                        + "place>\" — that's `article_overview`.",
                    inputSchemaJSON: Self.whatIsHereSchema
                ),
                MCPTool(
                    name: "route_status",
                    description:
                        "Check progress on the currently-active driving route. "
                        + "Use for \"how much longer?\" / \"what's my next "
                        + "turn?\" / \"am I there yet?\". Takes no arguments "
                        + "— reads the last planned route (via "
                        + "`route_from_places`) and the host's live GPS "
                        + "fix, returns remaining distance, ETA, progress "
                        + "%, and the next leg. Errors if no route is "
                        + "active.",
                    inputSchemaJSON: Self.emptyObjectSchema
                ),
                MCPTool(
                    name: "distance_to",
                    description:
                        "THE tool for \"how far is X?\" / \"which way is "
                        + "X?\" / \"can I walk to X?\" — returns the "
                        + "straight-line distance, compass direction "
                        + "(e.g. \"north-east\"), and a rough walking-time "
                        + "estimate from the user's position to a named "
                        + "place. Pass `place` (free-text; geocoded "
                        + "internally) or explicit `lat`+`lon`. "
                        + "**NOT** for full directions (use "
                        + "`route_from_places`) and **NOT** for \"what's "
                        + "near X\" (use `near_places`).",
                    inputSchemaJSON: Self.distanceToSchema
                ),
            ])
        }
        return MCPToolRegistry(tools: tools)
    }

    /// Host-only shortcut: accepts only an exact saved ZIM result. Model tool
    /// arguments cannot create a pin by supplying invented coordinates.
    public static func savedMapResult(intent: DirectIntent, focus: ConversationFocus) -> [String: Any]? {
        guard intent.toolName == "locate",
              case .string(let name) = intent.args["place"],
              case .double(let lat) = intent.args["lat"],
              case .double(let lon) = intent.args["lon"],
              lat.isFinite, lon.isFinite, abs(lat) <= 90, abs(lon) <= 180,
              let saved = focus.lastList.first(where: {
                  $0.kind == .place && $0.name == name && $0.lat == lat && $0.lon == lon
              }) else { return nil }
        let hit = Place(name: saved.name, kind: "poi", lat: lat, lon: lon)
        var result = encodeNearPlaces(query: name, resolved: hit, radius: 0,
            result: NearPlacesResult(totalInRadius: 1, breakdown: ["poi": 1],
                                     results: [(place: hit, distanceMeters: 0)]))
        if let zim = saved.zim { result["zim"] = zim }
        return result
    }

    /// Dispatch a single tool call. `args` is the JSON object decoded from the
    /// host transport. Returns a JSON-encodable dictionary.
    public func dispatch(tool: String, args: [String: Any]) async throws -> [String: Any] {
        let args = try await sanitizeOptionalZimArg(args)
        switch tool {
        case "list_libraries":
            let inv = try await service.inventory()
            return Self.encodeInventory(inv)
        case "search":
            guard let query = Self.stringArg(args["query"]) else {
                return ["error": "search needs a non-empty `query` (a few short keywords, e.g. {\"query\": \"aspirin\"})."]
            }
            // Clamp to the schema bounds ("minimum":1,"maximum":50) before
            // any arithmetic — an unclamped model-supplied `limit` near
            // Int.max would trap the `* 2` overfetch below (DS4 medium).
            let requestedLimit = max(1, min(50, Self.intArg(args["limit"]) ?? 10))
            let kindString = args["kind"] as? String
            let kind = kindString.flatMap { ZimKind(rawValue: $0) }
            // Over-fetch BM25 candidates when a reranker is wired up
            // so it has a broader pool to re-order.
            let fetchLimit = (hitReranker == nil)
                ? requestedLimit
                : max(requestedLimit * 2, 20)
            var hits = try await service.search(query: query, limit: fetchLimit, kind: kind)
            // Auto-fallback when a `kind` filter returns nothing (or
            // only a trickle) — small models routinely set
            // `kind="mdwiki"` on unrelated queries because the system
            // preamble mentioned mdwiki for medical questions. Don't
            // punish the user for that guess.
            if kind != nil, hits.count < 3 {
                let wider = try await service.search(query: query, limit: fetchLimit, kind: nil)
                var merged = hits
                var seen = Set(hits.map { "\($0.zim)\t\($0.path)" })
                for h in wider {
                    let key = "\(h.zim)\t\(h.path)"
                    if seen.contains(key) { continue }
                    seen.insert(key)
                    merged.append(h)
                }
                hits = merged
            }
            if let rerank = hitReranker {
                hits = await rerank(query, hits)
            }
            let top = Array(hits.prefix(requestedLimit))
            return ["query": query, "count": top.count, "hits": top.map(Self.encodeHit)]
        case "get_article":
            let path = (args["path"] as? String) ?? ""
            let zim = args["zim"] as? String
            let art = try await service.article(path: path, zim: zim)
            return Self.encodeArticle(art)
        case "list_article_sections":
            let path = (args["path"] as? String) ?? ""
            let zim = args["zim"] as? String
            let parsed = try await service.articleSections(path: path, zim: zim)
            return [
                "zim": parsed.zim,
                "path": path,
                "title": parsed.title,
                "count": parsed.sections.count,
                "sections": parsed.sections.map { s -> [String: Any] in
                    [
                        "title": s.title.isEmpty ? "lead" : s.title,
                        "level": s.level,
                        "bytes": s.bytes,
                    ]
                },
            ]
        case "get_article_section":
            // The tool description (and the host prompt) say "pass `title`
            // OR `path`", but this read only `path`: a title-only call looked
            // up path "" and returned "not found: ".
            guard let path = Self.stringArg(args["path"]) else {
                guard Self.stringArg(args["title"]) != nil else {
                    return ["error": "get_article_section needs a `title` (e.g. \"Palo Alto\") or a `path` from a search hit."]
                }
                var forwarded = args
                forwarded.removeValue(forKey: "path")
                forwarded["title"] = Self.stringArg(args["title"])
                let requested = Self.stringArg(args["section"])
                forwarded["section"] = requested ?? "lead"
                let out = try await dispatch(tool: "get_article_by_title", args: forwarded)
                // The title lookup falls back to the lead when the section
                // doesn't exist, which silently answered "Economy" with the
                // introduction. Report the miss like the path route does.
                if let requested,
                   !["lead", "summary", "intro"].contains(requested.lowercased()),
                   out["section"] as? String == "lead",
                   let path = out["path"] as? String {
                    let parsed = try? await service.articleSections(path: path, zim: out["zim"] as? String)
                    let titles = (parsed?.sections ?? []).map { $0.title.isEmpty ? "lead" : $0.title }
                    return [
                        "error": "No section matching \"\(requested)\" in \(parsed?.title ?? (out["title"] as? String) ?? path). "
                            + "Pick one of `available_sections`, or pass section \"lead\" "
                            + "for the introduction.",
                        "available_sections": titles,
                    ]
                }
                return out
            }
            let section = (args["section"] as? String) ?? ""
            let zim = args["zim"] as? String
            let hit: (zim: String, title: String, section: ArticleSection)
            do {
                hit = try await service.articleSection(path: path, section: section, zim: zim)
            } catch ZimServiceError.notFound(let what) where what.hasPrefix("section ") {
                // Tell the model what it CAN ask for instead of a bare miss.
                let parsed = try? await service.articleSections(path: path, zim: zim)
                let titles = (parsed?.sections ?? []).map { $0.title.isEmpty ? "lead" : $0.title }
                return [
                    "error": "No section matching \"\(section)\" in \(parsed?.title ?? path). "
                        + "Pick one of `available_sections`, or pass section \"lead\" "
                        + "for the introduction.",
                    "available_sections": titles,
                ]
            }
            var out: [String: Any] = [
                "zim": hit.zim,
                "path": path,
                "title": hit.title,
                "section": hit.section.title.isEmpty ? "lead" : hit.section.title,
                "level": hit.section.level,
                "bytes": hit.section.bytes,
                "text": hit.section.text,
            ]
            // Same lateral-drift `related` array `article_overview` carries —
            // drill-in turns previously produced ZERO threads, so the
            // conversation's "where next" offer died exactly when the user
            // went deeper. Best-effort: omission never fails the fetch.
            if let related = try? await Self.relatedLinks(
                service: service, path: path, zim: hit.zim
            ), !related.isEmpty {
                out["related"] = related
            }
            return out
        case "get_article_by_title":
            let title = (args["title"] as? String) ?? ""
            let sectionArg = args["section"] as? String
            let zim = args["zim"] as? String
            let hit = try await service.articleByTitle(
                title: title, zim: zim, section: sectionArg
            )
            var out: [String: Any] = [
                "zim": hit.zim,
                "path": hit.path,
                "title": hit.title,
                "section": hit.section.title.isEmpty ? "lead" : hit.section.title,
                "level": hit.section.level,
                "bytes": hit.section.bytes,
                "text": hit.section.text,
            ]
            if let related = try? await Self.relatedLinks(
                service: service, path: hit.path, zim: hit.zim
            ), !related.isEmpty {
                out["related"] = related
            }
            return out
        case "get_main_page":
            let zim = args["zim"] as? String
            let pages = try await service.mainPage(zim: zim)
            return ["pages": pages.map(Self.encodeArticle)]
        case "zim_info":
            let zim = args["zim"] as? String
            let rows = try await service.zimInfo(zim: zim)
            return ["count": rows.count, "streetzims": rows]
        case "plan_driving_route":
            // A missing or mistyped coordinate used to default to 0 and
            // route from the graph node nearest (0, 0).
            if Self.coordOutOfRange(args["origin_lat"], args["origin_lon"]) {
                return Self.outOfRangeError(tool: "plan_driving_route", latKey: "origin_lat", lonKey: "origin_lon", args: args)
            }
            if Self.coordOutOfRange(args["dest_lat"], args["dest_lon"]) {
                return Self.outOfRangeError(tool: "plan_driving_route", latKey: "dest_lat", lonKey: "dest_lon", args: args)
            }
            guard let origin = Self.coordPair(args["origin_lat"], args["origin_lon"]),
                  let dest = Self.coordPair(args["dest_lat"], args["dest_lon"])
            else {
                return [
                    "error": "plan_driving_route needs numeric `origin_lat`, `origin_lon`, "
                        + "`dest_lat` and `dest_lon`. To route between place names, "
                        + "call `route_from_places(origin, destination)` instead.",
                ]
            }
            let req = RouteRequest(
                originLat: origin.lat,
                originLon: origin.lon,
                destLat: dest.lat,
                destLon: dest.lon,
                zim: args["zim"] as? String
            )
            let route = try await service.planDrivingRoute(req)
            return Self.encodeRoute(route)
        case "geocode":
            guard let geocodeQuery = Self.stringArg(args["query"]) else {
                return ["error": "geocode needs a non-empty `query` (a place or address)."]
            }
            // Clamp like every other tool: a negative limit trapped in the
            // ranker's `prefix(limit)`, a huge one overflowed `limit * 8`.
            let places = try await service.geocode(
                query: geocodeQuery,
                limit: max(1, min(50, Self.intArg(args["limit"]) ?? 5)),
                zim: args["zim"] as? String,
                kinds: Self.stringList(args["kinds"])
            )
            return ["count": places.count, "results": places.map(Self.encodePlace)]
        case "locate":
            // Resolve ONE named place to a single labeled pin and center the
            // map on it. Reuses the geocode path (the search-data index,
            // present even on `--no-llm-bundle` ZIMs) and the near_places
            // render shape so the host's PlacesWebView draws a pin + popup.
            // Prefer place/POI matches over `addr` (a bare "Burbank" must not
            // bind to a "Burbank Drive"); fall back to an all-kinds pass.
            guard let locateQuery = Self.stringArg(args["place"]) ?? Self.stringArg(args["name"]) else {
                return ["error": "locate needs a non-empty `place` (the name of the place to show)."]
            }
            let locateZim = args["zim"] as? String
            var locateHits = try await service.geocode(
                query: locateQuery, limit: 1, zim: locateZim, kinds: ["place", "poi"]
            )
            if locateHits.isEmpty {
                locateHits = try await service.geocode(
                    query: locateQuery, limit: 1, zim: locateZim, kinds: nil
                )
            }
            guard let hit = locateHits.first else {
                throw ZimServiceError.noMatch(locateQuery)
            }
            let locateBucket = hit.subtype.isEmpty ? hit.kind : hit.subtype
            return Self.encodeNearPlaces(
                query: locateQuery,
                resolved: hit,
                radius: 0,
                result: NearPlacesResult(
                    totalInRadius: 1,
                    breakdown: [locateBucket: 1],
                    results: [(place: hit, distanceMeters: 0)]
                )
            )
        case "show_map":
            guard let place = Self.stringArg(args["place"]) else {
                return ["error": "show_map needs a non-empty `place`."]
            }
            let zim = args["zim"] as? String
            // Prefer place-kinds (city/town/village/POI) over addr
            // (which tends to match a bare "Burbank" to a Silicon
            // Valley street called "Burbank Drive"). Fall back to an
            // all-kinds search if the first pass comes up empty.
            var hits = try await service.geocode(
                query: place, limit: 1, zim: zim,
                kinds: ["place", "poi"]
            )
            if hits.isEmpty {
                hits = try await service.geocode(
                    query: place, limit: 1, zim: zim, kinds: nil
                )
            }
            guard let hit = hits.first else { throw ZimServiceError.noMatch(place) }
            // Return a single-point "polyline" so the existing
            // streetzim-viewer wiring in the host app renders a map
            // centred at `(lat, lon)` with our blue dot overlay. No
            // route line, no turns — just a map of the place. The
            // host falls back to whichever streetzim is enabled if
            // `zim` is blank.
            return [
                "zim": zim ?? "",
                "place": hit.name,
                "lat": hit.lat,
                "lon": hit.lon,
                "polyline": [[hit.lat, hit.lon]],
            ] as [String: Any]
        case "near_named_place":
            guard let place = Self.stringArg(args["place"]) else {
                return ["error": "near_places needs a center — a `place` name or numeric `lat`/`lon`."]
            }
            let radius = max(0.05, min(100, Self.doubleArg(args["radius_km"]) ?? 1.0))
            let limit = max(1, min(50, Self.intArg(args["limit"]) ?? 25))
            let combined = try await service.nearNamedPlace(
                place: place,
                radiusKm: radius,
                limit: limit,
                kinds: Self.stringList(args["kinds"]),
                zim: args["zim"] as? String
            )
            if let skipped = Self.scanSkippedError(
                combined.result, kinds: Self.stringList(args["kinds"])) { return skipped }
            let excerpts = await fetchWikiExcerpts(for: combined.result)
            return Self.encodeNearPlaces(
                query: place,
                resolved: combined.resolved,
                radius: radius,
                result: combined.result,
                excerpts: excerpts
            )
        case "near_places":
            // Phase-B merge (2026-04-23): `near_named_place` was folded
            // into `near_places`. If the model passed a free-text
            // `place`, route through the named-place dispatch; that
            // code path geocodes, runs the coord scan, and returns the
            // richer `resolved` block. Otherwise fall through to the
            // coord path as before.
            // Resolve the center. Prefer explicit numeric lat/lon; models
            // sometimes ALSO pass `place` — even stuffing "lat,lon" into it
            // ("37.44124,-122.15530") — so real coords always win and we
            // NEVER geocode a coordinate string (that returned "could not
            // resolve 37.44124,-122.15530" and zero results). A genuine
            // place NAME is geocoded only when we have no coords.
            // `(0, 0)` is the placeholder models emit when they have no fix,
            // not a center: treat it as absent so a `place` given alongside it
            // still wins and the GPS fallback below still runs.
            if Self.coordOutOfRange(args["lat"], args["lon"]) {
                return Self.outOfRangeError(tool: "near_places", latKey: "lat", lonKey: "lon", args: args)
            }
            let explicit = Self.coordPair(args["lat"], args["lon"])
            var centerLat = explicit?.lat
            var centerLon = explicit?.lon
            let placeArg = (args["place"] as? String)?
                .trimmingCharacters(in: .whitespaces) ?? ""
            if centerLat == nil || centerLon == nil {
                if let c = Self.parseLatLon(placeArg) {
                    centerLat = c.lat; centerLon = c.lon          // `place` was coords
                } else if !placeArg.isEmpty {
                    var forwarded = args                           // genuine place name
                    forwarded["place"] = placeArg
                    return try await dispatch(tool: "near_named_place", args: forwarded)
                } else if let here = await hostLocation() {
                    // The schema promises "omit `place` to search around the
                    // user": honour it with the host GPS fix.
                    centerLat = here.lat; centerLon = here.lon
                }
            }
            // Validate coords up front. Without this, a model that passes
            // a place name (forgetting this tool needs lat/lon) sends us
            // `(0, 0)` by default — which silently scans a streetzim for
            // "nothing near the Gulf of Guinea". Returning a tool error
            // tells the model what to call instead.
            guard let lat = centerLat, let lon = centerLon,
                  !(lat == 0 && lon == 0)
            else {
                return [
                    "error": "near_places needs a center — either `place` "
                        + "(free-text, geocoded internally) or numeric "
                        + "`lat`/`lon`. For \"what's around me\" queries, "
                        + "use the user's current coords from the system "
                        + "preamble. (Received args: "
                        + (args.keys.sorted().joined(separator: ", ")) + ")",
                ]
            }
            let radius = max(0.05, min(100, Self.doubleArg(args["radius_km"]) ?? 1.0))
            let limit = max(1, min(50, Self.intArg(args["limit"]) ?? 25))
            let kinds = Self.stringList(args["kinds"])
            let result = try await service.nearPlaces(
                lat: lat, lon: lon, radiusKm: radius,
                limit: limit, kinds: kinds,
                zim: args["zim"] as? String,
                hasWiki: (args["has_wiki"] as? Bool) ?? false
            )
            if let skipped = Self.scanSkippedError(result, kinds: kinds) { return skipped }
            let excerpts = await fetchWikiExcerpts(for: result)
            return Self.encodeNearPlaces(
                origin: ["lat": lat, "lon": lon],
                radius: radius,
                result: result,
                excerpts: excerpts
            )
        case "route_from_places":
            // An explicit `from`/`to` wins over `origin`/`destination`: hosts
            // inject `origin` (the GPS fix) when it is absent, and a model
            // that wrote `from: "Palo Alto"` meant Palo Alto.
            guard let routeOrigin = Self.stringArg(args["from"]) ?? Self.stringArg(args["origin"]),
                  let routeDestination = Self.stringArg(args["to"]) ?? Self.stringArg(args["destination"])
            else {
                return ["error": "route_from_places needs non-empty `origin` and `destination` place names."]
            }
            let result = try await service.routeFromPlaces(
                origin: routeOrigin,
                destination: routeDestination,
                zim: args["zim"] as? String
            )
            var body = Self.encodeRoute(result.route)
            body["origin_resolved"] = Self.encodePlace(result.resolved.origin)
            body["destination_resolved"] = Self.encodePlace(result.resolved.destination)
            if let zim = result.zimUsed { body["zim"] = zim }
            return body
        case "article_overview":
            return try await dispatchArticleOverview(args: args)
        case "article_factoid":
            // Host-internal deterministic route. It is intentionally absent
            // from the model's declared registry: Swift invokes it for narrow
            // founding-date questions so the phone avoids two LLM prefills.
            return await dispatchArticleFactoid(args: args)
        case "discover_topics":
            // Host-internal main-page sampler for open-ended topic
            // discovery. Keeping it out of the model registry avoids another
            // schema and guarantees the fast path remains deterministic.
            return try await dispatchDiscoverTopics(args: args)
        case "discuss_article":
            return try await dispatchDiscussArticle(args: args)
        case "compare_articles":
            return try await dispatchCompareArticles(args: args)
        case "article_relationship":
            // Retired 2026-04-21: folded into `compare_articles`. Kept
            // the dispatch case so any model trained on the old schema
            // (or an old ChatSession transcript replay) still reaches
            // the right code — we just funnel the args through the
            // compare handler, which probes for a dedicated relations
            // article before falling back to side-by-side comparison.
            var forwarded = args
            if let a = args["a"] as? String, let b = args["b"] as? String {
                forwarded["titles"] = [a, b]
            }
            return try await dispatchCompareArticles(args: forwarded)
        case "narrate_article":
            return try await dispatchNarrateArticle(args: args)
        case "nearby_stories":
            // Phase-B merge: if `place` is set, route through the
            // named-place dispatch; otherwise use the GPS-centred path.
            if let place = args["place"] as? String,
               !place.trimmingCharacters(in: .whitespaces).isEmpty
            {
                return try await dispatchNearbyStoriesAtPlace(args: args)
            }
            return try await dispatchNearbyStories(args: args)
        case "nearby_stories_at_place":
            return try await dispatchNearbyStoriesAtPlace(args: args)
        case "what_is_here":
            return try await dispatchWhatIsHere(args: args)
        case "distance_to":
            return try await dispatchDistanceTo(args: args)
        case "route_status":
            return await dispatchRouteStatus()
        default:
            throw ZimServiceError.notFound(tool)
        }
    }

    // MARK: - Defensive arg sanitization

    /// Strip a hallucinated `zim` filename from `args` so an unknown
    /// value falls back to "search all loaded ZIMs" instead of
    /// returning an "unknown ZIM" error to the model.
    ///
    /// Real on-device capture (Qwen 3 4B 4-bit, dropped-request.log
    /// follow-up): the model called `compare_articles` with
    /// `zim="wikipediapedia_en_all maxi 2025-10.zim"` against a
    /// real ZIM `wikipedia_en_all_maxi_2025-10.zim` — duplicated
    /// "pedia", space instead of underscore. The exact-match check
    /// downstream rejected it, the tool errored, and iter 1's prose
    /// summary mangled the entity names while explaining why
    /// nothing was found. Dropping the unknown arg lets the same
    /// tool succeed by searching every loaded ZIM.
    ///
    /// We try exact match, then case-insensitive match. Anything
    /// else gets removed — never substituted, since "close"
    /// filenames could legitimately belong to different ZIMs (en
    /// vs es, full vs nopic, …) and the wrong substitution would
    /// be worse than no pin.
    ///
    /// Cost is one `service.inventory()` call per dispatch — but
    /// only when a `zim` arg is actually present. Most calls
    /// (which omit `zim`) short-circuit before the await.
    private func sanitizeOptionalZimArg(
        _ args: [String: Any]
    ) async throws -> [String: Any] {
        guard let raw = args["zim"] else { return args }
        // Empty / non-string values need no inventory lookup to drop.
        guard let z = (raw as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
              !z.isEmpty
        else { return Self.sanitizeZim(args, loadedZimNames: []) }
        let inv = try await service.inventory()
        return Self.sanitizeZim(args, loadedZimNames: inv.zims.map(\.name))
    }

    /// Pure logic split out so tests can exercise it without
    /// having to mock an async `inventory()` call. Returns `args`
    /// untouched when `zim` is absent or names a loaded ZIM exactly;
    /// rewrites a case-insensitive match to the loaded ZIM's real name
    /// (the service compares names exactly, so passing the model's
    /// casing through still failed with "unknown zim"); and removes
    /// the key when it is empty, not a string, or names nothing
    /// loaded — an empty pin otherwise reached `article(zim: "")` and
    /// reported a false "no article titled …".
    static func sanitizeZim(
        _ args: [String: Any], loadedZimNames: [String]
    ) -> [String: Any] {
        guard let raw = args["zim"] else { return args }
        var copy = args
        let z = (raw as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if !z.isEmpty {
            if loadedZimNames.contains(z) {
                copy["zim"] = z
                return copy
            }
            let zLower = z.lowercased()
            if let canonical = loadedZimNames.first(where: { $0.lowercased() == zLower }) {
                copy["zim"] = canonical
                return copy
            }
        }
        copy.removeValue(forKey: "zim")
        return copy
    }

    // MARK: - Dispatch helpers for composite tools

    /// Filter search candidates down to plausible "did you mean …?"
    /// article titles for a missed lookup: keep only titles that share a
    /// meaningful word (≥4 chars, minus stopwords) with the requested
    /// title, dedup, and cap. The overlap gate is what keeps a keyword
    /// search's full-text noise ("Black Friday (song)" for "Dutch
    /// Lithuania") from being offered as a suggestion.
    static func didYouMeanTitles(
        requested: String, candidates: [SearchHitResult], limit: Int
    ) -> [String] {
        let stop: Set<String> = [
            "the", "and", "for", "with", "from", "that", "this",
            "tell", "about", "what", "who", "was", "were", "are",
        ]
        func words(_ s: String) -> Set<String> {
            Set(s.lowercased()
                .components(separatedBy: CharacterSet.alphanumerics.inverted)
                .filter { $0.count >= 4 && !stop.contains($0) })
        }
        // Morphology-tolerant word match, so a mis-heard / colloquial query
        // still bridges to the canonical title: exact, OR the shorter word
        // is a ≥4-char prefix of the longer (wave↔waves, park↔parking), OR a
        // ≥6-char shared prefix (gravity↔gravitational). The ≥6 floor keeps
        // unrelated short stems apart (stanford↔standard share only 4).
        func stemMatch(_ a: String, _ b: String) -> Bool {
            if a == b { return true }
            let (s, l) = a.count <= b.count ? (a, b) : (b, a)
            if s.count >= 4 && l.hasPrefix(s) { return true }
            let shared = zip(a, b).prefix(while: { $0.0 == $0.1 }).count
            return shared >= 6
        }
        func overlaps(_ req: Set<String>, _ cand: Set<String>) -> Bool {
            for r in req where cand.contains(where: { stemMatch(r, $0) }) { return true }
            return false
        }
        let reqWords = words(requested)
        guard !reqWords.isEmpty else { return [] }
        var out: [String] = []
        var seen = Set<String>()
        for c in candidates {
            guard overlaps(reqWords, words(c.title)) else { continue }
            let key = c.title.lowercased()
            if seen.contains(key) { continue }
            seen.insert(key)
            out.append(c.title)
            if out.count >= limit { break }
        }
        return out
    }

    private func dispatchArticleOverview(args: [String: Any]) async throws -> [String: Any] {
        let title = (args["title"] as? String) ?? ""
        guard !title.isEmpty else {
            return ["error": "article_overview requires a non-empty `title`."]
        }
        let zim = args["zim"] as? String
        let maxSections = max(1, min(10, Self.intArg(args["max_sections"]) ?? 5))
        var resolved: (zim: String, path: String, title: String, sections: [ArticleSection])
        do {
            resolved = try await ArticleHeuristics.sectionsByTitle(
                service: service, title: title, zim: zim
            )
            // Stub guard: fuzzy title resolution sometimes lands on a
            // near-duplicate stub instead of the canonical article (real
            // capture 2026-07-19: "apple tv" → a 224-char "Apple Tv" stub
            // while the full "Apple TV" article exists — grounded on the
            // stub, the model confabulated dates the passage never
            // contained). When the resolved article is tiny, ask
            // full-text search for a same-titled hit with real content
            // and prefer it.
            let resolvedChars = resolved.sections.reduce(0) { $0 + $1.text.count }
            let leadLooksDisambig = ArticleHeuristics.isDisambiguationArticle(
                title: resolved.title,
                leadText: resolved.sections.first?.text ?? "")
            if leadLooksDisambig {
                // Preserve ambiguity instead of silently adopting the first
                // substantial link (Carmel Valley previously became its AVA).
                var choices: [[String: String]] = []
                if let page = try? await service.article(path: resolved.path, zim: resolved.zim) {
                    var seen = Set<String>()
                    for link in WikiLinks.parseAll(html: page.text, max: 24) {
                        let paths = link.path.hasPrefix("A/") ? [link.path] : [link.path, "A/" + link.path]
                        for path in paths {
                            guard let alt = try? await service.articleSections(path: path, zim: resolved.zim),
                                  !alt.sections.isEmpty,
                                  alt.title.lowercased().replacingOccurrences(of: "_", with: " ")
                                    .contains(title.lowercased().replacingOccurrences(of: "_", with: " ")
                                      .replacingOccurrences(of: " (disambiguation)", with: "")),
                                  !ArticleHeuristics.isDisambiguationArticle(title: alt.title,
                                      leadText: alt.sections.first?.text ?? ""),
                                  seen.insert(alt.title).inserted else { continue }
                            choices.append(["title": alt.title, "path": path, "zim": resolved.zim])
                            break
                        }
                        if choices.count >= 6 { break }
                    }
                }
                return ["error": "Article title is ambiguous", "ambiguous": true,
                        "requested_title": title, "suggestions": choices.map { $0["title"]! },
                        "disambiguation": choices]
            } else if resolvedChars < 500,
               let hits = try? await service.search(query: title, limit: 12, kind: nil) {
                // Non-disambig thin stub: prefer a same-titled search hit
                // (exact or with Wikipedia's parenthetical disambiguator)
                // that carries real content.
                let want = title.lowercased()
                    .replacingOccurrences(of: "_", with: " ")
                for hit in hits where hit.path != resolved.path {
                    // A topic card can pin WikiMed even when Wikipedia is
                    // also loaded. A larger stub replacement must honor it.
                    guard zim == nil || hit.zim == resolved.zim else { continue }
                    var hitTitle = hit.title.lowercased()
                    if let paren = hitTitle.range(
                        of: #"\s+\([^)]*\)$"#, options: .regularExpression) {
                        hitTitle.removeSubrange(paren)
                    }
                    guard hitTitle == want else { continue }
                    // Resolve the candidate by PATH — re-resolving by title
                    // would hit the same fuzzy match that produced the stub.
                    if let alt = try? await service.articleSections(
                        path: hit.path, zim: hit.zim),
                       alt.sections.reduce(0, { $0 + $1.text.count })
                           > max(2000, resolvedChars * 4),
                       !ArticleHeuristics.isDisambiguationArticle(
                           title: alt.title,
                           leadText: alt.sections.first?.text ?? "")
                    {
                        resolved = (hit.zim, hit.path, alt.title, alt.sections)
                        break
                    }
                }
            }
        } catch {
            // Miss. Do NOT throw — a thrown miss hands control to the
            // host's LLM loop, which has no knowledge of what's in the
            // offline ZIM and tends to invent a plausible-wrong entity
            // (real capture 2026-05-29: a mis-transcribed "Dutch
            // Lithuania" became "…related to the Dutch Republic"). Return
            // the closest real article titles instead, so the host can
            // say "did you mean …?" and stop. The token-overlap filter
            // drops full-text noise (a bare keyword search can surface
            // unrelated songs / admin pages).
            let candidates = (try? await service.search(
                query: title, limit: 8, kind: zim == nil ? .wikipedia : nil)) ?? []
            let suggestions = Self.didYouMeanTitles(
                requested: title,
                candidates: candidates.filter { zim == nil || $0.zim == zim }, limit: 3
            )
            if !suggestions.isEmpty {
                let rows = candidates.filter { suggestions.contains($0.title) && (zim == nil || $0.zim == zim) }
                    .map { ["title": $0.title, "path": $0.path, "zim": $0.zim] }
                return ["error": "Article identity needs confirmation", "ambiguous": true,
                        "resolution": "unconfirmed_title", "requested_title": title,
                        "suggestions": suggestions, "disambiguation": rows]
            }
            return [
                "error": "no article titled \"\(title)\" in the offline Wikipedia",
                "requested_title": title,
                "suggestions": suggestions,
            ]
        }
        let picked = ArticleHeuristics.pickOverview(
            sections: resolved.sections, maxSections: maxSections
        )
        // Also surface the COMPLETE section outline (titles + levels
        // only, no text) — replaces the retired `list_article_sections`
        // tool. Lets the model see at a glance whether the article has
        // e.g. "Criticism" / "Legacy" / "Gallery" sections it might
        // want to follow up on via `get_article_section`, without
        // needing a second round-trip just to fetch the outline.
        let outline: [[String: Any]] = resolved.sections.map { s in
            [
                "title": s.title.isEmpty ? "lead" : s.title,
                "level": s.level,
                "bytes": s.bytes,
            ]
        }
        // Lateral topic-drift: surface the article's outbound wikilinks so the
        // conversation can move to a related subject ("the architect", "the war
        // it's named after"), not just drill into its own sections.
        // `ConversationThreads.articleThreads` reads this `related` array.
        // Best-effort: a failed read just omits the links, never the overview.
        // One shared body fetch feeds both the links and the hatnote scan
        // below — this used to be two independent whole-article reads.
        let articleHTML = try? await service.article(
            path: resolved.path, zim: resolved.zim
        ).text
        let related = (try? await Self.relatedLinks(
            service: service, path: resolved.path, zim: resolved.zim,
            html: articleHTML
        )) ?? []
        var result: [String: Any] = [
            "zim": resolved.zim,
            "path": resolved.path,
            "title": resolved.title,
            "section_count": picked.count,
            "sections": picked.map { s -> [String: Any] in
                [
                    "title": s.title.isEmpty ? "lead" : s.title,
                    "level": s.level,
                    "bytes": s.bytes,
                    "text": s.text,
                ]
            },
            "available_sections": outline,
        ]
        if !related.isEmpty { result["related"] = related }
        // Official ambiguity: the article's hatnotes name the OTHER
        // meanings of the query — "gravity waves" is BOTH fluid dynamics
        // and Einstein (real capture 2026-07-02: the user got the fluid
        // article and had to fight for the other one). Surface them so
        // the host can offer a switch. Best effort: no hatnotes → no key.
        if let alts = try? await Self.disambiguationAlternates(
            service: service, title: resolved.title, zim: resolved.zim,
            path: resolved.path, html: articleHTML
        ), !alts.isEmpty {
            result["disambiguation"] = alts
        }
        return result
    }

    /// Resolve a company/organization article and select a founding-date
    /// sentence directly from its Wikipedia lead. Exact title variants run
    /// first (cheap path probes); full-text search is only a fallback. A
    /// disambiguation page or a lead without both a founding verb and a year
    /// is never accepted as evidence.
    private func dispatchArticleFactoid(args: [String: Any]) async -> [String: Any] {
        let requested = ((args["title"] as? String) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let implicit = (args["implicit"] as? Bool) ?? false
        let predicate = (args["predicate"] as? String) ?? "foundation"
        guard !requested.isEmpty else {
            return ["error": "article_factoid requires a non-empty `title`."]
        }
        guard predicate == "foundation" || predicate == "age" else {
            return ["error": "unsupported article_factoid predicate: \(predicate)"]
        }

        var candidateTitles = [requested]
        var requiredQualifierByCandidate: [String: String] = [:]
        // Offline Wikipedia title lookup does not consistently preserve
        // redirect aliases such as "Seattle, Washington". For age questions,
        // retry a city name with a US-state qualifier removed before falling
        // back to the model. Keep this list explicit so canonical comma titles
        // such as "Washington, D.C." are not silently rebound to another page.
        if predicate == "age", let comma = requested.firstIndex(of: ",") {
            let base = String(requested[..<comma])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let qualifier = String(requested[requested.index(after: comma)...])
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
            let usStates: Set<String> = [
                "alabama", "alaska", "arizona", "arkansas", "california",
                "colorado", "connecticut", "delaware", "florida", "georgia",
                "hawaii", "idaho", "illinois", "indiana", "iowa", "kansas",
                "kentucky", "louisiana", "maine", "maryland", "massachusetts",
                "michigan", "minnesota", "mississippi", "missouri", "montana",
                "nebraska", "nevada", "new hampshire", "new jersey",
                "new mexico", "new york", "north carolina", "north dakota",
                "ohio", "oklahoma", "oregon", "pennsylvania", "rhode island",
                "south carolina", "south dakota", "tennessee", "texas", "utah",
                "vermont", "virginia", "washington", "west virginia",
                "wisconsin", "wyoming",
            ]
            if !base.isEmpty, usStates.contains(qualifier) {
                candidateTitles.append(base)
                // A stripped alias is only safe when the resolved article
                // itself confirms the qualifier. Without this gate,
                // "Portland, Washington" could silently bind to Portland,
                // Oregon and produce a confidently grounded wrong answer.
                requiredQualifierByCandidate[base.lowercased()] = qualifier
            }
        }
        // Company-title variants are useful for "When was Apple founded?"
        // but are actively dangerous for place-age questions. If Seattle's
        // history does not expose a founding sentence, a fuzzy lookup for
        // "Seattle, Inc." can resolve to Seattle Computer Products and make
        // the city appear 48 years old (real nopic-ZIM Mac probe, 2026-07-15).
        if predicate == "foundation" {
            candidateTitles += [
                "\(requested), Inc.",
                "\(requested) Inc.",
                "\(requested) (company)",
                "\(requested) (organization)",
            ]
        }
        var seen = Set<String>()
        candidateTitles = candidateTitles.filter {
            seen.insert($0.lowercased()).inserted
        }

        func normalizedWords(_ value: String) -> [String] {
            value.lowercased()
                .components(separatedBy: CharacterSet.alphanumerics.inverted)
                .filter { $0.count >= 2 && !["the", "inc", "company"].contains($0) }
        }
        let requestedWords = normalizedWords(requested)
        func hasOrganizationLanguage(_ lead: String) -> Bool {
            let lower = lead.lowercased()
            let markers = [
                " company", " corporation", " business", " manufacturer",
                " automaker", " enterprise", " conglomerate", " retailer",
                " technology firm", " technology company", " multinational",
                " incorporated", " headquartered",
            ]
            return markers.contains { lower.contains($0) }
        }
        func plausibleSearchTitle(_ title: String) -> Bool {
            let words = normalizedWords(title)
            guard !requestedWords.isEmpty, !words.isEmpty else { return false }
            if words.starts(with: requestedWords) { return true }
            let overlap = Set(words).intersection(requestedWords).count
            return requestedWords.count > 1 && overlap >= requestedWords.count - 1
        }
        func firstFoundationYear(_ text: String) -> Int? {
            guard let range = text.range(
                of: #"\b(?:1[0-9]{3}|20[0-9]{2})\b"#,
                options: .regularExpression
            ) else { return nil }
            return Int(text[range])
        }
        func containsQualifier(_ qualifier: String, in text: String) -> Bool {
            let escaped = NSRegularExpression.escapedPattern(for: qualifier)
            return text.range(
                of: #"\b"# + escaped + #"\b"#,
                options: [.regularExpression, .caseInsensitive]
            ) != nil
        }
        func searchConfirmsQualifier(
            candidate: String, qualifier: String,
            resolvedTitle: String, resolvedPath: String
        ) async -> Bool {
            guard let hits = try? await service.search(
                query: "\(candidate) \(qualifier)", limit: 8,
                kind: .wikipedia
            ) else { return false }
            return hits.contains { hit in
                let sameArticle = hit.path.caseInsensitiveCompare(resolvedPath)
                        == .orderedSame
                    || hit.title.caseInsensitiveCompare(resolvedTitle)
                        == .orderedSame
                let context = hit.title + " " + hit.snippet
                return sameArticle && containsQualifier(qualifier, in: context)
            }
        }

        var searchTitles: [String] = []
        var ambiguityDetected = false
        var disambiguationRows: [[String: Any]] = []
        var rejectionNotes: [String] = []
        func resolve(_ candidate: String, allowRedirect: Bool) async
            -> [String: Any]? {
            guard let hit = try? await service.articleByTitle(
                title: candidate, zim: args["zim"] as? String, section: "lead"
            ) else { return nil }
            let lead = hit.section.text
            if ArticleHeuristics.isDisambiguationArticle(
                title: hit.title, leadText: lead
            ) {
                ambiguityDetected = true
                if disambiguationRows.isEmpty,
                   let page = try? await service.article(
                       path: hit.path, zim: hit.zim)
                {
                    var rowSeen = Set<String>()
                    for link in WikiLinks.parseAll(html: page.text, max: 20) {
                        let key = link.title.lowercased()
                        guard key != requested.lowercased(),
                              !key.contains("disambiguation"),
                              rowSeen.insert(key).inserted
                        else { continue }
                        disambiguationRows.append([
                            "title": link.title,
                            "path": link.path,
                            "zim": hit.zim,
                        ])
                        if disambiguationRows.count == 6 { break }
                    }
                }
                return nil
            }
            if let qualifier = requiredQualifierByCandidate[candidate.lowercased()],
               !containsQualifier(qualifier, in: lead) {
                let confirmed = await searchConfirmsQualifier(
                    candidate: candidate, qualifier: qualifier,
                    resolvedTitle: hit.title, resolvedPath: hit.path)
                guard confirmed else {
                    ambiguityDetected = true
                    rejectionNotes.append(
                        "rejected \(hit.title): could not confirm qualifier \(qualifier)")
                    return nil
                }
            }
            // The shortened "When was X?" interpretation is only valid for
            // an article whose lead clearly describes an organization. This
            // prevents a historical subject such as the Alamo from being
            // reinterpreted as a request for a mission's establishment date.
            guard !implicit || hasOrganizationLanguage(lead) else { return nil }
            guard allowRedirect || plausibleSearchTitle(hit.title) else { return nil }
            var sourceSection = hit.section
            var evidence = predicate == "age"
                ? IntentRouter.extractPlaceOriginFact(
                    from: lead, title: hit.title)
                : IntentRouter.extractFoundationFact(
                    from: lead, title: hit.title)
            // City/place leads often omit their foundation date while the
            // History section states it plainly. For a tentative "How old is
            // X?" probe, inspect a few foundation-shaped sections before
            // yielding back to the general router. This is still grounded
            // extraction: no date is invented and no search-result entity is
            // substituted for the requested article.
            if evidence == nil, predicate == "age",
               let outline = try? await service.articleSections(
                    path: hit.path, zim: hit.zim)
            {
                let preferred = outline.sections.filter { section in
                    let heading = section.title.lowercased()
                    return heading.contains("history")
                        || heading.contains("found")
                        || heading.contains("establish")
                        || heading.contains("origin")
                        || heading.contains("century")
                        || heading.contains("statehood")
                        || heading.contains("admission")
                }
                for section in preferred.prefix(6) {
                    let extracted = predicate == "age"
                        ? IntentRouter.extractPlaceOriginFact(
                            from: section.text, title: hit.title)
                        : IntentRouter.extractFoundationFact(
                            from: section.text, title: hit.title)
                    if let extracted
                    {
                        sourceSection = section
                        evidence = extracted
                        break
                    }
                }
            }
            guard let evidence else { return nil }

            let fact: String
            if predicate == "age" {
                guard let year = firstFoundationYear(evidence) else { return nil }
                let currentYear = Calendar.current.component(.year, from: Date())
                guard year <= currentYear else { return nil }
                let years = currentYear - year
                fact = "\(evidence) That was about \(years) years ago."
            } else {
                fact = evidence
            }

            var result: [String: Any] = [
                "zim": hit.zim,
                "path": hit.path,
                "title": hit.title,
                "requested_title": requested,
                "predicate": predicate,
                "implicit": implicit,
                "fact": fact,
                "evidence": evidence,
                "sections": [[
                    "title": sourceSection.title.isEmpty ? "lead" : sourceSection.title,
                    "level": sourceSection.level,
                    "bytes": sourceSection.bytes,
                    "text": sourceSection.text,
                ]],
            ]
            if let related = try? await Self.relatedLinks(
                service: service, path: hit.path, zim: hit.zim
            ), !related.isEmpty {
                result["related"] = related
            }
            return result
        }

        for candidate in candidateTitles {
            if var result = await resolve(
                candidate,
                // A literal-title hit may legitimately resolve a redirect
                // whose canonical title no longer contains the old name.
                allowRedirect: candidate.caseInsensitiveCompare(requested) == .orderedSame
            ) {
                result["resolution"] = "direct"
                return result
            }
        }

        // A real Wikipedia disambiguation page is not a generic lookup miss.
        // Surface grounded candidates from the offline index and let the host
        // ask the user which entity they meant. This deliberately happens
        // after the direct variants above: "Tesla" may disambiguate while
        // "Tesla, Inc." is still the uniquely correct company answer.
        if ambiguityDetected {
            if disambiguationRows.isEmpty {
                let hits = (try? await service.search(
                    query: requested, limit: 12, kind: .wikipedia
                )) ?? []
                let titles = Self.didYouMeanTitles(
                    requested: requested, candidates: hits, limit: 6
                )
                let wanted = Set(titles.map { $0.lowercased() })
                var candidateSeen = Set<String>()
                for hit in hits {
                    let key = hit.title.lowercased()
                    guard wanted.contains(key),
                          key != requested.lowercased(),
                          !key.contains("disambiguation"),
                          candidateSeen.insert(key).inserted
                    else { continue }
                    disambiguationRows.append([
                        "title": hit.title,
                        "path": hit.path,
                        "zim": hit.zim,
                    ])
                    if disambiguationRows.count == 4 { break }
                }
            }
            return [
                "error": "ambiguous offline Wikipedia title",
                "ambiguous": true,
                "requested_title": requested,
                "predicate": predicate,
                "suggestions": disambiguationRows.compactMap { $0["title"] as? String },
                "disambiguation": disambiguationRows,
                "diagnostics": rejectionNotes,
            ]
        }

        // Search fallback is useful when the user explicitly said "founded".
        // It is too broad for an incomplete "When was X?": "Alamo founded"
        // could otherwise drift to Alamo Rent a Car and answer the wrong
        // entity. Implicit questions only use exact/company-title probes.
        if predicate == "foundation", !implicit, let hits = try? await service.search(
            query: "\(requested) founded", limit: 8, kind: .wikipedia
        ) {
            searchTitles = hits.map(\.title).filter(plausibleSearchTitle)
            // Prefer canonical titles that start with the requested words;
            // preserve BM25 order within the same relevance tier.
            searchTitles.sort {
                normalizedWords($0).starts(with: requestedWords)
                    && !normalizedWords($1).starts(with: requestedWords)
            }
            for title in searchTitles where seen.insert(title.lowercased()).inserted {
                if var result = await resolve(title, allowRedirect: false) {
                    result["resolution"] = "search"
                    return result
                }
            }
        }

        return [
            "error": "no grounded \(predicate) fact found in the offline Wikipedia article",
            "requested_title": requested,
            "suggestions": Array(searchTitles.prefix(3)),
            "diagnostics": rejectionNotes,
        ]
    }

    /// Alternate meanings for a resolved article, from its HATNOTES
    /// ("For the phenomenon of general relativity, see Gravitational
    /// wave."). The "(disambiguation)"-page probe doesn't work offline —
    /// nopic builds exclude those pages — but hatnotes ship inside the
    /// article body itself. `[{title, path}]`, capped, self excluded.
    static func disambiguationAlternates(
        service: any ZimService, title: String, zim: String?,
        path: String, max: Int = 3, html: String? = nil
    ) async throws -> [[String: Any]] {
        let body: String
        if let html {
            body = html
        } else {
            body = try await service.article(path: path, zim: zim).text
        }
        let selfKey = title.lowercased()
        return ArticleHeuristics.disambiguationHatnotes(html: body, max: max + 1)
            .filter { $0.title.lowercased() != selfKey }
            .prefix(max)
            .map { ["title": $0.title, "path": $0.path] }
    }

    /// Parse the raw article HTML for outbound wikilinks and shape them into the
    /// `[{title, path}]` array the drift extractor consumes. Pass `html` when
    /// the caller already holds the body — `article_overview` used to re-read
    /// the full article here AND in `disambiguationAlternates`, two extra
    /// whole-body fetches per overview call.
    private static func relatedLinks(
        service: any ZimService, path: String, zim: String, max: Int = 20,
        html: String? = nil
    ) async throws -> [[String: Any]] {
        let body: String
        if let html {
            body = html
        } else {
            body = try await service.article(path: path, zim: zim).text
        }
        return WikiLinks.parse(html: body, max: max).map {
            ["title": $0.title, "path": $0.path]
        }
    }

    /// "Let's discuss X" — resolve the article and hand back ALL its sections
    /// (with text). The host pins these as a discussion focus and answers
    /// each follow-up from the relevant section(s), so the small model gets
    /// only the passages a given question needs, never the whole article.
    /// A miss returns the same {error, suggestions} did-you-mean shape as
    /// `article_overview`, so a mis-heard title never spawns a confabulation.
    private func dispatchDiscussArticle(args: [String: Any]) async throws -> [String: Any] {
        let title = (args["title"] as? String) ?? ""
        guard !title.isEmpty else {
            return ["error": "discuss_article requires a non-empty `title`."]
        }
        let zim = args["zim"] as? String
        // Anchor on the BROAD entity, not a sub-article: "the history of
        // Lithuania" → discuss "Lithuania" (which has History / Demographics
        // / Foreign relations), so follow-ups about independence, population,
        // and Poland all land — instead of being trapped in a medieval
        // "History of the Grand Duchy of Lithuania" stub (real local run
        // 2026-05-30). Fall back to the literal request if the broad entity
        // doesn't resolve, and keep the request for the did-you-mean on miss.
        let broad = ArticleHeuristics.topicCore(title)
        let resolved: (zim: String, path: String, title: String, sections: [ArticleSection])
        do {
            if let path = args["path"] as? String, !path.isEmpty {
                // A host-selected search hit already has an archive identity.
                // Read that exact path (including real ZIM redirects); do not
                // broaden a History/Relations title into a different article.
                let parsed = try await service.articleSections(path: path, zim: zim)
                resolved = (parsed.zim, path, parsed.title, parsed.sections)
            } else if broad.lowercased() != title.lowercased(),
               let b = try? await ArticleHeuristics.sectionsByTitle(
                   service: service, title: broad, zim: zim) {
                resolved = b
            } else {
                resolved = try await ArticleHeuristics.sectionsByTitle(
                    service: service, title: title, zim: zim
                )
            }
        } catch {
            let candidates = (try? await service.search(
                query: title, limit: 8, kind: .wikipedia)) ?? []
            let suggestions = Self.didYouMeanTitles(
                requested: title, candidates: candidates, limit: 3
            )
            return [
                "error": "no article titled \"\(title)\" in the offline Wikipedia",
                "requested_title": title,
                "suggestions": suggestions,
            ]
        }
        // Carry the article's real outbound links into discussion state.
        // Follow-up retrieval can then walk the Wikipedia graph while
        // rejecting a similarly named but unconnected search result. Keep a
        // generous cap: this is title/path metadata only, not article text.
        let linkedArticles = (try? await Self.relatedLinks(
            service: service, path: resolved.path, zim: resolved.zim, max: 512
        )) ?? []
        // Raw section titles (lead stays "") so the host's
        // rankSectionsForQuestion sees the lead as the lead.
        return [
            "discussion": true,
            "title": resolved.title,
            "zim": resolved.zim,
            "path": resolved.path,
            "linked_articles": linkedArticles,
            "section_count": resolved.sections.count,
            "sections": resolved.sections.map { s -> [String: Any] in
                ["title": s.title, "level": s.level, "text": s.text, "bytes": s.bytes]
            },
        ]
    }

    private func dispatchCompareArticles(args: [String: Any]) async throws -> [String: Any] {
        let titles = (args["titles"] as? [String]) ?? []
        let trimmed = titles.compactMap { t -> String? in
            let s = t.trimmingCharacters(in: .whitespacesAndNewlines)
            return s.isEmpty ? nil : s
        }
        guard trimmed.count >= 2 else {
            return [
                "error": "compare_articles needs at least two non-empty `titles`. "
                    + "Received: \(titles)",
            ]
        }
        guard trimmed.count <= 4 else {
            return [
                "error": "compare_articles caps at 4 titles to keep the prompt "
                    + "budget reasonable. Received \(trimmed.count).",
            ]
        }
        let section = (args["section"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let zim = args["zim"] as? String

        // Special-case: if the caller gave us exactly two titles and
        // didn't pin a specific section, first probe for a dedicated
        // Wikipedia relations article ("A–B relations", "Foreign
        // relations of A", etc.). For country/organization pairs that
        // have one, the relations article is a much richer answer than
        // stitching two independent ledes together. Only triggers when
        // the probe actually hits — otherwise we fall straight through
        // to the original side-by-side path, so comparisons like
        // "Elon Musk vs Jeff Bezos" (no relations article exists) don't
        // pay a wasted round-trip.
        if trimmed.count == 2, (section == nil || section?.isEmpty == true) {
            if let relations = try? await probeRelationsArticle(
                a: trimmed[0], b: trimmed[1], zim: zim
            ) { return relations }
        }

        let svc = service
        let articles: [[String: Any]] = try await withThrowingTaskGroup(of: (Int, [String: Any]).self) { group in
            for (i, title) in trimmed.enumerated() {
                group.addTask { [svc] in
                    do {
                        let row = try await Self.fetchCompareEntry(
                            service: svc, title: title,
                            section: section, zim: zim
                        )
                        return (i, row)
                    } catch {
                        return (i, [
                            "title": title,
                            "error": "Could not fetch: \(error)",
                        ])
                    }
                }
            }
            var out: [(Int, [String: Any])] = []
            for try await row in group { out.append(row) }
            out.sort { $0.0 < $1.0 }
            return out.map(\.1)
        }

        return [
            "requested": trimmed,
            "section_mode": section == nil ? "overview" : "aligned",
            "aligned_section": section ?? "",
            "count": articles.count,
            "articles": articles,
        ]
    }

    /// Shared cleaner for any wiki article we're about to dress up
    /// as a place's "Wikipedia preview." Returns nil when the
    /// article is a disambiguation page or the cleaned lead has no
    /// real content — caller should then skip the wiki enrichment
    /// entirely rather than show a misleading header.
    ///
    /// Rejection cases seen on device (2026-04-22 screenshot):
    ///   * "Oak Grove" → `Oak_Grove_(disambiguation)` / "may refer
    ///     to:" → rendered as the place's preview, nonsensical.
    ///   * "Wine Cellar" → generic `Wine_cellar` concept article →
    ///     rendered as the place's preview, also nonsensical.
    ///   * OSM-tagged places like "Palo Alto Junior Museum and Zoo"
    ///     → lead opens with the title repeated three times before
    ///     the first sentence → list row shows the triple-title
    ///     instead of the actual description.
    ///
    /// `stripLeadingTitleRepetition` handles the third; the disambig
    /// check handles the first; calling code gets nil for the
    /// second if the resolved title doesn't match the place name
    /// (tightened check in `fetchWikiExcerptsByNameSearch`).
    static func cleanedWikiExcerpt(
        title: String, leadText: String
    ) -> String? {
        if ArticleHeuristics.isDisambiguationArticle(
            title: title, leadText: leadText
        ) { return nil }
        let stripped = ArticleHeuristics.stripLeadingTitleRepetition(
            ArticleHeuristics.stripCitations(leadText), title: title
        )
        let excerpt = ArticleHeuristics.trimToSentence(
            stripped,
            maxChars: ArticleHeuristics.defaultStoryExcerptChars
        )
        return excerpt.isEmpty ? nil : excerpt
    }

    private static func fetchCompareEntry(
        service: any ZimService, title: String,
        section: String?, zim: String?
    ) async throws -> [String: Any] {
        if let namedSection = section, !namedSection.isEmpty {
            let hit = try await service.articleByTitle(
                title: title, zim: zim, section: namedSection
            )
            return [
                "title": hit.title,
                "zim": hit.zim,
                "path": hit.path,
                "sections": [[
                    "title": hit.section.title.isEmpty ? "lead" : hit.section.title,
                    "text": hit.section.text,
                    "bytes": hit.section.bytes,
                ]],
            ] as [String: Any]
        }
        let resolved = try await ArticleHeuristics.sectionsByTitle(
            service: service, title: title, zim: zim
        )
        // For comparison we want each article's lead + 2 biggest narrative
        // sections — tighter than article_overview's default so the side-
        // by-side payload stays under the model's prompt budget.
        let picked = ArticleHeuristics.pickOverview(
            sections: resolved.sections, maxSections: 3
        )
        return [
            "title": resolved.title,
            "zim": resolved.zim,
            "path": resolved.path,
            "sections": picked.map { s -> [String: Any] in
                [
                    "title": s.title.isEmpty ? "lead" : s.title,
                    "text": s.text,
                    "bytes": s.bytes,
                ]
            },
        ] as [String: Any]
    }

    /// Shared helper used by `compare_articles` when given exactly
    /// two titles: probe for a dedicated Wikipedia relations article
    /// ("A–B relations", "Foreign relations of A", …) and return its
    /// lead + counterpart-mentioning sections. Returns nil (via
    /// throwing) if no such article exists, which the caller treats
    /// as the signal to fall back to side-by-side comparison.
    private func probeRelationsArticle(
        a: String, b: String, zim: String?
    ) async throws -> [String: Any]? {
        let candidates = ArticleHeuristics.relationshipCandidates(a: a, b: b)
        let aKey = a.lowercased()
        let bKey = b.lowercased()
        for candidate in candidates {
            do {
                let resolved = try await ArticleHeuristics.sectionsByTitle(
                    service: service, title: candidate, zim: zim
                )
                // Verify the resolved article actually names BOTH
                // subjects — the title-index fuzzy-match can drift
                // into related-but-wrong articles (real capture:
                // compare("London","Paris") → `Foreign relations of
                // London` → resolved as `Foreign_relations_of_the
                // _Mayor_of_London`, which is a mayor-office article,
                // not a London/Paris relations piece). Skip anything
                // that doesn't mention both subjects in the title.
                let titleLower = resolved.title.lowercased()
                let mentionsA = titleLower.contains(aKey)
                    || aKey.split(separator: " ").contains { titleLower.contains($0) }
                let mentionsB = titleLower.contains(bKey)
                    || bKey.split(separator: " ").contains { titleLower.contains($0) }
                guard mentionsA && mentionsB else { continue }
                let counterpart = candidate.lowercased().contains(aKey) ? b : a
                let picked = ArticleHeuristics.sectionsMentioning(
                    counterpart, in: resolved.sections, maxExtra: 3
                )
                return [
                    "strategy": "dedicated_relations_article",
                    // `title` too: the answer boundary and the fast-path
                    // grounding label read `title`, so without it the
                    // relations article was invisible ("the article").
                    "title": resolved.title,
                    "resolved_title": resolved.title,
                    "zim": resolved.zim,
                    "path": resolved.path,
                    "requested": [a, b],
                    "sections": picked.map { s -> [String: Any] in
                        [
                            "title": s.title.isEmpty ? "lead" : s.title,
                            "text": s.text,
                            "bytes": s.bytes,
                        ]
                    },
                ]
            } catch {
                continue
            }
        }
        return nil
    }

    private func dispatchNarrateArticle(args: [String: Any]) async throws -> [String: Any] {
        let title = (args["title"] as? String) ?? ""
        guard !title.isEmpty else {
            return ["error": "narrate_article requires a non-empty `title`."]
        }
        let zim = args["zim"] as? String
        let resolved = try await ArticleHeuristics.sectionsByTitle(
            service: service, title: title, zim: zim
        )
        let all = resolved.sections

        // Paged read ("continue" / "keep reading"): narrate from
        // `section_index` forward, accumulating whole sections until we
        // cross ~700 chars, then stop on the section boundary — so each
        // turn is a substantial beat, never a one-line stub, and Kokoro
        // gets a clean break. The host tracks `next_section_index` to
        // resume on the next "continue". Section indices are document
        // order and line up 1:1 with `article_overview`'s
        // `available_sections` (both come from `sectionsByTitle`).
        //
        // Without `section_index` we narrate the whole article (the
        // explicit "read me the article" path) exactly as before.
        if let startRaw = (args["section_index"] as? Int)
            ?? (args["section_index"] as? NSNumber)?.intValue
        {
            let start = max(0, startRaw)
            guard start < all.count else {
                return [
                    "pass_through": true,
                    "title": resolved.title,
                    "zim": resolved.zim,
                    "total_sections": all.count,
                    "reading_done": true,
                    "bytes": 0,
                    "text": "",
                ]
            }
            let minChars = 700
            var chunk: [ArticleSection] = []
            var i = start
            var acc = 0
            while i < all.count {
                let s = all[i]
                chunk.append(s)
                i += 1
                acc += s.text.count
                if acc >= minChars { break }
            }
            // Only the lead chunk (start == 0) leads with the article
            // title spoken as a sentence; mid-article continuations open
            // straight on the section heading ("Etymology. …").
            let body = ArticleHeuristics.formatForNarration(
                title: start == 0 ? resolved.title : "",
                sections: chunk
            )
            return [
                "pass_through": true,
                "title": resolved.title,
                "zim": resolved.zim,
                "path": resolved.path,
                "section_index": start,
                "sections_read": chunk.count,
                "next_section_index": i,
                "total_sections": all.count,
                "reading_done": i >= all.count,
                "bytes": body.utf8.count,
                "text": body,
            ]
        }

        let body = ArticleHeuristics.formatForNarration(
            title: resolved.title, sections: all
        )
        return [
            // Sentinel the host uses to short-circuit the normal "feed
            // tool result back to model" loop and emit `text` directly
            // as the assistant reply. See ChatSession for the check.
            "pass_through": true,
            "title": resolved.title,
            "zim": resolved.zim,
            "path": resolved.path,
            "section_count": all.count,
            "total_sections": all.count,
            "bytes": body.utf8.count,
            "text": body,
        ]
    }

    /// Sample real articles from the loaded encyclopedia's editorial main
    /// page. Each candidate is opened before it is returned, so the user sees
    /// a canonical title plus an actual lead preview—not a navigation label
    /// or an invented category. This is intentionally host-only; the
    /// deterministic intent router calls it without a model round-trip.
    private func dispatchDiscoverTopics(
        args: [String: Any]
    ) async throws -> [String: Any] {
        let requestedKind = (args["kind"] as? String)
            .flatMap(ZimKind.init(rawValue:))
        let limit = max(1, min(8, Self.intArg(args["limit"]) ?? 6))
        let requestedOffset = max(0, Self.intArg(args["offset"]) ?? 0)
        let inventory = try await service.inventory()
        let encyclopedias = inventory.zims.filter {
            $0.kind == .wikipedia || $0.kind == .mdwiki
        }
        guard let selected = encyclopedias.first(where: {
            requestedKind == nil || $0.kind == requestedKind
        }) ?? encyclopedias.first else {
            return [
                "error": "No Wikipedia or WikiMed archive is loaded.",
                "count": 0,
                "topics": [] as [[String: Any]],
            ]
        }
        guard let page = try await service.mainPage(zim: selected.name).first
        else {
            return [
                "error": "The loaded \(selected.kind.rawValue) archive has no readable main page.",
                "zim": selected.name,
                "count": 0,
                "topics": [] as [[String: Any]],
            ]
        }

        let links = WikiLinks.discoveryCandidates(
            html: page.text, max: 96)
        // A cursor points into a stable candidate list. Do not reopen every
        // previous article on each page, or clamp later pages to one offset.
        let offset = requestedOffset < links.count ? requestedOffset : 0
        var nextOffset = 0
        var resolved: [[String: Any]] = []
        var seenTitles = Set<String>()
        for (index, link) in links.enumerated().dropFirst(offset) {
            try Task.checkCancellation()
            nextOffset = index + 1 < links.count ? index + 1 : 0
            guard !link.path.isEmpty else { continue }
            let article: ArticleResult
            if let exact = try? await service.article(
                path: link.path, zim: selected.name)
            {
                article = exact
            } else if let byTitle = try? await service.articleByTitle(
                title: link.title, zim: selected.name, section: "lead")
            {
                article = ArticleResult(
                    zim: byTitle.zim,
                    path: byTitle.path,
                    title: byTitle.title,
                    mimetype: "text/html",
                    text: byTitle.section.text,
                    bytes: byTitle.section.bytes)
            } else {
                continue
            }
            let sections = article.mimetype.contains("html")
                ? ArticleSections.parse(html: article.text)
                : [ArticleSection(title: "", level: 0, text: article.text)]
            guard let lead = sections.first(where: { $0.title.isEmpty }),
                  let cleaned = Self.cleanedWikiExcerpt(
                    title: article.title, leadText: lead.text)
            else { continue }
            let title = article.title.trimmingCharacters(
                in: .whitespacesAndNewlines)
            let key = title.lowercased()
            guard title.count >= 3, cleaned.count >= 80,
                  seenTitles.insert(key).inserted
            else { continue }
            resolved.append([
                "title": title,
                "path": article.path,
                "preview": ArticleHeuristics.trimToSentence(
                    cleaned, maxChars: 280),
            ])
            if resolved.count >= limit { break }
        }
        return [
            "zim": selected.name,
            "kind": selected.kind.rawValue,
            "source_title": page.title,
            "count": resolved.count,
            "topics": resolved,
            "next_offset": nextOffset,
            "cycle_complete": nextOffset == 0,
        ]
    }

    private func dispatchNearbyStories(args: [String: Any]) async throws -> [String: Any] {
        if Self.coordOutOfRange(args["lat"], args["lon"]) {
            return Self.outOfRangeError(tool: "nearby_stories", latKey: "lat", lonKey: "lon", args: args)
        }
        var center = Self.coordPair(args["lat"], args["lon"])
        if center == nil { center = await hostLocation() }
        guard let (lat, lon) = center else {
            return [
                "error": "nearby_stories needs numeric `lat` and `lon` (or a GPS "
                    + "fix from the host). For a named place, call "
                    + "`nearby_stories(place: …)` instead.",
            ]
        }
        let radius = max(0.05, min(100, Self.doubleArg(args["radius_km"]) ?? 2.0))
        let maxStories = max(1, min(10, Self.intArg(args["max_stories"]) ?? 4))
        let kinds = Self.stringList(args["kinds"])
        let zim = args["zim"] as? String
        let excludeNames = Set(
            (Self.nameList(args["exclude_names"]) ?? []).map {
                $0.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
            })
        return try await buildNearbyStories(
            lat: lat, lon: lon, radius: radius,
            maxStories: maxStories, kinds: kinds, zim: zim,
            origin: ["lat": lat, "lon": lon],
            resolved: nil,
            excludeNames: excludeNames
        )
    }

    private func dispatchNearbyStoriesAtPlace(args: [String: Any]) async throws -> [String: Any] {
        guard let place = Self.stringArg(args["place"]) else {
            return ["error": "nearby_stories needs a non-empty `place`, or numeric `lat`/`lon`."]
        }
        let radius = max(0.05, min(100, Self.doubleArg(args["radius_km"]) ?? 2.0))
        let maxStories = max(1, min(10, Self.intArg(args["max_stories"]) ?? 4))
        let kinds = Self.stringList(args["kinds"])
        let zim = args["zim"] as? String
        let excludeNames = Set(
            (Self.nameList(args["exclude_names"]) ?? []).map {
                $0.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
            })
        // Reuse the streetzim geocode path used by near_named_place — fans
        // out across loaded streetzims if the pinned one misses.
        let hits = try await service.geocode(
            query: place, limit: 1, zim: zim, kinds: nil
        )
        guard let first = hits.first else {
            throw ZimServiceError.noMatch(place)
        }
        return try await buildNearbyStories(
            lat: first.lat, lon: first.lon, radius: radius,
            maxStories: maxStories, kinds: kinds, zim: zim,
            origin: nil,
            resolved: first,
            excludeNames: excludeNames
        )
    }

    /// Shared body for both story tools: pull POIs with a Wikipedia link
    /// in range, fetch the lead paragraph in parallel, trim each to ~800
    /// chars on a sentence boundary. Overfetches nearby POIs to survive
    /// wiki titles that don't resolve in the loaded ZIMs.
    private func buildNearbyStories(
        lat: Double, lon: Double, radius: Double,
        maxStories: Int, kinds: [String]?, zim: String?,
        origin: [String: Double]?, resolved: Place?,
        excludeNames: Set<String>
    ) async throws -> [String: Any] {
        let overfetch = max(maxStories * 3, maxStories + 3)
        let preferredStoryKinds = [
            "museum", "historic", "attraction",
            "landmark", "monument", "park",
        ]
        var nearby = try await service.nearPlaces(
            lat: lat, lon: lon,
            radiusKm: radius,
            limit: overfetch,
            kinds: kinds,
            zim: zim,
            hasWiki: true
        )
        // A kind-less pass on a map too large to scan returns nothing without
        // looking; the story kinds are served from the category index.
        if nearby.scanSkipped, nearby.results.isEmpty, kinds == nil {
            nearby = try await service.nearPlaces(
                lat: lat, lon: lon,
                radiusKm: radius,
                limit: overfetch,
                kinds: preferredStoryKinds,
                zim: zim,
                hasWiki: true
            )
        }
        func isExcluded(_ place: Place, names: Set<String>) -> Bool {
            let name = place.name.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
            let wikiTitle = (place.wiki ?? "").split(separator: ":", maxSplits: 1).last
                .map(String.init)?.replacingOccurrences(of: "_", with: " ")
                .lowercased().trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            return names.contains(name) || (!wikiTitle.isEmpty && names.contains(wikiTitle))
        }
        let candidates: [(place: Place, distanceMeters: Double)] = nearby.results
            .filter { pair in
                let w = pair.place.wiki ?? ""
                return !w.isEmpty && !isExcluded(pair.place, names: excludeNames)
            }


        func streetMapFallback(excluding names: Set<String>) async throws -> [[String: Any]] {
            let preferredKinds = kinds ?? preferredStoryKinds
            var places = try await service.nearPlaces(
                lat: lat, lon: lon,
                radiusKm: radius,
                limit: maxStories * 2,
                kinds: preferredKinds,
                zim: zim,
                hasWiki: false)
            var rows = places.results.filter { pair in
                !isExcluded(pair.place, names: names)
            }
            if rows.isEmpty, kinds == nil {
                places = try await service.nearPlaces(
                    lat: lat, lon: lon,
                    radiusKm: radius,
                    limit: maxStories * 2,
                    kinds: nil,
                    zim: zim,
                    hasWiki: false)
                rows = places.results.filter { pair in
                    !isExcluded(pair.place, names: names)
                }
            }
            return rows.prefix(maxStories).map { pair in
                let place = pair.place
                let category = place.subtype.isEmpty
                    ? place.kind
                    : place.subtype
                let categoryLabel = category.replacingOccurrences(
                    of: "_", with: " ")
                return [
                    "place_name": place.name,
                    "place_kind": place.kind,
                    "place_subtype": place.subtype,
                    "lat": place.lat,
                    "lon": place.lon,
                    "distance_m": Int(pair.distanceMeters.rounded()),
                    "excerpt": categoryLabel.isEmpty
                        ? "A real place in the loaded offline map."
                        : "Offline map category: \(categoryLabel).",
                    "has_more_sections": false,
                ] as [String: Any]
            }
        }

        let svc = service
        let excerpts: [(Int, [String: Any])] = await withTaskGroup(
            of: (Int, [String: Any]?).self
        ) { group in
            for (i, pair) in candidates.prefix(maxStories * 2).enumerated() {
                let place = pair.place
                let distance = pair.distanceMeters
                let wiki = place.wiki ?? ""
                group.addTask { [svc] in
                    do {
                        // Wiki tag form "en:HP_Garage" is stripped of prefix
                        // inside articleByTitle; we pass the raw tag so the
                        // lookup stays identical to how get_article_by_title
                        // handles near_places' `wikipedia` field today.
                        let hit = try await svc.articleByTitle(
                            title: wiki, zim: nil, section: "lead"
                        )
                        guard let excerpt = Self.cleanedWikiExcerpt(
                            title: hit.title, leadText: hit.section.text
                        ) else { return (i, nil) }
                        return (i, [
                            "place_name": place.name,
                            "wiki_title": hit.title,
                            "wiki_tag": wiki,
                            "zim": hit.zim,
                            "path": hit.path,
                            "lat": place.lat,
                            "lon": place.lon,
                            "distance_m": Int(distance.rounded()),
                            "excerpt": excerpt,
                            "has_more_sections": true,
                        ])
                    } catch {
                        return (i, nil)
                    }
                }
            }
            var collected: [(Int, [String: Any])] = []
            for await row in group {
                if let payload = row.1 {
                    collected.append((row.0, payload))
                }
            }
            return collected
        }

        try Task.checkCancellation()
        // The article's canonical title can differ from both the map name
        // and its wiki tag. Exclude aliases too, including the map fallback.
        let resolvedExclusions = Set(excerpts.compactMap { row -> String? in
            guard let title = row.1["wiki_title"] as? String,
                  excludeNames.contains(title.lowercased().trimmingCharacters(in: .whitespacesAndNewlines))
            else { return nil }
            return (row.1["place_name"] as? String)?
                .lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        })
        var stories = excerpts
            .filter { !resolvedExclusions.contains(($0.1["place_name"] as? String ?? "")
                .lowercased().trimmingCharacters(in: .whitespacesAndNewlines)) }
            .sorted { $0.0 < $1.0 }
            .prefix(maxStories)
            .map(\.1)
        var storySource = "wikipedia"
        var note: String?
        if stories.isEmpty {
            stories = try await streetMapFallback(excluding: excludeNames.union(resolvedExclusions))
            storySource = "streetzim"
            note = stories.isEmpty
                ? "No notable places were found in range."
                : "No nearby Wikipedia articles resolved; returned grounded "
                    + "StreetZIM map leads instead."
        } else if stories.count < maxStories
                    && candidates.count > stories.count {
            note = "Some wiki-linked places had articles that didn't resolve "
                + "in the loaded Wikipedia ZIM — returned the ones that did."
        }
        var out: [String: Any] = [
            "radius_km": radius,
            "count": stories.count,
            "story_source": storySource,
            "stories": stories,
        ]
        if let note { out["note"] = note }
        if let origin { out["origin"] = origin }
        if let resolved { out["resolved"] = Self.encodePlace(resolved) }
        return out
    }

    /// Composite "how far / which way is X" answer: geocode the target,
    /// then straight-line distance + compass bearing from the user's
    /// position (or an explicit origin). Packages the geocode→math chain
    /// the model can't run itself (it has no trig and `geocode` isn't
    /// declared). Deliberately cheap — no routing graph work; the reply
    /// carries an honest walking-time estimate and points the model at
    /// `route_from_places` when the user wants an actual route.
    private func dispatchDistanceTo(args: [String: Any]) async throws -> [String: Any] {
        // Origin: explicit from_lat/from_lon, else the host GPS fix. A
        // `(0, 0)` placeholder counts as absent, so the GPS fallback runs.
        if Self.coordOutOfRange(args["from_lat"], args["from_lon"]) {
            return Self.outOfRangeError(tool: "distance_to", latKey: "from_lat", lonKey: "from_lon", args: args)
        }
        if Self.coordOutOfRange(args["lat"], args["lon"]) {
            return Self.outOfRangeError(tool: "distance_to", latKey: "lat", lonKey: "lon", args: args)
        }
        var fromPair = Self.coordPair(args["from_lat"], args["from_lon"])
        if fromPair == nil { fromPair = await hostLocation() }
        guard let (oLat, oLon) = fromPair else {
            return [
                "error": "distance_to needs the user's GPS fix (or explicit "
                    + "`from_lat`+`from_lon`) as the origin. Neither is available.",
            ]
        }

        // Target: explicit lat/lon, else geocode the `place` string. A
        // `(0, 0)` placeholder must not beat a real `place` — that measured
        // the distance to Null Island and labelled it with the place name.
        let explicitTarget = Self.coordPair(args["lat"], args["lon"])
        var tLat = explicitTarget?.lat
        var tLon = explicitTarget?.lon
        var resolvedPlace: Place?
        let placeName = (args["place"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if tLat == nil || tLon == nil {
            guard !placeName.isEmpty else {
                return [
                    "error": "distance_to needs a `place` name or explicit "
                        + "`lat`+`lon` for the target.",
                ]
            }
            let hits = try await service.geocode(
                query: placeName, limit: 1,
                zim: args["zim"] as? String, kinds: nil
            )
            guard let hit = hits.first else {
                return [
                    "error": "Could not resolve \"\(placeName)\" in the loaded "
                        + "streetzim. Try a different name or a nearby landmark.",
                ]
            }
            resolvedPlace = hit
            tLat = hit.lat
            tLon = hit.lon
        }
        guard let dLat = tLat, let dLon = tLon else {
            return ["error": "distance_to could not determine target coordinates."]
        }

        let meters = GeoMath.haversineMeters(oLat, oLon, dLat, dLon)
        let bearing = GeoMath.bearingDegrees(
            fromLat: oLat, fromLon: oLon, toLat: dLat, toLon: dLon)
        let compass = GeoMath.compassPoint(degrees: bearing)
        // Straight-line × 1.3 street-detour factor at 5 km/h — an honest
        // "roughly N minutes on foot", not a routed figure.
        let walkMinutes = Int(((meters * 1.3) / (5000.0 / 60.0)).rounded())
        var out: [String: Any] = [
            "target": resolvedPlace?.name ?? placeName,
            "distance_m": Int(meters.rounded()),
            "distance_km": (meters / 100).rounded() / 10,
            "direction": compass,
            "bearing_deg": Int(bearing.rounded()),
            "walk_minutes_estimate": max(1, walkMinutes),
            "note": "Straight-line distance and direction from the user's "
                + "position. For an actual road route + driving time, call "
                + "`route_from_places`.",
        ]
        if let p = resolvedPlace {
            out["target_resolved"] = Self.encodePlace(p)
        }
        return out
    }

    private func dispatchWhatIsHere(args: [String: Any]) async throws -> [String: Any] {
        if Self.coordOutOfRange(args["lat"], args["lon"]) {
            return Self.outOfRangeError(tool: "what_is_here", latKey: "lat", lonKey: "lon", args: args)
        }
        var here = Self.coordPair(args["lat"], args["lon"])
        if here == nil { here = await hostLocation() }
        guard let (resolvedLat, resolvedLon) = here else {
            return [
                "error": "what_is_here needs either explicit `lat`+`lon` or a "
                    + "host-supplied GPS fix. Neither is available.",
            ]
        }
        // Reverse-geocode approximation: nearest admin-named place within
        // 1.5 km. No separate reverse-geocode primitive exists today; this
        // leans on the same proximity index as near_places.
        let nearest = try await service.nearPlaces(
            lat: resolvedLat, lon: resolvedLon,
            radiusKm: 1.5, limit: 5,
            kinds: ["place"],
            zim: args["zim"] as? String,
            hasWiki: false
        )
        guard let first = nearest.results.first else {
            return [
                "error": "No named place (neighborhood / city) within 1.5 km "
                    + "of (\(resolvedLat), \(resolvedLon)). This streetzim may "
                    + "not cover the current location.",
                "lat": resolvedLat,
                "lon": resolvedLon,
            ]
        }
        var out: [String: Any] = [
            "lat": resolvedLat,
            "lon": resolvedLon,
            "nearest_named_place": first.place.name,
            "admin_area": first.place.subtype.isEmpty ? first.place.kind : first.place.subtype,
            "distance_m": Int(first.distanceMeters.rounded()),
            "direction": GeoMath.compassPoint(
                fromLat: resolvedLat, fromLon: resolvedLon,
                toLat: first.place.lat, toLon: first.place.lon),
            "place_lat": first.place.lat,
            "place_lon": first.place.lon,
        ]
        if let wiki = first.place.wiki, !wiki.isEmpty {
            out["wikipedia"] = wiki
            if let hit = try? await service.articleByTitle(
                title: wiki, zim: nil, section: "lead"
            ),
               let summary = Self.cleanedWikiExcerpt(
                title: hit.title, leadText: hit.section.text
               )
            {
                out["wiki_title"] = hit.title
                out["wiki_zim"] = hit.zim
                // Article path so the host's drift extractor can offer
                // "hear about <neighborhood>" as a wiki-backed thread.
                out["wiki_path"] = hit.path
                out["wiki_summary"] = summary
            }
        }
        // Runners-up: the other wiki-backed places within the geocode radius
        // become conversational drift threads ("you're in X — want to hear
        // about the museum next door?"). The nearest place is the focus
        // subject, so skip it; keep only wiki-backed neighbours so each offer
        // leads to a real article.
        let siblings: [[String: Any]] = nearest.results.dropFirst().compactMap { r in
            guard let w = r.place.wiki, !w.isEmpty else { return nil }
            return [
                "name": r.place.name,
                "wikipedia": w,
                "lat": r.place.lat,
                "lon": r.place.lon,
                "distance_m": Int(r.distanceMeters.rounded()),
            ]
        }
        if !siblings.isEmpty { out["nearby"] = Array(siblings.prefix(4)) }
        return out
    }

    private func dispatchRouteStatus() async -> [String: Any] {
        guard let provider = hostStateProvider else {
            return [
                "error": "route_status is only available when the host wires a "
                    + "route-state provider. No active-route plumbing in this "
                    + "environment.",
            ]
        }
        let snap = await provider()
        guard let route = snap.activeRoute else {
            return [
                "error": "No active driving route. Plan one first with "
                    + "`route_from_places`.",
            ]
        }
        guard let loc = snap.currentLocation else {
            return [
                "destination_name": route.destinationName,
                "total_km": route.totalDistanceMeters / 1000.0,
                "total_minutes": route.totalDurationSeconds / 60.0,
                "progress_pct": 0,
                "total_steps": route.turnByTurn.count,
                "note": "GPS fix not yet available — reporting full-route totals.",
            ]
        }
        let progress = route.remaining(at: .init(lat: loc.lat, lon: loc.lon))
        let pct = Int((progress.fractionDone * 100).rounded())
        // Approximate which turn is next by slotting progress into the
        // turn list. The `turnByTurn` array isn't index-aligned with the
        // polyline (it's one-per-road-segment), so this is a rough
        // heuristic — fine for "what's my next turn" voice prompts.
        var nextStep: String = ""
        if !route.turnByTurn.isEmpty {
            let idx = min(
                route.turnByTurn.count - 1,
                Int(progress.fractionDone * Double(route.turnByTurn.count))
            )
            nextStep = route.turnByTurn[idx]
        }
        return [
            "destination_name": route.destinationName,
            "remaining_km": progress.remainingMeters / 1000.0,
            "remaining_minutes": progress.remainingSeconds / 60.0,
            "progress_pct": pct,
            "next_step": nextStep,
            "total_steps": route.turnByTurn.count,
        ]
    }

    // MARK: - Encoders

    private static func encodeInventory(_ inv: InventoryResult) -> [String: Any] {
        let zims = inv.zims.map { z -> [String: Any] in
            [
                "name": z.name,
                "kind": z.kind.rawValue,
                "title": z.metadata.title,
                "description": z.metadata.description,
                "language": z.metadata.language,
                "creator": z.metadata.creator,
                "publisher": z.metadata.publisher,
                "date": z.metadata.date,
                "tags": z.metadata.tags,
                "article_count": z.metadata.articleCount,
                "has_routing": z.hasRoutingData,
            ]
        }
        return [
            "zims": zims,
            "count": inv.zims.count,
            "capabilities": inv.capabilities,
        ]
    }

    private static func encodeArticle(_ a: ArticleResult) -> [String: Any] {
        [
            "zim": a.zim, "path": a.path, "title": a.title,
            "mimetype": a.mimetype, "text": a.text, "bytes": a.bytes,
        ]
    }

    private static func encodeHit(_ h: SearchHitResult) -> [String: Any] {
        [
            "zim": h.zim, "kind": h.kind.rawValue, "path": h.path,
            "title": h.title, "snippet": h.snippet,
        ]
    }

    /// Fetch Wikipedia lead paragraphs in parallel for every result
    /// that carries a `wiki` OSM tag (e.g. `"en:HP_Garage"`). Gives
    /// the chat-bubble map popup + the `List` sheet something richer
    /// than kind + distance to show when the user taps a pin; also
    /// means the skip-model-reply fast path can present real content
    /// without a second model turn.
    ///
    /// Returns a dict keyed by the result row's index so
    /// `encodeNearPlaces` can look up the matching excerpt without
    /// relying on positional pairing. Failures (wiki tag present but
    /// the article isn't in any loaded ZIM) drop silently — the row
    /// just doesn't get enriched.
    func fetchWikiExcerpts(
        for result: NearPlacesResult
    ) async -> [Int: [String: Any]] {
        // Overall cap so a result set of 50+ hits doesn't kick off 50
        // parallel ZIM reads — a handful of leads is enough to dress
        // up the top pins the user will actually see on the map.
        let cap = 10
        var candidates: [(idx: Int, wiki: String)] = []
        candidates.reserveCapacity(min(cap, result.results.count))
        // Single pass gathers the capped candidate list AND the
        // wiki-tagged total for the diagnostic log below (this used to
        // re-filter + allocate the whole result set just to count).
        var totalWikiTagged = 0
        for (idx, pair) in result.results.enumerated() {
            let w = pair.place.wiki ?? ""
            if !w.isEmpty {
                totalWikiTagged += 1
                if candidates.count < cap {
                    candidates.append((idx, w))
                }
            }
        }
        // Diagnostic log — `print()` to stderr doesn't reach
        // `idevicesyslog`, so route through `os.Logger` which the
        // host's streamer captures. Tells us whether "no wiki on pins"
        // is because the streetzim records didn't carry the tag vs
        // the article not resolving against a loaded Wikipedia ZIM.
        let sampleNames = result.results.prefix(3)
            .map { $0.place.name.isEmpty ? "(unnamed)" : $0.place.name }
            .joined(separator: ", ")
        Self.toolLog.notice(
            "fetchWikiExcerpts: \(totalWikiTagged, privacy: .public) of \(result.results.count, privacy: .public) results carry a wiki tag; sample: \(sampleNames, privacy: .public); fetching \(candidates.count, privacy: .public)"
        )
        // Even when the streetzim contributed no tagged candidates
        // we still want the name-search fallback to run — that's the
        // whole point of the fallback. So instead of an early
        // `return [:]`, fall through to the task-group with zero
        // primary tasks + let the fallback pass do the heavy lifting.
        let svc = service
        return await withTaskGroup(
            of: (Int, [String: Any]?).self,
            returning: [Int: [String: Any]].self
        ) { group in
            for (idx, wikiTag) in candidates {
                group.addTask { [svc] in
                    do {
                        let hit = try await svc.articleByTitle(
                            title: wikiTag, zim: nil, section: "lead"
                        )
                        guard let excerpt = Self.cleanedWikiExcerpt(
                            title: hit.title, leadText: hit.section.text
                        ) else { return (idx, nil) }
                        return (idx, [
                            "excerpt": excerpt,
                            "wiki_title": hit.title,
                            "wiki_path": hit.path,
                            "zim": hit.zim,
                        ])
                    } catch {
                        return (idx, nil)
                    }
                }
            }
            var out: [Int: [String: Any]] = [:]
            for await (idx, payload) in group {
                if let payload { out[idx] = payload }
            }
            Self.toolLog.notice(
                "fetchWikiExcerpts: enriched \(out.count, privacy: .public) of \(candidates.count, privacy: .public) via OSM wiki-tag"
            )
            // Name-search fallback DISABLED (2026-04-22).
            //
            // The fallback tried to enrich rows OSM didn't wiki-tag
            // by running a Wikipedia search on the place name and
            // attaching the top hit's lead. Two real-device captures
            // show why this is almost always wrong for short,
            // common-noun POI names:
            //
            //   * "Taverna" (local Greek restaurant) → Wikipedia's
            //     `Taverna` article, which is about the scientific
            //     workflow software of the same name. The user sees
            //     a software description under a restaurant row.
            //   * "Masterworks" (local art-related POI) →
            //     Wikipedia's generic `Masterworks` concept article
            //     (a glossary-style entry on notable artworks).
            //
            // Even with exact-normalised-title matching + disambig
            // rejection, a single-word POI name that's ALSO a
            // common-noun Wikipedia entry will pass every check the
            // resolver runs. The article exists, the title matches,
            // it isn't a disambig page — but it isn't ABOUT this
            // place. The OSM wiki-tag primary path is an explicit
            // link from the mapper who tagged the node; the
            // fallback is a guess at string similarity.
            //
            // Trust the OSM tag, skip the guess. Leaving
            // `fetchWikiExcerptsByNameSearch` in place (not deleted)
            // so a future, stricter variant can re-enable it — the
            // current problem is the activation gate, not the
            // tightening we've already done.
            return out
        }
    }

    /// Secondary enrichment — searches the loaded Wikipedia ZIM by
    /// place name for rows the streetzim didn't tag. Only accepts a
    /// hit when the returned title *closely* matches the place's
    /// name (loose-equal after punctuation strip), so a generic
    /// "restaurant" query doesn't latch onto the restaurant
    /// Wikipedia article.
    func fetchWikiExcerptsByNameSearch(
        for result: NearPlacesResult,
        excluding alreadyEnriched: Set<Int>,
        cap: Int
    ) async -> [Int: [String: Any]] {
        var candidates: [(idx: Int, name: String)] = []
        for (idx, pair) in result.results.enumerated() {
            if alreadyEnriched.contains(idx) { continue }
            let name = pair.place.name
            if name.count < 4 { continue }  // skip 1–3 char POIs
            candidates.append((idx, name))
            if candidates.count >= cap { break }
        }
        if candidates.isEmpty { return [:] }
        let svc = service
        return await withTaskGroup(
            of: (Int, [String: Any]?).self,
            returning: [Int: [String: Any]].self
        ) { group in
            for (idx, name) in candidates {
                group.addTask { [svc] in
                    do {
                        let hits = try await svc.search(
                            query: name, limit: 3, kind: .wikipedia
                        )
                        guard let hit = hits.first else { return (idx, nil) }
                        // Tight title match. The previous "a contains
                        // b OR b contains a" loosening let too many
                        // unrelated concept pages through — e.g.
                        // "Wine Cellar" → `Wine_cellar` (generic
                        // concept article about wine cellars in
                        // general, not this specific place). Demand
                        // a normalised-equal title; anything else is
                        // a fuzzy match we can't trust.
                        let a = Self.normaliseTitle(name)
                        let b = Self.normaliseTitle(hit.title)
                        if a != b { return (idx, nil) }
                        let article = try await svc.articleByTitle(
                            title: hit.path.hasPrefix("A/")
                                ? String(hit.path.dropFirst(2))
                                : hit.title,
                            zim: hit.zim, section: "lead"
                        )
                        // Still run through the disambig / title-rep
                        // cleaner — an exact normalised title match
                        // can still land on a disambiguation page for
                        // short generic names (real capture: "Oak
                        // Grove" → `Oak_Grove` → "may refer to:").
                        guard let excerpt = Self.cleanedWikiExcerpt(
                            title: article.title,
                            leadText: article.section.text
                        ) else { return (idx, nil) }
                        return (idx, [
                            "excerpt":     excerpt,
                            "wiki_title":  article.title,
                            "wiki_path":   article.path,
                            "zim":         article.zim,
                        ])
                    } catch {
                        return (idx, nil)
                    }
                }
            }
            var out: [Int: [String: Any]] = [:]
            for await (idx, payload) in group {
                if let payload { out[idx] = payload }
            }
            return out
        }
    }

    /// Loose-equality normaliser for comparing OSM place names to
    /// Wikipedia article titles. Drops ampersands / periods /
    /// redundant spaces and lowercases; `&` → `and` so "Iris & B.
    /// Gerald Cantor Center" matches "Iris and B. Gerald Cantor
    /// Center" when Wikipedia uses the spelled-out form.
    private static func normaliseTitle(_ s: String) -> String {
        let lowered = s.lowercased()
            .replacingOccurrences(of: "&", with: "and")
            .replacingOccurrences(of: ".", with: "")
            .replacingOccurrences(of: ",", with: "")
            .replacingOccurrences(of: "'", with: "")
        // Collapse whitespace runs to single spaces then trim.
        let parts = lowered.split(whereSeparator: { $0.isWhitespace })
        return parts.joined(separator: " ")
    }

    /// Shared encoder for `near_places` / `near_named_place` results.
    /// Emits the headline counts + category breakdown *first* so a small
    /// model can answer "20 cafes, 10 bars …" without having to scan the
    /// full `results` list.
    private static func encodeNearPlaces(
        query: String? = nil,
        origin: [String: Double]? = nil,
        resolved: Place? = nil,
        radius: Double,
        result: NearPlacesResult,
        excerpts: [Int: [String: Any]] = [:]
    ) -> [String: Any] {
        // Breakdown sorted descending so the model sees the biggest
        // buckets first — encourages "N cafes, M bars, …" phrasing.
        let sortedBreakdown = result.breakdown
            .sorted { a, b in
                if a.value != b.value { return a.value > b.value }
                return a.key < b.key
            }
            .map { (kv) -> [String: Any] in
                ["category": kv.key, "count": kv.value]
            }
        // Detect buckets that have counts > 0 in by_category but no
        // member present in `results` (because `results` is top-N nearest
        // across the entire radius). The model routinely reports "3
        // neighbourhoods" and then names only the one that happened to
        // land in top-N; this field tells it exactly which buckets it
        // must re-query to enumerate.
        let resultKinds = Set(result.results.flatMap { r -> [String] in
            var keys: [String] = []
            if !r.place.subtype.isEmpty { keys.append(r.place.subtype.lowercased()) }
            if !r.place.kind.isEmpty { keys.append(r.place.kind.lowercased()) }
            return keys
        })
        let underrepresented = result.breakdown
            .filter { !resultKinds.contains($0.key.lowercased()) }
            .map(\.key).sorted()
        var out: [String: Any] = [
            "radius_km": radius,
            // Grand total across every category that fell in the radius.
            // `by_category` sums to this.
            "total_in_radius": result.totalInRadius,
            // Each row: {"category": "<osm_type>", "count": N}. Note that
            // "poi" is a generic OSM catchall (anything tagged
            // amenity/tourism/… that didn't fit a finer bucket) — treat it
            // as one bucket among many, NOT as "points of interest" in the
            // user-facing sense.
            "by_category": sortedBreakdown,
            // How many entries are in `results` below (capped at `limit`).
            // NOT the same as `total_in_radius`.
            "results_shown": result.results.count,
            "results": result.results.enumerated().map { idx, pair -> [String: Any] in
                var r = encodePlace(pair.place)
                r["distance_m"] = Int(pair.distanceMeters.rounded())
                // Compass direction from the query origin, so the model
                // can say "200 m north-east" instead of a bare distance.
                if let origin, let oLat = origin["lat"], let oLon = origin["lon"],
                   !(oLat == 0 && oLon == 0)
                {
                    r["direction"] = GeoMath.compassPoint(
                        fromLat: oLat, fromLon: oLon,
                        toLat: pair.place.lat, toLon: pair.place.lon)
                }
                // Inject Wikipedia lead + path when `fetchWikiExcerpts`
                // resolved the place's `wiki` tag. Popup rendering on
                // the iOS side reads `excerpt` / `wiki_path` to show
                // the summary + "Read article" button.
                if let enrich = excerpts[idx] {
                    if let excerpt = enrich["excerpt"] as? String, !excerpt.isEmpty {
                        r["excerpt"] = excerpt
                    }
                    if let path = enrich["wiki_path"] as? String, !path.isEmpty {
                        r["wiki_path"] = path
                    }
                    if let title = enrich["wiki_title"] as? String, !title.isEmpty {
                        r["wiki_title"] = title
                    }
                }
                return r
            },
            // Embed the usage contract in every response so the model sees
            // it on every turn, not just at tool-list setup time.
            "usage_note":
                "`results` holds the top-N nearest places across ALL categories. "
                + "A bucket in `by_category` may have members NOT present in "
                + "`results`. To list items in a specific bucket, call this "
                + "tool again with `kinds=[\"<category>\"]`. NEVER invent "
                + "names for buckets whose members are not in `results`.",
        ]
        if !underrepresented.isEmpty {
            out["categories_needing_drill_in"] = underrepresented
        }
        if let query { out["query"] = query }
        if let origin { out["origin"] = origin }
        if let resolved { out["resolved"] = encodePlace(resolved) }
        return out
    }

    private static func encodePlace(_ p: Place) -> [String: Any] {
        var out: [String: Any] = [
            "name": p.name, "type": p.kind, "lat": p.lat, "lon": p.lon,
        ]
        if !p.subtype.isEmpty { out["subtype"] = p.subtype }
        // `location` means two different things in streetzim records:
        //   • `addr` kind → a real street address; always useful.
        //   • everything else → an admin-boundary label assigned by the
        //     generator. We've seen DC landmarks mislabelled as "Silver
        //     Spring, Maryland" etc., so we suppress it here to keep the
        //     model from confidently repeating bad data. Once the
        //     streetzim generator fixes its admin lookup this can come
        //     back unconditionally.
        if !p.location.isEmpty, p.kind.lowercased() == "addr" {
            out["location"] = p.location
        }
        // Forward streetzim cross-refs so the model can chain to the
        // Wikipedia ZIM via `get_article(path: "A/" + w.split(":",1)[1])`.
        if let w = p.wiki, !w.isEmpty { out["wikipedia"] = w }
        if let q = p.wikidata, !q.isEmpty { out["wikidata"] = q }
        // Overture enrichment — same short keys the iOS parser reads
        // (`parsePlacesJSON` looks for `ws`/`p`/`brand`). Only emitted
        // when the record had them; keeps older streetzim payloads
        // indistinguishable on the wire.
        if let ws = p.website { out["ws"] = ws }
        if let ph = p.phone { out["p"] = ph }
        if let br = p.brand { out["brand"] = br }
        return out
    }

    private static func encodeRoute(_ r: Route) -> [String: Any] {
        [
            "origin": ["lat": r.origin.lat, "lon": r.origin.lon],
            "destination": ["lat": r.destination.lat, "lon": r.destination.lon],
            "origin_node": r.originNode,
            "destination_node": r.destinationNode,
            "distance_m": r.distanceMeters,
            "distance_km": r.distanceKilometers,
            "duration_s": r.durationSeconds,
            "duration_min": r.durationMinutes,
            "roads": r.roads.map { [
                "name": $0.name.isEmpty ? "(unnamed road)" : $0.name,
                "distance_m": $0.distanceMeters,
                "duration_s": $0.durationSeconds,
            ] },
            "polyline": r.polyline.map { [$0.lat, $0.lon] },
            "turn_by_turn": r.turnByTurn,
        ]
    }

    // MARK: - Schemas (stored as baked JSON so the tool list has zero cost)

    private static let emptyObjectSchema: Data =
        #"{"type":"object","properties":{}}"#.data(using: .utf8)!

    private static let searchSchema: Data = #"""
    {"type":"object","required":["query"],"properties":{
        "query":{"type":"string"},
        "limit":{"type":"integer","default":10,"minimum":1,"maximum":50},
        "kind":{"type":"string","enum":["wikipedia","mdwiki","streetzim","generic"]}
    }}
    """#.data(using: .utf8)!

    private static let articleSchema: Data = #"""
    {"type":"object","required":["path"],"properties":{
        "path":{"type":"string","description":"ZIM entry path (e.g. A/Aspirin)"},
        "zim":{"type":"string","description":"Optional: restrict to this ZIM filename."}
    }}
    """#.data(using: .utf8)!

    private static let articleSectionSchema: Data = #"""
    {"type":"object","properties":{
        "title":{"type":"string","description":"Article title (e.g. \"Palo Alto\"). Pass this OR `path`."},
        "path":{"type":"string","description":"ZIM entry path from a search hit (e.g. A/Aspirin). Pass this OR `title`."},
        "section":{"type":"string","description":"Section title (see `available_sections` from `article_overview`). Omit or pass 'lead' for the introduction."},
        "zim":{"type":"string","description":"Optional: restrict to this ZIM filename."}
    }}
    """#.data(using: .utf8)!

    private static let articleByTitleSchema: Data = #"""
    {"type":"object","required":["title"],"properties":{
        "title":{"type":"string","description":"Article title. Accepts either a bare title (\"HP Garage\") or the language-prefixed form returned by `near_places` in the `wikipedia` field (\"en:HP Garage\")."},
        "section":{"type":"string","default":"lead","description":"Section to return. Default 'lead' gives a one-paragraph summary suitable for rattling off several POIs in a row."},
        "zim":{"type":"string","description":"Optional: pin to a specific ZIM filename (otherwise we search every loaded Wikipedia ZIM)."}
    }}
    """#.data(using: .utf8)!

    private static let zimInfoSchema: Data = #"""
    {"type":"object","properties":{
        "zim":{"type":"string","description":"Optional: restrict to this streetzim filename. Omit for all."}
    }}
    """#.data(using: .utf8)!

    private static let mainPageSchema: Data = #"""
    {"type":"object","properties":{
        "zim":{"type":"string"}
    }}
    """#.data(using: .utf8)!

    private static let routeSchema: Data = #"""
    {"type":"object","required":["origin_lat","origin_lon","dest_lat","dest_lon"],"properties":{
        "origin_lat":{"type":"number"},
        "origin_lon":{"type":"number"},
        "dest_lat":{"type":"number"},
        "dest_lon":{"type":"number"},
        "zim":{"type":"string"}
    }}
    """#.data(using: .utf8)!

    private static let geocodeSchema: Data = #"""
    {"type":"object","required":["query"],"properties":{
        "query":{"type":"string"},
        "limit":{"type":"integer","default":5},
        "zim":{"type":"string"},
        "kinds":{"type":"array","items":{"type":"string"},"description":"Optional type filter: addr, place, poi, ..."}
    }}
    """#.data(using: .utf8)!

    private static let locateSchema: Data = #"""
    {"type":"object","required":["place"],"properties":{
        "place":{"type":"string","description":"Full name of the place to locate (e.g. \"Stanford Hospital\", \"Golden Gate Bridge\", \"1600 Amphitheatre Parkway\")."},
        "zim":{"type":"string"}
    }}
    """#.data(using: .utf8)!

    /// Shared description text for `near_places` / `near_named_place`.
    /// Documents the two-step protocol (summary call, then optional drill
    /// into a single bucket) so every MCP client sees the same contract
    /// regardless of which tool they reach for.
    private static let nearPlacesProtocolBlurb: String =
        "Find points of interest near a location. Returns a ranked `results` list "
        + "(top-N nearest), a `by_category` summary of every bucket within the radius, "
        + "a grand `total_in_radius`, and `results_shown` (= results.count). "
        + "PROTOCOL: call first with NO `kinds` filter to get the full breakdown; "
        + "to list items in one bucket, call again with `kinds=[\"<name>\"]` "
        + "using a value that appeared as `by_category[i].category`. "
        + "Do not pass `kinds=[]`."

    /// Build the JSON schema for `near_named_place`. Injects the live
    /// OSM category vocabulary from the loaded streetzim(s) into the
    /// `kinds` parameter so clients see the exact allowed slugs.
    private static func nearNamedPlaceSchema(vocabulary: [String]) -> Data {
        schemaJSON(
            required: ["place"],
            properties: [
                ("place", ["type": "string", "description": "Free-text place name."]),
                ("radius_km", ["type": "number", "default": 1.0,
                               "minimum": 0.05, "maximum": 100.0,
                               "description": "Search radius. 0.5 ≈ walking distance, 2–5 ≈ neighborhood."]),
                ("limit", ["type": "integer", "default": 25,
                           "minimum": 1, "maximum": 50]),
                ("kinds", kindsSchema(vocabulary: vocabulary)),
                ("zim", ["type": "string",
                         "description": "Specific streetzim filename, else try them all."]),
            ]
        )
    }

    /// An unperformed search must not read as "nothing nearby": on a map too
    /// large to scan every record, a query with no specific kind returns no
    /// rows without having looked. Ask for a kind instead.
    static func scanSkippedError(_ result: NearPlacesResult, kinds: [String]? = nil) -> [String: Any]? {
        guard result.scanSkipped, result.results.isEmpty else { return nil }
        if let kinds, !kinds.isEmpty {
            // A specific kind was looked for — chips, categories and a
            // bounded name search — but this map can't be scanned for it.
            // Say so; don't call it "none found", and don't steer the model
            // to a different category.
            return [
                "error": "I couldn't search this offline map for "
                    + kinds.joined(separator: ", ")
                    + ": the map is too large to scan in full and has no index for that kind of place.",
            ]
        }
        return [
            "error": "This offline map is too large to list every kind of place at "
                + "once. Ask for a specific kind of place — for example restaurants, "
                + "cafes, parks, museums or pharmacies.",
        ]
    }

    // MARK: - Argument coercion
    //
    // Tool arguments come from small models and several parsers: the Gemma 4
    // parser hands back native Swift `Int` for `radius_km:5` (and
    // `(5 as Any) as? Double` is nil), JSON decoders hand back NSNumber, and
    // models regularly quote numbers ("37.44") or send one string where the
    // schema says array (`"kinds":"pharmacy"`). Reading with a bare
    // `as? Double` / `as? [String]` silently dropped all of those to the
    // default — a 1 km search instead of 5, every POI instead of pharmacies.

    /// A finite number from Double / Int / NSNumber / numeric String.
    /// Booleans are not numbers, whether native Swift `Bool` (the Gemma 4
    /// parser) or a JSON boolean NSNumber (JSONSerialization), which
    /// `as? Double` would otherwise read as 1 or 0.
    static func doubleArg(_ value: Any?) -> Double? {
        guard let value, !isBoolean(value) else { return nil }
        if let d = value as? Double { return d.isFinite ? d : nil }
        if let i = value as? Int { return Double(i) }
        if let n = value as? NSNumber {
            let d = n.doubleValue
            return d.isFinite ? d : nil
        }
        if let s = value as? String,
           let d = Double(s.trimmingCharacters(in: .whitespacesAndNewlines)),
           d.isFinite {
            return d
        }
        return nil
    }

    /// An integer from any `doubleArg` shape, rounded; nil when out of range.
    static func intArg(_ value: Any?) -> Int? {
        guard let value, !isBoolean(value) else { return nil }
        if let i = value as? Int { return i }
        if let d = doubleArg(value), abs(d) < 9e15 { return Int(d.rounded()) }
        return nil
    }

    /// True for Swift `Bool` and for boolean NSNumbers. Booleans decoded by
    /// JSONSerialization (and `NSNumber(value: true)`) are the
    /// `__NSCFBoolean` class on both Darwin and swift-corelibs-foundation;
    /// numbers never are, including Int8 (whose objCType is also "c").
    static func isBoolean(_ value: Any) -> Bool {
        if type(of: value) == Bool.self { return true }
        guard let n = value as? NSNumber else { return false }
        return String(describing: type(of: n)).contains("Boolean")
    }

    /// One string, never split. For name lists whose entries may contain
    /// commas ("Washington, D.C."): an array is kept as-is, a single string
    /// becomes a one-element list.
    static func nameList(_ value: Any?) -> [String]? {
        if let s = stringArg(value) { return [s] }
        guard let array = value as? [Any] else { return nil }
        let cleaned = array.compactMap { stringArg($0) }
        return cleaned.isEmpty ? nil : cleaned
    }

    /// A list of non-empty strings from an array (non-strings dropped) or a
    /// single string (comma-separated). Nil when nothing usable remains.
    /// Use only for keyword lists — never for titles, which contain commas
    /// ("Washington, D.C.").
    static func stringList(_ value: Any?) -> [String]? {
        let items: [String]
        if let array = value as? [Any] {
            items = array.compactMap { $0 as? String }
        } else if let s = value as? String {
            items = s.split(separator: ",").map(String.init)
        } else {
            return nil
        }
        let cleaned = items
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        return cleaned.isEmpty ? nil : cleaned
    }

    /// A usable WGS84 coordinate pair, or nil when either half is missing,
    /// non-numeric, the `(0, 0)` placeholder models emit when they have no
    /// fix, or out of range. Callers treat nil as "not supplied" and fall
    /// back to a place name or the host GPS fix.
    static func coordPair(_ lat: Any?, _ lon: Any?) -> (lat: Double, lon: Double)? {
        guard let la = doubleArg(lat), let lo = doubleArg(lon),
              !(la == 0 && lo == 0), abs(la) <= 90, abs(lo) <= 180
        else { return nil }
        return (la, lo)
    }

    /// True when the caller supplied numbers that cannot be a coordinate
    /// (|lat| > 90 or |lon| > 180) — typically lat/lon swapped. Reported as
    /// an error instead of being guessed at or treated as "no coordinates".
    static func coordOutOfRange(_ lat: Any?, _ lon: Any?) -> Bool {
        guard let la = doubleArg(lat), let lo = doubleArg(lon) else { return false }
        return abs(la) > 90 || abs(lo) > 180
    }

    static func outOfRangeError(tool: String, latKey: String, lonKey: String, args: [String: Any]) -> [String: Any] {
        let la = doubleArg(args[latKey]).map { String($0) } ?? "?"
        let lo = doubleArg(args[lonKey]).map { String($0) } ?? "?"
        return [
            "error": "\(tool): (\(latKey)=\(la), \(lonKey)=\(lo)) is not a valid "
                + "coordinate — `\(latKey)` must be within -90…90 and `\(lonKey)` "
                + "within -180…180. Check whether they are swapped.",
        ]
    }

    /// The host's current GPS fix, when one is wired up and real.
    private func hostLocation() async -> (lat: Double, lon: Double)? {
        guard let provider = hostStateProvider,
              let loc = await provider().currentLocation
        else { return nil }
        return Self.coordPair(loc.lat, loc.lon)
    }

    /// Trimmed, non-empty string argument.
    static func stringArg(_ value: Any?) -> String? {
        guard let s = (value as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
              !s.isEmpty else { return nil }
        return s
    }

    /// Parse a `"lat,lon"` string (e.g. "37.44124,-122.15530") into coords,
    /// rejecting anything that isn't two in-range numbers. Lets `near_places`
    /// treat a coordinate string the model dropped into `place` as a center
    /// rather than geocoding it as a (non-existent) place name.
    static func parseLatLon(_ s: String) -> (lat: Double, lon: Double)? {
        let parts = s.split(separator: ",").map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        guard parts.count == 2,
              let la = Double(parts[0]), let lo = Double(parts[1]),
              abs(la) <= 90, abs(lo) <= 180
        else { return nil }
        return (la, lo)
    }

    private static func nearPlacesSchema(vocabulary: [String]) -> Data {
        // Post-cull: the model only sees one `near_places` declaration.
        // Passing `place` routes internally through the geocode path
        // (what was previously `near_named_place`); passing explicit
        // `lat`/`lon` skips geocode and goes straight to the coord
        // path. Either form is valid, hence no required fields here.
        schemaJSON(
            required: [],
            properties: [
                ("place", ["type": "string",
                           "description": "Free-text place name (\"Palo Alto\", \"downtown Portland\"). When set, the tool geocodes this and uses it as the center — use for \"what's around <place>\" / \"restaurants in San Francisco\". Omit to search around `lat`/`lon` (or, if those are omitted too, the user's current GPS from the system preamble)."]),
                ("lat", ["type": "number", "description": "Center latitude. Use with `lon` for explicit coords; omit when `place` is set or the user's current GPS is the implicit center."]),
                ("lon", ["type": "number", "description": "Center longitude (pair with `lat`)."]),
                ("radius_km", ["type": "number", "default": 1.0,
                               "minimum": 0.05, "maximum": 100.0,
                               "description": "Search radius in km. 0.5 ≈ walking distance, 2–5 ≈ neighborhood."]),
                ("limit", ["type": "integer", "default": 25,
                           "minimum": 1, "maximum": 50,
                           "description": "Max results, sorted nearest first."]),
                ("kinds", kindsSchema(vocabulary: vocabulary)),
                ("zim", ["type": "string",
                         "description": "Specific streetzim filename, else try them all."]),
                // `has_wiki` is intentionally NOT exposed to the model. It
                // filters to places with a Wikipedia/Wikidata tag — which
                // almost no everyday POI has (0 of the 56 cafés within 1 km of
                // a real test point), so a model that set `has_wiki:true` on
                // "nearest coffee shop" got zero results. The `nearby_stories`
                // composite still sets `hasWiki=true` in code for its
                // "interesting places" use; `near_places` defaults it false.
            ]
        )
    }

    private static func kindsSchema(vocabulary: [String]) -> [String: Any] {
        var items: [String: Any] = ["type": "string"]
        var desc = "OSM category name(s) to filter by. Omit the whole "
            + "`kinds` parameter for the full by_category breakdown; never "
            + "pass an empty array. When drilling in, use a name exactly as "
            + "it appeared in a prior `by_category[i].category`."
        if !vocabulary.isEmpty {
            items["enum"] = vocabulary
            desc += " Known top-level OSM categories in the loaded "
                + "streetzim(s): " + vocabulary.joined(separator: ", ")
                + ". Finer-grained subtypes from a prior response's "
                + "`by_category` are also valid (e.g. cafe, bar, restaurant)."
        }
        return [
            "type": "array",
            "items": items,
            "description": desc,
        ]
    }

    private static func schemaJSON(required: [String], properties: [(String, [String: Any])]) -> Data {
        var props: [String: Any] = [:]
        for (k, v) in properties { props[k] = v }
        let root: [String: Any] = [
            "type": "object",
            "required": required,
            "properties": props,
        ]
        return (try? JSONSerialization.data(withJSONObject: root, options: [.sortedKeys])) ?? Data()
    }

    private static let routeFromPlacesSchema: Data = #"""
    {"type":"object","required":["origin","destination"],"properties":{
        "origin":{"type":"string"},
        "destination":{"type":"string"},
        "zim":{"type":"string"}
    }}
    """#.data(using: .utf8)!

    private static let showMapSchema: Data = #"""
    {"type":"object","required":["place"],"properties":{
        "place":{"type":"string","description":"Free-text place name to center the map on."},
        "zim":{"type":"string","description":"Optional streetzim filename to geocode against."}
    }}
    """#.data(using: .utf8)!

    private static let articleOverviewSchema: Data = #"""
    {"type":"object","required":["title"],"properties":{
        "title":{"type":"string","description":"Article title. Accepts bare title or the OSM language-prefixed form (\"en:HP Garage\")."},
        "max_sections":{"type":"integer","default":5,"minimum":1,"maximum":10,"description":"Max sections to return (always includes lead)."},
        "zim":{"type":"string","description":"Optional: pin to a specific Wikipedia ZIM filename."}
    }}
    """#.data(using: .utf8)!

    private static let compareArticlesSchema: Data = #"""
    {"type":"object","required":["titles"],"properties":{
        "titles":{"type":"array","items":{"type":"string"},"minItems":2,"maxItems":4,"description":"2–4 article titles to compare side-by-side."},
        "section":{"type":"string","description":"Optional: align on this named section from each article. Omit for each article's lead + top sections."},
        "zim":{"type":"string","description":"Optional: pin to a specific Wikipedia ZIM filename."}
    }}
    """#.data(using: .utf8)!

    private static let articleRelationshipSchema: Data = #"""
    {"type":"object","required":["a","b"],"properties":{
        "a":{"type":"string","description":"First entity name (country, organization, person, …)."},
        "b":{"type":"string","description":"Second entity name."},
        "zim":{"type":"string","description":"Optional: pin to a specific Wikipedia ZIM filename."}
    }}
    """#.data(using: .utf8)!

    private static let narrateArticleSchema: Data = #"""
    {"type":"object","required":["title"],"properties":{
        "title":{"type":"string","description":"Article title. Accepts bare title or the OSM language-prefixed form (\"en:HP Garage\")."},
        "section_index":{"type":"integer","description":"Optional: narrate one chunk starting at this document-order section (~700 chars, ends on a section boundary). Omit to narrate the whole article. Used by the host for \"continue\" / \"keep reading\" paging — section indices match article_overview's available_sections."},
        "zim":{"type":"string","description":"Optional: pin to a specific Wikipedia ZIM filename."}
    }}
    """#.data(using: .utf8)!

    private static let distanceToSchema: Data = #"""
    {"type":"object","properties":{
        "place":{"type":"string","description":"Free-text target place name — geocoded against the loaded streetzim."},
        "lat":{"type":"number","description":"Explicit target latitude (alternative to `place`)."},
        "lon":{"type":"number","description":"Explicit target longitude."},
        "from_lat":{"type":"number","description":"Optional origin latitude; defaults to the user's GPS fix."},
        "from_lon":{"type":"number","description":"Optional origin longitude."},
        "zim":{"type":"string","description":"Optional streetzim filename to geocode against."}
    }}
    """#.data(using: .utf8)!

    private static let whatIsHereSchema: Data = #"""
    {"type":"object","properties":{
        "lat":{"type":"number","description":"Optional: latitude. Omit to use the host's current GPS fix."},
        "lon":{"type":"number","description":"Optional: longitude. Omit to use the host's current GPS fix."},
        "zim":{"type":"string","description":"Optional: restrict to a specific streetzim filename."}
    }}
    """#.data(using: .utf8)!

    private static func nearbyStoriesSchema(vocabulary: [String]) -> Data {
        // Post-cull: merged `nearby_stories_at_place` in. Pass `place`
        // for a named location; omit it to anchor on the user's GPS
        // (implicit) or explicit `lat`/`lon`.
        schemaJSON(
            required: [],
            properties: [
                ("place", ["type": "string",
                           "description": "Free-text place name — geocoded internally. Use for \"interesting stories from <place>\" / \"history of downtown Portland\". Omit to anchor on the user's GPS / explicit coords."]),
                ("lat", ["type": "number",
                         "description": "Center latitude. Use with `lon` for explicit coords; omit when `place` is set or the user's current GPS is the implicit center."]),
                ("lon", ["type": "number",
                         "description": "Center longitude."]),
                ("radius_km", ["type": "number", "default": 2.0,
                               "description": "Search radius. 1 ≈ walking, 2–5 ≈ neighborhood, 10 ≈ whole city."]),
                ("max_stories", ["type": "integer", "default": 4, "minimum": 1, "maximum": 10,
                                 "description": "How many story excerpts to return."]),
                ("kinds", kindsSchema(vocabulary: vocabulary)),
                ("zim", ["type": "string",
                         "description": "Optional streetzim filename."]),
            ]
        )
    }

    private static func nearbyStoriesAtPlaceSchema(vocabulary: [String]) -> Data {
        schemaJSON(
            required: ["place"],
            properties: [
                ("place", ["type": "string",
                           "description": "Free-text place name — geocoded internally."]),
                ("radius_km", ["type": "number", "default": 2.0,
                               "description": "Search radius around the resolved place."]),
                ("max_stories", ["type": "integer", "default": 4, "minimum": 1, "maximum": 10]),
                ("kinds", kindsSchema(vocabulary: vocabulary)),
                ("zim", ["type": "string",
                         "description": "Optional streetzim filename."]),
            ]
        )
    }
}
