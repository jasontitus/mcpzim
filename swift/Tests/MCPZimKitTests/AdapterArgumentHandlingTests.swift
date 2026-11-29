// SPDX-License-Identifier: MIT
//
// How MCPToolAdapter reads the tool arguments small models actually send:
// native Ints where the schema says number (the Gemma 4 parser), quoted
// numbers, a single string where the schema says array, the (0, 0)
// placeholder, swapped coordinates, empty required strings, and an empty
// or wrongly-cased `zim`. Each case used to fall silently to a default —
// a 1 km search instead of 5, every POI instead of pharmacies, a route
// from Null Island — and the user saw a confident wrong answer.

import Foundation
import XCTest
@testable import MCPZimKit

/// Records what the adapter asked the service for and answers from simple
/// canned values, so tests can assert on the *interpreted* arguments.
actor RecordingZimService: ZimService {
    struct NearCall { let lat: Double; let lon: Double; let radiusKm: Double; let limit: Int; let kinds: [String]?; let hasWiki: Bool }
    struct GeocodeCall { let query: String; let limit: Int; let kinds: [String]? }

    private(set) var nearCalls: [NearCall] = []
    private(set) var namedCalls: [(place: String, radiusKm: Double, kinds: [String]?)] = []
    private(set) var geocodeCalls: [GeocodeCall] = []
    private(set) var searchQueries: [String] = []
    private(set) var routeRequests: [RouteRequest] = []
    private(set) var titleLookups: [(title: String, section: String?, zim: String?)] = []

    var zimNames: [String] = []
    var places: [Place] = []
    var nearResult = NearPlacesResult(totalInRadius: 0, breakdown: [:], results: [])
    var sections: [ArticleSection] = [ArticleSection(title: "", level: 0, text: "Lead text.")]

    init(zimNames: [String] = [], places: [Place] = [],
         nearResult: NearPlacesResult? = nil) {
        self.zimNames = zimNames
        self.places = places
        if let nearResult { self.nearResult = nearResult }
    }

    func inventory() async throws -> InventoryResult {
        InventoryResult(zims: zimNames.map {
            InventoryEntry(name: $0, kind: .wikipedia, metadata: ZimMetadata(), hasRoutingData: false)
        }, capabilities: [])
    }
    func search(query: String, limit: Int, kind: ZimKind?) async throws -> [SearchHitResult] {
        searchQueries.append(query); return []
    }
    func article(path: String, zim: String?) async throws -> ArticleResult {
        throw ZimServiceError.notFound(path)
    }
    func articleSections(path: String, zim: String?) async throws -> (zim: String, title: String, sections: [ArticleSection]) {
        ("wiki.zim", "Lithuania", sections)
    }
    func articleSection(path: String, section: String, zim: String?) async throws -> (zim: String, title: String, section: ArticleSection) {
        guard let hit = ArticleSections.find(section, in: sections) else {
            throw ZimServiceError.notFound("section \"\(section)\" in \(path)")
        }
        return ("wiki.zim", "Lithuania", hit)
    }
    func articleByTitle(title: String, zim: String?, section: String?) async throws -> (zim: String, path: String, title: String, section: ArticleSection) {
        titleLookups.append((title, section, zim))
        return ("wiki.zim", "A/\(title)", title, sections[0])
    }
    func mainPage(zim: String?) async throws -> [ArticleResult] { [] }
    func planDrivingRoute(_ req: RouteRequest) async throws -> Route {
        routeRequests.append(req)
        throw ZimServiceError.noRoute
    }
    func geocode(query: String, limit: Int, zim: String?, kinds: [String]?) async throws -> [Place] {
        geocodeCalls.append(GeocodeCall(query: query, limit: limit, kinds: kinds))
        return Array(places.prefix(max(0, limit)))
    }
    func nearPlaces(lat: Double, lon: Double, radiusKm: Double, limit: Int, kinds: [String]?, zim: String?, hasWiki: Bool) async throws -> NearPlacesResult {
        nearCalls.append(NearCall(lat: lat, lon: lon, radiusKm: radiusKm, limit: limit, kinds: kinds, hasWiki: hasWiki))
        return nearResult
    }
    func nearNamedPlace(place: String, radiusKm: Double, limit: Int, kinds: [String]?, zim: String?) async throws -> (resolved: Place, result: NearPlacesResult) {
        namedCalls.append((place, radiusKm, kinds))
        return (Place(name: place, kind: "place", lat: 37.44, lon: -122.16), nearResult)
    }
    func zimInfo(zim: String?) async throws -> [[String: Any]] { [] }
    func routeFromPlaces(origin: String, destination: String, zim: String?) async throws -> (resolved: (origin: Place, destination: Place), route: Route, zimUsed: String?) {
        throw ZimServiceError.noMatch(origin)
    }
}

final class AdapterArgumentHandlingTests: XCTestCase {

    private let cafe = Place(name: "Blue Bottle", kind: "poi", lat: 37.441, lon: -122.155, subtype: "cafe")

    private func oneCafe() -> NearPlacesResult {
        NearPlacesResult(totalInRadius: 1, breakdown: ["cafe": 1], results: [(cafe, 120)])
    }

    private func adapter(_ svc: RecordingZimService, gps: (Double, Double)? = nil) async -> MCPToolAdapter {
        let provider: HostStateProvider? = gps.map { fix in
            { HostStateSnapshot(activeRoute: nil, currentLocation: LocationSnapshot(lat: fix.0, lon: fix.1)) }
        }
        return await MCPToolAdapter(service: svc, hasStreetzim: true, hostStateProvider: provider)
    }

    // MARK: - Coercion helpers

    func testDoubleArgAcceptsEveryNumericShape() {
        XCTAssertEqual(MCPToolAdapter.doubleArg(5), 5)                 // native Int (Gemma 4 parser)
        XCTAssertEqual(MCPToolAdapter.doubleArg(2.5), 2.5)
        XCTAssertEqual(MCPToolAdapter.doubleArg(NSNumber(value: 3)), 3)
        XCTAssertEqual(MCPToolAdapter.doubleArg(" 37.44 "), 37.44)    // quoted number
        XCTAssertNil(MCPToolAdapter.doubleArg("five"))
        XCTAssertNil(MCPToolAdapter.doubleArg(Double.nan))
        XCTAssertNil(MCPToolAdapter.doubleArg(Double.infinity))
        XCTAssertNil(MCPToolAdapter.doubleArg(true), "a Bool is not a number")
        XCTAssertNil(MCPToolAdapter.doubleArg(nil))
    }

    func testIntArgRoundsAndRejectsOutOfRange() {
        XCTAssertEqual(MCPToolAdapter.intArg(7), 7)
        XCTAssertEqual(MCPToolAdapter.intArg(6.6), 7)
        XCTAssertEqual(MCPToolAdapter.intArg("12"), 12)
        XCTAssertEqual(MCPToolAdapter.intArg(NSNumber(value: 4)), 4)
        XCTAssertNil(MCPToolAdapter.intArg(1e300), "must not trap converting a huge double")
        XCTAssertNil(MCPToolAdapter.intArg(false))
    }

    func testStringListAcceptsArrayOrString() {
        XCTAssertEqual(MCPToolAdapter.stringList(["pharmacy"]), ["pharmacy"])
        XCTAssertEqual(MCPToolAdapter.stringList("pharmacy"), ["pharmacy"])
        XCTAssertEqual(MCPToolAdapter.stringList("cafe, bakery"), ["cafe", "bakery"])
        XCTAssertEqual(MCPToolAdapter.stringList(["cafe", 3, ""] as [Any]), ["cafe"])
        XCTAssertNil(MCPToolAdapter.stringList([] as [String]))
        XCTAssertNil(MCPToolAdapter.stringList(""))
        XCTAssertNil(MCPToolAdapter.stringList(5))
    }

    func testCoordPairTreatsPlaceholderAndOutOfRangeAsAbsent() {
        XCTAssertNil(MCPToolAdapter.coordPair(0, 0))
        XCTAssertNil(MCPToolAdapter.coordPair(-122.15, 37.44))
        XCTAssertNil(MCPToolAdapter.coordPair(37.44, nil))
        XCTAssertEqual(MCPToolAdapter.coordPair("37.44", -122.15)?.lat, 37.44)
        XCTAssertTrue(MCPToolAdapter.coordOutOfRange(-122.15, 37.44))
        XCTAssertFalse(MCPToolAdapter.coordOutOfRange(37.44, -122.15))
        XCTAssertFalse(MCPToolAdapter.coordOutOfRange(nil, nil))
    }

    // MARK: - near_places

    func testIntegerRadiusAndStringKindsAreHonoured() async throws {
        // Gemma 4 emits `radius_km:5` (native Int) and some models send
        // `"kinds":"pharmacy"`. Both used to be dropped: a 1 km search
        // over every kind of POI.
        let svc = RecordingZimService(nearResult: oneCafe())
        let a = await adapter(svc)
        _ = try await a.dispatch(tool: "near_places", args: [
            "lat": 37.44, "lon": -122.15, "radius_km": 5, "kinds": "pharmacy", "limit": "3",
        ])
        let recorded_call = await svc.nearCalls
        let call = try XCTUnwrap(recorded_call.first)
        XCTAssertEqual(call.radiusKm, 5)
        XCTAssertEqual(call.kinds, ["pharmacy"])
        XCTAssertEqual(call.limit, 3)
    }

    func testQuotedCoordinatesAreUsed() async throws {
        let svc = RecordingZimService(nearResult: oneCafe())
        let a = await adapter(svc)
        let r = try await a.dispatch(tool: "near_places", args: [
            "lat": "37.44", "lon": "-122.15", "kinds": ["cafe"],
        ])
        XCTAssertNil(r["error"], "\(r)")
        let recorded_call = await svc.nearCalls
        let call = try XCTUnwrap(recorded_call.first)
        XCTAssertEqual(call.lat, 37.44)
        XCTAssertEqual(call.lon, -122.15)
    }

    func testZeroZeroPlaceholderDoesNotBeatAPlaceName() async throws {
        let svc = RecordingZimService(nearResult: oneCafe())
        let a = await adapter(svc)
        let r = try await a.dispatch(tool: "near_places", args: [
            "place": "Palo Alto", "lat": 0, "lon": 0, "kinds": ["cafe"],
        ])
        XCTAssertNil(r["error"], "a place given alongside (0,0) must be used: \(r)")
        let named = await svc.namedCalls
        XCTAssertEqual(named.first?.place, "Palo Alto")
    }

    func testNoCenterFallsBackToHostGPS() async throws {
        // The schema says "omit `place` to search around the user".
        let svc = RecordingZimService(nearResult: oneCafe())
        let a = await adapter(svc, gps: (37.45, -122.16))
        let r = try await a.dispatch(tool: "near_places", args: ["limit": 5])
        XCTAssertNil(r["error"], "\(r)")
        let recorded_call = await svc.nearCalls
        let call = try XCTUnwrap(recorded_call.first)
        XCTAssertEqual(call.lat, 37.45)
        XCTAssertEqual(call.lon, -122.16)
    }

    func testNoCenterAndNoGPSStillExplains() async throws {
        let svc = RecordingZimService()
        let a = await adapter(svc)
        let r = try await a.dispatch(tool: "near_places", args: ["kinds": ["cafe"]])
        XCTAssertNotNil(r["error"] as? String)
        let calls = await svc.nearCalls
        XCTAssertTrue(calls.isEmpty)
    }

    func testSwappedCoordinatesAreRejectedNotSearched() async throws {
        let svc = RecordingZimService()
        let a = await adapter(svc, gps: (37.45, -122.16))
        let r = try await a.dispatch(tool: "near_places", args: [
            "lat": -122.15, "lon": 37.44, "kinds": ["cafe"],
        ])
        let err = try XCTUnwrap(r["error"] as? String)
        XCTAssertTrue(err.contains("swapped"), err)
        let calls = await svc.nearCalls
        XCTAssertTrue(calls.isEmpty, "must not silently search at GPS instead")
    }

    func testUnperformedLargeMapScanIsNotReportedAsZero() async throws {
        let skipped = NearPlacesResult(totalInRadius: 0, breakdown: [:], results: [], scanSkipped: true)
        let svc = RecordingZimService(nearResult: skipped)
        let a = await adapter(svc)
        let r = try await a.dispatch(tool: "near_places", args: ["lat": 37.44, "lon": -122.15])
        let err = try XCTUnwrap(r["error"] as? String, "\(r)")
        XCTAssertTrue(err.contains("specific kind"), err)
    }

    func testSkippedScanWithHitsIsReturnedNormally() async throws {
        let partial = NearPlacesResult(totalInRadius: 1, breakdown: ["cafe": 1],
                                       results: [(cafe, 120)], scanSkipped: true)
        let svc = RecordingZimService(nearResult: partial)
        let a = await adapter(svc)
        let r = try await a.dispatch(tool: "near_places", args: ["lat": 37.44, "lon": -122.15])
        XCTAssertNil(r["error"])
        XCTAssertEqual((r["results"] as? [[String: Any]])?.count, 1)
    }

    // MARK: - nearby_stories

    func testNearbyStoriesUsesGPSAndClampsRadius() async throws {
        let svc = RecordingZimService()
        let a = await adapter(svc, gps: (37.45, -122.16))
        let r = try await a.dispatch(tool: "nearby_stories", args: ["radius_km": 50_000])
        XCTAssertNil(r["error"] as? String, "\(r)")
        let recorded_call = await svc.nearCalls
        let call = try XCTUnwrap(recorded_call.first)
        XCTAssertEqual(call.lat, 37.45)
        XCTAssertEqual(call.radiusKm, 100, "radius must be clamped like near_places")
    }

    func testNearbyStoriesErrorNamesARealTool() async throws {
        let svc = RecordingZimService()
        let a = await adapter(svc)
        let r = try await a.dispatch(tool: "nearby_stories", args: [:])
        let err = try XCTUnwrap(r["error"] as? String)
        XCTAssertFalse(err.contains("nearby_stories_at_place"),
                       "must not steer the model to an unregistered tool: \(err)")
    }

    func testNearbyStoriesRetriesStoryKindsWhenGenericScanSkipped() async throws {
        let skipped = NearPlacesResult(totalInRadius: 0, breakdown: [:], results: [], scanSkipped: true)
        let svc = RecordingZimService(nearResult: skipped)
        let a = await adapter(svc)
        _ = try await a.dispatch(tool: "nearby_stories", args: ["lat": 37.44, "lon": -122.15])
        let calls = await svc.nearCalls
        XCTAssertGreaterThanOrEqual(calls.count, 2)
        XCTAssertNil(calls[0].kinds)
        XCTAssertEqual(calls[1].hasWiki, true)
        XCTAssertTrue(calls[1].kinds?.contains("museum") == true, "\(calls[1].kinds ?? [])")
    }

    // MARK: - what_is_here / distance_to

    func testWhatIsHerePlaceholderFallsBackToGPS() async throws {
        let svc = RecordingZimService()
        let a = await adapter(svc, gps: (37.45, -122.16))
        _ = try await a.dispatch(tool: "what_is_here", args: ["lat": 0, "lon": 0])
        let recorded_call = await svc.nearCalls
        let call = try XCTUnwrap(recorded_call.first)
        XCTAssertEqual(call.lat, 37.45)
    }

    func testDistanceToPlaceholderTargetGeocodesThePlace() async throws {
        // Null Island must not be measured and labelled "Golden Gate Bridge".
        let bridge = Place(name: "Golden Gate Bridge", kind: "poi", lat: 37.8199, lon: -122.4783)
        let svc = RecordingZimService(places: [bridge])
        let a = await adapter(svc, gps: (37.77, -122.42))
        let r = try await a.dispatch(tool: "distance_to", args: [
            "place": "Golden Gate Bridge", "lat": 0, "lon": 0,
        ])
        let meters = try XCTUnwrap(r["distance_m"] as? Int, "\(r)")
        XCTAssertLessThan(meters, 20_000)
        let geocodes = await svc.geocodeCalls
        XCTAssertEqual(geocodes.first?.query, "Golden Gate Bridge")
    }

    func testDistanceToPlaceholderOriginFallsBackToGPS() async throws {
        let bridge = Place(name: "Golden Gate Bridge", kind: "poi", lat: 37.8199, lon: -122.4783)
        let svc = RecordingZimService(places: [bridge])
        let a = await adapter(svc, gps: (37.77, -122.42))
        let r = try await a.dispatch(tool: "distance_to", args: [
            "place": "Golden Gate Bridge", "from_lat": 0, "from_lon": 0,
        ])
        XCTAssertNil(r["error"], "\(r)")
        XCTAssertLessThan(try XCTUnwrap(r["distance_m"] as? Int), 20_000)
    }

    // MARK: - plan_driving_route / geocode / required strings

    func testPlanDrivingRouteWithMissingCoordinateIsAnErrorNotNullIsland() async throws {
        let svc = RecordingZimService()
        let a = await adapter(svc)
        let r = try await a.dispatch(tool: "plan_driving_route", args: [
            "origin_lat": 37.44, "origin_lon": -122.15, "dest_lat": 37.8,
        ])
        XCTAssertNotNil(r["error"] as? String)
        let requests = await svc.routeRequests
        XCTAssertTrue(requests.isEmpty)
    }

    func testPlanDrivingRouteAcceptsIntegerAndStringCoordinates() async throws {
        let svc = RecordingZimService()
        let a = await adapter(svc)
        do {
            _ = try await a.dispatch(tool: "plan_driving_route", args: [
                "origin_lat": 37, "origin_lon": "-122.15", "dest_lat": 38, "dest_lon": -122,
            ])
        } catch ZimServiceError.noRoute {}
        let recorded_req = await svc.routeRequests
        let req = try XCTUnwrap(recorded_req.first)
        XCTAssertEqual(req.originLat, 37)
        XCTAssertEqual(req.originLon, -122.15)
        XCTAssertEqual(req.destLon, -122)
    }

    func testGeocodeLimitIsClamped() async throws {
        let svc = RecordingZimService(places: [cafe])
        let a = await adapter(svc)
        _ = try await a.dispatch(tool: "geocode", args: ["query": "blue", "limit": -1])
        _ = try await a.dispatch(tool: "geocode", args: ["query": "blue", "limit": Int.max])
        let calls = await svc.geocodeCalls
        XCTAssertEqual(calls.map(\.limit), [1, 50])
    }

    func testEmptyRequiredStringsReturnActionableErrors() async throws {
        let svc = RecordingZimService()
        let a = await adapter(svc)
        let search = try await a.dispatch(tool: "search", args: ["q": "aspirin"])
        XCTAssertTrue((search["error"] as? String)?.contains("`query`") == true, "\(search)")
        let searched = await svc.searchQueries
        XCTAssertTrue(searched.isEmpty, "must not search for the empty string")

        let route = try await a.dispatch(tool: "route_from_places", args: ["destination": "SFO"])
        XCTAssertTrue((route["error"] as? String)?.contains("`origin`") == true, "\(route)")

        let locate = try await a.dispatch(tool: "locate", args: [:])
        XCTAssertTrue((locate["error"] as? String)?.contains("`place`") == true, "\(locate)")
    }

    // MARK: - get_article_section

    func testGetArticleSectionAcceptsTitleAlone() async throws {
        // The description says "Pass `title` OR `path`"; a title-only
        // call used to look up path "" and fail.
        let svc = RecordingZimService()
        let a = await adapter(svc)
        let r = try await a.dispatch(tool: "get_article_section", args: ["title": "Lithuania"])
        XCTAssertNil(r["error"], "\(r)")
        XCTAssertEqual(r["text"] as? String, "Lead text.")
        let lookups = await svc.titleLookups
        XCTAssertEqual(lookups.first?.title, "Lithuania")
        XCTAssertEqual(lookups.first?.section, "lead")
    }

    func testGetArticleSectionMissListsAvailableSections() async throws {
        let svc = RecordingZimService()
        await svc.setSections([
            ArticleSection(title: "", level: 0, text: "Lead."),
            ArticleSection(title: "History", level: 2, text: "Old."),
            ArticleSection(title: "Geography", level: 2, text: "Flat."),
        ])
        let a = await adapter(svc)
        let r = try await a.dispatch(tool: "get_article_section", args: [
            "path": "A/Lithuania", "section": "Cuisine",
        ])
        XCTAssertNotNil(r["error"] as? String)
        XCTAssertEqual(r["available_sections"] as? [String], ["lead", "History", "Geography"])
    }

    func testGetArticleSectionWithNeitherTitleNorPathExplains() async throws {
        let svc = RecordingZimService()
        let a = await adapter(svc)
        let r = try await a.dispatch(tool: "get_article_section", args: ["section": "History"])
        XCTAssertTrue((r["error"] as? String)?.contains("`title`") == true, "\(r)")
    }

    // MARK: - zim argument

    func testEmptyZimArgumentIsDroppedBeforeTheService() async throws {
        // `zim: ""` reached the service's exact-name compare and reported a
        // false "no article titled …".
        let svc = RecordingZimService(zimNames: ["wiki.zim"])
        let a = await adapter(svc)
        _ = try await a.dispatch(tool: "get_article_by_title", args: ["title": "Lithuania", "zim": ""])
        let lookups = await svc.titleLookups
        XCTAssertEqual(lookups.count, 1)
        XCTAssertNil(lookups.first?.zim)
    }

    func testWronglyCasedZimIsCanonicalisedBeforeTheService() async throws {
        let svc = RecordingZimService(zimNames: ["wiki.zim"])
        let a = await adapter(svc)
        _ = try await a.dispatch(tool: "get_article_by_title", args: ["title": "Lithuania", "zim": "WIKI.ZIM"])
        let lookups = await svc.titleLookups
        XCTAssertEqual(lookups.first?.zim, "wiki.zim")
    }

    // MARK: - Deterministic renderers (the host discards model prose)

    func testDistanceToReply() {
        let reply = IntentRouter.synthesizeDistanceToReply(fullResult: [
            "target": "Stanford University", "distance_m": 3200, "direction": "north-west",
            "walk_minutes_estimate": 50,
        ])
        XCTAssertEqual(reply,
            "Stanford University is about 3.2 km north-west of you in a straight line — roughly 50 min on foot.")
        XCTAssertEqual(
            IntentRouter.synthesizeDistanceToReply(fullResult: ["target": "Cafe", "distance_m": 450.0]),
            "Cafe is about 450 m from you in a straight line.")
        XCTAssertEqual(IntentRouter.synthesizeDistanceToReply(fullResult: ["error": "No fix."]), "No fix.")
    }

    func testRouteStatusReply() {
        let reply = IntentRouter.synthesizeRouteStatusReply(fullResult: [
            "destination_name": "SFO", "remaining_km": 12.34, "remaining_minutes": 75.0,
            "progress_pct": 40, "next_step": "US-101 for 10 km",
        ])
        XCTAssertEqual(reply, "About 12.3 km and 1 h 15 min to SFO (40% of the way). Next: US-101 for 10 km.")
        let noFix = IntentRouter.synthesizeRouteStatusReply(fullResult: [
            "destination_name": "100% Club", "total_km": 5.0, "total_minutes": 9.0, "progress_pct": 0,
        ])
        XCTAssertTrue(noFix.hasPrefix("The route to 100% Club is 5.0 km, about 9 min."), noFix)
        XCTAssertEqual(IntentRouter.synthesizeRouteStatusReply(fullResult: ["error": "No route."]), "No route.")
    }

    // MARK: - compare_articles relations payload

    func testRelationsArticleIsVisibleToTheAnswerBoundary() {
        let payload: [String: Any] = [
            "strategy": "dedicated_relations_article",
            "resolved_title": "North Korea–South Korea relations",
            "zim": "wiki.zim",
            "sections": [["title": "lead", "text": "The two Koreas have been divided since 1945."]],
        ]
        let passages = SourceBoundAnswer.passages(toolName: "compare_articles", result: payload)
        XCTAssertEqual(passages.count, 1)
        XCTAssertEqual(passages.first?.article, "North Korea–South Korea relations")
    }

    // MARK: - Adversarial-review follow-ups

    func testJSONBooleansAreNotNumbers() throws {
        // JSONSerialization booleans are NSNumbers that `as? Double` reads
        // as 1 — `limit: true` became 1 and `lat: true, lon: true` (1, 1).
        let decoded = try JSONSerialization.jsonObject(
            with: Data(#"{"t":true,"f":false,"one":1,"zero":0}"#.utf8)) as! [String: Any]
        XCTAssertNil(MCPToolAdapter.doubleArg(decoded["t"]))
        XCTAssertNil(MCPToolAdapter.doubleArg(decoded["f"]))
        XCTAssertNil(MCPToolAdapter.intArg(decoded["t"]))
        XCTAssertNil(MCPToolAdapter.doubleArg(NSNumber(value: true)))
        XCTAssertEqual(MCPToolAdapter.doubleArg(decoded["one"]), 1)
        XCTAssertEqual(MCPToolAdapter.doubleArg(decoded["zero"]), 0)
        XCTAssertEqual(MCPToolAdapter.intArg(NSNumber(value: Int8(1))), 1)
    }

    func testExcludedNamesAreNeverCommaSplit() {
        XCTAssertEqual(MCPToolAdapter.nameList("Washington, D.C."), ["Washington, D.C."])
        XCTAssertEqual(MCPToolAdapter.nameList(["Washington, D.C.", " ", 3]), ["Washington, D.C."])
        XCTAssertNil(MCPToolAdapter.nameList("  "))
    }

    func testRouteFromPlacesPrefersExplicitFromOverInjectedOrigin() async throws {
        // Hosts inject `origin` (the GPS fix) when it is absent; a model that
        // wrote `from: "Palo Alto"` must still route from Palo Alto.
        let svc = RecordingZimService()
        let a = await adapter(svc)
        do {
            _ = try await a.dispatch(tool: "route_from_places", args: [
                "from": "Palo Alto", "to": "San Francisco", "origin": "37.77000,-122.41000",
            ])
            XCTFail("the recording service always throws")
        } catch ZimServiceError.noMatch(let origin) {
            XCTAssertEqual(origin, "Palo Alto")
        }
    }

    func testGetArticleSectionTitleRouteReportsAMissingSection() async throws {
        // The title lookup falls back to the lead, which silently answered a
        // named section with the introduction.
        let svc = RecordingZimService()
        await svc.setSections([
            ArticleSection(title: "", level: 0, text: "Lead."),
            ArticleSection(title: "History", level: 2, text: "Old."),
        ])
        let a = await adapter(svc)
        let miss = try await a.dispatch(tool: "get_article_section", args: [
            "title": " Lithuania ", "section": "Cuisine",
        ])
        XCTAssertNotNil(miss["error"] as? String)
        XCTAssertEqual(miss["available_sections"] as? [String], ["lead", "History"])
        let lookups = await svc.titleLookups
        XCTAssertEqual(lookups.last?.title, "Lithuania")
        let lead = try await a.dispatch(tool: "get_article_section", args: [
            "title": "Lithuania", "section": "intro",
        ])
        XCTAssertEqual(lead["text"] as? String, "Lead.")
    }

    func testDistanceReplyRoundsSensiblyAndSkipsAbsurdWalks() {
        XCTAssertEqual(
            IntentRouter.synthesizeDistanceToReply(fullResult: ["target": "Gate", "distance_m": 999.6]),
            "Gate is about 1.0 km from you in a straight line.")
        XCTAssertEqual(
            IntentRouter.synthesizeDistanceToReply(fullResult: ["target": "Shop", "distance_m": 437.0]),
            "Shop is about 440 m from you in a straight line.")
        XCTAssertEqual(
            IntentRouter.synthesizeDistanceToReply(fullResult: [
                "target": "Tokyo", "distance_m": 8_950_000.0, "walk_minutes_estimate": 139_632.0,
            ]),
            "Tokyo is about 8950 km from you in a straight line.")
        // Absurd minutes must not trap.
        _ = IntentRouter.synthesizeRouteStatusReply(fullResult: [
            "remaining_km": 1.0, "remaining_minutes": 1e300,
        ])
    }
}

extension RecordingZimService {
    func setSections(_ s: [ArticleSection]) { sections = s }
}
