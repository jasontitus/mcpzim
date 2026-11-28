// SPDX-License-Identifier: MIT
//
// Exercises the real `ZimService.nearPlaces` category-index fast path
// against the THREE index layers a streetzim can ship, using an in-memory
// `ZimReader` that serves hand-built JSON in the exact on-disk shapes:
//
//   1. New `--no-llm-bundle` ZIMs — `category-index/chip-{id}.json` (the
//      web Find-page data) + light `categories` (place/park/…). NO poi blob.
//   2. Legacy ZIMs — `category-index/{poi,place,…}.json` bundle, no chips.
//   3. search-data prefix chunks — the web search box's own data, used as
//      the fallback for generic queries and kinds with no chip.
//
// This is the regression net for the streetzim-alignment change: mcpzim
// must read the same data the web viewer reads and must NOT depend on the
// `poi`/`addr`/`street` LLM bundle that streetzim now omits by default.

import Foundation
import XCTest

@testable import MCPZimKit

final class NearPlacesChipIndexTests: XCTestCase {

    // MARK: - In-memory streetzim reader

    /// Minimal `ZimReader` backed by a path→JSON map. Reports as a
    /// streetzim with routing data so `ZimService.streetzimReaders`
    /// includes it; only `read(path:)` is meaningful here.
    private final class MapReader: ZimReader, @unchecked Sendable {
        let store: [String: Data]
        init(_ json: [String: String]) {
            store = json.reduce(into: [:]) { $0[$1.key] = Data($1.value.utf8) }
        }
        var metadata: ZimMetadata { ZimMetadata(name: "osm-test") }
        var kind: ZimKind { .streetzim }
        var hasFullTextIndex: Bool { false }
        var hasTitleIndex: Bool { false }
        var hasRoutingData: Bool { true }
        func read(path: String) throws -> ZimEntry? {
            guard let data = store[path] else { return nil }
            return ZimEntry(path: path, title: path, mimetype: "application/json", content: data)
        }
        func readMainPage() throws -> ZimEntry? { nil }
    }

    private func service(_ json: [String: String]) -> DefaultZimService {
        DefaultZimService(readers: [(name: "osm-test", reader: MapReader(json))])
    }

    // Palo Alto-ish center; "near" fixtures sit ~200 m away, "far"
    // fixtures sit >100 km away (excluded by a 5 km radius).
    private let lat = 37.441
    private let lon = -122.155

    // MARK: - Layer 1: new --no-llm-bundle ZIM (chips)

    /// A new ZIM: manifest advertises `chips` + light `categories`, and
    /// ships chip files. Crucially there is NO `category-index/poi.json`.
    private func newZimWithChips() -> [String: String] {
        [
            "category-index/manifest.json": """
            {"total":5,
             "categories":{"place":{},"park":{},"water":{}},
             "chips":{"restaurants":{"label":"Restaurants","count":3},
                      "cafes":{"label":"Cafés","count":1},
                      "parks":{"label":"Parks","count":1}}}
            """,
            "category-index/chip-restaurants.json": """
            [{"n":"Joe's Diner","t":"poi","s":"restaurant","a":37.4423,"o":-122.1553,"l":"Palo Alto"},
             {"n":"Pizza Bella","t":"poi","s":"restaurant","a":37.4404,"o":-122.1561,"l":"Palo Alto"},
             {"n":"Distant Grill","t":"poi","s":"restaurant","a":38.58,"o":-121.49,"l":"Sacramento"}]
            """,
            "category-index/chip-cafes.json": """
            [{"n":"Blue Bottle Coffee","t":"poi","s":"cafe","a":37.4419,"o":-122.1550,"l":"Palo Alto"}]
            """,
            "category-index/chip-parks.json": """
            [{"n":"Mitchell Park","t":"park","s":"park","a":37.4250,"o":-122.1090,"l":"Palo Alto"}]
            """,
            "category-index/place.json": """
            [{"n":"Palo Alto","t":"place","s":"city","a":37.4419,"o":-122.1430,"l":"California"}]
            """,
        ]
    }

    func testCoffeeDoesNotRelabelPlainBakeriesOrShopsAsCafes() async throws {
        var fixture = newZimWithChips()
        fixture["category-index/chip-cafes.json"] = #"[{"n":"Coffee Shop","t":"poi","s":"coffee_shop","a":37.442,"o":-122.155},{"n":"Bakery Cafe","t":"poi","s":"cafe","a":37.442,"o":-122.155},{"n":"Plain Bakery","t":"poi","s":"bakery","a":37.442,"o":-122.155},{"n":"Coffee Equipment","t":"poi","s":"shop","a":37.442,"o":-122.155},{"n":"Tea Only","t":"poi","s":"tea_room","a":37.442,"o":-122.155}]"#
        for query in ["coffee", "coffee shop", "coffee_shop", "coffeehouse", "cafe"] {
            let result = try await service(fixture).nearPlaces(lat: lat, lon: lon, radiusKm: 5,
                limit: 20, kinds: [query], zim: nil)
            XCTAssertEqual(Set(result.results.map { $0.place.name }), ["Coffee Shop", "Bakery Cafe"])
            XCTAssertEqual(result.totalInRadius, 2)
        }
        let bakeries = try await service(fixture).nearPlaces(lat: lat, lon: lon, radiusKm: 5,
            limit: 20, kinds: ["bakery"], zim: nil)
        XCTAssertTrue(bakeries.results.contains { $0.place.name == "Plain Bakery" })
    }

    func testBarsDoNotIncludeRetailAlcoholCoffeeBarsOrBreweries() async throws {
        var fixture = newZimWithChips()
        fixture["category-index/manifest.json"] = #"{"total":9,"categories":{},"chips":{"bars":{"count":9}}}"#
        fixture["category-index/chip-bars.json"] = #"[{"n":"The Pit Bar","t":"poi","s":"bar","a":37.442,"o":-122.155},{"n":"Local Pub","t":"poi","s":"pub","a":37.442,"o":-122.155},{"n":"Cocktails","t":"poi","s":"cocktail_bar","a":37.442,"o":-122.155},{"n":"Bar Liquor Shop","t":"poi","s":"alcohol_shop","a":37.442,"o":-122.155},{"n":"Wine Store","t":"poi","s":"liquor_store","a":37.442,"o":-122.155},{"n":"Coffee Bar","t":"poi","s":"coffee_bar","a":37.442,"o":-122.155},{"n":"Barbecue","t":"poi","s":"amenity","a":37.442,"o":-122.155},{"n":"Production Brewery","t":"poi","s":"brewery","a":37.442,"o":-122.155},{"n":"Dance Club","t":"poi","s":"nightclub","a":37.442,"o":-122.155}]"#
        for query in [["bar"], ["tavern"], ["bar", "pub"]] {
            let result = try await service(fixture).nearPlaces(lat: lat, lon: lon, radiusKm: 5,
                limit: 20, kinds: query, zim: nil)
            XCTAssertEqual(Set(result.results.map { $0.place.name }), ["The Pit Bar", "Local Pub", "Cocktails"])
            XCTAssertEqual(result.totalInRadius, 3)
        }
        let pubs = try await service(fixture).nearPlaces(lat: lat, lon: lon, radiusKm: 5,
            limit: 20, kinds: ["pub"], zim: nil)
        XCTAssertEqual(pubs.results.map { $0.place.name }, ["Local Pub"])
        let clubs = try await service(fixture).nearPlaces(lat: lat, lon: lon, radiusKm: 5,
            limit: 20, kinds: ["nightclub"], zim: nil)
        XCTAssertEqual(clubs.results.map { $0.place.name }, ["Dance Club"])
    }

    func testCarmelValleyWiderSearchReturnsActualArchiveCafeRecords() async throws {
        var fixture = newZimWithChips()
        fixture["category-index/chip-cafes.json"] = #"[{"n": "Carmel Valley Creamery Co.", "t": "poi", "s": "coffee_shop", "a": 36.473565, "o": -121.728071}, {"n": "Wild Goose Bakery Cafe", "t": "poi", "s": "cafe", "a": 36.47836579786404, "o": -121.72914862632751}, {"n": "Fro N Joe", "t": "poi", "s": "coffee_shop", "a": 36.479633, "o": -121.731155}, {"n": "Corkscrew Cafe", "t": "poi", "s": "cafe", "a": 36.48036, "o": -121.734718}]"#
        let svc = service(fixture)
        let narrow = try await svc.nearPlaces(lat: 36.4326, lon: -121.6625,
            radiusKm: 5, limit: 10, kinds: ["coffee shop"], zim: nil)
        let wide = try await svc.nearPlaces(lat: 36.4326, lon: -121.6625,
            radiusKm: 10, limit: 10, kinds: ["coffee shop"], zim: nil)
        XCTAssertEqual(narrow.totalInRadius, 0)
        XCTAssertEqual(wide.totalInRadius, 4)
        XCTAssertEqual(wide.results.first?.place.name, "Carmel Valley Creamery Co.")
        XCTAssertTrue(wide.results.allSatisfy { $0.distanceMeters > 5000 && $0.distanceMeters <= 10000 })
    }

    func testUnreadableAdvertisedCategoryIsNotReportedAsZeroPlaces() async throws {
        var fixture = newZimWithChips()
        fixture.removeValue(forKey: "category-index/chip-cafes.json")
        do {
            _ = try await service(fixture).nearPlaces(lat: lat, lon: lon,
                radiusKm: 5, limit: 10, kinds: ["cafe"], zim: nil)
            XCTFail("An unreadable index must not masquerade as no matching places")
        } catch ZimServiceError.placeIndexUnavailable(let name) {
            XCTAssertEqual(name, "osm-test")
        }
    }

    func testOutsideCoverageIsNotReportedAsZeroPlaces() async throws {
        var fixture = newZimWithChips()
        fixture["streetzim-meta.json"] = """
        {"bbox":{"minLat":37,"maxLat":38,"minLon":-123,"maxLon":-122}}
        """
        let svc = service(fixture)
        do {
            _ = try await svc.nearPlaces(lat: 45, lon: -122.5, radiusKm: 5,
                limit: 10, kinds: ["cafe"], zim: nil)
            XCTFail("Missing coverage must not appear as a successful empty search")
        } catch ZimServiceError.outsideMapCoverage(let name) {
            XCTAssertEqual(name, "osm-test")
        }
    }

    func testEmptySearchInsideCoverageRemainsSuccessful() async throws {
        var fixture = newZimWithChips()
        fixture["streetzim-meta.json"] = """
        {"bbox":{"minLat":37,"maxLat":38,"minLon":-123,"maxLon":-122}}
        """
        let result = try await service(fixture).nearPlaces(lat: 37.9, lon: -122.5,
            radiusKm: 1, limit: 10, kinds: ["cafe"], zim: nil)
        XCTAssertEqual(result.totalInRadius, 0)
        XCTAssertTrue(result.results.isEmpty)
    }

    func testNewZimBroadRestaurantUsesChipNoFilter() async throws {
        // kinds=["restaurant"] → restaurants chip, returned whole (web
        // chip-tap parity). The two PA restaurants are in radius; the
        // Sacramento one is excluded by distance, not by kind.
        let svc = service(newZimWithChips())
        let r = try await svc.nearPlaces(
            lat: lat, lon: lon, radiusKm: 5, limit: 20,
            kinds: ["restaurant"], zim: nil, hasWiki: false)
        let names = Set(r.results.map { $0.place.name })
        XCTAssertEqual(names, ["Joe's Diner", "Pizza Bella"],
                       "broad restaurant query returns the whole in-radius chip slice")
        XCTAssertEqual(r.totalInRadius, 2)
    }

    func testNewZimNicheKindNarrowsWithinChip() async throws {
        // kinds=["pizza"] → restaurants chip, but narrowed: only the
        // pizza-named record survives scanRecords' name-keyword filter.
        let svc = service(newZimWithChips())
        let r = try await svc.nearPlaces(
            lat: lat, lon: lon, radiusKm: 5, limit: 20,
            kinds: ["pizza"], zim: nil, hasWiki: false)
        XCTAssertEqual(r.results.map { $0.place.name }, ["Pizza Bella"],
                       "niche 'pizza' narrows within the restaurants chip")
    }

    func testNewZimCoffeeUsesCafesChip() async throws {
        let svc = service(newZimWithChips())
        let r = try await svc.nearPlaces(
            lat: lat, lon: lon, radiusKm: 5, limit: 20,
            kinds: ["coffee"], zim: nil, hasWiki: false)
        XCTAssertEqual(r.results.map { $0.place.name }, ["Blue Bottle Coffee"])
    }

    func testDuplicateRecordsAreCollapsed() async throws {
        // The merged OSM+Overture data lists the same venue twice. near_places
        // must collapse name+coordinate dups (keeping the nearest), not narrate
        // "Peet's, Peet's". A same-named venue a block away stays distinct.
        var json = newZimWithChips()
        json["category-index/chip-cafes.json"] = """
        [{"n":"Peet's Coffee","t":"poi","s":"cafe","a":37.4419,"o":-122.1550,"l":"PA"},
         {"n":"Peet's Coffee","t":"poi","s":"coffee_shop","a":37.4419,"o":-122.1550,"l":"PA"},
         {"n":"Peet's Coffee","t":"poi","s":"cafe","a":37.4360,"o":-122.1490,"l":"PA"}]
        """
        let svc = service(json)
        let r = try await svc.nearPlaces(
            lat: lat, lon: lon, radiusKm: 5, limit: 20,
            kinds: ["cafe"], zim: nil, hasWiki: false)
        // 3 raw records → 2 distinct (the on-corner dup collapses; the
        // block-away one stays).
        XCTAssertEqual(r.totalInRadius, 2, "on-corner duplicate collapsed")
        XCTAssertEqual(r.results.filter { $0.place.name == "Peet's Coffee" }.count, 2,
                       "only the two distinct locations remain")
    }

    func testMultiWordKindResolvesToChip() async throws {
        // The model emits kinds=["coffee shop"] (two words). It must resolve
        // to the cafes chip via chipsFor's word-split — NOT miss every chip
        // and fall through to the search-data scan (which jetsammed the app
        // on a statewide ZIM). Regression for the 2026-05-29 crash.
        let svc = service(newZimWithChips())
        for term in ["coffee shop", "Coffee Shop", "gas station"] {
            let r = try await svc.nearPlaces(
                lat: lat, lon: lon, radiusKm: 5, limit: 20,
                kinds: [term], zim: nil, hasWiki: false)
            if term.contains("coffee") {
                XCTAssertEqual(r.results.map { $0.place.name }, ["Blue Bottle Coffee"],
                               "\(term) → cafes chip")
            }
            // (no fuel fixture here; the point is it doesn't scan/crash)
        }
    }

    func testHugeSearchDataSkipsFullScanNoCrash() async throws {
        // A statewide ZIM declares millions of search-data records. An
        // unmapped kind must NOT trigger the full scan (it OOM'd at 5.4 GB).
        // The record-count cap returns empty instead of loading every chunk.
        var json = newZimWithChips()
        json["search-data/manifest.json"] = #"{"chunks":{"00":600000,"01":500000}}"#
        // (No chunk files — if the guard failed and it tried to scan, it'd
        //  still not crash here, but on-device those chunks exist and OOM.)
        let svc = service(json)
        let r = try await svc.nearPlaces(
            lat: lat, lon: lon, radiusKm: 5, limit: 20,
            kinds: ["atm"], zim: nil, hasWiki: false)   // "atm" has no chip
        XCTAssertEqual(r.results.count, 0,
                       "1.1M-record search-data must be skipped, not scanned")
    }

    func testCorruptCoordinatesAreSkippedNotTrapped() async throws {
        // lon + 360000° wraps to "0 m away" through the bbox and haversine
        // tests, then trapped narrowing lon * 1e4 to Int32 in summarize.
        var json = newZimWithChips()
        json["category-index/chip-restaurants.json"] = """
        [{"n":"Joe's Diner","t":"poi","s":"restaurant","a":37.4423,"o":-122.1553},
         {"n":"Corrupt","t":"poi","s":"restaurant","a":37.441,"o":359877.845},
         {"n":"Also Corrupt","t":"poi","s":"restaurant","a":3600037.441,"o":-122.155}]
        """
        let r = try await service(json).nearPlaces(
            lat: lat, lon: lon, radiusKm: 5, limit: 20,
            kinds: ["restaurant"], zim: nil, hasWiki: false)
        XCTAssertEqual(r.results.map { $0.place.name }, ["Joe's Diner"])
    }

    func testOverflowingManifestCountsDoNotTrap() async throws {
        var json = newZimWithChips()
        json["search-data/manifest.json"] = #"{"chunks":{"00":9223372036854775807,"01":1,"02":-5}}"#
        let r = try await service(json).nearPlaces(
            lat: lat, lon: lon, radiusKm: 5, limit: 20,
            kinds: ["atm"], zim: nil, hasWiki: false)
        XCTAssertEqual(r.results.count, 0)
    }

    func testSpecificKindOnHugeMapIsReportedAsUnsearchedNotNoneFound() async throws {
        // A specific kind was actually searched (chips, then the name
        // fallback); an empty result is "none found", and must not tell the
        // user to "ask for a specific kind". A generic query still is.
        var json = newZimWithChips()
        json["search-data/manifest.json"] = #"{"chunks":{"00":600000,"01":500000}}"#
        let specific = try await service(json).nearPlaces(
            lat: lat, lon: lon, radiusKm: 5, limit: 20,
            kinds: ["atm"], zim: nil, hasWiki: false)
        // Never read, so not "none found" — but not "ask for a specific
        // kind" either: the user asked for one.
        XCTAssertTrue(specific.scanSkipped)
        let message = MCPToolAdapter.scanSkippedError(specific, kinds: ["atm"])?["error"] as? String
        XCTAssertEqual(message?.contains("couldn't search this offline map for atm"), true, message ?? "nil")
        XCTAssertEqual(message?.contains("Ask for a specific kind"), false)
        let generic = try await service(json).nearPlaces(
            lat: 10, lon: 10, radiusKm: 1, limit: 20,
            kinds: nil, zim: nil, hasWiki: false)
        XCTAssertTrue(generic.scanSkipped)
    }

    func testNewZimPlaceUsesLightCategory() async throws {
        // kinds=["place"] → the manifest's light `place` category (cities),
        // not any chip. Confirms direct-category hits still work alongside
        // chips.
        let svc = service(newZimWithChips())
        let r = try await svc.nearPlaces(
            lat: lat, lon: lon, radiusKm: 5, limit: 20,
            kinds: ["place"], zim: nil, hasWiki: false)
        XCTAssertEqual(r.results.map { $0.place.name }, ["Palo Alto"])
    }

    func testNewZimParkPrefersChipOverCategory() async throws {
        // "park" exists as BOTH a chip and a light category. We must load
        // it once (via the chip), not twice — assert a single result.
        let svc = service(newZimWithChips())
        let r = try await svc.nearPlaces(
            lat: lat, lon: lon, radiusKm: 5, limit: 20,
            kinds: ["park"], zim: nil, hasWiki: false)
        XCTAssertEqual(r.results.map { $0.place.name }, ["Mitchell Park"],
                       "park resolves once via the chip, not duplicated from the category")
    }

    // MARK: - Layer 1b: multi-subtype chip (health) — gist #211 regression

    /// The `health` chip bundles distinct subtypes (hospital, dentist,
    /// pharmacy) under one chip with no single headline kind — unlike
    /// `restaurants`, whose broad "restaurant" term ≈ the whole chip.
    /// Mirrors the on-disk shape behind debug report AFA0ECA1.
    private func healthChipZim() -> [String: String] {
        [
            "category-index/manifest.json": """
            {"total":5,
             "categories":{"place":{}},
             "chips":{"health":{"label":"Health","count":5}}}
            """,
            // 3 hospitals (1 far), 1 dentist, 1 pharmacy — all but the
            // distant hospital sit within 5 km of the test center.
            "category-index/chip-health.json": """
            [{"n":"Stanford Hospital","t":"poi","s":"hospital","a":37.4350,"o":-122.1750,"l":"Stanford"},
             {"n":"PA Medical Center","t":"poi","s":"hospital","a":37.4423,"o":-122.1553,"l":"Palo Alto"},
             {"n":"Distant General","t":"poi","s":"hospital","a":38.58,"o":-121.49,"l":"Sacramento"},
             {"n":"Bright Smiles Dental","t":"poi","s":"dentist","a":37.4419,"o":-122.1550,"l":"Palo Alto"},
             {"n":"CVS Pharmacy","t":"poi","s":"pharmacy","a":37.4410,"o":-122.1540,"l":"Palo Alto"}]
            """,
        ]
    }

    func testHospitalNarrowsWithinHealthChip() async throws {
        // Regression for debug report AFA0ECA1: "Where is the nearest
        // hospital?" → near_places(kinds=["hospital"]) returned the WHOLE
        // health chip (hospital 104 + dentist 87 + pharmacy 20 = "211
        // hospitals") because "hospital" was treated as a broad whole-chip
        // kind. It must narrow to hospitals only via the subtype filter.
        let svc = service(healthChipZim())
        let r = try await svc.nearPlaces(
            lat: lat, lon: lon, radiusKm: 5, limit: 20,
            kinds: ["hospital"], zim: nil, hasWiki: false)
        XCTAssertEqual(Set(r.results.map { $0.place.name }),
                       ["Stanford Hospital", "PA Medical Center"],
                       "only in-radius hospitals — no dentist/pharmacy")
        XCTAssertEqual(r.totalInRadius, 2, "count is hospitals (2), not the whole chip")
        XCTAssertEqual(r.breakdown, ["hospital": 2],
                       "breakdown must not leak dentist/pharmacy buckets")
    }

    func testHealthKindReturnsWholeChip() async throws {
        // The generic "health" term legitimately means the whole chip, so
        // it stays broad (absent from nicheChipKinds) and returns every
        // in-radius health place across subtypes.
        let svc = service(healthChipZim())
        let r = try await svc.nearPlaces(
            lat: lat, lon: lon, radiusKm: 5, limit: 20,
            kinds: ["health"], zim: nil, hasWiki: false)
        XCTAssertEqual(r.totalInRadius, 4,
                       "whole health chip in radius (distant hospital excluded)")
        XCTAssertEqual(r.breakdown, ["hospital": 2, "dentist": 1, "pharmacy": 1])
    }

    // MARK: - Layer 2: legacy ZIM (poi bundle, no chips)

    func testMuseumChipDoesNotRelabelLandmarksGalleriesOrMuseumCafes() async throws {
        let svc = service([
            "category-index/manifest.json": #"{"categories":{},"chips":{"museums":{"count":7}}}"#,
            "category-index/chip-museums.json": """
            [{"n":"Town Collection","t":"poi","s":"museum","a":37.442,"o":-122.155},
             {"n":"History Museum","t":"poi","s":"tourism","a":37.442,"o":-122.155},
             {"n":"Old Fountain","t":"poi","s":"tourism","a":37.442,"o":-122.155},
             {"n":"Town Gallery","t":"poi","s":"gallery","a":37.442,"o":-122.155},
             {"n":"Historic Plaque","t":"poi","s":"memorial","a":37.442,"o":-122.155},
             {"n":"Museum Cafe","t":"poi","s":"cafe","a":37.442,"o":-122.155},
             {"n":"Far Museum","t":"poi","s":"museum","a":38.58,"o":-121.49}]
            """,
        ])
        let museums = try await svc.nearPlaces(lat: lat, lon: lon, radiusKm: 5,
            limit: 20, kinds: ["museum"], zim: nil, hasWiki: false)
        XCTAssertEqual(Set(museums.results.map { $0.place.name }), ["Town Collection", "History Museum"])
        XCTAssertEqual(museums.totalInRadius, 2)
        let galleries = try await svc.nearPlaces(lat: lat, lon: lon, radiusKm: 5,
            limit: 20, kinds: ["gallery"], zim: nil, hasWiki: false)
        XCTAssertEqual(galleries.results.map { $0.place.name }, ["Town Gallery"])
    }

    private func legacyZimWithPoiBundle() -> [String: String] {
        [
            "category-index/manifest.json": """
            {"total":3,"categories":{"poi":{},"place":{},"park":{}}}
            """,
            "category-index/poi.json": """
            [{"n":"Joe's Diner","t":"poi","s":"restaurant","a":37.4423,"o":-122.1553,"l":"Palo Alto"},
             {"n":"Town Hardware","t":"poi","s":"shop","a":37.4410,"o":-122.1540,"l":"Palo Alto"}]
            """,
            "category-index/place.json": """
            [{"n":"Palo Alto","t":"place","s":"city","a":37.4419,"o":-122.1430,"l":"California"}]
            """,
        ]
    }

    func testLegacyZimStillUsesPoiBundle() async throws {
        // Old installed ZIMs that predate --no-llm-bundle still have
        // poi.json; the legacy subtype-filter path must keep working.
        let svc = service(legacyZimWithPoiBundle())
        let r = try await svc.nearPlaces(
            lat: lat, lon: lon, radiusKm: 5, limit: 20,
            kinds: ["restaurant"], zim: nil, hasWiki: false)
        XCTAssertEqual(r.results.map { $0.place.name }, ["Joe's Diner"],
                       "legacy poi bundle still filters by subtype")
    }

    // MARK: - Layer 3: search-data fallback

    private func newZimPlusSearchData() -> [String: String] {
        var json = newZimWithChips()
        json["search-data/manifest.json"] = #"{"chunks":{"00":2}}"#
        json["search-data/00.json"] = """
        [{"n":"Chase ATM","t":"poi","s":"bank","a":37.4420,"o":-122.1551,"l":"Palo Alto"},
         {"n":"Joe's Diner","t":"poi","s":"restaurant","a":37.4423,"o":-122.1553,"l":"Palo Alto"}]
        """
        return json
    }

    func testKindWithNoChipFallsToSearchData() async throws {
        // "atm" maps to no chip and no category; the call must fall through
        // to the search-data scan (the web search box's data) and find the
        // bank-tagged record via the synonym table.
        let svc = service(newZimPlusSearchData())
        let r = try await svc.nearPlaces(
            lat: lat, lon: lon, radiusKm: 5, limit: 20,
            kinds: ["atm"], zim: nil, hasWiki: false)
        XCTAssertEqual(r.results.map { $0.place.name }, ["Chase ATM"],
                       "no-chip kind falls back to the search-data scan")
    }

    func testGenericQueryScansSearchData() async throws {
        // No kinds pinned → skip the kind-partitioned index entirely and
        // scan search-data, which sees every record regardless of kind.
        let svc = service(newZimPlusSearchData())
        let r = try await svc.nearPlaces(
            lat: lat, lon: lon, radiusKm: 5, limit: 20,
            kinds: nil, zim: nil, hasWiki: false)
        XCTAssertEqual(Set(r.results.map { $0.place.name }),
                       ["Chase ATM", "Joe's Diner"],
                       "generic query scans the full search-data chunk")
    }
}
