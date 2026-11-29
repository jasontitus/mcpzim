// SPDX-License-Identifier: MIT

import Foundation
import MCPZimKit

/// One downloadable offline archive the in-app downloader can fetch: a
/// Wikipedia edition (with or without images) or a StreetZIM offline map.
/// The catalogs resolve the *latest* files at runtime — Kiwix and StreetZIM
/// republish archives regularly, so a shipped URL would eventually strand
/// new users on an old or removed file — and fall back to a list pinned at
/// build time when the index is unreachable (offline-first app, after all).
struct ZimCatalogItem: Identifiable, Hashable, Sendable {
    enum Kind: Hashable, Sendable {
        case wikipedia(images: Bool)
        case map
    }

    /// Stable identity independent of the dated filename, so "already
    /// downloading / already downloaded" survives a catalog refresh that
    /// bumps the file date.
    let id: String
    let title: String
    let detail: String
    let sizeLabel: String
    /// Approximate size for free-space prechecks (labels round; that's fine).
    let sizeBytes: Int64
    let url: URL
    let kind: Kind
    /// Section grouping for maps ("Continents…", "Individual countries", …).
    var tier: String? = nil
    var recommended: Bool = false

    var filename: String { url.lastPathComponent }
}

// MARK: - Wikipedia (Kiwix)

/// Resolves the newest official English Wikipedia archives — both the
/// no-picture (`nopic`) and with-picture (`maxi`) flavors — from the Kiwix
/// directory index.
enum WikipediaZimCatalog {
    static let indexURL = URL(string: "https://download.kiwix.org/zim/wikipedia/")!

    enum Edition: String, CaseIterable, Sendable {
        case top, simple, complete
    }

    /// Pinned to the newest files at the time this build shipped
    /// (checked against the live index 2026-11-27).
    static let fallback: [ZimCatalogItem] = [
        item(edition: .top, images: false,
             filename: "wikipedia_en_top_nopic_2026-09.zim", sizeLabel: "2.6 GB"),
        item(edition: .simple, images: false,
             filename: "wikipedia_en-simple_all_nopic_2026-09.zim", sizeLabel: "1.0 GB"),
        item(edition: .complete, images: false,
             filename: "wikipedia_en_all_nopic_2026-06.zim", sizeLabel: "49 GB"),
        item(edition: .top, images: true,
             filename: "wikipedia_en_top_maxi_2026-09.zim", sizeLabel: "6.5 GB"),
        item(edition: .simple, images: true,
             filename: "wikipedia_en-simple_all_maxi_2026-09.zim", sizeLabel: "2.9 GB"),
        item(edition: .complete, images: true,
             filename: "wikipedia_en_all_maxi_2026-08.zim", sizeLabel: "119 GB"),
    ]

    static func load() async throws -> [ZimCatalogItem] {
        var request = URLRequest(url: indexURL)
        request.timeoutInterval = 30
        let (data, response) = try await URLSession.shared.data(for: request)
        if let http = response as? HTTPURLResponse,
           !(200..<300).contains(http.statusCode) {
            throw DownloadHTTPStatusError(statusCode: http.statusCode)
        }
        guard let html = String(data: data, encoding: .utf8) else {
            throw URLError(.cannotDecodeContentData)
        }
        let parsed = parse(html: html)
        // Nothing parsed means the page format changed: keep the pinned list.
        // A partial parse (one family renamed upstream, as Simple English was
        // in 2026-09 — `wikipedia_en-simple_all_*`) still beats the pinned
        // URLs for the families it did find, which go stale and 404 when
        // Kiwix rotates editions; fill only the missing families from the pin.
        guard !parsed.isEmpty else { throw URLError(.cannotParseResponse) }
        let live = Set(parsed.map(\.id))
        return parsed + fallback.filter { !live.contains($0.id) }
    }

    /// Pure parser over the nginx autoindex, kept static/side-effect-free so
    /// the Mac unit target can pin the directory format without network.
    static func parse(html: String) -> [ZimCatalogItem] {
        // `[_-]`: Kiwix publishes Simple English as `wikipedia_en-simple_all_…`
        // since 2026-09 (previously `wikipedia_en_simple_all_…`).
        let pattern = #"(wikipedia_en[_-](all|top|simple_all)_(nopic|maxi)_(\d{4}-\d{2})\.zim)</a>\s+[0-9-]+\s+[0-9:]+\s+([0-9.]+\s*[KMGTP])"#
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return [] }
        let range = NSRange(html.startIndex..., in: html)

        struct Key: Hashable { let edition: Edition; let images: Bool }
        var newest: [Key: (filename: String, size: String, date: String)] = [:]

        for match in regex.matches(in: html, range: range) {
            guard match.numberOfRanges == 6,
                  let filenameRange = Range(match.range(at: 1), in: html),
                  let familyRange = Range(match.range(at: 2), in: html),
                  let flavorRange = Range(match.range(at: 3), in: html),
                  let sizeRange = Range(match.range(at: 5), in: html)
            else { continue }

            let edition: Edition
            switch String(html[familyRange]) {
            case "top": edition = .top
            case "simple_all": edition = .simple
            case "all": edition = .complete
            default: continue
            }
            guard let dateRange = Range(match.range(at: 4), in: html) else { continue }
            let key = Key(edition: edition, images: String(html[flavorRange]) == "maxi")
            let filename = String(html[filenameRange])
            let date = String(html[dateRange])
            // Compare the YYYY-MM stamp, not the whole filename: a family
            // listed under both its old and renamed spelling must still
            // resolve to the newest edition.
            if newest[key].map({ $0.date < date }) ?? true {
                newest[key] = (filename, String(html[sizeRange]), date)
            }
        }

        var items: [ZimCatalogItem] = []
        for images in [false, true] {
            for edition in Edition.allCases {
                guard let found = newest[Key(edition: edition, images: images)] else { continue }
                items.append(item(edition: edition, images: images,
                                  filename: found.filename,
                                  sizeLabel: expandSize(found.size)))
            }
        }
        return items
    }

    private static func item(edition: Edition, images: Bool,
                             filename: String, sizeLabel: String) -> ZimCatalogItem {
        let title: String
        let detail: String
        switch edition {
        case .top:
            title = "Popular English Wikipedia"
            detail = images
                ? "The most useful articles with images. Best all-round choice when you have the space."
                : "The most useful articles, full text, no pictures. Best starting point for a phone."
        case .simple:
            title = "Simple English Wikipedia"
            detail = images
                ? "Every Simple English article with images — plain language, compact."
                : "Every Simple English article, full text, no pictures. The smallest complete encyclopedia."
        case .complete:
            title = "Complete English Wikipedia"
            detail = images
                ? "Every English Wikipedia article with images. Requires very large free storage."
                : "Every English Wikipedia article, full text, no pictures. Requires substantial free storage."
        }
        return ZimCatalogItem(
            id: "wikipedia.\(edition.rawValue).\(images ? "maxi" : "nopic")",
            title: title,
            detail: detail,
            sizeLabel: sizeLabel,
            sizeBytes: approximateBytes(sizeLabel),
            url: indexURL.appendingPathComponent(filename),
            kind: .wikipedia(images: images),
            recommended: edition == .top && !images)
    }

    /// "2.1G" → "2.1 GB" (nginx autoindex prints compact suffixes).
    static func expandSize(_ compact: String) -> String {
        let trimmed = compact.replacingOccurrences(of: " ", with: "")
        guard let suffix = trimmed.last else { return compact }
        let number = trimmed.dropLast()
        let unit: String
        switch suffix {
        case "K": unit = "KB"
        case "M": unit = "MB"
        case "G": unit = "GB"
        case "T": unit = "TB"
        case "P": unit = "PB"
        default: return compact
        }
        return "\(number) \(unit)"
    }
}

/// "2.1 GB" / "937 MB" → approximate byte count for free-space checks.
/// Binary multipliers deliberately overestimate slightly, which errs on the
/// safe side of "will it fit".
func approximateBytes(_ sizeLabel: String) -> Int64 {
    let scanner = Scanner(string: sizeLabel)
    guard let number = scanner.scanDouble() else { return 0 }
    let unit = sizeLabel.uppercased()
    let multiplier: Double
    if unit.contains("T") { multiplier = 1024 * 1024 * 1024 * 1024 }
    else if unit.contains("G") { multiplier = 1024 * 1024 * 1024 }
    else if unit.contains("M") { multiplier = 1024 * 1024 }
    else if unit.contains("K") { multiplier = 1024 }
    else { multiplier = 1 }
    return Int64(number * multiplier)
}

// MARK: - StreetZIM maps

/// Resolves the current StreetZIM region list from streetzim.web.app (the
/// same cards the website shows, including size and coverage description).
enum StreetZimCatalog {
    static let indexURL = URL(string: "https://streetzim.web.app/")!

    static func load() async throws -> [ZimCatalogItem] {
        var request = URLRequest(url: indexURL)
        request.timeoutInterval = 30
        let (data, response) = try await URLSession.shared.data(for: request)
        if let http = response as? HTTPURLResponse,
           !(200..<300).contains(http.statusCode) {
            throw DownloadHTTPStatusError(statusCode: http.statusCode)
        }
        guard let html = String(data: data, encoding: .utf8) else {
            throw URLError(.cannotDecodeContentData)
        }
        let parsed = parse(html: html)
        // The site lists dozens of regions; a near-empty parse means the page
        // format changed and the pinned fallback is more trustworthy.
        guard parsed.count >= 10 else { throw URLError(.cannotParseResponse) }
        return parsed
    }

    /// Pure parser over the StreetZIM landing page. The page is organized as
    /// tier headers (`<h3 class="maps-tier-header">`) followed by
    /// `map-card` blocks carrying title, size, description, and the
    /// archive.org download link.
    static func parse(html: String) -> [ZimCatalogItem] {
        var items: [ZimCatalogItem] = []
        // Split into tier sections. Content before the first header belongs
        // to the page's opening tier of continent-scale maps.
        let headerPattern = #"<h3 class="maps-tier-header">([^<]*)</h3>"#
        guard let headerRegex = try? NSRegularExpression(pattern: headerPattern) else { return [] }
        let all = NSRange(html.startIndex..., in: html)
        var sections: [(tier: String, body: Substring)] = []
        var cursor = html.startIndex
        var currentTier = "Continents & regions"
        for match in headerRegex.matches(in: html, range: all) {
            guard let whole = Range(match.range, in: html),
                  let name = Range(match.range(at: 1), in: html) else { continue }
            sections.append((currentTier, html[cursor..<whole.lowerBound]))
            currentTier = decodeEntities(String(html[name]))
            cursor = whole.upperBound
        }
        sections.append((currentTier, html[cursor...]))

        for (tier, body) in sections {
            for card in body.components(separatedBy: "<div class=\"map-card\">").dropFirst() {
                guard let title = firstMatch(#"<div class="map-card-title">(.*?)</div>"#, in: card),
                      let size = firstMatch(#"<div class="map-card-size">(.*?)</div>"#, in: card),
                      // Most cards now link a download proxy and carry the
                      // archive.org URL (same bytes) in `data-fallback`.
                      let url = firstMatch(#"(?:href|data-fallback)="(https://archive\.org/download/streetzim-[a-z0-9-]+/[^"]+\.zim)""#, in: card),
                      let downloadURL = URL(string: url)
                else { continue }
                let desc = firstMatch(#"<p class="map-card-desc">(.*?)</p>"#, in: card).map {
                    truncate(decodeEntities(stripTags($0)), to: 140)
                } ?? ""
                let region = downloadURL.deletingLastPathComponent().lastPathComponent
                    .replacingOccurrences(of: "streetzim-", with: "")
                items.append(ZimCatalogItem(
                    id: "map.\(region)",
                    // Titles are now wrapped in a link to the region page.
                    title: decodeEntities(stripTags(title)),
                    detail: desc,
                    sizeLabel: size.trimmingCharacters(in: .whitespaces),
                    sizeBytes: approximateBytes(size),
                    url: downloadURL,
                    kind: .map,
                    tier: tier))
            }
        }
        return items
    }

    private static func firstMatch(_ pattern: String, in text: String) -> String? {
        guard let regex = try? NSRegularExpression(pattern: pattern,
                                                   options: [.dotMatchesLineSeparators]) else { return nil }
        let range = NSRange(text.startIndex..., in: text)
        guard let match = regex.firstMatch(in: text, range: range),
              let captured = Range(match.range(at: 1), in: text) else { return nil }
        return String(text[captured])
    }

    private static func stripTags(_ html: String) -> String {
        html.replacingOccurrences(of: #"<[^>]+>"#, with: "", options: .regularExpression)
    }

    private static func decodeEntities(_ text: String) -> String {
        var result = text
        // Named entities the site uses (place names carry accents); "&amp;"
        // goes last so "&amp;eacute;" stays literal.
        for (entity, plain) in [("&mdash;", "—"), ("&ndash;", "–"),
                                ("&lsquo;", "\u{2018}"), ("&rsquo;", "\u{2019}"),
                                ("&ldquo;", "\u{201C}"), ("&rdquo;", "\u{201D}"),
                                ("&quot;", "\""), ("&#39;", "'"), ("&nbsp;", " "),
                                ("&deg;", "°"), ("&copy;", "©"),
                                ("&aacute;", "á"), ("&eacute;", "é"), ("&iacute;", "í"),
                                ("&oacute;", "ó"), ("&uacute;", "ú"), ("&atilde;", "ã"),
                                ("&ntilde;", "ñ"), ("&aring;", "å"), ("&Aring;", "Å"),
                                ("&euml;", "ë"), ("&ouml;", "ö"), ("&uuml;", "ü")] {
            result = result.replacingOccurrences(of: entity, with: plain)
        }
        // Numeric references (&#x02bb; is the Hawaiian ʻokina on the site).
        if let regex = try? NSRegularExpression(pattern: #"&#(x[0-9A-Fa-f]{1,6}|[0-9]{1,7});"#) {
            for match in regex.matches(in: result, range: NSRange(result.startIndex..., in: result)).reversed() {
                guard let whole = Range(match.range, in: result),
                      let body = Range(match.range(at: 1), in: result) else { continue }
                let digits = result[body]
                let value = digits.first == "x"
                    ? UInt32(digits.dropFirst(), radix: 16)
                    : UInt32(digits, radix: 10)
                guard let value, let scalar = Unicode.Scalar(value) else { continue }
                result.replaceSubrange(whole, with: String(Character(scalar)))
            }
        }
        result = result.replacingOccurrences(of: "&amp;", with: "&")
        return result.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func truncate(_ text: String, to limit: Int) -> String {
        guard text.count > limit else { return text }
        let cut = String(text.prefix(limit))
        let trimmed = cut.contains(" ")
            ? cut[..<(cut.lastIndex(of: " ") ?? cut.endIndex)]
            : cut[...]
        return String(trimmed).trimmingCharacters(in: CharacterSet(charactersIn: ",;—– ")) + "…"
    }

    /// Pinned to the site's region list at the time this build shipped
    /// (regenerated from the live page 2026-11-27; the previous pins 404'd).
    static let fallback: [ZimCatalogItem] = [
        .init(id: "map.africa", title: "Africa",
              detail: "All of Africa — Algeria, Egypt, Ethiopia, Kenya, Morocco, Nigeria, South Africa, Tanzania, and 40+ more countries.",
              sizeLabel: "16.3 GB", sizeBytes: 17501991731,
              url: URL(string: "https://archive.org/download/streetzim-africa/osm-africa-2026-11-11.zim")!,
              kind: .map, tier: "Continents & continent-scale regions"),
        .init(id: "map.africa-light", title: "Africa (Light)",
              detail: "The whole of Africa without satellite imagery and capped at zoom 13 — the same coverage as Africa in roughly half the download. Built for…",
              sizeLabel: "9.9 GB", sizeBytes: 10630044057,
              url: URL(string: "https://archive.org/download/streetzim-africa-light/osm-africa-light-2026-10-28b.zim")!,
              kind: .map, tier: "Continents & continent-scale regions"),
        .init(id: "map.antarctica", title: "Antarctica",
              detail: "Antarctica — McMurdo Station, Scott Base and Villa Las Estrellas; the Antarctic Peninsula, the South Shetland Islands, the Ross Ice Shelf…",
              sizeLabel: "5.8 GB", sizeBytes: 6227702579,
              url: URL(string: "https://archive.org/download/streetzim-antarctica/osm-antarctica-2026-11-14.zim")!,
              kind: .map, tier: "Continents & continent-scale regions"),
        .init(id: "map.antarctica-polar", title: "Antarctica with the South Pole",
              detail: "All of Antarctica, with the South Pole — McMurdo Station, the Amundsen–Scott South Pole Station, Vostok Station, the Antarctic Peninsula…",
              sizeLabel: "983 MB", sizeBytes: 1030750208,
              url: URL(string: "https://archive.org/download/streetzim-antarctica-polar/osm-antarctica-polar-2026-11-15b.zim")!,
              kind: .map, tier: "Continents & continent-scale regions"),
        .init(id: "map.australia-nz", title: "Australia & New Zealand",
              detail: "Australia and New Zealand — Sydney, Melbourne, Brisbane, Perth, Auckland, Wellington, the Great Barrier Reef, Outback, and Southern Alps.",
              sizeLabel: "6.3 GB", sizeBytes: 6764573491,
              url: URL(string: "https://archive.org/download/streetzim-australia-nz/osm-australia-nz-2026-10-26b.zim")!,
              kind: .map, tier: "Continents & continent-scale regions"),
        .init(id: "map.canada", title: "Canada",
              detail: "All of Canada — Toronto, Montreal, Vancouver, Calgary, Ottawa, Quebec City, Edmonton, Halifax, the Rockies, Banff, the Great Lakes, the…",
              sizeLabel: "17.0 GB", sizeBytes: 18253611008,
              url: URL(string: "https://archive.org/download/streetzim-canada/osm-canada-2026-10-24b.zim")!,
              kind: .map, tier: "Continents & continent-scale regions"),
        .init(id: "map.china", title: "China",
              detail: "China — Beijing, Shanghai, Guangzhou, Shenzhen, Chengdu, Chongqing, Xi’an, Wuhan, Hangzhou, Hong Kong, and Macau, plus the Great Wall, the…",
              sizeLabel: "9.2 GB", sizeBytes: 9878424780,
              url: URL(string: "https://archive.org/download/streetzim-china/osm-china-2026-11-12.zim")!,
              kind: .map, tier: "Continents & continent-scale regions"),
        .init(id: "map.europe", title: "Europe",
              detail: "United Kingdom, Ireland, France, Spain, Portugal, Germany, Italy, Netherlands, Belgium, Switzerland, Austria, Poland, Greece, Sweden…",
              sizeLabel: "56.4 GB", sizeBytes: 60559038873,
              url: URL(string: "https://archive.org/download/streetzim-europe/osm-europe-2026-11-07.zim")!,
              kind: .map, tier: "Continents & continent-scale regions"),
        .init(id: "map.indian-subcontinent", title: "Indian Subcontinent",
              detail: "India, Pakistan, Bangladesh, Sri Lanka, Nepal, Bhutan, and the Maldives.",
              sizeLabel: "9.3 GB", sizeBytes: 9985798963,
              url: URL(string: "https://archive.org/download/streetzim-indian-subcontinent/osm-indian-subcontinent-2026-10-29b.zim")!,
              kind: .map, tier: "Continents & continent-scale regions"),
        .init(id: "map.russia", title: "Russia",
              detail: "Russia — Moscow, Saint Petersburg, Novosibirsk, Yekaterinburg, Kazan, Nizhny Novgorod, Sochi, Vladivostok; the Volga, the Urals, the…",
              sizeLabel: "20.5 GB", sizeBytes: 22011707392,
              url: URL(string: "https://archive.org/download/streetzim-russia/osm-russia-2026-11-01.zim")!,
              kind: .map, tier: "Continents & continent-scale regions"),
        .init(id: "map.south-america", title: "South America",
              detail: "Continental South America — Colombia, Venezuela, Guyana, Suriname, French Guiana, Ecuador, Peru, Bolivia, Paraguay, Uruguay, Chile, the…",
              sizeLabel: "19.4 GB", sizeBytes: 20830591385,
              url: URL(string: "https://archive.org/download/streetzim-south-america/osm-south-america-2026-10-30.zim")!,
              kind: .map, tier: "Continents & continent-scale regions"),
        .init(id: "map.southeast-asia", title: "Southeast Asia",
              detail: "Thailand, Vietnam, Myanmar, Cambodia, Laos, Malaysia, Singapore, Indonesia, the Philippines, Brunei, and Timor-Leste — Bangkok, Hanoi, Ho…",
              sizeLabel: "7.5 GB", sizeBytes: 8053063680,
              url: URL(string: "https://archive.org/download/streetzim-southeast-asia/osm-southeast-asia-2026-11-12.zim")!,
              kind: .map, tier: "Continents & continent-scale regions"),
        .init(id: "map.united-states", title: "United States",
              detail: "Continental United States — all 48 contiguous states and Washington, D.C.",
              sizeLabel: "32.5 GB", sizeBytes: 34896609280,
              url: URL(string: "https://archive.org/download/streetzim-united-states/osm-united-states-2026-11-05.zim")!,
              kind: .map, tier: "Continents & continent-scale regions"),
        .init(id: "map.austria-czech", title: "Austria, Czechia & Slovakia",
              detail: "Austria, Czechia & Slovakia — Vienna, Prague, Bratislava, Brno, Salzburg, Graz, Innsbruck; the Eastern Alps, Bohemia, the Tatras.",
              sizeLabel: "3.2 GB", sizeBytes: 3435973836,
              url: URL(string: "https://archive.org/download/streetzim-austria-czech/osm-austria-czech-2026-10-26b.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.balkans", title: "Balkans",
              detail: "Slovenia, Croatia, Bosnia, Serbia, Montenegro, Albania, North Macedonia & Kosovo — Belgrade, Zagreb, Sarajevo, Ljubljana, Split, Tirana…",
              sizeLabel: "2.2 GB", sizeBytes: 2362232012,
              url: URL(string: "https://archive.org/download/streetzim-balkans/osm-balkans-2026-10-26b.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.baltics", title: "Baltics",
              detail: "Estonia, Latvia, and Lithuania — Tallinn, Riga, Vilnius, and the Baltic Sea coast.",
              sizeLabel: "950 MB", sizeBytes: 996147200,
              url: URL(string: "https://archive.org/download/streetzim-baltics/osm-baltics-2026-10-26b.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.benelux", title: "Benelux",
              detail: "Netherlands, Belgium & Luxembourg — Amsterdam, Rotterdam, The Hague, Brussels, Antwerp, Ghent, Luxembourg City; the Randstad, the Ardennes…",
              sizeLabel: "2.6 GB", sizeBytes: 2791728742,
              url: URL(string: "https://archive.org/download/streetzim-benelux/osm-benelux-2026-10-26b.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.britain-ireland", title: "Britain & Ireland",
              detail: "The British Isles — London, Manchester, Birmingham, Glasgow, Edinburgh, Dublin, Cardiff, Belfast; the Highlands, Snowdonia, the Lake…",
              sizeLabel: "5.0 GB", sizeBytes: 5368709120,
              url: URL(string: "https://archive.org/download/streetzim-britain-ireland/osm-britain-ireland-2026-10-26b.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.cambodia-laos", title: "Cambodia & Laos",
              detail: "Cambodia and Laos — Phnom Penh, Siem Reap and Angkor, Battambang, Vientiane, Luang Prabang and Pakse; the Mekong and the Tonlé Sap.",
              sizeLabel: "467 MB", sizeBytes: 489684992,
              url: URL(string: "https://archive.org/download/streetzim-cambodia-laos/osm-cambodia-laos-2026-11-14.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.caucasus", title: "Caucasus",
              detail: "The Caucasus — Georgia, Armenia, and Azerbaijan, with the southern Russian Caucasus and eastern Turkey. Tbilisi, Yerevan, Baku, Batumi, the…",
              sizeLabel: "1.3 GB", sizeBytes: 1395864371,
              url: URL(string: "https://archive.org/download/streetzim-caucasus/osm-caucasus-2026-11-10b.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.central-africa", title: "Central Africa",
              detail: "DR Congo, Cameroon, Chad, Central African Republic, Gabon, Congo, Equatorial Guinea, Angola & Zambia — Kinshasa, Luanda, Douala, Yaoundé…",
              sizeLabel: "2.3 GB", sizeBytes: 2469606195,
              url: URL(string: "https://archive.org/download/streetzim-central-africa/osm-central-africa-2026-10-27b.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.central-america-caribbean", title: "Central America & Caribbean",
              detail: "Central America and the Caribbean — Yucatán, Belize, Guatemala, Honduras, El Salvador, Nicaragua, Costa Rica, Panama, Cuba, Jamaica…",
              sizeLabel: "1.8 GB", sizeBytes: 1932735283,
              url: URL(string: "https://archive.org/download/streetzim-central-america-caribbean/osm-central-america-caribbean-2026-10-27b.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.central-asia", title: "Central Asia",
              detail: "Central Asia — Kazakhstan, Uzbekistan, Turkmenistan, Tajikistan, Kyrgyzstan, Afghanistan, and the Caucasus. Almaty, Tashkent, Bishkek…",
              sizeLabel: "4.3 GB", sizeBytes: 4617089843,
              url: URL(string: "https://archive.org/download/streetzim-central-asia/osm-central-asia-2026-11-12.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.channel-islands", title: "Channel Islands",
              detail: "Jersey, Guernsey, Alderney, Sark and Herm — St Helier, St Peter Port and Gorey.",
              sizeLabel: "39 MB", sizeBytes: 40894464,
              url: URL(string: "https://archive.org/download/streetzim-channel-islands/osm-channel-islands-2026-11-13.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.east-africa", title: "East Africa",
              detail: "Kenya, Tanzania, Uganda, Ethiopia, Rwanda, Burundi, Somalia, and South Sudan — Nairobi, Dar es Salaam, Addis Ababa, Kampala, Kigali…",
              sizeLabel: "3.1 GB", sizeBytes: 3328599654,
              url: URL(string: "https://archive.org/download/streetzim-east-africa/osm-east-africa-2026-10-26b.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.east-polynesia", title: "East Polynesia",
              detail: "French Polynesia, the Cook Islands & the Austral and Tuamotu archipelagos — Papeete, Bora Bora, Mo‘orea, Rarotonga; atolls and volcanic…",
              sizeLabel: "313 MB", sizeBytes: 328204288,
              url: URL(string: "https://archive.org/download/streetzim-east-polynesia/osm-east-polynesia-2026-11-13.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.mariana-islands", title: "Guam & the Northern Mariana Islands",
              detail: "Guam and the Northern Mariana Islands — Hagåtña, Tamuning, Dededo, Saipan, Tinian and Rota.",
              sizeLabel: "37 MB", sizeBytes: 38797312,
              url: URL(string: "https://archive.org/download/streetzim-mariana-islands/osm-mariana-islands-2026-11-13.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.himalayas", title: "Himalayas",
              detail: "The Himalayas, Karakoram, Hindu Kush, and Pamir — Nepal, Bhutan, Tibet, Sikkim, Ladakh, Kashmir, the Indus and Brahmaputra valleys.…",
              sizeLabel: "5.2 GB", sizeBytes: 5583457484,
              url: URL(string: "https://archive.org/download/streetzim-himalayas/osm-himalayas-2026-11-10b.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.horn-of-africa", title: "Horn of Africa",
              detail: "Ethiopia, Somalia, Eritrea, Djibouti, South Sudan & northern Kenya — Addis Ababa, Mogadishu, Asmara, Djibouti City, Juba; the Ethiopian…",
              sizeLabel: "1.6 GB", sizeBytes: 1717986918,
              url: URL(string: "https://archive.org/download/streetzim-horn-of-africa/osm-horn-of-africa-2026-10-26b.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.iberia", title: "Iberia",
              detail: "Spain, Portugal & Andorra — Madrid, Barcelona, Valencia, Seville, Lisbon, Porto; the Pyrenees, the Meseta, the Algarve, the Balearics.",
              sizeLabel: "4.9 GB", sizeBytes: 5261334937,
              url: URL(string: "https://archive.org/download/streetzim-iberia/osm-iberia-2026-10-26b.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.indonesia", title: "Indonesia & Timor-Leste",
              detail: "Indonesia and Timor-Leste — Jakarta, Surabaya, Bandung, Medan, Yogyakarta, Denpasar, Makassar and Dili; Java, Sumatra, Bali, Borneo…",
              sizeLabel: "2.8 GB", sizeBytes: 3006477107,
              url: URL(string: "https://archive.org/download/streetzim-indonesia/osm-indonesia-2026-11-14.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.korea-mongolia", title: "Korea & Mongolia",
              detail: "The Korean Peninsula and Mongolia — Seoul, Busan, Daegu, Incheon, Pyongyang, Ulaanbaatar, Darkhan; the Gobi, the Khangai mountains, the…",
              sizeLabel: "2.0 GB", sizeBytes: 2147483648,
              url: URL(string: "https://archive.org/download/streetzim-korea-mongolia/osm-korea-mongolia-2026-11-11b.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.madagascar-islands", title: "Madagascar & the Indian Ocean Islands",
              detail: "Madagascar, the Comoros, Mayotte, Réunion, Mauritius and the Seychelles — Antananarivo, Toamasina, Moroni, Mamoudzou, Saint-Denis, Port…",
              sizeLabel: "884 MB", sizeBytes: 926941184,
              url: URL(string: "https://archive.org/download/streetzim-madagascar-islands/osm-madagascar-islands-2026-11-14.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.malaysia-singapore-brunei", title: "Malaysia, Singapore & Brunei",
              detail: "Malaysia, Singapore and Brunei — Kuala Lumpur, Singapore, George Town, Johor Bahru, Malacca, Kota Kinabalu, Kuching and Bandar Seri Begawan.",
              sizeLabel: "805 MB", sizeBytes: 844103680,
              url: URL(string: "https://archive.org/download/streetzim-malaysia-singapore-brunei/osm-malaysia-singapore-brunei-2026-11-14.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.nordics", title: "Nordics",
              detail: "Norway, Sweden, Finland & Denmark — Oslo, Stockholm, Helsinki, Copenhagen, Bergen, Gothenburg; the fjords, Lapland, the Baltic archipelagos.",
              sizeLabel: "6.2 GB", sizeBytes: 6657199308,
              url: URL(string: "https://archive.org/download/streetzim-nordics/osm-nordics-2026-10-26b.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.north-africa", title: "North Africa",
              detail: "Morocco, Algeria, Tunisia, Libya, Mauritania & Western Sahara — Casablanca, Algiers, Tunis, Tripoli, Marrakesh, Fes; the Atlas mountains…",
              sizeLabel: "3.3 GB", sizeBytes: 3543348019,
              url: URL(string: "https://archive.org/download/streetzim-north-africa/osm-north-africa-2026-11-10.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.pacific-islands", title: "Pacific Islands",
              detail: "Papua New Guinea, Fiji, Solomon Islands, Vanuatu, New Caledonia, Palau, Micronesia, the Marshall Islands, Nauru, Tuvalu, and Kiribati’s…",
              sizeLabel: "769 MB", sizeBytes: 806354944,
              url: URL(string: "https://archive.org/download/streetzim-pacific-islands/osm-pacific-islands-2026-10-26b.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.paraguay-uruguay", title: "Paraguay & Uruguay",
              detail: "Paraguay and Uruguay — Asunción, Ciudad del Este, Encarnación, Montevideo, Punta del Este and Colonia del Sacramento.",
              sizeLabel: "483 MB", sizeBytes: 506462208,
              url: URL(string: "https://archive.org/download/streetzim-paraguay-uruguay/osm-paraguay-uruguay-2026-11-14.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.carpathians", title: "Romania, Hungary & Bulgaria",
              detail: "Romania, Hungary & Bulgaria — Bucharest, Budapest, Sofia, Cluj-Napoca, Plovdiv, Timișoara; the Carpathians, the Danube delta, the Black Sea…",
              sizeLabel: "2.0 GB", sizeBytes: 2147483648,
              url: URL(string: "https://archive.org/download/streetzim-carpathians/osm-carpathians-2026-10-26b.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.west-polynesia", title: "Samoa & Tonga",
              detail: "Samoa, American Samoa, Tonga, Niue, Tokelau, and Wallis and Futuna — Apia, Pago Pago, Nukuʻalofa, Alofi and Mata-Utu; Upolu, Savaiʻi…",
              sizeLabel: "80 MB", sizeBytes: 83886080,
              url: URL(string: "https://archive.org/download/streetzim-west-polynesia/osm-west-polynesia-2026-11-13.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.southern-africa", title: "Southern Africa",
              detail: "South Africa, Namibia, Botswana, Zimbabwe, Mozambique, Zambia, Malawi, Lesotho, and Eswatini — Johannesburg, Cape Town, Durban, Pretoria…",
              sizeLabel: "2.3 GB", sizeBytes: 2469606195,
              url: URL(string: "https://archive.org/download/streetzim-southern-africa/osm-southern-africa-2026-10-26b.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.sri-lanka-maldives", title: "Sri Lanka & the Maldives",
              detail: "Sri Lanka and the Maldives — Colombo, Kandy, Galle, Jaffna, Trincomalee, Anuradhapura and Malé; the hill country, Sigiriya and the atolls.",
              sizeLabel: "284 MB", sizeBytes: 297795584,
              url: URL(string: "https://archive.org/download/streetzim-sri-lanka-maldives/osm-sri-lanka-maldives-2026-11-13.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.guianas", title: "The Guianas",
              detail: "Guyana, Suriname and French Guiana — Georgetown, Paramaribo, Cayenne and Kourou; Kaieteur Falls and the rainforest of the Guiana Shield.",
              sizeLabel: "224 MB", sizeBytes: 234881024,
              url: URL(string: "https://archive.org/download/streetzim-guianas/osm-guianas-2026-11-13.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.west-africa", title: "West Africa",
              detail: "Nigeria, Ghana, Côte d'Ivoire, Senegal, Mali, Burkina Faso, Guinea, Benin, Togo, Sierra Leone, Liberia, and Niger — Lagos, Accra, Abidjan…",
              sizeLabel: "2.5 GB", sizeBytes: 2684354560,
              url: URL(string: "https://archive.org/download/streetzim-west-africa/osm-west-africa-2026-10-26b.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.west-asia", title: "West Asia",
              detail: "Turkey, Syria, Lebanon, Israel, Palestine, Jordan, Iraq, Iran, Kuwait, Saudi Arabia, Bahrain, Qatar, UAE, Oman, Yemen, and parts of Egypt…",
              sizeLabel: "9.4 GB", sizeBytes: 10093173145,
              url: URL(string: "https://archive.org/download/streetzim-west-asia/osm-west-asia-2026-11-11.zim")!,
              kind: .map, tier: "Multi-country regions"),
        .init(id: "map.argentina", title: "Argentina",
              detail: "Argentina — Buenos Aires, Córdoba, Rosario, Mendoza, Bariloche, the Pampas, the Andes, Patagonia, and Tierra del Fuego.",
              sizeLabel: "1.8 GB", sizeBytes: 1932735283,
              url: URL(string: "https://archive.org/download/streetzim-argentina/osm-argentina-2026-11-14.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.australia", title: "Australia",
              detail: "Australia — Sydney, Melbourne, Brisbane, Perth, Adelaide, Hobart, Darwin and Canberra; the Great Barrier Reef, Uluru and the Outback.",
              sizeLabel: "6.1 GB", sizeBytes: 6549825126,
              url: URL(string: "https://archive.org/download/streetzim-australia/osm-australia-2026-11-14.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.bahrain", title: "Bahrain",
              detail: "Bahrain — Manama, Muharraq, Riffa, Isa Town, the King Fahd Causeway and the Hawar Islands; search a street or shop sign with a photo.",
              sizeLabel: "46 MB", sizeBytes: 48234496,
              url: URL(string: "https://archive.org/download/streetzim-bahrain/osm-bahrain-2026-11-09b.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.bangladesh", title: "Bangladesh",
              detail: "Bangladesh — Dhaka, Chittagong, Khulna, Rajshahi, Sylhet and Cox’s Bazar; the Sundarbans and the Ganges–Brahmaputra delta.",
              sizeLabel: "571 MB", sizeBytes: 598736896,
              url: URL(string: "https://archive.org/download/streetzim-bangladesh/osm-bangladesh-2026-11-14.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.belarus", title: "Belarus",
              detail: "Belarus — Minsk, Gomel, Mogilev, Vitebsk, Grodno and Brest; the Belovezhskaya Pushcha forest and the Polesia marshes.",
              sizeLabel: "727 MB", sizeBytes: 762314752,
              url: URL(string: "https://archive.org/download/streetzim-belarus/osm-belarus-2026-11-13.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.bermuda", title: "Bermuda",
              detail: "Bermuda — Hamilton, St. George’s and the Royal Naval Dockyard, the island’s parishes and its pink-sand beaches.",
              sizeLabel: "29 MB", sizeBytes: 30408704,
              url: URL(string: "https://archive.org/download/streetzim-bermuda/osm-bermuda-2026-11-13.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.bolivia", title: "Bolivia",
              detail: "Bolivia — La Paz, El Alto, Santa Cruz, Cochabamba, Sucre and Potosí; Lake Titicaca and the Salar de Uyuni.",
              sizeLabel: "661 MB", sizeBytes: 693108736,
              url: URL(string: "https://archive.org/download/streetzim-bolivia/osm-bolivia-2026-11-14.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.brazil", title: "Brazil",
              detail: "All of Brazil — São Paulo, Rio de Janeiro, Brasília, Salvador, Belo Horizonte, Fortaleza, Manaus, the Amazon, Pantanal, Iguaçu Falls, and…",
              sizeLabel: "11.8 GB", sizeBytes: 12670153523,
              url: URL(string: "https://archive.org/download/streetzim-brazil/osm-brazil-2026-10-28b.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.cabo-verde", title: "Cabo Verde",
              detail: "Cabo Verde — Praia, Mindelo, Santa Maria and the ten islands, from Santo Antão to Brava.",
              sizeLabel: "50 MB", sizeBytes: 52428800,
              url: URL(string: "https://archive.org/download/streetzim-cabo-verde/osm-cabo-verde-2026-11-13.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.chile", title: "Chile",
              detail: "Chile — Santiago, Valparaíso, Concepción, Antofagasta, La Serena and Punta Arenas; the Atacama, the Lake District, Patagonia and Easter…",
              sizeLabel: "1.5 GB", sizeBytes: 1610612736,
              url: URL(string: "https://archive.org/download/streetzim-chile/osm-chile-2026-11-16.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.colombia", title: "Colombia",
              detail: "Colombia — Bogotá, Medellín, Cali, Barranquilla, Cartagena and Bucaramanga; the Andes, the Caribbean coast and the Amazon.",
              sizeLabel: "1.3 GB", sizeBytes: 1395864371,
              url: URL(string: "https://archive.org/download/streetzim-colombia/osm-colombia-2026-11-16.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.ecuador", title: "Ecuador",
              detail: "Ecuador — Quito, Guayaquil, Cuenca, Manta and Baños; the Avenue of the Volcanoes, the Amazon and the Galápagos Islands.",
              sizeLabel: "407 MB", sizeBytes: 426770432,
              url: URL(string: "https://archive.org/download/streetzim-ecuador/osm-ecuador-2026-11-14.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.egypt", title: "Egypt",
              detail: "Egypt — Cairo, Alexandria, Giza, Luxor, Aswan, the Nile Valley, Sinai Peninsula, and the Red Sea coast.",
              sizeLabel: "1.1 GB", sizeBytes: 1181116006,
              url: URL(string: "https://archive.org/download/streetzim-egypt/osm-egypt-2026-11-10b.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.falklands", title: "Falkland Islands",
              detail: "The Falkland Islands — Stanley, Goose Green and the islands of East and West Falkland.",
              sizeLabel: "49 MB", sizeBytes: 51380224,
              url: URL(string: "https://archive.org/download/streetzim-falklands/osm-falklands-2026-11-13.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.faroe-islands", title: "Faroe Islands",
              detail: "The Faroe Islands — Tórshavn, Klaksvík, Runavík and the eighteen islands, their villages, tunnels and sea cliffs.",
              sizeLabel: "53 MB", sizeBytes: 55574528,
              url: URL(string: "https://archive.org/download/streetzim-faroe-islands/osm-faroe-islands-2026-11-13.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.france", title: "France",
              detail: "France — Paris, Lyon, Marseille, Toulouse, Bordeaux, Nice, Strasbourg; the Alps, the Pyrenees, the Loire and Rhône valleys, Corsica.",
              sizeLabel: "7.8 GB", sizeBytes: 8375186227,
              url: URL(string: "https://archive.org/download/streetzim-france/osm-france-2026-10-23b.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.germany", title: "Germany",
              detail: "Germany — Berlin, Hamburg, Munich, Cologne, Frankfurt, Stuttgart; the Rhine and Danube, the Black Forest, the Bavarian Alps, the Baltic and…",
              sizeLabel: "6.9 GB", sizeBytes: 7408818585,
              url: URL(string: "https://archive.org/download/streetzim-germany/osm-germany-2026-10-23b.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.greece", title: "Greece",
              detail: "Greece — Athens, Thessaloniki, Patras, Heraklion; the Peloponnese, Crete, the Cyclades and Dodecanese, Mount Olympus.",
              sizeLabel: "1.0 GB", sizeBytes: 1073741824,
              url: URL(string: "https://archive.org/download/streetzim-greece/osm-greece-2026-11-10b.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.greenland", title: "Greenland",
              detail: "Greenland — Nuuk, Sisimiut, Ilulissat, Qaqortoq and Tasiilaq; the ice sheet, the Ilulissat Icefjord and the fjords of the south.",
              sizeLabel: "3.3 GB", sizeBytes: 3543348019,
              url: URL(string: "https://archive.org/download/streetzim-greenland/osm-greenland-2026-11-13.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.iceland", title: "Iceland",
              detail: "Iceland — Reykjavík, Akureyri, the Ring Road, Þingvellir, Geysir, Gullfoss, Vík, Jökulsárlón, Snæfellsnes, the Westfjords, and Vatnajökull.",
              sizeLabel: "309 MB", sizeBytes: 324009984,
              url: URL(string: "https://archive.org/download/streetzim-iceland/osm-iceland-2026-10-26b.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.iran", title: "Iran",
              detail: "Iran — from the Caspian Sea to the Persian Gulf, including Tehran, Isfahan, Shiraz, and Mashhad.",
              sizeLabel: "2.0 GB", sizeBytes: 2147483648,
              url: URL(string: "https://archive.org/download/streetzim-iran/osm-iran-2026-11-10b.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.italy", title: "Italy",
              detail: "Italy — Rome, Milan, Naples, Turin, Florence, Venice, Bologna; the Alps and Dolomites, the Apennines, Sicily and Sardinia.",
              sizeLabel: "5.2 GB", sizeBytes: 5583457484,
              url: URL(string: "https://archive.org/download/streetzim-italy/osm-italy-2026-10-26b.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.japan", title: "Japan",
              detail: "Japan — all four main islands (Honshu, Hokkaido, Kyushu, Shikoku), Okinawa, and the Ryukyu archipelago. Tokyo, Osaka, Kyoto, Nagoya…",
              sizeLabel: "4.5 GB", sizeBytes: 4831838208,
              url: URL(string: "https://archive.org/download/streetzim-japan/osm-japan-2026-11-11b.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.malta", title: "Malta",
              detail: "Malta, Gozo and Comino — Valletta, Sliema, St Julian’s, Mdina, Victoria and the Three Cities.",
              sizeLabel: "55 MB", sizeBytes: 57671680,
              url: URL(string: "https://archive.org/download/streetzim-malta/osm-malta-2026-11-13.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.mexico", title: "Mexico",
              detail: "All of Mexico — Mexico City, Guadalajara, Monterrey, Puebla, Tijuana, Cancún and the Riviera Maya, Oaxaca, the Yucatán Peninsula, Baja…",
              sizeLabel: "4.0 GB", sizeBytes: 4294967296,
              url: URL(string: "https://archive.org/download/streetzim-mexico/osm-mexico-2026-10-27b.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.myanmar", title: "Myanmar",
              detail: "Myanmar — Yangon, Mandalay, Naypyidaw, Bagan, Mawlamyine and Inle Lake; the Irrawaddy valley and the Shan hills.",
              sizeLabel: "922 MB", sizeBytes: 966787072,
              url: URL(string: "https://archive.org/download/streetzim-myanmar/osm-myanmar-2026-11-14.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.new-zealand", title: "New Zealand",
              detail: "New Zealand — Auckland, Wellington, Christchurch, Hamilton, Dunedin and Queenstown; the Southern Alps, Fiordland and Rotorua.",
              sizeLabel: "962 MB", sizeBytes: 1008730112,
              url: URL(string: "https://archive.org/download/streetzim-new-zealand/osm-new-zealand-2026-11-14.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.peru", title: "Peru",
              detail: "Peru — Lima, Arequipa, Cusco, Trujillo, Iquitos and Puno; Machu Picchu, Lake Titicaca and the Sacred Valley.",
              sizeLabel: "1.0 GB", sizeBytes: 1073741824,
              url: URL(string: "https://archive.org/download/streetzim-peru/osm-peru-2026-11-16.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.philippines", title: "Philippines",
              detail: "The Philippines — Manila, Quezon City, Cebu, Davao, Iloilo, Baguio and Zamboanga; Luzon, the Visayas, Mindanao and Palawan.",
              sizeLabel: "1.1 GB", sizeBytes: 1181116006,
              url: URL(string: "https://archive.org/download/streetzim-philippines/osm-philippines-2026-11-17.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.poland", title: "Poland",
              detail: "Poland — Warsaw, Kraków, Łódź, Wrocław, Poznań, Gdańsk; the Baltic coast, the Masurian lakes, the Tatras.",
              sizeLabel: "3.0 GB", sizeBytes: 3221225472,
              url: URL(string: "https://archive.org/download/streetzim-poland/osm-poland-2026-10-23b.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.saint-helena", title: "Saint Helena, Ascension & Tristan da Cunha",
              detail: "Saint Helena, Ascension Island and Tristan da Cunha — Jamestown, Georgetown and Edinburgh of the Seven Seas.",
              sizeLabel: "185 MB", sizeBytes: 193986560,
              url: URL(string: "https://archive.org/download/streetzim-saint-helena/osm-saint-helena-2026-11-14.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.south-korea", title: "South Korea",
              detail: "South Korea — Seoul, Busan, Incheon, Daegu, Daejeon, Gwangju, Suwon, Jeju Island, the DMZ, Seoraksan, and Hallasan.",
              sizeLabel: "814 MB", sizeBytes: 853540864,
              url: URL(string: "https://archive.org/download/streetzim-south-korea/osm-south-korea-2026-11-11b.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.sudan", title: "Sudan",
              detail: "Sudan — Khartoum, Omdurman, Port Sudan, Kassala, El Obeid and Nyala; the meeting of the Blue and White Nile and the pyramids of Meroë.",
              sizeLabel: "919 MB", sizeBytes: 963641344,
              url: URL(string: "https://archive.org/download/streetzim-sudan/osm-sudan-2026-11-14.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.svalbard", title: "Svalbard",
              detail: "Svalbard and Jan Mayen — Longyearbyen, Barentsburg and Ny-Ålesund; Spitsbergen’s glaciers and fjords.",
              sizeLabel: "774 MB", sizeBytes: 811597824,
              url: URL(string: "https://archive.org/download/streetzim-svalbard/osm-svalbard-2026-11-13.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.switzerland", title: "Switzerland & the Alps",
              detail: "Switzerland and the surrounding Alps — Zürich, Geneva, Bern, Basel, Lausanne, Lucerne, Lugano, St. Moritz, Zermatt and the Matterhorn…",
              sizeLabel: "2.1 GB", sizeBytes: 2254857830,
              url: URL(string: "https://archive.org/download/streetzim-switzerland/osm-switzerland-2026-10-24b.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.switzerland-light", title: "Switzerland & the Alps (Light)",
              detail: "A smaller Switzerland for constrained devices and slow connections — same coverage and search as the full build, but without satellite…",
              sizeLabel: "1.3 GB", sizeBytes: 1395864371,
              url: URL(string: "https://archive.org/download/streetzim-switzerland-light/osm-switzerland-light-2026-11-07.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.sao-tome-principe", title: "São Tomé and Príncipe",
              detail: "São Tomé and Príncipe — São Tomé, Santo António and the two islands’ rainforests and beaches.",
              sizeLabel: "30 MB", sizeBytes: 31457280,
              url: URL(string: "https://archive.org/download/streetzim-sao-tome-principe/osm-sao-tome-principe-2026-11-13.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.taiwan", title: "Taiwan",
              detail: "Taiwan — Taipei, New Taipei, Taichung, Kaohsiung, Tainan, Taoyuan, Hsinchu, Keelung, Hualien; Taroko Gorge, Sun Moon Lake, Alishan, Yushan…",
              sizeLabel: "614 MB", sizeBytes: 643825664,
              url: URL(string: "https://archive.org/download/streetzim-taiwan/osm-taiwan-2026-11-10.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.thailand", title: "Thailand",
              detail: "Thailand — Bangkok, Chiang Mai, Phuket, Pattaya, Ayutthaya, Khon Kaen and Hat Yai, with the islands of the Andaman Sea and the Gulf of…",
              sizeLabel: "1.1 GB", sizeBytes: 1181116006,
              url: URL(string: "https://archive.org/download/streetzim-thailand/osm-thailand-2026-11-10.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.turkey", title: "Turkey",
              detail: "Turkey — Istanbul, Ankara, İzmir, Bursa, Antalya, Konya, Gaziantep, Trabzon, Cappadocia, Pamukkale, Ephesus, the Bosporus, the Aegean…",
              sizeLabel: "2.6 GB", sizeBytes: 2791728742,
              url: URL(string: "https://archive.org/download/streetzim-turkey/osm-turkey-2026-10-26b.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.ukraine", title: "Ukraine, Moldova & Western Russia",
              detail: "Ukraine and Moldova in full (including Crimea), plus the western Russian frontier — Volgograd, Rostov, Sochi, Krasnodar, the Black Sea…",
              sizeLabel: "3.1 GB", sizeBytes: 3328599654,
              url: URL(string: "https://archive.org/download/streetzim-ukraine/osm-ukraine-2026-11-10b.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.venezuela", title: "Venezuela",
              detail: "Venezuela — Caracas, Maracaibo, Valencia, Barquisimeto, Mérida and Ciudad Bolívar; Angel Falls, the Orinoco and Isla Margarita.",
              sizeLabel: "565 MB", sizeBytes: 592445440,
              url: URL(string: "https://archive.org/download/streetzim-venezuela/osm-venezuela-2026-11-14.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.vietnam", title: "Vietnam",
              detail: "Vietnam — Hanoi, Ho Chi Minh City, Da Nang, Hai Phong, Hue, Hoi An and Can Tho; Ha Long Bay and the Mekong Delta.",
              sizeLabel: "1.2 GB", sizeBytes: 1288490188,
              url: URL(string: "https://archive.org/download/streetzim-vietnam/osm-vietnam-2026-11-16.zim")!,
              kind: .map, tier: "Individual countries"),
        .init(id: "map.central-us", title: "Central US",
              detail: "The Mountain West and surrounds — Utah, Colorado, Wyoming, Montana, Idaho, Nevada, Arizona, and New Mexico. Salt Lake City, Denver…",
              sizeLabel: "5.0 GB", sizeBytes: 5368709120,
              url: URL(string: "https://archive.org/download/streetzim-central-us/osm-central-us-2026-10-27b.zim")!,
              kind: .map, tier: "United States — sub-regions"),
        .init(id: "map.east-coast-us", title: "East Coast US",
              detail: "U.S. East Coast from Maine to Florida — New York, Boston, Philadelphia, Washington D.C., Atlanta, Miami, and the entire Eastern Seaboard.",
              sizeLabel: "10.4 GB", sizeBytes: 11166914969,
              url: URL(string: "https://archive.org/download/streetzim-east-coast-us/osm-east-coast-us-2026-10-27b.zim")!,
              kind: .map, tier: "United States — sub-regions"),
        .init(id: "map.midwest-us", title: "Midwest United States",
              detail: "Ohio, Indiana, Illinois, Michigan, Wisconsin, Minnesota, Iowa, Missouri, North Dakota, South Dakota, Nebraska, and Kansas.",
              sizeLabel: "7.0 GB", sizeBytes: 7516192768,
              url: URL(string: "https://archive.org/download/streetzim-midwest-us/osm-midwest-us-2026-10-25b.zim")!,
              kind: .map, tier: "United States — sub-regions"),
        .init(id: "map.south-central-us", title: "South Central US",
              detail: "Texas, Oklahoma, Arkansas, Louisiana, Kentucky, Tennessee, Mississippi and Alabama — Houston, Dallas, San Antonio, Austin, Oklahoma City…",
              sizeLabel: "5.8 GB", sizeBytes: 6227702579,
              url: URL(string: "https://archive.org/download/streetzim-south-central-us/osm-south-central-us-2026-11-13.zim")!,
              kind: .map, tier: "United States — sub-regions"),
        .init(id: "map.west-coast-us", title: "West Coast US",
              detail: "U.S. West Coast: Washington, Oregon, and California — Seattle, Portland, San Francisco, Los Angeles, San Diego, and everything in between.",
              sizeLabel: "4.5 GB", sizeBytes: 4831838208,
              url: URL(string: "https://archive.org/download/streetzim-west-coast-us/osm-west-coast-us-2026-10-26b.zim")!,
              kind: .map, tier: "United States — sub-regions"),
        .init(id: "map.alaska", title: "Alaska",
              detail: "Alaska — Anchorage, Fairbanks, Juneau, Sitka, Ketchikan, Nome, Barrow; Denali, the Brooks Range, the Aleutians, the Inside Passage, Prince…",
              sizeLabel: "3.0 GB", sizeBytes: 3221225472,
              url: URL(string: "https://archive.org/download/streetzim-alaska/osm-alaska-2026-09-26.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.athens", title: "Athens",
              detail: "Athens — Athens and Piraeus: the Acropolis, Plaka and Monastiraki, Syntagma, Kolonaki, Exarchia and the port of Piraeus; search a street…",
              sizeLabel: "83 MB", sizeBytes: 87031808,
              url: URL(string: "https://archive.org/download/streetzim-athens/osm-athens-2026-11-09b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.atlantic-canada", title: "Atlantic Canada",
              detail: "New Brunswick, Nova Scotia, Prince Edward Island, and Newfoundland and Labrador — Halifax, St. John’s, Moncton, Saint John, Fredericton and…",
              sizeLabel: "1.0 GB", sizeBytes: 1073741824,
              url: URL(string: "https://archive.org/download/streetzim-atlantic-canada/osm-atlantic-canada-2026-11-16.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.british-columbia", title: "British Columbia",
              detail: "British Columbia — Vancouver, Victoria, Kelowna, Kamloops, Prince George and Whistler; the Coast Mountains, Vancouver Island and the…",
              sizeLabel: "2.2 GB", sizeBytes: 2362232012,
              url: URL(string: "https://archive.org/download/streetzim-british-columbia/osm-british-columbia-2026-11-16.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.cairo", title: "Cairo",
              detail: "Cairo — Cairo and Giza: Tahrir Square and the Egyptian Museum, Islamic Cairo and Al-Muizz Street, Khan el-Khalili, Zamalek, Heliopolis and…",
              sizeLabel: "109 MB", sizeBytes: 114294784,
              url: URL(string: "https://archive.org/download/streetzim-cairo/osm-cairo-2026-11-09b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.california", title: "California",
              detail: "All of California — from the Oregon border to Mexico, the Pacific coast to the Sierra Nevada.",
              sizeLabel: "2.7 GB", sizeBytes: 2899102924,
              url: URL(string: "https://archive.org/download/streetzim-california/osm-california-2026-10-26b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.canadian-prairies", title: "Canadian Prairies",
              detail: "Alberta, Saskatchewan and Manitoba — Calgary, Edmonton, Winnipeg, Saskatoon, Regina and Banff; the Rockies, the prairies and Churchill on…",
              sizeLabel: "1.7 GB", sizeBytes: 1825361100,
              url: URL(string: "https://archive.org/download/streetzim-canadian-prairies/osm-canadian-prairies-2026-11-16.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.chicago-metro", title: "Chicago Metro",
              detail: "Greater Chicago — the city and Cook, DuPage, Lake, Will, Kane, McHenry counties, plus northwest Indiana and southeast Wisconsin along Lake…",
              sizeLabel: "481 MB", sizeBytes: 504365056,
              url: URL(string: "https://archive.org/download/streetzim-chicago-metro/osm-chicago-metro-2026-10-25b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.colorado", title: "Colorado",
              detail: "The Rocky Mountain state — Denver, Aspen, Vail, Rocky Mountain National Park, and the Continental Divide.",
              sizeLabel: "834 MB", sizeBytes: 874512384,
              url: URL(string: "https://archive.org/download/streetzim-colorado/osm-colorado-2026-10-25b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.india-east", title: "East India",
              detail: "West Bengal, Bihar, Jharkhand and Odisha — Kolkata, Patna, Ranchi, Bhubaneswar, Cuttack, Puri, Gaya, Siliguri and Darjeeling; the Ganges…",
              sizeLabel: "1.1 GB", sizeBytes: 1181116006,
              url: URL(string: "https://archive.org/download/streetzim-india-east/osm-india-east-2026-11-05c.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.india-east-light", title: "East India (Light)",
              detail: "East India without satellite imagery and capped at zoom 13 — the same places in a smaller download, for slower connections and smaller…",
              sizeLabel: "573 MB", sizeBytes: 600834048,
              url: URL(string: "https://archive.org/download/streetzim-india-east-light/osm-india-east-light-2026-11-07b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.florida", title: "Florida",
              detail: "All of Florida — Miami, Orlando, Tampa, Jacksonville, St. Petersburg, Tallahassee, Fort Lauderdale; the Everglades, the Keys, Cape…",
              sizeLabel: "1.6 GB", sizeBytes: 1717986918,
              url: URL(string: "https://archive.org/download/streetzim-florida/osm-florida-2026-10-25b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.greater-la", title: "Greater Los Angeles",
              detail: "The Los Angeles metropolitan area — LA, Long Beach, Anaheim, Santa Monica, Pasadena, Riverside, San Bernardino, Orange County, and the…",
              sizeLabel: "660 MB", sizeBytes: 692060160,
              url: URL(string: "https://archive.org/download/streetzim-greater-la/osm-greater-la-2026-10-24b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.hawaii", title: "Hawaii",
              detail: "The Hawaiian Islands — Honolulu, Hilo, Kahului; O‘ahu, Maui, Hawai‘i (Big Island), Kaua‘i, Moloka‘i, and Lāna‘i; Mauna Kea, Mauna Loa…",
              sizeLabel: "137 MB", sizeBytes: 143654912,
              url: URL(string: "https://archive.org/download/streetzim-hawaii/osm-hawaii-2026-10-26b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.hispaniola", title: "Hispaniola",
              detail: "The Caribbean island of Hispaniola — Haiti and the Dominican Republic.",
              sizeLabel: "184 MB", sizeBytes: 192937984,
              url: URL(string: "https://archive.org/download/streetzim-hispaniola/osm-hispaniola-2026-10-26b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.hong-kong-macau", title: "Hong Kong & Macau",
              detail: "Hong Kong and Macau — Hong Kong Island, Kowloon, the New Territories, Lantau and the Macau Peninsula, Taipa and Coloane.",
              sizeLabel: "185 MB", sizeBytes: 193986560,
              url: URL(string: "https://archive.org/download/streetzim-hong-kong-macau/osm-hong-kong-macau-2026-11-13.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.kyiv", title: "Kyiv",
              detail: "Kyiv — Kyiv on both banks of the Dnipro: Maidan Nezalezhnosti, Khreshchatyk, St Sophia's, Podil, the Pechersk Lavra and the left bank…",
              sizeLabel: "78 MB", sizeBytes: 81788928,
              url: URL(string: "https://archive.org/download/streetzim-kyiv/osm-kyiv-2026-11-09b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.moscow", title: "Moscow",
              detail: "Moscow — Moscow inside the ring road: the Kremlin and Red Square, Tverskaya, Arbat, Zamoskvorechye, Sparrow Hills and Moscow State…",
              sizeLabel: "137 MB", sizeBytes: 143654912,
              url: URL(string: "https://archive.org/download/streetzim-moscow/osm-moscow-2026-11-09b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.nyc-metro", title: "New York Metro",
              detail: "The NYC tri-state metropolitan area — Manhattan, Brooklyn, Queens, the Bronx, Staten Island, Long Island, Westchester, northern New Jersey…",
              sizeLabel: "755 MB", sizeBytes: 791674880,
              url: URL(string: "https://archive.org/download/streetzim-nyc-metro/osm-nyc-metro-2026-10-24b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.new-york-state", title: "New York State",
              detail: "All of New York State — New York City, Albany, Buffalo, Rochester, Syracuse, Yonkers; Long Island, the Hudson Valley, the Catskills, the…",
              sizeLabel: "1.5 GB", sizeBytes: 1610612736,
              url: URL(string: "https://archive.org/download/streetzim-new-york-state/osm-new-york-state-2026-10-24b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.india-northeast", title: "Northeast India",
              detail: "Assam, Meghalaya, Arunachal Pradesh, Nagaland, Manipur, Mizoram, Tripura and Sikkim — Guwahati, Shillong, Gangtok, Itanagar, Kohima…",
              sizeLabel: "518 MB", sizeBytes: 543162368,
              url: URL(string: "https://archive.org/download/streetzim-india-northeast/osm-india-northeast-2026-11-05c.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.india-northeast-light", title: "Northeast India (Light)",
              detail: "Northeast India without satellite imagery and capped at zoom 13 — the same places in a smaller download, for slower connections and smaller…",
              sizeLabel: "314 MB", sizeBytes: 329252864,
              url: URL(string: "https://archive.org/download/streetzim-india-northeast-light/osm-india-northeast-light-2026-11-07b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.northern-canada", title: "Northern Canada",
              detail: "Yukon, the Northwest Territories and Nunavut — Whitehorse, Yellowknife, Iqaluit, Dawson City and Inuvik; the Arctic Archipelago and the…",
              sizeLabel: "8.8 GB", sizeBytes: 9448928051,
              url: URL(string: "https://archive.org/download/streetzim-northern-canada/osm-northern-canada-2026-11-14.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.india-northwest", title: "Northwest India",
              detail: "Delhi, Punjab, Haryana, Chandigarh, Rajasthan, Himachal Pradesh, Jammu & Kashmir and Ladakh — New Delhi, Jaipur, Amritsar, Ludhiana…",
              sizeLabel: "1.5 GB", sizeBytes: 1610612736,
              url: URL(string: "https://archive.org/download/streetzim-india-northwest/osm-india-northwest-2026-11-05c.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.india-northwest-light", title: "Northwest India (Light)",
              detail: "Northwest India without satellite imagery and capped at zoom 13 — the same places in a smaller download, for slower connections and smaller…",
              sizeLabel: "729 MB", sizeBytes: 764411904,
              url: URL(string: "https://archive.org/download/streetzim-india-northwest-light/osm-india-northwest-light-2026-11-07b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.ontario", title: "Ontario",
              detail: "Ontario — Toronto, Ottawa, Mississauga, Hamilton, London, Kingston and Thunder Bay; Niagara Falls, the Great Lakes and Algonquin Park.",
              sizeLabel: "1.9 GB", sizeBytes: 2040109465,
              url: URL(string: "https://archive.org/download/streetzim-ontario/osm-ontario-2026-11-16.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.osaka", title: "Osaka",
              detail: "Osaka — central Osaka: Umeda, Namba and Dotonbori, Shinsaibashi, Tennoji, Osaka Castle, Shin-Osaka and the bay; search a street sign or…",
              sizeLabel: "75 MB", sizeBytes: 78643200,
              url: URL(string: "https://archive.org/download/streetzim-osaka/osm-osaka-2026-11-09b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.quebec", title: "Quebec",
              detail: "Quebec — Montréal, Quebec City, Laval, Gatineau, Sherbrooke and Saguenay; the St. Lawrence, the Laurentians and the Gaspé Peninsula.",
              sizeLabel: "2.5 GB", sizeBytes: 2684354560,
              url: URL(string: "https://archive.org/download/streetzim-quebec/osm-quebec-2026-11-17.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.seoul", title: "Seoul",
              detail: "Seoul — Seoul: Gyeongbokgung and Insadong, Myeongdong, Itaewon, Hongdae, the Han River, Gangnam and Jamsil; search a street sign or shop…",
              sizeLabel: "111 MB", sizeBytes: 116391936,
              url: URL(string: "https://archive.org/download/streetzim-seoul/osm-seoul-2026-11-09b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.silicon-valley", title: "Silicon Valley",
              detail: "San Francisco Bay Area — San Francisco, Oakland, Palo Alto, Mountain View, Stanford, Cupertino, San Jose, and the Peninsula.",
              sizeLabel: "298 MB", sizeBytes: 312475648,
              url: URL(string: "https://archive.org/download/streetzim-silicon-valley/osm-silicon-valley-2026-10-24b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.india-south", title: "South India",
              detail: "Tamil Nadu, Kerala, Karnataka, Andhra Pradesh, Telangana and Puducherry, with Lakshadweep and the Andaman and Nicobar Islands — Chennai…",
              sizeLabel: "1.8 GB", sizeBytes: 1932735283,
              url: URL(string: "https://archive.org/download/streetzim-india-south/osm-india-south-2026-11-05c.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.india-south-light", title: "South India (Light)",
              detail: "South India without satellite imagery and capped at zoom 13 — the same places in a smaller download, for slower connections and smaller…",
              sizeLabel: "937 MB", sizeBytes: 982515712,
              url: URL(string: "https://archive.org/download/streetzim-india-south-light/osm-india-south-light-2026-11-07b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.taipei", title: "Taipei",
              detail: "Taipei — Taipei City and the heart of New Taipei: Ximending, Zhongshan, Xinyi and Taipei 101, Beitou, Tamsui, Banqiao, Xindian and…",
              sizeLabel: "120 MB", sizeBytes: 125829120,
              url: URL(string: "https://archive.org/download/streetzim-taipei/osm-taipei-2026-11-09b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.tehran", title: "Tehran",
              detail: "Tehran — Tehran city: Azadi Tower, the Grand Bazaar and Golestan Palace, Valiasr Street, Tajrish and the north, the University of Tehran…",
              sizeLabel: "69 MB", sizeBytes: 72351744,
              url: URL(string: "https://archive.org/download/streetzim-tehran/osm-tehran-2026-11-09b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.texas", title: "Texas",
              detail: "Texas, USA — from the Gulf Coast to the Rio Grande, including Houston, Dallas, San Antonio, Austin, Fort Worth, and El Paso.",
              sizeLabel: "2.5 GB", sizeBytes: 2684354560,
              url: URL(string: "https://archive.org/download/streetzim-texas/osm-texas-2026-10-26b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.carolinas", title: "The Carolinas",
              detail: "North and South Carolina — Charlotte, Raleigh, Durham, Greensboro, Winston-Salem, Columbia, Charleston, Myrtle Beach, Wilmington, and…",
              sizeLabel: "1.4 GB", sizeBytes: 1503238553,
              url: URL(string: "https://archive.org/download/streetzim-carolinas/osm-carolinas-2026-10-25b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.india-central", title: "Uttar Pradesh & Central India",
              detail: "Uttar Pradesh, Uttarakhand, Madhya Pradesh and Chhattisgarh — Lucknow, Kanpur, Varanasi, Agra and the Taj Mahal, Prayagraj, Dehradun…",
              sizeLabel: "1.7 GB", sizeBytes: 1825361100,
              url: URL(string: "https://archive.org/download/streetzim-india-central/osm-india-central-2026-11-05c.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.india-central-light", title: "Uttar Pradesh & Central India (Light)",
              detail: "Uttar Pradesh & Central India without satellite imagery and capped at zoom 13 — the same places in a smaller download, for slower…",
              sizeLabel: "833 MB", sizeBytes: 873463808,
              url: URL(string: "https://archive.org/download/streetzim-india-central-light/osm-india-central-light-2026-11-07b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.washington-dc", title: "Washington, D.C.",
              detail: "Washington, D.C. — the U.S. capital and surrounding metro area.",
              sizeLabel: "130 MB", sizeBytes: 136314880,
              url: URL(string: "https://archive.org/download/streetzim-washington-dc/osm-washington-dc-2026-10-24b.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.india-west", title: "West India",
              detail: "Maharashtra, Gujarat, Goa, and Dadra and Nagar Haveli and Daman and Diu — Mumbai, Pune, Ahmedabad, Surat, Nagpur, Nashik, Vadodara and…",
              sizeLabel: "1.0 GB", sizeBytes: 1073741824,
              url: URL(string: "https://archive.org/download/streetzim-india-west/osm-india-west-2026-11-05c.zim")!,
              kind: .map, tier: "States, cities & islands"),
        .init(id: "map.india-west-light", title: "West India (Light)",
              detail: "West India without satellite imagery and capped at zoom 13 — the same places in a smaller download, for slower connections and smaller…",
              sizeLabel: "541 MB", sizeBytes: 567279616,
              url: URL(string: "https://archive.org/download/streetzim-india-west-light/osm-india-west-light-2026-11-07b.zim")!,
              kind: .map, tier: "States, cities & islands"),
    ]
}
