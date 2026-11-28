// SPDX-License-Identifier: MIT
//
// Streetzim prefix-chunked JSON geocoder. Mirrors the viewer's `_queryPlaces`
// normalization so lookups return exactly what the on-device UI would.

import Foundation

public struct Place: Equatable, Sendable {
    public let name: String
    public let kind: String   // "addr" | "place" | "poi" | ...
    public let lat: Double
    public let lon: Double
    public let subtype: String
    public let location: String
    /// OSM `wikipedia=` tag (e.g. `"en:Lincoln_Memorial"`). Present on
    /// streetzims built with generator commit a485ce3 or newer.
    public let wiki: String?
    /// OSM `wikidata=` tag (e.g. `"Q162458"`).
    public let wikidata: String?
    /// Overture-places enrichment fields (streetzim `--overture-places`).
    /// Each is independent — a record may carry a phone with no website,
    /// or a brand with neither. Surfaced as `ws` / `p` / `brand` in the
    /// tool JSON so the iOS popup can render call/website chips.
    public let website: String?
    public let phone: String?
    public let brand: String?

    public init(
        name: String, kind: String, lat: Double, lon: Double,
        subtype: String = "", location: String = "",
        wiki: String? = nil, wikidata: String? = nil,
        website: String? = nil, phone: String? = nil, brand: String? = nil
    ) {
        self.name = name
        self.kind = kind
        self.lat = lat
        self.lon = lon
        self.subtype = subtype
        self.location = location
        self.wiki = wiki
        self.wikidata = wikidata
        self.website = website
        self.phone = phone
        self.brand = brand
    }
}

public enum Geocoder {
    /// Normalize a free-text query into the chunk key used to pick a
    /// `search-data/{prefix}.json` chunk. Must match the writer
    /// `_prefix_key` in streetzim/create_osm_zim.py and the JS viewer
    /// ``keyFor`` — Latin-leading queries get a 2-char ASCII-alnum
    /// prefix, non-ASCII leading queries bucket into
    /// ``"u" + lowercase hex of the first codepoint``.
    ///
    /// Before this split, all non-ASCII names collapsed into a single
    /// ``__.json`` chunk — 350 MB on Japan, 230 MB on Iran — which
    /// crashed Kiwix Desktop on "find". The non-ASCII bucket now spreads
    /// across one chunk per distinct leading codepoint.
    public static func normalizePrefix(_ query: String) -> String {
        // Work on Unicode scalars, not Characters: the writer keys on
        // codepoints, and a grapheme cluster can be a non-ASCII Character
        // whose FIRST scalar is ASCII — "İ".lowercased() is "i" + U+0307,
        // decomposed "é" is "e" + U+0301. Keying those as "u69" / "u65"
        // names buckets no writer ever emits, so "İstanbul" could not be
        // geocoded at all.
        // Precompose first: the writer keys precomposed text, so decomposed
        // input ("Ae\u{301}roport") must key like "Aéroport" ("a_").
        let scalars = Array(
            query.precomposedStringWithCanonicalMapping.lowercased()
                .replacingOccurrences(of: " ", with: "_")
                .unicodeScalars.prefix(2))
        guard let s0 = scalars.first else { return "__" }
        // Non-ASCII → codepoint hex bucket (matches writer _prefix_key).
        if !s0.isASCII { return "u" + String(s0.value, radix: 16) }
        // ASCII path: [a-z0-9_] kept; anything else (incl. a non-ASCII
        // second scalar) → '_'.
        func asciiNorm(_ u: Unicode.Scalar) -> Character {
            let v = u.value
            if v == 0x5F || (v >= 0x30 && v <= 0x39) || (v >= 0x61 && v <= 0x7A) {
                return Character(u)
            }
            return "_"
        }
        return String([asciiNorm(s0), scalars.count > 1 ? asciiNorm(scalars[1]) : "_"])
    }

    /// Chunk keys worth trying for a query, most literal first. The writer
    /// strips diacritics before keying (NFKD), so "École" is filed under
    /// "ec" and "Zürich" under "zu" — but older builds, and scripts NFKD
    /// leaves alone, key on the raw codepoint. Trying both spellings costs
    /// one extra manifest lookup and makes the lookup independent of which
    /// writer produced the ZIM.
    public static func prefixCandidates(_ query: String) -> [String] {
        let literal = normalizePrefix(query)
        let folded = normalizePrefix(matchKey(query))
        return literal == folded ? [literal] : [literal, folded]
    }

    /// Case- and diacritic-insensitive form used to compare a typed or
    /// dictated name against record names: "Montreal" must find "Montréal",
    /// "Zurich" "Zürich". ASCII names (the bulk of every index) take the
    /// cheap path and only pay for `lowercased()`.
    public static func matchKey(_ text: String) -> String {
        let lower = text.lowercased()
        // Only scripts with diacritics to fold pay for folding: ASCII (the
        // bulk of every index) and e.g. CJK, Arabic or Hebrew names skip it.
        guard lower.unicodeScalars.contains(where: Self.isFoldable) else { return lower }
        return lower.folding(options: [.diacriticInsensitive], locale: nil)
    }

    /// Latin-1 Supplement through Cyrillic Supplement, combining marks, and
    /// Latin Extended Additional / Greek Extended.
    @inline(__always) private static func isFoldable(_ u: Unicode.Scalar) -> Bool {
        let v = u.value
        return (v >= 0xC0 && v <= 0x52F) || (v >= 0x1E00 && v <= 0x1FFF)
    }

    /// True when two names are the same ignoring case and diacritics.
    public static func sameName(_ a: String, _ b: String) -> Bool {
        matchKey(a) == matchKey(b)
    }

    /// Sub-bucket hash used when a search-data chunk was split into
    /// `{prefix}-{hex}` sub-files during repackage. Must match the
    /// writer (`cloud/repackage_zim._sub_bucket_for_name`) and JS
    /// (`resources/viewer/index.html` `subBucketFor`). FNV-1a 32-bit
    /// over the UTF-8 bytes; result mod ``nBuckets``.
    public static func subBucketFor(name: String, nBuckets: Int = 16) -> Int {
        var h: UInt32 = 0x811C9DC5
        for b in name.utf8 {
            h ^= UInt32(b)
            h = h &* 0x01000193
        }
        // Take the modulo in UInt32 space before converting, so we never
        // rely on `Int(h)` being non-negative (it is on 64-bit Swift
        // today, but would break if the hash is ever widened to UInt64).
        precondition(nBuckets > 0, "nBuckets must be > 0")
        return Int(h % UInt32(nBuckets))
    }

    /// Put the hot-split branch most likely to contain an exact-name match
    /// first. StreetZIM's recursive splitter hashes the full record name at
    /// level one; if that branch is still too large, its deeper split falls
    /// back to index slicing (because every record in the branch necessarily
    /// has the same hash modulo 16). Consequently an exact query can narrow a
    /// 256-leaf prefix to one 16-leaf branch, but cannot safely pick one leaf
    /// inside that branch.
    ///
    /// The original order is preserved within every branch and all remaining
    /// leaves stay in the returned list. Callers therefore retain a complete
    /// substring-search fallback when no exact match is found. A few casing
    /// variants are tried because the hash is byte/case-sensitive while name
    /// matching is not (voice input often supplies all-lowercase text).
    public static func prioritizeSubChunkLeaves(
        _ leaves: [String], prefix: String, query: String,
        nBuckets: Int = 16
    ) -> [String] {
        guard leaves.count > 1, nBuckets > 0 else { return leaves }

        var variants: [String] = []
        var seenVariants = Set<String>()
        for value in [query, query.capitalized, query.lowercased(), query.uppercased()] {
            guard !value.isEmpty, seenVariants.insert(value).inserted else { continue }
            variants.append(value)
        }

        var prioritized: [String] = []
        var seenLeaves = Set<String>()
        for variant in variants {
            let bucket = String(subBucketFor(name: variant, nBuckets: nBuckets), radix: 16)
            let branch = "\(prefix)-\(bucket)"
            let branchPrefix = branch + "-"
            for leaf in leaves where leaf == branch || leaf.hasPrefix(branchPrefix) {
                if seenLeaves.insert(leaf).inserted { prioritized.append(leaf) }
            }
        }
        for leaf in leaves where seenLeaves.insert(leaf).inserted {
            prioritized.append(leaf)
        }
        return prioritized
    }

    /// Expand a query prefix through the manifest's ``sub_chunks``
    /// dictionary. Returns a list of actual chunk prefixes to fetch.
    /// When the query's prefix wasn't hot-split, returns a single-item
    /// list with that prefix unchanged; when it WAS split, returns the
    /// sub-bucket list the writer emitted (so callers fetch every
    /// sub-file to cover all possible hits for that query).
    public static func expandPrefix(_ prefix: String,
                                     manifest: [String: Any]) -> [String] {
        if let subs = (manifest["sub_chunks"] as? [String: [String]])?[prefix] {
            return subs
        }
        return [prefix]
    }

    /// Filter a decoded `search-data/{prefix}.json` chunk for records whose
    /// name contains `query` (case- and diacritic-insensitive). Score =
    /// earliest match index, then shortest name, then file order — matching
    /// the Python implementation. An empty `kinds` set means "no filter",
    /// like `nil`; a non-positive `limit` returns nothing.
    public static func rank(records: [[String: Any]], query: String, limit: Int, kinds: Set<String>? = nil) -> [Place] {
        let q = matchKey(query)
        if q.isEmpty || limit <= 0 { return [] }
        // Score first, build `Place`s only for the winners: a broad substring
        // query can match thousands of records and only `limit` survive the
        // sort — constructing a full Place (11 field extractions) per match
        // was the bulk of the per-query allocation.
        var scored: [(offset: Int, length: Int, index: Int)] = []
        for (i, rec) in records.enumerated() {
            guard let name = rec["n"] as? String, !name.isEmpty else { continue }
            let kind = (rec["t"] as? String) ?? ""
            if let wanted = kinds, !wanted.isEmpty, !wanted.contains(kind) { continue }
            let lower = matchKey(name)
            guard let range = lower.range(of: q) else { continue }
            scored.append((
                offset: lower.distance(from: lower.startIndex, to: range.lowerBound),
                length: name.count,
                index: i
            ))
        }
        scored.sort { a, b in
            if a.offset != b.offset { return a.offset < b.offset }
            if a.length != b.length { return a.length < b.length }
            // `sort` is not stable; without this, equal names ("Main Street"
            // in several towns) come back in a different order run to run.
            return a.index < b.index
        }
        return scored.prefix(limit).map { entry in
            let rec = records[entry.index]
            return Place(
                name: (rec["n"] as? String) ?? "",
                kind: (rec["t"] as? String) ?? "",
                lat: (rec["a"] as? Double) ?? 0,
                lon: (rec["o"] as? Double) ?? 0,
                subtype: (rec["s"] as? String) ?? "",
                location: (rec["l"] as? String) ?? "",
                wiki: rec["w"] as? String,
                wikidata: rec["q"] as? String,
                website: Self.nonEmpty(rec["ws"] as? String),
                phone: Self.nonEmpty(rec["p"] as? String),
                brand: Self.nonEmpty(rec["brand"] as? String)
            )
        }
    }

    /// Collapse an empty string to nil so optional Place fields stay nil
    /// when the record didn't carry the tag.
    static func nonEmpty(_ s: String?) -> String? {
        guard let s, !s.isEmpty else { return nil }
        return s
    }
}
