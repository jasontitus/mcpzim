// SPDX-License-Identifier: MIT
//
// Streetzim prefix-chunked JSON geocoder. Keys, matches and ranks names the
// way streetzim's writer and map viewer do (StreetzimSearch.swift), so lookups
// return what the on-device map search would.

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
    /// The chunk key of `search-data/{key}.json` a name typed from its
    /// start is filed under: the writer's `prefix_key(norm(name)[:2])`
    /// (streetzim `cloud/search_shards.py`) and the viewer's `keyFor` —
    /// fold first (NFKD, drop combining marks, lowercase; see
    /// `StreetzimSearch.fold`), then `u<hex>` of a non-ASCII first code point,
    /// else two characters of `[a-z0-9_]` (anything else, and a non-ASCII
    /// second character, as `_`). So "École" is `ec`, "Zürich" `zu`,
    /// "İstanbul" `is`, "أحمد" `u627` (hamza folded off), "서울" `u1109`
    /// (Hangul decomposes to its leading jamo).
    ///
    /// Every streetzim writer has keyed folded text (the legacy
    /// `_prefix_key` folded too), so there is no raw-codepoint key to try:
    /// the "u<hex> of the accented letter" keys this used to compute named
    /// chunks no writer emits.
    public static func normalizePrefix(_ query: String) -> String {
        StreetzimSearch.wholeKey(query)
    }

    /// Chunk keys worth trying for a whole query. One: the writer's key
    /// (see `normalizePrefix`). Kept as a list for callers that iterate.
    public static func prefixCandidates(_ query: String) -> [String] {
        [normalizePrefix(query)]
    }

    /// The form names and queries are compared in: the writer's fold
    /// (`StreetzimSearch.fold`), so "Montreal" finds "Montréal", "ΑΘΗΝΑ"
    /// "Αθήνα" and "ｶﾞｿﾘﾝ" "ガソリン" exactly as the map viewer finds them.
    public static func matchKey(_ text: String) -> String {
        StreetzimSearch.fold(text)
    }

    /// True when two names are the same once folded.
    public static func sameName(_ a: String, _ b: String) -> Bool {
        matchKey(a) == matchKey(b)
    }

    /// Sub-bucket hash of a hash-split search leaf (`{leaf}-{hex}`): the
    /// writer's `sub_bucket_for_name` (streetzim `cloud/search_shards.py`),
    /// FNV-1a 32-bit over the UTF-8 bytes of the record's raw `n`, mod
    /// ``nBuckets`` (16, one hex digit per level). A level whose names
    /// collapsed into one bucket (>= 75 %) is split by record index instead,
    /// so only the first level is predictable. The viewer never computes it:
    /// it reads every leaf.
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

    /// `prioritizeSubChunkLeaves` for any mix of leaves: a leaf named
    /// `{parent}-{h}...` (a hash split under a key, or under a character leaf
    /// such as `un~n~i~o~n~p`) comes first when `h` is the bucket an exact
    /// name hashes to at that level (`-` only ever starts a hash suffix:
    /// keys, path tokens and ranges never contain one). Every leaf stays.
    public static func prioritizeHashLeaves(_ leaves: [String], query: String, nBuckets: Int = 16) -> [String] {
        guard leaves.count > 1, nBuckets > 0 else { return leaves }
        var variants: [String] = []
        for value in [query, query.capitalized, query.lowercased(), query.uppercased()]
        where !value.isEmpty && !variants.contains(value) {
            variants.append(value)
        }
        func firstBucket(_ leaf: String) -> Substring? {
            guard let dash = leaf.firstIndex(of: "-") else { return nil }
            return leaf[leaf.index(after: dash)...].split(separator: "-", maxSplits: 1).first
        }
        var out: [String] = []
        var taken = Set<String>()
        for v in variants {
            let bucket = String(subBucketFor(name: v, nBuckets: nBuckets), radix: 16)
            for leaf in leaves where firstBucket(leaf).map({ String($0) == bucket }) == true {
                if taken.insert(leaf).inserted { out.append(leaf) }
            }
        }
        for leaf in leaves where taken.insert(leaf).inserted { out.append(leaf) }
        return out
    }

    /// Expand a chunk key through the manifest the way the viewer does
    /// (`expandPrefix`): the chunk itself, its `sub_chunks`, or — for the
    /// trees old manifests shipped with an empty list — every leaf named
    /// under `key-` / `key~`. Unknown keys expand to nothing.
    public static func expandPrefix(_ prefix: String,
                                     manifest: [String: Any]) -> [String] {
        let m = StreetzimSearch.Manifest(json: manifest)
        var seen = Set<String>()
        var out: [String] = []
        m.expand(prefix, seen: &seen, into: &out)
        return out
    }

    /// Rank records for a query as the map viewer does (`_szFormsContain`
    /// to match, `_szTextScore` to score, `scoreResults` to order; no
    /// proximity, since there is no map view): a record matches when one of
    /// its names (`n`, `nn`, `nl`, `ln`; an admin area also `alt` and
    /// "<name> <type>" / "<type> of <name>", word by word) contains the
    /// folded query; it scores +11 per query word at a word start (+1
    /// inside one), +50 for an exact own name, +25 for a name starting with
    /// the query, plus a type bonus (admin 25, place 20, …), a place
    /// subtype bonus (city 200, county 80, town 30, …) and an admin_level
    /// bonus (country 200 … ward 15). Same name at the same point counts
    /// once, and an administrative area hides the place record at its
    /// point. Ties keep record order. An empty `kinds` set means "no
    /// filter", like `nil`; a non-positive `limit` returns nothing.
    public static func rank(records: [[String: Any]], query: String, limit: Int, kinds: Set<String>? = nil) -> [Place] {
        let q = StreetzimSearch.Query(query)
        if q.bytes.isEmpty || limit <= 0 { return [] }
        let filtered = records.filter { rec in
            guard let name = rec["n"] as? String, !name.isEmpty else { return false }
            if let wanted = kinds, !wanted.isEmpty, !wanted.contains((rec["t"] as? String) ?? "") { return false }
            return StreetzimSearch.formsContain(rec, q)
        }
        return StreetzimSearch.rank(filtered, q, limit: limit).map { place(filtered[$0.index]) }
    }

    /// A search record as a `Place`.
    static func place(_ rec: [String: Any]) -> Place {
        Place(
            name: (rec["n"] as? String) ?? "",
            kind: (rec["t"] as? String) ?? "",
            lat: StreetzimSearch.doubleValue(rec["a"]) ?? 0,
            lon: StreetzimSearch.doubleValue(rec["o"]) ?? 0,
            subtype: (rec["s"] as? String) ?? "",
            location: (rec["l"] as? String) ?? "",
            wiki: rec["w"] as? String,
            wikidata: rec["q"] as? String,
            website: Self.nonEmpty(rec["ws"] as? String),
            phone: Self.nonEmpty(rec["p"] as? String),
            brand: Self.nonEmpty(rec["brand"] as? String)
        )
    }

    /// Collapse an empty string to nil so optional Place fields stay nil
    /// when the record didn't carry the tag.
    static func nonEmpty(_ s: String?) -> String? {
        guard let s, !s.isEmpty else { return nil }
        return s
    }
}
