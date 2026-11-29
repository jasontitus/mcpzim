// SPDX-License-Identifier: MIT
//
// The streetzim search contract, reader side: how a name is folded and keyed,
// which `search-data/` leaves hold what a query can match, and how the map
// viewer matches and ranks records. Ported from streetzim's writer
// (`cloud/search_shards.py`: `norm`, `words`, `prefix_key`) and its viewer
// (`resources/viewer/src/index/300-search.js`: `SEARCH_SHARDS`, `getPrefixes`,
// `_szFormsContain`, `_szTextScore`, `scoreResults`), and checked against both
// by `StreetzimSearchParityTests` (tables generated from streetzim itself by
// `tests/fixtures/streetzim/search_generate.py`). See
// docs/STREETZIM_CONSUMPTION.md, "Search contract".

import Foundation

public enum StreetzimSearch {

    // MARK: - Fold (writer `norm`, viewer `SEARCH_SHARDS.fold`)

    /// NFKD, drop every scalar whose canonical combining class is not 0,
    /// lowercase (with Python's Final_Sigma rule). Every published index was
    /// keyed with exactly this; names, queries, keys and leaf paths all go
    /// through it. Not "strip every mark": Indic vowel signs and Thai vowels
    /// are class-0 marks and stay. Not Foundation's diacritic folding either,
    /// which leaves "أ" and "が" alone and maps "ø" to "o"; the writer does the
    /// opposite of both.
    public static func fold(_ text: String) -> String {
        var ascii = true
        for b in text.utf8 where b >= 0x80 { ascii = false; break }
        if ascii { return text.lowercased() }
        var buf: [UInt8] = []
        foldUTF8(text, into: &buf)
        return String(decoding: buf, as: UTF8.self)
    }

    /// `fold` as UTF-8 into a reusable buffer (cleared first): the form the
    /// matcher compares, without building a String per record name.
    ///
    /// Scalar by scalar: NFKD's canonical reordering only permutes marks of
    /// class != 0, which the fold drops, and lowercasing is context-free but
    /// for final sigma, so the fold of a string is the concatenation of its
    /// scalars' folds (memoized); a string holding a capital sigma takes the
    /// whole-string path for its context rule.
    static func foldUTF8(_ text: String, into buf: inout [UInt8]) {
        buf.removeAll(keepingCapacity: true)
        var sigma = false
        decompositions.withLock { memo in
            for s in text.unicodeScalars {
                let v = s.value
                if v < 0x80 {
                    buf.append(v >= 0x41 && v <= 0x5A ? UInt8(v + 32) : UInt8(v))
                } else if v >= 0x4E00 && v <= 0x9FFF {
                    // CJK ideographs are inert: their own 3 UTF-8 bytes.
                    buf.append(UInt8(0xE0 | (v >> 12)))
                    buf.append(UInt8(0x80 | ((v >> 6) & 0x3F)))
                    buf.append(UInt8(0x80 | (v & 0x3F)))
                } else {
                    let f: ScalarFold
                    if let m = memo[v] { f = m } else { f = ScalarFold(s); memo[v] = f }
                    if f.sigma { sigma = true; return }
                    buf.append(contentsOf: f.utf8)
                }
            }
        }
        if sigma {
            buf.removeAll(keepingCapacity: true)
            buf.append(contentsOf: foldWithContext(text).utf8)
        }
    }

    /// One scalar's fold: NFKD, class-0 scalars only, lowercased, as UTF-8.
    struct ScalarFold {
        let stripped: [Unicode.Scalar]
        let utf8: [UInt8]
        let sigma: Bool
        init(_ s: Unicode.Scalar) {
            stripped = String(Character(s)).decomposedStringWithCompatibilityMapping.unicodeScalars
                .filter { $0.properties.canonicalCombiningClass.rawValue == 0 }
            sigma = stripped.contains { $0.value == 0x3A3 }
            var out = String.UnicodeScalarView()
            for c in stripped { out.append(contentsOf: c.properties.lowercaseMapping.unicodeScalars) }
            utf8 = Array(String(out).utf8)
        }
    }

    /// The whole-string fold with Python's final-sigma context.
    private static func foldWithContext(_ text: String) -> String {
        var kept: [Unicode.Scalar] = []
        decompositions.withLock { memo in
            for s in text.unicodeScalars {
                let f: ScalarFold
                if let m = memo[s.value] { f = m } else { f = ScalarFold(s); memo[s.value] = f }
                kept.append(contentsOf: s.value < 0x80 ? [s] : f.stripped)
            }
        }
        var out = String.UnicodeScalarView()
        for (i, s) in kept.enumerated() {
            if s.value == 0x3A3 {
                out.append(finalSigma(kept, i) ? "\u{3C2}" : "\u{3C3}")
            } else {
                out.append(contentsOf: s.properties.lowercaseMapping.unicodeScalars)
            }
        }
        return String(out)
    }

    /// Code point → its fold (`ScalarFold`). Grows with the distinct
    /// non-ASCII code points seen, a few thousand in practice.
    private static let decompositions = Locked<[UInt32: ScalarFold]>([:])

    /// Python's `str.lower` maps U+03A3 to final ς when a cased letter
    /// precedes it (case-ignorables skipped) and none follows. Swift's
    /// `lowercased()` has no context rule, so "ΟΔΟΣ" would fold to "οδοσ"
    /// and miss "Οδός" ("οδος").
    private static func finalSigma(_ s: [Unicode.Scalar], _ i: Int) -> Bool {
        var j = i - 1
        while j >= 0 && s[j].properties.isCaseIgnorable { j -= 1 }
        guard j >= 0, s[j].properties.isCased else { return false }
        j = i + 1
        while j < s.count && s[j].properties.isCaseIgnorable { j += 1 }
        return j == s.count || !s[j].properties.isCased
    }

    // MARK: - Words and keys

    @inline(__always) static func isAlnum(_ s: Unicode.Scalar) -> Bool {
        switch s.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter,
             .decimalNumber, .letterNumber, .otherNumber:
            return true
        default:
            return false
        }
    }

    @inline(__always) static func isMark(_ s: Unicode.Scalar) -> Bool {
        switch s.properties.generalCategory {
        case .nonspacingMark, .spacingMark, .enclosingMark: return true
        default: return false
        }
    }

    /// The writer's `words(folded, rule)`: every word, any length. Rule 1
    /// (manifests without `word_rule`, every ZIM before 2026-10): a run of
    /// letters and digits. Rule 2: marks continue a word but never start one.
    public static func words(_ folded: String, rule: Int) -> [String] {
        var out: [String] = []
        var cur = String.UnicodeScalarView()
        var inWord = false
        for s in folded.unicodeScalars {
            if isAlnum(s) || (rule == 2 && inWord && isMark(s)) {
                cur.append(s)
                inWord = true
            } else if inWord {
                out.append(String(cur))
                cur = String.UnicodeScalarView()
                inWord = false
            }
        }
        if inWord { out.append(String(cur)) }
        return out
    }

    /// The words the viewer keys a query by (`SEARCH_SHARDS.words`): the
    /// writer's words of 2+ code points under rule 2, of 2+ UTF-16 units
    /// under rule 1 (the old split, kept byte for byte).
    public static func queryWords(_ folded: String, rule: Int) -> [String] {
        words(folded, rule: rule).filter {
            rule == 2 ? $0.unicodeScalars.count >= 2 : $0.utf16.count >= 2
        }
    }

    /// The chunk key of an already-folded word (viewer `keyFor`, writer
    /// `prefix_key`): `u<hex>` of a non-ASCII first code point, else two
    /// characters with anything but `[a-z0-9_]` (and a non-ASCII second
    /// character) as `_`, padded with `_`.
    public static func keyFor(folded word: String) -> String {
        var it = word.unicodeScalars.makeIterator()
        guard let c0 = it.next() else { return "__" }
        if !c0.isASCII { return "u" + String(c0.value, radix: 16) }
        func asciiNorm(_ u: Unicode.Scalar) -> Character {
            let v = u.value
            return v == 0x5F || (v >= 0x30 && v <= 0x39) || (v >= 0x61 && v <= 0x7A)
                ? Character(u) : "_"
        }
        guard let c1 = it.next() else { return String([asciiNorm(c0), "_"]) }
        return String([asciiNorm(c0), c1.isASCII ? asciiNorm(c1) : "_"])
    }

    /// The key the writer files a whole name under (`prefix_key(norm(n)[:2])`),
    /// which is also the key of a query typed from the name's start.
    public static func wholeKey(_ text: String) -> String {
        keyFor(folded: underscored(fold(text)))
    }

    /// Spaces to `_`, as the viewer folds a whole query (`/\s/g`).
    static func underscored(_ folded: String) -> String {
        var v = String.UnicodeScalarView()
        for s in folded.unicodeScalars { v.append(isJSSpace(s) ? "_" : s) }
        return String(v)
    }

    /// JavaScript's `\s`.
    @inline(__always) static func isJSSpace(_ s: Unicode.Scalar) -> Bool {
        switch s.value {
        case 0x09...0x0D, 0x20, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F,
             0x3000, 0xFEFF:
            return true
        default:
            return false
        }
    }

    // MARK: - Leaf paths (writer `token_for`, viewer `pathTokens`/`pathsFor`)

    static func tokenFor(_ s: Unicode.Scalar) -> String {
        if s.value >= 128 { return "u" + String(s.value, radix: 16) }
        let v = s.value
        let alnum = (v >= 0x30 && v <= 0x39) || (v >= 0x61 && v <= 0x7A)
        return alnum || v == 0x5F ? String(Character(s)) : "_"
    }

    /// Tokens of the code points after the prefix: a prefix starting with
    /// "u" consumed one code point, any other two. (Writer and viewer both
    /// test the first letter, so an ASCII prefix such as "un" paths from the
    /// word's second character too.)
    public static func pathTokens(prefix: String, word: String) -> [String] {
        let skip = prefix.hasPrefix("u") ? 1 : 2
        return word.unicodeScalars.dropFirst(skip).map(tokenFor)
    }

    static func tokenCp(_ tok: String) -> UInt32? {
        let u = Array(tok.unicodeScalars)
        if u.count == 1 { return u[0].value }
        if u.first == "u" { return UInt32(String(tok.dropFirst()), radix: 16) }
        return nil
    }

    /// A declared token covers a typed one when equal, or when it is a
    /// range `r<lo>.<hi>` (lowercase hex code points, inclusive) holding it.
    static func tokenMatches(_ decl: String, _ typed: String) -> Bool {
        if decl == typed { return true }
        guard decl.hasPrefix("r"), let dot = decl.firstIndex(of: ".") else { return false }
        let lo = decl[decl.index(after: decl.startIndex)..<dot]
        let hi = decl[decl.index(after: dot)...]
        func hex(_ s: Substring) -> UInt32? {
            guard !s.isEmpty, s.utf8.allSatisfy({ ($0 >= 0x30 && $0 <= 0x39) || ($0 >= 0x61 && $0 <= 0x66) })
            else { return nil }
            return UInt32(s, radix: 16)
        }
        guard let l = hex(lo), let h = hex(hi), let c = tokenCp(typed) else { return false }
        return l <= c && c <= h
    }

    static func isPrefix(_ a: [String], of b: [String], declaredFirst: Bool) -> Bool {
        guard a.count <= b.count else { return false }
        for i in 0..<a.count {
            if !(declaredFirst ? tokenMatches(a[i], b[i]) : tokenMatches(b[i], a[i])) { return false }
        }
        return true
    }

    /// The declared paths covering what was typed, in either direction.
    public static func pathsFor(declared: [String], typed: [String]) -> [String] {
        declared.filter { d in
            let p = d.isEmpty ? [] : d.components(separatedBy: "~")
            return isPrefix(p, of: typed, declaredFirst: true) || isPrefix(typed, of: p, declaredFirst: false)
        }
    }

    // MARK: - Manifest

    /// `search-data/manifest.json`, with the viewer's leaf resolution.
    public final class Manifest: @unchecked Sendable {
        public let chunks: [String: Int]
        public let subChunks: [String: [String]]
        public let charSplit: [String: [String]]
        public let charRanges: [String: [String]]
        /// `word_rule`; absent (every ZIM before 2026-10) means 1.
        public let wordRule: Int
        /// Leaf and sub_chunks names in code-point order: the order the
        /// writer inserted them, which the viewer's scans walk.
        private let chunkNames: [String]
        private let subChunkNames: [String]
        /// Every name with hash children below it, at any depth: a leaf
        /// split twice (`ca~r~e~s-3-a`, every first-level bucket split
        /// again) has no chunk named `ca~r~e~s-3`, so registering only the
        /// immediate parent (as the viewer's `_hashParents` does) left the
        /// character leaf `ca~r~e~s` unresolvable and the query found
        /// nothing. Deliberately better than the viewer here.
        private lazy var hashParents: Set<String> = {
            var p = Set<String>()
            for k in chunkNames {
                // From the last dash back, as deep as a hash split can go
                // (a malformed name with thousands of dashes must not cost
                // thousands of prefixes).
                var end = k.endIndex
                var levels = 0
                while levels < Self.maxExpandDepth,
                      let dash = k[k.startIndex..<end].lastIndex(of: "-"), dash > k.startIndex {
                    p.insert(String(k[..<dash]))
                    end = dash
                    levels += 1
                }
            }
            p.formUnion(subChunkNames)
            return p
        }()

        /// The writer splits at most 5 levels deep (`split_records_recursive`
        /// max_depth 5, plus the character path); a sub_chunks chain deeper
        /// than this is malformed and is not followed (it used to recurse
        /// until the stack overflowed).
        static let maxExpandDepth = 32
        private let lock = NSLock()

        public init(json: [String: Any]) {
            var chunks: [String: Int] = [:]
            for (k, v) in (json["chunks"] as? [String: Any]) ?? [:] {
                if let n = v as? Int { chunks[k] = n }
                else if let d = v as? Double, d.isFinite { chunks[k] = Int(max(-1e15, min(1e15, d))) }
                else { chunks[k] = 0 }
            }
            func lists(_ key: String) -> [String: [String]] {
                var out: [String: [String]] = [:]
                for (k, v) in (json[key] as? [String: Any]) ?? [:] {
                    if let a = v as? [Any] { out[k] = a.compactMap { $0 as? String } }
                }
                return out
            }
            self.chunks = chunks
            self.subChunks = lists("sub_chunks")
            self.charSplit = lists("char_split")
            self.charRanges = lists("char_ranges")
            self.wordRule = StreetzimSearch.intValue(json["word_rule"]) == 2 ? 2 : 1
            self.chunkNames = chunks.keys.sorted(by: Self.codePointOrder)
            self.subChunkNames = subChunks.keys.sorted(by: Self.codePointOrder)
        }

        public convenience init?(data: Data) {
            guard let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else { return nil }
            self.init(json: json)
        }

        static func codePointOrder(_ a: String, _ b: String) -> Bool {
            a.unicodeScalars.lexicographicallyPrecedes(b.unicodeScalars) { $0.value < $1.value }
        }

        public var isEmpty: Bool { chunks.isEmpty && subChunks.isEmpty }

        /// Names in `sorted` starting with `prefix` (contiguous in code-point order).
        private static func withPrefix(_ prefix: String, in sorted: [String]) -> ArraySlice<String> {
            var lo = 0, hi = sorted.count
            while lo < hi {
                let mid = (lo + hi) / 2
                if codePointOrder(sorted[mid], prefix) { lo = mid + 1 } else { hi = mid }
            }
            var end = lo
            while end < sorted.count && sorted[end].hasPrefix(prefix) { end += 1 }
            return sorted[lo..<end]
        }

        /// The viewer's `expandPrefix`: a leaf, its declared sub_chunks, or —
        /// for the trees old united-states/europe manifests shipped
        /// (`sub_chunks[prefix] = []`, fan-out one level down) — any
        /// sub_chunks / chunks name under `prefix-` or `prefix~`.
        public func expand(_ k: String, seen: inout Set<String>, into out: inout [String]) {
            expand(k, depth: 0, seen: &seen, into: &out)
        }

        private func expand(_ k: String, depth: Int, seen: inout Set<String>, into out: inout [String]) {
            guard depth <= Self.maxExpandDepth, seen.insert(k).inserted else { return }
            if chunks[k] != nil { out.append(k); return }
            if let direct = subChunks[k], !direct.isEmpty {
                for d in direct { expand(d, depth: depth + 1, seen: &seen, into: &out) }
                return
            }
            var found = false
            for sep in ["-", "~"] {
                for sk in Self.withPrefix(k + sep, in: subChunkNames) {
                    found = true
                    expand(sk, depth: depth + 1, seen: &seen, into: &out)
                }
            }
            if found { return }
            for sep in ["-", "~"] {
                for ck in Self.withPrefix(k + sep, in: chunkNames) where seen.insert(ck).inserted {
                    out.append(ck)
                }
            }
        }

        /// The viewer's `resolveLeaf`: a named leaf, or its hash children
        /// (`ca~r~p` → `ca~r~p-0…`, a later re-split keeps char paths).
        public func resolveLeaf(_ name: String) -> [String] {
            if chunks[name] != nil { return [name] }
            lock.lock()
            let isParent = hashParents.contains(name)
            lock.unlock()
            guard isParent else { return [] }
            var seen = Set<String>()
            var out: [String] = []
            expand(name, seen: &seen, into: &out)
            return out
        }

        func splitPaths(_ prefix: String) -> [String]? {
            if let p = charSplit[prefix] { return p }
            return charRanges[prefix]
        }

        /// The viewer's `SEARCH_SHARDS.leavesFor`: nil when the prefix is not
        /// split by character (read it whole), `[]` when no path holds the
        /// typed characters (no records), else the leaves of the covering
        /// paths, tier c, then p, then s, and a (addresses) only for a query
        /// with a digit and 4+ word characters (`addresses` overrides that
        /// rule: true when the caller asked for addresses).
        public func leavesFor(prefix: String, word: String, query: String,
                              addresses: Bool? = nil) -> [String]? {
            guard let cs = splitPaths(prefix), !cs.isEmpty else { return nil }
            let typed = StreetzimSearch.pathTokens(prefix: prefix, word: word)
            guard !typed.isEmpty else { return nil }
            let paths = StreetzimSearch.pathsFor(declared: cs, typed: typed)
            guard !paths.isEmpty else { return [] }
            var tiers = ["c", "p", "s"]
            let ascii = query.unicodeScalars.filter { $0.isASCII }
            let viewerRule = ascii.contains(where: { $0.value >= 0x30 && $0.value <= 0x39 })
                && ascii.filter({ $0.properties.isAlphabetic || ($0.value >= 0x30 && $0.value <= 0x39) || $0 == "_" }).count >= 4
            if addresses ?? viewerRule { tiers.append("a") }
            var out: [String] = []
            var seen = Set<String>()
            for t in tiers {
                for p in paths {
                    for leaf in resolveLeaf(prefix + "~" + p + "~" + t) where seen.insert(leaf).inserted {
                        out.append(leaf)
                    }
                }
            }
            return out
        }

        /// The viewer's `getPrefixes`: the leaves to read for `query`, in
        /// order — each query word's key, then the whole query's — and
        /// whether character targeting chose them (`targeted`; the viewer
        /// reads the whole prefixes again when targeted leaves give fewer
        /// than 5 results). `noTargeting`: every leaf of each prefix.
        /// `wholeNameOnly`: only the whole query's key.
        public func plan(query: String, noTargeting: Bool = false,
                         wholeNameOnly: Bool = false, addresses: Bool? = nil) -> (leaves: [String], targeted: Bool) {
            var seen = Set<String>()
            var out: [String] = []
            var targeted = false
            for g in groups(query: query, noTargeting: noTargeting, wholeNameOnly: wholeNameOnly,
                            addresses: addresses) {
                targeted = targeted || g.targeted
                for l in g.leaves where seen.insert(l).inserted { out.append(l) }
            }
            return (out, targeted)
        }

        /// One key's share of `plan`: the leaves of one query word (or of
        /// the whole query, `whole`), each expanded on its own (`plan`
        /// concatenates them, dropping repeats, which is the viewer's list).
        public struct Group: Sendable {
            public let key: String
            public let leaves: [String]
            /// Chosen by character path (a split prefix and a typed path).
            public let targeted: Bool
            public let whole: Bool
            /// A whole split prefix read untargeted: a 2-character word on a
            /// character-split prefix, or a pre-2026-09-16 hash fan-out.
            public var wholeSplitPrefix: Bool { !targeted && leaves.count > 1 }
        }

        public func groups(query: String, noTargeting: Bool = false, wholeNameOnly: Bool = false,
                           addresses: Bool? = nil) -> [Group] {
            let q = StreetzimSearch.fold(query)
            func group(_ word: String, whole: Bool) -> Group {
                let key = StreetzimSearch.keyFor(folded: word)
                if !noTargeting, let leaves = leavesFor(prefix: key, word: word, query: q, addresses: addresses) {
                    return Group(key: key, leaves: leaves, targeted: true, whole: whole)
                }
                var seen = Set<String>()
                var out: [String] = []
                expand(key, seen: &seen, into: &out)
                return Group(key: key, leaves: out, targeted: false, whole: whole)
            }
            var out: [Group] = []
            if !wholeNameOnly {
                for w in StreetzimSearch.queryWords(q, rule: wordRule) { out.append(group(w, whole: false)) }
            }
            out.append(group(StreetzimSearch.underscored(q), whole: true))
            return out
        }

        /// Reading priority of a leaf: places (`~c`), then plain chunks and
        /// POIs, then hash leaves, streets and addresses.
        static func tierRank(_ leaf: String) -> Int {
            guard let t = leaf.range(of: "~", options: .backwards) else {
                return leaf.contains("-") ? 3 : 1
            }
            switch leaf[t.upperBound...].prefix(1) {
            case "c": return 0
            case "p": return 2
            case "s": return 4
            default: return 5
            }
        }

        /// Whether a leaf holds place-like records only (tier c), which the
        /// viewer reads in full before any cap applies.
        static func isPlaceTier(_ leaf: String) -> Bool {
            guard let t = leaf.range(of: "~", options: .backwards) else { return false }
            let tier = leaf[t.upperBound...]
            return tier == "c" || tier.hasPrefix("c-")
        }
    }

    // MARK: - Matching and ranking (viewer `_szTextScore`, `scoreResults`)

    static let adminConnectors: Set<String> = ["of", "de", "du", "des", "del", "di", "la", "le", "the"]
    static let adminLevelBonus: [Int: Int] = [2: 200, 3: 150, 4: 120, 5: 100, 6: 80, 7: 60, 8: 40, 9: 15, 10: 10]
    static let typeBonus: [String: Int] = ["admin": 25, "place": 20, "airport": 15, "peak": 10, "park": 10,
                                           "water": 5, "poi": 5, "building": 3, "street": 0]
    static let placeSubBonus: [String: Int] = ["city": 200, "county": 80, "region": 60, "town": 30,
                                               "suburb": 10, "village": 8, "neighbourhood": 4]

    /// A compiled query: its fold and its whitespace-separated words, as
    /// UTF-8 bytes (substring tests on bytes are exact, unlike `String`'s
    /// grapheme-aware comparison, which would treat a folded Hangul syllable
    /// as one character).
    public struct Query: Sendable {
        public let raw: String
        public let folded: String
        let bytes: [UInt8]
        let words: [[UInt8]]
        let wordStrings: [String]
        /// `/\d/` on the fold: the viewer reads addresses only then.
        public let hasDigit: Bool

        public init(_ query: String) {
            raw = query
            folded = StreetzimSearch.fold(query)
            bytes = Array(folded.utf8)
            var ws: [String] = []
            var cur = String.UnicodeScalarView()
            for s in folded.unicodeScalars {
                if StreetzimSearch.isJSSpace(s) {
                    if !cur.isEmpty { ws.append(String(cur)); cur = String.UnicodeScalarView() }
                } else { cur.append(s) }
            }
            if !cur.isEmpty { ws.append(String(cur)) }
            wordStrings = ws
            words = ws.map { Array($0.utf8) }
            hasDigit = folded.utf8.contains { $0 >= 0x30 && $0 <= 0x39 }
        }
    }

    struct Form { let text: [UInt8]; let foreign: Bool }

    /// The normalized texts a record answers to (`_szSearchForms`): its
    /// names `n`, `nn`, `nl` (an admin area also its `alt`, and "<name>
    /// <type>" / "<type> of <name>"), then its names in other languages
    /// `ln`, which count as foreign: the reader is not a visitor in any of
    /// those languages, so an exact `ln` name earns no exact-match bonus.
    static func forms(_ rec: [String: Any]) -> [Form] {
        let admin = (rec["t"] as? String) == "admin"
        var label: [UInt8] = []
        if admin, let s = rec["s"] as? String, !s.isEmpty { label = Array(fold(s).utf8) }
        var out: [Form] = []
        func add(_ name: String, foreign: Bool) {
            let h = Array(fold(name).utf8)
            guard !h.isEmpty else { return }
            if foreign && out.contains(where: { $0.text == h }) { return }
            out.append(Form(text: h, foreign: foreign))
            if !label.isEmpty {
                out.append(Form(text: h + [0x20] + label, foreign: foreign))
                out.append(Form(text: label + Array(" of ".utf8) + h, foreign: foreign))
            }
        }
        add((rec["n"] as? String) ?? "", foreign: false)
        for k in ["nn", "nl"] {
            if let v = rec[k] as? String, !v.isEmpty { add(v, foreign: false) }
        }
        if admin, let alt = rec["alt"] as? [Any] {
            for a in alt { add((a as? String) ?? "", foreign: false) }
        }
        if let ln = rec["ln"] as? [String: Any] {
            var seen = Set<String>()
            for k in ln.keys.sorted() {
                guard let v = ln[k] as? String, !v.isEmpty, seen.insert(v).inserted else { continue }
                add(v, foreign: true)
            }
        }
        return out
    }

    /// Every name of a record (writer `record_names`): `n`, `nn`, `nl`,
    /// `alt`, then `ln` values.
    public static func recordNames(_ rec: [String: Any]) -> [String] {
        var names = [(rec["n"] as? String) ?? ""]
        for k in ["nn", "nl"] { if let v = rec[k] as? String, !v.isEmpty { names.append(v) } }
        if let alt = rec["alt"] as? [Any] { names += alt.compactMap { $0 as? String } }
        if let ln = rec["ln"] as? [String: Any] {
            for k in ln.keys.sorted() {
                if let v = ln[k] as? String, !v.isEmpty, !names.contains(v) { names.append(v) }
            }
        }
        return names
    }

    @inline(__always) static func find(_ needle: [UInt8], in hay: [UInt8]) -> Int? {
        if needle.isEmpty { return 0 }
        guard needle.count <= hay.count else { return nil }
        let first = needle[0]
        var i = 0
        let last = hay.count - needle.count
        while i <= last {
            if hay[i] == first {
                var j = 1
                while j < needle.count && hay[i + j] == needle[j] { j += 1 }
                if j == needle.count { return i }
            }
            i += 1
        }
        return nil
    }

    /// `_szWordsScore`: every query word must appear (+11 at a word start,
    /// +1 inside one); an admin area may skip the connector words but must
    /// match one other.
    static func wordsScore(_ name: [UInt8], _ q: Query, admin: Bool) -> Int {
        var score = 0, real = 0
        for (i, w) in q.words.enumerated() {
            let connector = admin && adminConnectors.contains(q.wordStrings[i])
            guard let pos = find(w, in: name) else {
                if connector { continue }
                return -1
            }
            if !connector { real += 1 }
            if pos == 0 || name[pos - 1] == 0x20 { score += 10 }
            score += 1
        }
        return admin && real == 0 ? -1 : score
    }

    /// The viewer's streaming filter (`_szFormsContain`): a form contains
    /// the whole query; an admin area's forms match word by word.
    public static func formsContain(_ rec: [String: Any], _ q: Query) -> Bool {
        if q.bytes.isEmpty { return true }
        if (rec["t"] as? String) != "admin" {
            // The forms of a non-admin record are its names: test them one
            // at a time and stop at the first that contains the query.
            var buf: [UInt8] = []
            func hit(_ v: Any?) -> Bool {
                guard let s = v as? String, !s.isEmpty else { return false }
                foldUTF8(s, into: &buf)
                return find(q.bytes, in: buf) != nil
            }
            if hit(rec["n"]) || hit(rec["nn"]) || hit(rec["nl"]) { return true }
            if let ln = rec["ln"] as? [String: Any] {
                for v in ln.values where hit(v) { return true }
            }
            return false
        }
        return forms(rec).contains { wordsScore($0.text, q, admin: true) >= 0 }
    }

    /// `_szTextScore` with no visitor languages, or -1 when the record does
    /// not match.
    public static func textScore(_ rec: [String: Any], _ q: Query) -> Int {
        let t = (rec["t"] as? String) ?? ""
        let admin = t == "admin"
        var best = -1
        for f in forms(rec) {
            var s = wordsScore(f.text, q, admin: admin)
            if s < 0 { continue }
            if f.text == q.bytes && !f.foreign { s += 50 }
            if f.text.starts(with: q.bytes) { s += 25 }
            best = max(best, s)
        }
        guard best >= 0 else { return -1 }
        best += typeBonus[t] ?? 0
        if t == "place", let s = rec["s"] as? String, !s.isEmpty { best += placeSubBonus[s] ?? 0 }
        if admin, let al = intValue(rec["al"]) { best += adminLevelBonus[al] ?? 0 }
        return best
    }

    /// Whether one of the record's own names (or an admin area's
    /// "<name> <type>" forms) is exactly the query once folded.
    public static func hasExactName(_ rec: [String: Any], _ q: Query) -> Bool {
        forms(rec).contains { !$0.foreign && $0.text == q.bytes }
    }

    static func doubleValue(_ v: Any?) -> Double? {
        if let d = v as? Double { return d }
        if let i = v as? Int { return Double(i) }
        return nil
    }

    static func intValue(_ v: Any?) -> Int? {
        if let i = v as? Int { return i }
        if let d = v as? Double, d.isFinite, d == d.rounded(), abs(d) < 1e9 { return Int(d) }
        if let s = v as? String { return Int(s) }
        return nil
    }

    struct DedupKey: Hashable {
        let n: String
        let a: Double?
        let o: Double?
        init(_ rec: [String: Any]) {
            n = (rec["n"] as? String) ?? ""
            a = StreetzimSearch.doubleValue(rec["a"])
            o = StreetzimSearch.doubleValue(rec["o"])
        }
    }

    /// The viewer's `scoreResults` without the proximity factor (a geocoder
    /// has no map view): records deduplicated on name and point (the first
    /// copy wins; a record in two leaves is read twice), a place at an
    /// administrative area's point dropped for the area, the rest ordered by
    /// text score, ties in reading order. Returns indexes into `entries`.
    public static func rank(_ entries: [[String: Any]], _ q: Query, limit: Int) -> [(index: Int, score: Int)] {
        guard limit > 0 else { return [] }
        var adminKeys = Set<DedupKey>()
        for e in entries where (e["t"] as? String) == "admin" { adminKeys.insert(DedupKey(e)) }
        var seen = Set<DedupKey>()
        var scored: [(index: Int, score: Int)] = []
        for (i, item) in entries.enumerated() {
            let key = DedupKey(item)
            if seen.contains(key) { continue }
            if (item["t"] as? String) != "admin" && adminKeys.contains(key) { continue }
            seen.insert(key)
            let s = textScore(item, q)
            if s < 0 { continue }
            scored.append((i, s))
        }
        // Stable: equal scores keep reading order (Array.sort is not).
        scored = scored.enumerated().sorted {
            $0.element.score != $1.element.score ? $0.element.score > $1.element.score : $0.offset < $1.offset
        }.map(\.element)
        return Array(scored.prefix(limit))
    }
}

/// The viewer's chip-shard geometry (`CHIP_SHARDS`, streetzim
/// `resources/viewer/src/index/230-chip-shards.js`).
enum GeoShards {
    static let earthKm = 6371.0088
    static let d2r = Double.pi / 180

    static func hav(_ rad: Double) -> Double { let s = sin(rad / 2); return s * s }
    static func havKm(_ h: Double) -> Double { 2 * earthKm * asin(min(1, max(0, h)).squareRoot()) }
    static func mod360(_ x: Double) -> Double {
        (x.truncatingRemainder(dividingBy: 360) + 360).truncatingRemainder(dividingBy: 360)
    }
    static func norm180(_ x: Double) -> Double { mod360(x + 180) - 180 }
    static func lonIn(_ lon: Double, _ w: Double, _ e: Double) -> Bool {
        w <= e ? (lon >= w && lon <= e) : (lon >= w || lon <= e)
    }
    /// Degrees from `lon` to the circular interval [w, e]; 0 inside.
    static func lonGap(_ lon: Double, _ w: Double, _ e: Double) -> Double {
        let lon = norm180(lon), w = norm180(w), e = norm180(e)
        if lonIn(lon, w, e) { return 0 }
        return min(mod360(w - lon), mod360(lon - e))
    }
    /// Great-circle lower bound (km) from a point to anything inside a box
    /// (`w > e`: the box crosses ±180). Each haversine term at its minimum
    /// over the box, so the bound never exceeds a true distance.
    static func boxLowerBoundKm(lat: Double, lon: Double, s: Double, w: Double, n: Double, e: Double) -> Double {
        let dLat = lat < s ? s - lat : (lat > n ? lat - n : 0)
        let dLon = min(lonGap(lon, w, e), 180)
        let cosMin = max(0, min(cos(s * d2r), cos(n * d2r)))
        return havKm(hav(dLat * d2r) + max(0, cos(lat * d2r)) * cosMin * hav(dLon * d2r))
    }
}

/// A value behind a lock (the fold's decomposition memo is shared by every
/// leaf scan).
final class Locked<Value>: @unchecked Sendable {
    private var value: Value
    private let lock = NSLock()
    init(_ value: Value) { self.value = value }
    func withLock<R>(_ body: (inout Value) throws -> R) rethrows -> R {
        lock.lock()
        defer { lock.unlock() }
        return try body(&value)
    }
}

extension StreetzimSearch {
    /// The viewer's `streamFilterChunks` + `scoreResults` over leaves read
    /// in any order: the viewer keeps the first 20,000 matching records in
    /// its reading order (`MAX_RESULTS`), then deduplicates on name and
    /// point (the first copy wins; a non-admin record at an admin area's
    /// name and point is dropped without counting as that copy) and orders
    /// by score, ties in reading order. Reading order is the viewer's leaf
    /// order (`order`) then the record's index, not the order leaves were
    /// read in, so a reader may fetch leaves by priority and still get the
    /// viewer's answer.
    ///
    /// Compact: a match is its score, its locator (leaf, index in the leaf)
    /// and its dedup key (interned name, point, admin flag), ~40 bytes; the
    /// records themselves are re-read for the winners only
    /// (`ranked(limit:)` returns locators). At most 1.25 × `cap` matches are
    /// held (the latest positions go first: the viewer never sees them).
    final class BestMatches {
        struct Key: Hashable {
            let name: Int32
            let a: UInt64
            let o: UInt64
        }
        struct Entry {
            let score: Int32
            let leaf: Int32
            let index: Int32
            let admin: Bool
            let key: Key
        }
        /// A winning match: where to find the record.
        struct Match {
            let leaf: String
            let index: Int
            let score: Int
        }
        /// The viewer's `MAX_RESULTS`.
        static let viewerCap = 20_000
        let query: Query
        let cap: Int
        private var entries: [Entry] = []
        private var names: [String: Int32] = [:]
        private var leafIDs: [String: Int32] = [:]
        private var leafNames: [String] = []
        /// Leaf → its position in the viewer's reading order.
        var order: [String: Int] = [:]

        init(query: Query, cap: Int = BestMatches.viewerCap) {
            self.query = query
            self.cap = max(cap, 1)
        }

        var isEmpty: Bool { entries.isEmpty }
        var count: Int { entries.count }

        private static let missing = UInt64.max   // a/o absent (not a JSON number)

        func add(_ rec: [String: Any], leaf: String, index: Int) {
            let s = textScore(rec, query)
            guard s >= 0 else { return }
            let n = (rec["n"] as? String) ?? ""
            let nid: Int32
            if let id = names[n] { nid = id } else { nid = Int32(names.count); names[n] = nid }
            let lid: Int32
            if let id = leafIDs[leaf] { lid = id } else { lid = Int32(leafNames.count); leafIDs[leaf] = lid; leafNames.append(leaf) }
            let a = StreetzimSearch.doubleValue(rec["a"]).map { $0 == 0 ? 0 : $0.bitPattern } ?? Self.missing
            let o = StreetzimSearch.doubleValue(rec["o"]).map { $0 == 0 ? 0 : $0.bitPattern } ?? Self.missing
            entries.append(Entry(score: Int32(clamping: s), leaf: lid, index: Int32(clamping: index),
                                 admin: (rec["t"] as? String) == "admin", key: Key(name: nid, a: a, o: o)))
            if entries.count > cap + cap / 4 { entries = Array(inViewerOrder().prefix(cap)) }
        }

        private func position(_ e: Entry) -> Int { order[leafNames[Int(e.leaf)]] ?? Int.max / 2 }

        private func inViewerOrder() -> [Entry] {
            let pos = leafNames.map { order[$0] ?? Int.max / 2 }
            return entries.sorted {
                let a = pos[Int($0.leaf)], b = pos[Int($1.leaf)]
                if a != b { return a < b }
                if $0.leaf != $1.leaf { return leafNames[Int($0.leaf)] < leafNames[Int($1.leaf)] }
                return $0.index < $1.index
            }
        }

        /// Once `cap` matches are held, the viewer position of the leaf of
        /// the cap-th one in reading order: a leaf later than that cannot
        /// change the answer (the viewer stops fetching there). Nil before.
        func capLeafPosition() -> Int? {
            guard entries.count >= cap else { return nil }
            let positions = entries.map { position($0) }.sorted()
            return positions[cap - 1]
        }

        func ranked(limit: Int) -> [Match] {
            let stream = inViewerOrder().prefix(cap)
            var adminKeys = Set<Key>()
            for e in stream where e.admin { adminKeys.insert(e.key) }
            var seen = Set<Key>()
            var kept: [Entry] = []
            for e in stream {
                // The viewer's order: a duplicate is skipped, then a place at
                // an admin area's name and point is dropped WITHOUT marking
                // its key, so the area after it still counts (the writer
                // appends admin areas after the places).
                if seen.contains(e.key) { continue }
                if !e.admin && adminKeys.contains(e.key) { continue }
                seen.insert(e.key)
                kept.append(e)
            }
            let sorted = kept.enumerated().sorted {
                $0.element.score != $1.element.score ? $0.element.score > $1.element.score : $0.offset < $1.offset
            }.map(\.element)
            return sorted.prefix(limit).map { Match(leaf: leafNames[Int($0.leaf)], index: Int($0.index), score: Int($0.score)) }
        }
    }
}
