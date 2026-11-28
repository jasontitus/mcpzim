import Foundation

/// Scan a JSON record array in small batches. A shard's decoded Foundation
/// object graph must never be retained merely to search a few place names.
enum FilteredPlaceJSON {
    enum Failure: LocalizedError {
        case malformed, oversizedRecord, tooManyMatches
        var errorDescription: String? {
            switch self {
            case .malformed: return "The offline map search data is malformed."
            case .oversizedRecord: return "An offline map search record is too large to read safely."
            case .tooManyMatches: return "Too many offline map matches. Try a more specific place name."
            }
        }
    }

    /// Records of the array whose names match `query` the way the map
    /// viewer's streaming filter matches them (`StreetzimSearch.formsContain`).
    static func matching(_ data: Data, query: String) throws -> [[String: Any]] {
        let q = StreetzimSearch.Query(query)
        guard !q.folded.isEmpty else { return [] }
        return try matching(data) { StreetzimSearch.formsContain($0, q) }
    }

    /// Records of the array that `keep` accepts, decoded 128 at a time
    /// (at most 5,000: more is `tooManyMatches`).
    static func matching(_ data: Data, where keep: ([String: Any]) -> Bool) throws -> [[String: Any]] {
        var result: [[String: Any]] = []
        try scan(data, where: keep) { rec, _ in
            guard result.count < 5_000 else { throw Failure.tooManyMatches }
            result.append(rec)
        }
        return result
    }

    /// Hand each record `keep` accepts, with its index in the array, to
    /// `each`, decoding 128 at a time; nothing is retained here, so a
    /// caller that keeps a bounded best-of set scans any leaf in bounded
    /// memory. A malformed array throws (possibly after some records).
    static func scan(_ data: Data, where keep: ([String: Any]) -> Bool,
                     each: ([String: Any], Int) throws -> Void) throws {
        var batch = Data([91])
        var count = 0
        var base = 0
        func flush() throws {
            guard count > 0 else { return }
            try Task.checkCancellation()
            batch.append(93)
            let matches: [([String: Any], Int)] = try autoreleasepool {
                guard let rows = try JSONSerialization.jsonObject(with: batch) as? [[String: Any]]
                else { throw Failure.malformed }
                return rows.enumerated().compactMap { keep($0.element) ? ($0.element, base + $0.offset) : nil }
            }
            for (rec, i) in matches { try each(rec, i) }
            base += count
            batch = Data([91]); count = 0
        }
        try spans(data) { bytes, _ in
            if count > 0 { batch.append(44) }
            batch.append(contentsOf: bytes); count += 1
            if count == 128 || batch.count >= 262_144 { try flush() }
        }
        try flush()
    }

    /// The records at `indexes` of the array, each decoded on its own (the
    /// winners of a search, re-read from their leaf).
    static func records(_ data: Data, at indexes: Set<Int>) throws -> [Int: [String: Any]] {
        var out: [Int: [String: Any]] = [:]
        guard let last = indexes.max() else { return out }
        try spans(data, upTo: last) { bytes, i in
            guard indexes.contains(i) else { return }
            guard let rec = try JSONSerialization.jsonObject(with: Data(bytes)) as? [String: Any]
            else { throw Failure.malformed }
            out[i] = rec
        }
        return out
    }

    /// The byte span of each object of a JSON array, with its index; checks
    /// the array's structure as it goes. `upTo`: stop after that index.
    private static func spans(_ data: Data, upTo stop: Int = .max,
                              _ body: (UnsafeBufferPointer<UInt8>.SubSequence, Int) throws -> Void) throws {
        try data.withUnsafeBytes { raw in
            let bytes = raw.bindMemory(to: UInt8.self)
            var cursor = 0
            func whitespace(_ b: UInt8) -> Bool { b == 32 || b == 9 || b == 10 || b == 13 }
            func skipSpace() { while cursor < bytes.count && whitespace(bytes[cursor]) { cursor += 1 } }
            skipSpace()
            guard cursor < bytes.count, bytes[cursor] == 91 else { throw Failure.malformed }
            cursor += 1
            skipSpace()
            if cursor < bytes.count, bytes[cursor] == 93 {
                cursor += 1; skipSpace()
                guard cursor == bytes.count else { throw Failure.malformed }
                return
            }
            var index = 0
            while cursor < bytes.count {
                guard bytes[cursor] == 123 else { throw Failure.malformed }
                let start = cursor
                var depth = 0
                var inString = false
                var escaped = false
                repeat {
                    let b = bytes[cursor]
                    if inString {
                        if escaped { escaped = false }
                        else if b == 92 { escaped = true }
                        else if b == 34 { inString = false }
                    } else if b == 34 { inString = true }
                    else if b == 123 || b == 91 { depth += 1 }
                    else if b == 125 || b == 93 { depth -= 1 }
                    cursor += 1
                    guard cursor - start <= 1_048_576 else { throw Failure.oversizedRecord }
                } while cursor < bytes.count && (depth > 0 || inString)
                guard depth == 0, !inString else { throw Failure.malformed }
                try body(bytes[start..<cursor], index)
                if index >= stop { return }
                index += 1
                skipSpace()
                guard cursor < bytes.count else { throw Failure.malformed }
                if bytes[cursor] == 93 {
                    cursor += 1; skipSpace()
                    guard cursor == bytes.count else { throw Failure.malformed }
                    return
                }
                guard bytes[cursor] == 44 else { throw Failure.malformed }
                cursor += 1; skipSpace()
            }
            throw Failure.malformed
        }
    }
}
