// SPDX-License-Identifier: MIT

import XCTest
import CryptoKit
import MCPZimKit
@testable import MCPZimChatMac

/// Pins the model-download safety rails added on top of the shared background
/// downloader:
///   * a `TaskLabel` round-trips the model-only fields (kind, SHA-256, cache
///     destination) so a relaunch restores the transfer exactly;
///   * the SHA-256 helper returns the same digest CryptoKit computes;
///   * the authoritative cache gate rejects a wrong size and a wrong
///     checksum, and only accepts a file that matches both — the "never load
///     incomplete weights" guarantee;
///   * the storage gate's message names the shortfall.
final class ModelDownloadTests: XCTestCase {

    private var stagingDir: URL!

    override func setUpWithError() throws {
        stagingDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("model-download-tests-\(UUID().uuidString)",
                                    isDirectory: true)
        try FileManager.default.createDirectory(at: stagingDir,
                                                withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: stagingDir)
    }

    private func write(_ name: String, _ bytes: [UInt8]) throws -> URL {
        let url = stagingDir.appendingPathComponent(name)
        try Data(bytes).write(to: url)
        return url
    }

    // MARK: - TaskLabel persistence

    func testTaskLabelRoundTripsModelFields() throws {
        let label = TaskLabel(
            id: "bonsai-27b-q1-gguf",
            title: "Bonsai 27B (1-bit · Metal)",
            urlString: "https://huggingface.co/prism-ml/Bonsai-27B-gguf/resolve/main/Bonsai-27B-Q1_0.gguf",
            expectedBytes: 3_803_452_480,
            kind: "model",
            sha256: "17ef842e47450caeb8eaa3ebfbbab5d2f2278b62b79be107985fb69a2f819aa0",
            destPath: "/tmp/caches/huggingface/hub/models--prism-ml--Bonsai-27B-gguf/snapshots/main/Bonsai-27B-Q1_0.gguf")

        let decoded = TaskLabel(taskDescription: label.encoded)
        XCTAssertNotNil(decoded)
        XCTAssertEqual(decoded?.id, label.id)
        XCTAssertEqual(decoded?.title, label.title)
        XCTAssertEqual(decoded?.urlString, label.urlString)
        XCTAssertEqual(decoded?.expectedBytes, label.expectedBytes)
        XCTAssertEqual(decoded?.kind, "model")
        XCTAssertEqual(decoded?.sha256, label.sha256)
        XCTAssertEqual(decoded?.destPath, label.destPath)
    }

    func testTaskLabelDecodesLegacyLabelWithoutKind() {
        // A label written before model support has no kind/sha256/destPath.
        // It must still decode and default to the ZIM path (kind == nil).
        let legacy = TaskLabel(id: "wikipedia-en-nopic",
                               title: "Wikipedia EN",
                               urlString: "https://example.org/en.zim",
                               expectedBytes: 1_000)
        let decoded = TaskLabel(taskDescription: legacy.encoded)
        XCTAssertNotNil(decoded)
        XCTAssertNil(decoded?.kind)
        XCTAssertNil(decoded?.sha256)
        XCTAssertNil(decoded?.destPath)
    }

    // MARK: - SHA-256 helper

    func testSHA256HexMatchesCryptoKit() throws {
        let payload = Array("zimfo-model-download".utf8)
        let url = try write("sample.gguf", payload)
        let got = try ZimDownloadManager.sha256Hex(of: url)
        let expected = SHA256.hash(data: Data(payload))
            .map { String(format: "%02x", $0) }.joined()
        XCTAssertEqual(got, expected)
    }

    // MARK: - Cache validity gate ("never load incomplete weights")

    func testCachedGGUFIsValidAcceptsMatchingSizeAndChecksum() async throws {
        let payload = Array("0123456789abcdef".utf8)
        let url = try write("valid.gguf", payload)
        let digest = try ZimDownloadManager.sha256Hex(of: url)
        let ok = try await LlamaCppProvider.cachedGGUFIsValid(
            url, expectedBytes: Int64(payload.count), sha256: digest)
        XCTAssertTrue(ok)
    }

    func testCachedGGUFIsValidRejectsWrongSize() async throws {
        let payload = Array("0123456789abcdef".utf8)
        let url = try write("wrongsize.gguf", payload)
        let digest = try ZimDownloadManager.sha256Hex(of: url)
        let ok = try await LlamaCppProvider.cachedGGUFIsValid(
            url, expectedBytes: Int64(payload.count + 1), sha256: digest)
        XCTAssertFalse(ok)
    }

    func testCachedGGUFIsValidRejectsWrongChecksum() async throws {
        let payload = Array("0123456789abcdef".utf8)
        let url = try write("wrongsha.gguf", payload)
        // Same size, different content → the digest must differ.
        let otherDigest = "0000000000000000000000000000000000000000000000000000000000000000"
        let ok = try await LlamaCppProvider.cachedGGUFIsValid(
            url, expectedBytes: Int64(payload.count), sha256: otherDigest)
        XCTAssertFalse(ok)
    }

    func testCachedVerdictIncludesExpectedChecksum() async throws {
        let payload = Array("same file, different expected hash".utf8)
        let url = try write("memo.gguf", payload)
        let digest = SHA256.hash(data: Data(payload)).map { String(format: "%02x", $0) }.joined()
        let good = try await LlamaCppProvider.cachedGGUFIsValid(
            url, expectedBytes: Int64(payload.count), sha256: digest)
        let bad = try await LlamaCppProvider.cachedGGUFIsValid(
            url, expectedBytes: Int64(payload.count), sha256: String(repeating: "0", count: 64))
        XCTAssertTrue(good)
        XCTAssertFalse(bad, "A cached success must not bypass a changed expected digest")
    }

    @MainActor
    func testRestoredModelDestinationIsFileURL() {
        let destination = stagingDir.appendingPathComponent("model with spaces.gguf")
        let manager = ZimDownloadManager(restoringDownloads: false)
        let label = TaskLabel(id: "restore-model", title: "Model",
                              urlString: "https://example.org/model.gguf", expectedBytes: 100,
                              kind: "model", destPath: destination.path)
        manager.adoptRestoredTasks([(label: label, taskID: 9001,
                                    received: 10, expected: 100, live: true)])
        XCTAssertEqual(manager.items.first?.destination, destination)
        XCTAssertEqual(manager.items.first?.destination?.isFileURL, true)
    }

    // MARK: - Storage gate message

    func testInsufficientStorageMessageNamesShortfall() {
        let error = ZimDownloadError.insufficientStorage(
            needed: 4_000_000_000, available: 1_000_000_000,
            title: "Bonsai 27B (1-bit · Metal)")
        let message = error.errorDescription ?? ""
        XCTAssertTrue(message.contains("Bonsai 27B"))
        XCTAssertTrue(message.contains("4 GB") || message.contains("3.7 GB")
                      || message.contains("3.72 GB"))
        XCTAssertTrue(message.contains("Free up space"))
    }

    // MARK: - Capacity-aware default

    func testRecommendedModelIDIsLFMFirst() {
        // The user-verified on-device model is LFM2.5-8B, so it's the
        // default wherever the budget holds it (snug, balanced, generous).
        DeviceProfile.override = .snug
        XCTAssertEqual(ModelCatalog.recommendedModelID(),
                       "lfm2.5-8b-a1b-q3km-gguf-ft")

        // Balanced keeps LFM too.
        DeviceProfile.override = .balanced
        XCTAssertEqual(ModelCatalog.recommendedModelID(),
                       "lfm2.5-8b-a1b-q3km-gguf-ft")

        // On macOS `modelFitsDevice` always returns true (the OS swaps),
        // so the tight-tier fallback can't be exercised here — pin the
        // contract that LFM2.5 is the default on every tier where the
        // budget holds it.
        DeviceProfile.override = .generous
        XCTAssertEqual(ModelCatalog.recommendedModelID(),
                       "lfm2.5-8b-a1b-q3km-gguf-ft")

        DeviceProfile.override = nil
    }

    // MARK: - Stale background model transfers

    /// A model transfer an earlier build left in the shared background session
    /// can finish (or fail with an expired-signature 403) on a later launch.
    private func staleLabel(dest: URL, bytes: Int64) -> (String, TaskLabel) {
        let id = "stale-model-\(UUID().uuidString)"
        return (id, TaskLabel(id: id, title: "Bonsai 27B (1-bit · Metal)",
                              urlString: "https://example.org/model.gguf",
                              expectedBytes: bytes, kind: "model",
                              sha256: nil, destPath: dest.path))
    }

    @MainActor
    func testFailedStaleModelTransferIsDroppedWhenWeightsAreCached() throws {
        let dest = try write("cached.gguf", [1, 2, 3, 4, 5, 6, 7, 8])
        let (id, label) = staleLabel(dest: dest, bytes: 8)
        let manager = ZimDownloadManager(restoringDownloads: false)
        manager.failed(taskID: 9_001, label: label,
                       message: "Couldn't save model.gguf: The server returned HTTP 403.",
                       resumeData: nil)
        XCTAssertFalse(manager.items.contains { $0.id == id },
                       "a stale transfer for an already-cached model must not show an error row")
    }

    @MainActor
    func testFailedModelTransferWithoutCacheKeepsStatusInError() throws {
        let dest = stagingDir.appendingPathComponent("missing.gguf")
        let (id, label) = staleLabel(dest: dest, bytes: 8)
        let manager = ZimDownloadManager(restoringDownloads: false)
        let message = "Couldn't save model.gguf: "
            + DownloadHTTPStatusError(statusCode: 403).localizedDescription
        manager.failed(taskID: 9_002, label: label, message: message, resumeData: nil)
        let row = manager.items.first { $0.id == id }
        XCTAssertEqual(row?.state, .failed(message))
        XCTAssertTrue(message.contains("HTTP 403"), message)
    }

    @MainActor
    func testRestoredModelTaskIsNotAdoptedWhenWeightsAreCached() throws {
        let cached = try write("restored.gguf", [1, 2, 3, 4])
        let (cachedID, cachedLabel) = staleLabel(dest: cached, bytes: 4)
        let (missingID, missingLabel) = staleLabel(
            dest: stagingDir.appendingPathComponent("absent.gguf"), bytes: 4)
        let manager = ZimDownloadManager(restoringDownloads: false)
        manager.adoptRestoredTasks([
            (label: cachedLabel, taskID: 9_003, received: 2, expected: 4, live: true),
            (label: missingLabel, taskID: 9_004, received: 2, expected: 4, live: true),
        ])
        XCTAssertFalse(manager.items.contains { $0.id == cachedID })
        XCTAssertTrue(manager.items.contains { $0.id == missingID },
                      "a genuinely missing model must still resume its transfer")
        // The cancelled task's late callbacks must not resurrect the row.
        manager.failed(taskID: 9_003, label: cachedLabel, message: "late", resumeData: nil)
        XCTAssertFalse(manager.items.contains { $0.id == cachedID })
    }

    @MainActor
    func testZimRowsAreNeverTreatedAsStaleModels() throws {
        let file = try write("a.zim", [1, 2, 3, 4])
        var item = ZimDownloadManager.Item(id: "zim", title: "Z",
                                           url: URL(string: "https://example.org/a.zim")!,
                                           expectedBytes: 4)
        item.destination = file
        XCTAssertFalse(ZimDownloadManager.cachedModelSatisfies(item))
        item.kind = .model
        XCTAssertTrue(ZimDownloadManager.cachedModelSatisfies(item))
    }
}
