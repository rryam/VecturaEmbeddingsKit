import Foundation
import Testing
@testable import VecturaEmbeddingsKit
@testable import VecturaKit

@Suite("SwiftEmbedder Integration")
struct SwiftEmbedderIntegrationTests {
  @Test("Downloads model into custom cache directory")
  func downloadsModelIntoCustomCacheDirectory() async throws {
    guard ProcessInfo.processInfo.environment["VECTURA_RUN_EMBEDDINGS_INTEGRATION_TESTS"] == "1" else {
      return
    }

    let tempRoot = URL(filePath: NSTemporaryDirectory())
      .appendingPathComponent("SwiftEmbedderCache-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(
      at: tempRoot,
      withIntermediateDirectories: true
    )
    defer { try? FileManager.default.removeItem(at: tempRoot) }

    let directory = URL(filePath: NSTemporaryDirectory())
      .appendingPathComponent("SwiftEmbedderIntegration-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(
      at: directory,
      withIntermediateDirectories: true
    )
    defer { try? FileManager.default.removeItem(at: directory) }

    let config = try VecturaConfig(name: "integration-db", directoryURL: directory)
    let vectura = try await VecturaKit(
      config: config,
      embedder: SwiftEmbedder(
        modelSource: .default,
        configuration: .init(cacheDirectory: tempRoot)
      )
    )

    let documents = [
      "The quick brown fox jumps over the lazy dog",
      "Pack my box with five dozen liquor jugs",
      "How vexingly quick daft zebras jump",
    ]

    let ids = try await vectura.addDocuments(texts: documents)
    #expect(ids.count == 3)

    let results = try await vectura.search(query: "quick jumping animals")
    #expect(results.count >= 2)

    let downloadedModelRoot = VecturaModelSource.defaultModelId
      .split(separator: "/")
      .reduce(tempRoot.appending(path: "models")) { partialResult, pathComponent in
        partialResult.appending(path: String(pathComponent))
      }
    #expect(
      FileManager.default.fileExists(atPath: downloadedModelRoot.path(percentEncoded: false)),
      "Expected downloaded model cache under \(downloadedModelRoot.path())"
    )
  }

  @Test(
    "NomicBert embeddings preserve the model dimension",
    .enabled(if: ProcessInfo.processInfo.environment["VECTURA_NOMIC_MODEL_DIRECTORY"] != nil)
  )
  func nomicBertEmbeddingsPreserveModelDimension() async throws {
    let modelDirectory = try #require(ProcessInfo.processInfo.environment["VECTURA_NOMIC_MODEL_DIRECTORY"])
    let embedder: any VecturaEmbedder = SwiftEmbedder(
      modelSource: .folder(
        URL(filePath: modelDirectory, directoryHint: .isDirectory),
        type: .nomicBert
      )
    )
    let dimension = try await embedder.dimension
    let texts = [
      "A short sentence.",
      "A longer sentence exercises attention masking across multiple tokens.",
    ]

    let batchEmbeddings = try await embedder.embed(texts: texts)
    #expect(batchEmbeddings.map(\.count) == [dimension, dimension])

    let singleEmbedding = try await embedder.embed(text: texts[0])
    #expect(singleEmbedding.count == dimension)
  }
}
