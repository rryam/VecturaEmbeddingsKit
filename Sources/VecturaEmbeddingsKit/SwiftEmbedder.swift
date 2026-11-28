import CoreML
import Embeddings
import Foundation
import Hub
import VecturaKit

/// An embedder implementation using swift-embeddings library
/// (Bert, ModernBert, NomicBert, RoBERTa, XLM-RoBERTa, Model2Vec, and StaticEmbeddings models).
@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public actor SwiftEmbedder {

  /// Configuration options for `SwiftEmbedder`.
  public struct Configuration: Sendable {
    /// Optional output dimension for StaticEmbeddings models.
    ///
    /// When set, embeddings are truncated to this dimension (capped at the model dimension).
    /// Values less than 1 are rejected with `VecturaError.invalidInput`.
    public var staticEmbeddingsTruncateDimension: Int?

    /// Optional cache directory for downloaded Hugging Face model snapshots.
    ///
    /// When `modelSource` is `.id(...)`, the model is downloaded into this directory and then loaded
    /// from the resolved local folder. When nil, `SwiftEmbedder` uses the upstream default
    /// `Documents/huggingface` cache location while still coordinating concurrent downloads.
    public var cacheDirectory: URL?

    public init(
      staticEmbeddingsTruncateDimension: Int? = nil,
      cacheDirectory: URL? = nil
    ) {
      self.staticEmbeddingsTruncateDimension = staticEmbeddingsTruncateDimension
      self.cacheDirectory = cacheDirectory
    }
  }

  enum ResolvedModelFamily: Sendable, Equatable {
    case bert
    case modernBert
    case roberta
    case xlmRoberta
    case model2vec
    case staticEmbeddings
    case nomicBert
  }

  private let modelSource: VecturaModelSource
  private let configuration: Configuration
  private var bertModel: Bert.ModelBundle?
  private var modernBertModel: ModernBert.ModelBundle?
  private var nomicBertModel: NomicBert.ModelBundle?
  private var robertaModel: Roberta.ModelBundle?
  private var xlmRobertaModel: XLMRoberta.ModelBundle?
  private var model2vecModel: Model2Vec.ModelBundle?
  private var staticEmbeddingsModel: StaticEmbeddings.ModelBundle?
  private var cachedDimension: Int?
  private static let modelDownloadCoordinator = ModelDownloadCoordinator()

  /// Initializes a SwiftEmbedder with the specified model source.
  ///
  /// - Parameter modelSource: The source from which to load the embedding model.
  /// - Parameter configuration: Additional embedder behavior configuration.
  public init(
    modelSource: VecturaModelSource = .default,
    configuration: Configuration = .init()
  ) {
    self.modelSource = modelSource
    self.configuration = configuration
  }

  static func resolveModelFamily(for source: VecturaModelSource) -> ResolvedModelFamily {
    switch source {
    case .id(_, let type), .folder(_, let type):
      if let type {
        switch type {
        case .bert: return .bert
        case .modernBert: return .modernBert
        case .roberta: return .roberta
        case .xlmRoberta: return .xlmRoberta
        case .model2vec: return .model2vec
        case .staticEmbeddings: return .staticEmbeddings
        case .nomicBert: return .nomicBert
        }
      }
    }

    let modelId = inferredModelIdentifier(for: source).lowercased()
    if modelId.contains("minishlab") ||
        modelId.contains("potion") ||
        modelId.contains("model2vec") ||
        modelId.contains("m2v") {
      return .model2vec
    }

    if modelId.contains("static-retrieval") ||
        modelId.contains("static-similarity") ||
        modelId.contains("static-embed") {
      return .staticEmbeddings
    }

    if modelId.contains("nomic-embed-text") {
      return .nomicBert
    }

    if modelId.contains("modernbert") {
      return .modernBert
    }

    if modelId.contains("xlm-roberta") || modelId.contains("multilingual-e5") {
      return .xlmRoberta
    }

    if modelId.contains("roberta") {
      return .roberta
    }

    return .bert
  }

  static func inferredModelIdentifier(for source: VecturaModelSource) -> String {
    switch source {
    case .id(let id, _):
      id
    case .folder(let url, _):
      url.lastPathComponent
    }
  }

  static func resolvedStaticEmbeddingDimension(
    baseDimension: Int,
    truncateDimension: Int?
  ) throws -> Int {
    guard let truncateDimension else {
      return baseDimension
    }

    guard truncateDimension > 0 else {
      throw VecturaError.invalidInput(
        "StaticEmbeddings truncateDimension must be greater than 0, got \(truncateDimension)"
      )
    }

    return min(baseDimension, truncateDimension)
  }

  static var defaultModelCacheDirectory: URL {
    let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
    return documents.appending(path: "huggingface", directoryHint: .isDirectory)
  }

  private func staticEmbeddingsTruncateDimension() throws -> Int? {
    guard let truncateDimension = configuration.staticEmbeddingsTruncateDimension else {
      return nil
    }

    guard truncateDimension > 0 else {
      throw VecturaError.invalidInput(
        "StaticEmbeddings truncateDimension must be greater than 0, got \(truncateDimension)"
      )
    }

    return truncateDimension
  }
}

// MARK: - VecturaEmbedder

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
extension SwiftEmbedder: VecturaEmbedder {

  /// The dimensionality of the embedding vectors produced by this embedder.
  ///
  /// This value is cached after first detection to avoid repeated computation.
  /// - Throws: An error if the dimension cannot be determined.
  public var dimension: Int {
    get async throws {
      if let cached = cachedDimension {
        return cached
      }

      // Ensure model is loaded
      try await ensureModelLoaded()

      let dim: Int
      if let model2vec = model2vecModel {
        // Note: 'dimienstion' is a typo in the upstream swift-embeddings library
        // See: swift-embeddings/Sources/Embeddings/Model2Vec/Model2VecModel.swift
        dim = model2vec.model.dimienstion
      } else if let staticEmbeddings = staticEmbeddingsModel {
        let staticTruncateDimension = try staticEmbeddingsTruncateDimension()
        dim = try Self.resolvedStaticEmbeddingDimension(
          baseDimension: staticEmbeddings.model.dimension,
          truncateDimension: staticTruncateDimension
        )
      } else if let nomicBert = nomicBertModel {
        let testEmbedding = try nomicBert.encode("test", postProcess: .meanPool)
        guard let lastDim = testEmbedding.shape.last else {
          throw VecturaError.invalidInput(
            "Could not determine NomicBert model dimension from shape \(testEmbedding.shape)"
          )
        }
        dim = lastDim
      } else if let modernBert = modernBertModel {
        let testEmbedding = try modernBert.encode("test", postProcess: .meanPool)
        guard let lastDim = testEmbedding.shape.last else {
          throw VecturaError.invalidInput(
            "Could not determine ModernBert model dimension from shape \(testEmbedding.shape)"
          )
        }
        dim = lastDim
      } else if let roberta = robertaModel {
        let testEmbedding = try roberta.encode("test")
        guard let lastDim = testEmbedding.shape.last else {
          throw VecturaError.invalidInput(
            "Could not determine RoBERTa model dimension from shape \(testEmbedding.shape)"
          )
        }
        dim = lastDim
      } else if let xlmRoberta = xlmRobertaModel {
        let testEmbedding = try xlmRoberta.encode("test")
        guard let lastDim = testEmbedding.shape.last else {
          throw VecturaError.invalidInput(
            "Could not determine XLM-RoBERTa model dimension from shape \(testEmbedding.shape)"
          )
        }
        dim = lastDim
      } else if let bert = bertModel {
        // For BERT, we need to get dimension from a test encoding
        let testEmbedding = try bert.encode("test")
        guard let lastDim = testEmbedding.shape.last else {
          throw VecturaError.invalidInput(
            "Could not determine BERT model dimension from shape \(testEmbedding.shape)"
          )
        }
        dim = lastDim
      } else {
        throw VecturaError.invalidInput("No model loaded to detect dimension")
      }

      cachedDimension = dim
      return dim
    }
  }

  /// Generates embeddings for multiple texts in batch.
  ///
  /// - Parameter texts: The text strings to embed.
  /// - Returns: An array of embedding vectors, one for each input text.
  /// - Throws: An error if embedding generation fails.
  public func embed(texts: [String]) async throws -> [[Float]] {
    guard !texts.isEmpty else {
      return []
    }

    try await ensureModelLoaded()

    let embeddingsTensor: MLTensor
    if let model2vec = model2vecModel {
      embeddingsTensor = try model2vec.batchEncode(texts)
    } else if let staticEmbeddings = staticEmbeddingsModel {
      let staticTruncateDimension = try staticEmbeddingsTruncateDimension()
      embeddingsTensor = try staticEmbeddings.batchEncode(
        texts,
        normalize: true,
        truncateDimension: staticTruncateDimension
      )
    } else if let nomicBert = nomicBertModel {
      embeddingsTensor = try nomicBert.batchEncode(texts, postProcess: .meanPool)
    } else if let modernBert = modernBertModel {
      embeddingsTensor = try modernBert.batchEncode(texts, postProcess: .meanPool)
    } else if let roberta = robertaModel {
      embeddingsTensor = try roberta.batchEncode(texts)
    } else if let xlmRoberta = xlmRobertaModel {
      embeddingsTensor = try xlmRoberta.batchEncode(texts)
    } else if let bert = bertModel {
      embeddingsTensor = try bert.batchEncode(texts)
    } else {
      throw VecturaError.invalidInput("Failed to load model: \(modelSource)")
    }

    let shape = embeddingsTensor.shape
    guard shape.count == 2, let dimension = shape.last else {
      throw VecturaError.invalidInput("Expected shape [N, D], got \(shape)")
    }
    let embeddingShapedArray = await embeddingsTensor.cast(to: Float.self).shapedArray(of: Float.self)
    let allScalars = embeddingShapedArray.scalars

    return stride(from: 0, to: allScalars.count, by: dimension).map {
      Array(allScalars[$0..<($0 + dimension)])
    }
  }

  /// Generates an embedding for a single text.
  ///
  /// - Parameter text: The text string to embed.
  /// - Returns: The embedding vector for the input text.
  /// - Throws: An error if embedding generation fails.
  public func embed(text: String) async throws -> [Float] {
    try await ensureModelLoaded()

    let embeddingTensor: MLTensor
    if let model2vec = model2vecModel {
      embeddingTensor = try model2vec.encode(text)
    } else if let staticEmbeddings = staticEmbeddingsModel {
      let staticTruncateDimension = try staticEmbeddingsTruncateDimension()
      embeddingTensor = try staticEmbeddings.encode(
        text,
        normalize: true,
        truncateDimension: staticTruncateDimension
      )
    } else if let nomicBert = nomicBertModel {
      embeddingTensor = try nomicBert.encode(text, postProcess: .meanPool)
    } else if let modernBert = modernBertModel {
      embeddingTensor = try modernBert.encode(text, postProcess: .meanPool)
    } else if let roberta = robertaModel {
      embeddingTensor = try roberta.encode(text)
    } else if let xlmRoberta = xlmRobertaModel {
      embeddingTensor = try xlmRoberta.encode(text)
    } else if let bert = bertModel {
      embeddingTensor = try bert.encode(text)
    } else {
      throw VecturaError.invalidInput("Failed to load model: \(modelSource)")
    }

    let embeddingShapedArray = await embeddingTensor.cast(to: Float.self).shapedArray(of: Float.self)
    return embeddingShapedArray.scalars
  }

  private func ensureModelLoaded() async throws {
    guard bertModel == nil &&
        modernBertModel == nil &&
        nomicBertModel == nil &&
        robertaModel == nil &&
        xlmRobertaModel == nil &&
        model2vecModel == nil &&
        staticEmbeddingsModel == nil
    else {
      return
    }

    let resolvedSource = try await Self.resolveModelSourceForLoading(
      modelSource,
      configuration: configuration
    )

    switch Self.resolveModelFamily(for: resolvedSource) {
    case .model2vec:
      model2vecModel = try await Model2Vec.loadModelBundle(from: resolvedSource)
    case .staticEmbeddings:
      staticEmbeddingsModel = try await StaticEmbeddings.loadModelBundle(from: resolvedSource)
    case .nomicBert:
      nomicBertModel = try await NomicBert.loadModelBundle(from: resolvedSource)
    case .modernBert:
      modernBertModel = try await ModernBert.loadModelBundle(from: resolvedSource)
    case .roberta:
      robertaModel = try await Roberta.loadModelBundle(from: resolvedSource)
    case .xlmRoberta:
      xlmRobertaModel = try await XLMRoberta.loadModelBundle(from: resolvedSource)
    case .bert:
      bertModel = try await Bert.loadModelBundle(from: resolvedSource)
    }
  }

  static func resolveModelSourceForLoading(
    _ modelSource: VecturaModelSource,
    configuration: Configuration,
    downloader: @escaping @Sendable (String, URL) async throws -> URL = { modelId, cacheDirectory in
      try await downloadModel(from: modelId, cacheDirectory: cacheDirectory)
    }
  ) async throws -> VecturaModelSource {
    guard case .id(let modelId, let type) = modelSource else {
      return modelSource
    }

    let cacheDirectory = configuration.cacheDirectory ?? defaultModelCacheDirectory
    let modelFolder = try await modelDownloadCoordinator.download(
      modelId: modelId,
      cacheDirectory: cacheDirectory,
      downloader: downloader
    )
    return .folder(modelFolder, type: type ?? inferredModelType(for: modelSource))
  }

  private static func inferredModelType(for source: VecturaModelSource) -> VecturaModelSource.ModelType {
    switch resolveModelFamily(for: source) {
    case .bert: .bert
    case .modernBert: .modernBert
    case .roberta: .roberta
    case .xlmRoberta: .xlmRoberta
    case .model2vec: .model2vec
    case .staticEmbeddings: .staticEmbeddings
    case .nomicBert: .nomicBert
    }
  }

  private static func downloadModel(
    from modelId: String,
    cacheDirectory: URL
  ) async throws -> URL {
    try FileManager.default.createDirectory(
      at: cacheDirectory,
      withIntermediateDirectories: true
    )

    let hubApi = HubApi(downloadBase: cacheDirectory)
    return try await hubApi.snapshot(
      from: Hub.Repo(id: modelId, type: .models),
      matching: [
        "*.json",
        "*.safetensors",
        "*.py",
        "tokenizer.model",
        "sentencepiece*.model",
        "*.tiktoken",
        "*.txt",
      ]
    )
  }
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
private struct ModelDownloadKey: Hashable, Sendable {
  var modelId: String
  var cacheDirectory: URL
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
private actor ModelDownloadCoordinator {
  private var inFlightDownloads: [ModelDownloadKey: Task<URL, Error>] = [:]

  func download(
    modelId: String,
    cacheDirectory: URL,
    downloader: @escaping @Sendable (String, URL) async throws -> URL
  ) async throws -> URL {
    let key = ModelDownloadKey(modelId: modelId, cacheDirectory: cacheDirectory)

    if let inFlightDownload = inFlightDownloads[key] {
      return try await inFlightDownload.value
    }

    let downloadTask = Task {
      try await downloader(modelId, cacheDirectory)
    }
    inFlightDownloads[key] = downloadTask

    Task.detached { [downloadTask, key, self] in
      _ = await downloadTask.result
      await self.removeInFlightDownload(for: key)
    }

    return try await downloadTask.value
  }

  private func removeInFlightDownload(for key: ModelDownloadKey) {
    inFlightDownloads[key] = nil
  }
}

// MARK: - Model Loading Extensions

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
extension Bert {

  static func loadModelBundle(from source: VecturaModelSource) async throws -> Bert.ModelBundle {
    switch source {
    case .id(let modelId, _):
      do {
        return try await loadModelBundle(from: modelId)
      } catch let cancellationError as CancellationError {
        throw cancellationError
      } catch {
        let originalError = error
        guard isKeyMappingError(originalError) else {
          throw originalError
        }

        // Some BERT checkpoints (for example, google-bert/bert-base-uncased)
        // require alternative key mapping.
        do {
          return try await loadModelBundle(from: modelId, loadConfig: .googleBert)
        } catch let cancellationError as CancellationError {
          throw cancellationError
        } catch {
          throw originalError
        }
      }
    case .folder(let url, _):
      do {
        return try await loadModelBundle(from: url)
      } catch let cancellationError as CancellationError {
        throw cancellationError
      } catch {
        let originalError = error
        guard isKeyMappingError(originalError) else {
          throw originalError
        }

        do {
          return try await loadModelBundle(from: url, loadConfig: .googleBert)
        } catch let cancellationError as CancellationError {
          throw cancellationError
        } catch {
          throw originalError
        }
      }
    }
  }

  private static func isKeyMappingError(_ error: Error) -> Bool {
    let description = String(describing: error).lowercased()
    let localizedDescription = (error as NSError).localizedDescription.lowercased()
    let combinedDescription = "\(description) \(localizedDescription)"
    return combinedDescription.contains("key mapping") ||
      combinedDescription.contains("key-mapping") ||
      combinedDescription.contains("missing key") ||
      combinedDescription.contains("unexpected key") ||
      combinedDescription.contains("state_dict") ||
      combinedDescription.contains("state dict")
  }
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
extension Model2Vec {

  static func loadModelBundle(from source: VecturaModelSource) async throws -> Model2Vec.ModelBundle {
    switch source {
    case .id(let modelId, _):
      try await loadModelBundle(from: modelId)
    case .folder(let url, _):
      try await loadModelBundle(from: url)
    }
  }
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
extension StaticEmbeddings {

  static func loadModelBundle(from source: VecturaModelSource) async throws -> StaticEmbeddings.ModelBundle {
    switch source {
    case .id(let modelId, _):
      try await loadModelBundle(from: modelId, loadConfig: .staticEmbeddings)
    case .folder(let url, _):
      try await loadModelBundle(from: url, loadConfig: .staticEmbeddings)
    }
  }
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
extension NomicBert {

  static func loadModelBundle(from source: VecturaModelSource) async throws -> NomicBert.ModelBundle {
    switch source {
    case .id(let modelId, _):
      try await loadModelBundle(from: modelId)
    case .folder(let url, _):
      try await loadModelBundle(from: url)
    }
  }
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
extension ModernBert {

  static func loadModelBundle(from source: VecturaModelSource) async throws -> ModernBert.ModelBundle {
    switch source {
    case .id(let modelId, _):
      do {
        return try await loadModelBundle(from: modelId)
      } catch let cancellationError as CancellationError {
        throw cancellationError
      } catch {
        // answerdotai/ModernBERT-base requires "model." weight prefix.
        return try await loadModelBundle(from: modelId, loadConfig: .addWeightKeyPrefix("model."))
      }
    case .folder(let url, _):
      do {
        return try await loadModelBundle(from: url)
      } catch let cancellationError as CancellationError {
        throw cancellationError
      } catch {
        return try await loadModelBundle(from: url, loadConfig: .addWeightKeyPrefix("model."))
      }
    }
  }
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
extension Roberta {

  static func loadModelBundle(from source: VecturaModelSource) async throws -> Roberta.ModelBundle {
    switch source {
    case .id(let modelId, _):
      do {
        return try await loadModelBundle(from: modelId)
      } catch let cancellationError as CancellationError {
        throw cancellationError
      } catch {
        return try await loadModelBundle(from: modelId, loadConfig: .addWeightKeyPrefix("roberta."))
      }
    case .folder(let url, _):
      do {
        return try await loadModelBundle(from: url)
      } catch let cancellationError as CancellationError {
        throw cancellationError
      } catch {
        return try await loadModelBundle(from: url, loadConfig: .addWeightKeyPrefix("roberta."))
      }
    }
  }
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
extension XLMRoberta {

  static func loadModelBundle(from source: VecturaModelSource) async throws -> XLMRoberta.ModelBundle {
    switch source {
    case .id(let modelId, _):
      do {
        return try await loadModelBundle(from: modelId)
      } catch let cancellationError as CancellationError {
        throw cancellationError
      } catch {
        return try await loadModelBundle(from: modelId, loadConfig: .addWeightKeyPrefix("roberta."))
      }
    case .folder(let url, _):
      do {
        return try await loadModelBundle(from: url)
      } catch let cancellationError as CancellationError {
        throw cancellationError
      } catch {
        return try await loadModelBundle(from: url, loadConfig: .addWeightKeyPrefix("roberta."))
      }
    }
  }
}
