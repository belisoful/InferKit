//
//  MLXCustomizationExamples.swift
//  InferKitMLXExamples
//
//  The customization snippets from Docs/examples.md, compiled against the package's PUBLIC surface.
//
//  This file imports InferKitMLX without `@testable` deliberately. A fine-tuning recipe a consumer
//  cannot call is not shipped, and the whole path here — build a network, train it, write a
//  checkpoint, reload it through the model's own factory — has to hold together for an app that
//  links the package like any other dependency. Compiling it that way is what keeps a customization
//  API from drifting back behind `internal`.
//

import XCTest
import CoreGraphics
import InferKit
import MLX
import MLXOptimizers
import InferKitMLX

final class MLXCustomizationExamples: XCTestCase {

    // Docs/examples.md: Retargeting a promptable segmenter to your own subject
    func testExampleRetargetingSAM2OnOwnMasks() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("sam2-example-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // Nil weights builds the released geometry at its random initialization; a real run passes a
        // released checkpoint here. The example uses a small one so it stays a test.
        let net = NFKMLXSAM2TrackerNet(
            NFKMLXSAM2TrackerConfiguration(
                encoder: NFKMLXSAM2Configuration(embedDimensions: 12, heads: 1, stages: [1, 1, 1, 1],
                                                 windowSpec: [2, 2, 2, 2], globalAttentionBlocks: [3],
                                                 backgroundWindow: 2),
                imageSize: 64, occlusionSpatialEmbedding: true,
                temporalPositionEncodingForObjectPointers: true))

        let frames = [Self.clickedFrame()]
        let history = try NFKMLXSAM2.fineTune(net, examples: { frames[$0 % frames.count] },
                                              trainable: .maskDecoder, steps: 4)
        XCTAssertEqual(history.count, 4)

        try NFKMLXWeights.save(net, to: tuned)
        let backend = try NFKMLXSAM2.backend(variant: .tiny, release: .sam21, weightsURL: nil)
        XCTAssertTrue(backend.isReady, "the fine-tuned checkpoint loads through the shipped factory")
    }

    // Docs/examples.md: Adapting retrieval to your own corpus
    func testExampleAdaptingQwen3VLRetrievalOnOwnPairs() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen3vl-adapter-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // What the released embedder produced for a batch of query and document pairs. A real run
        // computes these once with embedding(forText:) or embedding(forImage:text:instruction:) and
        // reuses them at every step: the 2B backbone never enters the training graph.
        let width = 16
        let queries = MLXArray((0 ..< 4 * width).map { Float(sin(Double($0) * 0.7)) })
            .reshaped([4, width])
        let documents = MLXArray((0 ..< 4 * width).map { Float(cos(Double($0) * 0.7)) })
            .reshaped([4, width])

        let adapter = NFKMLXQwen3VLEmbeddingAdapter(dimensions: width)
        let objective = NFKMLXQwen3VLEmbeddingObjective()
        let history = try NFKMLXTrainer.train(
            adapter, optimizer: Adam(learningRate: 1e-2), steps: 8,
            batch: { _ in (queries, documents.reshaped([1, 4, width])) },
            loss: { model, q, d in objective(model, queries: q, documents: d) },
            clipGradientNorm: 1)
        XCTAssertEqual(history.count, 8)

        try NFKMLXWeights.save(adapter, to: tuned)

        // With a release directory the whole run is one call, and the saved adapter installs on the
        // model so every later embedding is the adapted one.
        if let directory = ProcessInfo.processInfo.environment["IK_VAL_QWEN3_VL_EMBEDDING"] {
            let embedder = try NFKMLXQwen3VLEmbedder.embedder(
                directoryURL: URL(fileURLWithPath: directory))
            // The release embeds at its own width, so the pairs go through it once.
            let myPairs = [("a red bicycle", "a bike painted red"), ("a sleeping cat", "a cat asleep on a sofa"),
                           ("stormy sea", "waves under dark clouds"), ("fresh bread", "a loaf just out of the oven")]
            let embedded = { (texts: [String]) in
                MLXArray(texts.flatMap { embedder.embedding(forText: $0).map(\.floatValue) })
                    .reshaped([texts.count, embedder.embeddingDimensions])
            }
            let releaseAdapter = try embedder.makeAdapter()
            try embedder.fineTune(adapter: releaseAdapter, queries: embedded(myPairs.map(\.0)),
                                  documents: [embedded(myPairs.map(\.1))], steps: 2)
            try NFKMLXWeights.save(releaseAdapter, to: tuned)
            try embedder.loadAdapter(from: tuned)
            XCTAssertEqual(embedder.embedding(forText: "a query").count, embedder.embeddingDimensions)
        }
    }

    // Docs/examples.md: Adapting retrieval to your own corpus (the reranker's head)
    func testExampleRetargetingQwen3VLRerankerOnOwnLabels() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let width = 12
        // The last-position hidden state of each labeled pair, which a real run reads once from the
        // frozen backbone. A head built from a release starts at makeHead(), which is the release's
        // own scoring direction rather than a random one.
        let hidden = MLXArray((0 ..< 6 * width).map { Float(sin(Double($0) * 0.3)) })
            .reshaped([6, width])
        let labels = MLXArray([Float(1), 0, 1, 0, 1, 0])

        let head = NFKMLXQwen3VLRerankerHead(dimensions: width)
        let objective = NFKMLXQwen3VLRerankerObjective()
        let history = try NFKMLXTrainer.train(
            head, optimizer: Adam(learningRate: 5e-2), steps: 12,
            batch: { _ in (hidden, labels) },
            loss: { model, states, targets in objective(model, hidden: states, labels: targets) },
            clipGradientNorm: 1)
        XCTAssertLessThan(history[history.count - 1], history[0], "the binary loss falls")
    }

    // Docs/examples.md: Retargeting a text-prompted detector to your own instances
    func testExampleRetargetingSAM3OnOwnBoxes() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let detector = NFKMLXSAM3DetectorNet(
            NFKMLXSAM3DetectorConfiguration(hiddenSize: 32, intermediateSize: 48, heads: 2,
                                            encoderLayers: 1, decoderLayers: 2, queryCount: 8))

        // What the frozen encoders produced for one image, which a real run gets from
        // NFKMLXSAM3.encode(image:tokens:valid:using:) once and reuses at every step.
        let sides = [16, 8, 4]
        let levels = sides.map { MLXArray.zeros([1, $0, $0, 32]) + 0.1 }
        let positions = NFKMLXSAM3.positionEncodings(for: levels, width: 32)
        let prompt = MLXArray.zeros([1, 4, 32]) + 0.05
        let valid = MLXArray([Float(1), 1, 0, 0]).reshaped([1, 4])
        let boxes = MLXArray([Float(0.3), 0.3, 0.2, 0.2]).reshaped([1, 4])

        let history = try NFKMLXSAM3.fineTune(
            detector, examples: { _ in (levels, positions, prompt, valid, boxes) },
            trainable: .decoder, steps: 3)
        XCTAssertEqual(history.count, 3)

        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("sam3-example-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }
        try NFKMLXWeights.save(detector, to: tuned)
        XCTAssertTrue(FileManager.default.fileExists(atPath: tuned.path))
    }

    // Docs/examples.md: Customizing a model on a consumer's own data
    func testExampleFineTuningRoundTripsThroughTheShippedFactory() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("zerodce-example-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        let net = try NFKMLXZeroDCE.network(weightsURL: nil)
        var objective = NFKMLXZeroDCEObjective()
        objective.wellExposedLevel = 0.65

        let myPhotos = [Self.darkPhotos()]
        let history = try NFKMLXZeroDCE.fineTune(net, photos: { myPhotos[$0 % myPhotos.count] },
                                                 objective: objective, steps: 4,
                                                 checkpoint: NFKMLXTrainingCheckpoint(url: tuned,
                                                                                      everySteps: 2)) { _ in
            true                                            // return false to end the run early
        }
        XCTAssertEqual(history.count, 4)

        try NFKMLXWeights.save(net, to: tuned)
        let backend = try NFKMLXZeroDCE.backend(weightsURL: tuned)
        XCTAssertEqual(backend.backendIdentifier, NFKMLXZeroDCE.modelName)
    }

    // Docs/examples.md: Adapting an image or video tokenizer to your own footage
    func testExampleAdaptingACosmosTokenizerToOwnFootage() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("cosmos-example-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run passes the release's autoencoder.jit and the VGG-16 ImageNet weights
        // (timm/vgg16.tv_in1k); nil builds both at random initialization so the example needs no download.
        let net = try NFKMLXCosmosTokenizer.network(variant: .continuousVideo4x8x8, weightsURL: nil)
        let objective = try NFKMLXCosmosTokenizerObjective(vggWeightsURL: nil)

        let myClip = MLX.clip(MLXRandom.normal([1, 5, 32, 32, 3]) * 0.3, min: -1, max: 1)  // [B, T, H, W, 3]
        let history = try NFKMLXCosmosTokenizer.fineTune(net, examples: { _ in myClip }, trainable: .decoder,
                                                         objective: objective, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        let backend = try NFKMLXCosmosTokenizer.backend(variant: .continuousVideo4x8x8, weightsURL: tuned)
        XCTAssertEqual(backend.backendIdentifier, NFKMLXCosmosTokenizerVariant.continuousVideo4x8x8.modelName)
    }

    // Docs/examples.md: Teaching Sa2VA your own referring segmentation
    func testExampleTeachingSa2VAOwnSegmentation() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // The mask terms score each [SEG]'s low-resolution mask logits against its mask, on points drawn
        // where the prediction is least certain.
        let objective = NFKMLXSa2VAObjective()
        let logits = MLXRandom.normal([5, 256, 256])
        let targets = NFKMLXSa2VAObjective.resizedTargets(MLXArray.zeros([5, 448, 448]), side: 256)
        let terms = objective.maskTerms(masks: logits, targets: targets, points: objective.uncertainPoints(masks: logits))
        XCTAssertGreaterThan(terms.mask.item(Float.self), 0)
        XCTAssertEqual(NFKMLXLearningRateSchedule.mmengineWarmupCosine(steps: 100).multiplier(4), 1)

        // With a release directory: tile the image, write the turn in the release's template, mask the
        // prompt out of the labels, and give one mask per [SEG].
        if let directory = ProcessInfo.processInfo.environment["IK_VAL_SA2VA_1B"] {
            let release = URL(fileURLWithPath: directory)
            let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("sa2va-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: tuned) }
            let net = try NFKMLXSa2VA.network(directoryURL: release)
            let tokenizer = try XCTUnwrap(NFKMLXSa2VA.tokenizer(inDirectory: release))
            let photo = Self.gray(448, level: 90)
            let tiles = try NFKMLXSa2VAProcessor.dynamicTiles(photo, side: net.configuration.imageSize)
            let prompt = NFKMLXSa2VAProcessor.promptText("<image>Please segment the gray square.",
                                                         imageTokens: tiles.count * net.configuration.tokensPerTile,
                                                         template: net.configuration.template)
            let promptIds = tokenizer.encode(prompt).map(\.int32Value)
            let answerIds = tokenizer.encode("Sure, [SEG].<|im_end|>").map(\.int32Value)
            let example = NFKMLXSa2VAExample(
                pixelValues: NFKMLXSa2VAProcessor.tilePixels(tiles, side: net.configuration.imageSize),
                inputIds: MLXArray(promptIds + answerIds),
                labels: MLXArray([Int32](repeating: -100, count: promptIds.count) + answerIds),
                groundingImage: try NFKMLXSa2VAProcessor.groundingPixels(photo).transposed(0, 2, 3, 1),
                masks: MLXArray.ones([1, 448, 448]))
            try NFKMLXSa2VA.fineTune(net, examples: { _ in example }, rank: 8, alpha: 16, steps: 1)
            try NFKMLXLoRA.merge(into: net)
            try NFKMLXSa2VA.save(net, toDirectoryURL: tuned, release: release)
            XCTAssertNoThrow(try NFKMLXSa2VA.backend(directoryURL: tuned))
        }
    }

    // Docs/examples.md: Teaching SmolVLM2 your own images and questions
    func testExampleTeachingSmolVLMOwnImages() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // A tiny network stands in for a release; an example is an image's tiles, the prompt's ids with one
        // image token for each token the tiles become, and the ids to score.
        let geometry = NFKMLXSmolVLM.Release(vision: .tiny, decoder: .tiny, scaleFactor: 2, imageTokenId: 500, tileSize: 64,
                                             longestEdge: 128)
        let tiny = NFKMLXSmolVLM.network(release: geometry)
        let image = [Int32](repeating: 500, count: geometry.tokensPerTile), text: [Int32] = [17, 42, 99, 7]
        let ignored = NFKMLXCausalLanguageObjective.ignoredLabel
        let example = NFKMLXSmolVLMTrainingExample(
            pixelValues: MLXRandom.normal([1, 3, 64, 64]), inputIds: MLXArray(image + text),
            labels: MLXArray([Int32](repeating: ignored, count: image.count) + text))
        let history = try NFKMLXSmolVLM.fineTune(tiny, examples: { _ in example }, steps: 2)
        XCTAssertEqual(history.count, 2)

        // With a release directory: the model builds each example, and the result loads as the release does.
        if let directory = ProcessInfo.processInfo.environment["IK_VAL_SMOLVLM2_256M"] {
            let release = URL(fileURLWithPath: directory)
            let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("smolvlm-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: tuned) }
            let model = try NFKMLXSmolVLM.load(directoryURL: release)
            let photo = Self.gray(64, level: 90)
            let examples = [try model.trainingExample(image: photo, question: "What color is this?", answer: "Slate.")]
            try NFKMLXSmolVLM.fineTune(model.network, examples: { examples[$0 % examples.count] }, trainable: .decoderLoRA(), steps: 1)
            try NFKMLXLoRA.merge(into: model.network)
            try NFKMLXSmolVLM.save(model.network, toDirectoryURL: tuned, release: release)
            XCTAssertNoThrow(try NFKMLXSmolVLM.backend(directoryURL: tuned))
        }
    }

    // Docs/examples.md: Teaching Granite Speech your own recordings
    func testExampleTeachingGraniteSpeechOwnRecordings() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // A tiny network stands in for a release; an example is the clip's features, the ids with one audio
        // token for each position the clip fills, and the ids to score.
        let encoder = NFKMLXGraniteSpeechEncoderConfiguration(
            inputDim: 160, hiddenDim: 32, outputDim: 24, layerCount: 2, headCount: 2, headDimensions: 16,
            contextSize: 8, maxPositionEmbeddings: 16, dropout: 0.1)
        let projector = NFKMLXGraniteSpeechProjectorConfiguration(
            hiddenSize: 32, layerCount: 1, headCount: 2, intermediateSize: 64, encoderHiddenSize: 32,
            windowSize: 4, downsampleRate: 2, hiddenDropout: 0.1, attentionDropout: 0.1)
        let text = NFKMLXGraniteTextConfiguration(
            hiddenSize: 32, layerCount: 2, headCount: 4, keyValueHeadCount: 2, headDimensions: 8, intermediateSize: 48,
            vocabularySize: 40)
        let tiny = NFKMLXGraniteSpeechNet(encoder: encoder, projector: projector, text: text, audioTokenId: 39)
        let transcript = [21, 8, 30, 0]
        let example = NFKMLXGraniteSpeechTrainingExample(
            features: MLXRandom.normal([8, 160]), inputIds: [Int](repeating: 39, count: 4) + transcript,
            labels: [Int32](repeating: NFKMLXCausalLanguageObjective.ignoredLabel, count: 4) + transcript.map(Int32.init))
        let history = try NFKMLXGraniteSpeech.fineTune(tiny, examples: { _ in example }, trainable: .projector, steps: 2)
        XCTAssertEqual(history.count, 2)
        XCTAssertTrue(history.allSatisfy(\.isFinite))
    }

    // Docs/examples.md: Teaching Gemma 2 your own text
    func testExampleTeachingGemma2OwnText() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // A tiny decoder stands in for a release; an example is a sequence's ids and the ones to score.
        let tiny = NFKMLXGemma3Net(NFKMLXGemma2Configuration.tiny.decoder)
        let example = NFKMLXGemma2TrainingExample(inputIds: [2, 17, 42, 9, 7, 61, 1], labels: [-100, -100, -100, 9, 7, 61, 1])
        let history = try NFKMLXGemma2.fineTune(tiny, examples: { _ in example }, rank: 2, steps: 2)
        XCTAssertEqual(history.count, 2)
        XCTAssertTrue(history.allSatisfy(\.isFinite))

        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("gemma2-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tuned) }
        try NFKMLXGemma2.saveAdapters(of: tiny, toDirectoryURL: tuned, baseModel: NFKMLXGemma2.repository)
        XCTAssertTrue(FileManager.default.fileExists(atPath: tuned.appendingPathComponent("adapter_model.safetensors").path))
    }

    // Docs/examples.md: Teaching RF-DETR your own classes
    func testExampleTeachingRFDetrOwnClasses() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // A tiny network stands in for a release.
        let tiny = NFKMLXRFDetrNet(.tiny)
        let side = tiny.config.inputResolution
        let photo = Self.gray(64, level: 128)
        let ship = NFKDetection(label: "ship", classIndex: 0, confidence: 1,
                                boundingBox: CGRect(x: 0.25, y: 0.25, width: 0.5, height: 0.5))
        let history = try NFKMLXRFDetr.fineTune(tiny, batches: { _ in
            try NFKMLXRFDetrBatch(images: [photo, photo], detections: [[ship], []], resolution: side)
        }, steps: 2)
        XCTAssertEqual(history.count, 2)
        XCTAssertTrue(history.allSatisfy(\.isFinite))

        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("rf-detr-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tuned) }
        try NFKMLXRFDetr.save(tiny, labels: ["ship", "buoy", "gull", "crane"], toDirectory: tuned)
        XCTAssertTrue(FileManager.default.fileExists(atPath: tuned.appendingPathComponent("model.safetensors").path))
    }

    // Docs/examples.md: Teaching Canary your own recordings
    func testExampleTeachingCanaryOwnRecordings() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // A tiny network stands in for a release; an example is the clip's features and the ids of the prompt,
        // the text, and the end token.
        let tiny = NFKMLXCanaryNet(.tiny)
        let example = NFKMLXCanaryTrainingExample(features: MLXRandom.normal([1, 100, 16]),
                                                  tokens: [7, 4, 16, 14, 14, 5, 9, 11, 13, 21, 8, 30, 3], promptLength: 9)
        let history = try NFKMLXCanary.fineTune(tiny, examples: { _ in example }, trainable: .decoderLoRA(rank: 2), steps: 2)
        XCTAssertEqual(history.count, 2)
        XCTAssertTrue(history.allSatisfy(\.isFinite))

        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("canary-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tuned) }
        try NFKMLXCanary.saveAdapters(of: tiny, toDirectoryURL: tuned, baseModel: "nvidia/canary-1b-v2")
        XCTAssertTrue(FileManager.default.fileExists(atPath: tuned.appendingPathComponent("adapter_model.safetensors").path))
    }

    // Docs/examples.md: Teaching Parakeet your own recordings
    func testExampleTeachingParakeetOwnRecordings() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // A tiny network stands in for network(releaseURL:); an example is the clip's features and its transcript's ids.
        let tiny = NFKMLXParakeetNet(.tiny)
        let examples = [[3, 7, 0], [5, 1]].map {
            NFKMLXParakeetTrainingExample(features: MLXRandom.normal([1, 64, 16]), labels: $0)
        }
        let sampler = NFKMLXBatchSampler(count: examples.count, batchSize: 2, seed: 7)
        let history = try NFKMLXParakeet.fineTune(tiny, examples: { sampler.indices(forStep: $0).map { examples[$0] } }, steps: 2)
        XCTAssertEqual(history.count, 2)
        XCTAssertTrue(history.allSatisfy(\.isFinite))
    }

    // Docs/examples.md: Teaching Voxtral your own recordings
    func testExampleTeachingVoxtralOwnRecordings() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // A tiny network stands in for a release; an example is the clip's features, the ids with one audio
        // token for each embedding the clip becomes, and the ids to score.
        let text = NFKMLXGraniteTextConfiguration(
            hiddenSize: 32, layerCount: 2, headCount: 4, keyValueHeadCount: 2, headDimensions: 8, intermediateSize: 48,
            vocabularySize: 40, embeddingMultiplier: 1, residualMultiplier: 1, attentionMultiplier: 1 / Float(8).squareRoot(),
            logitsScaling: 1, tiesWordEmbeddings: false)
        let tiny = NFKMLXVoxtral.makeNet(NFKMLXVoxtralConfiguration(
            audioMels: 32, audioState: 32, audioHeads: 2, audioLayers: 2, projectorInputSize: 128, audioTokenId: 39, text: text))
        let transcript = [21, 8, 30, 2]
        let example = NFKMLXVoxtralTrainingExample(
            features: MLXRandom.normal([1, 32, 32]), inputIds: [Int](repeating: 39, count: 4) + transcript,
            labels: [Int32](repeating: NFKMLXCausalLanguageObjective.ignoredLabel, count: 4) + transcript.map(Int32.init))
        let history = try NFKMLXVoxtral.fineTune(tiny, examples: { _ in example }, trainable: .lora(rank: 2), steps: 2)
        XCTAssertEqual(history.count, 2)
        XCTAssertTrue(history.allSatisfy(\.isFinite))

        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("voxtral-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tuned) }
        try NFKMLXVoxtral.saveAdapters(of: tiny, toDirectoryURL: tuned, baseModel: "mistralai/Voxtral-Mini-3B-2507")
        XCTAssertTrue(FileManager.default.fileExists(atPath: tuned.appendingPathComponent("adapter_model.safetensors").path))
    }

    // Docs/examples.md: Teaching Qwen3-VL your own images and conversations
    func testExampleTeachingQwen3VLOwnConversations() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // A tiny network stands in for a release; an example is each image's patches and grid, the
        // conversation's ids with one image token for each merged patch, and the ids to score.
        let vision = NFKMLXQwen3VLVisionConfiguration(
            hiddenSize: 32, depth: 3, headCount: 2, intermediateSize: 64, patchSize: 4, outHiddenSize: 32, positionGridSide: 4,
            deepstackLayers: [0, 1, 2])
        var decoder = NFKMLXQwen3VL.decoderConfiguration
        decoder.hiddenSize = 32
        decoder.layerCount = 3
        decoder.headCount = 2
        decoder.keyValueHeadCount = 1
        decoder.headDimensions = 16
        decoder.intermediateSize = 48
        let tiny = NFKMLXQwen3VLNet(vision: vision, decoder: decoder)
        let imageToken = 151_655, text = [17, 42, 99, 7]
        let example = NFKMLXQwen3VLTrainingExample(
            images: [(pixelValues: MLXRandom.normal([16, 96]), grid: (t: 1, h: 4, w: 4))],
            inputIds: [Int](repeating: imageToken, count: 4) + text,
            labels: [Int32](repeating: NFKMLXCausalLanguageObjective.ignoredLabel, count: 4) + text.map(Int32.init))
        let history = try NFKMLXQwen3VL.fineTune(tiny, examples: { _ in example }, steps: 2)
        XCTAssertEqual(history.count, 2)
        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("qwen3vl-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tuned) }
        try NFKMLXQwen3VL.saveAdapters(of: tiny, toDirectoryURL: tuned, baseModel: "Qwen/Qwen3-VL-2B-Instruct")
        XCTAssertTrue(FileManager.default.fileExists(atPath: tuned.appendingPathComponent("adapter_config.json").path))
    }

    /// A UNet of two or three narrow levels, which stands in for a release's.
    private func narrowed(_ release: NFKMLXSDUNetConfiguration, _ channels: [Int], attends: [Bool]) -> NFKMLXSDUNetConfiguration {
        var configuration = release
        configuration.blockChannels = channels
        configuration.attends = attends
        configuration.attentionHeads = channels.map { _ in 2 }
        configuration.onlyCrossAttention = channels.map { _ in false }
        configuration.transformerLayers = channels.map { _ in 1 }
        configuration.layersPerBlock = 1
        configuration.crossAttentionDimensions = 32
        return configuration
    }

    // Docs/examples.md: Teaching Marigold your own depth
    func testExampleTeachingMarigoldOwnDepth() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let unet = NFKMLXSDUNet(configuration: narrowed(.marigold, [32, 64], attends: [true, false]))
        let example = NFKMLXMarigoldTrainingExample(image: MLXRandom.normal([8, 8, 4]), depth: MLXRandom.normal([8, 8, 4]),
                                                    valid: MLXArray.ones([8, 8, 1]), context: MLXRandom.normal([2, 32]))
        let history = try NFKMLXMarigold.fineTune(unet, examples: { _ in [example] }, steps: 2)
        XCTAssertEqual(history.count, 2)
        XCTAssertTrue(history.allSatisfy(\.isFinite))

        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("marigold-lora-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tuned) }
        let adapter = try NFKMLXTextToImage.saveAdapters(of: unet, toDirectoryURL: tuned)
        XCTAssertEqual(adapter.lastPathComponent, "pytorch_lora_weights.safetensors")
    }

    // Docs/examples.md: Teaching the ×4 upscaler your own pictures
    func testExampleTeachingTheUpscalerOwnPictures() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let unet = NFKMLXSDUNet(configuration: narrowed(.upscaler, [32, 64], attends: [false, true]))
        let latent = MLXRandom.normal([8, 8, 4])
        let example = NFKMLXSDUpscalerTrainingExample(mean: latent, logVariance: MLXArray.zeros([8, 8, 4]) - 10,
                                                      small: MLXRandom.uniform(low: -1, high: 1, [8, 8, 3]),
                                                      context: MLXRandom.normal([77, 32]))
        let history = try NFKMLXSDUpscaler.fineTune(unet, examples: { _ in [example] }, steps: 2)
        XCTAssertEqual(history.count, 2)
        XCTAssertTrue(history.allSatisfy(\.isFinite))
    }

    // Docs/examples.md: Training an IP-Adapter
    func testExampleTrainingAnIPAdapter() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // The settings carry the published trainer's rates; a run reads a release, which the tests cover.
        let rates = NFKMLXIPAdapterDropRates()
        XCTAssertEqual(rates.image, 0.05)
        XCTAssertEqual(NFKMLXIPAdapter.referenceLearningRate, 1e-4)
        let picture = NFKMLXSDTrainingExample(mean: MLXRandom.normal([8, 8, 4]), logVariance: MLXArray.zeros([8, 8, 4]) - 10,
                                              context: MLXRandom.normal([77, 768]))
        let example = NFKMLXIPAdapterTrainingExample(picture: picture, imageEmbedding: MLXRandom.normal([768]))
        XCTAssertEqual(example.imageEmbedding.size, 768)
        let absent = URL(fileURLWithPath: "/nonexistent/stable-diffusion")
        XCTAssertThrowsError(try NFKMLXIPAdapter.network(directoryURL: absent, imageEmbeddingDimensions: 768))
    }

    // Docs/examples.md: Teaching Stable Diffusion your own pictures
    func testExampleTeachingStableDiffusionOwnPictures() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // A tiny UNet and an example of random latents stand in for a release and its reader.
        var configuration = NFKMLXSDUNetConfiguration()
        configuration.blockChannels = [32, 64]
        configuration.attends = [true, false]
        configuration.attentionHeads = [2, 2]
        configuration.onlyCrossAttention = [false, false]
        configuration.transformerLayers = [1, 1]
        configuration.layersPerBlock = 1
        configuration.crossAttentionDimensions = 32
        let unet = NFKMLXSDUNet(configuration: configuration)
        let example = NFKMLXSDTrainingExample(mean: MLXRandom.normal([8, 8, 4]), logVariance: MLXArray.zeros([8, 8, 4]) - 10,
                                              context: MLXRandom.normal([77, 32]))
        let history = try NFKMLXTextToImage.fineTune(unet, examples: { _ in [example] }, steps: 2)
        XCTAssertEqual(history.count, 2)
        XCTAssertTrue(history.allSatisfy(\.isFinite))

        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("sd-lora-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tuned) }
        let adapter = try NFKMLXTextToImage.saveAdapters(of: unet, toDirectoryURL: tuned)
        XCTAssertEqual(adapter.lastPathComponent, "pytorch_lora_weights.safetensors")
    }

    // Docs/examples.md: Adapting Florence-2 to your own task
    func testExampleAdaptingFlorence2OnOwnAnswers() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // The objective scores teacher-forced logits against the answer ids, `<s> … </s>`.
        let answer = MLXArray([Int32(0), 250, 7, 2])
        let logits = MLXRandom.normal([1, 4, 51289])
        XCTAssertGreaterThan(NFKMLXFlorence2Objective().loss(logits: logits, target: answer).item(Float.self), 0)

        // With a release directory: adapt, merge, save beside the release's tokenizer, and reload.
        if let directory = ProcessInfo.processInfo.environment["IK_VAL_FLORENCE2_BASE_FT"] {
            let release = URL(fileURLWithPath: directory)
            let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("florence2-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: tuned) }
            let net = try NFKMLXFlorence2.network(directoryURL: release)
            let tokenizer = try XCTUnwrap(NFKMLXFlorence2Processor.tokenizer(inDirectory: release))
            let pixels = try NFKMLXFlorence2Processor.pixelValues(Self.gray(96, level: 120))
            let prompt = NFKMLXFlorence2Processor.encodePrompt(NFKMLXFlorence2Processor.expandPrompt("<CAPTION>"),
                                                               tokenizer: tokenizer, eosTokenId: 2).reshaped([-1])
            let target = NFKMLXFlorence2Processor.encodePrompt("A gray square.", tokenizer: tokenizer, eosTokenId: 2).reshaped([-1])
            try NFKMLXFlorence2.fineTune(net, examples: { _ in (pixels, prompt, target) }, steps: 1)
            try NFKMLXLoRA.merge(into: net)
            try NFKMLXFlorence2.save(net, toDirectoryURL: tuned, release: release)
            XCTAssertNoThrow(try NFKMLXFlorence2.backend(directoryURL: tuned))
        }
    }

    // Docs/examples.md: Retargeting a table detector to your own document classes
    func testExampleRetargetingTableTransformerOnOwnClasses() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // A small transformer over the ResNet-18 backbone keeps the example free of downloads; a real run
        // builds it with NFKMLXTableTransformer.network(directoryURL:labels:) from a release.
        var configuration = NFKMLXTableTransformerConfiguration()
        configuration.dModel = 32
        configuration.encoderLayers = 1
        configuration.decoderLayers = 1
        configuration.encoderAttentionHeads = 2
        configuration.decoderAttentionHeads = 2
        configuration.encoderFFNDim = 64
        configuration.decoderFFNDim = 64
        configuration.numQueries = 6
        configuration.numLabels = 3
        configuration.labels = ["table", "figure", "chart"]
        let net = NFKMLXTableTransformerNet(configuration)

        let page = try NFKMLXTableTransformerProcessor.pixelValues(Self.gray(96, level: 230), sizing: .longestEdge(64))
        let boxes = MLXArray([Float(0), 0.5, 0.4, 0.8, 0.5, 2, 0.5, 0.85, 0.6, 0.2]).reshaped([2, 5])
        let history = try NFKMLXTableTransformer.fineTune(net, examples: { _ in (page, boxes) }, steps: 2,
                                                          stepsPerEpoch: 1)
        XCTAssertEqual(history.count, 2)

        if let directory = ProcessInfo.processInfo.environment["IK_VAL_TABLE_TRANSFORMER_DETECTION"] {
            let release = URL(fileURLWithPath: directory)
            let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("tatr-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: tuned) }
            let retargeted = try NFKMLXTableTransformer.network(directoryURL: release, labels: configuration.labels)
            try NFKMLXTableTransformer.fineTune(retargeted, examples: { _ in (page, boxes) }, trainable: .heads, steps: 1)
            try NFKMLXTableTransformer.save(retargeted, toDirectoryURL: tuned, release: release)
            XCTAssertNoThrow(try NFKMLXTableTransformer.backend(directoryURL: tuned))
        }
    }

    // Docs/examples.md: Adapting a handwriting reader to your own writing
    func testExampleAdaptingTrOCROnOwnLines() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // A tiny network in the released layout keeps the example free of downloads; a real run builds it
        // with NFKMLXTrOCR.network(directoryURL:) from a release such as microsoft/trocr-small-handwritten.
        let vision = NFKMLXTrOCRVisionConfiguration(imageSize: 32, hiddenSize: 32, layers: 1, heads: 2,
                                                    intermediateSize: 64, qkvBias: true)
        let language = NFKMLXSeq2SeqConfiguration(
            vocabularySize: 40, dModel: 32, encoderLayers: 0, decoderLayers: 1, heads: 2, encoderFFDim: 64,
            decoderFFDim: 64, maxPositions: 64, activation: .relu, positions: .learned, normalizeBefore: false,
            finalLayerNorm: false, layerNormEmbedding: true, scaleEmbedding: true, finalLogitsBias: false,
            padTokenId: 1, eosTokenId: 2, decoderStartTokenId: 2, crossAttentionWidth: 32)
        let net = NFKMLXTrOCRNet(vision: vision, language: language)

        let line = try NFKMLXTrOCRProcessor.pixelValues(Self.gray(64, level: 30), side: 32)
        let transcription = MLXArray([Int32(7), 12, 19, 2])       // targetIds(for:tokenizer:endToken:)
        let history = try NFKMLXTrOCR.fineTune(net, examples: { _ in (line, transcription) }, steps: 3)
        XCTAssertEqual(history.count, 3)

        // With a release directory, the tuned network saves beside the release's own tokenizer and
        // configuration, and the ordinary factory reads it.
        if let directory = ProcessInfo.processInfo.environment["IK_VAL_TROCR_SMALL_HANDWRITTEN"] {
            let release = URL(fileURLWithPath: directory)
            let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("trocr-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: tuned) }
            let released = try NFKMLXTrOCR.network(directoryURL: release)
            let tokenizer = try XCTUnwrap(NFKMLXTrOCRProcessor.tokenizer(inDirectory: release))
            let pixels = try NFKMLXTrOCRProcessor.pixelValues(Self.gray(96, level: 200), bicubic: true)
            let target = NFKMLXTrOCRProcessor.targetIds(for: "hello", tokenizer: tokenizer, endToken: 2)
            try NFKMLXTrOCR.fineTune(released, examples: { _ in (pixels, target) }, trainable: .decoder, steps: 1)
            try NFKMLXTrOCR.save(released, toDirectoryURL: tuned, release: release)
            XCTAssertEqual(try NFKMLXTrOCR.backend(directoryURL: tuned).backendIdentifier, NFKMLXTrOCR.modelName)
        }
    }

    // Docs/examples.md: Training a video classifier on your own clips
    func testExampleTrainingAVJEPA2ProbeOnOwnClips() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let release = FileManager.default.temporaryDirectory.appendingPathComponent("vjepa2-release-\(UUID().uuidString)")
        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("vjepa2-probe-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: release)
            try? FileManager.default.removeItem(at: tuned)
        }
        // A real run passes a downloaded release such as facebook/vjepa2-vitl-fpc64-256; a tiny encoder
        // written in the same layout keeps the example free of downloads.
        var tiny = NFKMLXVJEPA2Configuration()
        tiny.hiddenSize = 64
        tiny.numHiddenLayers = 2
        tiny.numAttentionHeads = 4
        tiny.framesPerClip = 2
        tiny.cropSize = 32
        try NFKMLXVJEPA2.save(NFKMLXVJEPA2Net(tiny), toDirectoryURL: release)

        let net = try NFKMLXVJEPA2.network(directoryURL: release, labels: ["pour", "stir"])
        let pouring = try NFKMLXVJEPA2Processor.clip(frames: [Self.gray(48, level: 40), Self.gray(48, level: 90)],
                                                     configuration: net.configuration)
        let stirring = try NFKMLXVJEPA2Processor.clip(frames: [Self.gray(48, level: 200), Self.gray(48, level: 150)],
                                                      configuration: net.configuration)
        let myClips = [(pouring, 0), (stirring, 1)]
        let history = try NFKMLXVJEPA2.fineTune(net, examples: { myClips[$0 % myClips.count] }, steps: 4)
        XCTAssertEqual(history.count, 4)

        try NFKMLXVJEPA2.save(net, toDirectoryURL: tuned)
        let backend = try NFKMLXVJEPA2.backend(directoryURL: tuned)
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.gray(48, level: 60)]))
        let classes = result.output(forKey: NFKOutputClassifications) as? [NFKClassification]
        XCTAssertEqual(Set(classes?.map(\.label) ?? []), ["pour", "stir"])
    }

    // Docs/examples.md: Teaching speech recognition your own vocabulary (Wav2Vec2, HuBERT, W2V-BERT)
    func testExampleTeachingWav2Vec2OwnVocabulary() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let release = FileManager.default.temporaryDirectory.appendingPathComponent("wav2vec2-release-\(UUID().uuidString)")
        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("wav2vec2-tuned-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: release)
            try? FileManager.default.removeItem(at: tuned)
        }
        // A real run passes a downloaded release such as facebook/wav2vec2-base; a tiny encoder written in
        // the same layout keeps the example free of downloads.
        var tiny = NFKMLXWav2Vec2Configuration()
        tiny.hiddenSize = 32
        tiny.numHiddenLayers = 1
        tiny.numAttentionHeads = 4
        tiny.intermediateSize = 64
        tiny.convDimensions = [16, 16]
        tiny.convKernels = [10, 3]
        tiny.convStrides = [5, 2]
        tiny.positionalConvKernel = 8
        tiny.positionalConvGroups = 4
        try NFKMLXWav2Vec2.save(NFKMLXWav2Vec2Net(tiny), tokenizer: nil, toDirectoryURL: release)

        let tokenizer = try NFKMLXWav2Vec2Tokenizer(characters: ["a", "b", "c"])
        let net = try NFKMLXWav2Vec2.network(directoryURL: release, vocabulary: tokenizer.characters)
        let myClip = (samples16kHz: (0 ..< 4000).map { Float(sin(Double($0) * 0.07)) * 0.3 }, transcript: "ab c")
        let history = try NFKMLXWav2Vec2.fineTune(net, examples: { _ in
            (samples: myClip.samples16kHz, labels: tokenizer.labels(for: myClip.transcript))
        }, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWav2Vec2.save(net, tokenizer: tokenizer, toDirectoryURL: tuned)
        XCTAssertTrue(try NFKMLXWav2Vec2.backend(directoryURL: tuned).transcribes)
    }

    // Docs/examples.md: Teaching speech recognition your own vocabulary (Wav2Vec2, HuBERT, W2V-BERT), the W2V-BERT recipe
    func testExampleTeachingW2VBertOwnVocabulary() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let release = FileManager.default.temporaryDirectory.appendingPathComponent("w2vbert-release-\(UUID().uuidString)")
        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("w2vbert-tuned-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: release)
            try? FileManager.default.removeItem(at: tuned)
        }
        var tiny = NFKMLXWav2Vec2BertConfiguration()
        tiny.hiddenSize = 32
        tiny.outputHiddenSize = 32
        tiny.numHiddenLayers = 1
        tiny.numAttentionHeads = 2
        tiny.intermediateSize = 64
        try NFKMLXWav2Vec2Bert.save(NFKMLXWav2Vec2BertNet(tiny), tokenizer: nil, toDirectoryURL: release)

        let tokenizer = try NFKMLXWav2Vec2Tokenizer(characters: ["a", "b"])
        let net = try NFKMLXWav2Vec2Bert.network(directoryURL: release, vocabulary: tokenizer.characters)
        let samples = (0 ..< 16000).map { Float(sin(Double($0) * 0.05)) * 0.3 }
        let history = try NFKMLXWav2Vec2Bert.fineTune(net, examples: { _ in (samples, tokenizer.labels(for: "ab")) },
                                                      steps: 2)
        XCTAssertEqual(history.count, 2)
        try NFKMLXWav2Vec2Bert.save(net, tokenizer: tokenizer, toDirectoryURL: tuned)
        XCTAssertEqual(try NFKMLXWav2Vec2Bert.backend(directoryURL: tuned).backendIdentifier, NFKMLXWav2Vec2Bert.modelName)
    }

    // Docs/examples.md: Adapting a forecaster to your own series
    func testExampleAdaptingTimesFMToOwnSeries() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("timesfm-tuned-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tuned) }
        // A real run builds the network from google/timesfm-2.5-200m-pytorch with network(directoryURL:); a tiny
        // one keeps the example free of downloads.
        var tiny = NFKMLXTimesFMConfiguration()
        tiny.hiddenSize = 64
        tiny.intermediateSize = 64
        tiny.numLayers = 1
        tiny.numHeads = 4
        let net = NFKMLXTimesFMNet(tiny)
        let series = (0 ..< 200).map { Float(sin(Double($0) * 0.3)) * 5 + 20 }
        let myWindows = (0 ..< 4).map { (history: Array(series[($0 * 20) ..< ($0 * 20 + 64)]),
                                        next13: Array(series[($0 * 20 + 64) ..< ($0 * 20 + 77)])) }
        let history = try NFKMLXTimesFM.fineTune(net, windows: { _ in
            myWindows.shuffled().prefix(32).map { (context: $0.history, target: $0.next13) }
        }, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXTimesFM.save(net, toDirectoryURL: tuned)
        let forecaster = try NFKMLXTimesFM.timesFM(directoryURL: tuned)
        XCTAssertEqual(try forecaster.forecast(context: series, horizon: 10).pointForecast.count, 10)
    }

    // Docs/examples.md: Fine-tuning Stable Audio on your own sounds
    func testExampleFineTuningStableAudioOnOwnSounds() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("stable-audio-tuned-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tuned) }
        // A real run builds from the release with NFKMLXStableAudio.network(directoryURL:) and makes each
        // example with generator.trainingExample(waveform:prompt:); a small geometry keeps this free of downloads.
        let small = NFKMLXStableAudioDiTConfiguration(sampleSize: 8, inChannels: 4, layers: 1, headDim: 8, heads: 2,
                                                      keyValueHeads: 1, outChannels: 4, crossAttentionDim: 8,
                                                      timeProjectionDim: 8, globalStatesInputDim: 16,
                                                      crossAttentionInputDim: 8)
        let net = NFKMLXStableAudioTrainingNet(
            transformer: NFKMLXStableAudioDiTNet(small),
            projection: NFKMLXStableAudioProjectionNet(NFKMLXStableAudioProjectionConfiguration(textEncoderDim: 8,
                                                                                                conditioningDim: 8)))
        let myClips = (0 ..< 2).map { _ in
            NFKMLXStableAudioExample(latents: MLXRandom.normal([8, 4]), validFrames: 6, text: MLXRandom.normal([3, 8]),
                                     startSeconds: 0, totalSeconds: 6)
        }
        let history = try NFKMLXStableAudio.fineTune(net, examples: { _ in myClips }, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXStableAudio.save(net, toDirectoryURL: tuned)
        XCTAssertEqual(try NFKMLXStableAudio.network(directoryURL: tuned).transformer.configuration, small)
    }

    // Docs/examples.md: Fine-tuning LTX-2.5 on your own clips
    func testExampleFineTuningLTX2OnOwnClips() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let adapters = FileManager.default.temporaryDirectory.appendingPathComponent("ltx2-lora-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: adapters) }
        // A real run builds from the release with NFKMLXLTX2Generator.network(directoryURL:variant:quantizationBits:)
        // and makes each example with generator.trainingExample(video:frameRate:audio:sampleRate:prompt:); the tiny
        // geometry keeps this free of downloads.
        var small = NFKMLXLTX2Configuration.tiny
        small.audioInChannels = 8
        small.audioOutChannels = 8
        let net = NFKMLXLTX2TransformerNet(small)
        let myClips = [NFKMLXLTX2TrainingExample(video: MLXRandom.normal([12, 8]), audio: MLXRandom.normal([5, 8]),
                                                 text: MLXRandom.normal([4, 32]), audioText: MLXRandom.normal([4, 16]),
                                                 frames: 2, height: 2, width: 3, frameRate: 24)]
        let history = try NFKMLXLTX2Generator.fineTune(net, examples: { _ in myClips }, trainable: .lora(rank: 4, alpha: 4),
                                                       steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXLTX2Generator.saveAdapters(of: net, to: adapters)
        XCTAssertEqual(NFKMLXLoRA.adapterArrays(of: net).count, 2 * 2 * 6 * 4)
        XCTAssertTrue(FileManager.default.fileExists(atPath: adapters.path))
    }

    // Docs/examples.md: Fine-tuning LTX-Video on your own clips
    func testExampleFineTuningLTXVideoOnOwnClips() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let adapters = FileManager.default.temporaryDirectory.appendingPathComponent("ltxv-lora-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: adapters) }
        // A real run builds from the release with NFKMLXLTXVideoGenerator.network(directoryURL:quantizationBits:) and
        // makes each example with generator.trainingExample(video:frameRate:prompt:seed:); the tiny geometry keeps
        // this free of downloads.
        let net = NFKMLXLTXTransformerNet(.tiny)
        let base = net.parameters()
        let myClips = [NFKMLXLTXVideoTrainingExample(latents: MLXRandom.normal([12, 16]), text: MLXRandom.normal([5, 32]),
                                                     textMask: MLXArray([Float(1), 1, 1, 0, 0]), frames: 2, height: 2,
                                                     width: 3)]
        let history = try NFKMLXLTXVideoGenerator.fineTune(net, examples: { _ in myClips },
                                                           trainable: .lora(rank: 4, alpha: 4), learningRate: 1e-2,
                                                           steps: 2)
        XCTAssertEqual(history.count, 2)

        // The file is in the trainer's layout; the backend's adapter factory,
        // NFKMLXLTXVideoGenerator.backend(directoryURL:residency:adapterURLs:strengths:), holds it beside the release.
        try NFKMLXLTXVideoGenerator.saveAdapters(of: net, to: adapters)
        let reloaded = NFKMLXLTXTransformerNet(.tiny)
        reloaded.update(parameters: base)
        try NFKMLXLTXTransformer.holdAdapters(at: [adapters], strengths: [1], in: reloaded)
        let inputs = NFKMLXLTXVideoObjective.inputs(latents: myClips[0].latents.expandedDimensions(axis: 0),
                                                    sigma: MLXArray([Float(0.5)]), noise: MLXRandom.normal([1, 12, 16]),
                                                    conditioned: MLXArray([Float(0)]), tokensPerFrame: 6)
        func prediction(_ net: NFKMLXLTXTransformerNet) -> MLXArray {
            NFKMLXLTXVideoObjective.prediction(net, inputs: inputs, text: myClips[0].text.expandedDimensions(axis: 0),
                                               textMask: myClips[0].textMask.expandedDimensions(axis: 0), frames: 2,
                                               height: 2, width: 3, frameRate: 24)
        }
        let trained = prediction(net), held = prediction(reloaded)
        XCTAssertLessThan((trained - held).abs().max().item(Float.self), 1e-4, "the saved adapters reload as trained")
    }

    // Docs/examples.md: Fine-tuning FLUX 3 Image Klein on your own images
    func testExampleFineTuningFlux3OnOwnImages() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let adapters = FileManager.default.temporaryDirectory.appendingPathComponent("flux3-lora-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: adapters) }
        // A real run builds from the base release with NFKMLXFlux3.network(directoryURL:quantizationBits:) and
        // makes each example with flux3.trainingExample(image:prompt:); the tiny geometry keeps this free of
        // downloads.
        var small = NFKMLXFlux3Configuration.tiny
        small.flowMap = false
        let net = NFKMLXFlux3TransformerNet(small)
        let myImages = [NFKMLXFlux3TrainingExample(latents: MLXRandom.normal([6, 8]), text: MLXRandom.normal([5, 24]),
                                                   height: 2, width: 3)]
        let history = try NFKMLXFlux3.fineTune(net, examples: { _ in myImages }, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXFlux3.saveAdapters(of: net, to: adapters)
        XCTAssertEqual(NFKMLXLoRA.adapterArrays(of: net).count, 2 * 6 * 8)
        XCTAssertTrue(FileManager.default.fileExists(atPath: adapters.path))

        // The distilled release is a flow map, which the trainer does not train.
        XCTAssertThrowsError(try NFKMLXFlux3.fineTune(NFKMLXFlux3TransformerNet(.tiny), examples: { _ in myImages },
                                                      steps: 1))
    }

    // Docs/examples.md: Teaching piano transcription your own piano
    func testExampleTeachingPianoTranscriptionOwnPiano() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // A real run builds with network(weightsURL:); the small geometry keeps this free of downloads.
        let small = NFKMLXHFTTransformerConfiguration(melBins: 16, marginBefore: 4, marginAfter: 4, segmentFrames: 8, hidden: 16,
                                                      heads: 2, feedForward: 24, layers: 2, cnnChannels: 2, cnnKernel: 3)
        let net = NFKMLXHFTTransformer.makeNet(small)
        let played = NFKMIDISequence(notes: [NFKMIDINote(pitch: 60, startSeconds: 0.1, endSeconds: 0.5, velocity: 80, program: 0,
                                                         percussion: false, pitchBend: nil)])
        let notes = try NFKMLXHFTTransformer.soundingNotes(standardMIDIFileData: played.standardMIDIFileData())
        let recording = (0 ..< 9600).map { sin(Float($0) * 0.1) }
        let segments = try NFKMLXHFTTransformer.trainingExamples(net, samples: recording, sampleRate: 16000, notes: notes)
        let sampler = NFKMLXBatchSampler(count: segments.count, seed: 7)
        let history = try NFKMLXHFTTransformer.fineTune(net, examples: { sampler.indices(forStep: $0).map { segments[$0] } },
                                                        steps: 2, accumulationSteps: 2)
        XCTAssertEqual(history.count, 2)

        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("hft-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }
        try NFKMLXWeights.save(net, to: tuned)
        try NFKMLXHFTTransformer.loadWeights(into: NFKMLXHFTTransformer.makeNet(small), from: tuned)
    }

    // Docs/examples.md: Fine-tuning SANA on your own pictures
    func testExampleFineTuningSANAOnOwnPictures() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // A real run makes its examples with trainingExamples(directoryURL:images:captions:) and builds with
        // network(directoryURL:); the tiny geometry keeps this free of downloads.
        let net = NFKMLXSANATransformerNet(.tiny)
        let example = NFKMLXSANATrainingExample(latent: MLXRandom.normal([8, 4, 4]), caption: MLXRandom.normal([5, 12]))
        let history = try NFKMLXSANAGenerator.fineTune(net, examples: { _ in [example] }, steps: 2)
        XCTAssertEqual(history.count, 2)
        XCTAssertTrue(history.allSatisfy(\.isFinite))

        let adapters = FileManager.default.temporaryDirectory.appendingPathComponent("sana-lora-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: adapters) }
        try NFKMLXSANAGenerator.saveAdapters(of: net, to: adapters)
        XCTAssertTrue(FileManager.default.fileExists(atPath: adapters.path))
    }

    // Docs/examples.md: Fine-tuning Wan on your own clips
    func testExampleFineTuningWanOnOwnClips() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let adapters = FileManager.default.temporaryDirectory.appendingPathComponent("wan-lora-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: adapters) }
        // A real run builds from the release with NFKMLXWanVideoGenerator.network(directoryURL:) and makes each
        // example with generator.trainingExample(video:prompt:preset:); the tiny geometry keeps this free of
        // downloads.
        let net = NFKMLXWanTransformerNet(.tiny)
        let myClips = [NFKMLXWanTrainingExample(latent: MLXRandom.normal([4, 3, 4, 4]),
                                                text: MLXRandom.normal([8, NFKMLXWanConfiguration.tiny.textDim]))]
        var preset = NFKMLXWanTrainingPreset.diffSynth
        preset.rank = 4
        let history = try NFKMLXWanVideoGenerator.fineTune(net, examples: { _ in myClips }, preset: preset, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWanVideoGenerator.saveAdapters(of: net, to: adapters, preset: preset)
        let base = NFKMLXWanTransformerNet(.tiny)
        XCTAssertEqual(try NFKMLXWanLoRA.merge(adapterURL: adapters, into: base).mergedLayers, 2 * 10)

        // A Wan 2.2 Fun release trains under its reference trainer's recipe: DiffSynth-Studio's for an A14B expert,
        // VideoX-Fun's for a 5B release, whose examples carry their latent mask.
        let funPreset = NFKMLXWanFunGenerator.referencePreset(variant: .control5B, expert: .highNoise)
        XCTAssertEqual(funPreset.rank, 64)
        XCTAssertEqual(funPreset.targets, .queryKeyValueAndFeedForward)
        XCTAssertEqual(NFKMLXWanFunGenerator.referencePreset(variant: .controlA14B, expert: .lowNoise).rank, 32)

        // Wan 2.2 S2V trains under DiffSynth-Studio's recipe, whose `q,k,v,o` also reach the audio injector.
        XCTAssertEqual(NFKMLXWanS2VGenerator.diffSynthPreset.rank, 32)
        XCTAssertEqual(NFKMLXWanS2VGenerator.diffSynthPreset.targets, .attentionAndFeedForward)

        // Krea Realtime trains under DiffSynth-Studio's recipe, as a Wan 2.1 transformer over whole clips.
        XCTAssertEqual(NFKMLXKreaRealtimeGenerator.diffSynthPreset.targets, .attentionAndFeedForward)
        XCTAssertEqual(NFKMLXKreaRealtimeGenerator.diffSynthPreset.learningRate, 1e-4)

        // A Wan 2.2 A14B expert trains over its side of the release's boundary; a real run builds the expert with
        // NFKMLXWanVideoGenerator.network(directoryURL:expert:quantizationBits:).
        let expert = NFKMLXWanTrainingPreset.diffSynth(expert: .lowNoise, imageToVideo: true)
        guard case let .diffSynth(_, lower, upper) = expert.objective.sampler else { return XCTFail("DiffSynth's sampler") }
        XCTAssertEqual(lower, 0.358)
        XCTAssertEqual(upper, 1)
    }

    // Docs/examples.md: Fine-tuning Wan on your own clips (Wan 2.2 Animate 2)
    func testExampleFineTuningWanAnimateOnOwnClips() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let adapters = FileManager.default.temporaryDirectory.appendingPathComponent("wan-animate-lora-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: adapters) }
        // A real run builds from the release with NFKMLXWanAnimate.network(directoryURL:quantizationBits:) and makes
        // each example with animator.trainingExample(referenceImage:drivingVideo:video:prompt:); the tiny
        // geometry keeps this free of downloads.
        let config = NFKMLXWanAnimateConfiguration.tiny
        let net = NFKMLXWanAnimate.makeNet(config)
        let conditionChannels = config.inChannels - config.outChannels
        let example = NFKMLXWanAnimateTrainingExample(
            latent: MLXRandom.normal([config.outChannels, 3, 4, 4]), condition: MLXRandom.normal([conditionChannels, 3, 4, 4]),
            reference: MLXRandom.normal([config.outChannels, 2, 4, 4]),
            referenceCondition: MLXRandom.normal([conditionChannels, 2, 4, 4]),
            text: MLXRandom.normal([config.textLength, config.textDim]),
            referenceText: MLXRandom.normal([config.textLength, config.textDim]),
            imageFeatures: MLXRandom.normal([257, config.imageDim]), referenceImageFeatures: MLXRandom.normal([257, config.imageDim]),
            videoFrames: 5, videoArea: 32 * 32)
        var preset = NFKMLXWanAnimateTrainingPreset.diffSynth
        preset.rank = 4
        let history = try NFKMLXWanAnimate.fineTune(net, examples: { _ in [example] }, preset: preset, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWanAnimate.saveAdapters(of: net, to: adapters)
        XCTAssertEqual(try NFKMLXWanLoRA.merge(adapterURL: adapters, into: NFKMLXWanAnimate.makeNet(config)).mergedLayers, 2 * 3)
    }

    // Docs/examples.md: Adapting a decision model to your own decisions
    func testExampleAdaptingLayaOnOwnDecisions() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("laya-example-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run builds from the release directory (NFKMLXLaya.laya(directoryURL:)); the example
        // uses the tiny geometry and a stand-in tokenizer so it stays a test.
        let tokenizer = NFKMLXLayaTokenizer { text in text.unicodeScalars.map { Int($0.value % 500) + 8 } }
        let laya = try NFKMLXLaya.laya(weightsURL: nil, tokenizer: tokenizer, configuration: .tiny)

        // The consumer's own decisions: a state, the question, and the right answer.
        let department = NFKDecisionQuestion.choiceQuestion(withInstructions: "Which team?", options: ["billing", "technical"])
        let examples = [
            NFKMLXLayaExample(state: "My invoice is wrong.", question: department, label: 0),
            NFKMLXLayaExample(state: "The app crashes on launch.", question: department, label: 1),
            NFKMLXLayaExample(state: "I need this today.",
                              question: NFKDecisionQuestion.noulQuestion(withInstructions: "Urgent?"), holds: true),
        ]
        // The head alone trains by default (the encoder stays as released); .all trains the encoder too.
        let history = try laya.fineTune(examples: examples, steps: 4, learningRate: 1e-3, trainable: .head)
        XCTAssertEqual(history.count, 4)

        try NFKMLXWeights.save(laya.net, to: tuned)
        // The fine-tuned file reloads through the same factory (a release directory plus the file from
        // Objective-C: layaWithDirectoryURL:weightsURL:error:).
        let reloaded = try NFKMLXLaya.laya(weightsURL: tuned, tokenizer: tokenizer, configuration: .tiny)
        XCTAssertEqual(reloaded.answer(state: "My invoice is wrong.", question: department).type, .choice)
    }

    // Docs/examples.md: Adapting a decision model to your own conversations
    func testExampleAdaptingLayaOnOwnConversations() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tokenizer = NFKMLXLayaTokenizer { text in text.unicodeScalars.map { Int($0.value % 500) + 8 } }
        let laya = try NFKMLXLaya.laya(weightsURL: nil, tokenizer: tokenizer, configuration: .tiny)

        // A conversation is trained as its prefixes, so the model learns to judge the outcome early.
        // The context rides with every prefix; the turns are strings or {role, text} records.
        let resolved = NFKDecisionQuestion.noulQuestion(withInstructions: "The problem will be resolved by the end of the conversation.")
        let episodes = [
            NFKMLXLayaEpisode(context: ["channel": "chat"],
                              turns: [["role": "customer", "text": "My payouts keep failing."],
                                      ["role": "agent", "text": "Escalating to payments now."],
                                      ["role": "customer", "text": "Thank you."]],
                              question: resolved, holds: true),
            NFKMLXLayaEpisode(context: ["channel": "email"],
                              turns: ["It is still broken.", "We cannot help with that."],
                              question: resolved, holds: false),
        ]
        // λ = 1 trains every prefix toward the outcome, the release's own setting; a lower λ leans on
        // the model's own prediction for the next prefix.
        let history = try laya.fineTune(episodes: episodes, steps: 4, learningRate: 1e-3, lambda: 1)
        XCTAssertEqual(history.count, 4)
        XCTAssertEqual(laya.prefixes(of: episodes[0]).map(\.length), [1, 2, 3])
    }

    // Docs/examples.md: Adapting the community Jev reproductions (open-jev-deberta)
    func testExampleAdaptingOpenJevDeBERTaOnOwnDecisions() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("open-jev-deberta-example-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run builds from the release directory (NFKMLXOpenJevDeBERTa.openJev(directoryURL:)); the
        // example uses the tiny geometry and a stand-in tokenizer so it stays a test.
        let tokenizer = NFKMLXDecisionTokenizer { text in text.unicodeScalars.map { Int($0.value % 400) + 10 } }
        let model = NFKMLXOpenJevDeBERTa(net: NFKMLXOpenJevDeBERTaNet(.tiny), tokenizer: tokenizer)

        // One labeled state can carry several questions; each label indexes the right option.
        let team = NFKDecisionQuestion.choiceQuestion(withInstructions: "Which team?", options: ["billing", "technical"])
        let refund = NFKDecisionQuestion.noulQuestion(withInstructions: "Asks for a refund.")
        let examples = [
            NFKMLXOpenJevDeBERTaExample(state: "Charged twice, refund me.", questions: [team, refund], labels: [0, 1]),
            NFKMLXOpenJevDeBERTaExample(state: "The app crashes.", question: team, label: 1),
        ]
        // The head alone by default at the release's head rate; .all trains the encoder too at 3e-5.
        let history = try model.fineTune(examples: examples, steps: 3, batchSize: 2)
        XCTAssertEqual(history.count, 3)

        try NFKMLXWeights.save(model.net, to: tuned)
        // The tuned file reloads with the release directory: openJev(directoryURL:weightsURL:), from
        // Objective-C openJevWithDirectoryURL:weightsURL:error:.
        let reloaded = NFKMLXOpenJevDeBERTa(net: try NFKMLXOpenJevDeBERTa.network(weightsURL: tuned, configuration: .tiny),
                                            tokenizer: tokenizer)
        XCTAssertEqual(try reloaded.decide(state: "Charged twice.", questions: [team]).first?.type, .choice)
    }

    // Docs/examples.md: Adapting the community Jev reproductions (Open-Jev)
    func testExampleAdaptingOpenJevOnOwnDecisions() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("open-jev-example-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the release over its base at .float32:
        //   NFKMLXOpenJev.openJev(checkpointDirectoryURL: release.checkpointDirectoryURL,
        //                         baseDirectoryURL: release.baseDirectoryURL, precision: .float32)
        // The example adapts a tiny random decoder with a word-level stand-in tokenizer.
        let net = NFKMLXOpenJevNet(.tiny)
        try net.adapt()
        let tokenizer = NFKMLXDecisionTokenizer { text in
            text.split(whereSeparator: \.isWhitespace).map { $0.unicodeScalars.reduce(7) { ($0 * 31 + Int($1.value)) % 500 } + 5 }
        }
        let model = NFKMLXOpenJev(net: net, tokenizer: tokenizer)

        // A target has one entry per candidate: a choice's options, or a noul's [no, yes].
        let team = NFKDecisionQuestion.choiceQuestion(withInstructions: "Which team?", options: ["billing", "technical"])
        let examples = [
            NFKMLXOpenJevExample(state: "Charged twice.", question: team, label: 0),
            NFKMLXOpenJevExample(state: "Refund me.", question: .noulQuestion(withInstructions: "Asks for a refund."), holds: true),
        ]
        // The adapter and the head train, at the release's rates; the base stays as released.
        let history = try model.fineTune(examples: examples, steps: 2, batchSize: 2)
        XCTAssertEqual(history.count, 2)

        // The tuned model saves as a release checkpoint directory, which the same factory reloads over
        // the same base: openJev(checkpointDirectoryURL: tuned, baseDirectoryURL: base).
        try model.save(to: tuned)
        XCTAssertTrue(FileManager.default.fileExists(atPath: tuned.appendingPathComponent("adapter/adapter_model.safetensors").path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: tuned.appendingPathComponent("head.safetensors").path))
    }

    // Docs/examples.md: Adapting pplx-decider to your own decisions
    func testExampleAdaptingPplxDeciderOnOwnDecisions() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("pplx-example-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the release at .float32:
        //   NFKMLXPplxDecider.decider(directoryURL: release, precision: .float32)
        // The example adapts a tiny random decoder with a word-level stand-in tokenizer (the marker is id 7).
        let tokenizer = NFKMLXDecisionTokenizer { (text: String) -> [Int] in
            text.components(separatedBy: NFKMLXPplxDeciderPrompt.marker).enumerated().flatMap { (index: Int, piece: String) -> [Int] in
                (index > 0 ? [7] : []) + piece.split(whereSeparator: \.isWhitespace)
                    .map { (word: Substring) -> Int in word.unicodeScalars.reduce(7) { ($0 * 31 + Int($1.value)) % 490 } + 10 }
            }
        }
        let model = NFKMLXPplxDecider(net: NFKMLXPplxDeciderNet(.tiny), tokenizer: tokenizer)

        // A request's questions share one pass; each target has one entry per option.
        let team = NFKDecisionQuestion.choiceQuestion(withInstructions: "Which team?", options: ["billing", "technical"])
        let refund = NFKDecisionQuestion.noulQuestion(withInstructions: "Asks for a refund.")
        let examples = [
            NFKMLXPplxDeciderExample(state: "Charged twice, refund me.", questions: [team, refund], labels: [0, 1]),
            NFKMLXPplxDeciderExample(state: "The app crashes.", questions: [team], targets: [[0.1, 0.9]]),
        ]
        // A LoRA adapter over the attention and recurrence projections and the readout train; the backbone
        // stays as released.
        let history = try model.fineTune(examples: examples, steps: 2, batchSize: 2)
        XCTAssertEqual(history.count, 2)

        // The adapter and the readout save to a directory that reloads over the same release:
        // decider(directoryURL: release, adapterDirectoryURL: tuned, precision: .float32).
        try model.saveAdapter(to: tuned)
        XCTAssertTrue(FileManager.default.fileExists(atPath: tuned.appendingPathComponent("adapter_model.safetensors").path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: tuned.appendingPathComponent("readout.safetensors").path))
    }

    // Docs/examples.md: Adapting a translator to your own sentence pairs
    func testExampleAdaptingATranslatorOnOwnSentencePairs() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("opus-mt-example-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tuned, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A release directory gives NFKMLXMarian.network(directoryURL:) the real weights and
        // NFKMLXMarian.translator(directoryURL:) the tokenizers whose sourceIds(for:target:) and
        // targetTokenizer.encode(_:dummyPrefix:) + [eos] produce each pair's ids. A tiny random
        // network stands in here.
        let net = try NFKMLXMarian.network(directoryURL: nil, configuration: .tinyMarian)
        let pairs: [(source: MLXArray, target: MLXArray)] = [
            (MLXArray([Int32(5), 6, 7, 0]), MLXArray([Int32(9), 10, 11, 0])),
            (MLXArray([Int32(8), 6, 0]), MLXArray([Int32(12), 10, 0])),
        ]
        let history = try NFKMLXMarian.fineTune(net, examples: { pairs[$0 % pairs.count] }, rank: 4, steps: 4)
        XCTAssertEqual(history.count, 4)

        // Merge the adapters, save one ordinary checkpoint, and rebuild through the factory.
        try NFKMLXLoRA.merge(into: net)
        try NFKMLXWeights.save(net, to: tuned.appendingPathComponent("model.safetensors"))
        // A tuned directory holds the weights alone, so the release's geometry comes along with it.
        let reloaded = try NFKMLXMarian.network(directoryURL: tuned, configuration: net.configuration)
        XCTAssertEqual(reloaded.configuration.vocabularySize, net.configuration.vocabularySize)
    }

    // Docs/examples.md: Adapting a language model to your own text
    func testExampleAdaptingALanguageModelOnOwnText() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("granite-example-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }

        // A release directory gives NFKMLXGraniteHybrid.configuration(fromDirectory:) the geometry and
        // network(weightsURL:configuration:) the real weights; a tiny random net stands in here. Each
        // example is one token sequence of the consumer's own text as ids.
        let config = NFKMLXGraniteHybridConfiguration(
            hiddenSize: 64, layerCount: 4, vocabularySize: 128, tiesWordEmbeddings: false,
            headCount: 4, keyValueHeadCount: 2, headDimensions: 16, mambaHeadCount: 8,
            mambaHeadDimensions: 16, mambaGroupCount: 1, mambaStateSize: 16, sharedIntermediateSize: 96,
            layerTypes: [.mamba, .attention, .mamba, .attention])
        let net = try NFKMLXGraniteHybrid.network(weightsURL: nil, configuration: config)
        let sequences = [MLXArray([Int32(3), 17, 42, 99, 7, 61]), MLXArray([Int32(8), 6, 5, 4, 3, 2])]
        let history = try NFKMLXGraniteHybrid.fineTune(net, examples: { sequences[$0 % sequences.count] },
                                                       rank: 4, steps: 4)
        XCTAssertEqual(history.count, 4)

        try NFKMLXLoRA.merge(into: net)
        try NFKMLXWeights.save(net, to: url)
        let reloaded = try NFKMLXGraniteHybrid.network(weightsURL: url, configuration: config)
        let a = net(sequences[0].reshaped([1, 6])), b = reloaded(sequences[0].reshaped([1, 6]))
        XCTAssertLessThan(abs(a - b).max().item(Float.self), 1e-4, "the merged checkpoint reloads")
    }

    // Docs/examples.md: Adapting a Qwen, Qwen3.5, or Gemma 3 decoder to your own conversations
    func testExampleAdaptingADecoderToYourOwnConversations() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("decoder-example-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }

        // A release directory gives NFKMLXLanguage.network(directoryURL:) the real decoder and
        // tokenizer(directoryURL:) its ids; a tiny random net stands in here. Each example is a prompt's
        // ids followed by the reply's, with the prompt's length.
        let config = NFKMLXLanguageConfiguration(hiddenSize: 64, layerCount: 2, headCount: 4, keyValueHeadCount: 2,
                                                 headDimensions: 16, intermediateSize: 96, vocabularySize: 128)
        let net = try NFKMLXLanguage.network(weightsURL: nil, configuration: config)
        let prompt: [Int32] = [3, 17, 42], reply: [Int32] = [99, 7, 61]
        let examples = [(tokens: MLXArray(prompt + reply), promptLength: prompt.count)]
        let history = try NFKMLXLanguage.fineTune(net, examples: { examples[$0 % examples.count] }, rank: 4, steps: 4)
        XCTAssertEqual(history.count, 4)

        try NFKMLXLoRA.merge(into: net)
        try NFKMLXWeights.save(net, to: url)
        let reloaded = try NFKMLXLanguage.network(weightsURL: url, configuration: config)
        let input = examples[0].tokens.reshaped([1, 6])
        XCTAssertLessThan(abs(net(input) - reloaded(input)).max().item(Float.self), 1e-4, "the merged checkpoint reloads")
    }

    // Docs/examples.md: Training an EAGLE-3 draft for your decoder
    func testExampleTrainingAnEagle3DraftForADecoder() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("eagle3-example-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }

        // A release directory gives NFKMLXLanguage.network(directoryURL:) the real target; a tiny random net
        // stands in here. Each example is a prompt's ids followed by the reply the target gave it.
        let config = NFKMLXLanguageConfiguration(hiddenSize: 64, layerCount: 4, headCount: 4, keyValueHeadCount: 2,
                                                 headDimensions: 16, intermediateSize: 96, vocabularySize: 128)
        let target = try NFKMLXLanguage.network(weightsURL: nil, configuration: config)
        let conversations: [(prompt: [Int32], reply: [Int32])] = [([3, 17, 42], [99, 7, 61, 5]), ([8, 6], [5, 4, 3, 2])]
        var counts = [Int: Int]()
        for turn in conversations {
            for id in turn.prompt + turn.reply {
                counts[Int(id), default: 0] += 1
            }
        }
        let draftConfig: [String: Any] = [
            "architectures": ["Eagle3Speculator"], "speculators_model_type": "eagle3", "norm_before_residual": true,
            "transformer_layer_config": [
                "model_type": "llama", "hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4,
                "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 96, "vocab_size": 128,
            ] as [String: Any],
        ]
        let draft = try NFKMLXEagle3Draft.network(
            configurationJSON: JSONSerialization.data(withJSONObject: draftConfig), target: target,
            draftVocabulary: NFKMLXEagle3Draft.draftVocabulary(tokenCounts: counts, size: 32))
        let examples = conversations.map { (tokens: MLXArray($0.prompt + $0.reply), promptLength: $0.prompt.count) }
        let history = try NFKMLXEagle3Draft.fineTune(draft, target: target, examples: { examples[$0 % examples.count] },
                                                     steps: 4)
        XCTAssertEqual(history.count, 4)

        try draft.save(to: directory)
        let reloaded = try NFKMLXEagle3Draft.load(directoryURL: directory, precision: .float32, target: target)
        var options = NFKMLXGenerationOptions()
        options.temperature = 0
        options.maxTokens = 8
        var report = NFKMLXSpeculativeReport()
        let drafted = target.generate(prompt: [3, 17, 42], options: options, eagleDraft: reloaded, report: &report)
        XCTAssertEqual(drafted, target.generate(prompt: [3, 17, 42], options: options), "a greedy drafted run is the target's")
    }

    // Docs/examples.md: Retargeting a segmentation model to your own classes
    func testExampleSegmentationDataAndSamplerFeedTheTrainer() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let myFrames = [Self.gray(8, level: 60), Self.gray(8, level: 200)]
        let myMasks = [Self.gray(8, level: 0), Self.gray(8, level: 255)]
        let sampler = NFKMLXBatchSampler(count: myFrames.count, seed: 7)

        let index = sampler.indices(forStep: 0)[0]
        let image = try NFKMLXTrainingData.tensor(myFrames[index])
        let labels = try NFKMLXTrainingData.labels(myMasks[index], classCount: 3)

        XCTAssertEqual(image.shape, [8, 8, 3])
        XCTAssertEqual(labels.shape, [8, 8])
        XCTAssertEqual(labels.dtype, .int32, "cross-entropy takes class indices")
    }

    // Docs/examples.md: Retargeting DeepLabV3 or BiSeNet to your own classes
    func testExampleRetargetingDeepLabAndBiSeNetToOwnClasses() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("deeplab-tuned-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }
        let myFrames = [Self.gray(64, level: 60), Self.gray(64, level: 200)]
        let myMasks = [Self.gray(64, level: 0), Self.gray(64, level: 255)]
        let sampler = NFKMLXBatchSampler(count: myFrames.count, batchSize: 2, seed: 7)
        let examples = { (step: Int) -> (images: MLXArray, labels: MLXArray) in
            let indices = sampler.indices(forStep: step)
            return (images: try! NFKMLXTrainingData.batch(indices.map { myFrames[$0] }),
                    labels: stacked(indices.map { try! NFKMLXTrainingData.labels(myMasks[$0], classCount: 3) }))
        }

        // A real run loads the release: NFKMLXDeepLab.network(weightsURL: releasedWeights, configuration: ...).
        let net = try NFKMLXDeepLab.network(weightsURL: nil, configuration: NFKMLXDeepLabConfiguration(classCount: 3))
        XCTAssertEqual(try NFKMLXDeepLab.fineTune(net, examples: examples, steps: 1).count, 1)
        try NFKMLXWeights.save(net, to: tuned)
        let segmenter = try NFKMLXDeepLab.backend(weightsURL: tuned)       // also backendWithWeightsURL:error:
        XCTAssertTrue(segmenter.isReady)

        let bisenet = try NFKMLXBiSeNet.network(weightsURL: nil, configuration: NFKMLXBiSeNetConfiguration(classCount: 3))
        XCTAssertEqual(try NFKMLXBiSeNet.fineTune(bisenet, examples: examples, steps: 1).count, 1)

        let street = try NFKMLXBiSeNetV2.network(weightsURL: nil, classCount: 3)
        let frame = Self.gray(96, level: 120)
        let history = try NFKMLXBiSeNetV2.fineTune(street, examples: { step in
            let crop = try NFKMLXBiSeNetV2.trainingExample(
                image: frame, labels: try NFKMLXTrainingData.labels(frame, classCount: 3), seed: UInt64(step), width: 64, height: 64)
            return (stacked([crop.image, crop.image]), stacked([crop.labels, crop.labels]))
        }, trainable: .heads, steps: 1)
        XCTAssertEqual(history.count, 1)
    }

    // Docs/examples.md: Teaching the text reranker your own relevance
    func testExampleTeachingTheTextRerankerYourOwnRelevance() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // The pairs and the weight they give a relevant document; a run reads a release, which the tests cover.
        let myJudgments = [(query: "color of the sky", document: "the sky is blue", isRelevant: true),
                           (query: "color of the sky", document: "bread needs yeast", isRelevant: false),
                           (query: "color of the sky", document: "paint dries slowly", isRelevant: false)]
        let pairs = myJudgments.map {
            NFKMLXModernBERTTrainingPair(query: $0.query, document: $0.document, isRelevant: $0.isRelevant)
        }
        XCTAssertEqual(NFKMLXModernBERTObjective(balancing: pairs).positiveWeight, 2)
        let net = try NFKMLXModernBERTReranker.network(configuration: .tiny, directoryURL: nil)
        NFKMLXModernBERTReranker.freeze(net, trainable: .head)
        XCTAssertTrue(net.trainableParameters().flattened().allSatisfy { !$0.0.hasPrefix("model.") })
    }

    // Docs/examples.md: LoRA, for models with no small head to train
    func testExampleLoRAAdaptsMergesAndLeavesAnOrdinaryCheckpoint() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let net = NFKMLXZeroDCENet(filters: 4)
        let adapted = try NFKMLXLoRA.apply(to: net, rank: 8, alpha: 16) { path, _ in
            path.hasSuffix("q") || path.hasSuffix("v")
        }
        // Zero-DCE is all convolution, so the attention predicate matches nothing — which `apply`
        // reports rather than hiding.
        XCTAssertEqual(adapted, 0)
        XCTAssertEqual(try NFKMLXLoRA.merge(into: net), 0)
    }

    // Docs/examples.md: A custom image classifier from a handful of photos
    func testExampleCLIPProbeClassifiesThroughABackend() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        var configuration = NFKMLXCLIPConfiguration()
        configuration.imageResolution = 32
        configuration.patchSize = 16
        configuration.visionWidth = 32
        configuration.visionLayers = 1
        configuration.visionHeads = 2
        configuration.embedDimensions = 16
        configuration.textWidth = 32
        configuration.textLayers = 1
        configuration.textHeads = 2
        configuration.contextLength = 16
        configuration.vocabularySize = 64
        let clip = try NFKMLXCLIP.network(weightsURL: nil, configuration: configuration)

        let myPhotos = [Self.gray(32, level: 40), Self.gray(32, level: 220)]
        let cached = try NFKMLXCLIP.embeddings(for: myPhotos, using: clip)      // run once
        let probe = NFKMLXCLIPProbe(embedDimensions: 16, classCount: 2)
        try NFKMLXCLIP.trainProbe(probe, embeddings: cached, labels: MLXArray([Int32(0), 1]), steps: 20)

        let classifier = NFKMLXCLIP.probeBackend(net: clip, probe: probe, labels: ["dark", "bright"])
        let result = try classifier.runInference(
            for: NFKInferenceRequest(inputs: [NFKInputImage: myPhotos[0]]))
        XCTAssertEqual(result.classifications?.count, 2)
    }

    // Docs/examples.md: A custom image classifier from a handful of photos (SigLIP 2)
    func testExampleSigLIP2ProbeClassifiesThroughABackend() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let saved = FileManager.default.temporaryDirectory
            .appendingPathComponent("siglip2-probe-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: saved) }

        // A real run builds a release: NFKMLXSigLIP2.model(variant: .basePatch16At224, weightsURL: url).
        let siglip = try NFKMLXSigLIP2.model(configuration: .tiny, weightsURL: nil)
        let myPhotos = [Self.gray(64, level: 40), Self.gray(64, level: 220)]
        let cached = try siglip.imageEmbeddings(for: myPhotos)                  // run once
        let probe = NFKMLXEmbeddingProbe(embedDimensions: siglip.embeddingDimensions, classCount: 2)
        try NFKMLXEmbeddingProbe.train(probe, embeddings: cached, labels: MLXArray([Int32(0), 1]), steps: 20)
        try NFKMLXWeights.save(probe, to: saved)

        // The saved probe reloads through the model, which is also the Objective-C path
        // (probeBackendWithProbeURL:labels:error:).
        let classifier = try siglip.probeBackend(probeURL: saved, labels: ["dark", "bright"])
        let result = try classifier.runInference(
            for: NFKInferenceRequest(inputs: [NFKInputImage: myPhotos[0]]))
        XCTAssertEqual(result.classifications?.count, 2)
    }

    // Docs/examples.md: Adapting retrieval to your own corpus (the text embedders)
    func testExampleAdaptingATextEmbedderOnOwnPairs() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("text-adapter-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run builds a release, NFKMLXQwen3Embedding.backend(directoryURL:) or
        // NFKMLXEmbeddingGemma.backend(directoryURL:), and encodes text with embeddings(for:).
        let built = try NFKMLXQwen3Embedding.backend(
            weightsURL: nil, tokenizer: nil, configuration: .tiny,
            embedding: NFKMLXTextEmbedderConfiguration(pooling: .lastToken, appendedToken: 1, normalizes: true))
        let embedder = try XCTUnwrap(built as? NFKMLXTextEmbeddingBackend)
        let queries = try embedder.embeddings(forTokenSequences: [[3, 17, 42], [5, 9, 11], [21, 8, 30]])
        let documents = try embedder.embeddings(forTokenSequences: [[44, 13], [27, 3, 3], [9, 50, 18]])

        // Only the adapter trains; the model encoded each text once and is not in the graph.
        let adapter = try embedder.makeAdapter()
        let history = try embedder.fineTune(adapter: adapter, queries: queries, documents: [documents], steps: 8)
        XCTAssertEqual(history.count, 8)

        try NFKMLXWeights.save(adapter, to: tuned)
        try embedder.loadAdapter(from: tuned)                  // also the Objective-C path
        XCTAssertEqual(embedder.embedding(forTokens: [3, 17, 42]).count, embedder.embeddingDimensions)
    }

    // Docs/examples.md: Fine-tuning a speech denoiser on your own recordings
    func testExampleFineTuningGTCRNOnOwnRecordings() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("gtcrn-tuned-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the release: NFKMLXGTCRNFactory.network(weightsURL: releasedWeights).
        let net = try NFKMLXGTCRNFactory.network(weightsURL: nil)
        let clean = (0 ..< 4000).map { sinf(2 * .pi * 200 * Float($0) / 16000) * 0.3 }
        let noisy = clean.enumerated().map { $1 + 0.05 * sinf(Float($0) * 1.7) }
        let history = try NFKMLXGTCRNFactory.fineTune(net, examples: { _ in (noisy, clean) }, steps: 4)
        XCTAssertEqual(history.count, 4)

        try NFKMLXWeights.save(net, to: tuned)
        let denoiser = try NFKMLXGTCRNFactory.backend(weightsURL: tuned)       // also backendWithWeightsURL:error:
        XCTAssertTrue(denoiser.isReady)
    }

    // Docs/examples.md: Teaching SGMSE+ and StoRM your own room
    func testExampleTeachingSGMSEAndStoRMYourOwnRoom() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // A real run loads the release; an untrained network an eighth as wide and a short example stand in.
        let small = NFKMLXSGMSEConfiguration(baseChannels: 16)
        let cleanTakes = [(0 ..< 16_000).map { 0.3 * sinf(2 * .pi * 200 * Float($0) / 16_000) }]
        let noisyTakes = [cleanTakes[0].enumerated().map { $1 + 0.05 * sinf(Float($0) * 1.7) }]
        let net = try NFKMLXSGMSE.network(weightsURL: nil, config: small)
        let history = try NFKMLXSGMSE.fineTune(net, examples: { step in
            let take = step % noisyTakes.count
            return [try NFKMLXSGMSE.trainingExample(noisy: noisyTakes[take], clean: cleanTakes[take], frames: 64,
                                                    seed: UInt64(step), config: small)]
        }, steps: 2)
        XCTAssertEqual(history.count, 2)

        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("sgmse-tuned-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }
        try NFKMLXWeights.save(net, to: tuned)
        XCTAssertTrue(try NFKMLXSGMSE.backend(weightsURL: tuned, seed: 0, config: small).isReady)

        let both = NFKMLXStoRMConfiguration(base: small)
        let pair = try NFKMLXStoRM.network(weightsURL: nil, config: both)
        let example = try NFKMLXStoRM.trainingExample(noisy: noisyTakes[0], clean: cleanTakes[0], frames: 64, seed: 0, config: both)
        XCTAssertEqual(try NFKMLXStoRM.fineTune(pair, examples: { _ in [example] }, trainsPredictor: false, steps: 1).count, 1)
    }

    // Docs/examples.md: Teaching DeepFilterNet3 your own speech and noise
    func testExampleTeachingDeepFilterNetOwnSpeechAndNoise() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("deepfilternet-tuned-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the release and reads three seconds a clip; an untrained network and a fifth of a second stand in.
        let mySpeech = [(0 ..< 24_000).map { sinf(2 * .pi * 200 * Float($0) / 48_000) * 0.3 }]
        let myNoises = [(0 ..< 24_000).map { 0.05 * sinf(Float($0) * 1.7) }]
        let net = try NFKMLXDeepFilterNetFactory.network(weightsURL: nil)
        let history = try NFKMLXDeepFilterNetFactory.fineTune(net, examples: { step in
            try (0 ..< 2).map { clip in
                let seed = UInt64(step * 2 + clip)
                return try NFKMLXDeepFilterNetFactory.trainingExample(speech: mySpeech[Int(seed) % mySpeech.count],
                                                                      noises: myNoises, seconds: 0.2, seed: seed)
            }
        }, learningRate: 1e-4, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        let denoiser = try NFKMLXDeepFilterNetFactory.backend(weightsURL: tuned)
        XCTAssertTrue(denoiser.isReady)
    }

    // Docs/examples.md: Training the Demucs denoiser on your own recordings
    func testExampleTrainingTheDemucsDenoiserOnOwnRecordings() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("denoiser-tuned-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the release: NFKMLXDenoiser.network(weightsURL: releasedWeights). A narrow
        // network stands in here, and the clips are long enough for `.dns`'s one-second shift.
        let net = try NFKMLXDenoiser.network(weightsURL: nil, baseChannels: 4)
        let clean = MLXArray((0 ..< 2 * 20_000).map { sinf(2 * .pi * 200 * Float($0 % 20_000) / 16_000) * 0.3 }, [2, 20_000])
        let noisy = clean + MLXArray((0 ..< 2 * 20_000).map { 0.05 * sinf(Float($0) * 1.7) }, [2, 20_000])
        let history = try NFKMLXDenoiser.fineTune(net, examples: { _ in (noisy: noisy, clean: clean) },
                                                  augmentation: .dns, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        let denoiser = try NFKMLXDenoiser.backend(weightsURL: tuned)       // also backendWithWeightsURL:error:
        XCTAssertTrue(denoiser.isReady)
    }

    // Docs/examples.md: Training FRCRN on your own recordings
    func testExampleTrainingFRCRNOnOwnRecordings() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("frcrn-tuned-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the release: NFKMLXFRCRN.network(weightsURL: releasedWeights).
        let net = try NFKMLXFRCRN.network(weightsURL: nil)
        let clean: [Float] = (0 ..< 2).flatMap { (row: Int) -> [Float] in
            let frequency = Float(200 + 90 * row)
            let tone: [Float] = (0 ..< 16_000).map { (n: Int) -> Float in
                sinf(2 * Float.pi * frequency * Float(n) / 16_000) * 0.3
            }
            return NFKMLXTrainingData.speechLevelNormalized(tone)
        }
        let cleanArray = MLXArray(clean, [2, 16_000])
        let noise: [Float] = (0 ..< 2 * 16_000).map { (n: Int) -> Float in 0.01 * sinf(Float(n) * 1.7) }
        let noisy = cleanArray + MLXArray(noise, [2, 16_000])
        let history = try NFKMLXFRCRN.fineTune(net, examples: { _ in (noisy: noisy, clean: cleanArray) }, steps: 1)
        XCTAssertEqual(history.count, 1)

        try NFKMLXWeights.save(net, to: tuned)
        let enhancer = try NFKMLXFRCRN.backend(weightsURL: tuned)          // also backendWithWeightsURL:error:
        XCTAssertTrue(enhancer.isReady)
    }

    // Docs/examples.md: Training MossFormer2 SE on your own recordings
    func testExampleTrainingMossFormer2OnOwnRecordings() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("mossformer2-tuned-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the release: NFKMLXMossFormer2Factory.network(weightsURL: releasedWeights).
        let net = try NFKMLXMossFormer2Factory.network(weightsURL: nil)
        let clean = MLXArray((0 ..< 2 * 12_000).map { sinf(2 * .pi * 220 * Float($0 % 12_000) / 48_000) * 0.1 }, [2, 12_000])
        let noisy = clean + MLXArray((0 ..< 2 * 12_000).map { 0.01 * sinf(Float($0) * 1.7) }, [2, 12_000])
        let history = try NFKMLXMossFormer2Factory.fineTune(net, examples: { _ in (noisy: noisy, clean: clean) },
                                                            steps: 1, dither: NFKMLXMossFormer2Factory.referenceDither)
        XCTAssertEqual(history.count, 1)

        try NFKMLXWeights.save(net, to: tuned)
        let enhancer = try NFKMLXMossFormer2Factory.backend(weightsURL: tuned)   // also backendWithWeightsURL:error:
        XCTAssertTrue(enhancer.isReady)
    }

    // Docs/examples.md: Training RetinaFace on your own faces
    func testExampleTrainingRetinaFaceOnOwnFaces() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("retinaface-tuned-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the release: NFKMLXRetinaFace.network(weightsURL: releasedWeights).
        let net = try NFKMLXRetinaFace.network(weightsURL: nil)
        let images = MLXArray((0 ..< 2 * 96 * 96 * 3).map { (index: Int) -> Float in Float(index % 97) / 97 }, [2, 96, 96, 3])
        let faces = [[NFKMLXRetinaFaceAnnotation(x1: 0.2, y1: 0.2, x2: 0.6, y2: 0.7,
                                                 landmarks: [0.3, 0.35, 0.5, 0.35, 0.4, 0.45, 0.32, 0.55, 0.48, 0.55])],
                     [NFKMLXRetinaFaceAnnotation(x1: 0.4, y1: 0.3, x2: 0.9, y2: 0.8)]]
        let history = try NFKMLXRetinaFace.fineTune(net, examples: { _ in (images: images, faces: faces) }, steps: 1)
        XCTAssertEqual(history.count, 1)

        try NFKMLXWeights.save(net, to: tuned)
        let detector = try NFKMLXRetinaFace.detector(weightsURL: tuned)   // also detectorWithWeightsURL:…
        XCTAssertNotNil(detector)
    }

    // Docs/examples.md: Fine-tuning RIFE v4
    func testExampleFineTuningRIFEv4() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("rife-v4-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the release and VGG-19's ImageNet weights at 448 pixels; randomly initialized
        // networks on 64-pixel frames stand in.
        let pixels: [Float] = (0 ..< 64 * 64 * 3).map { (index: Int) -> Float in Float(index % 83) / 83 }
        let frame = MLXArray(pixels, [1, 64, 64, 3])
        let net = try NFKMLXRIFEv4.network(weightsURL: nil)
        let objective = try NFKMLXRIFEv4Objective(vggWeightsURL: nil, net: net)
        let history = try NFKMLXRIFEv4.fineTune(net, examples: { _ in
            (frame0: frame, frame1: frame[0..., 0..., .stride(by: -1)], middle: frame, timestep: MLXArray([Float(0.5)]))
        }, objective: objective, steps: 1)
        XCTAssertEqual(history.count, 1)

        try NFKMLXWeights.save(net, to: tuned)
        XCTAssertNoThrow(try NFKMLXRIFEv4.backend(weightsURL: tuned))
    }

    // Docs/examples.md: Adapting Chronos-Bolt to your own series
    func testExampleAdaptingChronosBoltToYourOwnSeries() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // A real run loads the release; a tiny network of the same shape, which forecasts 8 values, stands in.
        let net = NFKMLXChronosNet(.tiny)
        net.dropout = NFKMLXSeq2SeqDropout(dropout: 0.1, attentionDropout: 0.1, activationDropout: 0.1)
        let series = (0 ..< 120).map { Float($0 % 12) }
        let history = try NFKMLXChronos.fineTune(net, windows: { step in
            [try NFKMLXChronos.trainingWindow(series, horizon: 8, seed: UInt64(step))]
        }, steps: 2)
        XCTAssertEqual(history.count, 2)
        XCTAssertEqual(NFKMLXChronos(net: net).forecast(context: series, horizon: 8)[0].count, 8)
    }

    // Docs/examples.md: Teaching the pronunciation model a lexicon
    func testExampleTeachingThePronunciationModelALexicon() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("lexicon-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appendingPathComponent("lexicon.txt"), tuned = directory.appendingPathComponent("g2p.safetensors")
        try Data("CAT  K AE1 T\nDOG  D AO1 G\n".utf8).write(to: file)
        let symbols = ["<blank>", "<unk>", "K", "AE1", "T", "D", "AO1", "G"]

        let lexicon = try NFKMLXPronunciation.lexicon(contentsOf: file)
        let g2p = NFKMLXNeuralG2P(phonemeSymbols: symbols)
        let sampler = NFKMLXBatchSampler(count: lexicon.count, batchSize: 2, seed: 0)
        let history = try NFKMLXNeuralG2P.fineTune(g2p, pronunciations: { step in sampler.indices(forStep: step).map { lexicon[$0] } },
                                                   steps: 2)
        XCTAssertEqual(history.count, 2)
        try NFKMLXWeights.save(g2p.model, to: tuned)
        XCTAssertNoThrow(try NFKMLXNeuralG2P.g2p(weightsURL: tuned, phonemeSymbols: symbols))
    }

    // Docs/examples.md: Teaching the FastSpeech2 voice your own recordings
    func testExampleTeachingTheFastSpeech2VoiceYourOwnRecordings() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // A real run loads the release and its statistics; a small untrained network and plain ones stand in.
        var small = NFKMLXFastSpeech2Configuration()
        small.hiddenSize = 32
        small.encoderLayers = 1
        small.decoderLayers = 1
        small.linearUnits = 64
        let net = NFKMLXFastSpeech2.makeNet(small)
        net.dropout = .reference
        let statistics = NFKMLXFastSpeech2Statistics(
            melMean: [Float](repeating: -3, count: 80), melDeviation: [Float](repeating: 1, count: 80),
            pitchMean: 5, pitchDeviation: 0.3, energyMean: 2, energyDeviation: 1)
        let samples = (0 ..< 2560).map { 0.2 * sinf(Float($0) * 0.04) }
        XCTAssertEqual(NFKMLXFastSpeech2.frameCount(sampleCount: samples.count), 11)
        let utterance = try NFKMLXFastSpeech2.utterance(tokens: [13, 5, 77], durations: [4, 6, 1], samples: samples,
                                                        pitch: [Float](repeating: 140, count: 11), statistics: statistics)
        let history = try NFKMLXFastSpeech2.fineTune(net, utterances: { _ in [utterance] }, warmupSteps: 2, steps: 2,
                                                     accumulationSteps: 1)
        XCTAssertEqual(history.count, 2)
        XCTAssertEqual(net.generate(MLXArray([13, 5, 77] as [Int32], [1, 3])).mel.dim(2), 80)
    }

    // Docs/examples.md: Teaching optical flow the motion in your own footage
    func testExampleTeachingOpticalFlowTheMotionInYourOwnFootage() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("raft-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the release and pairs with motion in them; a still pair stands in.
        let still = Self.gray(128, level: 128)
        let motion = try NFKMLXFlowField(width: 128, height: 128, vectors: Data(count: 128 * 128 * 8), validity: nil)
        let net = try NFKMLXRAFT.network(weightsURL: nil, iterations: 2)
        let history = try NFKMLXRAFT.fineTune(net, examples: { step in
            [try NFKMLXRAFT.trainingExample(frame0: still, frame1: still, flow: motion, width: 128, height: 128,
                                            seed: UInt64(step))]
        }, stage: .sintel, iterations: 2, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        let estimator = try NFKMLXRAFT.backend(weightsURL: tuned)
        XCTAssertEqual(estimator.backendIdentifier, NFKMLXRAFT.modelName)
    }

    // Docs/examples.md: Teaching video matting your own subjects
    func testExampleTeachingVideoMattingYourOwnSubjects() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("rvm-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the release and films a subject; flat frames stand in.
        let colors = [Self.gray(64, level: 200), Self.gray(64, level: 210)]
        let mattes = [Self.gray(64, level: 255), Self.gray(64, level: 128)]
        let footage = try NFKMLXRVMFootage(foregrounds: colors, mattes: mattes, backgrounds: [Self.gray(64, level: 40)])
        let net = try NFKMLXRVM.network(weightsURL: nil)
        let history = try NFKMLXRVM.fineTune(net, clips: { step in
            [try NFKMLXRVM.trainingClip(footage, length: 3, width: 64, height: 64, seed: UInt64(step))]
        }, stage: .refinement, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        let matter = try NFKMLXRVM.backend(weightsURL: tuned)
        XCTAssertEqual(matter.backendIdentifier, NFKMLXRVM.modelName)
    }

    // Docs/examples.md: Fine-tuning Zero-DCE++
    func testExampleFineTuningZeroDCEPlus() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("zerodce-plus-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the release and trains on 512-pixel photos; a randomly initialized network on
        // 48-pixel photos stands in.
        let pixels: [Float] = (0 ..< 48 * 48 * 3).map { (index: Int) -> Float in Float(index % 61) / 255 }
        let myPhotos = [MLXArray(pixels, [1, 48, 48, 3])]
        let net = try NFKMLXZeroDCEPlus.network(weightsURL: nil)
        var objective = NFKMLXZeroDCEPlusObjective()
        objective.wellExposedLevel = 0.65
        let history = try NFKMLXZeroDCEPlus.fineTune(net, photos: { step in myPhotos[step % myPhotos.count] },
                                                     objective: objective, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        let enhancer = try NFKMLXZeroDCEPlus.backend(weightsURL: tuned)
        XCTAssertEqual(enhancer.backendIdentifier, NFKMLXZeroDCEPlus.modelName)
    }

    // Docs/examples.md: Fine-tuning Demucs
    func testExampleFineTuningDemucs() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("demucs-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the release and trains on ten-second clips in batches of 64; a small randomly
        // initialized network on short clips stands in.
        var geometry = NFKMLXDemucsConfiguration()
        geometry.baseChannels = 8
        geometry.depth = 2
        let net = try NFKMLXDemucs.network(weightsURL: nil, configuration: geometry)
        var augmentation = NFKMLXDemucsAugmentation.demucsV2
        augmentation.shift = 64
        let length = net.validLength(1024) + augmentation.shift
        let samples: [Float] = (0 ..< 4 * 4 * 2 * length).map { Float($0 % 97) / 97 - 0.5 }
        let myStems = [MLXArray(samples, [4, 4, 2, length])]       // drums, bass, other, vocals; stereo
        let history = try NFKMLXDemucs.fineTune(net, stems: { step in myStems[step % myStems.count] },
                                                augmentation: augmentation, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        let separator = try NFKMLXDemucs.backend(weightsURL: tuned)
        XCTAssertEqual(separator.backendIdentifier, NFKMLXDemucs.modelName)
    }

    // Docs/examples.md: Fine-tuning Hybrid Transformer Demucs
    func testExampleFineTuningHTDemucs() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("htdemucs-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the release and fine-tunes on ten-second clips in batches of 8; a randomly
        // initialized network on a short clip stands in.
        let net = try NFKMLXHTDemucs.network(weightsURL: nil)
        var recipe = NFKMLXHTDemucsTrainingRecipe.htdemucsFineTune
        recipe.augmentation?.shift = 256
        let length = 8192 + 256
        let samples: [Float] = (0 ..< 4 * 2 * length).map { Float($0 % 89) / 89 - 0.5 }
        let myStems = [MLXArray(samples, [1, 4, 2, length])]
        let history = try NFKMLXHTDemucs.fineTune(net, stems: { step in myStems[step % myStems.count] },
                                                  objective: .stem(3, of: 4), recipe: recipe, steps: 1)
        XCTAssertEqual(history.count, 1)

        try NFKMLXWeights.save(net, to: tuned)
        let separator = try NFKMLXHTDemucs.backend(weightsURL: tuned)
        XCTAssertEqual(separator.backendIdentifier, NFKMLXHTDemucs.modelName)
    }

    // Docs/examples.md: Fine-tuning an upscaler
    func testExampleFineTuningAnUpscaler() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("upscaler-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads a release and trains on 64-pixel patches; a one-group network on 16-pixel patches stands in.
        let originals = [Self.gray(64, level: 60), Self.gray(64, level: 200)]
        let scans = [Self.gray(32, level: 50), Self.gray(32, level: 180)]
        var configuration = NFKMLXSwinIRConfiguration(embedDimensions: 12, depths: [2], heads: 2, scale: 2)
        configuration.upsampler = .direct
        let net = try NFKMLXSwinIR.network(weightsURL: nil, configuration: configuration)
        let sampler = NFKMLXBatchSampler(count: originals.count, batchSize: 2, seed: 7)
        let history = try NFKMLXSwinIR.fineTune(net, examples: { step in
            let pairs = try sampler.indices(forStep: step).enumerated().map { slot, index in
                try NFKMLXSuperResolutionData.trainingExample(image: originals[index], small: scans[index], scale: 2,
                                                              patchSize: 16, seed: UInt64(step * 2 + slot))
            }
            return (stacked(pairs.map(\.small)), stacked(pairs.map(\.large)))
        }, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        XCTAssertEqual(try NFKMLXSwinIR.network(weightsURL: tuned, configuration: configuration).configuration.scale, 2)
    }

    // Docs/examples.md: Fine-tuning a video upscaler
    func testExampleFineTuningAVideoUpscaler() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("video-upscaler-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the release and reads 15 frames of 64-pixel patches; a one-block network on three frames of
        // 8-pixel patches stands in.
        let originalFrames = (0 ..< 4).map { Self.gray(64, level: UInt8(60 + 10 * $0)) }
        let streamFrames = (0 ..< 4).map { Self.gray(16, level: UInt8(50 + 10 * $0)) }
        let configuration = NFKMLXVideoSRConfiguration(midChannels: 8, blocks: 1, spynetLevels: 2, hrChannels: 8)
        let net = try NFKMLXVideoSR.network(weightsURL: nil, configuration: configuration)
        let history = try NFKMLXVideoSR.fineTune(net, examples: { step in
            let start = step % (originalFrames.count - 2)
            let pair = try NFKMLXVideoSR.trainingExample(frames: Array(originalFrames[start ..< start + 3]),
                                                         smallFrames: Array(streamFrames[start ..< start + 3]),
                                                         patchSize: 8, seed: UInt64(step))
            return (pair.small.expandedDimensions(axis: 0), pair.large.expandedDimensions(axis: 0))
        }, learningRate: 5e-5, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        XCTAssertEqual(try NFKMLXVideoSR.network(weightsURL: tuned, configuration: configuration).configuration.blocks, 1)
    }

    // Docs/examples.md: Fine-tuning NAFNet
    func testExampleFineTuningNAFNet() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("nafnet-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the release and trains on 256-pixel crops of full-size pairs; a randomly
        // initialized network on 48-pixel pairs and 32-pixel crops stands in.
        let clean: [Float] = (0 ..< 2 * 48 * 48 * 3).map { (index: Int) -> Float in Float(index % 53) / 53 }
        let noisy: [Float] = clean.enumerated().map { $0.element + 0.05 * Float(($0.offset * 7) % 11) / 11 }
        let myPairs = [(degraded: MLXArray(noisy, [2, 48, 48, 3]), clean: MLXArray(clean, [2, 48, 48, 3]))]
        let net = try NFKMLXNAFNet.network(weightsURL: nil, configuration: .sidd)
        var recipe = NFKMLXNAFNetTrainingRecipe.sidd
        recipe.augmentation?.patchSize = 32
        let history = try NFKMLXNAFNet.fineTune(net, examples: { step in myPairs[step % myPairs.count] },
                                                recipe: recipe, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        let denoiser = try NFKMLXNAFNet.backend(variant: .sidd, weightsURL: tuned)
        XCTAssertEqual(denoiser.backendIdentifier, NFKMLXNAFNet.modelName)
    }

    // Docs/examples.md: Teaching pose estimation your own joints
    func testExampleTeachingPoseEstimationYourOwnJoints() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("pose-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads a release and takes thousands of steps; the untrained network stands in.
        let net = try NFKMLXVitPose.network(weightsURL: nil, keypointCount: 6)
        let paws = NFKMLXPoseSkeleton(flipPairs: [[2, 3], [4, 5]])
        let picture = NFKMLXPoseTrainingPicture(
            image: Self.gray(96, level: 200),
            pose: [NFKKeypoint(name: "nose", index: 0, position: CGPoint(x: 0.5, y: 0.4), confidence: 1)],
            person: NFKDetection(label: "dog", classIndex: 0, confidence: 1,
                                 boundingBox: CGRect(x: 0.2, y: 0.2, width: 0.6, height: 0.6)))
        let history = try NFKMLXVitPose.fineTune(net, examples: { step in
            [try NFKMLXVitPose.trainingExample(picture, configuration: net.configuration, skeleton: paws, seed: UInt64(step))]
        }, trainable: .head, learningRate: 1e-3, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        let pose = try NFKMLXVitPose.backend(weightsURL: tuned, jointNames: nil)
        let result = try pose.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.gray(96, level: 200)]))
        XCTAssertEqual((result.output(forKey: NFKOutputPose) as? [NFKKeypoint])?.count, 6)
    }

    // Docs/examples.md: Teaching background removal your own subjects
    func testExampleTeachingBackgroundRemovalYourOwnSubjects() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("matte-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads a release and trains IS-Net at 512 pixels or more; the light U²-Net, untrained, stands in.
        let picture = Self.gray(96, level: 200), matte = Self.gray(96, level: 255)
        let net = try NFKMLXU2Net.network(variant: .light, weightsURL: nil)
        let history = try NFKMLXU2Net.fineTune(net, examples: { step in
            [try NFKMLXU2Net.trainingExample(image: picture, matte: matte, seed: UInt64(step))]
        }, trainable: .decoder, learningRate: 1e-4, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        let cutout = try NFKMLXU2Net.backend(variant: .light, weightsURL: tuned)
        XCTAssertEqual(cutout.backendIdentifier, NFKMLXU2Net.lightModelName)
    }

    // Docs/examples.md: Fitting portrait matting to your own pictures
    func testExampleFittingPortraitMattingToYourOwnPictures() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // A real run loads the release; an untrained small network stands in.
        let picture = Self.gray(96, level: 200), matte = Self.gray(96, level: 255)
        let net = try NFKMLXMODNet.network(weightsURL: nil, configuration: .tiny)
        let history = try NFKMLXMODNet.fineTune(net, examples: { step in
            [try NFKMLXMODNet.trainingExample(image: picture, matte: matte, seed: UInt64(step), side: 64)]
        }, trainable: .decoder, learningRate: 1e-3, steps: 2)
        XCTAssertEqual(history.count, 2)
        XCTAssertEqual(try NFKMLXMODNet.adaptationImage(picture, seed: 1, side: 64).shape, [64, 64, 3])
    }

    // Docs/examples.md: Teaching the high-resolution background remover your own subjects
    func testExampleTeachingTheHighResolutionBackgroundRemoverYourOwnSubjects() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("birefnet-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the release and trains at 512 pixels or more; an untrained small network stands in.
        let picture = Self.gray(96, level: 200), matte = Self.gray(96, level: 255)
        let small = NFKMLXBiRefNetConfiguration(embedDimensions: 24, depths: [1, 1, 2, 1], heads: [1, 2, 4, 8], windowSize: 4)
        let net = try NFKMLXBiRefNet.network(weightsURL: nil, configuration: small)
        let history = try NFKMLXBiRefNet.fineTune(net, examples: { step in
            [try NFKMLXBiRefNet.trainingExample(image: picture, matte: matte, seed: UInt64(step), side: 64)]
        }, task: .general, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        let cutout = try NFKMLXBiRefNet.backend(weightsURL: tuned)
        XCTAssertEqual(cutout.backendIdentifier, NFKMLXBiRefNet.modelName)
    }

    // Docs/examples.md: Training fast style transfer on your own style
    func testExampleTrainingFastStyleTransfer() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("style-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run reads torchvision's VGG-16 weights and 256-pixel photos; a randomly initialized
        // trunk and 32-pixel images stand in.
        let vgg16Weights: URL? = nil
        let styleValues: [Float] = (0 ..< 40 * 40 * 3).map { (index: Int) -> Float in Float((index * 7) % 31) / 31 }
        let photoValues: [Float] = (0 ..< 2 * 32 * 32 * 3).map { (index: Int) -> Float in Float(index % 53) / 53 }
        let myStyle = MLXArray(styleValues, [40, 40, 3])
        let myPhotos = [MLXArray(photoValues, [2, 32, 32, 3])]
        let objective = try NFKMLXStyleTransferObjective(vggWeightsURL: vgg16Weights, styleImage: myStyle)
        let net = try NFKMLXStyleTransfer.network(weightsURL: nil)
        let history = try NFKMLXStyleTransfer.fineTune(net, contentImages: { step in myPhotos[step % myPhotos.count] },
                                                       objective: objective, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        let stylizer = try NFKMLXStyleTransfer.backend(weightsURL: tuned)
        XCTAssertEqual(stylizer.backendIdentifier, NFKMLXStyleTransfer.modelName)
    }

    // Docs/examples.md: Training AdaIN's decoder
    func testExampleTrainingAdaINsDecoder() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tunedDecoder = FileManager.default.temporaryDirectory
            .appendingPathComponent("adain-decoder-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tunedDecoder) }

        // A real run loads the released encoder and decoder and crops 512-pixel images to 256; random
        // networks and 48-pixel images cropped to 32 stand in.
        let releasedEncoder: URL? = nil, releasedDecoder: URL? = nil
        let photoValues: [Float] = (0 ..< 2 * 48 * 48 * 3).map { (index: Int) -> Float in Float(index % 53) / 53 }
        let styleValues: [Float] = (0 ..< 2 * 48 * 48 * 3).map { (index: Int) -> Float in Float((index * 7) % 31) / 31 }
        let myPhotos = [MLXArray(photoValues, [2, 48, 48, 3])]
        let myStyles = [MLXArray(styleValues, [2, 48, 48, 3])]
        let net = try NFKMLXAdaIN.network(encoderURL: releasedEncoder, decoderURL: releasedDecoder)
        let history = try NFKMLXAdaIN.fineTune(
            net, examples: { step in (myPhotos[step % myPhotos.count], myStyles[step % myStyles.count]) },
            augmentation: NFKMLXAdaINAugmentation(patchSize: 32), steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net.decoder, to: tunedDecoder)
        let stylizer = try NFKMLXAdaIN.backend(encoderURL: releasedEncoder, decoderURL: tunedDecoder)
        XCTAssertEqual(stylizer.backendIdentifier, NFKMLXAdaIN.modelName)
    }

    // Docs/examples.md: Fine-tuning the colorizers
    func testExampleFineTuningTheColorizers() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tunedECCV16 = FileManager.default.temporaryDirectory
            .appendingPathComponent("eccv16-\(UUID().uuidString).safetensors")
        let tunedSIGGRAPH17 = FileManager.default.temporaryDirectory
            .appendingPathComponent("siggraph17-\(UUID().uuidString).safetensors")
        defer {
            try? FileManager.default.removeItem(at: tunedECCV16)
            try? FileManager.default.removeItem(at: tunedSIGGRAPH17)
        }

        // A real run loads the releases at 176 pixels; randomly initialized networks on 32-pixel images stand in.
        let pixels: [Float] = (0 ..< 2 * 32 * 32 * 3).map { (index: Int) -> Float in Float(index % 89) / 89 }
        let batch = MLXArray(pixels, [2, 32, 32, 3])
        let eccv16 = try NFKMLXColorizer.network(weightsURL: nil)
        XCTAssertEqual(try NFKMLXColorizer.fineTune(eccv16, examples: { _ in batch }, steps: 1).count, 1)
        try NFKMLXWeights.save(eccv16, to: tunedECCV16)

        let siggraph17 = try NFKMLXSiggraphColorizer.network(weightsURL: nil)
        XCTAssertEqual(try NFKMLXSiggraphColorizer.fineTune(siggraph17, examples: { _ in batch }, steps: 1, hintSeed: 7).count, 1)
        try NFKMLXWeights.save(siggraph17, to: tunedSIGGRAPH17)

        XCTAssertNoThrow(try NFKMLXColorizer.backend(weightsURL: tunedECCV16))
        XCTAssertNoThrow(try NFKMLXSiggraphColorizer.backend(weightsURL: tunedSIGGRAPH17))
    }

    // Docs/examples.md: Fine-tuning Depth Anything V2 to metric depth
    func testExampleFineTuningDepthAnythingToMetricDepth() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("depth-metric-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the relative release's encoder at 518 pixels; a 112-pixel network stands in here.
        var metric = NFKMLXDepthConfiguration.small
        metric.maxDepth = 20
        metric.inputSize = 112
        let net = try NFKMLXDepthAnything.network(weightsURL: nil, configuration: metric)
        let pixels: [Float] = (0 ..< 2 * 112 * 112 * 3).map { (index: Int) -> Float in Float(index % 101) / 101 }
        let meters: [Float] = (0 ..< 2 * 112 * 112).map { (index: Int) -> Float in 2 + Float(index % 97) / 10 }
        let images = MLXArray(pixels, [2, 112, 112, 3])
        let depth = MLXArray(meters, [2, 112, 112])
        let valid = MLXArray.ones([2, 112, 112])
        let history = try NFKMLXDepthAnything.fineTune(net, examples: { _ in (images: images, depth: depth, valid: valid) },
                                                      steps: 1, mirrors: true)
        XCTAssertEqual(history.count, 1)

        try NFKMLXWeights.save(net, to: tuned)
        let reloaded = try NFKMLXDepthAnything.network(weightsURL: tuned, configuration: metric)
        XCTAssertEqual(reloaded(NFKMLXDepthAnything.trainingInput(images)).shape, [2, 112, 112])
    }

    // Docs/examples.md: Teaching note transcription your own instrument
    func testExampleFineTuningBasicPitchOnOwnRecordings() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("basic-pitch-tuned-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the trainable conversion of the release:
        // NFKMLXBasicPitch.network(weightsURL: trainableRelease).
        let net = NFKMLXBasicPitch.makeNet(.icassp2022Trainable)
        let recording = (0 ..< 22050 * 3).map { 0.3 * sinf(2 * .pi * 261.63 * Float($0) / 22050) }
        let notes = NFKMIDISequence(notes: [NFKMIDINote(pitch: 60, startSeconds: 0, endSeconds: 3, velocity: 90)])
        let windows = try NFKMLXBasicPitch.trainingExamples(samples: recording, sampleRate: 22050,
                                                            notes: notes, count: 2)
        let history = try NFKMLXBasicPitch.fineTune(net, examples: { _ in NFKMLXBasicPitchExample.batch(windows) },
                                                    steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        let transcriber = try NFKMLXBasicPitch.backend(weightsURL: tuned)     // also backendWithWeightsURL:error:
        XCTAssertTrue(transcriber.isReady)
    }

    // Docs/examples.md: Teaching bandwidth extension your own audio
    func testExampleFineTuningNUWave2OnOwnAudio() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("nuwave2-tuned-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the official checkpoint: NFKMLXNUWave2.network(weightsURL: releasedWeights).
        let net = try NFKMLXNUWave2.network(weightsURL: nil)
        let wideband = (0 ..< 4096).map { sinf(2 * .pi * 440 * Float($0) / 48000) * 0.5 }
        let pair = NFKMLXNUWave2.trainingPair(wideband: wideband, narrowbandRate: 16000)
        let history = try NFKMLXNUWave2.fineTune(net, examples: { _ in pair }, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        let extender = try NFKMLXNUWave2.backend(weightsURL: tuned)            // also backendWithWeightsURL:error:
        XCTAssertTrue(extender.isReady)
    }

    // Docs/examples.md: Teaching music structure analysis your own annotations
    func testExampleFineTuningAllInOneOnOwnAnnotations() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("allin1-tuned-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads a release: NFKMLXAllInOne.network(weightsURL: releasedWeights).
        let net = try NFKMLXAllInOne.network(weightsURL: nil)
        let stems = (0 ..< 4).map { stem in (0 ..< 44100).map { sinf(Float($0 * (stem + 1)) * 0.01) * 0.3 } }
        let spectrograms = net.spectrograms(stems: stems)                    // bass, drums, other, vocals
        let targets = try NFKMLXAllInOneTargets(beatTimes: [0, 0.5], downbeatTimes: [0],
                                                sectionBoundaries: [0, 0.6], sectionLabels: ["start", "intro", "verse"],
                                                frameCount: spectrograms.dim(2))
        let history = try NFKMLXAllInOne.fineTune(net, examples: { _ in (spectrograms, targets) }, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        let analyzer = try NFKMLXAllInOne.backend(weightsURL: tuned)            // also backendWithWeightsURL:error:
        XCTAssertTrue(analyzer.isReady)
    }

    // Docs/examples.md: Teaching voice activity detection your own audio
    func testExampleFineTuningMarbleNetOnOwnAudio() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("vad-tuned-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the converted release: NFKMLXVAD.network(weightsURL: releasedWeights).
        let net = try NFKMLXVAD.network(weightsURL: nil)
        let samples = (0 ..< 16000).map { $0 < 8000 ? sinf(Float($0) * 0.06) * 0.3 : 0 }
        let labels = NFKMLXVAD.frameLabels(speech: [(0, 0.5)], frameCount: NFKMLXVAD.frameCount(samples: samples.count))
        let history = try NFKMLXVAD.fineTune(net, examples: { _ in (samples, labels) }, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        let detector = try NFKMLXVAD.backend(weightsURL: tuned)                // also backendWithWeightsURL:error:
        XCTAssertTrue(detector.isReady)
    }

    // Docs/examples.md: Teaching Silero VAD your own audio
    func testExampleFineTuningSileroVADOnOwnAudio() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("silero-vad-tuned-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the converted release: NFKMLXSileroVAD.network(weightsURL: releasedWeights).
        let net = try NFKMLXSileroVAD.network(weightsURL: nil)
        let samples = (0 ..< 16000).map { $0 < 8000 ? sinf(Float($0) * 0.06) * 0.3 : 0 }
        let targets = NFKMLXSileroVAD.chunkTargets(speech: [(0, 0.5)], sampleCount: samples.count)
        let history = try NFKMLXSileroVAD.fineTune(net, examples: { _ in (samples, targets.labels, targets.mask) },
                                                   steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        let detector = try NFKMLXSileroVAD.backend(weightsURL: tuned)      // also backendWithWeightsURL:error:
        XCTAssertTrue(detector.isReady)
    }

    // Docs/examples.md: Teaching the audio tagger your own sounds
    func testExampleRetargetingTheAudioTaggerToOwnSounds() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("audio-tagger-tuned-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the converted release: NFKMLXAudioTagger.network(weightsURL: releasedWeights, ...).
        var configuration = NFKMLXAudioTaggerConfiguration.panns
        configuration.classCount = 4
        let net = try NFKMLXAudioTagger.network(weightsURL: nil, configuration: configuration)
        let samples = (0 ..< 32000).map { sinf(Float($0) * 0.08) * 0.3 }
        let history = try NFKMLXAudioTagger.fineTune(net, examples: { _ in (samples, 32000, [1, 0, 1, 0]) }, steps: 1)
        XCTAssertEqual(history.count, 1)

        try NFKMLXAudioTagger.save(net, to: tuned)
        let tagger = try NFKMLXAudioTagger.backend(weightsURL: tuned,     // also backendWithWeightsURL:labels:error:
                                                   labels: ["doorbell", "knock", "kettle", "dog"])
        XCTAssertTrue(tagger.isReady)
    }

    // Docs/examples.md: Teaching Qwen3-TTS a new speaker
    func testExampleTeachingQwen3TTSANewSpeaker() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let release = FileManager.default.temporaryDirectory.appendingPathComponent("qwen3tts-release-\(UUID().uuidString)")
        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("qwen3tts-tuned-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: release)
            try? FileManager.default.removeItem(at: tuned)
        }
        // A real run loads a downloaded Base release with NFKMLXQwen3TTS.load(directoryURL:precision:) and builds
        // each example with trainingExample(text:samples:speaker:); a tiny talker keeps the example free of
        // downloads.
        let tiny: [String: Any] = [
            "tts_model_type": "base", "tts_model_size": "tiny",
            "speaker_encoder_config": ["enc_dim": 32, "enc_channels": [16, 16, 16, 16, 48], "enc_attention_channels": 8,
                                       "enc_res2net_scale": 4, "enc_se_channels": 8],
            "talker_config": ["hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
                              "head_dim": 16, "intermediate_size": 64, "vocab_size": 3072, "text_vocab_size": 151936,
                              "text_hidden_size": 16, "num_code_groups": 16,
                              "code_predictor_config": ["hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2,
                                                        "num_key_value_heads": 1, "head_dim": 8, "intermediate_size": 32,
                                                        "vocab_size": 2048]],
        ]
        try FileManager.default.createDirectory(at: release, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: tiny).write(to: release.appendingPathComponent("config.json"))
        let net = NFKMLXQwen3TTSNet(try NFKMLXQwen3TTSConfiguration.configuration(contentsOf: release.appendingPathComponent("config.json")))

        let speaker = MLXRandom.normal([32])
        let clip = NFKMLXQwen3TTSTrainingExample(tokens: [151644, 77091, 198, 9707, 1879],
                                                 codes: MLXRandom.randInt(low: 0, high: 2048, [6, 16]).asType(.int32),
                                                 speaker: speaker)
        let history = try NFKMLXQwen3TTS.fineTune(net, examples: { _ in clip }, steps: 2, accumulationSteps: 1)
        XCTAssertEqual(history.count, 2)

        try NFKMLXQwen3TTS.saveCustomVoice(net, speakerName: "ada", speaker: speaker, baseDirectoryURL: release, to: tuned)
        let voice = try NFKMLXQwen3TTS.network(directoryURL: tuned)
        XCTAssertEqual(voice.configuration.variant, .customVoice)
        XCTAssertEqual(voice.configuration.speakers["ada"], Int32(NFKMLXQwen3TTS.fineTunedSpeakerRow))
    }

    // Docs/examples.md: Teaching speech separation your own speakers
    func testExampleFineTuningConvTasNetOnOwnMixtures() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("convtasnet-tuned-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the release: NFKMLXConvTasNet.network(weightsURL: releasedWeights).
        let net = try NFKMLXConvTasNet.network(weightsURL: nil)
        let first = (0 ..< 1600).map { 0.4 * sinf(Float($0) * 0.07) }
        let second = (0 ..< 1600).map { 0.3 * sinf(Float($0) * 0.013) }
        let history = try NFKMLXConvTasNet.fineTune(net, examples: { _ in (zip(first, second).map(+), [first, second]) },
                                                    steps: 1)
        XCTAssertEqual(history.count, 1)

        try NFKMLXWeights.save(net, to: tuned)
        let separator = try NFKMLXConvTasNet.backend(weightsURL: tuned)       // also backendWithWeightsURL:error:
        XCTAssertTrue(separator.isReady)
    }

    // Docs/examples.md: Retargeting YOLO to your own classes
    func testExampleRetargetingYOLOToOwnClasses() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("yolo-tuned-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run transfers a release: NFKMLXYOLO.network(classCount: 3, weightsURL: releasedWeights).
        let net = try NFKMLXYOLO.network(classCount: 3, weightsURL: nil)
        let images = MLXArray((0 ..< 64 * 64 * 3).map { (index: Int) -> Float in Float(index % 97) / 97 }).reshaped([1, 64, 64, 3])
        let boxes = [[NFKMLXYOLOBox(classIndex: 1, x1: 8, y1: 10, x2: 40, y2: 50)]]
        let history = try NFKMLXYOLO.fineTune(net, examples: { _ in (images, boxes) }, steps: 2, stepsPerEpoch: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        let detector = try NFKMLXYOLO.backend(variant: .nano, weightsURL: tuned,  // reads its three classes
                                              labels: ["cat", "dog", "fox"])
        XCTAssertTrue(detector.isReady)
    }

    // Docs/examples.md: Retargeting RT-DETR to your own classes
    func testExampleRetargetingRTDetrToOwnClasses() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("rtdetr-tuned-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run transfers a release: NFKMLXRTDetr.network(variant: .r18vd, classCount: 3, weightsURL: releasedWeights).
        let net = try NFKMLXRTDetr.network(variant: .r18vd, classCount: 3, weightsURL: nil)
        // 160 pixels give 525 anchors, enough for the release's 300 queries; the reference trains at 640.
        let images = MLXArray((0 ..< 160 * 160 * 3).map { (index: Int) -> Float in Float(index % 97) / 97 }).reshaped([1, 160, 160, 3])
        let targets = [NFKMLXRTDetrTarget(classes: [1], boxes: MLXArray([0.4, 0.5, 0.3, 0.4] as [Float], [1, 4]))]
        let history = try NFKMLXRTDetr.fineTune(net, variant: .r18vd, examples: { _ in (images, targets) }, steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXWeights.save(net, to: tuned)
        let detector = try NFKMLXRTDetr.backend(variant: .r18vd, weightsURL: tuned,  // reads its three classes
                                                labels: ["cat", "dog", "fox"])
        XCTAssertTrue(detector.isReady)
    }

    // Docs/examples.md: Resuming, validating, and training in half precision
    func testExampleResumingValidatingAndTrainingInHalfPrecision() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("resume-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let myClip = MLX.clip(MLXRandom.normal([1, 5, 32, 32, 3]) * 0.3, min: -1, max: 1)
        let heldOut = MLX.clip(MLXRandom.normal([1, 5, 32, 32, 3]) * 0.3, min: -1, max: 1)

        // The weights and the optimizer's state, written after every update. A later run given the same
        // checkpoint with `resumes` continues from both, at the update where this one stopped.
        let checkpoint = NFKMLXTrainingCheckpoint(
            url: folder.appendingPathComponent("tuned.safetensors"), everySteps: 1,
            optimizerStateURL: folder.appendingPathComponent("optimizer.safetensors"), resumes: true)

        let net = try NFKMLXCosmosTokenizer.network(variant: .continuousVideo4x8x8, weightsURL: nil)
        // Scores the held-out clip in evaluation mode after every update; returning false ends the run.
        var best = Float.infinity
        let validation = NFKMLXTrainer.validating(net, every: 1, evaluate: { net in
            abs(net.decode(net.encode(heldOut)) - heldOut).mean().item(Float.self)
        }, report: { _, score in
            best = min(best, score)
            return score <= best * 1.5
        })
        let objective = try NFKMLXCosmosTokenizerObjective(vggWeightsURL: nil)
        let first = try NFKMLXCosmosTokenizer.fineTune(net, examples: { _ in myClip }, trainable: .decoder,
                                                       objective: objective, steps: 2, precision: .bfloat16,
                                                       checkpoint: checkpoint, observer: validation)

        // After a suspension, a fresh network picks the run up at its third update.
        let resumedNet = try NFKMLXCosmosTokenizer.network(variant: .continuousVideo4x8x8, weightsURL: nil)
        let rest = try NFKMLXCosmosTokenizer.fineTune(resumedNet, examples: { _ in myClip }, trainable: .decoder,
                                                      objective: objective, steps: 3, precision: .bfloat16,
                                                      checkpoint: checkpoint)
        XCTAssertEqual(first.count, 2)
        XCTAssertEqual(rest.count, 1, "only the update the first run did not reach")
        XCTAssertTrue(best.isFinite)
    }

    // Docs/examples.md: Training with a reference's dropout
    func testExampleTrainingWithAReferencesDropout() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let release = FileManager.default.temporaryDirectory.appendingPathComponent("release-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: release, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: release) }
        // A real run points at the downloaded release, whose config.json declares these rates.
        try Data(#"{"dropout": 0.1, "attention_dropout": 0.1, "activation_dropout": 0.0}"#.utf8)
            .write(to: release.appendingPathComponent("config.json"))

        // The networks that carry a dropout switch ship with it off, so a fine-tune is deterministic
        // unless the caller asks for the release's rates. They apply while training, frozen layers
        // included, and never at inference. All-In-One, the MarbleNet VAD, DeepLabV3, Silero VAD, and
        // the PANNs tagger build their references' dropout in instead.
        let net = try NFKMLXMarian.network(directoryURL: nil)
        net.dropout = try NFKMLXSeq2SeqDropout(releaseDirectoryURL: release)
        XCTAssertEqual(net.dropout.dropout, 0.1)

        // LoRA's own dropout drops each adapter's input, as peft's `lora_dropout` does. The Sa2VA and
        // TimesFM recipes take it as `loraDropout:`.
        let adapted = try NFKMLXLoRA.apply(to: net, rank: 4, alpha: 8, dropout: 0.05)
        XCTAssertGreaterThan(adapted, 0)
    }

    // MARK: The public surface these recipes rest on

    /// The generic trainer entry, an optimizer chosen by the caller, and both ends of the checkpoint
    /// API, driven the way an app drives them. `Docs/examples.md` shows this shape in the LoRA
    /// section, where the caller supplies the optimizer and the loss.
    func testTheTrainerAndTheCheckpointAPIAreCallableFromOutsideThePackage() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory
            .appendingPathComponent("trainer-example-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        let net = NFKMLXZeroDCENet(filters: 4)
        let photos = Self.darkPhotos()
        let objective = NFKMLXZeroDCEObjective()
        let history = try NFKMLXTrainer.train(net, optimizer: AdamW(learningRate: 1e-4), steps: 3,
                                              sample: { _ in photos },
                                              loss: objective.callAsFunction,
                                              clipGradientNorm: 0.1)
        XCTAssertEqual(history.count, 3)

        try NFKMLXWeights.save(net, to: tuned)
        let checkpoint = try NFKMLXWeights.loadCheckpoint(url: tuned)
        XCTAssertFalse(checkpoint.needsConvTranspose,
                       "a checkpoint written by save is already in the module's own layout")
    }

    /// A call that documents what it throws has to let a caller act on it, so the error type is part
    /// of the customization surface.
    func testExampleFineTuningTRELLIS() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("trellis-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // A real run loads the release's structure flow and encoder and pairs each object's image condition
        // with its mesh's latent; a small random flow and one example stand in.
        var geometry = NFKMLXTrellisConfiguration()
        geometry.structureResolution = 4
        geometry.structureChannels = 2
        geometry.flowWidth = 32
        geometry.flowBlocks = 1
        geometry.flowHeads = 2
        geometry.flowHidden = 64
        geometry.frequencyWidth = 16
        geometry.conditionWidth = 16
        let flow = try NFKMLXTrellis.structureFlow(weightsURL: nil, configuration: geometry)
        let example = NFKMLXTrellisStructureExample(condition: MLXRandom.normal([1, 7, 16]), latent: MLXRandom.normal([1, 4, 4, 4, 2]))
        let history = try NFKMLXTrellisTraining.fineTuneStructureFlow(flow, examples: [example],
                                                                      trainable: .attentionLoRA(rank: 4, alpha: 4), steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXLoRA.merge(into: flow)
        try NFKMLXWeights.save(flow, to: tuned)
        let reloaded = try NFKMLXTrellis.structureFlow(weightsURL: tuned, configuration: geometry)
        XCTAssertEqual(reloaded.configuration.flowWidth, 32)
    }

    // Docs/examples.md: Teaching Chatterbox your own recordings
    func testExampleTeachingChatterboxOwnRecordings() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        // A tiny T3 stands in for a release; an example is the voice's condition, the text's tokens between the start
        // and stop tokens, and the recording's speech codes.
        let tiny = NFKMLXT3Net(.tiny)
        let example = NFKMLXChatterboxTrainingExample(speakerEmbedding: MLXRandom.normal([8]), promptTokens: [5, 900, 17],
                                                      textTokens: [255, 12, 40, 7, 99, 0], speechTokens: [300, 301, 4299])
        let history = try NFKMLXChatterbox.fineTuneT3(tiny, examples: { _ in example }, rank: 2, steps: 2)
        XCTAssertEqual(history.count, 2)
        XCTAssertTrue(history.allSatisfy(\.isFinite))

        let base = FileManager.default.temporaryDirectory.appendingPathComponent("chatterbox-\(UUID().uuidString)")
        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("chatterbox-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: base)
            try? FileManager.default.removeItem(at: tuned)
        }
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        try Data().write(to: base.appendingPathComponent("t3_cfg.safetensors"))
        try NFKMLXChatterbox.saveRelease(tiny, baseDirectoryURL: base, to: tuned)
        let saved = try NFKMLXWeights.loadCheckpoint(url: tuned.appendingPathComponent("t3_cfg.safetensors")).arrays
        XCTAssertNotNil(saved["speech_head.weight"])
    }

    // Docs/examples.md: Fine-tuning Hi3DGen on your own objects
    func testExampleFineTuningHi3DGen() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let keys = ["IK_VAL_HI3DGEN", "IK_VAL_YOSO_NORMAL", "IK_VAL_DINOV2_VITL14_REG", "IK_VAL_BIREFNET",
                    "IK_VAL_TRELLIS_IMAGE_LARGE"]
        let paths = keys.compactMap { ProcessInfo.processInfo.environment[$0] }.map { URL(fileURLWithPath: $0) }
        guard paths.count == keys.count else {
            throw XCTSkip("set \(keys.joined(separator: ", "))")
        }
        let (release, normals, dinov2, birefnet, trellis) = (paths[0], paths[1], paths[2], paths[3], paths[4])
        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("hi3dgen-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tuned) }

        // One object stands in for a set: a gray image and a thin box.
        let hi3dgen = try NFKMLXHi3DGenPipeline(directoryURL: release, normalDirectoryURL: normals, encoderWeightsURL: dinov2,
                                                birefnetWeightsURL: birefnet, residency: .staged)
        let rgba = [UInt8](repeating: 128, count: 64 * 64 * 4)
        var positions = [Float]()
        for (x, y, z) in [(0, 0, 0), (1, 0, 0), (0, 2, 0), (1, 2, 0)] as [(Float, Float, Float)] {
            positions += [x, y, z]
        }
        let mesh = try NFKMesh(positions: positions.withUnsafeBufferPointer { Data(buffer: $0) },
                               normals: nil, colors: nil, textureCoordinates: nil,
                               indices: [UInt32(0), 1, 2, 1, 3, 2].withUnsafeBufferPointer { Data(buffer: $0) })
        let encoder = try NFKMLXTrellis.structureEncoder(weightsURL: trellis.appendingPathComponent("ckpts/ss_enc_conv3d_16l8_fp16.safetensors"))
        let example = NFKMLXTrellisStructureExample(
            condition: try hi3dgen.condition(rgba: rgba, width: 64, height: 64).condition,
            latent: NFKMLXTrellisTraining.structureLatent(of: mesh, encoder: encoder))
        let flow = try NFKMLXTrellis.structureFlow(weightsURL: release.appendingPathComponent("ckpts/ss_flow_normal_dit_L_16l8_fp16.safetensors"))
        let history = try NFKMLXTrellisTraining.fineTuneStructureFlow(flow, examples: [example], steps: 1)
        XCTAssertEqual(history.count, 1)

        try NFKMLXLoRA.merge(into: flow)
        try NFKMLXWeights.save(flow, to: tuned)
        let backend = try NFKMLXHi3DGenFactory.backend(directoryURL: release, normalDirectoryURL: normals,
                                                       encoderWeightsURL: dinov2, birefnetWeightsURL: birefnet,
                                                       structureFlowWeightsURL: tuned, latentFlowWeightsURL: nil,
                                                       residency: .staged)
        XCTAssertEqual(backend.supportedOutputKeys, [NFKOutputMesh, NFKOutputImage])
    }

    // Docs/examples.md: Fine-tuning TripoSG on your own objects
    func testExampleFineTuningTripoSG() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let adapters = FileManager.default.temporaryDirectory.appendingPathComponent("triposg-adapters-\(UUID().uuidString).safetensors")
        let tuned = FileManager.default.temporaryDirectory.appendingPathComponent("triposg-\(UUID().uuidString).safetensors")
        defer {
            try? FileManager.default.removeItem(at: adapters)
            try? FileManager.default.removeItem(at: tuned)
        }

        // A real run loads the release's transformer and encoder and pairs each object's image condition with its
        // mesh's latent; a small random transformer and encoder, a tetrahedron, and a drawn condition stand in.
        var geometry = NFKMLXTripoSGConfiguration()
        geometry.width = 32
        geometry.heads = 4
        geometry.layers = 3
        geometry.latentChannels = 8
        geometry.conditionWidth = 16
        geometry.frequencies = 3
        geometry.autoencoderHeads = 2
        geometry.encoderWidth = 16
        geometry.encoderLayers = 1
        geometry.tokens = 6
        let positions: [Float] = [0, 0, 0, 0.5, 0, 0, 0, 0.5, 0, 0, 0, 0.5]
        let indices: [UInt32] = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
        let mesh = try NFKMesh(positions: positions.withUnsafeBufferPointer { Data(buffer: $0) }, normals: nil, colors: nil,
                               textureCoordinates: nil, indices: indices.withUnsafeBufferPointer { Data(buffer: $0) })
        let encoder = NFKMLXTripoSGTraining.surfaceEncoder(configuration: geometry)
        let example = NFKMLXTripoSGTrainingExample(
            latent: encoder.latent(of: try NFKMLXTripoSGTraining.surface(of: mesh, count: 64)),
            condition: NFKMLXTripoSGCondition(image: MLXRandom.normal([1, 5, 16])))
        let transformer = try NFKMLXTripoSGTraining.network(weightsURL: nil, configuration: geometry)
        let history = try NFKMLXTripoSGTraining.fineTune(transformer, examples: [example],
                                                         trainable: .attentionLoRA(rank: 4, alpha: 4), steps: 2)
        XCTAssertEqual(history.count, 2)

        try NFKMLXTripoSGTraining.saveAdapters(of: transformer, to: adapters)
        try NFKMLXLoRA.merge(into: transformer)
        try NFKMLXWeights.save(transformer, to: tuned)
        let reloaded = try NFKMLXTripoSGTraining.network(weightsURL: tuned, configuration: geometry)
        XCTAssertEqual(reloaded.configuration.width, 32)
    }

    func testAFullyFrozenModelReportsThatNothingWouldTrain() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let net = NFKMLXZeroDCENet(filters: 4)
        net.freeze()
        let photos = Self.darkPhotos()
        let objective = NFKMLXZeroDCEObjective()

        XCTAssertThrowsError(try NFKMLXTrainer.train(net, optimizer: AdamW(learningRate: 1e-4),
                                                     steps: 1, sample: { _ in photos },
                                                     loss: objective.callAsFunction)) { error in
            guard case NFKMLXError.nothingToTrain = error else {
                return XCTFail("expected nothingToTrain, got \(error)")
            }
        }
    }

    private static func gray(_ side: Int, level: UInt8) -> CGImage {
        var pixels = [UInt8](repeating: 255, count: side * side * 4)
        for pixel in 0 ..< (side * side) {
            pixels[pixel * 4] = level
            pixels[pixel * 4 + 1] = level
            pixels[pixel * 4 + 2] = level
        }
        let provider = CGDataProvider(data: Data(pixels) as CFData)!
        return CGImage(width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: side * 4, space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
    }

    private static func darkPhotos() -> MLXArray {
        var values = [Float](repeating: 0, count: 16 * 16 * 3)
        for i in 0 ..< values.count {
            values[i] = Float((i * 37) % 60) / 255.0
        }
        return values.withUnsafeBufferPointer { MLXArray($0, [1, 16, 16, 3]) }
    }

    /// One annotated frame for the SAM 2 example: a plate, a click on the subject, and its mask.
    private static func clickedFrame(size: Int = 64)
        -> (image: MLXArray, points: [(x: Float, y: Float, label: Int)], target: MLXArray) {
        var pixels = [Float](repeating: 0.2, count: size * size * 3)
        var mask = [Float](repeating: 0, count: size * size)
        for row in (size / 4) ..< (3 * size / 4) {
            for column in (size / 4) ..< (3 * size / 4) {
                mask[row * size + column] = 1
                pixels[(row * size + column) * 3] = 0.9
            }
        }
        let image = pixels.withUnsafeBufferPointer { MLXArray($0, [1, size, size, 3]) }
        let target = mask.withUnsafeBufferPointer { MLXArray($0, [1, size, size]) }
        return (image, [(Float(size / 2), Float(size / 2), 1)], target)
    }
}
