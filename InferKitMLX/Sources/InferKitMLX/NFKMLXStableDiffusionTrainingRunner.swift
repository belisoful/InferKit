//
//  NFKMLXStableDiffusionTrainingRunner.swift
//  InferKitMLX
//
//  Stable Diffusion's LoRA recipe under NFKMLXTrainingEngine. NFKMLXStableDiffusionTraining.swift holds the
//  recipe itself.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import MLXNN

/// The keys of the settings a recipe of ``NFKMLXTrainingEngine`` takes beside the core's `NFKTrainingSetting*`.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXTrainingSettingKey)
public final class NFKMLXTrainingSettingKey: NSObject {
    /// The γ of Min-SNR, which weighs each image's error by its clamped signal-to-noise ratio; 0 weighs every
    /// timestep alike (`NSNumber`).
    @objc public static let snrGamma = "NFKMLXTrainingSnrGamma"
    /// How much of one more draw per image and channel joins the noise (`NSNumber`).
    @objc public static let noiseOffset = "NFKMLXTrainingNoiseOffset"
    /// Whether the passes compute in bfloat16 over float32 adapters (`NSNumber` boolean). It takes less memory, and
    /// on an M1 Max more time.
    @objc public static let halfPrecision = "NFKMLXTrainingHalfPrecision"
    /// Which parameters train, one of the setting's choices (`NSString`).
    @objc public static let trainable = "NFKMLXTrainingTrainable"
    /// The share of activations left out while the run trains (`NSNumber`).
    @objc public static let dropout = "NFKMLXTrainingDropout"
    /// The most values a forecaster's window holds before the cut (`NSNumber`).
    @objc public static let contextLength = "NFKMLXTrainingContextLength"
    /// How many batches each update averages (`NSNumber`).
    @objc public static let accumulationSteps = "NFKMLXTrainingAccumulationSteps"
    /// The weight on a relevant pair; 0 takes the irrelevant pairs per relevant one (`NSNumber`).
    @objc public static let positiveWeight = "NFKMLXTrainingPositiveWeight"
    /// The tokens above which an example is cut (`NSNumber`).
    @objc public static let maximumTokens = "NFKMLXTrainingMaximumTokens"
    /// Whether the backward pass holds one block's activations at a time (`NSNumber`, a boolean).
    @objc public static let recomputesBlocks = "NFKMLXTrainingRecomputesBlocks"
    /// Whether the feed-forward layers take adapters beside the attention's (`NSNumber`, a boolean).
    @objc public static let adaptsFeedForward = "NFKMLXTrainingAdaptsFeedForward"
    /// How many points are sampled from each mesh's surface (`NSNumber`).
    @objc public static let surfacePoints = "NFKMLXTrainingSurfacePoints"
    /// How a mesh's latent is read from the encoder's posterior, one of the setting's choices (`NSString`).
    @objc public static let latentDraw = "NFKMLXTrainingLatentDraw"
    /// How many objects of a scene each step trains on; 0 takes each scene as it is (`NSNumber`).
    @objc public static let objectsPerStep = "NFKMLXTrainingObjectsPerStep"
    /// BiRefNet's `model.safetensors`, which cuts out the object of a picture without transparency (a path).
    @objc public static let backgroundRemover = "NFKMLXTrainingBackgroundRemover"
}

/// The peaks a recipe's runs were recorded at, batch size 1 and rank 4, at two resolutions.
struct NFKMLXTrainingMemoryRecord: Sendable {
    /// Bytes at each precision.
    struct Peak: Sendable {
        let resolution: Int
        let float32: Int
        let bfloat16: Int
    }

    let smaller: Peak
    let larger: Peak
    /// What one more rank adds: its weights, their gradients, and AdamW's two moments, in float32.
    let bytesPerRank: Int

    static let rank = 4

    /// On an M1 Max, over 3:2 pictures and 200 steps, rounded up. A run of a few steps peaks lower.
    static let stableDiffusion15 = NFKMLXTrainingMemoryRecord(
        smaller: Peak(resolution: 512, float32: 6_220_000_000, bfloat16: 4_230_000_000),
        larger: Peak(resolution: 768, float32: 6_290_000_000, bfloat16: 4_810_000_000), bytesPerRank: 3_190_000)

    /// The recorded peak, or one between the two by the pixels a step reads. Past the larger there is no estimate.
    func estimate(resolution: Int, batchSize: Int, rank: Int, half: Bool) -> NFKTrainingMemoryEstimate {
        let low = half ? smaller.bfloat16 : smaller.float32, high = half ? larger.bfloat16 : larger.float32
        if batchSize == 1, rank == Self.rank, let peak = [smaller.resolution: low, larger.resolution: high][resolution] {
            return NFKTrainingMemoryEstimate(peakByteCount: peak, basis: NFKTrainingMemoryBasisMeasured)
        }
        let least = Double(smaller.resolution * smaller.resolution), most = Double(larger.resolution * larger.resolution)
        let pixels = Double(resolution * resolution) * Double(batchSize)
        guard pixels <= most else { return .unknown() }
        let share = max(pixels - least, 0) / (most - least)
        let peak = low + Int(Double(high - low) * share) + max(rank - Self.rank, 0) * bytesPerRank
        return NFKTrainingMemoryEstimate(peakByteCount: peak, basis: NFKTrainingMemoryBasisApproximate)
    }
}

/// LoRA adapters for a Stable Diffusion release, trained on images and their captions.
///
/// @discussion The training step and its defaults are diffusers'. The sizes images train at, and the batches by
/// size, are the engine's own: diffusers' trainer cuts every image to a square.
struct NFKMLXStableDiffusionTrainingRunner: NFKMLXTrainingRunner {
    let recipe: NFKTrainingRecipe
    let imageSideMultiple: Int?
    private let configuration: NFKMLXSDTextToImageConfiguration
    private let baseModel: String?
    private let memory: NFKMLXTrainingMemoryRecord?
    private let reader: @Sendable (URL) throws -> NFKMLXSDExampleReader
    private let network: @Sendable (URL) throws -> NFKMLXSDUNet

    /// The recipe of a published release.
    init(model: NFKMLXStableDiffusionModel, displayName: String, memory: NFKMLXTrainingMemoryRecord?) {
        let release = NFKMLXStableDiffusionRelease(model)
        let configuration = release.configuration
        self.init(modelIdentifier: NFKMLXCatalogImage.stableDiffusionName(model), displayName: displayName,
                  configuration: configuration, baseModel: release.repository, memory: memory,
                  reader: { try NFKMLXSDExampleReader(configuration: configuration, directoryURL: $0) },
                  network: { try NFKMLXTextToImage.network(configuration: configuration, directoryURL: $0) })
    }

    init(modelIdentifier: String, displayName: String, configuration: NFKMLXSDTextToImageConfiguration, baseModel: String?,
         memory: NFKMLXTrainingMemoryRecord? = nil,
         reader: @escaping @Sendable (URL) throws -> NFKMLXSDExampleReader,
         network: @escaping @Sendable (URL) throws -> NFKMLXSDUNet) {
        let multiple = configuration.latentStride << (configuration.unet.blockChannels.count - 1)
        self.configuration = configuration
        self.baseModel = baseModel
        self.memory = memory
        self.reader = reader
        self.network = network
        imageSideMultiple = multiple
        recipe = NFKTrainingRecipe(
            identifier: "\(modelIdentifier)/lora", modelIdentifier: modelIdentifier, displayName: "\(displayName) LoRA",
            summary: "Teaches the model a style or a subject from your own images and captions, with the settings of "
                + "diffusers' LoRA trainer.",
            level: NFKTrainingLevelLoRA,
            inputPorts: [.input(NFKInputPrompt, required: true, title: "Caption",
                                help: "The sentence the image teaches. Past 75 tokens it is truncated, as a prompt is.")],
            outputPorts: [.output(NFKOutputImage, required: true, title: "Image",
                                  help: "Scaled to the resolution's area. An image whose proportions no trained size has "
                                      + "loses an equal strip from both ends of one axis.")],
            settings: Self.settings(side: configuration.sampleSize * configuration.latentStride, multiple: multiple),
            outputKind: NFKTrainingOutputKindAdapter,
            adapterBase: NFKMLXCatalogImage.stableDiffusionAdapterBase(configuration), canExtendSteps: true, problem: nil)
    }

    private static func settings(side: Int, multiple: Int) -> [NFKModelOption] {
        let integer = NFKModelOptionKindInteger, number = NFKModelOptionKindNumber
        return [
            .option(NFKTrainingSettingSteps, kind: integer, title: "Steps", help: "How many updates the run makes.",
                    defaultValue: 500, minimum: 1, step: 1),
            .option(NFKTrainingSettingRank, kind: integer, title: "Rank",
                    help: "The adapters' size. A higher rank holds more detail and makes a larger file.",
                    defaultValue: 4, minimum: 1, maximum: 128, step: 1),
            .option(NFKTrainingSettingAlpha, kind: number, title: "Alpha",
                    help: "The adapters' strength is alpha over rank. 0 follows the rank, a strength of 1.",
                    defaultValue: 0, minimum: 0),
            .option(NFKTrainingSettingLearningRate, kind: number, title: "Learning rate", help: "AdamW's rate.",
                    defaultValue: 1e-4, minimum: 0),
            .option(NFKTrainingSettingWeightDecay, kind: number, title: "Weight decay", help: "AdamW's decoupled weight decay.",
                    defaultValue: 0.01, minimum: 0),
            .option(NFKTrainingSettingGradientNorm, kind: number, title: "Gradient norm",
                    help: "The bound on the global gradient norm. 0 bounds nothing.", defaultValue: 1, minimum: 0),
            .option(NFKTrainingSettingBatchSize, kind: integer, title: "Batch size",
                    help: "How many images each update reads. A batch holds images of one size, so the last batch of a size "
                        + "can be smaller.",
                    defaultValue: 1, minimum: 1, step: 1),
            .option(NFKTrainingSettingResolution, kind: integer, title: "Resolution",
                    help: "The side in pixels of the square whose area each image is scaled to. Both sides of an image are "
                        + "multiples of \(multiple).",
                    defaultValue: side, minimum: NSNumber(value: multiple), maximum: NSNumber(value: side * 2),
                    step: NSNumber(value: multiple)),
            .option(NFKTrainingSettingSeed, kind: integer, title: "Seed", help: "The seed of every draw the run makes.",
                    defaultValue: 0),
            .option(NFKMLXTrainingSettingKey.snrGamma, kind: number, title: "Min-SNR gamma",
                    help: "Weighs each image's error by its clamped signal-to-noise ratio; 5 is the usual value. 0 weighs every "
                        + "timestep alike.",
                    defaultValue: 0, minimum: 0),
            .option(NFKMLXTrainingSettingKey.noiseOffset, kind: number, title: "Noise offset",
                    help: "Lets a run learn very dark and very bright images. 0 adds nothing.", defaultValue: 0, minimum: 0,
                    maximum: 1),
            .option(NFKMLXTrainingSettingKey.halfPrecision, kind: NFKModelOptionKindBoolean, title: "Half precision",
                    help: "Computes in bfloat16, which takes less memory. On an M1 Max each step takes 1.4 to 1.5 times "
                        + "as long. The adapters keep a float32 copy.",
                    defaultValue: false),
        ]
    }

    func memoryEstimate(for request: NFKTrainingRequest, settings: NFKMLXTrainingSettings) -> NFKTrainingMemoryEstimate {
        memory?.estimate(resolution: settings.integer(NFKTrainingSettingResolution),
                         batchSize: settings.integer(NFKTrainingSettingBatchSize),
                         rank: settings.integer(NFKTrainingSettingRank),
                         half: settings.boolean(NFKMLXTrainingSettingKey.halfPrecision)) ?? .unknown()
    }

    // MARK: Problems

    func problems(with request: NFKTrainingRequest, settings: NFKMLXTrainingSettings) -> [NFKTrainingProblem] {
        // A folder that is missing is the core's own problem.
        guard FileManager.default.fileExists(atPath: request.modelURL.path) else { return [] }
        guard (try? NFKMLXSDReleaseFiles(directoryURL: request.modelURL)) != nil else {
            return [Self.modelProblem("The folder \(request.modelURL.lastPathComponent) lacks the unet, vae, or text_encoder "
                                      + "weights of a Stable Diffusion release.")]
        }
        guard let stored = Self.shape(ofUNetIn: request.modelURL),
              stored != [configuration.unet.crossAttentionDimensions, configuration.unet.inputChannels] else { return [] }
        return [Self.modelProblem("The folder \(request.modelURL.lastPathComponent) holds another Stable Diffusion generation "
                                  + "or an inpainting release. This recipe trains \(recipe.modelIdentifier).")]
    }

    private static func modelProblem(_ message: String) -> NFKTrainingProblem {
        NFKTrainingProblem(key: "modelURL", code: NFKTrainingProblemMissingModel, message: message)
    }

    /// The caption width and the input channels `unet/config.json` states, or nil where it states neither.
    private static func shape(ofUNetIn directory: URL) -> [Int]? {
        let file = directory.appendingPathComponent("unet/config.json")
        guard let data = try? Data(contentsOf: file),
              let stated = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let width = stated["cross_attention_dim"] as? Int, let channels = stated["in_channels"] as? Int else { return nil }
        return [width, channels]
    }

    // MARK: The run

    func run(_ run: NFKMLXTrainingRun) throws {
        let settings = run.settings
        let (store, sizes) = try encoded(run)
        // The encoders' buffers go back before the UNet loads.
        NFKMLXGPU.clearCache()
        let half = settings.boolean(NFKMLXTrainingSettingKey.halfPrecision)
        let unet = try run.load {
            let unet = try network(run.request.modelURL)
            if half { Self.halve(unet) }
            return unet
        }
        var order = NFKMLXTrainingGroupedOrder(groups: sizes, batchSize: settings.integer(NFKTrainingSettingBatchSize),
                                               seed: settings.seed)
        let rank = settings.integer(NFKTrainingSettingRank), alpha = settings.number(NFKTrainingSettingAlpha)
        let gamma = settings.number(NFKMLXTrainingSettingKey.snrGamma)
        let norm = settings.number(NFKTrainingSettingGradientNorm)
        let scaleFactor = configuration.vae.scaleFactor
        try run.train(unet, save: { [baseModel] unet, url in
            try NFKMLXTextToImage.saveAdapters(of: unet, toFileURL: url, baseModel: baseModel)
        }, body: { checkpoint, observer in
            try NFKMLXTextToImage.fineTune(
                unet,
                examples: { step in
                    try order.batch(at: step).map { try Self.example(store.arrays(at: $0), scaleFactor: scaleFactor) }
                },
                trainable: .lora(rank: rank, alpha: alpha > 0 ? alpha : Float(rank)),
                objective: NFKMLXSDObjective(predictionType: configuration.predictionType, snrGamma: gamma > 0 ? gamma : nil,
                                             noiseOffset: settings.number(NFKMLXTrainingSettingKey.noiseOffset)),
                learningRate: settings.number(NFKTrainingSettingLearningRate),
                weightDecay: settings.number(NFKTrainingSettingWeightDecay), steps: settings.steps, seed: settings.seed,
                clipGradientNorm: norm > 0 ? norm : nil,
                precision: half ? .bfloat16 : .float32,
                checkpoint: checkpoint, observer: observer)
        })
    }

    /// The items as latent distributions and caption states, with the size each trains at. The autoencoder and the
    /// text tower are released on return, before the UNet loads.
    private func encoded(_ run: NFKMLXTrainingRun) throws -> (NFKMLXTrainingItemStore, [[Int]]) {
        let resolution = run.settings.integer(NFKTrainingSettingResolution)
        var reader: NFKMLXSDExampleReader?
        var sizes = [[Int]]()
        let store = try run.prepareItems { item, _ in
            guard let caption = item.inputs[NFKInputPrompt] as? String else {
                throw Self.unreadable("Its caption is not text.")
            }
            guard let value = item.outputs[NFKOutputImage] else {
                throw Self.unreadable("It has no image.")
            }
            let image = try NFKMLXImageBridge.cgImage(fromValue: value)
            let current = try reader ?? self.reader(run.request.modelURL)
            reader = current
            let fit = NFKMLXTrainingImageFit(imageWidth: image.width, imageHeight: image.height, resolution: resolution,
                                             sideMultiple: current.sideMultiple)
            guard let kept = fit.cropped(image) else {
                throw Self.unreadable("Its image cannot be cut to \(fit.width) × \(fit.height).")
            }
            let example = try current.example(image: kept, caption: caption, width: fit.width, height: fit.height)
            sizes.append([fit.width, fit.height])
            return ["mean": example.mean, "logVariance": example.logVariance, "context": example.context]
        }
        return (store, sizes)
    }

    /// Converts the frozen network to bfloat16, one layer at a time. A layer `trains` names keeps its float32.
    ///
    /// @discussion The trainer converts a float32 network for the run and keeps the float32 weights to restore,
    /// one and a half times the weights. This run writes the adapters alone, so nothing is restored.
    static func halve(_ network: Module, except trains: (Module) -> Bool = { _ in false }) {
        for (_, layer) in network.leafModules().flattened() where !trains(layer) {
            layer.apply { $0.dtype == .float32 ? $0.asType(.bfloat16) : $0 }
            eval(layer)
        }
        NFKMLXGPU.clearCache()
    }

    private static func example(_ arrays: [String: MLXArray], scaleFactor: Float) throws -> NFKMLXSDTrainingExample {
        guard let mean = arrays["mean"], let logVariance = arrays["logVariance"], let context = arrays["context"] else {
            throw unreadable("An encoded item lost its arrays.")
        }
        return NFKMLXSDTrainingExample(mean: mean, logVariance: logVariance, context: context, scaleFactor: scaleFactor)
    }

    private static func unreadable(_ message: String) -> NSError {
        NFKMLXTrainingRun.error(.unusableItem, message)
    }
}
