//
//  NFKMLXTripoSGTrainingRunner.swift
//  InferKitMLX
//
//  TripoSG's LoRA recipe under NFKMLXTrainingEngine, for the image release and for scribble, and the settings it shares
//  with MIDI-3D's. NFKMLXTripoSGTraining.swift holds the recipe itself.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

/// The settings of the recipes that train TripoSG's transformer.
struct NFKMLXTripoSGTrainingSettings {
    static let sample = "sample"
    static let mean = "mean"

    let trainable: NFKMLXTripoSGTrainable
    let learningRate: Float
    let weightDecay: Float
    let gradientNorm: Float?
    let accumulationSteps: Int
    let recomputesBlocks: Bool
    let precision: NFKMLXTripoSGPrecision
    let baseBits: Int?
    let surfacePoints: Int
    let latentDraw: NFKMLXTripoSGLatentDraw

    init(_ settings: NFKMLXTrainingSettings) {
        let rank = settings.integer(NFKTrainingSettingRank), stated = settings.number(NFKTrainingSettingAlpha)
        let alpha = stated > 0 ? stated : Float(rank)
        trainable = settings.boolean(NFKMLXTrainingSettingKey.adaptsFeedForward)
            ? .attentionAndFeedForwardLoRA(rank: rank, alpha: alpha) : .attentionLoRA(rank: rank, alpha: alpha)
        learningRate = settings.number(NFKTrainingSettingLearningRate)
        weightDecay = settings.number(NFKTrainingSettingWeightDecay)
        let norm = settings.number(NFKTrainingSettingGradientNorm)
        gradientNorm = norm > 0 ? norm : nil
        accumulationSteps = settings.integer(NFKMLXTrainingSettingKey.accumulationSteps)
        recomputesBlocks = settings.boolean(NFKMLXTrainingSettingKey.recomputesBlocks)
        precision = settings.boolean(NFKMLXTrainingSettingKey.halfPrecision) ? .bfloat16 : .float32
        let bits = settings.integer(NFKTrainingSettingBaseBits)
        baseBits = bits > 0 ? bits : nil
        surfacePoints = settings.integer(NFKMLXTrainingSettingKey.surfacePoints)
        latentDraw = settings.string(NFKMLXTrainingSettingKey.latentDraw) == Self.mean ? .mean : .sample
    }

    static func options() -> [NFKModelOption] {
        let options = NFKMLXTripoSGFineTuneOptions()
        let packings: [(value: Any, title: String)] = [0, 8, 6, 5, 4, 3, 2].map { (bits: Int) -> (value: Any, title: String) in
            (value: bits, title: bits == 0 ? "Not packed" : "\(bits) bits")
        }
        return [
            .trainingSteps(options.steps),
            .trainingRank(options.rank),
            .trainingAlpha,
            .option(NFKMLXTrainingSettingKey.adaptsFeedForward, kind: NFKModelOptionKindBoolean, title: "Adapt feed-forward",
                    help: "Trains adapters on the feed-forward layers beside the attention's, for a larger file.",
                    defaultValue: options.adaptsFeedForward),
            .trainingLearningRate(options.learningRate, help: "AdamW's rate, constant over the run."),
            .trainingWeightDecay(options.weightDecay),
            .trainingGradientNorm(Double(options.clipGradientNorm)),
            .trainingAccumulation(1),
            .option(NFKMLXTrainingSettingKey.surfacePoints, kind: NFKModelOptionKindInteger, title: "Surface points",
                    help: "How many points are sampled from each mesh's surface.", defaultValue: options.surfacePoints, minimum: 1,
                    step: 1),
            .option(NFKMLXTrainingSettingKey.latentDraw, kind: NFKModelOptionKindChoice, title: "Latent",
                    help: "Whether a mesh's encoding is drawn from the encoder's distribution or is its mean.",
                    defaultValue: sample, choices: [(sample, "Drawn"), (mean, "Mean")]),
            .trainingRecomputesBlocks(options.recomputesBlocksInBackward),
            .option(NFKMLXTrainingSettingKey.halfPrecision, kind: NFKModelOptionKindBoolean, title: "Half precision",
                    help: "Holds the frozen transformer in bfloat16, for half its memory.", defaultValue: false),
            .option(NFKTrainingSettingBaseBits, kind: NFKModelOptionKindChoice, title: "Base bits",
                    help: "Packs the frozen transformer's layers, for less memory. The adapters stay in float32.",
                    defaultValue: options.quantizationBits, choices: packings),
            .trainingSeed,
        ]
    }

    /// Whether the run holds the frozen transformer and its activations as the recorded runs did.
    var isHeldAsRecorded: Bool {
        guard case .attentionLoRA = trainable else { return false }
        return recomputesBlocks && precision == .float32 && baseBits == nil
    }

    /// What the adapters and the surface samples of a run take, beside the recorded runs' own.
    static func sizes(_ settings: NFKMLXTrainingSettings) -> [(size: Int, recorded: Int)] {
        [(settings.integer(NFKTrainingSettingRank), 16),
         (settings.integer(NFKMLXTrainingSettingKey.surfacePoints), NFKMLXTripoSGTraining.referenceSurfacePoints)]
    }

    static func modelProblem(_ request: NFKTrainingRequest, _ message: String) -> NFKTrainingProblem {
        NFKTrainingProblem(key: "modelURL", code: NFKTrainingProblemMissingModel,
                           message: "The folder \(request.modelURL.lastPathComponent) is not the release. \(message)")
    }
}

/// TripoSG trained on an app's own objects.
///
/// @discussion An item is an object's picture under `NFKInputImage` and its mesh under `NFKOutputMesh`; scribble also reads
/// the object's prompt under `NFKInputPrompt`. The encoders take one item after another and are released before the
/// transformer loads.
struct NFKMLXTripoSGTrainingRunner: NFKMLXTrainingRunner {

    /// What turns an item into the tensors of a step.
    struct Reader {
        let pipeline: NFKMLXTripoSGPipeline
        let encoder: NFKMLXTripoSGSurfaceEncoder
    }

    let recipe: NFKTrainingRecipe
    private let variant: NFKMLXTripoSGVariant
    private let baseModel: String
    private let reader: @Sendable (URL, URL?) throws -> Reader
    private let network: @Sendable (URL, NFKMLXTripoSGTrainingSettings) throws -> NFKMLXTripoSGTransformer
    private let checksRelease: Bool

    /// The recipe of a published release.
    init(variant: NFKMLXTripoSGVariant) {
        self.init(variant: variant, checksRelease: true, reader: { directory, birefnet in
            let pipeline = try NFKMLXTripoSGPipeline(
                release: NFKMLXTripoSGRelease(directoryURL: directory), birefnetWeightsURL: birefnet,
                options: NFKMLXTripoSGLoadOptions(residency: .staged), budget: NFKMLXTripoSGFineTuning.unplannedBudget)
            // Each encoder loads at the first item that needs it and stays for the rest.
            pipeline.staging.setResident(true, releasing: [])
            return Reader(pipeline: pipeline, encoder: try NFKMLXTripoSGTraining.surfaceEncoder(directoryURL: directory))
        }, network: {
            try NFKMLXTripoSGTraining.network(directoryURL: $0, precision: $1.precision, quantizationBits: $1.baseBits)
        })
    }

    init(variant: NFKMLXTripoSGVariant, checksRelease: Bool, reader: @escaping @Sendable (URL, URL?) throws -> Reader,
         network: @escaping @Sendable (URL, NFKMLXTripoSGTrainingSettings) throws -> NFKMLXTripoSGTransformer) {
        let specification = NFKMLXTripoSGFactory.specification(variant), isScribble = variant == .scribble
        self.variant = variant
        self.reader = reader
        self.network = network
        self.checksRelease = checksRelease
        baseModel = specification.repo
        var inputs: [NFKModelPort] = [
            .input(NFKInputImage, required: true, title: isScribble ? "Scribble" : "Picture",
                   help: isScribble ? "A sketch of the object."
                       : "The object. A picture without transparency needs the background remover."),
        ]
        if isScribble {
            inputs.append(.input(NFKInputPrompt, required: true, title: "Prompt", help: "The object the scribble shows."))
        }
        recipe = NFKTrainingRecipe(
            identifier: "\(specification.name)/lora", modelIdentifier: specification.name,
            displayName: isScribble ? "TripoSG scribble LoRA" : "TripoSG LoRA",
            summary: "Teaches the generator your own objects, from pictures and their meshes.",
            level: NFKTrainingLevelLoRA, inputPorts: inputs,
            outputPorts: [.output(NFKOutputMesh, required: true, title: "Mesh",
                                  help: "The object's surface in glTF's frame (y up), inside a cube from -1 to 1.")],
            settings: NFKMLXTripoSGTrainingSettings.options() + (isScribble ? [] : [Self.backgroundRemover]),
            outputKind: NFKTrainingOutputKindAdapter, adapterBase: specification.repo, canExtendSteps: true, problem: nil)
    }

    private static var backgroundRemover: NFKModelOption {
        .option(NFKMLXTrainingSettingKey.backgroundRemover, kind: NFKModelOptionKindFileOrFolder, title: "Background remover",
                help: "BiRefNet's model.safetensors, which cuts out the object of a picture without transparency.")
    }

    /// Recorded for the image release on an M1 Max over 25 steps, rounded up.
    func memoryEstimate(for request: NFKTrainingRequest, settings: NFKMLXTrainingSettings) -> NFKTrainingMemoryEstimate {
        guard variant == .base, NFKMLXTripoSGTrainingSettings(settings).isHeldAsRecorded else { return .unknown() }
        return .recorded(8_120_000_000, sizes: NFKMLXTripoSGTrainingSettings.sizes(settings))
    }

    func problems(with request: NFKTrainingRequest, settings: NFKMLXTrainingSettings) -> [NFKTrainingProblem] {
        guard checksRelease, FileManager.default.fileExists(atPath: request.modelURL.path) else { return [] }
        do {
            guard try NFKMLXTripoSGRelease(directoryURL: request.modelURL).variant == variant else {
                return [NFKMLXTripoSGTrainingSettings.modelProblem(request, "It holds TripoSG's other release.")]
            }
            return []
        } catch {
            return [NFKMLXTripoSGTrainingSettings.modelProblem(request, error.localizedDescription)]
        }
    }

    func run(_ run: NFKMLXTrainingRun) throws {
        let own = NFKMLXTripoSGTrainingSettings(run.settings), seed = run.settings.seed
        let store = try encoded(run, own)
        // The encoders' buffers go back before the transformer loads.
        NFKMLXGPU.clearCache()
        let transformer = try run.load { try self.network(run.request.modelURL, own) }
        var order = NFKMLXTrainingOrder(count: store.count, batchSize: 1, seed: seed)
        try run.train(transformer, save: { [baseModel] in
            try NFKMLXTripoSGTraining.saveAdapters(of: $0, to: $1, baseModel: baseModel)
        }, body: { checkpoint, observer in
            try NFKMLXTripoSGTraining.fineTune(
                transformer,
                example: { step in
                    let item = try store.arrays(at: order.batch(at: step)[0])
                    guard let latent = item["latent"], let image = item["image"] else {
                        throw NFKMLXTrainingRun.error(.unusableItem, "An encoded item lost its arrays.")
                    }
                    return NFKMLXTripoSGTrainingExample(latent: latent, condition: .init(image: image, text: item["text"]))
                },
                trainable: own.trainable, learningRate: own.learningRate, weightDecay: own.weightDecay, steps: run.settings.steps,
                seed: seed, clipGradientNorm: own.gradientNorm, recomputesBlocksInBackward: own.recomputesBlocks,
                accumulationSteps: own.accumulationSteps, checkpoint: checkpoint, observer: observer)
        })
    }

    private static func hasUsableAlpha(_ rgba: [UInt8]) -> Bool {
        NFKTripoSGImagePreparation.hasValidAlpha(stride(from: 3, to: rgba.count, by: 4).map { rgba[$0] })
    }

    /// The items' latents and conditions. The networks that made them are released when this returns.
    private func encoded(_ run: NFKMLXTrainingRun, _ settings: NFKMLXTripoSGTrainingSettings) throws -> NFKMLXTrainingItemStore {
        let remover = run.settings.string(NFKMLXTrainingSettingKey.backgroundRemover)
        let removerURL = remover.isEmpty ? nil : URL(fileURLWithPath: remover)
        var loaded: Reader?
        return try run.prepareItems { item, index in
            guard let value = item.inputs[NFKInputImage], let mesh = item.outputs[NFKOutputMesh] as? NFKMesh else {
                throw NFKMLXTrainingRun.error(.unusableItem, "It needs a picture and a mesh.")
            }
            let reader = try loaded ?? self.reader(run.request.modelURL, removerURL)
            loaded = reader
            let picture = try NFKMLXImageBridge.rgbaBytes(from: value, colorSpace: CGColorSpaceCreateDeviceRGB())
            guard variant == .scribble || removerURL != nil || Self.hasUsableAlpha(picture.bytes) else {
                throw NFKMLXTrainingRun.error(.unusableItem, "Its picture has no transparency, and the run has no background remover.")
            }
            let prepared = try reader.pipeline.preparedImage(rgba: picture.bytes, width: picture.width, height: picture.height)
            var arrays = ["image": try reader.pipeline.imageCondition(pixels: NFKTripoSGImagePreparation.dinoPixels(
                rgb: prepared.pixels, width: prepared.width, height: prepared.height))]
            if variant == .scribble {
                guard let prompt = item.inputs[NFKInputPrompt] as? String else {
                    throw NFKMLXTrainingRun.error(.unusableItem, "Its prompt is not text.")
                }
                arrays["text"] = try reader.pipeline.textCondition(prompt: prompt)
            }
            let seed = run.settings.seed &+ UInt64(index)
            let surface = try NFKMLXTripoSGTraining.surface(of: mesh, count: settings.surfacePoints, seed: seed)
            arrays["latent"] = reader.encoder.latent(of: surface, draw: settings.latentDraw, seed: seed)
            return arrays
        }
    }
}
