//
//  NFKMLXMIDI3DTrainingRunner.swift
//  InferKitMLX
//
//  MIDI-3D's LoRA recipe under NFKMLXTrainingEngine. NFKMLXMIDI3DTraining.swift holds the recipe itself.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

/// MIDI-3D trained on an app's own scenes.
///
/// @discussion An item is a scene's picture under `NFKInputImage`, its segmentation under `NFKInputMask`, and its objects'
/// meshes under `NFKOutputMeshes`, in ascending order of their levels in the segmentation: what the backend reads and
/// writes. The encoders take one scene after another and are released before the transformer loads.
struct NFKMLXMIDI3DTrainingRunner: NFKMLXTrainingRunner {

    /// What turns a scene into the tensors of a step.
    struct Reader {
        let pipeline: NFKMLXMIDI3DPipeline
        let encoder: NFKMLXTripoSGSurfaceEncoder
    }

    let recipe: NFKTrainingRecipe
    private let reader: @Sendable (URL) throws -> Reader
    private let network: @Sendable (URL, NFKMLXTripoSGTrainingSettings) throws -> NFKMLXTripoSGTransformer
    private let checksRelease: Bool

    init() {
        self.init(checksRelease: true, reader: { directory in
            let pipeline = try NFKMLXMIDI3DPipeline(
                release: NFKMLXMIDI3DRelease(directoryURL: directory), options: NFKMLXTripoSGLoadOptions(residency: .staged),
                budget: NFKMLXTripoSGFineTuning.unplannedBudget)
            // Each encoder loads at the first scene and stays for the rest.
            pipeline.staging.setResident(true, releasing: [])
            return Reader(pipeline: pipeline, encoder: try NFKMLXMIDI3DTraining.surfaceEncoder(directoryURL: directory))
        }, network: {
            try NFKMLXMIDI3DTraining.network(directoryURL: $0, precision: $1.precision, quantizationBits: $1.baseBits)
        })
    }

    init(checksRelease: Bool, reader: @escaping @Sendable (URL) throws -> Reader,
         network: @escaping @Sendable (URL, NFKMLXTripoSGTrainingSettings) throws -> NFKMLXTripoSGTransformer) {
        self.reader = reader
        self.network = network
        self.checksRelease = checksRelease
        recipe = NFKTrainingRecipe(
            identifier: "\(NFKMLXMIDI3DFactory.modelName)/lora", modelIdentifier: NFKMLXMIDI3DFactory.modelName,
            displayName: "MIDI-3D LoRA",
            summary: "Teaches the generator your own scenes, from pictures, their segmentations, and their objects' meshes.",
            level: NFKTrainingLevelLoRA,
            inputPorts: [.input(NFKInputImage, required: true, title: "Picture", help: "The scene."),
                         .input(NFKInputMask, required: true, title: "Segmentation",
                                help: "An image of the picture's size. Every distinct nonzero gray level is one object.")],
            outputPorts: [.output(NFKOutputMeshes, required: true, title: "Objects",
                                  help: "One mesh for each object, in ascending order of the levels, in the scene's frame "
                                      + "(glTF's, y up).")],
            settings: NFKMLXTripoSGTrainingSettings.options() + [Self.objectsPerStep],
            outputKind: NFKTrainingOutputKindAdapter, adapterBase: NFKMLXMIDI3DFactory.repo, canExtendSteps: true, problem: nil)
    }

    private static var objectsPerStep: NFKModelOption {
        .option(NFKMLXTrainingSettingKey.objectsPerStep, kind: NFKModelOptionKindInteger, title: "Objects per step",
                help: "Pads or cuts each scene to this many objects. 0 trains on each scene as it is.", defaultValue: 0,
                minimum: 0, step: 1)
    }

    /// Recorded on an M1 Max over 25 steps of two and of four objects, rounded up. A step's memory grows with its objects,
    /// and a run that takes each scene as it is has as many as its largest scene.
    func memoryEstimate(for request: NFKTrainingRequest, settings: NFKMLXTrainingSettings) -> NFKTrainingMemoryEstimate {
        guard NFKMLXTripoSGTrainingSettings(settings).isHeldAsRecorded else { return .unknown() }
        let objects = settings.integer(NFKMLXTrainingSettingKey.objectsPerStep)
        let sizes = NFKMLXTripoSGTrainingSettings.sizes(settings)
        return objects <= 2 ? .recorded(10_720_000_000, sizes: sizes + [(objects, 2)])
            : .recorded(12_590_000_000, sizes: sizes + [(objects, 4)])
    }

    func problems(with request: NFKTrainingRequest, settings: NFKMLXTrainingSettings) -> [NFKTrainingProblem] {
        guard checksRelease, FileManager.default.fileExists(atPath: request.modelURL.path) else { return [] }
        do {
            _ = try NFKMLXMIDI3DRelease(directoryURL: request.modelURL)
            return []
        } catch {
            return [NFKMLXTripoSGTrainingSettings.modelProblem(request, error.localizedDescription)]
        }
    }

    func run(_ run: NFKMLXTrainingRun) throws {
        let own = NFKMLXTripoSGTrainingSettings(run.settings), seed = run.settings.seed
        let objects = run.settings.integer(NFKMLXTrainingSettingKey.objectsPerStep)
        let store = try encoded(run, own)
        // The encoders' buffers go back before the transformer loads.
        NFKMLXGPU.clearCache()
        let transformer = try run.load { try self.network(run.request.modelURL, own) }
        var order = NFKMLXTrainingOrder(count: store.count, batchSize: 1, seed: seed)
        try run.train(transformer, save: {
            try NFKMLXTripoSGTraining.saveAdapters(of: $0, to: $1, baseModel: NFKMLXMIDI3DFactory.repo)
        }, body: { checkpoint, observer in
            try NFKMLXMIDI3DTraining.fineTune(
                transformer,
                scene: { step in
                    let item = try store.arrays(at: order.batch(at: step)[0])
                    guard let latents = item["latents"], let embedding = item["embedding"], let tokens = item["tokens"] else {
                        throw NFKMLXTrainingRun.error(.unusableItem, "An encoded item lost its arrays.")
                    }
                    return NFKMLXMIDI3DTrainingScene(latents: latents, condition: .init(embedding: embedding, tokens: tokens))
                },
                trainable: own.trainable, instancesPerStep: objects > 0 ? objects : nil, learningRate: own.learningRate,
                weightDecay: own.weightDecay, steps: run.settings.steps, seed: seed, clipGradientNorm: own.gradientNorm,
                recomputesBlocksInBackward: own.recomputesBlocks, accumulationSteps: own.accumulationSteps, checkpoint: checkpoint,
                observer: observer)
        })
    }

    /// The scenes' latents and conditions. The networks that made them are released when this returns.
    private func encoded(_ run: NFKMLXTrainingRun, _ settings: NFKMLXTripoSGTrainingSettings) throws -> NFKMLXTrainingItemStore {
        var loaded: Reader?
        var meshIndex = 0
        return try run.prepareItems { item, _ in
            guard let value = item.inputs[NFKInputImage], let mask = item.inputs[NFKInputMask],
                  let meshes = item.outputs[NFKOutputMeshes] as? [NFKMesh] else {
                throw NFKMLXTrainingRun.error(.unusableItem, "It needs a picture, its segmentation, and an array of meshes.")
            }
            let picture = try NFKMLXImageBridge.rgbBytes(from: value, colorSpace: CGColorSpaceCreateDeviceRGB())
            let labels = try NFKMLXMIDI3DFactory.labels(from: mask)
            guard labels.width == picture.width, labels.height == picture.height else {
                throw NFKMLXTrainingRun.error(.unusableItem, "Its segmentation is \(labels.width) × \(labels.height) and its "
                                              + "picture \(picture.width) × \(picture.height).")
            }
            let levels = Set(labels.bytes).subtracting([0]).count
            guard levels > 0, levels == meshes.count else {
                throw NFKMLXTrainingRun.error(.unusableItem, "Its segmentation marks \(levels) objects, and it has "
                                              + "\(meshes.count) meshes.")
            }
            let reader = try loaded ?? self.reader(run.request.modelURL)
            loaded = reader
            let conditions = try reader.pipeline.conditions([(rgb: picture.bytes, labels: labels.bytes, width: picture.width,
                                                              height: picture.height)])
            let latents = try meshes.map { mesh -> MLXArray in
                let seed = run.settings.seed &+ UInt64(meshIndex)
                meshIndex += 1
                let surface = try NFKMLXTripoSGTraining.surface(of: mesh, count: settings.surfacePoints, seed: seed)
                let latent = reader.encoder.latent(of: surface, draw: settings.latentDraw, seed: seed)
                eval(latent)
                return latent
            }
            return ["latents": concatenated(latents, axis: 0), "embedding": conditions[0].embedding, "tokens": conditions[0].tokens]
        }
    }
}
