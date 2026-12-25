//
//  NFKMLXMIDI3D.swift
//  InferKitMLX
//
//  MIDI-3D (VAST-AI, Apache-2.0 weights): one photograph and its segmentation to a scene of meshes. Each
//  object is a sample of TripoSG's flow transformer, conditioned on CLIP's embedding of the object and on a
//  seven-channel DINOv2 reading of the object, the whole scene, and the object's mask; five of its blocks
//  let every object attend to all the scene's objects, which places them in one frame. This file holds the
//  release reader, the CLIP image encoder, the image preparation, and the surface extraction.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXNN

// MARK: - Release

/// A MIDI-3D release directory's `model_index.json` and component configurations, checked against what
/// the port reads. A field the port does not know is refused.
struct NFKMLXMIDI3DRelease {
    let directoryURL: URL
    let configuration: NFKMLXTripoSGConfiguration
    let dinov2: NFKMLXDinov2Configuration
    let imageEncoder: NFKMLXMIDI3DImageEncoderConfiguration
    let sampling: NFKMLXTripoSGSampling

    /// The blocks whose self-attention spans the scene, as the release's inference script and training
    /// configuration set them: the transformer's own configuration does not state them.
    static let multiInstanceBlocks = [8, 9, 10, 11, 12]

    static let components: [String: String] = [
        "feature_extractor_1": "CLIPImageProcessor", "feature_extractor_2": "BitImageProcessor",
        "image_encoder_1": "CLIPVisionModelWithProjection", "image_encoder_2": "Dinov2Model",
        "scheduler": "RectifiedFlowScheduler", "transformer": "TripoSGDiTModel", "vae": "TripoSGVAEModel",
    ]

    init(directoryURL: URL) throws {
        self.directoryURL = directoryURL
        let index = try NFKMLXTripoSGRelease.json(directoryURL.appendingPathComponent("model_index.json"))
        guard index["_class_name"] as? String == "MIDIPipeline" else {
            throw NFKMLXError.unsupportedConfiguration("model_index.json does not name a MIDIPipeline")
        }
        try NFKMLXTripoSGRelease.refuseUnknown(index, known: NFKMLXTripoSGRelease.bookkeeping.union(Self.components.keys),
                                               file: "model_index.json")
        for (component, className) in Self.components {
            guard let entry = index[component] as? [Any], entry.count == 2, entry[1] as? String == className else {
                throw NFKMLXError.unsupportedConfiguration("model_index.json does not name \(component) as \(className)")
            }
        }

        var configuration = NFKMLXTripoSGConfiguration.base
        let transformer = try NFKMLXTripoSGRelease.json(directoryURL.appendingPathComponent("transformer/config.json"))
        try NFKMLXTripoSGRelease.refuseUnknown(transformer, known: NFKMLXTripoSGRelease.bookkeeping.union([
            "in_channels", "num_attention_heads", "width", "num_layers", "cross_attention_dim", "cross_attention_2_dim",
        ]), file: "transformer/config.json")
        configuration.width = transformer["width"] as? Int ?? 2048
        configuration.heads = transformer["num_attention_heads"] as? Int ?? 16
        configuration.layers = transformer["num_layers"] as? Int ?? 21
        configuration.latentChannels = transformer["in_channels"] as? Int ?? 64
        configuration.conditionWidth = transformer["cross_attention_dim"] as? Int ?? 768
        configuration.secondConditionWidth = transformer["cross_attention_2_dim"] as? Int ?? 1024
        // The release's pipeline draws `transformer.config.width` latent tokens.
        configuration.tokens = configuration.width
        configuration.multiInstanceBlocks = Self.multiInstanceBlocks.filter { $0 < configuration.layers }
        guard configuration.width % configuration.heads == 0 else {
            throw NFKMLXError.unsupportedConfiguration("transformer/config.json states a width its heads do not divide")
        }

        let vae = try NFKMLXTripoSGRelease.json(directoryURL.appendingPathComponent("vae/config.json"))
        try NFKMLXTripoSGRelease.refuseUnknown(vae, known: NFKMLXTripoSGRelease.bookkeeping.union([
            "embed_frequency", "embed_include_pi", "embedding_type", "in_channels", "latent_channels", "num_attention_heads",
            "num_layers_decoder", "num_layers_encoder", "width_decoder", "width_encoder",
        ]), file: "vae/config.json")
        guard vae["_class_name"] as? String == "TripoSGVAEModel", vae["embedding_type"] as? String ?? "frequency" == "frequency",
              !(vae["embed_include_pi"] as? Bool ?? false), vae["in_channels"] as? Int ?? 3 == 3,
              vae["latent_channels"] as? Int ?? 64 == configuration.latentChannels else {
            throw NFKMLXError.unsupportedConfiguration(
                "vae/config.json is not a TripoSG autoencoder with a frequency embedding without π over 3 coordinates into the transformer's latent channels")
        }
        configuration.frequencies = vae["embed_frequency"] as? Int ?? 8
        configuration.autoencoderHeads = vae["num_attention_heads"] as? Int ?? 8
        configuration.encoderWidth = vae["width_encoder"] as? Int ?? 512
        configuration.decoderWidth = vae["width_decoder"] as? Int ?? 1024
        configuration.encoderLayers = vae["num_layers_encoder"] as? Int ?? 8
        configuration.decoderLayers = vae["num_layers_decoder"] as? Int ?? 16

        let scheduler = try NFKMLXTripoSGRelease.json(directoryURL.appendingPathComponent("scheduler/scheduler_config.json"))
        try NFKMLXTripoSGRelease.refuseUnknown(scheduler, known: NFKMLXTripoSGRelease.bookkeeping.union([
            "num_train_timesteps", "shift", "use_dynamic_shifting",
        ]), file: "scheduler/scheduler_config.json")
        guard scheduler["_class_name"] as? String == "RectifiedFlowScheduler", !(scheduler["use_dynamic_shifting"] as? Bool ?? false) else {
            throw NFKMLXError.unsupportedConfiguration("scheduler/scheduler_config.json is not a RectifiedFlowScheduler at a static shift")
        }
        var sampling = NFKMLXTripoSGSampling.base
        sampling.shift = (scheduler["shift"] as? NSNumber)?.doubleValue ?? 1
        sampling.trainTimesteps = scheduler["num_train_timesteps"] as? Int ?? 1000
        self.sampling = sampling

        try NFKMIDI3DPreparation.clipProcessor.verify(directoryURL.appendingPathComponent("feature_extractor_1/preprocessor_config.json"))
        try NFKMIDI3DPreparation.dinoProcessor.verify(directoryURL.appendingPathComponent("feature_extractor_2/preprocessor_config.json"))
        let dinov2 = try NFKMLXDinov2Configuration(fromHuggingFace: directoryURL.appendingPathComponent("image_encoder_2/config.json"))
        guard dinov2.registerTokens == 0, dinov2.channels == NFKMIDI3DPreparation.dinoChannels,
              dinov2.width == configuration.secondConditionWidth else {
            throw NFKMLXError.unsupportedConfiguration(
                "image_encoder_2 is not a DINOv2 without registers over the object, the scene, and the mask at the transformer's second condition width")
        }
        self.dinov2 = dinov2
        let imageEncoder = try NFKMLXMIDI3DImageEncoderConfiguration(fromHuggingFace: directoryURL.appendingPathComponent("image_encoder_1/config.json"))
        guard imageEncoder.projectionWidth == configuration.conditionWidth else {
            throw NFKMLXError.unsupportedConfiguration("image_encoder_1 projects to a width the transformer's first condition does not read")
        }
        self.imageEncoder = imageEncoder
        self.configuration = configuration
    }

    /// A component's directory.
    func component(_ name: String) -> URL { directoryURL.appendingPathComponent(name) }
}

// MARK: - CLIP image encoder

/// The geometry of transformers' `CLIPVisionModelWithProjection`. Introduced in InferKit 0.4.0.
public struct NFKMLXMIDI3DImageEncoderConfiguration: Sendable {
    public var tower: NFKMLXWanAnimateImageEncoderConfiguration
    /// The width of the projected image embedding.
    public var projectionWidth: Int

    /// CLIP ViT-L/14 at 224 pixels with `quick_gelu`, projected to 768: the encoder MIDI-3D ships.
    public init(tower: NFKMLXWanAnimateImageEncoderConfiguration = NFKMLXWanAnimateImageEncoderConfiguration(
                    hiddenSize: 1024, layers: 24, heads: 16, intermediateSize: 4096, imageSize: 224, patchSize: 14,
                    layerNormEps: 1e-5, quickGELU: true),
                projectionWidth: Int = 768) {
        self.tower = tower
        self.projectionWidth = projectionWidth
    }

    /// The geometry a `CLIPVisionModelWithProjection` `config.json` states.
    public init(fromHuggingFace url: URL) throws {
        let json = try NFKMLXTripoSGRelease.json(url)
        guard json["model_type"] as? String ?? "clip_vision_model" == "clip_vision_model", json["num_channels"] as? Int ?? 3 == 3 else {
            throw NFKMLXError.unsupportedConfiguration("\(url.lastPathComponent) is not a three-channel CLIP vision model")
        }
        tower = try NFKMLXWanAnimateImageEncoderConfiguration.configuration(fromHuggingFace: url)
        projectionWidth = json["projection_dim"] as? Int ?? 768
    }
}

/// transformers' `CLIPVisionModelWithProjection`: the vision tower and its projection, which `image_embeds`
/// reads from the class token after the final norm. Introduced in InferKit 0.4.0.
public final class NFKMLXMIDI3DImageEncoder: Module {
    @ModuleInfo(key: "vision_model") var visionModel: NFKWanAnimateVisionTransformer
    @ModuleInfo(key: "visual_projection") var visualProjection: Linear

    public let configuration: NFKMLXMIDI3DImageEncoderConfiguration

    public init(_ configuration: NFKMLXMIDI3DImageEncoderConfiguration) {
        self.configuration = configuration
        _visionModel.wrappedValue = NFKWanAnimateVisionTransformer(configuration.tower)
        _visualProjection.wrappedValue = NFKTrainingLinear(configuration.tower.hiddenSize, configuration.projectionWidth, bias: false)
    }

    /// `image_embeds` `[B, projectionWidth]` of normalized pixels `[B, 224, 224, 3]`, which take the tower's
    /// parameter type first.
    public func callAsFunction(_ pixels: MLXArray) -> MLXArray {
        forward(pixels, observe: nil)
    }

    /// The embedding, reporting the tower's seams: `embeddings` (before the pre-norm) and `layer<i>`.
    func forward(_ pixels: MLXArray, observe: ((String, MLXArray) -> Void)?) -> MLXArray {
        let tower = visionModel
        let patches = tower.embeddings.patchEmbedding(pixels.asType(NFKReferenceRounding.parameterType(of: tower.embeddings.patchEmbedding)))
        let batch = patches.dim(0), width = patches.dim(3)
        var x = patches.reshaped([batch, -1, width])
        let cls = broadcast(tower.embeddings.classEmbedding.reshaped([1, 1, width]).asType(x.dtype), to: [batch, 1, width])
        x = concatenated([cls, x], axis: 1)
        x = x + tower.embeddings.positionEmbedding.weight[0 ..< x.dim(1)]
        observe?("embeddings", x)
        x = tower.preNorm(x)
        for (index, layer) in tower.encoder.layers.enumerated() {
            x = layer(x)
            observe?("layer\(index)", x)
        }
        return visualProjection(tower.postNorm(x[0..., 0]))
    }

    /// Loads an `image_encoder_1/` directory: the patch convolution moves to MLX's channels-last layout and
    /// every other tensor loads as stored, then converts to `dtype`. Weights
    /// ``NFKMLXWeights/save(_:extraArrays:to:)`` wrote load as stored throughout.
    static func load(directory: URL, configuration: NFKMLXMIDI3DImageEncoderConfiguration, dtype: DType) throws -> NFKMLXMIDI3DImageEncoder {
        let encoder = NFKMLXMIDI3DImageEncoder(configuration)
        let transposes = try NFKMLXReleaseWeights.needsConvTranspose(inDirectory: directory)
        let arrays = try NFKMLXReleaseWeights.materializedArrays(
            inDirectory: directory, precision: dtype == .float32 ? .float32 : .checkpoint,
            transform: { key, value in
                let laid = transposes && value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value
                return (key, dtype == .float32 || !laid.dtype.isFloatingPoint ? laid : laid.asType(dtype))
            })
        try NFKMLXWeights.apply(arrays, to: encoder, verifyShapes: true)
        return encoder
    }
}

// MARK: - Preparation

/// One object of a scene as the release prepares it: its pixels on white, and its mask.
struct NFKMIDI3DObject {
    /// The label the segmentation gives the object.
    let label: UInt8
    /// RGB8, the scene's size: the object's pixels, white elsewhere.
    let rgb: [UInt8]
    /// One byte a pixel, 255 on the object.
    let mask: [UInt8]
}

/// A transformers image processor the port reproduces: Pillow's bicubic to a shortest edge, a center crop,
/// `Float(Double(v) · (1 / 255))`, and `(x − mean) / std` in float32.
struct NFKMIDI3DProcessor {
    let shortestEdge: Int
    let crop: Int
    let mean: [Float]
    let deviation: [Float]
    let type: String

    /// The processor's resize target `(width, height)`: the shortest edge at `shortestEdge`, the long edge
    /// `Int(shortestEdge · long / short)`.
    func resizedSize(width: Int, height: Int) -> (width: Int, height: Int) {
        let short = min(width, height), long = max(width, height)
        let scaledLong = Int(Double(shortestEdge * long) / Double(short))
        return width <= height ? (shortestEdge, scaledLong) : (scaledLong, shortestEdge)
    }

    /// The pixel values `crop × crop × 3`, interleaved, of an RGB8 image.
    func pixelValues(rgb: [UInt8], width: Int, height: Int) -> [Float] {
        let size = resizedSize(width: width, height: height)
        let resized = NFKMLXPillowLanczos.resize(rgb, width: width, height: height, outWidth: size.width, outHeight: size.height,
                                                 filter: .bicubic)
        let top = (size.height - crop) / 2, left = (size.width - crop) / 2
        var values = [Float](repeating: 0, count: crop * crop * 3)
        for y in 0 ..< crop {
            for x in 0 ..< crop {
                for channel in 0 ..< 3 {
                    let byte = resized[((y + top) * size.width + x + left) * 3 + channel]
                    let rescaled = Float(Double(byte) * (1.0 / 255.0))
                    values[(y * crop + x) * 3 + channel] = (rescaled - mean[channel]) / deviation[channel]
                }
            }
        }
        return values
    }

    /// Refuses a `preprocessor_config.json` that sets anything else.
    func verify(_ url: URL) throws {
        let json = try NFKMLXTripoSGRelease.json(url)
        let size = json["size"] as? [String: Any], cropSize = json["crop_size"] as? [String: Any]
        let mean = (json["image_mean"] as? [NSNumber])?.map(\.floatValue), deviation = (json["image_std"] as? [NSNumber])?.map(\.floatValue)
        guard size?.keys.sorted() == ["shortest_edge"], size?["shortest_edge"] as? Int == shortestEdge,
              cropSize?["height"] as? Int == crop, cropSize?["width"] as? Int == crop, json["resample"] as? Int == 3,
              json["do_resize"] as? Bool ?? true, json["do_center_crop"] as? Bool ?? true, json["do_rescale"] as? Bool ?? true,
              json["do_normalize"] as? Bool ?? true, json["do_convert_rgb"] as? Bool ?? true,
              abs(((json["rescale_factor"] as? NSNumber)?.doubleValue ?? 0) - 1.0 / 255) < 1e-12,
              mean == self.mean, deviation == self.deviation, json["image_processor_type"] as? String ?? type == type else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(url.deletingLastPathComponent().lastPathComponent) is not the \(shortestEdge)-shortest-edge bicubic, \(crop)-crop \(type) the port reproduces")
        }
    }
}

/// The release's preparation of a photograph and its segmentation (`scripts/inference_midi.py` and the
/// pipeline's encoders).
enum NFKMIDI3DPreparation {
    static let clipProcessor = NFKMIDI3DProcessor(shortestEdge: 224, crop: 224, mean: [0.48145466, 0.4578275, 0.40821073],
                                                  deviation: [0.26862954, 0.26130258, 0.27577711], type: "CLIPImageProcessor")
    static let dinoProcessor = NFKMIDI3DProcessor(shortestEdge: 512, crop: 512, mean: [0.485, 0.456, 0.406],
                                                  deviation: [0.229, 0.224, 0.225], type: "BitImageProcessor")
    /// DINOv2's input: the object's three channels, the scene's three, then the mask.
    static let dinoChannels = 7

    /// The objects of a segmentation, one a nonzero label in ascending order: each object's pixels on white
    /// and its 0/255 mask (`split_rgb_mask`).
    static func objects(rgb: [UInt8], labels: [UInt8], width: Int, height: Int) -> [NFKMIDI3DObject] {
        let present = Set(labels).subtracting([0]).sorted()
        return present.map { label in
            var pixels = [UInt8](repeating: 255, count: width * height * 3)
            var mask = [UInt8](repeating: 0, count: width * height)
            for index in 0 ..< width * height where labels[index] == label {
                mask[index] = 255
                pixels[index * 3] = rgb[index * 3]
                pixels[index * 3 + 1] = rgb[index * 3 + 1]
                pixels[index * 3 + 2] = rgb[index * 3 + 2]
            }
            return NFKMIDI3DObject(label: label, rgb: pixels, mask: mask)
        }
    }

    /// The script's `--do-image-padding`: where the segmented objects reach within a fifth of the image's
    /// border, the image grows to 5/4 of their extent about its center on white (labels 0), then pads to a
    /// square at its bottom and right.
    static func padded(rgb: [UInt8], labels: [UInt8], width: Int, height: Int)
        -> (rgb: [UInt8], labels: [UInt8], width: Int, height: Int) {
        var rows = [Int](), columns = [Int]()
        for y in 0 ..< height {
            for x in 0 ..< width where labels[y * width + x] > 0 {
                rows.append(y)
                columns.append(x)
            }
        }
        guard let minRow = rows.min(), let maxRow = rows.max(), let minColumn = columns.min(), let maxColumn = columns.max() else {
            return (rgb, labels, width, height)
        }
        // The script measures rows against half the width and columns against half the height.
        let extent = max(max(abs(maxRow - width / 2), abs(minRow - width / 2)) * 2,
                         max(abs(maxColumn - height / 2), abs(minColumn - height / 2)) * 2)
        var newWidth = width, newHeight = height
        if Double(extent) > Double(width) * 0.8 {
            newWidth = Int(Double(extent) / 4 * 5)
        }
        if Double(extent) > Double(height) * 0.8 {
            newHeight = Int(Double(extent) / 4 * 5)
        }
        let xOffset = Self.floorDivide(newWidth - width, 2), yOffset = Self.floorDivide(newHeight - height, 2)
        let side = max(newWidth, newHeight)
        var outRGB = [UInt8](repeating: 255, count: side * side * 3)
        var outLabels = [UInt8](repeating: 0, count: side * side)
        for y in 0 ..< height {
            let ty = y + yOffset
            guard ty >= 0, ty < newHeight else { continue }
            for x in 0 ..< width {
                let tx = x + xOffset
                guard tx >= 0, tx < newWidth else { continue }
                outLabels[ty * side + tx] = labels[y * width + x]
                for channel in 0 ..< 3 {
                    outRGB[(ty * side + tx) * 3 + channel] = rgb[(y * width + x) * 3 + channel]
                }
            }
        }
        return (outRGB, outLabels, side, side)
    }

    /// Python's floor division.
    static func floorDivide(_ a: Int, _ b: Int) -> Int {
        let quotient = a / b
        return (a % b != 0 && (a < 0) != (b < 0)) ? quotient - 1 : quotient
    }

    /// The mask's channel of DINOv2's input: the 0/255 mask as `v / 255` in float32, resized to
    /// `side × side` by torch's nearest interpolation (source `floor(destination · scale)` with
    /// `scale = Float(input / output)`), with no crop.
    static func maskChannel(_ mask: [UInt8], width: Int, height: Int, side: Int) -> [Float] {
        let scaleY = Float(height) / Float(side), scaleX = Float(width) / Float(side)
        let rowsFrom = (0 ..< side).map { min(Int((Float($0) * scaleY).rounded(.down)), height - 1) }
        let columnsFrom = (0 ..< side).map { min(Int((Float($0) * scaleX).rounded(.down)), width - 1) }
        var values = [Float](repeating: 0, count: side * side)
        for y in 0 ..< side {
            for x in 0 ..< side {
                values[y * side + x] = Float(Double(mask[rowsFrom[y] * width + columnsFrom[x]]) / 255.0)
            }
        }
        return values
    }

    /// CLIP's pixels `[1, 224, 224, 3]` of an object.
    static func clipPixels(_ object: NFKMIDI3DObject, width: Int, height: Int) -> MLXArray {
        let crop = clipProcessor.crop
        return MLXArray(clipProcessor.pixelValues(rgb: object.rgb, width: width, height: height)).reshaped([1, crop, crop, 3])
    }

    /// DINOv2's pixels `[1, 512, 512, 7]` of an object in its scene: the object, the scene, the mask.
    static func dinoPixels(_ object: NFKMIDI3DObject, scene: [UInt8], width: Int, height: Int) -> MLXArray {
        let side = dinoProcessor.crop
        let objectValues = MLXArray(dinoProcessor.pixelValues(rgb: object.rgb, width: width, height: height)).reshaped([1, side, side, 3])
        let sceneValues = MLXArray(dinoProcessor.pixelValues(rgb: scene, width: width, height: height)).reshaped([1, side, side, 3])
        let mask = MLXArray(maskChannel(object.mask, width: width, height: height, side: side)).reshaped([1, side, side, 1])
        return concatenated([objectValues, sceneValues, mask], axis: -1)
    }
}

// MARK: - Surface

/// The release's progressive extraction of one object's surface (`decode_latents` with
/// `decode_progressive`, then `inference_midi.py`):
/// - The field is read on numpy's float32 `linspace` grid of 2^depth + 1 points a side over ±1.005 (computed
///   in double, then rounded), x-major.
/// - The points where the decoder's output is at most 0 bound the object; the box grows by 0.05 in float32,
///   and the field is read again on a float32 `linspace` grid over that box (each axis's step
///   `Float(Float(high − low) / 2^depth)`, point i at `Float(Float(i · step) + low)`, the last at `high`). An
///   object with no occupied point reads the box the object before it read, the first box for the first
///   object, as the release's loop variable carries it.
/// - A 3 × 3 × 3 mean with zero padding smooths the field (the release's "gaussian" at σ = 1).
/// - scikit-image's Lewiner marching cubes at level 0 with its default `descent` gives counter-clockwise
///   triangles seen from outside. Vertex v lands at `Float(Double(v) / (2^depth + 1) · Double(size) + Double(min))`:
///   the release divides by the point count.
/// - trimesh's processing of the new mesh merges its duplicate vertices.
enum NFKMIDI3DSurface {
    static let defaultOctreeDepth = 8
    static let firstBound = 1.005
    static let padding: Float = 0.05
    /// The release's points per decoder call.
    static let chunk = 50_000

    /// numpy's `linspace(low, high, count)` in double, rounded to float32.
    static func doubleAxis(from low: Double, to high: Double, count: Int) -> [Float] {
        let step = (high - low) / Double(count - 1)
        return (0 ..< count).map { $0 == count - 1 ? Float(high) : Float(Double($0) * step + low) }
    }

    /// numpy's `linspace(low, high, count, dtype=float32)` of float32 bounds, in float32.
    static func floatAxis(from low: Float, to high: Float, count: Int) -> [Float] {
        let step = (high - low) / Float(count - 1)
        return (0 ..< count).map { $0 == count - 1 ? high : Float($0) * step + low }
    }

    /// The bounds of one read: per axis the low and high the axes span, and whether they are float32.
    struct Box {
        var low: SIMD3<Double>
        var high: SIMD3<Double>
        var isFloat: Bool

        func axes(count: Int) -> [[Float]] {
            (0 ..< 3).map { axis in
                isFloat ? floatAxis(from: Float(low[axis]), to: Float(high[axis]), count: count)
                    : doubleAxis(from: low[axis], to: high[axis], count: count)
            }
        }

        /// `bbox_max − bbox_min` as the release holds it: float32 for a float32 box.
        var size: SIMD3<Double> {
            isFloat ? SIMD3<Double>((0 ..< 3).map { Double(Float(high[$0]) - Float(low[$0])) }) : high - low
        }
    }

    /// The decoder's output on a grid, x-major, read through `query` in chunks of `chunk` points.
    static func readField(axes: [[Float]], query: (MLXArray) throws -> MLXArray) throws -> [Float] {
        let side = axes[0].count
        let total = side * side * side
        var field = [Float]()
        field.reserveCapacity(total)
        var start = 0
        while start < total {
            let end = min(start + chunk, total)
            var points = [Float]()
            points.reserveCapacity((end - start) * 3)
            for index in start ..< end {
                let x = index / (side * side), y = (index / side) % side, z = index % side
                points += [axes[0][x], axes[1][y], axes[2][z]]
            }
            let values = try query(MLXArray(points).reshaped([end - start, 3])).asType(.float32).reshaped([-1])
            field += values.asArray(Float.self)
            start = end
        }
        return field
    }

    /// The box the occupied points of a field span, grown by `padding` in float32; nil where no point is
    /// occupied.
    static func occupiedBox(field: [Float], axes: [[Float]]) -> Box? {
        let side = axes[0].count
        var low = SIMD3<Float>(repeating: .infinity), high = SIMD3<Float>(repeating: -.infinity)
        for index in field.indices where field[index] <= 0 {
            let point = SIMD3(axes[0][index / (side * side)], axes[1][(index / side) % side], axes[2][index % side])
            low = pointwiseMin(low, point)
            high = pointwiseMax(high, point)
        }
        guard low.x.isFinite else { return nil }
        let grownLow = low - SIMD3(repeating: padding), grownHigh = high + SIMD3(repeating: padding)
        return Box(low: SIMD3<Double>((0 ..< 3).map { Double(grownLow[$0]) }), high: SIMD3<Double>((0 ..< 3).map { Double(grownHigh[$0]) }),
                   isFloat: true)
    }

    /// The 3 × 3 × 3 mean of an x-major cube of `side` points a side, zero beyond its faces: the 27 products
    /// with `Float(1 / 27)` summed in kernel order (dx, then dy, then dz).
    static func smoothed(_ field: [Float], side: Int) -> [Float] {
        let weight = Float(1.0 / 27.0)
        var out = [Float](repeating: 0, count: field.count)
        for x in 0 ..< side {
            for y in 0 ..< side {
                for z in 0 ..< side {
                    var sum: Float = 0
                    for dx in -1 ... 1 {
                        let px = x + dx
                        guard px >= 0, px < side else { continue }
                        for dy in -1 ... 1 {
                            let py = y + dy
                            guard py >= 0, py < side else { continue }
                            for dz in -1 ... 1 {
                                let pz = z + dz
                                guard pz >= 0, pz < side else { continue }
                                sum += weight * field[(px * side + py) * side + pz]
                            }
                        }
                    }
                    out[(x * side + y) * side + z] = sum
                }
            }
        }
        return out
    }

    /// The surface of an x-major smoothed field cube over `box`: cleaned positions and counter-clockwise
    /// triangles.
    static func surface(smoothed field: [Float], side: Int, box: Box) -> (positions: [Float], triangles: [UInt32]) {
        let surface = NFKHi3DGenMarchingCubes.surface(resolution: side - 1, winding: .descent) { x, values in
            for y in 0 ..< side {
                for z in 0 ..< side {
                    values[y * side + z] = field[(x * side + y) * side + z]
                }
            }
        }
        let size = box.size
        let positions = surface.vertices.indices.map { i -> Float in
            let axis = i % 3
            return Float(Double(surface.vertices[i]) / Double(side) * size[axis] + box.low[axis])
        }
        return NFKTripoSGMeshCleanup.processed(positions: positions, triangles: surface.triangles)
    }

    /// The box every object's first read spans.
    static let firstBox = Box(low: SIMD3(repeating: -firstBound), high: SIMD3(repeating: firstBound), isFloat: false)

    /// The release's mesh of one object's field, `query` mapping `[N, 3]` float32 points to N logits
    /// (negative inside, as the release's autoencoder returns them), and the box its second read spanned.
    /// `previous` is the box the object before it read, which an object with no occupied point reads again.
    static func extract(octreeDepth: Int = defaultOctreeDepth, previous: Box? = nil,
                        query: (MLXArray) throws -> MLXArray) throws -> (mesh: NFKMesh, box: Box) {
        guard (2 ... 9).contains(octreeDepth) else {
            throw NFKMLXError.unsupportedConfiguration("MIDI-3D's octree depth must lie in 2...9, not \(octreeDepth)")
        }
        let side = (1 << octreeDepth) + 1
        let axes = firstBox.axes(count: side)
        let coarse = try readField(axes: axes, query: query)
        let box = occupiedBox(field: coarse, axes: axes) ?? previous ?? firstBox
        let field = try readField(axes: box.axes(count: side), query: query)
        let surface = surface(smoothed: smoothed(field, side: side), side: side, box: box)
        return (try NFKTripoSGSurface.mesh(positions: surface.positions, triangles: surface.triangles), box)
    }

    /// One mesh of every object's mesh in order, each object's triangles renumbered past the vertices before it.
    static func merged(_ meshes: [NFKMesh]) throws -> NFKMesh {
        var positions = [Float](), triangles = [UInt32]()
        for mesh in meshes {
            let offset = UInt32(positions.count / 3)
            positions += mesh.positions.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            triangles += mesh.indices.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }.map { $0 + offset }
        }
        return try NFKTripoSGSurface.mesh(positions: positions, triangles: triangles)
    }
}
