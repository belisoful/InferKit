//
//  NFKMLXRFDetrTraining.swift
//  InferKitMLX
//
//  The objective and the recipe of an RF-DETR fine-tune: the `rfdetr` package's `SetCriterion`,
//  `HungarianMatcher`, and parameter groups (commit 42e92b9), for the detector and the segmentation
//  releases.
//
//  Training runs every query group the release carries, thirteen beside the one inference reads. Each
//  group selects its own proposals, attends among its own queries, and is matched to the whole ground
//  truth on its own. The loss sums an IoU-aware classification term, an L1 box term, and a `1 − GIoU`
//  term over the final decoder layer, every earlier layer, and the first stage's proposals, and divides
//  by the boxes times the groups. A segmentation release adds a cross-entropy and a dice term over points
//  sampled from each matched mask.
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers

/*!
 @abstract The masks of one RF-DETR prediction set, as the factors the head multiplies.
 @discussion A training pass predicts a mask for every query of every group in every layer. The factors
 hold them without forming them, and the objective forms the matched ones alone. Introduced in InferKit
 0.4.0.
 */
public struct NFKMLXRFDetrMaskFactors {
    /// `[batch, H, W, C]`.
    public var spatial: MLXArray
    /// `[batch, queries, C]`.
    public var queries: MLXArray
    /// `[1]`, added to every mask logit.
    public var bias: MLXArray

    public init(spatial: MLXArray, queries: MLXArray, bias: MLXArray) {
        self.spatial = spatial
        self.queries = queries
        self.bias = bias
    }
}

/*!
 @abstract A set of RF-DETR predictions the objective scores: class logits `[batch, queries, classes]`,
 boxes `[batch, queries, 4]` as normalized centers and sizes, and a segmentation release's masks.
 @discussion `queries` counts every group's, group by group. Introduced in InferKit 0.4.0.
 */
public struct NFKMLXRFDetrPredictions {
    public var logits: MLXArray
    public var boxes: MLXArray
    public var masks: NFKMLXRFDetrMaskFactors?

    public init(logits: MLXArray, boxes: MLXArray, masks: NFKMLXRFDetrMaskFactors? = nil) {
        self.logits = logits
        self.boxes = boxes
        self.masks = masks
    }
}

/*!
 @abstract One image's ground truth for an RF-DETR fine-tune.
 @discussion Introduced in InferKit 0.4.0.
 */
public struct NFKMLXRFDetrTarget {
    /// The row of the class head each object belongs to.
    public var classes: [Int]
    /// `[count, 4]` normalized `(cx, cy, w, h)`.
    public var boxes: MLXArray
    /// `[count, H, W]`, 1 on the object and 0 elsewhere. A segmentation network reads it; the detector
    /// does not.
    public var masks: MLXArray?

    public init(classes: [Int], boxes: MLXArray, masks: MLXArray? = nil) {
        self.classes = classes
        self.boxes = boxes
        self.masks = masks
    }
}

/*!
 @abstract The images and ground truth of one training step.
 @discussion Introduced in InferKit 0.4.0.
 */
public struct NFKMLXRFDetrBatch {
    /// `[batch, H, W, 3]` in `0...1`, at the network's resolution.
    public var images: MLXArray
    /// One per image.
    public var targets: [NFKMLXRFDetrTarget]

    public init(images: MLXArray, targets: [NFKMLXRFDetrTarget]) {
        self.images = images
        self.targets = targets
    }

    /// Reads images and the objects marked in them.
    ///
    /// Each image resizes to the square input as inference resizes it. A detection gives its class through
    /// `classIndex` and its place through `boundingBox`, normalized with the origin at the top left. A box
    /// is cut at the image's edge, and one with nothing left is dropped with its mask.
    ///
    /// With a seed each image varies as the package's does. Half are cut: a square of 384 to 600 pixels from the image
    /// scaled to 400, 500, or 600 on its shorter side. An object outside the square is dropped, and one with a mask takes
    /// the box its visible part fills. Half are mirrored. These images are scaled with antialiasing, as the package's are.
    ///
    /// - Parameters:
    ///   - images: each a `CGImage`, a `CVPixelBuffer`, or an `MTLTexture`.
    ///   - detections: the objects of each image; none is an image without objects.
    ///   - masks: a segmentation network's masks, one image per detection in the same order, white on the
    ///     object. A pixel above one half belongs to it.
    ///   - resolution: the network's `config.inputResolution`.
    ///   - seed: fixes what the images vary. Nil reads them whole.
    public init(images: [Any], detections: [[NFKDetection]], masks: [[Any]]? = nil, resolution: Int,
                seed: UInt64? = nil) throws {
        guard !images.isEmpty, images.count == detections.count, masks.map({ $0.count == images.count }) ?? true else {
            throw NFKMLXError.trainingDataMismatch("a batch holds one list of detections, and of masks, per image")
        }
        let space = CGColorSpaceCreateDeviceRGB()
        func square(_ value: Any) throws -> MLXArray {
            let tensor = try NFKMLXImageBridge.rgbTensor(from: value, opaque: .stored, colorSpace: space)
            return tensor.ndim == 3 ? tensor.expandedDimensions(axis: 0) : tensor
        }
        var generator = NFKMLXSplitMix64(seed: seed ?? 0)
        let pictures = try images.map(square)
        let views = pictures.map { picture in
            seed == nil ? NFKRFDetrView() : NFKRFDetrView(width: picture.dim(2), height: picture.dim(1), using: &generator)
        }
        self.images = concatenated(zip(pictures, views).map { picture, view in
            seed == nil ? NFKMLXRFDetrNet.resized(picture, resolution: resolution, antialias: false)
                : view.picture(picture, resolution: resolution)
        }, axis: 0)
        targets = try detections.enumerated().map { image, objects in
            let marks = masks?[image]
            guard marks.map({ $0.count == objects.count }) ?? true else {
                throw NFKMLXError.trainingDataMismatch("image \(image) holds \(objects.count) detections and "
                                                       + "\(marks?.count ?? 0) masks")
            }
            var classes = [Int](), boxes = [Float](), kept = [MLXArray]()
            for (index, object) in objects.enumerated() {
                let mark = try marks.map { try square($0[index]) }
                guard let place = views[image].box(object.boundingBox, mask: mark) else {
                    continue
                }
                classes.append(object.classIndex)
                boxes += [Float(place.midX), Float(place.midY), Float(place.width), Float(place.height)]
                if let mark {
                    kept.append(views[image].mask(mark, resolution: resolution))
                }
            }
            return NFKMLXRFDetrTarget(classes: classes, boxes: MLXArray(boxes, [classes.count, 4]),
                                      masks: kept.isEmpty ? nil : concatenated(kept, axis: 0))
        }
        eval([self.images] + targets.flatMap { [$0.boxes] + ($0.masks.map { [$0] } ?? []) })
    }
}

/// The part of an image a training example shows: the whole, or a square of it, mirrored or not.
struct NFKRFDetrView {
    /// The square, in shares of the image's sides.
    var region = CGRect(x: 0, y: 0, width: 1, height: 1)
    var mirrored = false
    /// The shorter side the image is scaled to before the cut. Zero for a whole image.
    var shorterSide = 0

    init() {}

    /// The package's draw for an image of a size in pixels.
    init(width: Int, height: Int, using generator: inout NFKMLXSplitMix64) {
        if Bool.random(using: &generator) {
            shorterSide = [400, 500, 600][Int.random(in: 0 ..< 3, using: &generator)]
            let (rows, columns) = scaled(width: width, height: height)
            let most = min(600, rows, columns), side = Int.random(in: min(384, most) ... most, using: &generator)
            let top = Int.random(in: 0 ... rows - side, using: &generator)
            let left = Int.random(in: 0 ... columns - side, using: &generator)
            region = CGRect(x: Double(left) / Double(columns), y: Double(top) / Double(rows),
                            width: Double(side) / Double(columns), height: Double(side) / Double(rows))
        }
        mirrored = Bool.random(using: &generator)
    }

    private func scaled(width: Int, height: Int) -> (rows: Int, columns: Int) {
        width <= height ? (shorterSide * height / width, shorterSide) : (shorterSide, shorterSide * width / height)
    }

    /// The region's pixels in a picture `[1, H, W, C]`.
    private func cut(_ picture: MLXArray) -> MLXArray {
        let (height, width) = (Double(picture.dim(1)), Double(picture.dim(2)))
        let top = Int((region.minY * height).rounded()), left = Int((region.minX * width).rounded())
        let bottom = max(Int((region.maxY * height).rounded()), top + 1), right = max(Int((region.maxX * width).rounded()), left + 1)
        return picture[0..., top ..< min(bottom, picture.dim(1)), left ..< min(right, picture.dim(2))]
    }

    private func turned(_ x: MLXArray) -> MLXArray {
        guard mirrored else { return x }
        return x.take(MLXArray((0 ..< x.dim(2)).reversed().map { Int32($0) }), axis: 2)
    }

    /// The view of a picture `[1, H, W, 3]` at the network's resolution.
    func picture(_ picture: MLXArray, resolution: Int) -> MLXArray {
        var picture = picture
        if shorterSide > 0 {
            let (rows, columns) = scaled(width: picture.dim(2), height: picture.dim(1))
            picture = cut(NFKMLXResample.resizeAntialiased(picture, height: rows, width: columns))
        }
        return turned(NFKMLXRFDetrNet.resized(picture, resolution: resolution, antialias: true))
    }

    /// The view of a mask `[1, H, W, 3]`, as ones and zeros `[1, H, W]` at the network's resolution.
    func mask(_ mask: MLXArray, resolution: Int) -> MLXArray {
        let seen = turned(NFKMLXResample.resizeNearest(cut(mask), height: resolution, width: resolution))
        return (seen[0..., 0..., 0..., 0] .> Float(0.5)).asType(.float32)
    }

    /// Where a box of the image lies in the view, or nil outside it. After a cut a mask gives the box its visible part
    /// fills, and an object whose mask lies outside is gone. An empty mask leaves the box as it is.
    func box(_ box: CGRect, mask: MLXArray? = nil) -> CGRect? {
        let whole = CGRect(x: 0, y: 0, width: 1, height: 1)
        var place = box.intersection(whole).intersection(region)
        guard !place.isNull, place.width > 0, place.height > 0 else {
            return nil
        }
        if let mask, region != whole, Self.extent(mask) != nil {
            guard let extent = Self.extent(cut(mask)) else {
                return nil
            }
            place = CGRect(x: region.minX + extent.minX * region.width, y: region.minY + extent.minY * region.height,
                           width: extent.width * region.width, height: extent.height * region.height)
        }
        let left = (place.minX - region.minX) / region.width, width = place.width / region.width
        return CGRect(x: mirrored ? 1 - left - width : left, y: (place.minY - region.minY) / region.height,
                      width: width, height: place.height / region.height)
    }

    /// The rectangle a mask's white pixels fill, in shares of its sides.
    private static func extent(_ mask: MLXArray) -> CGRect? {
        let white = mask[0, 0..., 0..., 0] .> Float(0.5)
        let rows = white.any(axis: 1).asArray(Bool.self), columns = white.any(axis: 0).asArray(Bool.self)
        guard let top = rows.firstIndex(of: true), let bottom = rows.lastIndex(of: true),
              let left = columns.firstIndex(of: true), let right = columns.lastIndex(of: true) else {
            return nil
        }
        let (height, width) = (Double(rows.count), Double(columns.count))
        return CGRect(x: Double(left) / width, y: Double(top) / height, width: Double(right + 1 - left) / width,
                      height: Double(bottom + 1 - top) / height)
    }
}

extension NFKMLXRFDetrConfiguration {

    /// The input sides the package trains a release at, one drawn for each batch: up to five windows' steps below and above
    /// `inputResolution`. Introduced in InferKit 0.4.0.
    public var trainingResolutions: [Int] {
        let step = patchSize * numWindows
        return (-5 ... 5).map { (inputResolution / step + $0) * step }.filter { $0 >= 2 * step }
    }
}

extension NFKMLXRFDetrBatch {

    /// The batch with its images scaled to another side. The boxes are shares of it, and the objective reads the masks at
    /// any size. Introduced in InferKit 0.4.0.
    public func scaled(to resolution: Int) -> NFKMLXRFDetrBatch {
        guard images.dim(1) != resolution || images.dim(2) != resolution else { return self }
        return NFKMLXRFDetrBatch(images: NFKMLXResample.resizeBilinear(images, height: resolution, width: resolution),
                                 targets: targets)
    }
}

/*!
 @abstract Every prediction set one training pass scores.
 @discussion Introduced in InferKit 0.4.0.
 */
public struct NFKMLXRFDetrTrainingOutputs {
    /// The last decoder layer's, the one inference reads.
    public var final: NFKMLXRFDetrPredictions
    /// The earlier decoder layers', in order.
    public var auxiliary: [NFKMLXRFDetrPredictions]
    /// The first stage's selected proposals.
    public var proposals: NFKMLXRFDetrPredictions
    /// How many query groups each set holds.
    public var groups: Int

    public init(final: NFKMLXRFDetrPredictions, auxiliary: [NFKMLXRFDetrPredictions],
                proposals: NFKMLXRFDetrPredictions, groups: Int) {
        self.final = final
        self.auxiliary = auxiliary
        self.proposals = proposals
        self.groups = groups
    }
}

/*!
 @abstract The objective an RF-DETR fine-tune minimizes: the `rfdetr` package's `SetCriterion`.
 @discussion Measured against the package by `run_reference.py rf_detr_loss`. Introduced in InferKit 0.4.0.
 */
public struct NFKMLXRFDetrObjective: Sendable {
    public var matcherClassCost: Float = 2
    public var matcherBoxCost: Float = 5
    public var matcherGIoUCost: Float = 2
    /// The matcher's focal weight, and the exponent the classification target gives the score against the
    /// overlap.
    public var focalAlpha: Float = 0.25
    public var classWeight: Float = 1
    public var boxWeight: Float = 5
    public var generalizedIoUWeight: Float = 2
    /// The mask cross-entropy's weight, in the loss and in the matcher's cost.
    public var maskWeight: Float = 5
    /// The dice term's weight, in the loss and in the matcher's cost.
    public var diceWeight: Float = 5
    /// Mask pixels per sampled point.
    public var maskPointRatio = 16

    public init() {}

    typealias Match = (query: Int, target: Int)

    /// Every unweighted term under the package's names: `loss_ce`, `loss_bbox`, and `loss_giou` for the
    /// final layer, with `_<i>` for the earlier layers and `_enc` for the proposals. A segmentation network
    /// adds `loss_mask_ce` and `loss_mask_dice` to each.
    public func losses(_ outputs: NFKMLXRFDetrTrainingOutputs, targets: [NFKMLXRFDetrTarget]) -> [String: MLXArray] {
        losses(outputs, targets: targets) { MLXRandom.uniform(0 ..< 1, $0) }
    }

    /// The weighted total of ``losses(_:targets:)``, the value a fine-tune step differentiates.
    public func loss(_ outputs: NFKMLXRFDetrTrainingOutputs, targets: [NFKMLXRFDetrTarget]) -> MLXArray {
        weighted(losses(outputs, targets: targets))
    }

    func weighted(_ losses: [String: MLXArray]) -> MLXArray {
        let weights: [(name: String, weight: Float)] = [
            ("loss_ce", classWeight), ("loss_bbox", boxWeight), ("loss_giou", generalizedIoUWeight),
            ("loss_mask_ce", maskWeight), ("loss_mask_dice", diceWeight),
        ]
        var total = MLXArray(Float(0))
        for key in losses.keys.sorted() {
            if let entry = weights.first(where: { key.hasPrefix($0.name) }), let value = losses[key] {
                total = total + entry.weight * value
            }
        }
        return total
    }

    /// The terms with the mask points from `draw`, which returns uniform values in `0..<1` of the shape it
    /// is given. The matcher draws once per prediction set before any loss draws.
    func losses(_ outputs: NFKMLXRFDetrTrainingOutputs, targets: [NFKMLXRFDetrTarget],
                draw: ([Int]) -> MLXArray) -> [String: MLXArray] {
        var sets = [("", outputs.final)]
        sets += outputs.auxiliary.enumerated().map { ("_\($0.offset)", $0.element) }
        sets.append(("_enc", outputs.proposals))

        let costs = sets.map { self.costs($0.1, targets: targets, draw: draw) }
        eval(costs.flatMap { $0 }.compactMap { $0 })
        let boxCount = Float(max(targets.map(\.classes.count).reduce(0, +) * outputs.groups, 1))

        var result = [String: MLXArray]()
        for ((suffix, predictions), costs) in zip(sets, costs) {
            let matches = zip(costs, targets).map { cost, target in
                cost.map { Self.assignments($0, targets: target.classes.count, groups: outputs.groups) } ?? []
            }
            for (name, value) in terms(predictions, matches: matches, targets: targets, boxCount: boxCount, draw: draw) {
                result[name + suffix] = value
            }
        }
        return result
    }

    // MARK: Matching

    /// Each image's cost of pairing every query with each of its objects, `[queries, objects]`; nil for an
    /// image without objects.
    private func costs(_ predictions: NFKMLXRFDetrPredictions, targets: [NFKMLXRFDetrTarget],
                       draw: ([Int]) -> MLXArray) -> [MLXArray?] {
        let logits = stopGradient(predictions.logits)
        let boxes = stopGradient(predictions.boxes)
        // One set of points serves the whole batch.
        let points = predictions.masks.map { draw([1, $0.spatial.dim(1) * $0.spatial.dim(2) / maskPointRatio, 2])[0] }
        return targets.enumerated().map { image, target in
            guard !target.classes.isEmpty else {
                return nil
            }
            let scored = take(logits[image], MLXArray(target.classes.map { Int32($0) }), axis: 1)
            let probability = sigmoid(scored)
            let negative = (1 - focalAlpha) * probability.square() * Self.softplus(scored)
            let positive = focalAlpha * (1 - probability).square() * Self.softplus(-scored)
            let distance = abs(boxes[image].expandedDimensions(axis: 1) - target.boxes.expandedDimensions(axis: 0))
            let overlap = NFKSAM3BoxMetrics.generalizedIoU(NFKSAM3Boxes.centerToCorners(boxes[image]),
                                                           NFKSAM3Boxes.centerToCorners(target.boxes))
            var cost = matcherBoxCost * distance.sum(axis: -1) + matcherClassCost * (positive - negative)
            cost = cost - matcherGIoUCost * overlap
            if let masks = predictions.masks, let truth = target.masks, let points {
                cost = cost + maskCost(masks, image: image, truth: truth, points: points)
            }
            return cost
        }
    }

    /// The mask half of the matcher's cost, over shared `points` `[P, 2]`.
    private func maskCost(_ masks: NFKMLXRFDetrMaskFactors, image: Int, truth: MLXArray, points: MLXArray) -> MLXArray {
        let spatial = stopGradient(masks.spatial[image])
        let (height, width) = (spatial.dim(0), spatial.dim(1))
        let flat = spatial.reshaped([height * width, spatial.dim(2)])
        var sampled = MLXArray.zeros([points.dim(0), spatial.dim(2)])
        for corner in Self.corners(points, height: height, width: width) {
            sampled = sampled + take(flat, corner.index, axis: 0) * corner.weight.expandedDimensions(axis: -1)
        }
        let predicted = matmul(stopGradient(masks.queries[image]), sampled.transposed()) + stopGradient(masks.bias)
        let labels = take(truth.reshaped([truth.dim(0), -1]),
                          Self.nearest(points, height: truth.dim(1), width: truth.dim(2)), axis: 1)
        let count = Float(points.dim(0))
        let entropy = (matmul(Self.softplus(-predicted), labels.transposed())
            + matmul(Self.softplus(predicted), (1 - labels).transposed())) / count
        let probability = sigmoid(predicted)
        let shared = 2 * matmul(probability, labels.transposed())
        let area = probability.sum(axis: -1, keepDims: true) + labels.sum(axis: -1).expandedDimensions(axis: 0)
        return maskWeight * entropy + diceWeight * (1 - (shared + 1) / (area + 1))
    }

    /// The pairs of least total cost within each of the `groups` equal runs of queries.
    static func assignments(_ cost: MLXArray, targets: Int, groups: Int) -> [Match] {
        // A non-finite cost would leave the assignment undefined; it becomes one no real pair reaches.
        let values = cost.reshaped([-1]).asArray(Float.self).map { $0.isFinite ? $0 : Float(1e6) }
        let queries = cost.dim(0) / groups
        return (0 ..< groups).flatMap { group -> [Match] in
            let start = group * queries
            let block = Array(values[(start * targets) ..< ((start + queries) * targets)])
            guard targets > queries else {
                return NFKMLXHungarian.assign(cost: block, rows: queries, columns: targets)
                    .enumerated().map { (query: start + $0.element, target: $0.offset) }.sorted { $0.query < $1.query }
            }
            // More objects than queries: every query takes one, and the rest of the objects go unmatched.
            var transposed = [Float](repeating: 0, count: block.count)
            for query in 0 ..< queries {
                for target in 0 ..< targets {
                    transposed[target * queries + query] = block[query * targets + target]
                }
            }
            return NFKMLXHungarian.assign(cost: transposed, rows: targets, columns: queries)
                .enumerated().map { (query: start + $0.offset, target: $0.element) }
        }
    }

    // MARK: Terms

    private func terms(_ predictions: NFKMLXRFDetrPredictions, matches: [[Match]], targets: [NFKMLXRFDetrTarget],
                       boxCount: Float, draw: ([Int]) -> MLXArray) -> [String: MLXArray] {
        let logits = predictions.logits
        let (batch, queries, classes) = (logits.dim(0), logits.dim(1), logits.dim(2))
        var matchedQueries = [Int32](), matchedScores = [Int32](), truths = [MLXArray]()
        for image in 0 ..< batch where !matches[image].isEmpty {
            for pair in matches[image] {
                let query = image * queries + pair.query
                matchedQueries.append(Int32(query))
                matchedScores.append(Int32(query * classes + targets[image].classes[pair.target]))
            }
            truths.append(take(targets[image].boxes, MLXArray(matches[image].map { Int32($0.target) }), axis: 0))
        }

        let probability = sigmoid(logits)
        var positive = MLXArray.zeros(logits.shape)
        var negative = probability.square()
        var result = [String: MLXArray]()
        if matchedQueries.isEmpty {
            result["loss_bbox"] = predictions.boxes.sum() * 0
            result["loss_giou"] = predictions.boxes.sum() * 0
        } else {
            let truth = concatenated(truths, axis: 0)
            let boxes = take(predictions.boxes.reshaped([-1, 4]), MLXArray(matchedQueries), axis: 0)
            let predictedCorners = NFKSAM3Boxes.centerToCorners(boxes)
            let truthCorners = NFKSAM3Boxes.centerToCorners(truth)
            result["loss_bbox"] = abs(boxes - truth).sum() / boxCount
            let overlap = NFKSAM3BoxMetrics.diagonalGeneralizedIoU(predictedCorners, truthCorners)
            result["loss_giou"] = (1 - overlap).sum() / boxCount

            // A matched query's class target blends its own score with its box's overlap.
            let score = take(stopGradient(probability).reshaped([-1]), MLXArray(matchedScores))
            let iou = stopGradient(NFKSAM3BoxMetrics.diagonalIoU(predictedCorners, truthCorners))
            let blended = maximum(pow(score, focalAlpha) * pow(iou, 1 - focalAlpha), Float(0.01)).asArray(Float.self)
            var scores = [Float](repeating: 0, count: batch * queries * classes)
            var flags = [Bool](repeating: false, count: scores.count)
            for (position, index) in matchedScores.enumerated() {
                scores[Int(index)] = blended[position]
                flags[Int(index)] = true
            }
            positive = MLXArray(scores).reshaped(logits.shape)
            negative = MLX.where(MLXArray(flags).reshaped(logits.shape), 1 - positive, negative)
        }
        result["loss_ce"] = (negative * logits + Self.softplus(-logits) * (positive + negative)).sum() / boxCount

        if let masks = predictions.masks {
            let (entropy, dice) = maskTerms(masks, matches: matches, targets: targets, boxCount: boxCount, draw: draw)
            result["loss_mask_ce"] = entropy
            result["loss_mask_dice"] = dice
        }
        return result
    }

    /// The mask terms over points drawn where each matched mask is least certain, with a quarter drawn
    /// anywhere.
    private func maskTerms(_ masks: NFKMLXRFDetrMaskFactors, matches: [[Match]], targets: [NFKMLXRFDetrTarget],
                           boxCount: Float, draw: ([Int]) -> MLXArray) -> (entropy: MLXArray, dice: MLXArray) {
        let (height, width, channels) = (masks.spatial.dim(1), masks.spatial.dim(2), masks.spatial.dim(3))
        var predicted = [MLXArray](), truths = [MLXArray]()
        for (image, pairs) in matches.enumerated() where !pairs.isEmpty {
            guard let truth = targets[image].masks else {
                continue
            }
            let queries = take(masks.queries[image], MLXArray(pairs.map { Int32($0.query) }), axis: 0)
            let spatial = masks.spatial[image].reshaped([height * width, channels])
            predicted.append(matmul(queries, spatial.transposed()) + masks.bias)
            truths.append(take(truth, MLXArray(pairs.map { Int32($0.target) }), axis: 0))
        }
        guard !predicted.isEmpty else {
            let zero = (masks.spatial.sum() + masks.queries.sum() + masks.bias.sum()) * 0
            return (zero, zero)
        }
        let logits = concatenated(predicted, axis: 0)
        let truth = concatenated(truths, axis: 0)
        let count = logits.dim(0)
        let points = max(height, height * width / maskPointRatio)

        let candidates = draw([count, points * 3, 2])
        let certainty = abs(Self.sampled(stopGradient(logits), height: height, width: width, at: candidates))
        let uncertain = points * 3 / 4
        let order = argSort(certainty, axis: 1)[0..., 0 ..< uncertain].expandedDimensions(axis: -1)
        var chosen = takeAlong(candidates, broadcast(order, to: [count, uncertain, 2]), axis: 1)
        if points > uncertain {
            chosen = concatenated([chosen, draw([count, points - uncertain, 2])], axis: 1)
        }

        let sampled = Self.sampled(logits, height: height, width: width, at: chosen)
        let labels = takeAlong(truth.reshaped([count, -1]),
                               Self.nearest(chosen, height: truth.dim(1), width: truth.dim(2)), axis: 1)
        let entropy = (Self.softplus(sampled) - sampled * labels).mean(axis: 1).sum() / boxCount
        let probability = sigmoid(sampled)
        let shared = 2 * (probability * labels).sum(axis: -1)
        let area = probability.sum(axis: -1) + labels.sum(axis: -1)
        return (entropy, (1 - (shared + 1) / (area + 1)).sum() / boxCount)
    }

    // MARK: Sampling

    /// `log(1 + eˣ)`.
    static func softplus(_ x: MLXArray) -> MLXArray {
        maximum(x, Float(0)) + log1p(exp(-abs(x)))
    }

    /// The four pixels around each of `points` `[…, 2]` (`x` then `y`, in `0...1` of a map whose pixels are
    /// centered) as flat indices with their bilinear weights. A point past the border reads the border.
    static func corners(_ points: MLXArray, height: Int, width: Int) -> [(index: MLXArray, weight: MLXArray)] {
        let x = clip(points[.ellipsis, 0] * Float(width) - 0.5, min: Float(0), max: Float(width - 1))
        let y = clip(points[.ellipsis, 1] * Float(height) - 0.5, min: Float(0), max: Float(height - 1))
        let (left, top) = (floor(x), floor(y))
        let right = minimum(left + 1, Float(width - 1))
        let bottom = minimum(top + 1, Float(height - 1))
        let (alongX, alongY) = (x - left, y - top)
        let pixels: [(MLXArray, MLXArray, MLXArray)] = [
            (left, top, (1 - alongX) * (1 - alongY)), (right, top, alongX * (1 - alongY)),
            (left, bottom, (1 - alongX) * alongY), (right, bottom, alongX * alongY),
        ]
        return pixels.map { column, row, weight in
            (row.asType(.int32) * Int32(width) + column.asType(.int32), weight)
        }
    }

    /// The flat index of the pixel nearest each of `points`, a tie going to the even one.
    static func nearest(_ points: MLXArray, height: Int, width: Int) -> MLXArray {
        let grid = 2 * points - 1
        let x = MLX.round(((grid[.ellipsis, 0] + 1) * Float(width) - 1) / 2)
        let y = MLX.round(((grid[.ellipsis, 1] + 1) * Float(height) - 1) / 2)
        let column = clip(x, min: Float(0), max: Float(width - 1)).asType(.int32)
        let row = clip(y, min: Float(0), max: Float(height - 1)).asType(.int32)
        return row * Int32(width) + column
    }

    /// Each map of `maps` `[N, H · W]` at its own `points` `[N, P, 2]`.
    private static func sampled(_ maps: MLXArray, height: Int, width: Int, at points: MLXArray) -> MLXArray {
        corners(points, height: height, width: width)
            .map { takeAlong(maps, $0.index, axis: 1) * $0.weight }
            .reduce(MLXArray(Float(0)), +)
    }
}

// MARK: - The training pass

extension NFKRFDetrModel {

    /// The first stage over every query group.
    struct TrainingSelection {
        let projected: MLXArray      // [B, Hp, Wp, d]
        let source: MLXArray         // [B, S, d]
        let logits: MLXArray         // [B, groups * Q, classes]
        let boxes: MLXArray          // [B, groups * Q, 4]
        let hidden: MLXArray         // [B, groups * Q, d]
        let reference: MLXArray      // [B, groups * Q, 4]
        let shape: (Int, Int)
    }

    /// Selects each group's proposals with that group's own heads, over a batch `[B, H, W, 3]`.
    ///
    /// The selection ranks every token, including those whose anchor touches the border, which the
    /// package's training pass scores and transformers' inference masks. The boxes that seed the decoder
    /// are detached, and the learned reference points refine them. `selected` `[groups, B, Q]` replaces the
    /// ranking.
    func trainingSelection(_ pixels: MLXArray, selected: MLXArray? = nil) -> TrainingSelection {
        let projected = backbone(pixels, height: pixels.dim(1), width: pixels.dim(2))
        let (batch, height, width) = (projected.dim(0), projected.dim(1), projected.dim(2))
        let source = projected.reshaped([batch, height * width, config.dModel])
        let (anchors, invalid) = proposals(height: height, width: width, level: 0)
        let memory = MLX.where(invalid.expandedDimensions(axis: 0), MLXArray(Float(0)), source)
        let batchedAnchors = broadcast(anchors.expandedDimensions(axis: 0), to: [batch, height * width, 4])
        let count = min(config.numQueries, height * width)

        var logits = [MLXArray](), boxes = [MLXArray](), hidden = [MLXArray]()
        for group in 0 ..< config.groupDetr {
            let features = encOutputNorm[group](encOutput[group](memory))
            let scores = encOutClassEmbed[group](features)
            let ranking = selected?[group]
                ?? stopGradient(argSort(-scores.max(axis: -1), axis: 1)[0..., 0 ..< count])
            func gathered(_ x: MLXArray) -> MLXArray {
                takeAlong(x, broadcast(ranking.expandedDimensions(axis: -1), to: [batch, count, x.dim(2)]), axis: 1)
            }
            let chosen = gathered(features)
            hidden.append(chosen)
            logits.append(gathered(scores))
            boxes.append(nfkRFDetrRefineBboxes(reference: gathered(batchedAnchors), deltas: encOutBboxEmbed[group](chosen)))
        }
        let allBoxes = concatenated(boxes, axis: 1)
        // An image with fewer tokens than queries leaves the last queries their learned boxes.
        let learned = referencePointEmbed.weight.expandedDimensions(axis: 0), chosen = allBoxes.dim(1)
        var reference = nfkRFDetrRefineBboxes(reference: stopGradient(allBoxes), deltas: learned[0..., 0 ..< chosen])
        if chosen < learned.dim(1) {
            let rest = learned[0..., chosen...]
            reference = concatenated([reference, broadcast(rest, to: [batch, rest.dim(1), 4])], axis: 1)
        }
        return TrainingSelection(projected: projected, source: source, logits: concatenated(logits, axis: 1),
                                 boxes: allBoxes, hidden: concatenated(hidden, axis: 1),
                                 reference: reference, shape: (height, width))
    }

    /// Every decoder layer's normalized output over every group's queries, `[B, groups * Q, d]` each.
    func trainingStates(_ selection: TrainingSelection) -> [MLXArray] {
        let queries = queryFeat.weight
        let target = broadcast(queries.expandedDimensions(axis: 0),
                               to: [selection.source.dim(0), queries.dim(0), queries.dim(1)])
        return decoder.states(target, value: selection.source, referencePoints: selection.reference,
                              shapes: [selection.shape], groups: config.groupDetr)
    }
}

/// What the two RF-DETR networks share for a fine-tune.
protocol NFKRFDetrTrainable: Module {
    var model: NFKRFDetrModel { get }
    var classEmbed: Linear { get }
    var bboxEmbed: NFKRFDetrMLP { get }
    var config: NFKMLXRFDetrConfiguration { get }
    func trainingOutputs(_ pixels: MLXArray, selected: MLXArray?) -> NFKMLXRFDetrTrainingOutputs
}

extension NFKRFDetrTrainable {

    fileprivate func predictions(_ states: [MLXArray], selection: NFKRFDetrModel.TrainingSelection,
                                 masks: [NFKMLXRFDetrMaskFactors]?) -> [NFKMLXRFDetrPredictions] {
        states.enumerated().map { index, state in
            NFKMLXRFDetrPredictions(
                logits: classEmbed(state),
                boxes: nfkRFDetrRefineBboxes(reference: selection.reference, deltas: bboxEmbed(state)),
                masks: masks?[index])
        }
    }

    /// The start the package gives the heads: class biases at a prior of 0.01, box heads whose last layer is
    /// zero, and reference points that leave a proposal where it is.
    func initializeHeads() {
        let prior = Float(-Foundation.log((1 - 0.01) / 0.01))
        var updates = [("class_embed.bias", MLXArray.ones([config.numLabels]) * prior),
                       ("model.reference_point_embed.weight", MLXArray.zeros(model.referencePointEmbed.weight.shape))]
        let boxHeads = [("bbox_embed", bboxEmbed)]
            + model.encOutBboxEmbed.enumerated().map { ("model.enc_out_bbox_embed.\($0.offset)", $0.element) }
        for (name, head) in boxHeads {
            let last = head.layers.count - 1
            updates.append(("\(name).layers.\(last).weight", MLXArray.zeros(head.layers[last].weight.shape)))
            updates.append(("\(name).layers.\(last).bias", MLXArray.zeros([4])))
        }
        for group in 0 ..< config.groupDetr {
            updates.append(("model.enc_out_class_embed.\(group).bias", MLXArray.ones([config.numLabels]) * prior))
        }
        update(parameters: ModuleParameters.unflattened(updates))
        eval(self)
    }
}

extension NFKMLXRFDetrNet: NFKRFDetrTrainable {

    /// The training pass over a batch `[batch, H, W, 3]` of ImageNet-normalized pixels at the release's
    /// resolution: every query group, every decoder layer, and the first stage's proposals.
    ///
    /// - Since: InferKit 0.4.0
    public func trainingOutputs(_ pixels: MLXArray) -> NFKMLXRFDetrTrainingOutputs {
        trainingOutputs(pixels, selected: nil)
    }

    func trainingOutputs(_ pixels: MLXArray, selected: MLXArray?) -> NFKMLXRFDetrTrainingOutputs {
        let selection = model.trainingSelection(pixels, selected: selected)
        let layers = predictions(model.trainingStates(selection), selection: selection, masks: nil)
        return NFKMLXRFDetrTrainingOutputs(
            final: layers[layers.count - 1], auxiliary: Array(layers.dropLast()),
            proposals: NFKMLXRFDetrPredictions(logits: selection.logits, boxes: selection.boxes),
            groups: config.groupDetr)
    }
}

extension NFKMLXRFDetrSegmentationNet: NFKRFDetrTrainable {

    /// The training pass over a batch `[batch, H, W, 3]` of ImageNet-normalized pixels at the release's
    /// resolution, each prediction set with its masks' factors.
    ///
    /// - Since: InferKit 0.4.0
    public func trainingOutputs(_ pixels: MLXArray) -> NFKMLXRFDetrTrainingOutputs {
        trainingOutputs(pixels, selected: nil)
    }

    func trainingOutputs(_ pixels: MLXArray, selected: MLXArray?) -> NFKMLXRFDetrTrainingOutputs {
        let selection = model.trainingSelection(pixels, selected: selected)
        let states = model.trainingStates(selection)
        let masks = segmentationHead.factors(spatial: selection.projected, queries: states, proposals: selection.hidden,
                                             imageSize: (pixels.dim(1), pixels.dim(2)))
        let layers = predictions(states, selection: selection, masks: masks.layers)
        return NFKMLXRFDetrTrainingOutputs(
            final: layers[layers.count - 1], auxiliary: Array(layers.dropLast()),
            proposals: NFKMLXRFDetrPredictions(logits: selection.logits, boxes: selection.boxes, masks: masks.proposals),
            groups: config.groupDetr)
    }
}

// MARK: - The recipe

/*!
 @abstract What an RF-DETR fine-tune updates.
 @discussion Introduced in InferKit 0.4.0.
 */
public enum NFKMLXRFDetrTrainable: Sendable {

    /// Every parameter, the package's default.
    case everything

    /// Everything but the DINOv2 backbone, the package's `freeze_encoder`.
    case allButTheBackbone
}

/// The recipe both networks run.
enum NFKRFDetrRecipe {

    /// The rate, as a multiple of the run's own, and the weight decay the package's `get_param_dict` gives
    /// a parameter: the backbone's rate falls by 0.8 a layer from its last block to its embeddings and by
    /// 0.7² throughout, the decoder's by 0.7, and the backbone's biases, normalizations, and embeddings take
    /// no decay.
    static func group(for key: String, configuration: NFKMLXRFDetrConfiguration) -> (rateScale: Float, weightDecay: Float) {
        let decay: Float = 1e-4
        if key.hasPrefix("model.decoder.") {
            return (0.7, decay)
        }
        guard key.hasPrefix("model.backbone.backbone.") else {
            return (1, decay)
        }
        let layers = (configuration.outIndices.max() ?? 0) + 1
        var depth = layers + 1
        if key.contains("embeddings") {
            depth = 0
        } else if let range = key.range(of: ".layer.") {
            depth = (Int(key[range.upperBound...].prefix { $0.isNumber }) ?? 0) + 1
        }
        // The package's `lr_encoder` is 1.5 times its `lr`.
        let scale = 1.5 * pow(0.8, Float(layers + 1 - depth)) * 0.49
        let exempt = key.contains("bias") || key.contains("norm") || key.contains("embeddings")
        return (scale, exempt ? 0 : decay)
    }

    static func freeze(_ trainable: NFKMLXRFDetrTrainable, in net: some NFKRFDetrTrainable) {
        net.unfreeze()
        if trainable == .allButTheBackbone {
            net.model.backbone.backbone.freeze()
        }
    }

    static let mean = MLXArray([Float(0.485), 0.456, 0.406]).reshaped([1, 1, 1, 3])
    static let deviation = MLXArray([Float(0.229), 0.224, 0.225]).reshaped([1, 1, 1, 3])

    /// The batch as arrays: the normalized images, one row of image, class, and box per object, and the
    /// objects' masks in the same order.
    static func arrays(_ batch: NFKMLXRFDetrBatch, withMasks: Bool) -> [MLXArray] {
        var rows = [Float]()
        for (image, target) in batch.targets.enumerated() where !target.classes.isEmpty {
            let boxes = target.boxes.asArray(Float.self)
            for (index, cls) in target.classes.enumerated() {
                rows += [Float(image), Float(cls)] + boxes[(index * 4) ..< (index * 4 + 4)]
            }
        }
        var result = [(batch.images - mean) / deviation, MLXArray(rows, [rows.count / 6, 6])]
        if withMasks {
            let masks = batch.targets.compactMap { $0.classes.isEmpty ? nil : $0.masks }
            result.append(masks.isEmpty ? MLXArray.zeros([0, 1, 1]) : concatenated(masks, axis: 0))
        }
        return result
    }

    static func targets(_ arrays: [MLXArray]) -> [NFKMLXRFDetrTarget] {
        let rows = arrays[1].asArray(Float.self)
        let batch = arrays[0].dim(0)
        var classes = [[Int]](repeating: [], count: batch), boxes = [[Float]](repeating: [], count: batch)
        for row in stride(from: 0, to: rows.count, by: 6) {
            classes[Int(rows[row])].append(Int(rows[row + 1]))
            boxes[Int(rows[row])] += rows[(row + 2) ..< (row + 6)]
        }
        var start = 0
        return zip(classes, boxes).map { classes, boxes in
            defer { start += classes.count }
            let masks = arrays.count > 2 && !classes.isEmpty ? arrays[2][start ..< (start + classes.count)] : nil
            return NFKMLXRFDetrTarget(classes: classes, boxes: MLXArray(boxes, [classes.count, 4]), masks: masks)
        }
    }

    static func validate(_ batch: NFKMLXRFDetrBatch, configuration: NFKMLXRFDetrConfiguration, withMasks: Bool) throws {
        guard batch.images.ndim == 4, batch.images.dim(0) == batch.targets.count else {
            throw NFKMLXError.trainingDataMismatch("a batch holds one target per image")
        }
        let side = batch.images.dim(1), step = configuration.patchSize * configuration.numWindows
        guard batch.images.dim(2) == side, side >= 2 * step || side == configuration.inputResolution, side % step == 0 else {
            throw NFKMLXError.trainingDataMismatch("the images are \(batch.images.dim(2)) × \(side) and the network reads "
                                                  + "squares whose side is a multiple of \(step)")
        }
        for target in batch.targets {
            guard target.classes.allSatisfy({ (0 ..< configuration.numLabels).contains($0) }) else {
                throw NFKMLXError.trainingDataMismatch("a class index lies outside the head's \(configuration.numLabels) classes")
            }
            guard target.boxes.size == target.classes.count * 4 else {
                throw NFKMLXError.trainingDataMismatch("a target holds one box of four values per class index")
            }
            guard !withMasks || target.classes.isEmpty || target.masks?.dim(0) == target.classes.count else {
                throw NFKMLXError.trainingDataMismatch("a segmentation network learns from one mask per object")
            }
        }
    }

    static func run<Net: NFKRFDetrTrainable>(
        _ net: Net, withMasks: Bool, batches: @escaping (Int) throws -> NFKMLXRFDetrBatch,
        trainable: NFKMLXRFDetrTrainable, objective: NFKMLXRFDetrObjective, learningRate: Float, optimizer: Optimizer?,
        steps: Int,
        clipGradientNorm: Float?, accumulationSteps: Int, learningRateSchedule: NFKMLXLearningRateSchedule?,
        averagesWeights: Bool, seed: UInt64?, checkpoint: NFKMLXTrainingCheckpoint?, observer: NFKMLXTrainer.Observer?
    ) throws -> [Float] {
        let configuration = net.config
        func read(_ step: Int) throws -> [MLXArray] {
            let batch = try batches(step)
            try validate(batch, configuration: configuration, withMasks: withMasks)
            return arrays(batch, withMasks: withMasks)
        }
        let first = try read(0)
        var average = averagesWeights ? NFKMLXModelWeightAverage(net, decay: 0.993, tau: 100) : nil
        let history = try NFKMLXFineTune.run(
            net,
            freezing: { freeze(trainable, in: net) },
            optimizer: optimizer,
            reference: {
                NFKMLXReferenceOptimizers.adamW(learningRate: learningRate, over: net) {
                    group(for: $0, configuration: configuration)
                }
            },
            referenceSchedule: { .constant },
            steps: steps,
            arrays: { step in step == 0 ? first : try read(step) },
            loss: { net, arrays in
                objective.loss(net.trainingOutputs(arrays[0], selected: nil), targets: targets(arrays))
            },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed,
            observer: { step in
                if step.updated {
                    average?.update(from: net)
                }
                return observer?(step) ?? true
            })
        average?.apply(to: net)
        return history
    }
}

extension NFKMLXRFDetr {

    /// The package's base learning rate for a batch of four.
    ///
    /// - Since: InferKit 0.4.0
    public static let referenceLearningRate: Float = 1e-4

    /// Builds a detector at a released size for `classCount` classes, ready to fine-tune.
    ///
    /// `weightsURL` is a release or a file `NFKMLXWeights.save` wrote. Where its class count differs, each class
    /// head takes the file's rows from the first on and repeats them past the last, as the package resizes a
    /// checkpoint's head.
    ///
    /// The package gives a data set one row more than its classes. Row `i` answers class index `i` here, so
    /// `classCount` is the class indices' upper bound.
    ///
    /// - Since: InferKit 0.4.0
    public static func network(variant: NFKMLXRFDetrVariant = .base, classCount: Int = 91,
                               weightsURL: URL?) throws -> NFKMLXRFDetrNet {
        var configuration = specs(for: variant).configuration
        configuration.numLabels = classCount
        let net = NFKMLXRFDetrNet(configuration)
        try prepare(net, weightsURL: weightsURL)
        return net
    }

    static func prepare(_ net: some NFKRFDetrTrainable, weightsURL: URL?) throws {
        guard let weightsURL else {
            net.initializeHeads()
            return
        }
        let mapped = try releaseWeights(from: weightsURL)
        try NFKMLXWeights.apply(mapped.map { ($0.0, resizedClassHead($0.0, $0.1, classCount: net.config.numLabels)) },
                                to: net)
    }

    /// A class head's weight or bias with `classCount` rows, and any other tensor as it is.
    static func resizedClassHead(_ name: String, _ value: MLXArray, classCount: Int) -> MLXArray {
        guard name.hasPrefix("class_embed.") || name.hasPrefix("model.enc_out_class_embed."),
              value.dim(0) != classCount else {
            return value
        }
        let rows = value.dim(0)
        return take(value, MLXArray((0 ..< classCount).map { Int32($0 % rows) }), axis: 0)
    }

    /// Fine-tunes a detector on labeled images, returning each step's loss.
    ///
    /// The path is three calls: ``network(variant:classCount:weightsURL:)`` to build, this to train, and
    /// ``save(_:labels:toDirectory:)`` to write a directory whose `model.safetensors`
    /// `backendWithVariant:weightsURL:labels:error:` loads.
    ///
    /// - Parameters:
    ///   - net: the network.
    ///   - batches: supplies one batch per step, from ``NFKMLXRFDetrBatch/init(images:detections:masks:resolution:seed:)`` or
    ///     your own arrays. The package trains on batches of four, crops and mirrors their images, which a seed does, and
    ///     scales each batch to one of ``NFKMLXRFDetrConfiguration/trainingResolutions``, which
    ///     ``NFKMLXRFDetrBatch/scaled(to:)`` does.
    ///   - trainable: every parameter, or everything but the backbone.
    ///   - objective: the package's criterion.
    ///   - learningRate: the reference optimizer's base rate. The decoder takes 0.7 of it, and the backbone's
    ///     blocks 0.735 of it at the last, falling by 0.8 a block toward the first.
    ///   - optimizer: the update rule. Nil uses the package's AdamW groups with a weight decay of 1e-4.
    ///   - steps: how many batches to train on.
    ///   - clipGradientNorm: bounds the global gradient norm. The package clips at 0.1.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - learningRateSchedule: multiplies the rate at each step. Nil holds the reference optimizer's rate, as
    ///     the package does over its 100 epochs.
    ///   - averagesWeights: keeps the package's exponential moving average of the weights (decay
    ///     `0.993 · (1 − e^(−updates / 100))`) and leaves it in `net` at the end, which is what the package
    ///     evaluates.
    ///   - seed: fixes the random draws of a segmentation run's mask points.
    ///   - checkpoint: writes the network periodically, before the average is applied.
    ///   - observer: receives each step and can end the run early.
    ///
    /// Blocking and minutes long; call it off the main and render threads.
    ///
    /// - Since: InferKit 0.4.0
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXRFDetrNet, batches: @escaping (Int) throws -> NFKMLXRFDetrBatch,
        trainable: NFKMLXRFDetrTrainable = .everything, objective: NFKMLXRFDetrObjective = NFKMLXRFDetrObjective(),
        learningRate: Float = NFKMLXRFDetr.referenceLearningRate, optimizer: Optimizer? = nil, steps: Int, clipGradientNorm: Float? = 0.1, accumulationSteps: Int = 1,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil, averagesWeights: Bool = true, seed: UInt64? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        try NFKRFDetrRecipe.run(
            net, withMasks: false, batches: batches, trainable: trainable, objective: objective,
            learningRate: learningRate, optimizer: optimizer, steps: steps, clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps,
            learningRateSchedule: learningRateSchedule, averagesWeights: averagesWeights, seed: seed,
            checkpoint: checkpoint, observer: observer)
    }

    /// Writes a detector as `model.safetensors`, with a `config.json` that names its classes, into a directory
    /// created where missing. A factory given that file reads the class count from its head and the names from
    /// the configuration.
    ///
    /// `labels` holds one name per class index. Nil writes the weights alone. A `config.json` that holds
    /// anything but class names is refused rather than replaced.
    ///
    /// - Since: InferKit 0.4.0
    public static func save(_ net: NFKMLXRFDetrNet, labels: [String]?, toDirectory directoryURL: URL) throws {
        try write(net, classCount: net.config.numLabels, labels: labels, toDirectory: directoryURL)
    }

    static func write(_ net: Module, classCount: Int, labels: [String]?, toDirectory directoryURL: URL) throws {
        if let labels {
            guard labels.count == classCount else {
                throw NFKMLXError.checkpointNotWritable("\(labels.count) names for the head's \(classCount) classes")
            }
            try requireWritable(directoryURL)
        }
        try FileManager.default.createDirectory(at: directoryURL, withIntermediateDirectories: true)
        try NFKMLXWeights.save(net, to: directoryURL.appendingPathComponent("model.safetensors"))
        if let labels {
            let names = Dictionary(uniqueKeysWithValues: labels.enumerated().map { (String($0.offset), $0.element) })
            try JSONSerialization.data(withJSONObject: ["id2label": names], options: [.prettyPrinted, .sortedKeys])
                .write(to: directoryURL.appendingPathComponent("config.json"), options: .atomic)
        }
    }

    /// Refuses a directory whose `config.json` holds anything but class names, which a save would replace.
    static func requireWritable(_ directoryURL: URL) throws {
        let configURL = directoryURL.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: configURL) else {
            return
        }
        let existing = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        guard existing.map({ Set($0.keys) }) == ["id2label"] else {
            throw NFKMLXError.checkpointNotWritable("\(configURL.path) describes another model")
        }
    }
}

extension NFKMLXRFDetrSegmentation {

    /// Builds a segmentation network at a released size for `classCount` classes, ready to fine-tune. The
    /// class heads resize as ``NFKMLXRFDetr/network(variant:classCount:weightsURL:)`` describes.
    ///
    /// - Since: InferKit 0.4.0
    public static func network(variant: NFKMLXRFDetrSegmentationVariant = .nano, classCount: Int = 91,
                               weightsURL: URL?) throws -> NFKMLXRFDetrSegmentationNet {
        var configuration = specs(for: variant).configuration
        configuration.numLabels = classCount
        let net = NFKMLXRFDetrSegmentationNet(configuration)
        try NFKMLXRFDetr.prepare(net, weightsURL: weightsURL)
        return net
    }

    /// Fine-tunes a segmentation network on images labeled with boxes and masks, returning each step's loss.
    /// The parameters are ``NFKMLXRFDetr/fineTune(_:batches:trainable:objective:learningRate:optimizer:steps:clipGradientNorm:accumulationSteps:learningRateSchedule:averagesWeights:seed:checkpoint:observer:)``'s,
    /// and every target carries its masks.
    ///
    /// Blocking and minutes long; call it off the main and render threads.
    ///
    /// - Since: InferKit 0.4.0
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXRFDetrSegmentationNet, batches: @escaping (Int) throws -> NFKMLXRFDetrBatch,
        trainable: NFKMLXRFDetrTrainable = .everything, objective: NFKMLXRFDetrObjective = NFKMLXRFDetrObjective(),
        learningRate: Float = NFKMLXRFDetr.referenceLearningRate, optimizer: Optimizer? = nil, steps: Int, clipGradientNorm: Float? = 0.1, accumulationSteps: Int = 1,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil, averagesWeights: Bool = true, seed: UInt64? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        try NFKRFDetrRecipe.run(
            net, withMasks: true, batches: batches, trainable: trainable, objective: objective,
            learningRate: learningRate, optimizer: optimizer, steps: steps, clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps,
            learningRateSchedule: learningRateSchedule, averagesWeights: averagesWeights, seed: seed,
            checkpoint: checkpoint, observer: observer)
    }

    /// Writes a segmentation network as ``NFKMLXRFDetr/save(_:labels:toDirectory:)`` writes a detector.
    ///
    /// - Since: InferKit 0.4.0
    public static func save(_ net: NFKMLXRFDetrSegmentationNet, labels: [String]?, toDirectory directoryURL: URL) throws {
        try NFKMLXRFDetr.write(net, classCount: net.config.numLabels, labels: labels, toDirectory: directoryURL)
    }
}

// MARK: - Objective-C

/// The settings of an Objective-C RF-DETR fine-tune (``NFKMLXRFDetrFineTuning``). The defaults are the
/// `rfdetr` package's. Introduced in InferKit 0.4.0.
@objc(NFKMLXRFDetrFineTuneOptions)
public final class NFKMLXRFDetrFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 500
    /// How many images each step reads.
    @objc public var batchSize = 4
    /// How many steps each update averages.
    @objc public var accumulationSteps = 1
    /// Holds the DINOv2 backbone and trains the rest.
    @objc public var freezesBackbone = false
    /// AdamW's base rate. The decoder's and the backbone's rates scale with it.
    @objc public var learningRate = NFKMLXRFDetr.referenceLearningRate
    /// The global gradient norm's bound; 0 or less clips nothing.
    @objc public var clipGradientNorm: Float = 0.1
    /// Writes the weights' exponential moving average, which is what the package evaluates.
    @objc public var averagesWeights = true
    /// Crops, mirrors, and scales the images as the package does. The largest scale adds five windows' steps to each side,
    /// 1.5 times the side at the base size, and memory rises with the square of that. NO reads every image whole at the
    /// release's resolution.
    @objc public var variesImages = true
    /// Seeds the order of the images, what they vary, and a segmentation run's mask points.
    @objc public var seed: UInt64 = 0
}

/// RF-DETR's fine-tune from Objective-C: images and the objects marked in them in, a directory out, whose
/// `model.safetensors` `+[NFKMLXRFDetr backendWithVariant:weightsURL:labels:error:]` or
/// `+[NFKMLXRFDetrSegmentation backendWithVariant:weightsURL:labels:error:]` loads. Introduced in InferKit
/// 0.4.0.
@objc(NFKMLXRFDetrFineTuning)
public final class NFKMLXRFDetrFineTuning: NSObject {

    /// Fine-tunes a detector and writes it to `outputDirectoryURL`, returning each step's loss.
    ///
    /// - Parameters:
    ///   - variant: the release's size.
    ///   - weightsURL: the release's `model.safetensors`, or a file an earlier run wrote. Nil starts from
    ///     random weights.
    ///   - images: each a `CGImage`, a `CVPixelBuffer`, or an `MTLTexture`.
    ///   - detections: the objects of each image, as `classIndex` and `boundingBox`.
    ///   - classNames: one name per class index. Their count is the network's class count.
    ///   - options: the run's settings.
    ///   - outputDirectoryURL: a directory for the result, created where missing.
    ///
    /// The run shuffles the images and starts over after the last one. Blocking and minutes long; call it off the main and
    /// render threads. Introduced in InferKit 0.4.0.
    @objc(fineTuneWithVariant:weightsURL:images:detections:classNames:options:outputDirectoryURL:error:)
    public static func fineTune(variant: NFKMLXRFDetrVariant, weightsURL: URL?, images: [Any],
                                detections: [[NFKDetection]], classNames: [String], options: NFKMLXRFDetrFineTuneOptions,
                                outputDirectoryURL: URL) throws -> [NSNumber] {
        try validate(images: images, detections: detections, masks: nil, classNames: classNames,
                     outputDirectoryURL: outputDirectoryURL)
        let net = try NFKMLXRFDetr.network(variant: variant, classCount: classNames.count, weightsURL: weightsURL)
        let losses = try NFKMLXRFDetr.fineTune(
            net, batches: batches(images: images, detections: detections, masks: nil, options: options,
                                      configuration: net.config),
            trainable: options.freezesBackbone ? .allButTheBackbone : .everything, learningRate: options.learningRate,
            steps: options.steps, clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            accumulationSteps: options.accumulationSteps, averagesWeights: options.averagesWeights, seed: options.seed)
        try NFKMLXRFDetr.save(net, labels: classNames, toDirectory: outputDirectoryURL)
        return losses.map { NSNumber(value: $0) }
    }

    /// Fine-tunes a segmentation network and writes it to `outputDirectoryURL`, returning each step's loss.
    ///
    /// `masks` holds one mask per detection in the same order: an image, white on the object. The other
    /// parameters are the detector's.
    ///
    /// Blocking and minutes long; call it off the main and render threads. Introduced in InferKit 0.4.0.
    @objc(fineTuneWithSegmentationVariant:weightsURL:images:detections:masks:classNames:options:outputDirectoryURL:error:)
    public static func fineTune(segmentationVariant variant: NFKMLXRFDetrSegmentationVariant, weightsURL: URL?, images: [Any],
                                detections: [[NFKDetection]], masks: [[Any]], classNames: [String],
                                options: NFKMLXRFDetrFineTuneOptions, outputDirectoryURL: URL) throws -> [NSNumber] {
        try validate(images: images, detections: detections, masks: masks, classNames: classNames,
                     outputDirectoryURL: outputDirectoryURL)
        let net = try NFKMLXRFDetrSegmentation.network(variant: variant, classCount: classNames.count, weightsURL: weightsURL)
        let losses = try NFKMLXRFDetrSegmentation.fineTune(
            net, batches: batches(images: images, detections: detections, masks: masks, options: options,
                                      configuration: net.config),
            trainable: options.freezesBackbone ? .allButTheBackbone : .everything, learningRate: options.learningRate,
            steps: options.steps, clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            accumulationSteps: options.accumulationSteps, averagesWeights: options.averagesWeights, seed: options.seed)
        try NFKMLXRFDetrSegmentation.save(net, labels: classNames, toDirectory: outputDirectoryURL)
        return losses.map { NSNumber(value: $0) }
    }

    /// Refuses a set or a directory the run would fail on after it built the network.
    private static func validate(images: [Any], detections: [[NFKDetection]], masks: [[Any]]?, classNames: [String],
                                 outputDirectoryURL: URL) throws {
        guard !images.isEmpty, images.count == detections.count, masks.map({ $0.count == images.count }) ?? true else {
            throw NFKMLXError.trainingDataMismatch("a fine-tune reads one list of detections, and of masks, per image")
        }
        guard !classNames.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("a fine-tune names its classes")
        }
        try NFKMLXRFDetr.requireWritable(outputDirectoryURL)
    }

    /// Batches of the shuffled images. A batch is read at its step, so a long set holds one batch's pixels.
    private static func batches(images: [Any], detections: [[NFKDetection]], masks: [[Any]]?,
                                options: NFKMLXRFDetrFineTuneOptions,
                                configuration: NFKMLXRFDetrConfiguration) -> (Int) throws -> NFKMLXRFDetrBatch {
        let varies = options.variesImages, seed = options.seed, sides = configuration.trainingResolutions
        let sampler = NFKMLXBatchSampler(count: images.count, batchSize: max(options.batchSize, 1), seed: seed)
        return { step in
            let members = sampler.indices(forStep: step)
            var generator = NFKMLXSplitMix64(seed: seed ^ (UInt64(step) + 1) &* 0xD1B5_4A32_D192_ED03)
            let batch = try NFKMLXRFDetrBatch(images: members.map { images[$0] }, detections: members.map { detections[$0] },
                                              masks: masks.map { masks in members.map { masks[$0] } },
                                              resolution: configuration.inputResolution, seed: varies ? generator.next() : nil)
            return varies ? batch.scaled(to: sides[Int.random(in: 0 ..< sides.count, using: &generator)]) : batch
        }
    }
}
