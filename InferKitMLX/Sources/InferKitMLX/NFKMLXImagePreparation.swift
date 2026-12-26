//
//  NFKMLXImagePreparation.swift
//  InferKitMLX
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX

/// The resizes and paddings the published image pipelines apply around their networks, for the request
/// paths of the dense-prediction and restoration backends.
///
/// @discussion A bridged image is `[H, W, 3]` in `0...1`, each value an 8-bit level over 255. The
/// Pillow resizes work on those bytes through `NFKMLXPILResample`, so a backend hands its network the
/// integers the reference's `Image.resize` produces. The float resamplers are separable: one weight
/// matrix per axis, applied as two matrix products.
enum NFKMLXImagePreparation {

    // MARK: Bytes

    /// The 8-bit levels of a bridged `[H, W, C]` image in `0...1`, row-major.
    static func bytes(_ image: MLXArray) -> [UInt8] {
        let levels = clip((image * 255).round(), min: 0, max: 255).asType(.uint8)
        eval(levels)
        return levels.asArray(UInt8.self)
    }

    /// A bridged `[height, width, channels]` image in `0...1` from 8-bit levels.
    static func image(bytes: [UInt8], width: Int, height: Int, channels: Int = 3) -> MLXArray {
        MLXArray(bytes, [height, width, channels]).asType(.float32) / 255
    }

    /// A bridged `[H, W, 3]` image resized to `height` × `width` as Pillow's `Image.resize` resizes its
    /// bytes, or the image itself at its own size.
    static func pillowResized(_ image: MLXArray, height: Int, width: Int,
                              filter: NFKMLXPILResample.Filter,
                              precision: NFKMLXPILResample.Precision = .pil) -> MLXArray {
        let (sourceHeight, sourceWidth) = (image.dim(0), image.dim(1))
        guard sourceHeight != height || sourceWidth != width else {
            return image
        }
        let resized = NFKMLXPILResample.resampled(bytes(image), width: sourceWidth, height: sourceHeight,
                                                  toWidth: width, toHeight: height, filter: filter,
                                                  precision: precision)
        return self.image(bytes: resized, width: width, height: height)
    }

    /// One 8-bit plane resized to `toWidth` × `toHeight` as Pillow resizes an `L` image.
    static func pillowResized(plane: [UInt8], width: Int, height: Int, toWidth: Int, toHeight: Int,
                              filter: NFKMLXPILResample.Filter = .bilinear) -> [UInt8] {
        guard width != toWidth || height != toHeight else {
            return plane
        }
        var bands = [UInt8](repeating: 0, count: plane.count * 3)
        for index in plane.indices {
            bands[index * 3] = plane[index]
        }
        let resized = NFKMLXPILResample.resampled(bands, width: width, height: height, toWidth: toWidth,
                                                  toHeight: toHeight, filter: filter)
        return (0 ..< toWidth * toHeight).map { resized[$0 * 3] }
    }

    /// A map `[h, w, 1]` in `0...1` resized to `[height, width, 1]` as a reference resizes the 8-bit
    /// image it makes of the map, or the map itself at its own size.
    ///
    /// @discussion The references convert with a truncation (`astype(np.uint8)`, and Pillow's `F` to `L`
    /// conversion), so the levels are `floor(value · 255)`.
    static func pillowResized(map: MLXArray, height: Int, width: Int,
                              filter: NFKMLXPILResample.Filter) -> MLXArray {
        let (sourceHeight, sourceWidth) = (map.dim(0), map.dim(1))
        guard sourceHeight != height || sourceWidth != width else {
            return map
        }
        let levels = clip(floor(map * 255), min: 0, max: 255).asType(.uint8)
        eval(levels)
        let resized = pillowResized(plane: levels.asArray(UInt8.self), width: sourceWidth, height: sourceHeight,
                                    toWidth: width, toHeight: height, filter: filter)
        return image(bytes: resized, width: width, height: height, channels: 1)
    }

    // MARK: Padding

    /// How a padded position reads the image: `reflect` mirrors about the edge pixel without repeating
    /// it (PyTorch's `reflect`), `symmetric` mirrors and repeats it (NumPy's `symmetric`, and a
    /// concatenated flip), `edge` repeats the edge pixel, and `zero` reads zero.
    enum Border {
        case reflect, symmetric, edge, zero
    }

    /// `value` rounded up to a multiple of `multiple`.
    static func roundedUp(_ value: Int, toMultipleOf multiple: Int) -> Int {
        (value + multiple - 1) / multiple * multiple
    }

    /// The source index each of `count + before + after` padded positions reads, or -1 for zero.
    static func paddedIndices(count: Int, before: Int, after: Int, border: Border) -> [Int32] {
        (-before ..< count + after).map { position -> Int32 in
            guard position < 0 || position >= count else {
                return Int32(position)
            }
            switch border {
            case .zero:
                return -1
            case .edge:
                return Int32(min(max(position, 0), count - 1))
            case .reflect:
                guard count > 1 else { return 0 }
                let period = 2 * (count - 1)
                let folded = ((position % period) + period) % period
                return Int32(folded < count ? folded : period - folded)
            case .symmetric:
                let period = 2 * count
                let folded = ((position % period) + period) % period
                return Int32(folded < count ? folded : period - 1 - folded)
            }
        }
    }

    /// `x` `[N, H, W, C]` padded along its rows and columns. An axis with no padding is untouched.
    static func padded(_ x: MLXArray, top: Int = 0, bottom: Int = 0, left: Int = 0, right: Int = 0,
                       border: Border) -> MLXArray {
        guard top > 0 || bottom > 0 || left > 0 || right > 0 else {
            return x
        }
        if border == .zero {
            let widths = [IntOrPair((0, 0)), IntOrPair((top, bottom)), IntOrPair((left, right)), IntOrPair((0, 0))]
            return MLX.padded(x, widths: widths)
        }
        var result = x
        if top > 0 || bottom > 0 {
            let rows = paddedIndices(count: x.dim(1), before: top, after: bottom, border: border)
            result = result.take(MLXArray(rows), axis: 1)
        }
        if left > 0 || right > 0 {
            let columns = paddedIndices(count: x.dim(2), before: left, after: right, border: border)
            result = result.take(MLXArray(columns), axis: 2)
        }
        return result
    }

    /// `x` `[N, H, W, C]` padded on the bottom and right until each side is a multiple of `multiple`.
    static func paddedToMultiple(_ x: MLXArray, of multiple: Int, border: Border) -> MLXArray {
        let bottom = roundedUp(x.dim(1), toMultipleOf: multiple) - x.dim(1)
        let right = roundedUp(x.dim(2), toMultipleOf: multiple) - x.dim(2)
        return padded(x, bottom: bottom, right: right, border: border)
    }

    // MARK: Separable float resampling

    /// One axis of a separable resample: `outSize` rows of `inSize` weights, row-major.
    struct AxisWeights {
        let outSize: Int
        let inSize: Int
        var values: [Double]

        init(outSize: Int, inSize: Int) {
            self.outSize = outSize
            self.inSize = inSize
            values = [Double](repeating: 0, count: outSize * inSize)
        }

        /// Adds `weight` at `input`, an input past either end reading the edge.
        mutating func add(_ weight: Double, output: Int, input: Int) {
            values[output * inSize + min(max(input, 0), inSize - 1)] += weight
        }

        /// Adds `weight` at `input`, an input past either end reading zero.
        mutating func addInside(_ weight: Double, output: Int, input: Int) {
            guard input >= 0, input < inSize else {
                return
            }
            values[output * inSize + input] += weight
        }

        var matrix: MLXArray { MLXArray(values.map { Float($0) }, [outSize, inSize]) }
    }

    /// `x` `[N, H, W, C]` resampled by one weight matrix per axis, rows then columns.
    static func resampled(_ x: MLXArray, rows: AxisWeights, columns: AxisWeights) -> MLXArray {
        let channelsFirst = x.transposed(0, 3, 1, 2)                               // [N, C, H, W]
        let tall = matmul(rows.matrix, channelsFirst)                              // [N, C, H', W]
        let wide = matmul(tall, columns.matrix.transposed(1, 0))                   // [N, C, H', W']
        return wide.transposed(0, 2, 3, 1)
    }

    /// PyTorch's `F.interpolate(mode="area")`, which is adaptive average pooling: output `i` averages the
    /// inputs from `floor(i · in / out)` up to `ceil((i + 1) · in / out)`.
    static func areaWeights(from inSize: Int, to outSize: Int) -> AxisWeights {
        var weights = AxisWeights(outSize: outSize, inSize: inSize)
        for output in 0 ..< outSize {
            let start = output * inSize / outSize
            let end = ((output + 1) * inSize + outSize - 1) / outSize
            for input in start ..< end {
                weights.add(1 / Double(end - start), output: output, input: input)
            }
        }
        return weights
    }

    /// `x` `[N, H, W, C]` resized as `F.interpolate(mode="area")` resizes it.
    static func resizedByArea(_ x: MLXArray, height: Int, width: Int) -> MLXArray {
        guard x.dim(1) != height || x.dim(2) != width else {
            return x
        }
        return resampled(x, rows: areaWeights(from: x.dim(1), to: height),
                         columns: areaWeights(from: x.dim(2), to: width))
    }

    /// scikit-image's `transform.resize(mode="constant")` on one axis: a Gaussian of
    /// `sigma = (in / out − 1) / 2` on a reduction, its window cut at four sigmas and the image read as
    /// zero past its edges, then linear interpolation between pixel centers, which on an enlargement blends the
    /// border with that zero. scikit-image then holds the result inside the image's own range; the caller does.
    static func scikitResizeWeights(from inSize: Int, to outSize: Int) -> AxisWeights {
        var weights = AxisWeights(outSize: outSize, inSize: inSize)
        let factor = Double(inSize) / Double(outSize)
        let sigma = max(0, (factor - 1) / 2)
        let radius = sigma > 0 ? Int(4 * sigma + 0.5) : 0
        var kernel = (-radius ... radius).map { sigma > 0 ? exp(-0.5 * Double($0 * $0) / (sigma * sigma)) : 1 }
        let total = kernel.reduce(0, +)
        kernel = kernel.map { $0 / total }
        for output in 0 ..< outSize {
            let center = (Double(output) + 0.5) * factor - 0.5
            let low = Int(center.rounded(.down))
            let fraction = center - Double(low)
            let taps = [(low, 1 - fraction), (low + 1, fraction)]
            for (tap, share) in taps where share > 0 && tap >= 0 && tap < inSize {
                for (offset, value) in kernel.enumerated() {
                    weights.addInside(share * value, output: output, input: tap + offset - radius)
                }
            }
        }
        return weights
    }

    /// OpenCV's `INTER_AREA` for a shrinking axis: output `i` averages the source span
    /// `[i · scale, (i + 1) · scale)`, a partly covered pixel weighted by its covered fraction.
    static func openCVAreaWeights(from inSize: Int, to outSize: Int) -> AxisWeights {
        var weights = AxisWeights(outSize: outSize, inSize: inSize)
        let scale = Double(inSize) / Double(outSize)
        for output in 0 ..< outSize {
            let start = Double(output) * scale
            let end = start + scale
            let cell = min(scale, Double(inSize) - start)
            var first = Int(start.rounded(.up))
            var last = Int(end.rounded(.down))
            last = min(last, inSize - 1)
            first = min(first, last)
            if Double(first) - start > 1e-3 {
                weights.add((Double(first) - start) / cell, output: output, input: first - 1)
            }
            for input in first ..< last {
                weights.add(1 / cell, output: output, input: input)
            }
            if end - Double(last) > 1e-3 {
                weights.add(min(min(end - Double(last), 1), cell) / cell, output: output, input: last)
            }
        }
        return weights
    }

    /// A four-tap cubic convolution with half-pixel centers and replicated edges, no antialiasing:
    /// OpenCV's `INTER_CUBIC` at `a = -0.75`, which is also PyTorch's `bicubic` with
    /// `align_corners=False`.
    ///
    /// - Parameter scale: the input step per output pixel; nil reads `inSize / outSize`. PyTorch given a
    ///   `scale_factor` steps by its reciprocal instead.
    static func cubicWeights(from inSize: Int, to outSize: Int, a: Double = -0.75,
                             scale: Double? = nil) -> AxisWeights {
        var weights = AxisWeights(outSize: outSize, inSize: inSize)
        let scale = scale ?? Double(inSize) / Double(outSize)
        for output in 0 ..< outSize {
            let center = (Double(output) + 0.5) * scale - 0.5
            let base = Int(center.rounded(.down))
            let t = center - Double(base)
            let taps = [
                ((a * (t + 1) - 5 * a) * (t + 1) + 8 * a) * (t + 1) - 4 * a,
                ((a + 2) * t - (a + 3)) * t * t + 1,
                ((a + 2) * (1 - t) - (a + 3)) * (1 - t) * (1 - t) + 1,
            ]
            let last = 1 - taps[0] - taps[1] - taps[2]
            for (offset, tap) in (taps + [last]).enumerated() {
                weights.add(tap, output: output, input: base - 1 + offset)
            }
        }
        return weights
    }

    /// Linear interpolation between pixel centers with replicated edges and no antialiasing: OpenCV's
    /// `INTER_LINEAR`, which is also PyTorch's `bilinear` with `align_corners=False`.
    static func linearWeights(from inSize: Int, to outSize: Int) -> AxisWeights {
        var weights = AxisWeights(outSize: outSize, inSize: inSize)
        let scale = Double(inSize) / Double(outSize)
        for output in 0 ..< outSize {
            let center = (Double(output) + 0.5) * scale - 0.5
            let base = Int(center.rounded(.down))
            let t = center - Double(base)
            weights.add(1 - t, output: output, input: base)
            weights.add(t, output: output, input: base + 1)
        }
        return weights
    }

    /// An OpenCV interpolation flag. `area` is defined where neither side grows.
    enum OpenCVInterpolation {
        case area, cubic, linear

        func weights(from inSize: Int, to outSize: Int) -> AxisWeights {
            switch self {
            case .area: return NFKMLXImagePreparation.openCVAreaWeights(from: inSize, to: outSize)
            case .cubic: return NFKMLXImagePreparation.cubicWeights(from: inSize, to: outSize)
            case .linear: return NFKMLXImagePreparation.linearWeights(from: inSize, to: outSize)
            }
        }
    }

    /// A bridged `[H, W, 3]` image resized as OpenCV's `cv2.resize` resizes its bytes, rounded back to
    /// 8-bit levels.
    ///
    /// @discussion The sums run in floating point, where OpenCV's 8-bit path runs in fixed point, so a
    /// value can differ from OpenCV's by one level.
    static func openCVResized(_ image: MLXArray, height: Int, width: Int,
                              interpolation: OpenCVInterpolation) -> MLXArray {
        let (sourceHeight, sourceWidth) = (image.dim(0), image.dim(1))
        guard sourceHeight != height || sourceWidth != width else {
            return image
        }
        let resized = resampled(image.expandedDimensions(axis: 0),
                                rows: interpolation.weights(from: sourceHeight, to: height),
                                columns: interpolation.weights(from: sourceWidth, to: width))[0]
        return clip((resized * 255).round(), min: 0, max: 255) / 255
    }
}
