//
//  NFKMLXTripoSGPreparation.swift
//  InferKitMLX
//
//  TripoSG's image preparation (`scripts/image_process.py` `prepare_image` with a white background) and the
//  release's DINOv2 processor (transformers' `BitImageProcessor`), to the byte. The resamplers the reference
//  reaches through OpenCV and torchvision are here too: OpenCV's INTER_AREA and torchvision's antialiased
//  bilinear resize on float32.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX

/// OpenCV's `cv2.resize(…, interpolation: INTER_AREA)` downscale of an 8-bit image, to the byte.
///
/// Each output pixel averages the source pixels its footprint covers, weighted by the covered fraction.
/// - Both scales whole numbers (`1 / (outSize / inSize)` within `Double.ulpOfOne` of an integer) → each
///   output is a block sum: a 2 × 2 block rounds as `(sum + 2) >> 2`, any other block as
///   `sum · Float(1 / area)` rounded half to even.
/// - Otherwise → a horizontal pass into a float32 row, each output a fused multiply-add chain over its taps in
///   source order, then a vertical pass over those rows. In a row of `n = outWidth · channels` values, the
///   first `((n − 1) / 4) · 4` accumulate with a separately rounded product and sum and the rest with fused
///   multiply-adds; the sum rounds half to even and clamps to 0…255.
///
/// The rules were measured against opencv 5.1 as a black box: 1,460 fractional and 1,033 whole-number cases,
/// one, three and four channels.
enum NFKMLXAreaResample {

    /// The taps of one axis in output order, each output's taps in source order.
    static func taps(inSize: Int, outSize: Int) -> [[(source: Int, weight: Float)]] {
        let scale = 1 / (Double(outSize) / Double(inSize))
        return (0 ..< outSize).map { index in
            let start = Double(index) * scale, end = start + scale
            let cell = min(scale, Double(inSize) - start)
            let last = min(Int(end.rounded(.down)), inSize - 1)
            let first = min(Int(start.rounded(.up)), last)
            var row = [(source: Int, weight: Float)]()
            if Double(first) - start > 1e-3 {
                row.append((first - 1, Float((Double(first) - start) / cell)))
            }
            for source in first ..< last {
                row.append((source, Float(1 / cell)))
            }
            if end - Double(last) > 1e-3 {
                row.append((last, Float(min(min(end - Double(last), 1), cell) / cell)))
            }
            return row
        }
    }

    /// Whether a scale takes OpenCV's whole-number path, and its integer.
    static func wholeScale(inSize: Int, outSize: Int) -> Int? {
        let scale = 1 / (Double(outSize) / Double(inSize))
        let whole = scale.rounded()
        return abs(scale - whole) < Double.ulpOfOne ? Int(whole) : nil
    }

    /// `pixels` (`height × width × channels`, row-major) reduced to `outWidth × outHeight`, each side no
    /// larger than the source's.
    static func resized(_ pixels: [UInt8], width: Int, height: Int, channels: Int, outWidth: Int, outHeight: Int) -> [UInt8] {
        precondition(outWidth >= 1 && outHeight >= 1 && outWidth <= width && outHeight <= height)
        if let blockWidth = wholeScale(inSize: width, outSize: outWidth),
           let blockHeight = wholeScale(inSize: height, outSize: outHeight) {
            return blockAveraged(pixels, width: width, channels: channels, outWidth: outWidth, outHeight: outHeight,
                                 blockWidth: blockWidth, blockHeight: blockHeight)
        }
        let rowLength = outWidth * channels
        var rows = [Float](repeating: 0, count: height * rowLength)
        for (column, columnTaps) in taps(inSize: width, outSize: outWidth).enumerated() {
            for y in 0 ..< height {
                for channel in 0 ..< channels {
                    var sum: Float = 0
                    for tap in columnTaps {
                        sum = sum.addingProduct(Float(pixels[(y * width + tap.source) * channels + channel]), tap.weight)
                    }
                    rows[y * rowLength + column * channels + channel] = sum
                }
            }
        }
        // OpenCV's vector body covers the first `((n − 1) / 4) · 4` values of a row; its scalar tail fuses.
        let vectorEnd = (rowLength - 1) / 4 * 4
        var result = [UInt8](repeating: 0, count: outHeight * rowLength)
        for (row, rowTaps) in taps(inSize: height, outSize: outHeight).enumerated() {
            for element in 0 ..< rowLength {
                var sum = rows[rowTaps[0].source * rowLength + element] * rowTaps[0].weight
                for tap in rowTaps.dropFirst() {
                    let value = rows[tap.source * rowLength + element]
                    sum = element < vectorEnd ? sum + value * tap.weight : sum.addingProduct(value, tap.weight)
                }
                result[row * rowLength + element] = UInt8(min(max(sum.rounded(.toNearestOrEven), 0), 255))
            }
        }
        return result
    }

    private static func blockAveraged(_ pixels: [UInt8], width: Int, channels: Int, outWidth: Int, outHeight: Int,
                                      blockWidth: Int, blockHeight: Int) -> [UInt8] {
        let area = blockWidth * blockHeight
        let scale = 1 / Float(area)
        var result = [UInt8](repeating: 0, count: outHeight * outWidth * channels)
        for row in 0 ..< outHeight {
            for column in 0 ..< outWidth {
                for channel in 0 ..< channels {
                    var sum = 0
                    for dy in 0 ..< blockHeight {
                        for dx in 0 ..< blockWidth {
                            sum += Int(pixels[((row * blockHeight + dy) * width + column * blockWidth + dx) * channels + channel])
                        }
                    }
                    let value = area == 4 && blockWidth == 2 ? (sum + 2) >> 2
                        : Int(min(max((Float(sum) * scale).rounded(.toNearestOrEven), 0), 255))
                    result[(row * outWidth + column) * channels + channel] = UInt8(value)
                }
            }
        }
        return result
    }
}

/// torchvision's `Resize(…, antialias=True)` bilinear resize of float32 planes (`F.interpolate(mode="bilinear",
/// align_corners=False, antialias=True)` on the CPU), to the bit.
///
/// The width resamples first, then the height, each a separable pass of the triangle filter whose support
/// widens with the downscale factor. A tap's weight follows torch's mixed precision: the scale, center, and
/// inverse scale in float32; the filter argument `(Float(j) − center) + 0.5` with the half added in double
/// and the product with the inverse scale rounded to float32; the weights normalized by their float32 sum. An
/// output is a fused multiply-add chain over its taps in source order. Measured against torch 2.14.1 as a
/// black box: the weights of 95 axis sizes up to 2,000 (read through identity images) and 84 two-axis resizes.
enum NFKMLXAntialiasedBilinear {

    /// Each output position's first source index and its normalized weights.
    static func taps(inSize: Int, outSize: Int) -> [(start: Int, weights: [Float])] {
        let scale = Float(inSize) / Float(outSize)
        let support: Float = scale >= 1 ? scale : 1
        let inverseScale: Float = scale >= 1 ? 1 / scale : 1
        return (0 ..< outSize).map { index in
            let center = Float(Double(scale) * (Double(index) + 0.5))
            let start = max(Int(Double(center - support) + 0.5), 0)
            let count = min(Int(Double(center + support) + 0.5), inSize) - start
            var weights = [Float](), total: Float = 0
            for tap in 0 ..< max(count, 0) {
                let argument = Float((Double(Float(tap + start) - center) + 0.5) * Double(inverseScale))
                let weight: Float = abs(argument) < 1 ? 1 - abs(argument) : 0
                weights.append(weight)
                total += weight
            }
            if total != 0 {
                weights = weights.map { $0 / total }
            }
            return (start, weights)
        }
    }

    /// `planes` (`channels × height × width`) resized to `outWidth × outHeight`. An axis whose size does not
    /// change takes no pass; torch's pass at unit scale is the identity.
    static func resized(_ planes: [Float], channels: Int, width: Int, height: Int, outWidth: Int, outHeight: Int) -> [Float] {
        var current = planes
        if outWidth != width {
            let columnTaps = taps(inSize: width, outSize: outWidth)
            var next = [Float](repeating: 0, count: channels * height * outWidth)
            for row in 0 ..< channels * height {
                for (column, tap) in columnTaps.enumerated() {
                    next[row * outWidth + column] = chain(tap) { current[row * width + $0] }
                }
            }
            current = next
        }
        if outHeight != height {
            let rowTaps = taps(inSize: height, outSize: outHeight)
            var next = [Float](repeating: 0, count: channels * outHeight * outWidth)
            for channel in 0 ..< channels {
                let plane = channel * height * outWidth
                for (row, tap) in rowTaps.enumerated() {
                    for column in 0 ..< outWidth {
                        next[(channel * outHeight + row) * outWidth + column] = chain(tap) { current[plane + $0 * outWidth + column] }
                    }
                }
            }
            current = next
        }
        return current
    }

    private static func chain(_ tap: (start: Int, weights: [Float]), _ value: (Int) -> Float) -> Float {
        var sum = value(tap.start) * tap.weights[0]
        for index in 1 ..< tap.weights.count {
            sum = sum.addingProduct(value(tap.start + index), tap.weights[index])
        }
        return sum
    }
}

/// TripoSG's image preparation (`scripts/image_process.py` `prepare_image`, white background) and its DINOv2
/// processor.
///
/// ``prepare(rgba:width:height:mask:)`` follows `load_image`:
/// - A long side over 2,000 → OpenCV's INTER_AREA to `(Int(width · s), Int(height · s))`, `s = 2000 / long`.
/// - A valid alpha (at least 1 % of the pixels at 0…12 and 1 % at 244…255, OpenCV's 20-bin histogram) → the
///   soft alpha `a / 255` and the box of the pixels above 0.
/// - Otherwise the mask: the float RGB resized to 1024² (torchvision's antialiased bilinear), refused when
///   its maximum is below 1e-3; the network's probability; the probability resized back the same way,
///   min-max normalized, scaled by 255 and truncated; Otsu's threshold; 8-connected components of at most
///   200 pixels removed; the result is a binary alpha. The box is that of the component whose outer border
///   encloses the largest polygon area (OpenCV's `findContours` and `contourArea`; on a tie, the component
///   whose first pixel comes last in raster order).
/// - The composite `rgb · α + (1 − α)` in float32, cropped to the box and padded with white: when the box is
///   wider than tall, `L = R = Int(w · 0.1)` and `T = B = Int(L + (w − h) / 2)`; otherwise
///   `T = B = Int(h · 0.1)` and `L = R = Int(T + (h − w) / 2)`.
/// - Each value times 255, truncated to 8 bits.
enum NFKTripoSGImagePreparation {
    /// The longest side `load_image` keeps.
    static let longestSide = 2000
    /// The side the mask network reads.
    static let maskSide = 1024
    /// The largest 8-connected component the mask cleanup removes. The reference passes `min_size=200` to
    /// scikit-image 0.26's `remove_small_objects`, which removes components of at most that size (measured).
    static let removedComponentPixels = 200
    /// The processor's shortest edge and crop.
    static let dinoShortestEdge = 256
    static let dinoCrop = 224
    static let dinoMean: [Float] = [0.485, 0.456, 0.406]
    static let dinoDeviation: [Float] = [0.229, 0.224, 0.225]

    /// A box as OpenCV's `boundingRect` states it: the left column, top row, width, and height.
    struct Box: Equatable {
        let x: Int, y: Int, width: Int, height: Int
    }

    /// The prepared RGB8 image (`height × width × 3`, row-major) on white, from straight RGBA8 pixels.
    ///
    /// `mask` runs the mask network: it receives the 1024 × 1024 image (interleaved RGB in 0…1, as
    /// torchvision's resize forms it, before RMBG's `x − 0.5`) and returns its foreground probability
    /// (1024 × 1024). ``birefnetProbability(resized:model:)`` is BiRefNet's. An image without a valid alpha needs `mask`.
    static func prepare(rgba: [UInt8], width: Int, height: Int,
                        mask: (([Float]) throws -> [Float])?) throws -> (pixels: [UInt8], width: Int, height: Int) {
        guard width > 0, height > 0, rgba.count == width * height * 4 else { throw NFKMLXError.unsupportedInput }
        var image = rgba, w = width, h = height
        let scale = h > w ? Double(longestSide) / Double(h) : Double(longestSide) / Double(w)
        if scale < 1 {
            let (scaledWidth, scaledHeight) = (Int(Double(w) * scale), Int(Double(h) * scale))
            guard scaledWidth > 0, scaledHeight > 0 else { throw NFKMLXError.unsupportedInput }
            image = NFKMLXAreaResample.resized(image, width: w, height: h, channels: 4, outWidth: scaledWidth,
                                               outHeight: scaledHeight)
            (w, h) = (scaledWidth, scaledHeight)
        }
        var rgb = [UInt8](repeating: 0, count: w * h * 3), alphaBytes = [UInt8](repeating: 0, count: w * h)
        for pixel in 0 ..< w * h {
            rgb[pixel * 3] = image[pixel * 4]
            rgb[pixel * 3 + 1] = image[pixel * 4 + 1]
            rgb[pixel * 3 + 2] = image[pixel * 4 + 2]
            alphaBytes[pixel] = image[pixel * 4 + 3]
        }
        let alpha: [Float], box: Box
        if hasValidAlpha(alphaBytes) {
            alpha = alphaBytes.map { Float($0) / 255 }
            box = try foregroundBox(alphaBytes, width: w, height: h)
        } else {
            guard let mask else {
                throw NFKMLXError.unsupportedConfiguration("an image without a valid alpha needs the mask network")
            }
            let resized = try maskInput(rgb: rgb, width: w, height: h)
            let probability = try mask(resized)
            guard probability.count == maskSide * maskSide else {
                throw NFKMLXError.runtimeFailure("the mask network returned \(probability.count) values, not \(maskSide)²")
            }
            let cleaned = try cleanedMask(probability: probability, width: w, height: h)
            alpha = cleaned.mask.map { Float($0) }
            box = cleaned.box
        }
        return padded(rgb: rgb, alpha: alpha, width: w, box: box)
    }

    /// Whether `load_image` uses an image's alpha: at least 1 % of the pixels in the histogram's first bin
    /// (0…12) and 1 % in its last (244…255).
    static func hasValidAlpha(_ alpha: [UInt8]) -> Bool {
        let least = Double(alpha.count) * 0.01
        let low = alpha.reduce(0) { $0 + ($1 <= 12 ? 1 : 0) }
        let high = alpha.reduce(0) { $0 + ($1 >= 244 ? 1 : 0) }
        return Double(low) >= least && Double(high) >= least
    }

    /// The box of the pixels above 0.
    static func foregroundBox(_ alpha: [UInt8], width: Int, height: Int) throws -> Box {
        var minX = width, minY = height, maxX = -1, maxY = -1
        for y in 0 ..< height {
            for x in 0 ..< width where alpha[y * width + x] > 0 {
                minX = min(minX, x)
                maxX = max(maxX, x)
                minY = min(minY, y)
                maxY = max(maxY, y)
            }
        }
        guard maxX >= 0 else { throw NFKMLXError.unsupportedInput }
        return Box(x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1)
    }

    /// The mask network's input: RGB8 as float32 in 0…1, resized to 1024² by torchvision's antialiased
    /// bilinear, interleaved. Throws for a picture whose resized maximum is below 1e-3, as the reference
    /// refuses a pure black image.
    static func maskInput(rgb: [UInt8], width: Int, height: Int) throws -> [Float] {
        var planes = [Float](repeating: 0, count: 3 * width * height)
        for pixel in 0 ..< width * height {
            for channel in 0 ..< 3 {
                planes[channel * width * height + pixel] = Float(rgb[pixel * 3 + channel]) / 255
            }
        }
        let side = maskSide
        let resized = NFKMLXAntialiasedBilinear.resized(planes, channels: 3, width: width, height: height, outWidth: side,
                                                         outHeight: side)
        guard (resized.max() ?? 0) >= Float(1e-3) else { throw NFKMLXError.unsupportedInput }
        var interleaved = [Float](repeating: 0, count: resized.count)
        for pixel in 0 ..< side * side {
            for channel in 0 ..< 3 {
                interleaved[pixel * 3 + channel] = resized[channel * side * side + pixel]
            }
        }
        return interleaved
    }

    /// The probability (1024²) resized to `width × height` by torchvision's antialiased bilinear.
    static func probabilityResizedBack(_ probability: [Float], width: Int, height: Int) -> [Float] {
        NFKMLXAntialiasedBilinear.resized(probability, channels: 1, width: maskSide, height: maskSide, outWidth: width,
                                          outHeight: height)
    }

    /// The resized probability min-max normalized in float32, times 255, truncated to 8 bits.
    static func normalizedBytes(_ probability: [Float]) throws -> [UInt8] {
        guard let low = probability.min(), let high = probability.max(), high > low else {
            throw NFKMLXError.unsupportedInput
        }
        let range = high - low
        return probability.map { UInt8((($0 - low) / range) * 255) }
    }

    /// The binary alpha (`height × width`, 0 or 1) and its box from the network's probability: steps 5–10
    /// of `load_image`'s mask path.
    static func cleanedMask(probability: [Float], width: Int, height: Int) throws -> (mask: [UInt8], box: Box) {
        let bytes = try normalizedBytes(probabilityResizedBack(probability, width: width, height: height))
        let threshold = otsuThreshold(bytes)
        let binary = bytes.map { Int($0) > threshold ? UInt8(1) : 0 }
        let cleaned = removingSmallComponents(binary, width: width, height: height, largestRemoved: removedComponentPixels)
        guard let box = largestContourBox(cleaned, width: width, height: height) else { throw NFKMLXError.unsupportedInput }
        return (cleaned, box)
    }

    /// OpenCV's Otsu threshold of 8-bit values: the first level that maximizes the between-class variance
    /// `q₁ q₂ (μ₁ − μ₂)²`, computed in double with the class means updated level by level and the levels where
    /// either class weight is within float32 epsilon of 0 or 1 skipped. A value above the threshold is
    /// foreground. Measured against opencv 5.1 on 3,000 images, constant ones included.
    static func otsuThreshold(_ values: [UInt8]) -> Int {
        var histogram = [Int](repeating: 0, count: 256)
        for value in values {
            histogram[Int(value)] += 1
        }
        let scale = 1 / Double(values.count)
        var mean = 0.0
        for level in 0 ..< 256 {
            mean += Double(level) * Double(histogram[level])
        }
        mean *= scale
        let epsilon = Double(Float.ulpOfOne)
        var lowMean = 0.0, lowWeight = 0.0, best = 0.0, threshold = 0
        for level in 0 ..< 256 {
            let share = Double(histogram[level]) * scale
            lowMean *= lowWeight
            lowWeight += share
            let highWeight = 1 - lowWeight
            if min(lowWeight, highWeight) < epsilon || max(lowWeight, highWeight) > 1 - epsilon {
                continue
            }
            lowMean = (lowMean + Double(level) * share) / lowWeight
            let highMean = (mean - lowWeight * lowMean) / highWeight
            let variance = lowWeight * highWeight * (lowMean - highMean) * (lowMean - highMean)
            if variance > best {
                best = variance
                threshold = level
            }
        }
        return threshold
    }

    /// The 8-connected components of a binary mask (`height × width`, nonzero is foreground) in raster order
    /// of their first pixel, each as its pixel indices.
    static func components(_ mask: [UInt8], width: Int, height: Int) -> [[Int]] {
        var visited = [Bool](repeating: false, count: mask.count)
        var found = [[Int]]()
        for start in 0 ..< mask.count where mask[start] != 0 && !visited[start] {
            var pixels = [Int](), stack = [start]
            visited[start] = true
            while let pixel = stack.popLast() {
                pixels.append(pixel)
                let x = pixel % width, y = pixel / width
                for dy in -1 ... 1 {
                    for dx in -1 ... 1 {
                        let nx = x + dx, ny = y + dy
                        guard nx >= 0, nx < width, ny >= 0, ny < height else { continue }
                        let neighbor = ny * width + nx
                        if mask[neighbor] != 0 && !visited[neighbor] {
                            visited[neighbor] = true
                            stack.append(neighbor)
                        }
                    }
                }
            }
            found.append(pixels)
        }
        return found
    }

    /// The mask (0 or 1) with every 8-connected component of at most `largestRemoved` pixels cleared.
    static func removingSmallComponents(_ mask: [UInt8], width: Int, height: Int, largestRemoved: Int) -> [UInt8] {
        var cleaned = [UInt8](repeating: 0, count: mask.count)
        for component in components(mask, width: width, height: height) where component.count > largestRemoved {
            for pixel in component {
                cleaned[pixel] = 1
            }
        }
        return cleaned
    }

    /// The neighbors of a pixel clockwise from east, as (column, row) offsets with rows growing downward.
    private static let clockwise = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]

    /// The outer border of the component whose first pixel in raster order is `start`, as pixel (column, row)
    /// pairs in tracing order: Suzuki and Abe's border following with 8-connectivity, outside the image
    /// reading as background.
    static func outerBorder(_ mask: [UInt8], width: Int, height: Int, start: Int) -> [(Int, Int)] {
        func isForeground(_ point: (Int, Int)) -> Bool {
            point.0 >= 0 && point.0 < width && point.1 >= 0 && point.1 < height && mask[point.1 * width + point.0] != 0
        }
        func direction(from center: (Int, Int), to point: (Int, Int)) -> Int {
            clockwise.firstIndex { $0.0 == point.0 - center.0 && $0.1 == point.1 - center.1 }!
        }
        func neighbor(_ center: (Int, Int), _ index: Int) -> (Int, Int) {
            let offset = clockwise[(index % 8 + 8) % 8]
            return (center.0 + offset.0, center.1 + offset.1)
        }
        let origin = (start % width, start / width)
        let west = direction(from: origin, to: (origin.0 - 1, origin.1))
        guard let firstStep = (1 ... 8).first(where: { isForeground(neighbor(origin, west + $0)) }) else { return [origin] }
        let second = neighbor(origin, west + firstStep)
        var border = [(Int, Int)](), previous = second, current = origin
        while true {
            let back = direction(from: current, to: previous)
            let step = (1 ... 8).first { isForeground(neighbor(current, back - $0)) }!
            let next = neighbor(current, back - step)
            border.append(current)
            if next == origin && current == second {
                break
            }
            previous = current
            current = next
        }
        return border
    }

    /// Twice the shoelace area of a closed polygon, exact.
    static func doubledArea(_ polygon: [(Int, Int)]) -> Int {
        var sum = 0
        for index in polygon.indices {
            let a = polygon[index], b = polygon[(index + 1) % polygon.count]
            sum += a.0 * b.1 - b.0 * a.1
        }
        return abs(sum)
    }

    /// The box of the component whose outer border encloses the largest area, as `find_bounding_box` picks it;
    /// nil for an empty mask.
    static func largestContourBox(_ mask: [UInt8], width: Int, height: Int) -> Box? {
        var best: (area: Int, pixels: [Int])?
        // OpenCV lists the contours last-found first and Python's max keeps the first maximum, so a later
        // component wins a tie.
        for component in components(mask, width: width, height: height) {
            let area = doubledArea(outerBorder(mask, width: width, height: height, start: component[0]))
            if best == nil || area >= best!.area {
                best = (area, component)
            }
        }
        guard let pixels = best?.pixels else { return nil }
        let xs = pixels.map { $0 % width }, ys = pixels.map { $0 / width }
        let minX = xs.min()!, minY = ys.min()!
        return Box(x: minX, y: minY, width: xs.max()! - minX + 1, height: ys.max()! - minY + 1)
    }

    /// The composite on white, cropped to `box`, padded with white, and truncated to 8 bits.
    static func padded(rgb: [UInt8], alpha: [Float], width: Int, box: Box) -> (pixels: [UInt8], width: Int, height: Int) {
        let left: Int, top: Int
        if box.width > box.height {
            left = Int(Double(box.width) * 0.1)
            top = Int(Double(left) + Double(box.width - box.height) / 2)
        } else {
            top = Int(Double(box.height) * 0.1)
            left = Int(Double(top) + Double(box.height - box.width) / 2)
        }
        let outWidth = box.width + 2 * left, outHeight = box.height + 2 * top
        var pixels = [UInt8](repeating: 255, count: outWidth * outHeight * 3)
        for y in 0 ..< box.height {
            for x in 0 ..< box.width {
                let source = (y + box.y) * width + x + box.x
                let a = alpha[source]
                for channel in 0 ..< 3 {
                    let color = Float(rgb[source * 3 + channel]) / 255
                    let value = color * a + (1 - a)
                    pixels[((y + top) * outWidth + x + left) * 3 + channel] = UInt8(value * 255)
                }
            }
        }
        return (pixels, outWidth, outHeight)
    }

    /// BiRefNet's foreground probability (1024²) of the mask network's input: the input formed as
    /// `(x − 0.5) + 0.5` in float32, ImageNet normalization, and the sigmoid of the logit.
    ///
    /// @discussion The reference hands its mask network `x − 0.5` (RMBG's normalization), and the oracle's
    /// BiRefNet stand-in adds the half back. Below 0.25 that round trip lands on multiples of 2⁻²⁵, up to about
    /// 3e-8 from `x`, so the port forms the same values to match the mask seams bit for bit.
    static func birefnetProbability(resized: [Float], model: NFKMLXBiRefNetModel) -> [Float] {
        let side = NFKMLXBiRefNet.inputSize
        precondition(side == maskSide && resized.count == side * side * 3)
        let shifted = resized.map { ($0 - 0.5) + 0.5 }
        let mean = MLXArray([Float(0.485), 0.456, 0.406]), deviation = MLXArray([Float(0.229), 0.224, 0.225])
        let pixels = (MLXArray(shifted).reshaped([1, side, side, 3]) - mean) / deviation
        let probability = sigmoid(model.logit(pixels)).reshaped([side * side])
        eval(probability)
        return probability.asArray(Float.self)
    }

    /// The processor's resize target `(width, height)`: the shortest edge at 256, the long edge
    /// `Int(256 · long / short)`.
    static func dinoResizedSize(width: Int, height: Int) -> (width: Int, height: Int) {
        let short = min(width, height), long = max(width, height)
        let scaledLong = Int(Double(dinoShortestEdge * long) / Double(short))
        return width <= height ? (dinoShortestEdge, scaledLong) : (scaledLong, dinoShortestEdge)
    }

    /// The prepared RGB8 image resized as the processor resizes it: Pillow's bicubic to the shortest edge.
    static func dinoResized(rgb: [UInt8], width: Int, height: Int) -> (pixels: [UInt8], width: Int, height: Int) {
        let size = dinoResizedSize(width: width, height: height)
        let pixels = NFKMLXPillowLanczos.resize(rgb, width: width, height: height, outWidth: size.width, outHeight: size.height,
                                                filter: .bicubic)
        return (pixels, size.width, size.height)
    }

    /// The processor's pixel values (`224 × 224 × 3`, interleaved, float32): Pillow's bicubic to the shortest
    /// edge 256, the center crop (`(side − 224) / 2`, floored), `Float(Double(v) · (1 / 255))`, and
    /// `(x − mean) / std` in float32.
    static func dinoPixelValues(rgb: [UInt8], width: Int, height: Int) -> [Float] {
        let resized = dinoResized(rgb: rgb, width: width, height: height)
        let top = (resized.height - dinoCrop) / 2, left = (resized.width - dinoCrop) / 2
        var values = [Float](repeating: 0, count: dinoCrop * dinoCrop * 3)
        for y in 0 ..< dinoCrop {
            for x in 0 ..< dinoCrop {
                for channel in 0 ..< 3 {
                    let byte = resized.pixels[((y + top) * resized.width + x + left) * 3 + channel]
                    let rescaled = Float(Double(byte) * (1.0 / 255.0))
                    values[(y * dinoCrop + x) * 3 + channel] = (rescaled - dinoMean[channel]) / dinoDeviation[channel]
                }
            }
        }
        return values
    }

    /// The processor's pixel values as DINOv2's input, `[1, 224, 224, 3]` float32 (channels last).
    static func dinoPixels(rgb: [UInt8], width: Int, height: Int) -> MLXArray {
        MLXArray(dinoPixelValues(rgb: rgb, width: width, height: height)).reshaped([1, dinoCrop, dinoCrop, 3])
    }
}
