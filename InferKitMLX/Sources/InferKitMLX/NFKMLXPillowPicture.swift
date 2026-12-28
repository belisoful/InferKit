//
//  NFKMLXPillowPicture.swift
//  InferKitMLX
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX

/// A picture in 8 bits under Pillow's arithmetic, in which the reference trainers' data sets vary their pictures.
///
/// @discussion A color change rounds each value toward zero, as Pillow's blend does, so two changes in a row differ from
/// their product.
struct NFKPillowPicture: Equatable {
    /// Row by row, the channels of a pixel side by side.
    var pixels: [UInt8]
    let width: Int
    let height: Int
    let channels: Int

    init(pixels: [UInt8], width: Int, height: Int, channels: Int) {
        precondition(pixels.count == width * height * channels, "a picture holds every pixel")
        self.pixels = pixels
        self.width = width
        self.height = height
        self.channels = channels
    }

    /// The nearest levels of `[H, W, C]` in `0...1`.
    init(_ tensor: MLXArray) {
        let levels = clip(floor(tensor.asType(.float32) * 255 + 0.5), min: 0, max: 255).asType(.uint8)
        self.init(pixels: levels.reshaped([-1]).asArray(UInt8.self), width: tensor.dim(1), height: tensor.dim(0),
                  channels: tensor.dim(2))
    }

    /// `[H, W, C]` in `0...1`.
    var tensor: MLXArray {
        MLXArray(pixels, [height, width, channels]).asType(.float32) / 255
    }

    // MARK: Color

    /// `Image.blend(base, self, factor)`: `base` at zero, the picture at one, and past it above.
    private func blended(over base: (Int) -> UInt8, _ factor: Float) -> NFKPillowPicture {
        guard factor != 1 else { return self }
        var result = self
        for index in pixels.indices {
            let from = Float(base(index)), step = Float(pixels[index]) - from
            result.pixels[index] = Self.level(from.addingProduct(factor, step))
        }
        return result
    }

    /// The level below a value, held to `0...255`.
    private static func level(_ value: Float) -> UInt8 {
        value <= 0 ? 0 : value >= 255 ? 255 : UInt8(value)
    }

    /// Each pixel's lightness, `convert("L")`.
    var lightness: [UInt8] {
        guard channels == 3 else { return pixels }
        return (0 ..< width * height).map { place in
            let (red, green, blue) = (Int(pixels[3 * place]), Int(pixels[3 * place + 1]), Int(pixels[3 * place + 2]))
            return UInt8((red * 19_595 + green * 38_470 + blue * 7_471 + 0x8000) >> 16)
        }
    }

    /// `ImageEnhance.Brightness`.
    func brightness(_ factor: Double) -> NFKPillowPicture {
        blended(over: { _ in 0 }, Float(factor))
    }

    /// `ImageEnhance.Contrast`, around the picture's mean lightness.
    func contrast(_ factor: Double) -> NFKPillowPicture {
        let light = lightness
        let mean = UInt8(Double(light.reduce(0) { $0 + Int($1) }) / Double(max(light.count, 1)) + 0.5)
        return blended(over: { _ in mean }, Float(factor))
    }

    /// `ImageEnhance.Color`.
    func saturation(_ factor: Double) -> NFKPillowPicture {
        let light = lightness, channels = channels
        return blended(over: { light[$0 / channels] }, Float(factor))
    }

    /// `ImageEnhance.Sharpness`: away from the picture smoothed by a kernel of three, whose border it keeps.
    func sharpness(_ factor: Double) -> NFKPillowPicture {
        let row = width * channels
        guard width > 2, height > 2 else { return self }
        var smooth = pixels
        for y in 1 ..< height - 1 {
            for x in channels ..< row - channels {
                let place = y * row + x
                var sum = 4 * Int(pixels[place])
                for line in [place - row, place, place + row] {
                    sum += Int(pixels[line - channels]) + Int(pixels[line]) + Int(pixels[line + channels])
                }
                smooth[place] = UInt8((2 * sum + 13) / 26)
            }
        }
        return blended(over: { smooth[$0] }, Float(factor))
    }

    /// torchvision's `adjust_hue`: a turn of the color circle, `-0.5 ... 0.5`, through Pillow's 8-bit HSV.
    func hue(_ turn: Double) -> NFKPillowPicture {
        guard channels == 3 else { return self }
        let shift = UInt8(truncatingIfNeeded: Int32(turn * 255))
        var result = self
        for place in stride(from: 0, to: pixels.count, by: 3) {
            let color = Self.hsv(pixels[place], pixels[place + 1], pixels[place + 2])
            let turned = Self.rgb(color.hue &+ shift, color.saturation, color.value)
            (result.pixels[place], result.pixels[place + 1], result.pixels[place + 2]) = turned
        }
        return result
    }

    private static func hsv(_ red: UInt8, _ green: UInt8, _ blue: UInt8) -> (hue: UInt8, saturation: UInt8, value: UInt8) {
        let most = max(red, green, blue), least = min(red, green, blue)
        guard most > least else { return (0, 0, most) }
        let range = Float(Int(most) - Int(least))
        func away(_ level: UInt8) -> Double { Double(Float(Int(most) - Int(level)) / range) }
        let sextant: Float
        if red == most {
            sextant = Float(away(blue) - away(green))
        } else if green == most {
            sextant = Float(2 + away(red) - away(blue))
        } else {
            sextant = Float(4 + away(green) - away(red))
        }
        let hue = Float(fmod(Double(sextant) / 6 + 1, 1)), saturation = range / Float(most)
        return (UInt8(clamping: Int(Double(hue) * 255)), UInt8(clamping: Int(Double(saturation) * 255)), most)
    }

    private static func rgb(_ hue: UInt8, _ saturation: UInt8, _ value: UInt8) -> (UInt8, UInt8, UInt8) {
        guard saturation > 0 else { return (value, value, value) }
        let sextant = Double(hue) * 6 / 255, whole = Foundation.floor(sextant)
        let part = Float(sextant - whole), strength = Float(Double(saturation) / 255)
        func faded(_ share: Double) -> UInt8 { UInt8(clamping: Int((Double(value) * share).rounded())) }
        let low = faded(1 - Double(strength)), falling = faded(1 - Double(strength * part))
        let rising = faded(1 - Double(strength) * (1 - Double(part)))
        switch Int(whole) % 6 {
        case 0: return (value, rising, low)
        case 1: return (falling, value, low)
        case 2: return (low, value, rising)
        case 3: return (low, falling, value)
        case 4: return (rising, low, value)
        default: return (value, low, falling)
        }
    }

    // MARK: Geometry

    /// How a moved picture reads between its pixels.
    enum Filter {
        case bilinear
        case bicubic
    }

    /// The picture mirrored left to right.
    func mirrored() -> NFKPillowPicture {
        var result = self
        for y in 0 ..< height {
            for x in 0 ..< width {
                let from = (y * width + width - 1 - x) * channels, to = (y * width + x) * channels
                for channel in 0 ..< channels {
                    result.pixels[to + channel] = pixels[from + channel]
                }
            }
        }
        return result
    }

    /// `Image.rotate`: a turn counterclockwise about the middle in degrees, black where nothing lands.
    func rotated(degrees: Double, filter: Filter = .bicubic) -> NFKPillowPicture {
        guard degrees != 0 else { return self }
        func exact(_ value: Double) -> Double { (value * 1e15).rounded(.toNearestOrEven) / 1e15 }
        let angle = -degrees * .pi / 180, (across, down) = (Double(width) / 2, Double(height) / 2)
        let cosine = exact(Foundation.cos(angle)), sine = exact(Foundation.sin(angle)), minus = exact(-Foundation.sin(angle))
        return transformed(by: [cosine, sine, across - cosine * across - sine * down,
                                minus, cosine, down - minus * across - cosine * down], filter: filter)
    }

    /// torchvision's `affine` about the middle: angles in degrees, a shift in pixels, black where nothing lands.
    func moved(degrees: Double, shift: (x: Double, y: Double), scale: Double, shear: (x: Double, y: Double)) -> NFKPillowPicture {
        let turn = degrees * .pi / 180, slantX = shear.x * .pi / 180, slantY = shear.y * .pi / 180
        let (across, down) = (Double(width) / 2, Double(height) / 2)
        let lean = Foundation.cos(slantY), slope = Foundation.tan(slantX)
        let a = Foundation.cos(turn - slantY) / lean, c = Foundation.sin(turn - slantY) / lean
        let b = -a * slope - Foundation.sin(turn), d = -c * slope + Foundation.cos(turn)
        let (xx, xy, yx, yy) = (d / scale, -b / scale, -c / scale, a / scale)
        let (left, up) = (-across - shift.x, -down - shift.y)
        return transformed(by: [xx, xy, xx * left + xy * up + across, yx, yy, yx * left + yy * up + down], filter: .bilinear)
    }

    /// `Image.transform(size, AFFINE, matrix)`: the matrix maps each result pixel's middle to where it reads.
    func transformed(by matrix: [Double], filter: Filter) -> NFKPillowPicture {
        var result = NFKPillowPicture(pixels: [UInt8](repeating: 0, count: pixels.count), width: width, height: height,
                                      channels: channels)
        for y in 0 ..< height {
            for x in 0 ..< width {
                let (column, row) = (Double(x) + 0.5, Double(y) + 0.5)
                let across = matrix[0] * column + matrix[1] * row + matrix[2]
                let down = matrix[3] * column + matrix[4] * row + matrix[5]
                guard across >= 0, across < Double(width), down >= 0, down < Double(height) else { continue }
                let place = (y * width + x) * channels
                for channel in 0 ..< channels {
                    let value = filter == .bilinear ? bilinear(across - 0.5, down - 0.5, channel)
                        : bicubic(across - 0.5, down - 0.5, channel)
                    result.pixels[place + channel] = value <= 0 ? 0 : value >= 255 ? 255 : UInt8(value)
                }
            }
        }
        return result
    }

    private func sample(_ x: Int, _ y: Int, _ channel: Int) -> Double {
        let column = min(max(x, 0), width - 1), row = min(max(y, 0), height - 1)
        return Double(pixels[(row * width + column) * channels + channel])
    }

    private func bilinear(_ x: Double, _ y: Double, _ channel: Int) -> Double {
        let left = Foundation.floor(x), top = Foundation.floor(y), across = x - left
        func line(_ row: Int) -> Double {
            let first = sample(Int(left), row, channel)
            return first + (sample(Int(left) + 1, row, channel) - first) * across
        }
        let upper = line(Int(top)), lower = Int(top) + 1 < height ? line(Int(top) + 1) : upper
        return upper + (lower - upper) * (y - top)
    }

    private func bicubic(_ x: Double, _ y: Double, _ channel: Int) -> Double {
        let left = Foundation.floor(x), top = Foundation.floor(y)
        func curve(_ a: Double, _ b: Double, _ c: Double, _ d: Double, _ t: Double) -> Double {
            let second = 2 * (a - b) + c - d, third = -a + b - c + d
            return b + t * (c - a + t * (second + t * third))
        }
        func line(_ row: Int) -> Double {
            let first = Int(left) - 1
            return curve(sample(first, row, channel), sample(first + 1, row, channel), sample(first + 2, row, channel),
                         sample(first + 3, row, channel), x - left)
        }
        // A row past the bottom repeats the row above it.
        var rows = [line(Int(top) - 1)]
        for row in Int(top) ... Int(top) + 2 {
            rows.append(row >= 0 && row < height ? line(row) : rows[rows.count - 1])
        }
        return curve(rows[0], rows[1], rows[2], rows[3], y - top)
    }
}

/// The color change torchvision's `ColorJitter` draws: four changes in a drawn order.
struct NFKColorJitter {
    enum Change: CaseIterable {
        case brightness, contrast, saturation, hue
    }

    /// The changes in the order they apply, each with its factor, or its turn for the hue.
    let changes: [(change: Change, amount: Double)]

    /// - Parameters:
    ///   - strength: how far the brightness, the contrast, and the saturation move from one, up to one.
    ///   - hue: the largest turn either way.
    init(strength: Double, hue: Double, using generator: inout NFKMLXSplitMix64) {
        changes = Change.allCases.shuffled(using: &generator).map { change in
            let range = change == .hue ? -hue ... hue : 1 - strength ... 1 + strength
            return (change, Double.random(in: range, using: &generator))
        }
    }

    func callAsFunction(_ picture: NFKPillowPicture) -> NFKPillowPicture {
        changes.reduce(picture) { picture, next in
            switch next.change {
            case .brightness: return picture.brightness(next.amount)
            case .contrast: return picture.contrast(next.amount)
            case .saturation: return picture.saturation(next.amount)
            case .hue: return picture.hue(next.amount)
            }
        }
    }
}
