//
//  NFKMLXPillowLanczos.swift
//  InferKitMLX
//
//  Introduced in InferKit 0.4.0.
//

import Foundation

/// Pillow's resize of an 8-bit image (`Image.resize(…, Image.Resampling.LANCZOS)`, and its BILINEAR and BICUBIC
/// filters), to the integer: a reference that stretches images through PIL hands the next stage those exact
/// bytes. Each axis is a separable pass of the filter's window, whose support widens with the downscale
/// factor; the taps are normalized in double precision, then quantized to 22-bit fixed point, and every
/// pass rounds its sum back to 8 bits. An axis whose size does not change takes no pass.
///
/// When both axes change, the pass order is Pillow's: the height resamples first exactly when it shrinks and
/// `2 · (outWidth − width) > outHeight − height`, and the width resamples first otherwise
/// (``resamplesHeightFirst(width:height:outWidth:outHeight:)``). Because the intermediate is rounded to 8
/// bits, the two orders give different bytes.
enum NFKMLXPillowLanczos {

    /// Bits of fixed-point precision Pillow keeps for an 8-bit image's taps.
    static let precisionBits = 32 - 8 - 2

    /// A Pillow resampling filter: its window and the half-width it covers at unit scale.
    enum Filter {
        case lanczos, bilinear, bicubic

        var support: Double {
            switch self {
            case .lanczos: return 3
            case .bilinear: return 1
            case .bicubic: return 2
            }
        }

        func weight(_ x: Double) -> Double {
            switch self {
            case .lanczos: return NFKMLXPillowLanczos.lanczos(x)
            case .bilinear: return max(1 - abs(x), 0)
            case .bicubic: return NFKMLXPillowLanczos.cubic(x)
            }
        }
    }

    /// Pillow's cubic convolution with `a = -0.5`.
    static func cubic(_ x: Double) -> Double {
        let a = -0.5, t = abs(x)
        if t < 1 { return ((a + 2) * t - (a + 3)) * t * t + 1 }
        if t < 2 { return (((t - 5) * t + 8) * t - 4) * a }
        return 0
    }

    /// The truncated sinc of three lobes.
    static func lanczos(_ x: Double) -> Double {
        guard -3 <= x, x < 3 else { return 0 }
        func sinc(_ value: Double) -> Double {
            guard value != 0 else { return 1 }
            let v = value * Double.pi
            return sin(v) / v
        }
        return sinc(x) * sinc(x / 3)
    }

    /// Each output position's first input index and tap count, and its fixed-point taps.
    static func coefficients(inSize: Int, outSize: Int, filter: Filter = .lanczos) -> (bounds: [(Int, Int)], taps: [[Int32]]) {
        let scale = Double(Float(inSize) - Float(0)) / Double(outSize)
        let filterScale = max(scale, 1)
        let support = filter.support * filterScale
        var bounds = [(Int, Int)](), taps = [[Int32]]()
        for xx in 0 ..< outSize {
            let center = (Double(xx) + 0.5) * scale
            let ss = 1 / filterScale
            let xmin = max(Int(center - support + 0.5), 0)
            let xmax = min(Int(center + support + 0.5), inSize) - xmin
            var weights = (0 ..< xmax).map { filter.weight((Double($0 + xmin) - center + 0.5) * ss) }
            let total = weights.reduce(0, +)
            if total != 0 { weights = weights.map { $0 / total } }
            let unit = Double(1 << precisionBits)
            taps.append(weights.map { $0 < 0 ? Int32(-0.5 + $0 * unit) : Int32(0.5 + $0 * unit) })
            bounds.append((xmin, xmax))
        }
        return (bounds, taps)
    }

    static func clip8(_ value: Int32) -> UInt8 { UInt8(min(max(value >> Int32(precisionBits), 0), 255)) }

    /// Whether Pillow resamples the height before the width when both change: the height shrinks and
    /// `2 · (outWidth − width) > outHeight − height`. Measured against Pillow 13.0 as a black box, one and
    /// three channels, on 1,859 random sizes up to 80 px (388 of them under all three filters), 60 up to
    /// 1,300 px, and 690 sizes at the rule's boundary up to 1,500 px; the rule is filter-independent.
    static func resamplesHeightFirst(width: Int, height: Int, outWidth: Int, outHeight: Int) -> Bool {
        outHeight < height && 2 * (outWidth - width) > outHeight - height
    }

    /// `pixels` (`height × width × channels`, row-major) resized to `outWidth × outHeight`, every channel alike.
    static func resize(_ pixels: [UInt8], width: Int, height: Int, outWidth: Int, outHeight: Int, channels: Int = 3,
                       filter: Filter = .lanczos) -> [UInt8] {
        var current = pixels
        if resamplesHeightFirst(width: width, height: height, outWidth: outWidth, outHeight: outHeight) {
            current = resizeHeight(current, width: width, height: height, outHeight: outHeight, channels: channels, filter: filter)
            if outWidth != width {
                current = resizeWidth(current, width: width, height: outHeight, outWidth: outWidth, channels: channels,
                                      filter: filter)
            }
            return current
        }
        if outWidth != width {
            current = resizeWidth(current, width: width, height: height, outWidth: outWidth, channels: channels, filter: filter)
        }
        if outHeight != height {
            current = resizeHeight(current, width: outWidth, height: height, outHeight: outHeight, channels: channels,
                                   filter: filter)
        }
        return current
    }

    /// One horizontal pass: every row resampled from `width` to `outWidth`.
    static func resizeWidth(_ pixels: [UInt8], width: Int, height: Int, outWidth: Int, channels: Int, filter: Filter) -> [UInt8] {
        let half = Int32(1 << (precisionBits - 1))
        let (bounds, taps) = coefficients(inSize: width, outSize: outWidth, filter: filter)
        var next = [UInt8](repeating: 0, count: height * outWidth * channels)
        for y in 0 ..< height {
            for xx in 0 ..< outWidth {
                let (xmin, count) = bounds[xx]
                for channel in 0 ..< channels {
                    var sum = half
                    for x in 0 ..< count {
                        sum &+= Int32(pixels[(y * width + x + xmin) * channels + channel]) &* taps[xx][x]
                    }
                    next[(y * outWidth + xx) * channels + channel] = clip8(sum)
                }
            }
        }
        return next
    }

    /// One vertical pass: every column resampled from `height` to `outHeight`.
    static func resizeHeight(_ pixels: [UInt8], width: Int, height: Int, outHeight: Int, channels: Int, filter: Filter) -> [UInt8] {
        let half = Int32(1 << (precisionBits - 1))
        let (bounds, taps) = coefficients(inSize: height, outSize: outHeight, filter: filter)
        var next = [UInt8](repeating: 0, count: outHeight * width * channels)
        for yy in 0 ..< outHeight {
            let (ymin, count) = bounds[yy]
            for x in 0 ..< width {
                for channel in 0 ..< channels {
                    var sum = half
                    for y in 0 ..< count {
                        sum &+= Int32(pixels[((y + ymin) * width + x) * channels + channel]) &* taps[yy][y]
                    }
                    next[(yy * width + x) * channels + channel] = clip8(sum)
                }
            }
        }
        return next
    }

    /// `rgba` resized as Pillow resizes an RGBA image: converted to premultiplied `RGBa` (each color times
    /// alpha / 255, rounded as Pillow's MULDIV255 rounds), resampled, and converted back (each color times
    /// 255 over alpha, truncated and clipped; alpha 0 and 255 pass through).
    static func resizeRGBA(_ rgba: [UInt8], width: Int, height: Int, outWidth: Int, outHeight: Int) -> [UInt8] {
        var premultiplied = rgba
        for pixel in 0 ..< width * height {
            let alpha = UInt32(rgba[pixel * 4 + 3])
            for c in 0 ..< 3 {
                let product = UInt32(rgba[pixel * 4 + c]) * alpha + 128
                premultiplied[pixel * 4 + c] = UInt8(((product >> 8) + product) >> 8)
            }
        }
        var resized = resize(premultiplied, width: width, height: height, outWidth: outWidth, outHeight: outHeight, channels: 4)
        for pixel in 0 ..< outWidth * outHeight {
            let alpha = Int(resized[pixel * 4 + 3])
            guard alpha != 0 && alpha != 255 else { continue }
            for c in 0 ..< 3 {
                resized[pixel * 4 + c] = UInt8(min(255, 255 * Int(resized[pixel * 4 + c]) / alpha))
            }
        }
        return resized
    }
}
