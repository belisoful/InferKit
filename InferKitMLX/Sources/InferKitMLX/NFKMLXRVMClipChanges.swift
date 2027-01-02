//
//  NFKMLXRVMClipChanges.swift
//  InferKitMLX
//
//  What a seeded Robust Video Matting clip varies, as the reference's data sets do: the subject and the scene move over
//  the clip, and their colors, grain, focus, and pace change.
//
//  The reference is PeterL1n/RobustVideoMatting at 53d74c6, `dataset/augmentation.py` with the chances of `videomatte.py`,
//  `imagematte.py`, and `youtubevis.py`.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXRandom

/// How a change runs from the clip's first frame to its last: none of it at zero, all of it at one.
enum NFKClipEasing: CaseIterable {
    case back, bounce, circular, cubic, exponential, elastic, quadratic, quartic, quintic, sine

    enum Shape: CaseIterable {
        case into, out, both
    }

    /// The curve that starts slowly, at `t` in `0...1`.
    private func rise(_ t: Double) -> Double {
        switch self {
        case .back: return t * t * t - t * Foundation.sin(t * .pi)
        case .bounce: return 1 - Self.fall(1 - t)
        case .circular: return 1 - (1 - t * t).squareRoot()
        case .cubic: return t * t * t
        case .exponential: return t == 0 ? 0 : Foundation.pow(2, 10 * (t - 1))
        case .elastic: return Foundation.sin(6.5 * .pi * t) * Foundation.pow(2, 10 * (t - 1))
        case .quadratic: return t * t
        case .quartic: return t * t * t * t
        case .quintic: return t * t * t * t * t
        case .sine: return 1 - Foundation.cos(t * .pi / 2)
        }
    }

    /// A dropped ball's height below its start.
    private static func fall(_ t: Double) -> Double {
        if t < 4.0 / 11 { return 121 * t * t / 16 }
        if t < 8.0 / 11 { return 363.0 / 40 * t * t - 99.0 / 10 * t + 17.0 / 5 }
        if t < 9.0 / 10 { return 4356.0 / 361 * t * t - 35442.0 / 1805 * t + 16061.0 / 1805 }
        return 54.0 / 5 * t * t - 513.0 / 25 * t + 268.0 / 25
    }

    func callAsFunction(_ t: Double, _ shape: Shape) -> Double {
        switch shape {
        case .into: return rise(t)
        case .out: return 1 - rise(1 - t)
        case .both: return t < 0.5 ? rise(2 * t) / 2 : 1 - rise(2 - 2 * t) / 2
        }
    }

    /// The reference's draw for `count` frames: a straight line in a fifth of the clips, otherwise one of thirty curves or a
    /// sudden step.
    static func draw(frames count: Int, using generator: inout NFKMLXSplitMix64) -> [Double] {
        let places = (0 ..< count).map { count > 1 ? Double($0) / Double(count - 1) : 0 }
        if Double.random(in: 0 ..< 1, using: &generator) < 0.2 {
            return places
        }
        let curves = allCases.flatMap { curve in Shape.allCases.map { (curve, $0) } }
        let choice = Int.random(in: 0 ... curves.count, using: &generator)
        guard choice < curves.count else {
            return places.map { $0 < 0.5 ? 0 : 1 }
        }
        return places.map { curves[choice].0($0, curves[choice].1) }
    }
}

/// torchvision's changes to float pictures, `[T, H, W, C]` in `0...1`. A factor is one number or one for each frame.
enum NFKTensorPicture {

    private static func perFrame(_ values: [Double]) -> MLXArray {
        MLXArray(values.map { Float($0) }, [values.count, 1, 1, 1])
    }

    private static func blended(_ x: MLXArray, _ base: MLXArray, _ factors: [Double]) -> MLXArray {
        let share = perFrame(factors)
        return clip(share * x + (1 - share) * base, min: 0, max: 1)
    }

    static func gray(_ x: MLXArray) -> MLXArray {
        (x * MLXArray([Float(0.2989), 0.587, 0.114])).sum(axis: 3, keepDims: true)
    }

    static func brightness(_ x: MLXArray, _ factors: [Double]) -> MLXArray {
        blended(x, MLXArray(Float(0)), factors)
    }

    static func contrast(_ x: MLXArray, _ factors: [Double]) -> MLXArray {
        blended(x, gray(x).mean(axes: [1, 2, 3], keepDims: true), factors)
    }

    static func saturation(_ x: MLXArray, _ factors: [Double]) -> MLXArray {
        blended(x, gray(x), factors)
    }

    /// Turns the color circle by a share of itself, `-0.5 ... 0.5`.
    static func hue(_ x: MLXArray, _ turns: [Double]) -> MLXArray {
        let (red, green, blue) = (x[.ellipsis, 0 ..< 1], x[.ellipsis, 1 ..< 2], x[.ellipsis, 2 ..< 3])
        let most = x.max(axis: 3, keepDims: true), least = x.min(axis: 3, keepDims: true), range = most - least
        let one = MLXArray(Float(1)), flat = most .== least
        let strength = range / which(flat, one, most), divisor = which(flat, one, range)
        let (r, g, b) = ((most - red) / divisor, (most - green) / divisor, (most - blue) / divisor)
        let sextant = which(most .== red, b - g, which(most .== green, 2 + r - b, 4 + g - r))
        func wrapped(_ value: MLXArray) -> MLXArray { value - floor(value) }
        let turned = 6 * wrapped(wrapped(sextant / 6 + 1) + perFrame(turns))
        let whole = floor(turned), part = turned - whole
        let low = clip(most * (1 - strength), min: 0, max: 1), falling = clip(most * (1 - strength * part), min: 0, max: 1)
        let rising = clip(most * (1 - strength * (1 - part)), min: 0, max: 1)
        let place = remainder(whole.asType(.int32), MLXArray(Int32(6)))
        func pick(_ choices: [MLXArray]) -> MLXArray {
            var result = choices[5]
            for index in 0 ..< 5 {
                result = which(place .== MLXArray(Int32(index)), choices[index], result)
            }
            return result
        }
        return concatenated([pick([most, falling, low, low, rising, most]), pick([rising, most, most, falling, low, low]),
                             pick([low, low, rising, most, most, falling])], axis: 3)
    }

    /// Weighs neighbors along one axis, which loses `taps.count - 1` places.
    private static func filtered(_ x: MLXArray, _ taps: [Float], axis: Int) -> MLXArray {
        let length = x.dim(axis) - taps.count + 1
        var total = MLXArray(Float(0))
        for (tap, weight) in taps.enumerated() {
            let part = axis == 1 ? x[0..., tap ..< tap + length] : x[0..., 0..., tap ..< tap + length]
            total = total + weight * part
        }
        return total
    }

    static func sharpness(_ x: MLXArray, _ factor: Double) -> MLXArray {
        let (height, width) = (x.dim(1), x.dim(2))
        guard height > 2, width > 2 else { return x }
        let around = filtered(filtered(x, [1, 1, 1], axis: 1), [1, 1, 1], axis: 2)
        let inside = (around + 4 * x[0..., 1 ..< height - 1, 1 ..< width - 1]) / 13
        let middle = concatenated([x[0..., 1 ..< height - 1, 0 ..< 1], inside, x[0..., 1 ..< height - 1, (width - 1)...]], axis: 2)
        let smooth = concatenated([x[0..., 0 ..< 1], middle, x[0..., (height - 1)...]], axis: 1)
        return blended(x, smooth, [Double](repeating: factor, count: x.dim(0)))
    }

    /// A Gaussian of `size` taps a side, an odd number, over the picture mirrored about its edge pixels.
    static func blurred(_ x: MLXArray, size: Int, deviation: Double) -> MLXArray {
        guard size > 1 else { return x }
        let reach = size / 2
        var bell: [Double] = []
        for offset in -reach ... reach {
            let distance: Double = Double(offset) / deviation
            bell.append(Foundation.exp(-0.5 * Foundation.pow(distance, 2)))
        }
        let total: Double = bell.reduce(0, +)
        let taps: [Float] = bell.map { Float($0 / total) }
        func padded(_ x: MLXArray, axis: Int) -> MLXArray {
            let last = x.dim(axis) - 1
            var places: [Int32] = []
            for place in -reach ... last + reach {
                let mirrored: Int = place > last ? 2 * last - place : abs(place)
                places.append(Int32(mirrored))
            }
            return x.take(MLXArray(places), axis: axis)
        }
        return filtered(padded(filtered(padded(x, axis: 1), taps, axis: 1), axis: 2), taps, axis: 2)
    }
}

/// How often a clip draws each change.
struct NFKRVMClipChanges {
    var subjectMotion = 0.3
    let sceneMotion = 0.3
    var noise = 0.1
    let color = 0.3
    var gray = 0.02
    var sharpness = 0.1
    let blur = 0.02
    let pause = 0.03

    /// The chances for footage of a moving subject.
    static let video = NFKRVMClipChanges()
    /// The chances for a still picture of the subject, which nearly always moves.
    static let still = NFKRVMClipChanges(subjectMotion: 0.95, noise: 0.05, gray: 0.03, sharpness: 0.05)

    typealias Pictures = [NFKPillowPicture]

    private struct Move {
        let degrees: Double, shift: (x: Double, y: Double), scale: Double, shear: (x: Double, y: Double)

        init(scales: ClosedRange<Double>, of picture: NFKPillowPicture, using generator: inout NFKMLXSplitMix64) {
            degrees = Double.random(in: -10 ... 10, using: &generator)
            let (across, down) = (0.1 * Double(picture.width), 0.1 * Double(picture.height))
            shift = (Double.random(in: -across ... across, using: &generator).rounded(),
                     Double.random(in: -down ... down, using: &generator).rounded())
            scale = Double.random(in: scales, using: &generator)
            shear = (Double.random(in: -5 ... 5, using: &generator), Double.random(in: -5 ... 5, using: &generator))
        }

        private init(degrees: Double, shift: (x: Double, y: Double), scale: Double, shear: (x: Double, y: Double)) {
            (self.degrees, self.shift, self.scale, self.shear) = (degrees, shift, scale, shear)
        }

        func toward(_ other: Move, _ share: Double) -> Move {
            func between(_ a: Double, _ b: Double) -> Double { a * (1 - share) + b * share }
            return Move(degrees: between(degrees, other.degrees),
                        shift: (between(shift.x, other.shift.x), between(shift.y, other.shift.y)),
                        scale: between(scale, other.scale),
                        shear: (between(shear.x, other.shear.x), between(shear.y, other.shear.y)))
        }

        func callAsFunction(_ picture: NFKPillowPicture) -> NFKPillowPicture {
            picture.moved(degrees: degrees, shift: shift, scale: scale, shear: shear)
        }
    }

    /// Moves clips together over their length.
    private func drift(_ clips: [Pictures], using generator: inout NFKMLXSplitMix64) -> [Pictures] {
        let first = Move(scales: 0.9 ... 1.1, of: clips[0][0], using: &generator)
        let last = Move(scales: 0.9 ... 1.1, of: clips[0][0], using: &generator)
        let shares = NFKClipEasing.draw(frames: clips[0].count, using: &generator)
        return clips.map { clip in zip(clip, shares).map { first.toward(last, $1)($0) } }
    }

    /// Moves the subject with its matte, and the scene: over the clip where drawn, and always by one amount for every frame,
    /// the subject smaller and the scene larger.
    func moved(subject: Pictures, matte: Pictures, scene: Pictures,
               using generator: inout NFKMLXSplitMix64) -> (subject: Pictures, matte: Pictures, scene: Pictures) {
        func draws(_ chance: Double) -> Bool { Double.random(in: 0 ..< 1, using: &generator) < chance }
        var (subject, matte, scene) = (subject, matte, scene)
        if draws(subjectMotion) {
            let moved = drift([subject, matte], using: &generator)
            (subject, matte) = (moved[0], moved[1])
        }
        if draws(sceneMotion / 2) {
            scene = drift([scene], using: &generator)[0]
        }
        if draws(sceneMotion / 2) {
            // The reference reads one shift in pixels for all three.
            let moved = drift([subject, matte, scene], using: &generator)
            (subject, matte, scene) = (moved[0], moved[1], moved[2])
        }
        let still = Move(scales: 0.5 ... 1, of: subject[0], using: &generator)
        let behind = Move(scales: 1 ... 1.5, of: scene[0], using: &generator)
        return (subject.map { still($0) }, matte.map { still($0) }, scene.map { behind($0) })
    }

    /// Changes the grain, the colors, the focus, and the pace of clips `[T, H, W, C]`.
    func varied(subject: MLXArray, matte: MLXArray, scene: MLXArray,
                using generator: inout NFKMLXSplitMix64) -> (subject: MLXArray, matte: MLXArray, scene: MLXArray) {
        func draws(_ chance: Double) -> Bool { Double.random(in: 0 ..< 1, using: &generator) < chance }
        var (subject, matte, scene) = (subject, matte, scene)
        if draws(noise) {
            let size = Double.random(in: 1 ..< 4, using: &generator), one = Bool.random(using: &generator)
            subject = grained(subject, size: size, monochrome: one, using: &generator)
            scene = grained(scene, size: size, monochrome: one, using: &generator)
        }
        if draws(color) {
            subject = recolored(subject, using: &generator)
        }
        if draws(color) {
            scene = recolored(scene, using: &generator)
        }
        if draws(gray) {
            subject = repeated(NFKTensorPicture.gray(subject), count: 3, axis: 3)
            scene = repeated(NFKTensorPicture.gray(scene), count: 3, axis: 3)
        }
        if draws(sharpness) {
            let factor = Double.random(in: 0 ..< 8, using: &generator)
            subject = NFKTensorPicture.sharpness(subject, factor)
            matte = NFKTensorPicture.sharpness(matte, factor)
            scene = NFKTensorPicture.sharpness(scene, factor)
        }
        if draws(blur / 3) {
            let moved = defocused([subject, matte], using: &generator)
            (subject, matte) = (moved[0], moved[1])
        }
        if draws(blur / 3) {
            scene = defocused([scene], using: &generator)[0]
        }
        if draws(blur / 3) {
            let moved = defocused([subject, matte, scene], using: &generator)
            (subject, matte, scene) = (moved[0], moved[1], moved[2])
        }
        if draws(pause), subject.dim(0) > 1 {
            let count = subject.dim(0), frame = Int.random(in: 0 ..< count - 1, using: &generator)
            let end = frame + Int.random(in: 0 ..< count - frame, using: &generator)
            let order = MLXArray((0 ..< count).map { Int32($0 > frame && $0 < end ? frame : $0) })
            (subject, matte, scene) = (subject.take(order, axis: 0), matte.take(order, axis: 0), scene.take(order, axis: 0))
        }
        return (subject, matte, scene)
    }

    private func grained(_ clip: MLXArray, size: Double, monochrome: Bool, using generator: inout NFKMLXSplitMix64) -> MLXArray {
        let (height, width) = (clip.dim(1), clip.dim(2))
        let rows = Int((Double(height) / size).rounded(.toNearestOrEven)), columns = Int((Double(width) / size).rounded(.toNearestOrEven))
        let level = Double.random(in: 0 ..< 1, using: &generator) * 0.2 / size
        let noise = Float(level) * MLXRandom.normal([clip.dim(0), rows, columns, monochrome ? 1 : 3],
                                                    key: MLXRandom.key(generator.next()))
        return MLX.clip(clip + NFKMLXResample.resizeBilinear(noise, height: height, width: width), min: 0, max: 1)
    }

    /// The reference moves the saturation by the brightness's own two ends.
    private func recolored(_ clip: MLXArray, using generator: inout NFKMLXSplitMix64) -> MLXArray {
        let ends = (MLXRandom.normal([8], key: MLXRandom.key(generator.next())) * 0.1).asArray(Float.self).map { Double($0) }
        let strength = Double.random(in: 0 ..< 1, using: &generator) * 0.2
        let shares = NFKClipEasing.draw(frames: clip.dim(0), using: &generator).map { $0 * strength }
        func between(_ index: Int) -> [Double] { shares.map { ends[index] * (1 - $0) + ends[index + 1] * $0 } }
        func factors(_ index: Int) -> [Double] { between(index).map { max(1 + $0, 0.1) } }
        var result = NFKTensorPicture.brightness(clip, factors(0))
        result = NFKTensorPicture.contrast(result, factors(2))
        result = NFKTensorPicture.saturation(result, factors(0))
        return NFKTensorPicture.hue(result, between(6).map { min(0.5, max(-0.5, $0 * 0.1)) })
    }

    private func defocused(_ clips: [MLXArray], using generator: inout NFKMLXSplitMix64) -> [MLXArray] {
        let first = Double.random(in: 0 ..< 10, using: &generator), last = Double.random(in: 0 ..< 10, using: &generator)
        let shares = NFKClipEasing.draw(frames: clips[0].dim(0), using: &generator)
        return clips.map { clip in
            let least = min(clip.dim(1), clip.dim(2))
            return concatenated(shares.enumerated().map { frame, share in
                let blur = max(first * (1 - share) + last * share, 0)
                let size = min(Int(blur * 2) | 1, 2 * (least / 2) - 1)
                return NFKTensorPicture.blurred(clip[frame ..< frame + 1], size: size, deviation: blur)
            }, axis: 0)
        }
    }
}
