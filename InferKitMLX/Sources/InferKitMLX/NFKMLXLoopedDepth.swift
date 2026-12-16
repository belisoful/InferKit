//
//  NFKMLXLoopedDepth.swift
//  InferKitMLX
//
//  Looped (recurrent) depth: a decoder's core layers run more than once per token.
//

import Foundation
import MLX

/// How a looped decoder keeps the keys, values, and recurrent states of its repeated core passes.
/// Introduced in InferKit 0.4.0.
public enum NFKMLXLoopCacheMode: String, Sendable {
    /// Each core pass keeps its own cache: pass p of a token attends to pass p of the earlier tokens. The
    /// core's cache grows by one copy per extra pass.
    case perLoop = "per-loop"
    /// Each core layer keeps one cache, written by the last pass. The earlier passes read it and keep
    /// nothing, so the cache stays the size of a single pass at any pass count.
    case lastLoop = "last-loop"
}

/// The state a looped decoder's extrapolation contrasts the last core pass against.
/// Introduced in InferKit 0.4.0.
public enum NFKMLXLoopExtrapolationReference: String, Sendable {
    /// The core's output on the pass before the last.
    case previousPass = "previous"
    /// The core's output on the first pass.
    case firstPass = "first"
}

/// A decoder's looped depth: the core layers that repeat, how many times, how their caches are kept, and
/// the extrapolation applied where the core ends.
///
/// @discussion One token runs the prelude (the layers before `core`) once, the core `passes` times, and the
/// coda (the layers after `core`) once, so its effective depth is `layerCount + (passes - 1) · core.count`.
/// Every pass sees the same token positions. `passes` 1 is the stock decoder.
///
/// The extrapolation replaces the core's last output `m` with `m + ω · (m − r)`, rescaled per token to the
/// root mean square of `m`, where `r` is the reference pass's output and ω is `extrapolation`. It runs in
/// float32 and is skipped at ω 0 or a single pass. Introduced in InferKit 0.4.0.
public struct NFKMLXLoopedDepth: Sendable, Equatable {
    /// The layers that repeat, a contiguous range strictly inside the stack.
    public var core: Range<Int>
    /// How many times the core runs per token, at least 1.
    public var passes: Int
    /// How the repeated passes keep their caches.
    public var cacheMode: NFKMLXLoopCacheMode
    /// The extrapolation strength ω, 0 for none.
    public var extrapolation: Float
    /// The pass the extrapolation contrasts against.
    public var extrapolationReference: NFKMLXLoopExtrapolationReference

    public init(core: Range<Int>, passes: Int, cacheMode: NFKMLXLoopCacheMode = .lastLoop,
                extrapolation: Float = 0, extrapolationReference: NFKMLXLoopExtrapolationReference = .previousPass) {
        self.core = core
        self.passes = passes
        self.cacheMode = cacheMode
        self.extrapolation = extrapolation
        self.extrapolationReference = extrapolationReference
    }

    /// Throws unless the core lies strictly inside a stack of `layerCount` layers, starts and ends on a
    /// multiple of `period` (the length of the stack's repeating layer pattern), and runs at least once.
    public func validate(layerCount: Int, period: Int = 1) throws {
        guard passes >= 1 else {
            throw NFKMLXError.unsupportedConfiguration("a looped core runs at least once; \(passes) passes asked")
        }
        guard core.lowerBound > 0, core.upperBound < layerCount, !core.isEmpty else {
            throw NFKMLXError.unsupportedConfiguration(
                "the looped core \(core) must lie strictly inside the \(layerCount) layers, leaving a prelude and a coda")
        }
        guard period > 0, core.lowerBound % period == 0, core.upperBound % period == 0 else {
            throw NFKMLXError.unsupportedConfiguration(
                "the looped core \(core) must start and end on the stack's \(period)-layer pattern")
        }
    }

    /// Whether the decoder runs deeper than its stock stack.
    public var isLooped: Bool { passes > 1 }

    /// The layers one token visits.
    public func effectiveDepth(layerCount: Int) -> Int { layerCount + (passes - 1) * core.count }

    /// The cache slots a decoder of `layerCount` layers needs: one per layer, and under ``NFKMLXLoopCacheMode/perLoop``
    /// one more per core layer for each extra pass.
    public func slotCount(layerCount: Int) -> Int {
        cacheMode == .perLoop ? layerCount + (passes - 1) * core.count : layerCount
    }

    /// The cache slot `layer` reads and writes on core pass `pass`. Pass 0 and every layer outside the core use
    /// the layer's own slot; under ``NFKMLXLoopCacheMode/perLoop`` a later core pass takes the slots after the stack's.
    public func slot(layer: Int, pass: Int, layerCount: Int) -> Int {
        guard cacheMode == .perLoop, pass > 0, core.contains(layer) else {
            return layer
        }
        return layerCount + (pass - 1) * core.count + (layer - core.lowerBound)
    }

    /// The layer each slot of ``slotCount(layerCount:)`` belongs to.
    public func slotLayers(layerCount: Int) -> [Int] {
        let extra = cacheMode == .perLoop ? (1 ..< passes).flatMap { _ in Array(core) } : []
        return Array(0 ..< layerCount) + extra
    }

    /// Whether core pass `pass` keeps what it writes to the cache. Every pass keeps under
    /// ``NFKMLXLoopCacheMode/perLoop``; only the last does under ``NFKMLXLoopCacheMode/lastLoop``.
    public func keepsCache(pass: Int) -> Bool {
        cacheMode == .perLoop || pass == passes - 1
    }

    /// One token's pass through a stack of `layerCount` layers from `input`. `layer` runs layer `index` on its
    /// core pass `pass` (0 outside the core) and returns its output, or nil where a streamed read has failed,
    /// after which the state is carried through unchanged. Without a `bridge`, each core pass starts from the
    /// previous pass's output; with one, from the bridge's entry, and each core layer's input passes through
    /// the bridge's mixer first.
    func run(_ input: MLXArray, layerCount: Int, bridge: NFKMLXLoopBridge? = nil,
             layer: (_ index: Int, _ pass: Int, _ hidden: MLXArray) -> MLXArray?) -> MLXArray {
        var hidden = input
        for index in 0 ..< core.lowerBound {
            hidden = layer(index, 0, hidden) ?? hidden
        }
        let anchor = hidden
        var first: MLXArray?
        var previous: MLXArray?
        for pass in 0 ..< passes {
            let position = NFKMLXLoopRun.Position(pass: pass, passes: passes)
            let message = hidden
            if pass > 0 {
                previous = message
                if let bridge {
                    hidden = bridge.enter(anchor: anchor, previous: message, pass: pass, passes: passes)
                }
            }
            for index in core {
                if pass > 0, let bridge {
                    hidden = bridge.mix(hidden, step: index - core.lowerBound, previous: message, pass: pass,
                                        passes: passes)
                }
                hidden = NFKMLXLoopRun.$position.withValue(position) { layer(index, pass, hidden) } ?? hidden
            }
            if pass == 0 {
                first = hidden
            }
        }
        let reference = extrapolationReference == .firstPass ? first : previous
        if passes > 1, extrapolation != 0, let reference {
            hidden = Self.extrapolated(hidden, from: reference, strength: extrapolation)
        }
        let coda = NFKMLXLoopRun.Position(pass: nil, passes: passes)
        for index in core.upperBound ..< layerCount {
            hidden = NFKMLXLoopRun.$position.withValue(coda) { layer(index, 0, hidden) } ?? hidden
        }
        return hidden
    }

    /// `last + strength · (last − reference)`, rescaled per position to the root mean square of `last`, in
    /// float32 and returned in `last`'s type.
    static func extrapolated(_ last: MLXArray, from reference: MLXArray, strength: Float) -> MLXArray {
        let wide = last.asType(.float32)
        let pushed = wide + strength * (wide - reference.asType(.float32))
        func rms(_ x: MLXArray) -> MLXArray { sqrt((x * x).mean(axis: -1, keepDims: true) + 1e-6) }
        return (pushed * (rms(wide) / rms(pushed))).asType(last.dtype)
    }
}

/// The trained state carried between a looped decoder's core passes: the entry that forms each later pass's
/// input, and the mixer applied before each core layer on a later pass. Pass 0 runs the stock core, so a
/// bridge never sees it. Introduced in InferKit 0.4.0.
protocol NFKMLXLoopBridge: AnyObject {
    /// The input of core pass `pass` (1 or more) of `passes`, from the prelude's output `anchor` and the
    /// previous pass's core output `previous`.
    func enter(anchor: MLXArray, previous: MLXArray, pass: Int, passes: Int) -> MLXArray
    /// Core step `step`'s input `x` on pass `pass`, mixed with the previous pass's core output `previous`.
    func mix(_ x: MLXArray, step: Int, previous: MLXArray, pass: Int, passes: Int) -> MLXArray
    /// Throws unless the bridge runs at `depth`: its own core, at most the passes its tables cover.
    func validate(_ depth: NFKMLXLoopedDepth) throws
}

extension NFKMLXLoopedDepth {
    /// The request keys ``resolved(parameters:model:)`` reads, which a backend that runs looped decoders declares.
    static let parameterKeys: Set<String> = [
        NFKMLXGenerationParameterKey.loopCount, NFKMLXGenerationParameterKey.loopCore,
        NFKMLXGenerationParameterKey.loopCacheMode, NFKMLXGenerationParameterKey.loopExtrapolation,
        NFKMLXGenerationParameterKey.loopExtrapolationReference,
    ]

    /// The depth as a conversation's options signature records it: `start-endxT:mode:ω:reference`.
    /// Introduced in InferKit 0.4.0.
    public var signature: String {
        "\(core.lowerBound)-\(core.upperBound)x\(passes):\(cacheMode.rawValue):\(extrapolation):"
            + "\(extrapolationReference.rawValue)"
    }

    /// The depth a request runs at: `model`, the depth the model runs at where a request sets none, with each
    /// loop key of `parameters` replacing its field (``NFKMLXGenerationParameterKey/loopCount``,
    /// ``NFKMLXGenerationParameterKey/loopCore``, ``NFKMLXGenerationParameterKey/loopCacheMode``,
    /// ``NFKMLXGenerationParameterKey/loopExtrapolation``,
    /// ``NFKMLXGenerationParameterKey/loopExtrapolationReference``).
    ///
    /// @discussion A request that sets no loop key runs at `model`. A model without a depth has no core of
    /// its own, so a request that asks it for more than one pass names the core. The result is not checked
    /// against a stack; the caller validates it. Introduced in InferKit 0.4.0.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a value of the wrong type or out of range, or more
    ///   than one pass with no core.
    public static func resolved(parameters: [String: Any], model: NFKMLXLoopedDepth?) throws -> NFKMLXLoopedDepth? {
        typealias Key = NFKMLXGenerationParameterKey
        let passes = try integer(parameters[Key.loopCount], key: Key.loopCount).map { count in
            guard count >= 1 else {
                throw NFKMLXError.unsupportedConfiguration("\(Key.loopCount) takes a pass count of at least 1, not \(count)")
            }
            return count
        }
        let core = try parameters[Key.loopCore].map { try coreRange($0) }
        let cacheMode = try parameters[Key.loopCacheMode].map { value in
            guard let text = value as? String, let mode = NFKMLXLoopCacheMode(rawValue: text) else {
                throw NFKMLXError.unsupportedConfiguration("\(Key.loopCacheMode) takes \"per-loop\" or \"last-loop\"")
            }
            return mode
        }
        let extrapolation = try parameters[Key.loopExtrapolation].map { value in
            guard let number = value as? NSNumber, number.floatValue.isFinite else {
                throw NFKMLXError.unsupportedConfiguration("\(Key.loopExtrapolation) takes a finite number")
            }
            return number.floatValue
        }
        let reference = try parameters[Key.loopExtrapolationReference].map { value in
            guard let text = value as? String, let reference = NFKMLXLoopExtrapolationReference(rawValue: text) else {
                throw NFKMLXError.unsupportedConfiguration(
                    "\(Key.loopExtrapolationReference) takes \"previous\" or \"first\"")
            }
            return reference
        }
        guard passes != nil || core != nil || cacheMode != nil || extrapolation != nil || reference != nil else {
            return model
        }
        guard let resolvedCore = core ?? model?.core else {
            guard (passes ?? 1) > 1 else { return nil }
            throw NFKMLXError.unsupportedConfiguration(
                "the model has no looped core of its own; name the layers to repeat under \(Key.loopCore)")
        }
        var depth = model ?? NFKMLXLoopedDepth(core: resolvedCore, passes: 1)
        depth.core = resolvedCore
        depth.passes = passes ?? depth.passes
        depth.cacheMode = cacheMode ?? depth.cacheMode
        depth.extrapolation = extrapolation ?? depth.extrapolation
        depth.extrapolationReference = reference ?? depth.extrapolationReference
        return depth
    }

    private static func integer(_ value: Any?, key: String) throws -> Int? {
        guard let value else { return nil }
        guard let number = value as? NSNumber, Double(number.intValue) == number.doubleValue else {
            throw NFKMLXError.unsupportedConfiguration("\(key) takes an integer")
        }
        return number.intValue
    }

    /// The half-open layer range `"start-end"` names.
    private static func coreRange(_ value: Any) throws -> Range<Int> {
        let key = NFKMLXGenerationParameterKey.loopCore
        let bounds = (value as? String)?.split(separator: "-", omittingEmptySubsequences: false).map { Int($0) }
        guard let bounds, bounds.count == 2, let start = bounds[0], let end = bounds[1], start < end else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(key) takes the layers to repeat as \"start-end\", end excluded, such as \"24-40\"")
        }
        return start ..< end
    }
}

/// The looped depth a run sets for its own task.
///
/// @discussion A backend resolves each request's depth and runs the request inside `$depth.withValue(.some(depth))`;
/// a decoder's pass reads it over the depth set on the net, and `.some(nil)` runs the stock stack. The value is
/// task-local, so two runs of one decoder in flight at once each read their own.
enum NFKMLXLoopRun {
    @TaskLocal static var depth: NFKMLXLoopedDepth?? = nil

    /// Where a layer of a looped stack runs: on core pass `pass` of `passes`, or on the coda where `pass` is nil.
    struct Position: Sendable {
        let pass: Int?
        let passes: Int
    }

    /// The position of the layer a looped stack is running, which a bridge's pass-conditioned adapters read; nil
    /// outside a looped core or coda, including every layer of a single-pass stack.
    @TaskLocal static var position: Position?

    /// The depth a pass of a decoder set to `own` runs at: the run's where it sets one, else `own`, and nil where
    /// that depth runs a single pass.
    static func active(over own: NFKMLXLoopedDepth?) -> NFKMLXLoopedDepth? {
        let depth = Self.depth ?? own
        return depth?.isLooped == true ? depth : nil
    }
}
