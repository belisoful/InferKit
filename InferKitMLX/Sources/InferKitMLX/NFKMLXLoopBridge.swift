//
//  NFKMLXLoopBridge.swift
//  InferKitMLX
//
//  A trained bridge that loops a hybrid decoder's core: the gated-workspace format of the published Qwen3.8-27B
//  bridge, read from its safetensors file and the JSON sidecar beside it.
//

import Foundation
import MLX
import MLXNN

/// The gated-workspace bridge (sidecar `version` 2, `mode` `gated_workspace`) over a hybrid decoder's core.
///
/// @discussion Pass 0 runs the stock core. Each later pass p of T starts from the entry gate over the prelude's
/// output `a` and the previous pass's core output `m`, and each core layer's input passes through that step's
/// mixer, which reads `m` too. The core layers carry a low-rank adapter conditioned on the pass, and the first
/// coda layers carry a plain one, each running only where T > 1. Every gate is an effective vector `base +
/// pass[p − 1] + remaining[T − 1 − p]`, both rows clamped to the tables. The entry and mixers run in float32 and
/// return the stream's type; the adapters run at the activation type. The layout and the forward are recorded in
/// `Docs/agent-reference/looped-depth-adapter-layout.md`.
final class NFKMLXGatedWorkspaceBridge: NFKMLXLoopBridge {

    /// The one-pass control: at T = 1 every adapter runs, the core's at a unit gate and the coda's as at T > 1,
    /// with no entry and no mixer. An evaluation compares it with the looped runs to tell the loop's effect from
    /// the adapters'. Off by default, where T = 1 is the stock decoder.
    var onePassControl = false

    /// The sidecar's facts the forward reads.
    struct Sidecar: Equatable {
        let core: Range<Int>
        /// The pass count the bridge was saved at, which a model loaded with it runs at by default.
        let passes: Int
        /// The most passes the bridge's tables were laid out for.
        let maximumPasses: Int
        /// A cap on the table rows a pass reads, where the sidecar states one.
        let passCap: Int?
        let loraScale: Float
        let codaLayers: Int

        /// Reads `ckpt.json` beside the weights.
        ///
        /// - Throws: `NFKMLXError.unsupportedConfiguration` for a format this forward does not compute: a version
        ///   other than 2, another mode or adapter target set, no pass conditioning, RMS-matched deltas, or
        ///   float32 adapters.
        init(_ json: [String: Any], name: String) throws {
            func refuse(_ reason: String) -> NFKMLXError {
                .unsupportedConfiguration("\(name) is a looped-depth bridge this loader does not read: \(reason)")
            }
            guard (json["version"] as? NSNumber)?.intValue == 2 else { throw refuse("its sidecar version is not 2") }
            guard let loop = json["loop_config"] as? [String: Any] else { throw refuse("its sidecar has no loop_config") }
            func integer(_ key: String) throws -> Int {
                guard let value = loop[key] as? NSNumber else { throw refuse("loop_config has no \(key)") }
                return value.intValue
            }
            func flag(_ key: String) -> Bool { (loop[key] as? NSNumber)?.boolValue ?? false }
            guard loop["mode"] as? String == "gated_workspace" else { throw refuse("its mode is not gated_workspace") }
            guard loop["lora_targets"] as? String == "routing_and_out" else {
                throw refuse("its adapter targets are not routing_and_out")
            }
            guard flag("per_pass_conditioning") else { throw refuse("it carries no pass conditioning") }
            guard !flag("delta_rms_match") else { throw refuse("its deltas are RMS-matched") }
            guard !flag("fp32_lora_eval") else { throw refuse("its adapters run in float32") }
            let start = try integer("core_start")
            let end = try integer("core_end")
            guard start < end else { throw refuse("its core \(start)..<\(end) is empty") }
            core = start ..< end
            passes = try integer("num_passes")
            maximumPasses = try integer("max_passes")
            guard passes >= 1, maximumPasses >= 2, passes <= maximumPasses else {
                throw refuse("its pass counts \(passes) of at most \(maximumPasses) are out of range")
            }
            passCap = ((json["T_max"] ?? loop["t_max"]) as? NSNumber)?.intValue
            let rank = try integer("lora_rank")
            guard rank > 0, let alpha = (loop["lora_alpha"] as? NSNumber)?.floatValue else {
                throw refuse("loop_config has no LoRA rank and alpha")
            }
            loraScale = alpha / Float(rank)
            codaLayers = try integer("coda_lora_layers")
        }
    }

    /// A core step's mixer.
    struct Mixer {
        let norm: MLXArray
        let down: MLXArray
        let up: MLXArray
        let gamma: Gate
        let kappa: Gate
    }

    /// A gate's base vector and its pass and remaining-pass tables.
    struct Gate {
        let base: MLXArray
        let pass: MLXArray
        let remaining: MLXArray

        func effective(_ slots: (pass: Int, remaining: Int)) -> MLXArray {
            base + pass[slots.pass] + remaining[slots.remaining]
        }
    }

    let sidecar: Sidecar
    private let stateNorm: MLXArray
    private let anchorNorm: MLXArray
    private let entryDown: MLXArray
    private let entryUp: MLXArray
    private let stateGate: Gate
    private let mixGate: Gate
    private let mixers: [Mixer]
    /// The rows of every pass table.
    let tableRows: Int

    private init(sidecar: Sidecar, arrays: [String: MLXArray], consumed: inout Set<String>) throws {
        func array(_ name: String) throws -> MLXArray {
            guard let value = arrays[name] else {
                throw NFKMLXError.unsupportedConfiguration("the looped-depth bridge has no tensor \(name)")
            }
            consumed.insert(name)
            return value.asType(.float32)
        }
        func gate(_ prefix: String, base: String, pass: String, remaining: String) throws -> Gate {
            Gate(base: try array(prefix + base), pass: try array(prefix + pass), remaining: try array(prefix + remaining))
        }
        self.sidecar = sidecar
        let entry = "workspace_entry."
        stateNorm = try array(entry + "norm_s.weight")
        anchorNorm = try array(entry + "norm_a.weight")
        entryDown = try array(entry + "entry_a")
        entryUp = try array(entry + "entry_b")
        stateGate = try gate(entry, base: "g_state_base", pass: "g_state_pass", remaining: "g_state_rem")
        mixGate = try gate(entry, base: "g_mix_base", pass: "g_mix_pass", remaining: "g_mix_rem")
        mixers = try (0 ..< sidecar.core.count).map { step in
            let prefix = "core_steps.\(step).mixer."
            return Mixer(norm: try array(prefix + "norm.weight"), down: try array(prefix + "mix_a"),
                         up: try array(prefix + "mix_b"),
                         gamma: try gate(prefix, base: "gamma", pass: "gamma_pass", remaining: "gamma_rem"),
                         kappa: try gate(prefix, base: "delta_kappa", pass: "dkappa_pass", remaining: "dkappa_rem"))
        }
        tableRows = stateGate.pass.dim(0)
        let hidden = stateNorm.dim(0)
        let tables = [stateGate, mixGate] + mixers.flatMap { [$0.gamma, $0.kappa] }
        guard tableRows == sidecar.maximumPasses - 1,
              tables.allSatisfy({ $0.pass.shape == [tableRows, hidden] && $0.remaining.shape == [tableRows, hidden] }),
              entryDown.dim(1) == 2 * hidden, entryUp.dim(0) == hidden else {
            throw NFKMLXError.unsupportedConfiguration(
                "the looped-depth bridge's tables do not have \(sidecar.maximumPasses - 1) rows of \(hidden) channels")
        }
    }

    func validate(_ depth: NFKMLXLoopedDepth) throws {
        guard depth.core == sidecar.core else {
            throw NFKMLXError.unsupportedConfiguration(
                "the decoder's looped-depth bridge was trained on core layers \(sidecar.core), not \(depth.core)")
        }
        guard depth.passes <= sidecar.maximumPasses else {
            throw NFKMLXError.unsupportedConfiguration(
                "the decoder's looped-depth bridge runs at most \(sidecar.maximumPasses) passes, not \(depth.passes)")
        }
    }

    /// The pass-table and remaining-pass-table rows pass `pass` of `passes` reads.
    func slots(pass: Int, passes: Int) -> (pass: Int, remaining: Int) {
        let last = Swift.min(tableRows, sidecar.passCap.map { Swift.max($0 - 1, 1) } ?? tableRows) - 1
        func clamped(_ row: Int) -> Int { Swift.min(Swift.max(row, 0), last) }
        return (clamped(pass - 1), clamped(passes - 1 - pass))
    }

    private static func rmsNorm(_ x: MLXArray, _ weight: MLXArray) -> MLXArray {
        x * rsqrt((x * x).mean(axis: -1, keepDims: true) + 1e-5) * weight
    }

    private static func rootMeanSquare(_ x: MLXArray) -> MLXArray {
        sqrt((x * x).mean(axis: -1, keepDims: true) + 1e-6)
    }

    func enter(anchor: MLXArray, previous: MLXArray, pass: Int, passes: Int) -> MLXArray {
        let slots = slots(pass: pass, passes: passes)
        let a = anchor.asType(.float32)
        let state = Self.rmsNorm(previous.asType(.float32), stateNorm)
        let normedAnchor = Self.rmsNorm(a, anchorNorm)
        let matched = state * (Self.rootMeanSquare(a) / Self.rootMeanSquare(state))
        let delta = matmul(matmul(concatenated([state, normedAnchor], axis: -1), entryDown.T), entryUp.T)
        let x = a + tanh(stateGate.effective(slots)) * (matched - a) + mixGate.effective(slots) * delta
        return x.asType(anchor.dtype)
    }

    func mix(_ x: MLXArray, step: Int, previous: MLXArray, pass: Int, passes: Int) -> MLXArray {
        let mixer = mixers[step]
        let slots = slots(pass: pass, passes: passes)
        let wide = x.asType(.float32)
        let delta = matmul(matmul(Self.rmsNorm(previous.asType(.float32), mixer.norm), mixer.down.T), mixer.up.T)
        return (wide + mixer.kappa.effective(slots) * wide + mixer.gamma.effective(slots) * delta).asType(x.dtype)
    }

    // MARK: Loading

    /// The projections the adapters reach in each layer kind, as the hybrid stack names its modules.
    private static let linearTargets = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_b", "linear_attn.in_proj_a",
                                        "linear_attn.out_proj", "mlp.up_proj", "mlp.down_proj"]
    private static let attentionTargets = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                                           "self_attn.o_proj", "mlp.up_proj", "mlp.down_proj"]

    /// Reads the bridge at `url` (its safetensors file, with the sidecar of the same name and a `.json`
    /// extension beside it), places its adapters beside `net`'s layers, and sets it on `net` with the depth it was
    /// saved at under per-loop caching, the caching it was trained with.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a sidecar this loader does not read, a core that does
    ///   not fit the stack, a missing or unread tensor, or a shape that does not match the layer it adapts; and
    ///   `NFKMLXError.loRANotApplicable` where an adapted layer cannot be replaced. Nothing on `net` changes
    ///   before every tensor is read and checked.
    @discardableResult
    static func attach(contentsOf url: URL, to net: NFKMLXHybridLanguageNet) throws -> NFKMLXGatedWorkspaceBridge {
        let name = url.lastPathComponent
        let sidecarURL = url.deletingPathExtension().appendingPathExtension("json")
        guard let data = try? Data(contentsOf: sidecarURL),
              let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NFKMLXError.unsupportedConfiguration("\(name) has no readable sidecar \(sidecarURL.lastPathComponent)")
        }
        let sidecar = try Sidecar(json, name: name)
        let configuration = net.configuration
        let depth = NFKMLXLoopedDepth(core: sidecar.core, passes: sidecar.passes, cacheMode: .perLoop)
        try depth.validate(layerCount: configuration.layerCount, period: configuration.layerPatternPeriod)
        guard sidecar.core.upperBound + sidecar.codaLayers <= configuration.layerCount else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(name) adapts \(sidecar.codaLayers) coda layers after layer \(sidecar.core.upperBound) of \(configuration.layerCount)")
        }
        let arrays = try MLX.loadArrays(url: url)
        var consumed = Set<String>()
        let bridge = try NFKMLXGatedWorkspaceBridge(sidecar: sidecar, arrays: arrays, consumed: &consumed)
        guard bridge.stateNorm.dim(0) == configuration.hiddenSize else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(name) is \(bridge.stateNorm.dim(0)) channels wide where the decoder is \(configuration.hiddenSize)")
        }
        let detours = try adapterDetours(arrays, sidecar: sidecar, bridge: bridge, net: net, consumed: &consumed)
        let unread = Set(arrays.keys).subtracting(consumed)
        guard unread.isEmpty else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(name) holds tensors this loader does not read: \(unread.sorted().prefix(4).joined(separator: ", "))")
        }
        try NFKMLXAdapterLayers.attach(detours, to: net)
        net.holdsAdapters = true
        net.loopBridge = bridge
        net.loopedDepth = depth
        return bridge
    }

    /// The bridge's adapters by layer path: pass-conditioned on the core layers, plain on the coda layers it adapts.
    private static func adapterDetours(_ arrays: [String: MLXArray], sidecar: Sidecar, bridge: NFKMLXGatedWorkspaceBridge,
                                       net: NFKMLXHybridLanguageNet,
                                       consumed: inout Set<String>) throws -> [String: [NFKMLXLowRankDetour]] {
        let layers = Dictionary(net.leafModules().flattened(), uniquingKeysWith: { first, _ in first })
        let activation = net.model.norm.weight.dtype
        var detours = [String: [NFKMLXLowRankDetour]]()
        func array(_ name: String) throws -> MLXArray {
            guard let value = arrays[name] else {
                throw NFKMLXError.unsupportedConfiguration("the looped-depth bridge has no tensor \(name)")
            }
            consumed.insert(name)
            return value
        }
        func place(_ prefix: String, layer index: Int,
                   gate: (_ target: String) throws -> () -> NFKMLXRankFactor) throws {
            let targets = net.configuration.layerTypes[index] == .fullAttention ? attentionTargets : linearTargets
            for target in targets {
                let path = "model.layers.\(index).\(target)"
                let down = try array("\(prefix)\(target).lora_a")
                let up = try array("\(prefix)\(target).lora_b")
                guard let (outputs, inputs) = geometry(of: layers[path]), down.dim(1) == inputs, up.dim(0) == outputs,
                      down.dim(0) == up.dim(1) else {
                    throw NFKMLXError.unsupportedConfiguration(
                        "the looped-depth bridge's \(prefix)\(target) does not fit \(path)")
                }
                detours[path, default: []].append(
                    NFKMLXLowRankDetour(down: down.asType(activation), up: up.asType(activation),
                                        scale: Double(sidecar.loraScale), adapter: -1, strength: 1,
                                        gate: try gate(target)))
            }
        }
        let core = sidecar.core
        for step in 0 ..< core.count {
            let prefix = "core_steps.\(step).layer."
            try place(prefix, layer: core.lowerBound + step) { target in
                let passTable = try array("\(prefix)\(target).pass_delta").asType(.float32)
                let remainingTable = try array("\(prefix)\(target).rem_delta").asType(.float32)
                return {
                    guard let position = NFKMLXLoopRun.position else { return bridge.onePassControl ? .unit : .off }
                    guard let pass = position.pass, pass > 0 else { return .off }
                    let slots = bridge.slots(pass: pass, passes: position.passes)
                    return .vector(1 + passTable[slots.pass] + remainingTable[slots.remaining])
                }
            }
        }
        for step in 0 ..< sidecar.codaLayers {
            try place("coda.\(step).", layer: core.upperBound + step) { _ in
                {
                    guard let position = NFKMLXLoopRun.position else { return bridge.onePassControl ? .unit : .off }
                    return position.pass == nil && position.passes > 1 ? .unit : .off
                }
            }
        }
        return detours
    }

    /// A linear layer's output and input widths, unpacking a quantized layer's input width.
    private static func geometry(of layer: Module?) -> (outputs: Int, inputs: Int)? {
        switch layer {
        case let quantized as QuantizedLinear:
            return (quantized.weight.dim(0), quantized.weight.dim(1) * 32 / quantized.bits)
        case let linear as Linear:
            return (linear.weight.dim(0), linear.weight.dim(1))
        default:
            return nil
        }
    }
}
