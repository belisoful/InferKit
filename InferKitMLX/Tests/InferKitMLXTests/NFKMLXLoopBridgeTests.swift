//
//  NFKMLXLoopBridgeTests.swift
//  InferKitMLXTests
//
//  The gated-workspace looped-depth bridge on a small hybrid decoder: a synthetic bridge laid out as the published
//  one is, read from a safetensors file and its sidecar.
//

import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXLoopBridgeTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    /// Three periods of four layers: a prelude 0..<4, a core 4..<8, and a coda 8..<12 whose first two layers the
    /// bridge adapts.
    private var small: NFKMLXHybridConfiguration {
        NFKMLXHybridConfiguration(hiddenSize: 64, layerCount: 12, intermediateSize: 128,
                                  vocabularySize: 256, headCount: 4, keyValueHeadCount: 2,
                                  headDimensions: 16, ropeTheta: 10_000, partialRotaryFactor: 0.25,
                                  gatesAttentionOutput: true,
                                  linearKeyHeadCount: 2, linearKeyHeadDimensions: 8,
                                  linearValueHeadCount: 4, linearValueHeadDimensions: 8,
                                  linearConvolutionKernel: 4, fullAttentionInterval: 4)
    }

    private let core = 4 ..< 8
    private let codaLayers = 2
    private let rows = 7

    private func net() -> NFKMLXHybridLanguageNet {
        let net = NFKMLXHybridLanguage.makeNet(small)
        eval(net)
        return net
    }

    private func tokens(_ count: Int, seed: Int) -> [Int] {
        (0 ..< count).map { ($0 * 37 + seed * 11 + 5) % 256 }
    }

    private func logits(_ net: NFKMLXHybridLanguageNet, _ sequence: [Int]) -> MLXArray {
        let logits = net(MLXArray(sequence.map(Int32.init)).reshaped([1, sequence.count]))
        eval(logits)
        return logits
    }

    private func worst(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a - b).max().item(Float.self)
    }

    private func targets(_ layer: Int) -> [String] {
        small.layerTypes[layer] == .fullAttention
            ? ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.up_proj", "mlp.down_proj"]
            : ["linear_attn.in_proj_qkv", "linear_attn.in_proj_b", "linear_attn.in_proj_a", "linear_attn.out_proj",
               "mlp.up_proj", "mlp.down_proj"]
    }

    /// The tensors of a bridge over `net`'s layers. `gates` scales the entry and mixer gates and `adapters` the
    /// adapters' up maps; 0 zeroes them.
    private func bridgeArrays(over net: NFKMLXHybridLanguageNet, gates: Float, adapters: Float,
                              seed: UInt64 = 1) -> [String: MLXArray] {
        let hidden = small.hiddenSize
        var key = MLXRandom.key(seed)
        func random(_ shape: [Int], _ scale: Float) -> MLXArray {
            let (next, used) = MLXRandom.split(key: key)
            key = next
            return MLXRandom.normal(shape, key: used) * scale
        }
        var arrays = [String: MLXArray]()
        let entry = "workspace_entry."
        arrays[entry + "norm_s.weight"] = 1 + random([hidden], 0.1)
        arrays[entry + "norm_a.weight"] = 1 + random([hidden], 0.1)
        arrays[entry + "entry_a"] = random([8, 2 * hidden], 0.1)
        arrays[entry + "entry_b"] = random([hidden, 8], 0.1)
        for name in ["g_state_base", "g_mix_base"] {
            arrays[entry + name] = random([hidden], gates)
        }
        for name in ["g_state_pass", "g_state_rem", "g_mix_pass", "g_mix_rem"] {
            arrays[entry + name] = random([rows, hidden], gates)
        }
        let layers = Dictionary(net.leafModules().flattened(), uniquingKeysWith: { first, _ in first })
        func adapter(_ prefix: String, layer: Int, conditioned: Bool) {
            for target in targets(layer) {
                let weight = (layers["model.layers.\(layer).\(target)"] as! Linear).weight
                arrays["\(prefix)\(target).lora_a"] = random([4, weight.dim(1)], 0.1)
                arrays["\(prefix)\(target).lora_b"] = random([weight.dim(0), 4], adapters)
                if conditioned {
                    arrays["\(prefix)\(target).pass_delta"] = random([rows, 4], 0.3)
                    arrays["\(prefix)\(target).rem_delta"] = random([rows, 4], 0.3)
                }
            }
        }
        for step in 0 ..< core.count {
            let mixer = "core_steps.\(step).mixer."
            arrays[mixer + "norm.weight"] = 1 + random([hidden], 0.1)
            arrays[mixer + "mix_a"] = random([8, hidden], 0.1)
            arrays[mixer + "mix_b"] = random([hidden, 8], 0.1)
            for name in ["gamma", "delta_kappa"] {
                arrays[mixer + name] = random([hidden], gates)
            }
            for name in ["gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"] {
                arrays[mixer + name] = random([rows, hidden], gates)
            }
            adapter("core_steps.\(step).layer.", layer: core.lowerBound + step, conditioned: true)
        }
        for step in 0 ..< codaLayers {
            adapter("coda.\(step).", layer: core.upperBound + step, conditioned: false)
        }
        return arrays
    }

    private func sidecar(passes: Int = 3, extra: [String: Any] = [:]) -> [String: Any] {
        var loop: [String: Any] = ["core_start": core.lowerBound, "core_end": core.upperBound, "num_passes": passes,
                                   "max_passes": rows + 1, "mode": "gated_workspace", "entry_rank": 8, "mixer_rank": 8,
                                   "lora_rank": 4, "lora_alpha": 8.0, "lora_targets": "routing_and_out",
                                   "coda_lora_rank": 4, "coda_lora_layers": codaLayers, "per_pass_conditioning": true,
                                   "fp32_lora_eval": false]
        loop.merge(extra) { $1 }
        return ["version": 2, "step": 1, "loop_config": loop]
    }

    private func write(_ arrays: [String: MLXArray], sidecar: [String: Any]) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("loop-bridge-\(UUID().uuidString)", isDirectory: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("ckpt.safetensors")
        try MLX.save(arrays: arrays, url: url)
        try JSONSerialization.data(withJSONObject: sidecar)
            .write(to: directory.appendingPathComponent("ckpt.json"))
        return url
    }

    @discardableResult
    private func attach(_ net: NFKMLXHybridLanguageNet, gates: Float, adapters: Float,
                        passes: Int = 3) throws -> NFKMLXGatedWorkspaceBridge {
        let url = try write(bridgeArrays(over: net, gates: gates, adapters: adapters), sidecar: sidecar(passes: passes))
        return try NFKMLXGatedWorkspaceBridge.attach(contentsOf: url, to: net)
    }

    // MARK: Loading

    func testTheBridgeSetsTheDepthItWasSavedAtUnderPerLoopCaching() throws {
        try requireMLXRuntime()
        let net = net()
        try attach(net, gates: 0.1, adapters: 0.1, passes: 3)
        XCTAssertEqual(net.loopedDepth, NFKMLXLoopedDepth(core: core, passes: 3, cacheMode: .perLoop))
        XCTAssertNotNil(net.loopBridge)
        XCTAssertTrue(net.holdsAdapters)
    }

    func testABridgeOfAnotherFormatOrWithAStrayOrMissingTensorIsRefusedAndChangesNothing() throws {
        try requireMLXRuntime()
        let net = net()
        let arrays = bridgeArrays(over: net, gates: 0.1, adapters: 0.1)
        var stray = arrays
        stray["workspace_entry.extra"] = MLXArray.zeros([4])
        var missing = arrays
        missing["coda.1.mlp.down_proj.lora_b"] = nil
        let refused: [([String: MLXArray], [String: Any])] = [
            (stray, sidecar()), (missing, sidecar()),
            (arrays, sidecar(extra: ["delta_rms_match": true])), (arrays, sidecar(extra: ["mode": "residual"])),
            (arrays, sidecar(extra: ["core_start": 5, "core_end": 9])),
        ]
        for (tensors, json) in refused {
            XCTAssertThrowsError(try NFKMLXGatedWorkspaceBridge.attach(contentsOf: try write(tensors, sidecar: json),
                                                                       to: net))
        }
        XCTAssertNil(net.loopBridge)
        XCTAssertNil(net.loopedDepth)
        XCTAssertFalse(net.leafModules().flattened().contains { $0.1 is NFKMLXAdaptedLinear })
    }

    func testABridgeRunsOnlyItsOwnCoreUpToItsPassLimit() throws {
        try requireMLXRuntime()
        let net = net()
        try attach(net, gates: 0.1, adapters: 0.1)
        XCTAssertNoThrow(try net.setLoopedDepth(NFKMLXLoopedDepth(core: core, passes: 8)))
        XCTAssertThrowsError(try net.setLoopedDepth(NFKMLXLoopedDepth(core: core, passes: 9)))
        XCTAssertThrowsError(try net.setLoopedDepth(NFKMLXLoopedDepth(core: 8 ..< 12, passes: 2)))
    }

    // MARK: The forward

    func testThePassSlotsClampToTheTablesAndToAStatedCap() throws {
        try requireMLXRuntime()
        let net = net()
        let bridge = try attach(net, gates: 0.1, adapters: 0.1)
        XCTAssertTrue(bridge.slots(pass: 1, passes: 2) == (0, 0))
        XCTAssertTrue(bridge.slots(pass: 1, passes: 3) == (0, 1))
        XCTAssertTrue(bridge.slots(pass: 2, passes: 3) == (1, 0))
        XCTAssertTrue(bridge.slots(pass: 1, passes: 9) == (0, 6))
        XCTAssertTrue(bridge.slots(pass: 8, passes: 9) == (6, 0))

        let capped = try NFKMLXGatedWorkspaceBridge.attach(
            contentsOf: try write(bridgeArrays(over: self.net(), gates: 0.1, adapters: 0.1),
                                  sidecar: sidecar().merging(["T_max": 4]) { $1 }),
            to: self.net())
        XCTAssertTrue(capped.slots(pass: 1, passes: 6) == (0, 2))
        XCTAssertTrue(capped.slots(pass: 5, passes: 6) == (2, 0))
    }

    // The entry and the mixer computed again from the layout's formulas.
    func testTheEntryAndTheMixerFollowTheLayout() throws {
        try requireMLXRuntime()
        let net = net()
        let arrays = bridgeArrays(over: net, gates: 0.3, adapters: 0.1)
        let bridge = try NFKMLXGatedWorkspaceBridge.attach(contentsOf: try write(arrays, sidecar: sidecar()), to: net)
        let anchor = MLXRandom.normal([1, 5, 64], key: MLXRandom.key(7))
        let previous = MLXRandom.normal([1, 5, 64], key: MLXRandom.key(8)) * 3
        func norm(_ x: MLXArray, _ weight: MLXArray) -> MLXArray {
            x / sqrt((x * x).mean(axis: -1, keepDims: true) + 1e-5) * weight
        }
        func rms(_ x: MLXArray) -> MLXArray { sqrt((x * x).mean(axis: -1, keepDims: true) + 1e-6) }
        func effective(_ base: String, _ pass: String, _ remaining: String, _ slots: (Int, Int)) -> MLXArray {
            arrays[base]! + arrays[pass]![slots.0] + arrays[remaining]![slots.1]
        }
        // Pass 2 of 3 reads pass row 1 and remaining row 0.
        let e = "workspace_entry."
        let state = norm(previous, arrays[e + "norm_s.weight"]!)
        let normedAnchor = norm(anchor, arrays[e + "norm_a.weight"]!)
        let delta = matmul(matmul(concatenated([state, normedAnchor], axis: -1), arrays[e + "entry_a"]!.T),
                           arrays[e + "entry_b"]!.T)
        let expectedEntry = anchor
            + tanh(effective(e + "g_state_base", e + "g_state_pass", e + "g_state_rem", (1, 0)))
                * (state * rms(anchor) / rms(state) - anchor)
            + effective(e + "g_mix_base", e + "g_mix_pass", e + "g_mix_rem", (1, 0)) * delta
        XCTAssertLessThan(worst(bridge.enter(anchor: anchor, previous: previous, pass: 2, passes: 3), expectedEntry), 1e-5)

        let m = "core_steps.2.mixer."
        let mixed = matmul(matmul(norm(previous, arrays[m + "norm.weight"]!), arrays[m + "mix_a"]!.T), arrays[m + "mix_b"]!.T)
        let expectedMix = anchor + effective(m + "delta_kappa", m + "dkappa_pass", m + "dkappa_rem", (1, 0)) * anchor
            + effective(m + "gamma", m + "gamma_pass", m + "gamma_rem", (1, 0)) * mixed
        XCTAssertLessThan(worst(bridge.mix(anchor, step: 2, previous: previous, pass: 2, passes: 3), expectedMix), 1e-5)
    }

    func testOnePassWithTheBridgeIsTheStockDecoder() throws {
        try requireMLXRuntime()
        let net = net()
        let sequence = tokens(40, seed: 2)
        let stock = logits(net, sequence)
        try attach(net, gates: 0.3, adapters: 0.3)
        try net.setLoopedDepth(NFKMLXLoopedDepth(core: core, passes: 1, cacheMode: .perLoop))
        XCTAssertEqual(worst(logits(net, sequence), stock), 0)
    }

    // With every gate and adapter at zero each later pass starts again from the anchor, so any depth gives the
    // single pass's logits.
    func testZeroGatesAndAdaptersGiveTheSinglePassAtAnyDepth() throws {
        try requireMLXRuntime()
        let net = net()
        let sequence = tokens(40, seed: 3)
        let stock = logits(net, sequence)
        try attach(net, gates: 0, adapters: 0, passes: 4)
        XCTAssertLessThan(worst(logits(net, sequence), stock), 1e-5)
    }

    func testTheCoreAdaptersRunOnLaterPassesAndTheCodaAdaptersOnlyWhenLooped() throws {
        try requireMLXRuntime()
        let net = net()
        try attach(net, gates: 0.1, adapters: 0.1)
        let layers = Dictionary(net.leafModules().flattened(), uniquingKeysWith: { first, _ in first })
        func gate(_ path: String) throws -> () -> NFKMLXRankFactor {
            let adapted = try XCTUnwrap(layers[path] as? NFKMLXAdaptedLinear, path)
            return try XCTUnwrap(adapted.detourList.detours.first?.gate)
        }
        func isOff(_ factor: NFKMLXRankFactor) -> Bool { if case .off = factor { return true } else { return false } }
        func isUnit(_ factor: NFKMLXRankFactor) -> Bool { if case .unit = factor { return true } else { return false } }
        let coreGate = try gate("model.layers.5.mlp.up_proj")
        let codaGate = try gate("model.layers.9.mlp.down_proj")
        XCTAssertNil(layers["model.layers.10.mlp.down_proj"] as? NFKMLXAdaptedLinear, "only the first two coda layers")
        XCTAssertTrue(isOff(coreGate()))
        XCTAssertTrue(isOff(codaGate()))
        typealias Position = NFKMLXLoopRun.Position
        XCTAssertTrue(isOff(NFKMLXLoopRun.$position.withValue(Position(pass: 0, passes: 3)) { coreGate() }))
        if case .vector(let factor) = NFKMLXLoopRun.$position.withValue(Position(pass: 1, passes: 3), operation: { coreGate() }) {
            XCTAssertEqual(factor.shape, [4])
        } else {
            XCTFail("a later pass conditions the core adapter")
        }
        XCTAssertTrue(isUnit(NFKMLXLoopRun.$position.withValue(Position(pass: nil, passes: 3)) { codaGate() }))
        XCTAssertTrue(isOff(NFKMLXLoopRun.$position.withValue(Position(pass: nil, passes: 1)) { codaGate() }))
    }

    // A batch of rows that share a prompt and then diverge gives each row what it gives alone, through a looped
    // per-loop cache: the benchmark samples its seeds as one batch.
    func testABatchGivesEachRowItsOwnLoopedDecode() throws {
        try requireMLXRuntime()
        let net = net()
        try attach(net, gates: 0.2, adapters: 0.2, passes: 3)
        let prompt = tokens(40, seed: 11)
        let following: [[Int32]] = [[3, 9], [17, 2], [250, 250]]
        func alone(_ row: [Int32]) -> [MLXArray] {
            let cache = NFKMLXHybridCache(configuration: small, loopedDepth: net.activeLoopedDepth)
            var steps = [net.prefill(prompt, cache: cache)]
            for token in row {
                steps.append(net.lastLogits(MLXArray([token]).reshaped([1, 1]), cache: cache)[0])
            }
            return steps
        }
        let cache = NFKMLXHybridCache(configuration: small, loopedDepth: net.activeLoopedDepth)
        let batch = broadcast(MLXArray(prompt.map(Int32.init)).reshaped([1, prompt.count]), to: [3, prompt.count])
        var batched = [net.lastLogits(batch, cache: cache)]
        for step in 0 ..< 2 {
            batched.append(net.lastLogits(MLXArray(following.map { $0[step] }).reshaped([3, 1]), cache: cache))
        }
        for (row, tokens) in following.enumerated() {
            for (step, expected) in alone(tokens).enumerated() {
                XCTAssertLessThan(worst(batched[step][row], expected.reshaped([-1])), 1e-4, "row \(row) step \(step)")
            }
        }
    }

    // The loop-count benchmark reads an answer part way through a reply, and the reply goes on as if it had not.
    func testABenchmarkProbeLeavesTheLoopedDecodeAsItWas() throws {
        try requireMLXRuntime()
        let net = net()
        try attach(net, gates: 0.2, adapters: 0.2, passes: 3)
        let prompt = tokens(40, seed: 12)
        func decoded(probes: Bool) -> [MLXArray] {
            let cache = NFKMLXHybridCache(configuration: small, loopedDepth: net.activeLoopedDepth)
            let batch = broadcast(MLXArray(prompt.map(Int32.init)).reshaped([1, prompt.count]), to: [2, prompt.count])
            var steps = [net.lastLogits(batch, cache: cache)]
            for next in [[3, 9], [17, 2]] as [[Int32]] {
                if probes {
                    let answers = NFKMLXLoopBenchmarkTests.probe(net, cache: cache, rows: 2, opening: [5, 6, 7], length: 4)
                    XCTAssertEqual(answers.map(\.count), [4, 4])
                }
                steps.append(net.lastLogits(MLXArray(next).reshaped([2, 1]), cache: cache))
            }
            XCTAssertEqual(cache.offset, prompt.count + 2)
            return steps
        }
        for (step, (probed, plain)) in zip(decoded(probes: true), decoded(probes: false)).enumerated() {
            XCTAssertLessThan(worst(probed, plain), 1e-4, "step \(step)")
        }
    }

    // The one-pass control runs every adapter at T = 1 and leaves the looped runs as they are.
    func testTheOnePassControlRunsEveryAdapterAtOnePassOnly() throws {
        try requireMLXRuntime()
        let net = net()
        let bridge = try attach(net, gates: 0.2, adapters: 0.2, passes: 3)
        let sequence = tokens(24, seed: 9)
        let looped = logits(net, sequence)
        try net.setLoopedDepth(NFKMLXLoopedDepth(core: core, passes: 1, cacheMode: .perLoop))
        let stock = logits(net, sequence)
        bridge.onePassControl = true
        let control = logits(net, sequence)
        XCTAssertGreaterThan(worst(control, stock), 1e-4, "the control's adapters change the one-pass logits")
        let layers = Dictionary(net.leafModules().flattened(), uniquingKeysWith: { first, _ in first })
        let coreGate = try XCTUnwrap((layers["model.layers.5.mlp.up_proj"] as? NFKMLXAdaptedLinear)?
            .detourList.detours.first?.gate)
        typealias Position = NFKMLXLoopRun.Position
        if case .unit = coreGate() {
        } else {
            XCTFail("the control runs the core adapter at a unit gate on a single-pass stack")
        }
        if case .off = NFKMLXLoopRun.$position.withValue(Position(pass: 0, passes: 3), operation: { coreGate() }) {
        } else {
            XCTFail("pass 0 of a looped run stays stock under the control")
        }
        try net.setLoopedDepth(NFKMLXLoopedDepth(core: core, passes: 3, cacheMode: .perLoop))
        XCTAssertEqual(worst(logits(net, sequence), looped), 0, "the control leaves a looped run unchanged")
    }

    // A per-loop cache through prefill and decode gives what the bridge's full-sequence forward gives.
    func testThePerLoopCacheGivesTheBridgedFullSequence() throws {
        try requireMLXRuntime()
        let net = net()
        try attach(net, gates: 0.2, adapters: 0.2, passes: 3)
        let sequence = tokens(150, seed: 5)
        let full = logits(net, sequence)
        let cache = NFKMLXHybridCache(configuration: small, loopedDepth: net.activeLoopedDepth)
        let prompt = Array(sequence[..<146])
        let prefilled = net.prefill(prompt, cache: cache, limit: 64)
        eval(prefilled)
        XCTAssertLessThan(worst(prefilled, full[0, 145]), 1e-4)
        for position in 146 ..< 150 {
            let step = net.lastLogits(MLXArray([Int32(sequence[position])]).reshaped([1, 1]), cache: cache)[0]
            eval(step)
            XCTAssertLessThan(worst(step, full[0, position]), 1e-4, "position \(position)")
        }
    }

    // MARK: The published Qwen3.8-27B bridge

    // A measurement of `sliderforthewin/Looped-Qwen3.8-27B` (`ckpt_final`), run where `IK_VAL_LOOPED_QWEN3_8_27B` names
    // its safetensors file and `IK_VAL_QWEN3_8_27B` the base release. It checks the file's structure, records the gate
    // statistics the tensors give, holds one pass with the bridge to the stock decoder exactly, holds each per-loop
    // reply's first token to the uncached forward at its pass count, and prints the logits' movement and a greedy reply
    // with its rate at each pass count and cache mode, the decoder at 4 bits. `IK_BENCH_LOOP_REPLY_TOKENS` sets the
    // reply's length (16 without it); the recorded rates and cache sizes are of 160.
    func testThePublishedQwen3_8_27BBridge() throws {
        try requireMLXRuntime()
        let environment = NFKMLXValidationConfig.environment
        guard let bridgePath = environment["IK_VAL_LOOPED_QWEN3_8_27B"], let release = environment["IK_VAL_QWEN3_8_27B"] else {
            throw XCTSkip("set IK_VAL_LOOPED_QWEN3_8_27B and IK_VAL_QWEN3_8_27B to measure the published bridge")
        }
        let bridgeURL = URL(fileURLWithPath: bridgePath)
        func line(_ text: String) { print("VALIDATION LOOP qwen3.8-27b \(text)") }

        try autoreleasepool {
            let arrays = try MLX.loadArrays(url: bridgeURL)
            XCTAssertEqual(arrays.count, 682)
            XCTAssertEqual(arrays.values.reduce(0) { $0 + $1.size }, 62_853_632)
            XCTAssertTrue(arrays.values.allSatisfy { $0.dtype == .float32 })
            let groups = ["workspace_entry.": 10, ".mixer.": 144, ".layer.": 384, "coda.": 144]
            for (marker, count) in groups {
                XCTAssertEqual(arrays.keys.filter { $0.contains(marker) || $0.hasPrefix(marker) }.count, count, marker)
            }
            func effective(_ base: String, _ pass: String, _ remaining: String) -> MLXArray {
                arrays[base]! + arrays[pass]![0] + arrays[remaining]![0]
            }
            let e = "workspace_entry."
            let state = abs(tanh(effective(e + "g_state_base", e + "g_state_pass", e + "g_state_rem")))
            let mix = abs(effective(e + "g_mix_base", e + "g_mix_pass", e + "g_mix_rem"))
            let gammas = (0 ..< 16).map { step -> MLXArray in
                let m = "core_steps.\(step).mixer."
                return abs(effective(m + "gamma", m + "gamma_pass", m + "gamma_rem")).mean()
            }
            let ups = arrays.filter { $0.key.hasSuffix(".lora_b") }.values.map { sqrt(($0 * $0).mean()) }
            line(String(format: "gates at slots (0, 0): |tanh g_state| mean %.6f max %.6f, |g_mix| mean %.6f, "
                        + "mixers' |gamma| mean %.6f; lora_b RMS mean %.6f",
                        state.mean().item(Float.self), state.max().item(Float.self), mix.mean().item(Float.self),
                        stacked(gammas).mean().item(Float.self), stacked(ups).mean().item(Float.self)))
        }
        MLX.Memory.clearCache()

        NFKMLXGPU.applyStandingLimits()
        let directory = URL(fileURLWithPath: release)
        let net = NFKMLXHybridLanguage.makeNet(
            try NFKMLXHybridLanguage.configuration(fromHuggingFace: directory.appendingPathComponent("config.json")))
        try NFKMLXHybridLanguage.loadQuantizedWeights(into: net, fromDirectory: directory, bits: 4, includeEmbeddings: true)
        try NFKMLXQuantization.quantize(module: net, bits: 4, groupSize: 64)
        eval(net)
        let tokenizer = try XCTUnwrap(NFKMLXLanguage.releaseTokenizer(inDirectory: directory))
        let prompt = "<|im_start|>user\nA train leaves at 3:40 pm and arrives at 6:15 pm. How many minutes is the trip?"
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n"
        let tokens = tokenizer.encode(prompt).map(\.intValue)
        let input = MLXArray(tokens.map(Int32.init)).reshaped([1, tokens.count])
        func lastLogits() -> MLXArray {
            let logits = net(input)[0, tokens.count - 1].asType(.float32)
            eval(logits)
            return logits
        }
        let stock = lastLogits()

        let bridge = try NFKMLXGatedWorkspaceBridge.attach(contentsOf: bridgeURL, to: net)
        XCTAssertEqual(bridge.sidecar.core, 24 ..< 40)
        XCTAssertEqual(bridge.sidecar.passes, 4)
        XCTAssertEqual(bridge.sidecar.maximumPasses, 8)
        XCTAssertEqual(net.loopedDepth, NFKMLXLoopedDepth(core: 24 ..< 40, passes: 4, cacheMode: .perLoop))
        try net.setLoopedDepth(NFKMLXLoopedDepth(core: 24 ..< 40, passes: 1, cacheMode: .perLoop))
        XCTAssertEqual(abs(lastLogits() - stock).max().item(Float.self), 0, "one pass with the bridge is the stock decoder")

        func cosine(_ a: MLXArray, _ b: MLXArray) -> Float {
            ((a * b).sum() / (sqrt((a * a).sum()) * sqrt((b * b).sum()))).item(Float.self)
        }
        let stockToken = stock.argMax().item(Int.self)
        var uncachedTokens = [1: stockToken]
        for passes in 2 ... 4 {
            try net.setLoopedDepth(NFKMLXLoopedDepth(core: 24 ..< 40, passes: passes, cacheMode: .perLoop))
            let looped = lastLogits()
            XCTAssertTrue(looped.max().item(Float.self).isFinite)
            let loopedToken = looped.argMax().item(Int.self)
            uncachedTokens[passes] = loopedToken
            line(String(format: "T=%d: last-position logits cosine to T=1 %.6f, top token %d (T=1 %d)", passes,
                        cosine(looped, stock), loopedToken, stockToken))
        }

        let replyLength = environment["IK_BENCH_LOOP_REPLY_TOKENS"].flatMap(Int.init) ?? 16
        let runs: [(Int, NFKMLXLoopCacheMode)] = [(1, .perLoop), (2, .perLoop), (3, .perLoop), (4, .perLoop), (3, .lastLoop)]
        for (passes, mode) in runs {
            let depth = NFKMLXLoopedDepth(core: 24 ..< 40, passes: passes, cacheMode: mode)
            try net.setLoopedDepth(depth)
            let cache = NFKMLXHybridCache(configuration: net.configuration, loopedDepth: net.activeLoopedDepth)
            var token = net.prefill(tokens, cache: cache).argMax()
            var reply = [Int]()
            let decoding = Date()
            for _ in 0 ..< replyLength {
                eval(token)
                reply.append(token.item(Int.self))
                token = net.lastLogits(token.reshaped([1, 1]), cache: cache)[0].argMax()
            }
            let seconds = Date().timeIntervalSince(decoding)
            if mode == .perLoop {
                XCTAssertEqual(reply.first, uncachedTokens[passes],
                               "T=\(passes): the per-loop prefill picks the uncached forward's token")
            }
            let text = tokenizer.decode(reply.map { NSNumber(value: $0) }).replacingOccurrences(of: "\n", with: " ")
            line(String(format: "T=%d %@: %.2f tokens/s over %d tokens, cache %.1f MiB, reply: ", passes, mode.rawValue,
                        Double(replyLength) / seconds, replyLength, Double(cache.allocatedBytes) / 1_048_576) + text)
            MLX.Memory.clearCache()
        }
    }
}
