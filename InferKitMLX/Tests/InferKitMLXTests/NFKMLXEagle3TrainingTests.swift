//
//  NFKMLXEagle3TrainingTests.swift
//  InferKitMLXTests
//

import XCTest
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXEagle3TrainingTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private let evenTokens = Array(stride(from: 0, to: NFKMLXLanguageConfiguration.tiny.vocabularySize, by: 2))

    /// A speculators `config.json` for a draft over the tiny target; with `parallelToken`, a P-EAGLE draft's.
    private func configurationJSON(layers: Int, normOutput: Bool = false, parallelToken: Int? = nil) throws -> Data {
        let tiny = NFKMLXLanguageConfiguration.tiny
        var config: [String: Any] = [
            "architectures": ["Eagle3Speculator"], "speculators_model_type": "eagle3",
            "norm_before_residual": true, "norm_output": normOutput, "eagle_aux_hidden_state_layer_ids": [0, 1, 2],
            "transformer_layer_config": [
                "model_type": "llama", "hidden_size": tiny.hiddenSize, "num_hidden_layers": layers,
                "num_attention_heads": tiny.headCount, "num_key_value_heads": tiny.keyValueHeadCount,
                "head_dim": tiny.headDimensions, "intermediate_size": tiny.intermediateSize,
                "vocab_size": tiny.vocabularySize, "rope_theta": tiny.ropeTheta, "rms_norm_eps": tiny.rmsEpsilon,
                "initializer_range": 0.1,
            ] as [String: Any],
        ]
        if let parallelToken {
            config["architectures"] = ["PEagleSpeculator"]
            config["speculators_model_type"] = "peagle"
            config["mask_token_id"] = parallelToken
        }
        return try JSONSerialization.data(withJSONObject: config)
    }

    private func tinyDraft(target: NFKMLXLanguageNet, layers: Int = 1, normOutput: Bool = false,
                           parallelToken: Int? = nil) throws -> NFKMLXEagle3Draft {
        try NFKMLXEagle3Draft.network(configurationJSON: configurationJSON(layers: layers, normOutput: normOutput,
                                                                           parallelToken: parallelToken),
                                      target: target, draftVocabulary: evenTokens)
    }

    private func relativeDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a - b).max().item(Float.self) / Swift.max(abs(b).max().item(Float.self), 1e-12)
    }

    /// Token ids `(i · stride + offset) mod 512` for i below `count`.
    private func sequence(count: Int, stride: Int, offset: Int) -> MLXArray {
        let ids: [Int32] = (0 ..< count).map { index in Int32((index * stride + offset) % 512) }
        return MLXArray(ids)
    }

    private func copied(_ x: MLXArray) -> MLXArray {
        let copy = x + 0
        eval(copy)
        return copy
    }

    func testTheUnrolledOpeningStepIsTheDraftsOwnPass() throws {
        try requireMLXRuntime()
        MLXRandom.seed(11)
        let target = NFKMLXLanguage.makeNet(.tiny)
        let draft = try tinyDraft(target: target, layers: 2)
        let tokens = MLXRandom.randInt(0 ..< 512, [1, 9]).asType(.int32)
        let states = MLXRandom.normal([1, 9, 3 * NFKMLXLanguageConfiguration.tiny.hiddenSize])
        let unrolled = draft.unrolledLogits(tokens: tokens, states: states, steps: 1)[0]
        let own = draft(tokens: tokens[0..., 1...], states: states[0..., 0 ..< 8], cache: draft.makeCache(window: nil))
        XCTAssertLessThan(relativeDifference(unrolled, own.logits), 1e-5)
    }

    // At step s, draft position i sees what a chained proposal s deep sees after an opening pass over
    // positions 0 through i: the opening keys up to i and its own key at each earlier depth.
    func testEachUnrolledStepIsAChainedProposal() throws {
        try requireMLXRuntime()
        MLXRandom.seed(12)
        let target = NFKMLXLanguage.makeNet(.tiny)
        for normOutput in [false, true] {
            let draft = try tinyDraft(target: target, layers: 2, normOutput: normOutput)
            let tokens = MLXRandom.randInt(0 ..< 512, [1, 9]).asType(.int32)
            let states = MLXRandom.normal([1, 9, 3 * NFKMLXLanguageConfiguration.tiny.hiddenSize])
            let unrolled = draft.unrolledLogits(tokens: tokens, states: states, steps: 3)
            let position = 4
            let cache = draft.makeCache(window: nil)
            let opening = draft(tokens: tokens[0..., 1 ..< (position + 2)], states: states[0..., 0 ..< (position + 1)],
                                cache: cache)
            XCTAssertLessThan(relativeDifference(unrolled[0][0, position], opening.logits[0, position]), 1e-5)
            var carried = opening.carried[0..., position ..< (position + 1)]
            for step in 1 ..< 3 {
                let token = tokens[0..., (position + 1 + step) ..< (position + 2 + step)]
                let chained = draft(tokens: token, states: carried, cache: cache)
                XCTAssertLessThan(relativeDifference(unrolled[step][0, position], chained.logits[0, 0]), 1e-5,
                                  "step \(step), norm_output \(normOutput)")
                carried = chained.carried
            }
        }
    }

    func testTheObjectiveIsTheMaskedForwardDivergenceOverTheSteps() throws {
        try requireMLXRuntime()
        MLXRandom.seed(13)
        let (length, vocabulary) = (3, 5)
        let target = MLXRandom.normal([1, length, vocabulary])
        let steps = [MLXRandom.normal([1, length, vocabulary]), MLXRandom.normal([1, length, vocabulary])]
        let mask = MLXArray([Float(1), 0, 1]).reshaped([1, length])
        let objective = NFKMLXEagle3Objective(steps: 2, stepLossDecay: 0.5)
        let loss = objective.loss(stepLogits: steps, targetLogits: target, lossMask: mask).item(Float.self)

        func probabilities(_ row: [Float]) -> [Double] {
            let peak = row.max()!
            let raised = row.map { Foundation.exp(Double($0 - peak)) }
            let total = raised.reduce(0, +)
            return raised.map { $0 / total }
        }
        let targetRows = target.asArray(Float.self), masked = [1.0, 0, 1]
        var expected = 0.0
        for (step, logits) in steps.enumerated() {
            let rows = logits.asArray(Float.self)
            for position in 0 ..< (length - step) {
                let p = probabilities(Array(targetRows[((position + step) * vocabulary)...].prefix(vocabulary)))
                let q = probabilities(Array(rows[(position * vocabulary)...].prefix(vocabulary)))
                let divergence = zip(p, q).map { $0 * Foundation.log($0 / $1) }.reduce(0, +)
                expected += masked[position + step] * divergence * Foundation.pow(0.5, Double(step))
            }
        }
        XCTAssertEqual(Double(loss), expected / Double(length), accuracy: 1e-6)
    }

    func testAFineTuneLowersTheLossAndTrainsOnlyItsParameters() throws {
        try requireMLXRuntime()
        MLXRandom.seed(14)
        let target = NFKMLXLanguage.makeNet(.tiny)
        eval(target)
        let draft = try tinyDraft(target: target)
        let embedding = copied(target.model.embedTokens.weight)
        let head = copied(draft.lmHead.weight)
        let fusion = copied(draft.fusion.weight)
        let query = copied(draft.firstLayer.attention.queryProjection.weight)
        let norm = copied(draft.norm.weight)
        let sequence = sequence(count: 16, stride: 7, offset: 3)
        let losses = try NFKMLXEagle3Draft.fineTune(draft, target: target, examples: { _ in (sequence, 4) }, steps: 16,
                                                    learningRate: 1e-2, seed: 1)
        XCTAssertEqual(losses.count, 16)
        XCTAssertLessThan(losses.last!, 0.5 * losses.first!)
        XCTAssertEqual(abs(target.model.embedTokens.weight - embedding).max().item(Float.self), 0, "the embedding is frozen")
        XCTAssertEqual(abs(draft.lmHead.weight - head).max().item(Float.self), 0, "the output projection is frozen")
        XCTAssertGreaterThan(abs(draft.fusion.weight - fusion).max().item(Float.self), 0)
        XCTAssertGreaterThan(abs(draft.firstLayer.attention.queryProjection.weight - query).max().item(Float.self), 0)
        XCTAssertGreaterThan(abs(draft.norm.weight - norm).max().item(Float.self), 0)
    }

    func testALayersOnlyFineTuneLeavesTheProjectionAndTheNorm() throws {
        try requireMLXRuntime()
        MLXRandom.seed(15)
        let target = NFKMLXLanguage.makeNet(.tiny)
        let draft = try tinyDraft(target: target)
        let fusion = copied(draft.fusion.weight)
        let norm = copied(draft.norm.weight)
        let query = copied(draft.firstLayer.attention.queryProjection.weight)
        let sequence = sequence(count: 12, stride: 5, offset: 1)
        try NFKMLXEagle3Draft.fineTune(draft, target: target, examples: { _ in (sequence, 0) }, steps: 2,
                                       trainable: .layers, learningRate: 1e-2, seed: 2)
        XCTAssertEqual(abs(draft.fusion.weight - fusion).max().item(Float.self), 0)
        XCTAssertEqual(abs(draft.norm.weight - norm).max().item(Float.self), 0)
        XCTAssertGreaterThan(abs(draft.firstLayer.attention.queryProjection.weight - query).max().item(Float.self), 0)
    }

    func testAFineTunedDraftSavesAsAReleaseItsLoaderReads() throws {
        try requireMLXRuntime()
        MLXRandom.seed(16)
        let target = NFKMLXLanguage.makeNet(.tiny)
        let draft = try tinyDraft(target: target, layers: 2)
        let sequence = sequence(count: 12, stride: 3, offset: 2)
        try NFKMLXEagle3Draft.fineTune(draft, target: target, examples: { _ in (sequence, 2) }, steps: 2, seed: 3)
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("eagle3-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try draft.save(to: directory)

        XCTAssertTrue(NFKMLXEagle3Draft.isRelease(at: directory))
        let stored = try NFKMLXWeights.loadCheckpoint(url: directory.appendingPathComponent("model.safetensors")).arrays
        XCTAssertNotNil(stored["layers.0.self_attn.q_proj.weight"])
        XCTAssertNotNil(stored["layers.1.mlp.down_proj.weight"])
        XCTAssertNil(stored["embed_tokens.weight"], "the target's embedding stays the target's")
        XCTAssertEqual(stored["t2d"]?.asArray(Bool.self).filter { $0 }.count, evenTokens.count)
        let loaded = try NFKMLXEagle3Draft.load(directoryURL: directory, precision: .float32, target: target)
        XCTAssertEqual(loaded.configuration.draftVocabularySize, evenTokens.count)
        XCTAssertEqual(loaded.vocabulary.targetIds.asArray(Int32.self), evenTokens.map { Int32($0) })
        let tokens = MLXArray((0 ..< 9).map { Int32($0 * 11 % 512) }).reshaped([1, 9])
        let states = MLXRandom.normal([1, 9, 3 * NFKMLXLanguageConfiguration.tiny.hiddenSize])
        for (ours, reloaded) in zip(draft.unrolledLogits(tokens: tokens, states: states, steps: 2),
                                    loaded.unrolledLogits(tokens: tokens, states: states, steps: 2)) {
            XCTAssertLessThan(relativeDifference(reloaded, ours), 1e-6)
        }
    }

    // MARK: - P-EAGLE

    func testTheParallelPassOfOneRolloutIsTheDraftsParallelProposal() throws {
        try requireMLXRuntime()
        MLXRandom.seed(17)
        let target = NFKMLXLanguage.makeNet(.tiny)
        let draft = try tinyDraft(target: target, layers: 2, parallelToken: 509)
        let tokens = sequence(count: 10, stride: 13, offset: 5).reshaped([1, 10])
        let states = MLXRandom.normal([1, 10, 3 * NFKMLXLanguageConfiguration.tiny.hiddenSize])
        let (anchor, deeper) = (4, 3)
        let anchors = Array(0 ..< 9) + [Int](repeating: anchor, count: deeper)
        let depths = [Int](repeating: 0, count: 9) + Array(1 ... deeper)
        let parallel = draft.parallelLogits(tokens: tokens, states: states, anchors: anchors, depths: depths)

        let inputs = draft.parallelInputs(depths: deeper)
        let proposalTokens = concatenated([tokens[0..., 1 ... (anchor + 1)], MLXArray(inputs.tokens.map(Int32.init))
            .reshaped([1, deeper]).asType(tokens.dtype)], axis: 1)
        let proposalStates = concatenated([states[0..., 0 ... anchor], inputs.states], axis: 1)
        let proposal = draft(tokens: proposalTokens, states: proposalStates, cache: draft.makeCache(window: nil)).logits
        XCTAssertLessThan(relativeDifference(parallel[0..., 9...], proposal[0..., (anchor + 1)...]), 1e-5)
        XCTAssertLessThan(relativeDifference(parallel[0..., 0 ... anchor], proposal[0..., 0 ... anchor]), 1e-5)
    }

    func testTheParallelSampleShrinksEachDepth() throws {
        try requireMLXRuntime()
        MLXRandom.seed(18)
        let objective = NFKMLXPEagleObjective(depths: 5)
        let admitted = Array(4 ..< 40)
        let rows = objective.sample(admitted: admitted, length: 40)
        XCTAssertEqual(Array(rows.anchors.prefix(40)), Array(0 ..< 40))
        for depth in 1 ..< 5 {
            let anchors = zip(rows.anchors, rows.depths).filter { $0.1 == depth }.map(\.0)
            let expected = Int(Float(admitted.count - depth) * Swift.max(Foundation.pow(0.7, Float(depth)), 0.2))
            XCTAssertLessThanOrEqual(anchors.count, expected, "depth \(depth)")
            XCTAssertGreaterThan(anchors.count, 0, "depth \(depth)")
            XCTAssertEqual(anchors, anchors.sorted())
            XCTAssertTrue(anchors.allSatisfy { admitted.contains($0 + depth) })
        }
        XCTAssertEqual(rows.depths, rows.depths.sorted())
        XCTAssertEqual(rows.anchors.count, rows.depths.count)
    }

    func testAPEagleFineTuneTrainsItsStateAndSavesAsARelease() throws {
        try requireMLXRuntime()
        MLXRandom.seed(19)
        let target = NFKMLXLanguage.makeNet(.tiny)
        eval(target)
        let draft = try tinyDraft(target: target, layers: 2, parallelToken: 509)
        let maskHidden = copied(try XCTUnwrap(draft.maskHidden))
        let head = copied(draft.lmHead.weight)
        let sequence = sequence(count: 24, stride: 7, offset: 3)
        let losses = try NFKMLXEagle3Draft.fineTune(draft, target: target, examples: { _ in (sequence, 4) }, steps: 16,
                                                    parallelObjective: NFKMLXPEagleObjective(depths: 4),
                                                    learningRate: 1e-2, seed: 4)
        XCTAssertLessThan(losses.last!, 0.5 * losses.first!)
        XCTAssertGreaterThan(abs(try XCTUnwrap(draft.maskHidden) - maskHidden).max().item(Float.self), 0)
        XCTAssertEqual(abs(draft.lmHead.weight - head).max().item(Float.self), 0, "the output projection is frozen")

        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("peagle-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try draft.save(to: directory)
        XCTAssertTrue(NFKMLXEagle3Draft.isRelease(at: directory))
        let stored = try NFKMLXWeights.loadCheckpoint(url: directory.appendingPathComponent("model.safetensors")).arrays
        XCTAssertNotNil(stored["mask_hidden"])
        let loaded = try NFKMLXEagle3Draft.load(directoryURL: directory, precision: .float32, target: target)
        XCTAssertEqual(loaded.configuration.parallelDraftToken, 509)
        let tokens = sequence.reshaped([1, 24])
        let states = MLXRandom.normal([1, 24, 3 * NFKMLXLanguageConfiguration.tiny.hiddenSize])
        let rows = NFKMLXPEagleObjective(depths: 4).sample(admitted: Array(3 ..< 23), length: 23)
        XCTAssertLessThan(relativeDifference(
            loaded.parallelLogits(tokens: tokens, states: states, anchors: rows.anchors, depths: rows.depths),
            draft.parallelLogits(tokens: tokens, states: states, anchors: rows.anchors, depths: rows.depths)), 1e-6)
    }

    func testTheDraftVocabularyKeepsTheMostFrequentTokens() {
        let counts = [5: 3, 9: 3, 2: 1, 7: 10, 11: 0]
        XCTAssertEqual(NFKMLXEagle3Draft.draftVocabulary(tokenCounts: counts, size: 3), [5, 7, 9])
        XCTAssertEqual(NFKMLXEagle3Draft.draftVocabulary(tokenCounts: counts, size: 6), [0, 1, 2, 5, 7, 9])
    }

    func testMuonScalesItsRateByTheMatrixShape() {
        func rate(_ adjustment: NFKMLXMuon.RateAdjustment, _ rows: Int, _ columns: Int) -> Float {
            NFKMLXMuon(learningRate: 0.01, rateAdjustment: adjustment).adjustedRate(rows: rows, columns: columns)
        }
        XCTAssertEqual(rate(.original, 64, 16), 0.02, accuracy: 1e-7)
        XCTAssertEqual(rate(.original, 16, 64), 0.01, accuracy: 1e-7)
        XCTAssertEqual(rate(.matchRMSAdamW, 16, 64), 0.016, accuracy: 1e-7)
        XCTAssertEqual(rate(.spectralUnclamped, 16, 64), 0.005, accuracy: 1e-7)
    }

    // MARK: - Against the reference training code

    func testTheObjectiveMatchesSpeculators() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_EAGLE3_LOSS"] else {
            throw XCTSkip("set IK_PARITY_EAGLE3_LOSS (run_reference.py eagle3_loss)")
        }
        let record = try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: path)).arrays
        let target = NFKMLXLanguage.makeNet(.tiny)
        let vocabulary = record["draft_vocabulary"]!.asArray(Int32.self).map { Int($0) }
        let layers = record["draft_layers"]!.asArray(Int32.self)[0]
        let draft = try NFKMLXEagle3Draft.network(configurationJSON: configurationJSON(layers: Int(layers)),
                                                  target: target, draftVocabulary: vocabulary)
        var weights = record.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            return (NFKMLXEagle3Draft.moduleKey(ofReleaseKey: String(key.dropFirst(3))) ?? "", value)
        }
        // The draft reads the target's embedding module, so the reference's embedding lands in both.
        weights.append(("sharedEmbedding.weight", record["embed_tokens"]!))
        try NFKMLXWeights.apply(weights, to: draft, verifyShapes: true)
        draft.freeze(for: .reference)

        let tokens = record["tokens"]!.asType(.int32).reshaped([1, -1])
        let states = record["states"]!.expandedDimensions(axis: 0)
        let targetLogits = record["target_logits"]!.expandedDimensions(axis: 0)
        let mask = record["loss_mask"]!.expandedDimensions(axis: 0)
        let objective = NFKMLXEagle3Objective(steps: 3)
        let (loss, gradients) = valueAndGrad(model: draft) { (draft: NFKMLXEagle3Draft, _: [MLXArray]) -> [MLXArray] in
            [objective.loss(stepLogits: draft.unrolledLogits(tokens: tokens, states: states, steps: 3),
                            targetLogits: targetLogits, lossMask: mask)]
        }(draft, [])
        let reference = record["output"]!.asArray(Float.self)[0]
        print("VALIDATION PARITY eagle3_loss: loss \(loss[0].item(Float.self)) vs \(reference)")
        XCTAssertEqual(loss[0].item(Float.self), reference, accuracy: 1e-5 * Swift.max(1, abs(reference)))
        var compared = 0
        for (key, gradient) in gradients.flattened() {
            guard let releaseKey = draft.releaseKey(ofModuleKey: key), let expected = record["g::\(releaseKey)"] else {
                continue
            }
            let cosine = (gradient * expected).sum() / (MLX.sqrt(gradient.square().sum() * expected.square().sum()) + 1e-30)
            print("VALIDATION PARITY eagle3_loss gradient \(releaseKey): cosine \(cosine.item(Float.self)), "
                  + "relative \(relativeDifference(gradient, expected))")
            XCTAssertLessThan(relativeDifference(gradient, expected), 1e-4, releaseKey)
            compared += 1
        }
        XCTAssertEqual(compared, record.keys.filter { $0.hasPrefix("g::") }.count, "every recorded gradient is compared")
    }

    func testTheParallelObjectiveMatchesSpeculators() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_PEAGLE_LOSS"] else {
            throw XCTSkip("set IK_PARITY_PEAGLE_LOSS (run_reference.py peagle_loss)")
        }
        let record = try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: path)).arrays
        let target = NFKMLXLanguage.makeNet(.tiny)
        let vocabulary = record["draft_vocabulary"]!.asArray(Int32.self).map { Int($0) }
        let layers = Int(record["draft_layers"]!.asArray(Int32.self)[0])
        let maskToken = Int(record["mask_token"]!.asArray(Int32.self)[0])
        let draft = try NFKMLXEagle3Draft.network(
            configurationJSON: configurationJSON(layers: layers, parallelToken: maskToken), target: target,
            draftVocabulary: vocabulary)
        var weights = record.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            return (NFKMLXEagle3Draft.moduleKey(ofReleaseKey: String(key.dropFirst(3))) ?? "", value)
        }
        weights.append(("sharedEmbedding.weight", record["embed_tokens"]!))
        try NFKMLXWeights.apply(weights, to: draft, verifyShapes: true)
        draft.freeze(for: .reference)

        let tokens = record["tokens"]!.asType(.int32).reshaped([1, -1])
        let states = record["states"]!.expandedDimensions(axis: 0)
        let targetLogits = record["target_logits"]!.expandedDimensions(axis: 0)
        let mask = record["loss_mask"]!.expandedDimensions(axis: 0)
        let anchors = record["anchors"]!.asArray(Int32.self).map { Int($0) }
        let depths = record["depths"]!.asArray(Int32.self).map { Int($0) }
        let objective = NFKMLXPEagleObjective(depths: 4)
        let (loss, gradients) = valueAndGrad(model: draft) { (draft: NFKMLXEagle3Draft, _: [MLXArray]) -> [MLXArray] in
            [objective.loss(logits: draft.parallelLogits(tokens: tokens, states: states, anchors: anchors, depths: depths),
                            targetLogits: targetLogits, lossMask: mask, anchors: anchors, depths: depths)]
        }(draft, [])
        let reference = record["output"]!.asArray(Float.self)[0]
        print("VALIDATION PARITY peagle_loss: loss \(loss[0].item(Float.self)) vs \(reference) over \(anchors.count) rows")
        XCTAssertEqual(loss[0].item(Float.self), reference, accuracy: 1e-5 * Swift.max(1, abs(reference)))
        var compared = 0
        for (key, gradient) in gradients.flattened() {
            guard let releaseKey = draft.releaseKey(ofModuleKey: key), let expected = record["g::\(releaseKey)"] else {
                continue
            }
            let cosine = (gradient * expected).sum() / (MLX.sqrt(gradient.square().sum() * expected.square().sum()) + 1e-30)
            print("VALIDATION PARITY peagle_loss gradient \(releaseKey): cosine \(cosine.item(Float.self)), "
                  + "relative \(relativeDifference(gradient, expected))")
            XCTAssertLessThan(relativeDifference(gradient, expected), 1e-4, releaseKey)
            compared += 1
        }
        XCTAssertEqual(compared, record.keys.filter { $0.hasPrefix("g::") }.count, "every recorded gradient is compared")
    }

    func testMuonMatchesTorch() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_MUON_STEPS"] else {
            throw XCTSkip("set IK_PARITY_MUON_STEPS (run_reference.py muon_steps)")
        }
        let record = try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: path)).arrays
        for shape in ["wide", "tall"] {
            let weight = record["\(shape).weight"]!, gradients = record["\(shape).gradients"]!
            for (adjustment, name) in [(NFKMLXMuon.RateAdjustment.original, "original"),
                                       (.matchRMSAdamW, "match_rms_adamw")] {
                let linear = Linear(weight.dim(1), weight.dim(0), bias: false)
                linear.update(parameters: ModuleParameters.unflattened([("weight", weight)]))
                let muon = NFKMLXMuon(learningRate: 0.02, momentum: 0.95, weightDecay: 0.1, rateAdjustment: adjustment)
                for step in 0 ..< gradients.dim(0) {
                    muon.update(model: linear, gradients: ModuleParameters.unflattened([("weight", gradients[step])]))
                    let moved = relativeDifference(linear.weight - weight, record["\(shape).\(name).\(step)"]! - weight)
                    print("VALIDATION PARITY muon_steps \(shape) \(name) step \(step): change relative \(moved)")
                    XCTAssertLessThan(moved, 1e-5, "\(shape) \(name) step \(step)")
                }
            }
        }
    }
}
