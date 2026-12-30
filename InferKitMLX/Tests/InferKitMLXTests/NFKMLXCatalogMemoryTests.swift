//
//  NFKMLXCatalogMemoryTests.swift
//  InferKitMLXTests
//
//  The memory facts, load options, draft choices, and presets the catalog declares. Building descriptors
//  and estimating their memory touches no MLX, so every test runs under `swift test` without a Metal
//  library.
//

import XCTest
import InferKit
@testable import InferKitMLX

final class NFKMLXCatalogMemoryTests: XCTestCase {

    private let descriptors = NFKMLXModelDescriptors.modelDescriptors()

    private func descriptor(_ identifier: String) throws -> NFKModelDescriptor {
        try XCTUnwrap(descriptors.first { $0.identifier == identifier }, "no descriptor \(identifier)")
    }

    private func measurement(tensorBytes: [String: [String: Int64]], opaqueBytes: [String: Int64] = [:],
                             layers: [String: NFKMLXMeasuredLayers] = [:], expertBytes: [String: [String: Int64]] = [:],
                             quantizableElements: [String: Int64] = [:],
                             geometry: NFKMLXMeasuredGeometry? = nil) -> NFKMLXMeasuredVariant {
        NFKMLXMeasuredVariant(model: "m", variant: "v", status: .measured, note: nil, commit: nil, downloadBytes: 100,
                              parameterCount: 10, tensorBytes: tensorBytes, opaqueBytes: opaqueBytes, layers: layers,
                              expertBytes: expertBytes, quantizableElements: quantizableElements, geometry: geometry)
    }

    // MARK: Facts

    func testEveryMeasuredVariantCarriesMemoryFactsAndItsDerivedFigures() throws {
        for row in NFKMLXCatalogMeasurements.measuredVariants where row.downloadBytes != nil
            && !(row.tensorBytes.isEmpty && row.opaqueBytes.isEmpty) {
            let key = "\(row.model)/\(row.variant)"
            let variant = try XCTUnwrap(try descriptor(row.model).variant(withIdentifier: row.variant), key)
            let facts = try XCTUnwrap(variant.memoryFacts, "\(key) has no memory facts")
            XCTAssertFalse(facts.stages.isEmpty, key)
            XCTAssertNotNil(facts.stages.first?.byteCountByPrecision[NFKModelPrecisionCheckpoint], key)
            XCTAssertNotNil(variant.residentByteCount, "\(key) has no derived resident figure")
            let entry = try descriptor(row.model)
            var pagedOptions: [String: Any] = [NFKModelLoadOptionResidency: NFKModelResidencyPaged]
            if entry.variants.count > 1 {
                pagedOptions[NFKModelLoadOptionVariant] = row.variant
            }
            let peak = entry.residencies.contains(NFKModelResidencyPaged)
                ? try entry.estimatedMemory(forOptions: pagedOptions).peakByteCount
                : variant.peakByteCount?.intValue ?? -1
            XCTAssertEqual(variant.minimumMemoryByteCount?.intValue,
                           NFKModelMemoryBudget.leastWorkingSetHoldingByteCount(peak), key)
        }
    }

    /// The least working set, to a mebibyte, under which `options` fit `descriptor`'s estimate.
    private func leastFittingWorkingSet(_ descriptor: NFKModelDescriptor, _ options: [String: Any]) throws -> Int {
        var (low, high) = (1 << 30, 256 << 30)
        while high - low > 1 << 20 {
            let middle = (low + high) / 2
            let fits = try descriptor.estimatedMemory(forOptions: options,
                                                      memoryBudget: NFKModelMemoryBudget(workingSetByteCount: middle)).fits
            (low, high) = fits ? (low, middle) : (middle, high)
        }
        return high
    }

    // The two working sets are the least that hold the published precision and float32, so the rule is held
    // between them whatever the decoder's figures are.
    func testAFloat32DefaultFallsBackToThePublishedPrecisionOnlyWhereItDoesNotFit() throws {
        let decoder = try descriptor("gemma-4-12b-it")
        let published = try leastFittingWorkingSet(decoder, [NFKModelLoadOptionPrecision: NFKModelPrecisionCheckpoint])
        let wide = try leastFittingWorkingSet(decoder, [NFKModelLoadOptionPrecision: NFKModelPrecisionFloat32])
        XCTAssertLessThan(published, wide, "float32 needs more than the published precision")
        let small = NFKModelMemoryBudget(workingSetByteCount: published)
        let large = NFKModelMemoryBudget(workingSetByteCount: wide)
        let fallen = try decoder.estimatedMemory(forOptions: nil, memoryBudget: small)
        XCTAssertTrue(fallen.fits)
        XCTAssertEqual(fallen.resolvedOptions[NFKModelLoadOptionPrecision] as? String, NFKModelPrecisionCheckpoint)
        let kept = try decoder.estimatedMemory(forOptions: nil, memoryBudget: large)
        XCTAssertTrue(kept.fits)
        XCTAssertEqual(kept.resolvedOptions[NFKModelLoadOptionPrecision] as? String, NFKModelPrecisionFloat32)
        let stated = try decoder.estimatedMemory(forOptions: [NFKModelLoadOptionPrecision: NFKModelPrecisionFloat32],
                                                 memoryBudget: small)
        XCTAssertFalse(stated.fits)
        XCTAssertEqual(stated.resolvedOptions[NFKModelLoadOptionPrecision] as? String, NFKModelPrecisionFloat32)
    }

    func testOnlyTheFamiliesHeldToTheirBFloat16ReferencesFallBack() throws {
        let falling = NFKMLXModelDescriptors.modelDescriptors()
            .filter { $0.memoryModel?.fallbackPrecision != nil }.map(\.identifier).sorted()
        XCTAssertEqual(falling, ["gemma-4-12b-it", "gemma-4-31b-it", "gemma-4-e2b-it", "gemma-4-e4b-it", "medgemma-2-e4b-it",
                                 "pixtral-12b", "qwen3-vl-2b", "qwen3-vl-32b", "qwen3-vl-8b"])
    }

    func testEveryEntryThatPagesStatesItsExperts() throws {
        for entry in NFKMLXModelDescriptors.entries where entry.residencies.contains(NFKModelResidencyPaged) {
            let stages = try XCTUnwrap(try descriptor(entry.identifier).defaultVariant?.memoryFacts?.stages, entry.identifier)
            XCTAssertTrue(stages.contains { !$0.pageableByteCountByPrecision.isEmpty }, entry.identifier)
        }
    }

    func testAPagedMinimumIsTheUnpagedBytesAndTheExpertCache() throws {
        let mixture = try descriptor("qwen3-30b-a3b")
        let variant = try XCTUnwrap(mixture.defaultVariant)
        let paged = try mixture.estimatedMemory(forOptions: [NFKModelLoadOptionResidency: NFKModelResidencyPaged])
        XCTAssertEqual(paged.residency, NFKModelResidencyPaged)
        XCTAssertLessThan(paged.peakByteCount, variant.peakByteCount?.intValue ?? 0)
        XCTAssertEqual(variant.minimumMemoryByteCount?.intValue,
                       NFKModelMemoryBudget.leastWorkingSetHoldingByteCount(paged.peakByteCount))
        XCTAssertEqual(mixture.requirements.minimumMemoryByteCount, variant.minimumMemoryByteCount)
    }

    func testEachWanExpertAndAnimateTransformerStreamsItsBlocks() throws {
        let expert = try XCTUnwrap(try descriptor("wan2.2-t2v-a14b").defaultVariant?.memoryFacts)
        XCTAssertEqual(expert.stages.map(\.identifier), ["text_encoder", "vae", "transformer", "transformer_2"])
        XCTAssertEqual(expert.stages.map(\.layerCount), [23, 0, 40, 40], "umT5-XXL's blocks less block 0")
        XCTAssertEqual(expert.stages.map { $0.quantizableElementCount > 0 }, [true, false, true, true])
        let animate = try XCTUnwrap(try descriptor("wan2.2-animate-14b").defaultVariant?.memoryFacts)
        XCTAssertEqual(animate.stages.map(\.identifier), ["text_encoder", "transformer"])
        XCTAssertEqual(animate.stages.map(\.layerCount), [0, 40])
    }

    func testARootTransformerStreamsItsBlocks() throws {
        let s2v = try XCTUnwrap(try descriptor("wan2.2-s2v-14b").defaultVariant?.memoryFacts)
        XCTAssertEqual(s2v.stages.map(\.identifier),
                       [NFKMLXWanOriginalRelease.textEncoderFile, NFKMLXWanS2VGenerator.wav2vec2Directory, "model"])
        XCTAssertEqual(s2v.stages.map(\.layerCount), [0, 0, 40])
        XCTAssertEqual(s2v.stages.map { $0.quantizableElementCount > 0 }, [false, false, true])
        let fun = try XCTUnwrap(try descriptor("wan2.2-fun-5b-inp").defaultVariant?.memoryFacts)
        XCTAssertEqual(fun.stages.map(\.identifier), [NFKMLXWanOriginalRelease.textEncoderFile, "model"])
        XCTAssertEqual(fun.stages.map(\.layerCount), [0, 30])
    }

    // 48 blocks in each T5 stack, less block 0 of each and the other stream's read ahead.
    func testMADLADStreamsBothT5StacksAndHoldsWhatItsLoaderHolds() throws {
        let facts = try XCTUnwrap(try descriptor("madlad400-7b-mt").defaultVariant?.memoryFacts)
        XCTAssertEqual(facts.stages.first?.layerCount, 93)
        let stage = try XCTUnwrap(facts.stages.first)
        let held = (stage.byteCountByPrecision[NFKModelPrecisionBFloat16]?.intValue ?? 0)
            - (stage.layerByteCountByPrecision[NFKModelPrecisionBFloat16]?.intValue ?? 0)
        // The embedding, the head, and three blocks at bfloat16, as the release's headers size them.
        XCTAssertGreaterThanOrEqual(held, 2 * 1_048_576_000 + 3 * 167_785_472)
    }

    // FLUX.1 streams T5-XXL's blocks past block 0 in its text-encoder stage, never CLIP-L's layers beside them,
    // and the transformer's blocks in its pipeline stage.
    func testFluxStreamsT5XXLBesideCLIPAndTheTransformerBlocks() throws {
        let entry = try XCTUnwrap(NFKMLXCatalogImage.fluxEntries.first)
        let recipe = NFKMLXFactsRecipe(entry: entry, profile: NFKMLXLoadProfile.profile(for: entry))
        let row = measurement(tensorBytes: ["text_encoder": ["BF16": 1000], "text_encoder_2": ["BF16": 2600],
                                            "transformer": ["BF16": 5900], "vae": ["F32": 300]],
                              layers: ["text_encoder": NFKMLXMeasuredLayers(count: 12, largestBytes: ["BF16": 80],
                                                                            totalBytes: ["BF16": 960]),
                                       "text_encoder_2": NFKMLXMeasuredLayers(count: 24, largestBytes: ["BF16": 102],
                                                                              totalBytes: ["BF16": 2400]),
                                       "transformer": NFKMLXMeasuredLayers(count: 57, largestBytes: ["BF16": 100],
                                                                           totalBytes: ["BF16": 5700])])
        let facts = try XCTUnwrap(NFKMLXVariantFacts(row, plan: NFKMLXLoadPlan.plan(for: entry), converted: false,
                                                     recipe: recipe, estimatesStoredBytes: false)).facts
        XCTAssertEqual(facts.stages.map(\.identifier), ["text_encoder", "transformer"])
        let text = facts.stages[0], pipeline = facts.stages[1]
        XCTAssertEqual(text.layerCount, 23, "T5-XXL's blocks less block 0")
        XCTAssertEqual(text.largestLayerByteCountByPrecision[NFKModelPrecisionFloat32]?.intValue, 204)
        XCTAssertEqual(text.layerByteCountByPrecision[NFKModelPrecisionFloat32]?.intValue, 2 * (2400 - 102))
        // CLIP-L as stored and T5-XXL at the float32 it loads at.
        XCTAssertEqual(text.byteCountByPrecision[NFKMLXVariantFacts.loadedPrecision]?.intValue, 1000 + 5200)
        XCTAssertEqual(pipeline.layerCount, 57)
        XCTAssertEqual(pipeline.layerByteCountByPrecision[NFKModelPrecisionCheckpoint]?.intValue, 5700)
    }

    // Wan's precision option converts its transformer alone: the transformer stage's figure at each precision
    // holds the transformer at it and the VAE at the float32 the plan gives it, while the text encoder's
    // stage, which holds no converted directory, keeps every figure as before.
    func testAPrecisionOptionThatConvertsOneDirectoryHoldsTheStagesOthersAsPlanned() throws {
        var plan = NFKMLXLoadPlan(precision: .stored, directories: ["text_encoder": .bfloat16, "vae": .float32],
                                  stages: [["text_encoder"], ["transformer", "vae"]])
        plan.castDirectories = ["transformer"]
        // The VAE is stored at bfloat16 and planned at float32, so a figure that held it as stored would read 150.
        let row = measurement(tensorBytes: ["text_encoder": ["F32": 4000], "transformer": ["F32": 2000],
                                            "vae": ["BF16": 150]])
        let facts = try XCTUnwrap(NFKMLXVariantFacts(row, plan: plan, converted: false, recipe: NFKMLXFactsRecipe(),
                                                     estimatesStoredBytes: false))
        let text = facts.facts.stages[0].byteCountByPrecision, second = facts.facts.stages[1].byteCountByPrecision
        XCTAssertEqual(second[NFKModelPrecisionBFloat16]?.intValue, 1000 + 300)
        XCTAssertEqual(second[NFKModelPrecisionCheckpoint]?.intValue, 2000 + 300)
        XCTAssertEqual(second[NFKModelPrecisionFloat32]?.intValue, 2000 + 300)
        XCTAssertEqual(text[NFKModelPrecisionFloat32]?.intValue, 4000)
        XCTAssertEqual(text[NFKModelPrecisionBFloat16]?.intValue, 2000)
    }

    func testAStageThatMixesPrecisionsStatesItsLoadedBytes() throws {
        let plan = NFKMLXLoadPlan(precision: .stored, directories: ["text_encoder": .float32, "transformer": .bfloat16],
                                  stages: [["text_encoder"], ["transformer", "vae"]])
        let row = measurement(tensorBytes: ["text_encoder": ["BF16": 1000], "transformer": ["F32": 4000],
                                            "vae": ["F32": 300], "scheduler": ["F32": 8]])
        let facts = try XCTUnwrap(NFKMLXVariantFacts(row, plan: plan, converted: false, recipe: NFKMLXFactsRecipe(),
                                                     estimatesStoredBytes: false))
        XCTAssertEqual(facts.facts.stages.map(\.identifier), ["text_encoder", "transformer"])
        XCTAssertEqual(facts.stagePrecisions, ["text_encoder": NFKModelPrecisionFloat32,
                                               "transformer": NFKMLXVariantFacts.loadedPrecision])
        let second = facts.facts.stages[1]
        // The transformer at bfloat16 and the VAE and the left-over scheduler as stored.
        XCTAssertEqual(second.byteCountByPrecision[NFKMLXVariantFacts.loadedPrecision]?.intValue, 2000 + 300 + 8)
        XCTAssertEqual(second.byteCountByPrecision[NFKModelPrecisionCheckpoint]?.intValue, 4308)
        XCTAssertEqual(second.title, "transformer, vae, scheduler")
        XCTAssertEqual(facts.facts.stages[0].byteCountByPrecision[NFKModelPrecisionFloat32]?.intValue, 2000)
    }

    // SPAR3D's one checkpoint is counted in a directory per stage, and its grid at its stored bytes beside the
    // reconstruction network, so the figures are measured at float32. The resident figure is the estimate at the
    // automatic residency, which stages, so it holds the largest stage.
    func testSPAR3DStagesItsOneFileAndCountsItsWeightsAtFloat32() throws {
        let variant = try XCTUnwrap(try descriptor(NFKMLXSPAR3D.modelName).variant(withIdentifier: "default"))
        let facts = try XCTUnwrap(variant.memoryFacts)
        XCTAssertEqual(facts.stages.map(\.identifier), ["point_diffusion", "reconstruction", "estimators"])
        XCTAssertEqual(facts.basis, NFKModelMemoryBasisMeasured)
        XCTAssertNil(variant.extensions["residentEstimate"])
        let float32 = facts.stages.map { $0.byteCountByPrecision[NFKModelPrecisionFloat32]?.int64Value ?? 0 }
        XCTAssertEqual(float32, [2_767_022_104, 3_545_108_008 + 15_408_790, 1_298_659_504])
        XCTAssertEqual(variant.residentByteCount?.int64Value, float32.max())
    }

    func testFactsCarryOnlyWhatTheLoaderActsOn() throws {
        let geometry = NFKMLXMeasuredGeometry(layerCount: 2, attentionHeads: 4, keyValueHeads: 2, headDimension: 8,
                                              maximumPositions: 1024, vocabularySize: 50)
        let row = measurement(tensorBytes: ["": ["BF16": 1000]],
                              layers: ["": NFKMLXMeasuredLayers(count: 2, largestBytes: ["BF16": 400], totalBytes: ["BF16": 700])],
                              expertBytes: ["": ["BF16": 600]], quantizableElements: ["": 300], geometry: geometry)
        let bare = try XCTUnwrap(NFKMLXVariantFacts(row, plan: .stored, converted: false, recipe: NFKMLXFactsRecipe(),
                                                    estimatesStoredBytes: false)).facts
        XCTAssertEqual(bare.stages[0].quantizableElementCount, 0)
        XCTAssertEqual(bare.stages[0].layerCount, 0)
        XCTAssertTrue(bare.stages[0].layerByteCountByPrecision.isEmpty)
        XCTAssertTrue(bare.stages[0].pageableByteCountByPrecision.isEmpty)
        XCTAssertNil(bare.keyValueByteCountPerToken)
        XCTAssertEqual(bare.vocabularySize?.intValue, 50)

        let recipe = NFKMLXFactsRecipe(stageIdentifier: "decoder", quantizes: true, pagesExperts: true, streamsLayers: true,
                                       keyValue: .dense)
        let full = try XCTUnwrap(NFKMLXVariantFacts(row, plan: .float32, converted: false, recipe: recipe,
                                                    estimatesStoredBytes: false)).facts
        let stage = full.stages[0]
        XCTAssertEqual(stage.identifier, "decoder")
        XCTAssertEqual(stage.quantizableElementCount, 300)
        XCTAssertEqual(stage.layerCount, 2)
        XCTAssertEqual(stage.largestLayerByteCountByPrecision[NFKModelPrecisionFloat32]?.intValue, 800)
        XCTAssertEqual(stage.layerByteCountByPrecision[NFKModelPrecisionFloat32]?.intValue, 1400)
        XCTAssertEqual(stage.pageableByteCountByPrecision[NFKModelPrecisionCheckpoint]?.intValue, 600)
        // Two layers, two key-value heads of eight elements, keys and values at 16 bits.
        XCTAssertEqual(full.keyValueByteCountPerToken?.intValue, 2 * 2 * 2 * 8 * 2)
        XCTAssertEqual(full.maximumContextLength?.intValue, 1024)
    }

    func testNemotronsStreamedEstimateHoldsItsEmbeddingAndOutputProjection() throws {
        let estimate = try descriptor(NFKMLXNemotronH.nemotronModelName).estimatedMemory(
            forOptions: [NFKModelLoadOptionResidency: NFKModelResidencyStreamed])
        // The untied embedding and output projection, 131,072 × 4,480 at bfloat16 each, stay outside the blocks.
        XCTAssertGreaterThanOrEqual(estimate.residentByteCount, 2 * 131_072 * 4_480 * 2)
        XCTAssertEqual(estimate.residency, NFKModelResidencyStreamed)
    }

    // MARK: Key-value geometry

    func testTheDenseRuleIsTheSizingOfTheBuiltConfigurations() {
        let configurations: [NFKMLXLanguageConfiguration] = [.qwen3_0_6B, .qwen3_1_7B, .qwen3_4B, .qwen3_8B, .qwen3_14B,
                                                             .qwen3_32B, .mistralSmall3]
        for configuration in configurations {
            let geometry = NFKMLXMeasuredGeometry(layerCount: configuration.layerCount,
                                                  attentionHeads: configuration.headCount,
                                                  keyValueHeads: configuration.keyValueHeadCount,
                                                  headDimension: configuration.headDimensions)
            let expected = NFKMLXModelSizing.keyValueBytesPerToken(of: configuration, precision: .checkpoint)
            XCTAssertEqual(NFKMLXKeyValueRule.dense.keyValueBytes(of: geometry)?.perToken, expected)
            var attention = geometry
            attention.layerTypes = Array(repeating: "full_attention", count: configuration.layerCount)
            XCTAssertEqual(NFKMLXKeyValueRule.attentionLayers.keyValueBytes(of: attention)?.perToken, expected)
        }
    }

    func testTheMeasuredQwen3GeometryIsTheBuiltConfigurations() throws {
        let pairs: [(String, NFKMLXLanguageConfiguration)] = [("qwen3-0.6b", .qwen3_0_6B), ("qwen3-1.7b", .qwen3_1_7B),
                                                              ("qwen3-4b", .qwen3_4B), ("qwen3-14b", .qwen3_14B),
                                                              ("qwen3-32b", .qwen3_32B)]
        for (identifier, configuration) in pairs {
            let facts = try XCTUnwrap(try descriptor(identifier).defaultVariant?.memoryFacts, identifier)
            XCTAssertEqual(facts.keyValueByteCountPerToken?.intValue,
                           NFKMLXModelSizing.keyValueBytesPerToken(of: configuration, precision: .checkpoint), identifier)
        }
    }

    func testAHybridCachesOnlyItsAttentionLayers() {
        let geometry = NFKMLXMeasuredGeometry(layerCount: 4, attentionHeads: 8, keyValueHeads: 2, headDimension: 64,
                                              layerTypes: ["mamba", "attention", "mamba", "mamba"])
        XCTAssertEqual(NFKMLXKeyValueRule.attentionLayers.keyValueBytes(of: geometry)?.perToken, 2 * 2 * 64 * 2)
        var linear = geometry
        linear.layerTypes = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
        XCTAssertEqual(NFKMLXKeyValueRule.attentionLayers.keyValueBytes(of: linear)?.perToken, 2 * 2 * 64 * 2)
    }

    func testGemma3BoundsItsSlidingLayersToTheWindow() {
        let configuration = NFKMLXGemma3Configuration.gemma3_4B
        let geometry = NFKMLXMeasuredGeometry(layerCount: configuration.layerCount, attentionHeads: configuration.headCount,
                                              keyValueHeads: configuration.keyValueHeadCount,
                                              headDimension: configuration.headDimensions,
                                              slidingWindow: configuration.slidingWindow)
        let full = configuration.layerTypes.filter { $0 == .full }.count
        let perLayer = 2 * configuration.keyValueHeadCount * configuration.headDimensions * 2
        let bytes = NFKMLXKeyValueRule.slidingWindow.keyValueBytes(of: geometry)
        XCTAssertEqual(bytes?.perToken, full * perLayer)
        XCTAssertEqual(bytes?.bounded, (configuration.layerCount - full) * perLayer * configuration.slidingWindow)
    }

    func testSharedLayersCacheNothingAndGlobalLayersTakeTheirOwnWidth() {
        // Gemma 4 E2B: 35 layers, the last 20 shared; of the first 15, every fifth is full attention at a
        // 512-wide head, the rest sliding at 256, one key-value head throughout.
        let types = (0 ..< 35).map { ($0 + 1) % 5 == 0 ? "full_attention" : "sliding_attention" }
        let geometry = NFKMLXMeasuredGeometry(layerCount: 35, attentionHeads: 8, keyValueHeads: 1, headDimension: 256,
                                              slidingWindow: 512, sharedKeyValueLayers: 20, globalHeadDimension: 512,
                                              layerTypes: types)
        XCTAssertEqual(NFKMLXKeyValueRule.sharedLayers.keyValueBytes(of: geometry)?.perToken, 12 * 1024 + 3 * 2048)
    }

    // MARK: Options

    func testEveryMemoryChoiceCarriesAFigureAndAutomaticNone() {
        for descriptor in descriptors {
            guard let model = descriptor.memoryModel else { continue }
            for key in model.optionKeys {
                guard let option = descriptor.option(withKey: key) else {
                    XCTFail("\(descriptor.identifier) names the undeclared option \(key)")
                    continue
                }
                for choice in option.choices {
                    let name = "\(descriptor.identifier) \(key)=\(choice.value)"
                    if key == model.residencyOptionKey && (choice.value as? String) == NFKModelResidencyAutomatic {
                        XCTAssertNil(choice.memory, name)
                        continue
                    }
                    XCTAssertNotNil(choice.memory, "\(name) has no figure")
                    if descriptor.variants.count > 1 {
                        XCTAssertEqual(Set(choice.memoryByVariant.keys), Set(descriptor.variants.map(\.identifier)), name)
                    }
                }
            }
        }
    }

    func testEachFamilyProfileValidatesItsDefaults() throws {
        var checked = Set<String>()
        for descriptor in descriptors {
            guard let entry = NFKMLXModelDescriptors.entries.first(where: { $0.identifier == descriptor.identifier }),
                  let profile = NFKMLXLoadProfile.profile(for: entry) else { continue }
            checked.insert(descriptor.family)
            let name = descriptor.identifier
            XCTAssertEqual(descriptor.problems(options: nil, stage: NFKModelOptionStageLoad).count, 0, name)
            let resolved = try descriptor.resolvedOptions(nil, stage: NFKModelOptionStageLoad)
            XCTAssertNotNil(try? descriptor.estimatedMemory(forOptions: resolved), name)
            if profile.precisions.count > 1 {
                XCTAssertEqual(resolved[NFKModelLoadOptionPrecision] as? String, profile.defaultPrecision, name)
            }
            if entry.residencies.count > 1 {
                XCTAssertEqual(resolved[NFKModelLoadOptionResidency] as? String, NFKModelResidencyAutomatic, name)
            }
            if profile.quantizes {
                XCTAssertEqual(resolved[NFKModelLoadOptionQuantizationBits] as? Int, 0, name)
            }
            let memoryKeys = Set(descriptor.memoryModel?.optionKeys ?? [])
            for option in descriptor.loadOptions where option.key != NFKModelLoadOptionVariant {
                XCTAssertTrue(memoryKeys.contains(option.key), "\(name) declares \(option.key) outside its memory model")
            }
        }
        XCTAssertEqual(checked.subtracting(NFKMLXLoadProfile.familyProfiles.keys).sorted(), [])
        XCTAssertEqual(Set(NFKMLXLoadProfile.familyProfiles.keys).subtracting(checked).sorted(), [],
                       "a family profile no descriptor takes")
    }

    func testTheQuantizationHelpSaysItApproximatesThePublishedWeights() throws {
        let option = try XCTUnwrap(try descriptor("qwen3-4b").option(withKey: NFKModelLoadOptionQuantizationBits))
        XCTAssertEqual(option.stage, NFKModelOptionStageLoad)
        XCTAssertEqual(option.defaultValue as? Int, 0)
        XCTAssertEqual(option.choices.map { $0.value as? Int }, [0, 8, 6, 5, 4, 3, 2])
        XCTAssertTrue(option.help?.contains("approximates the published weights") == true)
        for key in [NFKModelLoadOptionCacheBits, NFKModelLoadOptionDraftBits] {
            let widths = try XCTUnwrap(try descriptor("qwen3-4b").option(withKey: key)).choices.map { $0.value as? Int }
            XCTAssertEqual(widths, [0, 8, 6, 5, 4, 3, 2], key)
        }
    }

    func testADecoderHeldToItsBFloat16ReferenceLoadsAsPublished() throws {
        for identifier in ["qwen3-4b", "qwen3-30b-a3b", "gemma-3-1b-it", "gemma-3n-e2b-it"] {
            let decoder = try descriptor(identifier)
            let precision = try XCTUnwrap(decoder.option(withKey: NFKModelLoadOptionPrecision), identifier)
            XCTAssertEqual(precision.defaultValue as? String, NFKModelPrecisionCheckpoint, identifier)
            let precise = try XCTUnwrap(decoder.preset(withIdentifier: "precise"), identifier)
            XCTAssertEqual(precise.loadOptions[NFKModelLoadOptionPrecision] as? String, NFKModelPrecisionFloat32)
            XCTAssertGreaterThan(try decoder.estimatedMemory(forOptions: precise.loadOptions).residentByteCount,
                                 try decoder.estimatedMemory(forOptions: nil).residentByteCount, identifier)
        }
    }

    func testWan21OffersABFloat16TransformerThatHoldsLessAndWan22OffersNone() throws {
        for identifier in ["wan", "wan2.1-t2v-14b"] {
            let wan = try descriptor(identifier)
            let option = try XCTUnwrap(wan.option(withKey: NFKModelLoadOptionPrecision), identifier)
            XCTAssertEqual(option.choices.compactMap { $0.value as? String },
                           [NFKModelPrecisionCheckpoint, NFKModelPrecisionBFloat16], identifier)
            XCTAssertEqual(option.defaultValue as? String, NFKModelPrecisionCheckpoint, identifier)
            XCTAssertEqual(wan.memoryModel?.stagePrecisions["text_encoder"], NFKModelPrecisionBFloat16, identifier)
            XCTAssertNil(wan.memoryModel?.stagePrecisions["transformer"], "\(identifier): the option governs the transformer")
            // Held together, so the transformer stage counts toward the peak beside umT5.
            let resident = [NFKModelLoadOptionResidency: NFKModelResidencyResident]
            let half = try wan.estimatedMemory(forOptions: resident.merging([NFKModelLoadOptionPrecision: NFKModelPrecisionBFloat16]) { $1 })
            let stored = try wan.estimatedMemory(forOptions: resident)
            XCTAssertLessThan(half.residentByteCount, stored.residentByteCount, identifier)
        }
        XCTAssertNil(try descriptor("wan2.2-ti2v-5b").option(withKey: NFKModelLoadOptionPrecision))
    }

    // The releases whose float16 parity tests hold every network the conversion reaches offer float16 as a
    // factory argument; the rest keep the published precision and float32 on the backend's property.
    func testStableDiffusion15AndSDXLTurboOfferFloat16AndTheOtherReleasesDoNot() throws {
        for identifier in ["stable-diffusion-v1-5", "sdxl-turbo"] {
            let release = try descriptor(identifier)
            let option = try XCTUnwrap(release.option(withKey: NFKModelLoadOptionPrecision), identifier)
            XCTAssertEqual(option.choices.compactMap { $0.value as? String },
                           [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32, NFKModelPrecisionFloat16], identifier)
            XCTAssertEqual(option.defaultValue as? String, NFKModelPrecisionCheckpoint, identifier)
            XCTAssertNil(option.propertyKeyPath, identifier)
            let half = try release.estimatedMemory(forOptions: [NFKModelLoadOptionPrecision: NFKModelPrecisionFloat16])
            XCTAssertLessThan(half.residentByteCount, try release.estimatedMemory(forOptions: nil).residentByteCount,
                              identifier)
        }
        for identifier in ["stable-diffusion-xl-base-1.0", "lcm-dreamshaper-v7", "lcm-lora-sdv1-5", "hyper-sdxl-1step-lora"] {
            let option = try XCTUnwrap(try descriptor(identifier).option(withKey: NFKModelLoadOptionPrecision), identifier)
            XCTAssertEqual(option.choices.compactMap { $0.value as? String },
                           [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32], identifier)
            XCTAssertEqual(option.propertyKeyPath, "precision", identifier)
        }
    }

    // SDXL's autoencoder decodes at float32 under a 16-bit load (`force_upcast`), so SDXL-Turbo at float16
    // holds its UNet and text towers at 16 bits and its autoencoder at float32.
    func testSDXLTurboAtFloat16CountsItsAutoencoderAtFloat32() throws {
        let row = try XCTUnwrap(NFKMLXCatalogMeasurements.variant(model: "sdxl-turbo", variant: "default"))
        let sixteen = ["unet", "text_encoder", "text_encoder_2"].reduce(Int64(0)) {
            $0 + NFKMLXLoadPlan.bytes(row.tensorBytes[$1] ?? [:], at: .bfloat16)
        }
        let autoencoder = NFKMLXLoadPlan.bytes(try XCTUnwrap(row.tensorBytes["vae"]), at: .float32)
        let half = try descriptor("sdxl-turbo").estimatedMemory(forOptions: [NFKModelLoadOptionPrecision: NFKModelPrecisionFloat16])
        XCTAssertEqual(half.components[NFKModelMemoryComponentWeights]?.int64Value, sixteen + autoencoder)
    }

    func testEachDraftSharesTheFamilyAndVocabularyAndIsSmaller() throws {
        var drafting = 0
        for descriptor in descriptors {
            guard let key = descriptor.memoryModel?.draftOptionKey,
                  let option = descriptor.option(withKey: key) else { continue }
            drafting += 1
            let drafted = try XCTUnwrap(descriptor.defaultVariant)
            for choice in option.choices {
                let draft = try self.descriptor(try XCTUnwrap(choice.value as? String))
                let variant = try XCTUnwrap(draft.defaultVariant)
                XCTAssertEqual(draft.family, descriptor.family)
                XCTAssertEqual(variant.memoryFacts?.vocabularySize, drafted.memoryFacts?.vocabularySize)
                XCTAssertLessThan(variant.parameterCount?.int64Value ?? .max, drafted.parameterCount?.int64Value ?? 0)
                XCTAssertGreaterThan(choice.memory?.residentByteCount ?? 0, drafted.residentByteCount?.intValue ?? .max,
                                     "\(descriptor.identifier) with \(draft.identifier)")
            }
        }
        XCTAssertGreaterThan(drafting, 0, "no decoder takes a draft model")
        let qwen = try descriptor("qwen3-4b").option(withKey: NFKModelLoadOptionDraftModel)
        XCTAssertEqual(qwen?.choices.compactMap { $0.value as? String }, ["qwen3-0.6b", "qwen3-1.7b"])
    }

    // MARK: Presets

    func testEverySuggestedPresetValidates() {
        var count = 0
        for descriptor in descriptors {
            for preset in descriptor.presets {
                count += 1
                let name = "\(descriptor.identifier)@\(preset.identifier)"
                XCTAssertTrue(preset.isSuggested, name)
                XCTAssertEqual(descriptor.problems(options: preset.loadOptions, stage: NFKModelOptionStageLoad)
                                   .map(\.message), [], name)
                XCTAssertEqual(descriptor.problems(options: preset.requestDefaults, stage: NFKModelOptionStageRequest)
                                   .map(\.message), [], name)
            }
        }
        XCTAssertGreaterThan(count, 0)
    }

    func testTheFastDecoderPresetQuantizesTheWeightsAndTheCache() throws {
        let decoder = try descriptor("qwen3-4b")
        let fast = try XCTUnwrap(decoder.preset(withIdentifier: "fast"))
        XCTAssertTrue(fast.changesLoadOptions)
        let quick = try decoder.estimatedMemory(forOptions: fast.loadOptions)
        let published = try decoder.estimatedMemory(forOptions: nil)
        XCTAssertLessThan(quick.residentByteCount, published.residentByteCount / 2)
    }
}
