//
//  NFKMLXCatalogImageVideoTests.swift
//  InferKitMLXTests
//
//  The image and video models' catalog entries. Building descriptors and registering factories touches
//  no MLX, so every test runs under `swift test` without a Metal library.
//

import XCTest
import InferKit
@testable import InferKitMLX

final class NFKMLXCatalogImageVideoTests: XCTestCase {

    private static let allEntries = NFKMLXCatalogImage.entries + NFKMLXCatalogVideo.entries

    private var entries: [NFKMLXCatalogEntry] {
        Self.allEntries
    }

    private func entry(_ name: String) -> NFKMLXCatalogEntry? {
        entries.first { $0.identifier == name }
    }

    func testEveryEntryBuildsADescriptor() {
        for entry in entries {
            XCTAssertNoThrow(try entry.descriptor(), entry.identifier)
        }
    }

    func testEachIdentifierIsUniqueAndIsItsRegistryName() {
        let identifiers = entries.map(\.identifier)
        XCTAssertEqual(Set(identifiers).count, identifiers.count,
                       "duplicate identifiers: \(Dictionary(grouping: identifiers, by: { $0 }).filter { $1.count > 1 }.keys)")
        for entry in entries {
            XCTAssertEqual(entry.registryName, entry.identifier, entry.identifier)
            XCTAssertEqual(entry.variants.compactMap(\.registryName), [entry.identifier], entry.identifier)
        }
    }

    func testEveryRegistryNameIsRegisteredAfterRegisterAll() {
        NFKMLXReferenceModels.registerAll()
        let registered = Set(NFKMLXModelRegistry.registeredModelNames)
        for entry in entries {
            XCTAssertTrue(registered.contains(entry.identifier), "\(entry.identifier) is not registered")
        }
    }

    // A registered Stable Diffusion factory refuses, before it reads a file, a precision no parity test of the
    // release holds: float16 outside the releases that offer it, and bfloat16 on every release.
    func testTheStableDiffusionFactoriesRefuseAPrecisionNoParityTestHolds() {
        NFKMLXReferenceModels.registerAll()
        let absent = FileManager.default.temporaryDirectory.appendingPathComponent("sd-refusal-\(UUID().uuidString)")
        let refused = [("lcm-dreamshaper-v7", NFKModelPrecisionFloat16),
                       ("stable-diffusion-xl-base-1.0", NFKModelPrecisionFloat16),
                       ("lcm-lora-sdv1-5", NFKModelPrecisionFloat16),
                       ("stable-diffusion-v1-5", NFKModelPrecisionBFloat16), ("sdxl-turbo", NFKModelPrecisionBFloat16)]
        for (name, precision) in refused {
            XCTAssertThrowsError(try NFKMLXModelRegistry.backend(named: name, weightsURL: absent,
                                                                 options: [NFKModelLoadOptionPrecision: precision])) {
                XCTAssertTrue($0.localizedDescription.contains("has no parity check"), "\(name) \(precision): \($0)")
            }
        }
    }

    func testEveryEntryHasALicenseAndADefaultVariantWithASource() throws {
        for entry in entries {
            let descriptor = try entry.descriptor()
            XCTAssertNotNil(descriptor.license, entry.identifier)
            XCTAssertNotNil(descriptor.defaultVariant?.source, entry.identifier)
            XCTAssertFalse(descriptor.tasks.isEmpty, entry.identifier)
        }
    }

    func testEachSa2VAReleaseCarriesTheLicenseOfItsMostRestrictiveComponent() throws {
        let expected: [String: (name: String, restrictsCommercialUse: Bool)] = [
            "sa2va-1b": ("Apache License 2.0", false),
            "sa2va-4b": ("Qwen Research License", true),
            "sa2va-internvl3-2b": ("Apache License 2.0", false),
            "sa2va-qwen2.5-vl-3b": ("Qwen Research License", true),
            "sa2va-qwen3-vl-2b": ("Apache License 2.0", false),
            "sa2va-qwen3-vl-4b": ("Apache License 2.0", false),
            "sa2va-qwen3-vl-4b-sam3": ("SAM License", false),
            "sa2va-llava-1.5-7b": ("Llama 2 Community License", true),
        ]
        XCTAssertEqual(Set(NFKMLXCatalogImage.sa2VAEntries.map(\.identifier)), Set(expected.keys))
        for (identifier, license) in expected {
            let descriptor = try XCTUnwrap(entry(identifier)).descriptor()
            let stated = try XCTUnwrap(descriptor.license, identifier)
            XCTAssertEqual(stated.name, license.name, identifier)
            XCTAssertEqual(stated.restrictsCommercialUse, license.restrictsCommercialUse, identifier)
            XCTAssertFalse(stated.isGated, identifier)
            if license.name != "Apache License 2.0" {
                XCTAssertTrue(stated.note?.hasPrefix("The repository states Apache-2.0.") ?? false, identifier)
            }
        }
    }

    func testEveryRFDetrReleaseInTheCatalogIsApache() throws {
        let identifiers = (NFKMLXCatalogImage.rfDetrEntries + NFKMLXCatalogImage.rfDetrSegmentationEntries).map(\.identifier)
        XCTAssertEqual(identifiers.count, 12)
        for identifier in identifiers {
            let license = try XCTUnwrap(XCTUnwrap(entry(identifier)).descriptor().license, identifier)
            XCTAssertEqual(license.identifier, "Apache-2.0", identifier)
            XCTAssertFalse(license.restrictsCommercialUse, identifier)
        }
    }

    /// Asserts that the entry under `name` declares exactly the backend's key sets.
    private func assertPorts(_ name: String, inputs: Set<String>, parameters: Set<String>, outputs: Set<String>,
                             file: StaticString = #filePath, line: UInt = #line) {
        guard let entry = entry(name) else {
            XCTFail("no entry is named \(name)", file: file, line: line)
            return
        }
        XCTAssertEqual(Set(entry.inputs.map(\.key)), inputs, "\(name) inputs", file: file, line: line)
        XCTAssertEqual(Set(entry.parameters.map(\.key)), parameters, "\(name) parameters", file: file, line: line)
        XCTAssertEqual(Set(entry.outputs.map(\.key)), outputs, "\(name) outputs", file: file, line: line)
    }

    func testTheImageGeneratorsDeclareTheirBackendsKeys() throws {
        // An entry declares the adapter strengths for a load that holds adapters; a backend built without one does
        // not read them.
        let adapted: Set<String> = [NFKParameterAdapterStrengths]
        for name in [NFKMLXFlux.modelName, NFKMLXCatalogImage.fluxDevName] {
            assertPorts(name, inputs: NFKMLXFlux.backendInputKeys,
                        parameters: NFKMLXFlux.backendParameterKeys.union([NFKParameterAdapterStrengths]),
                        outputs: [NFKOutputImage])
        }
        for name in [NFKMLXFlux2.modelName] + NFKMLXCatalogImage.flux2AdditionalReleases.map(\.name) {
            assertPorts(name, inputs: NFKMLXFlux2.backendInputKeys,
                        parameters: NFKMLXFlux2.backendParameterKeys.union(adapted), outputs: [NFKOutputImage])
        }
        for name in [NFKMLXSD3Generator.modelName] + NFKMLXCatalogImage.sd3AdditionalReleases.map(\.name) {
            assertPorts(name, inputs: NFKMLXSD3Generator.backendInputKeys,
                        parameters: NFKMLXSD3Generator.backendParameterKeys.union(adapted), outputs: [NFKOutputImage])
        }
        let large = try XCTUnwrap(entry("sd3.5-large")).descriptor()
        XCTAssertEqual(large.option(withKey: NFKParameterSteps)?.defaultValue as? Int, 28)
        XCTAssertEqual(large.option(withKey: NFKParameterGuidanceScale)?.defaultValue as? Double, 3.5)
        let turbo = try XCTUnwrap(entry(NFKMLXCatalogImage.sd35LargeTurboName)).descriptor()
        XCTAssertEqual(turbo.option(withKey: NFKParameterSteps)?.defaultValue as? Int, 4)
        XCTAssertEqual(turbo.option(withKey: NFKParameterGuidanceScale)?.defaultValue as? Double, 0)
        assertPorts(NFKMLXFluxControlNetGenerator.modelName, inputs: NFKMLXFluxControlNetGenerator.backendInputKeys,
                    parameters: NFKMLXFluxControlNetGenerator.backendParameterKeys, outputs: [NFKOutputImage])
        assertPorts(NFKMLXSD3ControlNetGenerator.modelName, inputs: NFKMLXSD3ControlNetGenerator.backendInputKeys,
                    parameters: NFKMLXSD3ControlNetGenerator.backendParameterKeys, outputs: [NFKOutputImage])
        for name in [NFKMLXSANAGenerator.modelName, NFKMLXCatalogImage.sana1600MName] {
            assertPorts(name, inputs: NFKMLXSANAGenerator.backendInputKeys,
                        parameters: NFKMLXSANAGenerator.backendParameterKeys.union(adapted), outputs: [NFKOutputImage])
        }
        for name in [NFKMLXZImageGenerator.modelName, NFKMLXCatalogImage.zImageBaseName] {
            assertPorts(name, inputs: NFKMLXZImageGenerator.backendInputKeys,
                        parameters: NFKMLXZImageGenerator.backendParameterKeys.union(adapted), outputs: [NFKOutputImage])
        }
        assertPorts(NFKMLXQwenImageGenerator.modelName, inputs: NFKMLXQwenImageGenerator.backendInputKeys,
                    parameters: NFKMLXQwenImageGenerator.backendParameterKeys, outputs: [NFKOutputImage])
    }

    // An entry declares the adapter strengths for a load that holds adapters; a backend built without one
    // does not read them.
    func testTheStableDiffusionReleasesDeclareTheirBackendsKeys() {
        for model in NFKMLXCatalogImage.stableDiffusionReleases {
            let backend = NFKMLXBackend(model: model)
            assertPorts(NFKMLXCatalogImage.stableDiffusionName(model), inputs: backend.supportedInputKeys,
                        parameters: backend.supportedParameterKeys.union([NFKParameterAdapterStrengths]),
                        outputs: backend.supportedOutputKeys)
        }
        for adapter in NFKMLXCatalogImage.stableDiffusionAdapters {
            let backend = NFKMLXBackend(model: adapter.base)
            assertPorts(adapter.name, inputs: backend.supportedInputKeys,
                        parameters: backend.supportedParameterKeys.union([NFKParameterAdapterStrengths]),
                        outputs: backend.supportedOutputKeys)
        }
    }

    func testEachStableDiffusionAdapterListsItsBaseReleaseAndItsFileAtItsTrainedSchedule() throws {
        let adapters = NFKMLXCatalogImage.stableDiffusionAdapters
        XCTAssertEqual(adapters.map(\.name), ["lcm-lora-sdv1-5", "sdxl-lightning-4step-lora", "hyper-sd15-4steps-lora",
                                              "hyper-sdxl-4steps-lora", "hyper-sd15-8steps-cfg-lora",
                                              "hyper-sdxl-8steps-cfg-lora", "hyper-sd15-1step-lora",
                                              "hyper-sdxl-1step-lora"])
        for adapter in adapters {
            let descriptor = try XCTUnwrap(entry(adapter.name)).descriptor()
            let base = try XCTUnwrap(entry(NFKMLXCatalogImage.stableDiffusionName(adapter.base))).descriptor()
            let source = try XCTUnwrap(descriptor.defaultVariant?.source)
            let baseSource = try XCTUnwrap(base.defaultVariant?.source)
            XCTAssertEqual(source.repository, baseSource.repository, adapter.name)
            XCTAssertEqual(source.files.filter { !$0.overridesSource }.map(\.path), baseSource.files.map(\.path),
                           adapter.name)
            let adapterFiles = source.files.filter(\.overridesSource)
            XCTAssertEqual(adapterFiles.map(\.path), [adapter.weightsPath], adapter.name)
            XCTAssertEqual(adapterFiles.first?.repository, adapter.repository, adapter.name)
            XCTAssertEqual(adapterFiles.first?.role, NFKModelFileRoleWeights, adapter.name)
            XCTAssertEqual(adapterFiles.first?.isOptional, false, adapter.name)
            XCTAssertEqual(descriptor.option(withKey: NFKParameterSteps)?.defaultValue as? Int,
                           adapter.configuration.steps, adapter.name)
            XCTAssertEqual(adapter.configuration.sampler, adapter.sampler, adapter.name)
        }
        let lcm = try XCTUnwrap(entry("lcm-lora-sdv1-5")).descriptor()
        XCTAssertEqual(lcm.option(withKey: NFKParameterSteps)?.defaultValue as? Int, 4)
        XCTAssertEqual(lcm.option(withKey: NFKParameterGuidanceScale)?.defaultValue as? Double, 1)
        let lightning = try XCTUnwrap(entry("sdxl-lightning-4step-lora")).descriptor()
        XCTAssertEqual(lightning.option(withKey: NFKParameterSteps)?.defaultValue as? Int, 4)
        XCTAssertEqual(lightning.option(withKey: NFKParameterGuidanceScale)?.defaultValue as? Double, 0)
        XCTAssertEqual(lightning.option(withKey: NFKParameterWidth)?.defaultValue as? Int, 1024)
        let hyperFour = try XCTUnwrap(entry("hyper-sdxl-4steps-lora")).descriptor()
        XCTAssertEqual(hyperFour.option(withKey: NFKParameterSteps)?.defaultValue as? Int, 4)
        XCTAssertEqual(hyperFour.option(withKey: NFKParameterGuidanceScale)?.defaultValue as? Double, 0)
        let hyperCFG = try XCTUnwrap(entry("hyper-sd15-8steps-cfg-lora")).descriptor()
        XCTAssertEqual(hyperCFG.option(withKey: NFKParameterSteps)?.defaultValue as? Int, 8)
        XCTAssertEqual(hyperCFG.option(withKey: NFKParameterGuidanceScale)?.defaultValue as? Double, 5)
        let unified = try XCTUnwrap(entry("hyper-sd15-1step-lora")).descriptor()
        XCTAssertEqual(unified.option(withKey: NFKParameterSteps)?.defaultValue as? Int, 1)
        XCTAssertEqual(unified.option(withKey: NFKParameterGuidanceScale)?.defaultValue as? Double, 0)
        XCTAssertEqual(NFKMLXCatalogImage.hyperSDAdapters.count, 6)
        XCTAssertTrue(NFKMLXCatalogImage.hyperSDAdapters.allSatisfy { $0.repository == "ByteDance/Hyper-SD" })
    }

    func testTheConceptSegmentersDeclareTheirBackendsKeys() {
        for name in [NFKMLXSAM3.modelName, NFKMLXCatalogImage.sam31Name] {
            assertPorts(name, inputs: NFKMLXSAM3.backendInputKeys, parameters: NFKMLXSAM3.backendParameterKeys,
                        outputs: [NFKOutputDetections, NFKOutputMask])
        }
    }

    func testTheVideoModelsDeclareTheirBackendsKeys() {
        assertPorts(NFKMLXLTXVideoGenerator.modelName, inputs: NFKMLXLTXVideoGenerator.backendInputKeys,
                    parameters: NFKMLXLTXVideoGenerator.backendParameterKeys.union([NFKParameterAdapterStrengths]),
                    outputs: [NFKOutputVideo])
        for name in [NFKMLXWanVideoGenerator.modelName] + NFKMLXCatalogVideo.wanAdditionalReleases.map(\.name) {
            assertPorts(name, inputs: name == "wan2.2-ti2v-5b" ? NFKMLXWanVideoGenerator.firstFrameInputKeys
                                                                 : NFKMLXWanVideoGenerator.backendInputKeys,
                        parameters: NFKMLXWanVideoGenerator.backendParameterKeys, outputs: [NFKOutputVideo])
        }
        assertPorts("wan2.2-t2v-a14b", inputs: NFKMLXWanVideoGenerator.backendInputKeys,
                    parameters: NFKMLXWanVideoGenerator.expertParameterKeys, outputs: [NFKOutputVideo])
        assertPorts("wan2.2-i2v-a14b", inputs: NFKMLXWanVideoGenerator.imageToVideoInputKeys,
                    parameters: NFKMLXWanVideoGenerator.expertParameterKeys, outputs: [NFKOutputVideo])
        let sam2VideoNames = [NFKMLXSAM2.videoModelName]
            + NFKMLXCatalogImage.sam2AdditionalReleases.map(NFKMLXCatalogVideo.sam2VideoName)
        for name in sam2VideoNames {
            assertPorts(name, inputs: NFKMLXSAM2.videoInputKeys, parameters: NFKMLXSAM2.videoParameterKeys,
                        outputs: [NFKOutputVideo, NFKOutputStructured])
        }
    }

    func testTheConditionedVideoModelsDeclareTheirBackendsKeys() {
        for variant in NFKMLXWanFunVariant.allCases {
            assertPorts(variant.modelName, inputs: NFKMLXWanFunGenerator.backendInputKeys(variant),
                        parameters: NFKMLXWanFunGenerator.backendParameterKeys, outputs: [NFKOutputVideo])
        }
        for name in [NFKMLXWanAnimateGenerator.modelName, NFKMLXWanAnimateGenerator.distilledModelName] {
            assertPorts(name, inputs: NFKMLXWanAnimateGenerator.backendInputKeys,
                        parameters: NFKMLXWanAnimateGenerator.backendParameterKeys, outputs: [NFKOutputVideo])
        }
        for name in NFKMLXSkyReelsV2Generator.releases.map(\.name) {
            assertPorts(name, inputs: NFKMLXSkyReelsV2Generator.backendInputKeys,
                        parameters: NFKMLXSkyReelsV2Generator.backendParameterKeys, outputs: [NFKOutputVideo])
        }
        let models: [(name: String, inputs: Set<String>, parameters: Set<String>)] = [
            (NFKMLXWanS2VGenerator.modelName, NFKMLXWanS2VGenerator.backendInputKeys,
             NFKMLXWanS2VGenerator.backendParameterKeys),
            (NFKMLXWanDancerGenerator.modelName, NFKMLXWanDancerGenerator.backendInputKeys,
             NFKMLXWanDancerGenerator.backendParameterKeys),
            (NFKMLXSelfForcingGenerator.modelName, NFKMLXSelfForcingGenerator.backendInputKeys,
             NFKMLXSelfForcingGenerator.backendParameterKeys),
            (NFKMLXKreaRealtimeGenerator.modelName, NFKMLXKreaRealtimeGenerator.backendInputKeys,
             NFKMLXKreaRealtimeGenerator.backendParameterKeys),
            (NFKMLXSkyReelsV3ReferenceGenerator.modelName, NFKMLXSkyReelsV3ReferenceGenerator.backendInputKeys,
             NFKMLXSkyReelsV3ReferenceGenerator.backendParameterKeys),
            (NFKMLXSkyReelsV3ExtensionGenerator.modelName, NFKMLXSkyReelsV3ExtensionGenerator.backendInputKeys,
             NFKMLXSkyReelsV3ExtensionGenerator.backendParameterKeys),
            (NFKMLXSkyReelsV3AvatarGenerator.modelName, NFKMLXSkyReelsV3AvatarGenerator.backendInputKeys,
             NFKMLXSkyReelsV3AvatarGenerator.backendParameterKeys),
        ]
        for model in models {
            assertPorts(model.name, inputs: model.inputs, parameters: model.parameters, outputs: [NFKOutputVideo])
        }
    }

    func testTheUnifiedImageModelsDeclareTheirBackendsKeys() {
        for name in [NFKMLXFlux3.modelName, NFKMLXFlux3.baseModelName] {
            assertPorts(name, inputs: NFKMLXFlux3.backendInputKeys,
                        parameters: NFKMLXFlux3.backendParameterKeys.union([NFKParameterAdapterStrengths]),
                        outputs: [NFKOutputImage])
        }
        assertPorts(NFKMLXBagel.modelName, inputs: NFKMLXBagel.backendInputKeys,
                    parameters: NFKMLXBagel.backendParameterKeys, outputs: [NFKOutputText, NFKOutputImage])
    }

    func testEachControlNetNamesTheBaseReleaseItSteers() throws {
        let controlNets: [(name: String, repository: String, base: String, components: [NFKMLXReleaseComponent])] = [
            (NFKMLXFluxControlNetGenerator.modelName, NFKMLXFluxControlNetGenerator.controlNetReleaseRepo,
             NFKMLXFluxControlNetGenerator.releaseRepo, NFKMLXFlux.releaseComponents),
            (NFKMLXSD3ControlNetGenerator.modelName, NFKMLXSD3ControlNetGenerator.controlNetReleaseRepo,
             NFKMLXSD3ControlNetGenerator.releaseRepo, NFKMLXSD3Generator.releaseComponents),
        ]
        for controlNet in controlNets {
            let source = try XCTUnwrap(try XCTUnwrap(entry(controlNet.name)).descriptor().defaultVariant?.source)
            XCTAssertEqual(source.repository, controlNet.repository, controlNet.name)
            let base = source.files.filter { $0.repository == controlNet.base }
            XCTAssertEqual(base.map(\.path), NFKMLXCatalogImage.componentFiles(controlNet.components).map(\.path),
                           controlNet.name)
            XCTAssertTrue(source.files.filter { $0.repository == nil }.allSatisfy { !$0.path.contains("/") }, controlNet.name)
        }
    }

    func testEachCLIPReleaseReadsItsTokenizerFromItsRepositoryAndItsCheckpointFromOpenAI() throws {
        for variant in NFKMLXCatalogImage.clipReleases {
            let release = NFKMLXCLIP.release(for: variant)
            let name = NFKMLXCLIP.specs(for: variant).name
            let descriptor = try XCTUnwrap(entry(name)).descriptor()
            let source = try XCTUnwrap(descriptor.defaultVariant?.source)
            XCTAssertEqual(source.kind, NFKModelSourceKindHuggingFace, name)
            XCTAssertEqual(source.repository, release.repository, name)
            XCTAssertEqual(source.revision?.count, 40, "\(name) pins a commit")
            XCTAssertEqual(source.layout, NFKModelSourceLayoutDirectory, name)
            XCTAssertFalse(source.requiresConversion, "\(name): the native reader loads OpenAI's TorchScript archive")
            XCTAssertEqual(source.files.map(\.path), NFKMLXCLIP.tokenizerFiles + [release.checkpointName], name)
            XCTAssertEqual(source.files.last?.url, release.download, name)
            XCTAssertEqual(source.files.last?.role, NFKModelFileRoleWeights, name)
            XCTAssertEqual(descriptor.inputs.map(\.key), [NFKInputImage, NFKInputPrompt], name)
            XCTAssertFalse(descriptor.inputs.contains(where: \.isRequired), "\(name) embeds either input alone")
        }
    }

    func testSourcesTheLoaderCannotReadAsServedSayWhy() throws {
        let sam31 = try XCTUnwrap(try XCTUnwrap(entry(NFKMLXCatalogImage.sam31Name)).descriptor().defaultVariant?.source)
        XCTAssertTrue(sam31.requiresConversion)
        XCTAssertTrue(sam31.files.contains { $0.path == NFKMLXCatalogImage.sam31Checkpoint && $0.role == NFKModelFileRoleWeights })
        XCTAssertNotNil(sam31.extensions["note"] as? String)

        let mirrored = try XCTUnwrap(try XCTUnwrap(entry("stable-diffusion-2-1-base")).descriptor().defaultVariant?.source)
        XCTAssertEqual(mirrored.repository, "sd2-community/stable-diffusion-2-1-base")
        XCTAssertEqual(mirrored.revision, NFKMLXStableDiffusionRelease(.stableDiffusion21Base).revision)
        XCTAssertEqual(mirrored.revision?.count, 40)
        XCTAssertNil(mirrored.extensions["publiclyServed"])
        XCTAssertNotNil(mirrored.extensions["note"] as? String)
    }

    func testEveryReleasedSizeHasItsOwnName() {
        let names = Set(entries.map(\.identifier))
        let expected = ["sam-vit-b", "sam-vit-l", "sam-vit-h", "swinir-classical-x4", "nafnet-reds",
                        "yolov8x", "sam2.1-hiera-large", "sam2-hiera-tiny-video", "flux.1-dev", "sd3.5-large", "sd3.5-large-turbo",
                        "florence-2-base", "trocr-small-printed", "vjepa2-vitg-fpc32-384-diving48",
                        "stable-diffusion-v1-5", "sdxl-turbo", "stable-diffusion-xl-base-1.0", "lcm-dreamshaper-v7",
                        "lcm-lora-sdv1-5", "sdxl-lightning-4step-lora", "hyper-sd15-4steps-lora",
                        "hyper-sdxl-4steps-lora", "hyper-sd15-8steps-cfg-lora", "hyper-sdxl-8steps-cfg-lora",
                        "hyper-sd15-1step-lora", "hyper-sdxl-1step-lora"]
        for name in expected {
            XCTAssertTrue(names.contains(name), name)
        }
    }

    func testTheGeneratorsDefaultToTheirReleasesSettings() throws {
        let expected: [(name: String, steps: Int, guidance: Double)] = [
            (NFKMLXCatalogImage.fluxDevName, 28, 3.5), (NFKMLXFlux.modelName, 4, 3.5),
            (NFKMLXFlux2.modelName, 4, 1), ("flux.2-klein-9b", 4, 1), ("flux.2-klein-9b-kv", 4, 1),
            ("flux.2-klein-base-4b", 50, 4), ("flux.2-klein-base-9b", 50, 4),
            (NFKMLXZImageGenerator.modelName, 8, 0), (NFKMLXCatalogImage.zImageBaseName, 50, 4),
            (NFKMLXSD3Generator.modelName, 40, 4.5), ("sd3-medium", 28, 7),
            (NFKMLXSDUpscaler.modelName, 75, 9),
        ]
        let catalog = Dictionary(entries.map { ($0.identifier, $0) }, uniquingKeysWith: { first, _ in first })
        for release in expected {
            let descriptor = try XCTUnwrap(catalog[release.name], release.name).descriptor()
            XCTAssertEqual(descriptor.option(withKey: NFKParameterSteps)?.defaultValue as? Int, release.steps, release.name)
            XCTAssertEqual(descriptor.option(withKey: NFKParameterGuidanceScale)?.defaultValue as? Double, release.guidance,
                           release.name)
            if release.name == NFKMLXSDUpscaler.modelName {
                XCTAssertTrue(descriptor.inputs.map(\.key).contains(NFKInputPrompt))
            }
        }
        let lcm = try XCTUnwrap(catalog["lcm-dreamshaper-v7"]).descriptor()
        XCTAssertEqual(lcm.option(withKey: NFKParameterWidth)?.defaultValue as? Int, 768)
    }

    // Both registration paths, the catalog's and the load options', apply these where the files do not say.
    func testEachLoadPathTakesTheReleasesOwnSettings() {
        let expected: [(name: String, steps: Int, guidance: Float)] = [
            ("sd3.5-large", 28, 3.5), (NFKMLXCatalogImage.sd35LargeTurboName, 4, 0), ("sd3-medium", 28, 7),
            ("flux.2-klein-9b-kv", 4, 1), ("flux.2-klein-9b", 4, 1), ("flux.2-klein-base-4b", 50, 4),
            ("flux.2-klein-base-9b", 50, 4),
        ]
        for release in expected {
            let sampling = NFKMLXCatalogImage.releaseSampling(named: release.name)
            XCTAssertEqual(sampling?.steps, release.steps, release.name)
            XCTAssertEqual(sampling?.guidance, release.guidance, release.name)
        }
        XCTAssertNil(NFKMLXCatalogImage.releaseSampling(named: NFKMLXSD3Generator.modelName), "the factory reads SD3.5 Medium")
        XCTAssertNil(NFKMLXCatalogImage.releaseSampling(named: NFKMLXFlux2.modelName), "the factory reads is_distilled")
    }
}
