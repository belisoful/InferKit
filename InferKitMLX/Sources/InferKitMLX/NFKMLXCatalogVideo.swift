//
//  NFKMLXCatalogVideo.swift
//  InferKitMLX
//
//  The catalog entries of the video models: video generation, frame interpolation, optical flow, video
//  super-resolution, video matting, video segmentation, video tokenization, and video understanding.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit

/// The catalog entries of the video models, and the registrations their registry names need.
///
/// @discussion The entries are built with ``NFKMLXCatalogImage``'s helpers, so an image model and its
/// clip backend describe their sources and licenses alike.
enum NFKMLXCatalogVideo {

    /// The video models' entries, in the order ``NFKMLXModelDescriptors`` lists them.
    static var entries: [NFKMLXCatalogEntry] {
        interpolators + [raft] + superResolvers + rvmClipEntries + sam2VideoEntries + generators
            + cosmosTokenizerEntries + vJEPA2Entries
    }

    /// Registers the video models that have a factory and no registry name, under the names their entries
    /// give. ``NFKMLXReferenceModels/registerAll()`` calls it.
    static func registerAdditionalModels() {
        for release in NFKMLXCatalogImage.sam2AdditionalReleases {
            NFKMLXModelRegistry.register(name: sam2VideoName(release)) { weightsURL in
                try NFKMLXSAM2.videoBackend(variant: release.variant, release: release.release, weightsURL: weightsURL)
            }
        }
        for release in wanAdditionalReleases + wanExpertReleases {
            NFKMLXGenerationBackend.registerDirectoryModel(release.name) {
                try NFKMLXWanVideoGenerator.backend(directoryURL: $0)
            }
        }
        for release in vJEPA2Releases {
            NFKMLXGenerationBackend.registerDirectoryModel(release.name) { try NFKMLXVJEPA2.backend(directoryURL: $0) }
        }
    }

    // MARK: - Ports

    /// The first of two frames a two-frame model reads.
    static var firstFrameInput: NFKModelPort {
        .input(NFKMLXRIFE.frame0Key, required: true, valueType: NFKModelValueTypeImage, title: "First frame",
               help: "The earlier frame.")
    }

    /// The second of two frames a two-frame model reads.
    static var secondFrameInput: NFKModelPort {
        .input(NFKMLXRIFE.frame1Key, required: true, valueType: NFKModelValueTypeImage, title: "Second frame",
               help: "The later frame, at the first frame's size.")
    }

    /// The clip an `NFKMLXVideoBackend` reads.
    static func clipInput(_ help: String) -> NFKModelPort {
        .input(NFKInputVideo, required: true, title: "Clip", help: help)
    }

    /// The clip a video backend writes.
    static func clipOutput(_ help: String) -> NFKModelPort {
        .output(NFKOutputVideo, required: true, title: "Clip", help: help)
    }

    /// The frame rate an `NFKMLXVideoBackend` writes its clip at.
    static func frameRateOption(_ help: String) -> NFKModelOption {
        .option(NFKParameterFramesPerSecond, title: "Frame rate", help: help, minimum: 1)
    }

    // MARK: - Frame interpolation

    static let rifeLicense = NFKModelLicense.mit(url: "https://github.com/hzwer/ECCV2022-RIFE/blob/main/LICENSE",
                                                 note: "Served from a Hugging Face mirror of the authors' release.")

    static let rifeSource = NFKMLXCatalogImage.hubFile("yow46228/RIFE", "flownet.pkl", requiresConversion: false)

    static let rifeV4License = NFKModelLicense.mit(url: "https://github.com/hzwer/Practical-RIFE/blob/main/LICENSE")

    static let rifeV4Source = NFKMLXCatalogImage.releasePage("https://github.com/hzwer/Practical-RIFE", requiresConversion: true)

    static var interpolators: [NFKMLXCatalogEntry] {
        [
            NFKMLXCatalogImage.model(NFKMLXRIFE.modelName, "RIFE HDv3", family: "rife",
                                     summary: "A frame interpolator that synthesizes the frame midway between two frames.",
                                     tasks: [NFKModelTaskFrameInterpolation],
                                     inputs: [firstFrameInput, secondFrameInput],
                                     outputs: [NFKMLXCatalogImage.imageOutput("The frame midway between the two.",
                                                                              title: "Middle frame")],
                                     license: rifeLicense, source: rifeSource),
            NFKMLXCatalogImage.model(NFKMLXRIFE.clipModelName, "RIFE HDv3 (clip)", family: "rife",
                                     summary: "A frame interpolator that doubles a clip's frame rate.",
                                     tasks: [NFKModelTaskFrameInterpolation],
                                     inputs: [clipInput("The clip to interpolate.")],
                                     outputs: [clipOutput("The clip with a synthesized frame between each adjacent pair: n frames become 2n − 1.")],
                                     parameters: [frameRateOption("The frame rate the clip is written at. Twice the source's when absent.")],
                                     license: rifeLicense, source: rifeSource),
            NFKMLXCatalogImage.model(NFKMLXRIFEv4.modelName, "RIFE v4.13", family: "rife",
                                     summary: "A frame interpolator that synthesizes the frame at any point between two frames.",
                                     tasks: [NFKModelTaskFrameInterpolation],
                                     inputs: [firstFrameInput, secondFrameInput],
                                     outputs: [NFKMLXCatalogImage.imageOutput("The frame at the timestep between the two.",
                                                                              title: "Interpolated frame")],
                                     parameters: [.option(NFKMLXRIFEv4.timestepKey, kind: NFKModelOptionKindNumber,
                                                          title: "Timestep",
                                                          help: "Where the frame lands between the first frame (0) and the second (1).",
                                                          defaultValue: 0.5, minimum: 0, maximum: 1)],
                                     license: rifeV4License, source: rifeV4Source),
            NFKMLXCatalogImage.model(NFKMLXRIFEv4.clipModelName, "RIFE v4.13 (clip)", family: "rife",
                                     summary: "A frame interpolator that doubles a clip's frame rate.",
                                     tasks: [NFKModelTaskFrameInterpolation],
                                     inputs: [clipInput("The clip to interpolate.")],
                                     outputs: [clipOutput("The clip with the frame at timestep 0.5 between each adjacent pair: n frames become 2n − 1.")],
                                     parameters: [frameRateOption("The frame rate the clip is written at. Twice the source's when absent.")],
                                     license: rifeV4License, source: rifeV4Source),
        ]
    }

    // MARK: - Optical flow

    static var raft: NFKMLXCatalogEntry {
        NFKMLXCatalogImage.model(NFKMLXRAFT.modelName, "RAFT (Things)", family: "raft",
                                 summary: "An optical-flow estimator of each pixel's motion between two frames.",
                                 tasks: [NFKModelTaskOpticalFlow],
                                 inputs: [firstFrameInput, secondFrameInput],
                                 outputs: [NFKMLXCatalogImage.imageOutput(
                                     "The motion from the first frame to the second as a packed flow map: red 0.5 + dx / 64, "
                                         + "green 0.5 + dy / 64, blue 0, so mid-gray is no motion and each component clips at ±32 pixels.",
                                     title: "Flow")],
                                 license: .license("BSD-3-Clause", name: "BSD 3-Clause License",
                                                   url: "https://github.com/princeton-vl/RAFT/blob/master/LICENSE"),
                                 source: NFKMLXCatalogImage.download("https://dl.dropboxusercontent.com/s/4j4z58wuv8o0mfz/models.zip",
                                                                     requiresConversion: true))
    }

    // MARK: - Video super-resolution and matting

    static let basicVSRSource = NFKMLXCatalogImage.download(
        "https://download.openmmlab.com/mmediting/restorers/basicvsr/basicvsr_reds4_20120409-0e599677.pth",
        requiresConversion: false)

    static let basicVSRLicense = NFKModelLicense.license("Apache-2.0", name: "Apache License 2.0",
                                                         url: "https://github.com/open-mmlab/mmagic/blob/main/LICENSE")

    static var superResolvers: [NFKMLXCatalogEntry] {
        [
            NFKMLXCatalogImage.model(NFKMLXVideoSR.modelName, "BasicVSR (REDS4, one frame)", family: "basicvsr",
                                     summary: "A video upscaler that enlarges one frame ×4 without its neighbors.",
                                     tasks: [NFKModelTaskUpscaling],
                                     inputs: [NFKMLXCatalogImage.imageInput("The frame to enlarge.", title: "Frame")],
                                     outputs: [NFKMLXCatalogImage.imageOutput("The frame at four times its width and height.",
                                                                              title: "Frame")],
                                     license: basicVSRLicense, source: basicVSRSource),
            NFKMLXCatalogImage.model(NFKMLXVideoSR.clipModelName, "BasicVSR (REDS4)", family: "basicvsr",
                                     summary: "A video upscaler that enlarges a clip ×4, each frame drawing on the frames around it.",
                                     tasks: [NFKModelTaskUpscaling],
                                     inputs: [clipInput("The clip to enlarge.")],
                                     outputs: [clipOutput("The clip at four times its width and height.")],
                                     parameters: [frameRateOption("The frame rate the clip is written at. The source's when absent.")],
                                     license: basicVSRLicense, source: basicVSRSource),
        ]
    }

    static var rvmClipEntries: [NFKMLXCatalogEntry] {
        NFKMLXCatalogImage.rvmReleases.map { variant in
            let release = NFKMLXCatalogImage.rvmRelease(variant)
            return NFKMLXCatalogImage.model(NFKMLXRVM.clipModelName(variant: variant),
                                            "Robust Video Matting \(release.encoder)", family: "robust-video-matting",
                                            summary: "A human matter that mattes a clip, each frame drawing on the frames before it.",
                                            tasks: [NFKModelTaskMatting],
                                            inputs: [clipInput("The clip to matte.")],
                                            outputs: [clipOutput("The alpha matte of every frame as a clip.")],
                                            parameters: [frameRateOption("The frame rate the clip is written at. The source's when absent.")],
                                            license: NFKMLXCatalogImage.rvmLicense,
                                            source: NFKMLXCatalogImage.download(release.address, requiresConversion: false))
        }
    }

    // MARK: - Video segmentation

    /// The video backend's registry name for a SAM 2 size and release.
    static func sam2VideoName(_ release: NFKMLXCatalogImage.SAM2Release) -> String {
        NFKMLXCatalogImage.sam2Name(release) + "-video"
    }

    static var sam2VideoEntries: [NFKMLXCatalogEntry] {
        let defaultRelease = NFKMLXCatalogImage.sam2DefaultRelease
        return ([defaultRelease] + NFKMLXCatalogImage.sam2AdditionalReleases).map { release in
            let isDefault = release.variant == defaultRelease.variant && release.release == defaultRelease.release
            return NFKMLXCatalogImage.model(isDefault ? NFKMLXSAM2.videoModelName : sam2VideoName(release),
                                            NFKMLXCatalogImage.sam2DisplayName(release) + " (video)", family: "sam2",
                                            summary: "A promptable segmenter that tracks an object through a clip from a prompt on its first frame.",
                                            tasks: [NFKModelTaskSegmentation],
                                            inputs: [clipInput("The clip to track the object through.")],
                                            outputs: [clipOutput("The object's mask on every frame as a clip."),
                                                      .output(NFKOutputStructured, required: true, title: "Scores",
                                                              help: "The tracker's object score on each frame.")],
                                            parameters: [.option(NFKSAMPointKey, kind: NFKModelOptionKindJSON, title: "Point",
                                                                 help: "A click on the object on the first frame, an array [x, y] in pixels."),
                                                         .option(NFKMLXSAM2ParameterKey.box, kind: NFKModelOptionKindJSON,
                                                                 title: "Box",
                                                                 help: "A box around the object on the first frame, an array [x0, y0, x1, y1] in pixels. With neither a point nor a box the frame's center is clicked.")],
                                            license: NFKMLXCatalogImage.apacheSAM2,
                                            source: NFKMLXCatalogImage.sam2Source(release))
        }
    }

    // MARK: - Video generation

    static var generators: [NFKMLXCatalogEntry] {
        [ltxVideo] + ltx2Entries + wanEntries + wanExpertEntries + wanAnimateEntries + wanFunEntries + [wanVACEFun, wanS2V, wanDancer] + skyReelsEntries
            + [selfForcing, kreaRealtime, skyReelsV3Reference, skyReelsV3Extension, skyReelsV3Avatar]
    }

    /// The options a text-to-video generator reads. `frames` is nil where the model chooses the length.
    static func videoOptions(frames: Int?, width: Int?, height: Int?, framesPerSecond: Double?, frameRateHelp: String,
                             steps: Int, guidance: Double, framesHelp: String = "",
                             sizeHelp: String = "") -> [NFKModelOption] {
        [.option(NFKParameterFrameCount, title: "Frames", help: "The frames generated." + framesHelp, defaultValue: frames,
                 minimum: 1, step: 1),
         NFKMLXCatalogImage.widthOption(width, help: "The clip width in pixels." + sizeHelp),
         NFKMLXCatalogImage.heightOption(height, help: "The clip height in pixels." + sizeHelp),
         .option(NFKParameterFramesPerSecond, title: "Frame rate", help: frameRateHelp, defaultValue: framesPerSecond,
                 minimum: 1),
         NFKMLXCatalogImage.seedOption(0), NFKMLXCatalogImage.stepsOption(steps),
         NFKMLXCatalogImage.guidanceOption(guidance,
                                           help: "The classifier-free guidance weight. Above 1 the clip guides against the negative prompt.")]
    }

    static var promptInputs: [NFKModelPort] {
        [.input(NFKInputPrompt, required: true, title: "Prompt", help: "What to film."),
         .input(NFKInputNegativePrompt, title: "Negative prompt", help: "What to steer away from.")]
    }

    static var ltxVideo: NFKMLXCatalogEntry {
        var entry = NFKMLXCatalogImage.model(NFKMLXLTXVideoGenerator.modelName, "LTX-Video 0.9.0", family: "ltx-video",
                                             summary: "A diffusion transformer that films a clip from a prompt.",
                                             tasks: [NFKModelTaskVideoGeneration],
                                             inputs: promptInputs,
                                             outputs: [clipOutput("The generated clip as a QuickTime movie.")],
                                             parameters: videoOptions(frames: 121, width: 704, height: 480, framesPerSecond: 25,
                                                                      frameRateHelp: "The frame rate the clip is conditioned on and written at.",
                                                                      steps: 50, guidance: 3,
                                                                      framesHelp: ltxFramesHelp, sizeHelp: ltxSizeHelp),
                                             license: .license(nil, name: "LTX Video 0.9 RAIL-M License",
                                                               url: "https://huggingface.co/Lightricks/LTX-Video/blob/main/ltx-video-2b-v0.9.license.txt",
                                                               note: "Use restrictions apply."),
                                             source: NFKMLXCatalogImage.hubRelease(NFKMLXLTXVideoGenerator.releaseRepo,
                                                                                   components: NFKMLXLTXVideoGenerator.releaseComponents),
                                             residencies: NFKMLXCatalogImage.stagedResidencies)
        entry.takesAdapters(trainedOn: [NFKMLXLTXVideoGenerator.releaseRepo])
        return entry
    }

    /// How an LTX release rounds a frame count: down to one more than a multiple of 8, as the reference rounds it.
    static let ltxFramesHelp = " Rounded down to one more than a multiple of 8."
    /// How an LTX release rounds a side: down to a multiple of 32, a size the reference refuses.
    static let ltxSizeHelp = " Rounded down to a multiple of 32."

    /// How a Wan release rounds a frame count: down to one more than a multiple of 4.
    static let wanFramesHelp = " Rounded down to one more than a multiple of 4."

    /// How a Wan release rounds a side: down to a multiple of `grid` (16, or 32 for Wan 2.2 TI2V-5B).
    static func wanSizeHelp(grid: Int) -> String { " Rounded down to a multiple of \(grid)." }

    /// LTX-2.5's prompt enhancement, which reads the release's `prompt_enhancer/` and `processor/` where its
    /// directory holds them.
    static var ltx2PromptEnhancementOption: NFKModelOption {
        .option(NFKMLXLTX2ParameterKey.promptEnhancement, kind: NFKModelOptionKindBoolean, title: "Enhance the prompt",
                help: "Rewrites the prompt as a long audio-visual caption with the release's Gemma 4 E2B enhancer "
                    + "before generating. Needs the release's prompt_enhancer/ and processor/ folders (about 10 GB).",
                defaultValue: false)
    }

    /// The guidance options LTX-2's sampler reads beside the video's classifier-free guidance. A distilled
    /// transformer samples unguided by default: soundtrack and modality guidance 1, spatio-temporal guidance 0.
    static func ltx2GuidanceOptions(distilled: Bool) -> [NFKModelOption] {
        [.option(NFKMLXLTX2ParameterKey.audioGuidanceScale, title: "Soundtrack guidance",
                 help: "The soundtrack's classifier-free guidance weight.", defaultValue: distilled ? 1 : 7, minimum: 0),
         .option(NFKMLXLTX2ParameterKey.spatioTemporalGuidanceScale, title: "Spatio-temporal guidance",
                 help: "The weight of the pass whose self-attention is perturbed. 0 skips that pass.",
                 defaultValue: distilled ? 0 : 1, minimum: 0),
         .option(NFKMLXLTX2ParameterKey.modalityGuidanceScale, title: "Modality guidance",
                 help: "The weight of the pass that hears no video and sees no audio. 1 skips that pass.",
                 defaultValue: distilled ? 1 : 3, minimum: 0),
         .option(NFKMLXLTX2ParameterKey.guidanceRescale, title: "Guidance rescale",
                 help: "How far the guided prediction is pulled back to the conditional one's spread. 0 turns it off.",
                 defaultValue: 0.7, minimum: 0, maximum: 1)]
    }

    /// The step LTX-2's denoising passes take.
    static var ltx2SamplerOption: NFKModelOption {
        .option(NFKMLXLTX2ParameterKey.sampler, kind: NFKModelOptionKindChoice, title: "Sampler",
                help: "Euler steps as diffusers samples, or Euler-ancestral steps that renoise at every step, as "
                    + "Lightricks' ltx-pipelines samples LTX-2.5's distilled transformer.",
                defaultValue: NFKMLXLTX2Sampler.euler.rawValue,
                choices: [(NFKMLXLTX2Sampler.euler.rawValue, "Euler"),
                          (NFKMLXLTX2Sampler.eulerAncestral.rawValue, "Euler ancestral")])
    }

    /// The LTX-2.5 decode-side switches: the diffusion decoder, the two-stage distilled recipe, and the
    /// temporal latent upsampler, each off by default.
    static var ltx25DecodePathOptions: [NFKModelOption] {
        [.option(NFKMLXLTX2ParameterKey.diffusionDecode, kind: NFKModelOptionKindBoolean, title: "Diffusion decode",
                 help: "Decode the clip with the release's diffusion decoder instead of the autoencoder.",
                 defaultValue: false),
         .option(NFKMLXLTX2ParameterKey.twoStageRefinement, kind: NFKModelOptionKindBoolean, title: "Two-stage refinement",
                 help: "Sample at half the size, upsample the latent, and refine it over three sigmas at the full size.",
                 defaultValue: false),
         .option(NFKMLXLTX2ParameterKey.temporalUpsampling, kind: NFKModelOptionKindBoolean, title: "Temporal upsampling",
                 help: "Double the frame count and the frame rate with the release's temporal latent upsampler.",
                 defaultValue: false)]
    }

    /// The decode-side switches a release's components admit: LTX-2.5's three and its prompt enhancement, and for
    /// LTX-2.3's distilled 1.1 release the two-stage refinement and the temporal upsampling its upscalers serve.
    static func decodePathOptions(_ variant: NFKMLXLTX2Variant) -> [NFKModelOption] {
        switch variant {
        case .ltx23: return []
        case .ltx23Distilled11: return ltx25DecodePathOptions.filter { $0.key != NFKMLXLTX2ParameterKey.diffusionDecode }
        case .ltx25, .ltx25Full: return ltx25DecodePathOptions + [ltx2PromptEnhancementOption]
        }
    }

    /// A release's files: the diffusers repository's components, and for a variant that reads Lightricks' single
    /// files, those files naming their own repository.
    static func ltx2Source(_ variant: NFKMLXLTX2Variant) -> NFKModelSource {
        guard let fileRepo = variant.transformerFileRepo else {
            return NFKMLXCatalogImage.hubRelease(variant.releaseRepo, components: NFKMLXLTX2Generator.releaseComponents(for: variant))
        }
        return NFKMLXCatalogImage.controlNetRelease(variant.releaseRepo,
                                                    components: NFKMLXLTX2Generator.releaseComponents(for: variant),
                                                    base: fileRepo, baseComponents: NFKMLXLTX2Generator.fileComponents(for: variant))
    }

    /// LTX-2.5's Diffusion Fidelity Rendering switches, off by default.
    static var ltx25DFROptions: [NFKModelOption] {
        [.option(NFKMLXLTX2ParameterKey.dfr, kind: NFKModelOptionKindBoolean, title: "Diffusion Fidelity Rendering",
                 help: "Render by the DFR recipe: keyframe slots at half size, a full-size pass with the detailing "
                     + "IC-LoRA where it is loaded, temporal refine rounds, and an optional third spatial stage.",
                 defaultValue: false),
         .option(NFKMLXLTX2ParameterKey.dfrTemporalRounds, kind: NFKModelOptionKindInteger, title: "DFR temporal rounds",
                 help: "Each round doubles the frame count and the frame rate.", defaultValue: 1, minimum: 0, maximum: 2,
                 step: 1),
         .option(NFKMLXLTX2ParameterKey.dfrEpilogue, kind: NFKModelOptionKindBoolean, title: "DFR epilogue",
                 help: "Refine the result again at twice the width and height.", defaultValue: false)]
    }

    /// The clip, sampling, and guidance options of an LTX-2 release. A distilled transformer (LTX-2.5 and
    /// LTX-2.3 distilled 1.1) samples the eight fixed sigmas of ``NFKMLXLTX2Generator/distilledSigmas``
    /// unguided, so its row states guidance 1 and carries no step count, which it does not read. LTX-2.5's
    /// duration head predicts the clip's length, so its rows state no default frame count.
    static func ltx2SamplingOptions(_ variant: NFKMLXLTX2Variant) -> [NFKModelOption] {
        let distilled = variant == .ltx25 || variant == .ltx23Distilled11
        let predictsLength = variant == .ltx25 || variant == .ltx25Full
        let options = videoOptions(frames: predictsLength ? nil : 121, width: 768, height: 512, framesPerSecond: 24,
                                   frameRateHelp: "The frame rate the clip is conditioned on and written at.",
                                   steps: 30, guidance: distilled ? 1 : 3,
                                   framesHelp: ltxFramesHelp + (predictsLength
                                       ? " A run without one takes the length the release's duration head reads from the prompt." : ""),
                                   sizeHelp: ltxSizeHelp)
        return (distilled ? options.filter { $0.key != NFKParameterSteps } : options)
            + ltx2GuidanceOptions(distilled: distilled)
    }

    /// The LTX-2 releases: one transformer that films a clip and its soundtrack together.
    static var ltx2Entries: [NFKMLXCatalogEntry] {
        NFKMLXLTX2Variant.allCases.map { variant in
            let license: NFKModelLicense
            switch variant {
            case .ltx23, .ltx23Distilled11:
                license = .license(nil, name: "LTX-2 Community License Agreement",
                                   url: "https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2",
                                   restrictsCommercialUse: true,
                                   note: "Entities with annual revenue of US$10 million or more need a paid commercial license.")
            case .ltx25, .ltx25Full:
                license = .license(nil, name: "LTX-2.x Community License Agreement",
                                   url: "https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x", gated: true,
                                   restrictsCommercialUse: true,
                                   note: "Entities with annual revenue of US$10 million or more need a paid commercial license.")
            }
            return NFKMLXCatalogImage.model(
                variant.modelName, variant.displayName, family: variant == .ltx25Full ? "ltx-2-full" : "ltx-2",
                summary: "A diffusion transformer that films a clip and its soundtrack together from a prompt.",
                tasks: [NFKModelTaskVideoGeneration],
                inputs: promptInputs + (variant == .ltx25
                    ? [.input(NFKInputImage, title: "First frame",
                              help: "A still the DFR recipe opens on, encoded at each stage's size.")] : []),
                outputs: [clipOutput("The generated clip as a QuickTime movie whose audio track is the soundtrack."),
                          .output(NFKOutputAudio, required: true, title: "Soundtrack",
                                  help: "The generated soundtrack alone, a stereo WAV at 48 kHz.")],
                parameters: ltx2SamplingOptions(variant) + [ltx2SamplerOption]
                    + decodePathOptions(variant)
                    + (variant == .ltx25 ? ltx25DFROptions : []),
                license: license,
                source: ltx2Source(variant),
                residencies: NFKMLXCatalogImage.streamedStageResidencies)
        }
    }

    /// The Wan releases other than Wan 2.1 T2V 1.3B, which `wan` builds.
    static let wanAdditionalReleases: [NFKMLXCatalogImage.GeneratorRelease] = [
        NFKMLXCatalogImage.GeneratorRelease(name: "wan2.1-t2v-14b", repository: "Wan-AI/Wan2.1-T2V-14B-Diffusers",
                                            displayName: "Wan 2.1 T2V 14B", license: .apache2()),
        NFKMLXCatalogImage.GeneratorRelease(name: "wan2.2-ti2v-5b", repository: "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                                            displayName: "Wan 2.2 TI2V 5B", license: .apache2()),
    ]

    static var wanEntries: [NFKMLXCatalogEntry] {
        let releases = [NFKMLXCatalogImage.GeneratorRelease(name: NFKMLXWanVideoGenerator.modelName,
                                                            repository: NFKMLXWanVideoGenerator.releaseRepo,
                                                            displayName: "Wan 2.1 T2V 1.3B", license: .apache2())]
            + wanAdditionalReleases
        return releases.map { release in
            let startsFromImage = release.name == "wan2.2-ti2v-5b"
            let framesPerSecond: Double = startsFromImage ? 24 : 16
            var entry = NFKMLXCatalogImage.model(release.name, release.displayName, family: "wan",
                                            summary: release.name == "wan2.2-ti2v-5b"
                                                ? "A diffusion transformer that films a clip from a prompt, or from a prompt and its first frame."
                                                : "A diffusion transformer that films a clip from a prompt.",
                                            tasks: [NFKModelTaskVideoGeneration],
                                            inputs: release.name == "wan2.2-ti2v-5b"
                                                ? promptInputs + [.input(NFKInputImage, title: "First frame",
                                                                         help: "An image the clip starts from, scaled to cover the clip's size and cropped to its center.")]
                                                : promptInputs,
                                            outputs: [clipOutput("The generated clip as a QuickTime movie.")],
                                            parameters: videoOptions(frames: startsFromImage ? 121 : 81,
                                                                     width: startsFromImage ? 1280 : 832,
                                                                     height: startsFromImage ? 704 : 480,
                                                                     framesPerSecond: framesPerSecond,
                                                                     frameRateHelp: "The frame rate the clip is written at, the release's own when absent.",
                                                                     steps: 50, guidance: 5, framesHelp: wanFramesHelp,
                                                                     sizeHelp: wanSizeHelp(grid: startsFromImage ? 32 : 16)
                                                                         + (startsFromImage
                                                                             ? " With a first frame and neither side set, the frame's shape at 1280 × 704's area."
                                                                             : "")),
                                            license: release.license,
                                            source: NFKMLXCatalogImage.hubRelease(release.repository,
                                                                                  components: NFKMLXWanVideoGenerator.releaseComponents),
                                            residencies: NFKMLXCatalogImage.streamedStageResidencies)
            // Wan 2.1 stores its transformer at float32, and testWan21TransformerInBFloat16MatchesTheBFloat16Reference
            // holds its bfloat16 load to diffusers' bfloat16 run.
            if release.name != "wan2.2-ti2v-5b" {
                entry.load = .diffusionPipeline(widenedStages: ["text_encoder": NFKModelPrecisionFloat32],
                                                precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionBFloat16],
                                                precisionStage: "transformer", heldLayerCounts: ["text_encoder": 1])
            }
            return entry
        }
    }

    /// The Wan 2.2 A14B releases, each two 14B experts that split the schedule at the release's boundary.
    static let wanExpertReleases: [NFKMLXCatalogImage.GeneratorRelease] = [
        NFKMLXCatalogImage.GeneratorRelease(name: "wan2.2-t2v-a14b", repository: NFKMLXWanVideoGenerator.textToVideoExpertsRepo,
                                            displayName: "Wan 2.2 T2V A14B", license: .apache2()),
        NFKMLXCatalogImage.GeneratorRelease(name: "wan2.2-i2v-a14b", repository: NFKMLXWanVideoGenerator.imageToVideoExpertsRepo,
                                            displayName: "Wan 2.2 I2V A14B", license: .apache2()),
    ]

    static var wanExpertEntries: [NFKMLXCatalogEntry] {
        wanExpertReleases.map { release in
            let imageToVideo = release.name == "wan2.2-i2v-a14b"
            let inputs = imageToVideo
                ? [NFKMLXCatalogImage.imageInput("The clip's first frame, resized to the clip's size, which takes the frame's shape where neither side is set.",
                                                 title: "First frame"),
                   .input(NFKMLXVideoInputKey.lastImage, valueType: NFKModelValueTypeImage, title: "Last frame",
                          help: "The clip's last frame, resized to the clip's size.")]
                    + promptInputs
                : promptInputs
            return NFKMLXCatalogImage.model(
                release.name, release.displayName, family: "wan-a14b",
                summary: imageToVideo
                    ? "Two diffusion transformers that film a clip from a first frame and a prompt, one for the noisy steps and one for the rest."
                    : "Two diffusion transformers that film a clip from a prompt, one for the noisy steps and one for the rest.",
                tasks: [NFKModelTaskVideoGeneration],
                inputs: inputs,
                outputs: [clipOutput("The generated clip as a QuickTime movie.")],
                parameters: videoOptions(frames: 81, width: imageToVideo ? nil : 832, height: imageToVideo ? nil : 480,
                                         framesPerSecond: 16, frameRateHelp: "The frame rate the clip is written at.",
                                         steps: 40, guidance: imageToVideo ? 3.5 : 4, framesHelp: wanFramesHelp,
                                         sizeHelp: wanSizeHelp(grid: 16)
                                             + (imageToVideo ? " Where neither side is set, the first frame's shape at 832 × 480's area." : ""))
                    + [.option(NFKMLXGenerationParameterKey.lowNoiseGuidanceScale, title: "Low-noise guidance",
                               help: "The guidance weight of the expert that runs the later steps; the guidance weight when absent.",
                               defaultValue: imageToVideo ? nil : 3, minimum: 0)],
                license: release.license,
                source: NFKMLXCatalogImage.hubRelease(release.repository,
                                                      components: NFKMLXWanVideoGenerator.expertReleaseComponents),
                residencies: NFKMLXCatalogImage.streamedStageResidencies)
        }
    }

    /// Wan 2.2 Animate 2's two releases, ``NFKMLXWanAnimateGenerator/modelName`` and
    /// ``NFKMLXWanAnimateGenerator/distilledModelName``. ``NFKMLXWanAnimateGenerator/register()`` registers both.
    static var wanAnimateEntries: [NFKMLXCatalogEntry] {
        [(NFKMLXWanAnimateVariant.standard, NFKMLXWanAnimateGenerator.modelName, "Wan 2.2 Animate 2 14B"),
         (.distilled, NFKMLXWanAnimateGenerator.distilledModelName, "Wan 2.2 Animate 2 14B Distilled")].map {
            variant, name, displayName in
            NFKMLXCatalogImage.model(
                name, displayName, family: "wan-animate",
                summary: "A diffusion transformer that animates the character in a reference image with the motion of a driving video.",
                tasks: [NFKModelTaskVideoGeneration],
                inputs: [NFKMLXCatalogImage.imageInput("The character to animate.", title: "Reference image"),
                         .input(NFKInputVideo, required: true, title: "Driving video",
                                help: "The motion to follow, resampled to the frame rate."),
                         .input(NFKInputPrompt, title: "Prompt", help: "A description of the character's appearance and the background."),
                         .input(NFKInputNegativePrompt, title: "Negative prompt",
                                help: "What to steer away from, read where the guidance is not 1.")],
                outputs: [clipOutput("The animated clip as a QuickTime movie, one frame per resampled driving frame.")],
                parameters: [
                    NFKMLXCatalogImage.widthOption(640, help: "With the height, the frame's area; the reference image sets its shape."),
                    NFKMLXCatalogImage.heightOption(800, help: "With the width, the frame's area."),
                    .option(NFKParameterFramesPerSecond, title: "Frame rate",
                            help: "The rate the driving video is resampled to and the clip plays at.", defaultValue: 24.0,
                            minimum: 1),
                    NFKMLXCatalogImage.seedOption(0), NFKMLXCatalogImage.stepsOption(variant.defaultSteps),
                    NFKMLXCatalogImage.guidanceOption(Double(variant.defaultGuidance),
                                                      help: "The classifier-free guidance weight. Other than 1 the clip guides against the negative prompt."),
                    .option(NFKMLXGenerationParameterKey.segmentLength, title: "Segment length",
                            help: "The frames each segment denoises.", defaultValue: 81, minimum: 2, step: 1),
                    .option(NFKMLXGenerationParameterKey.carriedFrames, title: "Carried frames",
                            help: "The frames each segment carries over from the one before it.", defaultValue: 1,
                            minimum: 0, step: 1),
                ],
                license: .apache2(),
                source: NFKMLXCatalogImage.hubRelease(variant.repository, components: NFKMLXWanAnimateGenerator.releaseComponents),
                residencies: NFKMLXCatalogImage.streamedStageResidencies)
        }
    }

    /// The six Wan 2.2 Fun releases, one per ``NFKMLXWanFunVariant``. ``NFKMLXWanFunGenerator/register()``
    /// registers them all.
    static var wanFunEntries: [NFKMLXCatalogEntry] {
        NFKMLXWanFunVariant.allCases.filter { !$0.isVACE }.map { variant in
            let kind = variant.rawValue % 3
            let size = variant.hasExperts ? "A14B" : "5B"
            let displayName = "Wan 2.2 Fun \(size) " + ["Control", "InP", "Control-Camera"][kind]
            var inputs = promptInputs + [
                .input(NFKInputImage, title: "Start image", help: "A start image the clip keeps as its first frame."),
                .input(NFKMLXVideoInputKey.lastImage, valueType: NFKModelValueTypeImage, title: "End image",
                       help: "An end image the clip keeps as its last frame, after a start image."),
                .input(NFKMLXVideoInputKey.inpaintVideo, valueType: NFKModelValueTypeVideo, title: "Inpainting video",
                       help: "A video whose frames the mask keeps, resampled to the frame rate."),
                .input(NFKMLXVideoInputKey.inpaintMask, valueType: NFKModelValueTypeVideo, title: "Inpainting mask",
                       help: "A video, white where the clip is generated and black where the inpainting video is kept."),
            ]
            let summary: String
            switch kind {
            case 0:
                inputs += [.input(NFKInputVideo, title: "Control video",
                                  help: "The pose, depth, or edge video the clip follows, resampled to the frame rate."),
                           .input(NFKMLXVideoInputKey.referenceImage, valueType: NFKModelValueTypeImage, title: "Reference image",
                                  help: "A picture whose subject and style the clip takes.")]
                summary = "A diffusion transformer that films a clip following a pose, depth, or edge video."
            case 1:
                summary = "A diffusion transformer that films a clip between a start and an end image, or fills a masked video."
            default:
                inputs.append(.input(NFKMLXVideoInputKey.cameraTrajectory, required: true, valueType: NFKModelValueTypeText, title: "Camera trajectory",
                                     help: "A CameraCtrl pose file's text: the camera of every frame."))
                summary = "A diffusion transformer that films a clip along a camera trajectory."
            }
            let defaults = variant.hasExperts ? (81, 832, 480, 16.0) : (121, 1280, 704, 24.0)
            return NFKMLXCatalogImage.model(
                variant.modelName, displayName, family: variant.hasExperts ? "wan-fun-a14b" : "wan-fun-5b",
                summary: variant.hasExperts ? summary.replacingOccurrences(of: "A diffusion transformer",
                                                                          with: "Two diffusion transformers") : summary,
                tasks: [NFKModelTaskVideoGeneration],
                inputs: inputs,
                outputs: [clipOutput("The generated clip as a QuickTime movie.")],
                parameters: videoOptions(frames: defaults.0, width: defaults.1, height: defaults.2,
                                         framesPerSecond: defaults.3,
                                         frameRateHelp: "The rate every video is resampled to and the clip plays at.",
                                         steps: 50, guidance: 6),
                license: .apache2(),
                source: NFKMLXCatalogImage.hubRelease(variant.releaseRepo, components: variant.releaseComponents),
                residencies: NFKMLXCatalogImage.streamedStageResidencies)
        }
    }

    /// Wan 2.2 VACE-Fun A14B, ``NFKMLXWanFunGenerator`` with ``NFKMLXWanFunVariant/vaceA14B``.
    static var wanVACEFun: NFKMLXCatalogEntry {
        let variant = NFKMLXWanFunVariant.vaceA14B
        return NFKMLXCatalogImage.model(
            variant.modelName, "Wan 2.2 VACE-Fun A14B", family: "wan-fun-a14b",
            summary: "Two diffusion transformers with VACE control blocks that film a clip following a control video, or fill a masked video, with subject reference images.",
            tasks: [NFKModelTaskVideoGeneration],
            inputs: promptInputs + [
                .input(NFKInputVideo, title: "Control video",
                       help: "The pose, depth, or edge video the clip follows, resampled to the frame rate."),
                .input(NFKMLXVideoInputKey.referenceImage, valueType: NFKModelValueTypeImage, title: "Subject image",
                       help: "A picture of the subject, read as a frame of context ahead of the clip."),
                .input(NFKInputImage, title: "Start image", help: "A start image the clip keeps as its first frame."),
                .input(NFKMLXVideoInputKey.lastImage, valueType: NFKModelValueTypeImage, title: "End image",
                       help: "An end image the clip keeps as its last frame, after a start image."),
                .input(NFKMLXVideoInputKey.inpaintVideo, valueType: NFKModelValueTypeVideo, title: "Inpainting video",
                       help: "A video whose frames the mask keeps, resampled to the frame rate."),
                .input(NFKMLXVideoInputKey.inpaintMask, valueType: NFKModelValueTypeVideo, title: "Inpainting mask",
                       help: "A video, white where the clip is generated and black where the inpainting video is kept."),
            ],
            outputs: [clipOutput("The generated clip as a QuickTime movie.")],
            parameters: videoOptions(frames: 81, width: 832, height: 480, framesPerSecond: 16,
                                     frameRateHelp: "The rate every video is resampled to and the clip plays at.",
                                     steps: 50, guidance: 5),
            license: .apache2(),
            source: NFKMLXCatalogImage.hubRelease(variant.releaseRepo, components: variant.releaseComponents),
            residencies: NFKMLXCatalogImage.streamedStageResidencies)
    }

    /// Wan 2.2 S2V-14B, ``NFKMLXWanS2VGenerator``.
    static var wanS2V: NFKMLXCatalogEntry {
        NFKMLXCatalogImage.model(
            NFKMLXWanS2VGenerator.modelName, "Wan 2.2 S2V 14B", family: "wan-s2v",
            summary: "A diffusion transformer that films the person in a reference image speaking or singing a speech track.",
            tasks: [NFKModelTaskVideoGeneration],
            inputs: [NFKMLXCatalogImage.imageInput("The person to animate; the clip takes its aspect.", title: "Reference image"),
                     .input(NFKInputAudio, required: true, title: "Speech",
                            help: "The speech or song the clip follows, a recording at any rate; the clip is as long as it."),
                     .input(NFKInputPrompt, required: true, title: "Prompt", help: "A description of the clip."),
                     .input(NFKInputNegativePrompt, title: "Negative prompt",
                            help: "What to steer away from, read where the guidance is above 1; the release's own by default."),
                     .input(NFKInputVideo, title: "Pose video",
                            help: "A pose sequence the body follows, read at 16 frames per second.")],
            outputs: [clipOutput("The clip as a QuickTime movie at 16 frames per second.")],
            parameters: [
                NFKMLXCatalogImage.widthOption(1280, help: "With the height, the clip's largest area, at least 64 × 64; the reference image sets its shape."),
                NFKMLXCatalogImage.heightOption(720, help: "With the width, the clip's largest area."),
                NFKMLXCatalogImage.seedOption(0), NFKMLXCatalogImage.stepsOption(40),
                NFKMLXCatalogImage.guidanceOption(4.5, help: "The classifier-free guidance weight. Above 1 the clip guides against the negative prompt over silence."),
                .option(NFKMLXGenerationParameterKey.flowShift, kind: NFKModelOptionKindNumber,
                        title: "Flow shift",
                        help: "The shift of the sampler's schedule.", defaultValue: 3.0, minimum: 1),
                .option(NFKMLXGenerationParameterKey.segmentLength, title: "Segment length",
                        help: "The frames each segment generates, a multiple of 4.", defaultValue: 80, minimum: 4, step: 4),
                .option(NFKMLXGenerationParameterKey.segmentCount, kind: NFKModelOptionKindNumber,
                        title: "Segments",
                        help: "The most segments generated; absent, as many as the speech covers.", minimum: 1, step: 1),
                .option(NFKMLXGenerationParameterKey.startsFromReference, kind: NFKModelOptionKindBoolean,
                        title: "Start from the reference", help: "Whether the clip starts from the reference image.",
                        defaultValue: false),
            ],
            license: .apache2(),
            source: NFKMLXCatalogImage.hubRelease(NFKMLXWanS2VGenerator.releaseRepo,
                                                  components: NFKMLXWanS2VGenerator.releaseComponents),
            residencies: NFKMLXCatalogImage.streamedStageResidencies)
    }

    static var wanDancer: NFKMLXCatalogEntry {
        NFKMLXCatalogImage.model(
            NFKMLXWanDancerGenerator.modelName, "Wan-Dancer 14B", family: "wan-dancer",
            summary: "A diffusion transformer that films the person in a reference image dancing to a music track, planning keyframes over the whole track and then rendering it at 30 frames a second.",
            tasks: [NFKModelTaskVideoGeneration],
            inputs: [NFKMLXCatalogImage.imageInput("The dancer; the clip pads the picture to its size.", title: "Reference image"),
                     .input(NFKInputAudio, required: true, title: "Music",
                            help: "The music the dance follows, a recording at any rate; the video is as long as it, less 0.2 s."),
                     .input(NFKInputPrompt, required: true, title: "Prompt",
                            help: "The dance's style for the keyframe stage; its frame rate is appended."),
                     .input(NFKMLXVideoInputKey.localPrompt, valueType: NFKModelValueTypeText, title: "Local prompt",
                            help: "The dance's style for the 30-frame-a-second stage; the prompt by default."),
                     .input(NFKInputNegativePrompt, title: "Negative prompt",
                            help: "What to steer away from; the release's own by default.")],
            outputs: [clipOutput("The dance as a QuickTime movie at 30 frames per second, with the music as its audio track.")],
            parameters: [
                NFKMLXCatalogImage.widthOption(
                    720, help: "The clip's width, rounded up to a multiple of 16; (width ÷ 16) × (height ÷ 16) is a multiple of 8."),
                NFKMLXCatalogImage.heightOption(1280, help: "The clip's height, rounded up to a multiple of 16."),
                NFKMLXCatalogImage.seedOption(0),
                NFKMLXCatalogImage.stepsOption(24),
                .option(NFKMLXGenerationParameterKey.keyframeSteps, title: "Keyframe steps",
                        help: "The steps of the keyframe stage.", defaultValue: 48, minimum: 1, step: 1),
                NFKMLXCatalogImage.guidanceOption(5, help: "The classifier-free guidance weight; the unconditional pass skips block 9."),
                .option(NFKMLXGenerationParameterKey.flowShift, kind: NFKModelOptionKindNumber,
                        title: "Flow shift", help: "The shift of the sampler's schedule.", defaultValue: 5.0, minimum: 1),
            ],
            license: .apache2(),
            source: NFKMLXCatalogImage.hubRelease(NFKMLXWanDancerGenerator.releaseRepo,
                                                  components: NFKMLXWanDancerGenerator.releaseComponents),
            residencies: NFKMLXCatalogImage.streamedStageResidencies)
    }

    /// Self-Forcing: its generator checkpoint and Wan 2.1 T2V 1.3B's text encoder, autoencoder, and configuration in
    /// the original layout, at the paths each repository serves them.
    static var selfForcing: NFKMLXCatalogEntry {
        let checkpoint = [NFKMLXCatalogImage.file(NFKMLXSelfForcingGenerator.checkpointPath)]
        let base = NFKMLXCatalogImage.componentFiles(NFKMLXSelfForcingGenerator.baseComponents).map {
            NFKModelFile.file($0.path, role: $0.role, optional: $0.isOptional, repository: NFKMLXSelfForcingGenerator.baseRepo)
        }
        return NFKMLXCatalogImage.model(
            NFKMLXSelfForcingGenerator.modelName, "Self-Forcing DMD", family: "self-forcing",
            summary: "A causal Wan 2.1 transformer distilled to four steps that films a clip from a prompt three latent frames at a time, each block attending the blocks before it through a key-value cache.",
            tasks: [NFKModelTaskVideoGeneration],
            inputs: [.input(NFKInputPrompt, required: true, title: "Prompt", help: "What to film.")],
            outputs: [clipOutput("The generated clip as a QuickTime movie.")],
            parameters: [
                .option(NFKParameterFrameCount, title: "Frames",
                        help: "The frames generated, 4k + 1; at 832 × 480 the cache holds 81.", defaultValue: 81,
                        minimum: 1, step: 4),
                NFKMLXCatalogImage.widthOption(832, help: "The clip width in pixels, a multiple of 16."),
                NFKMLXCatalogImage.heightOption(480, help: "The clip height in pixels, a multiple of 16."),
                frameRateOption("The frame rate the clip is written at; 16 when absent."),
                NFKMLXCatalogImage.seedOption(0),
                .option(NFKMLXGenerationParameterKey.flowShift, kind: NFKModelOptionKindNumber, title: "Flow shift",
                        help: "The shift of the four-step schedule.", defaultValue: 5.0, minimum: 1),
            ],
            license: .apache2(),
            source: .hub(NFKMLXSelfForcingGenerator.releaseRepo, layout: NFKModelSourceLayoutDirectory,
                         files: checkpoint + base),
            residencies: NFKMLXCatalogImage.stagedResidencies)
    }

    /// Krea Realtime 14B: its transformer and pipeline configuration beside Wan 2.1 T2V 14B's text encoder, tokenizer,
    /// and autoencoder, at the paths each repository serves them.
    static var kreaRealtime: NFKMLXCatalogEntry {
        NFKMLXCatalogImage.model(
            NFKMLXKreaRealtimeGenerator.modelName, "Krea Realtime 14B", family: "krea-realtime",
            summary: "A causal Wan 2.1 14B transformer distilled to four steps that films a clip from a prompt or regenerates a video three latent frames at a time, rebuilding its key-value cache from the latest frames before each block so a stream has no length bound.",
            tasks: [NFKModelTaskVideoGeneration],
            inputs: [.input(NFKInputPrompt, required: true, title: "Prompt", help: "What to film."),
                     .input(NFKMLXVideoInputKey.sourceVideo, valueType: NFKModelValueTypeVideo, title: "Source video",
                            help: "A video the clip regenerates at its own size, sides multiples of 16; the result holds the blocks its frames fill.")],
            outputs: [clipOutput("The generated clip as a QuickTime movie.")],
            parameters: [
                .option(NFKParameterFrameCount, title: "Frames",
                        help: "The frames generated from a prompt, 4k + 1 in whole blocks of 3 latent frames.",
                        defaultValue: 81, minimum: 9, step: 12),
                NFKMLXCatalogImage.widthOption(832, help: "The clip width in pixels, a multiple of 16."),
                NFKMLXCatalogImage.heightOption(480, help: "The clip height in pixels, a multiple of 16."),
                frameRateOption("The frame rate the clip is written at; 24 when absent."),
                NFKMLXCatalogImage.seedOption(0),
                NFKMLXCatalogImage.stepsOption(4),
                NFKMLXCatalogImage.strengthOption(0.3, help: "How far a source video is regenerated, above 0: a low value stays near it, 1 regenerates it from noise."),
                .option(NFKMLXGenerationParameterKey.flowShift, kind: NFKModelOptionKindNumber, title: "Flow shift",
                        help: "The shift of the few-step schedule.", defaultValue: 5.0, minimum: 1),
            ],
            license: .apache2(),
            source: NFKMLXCatalogImage.controlNetRelease(NFKMLXKreaRealtimeGenerator.releaseRepo,
                                                         components: NFKMLXKreaRealtimeGenerator.releaseComponents,
                                                         base: NFKMLXKreaRealtimeGenerator.baseRepo,
                                                         baseComponents: NFKMLXKreaRealtimeGenerator.baseComponents),
            residencies: NFKMLXCatalogImage.streamedStageResidencies)
    }

    /// The SkyReels V2 diffusion-forcing releases, each under its repository's Skywork Community License.
    static let skyReelsReleases: [NFKMLXCatalogImage.GeneratorRelease] = [
        (NFKMLXSkyReelsV2Generator.modelName, NFKMLXSkyReelsV2Generator.releaseRepo, "SkyReels V2 DF 1.3B 540P"),
        ("skyreels-v2-df-14b-540p", NFKMLXSkyReelsV2Generator.largeReleaseRepo, "SkyReels V2 DF 14B 540P"),
        ("skyreels-v2-df-14b-720p", NFKMLXSkyReelsV2Generator.highResolutionReleaseRepo, "SkyReels V2 DF 14B 720P"),
    ].map { name, repository, displayName in
        NFKMLXCatalogImage.GeneratorRelease(
            name: name, repository: repository, displayName: displayName,
            license: .license(nil, name: "Skywork Community License",
                              url: "https://huggingface.co/\(repository)/blob/main/LICENSE", note: "Use restrictions apply."))
    }

    static var skyReelsEntries: [NFKMLXCatalogEntry] {
        skyReelsReleases.map { release in
            let variant = NFKMLXSkyReelsV2Generator.variant(forModelName: release.name)
            return NFKMLXCatalogImage.model(
                release.name, release.displayName, family: "skyreels-v2",
                summary: "A diffusion-forcing transformer that films a clip of any length from a prompt, a first frame, or a video it continues, each frame denoising on its own schedule.",
                tasks: [NFKModelTaskVideoGeneration],
                inputs: promptInputs + [
                    .input(NFKInputImage, title: "First frame",
                           help: "An image the clip starts from, cropped to the clip's shape and resized to its size. Without a width or height, a portrait image turns the clip to \(variant.height) × \(variant.width)."),
                    .input(NFKMLXVideoInputKey.lastImage, valueType: NFKModelValueTypeImage, title: "Last frame",
                           help: "An image the clip ends at, beside a first frame; the clip then runs as one window."),
                    .input(NFKMLXVideoInputKey.sourceVideo, valueType: NFKModelValueTypeVideo, title: "Source video",
                           help: "A video the clip continues from its last frames; the result holds the video first."),
                ],
                outputs: [clipOutput("The generated clip as a QuickTime movie.")],
                parameters: videoOptions(frames: variant.frameCount, width: variant.width, height: variant.height,
                                         framesPerSecond: 24,
                                         frameRateHelp: "The frame rate the clip is written at; the 1.3B release also reads it, 16 against any other.",
                                         steps: 50, guidance: 6) + [
                    .option(NFKMLXGenerationParameterKey.flowShift, kind: NFKModelOptionKindNumber, title: "Flow shift",
                            help: "The shift of the sampler's schedule; 8, or 5 from a first frame, when absent.",
                            defaultValue: nil, minimum: 1),
                    .option(NFKMLXGenerationParameterKey.autoregressiveStep, title: "Autoregressive step",
                            help: "The steps each causal block trails the one before it; 0 denoises every frame together.",
                            defaultValue: 0, minimum: 0, step: 1),
                    .option(NFKMLXGenerationParameterKey.causalBlockSize, title: "Causal block",
                            help: "The latent frames of a causal block, each attending its own block and the earlier ones.",
                            defaultValue: 1, minimum: 1, step: 1),
                    .option(NFKMLXGenerationParameterKey.baseFrameCount, title: "Window frames",
                            help: "The frames one window holds; a longer clip grows window by window.",
                            defaultValue: variant.frameCount, minimum: 1, step: 1),
                    .option(NFKMLXGenerationParameterKey.overlapFrameCount, title: "Overlap frames",
                            help: "The frames each window reads back from the one before; a clip longer than one window, or a video it continues, needs them. 17 for a video it continues and 0 otherwise when absent.",
                            defaultValue: nil, minimum: 0, step: 1),
                    .option(NFKMLXGenerationParameterKey.prefixNoiseCondition, title: "Prefix noise",
                            help: "The timestep a clean prefix reads under a matching blend of noise; 20 suits long clips. 20 for a video it continues and 0 otherwise when absent.",
                            defaultValue: nil, minimum: 0, step: 1),
                ],
                license: release.license,
                source: NFKMLXCatalogImage.hubRelease(release.repository, components: NFKMLXWanVideoGenerator.releaseComponents),
                residencies: NFKMLXCatalogImage.streamedStageResidencies)
        }
    }

    /// SkyReels V3 reference-to-video, under its repository's Skywork Community License.
    static var skyReelsV3Reference: NFKMLXCatalogEntry {
        let repository = NFKMLXSkyReelsV3ReferenceGenerator.releaseRepo
        return NFKMLXCatalogImage.model(
            NFKMLXSkyReelsV3ReferenceGenerator.modelName, "SkyReels V3 R2V 14B", family: "skyreels-v3-r2v",
            summary: "A Wan 2.1 transformer distilled to eight steps that films a clip of the subjects in up to four reference images, each read as a latent frame after the clip's own.",
            tasks: [NFKModelTaskVideoGeneration],
            inputs: promptInputs + [
                .input(NFKInputImage, title: "Reference image",
                       help: "An image of a subject, letterboxed onto white at the clip's size; the first image sets the clip's shape. A run reads one to four images, here and under Reference images."),
                .input(NFKInputImages, title: "Reference images",
                       help: "Several images of the subjects, after the one under Reference image."),
            ],
            outputs: [clipOutput("The generated clip as a QuickTime movie.")],
            parameters: [
                .option(NFKParameterDurationSeconds, kind: NFKModelOptionKindNumber, title: "Duration",
                        help: "The clip's length in seconds; the clip holds 24 frames a second and one more.",
                        defaultValue: 5, minimum: 0, step: 1),
                .option(NFKMLXGenerationParameterKey.resolution, kind: NFKModelOptionKindChoice, title: "Resolution",
                        help: "The size table the clip's size is picked from, by the first image's shape.",
                        defaultValue: "720P", choices: [("480P", "480P"), ("540P", "540P"), ("720P", "720P")]),
                frameRateOption("The frame rate the clip is written at; 24 when absent."),
                NFKMLXCatalogImage.seedOption(0),
                NFKMLXCatalogImage.stepsOption(8),
                NFKMLXCatalogImage.guidanceOption(1, help: "The text guidance weight; 1, the release's, runs one pass a step."),
                .option(NFKMLXGenerationParameterKey.referenceGuidanceScale, kind: NFKModelOptionKindNumber,
                        title: "Reference guidance", help: "The reference images' guidance weight, read where the text guidance is above 1.",
                        defaultValue: 1.0, minimum: 0),
                .option(NFKMLXGenerationParameterKey.flowShift, kind: NFKModelOptionKindNumber, title: "Flow shift",
                        help: "The shift of the sampler's schedule.", defaultValue: 5.0, minimum: 1),
            ],
            license: .license(nil, name: "Skywork Community License", url: "https://huggingface.co/\(repository)/blob/main/LICENSE",
                              note: "Use restrictions apply."),
            source: NFKMLXCatalogImage.hubRelease(repository, components: NFKMLXWanVideoGenerator.releaseComponents),
            residencies: NFKMLXCatalogImage.streamedStageResidencies)
    }

    /// SkyReels V3 video extension, under its repository's Skywork Community License.
    static var skyReelsV3Extension: NFKMLXCatalogEntry {
        let repository = NFKMLXSkyReelsV3ExtensionGenerator.releaseRepo
        return NFKMLXCatalogImage.model(
            NFKMLXSkyReelsV3ExtensionGenerator.modelName, "SkyReels V3 V2V 14B", family: "skyreels-v3-v2v",
            summary: "Two Wan 2.1 transformers distilled to eight steps that continue a video, one within its shot for 5 to 30 seconds and one across a cut to a new shot of 2 to 5 seconds.",
            tasks: [NFKModelTaskVideoGeneration],
            inputs: promptInputs + [
                .input(NFKMLXVideoInputKey.sourceVideo, required: true, valueType: NFKModelValueTypeVideo, title: "Source video",
                       help: "The video to continue; its last frames condition the continuation, and its shape picks the clip's size."),
            ],
            outputs: [clipOutput("The continuation alone as a QuickTime movie.")],
            parameters: [
                .option(NFKMLXGenerationParameterKey.extensionMode, kind: NFKModelOptionKindChoice, title: "Mode",
                        help: "Whether the shot continues or cuts to a new one; a cut's prompt names it with a prefix such as [ZOOM_IN_CUT].",
                        defaultValue: 0, choices: [(0, "Same shot"), (1, "Shot switch")]),
                .option(NFKParameterDurationSeconds, kind: NFKModelOptionKindNumber, title: "Duration",
                        help: "The continuation's length in seconds: 5 to 30 in the same shot, 2 to 5 across a cut.",
                        defaultValue: 5, minimum: 2, maximum: 30, step: 1),
                .option(NFKMLXGenerationParameterKey.resolution, kind: NFKModelOptionKindChoice, title: "Resolution",
                        help: "The size table the clip's size is picked from, by the source's shape.",
                        defaultValue: "720P", choices: [("480P", "480P"), ("540P", "540P"), ("720P", "720P")]),
                frameRateOption("The frame rate the clip is written at; 24 when absent."),
                NFKMLXCatalogImage.seedOption(0),
                NFKMLXCatalogImage.stepsOption(8),
                NFKMLXCatalogImage.guidanceOption(1, help: "The classifier-free guidance weight; 1, the release's, runs one pass a step."),
                .option(NFKMLXGenerationParameterKey.flowShift, kind: NFKModelOptionKindNumber, title: "Flow shift",
                        help: "The shift of the sampler's schedule.", defaultValue: 8.0, minimum: 1),
            ],
            license: .license(nil, name: "Skywork Community License", url: "https://huggingface.co/\(repository)/blob/main/LICENSE",
                              note: "Use restrictions apply."),
            source: NFKMLXCatalogImage.hubRelease(repository, components: NFKMLXSkyReelsV3ExtensionGenerator.releaseComponents),
            residencies: NFKMLXCatalogImage.streamedStageResidencies)
    }

    /// SkyReels V3 talking avatar, under its repository's Skywork Community License.
    static var skyReelsV3Avatar: NFKMLXCatalogEntry {
        let repository = NFKMLXSkyReelsV3AvatarGenerator.releaseRepo
        return NFKMLXCatalogImage.model(
            NFKMLXSkyReelsV3AvatarGenerator.modelName, "SkyReels V3 A2V 19B", family: "skyreels-v3-a2v",
            summary: "A Wan 2.1 image-to-video transformer with an audio cross-attention in every block, distilled to four steps, that films a portrait speaking a track for as long as the track runs.",
            tasks: [NFKModelTaskVideoGeneration],
            inputs: [NFKMLXCatalogImage.imageInput("The portrait to animate; it is resized and center-cropped to the closest of the release's sizes.",
                                                   title: "Portrait"),
                     .input(NFKInputAudio, required: true, title: "Speech",
                            help: "The speech the portrait speaks, a recording of at least 0.4 s at any rate; the video is as long as it."),
                     .input(NFKInputPrompt, required: true, title: "Prompt", help: "A description of the opening clip."),
                     .input(NFKInputNegativePrompt, title: "Negative prompt",
                            help: "What to steer away from, read where a guidance is above 1; the release's own by default.")],
            outputs: [clipOutput("The video as a QuickTime movie at 25 frames per second, with the speech as its audio track.")],
            parameters: [
                .option(NFKMLXGenerationParameterKey.resolution, kind: NFKModelOptionKindChoice, title: "Resolution",
                        help: "The size table the video's size is picked from, by the portrait's shape.",
                        defaultValue: "720P", choices: [("480P", "480P"), ("720P", "720P")]),
                NFKMLXCatalogImage.seedOption(0),
                NFKMLXCatalogImage.stepsOption(4),
                NFKMLXCatalogImage.guidanceOption(1, help: "The text guidance weight; 1, the release's, runs one pass a step."),
                .option(NFKMLXGenerationParameterKey.audioGuidanceScale, kind: NFKModelOptionKindNumber,
                        title: "Speech guidance", help: "The speech's guidance weight; 1, the release's, runs one pass a step.",
                        defaultValue: 1.0, minimum: 0),
                .option(NFKMLXGenerationParameterKey.flowShift, kind: NFKModelOptionKindNumber, title: "Flow shift",
                        help: "The shift of the sampler's schedule.", defaultValue: 11.0, minimum: 1),
            ],
            license: .license(nil, name: "Skywork Community License", url: "https://huggingface.co/\(repository)/blob/main/LICENSE",
                              note: "Use restrictions apply."),
            source: NFKMLXCatalogImage.hubRelease(repository, components: NFKMLXSkyReelsV3AvatarGenerator.releaseComponents),
            residencies: NFKMLXCatalogImage.streamedStageResidencies)
    }

    // MARK: - Video tokenization

    static var cosmosTokenizerEntries: [NFKMLXCatalogEntry] {
        NFKMLXCosmosTokenizerVariant.allCases.map { variant in
            let kind = (variant.isDiscrete ? "discrete" : "continuous") + (variant.isVideo ? " video" : " image")
            let inputs: [NFKModelPort]
            let outputs: [NFKModelPort]
            if variant.isVideo {
                inputs = [.input(NFKInputVideo, title: "Clip", help: "The clip to encode and decode."),
                          .input(NFKInputImage, title: "Image", help: "An image to encode and decode as a one-frame clip.")]
                outputs = [.output(NFKOutputVideo, title: "Clip", help: "The clip decoded from its tokens."),
                           .output(NFKOutputImage, title: "Image", help: "The image decoded from its tokens.")]
            } else {
                inputs = [NFKMLXCatalogImage.imageInput("The image to encode and decode.")]
                outputs = [NFKMLXCatalogImage.imageOutput("The image decoded from its tokens.")]
            }
            return NFKMLXCatalogImage.model(variant.modelName, "Cosmos Tokenizer \(variant.releaseName)",
                                            family: "cosmos-tokenizer",
                                            summary: "A \(kind) tokenizer that compresses its input to latent tokens and reconstructs it.",
                                            tasks: [NFKModelTaskImageToImage],
                                            inputs: inputs, outputs: outputs,
                                            license: .license(nil, name: "NVIDIA Open Model License",
                                                              url: "https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf"),
                                            source: NFKMLXCatalogImage.hubFile(variant.repository, "autoencoder.jit",
                                                                               requiresConversion: false))
        }
    }

    // MARK: - Video understanding

    /// The V-JEPA 2 releases: four encoders and four video classifiers.
    static let vJEPA2Releases: [NFKMLXCatalogImage.DirectoryRelease] = [
        ("vitl-fpc64-256", "ViT-L, 64 frames, 256 px"), ("vith-fpc64-256", "ViT-H, 64 frames, 256 px"),
        ("vitg-fpc64-256", "ViT-g, 64 frames, 256 px"), ("vitg-fpc64-384", "ViT-g, 64 frames, 384 px"),
        ("vitl-fpc16-256-ssv2", "ViT-L, Something-Something v2 classifier"),
        ("vitl-fpc32-256-diving48", "ViT-L, Diving48 classifier"),
        ("vitg-fpc64-384-ssv2", "ViT-g, Something-Something v2 classifier"),
        ("vitg-fpc32-384-diving48", "ViT-g, Diving48 classifier"),
    ].map { stem, description in
        NFKMLXCatalogImage.DirectoryRelease(name: "vjepa2-\(stem)", repository: "facebook/vjepa2-\(stem)",
                                            displayName: "V-JEPA 2 \(description)")
    }

    static var vJEPA2Entries: [NFKMLXCatalogEntry] {
        vJEPA2Releases.map { release in
            let classifies = release.name.hasSuffix("ssv2") || release.name.hasSuffix("diving48")
            let summary = classifies
                ? "A self-supervised video transformer with an attentive classifier that names the action in a clip."
                : "A self-supervised video transformer whose pooled features describe a clip or an image."
            return NFKMLXCatalogImage.model(release.name, release.displayName, family: "vjepa2", summary: summary,
                                            tasks: classifies ? [NFKModelTaskClassification, NFKModelTaskImageEmbedding]
                                                              : [NFKModelTaskImageEmbedding],
                                            inputs: [.input(NFKInputVideo, title: "Clip", help: "The clip to describe."),
                                                     .input(NFKInputImage, title: "Image",
                                                            help: "An image to describe as a still clip. Read when no clip is given.")],
                                            outputs: [.output(NFKOutputEmbedding, required: true, title: "Features",
                                                              help: "The mean-pooled feature embedding."),
                                                      .output(NFKOutputClassifications, title: "Classes",
                                                              help: "The ranked classes of a classifier release.")],
                                            license: .mit(url: "https://huggingface.co/\(release.repository)"),
                                            source: NFKMLXCatalogImage.hubRelease(release.repository,
                                                                                  required: NFKMLXVJEPA2.requiredFiles,
                                                                                  optional: NFKMLXVJEPA2.optionalFiles,
                                                                                  weights: NFKMLXVJEPA2.weightFiles))
        }
    }
}
