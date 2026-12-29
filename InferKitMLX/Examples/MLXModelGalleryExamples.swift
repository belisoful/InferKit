//
//  MLXModelGalleryExamples.swift
//  InferKitMLXExamples
//
//  A live example of every shipped MLX model, built through its public `@objc` factory (the primary
//  Objective-C path — no registry). Each group mirrors a "Model gallery" entry in Docs/examples.md.
//  Constructing a real model builds MLXNN layers (initializes MLX) and running evaluates arrays, so
//  the build/run checks skip without a Metal library for MLX (see Tools/mlx-metallib.sh).
//  Exhaustive per-model forwards live in the individual NFKMLX*Tests; these show the
//  consumer-facing factory call and a representative run per modality.
//

import XCTest
import CoreGraphics
import InferKit
import MLX
import MLXRandom
@testable import InferKitMLX

final class MLXModelGalleryExamples: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "building a real model initializes MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    // MARK: Upscaling & restoration (image → image, module backend)

    func testUpscalingAndRestorationModels() throws {
        try requireMLXRuntime()
        // Each factory builds a real network; nil weights → random weights, ready to run.
        let realESRGAN = try NFKMLXRealESRGAN.backend(variant: .x4, weightsURL: nil)
        let swinIR = try NFKMLXSwinIR.backend(weightsURL: nil)
        let nafnet = try NFKMLXNAFNet.backend(weightsURL: nil)
        let zeroDCE = try NFKMLXZeroDCE.backend(weightsURL: nil)
        // Zero-DCE++ is the authors' successor: separable convolutions and one shared curve.
        let zeroDCEPlus = try NFKMLXZeroDCEPlus.backend(weightsURL: nil)
        let styleTransfer = try NFKMLXStyleTransfer.backend(weightsURL: nil)
        // AdaIN stylizes with any style image rather than a baked-in style.
        let adain = try NFKMLXAdaIN.backend(encoderURL: nil, decoderURL: nil)
        let colorizer = try NFKMLXColorizer.backend(weightsURL: nil)
        // The siggraph17 colorizer regresses the color channels directly where eccv16 classifies them.
        let siggraphColorizer = try NFKMLXSiggraphColorizer.backend(weightsURL: nil)
        // DDColor is the modern colorizer: a ConvNeXt encoder under learned color queries.
        let ddcolor = try NFKMLXDDColor.backend(variant: .modelscope, weightsURL: nil)
        let codeFormer = try NFKMLXCodeFormer.backend(weightsURL: nil)

        XCTAssertEqual(realESRGAN.backendIdentifier, "real-esrgan-x4")
        XCTAssertEqual(swinIR.backendIdentifier, "swinir-x4")
        for backend in [nafnet, zeroDCE, zeroDCEPlus, styleTransfer, adain, colorizer, codeFormer] {
            XCTAssertTrue(backend.isReady)
        }
        XCTAssertEqual(adain.backendIdentifier, "adain")
        XCTAssertEqual(ddcolor.backendIdentifier, "ddcolor")
        XCTAssertEqual(siggraphColorizer.backendIdentifier, "colorizer-siggraph17")

        // Every released SwinIR and NAFNet fits its own variant: the lightweight ×3 / ×4, the classical
        // ×2, the real-world ×4 (nearest-neighbor tail; the large one with the 3-conv residual), and
        // NAFNet's width-64 SIDD and GoPro.
        let lightX3 = try NFKMLXSwinIR.backend(variant: .lightweightSRX3, weightsURL: nil)
        let realWorld = try NFKMLXSwinIR.backend(variant: .realWorldX4Medium, weightsURL: nil)
        let wide = try NFKMLXNAFNet.backend(variant: .siddWidth64, weightsURL: nil)
        // Real-ESRGAN's later releases run the compact generator behind the same variant enum.
        let compact = try NFKMLXRealESRGAN.backend(variant: .generalX4V3, weightsURL: nil)
        for backend in [lightX3, realWorld, wide, compact] {
            XCTAssertTrue(backend.isReady)
        }

        // HAT is SwinIR's successor: window attention plus a channel-attention branch in every block
        // and an overlapping cross-attention block closing every group.
        let hat = try NFKMLXHAT.backend(variant: .large, weightsURL: nil)
        XCTAssertEqual(hat.backendIdentifier, "hat-l-x4")

        // Representative run: Zero-DCE brightens a dark frame to a same-size image.
        let result = try zeroDCE.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(32, value: 40)]))
        XCTAssertNotNil(result.output(forKey: NFKOutputImage))

        // The siggraph17 colorizer follows user color hints: the hint image's colors apply where the
        // grayscale mask is white.
        let hinted = try siggraphColorizer.runInference(for: NFKInferenceRequest(inputs: [
            NFKInputImage: Self.solid(32),
            NFKMLXSiggraphColorizer.hintKey: Self.solid(32, value: 200),
            NFKMLXSiggraphColorizer.hintMaskKey: Self.solid(32, value: 255),
        ]))
        XCTAssertNotNil(hinted.output(forKey: NFKOutputImage), "a hinted colorization")
    }

    // MARK: 3D reconstruction (image → mesh)

    func testReconstructionModels() throws {
        try requireMLXRuntime()
        let triposr = try NFKMLXTripoSR.backend(weightsURL: nil)
        XCTAssertEqual(triposr.backendIdentifier, "triposr")
        // A coarse grid keeps the random-weight run short; the release defaults to 256.
        let request = NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(64)],
                                          parameters: [NFKMLXTripoSRParameterKey.resolution: 16])
        let result = try triposr.runInference(for: request)
        XCTAssertNotNil(result.mesh, "a mesh with vertex colors under NFKOutputMesh")

        // Stable Fast 3D reads its surface off the release's tetrahedral grid (`160_tets.npz`, beside the
        // checkpoint); a coarse lattice and a small atlas keep the random-weight run short.
        let stableFast3D = try NFKMLXStableFast3D.backend(weightsURL: nil, grid: NFKMLXTetrahedralGrid.lattice(divisions: 8))
        XCTAssertEqual(stableFast3D.backendIdentifier, "stable-fast-3d")
        let textured = try stableFast3D.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputImage: Self.solid(64)], parameters: [NFKMLXStableFast3DParameterKey.textureResolution: 64]))
        XCTAssertNotNil(textured.mesh, "a mesh under NFKOutputMesh, textured with a material when it holds a surface")

        // SPAR3D samples a point cloud first and reconstructs from it; the points come back beside the mesh,
        // and a cloud passed in under NFKInputPointCloud takes the sample's place.
        let spar3D = try NFKMLXSPAR3D.backend(weightsURL: nil, grid: NFKMLXTetrahedralGrid.lattice(divisions: 8))
        XCTAssertEqual(spar3D.backendIdentifier, "spar3d")
        let pointed = try spar3D.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputImage: Self.solid(64)],
            parameters: [NFKMLXStableFast3DParameterKey.textureResolution: 64, NFKParameterSeed: 7]))
        XCTAssertNotNil(pointed.mesh)
        XCTAssertEqual((pointed.output(forKey: NFKOutputPointCloud) as? NFKPointCloud)?.count, 512)

        // TRELLIS generates in two sampled stages; random networks at a small geometry and two steps each keep
        // the run short. The release builds from its directory and DINOv2's checkpoint.
        var geometry = NFKMLXTrellisConfiguration()
        geometry.imageSize = 28
        geometry.encoderPositionGrid = 2
        geometry.encoderWidth = 32
        geometry.encoderDepth = 1
        geometry.encoderHeads = 2
        geometry.encoderHidden = 64
        geometry.conditionWidth = 32
        geometry.structureResolution = 4
        geometry.flowWidth = 64
        geometry.flowBlocks = 1
        geometry.flowHeads = 2
        geometry.flowHidden = 128
        geometry.decoderChannels = [32, 32]
        geometry.decoderResidualBlocks = 1
        geometry.decoderMiddleBlocks = 1
        geometry.latentFlowIOWidth = 32
        geometry.decoderWidth = 256
        geometry.decoderBlocks = 2
        geometry.decoderHeads = 2
        geometry.decoderWindow = 4
        let trellis = NFKMLXTrellisFactory.backend(randomWeightsAt: geometry)
        XCTAssertEqual(trellis.backendIdentifier, "trellis-image-large")
        let generated = try trellis.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputImage: Self.solid(64)],
            parameters: [NFKMLXTrellisParameterKey.structureSteps: 2, NFKMLXTrellisParameterKey.latentSteps: 2,
                         NFKMLXTrellisParameterKey.outputs: [NFKOutputGaussianSplats]]))
        XCTAssertNotNil(generated.gaussianSplats, "Gaussians under NFKOutputGaussianSplats")
    }

    // MARK: Normals and 3D through a normal map (release directories)

    // StableNormal-turbo and Hi3DGen load released networks only; the validation store supplies them.
    func testNormalEstimationAndHi3DGen() throws {
        try requireMLXRuntime()
        guard let yoso = validationPath("IK_VAL_YOSO_NORMAL") else {
            throw XCTSkip("set IK_VAL_YOSO_NORMAL to the StableNormal-turbo release")
        }
        let normals = try NFKMLXStableNormal.backend(directoryURL: URL(fileURLWithPath: yoso))
        XCTAssertEqual(normals.backendIdentifier, "stablenormal-turbo")
        let result = try normals.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(64)]))
        XCTAssertNotNil(result.output(forKey: NFKOutputImage), "the normal map at the input's size")

        // Hi3DGen builds staged, so construction reads no network; a run loads each stage for its turn.
        guard let release = validationPath("IK_VAL_HI3DGEN"), let dinov2 = validationPath("IK_VAL_DINOV2_VITL14_REG"),
              let birefnet = validationPath("IK_VAL_BIREFNET") else {
            throw XCTSkip("set IK_VAL_HI3DGEN, IK_VAL_DINOV2_VITL14_REG, and IK_VAL_BIREFNET")
        }
        let hi3dgen = try NFKMLXHi3DGenFactory.backend(directoryURL: URL(fileURLWithPath: release),
                                                       normalDirectoryURL: URL(fileURLWithPath: yoso),
                                                       encoderWeightsURL: URL(fileURLWithPath: dinov2),
                                                       birefnetWeightsURL: URL(fileURLWithPath: birefnet), residency: .staged)
        XCTAssertEqual(hi3dgen.backendIdentifier, "hi3dgen")
        XCTAssertEqual(hi3dgen.supportedOutputKeys, [NFKOutputMesh, NFKOutputImage])
    }

    // MARK: 3D through a latent set (release directories)

    // TripoSG loads released networks only; the validation store supplies them. A staged build reads the
    // releases' configurations and weight headers and loads each network for its turn in a run.
    func testTripoSGReleases() throws {
        try requireMLXRuntime()
        guard let release = validationPath("IK_VAL_TRIPOSG"), let birefnet = validationPath("IK_VAL_BIREFNET"),
              let scribbleRelease = validationPath("IK_VAL_TRIPOSG_SCRIBBLE") else {
            throw XCTSkip("set IK_VAL_TRIPOSG, IK_VAL_BIREFNET, and IK_VAL_TRIPOSG_SCRIBBLE")
        }
        let tripoSG = try NFKMLXTripoSGFactory.backend(directoryURL: URL(fileURLWithPath: release),
                                                       birefnetWeightsURL: URL(fileURLWithPath: birefnet), residency: .staged)
        XCTAssertEqual(tripoSG.backendIdentifier, "triposg")
        XCTAssertEqual(tripoSG.supportedInputKeys, [NFKInputImage])
        XCTAssertEqual(tripoSG.supportedOutputKeys, [NFKOutputMesh])

        let scribble = try NFKMLXTripoSGFactory.backend(variant: .scribble, directoryURL: URL(fileURLWithPath: scribbleRelease),
                                                        birefnetWeightsURL: nil, residency: .staged)
        XCTAssertEqual(scribble.backendIdentifier, "triposg-scribble")
        XCTAssertEqual(scribble.supportedInputKeys, [NFKInputImage, NFKInputPrompt])
    }

    // MIDI-3D reads a photograph and its segmentation, and returns one mesh an object and their merge.
    func testMIDI3DRelease() throws {
        try requireMLXRuntime()
        guard let release = validationPath("IK_VAL_MIDI3D") else {
            throw XCTSkip("set IK_VAL_MIDI3D")
        }
        let midi = try NFKMLXMIDI3DFactory.backend(directoryURL: URL(fileURLWithPath: release), residency: .staged)
        XCTAssertEqual(midi.backendIdentifier, "midi-3d")
        XCTAssertEqual(midi.supportedInputKeys, [NFKInputImage, NFKInputMask])
        XCTAssertEqual(midi.supportedOutputKeys, [NFKOutputMeshes, NFKOutputMesh])

        // Holding a grounded segmentation, MIDI-3D reads phrases where a request carries no segmentation.
        guard let detector = validationPath("IK_VAL_GROUNDING_DINO_TINY"), let segmenter = validationPath("IK_VAL_SAM_VIT_BASE_HF") else {
            throw XCTSkip("set IK_VAL_GROUNDING_DINO_TINY and IK_VAL_SAM_VIT_BASE_HF")
        }
        let segmentation = try NFKMLXGroundedSegmentation.segmentation(detectorDirectoryURL: URL(fileURLWithPath: detector),
                                                                       segmenterDirectoryURL: URL(fileURLWithPath: segmenter))
        let prompted = try NFKMLXMIDI3DFactory.backend(directoryURL: URL(fileURLWithPath: release), residency: .staged,
                                                       segmentation: segmentation)
        XCTAssertEqual(prompted.supportedInputKeys, [NFKInputImage, NFKInputMask, NFKInputPrompt])
    }

    // MARK: Depth (image → grayscale depth)

    func testDepthModels() throws {
        try requireMLXRuntime()
        let depthAnything = try NFKMLXDepthAnything.backend(variant: .small, weightsURL: nil)
        XCTAssertEqual(depthAnything.backendIdentifier, "depth-anything-v2-small")
        let result = try depthAnything.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(64)]))
        XCTAssertNotNil(result.output(forKey: NFKOutputImage), "grayscale depth map")

        let depth3 = try NFKMLXDepthAnything3.backend(weightsURL: nil)
        XCTAssertEqual(depth3.backendIdentifier, "depth-anything-3-small")
        let result3 = try depth3.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(64)]))
        XCTAssertNotNil(result3.output(forKey: NFKOutputImage), "grayscale depth map (DA3)")

        // DA3-BASE and DA3-LARGE are the same network at their own widths, through the variant factory.
        let depth3Base = try NFKMLXDepthAnything3.backend(variant: .base, weightsURL: nil)
        // Depth Anything 3 also predicts the camera and a ray map, which a single-image backend cannot
        // carry; `NFKMLXDepth3Estimator` is the way to them.
        let estimator = try NFKMLXDepth3Estimator.estimator(variant: .small, weightsURL: nil)
        let camera = try estimator.camera(for: Self.solid(64))
        XCTAssertEqual(camera.translation.count, 3)
        XCTAssertEqual(camera.rotation.count, 9)
        XCTAssertGreaterThan(camera.focalLengthX, 0)
        XCTAssertEqual(depth3Base.backendIdentifier, "depth-anything-3-base")
    }

    // MARK: Matting (plate → foreground + alpha, matting backend)

    func testMattingModels() throws {
        try requireMLXRuntime()
        let u2net = try NFKMLXU2Net.backend(variant: .full, weightsURL: nil)
        // IS-Net is U²-Net's successor: the same Residual U-blocks behind a stride-2 stem.
        let isnet = try NFKMLXISNet.backend(weightsURL: nil)
        XCTAssertEqual(isnet.backendIdentifier, "isnet")
        let rvm = try NFKMLXRVM.backend(weightsURL: nil)
        // RVM's heavier release swaps MobileNetV3 for a ResNet-50 encoder under the same contract.
        let rvmResNet = try NFKMLXRVM.backend(variant: .resNet50, weightsURL: nil)
        XCTAssertEqual(rvmResNet.backendIdentifier, "robust-video-matting-resnet50")
        let modnet = try NFKMLXMODNet.backend(weightsURL: nil)
        // BiRefNet: high-resolution background removal (MIT), the same foreground + alpha contract.
        let birefnet = try NFKMLXBiRefNet.backend(weightsURL: nil)
        // SAM 2.1: promptable segmentation from a click, which the matting contract carries as alpha.
        let sam2 = try NFKMLXSAM2.backend(variant: .tiny, release: .sam21, weightsURL: nil)
        XCTAssertEqual(sam2.backendIdentifier, "sam2")
        for backend in [u2net, rvm, rvmResNet, modnet, birefnet, sam2] {
            XCTAssertTrue(backend.isReady)
        }
        // Representative run: MODNet portrait matte → foreground image + a separate matte.
        let result = try modnet.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(32)]))
        XCTAssertNotNil(result.output(forKey: NFKOutputImage))
        XCTAssertNotNil(result.output(forKey: NFKOutputMask), "the alpha matte comes out on its own")
    }

    // MARK: Semantic segmentation (image → grayscale class-label map)

    func testSegmentationModels() throws {
        try requireMLXRuntime()
        let segformer = try NFKMLXSegFormer.backend(weightsURL: nil)
        let deeplab = try NFKMLXDeepLab.backend(weightsURL: nil)
        let bisenet = try NFKMLXBiSeNet.backend(weightsURL: nil)
        // BiSeNetV2 replaces the ResNet-18 context path with a detail branch and a semantic branch.
        let bisenetV2 = try NFKMLXBiSeNetV2.backend(weightsURL: nil)
        for backend in [segformer, deeplab, bisenet, bisenetV2] {
            XCTAssertTrue(backend.isReady)
        }
        XCTAssertEqual(bisenetV2.backendIdentifier, "bisenet-v2")
        // Recover a class index from the grayscale label map as round(gray · (classCount − 1)).
        let result = try bisenet.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(64)]))
        XCTAssertNotNil(result.output(forKey: NFKOutputImage), "label map")
    }

    // MARK: Detection & pose (new core value types)

    func testDetectionAndPoseModels() throws {
        try requireMLXRuntime()
        // YOLO returns NFKDetection boxes under NFKOutputDetections; labels attach class names.
        let yolo = try NFKMLXYOLO.backend(weightsURL: nil, labels: nil)
        let detected = try yolo.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(32)]))
        XCTAssertNotNil(detected.detections, "detections (possibly empty)")

        // The generations after v8 share one graph interpreter. YOLO11 keeps the classic head, so it
        // runs suppression; YOLO26 and YOLOv10 predict from a one-to-one branch and need none.
        let yolo11 = try NFKMLXYOLOGenerations.backend(release: .v11Nano, weightsURL: nil, labels: nil)
        XCTAssertEqual(yolo11.backendIdentifier, "yolo11n")
        let yolo26 = try NFKMLXYOLOGenerations.backend(release: .v26Nano, weightsURL: nil, labels: nil)
        XCTAssertEqual(yolo26.backendIdentifier, "yolo26n")
        let latest = try yolo26.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(64)]))
        XCTAssertNotNil(latest.detections, "detections (possibly empty)")
        for release in [NFKMLXYOLORelease.v9Tiny, .v9Extended, .v10Nano, .v12Nano] {
            let backend = try NFKMLXYOLOGenerations.backend(release: release, weightsURL: nil, labels: nil)
            XCTAssertTrue(backend.isReady)
        }

        // RT-DETR: the license-clean (Apache-2.0) detector — same NFKOutputDetections contract, no NMS.
        let rtdetr = try NFKMLXRTDetr.backend(weightsURL: nil, labels: nil)
        let rtDetected = try rtdetr.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(64)]))
        XCTAssertNotNil(rtDetected.detections, "detections (possibly empty)")

        // RF-DETR: the Roboflow windowed-DINOv2 / Group-DETR detector — same contract, no NMS.
        let rfdetr = try NFKMLXRFDetr.backend(weightsURL: nil, labels: nil)
        let rfDetected = try rfdetr.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(64)]))
        XCTAssertNotNil(rfDetected.detections, "detections (possibly empty)")

        // Every released size of both detectors has a variant: RT-DETR's basic-block r18vd / r34vd and
        // r101vd, RF-DETR's nano / small / medium / large.
        let rtdetrSmall = try NFKMLXRTDetr.backend(variant: .r18vd, weightsURL: nil, labels: nil)
        XCTAssertEqual(rtdetrSmall.backendIdentifier, "rtdetr-r18vd")
        let rfdetrNano = try NFKMLXRFDetr.backend(variant: .nano, weightsURL: nil, labels: nil)
        XCTAssertEqual(rfdetrNano.backendIdentifier, "rf-detr-nano")

        // RF-DETR segmentation: the detector's instances, and their combined mask under NFKOutputMask.
        let segmenter = try NFKMLXRFDetrSegmentation.backend(variant: .nano, weightsURL: nil, labels: nil)
        XCTAssertEqual(segmenter.backendIdentifier, "rf-detr-seg")
        let segmented = try segmenter.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(64)]))
        XCTAssertNotNil(segmented.detections, "detections (possibly empty)")
        // Each instance's own mask comes from the network: [K, h, w] probabilities at the mask resolution,
        // one for each detection, in the same order.
        let net = NFKMLXRFDetrSegmentationNet(.segNano)
        let (found, masks) = net.segment(try NFKMLXTrainingData.tensor(Self.solid(64)), labels: nil)
        XCTAssertEqual(masks.dim(0), found.count)

        // Pose returns NFKKeypoint joints under NFKOutputPose; positions are normalized 0…1.
        let pose = try NFKMLXPose.backend(weightsURL: nil, jointNames: nil)
        let estimated = try pose.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(48)]))
        XCTAssertEqual(estimated.pose?.count, 17, "17 COCO joints")

        // ViTPose is the modern pose model: a ViT backbone under a small decoding head, decoded with
        // DARK rather than the classic quarter-cell shift.
        let vitPose = try NFKMLXVitPose.backend(weightsURL: nil, jointNames: nil)
        XCTAssertEqual(vitPose.backendIdentifier, "vitpose-base-simple")
        let vitEstimated = try vitPose.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(48)]))
        XCTAssertEqual(vitEstimated.pose?.count, 17, "17 COCO joints")
        let vitPoseClassic = try NFKMLXVitPose.backend(variant: .base, weightsURL: nil, jointNames: nil)
        XCTAssertEqual(vitPoseClassic.backendIdentifier, "vitpose-base")
    }

    // Grounding DINO boxes what a list of phrases names. The released detector loads from its release
    // directory; a small network of the same layout shows the forward a training loop reads.
    func testGroundingDINO() throws {
        try requireMLXRuntime()
        var geometry = NFKMLXGroundingDINOConfiguration(swinEmbedDimensions: 32, swinDepths: [1, 2, 1, 1],
                                                        swinHeads: [1, 2, 4, 8], swinWindowSize: 2)
        geometry.modelDimensions = 64
        geometry.encoderLayers = 1
        geometry.decoderLayers = 2
        geometry.encoderHeads = 4
        geometry.decoderHeads = 4
        geometry.encoderFeedForward = 128
        geometry.decoderFeedForward = 128
        geometry.queries = 10
        geometry.textHidden = 32
        geometry.textLayers = 1
        geometry.textHeads = 2
        geometry.textIntermediate = 64
        geometry.textVocabulary = 1100
        geometry.textPositions = 32
        let net = NFKMLXGroundingDINONet(geometry)
        let image = net.imageFeatures(MLXRandom.normal([1, 64, 64, 3]))
        let output = net.detect(image, text: NFKMLXGroundingDINOText(ids: [101, 700, 1012, 102], maxLength: 256))
        XCTAssertEqual(output.logits.shape, [10, 4], "one score per query and phrase token")
        XCTAssertEqual(output.boxes.shape, [10, 4], "one (cx, cy, w, h) box per query")

        guard let release = validationPath("IK_VAL_GROUNDING_DINO_TINY") else {
            throw XCTSkip("set IK_VAL_GROUNDING_DINO_TINY")
        }
        let detector = try NFKMLXGroundingDINO.backend(directoryURL: URL(fileURLWithPath: release))
        XCTAssertEqual(detector.backendIdentifier, NFKMLXGroundingDINO.tinyModelName)
        let request = NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(64), NFKInputPrompt: ["chair", "dog"]])
        XCTAssertNotNil(try detector.runInference(for: request).detections, "detections (possibly empty)")
    }

    // Grounded SAM: Grounding DINO boxes each phrase's objects, SAM segments each box, and the masks paint
    // MIDI-3D's label map.
    func testGroundedSegmentation() throws {
        try requireMLXRuntime()
        guard let detector = validationPath("IK_VAL_GROUNDING_DINO_TINY"), let segmenter = validationPath("IK_VAL_SAM_VIT_BASE_HF") else {
            throw XCTSkip("set IK_VAL_GROUNDING_DINO_TINY and IK_VAL_SAM_VIT_BASE_HF")
        }
        let backend = try NFKMLXGroundedSegmentation.backend(detectorDirectoryURL: URL(fileURLWithPath: detector),
                                                             segmenterDirectoryURL: URL(fileURLWithPath: segmenter))
        XCTAssertEqual(backend.backendIdentifier, NFKMLXGroundedSegmentation.modelName)
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(64),
                                                                                NFKInputPrompt: "chair, dog"]))
        let map = try XCTUnwrap(result.output(forKey: NFKOutputMask) as! CGImage?)
        XCTAssertEqual([map.width, map.height], [64, 64])
        XCTAssertNotNil(result.detections, "detections (possibly empty)")
    }

    // MARK: Embeddings (image+text → shared space)

    func testCLIPEmbeddings() throws {
        try requireMLXRuntime()
        let clip = try NFKMLXCLIP.backend(weightsURL: nil)
        let result = try clip.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(32)]))
        let embedding = try XCTUnwrap(result.embedding, "an L2-normalized image embedding")
        XCTAssertEqual(embedding.count, 512, "ViT-B/32 embedding width")
        // A prompt embeds into the same space; backend(variant:directoryURL:) reads a release's tokenizer.
        let text = try clip.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "a photo of a cat"]))
        XCTAssertEqual(text.embedding?.count, 512, "the text embedding shares the image's width")

        // The other vision-transformer releases fit their own variants: ViT-B/16, ViT-L/14, and
        // ViT-L/14@336px, the last two embedding at 768.
        let clipL14 = try NFKMLXCLIP.backend(variant: .vitL14, weightsURL: nil)
        XCTAssertEqual(clipL14.backendIdentifier, "clip-vit-l-14")

        // SigLIP 2: the CLIP upgrade — image embedding via the attention-pooling head.
        let siglip2 = try NFKMLXSigLIP2.backend(weightsURL: nil)
        let siglip2Result = try siglip2.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(224)]))
        XCTAssertNotNil(siglip2Result.output(forKey: NFKOutputEmbedding), "a SigLIP 2 image embedding")

        // TAESD: the tiny autoencoder — image → latent → image reconstruction.
        let taesd = try NFKMLXTAESD.backend(weightsURL: nil)
        let taesdResult = try taesd.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(64)]))
        XCTAssertNotNil(taesdResult.output(forKey: NFKOutputImage), "a TAESD reconstruction")
    }

    func testTextEmbeddings() throws {
        try requireMLXRuntime()
        // The released embedders load from their directories: NFKMLXQwen3Embedding.backend(directoryURL:)
        // (last-token pooled decoder) and NFKMLXEmbeddingGemma.backend(directoryURL:) (mean-pooled
        // bidirectional encoder). Here tiny random backbones exercise the modality without a download;
        // the caller tokenizes and reads the embedding through embedding(forTokens:).
        let qwen3 = try XCTUnwrap(try NFKMLXQwen3Embedding.backend(weightsURL: nil, tokenizer: nil,
                                  configuration: .tiny) as? NFKMLXTextEmbeddingBackend)
        let gemma = try XCTUnwrap(try NFKMLXEmbeddingGemma.backend(weightsURL: nil, dense2URL: nil,
                                  dense3URL: nil, tokenizer: nil, configuration: .tiny) as? NFKMLXTextEmbeddingBackend)
        for embedder in [qwen3, gemma] {
            let embedding = embedder.embedding(forTokens: [3, 17, 42, 5].map { NSNumber(value: $0) })
            XCTAssertEqual(embedder.embeddingDimensions, embedding.count, "one vector per input")
        }
    }

    func testVisionLanguage() throws {
        try requireMLXRuntime()
        // The released SmolVLM2 loads from its directory: NFKMLXSmolVLM.load(directoryURL:), then
        // model.answer(image:question:). Here the vision encoder, connector, and image processor run on
        // tiny random / synthetic inputs to exercise the pipeline without a download.
        NFKMLXRandom.seed(3)
        let vision = NFKMLXSigLIPNet(.tiny)
        let connector = NFKMLXSmolVLMConnector(visionHidden: 32, decoderHidden: 48, scaleFactor: 4)
        let features = connector(vision(MLXRandom.normal([1, 64, 64, 3])))
        XCTAssertEqual(features.shape, [1, 1, 48], "16 patches shuffle to one token at the decoder width")

        let (pixels, rows, cols) = NFKMLXSmolVLMImageProcessor.process(Self.solid(300))
        XCTAssertEqual([rows, cols], [4, 4])
        XCTAssertEqual(pixels.shape, [17, 3, 512, 512])
    }

    func testGemma3() throws {
        try requireMLXRuntime()
        // The released Gemma 3 loads from its directory: NFKMLXGemma3.backend(directoryURL:) for text
        // (NFKInputPrompt / NFKInputMessages, an NFKInputImage beside them on the multimodal 4B), or
        // NFKMLXGemma3.load(directoryURL:) then answer(image:question:). Here the tiny decoder decodes
        // through its hybrid cache and the tiny vision tower and projector produce soft tokens, so the
        // pipeline runs without a download.
        NFKMLXRandom.seed(2)
        let decoder = NFKMLXGemma3Net(.tiny)
        let cache = NFKMLXGemma3Cache(layerCount: 3, slidingWindow: 4)
        let prefill = decoder(MLXArray([Int32(3), 17, 42, 99, 7]).reshaped([1, 5]), cache: cache)
        let step = decoder(MLXArray([Int32(61)]).reshaped([1, 1]), cache: cache)
        XCTAssertEqual(prefill.shape, [1, 5, 131])
        XCTAssertEqual(step.shape, [1, 1, 131], "a cached step reads one token")
        XCTAssertEqual(cache.offset, 6)

        let tower = NFKMLXGemma3VisionNet(.tiny)                                  // 64-pixel image, 16 patches
        let projector = NFKMLXGemma3MultimodalProjector(visionHidden: 32, textHidden: 64, patchesPerSide: 4, tokensPerImage: 4)
        let soft = projector(tower(MLXRandom.uniform(low: -1, high: 1, [1, 64, 64, 3])))
        XCTAssertEqual(soft.shape, [1, 4, 64], "16 patches pool to 4 soft tokens at the decoder width")

        // A release larger than the working set, such as the 27B, streams the decoder layers it cannot
        // hold: NFKMLXGemma3.backend(directoryURL:precision:residency:) with `.streamed`, or `.automatic`,
        // which streams only where the release does not fit whole. Without a release the factory refuses.
        XCTAssertThrowsError(try NFKMLXGemma3.backend(directoryURL: URL(fileURLWithPath: "/nonexistent/gemma3"),
                                                      precision: .checkpoint, residency: .streamed))
    }

    func testShieldGemma2AndT5Gemma2() throws {
        try requireMLXRuntime()
        // ShieldGemma 2 loads from its release directory (NFKMLXShieldGemma2Backend.backend(directoryURL:)) and
        // judges an NFKInputImage against each policy. Without a release the factory refuses.
        XCTAssertThrowsError(try NFKMLXShieldGemma2Backend.backend(directoryURL: URL(fileURLWithPath: "/nonexistent/shieldgemma2")))

        // T5Gemma 2 loads from its release directory (NFKMLXT5Gemma2.backend(directoryURL:)). Here the tiny
        // network encodes a prompt once and decodes greedily through its cache, so the pipeline runs without a
        // download.
        NFKMLXRandom.seed(3)
        let net = NFKMLXT5Gemma2Net(.tiny)
        let encoding = try net.encode([2, 10, 11, 12])
        XCTAssertEqual(encoding.hidden.shape, [1, 4, 32])
        XCTAssertEqual(net.decode([2, 14], encoding: encoding).shape, [1, 2, 64])
        var options = NFKMLXGenerationOptions()
        options.temperature = 0
        options.maxTokens = 3
        XCTAssertLessThanOrEqual(try net.generate(prompt: [2, 10, 11, 12], options: options).count, 3)
    }

    func testGemma3n() throws {
        try requireMLXRuntime()
        // The released Gemma 3n loads from its directory: NFKMLXGemma3n.backend(directoryURL:) for
        // text (NFKInputPrompt / NFKInputMessages, with NFKInputImage or NFKInputAudio beside them),
        // or NFKMLXGemma3n.load(directoryURL:) then answer(image:question:). Here the tiny decoder
        // and the tiny audio encoder run without a download.
        NFKMLXRandom.seed(3)
        let decoder = NFKMLXGemma3nNet(.tiny)
        let tokens = MLXArray([Int32(3), 17, 42, 99, 7]).reshaped([1, 5])
        let cache = NFKMLXGemma3nCache(layerCount: NFKMLXGemma3nConfiguration.tiny.layerCount)
        let prefill = decoder(tokens, cache: cache)
        let step = decoder(MLXArray([Int32(61)]).reshaped([1, 1]), cache: cache)
        XCTAssertEqual(prefill.shape, [1, 5, 140])
        XCTAssertEqual(step.shape, [1, 1, 140], "a cached step reads one token")

        // AltUp holds the residual stream as four parallel copies, which the per-layer states report
        // one of; the last entry is the merged, normalized output.
        XCTAssertEqual(decoder.layerStates(tokens).count, NFKMLXGemma3nConfiguration.tiny.layerCount + 1)

        let audio = NFKMLXGemma3nAudioNet(.tiny)
        let (encoded, _) = audio(MLXRandom.normal([1, 26, 16]))
        XCTAssertEqual(encoded.shape, [1, 4, 32], "26 mel frames subsample by 4 and reduce by 2")
    }

    func testDeepSeekV41() throws {
        try requireMLXRuntime()
        // The released DeepSeek V4.1 Flash loads from its directory:
        // NFKMLXDeepSeek.backend(directoryURL:), which reads config.json and tokenizer.json, derives
        // the collapsed token map its n-gram memory addresses through, and generates one token a step
        // through NFKMLXDeepSeekCache. Nothing here downloads it, because nothing can hold it.
        //
        // The fit check is the part a consumer meets first, and it is pure arithmetic over the
        // configuration: the release stores its weights fp8 and fp4 and a load holds them bf16, so
        // what it needs is two to four times what the directory measures.
        let resident = NFKMLXDeepSeek.residentBytes(for: .v41Flash)
        XCTAssertGreaterThan(Double(resident) / 1_099_511_627_776, 1.25,
                             "763 billion parameters decode to more than 1.25 TiB of bf16")
        XCTAssertThrowsError(try NFKMLXDeepSeek.verifyFits(.v41Flash, budget: 512 << 30),
                             "a 512 GB machine cannot hold the decoded weights either")

        // Paging holds a group as the release stores it and decodes what a step reads: the routed
        // experts an expert at a time, the n-gram tables a row at a time. Each group moves the
        // figure, and the two together move it by most of the release.
        let experts = NFKMLXDeepSeek.residentBytes(for: .v41Flash, paging: .init(routedExperts: true))
        let everything = NFKMLXDeepSeek.residentBytes(for: .v41Flash, paging: .all)
        XCTAssertLessThan(experts, resident / 2, "the experts are more than half the decoder")
        XCTAssertLessThan(everything, experts, "and the n-gram tables are most of what is left")

        // What a load allocates is the decoder, and the decoder is not the release: the enumeration
        // covers the DSpark draft stack for the structural check's sake and nothing builds it.
        // Counting it is the difference between a 512 GiB machine being over budget and under it.
        XCTAssertLessThan(NFKMLXDeepSeek.decoderBytes(for: .v41Flash, paging: .all), 512 << 30,
                          "fully paged, the decoder's parameters fit a 512 GiB machine")
        XCTAssertThrowsError(try NFKMLXDeepSeek.verifyFits(.v41Flash, budget: 512 << 30),
                             "which the same machine cannot do with nothing paged")

        // The release computes in bf16, and so does a decoder loaded from it, matching the
        // release's own code bit for bit. Float32 is the opt-out,
        // NFKMLXDeepSeek.backend(directoryURL:computesInFloat32:), at twice the bytes a step reads.
        XCTAssertTrue(NFKMLXDeepSeekConfiguration.v41Flash.computesInBFloat16)
        var wide = NFKMLXDeepSeekConfiguration.v41Flash
        wide.computesInBFloat16 = false
        XCTAssertLessThan(NFKMLXDeepSeek.decoderBytes(for: .v41Flash, paging: .fullyMapped),
                          NFKMLXDeepSeek.decoderBytes(for: wide, paging: .fullyMapped),
                          "bf16 holds less than float32")

        // A picture becomes a span of positions, and the grid it plans is arithmetic over the
        // release's own settings: the aspect-preserving resize, the pad up to whole patches, and
        // the aligner's 3x3 pooling. Nothing here needs the weights.
        let processor = NFKMLXDeepSeekImageProcessor(.v41Flash)
        let plan = processor.plan(width: 1280, height: 720)
        XCTAssertEqual(plan.pixelWidth % processor.patchSize, 0, "a whole number of patches across")
        XCTAssertEqual(plan.pixelHeight % processor.patchSize, 0, "and down")
        XCTAssertEqual(plan.tokenCount, plan.tokenRows * (plan.tokenColumns + 1) + 2,
                       "a delimiter each side, and a newline ending every row of tokens")
        XCTAssertLessThanOrEqual(plan.tokenCount,
                                 NFKMLXDeepSeekVisionConfiguration.v41Flash.maximumTokenCount,
                                 "a picture costs no more positions than the release allows")

        // A directory that holds no release is refused rather than half-built. The error it carries
        // is the one reading config.json gives, so this asserts that it throws and not which code.
        let absent = URL(fileURLWithPath: "/nonexistent-deepseek-release")
        XCTAssertThrowsError(try NFKMLXDeepSeek.backend(directoryURL: absent))
    }

    func testQwen3VLVisionTower() throws {
        try requireMLXRuntime()
        // The released Qwen3-VL vision tower loads from its directory:
        // NFKMLXQwen3VL.visionNet(directoryURL:). Here a tiny random tower folds a 4×4 patch grid into
        // 4 tokens and produces the deepstack features the decoder injects.
        NFKMLXRandom.seed(1)
        let config = NFKMLXQwen3VLVisionConfiguration(
            hiddenSize: 32, depth: 4, headCount: 2, intermediateSize: 64, patchSize: 2, temporalPatchSize: 2,
            spatialMergeSize: 2, outHiddenSize: 16, positionGridSide: 4, deepstackLayers: [1, 2])
        let net = NFKMLXQwen3VLVisionNet(config)
        let (output, deepstack) = net(MLXRandom.normal([16, 24]), grid: (t: 1, h: 4, w: 4))
        eval(output)
        XCTAssertEqual(output.shape, [4, 16])
        XCTAssertEqual(deepstack.count, 2)
    }

    func testPixtralVisionTower() throws {
        try requireMLXRuntime()
        // The released Pixtral loads from its directory: NFKMLXPixtral.model(directoryURL:), then
        // answer(image:question:maxTokens:). Here a tiny random 2D-rotary tower embeds an 8×6-pixel
        // image (a 4×3 patch grid) and produces one feature per patch.
        NFKMLXRandom.seed(1)
        let config = NFKMLXPixtralVisionConfiguration(
            hiddenSize: 32, depth: 4, headCount: 2, intermediateSize: 64, patchSize: 2, imageSize: 16)
        let net = NFKMLXPixtralVisionNet(config)
        let output = net(MLXRandom.normal([1, 3, 8, 6]))
        eval(output)
        XCTAssertEqual(output.shape, [12, 32])
        let projected = NFKMLXPixtralConnector(visionSize: 32, textSize: 48)(output)
        eval(projected)
        XCTAssertEqual(projected.shape, [12, 48])
    }

    func testStateSpaceLanguageModels() throws {
        try requireMLXRuntime()
        // The released state-space decoders load from their directories: NFKMLXMamba.mambaBackend(directoryURL:)
        // (Codestral Mamba 7B, Mamba-2 blocks), NFKMLXGraniteHybrid.graniteBackend(directoryURL:) (Granite
        // 4.0-H, Mamba-2 and attention layers, dense or with routed experts), and
        // NFKMLXNemotronH.nemotronBackend(directoryURL:) (Nemotron Nano 2, Mamba-2, attention, and MLP
        // layers); each also downloads through its repo factory and registers with register(). Here
        // shrunk random geometries run each decoder over a short prompt.
        NFKMLXRandom.seed(5)
        let prompt = MLXArray([Int32(1), 5, 9, 12, 7]).reshaped([1, 5])
        let mamba = NFKMLXMamba.makeNet(NFKMLXMamba2Configuration(
            hiddenSize: 64, layerCount: 2, vocabularySize: 128, rmsEpsilon: 1e-5,
            intermediateSize: 128, headCount: 8, headDimensions: 16, stateSize: 16,
            groupCount: 2, convolutionKernel: 4, useConvolutionBias: true,
            useProjectionBias: false, tiesWordEmbeddings: false))
        XCTAssertEqual(mamba(prompt).shape, [1, 5, 128])

        let granite = NFKMLXGraniteHybrid.makeNet(NFKMLXGraniteHybridConfiguration(
            hiddenSize: 64, layerCount: 3, vocabularySize: 128, rmsEpsilon: 1e-5,
            tiesWordEmbeddings: false, headCount: 4, keyValueHeadCount: 2, headDimensions: 16,
            mambaHeadCount: 8, mambaHeadDimensions: 16, mambaGroupCount: 1, mambaStateSize: 16,
            mambaConvolutionKernel: 4, mambaExpand: 2, mambaConvolutionBias: true,
            mambaProjectionBias: false, sharedIntermediateSize: 96, expertCount: 0,
            expertsPerToken: 0, expertIntermediateSize: 0,
            embeddingMultiplier: 2.0, residualMultiplier: 0.5, attentionMultiplier: 0.25,
            logitsScaling: 3.0, layerTypes: [.mamba, .mamba, .attention]))
        XCTAssertEqual(granite(prompt).shape, [1, 5, 128])

        let nemotron = NFKMLXNemotronH.makeNet(NFKMLXNemotronHConfiguration(
            hiddenSize: 64, vocabularySize: 128, rmsEpsilon: 1e-5,
            headCount: 4, keyValueHeadCount: 2, headDimensions: 16,
            mambaHeadCount: 8, mambaHeadDimensions: 16, mambaGroupCount: 2, mambaStateSize: 16,
            mambaConvolutionKernel: 4, mambaConvolutionBias: true, mambaProjectionBias: false,
            timeStepMinimum: 0.001, intermediateSize: 96, mlpBias: false,
            layerTypes: [.mamba, .attention, .mlp]))
        XCTAssertEqual(nemotron(prompt).shape, [1, 5, 128])
    }

    func testPhi4Multimodal() throws {
        try requireMLXRuntime()
        // The released Phi-4-multimodal loads from its directory: NFKMLXPhi4MM.backend(directoryURL:precision:)
        // (Objective-C backendWithDirectoryURL:precision:error:), or from the hub through
        // backend(repo:revision:cacheDirectoryURL:precision:). NFKMLXPhi4MM.model(directoryURL:precision:)
        // then answers respond(messages:images:audios:options:): a conversation in the release's chat
        // template, any number of pictures and clips, and sampled or greedy decoding. Here the two
        // preprocessors read synthetic input, tiny random towers project it (two clips as one padded
        // batch), and a tiny partial-rotary LongRoPE decoder fuses the image and the clips into one
        // prompt, as the vision-with-speech mode does.
        NFKMLXRandom.seed(1)
        let rgb: [UInt8] = (0 ..< 500 * 300 * 3).map { (index: Int) -> UInt8 in UInt8((index * 37) % 256) }
        let image = NFKMLXPhi4MMImageProcessor.process(rgb: rgb, width: 500, height: 300)
        XCTAssertEqual(image.pixels.dim(0), 3, "a global view and a 1×2 crop grid")
        let imageNet = NFKMLXPhi4MMImageNet(NFKMLXSigLIPConfiguration(
            hiddenSize: 32, layerCount: 2, headCount: 2, intermediateSize: 64, patchSize: 14, imageSize: 448),
            decoderHidden: 48)
        let imageFeatures = imageNet.projected(pixels: image.pixels, imageSize: image.imageSize,
                                               validPatches: image.validPatches)
        XCTAssertEqual(imageFeatures.dim(0), image.tokenCount, "one embedding per reserved image token")

        let mels = try [NFKMLXPhi4MMAudioFeatures.logMel(Self.tone(44100), sampleRate: 44100),
                        NFKMLXPhi4MMAudioFeatures.logMel(Array(Self.tone(16000).prefix(8000)), sampleRate: 16000)]
        let clips = NFKMLXPhi4MMAudioNet(.tiny).projected(clips: mels, mode: .vision)
        XCTAssertEqual(clips.map { $0.dim(0) }, mels.map { NFKMLXPhi4MMAudioFeatures.tokenCount(frames: $0.dim(0)) },
                       "one embedding per reserved audio token, per clip")
        let audioFeatures = concatenated(clips, axis: 0)
        let audioTokens = audioFeatures.dim(0)

        var configuration = NFKMLXLanguageConfiguration(
            hiddenSize: 48, layerCount: 2, headCount: 3, keyValueHeadCount: 1, headDimensions: 16,
            intermediateSize: 96, vocabularySize: 200_064, ropeTheta: 10_000, rmsEpsilon: 1e-5,
            tiesWordEmbeddings: true, normalizesQueryAndKey: false)
        configuration.rotaryDimensions = 12
        var scaling = NFKMLXRoPEScaling(kind: .longrope, factor: 1, originalMaxPositionEmbeddings: 4096)
        scaling.shortFactor = Array(repeating: 1, count: 6)
        scaling.longFactor = [1, 1.5, 2, 3, 4, 6]
        scaling.maximumPositionEmbeddings = 131_072
        configuration.ropeScaling = scaling
        let decoder = NFKMLXLanguageNet(configuration)
        let ids = [NFKMLXPhi4MM.userTokenId]
            + Array(repeating: NFKMLXPhi4MM.imageTokenId, count: image.tokenCount)
            + Array(repeating: NFKMLXPhi4MM.audioTokenId, count: audioTokens)
            + [NFKMLXPhi4MM.endTokenId, NFKMLXPhi4MM.assistantTokenId]
        let hidden = NFKMLXPhi4MM.fusedHidden(decoder: decoder, inputIds: ids,
                                              features: [(NFKMLXPhi4MM.imageTokenId, imageFeatures),
                                                         (NFKMLXPhi4MM.audioTokenId, audioFeatures)])
        eval(hidden)
        XCTAssertEqual(hidden.shape, [1, ids.count, 48])
    }

    func testBagel() throws {
        try requireMLXRuntime()
        // The released BAGEL-7B-MoT loads from its directory: NFKMLXBagel.backend(directoryURL:)
        // (Objective-C backendWithDirectoryURL:error:), or from the hub through
        // backend(repo:revision:cacheDirectoryURL:includesGeneration:residency:). A request with an image
        // answers under NFKOutputText; one without generates under NFKOutputImage. Here a tiny random model
        // reads a 28×42 image and a question into its context, answers greedily, and generates a 2×3-token
        // latent from a prompt over two schedule points.
        NFKMLXRandom.seed(1)
        var language = NFKMLXLanguageConfiguration()
        language.hiddenSize = 64
        language.layerCount = 2
        language.headCount = 4
        language.keyValueHeadCount = 2
        language.headDimensions = 16
        language.intermediateSize = 96
        language.vocabularySize = 160
        language.attentionBias = true
        language.normalizesQueryAndKey = true
        language.tiesWordEmbeddings = false
        let vision = NFKMLXSigLIPConfiguration(hiddenSize: 32, layerCount: 2, headCount: 2, intermediateSize: 48,
                                               patchSize: 14, imageSize: 112)
        let net = NFKMLXBagelNet(NFKMLXBagelConfiguration(
            language: language, vision: vision, visionPatchesPerSide: 8, latentChannels: 4, autoencoderDownsample: 8,
            latentPatchSize: 2, latentPatchesPerSide: 8))
        let (messageStart, messageEnd, imageStart, imageEnd): (Int32, Int32, Int32, Int32) = (150, 151, 152, 153)

        var context = net.emptyContext()
        try net.append(visionImage: MLXRandom.uniform(low: -1, high: 1, [28, 42, 3]), to: &context,
                       start: imageStart, end: imageEnd)
        net.append(tokens: [messageStart, 7, 19, 33, messageEnd], to: &context)
        let answer = net.generateText(from: context, startToken: messageStart, endToken: messageEnd, maxLength: 4)
        XCTAssertLessThanOrEqual(answer.count, 4)

        var prompt = net.emptyContext()
        net.append(tokens: [messageStart, 41, 5, 123, messageEnd], to: &prompt)
        var options = NFKMLXBagelImageOptions()
        options.timestepCount = 2
        options.imageGuidanceScale = 1
        let latent = try net.generateLatent(noise: MLXRandom.normal([6, 16]), rows: 2, columns: 3, context: prompt,
                                            textFreeContext: net.emptyContext(), imageFreeContext: prompt,
                                            options: options, start: imageStart, end: imageEnd)
        eval(latent)
        XCTAssertEqual(latent.shape, [6, 16])
    }

    func testTypedDecisions() throws {
        try requireMLXRuntime()
        // The released model loads from a variant directory: NFKMLXLaya.laya(directoryURL:) (the root,
        // typed-decisions, or multilingual folder), then laya.decide(state:questions:) answers the same
        // NFKDecisionQuestions the hosted Jev backend takes. Here a tiny random net stands in.
        NFKMLXRandom.seed(3)
        let tokenizer = NFKMLXLayaTokenizer { text in text.unicodeScalars.map { Int($0.value % 500) + 8 } }
        let laya = try NFKMLXLaya.laya(weightsURL: nil, tokenizer: tokenizer, configuration: .tiny)
        let answers = laya.decide(state: "Help! My payouts have been failing for 3 days.", questions: [
            "department": NFKDecisionQuestion.choiceQuestion(withInstructions: "Which team should handle this?",
                                                             options: ["billing", "technical", "sales"]),
            "urgent": NFKDecisionQuestion.noulQuestion(withInstructions: "The customer needs an answer today."),
        ])
        XCTAssertEqual(answers.count, 2)
        XCTAssertTrue(["billing", "technical", "sales"].contains(answers["department"]?.choice ?? ""))
        XCTAssertTrue((0 ... 1).contains(answers["urgent"]?.probability ?? -1))
        // The same through the contract: NFKInputState + NFKInputQuestions in, NFKOutputAnswers out.
        let backend = laya.makeBackend()
        let request = NFKInferenceRequest(inputs: [NFKInputState: "My invoice is wrong.",
                                                   NFKInputQuestions: ["urgent": NFKDecisionQuestion.noulQuestion(withInstructions: "Urgent?")]])
        XCTAssertEqual(try backend.runInference(for: request).answers?["urgent"]?.type, .noul)
    }

    func testTypedDecisionsCommunityReproductions() throws {
        try requireMLXRuntime()
        // open-jev-deberta reads the state and every question in one DeBERTa pass:
        //   NFKMLXOpenJevDeBERTa.openJev(revision: NFKMLXOpenJevDeBERTa.measuredRevision, cacheDirectoryURL: nil)
        // Open-Jev scores each candidate with a Qwen3.5 text model and a LoRA adapter:
        //   NFKMLXOpenJev.openJev(variant: .twoB, revision: nil, cacheDirectoryURL: nil)
        // Both take the NFKDecisionQuestions Laya and the hosted Jev take. Tiny random nets stand in.
        NFKMLXRandom.seed(4)
        let questions: [NFKDecisionQuestion] = [
            .choiceQuestion(withInstructions: "Which team?", options: ["billing", "technical", "sales"]),
            .noulQuestion(withInstructions: "Urgent?"),
        ]
        let characters = NFKMLXDecisionTokenizer { text in text.unicodeScalars.map { Int($0.value % 400) + 10 } }
        let deberta = NFKMLXOpenJevDeBERTa(net: NFKMLXOpenJevDeBERTaNet(.tiny), tokenizer: characters)
        let ordered = try deberta.decide(state: "My invoice is wrong.", questions: questions)
        XCTAssertEqual(ordered.map(\.type), [.choice, .noul])

        let words = NFKMLXDecisionTokenizer { text in
            text.split(whereSeparator: \.isWhitespace).map { $0.unicodeScalars.reduce(7) { ($0 * 31 + Int($1.value)) % 500 } + 5 }
        }
        let openJev = NFKMLXOpenJev(net: NFKMLXOpenJevNet(.tiny), tokenizer: words)
        // Behind the contract, as NFKTypeSafeBackend is: NFKInputState + NFKInputQuestions in.
        let request = NFKInferenceRequest(inputs: [NFKInputState: "My invoice is wrong.",
                                                   NFKInputQuestions: ["urgent": questions[1]]])
        XCTAssertEqual(try openJev.makeBackend().runInference(for: request).answers?["urgent"]?.type, .noul)
    }

    func testTypedDecisionsPplxDecider() throws {
        try requireMLXRuntime()
        // pplx-decider reads the state and every question in one pass of a fine-tuned Qwen3.5 text model,
        // answering each at its own marker:
        //   NFKMLXPplxDecider.decider(variant: .flash, revision: nil, cacheDirectoryURL: nil, quantizationBits: 0)
        // The 27B release packs to 4 bits as it loads: quantizationBits: 4. A tiny random net stands in.
        NFKMLXRandom.seed(5)
        let words = NFKMLXDecisionTokenizer { (text: String) -> [Int] in
            text.components(separatedBy: NFKMLXPplxDeciderPrompt.marker).enumerated().flatMap { (index: Int, piece: String) -> [Int] in
                (index > 0 ? [7] : []) + piece.split(whereSeparator: \.isWhitespace)
                    .map { (word: Substring) -> Int in word.unicodeScalars.reduce(7) { ($0 * 31 + Int($1.value)) % 490 } + 10 }
            }
        }
        let decider = NFKMLXPplxDecider(net: NFKMLXPplxDeciderNet(.tiny), tokenizer: words)
        let request = NFKInferenceRequest(inputs: [
            NFKInputState: "My invoice is wrong and I need it fixed today.",
            NFKInputQuestions: ["team": NFKDecisionQuestion.choiceQuestion(withInstructions: "Which team?",
                                                                           options: ["billing", "technical", "sales"]),
                                "urgent": NFKDecisionQuestion.noulQuestion(withInstructions: "Is it urgent?")],
        ])
        let answers = try decider.makeBackend().runInference(for: request).answers
        XCTAssertEqual(answers?["team"]?.type, .choice)
        XCTAssertEqual(answers?["urgent"]?.type, .noul)
    }

    /// A validation-store path from the environment, or else from `~/.inferkit-validation.json`, which
    /// `Tools/validation-assets/fetch.py` writes.
    private func validationPath(_ key: String) -> String? {
        if let value = ProcessInfo.processInfo.environment[key] { return value }
        let file = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".inferkit-validation.json")
        let store = (try? JSONSerialization.jsonObject(with: Data(contentsOf: file))) as? [String: Any]
        return store?[key] as? String
    }

    // Docs/examples.md "Downloading and setting up Laya": one call fetches a variant into the hub cache
    // and builds it; a cached file is not fetched again. Here the cache is seeded from the local
    // validation store (IK_VAL_LAYA), so the call reads it without the network.
    func testTypedDecisionsDownloadAndSetup() throws {
        try requireMLXRuntime()
        guard let root = validationPath("IK_VAL_LAYA") else {
            throw XCTSkip("set IK_VAL_LAYA to the Laya release")
        }
        let cache = FileManager.default.temporaryDirectory.appendingPathComponent("laya-example-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: cache) }
        let snapshot = cache.appendingPathComponent("\(NFKMLXLaya.repository)/\(NFKMLXLaya.measuredRevision)")
        for path in NFKMLXLaya.releaseFiles(for: .typedDecisions) {
            let link = snapshot.appendingPathComponent(path)
            try FileManager.default.createDirectory(at: link.deletingLastPathComponent(), withIntermediateDirectories: true)
            try FileManager.default.createSymbolicLink(at: link, withDestinationURL: URL(fileURLWithPath: root).appendingPathComponent(path))
        }

        let laya = try NFKMLXLaya.laya(variant: .typedDecisions, revision: NFKMLXLaya.measuredRevision,
                                       cacheDirectoryURL: cache)
        let answer = laya.answer(state: "I was charged twice for one order.",
                                 question: .choiceQuestion(withInstructions: "Which team should handle this?",
                                                           options: ["billing", "technical", "sales"]))
        XCTAssertTrue(["billing", "technical", "sales"].contains(answer.choice ?? ""))

        // The asynchronous form hands the folder to a completion handler on a background queue.
        let done = expectation(description: "download")
        NFKMLXLaya.download(variant: .typedDecisions, revision: NFKMLXLaya.measuredRevision,
                            cacheDirectoryURL: cache) { folder, error in
            XCTAssertNil(error)
            XCTAssertEqual(folder?.lastPathComponent, "typed-decisions")
            done.fulfill()
        }
        wait(for: [done], timeout: 30)
    }

    func testReranking() throws {
        try requireMLXRuntime()
        // The released reranker loads from its directory: NFKMLXModernBERTReranker.reranker(directoryURL:),
        // then reranker.rankedIndices(query:documents:) / scores(query:documents:) score a query against
        // each candidate and order them. Here a tiny random net stands in without a download.
        NFKMLXRandom.seed(2)
        let reranker = try NFKMLXModernBERTReranker.reranker(weightsURL: nil, tokenizer: nil,
                                                             configuration: .tiny)
        XCTAssertEqual(NFKMLXModernBERTReranker.modelName, "gte-reranker-modernbert-base")
        // With no tokenizer the request path returns a neutral 0; a release directory supplies the
        // byte-level BPE tokenizer that makes the score meaningful.
        XCTAssertTrue(reranker.score(query: "a query", document: "a candidate document").isFinite)
    }

    func testMultimodalRetrieval() throws {
        try requireMLXRuntime()
        // The released pair loads from its directory: NFKMLXQwen3VLEmbedder.embedder(directoryURL:)
        // and NFKMLXQwen3VLReranker.reranker(directoryURL:), then embedding(forText:) /
        // embedding(forImage:text:instruction:) and scores(query:documents:). Both are 4.3 GB, so
        // what runs here without a download is the prompt each is trained to read and the probe a
        // consumer trains over the frozen backbone.
        let prompt = NFKMLXQwen3VLEmbedder.prompt(text: "a red bicycle", imageTokens: 4,
                                                  instruction: "Represent the photo")
        XCTAssertTrue(prompt.hasPrefix("<|im_start|>system\nRepresent the photo.<|im_end|>"),
                      "the instruction is punctuated and goes in the system turn")
        XCTAssertTrue(prompt.hasSuffix("<|im_start|>assistant\n"))
        let pair = NFKMLXQwen3VLReranker.prompt(query: "how tall is it", queryImageTokens: 0,
                                                document: "330 metres", documentImageTokens: 0,
                                                instruction: nil)
        XCTAssertTrue(pair.contains("<Query>:how tall is it\n<Document>:330 metres"))

        let adapter = NFKMLXQwen3VLEmbeddingAdapter(dimensions: 8)
        let embeddings = MLXRandom.normal([2, 8])
        let adapted = adapter(embeddings)
        eval(adapted)
        XCTAssertEqual(adapted.shape, [2, 8])
        let head = NFKMLXQwen3VLRerankerHead(dimensions: 8)
        let logits = head(MLXRandom.normal([3, 8]))
        eval(logits)
        XCTAssertEqual(logits.shape, [3])
    }

    func testHybridLanguageModels() throws {
        try requireMLXRuntime()
        // The Qwen3.5-family hybrid interleaves gated linear-attention layers with a full-attention
        // layer every fourth; its configuration reads from a release through
        // NFKMLXHybridLanguage.configuration(fromHuggingFace:). Qwen4-Exp (Qwen3.8-Flash-Next) adds
        // hyper-connections, an indexer, routed experts, and hashed n-gram embeddings. A release loads
        // through NFKMLXHybridLanguage.network(directoryURL:) or NFKMLXQwen4Exp.network(directoryURL:),
        // and each serves text through its backend(directoryURL:). Here shrunk random geometries run a
        // short prompt.
        NFKMLXRandom.seed(6)
        let prompt = MLXArray([Int32(1), 5, 9, 12, 7]).reshaped([1, 5])
        let hybrid = NFKMLXHybridLanguage.makeNet(NFKMLXHybridConfiguration(
            hiddenSize: 64, layerCount: 4, intermediateSize: 128, vocabularySize: 256, headCount: 4,
            keyValueHeadCount: 2, headDimensions: 16, ropeTheta: 10_000, partialRotaryFactor: 0.25,
            gatesAttentionOutput: true, linearKeyHeadCount: 2, linearKeyHeadDimensions: 8,
            linearValueHeadCount: 4, linearValueHeadDimensions: 8, linearConvolutionKernel: 4,
            fullAttentionInterval: 4))
        XCTAssertEqual(hybrid(prompt).shape, [1, 5, 256])

        let qwen4Exp = NFKMLXQwen4Exp.makeNet(.tiny)
        XCTAssertEqual(qwen4Exp(prompt).shape, [1, 5, NFKMLXQwen4ExpConfiguration.tiny.vocabularySize])
    }

    func testGemma4ConditionalGeneration() throws {
        try requireMLXRuntime()
        // NFKMLXGemma4ConditionalGeneration joins a Gemma 4 decoder with its vision and audio towers:
        // each tower's soft tokens replace the placeholder tokens in the prompt, and the prefill-only loop
        // generates from the fused sequence. A release's decoder, towers, and embedders load from its
        // directory; here a tiny random vision tower and decoder read an 8-pixel picture.
        NFKMLXRandom.seed(8)
        let vision = NFKMLXGemmaLanguage.makeVisionNet(NFKMLXGemma4VisionConfiguration(
            hiddenSize: 32, layerCount: 1, headCount: 4, keyValueHeadCount: 4, headDimensions: 8,
            intermediateSize: 48, patchSize: 4, positionEmbeddingSize: 16, poolingKernelSize: 1))
        let decoder = NFKMLXGemmaLanguage.makeNet(NFKMLXGemmaConfiguration(
            hiddenSize: 16, layerCount: 2, intermediateSize: 32, vocabularySize: 200, headCount: 2,
            keyValueHeadCount: 1, headDimensions: 8, globalHeadDimensions: 8, slidingWindow: 16,
            perLayerInputSize: 8, sharedKeyValueLayers: 0, finalLogitSoftcap: 0,
            layerTypes: [.sliding, .sliding], perLayerVocabularySize: 200))
        let imageToken = 100
        let model = NFKMLXGemma4ConditionalGeneration(
            decoder: decoder, visionTower: vision,
            visionEmbedder: NFKMLXGemma4MultimodalEmbedder(multimodalHidden: 32, textHidden: 16),
            imageProcessor: NFKMLXGemma4ImageProcessor(patchSize: 4, poolingKernelSize: 1, maxSoftTokens: 4),
            imageTokenId: imageToken, audioTokenId: 101, padTokenId: 0)
        let picture = Self.solid(8, value: 120)
        let soft = try XCTUnwrap(model.visionSoftTokens(for: picture))
        XCTAssertEqual(soft.shape, [4, 16], "four soft tokens at the decoder width")
        let prompt = [1, imageToken, imageToken, imageToken, imageToken, 5, 6]
        XCTAssertEqual(model.generate(promptTokens: prompt, image: picture, maxTokens: 2).count, 2)
    }

    // MARK: Documents and unified vision (image → text, boxes)

    func testDocumentAndUnifiedVisionModels() throws {
        try requireMLXRuntime()
        // The released models load from their directories: NFKMLXFlorence2.backend(directoryURL:) (a task
        // token in, a caption, text, or boxes out), NFKMLXTrOCR.backend(directoryURL:) (a handwritten line
        // to text), and NFKMLXTableTransformer.backend(directoryURL:) (a table crop to labeled structure
        // boxes). Here tiny random networks in the released layouts run one forward each.
        NFKMLXRandom.seed(9)
        let florence = NFKMLXFlorence2Net(
            vision: NFKMLXFlorence2VisionConfiguration(depths: [1, 1, 2, 1], embedDim: [8, 16, 32, 64],
                                                       numHeads: [1, 2, 4, 8], numGroups: [1, 2, 4, 8],
                                                       windowSize: 2, projectionDim: 32),
            text: NFKMLXSeq2SeqConfiguration(
                vocabularySize: 64, dModel: 32, encoderLayers: 1, decoderLayers: 1, heads: 2, encoderFFDim: 64,
                decoderFFDim: 64, maxPositions: 64, activation: .gelu, positions: .learned,
                normalizeBefore: false, finalLayerNorm: false, layerNormEmbedding: true, scaleEmbedding: false,
                finalLogitsBias: true, padTokenId: 1, eosTokenId: 2, decoderStartTokenId: 2))
        let page = MLXRandom.normal([1, 64, 64, 3])
        let taskTokens = MLXArray([Int32(0), 5, 6, 2]).reshaped([1, 4])
        let imageTokens = florence.imageFeatures(page).dim(1)
        XCTAssertEqual(florence.encode(pixels: page, inputIds: taskTokens).shape, [1, imageTokens + 4, 32],
                       "the image tokens precede the task prompt in one encoder sequence")

        let trocr = NFKMLXTrOCRNet(
            vision: NFKMLXTrOCRVisionConfiguration(imageSize: 32, hiddenSize: 32, layers: 1, heads: 2,
                                                   intermediateSize: 64, qkvBias: true),
            language: NFKMLXSeq2SeqConfiguration(
                vocabularySize: 40, dModel: 32, encoderLayers: 0, decoderLayers: 1, heads: 2, encoderFFDim: 64,
                decoderFFDim: 64, maxPositions: 64, activation: .relu, positions: .learned,
                normalizeBefore: false, finalLayerNorm: false, layerNormEmbedding: true, scaleEmbedding: true,
                finalLogitsBias: false, padTokenId: 1, eosTokenId: 2, decoderStartTokenId: 2,
                crossAttentionWidth: 32))
        let line = try NFKMLXTrOCRProcessor.pixelValues(Self.solid(64, value: 30), side: 32)
        let firstStep = trocr.decode(MLXArray([Int32(2)]).reshaped([1, 1]), memory: trocr.imageFeatures(line),
                                     cache: trocr.makeCache())
        XCTAssertEqual(firstStep.shape, [1, 1, 40], "next-token logits over the vocabulary")

        var tableGeometry = NFKMLXTableTransformerConfiguration()
        tableGeometry.dModel = 32
        tableGeometry.encoderLayers = 1
        tableGeometry.decoderLayers = 1
        tableGeometry.encoderAttentionHeads = 2
        tableGeometry.decoderAttentionHeads = 2
        tableGeometry.encoderFFNDim = 64
        tableGeometry.decoderFFNDim = 64
        tableGeometry.numQueries = 6
        tableGeometry.numLabels = 3
        tableGeometry.labels = ["table", "table row", "table column"]
        let table = NFKMLXTableTransformerNet(tableGeometry)
        let crop = try NFKMLXTableTransformerProcessor.pixelValues(Self.solid(96, value: 230), sizing: .longestEdge(64))
        XCTAssertLessThanOrEqual(table.detect(crop, threshold: 0.5).count, 6, "at most one box per query")
    }

    // MARK: Referring segmentation (image + prompt → text + mask)

    func testReferringSegmentation() throws {
        try requireMLXRuntime()
        // The released Sa2VA loads from its directory: NFKMLXSa2VA.backend(directoryURL:) answers a
        // referring prompt under NFKInputPrompt with text and, for each [SEG] it emits, a mask under
        // NFKOutputMask. Here a tiny random InternViT tower, projector, and decoder fuse one tile into the
        // prompt and decode a few tokens; the SAM 2 grounding encoder is built and never run.
        NFKMLXRandom.seed(10)
        let sa2va = NFKMLXSa2VANet(NFKMLXSa2VAConfiguration(
            visionHiddenSize: 64, visionLayers: 1, visionHeads: 4, visionIntermediateSize: 96,
            patchSize: 14, imageSize: 28, decoderHiddenSize: 32,
            decoder: .init(hiddenSize: 32, layerCount: 1, headCount: 2, keyValueHeadCount: 1, intermediateSize: 32,
                           vocabularySize: 16, ropeTheta: 10_000, rmsEpsilon: 1e-6, tiesWordEmbeddings: false,
                           attentionBias: true),
            imageContextTokenId: 1, segmentationTokenId: 2))
        let tile = sa2va.imageFeatures(pixelValues: MLXRandom.normal([1, 3, 28, 28]))
        XCTAssertEqual(tile.shape, [1, sa2va.configuration.tokensPerTile, 32])
        let answer = sa2va.generate(inputIds: [3, 1, 4], imageFeatures: tile, maximumTokens: 3, endToken: 15)
        XCTAssertLessThanOrEqual(answer.tokens.count, 3)
    }

    // MARK: Time-series forecasting (a numeric series → quantile forecasts)

    func testTimeSeriesForecasting() throws {
        try requireMLXRuntime()
        // The released forecasters load from their files: NFKMLXTimesFM.timesFM(directoryURL:) (TimesFM
        // 2.5) and NFKMLXChronos.chronos(weightsURL:) (Chronos-Bolt). Here tiny random networks forecast a
        // short series.
        NFKMLXRandom.seed(11)
        let series = (0 ..< 96).map { Float(sin(Double($0) * 0.3)) * 5 + 20 }
        var timesFMGeometry = NFKMLXTimesFMConfiguration()
        timesFMGeometry.hiddenSize = 64
        timesFMGeometry.intermediateSize = 64
        timesFMGeometry.numLayers = 1
        timesFMGeometry.numHeads = 4
        let timesFM = NFKMLXTimesFM(net: NFKMLXTimesFMNet(timesFMGeometry))
        let forecast = try timesFM.forecast(context: series, horizon: 10)
        XCTAssertEqual(forecast.pointForecast.count, 10)
        XCTAssertEqual(forecast.quantileForecasts.count, 9, "the 0.1 … 0.9 quantile rows")

        let chronos = NFKMLXChronos(net: NFKMLXChronosNet(.tiny))
        let rows = chronos.forecast(context: Array(series.suffix(64)), horizon: 8)
        XCTAssertEqual(rows.count, 9, "one row per quantile level")
        XCTAssertEqual(rows[4].count, 8, "the median row is the point forecast")
    }

    // MARK: Video (frame pair / recurrent, tensor & module backends)

    func testVideoModels() throws {
        try requireMLXRuntime()
        // RIFE / RAFT take two frames under frame0 / frame1; VideoSR upscales single frames or a clip.
        let rife = try NFKMLXRIFE.backend(weightsURL: nil)
        // RIFE v4 is the later release, conditioned on a timestep; the midpoint unless a request asks
        // for another point under timestepKey.
        let rifeV4 = try NFKMLXRIFEv4.backend(weightsURL: nil)
        let raft = try NFKMLXRAFT.backend(weightsURL: nil)
        let videoSR = try NFKMLXVideoSR.backend(weightsURL: nil)
        for backend in [rife, rifeV4, raft, videoSR] {
            XCTAssertTrue(backend.isReady)
        }
        XCTAssertEqual(rifeV4.backendIdentifier, "rife-v4")
        let result = try videoSR.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(16)]))
        XCTAssertNotNil(result.output(forKey: NFKOutputImage), "×4 upscaled frame")

        // A quarter of the way from frame0 to frame1.
        let quarter = try rifeV4.runInference(for: NFKInferenceRequest(
            inputs: [NFKMLXRIFE.frame0Key: Self.solid(64, value: 40), NFKMLXRIFE.frame1Key: Self.solid(64, value: 200)],
            parameters: [NFKMLXRIFEv4.timestepKey: 0.25]))
        XCTAssertNotNil(quarter.output(forKey: NFKOutputImage), "the frame at timestep 0.25")

        // Cosmos Tokenizer: an image or a clip → a continuous latent or discrete tokens → a reconstruction.
        let cosmos = try NFKMLXCosmosTokenizer.backend(variant: .discreteImage8x8, weightsURL: nil)
        let cosmosResult = try cosmos.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(16)]))
        XCTAssertNotNil(cosmosResult.output(forKey: NFKOutputImage), "a Cosmos Tokenizer reconstruction")

        // V-JEPA 2: a clip becomes one mean-pooled feature vector. The released encoders and classifiers
        // load from their directories through NFKMLXVJEPA2.backend(directoryURL:); here a tiny random
        // encoder reads a two-frame clip.
        var vjepa2Geometry = NFKMLXVJEPA2Configuration()
        vjepa2Geometry.hiddenSize = 64
        vjepa2Geometry.numHiddenLayers = 2
        vjepa2Geometry.numAttentionHeads = 4
        vjepa2Geometry.framesPerClip = 2
        vjepa2Geometry.cropSize = 32
        vjepa2Geometry.shortestEdge = 36
        let vjepa2 = NFKMLXVJEPA2Net(vjepa2Geometry)
        let clip = try NFKMLXVJEPA2Processor.clip(frames: [Self.solid(48, value: 40), Self.solid(48, value: 200)],
                                                  configuration: vjepa2Geometry)
        XCTAssertEqual(vjepa2.embedding(clip).count, 64, "one feature per hidden channel")
    }

    // MARK: Text → image (built by factory)

    // The tiny configuration keeps the example fast; a release directory is what makes it a picture.
    func testTextToImage() throws {
        try requireMLXRuntime()
        let backend = NFKMLXTextToImage.backend(configuration: .tiny)
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "a watercolor lighthouse at dawn"],
                                          parameters: [NFKParameterSteps: 2])
        XCTAssertNotNil(try backend.runInference(for: request).output(forKey: NFKOutputImage))
    }

    // Docs/examples.md "Few-step adapters": a released LoRA merged into the UNet, under the sampler it was
    // distilled for. The release and the adapter come from the validation store; without them the
    // example skips.
    func testTextToImageAdapter() throws {
        try requireMLXRuntime()
        guard let sd15Directory = validationPath("IK_VAL_SD15_DIR"),
              let lcmLoRA = validationPath("IK_VAL_LCM_LORA_SD15") else {
            throw XCTSkip("set IK_VAL_SD15_DIR and IK_VAL_LCM_LORA_SD15")
        }
        // LCM-LoRA on Stable Diffusion 1.5: latent-consistency/lcm-lora-sdv1-5
        let lcm = try NFKMLXTextToImage.backend(configuration: .stableDiffusion15.withSampler(.lcm),
                                                directoryURL: URL(fileURLWithPath: sd15Directory),
                                                adapterURL: URL(fileURLWithPath: lcmLoRA))
        // SDXL-Lightning takes the same call with `.sdxlLightning` on the SDXL base release directory.
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "a watercolor lighthouse at dawn"],
                                          parameters: [NFKParameterSeed: 42, NFKParameterSteps: 1,
                                                       NFKParameterWidth: 64, NFKParameterHeight: 64])
        XCTAssertNotNil(try lcm.runInference(for: request).output(forKey: NFKOutputImage))

        // Hyper-SD's unified adapter: ByteDance/Hyper-SD's Hyper-SD15-1step-lora.safetensors under the
        // trajectory consistency sampler, one to eight steps.
        if let hyperLoRA = validationPath("IK_VAL_HYPER_SD15_1STEP_LORA") {
            let hyper = try NFKMLXTextToImage.backend(configuration: .stableDiffusion15.withSampler(.tcd),
                                                      directoryURL: URL(fileURLWithPath: sd15Directory),
                                                      adapterURL: URL(fileURLWithPath: hyperLoRA))
            XCTAssertNotNil(try hyper.runInference(for: request).output(forKey: NFKOutputImage))
        }
    }

    func testFlux2TextToImage() throws {
        try requireMLXRuntime()
        // The released path is `NFKMLXFlux2.flux2(directoryURL:)` over a diffusers FLUX.2 [klein]
        // release — transformer, autoencoder, Qwen3 text encoder and tokenizer — then
        // `image(forPrompt:)`, which renders the release's own chat template, reads three layers of
        // the encoder, denoises, and decodes. That is several gigabytes of weights, so what runs here
        // is the same public pipeline at a tiny geometry with the conditioning supplied directly.
        var vae = NFKMLXSDVAEConfiguration.flux2
        vae.latentChannels = 4
        vae.blockChannels = [8, 16]
        vae.layersPerBlock = 1
        vae.normalizationGroups = 4
        var geometry = NFKMLXFlux2Configuration.tiny
        geometry.inChannels = 16                                       // 4 latent channels, 2×2 patch

        let pipeline = NFKMLXFlux2Pipeline(
            transformer: NFKMLXFlux2TransformerNet(geometry),
            autoencoder: NFKMLXSDAutoencoder(configuration: vae),
            codec: NFKMLXFlux2LatentCodec(patchedChannels: 16, epsilon: 1e-4, patch: 2))
        let conditioning = MLXRandom.normal([1, 5, geometry.jointAttentionDim])
        let image = try pipeline.generate(promptEmbeds: conditioning, latentHeight: 2, latentWidth: 3,
                                          steps: 2, seed: 1)
        eval(image)
        XCTAssertEqual(image.shape[3], 3, "the pipeline decodes to RGB")
        XCTAssertEqual(NFKMLXFlux2.modelName, "flux.2-klein-4b")
    }

    func testFlux3TextToImage() throws {
        try requireMLXRuntime()
        // The released path is `NFKMLXFlux3.flux3(directoryURL:)` over a FLUX 3 Image Klein release (the
        // transformer, FLUX.2's autoencoder, and a Qwen3-VL 4B text encoder), then
        // `cgImage(forPrompt:negativePrompt:references:boxes:width:height:seed:)`, which captions the prompt
        // through the prompt upsampler where one is set, encodes it, denoises, and decodes. That is about
        // 20 GB of weights, so what runs here is the same public pipeline at a tiny geometry with the
        // conditioning supplied directly, the flow map's 16 steps cut to two.
        var vae = NFKMLXSDVAEConfiguration.flux2
        vae.latentChannels = 2
        vae.blockChannels = [8, 16]
        vae.layersPerBlock = 1
        vae.normalizationGroups = 4
        let geometry = NFKMLXFlux3Configuration.tiny                   // 2 latent channels, 2×2 patch
        let pipeline = NFKMLXFlux3Pipeline(
            transformer: NFKMLXFlux3TransformerNet(geometry),
            autoencoder: NFKMLXSDAutoencoder(configuration: vae),
            codec: NFKMLXFlux2LatentCodec(patchedChannels: geometry.inChannels, epsilon: 1e-4, patch: 2))
        let conditioning = MLXRandom.normal([1, 5, geometry.jointAttentionDim])
        let image = try pipeline.generate(promptEmbeds: conditioning, latentHeight: 2, latentWidth: 3, steps: 2,
                                          guidanceScale: 1, seed: 1)
        eval(image)
        XCTAssertEqual(image.shape[3], 3, "the pipeline decodes to RGB")
        XCTAssertEqual(NFKMLXFlux3.modelName, "flux-3-image-klein")

        // Boxes place elements on the image, coordinates [y_min, x_min, y_max, x_max] from 0 to 1.
        let box = NFKMLXFlux3Box(identifier: "fox", desc: "a red fox", bbox: [0.2, 0.1, 0.9, 0.6])
        XCTAssertEqual(NFKMLXFlux3Layout.json(try NFKMLXFlux3Layout.rows([box])),
                       #"[{"id": "fox", "bbox": [200, 100, 900, 600], "desc": "a red fox"}]"#)
    }

    func testResidencyPagesAMixture() throws {
        try requireMLXRuntime()
        // A release directory is held as an NFKMLXResidency says. The language, Gemma, and FLUX factories
        // take one: `NFKMLXLanguage.backend(directoryURL:residency:)`,
        // `NFKMLXGemmaLanguage.backend(directoryURL:precision:residency:)`, and
        // `NFKMLXFlux.flux(directoryURL:residency:)`. `.paged` leaves a mixture's routed experts in the
        // release and reads each as the router reaches it; what runs here is the same load over a tiny
        // mixture written as a release.
        let source = NFKMLXLanguage.makeNet(.tinyMixture)
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("residency-example-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try NFKMLXWeights.save(source, to: directory.appendingPathComponent("model.safetensors"))

        let paged = NFKMLXLanguage.makeNet(.tinyMixture)
        try NFKMLXLanguage.loadWeights(into: paged, fromDirectory: directory, precision: .float32,
                                       residency: .paged)
        let store = try XCTUnwrap(paged.expertStore, "the routed experts stay in the release")
        store.cacheByteBudget = 1 << 20

        let tokens = MLXArray([3, 17, 42, 8].map { Int32($0) }).reshaped([1, 4])
        XCTAssertEqual(paged(tokens).asArray(Float.self), source(tokens).asArray(Float.self),
                       "a paged model computes the resident model's logits")
        XCTAssertGreaterThan(store.materializeCount, 0, "and read only the experts it routed to")
    }

    func testResidencyStreamsADenseDecoder() throws {
        try requireMLXRuntime()
        // A dense release larger than the working set streams the decoder layers it cannot hold:
        // `NFKMLXLanguage.backend(directoryURL:precision:residency:)` with `.streamed`, or `.automatic`,
        // which streams only where the release does not fit whole; `NFKMLXQwen3VL` and `NFKMLXPixtral`
        // take the same choice. What runs here is the same load over a tiny decoder written as a release,
        // planned against the least budget a stream needs, which holds none of its layers.
        var geometry = NFKMLXLanguageConfiguration.tiny
        geometry.layerCount = 4
        let source = NFKMLXLanguage.makeNet(geometry)
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("streaming-example-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try NFKMLXWeights.save(source, to: directory.appendingPathComponent("model.safetensors"))

        let stage = try NFKMLXLayerStream.footprint(directory: directory, precision: .float32, includes: { _ in true },
                                                    layerOf: { NFKMLXLanguage.streamedLayer(ofModuleKey: $0)?.layer })
        let streamed = NFKMLXLanguage.makeNet(geometry)
        try NFKMLXLanguage.loadWeights(into: streamed, fromDirectory: directory, precision: .float32, residency: .streamed,
                                       budget: NFKMLXResidencyBudget.leastBudget(holding: stage.streamedMinimumBytes))
        XCTAssertEqual(streamed.layerStream?.layers, [0, 1, 2, 3], "every layer is read in its turn")

        let tokens = MLXArray([3, 17, 42, 8].map { Int32($0) }).reshaped([1, 4])
        XCTAssertEqual(streamed(tokens).asArray(Float.self), source(tokens).asArray(Float.self),
                       "a streamed decoder computes the held decoder's logits")
        try streamed.verifyStream()

        // A backend over the release reports the placement, as one built by
        // `NFKMLXLanguage.backend(directoryURL: releaseDirectory, precision: .checkpoint, residency: .automatic)` does:
        //   print((qwen as? NFKMLXLanguageBackend)?.streamedLayerCount ?? 0)   // 0 where the release fits whole
        let qwen: any NFKInferenceBackend = NFKMLXLanguageBackend(net: streamed, tokenizer: nil, identifier: "tiny")
        XCTAssertEqual((qwen as? NFKMLXLanguageBackend)?.streamedLayerCount, 4)
    }

    func testQwenImageTextToImage() throws {
        try requireMLXRuntime()
        // The released pipeline loads each stage from its own directory:
        // NFKMLXQwenImage.makeNet + loadWeights for the 7.1B transformer,
        // NFKMLXQwenImageVAE.net(directoryURL:) for the autoencoder, and NFKMLXQwen3VL.decoder for
        // the text encoder, then generate(promptEmbeddings:height:width:steps:). That is 31 GB of
        // weights, so what runs here is the same public path at a tiny geometry.
        NFKMLXRandom.seed(4)
        var configuration = NFKMLXQwenImageConfiguration.tiny
        configuration.inChannels = 4
        configuration.outChannels = 4
        let pipeline = NFKMLXQwenImagePipeline(
            transformer: NFKMLXQwenImage.makeNet(configuration),
            vae: NFKMLXQwenImageVAE.makeNet(.qwenImage21Tiny))

        let embeddings = MLXRandom.normal([8, configuration.contextInDimensions])
        let image = try pipeline.generate(promptEmbeddings: embeddings, height: 64, width: 64, steps: 2)
        eval(image)
        // The pipeline's latent grid is the request divided by the release's 16, and this tiny
        // autoencoder upsamples by 2 rather than the released 16, so 64 pixels in is 8 pixels out.
        XCTAssertEqual(image.shape, [8, 8, 4])
    }

    func testDiTTextToImagePipelines() throws {
        try requireMLXRuntime()
        // The released generators assemble from their diffusers release directories:
        // NFKMLXZImageGenerator.generator(directoryURL:residency:) and
        // NFKMLXSD3Generator.generator(directoryURL:residency:), then image(forPrompt:width:height:seed:).
        // SANA's pipeline chains its linear-attention DiT and the Deep-Compression Autoencoder. Each holds
        // gigabytes, so here the same pipelines run at tiny geometries from supplied caption embeddings.
        NFKMLXRandom.seed(12)
        var zImageAutoencoder = NFKMLXSDVAEConfiguration()
        zImageAutoencoder.latentChannels = 4
        zImageAutoencoder.blockChannels = [8, 16]
        zImageAutoencoder.layersPerBlock = 1
        zImageAutoencoder.normalizationGroups = 4
        zImageAutoencoder.useQuantConv = false
        zImageAutoencoder.scaleFactor = 0.3611
        zImageAutoencoder.shiftFactor = 0.1159
        let zImage = NFKMLXZImagePipeline(transformer: NFKMLXZImageTransformerNet(.tiny),
                                          vae: NFKMLXSDAutoencoder(configuration: zImageAutoencoder))
        let zImageResult = try zImage.generate(promptEmbeds: MLXRandom.normal([6, 24]), negativeEmbeds: nil,
                                               latentHeight: 4, latentWidth: 4, steps: 2, guidance: 1)
        eval(zImageResult)
        XCTAssertEqual(zImageResult.shape[3], 3, "Z-Image decodes to RGB")

        var sd3Autoencoder = NFKMLXSDVAEConfiguration()
        sd3Autoencoder.latentChannels = 4
        sd3Autoencoder.blockChannels = [8, 16]
        sd3Autoencoder.layersPerBlock = 1
        sd3Autoencoder.normalizationGroups = 4
        sd3Autoencoder.scaleFactor = 1.5305
        sd3Autoencoder.shiftFactor = 0.0609
        let sd3 = NFKMLXSD3Pipeline(transformer: NFKMLXSD3TransformerNet(.tiny),
                                    vae: NFKMLXSDAutoencoder(configuration: sd3Autoencoder))
        let sd3Result = try sd3.generate(promptEmbeds: MLXRandom.normal([7, 24]), pooled: MLXRandom.normal([20]),
                                         negativeEmbeds: nil, negativePooled: nil, latentHeight: 4, latentWidth: 4,
                                         steps: 2, guidance: 1)
        eval(sd3Result)
        XCTAssertEqual(sd3Result.shape[3], 3, "SD3 decodes to RGB")

        let sana = NFKMLXSANAPipeline(transformer: NFKMLXSANATransformerNet(.tiny),
                                      vae: NFKMLXDCAutoencoderNet(.tiny))
        let sanaResult = try sana.generate(promptEmbeds: MLXRandom.normal([6, 12]), negativeEmbeds: nil,
                                           latentHeight: 4, latentWidth: 4, steps: 2, guidance: 1)
        eval(sanaResult)
        XCTAssertEqual(sanaResult.shape[3], 3, "SANA decodes to RGB")
    }

    // MARK: Text → video and audio-video (DiT pipelines)

    func testTextToVideoPipelines() throws {
        try requireMLXRuntime()
        // The released generators assemble from their diffusers release directories:
        // NFKMLXLTXVideoGenerator.generator(directoryURL:residency:) and
        // NFKMLXWanVideoGenerator.generator(directoryURL:residency:), then video(forPrompt:frames:…).
        // Here the same pipelines run at tiny geometries from supplied caption embeddings.
        NFKMLXRandom.seed(13)
        let ltx = NFKMLXLTXPipeline(
            transformer: NFKMLXLTXTransformer.makeNet(NFKMLXLTXTransformerConfiguration(
                inChannels: 16, heads: 2, headDim: 8, layers: 2, crossAttentionDim: 16, captionChannels: 32)),
            vae: NFKMLXLTXVideoVAE.makeNet(NFKMLXLTXVAEConfiguration(
                latentChannels: 16, blockOutChannels: [8, 16, 16, 16], layersPerBlock: [1, 1, 1, 1, 1])))
        let ltxLatents = try ltx.denoise(text: MLXRandom.normal([1, 6, 32]), textMask: nil, negativeText: nil,
                                         negativeMask: nil, frames: 2, height: 2, width: 2, steps: 2)
        XCTAssertEqual(ltx.decode(ltxLatents, frames: 2, height: 2, width: 2).shape, [1, 9, 64, 64, 3],
                       "eight frames per latent frame after the first, 32 pixels per latent cell")

        let wan = NFKMLXWanPipeline(transformer: NFKMLXWanTransformerNet(.tiny), vae: NFKMLXWanVideoVAENet(.tiny))
        let wanClip = try wan.generate(textEmbeds: MLXRandom.normal([6, 10]), negativeEmbeds: nil,
                                       frames: 2, height: 4, width: 4, steps: 2, guidance: 1)
        eval(wanClip)
        XCTAssertEqual(wanClip.shape[4], 3, "a [B, T, H, W, 3] clip")

        // LTX-2 denoises a video latent and an audio latent together in one transformer, then decodes the
        // clip and vocodes its soundtrack. The released model assembles through
        // NFKMLXLTX2Generator.generator(directoryURL:residency:), then clip(forPrompt:frames:…); here tiny
        // random stages run the same pipeline from supplied text streams over a 2×2×3 video grid.
        var ltx2Configuration = NFKMLXLTX2Configuration.tiny
        ltx2Configuration.audioInChannels = 8
        ltx2Configuration.audioOutChannels = 8
        var ltx2VocoderConfiguration = NFKMLXLTX2VocoderConfiguration.tiny
        ltx2VocoderConfiguration.vocoder.inChannels = 32
        let ltx2 = NFKMLXLTX2Pipeline(
            transformer: NFKMLXLTX2TransformerNet(ltx2Configuration),
            videoDecoder: NFKMLXLTX2VideoDecoderNet(.tiny), videoStatistics: (MLXArray.zeros([8]), MLXArray.ones([8])),
            audioDecoder: NFKMLXLTX2AudioDecoderNet(.tiny), audioStatistics: (MLXArray.zeros([8]), MLXArray.ones([8])),
            vocoder: NFKMLXLTX2VocoderNet(ltx2VocoderConfiguration))
        let (ltx2Video, ltx2Audio) = try ltx2.denoise(
            video: MLXRandom.normal([1, 12, 8]), audio: MLXRandom.normal([1, 9, 8]),
            text: MLXRandom.normal([2, 8, 32]), audioText: MLXRandom.normal([2, 8, 16]),
            frames: 2, height: 2, width: 3, audioFrames: 9, frameRate: 24, steps: 2, perturbedBlocks: [1])
        XCTAssertEqual(ltx2.decodeVideo(ltx2Video, frames: 2, height: 2, width: 3).shape, [1, 9, 64, 96, 3])
        XCTAssertEqual(ltx2.decodeAudio(ltx2Audio).shape, [1, 990, 2], "a stereo soundtrack at three times the base rate")

        // Wan 2.2 Animate drives a reference character with a motion video in two passes: the reference
        // pass fills a key/value cache, and each generation pass attends over it. Here a tiny random
        // transformer runs both passes over 8×8 latents.
        let animate = NFKMLXWanAnimate.makeNet(.tiny)
        let cache = NFKMLXWanAnimate.makeCache(layerCount: 2)
        let textStates = MLXRandom.normal([7, 10])
        let imageEmbeddings = MLXRandom.normal([5, 1280])
        _ = try animate.extractReference(latent: MLXRandom.normal([4, 2, 8, 8]),
                                         condition: MLXRandom.normal([4, 2, 8, 8]), text: textStates,
                                         imageEmbeddings: imageEmbeddings, into: cache)
        XCTAssertTrue(cache.isPopulated, "the reference pass fills every layer of the cache")
        let animated = try animate.generate(latent: MLXRandom.normal([4, 3, 8, 8]),
                                            condition: MLXRandom.normal([4, 3, 8, 8]), text: textStates,
                                            imageEmbeddings: imageEmbeddings, timestep: MLXArray([Float(0.35)]),
                                            cache: cache, referenceGrid: (2, 4, 4), videoFrames: 2, videoArea: 16)
        eval(animated)
        XCTAssertEqual(animated.dim(0), 4, "the predicted sample keeps the latent channels")
    }

    // MARK: Reference image + driving video → video (Wan 2.2 Animate)

    func testCharacterAnimationPipeline() throws {
        try requireMLXRuntime()
        // The released pipeline assembles from its diffusers release directory through
        // NFKMLXWanAnimateGenerator.generator(directoryURL:residency:), then
        // video(referenceImage:drivingFrames:drivingFramesPerSecond:prompt:…) or inferenceBackend().
        // Here the segment loop runs a tiny transformer and autoencoder from supplied encoder features.
        NFKMLXRandom.seed(14)
        let vae = NFKMLXWanVideoVAENet(NFKMLXWanVAEConfiguration(
            baseDim: 8, decoderBaseDim: 8, zDim: 4, dimMult: [1, 1, 1, 1], numResBlocks: 1,
            temporalDownsample: [false, true, true], patchSize: 1, inChannels: 3, isResidual: false))
        let transformer = NFKMLXWanAnimateNet(NFKMLXWanAnimateConfiguration(
            inChannels: 12, outChannels: 4, dim: 32, heads: 2, layers: 2, ffnDim: 48, textDim: 10, textLength: 16))
        let pipeline = NFKMLXWanAnimatePipeline(transformer: transformer, vae: vae,
                                                latentsMean: MLXArray.zeros([4]), latentsStd: MLXArray.ones([4]))
        let segments = try NFKWanAnimateSegments(realFrames: 5, segmentLength: 5, carriedFrames: 1)
        let clip = try pipeline.animate(
            reference: MLXRandom.uniform(low: -1, high: 1, [32, 32, 3]),
            driving: MLXRandom.uniform(low: -1, high: 1, [5, 32, 32, 3]), segments: segments,
            prompt: MLXRandom.normal([6, 10]), negativePrompt: nil, referencePrompt: MLXRandom.normal([4, 10]),
            imageEmbeddings: MLXRandom.normal([5, 1280]), drivingImageEmbeddings: MLXRandom.normal([5, 1280]),
            steps: 2, guidance: 1, noise: { _, shape in MLXRandom.normal(shape) })
        XCTAssertEqual(clip.shape, [5, 32, 32, 3], "one frame per driving frame")
    }

    // MARK: A control video and subject images → video (Wan 2.2 VACE-Fun)

    func testVACEControlledVideoPipeline() throws {
        try requireMLXRuntime()
        // The released pipeline assembles from its original-layout directory through
        // NFKMLXWanFunGenerator.generator(directoryURL:residency:), then video(forPrompt:vace:…) or inferenceBackend().
        // Here the sampler runs a tiny VACE transformer over a tiny autoencoder from supplied text features.
        NFKMLXRandom.seed(17)
        let vae = NFKMLXWanVideoVAENet(NFKMLXWanVAEConfiguration(
            baseDim: 8, decoderBaseDim: 8, zDim: 4, dimMult: [1, 1, 1, 1], numResBlocks: 1,
            temporalDownsample: [false, true, true], patchSize: 1, inChannels: 3, isResidual: false))
        let transformer = NFKMLXWanTransformerNet(NFKMLXWanConfiguration(
            inChannels: 4, heads: 2, headDim: 24, layers: 2, ffnDim: 48, textDim: 10, outChannels: 4,
            formsSinusoidsInFloat64: true, vaceLayers: [0, 1], vaceInChannels: 2 * 4 + 64))
        let pipeline = NFKMLXWanFunPipeline(transformer: transformer, highNoiseTransformer: nil, vae: vae,
                                            latentsMean: MLXArray.zeros([4]), latentsStd: MLXArray.ones([4]),
                                            schedule: .wanVACEFun)
        let conditions = NFKMLXWanVACEConditions(controlVideo: MLXRandom.uniform(low: 0, high: 1, [5, 32, 32, 3]),
                                                 subjectImages: [MLXRandom.uniform(low: 0, high: 1, [32, 32, 3])])
        let (prepared, references) = try pipeline.prepareVACE(conditions, frames: 5, height: 32, width: 32)
        let latents = try pipeline.denoise(text: MLXRandom.normal([6, 10]), negative: nil, prepared: prepared,
                                           noise: pipeline.noise(frames: 5, height: 32, width: 32, seed: 0,
                                                                 leadingFrames: references),
                                           steps: 2, guidance: 1)
        XCTAssertEqual(pipeline.decode(latents[0..., references...]).shape, [5, 32, 32, 3],
                       "the subject image's frame drops before the decode")
    }

    // MARK: A reference image and speech → video (Wan 2.2 S2V)

    func testSpeechToVideoPipeline() throws {
        try requireMLXRuntime()
        // The released pipeline assembles from its original-layout directory through
        // NFKMLXWanS2VGenerator.generator(directoryURL:residency:), then video(forPrompt:referenceImage:audio:…) or
        // inferenceBackend(). Here the sampler runs a tiny S2V transformer over a tiny autoencoder from supplied text
        // features and audio buckets.
        NFKMLXRandom.seed(16)
        let vae = NFKMLXWanVideoVAENet(NFKMLXWanVAEConfiguration(
            baseDim: 8, decoderBaseDim: 8, zDim: 4, dimMult: [1, 1, 1, 1], numResBlocks: 1,
            temporalDownsample: [false, true, true], patchSize: 1, inChannels: 3, isResidual: false))
        let net = NFKMLXWanS2VNet(NFKMLXWanS2VConfiguration(
            base: NFKMLXWanConfiguration(inChannels: 4, heads: 2, headDim: 24, layers: 2, ffnDim: 48, textDim: 10,
                                         outChannels: 4, formsSinusoidsInFloat64: true),
            conditionChannels: 4, audioDim: 8, audioInjectLayers: [0, 1]))
        let pipeline = NFKMLXWanS2VPipeline(net: net, vae: vae, latentsMean: MLXArray.zeros([4]), latentsStd: MLXArray.ones([4]))
        let audio = NFKMLXWanS2VAudio(buckets: MLXRandom.normal([25, 8, 8]), segments: 1, framesPerSegment: 8)
        let clip = try pipeline.generate(text: MLXRandom.normal([512, 10]), negative: nil,
                                         reference: MLXRandom.uniform(low: 0, high: 1, [32, 32, 3]), audio: audio,
                                         noise: { _ in MLXRandom.normal([4, 2, 4, 4]) }, steps: 2, guidance: 1, shift: 3)
        XCTAssertEqual(clip.shape, [5, 32, 32, 3], "the first segment drops its first three frames")
    }

    // MARK: Music → dance video (Wan-Dancer)

    func testMusicToDanceTransformer() throws {
        try requireMLXRuntime()
        // The released generator assembles from its release directory through
        // NFKMLXWanDancerGenerator.generator(directoryURL:residency:), then video(prompt:…:reference:music:…) or
        // inferenceBackend(). Here a tiny Wan-Dancer transformer predicts one velocity for a 2-frame latent from supplied
        // text, CLIP features, a keyframe condition, and music features, at the global stage's reduced frame rate.
        NFKMLXRandom.seed(17)
        let net = NFKMLXWanDancerNet(NFKMLXWanDancerConfiguration(
            dim: 48, inChannels: 36, outChannels: 16, heads: 2, layers: 10, ffnDim: 96, textDim: 10, imageDim: 32,
            musicInjectLayers: [0, 9]))
        let inputs = NFKMLXWanDancerInputs(condition: MLXRandom.normal([20, 2, 4, 8]),
                                           keyframeFeatures: MLXRandom.normal([257, 32]),
                                           referenceFeatures: MLXRandom.normal([257, 32]),
                                           music: MLXRandom.normal([64, NFKMLXWanDancerMusic.featureCount]), fps: 7.5)
        let velocity = net(MLXRandom.normal([16, 2, 4, 8]), text: MLXRandom.normal([512, 10]), t: 500, inputs: inputs,
                           skipsBlock: true)
        XCTAssertEqual(velocity.shape, [16, 2, 4, 8])
    }

    // MARK: Diffusion forcing → long video (SkyReels V2)

    func testDiffusionForcingTransformer() throws {
        try requireMLXRuntime()
        // The released generator assembles from its release directory through
        // NFKMLXSkyReelsV2Generator.generator(directoryURL:residency:), then video(forPrompt:…) or inferenceBackend().
        // Here a tiny SkyReels V2 transformer predicts one velocity for a 4-frame latent whose frames read their own
        // timesteps, at a frame-rate class, under block-causal attention over 2-frame blocks.
        NFKMLXRandom.seed(19)
        let net = NFKMLXWanTransformerNet(NFKMLXWanConfiguration(
            inChannels: 16, heads: 2, headDim: 24, layers: 2, ffnDim: 96, textDim: 10, formsSinusoidsInFloat64: true,
            injectsSampleInfo: true))
        let velocity = net(MLXRandom.normal([16, 4, 4, 6]), text: MLXRandom.normal([512, 10]),
                           frameTimesteps: [0, 0, 750, 999], frameRateClass: 1, causalBlockFrames: 2)
        XCTAssertEqual(velocity.shape, [16, 4, 4, 6])
    }

    // MARK: Causal blocks through a key-value cache → video (Self-Forcing)

    func testCausalBlocksThroughAKeyValueCache() throws {
        try requireMLXRuntime()
        // The released generator assembles from its release directory through
        // NFKMLXSelfForcingGenerator.generator(directoryURL:residency:), then video(forPrompt:…) or inferenceBackend().
        // Here a tiny Wan transformer denoises one 3-frame block, then records the block at timestep 0 in its cache,
        // so the next block attends it.
        NFKMLXRandom.seed(23)
        let net = NFKMLXWanTransformerNet(NFKMLXWanConfiguration(
            inChannels: 16, heads: 2, headDim: 24, layers: 2, ffnDim: 96, textDim: 10, formsSinusoidsInFloat64: true))
        let text = MLXRandom.normal([512, 10])
        let cache = NFKMLXWanKeyValueCache()
        let block = MLXRandom.normal([16, 3, 4, 6])
        let velocity = net(block, text: text, timestep: 1000, cache: cache)
        cache.recordsContext = true
        _ = net(block - velocity, text: text, timestep: 0, cache: cache)
        cache.recordsContext = false
        XCTAssertEqual(cache.frames, 3)
        XCTAssertEqual(net(MLXRandom.normal([16, 3, 4, 6]), text: text, timestep: 1000, cache: cache).shape, [16, 3, 4, 6])
    }

    func testAClipBesideItsReferenceFrames() throws {
        try requireMLXRuntime()
        // The released generator assembles from its release directory through
        // NFKMLXSkyReelsV3ReferenceGenerator.generator(directoryURL:residency:), then video(forPrompt:references:…) or
        // inferenceBackend(). Here a tiny Wan transformer reads three latent frames of the clip followed by four
        // reference frames, and the clip's frames of its prediction are kept, as SkyReels V3 steps them.
        NFKMLXRandom.seed(31)
        let net = NFKMLXWanTransformerNet(NFKMLXWanConfiguration(
            inChannels: 16, heads: 2, headDim: 24, layers: 2, ffnDim: 96, textDim: 10))
        let clip = MLXRandom.normal([16, 3, 4, 6]), references = MLXRandom.normal([16, 4, 4, 6])
        let velocity = net(concatenated([clip, references], axis: 1), text: MLXRandom.normal([512, 10]), t: MLXArray(500))
        XCTAssertEqual(velocity[0..., 0 ..< 3].shape, [16, 3, 4, 6])
    }

    func testAShotBeforeItsEarlierShotsFrames() throws {
        try requireMLXRuntime()
        // The released generator assembles from its release directory through
        // NFKMLXSkyReelsV3ExtensionGenerator.generator(directoryURL:residency:), then video(forPrompt:extending:mode:…) or
        // inferenceBackend(). Here a tiny Wan transformer reads three latent frames of a new shot followed by two clean
        // frames of the earlier one at timestep 0, their rotary frames from 1024, and predicts the new shot's frames, as
        // SkyReels V3's shot transformer steps them.
        NFKMLXRandom.seed(37)
        let net = NFKMLXWanTransformerNet(NFKMLXWanConfiguration(
            inChannels: 16, heads: 2, headDim: 24, layers: 2, ffnDim: 96, textDim: 10, formsSinusoidsInFloat64: true,
            formsRotaryAnglesInFloat64: false))
        let shot = MLXRandom.normal([16, 3, 4, 6]), earlier = MLXRandom.normal([16, 2, 4, 6])
        let velocity = net(concatenated([shot, earlier], axis: 1), text: MLXRandom.normal([512, 10]),
                           frameTimesteps: [750, 750, 750, 0, 0], contextFrames: 2)
        XCTAssertEqual(velocity.shape, [16, 3, 4, 6])
    }

    func testAPortraitFrameListeningToItsSpeech() throws {
        try requireMLXRuntime()
        // The released generator assembles from its release directory through
        // NFKMLXSkyReelsV3AvatarGenerator.generator(directoryURL:residency:), then video(forPrompt:image:speech:…) or
        // inferenceBackend(). Here a tiny talking-avatar transformer reads two latent frames beside their condition, a
        // portrait's CLIP tokens, and the wav2vec2 windows of the five video frames they stand for.
        NFKMLXRandom.seed(41)
        let net = NFKMLXSkyReelsV3AvatarNet(NFKMLXSkyReelsV3AvatarConfiguration(
            dim: 48, heads: 2, layers: 2, ffnDim: 96, textDim: 10, imageDim: 16, audioBlocks: 2, audioChannels: 8,
            audioIntermediate: 16, audioOutput: 16, audioTokens: 4))
        let inputs = NFKMLXSkyReelsV3AvatarInputs(condition: MLXRandom.normal([20, 2, 4, 6]),
                                                  imageFeatures: MLXRandom.normal([257, 16]),
                                                  audio: MLXRandom.normal([5, 5, 2, 8]))
        let velocity = net(MLXRandom.normal([16, 2, 4, 6]), text: MLXRandom.normal([512, 10]), t: 750, inputs: inputs)
        XCTAssertEqual(velocity.shape, [16, 2, 4, 6])
    }

    func testABlockAfterItsCacheIsRebuilt() throws {
        try requireMLXRuntime()
        // The released generator assembles from its release directory through
        // NFKMLXKreaRealtimeGenerator.generator(directoryURL:residency:), then video(forPrompt:…), session(width:height:seed:),
        // or inferenceBackend(). Here a tiny Wan transformer rebuilds its cache from three context frames at timestep 0,
        // as Krea Realtime does before every block, then denoises the next block over it.
        NFKMLXRandom.seed(29)
        let net = NFKMLXWanTransformerNet(NFKMLXWanConfiguration(
            inChannels: 16, heads: 2, headDim: 24, layers: 2, ffnDim: 96, textDim: 10, formsSinusoidsInFloat64: true))
        let text = MLXRandom.normal([512, 10])
        let cache = NFKMLXWanKeyValueCache()
        cache.recordsContext = true
        _ = net(MLXRandom.normal([16, 3, 4, 6]), text: text, timestep: 0, cache: cache, causalBlockFrames: 3)
        cache.recordsContext = false
        XCTAssertEqual(cache.frames, 3)
        XCTAssertEqual(net(MLXRandom.normal([16, 3, 4, 6]), text: text, timestep: 1000, cache: cache).shape, [16, 3, 4, 6])
        cache.reset()
        XCTAssertEqual(cache.frames, 0, "the next block's context replaces it")
    }

    // MARK: Control video, start and end images, or a camera → video (Wan 2.2 Fun)

    func testControlledVideoPipeline() throws {
        try requireMLXRuntime()
        // The released pipelines assemble from their original-layout directories through
        // NFKMLXWanFunGenerator.generator(directoryURL:residency:), then video(forPrompt:conditions:…) or
        // inferenceBackend(). Here the sampler runs a tiny Control transformer, with a reference image, over a tiny
        // autoencoder from supplied text features.
        NFKMLXRandom.seed(15)
        let vae = NFKMLXWanVideoVAENet(NFKMLXWanVAEConfiguration(
            baseDim: 8, decoderBaseDim: 8, zDim: 4, dimMult: [1, 1, 1, 1], numResBlocks: 1,
            temporalDownsample: [false, true, true], patchSize: 1, inChannels: 3, isResidual: false))
        let transformer = NFKMLXWanTransformerNet(NFKMLXWanConfiguration(
            inChannels: 3 * 4 + 4, heads: 2, headDim: 24, layers: 2, ffnDim: 48, textDim: 10, outChannels: 4,
            referenceChannels: 4, formsSinusoidsInFloat64: true))
        let pipeline = NFKMLXWanFunPipeline(transformer: transformer, highNoiseTransformer: nil, vae: vae,
                                            latentsMean: MLXArray.zeros([4]), latentsStd: MLXArray.ones([4]))
        let conditions = NFKMLXWanFunConditions(controlVideo: MLXRandom.uniform(low: 0, high: 1, [5, 32, 32, 3]),
                                                referenceImage: MLXRandom.uniform(low: 0, high: 1, [32, 32, 3]))
        let prepared = try pipeline.prepare(conditions, frames: 5, height: 32, width: 32)
        let latents = try pipeline.denoise(text: MLXRandom.normal([6, 10]), negative: nil, prepared: prepared,
                                           noise: pipeline.noise(frames: 5, height: 32, width: 32, seed: 0),
                                           steps: 2, guidance: 1)
        XCTAssertEqual(pipeline.decode(latents).shape, [5, 32, 32, 3], "one frame per conditioned frame")
    }

    // MARK: Inpainting & latent diffusion (built by factory)

    func testInpaintingAndDiffusionModels() throws {
        try requireMLXRuntime()
        let lama = try NFKMLXLaMa.backend(weightsURL: nil)                 // plate + mask → inpainted
        let sdInpaint = try NFKMLXStableDiffusionInpaint.backend(weightsURL: nil)
        let marigold = try NFKMLXMarigold.backend(weightsURL: nil)
        let sdUpscaler = try NFKMLXSDUpscaler.backend(weightsURL: nil)
        for backend in [lama, sdInpaint, marigold, sdUpscaler] {
            XCTAssertTrue(backend.isReady)
        }
    }

    // MARK: LCM few-step sampling & ControlNet conditioning (no SD reimplementation)

    func testLCMSchedulerAndControlNet() throws {
        try requireMLXRuntime()
        // LCM is a drop-in scheduler for the diffusion backend — few steps, no model reimplementation.
        // A real integration supplies its own encode/denoise/decode (or a dynamically linked SD engine).
        let fastDiffusion = NFKMLXDiffusionBackend(
            identifier: "my-lcm",
            configuration: NFKDiffusionConfiguration(steps: 4),
            scheduler: NFKLCMScheduler(predictionType: .epsilon),
            encode: { _, _, _ in NFKDiffusionContext(width: 64, height: 64) },
            denoise: { latent, _, _, _ in latent },
            decode: { clip($0, min: 0, max: 1) })
        XCTAssertTrue(fastDiffusion.isReady)

        // ControlNet conditioning flows through conditioning["control"]; the reference shows the wiring.
        NFKMLXReferenceModels.registerControlNet()
        let controlNet = try NFKMLXModelRegistry.backend(named: "diffusion-controlnet", weightsURL: nil)
        let result = try controlNet.runInference(for: NFKInferenceRequest(inputs: [NFKInputControl: Self.solid(32)]))
        XCTAssertNotNil(result.output(forKey: NFKOutputImage), "generation guided by the control map")

        // The released SD3 and FLUX.1 ControlNets steer their base transformers through residuals. Each
        // loads from its release with loadWeights(into:from:) beside the base model's stages; here tiny
        // random stages generate from an 8-pixel control image.
        var sd3Autoencoder = NFKMLXSDVAEConfiguration()
        sd3Autoencoder.latentChannels = 4
        sd3Autoencoder.blockChannels = [8, 16]
        sd3Autoencoder.layersPerBlock = 1
        sd3Autoencoder.normalizationGroups = 4
        sd3Autoencoder.scaleFactor = 1.5305
        sd3Autoencoder.shiftFactor = 0.0609
        let sd3ControlNet = NFKMLXSD3ControlNetPipeline(
            transformer: NFKMLXSD3TransformerNet(.tiny), controlnet: NFKMLXSD3ControlNetNet(.tiny),
            vae: NFKMLXSDAutoencoder(configuration: sd3Autoencoder))
        let sd3Steered = try sd3ControlNet.generate(
            promptEmbeds: MLXRandom.normal([7, 24]), pooled: MLXRandom.normal([20]), negativeEmbeds: nil,
            negativePooled: nil, controlImage: MLXRandom.normal([1, 8, 8, 3]), controlnetScale: 0.8,
            latentHeight: 4, latentWidth: 4, steps: 2, guidance: 1)
        eval(sd3Steered)
        XCTAssertEqual(sd3Steered.shape[3], 3, "the SD3 ControlNet pipeline decodes to RGB")

        var fluxAutoencoder = NFKMLXSDVAEConfiguration()
        fluxAutoencoder.latentChannels = 2
        fluxAutoencoder.blockChannels = [8, 16]
        fluxAutoencoder.layersPerBlock = 1
        fluxAutoencoder.normalizationGroups = 4
        fluxAutoencoder.useQuantConv = false
        fluxAutoencoder.scaleFactor = 0.3611
        fluxAutoencoder.shiftFactor = 0.1159
        let fluxControlNet = NFKMLXFluxControlNetPipeline(
            transformer: NFKMLXFluxTransformerNet(.tiny), controlnet: NFKMLXFluxControlNetNet(.tiny),
            vae: NFKMLXSDAutoencoder(configuration: fluxAutoencoder))
        let fluxSteered = try fluxControlNet.generate(
            promptEmbeds: MLXRandom.normal([5, 24]), pooled: MLXRandom.normal([10]),
            controlImage: MLXRandom.normal([1, 8, 8, 3]), controlnetScale: 0.7, latentHeight: 4,
            latentWidth: 4, steps: 2, guidance: 3.5)
        eval(fluxSteered)
        XCTAssertEqual(fluxSteered.shape[3], 3, "the FLUX ControlNet pipeline decodes to RGB")

        // IP-Adapter conditions on a reference image's CLIP embedding. A released adapter attaches to an
        // SD 1.5 UNet through NFKMLXTextToImage.imageAdapterBackend(configuration:directoryURL:adapterURL:);
        // here the image projection turns an embedding into the tokens every cross-attention reads.
        let adapter = NFKMLXIPAdapter(imageProjection: NFKMLXIPAdapterImageProjection(
            imageEmbedDim: 16, crossAttentionDim: 12, numTokens: 4))
        let imagePrompt = adapter.conditioning(imageEmbedding: MLXRandom.normal([1, 16]), scale: 0.7)
        XCTAssertEqual(imagePrompt.tokens.shape, [1, 4, 12], "four image tokens at the cross-attention width")
    }

    // MARK: Promptable segmentation (SAM)

    func testSegmentAnything() throws {
        try requireMLXRuntime()
        let sam = try NFKMLXSAM.backend(weightsURL: nil)
        XCTAssertEqual(sam.backendIdentifier, "sam")                      // plate + point under NFKSAMPointKey → mask
        // The released encoders are `.vitB`, `.vitL`, and `.vitH` (`NFKMLXSAMVariant`); a checkpoint
        // fits only its own size, and each is built the same way with its weights URL.

        // SAM 3 segments every instance a text prompt names. The released image path is
        // NFKMLXSAM3.makeImageModel(fromHuggingFace:) then NFKMLXSAM3.loadWeights(into:from:). Here tiny
        // random encoders and detector run one 56-pixel plate and a four-token prompt.
        var visionGeometry = NFKMLXSAM3Configuration.tiny
        visionGeometry.fpnHiddenSize = 32
        var textGeometry = NFKMLXSAM3TextConfiguration.tiny
        textGeometry.promptSize = 32
        let sam3 = NFKMLXSAM3ImageModel(
            vision: NFKMLXSAM3VisionNet(visionGeometry), text: NFKMLXSAM3TextNet(textGeometry),
            detector: NFKMLXSAM3DetectorNet(NFKMLXSAM3DetectorConfiguration(
                hiddenSize: 32, intermediateSize: 48, heads: 2, encoderLayers: 1, decoderLayers: 2, queryCount: 8)))
        let found = sam3.detect(image: MLXRandom.normal([1, 56, 56, 3]),
                                tokens: MLXArray([Int32(1), 7, 9, 2]).reshaped([1, 4]))
        eval(found.boxes, found.logits)
        XCTAssertEqual(found.boxes.shape, [1, 8, 4], "one (x1, y1, x2, y2) box per query")
        XCTAssertEqual(found.logits.shape, [1, 8], "one score per query")
    }

    // MARK: Video (clip → clip)

    // The video modality: a backend that reads an NFKVideoAsset and returns one. The transform sees
    // the whole frame sequence, because interpolation returns more frames than it took and BasicVSR
    // propagates state through time — neither is a per-frame map.
    func testVideoClipBackends() throws {
        try requireMLXRuntime()

        // Frame interpolation: n frames become 2n - 1, written at twice the source rate so the clip
        // plays smoother rather than slower.
        let interpolator = try NFKMLXRIFE.clipBackend(weightsURL: nil)
        XCTAssertEqual(interpolator.backendIdentifier, "rife-clip")
        let timestepInterpolator = try NFKMLXRIFEv4.clipBackend(weightsURL: nil)
        XCTAssertEqual(timestepInterpolator.backendIdentifier, "rife-v4-clip")

        // Video super-resolution: ×4, same rate, propagation both directions through the clip.
        let upscaler = try NFKMLXVideoSR.clipBackend(weightsURL: nil)
        XCTAssertEqual(upscaler.backendIdentifier, "video-super-resolution-clip")

        // Bring your own: any [MLXArray] -> [MLXArray] over frames in 0...1.
        let custom = NFKMLXVideoBackend(identifier: "half-speed") { frames in
            frames.flatMap { [$0, $0] }
        }
        XCTAssertTrue(custom.isReady)
    }

    // MARK: Faces in a photograph (detect → align → restore → composite)

    func testFaceRestorationOnAPhotograph() throws {
        try requireMLXRuntime()
        // The model restores an ALIGNED 512×512 crop; this backend finds the faces itself. The
        // detector defaults to RetinaFace, the one the reference pipeline runs, so the crop matches
        // the reference's. Pass NFKMLXVisionFaceDetector() instead for a download-free path.
        let photo = try NFKMLXCodeFormer.photoBackend(fidelity: 0.5, weightsURL: nil,
                                                      detectorWeightsURL: nil)
        XCTAssertEqual(photo.backendIdentifier, "codeformer-photo")

        // The alignment is a similarity transform onto the reference's five-point template, so it
        // never shears the face.
        let template = NFKMLXFaceAlignment.template512
        let transform = try XCTUnwrap(NFKMLXFaceAlignment.similarityTransform(from: template, to: template))
        XCTAssertEqual(transform.a, 1, accuracy: 1e-9)
        XCTAssertEqual(transform.b, 0, accuracy: 1e-9)

        // RetinaFace on its own: faces as NFKDetection boxes under NFKOutputDetections, normalized with
        // a top-left origin. NFKMLXRetinaFace.detector(weightsURL:) also returns the five landmarks.
        let retinaFace = try NFKMLXRetinaFace.backend(weightsURL: nil)
        XCTAssertEqual(retinaFace.backendIdentifier, "retinaface-mobile025")
        let faces = try retinaFace.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(64)]))
        XCTAssertNotNil(faces.detections, "detections (possibly empty)")
    }

    // MARK: Audio (audio → text / stems / speakers / clean / segments / tags)

    func testAudioModels() throws {
        try requireMLXRuntime()
        let wave = NFKMLXWaveFile.data(samples: Self.tone(16000), sampleRate: 16000)

        let whisper = try NFKMLXWhisper.backend(weightsURL: nil)
        XCTAssertEqual(whisper.backendIdentifier, "whisper-tiny")
        // Every released size is a variant — tiny, base, small, medium, large (v1/v2), large-v3, and
        // large-v3-turbo, whose decoder is four layers deep.
        let whisperBase = try NFKMLXWhisper.backend(variant: .base, weightsURL: nil)
        XCTAssertTrue(whisperBase.isReady)

        // Asking for timestamps gives the spans as well as the words, as NFKAudioSegments beside the
        // transcript. It is a different decode, so it is asked for rather than always produced.
        let timedWhisper = try NFKMLXWhisper.backend(weightsURL: nil, tokenizer: nil, timestamps: true)
        let timed = try timedWhisper.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave]))
        XCTAssertNotNil(timed.segments)
        XCTAssertNotNil(timed.text)

        // Conv-TasNet separates a mixture into one NFKAudioAsset per speaker.
        let tasnet = try NFKMLXConvTasNet.backend(weightsURL: nil)
        let separated = try tasnet.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave]))
        XCTAssertNotNil(separated.output(forKey: "speaker-1"))

        // Denoiser cleans a noisy clip; VAD marks speech spans; the tagger names sounds.
        let denoiser = try NFKMLXDenoiser.backend(weightsURL: nil)
        XCTAssertNotNil(try denoiser.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).output(forKey: NFKOutputAudio))

        // MP-SENet: a time-frequency transformer that denoises magnitude and phase in parallel.
        let mpsenet = try NFKMLXMPSENetFactory.backend(weightsURL: nil)
        XCTAssertNotNil(try mpsenet.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).output(forKey: NFKOutputAudio))

        // GTCRN: an ultra-light grouped TCRN for real-time speech enhancement.
        let gtcrn = try NFKMLXGTCRNFactory.backend(weightsURL: nil)
        XCTAssertNotNil(try gtcrn.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).output(forKey: NFKOutputAudio))

        // MetricGAN+: a two-layer BLSTM magnitude mask over log1p(|X|) frames, the family's smallest.
        let metricgan = try NFKMLXMetricGANPlus.backend(weightsURL: nil)
        XCTAssertNotNil(try metricgan.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).output(forKey: NFKOutputAudio))

        // CMGAN: a dense encoder, four two-stage conformer blocks, and mask + complex decoders over a
        // power-compressed spectrogram.
        let cmgan = try NFKMLXCMGAN.backend(weightsURL: nil)
        XCTAssertNotNil(try cmgan.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).output(forKey: NFKOutputAudio))

        // FRCRN: two complex UNets with frequency-recurrent FSMN memories over a conv-STFT.
        let frcrn = try NFKMLXFRCRN.backend(weightsURL: nil)
        XCTAssertNotNil(try frcrn.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).output(forKey: NFKOutputAudio))

        // MossFormer2 SR: a mel-to-mel MossFormer2 backbone and a Snake HiFi-GAN generator, the input's
        // own band kept and the generated band above it added.
        let superResolution = try NFKMLXMossFormer2SRFactory.backend(directoryURL: nil)
        XCTAssertNotNil(try superResolution.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).output(forKey: NFKOutputAudio))

        // NU-Wave 2: diffusion bandwidth extension (short-time Fourier convolutions, an 8-step logSNR DDIM).
        let nuwave = try NFKMLXNUWave2.backend(weightsURL: nil)
        XCTAssertNotNil(try nuwave.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).output(forKey: NFKOutputAudio))

        // Apollo: music codec-artifact restoration (an 80-band split, band Roformer + time convolution layers).
        let apollo = try NFKMLXApollo.backend(weightsURL: nil)
        XCTAssertNotNil(try apollo.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).output(forKey: NFKOutputAudio))

        // SGMSE+: score-based generative dereverberation, a reverse-SDE sampler over an NCSN++ score net.
        // The released net is large and the sampler multi-step; this exercises the pipeline with a small,
        // few-step configuration and a short clip (random weights — not the quality).
        let shortClip = NFKMLXWaveFile.data(samples: Self.tone(4000), sampleRate: 16000)
        let sgmse = try NFKMLXSGMSE.backend(weightsURL: nil, seed: 0,
                                            config: NFKMLXSGMSEConfiguration(reverseSteps: 2, baseChannels: 8))
        XCTAssertNotNil(try sgmse.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: shortClip])).output(forKey: NFKOutputAudio))

        // StoRM: a few-step follow-on on SGMSE+ — a discriminative predictor then a conditioned score net
        // regenerates from the estimate. Same reduced config for the smoke test.
        let stormBase = NFKMLXSGMSEConfiguration(reverseSteps: 2, baseChannels: 8)
        let storm = try NFKMLXStoRM.backend(weightsURL: nil, seed: 0,
                                            config: NFKMLXStoRMConfiguration(base: stormBase, condition: .both))
        XCTAssertNotNil(try storm.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: shortClip])).output(forKey: NFKOutputAudio))

        // MossFormer2 SE: full-band 48 kHz enhancement — a Kaldi-fbank mask over the MossFormer2 backbone.
        let mossformer2 = try NFKMLXMossFormer2Factory.backend(weightsURL: nil)
        XCTAssertNotNil(try mossformer2.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).output(forKey: NFKOutputAudio))

        // DeepFilterNet3: a ~2.3M-parameter real-time 48 kHz denoiser — an ERB mask plus a deep filter on
        // the lowest bins, over a libdf-reproduced STFT/ERB/norm front end.
        let deepfilternet = try NFKMLXDeepFilterNetFactory.backend(weightsURL: nil)
        XCTAssertNotNil(try deepfilternet.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).output(forKey: NFKOutputAudio))

        // VoiceRestore: a flow-matching universal restorer (an E2-TTS transformer with a gateloop mixing
        // layer + a BigVGAN vocoder). Random weights, 2 CFM steps, guidance off — the fast gallery path.
        let voiceRestore = NFKMLXVoiceRestoreBackend(net: NFKMLXVoiceRestoreFactory.makeNet(),
                                                     vocoder: NFKMLXBigVGAN(.init()),
                                                     identifier: "voicerestore", steps: 2, cfgStrength: 0)
        XCTAssertNotNil(try voiceRestore.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).output(forKey: NFKOutputAudio))

        // Resemble Enhance: a five-network general restorer (STFT-mask denoiser + IRMAE/CFM latent flow
        // matching + a UnivNet LVC vocoder). Random weights, denoiser off and 2 CFM steps for the fast path.
        let resemble = NFKMLXResembleEnhanceBackend(net: NFKMLXResembleEnhanceFactory.makeNet(),
                                                    identifier: "resemble-enhance", lambd: 0, tau: 0.5, nfe: 2)
        XCTAssertNotNil(try resemble.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).output(forKey: NFKOutputAudio))

        let vad = try NFKMLXVAD.backend(weightsURL: nil)
        XCTAssertNotNil(try vad.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).segments)

        // Silero VAD v6: a streaming STFT + conv + LSTM model, one speech probability per 512-sample chunk.
        let silero = try NFKMLXSileroVAD.backend(weightsURL: nil)
        XCTAssertNotNil(try silero.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).segments)

        // DAC: a neural audio codec. The backend reconstructs audio → codes → audio; NFKMLXDAC.encode
        // returns the codebook tokens themselves, which is what a codec-token speech-LLM generates.
        let dac = try NFKMLXDAC.backend(weightsURL: nil)
        XCTAssertNotNil(try dac.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).output(forKey: NFKOutputAudio))

        // SNAC: a multi-scale codec — its codebooks emit token streams at different temporal rates.
        let snac = try NFKMLXSNAC.backend(weightsURL: nil)
        XCTAssertNotNil(try snac.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).output(forKey: NFKOutputAudio))
        // The music codecs (32 kHz, 44.1 kHz) add a fourth codebook and windowed attention at the bottleneck.
        let snacMusic = try NFKMLXSNAC.backend(variant: .music32kHz, weightsURL: nil)
        XCTAssertEqual(snacMusic.backendIdentifier, "snac-32khz")

        // BigVGAN v2: an anti-aliased SnakeBeta vocoder, shipped standalone. The backend runs
        // copy-synthesis (audio → the released mel front end → generator → waveform).
        let bigvgan = try NFKMLXBigVGANFactory.backend(weightsURL: nil)
        XCTAssertNotNil(try bigvgan.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).output(forKey: NFKOutputAudio))

        // Mimi: a transformer-in-codec neural audio codec. The backend reconstructs audio → codes → audio;
        // NFKMLXMimi.encode returns the per-codebook token streams (semantic + acoustic).
        let mimi = try NFKMLXMimi.backend(weightsURL: nil)
        XCTAssertNotNil(try mimi.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).output(forKey: NFKOutputAudio))

        // Basic Pitch: a recording becomes notes. The result is an NFKMIDISequence under NFKOutputMIDI,
        // which writes a Standard MIDI File.
        let basicPitch = try NFKMLXBasicPitch.backend(weightsURL: nil)
        let transcription = try basicPitch.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave]))
        let midi = try XCTUnwrap(transcription.midi)
        XCTAssertGreaterThan(midi.standardMIDIFileData().count, 22)

        // hFT-Transformer: piano transcription, attending across frequency and then across time.
        // Four heads at two levels; the time level is the answer.
        let hft = try NFKMLXHFTTransformer.backend(weightsURL: nil)
        let piano = try hft.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave]))
        XCTAssertNotNil(piano.midi)

        // MuScriptor: a mixture becomes one MIDI track per instrument. The released weights are CC
        // BY-NC 4.0 behind a gated repository, and the smallest is 103M parameters, so the gallery
        // builds the module at a small configuration rather than allocating a release-sized model
        // with random weights; the factory and the decode path are the same either way.
        let muScriptorNet = NFKMLXMuScriptor.makeNet(
            NFKMLXMuScriptorConfiguration(dimension: 64, heads: 4, layers: 2, card: 1395))
        let muScriptorTokens = muScriptorNet.generate(chunk: Self.tone(16000))
        XCTAssertTrue(muScriptorTokens.allSatisfy { $0 >= 0 && $0 < 1393 },
                      "the decode stays inside the tokenizer's vocabulary")

        // All-In-One: a track's structure. It reads the four HT Demucs stems (bass, drums, other,
        // vocals), and returns labeled sections, beats with their position in the bar, and the tempo.
        let allInOne = try NFKMLXAllInOne.backend(weightsURL: nil)
        let stems = [Data](repeating: wave, count: 4)
        let structure = try allInOne.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: stems]))
        XCTAssertNotNil(structure.segments)

        let tagger = try NFKMLXAudioTagger.backend(weightsURL: nil, labels: nil)
        XCTAssertNotNil(try tagger.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave])).classifications)

        let demucs = try NFKMLXDemucs.backend(weightsURL: nil)
        XCTAssertEqual(demucs.backendIdentifier, "demucs")

        // Demucs v4: parallel spectrogram and waveform branches joined by a cross-transformer.
        let htdemucs = try NFKMLXHTDemucs.backend(weightsURL: nil)
        XCTAssertEqual(htdemucs.backendIdentifier, "htdemucs")
        // The six-stem release adds guitar and piano; the fine-tuned release is four checkpoints
        // combined by `backendWithFineTunedWeightsURLs:`.
        let sixStem = try NFKMLXHTDemucs.backend(variant: .sixStem, weightsURL: nil)
        XCTAssertEqual(sixStem.backendIdentifier, "htdemucs-6s")

        // Full text-to-speech chain: phonemizer → acoustic (FastSpeech2-style) → vocoder (HiFi-GAN).
        let tts = NFKMLXTTS(phonemizer: NFKMLXNeuralG2P(), symbols: (0 ..< 40).map { "p\($0)" })
        let speech = tts.makeSpeechBackend()                     // reads NFKInputPrompt, writes a WAV NFKAudioAsset
        XCTAssertEqual(speech.backendIdentifier, "tts")

        // NFKMLXVoice is the trained FastSpeech2 conformer and its paired HiFi-GAN, which
        // NFKMLXVoice.voice(acousticURL:vocoderURL:vocabularyURL:) loads from the two releases. Here the
        // released geometry at random weights speaks four phonemes through the same speech backend.
        let fastSpeech2Voice = NFKMLXVoice(acoustic: NFKMLXFastSpeech2.makeNet(),
                                vocoder: NFKMLXHiFiGANNet(NFKMLXHiFiGANConfiguration()),
                                vocabulary: ["<unk>": 1, "HH": 10, "AH0": 11, "L": 12, "OW1": 13])
        let voiced = try fastSpeech2Voice.makeSpeechBackend { _ in ["HH", "AH0", "L", "OW1"] }
            .runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "Hello."]))
        XCTAssertNotNil(voiced.output(forKey: NFKOutputAudio) as? NFKAudioAsset, "a 22.05 kHz WAV")

        // Parakeet-TDT (NeMo FastConformer + token-and-duration transducer): a second ASR beside Whisper.
        // Random weights at a shrunk geometry run the whole path — mel front end, dw-striding subsampler,
        // rel-pos conformer, LSTM prediction net, joint, greedy TDT decode — on the same clip.
        let parakeet = NFKMLXParakeet.backend(configuration: .tiny)
        let recognized = try parakeet.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave]))
        XCTAssertNotNil(recognized.output(forKey: NFKOutputText), "a transcript (token ids without a vocabulary)")

        // Nemotron ASR Streaming (cache-aware FastConformer + RNN-T): the live recognizer. Random weights at
        // a shrunk geometry run the clip forward under the chunked mask and the live stream over units.
        let streaming = NFKMLXNemotronASR.backend(configuration: .tiny)
        let transcribed = try streaming.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave],
            parameters: [NFKMLXGenerationParameterKey.lookaheadFrames: 1]))
        XCTAssertNotNil(transcribed.output(forKey: NFKOutputText))
        let captions = try XCTUnwrap(NFKInferenceOpenLiveStream(streaming, [NFKMLXGenerationParameterKey.lookaheadFrames: 1], nil))
        let buffer = NFKMLXLiveAudio.buffer([Float](repeating: 0.01, count: 3200), sampleRate: 16000)
        XCTAssertNotNil(try captions.result(for: NFKInferenceRequest(inputs: [NFKInputAudio: buffer])).output(forKey: NFKOutputText))

        // Canary-1B-v2 (NeMo FastConformer encoder + attention encoder-decoder): a multitask
        // ASR/translation speech model. Random weights at a shrunk geometry run the whole path — the
        // biased FastConformer encoder (reused from Parakeet) and the Transformer decoder's greedy
        // generation from a task prompt.
        let canary = NFKMLXCanaryNet(.tiny)
        let canaryTokens = canary.recognize(Self.tone(16000), prompt: [4, 5])
        XCTAssertLessThanOrEqual(canaryTokens.count, canary.configuration.maxDecodeTokens,
                                 "greedy decode over the encoder frames")

        // The released speech encoders load from their directories: NFKMLXWav2Vec2.backend(directoryURL:)
        // (Wav2Vec2 and HuBERT, a CTC transcript when the release carries a character head) and
        // NFKMLXWav2Vec2Bert.backend(directoryURL:) (W2V-BERT 2.0, a Conformer over stacked filterbanks).
        // Here tiny random encoders read the clip to one feature per frame.
        var wav2vec2Geometry = NFKMLXWav2Vec2Configuration()
        wav2vec2Geometry.hiddenSize = 32
        wav2vec2Geometry.numHiddenLayers = 1
        wav2vec2Geometry.numAttentionHeads = 4
        wav2vec2Geometry.intermediateSize = 64
        wav2vec2Geometry.convDimensions = [16, 16]
        wav2vec2Geometry.convKernels = [10, 3]
        wav2vec2Geometry.convStrides = [5, 2]
        wav2vec2Geometry.positionalConvKernel = 8
        wav2vec2Geometry.positionalConvGroups = 4
        let wav2vec2 = NFKMLXWav2Vec2Net(wav2vec2Geometry)
        let wav2vec2Hidden = wav2vec2(NFKMLXWav2Vec2Processor.inputValues(Array(Self.tone(16000).prefix(4000)),
                                                                          normalize: true))
        XCTAssertEqual(wav2vec2Hidden.shape, [1, wav2vec2Geometry.frameCount(samples: 4000), 32],
                       "one feature per convolution frame")

        var w2vBertGeometry = NFKMLXWav2Vec2BertConfiguration()
        w2vBertGeometry.hiddenSize = 32
        w2vBertGeometry.outputHiddenSize = 32
        w2vBertGeometry.numHiddenLayers = 1
        w2vBertGeometry.numAttentionHeads = 2
        w2vBertGeometry.intermediateSize = 64
        let w2vBert = NFKMLXWav2Vec2BertNet(w2vBertGeometry)
        let (filterbanks, frameMask) = NFKMLXWav2Vec2BertProcessor.inputFeatures(Array(Self.tone(16000).prefix(8000)))
        let w2vBertHidden = w2vBert(filterbanks, mask: frameMask)
        XCTAssertEqual(w2vBertHidden.shape, [1, filterbanks.dim(1), 32], "one feature per stacked filterbank pair")

        // The released speech language models load from their directories:
        // NFKMLXGraniteSpeech.graniteSpeechBackend(directoryURL:) (a Conformer, a BLIP-2 Q-former, and a
        // Granite decoder with its audio LoRA) and NFKMLXVoxtral.voxtralBackend(directoryURL:) (a Whisper
        // encoder, a projector, and a Llama decoder); each also downloads through its repo factory and
        // registers with register(). Here shrunk random geometries fuse a clip's features into the
        // decoder at the audio-token positions, as the transcription prompt does.
        let graniteText = NFKMLXGraniteTextConfiguration(
            hiddenSize: 32, layerCount: 2, headCount: 4, keyValueHeadCount: 2, headDimensions: 8,
            intermediateSize: 64, vocabularySize: 40, ropeTheta: 1_000_000, rmsEpsilon: 1e-5,
            embeddingMultiplier: 2.0, residualMultiplier: 0.5, attentionMultiplier: 0.25,
            logitsScaling: 3.0, tiesWordEmbeddings: false)
        let graniteSpeech = NFKMLXGraniteSpeechNet(
            encoder: NFKMLXGraniteSpeechEncoderConfiguration(
                inputDim: 16, hiddenDim: 32, outputDim: 24, layerCount: 2, headCount: 2, headDimensions: 16,
                feedForwardMultiplier: 2, convolutionExpansionFactor: 2, convolutionKernel: 5,
                contextSize: 8, maxPositionEmbeddings: 16),
            projector: NFKMLXGraniteSpeechProjectorConfiguration(
                hiddenSize: 32, layerCount: 1, headCount: 2, intermediateSize: 64, encoderHiddenSize: 32,
                layerNormEpsilon: 1e-12, windowSize: 4, downsampleRate: 2),
            text: graniteText, audioTokenId: 39)
        graniteSpeech.train(false)
        let graniteFeatures = MLXRandom.normal([1, 12, 16])
        let graniteAudio = graniteSpeech.audioEmbeddings(graniteFeatures)
        let graniteSlots = graniteAudio.size / graniteText.hiddenSize
        let graniteTokens = MLXArray([Int32(1)] + Array(repeating: Int32(39), count: graniteSlots) + [Int32(2)])
            .reshaped([1, -1])
        XCTAssertEqual(graniteSpeech.logits(tokens: graniteTokens, audioEmbeddings: graniteAudio).shape,
                       [1, graniteSlots + 2, 40], "fused logits over the prompt")

        let voxtralText = NFKMLXGraniteTextConfiguration(
            hiddenSize: 64, layerCount: 2, headCount: 4, keyValueHeadCount: 2, headDimensions: 16,
            intermediateSize: 128, vocabularySize: 40, ropeTheta: 10_000, rmsEpsilon: 1e-5,
            embeddingMultiplier: 1, residualMultiplier: 1, attentionMultiplier: 1.0 / Float(16).squareRoot(),
            logitsScaling: 1, tiesWordEmbeddings: false)
        let voxtral = NFKMLXVoxtral.makeNet(NFKMLXVoxtralConfiguration(
            audioMels: 32, audioState: 64, audioHeads: 4, audioLayers: 2, projectorInputSize: 256,
            audioTokenId: 39, text: voxtralText))
        let voxtralMel = MLXRandom.normal([1, 48, 32])
        let voxtralAudio = voxtral.audioEmbeddings(voxtralMel)
        let voxtralSlots = voxtralAudio.dim(0)
        let voxtralTokens = MLXArray([Int32(1)] + Array(repeating: Int32(39), count: voxtralSlots) + [Int32(2)])
            .reshaped([1, -1])
        XCTAssertEqual(voxtral.logits(tokens: voxtralTokens, audioEmbeddings: voxtralAudio).shape,
                       [1, voxtralSlots + 2, 40], "fused logits over the prompt")

        // Chatterbox (zero-shot voice cloning TTS): a VoiceEncoder speaker embedding and the S3 speech
        // tokenizer read the voice prompt, T3 samples speech codes for the text, and S3Gen (flow matching +
        // HiFT vocoder) renders them. Shrunk random geometries run the prompt side and a few T3 steps.
        let promptSamples = Self.tone(16000)
        let voiceEncoder = NFKMLXChatterboxVoiceEncoderNet(.tiny)
        let speakerEmbedding = voiceEncoder.embed(samples: promptSamples)
        let speechTokenizer = NFKMLXS3TokenizerNet(.tiny)
        let promptCodes = speechTokenizer.tokenize(promptSamples, maximumCodes: 8)
        XCTAssertTrue(promptCodes.allSatisfy { $0 < speechTokenizer.configuration.codebookSize }, "S3 codes are base-3 indices")
        let t3 = NFKMLXT3Net(.tiny)
        var sampling = NFKMLXT3SamplingOptions()
        sampling.temperature = 0
        sampling.maximumTokens = 4
        let condition = NFKMLXT3Condition(speakerEmbedding: speakerEmbedding, promptTokens: promptCodes)
        let speechCodes = t3.generate(condition: condition, textTokens: [255, 3, 4, 5, 0], options: sampling)
        XCTAssertLessThanOrEqual(speechCodes.count, 4, "T3 emits speech codes step by step")

        // Qwen3-TTS (12 Hz): the speaker encoder reads a clip's x-vector, the talker writes each 80 ms
        // frame's first code from the text and the voice, and the code predictor adds the other fifteen; the
        // 12 Hz speech tokenizer renders the frames at 24 kHz. A release loads through
        // NFKMLXQwen3TTS.backend(directoryURL:) (registered as "qwen3-tts-12hz-0.6b-base" and its siblings);
        // here a tiny random Base talker clones a tone's x-vector and writes three frames.
        let qwenTTSConfiguration = try NFKMLXQwen3TTSConfiguration.configuration(data: JSONSerialization.data(withJSONObject: [
            "tts_model_type": "base", "tts_model_size": "tiny",
            "speaker_encoder_config": ["enc_dim": 32, "enc_channels": [16, 16, 16, 16, 48], "enc_attention_channels": 8,
                                       "enc_res2net_scale": 4, "enc_se_channels": 8],
            "talker_config": ["hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
                              "head_dim": 16, "intermediate_size": 64, "vocab_size": 3072, "text_vocab_size": 151936,
                              "text_hidden_size": 16, "num_code_groups": 16,
                              "code_predictor_config": ["hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2,
                                                        "num_key_value_heads": 1, "head_dim": 8, "intermediate_size": 32,
                                                        "vocab_size": 2048]],
        ] as [String: Any]))
        let qwenTTS = NFKMLXQwen3TTSNet(qwenTTSConfiguration)
        let qwenVoice = NFKMLXQwen3TTSVoice(embedding: try qwenTTS.speakerEmbedding(samples: Self.tone(24000)))
        let qwenPrompt = try qwenTTS.prompt(role: [151644, 77091, 198], tokens: [9707, 1879], language: "auto", speaker: nil,
                                            instruction: nil, voice: qwenVoice, reference: nil, nonStreaming: false)
        var qwenOptions = NFKMLXQwen3TTSGenerationOptions()
        qwenOptions.sampling = false
        qwenOptions.predictorSampling = false
        qwenOptions.maximumTokens = 3
        let qwenFrames = qwenTTS.generateCodes(qwenPrompt, options: qwenOptions)
        XCTAssertTrue(qwenFrames.allSatisfy { $0.count == 16 }, "every frame carries sixteen codes")

        // Kokoro-82M (StyleTTS2 / iSTFTNet): a phoneme string + a voicepack row → a 24 kHz waveform. Run
        // here with random weights to exercise the whole pipeline (PL-BERT → duration → F0/N → iSTFTNet).
        let kokoro = NFKMLXKokoroNet(.v1)
        let voice = MLXArray.zeros([512, 1, 256]) + 0.01
        var vocab = [String: Int]()
        for scalar in "hɛloʊwɜld ".unicodeScalars { vocab[String(scalar)] = Int(scalar.value) % 170 + 1 }
        let kokoroAudio = kokoro.synthesize(phonemes: "hɛloʊ wɜld", voice: voice, vocab: vocab)
        XCTAssertGreaterThan(kokoroAudio.dim(0), 0, "Kokoro produces a waveform")

        // MiniMax Music 3: a music description under NFKInputPrompt and lyrics under NFKInputLyrics
        // become a stereo 44.1 kHz clip. The stack is 27 GB of separately licensed weights, so the
        // factory takes the downloaded release DIRECTORY and there is no random-weights form;
        // isReady reports whether the weights are present rather than failing the build.
        let music = try NFKMLXMusic3.backend(directoryURL:
            FileManager.default.temporaryDirectory.appendingPathComponent("minimax-music3"))
        XCTAssertEqual(music.backendIdentifier, "minimax-music3")
        XCTAssertFalse(music.isReady, "no weights at that path yet — download the release first")
        // .staged loads each stage for its turn and releases it; .resident holds them between runs.
        let staged = try NFKMLXMusic3.backend(directoryURL:
            FileManager.default.temporaryDirectory.appendingPathComponent("minimax-music3"), residency: .staged)
        XCTAssertEqual((staged as? NFKMLXMusicBackend)?.residency, .staged)

        // Stable Audio Open 1.0: a description under NFKInputPrompt becomes a stereo 44.1 kHz clip. The
        // release assembles from its diffusers directory, NFKMLXStableAudioGenerator.backend(directoryURL:)
        // (registered as "stable-audio-open-1.0"). Here the same sampling loop and decode run at tiny
        // geometries from supplied conditioning.
        let audioDiT = NFKMLXStableAudioDiTConfiguration.tiny
        let stableAudio = NFKMLXStableAudioPipeline(transformer: NFKMLXStableAudioDiTNet(audioDiT),
                                                    autoencoder: NFKMLXOobleckAutoencoderNet(.tiny))
        let audioLatents = try XCTUnwrap(stableAudio.latents(
            context: MLXRandom.normal([1, 3, audioDiT.crossAttentionInputDim]),
            global: MLXRandom.normal([1, 1, audioDiT.globalStatesInputDim]), negativeContext: nil, steps: 2,
            guidance: 7, initial: MLXRandom.normal(stableAudio.latentShape), noise: { _ in MLXRandom.normal(stableAudio.latentShape) }))
        let clip = stableAudio.waveform(audioLatents, start: 0, end: stableAudio.maximumDuration)
        eval(clip)
        XCTAssertEqual(clip.dim(1), 2, "Stable Audio decodes to stereo")
    }

    // MARK: Dynamic discovery (Stable Diffusion / transcription activate when linked)

    func testDynamicCapabilitiesActivateWithInferKitMLXLinked() throws {
        // No MLX needed: pure runtime class lookup. Both providers ship in this package.
        XCTAssertTrue(NFKDynamicBackend.isCapabilityAvailable(NFKCapabilityStableDiffusion))
        XCTAssertTrue(NFKDynamicBackend.isCapabilityAvailable(NFKCapabilityTranscription))
        let sd = try NFKDynamicBackend.stableDiffusionBackend()
        XCTAssertEqual(sd.backendIdentifier, "mlx-stable-diffusion")
    }

    // MARK: Helpers

    // MARK: Translation (text → text, seq2seq backend)

    func testTranslationModels() throws {
        try requireMLXRuntime()
        // The released translators load from their release directories: NFKMLXMarian.backend(directoryURL:)
        // (one OPUS-MT pair, or backend(sourceLanguage:targetLanguage:cacheDirectoryURL:) to download it),
        // NFKMLXM2M100.backend(variant:directoryURL:) (100 languages, or SMaLL-100),
        // NFKMLXNLLB.backend(variant:directoryURL:) (202 languages on the same network), and
        // NFKMLXMADLAD.backend(directoryURL:half:residency:) (400+ languages, T5; the 7B at float32 streams
        // the blocks it cannot hold). Each answers NFKInputPrompt with
        // NFKOutputText for the NFKParameterTargetLanguage asked. Here tiny random networks exercise the
        // two architectures and the shared greedy/beam decoder without a download.
        let marian = try NFKMLXMarian.network(directoryURL: nil, configuration: .tinyMarian)
        let m2m = try NFKMLXM2M100.network(directoryURL: nil, configuration: .tinyM2M100)
        let nllb = try NFKMLXNLLB.network(directoryURL: nil, configuration: .tinyM2M100)
        for net in [marian, m2m, nllb] {
            let c = net.configuration
            let decoding = NFKMLXSeq2SeqDecoding(beams: 3, maxTokens: 8, startToken: c.decoderStartTokenId, endToken: c.eosTokenId)
            let tokens = NFKMLXSeq2SeqDecoder.generate(net, source: [5, 6, 7, c.eosTokenId], decoding: decoding)
            XCTAssertLessThanOrEqual(tokens.count, 8)
        }
        let madlad = try NFKMLXMADLAD.network(directoryURL: nil, configuration: .tiny)
        let decoding = NFKMLXSeq2SeqDecoding(beams: 1, maxTokens: 8, startToken: 0, endToken: 2)
        XCTAssertLessThanOrEqual(NFKMLXSeq2SeqDecoder.generate(madlad, source: [5, 6, 7, 2], decoding: decoding).count, 8)

        // Seed-X is the shipped language decoder behind its model card's prompt:
        // NFKMLXSeedX.backend(directoryURL:precision:residency:) loads ByteDance-Seed/Seed-X-PPO-7B or -Instruct-7B
        // (NFKMLXSeedXVariant), 28 languages. Without a release the factory refuses.
        XCTAssertThrowsError(try NFKMLXSeedX.translator(directoryURL: URL(fileURLWithPath: "/nonexistent/seed-x"),
                                                        precision: .checkpoint))
        XCTAssertEqual(NFKMLXSeedXTranslator.languages["de"], "German")

        // HY-MT is the shipped language decoder behind each model card's instruction and the release's chat
        // template: NFKMLXHYMT.backend(release:directoryURL:precision:) loads tencent/HY-MT1.5-*, Hy-MT2-*
        // (the 30B-A3B a mixture of experts that pages), Hunyuan-MT-7B, or Hunyuan-MT-Chimera-7B
        // (NFKMLXHYMTVariant), 38 languages. Chimera fuses candidate translations a request names under
        // NFKMLXTranslationParameterKey.candidateTranslations. Without a release the factory refuses.
        XCTAssertThrowsError(try NFKMLXHYMT.translator(directoryURL: URL(fileURLWithPath: "/nonexistent/hy-mt"),
                                                       release: .hyMT2, precision: .checkpoint))
        XCTAssertEqual(NFKMLXHYMTTranslator.languages["de"]?.english, "German")
        XCTAssertEqual(NFKMLXHYMTVariant.hyMT2_30B_A3B.registryName, "hy-mt2-30b-a3b")

        // TranslateGemma is the shipped Gemma 3 behind the release's translation template:
        // NFKMLXTranslateGemma.backend(directoryURL:precision:) loads a gated google/translategemma-*-it
        // release. The template itself renders without weights.
        let languages = NFKMLXTranslateGemmaTranslator.languageTable(inDirectory: URL(fileURLWithPath: "/nonexistent"))
        XCTAssertTrue(languages.isEmpty, "the table comes from the release's chat_template.jinja")

        // A smaller release drafts for a streamed one: the 27B with the 4B, for instance, through
        // NFKMLXTranslateGemma.translator(directoryURL:draftDirectoryURL:precision:residency:), whose model
        // reports what drafting kept in lastSpeculativeReport. Without a release the factory refuses.
        XCTAssertThrowsError(try NFKMLXTranslateGemma.translator(
            directoryURL: URL(fileURLWithPath: "/nonexistent/translategemma-27b-it"),
            draftDirectoryURL: URL(fileURLWithPath: "/nonexistent/translategemma-4b-it"),
            precision: .checkpoint, residency: .streamed))
        XCTAssertEqual(NFKMLXSpeculativeReport().acceptanceRate, 0, "a report with no proposals keeps none")
    }

    private static func solid(_ side: Int, value: UInt8 = 128) -> CGImage {
        let pixels = [UInt8](repeating: value, count: side * side * 4)
        let provider = CGDataProvider(data: Data(pixels) as CFData)!
        return CGImage(width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: side * 4, space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
    }

    private static func tone(_ samples: Int) -> [Float] {
        (0 ..< samples).map { sinf(Float($0) * 0.05) * 0.3 }
    }
}
