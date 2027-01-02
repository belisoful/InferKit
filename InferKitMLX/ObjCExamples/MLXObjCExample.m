//
//  MLXObjCExample.m
//  InferKitMLXObjCExamples
//
//  Proves that an Objective-C consumer (an FCPX plugin, an app) builds and drives a local MLX model
//  through InferKit without writing Swift: a Swift model registers a factory by name, and this
//  Objective-C code constructs the backend by that name and runs it through the NFKInferenceBackend
//  protocol. Mirrors the "Running MLX models from Objective-C" section of Docs/examples.md — keep the
//  two in sync. Running the forward needs the MLX Metal library (host-verified via xcodebuild); this
//  verifies construction and the contract.
//

#import <AVFoundation/AVFoundation.h>
#import <XCTest/XCTest.h>
#import <InferKit/InferKit.h>
@import InferKitMLX;

@interface MLXObjCExample : XCTestCase
@end

@implementation MLXObjCExample

- (void)testObjectiveCBuildsAndDrivesAnMLXModelByName
{
	[NFKMLXReferenceModels registerGreenScreenKeyer];       // done once from Swift or Objective-C
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"green-screen-keyer"]);

	NSError *error = nil;
	id<NFKInferenceBackend> keyer = [NFKMLXModelRegistry backendNamed:@"green-screen-keyer" weightsURL:nil error:&error];
	XCTAssertNotNil(keyer, @"%@", error);
	XCTAssertEqualObjects(keyer.backendIdentifier, @"green-screen-keyer");

	// From here it is a normal InferKit backend: build a request and run it (off the render thread).
	// NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: plate }];
	// NFKInferenceResult *result = [keyer runInferenceForRequest:request error:&error];  // needs MLX runtime
}

- (void)testObjectiveCBuildsTheRealESRGANUpscalerByName
{
	// Real-ESRGAN is a real single-forward model (RRDBNet), not a stand-in. MetalForge registers it
	// once and builds it by name; with a downloaded safetensors checkpoint the output is a 4× upscale.
	[NFKMLXRealESRGAN register];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"real-esrgan-x4"]);

	// Building the generator constructs MLXNN layers, which initializes MLX; that needs a Metal library
	// MLX can find.
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}

	NSError *error = nil;
	id<NFKInferenceBackend> upscaler = [NFKMLXModelRegistry backendNamed:@"real-esrgan-x4" weightsURL:nil error:&error];
	XCTAssertNotNil(upscaler, @"%@", error);
	XCTAssertEqualObjects(upscaler.backendIdentifier, @"real-esrgan-x4");

	// With real weights, MetalForge would download and build in one call, then run off the render thread:
	// id<NFKInferenceBackend> u = [NFKMLXHub backendNamed:@"real-esrgan-x4" repo:@"org/real-esrgan"
	//     weightsPath:@"RealESRGAN_x4plus.safetensors" revision:nil cacheDirectoryURL:nil error:&error];
}

- (void)testObjectiveCBuildsDepthAnythingByName
{
	[NFKMLXDepthAnything register];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"depth-anything-v2-small"]);
	// Building the DINOv2/DPT net initializes MLX (needs a Metal library it can find), so build only
	// where one is.
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	NSError *error = nil;
	id<NFKInferenceBackend> depth = [NFKMLXModelRegistry backendNamed:@"depth-anything-v2-small" weightsURL:nil error:&error];
	XCTAssertNotNil(depth, @"%@", error);
	XCTAssertEqualObjects(depth.backendIdentifier, @"depth-anything-v2-small");
}

- (void)testObjectiveCBuildsSAMSegmenterByName
{
	[NFKMLXSAM register];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"sam"]);
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	NSError *error = nil;
	id<NFKInferenceBackend> sam = [NFKMLXModelRegistry backendNamed:@"sam" weightsURL:nil error:&error];
	XCTAssertNotNil(sam, @"%@", error);
	XCTAssertEqualObjects(sam.backendIdentifier, @"sam");
}

- (void)testObjectiveCBuildsU2NetBackgroundRemoverByName
{
	[NFKMLXU2Net register];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"u2net"]);
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"u2netp"]);
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	NSError *error = nil;
	id<NFKInferenceBackend> cutout = [NFKMLXModelRegistry backendNamed:@"u2netp" weightsURL:nil error:&error];
	XCTAssertNotNil(cutout, @"%@", error);
	XCTAssertEqualObjects(cutout.backendIdentifier, @"u2netp");
}

- (void)testObjectiveCBuildsNAFNetRestorerByName
{
	[NFKMLXNAFNet register];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"nafnet"]);
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	NSError *error = nil;
	id<NFKInferenceBackend> restore = [NFKMLXModelRegistry backendNamed:@"nafnet" weightsURL:nil error:&error];
	XCTAssertNotNil(restore, @"%@", error);
	XCTAssertEqualObjects(restore.backendIdentifier, @"nafnet");
}

- (void)testObjectiveCBuildsRIFEFrameInterpolatorByName
{
	[NFKMLXRIFE register];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"rife"]);
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	NSError *error = nil;
	id<NFKInferenceBackend> rife = [NFKMLXModelRegistry backendNamed:@"rife" weightsURL:nil error:&error];
	XCTAssertNotNil(rife, @"%@", error);
	XCTAssertEqualObjects(rife.backendIdentifier, @"rife");
}

- (void)testObjectiveCSteersRIFEv4AndTheSiggraphColorizer
{
	// RIFE v4 interpolates at any point between its frames: an NSNumber under timestepKey, 0...1.
	// The siggraph17 colorizer follows a hint image under hintKey where the mask under hintMaskKey is white.
	[NFKMLXRIFEv4 register];
	[NFKMLXSiggraphColorizer register];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"rife-v4"]);
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"colorizer-siggraph17"]);
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	NSError *error = nil;
	id<NFKInferenceBackend> rife = [NFKMLXModelRegistry backendNamed:@"rife-v4" weightsURL:nil error:&error];
	XCTAssertNotNil(rife, @"%@", error);
	XCTAssertTrue([rife.supportedParameterKeys containsObject:NFKMLXRIFEv4.timestepKey]);
	id<NFKInferenceBackend> colorizer = [NFKMLXModelRegistry backendNamed:@"colorizer-siggraph17" weightsURL:nil error:&error];
	XCTAssertNotNil(colorizer, @"%@", error);
	XCTAssertTrue([colorizer.supportedInputKeys containsObject:NFKMLXSiggraphColorizer.hintKey]);
	XCTAssertTrue([colorizer.supportedInputKeys containsObject:NFKMLXSiggraphColorizer.hintMaskKey]);

	// NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKMLXRIFE.frame0Key: first,
	//     NFKMLXRIFE.frame1Key: second } parameters:@{ NFKMLXRIFEv4.timestepKey: @0.25 }];
}

- (void)testObjectiveCReachesTheQwenDecoderBackends
{
	// Qwen3.8-Flash-Next (Qwen4-Exp) and the Qwen3.5 hybrid build text backends from a release directory,
	// by factory or by registered name.
	[NFKMLXQwen4Exp register];
	[NFKMLXHybridLanguage register];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:NFKMLXQwen4Exp.modelName]);
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:NFKMLXHybridLanguage.modelName]);
	XCTAssertTrue([NFKMLXQwen4Exp respondsToSelector:@selector(backendWithDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXHybridLanguage respondsToSelector:@selector(backendWithRepo:revision:cacheDirectoryURL:error:)]);
	// id<NFKInferenceBackend> qwen = [NFKMLXHybridLanguage backendWithDirectoryURL:releaseDirectory error:&error];
}

- (void)testObjectiveCBuildsRAFTOpticalFlowByName
{
	[NFKMLXRAFT register];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"raft"]);
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	NSError *error = nil;
	id<NFKInferenceBackend> raft = [NFKMLXModelRegistry backendNamed:@"raft" weightsURL:nil error:&error];
	XCTAssertNotNil(raft, @"%@", error);
	XCTAssertEqualObjects(raft.backendIdentifier, @"raft");
}

- (void)testObjectiveCBuildsLaMaInpainterByName
{
	[NFKMLXLaMa register];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"lama-inpaint"]);
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	NSError *error = nil;
	id<NFKInferenceBackend> inpaint = [NFKMLXModelRegistry backendNamed:@"lama-inpaint" weightsURL:nil error:&error];
	XCTAssertNotNil(inpaint, @"%@", error);
	XCTAssertEqualObjects(inpaint.backendIdentifier, @"lama-inpaint");
}

- (void)testObjectiveCBuildsMarigoldAndUpscalerByName
{
	[NFKMLXMarigold register];
	[NFKMLXSDUpscaler register];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"marigold-depth"]);
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"sd-x4-upscaler"]);
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	NSError *error = nil;
	id<NFKInferenceBackend> depth = [NFKMLXModelRegistry backendNamed:@"marigold-depth" weightsURL:nil error:&error];
	XCTAssertEqualObjects(depth.backendIdentifier, @"marigold-depth", @"%@", error);
}

- (void)testObjectiveCBuildsTextToImageByReleaseName
{
	// The release's own directory: unet/, vae/, text_encoder/, tokenizer/. Absent here, so this
	// pins the ObjC entry point and its error, not a generated picture.
	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/stable-diffusion-v1-5"];
	NSError *error = nil;
	id<NFKInferenceBackend> backend = [NFKMLXTextToImage backendWithModel:NFKMLXStableDiffusionModelStableDiffusion15
															directoryURL:absent
																   error:&error];
	XCTAssertNil(backend);
	XCTAssertNotNil(error);

	// The bundled backend downloads its release on first use, so constructing it reads nothing.
	NFKMLXBackend *diffusion = [[NFKMLXBackend alloc] initWithModel:NFKMLXStableDiffusionModelStableDiffusion15];
	XCTAssertEqualObjects(diffusion.backendIdentifier, @"mlx-stable-diffusion");
	XCTAssertFalse(diffusion.isReady, @"nothing is loaded until the first run");

	// A released LoRA (LCM-LoRA, SDXL-Lightning, Hyper-SD) merges into the release's UNet, and the sampler
	// names what the adapter was distilled for. The same absent directory pins the entry point and its error.
	NSURL *adapter = [NSURL fileURLWithPath:@"/nonexistent/lcm-lora-sdv1-5/pytorch_lora_weights.safetensors"];
	error = nil;
	id<NFKInferenceBackend> distilled = [NFKMLXTextToImage backendWithModel:NFKMLXStableDiffusionModelStableDiffusion15
															  directoryURL:absent
																adapterURL:adapter
															  adapterScale:1
																   sampler:NFKMLXSDSamplerLCM
																	 error:&error];
	XCTAssertNil(distilled);
	XCTAssertNotNil(error);
	error = nil;
	id<NFKInferenceBackend> unified = [NFKMLXTextToImage backendWithModel:NFKMLXStableDiffusionModelSdxlBase
															directoryURL:absent
															  adapterURL:adapter
															adapterScale:1
																 sampler:NFKMLXSDSamplerTCD
																   error:&error];
	XCTAssertNil(unified);
	XCTAssertNotNil(error);
	// A TCD run takes its eta from the request under this key, the way guidance comes from NFKParameterGuidanceScale.
	XCTAssertEqualObjects(NFKMLXTextToImageParameterKey.trajectoryConsistencyEta, @"NFKMLXParameterTrajectoryConsistencyEta");
	NFKMLXBackend *dreamshaper = [[NFKMLXBackend alloc] initWithModel:NFKMLXStableDiffusionModelLcmDreamshaperV7];
	XCTAssertFalse(dreamshaper.isReady, @"a whole LCM distillation is a bundled release, with no adapter");
}

- (void)testObjectiveCBuildsStableDiffusionInpaintByName
{
	[NFKMLXStableDiffusionInpaint register];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"sd-inpaint"]);
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	NSError *error = nil;
	id<NFKInferenceBackend> inpaint = [NFKMLXModelRegistry backendNamed:@"sd-inpaint" weightsURL:nil error:&error];
	XCTAssertNotNil(inpaint, @"%@", error);
	XCTAssertEqualObjects(inpaint.backendIdentifier, @"sd-inpaint");

	// The released weights come as two diffusers checkpoints, one per network, plus the text
	// embedding the trained UNet cross-attends to (Docs/examples.md "Latent diffusion with real
	// weights"). Missing files fail the build with an error rather than a half-loaded model.
	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/unet.safetensors"];
	NSError *twoFileError = nil;
	id<NFKInferenceBackend> released = [NFKMLXStableDiffusionInpaint backendWithUNetWeightsURL:absent
	                                                                             vaeWeightsURL:absent
	                                                                            textContextURL:nil
	                                                                                     error:&twoFileError];
	XCTAssertNil(released);
	XCTAssertNotNil(twoFileError, @"a missing checkpoint reports, not crashes");
}

- (void)testObjectiveCBuildsWhisperByName
{
	[NFKMLXWhisper register];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"whisper-tiny"]);
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	NSError *error = nil;
	id<NFKInferenceBackend> whisper = [NFKMLXModelRegistry backendNamed:@"whisper-tiny" weightsURL:nil error:&error];
	XCTAssertNotNil(whisper, @"%@", error);
	XCTAssertEqualObjects(whisper.backendIdentifier, @"whisper-tiny");
}

- (void)testObjectiveCAsksWhisperForSegmentTimes
{
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	NSError *error = nil;
	// Timestamps are a different decode, so they are a parameter of the factory rather than a
	// property of every result. The spans come back as NFKAudioSegments under NFKOutputSegments.
	id<NFKInferenceBackend> whisper = [NFKMLXWhisper backendWithWeightsURL:nil
																tokenizer:nil
															   timestamps:YES
																	error:&error];
	XCTAssertNotNil(whisper, @"%@", error);
	XCTAssertEqualObjects(whisper.backendIdentifier, @"whisper-tiny");
	// A result from this backend carries NSArray<NFKAudioSegment *> under NFKOutputSegments beside
	// the transcript under NFKOutputText.
}

- (void)testObjectiveCBuildsTranslatorsByName
{
	// Every translator loads a release directory, so the registry's URL is that directory and a nil
	// URL is an error rather than a random network. The pair factory names the OPUS-MT repo itself.
	[NFKMLXMarian register];
	[NFKMLXM2M100 register];
	[NFKMLXNLLB register];
	[NFKMLXMADLAD register];
	[NFKMLXTranslateGemma register];
	[NFKMLXSeedX register];
	[NFKMLXHYMT register];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"opus-mt"]);
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"m2m100"]);
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"small100"]);
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"nllb-200"]);
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"madlad400-3b-mt"]);
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"translategemma"]);
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"seed-x"]);
	// Seed-X downloads either release by variant, at the precision named:
	//   id<NFKInferenceBackend> seedX = [NFKMLXSeedX backendWithVariant:NFKMLXSeedXVariantPpo revision:nil
	//                                                   cacheDirectoryURL:nil precision:NFKMLXWeightPrecisionCheckpoint
	//                                                               error:&error];
	XCTAssertTrue([NFKMLXSeedX respondsToSelector:@selector(backendWithDirectoryURL:precision:residency:error:)]);
	XCTAssertTrue([NFKMLXSeedX respondsToSelector:@selector(backendWithVariant:revision:cacheDirectoryURL:precision:error:)]);
	XCTAssertNotEqual(NFKMLXSeedXVariantPpo, NFKMLXSeedXVariantInstruct);
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"hy-mt1.5"]);
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"hy-mt2"]);
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"hy-mt2-30b-a3b"]);
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"hunyuan-mt"]);
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"hunyuan-mt-chimera"]);
	// Hunyuan-MT-Chimera fuses the candidate translations a request names:
	//   parameters:@{NFKParameterTargetLanguage: @"de",
	//                NFKMLXTranslationParameterKey.candidateTranslations: @[candidate1, candidate2]}
	XCTAssertEqualObjects(NFKMLXTranslationParameterKey.candidateTranslations, @"NFKMLXParameterCandidateTranslations");
	// HY-MT downloads any of its releases by variant, at the precision named:
	//   id<NFKInferenceBackend> hymt = [NFKMLXHYMT backendWithVariant:NFKMLXHYMTVariantHyMT2_1_8B revision:nil
	//                                                cacheDirectoryURL:nil precision:NFKMLXWeightPrecisionCheckpoint
	//                                                            error:&error];
	XCTAssertTrue([NFKMLXHYMT respondsToSelector:@selector(backendWithRelease:directoryURL:precision:residency:error:)]);
	XCTAssertTrue([NFKMLXHYMT respondsToSelector:@selector(backendWithVariant:revision:cacheDirectoryURL:precision:error:)]);
	XCTAssertNotEqual(NFKMLXHYMTReleaseHyMT15, NFKMLXHYMTReleaseHyMT2);
	XCTAssertEqualObjects([NFKMLXMarian repoWithSourceLanguage:@"en" targetLanguage:@"de"], @"Helsinki-NLP/opus-mt-en-de");
	NSError *error = nil;
	id<NFKInferenceBackend> translator = [NFKMLXModelRegistry backendNamed:@"opus-mt" weightsURL:nil error:&error];
	XCTAssertNil(translator);
	XCTAssertNotNil(error);
	// A request names the languages with the core keys and tunes the decode with the MLX keys.
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{NFKInputPrompt: @"Hello world."}
															   parameters:@{NFKParameterTargetLanguage: @"de",
																			NFKMLXTranslationParameterKey.beamCount: @4}];
	XCTAssertEqualObjects([request parameterForKey:NFKParameterTargetLanguage], @"de");
	XCTAssertEqualObjects(NFKMLXTranslationParameterKey.beamCount, @"NFKMLXParameterBeamCount");
}

- (void)testObjectiveCBuildsDemucsByName
{
	[NFKMLXDemucs register];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"demucs"]);
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	NSError *error = nil;
	id<NFKInferenceBackend> demucs = [NFKMLXModelRegistry backendNamed:@"demucs" weightsURL:nil error:&error];
	XCTAssertNotNil(demucs, @"%@", error);
	XCTAssertEqualObjects(demucs.backendIdentifier, @"demucs");
}

- (void)testObjectiveCBuildsTextToSpeechByName
{
	// The speech backend stores a closure and constructs no MLX at build time, so this runs anywhere.
	[NFKMLXReferenceModels registerToneSpeech];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"tone-speech"]);
	NSError *error = nil;
	id<NFKInferenceBackend> speech = [NFKMLXModelRegistry backendNamed:@"tone-speech" weightsURL:nil error:&error];
	XCTAssertNotNil(speech, @"%@", error);
	XCTAssertEqualObjects(speech.backendIdentifier, @"tone-speech");
}

- (void)testObjectiveCBuildsTheMusicBackendFromAReleaseDirectory
{
	// MiniMax Music 3: NFKInputPrompt (description) + NFKInputLyrics -> a stereo NFKAudioAsset. The
	// factory takes the downloaded release DIRECTORY — the stack is 27 GB of separately licensed
	// weights, so there is no random-weights form; isReady reports whether they are present.
	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/minimax-music3"];
	NSError *error = nil;
	id<NFKInferenceBackend> music = [NFKMLXMusic3 backendWithDirectoryURL:absent error:&error];
	XCTAssertNotNil(music, @"%@", error);
	XCTAssertEqualObjects(music.backendIdentifier, @"minimax-music3");
	XCTAssertFalse(music.isReady);
	// NFKMLXResidencyStaged loads each stage for its turn and releases it; Resident holds them.
	NFKMLXMusicBackend *staged = (NFKMLXMusicBackend *)[NFKMLXMusic3 backendWithDirectoryURL:absent
	                                                                             residency:NFKMLXResidencyStaged
	                                                                                 error:&error];
	XCTAssertEqual(staged.residency, NFKMLXResidencyStaged);
}

- (void)testObjectiveCReachesGroundedSegmentationAndMIDI3DPrompts
{
	// Grounded SAM takes the detector's and the segmenter's release directories; MIDI-3D holds one to read
	// phrases where a request carries no label map. A missing directory fails the build with an error.
	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/grounding-dino-tiny"];
	NSError *error = nil;
	id<NFKInferenceBackend> grounded = [NFKMLXGroundedSegmentation backendWithDetectorDirectoryURL:absent
	                                                                         segmenterDirectoryURL:absent error:&error];
	XCTAssertNil(grounded);
	XCTAssertNotNil(error);
	XCTAssertEqualObjects(NFKMLXGroundedSegmentation.modelName, @"grounded-sam");
	XCTAssertEqualObjects([NFKMLXGroundedSegmentation modelNameWithVariant:NFKMLXGroundingDINOVariantBase], @"grounded-sam-base");
	XCTAssertTrue([NFKMLXMIDI3DFactory respondsToSelector:@selector(backendWithDirectoryURL:residency:segmentation:error:)]);
}

- (void)testObjectiveCBuildsShippedModelsViaDirectFactories
{
	// The primary path for shipped models: build directly, no register-then-lookup. Building a net
	// initializes MLX, so this returns early when MLX has no Metal library to load.
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	NSError *error = nil;
	id<NFKInferenceBackend> upscaler = [NFKMLXRealESRGAN backendWithVariant:NFKMLXRealESRGANVariantX4 weightsURL:nil error:&error];
	XCTAssertEqualObjects(upscaler.backendIdentifier, @"real-esrgan-x4", @"%@", error);

	id<NFKInferenceBackend> depth = [NFKMLXDepthAnything backendWithVariant:NFKMLXDepthVariantBase weightsURL:nil error:&error];
	XCTAssertEqualObjects(depth.backendIdentifier, @"depth-anything-v2-base", @"%@", error);

	id<NFKInferenceBackend> cutout = [NFKMLXU2Net backendWithVariant:NFKMLXU2NetVariantLight weightsURL:nil error:&error];
	XCTAssertEqualObjects(cutout.backendIdentifier, @"u2netp", @"%@", error);

	id<NFKInferenceBackend> birefnet = [NFKMLXBiRefNet backendWithWeightsURL:nil error:&error];
	XCTAssertEqualObjects(birefnet.backendIdentifier, @"birefnet", @"%@", error);

	id<NFKInferenceBackend> restore = [NFKMLXNAFNet backendWithWeightsURL:nil error:&error];
	XCTAssertEqualObjects(restore.backendIdentifier, @"nafnet", @"%@", error);

	id<NFKInferenceBackend> inpaint = [NFKMLXLaMa backendWithWeightsURL:nil error:&error];
	XCTAssertEqualObjects(inpaint.backendIdentifier, @"lama-inpaint", @"%@", error);

	id<NFKInferenceBackend> silero = [NFKMLXSileroVAD backendWithWeightsURL:nil error:&error];
	XCTAssertEqualObjects(silero.backendIdentifier, @"silero-vad", @"%@", error);

	id<NFKInferenceBackend> dac = [NFKMLXDAC backendWithWeightsURL:nil error:&error];
	XCTAssertEqualObjects(dac.backendIdentifier, @"dac", @"%@", error);

	id<NFKInferenceBackend> snac = [NFKMLXSNAC backendWithWeightsURL:nil error:&error];
	XCTAssertEqualObjects(snac.backendIdentifier, @"snac", @"%@", error);

	id<NFKInferenceBackend> siglip2 = [NFKMLXSigLIP2 backendWithWeightsURL:nil error:&error];
	XCTAssertEqualObjects(siglip2.backendIdentifier, @"siglip2-base-patch16-224", @"%@", error);

	id<NFKInferenceBackend> taesd = [NFKMLXTAESD backendWithWeightsURL:nil error:&error];
	XCTAssertEqualObjects(taesd.backendIdentifier, @"taesd", @"%@", error);
}

- (void)testObjectiveCDownloadFactoryFailsCleanlyForAnInvalidRepo
{
	// The download-and-build factory (no registry): with real inputs it downloads then builds, off the
	// render thread. An empty repo fails before any network or net construction, so this needs neither.
	NSError *error = nil;
	id<NFKInferenceBackend> backend =
		[NFKMLXDepthAnything backendWithVariant:NFKMLXDepthVariantSmall
										   repo:@""
									weightsPath:@"model.safetensors"
									   revision:nil
							  cacheDirectoryURL:NSFileManager.defaultManager.temporaryDirectory
										  error:&error];
	XCTAssertNil(backend);
	XCTAssertNotNil(error);

	// With a real repo (off the render thread):
	// id<NFKInferenceBackend> real = [NFKMLXDepthAnything backendWithVariant:NFKMLXDepthVariantBase
	//     repo:@"org/dav2" weightsPath:@"model.safetensors" revision:nil cacheDirectoryURL:nil error:&error];
}

- (void)testAnUnknownModelNameReturnsAnError
{
	NSError *error = nil;
	id<NFKInferenceBackend> backend = [NFKMLXModelRegistry backendNamed:@"not-registered" weightsURL:nil error:&error];
	XCTAssertNil(backend);
	XCTAssertNotNil(error);
}

- (void)testDownloadAndBuildFailsFastForAnUnregisteredModel
{
	// The full call downloads from Hugging Face then builds; an unregistered name fails before the
	// download, so this needs no network.
	NSError *error = nil;
	id<NFKInferenceBackend> backend = [NFKMLXHub backendNamed:@"not-registered"
														repo:@"org/model"
												 weightsPath:@"model.safetensors"
													revision:nil
										   cacheDirectoryURL:nil
													   error:&error];
	XCTAssertNil(backend);
	XCTAssertNotNil(error);
}

- (void)testACatalogDownloadReportsThroughADownload
{
	// The catalog call downloads a variant with progress then builds its registered model; a model
	// with no registered name fails before any transfer, so this needs no network.
	NFKModelSource *source = [NFKModelSource huggingFaceSourceWithRepository:@"org/model" revision:nil
																	  layout:NFKModelSourceLayoutDirectory];
	NSDictionary *dictionary = @{ @"id": @"example.model", @"family": @"example", @"engine": @"mlx",
								  @"registryName": @"not-registered",
								  @"variants": @[ @{ @"id": @"default", @"isDefault": @YES,
													 @"source": source.dictionaryRepresentation } ] };
	NFKModelDescriptor *model = [NFKModelDescriptor descriptorWithDictionary:dictionary error:NULL];
	XCTestExpectation *done = [self expectationWithDescription:@"completion handler"];
	NFKDownload *download = [NFKMLXHub backendForModel:model variant:nil cacheDirectoryURL:nil
									   progressHandler:^(NFKDownloadProgress *progress) { /* a progress bar */ }
									 completionHandler:^(id<NFKInferenceBackend> backend, NSError *error) {
		XCTAssertNil(backend);
		XCTAssertNotNil(error);
		[done fulfill];
	}];
	[self waitForExpectations:@[ done ] timeout:5];
	XCTAssertEqual(download.state, NFKDownloadStateFailed);

	// Any download factory reports to a download made current around it.
	NFKDownload *observing = [NFKDownload downloadWithProgressHandler:nil];
	[observing performAsCurrent:^{
		XCTAssertEqual(NFKDownload.currentDownload, observing);
	}];
	NFKHFHub *hub = [NFKMLXHub hubWithCacheDirectoryURL:nil];     // the hub the factories use
	XCTAssertEqual([hub downloadStatusForRepo:@"org/never-downloaded" revision:nil paths:nil].presence,
				   NFKDownloadPresenceAbsent);
}

- (void)testObjectiveCReachesTheMLXRuntimeKnobs
{
	// The knobs reach MLX's runtime, which needs a Metal library MLX can find.
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}

	// The Swift-only MLX globals (free-function seed, the GPU enum) are reachable from Objective-C
	// through the NFKMLXRandom / NFKMLXGPU wrappers.
	[NFKMLXRandom seed:42];

	// Where MLX loads its Metal library from, found the way its loader looks; nil means the first
	// evaluation aborts, which is why the guard above reads it.
	XCTAssertNotNil(NFKMLXGPU.metalLibraryURL);

	[NFKMLXGPU setCacheLimit:48 * 1024 * 1024];
	XCTAssertEqual(NFKMLXGPU.cacheLimit, 48 * 1024 * 1024, @"the cache limit round-trips");
	[NFKMLXGPU clearCache];
	[NFKMLXGPU resetPeakMemory];
	XCTAssertGreaterThanOrEqual(NFKMLXGPU.activeMemory, 0);
	XCTAssertGreaterThanOrEqual(NFKMLXGPU.cacheMemory, 0);
}

- (void)testObjectiveCSelectsTheComputeDevice
{
	// Reading the default device initializes MLX's runtime, which needs a Metal library MLX can find.
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}

	// MLX models the device as a Swift struct and a scoped function, so NFKMLXDevice is what an
	// Objective-C caller has. The selection covers the work the block does on this thread, which is
	// where a synchronous inference runs.
	NFKMLXDeviceType outer = NFKMLXDevice.currentType;

	__block NFKMLXDeviceType inner = outer;
	[NFKMLXDevice performOnDeviceType:NFKMLXDeviceTypeCPU block:^{
		inner = NFKMLXDevice.currentType;
	}];

	XCTAssertEqual(inner, NFKMLXDeviceTypeCPU);
	XCTAssertEqual(NFKMLXDevice.currentType, outer, @"the previous device is restored");

	// The shape a caller uses. The block covers this thread only, so it wraps the synchronous call and
	// not submitInferenceJobForRequest:, whose queue takes the global device.
	// [NFKMLXDevice performOnDeviceType:NFKMLXDeviceTypeCPU block:^{
	//     result = [backend runInferenceForRequest:request error:&error];   // needs MLX runtime
	// }];
}

// Docs/examples.md: MLX runtime knobs from Objective-C. What the machine has, and the standing caps
// an app sets once at startup instead of remembering clearCache at every model boundary.
- (void)testExampleGPUMemoryReportingAndStandingLimits
{
	// Reading MLX's memory counters initializes its Metal device, which needs a Metal library MLX can
	// find.
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}

	// The recommended working set is Metal's own budget and is well below the physical total, so it
	// is what a model should be sized against.
	XCTAssertGreaterThan(NFKMLXGPU.physicalMemory, 0);
	XCTAssertGreaterThan(NFKMLXGPU.recommendedWorkingSetSize, 0);
	XCTAssertLessThanOrEqual(NFKMLXGPU.recommendedWorkingSetSize, NFKMLXGPU.physicalMemory);
	XCTAssertGreaterThan(NFKMLXGPU.deviceArchitecture.length, 0);

	// Cache is reclaimable and active memory is not, which is the distinction a caller deciding
	// whether to unload a model depends on.
	XCTAssertEqual(NFKMLXGPU.reclaimableMemory, NFKMLXGPU.cacheMemory);
	XCTAssertGreaterThanOrEqual(NFKMLXGPU.memoryPressure, 0.0);

	NSInteger previousCache = NFKMLXGPU.cacheLimit;
	NSInteger previousMemory = NFKMLXGPU.memoryLimit;

	[NFKMLXGPU applyStandingLimits];
	XCTAssertEqual(NFKMLXGPU.cacheLimit, NFKMLXGPU.defaultCacheCap);
	XCTAssertGreaterThan(NFKMLXGPU.memoryLimit, 0);

	[NFKMLXGPU setCacheLimit:previousCache];
	[NFKMLXGPU setMemoryLimit:previousMemory];
}

// Docs/examples.md: Loading a PyTorch checkpoint directly
- (void)testExampleObjectiveCReadsAPyTorchCheckpointWithNoPython
{
	// A real .pth comes from a release; this embedded one keeps the example runnable offline.
	NSString *base64 = @"gAKKCmz8nEb5IGqoUBkugAJN6QMugAJ9cQAoWBAAAABwcm90b2NvbF92ZXJzaW9ucQFN6QNYDQAAAGxpdHRsZV9lbmRpYW5xAohYCgAAAHR5cGVfc2l6ZXNxA31xBChYBQAAAHNob3J0cQVLAlgDAAAAaW50cQZLBFgEAAAAbG9uZ3EHSwR1dS6AAmNjb2xsZWN0aW9ucwpPcmRlcmVkRGljdApxAClScQEoWAsAAABjb252LndlaWdodHECY3RvcmNoLl91dGlscwpfcmVidWlsZF90ZW5zb3JfdjIKcQMoKFgHAAAAc3RvcmFnZXEEY3RvcmNoCkZsb2F0U3RvcmFnZQpxBVgLAAAAMzkzODAxNzMyODBxBlgDAAAAY3B1cQdLBE50cQhRSwBLAksChnEJSwJLAYZxColoAClScQt0cQxScQ1YCQAAAGNvbnYuYmlhc3EOaAMoKGgEaAVYCwAAADM5MzgwMTczMDg4cQ9oB0sCTnRxEFFLAEsChXERSwGFcRKJaAApUnETdHEUUnEVdS6AAl1xAChYCwAAADM5MzgwMTczMDg4cQFYCwAAADM5MzgwMTczMjgwcQJlLgIAAAAAAAAAAAAAPwAAAL8EAAAAAAAAAAAAgD8AAABAAABAQAAAgEA=";
	NSData *fixture = [[NSData alloc] initWithBase64EncodedString:base64 options:0];
	NSURL *url = [[NSURL fileURLWithPath:NSTemporaryDirectory()]
	    URLByAppendingPathComponent:[NSString stringWithFormat:@"example-%@.pth", NSUUID.UUID.UUIDString]];
	XCTAssertTrue([fixture writeToURL:url atomically:YES]);

	// Inspect the state dict before deciding to load it.
	NSError *error = nil;
	NFKMLXTorchCheckpoint *checkpoint = [NFKMLXTorchCheckpoint checkpointWithContentsOfURL:url error:&error];
	XCTAssertNotNil(checkpoint, @"%@", error);
	XCTAssertEqualObjects(checkpoint.tensorNames, (@[ @"conv.bias", @"conv.weight" ]));
	NFKMLXTorchTensorInfo *info = [checkpoint infoForTensor:@"conv.weight"];
	XCTAssertEqualObjects(info.shape, (@[ @2, @2 ]));
	XCTAssertEqual(info.scalarType, NFKMLXTorchScalarTypeFloat32);

	// Convert on device: the output is what the model's Tools converter produces, and every
	// weightsURL: factory reads it. Or skip this step — the model loaders sniff a .pth's bytes and
	// read it directly through the same reader.
	NSURL *converted = [[url URLByDeletingPathExtension] URLByAppendingPathExtension:@"safetensors"];
	XCTAssertTrue([checkpoint writeSafetensorsToURL:converted error:&error], @"%@", error);
	[NSFileManager.defaultManager removeItemAtURL:url error:nil];
	[NSFileManager.defaultManager removeItemAtURL:converted error:nil];
}

// Docs/examples.md: An Objective-C caller configures every MLX generation option through request
// parameters — parity with the Swift NFKMLXGenerationOptions struct.
- (void)testObjectiveCGivesALocalModelALocalTool
{
	// Docs/examples.md: Models as tools, on device. The model is any MLX language backend; the tool is
	// any backend, here a speech generator's stand-in.
	//   id<NFKInferenceBackend> qwen = [NFKMLXHybridLanguage backendWithDirectoryURL:qwen35Directory error:&error];
	XCTAssertTrue([NFKMLXHybridLanguage respondsToSelector:@selector(backendWithDirectoryURL:error:)]);
	id<NFKInferenceBackend> speech = [[NFKPassthroughBackend alloc] init];
	NFKBackendTool *speak = [NFKBackendTool toolWithBackend:speech name:@"speak" outputModality:NFKModalityAudio
													purpose:@"the user asks to hear the answer"];
	XCTAssertTrue([speak.toolDescription containsString:@"goes to the application"]);

	// The release's template states the call syntax; a request can name it instead.
	XCTAssertEqualObjects([NFKMLXToolCallFormat detectedInChatTemplate:@"{{- '<|tool_call>call:' + function['name'] }}"],
						  NFKMLXToolCallFormat.gemma);
	NFKInferenceRequest *request = [[NFKInferenceRequest alloc]
		initWithInputs:@{ NFKInputPrompt: @"Read me the forecast." }
		parameters:@{ NFKMLXGenerationParameterKey.toolCallFormat: NFKMLXToolCallFormat.qwenXML.name }];
	XCTAssertEqualObjects(request.parameters[NFKMLXGenerationParameterKey.toolCallFormat], @"qwen-xml");
}

- (void)testObjectiveCAsksForReasoningAndReadsWhatTheTurnCost
{
	// A reasoning model's chain comes back apart from its answer, and the level it thinks at is a
	// core key. Both reach the model through the release's own chat template, which is why it is
	// read from the directory and passed with the request.
	//   NSString *template = [NFKMLXLanguage chatTemplateInDirectory:releaseDirectory];
	XCTAssertTrue([NFKMLXLanguage respondsToSelector:@selector(chatTemplateInDirectory:)]);

	NSString *template = @"{%- if enable_thinking is defined and enable_thinking is false %}"
						 @"{{- '<think>\n\n</think>\n\n' }}{%- endif %}";
	NFKInferenceRequest *request = [[NFKInferenceRequest alloc]
		initWithInputs:@{ NFKInputMessages: @[ @{ @"role": @"user", @"content": @"Why is the sky blue?" } ] }
		parameters:@{ NFKMLXGenerationParameterKey.chatTemplate: template,
					  NFKParameterReasoningEffort: NFKReasoningEffortDeep }];
	XCTAssertEqualObjects(request.parameters[NFKParameterReasoningEffort], @"deep");

	// The markers come from that template. A caller who renders its own prompt names them instead,
	// by preset or by the markers themselves.
	XCTAssertEqualObjects([NFKMLXReasoningFormat detectedInChatTemplate:template],
						  NFKMLXReasoningFormat.thinkTags);
	NFKInferenceRequest *stated = [[NFKInferenceRequest alloc]
		initWithInputs:@{ NFKInputPrompt: @"Why is the sky blue?" }
		parameters:@{ NFKMLXGenerationParameterKey.reasoningFormat: @"think" }];
	XCTAssertEqualObjects(stated.parameters[NFKMLXGenerationParameterKey.reasoningFormat], @"think");

	NFKMLXReasoningFormat *harmony = NFKMLXReasoningFormat.harmonyChannels;
	XCTAssertEqualObjects(harmony.opening, @"<|channel|>analysis<|message|>");
	XCTAssertGreaterThan(harmony.answerPrefix.length, 0, @"the answer opens its own channel");

	// What comes back: the answer under NFKOutputText, the chain under NFKOutputReasoning, and the
	// counts under NFKOutputUsage. A count the runtime cannot know is absent rather than zero.
	NFKInferenceResult *result = [NFKInferenceResult resultWithOutputs:@{
		NFKOutputText: @"Shorter wavelengths scatter more.",
		NFKOutputReasoning: @"Rayleigh scattering goes as the inverse fourth power.",
		NFKOutputUsage: @{ NFKUsageInputTokens: @19, NFKUsageCachedTokens: @0,
						   NFKUsageOutputTokens: @156, NFKUsageReasoningTokens: @147 } }];
	NSDictionary *usage = [result outputForKey:NFKOutputUsage];
	XCTAssertEqualObjects(usage[NFKUsageReasoningTokens], @147);
	XCTAssertGreaterThan([[result outputForKey:NFKOutputReasoning] length], 0);
}

- (void)testObjectiveCConfiguresGenerationThroughRequestParameters
{
	NFKInferenceRequest *request = [[NFKInferenceRequest alloc]
		initWithInputs:@{ NFKInputPrompt: @"Explain diffraction in one sentence." }
		parameters:@{
			NFKParameterTemperature: @0.7,
			NFKMLXGenerationParameterKey.contextWindow: @4096,
			NFKMLXGenerationParameterKey.cacheQuantizationBits: @8,
			NFKMLXGenerationParameterKey.cacheQuantizationGroupSize: @64,
			NFKMLXGenerationParameterKey.prefillChunkSize: @512,
			NFKMLXGenerationParameterKey.chatTemplate: @"chatml",
		}];
	// The keys are ordinary NSString constants the request carries; with a downloaded release,
	// runInferenceForRequest: reads them the same way it reads NFKParameterTemperature.
	XCTAssertEqualObjects(request.parameters[NFKMLXGenerationParameterKey.cacheQuantizationBits], @8);
	XCTAssertEqualObjects(request.parameters[NFKMLXGenerationParameterKey.chatTemplate], @"chatml");
	XCTAssertGreaterThan(NFKMLXGenerationParameterKey.contextWindow.length, 0);

	// A chatTemplate string carrying Jinja delimiters is the release's own chat_template, rendered
	// faithfully (the Swift NFKMLXChatTemplate.jinja case). This is the ObjC path to that renderer.
	NSString *template = @"{%- for m in messages %}{{- '<|im_start|>' + m.role + '\n' + m.content + "
	                     @"'<|im_end|>\n' }}{%- endfor %}{%- if add_generation_prompt %}"
	                     @"{{- '<|im_start|>assistant\n' }}{%- endif %}";
	NFKInferenceRequest *chat = [[NFKInferenceRequest alloc]
		initWithInputs:@{ NFKInputMessages: @[ @{ @"role": @"user", @"content": @"Hi" } ] }
		parameters:@{ NFKMLXGenerationParameterKey.chatTemplate: template }];
	XCTAssertTrue([chat.parameters[NFKMLXGenerationParameterKey.chatTemplate] containsString:@"{%-"]);

	// The backend itself is built from a downloaded release directory through the @objc factory:
	//   NFKInferenceBackend *llm = [NFKMLXLanguage backendWithDirectoryURL:dir error:&error];
	// which reads config.json, the tokenizer, and the shards. Verify the selector is reachable.
	XCTAssertTrue([NFKMLXLanguage respondsToSelector:@selector(backendWithDirectoryURL:error:)]);

	// A mixture's routed experts can stay in the release and be read as the router reaches them.
	// NFKMLXResidencyPaged pages them; NFKMLXResidencyAutomatic, the plain factory's choice, pages only
	// where the release is known not to fit whole. The backend reports the placement:
	//   id<NFKInferenceBackend> llm = [NFKMLXLanguage backendWithDirectoryURL:dir
	//                                                               residency:NFKMLXResidencyPaged error:&error];
	//   BOOL pages = ((NFKMLXLanguageBackend *)llm).pagesExperts;
	XCTAssertTrue([NFKMLXLanguage respondsToSelector:@selector(backendWithDirectoryURL:residency:error:)]);
	XCTAssertTrue([NFKMLXLanguageBackend instancesRespondToSelector:@selector(pagesExperts)]);
	// A paged backend's store is reachable: its cache budget can change between requests, and its
	// counters report what the router read.
	//   NFKMLXExpertStore *store = ((NFKMLXLanguageBackend *)llm).expertStore;
	//   store.cacheByteBudget = 8LL << 30;
	XCTAssertTrue([NFKMLXLanguageBackend instancesRespondToSelector:@selector(expertStore)]);
	XCTAssertTrue([NFKMLXGemmaBackend instancesRespondToSelector:@selector(expertStore)]);
	NFKMLXExpertStore *store = [[NFKMLXExpertStore alloc] initWithCacheByteBudget:1 << 20];
	store.cacheByteBudget = 0;
	XCTAssertEqual(store.cacheByteBudget, 0);
	XCTAssertEqual(store.expertCount, 0);
	XCTAssertEqual(store.materializeCount, 0);
	XCTAssertEqual(store.cacheHitCount, 0);
	XCTAssertEqual(store.heldBytes + store.mappedBytes + store.cachedBytes, 0);
	[store clearCache];
	XCTAssertNotEqual(NFKMLXResidencyPaged, NFKMLXResidencyStaged);

	// A dense release larger than the working set streams the decoder layers it cannot hold, reading
	// each from the release in its turn on every pass. NFKMLXResidencyAutomatic streams only where the
	// release does not fit whole; the release's own precision halves what a pass reads from a 16-bit one:
	//   id<NFKInferenceBackend> qwen = [NFKMLXLanguage backendWithDirectoryURL:releaseDirectory
	//                                                                precision:NFKMLXWeightPrecisionCheckpoint
	//                                                                residency:NFKMLXResidencyAutomatic error:&error];
	//   NSLog(@"%ld layers streamed", (long)((NFKMLXLanguageBackend *)qwen).streamedLayerCount);
	// Qwen3-VL and Pixtral take the same choice for their decoders.
	XCTAssertTrue([NFKMLXLanguage respondsToSelector:@selector(backendWithDirectoryURL:precision:residency:error:)]);
	XCTAssertTrue([NFKMLXLanguageBackend instancesRespondToSelector:@selector(streamedLayerCount)]);
	XCTAssertTrue([NFKMLXLanguageBackend instancesRespondToSelector:@selector(streamedBytesPerPass)]);
	XCTAssertTrue([NFKMLXQwen3VL respondsToSelector:@selector(backendWithDirectoryURL:precision:residency:error:)]);
	XCTAssertTrue([NFKMLXQwen3VL respondsToSelector:@selector(modelWithDirectoryURL:precision:residency:error:)]);
	XCTAssertTrue([NFKMLXQwen3VL instancesRespondToSelector:@selector(streamedLayerCount)]);
	XCTAssertTrue([NFKMLXPixtral respondsToSelector:@selector(backendWithDirectoryURL:precision:residency:error:)]);
	XCTAssertTrue([NFKMLXPixtral respondsToSelector:@selector(modelWithDirectoryURL:precision:residency:error:)]);
	XCTAssertTrue([NFKMLXPixtral instancesRespondToSelector:@selector(streamedLayerCount)]);
	// The decoders without a key-value cache take the same choice: Qwen3.5 and Qwen3.8 (the 27B streams on a
	// 32 GB machine) and Codestral Mamba.
	XCTAssertTrue([NFKMLXHybridLanguage respondsToSelector:@selector(backendWithDirectoryURL:precision:residency:error:)]);
	XCTAssertTrue([NFKMLXDecoderBackend instancesRespondToSelector:@selector(streamedLayerCount)]);
	XCTAssertTrue([NFKMLXMamba respondsToSelector:@selector(mambaBackendWithDirectoryURL:precision:residency:error:)]);
	XCTAssertTrue([NFKMLXMambaBackend instancesRespondToSelector:@selector(streamedLayerCount)]);

	// A GGUF release — the dominant quantized-model format — builds from one file through the native
	// reader, which turns its metadata into a configuration, remaps and dequantizes its tensors, and
	// rebuilds its embedded tokenizer:
	//   NFKInferenceBackend *llm = [NFKMLXLanguage backendWithGGUFURL:ggufURL error:&error];
	XCTAssertTrue([NFKMLXLanguage respondsToSelector:@selector(backendWithGGUFURL:error:)]);

	// The Gemma 4 decoders (E2B/E4B, the 26B-A4B mixture, the 12B unified) generate text through their
	// own backend, dispatched from the release's config model type:
	//   NFKInferenceBackend *gemma = [NFKMLXGemmaLanguage gemmaBackendWithDirectoryURL:dir error:&error];
	XCTAssertTrue([NFKMLXGemmaLanguage respondsToSelector:@selector(gemmaBackendWithDirectoryURL:error:)]);
	// The 26B-A4B mixture pages its routed experts the same way:
	//   [NFKMLXGemmaLanguage gemmaBackendWithDirectoryURL:dir residency:NFKMLXResidencyPaged error:&error];
	XCTAssertTrue([NFKMLXGemmaLanguage respondsToSelector:@selector(gemmaBackendWithDirectoryURL:residency:error:)]);
	XCTAssertTrue([NFKMLXGemmaBackend instancesRespondToSelector:@selector(pagesExperts)]);

	// Gemma 4's picture and clip backend takes pictures under NFKInputImage and NFKInputImages, and the most
	// soft tokens each takes under NFKMLXGenerationParameterKey.imageTokenBudget (70, 140, 280, 560, or 1120):
	//   id<NFKInferenceBackend> gemma4 = [NFKMLXGemmaLanguage gemmaMultimodalBackendWithDirectoryURL:dir
	//                                                                                     residency:NFKMLXResidencyAutomatic
	//                                                                                         error:&error];
	NFKInferenceRequest *budgeted = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Compare them." }
		parameters:@{ NFKMLXGenerationParameterKey.imageTokenBudget: @560 }];
	XCTAssertEqualObjects(budgeted.parameters[NFKMLXGenerationParameterKey.imageTokenBudget], @560);
	XCTAssertTrue([NFKMLXGemmaLanguage respondsToSelector:@selector(gemmaMultimodalBackendWithDirectoryURL:residency:error:)]);

	// A probe a Swift caller trained over Gemma 4's pooled soft tokens classifies pictures or recordings:
	//   NFKMLXGemma4MultimodalBackend *gemma4 = [NFKMLXGemmaLanguage gemmaMultimodalBackendWithDirectoryURL:dir error:&error];
	//   id<NFKInferenceBackend> sounds = [gemma4 audioProbeBackendWithProbeURL:probeURL labels:@[ @"speech", @"music" ] error:&error];
	XCTAssertTrue([NFKMLXGemma4MultimodalBackend instancesRespondToSelector:@selector(imageProbeBackendWithProbeURL:labels:error:)]);
	XCTAssertTrue([NFKMLXGemma4MultimodalBackend instancesRespondToSelector:@selector(audioProbeBackendWithProbeURL:labels:error:)]);
	XCTAssertTrue([NFKMLXGemma4MultimodalBackend instancesRespondToSelector:@selector(embeddingDimensions)]);

	// Gemma 3n is tri-modal and a separate architecture, so it has its own factory. The object form
	// answers about a picture; the backend takes NFKInputImage or NFKInputAudio beside the text:
	//   NFKMLXGemma3n *gemma = [NFKMLXGemma3n gemma3nWithDirectoryURL:dir error:&error];
	//   NSString *answer = [gemma answerForImage:cgImage question:@"Describe this image." error:&error];
	XCTAssertTrue([NFKMLXGemma3n respondsToSelector:@selector(gemma3nWithDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXGemma3n respondsToSelector:@selector(backendWithDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXGemma3n instancesRespondToSelector:@selector(answerForImage:question:error:)]);
	XCTAssertTrue([NFKMLXGemma3n instancesRespondToSelector:@selector(answerForQuestion:error:)]);

	// Phi-4-multimodal reads text, pictures, and speech. Its backend takes a conversation under
	// NFKInputMessages (or NFKInputPrompt), pictures under NFKInputImage and NFKInputImages, and clips
	// under NFKInputAudio and NFKInputAudios. The directory factory loads the decoder at the released
	// bfloat16; the precision form chooses, and the repo form downloads the release first:
	//   id<NFKInferenceBackend> phi = [NFKMLXPhi4MM backendWithDirectoryURL:dir
	//                                                             precision:NFKMLXWeightPrecisionFloat32
	//                                                                 error:&error];
	XCTAssertTrue([NFKMLXPhi4MM respondsToSelector:@selector(backendWithDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXPhi4MM respondsToSelector:@selector(backendWithRepo:revision:cacheDirectoryURL:precision:error:)]);
	XCTAssertTrue([NFKMLXPhi4MM respondsToSelector:
		@selector(backendWithRepo:revision:cacheDirectoryURL:precision:completionHandler:)]);
	XCTAssertEqualObjects(NFKMLXPhi4MM.releaseRepo, @"microsoft/Phi-4-multimodal-instruct");
	NSError *phiError = nil;
	id<NFKInferenceBackend> phi = [NFKMLXPhi4MM backendWithDirectoryURL:[NSURL fileURLWithPath:@"/nonexistent/phi4mm"]
															  precision:NFKMLXWeightPrecisionFloat32
																  error:&phiError];
	XCTAssertNil(phi, @"a directory without the release is refused");
	XCTAssertNotNil(phiError);

	// DeepSeek V4.1 Flash generates through its own cache, one token a step. The factory reads the
	// release's config.json and tokenizer.json and derives the collapsed token map its n-gram memory
	// addresses through, so a caller supplies the directory alone. The release is held as
	// NFKMLXResidencyAutomatic decides: resident where the decoded weights fit, paged where they do
	// not, and refused with the shortfall where even the paged decoder does not fit. The released 763B
	// decodes to 2.78 TiB of float parameters.
	//   NFKInferenceBackend *deepSeek = [NFKMLXDeepSeek deepSeekBackendWithDirectoryURL:dir error:&error];
	//   NFKInferenceBackend *held = [NFKMLXDeepSeek deepSeekBackendWithDirectoryURL:dir
	//                                                                      residency:NFKMLXResidencyResident
	//                                                                          error:&error];
	XCTAssertTrue([NFKMLXDeepSeek respondsToSelector:@selector(deepSeekBackendWithDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXDeepSeek respondsToSelector:@selector(deepSeekBackendWithDirectoryURL:residency:error:)]);
	XCTAssertEqualObjects(NFKMLXDeepSeek.deepSeekModelName, @"deepseek-v4.1-flash");

	// The paged factory holds the routed experts and the n-gram tables as the release stores them,
	// decoding an expert as the router reaches it and a table row as it is looked up, which is what
	// a machine smaller than the decoded weights needs. The second argument is what it keeps in
	// decoded experts; 0 decodes every expert on every chunk:
	//   NFKInferenceBackend *paged = [NFKMLXDeepSeek deepSeekPagedBackendWithDirectoryURL:dir
	//                                                                   expertCacheBytes:4 << 30
	//                                                                              error:&error];
	XCTAssertTrue([NFKMLXDeepSeek respondsToSelector:
		@selector(deepSeekPagedBackendWithDirectoryURL:expertCacheBytes:error:)]);

	// Every load choice sits on one options object. The residency decides the paging unless a preset
	// names it; the presets cross as an enum, because the Swift policy is a struct; mapped leaves the n-gram tables in the release and is the one to
	// start from on a machine the release does not fit as floats. Speculating also loads the
	// release's own draft stack, which a request then turns on with
	// NFKMLXGenerationParameterKey.draftTokens. A load computes in bf16, the release's own dtype,
	// and matches its inference code bit for bit; quantizesActivations adds that code's round
	// trips, and computesInFloat32 opts out of bf16 at twice the bytes each step reads:
	//   NFKMLXDeepSeekLoadOptions *options = [NFKMLXDeepSeekLoadOptions new];
	//   options.paging = NFKMLXDeepSeekPagingModeMapped;
	//   options.speculates = YES;
	//   options.quantizesActivations = YES;
	//   NFKInferenceBackend *fast = [NFKMLXDeepSeek deepSeekBackendWithDirectoryURL:dir
	//                                                                       options:options
	//                                                                         error:&error];
	XCTAssertTrue([NFKMLXDeepSeek respondsToSelector:
		@selector(deepSeekBackendWithDirectoryURL:options:error:)]);
	NFKMLXDeepSeekLoadOptions *options = [NFKMLXDeepSeekLoadOptions new];
	XCTAssertEqual(options.paging, NFKMLXDeepSeekPagingModeNone, @"no preset overrides the residency");
	XCTAssertEqual(options.residency, NFKMLXResidencyAutomatic, @"which holds the release as it fits");
	XCTAssertFalse(options.speculates || options.quantizesActivations || options.computesInFloat32,
		@"the defaults are the release's own bf16 arithmetic, unrounded, without the draft stack");
	NFKMLXDeepSeekPagingMode mode = NFKMLXDeepSeekPagingModeFullyMapped;
	XCTAssertNotEqual(mode, NFKMLXDeepSeekPagingModeNone);
	XCTAssertEqual(NFKMLXDeepSeek.defaultExpertCacheBytes, 4LL << 30);
}

// Docs/examples.md: A release larger than the machine is refused BEFORE any weight is read. The
// directory factory compares the release's stored bytes against Metal's working set; a sparse file
// whose logical size is four times that budget stands in for the release, costs nothing on disk,
// and is never opened.
- (void)testObjectiveCAReleaseLargerThanMemoryIsRefusedBeforeLoading
{
	// The working-set reading initializes MLX's device, which needs a Metal library MLX can find.
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}

	NSURL *release = [self makeTemporaryDirectory];
	[[self tinyConfigJSON] writeToURL:[release URLByAppendingPathComponent:@"config.json"] atomically:YES];
	NSURL *weights = [release URLByAppendingPathComponent:@"model.safetensors"];
	[NSData.data writeToURL:weights atomically:YES];
	NSFileHandle *handle = [NSFileHandle fileHandleForWritingToURL:weights error:NULL];
	unsigned long long oversized = (unsigned long long)NFKMLXGPU.recommendedWorkingSetSize * 4;
	XCTAssertTrue([handle truncateAtOffset:oversized error:NULL]);
	[handle closeFile];

	NSError *error = nil;
	NSDate *start = NSDate.date;
	id<NFKInferenceBackend> backend = [NFKMLXLanguage backendWithDirectoryURL:release error:&error];
	XCTAssertNil(backend);
	XCTAssertNotNil(error);
	XCTAssertTrue([error.localizedDescription containsString:@"working set"], @"%@", error);
	// The refusal is a comparison of file sizes, so it returns at once.
	XCTAssertLessThan(-start.timeIntervalSinceNow, 5.0);
	[NSFileManager.defaultManager removeItemAtURL:release error:NULL];
}

// Docs/examples.md: Bounding the cache from Objective-C. A tiny release is written on the fly — a
// config, a byte-level vocabulary, and random weights in a hand-written safetensors — so the whole
// path runs with no download: the directory factory builds it, and the request's contextWindow key
// caps how many positions the key-value cache retains while the run proceeds exactly as before.
- (void)testObjectiveCAContextWindowBoundsTheCache
{
	// Generation evaluates MLX arrays, which needs a Metal library MLX can find.
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}

	NSURL *release = [self makeTemporaryDirectory];
	[self writeTinyReleaseTo:release];

	NSError *error = nil;
	id<NFKInferenceBackend> llm = [NFKMLXLanguage backendWithDirectoryURL:release error:&error];
	XCTAssertNotNil(llm, @"%@", error);

	NFKInferenceRequest *request = [[NFKInferenceRequest alloc]
		initWithInputs:@{ NFKInputPrompt: @"hello hello hello" }
		parameters:@{
			NFKParameterMaxTokens: @12,
			NFKParameterTemperature: @0,
			NFKMLXGenerationParameterKey.contextWindow: @8,     // retain at most 8 positions
			NFKMLXGenerationParameterKey.prefillChunkSize: @4,  // and prefill the prompt in slices
		}];
	NFKInferenceResult *result = [llm runInferenceForRequest:request error:&error];
	XCTAssertNotNil(result, @"%@", error);
	// Random weights say nothing sensible; that a windowed run and an unbounded one both complete is
	// what the example shows. Within the window the two are token-identical.
	NFKInferenceRequest *unbounded = [[NFKInferenceRequest alloc]
		initWithInputs:@{ NFKInputPrompt: @"hello hello hello" }
		parameters:@{ NFKParameterMaxTokens: @2, NFKParameterTemperature: @0 }];
	NFKInferenceRequest *windowed = [[NFKInferenceRequest alloc]
		initWithInputs:@{ NFKInputPrompt: @"hello hello hello" }
		parameters:@{ NFKParameterMaxTokens: @2, NFKParameterTemperature: @0,
					  NFKMLXGenerationParameterKey.contextWindow: @64 }];
	XCTAssertEqualObjects([llm runInferenceForRequest:unbounded error:&error].text,
						  [llm runInferenceForRequest:windowed error:&error].text);
	[NSFileManager.defaultManager removeItemAtURL:release error:NULL];
}

// Docs/examples.md: Adapting Chronos-Bolt to your own series. The settings and the entry; a run reads a release, which the
// Swift tests cover.
- (void)testChronosFineTuneReachesObjectiveC
{
	NFKMLXChronosFineTuneOptions *options = [[NFKMLXChronosFineTuneOptions alloc] init];
	XCTAssertEqual(options.batchSize, 32);
	XCTAssertEqual(options.horizon, 64);
	XCTAssertEqual(options.trainable, NFKMLXChronosTrainableEverything);

	NFKTrainingRecipe *recipe = [NFKMLXTrainingEngine.sharedEngine recipesForModelIdentifier:@"chronos-bolt-base"].firstObject;
	XCTAssertEqualObjects(recipe.inputPorts.firstObject.key, NFKMLXForecastKey.series);
	XCTAssertEqualObjects([recipe settingWithKey:NFKMLXTrainingSettingKey.trainable].defaultValue, @"everything");

	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/chronos.safetensors"];
	NSURL *output = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	NSError *error = nil;
	XCTAssertNil([NFKMLXChronos fineTuneWithWeightsURL:absent series:@[] options:options outputURL:output error:&error]);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Teaching the pronunciation model a lexicon. The settings and the entry; a run needs a GPU, which the Swift
// tests cover.
- (void)testPronunciationTrainingReachesObjectiveC
{
	NFKMLXNeuralG2PFineTuneOptions *options = [[NFKMLXNeuralG2PFineTuneOptions alloc] init];
	XCTAssertEqual(options.steps, 20000);
	XCTAssertEqual(options.batchSize, 128);

	NFKTrainingRecipe *recipe = [NFKMLXTrainingEngine.sharedEngine recipeWithIdentifier:@"fastspeech2-voice/pronunciation"];
	XCTAssertEqualObjects(recipe.outputPorts.firstObject.key, NFKOutputText);

	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/lexicon.txt"];
	NSURL *output = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	NSArray<NSString *> *symbols = @[ @"<blank>", @"<unk>", @"K" ];
	NSError *error = nil;
	XCTAssertNil([NFKMLXNeuralG2P fineTuneWithWeightsURL:nil lexiconURL:absent phonemeSymbols:symbols
												 options:options outputURL:output error:&error]);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Teaching piano transcription your own piano. The settings, the MIDI reader, and the entry; a run reads the
// release, which the Swift tests cover.
- (void)testHFTTransformerFineTuneReachesObjectiveC
{
	NFKMLXHFTTransformerFineTuneOptions *options = [[NFKMLXHFTTransformerFineTuneOptions alloc] init];
	XCTAssertEqual(options.batchSize * options.accumulationSteps, 8);
	XCTAssertEqualWithAccuracy(options.learningRate, 1e-4f, 1e-10);
	XCTAssertEqualWithAccuracy(options.dropout, 0.1f, 1e-8);
	XCTAssertFalse(options.trainsDecoderOnly);

	NFKMIDINote *note = [[NFKMIDINote alloc] initWithPitch:60 startSeconds:0.5 endSeconds:1.0 velocity:80 program:0 percussion:NO
	                                             pitchBend:nil];
	NSData *file = [NFKMIDISequence sequenceWithNotes:@[note]].standardMIDIFileData;
	NSError *error = nil;
	NFKMIDISequence *played = [NFKMLXHFTTransformer soundingNotesFromStandardMIDIFileData:file error:&error];
	XCTAssertEqual(played.notes.count, 1u, @"%@", error);
	XCTAssertEqual(played.notes.firstObject.pitch, 60);

	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/hft.safetensors"];
	NSArray<NSURL *> *recordings = @[absent];
	NSArray<NFKMIDISequence *> *performances = @[played];
	XCTAssertNil([NFKMLXHFTTransformer fineTuneWithWeightsURL:absent audioURLs:recordings notes:@[] options:options outputURL:absent
	                                                    error:&error]);
	XCTAssertNotNil(error);
	XCTAssertNil([NFKMLXHFTTransformer fineTuneWithWeightsURL:absent audioURLs:recordings notes:performances options:options
	                                                outputURL:absent error:NULL]);
}

// Docs/examples.md: Fine-tuning SANA on your own pictures. The settings and the entry; a run reads a release, which the Swift
// tests cover.
- (void)testSANAFineTuneReachesObjectiveC
{
	NFKMLXSANAFineTuneOptions *options = [[NFKMLXSANAFineTuneOptions alloc] init];
	XCTAssertEqual(options.rank, 4);
	XCTAssertEqual(options.resolution, 1024);
	XCTAssertEqualWithAccuracy(options.learningRate, 1e-4f, 1e-10);
	XCTAssertEqualWithAccuracy(options.weightDecay, 1e-4f, 1e-10);
	XCTAssertEqual(options.accumulationSteps, 4);

	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/sana"];
	NSURL *output = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	NSArray<NSURL *> *adapters = @[absent];
	NSArray<NSNumber *> *strengths = @[@1];
	NSError *error = nil;
	XCTAssertNil([NFKMLXSANAGenerator fineTuneWithDirectoryURL:absent images:@[] captions:@[] options:options outputURL:output
	                                                     error:&error]);
	XCTAssertNotNil(error);
	XCTAssertNil([NFKMLXSANAGenerator backendWithDirectoryURL:absent residency:NFKMLXResidencyAutomatic adapterURLs:adapters
	                                                strengths:strengths error:NULL]);
}

// Docs/examples.md: Teaching the FastSpeech2 voice your own recordings. The settings and the entry; a run reads a release,
// which the Swift tests cover.
- (void)testFastSpeech2FineTuneReachesObjectiveC
{
	NFKMLXFastSpeech2FineTuneOptions *options = [[NFKMLXFastSpeech2FineTuneOptions alloc] init];
	XCTAssertEqual(options.accumulationSteps, 8);
	XCTAssertEqual(options.trainable, NFKMLXFastSpeech2TrainableEverything);
	XCTAssertEqual([NFKMLXFastSpeech2 frameCountForSampleCount:2560], 11);

	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/voice"];
	NFKAudioAsset *clip = [[NFKAudioAsset alloc] initWithFileURL:absent durationSeconds:1 sampleRate:22050 channelCount:1];
	NFKMLXFastSpeech2Recording *recording = [[NFKMLXFastSpeech2Recording alloc] initWithClip:clip phonemes:@[ @"HH" ]
																				   durations:@[ @86, @1 ] pitch:@[ @140 ]];
	NSURL *output = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	NSError *error = nil;
	XCTAssertNil([NFKMLXFastSpeech2 fineTuneWithAcousticURL:absent vocabularyURL:absent statisticsDirectoryURL:absent
												 recordings:@[ recording ] options:options outputURL:output error:&error]);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Teaching optical flow the motion in your own footage. The motion, the settings, and the entry; a run
// reads a release, which the Swift tests cover.
- (void)testRAFTFineTuneReachesObjectiveC
{
	float vectors[8] = { 1, 0, 1, 0, 1, 0, 1, 0 };
	NSData *bytes = [NSData dataWithBytes:vectors length:sizeof(vectors)];
	NSError *error = nil;
	NFKMLXFlowField *motion = [[NFKMLXFlowField alloc] initWithWidth:2 height:2 vectors:bytes validity:nil error:&error];
	XCTAssertEqual(motion.width, 2);
	XCTAssertEqualObjects(motion.vectors, bytes);
	XCTAssertNil([[NFKMLXFlowField alloc] initWithWidth:3 height:2 vectors:bytes validity:nil error:&error]);
	XCTAssertNotNil(error);

	NFKMLXRAFTFineTuneOptions *options = [[NFKMLXRAFTFineTuneOptions alloc] init];
	XCTAssertEqual(options.stage, NFKMLXRAFTStageSintel);
	XCTAssertEqual(options.trainable, NFKMLXRAFTTrainableEverything);
	XCTAssertEqual(options.width % 8, 0);

	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/raft.safetensors"];
	NSURL *output = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	error = nil;
	XCTAssertNil([NFKMLXRAFT fineTuneWithWeightsURL:absent firstFrames:@[] secondFrames:@[] flows:@[] options:options outputURL:output error:&error]);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Teaching video matting your own subjects. The footage, the settings, and the entry; a run reads a
// release, which the Swift tests cover.
- (void)testVideoMattingFineTuneReachesObjectiveC
{
	NSError *error = nil;
	XCTAssertNil([[NFKMLXRVMFootage alloc] initWithForegrounds:@[] mattes:@[] backgrounds:@[] error:&error]);
	XCTAssertNotNil(error);
	error = nil;
	XCTAssertNil([[NFKMLXRVMFootage alloc] initWithFrames:@[] masks:@[] error:&error]);
	XCTAssertNotNil(error);

	NFKMLXRVMFineTuneOptions *options = [[NFKMLXRVMFineTuneOptions alloc] init];
	XCTAssertEqual(options.stage, NFKMLXRVMStageRefinement);
	XCTAssertEqual(options.trainable, NFKMLXRVMTrainableEverything);
	XCTAssertGreaterThan(options.length, 1);

	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/rvm.safetensors"];
	NSURL *output = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	error = nil;
	XCTAssertNil([NFKMLXRVM fineTuneWithVariant:NFKMLXRVMVariantMobileNetV3 weightsURL:absent footage:@[] options:options outputURL:output error:&error]);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Text embeddings from Objective-C. The directory factory builds Qwen3-Embedding
// from a release; a tiny release written on the fly runs the whole path with no download. The prompt
// embeds to one L2-normalized vector under NFKOutputEmbedding, and outputDimensions truncates it.
- (void)testObjectiveCEmbedsTextThroughTheDirectoryFactory
{
	// Embedding evaluates MLX arrays, which needs a Metal library MLX can find.
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}

	NSURL *release = [self makeTemporaryDirectory];
	[self writeTinyReleaseTo:release];

	NSError *error = nil;
	id<NFKInferenceBackend> embedder = [NFKMLXQwen3Embedding backendWithDirectoryURL:release error:&error];
	XCTAssertNotNil(embedder, @"%@", error);
	XCTAssertEqualObjects(embedder.backendIdentifier, @"qwen3-embedding-0.6b");

	NSString *query = [NFKMLXQwen3Embedding instructWithTask:@"Retrieve passages that answer the query"
													  query:@"hello"];
	XCTAssertTrue([query hasPrefix:@"Instruct: "]);
	NFKInferenceResult *result = [embedder runInferenceForRequest:
		[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: query }]
										 error:&error];
	XCTAssertNotNil(result, @"%@", error);
	XCTAssertEqual(result.embedding.count, 64u, @"the tiny backbone's hidden width");

	// A Matryoshka width truncates each embedding before normalizing.
	id<NFKInferenceBackend> narrow = [NFKMLXQwen3Embedding backendWithDirectoryURL:release
																 outputDimensions:16 error:&error];
	XCTAssertNotNil(narrow, @"%@", error);
	NFKInferenceResult *shortResult = [narrow runInferenceForRequest:
		[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hello" }] error:&error];
	XCTAssertEqual(shortResult.embedding.count, 16u, @"truncated to the requested width");

	[NSFileManager.defaultManager removeItemAtURL:release error:NULL];
}

// Docs/examples.md: EmbeddingGemma from Objective-C. The directory factory reads the backbone, the two
// Dense projections, and Gemma's tokenizer.json; a query carries a task prompt and a document another.
// The full run needs the release (its Gemma 3 layout differs from the decoder's), so this pins the
// Objective-C entry points and the prompt format the model is trained on.
- (void)testObjectiveCEmbeddingGemmaEntryPoints
{
	// The directory factory initializes MLX before it reports the missing release, which needs a Metal
	// library MLX can find.
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}

	XCTAssertTrue([NFKMLXEmbeddingGemma respondsToSelector:@selector(backendWithDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXEmbeddingGemma respondsToSelector:@selector(backendWithDirectoryURL:outputDimensions:error:)]);
	XCTAssertEqualObjects([NFKMLXEmbeddingGemma query:@"What is the capital of France?"],
						  @"task: search result | query: What is the capital of France?");
	XCTAssertEqualObjects([NFKMLXEmbeddingGemma document:@"Paris is the capital of France."],
						  @"title: none | text: Paris is the capital of France.");

	// A missing release surfaces the entry point and its error rather than a vector.
	NSError *error = nil;
	id<NFKInferenceBackend> backend =
		[NFKMLXEmbeddingGemma backendWithDirectoryURL:[NSURL fileURLWithPath:@"/nonexistent/embeddinggemma"]
											    error:&error];
	XCTAssertNil(backend);
	XCTAssertNotNil(error);
}

// Docs/examples.md: A ModernBERT reranker from Objective-C. reranker.scoresForQuery:documents: and
// rankedIndicesForQuery:documents: score a query against candidates and order them. The full run needs
// the release directory (weights + tokenizer.json), so this pins the entry points.
- (void)testObjectiveCModernBERTRerankerEntryPoints
{
	// The directory factory initializes MLX before it reports the missing release, which needs a Metal
	// library MLX can find.
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}

	XCTAssertTrue([NFKMLXModernBERTReranker respondsToSelector:@selector(rerankerWithDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXModernBERTReranker instancesRespondToSelector:@selector(scoreForQuery:document:)]);
	XCTAssertTrue([NFKMLXModernBERTReranker instancesRespondToSelector:@selector(scoresForQuery:documents:)]);
	XCTAssertTrue([NFKMLXModernBERTReranker instancesRespondToSelector:@selector(rankedIndicesForQuery:documents:)]);

	NSError *error = nil;
	NFKMLXModernBERTReranker *reranker =
		[NFKMLXModernBERTReranker rerankerWithDirectoryURL:[NSURL fileURLWithPath:@"/nonexistent/reranker"]
													 error:&error];
	XCTAssertNil(reranker);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Laya (typed decisions) from Objective-C. layaWithDirectoryURL:error: loads a
// variant directory, answersForState:questions: answers NFKDecisionQuestions with NFKDecisionAnswers,
// backendWithDirectoryURL:error: wraps it as a backend, and layaWithDirectoryURL:weightsURL:error:
// installs a fine-tuned file. The full run needs the release, so this pins the entry points.
- (void)testObjectiveCLayaEntryPoints
{
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}

	XCTAssertTrue([NFKMLXLaya respondsToSelector:@selector(layaWithDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXLaya respondsToSelector:@selector(layaWithDirectoryURL:weightsURL:error:)]);
	XCTAssertTrue([NFKMLXLaya respondsToSelector:@selector(backendWithDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXLaya instancesRespondToSelector:@selector(answersForState:questions:)]);
	XCTAssertTrue([NFKMLXLaya instancesRespondToSelector:@selector(answerForState:question:)]);
	XCTAssertTrue([NFKMLXLaya instancesRespondToSelector:@selector(makeBackend)]);
	XCTAssertEqualObjects(NFKMLXLaya.modelName, @"laya");

	NSError *error = nil;
	NFKMLXLaya *laya = [NFKMLXLaya layaWithDirectoryURL:[NSURL fileURLWithPath:@"/nonexistent/laya"] error:&error];
	XCTAssertNil(laya);
	XCTAssertNotNil(error);
}

// Docs/examples.md: downloading and setting up Laya from Objective-C. layaWithVariant:revision:
// cacheDirectoryURL:error: downloads a variant's five files into the hub cache and builds the model;
// the completion-handler forms do the same on a background queue. The download needs the network, so
// this pins the entry points and the files each variant names.
- (void)testObjectiveCLayaDownloadEntryPoints
{
	XCTAssertEqualObjects(NFKMLXLaya.repository, @"convaiinnovations/laya");
	XCTAssertEqual(NFKMLXLaya.measuredRevision.length, 40u);
	NSArray<NSString *> *files = [NFKMLXLaya releaseFilesForVariant:NFKMLXLayaVariantTypedDecisions];
	XCTAssertEqual(files.count, 5u);
	XCTAssertTrue([files containsObject:@"typed-decisions/model.safetensors"]);
	XCTAssertTrue([[NFKMLXLaya releaseFilesForVariant:NFKMLXLayaVariantRoot] containsObject:@"model.safetensors"]);

	XCTAssertTrue([NFKMLXLaya respondsToSelector:@selector(downloadVariant:revision:cacheDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXLaya respondsToSelector:@selector(downloadVariant:revision:cacheDirectoryURL:completionHandler:)]);
	XCTAssertTrue([NFKMLXLaya respondsToSelector:@selector(layaWithVariant:revision:cacheDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXLaya respondsToSelector:@selector(layaWithVariant:revision:cacheDirectoryURL:completionHandler:)]);
	XCTAssertTrue([NFKMLXLaya respondsToSelector:@selector(backendWithVariant:revision:cacheDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXLaya respondsToSelector:@selector(backendWithVariant:revision:cacheDirectoryURL:completionHandler:)]);

	// With the network (off the render thread), see below:
	// NFKMLXLaya *laya = [NFKMLXLaya layaWithVariant:NFKMLXLayaVariantTypedDecisions
	//                                       revision:NFKMLXLaya.measuredRevision
	//                              cacheDirectoryURL:nil
	//                                          error:&error];
}

// Docs/examples.md: the community Jev reproductions from Objective-C. open-jev-deberta builds from its
// release directory or downloads it (openJevWithRevision:cacheDirectoryURL:error:); Open-Jev downloads a
// release and the base revision it names (openJevWithVariant:revision:cacheDirectoryURL:error:). Both
// answer NFKDecisionQuestions and run behind NFKMLXDecisionBackend. The releases need the network, so
// this pins the entry points.
- (void)testObjectiveCCommunityJevReproductionEntryPoints
{
	XCTAssertEqualObjects(NFKMLXOpenJevDeBERTa.repository, @"com-kotobalabs/open-jev-deberta-v3-large");
	XCTAssertTrue([NFKMLXOpenJevDeBERTa.releaseFiles containsObject:@"spm.model"]);
	XCTAssertTrue([NFKMLXOpenJevDeBERTa respondsToSelector:@selector(openJevWithDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXOpenJevDeBERTa respondsToSelector:@selector(openJevWithDirectoryURL:weightsURL:error:)]);
	XCTAssertTrue([NFKMLXOpenJevDeBERTa respondsToSelector:@selector(openJevWithRevision:cacheDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXOpenJevDeBERTa respondsToSelector:@selector(openJevWithRevision:cacheDirectoryURL:completionHandler:)]);
	XCTAssertTrue([NFKMLXOpenJevDeBERTa respondsToSelector:@selector(backendWithRevision:cacheDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXOpenJevDeBERTa respondsToSelector:@selector(downloadRevision:cacheDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXOpenJevDeBERTa instancesRespondToSelector:@selector(answersForState:questions:error:)]);
	XCTAssertTrue([NFKMLXOpenJevDeBERTa instancesRespondToSelector:@selector(answersForState:questionList:error:)]);

	XCTAssertTrue([NFKMLXOpenJev respondsToSelector:@selector(openJevWithCheckpointDirectoryURL:baseDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXOpenJev respondsToSelector:@selector(openJevWithCheckpointDirectoryURL:baseDirectoryURL:precision:error:)]);
	XCTAssertTrue([NFKMLXOpenJev respondsToSelector:@selector(openJevWithVariant:revision:cacheDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXOpenJev respondsToSelector:@selector(openJevWithVariant:revision:cacheDirectoryURL:completionHandler:)]);
	XCTAssertTrue([NFKMLXOpenJev respondsToSelector:@selector(backendWithVariant:revision:cacheDirectoryURL:error:)]);
	// Open-Jev 27B's base (about 52 GB) streams the decoder layers past the working set; the adapter and the
	// head stay held:
	//   NFKMLXDecisionBackend *jev = [NFKMLXOpenJev backendWithVariant:NFKMLXOpenJevVariantTwentySevenB revision:nil
	//                                                cacheDirectoryURL:nil precision:NFKMLXWeightPrecisionCheckpoint
	//                                                        residency:NFKMLXResidencyAutomatic error:&error];
	XCTAssertTrue([NFKMLXOpenJev respondsToSelector:@selector(backendWithVariant:revision:cacheDirectoryURL:precision:residency:error:)]);
	XCTAssertTrue([NFKMLXOpenJev respondsToSelector:@selector(backendWithVariant:revision:cacheDirectoryURL:precision:residency:completionHandler:)]);
	XCTAssertTrue([NFKMLXOpenJev respondsToSelector:@selector(openJevWithCheckpointDirectoryURL:baseDirectoryURL:precision:residency:error:)]);
	XCTAssertTrue([NFKMLXOpenJev respondsToSelector:@selector(backendWithCheckpointDirectoryURL:baseDirectoryURL:precision:residency:error:)]);
	XCTAssertTrue([NFKMLXOpenJev respondsToSelector:@selector(downloadVariant:revision:cacheDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXOpenJev instancesRespondToSelector:@selector(answersForState:questions:error:)]);
	XCTAssertTrue([NFKMLXOpenJev instancesRespondToSelector:@selector(answerForState:question:error:)]);
	XCTAssertTrue([NFKMLXOpenJev instancesRespondToSelector:@selector(saveToDirectoryURL:error:)]);
	XCTAssertEqual(NFKMLXOpenJevVariantTwentySevenB, 2);

	NSError *error = nil;
	XCTAssertNil([NFKMLXOpenJevDeBERTa openJevWithDirectoryURL:[NSURL fileURLWithPath:@"/nonexistent/ojd"] error:&error]);
	XCTAssertNotNil(error);

	// With the network (off the render thread):
	// NFKMLXOpenJev *model = [NFKMLXOpenJev openJevWithVariant:NFKMLXOpenJevVariantTwoB revision:nil
	//                                        cacheDirectoryURL:nil error:&error];
	// NSDictionary<NSString *, NFKDecisionAnswer *> *answers = [model answersForState:record questions:questions error:&error];
}

// Docs/examples.md: pplx-decider from Objective-C. deciderWithDirectoryURL:error: builds a release at its
// published bfloat16, deciderWithDirectoryURL:quantizationBits:error: packs the decoder as it loads (the
// 27B at 4 bits fits 32 GB), and deciderWithVariant:revision:cacheDirectoryURL:quantizationBits:error:
// downloads a release first. Every question of a request shares one pass. A fine-tuned adapter reloads
// over its release through deciderWithDirectoryURL:adapterDirectoryURL:precision:error:. The releases
// need the network, so this pins the entry points.
- (void)testObjectiveCPplxDeciderEntryPoints
{
	XCTAssertEqual(NFKMLXPplxDeciderVariantFlash, 0);
	XCTAssertEqual(NFKMLXPplxDeciderVariantTwentySevenB, 1);
	XCTAssertTrue([NFKMLXPplxDecider.requiredFiles containsObject:@"readout.safetensors"]);
	XCTAssertTrue([NFKMLXPplxDecider respondsToSelector:@selector(deciderWithDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXPplxDecider respondsToSelector:@selector(deciderWithDirectoryURL:precision:error:)]);
	XCTAssertTrue([NFKMLXPplxDecider respondsToSelector:@selector(deciderWithDirectoryURL:quantizationBits:error:)]);
	XCTAssertTrue([NFKMLXPplxDecider respondsToSelector:@selector(deciderWithDirectoryURL:adapterDirectoryURL:precision:error:)]);
	XCTAssertTrue([NFKMLXPplxDecider respondsToSelector:@selector(backendWithDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXPplxDecider respondsToSelector:@selector(backendWithDirectoryURL:precision:quantizationBits:error:)]);
	XCTAssertTrue([NFKMLXPplxDecider respondsToSelector:@selector(downloadVariant:revision:cacheDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXPplxDecider respondsToSelector:@selector(deciderWithVariant:revision:cacheDirectoryURL:quantizationBits:error:)]);
	XCTAssertTrue([NFKMLXPplxDecider respondsToSelector:@selector(deciderWithVariant:revision:cacheDirectoryURL:quantizationBits:completionHandler:)]);
	XCTAssertTrue([NFKMLXPplxDecider respondsToSelector:@selector(backendWithVariant:revision:cacheDirectoryURL:quantizationBits:error:)]);
	XCTAssertTrue([NFKMLXPplxDecider respondsToSelector:@selector(backendWithVariant:revision:cacheDirectoryURL:quantizationBits:completionHandler:)]);
	XCTAssertTrue([NFKMLXPplxDecider instancesRespondToSelector:@selector(answersForState:questions:error:)]);
	XCTAssertTrue([NFKMLXPplxDecider instancesRespondToSelector:@selector(answerForState:question:error:)]);
	XCTAssertTrue([NFKMLXPplxDecider instancesRespondToSelector:@selector(saveAdapterToDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXPplxDecider instancesRespondToSelector:@selector(setTemperature:)]);

	NSError *error = nil;
	XCTAssertNil([NFKMLXPplxDecider deciderWithDirectoryURL:[NSURL fileURLWithPath:@"/nonexistent/pplx"] error:&error]);
	XCTAssertNotNil(error);

	// With the network (off the render thread):
	// NFKMLXPplxDecider *decider = [NFKMLXPplxDecider deciderWithVariant:NFKMLXPplxDeciderVariantFlash revision:nil
	//                                                  cacheDirectoryURL:nil quantizationBits:0 error:&error];
	// NSDictionary<NSString *, NFKDecisionAnswer *> *answers = [decider answersForState:ticket questions:questions error:&error];
}

// Docs/examples.md: downloading a release from Objective-C. Every model that builds from a release
// directory also downloads one: the directory factory's selector with `DirectoryURL:` replaced by
// `Repo:revision:cacheDirectoryURL:`, and a `completionHandler:` peer. The downloads need the
// network, so this pins that each pair is reachable from Objective-C.
- (void)testObjectiveCReachesEveryReleaseDownload
{
	NSArray<NSArray *> *factories = @[
		@[ NFKMLXLanguage.class, @"backendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXLanguage.class, @"backendWithRepo:revision:draftRepo:draftRevision:cacheDirectoryURL:error:" ],
		@[ NFKMLXGemmaLanguage.class, @"gemmaBackendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXGemma3.class, @"gemma3WithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXGemma3.class, @"backendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXGemma3n.class, @"gemma3nWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXGemma3n.class, @"backendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXGraniteHybrid.class, @"graniteBackendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXNemotronH.class, @"nemotronBackendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXMamba.class, @"mambaBackendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXSmolVLM.class, @"smolVLMWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXQwen3VL.class, @"modelWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXPixtral.class, @"modelWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXFlorence2.class, @"backendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXSa2VA.class, @"backendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXTrOCR.class, @"backendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXTableTransformer.class, @"backendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXVJEPA2.class, @"backendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXQwen3Embedding.class, @"backendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXQwen3Embedding.class, @"backendWithRepo:revision:cacheDirectoryURL:outputDimensions:error:" ],
		@[ NFKMLXEmbeddingGemma.class, @"backendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXEmbeddingGemma.class, @"backendWithRepo:revision:cacheDirectoryURL:outputDimensions:error:" ],
		@[ NFKMLXModernBERTReranker.class, @"rerankerWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXQwen3VLEmbedder.class, @"embedderWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXQwen3VLEmbedder.class, @"backendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXQwen3VLReranker.class, @"rerankerWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXParakeet.class, @"backendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXNemotronASR.class, @"backendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXCanary.class, @"backendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXGraniteSpeech.class, @"graniteSpeechBackendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXVoxtral.class, @"voxtralBackendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXPhi4MM.class, @"backendWithRepo:revision:cacheDirectoryURL:precision:error:" ],
		@[ NFKMLXKokoro.class, @"kokoroBackendWithRepo:revision:cacheDirectoryURL:voiceName:error:" ],
		@[ NFKMLXChatterbox.class, @"chatterboxBackendWithRepo:revision:cacheDirectoryURL:voiceURL:error:" ],
		@[ NFKMLXVoiceRestore_Factory.class, @"backendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXResembleEnhance_Factory.class, @"backendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXMossFormer2SR_Factory.class, @"backendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXFlux.class, @"fluxWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXFlux.class, @"fluxWithRepo:revision:cacheDirectoryURL:residency:error:" ],
		@[ NFKMLXQwenImageGenerator.class, @"generatorWithRepo:revision:cacheDirectoryURL:residency:error:" ],
		@[ NFKMLXZImageGenerator.class, @"generatorWithRepo:revision:cacheDirectoryURL:residency:error:" ],
		@[ NFKMLXSD3Generator.class, @"generatorWithRepo:revision:cacheDirectoryURL:residency:error:" ],
		@[ NFKMLXLTXVideoGenerator.class, @"generatorWithRepo:revision:cacheDirectoryURL:residency:error:" ],
		@[ NFKMLXLTX2Generator.class, @"generatorWithVariant:repo:revision:cacheDirectoryURL:residency:error:" ],
		@[ NFKMLXWanVideoGenerator.class, @"generatorWithRepo:revision:cacheDirectoryURL:residency:error:" ],
		@[ NFKMLXLanguage.class, @"backendWithRepo:revision:cacheDirectoryURL:residency:error:" ],
		@[ NFKMLXGemmaLanguage.class, @"gemmaBackendWithRepo:revision:cacheDirectoryURL:residency:error:" ],
		@[ NFKMLXFlux2.class, @"flux2WithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXFlux2.class, @"flux2WithRepo:revision:cacheDirectoryURL:residency:error:" ],
		@[ NFKMLXFlux3.class, @"flux3WithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXFlux3.class, @"flux3WithRepo:revision:cacheDirectoryURL:residency:error:" ],
		@[ NFKMLXFlux3PromptUpsampling.class, @"upsamplerWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXMusic3.class, @"backendWithRepo:revision:cacheDirectoryURL:error:" ],
		@[ NFKMLXMusic3.class, @"backendWithRepo:revision:cacheDirectoryURL:residency:error:" ],
	];
	for (NSArray *factory in factories) {
		Class owner = factory[0];
		SEL blocking = NSSelectorFromString(factory[1]);
		SEL async = NSSelectorFromString([factory[1] stringByReplacingOccurrencesOfString:@"error:" withString:@"completionHandler:"]);
		XCTAssertTrue([owner respondsToSelector:blocking], @"+[%@ %@]", NSStringFromClass(owner), factory[1]);
		XCTAssertTrue([owner respondsToSelector:async], @"+[%@ %@]", NSStringFromClass(owner), NSStringFromSelector(async));
	}

	// A gated release (the Gemma family, FLUX) reads the process-wide token, set once from the app's
	// own secure storage before the first download:
	// NFKHFHub.defaultAccessToken = token;
	// id<NFKInferenceBackend> backend = [NFKMLXGemma3 backendWithRepo:@"google/gemma-3-1b-it" revision:nil
	//                                               cacheDirectoryURL:nil error:&error];
}

// A model that builds from a release directory registers its name with NFKMLXModelRegistry, whose
// URL is then the release directory. Registered without one, the name is refused rather than built
// from random weights.
- (void)testObjectiveCRegistersTheReleaseDirectoryModels
{
	[NFKMLXPhi4MM register];
	[NFKMLXGraniteSpeech register];
	[NFKMLXVoxtral register];
	[NFKMLXCanary register];
	[NFKMLXMamba register];
	[NFKMLXGraniteHybrid register];
	[NFKMLXNemotronH register];
	NSArray<NSString *> *names = @[ NFKMLXPhi4MM.modelName, NFKMLXGraniteSpeech.graniteSpeechModelName,
									NFKMLXVoxtral.voxtralModelName, NFKMLXCanary.modelName,
									NFKMLXMamba.mambaModelName, NFKMLXGraniteHybrid.graniteModelName,
									NFKMLXNemotronH.nemotronModelName ];
	for (NSString *name in names) {
		XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:name], @"%@ is registered", name);
		NSError *error = nil;
		id<NFKInferenceBackend> backend = [NFKMLXModelRegistry backendNamed:name weightsURL:nil error:&error];
		XCTAssertNil(backend, @"%@ needs its release directory", name);
		XCTAssertNotNil(error, @"%@ says why", name);
	}
	// With the release on disk:
	// id<NFKInferenceBackend> phi = [NFKMLXModelRegistry backendNamed:NFKMLXPhi4MM.modelName
	//                                                     weightsURL:releaseDirectory error:&error];
}

// Docs/examples.md: SmolVLM2 from Objective-C. smolVLMWithDirectoryURL:error: loads the model, then
// answerForImage:question: captions or answers about a CGImage. The full run needs the release, so this
// pins the entry points.
- (void)testObjectiveCSmolVLMEntryPoints
{
	// The directory factory initializes MLX before it reports the missing release, which needs a Metal
	// library MLX can find.
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}

	XCTAssertTrue([NFKMLXSmolVLM respondsToSelector:@selector(smolVLMWithDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXSmolVLM instancesRespondToSelector:@selector(answerForImage:question:)]);
	XCTAssertTrue([NFKMLXSmolVLM instancesRespondToSelector:@selector(answerForImage:question:maxTokens:)]);

	NSError *error = nil;
	NFKMLXSmolVLM *model =
		[NFKMLXSmolVLM smolVLMWithDirectoryURL:[NSURL fileURLWithPath:@"/nonexistent/smolvlm"] error:&error];
	XCTAssertNil(model);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Gemma 3 from Objective-C. backendWithDirectoryURL:error: builds the text backend
// (NFKInputImage beside the text on the multimodal 4B); gemma3WithDirectoryURL:error: loads the model,
// then answerForImage:question:error: answers about a CGImage. The full run needs the release, so this
// pins the entry points and the Gemma dispatcher's routing.
- (void)testObjectiveCGemma3EntryPoints
{
	// The directory factory initializes MLX before it reports the missing release, which needs a Metal
	// library MLX can find.
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}

	XCTAssertTrue([NFKMLXGemma3 respondsToSelector:@selector(backendWithDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXGemma3 respondsToSelector:@selector(gemma3WithDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXGemma3 instancesRespondToSelector:@selector(answerForImage:question:error:)]);
	XCTAssertTrue([NFKMLXGemma3 instancesRespondToSelector:@selector(answerForQuestion:error:)]);
	XCTAssertTrue([NFKMLXGemma3Backend instancesRespondToSelector:@selector(submitInferenceJobForRequest:)]);
	XCTAssertEqualObjects(NFKMLXGemma3.modelName, @"gemma3");

	// A release larger than the working set streams the decoder layers it cannot hold, reading each in
	// its turn on every pass. NFKMLXResidencyAutomatic, the plain factories' choice, streams only where
	// the release does not fit whole; the backend and the model report what streams:
	//   id<NFKInferenceBackend> big = [NFKMLXGemma3 backendWithDirectoryURL:dir
	//                                                             residency:NFKMLXResidencyStreamed error:&error];
	//   NSInteger streamed = ((NFKMLXGemma3Backend *)big).streamedLayerCount;
	XCTAssertTrue([NFKMLXGemma3 respondsToSelector:@selector(backendWithDirectoryURL:residency:error:)]);
	XCTAssertTrue([NFKMLXGemma3 respondsToSelector:@selector(gemma3WithDirectoryURL:residency:error:)]);
	XCTAssertTrue([NFKMLXGemma3Backend instancesRespondToSelector:@selector(streamedLayerCount)]);
	XCTAssertTrue([NFKMLXGemma3Backend instancesRespondToSelector:@selector(streamedBytesPerPass)]);
	XCTAssertTrue([NFKMLXGemma3 instancesRespondToSelector:@selector(streamedLayerCount)]);
	XCTAssertTrue([NFKMLXTranslateGemma respondsToSelector:@selector(backendWithDirectoryURL:precision:residency:error:)]);
	XCTAssertNotEqual(NFKMLXResidencyStreamed, NFKMLXResidencyPaged);
	// MADLAD-400 streams both T5 stacks the same way, the decoder's blocks held first; the 7B at its
	// released float32 (33 GB) streams under NFKMLXResidencyAutomatic:
	//   id<NFKInferenceBackend> full = [NFKMLXMADLAD backendWithDirectoryURL:dir halfPrecision:NO
	//                                                              residency:NFKMLXResidencyAutomatic error:&error];
	//   NSInteger blocks = ((NFKMLXTranslationBackend *)full).streamedLayerCount;
	XCTAssertTrue([NFKMLXMADLAD respondsToSelector:@selector(backendWithDirectoryURL:halfPrecision:residency:error:)]);
	XCTAssertTrue([NFKMLXTranslationBackend instancesRespondToSelector:@selector(streamedLayerCount)]);
	XCTAssertTrue([NFKMLXTranslationBackend instancesRespondToSelector:@selector(streamedBytesPerPass)]);
	// A smaller release of the same vocabulary drafts for it: each pass of the streamed decoder verifies
	// several of the draft's proposals. NFKMLXGenerationParameterKey.draftTokens sets how many.
	//   id<NFKInferenceBackend> drafted = [NFKMLXGemma3 backendWithDirectoryURL:dir draftDirectoryURL:smallDir
	//                                                                 precision:NFKMLXWeightPrecisionCheckpoint
	//                                                                 residency:NFKMLXResidencyStreamed error:&error];
	XCTAssertTrue([NFKMLXGemma3 respondsToSelector:@selector(backendWithDirectoryURL:draftDirectoryURL:precision:residency:error:)]);
	XCTAssertTrue([NFKMLXTranslateGemma respondsToSelector:@selector(backendWithDirectoryURL:draftDirectoryURL:precision:residency:error:)]);
	XCTAssertTrue([NFKMLXGemma3Backend instancesRespondToSelector:@selector(hasDraftModel)]);
	// Nemotron 3 Nano 4B drafts for Nemotron Nano 9B v2 the same way:
	//   id<NFKInferenceBackend> nemotron = [NFKMLXNemotronH nemotronBackendWithDirectoryURL:dir draftDirectoryURL:smallDir
	//                                                                              precision:NFKMLXWeightPrecisionCheckpoint
	//                                                                              residency:NFKMLXResidencyAutomatic error:&error];
	XCTAssertTrue([NFKMLXNemotronH respondsToSelector:@selector(nemotronBackendWithDirectoryURL:draftDirectoryURL:precision:residency:error:)]);
	XCTAssertTrue([NFKMLXNemotronBackend instancesRespondToSelector:@selector(hasDraftModel)]);
	XCTAssertTrue([NFKMLXNemotronBackend instancesRespondToSelector:@selector(streamedLayerCount)]);
	XCTAssertTrue([NFKMLXGemma3 instancesRespondToSelector:@selector(hasDraftModel)]);
	// Qwen3.5 2B or 4B drafts for Qwen3.5 9B or Qwen3.8 27B, whose layers past the working set stream:
	//   NFKMLXDecoderBackend *qwen = [NFKMLXHybridLanguage backendWithDirectoryURL:dir draftDirectoryURL:smallDir
	//                                                                    precision:NFKMLXWeightPrecisionCheckpoint
	//                                                                    residency:NFKMLXResidencyAutomatic error:&error];
	XCTAssertTrue([NFKMLXHybridLanguage respondsToSelector:@selector(backendWithDirectoryURL:draftDirectoryURL:precision:residency:error:)]);
	XCTAssertTrue([NFKMLXDecoderBackend instancesRespondToSelector:@selector(hasDraftModel)]);

	NSError *error = nil;
	id<NFKInferenceBackend> backend =
		[NFKMLXGemma3 backendWithDirectoryURL:[NSURL fileURLWithPath:@"/nonexistent/gemma3"] error:&error];
	XCTAssertNil(backend);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Reading a GGUF model from Objective-C. GGUFWithContentsOfURL: opens the file,
// then metadataStringForKey: / infoForTensor: inspect it before reading a tensor.
- (void)testObjectiveCGGUFReaderEntryPoints
{
	XCTAssertTrue([NFKMLXGGUF respondsToSelector:@selector(GGUFWithContentsOfURL:error:)]);
	XCTAssertTrue([NFKMLXGGUF instancesRespondToSelector:@selector(infoForTensor:)]);
	XCTAssertTrue([NFKMLXGGUF instancesRespondToSelector:@selector(metadataStringForKey:)]);

	NSError *error = nil;
	NFKMLXGGUF *gguf = [NFKMLXGGUF GGUFWithContentsOfURL:[NSURL fileURLWithPath:@"/nonexistent/model.gguf"]
												  error:&error];
	XCTAssertNil(gguf);
	XCTAssertNotNil(error);
}

#pragma mark - A tiny release written on the fly

- (NSURL *)makeTemporaryDirectory
{
	NSURL *directory = [[NSURL fileURLWithPath:NSTemporaryDirectory()]
						URLByAppendingPathComponent:NSUUID.UUID.UUIDString];
	[NSFileManager.defaultManager createDirectoryAtURL:directory withIntermediateDirectories:YES
											attributes:nil error:NULL];
	return directory;
}

/// The tiny dense geometry the Swift examples use (`NFKMLXLanguageConfiguration.tiny`), tied.
- (NSData *)tinyConfigJSON
{
	NSDictionary *config = @{
		@"architectures": @[ @"Qwen3ForCausalLM" ], @"model_type": @"qwen3",
		@"hidden_size": @64, @"num_hidden_layers": @2, @"num_attention_heads": @4,
		@"num_key_value_heads": @2, @"head_dim": @16, @"intermediate_size": @128,
		@"vocab_size": @512, @"rope_theta": @10000.0, @"rms_norm_eps": @1e-6,
		@"tie_word_embeddings": @YES,
	};
	return [NSJSONSerialization dataWithJSONObject:config options:0 error:NULL];
}

/// Writes config.json, a byte-level BPE vocabulary, and random weights in the release layout. The
/// loader checks every shape against the config, so a wrong entry here fails at load, not later. With no
/// tokenizer.json, tokenizer_config.json names the tokenizer class, which fixes the pre-tokenization.
- (void)writeTinyReleaseTo:(NSURL *)release
{
	[[self tinyConfigJSON] writeToURL:[release URLByAppendingPathComponent:@"config.json"] atomically:YES];
	[[NSJSONSerialization dataWithJSONObject:@{ @"tokenizer_class": @"Qwen2Tokenizer" } options:0 error:NULL]
		writeToURL:[release URLByAppendingPathComponent:@"tokenizer_config.json"] atomically:YES];
	NSDictionary *vocab = @{ @"h": @0, @"e": @1, @"l": @2, @"o": @3, @"he": @4, @"ll": @5, @"hello": @6, @"\u0120": @7 };
	[[NSJSONSerialization dataWithJSONObject:vocab options:0 error:NULL]
		writeToURL:[release URLByAppendingPathComponent:@"vocab.json"] atomically:YES];
	[@"#version: 0.2\nh e\nl l\nhe ll\nhell o\n" writeToURL:[release URLByAppendingPathComponent:@"merges.txt"]
												  atomically:YES encoding:NSUTF8StringEncoding error:NULL];

	NSMutableArray<NSArray *> *tensors = [NSMutableArray array];   // (name, shape)
	[tensors addObject:@[ @"model.embed_tokens.weight", @[ @512, @64 ] ]];
	for (NSInteger layer = 0; layer < 2; layer++) {
		NSString *prefix = [NSString stringWithFormat:@"model.layers.%ld.", (long)layer];
		NSDictionary<NSString *, NSArray *> *shapes = @{
			@"self_attn.q_proj.weight": @[ @64, @64 ], @"self_attn.k_proj.weight": @[ @32, @64 ],
			@"self_attn.v_proj.weight": @[ @32, @64 ], @"self_attn.o_proj.weight": @[ @64, @64 ],
			@"self_attn.q_norm.weight": @[ @16 ], @"self_attn.k_norm.weight": @[ @16 ],
			@"mlp.gate_proj.weight": @[ @128, @64 ], @"mlp.up_proj.weight": @[ @128, @64 ],
			@"mlp.down_proj.weight": @[ @64, @128 ],
			@"input_layernorm.weight": @[ @64 ], @"post_attention_layernorm.weight": @[ @64 ],
		};
		for (NSString *name in shapes) {
			[tensors addObject:@[ [prefix stringByAppendingString:name], shapes[name] ]];
		}
	}
	[tensors addObject:@[ @"model.norm.weight", @[ @64 ] ]];
	[self writeSafetensors:tensors toURL:[release URLByAppendingPathComponent:@"model.safetensors"]];
}

/// A safetensors file is an 8-byte little-endian header length, a JSON header naming each tensor's
/// dtype, shape, and byte range, and the raw data. Norm weights are ones; everything else is small
/// random noise, so the forward stays finite.
- (void)writeSafetensors:(NSArray<NSArray *> *)tensors toURL:(NSURL *)url
{
	NSMutableDictionary *header = [NSMutableDictionary dictionary];
	NSMutableData *body = [NSMutableData data];
	srand48(7);
	for (NSArray *entry in tensors) {
		NSString *name = entry[0];
		NSArray<NSNumber *> *shape = entry[1];
		NSUInteger count = 1;
		for (NSNumber *dim in shape) { count *= dim.unsignedIntegerValue; }
		BOOL isNorm = [name hasSuffix:@"norm.weight"];
		NSUInteger start = body.length;
		for (NSUInteger i = 0; i < count; i++) {
			float value = isNorm ? 1.0f : (float)(drand48() - 0.5) * 0.1f;
			[body appendBytes:&value length:sizeof(value)];
		}
		header[name] = @{ @"dtype": @"F32", @"shape": shape, @"data_offsets": @[ @(start), @(body.length) ] };
	}
	NSData *headerJSON = [NSJSONSerialization dataWithJSONObject:header options:0 error:NULL];
	uint64_t headerLength = headerJSON.length;
	NSMutableData *file = [NSMutableData dataWithBytes:&headerLength length:sizeof(headerLength)];
	[file appendData:headerJSON];
	[file appendData:body];
	[file writeToURL:url atomically:YES];
}

// Docs/examples.md: The generation runtime reaches Objective-C through request keys — a draft model
// for speculative decoding, a prompt cache kept between turns, and a JSON or fixed-choice constraint
// on the output — and the backend built with a draft through its own factory.
- (void)testObjectiveCConfiguresSpeculationCachingAndConstraints
{
	NFKInferenceRequest *request = [[NFKInferenceRequest alloc]
		initWithInputs:@{ NFKInputMessages: @[ @{ @"role": @"user", @"content": @"Describe Paris as JSON." } ] }
		parameters:@{
			NFKMLXGenerationParameterKey.chatTemplate: @"chatml",
			NFKMLXGenerationParameterKey.draftTokens: @4,               // proposals per round; 0 disables
			NFKMLXGenerationParameterKey.reusesPromptCache: @YES,       // prefill only what the turn adds
			NFKMLXGenerationParameterKey.outputFormat: @"json-object",  // or "json" / "json-array"
		}];
	XCTAssertEqualObjects(request.parameters[NFKMLXGenerationParameterKey.outputFormat], @"json-object");
	XCTAssertEqualObjects(request.parameters[NFKMLXGenerationParameterKey.draftTokens], @4);

	// A classification: the answer is exactly one of the choices.
	NFKInferenceRequest *pick = [[NFKInferenceRequest alloc]
		initWithInputs:@{ NFKInputPrompt: @"Is the sky blue? Answer yes or no." }
		parameters:@{ NFKMLXGenerationParameterKey.choices: @[ @"yes", @"no" ] }];
	XCTAssertEqual([request.parameters[NFKMLXGenerationParameterKey.choices] count], 0);
	XCTAssertEqual([pick.parameters[NFKMLXGenerationParameterKey.choices] count], 2);

	// A JSON Schema guarantees the keys and types too. It is the core's own key, so the same request
	// runs against a hosted provider or the on-device model; the reply also comes back parsed under
	// NFKOutputStructured.
	NFKInferenceRequest *structured = [[NFKInferenceRequest alloc]
		initWithInputs:@{ NFKInputPrompt: @"Describe Paris." }
		parameters:@{ NFKParameterJSONSchema: @{
			@"type": @"object",
			@"properties": @{ @"city": @{ @"type": @"string" }, @"population": @{ @"type": @"integer" } },
			@"required": @[ @"city", @"population" ],
			@"additionalProperties": @NO,
		} }];
	XCTAssertEqualObjects(structured.parameters[NFKParameterJSONSchema][@"required"], (@[ @"city", @"population" ]));

	// Built with a draft release beside the main one:
	//   id<NFKInferenceBackend> llm = [NFKMLXLanguage backendWithDirectoryURL:qwen4B draftDirectoryURL:qwen06B error:&error];
	// and the retained cache is dropped through the backend when a conversation ends:
	//   [(NFKMLXLanguageBackend *)llm resetPromptCache];
	XCTAssertTrue([NFKMLXLanguage respondsToSelector:@selector(backendWithDirectoryURL:draftDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXLanguageBackend instancesRespondToSelector:@selector(resetPromptCache)]);

	// Serving several chats, a request names its conversation and continues that conversation's
	// cache, under one byte budget; a conversation's cache is dropped on its own.
	NFKInferenceRequest *turn = [[NFKInferenceRequest alloc]
		initWithInputs:@{ NFKInputPrompt: @"hello" }
		parameters:@{ NFKParameterConversationKey: @"chat-7" }];
	XCTAssertEqualObjects(turn.parameters[NFKParameterConversationKey], @"chat-7");
	XCTAssertTrue([NFKMLXLanguageBackend instancesRespondToSelector:@selector(setConversationCacheByteBudget:)]);
	XCTAssertTrue([NFKMLXLanguageBackend instancesRespondToSelector:@selector(conversationCacheCount)]);
	XCTAssertTrue([NFKMLXLanguageBackend instancesRespondToSelector:@selector(resetPromptCacheForConversation:)]);
	XCTAssertTrue([NFKMLXLanguageBackend instancesRespondToSelector:@selector(hasDraftModel)]);
}

// Docs/examples.md: The @objc gaps closed by the parity audit — variant factories, machine probes,
// and face landmarks all reach Objective-C.
- (void)testObjectiveCReachesTheParityAuditFactories
{
	// The factories construct MLXNN layers, which needs a Metal library MLX can find.
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}

	NSError *error = nil;

	// Whisper builds every released size from ObjC, not only tiny.
	id<NFKInferenceBackend> whisperSmall =
		[NFKMLXWhisper backendWithVariant:NFKMLXWhisperVariantSmall weightsURL:nil error:&error];
	XCTAssertNotNil(whisperSmall, @"%@", error);
	XCTAssertTrue([NFKMLXWhisper respondsToSelector:
		@selector(backendWithVariant:repo:weightsPath:revision:cacheDirectoryURL:error:)]);

	// The variant download factories reach every size, not just the default geometry.
	XCTAssertTrue([NFKMLXNAFNet respondsToSelector:
		@selector(backendWithVariant:repo:weightsPath:revision:cacheDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXYOLO respondsToSelector:
		@selector(backendWithVariant:repo:weightsPath:revision:cacheDirectoryURL:labels:error:)]);
	XCTAssertTrue([NFKMLXSwinIR respondsToSelector:
		@selector(backendWithVariant:repo:weightsPath:revision:cacheDirectoryURL:error:)]);

	// RetinaFace now has the async download peer every other model ships.
	XCTAssertTrue([NFKMLXRetinaFace respondsToSelector:
		@selector(backendWithRepo:weightsPath:revision:cacheDirectoryURL:completionHandler:)]);

	// The measured-bandwidth machine probe is on NFKMLXGPU beside the other machine properties.
	XCTAssertGreaterThanOrEqual([NFKMLXGPU measuredMemoryBandwidthWithMegabytes:8 repetitions:2], 0.0);
	[NFKMLXGPU resetMeasuredBandwidth];

	// A face detector is @objc-constructible and its faces carry the five landmarks, not only a box.
	NFKMLXRetinaFaceDetector *detector =
		[NFKMLXRetinaFace detectorWithWeightsURL:nil confidenceThreshold:0.8 suppressionThreshold:0.4 error:&error];
	XCTAssertNotNil(detector, @"%@", error);
	XCTAssertTrue([detector respondsToSelector:@selector(facesInImage:error:)]);
	// A returned face exposes its box, confidence, and the five named landmarks to ObjC.
	XCTAssertTrue([NFKFaceObservation instancesRespondToSelector:@selector(boundingBox)]);
	XCTAssertTrue([NFKFaceObservation instancesRespondToSelector:@selector(leftEye)]);
	XCTAssertTrue([NFKFaceObservation instancesRespondToSelector:@selector(rightMouthCorner)]);

	// ViTPose builds both released decoders and answers with NFKKeypoint joints.
	id<NFKInferenceBackend> vitPose =
		[NFKMLXVitPose backendWithVariant:NFKMLXVitPoseVariantBase weightsURL:nil jointNames:nil error:&error];
	XCTAssertNotNil(vitPose, @"%@", error);
	XCTAssertTrue([NFKMLXVitPose respondsToSelector:@selector(backendWithDirectoryURL:jointNames:error:)]);
	XCTAssertTrue([NFKMLXVitPose respondsToSelector:
		@selector(backendWithVariant:repo:weightsPath:revision:cacheDirectoryURL:jointNames:completionHandler:)]);

	// DDColor builds each released weight from ObjC.
	id<NFKInferenceBackend> ddcolor =
		[NFKMLXDDColor backendWithVariant:NFKMLXDDColorVariantArtistic weightsURL:nil error:&error];
	XCTAssertNotNil(ddcolor, @"%@", error);
	XCTAssertEqualObjects(ddcolor.backendIdentifier, @"ddcolor-artistic");

	// RT-DETRv2's released sizes are variant cases on the existing factories.
	id<NFKInferenceBackend> rtdetrV2 =
		[NFKMLXRTDetr backendWithVariant:NFKMLXRTDetrVariantV2R18VD weightsURL:nil labels:nil error:&error];
	XCTAssertNotNil(rtdetrV2, @"%@", error);
	XCTAssertEqualObjects(rtdetrV2.backendIdentifier, @"rtdetr-v2-r18vd");

	// Every YOLO generation after v8 reaches ObjC through one release enum, and the registry name is
	// the reference's own checkpoint stem.
	id<NFKInferenceBackend> yolo26 =
		[NFKMLXYOLOGenerations backendWithRelease:NFKMLXYOLOReleaseV26Nano weightsURL:nil labels:nil error:&error];
	XCTAssertNotNil(yolo26, @"%@", error);
	XCTAssertEqualObjects(yolo26.backendIdentifier, @"yolo26n");
	XCTAssertEqualObjects([NFKMLXYOLOGenerations modelNameForRelease:NFKMLXYOLOReleaseV9Extended], @"yolov9e");
	XCTAssertTrue([NFKMLXYOLOGenerations respondsToSelector:
		@selector(backendWithRelease:repo:weightsPath:revision:cacheDirectoryURL:labels:error:)]);
	XCTAssertTrue([NFKMLXYOLOGenerations respondsToSelector:
		@selector(backendWithRelease:repo:weightsPath:revision:cacheDirectoryURL:labels:completionHandler:)]);

	// Depth Anything 3's camera reaches ObjC through the estimator; the ray map stays Swift-only
	// because it is an MLXArray.
	NFKMLXDepth3Estimator *estimator =
		[NFKMLXDepth3Estimator estimatorWithVariant:NFKMLXDepth3VariantSmall weightsURL:nil error:&error];
	XCTAssertNotNil(estimator, @"%@", error);
	XCTAssertTrue([estimator respondsToSelector:@selector(cameraForImage:error:)]);
	XCTAssertTrue([estimator respondsToSelector:
		@selector(cameraForImage:knownRotation:translation:focalLengthX:focalLengthY:error:)]);
	XCTAssertTrue([NFKMLXDepth3Camera instancesRespondToSelector:@selector(focalLengthX)]);
	XCTAssertTrue([NFKMLXDepth3Camera instancesRespondToSelector:@selector(rotation)]);
}

- (void)testObjectiveCReadsWhatABackendActsOn
{
	// Each backend declares the keys it reads, so an Objective-C caller sets what the engine honors
	// instead of guessing, and a router picks the engine a request needs.
	[NFKMLXReferenceModels registerGreenScreenKeyer];
	// Building the style network constructs MLXNN layers, which initializes MLX; that needs a Metal library
	// MLX can find.
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	NSError *error = nil;
	id<NFKInferenceBackend> keyer = [NFKMLXModelRegistry backendNamed:@"green-screen-keyer" weightsURL:nil error:&error];
	XCTAssertNotNil(keyer, @"%@", error);
	XCTAssertTrue([keyer.supportedInputKeys containsObject:NFKInputImage]);
	XCTAssertEqual(keyer.supportedParameterKeys.count, (NSUInteger)0, @"the keyer reads no parameters");

	// Style transfer reads a second image and a blend, and says so.
	id<NFKInferenceBackend> style = [NFKMLXAdaIN backendWithEncoderURL:nil decoderURL:nil error:&error];
	XCTAssertNotNil(style, @"%@", error);
	XCTAssertTrue([style.supportedInputKeys containsObject:NFKInputControl]);
	XCTAssertTrue([style.supportedParameterKeys containsObject:NFKParameterStrength]);
}

// Docs/examples.md: Unified vision (NFKMLXFlorence2), Handwriting reading (NFKMLXTrOCR), Referring
// segmentation (NFKMLXSa2VA), and Table structure recognition (NFKMLXTableTransformer)
- (void)testObjectiveCReadsImagesThroughTheReleaseDirectoryFactories
{
	CGImageRef cgImage = [self examplePlate];
	NFKInferenceRequest *detect = [NFKInferenceRequest requestWithInputs:@{
		NFKInputImage: (__bridge id)cgImage,
		NFKInputPrompt: @"<OD>"
	}];
	NFKInferenceRequest *segment = [NFKInferenceRequest requestWithInputs:@{
		NFKInputImage: (__bridge id)cgImage,
		NFKInputPrompt: @"<image>Please segment the person on the left."
	}];
	NFKInferenceRequest *read = [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)cgImage }];
	CGImageRelease(cgImage);
	XCTAssertEqualObjects(detect.prompt, @"<OD>", @"the task token rides as the prompt");
	XCTAssertEqualObjects(segment.prompt, @"<image>Please segment the person on the left.");
	XCTAssertNotNil([read inputForKey:NFKInputImage]);

	// Building a network initializes MLX, so the factories need a Metal library MLX can find.
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	// Each factory reads the release's own files, so a directory with nothing in it is refused.
	NSURL *releaseDirectory = [NSURL fileURLWithPath:@"/nonexistent/release"];
	NSError *error = nil;
	XCTAssertNil([NFKMLXFlorence2 backendWithDirectoryURL:releaseDirectory error:&error]);
	XCTAssertNotNil(error);
	error = nil;
	XCTAssertNil([NFKMLXTrOCR backendWithDirectoryURL:releaseDirectory error:&error]);
	XCTAssertNotNil(error);
	error = nil;
	XCTAssertNil([NFKMLXSa2VA backendWithDirectoryURL:releaseDirectory error:&error]);
	XCTAssertNotNil(error);
	error = nil;
	XCTAssertNil([NFKMLXTableTransformer backendWithDirectoryURL:releaseDirectory error:&error]);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Pixtral 12B, and Qwen3-VL embedding and reranking
- (void)testObjectiveCAsksAndRanksThroughTheVisionLanguageFacades
{
	XCTAssertTrue([NFKMLXPixtral instancesRespondToSelector:@selector(answerForImage:question:maxTokens:error:)]);
	XCTAssertTrue([NFKMLXQwen3VLEmbedder instancesRespondToSelector:@selector(embeddingForText:)]);
	XCTAssertTrue([NFKMLXQwen3VLEmbedder instancesRespondToSelector:@selector(embeddingForImage:text:instruction:)]);
	XCTAssertTrue([NFKMLXQwen3VLReranker instancesRespondToSelector:@selector(rankedIndicesForQuery:documents:)]);
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	NSURL *releaseDirectory = [NSURL fileURLWithPath:@"/nonexistent/release"];
	NSError *error = nil;
	XCTAssertNil([NFKMLXPixtral modelWithDirectoryURL:releaseDirectory error:&error]);
	XCTAssertNotNil(error);
	error = nil;
	XCTAssertNil([NFKMLXQwen3VLEmbedder embedderWithDirectoryURL:releaseDirectory error:&error]);
	XCTAssertNotNil(error);
	error = nil;
	XCTAssertNil([NFKMLXQwen3VLReranker rerankerWithDirectoryURL:releaseDirectory error:&error]);
	XCTAssertNotNil(error);
}

// Docs/examples.md: FLUX.1-schnell and FLUX.2 [klein] text-to-image
- (void)testObjectiveCBuildsTheFluxFacadesFromReleaseDirectories
{
	XCTAssertTrue([NFKMLXFlux instancesRespondToSelector:@selector(imageForPrompt:width:height:seed:error:)]);
	// Both FLUX facades stage a release that does not fit whole: the text encoders load, encode, and
	// are released before the transformer loads, for every image.
	//   NFKMLXFlux *flux = [NFKMLXFlux fluxWithDirectoryURL:dir residency:NFKMLXResidencyStaged error:&error];
	XCTAssertTrue([NFKMLXFlux respondsToSelector:@selector(fluxWithDirectoryURL:residency:error:)]);
	XCTAssertTrue([NFKMLXFlux instancesRespondToSelector:@selector(holdsStagesResident)]);
	// T5-XXL loads at float32 and streams its blocks where the text encoders do not fit whole; the
	// bfloat16 text encoder is an opt-in:
	//   NFKMLXFlux *flux = [NFKMLXFlux fluxWithDirectoryURL:dir residency:NFKMLXResidencyAutomatic
	//                                   bfloat16TextEncoder:YES error:&error];
	XCTAssertTrue([NFKMLXFlux respondsToSelector:@selector(fluxWithDirectoryURL:residency:bfloat16TextEncoder:error:)]);
	XCTAssertTrue([NFKMLXFluxControlNetGenerator respondsToSelector:
		@selector(generatorWithDirectoryURL:controlNetDirectoryURL:residency:bfloat16TextEncoder:error:)]);
	for (NSString *property in @[ @"encodesInFloat32", @"streamedTextEncoderLayerCount", @"streamedTextEncoderBytesPerPass" ]) {
		XCTAssertTrue([NFKMLXFlux instancesRespondToSelector:NSSelectorFromString(property)], @"%@", property);
		XCTAssertTrue([NFKMLXFluxControlNetGenerator instancesRespondToSelector:NSSelectorFromString(property)], @"%@", property);
	}
	// Qwen-Image 2.1, Z-Image, Stable Diffusion 3, LTX-Video and Wan assemble from their diffusers release directories the same way,
	// staging where the release does not fit whole. Qwen-Image answers an RGBA image; the two video
	// models answer their frames, each element a CGImageRef:
	//   NFKMLXQwenImageGenerator *qwen = [NFKMLXQwenImageGenerator generatorWithDirectoryURL:dir
	//                                                                               residency:NFKMLXResidencyAutomatic
	//                                                                                   error:&error];
	//   NSArray *frames = [wan framesForPrompt:@"a red fox" negativePrompt:nil frames:33 width:832 height:480
	//                                     seed:0 error:&error];
	//   CGImageRef first = (__bridge CGImageRef)frames[0];
	for (Class generator in @[ NFKMLXQwenImageGenerator.class, NFKMLXZImageGenerator.class, NFKMLXSD3Generator.class ]) {
		XCTAssertTrue([generator respondsToSelector:@selector(generatorWithDirectoryURL:residency:error:)]);
		XCTAssertTrue([generator instancesRespondToSelector:
			@selector(imageForPrompt:negativePrompt:width:height:seed:error:)]);
	}
	XCTAssertTrue([NFKMLXZImageGenerator instancesRespondToSelector:@selector(setSteps:)]);
	XCTAssertTrue([NFKMLXZImageGenerator instancesRespondToSelector:@selector(setGuidance:)]);
	for (Class generator in @[ NFKMLXLTXVideoGenerator.class, NFKMLXWanVideoGenerator.class ]) {
		XCTAssertTrue([generator respondsToSelector:@selector(generatorWithDirectoryURL:residency:error:)]);
		XCTAssertTrue([generator instancesRespondToSelector:
			@selector(framesForPrompt:negativePrompt:frames:width:height:seed:error:)]);
		XCTAssertTrue([generator instancesRespondToSelector:@selector(holdsStagesResident)]);
	}
	XCTAssertTrue([NFKMLXFlux2 instancesRespondToSelector:
		@selector(imageForPrompt:negativePrompt:width:height:seed:error:)]);
	XCTAssertTrue([NFKMLXFlux2 instancesRespondToSelector:
		@selector(imageForPrompt:negativePrompt:references:width:height:seed:error:)]);
	XCTAssertTrue([NFKMLXFlux2 instancesRespondToSelector:
		@selector(inpaintImage:mask:prompt:negativePrompt:strength:seed:error:)]);
	XCTAssertTrue([NFKMLXFlux2 respondsToSelector:@selector(flux2WithDirectoryURL:residency:error:)]);
	for (NSString *property in @[ @"holdsStagesResident", @"encodesInFloat32", @"isDistilled", @"setCachesReferences:" ]) {
		XCTAssertTrue([NFKMLXFlux2 instancesRespondToSelector:NSSelectorFromString(property)], @"%@", property);
	}
	XCTAssertTrue([NFKMLXFlux3 respondsToSelector:@selector(flux3WithDirectoryURL:residency:error:)]);
	XCTAssertTrue([NFKMLXFlux3 instancesRespondToSelector:
		@selector(imageForPrompt:negativePrompt:references:boxes:width:height:seed:error:)]);
	for (NSString *property in @[ @"holdsStagesResident", @"isFlowMap", @"setSteps:", @"setGuidance:", @"setAlpha:",
								  @"setPromptUpsampler:", @"lastEncodedPrompt" ]) {
		XCTAssertTrue([NFKMLXFlux3 instancesRespondToSelector:NSSelectorFromString(property)], @"%@", property);
	}
	NFKMLXFlux3Box *box = [[NFKMLXFlux3Box alloc] initWithIdentifier:@"fox" desc:@"a red fox"
																bbox:@[ @0.2, @0.1, @0.9, @0.6 ]];
	XCTAssertEqualObjects(box.identifier, @"fox");
	XCTAssertTrue([NFKMLXFlux3PromptUpsampling conformsToProtocol:@protocol(NFKMLXFlux3PromptUpsampler)]);
	XCTAssertEqualObjects(NFKMLXFlux3ParameterKey.boxes, @"NFKMLXFlux3ParameterBoxes");
	XCTAssertEqualObjects(NFKMLXGenerationParameterKey.presencePenalty, @"NFKMLXParameterPresencePenalty");
	XCTAssertTrue([NFKMLXMusic3 respondsToSelector:@selector(backendWithDirectoryURL:residency:error:)]);
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	NSURL *releaseDirectory = [NSURL fileURLWithPath:@"/nonexistent/release"];
	NSError *error = nil;
	XCTAssertNil([NFKMLXFlux fluxWithDirectoryURL:releaseDirectory error:&error]);
	XCTAssertNotNil(error);
	error = nil;
	XCTAssertNil([NFKMLXFlux2 flux2WithDirectoryURL:releaseDirectory error:&error]);
	XCTAssertNotNil(error);
}

// Docs/examples.md: V-JEPA 2 video features (NFKMLXVJEPA2)
- (void)testObjectiveCEmbedsAClipWithVJEPA2
{
	NFKVideoAsset *asset = [NFKVideoAsset videoAssetWithFileURL:[NSURL fileURLWithPath:@"/tmp/clip.mp4"]];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputVideo: asset }];
	XCTAssertEqualObjects([request inputForKey:NFKInputVideo], asset);
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	NSError *error = nil;
	id<NFKInferenceBackend> vjepa2 = [NFKMLXVJEPA2 backendWithDirectoryURL:[NSURL fileURLWithPath:@"/nonexistent/vjepa2"]
																	  error:&error];
	XCTAssertNil(vjepa2);
	XCTAssertNotNil(error, @"the directory factory reads config.json for the geometry");
}

// Docs/examples.md: Audio → stems (Demucs v4), Dichotomous segmentation (IS-Net), and CodeFormer face
// restoration. Built with nil weights, which initializes each network at random.
- (void)testObjectiveCBuildsTheStemCutoutAndFaceBackends
{
	[NFKMLXISNet register];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"isnet"]);
	NFKAudioAsset *song = [NFKAudioAsset audioAssetWithFileURL:[NSURL fileURLWithPath:@"/tmp/song.wav"]];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{NFKInputAudio: song}];
	XCTAssertEqualObjects([request inputForKey:NFKInputAudio], song);
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	NSError *error = nil;
	id<NFKInferenceBackend> htdemucs = [NFKMLXHTDemucs backendWithWeightsURL:nil error:&error];
	XCTAssertEqualObjects(htdemucs.backendIdentifier, @"htdemucs", @"%@", error);
	XCTAssertTrue([htdemucs.supportedInputKeys containsObject:NFKInputAudio]);

	id<NFKInferenceBackend> dichotomous = [NFKMLXISNet backendWithWeightsURL:nil error:&error];
	XCTAssertEqualObjects(dichotomous.backendIdentifier, @"isnet", @"%@", error);
	XCTAssertTrue([dichotomous.supportedInputKeys containsObject:NFKInputImage]);

	id<NFKInferenceBackend> restorer = [NFKMLXCodeFormer photoBackendWithFidelity:0.5
																	   weightsURL:nil
															   detectorWeightsURL:nil
																			error:&error];
	XCTAssertEqualObjects(restorer.backendIdentifier, @"codeformer-photo", @"%@", error);
}

- (void)testObjectiveCFinishesAMatte
{
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	CGImageRef plate = [self examplePlate];
	NSError *error = nil;
	NFKMLXMatteRefiner *refiner = [[NFKMLXMatteRefiner alloc] init];
	refiner.clipBlack = 0.05;
	refiner.clipWhite = 0.95;
	refiner.minimumSpeckArea = 400;
	refiner.guidedFilterRadius = 8;
	CGImageRef matte = plate;                                   // any matting backend's NFKOutputMask
	CGImageRef refined = [refiner refineMatte:(__bridge id)matte plate:(__bridge id)plate
								 garbageMatte:nil coreMatte:nil error:&error];
	XCTAssertTrue(refined != NULL, @"%@", error);
	CGImageRef foreground = [refiner decontaminatedForegroundForPlate:(__bridge id)plate
																matte:(__bridge id)refined
																error:&error];
	CGImageRef composite = [refiner compositeForeground:(__bridge id)foreground
												  matte:(__bridge id)refined
										 overBackground:(__bridge id)plate
										lightWrapRadius:12
									  lightWrapStrength:0.5
												  error:&error];
	XCTAssertEqual(CGImageGetWidth(composite), (size_t)64, @"%@", error);

	NFKMLXMatteTemporalBlender *blender = [[NFKMLXMatteTemporalBlender alloc] init];
	CGImageRef steady = [blender blendMatte:(__bridge id)refined plate:(__bridge id)plate error:&error];
	XCTAssertTrue(steady != NULL, @"%@", error);
	CGImageRelease(plate);
}

// Docs/examples.md: Wan 2.2 T2V-A14B and I2V-A14B. One generator reads both releases; the image-to-video
// release starts the clip from NFKInputImage, and a Wan 2.2 LoRA merges into one expert:
//   NFKMLXWanVideoGenerator *i2v = [NFKMLXWanVideoGenerator generatorWithDirectoryURL:dir
//                                      residency:NFKMLXResidencyAutomatic precision:NFKMLXWeightPrecisionCheckpoint
//                                      quantizationBits:4 error:&error];
//   NSArray *frames = [i2v framesForPrompt:@"..." image:first lastImage:NULL negativePrompt:nil
//                                   frames:81 width:832 height:480 seed:0 error:&error];
- (void)testObjectiveCReachesWan22Experts
{
	XCTAssertTrue([NFKMLXWanVideoGenerator respondsToSelector:NSSelectorFromString(
		@"generatorWithDirectoryURL:residency:precision:quantizationBits:error:")]);
	XCTAssertTrue([NFKMLXWanVideoGenerator respondsToSelector:NSSelectorFromString(
		@"backendWithDirectoryURL:residency:precision:quantizationBits:error:")]);
	for (NSString *selector in @[ @"framesForPrompt:image:lastImage:negativePrompt:frames:width:height:seed:error:",
								  @"addAdapterAtURL:scale:expert:error:", @"lowNoiseGuidance", @"setLowNoiseGuidance:",
								  @"hasExperts", @"isImageToVideo", @"startsFromImage", @"quantizationBits",
								  @"streamedLayerCount" ]) {
		XCTAssertTrue([NFKMLXWanVideoGenerator instancesRespondToSelector:NSSelectorFromString(selector)], @"-%@", selector);
	}
	XCTAssertEqualObjects(NFKMLXWanVideoGenerator.textToVideoExpertsRepo, @"Wan-AI/Wan2.2-T2V-A14B-Diffusers");
	XCTAssertEqualObjects(NFKMLXGenerationParameterKey.lowNoiseGuidanceScale, @"NFKMLXParameterLowNoiseGuidanceScale");
	XCTAssertEqualObjects(NFKMLXVideoInputKey.lastImage, @"NFKMLXInputLastImage");
	XCTAssertNotEqual(NFKMLXWanExpertHighNoise, NFKMLXWanExpertLowNoise);
	[NFKMLXReferenceModels registerAll];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"wan2.2-t2v-a14b"]);
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"wan2.2-i2v-a14b"]);
}

// Docs/examples.md: Wan 2.2 Animate. The generator assembles a diffusers release directory and animates a
// reference image with a driving clip; its backend reads NFKInputImage and NFKInputVideo:
//   NFKMLXWanAnimateGenerator *animator = [NFKMLXWanAnimateGenerator generatorWithDirectoryURL:dir
//                                                                                     residency:NFKMLXResidencyAutomatic
//                                                                                         error:&error];
//   NSArray *frames = [animator framesForReferenceImage:character drivingFrames:motion drivingFramesPerSecond:30
//                                                 prompt:@"..." negativePrompt:nil seed:0 error:&error];
- (void)testObjectiveCReachesWanAnimate
{
	for (NSString *selector in @[ @"generatorWithDirectoryURL:error:", @"generatorWithDirectoryURL:residency:error:",
								  @"generatorWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"generatorWithVariant:repo:revision:cacheDirectoryURL:residency:error:",
								  @"generatorWithVariant:repo:revision:cacheDirectoryURL:residency:completionHandler:",
								  @"backendWithDirectoryURL:error:", @"backendWithDirectoryURL:residency:error:",
								  @"backendWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"backendWithVariant:repo:revision:cacheDirectoryURL:residency:error:",
								  @"backendWithVariant:repo:revision:cacheDirectoryURL:residency:completionHandler:",
								  @"register" ]) {
		XCTAssertTrue([NFKMLXWanAnimateGenerator respondsToSelector:NSSelectorFromString(selector)], @"+%@", selector);
	}
	for (NSString *selector in @[ @"inferenceBackend", @"framesForReferenceImage:drivingFrames:drivingFramesPerSecond:prompt:negativePrompt:seed:error:",
								  @"setSegmentLength:", @"setCarriedFrames:", @"setSteps:", @"setGuidance:", @"streamedLayerCount",
								  @"quantizationBits", @"holdsStagesResident", @"addAdapterAtURL:scale:error:",
								  @"removeAdapters", @"adapterCount" ]) {
		XCTAssertTrue([NFKMLXWanAnimateGenerator instancesRespondToSelector:NSSelectorFromString(selector)], @"-%@", selector);
	}
	XCTAssertEqualObjects(NFKMLXGenerationParameterKey.segmentLength, @"NFKMLXParameterSegmentLength");
	XCTAssertEqualObjects(NFKMLXGenerationParameterKey.carriedFrames, @"NFKMLXParameterCarriedFrames");
	XCTAssertNotEqual(NFKMLXWanAnimateVariantStandard, NFKMLXWanAnimateVariantDistilled);
	NSError *error = nil;
	XCTAssertNil([NFKMLXWanAnimateGenerator generatorWithDirectoryURL:[NSURL fileURLWithPath:@"/nonexistent-wan-animate"]
															 residency:NFKMLXResidencyAutomatic error:&error]);
	XCTAssertNotNil(error);
	[NFKMLXReferenceModels registerAll];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:NFKMLXWanAnimateGenerator.modelName]);
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:NFKMLXWanAnimateGenerator.distilledModelName]);
}

// Docs/examples.md: Wan 2.2 Fun. The generator assembles an original-layout release directory; its backend reads
// NFKInputPrompt with a control video, start and end images, a reference image, or a camera trajectory:
//   NFKMLXWanFunGenerator *fun = [NFKMLXWanFunGenerator generatorWithDirectoryURL:dir residency:NFKMLXResidencyAutomatic
//                                                                           error:&error];
//   NSArray *frames = [fun framesForPrompt:@"..." negativePrompt:nil controlFrames:poses startImage:NULL endImage:NULL
//                           referenceImage:dancer cameraTrajectory:nil frames:81 width:832 height:480 seed:0 error:&error];
- (void)testObjectiveCReachesWanFun
{
	for (NSString *selector in @[ @"generatorWithDirectoryURL:error:", @"generatorWithDirectoryURL:residency:error:",
								  @"generatorWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"generatorWithVariant:repo:revision:cacheDirectoryURL:residency:error:",
								  @"generatorWithVariant:repo:revision:cacheDirectoryURL:residency:completionHandler:",
								  @"backendWithDirectoryURL:error:", @"backendWithDirectoryURL:residency:error:",
								  @"backendWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"backendWithVariant:repo:revision:cacheDirectoryURL:residency:error:",
								  @"backendWithVariant:repo:revision:cacheDirectoryURL:residency:completionHandler:",
								  @"register" ]) {
		XCTAssertTrue([NFKMLXWanFunGenerator respondsToSelector:NSSelectorFromString(selector)], @"+%@", selector);
	}
	for (NSString *selector in @[ @"inferenceBackend",
								  @"framesForPrompt:negativePrompt:controlFrames:startImage:endImage:referenceImage:cameraTrajectory:frames:width:height:seed:error:",
								  @"setSteps:", @"setGuidance:", @"streamedLayerCount", @"quantizationBits", @"holdsStagesResident",
								  @"addAdapterAtURL:scale:expert:error:", @"removeAdapters", @"adapterCount" ]) {
		XCTAssertTrue([NFKMLXWanFunGenerator instancesRespondToSelector:NSSelectorFromString(selector)], @"-%@", selector);
	}
	NSError *error = nil;
	NFKMLXWanCameraTrajectory *trajectory = [[NFKMLXWanCameraTrajectory alloc]
		initWithPoseFileContents:@"source\n0 0.53 0.95 0.5 0.5 0 0 1 0 0 0 0 1 0 0 0 0 1 0\n" error:&error];
	XCTAssertEqual(trajectory.frameCount, 1);
	XCTAssertNil([NFKMLXWanFunGenerator generatorWithDirectoryURL:[NSURL fileURLWithPath:@"/nonexistent-wan-fun"]
														 residency:NFKMLXResidencyAutomatic error:&error]);
	XCTAssertNotNil(error);
	[NFKMLXReferenceModels registerAll];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"wan2.2-fun-a14b-control-camera"]);
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:@"wan2.2-vace-fun-a14b"]);
	XCTAssertNotEqual(NFKMLXWanFunVariantVaceA14B, NFKMLXWanFunVariantControlA14B);
}

// Docs/examples.md: Wan 2.2 S2V. The generator assembles the original-layout release directory; its backend reads
// NFKInputPrompt, NFKInputImage (the reference), NFKInputAudio (16 kHz speech), and a pose video under NFKInputVideo:
//   NFKMLXWanS2VGenerator *s2v = [NFKMLXWanS2VGenerator generatorWithDirectoryURL:dir residency:NFKMLXResidencyAutomatic
//                                                                           error:&error];
//   NSArray *frames = [s2v framesForPrompt:@"..." negativePrompt:nil referenceImage:portrait audio:wavData poseFrames:nil
//                      startsFromReference:NO segments:0 seed:0 error:&error];
- (void)testObjectiveCReachesWanS2V
{
	for (NSString *selector in @[ @"generatorWithDirectoryURL:error:", @"generatorWithDirectoryURL:residency:error:",
								  @"generatorWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"generatorWithRepo:revision:cacheDirectoryURL:residency:error:",
								  @"generatorWithRepo:revision:cacheDirectoryURL:residency:completionHandler:",
								  @"backendWithDirectoryURL:error:", @"backendWithDirectoryURL:residency:error:",
								  @"backendWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"backendWithRepo:revision:cacheDirectoryURL:residency:error:",
								  @"backendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:",
								  @"register" ]) {
		XCTAssertTrue([NFKMLXWanS2VGenerator respondsToSelector:NSSelectorFromString(selector)], @"+%@", selector);
	}
	for (NSString *selector in @[ @"inferenceBackend",
								  @"framesForPrompt:negativePrompt:referenceImage:audio:poseFrames:startsFromReference:segments:seed:error:",
								  @"setSteps:", @"setGuidance:", @"setShift:", @"setFramesPerSegment:", @"setMaximumArea:",
								  @"streamedLayerCount", @"quantizationBits", @"holdsStagesResident", @"addAdapterAtURL:scale:error:",
								  @"removeAdapters", @"adapterCount" ]) {
		XCTAssertTrue([NFKMLXWanS2VGenerator instancesRespondToSelector:NSSelectorFromString(selector)], @"-%@", selector);
	}
	XCTAssertEqualObjects(NFKMLXGenerationParameterKey.segmentCount, @"NFKMLXParameterSegmentCount");
	XCTAssertEqualObjects(NFKMLXGenerationParameterKey.startsFromReference, @"NFKMLXParameterStartsFromReference");
	XCTAssertEqualObjects(NFKMLXGenerationParameterKey.flowShift, @"NFKMLXParameterFlowShift");
	NSError *error = nil;
	XCTAssertNil([NFKMLXWanS2VGenerator generatorWithDirectoryURL:[NSURL fileURLWithPath:@"/nonexistent-wan-s2v"]
														 residency:NFKMLXResidencyAutomatic error:&error]);
	XCTAssertNotNil(error);
	[NFKMLXReferenceModels registerAll];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:NFKMLXWanS2VGenerator.modelName]);
}

- (void)testObjectiveCReachesWanDancer
{
	for (NSString *selector in @[ @"generatorWithDirectoryURL:error:", @"generatorWithDirectoryURL:residency:error:",
								  @"generatorWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"generatorWithDirectoryURL:precision:error:",
								  @"generatorWithRepo:revision:cacheDirectoryURL:residency:error:",
								  @"generatorWithRepo:revision:cacheDirectoryURL:residency:completionHandler:",
								  @"backendWithDirectoryURL:error:", @"backendWithDirectoryURL:residency:error:",
								  @"backendWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"backendWithRepo:revision:cacheDirectoryURL:residency:error:",
								  @"backendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:",
								  @"register" ]) {
		XCTAssertTrue([NFKMLXWanDancerGenerator respondsToSelector:NSSelectorFromString(selector)], @"+%@", selector);
	}
	for (NSString *selector in @[ @"inferenceBackend",
								  @"framesForPrompt:localPrompt:negativePrompt:referenceImage:music:sampleRate:seed:error:",
								  @"setGlobalSteps:", @"setLocalSteps:", @"setGuidance:", @"setShift:", @"setWidth:", @"setHeight:",
								  @"setSkipsBlock:", @"streamedLayerCount", @"quantizationBits", @"holdsStagesResident",
								  @"addAdapterAtURL:scale:global:error:", @"removeAdapters", @"adapterCount" ]) {
		XCTAssertTrue([NFKMLXWanDancerGenerator instancesRespondToSelector:NSSelectorFromString(selector)], @"-%@", selector);
	}
	XCTAssertEqualObjects(NFKMLXVideoInputKey.localPrompt, @"NFKMLXInputLocalPrompt");
	XCTAssertEqualObjects(NFKMLXGenerationParameterKey.keyframeSteps, @"NFKMLXParameterKeyframeSteps");
	XCTAssertEqual(NFKMLXWanDancerGenerator.framesPerClip, 149);
	NSError *error = nil;
	XCTAssertNil([NFKMLXWanDancerGenerator generatorWithDirectoryURL:[NSURL fileURLWithPath:@"/nonexistent-wan-dancer"]
														   residency:NFKMLXResidencyAutomatic error:&error]);
	XCTAssertNotNil(error);
	[NFKMLXReferenceModels registerAll];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:NFKMLXWanDancerGenerator.modelName]);
}

- (void)testObjectiveCReachesSkyReelsV2
{
	for (NSString *selector in @[ @"generatorWithDirectoryURL:error:", @"generatorWithDirectoryURL:residency:error:",
								  @"generatorWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"generatorWithRepo:revision:cacheDirectoryURL:residency:error:",
								  @"generatorWithRepo:revision:cacheDirectoryURL:residency:completionHandler:",
								  @"backendWithDirectoryURL:error:", @"backendWithDirectoryURL:residency:error:",
								  @"backendWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"backendWithRepo:revision:cacheDirectoryURL:residency:error:",
								  @"backendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:",
								  @"generatorWithDirectoryURL:variant:residency:error:",
								  @"generatorWithDirectoryURL:variant:residency:precision:quantizationBits:error:",
								  @"generatorWithVariant:repo:revision:cacheDirectoryURL:residency:error:",
								  @"generatorWithVariant:repo:revision:cacheDirectoryURL:residency:completionHandler:",
								  @"backendWithDirectoryURL:variant:residency:error:",
								  @"backendWithDirectoryURL:variant:residency:precision:quantizationBits:error:",
								  @"backendWithVariant:repo:revision:cacheDirectoryURL:residency:error:",
								  @"backendWithVariant:repo:revision:cacheDirectoryURL:residency:completionHandler:",
								  @"variantForModelName:", @"releaseRepoForVariant:", @"register" ]) {
		XCTAssertTrue([NFKMLXSkyReelsV2Generator respondsToSelector:NSSelectorFromString(selector)], @"+%@", selector);
	}
	for (NSString *selector in @[ @"inferenceBackend", @"variant",
								  @"framesForPrompt:negativePrompt:frames:width:height:seed:error:",
								  @"framesForPrompt:image:lastImage:negativePrompt:frames:width:height:seed:error:",
								  @"framesForPrompt:extendingFrames:negativePrompt:frames:width:height:seed:error:",
								  @"setSteps:", @"setGuidance:", @"setImageGuidance:", @"setFlowShift:", @"setImageFlowShift:",
								  @"setArStep:", @"setCausalBlockSize:", @"setBaseFrames:", @"setOverlapHistory:",
								  @"setAddNoiseCondition:", @"setFramesPerSecond:", @"readsFrameRate", @"streamedLayerCount",
								  @"quantizationBits", @"holdsStagesResident", @"addAdapterAtURL:scale:error:", @"removeAdapters",
								  @"adapterCount" ]) {
		XCTAssertTrue([NFKMLXSkyReelsV2Generator instancesRespondToSelector:NSSelectorFromString(selector)], @"-%@", selector);
	}
	XCTAssertEqualObjects(NFKMLXVideoInputKey.sourceVideo, @"NFKMLXInputSourceVideo");
	XCTAssertEqualObjects(NFKMLXGenerationParameterKey.autoregressiveStep, @"NFKMLXParameterAutoregressiveStep");
	XCTAssertEqualObjects(NFKMLXGenerationParameterKey.causalBlockSize, @"NFKMLXParameterCausalBlockSize");
	XCTAssertEqualObjects(NFKMLXGenerationParameterKey.baseFrameCount, @"NFKMLXParameterBaseFrameCount");
	XCTAssertEqualObjects(NFKMLXGenerationParameterKey.overlapFrameCount, @"NFKMLXParameterOverlapFrameCount");
	XCTAssertEqualObjects(NFKMLXGenerationParameterKey.prefixNoiseCondition, @"NFKMLXParameterPrefixNoiseCondition");
	NSError *error = nil;
	XCTAssertNil([NFKMLXSkyReelsV2Generator generatorWithDirectoryURL:[NSURL fileURLWithPath:@"/nonexistent-skyreels-v2"]
															residency:NFKMLXResidencyAutomatic error:&error]);
	XCTAssertNotNil(error);
	error = nil;
	XCTAssertNil([NFKMLXSkyReelsV2Generator backendWithDirectoryURL:[NSURL fileURLWithPath:@"/nonexistent-skyreels-v2"]
															variant:NFKMLXSkyReelsV2VariantResolution720P
														  residency:NFKMLXResidencyAutomatic error:&error]);
	XCTAssertNotNil(error);
	XCTAssertEqual([NFKMLXSkyReelsV2Generator variantForModelName:@"skyreels-v2-df-14b-720p"],
				   NFKMLXSkyReelsV2VariantResolution720P);
	XCTAssertEqualObjects([NFKMLXSkyReelsV2Generator releaseRepoForVariant:NFKMLXSkyReelsV2VariantResolution720P],
						  NFKMLXSkyReelsV2Generator.highResolutionReleaseRepo);
	[NFKMLXReferenceModels registerAll];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:NFKMLXSkyReelsV2Generator.modelName]);
}

- (void)testObjectiveCReachesSelfForcing
{
	for (NSString *selector in @[ @"generatorWithDirectoryURL:error:", @"generatorWithDirectoryURL:residency:error:",
								  @"generatorWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"generatorWithCheckpointURL:baseDirectoryURL:residency:precision:quantizationBits:error:",
								  @"generatorWithRepo:revision:cacheDirectoryURL:residency:error:",
								  @"generatorWithRepo:revision:cacheDirectoryURL:residency:completionHandler:",
								  @"backendWithDirectoryURL:error:", @"backendWithDirectoryURL:residency:error:",
								  @"backendWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"backendWithRepo:revision:cacheDirectoryURL:residency:error:",
								  @"backendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:",
								  @"maximumLatentFramesForWidth:height:", @"register" ]) {
		XCTAssertTrue([NFKMLXSelfForcingGenerator respondsToSelector:NSSelectorFromString(selector)], @"+%@", selector);
	}
	for (NSString *selector in @[ @"inferenceBackend", @"framesForPrompt:frames:width:height:seed:error:",
								  @"setDenoisingSteps:", @"setShift:", @"setFramesPerBlock:", @"setContextTimestep:",
								  @"setFramesPerSecond:", @"quantizationBits", @"holdsStagesResident" ]) {
		XCTAssertTrue([NFKMLXSelfForcingGenerator instancesRespondToSelector:NSSelectorFromString(selector)], @"-%@", selector);
	}
	XCTAssertEqual([NFKMLXSelfForcingGenerator maximumLatentFramesForWidth:832 height:480], 21);
	NSError *error = nil;
	XCTAssertNil([NFKMLXSelfForcingGenerator generatorWithDirectoryURL:[NSURL fileURLWithPath:@"/nonexistent-self-forcing"]
															 residency:NFKMLXResidencyAutomatic error:&error]);
	XCTAssertNotNil(error);
	[NFKMLXReferenceModels registerAll];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:NFKMLXSelfForcingGenerator.modelName]);
}

// SkyReels V3 reference-to-video: the factories, the frames call, and the registry name.
- (void)testObjectiveCReachesSkyReelsV3Reference
{
	for (NSString *selector in @[ @"generatorWithDirectoryURL:error:", @"generatorWithDirectoryURL:residency:error:",
								  @"generatorWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"generatorWithRepo:revision:cacheDirectoryURL:residency:error:",
								  @"generatorWithRepo:revision:cacheDirectoryURL:residency:completionHandler:",
								  @"backendWithDirectoryURL:error:", @"backendWithDirectoryURL:residency:error:",
								  @"backendWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"backendWithRepo:revision:cacheDirectoryURL:residency:error:",
								  @"backendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:", @"register" ]) {
		XCTAssertTrue([NFKMLXSkyReelsV3ReferenceGenerator respondsToSelector:NSSelectorFromString(selector)], @"+%@", selector);
	}
	for (NSString *selector in @[ @"inferenceBackend", @"framesForPrompt:references:negativePrompt:seconds:seed:error:",
								  @"addAdapterAtURL:scale:error:", @"removeAdapters", @"setSteps:", @"setGuidance:",
								  @"setImageGuidance:", @"setFlowShift:", @"setResolution:", @"setFramesPerSecond:",
								  @"quantizationBits", @"streamedLayerCount", @"holdsStagesResident" ]) {
		XCTAssertTrue([NFKMLXSkyReelsV3ReferenceGenerator instancesRespondToSelector:NSSelectorFromString(selector)], @"-%@", selector);
	}
	XCTAssertEqualObjects(NFKMLXGenerationParameterKey.referenceGuidanceScale, @"NFKMLXParameterReferenceGuidanceScale");
	[NFKMLXReferenceModels registerAll];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:NFKMLXSkyReelsV3ReferenceGenerator.modelName]);
}

// SkyReels V3 video extension: the factories, the frames call, the modes, and the registry name.
- (void)testObjectiveCReachesSkyReelsV3Extension
{
	for (NSString *selector in @[ @"generatorWithDirectoryURL:error:", @"generatorWithDirectoryURL:residency:error:",
								  @"generatorWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"generatorWithRepo:revision:cacheDirectoryURL:residency:error:",
								  @"generatorWithRepo:revision:cacheDirectoryURL:residency:completionHandler:",
								  @"backendWithDirectoryURL:error:", @"backendWithDirectoryURL:residency:error:",
								  @"backendWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"backendWithRepo:revision:cacheDirectoryURL:residency:error:",
								  @"backendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:", @"register" ]) {
		XCTAssertTrue([NFKMLXSkyReelsV3ExtensionGenerator respondsToSelector:NSSelectorFromString(selector)], @"+%@", selector);
	}
	for (NSString *selector in @[ @"inferenceBackend", @"framesForPrompt:extendingFrames:mode:seconds:negativePrompt:seed:error:",
								  @"addAdapterAtURL:scale:mode:error:", @"removeAdapters", @"adapterCountForMode:", @"setSteps:",
								  @"setGuidance:", @"setFlowShift:", @"setResolution:", @"setFramesPerSecond:",
								  @"quantizationBits", @"streamedLayerCount", @"holdsStagesResident" ]) {
		XCTAssertTrue([NFKMLXSkyReelsV3ExtensionGenerator instancesRespondToSelector:NSSelectorFromString(selector)], @"-%@", selector);
	}
	XCTAssertEqual(NFKMLXSkyReelsV3ExtensionModeShotSwitching, 1);
	XCTAssertEqual(NFKMLXSkyReelsV3ExtensionGenerator.conditionFrames, 25);
	XCTAssertEqualObjects(NFKMLXGenerationParameterKey.extensionMode, @"NFKMLXParameterExtensionMode");
	[NFKMLXReferenceModels registerAll];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:NFKMLXSkyReelsV3ExtensionGenerator.modelName]);
}

// SkyReels V3 talking avatar: the factories, the frames call, and the registry name.
- (void)testObjectiveCReachesSkyReelsV3Avatar
{
	for (NSString *selector in @[ @"generatorWithDirectoryURL:error:", @"generatorWithDirectoryURL:residency:error:",
								  @"generatorWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"generatorWithRepo:revision:cacheDirectoryURL:residency:error:",
								  @"generatorWithRepo:revision:cacheDirectoryURL:residency:completionHandler:",
								  @"backendWithDirectoryURL:error:", @"backendWithDirectoryURL:residency:error:",
								  @"backendWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"backendWithRepo:revision:cacheDirectoryURL:residency:error:",
								  @"backendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:", @"register" ]) {
		XCTAssertTrue([NFKMLXSkyReelsV3AvatarGenerator respondsToSelector:NSSelectorFromString(selector)], @"+%@", selector);
	}
	for (NSString *selector in @[ @"inferenceBackend", @"framesForPrompt:image:speech:negativePrompt:seed:error:",
								  @"addAdapterAtURL:scale:error:", @"removeAdapters", @"adapterCount", @"setSteps:",
								  @"setShift:", @"setTextGuidance:", @"setAudioGuidance:", @"setFramesPerClip:",
								  @"setMotionFrames:", @"setDroppedFrames:", @"setMaximumFrames:", @"setResolution:",
								  @"setConnectionPrompt:", @"framesPerSecond", @"quantizationBits", @"streamedLayerCount",
								  @"holdsStagesResident" ]) {
		XCTAssertTrue([NFKMLXSkyReelsV3AvatarGenerator instancesRespondToSelector:NSSelectorFromString(selector)], @"-%@", selector);
	}
	XCTAssertEqualObjects(NFKMLXGenerationParameterKey.audioGuidanceScale, @"NFKMLXParameterAudioGuidanceScale");
	[NFKMLXReferenceModels registerAll];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:NFKMLXSkyReelsV3AvatarGenerator.modelName]);
}

// Krea Realtime: the factories, the streaming session, and the registry name.
- (void)testObjectiveCReachesKreaRealtime
{
	for (NSString *selector in @[ @"generatorWithDirectoryURL:error:", @"generatorWithDirectoryURL:residency:error:",
								  @"generatorWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"generatorWithReleaseDirectoryURL:baseDirectoryURL:residency:error:",
								  @"generatorWithRepo:revision:cacheDirectoryURL:residency:error:",
								  @"generatorWithRepo:revision:cacheDirectoryURL:residency:completionHandler:",
								  @"backendWithDirectoryURL:error:", @"backendWithDirectoryURL:residency:error:",
								  @"backendWithDirectoryURL:residency:precision:quantizationBits:error:",
								  @"backendWithRepo:revision:cacheDirectoryURL:residency:error:",
								  @"backendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:", @"register" ]) {
		XCTAssertTrue([NFKMLXKreaRealtimeGenerator respondsToSelector:NSSelectorFromString(selector)], @"+%@", selector);
	}
	for (NSString *selector in @[ @"inferenceBackend", @"framesForPrompt:frames:width:height:seed:error:",
								  @"framesForPrompt:transformingFrames:strength:seed:error:", @"sessionWithWidth:height:seed:error:",
								  @"addAdapterAtURL:scale:error:", @"removeAdapters", @"adapterCount", @"setInferenceSteps:",
								  @"setShift:", @"framesPerBlock", @"contextFrames", @"setFramesPerSecond:", @"quantizationBits",
								  @"streamedLayerCount", @"holdsStagesResident" ]) {
		XCTAssertTrue([NFKMLXKreaRealtimeGenerator instancesRespondToSelector:NSSelectorFromString(selector)], @"-%@", selector);
	}
	for (NSString *selector in @[ @"framesForNextBlockWithPrompt:error:", @"framesForNextBlockWithPrompt:inputFrames:error:",
								  @"setStrength:", @"blockCount", @"width", @"height" ]) {
		XCTAssertTrue([NFKMLXKreaRealtimeSession instancesRespondToSelector:NSSelectorFromString(selector)], @"-%@", selector);
	}
	NSError *error = nil;
	XCTAssertNil([NFKMLXKreaRealtimeGenerator generatorWithDirectoryURL:[NSURL fileURLWithPath:@"/nonexistent-krea-realtime"]
															   residency:NFKMLXResidencyAutomatic error:&error]);
	XCTAssertNotNil(error);
	[NFKMLXReferenceModels registerAll];
	XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:NFKMLXKreaRealtimeGenerator.modelName]);
}

// LTX-2: each release by its variant, the registry name and the repository its download factories read.
- (void)testLTX2VariantsNameTheirReleases
{
	XCTAssertEqualObjects([NFKMLXLTX2Generator modelNameForVariant:NFKMLXLTX2VariantLtx23], @"ltx-2.3");
	XCTAssertEqualObjects([NFKMLXLTX2Generator modelNameForVariant:NFKMLXLTX2VariantLtx25], @"ltx-2.5");
	XCTAssertEqualObjects([NFKMLXLTX2Generator releaseRepoForVariant:NFKMLXLTX2VariantLtx23], @"diffusers/LTX-2.3-Diffusers");
	XCTAssertEqualObjects([NFKMLXLTX2Generator releaseRepoForVariant:NFKMLXLTX2VariantLtx25], @"Lightricks/LTX-2.5-Diffusers");
	XCTAssertNotNil(NFKMLXLTX2ParameterKey.spatioTemporalGuidanceScale);
	XCTAssertEqualObjects([NFKMLXLTX2Generator modelNameForVariant:NFKMLXLTX2VariantLtx25Full], @"ltx-2.5-full");
	XCTAssertEqualObjects([NFKMLXLTX2Generator releaseRepoForVariant:NFKMLXLTX2VariantLtx25Full], @"Lightricks/LTX-2.5-Diffusers");
	XCTAssertEqualObjects([NFKMLXLTX2Generator modelNameForVariant:NFKMLXLTX2VariantLtx23Distilled11], @"ltx-2.3-distilled-1.1");
	XCTAssertEqualObjects([NFKMLXLTX2Generator releaseRepoForVariant:NFKMLXLTX2VariantLtx23Distilled11], @"diffusers/LTX-2.3-Diffusers");
	XCTAssertEqualObjects([NFKMLXLTX2Generator transformerFileRepoForVariant:NFKMLXLTX2VariantLtx23Distilled11], @"Lightricks/LTX-2.3");
	XCTAssertEqualObjects([NFKMLXLTX2Generator transformerFileForVariant:NFKMLXLTX2VariantLtx23Distilled11],
						  @"ltx-2.3-22b-distilled-1.1.safetensors");
	XCTAssertNil([NFKMLXLTX2Generator transformerFileForVariant:NFKMLXLTX2VariantLtx23]);
}

// LTX-2.5's customization and front-end surface: a fine-tune's saved adapters apply to a generator, the duration
// head predicts a clip's length, the prompt enhancer rewrites a request, and a request asks for enhancement by key.
- (void)testLTX2AdaptersDurationAndEnhancementReachObjectiveC
{
	XCTAssertTrue([NFKMLXLTX2Generator instancesRespondToSelector:@selector(applyAdaptersAtURL:error:)]);
	XCTAssertTrue([NFKMLXLTX2Generator instancesRespondToSelector:@selector(predictedFrameCountForPrompt:error:)]);
	XCTAssertTrue([NFKMLXLTX2Generator instancesRespondToSelector:@selector(enhancedPrompt:error:)]);
	XCTAssertTrue([NFKMLXLTX2Generator respondsToSelector:@selector(generatorWithDirectoryURL:variant:residency:error:)]);
	XCTAssertTrue([NFKMLXLTX2Generator respondsToSelector:@selector(backendWithDirectoryURL:variant:residency:error:)]);
	XCTAssertTrue([NFKMLXLTX2PromptEnhancer respondsToSelector:@selector(enhancerWithDirectoryURL:error:)]);
	XCTAssertGreaterThan(NFKMLXLTX2PromptEnhancer.defaultSystemPrompt.length, 1000u);
	XCTAssertEqualObjects(NFKMLXLTX2ParameterKey.promptEnhancement, @"NFKMLXLTX2ParameterPromptEnhancement");
}

// LTX-2.5's distilled sampler: the generator's switch and the request key that sets it per request.
- (void)testLTX25AncestralSamplerIsReachable
{
	XCTAssertTrue([NFKMLXLTX2Generator instancesRespondToSelector:@selector(setSampler:)]);
	XCTAssertEqual(NFKMLXLTX2SamplerEuler, 0);
	XCTAssertEqual(NFKMLXLTX2SamplerEulerAncestral, 1);
	XCTAssertEqualObjects(NFKMLXLTX2ParameterKey.sampler, @"NFKMLXLTX2ParameterSampler");
}

// Docs/examples.md: Teaching the text reranker your own relevance. The settings and the entries; a run reads a
// release, which the Swift tests cover.
- (void)testModernBERTFineTuneReachesObjectiveC
{
	NFKMLXModernBERTFineTuneOptions *options = [[NFKMLXModernBERTFineTuneOptions alloc] init];
	XCTAssertEqual(options.batchSize, 8);
	XCTAssertEqual(options.trainable, NFKMLXModernBERTTrainableAll);
	XCTAssertEqualWithAccuracy(options.learningRate, 2e-5f, 1e-11);
	XCTAssertEqual(options.clipGradientNorm, 1.0f);
	XCTAssertEqual(options.maximumTokens, 8192);
	options.trainable = NFKMLXModernBERTTrainableHead;
	NFKTrainingRecipe *recipe = [NFKMLXTrainingEngine.sharedEngine recipeWithIdentifier:@"gte-reranker-modernbert-base/full"];
	XCTAssertEqualObjects([recipe settingWithKey:NFKMLXTrainingSettingKey.maximumTokens].defaultValue, @512);
	XCTAssertTrue([NFKMLXModernBERTReranker instancesRespondToSelector:
	               @selector(fineTuneWithQueries:documents:labels:options:error:)]);
	XCTAssertTrue([NFKMLXModernBERTReranker instancesRespondToSelector:
	               @selector(saveToDirectoryURL:releaseDirectoryURL:error:)]);
}

// Docs/examples.md: Retargeting DeepLabV3 or BiSeNet to your own classes. BiSeNetV2's settings and its entry; a run reads
// a release, which the Swift tests cover.
- (void)testBiSeNetV2FineTuneReachesObjectiveC
{
	NFKMLXBiSeNetV2FineTuneOptions *options = [[NFKMLXBiSeNetV2FineTuneOptions alloc] init];
	XCTAssertEqual(options.trainable, NFKMLXBiSeNetV2TrainableEverything);
	XCTAssertEqual(options.batchSize, 2);
	XCTAssertEqual(options.cropWidth, 1024);
	XCTAssertEqualWithAccuracy(options.learningRate, 5e-3f, 1e-9);

	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/bisenetv2.safetensors"];
	NSURL *output = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	NSError *error = nil;
	XCTAssertNil([NFKMLXBiSeNetV2 fineTuneWithWeightsURL:absent images:@[] labelMaps:@[] options:options outputURL:output
	                                               error:&error]);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Fine-tuning an upscaler. The settings and both entries; a run reads a release, which the Swift tests
// cover.
- (void)testUpscalerFineTuneReachesObjectiveC
{
	NFKMLXSuperResolutionFineTuneOptions *options = [[NFKMLXSuperResolutionFineTuneOptions alloc] init];
	XCTAssertEqual(options.trainable, NFKMLXSuperResolutionTrainableEverything);
	XCTAssertEqual(options.batchSize, 4);
	XCTAssertEqual(options.averageDecay, 0);

	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/upscaler.safetensors"];
	NSURL *output = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	NSError *error = nil;
	XCTAssertNil([NFKMLXSwinIR fineTuneWithVariant:NFKMLXSwinIRVariantLightweightSRX2 weightsURL:absent images:@[]
	                                   smallImages:nil options:options outputURL:output error:&error]);
	XCTAssertNotNil(error);
	error = nil;
	XCTAssertNil([NFKMLXHAT fineTuneWithVariant:NFKMLXHATVariantBase weightsURL:absent images:@[]
	                                smallImages:nil options:options outputURL:output error:&error]);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Fine-tuning a video upscaler. The settings and the entry; a run reads the release, which the Swift tests
// cover.
- (void)testVideoUpscalerFineTuneReachesObjectiveC
{
	NFKMLXVideoSRFineTuneOptions *options = [[NFKMLXVideoSRFineTuneOptions alloc] init];
	XCTAssertEqual(options.trainable, NFKMLXVideoSRTrainableEverything);
	XCTAssertEqual(options.framesPerExample, 15);
	XCTAssertEqualWithAccuracy(options.learningRate, 2e-4, 1e-9);

	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/basicvsr.safetensors"];
	NSURL *output = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	NSError *error = nil;
	XCTAssertNil([NFKMLXVideoSR fineTuneWithWeightsURL:absent clips:@[] smallClips:nil options:options outputURL:output
	                                             error:&error]);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Teaching SGMSE+ and StoRM your own room. The settings and both entries; a run reads the release, which
// the Swift tests cover.
- (void)testSGMSEAndStoRMFineTunesReachObjectiveC
{
	NFKMLXSGMSEFineTuneOptions *options = [[NFKMLXSGMSEFineTuneOptions alloc] init];
	XCTAssertEqual(options.batchSize, 1);
	XCTAssertEqual(options.framesPerExample, 256);
	XCTAssertEqualWithAccuracy(options.learningRate, 1e-4, 1e-9);

	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/sgmse.safetensors"];
	NSURL *output = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	NSError *error = nil;
	XCTAssertNil([NFKMLXSGMSE fineTuneWithWeightsURL:absent noisyClips:@[] cleanClips:@[] options:options outputURL:output
	                                           error:&error]);
	XCTAssertNotNil(error);
	error = nil;
	XCTAssertNil([NFKMLXStoRM fineTuneWithWeightsURL:absent noisyClips:@[] cleanClips:@[] options:options outputURL:output
	                                           error:&error]);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Teaching pose estimation your own joints. The labels, the settings, and both entries; a run reads a
// release, which the Swift tests cover.
- (void)testPoseFineTuneReachesObjectiveC
{
	NFKKeypoint *nose = [NFKKeypoint keypointWithName:@"nose" index:0 position:CGPointMake(0.4, 0.2) confidence:1];
	NFKMLXPoseTrainingPicture *picture = [[NFKMLXPoseTrainingPicture alloc] initWithImage:NSNull.null pose:@[ nose ] person:nil];
	XCTAssertEqual(picture.pose.count, 1u);
	NSArray *pairs = @[ @[ @2, @3 ] ];
	NFKMLXPoseSkeleton *skeleton = [[NFKMLXPoseSkeleton alloc] initWithFlipPairs:pairs upperBody:@[]];
	XCTAssertEqualObjects(skeleton.flipPairs, pairs);
	XCTAssertEqual(NFKMLXPoseSkeleton.cocoSkeleton.flipPairs.count, 8u);

	NFKMLXPoseFineTuneOptions *options = [[NFKMLXPoseFineTuneOptions alloc] init];
	XCTAssertEqual(options.trainable, NFKMLXPoseTrainableEverything);
	XCTAssertEqual(options.batchSize, 8);
	XCTAssertTrue(options.augments);
	options.skeleton = skeleton;
	options.keypointCount = 6;

	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/vitpose.safetensors"];
	NSURL *output = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	NSError *error = nil;
	XCTAssertNil([NFKMLXVitPose fineTuneWithVariant:NFKMLXVitPoseVariantBase weightsURL:absent pictures:@[] options:options
	                                      outputURL:output error:&error]);
	XCTAssertNotNil(error);
	error = nil;
	XCTAssertNil([NFKMLXPose fineTuneWithWeightsURL:absent pictures:@[] options:options outputURL:output error:&error]);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Teaching background removal your own subjects. The settings and both entries; a run reads a
// release, which the Swift tests cover.
- (void)testBackgroundRemovalFineTuneReachesObjectiveC
{
	NFKMLXMatteFineTuneOptions *options = [[NFKMLXMatteFineTuneOptions alloc] init];
	XCTAssertEqual(options.trainable, NFKMLXMatteTrainableEverything);
	XCTAssertEqualWithAccuracy(options.learningRate, 1e-3f, 1e-9);
	XCTAssertEqual(options.batchSize, 1);
	XCTAssertEqual(options.side, 0);

	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/isnet.pth"];
	NSURL *output = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	NSError *error = nil;
	XCTAssertNil([NFKMLXISNet fineTuneWithWeightsURL:absent images:@[] mattes:@[] options:options outputURL:output error:&error]);
	XCTAssertNotNil(error);
	error = nil;
	XCTAssertNil([NFKMLXU2Net fineTuneWithVariant:NFKMLXU2NetVariantLight weightsURL:absent images:@[] mattes:@[]
	                                      options:options outputURL:output error:&error]);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Fitting portrait matting to your own pictures. Both entries; a run reads a release, which the Swift
// tests cover.
- (void)testMODNetTrainingReachesObjectiveC
{
	NFKMLXMatteFineTuneOptions *options = [[NFKMLXMatteFineTuneOptions alloc] init];
	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/modnet.safetensors"];
	NSURL *output = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	NSError *error = nil;
	XCTAssertNil([NFKMLXMODNet fineTuneWithWeightsURL:absent images:@[] mattes:@[] options:options outputURL:output error:&error]);
	XCTAssertNotNil(error);
	error = nil;
	XCTAssertNil([NFKMLXMODNet adaptWithWeightsURL:absent images:@[] options:options outputURL:output error:&error]);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Teaching DeepFilterNet3 your own speech and noise. The settings and both entries; a run reads the
// release, which the Swift tests cover.
- (void)testDeepFilterNetFineTuneReachesObjectiveC
{
	NFKMLXDeepFilterNetFineTuneOptions *options = [[NFKMLXDeepFilterNetFineTuneOptions alloc] init];
	XCTAssertEqual(options.batchSize, 4);
	XCTAssertEqualWithAccuracy(options.learningRate, 1e-4, 1e-9);
	XCTAssertEqualWithAccuracy(options.secondsPerExample, 3.0, 0);

	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/deepfilternet.safetensors"];
	NSURL *output = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	NSError *error = nil;
	XCTAssertNil([NFKMLXDeepFilterNet_Factory fineTuneWithWeightsURL:absent speechClips:@[] noiseClips:@[] options:options
	                                                       outputURL:output error:&error]);
	XCTAssertNotNil(error);
	error = nil;
	XCTAssertNil([NFKMLXDeepFilterNet_Factory fineTuneWithWeightsURL:absent noisyClips:@[] cleanClips:@[] options:options
	                                                       outputURL:output error:&error]);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Teaching the high-resolution background remover your own subjects. The settings and the entry; a run
// reads a release, which the Swift tests cover.
- (void)testBiRefNetFineTuneReachesObjectiveC
{
	NFKMLXBiRefNetFineTuneOptions *options = [[NFKMLXBiRefNetFineTuneOptions alloc] init];
	XCTAssertEqual(options.task, NFKMLXBiRefNetTaskGeneral);
	XCTAssertEqual(options.trainable, NFKMLXMatteTrainableDecoder);
	XCTAssertEqual(options.learningRate, 0.0f);
	XCTAssertEqual(options.closingPasses, 0);
	options.task = NFKMLXBiRefNetTaskMatting;
	XCTAssertEqual(options.task, NFKMLXBiRefNetTaskMatting);

	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/birefnet.safetensors"];
	NSURL *output = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	NSError *error = nil;
	XCTAssertNil([NFKMLXBiRefNet fineTuneWithWeightsURL:absent images:@[] mattes:@[] options:options outputURL:output error:&error]);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Fine-tuning TripoSG on your own objects. The fine-tune's settings, its entry, and the factory
// that holds the adapter file it writes; a run reads the release, which the Swift parity tests cover.
- (void)testTripoSGFineTuneReachesObjectiveC
{
	NFKMLXTripoSGFineTuneOptions *options = [[NFKMLXTripoSGFineTuneOptions alloc] init];
	XCTAssertEqual(options.rank, 16);
	XCTAssertEqualWithAccuracy(options.learningRate, 5e-5f, 1e-12);
	XCTAssertEqualWithAccuracy(options.weightDecay, 0.01f, 1e-9);
	XCTAssertEqual(options.surfacePoints, 20480);
	for (NSString *identifier in @[ @"triposg/lora", @"triposg-scribble/lora", @"midi-3d/lora" ]) {
		NFKTrainingRecipe *recipe = [NFKMLXTrainingEngine.sharedEngine recipeWithIdentifier:identifier];
		XCTAssertEqualObjects(recipe.outputKind, NFKTrainingOutputKindAdapter);
		XCTAssertEqualObjects([recipe settingWithKey:NFKTrainingSettingRank].defaultValue, @16);
	}
	XCTAssertEqual(options.latentDraw, NFKMLXTripoSGLatentDrawSample);
	XCTAssertEqual(options.precision, NFKMLXTripoSGPrecisionFloat32);
	options.precision = NFKMLXTripoSGPrecisionBfloat16;
	options.quantizationBits = 8;
	options.adaptsFeedForward = YES;
	XCTAssertTrue([NFKMLXTripoSGFineTuning respondsToSelector:
	               @selector(fineTuneWithDirectoryURL:birefnetWeightsURL:meshes:images:prompts:options:adapterURL:error:)]);
	XCTAssertTrue([NFKMLXTripoSGFactory respondsToSelector:
	               @selector(backendWithVariant:directoryURL:birefnetWeightsURL:residency:adapterURLs:strengths:error:)]);
}

// Docs/examples.md: Teaching SmolVLM2 your own images and questions. The fine-tune's settings, its entry, and
// the factory that loads the directory it writes; a run reads a release, which the Swift tests cover.
- (void)testSmolVLMFineTuneReachesObjectiveC
{
	NFKMLXSmolVLMFineTuneOptions *options = [[NFKMLXSmolVLMFineTuneOptions alloc] init];
	XCTAssertEqual(options.rank, 8);
	XCTAssertEqualWithAccuracy(options.alpha, 8.0f, 1e-6);
	XCTAssertEqualWithAccuracy(options.dropout, 0.1f, 1e-6);
	XCTAssertEqualWithAccuracy(options.learningRate, NFKMLXSmolVLM.referenceLearningRate, 1e-12);
	XCTAssertEqual(options.warmupSteps, 50);
	XCTAssertEqual(NFKMLXSmolVLM.referenceAccumulationSteps, 16);
	XCTAssertTrue(options.adaptsVision);
	options.accumulationSteps = NFKMLXSmolVLM.referenceAccumulationSteps;
	XCTAssertTrue([NFKMLXSmolVLMFineTuning respondsToSelector:
	               @selector(fineTuneWithDirectoryURL:images:questions:answers:options:outputDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXSmolVLM respondsToSelector:@selector(backendWithDirectoryURL:error:)]);
}

// Docs/examples.md: Teaching Qwen3-VL your own images and conversations. The fine-tune's settings, its entry,
// and the factory that loads the adapter it writes; a run reads a release, which the Swift tests cover.
- (void)testQwen3VLFineTuneReachesObjectiveC
{
	NFKMLXQwen3VLFineTuneOptions *options = [[NFKMLXQwen3VLFineTuneOptions alloc] init];
	XCTAssertEqual(options.rank, 8);
	XCTAssertEqualWithAccuracy(options.alpha, 16.0f, 1e-6);
	XCTAssertEqualWithAccuracy(options.dropout, 0.05f, 1e-6);
	XCTAssertEqualWithAccuracy(options.learningRate, NFKMLXQwen3VL.referenceLearningRate, 1e-12);
	XCTAssertEqualWithAccuracy(options.warmupRatio, 0.03, 1e-12);
	XCTAssertEqual(options.maximumPixels, NFKMLXQwen3VL.referenceMaximumPixels);
	XCTAssertFalse(options.mergesAdapters);
	XCTAssertNil(options.baseModel);
	options.accumulationSteps = NFKMLXQwen3VL.referenceAccumulationSteps;
	XCTAssertEqual(options.accumulationSteps, 16);
	XCTAssertTrue([NFKMLXQwen3VLFineTuning respondsToSelector:
	               @selector(fineTuneWithDirectoryURL:images:questions:answers:options:outputDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXModelRegistry respondsToSelector:@selector(backendNamed:weightsURL:options:error:)]);
}

// Docs/examples.md: Teaching Granite Speech your own recordings. The fine-tune's settings, its entry, and the
// factory that loads the release it writes; a run reads a release, which the Swift tests cover.
- (void)testGraniteSpeechFineTuneReachesObjectiveC
{
	NFKMLXGraniteSpeechFineTuneOptions *options = [[NFKMLXGraniteSpeechFineTuneOptions alloc] init];
	XCTAssertEqualWithAccuracy(options.learningRate, NFKMLXGraniteSpeech.referenceLearningRate, 1e-12);
	XCTAssertEqualWithAccuracy(options.warmupRatio, 0.2, 1e-12);
	XCTAssertFalse(options.trainsProjectorAlone);
	XCTAssertNil(options.instruction);
	options.accumulationSteps = NFKMLXGraniteSpeech.referenceAccumulationSteps;
	XCTAssertEqual(options.accumulationSteps, 32);
	XCTAssertTrue([NFKMLXGraniteSpeechFineTuning respondsToSelector:
	               @selector(fineTuneWithDirectoryURL:audio:transcripts:options:outputDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXGraniteSpeech respondsToSelector:@selector(graniteSpeechBackendWithDirectoryURL:error:)]);
}

// Docs/examples.md: Teaching Parakeet your own recordings. The fine-tune's settings and its entry; a run reads the release,
// which the Swift tests cover.
- (void)testParakeetFineTuneReachesObjectiveC
{
	NFKMLXParakeetFineTuneOptions *options = [[NFKMLXParakeetFineTuneOptions alloc] init];
	XCTAssertEqual(options.batchSize, 4);
	XCTAssertEqual(options.learningRate, 0);
	XCTAssertFalse(options.trainsEncoder);
	XCTAssertTrue(options.masksSpectrogram);
	XCTAssertEqualWithAccuracy(options.encoderDropout, NFKMLXParakeet.referenceEncoderDropout, 1e-6);
	XCTAssertEqualWithAccuracy(options.transducerDropout, NFKMLXParakeet.referenceTransducerDropout, 1e-6);

	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/parakeet.nemo"];
	NSArray *clips = @[ NSData.data ];
	NSArray<NSString *> *transcripts = @[ @"hello" ];
	NSError *error = nil;
	XCTAssertNil([NFKMLXParakeetFineTuning fineTuneWithReleaseURL:absent audio:clips texts:@[] options:options
	                                           outputDirectoryURL:absent error:&error]);
	XCTAssertNotNil(error);
	error = nil;
	XCTAssertNil([NFKMLXParakeetFineTuning fineTuneWithReleaseURL:absent audio:clips texts:transcripts options:options
	                                           outputDirectoryURL:absent error:&error]);
	XCTAssertNotNil(error, @"the release is absent");
}

// Docs/examples.md: Teaching Gemma 2 your own text. The fine-tune's settings, its entry, and the factories that load
// the adapter or the release it writes; a run reads a release, which the Swift tests cover.
- (void)testGemma2FineTuneReachesObjectiveC
{
	NFKMLXGemma2FineTuneOptions *options = [[NFKMLXGemma2FineTuneOptions alloc] init];
	XCTAssertEqual(options.rank, 8);
	XCTAssertEqualWithAccuracy(options.alpha, 16.0f, 1e-6);
	XCTAssertEqualWithAccuracy(options.dropout, NFKMLXGemma2.referenceDropout, 1e-6);
	XCTAssertEqualWithAccuracy(options.learningRate, NFKMLXGemma2.referenceLearningRate, 1e-12);
	XCTAssertEqualWithAccuracy(options.clipGradientNorm, NFKMLXGemma2.referenceGradientNorm, 1e-6);
	XCTAssertFalse(options.mergesAdapters);
	XCTAssertEqualObjects(NFKMLXGemma2.repository, @"google/gemma-2-2b-it");
	XCTAssertTrue([NFKMLXGemma2FineTuning respondsToSelector:
	               @selector(fineTuneWithDirectoryURL:prompts:texts:options:outputDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXGemma2 respondsToSelector:@selector(backendWithDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXGemma2 respondsToSelector:@selector(backendWithDirectoryURL:precision:residency:error:)]);
	XCTAssertTrue([NFKMLXGemma2 respondsToSelector:
	               @selector(backendWithDirectoryURL:draftDirectoryURL:precision:residency:error:)]);
	XCTAssertTrue([NFKMLXGemma2 respondsToSelector:@selector(backendWithRepo:revision:cacheDirectoryURL:completionHandler:)]);
	XCTAssertNil([NFKMLXGemma2 backendWithDirectoryURL:[NSURL fileURLWithPath:@"/nonexistent/gemma2"] error:NULL]);
}

// Docs/examples.md: Teaching RF-DETR your own classes. The fine-tune's settings and its two entries; a run trains a
// released size, which the Swift tests cover.
- (void)testRFDetrFineTuneReachesObjectiveC
{
	NFKMLXRFDetrFineTuneOptions *options = [[NFKMLXRFDetrFineTuneOptions alloc] init];
	XCTAssertEqual(options.batchSize, 4);
	XCTAssertEqual(options.accumulationSteps, 1);
	XCTAssertEqualWithAccuracy(options.learningRate, 1e-4f, 1e-10);
	XCTAssertEqualWithAccuracy(options.clipGradientNorm, 0.1f, 1e-7);
	XCTAssertFalse(options.freezesBackbone);
	XCTAssertTrue(options.averagesWeights);

	// A run without images is refused before it builds a network.
	NSURL *directory = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	NSError *error = nil;
	NSArray<NSString *> *names = @[ @"ship" ];
	XCTAssertNil([NFKMLXRFDetrFineTuning fineTuneWithVariant:NFKMLXRFDetrVariantNano weightsURL:nil images:@[]
	                                              detections:@[] classNames:names options:options
	                                      outputDirectoryURL:directory error:&error]);
	XCTAssertNotNil(error);
	error = nil;
	XCTAssertNil([NFKMLXRFDetrFineTuning fineTuneWithSegmentationVariant:NFKMLXRFDetrSegmentationVariantNano weightsURL:nil
	                                                              images:@[] detections:@[] masks:@[] classNames:names
	                                                             options:options outputDirectoryURL:directory error:&error]);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Teaching Canary your own recordings. The fine-tune's settings, its entry, and the factory that
// loads the adapter it writes; a run reads a release, which the Swift tests cover.
- (void)testCanaryFineTuneReachesObjectiveC
{
	NFKMLXCanaryFineTuneOptions *options = [[NFKMLXCanaryFineTuneOptions alloc] init];
	XCTAssertEqual(options.rank, 8);
	XCTAssertEqualWithAccuracy(options.alpha, 16.0f, 1e-6);
	XCTAssertEqualWithAccuracy(options.networkDropout, NFKMLXCanary.referenceDropout, 1e-6);
	XCTAssertEqualWithAccuracy(options.learningRate, NFKMLXCanary.adapterLearningRate, 1e-12);
	XCTAssertEqualWithAccuracy(options.weightDecay, NFKMLXCanary.referenceWeightDecay, 1e-12);
	XCTAssertFalse(options.adaptsEncoder);
	XCTAssertTrue(options.scoresPrompt);
	XCTAssertTrue(options.masksSpectrogram);
	XCTAssertNil(options.targetLanguage);
	XCTAssertTrue([NFKMLXCanaryFineTuning respondsToSelector:
	               @selector(fineTuneWithDirectoryURL:audio:texts:options:outputDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXModelRegistry respondsToSelector:@selector(backendNamed:weightsURL:options:error:)]);
}

// Docs/examples.md: Teaching Voxtral your own recordings. The fine-tune's settings, its entry, and the factories
// that load the adapter or the release it writes; a run reads a release, which the Swift tests cover.
- (void)testVoxtralFineTuneReachesObjectiveC
{
	NFKMLXVoxtralFineTuneOptions *options = [[NFKMLXVoxtralFineTuneOptions alloc] init];
	XCTAssertEqual(options.rank, 8);
	XCTAssertEqualWithAccuracy(options.alpha, 32.0f, 1e-6);
	XCTAssertEqualWithAccuracy(options.dropout, 0.0f, 1e-6);
	XCTAssertEqualWithAccuracy(options.learningRate, NFKMLXVoxtral.referenceLearningRate, 1e-12);
	XCTAssertTrue(options.adaptsEncoder);
	XCTAssertFalse(options.mergesAdapters);
	XCTAssertNil(options.language);
	options.accumulationSteps = NFKMLXVoxtral.referenceAccumulationSteps;
	XCTAssertEqual(options.accumulationSteps, 8);
	XCTAssertTrue([NFKMLXVoxtralFineTuning respondsToSelector:
	               @selector(fineTuneWithDirectoryURL:audio:transcripts:options:outputDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXModelRegistry respondsToSelector:@selector(backendNamed:weightsURL:options:error:)]);
	XCTAssertTrue([NFKMLXVoxtral respondsToSelector:@selector(voxtralBackendWithDirectoryURL:error:)]);
}

// Docs/examples.md: Teaching Marigold your own depth, and Teaching the ×4 upscaler your own pictures. The settings and the
// entries; a run reads a release, which the Swift tests cover.
- (void)testLatentDiffusionFineTunesReachObjectiveC
{
	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/latent-diffusion"];
	NSURL *output = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	NSArray<NSURL *> *adapters = @[absent];
	NSArray<NSNumber *> *strengths = @[@1];

	NFKMLXMarigoldFineTuneOptions *depth = [[NFKMLXMarigoldFineTuneOptions alloc] init];
	XCTAssertEqual(depth.rank, 4);
	XCTAssertEqual(depth.resolution, 640);
	XCTAssertFalse(depth.trainsWholeNetwork);
	NSError *error = nil;
	XCTAssertNil([NFKMLXMarigold fineTuneWithDirectoryURL:absent images:@[] depths:@[] options:depth outputDirectoryURL:output
	                                                error:&error]);
	XCTAssertNotNil(error);
	XCTAssertNil([NFKMLXMarigold backendWithDirectoryURL:absent adapterURLs:adapters strengths:strengths error:NULL]);
	XCTAssertNil([NFKMLXMarigold backendWithDirectoryURL:absent unetWeightsURL:absent error:NULL]);

	NFKMLXSDUpscalerFineTuneOptions *upscale = [[NFKMLXSDUpscalerFineTuneOptions alloc] init];
	XCTAssertEqualWithAccuracy(upscale.learningRate, 1e-4f, 1e-10);
	XCTAssertEqualWithAccuracy(upscale.weightDecay, 0.01f, 1e-8);
	XCTAssertEqual(upscale.resolution, 512);
	error = nil;
	XCTAssertNil([NFKMLXSDUpscaler fineTuneWithDirectoryURL:absent images:@[] smallImages:nil captions:nil options:upscale
	                                     outputDirectoryURL:output error:&error]);
	XCTAssertNotNil(error);
	XCTAssertNil([NFKMLXSDUpscaler backendWithDirectoryURL:absent adapterURLs:adapters strengths:strengths error:NULL]);
	XCTAssertNil([NFKMLXSDUpscaler backendWithDirectoryURL:absent unetWeightsURL:absent error:NULL]);
}

// Docs/examples.md: Training an IP-Adapter. The settings and the entry; a run reads a release, which the Swift tests cover.
- (void)testIPAdapterFineTuneReachesObjectiveC
{
	NFKMLXIPAdapterFineTuneOptions *options = [[NFKMLXIPAdapterFineTuneOptions alloc] init];
	XCTAssertEqual(options.batchSize, 1);
	XCTAssertEqualWithAccuracy(options.learningRate, 1e-4f, 1e-10);
	XCTAssertEqualWithAccuracy(options.weightDecay, 0.01f, 1e-8);
	XCTAssertEqual(options.clipGradientNorm, 0.0f);
	XCTAssertEqualWithAccuracy(options.imageDropRate, 0.05f, 1e-8);
	XCTAssertTrue(options.recomputesBlocksInBackward);

	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/stable-diffusion"];
	NSURL *output = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	NSError *error = nil;
	XCTAssertNil([NFKMLXIPAdapterFineTuning fineTuneWithModel:NFKMLXStableDiffusionModelStableDiffusion15 directoryURL:absent
	                                               adapterURL:nil images:@[] captions:@[] imageEmbeddings:@[] options:options
	                                                outputURL:output error:&error]);
	XCTAssertNotNil(error);
}

// Docs/examples.md: Teaching Stable Diffusion your own pictures. The fine-tune's settings, its two entries, and the
// inpainting factory that holds the adapter one writes; a run reads a release, which the Swift tests cover.
- (void)testStableDiffusionFineTuneReachesObjectiveC
{
	NFKMLXStableDiffusionFineTuneOptions *options = [[NFKMLXStableDiffusionFineTuneOptions alloc] init];
	XCTAssertEqual(options.rank, 4);
	XCTAssertEqual(options.batchSize, 1);
	XCTAssertEqualWithAccuracy(options.learningRate, 1e-4f, 1e-10);
	XCTAssertEqualWithAccuracy(options.weightDecay, 0.01f, 1e-8);
	XCTAssertEqualWithAccuracy(options.clipGradientNorm, 1.0f, 1e-7);
	XCTAssertEqual(options.snrGamma, 0.0f);
	XCTAssertTrue(options.recomputesBlocksInBackward);

	NSURL *absent = [NSURL fileURLWithPath:@"/nonexistent/stable-diffusion"];
	NSURL *directory = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	NSError *error = nil;
	XCTAssertNil([NFKMLXStableDiffusionFineTuning fineTuneWithModel:NFKMLXStableDiffusionModelStableDiffusion15
	                                                   directoryURL:absent images:@[] captions:@[] options:options
	                                             outputDirectoryURL:directory error:&error]);
	XCTAssertNotNil(error);
	error = nil;
	XCTAssertNil([NFKMLXStableDiffusionFineTuning fineTuneInpaintingWithDirectoryURL:absent images:@[] masks:nil captions:nil
	                                                                         options:options outputDirectoryURL:directory
	                                                                           error:&error]);
	XCTAssertNotNil(error);
	NSArray<NSURL *> *adapters = @[ [directory URLByAppendingPathComponent:@"pytorch_lora_weights.safetensors"] ];
	NSArray<NSNumber *> *strengths = @[ @1 ];
	error = nil;
	XCTAssertNil([NFKMLXStableDiffusionInpaint backendWithDirectoryURL:absent adapterURLs:adapters strengths:strengths
	                                                             error:&error]);
	XCTAssertNotNil(error);
}

// LTX-2.5's DFR recipe: the generator's switches, the detailing IC-LoRA's loaders, and the request keys.
- (void)testLTX25DFRIsReachable
{
	for (NSString *selector in @[ @"setRendersWithDFR:", @"setDfrTemporalRounds:", @"setDfrEpilogue:",
	                              @"setDetailingStrength:", @"setFirstFrameImage:", @"hasDetailingLoRA",
	                              @"loadDetailingLoRAAtURL:error:", @"loadDetailingLoRAFromRepo:revision:cacheDirectoryURL:error:" ]) {
		XCTAssertTrue([NFKMLXLTX2Generator instancesRespondToSelector:NSSelectorFromString(selector)], @"%@", selector);
	}
	XCTAssertEqualObjects(NFKMLXLTX2Generator.detailingLoRARepo, @"Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler");
	XCTAssertEqualObjects(NFKMLXLTX2ParameterKey.dfr, @"NFKMLXLTX2ParameterDFR");
	XCTAssertEqualObjects(NFKMLXLTX2ParameterKey.dfrTemporalRounds, @"NFKMLXLTX2ParameterDFRTemporalRounds");
	XCTAssertEqualObjects(NFKMLXLTX2ParameterKey.dfrEpilogue, @"NFKMLXLTX2ParameterDFREpilogue");
}

// LTX-2.5's decode-side paths: the generator's switches and the request keys that set them per request.
- (void)testLTX25DecodePathsAreReachable
{
	for (NSString *selector in @[ @"setDecodesWithDiffusionDecoder:", @"setRefinesUpsampled:", @"setUpsamplesTemporally:",
	                              @"setRefinementSigmas:", @"setRefinementNoiseScale:", @"setTilesDiffusionDecode:",
	                              @"hasDiffusionDecoder", @"hasSpatialUpsampler", @"hasTemporalUpsampler",
	                              @"outputFrameRate" ]) {
		XCTAssertTrue([NFKMLXLTX2Generator instancesRespondToSelector:NSSelectorFromString(selector)], @"%@", selector);
	}
	XCTAssertEqualObjects(NFKMLXLTX2ParameterKey.diffusionDecode, @"NFKMLXLTX2ParameterDiffusionDecode");
	XCTAssertEqualObjects(NFKMLXLTX2ParameterKey.twoStageRefinement, @"NFKMLXLTX2ParameterTwoStageRefinement");
	XCTAssertEqualObjects(NFKMLXLTX2ParameterKey.temporalUpsampling, @"NFKMLXLTX2ParameterTemporalUpsampling");
}

// Every shipped model runs from Objective-C as a backend: each model class answers its backend factories,
// the generators and model objects wrap themselves as backends, and every name is registered.
- (void)testEveryModelReachesObjectiveCAsABackend
{
	NSDictionary<NSString *, NSArray<NSString *> *> *factories = @{
		NSStringFromClass([NFKMLXLTXVideoGenerator class]): @[ @"backendWithDirectoryURL:error:", @"backendWithDirectoryURL:residency:error:", @"backendWithRepo:revision:cacheDirectoryURL:residency:error:", @"backendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:" ],
		NSStringFromClass([NFKMLXLTX2Generator class]): @[ @"backendWithDirectoryURL:error:", @"backendWithDirectoryURL:residency:error:", @"backendWithVariant:repo:revision:cacheDirectoryURL:residency:error:", @"backendWithVariant:repo:revision:cacheDirectoryURL:residency:completionHandler:", @"generatorWithDirectoryURL:error:", @"generatorWithDirectoryURL:residency:error:", @"generatorWithVariant:repo:revision:cacheDirectoryURL:residency:completionHandler:", @"backendWithDirectoryURL:variant:residency:error:", @"generatorWithDirectoryURL:variant:residency:error:" ],
		NSStringFromClass([NFKMLXWanVideoGenerator class]): @[ @"backendWithDirectoryURL:residency:error:", @"backendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:" ],
		NSStringFromClass([NFKMLXZImageGenerator class]): @[ @"backendWithDirectoryURL:residency:error:", @"backendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:" ],
		NSStringFromClass([NFKMLXQwenImageGenerator class]): @[ @"backendWithDirectoryURL:residency:error:", @"backendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:" ],
		NSStringFromClass([NFKMLXSD3Generator class]): @[ @"backendWithDirectoryURL:residency:error:", @"backendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:" ],
		NSStringFromClass([NFKMLXFlux class]): @[ @"backendWithDirectoryURL:residency:error:", @"backendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:" ],
		NSStringFromClass([NFKMLXFlux2 class]): @[ @"backendWithDirectoryURL:residency:error:", @"backendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:" ],
		NSStringFromClass([NFKMLXSmolVLM class]): @[ @"backendWithDirectoryURL:error:", @"backendWithRepo:revision:cacheDirectoryURL:completionHandler:" ],
		NSStringFromClass([NFKMLXQwen3VL class]): @[ @"backendWithDirectoryURL:error:", @"backendWithRepo:revision:cacheDirectoryURL:completionHandler:" ],
		NSStringFromClass([NFKMLXPixtral class]): @[ @"backendWithDirectoryURL:error:", @"backendWithRepo:revision:cacheDirectoryURL:completionHandler:" ],
		NSStringFromClass([NFKMLXModernBERTReranker class]): @[ @"backendWithDirectoryURL:error:", @"backendWithRepo:revision:cacheDirectoryURL:completionHandler:" ],
		NSStringFromClass([NFKMLXQwen3VLReranker class]): @[ @"backendWithDirectoryURL:error:", @"backendWithRepo:revision:cacheDirectoryURL:completionHandler:" ],
		NSStringFromClass([NFKMLXChronos class]): @[ @"backendWithWeightsURL:error:", @"backendWithRepo:weightsPath:revision:cacheDirectoryURL:completionHandler:", @"chronosWithRepo:weightsPath:revision:cacheDirectoryURL:completionHandler:" ],
		NSStringFromClass([NFKMLXTimesFM class]): @[ @"backendWithDirectoryURL:error:", @"backendWithRepo:revision:cacheDirectoryURL:completionHandler:" ],
		NSStringFromClass([NFKMLXDeepSeek class]): @[ @"deepSeekBackendWithRepo:revision:cacheDirectoryURL:error:", @"deepSeekBackendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:", @"deepSeekPagedBackendWithRepo:revision:cacheDirectoryURL:expertCacheBytes:completionHandler:" ],
		NSStringFromClass([NFKMLXDepth3Estimator class]): @[ @"estimatorWithVariant:repo:weightsPath:revision:cacheDirectoryURL:completionHandler:" ],
		NSStringFromClass([NFKMLXCosmosTokenizer class]): @[ @"tokenizerWithVariant:repo:weightsPath:revision:cacheDirectoryURL:completionHandler:", @"tokenizerWithVariant:repo:encoderWeightsPath:decoderWeightsPath:revision:cacheDirectoryURL:completionHandler:" ],
		NSStringFromClass([NFKMLXSigLIP2 class]): @[ @"modelWithVariant:repo:weightsPath:revision:cacheDirectoryURL:completionHandler:" ],
		NSStringFromClass([NFKMLXRetinaFace class]): @[ @"detectorWithRepo:weightsPath:revision:cacheDirectoryURL:confidenceThreshold:suppressionThreshold:completionHandler:" ],
		NSStringFromClass([NFKMLXCodeFormer class]): @[ @"photoBackendWithFidelity:repo:weightsPath:revision:detectorRepo:detectorWeightsPath:detectorRevision:cacheDirectoryURL:completionHandler:" ],
		NSStringFromClass([NFKMLXRIFE class]): @[ @"clipBackendWithRepo:weightsPath:revision:cacheDirectoryURL:completionHandler:", @"registerClip" ],
		NSStringFromClass([NFKMLXVideoSR class]): @[ @"clipBackendWithRepo:weightsPath:revision:cacheDirectoryURL:completionHandler:", @"registerClip" ],
		NSStringFromClass([NFKMLXTextToImage class]): @[ @"backendWithModel:cacheDirectoryURL:completionHandler:", @"imageAdapterBackendWithModel:adapterRepo:adapterWeightsPath:adapterRevision:scale:cacheDirectoryURL:completionHandler:", @"backendWithModel:adapterRepo:adapterWeightsPath:adapterRevision:adapterScale:sampler:cacheDirectoryURL:completionHandler:" ],
		NSStringFromClass([NFKMLXSAM2 class]): @[ @"videoBackendWithVariant:release:weightsURL:error:", @"videoBackendWithVariant:release:repo:weightsPath:revision:cacheDirectoryURL:completionHandler:", @"registerVideo" ],
		NSStringFromClass([NFKMLXRVM class]): @[ @"clipBackendWithVariant:output:weightsURL:error:", @"clipBackendWithVariant:output:repo:weightsPath:revision:cacheDirectoryURL:completionHandler:", @"registerClip" ],
		NSStringFromClass([NFKMLXSANAGenerator class]): @[ @"backendWithDirectoryURL:residency:error:", @"backendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:" ],
		NSStringFromClass([NFKMLXSAM3 class]): @[ @"backendWithDirectoryURL:error:", @"backendWithRepo:revision:cacheDirectoryURL:completionHandler:" ],
		NSStringFromClass([NFKMLXFluxControlNetGenerator class]): @[ @"backendWithDirectoryURL:controlNetDirectoryURL:residency:error:", @"backendWithRepo:controlNetRepo:revision:cacheDirectoryURL:residency:completionHandler:" ],
		NSStringFromClass([NFKMLXSD3ControlNetGenerator class]): @[ @"backendWithDirectoryURL:controlNetDirectoryURL:residency:error:", @"backendWithRepo:controlNetRepo:revision:cacheDirectoryURL:residency:completionHandler:" ],
		NSStringFromClass([NFKMLXFastSpeech2 class]): @[ @"voiceBackendWithDirectoryURL:phonemizer:error:", @"voiceBackendWithDirectoryURL:g2pWeightsURL:error:", @"voiceBackendWithRepo:revision:cacheDirectoryURL:phonemizer:completionHandler:", @"ttsBackendWithPhonemizer:acousticURL:vocoderURL:symbols:error:" ],
		NSStringFromClass([NFKMLXNeuralG2P class]): @[ @"g2pWithWeightsURL:phonemeSymbols:error:" ],
		NSStringFromClass([NFKMLXCLIP class]): @[ @"backendWithVariant:directoryURL:error:", @"backendWithVariant:weightsURL:tokenizerDirectoryURL:error:", @"probeBackendWithVariant:weightsURL:probeURL:labels:error:", @"probeBackendWithVariant:repo:weightsPath:revision:cacheDirectoryURL:probeURL:labels:completionHandler:", @"registerProbe" ],
		NSStringFromClass([NFKMLXGemmaLanguage class]): @[ @"gemmaMultimodalBackendWithDirectoryURL:residency:error:", @"gemmaMultimodalBackendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:", @"registerMultimodal" ],
	};
	for (NSString *className in factories) {
		Class modelClass = NSClassFromString(className);
		for (NSString *selector in factories[className]) {
			XCTAssertTrue([modelClass respondsToSelector:NSSelectorFromString(selector)], @"%@ +%@", className, selector);
		}
	}
	NSArray<Class> *wrappers = @[ [NFKMLXChronos class], [NFKMLXDepth3Estimator class], [NFKMLXFlux class], [NFKMLXFlux2 class], [NFKMLXFluxControlNetGenerator class], [NFKMLXLTXVideoGenerator class], [NFKMLXLTX2Generator class], [NFKMLXModernBERTReranker class], [NFKMLXPixtral class], [NFKMLXQwen3VL class], [NFKMLXQwen3VLReranker class], [NFKMLXQwenImageGenerator class], [NFKMLXSANAGenerator class], [NFKMLXSD3ControlNetGenerator class], [NFKMLXSD3Generator class], [NFKMLXSmolVLM class], [NFKMLXTimesFM class], [NFKMLXWanVideoGenerator class], [NFKMLXZImageGenerator class] ];
	for (Class wrapper in wrappers) {
		XCTAssertTrue([wrapper instancesRespondToSelector:@selector(inferenceBackend)], @"%@ -inferenceBackend", wrapper);
	}
	[NFKMLXReferenceModels registerAll];
	NSArray<NSString *> *names = @[ @"ltx-video-0.9.0", @"ltx-2.3", @"ltx-2.5", @"wan", @"z-image", @"qwen-image-2.1", @"sd3", @"flux.1-schnell", @"flux.2-klein-4b", @"smolvlm2-500m", @"qwen3-vl-2b", @"pixtral-12b", @"gte-reranker-modernbert-base", @"qwen3-vl-reranker-2b", @"chronos-bolt-base", @"timesfm-2.5-200m", @"sam2-video", @"rife-clip", @"video-super-resolution-clip", @"robust-video-matting-clip", @"robust-video-matting-resnet50-clip", @"sana", @"sam3", @"flux.1-controlnet", @"sd3-controlnet", @"fastspeech2-voice", @"clip-probe", @"gemma4-multimodal" ];
	for (NSString *name in names) {
		XCTAssertTrue([NFKMLXModelRegistry isModelRegistered:name], @"%@", name);
	}
}

// Docs/examples.md: Running MLX models from Objective-C — unloading a model and loading it again.
- (void)testObjectiveCUnloadsAModelAndBuildsItAgain
{
	[NFKMLXReferenceModels registerToneSpeech];
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}

	NSError *error = nil;
	NFKMLXReloadableBackend *speech =
		[[NFKMLXReloadableBackend alloc] initWithProvider:^id<NFKInferenceBackend>(NSError **buildError) {
			return [NFKMLXModelRegistry backendNamed:@"tone-speech" weightsURL:nil error:buildError];
		} error:&error];
	XCTAssertNotNil(speech, @"%@", error);
	[speech unload];
	XCTAssertFalse(speech.isLoaded);

	NFKInferenceResult *result = [speech runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }]
														  error:&error];
	XCTAssertNotNil([result outputForKey:NFKOutputAudio], @"%@", error);
	XCTAssertTrue(speech.isLoaded, @"the run built the model again");
}

// Docs/examples.md: Running MLX models from Objective-C — building a catalog model with load options.
- (void)testObjectiveCBuildsWithLoadOptions
{
	NSError *error = nil;
	NSURL *releaseDirectory = [NSURL fileURLWithPath:@"/nonexistent/qwen3-4b"];
	NSDictionary<NSString *, id> *options = @{
		NFKModelLoadOptionQuantizationBits: @4,
		NFKModelLoadOptionContextLength: @8192,
	};
	id<NFKInferenceBackend> chat = [NFKModelCatalog.sharedCatalog backendForModelIdentifier:@"qwen3-4b"
																					 options:options
																					location:releaseDirectory
																					   error:&error];
	XCTAssertNil(chat, @"the release's files are what it needs");
	XCTAssertNotNil(error);

	[NFKMLXReferenceModels registerToneSpeech];
	error = nil;
	id<NFKInferenceBackend> speech = [NFKMLXModelRegistry backendNamed:@"tone-speech" weightsURL:nil
															   options:@{ NFKModelLoadOptionResidency: NFKModelResidencyStaged }
																 error:&error];
	XCTAssertNotNil(speech, @"%@", error);
	XCTAssertEqualObjects(NFKInferenceLoadOptionValues(speech)[NFKModelLoadOptionResidency], NFKModelResidencyStaged,
						  @"a backend reports the options it was built with");
}

// Docs/examples.md: Running MLX models from Objective-C — a live stream on a stateful model.
- (void)testObjectiveCOpensALiveStreamOnAStatefulModel
{
	NFKModelLiveProfile *matting = [NFKModelCatalog.sharedCatalog descriptorWithIdentifier:@"robust-video-matting"].liveProfile;
	XCTAssertEqualObjects(matting.unit, NFKModelLiveUnitVideoFrame);
	XCTAssertTrue(matting.isStateful);
	NFKModelLiveProfile *listening = [NFKModelCatalog.sharedCatalog descriptorWithIdentifier:@"silero-vad"].liveProfile;
	XCTAssertEqualObjects(listening.unit, NFKModelLiveUnitAudioChunk);
	XCTAssertEqual(listening.sampleRate, 16000.0);
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}

	NSError *error = nil;
	id<NFKInferenceBackend> matter = [NFKMLXRVM backendWithVariant:NFKMLXRVMVariantMobileNetV3 weightsURL:nil error:&error];
	XCTAssertTrue([matter respondsToSelector:@selector(openLiveStreamWithParameters:error:)], @"%@", error);
	id<NFKLiveStream> frames = NFKInferenceOpenLiveStream(matter, nil, &error);
	CGImageRef plate = [self examplePlate];
	NFKInferenceRequest *frame = [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)plate }];
	CGImageRelease(plate);
	XCTAssertNotNil([[frames resultForUnit:frame error:&error] outputForKey:NFKOutputMask], @"%@", error);
	XCTAssertNotNil([[frames resultForUnit:frame error:&error] outputForKey:NFKOutputMask],
					@"the second frame runs from the state the first left: %@", error);
	[frames reset];
	[frames close];
	XCTAssertNil([frames resultForUnit:frame error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceNotReady);

	error = nil;
	id<NFKInferenceBackend> vad = [NFKMLXSileroVAD backendWithWeightsURL:nil error:&error];
	id<NFKLiveStream> chunks = NFKInferenceOpenLiveStream(vad, @{ NFKMLXVoiceActivityParameterKey.speechThreshold: @0.5 },
														  &error);
	AVAudioFormat *mono = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:16000 channels:1];
	AVAudioPCMBuffer *chunk = [[AVAudioPCMBuffer alloc] initWithPCMFormat:mono frameCapacity:1024];
	chunk.frameLength = 1024;
	for (AVAudioFrameCount index = 0; index < chunk.frameLength; index++) {
		chunk.floatChannelData[0][index] = 0.5f * sinf(0.07f * index);
	}
	NFKInferenceResult *heard = [chunks resultForUnit:[NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: chunk }]
												error:&error];
	XCTAssertNotNil(heard.segments, @"the unit's two 512-sample chunks are scored: %@", error);

	NFKMLXReloadableBackend *held =
		[[NFKMLXReloadableBackend alloc] initWithProvider:^id<NFKInferenceBackend>(NSError **buildError) {
			return [NFKMLXSileroVAD backendWithWeightsURL:nil error:buildError];
		} error:&error];
	id<NFKLiveStream> forwarded = NFKInferenceOpenLiveStream(held, nil, &error);
	NFKInferenceResult *heldHeard = [forwarded resultForUnit:[NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: chunk }]
													   error:&error];
	XCTAssertNotNil(heldHeard.segments, @"the wrapper forwards the opening to the model's own stream: %@", error);
	[forwarded close];

	AVAudioFormat *wide = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:48000 channels:1];
	AVAudioPCMBuffer *other = [[AVAudioPCMBuffer alloc] initWithPCMFormat:wide frameCapacity:512];
	other.frameLength = 512;
	XCTAssertNil([chunks resultForUnit:[NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: other }] error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceUnsupported, @"the stream takes the profile's rate");
	[chunks close];
}

// Kokoro speaks in the voicepack a request names, and Chatterbox in the voice of a clip a request carries.
// The release's voices are the catalog option's choices.
- (void)testObjectiveCChoosesAVoiceAndClonesOne
{
	XCTAssertEqual(NFKMLXKokoro.releaseVoiceNames.count, (NSUInteger)54);
	XCTAssertTrue([NFKMLXKokoro.releaseVoiceNames containsObject:NFKMLXKokoro.defaultVoiceName]);
	NFKModelOption *voice = [[NFKModelCatalog.sharedCatalog descriptorWithIdentifier:@"kokoro-82m"]
							 optionWithKey:NFKParameterVoice];
	XCTAssertEqualObjects([voice.choices valueForKey:@"value"], NFKMLXKokoro.releaseVoiceNames);
	NFKInferenceRequest *british = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"həlˈoʊ" }
															   parameters:@{ NFKParameterVoice: @"bm_george" }];
	XCTAssertEqualObjects(british.parameters[NFKParameterVoice], @"bm_george");

	NFKModelDescriptor *chatterbox = [NFKModelCatalog.sharedCatalog descriptorWithIdentifier:@"chatterbox"];
	XCTAssertTrue([[chatterbox.inputs valueForKey:@"key"] containsObject:NFKInputVoiceReference]);
	NFKAudioAsset *clip = [NFKAudioAsset audioAssetWithFileURL:[NSURL fileURLWithPath:@"/path/to/voice.wav"]];
	NFKInferenceRequest *cloned = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Hello there.",
																			NFKInputVoiceReference: clip }];
	XCTAssertEqualObjects([cloned inputForKey:NFKInputVoiceReference], clip);
}

// A request sets a detector's thresholds and resize, Silero VAD's span options, a separator's shifts, and a
// reader's length; the catalog lists each as an option.
- (void)testObjectiveCSetsThresholdsAndLengths
{
	CGImageRef plate = [self examplePlate];
	NFKInferenceRequest *strict = [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)plate }
															  parameters:@{ NFKMLXDetectionParameterKey.confidenceThreshold: @0.6,
																			NFKMLXDetectionParameterKey.overlapThreshold: @0.5 }];
	NFKInferenceRequest *smooth = [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)plate }
															  parameters:@{ NFKMLXDetectionParameterKey.antialiasedResize: @YES }];
	CGImageRelease(plate);
	XCTAssertEqualObjects(strict.parameters[NFKMLXDetectionParameterKey.confidenceThreshold], @0.6);
	XCTAssertEqualObjects(smooth.parameters[NFKMLXDetectionParameterKey.antialiasedResize], @YES);
	NFKModelDescriptor *yolo = [NFKModelCatalog.sharedCatalog descriptorWithIdentifier:@"yolo"];
	XCTAssertEqualObjects([yolo optionWithKey:NFKMLXDetectionParameterKey.overlapThreshold].defaultValue, @0.7);
	NFKModelDescriptor *rfdetr = [NFKModelCatalog.sharedCatalog descriptorWithIdentifier:@"rf-detr"];
	XCTAssertEqualObjects([rfdetr optionWithKey:NFKMLXDetectionParameterKey.antialiasedResize].defaultValue, @NO);
	NFKInferenceRequest *spans = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"unused" }
															 parameters:@{ NFKMLXVoiceActivityParameterKey.exitThreshold: @0.3,
																		   NFKMLXVoiceActivityParameterKey.minimumSpeechSeconds: @0.5,
																		   NFKMLXVoiceActivityParameterKey.minimumSilenceSeconds: @0.3,
																		   NFKMLXVoiceActivityParameterKey.speechPadSeconds: @0.1 }];
	XCTAssertEqualObjects(spans.parameters[NFKMLXVoiceActivityParameterKey.minimumSilenceSeconds], @0.3);
	NFKModelDescriptor *silero = [NFKModelCatalog.sharedCatalog descriptorWithIdentifier:@"silero-vad"];
	XCTAssertNotNil([silero optionWithKey:NFKMLXVoiceActivityParameterKey.speechThreshold]);
	XCTAssertEqualObjects([silero optionWithKey:NFKMLXVoiceActivityParameterKey.minimumSpeechSeconds].defaultValue, @0.25);
	XCTAssertEqualObjects([silero optionWithKey:NFKMLXVoiceActivityParameterKey.speechPadSeconds].defaultValue, @0.03);
	NFKModelDescriptor *allInOne = [NFKModelCatalog.sharedCatalog descriptorWithIdentifier:@"allin1"];
	XCTAssertEqualObjects([allInOne optionWithKey:NFKMLXDemucsParameterKey.shifts].defaultValue, @0);
	NFKModelDescriptor *trocr = [NFKModelCatalog.sharedCatalog descriptorWithIdentifier:@"trocr-base-printed"];
	XCTAssertEqualObjects([trocr optionWithKey:NFKParameterMaxTokens].defaultValue, @64);
}

// A request sets an embedding's width and Canary's languages, each a catalog option.
- (void)testObjectiveCSetsAnEmbeddingWidthAndCanarysLanguages
{
	NFKInferenceRequest *narrow = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"A query." }
															  parameters:@{ NFKParameterEmbeddingDimensions: @256 }];
	XCTAssertEqualObjects(narrow.parameters[@"dimensions"], @256, @"the OpenAI field");
	NFKModelDescriptor *gemma = [NFKModelCatalog.sharedCatalog descriptorWithIdentifier:@"embeddinggemma-300m"];
	XCTAssertEqual([gemma optionWithKey:NFKParameterEmbeddingDimensions].choices.count, (NSUInteger)4);

	XCTAssertTrue([NFKMLXCanary.supportedLanguages containsObject:@"de"]);
	NFKInferenceRequest *translate = [NFKInferenceRequest requestWithInputs:@{}
																 parameters:@{ NFKParameterSourceLanguage: @"en",
																			   NFKParameterTargetLanguage: @"de" }];
	XCTAssertEqualObjects(translate.parameters[NFKParameterTargetLanguage], @"de");
	NFKModelDescriptor *canary = [NFKModelCatalog.sharedCatalog descriptorWithIdentifier:@"canary-1b-v2"];
	XCTAssertEqualObjects([canary optionWithKey:NFKParameterSourceLanguage].defaultValue, @"en");
}

// A small opaque plate, for the examples that hand a model an image without running it.
- (CGImageRef)examplePlate CF_RETURNS_RETAINED
{
	CGColorSpaceRef space = CGColorSpaceCreateDeviceRGB();
	CGContextRef context = CGBitmapContextCreate(NULL, 64, 64, 8, 0, space,
												 kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little);
	CGColorSpaceRelease(space);
	CGContextSetRGBFillColor(context, 0.2, 0.4, 0.8, 1.0);
	CGContextFillRect(context, CGRectMake(0, 0, 64, 64));
	CGImageRef image = CGBitmapContextCreateImage(context);
	CGContextRelease(context);
	return image;
}

// Docs/examples.md: Teaching Chatterbox your own recordings. The fine-tune's settings, its entry, and the factory that
// loads the release it writes; a run reads a release, which the Swift tests cover.
- (void)testChatterboxFineTuneReachesObjectiveC
{
	NFKMLXChatterboxFineTuneOptions *options = [[NFKMLXChatterboxFineTuneOptions alloc] init];
	XCTAssertEqual(options.rank, 8);
	XCTAssertEqualWithAccuracy(options.alpha, 16.0f, 1e-6);
	XCTAssertEqualWithAccuracy(options.exaggeration, 0.5f, 1e-6);
	XCTAssertEqualWithAccuracy(options.promptDropout, NFKMLXChatterbox.referencePromptDropout, 1e-6);
	XCTAssertEqualWithAccuracy(options.learningRate, NFKMLXChatterbox.adapterLearningRate, 1e-12);
	XCTAssertFalse(options.trainsEveryWeight);
	XCTAssertNil(options.language);
	XCTAssertTrue([NFKMLXChatterboxFineTuning respondsToSelector:
	               @selector(fineTuneWithDirectoryURL:voice:audio:texts:options:outputDirectoryURL:error:)]);
	XCTAssertTrue([NFKMLXChatterbox respondsToSelector:@selector(chatterboxBackendWithDirectoryURL:voiceURL:error:)]);
}

#pragma mark Training

- (void)testTheTrainingEngineAnswersFromObjectiveC
{
	id<NFKTrainingEngine> engine = NFKMLXTrainingEngine.sharedEngine;
	NSURL *folder = [NSURL fileURLWithPath:NSTemporaryDirectory() isDirectory:YES];
	NFKTrainingItem *item = [[NFKTrainingItem alloc] initWithInputs:@{ NFKInputPrompt: @"a red bicycle" }
															outputs:@{ NFKOutputImage: folder }];
	NFKTrainingRequest *request =
		[[NFKTrainingRequest alloc] initWithRecipeIdentifier:@"no-such-recipe" modelURL:folder
													   items:[[NFKTrainingItemList alloc] initWithItems:@[ item ]]
												   outputURL:[folder URLByAppendingPathComponent:@"style.safetensors"]];
	XCTAssertNil([engine recipeWithIdentifier:request.recipeIdentifier]);
	XCTAssertEqualObjects([engine problemsWithRequest:request].firstObject.code, NFKTrainingProblemUnknownRecipe);
	XCTAssertEqualObjects([engine memoryEstimateForRequest:request].basis, NFKTrainingMemoryBasisUnknown);
	NSError *error = nil;
	XCTAssertNil([engine startTrainingWithRequest:request error:&error]);
	XCTAssertEqualObjects(error.domain, NFKTrainingErrorDomain);
	XCTAssertEqual(error.code, NFKTrainingErrorInvalidRequest);
}

// Docs/examples.md: Training from an app. A merge names what keeps it from running; the merge itself is covered on
// a tiny release in NFKMLXAdapterMergingTests.
- (void)testAMergeFromObjectiveCNamesWhatIsMissing
{
	NSURL *folder = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]
							   isDirectory:YES];
	NSArray<NSURL *> *adapters = @[ [folder URLByAppendingPathComponent:@"style.safetensors"] ];
	NSArray<NSNumber *> *strengths = @[ @0.8 ];
	NSURL *merged = [folder URLByAppendingPathComponent:@"merged" isDirectory:YES];
	NSError *error = nil;
	XCTAssertFalse([NFKMLXAdapterMerging mergeAdapterURLs:adapters
												strengths:strengths
										   intoModelAtURL:[folder URLByAppendingPathComponent:@"model" isDirectory:YES]
												outputURL:merged
													error:&error]);
	XCTAssertNotNil(error.localizedDescription);
	XCTAssertFalse([NSFileManager.defaultManager fileExistsAtPath:folder.path]);
}

// Docs/examples.md: Training from an app. The recipe an app lists, the fit it shows for a picture, and a run on
// the released weights whose adapter draws a picture.
- (void)testAnImageLoRATrainsFromObjectiveC
{
	NFKMLXTrainingEngine *engine = NFKMLXTrainingEngine.sharedEngine;
	NFKTrainingRecipe *recipe = [engine recipesForModelIdentifier:@"stable-diffusion-v1-5"].firstObject;
	XCTAssertEqualObjects(recipe.identifier, @"stable-diffusion-v1-5/lora");
	XCTAssertEqualObjects(recipe.outputKind, NFKTrainingOutputKindAdapter);
	XCTAssertNotNil([recipe settingWithKey:NFKMLXTrainingSettingKey.halfPrecision]);

	NSURL *folder = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]
							   isDirectory:YES];
	XCTAssertTrue([NSFileManager.defaultManager createDirectoryAtURL:folder withIntermediateDirectories:YES attributes:nil
															   error:NULL]);
	[self addTeardownBlock:^{
		[NSFileManager.defaultManager removeItemAtURL:folder error:NULL];
	}];
	CGImageRef picture = [self examplePlate];
	NFKTrainingItem *item = [[NFKTrainingItem alloc] initWithInputs:@{ NFKInputPrompt: @"a flat blue square" }
															outputs:@{ NFKOutputImage: (__bridge id)picture }];
	CGImageRelease(picture);
	NSString *release = [self validationPathForKey:@"IK_VAL_SD15_DIR"];
	NFKTrainingRequest *request =
		[[NFKTrainingRequest alloc] initWithRecipeIdentifier:recipe.identifier
													modelURL:release != nil ? [NSURL fileURLWithPath:release] : folder
													   items:[[NFKTrainingItemList alloc] initWithItems:@[ item ]]
												   outputURL:[folder URLByAppendingPathComponent:@"style.safetensors"]];
	request.settings = @{ NFKTrainingSettingSteps: @2, NFKTrainingSettingResolution: @256 };
	NFKMLXTrainingImageFit *fit = [engine imageFitForRequest:request imageWidth:1600 imageHeight:900];
	XCTAssertEqual(fit.width % 64, 0);
	XCTAssertGreaterThan(fit.trimmedFraction, 0);
	if (release == nil) {
		XCTAssertEqualObjects([engine problemsWithRequest:request].firstObject.code, NFKTrainingProblemMissingModel);
		return;
	}
	if (NFKMLXGPU.metalLibraryURL == nil) {
		return;
	}
	XCTAssertEqual([engine problemsWithRequest:request].count, 0);
	NSError *error = nil;
	NFKTrainingJob *job = [engine startTrainingWithRequest:request error:&error];
	XCTAssertNotNil(job, @"%@", error);
	XCTestExpectation *ended = [self expectationWithDescription:@"ended"];
	job.completionHandler = ^(NFKTrainingJob *finished) {
		[ended fulfill];
	};
	[self waitForExpectations:@[ ended ] timeout:900];
	XCTAssertNil(job.error);
	XCTAssertEqual(job.stepReports.count, 2);

	NSArray<NSURL *> *adapters = @[ job.result.outputURL ];
	NSArray<NSNumber *> *strengths = @[ @1 ];
	id<NFKInferenceBackend> painter = [NFKMLXTextToImage backendWithModel:NFKMLXStableDiffusionModelStableDiffusion15
															 directoryURL:request.modelURL
															  adapterURLs:adapters
																strengths:strengths
																	error:&error];
	XCTAssertNotNil(painter, @"%@", error);
	NFKInferenceRequest *drawing = [[NFKInferenceRequest alloc]
		initWithInputs:@{ NFKInputPrompt: @"a flat blue square" }
			parameters:@{ NFKParameterSteps: @2, NFKParameterWidth: @256, NFKParameterHeight: @256 }];
	NFKInferenceResult *result = [painter runInferenceForRequest:drawing error:&error];
	XCTAssertNotNil([result outputForKey:NFKOutputImage], @"%@", error);
}

/// A released checkpoint's place: the environment's, else the one ~/.inferkit-validation.json names.
- (nullable NSString *)validationPathForKey:(NSString *)key
{
	NSString *path = NSProcessInfo.processInfo.environment[key];
	if (path == nil) {
		NSString *file = [NSHomeDirectory() stringByAppendingPathComponent:@".inferkit-validation.json"];
		NSData *data = [NSData dataWithContentsOfFile:file];
		id stated = data != nil ? [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL] : nil;
		path = [stated isKindOfClass:NSDictionary.class] ? stated[key] : nil;
	}
	return path != nil && [NSFileManager.defaultManager fileExistsAtPath:path] ? path : nil;
}

@end
