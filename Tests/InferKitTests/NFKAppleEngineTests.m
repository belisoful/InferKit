//
//  NFKAppleEngineTests.m
//  NFKTests
//
//  The three Apple frameworks the core gained beside Vision and VideoToolbox: sound classification,
//  speech synthesis, and text embedding. Each runs a system model, so these need no weights.
//

#import <XCTest/XCTest.h>
#import <AVFoundation/AVFoundation.h>
#import <InferKit/InferKit.h>
#import "../../Sources/InferKit/NFKSpeechSynthesisCompletion.h"

@interface NFKAppleEngineTests : XCTestCase
@end

@implementation NFKAppleEngineTests

#pragma mark Sound classification

- (void)testTheSoundBackendReportsItsContract
{
	NFKSoundClassificationBackend *backend = [NFKSoundClassificationBackend backend];
	XCTAssertTrue(backend.isReady);
	XCTAssertEqualObjects(backend.backendIdentifier, @"sound-analysis");
	XCTAssertTrue([backend.supportedInputKeys containsObject:NFKInputAudio]);
	XCTAssertEqualWithAccuracy(backend.minimumConfidence, 0.3, 1e-9);
}

- (void)testTheClassifierNamesTheSoundsItKnows
{
	NSArray<NSString *> *sounds = NFKSoundClassificationBackend.knownSounds;
	XCTAssertGreaterThan(sounds.count, (NSUInteger)100, @"Apple's classifier covers several hundred");
	XCTAssertTrue([sounds containsObject:@"speech"], @"speech is in every revision of the taxonomy");
}

- (void)testASpokenClipIsClassified
{
	// The synthesizer writes a file, which the classifier then reads: two of the new engines in one
	// pass, and no fixture to check in.
	NFKSpeechSynthesisBackend *voice = [NFKSpeechSynthesisBackend backend];
	XCTSkipIf(!voice.isReady, @"this machine has no system engine for it");
	NFKInferenceRequest *spoken =
		[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"The quick brown fox jumps over the lazy dog." }];
	NSError *error = nil;
	NFKInferenceResult *audio = [voice runInferenceForRequest:spoken error:&error];
	XCTAssertNotNil(audio, @"%@", error);

	NFKAudioAsset *asset = [audio outputForKey:NFKOutputAudio];
	XCTAssertNotNil(asset.fileURL);

	NFKSoundClassificationBackend *classifier = [NFKSoundClassificationBackend backend];
	classifier.minimumConfidence = 0.05;
	NFKInferenceResult *heard =
		[classifier runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: asset }]
									 error:&error];
	XCTAssertNotNil(heard, @"%@", error);
	if (heard != nil && heard.segments.count == 0 && NFKHardwareProfile.currentProfile.isVirtualMachine) {
		// A hosted runner is a virtual machine, where the classifier reports no window for a clip it
		// hears on real hardware. The clip's length is in the message, so the log says which of the
		// two engines went quiet.
		AVAudioFile *clip = [[AVAudioFile alloc] initForReading:asset.fileURL error:NULL];
		XCTSkip("the classifier heard nothing in this virtual machine; the synthesizer wrote %lld frames at %.0f Hz",
				(long long)clip.length, clip.fileFormat.sampleRate);
	}
	XCTAssertGreaterThan(heard.segments.count, (NSUInteger)0, @"a spoken clip fills at least one window");
	XCTAssertGreaterThan(heard.classifications.count, (NSUInteger)0);
	for (NFKClassification *sound in heard.classifications) {
		XCTAssertEqual(sound.classIndex, -1, @"SoundAnalysis publishes no index for %@", sound.label);
	}
}

- (void)testTheSoundBackendNeedsAFile
{
	NSError *error = nil;
	XCTAssertNil([[NFKSoundClassificationBackend backend]
				  runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{}] error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceMissingInput);
}

#pragma mark Speech synthesis

- (void)testTheVoiceBackendReportsItsContract
{
	NFKSpeechSynthesisBackend *backend = [NFKSpeechSynthesisBackend backend];
	XCTAssertEqualObjects(backend.backendIdentifier, @"apple-speech-synthesis");
	XCTAssertTrue([backend.supportedInputKeys containsObject:NFKInputPrompt]);
	XCTAssertGreaterThan(NFKSpeechSynthesisBackend.availableVoices.count, (NSUInteger)0);
	XCTAssertTrue(backend.isReady);
}

- (void)testSpeakingWritesAnAudioFile
{
	NFKSpeechSynthesisBackend *backend = [NFKSpeechSynthesisBackend backend];
	XCTSkipIf(!backend.isReady, @"this machine has no system engine for it");
	NSError *error = nil;
	NFKInferenceResult *result =
		[backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Hello." }]
								  error:&error];
	XCTAssertNotNil(result, @"%@", error);

	NFKAudioAsset *asset = [result outputForKey:NFKOutputAudio];
	XCTAssertTrue([NSFileManager.defaultManager fileExistsAtPath:asset.fileURL.path]);
	AVAudioFile *file = [[AVAudioFile alloc] initForReading:asset.fileURL error:&error];
	XCTAssertNotNil(file, @"%@", error);
	XCTAssertGreaterThan(file.length, 0, @"the file holds samples");
}

- (void)testSpeakingEndsOnASignalRatherThanItsDeadline
{
	// The write waits up to 120 seconds for the synthesizer to report that it has finished, and it
	// takes that report from either of the two signals the OS may use. A write that reaches the
	// deadline fails, so a passing run proves a signal arrived. The bound here names the regression
	// directly: speaking four words takes well under a second, and anything near the deadline is the
	// backend waiting for a signal the OS no longer sends.
	NFKSpeechSynthesisBackend *backend = [NFKSpeechSynthesisBackend backend];
	XCTSkipIf(!backend.isReady, @"this machine has no system engine for it");
	NSDate *start = [NSDate date];
	NSError *error = nil;
	NFKInferenceResult *result =
		[backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"The plate is ready." }]
								  error:&error];
	NSTimeInterval elapsed = -start.timeIntervalSinceNow;
	XCTAssertNotNil(result, @"%@", error);
	XCTAssertLessThan(elapsed, 20.0, @"the write ended on its deadline, not on a completion signal");
}

- (void)testEverySpokenFrameReachesTheFile
{
	NFKSpeechSynthesisBackend *backend = [NFKSpeechSynthesisBackend backend];
	XCTSkipIf(!backend.isReady, @"this machine has no system engine for it");
	NSError *error = nil;
	NFKInferenceResult *result =
		[backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"One two three four." }]
								  error:&error];
	XCTAssertNotNil(result, @"%@", error);

	// The backend counts what the synthesizer delivered against what it wrote and fails on a
	// difference, so the asset's own frame count is the one the file holds.
	NFKAudioAsset *asset = [result outputForKey:NFKOutputAudio];
	AVAudioFile *file = [[AVAudioFile alloc] initForReading:asset.fileURL error:&error];
	XCTAssertNotNil(file, @"%@", error);
	XCTAssertGreaterThan(asset.sampleRate, 0.0);
	XCTAssertEqualWithAccuracy(asset.durationSeconds * asset.sampleRate, (double)file.length, 1.0,
							   @"the reported duration and the file disagree about the frame count");
}

- (void)testSpeakingOffTheMainThreadAlsoEndsPromptly
{
	// The contract's caller runs inference off the main thread. The buffers and the completion
	// signal arrive on the main run loop, which this test leaves free to deliver them: waiting on an
	// expectation pumps that run loop, where blocking the main thread outright would starve the write.
	NFKSpeechSynthesisBackend *backend = [NFKSpeechSynthesisBackend backend];
	XCTSkipIf(!backend.isReady, @"this machine has no system engine for it");
	XCTestExpectation *spoken = [self expectationWithDescription:@"the utterance is written"];
	__block NFKInferenceResult *result = nil;
	__block NSError *error = nil;
	dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
		result = [backend runInferenceForRequest:
				  [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Off the main thread." }]
										   error:&error];
		[spoken fulfill];
	});
	[self waitForExpectations:@[ spoken ] timeout:30.0];
	XCTAssertNotNil(result, @"%@", error);
}

- (void)testACancelledUtteranceIsReportedApartFromAFinishedOne
{
	// Nothing in AVSpeechSynthesizer's public API cancels a write in progress, so the delegate that
	// carries the signal is driven here directly. The backend fails a cancelled request, because the
	// file then holds the audio up to the cancellation and nothing says how much is missing.
	NFKSpeechSynthesisCompletion *completion = [[NFKSpeechSynthesisCompletion alloc] init];
	__block NSInteger stops = 0;
	__block BOOL cancelled = NO;
	completion.whenStopped = ^(BOOL wasCancelled) {
		stops++;
		cancelled = wasCancelled;
	};

	AVSpeechSynthesizer *synthesizer = [[AVSpeechSynthesizer alloc] init];
	AVSpeechUtterance *utterance = [AVSpeechUtterance speechUtteranceWithString:@"Stopped."];

	[completion speechSynthesizer:synthesizer didFinishSpeechUtterance:utterance];
	XCTAssertEqual(stops, (NSInteger)1);
	XCTAssertFalse(cancelled, @"a finished utterance is not a cancelled one");

	[completion speechSynthesizer:synthesizer didCancelSpeechUtterance:utterance];
	XCTAssertEqual(stops, (NSInteger)2);
	XCTAssertTrue(cancelled);
}

- (void)testAChosenVoiceIsUsed
{
	NSString *identifier = NFKSpeechSynthesisBackend.availableVoices.firstObject;
	if (identifier == nil) {
		return;
	}
	NFKSpeechSynthesisBackend *backend = [NFKSpeechSynthesisBackend backend];
	backend.voiceIdentifier = identifier;
	XCTAssertEqualObjects(backend.voiceIdentifier, identifier);
	NSError *error = nil;
	XCTAssertNotNil([backend runInferenceForRequest:
					 [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"One." }] error:&error], @"%@", error);
}

- (void)testTheSpokenAssetStatesTheFilesRateChannelsAndDuration
{
	NFKSpeechSynthesisBackend *backend = [NFKSpeechSynthesisBackend backend];
	XCTSkipIf(!backend.isReady, @"this machine has no system engine for it");
	NSError *error = nil;
	NFKInferenceResult *result =
		[backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Hello there." }]
								  error:&error];
	XCTAssertNotNil(result, @"%@", error);
	NFKAudioAsset *asset = [result outputForKey:NFKOutputAudio];
	AVAudioFile *file = [[AVAudioFile alloc] initForReading:asset.fileURL error:&error];
	XCTAssertNotNil(file, @"%@", error);
	XCTAssertGreaterThan(asset.sampleRate, 0.0);
	XCTAssertEqual(asset.sampleRate, file.fileFormat.sampleRate);
	XCTAssertEqual(asset.channelCount, (NSInteger)file.fileFormat.channelCount);
	XCTAssertEqualWithAccuracy(asset.durationSeconds, (double)file.length / file.fileFormat.sampleRate, 1e-3);
}

// AVFoundation's scale starts at 0, its slowest rate, so a request for 0 is a request for that rate.
- (void)testTheSlowestRateSpeaksSlowerThanTheDefault
{
	NFKSpeechSynthesisBackend *backend = [NFKSpeechSynthesisBackend backend];
	XCTAssertEqualWithAccuracy(backend.rate, AVSpeechUtteranceDefaultSpeechRate, 1e-6);
	XCTSkipIf(!backend.isReady, @"this machine has no system engine for it");
	NSDictionary *inputs = @{ NFKInputPrompt: @"The quick brown fox jumps over the lazy dog." };
	NSError *error = nil;
	NFKInferenceResult *usual = [backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:inputs] error:&error];
	XCTAssertNotNil(usual, @"%@", error);
	NFKInferenceResult *slowest = [backend runInferenceForRequest:
		[NFKInferenceRequest requestWithInputs:inputs parameters:@{ NFKSpeechSynthesisParameterRate: @(AVSpeechUtteranceMinimumSpeechRate) }]
															 error:&error];
	XCTAssertNotNil(slowest, @"%@", error);
	double usualSeconds = [[usual outputForKey:NFKOutputAudio] durationSeconds];
	double slowestSeconds = [[slowest outputForKey:NFKOutputAudio] durationSeconds];
	XCTAssertGreaterThan(usualSeconds, 0.0);
	XCTAssertGreaterThan(slowestSeconds, usualSeconds * 1.2, @"usual %f s, slowest %f s", usualSeconds, slowestSeconds);
}

/*! The loudest sample of a spoken file, or a negative number when it cannot be read. */
- (float)peakOfAudioAt:(NSURL *)fileURL
{
	AVAudioFile *file = [[AVAudioFile alloc] initForReading:fileURL commonFormat:AVAudioPCMFormatFloat32 interleaved:NO
													  error:NULL];
	AVAudioPCMBuffer *buffer = [[AVAudioPCMBuffer alloc] initWithPCMFormat:file.processingFormat
															  frameCapacity:(AVAudioFrameCount)file.length];
	if (file == nil || buffer == nil || ![file readIntoBuffer:buffer error:NULL]) {
		return -1;
	}
	float peak = 0;
	for (AVAudioFrameCount frame = 0; frame < buffer.frameLength; frame++) {
		peak = MAX(peak, fabsf(buffer.floatChannelData[0][frame]));
	}
	return peak;
}

// A hosted backend is reached through its requests alone, so a request's voice and volume override the
// backend's properties for that request.
- (void)testARequestSetsTheVoiceAndTheVolume
{
	NSString *identifier = NFKSpeechSynthesisBackend.availableVoices.firstObject;
	if (identifier == nil) {
		return;
	}
	NFKSpeechSynthesisBackend *backend = [NFKSpeechSynthesisBackend backend];
	backend.voiceIdentifier = @"com.example.no-such-voice";
	NSError *error = nil;
	NFKInferenceResult *spoken = [backend runInferenceForRequest:
		[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Hello there." }
									parameters:@{ NFKParameterVoice: identifier }] error:&error];
	XCTAssertNotNil(spoken, @"%@", error);
	XCTAssertGreaterThan([self peakOfAudioAt:[[spoken outputForKey:NFKOutputAudio] fileURL]], 0.01f);

	NFKInferenceResult *silent = [backend runInferenceForRequest:
		[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Hello there." }
									parameters:@{ NFKParameterVoice: identifier, NFKSpeechSynthesisParameterVolume: @0 }]
														   error:&error];
	XCTAssertNotNil(silent, @"%@", error);
	XCTAssertEqual([self peakOfAudioAt:[[silent outputForKey:NFKOutputAudio] fileURL]], 0.0f);
	XCTAssertEqualObjects(backend.voiceIdentifier, @"com.example.no-such-voice", @"the request leaves the property as it was");
}

- (void)testARequestsSpeechSettingsAreChecked
{
	NFKSpeechSynthesisBackend *backend = [NFKSpeechSynthesisBackend backend];
	NSArray<NSDictionary<NSString *, id> *> *refused = @[ @{ NFKParameterVoice: @3 }, @{ NFKParameterSourceLanguage: @YES },
														  @{ NFKSpeechSynthesisParameterRate: @1.5 },
														  @{ NFKSpeechSynthesisParameterPitch: @0.1 },
														  @{ NFKSpeechSynthesisParameterVolume: @"loud" },
														  @{ NFKParameterVoice: @"com.example.no-such-voice" } ];
	for (NSDictionary<NSString *, id> *parameters in refused) {
		NSError *error = nil;
		XCTAssertNil([backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"One." }
																				  parameters:parameters] error:&error],
					 @"%@", parameters);
		XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceUnsupported, @"%@", parameters);
	}
	NSSet *keys = [NSSet setWithObjects:NFKParameterVoice, NFKParameterSourceLanguage, NFKSpeechSynthesisParameterRate,
				   NFKSpeechSynthesisParameterPitch, NFKSpeechSynthesisParameterVolume, nil];
	XCTAssertEqualObjects(backend.supportedParameterKeys, keys);
}

- (void)testSpeakingNeedsText
{
	NSError *error = nil;
	XCTAssertNil([[NFKSpeechSynthesisBackend backend]
				  runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{}] error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceMissingInput);
}

#pragma mark Text embedding

- (void)testTheEmbeddingBackendReportsItsContract
{
	NFKTextEmbeddingBackend *backend = [NFKTextEmbeddingBackend backend];
	XCTAssertEqualObjects(backend.backendIdentifier, @"natural-language-embedding");
	XCTAssertTrue([backend.supportedInputKeys containsObject:NFKInputPrompt]);
}

- (void)testASentenceBecomesAVector
{
	NFKTextEmbeddingBackend *backend = [NFKTextEmbeddingBackend backendWithLanguage:@"en"];
	XCTSkipIf(!backend.isReady, @"Apple ships no sentence model for English on this machine");
	XCTAssertGreaterThan(backend.dimension, 0);

	NSError *error = nil;
	NFKInferenceResult *result =
		[backend runInferenceForRequest:
		 [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"A gannet dives for fish." }] error:&error];
	XCTAssertNotNil(result, @"%@", error);
	XCTAssertEqual(result.embedding.count, (NSUInteger)backend.dimension);
}

- (void)testCloserSentencesEmbedCloser
{
	NFKTextEmbeddingBackend *backend = [NFKTextEmbeddingBackend backendWithLanguage:@"en"];
	XCTSkipIf(!backend.isReady, @"this machine has no system engine for it");
	NSArray<NSNumber *> *bird = [self embedding:@"A gannet dives for fish." with:backend];
	NSArray<NSNumber *> *seabird = [self embedding:@"A seabird plunges into the sea." with:backend];
	NSArray<NSNumber *> *tax = [self embedding:@"Quarterly tax returns are due on Friday." with:backend];
	if (bird == nil || seabird == nil || tax == nil) {
		return;
	}
	XCTAssertGreaterThan([self cosineBetween:bird and:seabird], [self cosineBetween:bird and:tax],
						 @"two sentences about seabirds sit closer than one about tax");
}

- (void)testAnUnsupportedLanguageIsNotReady
{
	NFKTextEmbeddingBackend *backend = [NFKTextEmbeddingBackend backendWithLanguage:@"xx-nonexistent"];
	XCTAssertFalse(backend.isReady);
	NSError *error = nil;
	XCTAssertNil([backend runInferenceForRequest:
				  [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"text" }] error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceNotReady);
}

- (nullable NSArray<NSNumber *> *)embedding:(NSString *)text with:(NFKTextEmbeddingBackend *)backend
{
	return [backend runInferenceForRequest:
			[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: text }] error:NULL].embedding;
}

- (double)cosineBetween:(NSArray<NSNumber *> *)a and:(NSArray<NSNumber *> *)b
{
	double dot = 0, na = 0, nb = 0;
	for (NSUInteger i = 0; i < MIN(a.count, b.count); i++) {
		double x = a[i].doubleValue, y = b[i].doubleValue;
		dot += x * y; na += x * x; nb += y * y;
	}
	return (na > 0 && nb > 0) ? dot / (sqrt(na) * sqrt(nb)) : 0;
}

@end
