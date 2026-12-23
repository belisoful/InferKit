//
//  NFKSpeechRecognitionBackendTests.m
//  NFKTests
//
//  Recognition needs the user's consent, which a test bundle does not have, so these cover the
//  contract and the refusals. A transcription run is host-verified with an authorized app.
//

#import <XCTest/XCTest.h>
#import <InferKit/InferKit.h>
#if !TARGET_OS_TV
#import <Speech/Speech.h>
#endif

@interface NFKSpeechRecognitionBackend (NFKTests)
+ (nullable NSString *)usageDescription;
@end

/*! The backend in an app whose Info.plist has no speech usage description. */
@interface NFKUndescribedSpeechRecognitionBackend : NFKSpeechRecognitionBackend
@end

@implementation NFKUndescribedSpeechRecognitionBackend

+ (nullable NSString *)usageDescription
{
	return nil;
}

@end

/*! The backend in an app the user has not authorized, whatever this machine's setting is. */
@interface NFKUnauthorizedSpeechRecognitionBackend : NFKSpeechRecognitionBackend
@end

@implementation NFKUnauthorizedSpeechRecognitionBackend

+ (BOOL)isAuthorized
{
	return NO;
}

@end

@interface NFKSpeechRecognitionBackendTests : XCTestCase
@end

@implementation NFKSpeechRecognitionBackendTests

- (void)testTheBackendReportsItsIdentifierAndKeys
{
	NFKSpeechRecognitionBackend *backend = [NFKSpeechRecognitionBackend backend];
	XCTAssertEqualObjects(backend.backendIdentifier, @"apple-speech");
	XCTAssertTrue([backend.supportedInputKeys containsObject:NFKInputAudio]);
	XCTAssertTrue(backend.requiresOnDeviceRecognition, @"the audio stays on the machine by default");
	XCTAssertTrue(backend.addsPunctuation);
}

- (void)testTheLocaleDefaultsToTheUsersAndIsRestorable
{
	NFKSpeechRecognitionBackend *backend = [NFKSpeechRecognitionBackend backend];
	XCTAssertEqualObjects(backend.locale, NSLocale.currentLocale);

	NSLocale *swedish = [NSLocale localeWithLocaleIdentifier:@"sv-SE"];
	backend.locale = swedish;
	XCTAssertEqualObjects(backend.locale, swedish);
	backend.locale = nil;
	XCTAssertEqualObjects(backend.locale, NSLocale.currentLocale);

	XCTAssertEqualObjects([NFKSpeechRecognitionBackend backendWithLocale:swedish].locale, swedish);
}

- (void)testARequestWithoutAudioIsRefusedBeforeAnythingElse
{
	NFKSpeechRecognitionBackend *backend = [NFKSpeechRecognitionBackend backend];
	NSError *error = nil;
	NFKInferenceResult *result = [backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{}]
														   error:&error];
	XCTAssertNil(result);
#if TARGET_OS_TV
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceUnsupported);
#else
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceMissingInput);
#endif
}

- (void)testARequestNamesTheLanguage
{
	NFKSpeechRecognitionBackend *backend = [NFKSpeechRecognitionBackend backend];
	XCTAssertEqualObjects(backend.supportedParameterKeys, [NSSet setWithObject:NFKParameterSourceLanguage]);
	NFKAudioAsset *asset = [NFKAudioAsset audioAssetWithFileURL:[NSURL fileURLWithPath:@"/tmp/nfk-absent.wav"]];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: asset }
															   parameters:@{ NFKParameterSourceLanguage: @3 }];
	NSError *error = nil;
	XCTAssertNil([backend runInferenceForRequest:request error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceUnsupported, @"a language is a locale identifier");
}

- (void)testReadinessFollowsAuthorization
{
	NFKSpeechRecognitionBackend *backend = [NFKSpeechRecognitionBackend backend];
	if (!NFKSpeechRecognitionBackend.isAuthorized) {
		XCTAssertFalse(backend.isReady, @"an unauthorized app cannot transcribe");

		NFKAudioAsset *asset = [NFKAudioAsset audioAssetWithFileURL:[NSURL fileURLWithPath:@"/tmp/nfk-absent.wav"]];
		NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: asset }];
		NSError *error = nil;
		XCTAssertNil([backend runInferenceForRequest:request error:&error]);
#if TARGET_OS_TV
		XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceUnsupported);
#else
		XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceNotReady);
#endif
		return;
	}
#if !TARGET_OS_TV
	SFSpeechRecognizer *recognizer = [[SFSpeechRecognizer alloc] initWithLocale:backend.locale];
	XCTAssertEqual(backend.isReady, recognizer != nil && recognizer.isAvailable, @"an authorized app depends on the locale's recognizer");
#endif
}

- (void)testAskingWithoutAUsageDescriptionAnswersNo
{
	__block NSNumber *answer = nil;
	[NFKUndescribedSpeechRecognitionBackend requestAuthorizationWithCompletionHandler:^(BOOL authorized) {
		answer = @(authorized);
	}];
	XCTAssertEqualObjects(answer, @NO);
}

- (void)testARefusedRequestLeavesNoAudioInTheTemporaryDirectory
{
	NSData *audio = [NSUUID.UUID.UUIDString dataUsingEncoding:NSUTF8StringEncoding];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: audio }];
	NSError *error = nil;
	XCTAssertNil([[NFKUnauthorizedSpeechRecognitionBackend backend] runInferenceForRequest:request error:&error]);
#if !TARGET_OS_TV
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceNotReady);
#endif
	XCTAssertEqual([self temporaryAudioFilesHolding:audio], 0u);
}

#pragma mark Helpers

// Matched by content, since other processes share the temporary directory.
- (NSUInteger)temporaryAudioFilesHolding:(NSData *)audio
{
	NSURL *directory = [NSURL fileURLWithPath:NSTemporaryDirectory() isDirectory:YES];
	// No property is fetched with the listing: the directory holds thousands of other processes' files.
	NSArray<NSURL *> *files = [NSFileManager.defaultManager contentsOfDirectoryAtURL:directory
														  includingPropertiesForKeys:nil
																			 options:0
																			   error:NULL];
	NSUInteger count = 0;
	for (NSURL *file in files) {
		if (![file.pathExtension isEqualToString:@"wav"]) {
			continue;
		}
		NSNumber *size = nil;
		[file getResourceValue:&size forKey:NSURLFileSizeKey error:NULL];
		if (size.unsignedIntegerValue != audio.length) {
			continue;
		}
		if ([[NSData dataWithContentsOfURL:file] isEqualToData:audio]) {
			count += 1;
		}
	}
	return count;
}

@end
