//
//  NFKCoreMLLanguageBackendTests.m
//  NFKTests
//
//  Contract and load-ordering paths, and the generation loop over a stand-in for the loaded model. A
//  live generation run is host-verified against a converted model, as NFKCoreMLBackend's live run is.
//

#import <XCTest/XCTest.h>
#import <InferKit/NFKCoreMLLanguageBackend.h>
#import <InferKit/NFKInferenceKeys.h>
#import <InferKit/NFKInferenceRequest.h>
#import <InferKit/NFKInferenceResult.h>
#import <InferKit/NFKTokenizer.h>
#import <InferKit/NFKErrors.h>
#import <CoreML/CoreML.h>

API_AVAILABLE(macos(15.0), ios(18.0), tvos(18.0))
@interface NFKCoreMLLanguageBackend (NFKTests)
- (nullable NFKInferenceResult *)generateForRequest:(NFKInferenceRequest *)request
										   progress:(nullable void (^)(double progress, NSString *partialText))progress
										isCancelled:(nullable BOOL (^)(void))isCancelled
											  error:(NSError **)outError;
@end

/*! Reads any prompt as eight tokens and writes any reply as "1", which is also valid JSON. */
@interface NFKStubLanguageTokenizer : NFKTokenizer
@end

@implementation NFKStubLanguageTokenizer

- (NSInteger)eosTokenId
{
	return -1;
}

- (NSInteger)bosTokenId
{
	return -1;
}

- (NSArray<NSNumber *> *)encode:(NSString *)text
{
	return @[ @0, @1, @2, @3, @0, @1, @2, @3 ];
}

- (NSString *)decode:(NSArray<NSNumber *> *)tokenIds
{
	return @"1";
}

@end

/*! Stands in for a loaded MLModel that keeps state: every run answers the same logits. */
@interface NFKStubLanguageModel : NSObject
@property (nonatomic, strong) MLMultiArray *logits;
@property (nonatomic) NSUInteger runs;
@property (nonatomic, copy, nullable) void (^duringFirstRun)(void);
@end

@implementation NFKStubLanguageModel

- (id)newState
{
	return [[NSObject alloc] init];
}

- (nullable id<MLFeatureProvider>)predictionFromFeatures:(id<MLFeatureProvider>)features
											  usingState:(id)state
												   error:(NSError **)error
{
	self.runs += 1;
	if (self.runs == 1 && self.duringFirstRun != nil) {
		self.duringFirstRun();
	}
	return [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{ @"logits": self.logits } error:error];
}

@end

API_AVAILABLE(macos(15.0), ios(18.0), tvos(18.0))
@interface NFKCoreMLLanguageBackendTests : XCTestCase
@end

@implementation NFKCoreMLLanguageBackendTests

- (void)testTheBackendReportsItsIdentifier
{
	if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, *)) {
		NFKCoreMLLanguageBackend *backend = [NFKCoreMLLanguageBackend backendWithModelDirectoryURL:nil];
		XCTAssertEqualObjects(backend.backendIdentifier, @"coreml-llm");
	}
}

- (void)testAnUnloadedBackendDescribesTheComputeUnitsItWillLoadWith
{
	if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, *)) {
		NFKCoreMLLanguageBackend *backend = [NFKCoreMLLanguageBackend backendWithModelDirectoryURL:nil];
		XCTAssertEqualObjects(backend.modelInfo, @{ NFKModelInfoComputeUnits: @"all" });
		backend.computeUnits = MLComputeUnitsCPUAndGPU;
		XCTAssertEqualObjects(backend.modelInfo, @{ NFKModelInfoComputeUnits: @"cpu_and_gpu" });
	}
}

- (void)testANewBackendIsNotReady
{
	if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, *)) {
		NFKCoreMLLanguageBackend *backend = [NFKCoreMLLanguageBackend backendWithModelDirectoryURL:nil];
		XCTAssertFalse(backend.isReady);
	}
}

- (void)testPreparingWithoutADirectoryFails
{
	if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, *)) {
		NFKCoreMLLanguageBackend *backend = [NFKCoreMLLanguageBackend backendWithModelDirectoryURL:nil];
		NSError *error = nil;
		XCTAssertFalse([backend prepareWithError:&error]);
		XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceNotReady);
	}
}

- (void)testLoadingADirectoryWithoutAManifestFails
{
	if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, *)) {
		NSURL *directory = [self makeTemporaryDirectory];
		NFKCoreMLLanguageBackend *backend = [NFKCoreMLLanguageBackend backendWithModelDirectoryURL:nil];
		NSError *error = nil;
		XCTAssertFalse([backend loadModelFromDirectory:directory error:&error]);
		XCTAssertNotNil(error);
		XCTAssertFalse(backend.isReady);
	}
}

- (void)testAnUnsupportedTokenizerTypeFailsLoading
{
	if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, *)) {
		NSURL *directory = [self makeTemporaryDirectory];
		[self writeManifest:@{ @"tokenizer": @{ @"type": @"char-level", @"vocab": @"vocab.txt" } }
				toDirectory:directory];
		NFKCoreMLLanguageBackend *backend = [NFKCoreMLLanguageBackend backendWithModelDirectoryURL:nil];
		NSError *error = nil;
		XCTAssertFalse([backend loadModelFromDirectory:directory error:&error]);
		XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceUnsupported);
	}
}

- (void)testAValidTokenizerButMissingModelFailsAfterTheTokenizer
{
	if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, *)) {
		NSURL *directory = [self makeTemporaryDirectory];
		[self writeTokenizerFilesToDirectory:directory];
		[self writeManifest:@{
			@"tokenizer": @{ @"type": @"bpe-bytelevel", @"vocab": @"vocab.json", @"merges": @"merges.txt" },
		} toDirectory:directory];
		NFKCoreMLLanguageBackend *backend = [NFKCoreMLLanguageBackend backendWithModelDirectoryURL:nil];
		NSError *error = nil;
		XCTAssertFalse([backend loadModelFromDirectory:directory error:&error]);
		XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceNotReady);
	}
}

- (void)testLogitsOfAnUnreadableShapeOrTypeFailTheRun
{
	if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, *)) {
		NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }];
		NSError *error = nil;
		NFKStubLanguageModel *flat = [self modelWithLogitsOfShape:@[ @4 ] dataType:MLMultiArrayDataTypeFloat32];
		XCTAssertNil([[self backendOverModel:flat] runInferenceForRequest:request error:&error]);
		XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceBackendFailure);
		XCTAssertTrue([error.localizedDescription containsString:@"shape [4] and data type Float32"], @"%@", error);

		error = nil;
		NFKStubLanguageModel *integers = [self modelWithLogitsOfShape:@[ @1, @1, @4 ] dataType:MLMultiArrayDataTypeInt32];
		XCTAssertNil([[self backendOverModel:integers] runInferenceForRequest:request error:&error]);
		XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceBackendFailure);
		XCTAssertTrue([error.localizedDescription containsString:@"shape [1, 1, 4] and data type Int32"], @"%@", error);
	}
}

- (void)testAPlainReplyStaysPlainWhileAJSONRequestOverlapsIt
{
	if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, *)) {
		NFKStubLanguageModel *model = [self modelWithLogitsOfShape:@[ @1, @1, @4 ] dataType:MLMultiArrayDataTypeFloat32];
		NFKCoreMLLanguageBackend *backend = [self backendOverModel:model];
		NFKInferenceRequest *structured = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }
																	  parameters:@{ NFKParameterOutputFormat: @"json-object",
																					NFKParameterMaxTokens: @0 }];
		__block NFKInferenceResult *overlapping = nil;
		model.duringFirstRun = ^{
			overlapping = [backend runInferenceForRequest:structured error:NULL];
		};
		NFKInferenceRequest *plain = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }
																 parameters:@{ NFKParameterMaxTokens: @1 }];
		NSError *error = nil;
		NFKInferenceResult *result = [backend runInferenceForRequest:plain error:&error];
		model.duringFirstRun = nil;
		XCTAssertNotNil(overlapping);
		XCTAssertEqualObjects([result outputForKey:NFKOutputText], @"1", @"%@", error);
		XCTAssertNil([result outputForKey:NFKOutputStructured]);
	}
}

- (void)testACancelStopsThePromptBeforeItsNextRun
{
	if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, *)) {
		NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }];
		NFKStubLanguageModel *model = [self modelWithLogitsOfShape:@[ @1, @1, @4 ] dataType:MLMultiArrayDataTypeFloat32];
		NFKCoreMLLanguageBackend *backend = [self backendOverModel:model];
		XCTAssertNil([backend generateForRequest:request progress:nil isCancelled:^BOOL { return model.runs > 0; } error:NULL]);
		XCTAssertEqual(model.runs, 1u, @"one token at a time");

		NFKStubLanguageModel *prefill = [self modelWithLogitsOfShape:@[ @1, @2, @4 ] dataType:MLMultiArrayDataTypeFloat32];
		[backend setValue:prefill forKey:@"prefillModel"];
		[backend setValue:@2 forKey:@"prefillLength"];
		model.runs = 0;
		XCTAssertNil([backend generateForRequest:request progress:nil isCancelled:^BOOL { return prefill.runs > 0; } error:NULL]);
		XCTAssertEqual(prefill.runs, 1u, @"a chunk at a time");
		XCTAssertEqual(model.runs, 0u);
	}
}

#pragma mark Helpers

- (NFKStubLanguageModel *)modelWithLogitsOfShape:(NSArray<NSNumber *> *)shape dataType:(MLMultiArrayDataType)dataType
{
	NFKStubLanguageModel *model = [[NFKStubLanguageModel alloc] init];
	model.logits = [[MLMultiArray alloc] initWithShape:shape dataType:dataType error:NULL];
	for (NSInteger index = 0; index < model.logits.count; index++) {
		model.logits[index] = @(index);
	}
	return model;
}

- (NFKCoreMLLanguageBackend *)backendOverModel:(NFKStubLanguageModel *)model
{
	NFKCoreMLLanguageBackend *backend = [NFKCoreMLLanguageBackend backendWithModelDirectoryURL:nil];
	[backend setValue:model forKey:@"model"];
	[backend setValue:[[NFKStubLanguageTokenizer alloc] init] forKey:@"tokenizer"];
	[backend setValue:@"input_ids" forKey:@"inputFeatureName"];
	[backend setValue:@"logits" forKey:@"logitsFeatureName"];
	return backend;
}

- (NSURL *)makeTemporaryDirectory
{
	NSURL *directory = [[NSFileManager defaultManager].temporaryDirectory
		URLByAppendingPathComponent:[NSUUID UUID].UUIDString isDirectory:YES];
	[[NSFileManager defaultManager] createDirectoryAtURL:directory
							 withIntermediateDirectories:YES
											  attributes:nil
												   error:NULL];
	return directory;
}

- (void)writeManifest:(NSDictionary *)manifest toDirectory:(NSURL *)directory
{
	NSData *data = [NSJSONSerialization dataWithJSONObject:manifest options:0 error:NULL];
	[data writeToURL:[directory URLByAppendingPathComponent:@"manifest.json"] atomically:YES];
}

- (void)writeTokenizerFilesToDirectory:(NSURL *)directory
{
	NSData *vocab = [NSJSONSerialization dataWithJSONObject:@{ @"h": @0, @"i": @1 } options:0 error:NULL];
	[vocab writeToURL:[directory URLByAppendingPathComponent:@"vocab.json"] atomically:YES];
	[@"#version: 0.2\n" writeToURL:[directory URLByAppendingPathComponent:@"merges.txt"]
						atomically:YES
						  encoding:NSUTF8StringEncoding
							 error:NULL];
}

@end
