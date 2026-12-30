//
//  NFKExamples.m
//  InferKitExamples
//
//  These examples are compiled and run by CI so the code in Docs/examples.md cannot silently drift.
//  Each method mirrors a section of Docs/examples.md — change an example here and update the matching
//  snippet there, and vice versa. The weight-free paths run and assert; the model/network backends
//  are exercised at the API-shape and contract level (constructing them and reading identity), so
//  their example code keeps compiling without needing weights or a server.
//

#import <XCTest/XCTest.h>
#import <CoreText/CoreText.h>
#import <CoreImage/CoreImage.h>
#import <InferKit/InferKit.h>
#import <CoreML/CoreML.h>

// Docs/examples.md: Async generation service (submit → poll → fetch). A subclass maps a specific
// service's JSON to the base's template methods; the base owns the submit/poll/fetch loop and the job
// handle. Here the mapping is exercised without a network call.
@interface ExampleImageGenerationBackend : NFKAsyncGenerationBackend
@end

@implementation ExampleImageGenerationBackend
- (NSDictionary<NSString *, id> *)submitBodyForRequest:(NFKInferenceRequest *)request
{
	return @{ @"prompt": request.prompt ?: @"", @"model": self.modelName ?: @"" };
}
- (nullable NSString *)jobIdentifierFromResponse:(NSDictionary *)response { return response[@"id"]; }
- (nullable NSURL *)statusURLForJobIdentifier:(NSString *)jobIdentifier
{
	return [self.submitURL URLByAppendingPathComponent:jobIdentifier];
}
- (BOOL)isSucceededStatusResponse:(NSDictionary *)response { return [response[@"status"] isEqual:@"succeeded"]; }
- (BOOL)isFailedStatusResponse:(NSDictionary *)response { return [response[@"status"] isEqual:@"failed"]; }
- (nullable NFKInferenceResult *)resultFromStatusResponse:(NSDictionary *)response error:(NSError **)error
{
	return [NFKInferenceResult resultWithOutputs:@{ NFKOutputText: response[@"output"] ?: @"" }];
}
@end

// Docs/examples.md: Models as tools. Two weight-free stand-ins: a "remote" model that calls the
// local model's tool on its first turn and answers from the tool's result on its second, and a
// "local" model that answers its prompt.
@interface ExampleToolCallingModel : NSObject <NFKInferenceBackend>
@end

@implementation ExampleToolCallingModel
- (BOOL)isReady { return YES; }
- (NSString *)backendIdentifier { return @"example-remote"; }
- (nullable NFKInferenceResult *)runInferenceForRequest:(NFKInferenceRequest *)request error:(NSError **)error
{
	NSDictionary *last = request.messages.lastObject;
	if ([last[@"role"] isEqual:@"tool"]) {
		return [NFKInferenceResult resultWithOutputs:@{ NFKOutputText: [@"The local model says: " stringByAppendingString:last[@"content"]] }];
	}
	NSString *tool = [request.parameters[NFKParameterTools] firstObject][@"name"];
	return [NFKInferenceResult resultWithOutputs:@{ NFKOutputToolCalls: @[ @{ @"id": @"call_1", @"name": tool,
																			  @"arguments": @{ NFKInputPrompt: @"Summarize: the meeting moved to Friday." } } ] }];
}
@end

@interface ExampleLocalModel : NSObject <NFKInferenceBackend>
@end

@implementation ExampleLocalModel
- (BOOL)isReady { return YES; }
- (NSString *)backendIdentifier { return @"example-local"; }
- (nullable NFKInferenceResult *)runInferenceForRequest:(NFKInferenceRequest *)request error:(NSError **)error
{
	return [NFKInferenceResult resultWithOutputs:@{ NFKOutputText: [request.prompt containsString:@"Friday"] ? @"Friday." : @"No date given." }];
}
@end

// Docs/examples.md: Model catalog. A package's descriptor provider, found by class name.
@interface ExampleModelDescriptors : NSObject <NFKModelDescriptorProvider>
@end

@implementation ExampleModelDescriptors
+ (NSArray<NFKModelDescriptor *> *)modelDescriptors
{
	NFKModelDescriptor *upscaler =
		[[NFKModelDescriptor alloc] initWithIdentifier:@"example.upscaler" displayName:@"Example Upscaler"
												family:@"example" summary:@"Enlarges an image four times."
												engine:NFKModelEnginePlugin registryName:nil
									 providerClassName:@"ExampleUpscalerProvider"
												 tasks:@[ NFKModelTaskUpscaling ]
									   inputModalities:nil outputModalities:nil
												inputs:@[ [NFKModelPort portWithKey:NFKInputImage required:YES] ]
											   outputs:@[ [NFKModelPort outputPortWithKey:NFKOutputImage required:YES] ]
											options:nil variants:nil license:nil requirements:nil
										   residencies:@[ NFKModelResidencyResident ] standIn:NO
									 introducedVersion:nil extensions:nil];
	return @[ upscaler ];
}
@end

// Docs/examples.md: Model catalog. A backend an app builds, which declares the keys it reads and writes.
@interface ExampleCaptioner : NSObject <NFKInferenceBackend>
@end

@implementation ExampleCaptioner
- (BOOL)isReady { return YES; }
- (NSString *)backendIdentifier { return @"example-captioner"; }
- (nullable NFKInferenceResult *)runInferenceForRequest:(NFKInferenceRequest *)request error:(NSError **)error
{
	return [NFKInferenceResult resultWithOutputs:@{ NFKOutputText: @"A plate." }];
}
- (NSSet<NSString *> *)supportedInputKeys { return [NSSet setWithObjects:NFKInputImage, NFKInputPrompt, nil]; }
- (NSSet<NSString *> *)supportedParameterKeys { return [NSSet setWithObject:NFKParameterMaxTokens]; }
- (NSSet<NSString *> *)supportedOutputKeys { return [NSSet setWithObject:NFKOutputText]; }
@end

// Docs/examples.md: Model catalog, building. The builder an engine registers.
@interface ExampleChatBuilder : NSObject <NFKModelBackendBuilding>
@property (nonatomic, nullable) NFKModelBuildRequest *lastRequest;
@end

@implementation ExampleChatBuilder
- (nullable id<NFKInferenceBackend>)backendForBuildRequest:(NFKModelBuildRequest *)request error:(NSError **)error
{
	self.lastRequest = request;
	NSNumber *bits = request.argumentOptions[NFKModelLoadOptionQuantizationBits];
	NSURL *files = request.location;
	id<NFKInferenceBackend> backend = [NFKPassthroughBackend backend];
	return [request applyPropertyOptionsToBackend:backend error:error] ? backend : nil;
}
@end

@interface NFKExamples : XCTestCase
@end

@implementation NFKExamples

// The shared catalog builds against a 64 GiB working set, so no example depends on the memory of the
// machine that runs it.
- (void)setUp
{
	[super setUp];
	NFKModelCatalog.sharedCatalog.memoryBudget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:(NSInteger)64 << 30];
}

- (void)tearDown
{
	NFKModelCatalog.sharedCatalog.memoryBudget = nil;
	[super tearDown];
}

#pragma mark The shared contract (Docs/examples.md: The shared contract)

- (void)testExampleTheSharedContractWithPassthrough
{
	NFKPassthroughBackend *backend = [NFKPassthroughBackend backend];
	backend.outputMap = @{ NFKOutputText: NFKInputPrompt };  // each output key maps to an input key

	NFKInferenceRequest *request =
		[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Explain diffraction in one sentence." }
									parameters:@{ NFKParameterMaxTokens: @64 }
								outputModality:NFKModalityText];

	NSError *error = nil;
	NFKInferenceResult *result = [backend runInferenceForRequest:request error:&error];
	XCTAssertEqualObjects(result.text, @"Explain diffraction in one sentence.");   // convenience for NFKOutputText
}

#pragma mark Freeing a model's memory (Docs/examples.md: The shared contract — Freeing a model's memory)

- (void)testExampleFreeingAModelsMemory
{
	NFKPassthroughBackend *backend = [NFKPassthroughBackend backend];
	NSError *error = nil;

	NSInteger resident = NFKInferenceResidentByteCount(backend);   // 0 when the backend measures nothing
	NSInteger peak = NFKInferencePeakByteCount(backend);
	XCTAssertEqual(resident, 0);
	XCTAssertEqual(peak, 0);

	NFKInferenceUnload(backend);                    // the passthrough holds no model, so it keeps running
	XCTAssertTrue(NFKInferenceIsLoaded(backend), @"a backend without isLoaded reads as loaded while ready");
	XCTAssertTrue(NFKInferencePrepare(backend, &error), @"%@", error);
}

#pragma mark Jobs, submit, completion (Docs/examples.md: Subsystems — Jobs)

- (void)testExampleSubmittingAJob
{
	NFKPassthroughBackend *backend = [NFKPassthroughBackend backend];
	backend.outputMap = @{ NFKOutputImage: NFKInputImage };
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: @"plate" }];

	XCTestExpectation *finished = [self expectationWithDescription:@"job finished"];
	NFKInferenceJob *job = NFKInferenceSubmit(backend, request, NULL);
	job.completionHandler = ^(NFKInferenceJob *completed) {
		XCTAssertEqual(completed.status, NFKInferenceJobStatusSucceeded);
		XCTAssertEqualObjects([completed.result outputForKey:NFKOutputImage], @"plate");
		[finished fulfill];
	};
	[self waitForExpectations:@[finished] timeout:5];
}

#pragma mark Tensor conversion (Docs/examples.md: Subsystems — Tensor conversion)

- (void)testExampleTensorConversionRoundTrip
{
	float interleavedRGBA[16] = {
		0.1f, 0.2f, 0.3f, 1.0f,  0.4f, 0.5f, 0.6f, 1.0f,
		0.7f, 0.8f, 0.9f, 1.0f,  0.15f, 0.25f, 0.35f, 1.0f,
	};
	NFKTensorSpec spec = NFKTensorSpecMake(2, 2, 3);        // defaults: CHW, RGBA order, mean 0 / scale 1

	float tensor[12];
	NFKInterleavedToTensor(interleavedRGBA, tensor, spec);
	XCTAssertEqual(NFKTensorElementCount(spec), (NSUInteger)12);

	float restored[16];
	NFKTensorToInterleaved(tensor, restored, spec);
	XCTAssertEqualWithAccuracy(restored[0], 0.1f, 1e-5);
}

#pragma mark Library and API version (Docs/examples.md: Subsystems — Library and API version)

- (void)testExampleLibraryAndAPIVersion
{
	BOOL supported = NFKInferKit.APIMajorVersion == NFK_API_VERSION_MAJOR
				  && NFKInferKit.APIMinorVersion >= NFK_API_VERSION_MINOR;
	NSLog(@"InferKit %@, API %@", NFKInferKit.releaseVersion, NFKInferKit.APIVersion);
	XCTAssertTrue(supported);
}

#pragma mark Simplifying a mesh (Docs/examples.md: Image → 3D object — Simplifying a mesh)

/*! A 21 × 21 vertex height field, 800 faces, standing in for a generated object. */
static NFKMesh *ExampleSheetMesh(void)
{
	NSMutableData *positions = [NSMutableData data];
	NSMutableData *indices = [NSMutableData data];
	for (uint32_t j = 0; j < 21; j++) {
		for (uint32_t i = 0; i < 21; i++) {
			float x = i / 10.0f - 1;
			float y = j / 10.0f - 1;
			float point[3] = { x, y, 0.2f * sinf(2 * x) * cosf(3 * y) };
			[positions appendBytes:point length:sizeof point];
			if (i < 20 && j < 20) {
				uint32_t a = j * 21 + i;
				uint32_t square[6] = { a, a + 1, a + 22, a, a + 22, a + 21 };
				[indices appendBytes:square length:sizeof square];
			}
		}
	}
	return [NFKMesh meshWithPositions:positions indices:indices error:NULL];
}

- (void)testExampleSimplifyingAMesh
{
	NFKMesh *mesh = ExampleSheetMesh();
	NSError *error = nil;

	NFKMeshSimplifierOptions *options = [[NFKMeshSimplifierOptions alloc] init];
	options.preservesNormalOrientation = YES;
	NFKMesh *simplified = [mesh meshBySimplifyingToFaceCount:200 options:options error:&error];
	NSData *glb = simplified.GLBData;

	XCTAssertEqual(simplified.faceCount, (NSUInteger)200, @"%@", error);
	XCTAssertGreaterThan(glb.length, (NSUInteger)0);
}

#pragma mark Point clouds (Docs/examples.md: Image → 3D object — Point clouds)

- (void)testExamplePointClouds
{
	float points[9] = { 0, 0, 0,  0.5f, 0, 0,  0, 0.5f, 0 };
	float shades[9] = { 1, 0, 0,  0, 1, 0,  0, 0, 1 };
	NSData *positions = [NSData dataWithBytes:points length:sizeof points];
	NSData *colors = [NSData dataWithBytes:shades length:sizeof shades];
	NSError *error = nil;

	NFKPointCloud *cloud = [[NFKPointCloud alloc] initWithPositions:positions normals:nil colors:colors error:&error];
	NSData *ply = cloud.PLYData;
	NFKPointCloud *edited = [NFKPointCloud pointCloudWithPLYData:ply error:&error];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPointCloud: edited }];

	XCTAssertEqualObjects(edited, cloud, @"%@", error);
	XCTAssertEqual([request inputForKey:NFKInputPointCloud], edited);
	XCTAssertEqualObjects(NFKModelValueTypeForKey(NFKInputPointCloud), NFKModelValueTypePointCloud);
}

#pragma mark MLMultiArray bridge (Docs/examples.md: Subsystems — Tensor conversion)

- (void)testExampleMLMultiArrayBridge
{
	float interleavedRGBA[16] = {
		0.1f, 0.2f, 0.3f, 1.0f,  0.4f, 0.5f, 0.6f, 1.0f,
		0.7f, 0.8f, 0.9f, 1.0f,  0.15f, 0.25f, 0.35f, 1.0f,
	};
	NFKTensorSpec spec = NFKTensorSpecMake(2, 2, 3);

	NSError *error = nil;
	MLMultiArray *array = NFKMultiArrayFromInterleaved(interleavedRGBA, spec, &error);
	XCTAssertNotNil(array, @"%@", error);
	XCTAssertEqualObjects(array.shape, (@[@1, @3, @2, @2]));    // [1, C, H, W]

	float restored[16];
	XCTAssertTrue(NFKInterleavedFromMultiArray(array, restored, spec));
	XCTAssertEqualWithAccuracy(restored[0], 0.1f, 1e-5);
}

#pragma mark Tokenizer (Docs/examples.md: Subsystems — Tokenizers)

- (void)testExampleTokenizerEncodeDecode
{
	NSURL *directory = [[NSFileManager defaultManager].temporaryDirectory
		URLByAppendingPathComponent:[NSUUID UUID].UUIDString isDirectory:YES];
	[[NSFileManager defaultManager] createDirectoryAtURL:directory withIntermediateDirectories:YES attributes:nil error:NULL];

	NSData *vocab = [NSJSONSerialization dataWithJSONObject:@{ @"h": @0, @"e": @1, @"l": @2, @"o": @3, @"he": @4, @"ll": @5, @"hell": @6, @"hello": @7 }
												   options:0 error:NULL];
	[vocab writeToURL:[directory URLByAppendingPathComponent:@"vocab.json"] atomically:YES];
	[@"#version: 0.2\nh e\nl l\nhe ll\nhell o\n" writeToURL:[directory URLByAppendingPathComponent:@"merges.txt"]
												 atomically:YES encoding:NSUTF8StringEncoding error:NULL];

	NSDictionary *manifest = @{ @"tokenizer": @{ @"type": @"bpe-bytelevel", @"vocab": @"vocab.json", @"merges": @"merges.txt" } };
	NSError *error = nil;
	NFKTokenizer *tokenizer = [NFKTokenizer tokenizerForManifest:manifest directory:directory error:&error];
	XCTAssertNotNil(tokenizer, @"%@", error);
	XCTAssertEqualObjects([tokenizer encode:@"hello"], (@[@7]));
	XCTAssertEqualObjects([tokenizer decode:@[@7]], @"hello");

	[[NSFileManager defaultManager] removeItemAtURL:directory error:NULL];
}

// Docs/examples.md: Subsystems — Tokenizers. The CLIP variant, which the Stable Diffusion text
// encoders take: text lowercases, a word's last piece carries "</w>", and the markers are the model
// input's rather than the tokenizer's output.
- (void)testExampleCLIPTokenizerEncodeDecode
{
	NSURL *directory = [[NSFileManager defaultManager].temporaryDirectory
		URLByAppendingPathComponent:[NSUUID UUID].UUIDString isDirectory:YES];
	[[NSFileManager defaultManager] createDirectoryAtURL:directory withIntermediateDirectories:YES attributes:nil error:NULL];

	NSData *vocab = [NSJSONSerialization dataWithJSONObject:@{ @"h": @0, @"e": @1, @"l": @2, @"o</w>": @3,
															   @"he": @4, @"ll": @5, @"hell": @6, @"hello</w>": @7 }
												   options:0 error:NULL];
	[vocab writeToURL:[directory URLByAppendingPathComponent:@"vocab.json"] atomically:YES];
	[@"#version: 0.2\nh e\nl l\nhe ll\nhell o</w>\n" writeToURL:[directory URLByAppendingPathComponent:@"merges.txt"]
														 atomically:YES encoding:NSUTF8StringEncoding error:NULL];

	NSDictionary *manifest = @{ @"tokenizer": @{ @"type": @"clip", @"vocab": @"vocab.json", @"merges": @"merges.txt" } };
	NSError *error = nil;
	NFKTokenizer *tokenizer = [NFKTokenizer tokenizerForManifest:manifest directory:directory error:&error];
	XCTAssertNotNil(tokenizer, @"%@", error);
	XCTAssertEqualObjects([tokenizer encode:@"HELLO"], (@[@7]));      // lowercased first
	XCTAssertEqualObjects([tokenizer decode:@[@7]], @"hello");

	[[NSFileManager defaultManager] removeItemAtURL:directory error:NULL];
}

#pragma mark Hugging Face hub (Docs/examples.md: Subsystems — Hugging Face hub)

- (void)testExampleHuggingFaceHubURLResolution
{
	NFKHFHub *hub = [NFKHFHub hubWithCacheDirectoryURL:nil];
	NSURL *remote = [hub remoteURLForRepo:@"Qwen/Qwen2.5-0.5B-Instruct" revision:nil path:@"tokenizer.json"];
	XCTAssertTrue([remote.absoluteString containsString:@"Qwen/Qwen2.5-0.5B-Instruct"]);   // no network: builds the URL
}

- (void)testExampleHuggingFaceHubCachePolicy
{
	NSString *name = [@"NFKExamplesHubCache-" stringByAppendingString:NSUUID.UUID.UUIDString];
	NSURL *cache = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:name]];
	[NSFileManager.defaultManager createDirectoryAtURL:cache withIntermediateDirectories:YES attributes:nil error:NULL];
	long long savedLimit = NFKHFHub.defaultCacheSizeLimit;

	NFKHFHub.defaultCacheSizeLimit = 20LL * 1024 * 1024 * 1024;         // every new hub, companions' included
	NFKHFHub *hub = [NFKHFHub hubWithCacheDirectoryURL:cache];
	hub.cacheSizeLimit = NFKHFHubUnlimitedCacheSize;                    // this hub only
	XCTAssertTrue(hub.excludesCacheFromBackup);                         // the default

	NSError *error = nil;
	XCTAssertTrue([NFKHFHub setExcludedFromBackup:YES forURL:cache error:&error]);
	XCTAssertTrue([NFKHFHub isExcludedFromBackup:cache]);
	XCTAssertTrue([hub pinCachedRepo:@"Qwen/Qwen2.5-0.5B-Instruct" revision:nil error:&error]);   // never evicted
	XCTAssertTrue([hub isCachedRepoPinned:@"Qwen/Qwen2.5-0.5B-Instruct" revision:nil]);
	XCTAssertTrue([hub trimCacheToSizeLimitWithError:&error]);          // after lowering a limit
	XCTAssertTrue([hub removeCachedRepo:@"Qwen/Qwen2.5-0.5B-Instruct" revision:nil error:&error]);
	XCTAssertEqual([hub cacheSize], 0LL);

	NFKHFHub.defaultCacheSizeLimit = savedLimit;
	[NSFileManager.defaultManager removeItemAtURL:cache error:NULL];
}

// Docs/examples.md: Subsystems — Downloading with progress, then removing. A URL source whose file is
// on this machine stands in for a Hugging Face repository, so the example runs without a network.
- (void)testExampleDownloadingWithProgressThenRemoving
{
	NSString *name = [@"NFKExamplesDownloads-" stringByAppendingString:NSUUID.UUID.UUIDString];
	NSURL *scratch = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:name]];
	NSURL *cache = [scratch URLByAppendingPathComponent:@"cache"];
	NSURL *release = [scratch URLByAppendingPathComponent:@"model.bin"];
	[NSFileManager.defaultManager createDirectoryAtURL:cache withIntermediateDirectories:YES attributes:nil error:NULL];
	XCTAssertTrue([[NSMutableData dataWithLength:256 * 1024] writeToURL:release atomically:YES]);
	NFKModelSource *source = [[NFKModelSource alloc] initWithKind:NFKModelSourceKindURL repository:nil revision:nil
															  URL:release layout:NFKModelSourceLayoutFile files:nil
											   requiresConversion:NO extensions:nil];
	NFKHFHub *hub = [NFKHFHub hubWithCacheDirectoryURL:cache];

	// What would this download, and how large?
	NSError *error = nil;
	NFKDownloadPlan *plan = [hub planDownloadOfModelSource:source error:&error];
	XCTAssertNotNil(plan, @"%@", error);
	long long remaining = plan.remainingByteCount;                     // bytes still to fetch
	XCTAssertEqual(remaining, 256LL * 1024);

	// Download it with progress. The handlers run on a background queue.
	XCTestExpectation *done = [self expectationWithDescription:@"download"];
	NFKDownload *download = [hub downloadWithPlan:plan progressHandler:^(NFKDownloadProgress *progress) {
		double fraction = progress.fractionCompleted;                  // a progress bar
		NSString *file = progress.currentFile.path;                    // "model.bin"
		double rate = progress.bytesPerSecond;
	} completionHandler:^(NSURL *localURL, NSError *downloadError) {
		[done fulfill];                                                // localURL: the cached file
	}];
	[self waitForExpectations:@[ done ] timeout:10];
	XCTAssertEqual(download.state, NFKDownloadStateCompleted);
	// Pause keeps the partial file, which the next download of the same files continues. Cancel leaves no
	// partial file in the cache. Both do nothing once the download completes.
	[download pause];                                                  // from a Pause button
	[download cancel];                                                 // from a Cancel button
	XCTAssertEqual(download.state, NFKDownloadStateCompleted);

	// "Downloaded · 256 KB" and a Delete button. The status reads the cache only.
	NFKDownloadStatus *status = [hub downloadStatusForModelSource:source];
	XCTAssertEqual(status.presence, NFKDownloadPresenceComplete);
	long long held = status.byteCount + status.partialByteCount;       // whole files and kept partials
	XCTAssertEqual(held, 256LL * 1024, @"nothing paused is held beside the whole files");
	NSString *label = [NSByteCountFormatter stringFromByteCount:status.byteCount countStyle:NSByteCountFormatterCountStyleFile];
	XCTAssertGreaterThan(label.length, 0u);

	NFKRemovalPlan *removal = [hub removalPlanForModelSource:source error:&error];
	for (NFKCachedFile *kept in removal.keptFiles) {
		// kept.reason: another downloaded model uses the file
	}
	NFKRemovalPlan *removed = [hub removeFilesInPlan:removal error:&error];
	XCTAssertEqual(removed.freedByteCount, removal.freedByteCount);
	XCTAssertEqual([hub downloadStatusForModelSource:source].presence, NFKDownloadPresenceAbsent);

	[NSFileManager.defaultManager removeItemAtURL:scratch error:NULL];
}

#pragma mark Backend contracts (Docs/examples.md: Text → text, Image → image)

- (void)testExampleLocalLanguageBackendContract
{
	if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, *)) {
		NSURL *directory = [NSURL fileURLWithPath:@"/models/qwen"];
		NFKCoreMLLanguageBackend *backend = [NFKCoreMLLanguageBackend backendWithModelDirectoryURL:directory];
		backend.computeUnits = MLComputeUnitsAll;
		XCTAssertEqualObjects(backend.backendIdentifier, @"coreml-llm");
		XCTAssertFalse(backend.isReady);                    // not ready until prepared
	}
}

// Docs/examples.md: Constraining the Core ML backend's output. The grammar mask lives in the core, so
// a request carrying the core keys is served on device and by the MLX backend alike; the grammar itself
// can be inspected against any byte-level vocabulary.
- (void)testExampleConstrainingTheLocalLanguageBackend
{
	NFKInferenceRequest *request =
		[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Describe Paris as JSON." }
									parameters:@{ NFKParameterOutputFormat: @"json-object",   // or "json" / "json-array"
												  NFKParameterMaxTokens: @96, NFKParameterTemperature: @0 }
								outputModality:NFKModalityText];
	XCTAssertEqualObjects(request.parameters[NFKParameterOutputFormat], @"json-object");
	NFKInferenceRequest *pick =
		[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Is the sky blue? Answer yes or no." }
									parameters:@{ NFKParameterChoices: @[ @"yes", @"no" ] }
								outputModality:NFKModalityText];
	XCTAssertEqual([pick.parameters[NFKParameterChoices] count], 2u);

	// The grammar over a toy byte-level vocabulary: single bytes at their own ids, the end token last.
	NSMutableArray<NSData *> *tokens = [NSMutableArray array];
	for (NSUInteger byte = 0; byte < 256; byte++) {
		uint8_t value = (uint8_t)byte;
		[tokens addObject:[NSData dataWithBytes:&value length:1]];
	}
	[tokens addObject:[NSData data]];
	NFKTokenVocabulary *vocabulary = [[NFKTokenVocabulary alloc] initWithTokens:tokens endToken:256];
	NFKJSONConstraint *json = [[NFKJSONConstraint alloc] initWithVocabulary:vocabulary root:NFKJSONRootObject];
	XCTAssertTrue([json acceptsText:@"{\"city\": \"Par"]);      // a prefix the grammar can complete
	XCTAssertTrue([json isCompleteText:@"{\"city\": \"Paris\"}"]);
	XCTAssertFalse([json acceptsText:@"[1, 2]"]);                 // an array, with an object root
}

- (void)testExampleRemoteBackendContract
{
	NFKRemoteBackend *backend = [NFKRemoteBackend backendWithEndpointURL:[NSURL URLWithString:@"http://localhost:11434/v1/chat/completions"]];
	backend.modelName = @"llama3.2";
	XCTAssertEqualObjects(backend.backendIdentifier, @"remote");
	XCTAssertTrue(backend.isReady);                         // an endpoint is set
}

- (void)testExampleTranscriptionBackendContract
{
	// Audio → text: point at an OpenAI-compatible transcriptions endpoint, set the model, and pass
	// audio under NFKInputAudio (an NFKAudioAsset or NSData). The call itself needs the network.
	NFKRemoteTranscriptionBackend *backend =
		[NFKRemoteTranscriptionBackend backendWithEndpointURL:[NSURL URLWithString:@"https://api.example.com/v1/audio/transcriptions"]];
	backend.modelName = @"whisper-1";
	XCTAssertEqualObjects(backend.backendIdentifier, @"remote-transcription");
	XCTAssertTrue(backend.isReady);                         // an endpoint is set

	// Meta's Muse Voice Transcribe answers on the meta preset's own route, which the factory selects.
	NFKRemoteTranscriptionBackend *muse = [NFKRemoteTranscriptionBackend backendForProvider:NFKRemoteProvider.meta
																					 apiKey:@"key"
																				  modelName:@"muse-voice-transcribe-1.0"];
	XCTAssertEqualObjects(muse.endpointURL.absoluteString, @"https://api.meta.ai/v1/asr/transcribe");
	XCTAssertEqual(muse.apiStyle, NFKRemoteTranscriptionAPIStyleMeta);
	NFKInferenceRequest *meeting = [NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: [NFKAudioAsset audioAssetWithFileURL:[NSURL fileURLWithPath:@"/tmp/meeting.wav"]] }
															   parameters:@{ NFKParameterSpeakerDiarization: @YES,
																			 NFKParameterSourceLanguage: @"English",
																			 NFKParameterVocabulary: @[ @"InferKit" ] }
														   outputModality:NFKModalityText];
	XCTAssertNotNil([meeting inputForKey:NFKInputAudio]);
}

- (void)testExampleCoreMLImageBackendContract
{
	NFKCoreMLBackend *backend = [NFKCoreMLBackend backendWithModelURL:[NSURL fileURLWithPath:@"/models/style.mlpackage"]];
	XCTAssertEqualObjects(backend.backendIdentifier, @"coreml");
	XCTAssertFalse(backend.isReady);
}

- (void)testExampleRemoteProviderPresets
{
	// Point at a service by name rather than a hand-typed URL. The preset carries the endpoint and the
	// protocol; the caller supplies the key and the model.
	NFKRemoteProvider *ollama = [NFKRemoteProvider providerWithIdentifier:@"ollama"];
	XCTAssertFalse(ollama.requiresAPIKey, @"a local server needs no key");

	id<NFKInferenceBackend> local = [NFKRemoteProvider backendForProvider:ollama
																   apiKey:nil
																modelName:@"llama3.2"];
	XCTAssertTrue(local.isReady);

	// Anthropic speaks a different protocol, so the factory hands back its own backend; the calling
	// code around it is unchanged.
	id<NFKInferenceBackend> claude = [NFKRemoteProvider backendForProvider:NFKRemoteProvider.anthropic
																	apiKey:@"sk-ant-…"
																 modelName:@"claude-sonnet-4-5"];
	XCTAssertEqualObjects(claude.backendIdentifier, @"anthropic-messages");

	// A system turn is written the same way for both; the Anthropic backend lifts it into the
	// top-level field the Messages API expects.
	NFKInferenceRequest *chat = [NFKInferenceRequest requestWithInputs:@{ NFKInputMessages: @[
		@{ @"role": @"system", @"content": @"Answer in one sentence." },
		@{ @"role": @"user", @"content": @"What is InferKit?" },
	] }];
	XCTAssertEqual(chat.messages.count, 2);
}

- (void)testExampleOpenCodeGateway
{
	// OpenCode Zen and Go serve each model on its maker's protocol behind one key. The factory reads
	// the model's route, so the same call returns the backend that model needs.
	NFKRemoteProvider *zen = NFKRemoteProvider.openCodeZen;
	id<NFKInferenceBackend> claude = [NFKRemoteProvider backendForProvider:zen apiKey:@"sk-…" modelName:@"claude-sonnet-5-5"];
	id<NFKInferenceBackend> gpt = [NFKRemoteProvider backendForProvider:zen apiKey:@"sk-…" modelName:@"gpt-5.5"];
	id<NFKInferenceBackend> glm = [NFKRemoteProvider backendForProvider:zen apiKey:@"sk-…" modelName:@"glm-5.3"];
	XCTAssertEqualObjects(claude.backendIdentifier, @"anthropic-messages");
	XCTAssertEqualObjects(gpt.backendIdentifier, @"remote-responses");
	XCTAssertEqualObjects(glm.backendIdentifier, @"remote");

	// Gemini models are served over Google's generateContent protocol, by its own backend. A model
	// added after this release is routed by hand.
	id<NFKInferenceBackend> gemini = [NFKRemoteProvider backendForProvider:zen apiKey:@"sk-…" modelName:@"gemini-3.5-flash"];
	XCTAssertEqualObjects(gemini.backendIdentifier, @"gemini-generatecontent");
	NFKRemoteProvider *routed = [zen providerWithAPIStyle:NFKRemoteAPIStyleAnthropicMessages forModelName:@"claude-next"];
	XCTAssertEqual([routed apiStyleForModelName:@"claude-next"], NFKRemoteAPIStyleAnthropicMessages);
}

- (void)testExampleGeminiGenerateContent
{
	// Gemini's native generateContent API, beside the OpenAI-compatible layer the gemini preset
	// points at. The model's parts come back with their thought signatures, so a tool conversation
	// continues on the same backend.
	NFKGeminiGenerateContentBackend *gemini = [NFKGeminiGenerateContentBackend backendForProvider:NFKRemoteProvider.googleGemini
																						 apiKey:@"AIza…"
																					  modelName:@"gemini-3.8-flash"];
	XCTAssertEqualObjects(gemini.endpointURL.absoluteString, @"https://generativelanguage.googleapis.com/v1beta/models");
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Plan a day in Oslo." }
															   parameters:@{ NFKParameterReasoningEffort: NFKReasoningEffortModerate }];
	XCTAssertEqualObjects(request.prompt, @"Plan a day in Oslo.");
	XCTAssertTrue(gemini.isReady);
}

- (void)testExampleRemoteModelDiscovery
{
	// No preset carries a default model name; the provider's own list is where a picker is filled
	// from. Every preset derives its URLs from one base, and a preset re-points at another address
	// with that one field changed — a runner on another port, or on another machine.
	NFKRemoteProvider *ollama = NFKRemoteProvider.ollama;
	XCTAssertEqualObjects(ollama.modelsURL.absoluteString, @"http://localhost:11434/v1/models");

	NFKRemoteProvider *lanOllama = [ollama providerWithBaseURL:[NSURL URLWithString:@"http://192.168.1.20:11434/v1"]];
	XCTAssertEqualObjects(lanOllama.identifier, @"ollama");
	XCTAssertEqualObjects(lanOllama.endpointURL.absoluteString, @"http://192.168.1.20:11434/v1/chat/completions");
	XCTAssertEqualObjects([NFKRemoteProvider.openAI URLForPath:@"audio/transcriptions"].absoluteString,
						  @"https://api.openai.com/v1/audio/transcriptions");

	// A runner that is not running is a different answer from an empty list. Nothing listens on the
	// discard port, so the call comes back with kNFKError_RemoteUnreachable rather than a model list.
	NFKRemoteProvider *stopped = [ollama providerWithBaseURL:[NSURL URLWithString:@"http://127.0.0.1:9/v1"]];
	NFKRemoteModelCatalog *catalog = [NFKRemoteModelCatalog catalogForProvider:stopped apiKey:nil];
	catalog.timeout = 5;
	NSError *error = nil;
	NSArray<NFKRemoteModel *> *models = [catalog modelsWithError:&error];   // blocks; off the render thread
	XCTAssertNil(models);
	XCTAssertEqual(error.code, kNFKError_RemoteUnreachable);

	// One entry of a provider's list, as the picker would show it.
	NFKRemoteModel *model = [NFKRemoteModel modelWithEntry:@{ @"id": @"llama3.2:latest", @"owned_by": @"library" }];
	XCTAssertEqualObjects(model.identifier, @"llama3.2:latest");
	XCTAssertEqualObjects(model.displayName, @"llama3.2:latest");
	XCTAssertEqualObjects(model.ownedBy, @"library");
}

- (void)testExampleFindingWhicheverLocalRunnerIsRunning
{
	// The five local presets, in the order discovery probes them. A caller that wants a different
	// set (another port, another machine) passes its own list to availableProvidersAmong:timeout:.
	NSArray<NFKRemoteProvider *> *local = NFKRemoteProvider.localProviders;
	XCTAssertEqualObjects([local valueForKey:@"identifier"], (@[ @"ollama", @"lmstudio", @"llamacpp", @"vllm", @"inferkit" ]));

	// One call instead of a choice the app cannot make: whichever runner is up answers, and nil
	// means none of them is. Blocks, so run it off the render thread.
	NFKRemoteProvider *running = NFKRemoteProvider.firstAvailableLocalProvider;
	id<NFKInferenceBackend> backend =
		[NFKRemoteProvider backendForFirstAvailableLocalProviderWithModelName:@"llama3.2"];
	XCTAssertTrue(running == nil || backend != nil);

	// The whole list, for a picker of the runners this machine has up right now.
	for (NFKRemoteProvider *provider in NFKRemoteProvider.availableLocalProviders) {
		XCTAssertFalse(provider.requiresAPIKey);   // NSLog(@"%@ is running", provider.displayName);
	}

	// One address on its own: any HTTP reply counts, so a rejected key is still a server that is
	// there. Nothing listens on the discard port, which is the unreachable answer.
	NFKRemoteProvider *stopped = [NFKRemoteProvider.ollama providerWithBaseURL:
								  [NSURL URLWithString:@"http://127.0.0.1:9/v1"]];
	NSError *error = nil;
	XCTAssertFalse([stopped isReachableWithAPIKey:nil timeout:2.0 error:&error]);
	XCTAssertEqual(error.code, kNFKError_RemoteUnreachable);
}

#pragma mark Serving (Docs/examples.md: Serving a model to other machines)

- (void)testExampleServingAModelToOtherMachines
{
	// The host: any backend under a model name. Beyond loopback a key is required unless the host
	// turns that off; this server listens on loopback only, on a port the system picks.
	NFKInferenceServer *server = [[NFKInferenceServer alloc] init];
	server.port = 0;
	server.loopbackOnly = YES;
	[server addBackend:[[NFKPassthroughBackend alloc] init] forModelName:@"echo"];
	NSError *error = nil;
	XCTAssertTrue([server startWithError:&error], @"%@", error);

	// The client: the inferkit preset at the server's address builds the native backend, which carries
	// every key of the request. A passthrough answers with its inputs.
	NFKRemoteProvider *provider = [NFKRemoteProvider.inferKit providerWithBaseURL:server.localBaseURL];
	id<NFKInferenceBackend> echo = [NFKRemoteProvider backendForProvider:provider apiKey:nil modelName:@"echo"];
	XCTAssertTrue([echo isKindOfClass:NFKRemoteInferKitBackend.class]);
	NFKInferenceResult *result = [echo runInferenceForRequest:
		[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hello" }] error:&error];
	XCTAssertEqualObjects([result outputForKey:NFKInputPrompt], @"hello", @"%@", error);

	// The OpenAI-compatible routes serve the same models to the core's other clients.
	NSArray<NFKRemoteModel *> *models = [provider modelsWithAPIKey:nil error:&error];
	XCTAssertEqualObjects(models.firstObject.identifier, @"echo", @"%@", error);
	NFKRemoteEmbeddingBackend *embedder = [NFKRemoteEmbeddingBackend backendForProvider:provider apiKey:nil modelName:@"echo"];
	XCTAssertEqualObjects(embedder.endpointURL, [server.localBaseURL URLByAppendingPathComponent:@"embeddings"]);

	// Discovery browses Bonjour for the timeout; this loopback-only server does not advertise.
	NSArray<NFKRemoteProvider *> *found = [NFKRemoteProvider discoverInferKitServersWithTimeout:0.2];
	XCTAssertNotNil(found);
	[server stop];
}

#pragma mark Models as tools (Docs/examples.md: Models as tools)

- (void)testExampleModelsAsTools
{
	id<NFKInferenceBackend> claude = [[ExampleToolCallingModel alloc] init];
	id<NFKInferenceBackend> localQwen = [[ExampleLocalModel alloc] init];

	NFKBackendTool *askQwen = [NFKBackendTool toolWithBackend:localQwen
														 name:@"ask_local_model"
											   outputModality:NFKModalityText
													  purpose:@"the text is private and must stay on this machine"];
	XCTAssertTrue([askQwen.toolDescription containsString:@"Use it when the text is private and must stay on this machine."]);
	NFKToolLoop *loop = [[NFKToolLoop alloc] initWithBackend:claude tools:@[ askQwen ]];

	NFKInferenceRequest *ask = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Summarize my notes with the local model." }
														   parameters:nil
													   outputModality:NFKModalityText];
	NSError *error = nil;
	NFKInferenceResult *result = [loop runInferenceForRequest:ask error:&error];
	XCTAssertEqualObjects(result.text, @"The local model says: Friday.", @"%@", error);
	NSArray<NFKToolInvocation *> *ran = [result outputForKey:NFKOutputToolInvocations];
	XCTAssertEqualObjects(ran.firstObject.toolName, @"ask_local_model");
	NSArray *conversation = [result outputForKey:NFKOutputMessages];
	XCTAssertEqual(conversation.count, 4u, @"the question, the call, its answer, and the reply");

	// A tool that is not a model is a handler block; the schema check runs before it.
	NFKInferenceTool *weather =
		[NFKInferenceTool toolWithName:@"get_weather"
						   description:@"Current weather in a city. Use it when the user asks about weather now. Returns the temperature and sky."
							parameters:@{ @"type": @"object",
										  @"properties": @{ @"city": @{ @"type": @"string", @"description": @"The city name." } },
										  @"required": @[ @"city" ] }
							   handler:^NFKToolResult *(NSDictionary *arguments, NSError **handlerError) {
			return [NFKToolResult resultWithText:[NSString stringWithFormat:@"18 C and clear in %@", arguments[@"city"]]];
		}];
	XCTAssertTrue([weather invokeWithArguments:@{}].isError, @"a missing city reaches the model as an error it can correct");
	XCTAssertEqualObjects([weather invokeWithArguments:@{ @"city": @"Paris" }].text, @"18 C and clear in Paris");
	loop.approvalHandler = ^BOOL(NSString *toolName, NSDictionary *arguments) {
		return YES;
	};
	loop.invocationHandler = ^(NFKToolInvocation *invocation) {
	};
}

- (void)testExampleServingToolsOverMCP
{
	// The server lists only the tools added to it; a hosted model is a tool once one is written for it.
	NFKInferenceServer *server = [[NFKInferenceServer alloc] init];
	server.port = 0;
	server.loopbackOnly = YES;
	server.MCPInstructions = @"Use ask_local_model for anything private.";
	NFKBackendTool *askQwen = [NFKBackendTool toolWithBackend:[[ExampleLocalModel alloc] init] name:@"ask_local_model"
											   outputModality:NFKModalityText purpose:@"the text is private"];
	[server addTool:askQwen];
	NSError *error = nil;
	XCTAssertTrue([server startWithError:&error], @"%@", error);
	XCTAssertEqualObjects(server.localMCPURL.path, @"/mcp");

	// Any MCP server's tools become NFKInferenceTool for a loop; here the server above.
	NFKMCPClient *client = [[NFKMCPClient alloc] initWithEndpointURL:server.localMCPURL apiKey:nil];
	NSArray<NFKInferenceTool *> *remoteTools = [client toolsWithError:&error];
	XCTAssertEqualObjects(remoteTools.firstObject.name, @"ask_local_model", @"%@", error);
	XCTAssertEqualObjects(client.instructions, @"Use ask_local_model for anything private.");
	NFKToolResult *answer = [remoteTools.firstObject invokeWithArguments:@{ NFKInputPrompt: @"When is the meeting? It moved to Friday." }];
	XCTAssertEqualObjects(answer.text, @"Friday.");

	// A provider that calls MCP servers itself takes a public one under NFKParameterMCPServers.
	NFKInferenceRequest *viaConnector = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Summarize my notes." }
		parameters:@{ NFKParameterMCPServers: @[ @{ @"url": @"https://tools.example.com/mcp", @"name": @"inferkit" } ] }
		outputModality:NFKModalityText];
	XCTAssertEqual([[viaConnector parameterForKey:NFKParameterMCPServers] count], 1u);
	[server stop];
}

- (void)testExampleAddingAStdioMCPServer
{
	// A server that runs as a program, configured the way `claude mcp add --transport stdio` takes it.
	// Nothing launches until the first call.
	NSURL *folder = [NSURL fileURLWithPath:NSTemporaryDirectory() isDirectory:YES];
	NFKMCPClient *files = [[NFKMCPClient alloc] initWithCommand:@"/opt/homebrew/bin/npx"
													  arguments:@[ @"-y", @"@modelcontextprotocol/server-filesystem", folder.path ]
													environment:@{ @"NODE_ENV": @"production" }
											workingDirectoryURL:folder];
	files.serverProcess.restartPolicy = NFKSubprocessRestartPolicyOnCrash;
	files.serverProcess.stateHandler = ^(NFKSubprocess *process, NFKSubprocessState state) {
		if (state == NFKSubprocessStateExited) {
			NSLog(@"exited %d: %@", process.terminationStatus, process.recentStandardError);
		}
	};
	XCTAssertEqual(files.transport, NFKMCPTransportStdio);
	XCTAssertEqual(files.serverProcess.state, NFKSubprocessStateIdle);

	// A stand-in server written in sh, so the example runs on any machine without a network. The short
	// timeouts bound the example if it stops answering.
	NSString *standIn =
		@"while IFS= read -r line; do\n"
		 "  id=$(printf '%s' \"$line\" | /usr/bin/sed -n 's/.*\"id\":\\([0-9]*\\).*/\\1/p')\n"
		 "  case \"$line\" in\n"
		 "  *'\"notifications/'*) ;;\n"
		 "  *'\"ping\"'*) printf '{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{}}\\n' \"$id\" ;;\n"
		 "  *'\"initialize\"'*) printf '{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{\"protocolVersion\":\"2025-06-18\","
		 "\"capabilities\":{\"tools\":{}},\"serverInfo\":{\"name\":\"stand-in\",\"version\":\"1\"}}}\\n' \"$id\" ;;\n"
		 "  *'\"tools/list\"'*) printf '{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{\"tools\":[{\"name\":\"read_note\","
		 "\"description\":\"Reads the note.\",\"inputSchema\":{\"type\":\"object\"}}]}}\\n' \"$id\" ;;\n"
		 "  *'\"tools/call\"'*) printf '{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{\"content\":[{\"type\":\"text\","
		 "\"text\":\"%s\"}]}}\\n' \"$id\" \"$NOTE\" ;;\n"
		 "  esac\n"
		 "done\n";
	NFKMCPClient *notes = [[NFKMCPClient alloc] initWithCommand:@"/bin/sh" arguments:@[ @"-c", standIn ]
													environment:@{ @"NOTE": @"Buy milk." } workingDirectoryURL:nil];
	notes.protocolTimeout = 10;
	notes.timeout = 10;
	NSError *error = nil;
	NSArray<NFKInferenceTool *> *noteTools = [notes toolsWithError:&error];
	XCTAssertEqualObjects(noteTools.firstObject.name, @"read_note", @"%@", error);
	XCTAssertEqualObjects([noteTools.firstObject invokeWithArguments:@{}].text, @"Buy milk.");
	XCTAssertTrue([notes pingWithError:&error], @"%@", error);
	[notes disconnect];
	XCTAssertEqual(notes.serverProcess.state, NFKSubprocessStateExited);
	XCTAssertEqual(notes.serverProcess.terminationStatus, 0, @"the server exits on its input closing");
}

- (void)testExampleLinkingTheServerToAnAgentCLI
{
	NFKInferenceServer *server = [[NFKInferenceServer alloc] init];
	server.port = 0;
	server.loopbackOnly = YES;
	NSError *error = nil;
	XCTAssertTrue([server startWithError:&error], @"%@", error);

	// A stand-in for claude that holds no registration, so the example runs on any machine.
	NSString *directory = [NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString];
	[NSFileManager.defaultManager createDirectoryAtPath:directory withIntermediateDirectories:YES attributes:nil error:NULL];
	NSString *stub = [directory stringByAppendingPathComponent:@"claude"];
	[@"#!/bin/sh\n[ \"$2\" = get ] && { echo \"No MCP server found with name: $3\"; exit 1; }\nexit 0\n"
		writeToFile:stub atomically:YES encoding:NSUTF8StringEncoding error:NULL];
	[NSFileManager.defaultManager setAttributes:@{ NSFilePosixPermissions: @0755 } ofItemAtPath:stub error:NULL];

	NFKAgentCLI *claude = NFKAgentCLI.claudeCode;
	claude.executableURL = [NSURL fileURLWithPath:stub];
	XCTAssertTrue(claude.isInstalled);
	XCTAssertTrue([claude linkServer:server name:@"inferkit" scope:NFKAgentCLIScopeUser
	  bearerTokenEnvironmentVariable:nil error:&error], @"%@", error);
	NFKAgentMCPLink *link = [claude MCPLinkNamed:@"inferkit" scope:NFKAgentCLIScopeUser error:&error];
	XCTAssertNil(link, @"the stand-in keeps nothing");
	XCTAssertTrue([claude unlinkMCPServerNamed:@"inferkit" scope:NFKAgentCLIScopeUser error:&error], @"%@", error);
	[NSFileManager.defaultManager removeItemAtPath:directory error:NULL];
	[server stop];
}

- (void)testExampleBalancingAcrossServers
{
	NFKInferenceServer *first = [[NFKInferenceServer alloc] init];
	NFKInferenceServer *second = [[NFKInferenceServer alloc] init];
	for (NFKInferenceServer *server in @[ first, second ]) {
		server.port = 0;
		server.loopbackOnly = YES;
		[server addBackend:[[NFKPassthroughBackend alloc] init] forModelName:@"echo"];
		XCTAssertTrue([server startWithError:NULL]);
	}

	// Two servers host the model; round robin makes the turn visible.
	NFKBalancedBackend *balanced = [NFKBalancedBackend backendWithModelName:@"echo"];
	balanced.policy = NFKBalancingPolicyRoundRobin;
	[balanced addServerWithBaseURL:first.localBaseURL apiKey:nil];
	[balanced addServerWithBaseURL:second.localBaseURL apiKey:nil];
	NSError *error = nil;
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hello" }];
	XCTAssertEqualObjects([[balanced runInferenceForRequest:request error:&error] outputForKey:NFKInputPrompt], @"hello", @"%@", error);
	XCTAssertEqualObjects(balanced.lastServerBaseURL, first.localBaseURL);
	[balanced runInferenceForRequest:request error:&error];
	XCTAssertEqualObjects(balanced.lastServerBaseURL, second.localBaseURL);

	// A conversation stays on the server that answered it, where a kept prompt is reused.
	NFKInferenceRequest *turn = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"and the action items?" }
															parameters:@{ NFKParameterConversationKey: @"meeting-42" }];
	[balanced runInferenceForRequest:turn error:&error];
	NSURL *home = balanced.lastServerBaseURL;
	[balanced runInferenceForRequest:turn error:&error];
	XCTAssertEqualObjects(balanced.lastServerBaseURL, home, @"%@", error);
	[first stop];
	[second stop];
}

- (void)testExampleLoadAndModelStatus
{
	NFKInferenceServer *server = [[NFKInferenceServer alloc] init];
	server.port = 0;
	server.loopbackOnly = YES;
	server.maximumQueuedRunsPerModel = 8;
	[server addBackend:[[NFKPassthroughBackend alloc] init] forModelName:@"echo"];
	NSError *error = nil;
	XCTAssertTrue([server startWithError:&error], @"%@", error);

	// The status route, read typed. A free slot starts a new request at once.
	NFKServerStatus *status = [NFKServerStatus fetchFromBaseURL:server.localBaseURL apiKey:nil error:&error];
	NFKServerModelStatus *echo = [status modelNamed:@"echo"];
	XCTAssertEqual(echo.queueLimit, 8, @"%@", error);
	XCTAssertEqualObjects(echo.estimatedWaitSeconds, @0);
	XCTAssertNil(echo.cachedInputShare, @"nil until a backend reports a cached count");
	XCTAssertEqualObjects(echo.backendStatus, @{}, @"the passthrough backend reports no state");
	XCTAssertNotEqual(status.host.thermalState, NFKServerThermalStateUnknown);

	// Leaving host details out keeps the models' load.
	server.reportsHostDetails = NO;
	status = [NFKServerStatus fetchFromBaseURL:server.localBaseURL apiKey:nil error:&error];
	XCTAssertNil(status.host);
	XCTAssertEqual([status modelNamed:@"echo"].limit, 1);
	[server stop];
}

- (void)testExampleCatalogModelsUnderPresetsAndAliases
{
	[self addExampleChatToTheSharedCatalog];
	ExampleChatBuilder *builder = [[ExampleChatBuilder alloc] init];
	[NFKModelCatalog registerBackendBuilder:builder forEngine:@"example-engine"];
	[self addTeardownBlock:^{
		[NFKModelCatalog registerBackendBuilder:nil forEngine:@"example-engine"];
	}];

	NFKInferenceServer *server = [[NFKInferenceServer alloc] init];
	server.port = 0;
	server.loopbackOnly = YES;
	NSError *error = nil;
	XCTAssertTrue([server addModelWithIdentifier:@"example.chat" options:nil catalog:nil forModelName:@"chat" error:&error],
				  @"%@", error);
	NFKModelPreset *q4 = [[NFKModelPreset alloc] initWithIdentifier:@"q4" title:@"4-bit" help:nil baseModelIdentifier:nil
														loadOptions:@{ NFKModelLoadOptionQuantizationBits: @4 }
													requestDefaults:nil suggested:NO extensions:nil];
	NFKModelPreset *cool = [[NFKModelPreset alloc] initWithIdentifier:@"cool" title:nil help:nil baseModelIdentifier:nil
														  loadOptions:nil requestDefaults:@{ NFKParameterTemperature: @0.2 }
															suggested:NO extensions:nil];
	XCTAssertTrue([server addPreset:q4 forBaseModelName:@"chat" error:&error], @"%@", error);
	XCTAssertTrue([server addPreset:cool forBaseModelName:@"chat" error:&error], @"%@", error);
	XCTAssertTrue([server addAlias:@"gpt-4o" forModelName:@"chat" requestDefaults:nil error:&error], @"%@", error);
	XCTAssertEqualObjects(server.modelNames, (@[ @"chat", @"chat@q4" ]), @"q4 loads on its own");
	XCTAssertEqualObjects(server.aliasNames, (@[ @"chat@cool", @"gpt-4o" ]), @"cool shares chat's backend");
	NFKBackendTool *tool = [server addToolForModelName:@"chat@q4" outputModality:NFKModalityText purpose:nil error:&error];
	XCTAssertEqualObjects(tool.name, @"chat__q4", @"%@", error);
	XCTAssertTrue([server startWithError:&error], @"%@", error);

	NFKRemoteInferKitBackend *client = [NFKRemoteInferKitBackend backendWithBaseURL:server.localBaseURL];
	client.modelName = @"chat@q4";
	NFKInferenceResult *result = [client runInferenceForRequest:
		[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }] error:&error];
	XCTAssertEqualObjects([result outputForKey:NFKInputPrompt], @"hi", @"%@", error);
	XCTAssertEqualObjects(builder.lastRequest.argumentOptions[NFKModelLoadOptionQuantizationBits], @4);
	XCTAssertEqualObjects(client.lastReportedLoad.baseModelName, @"chat");
	XCTAssertEqualObjects(client.lastReportedLoad.presetIdentifier, @"q4");

	NFKModelCatalog *served = [client fetchModelCatalogWithError:&error];
	XCTAssertNotNil([served descriptorWithIdentifier:@"example.chat"], @"%@", error);
	NFKHardwareProfile *machine = [client fetchServerHardwareProfileWithError:&error];
	XCTAssertEqualObjects(machine.chipName, NFKHardwareProfile.currentProfile.chipName, @"%@", error);
	NFKModelMemoryConstraints *limits = nil;
	NFKModelMemoryEstimate *needs = [client fetchMemoryEstimateForModelNamed:@"chat@q4" options:nil
																 constraints:&limits error:&error];
	// The 4-bit weights and 8192 positions of cache at 16 bits, as the catalog example computes them.
	XCTAssertEqual(needs.peakByteCount, 706250000 + 939524096, @"%@", error);
	XCTAssertNotNil(limits);
	[server stop];
}

- (void)testExampleRemoteEmbeddingsAndLocalRunners
{
	// Embeddings are the same shape everywhere, and the vector comes back under the core key the
	// on-device embedders use. Anthropic serves no embeddings endpoint, so its factory answers nil.
	NFKRemoteEmbeddingBackend *embedder = [NFKRemoteEmbeddingBackend backendForProvider:NFKRemoteProvider.ollama
																				 apiKey:nil
																			  modelName:@"nomic-embed-text"];
	XCTAssertEqualObjects(embedder.endpointURL.absoluteString, @"http://localhost:11434/v1/embeddings");
	XCTAssertTrue(embedder.isReady);
	XCTAssertNil([NFKRemoteEmbeddingBackend backendForProvider:NFKRemoteProvider.anthropic apiKey:@"k" modelName:@"m"]);

	// A local runner has a second surface, its native API, which is where "what is installed",
	// "what is loaded", and "get me this model" are answered. Only the presets with one hand it back.
	id<NFKLocalModelRunner> runner = NFKRemoteProvider.ollama.localRunner;
	XCTAssertNotNil(runner);
	XCTAssertEqualObjects(runner.nativeBaseURL.absoluteString, @"http://localhost:11434");
	XCTAssertTrue([runner respondsToSelector:@selector(pullModel:)], @"Ollama downloads");
	XCTAssertFalse([NFKRemoteProvider.lmStudio.localRunner respondsToSelector:@selector(pullModel:)],
				   @"LM Studio's REST surface does not");
	XCTAssertNil(NFKRemoteProvider.llamaCpp.localRunner, @"nothing beyond the OpenAI surface to adapt");

	// One entry of Ollama's installed list, as the picker would show it: the list carries no id,
	// and the size, quantization, context length, and capabilities come with it.
	NFKRemoteModel *installed = [NFKRemoteModel modelWithEntry:@{
		@"name": @"gpt-oss:20b", @"model": @"gpt-oss:20b", @"size": @13793441244,
		@"details": @{ @"quantization_level": @"MXFP4", @"context_length": @131072 },
		@"capabilities": @[ @"completion", @"tools", @"thinking" ],
	}];
	XCTAssertEqualObjects(installed.identifier, @"gpt-oss:20b");
	XCTAssertEqualObjects(installed.quantization, @"MXFP4");
	XCTAssertEqualObjects(installed.contextLength, @131072);
	XCTAssertTrue([installed.capabilities containsObject:@"tools"]);
}

- (void)testExampleRemoteSpeechImageAndVision
{
	// Text to speech: the same NFKOutputAudio the on-device speech backend answers with, a WAV by
	// default. A voice is required and has no default, for the reason a model name has none.
	NFKRemoteSpeechBackend *speaker = [NFKRemoteSpeechBackend backendForProvider:NFKRemoteProvider.openAI
																		  apiKey:@"sk-…" modelName:@"gpt-4o-mini-tts" voice:@"alloy"];
	XCTAssertEqualObjects(speaker.endpointURL.absoluteString, @"https://api.openai.com/v1/audio/speech");
	XCTAssertEqualObjects(speaker.responseFormat, @"wav");
	// OpenAI serves no voice list, so its documented set answers without a request.
	NSArray<NFKRemoteVoice *> *voices = [speaker availableVoicesWithError:NULL];
	XCTAssertTrue([[voices valueForKey:@"identifier"] containsObject:@"alloy"]);
	XCTAssertNil([NFKRemoteSpeechBackend backendForProvider:NFKRemoteProvider.anthropic apiKey:@"k" modelName:@"m" voice:@"v"]);

	// Image generation chooses its operation from the request the way the Stable Diffusion backend
	// does: a prompt alone generates, an image under NFKInputImage edits it, a mask inpaints.
	NFKRemoteImageBackend *painter = [NFKRemoteImageBackend backendForProvider:NFKRemoteProvider.openAI
																		apiKey:@"sk-…" modelName:@"gpt-image-1"];
	XCTAssertEqualObjects(painter.generationsURL.absoluteString, @"https://api.openai.com/v1/images/generations");
	XCTAssertEqualObjects(painter.editsURL.absoluteString, @"https://api.openai.com/v1/images/edits");

	// The codec under both, public: any of the three image representations the contract carries
	// becomes PNG bytes or a data URL, and any ImageIO-readable bytes become a 32BGRA pixel buffer.
	CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
	CGContextRef context = CGBitmapContextCreate(NULL, 2, 2, 8, 8, colorSpace,
												 kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst);
	CGColorSpaceRelease(colorSpace);
	CGContextSetRGBFillColor(context, 0, 0, 1, 1);
	CGContextFillRect(context, CGRectMake(0, 0, 2, 2));
	CGImageRef square = CGBitmapContextCreateImage(context);
	CGContextRelease(context);

	NSData *png = [NFKImageCoding PNGDataForImage:(__bridge id)square];
	XCTAssertNotNil(png);
	XCTAssertTrue([[NFKImageCoding dataURLForImage:(__bridge id)square] hasPrefix:@"data:image/png;base64,"]);
	CVPixelBufferRef decoded = [NFKImageCoding pixelBufferWithImageData:png];
	XCTAssertEqual(CVPixelBufferGetPixelFormatType(decoded), kCVPixelFormatType_32BGRA);
	CVPixelBufferRelease(decoded);

	// A vision question is the ordinary chat request with an image beside the prompt; the chat
	// backend attaches it to the user turn in the shape the endpoint reads. No new class.
	NFKInferenceRequest *look = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"What is in this frame?",
																		   NFKInputImage: (__bridge id)square }];
	XCTAssertNotNil([look inputForKey:NFKInputImage]);
	CGImageRelease(square);
}

- (void)testExampleALiveSourceOneUnitAtATime
{
	NSError *error = nil;
	__block double level = 0;                                      // the state the stream carries
	NFKBlockLiveStream *smoother =
		[[NFKBlockLiveStream alloc] initWithParameters:@{ @"weight": @0.5 }
										   unitHandler:^NFKInferenceResult *(NFKInferenceRequest *unit, NSError **unitError) {
			double weight = [[unit parameterForKey:@"weight"] doubleValue];
			level = weight * [[unit inputForKey:@"value"] doubleValue] + (1 - weight) * level;
			return [NFKInferenceResult resultWithOutputs:@{ @"level": @(level) }];
		} resetHandler:^{ level = 0; } closeHandler:nil];

	NFKInferenceResult *first = [smoother resultForUnit:[NFKInferenceRequest requestWithInputs:@{ @"value": @4 }]
												  error:&error];   // level 2
	NFKInferenceResult *second = [smoother resultForUnit:[NFKInferenceRequest requestWithInputs:@{ @"value": @4 }]
												   error:&error];  // level 3: it read the unit before
	XCTAssertEqualObjects([first outputForKey:@"level"], @2, @"%@", error);
	XCTAssertEqualObjects([second outputForKey:@"level"], @3);
	[smoother reset];                                              // the next unit runs as the first
	XCTAssertEqualObjects([[smoother resultForUnit:[NFKInferenceRequest requestWithInputs:@{ @"value": @4 }] error:&error]
						   outputForKey:@"level"], @2);
	[smoother close];

	id<NFKLiveStream> perUnit = NFKInferenceOpenLiveStream([NFKPassthroughBackend backend], nil, &error);
	XCTAssertNotNil(perUnit, @"a backend without a stream of its own runs each unit as a request: %@", error);
}

- (void)testExampleRemoteStreamingToolsAndRetries
{
	// Tools and a schema are contract keys, translated into each provider's shape; what the model
	// called comes back parsed under result.toolCalls, and a schema's reply under result.structured.
	NSDictionary *weather = @{ @"name": @"get_weather",
							   @"description": @"Current weather in a city.",
							   @"parameters": @{ @"type": @"object",
												 @"properties": @{ @"city": @{ @"type": @"string" } },
												 @"required": @[ @"city" ] } };
	NFKInferenceRequest *ask = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Weather in Paris?" }
														  parameters:@{ NFKParameterTools: @[ weather ] }
													  outputModality:NFKModalityText];
	XCTAssertEqual([[ask parameterForKey:NFKParameterTools] count], 1);

	NFKInferenceResult *turn = [NFKInferenceResult resultWithOutputs:@{
		NFKOutputToolCalls: @[ @{ @"id": @"call_1", @"name": @"get_weather",
								   @"arguments": @{ @"city": @"Paris" }, @"argumentsJSON": @"{\"city\":\"Paris\"}" } ] }];
	XCTAssertEqualObjects(turn.toolCalls.firstObject[@"arguments"][@"city"], @"Paris");
	XCTAssertNil(turn.text, @"a tool-calling turn has no text");

	// The chat backends stream through the ordinary job. Nothing listens on the discard port, so the
	// job fails with the unreachable code — asynchronously, through the completion handler, which
	// is the path a chat interface reads token by token when the server is there.
	NFKRemoteBackend *backend = [NFKRemoteBackend backendWithEndpointURL:[NSURL URLWithString:@"http://127.0.0.1:9/v1/chat/completions"]];
	backend.timeout = 5;
	NFKInferenceJob *job = [backend submitInferenceJobForRequest:ask];
	XCTAssertNotNil(job.cancellationHandler, @"cancelling the job cancels the request");
	XCTestExpectation *ended = [self expectationWithDescription:@"stream ended"];
	job.completionHandler = ^(NFKInferenceJob *j) { [ended fulfill]; };
	[self waitForExpectations:@[ ended ] timeout:10];
	XCTAssertEqual(job.status, NFKInferenceJobStatusFailed);
	XCTAssertEqual(job.error.code, kNFKError_RemoteUnreachable);

	// Every blocking remote call retries a rate limit or gateway error; the two knobs are global.
	XCTAssertEqual(NFKRemoteTransport.retryAttempts, 2);
	XCTAssertEqualWithAccuracy(NFKRemoteTransport.maximumRetryDelay, 8, 1e-9);
}

- (void)testExampleReasoningEffortAndWhatTheTurnCost
{
	// A reasoning model is asked how hard to think through one contract key. Each backend maps the
	// three levels to its provider's control: reasoning_effort on an OpenAI-compatible endpoint, a
	// thinking budget on the Messages API, the context's reasoning level on Apple's model.
	NFKInferenceRequest *request =
		[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Why is the sky blue?" }
									parameters:@{ NFKParameterReasoningEffort: NFKReasoningEffortDeep }];
	XCTAssertEqualObjects([request parameterForKey:NFKParameterReasoningEffort], @"deep");

	// What came back: the chain the model showed, and what the turn cost. A count the provider
	// leaves out is absent rather than zero, so a caller reads the key it needs.
	NFKInferenceResult *result = [NFKInferenceResult resultWithOutputs:@{
		NFKOutputText: @"Shorter wavelengths scatter more.",
		NFKOutputReasoning: @"Rayleigh scattering goes as the inverse fourth power.",
		NFKOutputUsage: @{ NFKUsageInputTokens: @11, NFKUsageOutputTokens: @7, NFKUsageReasoningTokens: @5 } }];
	NSDictionary *usage = [result outputForKey:NFKOutputUsage];
	XCTAssertEqualObjects(usage[NFKUsageInputTokens], @11);
	XCTAssertEqualObjects(usage[NFKUsageReasoningTokens], @5);
	XCTAssertNil(usage[NFKUsageCachedTokens], @"an unreported count is absent");

	NFKInferenceResult *paid = [NFKInferenceResult resultWithOutputs:@{ NFKOutputText: @"Paid for.",
		NFKOutputCost: @{ NFKCostAmount: [NSDecimalNumber decimalNumberWithString:@"0.0037756"], NFKCostCurrency: @"USD",
						  NFKCostBasis: NFKCostBasisCharged } }];
	NSDictionary *cost = [paid outputForKey:NFKOutputCost];
	XCTAssertEqualObjects([cost[NFKCostAmount] stringValue], @"0.0037756");
	XCTAssertEqualObjects(cost[NFKCostCurrency], @"USD");
	XCTAssertTrue([cost[NFKCostBasis] isEqual:NFKCostBasisCharged]);
	XCTAssertFalse([cost[NFKCostIsPartial] boolValue]);
	XCTAssertNil([result outputForKey:NFKOutputCost], @"unknown, not free");

	NFKModelPrice *price = [NFKModelPrice publishedPriceForModelName:@"claude-opus-5-6" provider:NFKRemoteProvider.anthropic];
	NSDictionary *spent = [result outputForKey:NFKOutputCost] ?: [price costForUsage:usage];
	XCTAssertEqualObjects([spent[NFKCostAmount] stringValue], @"0.000184", @"11 at $4 and 7 at $20 a million");
	XCTAssertEqualObjects(spent[NFKCostBasis], NFKCostBasisEstimated);
	XCTAssertNotNil(price.readDate);

	NFKPricedBackend *priced = [[NFKPricedBackend alloc] initWithBackend:[NFKPassthroughBackend new] price:price];
	priced.maximumCost = [NSDecimalNumber decimalNumberWithString:@"0.01"];
	priced.defaultMaximumOutputTokens = @2000;
	NSError *error = nil;
	XCTAssertNil([priced runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }] error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceCostLimitExceeded, @"2,000 tokens at $20 a million is 4 cents");
	XCTAssertNotNil(error.userInfo[NFKErrorCostQuoteKey]);
	XCTAssertGreaterThan([[result outputForKey:NFKOutputReasoning] length], 0);
}

- (void)testExampleRemoteMediaModes
{
	// Beside images, the chat backends take audio, documents, and a clip beside the prompt, and can
	// answer in speech. The request is the same shape whichever engine reads it.
	NSURL *pdf = [[NSURL fileURLWithPath:NSTemporaryDirectory()] URLByAppendingPathComponent:@"brief.pdf"];
	[[@"%PDF-1.4 example" dataUsingEncoding:NSUTF8StringEncoding] writeToURL:pdf atomically:YES];
	NFKInferenceRequest *summarize = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Summarize the brief.",
																			   NFKInputDocument: pdf }];
	XCTAssertEqualObjects([summarize inputForKey:NFKInputDocument], pdf);

	NFKInferenceRequest *spoken = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Read me the summary." }
															 parameters:@{ NFKParameterAudioOutput: @{ @"voice": @"alloy" } }
														 outputModality:NFKModalityAudio];
	XCTAssertEqualObjects([spoken parameterForKey:NFKParameterAudioOutput][@"voice"], @"alloy");

	// A clip rides the same request, sampled into evenly spaced frames for a vision model.
	NFKVideoAsset *clip = [NFKVideoAsset videoAssetWithFileURL:[NSURL fileURLWithPath:@"/tmp/clip.mp4"]];
	NFKInferenceRequest *watched = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"What happens in this clip?",
																			 NFKInputVideo: clip }
																parameters:@{ NFKParameterVideoFrameCount: @8 }
															outputModality:NFKModalityText];
	XCTAssertEqualObjects([watched inputForKey:NFKInputVideo], clip);
	XCTAssertEqualObjects([watched parameterForKey:NFKParameterVideoFrameCount], @8);
	[NSFileManager.defaultManager removeItemAtURL:pdf error:NULL];

	// The transcription backend gains what the on-device Whisper backend has: timed segments under
	// NFKOutputSegments, and translation to English through the sibling endpoint.
	NFKRemoteTranscriptionBackend *ears = [NFKRemoteTranscriptionBackend backendForProvider:NFKRemoteProvider.groq
																					 apiKey:@"gsk_…" modelName:@"whisper-large-v3"];
	ears.emitsTimestamps = YES;
	XCTAssertEqualObjects(ears.endpointURL.absoluteString, @"https://api.groq.com/openai/v1/audio/transcriptions");

	// Three more services: video generation as a job, rerank, and moderation.
	NFKRemoteVideoBackend *director = [NFKRemoteVideoBackend backendForProvider:NFKRemoteProvider.googleGemini
																		 apiKey:@"AIza…" modelName:@"veo-3.1-generate-preview"];
	XCTAssertEqualObjects(director.submitURL.absoluteString, @"https://generativelanguage.googleapis.com/v1beta/openai/videos");
	XCTAssertEqual(director.apiStyle, NFKRemoteVideoAPIStyleGeminiSoraCompatible);
	XCTAssertTrue([director isKindOfClass:NFKAsyncGenerationBackend.class], @"submit, poll, download");
	// The same request reaches another service by naming it; the backend speaks each one's shape.
	NFKRemoteVideoBackend *grok = [NFKRemoteVideoBackend backendForProvider:NFKRemoteProvider.xAI apiKey:@"xai-…" modelName:@"grok-imagine-video-1.5"];
	XCTAssertEqual(grok.apiStyle, NFKRemoteVideoAPIStyleXAI);
	NFKRemoteVideoBackend *muse = [NFKRemoteVideoBackend backendForProvider:NFKRemoteProvider.meta apiKey:@"LLM_…" modelName:@"muse-video-2.0"];
	XCTAssertEqual(muse.apiStyle, NFKRemoteVideoAPIStyleMeta);
	XCTAssertEqualObjects(muse.submitURL.absoluteString, @"https://api.meta.ai/v1/videos");
	NFKRemoteVideoBackend *veo = [NFKRemoteVideoBackend backendForProvider:NFKRemoteProvider.googleGemini apiStyle:NFKRemoteVideoAPIStyleGeminiVeo
																	apiKey:@"AIza…" modelName:@"veo-3.1-generate-preview"];
	XCTAssertEqualObjects(veo.submitURL.absoluteString, @"https://generativelanguage.googleapis.com/v1beta/models");

	NFKRemoteReranker *ranker = [NFKRemoteReranker rerankerForProvider:NFKRemoteProvider.together apiKey:@"k" modelName:@"Salesforce/Llama-Rank-V1"];
	XCTAssertEqualObjects(ranker.endpointURL.absoluteString, @"https://api.together.xyz/v1/rerank");
	XCTAssertTrue([ranker conformsToProtocol:@protocol(NFKInferenceBackend)], @"it runs a request as any backend does");

	NFKRemoteModerationBackend *gate = [NFKRemoteModerationBackend backendForProvider:NFKRemoteProvider.openAI apiKey:@"sk-…" modelName:@"omni-moderation-latest"];
	XCTAssertEqualObjects(gate.endpointURL.absoluteString, @"https://api.openai.com/v1/moderations");
	XCTAssertNil([NFKRemoteModerationBackend backendForProvider:NFKRemoteProvider.anthropic apiKey:@"k" modelName:@"m"]);
}

- (void)testExampleEveryHostedMode
{
	// The Responses API, where the service-run tools and the -pro models live. A wire-shaped tool
	// asks for a built-in one; the reply's id continues the conversation on the next request.
	NFKRemoteResponsesBackend *responses = [NFKRemoteResponsesBackend backendForProvider:NFKRemoteProvider.openAI
																				  apiKey:@"sk-…" modelName:@"gpt-5.6-sol"];
	XCTAssertEqualObjects(responses.endpointURL.absoluteString, @"https://api.openai.com/v1/responses");
	NFKInferenceRequest *research = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"What changed in Swift 7?" }
																parameters:@{ NFKParameterTools: @[ @{ @"type": @"web_search" } ],
																			  NFKParameterReasoningEffort: NFKReasoningEffortDeep }];
	XCTAssertNotNil(research);

	// GPT-6.3 Astra reads an uploaded clip with the service's video_read tool, which the openai preset
	// adds for a video file. A deadline lets it work on a hard task for up to a day as a background job
	// the backend polls; the service answers its own clock, and a turn the deadline cuts short says so.
	NFKRemoteResponsesBackend *astra = [NFKRemoteResponsesBackend backendForProvider:NFKRemoteProvider.openAI
																			  apiKey:@"sk-…" modelName:@"gpt-6.3-astra"];
	XCTAssertTrue(astra.readsVideoThroughTool);
	NFKRemoteFile *rally = [NFKRemoteFile fileWithIdentifier:@"file-abc123" mimeType:@"video/mp4"];
	NFKInferenceRequest *watch = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Where did each shot land?", NFKInputDocument: rally }];
	XCTAssertNotNil(watch);
	NFKInferenceRequest *season = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Schedule an 11-week season for 12 teams." }
															  parameters:@{ NFKParameterReasoningDeadline: @"24h" }];
	XCTAssertTrue([astra.supportedParameterKeys containsObject:NFKParameterReasoningDeadline]);
	XCTAssertEqualObjects([season parameterForKey:NFKParameterReasoningDeadline], @"24h");
	XCTAssertTrue([astra.supportedOutputKeys containsObject:NFKOutputReasoningDeadline]);
	XCTAssertEqualObjects(NFKFinishReasonDeadline, @"deadline");

	// Astra also hears audio: readsAudio, set on the openai preset, sends NFKInputAudio inline. A
	// service whose Responses API takes no audio refuses it.
	XCTAssertTrue(astra.readsAudio);
	XCTAssertTrue([astra.supportedInputKeys containsObject:NFKInputAudio]);
	NFKInferenceRequest *listen = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"What interrupted the speaker, and when?",
																			 NFKInputAudio: [NFKAudioAsset audioAssetWithFileURL:[NSURL fileURLWithPath:@"/tmp/call.mp3"]] }];
	XCTAssertNotNil([listen inputForKey:NFKInputAudio]);

	// Further clips go under NFKInputAudios, each as a part of its own, in order.
	XCTAssertTrue([astra.supportedInputKeys containsObject:NFKInputAudios]);

	// readsVideoLocally keeps a clip on this machine: the model asks for the intervals it wants, and the
	// backend answers with frames and sound decoded here. Each round of answers is another request.
	XCTAssertFalse(astra.readsVideoLocally);
	astra.readsVideoLocally = YES;
	XCTAssertEqual(astra.maximumVideoReadTurns, 32u);
	XCTAssertTrue([astra.supportedOutputKeys containsObject:NFKOutputToolTurnLimitReached]);

	// A steerable job runs over OpenAI's WebSocket and takes more input while the model works. A backend
	// sets the handler that carries the input; the completion says whether the model got it.
	NFKSteerableInferenceJob *draft = [[NFKSteerableInferenceJob alloc] init];
	draft.steeringHandler = ^(NFKInferenceRequest *input, void (^completion)(NSError *)) {
		XCTAssertEqualObjects([input inputForKey:NFKInputPrompt], @"One developer, two weeks.");
		completion(nil);
	};
	__block BOOL taken = NO;
	[draft steerWithRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"One developer, two weeks." }]
		  completionHandler:^(NSError *refused) {
		taken = refused == nil;
	}];
	XCTAssertTrue(taken);

	// Gemini's Interactions API: the output modality picks what comes back from one endpoint.
	NFKGeminiInteractionsBackend *gemini = [NFKGeminiInteractionsBackend backendWithAPIKey:@"AIza…" modelName:@"gemini-3.1-flash-tts-preview"];
	gemini.voice = @"Kore";
	NFKInferenceRequest *speak = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Say cheerfully: good morning!" }
															 parameters:@{} outputModality:NFKModalityAudio];
	XCTAssertEqual(speak.outputModality, NFKModalityAudio);
	XCTAssertTrue(gemini.isReady);

	// Gemini's voice library lists, designs, replicates, and deletes voices; a voice's identifier is
	// what the Interactions backend speaks with.
	NFKGeminiVoiceLibrary *voices = [NFKGeminiVoiceLibrary voiceLibraryForProvider:NFKRemoteProvider.googleGemini apiKey:@"AIza…"];
	XCTAssertEqualObjects(voices.endpointURL.absoluteString, @"https://generativelanguage.googleapis.com/v1beta/voices");
	NFKRemoteVoice *designed = [[NFKRemoteVoice alloc] initWithIdentifier:@"voice_abc" name:@"Astronomer" languages:@[ @"en-GB" ]
																	  raw:@{ @"sample_audio": @{ @"mime_type": @"audio/wav", @"data": @"UklGRg==" } }];
	XCTAssertEqual(designed.sampleAudioData.length, 4);
	gemini.voice = designed.identifier;

	// Gemini's Antigravity agent writes files in a hosted sandbox (an STL mesh for a 3D printer); the
	// environment store reads them back by the sandbox's id.
	NFKGeminiInteractionsBackend *maker = [NFKGeminiInteractionsBackend backendWithAPIKey:@"AIza…" modelName:@"gemini-4-argon"];
	maker.agentName = @"antigravity-preview-09-2026";
	XCTAssertTrue(maker.isReady);
	NFKGeminiEnvironmentStore *environments = [NFKGeminiEnvironmentStore environmentStoreForProvider:NFKRemoteProvider.googleGemini
																							  apiKey:@"AIza…"];
	XCTAssertEqualObjects(environments.endpointURL.absoluteString, @"https://generativelanguage.googleapis.com/v1beta/environments");

	// Fill-in-the-middle: the code before the gap is the prompt, the code after it the suffix.
	NFKRemoteCompletionBackend *infill = [NFKRemoteCompletionBackend backendForProvider:NFKRemoteProvider.mistral
																				 apiKey:@"k" modelName:@"codestral-latest"];
	XCTAssertEqualObjects(infill.endpointURL.absoluteString, @"https://api.mistral.ai/v1/fim/completions");
	NFKInferenceRequest *gap = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"def add(a, b):\n", NFKInputSuffix: @"\nprint(add(1, 2))" }];
	XCTAssertEqualObjects([gap inputForKey:NFKInputSuffix], @"\nprint(add(1, 2))");

	// OCR, classification, and a token count before sending.
	XCTAssertNotNil([NFKRemoteOCRBackend backendForProvider:NFKRemoteProvider.mistral apiKey:@"k" modelName:@"mistral-ocr-latest"]);
	XCTAssertNotNil([NFKRemoteClassifierBackend backendForProvider:NFKRemoteProvider.mistral apiKey:@"k" modelName:@"ft:classifier"]);
	NFKRemoteTokenCounter *counter = [NFKRemoteTokenCounter counterForProvider:NFKRemoteProvider.anthropic apiKey:@"k" modelName:@"claude-opus-5-5"];
	XCTAssertEqualObjects(counter.endpointURL.absoluteString, @"https://api.anthropic.com/v1/messages/count_tokens");

	// Transcription with speakers and word times, the same keys on every service that has them.
	NFKRemoteTranscriptionBackend *ears = [NFKRemoteTranscriptionBackend backendForProvider:NFKRemoteProvider.xAI
																					 apiKey:@"xai-…" modelName:@"grok-voice-transcribe-2.0"];
	XCTAssertEqualObjects(ears.endpointURL.absoluteString, @"https://api.x.ai/v1/stt");
	NFKInferenceRequest *meeting = [NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: [NFKAudioAsset audioAssetWithFileURL:[NSURL fileURLWithPath:@"/tmp/meeting.m4a"]] }
															   parameters:@{ NFKParameterSpeakerDiarization: @YES, NFKParameterWordTimestamps: @YES }];
	XCTAssertEqualObjects([meeting parameterForKey:NFKParameterSpeakerDiarization], @YES);

	// A live spoken conversation: the same calls and handlers on every provider's realtime socket.
	NFKRealtimeSession *live = [NFKRealtimeSession sessionForProvider:NFKRemoteProvider.openAI
															 apiStyle:NFKRealtimeAPIStyleOpenAIConversation
															   apiKey:@"sk-…" modelName:@"gpt-realtime-2.1"];
	live.voice = @"marin";
	live.audioHandler = ^(NSData *pcm) { /* 24 kHz 16-bit PCM to play */ };
	live.textHandler = ^(NSString *text, NFKRealtimeTextKind kind) { /* transcripts as they grow */ };
	XCTAssertEqualObjects(live.endpointURL.absoluteString, @"wss://api.openai.com/v1/realtime");
	XCTAssertEqual(live.inputSampleRate, 24000);

	// Gemini 4 Live watches a camera or screen feed and speaks when the scene changes. Its instructions
	// and tools change while the session stays open.
	NFKRealtimeSession *watcher = [NFKRealtimeSession sessionForProvider:NFKRemoteProvider.googleGemini
																apiStyle:NFKRealtimeAPIStyleGeminiLive
																  apiKey:@"AIza…" modelName:@"gemini-4-live"];
	watcher.extraConfiguration = @{ @"proactivity": @{ @"proactiveVideo": @YES } };
	watcher.audioHandler = ^(NSData *pcm) { /* 24 kHz 16-bit PCM to play */ };
	[watcher appendVideoFrame:[NSData data] mimeType:@"image/jpeg"];
	[watcher updateInstructions:@"Describe only what changed." tools:nil];
	XCTAssertEqualObjects(watcher.instructions, @"Describe only what changed.");
	XCTAssertEqual(watcher.inputSampleRate, 16000);

	// Full duplex: GPT-Live and Gemini Live Duplex listen and speak at once, with no turn to commit.
	NFKRealtimeSession *duplex = [NFKRealtimeSession sessionForProvider:NFKRemoteProvider.openAI
															   apiStyle:NFKRealtimeAPIStyleOpenAILive
																 apiKey:@"sk-…" modelName:@"gpt-live-1.2"];
	duplex.voice = @"marin";
	duplex.extraConfiguration = @{ @"speech_eagerness": @"low" };
	XCTAssertEqualObjects(duplex.endpointURL.absoluteString, @"wss://api.openai.com/v1/live/sessions");
	XCTAssertEqual(duplex.outputSampleRate, 24000);
	// Video reaches GPT-Live over WebRTC alone, through a libwebrtc build the app embeds. Without one the
	// session is nil and the error says what is missing.
	NSError *webRTCError = nil;
	NFKRealtimeSession *sighted = [NFKRealtimeSession webRTCSessionForProvider:NFKRemoteProvider.openAI
																	  apiStyle:NFKRealtimeAPIStyleOpenAILive
																		apiKey:@"sk-…" modelName:@"gpt-live-1.2"
																	   runtime:nil error:&webRTCError];
	if (sighted == nil) {
		XCTAssertEqual(webRTCError.code, kNFKError_InferenceUnsupported);
	}
	NFKRealtimeSession *partner = [NFKRealtimeSession sessionForProvider:NFKRemoteProvider.googleGemini
																apiStyle:NFKRealtimeAPIStyleGeminiLiveInteractions
																  apiKey:@"AIza…" modelName:@"gemini-live-duplex-1"];
	partner.voice = @"Fola";
	partner.extraConfiguration = @{ @"generation_config": @{ @"thinking_level": @"low" } };
	XCTAssertEqualObjects(partner.endpointURL.absoluteString, @"wss://generativelanguage.googleapis.com/v1beta/interactions/live");
	XCTAssertEqual(partner.inputSampleRate, 16000);

	// A file uploaded once and named by reference in later requests, on every service with a Files API.
	NFKRemoteFileStore *files = [NFKRemoteFileStore fileStoreForProvider:NFKRemoteProvider.anthropic apiKey:@"sk-ant-…"];
	XCTAssertEqual(files.apiStyle, NFKRemoteFileStoreAPIStyleAnthropic);
	NFKRemoteFile *contract = [NFKRemoteFile fileWithIdentifier:@"file_011C…" mimeType:@"application/pdf"];
	NFKInferenceRequest *review = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Summarize the termination clause.",
																			NFKInputDocument: contract }];
	XCTAssertEqualObjects([review inputForKey:NFKInputDocument], contract);

	// A hosted retrieval store, filled with uploaded files and searched directly.
	NFKRemoteRetrievalStore *library = [NFKRemoteRetrievalStore retrievalStoreForProvider:NFKRemoteProvider.openAI apiKey:@"sk-…"];
	XCTAssertEqual(library.apiStyle, NFKRemoteRetrievalAPIStyleOpenAI);
	XCTAssertNotNil(library.fileStore);

	// Usage, spend, and balance, read with a key the app's own user supplies at run time.
	NFKRemoteUsageReporter *usage = [NFKRemoteUsageReporter reporterForProvider:NFKRemoteProvider.anthropic apiKey:@"sk-ant-admin…"];
	XCTAssertEqualObjects(usage.endpointURL.absoluteString, @"https://api.anthropic.com/v1");
	XCTAssertNil([NFKRemoteUsageReporter reporterForProvider:NFKRemoteProvider.groq apiKey:@"k"]);
}

- (void)testExampleTypedDecisions
{
	// Jev, TypeSafe's System One model, answers typed questions about a state instead of generating
	// text. The factory hands back its backend; the model is required and jev-latest is the alias of
	// the current release.
	NFKTypeSafeBackend *jev = (NFKTypeSafeBackend *)[NFKRemoteProvider backendForProvider:NFKRemoteProvider.typeSafe
																				   apiKey:@"ts-…" modelName:@"jev-latest"];
	XCTAssertEqualObjects(jev.endpointURL.absoluteString, @"https://api.typesafe.ai/v1/systemone");
	XCTAssertTrue(jev.isReady);

	// Three question types: a choice among named options, a score on an ordered scale, and a noul,
	// which is whether a statement holds. The state is a string, or a JSON-serializable record.
	NSDictionary<NSString *, NFKDecisionQuestion *> *questions = @{
		@"department": [NFKDecisionQuestion choiceQuestionWithInstructions:@"Which team should handle this?"
																   options:@[ @"billing", @"technical", @"sales" ]
															  descriptions:@{ @"billing": @"Payments, invoicing, refunds",
																			  @"technical": @"Bugs, outages, integrations" }],
		@"severity": [NFKDecisionQuestion scoreQuestionWithInstructions:@"How severe is the problem?"
																 levels:@[ @"low", @"medium", @"high" ]],
		@"urgent": [NFKDecisionQuestion noulQuestionWithInstructions:@"The customer needs an answer today."],
	};
	NFKInferenceRequest *ask = [NFKInferenceRequest requestWithInputs:@{ NFKInputState: @"Help! My payouts have been failing for 3 days.",
																		 NFKInputQuestions: questions }];
	XCTAssertEqualObjects([ask inputForKey:NFKInputQuestions][@"severity"], questions[@"severity"]);
	XCTAssertEqualObjects(questions[@"department"].dictionaryRepresentation[@"criteria"][@"sales"], NSNull.null);

	// What comes back (needs network): jev.answersForState:questions:error: is the same call without
	// a request. Each answer carries the fields its type has and the probabilities behind it.
	NFKDecisionAnswer *department = [NFKDecisionAnswer answerWithDictionary:@{
		@"type": @"choice", @"choice": @"technical",
		@"probabilities": @{ @"billing": @0.08, @"technical": @0.85, @"sales": @0.07 }, @"confidence": @0.82 }];
	XCTAssertEqualObjects(department.choice, @"technical");
	XCTAssertEqualWithAccuracy(department.probabilities[@"technical"].doubleValue, 0.85, 1e-9);
	NFKDecisionAnswer *urgent = [NFKDecisionAnswer answerWithDictionary:@{ @"type": @"noul", @"noul": @0.91 }];
	XCTAssertEqualWithAccuracy(urgent.probability, 0.91, 1e-9);
	NFKInferenceResult *decided = [NFKInferenceResult resultWithOutputs:@{ NFKOutputAnswers: @{ @"department": department, @"urgent": urgent } }];
	XCTAssertEqualObjects(decided.answers[@"department"].choice, @"technical");
}

- (void)testExampleOpenAIDecisions
{
	// OpenAI's Decisions API takes the same questions and returns the same answers as Jev. It is one
	// more route on the openai preset; the model is required, and gpt-6-luna is the one it serves.
	NFKOpenAIDecisionsBackend *luna = [NFKOpenAIDecisionsBackend backendForProvider:NFKRemoteProvider.openAI
																			apiKey:@"sk-…" modelName:@"gpt-6-luna"];
	XCTAssertEqualObjects(luna.endpointURL.absoluteString, @"https://api.openai.com/v1/decisions");
	XCTAssertTrue(luna.isReady);

	// A photo rides beside the text; the backend sends it inline, the one form the service reads.
	CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
	CGContextRef context = CGBitmapContextCreate(NULL, 2, 2, 8, 8, colorSpace, kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst);
	CGColorSpaceRelease(colorSpace);
	CGImageRef photo = CGBitmapContextCreateImage(context);
	CGContextRelease(context);
	NFKInferenceRequest *inspect = [NFKInferenceRequest requestWithInputs:@{
		NFKInputState: @"Inspect the product in this photo.",
		NFKInputImage: (__bridge id)photo,
		NFKInputQuestions: @{ @"damaged": [NFKDecisionQuestion noulQuestionWithInstructions:@"The product has visible damage."] } }];
	XCTAssertNotNil([inspect inputForKey:NFKInputImage]);
	CGImageRelease(photo);

	// What comes back (needs network): a yes-or-no question is answered as a predicate, read into the
	// same probability a Jev noul fills, and a declined question comes back refused.
	NFKDecisionAnswer *damaged = [NFKDecisionAnswer answerWithDictionary:@{ @"type": @"predicate", @"name": @"damaged", @"probability": @0.92 }];
	XCTAssertEqual(damaged.type, NFKDecisionTypeNoul);
	XCTAssertEqualWithAccuracy(damaged.probability, 0.92, 1e-9);
	XCTAssertFalse(damaged.isRefused);
}

- (void)testExampleMetaVoiceImagesAndTokenCounts
{
	// Live dictation on Meta's speech-to-text socket: the key rides in the first frame, so the
	// session is built for the meta preset in its own style.
	NFKRealtimeSession *dictation = [NFKRealtimeSession sessionForProvider:NFKRemoteProvider.meta
																  apiStyle:NFKRealtimeAPIStyleMetaTranscription
																	apiKey:@"key" modelName:@"muse-voice-transcribe-1.0"];
	dictation.language = @"English";
	dictation.extraConfiguration = @{ @"mode": @"ENDPOINTING" };
	XCTAssertEqualObjects(dictation.endpointURL.absoluteString, @"wss://api.meta.ai/v1/asr/realtime");
	XCTAssertEqual(dictation.inputSampleRate, 24000);

	// The buffered route streams its transcript when streams is set and the request is submitted.
	NFKRemoteTranscriptionBackend *muse = [NFKRemoteTranscriptionBackend backendForProvider:NFKRemoteProvider.meta
																					 apiKey:@"key"
																				  modelName:@"muse-voice-transcribe-1.0"];
	muse.streams = YES;
	XCTAssertTrue(muse.isReady);

	// muse-image-1.0 and a token count before sending, both on the same preset.
	NFKRemoteImageBackend *painter = [NFKRemoteImageBackend backendForProvider:NFKRemoteProvider.meta
																		apiKey:@"key" modelName:@"muse-image-1.0"];
	XCTAssertEqual(painter.apiStyle, NFKRemoteImageAPIStyleMeta);
	NFKRemoteTokenCounter *counter = [NFKRemoteTokenCounter counterForProvider:NFKRemoteProvider.meta
																		apiKey:@"key" modelName:@"muse-spark-1.3"];
	XCTAssertEqualObjects(counter.endpointURL.absoluteString, @"https://api.meta.ai/v1/responses/input_tokens");
}

- (void)testExampleAnimatedAndVectorImageReplies
{
	// gpt-image-2.6 writes animated GIFs and SVGs. A GIF comes back as its first frame under
	// NFKOutputImage and the whole file as an NFKVideoAsset under NFKOutputVideo; an SVG comes back
	// as its source under NFKOutputText.
	NFKRemoteImageBackend *flare = [NFKRemoteImageBackend backendForProvider:NFKRemoteProvider.openAI
																	  apiKey:@"sk-…" modelName:@"gpt-image-2.6-flare"];
	NFKInferenceRequest *animate = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a lantern swaying, seamless loop" }
															   parameters:@{ NFKParameterOutputFormat: @"gif", @"frame_count": @9 }];
	XCTAssertEqualObjects(animate.parameters[NFKParameterOutputFormat], @"gif");
	NSSet<NSString *> *outputs = flare.supportedOutputKeys;
	XCTAssertTrue([outputs containsObject:NFKOutputVideo]);
	XCTAssertTrue([outputs containsObject:NFKOutputText]);
}

- (void)testExampleBlackForestLabsAndElevenLabs
{
	// FLUX is a job per request; the model name is the endpoint's path.
	NFKBlackForestLabsBackend *flux = [NFKBlackForestLabsBackend backendForProvider:NFKRemoteProvider.blackForestLabs
																			 apiKey:@"key" modelName:@"flux-3.1-image"];
	XCTAssertEqualObjects(flux.submitURL.absoluteString, @"https://api.bfl.ai/v1");
	XCTAssertTrue([flux.supportedInputKeys containsObject:NFKInputMask]);

	// ElevenLabs answers through the speech backend, whose request picks the route.
	NFKRemoteSpeechBackend *eleven = [NFKRemoteSpeechBackend backendForProvider:NFKRemoteProvider.elevenLabs
																		 apiKey:@"key" modelName:@"eleven_v4" voice:@"JBFqnCBsd6RMkjVDRZzb"];
	XCTAssertEqual(eleven.apiStyle, NFKRemoteSpeechAPIStyleElevenLabs);
	NFKRemoteTranscriptionBackend *scribe = [NFKRemoteTranscriptionBackend backendForProvider:NFKRemoteProvider.elevenLabs
																					   apiKey:@"key" modelName:@"scribe_v2"];
	XCTAssertEqual(scribe.apiStyle, NFKRemoteTranscriptionAPIStyleElevenLabs);
}

- (void)testExampleMessagesRouteOnMetaAndThePrefixCheck
{
	// Meta serves its Muse models on an Anthropic-format Messages route behind a Bearer key.
	NFKAnthropicBackend *museChat = [NFKAnthropicBackend backendForProvider:NFKRemoteProvider.meta
																	 apiKey:@"key" modelName:@"muse-spark-1.3"];
	museChat.maxTokens = 4096;
	XCTAssertEqualObjects(museChat.endpointURL.absoluteString, @"https://api.meta.ai/v1/messages");
	XCTAssertTrue(museChat.authorizesWithBearerToken);

	// Claude Fable 5.2 and Claude Opus 5.6 refuse replayed thinking after the system prompt or tools change. The backend
	// sends such a request once more without the refused thinking unless this is turned off, and
	// DropBlock asks the API to drop the blocks itself.
	NFKAnthropicBackend *fable = [NFKAnthropicBackend backendForProvider:NFKRemoteProvider.anthropic
																  apiKey:@"sk-ant-…" modelName:@"claude-fable-5-2"];
	XCTAssertTrue(fable.recoversFromPrefixMismatch);
	XCTAssertFalse(fable.authorizesWithBearerToken);
	fable.prefixMismatchBehavior = NFKAnthropicPrefixMismatchBehaviorDropBlock;
	XCTAssertEqual(fable.prefixMismatchBehavior, NFKAnthropicPrefixMismatchBehaviorDropBlock);
}

- (void)testExampleGeminiDecisions
{
	// Gemini's Decisions API takes the same questions and returns the same answers. It is one more
	// route beside the gemini preset's OpenAI layer; gemini-decision-1 is the model it serves.
	NFKGeminiDecisionsBackend *decider = [NFKGeminiDecisionsBackend backendForProvider:NFKRemoteProvider.googleGemini
																				apiKey:@"key" modelName:@"gemini-decision-1"];
	XCTAssertEqualObjects(decider.endpointURL.absoluteString, @"https://generativelanguage.googleapis.com/v1beta/decisions");
	XCTAssertTrue(decider.isReady);

	// A photo and a voice memo ride beside the text as content blocks; the resolution rides on the
	// image block.
	CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
	CGContextRef context = CGBitmapContextCreate(NULL, 2, 2, 8, 8, colorSpace, kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst);
	CGColorSpaceRelease(colorSpace);
	CGImageRef photo = CGBitmapContextCreateImage(context);
	CGContextRelease(context);
	NSURL *memoURL = [NSURL fileURLWithPath:@"/tmp/memo.wav"];
	NFKInferenceRequest *inspect = [NFKInferenceRequest requestWithInputs:@{
		NFKInputState: @"Inspect the returned parcel.",
		NFKInputImage: (__bridge id)photo,
		NFKInputAudio: [NFKAudioAsset audioAssetWithFileURL:memoURL],
		NFKInputQuestions: @{ @"damaged": [NFKDecisionQuestion noulQuestionWithInstructions:@"The parcel has visible damage."
																			   trueMeaning:@"a crack, a dent, or a tear"
																			  falseMeaning:nil] } }
															   parameters:@{ @"resolution": @"low" }
														   outputModality:NFKModalityText];
	XCTAssertTrue([decider.supportedInputKeys containsObject:NFKInputAudio]);
	XCTAssertNotNil([inspect inputForKey:NFKInputAudio]);
	CGImageRelease(photo);

	// What comes back (needs network): a noul carries its probability and, from this service, a
	// confidence.
	NFKDecisionAnswer *damaged = [NFKDecisionAnswer answerWithDictionary:@{ @"type": @"noul", @"noul": @0.92, @"confidence": @0.92 }];
	XCTAssertEqualWithAccuracy(damaged.probability, 0.92, 1e-9);
	XCTAssertEqualWithAccuracy(damaged.confidence, 0.92, 1e-9);
}

- (void)testExampleAsyncGenerationBackendContract
{
	ExampleImageGenerationBackend *backend = [[ExampleImageGenerationBackend alloc] init];
	backend.submitURL = [NSURL URLWithString:@"https://api.example.com/v1/generations"];
	backend.apiKey = @"secret-key";
	backend.modelName = @"my-generator";
	backend.pollInterval = 1.0;
	XCTAssertEqualObjects(backend.backendIdentifier, @"async-generation");
	XCTAssertTrue(backend.isReady);                         // a submit URL is set

	// The template methods map the service's JSON; the base drives submit → poll → fetch (needs network).
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a lighthouse" }];
	XCTAssertEqualObjects([backend submitBodyForRequest:request][@"prompt"], @"a lighthouse");
	XCTAssertEqualObjects([backend jobIdentifierFromResponse:@{ @"id": @"job-42" }], @"job-42");
	XCTAssertTrue([backend isSucceededStatusResponse:@{ @"status": @"succeeded" }]);
	NFKInferenceResult *result = [backend resultFromStatusResponse:@{ @"output": @"done" } error:NULL];
	XCTAssertEqualObjects(result.text, @"done");
}

// Docs/examples.md: Where Core ML actually runs. MLComputeUnits is a request; the plan reports where
// Core ML would place each operation, without running the model.
- (void)testExampleWhereCoreMLRuns
{
	NFKCoreMLBackend *backend = [NFKCoreMLBackend backendWithModelURL:nil];
	// MLComputeUnitsCPUOnly is zero, so an unset property would move every model to the CPU.
	XCTAssertEqual(backend.computeUnits, MLComputeUnitsAll);
	backend.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
	XCTAssertEqual(backend.computeUnits, MLComputeUnitsCPUAndNeuralEngine);

	// Whether this OS can answer at all. An older one fails rather than reporting an empty plan,
	// because "nothing is on the Neural Engine" and "cannot tell" are different answers.
	if (@available(macOS 14.4, iOS 17.4, tvOS 17.4, *)) {
		XCTAssertTrue(NFKComputePlan.isAvailable);
	} else {
		XCTAssertFalse(NFKComputePlan.isAvailable);
	}

	NSURL *absent = [[NSURL fileURLWithPath:NSTemporaryDirectory()]
					 URLByAppendingPathComponent:@"inferkit-example-absent.mlmodelc"];
	NSError *error = nil;
	NFKComputePlan *plan = [NFKComputePlan planForCompiledModelAtURL:absent
														computeUnits:backend.computeUnits
															   error:&error];
	XCTAssertNil(plan);
	XCTAssertNotNil(error);

	// With a real .mlmodelc the plan reads:
	//   plan.describedPlacement            "142 operations: 138 Neural Engine, 4 GPU, 0 CPU, …"
	//   plan.neuralEngineFraction          the share to watch while tuning a conversion
	//   plan.operatorNamesOffNeuralEngine  the operators to work on, most frequent first
}

// Docs/examples.md: Will this model fit? Three ceilings that are not interchangeable, plus a live
// reading of what is free.
- (void)testExampleWillThisModelFit
{
	NFKHardwareProfile *machine = NFKHardwareProfile.currentProfile;
	XCTAssertGreaterThan(machine.physicalMemory, 0);
	XCTAssertGreaterThan(machine.describedMachine.length, 0);

	// Size against Metal's recommendation, not the physical total: it is what the system expects to
	// stay resident, and it sits below what is installed.
	if (machine.recommendedWorkingSetSize > 0) {
		XCTAssertLessThan(machine.recommendedWorkingSetSize, machine.physicalMemory);
	}
	// A separate ceiling: one tensor cannot exceed this however much of the budget is unspent.
	XCTAssertGreaterThanOrEqual(machine.maximumBufferLength, 0);

	// Live — this is the number that decides whether a load succeeds right now.
	XCTAssertGreaterThan([NFKHardwareProfile availableMemory], 0);

	// Readings degrade rather than throwing, so a machine this was never run on still reports.
	XCTAssertNotNil(machine.chipName);
	XCTAssertNotNil(machine.graphicsArchitecture);
}

// Docs/examples.md: Audio → notes and structure. A music-transcription backend returns its notes as
// an NFKMIDISequence under NFKOutputMIDI; a music-structure backend returns labeled spans under
// NFKOutputSegments, beats under NFKOutputBeats, and the tempo under NFKOutputTempo. Both are core
// value types, so this runs without weights.
- (void)testExampleATranscriptionIsNotesYouCanWrite
{
	NFKMIDINote *root = [NFKMIDINote noteWithPitch:60 startSeconds:0.0 endSeconds:0.5 velocity:100];
	NFKMIDINote *third = [[NFKMIDINote alloc] initWithPitch:64
											   startSeconds:0.5
												 endSeconds:1.0
												   velocity:90
													program:4
												 percussion:NO
												  pitchBend:@[ @0.0, @0.25, @0.5 ]];
	NFKMIDISequence *sequence = [NFKMIDISequence sequenceWithNotes:@[ third, root ] tempoBPM:96.0];

	// The notes are ordered by time whatever order they arrive in.
	XCTAssertEqual(sequence.notes.firstObject.pitch, 60);
	XCTAssertEqualWithAccuracy(sequence.durationSeconds, 1.0, 1e-9);

	// A Standard MIDI File a DAW opens: the pitch bend rides on the note that carries it.
	NSData *midi = [sequence standardMIDIFileData];
	XCTAssertEqualObjects([midi subdataWithRange:NSMakeRange(0, 4)],
						  [@"MThd" dataUsingEncoding:NSASCIIStringEncoding]);

	NFKInferenceResult *result = [NFKInferenceResult resultWithOutputs:@{ NFKOutputMIDI: sequence }];
	XCTAssertEqual(result.midi.notes.count, 2);
}

- (void)testExampleAStructureAnalysisIsSectionsAndBeats
{
	NSArray<NFKAudioSegment *> *sections = @[
		[NFKAudioSegment segmentWithStartSeconds:0.0 endSeconds:15.2 label:@"intro" confidence:0.82],
		[NFKAudioSegment segmentWithStartSeconds:15.2 endSeconds:45.6 label:@"verse" confidence:0.91],
	];
	NSArray<NFKMusicBeat *> *beats = @[
		[NFKMusicBeat beatWithTimeSeconds:0.50 positionInBar:1],
		[NFKMusicBeat beatWithTimeSeconds:1.00 positionInBar:2],
	];
	NFKInferenceResult *result = [NFKInferenceResult resultWithOutputs:@{
		NFKOutputSegments: sections,
		NFKOutputBeats: beats,
		NFKOutputTempo: @120.0,
	}];

	XCTAssertEqualObjects(result.segments.firstObject.label, @"intro");
	// Position 1 is the downbeat, so a bar starts here.
	XCTAssertTrue(result.beats.firstObject.isDownbeat);
	XCTAssertFalse(result.beats.lastObject.isDownbeat);
	XCTAssertEqualWithAccuracy([[result outputForKey:NFKOutputTempo] doubleValue], 120.0, 1e-9);
}

#pragma mark Apple's own engines

// Docs/examples.md: Reading the text in an image (Vision, no weights)
- (void)testExampleReadingTextInAnImage
{
	// Vision performs text recognition on device with nothing to download, so this runs anywhere
	// the core runs. The picture is drawn here so the example is self-contained.
	CGColorSpaceRef space = CGColorSpaceCreateDeviceRGB();
	CGContextRef context = CGBitmapContextCreate(NULL, 600, 160, 8, 0, space,
												 kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little);
	CGColorSpaceRelease(space);
	CGContextSetRGBFillColor(context, 1.0, 1.0, 1.0, 1.0);
	CGContextFillRect(context, CGRectMake(0, 0, 600, 160));
	CTFontRef font = CTFontCreateWithName(CFSTR("Helvetica"), 72.0, NULL);
	NSAttributedString *text =
		[[NSAttributedString alloc] initWithString:@"INFERKIT"
										attributes:@{ (__bridge NSString *)kCTFontAttributeName: (__bridge id)font }];
	CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)text);
	CGContextSetTextPosition(context, 24.0, 48.0);
	CTLineDraw(line, context);
	CFRelease(line);
	CFRelease(font);
	CGImageRef image = CGBitmapContextCreateImage(context);
	CGContextRelease(context);

	NFKVisionTextBackend *backend = [NFKVisionTextBackend backend];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)image }];
	NSError *error = nil;
	NFKInferenceResult *result = [backend runInferenceForRequest:request error:&error];
	CGImageRelease(image);

	XCTAssertEqualObjects(result.text, @"INFERKIT", @"%@", error);
	// Each line also arrives as a detection, so a caller can box what it read.
	XCTAssertEqualObjects(result.detections.firstObject.label, @"INFERKIT");
}

// Docs/examples.md: Apple's own engines — a mask, a pose, a face, or an image embedding
- (void)testExampleMaskPoseFaceAndFeaturePrint
{
	CGImageRef image = [self exampleSquareImage];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)image }];
	NSError *error = nil;

	NFKVisionSegmentationBackend *subject =
		[NFKVisionSegmentationBackend backendWithKind:NFKVisionSegmentationKindForegroundInstance];
	if (subject.isReady) {
		// Vision decides what counts as a subject, so a plate may have none; the run says which.
		NSError *maskError = nil;
		NFKInferenceResult *masked = [subject runInferenceForRequest:request error:&maskError];
		CVPixelBufferRef matte = (__bridge CVPixelBufferRef)[masked outputForKey:NFKOutputMask];
		XCTAssertTrue(matte != NULL || maskError.code == kNFKError_InferenceBackendFailure, @"%@", maskError);
	}

	NSArray<NFKKeypoint *> *joints = [[[NFKVisionPoseBackend backend] runInferenceForRequest:request error:&error]
									  outputForKey:NFKOutputPose];
	XCTAssertEqualObjects(joints, @[], @"nobody in the plate: %@", error);
	NSArray<NFKDetection *> *faces = [[[NFKVisionFaceBackend backend] runInferenceForRequest:request error:&error]
									  outputForKey:NFKOutputDetections];
	XCTAssertEqualObjects(faces, @[], @"no face in the plate: %@", error);
	NSArray<NSNumber *> *print = [[[NFKVisionFeaturePrintBackend backend] runInferenceForRequest:request error:&error] embedding];
	XCTAssertGreaterThan(print.count, (NSUInteger)0, @"%@", error);
	CGImageRelease(image);
}

// Docs/examples.md: Apple's own engines — a barcode is a detection with four corners
- (void)testExampleReadingABarcode
{
	CGImageRef image = [self exampleQRCodeImageWithPayload:@"INFERKIT"];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)image }];
	NSError *error = nil;
	NFKVisionRectangleBackend *codes = [NFKVisionRectangleBackend backendWithKind:NFKVisionRectangleKindBarcode];
	NFKDetection *code = [[codes runInferenceForRequest:request error:&error] detections].firstObject;
	CGImageRelease(image);

	NSString *payload = code.label;
	XCTAssertEqualObjects(payload, @"INFERKIT", @"%@", error);
	NFKQuadrilateral *corners = code.quadrilateral;
	XCTAssertNotNil(corners);
	CGPoint topLeft = corners.topLeft;
	XCTAssertLessThan(topLeft.y, corners.bottomLeft.y, @"normalized, origin top left, like the box");
}

// Docs/examples.md: Apple's frame processors (VideoToolbox)
- (void)testExampleUpscalingAFrameWithVideoToolbox
{
	NFKVideoToolboxBackend *backend = [NFKVideoToolboxBackend backendWithTask:NFKVideoToolboxTaskSuperResolution];
	if (!backend.isReady) {
		// The processors need Apple silicon and a recent OS, which isReady answers before a run.
		return;
	}
	NSError *error = nil;
	if (![backend prepareWithError:&error]) {
		// Upscaling runs a model the system downloads once; prepare starts it and says so.
		XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceNotReady);
		return;
	}
	XCTAssertGreaterThan(backend.scaleFactor + 1, (NSInteger)0, @"0 takes the machine's smallest factor");
}

// Docs/examples.md: Apple's frame processors (VideoToolbox) — blur and denoise
- (void)testExampleBlurringAndDenoisingWithVideoToolbox
{
	NFKVideoToolboxBackend *blur = [NFKVideoToolboxBackend backendWithTask:NFKVideoToolboxTaskMotionBlur];
	blur.motionBlurStrength = 70;                    // 1 to 100, 50 by default
	XCTAssertEqual(blur.motionBlurStrength, (NSInteger)70);

	// Three frames blur the middle one; two blur the second. The filter denoises the last frame from
	// the frames before it.
	NFKVideoToolboxBackend *denoiser = [NFKVideoToolboxBackend backendWithTask:NFKVideoToolboxTaskTemporalNoiseFilter];
	XCTAssertTrue([denoiser.supportedParameterKeys containsObject:NFKVideoToolboxParameterNoiseFilterStrength]);
}

// Docs/examples.md: Transcribing with Apple's recognizer
- (void)testExampleTranscribingWithApplesRecognizer
{
	NFKSpeechRecognitionBackend *backend = [NFKSpeechRecognitionBackend backend];
	backend.requiresOnDeviceRecognition = YES;   // the audio never leaves the machine

	if (!NFKSpeechRecognitionBackend.isAuthorized) {
		// An app asks once, and the system remembers. Until then the backend says it is not ready.
		XCTAssertFalse(backend.isReady);
		return;
	}
	NFKAudioAsset *asset = [NFKAudioAsset audioAssetWithFileURL:[NSURL fileURLWithPath:@"/tmp/interview.wav"]];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: asset }];
	NFKInferenceJob *job = NFKInferenceSubmit(backend, request, NULL);
	XCTAssertNotNil(job, @"the words arrive under NFKOutputText and each one under NFKOutputSegments");
}

// Docs/examples.md: Apple's own engines — following a region across frames
- (void)testExampleFollowingARegionAcrossFrames
{
	// The tracker is the one backend in the toolkit that holds state: the region is named once and
	// each run advances it by a frame.
	NFKVisionTrackingBackend *tracker = [NFKVisionTrackingBackend backend];
	XCTAssertFalse(tracker.isTracking);
	[tracker startTrackingBoundingBox:CGRectMake(0.4, 0.4, 0.2, 0.2)];
	XCTAssertTrue(tracker.isTracking);

	CGImageRef frame = [self exampleSquareImage];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)frame }];
	NSError *error = nil;
	NFKInferenceResult *result = [tracker runInferenceForRequest:request error:&error];
	CGImageRelease(frame);

	NFKDetection *now = result.detections.firstObject;
	XCTAssertEqualObjects(now.label, @"tracked", @"%@", error);
	XCTAssertTrue(CGRectContainsRect(CGRectMake(0, 0, 1, 1), now.boundingBox),
				  @"normalized, origin top left, like every other box");
	[tracker reset];
	XCTAssertFalse(tracker.isTracking);
}

// Docs/examples.md: Apple's own engines — the readings Vision puts a name to
- (void)testExampleMeasuringAnImage
{
	CGImageRef image = [self exampleSquareImage];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)image }];
	NSError *error = nil;
	NFKVisionMeasurementBackend *backend =
		[NFKVisionMeasurementBackend backendWithKind:NFKVisionMeasurementKindAesthetics];
	NFKInferenceResult *result = [backend runInferenceForRequest:request error:&error];
	CGImageRelease(image);

	// A named number belongs under NFKOutputStructured, which is where every reading arrives.
	NSDictionary *reading = result.structured;
	XCTAssertNotNil(reading[@"overallScore"], @"%@", error);
	XCTAssertNotNil(reading[@"isUtility"], @"a flat plate is a utility shot, which the flag reports");
}

// Docs/examples.md: Apple's own engines — a Core ML model through Vision
- (void)testExampleRunningACoreMLModelThroughVision
{
	// The factory loads the compiled model before it returns, so a path with no model behind it is
	// refused at construction with an error that says why.
	NSURL *url = [NSURL fileURLWithPath:@"/models/classifier.mlmodelc"];
	NSError *error = nil;
	NFKVisionCoreMLBackend *backend = [NFKVisionCoreMLBackend backendWithCompiledModelURL:url error:&error];
	XCTAssertNil(backend);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceNotReady);
}

// Docs/examples.md: Apple's own engines — speaking text
- (void)testExampleSpeakingText
{
	NFKSpeechSynthesisBackend *voice = [NFKSpeechSynthesisBackend backend];
	voice.language = @"en-US";
	NSError *error = nil;
	NFKInferenceResult *spoken =
		[voice runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"The plate is ready." }]
								error:&error];
	NFKAudioAsset *audio = [spoken outputForKey:NFKOutputAudio];
	XCTAssertNotNil(audio, @"%@", error);
	XCTAssertTrue([NSFileManager.defaultManager fileExistsAtPath:audio.fileURL.path]);
}

// Docs/examples.md: Apple's own engines — classifying a sound
- (void)testExampleClassifyingASound
{
	// The clip is spoken here so the example carries its own audio.
	NFKInferenceResult *spoken =
		[[NFKSpeechSynthesisBackend backend]
		 runInferenceForRequest:[NFKInferenceRequest requestWithInputs:
								 @{ NFKInputPrompt: @"The quick brown fox jumps over the lazy dog." }]
						  error:NULL];
	NFKAudioAsset *asset = [spoken outputForKey:NFKOutputAudio];
	XCTAssertNotNil(asset);

	NFKSoundClassificationBackend *classifier = [NFKSoundClassificationBackend backend];
	// The floor is 0.3 by default, which a short clip of one sound does not always clear.
	classifier.minimumConfidence = 0.05;
	NSError *error = nil;
	NFKInferenceResult *heard =
		[classifier runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: asset }]
									 error:&error];
	if (heard != nil && heard.segments.count == 0 && NFKHardwareProfile.currentProfile.isVirtualMachine) {
		XCTSkip("the classifier heard nothing in this virtual machine");
	}
	XCTAssertGreaterThan(heard.segments.count, (NSUInteger)0, @"%@", error);
	XCTAssertNotNil(heard.classifications.firstObject.label, @"the clip's best guess");
}

// Docs/examples.md: Apple's own engines — word and sentence vectors
- (void)testExampleEmbeddingTextWithNaturalLanguage
{
	NSError *error = nil;
	NFKInferenceResult *result =
		[[NFKTextEmbeddingBackend backend]
		 runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a lighthouse at dawn" }]
						  error:&error];
	XCTAssertGreaterThan(result.embedding.count, (NSUInteger)0, @"%@", error);
}

#pragma mark Model catalog (Docs/examples.md: Model catalog)

- (void)testExampleAddingAManifestAndListingModels
{
	NSString *json = @"{ \"schemaVersion\": 1, \"kind\": \"inferkit.model-catalog\", \"models\": [ {"
		"\"id\": \"example.upscaler\", \"displayName\": \"Example Upscaler\", \"family\": \"example\","
		"\"engine\": \"plugin\", \"providerClass\": \"ExampleUpscalerProvider\", \"tasks\": [\"upscaling\"],"
		"\"inputs\": [{ \"key\": \"image\", \"required\": true }], \"outputs\": [{ \"key\": \"image\", \"required\": true }],"
		"\"options\": [{ \"key\": \"strength\", \"kind\": \"number\", \"default\": 0.5, \"minimum\": 0, \"maximum\": 1 }],"
		"\"variants\": [{ \"id\": \"x4\", \"displayName\": \"×4\", \"isDefault\": true, \"downloadBytes\": 67040989 }] } ] }";
	NSData *manifest = [json dataUsingEncoding:NSUTF8StringEncoding];
	NSError *error = nil;
	XCTAssertTrue([NFKModelCatalog.sharedCatalog addDescriptorsFromManifestData:manifest error:&error], @"%@", error);

	NSMutableArray<NSString *> *listed = [NSMutableArray array];
	for (NFKModelDescriptor *model in [NFKModelCatalog.sharedCatalog descriptorsForTask:NFKModelTaskUpscaling]) {
		if (model.isStandIn) {
			continue;                                              // a reference or test stand-in
		}
		NFKModelVariant *variant = model.defaultVariant;
		NSNumber *downloadBytes = variant.downloadByteCount;
		NFKModelLicense *license = [model licenseForVariant:variant];   // the variant's own, else the model's
		for (NFKModelFile *file in variant.source.files) {
			NSString *repository = file.repository ?: variant.source.repository;  // a file can name another repository
		}
		for (NFKModelOption *option in model.options) {
			// option.kind picks the control; option.minimum, maximum, and defaultValue configure it
		}
		[listed addObject:model.identifier];
	}
	XCTAssertTrue([listed containsObject:@"example.upscaler"]);

	NFKModelDescriptor *upscaler = [NFKModelCatalog.sharedCatalog descriptorWithIdentifier:@"example.upscaler"];
	XCTAssertEqualObjects(upscaler.defaultVariant.downloadByteCount, @67040989);
	XCTAssertEqualObjects(upscaler.options.firstObject.kind, NFKModelOptionKindNumber);
	XCTAssertEqualObjects(upscaler.inputModalities, (@[ NFKModelValueTypeImage ]));
}

- (void)testExampleRankingATasksModelsByPublishedScores
{
	NSString *json = @"{ \"schemaVersion\": 2, \"kind\": \"inferkit.model-catalog\", \"models\": ["
		"{ \"id\": \"example.asr-large\", \"family\": \"example\", \"engine\": \"plugin\", \"tasks\": [\"transcription\"],"
		"\"qualityScores\": [{ \"task\": \"transcription\", \"benchmark\": \"open-asr-leaderboard\", \"snapshot\": \"example\","
		"\"metric\": \"WER\", \"value\": 6.5, \"higherIsBetter\": false, \"source\": \"https://example.com/asr\" }] },"
		"{ \"id\": \"example.asr-small\", \"family\": \"example\", \"engine\": \"plugin\", \"tasks\": [\"transcription\"],"
		"\"qualityScores\": [{ \"task\": \"transcription\", \"benchmark\": \"open-asr-leaderboard\", \"snapshot\": \"example\","
		"\"metric\": \"WER\", \"value\": 9.1, \"higherIsBetter\": false, \"source\": \"https://example.com/asr\" }] } ] }";
	NFKModelCatalog *catalog = [[NFKModelCatalog alloc] init];
	NSError *error = nil;
	XCTAssertTrue([catalog addDescriptorsFromManifestData:[json dataUsingEncoding:NSUTF8StringEncoding] error:&error],
				  @"%@", error);

	NSMutableArray<NSString *> *lines = [NSMutableArray array];
	for (NFKModelQualityRanking *ranking in [catalog qualityRankingsForTask:NFKModelTaskTranscription]) {
		NFKModelQualityScore *score = ranking.score;               // the Open ASR Leaderboard's average WER
		NSString *line = [NSString stringWithFormat:@"#%ld of %ld: %@ %.2f %@", (long)ranking.rank,
						  (long)ranking.rankedCount, ranking.modelIdentifier, score.value, score.metric];
		NSURL *source = score.sourceURL;                           // where the score is published
		XCTAssertNotNil(source);
		[lines addObject:line];
	}
	XCTAssertEqualObjects(lines, (@[ @"#1 of 2: example.asr-large 6.50 WER", @"#2 of 2: example.asr-small 9.10 WER" ]));
	NFKModelQualityRanking *small = [catalog qualityRankingForModelIdentifier:@"example.asr-small"
																		 task:NFKModelTaskTranscription];
	XCTAssertEqual(small.rank, 2);
}

- (void)testExampleListingTheModelsThatRunOnALiveSource
{
	NSString *json = @"{ \"schemaVersion\": 2, \"kind\": \"inferkit.model-catalog\", \"models\": ["
		"{ \"id\": \"example.matter\", \"family\": \"example\", \"engine\": \"plugin\", \"tasks\": [\"matting\"],"
		"\"inputs\": [{ \"key\": \"image\", \"required\": true }], \"outputs\": [{ \"key\": \"mask\" }],"
		"\"live\": { \"unit\": \"videoFrame\", \"inputs\": [\"image\"], \"outputs\": [\"mask\"],"
		"\"timings\": [{ \"chip\": \"Apple M3 Max\", \"width\": 1920, \"height\": 1080, \"milliseconds\": 12.5,"
		"\"measured\": \"2026-11-06\" }] } } ] }";
	NFKModelCatalog *catalog = [[NFKModelCatalog alloc] init];
	NSError *error = nil;
	XCTAssertTrue([catalog addDescriptorsFromManifestData:[json dataUsingEncoding:NSUTF8StringEncoding] error:&error],
				  @"%@", error);

	NSMutableArray<NSString *> *offered = [NSMutableArray array];
	for (NFKModelDescriptor *model in [catalog liveDescriptorsForUnit:NFKModelLiveUnitVideoFrame]) {
		NFKModelLiveProfile *live = model.liveProfile;             // image in, mask out, one frame at a time
		NSNumber *keepsUp = [live keepsUpWithRate:60 variant:nil width:1920 height:1080 chip:@"Apple M3 Max"];
		if (keepsUp.boolValue) {                                   // nil when no timing answers
			[offered addObject:model.identifier];
		}
	}
	XCTAssertEqualObjects(offered, @[ @"example.matter" ]);
}

- (void)testExampleAPackageListsItsDescriptors
{
	[NFKModelCatalog registerProviderClassName:@"ExampleModelDescriptors"];
	NFKModelDescriptor *upscaler = [NFKModelCatalog.sharedCatalog descriptorWithIdentifier:@"example.upscaler"];
	XCTAssertEqualObjects(upscaler.providerClassName, @"ExampleUpscalerProvider");
}

- (void)testExampleDescribingAnAppsOwnBackend
{
	id<NFKInferenceBackend> captioner = [[ExampleCaptioner alloc] init];
	NFKModelDescriptor *described = [NFKModelDescriptor descriptorWithIdentifier:@"app.captioner"
															  derivedFromBackend:captioner];
	[NFKModelCatalog.sharedCatalog addDescriptor:described];
	NSString *promptType = NFKModelValueTypeForKey(NFKInputPrompt);
	XCTAssertEqualObjects(promptType, NFKModelValueTypeText);
	XCTAssertEqualObjects(described.inputModalities, (@[ NFKModelValueTypeImage, NFKModelValueTypeText ]));
	XCTAssertEqualObjects(described.options.firstObject.kind, NFKModelOptionKindInteger);
	XCTAssertEqualObjects(described.outputs.firstObject.valueType, NFKModelValueTypeText);
}

// Docs/examples.md: Model catalog, the example.chat manifest.
- (void)addExampleChatToTheSharedCatalog
{
	NSString *json = @"{ \"schemaVersion\": 1, \"kind\": \"inferkit.model-catalog\", \"models\": [ {"
		"\"id\": \"example.chat\", \"family\": \"example\", \"engine\": \"example-engine\", \"tasks\": [\"text-generation\"],"
		"\"options\": ["
		"{ \"key\": \"quantizationBits\", \"kind\": \"choice\", \"stage\": \"load\", \"default\": 0,"
		"  \"choices\": [{ \"value\": 0, \"title\": \"None\" }, { \"value\": 8, \"title\": \"8-bit\" }, { \"value\": 4, \"title\": \"4-bit\" }] },"
		"{ \"key\": \"contextLength\", \"kind\": \"integer\", \"stage\": \"load\", \"default\": 8192,"
		"  \"minimum\": 512, \"maximum\": 32768, \"step\": 512 },"
		"{ \"key\": \"temperature\", \"kind\": \"number\", \"default\": 0.7, \"minimum\": 0, \"maximum\": 2 } ],"
		"\"memoryModel\": { \"quantizationBits\": \"quantizationBits\", \"contextLength\": \"contextLength\" },"
		"\"variants\": [{ \"id\": \"1b\", \"isDefault\": true, \"precision\": \"bfloat16\", \"parameterCount\": 1000000000,"
		"  \"memoryFacts\": { \"stages\": [{ \"id\": \"decoder\", \"bytesByPrecision\": { \"checkpoint\": 2000000000 },"
		"    \"quantizableElements\": 900000000 }], \"keyValueBytesPerToken\": 114688, \"maximumContextLength\": 32768,"
		"    \"basis\": \"measured\" } }] } ] }";
	NSError *error = nil;
	XCTAssertTrue([NFKModelCatalog.sharedCatalog addDescriptorsFromManifestData:[json dataUsingEncoding:NSUTF8StringEncoding]
																		  error:&error], @"%@", error);
}

- (void)testExampleEstimatingMemoryAndReadingConstraints
{
	[self addExampleChatToTheSharedCatalog];
	NFKModelDescriptor *chat = [NFKModelCatalog.sharedCatalog descriptorWithIdentifier:@"example.chat"];
	NSError *error = nil;
	NFKModelMemoryEstimate *estimate = [chat estimatedMemoryForOptions:@{ NFKModelLoadOptionQuantizationBits: @4 }
														  memoryBudget:[NFKModelMemoryBudget currentBudget]
																 error:&error];
	XCTAssertNotNil(estimate, @"%@", error);
	// 2e9 − 9e8 × 2 + 9e8 × (4/8 + 4/64) of weights, and 114,688 × 8192 bytes of cache at 16 bits.
	XCTAssertEqual(estimate.peakByteCount, 706250000 + 939524096);

	NFKModelMemoryConstraints *constraints = [chat constraintsForHardwareProfile:NFKHardwareProfile.currentProfile];
	NFKModelOptionConstraint *bits = [constraints constraintForOptionKey:NFKModelLoadOptionQuantizationBits];
	XCTAssertEqual(bits.choices.count, 3u);
	XCTAssertEqualObjects(constraints.budget, [NFKModelMemoryBudget currentBudget]);
}

- (void)testExampleBuildingABackendWithOptions
{
	[self addExampleChatToTheSharedCatalog];
	ExampleChatBuilder *builder = [[ExampleChatBuilder alloc] init];
	[NFKModelCatalog registerBackendBuilder:builder forEngine:@"example-engine"];
	[self addTeardownBlock:^{
		[NFKModelCatalog registerBackendBuilder:nil forEngine:@"example-engine"];
	}];

	NSError *error = nil;
	NSDictionary *options = @{ NFKModelLoadOptionQuantizationBits: @"4", NFKParameterTemperature: @0.2 };
	id<NFKInferenceBackend> backend = [NFKModelCatalog.sharedCatalog backendForModelIdentifier:@"example.chat"
																					   options:options error:&error];
	XCTAssertNotNil(backend, @"%@", error);
	XCTAssertEqualObjects(builder.lastRequest.argumentOptions[NFKModelLoadOptionQuantizationBits], @4);
	XCTAssertEqualObjects(((NFKDefaultedBackend *)backend).requestDefaults[NFKParameterTemperature], @0.2);
	NSDictionary *loaded = NFKInferenceLoadOptionValues(backend);
	XCTAssertEqualObjects(loaded[NFKModelLoadOptionContextLength], @8192);
}

- (void)testExamplePinningTheBudgetACatalogBuildsAgainst
{
	NFKModelCatalog *catalog = [[NFKModelCatalog alloc] init];
	catalog.memoryBudget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:(NSInteger)48 << 30];  // a known host
	NSInteger reserveBytes = catalog.memoryBudget.reserveByteCount;  // 4 GiB from a budget of 8 GiB, half below it
	catalog.memoryBudget = nil;                                      // this machine's budget again

	XCTAssertEqual(reserveBytes, (NSInteger)4 << 30);
	XCTAssertEqualObjects(catalog.memoryBudget, [NFKModelMemoryBudget currentBudget]);
	NFKModelMemoryBudget *phone = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:(NSInteger)6 << 30];
	XCTAssertEqual(phone.reserveByteCount, phone.byteCount - phone.byteCount / 2);
}

// Docs/examples.md: Model catalog — Resolving a Hugging Face repository. A shipped variant's repository
// resolves with no network request, so the example runs offline.
- (void)testExampleResolvingAHuggingFaceRepository
{
	NSString *json = @"{ \"schemaVersion\": 2, \"kind\": \"inferkit.model-catalog\", \"models\": [ {"
		"\"id\": \"example.chat-1b\", \"family\": \"example\", \"engine\": \"example-engine\","
		"\"modelTypes\": [\"example\"], \"variants\": [{ \"id\": \"1b\", \"isDefault\": true,"
		"\"residentBytes\": 2000000000, \"source\": { \"kind\": \"huggingface\", \"repository\": \"example/chat-1b\","
		"\"layout\": \"directory\" } }] } ] }";
	NFKModelCatalog *catalog = [[NFKModelCatalog alloc] init];
	NSError *error = nil;
	XCTAssertTrue([catalog addDescriptorsFromManifestData:[json dataUsingEncoding:NSUTF8StringEncoding] error:&error],
				  @"%@", error);

	NFKModelResolver *resolver = [[NFKModelResolver alloc] initWithCatalog:catalog hub:nil];
	resolver.allowsUnverifiedRoutes = YES;                         // a shipped loader may read another repository
	NFKModelResolution *resolution = [resolver resolutionForRepository:@"example/chat-1b" revision:nil error:&error];
	NSString *verification = resolution.verification;              // measured, configCompatible, or external
	NSString *command = resolution.action.command;                 // a conversion: runs from Tools/inferkit-convert
	NFKModelResolutionAction *action = resolution.action;          // a local server: use it, or pull first
	NSDictionary *saved = resolution.descriptor.dictionaryRepresentation;   // restores with no network request
	NFKModelDescriptor *restored = [NFKModelDescriptor descriptorWithDictionary:saved error:&error];

	XCTAssertEqual(resolution.route, NFKModelRouteCatalog, @"%@", error);
	XCTAssertEqualObjects(verification, NFKModelVerificationMeasured);
	XCTAssertNotEqual(resolution.route, NFKModelRouteConversion);
	XCTAssertNil(command, @"a shipped variant needs no conversion");
	XCTAssertNil(action, @"a shipped variant needs no step on a server");
	XCTAssertEqualObjects(restored.identifier, @"example.chat-1b");
	XCTAssertEqualObjects(restored.modelTypes, @[ @"example" ]);
	XCTAssertEqual(resolution.memoryEstimate.residentByteCount, 2000000000);
}

// Docs/examples.md: Model catalog — Resolving a Hugging Face repository, the sanity check.
- (void)testExampleCheckingAResolvedModel
{
	NFKPassthroughBackend *backend = [NFKPassthroughBackend backend];
	backend.outputMap = @{ NFKOutputText: NFKInputPrompt };          // stands in for a resolved model's backend
	NSError *error = nil;
	NFKModelSanityResult *sanity = [NFKModelSanityCheck checkBackend:backend error:&error];   // blocks: off the main thread
	NFKModelSanityFinding findings = sanity.findings;                // empty, garbled, or repetitive

	XCTAssertTrue(sanity.isPassed, @"%@ %@", sanity, error);
	XCTAssertEqual(findings, NFKModelSanityFindingNone);
	XCTAssertEqualObjects(sanity.output, NFKModelSanityCheck.defaultPrompt);
}

#if TARGET_OS_OSX
// Docs/examples.md: Model catalog — Plugins. The folder holds one executable plugin whose program never
// runs: listing reads its manifest, and the backend starts nothing until it prepares or runs.
- (NSURL *)examplePluginsFolder
{
	NSURL *folder = [[NSURL fileURLWithPath:NSTemporaryDirectory()] URLByAppendingPathComponent:
					 [NSString stringWithFormat:@"example-plugins-%@", NSUUID.UUID.UUIDString] isDirectory:YES];
	NSURL *contents = [folder URLByAppendingPathComponent:@"Echo.inferkitplugin/Contents" isDirectory:YES];
	NSFileManager *files = NSFileManager.defaultManager;
	XCTAssertTrue([files createDirectoryAtURL:[contents URLByAppendingPathComponent:@"MacOS"] withIntermediateDirectories:YES
								   attributes:@{ NSFilePosixPermissions: @0755 } error:NULL]);
	XCTAssertTrue([files createDirectoryAtURL:[contents URLByAppendingPathComponent:@"Resources"] withIntermediateDirectories:YES
								   attributes:@{ NSFilePosixPermissions: @0755 } error:NULL]);
	NSDictionary *info = @{ @"CFBundleIdentifier": @"com.example.echo", @"CFBundleShortVersionString": @"1.0.0",
							@"CFBundleExecutable": @"Echo", @"CFBundlePackageType": @"BNDL" };
	XCTAssertTrue([info writeToURL:[contents URLByAppendingPathComponent:@"Info.plist"] error:NULL]);
	NSString *manifest = @"{ \"schemaVersion\": 1, \"kind\": \"inferkit.plugin\", \"id\": \"com.example.echo\","
		"\"version\": \"1.0.0\", \"displayName\": \"Example Echo\", \"compatibility\": { \"inferkitAPI\": \"1.0\" },"
		"\"entry\": { \"kind\": \"executable\", \"executable\": \"Echo\" },"
		"\"options\": [{ \"key\": \"greeting\", \"kind\": \"text\", \"default\": \"hello\" }],"
		"\"models\": [{ \"id\": \"echo\", \"family\": \"example-echo\", \"inputs\": [{ \"key\": \"prompt\", \"required\": true }],"
		"\"outputs\": [{ \"key\": \"text\", \"required\": true }] }] }";
	XCTAssertTrue([manifest writeToURL:[contents URLByAppendingPathComponent:@"Resources/inferkit-plugin.json"] atomically:YES
							  encoding:NSUTF8StringEncoding error:NULL]);
	NSURL *program = [contents URLByAppendingPathComponent:@"MacOS/Echo"];
	XCTAssertTrue([@"#!/bin/sh\nexit 0\n" writeToURL:program atomically:YES encoding:NSUTF8StringEncoding error:NULL]);
	XCTAssertTrue([files setAttributes:@{ NSFilePosixPermissions: @0755 } ofItemAtPath:program.path error:NULL]);
	[self addTeardownBlock:^{
		[NFKPluginRegistry.sharedRegistry removePluginWithIdentifier:@"com.example.echo"];
		[NSFileManager.defaultManager removeItemAtURL:folder error:NULL];
	}];
	return folder;
}

- (void)testExampleListingPluginsAndBuildingAPluginModel
{
	NSURL *pluginsFolder = [self examplePluginsFolder];

	NFKPluginRegistry *plugins = NFKPluginRegistry.sharedRegistry;
	NSArray<NSError *> *errors = nil;
	NSArray<NFKPluginManifest *> *added = [plugins addPluginsInDirectoryURL:pluginsFolder errors:&errors];
	for (NFKPluginManifest *manifest in added) {
		NSString *name = manifest.displayName;                     // manifest.version, manifest.entryKind
	}
	NSError *error = nil;
	id<NFKInferenceBackend> echo =
		[NFKModelCatalog.sharedCatalog backendForModelIdentifier:@"com.example.echo/echo" options:nil error:&error];
	NFKModelDescriptor *listed = [NFKModelCatalog.sharedCatalog descriptorWithIdentifier:@"com.example.echo/echo"];
	NSString *version = listed.extensions[@"plugin"][@"version"];

	if (![plugins setOptionValues:@{ @"greeting": @"hi" } forPluginIdentifier:@"com.example.echo" error:&error]) {
		// NFKModelCatalogErrorInvalidOptions: the problems are under NFKModelOptionProblemsKey
	}
	XCTestExpectation *reloaded = [self expectationWithDescription:@"reloaded"];
	[plugins reloadPluginWithIdentifier:@"com.example.echo" completionHandler:^(NSError *reloadError) {
		// nil once the new version runs, or at once when no process runs
		XCTAssertNil(reloadError);
		[reloaded fulfill];
	}];
	[self waitForExpectations:@[ reloaded ] timeout:10];

	XCTAssertEqualObjects([plugins optionValuesForPluginIdentifier:@"com.example.echo"], @{ @"greeting": @"hi" });
	XCTAssertEqual(errors.count, 0u, @"%@", errors);
	XCTAssertEqualObjects([added valueForKey:@"identifier"], @[ @"com.example.echo" ]);
	XCTAssertEqualObjects(version, @"1.0.0");
	XCTAssertEqualObjects(listed.registryName, @"echo");
	XCTAssertEqualObjects(echo.backendIdentifier, @"plugin:com.example.echo/echo", @"%@", error);
	XCTAssertTrue([echo.supportedInputKeys containsObject:NFKInputPrompt]);
	XCTAssertEqual(((NFKPluginBackend *)echo).process.state, NFKPluginProcessStateNotRunning);
}
#endif

// A QR code carrying the payload, for the examples that read one.
- (CGImageRef)exampleQRCodeImageWithPayload:(NSString *)payload CF_RETURNS_RETAINED
{
	CIFilter *generator = [CIFilter filterWithName:@"CIQRCodeGenerator"];
	[generator setValue:[payload dataUsingEncoding:NSUTF8StringEncoding] forKey:@"inputMessage"];
	CIImage *code = [generator.outputImage imageByApplyingTransform:CGAffineTransformMakeScale(8.0, 8.0)];
	return [[CIContext contextWithOptions:nil] createCGImage:code fromRect:code.extent];
}

// A plain plate, for the examples that only need an image to hand an engine.
- (CGImageRef)exampleSquareImage CF_RETURNS_RETAINED
{
	CGColorSpaceRef space = CGColorSpaceCreateDeviceRGB();
	CGContextRef context = CGBitmapContextCreate(NULL, 240, 240, 8, 0, space,
												 kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little);
	CGColorSpaceRelease(space);
	CGContextSetRGBFillColor(context, 0.9, 0.9, 0.9, 1.0);
	CGContextFillRect(context, CGRectMake(0, 0, 240, 240));
	CGContextSetRGBFillColor(context, 0.1, 0.2, 0.6, 1.0);
	CGContextFillRect(context, CGRectMake(96, 96, 48, 48));
	CGImageRef image = CGBitmapContextCreateImage(context);
	CGContextRelease(context);
	return image;
}

@end
