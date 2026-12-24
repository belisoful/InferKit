//
//  NFKBlackForestLabsBackendTests.m
//  InferKitTests
//
//  Black Forest Labs' FLUX API through stubbed transports: each family's submit fields, the polls
//  of the polling_url, the sample fetched without the key, and the moderated and failed endings.
//

#import <XCTest/XCTest.h>
#import <InferKit/NFKBlackForestLabsBackend.h>
#import <InferKit/NFKRemoteProvider.h>
#import <InferKit/NFKImageCoding.h>
#import <InferKit/NFKInferenceRequest.h>
#import <InferKit/NFKInferenceResult.h>
#import <InferKit/NFKInferenceKeys.h>
#import <InferKit/NFKVideoAsset.h>
#import <InferKit/NFKErrors.h>
#import <InferKit/NFKRemoteTransport.h>

@interface NFKStubBlackForestLabsBackend : NFKBlackForestLabsBackend
@property (nonatomic, strong) NSMutableArray<NSURLRequest *> *jsonRequests;
@property (nonatomic, strong) NSMutableArray<NSDictionary *> *stagedJSON;
@property (nonatomic, strong) NSMutableArray<NSURLRequest *> *fetches;
@property (nonatomic, copy) NSData *stagedSample;
@property (nonatomic, assign) NSInteger stagedFetchStatus;
@end

@implementation NFKStubBlackForestLabsBackend
- (NSDictionary *)sendJSONRequest:(NSURLRequest *)request error:(NSError **)outError
{
	if (self.jsonRequests == nil) {
		self.jsonRequests = [NSMutableArray array];
	}
	[self.jsonRequests addObject:request];
	NSDictionary *next = self.stagedJSON.firstObject;
	if (self.stagedJSON.count > 0) {
		[self.stagedJSON removeObjectAtIndex:0];
	}
	return next;
}
- (NSData *)sendRequest:(NSURLRequest *)request response:(NSHTTPURLResponse **)outResponse error:(NSError **)outError
{
	if (self.fetches == nil) {
		self.fetches = [NSMutableArray array];
	}
	[self.fetches addObject:request];
	if (outResponse != NULL) {
		*outResponse = [[NSHTTPURLResponse alloc] initWithURL:request.URL statusCode:self.stagedFetchStatus ?: 200 HTTPVersion:@"HTTP/1.1" headerFields:nil];
	}
	return self.stagedSample;
}
- (NSDictionary *)submitBody
{
	return [NSJSONSerialization JSONObjectWithData:self.jsonRequests.firstObject.HTTPBody options:0 error:NULL];
}
@end

@interface NFKBlackForestLabsBackendTests : XCTestCase
@property (nonatomic, strong) NFKStubBlackForestLabsBackend *backend;
@property (nonatomic, strong) NSURL *directory;
@property (nonatomic, assign) CGImageRef square;
@property (nonatomic, copy) NSData *squarePNG;
@end

@implementation NFKBlackForestLabsBackendTests

- (void)setUp
{
	[super setUp];
	self.directory = [[NSURL fileURLWithPath:NSTemporaryDirectory()] URLByAppendingPathComponent:NSUUID.UUID.UUIDString isDirectory:YES];
	CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
	CGContextRef context = CGBitmapContextCreate(NULL, 4, 4, 8, 16, colorSpace, kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst);
	CGColorSpaceRelease(colorSpace);
	self.square = CGBitmapContextCreateImage(context);
	CGContextRelease(context);
	self.squarePNG = [NFKImageCoding PNGDataForImage:(__bridge id)self.square];
	self.backend = [self stubForModel:@"flux-3.1-image"];
}

- (void)tearDown
{
	CGImageRelease(self.square);
	[NSFileManager.defaultManager removeItemAtURL:self.directory error:NULL];
	[super tearDown];
}

- (NFKStubBlackForestLabsBackend *)stubForModel:(NSString *)model
{
	NFKBlackForestLabsBackend *made = [NFKBlackForestLabsBackend backendForProvider:NFKRemoteProvider.blackForestLabs apiKey:@"k" modelName:model];
	NFKStubBlackForestLabsBackend *stub = [[NFKStubBlackForestLabsBackend alloc] init];
	stub.submitURL = made.submitURL;
	stub.apiKey = made.apiKey;
	stub.modelName = made.modelName;
	stub.pollInterval = 0;
	stub.outputDirectoryURL = self.directory;
	stub.stagedSample = self.squarePNG;
	stub.stagedJSON = [@[
		@{ @"id": @"job1", @"polling_url": @"https://api.us1.bfl.ai/v1/get_result?id=job1", @"cost": @4 },
		@{ @"id": @"job1", @"status": @"Pending", @"progress": @0.5 },
		@{ @"id": @"job1", @"status": @"Ready", @"result": @{ @"sample": @"https://delivery-us1.bfl.ai/results/job1/sample.png?se=1" } },
	] mutableCopy];
	return stub;
}

- (NSString *)base64Square
{
	return [self.squarePNG base64EncodedStringWithOptions:0];
}

- (void)testThePresetAndTheFactory
{
	NFKRemoteProvider *bfl = NFKRemoteProvider.blackForestLabs;
	XCTAssertEqualObjects(bfl.identifier, @"bfl");
	XCTAssertEqual(bfl.apiStyle, NFKRemoteAPIStyleBlackForestLabs);
	XCTAssertTrue(bfl.requiresAPIKey);
	XCTAssertEqualObjects([bfl endpointURLForModelName:@"flux-2-pro"].absoluteString, @"https://api.bfl.ai/v1/flux-2-pro");
	id<NFKInferenceBackend> backend = [NFKRemoteProvider backendForProvider:bfl apiKey:@"k" modelName:@"flux-2-pro"];
	XCTAssertTrue([(id)backend isKindOfClass:NFKBlackForestLabsBackend.class]);
	XCTAssertTrue(backend.isReady);
	XCTAssertFalse([NFKBlackForestLabsBackend backendForProvider:bfl apiKey:@"k" modelName:nil].isReady, @"the model is the path");
	XCTAssertNil([NFKBlackForestLabsBackend backendForProvider:NFKRemoteProvider.openAI apiKey:@"k" modelName:@"flux-2-pro"]);
	NFKRemoteProvider *europe = [bfl providerWithBaseURL:[NSURL URLWithString:@"https://api.eu.bfl.ai/v1"]];
	XCTAssertEqualObjects([NFKBlackForestLabsBackend backendForProvider:europe apiKey:@"k" modelName:@"flux-2-pro"].submitURL.host,
						  @"api.eu.bfl.ai");
}

- (void)testAnImageJobPostsToTheModelPathPollsThePollingURLAndFetchesTheSampleWithoutTheKey
{
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a red door",
																			NFKInputImage: (__bridge id)self.square,
																			NFKInputMask: (__bridge id)self.square }
															   parameters:@{ NFKParameterAspectRatio: @"16:9", NFKParameterSeed: @7,
																			 @"mode": @"quality" }
														   outputModality:NFKModalityImage];
	NSError *error = nil;
	NFKInferenceResult *result = [self.backend runInferenceForRequest:request error:&error];
	XCTAssertNotNil(result, @"%@", error);
	NSURLRequest *submit = self.backend.jsonRequests.firstObject;
	XCTAssertEqualObjects(submit.URL.absoluteString, @"https://api.bfl.ai/v1/flux-3.1-image");
	XCTAssertEqualObjects(submit.HTTPMethod, @"POST");
	XCTAssertEqualObjects([submit valueForHTTPHeaderField:@"x-key"], @"k");
	XCTAssertNil([submit valueForHTTPHeaderField:@"Authorization"]);
	NSDictionary *body = [self.backend submitBody];
	XCTAssertEqualObjects(body[@"prompt"], @"a red door");
	XCTAssertEqualObjects(body[@"images"], @[ [self base64Square] ]);
	XCTAssertEqualObjects(body[@"mask"], [self base64Square]);
	XCTAssertEqualObjects(body[@"aspect_ratio"], @"16:9");
	XCTAssertEqualObjects(body[@"seed"], @7);
	XCTAssertEqualObjects(body[@"mode"], @"quality");

	NSURLRequest *poll = self.backend.jsonRequests[1];
	XCTAssertEqualObjects(poll.URL.absoluteString, @"https://api.us1.bfl.ai/v1/get_result?id=job1");
	XCTAssertEqualObjects([poll valueForHTTPHeaderField:@"x-key"], @"k", @"the polling host is the service's own");
	NSURLRequest *fetch = self.backend.fetches.firstObject;
	XCTAssertEqualObjects(fetch.URL.host, @"delivery-us1.bfl.ai");
	XCTAssertNil([fetch valueForHTTPHeaderField:@"x-key"], @"the key never goes with the sample");
	id image = [result outputForKey:NFKOutputImage];
	XCTAssertNotNil(image);
	XCTAssertEqual(CFGetTypeID((__bridge CFTypeRef)image), CVPixelBufferGetTypeID());
}

- (void)testEachFamilyNamesItsImageFields
{
	NSDictionary *inputs = @{ NFKInputImage: (__bridge id)self.square, NFKInputImages: @[ (__bridge id)self.square ] };
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:inputs];
	NSString *square = [self base64Square];

	NFKStubBlackForestLabsBackend *flux2 = [self stubForModel:@"flux-2-pro"];
	[flux2 runInferenceForRequest:request error:NULL];
	XCTAssertEqualObjects([flux2 submitBody][@"input_image"], square);
	XCTAssertEqualObjects([flux2 submitBody][@"input_image_2"], square);
	XCTAssertNil([flux2 submitBody][@"images"]);

	NFKStubBlackForestLabsBackend *erase = [self stubForModel:@"flux-tools/erase-v1"];
	[erase runInferenceForRequest:request error:NULL];
	XCTAssertEqualObjects(erase.jsonRequests.firstObject.URL.absoluteString, @"https://api.bfl.ai/v1/flux-tools/erase-v1");
	XCTAssertEqualObjects([erase submitBody][@"image"], square);

	NFKStubBlackForestLabsBackend *outpaint = [self stubForModel:@"flux-tools/outpainting-v1"];
	[outpaint runInferenceForRequest:request error:NULL];
	XCTAssertEqualObjects([outpaint submitBody][@"input_image"], square);

	NFKStubBlackForestLabsBackend *video = [self stubForModel:@"flux-3.1-video"];
	video.stagedSample = [@"ftypisom fake mp4" dataUsingEncoding:NSUTF8StringEncoding];
	NSError *error = nil;
	NFKInferenceResult *clip = [video runInferenceForRequest:request error:&error];
	XCTAssertNotNil(clip, @"%@", error);
	XCTAssertEqualObjects([video submitBody][@"start_frame"], square);
	XCTAssertEqualObjects([video submitBody][@"references"], (@[ @{ @"type": @"image", @"base64": square } ]));
	NFKVideoAsset *asset = [clip outputForKey:NFKOutputVideo];
	XCTAssertEqualObjects(asset.fileURL.pathExtension, @"mp4");
	XCTAssertEqualObjects([NSData dataWithContentsOfURL:asset.fileURL], video.stagedSample);
}

// The families before FLUX.3 keep their own fields, and a model released later reads the list.
- (void)testTheEarlierModelsKeepTheirImageFieldsAndALaterModelTakesTheList
{
	NSDictionary *inputs = @{ NFKInputImage: (__bridge id)self.square, NFKInputImages: @[ (__bridge id)self.square ] };
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:inputs];
	NSString *square = [self base64Square];
	NSDictionary<NSString *, NSDictionary *> *expected = @{
		@"flux-kontext-pro": @{ @"input_image": square, @"input_image_2": square },
		@"flux-2-klein-4b": @{ @"input_image": square, @"input_image_2": square },
		@"flux-pro-1.1": @{ @"image_prompt": square },
		@"flux-pro-1.1-ultra-finetuned": @{ @"image_prompt": square },
		@"flux-dev": @{ @"image_prompt": square },
		@"flux-pro-1.0-fill": @{ @"image": square },
		@"flux-pro-1.0-expand": @{ @"image": square },
		@"flux-3-image": @{ @"images": @[ square, square ] },
		@"flux-4-image": @{ @"images": @[ square, square ] },
		@"flux-3-video": @{ @"keyframes": @[ square, square ] },
		@"flux-4-video": @{ @"start_frame": square, @"references": @[ @{ @"type": @"image", @"base64": square } ] },
	};
	for (NSString *model in expected) {
		NFKStubBlackForestLabsBackend *backend = [self stubForModel:model];
		[backend runInferenceForRequest:request error:NULL];
		XCTAssertEqualObjects([backend submitBody], expected[model], @"%@", model);
	}
}

- (void)testAVideoGoesByURLOrAsBase64UnderEachToolsName
{
	NFKVideoAsset *hosted = [NFKVideoAsset videoAssetWithFileURL:[NSURL URLWithString:@"https://example.test/clip.mp4"]];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"make it night", NFKInputVideo: hosted }];

	NFKStubBlackForestLabsBackend *edit = [self stubForModel:@"flux-tools/video-edit-v1"];
	[edit runInferenceForRequest:request error:NULL];
	XCTAssertEqualObjects([edit submitBody][@"video"], @"https://example.test/clip.mp4");

	NFKStubBlackForestLabsBackend *upscale = [self stubForModel:@"flux-tools/video-upscale-v1"];
	[upscale runInferenceForRequest:request error:NULL];
	XCTAssertEqualObjects([upscale submitBody][@"input_video"], @"https://example.test/clip.mp4");

	NFKStubBlackForestLabsBackend *references = [self stubForModel:@"flux-3.1-video"];
	[references runInferenceForRequest:request error:NULL];
	XCTAssertEqualObjects([references submitBody][@"references"], (@[ @{ @"type": @"video", @"url": @"https://example.test/clip.mp4" } ]));

	[NSFileManager.defaultManager createDirectoryAtURL:self.directory withIntermediateDirectories:YES attributes:nil error:NULL];
	NSURL *local = [self.directory URLByAppendingPathComponent:@"clip.mp4"];
	NSData *bytes = [@"local clip" dataUsingEncoding:NSUTF8StringEncoding];
	[bytes writeToURL:local atomically:YES];
	NFKStubBlackForestLabsBackend *flux3 = [self stubForModel:@"flux-3-video"];
	[flux3 runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputVideo: [NFKVideoAsset videoAssetWithFileURL:local] }]
							error:NULL];
	XCTAssertEqualObjects([flux3 submitBody][@"start_video"], [bytes base64EncodedStringWithOptions:0]);
}

- (void)testAModeratedJobFailsWithItsReasons
{
	self.backend.stagedJSON = [@[
		@{ @"id": @"job2", @"polling_url": @"https://api.bfl.ai/v1/get_result?id=job2" },
		@{ @"id": @"job2", @"status": @"Content Moderated", @"details": @{ @"Moderation Reasons": @[ @"Derivative Works Filter" ] } },
	] mutableCopy];
	NSError *error = nil;
	XCTAssertNil([self.backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" }] error:&error]);
	XCTAssertTrue([error.localizedDescription containsString:@"Content Moderated"], @"%@", error.localizedDescription);
	XCTAssertTrue([error.localizedDescription containsString:@"Derivative Works Filter"], @"%@", error.localizedDescription);
	XCTAssertEqual(self.backend.fetches.count, 0u);
}

- (void)testAJobWithoutAPollingURLIsReadThroughGetResult
{
	self.backend.stagedJSON = [@[
		@{ @"id": @"job3" },
		@{ @"id": @"job3", @"status": @"Ready", @"result": @{ @"sample": @"https://delivery-eu1.bfl.ai/s.png" } },
	] mutableCopy];
	NSError *error = nil;
	XCTAssertNotNil([self.backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" }] error:&error], @"%@", error);
	XCTAssertEqualObjects(self.backend.jsonRequests[1].URL.absoluteString, @"https://api.bfl.ai/v1/get_result?id=job3");
}

- (void)testEveryDeclaredParameterGoesOutUnderTheServicesName
{
	NSDictionary *parameters = @{ NFKParameterAspectRatio: @"16:9", NFKParameterResolution: @"1080p", NFKParameterWidth: @1920,
								  NFKParameterHeight: @1080, NFKParameterSeed: @7, NFKParameterOutputFormat: @"png",
								  NFKParameterDurationSeconds: @6, NFKParameterSteps: @28, NFKParameterGuidanceScale: @3.5 };
	XCTAssertEqualObjects([NSSet setWithArray:parameters.allKeys], self.backend.supportedParameterKeys);
	NSError *error = nil;
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a red door" } parameters:parameters];
	XCTAssertNotNil([self.backend runInferenceForRequest:request error:&error], @"%@", error);
	NSDictionary *expected = @{ @"prompt": @"a red door", @"aspect_ratio": @"16:9", @"resolution": @"1080p", @"width": @1920, @"height": @1080,
								@"seed": @7, @"output_format": @"png", @"duration": @6, @"steps": @28, @"guidance": @3.5 };
	XCTAssertEqualObjects([self.backend submitBody], expected);
}

- (void)testAnInputThatDoesNotEncodeIsMissingInputBeforeASubmit
{
	NFKVideoAsset *absent = [NFKVideoAsset videoAssetWithFileURL:[self.directory URLByAppendingPathComponent:@"absent.mp4"]];
	NSArray *references = @[ (__bridge id)self.square, @"not an image" ];
	NSDictionary<NSString *, id> *inputs = @{ NFKInputImage: @"not an image", NFKInputImages: references, NFKInputMask: @"not an image",
											  NFKInputVideo: absent };
	NSDictionary<NSString *, NSString *> *names = @{ NFKInputImage: @"image", NFKInputImages: @"images", NFKInputMask: @"mask",
													 NFKInputVideo: @"NFKInputVideo" };
	for (NSString *key in inputs) {
		NSError *error = nil;
		NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x", key: inputs[key] }];
		XCTAssertNil([self.backend runInferenceForRequest:request error:&error]);
		XCTAssertEqual(error.code, kNFKError_InferenceMissingInput, @"%@: %@", key, error);
		XCTAssertTrue([error.localizedDescription containsString:names[key]], @"%@: %@", key, error);
	}
	XCTAssertNil(self.backend.jsonRequests, @"nothing was sent");
}

- (void)testAParameterJSONCannotCarryIsMissingInputBeforeASubmit
{
	NSError *error = nil;
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" } parameters:@{ NFKParameterGuidanceScale: @(NAN) }];
	XCTAssertNil([self.backend runInferenceForRequest:request error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceMissingInput);
	XCTAssertNil(self.backend.jsonRequests, @"nothing was sent");
}

- (void)testASampleThatDoesNotDownloadFailsWithTheHostAndTheStatus
{
	self.backend.stagedFetchStatus = 403;
	NSError *error = nil;
	XCTAssertNil([self.backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" }] error:&error]);
	XCTAssertEqualObjects(error.localizedDescription, @"the finished output could not be fetched from delivery-us1.bfl.ai: HTTP 403");
	XCTAssertEqualObjects(error.userInfo[NFKRemoteErrorStatusCodeKey], @403);
	XCTAssertNotNil(error.userInfo[NSUnderlyingErrorKey]);
}

@end
