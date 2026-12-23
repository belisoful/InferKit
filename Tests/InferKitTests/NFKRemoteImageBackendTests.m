//
//  NFKRemoteImageBackendTests.m
//  InferKitTests
//
//  The two image operations through a stub transport: a JSON generation, a multipart edit with and
//  without a mask, the two reply shapes (inline base64 and a URL fetched through the same seam), the
//  replies that are more than one bitmap (an animated GIF, an SVG), and the provider factory's
//  derivation.
//

#import <XCTest/XCTest.h>
#import <ImageIO/ImageIO.h>
#import <InferKit/NFKRemoteImageBackend.h>
#import <InferKit/NFKRemoteBackend.h>
#import <InferKit/NFKRemoteProvider.h>
#import <InferKit/NFKImageCoding.h>
#import <InferKit/NFKVideoAsset.h>
#import <InferKit/NFKInferenceRequest.h>
#import <InferKit/NFKInferenceResult.h>
#import <InferKit/NFKInferenceKeys.h>
#import <InferKit/NFKErrors.h>
#import <InferKit/NFKInferenceJob.h>

@interface NFKStubImageBackend : NFKRemoteImageBackend
@property (nonatomic, strong) NSMutableArray<NSURLRequest *> *requests;
@property (nonatomic, copy) NSDictionary<NSString *, NSData *> *bodiesByURL;
@property (nonatomic, assign) NSInteger stagedStatusCode;
@property (nonatomic, copy, nullable) NSArray<NSString *> *stagedLines;
@end

@implementation NFKStubImageBackend

- (NSData *)sendRequest:(NSURLRequest *)request response:(NSHTTPURLResponse **)outResponse error:(NSError **)outError
{
	if (self.requests == nil) {
		self.requests = [NSMutableArray array];
	}
	[self.requests addObject:request];
	if (outResponse != NULL) {
		*outResponse = [[NSHTTPURLResponse alloc] initWithURL:request.URL statusCode:self.stagedStatusCode ?: 200
												  HTTPVersion:@"HTTP/1.1" headerFields:nil];
	}
	return self.bodiesByURL[request.URL.absoluteString] ?: [@"{}" dataUsingEncoding:NSUTF8StringEncoding];
}

- (void (^)(void))streamRequest:(NSURLRequest *)request
					lineHandler:(void (^)(NSString *))lineHandler
			  completionHandler:(void (^)(NSHTTPURLResponse *, NSData *, NSError *))completionHandler
{
	if (self.requests == nil) {
		self.requests = [NSMutableArray array];
	}
	[self.requests addObject:request];
	for (NSString *line in self.stagedLines) {
		lineHandler(line);
	}
	completionHandler([[NSHTTPURLResponse alloc] initWithURL:request.URL statusCode:200 HTTPVersion:@"HTTP/1.1" headerFields:nil], nil, nil);
	return ^{};
}

@end

@interface NFKRemoteImageBackendTests : XCTestCase
@property (nonatomic, strong) NFKStubImageBackend *backend;
@property (nonatomic, assign) CGImageRef square;
@property (nonatomic, copy) NSData *squarePNG;
@property (nonatomic, strong) NSURL *directory;
@end

// An 8x8 lossless WebP, which ImageIO reads and cannot write.
static NSString * const NFKTestSquareWebPBase64 = @"UklGRhwAAABXRUJQVlA4TA8AAAAvB8ABAAcQ0f/+ByKi/wEA";

@implementation NFKRemoteImageBackendTests

- (void)setUp
{
	[super setUp];
	CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
	CGContextRef context = CGBitmapContextCreate(NULL, 8, 8, 8, 32, colorSpace,
												 kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst);
	CGColorSpaceRelease(colorSpace);
	CGContextSetRGBFillColor(context, 0, 0, 1, 1);
	CGContextFillRect(context, CGRectMake(0, 0, 8, 8));
	self.square = CGBitmapContextCreateImage(context);
	CGContextRelease(context);
	self.squarePNG = [NFKImageCoding PNGDataForImage:(__bridge id)self.square];

	self.backend = [NFKStubImageBackend backendWithGenerationsURL:[NSURL URLWithString:@"https://api.openai.com/v1/images/generations"]
														 editsURL:[NSURL URLWithString:@"https://api.openai.com/v1/images/edits"]];
	self.backend.modelName = @"gpt-image-1";
	self.directory = [[NSURL fileURLWithPath:NSTemporaryDirectory()] URLByAppendingPathComponent:NSUUID.UUID.UUIDString isDirectory:YES];
	self.backend.outputDirectoryURL = self.directory;
	NSString *envelope = [NSString stringWithFormat:@"{\"created\":1,\"data\":[{\"b64_json\":\"%@\"}]}",
						[self.squarePNG base64EncodedStringWithOptions:0]];
	self.backend.bodiesByURL = @{
		@"https://api.openai.com/v1/images/generations": [envelope dataUsingEncoding:NSUTF8StringEncoding],
		@"https://api.openai.com/v1/images/edits": [envelope dataUsingEncoding:NSUTF8StringEncoding],
	};
}

- (void)tearDown
{
	CGImageRelease(self.square);
	[NSFileManager.defaultManager removeItemAtURL:self.directory error:NULL];
	[super tearDown];
}

- (CGImageRef)newSquareWithRed:(CGFloat)red blue:(CGFloat)blue CF_RETURNS_RETAINED
{
	CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
	CGContextRef context = CGBitmapContextCreate(NULL, 8, 8, 8, 32, colorSpace,
												 kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst);
	CGColorSpaceRelease(colorSpace);
	CGContextSetRGBFillColor(context, red, 0, blue, 1);
	CGContextFillRect(context, CGRectMake(0, 0, 8, 8));
	CGImageRef image = CGBitmapContextCreateImage(context);
	CGContextRelease(context);
	return image;
}

- (NSData *)GIFWithFrameCount:(NSUInteger)frameCount frameDelay:(double)delay
{
	NSMutableData *data = [NSMutableData data];
	CGImageDestinationRef destination = CGImageDestinationCreateWithData((__bridge CFMutableDataRef)data, CFSTR("com.compuserve.gif"), frameCount, NULL);
	NSDictionary *loop = @{ (__bridge NSString *)kCGImagePropertyGIFDictionary: @{ (__bridge NSString *)kCGImagePropertyGIFLoopCount: @0 } };
	CGImageDestinationSetProperties(destination, (__bridge CFDictionaryRef)loop);
	NSDictionary *timing = @{ (__bridge NSString *)kCGImagePropertyGIFDictionary: @{ (__bridge NSString *)kCGImagePropertyGIFDelayTime: @(delay) } };
	for (NSUInteger index = 0; index < frameCount; index++) {
		CGImageRef frame = [self newSquareWithRed:(CGFloat)(index % 2) blue:(CGFloat)(1 - index % 2)];
		CGImageDestinationAddImage(destination, frame, (__bridge CFDictionaryRef)timing);
		CGImageRelease(frame);
	}
	CGImageDestinationFinalize(destination);
	CFRelease(destination);
	return data;
}

- (void)stageGenerationEntries:(NSArray<NSData *> *)payloads
{
	NSMutableArray<NSDictionary *> *data = [NSMutableArray array];
	for (NSData *payload in payloads) {
		[data addObject:@{ @"b64_json": [payload base64EncodedStringWithOptions:0] }];
	}
	self.backend.bodiesByURL = @{ @"https://api.openai.com/v1/images/generations":
									  [NSJSONSerialization dataWithJSONObject:@{ @"created": @1, @"data": data } options:0 error:NULL] };
}

- (NSArray<NSURL *> *)writtenFiles
{
	return [NSFileManager.defaultManager contentsOfDirectoryAtURL:self.directory includingPropertiesForKeys:nil options:0 error:NULL] ?: @[];
}

- (NSDictionary *)decodedBodyOfRequest:(NSURLRequest *)request
{
	return [NSJSONSerialization JSONObjectWithData:request.HTTPBody options:0 error:NULL];
}

- (NSString *)multipartBodyOfRequest:(NSURLRequest *)request
{
	return [[NSString alloc] initWithData:request.HTTPBody encoding:NSISOLatin1StringEncoding];
}

- (void)testTheBackendReportsItsIdentity
{
	XCTAssertEqualObjects(self.backend.backendIdentifier, @"remote-image");
	XCTAssertTrue(self.backend.isReady);
	XCTAssertFalse([NFKRemoteImageBackend backendWithGenerationsURL:nil editsURL:nil].isReady);
}

#pragma mark Text to image

- (void)testAPromptAloneIsAJSONGenerationAndTheInlineImageDecodes
{
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a blue square" }
															  parameters:@{ NFKParameterWidth: @1024, NFKParameterHeight: @768,
																			NFKParameterSeed: @7, @"quality": @"high" }
														  outputModality:NFKModalityImage];
	NSError *error = nil;
	NFKInferenceResult *result = [self.backend runInferenceForRequest:request error:&error];
	XCTAssertNotNil(result, @"%@", error);

	NSURLRequest *sent = self.backend.requests.firstObject;
	XCTAssertEqualObjects(sent.URL.absoluteString, @"https://api.openai.com/v1/images/generations");
	XCTAssertEqualObjects([sent valueForHTTPHeaderField:@"Content-Type"], @"application/json");
	NSDictionary *body = [self decodedBodyOfRequest:sent];
	XCTAssertEqualObjects(body[@"prompt"], @"a blue square");
	XCTAssertEqualObjects(body[@"model"], @"gpt-image-1");
	XCTAssertEqualObjects(body[@"size"], @"1024x768", @"width and height become the service's size");
	XCTAssertEqualObjects(body[@"seed"], @7);
	XCTAssertEqualObjects(body[@"quality"], @"high", @"an unmapped parameter passes by name");
	XCTAssertNil(body[NFKParameterWidth], @"the mapped keys do not also pass through");

	CVPixelBufferRef image = (__bridge CVPixelBufferRef)[result outputForKey:NFKOutputImage];
	XCTAssertTrue(image != NULL);
	XCTAssertEqual(CVPixelBufferGetWidth(image), 8);
	XCTAssertEqual(CVPixelBufferGetPixelFormatType(image), kCVPixelFormatType_32BGRA);
	XCTAssertNotNil([result outputForKey:NFKRemoteBackendRawKey]);
}

- (void)testAURLReplyIsFetchedThroughTheSameSeam
{
	self.backend.bodiesByURL = @{
		@"https://api.openai.com/v1/images/generations": [@"{\"data\":[{\"url\":\"https://cdn.example/out.png\"}]}" dataUsingEncoding:NSUTF8StringEncoding],
		@"https://cdn.example/out.png": self.squarePNG,
	};
	NSError *error = nil;
	NFKInferenceResult *result = [self.backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" }]
																error:&error];
	XCTAssertNotNil(result, @"%@", error);
	XCTAssertEqual(self.backend.requests.count, 2);
	XCTAssertEqualObjects(self.backend.requests[1].URL.absoluteString, @"https://cdn.example/out.png");
	XCTAssertTrue([result outputForKey:NFKOutputImage] != nil);
}

#pragma mark Replies that are more than one bitmap

- (void)testAnAnimatedGIFKeepsItsFirstFrameAndReturnsTheWholeFileAsAClip
{
	self.backend.modelName = @"gpt-image-2.6-flare";
	NSData *gif = [self GIFWithFrameCount:2 frameDelay:0.2];
	[self stageGenerationEntries:@[ gif ]];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a lantern swaying" }
															  parameters:@{ NFKParameterOutputFormat: @"gif", @"frame_count": @2,
																			@"frame_duration_ms": @200 }
														  outputModality:NFKModalityImage];
	NSError *error = nil;
	NFKInferenceResult *result = [self.backend runInferenceForRequest:request error:&error];
	XCTAssertNotNil(result, @"%@", error);

	NSDictionary *body = [self decodedBodyOfRequest:self.backend.requests.firstObject];
	XCTAssertEqualObjects(body[@"output_format"], @"gif");
	XCTAssertEqualObjects(body[@"frame_count"], @2);
	XCTAssertEqualObjects(body[@"frame_duration_ms"], @200);

	CVPixelBufferRef firstFrame = (__bridge CVPixelBufferRef)[result outputForKey:NFKOutputImage];
	XCTAssertTrue(firstFrame != NULL, @"the first frame stays where a caller reads a still");
	XCTAssertEqual(CVPixelBufferGetWidth(firstFrame), 8);

	NFKVideoAsset *animation = [result outputForKey:NFKOutputVideo];
	XCTAssertTrue([animation isKindOfClass:NFKVideoAsset.class]);
	XCTAssertEqualObjects(animation.fileURL.pathExtension, @"gif");
	XCTAssertEqualObjects(animation.fileURL.URLByDeletingLastPathComponent.URLByStandardizingPath.path, self.directory.URLByStandardizingPath.path);
	XCTAssertEqualObjects([NSData dataWithContentsOfURL:animation.fileURL], gif, @"the file is the reply's bytes, every frame");
	XCTAssertEqualWithAccuracy(animation.durationSeconds, 0.4, 1e-6);
	XCTAssertEqualWithAccuracy(animation.framesPerSecond, 5.0, 1e-6);
	XCTAssertEqual(animation.dimensions.width, 8);
	XCTAssertEqual(animation.dimensions.height, 8);
	XCTAssertNil([result outputForKey:NFKOutputVideos], @"one animation needs no array");
	XCTAssertNil([result outputForKey:NFKOutputText]);
}

- (void)testSeveralAnimationsComeBackAsSeveralClipsAndAStillGIFAsNone
{
	[self stageGenerationEntries:@[ [self GIFWithFrameCount:2 frameDelay:0.2], [self GIFWithFrameCount:3 frameDelay:0.1] ]];
	NFKInferenceResult *result = [self.backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" }] error:NULL];
	NSArray<NFKVideoAsset *> *animations = [result outputForKey:NFKOutputVideos];
	XCTAssertEqual(animations.count, 2);
	XCTAssertEqualObjects(animations.firstObject, [result outputForKey:NFKOutputVideo]);
	XCTAssertEqualWithAccuracy(animations.lastObject.durationSeconds, 0.3, 1e-6);
	XCTAssertEqual([[result outputForKey:NFKOutputImages] count], 2, @"each animation's first frame");

	[self stageGenerationEntries:@[ [self GIFWithFrameCount:1 frameDelay:0.2] ]];
	result = [self.backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" }] error:NULL];
	XCTAssertTrue([result outputForKey:NFKOutputImage] != nil);
	XCTAssertNil([result outputForKey:NFKOutputVideo], @"a GIF of one frame is a still");
	XCTAssertEqual(self.writtenFiles.count, 2, @"only the two animations were written");
}

- (void)testAnSVGReturnsItsSourceAsTextWithNoBitmap
{
	self.backend.modelName = @"gpt-image-2.6-sunburst";
	NSString *source = @"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
		@"<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 8 8\"><rect width=\"8\" height=\"8\" fill=\"blue\"/></svg>";
	[self stageGenerationEntries:@[ [source dataUsingEncoding:NSUTF8StringEncoding] ]];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a blue square icon" }
															  parameters:@{ NFKParameterOutputFormat: @"svg" }
														  outputModality:NFKModalityImage];
	NSError *error = nil;
	NFKInferenceResult *result = [self.backend runInferenceForRequest:request error:&error];
	XCTAssertNotNil(result, @"%@", error);
	XCTAssertEqualObjects([self decodedBodyOfRequest:self.backend.requests.firstObject][@"output_format"], @"svg");
	XCTAssertEqualObjects(result.text, source);
	XCTAssertNil([result outputForKey:NFKOutputImage], @"an SVG has no bitmap");
	XCTAssertNil([result outputForKey:NFKOutputVideo]);
	XCTAssertNotNil([result outputForKey:NFKRemoteBackendRawKey]);
	XCTAssertEqual(self.writtenFiles.count, 0);
}

- (void)testAPNGReplyCarriesNoClipAndNoTextAndUndecodableBytesStillFail
{
	NSError *error = nil;
	NFKInferenceResult *result = [self.backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" }] error:&error];
	XCTAssertNotNil(result, @"%@", error);
	XCTAssertTrue([result outputForKey:NFKOutputImage] != nil);
	XCTAssertNil([result outputForKey:NFKOutputImages]);
	XCTAssertNil([result outputForKey:NFKOutputVideo]);
	XCTAssertNil([result outputForKey:NFKOutputText]);
	XCTAssertEqual(self.writtenFiles.count, 0, @"a still writes no file");

	[self stageGenerationEntries:@[ [@"<html><body>not an image</body></html>" dataUsingEncoding:NSUTF8StringEncoding] ]];
	XCTAssertNil([self.backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" }] error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceBackendFailure);
	XCTAssertTrue([error.localizedDescription containsString:@"could not be decoded"]);
}

#pragma mark Image to image

- (void)testAnImageMakesItAMultipartEditCarryingTheImageAsPNG
{
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"make it red",
																			  NFKInputImage: (__bridge id)self.square }];
	NSError *error = nil;
	XCTAssertNotNil([self.backend runInferenceForRequest:request error:&error], @"%@", error);

	NSURLRequest *sent = self.backend.requests.firstObject;
	XCTAssertEqualObjects(sent.URL.absoluteString, @"https://api.openai.com/v1/images/edits");
	XCTAssertTrue([[sent valueForHTTPHeaderField:@"Content-Type"] hasPrefix:@"multipart/form-data; boundary="]);
	NSString *body = [self multipartBodyOfRequest:sent];
	XCTAssertTrue([body containsString:@"name=\"prompt\"\r\n\r\nmake it red"]);
	XCTAssertTrue([body containsString:@"name=\"model\"\r\n\r\ngpt-image-1"]);
	XCTAssertTrue([body containsString:@"name=\"image\"; filename=\"image.png\"\r\nContent-Type: image/png"]);
	XCTAssertFalse([body containsString:@"name=\"mask\""]);
	NSRange png = [sent.HTTPBody rangeOfData:self.squarePNG options:0 range:NSMakeRange(0, sent.HTTPBody.length)];
	XCTAssertNotEqual(png.location, NSNotFound, @"the PNG bytes are in the body verbatim");
}

- (void)testAnEditWithANumberAFormCannotCarryIsRefusedBeforeItIsSent
{
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"make it red",
																			  NFKInputImage: (__bridge id)self.square }
															   parameters:@{ @"strength": @(NAN) }];
	NSError *error = nil;
	XCTAssertNil([self.backend runInferenceForRequest:request error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceMissingInput);
	XCTAssertEqual(self.backend.requests.count, 0u);
}

- (void)testAMaskRidesAlongAsASecondFile
{
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"fill the hole",
																			  NFKInputImage: (__bridge id)self.square,
																			  NFKInputMask: (__bridge id)self.square }];
	XCTAssertNotNil([self.backend runInferenceForRequest:request error:NULL]);
	NSString *body = [self multipartBodyOfRequest:self.backend.requests.firstObject];
	XCTAssertTrue([body containsString:@"name=\"mask\"; filename=\"mask.png\""]);
}

- (void)testAnEditWithoutAnEditEndpointIsUnsupportedAndAnUnencodableImageIsMissingInput
{
	self.backend.editsURL = nil;
	NSError *error = nil;
	NFKInferenceRequest *edit = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x",
																		   NFKInputImage: (__bridge id)self.square }];
	XCTAssertNil([self.backend runInferenceForRequest:edit error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceUnsupported);

	self.backend.editsURL = [NSURL URLWithString:@"https://api.openai.com/v1/images/edits"];
	NFKInferenceRequest *bogus = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x",
																			NFKInputImage: @"not an image" }];
	XCTAssertNil([self.backend runInferenceForRequest:bogus error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceMissingInput);
	XCTAssertNil(self.backend.requests, @"nothing was sent");
}

#pragma mark Failures

- (void)testAFailingStatusAndAnEmptyEnvelopeAreErrors
{
	NSError *error = nil;
	XCTAssertNil([self.backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{}] error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceMissingInput);

	self.backend.stagedStatusCode = 400;
	self.backend.bodiesByURL = @{ @"https://api.openai.com/v1/images/generations":
									  [@"{\"error\":{\"message\":\"size not supported\"}}" dataUsingEncoding:NSUTF8StringEncoding] };
	XCTAssertNil([self.backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" }] error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceRefused, @"a 400 is the request's problem");
	XCTAssertTrue([error.localizedDescription containsString:@"size not supported"]);

	self.backend.stagedStatusCode = 200;
	self.backend.bodiesByURL = @{ @"https://api.openai.com/v1/images/generations": [@"{\"data\":[]}" dataUsingEncoding:NSUTF8StringEncoding] };
	XCTAssertNil([self.backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" }] error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceBackendFailure);
}

#pragma mark The provider factory

#pragma mark Provider styles

- (NFKStubImageBackend *)stubFor:(NFKRemoteProvider *)provider model:(NSString *)model entries:(NSUInteger)entries
{
	NFKRemoteImageBackend *made = [NFKRemoteImageBackend backendForProvider:provider apiKey:@"k" modelName:model];
	NFKStubImageBackend *stub = [NFKStubImageBackend backendWithGenerationsURL:made.generationsURL editsURL:made.editsURL];
	stub.apiStyle = made.apiStyle;
	stub.modelName = model;
	NSMutableArray<NSString *> *data = [NSMutableArray array];
	for (NSUInteger index = 0; index < entries; index++) {
		[data addObject:[NSString stringWithFormat:@"{\"b64_json\":\"%@\"}", [self.squarePNG base64EncodedStringWithOptions:0]]];
	}
	NSData *envelope = [[NSString stringWithFormat:@"{\"data\":[%@]}", [data componentsJoinedByString:@","]] dataUsingEncoding:NSUTF8StringEncoding];
	NSMutableDictionary *bodies = [NSMutableDictionary dictionary];
	if (made.generationsURL != nil) {
		bodies[made.generationsURL.absoluteString] = envelope;
	}
	if (made.editsURL != nil) {
		bodies[made.editsURL.absoluteString] = envelope;
	}
	stub.bodiesByURL = bodies;
	return stub;
}

- (void)testEachProviderGetsItsOwnPathsAndTheImagelessOnesNone
{
	NFKRemoteImageBackend *router = [NFKRemoteImageBackend backendForProvider:NFKRemoteProvider.openRouter apiKey:@"k" modelName:@"m"];
	XCTAssertEqualObjects(router.generationsURL.absoluteString, @"https://openrouter.ai/api/v1/images");
	NFKRemoteImageBackend *together = [NFKRemoteImageBackend backendForProvider:NFKRemoteProvider.together apiKey:@"k" modelName:@"m"];
	XCTAssertEqualObjects(together.editsURL, together.generationsURL, @"Together edits on its generations path");
	XCTAssertNil([NFKRemoteImageBackend backendForProvider:NFKRemoteProvider.googleGemini apiKey:@"k" modelName:@"m"].editsURL);
	for (NFKRemoteProvider *provider in @[ NFKRemoteProvider.groq, NFKRemoteProvider.mistral, NFKRemoteProvider.deepSeek, NFKRemoteProvider.ollama ]) {
		XCTAssertNil([NFKRemoteImageBackend backendForProvider:provider apiKey:@"k" modelName:@"m"], @"%@", provider.identifier);
	}
}

// xAI edits by JSON: several sources as images[] of data-URI objects, a size as a ratio.
- (void)testXAIEditsSeveralImagesByJSONAndDerivesTheRatio
{
	NFKStubImageBackend *xai = [self stubFor:NFKRemoteProvider.xAI model:@"grok-imagine-image-2.0" entries:2];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"merge", NFKInputImage: (__bridge id)self.square,
																			  NFKInputImages: @[ (__bridge id)self.square ] }
															   parameters:@{ NFKParameterWidth: @1920, NFKParameterHeight: @1080, NFKParameterSampleCount: @2 }];
	NSError *error = nil;
	NFKInferenceResult *result = [xai runInferenceForRequest:request error:&error];
	XCTAssertNotNil(result, @"%@", error);
	NSURLRequest *sent = xai.requests.firstObject;
	XCTAssertEqualObjects(sent.URL.absoluteString, @"https://api.x.ai/v1/images/edits");
	XCTAssertEqualObjects([sent valueForHTTPHeaderField:@"Content-Type"], @"application/json");
	NSDictionary *body = [self decodedBodyOfRequest:sent];
	XCTAssertEqual([body[@"images"] count], 2);
	XCTAssertTrue([body[@"images"][0][@"url"] hasPrefix:@"data:image/png;base64,"]);
	XCTAssertEqualObjects(body[@"aspect_ratio"], @"16:9");
	XCTAssertEqualObjects(body[@"n"], @2);
	XCTAssertEqualObjects(body[@"response_format"], @"b64_json");
	XCTAssertEqual([[result outputForKey:NFKOutputImages] count], 2);

	NFKInferenceRequest *masked = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x", NFKInputImage: (__bridge id)self.square,
																			 NFKInputMask: (__bridge id)self.square }];
	XCTAssertNil([xai runInferenceForRequest:masked error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceUnsupported);
}

// Together generates and edits on one path, with width and height and the source as image_url.
- (void)testTogetherSendsWidthHeightAndTheSourceOnItsGenerationsPath
{
	NFKStubImageBackend *together = [self stubFor:NFKRemoteProvider.together model:@"black-forest-labs/FLUX.1-kontext-pro" entries:1];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"night", NFKInputImage: (__bridge id)self.square,
																			  NFKInputNegativePrompt: @"blur" }
															   parameters:@{ NFKParameterWidth: @1024, NFKParameterHeight: @768, NFKParameterSteps: @28,
																			 NFKParameterSeed: @3, NFKParameterGuidanceScale: @3.5 }];
	XCTAssertNotNil([together runInferenceForRequest:request error:NULL]);
	NSURLRequest *sent = together.requests.firstObject;
	XCTAssertEqualObjects(sent.URL.absoluteString, @"https://api.together.xyz/v1/images/generations");
	NSDictionary *body = [self decodedBodyOfRequest:sent];
	XCTAssertEqualObjects(body[@"width"], @1024);
	XCTAssertEqualObjects(body[@"height"], @768);
	XCTAssertNil(body[@"size"]);
	XCTAssertEqualObjects(body[@"steps"], @28);
	XCTAssertEqualObjects(body[@"guidance_scale"], @3.5);
	XCTAssertEqualObjects(body[@"negative_prompt"], @"blur");
	XCTAssertEqualObjects(body[@"response_format"], @"base64");
	XCTAssertTrue([body[@"image_url"] hasPrefix:@"data:image/png;base64,"]);
}

- (void)testOpenRouterPostsToImagesWithInputReferences
{
	NFKStubImageBackend *router = [self stubFor:NFKRemoteProvider.openRouter model:@"google/gemini-3.1-flash-image" entries:1];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a fox", NFKInputImage: (__bridge id)self.square }
															   parameters:@{ NFKParameterAspectRatio: @"1:1", NFKParameterResolution: @"2K", @"quality": @"high" }];
	XCTAssertNotNil([router runInferenceForRequest:request error:NULL]);
	NSDictionary *body = [self decodedBodyOfRequest:router.requests.firstObject];
	XCTAssertEqualObjects(router.requests.firstObject.URL.absoluteString, @"https://openrouter.ai/api/v1/images");
	XCTAssertEqual([body[@"input_references"] count], 1);
	XCTAssertEqualObjects(body[@"resolution"], @"2K");
	XCTAssertEqualObjects(body[@"quality"], @"high");
}

- (void)testTheFactoryGivesMetaItsOwnStyleOnBothPaths
{
	NFKRemoteImageBackend *meta = [NFKRemoteImageBackend backendForProvider:NFKRemoteProvider.meta apiKey:@"k" modelName:@"muse-image-1.0"];
	XCTAssertEqualObjects(meta.generationsURL.absoluteString, @"https://api.meta.ai/v1/images/generations");
	XCTAssertEqualObjects(meta.editsURL.absoluteString, @"https://api.meta.ai/v1/images/edits");
	XCTAssertEqual(meta.apiStyle, NFKRemoteImageAPIStyleMeta);
	XCTAssertEqualObjects(meta.apiKey, @"k");
	XCTAssertEqualObjects(meta.modelName, @"muse-image-1.0");
}

// Meta answers 400 to a top-level field it does not name, so the contract keys it has no field for stay home.
- (void)testMetaGeneratesWithOnlyTheFieldsItNamesAndItsDefaultWebPDecodes
{
	NFKStubImageBackend *meta = [self stubFor:NFKRemoteProvider.meta model:@"muse-image-1.0" entries:1];
	NSString *reply = [NSString stringWithFormat:@"{\"created\":1784584435,\"data\":[{\"b64_json\":\"%@\"}],\"output_format\":\"webp\","
					   @"\"background\":\"opaque\",\"usage\":{\"input_tokens\":9831,\"output_tokens\":749,\"total_tokens\":10580}}",
					   NFKTestSquareWebPBase64];
	meta.bodiesByURL = @{ meta.generationsURL.absoluteString: [reply dataUsingEncoding:NSUTF8StringEncoding] };
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a red fox in snow", NFKInputNegativePrompt: @"blur" }
															   parameters:@{ NFKParameterWidth: @1792, NFKParameterHeight: @1024, NFKParameterSampleCount: @1,
																			 NFKParameterSeed: @7, NFKParameterSteps: @20, NFKParameterGuidanceScale: @3.5,
																			 NFKParameterAspectRatio: @"16:9", NFKParameterResolution: @"2K",
																			 @"reasoning_strength": @"low",
																			 @"tool_enablement": @{ @"enable_web_search": @NO } }];
	NSError *error = nil;
	NFKInferenceResult *result = [meta runInferenceForRequest:request error:&error];
	XCTAssertNotNil(result, @"%@", error);

	NSURLRequest *sent = meta.requests.firstObject;
	XCTAssertEqualObjects(sent.URL.absoluteString, @"https://api.meta.ai/v1/images/generations");
	XCTAssertEqualObjects([sent valueForHTTPHeaderField:@"Content-Type"], @"application/json");
	NSDictionary *expected = @{ @"model": @"muse-image-1.0", @"prompt": @"a red fox in snow", @"size": @"1792x1024", @"n": @1,
								@"reasoning_strength": @"low", @"tool_enablement": @{ @"enable_web_search": @NO } };
	XCTAssertEqualObjects([self decodedBodyOfRequest:sent], expected);

	CVPixelBufferRef image = (__bridge CVPixelBufferRef)[result outputForKey:NFKOutputImage];
	XCTAssertTrue(image != NULL, @"the WebP the service answers with by default decodes");
	XCTAssertEqual(CVPixelBufferGetWidth(image), 8);
	XCTAssertEqual(CVPixelBufferGetPixelFormatType(image), kCVPixelFormatType_32BGRA);

	NFKInferenceRequest *png = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" } parameters:@{ NFKParameterOutputFormat: @"png" }];
	XCTAssertNotNil([meta runInferenceForRequest:png error:NULL]);
	XCTAssertEqualObjects([self decodedBodyOfRequest:meta.requests.lastObject][@"output_format"], @"png");
}

// The JSON edit names its sources as images[] of {image_url}; the multipart form has no output_format.
- (void)testMetaEditsByJSONWithItsSourcesAsImageURLItemsAndTakesNoMask
{
	NFKStubImageBackend *meta = [self stubFor:NFKRemoteProvider.meta model:@"muse-image-1.0" entries:1];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"put the fox beside the mug",
																			  NFKInputImage: (__bridge id)self.square,
																			  NFKInputImages: @[ (__bridge id)self.square ] }
															   parameters:@{ NFKParameterOutputFormat: @"jpeg" }];
	NSError *error = nil;
	XCTAssertNotNil([meta runInferenceForRequest:request error:&error], @"%@", error);
	NSURLRequest *sent = meta.requests.firstObject;
	XCTAssertEqualObjects(sent.URL.absoluteString, @"https://api.meta.ai/v1/images/edits");
	XCTAssertEqualObjects([sent valueForHTTPHeaderField:@"Content-Type"], @"application/json");
	NSString *source = [@"data:image/png;base64," stringByAppendingString:[self.squarePNG base64EncodedStringWithOptions:0]];
	NSDictionary *expected = @{ @"model": @"muse-image-1.0", @"prompt": @"put the fox beside the mug", @"output_format": @"jpeg",
								@"images": @[ @{ @"image_url": source }, @{ @"image_url": source } ] };
	XCTAssertEqualObjects([self decodedBodyOfRequest:sent], expected);

	NFKInferenceRequest *masked = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x", NFKInputImage: (__bridge id)self.square,
																			 NFKInputMask: (__bridge id)self.square }];
	XCTAssertNil([meta runInferenceForRequest:masked error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceUnsupported);
	XCTAssertEqual(meta.requests.count, 1, @"the masked edit was not sent");
}

- (void)testMetaStreamsWithoutPartialImagesAndReadsAnEventNamedOnItsEventLine
{
	NFKStubImageBackend *meta = [self stubFor:NFKRemoteProvider.meta model:@"muse-image-1.0" entries:0];
	meta.streams = YES;
	meta.stagedLines = @[ @"event: image_generation.completed",
						  [NSString stringWithFormat:@"data: {\"type\": \"image_generation.completed\", \"b64_json\": \"%@\", \"created_at\": 1784584435, \"output_index\": 0}",
						   NFKTestSquareWebPBase64],
						  @"",
						  @"event: image_generation.completed",
						  [NSString stringWithFormat:@"data: {\"b64_json\": \"%@\", \"output_index\": 1}", NFKTestSquareWebPBase64] ];
	NFKInferenceJob *job = [meta submitInferenceJobForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a fox" }
																						 parameters:@{ NFKParameterSampleCount: @2 }]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded, @"%@", job.error);
	XCTAssertEqual([[job.result outputForKey:NFKOutputImages] count], 2, @"both completed events are images of the result");
	NSDictionary *expected = @{ @"model": @"muse-image-1.0", @"prompt": @"a fox", @"n": @2, @"stream": @YES };
	XCTAssertEqualObjects([self decodedBodyOfRequest:meta.requests.firstObject], expected);
}

- (void)testOpenAIEditsSeveralImagesAsRepeatedImageFields
{
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"collage", NFKInputImage: (__bridge id)self.square,
																			  NFKInputImages: @[ (__bridge id)self.square, (__bridge id)self.square ] }];
	XCTAssertNotNil([self.backend runInferenceForRequest:request error:NULL]);
	NSString *body = [self multipartBodyOfRequest:self.backend.requests.firstObject];
	XCTAssertEqual([body componentsSeparatedByString:@"name=\"image[]\""].count, 4, @"three sources, each an image[] file");
}

- (void)testAStreamedGenerationReportsPartialImagesAndFinishesWithTheCompletedOne
{
	self.backend.streams = YES;
	NSString *encoded = [self.squarePNG base64EncodedStringWithOptions:0];
	self.backend.stagedLines = @[ [NSString stringWithFormat:@"data: {\"type\":\"image_generation.partial_image\",\"b64_json\":\"%@\",\"partial_image_index\":0}", encoded],
								  [NSString stringWithFormat:@"data: {\"type\":\"image_generation.completed\",\"b64_json\":\"%@\"}", encoded] ];
	NFKInferenceJob *job = [self.backend submitInferenceJobForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a square" }]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded, @"%@", job.error);
	XCTAssertNotNil([job.partialResult outputForKey:NFKOutputImage], @"the partial image arrived before the completed one");
	XCTAssertNotNil([job.result outputForKey:NFKOutputImage]);
	NSDictionary *body = [self decodedBodyOfRequest:self.backend.requests.firstObject];
	XCTAssertEqualObjects(body[@"stream"], @YES);
	XCTAssertEqualObjects(body[@"partial_images"], @2);
}

- (void)testAnErrorEventFailsAStreamedImageWithTheServicesMessage
{
	NSString *good = [NSString stringWithFormat:@"data: {\"type\":\"image_generation.completed\",\"b64_json\":\"%@\"}",
					  [self.squarePNG base64EncodedStringWithOptions:0]];
	NSArray<NSArray<NSString *> *> *failures = @[ @[ @"data: {\"error\":{\"message\":\"the render stopped\"}}" ],
												  @[ @"data: {\"error\":\"the render stopped\"}" ],
												  @[ @"data: {\"type\":\"error\",\"message\":\"the render stopped\"}" ],
												  @[ @"event: error", @"data: {\"message\":\"the render stopped\"}" ] ];
	for (NFKRemoteProvider *provider in @[ NFKRemoteProvider.openAI, NFKRemoteProvider.openRouter, NFKRemoteProvider.meta ]) {
		for (NSArray<NSString *> *failure in failures) {
			NFKStubImageBackend *stub = [self stubFor:provider model:@"m" entries:0];
			stub.streams = YES;
			stub.stagedLines = [@[ good ] arrayByAddingObjectsFromArray:failure];
			NFKInferenceJob *job = [stub submitInferenceJobForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a square" }]];
			XCTAssertEqual(job.status, NFKInferenceJobStatusFailed, @"%@ %@", provider.identifier, failure);
			XCTAssertEqualObjects(job.error.localizedDescription, @"the render stopped", @"%@ %@", provider.identifier, failure);
		}
	}
}

- (void)testAStreamedEditWritesItsBooleansAsWordsAndItsNumbersAsNumbers
{
	self.backend.streams = YES;
	self.backend.stagedLines = @[ [NSString stringWithFormat:@"data: {\"type\":\"image_edit.completed\",\"b64_json\":\"%@\"}",
								   [self.squarePNG base64EncodedStringWithOptions:0]] ];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x", NFKInputImage: (__bridge id)self.square }
															   parameters:@{ @"watermark": @NO, NFKParameterSampleCount: @1 }];
	NFKInferenceJob *job = [self.backend submitInferenceJobForRequest:request];
	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded, @"%@", job.error);
	NSString *body = [self multipartBodyOfRequest:self.backend.requests.firstObject];
	XCTAssertTrue([body containsString:@"name=\"stream\"\r\n\r\ntrue\r\n"]);
	XCTAssertTrue([body containsString:@"name=\"watermark\"\r\n\r\nfalse\r\n"]);
	XCTAssertTrue([body containsString:@"name=\"n\"\r\n\r\n1\r\n"]);
}

- (void)testAParameterJSONCannotCarryIsMissingInput
{
	NSError *error = nil;
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" } parameters:@{ @"when": [NSDate date] }];
	XCTAssertNil([self.backend runInferenceForRequest:request error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceMissingInput);
	self.backend.streams = YES;
	XCTAssertEqual([self.backend submitInferenceJobForRequest:request].error.code, kNFKError_InferenceMissingInput);
	XCTAssertNil(self.backend.requests, @"nothing was sent");
}

- (void)testTheFactoryDerivesBothURLsAndDeclinesAnthropic
{
	NFKRemoteImageBackend *xai = [NFKRemoteImageBackend backendForProvider:NFKRemoteProvider.xAI apiKey:@"k" modelName:@"grok-2-image"];
	XCTAssertEqualObjects(xai.generationsURL.absoluteString, @"https://api.x.ai/v1/images/generations");
	XCTAssertEqualObjects(xai.editsURL.absoluteString, @"https://api.x.ai/v1/images/edits");
	XCTAssertEqualObjects(xai.apiKey, @"k");
	XCTAssertNil([NFKRemoteImageBackend backendForProvider:NFKRemoteProvider.anthropic apiKey:@"k" modelName:@"m"]);
}

@end
