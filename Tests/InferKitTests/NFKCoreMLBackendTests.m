//
//  NFKCoreMLBackendTests.m
//  NFKTests
//
//  Covers the backend's contract, its error paths, and its feature conversion, with a stand-in for the
//  loaded model where a run is needed. A live model run is host-verified.
//

#import <XCTest/XCTest.h>
#import <InferKit/NFKCoreMLBackend.h>
#import <InferKit/NFKInferenceRequest.h>
#import <InferKit/NFKInferenceResult.h>
#import <InferKit/NFKErrors.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>

@interface NFKCoreMLBackend (NFKTests)
- (nullable id)objectForFeatureValue:(nullable MLFeatureValue *)feature;
@end

/*! What the backend reads of an MLFeatureDescription. */
@interface NFKStubFeatureDescription : NSObject
@property (nonatomic, getter=isOptional) BOOL optional;
@property (nonatomic) MLFeatureType type;
@end

@implementation NFKStubFeatureDescription
@end

/*! Stands in for a loaded MLModel and its description: a required "scale" input, an optional
	"threshold" input, and a "score" output. */
@interface NFKStubCoreMLModel : NSObject
@property (nonatomic, copy, nullable) NSSet<NSString *> *receivedNames;
@end

@implementation NFKStubCoreMLModel

- (id)modelDescription
{
	return self;
}

- (NSDictionary<NSString *, id> *)inputDescriptionsByName
{
	NFKStubFeatureDescription *scale = [[NFKStubFeatureDescription alloc] init];
	scale.type = MLFeatureTypeDouble;
	NFKStubFeatureDescription *threshold = [[NFKStubFeatureDescription alloc] init];
	threshold.type = MLFeatureTypeDouble;
	threshold.optional = YES;
	return @{ @"scale": scale, @"threshold": threshold };
}

- (NSDictionary<NSString *, id> *)outputDescriptionsByName
{
	return @{ @"score": [[NFKStubFeatureDescription alloc] init] };
}

- (nullable id<MLFeatureProvider>)predictionFromFeatures:(id<MLFeatureProvider>)features error:(NSError **)error
{
	self.receivedNames = features.featureNames;
	return [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{ @"score": @0.75 } error:error];
}

@end

@interface NFKCoreMLBackendTests : XCTestCase
@end

@implementation NFKCoreMLBackendTests

- (void)testTheBackendReportsItsIdentifier
{
	NFKCoreMLBackend *backend = [NFKCoreMLBackend backendWithModelURL:nil];
	XCTAssertEqualObjects(backend.backendIdentifier, @"coreml");
}

- (void)testANewBackendIsNotReady
{
	NFKCoreMLBackend *backend = [NFKCoreMLBackend backendWithModelURL:nil];
	XCTAssertFalse(backend.isReady);
}

- (void)testBackendWithModelURLStoresTheURL
{
	NSURL *url = [NSURL fileURLWithPath:@"/models/example.mlmodelc"];
	NFKCoreMLBackend *backend = [NFKCoreMLBackend backendWithModelURL:url];
	XCTAssertEqualObjects(backend.modelURL, url);
}

- (void)testPreparingWithoutAURLFails
{
	NFKCoreMLBackend *backend = [NFKCoreMLBackend backendWithModelURL:nil];
	NSError *error = nil;
	XCTAssertFalse([backend prepareWithError:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceNotReady);
}

- (void)testRunningWithoutAModelFails
{
	NFKCoreMLBackend *backend = [NFKCoreMLBackend backendWithModelURL:nil];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{}];
	NSError *error = nil;
	NFKInferenceResult *result = [backend runInferenceForRequest:request error:&error];
	XCTAssertNil(result);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceNotReady);
}

- (void)testLoadingAMissingModelFails
{
	NFKCoreMLBackend *backend = [NFKCoreMLBackend backendWithModelURL:nil];
	NSURL *missing = [NSURL fileURLWithPath:@"/nonexistent/does-not-exist.mlmodelc"];
	NSError *error = nil;
	XCTAssertFalse([backend loadModelFromURL:missing error:&error]);
	XCTAssertNotNil(error);
	XCTAssertFalse(backend.isReady);
}

- (void)testAnAbsentOptionalInputIsLeftToTheModel
{
	NFKCoreMLBackend *backend = [NFKCoreMLBackend backendWithModelURL:nil];
	NFKStubCoreMLModel *model = [[NFKStubCoreMLModel alloc] init];
	[backend setValue:model forKey:@"model"];

	NSError *error = nil;
	NFKInferenceResult *result = [backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ @"scale": @2 }]
														   error:&error];
	XCTAssertEqualObjects([result outputForKey:@"score"], @0.75, @"%@", error);
	XCTAssertEqualObjects(model.receivedNames, [NSSet setWithObject:@"scale"]);

	XCTAssertNil([backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ @"threshold": @0.5 }] error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceMissingInput, @"a required input is still required");
}

- (void)testASequenceOutputReturnsItsValues
{
	NFKCoreMLBackend *backend = [NFKCoreMLBackend backendWithModelURL:nil];
	NSArray<NSString *> *words = @[ @"cat", @"dog" ];
	NSArray<NSNumber *> *numbers = @[ @3, @5 ];
	MLFeatureValue *strings = [MLFeatureValue featureValueWithSequence:[MLSequence sequenceWithStringArray:words]];
	MLFeatureValue *integers = [MLFeatureValue featureValueWithSequence:[MLSequence sequenceWithInt64Array:numbers]];
	XCTAssertEqualObjects([backend objectForFeatureValue:strings], words);
	XCTAssertEqualObjects([backend objectForFeatureValue:integers], numbers);
}

- (void)testAnImageOutputKeepsItsPixelFormatAsATexture
{
	if (MTLCreateSystemDefaultDevice() == nil) {
		XCTSkip(@"no Metal device");
	}
	NSDictionary<NSNumber *, NSNumber *> *formats = @{
		@(kCVPixelFormatType_32BGRA): @(MTLPixelFormatBGRA8Unorm),
		@(kCVPixelFormatType_OneComponent8): @(MTLPixelFormatR8Unorm),
		@(kCVPixelFormatType_OneComponent16Half): @(MTLPixelFormatR16Float),
		@(kCVPixelFormatType_OneComponent32Float): @(MTLPixelFormatR32Float),
	};
	NFKCoreMLBackend *backend = [NFKCoreMLBackend backendWithModelURL:nil];
	for (NSNumber *format in formats) {
		MLFeatureValue *image = [self imageOfFormat:format.unsignedIntValue];
		id<MTLTexture> texture = [backend objectForFeatureValue:image];
		XCTAssertTrue([texture conformsToProtocol:@protocol(MTLTexture)], @"%@", format);
		if (![texture conformsToProtocol:@protocol(MTLTexture)]) {
			continue;
		}
		XCTAssertEqual(texture.pixelFormat, (MTLPixelFormat)formats[format].unsignedIntegerValue, @"%@", format);
		XCTAssertEqual(texture.width, 64u);
	}
}

- (void)testAnImageOutputOfAnUnmappedFormatStaysAPixelBuffer
{
	NFKCoreMLBackend *backend = [NFKCoreMLBackend backendWithModelURL:nil];
	MLFeatureValue *image = [self imageOfFormat:kCVPixelFormatType_32ARGB];
	XCTAssertEqual([backend objectForFeatureValue:image], (__bridge id)image.imageBufferValue);
}

#pragma mark Helpers

- (MLFeatureValue *)imageOfFormat:(OSType)format
{
	CVPixelBufferRef buffer = NULL;
	NSDictionary *attributes = @{ (__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{} };
	CVReturn status = CVPixelBufferCreate(kCFAllocatorDefault, 64, 16, format, (__bridge CFDictionaryRef)attributes, &buffer);
	XCTAssertEqual(status, kCVReturnSuccess);
	MLFeatureValue *image = [MLFeatureValue featureValueWithPixelBuffer:buffer];
	CVPixelBufferRelease(buffer);
	return image;
}

@end
