//
//  NFKMLMultiArrayTests.m
//  InferKitTests
//

#import <XCTest/XCTest.h>
#import <InferKit/NFKMLMultiArray.h>
#import <InferKit/NFKTensorConversion.h>
#import <CoreML/CoreML.h>

@interface NFKMLMultiArrayTests : XCTestCase
@end

@implementation NFKMLMultiArrayTests

static void FillSampleImage(float *rgba)
{
	float values[16] = {
		0.1f, 0.2f, 0.3f, 1.0f,   0.4f, 0.5f, 0.6f, 1.0f,
		0.7f, 0.8f, 0.9f, 1.0f,   0.15f, 0.25f, 0.35f, 1.0f,
	};
	memcpy(rgba, values, sizeof(values));
}

- (void)testCHWMultiArrayHasTheRightShapeAndPlanarValues
{
	float rgba[16];
	FillSampleImage(rgba);
	NFKTensorSpec spec = NFKTensorSpecMake(2, 2, 3);

	NSError *error = nil;
	MLMultiArray *array = NFKMultiArrayFromInterleaved(rgba, spec, &error);
	XCTAssertNil(error);
	XCTAssertNotNil(array);
	XCTAssertEqualObjects(array.shape, (@[@1, @3, @2, @2]));
	XCTAssertEqual(array.dataType, MLMultiArrayDataTypeFloat32);

	const float *data = (const float *)array.dataPointer;
	// R plane first: 0.1, 0.4, 0.7, 0.15
	XCTAssertEqualWithAccuracy(data[0], 0.1f, 1e-6);
	XCTAssertEqualWithAccuracy(data[1], 0.4f, 1e-6);
	// G plane starts at index 4
	XCTAssertEqualWithAccuracy(data[4], 0.2f, 1e-6);
	// B plane starts at index 8
	XCTAssertEqualWithAccuracy(data[8], 0.3f, 1e-6);
}

- (void)testHWCMultiArrayShape
{
	float rgba[16];
	FillSampleImage(rgba);
	NFKTensorSpec spec = NFKTensorSpecMake(2, 2, 3);
	spec.layout = NFKTensorLayoutHWC;

	MLMultiArray *array = NFKMultiArrayFromInterleaved(rgba, spec, NULL);
	XCTAssertEqualObjects(array.shape, (@[@1, @2, @2, @3]));
	const float *data = (const float *)array.dataPointer;
	// First pixel R,G,B contiguous
	XCTAssertEqualWithAccuracy(data[0], 0.1f, 1e-6);
	XCTAssertEqualWithAccuracy(data[1], 0.2f, 1e-6);
	XCTAssertEqualWithAccuracy(data[2], 0.3f, 1e-6);
}

- (void)testRoundTripThroughAMultiArrayRestoresTheImage
{
	float rgba[16];
	FillSampleImage(rgba);
	NFKTensorSpec spec = NFKTensorSpecMake(2, 2, 3);
	spec.mean[0] = spec.mean[1] = spec.mean[2] = 0.5f;
	spec.scale[0] = spec.scale[1] = spec.scale[2] = 2.0f;

	MLMultiArray *array = NFKMultiArrayFromInterleaved(rgba, spec, NULL);
	float restored[16];
	XCTAssertTrue(NFKInterleavedFromMultiArray(array, restored, spec));

	for (int i = 0; i < 4; i++) {
		XCTAssertEqualWithAccuracy(restored[i * 4 + 0], rgba[i * 4 + 0], 1e-5);
		XCTAssertEqualWithAccuracy(restored[i * 4 + 1], rgba[i * 4 + 1], 1e-5);
		XCTAssertEqualWithAccuracy(restored[i * 4 + 2], rgba[i * 4 + 2], 1e-5);
		XCTAssertEqualWithAccuracy(restored[i * 4 + 3], 1.0f, 1e-6);
	}
}


- (void)testAnArrayOfAnotherShapeIsRefusedAndNothingIsWritten
{
	float rgba[16];
	FillSampleImage(rgba);
	MLMultiArray *small = NFKMultiArrayFromInterleaved(rgba, NFKTensorSpecMake(2, 2, 3), NULL);

	float restored[64];
	for (int index = 0; index < 64; index++) {
		restored[index] = -7.0f;
	}
	XCTAssertFalse(NFKInterleavedFromMultiArray(small, restored, NFKTensorSpecMake(4, 4, 3)), @"a 2 by 2 array is not a 4 by 4 image");
	NFKTensorSpec channelsLast = NFKTensorSpecMake(2, 2, 3);
	channelsLast.layout = NFKTensorLayoutHWC;
	XCTAssertFalse(NFKInterleavedFromMultiArray(small, restored, channelsLast), @"[1, 3, 2, 2] is not [1, 2, 2, 3]");
	for (int index = 0; index < 64; index++) {
		XCTAssertEqual(restored[index], -7.0f, @"index %d", index);
	}
}

- (void)testAPaddedViewReadsByItsStrides
{
	float rgba[16];
	FillSampleImage(rgba);
	NFKTensorSpec spec = NFKTensorSpecMake(2, 2, 3);
	MLMultiArray *packed = NFKMultiArrayFromInterleaved(rgba, spec, NULL);

	// The same twelve values with each row of two stored in four slots and each plane in twelve.
	NSArray<NSNumber *> *strides = @[ @36, @12, @4, @1 ];
	NSMutableData *storage = [NSMutableData dataWithLength:36 * sizeof(float)];
	float *slots = storage.mutableBytes;
	for (int index = 0; index < 36; index++) {
		slots[index] = -99.0f;
	}
	const float *values = (const float *)packed.dataPointer;
	for (int channel = 0; channel < 3; channel++) {
		for (int row = 0; row < 2; row++) {
			for (int column = 0; column < 2; column++) {
				slots[channel * 12 + row * 4 + column] = values[channel * 4 + row * 2 + column];
			}
		}
	}
	NSError *error = nil;
	MLMultiArray *view = [[MLMultiArray alloc] initWithDataPointer:slots shape:packed.shape dataType:MLMultiArrayDataTypeFloat32
														   strides:strides deallocator:nil error:&error];
	XCTAssertNotNil(view, @"%@", error);

	float restored[16];
	XCTAssertTrue(NFKInterleavedFromMultiArray(view, restored, spec));
	for (int index = 0; index < 16; index++) {
		XCTAssertEqualWithAccuracy(restored[index], rgba[index], 1e-6, @"index %d", index);
	}
}

- (void)testAnArrayWithoutABatchDimensionIsRead
{
	float rgba[16];
	FillSampleImage(rgba);
	NFKTensorSpec spec = NFKTensorSpecMake(2, 2, 3);
	MLMultiArray *packed = NFKMultiArrayFromInterleaved(rgba, spec, NULL);
	NSError *error = nil;
	MLMultiArray *unbatched = [[MLMultiArray alloc] initWithDataPointer:packed.dataPointer shape:(@[ @3, @2, @2 ])
															   dataType:MLMultiArrayDataTypeFloat32 strides:(@[ @4, @2, @1 ])
															deallocator:nil error:&error];
	XCTAssertNotNil(unbatched, @"%@", error);
	float restored[16];
	XCTAssertTrue(NFKInterleavedFromMultiArray(unbatched, restored, spec));
	XCTAssertEqualWithAccuracy(restored[5], rgba[5], 1e-6);
}

@end
