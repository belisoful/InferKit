//
//  NFKMLMultiArray.m
//  InferKit
//

#import "NFKMLMultiArray.h"

MLMultiArray * _Nullable NFKMultiArrayFromInterleaved(const float *interleaved,
													  NFKTensorSpec spec,
													  NSError * _Nullable * _Nullable error)
{
	NSArray<NSNumber *> *shape;
	if (spec.layout == NFKTensorLayoutHWC) {
		shape = @[ @1, @(spec.height), @(spec.width), @(spec.channelCount) ];
	} else {
		shape = @[ @1, @(spec.channelCount), @(spec.height), @(spec.width) ];
	}

	MLMultiArray *array = [[MLMultiArray alloc] initWithShape:shape
													dataType:MLMultiArrayDataTypeFloat32
													   error:error];
	if (array == nil) {
		return nil;
	}
	// A freshly created MLMultiArray is contiguous, so its memory order matches the planar buffer
	// NFKTensorConversion writes for the same layout.
	NFKInterleavedToTensor(interleaved, (float *)array.dataPointer, spec);
	return array;
}

/*! Whether the array holds the spec's three dimensions in its layout's order, under any number of
	leading dimensions of one. */
static BOOL NFKMultiArrayHasSpecShape(MLMultiArray *array, NFKTensorSpec spec)
{
	NSArray<NSNumber *> *shape = array.shape;
	if (shape.count < 3 || array.strides.count != shape.count) {
		return NO;
	}
	NSUInteger leading = shape.count - 3;
	for (NSUInteger axis = 0; axis < leading; axis++) {
		if (shape[axis].integerValue != 1) {
			return NO;
		}
	}
	NSUInteger expected[3] = { spec.channelCount, spec.height, spec.width };
	if (spec.layout == NFKTensorLayoutHWC) {
		expected[0] = spec.height;
		expected[1] = spec.width;
		expected[2] = spec.channelCount;
	}
	for (NSUInteger axis = 0; axis < 3; axis++) {
		if (shape[leading + axis].integerValue <= 0 || shape[leading + axis].unsignedIntegerValue != expected[axis]) {
			return NO;
		}
	}
	return YES;
}

BOOL NFKInterleavedFromMultiArray(MLMultiArray *array, float *interleaved, NFKTensorSpec spec)
{
	if (array.dataType != MLMultiArrayDataTypeFloat32 || !NFKMultiArrayHasSpecShape(array, spec)) {
		return NO;
	}
	NSArray<NSNumber *> *shape = array.shape;
	NSArray<NSNumber *> *strides = array.strides;
	NSUInteger leading = shape.count - 3;
	NSInteger counts[3];
	NSInteger steps[3];
	for (NSUInteger axis = 0; axis < 3; axis++) {
		counts[axis] = shape[leading + axis].integerValue;
		steps[axis] = strides[leading + axis].integerValue;
	}
	const float *elements = (const float *)array.dataPointer;
	if (steps[2] == 1 && steps[1] == counts[2] && steps[0] == counts[1] * counts[2]) {
		NFKTensorToInterleaved(elements, interleaved, spec);
		return YES;
	}

	// A model output can be a view whose rows are padded or whose axes are stepped, so its memory
	// order is not the packed order NFKTensorToInterleaved reads. The elements are gathered by stride.
	NSMutableData *packed = [NSMutableData dataWithLength:NFKTensorElementCount(spec) * sizeof(float)];
	float *destination = packed.mutableBytes;
	for (NSInteger first = 0; first < counts[0]; first++) {
		for (NSInteger second = 0; second < counts[1]; second++) {
			const float *row = elements + first * steps[0] + second * steps[1];
			for (NSInteger third = 0; third < counts[2]; third++) {
				*destination++ = row[third * steps[2]];
			}
		}
	}
	NFKTensorToInterleaved(packed.bytes, interleaved, spec);
	return YES;
}
