//
//  NFKVisionRegistrationBackend.m
//  InferKit
//

#import "NFKVisionRegistrationBackend.h"
#import "NFKVisionSupport.h"
#import "NFKImageCoding.h"
#import "NFKInferenceKeys.h"
#import "NFKErrors.h"
#import <Vision/Vision.h>
#import <simd/simd.h>

@implementation NFKVisionRegistrationBackend

+ (instancetype)backend
{
	return [[self alloc] init];
}

+ (instancetype)backendWithKind:(NFKVisionRegistrationKind)kind
{
	NFKVisionRegistrationBackend *backend = [[self alloc] init];
	backend.kind = kind;
	return backend;
}

- (BOOL)isReady
{
	return YES;
}

- (NSString *)backendIdentifier
{
	return @"vision-registration";
}

- (NSSet<NSString *> *)supportedInputKeys
{
	return [NSSet setWithObject:NFKInputImages];
}

- (NSSet<NSString *> *)supportedOutputKeys
{
	return [NSSet setWithObject:NFKOutputStructured];
}

- (nullable NFKInferenceResult *)runInferenceForRequest:(NFKInferenceRequest *)request
												  error:(NSError **)outError
{
	NSArray *frames = [request inputForKey:NFKInputImages];
	if (![frames isKindOfClass:NSArray.class] || frames.count < 2) {
		[NFKVisionSupport failWithError:outError
								   code:kNFKError_InferenceMissingInput
								 reason:@"NFKInputImages carries the two frames, the reference one first"];
		return nil;
	}
	CGImageRef reference = [NFKImageCoding CGImageForImage:frames[0]];
	CGImageRef moving = [NFKImageCoding CGImageForImage:frames[1]];
	if (reference == NULL || moving == NULL) {
		CGImageRelease(reference);
		CGImageRelease(moving);
		[NFKVisionSupport failWithError:outError
								   code:kNFKError_InferenceMissingInput
								 reason:@"a frame is not a CGImage, a BGRA, RGBA, or 8-bit 4:2:0 CVPixelBuffer, or a BGRA/RGBA texture"];
		return nil;
	}

	// The request is built around the frame that moved and performed against the reference, which is
	// how Vision expresses "align this onto that".
	VNTargetedImageRequest *alignment = nil;
	if (self.kind == NFKVisionRegistrationKindHomographic) {
		alignment = [[VNHomographicImageRegistrationRequest alloc] initWithTargetedCGImage:moving options:@{}];
	} else {
		alignment = [[VNTranslationalImageRegistrationRequest alloc] initWithTargetedCGImage:moving options:@{}];
	}

	BOOL ran = [NFKVisionSupport performRequests:@[ alignment ] onImage:reference handler:NULL error:outError];
	CGFloat referenceHeight = (CGFloat)CGImageGetHeight(reference);
	CGFloat movingHeight = (CGFloat)CGImageGetHeight(moving);
	CGImageRelease(reference);
	CGImageRelease(moving);
	if (!ran) {
		return nil;
	}
	NSDictionary<NSString *, id> *found = [self alignmentFrom:alignment movingHeight:movingHeight referenceHeight:referenceHeight];
	return [NFKInferenceResult resultWithOutputs:@{ NFKOutputStructured: found }];
}

// Vision solves in pixels with the origin at the lower left, where a positive y is up (measured: a
// frame whose content moved up reports a negative ty). The contract's pixels start at the top left.
- (NSDictionary<NSString *, id> *)alignmentFrom:(VNTargetedImageRequest *)alignment
								   movingHeight:(CGFloat)movingHeight
								referenceHeight:(CGFloat)referenceHeight
{
	id observation = alignment.results.firstObject;
	if ([observation isKindOfClass:VNImageTranslationAlignmentObservation.class]) {
		CGAffineTransform transform =
			[NFKVisionSupport contractTransform:((VNImageTranslationAlignmentObservation *)observation).alignmentTransform
								   sourceHeight:movingHeight
							  destinationHeight:referenceHeight];
		return @{ @"transform": @[ @(transform.a), @(transform.b), @(transform.c),
								   @(transform.d), @(transform.tx), @(transform.ty) ] };
	}
	if ([observation isKindOfClass:VNImageHomographicAlignmentObservation.class]) {
		matrix_float3x3 warp = [NFKVisionSupport contractWarp:((VNImageHomographicAlignmentObservation *)observation).warpTransform
												 sourceHeight:movingHeight
											destinationHeight:referenceHeight];
		NSMutableArray<NSNumber *> *numbers = [NSMutableArray arrayWithCapacity:9];
		for (int row = 0; row < 3; row++) {
			for (int column = 0; column < 3; column++) {
				[numbers addObject:@(warp.columns[column][row])];
			}
		}
		return @{ @"warpTransform": numbers };
	}
	return @{};
}

@end
