//
//  NFKVisionSupport.h
//  InferKit
//
//  Private: the plumbing every Vision-framework backend repeats. Reading the request's image,
//  running requests against it, and turning Vision's geometry into the contract's.
//

#ifndef NFKVisionSupport_h
#define NFKVisionSupport_h

#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Vision/Vision.h>
#import <simd/simd.h>

@class NFKInferenceRequest;

NS_ASSUME_NONNULL_BEGIN

@interface NFKVisionSupport : NSObject

- (instancetype)init NS_UNAVAILABLE;

/*! The request's image for a key, as a CGImage, or NULL with kNFKError_InferenceMissingInput. */
+ (nullable CGImageRef)imageForRequest:(NFKInferenceRequest *)request
								   key:(NSString *)key
								 error:(NSError **)error CF_RETURNS_RETAINED;

/*! Runs the Vision requests against the image, reporting a failure as kNFKError_InferenceBackendFailure.
	The handler is passed back because an instance-mask observation needs it to produce its mask. */
+ (BOOL)performRequests:(NSArray<VNRequest *> *)requests
				onImage:(CGImageRef)image
				handler:(VNImageRequestHandler * _Nullable * _Nullable)outHandler
				  error:(NSError **)error;

/*! Vision normalizes with the origin at the lower left; the contract puts it at the top left. */
+ (CGRect)contractRect:(CGRect)rect;

/*! The point counterpart of contractRect:. */
+ (CGPoint)contractPoint:(CGPoint)point;

/*! The parabola y = a*x^2 + b*x + c through Vision's normalized points, as the parabola through the
	same points after contractPoint:. Flipping y to 1 - y gives -a, -b, and 1 - c. */
+ (simd_float3)contractParabola:(simd_float3)coefficients;

/*! A transform between two images in Vision's pixel space, origin at the lower left, as the same
	transform in the contract's pixel space, origin at the top left. The transform maps a point of an
	image sourceHeight pixels tall to a point of an image destinationHeight pixels tall. */
+ (CGAffineTransform)contractTransform:(CGAffineTransform)transform
						  sourceHeight:(CGFloat)sourceHeight
					 destinationHeight:(CGFloat)destinationHeight;

/*! The homography counterpart of contractTransform:sourceHeight:destinationHeight:. */
+ (matrix_float3x3)contractWarp:(matrix_float3x3)warp
				   sourceHeight:(CGFloat)sourceHeight
			  destinationHeight:(CGFloat)destinationHeight;

/*! Fails with a code from NFKErrors.h and a reason, and returns NO so a caller can `return` it. */
+ (BOOL)failWithError:(NSError **)error code:(NSInteger)code reason:(NSString *)reason;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKVisionSupport_h */
