//
//  NFKVisionSupport.m
//  InferKit
//

#import "NFKVisionSupport.h"
#import "NFKInferenceRequest.h"
#import "NFKImageCoding.h"
#import "NFKErrors.h"

@implementation NFKVisionSupport

+ (nullable CGImageRef)imageForRequest:(NFKInferenceRequest *)request
								   key:(NSString *)key
								 error:(NSError **)error
{
	id value = [request inputForKey:key];
	if (value == nil) {
		NSString *reason = [NSString stringWithFormat:@"the request carries no image under %@", key];
		[self failWithError:error code:kNFKError_InferenceMissingInput reason:reason];
		return NULL;
	}
	CGImageRef image = [NFKImageCoding CGImageForImage:value];
	if (image == NULL) {
		NSString *reason = [NSString stringWithFormat:@"the image under %@ is not a CGImage, a BGRA, RGBA, or 8-bit 4:2:0 CVPixelBuffer, or a BGRA/RGBA texture", key];
		[self failWithError:error code:kNFKError_InferenceMissingInput reason:reason];
		return NULL;
	}
	return image;
}

+ (BOOL)performRequests:(NSArray<VNRequest *> *)requests
				onImage:(CGImageRef)image
				handler:(VNImageRequestHandler * _Nullable * _Nullable)outHandler
				  error:(NSError **)error
{
	VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithCGImage:image options:@{}];
	NSError *visionError = nil;
	if (![handler performRequests:requests error:&visionError]) {
		NSString *reason = visionError.localizedDescription ?: @"the Vision request failed";
		return [self failWithError:error code:kNFKError_InferenceBackendFailure reason:reason];
	}
	if (outHandler != NULL) {
		*outHandler = handler;
	}
	return YES;
}

+ (CGRect)contractRect:(CGRect)rect
{
	return CGRectMake(rect.origin.x, 1.0 - (rect.origin.y + rect.size.height), rect.size.width, rect.size.height);
}

+ (CGPoint)contractPoint:(CGPoint)point
{
	return CGPointMake(point.x, 1.0 - point.y);
}

+ (simd_float3)contractParabola:(simd_float3)coefficients
{
	return simd_make_float3(-coefficients[0], -coefficients[1], 1.0f - coefficients[2]);
}

// With F(h) the flip y -> h - y, the contract's transform is F(destinationHeight) * T * F(sourceHeight).
+ (CGAffineTransform)contractTransform:(CGAffineTransform)transform
						  sourceHeight:(CGFloat)sourceHeight
					 destinationHeight:(CGFloat)destinationHeight
{
	return CGAffineTransformMake(transform.a, -transform.b, -transform.c, transform.d,
								 transform.tx + transform.c * sourceHeight,
								 destinationHeight - transform.d * sourceHeight - transform.ty);
}

+ (matrix_float3x3)contractWarp:(matrix_float3x3)warp
				   sourceHeight:(CGFloat)sourceHeight
			  destinationHeight:(CGFloat)destinationHeight
{
	matrix_float3x3 sourceFlip = simd_matrix(simd_make_float3(1, 0, 0), simd_make_float3(0, -1, 0),
											 simd_make_float3(0, (float)sourceHeight, 1));
	matrix_float3x3 destinationFlip = simd_matrix(simd_make_float3(1, 0, 0), simd_make_float3(0, -1, 0),
												  simd_make_float3(0, (float)destinationHeight, 1));
	return simd_mul(destinationFlip, simd_mul(warp, sourceFlip));
}

+ (BOOL)failWithError:(NSError **)error code:(NSInteger)code reason:(NSString *)reason
{
	if (error != NULL) {
		*error = [NSError errorWithDomain:NFKInferenceErrorDomain
									 code:code
								 userInfo:@{ NSLocalizedDescriptionKey: reason }];
	}
	return NO;
}

@end
