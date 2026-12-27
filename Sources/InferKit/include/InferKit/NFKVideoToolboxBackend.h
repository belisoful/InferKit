//
//  NFKVideoToolboxBackend.h
//  InferKit
//

#ifndef NFKVideoToolboxBackend_h
#define NFKVideoToolboxBackend_h

#import <Foundation/Foundation.h>
#import "NFKInferenceBackend.h"

NS_ASSUME_NONNULL_BEGIN

/*!
	@enum       NFKVideoToolboxTask
	@abstract   Which frame processor the backend runs.
	@constant   NFKVideoToolboxTaskSuperResolution  Upscales one frame by scaleFactor (macOS 26,
				iOS 26).
	@constant   NFKVideoToolboxTaskFrameInterpolation  Synthesizes a frame between two (macOS 26,
				iOS 26, tvOS 26).
	@constant   NFKVideoToolboxTaskOpticalFlow  Estimates motion between two frames (macOS 15.4,
				iOS 26).
	@constant   NFKVideoToolboxTaskMotionBlur  Blurs a frame along the motion around it (macOS 15.4,
				iOS 26).
	@constant   NFKVideoToolboxTaskTemporalNoiseFilter  Denoises a frame from the frames before it
				(macOS 26, iOS 26).
*/
typedef NS_ENUM(NSInteger, NFKVideoToolboxTask) {
	NFKVideoToolboxTaskSuperResolution		= 0,
	NFKVideoToolboxTaskFrameInterpolation	= 1,
	NFKVideoToolboxTaskOpticalFlow			= 2,
	NFKVideoToolboxTaskMotionBlur			= 3,
	NFKVideoToolboxTaskTemporalNoiseFilter	= 4,
};

/*! The blur a motion-blur run applies (NSNumber, 1 to 100), overriding motionBlurStrength for one
	request. Introduced in InferKit 0.4.0. */
extern NSString * const NFKVideoToolboxParameterMotionBlurStrength;

/*! How much noise a temporal-noise-filter run removes (NSNumber, 0 to 1), overriding
	noiseFilterStrength for one request. Introduced in InferKit 0.4.0. */
extern NSString * const NFKVideoToolboxParameterNoiseFilterStrength;

/*!
	@class      NFKVideoToolboxBackend
	@abstract   Runs Apple's neural video processors: upscaling, frame interpolation, optical flow.
	@discussion VideoToolbox performs on Apple silicon what the MLX video models perform on chosen
				weights, with no download. The backend puts all three behind the contract.

				Upscaling reads NFKInputImage and returns the larger frame under NFKOutputImage.
				Interpolation and flow read two frames under NFKInputImages, previous first, and
				return one frame under NFKOutputImage: the synthesized frame, or the motion field.
				Interpolation places its frame by NFKParameterTimestep:
				- absent → the middle frame, from the low-latency interpolator, the fastest path;
				- between 0 and 1 → the frame at that point, from the frame rate converter, which takes
				  any point and any frame size the processor allows. tvOS has only the low-latency
				  interpolator, which rounds the point to the nearest eighth;
				- 0 or below → the first frame, and 1 or above → the second.
				Every processor reads a pixel format of its own, so a frame is converted on
				the way in and the result is converted back to BGRA. A flow field comes back at the
				processor's own resolution, which is smaller than the frame, so a caller scales it.

				Motion blur reads frames in presentation order under NFKInputImages: two frames blur
				the second one along the motion from the first, and three blur the middle one along
				the motion on both sides. The processor estimates that motion itself.

				The temporal noise filter reads frames in presentation order under NFKInputImages and
				denoises the last one, taking the frames before it as references in that same order,
				as many as the processor accepts. One frame alone is denoised without references.

				The flow field is packed the way NFKMLXRAFT packs it, so a caller reads either
				engine the same way: red and green carry the horizontal and vertical components as
				`0.5 + component / (2 * flowScale)`, mid-gray is no motion, and blue is zero. Decode
				a channel with `(value - 0.5) * 2 * flowScale`.

				Every processor needs Apple silicon and a recent OS, and upscaling needs a model the
				system downloads once. isReady reports whether the configured task can run here, and
				prepare() starts that download and reports what it is waiting for, so a pending model
				is a backend that is not ready rather than a run that fails. The Simulator carries no
				processor: its SDK declares none of their configurations, so every task reports
				isReady NO there and a run reports kNFKError_InferenceUnsupported. tvOS carries
				interpolation alone. A frame must be a size the processor accepts, and a source in an
				unsupported pixel format is refused by name rather than silently converted.

				Real-ESRGAN, SwinIR, and HAT are the alternatives for upscaling a still on chosen
				weights, RIFE for interpolation, RAFT for flow, and NAFNet for denoising a still.
				Nothing in the toolkit synthesizes motion blur. Introduced in InferKit 0.4.0.
*/
@interface NFKVideoToolboxBackend : NSObject <NFKInferenceBackend>

/*! Which processor runs. Upscaling by default. */
@property (nonatomic) NFKVideoToolboxTask task;

/*! The upscaling factor. 0 by default, which takes the smallest factor the machine offers; a
	factor it does not offer is refused by name. Other tasks ignore it. */
@property (nonatomic) NSInteger scaleFactor;

/*! The pixel range a packed flow channel covers, in pixels. 32 by default, as NFKMLXRAFT uses. */
@property (nonatomic) double flowScale;

/*! How much blur a motion-blur run applies, 1 to 100. 50 by default, which is the processor's own
	default. NFKVideoToolboxParameterMotionBlurStrength overrides it for one request. Other tasks
	ignore it. Introduced in InferKit 0.4.0. */
@property (nonatomic) NSInteger motionBlurStrength;

/*! How much noise a temporal-noise-filter run removes, 0 to 1. 0.5 by default.
	NFKVideoToolboxParameterNoiseFilterStrength overrides it for one request. Other tasks ignore it.
	Introduced in InferKit 0.4.0. */
@property (nonatomic) double noiseFilterStrength;

/*! How long the frame rate converter's session stays open after its last run, in seconds. 30 by default.
	Starting a session costs more than a run, so successive runs at one frame size share one; a run at
	another size opens a new one. Runs answer one at a time and as a fresh session would. 0 ends the session
	after each run. Introduced in InferKit 0.4.0. */
@property (nonatomic) NSTimeInterval converterIdleTimeout;

+ (instancetype)backend;

/*! A backend for one task. */
+ (instancetype)backendWithTask:(NFKVideoToolboxTask)task;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKVideoToolboxBackend_h */
