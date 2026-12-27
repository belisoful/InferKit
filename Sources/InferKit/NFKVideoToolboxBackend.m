//
//  NFKVideoToolboxBackend.m
//  InferKit
//

#import "NFKVideoToolboxBackend.h"
#import "NFKInferenceKeys.h"
#import "NFKInferenceRequest.h"
#import "NFKInferenceResult.h"
#import "NFKImageCoding.h"
#import "NFKErrors.h"
#import <CoreVideo/CoreVideo.h>
#import <VideoToolbox/VideoToolbox.h>

// The frame processors are unavailable on tvOS except interpolation, and the Simulator SDK has none
// of them: every VTFrameProcessor_*.h wraps its contents in `#if ! TARGET_OS_SIMULATOR`, so each
// configuration and parameters class is absent there while VTFrameProcessor and
// VTFrameProcessorFrame remain. Every processor also postdates the core's floor, so each path is
// both compiled out where the names do not exist and checked at run time where they do.
#if TARGET_OS_SIMULATOR
	#define NFK_VT_HAS_SUPER_RESOLUTION 0
	#define NFK_VT_HAS_FRAME_INTERPOLATION 0
	#define NFK_VT_HAS_OPTICAL_FLOW 0
	#define NFK_VT_HAS_FRAME_RATE_CONVERSION 0
	#define NFK_VT_HAS_MOTION_BLUR 0
	#define NFK_VT_HAS_NOISE_FILTER 0
#elif TARGET_OS_TV
	#define NFK_VT_HAS_SUPER_RESOLUTION 0
	#define NFK_VT_HAS_FRAME_INTERPOLATION 1
	#define NFK_VT_HAS_OPTICAL_FLOW 0
	#define NFK_VT_HAS_FRAME_RATE_CONVERSION 0
	#define NFK_VT_HAS_MOTION_BLUR 0
	#define NFK_VT_HAS_NOISE_FILTER 0
#else
	#define NFK_VT_HAS_SUPER_RESOLUTION 1
	#define NFK_VT_HAS_FRAME_INTERPOLATION 1
	#define NFK_VT_HAS_OPTICAL_FLOW 1
	#define NFK_VT_HAS_FRAME_RATE_CONVERSION 1
	#define NFK_VT_HAS_MOTION_BLUR 1
	#define NFK_VT_HAS_NOISE_FILTER 1
#endif

NSString * const NFKVideoToolboxParameterMotionBlurStrength = @"NFKVideoToolboxMotionBlurStrength";
NSString * const NFKVideoToolboxParameterNoiseFilterStrength = @"NFKVideoToolboxNoiseFilterStrength";

@interface NFKVideoToolboxBackend ()
/*! The frame rate converter's held session and its configuration, read and written on converterLock. */
@property (nonatomic, strong, nullable) id converter;
@property (nonatomic, strong, nullable) id converterConfiguration;
@property (nonatomic, readonly) NSObject *converterLock;
/*! Counts the converter's runs, so an idle release scheduled before the last run stands down. */
@property (nonatomic) NSUInteger converterUseCount;
@end

@implementation NFKVideoToolboxBackend

+ (instancetype)backend
{
	return [[self alloc] init];
}

+ (instancetype)backendWithTask:(NFKVideoToolboxTask)task
{
	NFKVideoToolboxBackend *backend = [[self alloc] init];
	backend.task = task;
	return backend;
}

- (instancetype)init
{
	self = [super init];
	if (self != nil) {
		_scaleFactor = 0;
		_flowScale = 32.0;
		_motionBlurStrength = 50;
		_noiseFilterStrength = 0.5;
		_converterIdleTimeout = 30.0;
		_converterLock = [[NSObject alloc] init];
	}
	return self;
}

#if NFK_VT_HAS_FRAME_RATE_CONVERSION
- (void)dealloc
{
	[self endConverterSession];
}
#endif

- (NSString *)backendIdentifier
{
	return @"videotoolbox";
}

- (NSSet<NSString *> *)supportedInputKeys
{
	if (self.task == NFKVideoToolboxTaskSuperResolution) {
		return [NSSet setWithObject:NFKInputImage];
	}
	return [NSSet setWithObject:NFKInputImages];
}

- (NSSet<NSString *> *)supportedOutputKeys
{
	return [NSSet setWithObject:NFKOutputImage];
}

- (NSSet<NSString *> *)supportedParameterKeys
{
	switch (self.task) {
		case NFKVideoToolboxTaskFrameInterpolation:
			return [NSSet setWithObject:NFKParameterTimestep];
		case NFKVideoToolboxTaskMotionBlur:
			return [NSSet setWithObject:NFKVideoToolboxParameterMotionBlurStrength];
		case NFKVideoToolboxTaskTemporalNoiseFilter:
			return [NSSet setWithObject:NFKVideoToolboxParameterNoiseFilterStrength];
		default:
			return [NSSet set];
	}
}

- (BOOL)isReady
{
	switch (self.task) {
		case NFKVideoToolboxTaskSuperResolution:
#if NFK_VT_HAS_SUPER_RESOLUTION
			if (@available(macOS 26.0, iOS 26.0, *)) {
				return VTSuperResolutionScalerConfiguration.isSupported;
			}
#endif
			return NO;
		case NFKVideoToolboxTaskFrameInterpolation:
#if NFK_VT_HAS_FRAME_INTERPOLATION
			if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, *)) {
				return VTLowLatencyFrameInterpolationConfiguration.isSupported;
			}
#endif
			return NO;
		case NFKVideoToolboxTaskOpticalFlow:
#if NFK_VT_HAS_OPTICAL_FLOW
			if (@available(macOS 15.4, iOS 26.0, *)) {
				return VTOpticalFlowConfiguration.isSupported;
			}
#endif
			return NO;
		case NFKVideoToolboxTaskMotionBlur:
#if NFK_VT_HAS_MOTION_BLUR
			if (@available(macOS 15.4, iOS 26.0, *)) {
				return VTMotionBlurConfiguration.isSupported;
			}
#endif
			return NO;
		case NFKVideoToolboxTaskTemporalNoiseFilter:
#if NFK_VT_HAS_NOISE_FILTER
			if (@available(macOS 26.0, iOS 26.0, *)) {
				return VTTemporalNoiseFilterConfiguration.isSupported;
			}
#endif
			return NO;
	}
	return NO;
}

// Upscaling runs a model the system downloads once. Asking for it here, rather than at the first
// run, is what keeps a pending download out of the request path.
- (BOOL)prepareWithError:(NSError **)outError
{
	if (![self isReady]) {
		return [self failWithError:outError
							  code:kNFKError_InferenceUnsupported
							reason:@"this frame processor does not run on this machine or this OS"];
	}
#if NFK_VT_HAS_SUPER_RESOLUTION
	if (self.task == NFKVideoToolboxTaskSuperResolution) {
		if (@available(macOS 26.0, iOS 26.0, *)) {
			NSInteger factor = [self resolvedScaleFactorWithError:outError];
			if (factor == 0) {
				return NO;
			}
			VTSuperResolutionScalerConfiguration *configuration = [self superResolutionConfigurationForWidth:1920
																									  height:1080
																								 scaleFactor:factor];
			if (configuration == nil) {
				return [self failWithError:outError
									  code:kNFKError_InferenceUnsupported
									reason:@"the upscaler rejected a nominal 1920 by 1080 configuration"];
			}
			if (configuration.configurationModelStatus == VTSuperResolutionScalerConfigurationModelStatusReady) {
				return YES;
			}
			if (configuration.configurationModelStatus == VTSuperResolutionScalerConfigurationModelStatusDownloadRequired) {
				[configuration downloadConfigurationModelWithCompletionHandler:^(NSError * _Nullable error) { (void)error; }];
			}
			NSString *reason = [NSString stringWithFormat:@"the upscaling model is still downloading (%.0f%% available)",
								configuration.configurationModelPercentageAvailable * 100.0];
			return [self failWithError:outError code:kNFKError_InferenceNotReady reason:reason];
		}
	}
#endif
	return YES;
}

- (nullable NFKInferenceResult *)runInferenceForRequest:(NFKInferenceRequest *)request
												  error:(NSError **)outError
{
	if (![self isReady]) {
		[self failWithError:outError
					   code:kNFKError_InferenceUnsupported
					 reason:@"this frame processor does not run on this machine or this OS"];
		return nil;
	}

	switch (self.task) {
		case NFKVideoToolboxTaskSuperResolution:
			return [self runSuperResolutionForRequest:request error:outError];
		case NFKVideoToolboxTaskFrameInterpolation:
			return [self runInterpolationForRequest:request error:outError];
		case NFKVideoToolboxTaskOpticalFlow:
			return [self runOpticalFlowForRequest:request error:outError];
		case NFKVideoToolboxTaskMotionBlur:
			return [self runMotionBlurForRequest:request error:outError];
		case NFKVideoToolboxTaskTemporalNoiseFilter:
			return [self runNoiseFilterForRequest:request error:outError];
	}
	[self failWithError:outError code:kNFKError_InferenceUnsupported reason:@"unknown frame-processor task"];
	return nil;
}

#pragma mark Tasks

- (nullable NFKInferenceResult *)runSuperResolutionForRequest:(NFKInferenceRequest *)request
														error:(NSError **)outError
{
#if NFK_VT_HAS_SUPER_RESOLUTION
	if (@available(macOS 26.0, iOS 26.0, *)) {
		CVPixelBufferRef source = [self sourceBufferForRequest:request key:NFKInputImage error:outError];
		if (source == NULL) {
			return nil;
		}
		NSInteger factor = [self resolvedScaleFactorWithError:outError];
		if (factor == 0) {
			CVPixelBufferRelease(source);
			return nil;
		}

		VTSuperResolutionScalerConfiguration *configuration =
			[self superResolutionConfigurationForWidth:(NSInteger)CVPixelBufferGetWidth(source)
												height:(NSInteger)CVPixelBufferGetHeight(source)
										   scaleFactor:factor];
		if (configuration == nil) {
			CVPixelBufferRelease(source);
			[self failWithError:outError
						   code:kNFKError_InferenceUnsupported
						 reason:@"the upscaler does not take this frame size"];
			return nil;
		}
		if (configuration.configurationModelStatus != VTSuperResolutionScalerConfigurationModelStatusReady) {
			CVPixelBufferRelease(source);
			[self failWithError:outError
						   code:kNFKError_InferenceNotReady
						 reason:@"the upscaling model is not downloaded; call prepare first"];
			return nil;
		}

		CVPixelBufferRef reading = [self buffer:source transferredToAttributes:configuration.sourcePixelBufferAttributes];
		CVPixelBufferRef destination = [self bufferMatchingAttributes:configuration.destinationPixelBufferAttributes
															 fallback:source];
		VTFrameProcessorFrame *sourceFrame = [self frameWithBuffer:reading];
		VTFrameProcessorFrame *destinationFrame = [self frameWithBuffer:destination];
		if (reading == NULL || destination == NULL || sourceFrame == nil || destinationFrame == nil) {
			CVPixelBufferRelease(source);
			CVPixelBufferRelease(reading);
			CVPixelBufferRelease(destination);
			[self failWithError:outError code:kNFKError_InferenceBackendFailure reason:@"the frames could not be allocated"];
			return nil;
		}

		VTSuperResolutionScalerParameters *parameters =
			[[VTSuperResolutionScalerParameters alloc] initWithSourceFrame:sourceFrame
															 previousFrame:nil
													   previousOutputFrame:nil
															   opticalFlow:nil
															submissionMode:VTSuperResolutionScalerParametersSubmissionModeRandom
														  destinationFrame:destinationFrame];
		NFKInferenceResult *result = [self runConfiguration:configuration parameters:parameters outputs:nil error:outError];
		if (result != nil) {
			result = [self resultWithBufferConvertedToBGRA:destination error:outError];
		}
		CVPixelBufferRelease(source);
		CVPixelBufferRelease(reading);
		CVPixelBufferRelease(destination);
		return result;
	}
#endif
	[self failWithError:outError code:kNFKError_InferenceUnsupported reason:@"upscaling needs macOS 26 or iOS 26"];
	return nil;
}

- (nullable NFKInferenceResult *)runInterpolationForRequest:(NFKInferenceRequest *)request
													  error:(NSError **)outError
{
	id timestep = [request parameterForKey:NFKParameterTimestep];
	if (timestep != nil && (![timestep isKindOfClass:NSNumber.class] || !isfinite([timestep doubleValue]))) {
		[self failWithError:outError code:kNFKError_InferenceUnsupported reason:@"NFKParameterTimestep must be a finite number"];
		return nil;
	}
	CVPixelBufferRef previous = NULL;
	CVPixelBufferRef source = NULL;
	if (![self framePairForRequest:request previous:&previous source:&source error:outError]) {
		return nil;
	}
	NFKInferenceResult *result = [self interpolateFrom:previous to:source timestep:timestep error:outError];
	CVPixelBufferRelease(previous);
	CVPixelBufferRelease(source);
	return result;
}

/*! The frame at timestep between two frames, or the middle frame for a nil timestep. */
- (nullable NFKInferenceResult *)interpolateFrom:(CVPixelBufferRef)previous
											  to:(CVPixelBufferRef)source
										timestep:(nullable NSNumber *)timestep
										   error:(NSError **)outError
{
#if NFK_VT_HAS_FRAME_INTERPOLATION
	if (timestep == nil) {
		return [self interpolateAtLowLatencyFrom:previous to:source phase:0.5 error:outError];
	}
	double phase = timestep.doubleValue;
	if (phase <= 0 || phase >= 1) {
		if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, *)) {
			return [self resultWithBufferConvertedToBGRA:phase <= 0 ? previous : source error:outError];
		}
		[self failWithError:outError code:kNFKError_InferenceUnsupported reason:@"interpolation needs macOS 26, iOS 26, or tvOS 26"];
		return nil;
	}
#if NFK_VT_HAS_FRAME_RATE_CONVERSION
	if (@available(macOS 26.0, iOS 26.0, *)) {
		if (VTFrameRateConversionConfiguration.isSupported) {
			return [self convertFrameRateFrom:previous to:source phase:phase error:outError];
		}
	}
#endif
	return [self interpolateAtLowLatencyFrom:previous to:source phase:phase error:outError];
#else
	[self failWithError:outError code:kNFKError_InferenceUnsupported reason:@"interpolation needs macOS 26, iOS 26, or tvOS 26"];
	return nil;
#endif
}

#if NFK_VT_HAS_FRAME_INTERPOLATION
- (nullable NFKInferenceResult *)interpolateAtLowLatencyFrom:(CVPixelBufferRef)previous
														  to:(CVPixelBufferRef)source
													   phase:(double)phase
													   error:(NSError **)outError
{
	if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, *)) {
		VTLowLatencyFrameInterpolationConfiguration *configuration =
			[[VTLowLatencyFrameInterpolationConfiguration alloc] initWithFrameWidth:(NSInteger)CVPixelBufferGetWidth(source)
																		frameHeight:(NSInteger)CVPixelBufferGetHeight(source)
														 numberOfInterpolatedFrames:1];
		if (configuration == nil) {
			[self failWithError:outError
						   code:kNFKError_InferenceUnsupported
						 reason:@"the interpolator does not take this frame size"];
			return nil;
		}
		CVPixelBufferRef previousReading = [self buffer:previous transferredToAttributes:configuration.sourcePixelBufferAttributes];
		CVPixelBufferRef sourceReading = [self buffer:source transferredToAttributes:configuration.sourcePixelBufferAttributes];
		CVPixelBufferRef destination = [self bufferMatchingAttributes:configuration.destinationPixelBufferAttributes fallback:source];
		// The two frames must differ in presentation time, and the interpolated frame sits between.
		VTFrameProcessorFrame *previousFrame = [self frameWithBuffer:previousReading time:CMTimeMake(0, 600)];
		VTFrameProcessorFrame *sourceFrame = [self frameWithBuffer:sourceReading time:CMTimeMake(600, 600)];
		VTFrameProcessorFrame *destinationFrame = [self frameWithBuffer:destination time:CMTimeMakeWithSeconds(phase, 600000)];
		NFKInferenceResult *result = nil;
		if (previousFrame != nil && sourceFrame != nil && destinationFrame != nil) {
			VTLowLatencyFrameInterpolationParameters *parameters =
				[[VTLowLatencyFrameInterpolationParameters alloc] initWithSourceFrame:sourceFrame
																		previousFrame:previousFrame
																   interpolationPhase:@[ @(phase) ]
																	destinationFrames:@[ destinationFrame ]];
			result = [self runConfiguration:configuration parameters:parameters outputs:nil error:outError];
			if (result != nil) {
				result = [self resultWithBufferConvertedToBGRA:destination error:outError];
			}
		} else {
			[self failWithError:outError code:kNFKError_InferenceBackendFailure reason:@"the frames could not be allocated"];
		}
		CVPixelBufferRelease(previousReading);
		CVPixelBufferRelease(sourceReading);
		CVPixelBufferRelease(destination);
		return result;
	}
	[self failWithError:outError code:kNFKError_InferenceUnsupported reason:@"interpolation needs macOS 26, iOS 26, or tvOS 26"];
	return nil;
}
#endif

#if NFK_VT_HAS_FRAME_RATE_CONVERSION
- (nullable NFKInferenceResult *)convertFrameRateFrom:(CVPixelBufferRef)previous
												   to:(CVPixelBufferRef)source
												phase:(double)phase
												error:(NSError **)outError API_AVAILABLE(macos(26.0), ios(26.0))
{
	@synchronized (self.converterLock) {
		NSInteger width = (NSInteger)CVPixelBufferGetWidth(source), height = (NSInteger)CVPixelBufferGetHeight(source);
		if (![self holdConverterForWidth:width height:height error:outError]) {
			return nil;
		}
		VTFrameRateConversionConfiguration *configuration = self.converterConfiguration;
		CVPixelBufferRef previousReading = [self buffer:previous transferredToAttributes:configuration.sourcePixelBufferAttributes];
		CVPixelBufferRef sourceReading = [self buffer:source transferredToAttributes:configuration.sourcePixelBufferAttributes];
		CVPixelBufferRef destination = [self bufferMatchingAttributes:configuration.destinationPixelBufferAttributes fallback:source];
		VTFrameProcessorFrame *previousFrame = [self frameWithBuffer:previousReading time:CMTimeMake(0, 600)];
		VTFrameProcessorFrame *sourceFrame = [self frameWithBuffer:sourceReading time:CMTimeMake(600, 600)];
		VTFrameProcessorFrame *destinationFrame = [self frameWithBuffer:destination time:CMTimeMakeWithSeconds(phase, 600000)];
		NFKInferenceResult *result = nil;
		if (previousFrame != nil && sourceFrame != nil && destinationFrame != nil) {
			// Random submission clears the processor's caches, so a held session answers as a fresh one does.
			VTFrameRateConversionParameters *parameters =
				[[VTFrameRateConversionParameters alloc] initWithSourceFrame:previousFrame
																   nextFrame:sourceFrame
																 opticalFlow:nil
														  interpolationPhase:@[ @(phase) ]
															  submissionMode:VTFrameRateConversionParametersSubmissionModeRandom
														   destinationFrames:@[ destinationFrame ]];
			NSError *processError = nil;
			if ([(VTFrameProcessor *)self.converter processWithParameters:parameters error:&processError]) {
				result = [self resultWithBufferConvertedToBGRA:destination error:outError];
			} else {
				[self endConverterSession];
				[self failWithError:outError code:kNFKError_InferenceBackendFailure
							 reason:processError.localizedDescription ?: @"the frame processor failed"];
			}
		} else {
			[self failWithError:outError code:kNFKError_InferenceBackendFailure reason:@"the frames could not be allocated"];
		}
		CVPixelBufferRelease(previousReading);
		CVPixelBufferRelease(sourceReading);
		CVPixelBufferRelease(destination);
		[self scheduleConverterRelease];
		return result;
	}
}

/*! Leaves a started session for the frame size in converter, starting one when none is held or the size
	changed. Runs on the converter's lock. */
- (BOOL)holdConverterForWidth:(NSInteger)width height:(NSInteger)height error:(NSError **)outError API_AVAILABLE(macos(26.0), ios(26.0))
{
	VTFrameRateConversionConfiguration *held = self.converterConfiguration;
	if (held != nil && held.frameWidth == width && held.frameHeight == height) {
		return YES;
	}
	[self endConverterSession];
	VTFrameRateConversionConfiguration *configuration =
		[[VTFrameRateConversionConfiguration alloc] initWithFrameWidth:width
														   frameHeight:height
													usePrecomputedFlow:NO
												 qualityPrioritization:VTFrameRateConversionConfigurationQualityPrioritizationNormal
															  revision:VTFrameRateConversionConfiguration.defaultRevision];
	if (configuration == nil) {
		return [self failWithError:outError
							  code:kNFKError_InferenceUnsupported
							reason:[NSString stringWithFormat:@"the frame rate converter does not take a %ld × %ld frame",
									(long)width, (long)height]];
	}
	VTFrameProcessor *processor = [[VTFrameProcessor alloc] init];
	NSError *sessionError = nil;
	if (![processor startSessionWithConfiguration:configuration error:&sessionError]) {
		return [self failWithError:outError code:kNFKError_InferenceBackendFailure
							reason:sessionError.localizedDescription ?: @"the frame processor refused the configuration"];
	}
	self.converter = processor;
	self.converterConfiguration = configuration;
	return YES;
}

/*! Ends the held session, if any. Runs on the converter's lock. */
- (void)endConverterSession
{
	if (self.converter != nil) {
		if (@available(macOS 26.0, iOS 26.0, *)) {
			[(VTFrameProcessor *)self.converter endSession];
		}
	}
	self.converter = nil;
	self.converterConfiguration = nil;
}

/*! Ends the held session once it has gone unused for converterIdleTimeout; a later run moves the deadline.
	Runs on the converter's lock. */
- (void)scheduleConverterRelease
{
	NSTimeInterval timeout = self.converterIdleTimeout;
	if (timeout <= 0) {
		[self endConverterSession];
		return;
	}
	NSUInteger generation = ++self.converterUseCount;
	__weak NFKVideoToolboxBackend *weakSelf = self;
	dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(timeout * NSEC_PER_SEC)),
				   dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
		NFKVideoToolboxBackend *backend = weakSelf;
		if (backend == nil) {
			return;
		}
		@synchronized (backend.converterLock) {
			if (backend.converterUseCount == generation) {
				[backend endConverterSession];
			}
		}
	});
}
#endif

- (nullable NFKInferenceResult *)runOpticalFlowForRequest:(NFKInferenceRequest *)request
													error:(NSError **)outError
{
#if NFK_VT_HAS_OPTICAL_FLOW
	if (@available(macOS 15.4, iOS 26.0, *)) {
		CVPixelBufferRef previous = NULL;
		CVPixelBufferRef source = NULL;
		if (![self framePairForRequest:request previous:&previous source:&source error:outError]) {
			return nil;
		}

		VTOpticalFlowConfiguration *configuration =
			[[VTOpticalFlowConfiguration alloc] initWithFrameWidth:(NSInteger)CVPixelBufferGetWidth(source)
													   frameHeight:(NSInteger)CVPixelBufferGetHeight(source)
											 qualityPrioritization:VTOpticalFlowConfigurationQualityPrioritizationNormal
														  revision:VTOpticalFlowConfiguration.defaultRevision];
		if (configuration == nil) {
			CVPixelBufferRelease(previous);
			CVPixelBufferRelease(source);
			[self failWithError:outError
						   code:kNFKError_InferenceUnsupported
						 reason:@"the flow estimator does not take this frame size"];
			return nil;
		}

		CVPixelBufferRef previousReading = [self buffer:previous transferredToAttributes:configuration.sourcePixelBufferAttributes];
		CVPixelBufferRef sourceReading = [self buffer:source transferredToAttributes:configuration.sourcePixelBufferAttributes];
		CVPixelBufferRef forward = [self bufferMatchingAttributes:configuration.destinationPixelBufferAttributes fallback:source];
		CVPixelBufferRef backward = [self bufferMatchingAttributes:configuration.destinationPixelBufferAttributes fallback:source];
		VTFrameProcessorFrame *previousFrame = [self frameWithBuffer:previousReading time:CMTimeMake(0, 600)];
		VTFrameProcessorFrame *sourceFrame = [self frameWithBuffer:sourceReading time:CMTimeMake(600, 600)];
		VTFrameProcessorOpticalFlow *flow = nil;
		if (forward != NULL && backward != NULL) {
			flow = [[VTFrameProcessorOpticalFlow alloc] initWithForwardFlow:forward backwardFlow:backward];
		}
		if (flow == nil || previousFrame == nil || sourceFrame == nil) {
			CVPixelBufferRelease(previous);
			CVPixelBufferRelease(source);
			CVPixelBufferRelease(previousReading);
			CVPixelBufferRelease(sourceReading);
			CVPixelBufferRelease(forward);
			CVPixelBufferRelease(backward);
			[self failWithError:outError code:kNFKError_InferenceBackendFailure reason:@"the flow buffers could not be allocated"];
			return nil;
		}

		VTOpticalFlowParameters *parameters =
			[[VTOpticalFlowParameters alloc] initWithSourceFrame:previousFrame
													   nextFrame:sourceFrame
												  submissionMode:VTOpticalFlowParametersSubmissionModeRandom
										  destinationOpticalFlow:flow];
		NFKInferenceResult *result = [self runConfiguration:configuration parameters:parameters outputs:nil error:outError];
		if (result != nil) {
			CVPixelBufferRef packed = [self packedFlowFromBuffer:forward];
			if (packed == NULL) {
				[self failWithError:outError code:kNFKError_InferenceBackendFailure reason:@"the flow field could not be packed"];
				result = nil;
			} else {
				result = [NFKInferenceResult resultWithOutputs:@{ NFKOutputImage: (__bridge id)packed }];
				CVPixelBufferRelease(packed);
			}
		}
		CVPixelBufferRelease(previous);
		CVPixelBufferRelease(source);
		CVPixelBufferRelease(previousReading);
		CVPixelBufferRelease(sourceReading);
		CVPixelBufferRelease(forward);
		CVPixelBufferRelease(backward);
		return result;
	}
#endif
	[self failWithError:outError code:kNFKError_InferenceUnsupported reason:@"optical flow needs macOS 15.4 or iOS 26"];
	return nil;
}

- (nullable NFKInferenceResult *)runMotionBlurForRequest:(NFKInferenceRequest *)request
												   error:(NSError **)outError
{
#if NFK_VT_HAS_MOTION_BLUR
	if (@available(macOS 15.4, iOS 26.0, *)) {
		NSArray *frames = [self frameBuffersForRequest:request minimum:2 error:outError];
		if (frames == nil) {
			return nil;
		}
		// Two frames blur the second one and three blur the middle one, so the frame to blur is the
		// second either way and the others are its neighbors.
		CVPixelBufferRef source = (__bridge CVPixelBufferRef)frames[1];

		VTMotionBlurConfiguration *configuration =
			[[VTMotionBlurConfiguration alloc] initWithFrameWidth:(NSInteger)CVPixelBufferGetWidth(source)
													  frameHeight:(NSInteger)CVPixelBufferGetHeight(source)
											   usePrecomputedFlow:NO
											qualityPrioritization:VTMotionBlurConfigurationQualityPrioritizationNormal
														 revision:VTMotionBlurConfiguration.defaultRevision];
		if (configuration == nil) {
			[self failWithError:outError
						   code:kNFKError_InferenceUnsupported
						 reason:@"the motion-blur processor does not take this frame size"];
			return nil;
		}

		NSArray *readings = [self buffers:frames transferredToAttributes:configuration.sourcePixelBufferAttributes];
		CVPixelBufferRef destination = [self bufferMatchingAttributes:configuration.destinationPixelBufferAttributes
															 fallback:source];
		VTFrameProcessorFrame *previousFrame = [self frameWithBuffer:(__bridge CVPixelBufferRef)readings.firstObject
																time:CMTimeMake(0, 600)];
		VTFrameProcessorFrame *sourceFrame = [self frameWithBuffer:(__bridge CVPixelBufferRef)(readings.count > 1 ? readings[1] : nil)
															 time:CMTimeMake(600, 600)];
		VTFrameProcessorFrame *nextFrame = readings.count > 2
			? [self frameWithBuffer:(__bridge CVPixelBufferRef)readings[2] time:CMTimeMake(1200, 600)]
			: nil;
		VTFrameProcessorFrame *destinationFrame = [self frameWithBuffer:destination time:CMTimeMake(600, 600)];
		if (readings.count != frames.count || destination == NULL || previousFrame == nil
				|| sourceFrame == nil || destinationFrame == nil) {
			CVPixelBufferRelease(destination);
			[self failWithError:outError code:kNFKError_InferenceBackendFailure reason:@"the frames could not be allocated"];
			return nil;
		}

		VTMotionBlurParameters *parameters =
			[[VTMotionBlurParameters alloc] initWithSourceFrame:sourceFrame
													  nextFrame:nextFrame
												  previousFrame:previousFrame
												nextOpticalFlow:nil
											previousOpticalFlow:nil
											 motionBlurStrength:[self blurStrengthForRequest:request]
												 submissionMode:VTMotionBlurParametersSubmissionModeRandom
											   destinationFrame:destinationFrame];
		NFKInferenceResult *result = [self runConfiguration:configuration parameters:parameters outputs:nil error:outError];
		if (result != nil) {
			result = [self resultWithBufferConvertedToBGRA:destination error:outError];
		}
		CVPixelBufferRelease(destination);
		return result;
	}
#endif
	[self failWithError:outError code:kNFKError_InferenceUnsupported reason:@"motion blur needs macOS 15.4 or iOS 26"];
	return nil;
}

- (nullable NFKInferenceResult *)runNoiseFilterForRequest:(NFKInferenceRequest *)request
													error:(NSError **)outError
{
#if NFK_VT_HAS_NOISE_FILTER
	if (@available(macOS 26.0, iOS 26.0, *)) {
		NSArray *frames = [self frameBuffersForRequest:request minimum:1 error:outError];
		if (frames == nil) {
			return nil;
		}
		// The newest frame is the one denoised; the frames before it are its references.
		CVPixelBufferRef source = (__bridge CVPixelBufferRef)frames.lastObject;
		NSInteger width = (NSInteger)CVPixelBufferGetWidth(source);
		NSInteger height = (NSInteger)CVPixelBufferGetHeight(source);
		CMVideoDimensions smallest = VTTemporalNoiseFilterConfiguration.minimumDimensions;
		CMVideoDimensions largest = VTTemporalNoiseFilterConfiguration.maximumDimensions;
		if (width < smallest.width || height < smallest.height || width > largest.width || height > largest.height) {
			NSString *reason = [NSString stringWithFormat:@"the noise filter takes frames from %d by %d to %d by %d",
								smallest.width, smallest.height, largest.width, largest.height];
			[self failWithError:outError code:kNFKError_InferenceUnsupported reason:reason];
			return nil;
		}

		NSNumber *sourceFormat = VTTemporalNoiseFilterConfiguration.supportedSourcePixelFormats.firstObject;
		if (sourceFormat == nil) {
			[self failWithError:outError
						   code:kNFKError_InferenceUnsupported
						 reason:@"the noise filter publishes no source pixel format"];
			return nil;
		}
		VTTemporalNoiseFilterConfiguration *configuration =
			[[VTTemporalNoiseFilterConfiguration alloc] initWithFrameWidth:width
															  frameHeight:height
														sourcePixelFormat:(OSType)sourceFormat.unsignedIntValue];
		if (configuration == nil) {
			[self failWithError:outError
						   code:kNFKError_InferenceUnsupported
						 reason:@"the noise filter does not take this frame size"];
			return nil;
		}

		// The processor states how many references it reads; the frames nearest the source are the
		// ones kept when a caller hands over more.
		NSUInteger referenceCount = MIN((NSUInteger)MAX(configuration.previousFrameCount, 0), frames.count - 1);
		NSArray *kept = [frames subarrayWithRange:NSMakeRange(frames.count - 1 - referenceCount, referenceCount + 1)];
		NSArray *readings = [self buffers:kept transferredToAttributes:configuration.sourcePixelBufferAttributes];
		CVPixelBufferRef destination = [self bufferMatchingAttributes:configuration.destinationPixelBufferAttributes
															 fallback:source];
		NSMutableArray<VTFrameProcessorFrame *> *references = [NSMutableArray array];
		for (NSUInteger index = 0; index + 1 < readings.count; index += 1) {
			VTFrameProcessorFrame *frame = [self frameWithBuffer:(__bridge CVPixelBufferRef)readings[index]
														   time:CMTimeMake((int64_t)index * 600, 600)];
			if (frame != nil) {
				[references addObject:frame];
			}
		}
		VTFrameProcessorFrame *sourceFrame = [self frameWithBuffer:(__bridge CVPixelBufferRef)readings.lastObject
															 time:CMTimeMake((int64_t)referenceCount * 600, 600)];
		VTFrameProcessorFrame *destinationFrame = [self frameWithBuffer:destination
																  time:CMTimeMake((int64_t)referenceCount * 600, 600)];
		if (readings.count != kept.count || references.count != referenceCount || destination == NULL
				|| sourceFrame == nil || destinationFrame == nil) {
			CVPixelBufferRelease(destination);
			[self failWithError:outError code:kNFKError_InferenceBackendFailure reason:@"the frames could not be allocated"];
			return nil;
		}

		VTTemporalNoiseFilterParameters *parameters =
			[[VTTemporalNoiseFilterParameters alloc] initWithSourceFrame:sourceFrame
															 nextFrames:@[]
														 previousFrames:references
													   destinationFrame:destinationFrame
														 filterStrength:[self noiseStrengthForRequest:request]
													   hasDiscontinuity:YES];
		NFKInferenceResult *result = [self runConfiguration:configuration parameters:parameters outputs:nil error:outError];
		if (result != nil) {
			result = [self resultWithBufferConvertedToBGRA:destination error:outError];
		}
		CVPixelBufferRelease(destination);
		return result;
	}
#endif
	[self failWithError:outError code:kNFKError_InferenceUnsupported reason:@"the noise filter needs macOS 26 or iOS 26"];
	return nil;
}

- (NSInteger)blurStrengthForRequest:(NFKInferenceRequest *)request
{
	NSInteger strength = self.motionBlurStrength;
	id value = [request parameterForKey:NFKVideoToolboxParameterMotionBlurStrength];
	if ([value isKindOfClass:NSNumber.class]) {
		strength = ((NSNumber *)value).integerValue;
	}
	return MIN(MAX(strength, 1), 100);
}

- (float)noiseStrengthForRequest:(NFKInferenceRequest *)request
{
	double strength = self.noiseFilterStrength;
	id value = [request parameterForKey:NFKVideoToolboxParameterNoiseFilterStrength];
	if ([value isKindOfClass:NSNumber.class]) {
		strength = ((NSNumber *)value).doubleValue;
	}
	return (float)MIN(MAX(strength, 0.0), 1.0);
}

#pragma mark Running

- (nullable NFKInferenceResult *)runConfiguration:(id)configuration
									   parameters:(id)parameters
										  outputs:(nullable NSDictionary<NSString *, id> *)outputs
											error:(NSError **)outError API_AVAILABLE(macos(15.4), ios(26.0), tvos(26.0))
{
	VTFrameProcessor *processor = [[VTFrameProcessor alloc] init];
	NSError *sessionError = nil;
	if (![processor startSessionWithConfiguration:configuration error:&sessionError]) {
		NSString *reason = sessionError.localizedDescription ?: @"the frame processor refused the configuration";
		[self failWithError:outError code:kNFKError_InferenceBackendFailure reason:reason];
		return nil;
	}
	NSError *processError = nil;
	BOOL processed = [processor processWithParameters:parameters error:&processError];
	[processor endSession];
	if (!processed) {
		NSString *reason = processError.localizedDescription ?: @"the frame processor failed";
		[self failWithError:outError code:kNFKError_InferenceBackendFailure reason:reason];
		return nil;
	}
	return [NFKInferenceResult resultWithOutputs:outputs ?: @{}];
}

#pragma mark Frames

#if NFK_VT_HAS_SUPER_RESOLUTION
// The machine publishes the factors its upscaler has; 0 takes the smallest of them, and a factor it
// does not have is refused by name rather than quietly replaced.
- (NSInteger)resolvedScaleFactorWithError:(NSError **)outError API_AVAILABLE(macos(26.0), ios(26.0))
{
	NSArray<NSNumber *> *supported = VTSuperResolutionScalerConfiguration.supportedScaleFactors;
	if (self.scaleFactor <= 0) {
		return supported.firstObject.integerValue;
	}
	for (NSNumber *factor in supported) {
		if (factor.integerValue == self.scaleFactor) {
			return self.scaleFactor;
		}
	}
	NSString *reason = [NSString stringWithFormat:@"this machine upscales by %@, not %ld",
						[supported componentsJoinedByString:@" or "], (long)self.scaleFactor];
	[self failWithError:outError code:kNFKError_InferenceUnsupported reason:reason];
	return 0;
}

- (nullable VTSuperResolutionScalerConfiguration *)superResolutionConfigurationForWidth:(NSInteger)width
																				 height:(NSInteger)height
																			scaleFactor:(NSInteger)scaleFactor API_AVAILABLE(macos(26.0), ios(26.0))
{
	return [[VTSuperResolutionScalerConfiguration alloc]
			   initWithFrameWidth:width
					  frameHeight:height
					  scaleFactor:scaleFactor
						inputType:VTSuperResolutionScalerConfigurationInputTypeImage
			   usePrecomputedFlow:NO
			qualityPrioritization:VTSuperResolutionScalerConfigurationQualityPrioritizationNormal
						 revision:VTSuperResolutionScalerConfiguration.defaultRevision];
}
#endif

- (nullable VTFrameProcessorFrame *)frameWithBuffer:(nullable CVPixelBufferRef)buffer API_AVAILABLE(macos(15.4), ios(26.0), tvos(26.0))
{
	return [self frameWithBuffer:buffer time:kCMTimeZero];
}

- (nullable VTFrameProcessorFrame *)frameWithBuffer:(nullable CVPixelBufferRef)buffer
											   time:(CMTime)time API_AVAILABLE(macos(15.4), ios(26.0), tvos(26.0))
{
	if (buffer == NULL) {
		return nil;
	}
	return [[VTFrameProcessorFrame alloc] initWithBuffer:buffer presentationTimeStamp:time];
}

// A processor writes its own pixel format, so the frame a caller receives is converted back to the
// BGRA every other image key in the contract carries.
- (nullable NFKInferenceResult *)resultWithBufferConvertedToBGRA:(CVPixelBufferRef)buffer
														   error:(NSError **)outError API_AVAILABLE(macos(10.8), ios(16.0), tvos(16.0))
{
	CVPixelBufferRef converted = [self buffer:buffer transferredToBGRA:outError];
	if (converted == NULL) {
		return nil;
	}
	NFKInferenceResult *result = [NFKInferenceResult resultWithOutputs:@{ NFKOutputImage: (__bridge id)converted }];
	CVPixelBufferRelease(converted);
	return result;
}

- (nullable CVPixelBufferRef)sourceBufferForRequest:(NFKInferenceRequest *)request
												key:(NSString *)key
											  error:(NSError **)outError CF_RETURNS_RETAINED
{
	id value = [request inputForKey:key];
	if (value == nil) {
		NSString *reason = [NSString stringWithFormat:@"the request carries no frame under %@", key];
		[self failWithError:outError code:kNFKError_InferenceMissingInput reason:reason];
		return NULL;
	}
	return [self bufferForImage:value error:outError];
}

// A pixel buffer passes straight through, which keeps a frame from a capture or decode session on
// its IOSurface; anything else is drawn into a new BGRA buffer.
- (nullable CVPixelBufferRef)bufferForImage:(nullable id)image error:(NSError **)outError CF_RETURNS_RETAINED
{
	if (image == nil) {
		[self failWithError:outError code:kNFKError_InferenceMissingInput reason:@"a frame is missing"];
		return NULL;
	}
	if (CFGetTypeID((__bridge CFTypeRef)image) == CVPixelBufferGetTypeID()) {
		return CVPixelBufferRetain((__bridge CVPixelBufferRef)image);
	}
	CGImageRef cgImage = [NFKImageCoding CGImageForImage:image];
	if (cgImage == NULL) {
		[self failWithError:outError
					   code:kNFKError_InferenceMissingInput
					 reason:@"a frame is not a CVPixelBuffer, CGImage, or BGRA/RGBA texture"];
		return NULL;
	}
	CVPixelBufferRef buffer = [NFKImageCoding pixelBufferWithCGImage:cgImage];
	CGImageRelease(cgImage);
	if (buffer == NULL) {
		[self failWithError:outError code:kNFKError_InferenceBackendFailure reason:@"a frame could not be converted"];
	}
	return buffer;
}

- (BOOL)framePairForRequest:(NFKInferenceRequest *)request
				   previous:(CVPixelBufferRef *)outPrevious
					 source:(CVPixelBufferRef *)outSource
					  error:(NSError **)outError
{
	NSArray *frames = [request inputForKey:NFKInputImages];
	if (![frames isKindOfClass:NSArray.class] || frames.count < 2) {
		return [self failWithError:outError
							  code:kNFKError_InferenceMissingInput
							reason:@"NFKInputImages carries the two frames, the earlier one first"];
	}
	CVPixelBufferRef previous = [self bufferForImage:frames[0] error:outError];
	if (previous == NULL) {
		return NO;
	}
	CVPixelBufferRef source = [self bufferForImage:frames[1] error:outError];
	if (source == NULL) {
		CVPixelBufferRelease(previous);
		return NO;
	}
	*outPrevious = previous;
	*outSource = source;
	return YES;
}

// A task that reads a run of frames takes them under NFKInputImages in presentation order. The
// buffers are handed to ARC, so a caller holds the array and releases nothing.
- (nullable NSArray *)frameBuffersForRequest:(NFKInferenceRequest *)request
									 minimum:(NSUInteger)minimum
									   error:(NSError **)outError
{
	NSArray *images = [request inputForKey:NFKInputImages];
	if (![images isKindOfClass:NSArray.class] || images.count < minimum) {
		NSString *reason = [NSString stringWithFormat:@"NFKInputImages carries at least %lu frames, in presentation order",
							(unsigned long)minimum];
		[self failWithError:outError code:kNFKError_InferenceMissingInput reason:reason];
		return nil;
	}
	NSMutableArray *buffers = [NSMutableArray arrayWithCapacity:images.count];
	for (id image in images) {
		CVPixelBufferRef buffer = [self bufferForImage:image error:outError];
		if (buffer == NULL) {
			return nil;
		}
		[buffers addObject:(__bridge_transfer id)buffer];
	}
	return buffers;
}

- (NSArray *)buffers:(NSArray *)buffers
	transferredToAttributes:(NSDictionary<NSString *, id> *)attributes API_AVAILABLE(macos(10.8), ios(16.0), tvos(16.0))
{
	NSMutableArray *readings = [NSMutableArray arrayWithCapacity:buffers.count];
	for (id buffer in buffers) {
		CVPixelBufferRef reading = [self buffer:(__bridge CVPixelBufferRef)buffer transferredToAttributes:attributes];
		if (reading == NULL) {
			break;
		}
		[readings addObject:(__bridge_transfer id)reading];
	}
	return readings;
}

// Each processor states the size and pixel format it reads and writes, and none of them takes the
// BGRA a caller usually has, so every buffer crossing the boundary is transferred into the shape
// the configuration asks for.
- (nullable CVPixelBufferRef)bufferMatchingAttributes:(NSDictionary<NSString *, id> *)attributes
											 fallback:(CVPixelBufferRef)fallback CF_RETURNS_RETAINED
{
	NSNumber *width = attributes[(__bridge NSString *)kCVPixelBufferWidthKey];
	NSNumber *height = attributes[(__bridge NSString *)kCVPixelBufferHeightKey];
	NSMutableDictionary *full = [attributes mutableCopy];
	full[(__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey] = @{};

	CVPixelBufferRef buffer = NULL;
	size_t bufferWidth = width != nil ? width.unsignedLongValue : CVPixelBufferGetWidth(fallback);
	size_t bufferHeight = height != nil ? height.unsignedLongValue : CVPixelBufferGetHeight(fallback);
	OSType pixelFormat = [self formatInAttributes:attributes fallback:kCVPixelFormatType_32BGRA];
	if (CVPixelBufferCreate(kCFAllocatorDefault, bufferWidth, bufferHeight, pixelFormat,
							(__bridge CFDictionaryRef)full, &buffer) != kCVReturnSuccess) {
		return NULL;
	}
	return buffer;
}

- (nullable CVPixelBufferRef)buffer:(CVPixelBufferRef)source
			 transferredToAttributes:(NSDictionary<NSString *, id> *)attributes CF_RETURNS_RETAINED API_AVAILABLE(macos(10.8), ios(16.0), tvos(16.0))
{
	OSType sourceFormat = CVPixelBufferGetPixelFormatType(source);
	NSNumber *width = attributes[(__bridge NSString *)kCVPixelBufferWidthKey];
	NSNumber *height = attributes[(__bridge NSString *)kCVPixelBufferHeightKey];
	BOOL sameFormat = [self formatInAttributes:attributes fallback:sourceFormat] == sourceFormat;
	BOOL sameSize = (width == nil || width.unsignedLongValue == CVPixelBufferGetWidth(source))
		&& (height == nil || height.unsignedLongValue == CVPixelBufferGetHeight(source));
	if (sameFormat && sameSize) {
		return CVPixelBufferRetain(source);
	}
	CVPixelBufferRef destination = [self bufferMatchingAttributes:attributes fallback:source];
	if (destination == NULL) {
		return NULL;
	}
	if (![self transferBuffer:source into:destination]) {
		CVPixelBufferRelease(destination);
		return NULL;
	}
	return destination;
}

- (nullable CVPixelBufferRef)buffer:(CVPixelBufferRef)source transferredToBGRA:(NSError **)outError CF_RETURNS_RETAINED API_AVAILABLE(macos(10.8), ios(16.0), tvos(16.0))
{
	NSDictionary *attributes = @{ (__bridge NSString *)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
								  (__bridge NSString *)kCVPixelBufferWidthKey: @(CVPixelBufferGetWidth(source)),
								  (__bridge NSString *)kCVPixelBufferHeightKey: @(CVPixelBufferGetHeight(source)),
								  (__bridge NSString *)kCVPixelBufferCGImageCompatibilityKey: @YES };
	CVPixelBufferRef converted = [self buffer:source transferredToAttributes:attributes];
	if (converted == NULL) {
		[self failWithError:outError code:kNFKError_InferenceBackendFailure reason:@"the result could not be converted"];
	}
	return converted;
}

// A configuration states its pixel format as one number or as a list of the formats it takes, and
// the first of a list is the one it prefers.
- (OSType)formatInAttributes:(NSDictionary<NSString *, id> *)attributes fallback:(OSType)fallback
{
	id format = attributes[(__bridge NSString *)kCVPixelBufferPixelFormatTypeKey];
	if ([format isKindOfClass:NSArray.class]) {
		format = ((NSArray *)format).firstObject;
	}
	if ([format isKindOfClass:NSNumber.class]) {
		return (OSType)((NSNumber *)format).unsignedIntValue;
	}
	return fallback;
}

- (BOOL)transferBuffer:(CVPixelBufferRef)source into:(CVPixelBufferRef)destination API_AVAILABLE(macos(10.8), ios(16.0), tvos(16.0))
{
	VTPixelTransferSessionRef session = NULL;
	if (VTPixelTransferSessionCreate(kCFAllocatorDefault, &session) != noErr || session == NULL) {
		return NO;
	}
	VTSessionSetProperty(session, kVTPixelTransferPropertyKey_ScalingMode, kVTScalingMode_Letterbox);
	OSStatus status = VTPixelTransferSessionTransferImage(session, source, destination);
	CFRelease(session);
	return status == noErr;
}

// VideoToolbox writes the field as two half-precision channels of pixel displacement. The packing
// is NFKMLXRAFT's, so a caller reads a flow map the same way whichever engine produced it.
- (nullable CVPixelBufferRef)packedFlowFromBuffer:(CVPixelBufferRef)flow CF_RETURNS_RETAINED
{
	if (CVPixelBufferGetPixelFormatType(flow) != kCVPixelFormatType_TwoComponent16Half) {
		return NULL;
	}
	size_t width = CVPixelBufferGetWidth(flow);
	size_t height = CVPixelBufferGetHeight(flow);
	NSDictionary *attributes = @{ (__bridge NSString *)kCVPixelBufferCGImageCompatibilityKey: @YES,
								  (__bridge NSString *)kCVPixelBufferCGBitmapContextCompatibilityKey: @YES,
								  (__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{} };
	CVPixelBufferRef packed = NULL;
	if (CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA,
							(__bridge CFDictionaryRef)attributes, &packed) != kCVReturnSuccess) {
		return NULL;
	}

	CVPixelBufferLockBaseAddress(flow, kCVPixelBufferLock_ReadOnly);
	CVPixelBufferLockBaseAddress(packed, 0);
	const uint8_t *flowBase = CVPixelBufferGetBaseAddress(flow);
	uint8_t *packedBase = CVPixelBufferGetBaseAddress(packed);
	size_t flowStride = CVPixelBufferGetBytesPerRow(flow);
	size_t packedStride = CVPixelBufferGetBytesPerRow(packed);
	double range = 2.0 * (self.flowScale > 0.0 ? self.flowScale : 32.0);
	for (size_t y = 0; y < height; y++) {
		const __fp16 *components = (const __fp16 *)(flowBase + y * flowStride);
		uint8_t *pixels = packedBase + y * packedStride;
		for (size_t x = 0; x < width; x++) {
			double dx = (double)components[2 * x];
			double dy = (double)components[2 * x + 1];
			double red = MIN(MAX(0.5 + dx / range, 0.0), 1.0);
			double green = MIN(MAX(0.5 + dy / range, 0.0), 1.0);
			pixels[4 * x + 0] = 0;							// blue: no third component
			pixels[4 * x + 1] = (uint8_t)lround(green * 255.0);
			pixels[4 * x + 2] = (uint8_t)lround(red * 255.0);
			pixels[4 * x + 3] = 255;
		}
	}
	CVPixelBufferUnlockBaseAddress(packed, 0);
	CVPixelBufferUnlockBaseAddress(flow, kCVPixelBufferLock_ReadOnly);
	return packed;
}

- (BOOL)failWithError:(NSError **)error code:(NSInteger)code reason:(NSString *)reason
{
	if (error != NULL) {
		*error = [NSError errorWithDomain:NFKInferenceErrorDomain
									 code:code
								 userInfo:@{ NSLocalizedDescriptionKey: reason }];
	}
	return NO;
}

@end
