//
//  NFKBlackForestLabsBackend.h
//  InferKit
//

#ifndef NFKBlackForestLabsBackend_h
#define NFKBlackForestLabsBackend_h

#import <Foundation/Foundation.h>
#import "NFKAsyncGenerationBackend.h"

NS_ASSUME_NONNULL_BEGIN

@class NFKRemoteProvider;

/*!
	@class      NFKBlackForestLabsBackend
	@abstract   An inference backend for Black Forest Labs' FLUX API: image generation and editing,
				video generation and editing, and the FLUX tools.
	@discussion Depends only on Foundation, so InferKit ships it. Every endpoint is a job: the backend
				POSTs the request to {submitURL}/{modelName} with the key in an x-key header, polls the
				polling_url the submit returns until its status is Ready, and fetches result.sample.
				The sample's host is a delivery host, so the key never goes with the fetch. A sample
				expires 10 minutes (an image) or an hour (a video) after the job finishes, and the
				backend fetches it at once.

				The model name is the endpoint's path: flux-3.1-image, flux-3-image, flux-2-pro,
				flux-2-max, flux-2-flex, flux-2-klein-9b, flux-kontext-pro, flux-pro-1.1-ultra,
				flux-pro-1.0-fill, flux-3.1-video, flux-3-video, and the tools under flux-tools/
				(erase-v1, outpainting-v1, deblur-v1, vto-v2, video-edit-v1, video-upscale-v1). The
				contract keys map onto each family's fields, and a model the backend does not know takes
				those of flux-3.1-image, or of flux-3.1-video where its name contains video:

				- NFKInputPrompt → prompt
				- NFKInputImage, then NFKInputImages → images[] on the FLUX.3 image models;
				  input_image, input_image_2, … on FLUX.2 and Kontext; image on fill, expand, and the
				  image tools (input_image on outpainting); image_prompt on FLUX 1.1 and flux-dev;
				  start_frame, then references[] on the video models; keyframes on flux-3-video
				- NFKInputMask → mask
				- NFKInputVideo → references[] on flux-3.1-video, start_video on flux-3-video, video
				  on video-edit-v1, input_video on video-upscale-v1. A hosted video goes as its URL; a
				  local one as base64.
				- NFKParameterAspectRatio → aspect_ratio; NFKParameterResolution → resolution;
				  NFKParameterWidth, NFKParameterHeight → width, height; NFKParameterSeed → seed;
				  NFKParameterOutputFormat → output_format; NFKParameterDurationSeconds → duration;
				  NFKParameterSteps → steps; NFKParameterGuidanceScale → guidance

				Images go as base64. Every other parameter goes out under its own name, which reaches
				the fields the contract does not name (mode, safety_tolerance, grounding,
				bounding_boxes, webhook_url, raw, image_prompt, person, garment). The service enforces
				its own ranges.

				An image model's sample comes back as a CVPixelBuffer under NFKOutputImage. A video
				model's (one whose name contains video), or any model's when the request asks for
				NFKModalityVideo, is written to outputDirectoryURL and comes back as an NFKVideoAsset
				under NFKOutputVideo. A moderated or failed job fails with the status and the
				service's moderation reasons. Introduced in InferKit 0.4.0.
*/
@interface NFKBlackForestLabsBackend : NFKAsyncGenerationBackend

/*! Where the videos land. Defaults to an InferKit directory under the temporary directory. */
@property (nonatomic, copy, nullable) NSURL *outputDirectoryURL;

/*! The request timeout in seconds for the submit, the polls, and the fetch. Defaults to 300. */
@property (nonatomic, assign) NSTimeInterval timeout;

/*!
	@method     backendForProvider:apiKey:modelName:
	@abstract   A backend for the provider's FLUX API, or nil for a provider that serves none.
	@discussion The bfl preset, and a copy of it on a regional base (https://api.eu.bfl.ai/v1,
				https://api.us.bfl.ai/v1), serves one. Every other preset returns nil.
*/
+ (nullable instancetype)backendForProvider:(NFKRemoteProvider *)provider
									 apiKey:(nullable NSString *)apiKey
								  modelName:(nullable NSString *)modelName;

/*! The transport seam for the sample fetch, which is bytes rather than JSON. A test overrides it. */
- (nullable NSData *)sendRequest:(NSURLRequest *)request
						response:(NSHTTPURLResponse * _Nullable * _Nullable)outResponse
						   error:(NSError * _Nullable *)outError;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKBlackForestLabsBackend_h */
