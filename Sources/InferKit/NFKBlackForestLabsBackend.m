//
//  NFKBlackForestLabsBackend.m
//  InferKit
//

#import <InferKit/NFKBlackForestLabsBackend.h>
#import <InferKit/NFKRemoteProvider.h>
#import <InferKit/NFKRemoteTransport.h>
#import <InferKit/NFKInferenceRequest.h>
#import <InferKit/NFKInferenceResult.h>
#import <InferKit/NFKInferenceKeys.h>
#import <InferKit/NFKImageCoding.h>
#import <InferKit/NFKVideoAsset.h>
#import "NFKRemoteMediaSupport.h"
#import "NFKRemoteTransportPrivate.h"
#import "NFKRunCost.h"

/*! The contract keys the backend translates; every other parameter goes out under its own name. */
static NSDictionary<NSString *, NSString *> *NFKBlackForestLabsParameterNames(void)
{
	static NSDictionary<NSString *, NSString *> *names;
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		names = @{ NFKParameterAspectRatio: @"aspect_ratio", NFKParameterResolution: @"resolution",
				   NFKParameterWidth: @"width", NFKParameterHeight: @"height", NFKParameterSeed: @"seed",
				   NFKParameterOutputFormat: @"output_format", NFKParameterDurationSeconds: @"duration",
				   NFKParameterSteps: @"steps", NFKParameterGuidanceScale: @"guidance" };
	});
	return names;
}

/*! The statuses that end a job without a sample. */
static NSSet<NSString *> *NFKBlackForestLabsFailedStatuses(void)
{
	static NSSet<NSString *> *statuses;
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		statuses = [NSSet setWithArray:@[ @"Error", @"Failed", @"Request Moderated", @"Content Moderated",
										  @"Task not found", @"No Card Generated" ]];
	});
	return statuses;
}

/*! What the base class shares with its subclasses, implemented in NFKAsyncGenerationBackend.m. */
@interface NFKAsyncGenerationBackend (NFKSubclassing)
- (nullable NSError *)inputErrorForRequest:(NFKInferenceRequest *)request;
- (nullable NSError *)errorForImagesUnderKey:(NSString *)key ofRequest:(NFKInferenceRequest *)request;
- (void)recordFailure:(NSError *)failure forStatusResponse:(NSDictionary *)response;
- (nullable NSError *)failureForStatusResponse:(NSDictionary *)response;
- (NSError *)errorForOutputAtURL:(NSURL *)url response:(nullable NSHTTPURLResponse *)response cause:(nullable NSError *)cause;
@end

@implementation NFKBlackForestLabsBackend

+ (nullable instancetype)backendForProvider:(NFKRemoteProvider *)provider
									 apiKey:(nullable NSString *)apiKey
								  modelName:(nullable NSString *)modelName
{
	if (provider.apiStyle != NFKRemoteAPIStyleBlackForestLabs) {
		return nil;
	}
	NFKBlackForestLabsBackend *backend = [[self alloc] init];
	backend.submitURL = provider.baseURL;
	backend.apiKey = apiKey;
	backend.modelName = modelName;
	NSURLSession *pinned = NFKRemotePinnedSessionForProvider(provider);
	if (pinned != nil) {
		backend.session = pinned;
	}
	return backend;
}

- (instancetype)init
{
	self = [super init];
	if (self != nil) {
		_timeout = 300.0;
	}
	return self;
}

#pragma mark NFKInferenceBackend

- (BOOL)isReady
{
	return self.submitURL != nil && self.modelName.length > 0;
}

- (NSString *)backendIdentifier
{
	return @"black-forest-labs";
}

- (NSSet<NSString *> *)supportedInputKeys
{
	return [NSSet setWithArray:@[ NFKInputPrompt, NFKInputImage, NFKInputImages, NFKInputMask, NFKInputVideo ]];
}

- (NSSet<NSString *> *)supportedParameterKeys
{
	return [NSSet setWithArray:NFKBlackForestLabsParameterNames().allKeys];
}

#pragma mark Submit

- (NSURLRequest *)submitRequestForRequest:(NFKInferenceRequest *)request
{
	NSMutableURLRequest *urlRequest = [NSMutableURLRequest requestWithURL:[self.submitURL URLByAppendingPathComponent:self.modelName ?: @""]];
	urlRequest.HTTPMethod = @"POST";
	urlRequest.timeoutInterval = self.timeout;
	[urlRequest setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
	[urlRequest setValue:@"application/json" forHTTPHeaderField:@"Accept"];
	[self authorize:urlRequest];
	urlRequest.HTTPBody = [NFKRemoteTransport JSONDataWithObject:[self submitBodyForRequest:request] error:NULL];
	return urlRequest;
}

- (nullable NSError *)inputErrorForRequest:(NFKInferenceRequest *)request
{
	for (NSString *key in @[ NFKInputImage, NFKInputMask, NFKInputImages ]) {
		NSError *error = [self errorForImagesUnderKey:key ofRequest:request];
		if (error != nil) {
			return error;
		}
	}
	if ([request inputForKey:NFKInputVideo] != nil && ![self readsVideoOfRequest:request]) {
		return [NFKRemoteTransport errorWithCode:kNFKError_InferenceMissingInput
										  reason:@"the clip under NFKInputVideo is not an NFKVideoAsset or a URL that reads"];
	}
	return nil;
}

- (BOOL)readsVideoOfRequest:(NFKInferenceRequest *)request
{
	NSURL *url = [self videoURLOfRequest:request];
	return url != nil && ([self isHostedURL:url] || [NSData dataWithContentsOfURL:url options:NSDataReadingMappedIfSafe error:NULL] != nil);
}

- (nullable NSURL *)videoURLOfRequest:(NFKInferenceRequest *)request
{
	id video = [request inputForKey:NFKInputVideo];
	return [video isKindOfClass:NFKVideoAsset.class] ? [(NFKVideoAsset *)video fileURL]
		 : [video isKindOfClass:NSURL.class] ? video : nil;
}

- (BOOL)isHostedURL:(NSURL *)url
{
	return [@[ @"https", @"http" ] containsObject:url.scheme.lowercaseString ?: @""];
}

- (NSDictionary<NSString *, id> *)submitBodyForRequest:(NFKInferenceRequest *)request
{
	NSMutableDictionary<NSString *, id> *body = [NSMutableDictionary dictionary];
	if (request.prompt.length > 0) {
		body[@"prompt"] = request.prompt;
	}
	[self addImagesOf:request to:body];
	NSString *mask = [self base64PNGForImage:[request inputForKey:NFKInputMask]];
	if (mask != nil) {
		body[@"mask"] = mask;
	}
	[self addVideoOf:request to:body];
	NSDictionary<NSString *, NSString *> *names = NFKBlackForestLabsParameterNames();
	NSDictionary *parameters = request.parameters;
	for (NSString *key in parameters) {
		body[names[key] ?: key] = parameters[key];
	}
	return body;
}

- (BOOL)isVideoModel
{
	return [self.modelName containsString:@"video"];
}

- (BOOL)modelHasPrefix:(NSString *)prefix
{
	return [self.modelName hasPrefix:prefix];
}

- (BOOL)modelHasPrefixAmong:(NSArray<NSString *> *)prefixes
{
	for (NSString *prefix in prefixes) {
		if ([self modelHasPrefix:prefix]) {
			return YES;
		}
	}
	return NO;
}

/*! The field an earlier image model or a tool reads its one image under, or nil for a model that reads a
	list. */
- (nullable NSString *)singleImageField
{
	if ([self modelHasPrefix:@"flux-tools/outpainting"]) {
		return @"input_image";
	}
	if ([self modelHasPrefixAmong:@[ @"flux-tools/", @"flux-pro-1.0-fill", @"flux-pro-1.0-expand" ]]) {
		return @"image";
	}
	return [self modelHasPrefixAmong:@[ @"flux-pro-1.1", @"flux-dev" ]] ? @"image_prompt" : nil;
}

// The models before FLUX.3 name their image fields their own way. That set is closed, so a model of
// another name takes the images list FLUX.3 and later read.
- (void)addImagesOf:(NFKInferenceRequest *)request to:(NSMutableDictionary<NSString *, id> *)body
{
	NSMutableArray<NSString *> *images = [NSMutableArray array];
	NSString *first = [self base64PNGForImage:[request inputForKey:NFKInputImage]];
	if (first != nil) {
		[images addObject:first];
	}
	NSArray *more = [[request inputForKey:NFKInputImages] isKindOfClass:NSArray.class] ? [request inputForKey:NFKInputImages] : @[];
	for (id image in more) {
		NSString *encoded = [self base64PNGForImage:image];
		if (encoded != nil) {
			[images addObject:encoded];
		}
	}
	if (images.count == 0) {
		return;
	}
	if ([self modelHasPrefix:@"flux-3-video"]) {
		body[@"keyframes"] = images;
		return;
	}
	if (self.isVideoModel) {
		NSMutableArray<NSString *> *references = [images mutableCopy];
		if (first != nil) {
			body[@"start_frame"] = first;
			[references removeObjectAtIndex:0];
		}
		for (NSString *reference in references) {
			[self addReference:@{ @"type": @"image", @"base64": reference } to:body];
		}
		return;
	}
	NSString *single = self.singleImageField;
	if (single != nil) {
		body[single] = images.firstObject;
		return;
	}
	if (![self modelHasPrefixAmong:@[ @"flux-2", @"flux-kontext" ]]) {
		body[@"images"] = images;
		return;
	}
	for (NSUInteger index = 0; index < images.count; index++) {
		NSString *name = index == 0 ? @"input_image" : [NSString stringWithFormat:@"input_image_%lu", (unsigned long)index + 1];
		body[name] = images[index];
	}
}

- (void)addVideoOf:(NFKInferenceRequest *)request to:(NSMutableDictionary<NSString *, id> *)body
{
	NSURL *url = [self videoURLOfRequest:request];
	if (url == nil) {
		return;
	}
	BOOL hosted = [self isHostedURL:url];
	NSData *bytes = hosted ? nil : [NSData dataWithContentsOfURL:url];
	NSString *encoded = [bytes base64EncodedStringWithOptions:0];
	NSString *reference = hosted ? url.absoluteString : encoded;
	if (reference == nil) {
		return;
	}
	if ([self modelHasPrefix:@"flux-tools/video-upscale"]) {
		body[@"input_video"] = reference;
	} else if ([self modelHasPrefix:@"flux-tools/"]) {
		body[@"video"] = reference;
	} else if ([self modelHasPrefix:@"flux-3-video"]) {
		body[@"start_video"] = reference;
	} else {
		[self addReference:@{ @"type": @"video", hosted ? @"url" : @"base64": reference } to:body];
	}
}

- (void)addReference:(NSDictionary *)reference to:(NSMutableDictionary<NSString *, id> *)body
{
	NSMutableArray *references = [body[@"references"] mutableCopy] ?: [NSMutableArray array];
	[references addObject:reference];
	body[@"references"] = references;
}

- (nullable NSString *)base64PNGForImage:(nullable id)image
{
	NSData *png = image != nil ? [NFKImageCoding PNGDataForImage:image] : nil;
	return [png base64EncodedStringWithOptions:0];
}

#pragma mark Polling

// The submit names a polling_url, on a regional host, that the job is read from.
- (nullable NSString *)jobIdentifierFromResponse:(NSDictionary *)response
{
	id pollingURL = response[@"polling_url"];
	if ([pollingURL isKindOfClass:NSString.class] && [pollingURL length] > 0) {
		return pollingURL;
	}
	return [super jobIdentifierFromResponse:response];
}

- (nullable NSURL *)statusURLForJobIdentifier:(NSString *)jobIdentifier
{
	NSURL *absolute = [NSURL URLWithString:jobIdentifier];
	if ([@[ @"https", @"http" ] containsObject:absolute.scheme.lowercaseString ?: @""]) {
		return absolute;
	}
	NSURLComponents *components = [NSURLComponents componentsWithURL:[self.submitURL URLByAppendingPathComponent:@"get_result"]
											 resolvingAgainstBaseURL:NO];
	components.queryItems = @[ [NSURLQueryItem queryItemWithName:@"id" value:jobIdentifier] ];
	return components.URL;
}

// The key goes only to Black Forest Labs' own hosts.
- (NSURLRequest *)statusRequestForURL:(NSURL *)url
{
	NSMutableURLRequest *urlRequest = [NSMutableURLRequest requestWithURL:url];
	urlRequest.HTTPMethod = @"GET";
	urlRequest.timeoutInterval = self.timeout;
	[urlRequest setValue:@"application/json" forHTTPHeaderField:@"Accept"];
	if ([self isServiceHost:url.host]) {
		[self authorize:urlRequest];
	}
	return urlRequest;
}

- (BOOL)isServiceHost:(nullable NSString *)host
{
	NSString *lowered = host.lowercaseString ?: @"";
	return [lowered isEqualToString:self.submitURL.host.lowercaseString] || [lowered isEqualToString:@"bfl.ai"]
		|| [lowered hasSuffix:@".bfl.ai"];
}

- (void)authorize:(NSMutableURLRequest *)request
{
	[NFKRemoteTransport authorizeRequest:request apiKey:self.apiKey style:NFKRemoteAPIStyleBlackForestLabs];
}

- (nullable NSString *)statusInResponse:(NSDictionary *)response
{
	return [response[@"status"] isKindOfClass:NSString.class] ? response[@"status"] : nil;
}

- (BOOL)isSucceededStatusResponse:(NSDictionary *)response
{
	return [[self statusInResponse:response] isEqualToString:@"Ready"];
}

- (BOOL)isFailedStatusResponse:(NSDictionary *)response
{
	return [NFKBlackForestLabsFailedStatuses() containsObject:[self statusInResponse:response] ?: @""]
		|| [super isFailedStatusResponse:response];
}

// The status names the outcome; a moderated job lists its reasons under details.
- (nullable NSString *)failureReasonFromStatusResponse:(NSDictionary *)response
{
	NSMutableArray<NSString *> *pieces = [NSMutableArray array];
	NSString *status = [self statusInResponse:response];
	if (status != nil) {
		[pieces addObject:status];
	}
	NSDictionary *details = [response[@"details"] isKindOfClass:NSDictionary.class] ? response[@"details"] : nil;
	id reasons = details[@"Moderation Reasons"];
	if ([reasons isKindOfClass:NSArray.class] && [reasons count] > 0) {
		[pieces addObject:[[reasons valueForKey:@"description"] componentsJoinedByString:@", "]];
	}
	NSString *message = [super failureReasonFromStatusResponse:response];
	if (message.length > 0) {
		[pieces addObject:message];
	}
	return pieces.count > 0 ? [pieces componentsJoinedByString:@": "] : nil;
}

#pragma mark Result

- (NSSet<NSString *> *)supportedOutputKeys
{
	return [super.supportedOutputKeys setByAddingObject:NFKOutputCost];
}

// A credit is one US cent. A job of open length holds credits when it is submitted, and its finished
// status states what it settled at.
- (nullable NSDictionary<NSString *, id> *)costForSubmitResponse:(NSDictionary *)submitResponse statusResponse:(NSDictionary *)statusResponse
{
	return NFKRunCostInDollars(statusResponse[@"cost"], -2, NFKCostBasisCharged)
		?: NFKRunCostInDollars(submitResponse[@"cost"], -2, NFKCostBasisCharged);
}

- (nullable NFKInferenceResult *)resultFromStatusResponse:(NSDictionary *)response
											 outputModality:(NFKModality)outputModality
{
	NSDictionary *result = [response[@"result"] isKindOfClass:NSDictionary.class] ? response[@"result"] : @{};
	NSURL *sampleURL = [result[@"sample"] isKindOfClass:NSString.class] ? [NSURL URLWithString:result[@"sample"]] : nil;
	if (sampleURL == nil) {
		return nil;
	}
	NSError *failure = nil;
	NSData *bytes = [self fetchSampleAtURL:sampleURL error:&failure];
	if (bytes == nil) {
		[self recordFailure:failure forStatusResponse:response];
		return nil;
	}
	if (self.isVideoModel || outputModality == NFKModalityVideo) {
		NSURL *fileURL = NFKRemoteWriteMediaFile(bytes, @"flux", @"mp4", self.outputDirectoryURL, &failure);
		if (fileURL == nil) {
			[self recordFailure:failure forStatusResponse:response];
			return nil;
		}
		return [NFKInferenceResult resultWithOutputs:@{ NFKOutputVideo: [NFKVideoAsset videoAssetWithFileURL:fileURL] }];
	}
	CVPixelBufferRef pixelBuffer = [NFKImageCoding pixelBufferWithImageData:bytes];
	if (pixelBuffer == NULL) {
		return nil;
	}
	NFKInferenceResult *image = [NFKInferenceResult resultWithOutputs:@{ NFKOutputImage: (__bridge id)pixelBuffer }];
	CVPixelBufferRelease(pixelBuffer);
	return image;
}

// The sample sits on a delivery host and is fetched without the key.
- (nullable NSData *)fetchSampleAtURL:(NSURL *)url error:(NSError * _Nullable *)outError
{
	NSMutableURLRequest *request = [NSMutableURLRequest requestWithURL:url];
	request.HTTPMethod = @"GET";
	request.timeoutInterval = self.timeout;
	NSHTTPURLResponse *response = nil;
	NSError *sendError = nil;
	NSData *bytes = [self sendRequest:request response:&response error:&sendError];
	NSError *failure = bytes == nil ? sendError : [NFKRemoteTransport errorForResponse:response data:bytes];
	if (bytes.length == 0 || failure != nil) {
		if (outError != NULL) {
			*outError = [self errorForOutputAtURL:url response:response cause:failure];
		}
		return nil;
	}
	return bytes;
}

#pragma mark Transport

- (nullable NSData *)sendRequest:(NSURLRequest *)request
						response:(NSHTTPURLResponse * _Nullable * _Nullable)outResponse
						   error:(NSError * _Nullable *)outError
{
	return [NFKRemoteTransport sendRequest:request session:self.session response:outResponse error:outError];
}

@end
