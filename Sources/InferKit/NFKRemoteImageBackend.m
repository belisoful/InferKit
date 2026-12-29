//
//  NFKRemoteImageBackend.m
//  InferKit
//

#import <InferKit/NFKRemoteImageBackend.h>
#import <InferKit/NFKRemoteProvider.h>
#import <InferKit/NFKRemoteTransport.h>
#import <InferKit/NFKRemoteBackend.h>
#import <InferKit/NFKImageCoding.h>
#import <InferKit/NFKVideoAsset.h>
#import <InferKit/NFKInferenceRequest.h>
#import <InferKit/NFKInferenceResult.h>
#import <InferKit/NFKInferenceJob.h>
#import <InferKit/NFKInferenceKeys.h>
#import <InferKit/NFKErrors.h>
#import "NFKRemoteBatchPrivate.h"
#import "NFKRemoteTransportPrivate.h"
#import "NFKRemoteMediaSupport.h"
#import "NFKRunCost.h"
#import "NFKJobGuard.h"
#import <ImageIO/ImageIO.h>

/*! The contract keys this backend translates; every other parameter goes out under its own name. */
static NSSet<NSString *> *NFKImageMappedParameters(void)
{
	static NSSet<NSString *> *mapped;
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		mapped = [NSSet setWithArray:@[ NFKParameterWidth, NFKParameterHeight, NFKParameterSeed, NFKParameterSteps,
										NFKParameterGuidanceScale, NFKParameterSampleCount, NFKParameterOutputFormat,
										NFKParameterAspectRatio, NFKParameterResolution ]];
	});
	return mapped;
}

static NSString *NFKImageDataURI(NSData *png)
{
	return [@"data:image/png;base64," stringByAppendingString:[png base64EncodedStringWithOptions:0]];
}

static NSInteger NFKImageGreatestCommonDivisor(NSInteger a, NSInteger b)
{
	while (b != 0) {
		NSInteger remainder = a % b;
		a = b;
		b = remainder;
	}
	return a;
}

/*! The bytes as SVG source, or nil when they are not UTF-8 markup holding an svg element. */
static NSString * _Nullable NFKImageSVGSource(NSData *bytes)
{
	const uint8_t *cursor = bytes.bytes;
	const uint8_t *end = cursor + bytes.length;
	if (end - cursor >= 3 && cursor[0] == 0xEF && cursor[1] == 0xBB && cursor[2] == 0xBF) {
		cursor += 3;
	}
	while (cursor < end && (*cursor == ' ' || *cursor == '\t' || *cursor == '\r' || *cursor == '\n')) {
		cursor++;
	}
	if (cursor == end || *cursor != '<') {
		return nil;
	}
	NSString *source = [[NSString alloc] initWithData:bytes encoding:NSUTF8StringEncoding];
	return [source rangeOfString:@"<svg" options:NSCaseInsensitiveSearch].location != NSNotFound ? source : nil;
}

/*! The seconds one GIF frame shows: the delay the file states, or the one ImageIO substitutes for a
	delay too short to honor. */
static double NFKImageGIFFrameDelay(CGImageSourceRef source, size_t index)
{
	NSDictionary *properties = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(source, index, NULL));
	NSDictionary *gif = properties[(__bridge NSString *)kCGImagePropertyGIFDictionary];
	NSNumber *stated = gif[(__bridge NSString *)kCGImagePropertyGIFUnclampedDelayTime];
	NSNumber *delay = stated.doubleValue > 0.0 ? stated : gif[(__bridge NSString *)kCGImagePropertyGIFDelayTime];
	return delay.doubleValue;
}

/*! An animated GIF's duration, frame rate, and frame size as a clip without a file, or nil for bytes
	that are not a GIF of two or more frames. */
static NFKVideoAsset * _Nullable NFKImageGIFAnimation(NSData *bytes)
{
	if (bytes.length < 6 || (memcmp(bytes.bytes, "GIF89a", 6) != 0 && memcmp(bytes.bytes, "GIF87a", 6) != 0)) {
		return nil;
	}
	CGImageSourceRef source = CGImageSourceCreateWithData((__bridge CFDataRef)bytes, NULL);
	if (source == NULL) {
		return nil;
	}
	size_t frameCount = CGImageSourceGetCount(source);
	double duration = 0.0;
	for (size_t index = 0; index < frameCount; index++) {
		duration += NFKImageGIFFrameDelay(source, index);
	}
	NSDictionary *properties = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(source, 0, NULL));
	CFRelease(source);
	if (frameCount < 2) {
		return nil;
	}
	CGSize dimensions = CGSizeMake([properties[(__bridge NSString *)kCGImagePropertyPixelWidth] doubleValue],
								   [properties[(__bridge NSString *)kCGImagePropertyPixelHeight] doubleValue]);
	return [NFKVideoAsset videoAssetWithFileURL:nil
								durationSeconds:duration
								 framesPerSecond:duration > 0.0 ? (double)frameCount / duration : 0.0
									  dimensions:dimensions];
}

/*! The images a request edits, as PNG: NFKInputImage first, then NFKInputImages. */
@interface NFKImageSources : NSObject
@property (nonatomic, copy) NSArray<NSData *> *images;
@property (nonatomic, copy, nullable) NSData *mask;
@end

@implementation NFKImageSources
@end

@implementation NFKRemoteImageBackend

@synthesize session = _session;

+ (instancetype)backendWithGenerationsURL:(nullable NSURL *)generationsURL editsURL:(nullable NSURL *)editsURL
{
	NFKRemoteImageBackend *backend = [[self alloc] init];
	backend.generationsURL = generationsURL;
	backend.editsURL = editsURL;
	return backend;
}

+ (nullable instancetype)backendForProvider:(NFKRemoteProvider *)provider
									 apiKey:(nullable NSString *)apiKey
								  modelName:(nullable NSString *)modelName
{
	NSString *identifier = provider.identifier;
	NSURL *generations = [provider URLForPath:@"images/generations"];
	NFKRemoteImageBackend *backend = nil;
	if ([identifier isEqualToString:@"openai"] || [identifier isEqualToString:@"inferkit"]) {
		backend = [self backendWithGenerationsURL:generations editsURL:[provider URLForPath:@"images/edits"]];
	} else if ([identifier isEqualToString:@"gemini"]) {
		backend = [self backendWithGenerationsURL:generations editsURL:nil];
	} else if ([identifier isEqualToString:@"xai"]) {
		backend = [self backendWithGenerationsURL:generations editsURL:[provider URLForPath:@"images/edits"]];
		backend.apiStyle = NFKRemoteImageAPIStyleXAI;
	} else if ([identifier isEqualToString:@"together"]) {
		backend = [self backendWithGenerationsURL:generations editsURL:generations];
		backend.apiStyle = NFKRemoteImageAPIStyleTogether;
	} else if ([identifier isEqualToString:@"openrouter"]) {
		NSURL *images = [provider URLForPath:@"images"];
		backend = [self backendWithGenerationsURL:images editsURL:images];
		backend.apiStyle = NFKRemoteImageAPIStyleOpenRouter;
	} else if ([identifier isEqualToString:@"meta"]) {
		backend = [self backendWithGenerationsURL:generations editsURL:[provider URLForPath:@"images/edits"]];
		backend.apiStyle = NFKRemoteImageAPIStyleMeta;
	}
	NSURLSession *pinned = NFKRemotePinnedSessionForProvider(provider);
	if (pinned != nil) {
		backend.session = pinned;
	}
	backend.apiKey = apiKey;
	backend.modelName = modelName;
	return backend;
}

- (instancetype)init
{
	self = [super init];
	if (self != nil) {
		_timeout = 180.0;
	}
	return self;
}

- (NSURLSession *)session
{
	if (_session == nil) {
		_session = [NSURLSession sharedSession];
	}
	return _session;
}

#pragma mark NFKInferenceBackend

- (BOOL)isReady
{
	return self.generationsURL != nil;
}

- (NSString *)backendIdentifier
{
	return @"remote-image";
}

// The source images need an edits endpoint, and only the OpenAI-style edit takes a mask.
- (NSSet<NSString *> *)supportedInputKeys
{
	NSMutableSet<NSString *> *keys = [NSMutableSet setWithObject:NFKInputPrompt];
	if (self.editsURL != nil) {
		[keys addObjectsFromArray:@[ NFKInputImage, NFKInputImages ]];
	}
	if (self.editsURL != nil && self.apiStyle == NFKRemoteImageAPIStyleOpenAI) {
		[keys addObject:NFKInputMask];
	}
	if (self.apiStyle == NFKRemoteImageAPIStyleTogether) {
		[keys addObject:NFKInputNegativePrompt];
	}
	return keys;
}

- (NSSet<NSString *> *)supportedParameterKeys
{
	NSMutableSet<NSString *> *keys = [NSMutableSet setWithArray:@[ NFKParameterWidth, NFKParameterHeight,
																   NFKParameterSampleCount, NFKParameterOutputFormat ]];
	switch (self.apiStyle) {
		case NFKRemoteImageAPIStyleOpenAI:
			[keys addObjectsFromArray:@[ NFKParameterAspectRatio, NFKParameterSeed, NFKParameterSteps ]];
			break;
		case NFKRemoteImageAPIStyleXAI:
			[keys addObjectsFromArray:@[ NFKParameterAspectRatio, NFKParameterResolution ]];
			break;
		case NFKRemoteImageAPIStyleTogether:
			[keys addObjectsFromArray:@[ NFKParameterAspectRatio, NFKParameterSeed, NFKParameterSteps, NFKParameterGuidanceScale ]];
			break;
		case NFKRemoteImageAPIStyleOpenRouter:
			[keys addObjectsFromArray:@[ NFKParameterAspectRatio, NFKParameterResolution, NFKParameterSeed ]];
			break;
		case NFKRemoteImageAPIStyleMeta:
			break;
	}
	return keys;
}

- (NSSet<NSString *> *)supportedOutputKeys
{
	return [NSSet setWithArray:@[ NFKOutputImage, NFKOutputImages, NFKOutputVideo, NFKOutputVideos, NFKOutputText, NFKOutputCost,
								  NFKRemoteBackendRawKey ]];
}

- (nullable NFKInferenceResult *)runInferenceForRequest:(NFKInferenceRequest *)request
												  error:(NSError * _Nullable *)outError
{
	NSMutableURLRequest *urlRequest = [self urlRequestForRequest:request streaming:NO error:outError];
	if (urlRequest == nil) {
		return nil;
	}
	NSDictionary *body = [self JSONObjectForRequest:urlRequest error:outError];
	if (body == nil) {
		return nil;
	}
	return [self resultFromBody:body error:outError];
}

- (NFKInferenceJob *)submitInferenceJobForRequest:(NFKInferenceRequest *)request
{
	NFKInferenceJob *job = [[NFKInferenceJob alloc] init];
	if (!(self.streams && self.styleStreams)) {
		NFKJobDispatchGuarded(job, ^{
			if (job.status == NFKInferenceJobStatusCancelled) {
				return;
			}
			[job reportProgress:-1.0];
			NSError *error = nil;
			NFKInferenceResult *result = [self runInferenceForRequest:request error:&error];
			if (result != nil) {
				[job finishWithResult:result];
			} else {
				[job finishWithError:error ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"the image call failed"]];
			}
		});
		return job;
	}
	NSError *error = nil;
	NSMutableURLRequest *urlRequest = [self urlRequestForRequest:request streaming:YES error:&error];
	if (urlRequest == nil) {
		[job finishWithError:error ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"the image call failed"]];
		return job;
	}
	[job reportProgress:-1.0];
	NSMutableArray<NSDictionary *> *completed = [NSMutableArray array];
	__block BOOL finished = NO;
	__block NSString *eventName = nil;
	__block NSError *reported = nil;
	__block NSDictionary *usage = nil;
	void (^cancel)(void) = [self streamRequest:urlRequest lineHandler:^(NSString *line) {
		// Meta names each event on an event: line. The type inside the data wins where both are present.
		if ([line hasPrefix:@"event:"]) {
			eventName = [[line substringFromIndex:6] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
			return;
		}
		NSString *payload = [NFKRemoteTransport SSEDataForLine:line];
		id event = payload != nil ? [NSJSONSerialization JSONObjectWithData:[payload dataUsingEncoding:NSUTF8StringEncoding] options:0 error:NULL] : nil;
		if (finished || reported != nil || ![event isKindOfClass:NSDictionary.class]) {
			return;
		}
		NSString *type = [event[@"type"] isKindOfClass:NSString.class] ? event[@"type"] : eventName ?: @"";
		reported = [self failureInStreamEvent:event type:type];
		if (reported != nil || ![event[@"b64_json"] isKindOfClass:NSString.class]) {
			return;
		}
		if ([type hasSuffix:@".completed"]) {
			[completed addObject:@{ @"b64_json": event[@"b64_json"] }];
			usage = [event[@"usage"] isKindOfClass:NSDictionary.class] ? event[@"usage"] : usage;
			return;
		}
		NSData *bytes = [[NSData alloc] initWithBase64EncodedString:event[@"b64_json"] options:NSDataBase64DecodingIgnoreUnknownCharacters];
		CVPixelBufferRef partial = bytes != nil ? [NFKImageCoding pixelBufferWithImageData:bytes] : NULL;
		if (partial != NULL) {
			[job reportProgress:-1.0 partialResult:[NFKInferenceResult resultWithOutputs:@{ NFKOutputImage: (__bridge id)partial }]];
			CVPixelBufferRelease(partial);
		}
	} completionHandler:^(NSHTTPURLResponse * _Nullable response, NSData * _Nullable errorBody, NSError * _Nullable streamError) {
		NFKJobRunGuarded(job, ^{
			if (finished || job.status == NFKInferenceJobStatusCancelled) {
				return;
			}
			finished = YES;
			NSError *failure = reported ?: streamError ?: [NFKRemoteTransport errorForResponse:response data:errorBody];
			NSMutableDictionary *body = [NSMutableDictionary dictionaryWithObject:completed forKey:@"data"];
			body[@"usage"] = usage;
			NFKInferenceResult *result = failure == nil ? [self resultFromBody:body error:&failure] : nil;
			if (result != nil) {
				[job finishWithResult:result];
			} else {
				[job finishWithError:failure ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"the image call failed"]];
			}
		});
	}];
	job.cancellationHandler = cancel;
	return job;
}

/*! The failure an event reports, or nil: an error object or string, or a type of error. */
- (nullable NSError *)failureInStreamEvent:(NSDictionary *)event type:(NSString *)type
{
	id error = event[@"error"];
	BOOL carriesError = [error isKindOfClass:NSDictionary.class] || ([error isKindOfClass:NSString.class] && [error length] > 0);
	if (!carriesError && ![type isEqualToString:@"error"]) {
		return nil;
	}
	id message = [error isKindOfClass:NSDictionary.class] ? error[@"message"] : [error isKindOfClass:NSString.class] ? error : event[@"message"];
	return [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure
									  reason:[message isKindOfClass:NSString.class] ? message : @"the service reported an error during the stream"];
}

- (BOOL)styleStreams
{
	return self.apiStyle == NFKRemoteImageAPIStyleOpenAI || self.apiStyle == NFKRemoteImageAPIStyleOpenRouter
		|| self.apiStyle == NFKRemoteImageAPIStyleMeta;
}

#pragma mark Requests

- (nullable NSMutableURLRequest *)urlRequestForRequest:(NFKInferenceRequest *)request
											 streaming:(BOOL)streaming
												 error:(NSError * _Nullable *)outError
{
	NSString *prompt = request.prompt;
	if (prompt.length == 0) {
		[self failWithCode:kNFKError_InferenceMissingInput reason:@"the request carries no prompt" error:outError];
		return nil;
	}
	if (self.generationsURL == nil) {
		[self failWithCode:kNFKError_InferenceNotReady reason:@"no generations URL is set" error:outError];
		return nil;
	}
	NFKImageSources *sources = [self sourcesForRequest:request error:outError];
	if (sources == nil) {
		return nil;
	}
	BOOL edits = sources.images.count > 0;
	if (edits && self.editsURL == nil) {
		[self failWithCode:kNFKError_InferenceUnsupported reason:@"the service has no edit endpoint" error:outError];
		return nil;
	}
	if (sources.mask != nil && self.apiStyle != NFKRemoteImageAPIStyleOpenAI) {
		[self failWithCode:kNFKError_InferenceUnsupported reason:@"only the OpenAI-style edit takes a mask" error:outError];
		return nil;
	}
	NSMutableDictionary<NSString *, id> *fields = [self fieldsForPrompt:prompt request:request sources:sources];
	if (streaming) {
		fields[@"stream"] = @YES;
		if (self.apiStyle == NFKRemoteImageAPIStyleOpenAI && fields[@"partial_images"] == nil) {
			fields[@"partial_images"] = @2;
		}
	}
	if (edits && self.apiStyle == NFKRemoteImageAPIStyleOpenAI) {
		// The form takes the values the JSON routes take; a non-finite number would go out as "nan".
		if ([NFKRemoteTransport JSONDataWithObject:fields error:outError] == nil) {
			return nil;
		}
		return [self multipartRequestToURL:self.editsURL fields:fields sources:sources];
	}
	return [self JSONRequestToURL:edits ? self.editsURL : self.generationsURL fields:fields error:outError];
}

- (nullable NFKImageSources *)sourcesForRequest:(NFKInferenceRequest *)request error:(NSError * _Nullable *)outError
{
	NSMutableArray *inputs = [NSMutableArray array];
	id first = [request inputForKey:NFKInputImage];
	if (first != nil) {
		[inputs addObject:first];
	}
	id more = [request inputForKey:NFKInputImages];
	if ([more isKindOfClass:NSArray.class]) {
		[inputs addObjectsFromArray:more];
	}
	NSMutableArray<NSData *> *images = [NSMutableArray array];
	for (id input in inputs) {
		NSData *png = [NFKImageCoding PNGDataForImage:input];
		if (png == nil) {
			[self failWithCode:kNFKError_InferenceMissingInput
						reason:@"an image under NFKInputImage or NFKInputImages is not a CGImage, a BGRA, RGBA, or 8-bit 4:2:0 CVPixelBuffer, or a BGRA/RGBA texture" error:outError];
			return nil;
		}
		[images addObject:png];
	}
	NFKImageSources *sources = [[NFKImageSources alloc] init];
	sources.images = images;
	id mask = [request inputForKey:NFKInputMask];
	if (mask != nil) {
		sources.mask = [NFKImageCoding PNGDataForImage:mask];
		if (sources.mask == nil) {
			[self failWithCode:kNFKError_InferenceMissingInput
						reason:@"the mask under NFKInputMask is not a CGImage, a BGRA, RGBA, or 8-bit 4:2:0 CVPixelBuffer, or a BGRA/RGBA texture" error:outError];
			return nil;
		}
	}
	return sources;
}

// The contract's fields in each style's spelling; everything else passes by name.
- (NSMutableDictionary<NSString *, id> *)fieldsForPrompt:(NSString *)prompt request:(NFKInferenceRequest *)request sources:(NFKImageSources *)sources
{
	NSDictionary *parameters = request.parameters;
	NSMutableDictionary<NSString *, id> *fields = [NSMutableDictionary dictionary];
	fields[@"prompt"] = prompt;
	if (self.modelName.length > 0) {
		fields[@"model"] = self.modelName;
	}
	NSNumber *width = [parameters[NFKParameterWidth] isKindOfClass:NSNumber.class] ? parameters[NFKParameterWidth] : nil;
	NSNumber *height = [parameters[NFKParameterHeight] isKindOfClass:NSNumber.class] ? parameters[NFKParameterHeight] : nil;
	NSString *size = width != nil && height != nil
		? [NSString stringWithFormat:@"%ldx%ld", (long)width.integerValue, (long)height.integerValue] : nil;
	fields[@"n"] = parameters[NFKParameterSampleCount];
	fields[@"output_format"] = parameters[NFKParameterOutputFormat];
	id negative = [request inputForKey:NFKInputNegativePrompt];

	switch (self.apiStyle) {
		case NFKRemoteImageAPIStyleOpenAI:
			fields[@"size"] = size;
			fields[@"seed"] = parameters[NFKParameterSeed];
			fields[@"steps"] = parameters[NFKParameterSteps];
			fields[@"aspect_ratio"] = parameters[NFKParameterAspectRatio];
			break;
		case NFKRemoteImageAPIStyleXAI: {
			fields[@"aspect_ratio"] = parameters[NFKParameterAspectRatio] ?: [self ratioForWidth:width height:height];
			fields[@"resolution"] = parameters[NFKParameterResolution];
			fields[@"response_format"] = @"b64_json";
			NSMutableArray *images = [NSMutableArray array];
			for (NSData *png in sources.images) {
				[images addObject:@{ @"url": NFKImageDataURI(png) }];
			}
			if (images.count == 1) {
				fields[@"image"] = images.firstObject;
			} else if (images.count > 1) {
				fields[@"images"] = images;
			}
			break;
		}
		case NFKRemoteImageAPIStyleTogether: {
			fields[@"width"] = width;
			fields[@"height"] = height;
			fields[@"aspect_ratio"] = parameters[NFKParameterAspectRatio];
			fields[@"steps"] = parameters[NFKParameterSteps];
			fields[@"seed"] = parameters[NFKParameterSeed];
			fields[@"guidance_scale"] = parameters[NFKParameterGuidanceScale];
			fields[@"negative_prompt"] = negative;
			fields[@"response_format"] = @"base64";
			if (sources.images.count > 0) {
				fields[@"image_url"] = NFKImageDataURI(sources.images.firstObject);
			}
			if (sources.images.count > 1) {
				NSMutableArray<NSString *> *references = [NSMutableArray array];
				for (NSData *png in [sources.images subarrayWithRange:NSMakeRange(1, sources.images.count - 1)]) {
					[references addObject:NFKImageDataURI(png)];
				}
				fields[@"reference_images"] = references;
			}
			break;
		}
		case NFKRemoteImageAPIStyleOpenRouter: {
			fields[@"size"] = size;
			fields[@"aspect_ratio"] = parameters[NFKParameterAspectRatio];
			fields[@"resolution"] = parameters[NFKParameterResolution];
			fields[@"seed"] = parameters[NFKParameterSeed];
			NSMutableArray<NSString *> *references = [NSMutableArray array];
			for (NSData *png in sources.images) {
				[references addObject:NFKImageDataURI(png)];
			}
			if (references.count > 0) {
				fields[@"input_references"] = references;
			}
			break;
		}
		case NFKRemoteImageAPIStyleMeta: {
			fields[@"size"] = size;
			NSMutableArray<NSDictionary *> *images = [NSMutableArray array];
			for (NSData *png in sources.images) {
				[images addObject:@{ @"image_url": NFKImageDataURI(png) }];
			}
			if (images.count > 0) {
				fields[@"images"] = images;
			}
			break;
		}
	}
	NSSet<NSString *> *mapped = NFKImageMappedParameters();
	for (NSString *key in parameters) {
		if (![mapped containsObject:key]) {
			fields[key] = parameters[key];
		}
	}
	return fields;
}

- (nullable NSString *)ratioForWidth:(nullable NSNumber *)width height:(nullable NSNumber *)height
{
	if (width.integerValue <= 0 || height.integerValue <= 0) {
		return nil;
	}
	NSInteger divisor = NFKImageGreatestCommonDivisor(width.integerValue, height.integerValue);
	return [NSString stringWithFormat:@"%ld:%ld", (long)(width.integerValue / divisor), (long)(height.integerValue / divisor)];
}

- (nullable NSMutableURLRequest *)JSONRequestToURL:(NSURL *)url fields:(NSDictionary *)fields error:(NSError * _Nullable *)outError
{
	NSData *payload = [NFKRemoteTransport JSONDataWithObject:fields error:outError];
	if (payload == nil) {
		return nil;
	}
	NSMutableURLRequest *request = [self requestForURL:url];
	request.HTTPBody = payload;
	[request setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
	return request;
}

// One source goes as image, several as repeated image[] files, the spelling OpenAI's edit reads.
- (NSMutableURLRequest *)multipartRequestToURL:(NSURL *)url fields:(NSDictionary *)fields sources:(NFKImageSources *)sources
{
	NSString *boundary = [@"InferKitBoundary-" stringByAppendingString:NSUUID.UUID.UUIDString];
	NSMutableData *body = [NSMutableData data];
	NSData *dashBoundary = [[NSString stringWithFormat:@"--%@\r\n", boundary] dataUsingEncoding:NSUTF8StringEncoding];
	void (^appendField)(NSString *, NSString *) = ^(NSString *name, NSString *value) {
		[body appendData:dashBoundary];
		NSString *part = [NSString stringWithFormat:@"Content-Disposition: form-data; name=\"%@\"\r\n\r\n%@\r\n", name, value];
		[body appendData:[part dataUsingEncoding:NSUTF8StringEncoding]];
	};
	void (^appendFile)(NSString *, NSString *, NSData *) = ^(NSString *name, NSString *filename, NSData *data) {
		[body appendData:dashBoundary];
		NSString *header = [NSString stringWithFormat:@"Content-Disposition: form-data; name=\"%@\"; filename=\"%@\"\r\nContent-Type: image/png\r\n\r\n", name, filename];
		[body appendData:[header dataUsingEncoding:NSUTF8StringEncoding]];
		[body appendData:data];
		[body appendData:[@"\r\n" dataUsingEncoding:NSUTF8StringEncoding]];
	};
	for (NSString *key in fields) {
		appendField(key, NFKRemoteFormFieldText(fields[key]));
	}
	NSString *imageField = sources.images.count > 1 ? @"image[]" : @"image";
	[sources.images enumerateObjectsUsingBlock:^(NSData *png, NSUInteger index, BOOL *stop) {
		NSString *filename = sources.images.count > 1 ? [NSString stringWithFormat:@"image%lu.png", (unsigned long)index] : @"image.png";
		appendFile(imageField, filename, png);
	}];
	if (sources.mask != nil) {
		appendFile(@"mask", @"mask.png", sources.mask);
	}
	[body appendData:[[NSString stringWithFormat:@"--%@--\r\n", boundary] dataUsingEncoding:NSUTF8StringEncoding]];

	NSMutableURLRequest *request = [self requestForURL:url];
	request.HTTPBody = body;
	[request setValue:[NSString stringWithFormat:@"multipart/form-data; boundary=%@", boundary] forHTTPHeaderField:@"Content-Type"];
	return request;
}

- (NSMutableURLRequest *)requestForURL:(NSURL *)url
{
	NSMutableURLRequest *request = [NSMutableURLRequest requestWithURL:url];
	request.HTTPMethod = @"POST";
	request.timeoutInterval = self.timeout;
	[NFKRemoteTransport authorizeRequest:request apiKey:self.apiKey style:NFKRemoteAPIStyleOpenAIChat];
	return request;
}

#pragma mark Response

- (nullable NSDictionary *)JSONObjectForRequest:(NSURLRequest *)request error:(NSError * _Nullable *)outError
{
	NSHTTPURLResponse *response = nil;
	NSError *error = nil;
	NSData *data = [self sendRequest:request response:&response error:&error];
	if (data == nil) {
		if (outError != NULL) { *outError = error; }
		return nil;
	}
	NSError *statusError = [NFKRemoteTransport errorForResponse:response data:data];
	if (statusError != nil) {
		if (outError != NULL) { *outError = statusError; }
		return nil;
	}
	id object = [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
	if (![object isKindOfClass:NSDictionary.class]) {
		[self failWithCode:kNFKError_InferenceBackendFailure reason:@"the response is not a JSON object" error:outError];
		return nil;
	}
	return object;
}

// The envelope is data[] of {b64_json} or {url}. A raster entry decodes and the first is NFKOutputImage;
// an animated GIF also lands whole in a file, and an SVG is text with no bitmap.
- (nullable NFKInferenceResult *)resultFromBody:(NSDictionary *)body error:(NSError * _Nullable *)outError
{
	NSArray *entries = [body[@"data"] isKindOfClass:NSArray.class] ? body[@"data"] : @[];
	NSMutableArray *images = [NSMutableArray array];
	NSMutableArray<NFKVideoAsset *> *animations = [NSMutableArray array];
	NSString *vectorSource = nil;
	for (NSDictionary *entry in entries) {
		if (![entry isKindOfClass:NSDictionary.class]) {
			continue;
		}
		NSData *bytes = [self bytesOfEntry:entry error:outError];
		if (bytes == nil) {
			return nil;
		}
		// Read before ImageIO sees the bytes, so an SVG is text on every OS release.
		NSString *source = NFKImageSVGSource(bytes);
		if (source != nil) {
			vectorSource = vectorSource ?: source;
			continue;
		}
		CVPixelBufferRef pixelBuffer = [NFKImageCoding pixelBufferWithImageData:bytes];
		if (pixelBuffer == NULL) {
			return [self failWithCode:kNFKError_InferenceBackendFailure reason:@"the response's image could not be decoded" error:outError];
		}
		[images addObject:(__bridge id)pixelBuffer];
		CVPixelBufferRelease(pixelBuffer);
		NFKVideoAsset *timing = NFKImageGIFAnimation(bytes);
		if (timing == nil) {
			continue;
		}
		NSURL *fileURL = NFKRemoteWriteMediaFile(bytes, @"image", @"gif", self.outputDirectoryURL, outError);
		if (fileURL == nil) {
			return nil;
		}
		[animations addObject:[NFKVideoAsset videoAssetWithFileURL:fileURL
												  durationSeconds:timing.durationSeconds
												   framesPerSecond:timing.framesPerSecond
														dimensions:timing.dimensions]];
	}
	if (images.count == 0 && vectorSource == nil) {
		return [self failWithCode:kNFKError_InferenceBackendFailure reason:@"the response carries no image" error:outError];
	}
	NSMutableDictionary<NSString *, id> *outputs = [NSMutableDictionary dictionaryWithObject:body forKey:NFKRemoteBackendRawKey];
	outputs[NFKOutputImage] = images.firstObject;
	if (images.count > 1) {
		outputs[NFKOutputImages] = images;
	}
	outputs[NFKOutputVideo] = animations.firstObject;
	if (animations.count > 1) {
		outputs[NFKOutputVideos] = animations;
	}
	outputs[NFKOutputText] = vectorSource;
	outputs[NFKOutputCost] = NFKRemoteReportedCost(body[@"usage"], self.generationsURL ?: self.editsURL);
	return [NFKInferenceResult resultWithOutputs:outputs];
}

- (nullable NSData *)bytesOfEntry:(NSDictionary *)entry error:(NSError * _Nullable *)outError
{
	if ([entry[@"url"] isKindOfClass:NSString.class] && ![entry[@"b64_json"] isKindOfClass:NSString.class]) {
		return [self fetchImageAtURL:[NSURL URLWithString:entry[@"url"]] error:outError];
	}
	NSData *bytes = [entry[@"b64_json"] isKindOfClass:NSString.class]
		? [[NSData alloc] initWithBase64EncodedString:entry[@"b64_json"] options:NSDataBase64DecodingIgnoreUnknownCharacters] : nil;
	if (bytes == nil) {
		[self failWithCode:kNFKError_InferenceBackendFailure reason:@"the response's image could not be decoded" error:outError];
	}
	return bytes;
}

- (nullable NSData *)fetchImageAtURL:(nullable NSURL *)url error:(NSError * _Nullable *)outError
{
	if (url == nil) {
		[self failWithCode:kNFKError_InferenceBackendFailure reason:@"the response names no usable image URL" error:outError];
		return nil;
	}
	NSMutableURLRequest *request = [NSMutableURLRequest requestWithURL:url];
	request.timeoutInterval = self.timeout;
	NSHTTPURLResponse *response = nil;
	NSError *error = nil;
	NSData *data = [self sendRequest:request response:&response error:&error];
	if (data == nil) {
		if (outError != NULL) { *outError = error; }
		return nil;
	}
	NSError *statusError = [NFKRemoteTransport errorForResponse:response data:data];
	if (statusError != nil) {
		if (outError != NULL) { *outError = statusError; }
		return nil;
	}
	return data;
}

#pragma mark Transport

- (nullable NSData *)sendRequest:(NSURLRequest *)request
						response:(NSHTTPURLResponse * _Nullable * _Nullable)outResponse
						   error:(NSError * _Nullable *)outError
{
	return [NFKRemoteTransport sendRequest:request session:self.session response:outResponse error:outError];
}

- (void (^)(void))streamRequest:(NSURLRequest *)request
					lineHandler:(void (^)(NSString *))lineHandler
			  completionHandler:(void (^)(NSHTTPURLResponse * _Nullable, NSData * _Nullable, NSError * _Nullable))completionHandler
{
	return [NFKRemoteTransport streamRequest:request session:self.session lineHandler:lineHandler completionHandler:completionHandler];
}

#pragma mark Errors

- (nullable NFKInferenceResult *)failWithCode:(NFKInferenceError)code reason:(NSString *)reason error:(NSError * _Nullable *)outError
{
	if (outError != NULL) {
		*outError = [NFKRemoteTransport errorWithCode:code reason:reason];
	}
	return nil;
}

@end

#pragma mark - Batches

@implementation NFKRemoteImageBackend (NFKRemoteBatch)

- (nullable NSString *)batchModelName
{
	return self.modelName;
}

// A batched OpenAI edit carries no file part, so it goes as the JSON edit body OpenAI's GPT image models
// take: the sources as images[] of {image_url} data URLs and the mask as {image_url}.
- (nullable NSURLRequest *)batchURLRequestForRequest:(NFKInferenceRequest *)request error:(NSError * _Nullable *)outError
{
	NFKImageSources *sources = self.apiStyle == NFKRemoteImageAPIStyleOpenAI ? [self sourcesForRequest:request error:outError] : nil;
	if (sources.images.count == 0 || request.prompt.length == 0 || self.editsURL == nil) {
		return [self urlRequestForRequest:request streaming:NO error:outError];
	}
	NSMutableDictionary<NSString *, id> *fields = [self fieldsForPrompt:request.prompt request:request sources:sources];
	NSMutableArray *images = [NSMutableArray array];
	for (NSData *png in sources.images) {
		[images addObject:@{ @"image_url": [@"data:image/png;base64," stringByAppendingString:[png base64EncodedStringWithOptions:0]] }];
	}
	fields[@"images"] = images;
	if (sources.mask != nil) {
		fields[@"mask"] = @{ @"image_url": [@"data:image/png;base64," stringByAppendingString:[sources.mask base64EncodedStringWithOptions:0]] };
	}
	return [self JSONRequestToURL:self.editsURL fields:fields error:outError];
}

- (nullable NFKInferenceResult *)batchResultForReply:(NSDictionary *)reply
											 request:(NFKInferenceRequest *)request
											   error:(NSError * _Nullable *)outError
{
	return [self resultFromBody:reply error:outError];
}

@end
