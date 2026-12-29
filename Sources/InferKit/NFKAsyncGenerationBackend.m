//
//  NFKAsyncGenerationBackend.m
//  InferKit
//

#import "NFKAsyncGenerationBackend.h"
#import "NFKRemoteTransport.h"
#import "NFKInferenceRequest.h"
#import "NFKInferenceResult.h"
#import "NFKInferenceKeys.h"
#import "NFKImageCoding.h"
#import "NFKVideoAsset.h"
#import "NFKErrors.h"
#import "NFKRemoteTransportPrivate.h"
#import "NFKJobGuard.h"
#import "NFKRunCost.h"
#import <objc/runtime.h>
#import <time.h>

static const void *NFKAsyncFailureKey = &NFKAsyncFailureKey;

@interface NFKAsyncGenerationBackend ()
/*! Why the request's inputs cannot be submitted, read before anything is sent, or nil. A subclass
	that leaves out an input it cannot encode names that input here. */
- (nullable NSError *)inputErrorForRequest:(NFKInferenceRequest *)request;
/*! The error for an image under key, or in the array under NFKInputImages, that does not convert to a
	CGImage, or nil. Nothing is encoded, since the submit body encodes each image itself. */
- (nullable NSError *)errorForImagesUnderKey:(NSString *)key ofRequest:(NFKInferenceRequest *)request;
/*! Keeps why resultFromStatusResponse:outputModality: returns nil for this response. The failure lives
	on the response, so jobs running at once on one backend keep their own. */
- (void)recordFailure:(NSError *)failure forStatusResponse:(NSDictionary *)response;
/*! What the finished job cost, as an NFKOutputCost dictionary, or nil when neither reply states it. */
- (nullable NSDictionary<NSString *, id> *)costForSubmitResponse:(NSDictionary *)submitResponse statusResponse:(NSDictionary *)statusResponse;
- (nullable NSError *)failureForStatusResponse:(NSDictionary *)response;
/*! The error for a finished output that does not arrive: the host it was fetched from, the HTTP status,
	and cause as the underlying error. The URL's path and query stay out, since they can be a signature. */
- (NSError *)errorForOutputAtURL:(NSURL *)url response:(nullable NSHTTPURLResponse *)response cause:(nullable NSError *)cause;
@end

@implementation NFKAsyncGenerationBackend

- (instancetype)init
{
	self = [super init];
	if (self != nil) {
		_pollInterval = 2.0;
		_pollTimeout = 1800.0;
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
	return self.submitURL != nil;
}

- (NSString *)backendIdentifier
{
	return @"async-generation";
}

- (NSSet<NSString *> *)supportedOutputKeys
{
	return [NSSet setWithArray:@[ NFKOutputImage, NFKOutputVideo ]];
}

- (NFKInferenceJob *)submitInferenceJobForRequest:(NFKInferenceRequest *)request
{
	NFKInferenceJob *job = [[NFKInferenceJob alloc] init];
	if (self.submitURL == nil) {
		[job finishWithError:[self errorWithReason:@"no submit URL is set"]];
		return job;
	}

	NFKJobDispatchGuarded(job, ^{
		[self runJob:job forRequest:request];
	});
	return job;
}

- (void)runJob:(NFKInferenceJob *)job forRequest:(NFKInferenceRequest *)request
{
	NSError *inputError = [self inputErrorForRequest:request];
	if (inputError != nil) {
		[job finishWithError:inputError];
		return;
	}
	NSURLRequest *submitRequest = [self submitRequestForRequest:request];
	if ([self isJSONRequestWithoutBody:submitRequest]) {
		[job finishWithError:[NFKRemoteTransport errorWithCode:kNFKError_InferenceMissingInput
														reason:@"an input or a parameter is not JSON-serializable"]];
		return;
	}
	NSError *error = nil;
	NSDictionary *submitResponse = [self sendJSONRequest:submitRequest error:&error];
	if (submitResponse == nil) {
		[job finishWithError:error ?: [self errorWithReason:@"submit failed"]];
		return;
	}
	NSString *jobIdentifier = [self jobIdentifierFromResponse:submitResponse];
	if (jobIdentifier.length == 0) {
		[job finishWithError:[self errorWithReason:@"the submit response had no job id"]];
		return;
	}
	NSURL *statusURL = [self statusURLForJobIdentifier:jobIdentifier];
	if (statusURL == nil) {
		[job finishWithError:[self errorWithReason:@"could not form a status URL"]];
		return;
	}

	NSTimeInterval pollTimeout = self.pollTimeout;
	// CLOCK_MONOTONIC counts through sleep, as the service's own time does, and a change of the wall
	// clock does not move it.
	uint64_t pollingStart = clock_gettime_nsec_np(CLOCK_MONOTONIC);
	while (YES) {
		if (job.status == NFKInferenceJobStatusCancelled) {
			return;
		}
		NSError *pollError = nil;
		NSDictionary *statusResponse = [self sendJSONRequest:[self statusRequestForURL:statusURL] error:&pollError];
		if (statusResponse == nil) {
			[job finishWithError:pollError ?: [self errorWithReason:@"status poll failed"]];
			return;
		}
		if ([self isFailedStatusResponse:statusResponse]) {
			NSString *reason = [self failureReasonFromStatusResponse:statusResponse];
			[job finishWithError:[self errorWithReason:reason.length > 0
								  ? [@"the generation job failed: " stringByAppendingString:reason]
								  : @"the generation job failed"]];
			return;
		}
		if ([self isSucceededStatusResponse:statusResponse]) {
			NFKInferenceResult *result = [self resultFromStatusResponse:statusResponse
														 outputModality:request.outputModality];
			if (result != nil) {
				[job finishWithResult:NFKResultWithCost(result, [self costForSubmitResponse:submitResponse statusResponse:statusResponse])];
			} else {
				[job finishWithError:[self failureForStatusResponse:statusResponse]
				 ?: [self errorWithReason:@"the completed job had no usable output"]];
			}
			return;
		}
		[job reportProgress:[self progressFromStatusResponse:statusResponse]];
		NSTimeInterval waited = (NSTimeInterval)(clock_gettime_nsec_np(CLOCK_MONOTONIC) - pollingStart) / NSEC_PER_SEC;
		NSTimeInterval remaining = pollTimeout > 0.0 ? pollTimeout - waited : DBL_MAX;
		if (remaining <= 0.0) {
			[job finishWithError:[self errorWithReason:[NSString stringWithFormat:
								  @"the generation job %@ did not finish within %g seconds", jobIdentifier, pollTimeout]]];
			return;
		}
		if (self.pollInterval > 0.0) {
			[NSThread sleepForTimeInterval:MIN(self.pollInterval, remaining)];
		}
	}
}

- (nullable NFKInferenceResult *)runInferenceForRequest:(NFKInferenceRequest *)request error:(NSError * _Nullable *)outError
{
	NFKInferenceJob *job = [self submitInferenceJobForRequest:request];
	dispatch_semaphore_t semaphore = dispatch_semaphore_create(0);
	job.completionHandler = ^(NFKInferenceJob *finished) {
		dispatch_semaphore_signal(semaphore);
	};
	dispatch_semaphore_wait(semaphore, DISPATCH_TIME_FOREVER);

	if (job.result != nil) {
		return job.result;
	}
	if (outError != NULL) {
		*outError = job.error ?: [self errorWithReason:@"the generation job did not produce a result"];
	}
	return nil;
}

#pragma mark Requests

- (NSURLRequest *)submitRequestForRequest:(NFKInferenceRequest *)request
{
	NSMutableURLRequest *urlRequest = [NSMutableURLRequest requestWithURL:self.submitURL];
	urlRequest.HTTPMethod = @"POST";
	[urlRequest setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
	[self applyAuthorization:urlRequest];
	urlRequest.HTTPBody = [NFKRemoteTransport JSONDataWithObject:[self submitBodyForRequest:request] error:NULL];
	return urlRequest;
}

- (nullable NSError *)inputErrorForRequest:(NFKInferenceRequest *)request
{
	return nil;
}

- (nullable NSError *)errorForImagesUnderKey:(NSString *)key ofRequest:(NFKInferenceRequest *)request
{
	id value = [request inputForKey:key];
	BOOL list = [key isEqualToString:NFKInputImages] && [value isKindOfClass:NSArray.class];
	for (id image in list ? value : value != nil ? @[ value ] : @[]) {
		CGImageRef converted = [NFKImageCoding CGImageForImage:image];
		if (converted == NULL) {
			NSString *reason = [NSString stringWithFormat:@"an image under %@ is not a CGImage, a BGRA, RGBA, or 8-bit 4:2:0 "
								@"CVPixelBuffer, or a BGRA/RGBA texture", key];
			return [NFKRemoteTransport errorWithCode:kNFKError_InferenceMissingInput reason:reason];
		}
		CGImageRelease(converted);
	}
	return nil;
}

// A submit request returns no error, so a body that did not encode shows as a JSON request without one.
- (BOOL)isJSONRequestWithoutBody:(NSURLRequest *)request
{
	return [[request valueForHTTPHeaderField:@"Content-Type"] hasPrefix:@"application/json"]
		&& request.HTTPBody == nil && request.HTTPBodyStream == nil;
}

- (NSURLRequest *)statusRequestForURL:(NSURL *)url
{
	NSMutableURLRequest *urlRequest = [NSMutableURLRequest requestWithURL:url];
	urlRequest.HTTPMethod = @"GET";
	[self applyAuthorization:urlRequest];
	return urlRequest;
}

- (void)applyAuthorization:(NSMutableURLRequest *)request
{
	if (self.apiKey.length > 0) {
		[request setValue:[@"Bearer " stringByAppendingString:self.apiKey] forHTTPHeaderField:@"Authorization"];
	}
}

#pragma mark Schema hooks (default provider-neutral shapes)

- (NSDictionary<NSString *, id> *)submitBodyForRequest:(NFKInferenceRequest *)request
{
	NSMutableDictionary<NSString *, id> *body = [NSMutableDictionary dictionary];
	if (self.modelName.length > 0) {
		body[@"model"] = self.modelName;
	}
	for (NSString *key in request.inputs) {
		id value = request.inputs[key];
		// Only JSON-safe inputs (prompts, references by name) go in the body; media is provider-specific.
		if ([value isKindOfClass:NSString.class] || [value isKindOfClass:NSNumber.class]) {
			body[key] = value;
		}
	}
	for (NSString *key in request.parameters) {
		body[key] = request.parameters[key];
	}
	return body;
}

- (nullable NSString *)jobIdentifierFromResponse:(NSDictionary *)response
{
	id identifier = response[@"id"];
	return [identifier isKindOfClass:NSString.class] ? identifier : nil;
}

- (nullable NSURL *)statusURLForJobIdentifier:(NSString *)jobIdentifier
{
	return [self.submitURL URLByAppendingPathComponent:jobIdentifier];
}

- (double)progressFromStatusResponse:(NSDictionary *)response
{
	id progress = response[@"progress"];
	return [progress isKindOfClass:NSNumber.class] ? [progress doubleValue] : -1.0;
}

- (BOOL)isSucceededStatusResponse:(NSDictionary *)response
{
	NSString *status = [response[@"status"] isKindOfClass:NSString.class] ? response[@"status"] : nil;
	return [status isEqualToString:@"succeeded"] || [status isEqualToString:@"completed"];
}

- (BOOL)isFailedStatusResponse:(NSDictionary *)response
{
	NSString *status = [response[@"status"] isKindOfClass:NSString.class] ? response[@"status"] : nil;
	if (status != nil) {
		return [@[ @"failed", @"error", @"cancelled", @"canceled", @"expired", @"timed_out" ] containsObject:status];
	}
	return NFKRemoteReportsError(response[@"error"]);
}

- (nullable NSString *)failureReasonFromStatusResponse:(NSDictionary *)response
{
	id error = response[@"error"];
	if ([error isKindOfClass:NSDictionary.class] && [error[@"message"] isKindOfClass:NSString.class]) {
		return error[@"message"];
	}
	return [error isKindOfClass:NSString.class] ? error : nil;
}

- (nullable NSDictionary<NSString *, id> *)costForSubmitResponse:(NSDictionary *)submitResponse statusResponse:(NSDictionary *)statusResponse
{
	return NFKRemoteReportedCost(statusResponse[@"usage"], self.submitURL);
}

- (nullable NFKInferenceResult *)resultFromStatusResponse:(NSDictionary *)response
											 outputModality:(NFKModality)outputModality
{
	id outputString = response[@"output"];
	if (![outputString isKindOfClass:NSString.class]) {
		return nil;
	}
	NSURL *outputURL = [NSURL URLWithString:outputString];
	if (outputURL == nil) {
		return nil;
	}
	if (outputModality == NFKModalityVideo) {
		NFKVideoAsset *asset = [NFKVideoAsset videoAssetWithFileURL:outputURL];
		return [NFKInferenceResult resultWithOutputs:@{ NFKOutputVideo: asset }];
	}
	return [NFKInferenceResult resultWithOutputs:@{ NFKOutputImage: outputURL }];
}

#pragma mark Transport seam

- (nullable NSDictionary *)sendJSONRequest:(NSURLRequest *)request error:(NSError * _Nullable *)outError
{
	NSError *pinError = NFKRemotePinPreflightError(self.session, request.URL, @"https");
	if (pinError != nil) {
		if (outError != NULL) {
			*outError = pinError;
		}
		return nil;
	}
	__block NSData *resultData = nil;
	__block NSHTTPURLResponse *resultResponse = nil;
	__block NSError *resultError = nil;
	dispatch_semaphore_t semaphore = dispatch_semaphore_create(0);
	NSURLSessionDataTask *task = [self.session dataTaskWithRequest:request
												completionHandler:^(NSData *data, NSURLResponse *response, NSError *error) {
		resultData = data;
		resultResponse = [response isKindOfClass:NSHTTPURLResponse.class] ? (NSHTTPURLResponse *)response : nil;
		resultError = error;
		dispatch_semaphore_signal(semaphore);
	}];
	[task resume];
	dispatch_semaphore_wait(semaphore, DISPATCH_TIME_FOREVER);

	if (resultData == nil) {
		if (outError != NULL) {
			*outError = resultError ?: [self errorWithReason:@"the request returned no data"];
		}
		return nil;
	}
	// A failing status is the provider's answer, not a job to parse: its code says back off, change
	// the request, or fix the configuration.
	NSError *statusError = [NFKRemoteTransport errorForResponse:resultResponse data:resultData];
	if (statusError != nil) {
		if (outError != NULL) {
			*outError = statusError;
		}
		return nil;
	}
	id object = [NSJSONSerialization JSONObjectWithData:resultData options:0 error:outError];
	return [object isKindOfClass:NSDictionary.class] ? object : nil;
}

#pragma mark Errors

- (void)recordFailure:(NSError *)failure forStatusResponse:(NSDictionary *)response
{
	objc_setAssociatedObject(response, NFKAsyncFailureKey, failure, OBJC_ASSOCIATION_RETAIN);
}

- (nullable NSError *)failureForStatusResponse:(NSDictionary *)response
{
	return objc_getAssociatedObject(response, NFKAsyncFailureKey);
}

- (NSError *)errorForOutputAtURL:(NSURL *)url response:(nullable NSHTTPURLResponse *)response cause:(nullable NSError *)cause
{
	BOOL refused = response != nil && (response.statusCode < 200 || response.statusCode >= 300);
	NSString *detail = refused ? [NSString stringWithFormat:@"HTTP %ld", (long)response.statusCode]
							   : cause.localizedDescription ?: @"the reply was empty";
	NSMutableDictionary<NSErrorUserInfoKey, id> *userInfo = [NSMutableDictionary dictionary];
	userInfo[NSLocalizedDescriptionKey] = [NSString stringWithFormat:@"the finished output could not be fetched from %@: %@",
										   url.host ?: @"its host", detail];
	userInfo[NSUnderlyingErrorKey] = cause;
	userInfo[NFKRemoteErrorStatusCodeKey] = response != nil ? @(response.statusCode) : nil;
	return [NSError errorWithDomain:NFKInferenceErrorDomain code:kNFKError_InferenceBackendFailure userInfo:userInfo];
}

- (NSError *)errorWithReason:(NSString *)reason
{
	return [NSError errorWithDomain:NFKInferenceErrorDomain
							   code:kNFKError_InferenceBackendFailure
						   userInfo:@{ NSLocalizedDescriptionKey: reason }];
}

@end
