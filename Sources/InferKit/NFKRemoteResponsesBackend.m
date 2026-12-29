//
//  NFKRemoteResponsesBackend.m
//  InferKit
//

#import <InferKit/NFKRemoteResponsesBackend.h>
#import "NFKRemoteResponsesBackendPrivate.h"
#import <InferKit/NFKRemoteProvider.h>
#import <InferKit/NFKRemoteTransport.h>
#import <InferKit/NFKRemoteBackend.h>
#import <InferKit/NFKImageCoding.h>
#import <InferKit/NFKInferenceRequest.h>
#import <InferKit/NFKInferenceResult.h>
#import <InferKit/NFKInferenceJob.h>
#import <InferKit/NFKInferenceKeys.h>
#import <InferKit/NFKErrors.h>
#import <InferKit/NFKRealtimeSession.h>
#import <InferKit/NFKSteerableInferenceJob.h>
#import <InferKit/NFKVideoAsset.h>
#import "NFKRemoteMediaSupport.h"
#import "NFKResponsesTurns.h"
#import "NFKResponsesVideoReader.h"
#import "NFKResponsesSocketRun.h"
#import "NFKToolMessageSupport.h"
#import <InferKit/NFKToolMessages.h>
#import <InferKit/NFKRemoteFileStore.h>
#import "NFKRemoteTransportPrivate.h"
#import "NFKRunCost.h"
#import "NFKRemoteBatchPrivate.h"
#import "NFKRemoteModelRules.h"
#import "NFKJobGuard.h"

/*! How a request reaches the service, which decides the fields that ask for it. */
typedef NS_ENUM(NSInteger, NFKResponsesDelivery) {
	NFKResponsesDeliveryWhole = 0,
	NFKResponsesDeliveryStream = 1,
	NFKResponsesDeliverySocket = 2,
};

/*! The seconds a steerable run's socket may stay silent: the length of a connection at the service. */
static const NSTimeInterval NFKResponsesSocketTimeout = 3600.0;

/*! The contract keys this backend translates; every other parameter goes out under its own name. */
static NSSet<NSString *> *NFKResponsesMappedParameters(void)
{
	static NSSet<NSString *> *mapped;
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		NSMutableArray<NSString *> *keys = [@[ NFKParameterTools, NFKParameterJSONSchema, NFKParameterReasoningEffort,
											   NFKParameterMaxTokens, NFKParameterTemperature, NFKParameterTopP,
											   NFKParameterPreviousResponseIdentifier, NFKParameterMCPServers, NFKParameterSkills,
											   NFKParameterVideoFrameCount, NFKParameterReasoningDeadline,
											   NFKParameterRenewsReasoningDeadline ] mutableCopy];
		[keys addObjectsFromArray:NFKRemotePromptCacheParameterKeys()];
		mapped = [NSSet setWithArray:keys];
	});
	return mapped;
}

/*! The reason a response that ended in a failing status gives, naming the status, or nil for any other status. */
static NSString * _Nullable NFKResponsesFailureForStatus(id status)
{
	NSDictionary<NSString *, NSString *> *reasons = @{ @"failed": @"the response failed", @"cancelled": @"the response was cancelled",
													   @"canceled": @"the response was canceled", @"expired": @"the response expired" };
	return reasons[status ?: @""];
}

/*! The status a background job ends in; any other status is still running. */
static BOOL NFKResponsesIsTerminalStatus(id status)
{
	return [@[ @"completed", @"incomplete" ] containsObject:status ?: @""] || NFKResponsesFailureForStatus(status) != nil;
}

/*! The text of a system turn's content, a string or a list whose every part is text; nil for any other content. */
static NSString * _Nullable NFKResponsesSystemText(id content)
{
	if ([content isKindOfClass:NSString.class]) {
		return content;
	}
	if (![content isKindOfClass:NSArray.class] || [content count] == 0) {
		return nil;
	}
	NSMutableArray<NSString *> *texts = [NSMutableArray array];
	for (NSDictionary *part in content) {
		BOOL isText = [part isKindOfClass:NSDictionary.class] && [part[@"text"] isKindOfClass:NSString.class]
			&& ([part[@"type"] isEqual:@"text"] || [part[@"type"] isEqual:@"input_text"]);
		if (!isText) {
			return nil;
		}
		[texts addObject:part[@"text"]];
	}
	return [texts componentsJoinedByString:@"\n"];
}

/*! The request's NFKParameterReasoningDeadline, or nil. */
static NSString *NFKResponsesReasoningDeadline(NFKInferenceRequest *request)
{
	id deadline = request.parameters[NFKParameterReasoningDeadline];
	return [deadline isKindOfClass:NSString.class] && [deadline length] > 0 ? deadline : nil;
}

/*! The configuration_update item that renews the request's reasoning deadline, or nil when the
	request renews none. */
static NSDictionary *NFKResponsesDeadlineRenewal(NFKInferenceRequest *request)
{
	NSString *deadline = NFKResponsesReasoningDeadline(request);
	if (deadline == nil || !NFKRemoteBool(request.parameters[NFKParameterRenewsReasoningDeadline])) {
		return nil;
	}
	return @{ @"type": @"configuration_update", @"reasoning": @{ @"experimental": @{ @"persistent": @{ @"deadline": deadline } } } };
}

/*! The execution of the first video the input items name, an input_video_reference part or a
	replayed video_read_call, or nil when they name none. */
static NSString *NFKResponsesVideoReadExecution(NSArray *items)
{
	for (NSDictionary *item in [items isKindOfClass:NSArray.class] ? items : @[]) {
		if (![item isKindOfClass:NSDictionary.class]) {
			continue;
		}
		NSMutableArray *candidates = [NSMutableArray arrayWithObject:item];
		if ([item[@"content"] isKindOfClass:NSArray.class]) {
			[candidates addObjectsFromArray:item[@"content"]];
		}
		for (NSDictionary *candidate in candidates) {
			BOOL names = [candidate isKindOfClass:NSDictionary.class]
				&& ([candidate[@"type"] isEqual:@"input_video_reference"] || [candidate[@"type"] isEqual:@"video_read_call"]);
			if (names) {
				return [candidate[@"execution"] isKindOfClass:NSString.class] ? candidate[@"execution"] : @"server";
			}
		}
	}
	return nil;
}

/*! Whether a tool of the wire type is among the tools. */
static BOOL NFKResponsesHasToolOfType(NSArray *tools, NSString *type)
{
	for (NSDictionary *tool in [tools isKindOfClass:NSArray.class] ? tools : @[]) {
		if ([tool isKindOfClass:NSDictionary.class] && [tool[@"type"] isEqual:type]) {
			return YES;
		}
	}
	return NO;
}

@interface NFKRemoteResponsesBackend ()
@property (nonatomic, strong, readonly) NFKRemoteFieldRefusals *fieldRefusals;
@end

@implementation NFKRemoteResponsesBackend

@synthesize session = _session;

+ (instancetype)backendWithEndpointURL:(nullable NSURL *)endpointURL
{
	NFKRemoteResponsesBackend *backend = [[self alloc] init];
	backend.endpointURL = endpointURL;
	return backend;
}

+ (nullable instancetype)backendForProvider:(NFKRemoteProvider *)provider
									 apiKey:(nullable NSString *)apiKey
								  modelName:(nullable NSString *)modelName
{
	NSArray<NSString *> *serving = @[ @"openai", @"xai", @"groq", @"deepseek", @"openrouter",
									  @"opencode", @"opencode-go", @"lmstudio", @"ollama", @"vllm", @"llamacpp", @"perplexity",
									  @"meta" ];
	if (![serving containsObject:provider.identifier]) {
		return nil;
	}
	BOOL agent = provider.apiStyle == NFKRemoteAPIStylePerplexityAgent;
	NFKRemoteResponsesBackend *backend = [self backendWithEndpointURL:[provider URLForPath:agent ? @"agent" : @"responses"]];
	backend.dialect = agent ? NFKRemoteResponsesDialectPerplexityAgent : NFKRemoteResponsesDialectStandard;
	NSURLSession *pinned = NFKRemotePinnedSessionForProvider(provider);
	if (pinned != nil) {
		backend.session = pinned;
	}
	backend.apiKey = apiKey;
	backend.modelName = modelName;
	backend.sessionHeaderName = provider.sessionHeaderName;
	backend.readsVideoThroughTool = [provider.identifier isEqualToString:@"openai"];
	backend.readsAudio = [provider.identifier isEqualToString:@"openai"];
	return backend;
}

- (instancetype)init
{
	self = [super init];
	if (self != nil) {
		_timeout = 600.0;
		_pollInterval = 2.0;
		_maximumVideoReadTurns = 32;
		_fieldRefusals = [[NFKRemoteFieldRefusals alloc] initWithFields:NFKRemoteSamplingFields()];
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
	return self.endpointURL != nil;
}

- (NSString *)backendIdentifier
{
	return @"remote-responses";
}

// Skills are Perplexity's alone; the standard dialect leaves them out.
- (NSSet<NSString *> *)supportedParameterKeys
{
	NSMutableSet<NSString *> *keys = [NFKResponsesMappedParameters() mutableCopy];
	if (self.dialect != NFKRemoteResponsesDialectPerplexityAgent) {
		[keys removeObject:NFKParameterSkills];
	}
	return keys;
}

- (NSSet<NSString *> *)supportedInputKeys
{
	NSMutableSet<NSString *> *keys = [NSMutableSet setWithArray:@[ NFKInputPrompt, NFKInputMessages, NFKInputImage, NFKInputImages,
																   NFKInputVideo, NFKInputDocument, NFKInputDocuments ]];
	if (self.readsAudio) {
		[keys addObjectsFromArray:@[ NFKInputAudio, NFKInputAudios ]];
	}
	return keys;
}

/*! nil where a video the model reads through a tool takes a turn for each part it asks for, and where the
	service's limit leaves the reasoning out. */
- (nullable NSNumber *)maximumOutputTokenCountForRequest:(NFKInferenceRequest *)request
{
	BOOL readsVideoInTurns = [request inputForKey:NFKInputVideo] != nil && (self.readsVideoLocally || self.readsVideoThroughTool);
	if (readsVideoInTurns || !NFKRemoteOutputLimitBoundsCharge(self.modelName, self.endpointURL)) {
		return nil;
	}
	return request.parameters[NFKParameterMaxTokens];
}

- (NSSet<NSString *> *)supportedOutputKeys
{
	return [NSSet setWithArray:@[ NFKOutputText, NFKOutputStructured, NFKOutputReasoning, NFKOutputToolCalls,
								  NFKOutputAssistantMessage, NFKOutputCitations, NFKOutputServerToolResults,
								  NFKOutputImage, NFKOutputImages, NFKOutputResponseIdentifier, NFKOutputUsage, NFKOutputCost, NFKOutputFinishReason,
								  NFKOutputReasoningDeadline, NFKOutputToolTurnLimitReached, NFKRemoteBackendRawKey ]];
}

- (nullable NFKInferenceResult *)runInferenceForRequest:(NFKInferenceRequest *)request
												  error:(NSError * _Nullable *)outError
{
	NFKResponsesTurns *turns = [self turnsForRequest:request delivery:NFKResponsesDeliveryWhole error:outError];
	NSDictionary *reply = nil;
	do {
		reply = turns != nil ? [self replyToBody:turns.body forRequest:request error:outError] : nil;
		BOOL background = [self runsInBackgroundForRequest:request];
		while (reply != nil && background && ![self replyHasEnded:reply]) {
			reply = [self replyByPollingAfterReply:reply error:outError];
		}
	} while (reply != nil && [turns continueAfterReply:reply]);
	return reply != nil ? [self resultOfTurns:turns request:request error:outError] : nil;
}

// A reply that reports an error may carry no status, and polling it would never end.
- (BOOL)replyHasEnded:(NSDictionary *)reply
{
	return NFKResponsesIsTerminalStatus(reply[@"status"]) || [self replyReportsError:reply];
}

// A turn with a reasoning deadline can outlast any connection, so it runs as a background job.
- (BOOL)runsInBackgroundForRequest:(NFKInferenceRequest *)request
{
	return self.runsInBackground || NFKResponsesReasoningDeadline(request) != nil;
}

- (NFKInferenceJob *)submitInferenceJobForRequest:(NFKInferenceRequest *)request
{
	NFKInferenceJob *job = [[NFKInferenceJob alloc] init];
	if ([self runsInBackgroundForRequest:request]) {
		NFKJobDispatchGuarded(job, ^{
			[self runBackgroundJob:job forRequest:request];
		});
		return job;
	}
	NSError *error = nil;
	NFKResponsesTurns *turns = [self turnsForRequest:request delivery:NFKResponsesDeliveryStream error:&error];
	NSURLRequest *urlRequest = turns != nil ? [self urlRequestWithBody:turns.body forRequest:request error:&error] : nil;
	if (urlRequest == nil) {
		[self finishJob:job result:nil error:error];
		return job;
	}
	[job reportProgress:-1.0];
	if (turns.readsVideo) {
		NFKJobDispatchGuarded(job, ^{
			[self streamTurns:turns job:job forRequest:request];
		});
		return job;
	}
	[self streamURLRequest:urlRequest turns:turns intoJob:job forRequest:request attempts:[[NFKRemoteStreamAttempts alloc] init]];
	return job;
}

/*! Streams the one response of a run that reads no clip. A stream refused for a field the backend can leave
	out starts again without it, as the next of attempts. */
- (void)streamURLRequest:(NSURLRequest *)urlRequest
				   turns:(NFKResponsesTurns *)turns
				 intoJob:(NFKInferenceJob *)job
			  forRequest:(NFKInferenceRequest *)request
				attempts:(NFKRemoteStreamAttempts *)attempts
{
	NSUInteger attempt = [attempts beginAttempt];
	void (^cancel)(void) = [self streamURLRequest:urlRequest job:job completion:^(NFKResponsesStream *stream, NSError * _Nullable failure) {
		NFKJobRunGuarded(job, ^{
			BOOL again = job.status != NFKInferenceJobStatusCancelled && [self.fieldRefusals recordFailure:failure ofRequest:urlRequest];
			NSURLRequest *retry = again ? [self urlRequestWithBody:turns.body forRequest:request error:NULL] : nil;
			if (retry != nil) {
				[self streamURLRequest:retry turns:turns intoJob:job forRequest:request attempts:attempts];
				return;
			}
			NSError *resultError = failure;
			NFKInferenceResult *result = failure == nil ? [self resultOfStream:stream turns:turns request:request error:&resultError] : nil;
			[self finishJob:job result:result error:resultError];
		});
	}];
	[attempts setCancellation:cancel ofAttempt:attempt forJob:job];
}

- (void)finishJob:(NFKInferenceJob *)job result:(nullable NFKInferenceResult *)result error:(nullable NSError *)error
{
	if (result != nil) {
		[job finishWithResult:result];
	} else {
		[job finishWithError:error ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"the responses call failed"]];
	}
}

/*! Streams one response into the job's partial result, and returns the block that cancels it.
	completion runs once, with the stream's events added up or the error that ended it. */
- (void (^)(void))streamURLRequest:(NSURLRequest *)urlRequest
							   job:(NFKInferenceJob *)job
						completion:(void (^)(NFKResponsesStream *stream, NSError * _Nullable failure))completion
{
	NFKResponsesStream *stream = [[NFKResponsesStream alloc] init];
	return [self streamRequest:urlRequest lineHandler:^(NSString *line) {
		NSString *payload = [NFKRemoteTransport SSEDataForLine:line];
		id event = payload != nil ? [NSJSONSerialization JSONObjectWithData:[payload dataUsingEncoding:NSUTF8StringEncoding] options:0 error:NULL] : nil;
		if ([event isKindOfClass:NSDictionary.class] && [stream takeEvent:event]) {
			[job reportProgress:-1.0 partialResult:stream.partialResult];
		}
	} completionHandler:^(NSHTTPURLResponse * _Nullable response, NSData * _Nullable errorBody, NSError * _Nullable streamError) {
		NSError *failure = streamError ?: [NFKRemoteTransport errorForResponse:response data:errorBody];
		if (failure == nil && stream.failure != nil) {
			failure = [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:stream.failure];
		}
		completion(stream, failure);
	}];
}

// A service that ends the stream with no completed event leaves the text as the reply.
- (nullable NFKInferenceResult *)resultOfStream:(NFKResponsesStream *)stream
										  turns:(NFKResponsesTurns *)turns
										request:(NFKInferenceRequest *)request
										  error:(NSError * _Nullable *)outError
{
	if (stream.reply == nil) {
		return [NFKInferenceResult resultWithOutputs:@{ NFKOutputText: stream.partialResult.text ?: @"" }];
	}
	if (turns.reply == nil) {
		[turns continueAfterReply:stream.reply];
	}
	return [self resultOfTurns:turns request:request error:outError];
}

// The responses of a run that reads the app's clip stream one after another on this thread, which
// decodes between them. Cancelling wakes the wait whether or not the transport reports the end.
- (void)streamTurns:(NFKResponsesTurns *)turns job:(NFKInferenceJob *)job forRequest:(NFKInferenceRequest *)request
{
	NFKResponsesStream *stream = nil;
	NSError *error = nil;
	BOOL again = NO;
	do {
		NSURLRequest *urlRequest = [self urlRequestWithBody:turns.body forRequest:request error:&error];
		if (urlRequest == nil) {
			break;
		}
		__block NFKResponsesStream *finished = nil;
		__block NSError *failure = nil;
		dispatch_semaphore_t ended = dispatch_semaphore_create(0);
		void (^cancel)(void) = [self streamURLRequest:urlRequest job:job completion:^(NFKResponsesStream *read, NSError * _Nullable streamFailure) {
			finished = read;
			failure = streamFailure;
			dispatch_semaphore_signal(ended);
		}];
		job.cancellationHandler = ^{
			cancel();
			dispatch_semaphore_signal(ended);
		};
		if (job.status == NFKInferenceJobStatusCancelled) {
			cancel();
			return;
		}
		dispatch_semaphore_wait(ended, DISPATCH_TIME_FOREVER);
		if (job.status == NFKInferenceJobStatusCancelled) {
			return;
		}
		error = failure;
		stream = finished;
		again = [self.fieldRefusals recordFailure:failure ofRequest:urlRequest];
	} while (again || (error == nil && stream.reply != nil && [turns continueAfterReply:stream.reply]));
	NFKInferenceResult *result = error == nil ? [self resultOfStream:stream turns:turns request:request error:&error] : nil;
	[self finishJob:job result:result error:error];
}

- (NFKSteerableInferenceJob *)submitSteerableJobForRequest:(NFKInferenceRequest *)request
{
	NFKSteerableInferenceJob *job = [[NFKSteerableInferenceJob alloc] init];
	NSError *error = nil;
	NFKResponsesTurns *turns = [self turnsForRequest:request delivery:NFKResponsesDeliverySocket error:&error];
	if (turns == nil) {
		[self finishJob:job result:nil error:error];
		return job;
	}
	// The connection keeps the run's responses, stored or not, and input that waits for an answer goes
	// with the response it names.
	turns.replaysHistory = NO;
	NFKResponsesSocketRun *run = [[NFKResponsesSocketRun alloc] initWithJob:job socket:[self socketForRequest:[self socketURLRequestForRequest:request]]
																	 turns:turns
															 steeringItems:^NSArray<NSDictionary *> *(NFKInferenceRequest *steering, NSError **outError) {
		return [self steeringItemsForRequest:steering error:outError];
	} result:^NFKInferenceResult *(NFKResponsesTurns *finished, NSError **outError) {
		return [self resultOfTurns:finished request:request error:outError];
	}];
	[run start];
	return job;
}

// A background job is created, then polled until it ends; cancelling the job cancels it on the
// service too.
- (void)runBackgroundJob:(NFKInferenceJob *)job forRequest:(NFKInferenceRequest *)request
{
	NSError *error = nil;
	NFKResponsesTurns *turns = [self turnsForRequest:request delivery:NFKResponsesDeliveryWhole error:&error];
	NSDictionary *reply = nil;
	do {
		reply = turns != nil ? [self replyOfBackgroundTurn:turns job:job forRequest:request error:&error] : nil;
		if (job.status == NFKInferenceJobStatusCancelled) {
			return;
		}
	} while (reply != nil && [turns continueAfterReply:reply]);
	[self finishJob:job result:reply != nil ? [self resultOfTurns:turns request:request error:&error] : nil error:error];
}

- (nullable NSDictionary *)replyOfBackgroundTurn:(NFKResponsesTurns *)turns
											 job:(NFKInferenceJob *)job
									  forRequest:(NFKInferenceRequest *)request
										   error:(NSError * _Nullable *)outError
{
	NSDictionary *reply = [self replyToBody:turns.body forRequest:request error:outError];
	NSString *identifier = [reply[@"id"] isKindOfClass:NSString.class] ? reply[@"id"] : nil;
	if (identifier != nil) {
		job.cancellationHandler = ^{
			NSMutableURLRequest *cancel = [NSMutableURLRequest requestWithURL:[[self.endpointURL URLByAppendingPathComponent:identifier]
																				URLByAppendingPathComponent:@"cancel"]];
			cancel.HTTPMethod = @"POST";
			[NFKRemoteTransport authorizeRequest:cancel apiKey:self.apiKey style:NFKRemoteAPIStyleOpenAIChat];
			NFKRemoteApplySessionHeader(cancel, self.sessionHeaderName, nil, self);
			[self sendRequest:cancel response:NULL error:NULL];
		};
	}
	while (reply != nil && ![self replyHasEnded:reply]) {
		if (job.status == NFKInferenceJobStatusCancelled) {
			return nil;
		}
		[job reportProgress:-1.0];
		reply = [self replyByPollingAfterReply:reply error:outError];
	}
	return reply;
}

#pragma mark Request

/*! The run a request starts, its first body built, or nil with an error. */
- (nullable NFKResponsesTurns *)turnsForRequest:(NFKInferenceRequest *)request
									   delivery:(NFKResponsesDelivery)delivery
										  error:(NSError * _Nullable *)outError
{
	NFKResponsesVideoReader *videoReader = nil;
	if ([self readsVideoLocallyForRequest:request]) {
		id video = [request inputForKey:NFKInputVideo];
		NSURL *fileURL = [video isKindOfClass:NFKVideoAsset.class] ? [(NFKVideoAsset *)video fileURL] : video;
		if (![fileURL isKindOfClass:NSURL.class] || !fileURL.isFileURL) {
			return [self fail:outError code:kNFKError_InferenceMissingInput reason:@"the video under NFKInputVideo has no file to read"];
		}
		videoReader = [[NFKResponsesVideoReader alloc] initWithFileURL:fileURL];
	}
	NSDictionary<NSString *, id> *body = [self bodyForRequest:request delivery:delivery videoReader:videoReader error:outError];
	if (body == nil) {
		return nil;
	}
	return [[NFKResponsesTurns alloc] initWithBody:body videoReader:videoReader maximumReadTurns:self.maximumVideoReadTurns];
}

// A frame count asks for sampled frames, as it does on the backends that send a clip whole.
- (BOOL)readsVideoLocallyForRequest:(NFKInferenceRequest *)request
{
	return self.readsVideoLocally && [request inputForKey:NFKInputVideo] != nil
		&& ![request.parameters[NFKParameterVideoFrameCount] isKindOfClass:NSNumber.class];
}

- (nullable NSDictionary<NSString *, id> *)bodyForRequest:(NFKInferenceRequest *)request
												 delivery:(NFKResponsesDelivery)delivery
											  videoReader:(nullable NFKResponsesVideoReader *)videoReader
													error:(NSError * _Nullable *)outError
{
	if (self.endpointURL == nil) {
		return [self fail:outError code:kNFKError_InferenceNotReady reason:@"no endpoint URL is set"];
	}
	NSMutableDictionary<NSString *, id> *body = [NSMutableDictionary dictionary];
	body[@"model"] = self.modelName;
	NSString *instructions = nil;
	NSArray<NSDictionary *> *items = [self inputItemsForRequest:request videoReader:videoReader instructions:&instructions error:outError];
	if (items == nil) {
		return nil;
	}
	body[@"instructions"] = instructions;
	body[@"input"] = [items arrayByAddingObjectsFromArray:[self inputItemsRecordedWithReplyOf:request]];
	BOOL background = delivery != NFKResponsesDeliverySocket && [self runsInBackgroundForRequest:request];
	[self addParametersOfRequest:request background:background to:body];
	if (delivery == NFKResponsesDeliveryStream) {
		body[@"stream"] = @YES;
	}
	if (background) {
		body[@"background"] = @YES;
	}
	if (videoReader != nil && delivery != NFKResponsesDeliverySocket && [body[@"store"] isEqual:@NO]) {
		[self addEncryptedReasoningTo:body];
	}
	return body;
}

// A run that sends its history again needs the reasoning in it, which the service returns encrypted
// when asked.
- (void)addEncryptedReasoningTo:(NSMutableDictionary<NSString *, id> *)body
{
	NSArray *include = [body[@"include"] isKindOfClass:NSArray.class] ? body[@"include"] : @[];
	if (![include containsObject:@"reasoning.encrypted_content"]) {
		body[@"include"] = [include arrayByAddingObject:@"reasoning.encrypted_content"];
	}
}

- (nullable NSMutableURLRequest *)urlRequestForRequest:(NFKInferenceRequest *)request
											  delivery:(NFKResponsesDelivery)delivery
												 error:(NSError * _Nullable *)outError
{
	NSDictionary<NSString *, id> *body = [self bodyForRequest:request delivery:delivery videoReader:nil error:outError];
	return body != nil ? [self urlRequestWithBody:body forRequest:request error:outError] : nil;
}

// Every turn's body comes through here, so a field refused on one turn stays out of the next.
- (nullable NSMutableURLRequest *)urlRequestWithBody:(NSDictionary<NSString *, id> *)body
										  forRequest:(NFKInferenceRequest *)request
											   error:(NSError * _Nullable *)outError
{
	NSMutableDictionary<NSString *, id> *accepted = [body mutableCopy];
	[self.fieldRefusals removeRefusedFieldsFrom:accepted endpointURL:self.endpointURL];
	NSError *encodeError = nil;
	NSData *payload = [NFKRemoteTransport JSONDataWithObject:accepted error:&encodeError];
	if (payload == nil) {
		if (outError != NULL) { *outError = encodeError; }
		return nil;
	}
	NSMutableURLRequest *urlRequest = [NSMutableURLRequest requestWithURL:self.endpointURL];
	urlRequest.HTTPMethod = @"POST";
	urlRequest.timeoutInterval = self.timeout;
	urlRequest.HTTPBody = payload;
	[urlRequest setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
	if ([body[@"stream"] isEqual:@YES]) {
		[urlRequest setValue:@"text/event-stream" forHTTPHeaderField:@"Accept"];
	}
	[NFKRemoteTransport authorizeRequest:urlRequest apiKey:self.apiKey style:NFKRemoteAPIStyleOpenAIChat];
	NFKRemoteApplySessionHeader(urlRequest, self.sessionHeaderName, request, self);
	return urlRequest;
}

- (NSURLRequest *)socketURLRequestForRequest:(NFKInferenceRequest *)request
{
	NSURLComponents *components = [NSURLComponents componentsWithURL:self.endpointURL resolvingAgainstBaseURL:YES];
	components.scheme = [components.scheme.lowercaseString isEqualToString:@"http"] ? @"ws" : @"wss";
	NSMutableURLRequest *urlRequest = [NSMutableURLRequest requestWithURL:components.URL ?: self.endpointURL];
	urlRequest.timeoutInterval = MAX(self.timeout, NFKResponsesSocketTimeout);
	[NFKRemoteTransport authorizeRequest:urlRequest apiKey:self.apiKey style:NFKRemoteAPIStyleOpenAIChat];
	NFKRemoteApplySessionHeader(urlRequest, self.sessionHeaderName, request, self);
	return urlRequest;
}

/*! A steering request's input items, or nil with an error. The service takes user messages alone, so any
	other turn is refused here. */
- (nullable NSArray<NSDictionary *> *)steeringItemsForRequest:(NFKInferenceRequest *)request error:(NSError * _Nullable *)outError
{
	NSString *instructions = nil;
	NSArray<NSDictionary *> *items = [self inputItemsForRequest:request videoReader:nil instructions:&instructions error:outError];
	BOOL othersTurn = instructions != nil;
	for (NSDictionary *item in items) {
		othersTurn = othersTurn || ![item[@"role"] isEqual:@"user"];
	}
	if (items != nil && othersTurn) {
		return [self fail:outError code:kNFKError_InferenceUnsupported
				   reason:@"steering takes the user's messages alone, not a system or assistant turn or a tool's result"];
	}
	return items;
}

// A system turn of text becomes instructions; each other turn an input message whose text is input_text
// (output_text for the assistant's); the media ride on the last user turn. A tool conversation's
// calls are function_call items and their answers function_call_output items; an assistant turn this
// endpoint wrote replays its own output items, reasoning included. A message that is an input item
// (a type and no role) goes as written.
- (nullable NSArray<NSDictionary *> *)inputItemsForRequest:(NFKInferenceRequest *)request
											   videoReader:(nullable NFKResponsesVideoReader *)videoReader
											  instructions:(NSString * _Nullable * _Nonnull)outInstructions
													 error:(NSError * _Nullable *)outError
{
	NFKRemoteAttachments *attachments = [NFKRemoteAttachments attachmentsForRequest:videoReader != nil ? [self requestWithoutVideo:request] : request
																			  error:outError];
	if (attachments == nil) {
		return nil;
	}
	if (attachments.audioClips.count > 0 && !self.readsAudio) {
		return [self fail:outError code:kNFKError_InferenceUnsupported
				   reason:@"the Responses API takes no audio; use a chat backend with an audio model"];
	}
	NSArray *messages = request.messages;
	if (messages.count == 0 && request.prompt.length > 0) {
		messages = @[ @{ @"role": @"user", @"content": request.prompt } ];
	}
	NSMutableArray *items = [NSMutableArray array];
	NSMutableArray<NSString *> *instructions = [NSMutableArray array];
	for (NSDictionary *message in messages) {
		if (![message isKindOfClass:NSDictionary.class]) {
			continue;
		}
		if (message[@"role"] == nil && [message[@"type"] isKindOfClass:NSString.class]) {
			[items addObject:NFKMessageWithoutMetadata(message)];
			continue;
		}
		NSString *systemText = [message[@"role"] isEqual:@"system"] ? NFKResponsesSystemText(message[@"content"]) : nil;
		if (systemText != nil) {
			[instructions addObject:systemText];
			continue;
		}
		if ([self addToolTurn:message to:items]) {
			continue;
		}
		NSString *partType = [message[@"role"] isEqual:@"assistant"] ? @"output_text" : @"input_text";
		id content = message[@"content"];
		NSArray *parts = [content isKindOfClass:NSString.class] ? @[ @{ @"type": partType, @"text": content } ]
					   : [content isKindOfClass:NSArray.class] ? content : @[];
		[items addObject:@{ @"role": message[@"role"] ?: @"user", @"content": parts }];
	}
	if (items.count == 0) {
		return [self fail:outError code:kNFKError_InferenceMissingInput reason:@"the request carries neither a prompt nor messages"];
	}
	if (instructions.count > 0) {
		*outInstructions = [instructions componentsJoinedByString:@"\n\n"];
	}
	if (!attachments.isEmpty || videoReader != nil) {
		NSInteger last = -1;
		for (NSInteger index = (NSInteger)items.count - 1; index >= 0; index--) {
			if ([items[index][@"role"] isEqual:@"user"]) {
				last = index;
				break;
			}
		}
		if (last < 0) {
			return [self fail:outError code:kNFKError_InferenceMissingInput reason:@"no user message to attach the media to"];
		}
		// A recorded or caller-written item can state its content as a string.
		id content = items[last][@"content"];
		NSMutableArray *parts = [content isKindOfClass:NSArray.class] ? [content mutableCopy] : [NSMutableArray array];
		if ([content isKindOfClass:NSString.class]) {
			[parts addObject:@{ @"type": @"input_text", @"text": content }];
		}
		for (NSData *png in attachments.imagePNGs) {
			[parts addObject:@{ @"type": @"input_image",
								@"image_url": [@"data:image/png;base64," stringByAppendingString:[png base64EncodedStringWithOptions:0]] }];
		}
		if (videoReader != nil) {
			[parts addObject:videoReader.referencePart];
		}
		for (NFKRemoteAudioClip *clip in attachments.audioClips) {
			[parts addObject:[self audioPartForClip:clip]];
		}
		for (NSDictionary *document in attachments.documents) {
			[parts addObject:[self filePartForDocument:document]];
		}
		NSMutableDictionary *message = [items[last] mutableCopy];
		message[@"content"] = parts;
		items[last] = message;
	}
	return items;
}

- (NFKInferenceRequest *)requestWithoutVideo:(NFKInferenceRequest *)request
{
	NSMutableDictionary<NSString *, id> *inputs = [request.inputs mutableCopy];
	[inputs removeObjectForKey:NFKInputVideo];
	return [NFKInferenceRequest requestWithInputs:inputs parameters:request.parameters outputModality:request.outputModality];
}

// Each MCP server is an mcp tool the service calls itself. Passing a server is the caller's consent,
// so its calls need no approval round trip.
- (void)addMCPServersOf:(NSDictionary *)parameters to:(NSMutableDictionary *)body
{
	NSArray *servers = parameters[NFKParameterMCPServers];
	NSMutableArray *tools = [body[@"tools"] mutableCopy] ?: [NSMutableArray array];
	for (NSDictionary *server in [servers isKindOfClass:NSArray.class] ? servers : @[]) {
		NSString *url = [server isKindOfClass:NSDictionary.class] ? [server[@"url"] description] : nil;
		NSString *name = [server isKindOfClass:NSDictionary.class] && [server[@"name"] isKindOfClass:NSString.class] ? server[@"name"] : nil;
		if (url.length == 0 || name.length == 0) {
			continue;
		}
		NSMutableDictionary *tool = [NSMutableDictionary dictionaryWithDictionary:@{ @"type": @"mcp", @"server_label": name,
																					@"server_url": url, @"require_approval": @"never" }];
		tool[@"authorization"] = server[@"authorizationToken"];
		tool[@"allowed_tools"] = [server[@"allowedTools"] isKindOfClass:NSArray.class] ? server[@"allowedTools"] : nil;
		tool[@"server_description"] = server[@"description"];
		[tools addObject:tool];
	}
	if (tools.count > 0) {
		body[@"tools"] = tools;
	}
}

- (BOOL)addToolTurn:(NSDictionary *)message to:(NSMutableArray *)items
{
	if (NFKMessageIsToolResult(message)) {
		[items addObject:@{ @"type": @"function_call_output", @"call_id": NFKToolMessageCallIdentifier(message),
							@"output": [self functionOutputFor:message] }];
		return YES;
	}
	if (![message[@"role"] isEqual:@"assistant"]) {
		return NO;
	}
	id recorded = NFKMessageProviderTurn(message, NFKProviderTurnFormatOpenAIResponses, self.endpointURL.absoluteString);
	if ([recorded isKindOfClass:NSArray.class]) {
		for (id item in recorded) {
			if ([item isKindOfClass:NSDictionary.class]) {
				[items addObject:item];
			}
		}
		return YES;
	}
	if (![message[@"tool_calls"] isKindOfClass:NSArray.class]) {
		return NO;
	}
	if ([message[@"content"] isKindOfClass:NSString.class] && [message[@"content"] length] > 0) {
		[items addObject:@{ @"role": @"assistant", @"content": @[ @{ @"type": @"output_text", @"text": message[@"content"] } ] }];
	}
	for (NSDictionary *call in [NFKToolMessages toolCallsOfAssistantMessage:message]) {
		[items addObject:@{ @"type": @"function_call", @"call_id": call[@"id"], @"name": call[@"name"], @"arguments": call[@"argumentsJSON"] }];
	}
	return YES;
}

// The output is the answer's text, or text and images as input parts when the tool returned images.
// The item has no error flag, so a failed call says so in its text.
- (id)functionOutputFor:(NSDictionary *)message
{
	NSString *text = NFKToolMessageText(message);
	if (NFKToolMessageIsError(message)) {
		text = [@"Error: " stringByAppendingString:text];
	}
	NSArray<NSData *> *images = NFKToolMessageImagePNGs(message);
	if (images.count == 0) {
		return text;
	}
	NSMutableArray *parts = [NSMutableArray arrayWithObject:@{ @"type": @"input_text", @"text": text }];
	for (NSData *png in images) {
		[parts addObject:@{ @"type": @"input_image",
							@"image_url": [@"data:image/png;base64," stringByAppendingString:[png base64EncodedStringWithOptions:0]] }];
	}
	return parts;
}

// OpenAI names .mp3 audio/mpeg and .m4a audio/mp4; any other extension goes as audio/{extension},
// unchecked, so a format the service adds needs no change here. Raw PCM states its sample rate.
- (NSDictionary *)audioPartForClip:(NFKRemoteAudioClip *)clip
{
	NSDictionary<NSString *, NSString *> *mediaSubtypes = @{ @"mp3": @"mpeg", @"m4a": @"mp4" };
	NSString *mediaType = [@"audio/" stringByAppendingString:mediaSubtypes[clip.format] ?: clip.format];
	NSMutableDictionary *part = [NSMutableDictionary dictionaryWithObject:@"input_audio" forKey:@"type"];
	part[@"audio_url"] = [NSString stringWithFormat:@"data:%@;base64,%@", mediaType, [clip.data base64EncodedStringWithOptions:0]];
	if ([clip.format isEqualToString:@"pcm"]) {
		NSMutableDictionary *pcm = [NSMutableDictionary dictionaryWithObject:mediaType forKey:@"type"];
		pcm[@"sample_rate"] = clip.sampleRate > 0 ? @(llround(clip.sampleRate)) : nil;
		part[@"format"] = pcm;
	}
	return part;
}

- (NSDictionary *)filePartForDocument:(NSDictionary *)document
{
	NFKRemoteFile *file = document[@"fileReference"];
	if (file != nil && self.readsVideoThroughTool && [file.mimeType hasPrefix:@"video/"]) {
		return @{ @"type": @"input_video_reference", @"execution": @"server", @"file_id": file.identifier };
	}
	if (file != nil && self.readsAudio && [file.mimeType hasPrefix:@"audio/"]) {
		return @{ @"type": @"input_audio", @"file_id": file.identifier };
	}
	if (file != nil) {
		return [file.mimeType hasPrefix:@"image/"] ? @{ @"type": @"input_image", @"file_id": file.identifier }
												   : @{ @"type": @"input_file", @"file_id": file.identifier };
	}
	NSData *data = document[@"data"];
	if ([document[@"mediaType"] isEqual:@"text/plain"]) {
		NSString *text = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding] ?: @"";
		return @{ @"type": @"input_text", @"text": [NSString stringWithFormat:@"%@:\n%@", document[@"filename"], text] };
	}
	return @{ @"type": @"input_file", @"filename": document[@"filename"],
			  @"file_data": [@"data:application/pdf;base64," stringByAppendingString:[data base64EncodedStringWithOptions:0]] };
}

- (void)addParametersOfRequest:(NFKInferenceRequest *)request background:(BOOL)background to:(NSMutableDictionary *)body
{
	NSDictionary *parameters = request.parameters;
	NSArray *tools = parameters[NFKParameterTools];
	if ([tools isKindOfClass:NSArray.class]) {
		NSMutableArray *wire = [NSMutableArray array];
		for (NSDictionary *tool in tools) {
			if (![tool isKindOfClass:NSDictionary.class]) {
				continue;
			}
			if (tool[@"type"] != nil) {
				[wire addObject:tool];
				continue;
			}
			NSMutableDictionary *function = [NSMutableDictionary dictionaryWithObject:@"function" forKey:@"type"];
			function[@"name"] = tool[@"name"];
			function[@"description"] = tool[@"description"];
			function[@"parameters"] = tool[@"parameters"] ?: @{ @"type": @"object", @"properties": @{} };
			[wire addObject:function];
		}
		body[@"tools"] = wire;
	}
	[self addMCPServersOf:parameters to:body];
	BOOL perplexity = self.dialect == NFKRemoteResponsesDialectPerplexityAgent;
	NSDictionary *schema = parameters[NFKParameterJSONSchema];
	if ([schema isKindOfClass:NSDictionary.class] && perplexity) {
		body[@"response_format"] = @{ @"type": @"json_schema", @"json_schema": @{ @"name": @"response", @"schema": schema } };
	} else if ([schema isKindOfClass:NSDictionary.class]) {
		body[@"text"] = @{ @"format": @{ @"type": @"json_schema", @"name": @"response", @"schema": schema } };
	}
	NSString *effort = [parameters[NFKParameterReasoningEffort] isKindOfClass:NSString.class] ? parameters[NFKParameterReasoningEffort] : nil;
	NSMutableDictionary *reasoning = [NSMutableDictionary dictionary];
	if (effort != nil) {
		NSDictionary<NSString *, NSString *> *levels = @{ NFKReasoningEffortLight: @"low", NFKReasoningEffortModerate: @"medium",
														  NFKReasoningEffortDeep: @"high" };
		reasoning[@"effort"] = levels[effort] ?: effort;
		reasoning[@"summary"] = perplexity ? nil : @"auto";
	}
	NSString *deadline = NFKResponsesReasoningDeadline(request);
	if (deadline != nil) {
		reasoning[@"experimental"] = @{ @"persistent": @{ @"deadline": deadline } };
	}
	if (reasoning.count > 0) {
		body[@"reasoning"] = reasoning;
	}
	[self addServiceToolsForDeadline:deadline to:body];
	// The service refuses a background job that reads video unless it keeps nothing.
	if (background && NFKResponsesHasToolOfType(body[@"tools"], @"video_read")) {
		body[@"store"] = @NO;
	}
	body[@"max_output_tokens"] = parameters[NFKParameterMaxTokens];
	body[@"previous_response_id"] = parameters[NFKParameterPreviousResponseIdentifier];
	[body addEntriesFromDictionary:NFKRemotePromptCacheFields(parameters, YES)];
	if (perplexity) {
		[self addPerplexitySkillsOf:parameters to:body];
	}
	body[@"temperature"] = parameters[NFKParameterTemperature];
	body[@"top_p"] = parameters[NFKParameterTopP];
	NSSet<NSString *> *mapped = NFKResponsesMappedParameters();
	for (NSString *key in parameters) {
		if (![mapped containsObject:key]) {
			body[key] = parameters[key];
		}
	}
	NSDictionary *sent = [body[@"reasoning"] isKindOfClass:NSDictionary.class] ? body[@"reasoning"] : nil;
	if (!NFKRemoteModelTakesSampling(self.modelName, [sent[@"effort"] isKindOfClass:NSString.class] ? sent[@"effort"] : nil)) {
		[body removeObjectsForKeys:NFKRemoteSamplingFields()];
	}
	[self.fieldRefusals removeRefusedFieldsFrom:body endpointURL:self.endpointURL];
}

// The service's clock goes with a reasoning deadline, and its video reader with a video the input
// names, in that video's execution, unless the caller named the tool.
- (void)addServiceToolsForDeadline:(nullable NSString *)deadline to:(NSMutableDictionary *)body
{
	NSMutableArray *tools = [body[@"tools"] mutableCopy] ?: [NSMutableArray array];
	if (deadline != nil && !NFKResponsesHasToolOfType(tools, @"clock")) {
		[tools addObject:@{ @"type": @"clock" }];
	}
	NSString *execution = NFKResponsesVideoReadExecution(body[@"input"]);
	if (execution != nil && !NFKResponsesHasToolOfType(tools, @"video_read")) {
		[tools addObject:@{ @"type": @"video_read", @"execution": execution }];
	}
	if (tools.count > 0) {
		body[@"tools"] = tools;
	}
}

/*! The input items the request adds after its messages, which the reply's assistant turn records
	ahead of its output so a replayed history keeps them in place: the deadline renewal. */
- (NSArray<NSDictionary *> *)inputItemsRecordedWithReplyOf:(NFKInferenceRequest *)request
{
	NSDictionary *renewal = NFKResponsesDeadlineRenewal(request);
	return renewal != nil ? @[ renewal ] : @[];
}

/*! Perplexity's skills: a custom skill as {type: custom, id, version?}, and an entry that carries a
	type (a builtin or inline skill) as written. */
- (void)addPerplexitySkillsOf:(NSDictionary *)parameters to:(NSMutableDictionary *)body
{
	NSArray *entries = [parameters[NFKParameterSkills] isKindOfClass:NSArray.class] ? parameters[NFKParameterSkills] : @[];
	NSMutableArray *skills = [NSMutableArray array];
	for (NSDictionary *entry in entries) {
		if (![entry isKindOfClass:NSDictionary.class]) {
			continue;
		}
		if (entry[@"type"] != nil) {
			[skills addObject:entry];
		} else if ([entry[@"id"] isKindOfClass:NSString.class]) {
			NSMutableDictionary *skill = [NSMutableDictionary dictionaryWithObjectsAndKeys:@"custom", @"type", entry[@"id"], @"id", nil];
			skill[@"version"] = [entry[@"version"] isKindOfClass:NSString.class] ? entry[@"version"] : nil;
			[skills addObject:skill];
		}
	}
	if (skills.count > 0) {
		body[@"skills"] = skills;
	}
}

#pragma mark Token counting

- (nullable NSDictionary<NSString *, id> *)inputTokensBodyForRequest:(NFKInferenceRequest *)request
															   error:(NSError * _Nullable *)outError
{
	return [self turnsForRequest:request delivery:NFKResponsesDeliveryWhole error:outError].body;
}

#pragma mark Output files

- (nullable NSArray<NFKRemoteFile *> *)outputFilesForResponseIdentifier:(NSString *)responseIdentifier
																  error:(NSError * _Nullable *)outError
{
	NSURL *url = [[self.endpointURL URLByAppendingPathComponent:responseIdentifier] URLByAppendingPathComponent:@"files"];
	NSDictionary *list = [self JSONForRequest:[self getRequestForURL:url] error:outError];
	if (list == nil) {
		return nil;
	}
	NSMutableArray<NFKRemoteFile *> *files = [NSMutableArray array];
	for (NSDictionary *entry in [list[@"data"] isKindOfClass:NSArray.class] ? list[@"data"] : @[]) {
		if (![entry isKindOfClass:NSDictionary.class] || ![entry[@"id"] isKindOfClass:NSString.class]) {
			continue;
		}
		NSNumber *bytes = [entry[@"bytes"] isKindOfClass:NSNumber.class] ? entry[@"bytes"] : nil;
		NSNumber *created = [entry[@"created_at"] isKindOfClass:NSNumber.class] ? entry[@"created_at"] : nil;
		[files addObject:[[NFKRemoteFile alloc] initWithIdentifier:entry[@"id"]
														  filename:[entry[@"filename"] isKindOfClass:NSString.class] ? entry[@"filename"] : nil
														 byteCount:bytes.longLongValue
														  mimeType:nil
														   purpose:nil
														 createdAt:created != nil ? [NSDate dateWithTimeIntervalSince1970:created.doubleValue] : nil
														 expiresAt:nil
															   uri:nil
															 state:nil
													  downloadable:YES
															   raw:entry]];
	}
	return files;
}

- (nullable NSData *)contentsOfOutputFileWithIdentifier:(NSString *)fileIdentifier
									 responseIdentifier:(NSString *)responseIdentifier
												  error:(NSError * _Nullable *)outError
{
	NSURL *url = [[[[self.endpointURL URLByAppendingPathComponent:responseIdentifier] URLByAppendingPathComponent:@"files"]
				   URLByAppendingPathComponent:fileIdentifier] URLByAppendingPathComponent:@"content"];
	NSHTTPURLResponse *response = nil;
	NSError *sendError = nil;
	NSData *data = [self sendRequest:[self getRequestForURL:url] response:&response error:&sendError];
	NSError *failure = data == nil ? sendError : [NFKRemoteTransport errorForResponse:response data:data];
	if (failure != nil || data == nil) {
		if (outError != NULL) {
			*outError = failure ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"the file download failed"];
		}
		return nil;
	}
	return data;
}

- (NSURLRequest *)getRequestForURL:(NSURL *)url
{
	NSMutableURLRequest *request = [NSMutableURLRequest requestWithURL:url];
	request.HTTPMethod = @"GET";
	request.timeoutInterval = self.timeout;
	[NFKRemoteTransport authorizeRequest:request apiKey:self.apiKey style:NFKRemoteAPIStyleOpenAIChat];
	NFKRemoteApplySessionHeader(request, self.sessionHeaderName, nil, self);
	return request;
}

- (BOOL)expectsStructured:(NFKInferenceRequest *)request
{
	return [request.parameters[NFKParameterJSONSchema] isKindOfClass:NSDictionary.class];
}

/*! The next reply of an unfinished background response, after the poll interval. A reply with no id or
	no status names nothing to wait for, so it fails the run. */
- (nullable NSDictionary *)replyByPollingAfterReply:(NSDictionary *)reply error:(NSError * _Nullable *)outError
{
	NSString *identifier = [reply[@"id"] isKindOfClass:NSString.class] ? reply[@"id"] : nil;
	if (identifier.length == 0) {
		return [self fail:outError code:kNFKError_InferenceBackendFailure reason:@"the unfinished response has no id to poll"];
	}
	if (![reply[@"status"] isKindOfClass:NSString.class]) {
		return [self fail:outError code:kNFKError_InferenceBackendFailure reason:@"the background response has no status"];
	}
	[NSThread sleepForTimeInterval:self.pollInterval];
	return [self JSONForRequest:[self getRequestForURL:[self.endpointURL URLByAppendingPathComponent:identifier]] error:outError];
}

/*! The reply to body, sent again while the service refuses a field the backend can leave out. */
- (nullable NSDictionary *)replyToBody:(NSDictionary<NSString *, id> *)body
							forRequest:(NFKInferenceRequest *)request
								 error:(NSError * _Nullable *)outError
{
	while (YES) {
		NSError *failure = nil;
		NSURLRequest *urlRequest = [self urlRequestWithBody:body forRequest:request error:&failure];
		NSDictionary *reply = urlRequest != nil ? [self JSONForRequest:urlRequest error:&failure] : nil;
		if (reply != nil) {
			return reply;
		}
		if (urlRequest == nil || ![self.fieldRefusals recordFailure:failure ofRequest:urlRequest]) {
			if (outError != NULL) { *outError = failure; }
			return nil;
		}
	}
}

- (nullable NSDictionary *)JSONForRequest:(NSURLRequest *)request error:(NSError * _Nullable *)outError
{
	NSHTTPURLResponse *response = nil;
	NSError *sendError = nil;
	NSData *data = [self sendRequest:request response:&response error:&sendError];
	NSError *failure = data == nil ? sendError : [NFKRemoteTransport errorForResponse:response data:data];
	if (failure != nil || data == nil) {
		if (outError != NULL) {
			*outError = failure ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"the responses call failed"];
		}
		return nil;
	}
	id reply = [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
	return [reply isKindOfClass:NSDictionary.class] ? reply
		: [self fail:outError code:kNFKError_InferenceBackendFailure reason:@"the response is not a JSON object"];
}

#pragma mark Response

// The reply is a list of output items: messages, reasoning, function calls, each built-in tool's
// call with its result, and the timing items of a turn with a reasoning deadline.
- (nullable NFKInferenceResult *)resultFromReply:(NSDictionary *)reply request:(NFKInferenceRequest *)request error:(NSError * _Nullable *)outError
{
	NFKResponsesTurns *turns = [[NFKResponsesTurns alloc] initWithBody:@{} videoReader:nil maximumReadTurns:0];
	[turns continueAfterReply:reply];
	return [self resultOfTurns:turns request:request error:outError];
}

// The text, the citations, and the function calls are the last response's. The tools the service or
// this backend ran, the reasoning, the images, and the usage are the whole run's.
- (nullable NFKInferenceResult *)resultOfTurns:(NFKResponsesTurns *)turns request:(NFKInferenceRequest *)request error:(NSError * _Nullable *)outError
{
	NSDictionary *reply = turns.reply ?: @{};
	NSString *ended = NFKResponsesFailureForStatus(reply[@"status"]);
	if (ended != nil || [self replyReportsError:reply]) {
		NSString *reason = NFKResponsesFailureReason(reply) ?: ended ?: @"the endpoint reported an error";
		return [self fail:outError code:kNFKError_InferenceBackendFailure reason:reason];
	}
	BOOL expectsStructured = [self expectsStructured:request];
	NSMutableArray<NSString *> *texts = [NSMutableArray array];
	NSMutableArray<NSString *> *summaries = [NSMutableArray array];
	NSMutableArray<NSDictionary *> *toolCalls = [NSMutableArray array];
	NSMutableArray<NSDictionary *> *citations = [NSMutableArray array];
	NSMutableArray<NSDictionary *> *serverTools = [NSMutableArray array];
	NSMutableDictionary<NSString *, NSString *> *deadline = [NSMutableDictionary dictionary];
	NSMutableArray *images = [NSMutableArray array];
	NSArray *lastItems = [reply[@"output"] isKindOfClass:NSArray.class] ? reply[@"output"] : @[];
	NSArray *runItems = [[turns.earlierItems arrayByAddingObjectsFromArray:lastItems] arrayByAddingObjectsFromArray:turns.unsentAnswers];
	NSUInteger earlierCount = turns.earlierItems.count, position = 0;
	NSMutableArray<NSDictionary *> *recordedItems = [NSMutableArray array];
	for (NSDictionary *item in runItems) {
		BOOL earlier = position++ < earlierCount;
		if (![item isKindOfClass:NSDictionary.class]) {
			continue;
		}
		[recordedItems addObject:item];
		if (earlier && [@[ @"message", @"function_call" ] containsObject:item[@"type"] ?: @"message"]) {
			continue;
		}
		NSString *type = [item[@"type"] isKindOfClass:NSString.class] ? item[@"type"] : @"";
		if ([type isEqualToString:@"message"]) {
			for (NSDictionary *part in [item[@"content"] isKindOfClass:NSArray.class] ? item[@"content"] : @[]) {
				if (![part isKindOfClass:NSDictionary.class]) {
					continue;
				}
				if ([part[@"type"] isEqual:@"refusal"]) {
					NSString *refusal = [part[@"refusal"] isKindOfClass:NSString.class] ? part[@"refusal"] : @"the model declined to answer";
					return [self fail:outError code:kNFKError_InferenceRefused reason:refusal];
				}
				if ([part[@"text"] isKindOfClass:NSString.class]) {
					[texts addObject:part[@"text"]];
				}
				[self addCitationsOfPart:part to:citations];
			}
		} else if ([type isEqualToString:@"reasoning"]) {
			for (NSDictionary *summary in [item[@"summary"] isKindOfClass:NSArray.class] ? item[@"summary"] : @[]) {
				if ([summary isKindOfClass:NSDictionary.class] && [summary[@"text"] isKindOfClass:NSString.class]) {
					[summaries addObject:summary[@"text"]];
				}
			}
		} else if ([type isEqualToString:@"function_call"]) {
			NSString *arguments = [item[@"arguments"] isKindOfClass:NSString.class] ? item[@"arguments"] : @"{}";
			id parsed = [NSJSONSerialization JSONObjectWithData:[arguments dataUsingEncoding:NSUTF8StringEncoding] options:0 error:NULL];
			[toolCalls addObject:@{ @"id": item[@"call_id"] ?: item[@"id"] ?: @"", @"name": item[@"name"] ?: @"",
									@"arguments": [parsed isKindOfClass:NSDictionary.class] ? parsed : @{}, @"argumentsJSON": arguments }];
		} else if ([type isEqualToString:@"image_generation_call"]) {
			NSData *bytes = [item[@"result"] isKindOfClass:NSString.class]
				? [[NSData alloc] initWithBase64EncodedString:item[@"result"] options:NSDataBase64DecodingIgnoreUnknownCharacters] : nil;
			CVPixelBufferRef pixelBuffer = bytes != nil ? [NFKImageCoding pixelBufferWithImageData:bytes] : NULL;
			if (pixelBuffer != NULL) {
				[images addObject:(__bridge id)pixelBuffer];
				CVPixelBufferRelease(pixelBuffer);
			}
			[serverTools addObject:@{ @"name": type, @"input": item[@"revised_prompt"] ?: @"", @"raw": item }];
		} else if ([type hasSuffix:@"_call"]) {
			NSMutableDictionary *entry = [NSMutableDictionary dictionaryWithObject:item forKey:@"raw"];
			entry[@"name"] = type;
			entry[@"input"] = item[@"action"] ?: item[@"code"] ?: item[@"queries"] ?: item[@"arguments"] ?: [self readRequestOfVideoCall:item];
			entry[@"output"] = item[@"results"] ?: item[@"outputs"] ?: item[@"output"];
			[serverTools addObject:entry];
		} else if ([type hasSuffix:@"_call_output"]) {
			[self addCallOutput:item to:serverTools];
			if ([type isEqualToString:@"clock_call_output"] && [item[@"output"] isKindOfClass:NSString.class]) {
				deadline[@"currentTime"] = item[@"output"];
			}
		} else if ([type isEqualToString:@"reasoning_deadline"] || [type isEqualToString:@"current_time_reminder"]) {
			[self addTimingItem:item to:deadline];
		} else if ([type hasSuffix:@"_results"] || [type isEqualToString:@"tool_search_output"]) {
			// Perplexity's Agent API reports a tool's run as its result item alone: search_results,
			// fetch_url_results, sandbox_results, and their kin.
			NSMutableDictionary *entry = [NSMutableDictionary dictionaryWithObject:item forKey:@"raw"];
			entry[@"name"] = type;
			entry[@"input"] = item[@"queries"] ?: item[@"code"] ?: item[@"urls"];
			entry[@"output"] = item[@"results"] ?: item[@"stdout"] ?: item[@"output"];
			[serverTools addObject:entry];
		}
	}
	NSMutableDictionary<NSString *, id> *outputs = [NSMutableDictionary dictionaryWithObject:reply forKey:NFKRemoteBackendRawKey];
	NSString *text = [texts componentsJoinedByString:@""];
	if (text.length > 0) {
		outputs[NFKOutputText] = text;
	}
	if (expectsStructured && text.length > 0) {
		id structured = [NSJSONSerialization JSONObjectWithData:[text dataUsingEncoding:NSUTF8StringEncoding] options:0 error:NULL];
		if ([structured isKindOfClass:NSDictionary.class]) {
			outputs[NFKOutputStructured] = structured;
		}
	}
	if (summaries.count > 0) {
		outputs[NFKOutputReasoning] = [summaries componentsJoinedByString:@"\n"];
	}
	if (toolCalls.count > 0) {
		outputs[NFKOutputToolCalls] = toolCalls;
	}
	NSArray *turn = [[self inputItemsRecordedWithReplyOf:request] arrayByAddingObjectsFromArray:recordedItems];
	outputs[NFKOutputAssistantMessage] = NFKAssistantMessage(text, toolCalls, NFKProviderTurnFormatOpenAIResponses,
															 self.endpointURL.absoluteString, turn);
	if (deadline.count > 0) {
		outputs[NFKOutputReasoningDeadline] = [deadline copy];
	}
	if (citations.count > 0) {
		outputs[NFKOutputCitations] = citations;
	}
	if (serverTools.count > 0) {
		outputs[NFKOutputServerToolResults] = serverTools;
	}
	if (images.count > 0) {
		outputs[NFKOutputImage] = images.firstObject;
	}
	if (images.count > 1) {
		outputs[NFKOutputImages] = images;
	}
	if ([reply[@"id"] isKindOfClass:NSString.class]) {
		outputs[NFKOutputResponseIdentifier] = reply[@"id"];
	}
	if (turns.reachedReadLimit) {
		outputs[NFKOutputToolTurnLimitReached] = @YES;
	}
	NSDictionary *usage = turns.usage;
	if (usage != nil) {
		NSDictionary *input = [usage[@"input_tokens_details"] isKindOfClass:NSDictionary.class] ? usage[@"input_tokens_details"] : nil;
		NSDictionary *output = [usage[@"output_tokens_details"] isKindOfClass:NSDictionary.class] ? usage[@"output_tokens_details"] : nil;
		NSDictionary *writes = [input[@"cache_write_tokens_details"] isKindOfClass:NSDictionary.class] ? input[@"cache_write_tokens_details"] : nil;
		NSDictionary *counts = NFKRemoteUsage(usage[@"input_tokens"], input[@"cached_tokens"], usage[@"output_tokens"], output[@"reasoning_tokens"]);
		counts = NFKRemoteUsageWithCacheWrites(counts, input[@"cache_write_tokens"], writes[@"ttl_12h_tokens"]);
		if (counts != nil) {
			outputs[NFKOutputUsage] = counts;
		}
		outputs[NFKOutputCost] = NFKRemoteReportedCost(usage, self.endpointURL);
	}
	// An incomplete reply says why under incomplete_details: max_output_tokens or content_filter.
	NSDictionary *incomplete = [reply[@"incomplete_details"] isKindOfClass:NSDictionary.class] ? reply[@"incomplete_details"] : nil;
	id finish = [reply[@"status"] isEqual:@"incomplete"] ? incomplete[@"reason"] : reply[@"status"];
	return NFKResultWithFinishReason([NFKInferenceResult resultWithOutputs:outputs], finish);
}

/*! What a video_read_call asked of the clip (video_id, start_seconds, end_seconds, modalities, frames,
	compression), or nil for another item. */
- (nullable NSDictionary *)readRequestOfVideoCall:(NSDictionary *)item
{
	if (![item[@"type"] isEqual:@"video_read_call"]) {
		return nil;
	}
	NSMutableDictionary *read = [NSMutableDictionary dictionary];
	for (NSString *key in @[ @"video_id", @"start_seconds", @"end_seconds", @"modalities", @"frames", @"compression" ]) {
		read[key] = item[key];
	}
	return read;
}

// A call's result item names its call by call_id; the result becomes that call's output. A result
// whose call is not in the reply stands alone.
- (void)addCallOutput:(NSDictionary *)item to:(NSMutableArray<NSDictionary *> *)serverTools
{
	id callIdentifier = item[@"call_id"];
	for (NSInteger index = (NSInteger)serverTools.count - 1; index >= 0 && callIdentifier != nil; index--) {
		NSMutableDictionary *entry = [serverTools[index] mutableCopy];
		if (![entry[@"raw"][@"call_id"] isEqual:callIdentifier]) {
			continue;
		}
		entry[@"output"] = item[@"output"];
		serverTools[index] = entry;
		return;
	}
	NSMutableDictionary *entry = [NSMutableDictionary dictionaryWithObject:item forKey:@"raw"];
	entry[@"name"] = item[@"type"];
	entry[@"output"] = item[@"output"];
	[serverTools addObject:entry];
}

- (void)addTimingItem:(NSDictionary *)item to:(NSMutableDictionary<NSString *, NSString *> *)deadline
{
	if ([item[@"type"] isEqual:@"current_time_reminder"]) {
		deadline[@"currentTime"] = [item[@"current_time"] isKindOfClass:NSString.class] ? item[@"current_time"] : deadline[@"currentTime"];
		return;
	}
	deadline[@"deadline"] = [item[@"deadline"] isKindOfClass:NSString.class] ? item[@"deadline"] : nil;
	deadline[@"reason"] = [item[@"reason"] isKindOfClass:NSString.class] ? item[@"reason"] : nil;
}

- (void)addCitationsOfPart:(NSDictionary *)part to:(NSMutableArray<NSDictionary *> *)citations
{
	for (NSDictionary *annotation in [part[@"annotations"] isKindOfClass:NSArray.class] ? part[@"annotations"] : @[]) {
		if (![annotation isKindOfClass:NSDictionary.class] || ![annotation[@"type"] isEqual:@"url_citation"]) {
			continue;
		}
		NSMutableDictionary *citation = [NSMutableDictionary dictionaryWithObject:annotation forKey:@"raw"];
		citation[@"url"] = annotation[@"url"];
		citation[@"title"] = annotation[@"title"];
		citation[@"start"] = annotation[@"start_index"];
		citation[@"end"] = annotation[@"end_index"];
		[citations addObject:citation];
	}
}

- (BOOL)replyReportsError:(NSDictionary *)reply
{
	return NFKRemoteReportsError(reply[@"error"]);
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

- (id<NFKRealtimeSocket>)socketForRequest:(NSURLRequest *)request
{
	return [[NFKRealtimeWebSocket alloc] initWithRequest:request session:self.session];
}

#pragma mark Errors

- (nullable id)fail:(NSError * _Nullable *)outError code:(NFKInferenceError)code reason:(NSString *)reason
{
	if (outError != NULL) {
		*outError = [NFKRemoteTransport errorWithCode:code reason:reason];
	}
	return nil;
}

@end

#pragma mark - Batches

@implementation NFKRemoteResponsesBackend (NFKRemoteBatch)

- (nullable NSString *)batchModelName
{
	return self.modelName;
}

- (nullable NSURLRequest *)batchURLRequestForRequest:(NFKInferenceRequest *)request error:(NSError * _Nullable *)outError
{
	return [self urlRequestForRequest:request delivery:NFKResponsesDeliveryWhole error:outError];
}

- (nullable NFKInferenceResult *)batchResultForReply:(NSDictionary *)reply
											 request:(NFKInferenceRequest *)request
											   error:(NSError * _Nullable *)outError
{
	return [self resultFromReply:reply request:request error:outError];
}

@end
