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
#import "NFKRemoteMediaSupport.h"
#import "NFKToolMessageSupport.h"
#import <InferKit/NFKToolMessages.h>
#import <InferKit/NFKRemoteFileStore.h>
#import "NFKRemoteTransportPrivate.h"
#import "NFKRemoteBatchPrivate.h"
#import "NFKJobGuard.h"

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

/*! The status a background job ends in; any other status is still running. */
static BOOL NFKResponsesIsTerminalStatus(id status)
{
	return [@[ @"completed", @"failed", @"cancelled", @"incomplete" ] containsObject:status ?: @""];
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
	if (deadline == nil || ![request.parameters[NFKParameterRenewsReasoningDeadline] boolValue]) {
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
		[keys addObject:NFKInputAudio];
	}
	return keys;
}

- (NSSet<NSString *> *)supportedOutputKeys
{
	return [NSSet setWithArray:@[ NFKOutputText, NFKOutputStructured, NFKOutputReasoning, NFKOutputToolCalls,
								  NFKOutputAssistantMessage, NFKOutputCitations, NFKOutputServerToolResults,
								  NFKOutputImage, NFKOutputImages, NFKOutputResponseIdentifier, NFKOutputUsage, NFKOutputFinishReason,
								  NFKOutputReasoningDeadline, NFKRemoteBackendRawKey ]];
}

- (nullable NFKInferenceResult *)runInferenceForRequest:(NFKInferenceRequest *)request
												  error:(NSError * _Nullable *)outError
{
	NSMutableURLRequest *urlRequest = [self urlRequestForRequest:request streaming:NO error:outError];
	if (urlRequest == nil) {
		return nil;
	}
	NSDictionary *reply = [self JSONForRequest:urlRequest error:outError];
	BOOL background = [self runsInBackgroundForRequest:request];
	while (reply != nil && background && !NFKResponsesIsTerminalStatus(reply[@"status"])) {
		[NSThread sleepForTimeInterval:self.pollInterval];
		reply = [self JSONForRequest:[self pollRequestForReply:reply] error:outError];
	}
	return reply != nil ? [self resultFromReply:reply request:request error:outError] : nil;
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
	NSMutableURLRequest *urlRequest = [self urlRequestForRequest:request streaming:YES error:&error];
	if (urlRequest == nil) {
		[job finishWithError:error ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"the responses call failed"]];
		return job;
	}
	[job reportProgress:-1.0];
	NSMutableString *text = [NSMutableString string];
	NSMutableString *reasoning = [NSMutableString string];
	__block NSDictionary *completed = nil;
	__block NSString *streamFailure = nil;
	__block BOOL finished = NO;
	void (^cancel)(void) = [self streamRequest:urlRequest lineHandler:^(NSString *line) {
		NSString *payload = [NFKRemoteTransport SSEDataForLine:line];
		id event = payload != nil ? [NSJSONSerialization JSONObjectWithData:[payload dataUsingEncoding:NSUTF8StringEncoding] options:0 error:NULL] : nil;
		if (finished || ![event isKindOfClass:NSDictionary.class]) {
			return;
		}
		NSString *type = [event[@"type"] isKindOfClass:NSString.class] ? event[@"type"] : @"";
		NSString *delta = [event[@"delta"] isKindOfClass:NSString.class] ? event[@"delta"] : nil;
		if ([type isEqualToString:@"response.output_text.delta"] && delta != nil) {
			[text appendString:delta];
		} else if ([type hasPrefix:@"response.reasoning"] && [type hasSuffix:@".delta"] && delta != nil) {
			[reasoning appendString:delta];
		} else if ([type isEqualToString:@"response.completed"] || [type isEqualToString:@"response.incomplete"]) {
			completed = [event[@"response"] isKindOfClass:NSDictionary.class] ? event[@"response"] : nil;
			return;
		} else if ([type isEqualToString:@"response.failed"] || [type isEqualToString:@"error"]) {
			NSDictionary *response = [event[@"response"] isKindOfClass:NSDictionary.class] ? event[@"response"] : event;
			streamFailure = [self failureReasonInReply:response] ?: @"the stream reported an error";
			return;
		} else {
			return;
		}
		NSMutableDictionary<NSString *, id> *partial = [NSMutableDictionary dictionaryWithObject:[text copy] forKey:NFKOutputText];
		if (reasoning.length > 0) {
			partial[NFKOutputReasoning] = [reasoning copy];
		}
		[job reportProgress:-1.0 partialResult:[NFKInferenceResult resultWithOutputs:partial]];
	} completionHandler:^(NSHTTPURLResponse * _Nullable response, NSData * _Nullable errorBody, NSError * _Nullable streamError) {
		NFKJobRunGuarded(job, ^{
			if (finished || job.status == NFKInferenceJobStatusCancelled) {
				return;
			}
			finished = YES;
			NSError *failure = streamError ?: [NFKRemoteTransport errorForResponse:response data:errorBody];
			if (failure == nil && streamFailure != nil) {
				failure = [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:streamFailure];
			}
			NFKInferenceResult *result = nil;
			if (failure == nil) {
				result = completed != nil
					? [self resultFromReply:completed request:request error:&failure]
					: [NFKInferenceResult resultWithOutputs:@{ NFKOutputText: [text copy] }];
			}
			if (result != nil) {
				[job finishWithResult:result];
			} else {
				[job finishWithError:failure ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"the responses call failed"]];
			}
		});
	}];
	job.cancellationHandler = cancel;
	return job;
}

// A background job is created, then polled until it ends; cancelling the job cancels it on the
// service too.
- (void)runBackgroundJob:(NFKInferenceJob *)job forRequest:(NFKInferenceRequest *)request
{
	NSError *error = nil;
	NSMutableURLRequest *urlRequest = [self urlRequestForRequest:request streaming:NO error:&error];
	NSDictionary *reply = urlRequest != nil ? [self JSONForRequest:urlRequest error:&error] : nil;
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
	while (reply != nil && !NFKResponsesIsTerminalStatus(reply[@"status"])) {
		if (job.status == NFKInferenceJobStatusCancelled) {
			return;
		}
		[job reportProgress:-1.0];
		[NSThread sleepForTimeInterval:self.pollInterval];
		reply = [self JSONForRequest:[self pollRequestForReply:reply] error:&error];
	}
	NFKInferenceResult *result = reply != nil ? [self resultFromReply:reply request:request error:&error] : nil;
	if (result != nil) {
		[job finishWithResult:result];
	} else {
		[job finishWithError:error ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"the background job failed"]];
	}
}

#pragma mark Request

- (nullable NSMutableURLRequest *)urlRequestForRequest:(NFKInferenceRequest *)request
											 streaming:(BOOL)streaming
												 error:(NSError * _Nullable *)outError
{
	if (self.endpointURL == nil) {
		[self fail:outError code:kNFKError_InferenceNotReady reason:@"no endpoint URL is set"];
		return nil;
	}
	NFKRemoteAttachments *attachments = [NFKRemoteAttachments attachmentsForRequest:request error:outError];
	if (attachments == nil) {
		return nil;
	}
	if (attachments.audioData != nil && !self.readsAudio) {
		[self fail:outError code:kNFKError_InferenceUnsupported reason:@"the Responses API takes no audio; use a chat backend with an audio model"];
		return nil;
	}
	NSMutableDictionary<NSString *, id> *body = [NSMutableDictionary dictionary];
	body[@"model"] = self.modelName;
	if (![self addInputForRequest:request attachments:attachments to:body]) {
		[self fail:outError code:kNFKError_InferenceMissingInput reason:@"the request carries neither a prompt nor messages"];
		return nil;
	}
	[self addParametersOfRequest:request to:body];
	if (streaming) {
		body[@"stream"] = @YES;
	}
	if ([self runsInBackgroundForRequest:request]) {
		body[@"background"] = @YES;
	}
	NSError *encodeError = nil;
	NSData *payload = [NSJSONSerialization dataWithJSONObject:body options:0 error:&encodeError];
	if (payload == nil) {
		if (outError != NULL) { *outError = encodeError; }
		return nil;
	}
	NSMutableURLRequest *urlRequest = [NSMutableURLRequest requestWithURL:self.endpointURL];
	urlRequest.HTTPMethod = @"POST";
	urlRequest.timeoutInterval = self.timeout;
	urlRequest.HTTPBody = payload;
	[urlRequest setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
	if (streaming) {
		[urlRequest setValue:@"text/event-stream" forHTTPHeaderField:@"Accept"];
	}
	[NFKRemoteTransport authorizeRequest:urlRequest apiKey:self.apiKey style:NFKRemoteAPIStyleOpenAIChat];
	NFKRemoteApplySessionHeader(urlRequest, self.sessionHeaderName, request, self);
	return urlRequest;
}

// A system turn becomes instructions; each other turn an input message whose text is input_text
// (output_text for the assistant's); the media ride on the last user turn. A tool conversation's
// calls are function_call items and their answers function_call_output items; an assistant turn this
// endpoint wrote replays its own output items, reasoning included. A message that is an input item
// (a type and no role) goes as written, and a deadline renewal follows the rest.
- (BOOL)addInputForRequest:(NFKInferenceRequest *)request attachments:(NFKRemoteAttachments *)attachments to:(NSMutableDictionary *)body
{
	NSArray *messages = request.messages;
	if (messages.count == 0 && request.prompt.length > 0) {
		messages = @[ @{ @"role": @"user", @"content": request.prompt } ];
	}
	NSMutableArray *items = [NSMutableArray array];
	for (NSDictionary *message in messages) {
		if (![message isKindOfClass:NSDictionary.class]) {
			continue;
		}
		if (message[@"role"] == nil && [message[@"type"] isKindOfClass:NSString.class]) {
			[items addObject:NFKMessageWithoutMetadata(message)];
			continue;
		}
		if ([message[@"role"] isEqual:@"system"] && [message[@"content"] isKindOfClass:NSString.class]) {
			body[@"instructions"] = message[@"content"];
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
		return NO;
	}
	if (!attachments.isEmpty) {
		NSInteger last = -1;
		for (NSInteger index = (NSInteger)items.count - 1; index >= 0; index--) {
			if ([items[index][@"role"] isEqual:@"user"]) {
				last = index;
				break;
			}
		}
		if (last >= 0) {
			NSMutableArray *parts = [items[last][@"content"] mutableCopy];
			for (NSData *png in attachments.imagePNGs) {
				[parts addObject:@{ @"type": @"input_image",
									@"image_url": [@"data:image/png;base64," stringByAppendingString:[png base64EncodedStringWithOptions:0]] }];
			}
			if (attachments.audioData != nil) {
				[parts addObject:[self audioPartForAttachments:attachments]];
			}
			for (NSDictionary *document in attachments.documents) {
				[parts addObject:[self filePartForDocument:document]];
			}
			NSMutableDictionary *message = [items[last] mutableCopy];
			message[@"content"] = parts;
			items[last] = message;
		}
	}
	[items addObjectsFromArray:[self inputItemsRecordedWithReplyOf:request]];
	body[@"input"] = items;
	return YES;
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
		[items addObjectsFromArray:recorded];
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
- (NSDictionary *)audioPartForAttachments:(NFKRemoteAttachments *)attachments
{
	NSDictionary<NSString *, NSString *> *mediaSubtypes = @{ @"mp3": @"mpeg", @"m4a": @"mp4" };
	NSString *format = attachments.audioFormat ?: @"wav";
	NSString *mediaType = [@"audio/" stringByAppendingString:mediaSubtypes[format] ?: format];
	NSMutableDictionary *part = [NSMutableDictionary dictionaryWithObject:@"input_audio" forKey:@"type"];
	part[@"audio_url"] = [NSString stringWithFormat:@"data:%@;base64,%@", mediaType, [attachments.audioData base64EncodedStringWithOptions:0]];
	if ([format isEqualToString:@"pcm"]) {
		NSMutableDictionary *pcm = [NSMutableDictionary dictionaryWithObject:mediaType forKey:@"type"];
		pcm[@"sample_rate"] = attachments.audioSampleRate > 0 ? @(llround(attachments.audioSampleRate)) : nil;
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

- (void)addParametersOfRequest:(NFKInferenceRequest *)request to:(NSMutableDictionary *)body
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
	if ([self runsInBackgroundForRequest:request] && NFKResponsesHasToolOfType(body[@"tools"], @"video_read")) {
		body[@"store"] = @NO;
	}
	body[@"max_output_tokens"] = parameters[NFKParameterMaxTokens];
	body[@"previous_response_id"] = parameters[NFKParameterPreviousResponseIdentifier];
	[body addEntriesFromDictionary:NFKRemotePromptCacheFields(parameters, YES)];
	if (perplexity) {
		[self addPerplexitySkillsOf:parameters to:body];
	}
	// OpenAI's reasoning families refuse sampling unless the effort is none, and their default is not.
	BOOL reasoningFamily = NO;
	for (NSString *prefix in @[ @"gpt-5", @"gpt-6", @"o1", @"o3", @"o4" ]) {
		reasoningFamily = reasoningFamily || [self.modelName hasPrefix:prefix];
	}
	if (!reasoningFamily || [effort isEqualToString:@"none"]) {
		body[@"temperature"] = parameters[NFKParameterTemperature];
		body[@"top_p"] = parameters[NFKParameterTopP];
	}
	NSSet<NSString *> *mapped = NFKResponsesMappedParameters();
	for (NSString *key in parameters) {
		if (![mapped containsObject:key]) {
			body[key] = parameters[key];
		}
	}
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
	NSMutableURLRequest *urlRequest = [self urlRequestForRequest:request streaming:NO error:outError];
	if (urlRequest == nil) {
		return nil;
	}
	return [NSJSONSerialization JSONObjectWithData:urlRequest.HTTPBody options:0 error:NULL];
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

- (NSURLRequest *)pollRequestForReply:(NSDictionary *)reply
{
	NSString *identifier = [reply[@"id"] isKindOfClass:NSString.class] ? reply[@"id"] : @"";
	return [self getRequestForURL:[self.endpointURL URLByAppendingPathComponent:identifier]];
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
	if ([reply[@"status"] isEqual:@"failed"]) {
		return [self fail:outError code:kNFKError_InferenceBackendFailure reason:[self failureReasonInReply:reply] ?: @"the response failed"];
	}
	BOOL expectsStructured = [self expectsStructured:request];
	NSMutableArray<NSString *> *texts = [NSMutableArray array];
	NSMutableArray<NSString *> *summaries = [NSMutableArray array];
	NSMutableArray<NSDictionary *> *toolCalls = [NSMutableArray array];
	NSMutableArray<NSDictionary *> *citations = [NSMutableArray array];
	NSMutableArray<NSDictionary *> *serverTools = [NSMutableArray array];
	NSMutableDictionary<NSString *, NSString *> *deadline = [NSMutableDictionary dictionary];
	NSMutableArray *images = [NSMutableArray array];
	for (NSDictionary *item in [reply[@"output"] isKindOfClass:NSArray.class] ? reply[@"output"] : @[]) {
		if (![item isKindOfClass:NSDictionary.class]) {
			continue;
		}
		NSString *type = [item[@"type"] isKindOfClass:NSString.class] ? item[@"type"] : @"";
		if ([type isEqualToString:@"message"]) {
			for (NSDictionary *part in [item[@"content"] isKindOfClass:NSArray.class] ? item[@"content"] : @[]) {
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
	NSArray *outputItems = [reply[@"output"] isKindOfClass:NSArray.class] ? reply[@"output"] : @[];
	NSArray *turn = [[self inputItemsRecordedWithReplyOf:request] arrayByAddingObjectsFromArray:outputItems];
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
	NSDictionary *usage = [reply[@"usage"] isKindOfClass:NSDictionary.class] ? reply[@"usage"] : nil;
	if (usage != nil) {
		NSDictionary *input = [usage[@"input_tokens_details"] isKindOfClass:NSDictionary.class] ? usage[@"input_tokens_details"] : nil;
		NSDictionary *output = [usage[@"output_tokens_details"] isKindOfClass:NSDictionary.class] ? usage[@"output_tokens_details"] : nil;
		NSDictionary *counts = NFKRemoteUsage(usage[@"input_tokens"], input[@"cached_tokens"], usage[@"output_tokens"], output[@"reasoning_tokens"]);
		if (counts != nil) {
			outputs[NFKOutputUsage] = counts;
		}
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

- (nullable NSString *)failureReasonInReply:(NSDictionary *)reply
{
	id error = reply[@"error"];
	if ([error isKindOfClass:NSDictionary.class] && [error[@"message"] isKindOfClass:NSString.class]) {
		return error[@"message"];
	}
	return [error isKindOfClass:NSString.class] ? error : nil;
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
	return [self urlRequestForRequest:request streaming:NO error:outError];
}

- (nullable NFKInferenceResult *)batchResultForReply:(NSDictionary *)reply
											 request:(NFKInferenceRequest *)request
											   error:(NSError * _Nullable *)outError
{
	return [self resultFromReply:reply request:request error:outError];
}

@end
