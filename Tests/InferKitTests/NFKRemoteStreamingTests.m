//
//  NFKRemoteStreamingTests.m
//  InferKitTests
//
//  The streamed form of both chat backends through stubbed line streams: the request it sends, the
//  partial results a stream produces, how a tool call assembles across deltas, the two ways a stream
//  ends, and that cancelling the job cancels the request. A live pass against a local runner is gated.
//

#import <XCTest/XCTest.h>
#import <InferKit/NFKRemoteBackend.h>
#import <InferKit/NFKAnthropicBackend.h>
#import <InferKit/NFKRemoteProvider.h>
#import <InferKit/NFKInferenceRequest.h>
#import <InferKit/NFKInferenceResult.h>
#import <InferKit/NFKInferenceJob.h>
#import <InferKit/NFKInferenceKeys.h>
#import <InferKit/NFKErrors.h>

/*! A chat backend whose line stream is stubbed: staged lines are delivered synchronously, then the
	stream completes unless held open; the returned cancel block records that it ran. */
@interface NFKStreamStubRemoteBackend : NFKRemoteBackend
@property (nonatomic, strong) NSURLRequest *lastRequest;
@property (nonatomic, copy) NSArray<NSString *> *stagedLines;
@property (nonatomic, assign) NSInteger stagedStatusCode;
@property (nonatomic, copy, nullable) NSData *stagedErrorBody;
@property (nonatomic, strong, nullable) NSError *stagedError;
@property (nonatomic, assign) BOOL holdOpen;
@property (nonatomic, assign) BOOL cancelled;
@end

@implementation NFKStreamStubRemoteBackend
- (void (^)(void))streamRequest:(NSURLRequest *)request
					lineHandler:(void (^)(NSString *))lineHandler
			  completionHandler:(void (^)(NSHTTPURLResponse *, NSData *, NSError *))completionHandler
{
	self.lastRequest = request;
	NSHTTPURLResponse *response = [[NSHTTPURLResponse alloc] initWithURL:request.URL statusCode:self.stagedStatusCode ?: 200
															 HTTPVersion:@"HTTP/1.1" headerFields:nil];
	if (self.stagedStatusCode >= 300) {
		completionHandler(response, self.stagedErrorBody, nil);
	} else {
		for (NSString *line in self.stagedLines) {
			lineHandler(line);
		}
		if (!self.holdOpen) {
			completionHandler(self.stagedError != nil ? nil : response, nil, self.stagedError);
		}
	}
	return ^{ self.cancelled = YES; };
}
@end

@interface NFKStreamStubAnthropicBackend : NFKAnthropicBackend
@property (nonatomic, strong) NSURLRequest *lastRequest;
/*! The Models API entry a lookup finds, or nil for a 404. */
@property (nonatomic, copy, nullable) NSString *modelEntry;
/*! The lookup's status where set, else 200 with a modelEntry and 404 without. */
@property (nonatomic, assign) NSInteger lookupStatus;
/*! Holds each lookup until signalled, where set. */
@property (nonatomic, strong, nullable) dispatch_semaphore_t lookupGate;
@property (nonatomic, strong) NSMutableArray<NSURLRequest *> *lookups;
@property (nonatomic, copy) NSArray<NSString *> *stagedLines;
@property (nonatomic, assign) BOOL holdOpen;
@property (nonatomic, assign) BOOL cancelled;
@end

@implementation NFKStreamStubAnthropicBackend
// The Models API lookup a run makes first: modelEntry where set, else a 404, so the run sends the fallback.
- (NSData *)sendRequest:(NSURLRequest *)request response:(NSHTTPURLResponse **)outResponse error:(NSError **)outError
{
	if (self.lookupGate != nil) {
		dispatch_semaphore_wait(self.lookupGate, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(10 * NSEC_PER_SEC)));
	}
	@synchronized (self) {
		if (self.lookups == nil) {
			self.lookups = [NSMutableArray array];
		}
		[self.lookups addObject:request];
	}
	NSInteger status = self.lookupStatus ?: (self.modelEntry != nil ? 200 : 404);
	if (outResponse != NULL) {
		*outResponse = [[NSHTTPURLResponse alloc] initWithURL:request.URL statusCode:status HTTPVersion:@"HTTP/1.1" headerFields:nil];
	}
	return [self.modelEntry ?: @"{}" dataUsingEncoding:NSUTF8StringEncoding];
}

- (void (^)(void))streamRequest:(NSURLRequest *)request
					lineHandler:(void (^)(NSString *))lineHandler
			  completionHandler:(void (^)(NSHTTPURLResponse *, NSData *, NSError *))completionHandler
{
	self.lastRequest = request;
	for (NSString *line in self.stagedLines) {
		lineHandler(line);
	}
	if (!self.holdOpen) {
		completionHandler([[NSHTTPURLResponse alloc] initWithURL:request.URL statusCode:200 HTTPVersion:@"HTTP/1.1" headerFields:nil], nil, nil);
	}
	return ^{ self.cancelled = YES; };
}
@end

@interface NFKRemoteStreamingTests : XCTestCase
@property (nonatomic, strong) NFKStreamStubRemoteBackend *backend;
@property (nonatomic, strong) NFKStreamStubAnthropicBackend *anthropic;
@end

@implementation NFKRemoteStreamingTests

- (void)setUp
{
	[super setUp];
	self.backend = [[NFKStreamStubRemoteBackend alloc] init];
	self.backend.endpointURL = [NSURL URLWithString:@"http://localhost:11434/v1/chat/completions"];
	self.backend.modelName = @"qwen3.5:27b";
	self.anthropic = [self anthropicBackend];
	self.anthropic.maxTokens = 1024;		// the Models API lookup has tests of its own
}

/*! An Anthropic stub that asks the Models API for the model's maximum, as a backend with a key does. */
- (NFKStreamStubAnthropicBackend *)anthropicBackend
{
	NFKStreamStubAnthropicBackend *backend = [[NFKStreamStubAnthropicBackend alloc] init];
	backend.modelName = @"claude-sonnet-4-5";
	backend.apiKey = @"k";
	backend.stagedLines = @[ @"data: {\"type\":\"message_stop\"}" ];
	return backend;
}

/*! The job's result once it ends, waiting up to 10 seconds. */
- (nullable NFKInferenceResult *)finished:(NFKInferenceJob *)job
{
	XCTestExpectation *ended = [self expectationWithDescription:@"the job ends"];
	job.completionHandler = ^(NFKInferenceJob *done) { [ended fulfill]; };
	[self waitForExpectations:@[ ended ] timeout:10];
	return job.result;
}

- (NSDictionary *)bodyOf:(NSURLRequest *)request
{
	return [NSJSONSerialization JSONObjectWithData:request.HTTPBody options:0 error:NULL];
}

- (NFKInferenceRequest *)prompt:(NSString *)text
{
	return [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: text }];
}

#pragma mark OpenAI-compatible

- (void)testTheStreamedRequestAsksForAStreamAndDeliversTheTextTokenByToken
{
	self.backend.stagedLines = @[
		@"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}",
		@"data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}",
		@"",
		@": keep-alive",
		@"data: {\"choices\":[{\"delta\":{\"content\":\"lo, \"}}]}",
		@"data: {\"choices\":[{\"delta\":{\"content\":\"world\"},\"finish_reason\":\"stop\"}]}",
		@"data: [DONE]",
	];
	NSMutableArray<NSString *> *partials = [NSMutableArray array];
	self.backend.holdOpen = YES;   // the stub delivers synchronously; the handler is read after
	NFKInferenceJob *job = [self.backend submitInferenceJobForRequest:[self prompt:@"hi"]];
	(void)partials;

	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded, @"[DONE] finishes the job");
	XCTAssertEqualObjects(job.result.text, @"Hello, world");
	XCTAssertEqualObjects([job.result outputForKey:NFKRemoteBackendRawKey][@"role"], @"assistant");
	NSDictionary *body = [self bodyOf:self.backend.lastRequest];
	XCTAssertEqualObjects(body[@"stream"], @YES);
	XCTAssertEqualObjects(body[@"model"], @"qwen3.5:27b");
	XCTAssertEqualObjects([self.backend.lastRequest valueForHTTPHeaderField:@"Accept"], @"text/event-stream");
	XCTAssertNotNil(job.cancellationHandler, @"the job can cancel the request");
}

- (void)testEachTextDeltaReportsThePartialTextSoFar
{
	self.backend.stagedLines = @[
		@"data: {\"choices\":[{\"delta\":{\"content\":\"A\"}}]}",
		@"data: {\"choices\":[{\"delta\":{\"content\":\"B\"}}]}",
	];
	self.backend.holdOpen = YES;
	NFKInferenceJob *job = [self.backend submitInferenceJobForRequest:[self prompt:@"hi"]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusRunning, @"no [DONE] yet");
	XCTAssertEqualObjects(job.partialResult.text, @"AB", @"the partial is the text so far, not the last delta");
	XCTAssertLessThan(job.progress, 0, @"a stream cannot say how far along it is");
}

// A tool call's id and name arrive in its first delta and its arguments in fragments after; two
// calls interleave by index.
- (void)testAToolCallAssemblesAcrossDeltas
{
	self.backend.stagedLines = @[
		@"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"\"}}]}}]}",
		@"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"city\\\": \"}}]}}]}",
		@"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_2\",\"function\":{\"name\":\"get_time\",\"arguments\":\"{}\"}}]}}]}",
		@"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Paris\\\"}\"}}]}}]}",
		@"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}",
		@"data: [DONE]",
	];
	NFKInferenceJob *job = [self.backend submitInferenceJobForRequest:[self prompt:@"weather?"]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded);
	NSArray<NSDictionary *> *calls = job.result.toolCalls;
	XCTAssertEqual(calls.count, 2);
	XCTAssertEqualObjects(calls[0][@"id"], @"call_1");
	XCTAssertEqualObjects(calls[0][@"name"], @"get_weather");
	XCTAssertEqualObjects(calls[0][@"arguments"], (@{ @"city": @"Paris" }), @"the fragments parse once whole");
	XCTAssertEqualObjects(calls[0][@"argumentsJSON"], @"{\"city\": \"Paris\"}");
	XCTAssertEqualObjects(calls[1][@"name"], @"get_time");
	XCTAssertNil(job.result.text, @"no text was streamed");
}

- (void)testAStreamThatClosesWithoutDoneStillDeliversWhatItStreamed
{
	self.backend.stagedLines = @[ @"data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}" ];
	NFKInferenceJob *job = [self.backend submitInferenceJobForRequest:[self prompt:@"hi"]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded);
	XCTAssertEqualObjects(job.result.text, @"partial");
}

- (void)testAFailingStatusArrivesAsTheProvidersMessageAndAConnectionFailureAsUnreachable
{
	self.backend.stagedStatusCode = 401;
	self.backend.stagedErrorBody = [@"{\"error\":{\"message\":\"bad key\"}}" dataUsingEncoding:NSUTF8StringEncoding];
	NFKInferenceJob *rejected = [self.backend submitInferenceJobForRequest:[self prompt:@"hi"]];
	XCTAssertEqual(rejected.status, NFKInferenceJobStatusFailed);
	XCTAssertEqual(rejected.error.code, kNFKError_InferenceBackendFailure);
	XCTAssertTrue([rejected.error.localizedDescription containsString:@"bad key"]);

	self.backend.stagedStatusCode = 0;
	self.backend.stagedError = [NSError errorWithDomain:NFKInferenceErrorDomain code:kNFKError_RemoteUnreachable userInfo:nil];
	NFKInferenceJob *down = [self.backend submitInferenceJobForRequest:[self prompt:@"hi"]];
	XCTAssertEqual(down.status, NFKInferenceJobStatusFailed);
	XCTAssertEqual(down.error.code, kNFKError_RemoteUnreachable);
}

- (void)testAStreamStoppedByTheContentFilterFailsTheJobAsARefusal
{
	self.backend.stagedLines = @[
		@"data: {\"choices\":[{\"delta\":{\"content\":\"some\"}}]}",
		@"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"content_filter\"}]}",
		@"data: [DONE]",
	];
	NFKInferenceJob *job = [self.backend submitInferenceJobForRequest:[self prompt:@"hi"]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusFailed);
	XCTAssertEqual(job.error.code, kNFKError_InferenceRefused);

	self.backend.stagedStatusCode = 429;
	self.backend.stagedErrorBody = [@"{\"error\":{\"message\":\"slow down\"}}" dataUsingEncoding:NSUTF8StringEncoding];
	NFKInferenceJob *limited = [self.backend submitInferenceJobForRequest:[self prompt:@"hi"]];
	XCTAssertEqual(limited.error.code, kNFKError_InferenceRateLimited);
}

- (void)testCancellingTheJobCancelsTheRequest
{
	self.backend.stagedLines = @[ @"data: {\"choices\":[{\"delta\":{\"content\":\"A\"}}]}" ];
	self.backend.holdOpen = YES;
	NFKInferenceJob *job = [self.backend submitInferenceJobForRequest:[self prompt:@"hi"]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusRunning);
	[job cancel];
	XCTAssertTrue(self.backend.cancelled, @"the request was cancelled, not just the job");
	XCTAssertEqual(job.status, NFKInferenceJobStatusCancelled);
}

- (void)testARequestThatCannotBeBuiltFailsTheJobBeforeAnyStream
{
	NFKRemoteBackend *unconfigured = [NFKRemoteBackend backendWithEndpointURL:nil];
	NFKInferenceJob *job = [unconfigured submitInferenceJobForRequest:[self prompt:@"hi"]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusFailed);
	XCTAssertEqual(job.error.code, kNFKError_InferenceNotReady);
}

- (void)testTheGenericSubmitNowReachesTheStreamedForm
{
	self.backend.stagedLines = @[ @"data: {\"choices\":[{\"delta\":{\"content\":\"via submit\"}}]}", @"data: [DONE]" ];
	NFKInferenceJob *job = NFKInferenceSubmit(self.backend, [self prompt:@"hi"], NULL);
	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded);
	XCTAssertEqualObjects(job.result.text, @"via submit");
	XCTAssertEqualObjects([self bodyOf:self.backend.lastRequest][@"stream"], @YES);
}

#pragma mark Anthropic

- (void)testAnthropicEventsAssembleTextAndAToolUse
{
	self.anthropic.stagedLines = @[
		@"event: message_start",
		@"data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"role\":\"assistant\",\"content\":[]}}",
		@"event: content_block_start",
		@"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}",
		@"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Checking\"}}",
		@"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\" now.\"}}",
		@"data: {\"type\":\"content_block_stop\",\"index\":0}",
		@"data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"get_weather\",\"input\":{}}}",
		@"data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"city\\\":\"}}",
		@"data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\" \\\"Paris\\\"}\"}}",
		@"data: {\"type\":\"content_block_stop\",\"index\":1}",
		@"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}",
		@"data: {\"type\":\"message_stop\"}",
	];
	self.anthropic.holdOpen = YES;
	NFKInferenceJob *job = [self.anthropic submitInferenceJobForRequest:[self prompt:@"weather?"]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded, @"message_stop finishes the job");
	XCTAssertEqualObjects(job.result.text, @"Checking now.");
	XCTAssertEqual(job.result.toolCalls.count, 1);
	XCTAssertEqualObjects(job.result.toolCalls[0][@"name"], @"get_weather");
	XCTAssertEqualObjects(job.result.toolCalls[0][@"arguments"], (@{ @"city": @"Paris" }));
	XCTAssertEqualObjects([self bodyOf:self.anthropic.lastRequest][@"stream"], @YES);
	XCTAssertEqualObjects(self.anthropic.lastRequest.allHTTPHeaderFields[@"x-api-key"], @"k");
}

- (void)testAnthropicTextDeltasReportPartialsAndAnErrorEventFailsTheJob
{
	self.anthropic.stagedLines = @[
		@"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}",
		@"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"so far\"}}",
	];
	self.anthropic.holdOpen = YES;
	NFKInferenceJob *running = [self.anthropic submitInferenceJobForRequest:[self prompt:@"hi"]];
	XCTAssertEqual(running.status, NFKInferenceJobStatusRunning);
	XCTAssertEqualObjects(running.partialResult.text, @"so far");
	[running cancel];
	XCTAssertTrue(self.anthropic.cancelled);

	self.anthropic.stagedLines = @[ @"data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}" ];
	self.anthropic.holdOpen = NO;
	NFKInferenceJob *failed = [self.anthropic submitInferenceJobForRequest:[self prompt:@"hi"]];
	XCTAssertEqual(failed.status, NFKInferenceJobStatusFailed);
	XCTAssertEqualObjects(failed.error.localizedDescription, @"Overloaded");
	XCTAssertEqual(failed.error.code, kNFKError_InferenceRateLimited, @"an overload says back off");
}

/*! A synchronous run that sets no limit sends the model's maximum, which the Models API states, and reads it
	as a stream; the answer is remembered. */
- (void)testAnAnthropicRunWithoutALimitSendsTheModelsMaximumReadAsAStream
{
	NFKStreamStubAnthropicBackend *backend = [self anthropicBackend];
	backend.modelEntry = @"{\"type\":\"model\",\"id\":\"claude-sonnet-4-5\",\"max_tokens\":64000}";
	backend.stagedLines = @[
		@"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}",
		@"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"a long answer\"}}",
		@"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}",
		@"data: {\"type\":\"message_stop\"}",
	];
	NSError *error = nil;
	NFKInferenceResult *result = [backend runInferenceForRequest:[self prompt:@"hi"] error:&error];
	XCTAssertEqualObjects(result.text, @"a long answer", @"%@", error);
	XCTAssertEqualObjects([result outputForKey:NFKOutputFinishReason], NFKFinishReasonStop);
	NSDictionary *body = [self bodyOf:backend.lastRequest];
	XCTAssertEqualObjects(body[@"max_tokens"], @64000);
	XCTAssertEqualObjects(body[@"stream"], @YES, @"a synchronous run sending the model's maximum streams");
	XCTAssertNil([backend.lastRequest valueForHTTPHeaderField:@"anthropic-beta"], @"Claude 4.5 ends at the window unasked");
	NSURLRequest *lookup = backend.lookups.firstObject;
	XCTAssertEqualObjects(lookup.URL.absoluteString, @"https://api.anthropic.com/v1/models/claude-sonnet-4-5");
	XCTAssertEqualObjects([lookup valueForHTTPHeaderField:@"x-api-key"], @"k");

	[backend submitInferenceJobForRequest:[self prompt:@"again"]];
	XCTAssertEqual(backend.lookups.count, 1u, @"a 200 answer is remembered");
	XCTAssertEqualObjects([self bodyOf:backend.lastRequest][@"max_tokens"], @64000);
}

/*! A submitted job asks the Models API off the caller's thread: the submit returns while the lookup waits. */
- (void)testASubmittedAnthropicJobAsksTheModelsAPIOffTheCallersThread
{
	NFKStreamStubAnthropicBackend *backend = [self anthropicBackend];
	backend.modelEntry = @"{\"type\":\"model\",\"id\":\"claude-sonnet-4-5\",\"max_tokens\":64000}";
	backend.lookupGate = dispatch_semaphore_create(0);
	NFKInferenceJob *job = [backend submitInferenceJobForRequest:[self prompt:@"hi"]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusRunning);
	XCTAssertNil(backend.lastRequest, @"the stream waits for the lookup");
	dispatch_semaphore_signal(backend.lookupGate);
	[self finished:job];
	XCTAssertEqualObjects([self bodyOf:backend.lastRequest][@"max_tokens"], @64000);
}

/*! Only a 200 answer is remembered: a lookup that failed sends 1024 and is asked again by the next run. */
- (void)testOnlyAnAnsweredLookupIsRemembered
{
	NFKStreamStubAnthropicBackend *backend = [self anthropicBackend];
	backend.lookupStatus = 503;
	[self finished:[backend submitInferenceJobForRequest:[self prompt:@"hi"]]];
	XCTAssertEqualObjects([self bodyOf:backend.lastRequest][@"max_tokens"], @1024);

	backend.lookupStatus = 0;
	backend.modelEntry = @"{\"type\":\"model\",\"id\":\"claude-sonnet-4-5\",\"max_tokens\":64000}";
	[self finished:[backend submitInferenceJobForRequest:[self prompt:@"hi"]]];
	XCTAssertEqualObjects([self bodyOf:backend.lastRequest][@"max_tokens"], @64000);
	XCTAssertEqual(backend.lookups.count, 2u);
}

/*! A model released before Claude 4.5 sent its maximum is sent the beta that ends the reply at the context
	window in place of refusing a prompt that leaves less room. */
- (void)testAnEarlierModelSentItsMaximumEndsAtTheWindow
{
	NFKStreamStubAnthropicBackend *backend = [self anthropicBackend];
	backend.modelName = @"claude-3-7-sonnet-20250219";
	backend.modelEntry = @"{\"type\":\"model\",\"id\":\"claude-3-7-sonnet-20250219\",\"max_tokens\":64000}";
	XCTAssertNotNil([backend runInferenceForRequest:[self prompt:@"hi"] error:NULL]);
	XCTAssertEqualObjects([backend.lastRequest valueForHTTPHeaderField:@"anthropic-beta"], @"model-context-window-exceeded-2025-08-26");
}

/*! A limit the backend or the request sets is sent without a lookup. */
- (void)testAnAnthropicLimitTheCallerSetsNeedsNoLookup
{
	NFKStreamStubAnthropicBackend *set = [self anthropicBackend];
	set.maxTokens = 2048;
	[set submitInferenceJobForRequest:[self prompt:@"hi"]];
	XCTAssertEqualObjects([self bodyOf:set.lastRequest][@"max_tokens"], @2048);
	NFKInferenceRequest *limited = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }
															  parameters:@{ NFKParameterMaxTokens: @64 }];
	[set submitInferenceJobForRequest:limited];
	XCTAssertEqualObjects([self bodyOf:set.lastRequest][@"max_tokens"], @64);
	XCTAssertEqual(set.lookups.count, 0u);
}

- (void)testAnthropicStreamThatStopsWithARefusalFailsTheJobAsOne
{
	self.anthropic.stagedLines = @[
		@"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}",
		@"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\"}}",
		@"data: {\"type\":\"message_stop\"}",
	];
	NFKInferenceJob *job = [self.anthropic submitInferenceJobForRequest:[self prompt:@"hi"]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusFailed);
	XCTAssertEqual(job.error.code, kNFKError_InferenceRefused);

	self.anthropic.stagedLines = @[ @"data: {\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"too long\"}}" ];
	NFKInferenceJob *invalid = [self.anthropic submitInferenceJobForRequest:[self prompt:@"hi"]];
	XCTAssertEqual(invalid.error.code, kNFKError_InferenceRefused);
}

- (void)testAnthropicStreamThatMissesItsSchemaFailsTheJobAndDeliversNoToolCall
{
	self.anthropic.stagedLines = @[
		@"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"pay\",\"input\":{}}}",
		@"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"amount\\\":\"}}",
		@"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"schema_enforcement_failed\"}}",
		@"data: {\"type\":\"message_stop\"}",
	];
	NFKInferenceJob *job = [self.anthropic submitInferenceJobForRequest:[self prompt:@"hi"]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusFailed);
	XCTAssertEqual(job.error.code, kNFKError_InferenceBackendFailure);
	XCTAssertNil(job.result.toolCalls);
}

- (void)testAnthropicStreamsTheForcedStructuredToolIntoTheStructuredOutput
{
	self.anthropic.stagedLines = @[
		@"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"structured_output\",\"input\":{}}}",
		@"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"answer\\\": 42}\"}}",
		@"data: {\"type\":\"message_stop\"}",
	];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"the answer?" }
															  parameters:@{ NFKParameterJSONSchema: @{ @"type": @"object" } }
														  outputModality:NFKModalityText];
	NFKInferenceJob *job = [self.anthropic submitInferenceJobForRequest:request];
	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded);
	XCTAssertEqualObjects(job.result.structured, (@{ @"answer": @42 }));
	XCTAssertNil(job.result.toolCalls, @"the forced tool is the structured reply, not a call to act on");
}

#pragma mark A live local runner

// Set INFERKIT_LIVE_LOCAL_MODEL to a model the local server has. The point is the stream itself:
// more than one partial arrives before the end, and the final text is what the partials built.
#pragma mark Reasoning and usage over a stream

- (void)testAStreamedReasoningChainAndTheClosingCountsAssemble
{
	self.backend.stagedLines = @[
		@"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"two \"}}]}",
		@"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"plus two\"}}]}",
		@"data: {\"choices\":[{\"delta\":{\"content\":\"four\"}}]}",
		(@"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":4,"
		  "\"completion_tokens_details\":{\"reasoning_tokens\":3}}}"),
		@"data: [DONE]",
	];
	self.backend.holdOpen = YES;
	NFKInferenceJob *job = [self.backend submitInferenceJobForRequest:[self prompt:@"2+2?"]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded);
	XCTAssertEqualObjects(job.result.text, @"four");
	XCTAssertEqualObjects([job.result outputForKey:NFKOutputReasoning], @"two plus two");
	NSDictionary *usage = [job.result outputForKey:NFKOutputUsage];
	XCTAssertEqualObjects(usage[NFKUsageInputTokens], @9);
	XCTAssertEqualObjects(usage[NFKUsageOutputTokens], @4);
	XCTAssertEqualObjects(usage[NFKUsageReasoningTokens], @3);
}

- (void)testMistralStreamedChunksAssembleTheTextAndTheReasoning
{
	self.backend.stagedLines = @[
		@"data: {\"choices\":[{\"delta\":{\"content\":[{\"type\":\"thinking\",\"thinking\":[{\"type\":\"text\",\"text\":\"two plus \"}]}]}}]}",
		@"data: {\"choices\":[{\"delta\":{\"content\":[{\"type\":\"thinking\",\"thinking\":[{\"type\":\"text\",\"text\":\"two\"}]}]}}]}",
		@"data: {\"choices\":[{\"delta\":{\"content\":[{\"type\":\"text\",\"text\":\"four\"}]}}]}",
		@"data: [DONE]" ];
	self.backend.holdOpen = YES;
	NFKInferenceJob *job = [self.backend submitInferenceJobForRequest:[self prompt:@"2+2?"]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded);
	XCTAssertEqualObjects(job.result.text, @"four");
	XCTAssertEqualObjects([job.result outputForKey:NFKOutputReasoning], @"two plus two");
}

- (void)testAReasoningDeltaReportsThePartialChain
{
	self.backend.stagedLines = @[ @"data: {\"choices\":[{\"delta\":{\"reasoning\":\"weighing it\"}}]}" ];
	self.backend.holdOpen = YES;
	NFKInferenceJob *job = [self.backend submitInferenceJobForRequest:[self prompt:@"hi"]];
	XCTAssertEqualObjects([job.partialResult outputForKey:NFKOutputReasoning], @"weighing it");
}

- (void)testAnthropicThinkingBlocksBecomeTheReasoningAndTheEventsCarryTheCounts
{
	self.anthropic.stagedLines = @[
		(@"data: {\"type\":\"message_start\",\"message\":{\"role\":\"assistant\",\"content\":[],"
		  "\"usage\":{\"input_tokens\":12,\"cache_read_input_tokens\":4,\"cache_creation_input_tokens\":2,"
		  "\"cache_creation\":{\"ephemeral_5m_input_tokens\":1,\"ephemeral_1h_input_tokens\":1}}}}"),
		@"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}",
		@"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"two plus two\"}}",
		@"data: {\"type\":\"content_block_stop\",\"index\":0}",
		@"data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}",
		@"data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"four\"}}",
		@"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":6}}",
		@"data: {\"type\":\"message_stop\"}",
	];
	self.anthropic.holdOpen = YES;
	NFKInferenceJob *job = [self.anthropic submitInferenceJobForRequest:[self prompt:@"2+2?"]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded);
	XCTAssertEqualObjects(job.result.text, @"four", @"the thinking block is not part of the answer");
	XCTAssertEqualObjects([job.result outputForKey:NFKOutputReasoning], @"two plus two");
	NSDictionary *usage = [job.result outputForKey:NFKOutputUsage];
	XCTAssertEqualObjects(usage[NFKUsageInputTokens], @18, @"the whole input: read, cache read, and cache written");
	XCTAssertEqualObjects(usage[NFKUsageCachedTokens], @4);
	XCTAssertEqualObjects(usage[NFKUsageCacheWriteTokens], @2);
	XCTAssertEqualObjects(usage[NFKUsageLongCacheWriteTokens], @1, @"the ones kept for an hour");
	XCTAssertEqualObjects(usage[NFKUsageOutputTokens], @6);
}

/*! The blocks a follow-up request replays for the assistant turn job recorded. */
- (NSArray<NSDictionary *> *)blocksReplayedAfter:(NFKInferenceJob *)job
{
	NSArray *messages = @[ @{ @"role": @"user", @"content": @"2+2?" }, [job.result outputForKey:NFKOutputAssistantMessage],
						   @{ @"role": @"user", @"content": @"And 3+3?" } ];
	[self.anthropic submitInferenceJobForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputMessages: messages }]];
	return [self bodyOf:self.anthropic.lastRequest][@"messages"][1][@"content"];
}

- (void)testAStreamedThinkingBlockIsReplayedWithItsSignature
{
	self.anthropic.stagedLines = @[
		@"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}",
		@"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"two plus two\"}}",
		@"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"sig-\"}}",
		@"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"a\"}}",
		@"data: {\"type\":\"content_block_stop\",\"index\":0}",
		@"data: {\"type\":\"message_stop\"}",
	];
	NFKInferenceJob *job = [self.anthropic submitInferenceJobForRequest:[self prompt:@"2+2?"]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded, @"%@", job.error);
	NSDictionary *expected = @{ @"type": @"thinking", @"thinking": @"two plus two", @"signature": @"sig-a" };
	XCTAssertEqualObjects([self blocksReplayedAfter:job], @[ expected ]);
}

- (void)testAStreamedMCPToolUseKeepsItsInput
{
	self.anthropic.stagedLines = @[
		(@"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"mcp_tool_use\",\"id\":\"mcptoolu_1\","
		  "\"name\":\"speak\",\"server_name\":\"inferkit\",\"input\":{}}}"),
		@"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"prompt\\\":\"}}",
		@"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"Hi\\\"}\"}}",
		@"data: {\"type\":\"content_block_stop\",\"index\":0}",
		@"data: {\"type\":\"message_stop\"}",
	];
	NFKInferenceJob *job = [self.anthropic submitInferenceJobForRequest:[self prompt:@"Say hi."]];
	NSDictionary *ran = [[job.result outputForKey:NFKOutputServerToolResults] firstObject];
	XCTAssertEqualObjects(ran[@"input"], @{ @"prompt": @"Hi" });
	NSDictionary *replayed = [self blocksReplayedAfter:job].firstObject;
	XCTAssertEqualObjects(replayed[@"input"], @{ @"prompt": @"Hi" });
	XCTAssertNil(replayed[@"partial_json"]);
}

- (void)testAnAnthropicParameterThatIsNotJSONFailsTheCallAndTheJobBeforeAnythingIsSent
{
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Hello" }
															   parameters:@{ NFKParameterTemperature: @(NAN) }];
	NSError *error = nil;
	XCTAssertNil([self.anthropic runInferenceForRequest:request error:&error]);
	XCTAssertEqualObjects(error.domain, NFKInferenceErrorDomain);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceMissingInput);
	NFKInferenceJob *job = [self.anthropic submitInferenceJobForRequest:request];
	XCTAssertEqual(job.status, NFKInferenceJobStatusFailed);
	XCTAssertEqual(job.error.code, (NSInteger)kNFKError_InferenceMissingInput);
	XCTAssertNil(self.anthropic.lastRequest);
}

// Meta's Messages route refuses stop_sequences, so the stream's text ends at the stop sequence too, and
// its closing event carries the thinking token count.
- (void)testAMuseStreamOnMessagesEndsItsTextAtTheStopSequenceAndCountsTheThinking
{
	self.anthropic.modelName = @"muse-spark-1.3";
	self.anthropic.authorizesWithBearerToken = YES;
	self.anthropic.stagedLines = @[
		@"data: {\"type\":\"message_start\",\"message\":{\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":14}}}",
		@"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"redacted_thinking\",\"data\":\"enc\"}}",
		@"data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}",
		@"data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"one\\nEN\"}}",
		@"data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"D\\ntwo\"}}",
	];
	self.anthropic.holdOpen = YES;
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"count" }
															   parameters:@{ NFKParameterStopSequences: @[ @"END" ] }];
	NFKInferenceJob *running = [self.anthropic submitInferenceJobForRequest:request];
	XCTAssertEqualObjects(running.partialResult.text, @"one\n", @"a partial result ends at the stop sequence");
	XCTAssertNil([self bodyOf:self.anthropic.lastRequest][@"stop_sequences"]);
	XCTAssertEqualObjects(self.anthropic.lastRequest.allHTTPHeaderFields[@"Authorization"], @"Bearer k");
	XCTAssertNil(self.anthropic.lastRequest.allHTTPHeaderFields[@"x-api-key"]);
	[running cancel];

	self.anthropic.stagedLines = [self.anthropic.stagedLines arrayByAddingObjectsFromArray:@[
		(@"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},"
		  "\"usage\":{\"output_tokens\":9,\"output_tokens_details\":{\"thinking_tokens\":5}}}"),
		@"data: {\"type\":\"message_stop\"}" ]];
	NFKInferenceJob *job = [self.anthropic submitInferenceJobForRequest:request];
	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded);
	XCTAssertEqualObjects(job.result.text, @"one\n");
	XCTAssertEqualObjects([job.result outputForKey:NFKOutputFinishReason], NFKFinishReasonStopSequence);
	NSDictionary *usage = [job.result outputForKey:NFKOutputUsage];
	XCTAssertEqualObjects(usage[NFKUsageInputTokens], @14);
	XCTAssertEqualObjects(usage[NFKUsageOutputTokens], @9);
	XCTAssertEqualObjects(usage[NFKUsageReasoningTokens], @5);
}

- (void)testALocalRunnerStreamsTokenByToken
{
	NSDictionary *environment = NSProcessInfo.processInfo.environment;
	NSString *model = environment[@"INFERKIT_LIVE_LOCAL_MODEL"];
	if (model.length == 0) {
		XCTSkip("set INFERKIT_LIVE_LOCAL_MODEL (and run a local server) to exercise the live path");
	}
	NSString *identifier = environment[@"INFERKIT_LIVE_LOCAL_PROVIDER"] ?: @"ollama";
	id<NFKInferenceBackend> backend = [NFKRemoteProvider backendForProvider:[NFKRemoteProvider providerWithIdentifier:identifier]
																	 apiKey:nil modelName:model];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Count from one to ten in words, separated by commas." }
															  parameters:@{ NFKParameterMaxTokens: @2048 }
														  outputModality:NFKModalityText];
	NSMutableArray<NSString *> *partials = [NSMutableArray array];
	NFKInferenceJob *job = [backend submitInferenceJobForRequest:request];
	job.progressHandler = ^(NFKInferenceJob *j) {
		@synchronized (partials) { [partials addObject:j.partialResult.text ?: @""]; }
	};
	XCTestExpectation *ended = [self expectationWithDescription:@"stream ended"];
	job.completionHandler = ^(NFKInferenceJob *j) { [ended fulfill]; };
	[self waitForExpectations:@[ ended ] timeout:300];

	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded, @"%@", job.error);
	XCTAssertGreaterThan(partials.count, 1, @"the text arrived in more than one piece");
	XCTAssertEqualObjects(job.result.text, partials.lastObject, @"the final text is the last partial");
	XCTAssertTrue([job.result.text.lowercaseString containsString:@"ten"], @"the model answered: %@", job.result.text);
}

- (void)testAnAnthropicErrorWithNoEventTypeFailsTheJob
{
	NSDictionary<NSString *, NSString *> *events = @{
		@"{\"error\":{\"message\":\"upstream overloaded\"}}": @"upstream overloaded",
		@"{\"error\":\"upstream overloaded\"}": @"upstream overloaded",
		@"{\"type\":\"message_stop\",\"error\":{\"message\":\"cut short\"}}": @"cut short",
		@"{\"type\":\"error\",\"message\":\"bad gateway\"}": @"bad gateway",
	};
	for (NSString *event in events) {
		self.anthropic.stagedLines = @[ [@"data: " stringByAppendingString:event] ];
		NFKInferenceJob *job = [self.anthropic submitInferenceJobForRequest:[self prompt:@"hi"]];
		XCTAssertEqual(job.status, NFKInferenceJobStatusFailed, @"%@", event);
		XCTAssertEqualObjects(job.error.localizedDescription, events[event]);
	}
}

- (void)testAnEmptyErrorInAChunkIsNotAFailure
{
	for (NSString *empty in @[ @"{}", @"\"\"", @"null" ]) {
		self.backend.stagedLines = @[ [NSString stringWithFormat:@"data: {\"error\":%@,\"choices\":[{\"delta\":{\"content\":\"Hi.\"}}]}", empty], @"data: [DONE]" ];
		XCTAssertEqualObjects([self.backend submitInferenceJobForRequest:[self prompt:@"hi"]].result.text, @"Hi.", @"%@", empty);
		self.anthropic.stagedLines = @[
			[NSString stringWithFormat:@"data: {\"type\":\"content_block_start\",\"index\":0,\"error\":%@,\"content_block\":{\"type\":\"text\",\"text\":\"Hi.\"}}", empty],
			@"data: {\"type\":\"message_stop\"}",
		];
		XCTAssertEqualObjects([self.anthropic submitInferenceJobForRequest:[self prompt:@"hi"]].result.text, @"Hi.", @"%@", empty);
	}
}

- (void)testAStreamedToolUseWithNoDeltasKeepsTheInputItsBlockOpenedWith
{
	for (NSString *type in @[ @"tool_use", @"server_tool_use", @"mcp_tool_use" ]) {
		self.anthropic.stagedLines = @[
			[NSString stringWithFormat:@"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"%@\",\"id\":\"t1\","
			 "\"name\":\"find\",\"input\":{\"q\":\"x\"}}}", type],
			@"data: {\"type\":\"content_block_stop\",\"index\":0}",
			@"data: {\"type\":\"message_stop\"}",
		];
		NFKInferenceJob *job = [self.anthropic submitInferenceJobForRequest:[self prompt:@"Find x."]];
		NSDictionary *raw = [job.result outputForKey:NFKRemoteBackendRawKey];
		XCTAssertEqualObjects(raw[@"content"][0][@"input"], @{ @"q": @"x" }, @"%@", type);
		XCTAssertNil(raw[@"content"][0][@"partial_json"], @"%@", type);
	}
}

@end
