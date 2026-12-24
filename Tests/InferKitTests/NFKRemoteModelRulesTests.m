//
//  NFKRemoteModelRulesTests.m
//  InferKitTests
//
//  The request shape a remote backend picks for a model it knows, a later release it does not, and a
//  deployment's own name that hides the model: from the name where it says, and from the service's
//  refusal of a field where it does not. Every reply is staged.
//

#import <XCTest/XCTest.h>
#import <InferKit/NFKRemoteBackend.h>
#import <InferKit/NFKRemoteResponsesBackend.h>
#import <InferKit/NFKInferenceRequest.h>
#import <InferKit/NFKInferenceResult.h>
#import <InferKit/NFKInferenceJob.h>
#import <InferKit/NFKInferenceKeys.h>
#import <InferKit/NFKRemoteTransport.h>
#import <InferKit/NFKErrors.h>

/*! Replies taken in turn by blocking and streamed requests. */
@interface NFKStagedReplies : NSObject
@property (nonatomic, strong) NSMutableArray<NSURLRequest *> *requests;
@property (nonatomic, strong) NSMutableArray<NSArray *> *replies;
/*! What answers once replies is empty, or nil for the last reply taken. */
@property (nonatomic, copy, nullable) NSArray *finalReply;
@property (nonatomic, copy, nullable) NSArray *lastReply;
@property (nonatomic, assign) NSUInteger cancelledAttempt;
/*! Holds a stream's reply until signalled, on a queue of its own, where set. */
@property (nonatomic, strong, nullable) dispatch_semaphore_t gate;
@property (nonatomic, strong) dispatch_group_t deliveries;
/*! Leaves a stream with a 200 open after its lines. */
@property (nonatomic, assign) BOOL holdsOpen;
@end

@implementation NFKStagedReplies
- (instancetype)init
{
	self = [super init];
	if (self != nil) {
		_requests = [NSMutableArray array];
		_replies = [NSMutableArray array];
		_deliveries = dispatch_group_create();
	}
	return self;
}
- (void)stage:(NSInteger)status body:(NSString *)body
{
	[self.replies addObject:@[ @(status), body ]];
}
/*! OpenAI's error object for a field. */
- (void)stageRefusalOf:(NSString *)field code:(NSString *)code
{
	[self stage:400 body:[NSString stringWithFormat:@"{\"error\":{\"message\":\"refused\",\"type\":\"invalid_request_error\",\"param\":\"%@\",\"code\":\"%@\"}}", field, code]];
}
- (NSArray *)replyTo:(NSURLRequest *)request
{
	[self.requests addObject:request];
	if (self.replies.count == 0) {
		return self.finalReply ?: self.lastReply;
	}
	self.lastReply = self.replies.firstObject;
	[self.replies removeObjectAtIndex:0];
	return self.lastReply;
}
- (NSHTTPURLResponse *)responseWithStatus:(NSNumber *)status to:(NSURLRequest *)request
{
	return [[NSHTTPURLResponse alloc] initWithURL:request.URL statusCode:status.integerValue HTTPVersion:@"HTTP/1.1" headerFields:nil];
}
- (NSData *)send:(NSURLRequest *)request response:(NSHTTPURLResponse **)outResponse
{
	NSArray *reply = [self replyTo:request];
	if (outResponse != NULL) {
		*outResponse = [self responseWithStatus:reply[0] to:request];
	}
	return [reply[1] dataUsingEncoding:NSUTF8StringEncoding];
}
- (void (^)(void))stream:(NSURLRequest *)request lines:(void (^)(NSString *))lineHandler completion:(void (^)(NSHTTPURLResponse *, NSData *, NSError *))completion
{
	NSArray *reply = [self replyTo:request];
	NSUInteger attempt = self.requests.count;
	NSHTTPURLResponse *response = [self responseWithStatus:reply[0] to:request];
	void (^deliver)(void) = ^{
		if (response.statusCode >= 300) {
			completion(response, [reply[1] dataUsingEncoding:NSUTF8StringEncoding], nil);
			return;
		}
		for (NSString *line in [reply[1] componentsSeparatedByString:@"\n"]) {
			lineHandler(line);
		}
		if (!self.holdsOpen) {
			completion(response, nil, nil);
		}
	};
	dispatch_semaphore_t gate = self.gate;
	if (gate == nil) {
		deliver();
	} else {
		dispatch_group_async(self.deliveries, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
			dispatch_semaphore_wait(gate, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(10 * NSEC_PER_SEC)));
			deliver();
		});
	}
	return ^{ self.cancelledAttempt = attempt; };
}
- (NSDictionary *)bodyAt:(NSUInteger)index
{
	return index < self.requests.count ? [NSJSONSerialization JSONObjectWithData:self.requests[index].HTTPBody options:0 error:NULL] : nil;
}
- (NSDictionary *)lastBody
{
	return [self bodyAt:self.requests.count - 1];
}
@end

@interface NFKRulesChatStub : NFKRemoteBackend
@property (nonatomic, strong) NFKStagedReplies *staged;
@end
@implementation NFKRulesChatStub
- (NSData *)sendRequest:(NSURLRequest *)request response:(NSHTTPURLResponse **)outResponse error:(NSError **)outError
{
	return [self.staged send:request response:outResponse];
}
- (void (^)(void))streamRequest:(NSURLRequest *)request
					lineHandler:(void (^)(NSString *))lineHandler
			  completionHandler:(void (^)(NSHTTPURLResponse *, NSData *, NSError *))completionHandler
{
	return [self.staged stream:request lines:lineHandler completion:completionHandler];
}
@end

@interface NFKRulesResponsesStub : NFKRemoteResponsesBackend
@property (nonatomic, strong) NFKStagedReplies *staged;
@end
@implementation NFKRulesResponsesStub
- (NSData *)sendRequest:(NSURLRequest *)request response:(NSHTTPURLResponse **)outResponse error:(NSError **)outError
{
	return [self.staged send:request response:outResponse];
}
- (void (^)(void))streamRequest:(NSURLRequest *)request
					lineHandler:(void (^)(NSString *))lineHandler
			  completionHandler:(void (^)(NSHTTPURLResponse *, NSData *, NSError *))completionHandler
{
	return [self.staged stream:request lines:lineHandler completion:completionHandler];
}
@end

@interface NFKRemoteBackend (NFKRulesBatchSeam)
- (nullable NSURLRequest *)batchURLRequestForRequest:(NFKInferenceRequest *)request error:(NSError **)outError;
@end

@interface NFKRemoteResponsesBackend (NFKRulesTokenSeam)
- (nullable NSDictionary *)inputTokensBodyForRequest:(NFKInferenceRequest *)request error:(NSError **)outError;
@end

static NSString * const NFKRulesChatReply = @"{\"choices\":[{\"message\":{\"content\":\"one\\nEND\\ntwo\"}}]}";
static NSString * const NFKRulesResponsesReply = @"{\"id\":\"r\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"content\":"
	"[{\"type\":\"output_text\",\"text\":\"Done.\"}]}]}";

@interface NFKRemoteModelRulesTests : XCTestCase
@property (nonatomic, strong) NFKStagedReplies *staged;
@property (nonatomic, strong) NFKRulesChatStub *chat;
@property (nonatomic, strong) NFKRulesResponsesStub *responses;
@end

@implementation NFKRemoteModelRulesTests

- (void)setUp
{
	[super setUp];
	self.staged = [[NFKStagedReplies alloc] init];
	self.chat = [[NFKRulesChatStub alloc] init];
	self.chat.endpointURL = [NSURL URLWithString:@"https://gateway.example/v1/chat/completions"];
	self.chat.staged = self.staged;
	self.responses = [[NFKRulesResponsesStub alloc] init];
	self.responses.endpointURL = [NSURL URLWithString:@"https://gateway.example/v1/responses"];
	self.responses.pollInterval = 0;
	self.responses.staged = self.staged;
}

- (NFKInferenceRequest *)request:(NSDictionary *)parameters
{
	return [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Hello" } parameters:parameters];
}

- (NSDictionary *)chatBodyForModel:(NSString *)model parameters:(NSDictionary *)parameters
{
	self.staged.finalReply = @[ @200, NFKRulesChatReply ];
	self.chat.modelName = model;
	XCTAssertNotNil([self.chat runInferenceForRequest:[self request:parameters] error:NULL], @"%@", model);
	return self.staged.lastBody;
}

- (NSDictionary *)responsesBodyForModel:(NSString *)model parameters:(NSDictionary *)parameters
{
	self.staged.finalReply = @[ @200, NFKRulesResponsesReply ];
	self.responses.modelName = model;
	XCTAssertNotNil([self.responses runInferenceForRequest:[self request:parameters] error:NULL], @"%@", model);
	return self.staged.lastBody;
}

#pragma mark Names

- (void)testALaterOpenAIReleaseIsReadAsAReasoningModelAndOtherNamesAreNot
{
	NSDictionary *parameters = @{ NFKParameterMaxTokens: @64, NFKParameterTemperature: @0.2 };
	for (NSString *model in @[ @"gpt-5", @"gpt-5.6-sol", @"gpt-6.3-astra", @"gpt-7", @"gpt-8.1-sol", @"gpt-10-luna", @"o3", @"o5-mini",
							   @"ft:gpt-5.6-luna:org::id" ]) {
		NSDictionary *body = [self chatBodyForModel:model parameters:parameters];
		XCTAssertEqualObjects(body[@"max_completion_tokens"], @64, @"%@", model);
		XCTAssertNil(body[@"max_tokens"], @"%@", model);
		XCTAssertNil(body[@"temperature"], @"%@", model);
		XCTAssertNil([self responsesBodyForModel:model parameters:parameters][@"temperature"], @"%@", model);
	}
	for (NSString *model in @[ @"gpt-4.1", @"gpt-4o", @"gpt-35-turbo", @"gpt-oss-120b", @"openai/gpt-7", @"my-deployment", @"olmo-3" ]) {
		NSDictionary *body = [self chatBodyForModel:model parameters:parameters];
		XCTAssertEqualObjects(body[@"max_tokens"], @64, @"%@", model);
		XCTAssertEqualObjects(body[@"temperature"], @0.2, @"%@", model);
		XCTAssertEqualObjects([self responsesBodyForModel:model parameters:parameters][@"temperature"], @0.2, @"%@", model);
	}
}

// GPT-5.1, 5.2, and 5.4 reason only when asked, so a request that names no effort keeps its sampling.
- (void)testAModelWhoseDefaultEffortIsNoneKeepsItsSampling
{
	NSDictionary *plain = @{ NFKParameterTemperature: @0.2, NFKParameterTopP: @0.9 };
	NSDictionary *reasoned = @{ NFKParameterTemperature: @0.2, NFKParameterReasoningEffort: NFKReasoningEffortLight };
	for (NSString *model in @[ @"gpt-5.1", @"gpt-5.2", @"gpt-5.4", @"gpt-5.4-mini", @"gpt-5.4-nano", @"gpt-5.4-2026-03-05" ]) {
		XCTAssertEqualObjects([self chatBodyForModel:model parameters:plain][@"temperature"], @0.2, @"%@", model);
		XCTAssertEqualObjects([self responsesBodyForModel:model parameters:plain][@"top_p"], @0.9, @"%@", model);
		XCTAssertNil([self chatBodyForModel:model parameters:reasoned][@"temperature"], @"%@", model);
		XCTAssertNil([self responsesBodyForModel:model parameters:reasoned][@"temperature"], @"%@", model);
	}
	for (NSString *model in @[ @"gpt-5", @"gpt-5.1-codex", @"gpt-5.4-pro", @"gpt-5.5", @"gpt-5.10" ]) {
		XCTAssertNil([self chatBodyForModel:model parameters:plain][@"temperature"], @"%@", model);
		XCTAssertNil([self responsesBodyForModel:model parameters:plain][@"top_p"], @"%@", model);
	}
}

- (void)testEveryChatModelOnOpenAIsOwnEndpointTakesMaxCompletionTokens
{
	for (NSString *endpoint in @[ @"https://api.openai.com/v1/chat/completions", @"https://eu.api.openai.com/v1/chat/completions" ]) {
		self.chat.endpointURL = [NSURL URLWithString:endpoint];
		for (NSString *model in @[ @"chat-latest", @"gpt-4.1", @"gpt-7" ]) {
			NSDictionary *body = [self chatBodyForModel:model parameters:@{ NFKParameterMaxTokens: @64 }];
			XCTAssertEqualObjects(body[@"max_completion_tokens"], @64, @"%@", model);
			XCTAssertNil(body[@"max_tokens"], @"%@", model);
		}
	}
	self.chat.endpointURL = [NSURL URLWithString:@"https://notapi.openai.com.example/v1/chat/completions"];
	XCTAssertEqualObjects([self chatBodyForModel:@"chat-latest" parameters:@{ NFKParameterMaxTokens: @64 }][@"max_tokens"], @64);
}

- (void)testStopSequencesGoOutOnlyToTheModelsThatTakeThem
{
	NSDictionary *stops = @{ NFKParameterStopSequences: @[ @"END" ] };
	for (NSString *model in @[ @"grok-4.7", @"grok-5", @"grok-code-fast-1", @"grok-3-mini", @"muse-ember-2", @"gpt-6-luna", @"gpt-7" ]) {
		XCTAssertNil([self chatBodyForModel:model parameters:stops][@"stop"], @"%@", model);
		XCTAssertEqualObjects([self.chat runInferenceForRequest:[self request:stops] error:NULL].text, @"one\n", @"%@", model);
	}
	for (NSString *model in @[ @"grok-3", @"grok-3-fast", @"grok-2-1212", @"grok-4.20-0309-non-reasoning", @"my-deployment", @"gpt-4.1" ]) {
		XCTAssertEqualObjects([self chatBodyForModel:model parameters:stops][@"stop"], (@[ @"END" ]), @"%@", model);
	}
}

#pragma mark Refusals

- (void)testARefusedFieldIsSentAgainWithoutItAndStaysOutOfLaterRequests
{
	self.chat.modelName = @"my-deployment";
	NSDictionary *parameters = @{ NFKParameterMaxTokens: @64, NFKParameterTemperature: @0.2, NFKParameterStopSequences: @[ @"END" ],
								  @"logprobs": @YES, @"top_logprobs": @2, NFKParameterSeed: @7 };
	[self.staged stageRefusalOf:@"max_tokens" code:@"unsupported_parameter"];
	[self.staged stageRefusalOf:@"temperature" code:@"unsupported_value"];
	[self.staged stageRefusalOf:@"logprobs" code:@"unsupported_parameter"];
	[self.staged stageRefusalOf:@"stop" code:@"unsupported_parameter"];
	[self.staged stage:200 body:NFKRulesChatReply];
	NSError *error = nil;
	NFKInferenceResult *result = [self.chat runInferenceForRequest:[self request:parameters] error:&error];
	XCTAssertEqualObjects(result.text, @"one\n", @"%@", error);
	XCTAssertEqual(self.staged.requests.count, 5u);
	XCTAssertEqualObjects([self.staged bodyAt:0][@"max_tokens"], @64);
	XCTAssertEqualObjects([self.staged bodyAt:1][@"max_completion_tokens"], @64);
	NSDictionary *accepted = self.staged.lastBody;
	for (NSString *field in @[ @"max_tokens", @"temperature", @"logprobs", @"top_logprobs", @"stop" ]) {
		XCTAssertNil(accepted[field], @"%@", field);
	}
	XCTAssertEqualObjects(accepted[@"seed"], @7);

	[self.chat runInferenceForRequest:[self request:parameters] error:NULL];
	XCTAssertEqual(self.staged.requests.count, 6u, @"a later request opens in the accepted shape");
	XCTAssertEqualObjects(self.staged.lastBody, accepted);
	NSURLRequest *batched = [self.chat batchURLRequestForRequest:[self request:parameters] error:NULL];
	XCTAssertEqualObjects([NSJSONSerialization JSONObjectWithData:batched.HTTPBody options:0 error:NULL], accepted);
}

- (void)testARefusalHoldsForItsModelItsEndpointAndItsEffort
{
	NSDictionary *sampled = @{ NFKParameterTemperature: @0.2 };
	[self.staged stageRefusalOf:@"temperature" code:@"unsupported_parameter"];
	XCTAssertNil([self chatBodyForModel:@"my-deployment" parameters:sampled][@"temperature"]);

	NSDictionary *unreasoned = @{ NFKParameterTemperature: @0.2, NFKParameterReasoningEffort: @"none" };
	XCTAssertEqualObjects([self chatBodyForModel:@"my-deployment" parameters:unreasoned][@"temperature"], @0.2);
	XCTAssertEqualObjects([self chatBodyForModel:@"another-deployment" parameters:sampled][@"temperature"], @0.2);
	self.chat.endpointURL = [NSURL URLWithString:@"https://other.example/v1/chat/completions"];
	XCTAssertEqualObjects([self chatBodyForModel:@"my-deployment" parameters:sampled][@"temperature"], @0.2);
}

- (void)testAnErrorThatDoesNotNameAFieldTheBackendCanLeaveOutStands
{
	self.chat.modelName = @"my-deployment";
	NSDictionary *parameters = @{ NFKParameterMaxTokens: @64, NFKParameterTemperature: @0.2 };
	NSArray<NSArray *> *cases = @[
		@[ @400, @"{\"error\":{\"message\":\"temperature is not supported\",\"param\":null,\"code\":null}}" ],
		@[ @400, @"{\"error\":{\"message\":\"no\",\"param\":\"temperature\",\"code\":\"invalid_value\"}}" ],
		@[ @400, @"{\"error\":{\"message\":\"no\",\"param\":\"max_tokens\",\"code\":\"unsupported_value\"}}" ],
		@[ @400, @"{\"error\":{\"message\":\"no\",\"param\":\"top_p\",\"code\":\"unsupported_parameter\"}}" ],
		@[ @400, @"{\"error\":{\"message\":\"no\",\"param\":\"messages\",\"code\":\"unsupported_parameter\"}}" ],
		@[ @400, @"{\"error\":\"unsupported_parameter\"}" ],
		@[ @400, @"[\"unsupported_parameter\"]" ],
		@[ @400, @"" ],
		@[ @422, @"{\"error\":{\"message\":\"no\",\"param\":\"temperature\",\"code\":\"unsupported_parameter\"}}" ] ];
	for (NSArray *staged in cases) {
		[self.staged.replies removeAllObjects];
		[self.staged.requests removeAllObjects];
		[self.staged.replies addObject:staged];
		NSError *error = nil;
		XCTAssertNil([self.chat runInferenceForRequest:[self request:parameters] error:&error], @"%@", staged);
		XCTAssertEqualObjects(error.userInfo[NFKRemoteErrorStatusCodeKey], staged[0], @"%@", staged);
		XCTAssertEqual(self.staged.requests.count, 1u, @"%@", staged);
	}
}

// A service that refuses a field the resent body no longer holds is not asked a third time.
- (void)testAServiceThatKeepsRefusingAFieldFailsTheRun
{
	self.chat.modelName = @"my-deployment";
	[self.staged stageRefusalOf:@"max_tokens" code:@"unsupported_parameter"];
	NSError *error = nil;
	XCTAssertNil([self.chat runInferenceForRequest:[self request:@{ NFKParameterMaxTokens: @64 }] error:&error]);
	XCTAssertEqualObjects(error.userInfo[NFKRemoteErrorStatusCodeKey], @400);
	XCTAssertEqual(self.staged.requests.count, 2u);
}

- (void)testARefusedStreamStartsAgainAndAppliesTheStopSequencesItself
{
	self.chat.modelName = @"my-deployment";
	[self.staged stageRefusalOf:@"stop" code:@"unsupported_parameter"];
	[self.staged stage:200 body:@"data: {\"choices\":[{\"delta\":{\"content\":\"one\\nEND\"}}]}\ndata: {\"choices\":[{\"delta\":{\"content\":\" two\"}}]}\ndata: [DONE]"];
	NFKInferenceJob *job = [self.chat submitInferenceJobForRequest:[self request:@{ NFKParameterStopSequences: @[ @"END" ] }]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded, @"%@", job.error);
	XCTAssertEqualObjects(job.result.text, @"one\n");
	XCTAssertEqual(self.staged.requests.count, 2u);
	XCTAssertNil(self.staged.lastBody[@"stop"]);
	XCTAssertEqualObjects(self.staged.lastBody[@"stream"], @YES);
}

- (void)testCancellingAJobCancelsTheStreamThatReplacedTheRefusedOne
{
	self.staged.holdsOpen = YES;
	NSArray<id<NFKInferenceBackend>> *backends = @[ self.chat, self.responses ];
	self.chat.modelName = @"my-deployment";
	self.responses.modelName = @"my-deployment";
	for (id<NFKInferenceBackend> backend in backends) {
		[self.staged.replies removeAllObjects];
		[self.staged.requests removeAllObjects];
		self.staged.cancelledAttempt = 0;
		[self.staged stageRefusalOf:@"temperature" code:@"unsupported_parameter"];
		[self.staged stage:200 body:@""];
		NFKInferenceJob *job = [backend submitInferenceJobForRequest:[self request:@{ NFKParameterTemperature: @0.2 }]];
		XCTAssertEqual(self.staged.requests.count, 2u);
		[job cancel];
		XCTAssertEqual(self.staged.cancelledAttempt, 2u);
	}
}

- (void)testAJobCancelledDuringTheRefusalIsNotSentAgain
{
	NSArray<id<NFKInferenceBackend>> *backends = @[ self.chat, self.responses ];
	self.chat.modelName = @"my-deployment";
	self.responses.modelName = @"my-deployment";
	for (id<NFKInferenceBackend> backend in backends) {
		[self.staged.replies removeAllObjects];
		[self.staged.requests removeAllObjects];
		[self.staged stageRefusalOf:@"temperature" code:@"unsupported_parameter"];
		self.staged.gate = dispatch_semaphore_create(0);
		NFKInferenceJob *job = [backend submitInferenceJobForRequest:[self request:@{ NFKParameterTemperature: @0.2 }]];
		[job cancel];
		dispatch_semaphore_signal(self.staged.gate);
		XCTAssertEqual(dispatch_group_wait(self.staged.deliveries, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(10 * NSEC_PER_SEC))), 0);
		XCTAssertEqual(job.status, NFKInferenceJobStatusCancelled);
		XCTAssertEqual(self.staged.requests.count, 1u);
	}
}

#pragma mark Responses

- (void)testAResponsesRunSendsARefusedFieldAgainWithoutIt
{
	NSDictionary *parameters = @{ NFKParameterTemperature: @0.2, NFKParameterTopP: @0.9, NFKParameterMaxTokens: @64 };
	self.responses.modelName = @"my-deployment";
	[self.staged stageRefusalOf:@"temperature" code:@"unsupported_parameter"];
	[self.staged stageRefusalOf:@"top_p" code:@"unsupported_parameter"];
	[self.staged stage:200 body:NFKRulesResponsesReply];
	NSError *error = nil;
	XCTAssertEqualObjects([self.responses runInferenceForRequest:[self request:parameters] error:&error].text, @"Done.", @"%@", error);
	XCTAssertEqual(self.staged.requests.count, 3u);
	XCTAssertNil(self.staged.lastBody[@"temperature"]);
	XCTAssertNil(self.staged.lastBody[@"top_p"]);
	XCTAssertEqualObjects(self.staged.lastBody[@"max_output_tokens"], @64);

	NSDictionary *counted = [self.responses inputTokensBodyForRequest:[self request:parameters] error:NULL];
	XCTAssertNotNil(counted);
	XCTAssertNil(counted[@"temperature"], @"a count reads the same body");
	XCTAssertEqual(self.staged.requests.count, 3u);
}

- (void)testAResponsesStreamAndABackgroundJobStartAgainAfterARefusal
{
	NFKInferenceRequest *request = [self request:@{ NFKParameterTemperature: @0.2 }];
	self.responses.modelName = @"streamed-deployment";
	[self.staged stageRefusalOf:@"temperature" code:@"unsupported_parameter"];
	[self.staged stage:200 body:[NSString stringWithFormat:@"data: {\"type\":\"response.completed\",\"response\":%@}", NFKRulesResponsesReply]];
	NFKInferenceJob *streamed = [self.responses submitInferenceJobForRequest:request];
	XCTAssertEqualObjects(streamed.result.text, @"Done.", @"%@", streamed.error);
	XCTAssertEqual(self.staged.requests.count, 2u);
	XCTAssertNil(self.staged.lastBody[@"temperature"]);

	[self.staged.replies removeAllObjects];
	[self.staged.requests removeAllObjects];
	self.responses.modelName = @"background-deployment";
	self.responses.runsInBackground = YES;
	[self.staged stageRefusalOf:@"temperature" code:@"unsupported_parameter"];
	[self.staged stage:200 body:NFKRulesResponsesReply];
	NFKInferenceJob *background = [self.responses submitInferenceJobForRequest:request];
	XCTestExpectation *finished = [self expectationWithDescription:@"finished"];
	background.completionHandler = ^(NFKInferenceJob *job) { [finished fulfill]; };
	[self waitForExpectations:@[ finished ] timeout:10];
	XCTAssertEqualObjects(background.result.text, @"Done.", @"%@", background.error);
	XCTAssertEqual(self.staged.requests.count, 2u);
	XCTAssertEqualObjects(self.staged.lastBody[@"background"], @YES);
}

// Responses has no field to put a chat limit or a stop sequence in, so a refusal of either stands.
- (void)testAResponsesRefusalOfAFieldTheCallerWroteStands
{
	self.responses.modelName = @"my-deployment";
	for (NSString *field in @[ @"max_tokens", @"stop" ]) {
		[self.staged.replies removeAllObjects];
		[self.staged.requests removeAllObjects];
		[self.staged stageRefusalOf:field code:@"unsupported_parameter"];
		XCTAssertNil([self.responses runInferenceForRequest:[self request:@{ field: @1 }] error:NULL], @"%@", field);
		XCTAssertEqual(self.staged.requests.count, 1u, @"%@", field);
	}
}

@end
