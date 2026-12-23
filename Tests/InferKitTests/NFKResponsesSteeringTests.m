//
//  NFKResponsesSteeringTests.m
//  InferKitTests
//
//  A steerable Responses run against a scripted socket: the request that opens it, input sent to the
//  response in progress, the response that follows it, and how each ending reaches the job and the
//  input still waiting.
//

#import <XCTest/XCTest.h>
#import <InferKit/InferKit.h>
#import "NFKTestClip.h"

/*! A socket that hands the test each event sent, in order, and the run whatever the test pushes. */
@interface NFKSteeringSocket : NSObject <NFKRealtimeSocket>
@property (nonatomic, strong) NSURLRequest *request;
@property (nonatomic, strong) NSMutableArray<NSDictionary *> *sent;
@property (nonatomic, strong) dispatch_semaphore_t arrivals;
@property (nonatomic, strong) dispatch_semaphore_t closes;
@property (nonatomic, copy) void (^messageHandler)(NSString *, NSData *);
@property (nonatomic, copy) void (^closeHandler)(NSError *);
@end

@implementation NFKSteeringSocket

- (instancetype)init
{
	self = [super init];
	if (self != nil) {
		_sent = [NSMutableArray array];
		_arrivals = dispatch_semaphore_create(0);
		_closes = dispatch_semaphore_create(0);
	}
	return self;
}

- (void)openWithMessageHandler:(void (^)(NSString *, NSData *))messageHandler closeHandler:(void (^)(NSError *))closeHandler
{
	self.messageHandler = messageHandler;
	self.closeHandler = closeHandler;
}

- (void)sendText:(NSString *)text
{
	NSDictionary *event = [NSJSONSerialization JSONObjectWithData:[text dataUsingEncoding:NSUTF8StringEncoding] options:0 error:NULL];
	@synchronized (self.sent) {
		[self.sent addObject:event];
	}
	dispatch_semaphore_signal(self.arrivals);
}

- (void)sendData:(NSData *)data
{
}

- (void)close
{
	dispatch_semaphore_signal(self.closes);
}

/*! The next event the run sends, or nil when none arrives in ten seconds. */
- (nullable NSDictionary *)nextEvent
{
	if (dispatch_semaphore_wait(self.arrivals, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)) != 0) {
		return nil;
	}
	@synchronized (self.sent) {
		NSDictionary *event = self.sent.firstObject;
		[self.sent removeObjectAtIndex:0];
		return event;
	}
}

- (BOOL)waitUntilClosed
{
	return dispatch_semaphore_wait(self.closes, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)) == 0;
}

- (void)push:(NSDictionary *)event
{
	NSData *data = [NSJSONSerialization dataWithJSONObject:event options:0 error:NULL];
	self.messageHandler([[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding], nil);
}

- (void)pushCreated:(NSString *)identifier
{
	[self push:@{ @"type": @"response.created", @"response": @{ @"id": identifier, @"status": @"in_progress" } }];
}

- (void)pushDelta:(NSString *)text
{
	[self push:@{ @"type": @"response.output_text.delta", @"delta": text }];
}

- (void)pushEnd:(NSString *)identifier status:(NSString *)status items:(NSArray *)items
{
	NSMutableDictionary *response = [@{ @"id": identifier, @"status": status, @"output": items,
										@"usage": @{ @"input_tokens": @5, @"output_tokens": @1 } } mutableCopy];
	if ([status isEqualToString:@"incomplete"]) {
		response[@"incomplete_details"] = @{ @"reason": @"steered" };
	}
	[self push:@{ @"type": [@"response." stringByAppendingString:status], @"response": response }];
}

- (void)pushAccepted:(NSString *)steer response:(NSString *)identifier
{
	[self push:@{ @"type": @"response.steer.accepted", @"steer": @{ @"id": steer, @"previous_response_id": identifier } }];
}

@end

@interface NFKSteeringBackend : NFKRemoteResponsesBackend
@property (nonatomic, strong) NFKSteeringSocket *socket;
@end

@implementation NFKSteeringBackend

- (id<NFKRealtimeSocket>)socketForRequest:(NSURLRequest *)request
{
	self.socket = [[NFKSteeringSocket alloc] init];
	self.socket.request = request;
	return self.socket;
}

@end

/*! What a steering call's completion handler reported. */
@interface NFKSteeringOutcome : NSObject
@property (nonatomic, strong) XCTestExpectation *reported;
@property (atomic, strong, nullable) NSError *error;
@property (atomic, assign) BOOL done;
@end

@implementation NFKSteeringOutcome
@end

@interface NFKResponsesSteeringTests : XCTestCase
@property (nonatomic, strong) NFKSteeringBackend *backend;
@end

@implementation NFKResponsesSteeringTests

- (void)setUp
{
	[super setUp];
	self.backend = [NFKSteeringBackend backendForProvider:NFKRemoteProvider.openAI apiKey:@"k" modelName:@"gpt-6.3-astra"];
}

- (NFKInferenceRequest *)requestWithPrompt:(NSString *)prompt
{
	return [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: prompt }];
}

- (NSDictionary *)messageItem:(NSString *)text
{
	return @{ @"type": @"message", @"role": @"assistant", @"content": @[ @{ @"type": @"output_text", @"text": text } ] };
}

- (XCTestExpectation *)endOf:(NFKInferenceJob *)job
{
	XCTestExpectation *ended = [self expectationWithDescription:@"the job ends"];
	job.completionHandler = ^(NFKInferenceJob *finished) {
		[ended fulfill];
	};
	return ended;
}

- (NFKSteeringOutcome *)steer:(NFKSteerableInferenceJob *)job with:(NFKInferenceRequest *)request
{
	NFKSteeringOutcome *outcome = [[NFKSteeringOutcome alloc] init];
	outcome.reported = [self expectationWithDescription:@"the input is taken or refused"];
	[job steerWithRequest:request completionHandler:^(NSError *error) {
		outcome.error = error;
		outcome.done = YES;
		[outcome.reported fulfill];
	}];
	return outcome;
}

/*! Starts a run and takes it to its first response in progress. */
- (NFKSteerableInferenceJob *)startedJob
{
	NFKSteerableInferenceJob *job = [self.backend submitSteerableJobForRequest:[self requestWithPrompt:@"Draft a plan."]];
	XCTAssertEqualObjects([self.backend.socket nextEvent][@"type"], @"response.create");
	[self.backend.socket pushCreated:@"resp_1"];
	return job;
}

- (void)testInputReachesTheResponseInProgressAndTheJobFollowsTheNextOne
{
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Draft a plan." }
															   parameters:@{ NFKParameterReasoningDeadline: @"24h", @"store": @NO }];
	NFKSteerableInferenceJob *job = [self.backend submitSteerableJobForRequest:request];
	NFKSteeringSocket *socket = self.backend.socket;
	XCTAssertEqualObjects(socket.request.URL.absoluteString, @"wss://api.openai.com/v1/responses");
	XCTAssertEqualObjects([socket.request valueForHTTPHeaderField:@"Authorization"], @"Bearer k");
	NSDictionary *create = [socket nextEvent];
	XCTAssertEqualObjects(create[@"type"], @"response.create");
	XCTAssertEqualObjects(create[@"model"], @"gpt-6.3-astra");
	XCTAssertNil(create[@"stream"], @"the socket always streams");
	XCTAssertNil(create[@"background"], @"the socket takes no background job, whatever the deadline");
	XCTAssertEqualObjects(create[@"reasoning"][@"experimental"][@"persistent"][@"deadline"], @"24h");

	[socket pushCreated:@"resp_1"];
	NFKSteeringOutcome *outcome = [self steer:job with:[self requestWithPrompt:@"One developer, two weeks."]];
	NSDictionary *steer = [socket nextEvent];
	NSArray *message = @[ @{ @"role": @"user", @"content": @[ @{ @"type": @"input_text", @"text": @"One developer, two weeks." } ] } ];
	XCTAssertEqualObjects(steer, (@{ @"type": @"response.steer", @"previous_response_id": @"resp_1", @"input": message }));

	XCTestExpectation *ended = [self endOf:job];
	XCTestExpectation *read = [self expectationWithDescription:@"the text after the acceptance is read"];
	job.progressHandler = ^(NFKInferenceJob *reporting) {
		[read fulfill];
	};
	[socket pushAccepted:@"steer_1" response:@"resp_1"];
	[socket pushDelta:@"Phase one"];
	[self waitForExpectations:@[ read ] timeout:10];
	job.progressHandler = nil;
	XCTAssertFalse(outcome.done, @"a queued input has not reached the model");
	NSDictionary *partial = [self messageItem:@"Phase one"];
	[socket pushEnd:@"resp_1" status:@"incomplete" items:@[ partial ]];
	[socket pushCreated:@"resp_2"];
	[socket pushDelta:@"A two-week plan."];
	NSDictionary *final = [self messageItem:@"A two-week plan."];
	[socket pushEnd:@"resp_2" status:@"completed" items:@[ final ]];
	[self waitForExpectations:@[ outcome.reported, ended ] timeout:10];
	XCTAssertNil(outcome.error);
	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded, @"%@", job.error);
	XCTAssertEqualObjects(job.result.text, @"A two-week plan.");
	XCTAssertEqualObjects(job.partialResult.text, @"A two-week plan.");
	XCTAssertEqualObjects([job.result outputForKey:NFKOutputResponseIdentifier], @"resp_2");
	XCTAssertEqualObjects([job.result outputForKey:NFKOutputUsage][NFKUsageInputTokens], @10);
	XCTAssertTrue([socket waitUntilClosed]);

	NFKSteerableInferenceJob *next = [self.backend submitSteerableJobForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputMessages:
		@[ @{ @"role": @"user", @"content": @"Draft a plan." }, [job.result outputForKey:NFKOutputAssistantMessage] ] }]];
	NSArray *replayed = [self.backend.socket nextEvent][@"input"];
	XCTAssertEqualObjects([replayed subarrayWithRange:NSMakeRange(1, replayed.count - 1)], (@[ partial, message[0], final ]),
						  @"the assistant turn replays both responses with the input between them");
	[next cancel];
}

- (void)testInputBeforeTheFirstResponseWaitsForIt
{
	NFKSteerableInferenceJob *job = [self.backend submitSteerableJobForRequest:[self requestWithPrompt:@"Draft a plan."]];
	NFKSteeringSocket *socket = self.backend.socket;
	XCTAssertEqualObjects([socket nextEvent][@"type"], @"response.create");
	NFKSteeringOutcome *outcome = [self steer:job with:[self requestWithPrompt:@"Shorter."]];
	[socket pushCreated:@"resp_1"];
	XCTAssertEqualObjects([socket nextEvent][@"previous_response_id"], @"resp_1");
	[socket pushAccepted:@"steer_1" response:@"resp_1"];
	[socket pushEnd:@"resp_1" status:@"completed" items:@[ [self messageItem:@"Long."] ]];
	[socket pushCreated:@"resp_2"];
	[self waitForExpectations:@[ outcome.reported ] timeout:10];
	XCTAssertNil(outcome.error);

	NFKSteeringOutcome *later = [self steer:job with:[self requestWithPrompt:@"Shorter still."]];
	XCTAssertEqualObjects([socket nextEvent][@"previous_response_id"], @"resp_2", @"input goes to the response in progress");
	[job cancel];
	[self waitForExpectations:@[ later.reported ] timeout:10];
	XCTAssertNotNil(later.error);
	XCTAssertTrue([socket waitUntilClosed]);
	XCTAssertEqual(job.status, NFKInferenceJobStatusCancelled);
}

- (void)testARefusedInputReportsWhyAndTheReplyGoesOn
{
	NFKSteerableInferenceJob *job = [self startedJob];
	NFKSteeringSocket *socket = self.backend.socket;
	NFKSteeringOutcome *outcome = [self steer:job with:[self requestWithPrompt:@"Shorter."]];
	XCTAssertNotNil([socket nextEvent]);
	[socket push:@{ @"type": @"response.steer.failed", @"steer": @{ @"previous_response_id": @"resp_1", @"input": @[] },
					@"error": @{ @"type": @"invalid_request_error", @"code": @"steering_not_supported", @"message": @"This model takes no steering." } }];
	[self waitForExpectations:@[ outcome.reported ] timeout:10];
	XCTAssertTrue([outcome.error.localizedDescription containsString:@"This model takes no steering."], @"%@", outcome.error);

	NFKInferenceRequest *system = [NFKInferenceRequest requestWithInputs:@{ NFKInputMessages:
		@[ @{ @"role": @"system", @"content": @"Be brief." }, @{ @"role": @"user", @"content": @"Go." } ] }];
	NSArray *parts = @[ @{ @"type": @"input_text", @"text": @"Be brief." }, @{ @"type": @"input_image", @"image_url": @"https://a.test/b.png" } ];
	NFKInferenceRequest *pictured = [NFKInferenceRequest requestWithInputs:@{ NFKInputMessages:
		@[ @{ @"role": @"system", @"content": parts }, @{ @"role": @"user", @"content": @"Go." } ] }];
	NFKInferenceRequest *assistant = [NFKInferenceRequest requestWithInputs:@{ NFKInputMessages:
		@[ @{ @"role": @"assistant", @"content": @"Sure." }, @{ @"role": @"user", @"content": @"Go." } ] }];
	for (NFKInferenceRequest *others in @[ system, pictured, assistant ]) {
		NFKSteeringOutcome *refused = [self steer:job with:others];
		[self waitForExpectations:@[ refused.reported ] timeout:10];
		XCTAssertEqual(refused.error.code, kNFKError_InferenceUnsupported);
	}

	XCTestExpectation *ended = [self endOf:job];
	[socket pushEnd:@"resp_1" status:@"completed" items:@[ [self messageItem:@"The plan."] ]];
	[self waitForExpectations:@[ ended ] timeout:10];
	XCTAssertEqualObjects(job.result.text, @"The plan.");

	NFKSteeringOutcome *late = [self steer:job with:[self requestWithPrompt:@"One more thing."]];
	[self waitForExpectations:@[ late.reported ] timeout:10];
	XCTAssertNotNil(late.error, @"a finished job takes no input");
}

- (void)testARefusalAfterTheReplyEndedFinishesTheJobWithThatReply
{
	NFKSteerableInferenceJob *job = [self startedJob];
	NFKSteeringSocket *socket = self.backend.socket;
	NFKSteeringOutcome *outcome = [self steer:job with:[self requestWithPrompt:@"Shorter."]];
	XCTAssertNotNil([socket nextEvent]);
	[socket pushAccepted:@"steer_1" response:@"resp_1"];
	XCTestExpectation *ended = [self endOf:job];
	[socket pushEnd:@"resp_1" status:@"completed" items:@[ [self messageItem:@"The plan."] ]];
	[socket push:@{ @"type": @"response.steer.failed", @"steer": @{ @"id": @"steer_1", @"previous_response_id": @"resp_1", @"input": @[] },
					@"error": @{ @"code": @"successor_creation_failed", @"message": @"Send it again." } }];
	[self waitForExpectations:@[ ended, outcome.reported ] timeout:10];
	XCTAssertEqualObjects(job.result.text, @"The plan.");
	XCTAssertTrue([outcome.error.localizedDescription containsString:@"Send it again."]);
}

- (void)testAReplyThatCallsAFunctionEndsTheJobAndReturnsTheQueuedInput
{
	NFKSteerableInferenceJob *job = [self startedJob];
	NFKSteeringSocket *socket = self.backend.socket;
	NFKSteeringOutcome *outcome = [self steer:job with:[self requestWithPrompt:@"Shorter."]];
	XCTAssertNotNil([socket nextEvent]);
	[socket pushAccepted:@"steer_1" response:@"resp_1"];
	XCTestExpectation *ended = [self endOf:job];
	NSDictionary *call = @{ @"type": @"function_call", @"call_id": @"call_1", @"name": @"status", @"arguments": @"{}" };
	[socket pushEnd:@"resp_1" status:@"completed" items:@[ call ]];
	[self waitForExpectations:@[ ended, outcome.reported ] timeout:10];
	XCTAssertEqual([[job.result outputForKey:NFKOutputToolCalls] count], 1u);
	XCTAssertNotNil(outcome.error);
}

- (void)testALostConnectionFailsTheJobUnlessAFinishedReplyWasWaiting
{
	NFKSteerableInferenceJob *job = [self startedJob];
	XCTestExpectation *ended = [self endOf:job];
	self.backend.socket.closeHandler([NSError errorWithDomain:NSURLErrorDomain code:NSURLErrorNetworkConnectionLost userInfo:nil]);
	[self waitForExpectations:@[ ended ] timeout:10];
	XCTAssertEqual(job.error.code, NSURLErrorNetworkConnectionLost);

	job = [self startedJob];
	ended = [self endOf:job];
	self.backend.socket.closeHandler(nil);
	[self waitForExpectations:@[ ended ] timeout:10];
	XCTAssertEqual(job.status, NFKInferenceJobStatusFailed, @"a close before the reply ends is a failure, even a clean one");

	job = [self startedJob];
	NFKSteeringOutcome *outcome = [self steer:job with:[self requestWithPrompt:@"Shorter."]];
	XCTAssertNotNil([self.backend.socket nextEvent]);
	ended = [self endOf:job];
	[self.backend.socket pushEnd:@"resp_1" status:@"completed" items:@[ [self messageItem:@"The plan."] ]];
	self.backend.socket.closeHandler(nil);
	[self waitForExpectations:@[ ended, outcome.reported ] timeout:10];
	XCTAssertEqualObjects(job.result.text, @"The plan.");
	XCTAssertNotNil(outcome.error);

	job = [self startedJob];
	ended = [self endOf:job];
	[self.backend.socket push:@{ @"type": @"error", @"status": @400, @"error": @{ @"code": @"websocket_connection_limit_reached",
																				  @"message": @"Create a new connection." } }];
	[self waitForExpectations:@[ ended ] timeout:10];
	XCTAssertTrue([job.error.localizedDescription containsString:@"Create a new connection."]);
}

- (void)testInputThatIsNotJSONFailsItsOwnCallAndTheReplyGoesOn
{
	NFKSteerableInferenceJob *job = [self startedJob];
	NSDictionary *part = @{ @"type": @"input_text", @"text": @"Shorter.", @"weight": @(NAN) };
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputMessages: @[ @{ @"role": @"user", @"content": @[ part ] } ] }];
	NFKSteeringOutcome *refused = [self steer:job with:request];
	[self waitForExpectations:@[ refused.reported ] timeout:10];
	XCTAssertEqual(refused.error.code, kNFKError_InferenceMissingInput);

	XCTestExpectation *ended = [self endOf:job];
	[self.backend.socket pushEnd:@"resp_1" status:@"completed" items:@[ [self messageItem:@"The plan."] ]];
	[self waitForExpectations:@[ ended ] timeout:10];
	XCTAssertEqualObjects(job.result.text, @"The plan.");
}

- (void)testAnErrorOnAnAnnouncedResponseOrOnAFinishedOneFailsTheJob
{
	NFKSteerableInferenceJob *job = [self.backend submitSteerableJobForRequest:[self requestWithPrompt:@"Draft a plan."]];
	XCTAssertEqualObjects([self.backend.socket nextEvent][@"type"], @"response.create");
	XCTestExpectation *ended = [self endOf:job];
	[self.backend.socket push:@{ @"type": @"response.created", @"error": @{ @"message": @"The model is overloaded." } }];
	[self waitForExpectations:@[ ended ] timeout:10];
	XCTAssertTrue([job.error.localizedDescription containsString:@"The model is overloaded."], @"%@", job.error);

	job = [self startedJob];
	NFKSteeringOutcome *outcome = [self steer:job with:[self requestWithPrompt:@"Shorter."]];
	XCTAssertNotNil([self.backend.socket nextEvent]);
	[self.backend.socket pushAccepted:@"steer_1" response:@"resp_1"];
	ended = [self endOf:job];
	NSDictionary *response = @{ @"id": @"resp_1", @"status": @"completed", @"error": @{ @"message": @"The reply was cut short." },
								@"output": @[ [self messageItem:@"The plan."] ] };
	[self.backend.socket push:@{ @"type": @"response.completed", @"response": response }];
	[self waitForExpectations:@[ ended, outcome.reported ] timeout:10];
	XCTAssertTrue([job.error.localizedDescription containsString:@"The reply was cut short."], @"%@", job.error);
	XCTAssertNotNil(outcome.error);
}

- (void)testAReplyThatEndsWithoutItsContentsFailsTheJob
{
	for (NSString *type in @[ @"response.completed", @"response.incomplete" ]) {
		NFKSteerableInferenceJob *job = [self startedJob];
		XCTestExpectation *ended = [self endOf:job];
		[self.backend.socket push:@{ @"type": type }];
		[self waitForExpectations:@[ ended ] timeout:10];
		XCTAssertEqual(job.status, NFKInferenceJobStatusFailed);
		XCTAssertEqual(job.error.code, kNFKError_InferenceBackendFailure);
		XCTAssertTrue([self.backend.socket waitUntilClosed]);
	}
}

- (void)testReadsOfALocalClipAreAnsweredOnTheSameConnection
{
	NSError *error = nil;
	NSURL *clip = [NFKTestClip writeClipWithColors:@[ @[ @1, @0, @0 ], @[ @0, @0, @1 ] ] error:&error];
	XCTAssertNotNil(clip, @"%@", error);
	self.backend.readsVideoLocally = YES;
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"What changes?", NFKInputVideo: [NFKVideoAsset videoAssetWithFileURL:clip] }
															   parameters:@{ @"store": @NO }];
	NFKSteerableInferenceJob *job = [self.backend submitSteerableJobForRequest:request];
	NFKSteeringSocket *socket = self.backend.socket;
	XCTAssertEqualObjects([[socket nextEvent][@"input"][0][@"content"] lastObject][@"type"], @"input_video_reference");
	[socket pushCreated:@"resp_1"];
	NFKSteeringOutcome *outcome = [self steer:job with:[self requestWithPrompt:@"Name the colors."]];
	XCTAssertEqualObjects([socket nextEvent][@"type"], @"response.steer");
	[socket pushAccepted:@"steer_1" response:@"resp_1"];
	[socket pushEnd:@"resp_1" status:@"completed" items:@[ @{ @"type": @"video_metadata_call", @"call_id": @"m", @"execution": @"client" } ]];
	NSDictionary *answer = [socket nextEvent];
	XCTAssertEqualObjects(answer[@"type"], @"response.create");
	XCTAssertEqualObjects(answer[@"previous_response_id"], @"resp_1", @"the connection keeps the response, stored or not");
	XCTAssertEqualObjects([answer[@"input"] valueForKey:@"type"], (@[ @"video_metadata_call_output" ]), @"the accepted input is not repeated");
	XCTestExpectation *ended = [self endOf:job];
	[socket pushCreated:@"resp_2"];
	[socket pushEnd:@"resp_2" status:@"completed" items:@[ [self messageItem:@"Red, then blue."] ]];
	[self waitForExpectations:@[ ended, outcome.reported ] timeout:10];
	XCTAssertNil(outcome.error);
	XCTAssertEqualObjects(job.result.text, @"Red, then blue.");
	[NSFileManager.defaultManager removeItemAtURL:clip error:NULL];
}

- (void)testARequestTheBackendCannotBuildFailsTheJobAndAJobWithNoProducerTakesNoInput
{
	NFKSteerableInferenceJob *job = [self.backend submitSteerableJobForRequest:[NFKInferenceRequest requestWithInputs:@{}]];
	XCTAssertEqual(job.error.code, kNFKError_InferenceMissingInput);
	XCTAssertNil(self.backend.socket);
	NFKSteeringOutcome *outcome = [self steer:job with:[self requestWithPrompt:@"x"]];
	[self waitForExpectations:@[ outcome.reported ] timeout:10];
	XCTAssertNotNil(outcome.error);
}

@end
