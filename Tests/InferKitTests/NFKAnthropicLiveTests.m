//
//  NFKAnthropicLiveTests.m
//  InferKitTests
//
//  Runs the Anthropic backend against the Claude API. Set INFERKIT_ANTHROPIC_API_KEY to run it; each
//  test sends a few short requests, which the key's organization pays for.
//

#import <XCTest/XCTest.h>
#import <InferKit/InferKit.h>

/*! Sends every request to servedModel while modelName stays the caller's, as a gateway that gives a
	deployment its own name does, and keeps the bodies sent. */
@interface NFKRenamedDeploymentBackend : NFKAnthropicBackend
@property (nonatomic, copy) NSString *servedModel;
@property (nonatomic, strong) NSMutableArray<NSDictionary *> *bodies;
@end

@interface NFKAnthropicBackend (NFKLiveTransport)
- (nullable NSData *)sendRequest:(NSURLRequest *)request response:(NSHTTPURLResponse **)outResponse error:(NSError **)outError;
@end

@implementation NFKRenamedDeploymentBackend

- (NSData *)sendRequest:(NSURLRequest *)request response:(NSHTTPURLResponse **)outResponse error:(NSError **)outError
{
	NSMutableDictionary *body = [NSJSONSerialization JSONObjectWithData:request.HTTPBody options:NSJSONReadingMutableContainers error:NULL];
	[self.bodies addObject:body];
	body[@"model"] = self.servedModel;
	NSMutableURLRequest *served = [request mutableCopy];
	served.HTTPBody = [NSJSONSerialization dataWithJSONObject:body options:0 error:NULL];
	return [super sendRequest:served response:outResponse error:outError];
}

@end

@interface NFKAnthropicLiveTests : XCTestCase
@end

@implementation NFKAnthropicLiveTests

- (NSString *)requireKey
{
	NSString *key = NSProcessInfo.processInfo.environment[@"INFERKIT_ANTHROPIC_API_KEY"];
	if (key.length == 0) {
		XCTSkip(@"set INFERKIT_ANTHROPIC_API_KEY to run against the Claude API");
	}
	return key;
}

- (NFKAnthropicBackend *)backendForModel:(NSString *)model key:(NSString *)key
{
	NFKAnthropicBackend *backend = [NFKAnthropicBackend backendForProvider:NFKRemoteProvider.anthropic apiKey:key modelName:model];
	backend.maxTokens = 2048;
	return backend;
}

- (NFKInferenceRequest *)schemaRequest
{
	NSDictionary *schema = @{ @"type": @"object", @"properties": @{ @"sum": @{ @"type": @"integer" } },
							  @"required": @[ @"sum" ], @"additionalProperties": @NO };
	return [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"What is 17 + 25?" } parameters:@{ NFKParameterJSONSchema: schema }];
}

- (void)testALiveSchemaRequestIsAnsweredOnEachShape
{
	NSString *key = [self requireKey];
	for (NSString *model in @[ @"claude-opus-5-6", @"claude-sonnet-5-6", @"claude-haiku-5-5", @"claude-sonnet-5" ]) {
		NSError *error = nil;
		NFKInferenceResult *result = [[self backendForModel:model key:key] runInferenceForRequest:[self schemaRequest] error:&error];
		XCTAssertEqualObjects(result.structured, (@{ @"sum": @42 }), @"%@: %@", model, error);
	}
}

- (void)testALiveStreamedSchemaRequestIsAnswered
{
	NSString *key = [self requireKey];
	NFKInferenceJob *job = [[self backendForModel:@"claude-opus-5-6" key:key] submitInferenceJobForRequest:[self schemaRequest]];
	XCTestExpectation *ended = [self expectationWithDescription:@"the stream ends"];
	job.completionHandler = ^(NFKInferenceJob *finished) {
		[ended fulfill];
	};
	[self waitForExpectations:@[ ended ] timeout:120];
	XCTAssertEqualObjects(job.result.structured, (@{ @"sum": @42 }), @"%@", job.error);
}

- (void)testALiveDeploymentWithItsOwnNameRecoversFromTheForcedTool
{
	NFKRenamedDeploymentBackend *backend = [NFKRenamedDeploymentBackend backendForProvider:NFKRemoteProvider.anthropic
																					apiKey:[self requireKey] modelName:@"my-deployment"];
	backend.maxTokens = 2048;
	backend.servedModel = @"claude-opus-5-6";
	backend.bodies = [NSMutableArray array];
	NSError *error = nil;
	NFKInferenceResult *result = [backend runInferenceForRequest:[self schemaRequest] error:&error];
	XCTAssertEqualObjects(result.structured, (@{ @"sum": @42 }), @"%@ %@", error, error.userInfo[NFKRemoteErrorBodyKey]);
	XCTAssertEqual(backend.bodies.count, 2);
	XCTAssertNotNil(backend.bodies.firstObject[@"tool_choice"]);
	XCTAssertNotNil(backend.bodies.lastObject[@"output_config"][@"format"]);
}

// The first turn's thinking is bound to its system prompt, so a changed system prompt fails the check.
- (void)testALiveConversationRecoversWhenItsSystemPromptChanges
{
	NFKAnthropicBackend *backend = [self backendForModel:@"claude-opus-5-6" key:[self requireKey]];
	NSDictionary *question = @{ @"role": @"user", @"content": @"How many positive integers below 200 are divisible by 6 or by 10? Reply with the number." };
	NSDictionary *parameters = @{ NFKParameterReasoningEffort: NFKReasoningEffortModerate, NFKParameterMaxTokens: @12000 };
	NSError *error = nil;
	NFKInferenceResult *first = [backend runInferenceForRequest:
		[NFKInferenceRequest requestWithInputs:@{ NFKInputMessages: @[ @{ @"role": @"system", @"content": @"Be brief." }, question ] }
									parameters:parameters] error:&error];
	XCTAssertNotNil(first, @"%@", error);
	if (first == nil) {
		return;
	}
	NSArray *content = [first outputForKey:NFKRemoteBackendRawKey][@"content"];
	if (![[content valueForKey:@"type"] containsObject:@"thinking"]) {
		XCTSkip(@"the model answered without thinking, so there is no block to check");
	}
	NSArray *changed = @[ @{ @"role": @"system", @"content": @"Be brief and polite." }, question,
						  [NFKToolMessages assistantMessageForResult:first], @{ @"role": @"user", @"content": @"And below 100?" } ];
	NFKInferenceRequest *followUp = [NFKInferenceRequest requestWithInputs:@{ NFKInputMessages: changed } parameters:parameters];

	NFKInferenceResult *recovered = [backend runInferenceForRequest:followUp error:&error];
	XCTAssertNotNil(recovered.text, @"%@", error);
	XCTAssertEqualObjects([[recovered outputForKey:NFKAnthropicBackendInputTransformationsKey] valueForKey:@"type"], (@[ @"thinking_removed" ]));

	backend.prefixMismatchBehavior = NFKAnthropicPrefixMismatchBehaviorDropBlock;
	NFKInferenceResult *dropped = [backend runInferenceForRequest:followUp error:&error];
	XCTAssertNotNil(dropped.text, @"%@", error);
	XCTAssertEqualObjects([[dropped outputForKey:NFKAnthropicBackendInputTransformationsKey] valueForKey:@"type"], (@[ @"thinking_dropped" ]));
}

@end
