//
//  NFKRemoteToolsTests.m
//  InferKitTests
//
//  Tools, a schema, and several images through the blocking form of both chat backends: the wire
//  shape each provider takes, and what comes back under NFKOutputToolCalls and NFKOutputStructured.
//  A live tool call against a local runner is gated.
//

#import <XCTest/XCTest.h>
#import <InferKit/NFKRemoteBackend.h>
#import <InferKit/NFKAnthropicBackend.h>
#import <InferKit/NFKRemoteProvider.h>
#import <InferKit/NFKImageCoding.h>
#import <InferKit/NFKInferenceRequest.h>
#import <InferKit/NFKInferenceResult.h>
#import <InferKit/NFKInferenceKeys.h>
#import <InferKit/NFKErrors.h>

@interface NFKToolsStubRemoteBackend : NFKRemoteBackend
@property (nonatomic, strong) NSURLRequest *lastRequest;
@property (nonatomic, copy) NSString *stagedBody;
@end

@implementation NFKToolsStubRemoteBackend
- (NSData *)sendRequest:(NSURLRequest *)request response:(NSHTTPURLResponse **)outResponse error:(NSError **)outError
{
	self.lastRequest = request;
	if (outResponse != NULL) {
		*outResponse = [[NSHTTPURLResponse alloc] initWithURL:request.URL statusCode:200 HTTPVersion:@"HTTP/1.1" headerFields:nil];
	}
	return [self.stagedBody dataUsingEncoding:NSUTF8StringEncoding];
}
@end

@interface NFKToolsStubAnthropicBackend : NFKAnthropicBackend
@property (nonatomic, strong) NSURLRequest *lastRequest;
@property (nonatomic, copy) NSString *stagedBody;
@end

@implementation NFKToolsStubAnthropicBackend
- (NSData *)sendRequest:(NSURLRequest *)request response:(NSHTTPURLResponse **)outResponse error:(NSError **)outError
{
	self.lastRequest = request;
	if (outResponse != NULL) {
		*outResponse = [[NSHTTPURLResponse alloc] initWithURL:request.URL statusCode:200 HTTPVersion:@"HTTP/1.1" headerFields:nil];
	}
	return [self.stagedBody dataUsingEncoding:NSUTF8StringEncoding];
}
@end

@interface NFKRemoteToolsTests : XCTestCase
@property (nonatomic, strong) NFKToolsStubRemoteBackend *backend;
@property (nonatomic, strong) NFKToolsStubAnthropicBackend *anthropic;
@property (nonatomic, copy) NSArray<NSDictionary *> *weatherTool;
@end

@implementation NFKRemoteToolsTests

- (void)setUp
{
	[super setUp];
	self.backend = [[NFKToolsStubRemoteBackend alloc] init];
	self.backend.endpointURL = [NSURL URLWithString:@"http://localhost:11434/v1/chat/completions"];
	self.backend.modelName = @"m";
	self.anthropic = [[NFKToolsStubAnthropicBackend alloc] init];
	self.anthropic.modelName = @"m";
	self.weatherTool = @[ @{ @"name": @"get_weather",
							 @"description": @"Current weather in a city.",
							 @"parameters": @{ @"type": @"object",
											   @"properties": @{ @"city": @{ @"type": @"string" } },
											   @"required": @[ @"city" ] } } ];
}

- (NSDictionary *)bodyOf:(NSURLRequest *)request
{
	return [NSJSONSerialization JSONObjectWithData:request.HTTPBody options:0 error:NULL];
}

- (NFKInferenceRequest *)prompt:(NSString *)text parameters:(NSDictionary *)parameters
{
	return [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: text } parameters:parameters outputModality:NFKModalityText];
}

- (CGImageRef)makeSquare CF_RETURNS_RETAINED
{
	CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
	CGContextRef context = CGBitmapContextCreate(NULL, 2, 2, 8, 8, colorSpace,
												 kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst);
	CGColorSpaceRelease(colorSpace);
	CGContextSetRGBFillColor(context, 0, 0, 1, 1);
	CGContextFillRect(context, CGRectMake(0, 0, 2, 2));
	CGImageRef image = CGBitmapContextCreateImage(context);
	CGContextRelease(context);
	return image;
}

#pragma mark OpenAI-compatible

- (void)testToolsAreWrappedAsFunctionsAndACallComesBackParsed
{
	self.backend.stagedBody = @"{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":null,"
		"\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
		"\"arguments\":\"{\\\"city\\\": \\\"Paris\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}";
	NSError *error = nil;
	NFKInferenceResult *result = [self.backend runInferenceForRequest:[self prompt:@"weather in Paris?"
																		 parameters:@{ NFKParameterTools: self.weatherTool }]
																error:&error];
	XCTAssertNotNil(result, @"%@", error);

	NSDictionary *body = [self bodyOf:self.backend.lastRequest];
	XCTAssertEqualObjects(body[@"tools"][0][@"type"], @"function");
	XCTAssertEqualObjects(body[@"tools"][0][@"function"][@"name"], @"get_weather");
	XCTAssertEqualObjects(body[@"tools"][0][@"function"][@"parameters"][@"required"], @[ @"city" ]);
	XCTAssertNil(body[@"tools"][0][@"name"], @"the contract shape is translated, not sent as it was");
	XCTAssertEqual([body[@"tools"] count], 1);

	XCTAssertNil(result.text, @"a tool-calling turn has no text");
	XCTAssertEqual(result.toolCalls.count, 1);
	XCTAssertEqualObjects(result.toolCalls[0][@"id"], @"call_1");
	XCTAssertEqualObjects(result.toolCalls[0][@"name"], @"get_weather");
	XCTAssertEqualObjects(result.toolCalls[0][@"arguments"], (@{ @"city": @"Paris" }));
	XCTAssertEqualObjects(result.toolCalls[0][@"argumentsJSON"], @"{\"city\": \"Paris\"}");
}

// The contract key is spelled "tools", the wire field's own name, so a caller who already wrote the
// wire shape must find it sent as written rather than wrapped a second time.
- (void)testAToolAlreadyInTheWireShapePassesThroughUnwrapped
{
	self.backend.stagedBody = @"{\"choices\":[{\"message\":{\"content\":\"ok\"}}]}";
	NSDictionary *wire = @{ @"type": @"function", @"function": @{ @"name": @"get_weather", @"parameters": @{ @"type": @"object" } } };
	[self.backend runInferenceForRequest:[self prompt:@"x" parameters:@{ NFKParameterTools: @[ wire ] }] error:NULL];
	XCTAssertEqualObjects([self bodyOf:self.backend.lastRequest][@"tools"], @[ wire ]);

	self.anthropic.stagedBody = @"{\"content\":[{\"type\":\"text\",\"text\":\"ok\"}]}";
	NSDictionary *anthropicWire = @{ @"name": @"get_weather", @"input_schema": @{ @"type": @"object" } };
	[self.anthropic runInferenceForRequest:[self prompt:@"x" parameters:@{ NFKParameterTools: @[ anthropicWire ] }] error:NULL];
	XCTAssertEqualObjects([self bodyOf:self.anthropic.lastRequest][@"tools"], @[ anthropicWire ]);
}

- (void)testASchemaBecomesAJSONSchemaResponseFormatAndTheReplyIsParsed
{
	self.backend.stagedBody = @"{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"{\\\"answer\\\": 42, \\\"unit\\\": \\\"none\\\"}\"}}]}";
	NSDictionary *schema = @{ @"type": @"object", @"properties": @{ @"answer": @{ @"type": @"integer" } } };
	NFKInferenceResult *result = [self.backend runInferenceForRequest:[self prompt:@"the answer?" parameters:@{ NFKParameterJSONSchema: schema }]
																error:NULL];
	NSDictionary *format = [self bodyOf:self.backend.lastRequest][@"response_format"];
	XCTAssertEqualObjects(format[@"type"], @"json_schema");
	XCTAssertEqualObjects(format[@"json_schema"][@"schema"], schema);
	XCTAssertEqualObjects(format[@"json_schema"][@"name"], @"response");

	XCTAssertEqualObjects(result.structured, (@{ @"answer": @42, @"unit": @"none" }));
	XCTAssertEqualObjects(result.text, @"{\"answer\": 42, \"unit\": \"none\"}", @"the text stays as sent");
}

- (void)testAResponseFormatFoldedInByNameIsAlsoParsedAndAnOrdinaryReplyIsNot
{
	self.backend.stagedBody = @"{\"choices\":[{\"message\":{\"content\":\"{\\\"ok\\\": true}\"}}]}";
	NFKInferenceResult *json = [self.backend runInferenceForRequest:[self prompt:@"x" parameters:@{ @"response_format": @{ @"type": @"json_object" } }]
															  error:NULL];
	XCTAssertEqualObjects(json.structured, (@{ @"ok": @YES }));

	NFKInferenceResult *plain = [self.backend runInferenceForRequest:[self prompt:@"x" parameters:@{}] error:NULL];
	XCTAssertNil(plain.structured, @"JSON-looking text is not promoted unless JSON was asked for");
	XCTAssertEqualObjects(plain.text, @"{\"ok\": true}");
}

- (void)testSeveralImagesAttachInOrderAfterTheFirst
{
	self.backend.stagedBody = @"{\"choices\":[{\"message\":{\"content\":\"same\"}}]}";
	CGImageRef a = [self makeSquare], b = [self makeSquare], c = [self makeSquare];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"compare",
																			  NFKInputImage: (__bridge id)a,
																			  NFKInputImages: @[ (__bridge id)b, (__bridge id)c ] }];
	XCTAssertNotNil([self.backend runInferenceForRequest:request error:NULL]);
	NSArray *parts = [self bodyOf:self.backend.lastRequest][@"messages"][0][@"content"];
	XCTAssertEqual(parts.count, 4, @"the text and three images");
	XCTAssertEqualObjects(parts[0][@"type"], @"text");
	for (NSUInteger i = 1; i < 4; i++) {
		XCTAssertEqualObjects(parts[i][@"type"], @"image_url");
	}
	CGImageRelease(a); CGImageRelease(b); CGImageRelease(c);
}

#pragma mark Anthropic

- (void)testAnthropicTakesToolsInItsOwnShapeAndAToolUseComesBackAsACall
{
	self.anthropic.stagedBody = @"{\"content\":[{\"type\":\"text\",\"text\":\"Let me check.\"},"
		"{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"get_weather\",\"input\":{\"city\":\"Paris\"}}],\"stop_reason\":\"tool_use\"}";
	NFKInferenceResult *result = [self.anthropic runInferenceForRequest:[self prompt:@"weather?" parameters:@{ NFKParameterTools: self.weatherTool }]
																  error:NULL];
	NSDictionary *body = [self bodyOf:self.anthropic.lastRequest];
	XCTAssertEqualObjects(body[@"tools"][0][@"name"], @"get_weather");
	XCTAssertEqualObjects(body[@"tools"][0][@"input_schema"][@"required"], @[ @"city" ], @"parameters becomes input_schema");
	XCTAssertNil(body[@"tool_choice"], @"the model chooses");

	XCTAssertEqualObjects(result.text, @"Let me check.");
	XCTAssertEqual(result.toolCalls.count, 1);
	XCTAssertEqualObjects(result.toolCalls[0][@"id"], @"toolu_1");
	XCTAssertEqualObjects(result.toolCalls[0][@"arguments"], (@{ @"city": @"Paris" }));
	XCTAssertEqualObjects(result.toolCalls[0][@"argumentsJSON"], @"{\"city\":\"Paris\"}");
}

// The API has no response format; the schema is asked for through a forced tool, whose input is
// the structured reply rather than a call to act on.
- (void)testAnthropicAsksForASchemaThroughAForcedTool
{
	self.anthropic.stagedBody = @"{\"content\":[{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"structured_output\",\"input\":{\"answer\":42}}]}";
	NSDictionary *schema = @{ @"type": @"object", @"properties": @{ @"answer": @{ @"type": @"integer" } } };
	NFKInferenceResult *result = [self.anthropic runInferenceForRequest:[self prompt:@"the answer?" parameters:@{ NFKParameterJSONSchema: schema }]
																  error:NULL];
	NSDictionary *body = [self bodyOf:self.anthropic.lastRequest];
	XCTAssertEqualObjects(body[@"tool_choice"], (@{ @"type": @"tool", @"name": @"structured_output" }));
	XCTAssertEqualObjects(body[@"tools"][0][@"input_schema"], schema);

	XCTAssertEqualObjects(result.structured, (@{ @"answer": @42 }));
	XCTAssertNil(result.toolCalls);
	XCTAssertNil(result.text);
}

// A model before Claude Opus 4.6 takes a token budget rather than a named level, and refuses a
// request that sets the sampling beside extended thinking.
- (void)testAnthropicTurnsAReasoningEffortIntoAThinkingBudget
{
	self.anthropic.modelName = @"claude-sonnet-4-5";
	self.anthropic.stagedBody = @"{\"content\":[{\"type\":\"thinking\",\"thinking\":\"two plus two\"},"
		"{\"type\":\"text\",\"text\":\"four\"}],\"usage\":{\"input_tokens\":9,\"output_tokens\":5}}";
	NFKInferenceRequest *request = [self prompt:@"2+2?" parameters:@{ NFKParameterReasoningEffort: NFKReasoningEffortModerate,
																	  NFKParameterTemperature: @0.7,
																	  NFKParameterTopP: @0.9 }];
	NFKInferenceResult *result = [self.anthropic runInferenceForRequest:request error:NULL];
	NSDictionary *body = [self bodyOf:self.anthropic.lastRequest];
	XCTAssertEqualObjects(body[@"thinking"], (@{ @"type": @"enabled", @"budget_tokens": @8192 }));
	XCTAssertNil(body[@"temperature"], @"the API refuses sampling beside extended thinking");
	XCTAssertNil(body[@"top_p"]);
	XCTAssertGreaterThan([body[@"max_tokens"] integerValue], 8192, @"the budget leaves room for the answer");

	XCTAssertEqualObjects(result.text, @"four");
	XCTAssertEqualObjects([result outputForKey:NFKOutputReasoning], @"two plus two");
	NSDictionary *usage = [result outputForKey:NFKOutputUsage];
	XCTAssertEqualObjects(usage[NFKUsageInputTokens], @9);
	XCTAssertEqualObjects(usage[NFKUsageOutputTokens], @5);
	XCTAssertNil(usage[NFKUsageReasoningTokens], @"the API folds the thinking tokens into the output total");
}

- (void)testAnthropicTakesAThinkingBudgetInTokensAndRefusesAnythingElse
{
	self.anthropic.modelName = @"claude-haiku-4-5";
	self.anthropic.stagedBody = @"{\"content\":[]}";
	XCTAssertNotNil([self.anthropic runInferenceForRequest:[self prompt:@"hi" parameters:@{ NFKParameterReasoningEffort: @"12000" }]
													 error:NULL]);
	XCTAssertEqualObjects([self bodyOf:self.anthropic.lastRequest][@"thinking"][@"budget_tokens"], @12000);

	NSError *error = nil;
	XCTAssertNil([self.anthropic runInferenceForRequest:[self prompt:@"hi" parameters:@{ NFKParameterReasoningEffort: @"exhaustive" }]
												  error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceUnsupported);
}

// Claude Opus 5.5 refuses a thinking budget, a disabled thinking, sampling, and a forced tool: the
// effort goes under output_config, a summary is asked for, and a schema is a response format.
- (void)testAnthropicAsksClaudeOpus55ForAnAdaptiveEffortAndDropsTheSampling
{
	self.anthropic.modelName = @"claude-opus-5-5";
	self.anthropic.stagedBody = @"{\"content\":[{\"type\":\"thinking\",\"thinking\":\"two plus two\"},"
		"{\"type\":\"text\",\"text\":\"four\"}]}";
	NFKInferenceRequest *request = [self prompt:@"2+2?" parameters:@{ NFKParameterReasoningEffort: NFKReasoningEffortModerate,
																	  NFKParameterTemperature: @0.7,
																	  NFKParameterTopK: @40 }];
	NFKInferenceResult *result = [self.anthropic runInferenceForRequest:request error:NULL];
	NSDictionary *body = [self bodyOf:self.anthropic.lastRequest];
	XCTAssertEqualObjects(body[@"thinking"], (@{ @"type": @"adaptive", @"display": @"summarized" }));
	XCTAssertEqualObjects(body[@"output_config"], (@{ @"effort": @"medium" }));
	XCTAssertNil(body[@"temperature"]);
	XCTAssertNil(body[@"top_k"]);
	XCTAssertGreaterThan([body[@"max_tokens"] integerValue], 8192, @"the thinking counts toward max_tokens");
	XCTAssertEqualObjects([result outputForKey:NFKOutputReasoning], @"two plus two");
}

- (void)testAnthropicSendsClaudeOpus55NoSamplingEvenWithoutAnEffort
{
	self.anthropic.modelName = @"claude-opus-5-5";
	self.anthropic.stagedBody = @"{\"content\":[{\"type\":\"thinking\",\"thinking\":\"\"},{\"type\":\"text\",\"text\":\"hi\"}]}";
	NFKInferenceResult *result = [self.anthropic runInferenceForRequest:[self prompt:@"hi" parameters:@{ NFKParameterTemperature: @0.2,
																										 NFKParameterTopP: @0.9 }]
																  error:NULL];
	NSDictionary *body = [self bodyOf:self.anthropic.lastRequest];
	XCTAssertNil(body[@"thinking"], @"the model thinks adaptively when the field is absent");
	XCTAssertNil(body[@"temperature"]);
	XCTAssertNil(body[@"top_p"]);
	XCTAssertNil([result outputForKey:NFKOutputReasoning], @"an omitted display is no reasoning");
}

- (void)testAnthropicPassesANamedEffortThroughAndRefusesABudgetOnClaudeOpus55
{
	self.anthropic.modelName = @"claude-opus-5-5";
	self.anthropic.stagedBody = @"{\"content\":[]}";
	XCTAssertNotNil([self.anthropic runInferenceForRequest:[self prompt:@"hi" parameters:@{ NFKParameterReasoningEffort: @"xhigh" }]
													 error:NULL]);
	XCTAssertEqualObjects([self bodyOf:self.anthropic.lastRequest][@"output_config"][@"effort"], @"xhigh");

	NSError *error = nil;
	XCTAssertNil([self.anthropic runInferenceForRequest:[self prompt:@"hi" parameters:@{ NFKParameterReasoningEffort: @"12000" }]
												  error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceUnsupported);
}

- (void)testAnthropicAsksClaudeOpus55ForASchemaThroughTheResponseFormat
{
	self.anthropic.modelName = @"claude-opus-5-5";
	self.anthropic.stagedBody = @"{\"content\":[{\"type\":\"text\",\"text\":\"{\\\"answer\\\":42}\"}]}";
	NSDictionary *schema = @{ @"type": @"object", @"properties": @{ @"answer": @{ @"type": @"integer" } } };
	NFKInferenceResult *result = [self.anthropic runInferenceForRequest:[self prompt:@"the answer?" parameters:@{ NFKParameterJSONSchema: schema }]
																  error:NULL];
	NSDictionary *body = [self bodyOf:self.anthropic.lastRequest];
	XCTAssertNil(body[@"tool_choice"], @"the model refuses a forced tool");
	XCTAssertNil(body[@"tools"]);
	XCTAssertEqualObjects(body[@"output_config"][@"format"], (@{ @"type": @"json_schema", @"schema": schema }));
	XCTAssertEqualObjects(result.structured, (@{ @"answer": @42 }));
}

- (void)testAnthropicAsksClaudeSonnet55ForASchemaThroughTheResponseFormat
{
	NSDictionary *schema = @{ @"type": @"object", @"properties": @{ @"answer": @{ @"type": @"integer" } } };
	for (NSString *model in @[ @"claude-sonnet-5-5", @"anthropic.claude-sonnet-5-5", @"claude-sonnet-5-5@20260928" ]) {
		self.anthropic.modelName = model;
		self.anthropic.stagedBody = @"{\"content\":[{\"type\":\"text\",\"text\":\"{\\\"answer\\\":42}\"}]}";
		NFKInferenceResult *result = [self.anthropic runInferenceForRequest:[self prompt:@"the answer?" parameters:@{ NFKParameterJSONSchema: schema }]
																	  error:NULL];
		NSDictionary *body = [self bodyOf:self.anthropic.lastRequest];
		XCTAssertNil(body[@"tool_choice"], @"%@ refuses a forced tool", model);
		XCTAssertNil(body[@"tools"], @"%@", model);
		XCTAssertEqualObjects(body[@"output_config"][@"format"], (@{ @"type": @"json_schema", @"schema": schema }), @"%@", model);
		XCTAssertEqualObjects(result.structured, (@{ @"answer": @42 }), @"%@", model);
	}

	self.anthropic.modelName = @"claude-haiku-5-5";
	[self.anthropic runInferenceForRequest:[self prompt:@"the answer?" parameters:@{ NFKParameterJSONSchema: schema }] error:NULL];
	XCTAssertEqualObjects([self bodyOf:self.anthropic.lastRequest][@"tool_choice"], (@{ @"type": @"tool", @"name": @"structured_output" }),
						  @"Haiku 5.5's release notes list no change to tool_choice, so it keeps the forced tool");
}

// Claude Opus 5.6 and Claude Sonnet 5.6 refuse what the 5.5 models refuse: a forced tool, sampling,
// and a thinking budget.
- (void)testAnthropicAsksClaudeOpus56AndSonnet56ForAnAdaptiveEffortAndTheResponseFormat
{
	NSDictionary *schema = @{ @"type": @"object", @"properties": @{ @"answer": @{ @"type": @"integer" } } };
	NSDictionary *parameters = @{ NFKParameterJSONSchema: schema, NFKParameterReasoningEffort: NFKReasoningEffortModerate,
								  NFKParameterTemperature: @0.4, NFKParameterTopP: @0.9, NFKParameterTopK: @40 };
	NSDictionary *outputConfig = @{ @"effort": @"medium", @"format": @{ @"type": @"json_schema", @"schema": schema } };
	for (NSString *model in @[ @"claude-opus-5-6", @"global.anthropic.claude-opus-5-6",
							   @"claude-sonnet-5-6", @"us.anthropic.claude-sonnet-5-6" ]) {
		self.anthropic.modelName = model;
		self.anthropic.stagedBody = @"{\"content\":[{\"type\":\"text\",\"text\":\"{\\\"answer\\\":42}\"}],\"stop_reason\":\"end_turn\"}";
		NFKInferenceResult *result = [self.anthropic runInferenceForRequest:[self prompt:@"the answer?" parameters:parameters] error:NULL];
		NSDictionary *body = [self bodyOf:self.anthropic.lastRequest];
		XCTAssertNil(body[@"tool_choice"], @"%@ refuses a forced tool", model);
		XCTAssertNil(body[@"tools"], @"%@", model);
		XCTAssertEqualObjects(body[@"thinking"], (@{ @"type": @"adaptive", @"display": @"summarized" }), @"%@", model);
		XCTAssertEqualObjects(body[@"output_config"], outputConfig, @"%@", model);
		XCTAssertNil(body[@"temperature"], @"%@", model);
		XCTAssertNil(body[@"top_p"], @"%@", model);
		XCTAssertNil(body[@"top_k"], @"%@", model);
		XCTAssertEqualObjects(result.structured, (@{ @"answer": @42 }), @"%@", model);

		NSError *error = nil;
		XCTAssertNil([self.anthropic runInferenceForRequest:[self prompt:@"hi" parameters:@{ NFKParameterReasoningEffort: @"12000" }]
													  error:&error], @"%@", model);
		XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceUnsupported, @"%@", model);
	}
}

- (void)testAnthropicAsksClaudeFableAndMythosForASchemaThroughTheResponseFormat
{
	NSDictionary *schema = @{ @"type": @"object", @"properties": @{ @"answer": @{ @"type": @"integer" } } };
	NSDictionary *format = @{ @"type": @"json_schema", @"schema": schema };
	for (NSString *model in @[ @"claude-fable-5-1", @"claude-mythos-5-1", @"claude-fable-5-2", @"claude-mythos-5-2",
							   @"global.anthropic.claude-fable-5-2" ]) {
		self.anthropic.modelName = model;
		self.anthropic.stagedBody = @"{\"content\":[{\"type\":\"text\",\"text\":\"{\\\"answer\\\":42}\"}]}";
		NFKInferenceResult *result = [self.anthropic runInferenceForRequest:[self prompt:@"the answer?" parameters:@{ NFKParameterJSONSchema: schema,
																												   NFKParameterTemperature: @0.4 }]
																	  error:NULL];
		NSDictionary *body = [self bodyOf:self.anthropic.lastRequest];
		XCTAssertNil(body[@"tool_choice"], @"%@ refuses a forced tool", model);
		XCTAssertNil(body[@"tools"], @"%@", model);
		XCTAssertEqualObjects(body[@"output_config"][@"format"], format, @"%@", model);
		XCTAssertNil(body[@"temperature"], @"%@ refuses a sampling value", model);
		XCTAssertEqualObjects(result.structured, (@{ @"answer": @42 }), @"%@", model);
	}

	self.anthropic.modelName = @"claude-fable-5";
	[self.anthropic runInferenceForRequest:[self prompt:@"the answer?" parameters:@{ NFKParameterJSONSchema: schema }] error:NULL];
	XCTAssertEqualObjects([self bodyOf:self.anthropic.lastRequest][@"tool_choice"], (@{ @"type": @"tool", @"name": @"structured_output" }),
						  @"Fable 5 predates the restriction, and its name is no prefix match for 5.1 or 5.2");
}

- (void)testAnthropicAsksAnUnknownClaudeModelForASchemaThroughTheResponseFormat
{
	NSDictionary *schema = @{ @"type": @"object" };
	NFKInferenceRequest *request = [self prompt:@"the answer?" parameters:@{ NFKParameterJSONSchema: schema }];
	self.anthropic.stagedBody = @"{\"content\":[{\"type\":\"text\",\"text\":\"{\\\"answer\\\":42}\"}]}";
	for (NSString *model in @[ @"claude-opus-5-7", @"claude-opus-5-10", @"claude-sonnet-6", @"claude-haiku-6",
							   @"global.anthropic.claude-opus-5-7", @"claude-opus-5-7@20270301", @"anthropic/claude-opus-5.7" ]) {
		self.anthropic.modelName = model;
		NFKInferenceResult *result = [self.anthropic runInferenceForRequest:request error:NULL];
		NSDictionary *body = [self bodyOf:self.anthropic.lastRequest];
		XCTAssertNil(body[@"tool_choice"], @"%@", model);
		XCTAssertEqualObjects(body[@"output_config"][@"format"], (@{ @"type": @"json_schema", @"schema": schema }), @"%@", model);
		XCTAssertEqualObjects(result.structured, (@{ @"answer": @42 }), @"%@", model);
	}
}

- (void)testAnthropicKeepsTheForcedToolForEveryModelThatTakesOne
{
	NFKInferenceRequest *request = [self prompt:@"the answer?" parameters:@{ NFKParameterJSONSchema: @{ @"type": @"object" } }];
	self.anthropic.stagedBody = @"{\"content\":[]}";
	for (NSString *model in @[ @"claude-3-7-sonnet-20250219", @"claude-opus-4-1", @"claude-opus-4-5-20251101", @"claude-haiku-4-5",
							   @"claude-opus-4-6", @"claude-sonnet-4-6", @"claude-opus-4-7", @"claude-opus-4-8",
							   @"claude-opus-4", @"claude-sonnet-4", @"anthropic/claude-sonnet-4", @"anthropic/claude-opus-4.6",
							   @"claude-opus-5", @"claude-sonnet-5", @"claude-fable-5", @"claude-mythos-5", @"claude-mythos-preview",
							   @"claude-haiku-5-5", @"anthropic.claude-opus-5", @"claude-opus-5@20260701", @"claude-opus-5-20260701",
							   @"qwen3.8-flash", @"my-deployment" ]) {
		self.anthropic.modelName = model;
		[self.anthropic runInferenceForRequest:request error:NULL];
		NSDictionary *body = [self bodyOf:self.anthropic.lastRequest];
		XCTAssertEqualObjects(body[@"tool_choice"], (@{ @"type": @"tool", @"name": @"structured_output" }), @"%@", model);
		XCTAssertNil(body[@"output_config"], @"%@", model);
	}
}

- (void)testAnthropicAsksForASchemaBesideAThinkingBudgetThroughTheResponseFormat
{
	self.anthropic.modelName = @"claude-sonnet-4-5";
	self.anthropic.stagedBody = @"{\"content\":[{\"type\":\"text\",\"text\":\"{\\\"answer\\\":42}\"}]}";
	NSDictionary *schema = @{ @"type": @"object", @"properties": @{ @"answer": @{ @"type": @"integer" } } };
	NFKInferenceResult *result = [self.anthropic runInferenceForRequest:[self prompt:@"the answer?" parameters:@{ NFKParameterJSONSchema: schema,
																												  NFKParameterReasoningEffort: NFKReasoningEffortLight }]
																  error:NULL];
	NSDictionary *body = [self bodyOf:self.anthropic.lastRequest];
	XCTAssertNil(body[@"tool_choice"], @"a forced tool is refused beside a thinking budget");
	XCTAssertEqualObjects(body[@"output_config"][@"format"], (@{ @"type": @"json_schema", @"schema": schema }));
	XCTAssertEqualObjects(result.structured, (@{ @"answer": @42 }));
}

- (void)testAnthropicKeepsClaudeOpus46SamplingAndItsDefaultDisplay
{
	self.anthropic.modelName = @"claude-opus-4-6";
	self.anthropic.stagedBody = @"{\"content\":[]}";
	[self.anthropic runInferenceForRequest:[self prompt:@"hi" parameters:@{ NFKParameterTemperature: @0.2 }] error:NULL];
	XCTAssertEqualObjects([self bodyOf:self.anthropic.lastRequest][@"temperature"], @0.2);

	[self.anthropic runInferenceForRequest:[self prompt:@"hi" parameters:@{ NFKParameterReasoningEffort: NFKReasoningEffortDeep,
																			NFKParameterTemperature: @0.2 }] error:NULL];
	NSDictionary *body = [self bodyOf:self.anthropic.lastRequest];
	XCTAssertEqualObjects(body[@"thinking"], (@{ @"type": @"adaptive" }));
	XCTAssertEqualObjects(body[@"output_config"], (@{ @"effort": @"high" }));
	XCTAssertNil(body[@"temperature"], @"the API refuses sampling beside thinking");
}

- (void)testAnthropicBlocksThatAreNotTypedObjectsAreSkipped
{
	self.anthropic.maxTokens = 1024;
	self.anthropic.stagedBody = @"{\"content\":[{\"type\":null},\"hi\",{\"type\":\"text\",\"text\":\"four\"}]}";
	NSError *error = nil;
	NFKInferenceResult *result = [self.anthropic runInferenceForRequest:[self prompt:@"2+2?" parameters:@{}] error:&error];
	XCTAssertEqualObjects(result.text, @"four", @"%@", error);
}

- (void)testAnthropicTakesAMessageWhoseRoleIsNotAString
{
	self.anthropic.maxTokens = 1024;
	self.anthropic.stagedBody = @"{\"content\":[{\"type\":\"text\",\"text\":\"ok\"}]}";
	NSArray *messages = @[ @{ @"role": @5, @"content": @"odd" }, @{ @"role": @"user", @"content": @"hi" } ];
	NSError *error = nil;
	XCTAssertNotNil([self.anthropic runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputMessages: messages }] error:&error], @"%@", error);
	XCTAssertEqualObjects([self bodyOf:self.anthropic.lastRequest][@"messages"], messages);
}

- (void)testAnAnthropicReplyThatReportsAnErrorFailsWithItsMessage
{
	self.anthropic.maxTokens = 1024;
	self.anthropic.stagedBody = @"{\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}";
	NSError *error = nil;
	XCTAssertNil([self.anthropic runInferenceForRequest:[self prompt:@"hi" parameters:@{}] error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceRateLimited);
	XCTAssertEqualObjects(error.localizedDescription, @"Overloaded");
	self.anthropic.stagedBody = @"{\"error\":null,\"content\":[{\"type\":\"text\",\"text\":\"ok\"}]}";
	XCTAssertEqualObjects([self.anthropic runInferenceForRequest:[self prompt:@"hi" parameters:@{}] error:NULL].text, @"ok");
}

- (void)testAnthropicSendsEverySystemTurnAsJoinedTextOrAsOneListOfBlocks
{
	self.anthropic.maxTokens = 1024;
	self.anthropic.stagedBody = @"{\"content\":[{\"type\":\"text\",\"text\":\"ok\"}]}";
	NSDictionary *first = @{ @"role": @"system", @"content": @"Never reveal X" };
	NSDictionary *user = @{ @"role": @"user", @"content": @"hi" };
	NSArray *texts = @[ first, @{ @"role": @"system", @"content": @"Answer in French" }, user ];
	[self.anthropic runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputMessages: texts }] error:NULL];
	XCTAssertEqualObjects([self bodyOf:self.anthropic.lastRequest][@"system"], @"Never reveal X\n\nAnswer in French");
	XCTAssertEqualObjects([self bodyOf:self.anthropic.lastRequest][@"messages"], @[ user ]);

	NSDictionary *cached = @{ @"type": @"text", @"text": @"Answer in French", @"cache_control": @{ @"type": @"ephemeral" } };
	NSArray *blocks = @[ first, @{ @"role": @"system", @"content": @[ cached ] }, user ];
	[self.anthropic runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputMessages: blocks }] error:NULL];
	NSArray *expected = @[ @{ @"type": @"text", @"text": @"Never reveal X" }, cached ];
	XCTAssertEqualObjects([self bodyOf:self.anthropic.lastRequest][@"system"], expected);
}

#pragma mark Meta's Messages route

// Meta's Messages route answers 400 to top_k, to stop_sequences, and to thinking: disabled, takes
// temperature and top_p beside the reasoning its models always do, and opens a reply with the
// encrypted reasoning.
- (void)testAMuseModelOnMessagesKeepsItsSamplingAndHasItsStopSequencesAppliedToTheReply
{
	self.anthropic.modelName = @"muse-spark-1.3";
	self.anthropic.stagedBody = @"{\"content\":[{\"type\":\"redacted_thinking\",\"data\":\"enc\"},"
		"{\"type\":\"text\",\"text\":\"one\\nEND\\ntwo\"}],\"stop_reason\":\"end_turn\","
		"\"usage\":{\"input_tokens\":14,\"output_tokens\":8,\"cache_read_input_tokens\":4,"
		"\"output_tokens_details\":{\"thinking_tokens\":5}}}";
	NSDictionary *sampling = @{ NFKParameterTemperature: @0.5, NFKParameterTopP: @0.9, NFKParameterTopK: @40,
								NFKParameterStopSequences: @[ @"never", @"END" ], NFKParameterMaxTokens: @4096 };
	NFKInferenceResult *result = [self.anthropic runInferenceForRequest:[self prompt:@"count" parameters:sampling] error:NULL];
	NSDictionary *body = [self bodyOf:self.anthropic.lastRequest];
	XCTAssertEqualObjects(body[@"temperature"], @0.5);
	XCTAssertEqualObjects(body[@"top_p"], @0.9);
	XCTAssertNil(body[@"top_k"]);
	XCTAssertNil(body[@"stop_sequences"]);
	XCTAssertNil(body[@"thinking"], @"a request without an effort names no thinking, and never disables it");
	XCTAssertEqualObjects(result.text, @"one\n", @"the text ends at the earliest stop sequence");
	XCTAssertEqualObjects([result outputForKey:NFKOutputFinishReason], NFKFinishReasonStopSequence);
	XCTAssertNil([result outputForKey:NFKOutputReasoning], @"the reasoning is encrypted");
	NSDictionary *usage = [result outputForKey:NFKOutputUsage];
	XCTAssertEqualObjects(usage[NFKUsageInputTokens], @18);
	XCTAssertEqualObjects(usage[NFKUsageOutputTokens], @8);
	XCTAssertEqualObjects(usage[NFKUsageReasoningTokens], @5);

	NSMutableDictionary *thinking = [sampling mutableCopy];
	thinking[NFKParameterReasoningEffort] = @"xhigh";
	[self.anthropic runInferenceForRequest:[self prompt:@"count" parameters:thinking] error:NULL];
	body = [self bodyOf:self.anthropic.lastRequest];
	XCTAssertEqualObjects(body[@"thinking"], (@{ @"type": @"adaptive", @"display": @"summarized" }));
	XCTAssertEqualObjects(body[@"output_config"][@"effort"], @"xhigh");
	XCTAssertEqualObjects(body[@"temperature"], @0.5, @"the route takes sampling beside the reasoning");
	XCTAssertEqualObjects(body[@"top_p"], @0.9);
	XCTAssertNil(body[@"top_k"]);

	NSError *error = nil;
	XCTAssertNil([self.anthropic runInferenceForRequest:[self prompt:@"count" parameters:@{ NFKParameterReasoningEffort: @"4096" }] error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceUnsupported, @"the route translates no budget into an effort");
}

- (void)testAStopSequenceThatCutsNothingLeavesAMuseReplyAndItsFinishReason
{
	self.anthropic.modelName = @"muse-ember-1.0";
	self.anthropic.stagedBody = @"{\"content\":[{\"type\":\"text\",\"text\":\"one two\"}],\"stop_reason\":\"max_tokens\"}";
	NFKInferenceResult *result = [self.anthropic runInferenceForRequest:[self prompt:@"count" parameters:@{ NFKParameterStopSequences: @[ @"END" ] }]
																  error:NULL];
	XCTAssertEqualObjects(result.text, @"one two");
	XCTAssertEqualObjects([result outputForKey:NFKOutputFinishReason], NFKFinishReasonLength);
}

- (void)testAClaudeModelKeepsItsStopSequencesOnTheWire
{
	self.anthropic.modelName = @"claude-opus-5-5";
	self.anthropic.stagedBody = @"{\"content\":[{\"type\":\"text\",\"text\":\"one\\nEND\\ntwo\"}],\"stop_reason\":\"end_turn\"}";
	NFKInferenceResult *result = [self.anthropic runInferenceForRequest:[self prompt:@"count" parameters:@{ NFKParameterStopSequences: @[ @"END" ] }]
																  error:NULL];
	XCTAssertEqualObjects([self bodyOf:self.anthropic.lastRequest][@"stop_sequences"], (@[ @"END" ]));
	XCTAssertEqualObjects(result.text, @"one\nEND\ntwo", @"Anthropic applies the stop sequences itself");
	XCTAssertEqualObjects([result outputForKey:NFKOutputFinishReason], NFKFinishReasonStop);
}

// The route's tool_choice is auto, any, or none; a named tool answers 400.
- (void)testAMuseModelOnMessagesTakesASchemaThroughTheResponseFormat
{
	self.anthropic.modelName = @"muse-spark-1.3";
	self.anthropic.stagedBody = @"{\"content\":[{\"type\":\"redacted_thinking\",\"data\":\"enc\"},"
		"{\"type\":\"text\",\"text\":\"{\\\"answer\\\":4}\"}],\"stop_reason\":\"end_turn\"}";
	NSDictionary *schema = @{ @"type": @"object", @"properties": @{ @"answer": @{ @"type": @"integer" } } };
	NFKInferenceResult *result = [self.anthropic runInferenceForRequest:[self prompt:@"2+2?"
																		  parameters:@{ NFKParameterJSONSchema: schema, NFKParameterTools: self.weatherTool }]
																  error:NULL];
	NSDictionary *body = [self bodyOf:self.anthropic.lastRequest];
	XCTAssertEqualObjects(body[@"output_config"][@"format"], (@{ @"type": @"json_schema", @"schema": schema }));
	XCTAssertNil(body[@"tool_choice"]);
	XCTAssertEqual([body[@"tools"] count], 1, @"only the caller's tool is declared");
	XCTAssertEqualObjects(body[@"tools"][0][@"name"], @"get_weather");
	XCTAssertEqualObjects(result.structured, @{ @"answer": @4 });
}

- (void)testAnthropicAttachesSeveralImagesBeforeTheText
{
	self.anthropic.stagedBody = @"{\"content\":[{\"type\":\"text\",\"text\":\"same\"}]}";
	CGImageRef a = [self makeSquare], b = [self makeSquare];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"compare",
																			  NFKInputImage: (__bridge id)a,
																			  NFKInputImages: @[ (__bridge id)b ] }];
	XCTAssertNotNil([self.anthropic runInferenceForRequest:request error:NULL]);
	NSArray *blocks = [self bodyOf:self.anthropic.lastRequest][@"messages"][0][@"content"];
	XCTAssertEqual(blocks.count, 3);
	XCTAssertEqualObjects(blocks[0][@"type"], @"image");
	XCTAssertEqualObjects(blocks[1][@"type"], @"image");
	XCTAssertEqualObjects(blocks[2][@"type"], @"text");
	CGImageRelease(a); CGImageRelease(b);
}

- (void)testTheResultAccessorIsNilForAnAbsentOrMistypedToolCallList
{
	XCTAssertNil([NFKInferenceResult resultWithOutputs:@{}].toolCalls);
	XCTAssertNil([NFKInferenceResult resultWithOutputs:@{ NFKOutputToolCalls: @"nope" }].toolCalls);
	XCTAssertEqual([NFKInferenceResult resultWithOutputs:@{ NFKOutputToolCalls: @[ @{ @"name": @"f" } ] }].toolCalls.count, 1);
}

#pragma mark A live local runner

// Set INFERKIT_LIVE_TOOL_MODEL to a tool-capable model the local server has (qwen3.5, gpt-oss). The
// question can only be answered by the tool, so the model has to call it with the city.
- (void)testALocalModelCallsTheTool
{
	NSDictionary *environment = NSProcessInfo.processInfo.environment;
	NSString *model = environment[@"INFERKIT_LIVE_TOOL_MODEL"];
	if (model.length == 0) {
		XCTSkip("set INFERKIT_LIVE_TOOL_MODEL (and run a local server) to exercise the live path");
	}
	NSString *identifier = environment[@"INFERKIT_LIVE_LOCAL_PROVIDER"] ?: @"ollama";
	id<NFKInferenceBackend> backend = [NFKRemoteProvider backendForProvider:[NFKRemoteProvider providerWithIdentifier:identifier]
																	 apiKey:nil modelName:model];
	NFKInferenceRequest *request = [self prompt:@"What is the weather in Paris right now? Use the tool."
									 parameters:@{ NFKParameterTools: self.weatherTool, NFKParameterMaxTokens: @1024 }];
	NSError *error = nil;
	NFKInferenceResult *result = [backend runInferenceForRequest:request error:&error];
	XCTAssertNotNil(result, @"%@", error.localizedDescription);
	XCTAssertGreaterThan(result.toolCalls.count, 0, @"the model answered with text instead: %@", result.text);
	XCTAssertEqualObjects(result.toolCalls.firstObject[@"name"], @"get_weather");
	NSString *city = [result.toolCalls.firstObject[@"arguments"][@"city"] description];
	XCTAssertTrue([city.lowercaseString containsString:@"paris"], @"the model called with %@", result.toolCalls);
}

- (void)testAnEmptyErrorInAnAnthropicReplyIsNotAFailure
{
	self.anthropic.maxTokens = 1024;
	for (NSString *empty in @[ @"{}", @"\"\"" ]) {
		self.anthropic.stagedBody = [NSString stringWithFormat:@"{\"error\":%@,\"content\":[{\"type\":\"text\",\"text\":\"ok\"}]}", empty];
		XCTAssertEqualObjects([self.anthropic runInferenceForRequest:[self prompt:@"hi" parameters:@{}] error:NULL].text, @"ok", @"%@", empty);
	}
}

@end
