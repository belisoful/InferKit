//
//  NFKRemoteTokenCounterTests.m
//  InferKitTests
//
//  Token counting and classification through stubbed transports: each style's path, body, key
//  header, and reply field.
//

#import <XCTest/XCTest.h>
#import <InferKit/NFKRemoteTokenCounter.h>
#import <InferKit/NFKRemoteClassifierBackend.h>
#import <InferKit/NFKRemoteProvider.h>
#import <InferKit/NFKClassification.h>
#import <InferKit/NFKInferenceRequest.h>
#import <InferKit/NFKInferenceResult.h>
#import <InferKit/NFKInferenceKeys.h>
#import <InferKit/NFKErrors.h>

@interface NFKStubTokenCounter : NFKRemoteTokenCounter
@property (nonatomic, strong) NSURLRequest *lastRequest;
@property (nonatomic, copy) NSString *stagedBody;
@end

@implementation NFKStubTokenCounter
- (NSData *)sendRequest:(NSURLRequest *)request response:(NSHTTPURLResponse **)outResponse error:(NSError **)outError
{
	self.lastRequest = request;
	if (outResponse != NULL) {
		*outResponse = [[NSHTTPURLResponse alloc] initWithURL:request.URL statusCode:200 HTTPVersion:@"HTTP/1.1" headerFields:nil];
	}
	return [self.stagedBody dataUsingEncoding:NSUTF8StringEncoding];
}
@end

@interface NFKStubClassifier : NFKRemoteClassifierBackend
@property (nonatomic, strong) NSURLRequest *lastRequest;
@property (nonatomic, copy) NSString *stagedBody;
@end

@implementation NFKStubClassifier
- (NSData *)sendRequest:(NSURLRequest *)request response:(NSHTTPURLResponse **)outResponse error:(NSError **)outError
{
	self.lastRequest = request;
	if (outResponse != NULL) {
		*outResponse = [[NSHTTPURLResponse alloc] initWithURL:request.URL statusCode:200 HTTPVersion:@"HTTP/1.1" headerFields:nil];
	}
	return [self.stagedBody dataUsingEncoding:NSUTF8StringEncoding];
}
@end

@interface NFKRemoteTokenCounterTests : XCTestCase
@end

@implementation NFKRemoteTokenCounterTests

- (NFKStubTokenCounter *)counterFor:(NFKRemoteProvider *)provider model:(NSString *)model
{
	NFKRemoteTokenCounter *made = [NFKRemoteTokenCounter counterForProvider:provider apiKey:@"k" modelName:model];
	NFKStubTokenCounter *stub = [[NFKStubTokenCounter alloc] init];
	stub.endpointURL = made.endpointURL;
	stub.apiStyle = made.apiStyle;
	stub.apiKey = @"k";
	stub.modelName = model;
	return stub;
}

- (NSDictionary *)bodyOf:(NSURLRequest *)request
{
	return [NSJSONSerialization JSONObjectWithData:request.HTTPBody options:0 error:NULL];
}

- (void)testAnthropicCountsTheMessagesWithTheSystemTurnLifted
{
	NFKStubTokenCounter *counter = [self counterFor:NFKRemoteProvider.anthropic model:@"claude-opus-5-5"];
	counter.stagedBody = @"{\"input_tokens\":42}";
	NSArray *messages = @[ @{ @"role": @"system", @"content": @"Be brief." }, @{ @"role": @"user", @"content": @"Hi" } ];
	NSError *error = nil;
	NSNumber *count = [counter tokenCountForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputMessages: messages }] error:&error];
	XCTAssertEqualObjects(count, @42, @"%@", error);
	XCTAssertEqualObjects(counter.lastRequest.URL.absoluteString, @"https://api.anthropic.com/v1/messages/count_tokens");
	XCTAssertEqualObjects([counter.lastRequest valueForHTTPHeaderField:@"x-api-key"], @"k");
	NSDictionary *body = [self bodyOf:counter.lastRequest];
	XCTAssertEqualObjects(body[@"system"], @"Be brief.");
	XCTAssertEqual([body[@"messages"] count], 1);
}

- (void)testGeminiCountsThroughTheModelsPath
{
	NFKStubTokenCounter *counter = [self counterFor:NFKRemoteProvider.googleGemini model:@"gemini-3.8-flash"];
	counter.stagedBody = @"{\"totalTokens\":7}";
	XCTAssertEqualObjects([counter tokenCountForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hello" }] error:NULL], @7);
	XCTAssertEqualObjects(counter.lastRequest.URL.absoluteString,
						  @"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:countTokens");
	XCTAssertEqualObjects([counter.lastRequest valueForHTTPHeaderField:@"x-goog-api-key"], @"k");
}

- (void)testXAIAndLlamaCppReturnTheIdsAndTheCountIsTheirLength
{
	NFKStubTokenCounter *xai = [self counterFor:NFKRemoteProvider.xAI model:@"grok-4.7"];
	xai.stagedBody = @"{\"token_ids\":[{\"token_id\":1,\"string_token\":\"he\"},{\"token_id\":2,\"string_token\":\"llo\"}]}";
	XCTAssertEqualObjects([xai tokenIdentifiersForText:@"hello" error:NULL], (@[ @1, @2 ]));
	XCTAssertEqualObjects(xai.lastRequest.URL.absoluteString, @"https://api.x.ai/v1/tokenize-text");

	NFKStubTokenCounter *llama = [self counterFor:NFKRemoteProvider.llamaCpp model:@"m"];
	llama.stagedBody = @"{\"tokens\":[5,6,7]}";
	XCTAssertEqualObjects([llama tokenCountForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"abc" }] error:NULL], @3);
	XCTAssertEqualObjects(llama.lastRequest.URL.absoluteString, @"http://localhost:8080/tokenize");

	NSError *error = nil;
	XCTAssertNil([[self counterFor:NFKRemoteProvider.anthropic model:@"m"] tokenIdentifiersForText:@"x" error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceUnsupported);
	XCTAssertNil([NFKRemoteTokenCounter counterForProvider:NFKRemoteProvider.openAI apiKey:@"k" modelName:@"m"]);
}

// Meta counts on its Responses route, which takes the body a Responses run sends. A limit goes out as
// the request sets it.
- (void)testMetaCountsTheResponsesBodyOnItsInputTokensRoute
{
	NFKStubTokenCounter *counter = [self counterFor:NFKRemoteProvider.meta model:@"muse-spark-1.3"];
	XCTAssertEqual(counter.apiStyle, NFKRemoteTokenCounterAPIStyleResponses);
	counter.stagedBody = @"{\"object\":\"response.input_tokens\",\"input_tokens\":69}";
	NSArray *messages = @[ @{ @"role": @"system", @"content": @"Be brief." }, @{ @"role": @"user", @"content": @"Hi" } ];
	NSDictionary *schema = @{ @"type": @"object", @"properties": @{ @"word": @{ @"type": @"string" } } };
	NSDictionary *tool = @{ @"name": @"lookup", @"description": @"Looks a word up.", @"parameters": schema };
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputMessages: messages }
															   parameters:@{ NFKParameterTools: @[ tool ],
																			 NFKParameterMaxTokens: @8,
																			 NFKParameterPreviousResponseIdentifier: @"resp_1" }];
	NSError *error = nil;
	XCTAssertEqualObjects([counter tokenCountForRequest:request error:&error], @69, @"%@", error);
	XCTAssertEqualObjects(counter.lastRequest.URL.absoluteString, @"https://api.meta.ai/v1/responses/input_tokens");
	XCTAssertEqualObjects(counter.lastRequest.HTTPMethod, @"POST");
	XCTAssertEqualObjects([counter.lastRequest valueForHTTPHeaderField:@"Authorization"], @"Bearer k");
	XCTAssertEqualObjects([counter.lastRequest valueForHTTPHeaderField:@"Content-Type"], @"application/json");
	NSDictionary *expected = @{ @"model": @"muse-spark-1.3",
								@"instructions": @"Be brief.",
								@"input": @[ @{ @"role": @"user", @"content": @[ @{ @"type": @"input_text", @"text": @"Hi" } ] } ],
								@"tools": @[ @{ @"type": @"function", @"name": @"lookup", @"description": @"Looks a word up.", @"parameters": schema } ],
								@"max_output_tokens": @8,
								@"previous_response_id": @"resp_1" };
	XCTAssertEqualObjects([self bodyOf:counter.lastRequest], expected);
}

- (void)testMetaCountsAPromptAndReportsAReplyWithoutACount
{
	NFKStubTokenCounter *counter = [self counterFor:NFKRemoteProvider.meta model:@"muse-spark-1.3"];
	counter.stagedBody = @"{\"object\":\"response.input_tokens\",\"input_tokens\":14}";
	NFKInferenceRequest *prompt = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"What is the capital of France?" }];
	XCTAssertEqualObjects([counter tokenCountForRequest:prompt error:NULL], @14);
	NSDictionary *expected = @{ @"model": @"muse-spark-1.3",
								@"input": @[ @{ @"role": @"user",
												@"content": @[ @{ @"type": @"input_text", @"text": @"What is the capital of France?" } ] } ] };
	XCTAssertEqualObjects([self bodyOf:counter.lastRequest], expected);

	NSError *error = nil;
	counter.stagedBody = @"{\"object\":\"response.input_tokens\"}";
	XCTAssertNil([counter tokenCountForRequest:prompt error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceBackendFailure);

	counter.lastRequest = nil;
	XCTAssertNil([counter tokenCountForRequest:[NFKInferenceRequest requestWithInputs:@{}] error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceMissingInput);
	XCTAssertNil(counter.lastRequest, @"a request without text is not sent");

	XCTAssertNil([counter tokenIdentifiersForText:@"x" error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceUnsupported);
}

#pragma mark Classification

- (void)testMistralClassifiesAConversationOnItsChatPathAndNamesSeveralTargets
{
	NFKRemoteClassifierBackend *made = [NFKRemoteClassifierBackend backendForProvider:NFKRemoteProvider.mistral apiKey:@"k" modelName:@"ft:classifier"];
	NFKStubClassifier *classifier = [[NFKStubClassifier alloc] init];
	classifier.endpointURL = made.endpointURL;
	classifier.apiStyle = made.apiStyle;
	classifier.modelName = @"ft:classifier";
	classifier.stagedBody = @"{\"results\":[{\"sentiment\":{\"scores\":{\"positive\":0.9,\"negative\":0.1}},\"topic\":{\"scores\":{\"sports\":0.3}}}]}";
	NSArray *messages = @[ @{ @"role": @"user", @"content": @"Great game!" } ];
	NFKInferenceResult *result = [classifier runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputMessages: messages }] error:NULL];
	XCTAssertEqualObjects(classifier.lastRequest.URL.absoluteString, @"https://api.mistral.ai/v1/chat/classifications");
	XCTAssertEqualObjects([self bodyOf:classifier.lastRequest][@"input"], (@{ @"messages": messages }));
	NSArray<NFKClassification *> *classes = result.classifications;
	XCTAssertEqualObjects(classes.firstObject.label, @"sentiment/positive");
	XCTAssertEqual(classes.count, 3);
}

- (void)testVLLMClassifiesTextAndLabelsTheTopClass
{
	NFKRemoteClassifierBackend *made = [NFKRemoteClassifierBackend backendForProvider:NFKRemoteProvider.vLLM apiKey:nil modelName:@"m"];
	XCTAssertEqualObjects(made.endpointURL.absoluteString, @"http://localhost:8000/classify");
	NFKStubClassifier *classifier = [[NFKStubClassifier alloc] init];
	classifier.endpointURL = made.endpointURL;
	classifier.apiStyle = made.apiStyle;
	classifier.stagedBody = @"{\"data\":[{\"index\":0,\"label\":\"spam\",\"probs\":[0.2,0.8],\"num_classes\":2}]}";
	NFKInferenceResult *result = [classifier runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"WIN NOW" }] error:NULL];
	XCTAssertEqualObjects(result.classifications.firstObject.label, @"spam");
	XCTAssertEqual(result.classifications.firstObject.classIndex, 1);
	XCTAssertNil([NFKRemoteClassifierBackend backendForProvider:NFKRemoteProvider.openAI apiKey:@"k" modelName:@"m"]);
}

- (void)testAClassificationReplyWithoutItsListIsAFailureThatQuotesTheService
{
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" }];
	for (NFKRemoteProvider *provider in @[ NFKRemoteProvider.mistral, NFKRemoteProvider.vLLM ]) {
		NFKRemoteClassifierBackend *made = [NFKRemoteClassifierBackend backendForProvider:provider apiKey:@"k" modelName:@"m"];
		NFKStubClassifier *classifier = [[NFKStubClassifier alloc] init];
		classifier.endpointURL = made.endpointURL;
		classifier.apiStyle = made.apiStyle;
		NSError *error = nil;
		classifier.stagedBody = @"{}";
		XCTAssertNil([classifier runInferenceForRequest:request error:&error]);
		XCTAssertEqualObjects(error.localizedDescription, @"the response carries no classification", @"%@", provider.identifier);
		classifier.stagedBody = @"{\"error\":{\"message\":\"no such model\"}}";
		XCTAssertNil([classifier runInferenceForRequest:request error:&error]);
		XCTAssertEqualObjects(error.localizedDescription, @"no such model", @"%@", provider.identifier);
	}
}

- (void)testAParameterJSONCannotCarryIsMissingInputForAClassifierAndACounter
{
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" } parameters:@{ @"threshold": @(NAN) }];
	NFKStubClassifier *classifier = [[NFKStubClassifier alloc] init];
	classifier.endpointURL = [NSURL URLWithString:@"https://api.mistral.ai/v1/classifications"];
	NSError *error = nil;
	XCTAssertNil([classifier runInferenceForRequest:request error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceMissingInput);
	XCTAssertNil(classifier.lastRequest, @"nothing was sent");

	NFKInferenceRequest *sampled = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" } parameters:@{ NFKParameterTemperature: @(NAN) }];
	NFKStubTokenCounter *counter = [self counterFor:NFKRemoteProvider.anthropic model:@"claude-sonnet-4-6"];
	error = nil;
	XCTAssertNil([counter tokenCountForRequest:sampled error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceMissingInput);
	XCTAssertNil(counter.lastRequest, @"nothing was sent");
}

@end
