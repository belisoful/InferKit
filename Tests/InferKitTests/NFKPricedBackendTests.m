//
//  NFKPricedBackendTests.m
//  InferKitTests
//
//  The priced wrapper over a scripted backend: what it quotes, what it refuses before the backend sees
//  anything, and the cost it adds to a result.
//

#import <XCTest/XCTest.h>
#import <InferKit/InferKit.h>

@interface NFKMeteredModel : NSObject <NFKInferenceBackend>
@property (atomic, strong) NSMutableArray<NFKInferenceRequest *> *requests;
@property (atomic, copy) NSDictionary<NSString *, id> *outputs;
@property (atomic, strong, nullable) NSError *failure;
@property (atomic, strong, nullable) NFKInferenceJob *heldJob;
@property (atomic, assign) BOOL holds;
@property (atomic, strong, nullable) dispatch_semaphore_t submitted;
@end

@implementation NFKMeteredModel
- (instancetype)init
{
	self = [super init];
	if (self != nil) {
		_requests = [NSMutableArray array];
		_outputs = @{ NFKOutputText: @"ok", NFKOutputUsage: @{ NFKUsageInputTokens: @1000, NFKUsageOutputTokens: @100 } };
	}
	return self;
}
- (BOOL)isReady
{
	return YES;
}
- (NSString *)backendIdentifier
{
	return @"metered";
}
- (NFKInferenceResult *)runInferenceForRequest:(NFKInferenceRequest *)request error:(NSError **)error
{
	@synchronized (self) {
		[self.requests addObject:request];
	}
	if (self.failure != nil && error != NULL) {
		*error = self.failure;
	}
	return self.failure == nil ? [NFKInferenceResult resultWithOutputs:self.outputs] : nil;
}
- (NFKInferenceJob *)submitInferenceJobForRequest:(NFKInferenceRequest *)request
{
	NFKInferenceJob *job = [[NFKInferenceJob alloc] init];
	NSError *error = nil;
	NFKInferenceResult *result = [self runInferenceForRequest:request error:&error];
	if (self.holds) {
		self.heldJob = job;
	} else if (result != nil) {
		[job finishWithResult:result];
	} else {
		[job finishWithError:error];
	}
	if (self.submitted != nil) {
		dispatch_semaphore_signal(self.submitted);
	}
	return job;
}
@end

/*! A model that counts its own input and states its own output limit, as NFKAnthropicBackend does. */
@interface NFKCountingModel : NFKMeteredModel
@property (atomic, strong, nullable) NSNumber *inputCount;
@property (atomic, strong, nullable) NSNumber *outputLimit;
@end

@implementation NFKCountingModel
- (NSNumber *)tokenCountForRequest:(NFKInferenceRequest *)request error:(NSError **)error
{
	if (self.inputCount == nil && error != NULL) {
		*error = [NSError errorWithDomain:NFKInferenceErrorDomain code:kNFKError_RemoteUnreachable
								 userInfo:@{ NSLocalizedDescriptionKey: @"the count failed" }];
	}
	return self.inputCount;
}
- (NSNumber *)maximumOutputTokenCountForRequest:(NFKInferenceRequest *)request
{
	return self.outputLimit;
}
@end

@interface NFKPricedBackendTests : XCTestCase
@property (nonatomic, strong) NFKMeteredModel *model;
@end

@implementation NFKPricedBackendTests

- (void)setUp
{
	[super setUp];
	self.model = [[NFKMeteredModel alloc] init];
}

- (NSDecimalNumber *)decimal:(NSString *)text
{
	return [NSDecimalNumber decimalNumberWithString:text locale:[NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"]];
}

/*! A dollar for a million input tokens and five for output, so 1,000 and 100 tokens cost 0.0015. */
- (NFKModelPrice *)price
{
	return [NFKModelPrice priceWithInputPrice:[self decimal:@"1"] outputPrice:[self decimal:@"5"]];
}

- (NFKPricedBackend *)pricedWithLimit:(nullable NSString *)limit
{
	NFKPricedBackend *priced = [[NFKPricedBackend alloc] initWithBackend:self.model price:[self price]];
	priced.maximumCost = limit != nil ? [self decimal:limit] : nil;
	return priced;
}

- (NFKInferenceRequest *)requestWithParameters:(NSDictionary *)parameters
{
	return [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" } parameters:parameters];
}

- (NFKCountingModel *)countingModelWithInput:(nullable NSNumber *)input output:(nullable NSNumber *)output
{
	NFKCountingModel *model = [[NFKCountingModel alloc] init];
	model.inputCount = input;
	model.outputLimit = output;
	self.model = model;
	return model;
}

- (NFKInferenceJob *)finishedJobOf:(NFKPricedBackend *)priced request:(NFKInferenceRequest *)request
{
	NFKInferenceJob *job = [priced submitInferenceJobForRequest:request];
	XCTestExpectation *done = [self expectationWithDescription:@"job"];
	job.completionHandler = ^(NFKInferenceJob *finished) {
		[done fulfill];
	};
	[self waitForExpectations:@[ done ] timeout:10];
	return job;
}

#pragma mark Report

- (void)testAResultGainsAnEstimateAndKeepsTheProvidersOwnCost
{
	NFKPricedBackend *priced = [self pricedWithLimit:nil];
	NSDictionary *cost = [[priced runInferenceForRequest:[self requestWithParameters:@{}] error:NULL] outputForKey:NFKOutputCost];
	XCTAssertEqualObjects(cost[NFKCostAmount], [self decimal:@"0.0015"]);
	XCTAssertEqualObjects(cost[NFKCostBasis], NFKCostBasisEstimated);
	XCTAssertEqualObjects([[self finishedJobOf:priced request:[self requestWithParameters:@{}]].result outputForKey:NFKOutputCost], cost);

	NSDictionary *charged = @{ NFKCostAmount: [self decimal:@"0.0009"], NFKCostCurrency: @"USD", NFKCostBasis: NFKCostBasisCharged };
	self.model.outputs = @{ NFKOutputText: @"ok", NFKOutputUsage: @{ NFKUsageInputTokens: @1000 }, NFKOutputCost: charged };
	XCTAssertEqualObjects([[priced runInferenceForRequest:[self requestWithParameters:@{}] error:NULL] outputForKey:NFKOutputCost], charged);
}

- (void)testAnEstimateBesideWorkTheProviderBillsSeparatelyIsPartial
{
	NSArray *tools = @[ @{ @"type": @"web_search_20250305", @"name": @"web_search" } ];
	NFKInferenceResult *result = [[self pricedWithLimit:nil] runInferenceForRequest:[self requestWithParameters:@{ NFKParameterTools: tools }] error:NULL];
	XCTAssertEqualObjects([result outputForKey:NFKOutputCost][NFKCostIsPartial], @YES);
}

- (void)testAResultWithoutCountsOrAPriceHasNoCost
{
	self.model.outputs = @{ NFKOutputText: @"ok" };
	XCTAssertNil([[[self pricedWithLimit:nil] runInferenceForRequest:[self requestWithParameters:@{}] error:NULL] outputForKey:NFKOutputCost]);
	self.model.outputs = @{ NFKOutputText: @"ok", NFKOutputUsage: @{ NFKUsageInputTokens: @1000, NFKUsageOutputTokens: @100 } };
	NFKPricedBackend *unpriced = [[NFKPricedBackend alloc] initWithBackend:self.model price:nil];
	XCTAssertNil([[unpriced runInferenceForRequest:[self requestWithParameters:@{}] error:NULL] outputForKey:NFKOutputCost]);
}

#pragma mark Quote

- (void)testAQuoteChargesTheDearestInputPriceAndTheLongestReply
{
	[self countingModelWithInput:@1000 output:@2000];
	NFKPricedBackend *priced = [self pricedWithLimit:nil];
	NFKInferenceRequest *request = [self requestWithParameters:@{ NFKParameterMaxTokens: @10 }];
	NSDictionary *quote = [priced quoteForRequest:request error:NULL];
	XCTAssertEqualObjects(quote[NFKCostAmount], [self decimal:@"0.011"], @"the backend's 2,000 tokens, not the request's 10");
	XCTAssertEqualObjects(quote[NFKCostBasis], NFKCostBasisEstimated);

	NFKModelPrice *price = [self price];
	price.cachedInputPrice = [self decimal:@"0.1"];
	price.cacheWritePrice = [self decimal:@"1.25"];
	price.longCacheWritePrice = [self decimal:@"2"];
	priced.price = price;
	XCTAssertEqualObjects([priced quoteForRequest:request error:NULL][NFKCostAmount], [self decimal:@"0.012"]);

	price.longPromptThreshold = @999;
	price.longPromptPrice = [NFKModelPrice priceWithInputPrice:[self decimal:@"4"] outputPrice:[self decimal:@"10"]];
	priced.price = price;
	XCTAssertEqualObjects([priced quoteForRequest:request error:NULL][NFKCostAmount], [self decimal:@"0.024"]);
	XCTAssertEqual(self.model.requests.count, 0u, @"a quote runs nothing");
}

- (void)testAskingForSeveralRepliesMultipliesTheQuote
{
	[self countingModelWithInput:@0 output:@1000];
	NSDictionary *quote = [[self pricedWithLimit:nil] quoteForRequest:[self requestWithParameters:@{ @"n": @3 }] error:NULL];
	XCTAssertEqualObjects(quote[NFKCostAmount], [self decimal:@"0.015"]);
}

- (void)testWithoutACountTheInputIsNeverBelowTheBytesOfItsText
{
	NSString *emoji = [@"" stringByPaddingToLength:1000 withString:@"\U0001F600" startingAtIndex:0];
	NSUInteger bytes = [emoji lengthOfBytesUsingEncoding:NSUTF8StringEncoding];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: emoji }
															   parameters:@{ NFKParameterMaxTokens: @0x7fff }];
	NSDecimalNumber *amount = [[self pricedWithLimit:nil] quoteForRequest:request error:NULL][NFKCostAmount];
	NSDecimalNumber *floor = [NSDecimalNumber decimalNumberWithMantissa:bytes + 0x7fff * 5 exponent:-6 isNegative:NO];
	XCTAssertEqual([amount compare:floor], NSOrderedDescending);
}

- (void)testARunWhoseCostCannotBeKnownHasNoQuote
{
	NSDictionary *image = @{ @"type": @"image_url", @"image_url": @{ @"url": @"https://example.com/a.png" } };
	NSArray<NFKInferenceRequest *> *requests = @[
		[self requestWithParameters:@{}],
		[self requestWithParameters:@{ NFKParameterMaxTokens: @(-1) }],
		[self requestWithParameters:@{ NFKParameterMaxTokens: @10, @"max_completion_tokens": @90000 }],
		[self requestWithParameters:@{ NFKParameterMaxTokens: @10, @"service_tier": @"fast" }],
		[self requestWithParameters:@{ NFKParameterMaxTokens: @10, NFKParameterMCPServers: @[ @{ @"url": @"https://example.com" } ] }],
		[self requestWithParameters:@{ NFKParameterMaxTokens: @10, NFKParameterTools: @[ @{ @"type": @"web_search" } ] }],
		[self requestWithParameters:@{ NFKParameterMaxTokens: @10, NFKParameterAudioOutput: @{ @"voice": @"a" } }],
		[self requestWithParameters:@{ NFKParameterMaxTokens: @10, NFKParameterPreviousResponseIdentifier: @"resp_1" }],
		[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi", NFKInputImage: NSData.data } parameters:@{ NFKParameterMaxTokens: @10 }],
		[NFKInferenceRequest requestWithInputs:@{ NFKInputMessages: @[ @{ @"role": @"user", @"content": @[ image ] } ] }
									parameters:@{ NFKParameterMaxTokens: @10 }],
	];
	NFKPricedBackend *priced = [self pricedWithLimit:@"1000000"];
	for (NFKInferenceRequest *request in requests) {
		NSError *error = nil;
		XCTAssertNil([priced quoteForRequest:request error:&error], @"%@", request.parameters);
		XCTAssertEqual(error.code, kNFKError_InferenceUnsupported);
		XCTAssertNil([priced runInferenceForRequest:request error:&error], @"a limit refuses what it cannot check");
		XCTAssertEqual(error.code, kNFKError_InferenceCostLimitExceeded);
		XCTAssertNotNil(error.userInfo[NSUnderlyingErrorKey]);
	}
	XCTAssertEqual(self.model.requests.count, 0u);
}

- (void)testAFunctionToolAndATextPartAreQuoted
{
	NSArray *tools = @[ @{ @"name": @"look", @"description": @"Looks.", @"parameters": @{ @"type": @"object" } } ];
	NSArray *messages = @[ @{ @"role": @"user", @"content": @[ @{ @"type": @"text", @"text": @"hi" } ] } ];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputMessages: messages }
															   parameters:@{ NFKParameterMaxTokens: @10, NFKParameterTools: tools, NFKParameterTemperature: @0 }];
	XCTAssertNotNil([[self pricedWithLimit:nil] quoteForRequest:request error:NULL]);
}

- (void)testTheApplicationsOwnQuoteIsAskedFirst
{
	NFKPricedBackend *priced = [[NFKPricedBackend alloc] initWithBackend:self.model price:nil];
	priced.maximumCost = [self decimal:@"0.1"];
	__block NSString *amount = @"0.05";
	__weak NFKPricedBackendTests *weakSelf = self;
	priced.quoteHandler = ^NSDictionary *(NFKInferenceRequest *request) {
		return @{ NFKCostAmount: [weakSelf decimal:amount], NFKCostCurrency: @"USD", NFKCostBasis: NFKCostBasisListPrice };
	};
	XCTAssertNotNil([priced runInferenceForRequest:[self requestWithParameters:@{}] error:NULL]);
	amount = @"0.11";
	XCTAssertNil([priced runInferenceForRequest:[self requestWithParameters:@{}] error:NULL]);
	amount = @"no number";
	XCTAssertNil([priced runInferenceForRequest:[self requestWithParameters:@{}] error:NULL]);
	amount = @"-1";
	XCTAssertNil([priced runInferenceForRequest:[self requestWithParameters:@{}] error:NULL]);
	XCTAssertEqual(self.model.requests.count, 1u);
}

#pragma mark Limit

- (void)testARunOverTheLimitNeverReachesTheBackend
{
	[self countingModelWithInput:@1000 output:@2000];
	NFKPricedBackend *priced = [self pricedWithLimit:@"0.0109"];
	NSError *error = nil;
	XCTAssertNil([priced runInferenceForRequest:[self requestWithParameters:@{}] error:&error]);
	XCTAssertEqualObjects(error.domain, NFKInferenceErrorDomain);
	XCTAssertEqual(error.code, kNFKError_InferenceCostLimitExceeded);
	XCTAssertEqualObjects(error.userInfo[NFKErrorCostQuoteKey][NFKCostAmount], [self decimal:@"0.011"]);

	NFKInferenceJob *job = [self finishedJobOf:priced request:[self requestWithParameters:@{}]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusFailed);
	XCTAssertEqual(job.error.code, kNFKError_InferenceCostLimitExceeded);
	XCTAssertEqual(self.model.requests.count, 0u);

	priced.maximumCost = [self decimal:@"0.011"];
	XCTAssertNotNil([priced runInferenceForRequest:[self requestWithParameters:@{}] error:&error], @"the limit itself is allowed");
	XCTAssertEqual([self finishedJobOf:priced request:[self requestWithParameters:@{}]].status, NFKInferenceJobStatusSucceeded);
}

- (void)testAFailedCountRefusesALimitedRun
{
	[self countingModelWithInput:nil output:@10];
	NSError *error = nil;
	XCTAssertNil([[self pricedWithLimit:@"100"] runInferenceForRequest:[self requestWithParameters:@{}] error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceCostLimitExceeded);
	XCTAssertEqual(((NSError *)error.userInfo[NSUnderlyingErrorKey]).code, kNFKError_RemoteUnreachable);
	XCTAssertEqual(self.model.requests.count, 0u);
}

- (void)testTheDefaultOutputLimitIsSentWithTheRun
{
	NFKPricedBackend *priced = [self pricedWithLimit:@"1"];
	priced.defaultMaximumOutputTokens = @2000;
	XCTAssertNotNil([priced runInferenceForRequest:[self requestWithParameters:@{}] error:NULL]);
	XCTAssertNotNil([priced runInferenceForRequest:[self requestWithParameters:@{ NFKParameterMaxTokens: @5 }] error:NULL]);
	XCTAssertEqualObjects([self.model.requests[0] parameterForKey:NFKParameterMaxTokens], @2000, @"the quote's limit binds the run");
	XCTAssertEqualObjects([self.model.requests[1] parameterForKey:NFKParameterMaxTokens], @5);
}

- (void)testCancellingAPricedJobCancelsTheRun
{
	self.model.holds = YES;
	self.model.submitted = dispatch_semaphore_create(0);
	NFKInferenceJob *job = [[self pricedWithLimit:nil] submitInferenceJobForRequest:[self requestWithParameters:@{}]];
	XCTAssertEqual(dispatch_semaphore_wait(self.model.submitted, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)), 0);
	XCTestExpectation *cancelled = [self expectationWithDescription:@"cancelled"];
	self.model.heldJob.cancellationHandler = ^{
		[cancelled fulfill];
	};
	[job cancel];
	[self waitForExpectations:@[ cancelled ] timeout:10];
}

- (void)testAFailedRunKeepsItsOwnError
{
	self.model.failure = [NSError errorWithDomain:NFKInferenceErrorDomain code:kNFKError_InferenceRateLimited userInfo:nil];
	NSError *error = nil;
	XCTAssertNil([[self pricedWithLimit:nil] runInferenceForRequest:[self requestWithParameters:@{}] error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceRateLimited);
	XCTAssertEqual([self finishedJobOf:[self pricedWithLimit:nil] request:[self requestWithParameters:@{}]].error.code, kNFKError_InferenceRateLimited);
}

#pragma mark Shipped backends

- (void)testRunsOfSeveralTurnsStateNoLimit
{
	NFKInferenceRequest *request = [self requestWithParameters:@{ NFKParameterMaxTokens: @100 }];
	NFKToolLoop *loop = [[NFKToolLoop alloc] initWithBackend:self.model tools:@[]];
	XCTAssertNil([[[NFKPricedBackend alloc] initWithBackend:loop price:[self price]] quoteForRequest:request error:NULL]);

	NFKGeminiInteractionsBackend *gemini = [[NFKGeminiInteractionsBackend alloc] init];
	XCTAssertEqualObjects([gemini maximumOutputTokenCountForRequest:request], @100);
	gemini.agentName = @"agent";
	XCTAssertNil([gemini maximumOutputTokenCountForRequest:request]);

	NFKMistralConversationsBackend *mistral = [[NFKMistralConversationsBackend alloc] init];
	XCTAssertEqualObjects([mistral maximumOutputTokenCountForRequest:request], @100);
	mistral.agentIdentifier = @"agent";
	XCTAssertNil([mistral maximumOutputTokenCountForRequest:request]);

	NFKRemoteResponsesBackend *responses = [[NFKRemoteResponsesBackend alloc] init];
	responses.readsVideoLocally = YES;
	XCTAssertEqualObjects([responses maximumOutputTokenCountForRequest:request], @100);
	NFKInferenceRequest *video = [NFKInferenceRequest requestWithInputs:@{ NFKInputVideo: [NSURL fileURLWithPath:@"/a.mp4"] }
															 parameters:@{ NFKParameterMaxTokens: @100 }];
	XCTAssertNil([responses maximumOutputTokenCountForRequest:video]);
}

- (void)testAGrokModelStatesNoLimitSinceItsReasoningIsOutsideIt
{
	NFKInferenceRequest *request = [self requestWithParameters:@{ NFKParameterMaxTokens: @100 }];
	NFKRemoteBackend *chat = [[NFKRemoteBackend alloc] init];
	NFKRemoteResponsesBackend *responses = [[NFKRemoteResponsesBackend alloc] init];
	chat.endpointURL = responses.endpointURL = [NSURL URLWithString:@"https://openrouter.ai/api/v1/x"];
	chat.modelName = responses.modelName = @"openai/gpt-5.5";
	XCTAssertEqualObjects([chat maximumOutputTokenCountForRequest:request], @100);
	XCTAssertEqualObjects([responses maximumOutputTokenCountForRequest:request], @100);
	chat.modelName = responses.modelName = @"x-ai/grok-4.5";
	XCTAssertNil([chat maximumOutputTokenCountForRequest:request]);
	XCTAssertNil([responses maximumOutputTokenCountForRequest:request]);
	chat.modelName = @"alias";
	chat.endpointURL = [NSURL URLWithString:@"https://api.x.ai/v1/chat/completions"];
	XCTAssertNil([chat maximumOutputTokenCountForRequest:request]);
}

- (void)testABackendThatReadsNoTokenLimitHasNoQuote
{
	NFKRemoteImageBackend *image = [[NFKRemoteImageBackend alloc] init];
	NFKPricedBackend *priced = [[NFKPricedBackend alloc] initWithBackend:image price:[self price]];
	XCTAssertNil([priced quoteForRequest:[self requestWithParameters:@{ NFKParameterMaxTokens: @100 }] error:NULL]);
}

- (void)testARefusalKeepsItsCodeAcrossAServer
{
	[self countingModelWithInput:@1000 output:@2000];
	NFKInferenceServer *server = [[NFKInferenceServer alloc] init];
	server.port = 0;
	server.loopbackOnly = YES;
	[server addBackend:[self pricedWithLimit:@"0.001"] forModelName:@"m"];
	NSError *error = nil;
	XCTAssertTrue([server startWithError:&error], @"%@", error);
	NFKRemoteInferKitBackend *client = [[NFKRemoteInferKitBackend alloc] init];
	client.endpointURL = [server.localBaseURL URLByAppendingPathComponent:@"inferkit/run"];
	client.modelName = @"m";
	XCTAssertNil([client runInferenceForRequest:[self requestWithParameters:@{}] error:&error]);
	[server stop];
	XCTAssertEqualObjects(error.domain, NFKInferenceErrorDomain);
	XCTAssertEqual(error.code, kNFKError_InferenceCostLimitExceeded, @"%@", error);
	XCTAssertEqual(self.model.requests.count, 0u);
}


- (void)testClaudeStatesTheLimitItSendsWithRoomForThinking
{
	NFKAnthropicBackend *claude = [[NFKAnthropicBackend alloc] init];
	claude.modelName = @"claude-opus-5-6";
	XCTAssertEqualObjects([claude maximumOutputTokenCountForRequest:[self requestWithParameters:@{ NFKParameterMaxTokens: @100 }]], @100);
	NSDictionary *thinking = @{ NFKParameterMaxTokens: @100, NFKParameterReasoningEffort: NFKReasoningEffortDeep };
	XCTAssertGreaterThan([claude maximumOutputTokenCountForRequest:[self requestWithParameters:thinking]].integerValue, 1000);
}

@end
