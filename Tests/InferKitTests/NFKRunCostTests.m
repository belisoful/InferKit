//
//  NFKRunCostTests.m
//  InferKitTests
//
//  What a run cost, read from the replies of the services that state it through stubbed transports, added
//  up over the turns of a tool loop, and passed on by the server.
//

#import <XCTest/XCTest.h>
#import <InferKit/InferKit.h>
#import "../../Sources/InferKit/NFKRunCost.h"

@interface NFKCostStubChat : NFKRemoteBackend
@property (nonatomic, copy) NSString *body;
@property (nonatomic, copy) NSArray<NSString *> *lines;
@end

@implementation NFKCostStubChat
- (NSData *)sendRequest:(NSURLRequest *)request response:(NSHTTPURLResponse **)outResponse error:(NSError **)outError
{
	if (outResponse != NULL) {
		*outResponse = [[NSHTTPURLResponse alloc] initWithURL:request.URL statusCode:200 HTTPVersion:@"HTTP/1.1" headerFields:nil];
	}
	return [self.body dataUsingEncoding:NSUTF8StringEncoding];
}
- (void (^)(void))streamRequest:(NSURLRequest *)request
					lineHandler:(void (^)(NSString *))lineHandler
			  completionHandler:(void (^)(NSHTTPURLResponse *, NSData *, NSError *))completionHandler
{
	for (NSString *line in self.lines) {
		lineHandler(line);
	}
	completionHandler([[NSHTTPURLResponse alloc] initWithURL:request.URL statusCode:200 HTTPVersion:@"HTTP/1.1" headerFields:nil], nil, nil);
	return ^{};
}
@end

@interface NFKCostStubResponses : NFKRemoteResponsesBackend
@property (nonatomic, copy) NSString *body;
@end

@implementation NFKCostStubResponses
- (NSData *)sendRequest:(NSURLRequest *)request response:(NSHTTPURLResponse **)outResponse error:(NSError **)outError
{
	if (outResponse != NULL) {
		*outResponse = [[NSHTTPURLResponse alloc] initWithURL:request.URL statusCode:200 HTTPVersion:@"HTTP/1.1" headerFields:nil];
	}
	return [self.body dataUsingEncoding:NSUTF8StringEncoding];
}
@end

@interface NFKCostStubImage : NFKRemoteImageBackend
@property (nonatomic, copy) NSDictionary *reply;
@end

@implementation NFKCostStubImage
- (NSData *)sendRequest:(NSURLRequest *)request response:(NSHTTPURLResponse **)outResponse error:(NSError **)outError
{
	if (outResponse != NULL) {
		*outResponse = [[NSHTTPURLResponse alloc] initWithURL:request.URL statusCode:200 HTTPVersion:@"HTTP/1.1" headerFields:nil];
	}
	return [NSJSONSerialization dataWithJSONObject:self.reply options:0 error:NULL];
}
@end

@interface NFKCostStubFlux : NFKBlackForestLabsBackend
@property (nonatomic, strong) NSMutableArray<NSDictionary *> *replies;
@property (nonatomic, copy) NSData *sample;
@end

@implementation NFKCostStubFlux
- (NSDictionary *)sendJSONRequest:(NSURLRequest *)request error:(NSError **)outError
{
	NSDictionary *next = self.replies.firstObject;
	if (next != nil) {
		[self.replies removeObjectAtIndex:0];
	}
	return next;
}
- (NSData *)sendRequest:(NSURLRequest *)request response:(NSHTTPURLResponse **)outResponse error:(NSError **)outError
{
	if (outResponse != NULL) {
		*outResponse = [[NSHTTPURLResponse alloc] initWithURL:request.URL statusCode:200 HTTPVersion:@"HTTP/1.1" headerFields:nil];
	}
	return self.sample;
}
@end

/*! Answers each turn with the next staged outputs. */
@interface NFKCostScriptedModel : NSObject <NFKInferenceBackend>
@property (nonatomic, strong) NSMutableArray<NSDictionary *> *staged;
@end

@implementation NFKCostScriptedModel
- (BOOL)isReady
{
	return YES;
}
- (NSString *)backendIdentifier
{
	return @"cost-scripted";
}
- (NFKInferenceResult *)runInferenceForRequest:(NFKInferenceRequest *)request error:(NSError **)error
{
	@synchronized (self) {
		NSDictionary *outputs = self.staged.firstObject ?: @{ NFKOutputText: @"" };
		if (self.staged.count > 1) {
			[self.staged removeObjectAtIndex:0];
		}
		return [NFKInferenceResult resultWithOutputs:outputs];
	}
}
@end

@interface NFKRunCostTests : XCTestCase
@end

@implementation NFKRunCostTests

- (NSDecimalNumber *)decimal:(NSString *)text
{
	return [NSDecimalNumber decimalNumberWithString:text locale:[NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"]];
}

- (NSDictionary *)cost:(NSString *)amount basis:(NSString *)basis
{
	return @{ NFKCostAmount: [self decimal:amount], NFKCostCurrency: @"USD", NFKCostBasis: basis };
}

- (NFKInferenceRequest *)prompt
{
	return [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }];
}

- (NFKCostStubChat *)chatAt:(NSString *)host usage:(NSString *)usage
{
	NFKCostStubChat *chat = [[NFKCostStubChat alloc] init];
	chat.endpointURL = [NSURL URLWithString:[NSString stringWithFormat:@"https://%@/v1/chat/completions", host]];
	chat.modelName = @"m";
	chat.body = [NSString stringWithFormat:@"{\"choices\":[{\"message\":{\"content\":\"ok\"}}],\"usage\":%@}", usage];
	chat.lines = @[ @"data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}",
					[NSString stringWithFormat:@"data: {\"choices\":[],\"usage\":%@}", usage], @"data: [DONE]" ];
	return chat;
}

- (NSDictionary *)costOf:(id<NFKInferenceBackend>)backend
{
	NSError *error = nil;
	NFKInferenceResult *result = [backend runInferenceForRequest:[self prompt] error:&error];
	XCTAssertNotNil(result, @"%@", error);
	return [result outputForKey:NFKOutputCost];
}

#pragma mark Read from a reply

- (void)testOpenRoutersCostIsWhatItCharged
{
	NSDictionary *cost = [self costOf:[self chatAt:@"openrouter.ai" usage:@"{\"prompt_tokens\":10,\"completion_tokens\":2,\"cost\":0.95}"]];
	XCTAssertEqualObjects(cost, [self cost:@"0.95" basis:NFKCostBasisCharged]);
	XCTAssertEqualObjects([cost[NFKCostAmount] stringValue], @"0.95", @"the decimal the reply wrote");
}

- (void)testARunOnTheAccountsOwnProviderKeyAddsWhatTheProviderCharged
{
	NSString *usage = @"{\"cost\":0.001,\"is_byok\":true,\"cost_details\":{\"upstream_inference_cost\":0.02}}";
	XCTAssertEqualObjects([self costOf:[self chatAt:@"openrouter.ai" usage:usage]], [self cost:@"0.021" basis:NFKCostBasisCharged]);
	NSDictionary *feeAlone = [self costOf:[self chatAt:@"openrouter.ai" usage:@"{\"cost\":0.001,\"is_byok\":true}"]];
	XCTAssertEqualObjects(feeAlone[NFKCostAmount], [self decimal:@"0.001"]);
	XCTAssertEqualObjects(feeAlone[NFKCostIsPartial], @YES, @"the provider's own charge is not stated");
}

- (void)testAPlainCostFromAnotherServiceIsNotReadAsDollars
{
	XCTAssertNil([self costOf:[self chatAt:@"example.com" usage:@"{\"prompt_tokens\":10,\"cost\":95}"]]);
	XCTAssertNil([self costOf:[self chatAt:@"notopenrouter.ai" usage:@"{\"prompt_tokens\":10,\"cost\":95}"]]);
}

- (void)testAReplyWithoutACostLeavesTheOutputAbsent
{
	XCTAssertNil([self costOf:[self chatAt:@"openrouter.ai" usage:@"{\"prompt_tokens\":10}"]]);
	XCTAssertNil([self costOf:[self chatAt:@"openrouter.ai" usage:@"{\"prompt_tokens\":10,\"cost\":null}"]]);
	XCTAssertEqualObjects([self costOf:[self chatAt:@"openrouter.ai" usage:@"{\"cost\":0}"]][NFKCostAmount], NSDecimalNumber.zero,
						  @"a free run states zero");
}

- (void)testXAIsTicksAreDollars
{
	NSString *usage = @"{\"prompt_tokens\":10,\"cost_in_usd_ticks\":37756000}";
	XCTAssertEqualObjects([self costOf:[self chatAt:@"api.x.ai" usage:usage]], [self cost:@"0.0037756" basis:NFKCostBasisCharged]);

	NFKCostStubResponses *responses = [[NFKCostStubResponses alloc] init];
	responses.endpointURL = [NSURL URLWithString:@"https://api.x.ai/v1/responses"];
	responses.modelName = @"m";
	responses.body = [NSString stringWithFormat:@"{\"id\":\"r\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\","
					  "\"content\":[{\"type\":\"output_text\",\"text\":\"ok\"}]}],\"usage\":%@}", usage];
	XCTAssertEqualObjects([self costOf:responses], [self cost:@"0.0037756" basis:NFKCostBasisCharged]);
}

- (void)testPerplexitysTotalIsAListPrice
{
	NSString *usage = @"{\"prompt_tokens\":10,\"cost\":{\"input_tokens_cost\":0.001,\"total_cost\":0.006}}";
	XCTAssertEqualObjects([self costOf:[self chatAt:@"api.perplexity.ai" usage:usage]], [self cost:@"0.006" basis:NFKCostBasisListPrice]);
}

- (void)testAStreamedReplyReportsTheCostOfItsLastChunk
{
	NFKCostStubChat *chat = [self chatAt:@"openrouter.ai" usage:@"{\"prompt_tokens\":10,\"cost\":0.0125}"];
	NFKInferenceJob *job = [chat submitInferenceJobForRequest:[self prompt]];
	XCTestExpectation *done = [self expectationWithDescription:@"stream"];
	job.completionHandler = ^(NFKInferenceJob *finished) {
		[done fulfill];
	};
	[self waitForExpectations:@[ done ] timeout:10];
	XCTAssertEqualObjects([job.result outputForKey:NFKOutputCost], [self cost:@"0.0125" basis:NFKCostBasisCharged], @"%@", job.error);
}

- (NSData *)squarePNG
{
	CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
	CGContextRef context = CGBitmapContextCreate(NULL, 4, 4, 8, 16, colorSpace, kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst);
	CGColorSpaceRelease(colorSpace);
	CGImageRef square = CGBitmapContextCreateImage(context);
	CGContextRelease(context);
	NSData *data = [NFKImageCoding PNGDataForImage:(__bridge id)square];
	CGImageRelease(square);
	return data;
}

- (void)testAnImageReplyReportsItsCost
{
	NFKCostStubImage *image = [[NFKCostStubImage alloc] init];
	image.generationsURL = [NSURL URLWithString:@"https://api.x.ai/v1/images/generations"];
	image.modelName = @"m";
	image.reply = @{ @"data": @[ @{ @"b64_json": [[self squarePNG] base64EncodedStringWithOptions:0] } ],
					 @"usage": @{ @"cost_in_usd_ticks": @200000000 } };
	XCTAssertEqualObjects([self costOf:image], [self cost:@"0.02" basis:NFKCostBasisCharged]);
}

- (NFKCostStubFlux *)fluxWithSubmitCost:(nullable NSNumber *)submitCost settledCost:(nullable NSNumber *)settledCost
{
	NFKCostStubFlux *flux = [[NFKCostStubFlux alloc] init];
	NFKBlackForestLabsBackend *made = [NFKBlackForestLabsBackend backendForProvider:NFKRemoteProvider.blackForestLabs apiKey:@"k" modelName:@"flux-3.1-image"];
	flux.submitURL = made.submitURL;
	flux.apiKey = made.apiKey;
	flux.modelName = made.modelName;
	flux.pollInterval = 0;
	flux.sample = [self squarePNG];
	NSMutableDictionary *submitted = [@{ @"id": @"j", @"polling_url": @"https://api.us1.bfl.ai/v1/get_result?id=j" } mutableCopy];
	submitted[@"cost"] = submitCost;
	NSMutableDictionary *finished = [@{ @"id": @"j", @"status": @"Ready",
										@"result": @{ @"sample": @"https://delivery-us1.bfl.ai/j.png" } } mutableCopy];
	finished[@"cost"] = settledCost;
	flux.replies = [@[ submitted, finished ] mutableCopy];
	return flux;
}

- (void)testACreditOfBlackForestLabsIsACentAndTheSettledCostWins
{
	XCTAssertEqualObjects([self costOf:[self fluxWithSubmitCost:@4.5 settledCost:nil]], [self cost:@"0.045" basis:NFKCostBasisCharged]);
	XCTAssertEqualObjects([self costOf:[self fluxWithSubmitCost:@80 settledCost:@20]], [self cost:@"0.2" basis:NFKCostBasisCharged]);
	XCTAssertNil([self costOf:[self fluxWithSubmitCost:nil settledCost:nil]]);
}

- (void)testTokensWrittenToTheCacheAreCounted
{
	NFKCostStubChat *chat = [self chatAt:@"openrouter.ai" usage:@"{\"prompt_tokens\":10,\"prompt_tokens_details\":{\"cache_write_tokens\":7}}"];
	NSDictionary *usage = [[chat runInferenceForRequest:[self prompt] error:NULL] outputForKey:NFKOutputUsage];
	XCTAssertEqualObjects(usage, (@{ NFKUsageInputTokens: @10, NFKUsageCacheWriteTokens: @7 }));

	NFKCostStubResponses *responses = [[NFKCostStubResponses alloc] init];
	responses.endpointURL = [NSURL URLWithString:@"https://api.openai.com/v1/responses"];
	responses.modelName = @"m";
	responses.body = @"{\"id\":\"r\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\","
		"\"content\":[{\"type\":\"output_text\",\"text\":\"ok\"}]}],\"usage\":{\"input_tokens\":12000,\"input_tokens_details\":"
		"{\"cached_tokens\":4000,\"cache_write_tokens\":7000,\"cache_write_tokens_details\":{\"ttl_30m_tokens\":3000,\"ttl_12h_tokens\":4000}}}}";
	usage = [[responses runInferenceForRequest:[self prompt] error:NULL] outputForKey:NFKOutputUsage];
	XCTAssertEqualObjects(usage, (@{ NFKUsageInputTokens: @12000, NFKUsageCachedTokens: @4000, NFKUsageCacheWriteTokens: @7000,
									 NFKUsageLongCacheWriteTokens: @4000 }));
}

#pragma mark Arithmetic

- (void)testAnImpossibleNumberIsNoCostAndEndsNoRun
{
	for (id value in @[ @(NAN), @(INFINITY), @(-1), @(1e300), @"0.5", NSNull.null, NSDecimalNumber.notANumber ]) {
		XCTAssertNil(NFKRunCostInDollars(value, 0, NFKCostBasisCharged), @"%@", value);
	}
	XCTAssertNoThrow(NFKRunCostInDollars([self decimal:@"1e-127"], -10, NFKCostBasisCharged));
	XCTAssertNoThrow(NFKRunCostNumberSum([self decimal:@"9e127"], [self decimal:@"9e127"]));
}

- (void)testTurnsAddUpWithoutLosingAFraction
{
	XCTAssertEqualObjects(NFKRunCostNumberSum(@0.1, @0.2), [self decimal:@"0.3"]);
	NSNumber *whole = NFKRunCostNumberSum(@(9007199254740993), @1);
	XCTAssertEqual(whole.longLongValue, 9007199254740994, @"token counts keep every digit");
}

- (void)testASumTakesTheLessCertainBasisAndSaysWhenItIsIncomplete
{
	NSDictionary *charged = [self cost:@"0.1" basis:NFKCostBasisCharged];
	XCTAssertEqualObjects(NFKRunCostAdding(charged, charged), [self cost:@"0.2" basis:NFKCostBasisCharged]);
	XCTAssertEqualObjects(NFKRunCostAdding(charged, [self cost:@"0.2" basis:NFKCostBasisListPrice]), [self cost:@"0.3" basis:NFKCostBasisListPrice]);
	XCTAssertEqualObjects(NFKRunCostAdding([self cost:@"0.2" basis:NFKCostBasisEstimated], charged), [self cost:@"0.3" basis:NFKCostBasisEstimated]);

	NSDictionary *euros = @{ NFKCostAmount: @1, NFKCostCurrency: @"EUR", NFKCostBasis: NFKCostBasisCharged };
	for (NSDictionary *unadded in @[ euros, @{} ]) {
		NSDictionary *sum = NFKRunCostAdding(charged, unadded);
		XCTAssertEqualObjects(sum[NFKCostAmount], charged[NFKCostAmount]);
		XCTAssertEqualObjects(sum[NFKCostIsPartial], @YES);
	}
	NSDictionary *partial = NFKRunCostAdding(charged, nil);
	XCTAssertEqualObjects(NFKRunCostAdding(charged, partial)[NFKCostIsPartial], @YES, @"a partial part makes a partial sum");
}

#pragma mark Tool loop

- (NSDictionary *)costOfLoopOverTurns:(NSArray<NSDictionary *> *)costs
{
	NFKCostScriptedModel *model = [[NFKCostScriptedModel alloc] init];
	model.staged = [NSMutableArray array];
	[costs enumerateObjectsUsingBlock:^(NSDictionary *cost, NSUInteger index, BOOL *stop) {
		NSMutableDictionary *outputs = [NSMutableDictionary dictionary];
		if (index + 1 < costs.count) {
			outputs[NFKOutputToolCalls] = @[ @{ @"id": [NSString stringWithFormat:@"c%lu", (unsigned long)index], @"name": @"look", @"arguments": @{} } ];
		} else {
			outputs[NFKOutputText] = @"done";
		}
		outputs[NFKOutputCost] = cost.count > 0 ? cost : nil;
		[model.staged addObject:outputs];
	}];
	NFKInferenceTool *look = [NFKInferenceTool toolWithName:@"look" description:@"Looks." parameters:@{ @"type": @"object" }
													handler:^NFKToolResult *(NSDictionary *arguments, NSError **error) {
		return [NFKToolResult resultWithText:@"seen"];
	}];
	return [self costOf:[[NFKToolLoop alloc] initWithBackend:model tools:@[ look ]]];
}

- (void)testAToolLoopReportsWhatAllItsTurnsCost
{
	NSDictionary *first = [self cost:@"0.0021" basis:NFKCostBasisCharged], *second = [self cost:@"0.0034" basis:NFKCostBasisCharged];
	XCTAssertEqualObjects(([self costOfLoopOverTurns:@[ first, second ]]), [self cost:@"0.0055" basis:NFKCostBasisCharged]);
	XCTAssertNil(([self costOfLoopOverTurns:@[ @{}, @{} ]]));
}

- (void)testAToolLoopMarksASumThatMissesATurn
{
	NSDictionary *stated = [self cost:@"0.0021" basis:NFKCostBasisCharged];
	for (NSArray *turns in @[ @[ stated, @{} ], @[ @{}, stated ] ]) {
		NSDictionary *cost = [self costOfLoopOverTurns:turns];
		XCTAssertEqualObjects(cost[NFKCostAmount], stated[NFKCostAmount]);
		XCTAssertEqualObjects(cost[NFKCostIsPartial], @YES);
	}
}

#pragma mark Numbers

- (void)testAFractionInAReplyKeepsTheDigitsTheServiceWrote
{
	for (NSString *text in @[ @"70.4", @"74.1", @"92.6", @"8206.7", @"0.0021", @"0.0000001", @"0", @"37", @"123456789012345678", @"1.23456789012345678" ]) {
		NSData *JSON = [[NSString stringWithFormat:@"{\"cost\":%@}", text] dataUsingEncoding:NSUTF8StringEncoding];
		id cost = [NSJSONSerialization JSONObjectWithData:JSON options:0 error:NULL][@"cost"];
		XCTAssertEqualObjects(NFKRunCostDecimal(cost), [self decimal:text]);
	}
	XCTAssertNil(NFKRunCostDecimal(@YES));
	XCTAssertNil(NFKRunCostDecimal(@(INFINITY)));
}

#pragma mark Served

- (void)testACostCrossesFromServerToClientAsAnExactDecimal
{
	NSDictionary *cost = [self cost:@"70.4" basis:NFKCostBasisCharged];
	NFKCostScriptedModel *model = [[NFKCostScriptedModel alloc] init];
	model.staged = [@[ @{ NFKOutputText: @"ok", NFKOutputCost: cost } ] mutableCopy];
	NFKInferenceServer *server = [[NFKInferenceServer alloc] init];
	server.port = 0;
	server.loopbackOnly = YES;
	[server addBackend:model forModelName:@"m"];
	NSError *error = nil;
	XCTAssertTrue([server startWithError:&error], @"%@", error);
	NFKRemoteInferKitBackend *client = [[NFKRemoteInferKitBackend alloc] init];
	client.endpointURL = [server.localBaseURL URLByAppendingPathComponent:@"inferkit/run"];
	client.modelName = @"m";
	NSDictionary *received = [[client runInferenceForRequest:[self prompt] error:&error] outputForKey:NFKOutputCost];
	[server stop];
	XCTAssertEqualObjects(received, cost, @"%@", error);
	XCTAssertTrue([received[NFKCostAmount] isKindOfClass:NSDecimalNumber.class]);
}


- (NSDictionary *)servedChatUsageForCost:(NSDictionary *)cost
{
	NFKCostScriptedModel *model = [[NFKCostScriptedModel alloc] init];
	model.staged = [@[ @{ NFKOutputText: @"ok", NFKOutputUsage: @{ NFKUsageInputTokens: @7, NFKUsageOutputTokens: @4 }, NFKOutputCost: cost } ] mutableCopy];
	NFKInferenceServer *server = [[NFKInferenceServer alloc] init];
	server.port = 0;
	server.loopbackOnly = YES;
	[server addBackend:model forModelName:@"m"];
	NSError *error = nil;
	XCTAssertTrue([server startWithError:&error], @"%@", error);
	NFKRemoteBackend *client = [NFKRemoteBackend backendWithEndpointURL:[server.localBaseURL URLByAppendingPathComponent:@"chat/completions"]];
	client.modelName = @"m";
	NFKInferenceResult *result = [client runInferenceForRequest:[self prompt] error:&error];
	[server stop];
	XCTAssertNotNil(result, @"%@", error);
	return [result outputForKey:NFKRemoteBackendRawKey][@"usage"];
}

- (void)testTheChatRoutePassesOnAChargeAndNothingLessCertain
{
	XCTAssertEqualObjects(NFKRunCostDecimal([self servedChatUsageForCost:[self cost:@"0.0021" basis:NFKCostBasisCharged]][@"cost"]), [self decimal:@"0.0021"]);
	XCTAssertNil([self servedChatUsageForCost:[self cost:@"0.0021" basis:NFKCostBasisListPrice]][@"cost"]);
	NSMutableDictionary *partial = [[self cost:@"0.0021" basis:NFKCostBasisCharged] mutableCopy];
	partial[NFKCostIsPartial] = @YES;
	XCTAssertNil([self servedChatUsageForCost:partial][@"cost"]);
}

@end
