//
//  NFKResponsesTurns.m
//  InferKit
//

#import "NFKResponsesTurns.h"
#import "NFKResponsesVideoReader.h"
#import "NFKRemoteTransportPrivate.h"
#import "NFKRunCost.h"
#import <InferKit/NFKInferenceKeys.h>

NSString *NFKResponsesFailureReason(NSDictionary *reply)
{
	id error = reply[@"error"];
	if ([error isKindOfClass:NSDictionary.class] && [error[@"message"] isKindOfClass:NSString.class]) {
		return error[@"message"];
	}
	return [error isKindOfClass:NSString.class] && [error length] > 0 ? error : nil;
}

/*! Two usage objects added field by field, the details objects inside them included. */
static NSDictionary *NFKResponsesAddedUsage(NSDictionary * _Nullable total, NSDictionary *usage)
{
	NSMutableDictionary *sum = [total mutableCopy] ?: [NSMutableDictionary dictionary];
	for (NSString *key in usage) {
		id value = usage[key], earlier = sum[key];
		if ([value isKindOfClass:NSNumber.class]) {
			sum[key] = [earlier isKindOfClass:NSNumber.class] ? NFKRunCostNumberSum(earlier, value) : value;
		} else if ([value isKindOfClass:NSDictionary.class]) {
			sum[key] = NFKResponsesAddedUsage([earlier isKindOfClass:NSDictionary.class] ? earlier : nil, value);
		}
	}
	return sum;
}

static NSArray<NSDictionary *> *NFKResponsesOutputItems(NSDictionary * _Nullable reply)
{
	NSArray *output = [reply[@"output"] isKindOfClass:NSArray.class] ? reply[@"output"] : @[];
	return [output filteredArrayUsingPredicate:[NSPredicate predicateWithBlock:^BOOL(id item, NSDictionary *bindings) {
		return [item isKindOfClass:NSDictionary.class];
	}]];
}

@interface NFKResponsesTurns ()
@property (nonatomic, copy, readwrite) NSDictionary<NSString *, id> *body;
@property (nonatomic, copy, readwrite, nullable) NSDictionary *reply;
@property (nonatomic, copy, readwrite, nullable) NSDictionary *usage;
@property (nonatomic, copy, readwrite) NSArray<NSDictionary *> *unsentAnswers;
@property (nonatomic, readwrite) BOOL reachedReadLimit;
@property (nonatomic, strong, nullable) NFKResponsesVideoReader *videoReader;
@property (nonatomic, assign) NSUInteger maximumReadTurns;
@property (nonatomic, assign) NSUInteger readTurns;
@property (nonatomic, copy) NSArray *firstInput;
@property (nonatomic, strong) NSMutableArray<NSDictionary *> *earlier;
@end

@implementation NFKResponsesTurns

- (instancetype)initWithBody:(NSDictionary<NSString *, id> *)body
				 videoReader:(nullable NFKResponsesVideoReader *)videoReader
			maximumReadTurns:(NSUInteger)maximumReadTurns
{
	self = [super init];
	if (self != nil) {
		_body = [body copy];
		_videoReader = videoReader;
		_maximumReadTurns = maximumReadTurns;
		_replaysHistory = [body[@"store"] isEqual:@NO];
		_firstInput = [body[@"input"] isKindOfClass:NSArray.class] ? [body[@"input"] copy] : @[];
		_earlier = [NSMutableArray array];
		_unsentAnswers = @[];
	}
	return self;
}

- (BOOL)readsVideo
{
	return self.videoReader != nil;
}

- (NSArray<NSDictionary *> *)earlierItems
{
	return [self.earlier copy];
}

- (BOOL)continueAfterReply:(NSDictionary *)reply
{
	[self closeReply];
	self.reply = reply;
	if ([reply[@"usage"] isKindOfClass:NSDictionary.class]) {
		self.usage = NFKResponsesAddedUsage(self.usage, reply[@"usage"]);
	}
	if (self.videoReader == nil || ![reply[@"status"] isEqual:@"completed"] || NFKRemoteReportsError(reply[@"error"])) {
		return NO;
	}
	NSMutableArray<NSDictionary *> *answers = [NSMutableArray array];
	for (NSDictionary *call in [NFKResponsesVideoReader unansweredCallsInItems:NFKResponsesOutputItems(reply)]) {
		@autoreleasepool {
			[answers addObject:[self.videoReader outputItemForCall:call]];
		}
	}
	self.unsentAnswers = answers;
	if (answers.count == 0 || self.awaitsApp) {
		return NO;
	}
	if (self.readTurns >= self.maximumReadTurns) {
		self.reachedReadLimit = YES;
		return NO;
	}
	self.readTurns += 1;
	[self closeReply];
	self.body = [self bodySending:answers after:reply];
	return YES;
}

// The latest reply joins the earlier items once another response follows it.
- (void)closeReply
{
	[self.earlier addObjectsFromArray:NFKResponsesOutputItems(self.reply)];
	[self.earlier addObjectsFromArray:self.unsentAnswers];
	self.reply = nil;
	self.unsentAnswers = @[];
}

- (NSDictionary<NSString *, id> *)bodySending:(NSArray<NSDictionary *> *)answers after:(NSDictionary *)reply
{
	NSMutableDictionary<NSString *, id> *body = [self.body mutableCopy];
	if (self.replaysHistory) {
		body[@"input"] = [self.firstInput arrayByAddingObjectsFromArray:self.earlier];
		return body;
	}
	body[@"input"] = answers;
	// A conversation the service keeps already holds the reply, and the service takes one of the two.
	if (body[@"conversation"] == nil) {
		body[@"previous_response_id"] = reply[@"id"];
	}
	return body;
}

- (BOOL)awaitsApp
{
	NSArray<NSString *> *appTools = @[ @"function_call", @"custom_tool_call", @"computer_call", @"local_shell_call", @"shell_call",
									   @"apply_patch_call", @"mcp_approval_request" ];
	NSArray<NSDictionary *> *items = NFKResponsesOutputItems(self.reply);
	NSMutableSet *answered = [NSMutableSet set];
	for (NSDictionary *item in items) {
		if ([item[@"type"] isKindOfClass:NSString.class] && [item[@"type"] hasSuffix:@"_output"] && item[@"call_id"] != nil) {
			[answered addObject:item[@"call_id"]];
		}
	}
	for (NSDictionary *item in items) {
		if ([appTools containsObject:item[@"type"] ?: @""] && ![answered containsObject:item[@"call_id"] ?: @""]) {
			return YES;
		}
	}
	return NO;
}

- (void)recordInputItems:(NSArray<NSDictionary *> *)items
{
	[self closeReply];
	[self.earlier addObjectsFromArray:items];
}

@end

#pragma mark - Stream

@interface NFKResponsesStream ()
@property (nonatomic, strong) NSMutableString *text;
@property (nonatomic, strong) NSMutableString *reasoning;
@property (nonatomic, copy, readwrite, nullable) NSDictionary *reply;
@property (nonatomic, copy, readwrite, nullable) NSString *failure;
@end

@implementation NFKResponsesStream

- (instancetype)init
{
	self = [super init];
	if (self != nil) {
		_text = [NSMutableString string];
		_reasoning = [NSMutableString string];
	}
	return self;
}

- (BOOL)takeEvent:(NSDictionary *)event
{
	NSString *type = [event[@"type"] isKindOfClass:NSString.class] ? event[@"type"] : @"";
	NSString *delta = [event[@"delta"] isKindOfClass:NSString.class] ? event[@"delta"] : nil;
	NSDictionary *response = [event[@"response"] isKindOfClass:NSDictionary.class] ? event[@"response"] : nil;
	// Read before the type: a service reports an error under any event type.
	if (NFKRemoteReportsError(event[@"error"]) || [type isEqualToString:@"response.failed"] || [type isEqualToString:@"error"]) {
		NSString *message = [event[@"message"] isKindOfClass:NSString.class] ? event[@"message"] : nil;
		self.failure = NFKResponsesFailureReason(event) ?: NFKResponsesFailureReason(response ?: @{}) ?: message ?: @"the stream reported an error";
		return NO;
	}
	if ([type isEqualToString:@"response.output_text.delta"] && delta != nil) {
		[self.text appendString:delta];
		return YES;
	}
	if ([type hasPrefix:@"response.reasoning"] && [type hasSuffix:@".delta"] && delta != nil) {
		[self.reasoning appendString:delta];
		return YES;
	}
	if ([type isEqualToString:@"response.completed"] || [type isEqualToString:@"response.incomplete"]) {
		self.reply = response;
	}
	return NO;
}

- (NFKInferenceResult *)partialResult
{
	NSMutableDictionary<NSString *, id> *partial = [NSMutableDictionary dictionaryWithObject:[self.text copy] forKey:NFKOutputText];
	if (self.reasoning.length > 0) {
		partial[NFKOutputReasoning] = [self.reasoning copy];
	}
	return [NFKInferenceResult resultWithOutputs:partial];
}

@end
