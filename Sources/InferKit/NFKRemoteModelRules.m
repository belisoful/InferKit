//
//  NFKRemoteModelRules.m
//  InferKit
//

#import "NFKRemoteModelRules.h"
#import <InferKit/NFKInferenceJob.h>
#import <InferKit/NFKRemoteTransport.h>

/*! GPT-10 through GPT-19 have two digits here. A wider range would read gpt-35-turbo, the usual Azure name
	of GPT-3.5, as a later release. */
static NSString * const NFKOpenAIReasoningPattern = @"^(ft:)?(gpt-([5-9]|1[0-9])|o[1-9])";
static NSString * const NFKOpenAIStoplessPattern = @"^(ft:)?gpt-([6-9]|1[0-9])";

/*! The reasoning models whose default effort is none. The set is closed: GPT-5.5 and later reason by
	default, and the -pro and codex models have no effort none. */
static NSString * const NFKOpenAISamplesByDefaultPattern =
	@"^gpt-5\\.[124](-mini|-nano)?(-[0-9]{4}-[0-9]{2}-[0-9]{2})?$";

/*! The Grok models from before every model reasoned. The set is closed, so a later release needs no row. */
static NSString * const NFKGrokWithStopsPattern = @"^grok-(2|3(?!-mini)|beta|vision)|non-reasoning";

/*! The transcription models that read one language. The set is closed: gpt-transcribe, gpt-live-transcribe,
	and later models read a list. */
static NSString * const NFKOpenAIOneLanguagePattern = @"^(whisper|gpt-4o-|gpt-realtime-whisper)";

static BOOL NFKRemoteModelMatches(NSString * _Nullable model, NSString *pattern)
{
	return model != nil && [model rangeOfString:pattern options:NSRegularExpressionSearch].location != NSNotFound;
}

BOOL NFKRemoteModelIsOpenAIReasoning(NSString * _Nullable model)
{
	return NFKRemoteModelMatches(model, NFKOpenAIReasoningPattern);
}

BOOL NFKRemoteModelTakesSampling(NSString * _Nullable model, NSString * _Nullable effort)
{
	if (!NFKRemoteModelIsOpenAIReasoning(model)) {
		return YES;
	}
	return effort != nil ? [effort isEqualToString:@"none"] : NFKRemoteModelMatches(model, NFKOpenAISamplesByDefaultPattern);
}

NSArray<NSString *> *NFKRemoteSamplingFields(void)
{
	return @[ @"temperature", @"top_p", @"logprobs", @"top_logprobs" ];
}

BOOL NFKRemoteModelRefusesStopSequences(NSString * _Nullable model)
{
	if ([model hasPrefix:@"grok-"]) {
		return !NFKRemoteModelMatches(model, NFKGrokWithStopsPattern);
	}
	return [model hasPrefix:@"muse-"] || NFKRemoteModelMatches(model, NFKOpenAIStoplessPattern);
}

BOOL NFKRemoteTranscriptionReadsLanguages(NSString * _Nullable model, NSURL * _Nullable endpointURL)
{
	return model.length > 0 && NFKRemoteEndpointIsOpenAI(endpointURL) && !NFKRemoteModelMatches(model, NFKOpenAIOneLanguagePattern);
}

BOOL NFKRemoteEndpointIsOpenAI(NSURL * _Nullable endpointURL)
{
	NSString *host = endpointURL.host.lowercaseString;
	return [host isEqualToString:@"api.openai.com"] || [host hasSuffix:@".api.openai.com"];
}

BOOL NFKRemoteOutputLimitBoundsCharge(NSString * _Nullable model, NSURL * _Nullable endpointURL)
{
	NSString *host = endpointURL.host.lowercaseString;
	BOOL isXAI = [host isEqualToString:@"x.ai"] || [host hasSuffix:@".x.ai"];
	return !isXAI && ![model.lowercaseString containsString:@"grok"];
}

/*! The effort a chat body or a Responses body names, or nil for the model's default. */
static NSString * _Nullable NFKRemoteEffortOfBody(NSDictionary<NSString *, id> *body)
{
	NSDictionary *reasoning = [body[@"reasoning"] isKindOfClass:NSDictionary.class] ? body[@"reasoning"] : nil;
	id effort = body[@"reasoning_effort"] ?: reasoning[@"effort"];
	return [effort isKindOfClass:NSString.class] ? effort : nil;
}

/*! The field an error body refuses, or nil when it reports something else or names no field. An unsupported
	value counts for a sampling field, whose default every model takes. */
static NSString * _Nullable NFKRemoteRefusedField(NSError * _Nullable failure)
{
	NSString *detail = failure.userInfo[NFKRemoteErrorBodyKey];
	if ([failure.userInfo[NFKRemoteErrorStatusCodeKey] integerValue] != 400 || detail.length == 0) {
		return nil;
	}
	id reply = [NSJSONSerialization JSONObjectWithData:[detail dataUsingEncoding:NSUTF8StringEncoding] options:0 error:NULL];
	id error = [reply isKindOfClass:NSDictionary.class] ? reply[@"error"] : nil;
	NSString *field = [error isKindOfClass:NSDictionary.class] && [error[@"param"] isKindOfClass:NSString.class] ? error[@"param"] : nil;
	if (field == nil) {
		return nil;
	}
	BOOL refused = [error[@"code"] isEqual:@"unsupported_parameter"]
		|| ([error[@"code"] isEqual:@"unsupported_value"] && [NFKRemoteSamplingFields() containsObject:field]);
	return refused ? field : nil;
}

@implementation NFKRemoteFieldRefusals
{
	NSArray<NSString *> *_fields;
	NSMutableSet<NSArray<NSString *> *> *_refusals;
}

- (instancetype)initWithFields:(NSArray<NSString *> *)fields
{
	self = [super init];
	if (self != nil) {
		_fields = [fields copy];
		_refusals = [NSMutableSet set];
	}
	return self;
}

- (NSArray<NSString *> *)keyForField:(NSString *)field
							   model:(nullable id)model
							  effort:(nullable NSString *)effort
						 endpointURL:(nullable NSURL *)endpointURL
{
	NSString *name = [model isKindOfClass:NSString.class] ? model : @"";
	NSString *level = [NFKRemoteSamplingFields() containsObject:field] ? effort ?: @"" : @"";
	return @[ endpointURL.absoluteString ?: @"", name, field, level ];
}

- (BOOL)holdsKey:(NSArray<NSString *> *)key
{
	@synchronized (self) {
		return [_refusals containsObject:key];
	}
}

- (BOOL)recordFailure:(nullable NSError *)failure ofRequest:(NSURLRequest *)urlRequest
{
	NSString *field = NFKRemoteRefusedField(failure);
	if (field == nil || ![_fields containsObject:field] || urlRequest.HTTPBody == nil) {
		return NO;
	}
	NSDictionary *body = [NSJSONSerialization JSONObjectWithData:urlRequest.HTTPBody options:0 error:NULL];
	if (![body isKindOfClass:NSDictionary.class] || body[field] == nil) {
		return NO;
	}
	@synchronized (self) {
		[_refusals addObject:[self keyForField:field model:body[@"model"] effort:NFKRemoteEffortOfBody(body) endpointURL:urlRequest.URL]];
	}
	return YES;
}

- (void)removeRefusedFieldsFrom:(NSMutableDictionary<NSString *, id> *)body endpointURL:(nullable NSURL *)endpointURL
{
	NSString *effort = NFKRemoteEffortOfBody(body);
	for (NSString *field in _fields) {
		if (body[field] == nil || ![self holdsKey:[self keyForField:field model:body[@"model"] effort:effort endpointURL:endpointURL]]) {
			continue;
		}
		if ([field isEqualToString:@"max_tokens"] && body[@"max_completion_tokens"] == nil) {
			body[@"max_completion_tokens"] = body[field];
		}
		if ([field isEqualToString:@"logprobs"]) {
			// The count of alternatives means nothing without the log probabilities.
			[body removeObjectForKey:@"top_logprobs"];
		}
		[body removeObjectForKey:field];
	}
}

- (BOOL)refusesStopSequencesForModel:(nullable NSString *)model endpointURL:(nullable NSURL *)endpointURL
{
	return [self holdsKey:[self keyForField:@"stop" model:model effort:nil endpointURL:endpointURL]];
}

@end

@implementation NFKRemoteStreamAttempts
{
	NSUInteger _latest;
}

- (NSUInteger)beginAttempt
{
	@synchronized (self) {
		return ++_latest;
	}
}

- (void)setCancellation:(void (^)(void))cancel ofAttempt:(NSUInteger)attempt forJob:(NFKInferenceJob *)job
{
	@synchronized (self) {
		if (attempt != _latest) {
			return;
		}
		job.cancellationHandler = cancel;
	}
	if (job.status == NFKInferenceJobStatusCancelled) {
		cancel();
	}
}

@end
