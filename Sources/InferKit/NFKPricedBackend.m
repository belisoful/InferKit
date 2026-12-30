//
//  NFKPricedBackend.m
//  InferKit
//
//  Introduced in InferKit 0.4.0.
//

#import <InferKit/NFKPricedBackend.h>
#import <InferKit/NFKModelPrice.h>
#import <InferKit/NFKModelVocabulary.h>
#import <InferKit/NFKRemoteTokenCounter.h>
#import <InferKit/NFKInferenceRequest.h>
#import <InferKit/NFKInferenceResult.h>
#import <InferKit/NFKInferenceJob.h>
#import <InferKit/NFKInferenceKeys.h>
#import <InferKit/NFKErrors.h>
#import "NFKRunCost.h"
#import "NFKJobGuard.h"

/*! What a provider's chat template and its own instructions for tools can add to the text of a request. */
static const long long NFKPricedTemplateTokenAllowance = 1024;

/*! Provider fields that change neither the tokens a run may use nor their price. n is read on its own. */
static NSSet<NSString *> *NFKPricedHarmlessFields(void)
{
	static NSSet<NSString *> *fields;
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		fields = [NSSet setWithArray:@[ @"n", @"user", @"metadata", @"logprobs", @"top_logprobs", @"stream_options",
										@"tool_choice", @"parallel_tool_calls", @"presence_penalty", @"frequency_penalty" ]];
	});
	return fields;
}

@implementation NFKPricedBackend

- (instancetype)initWithBackend:(id<NFKInferenceBackend>)backend price:(NFKModelPrice *)price
{
	self = [super init];
	if (self != nil) {
		_backend = backend;
		_price = [price copy];
	}
	return self;
}

#pragma mark Quote

- (NSDictionary<NSString *, id> *)quoteForRequest:(NFKInferenceRequest *)request error:(NSError **)error
{
	return [self quoteForBoundedRequest:[self requestWithOutputLimit:request] error:error];
}

- (nullable NSDictionary<NSString *, id> *)quoteForBoundedRequest:(NFKInferenceRequest *)request error:(NSError **)error
{
	NSDictionary *(^handler)(NFKInferenceRequest *) = self.quoteHandler;
	NSDictionary<NSString *, id> *own = handler != nil ? handler(request) : nil;
	if (own != nil) {
		return own;
	}
	if (self.price == nil) {
		return [self failWithoutQuote:@"no price is set for the model" error:error];
	}
	NSString *unpriced = [self reasonTokensDoNotPriceRequest:request];
	if (unpriced != nil) {
		return [self failWithoutQuote:unpriced error:error];
	}
	long long output = [self maximumOutputTokensForRequest:request];
	if (output <= 0) {
		return [self failWithoutQuote:@"nothing limits what the backend generates for it; a text model takes NFKParameterMaxTokens" error:error];
	}
	NSNumber *input = [self maximumInputTokensForRequest:request error:error];
	if (input == nil) {
		return nil;
	}
	NSDictionary *quote = [[self dearestPriceForInputTokens:input.longLongValue]
						   costForUsage:@{ NFKUsageInputTokens: input, NFKUsageOutputTokens: @(output) }];
	return quote != nil && quote[NFKCostIsPartial] == nil
		? quote : [self failWithoutQuote:@"the price does not cover both input and output" error:error];
}

- (nullable NSDictionary<NSString *, id> *)failWithoutQuote:(NSString *)reason error:(NSError **)error
{
	if (error != NULL) {
		*error = [NSError errorWithDomain:NFKInferenceErrorDomain code:kNFKError_InferenceUnsupported userInfo:@{
			NSLocalizedDescriptionKey: [@"The cost of this run is not known beforehand: " stringByAppendingFormat:@"%@.", reason] }];
	}
	return nil;
}

/*! Why the price does not say what the run can cost, or nil when it does. */
- (nullable NSString *)reasonTokensDoNotPriceRequest:(NFKInferenceRequest *)request
{
	for (NSString *key in request.parameters) {
		if (NFKModelValueTypeForKey(key) == nil && ![NFKPricedHarmlessFields() containsObject:key]) {
			return [NSString stringWithFormat:@"the provider's own field %@ can change it", key];
		}
	}
	return [self reasonTokensMissPartOfRequest:request];
}

/*! What the provider charges for beside the tokens it counts as text, or nil. */
- (nullable NSString *)reasonTokensMissPartOfRequest:(NFKInferenceRequest *)request
{
	NSDictionary<NSString *, id> *parameters = request.parameters;
	for (NSString *key in @[ NFKParameterMCPServers, NFKParameterSkills ]) {
		if ([parameters[key] respondsToSelector:@selector(count)] && [parameters[key] count] > 0) {
			return [NSString stringWithFormat:@"the provider works through %@ in turns of its own", key];
		}
	}
	if (parameters[NFKParameterAudioOutput] != nil) {
		return @"a spoken reply has a price of its own";
	}
	NSArray *tools = [parameters[NFKParameterTools] isKindOfClass:NSArray.class] ? parameters[NFKParameterTools] : @[];
	for (NSDictionary *tool in tools) {
		NSString *type = [tool isKindOfClass:NSDictionary.class] ? tool[@"type"] : nil;
		if (type != nil && ![type isEqual:@"function"] && ![type isEqual:@"custom"]) {
			return [NSString stringWithFormat:@"the provider runs the tool %@ itself", type];
		}
	}
	return nil;
}

- (long long)maximumOutputTokensForRequest:(NFKInferenceRequest *)request
{
	NSNumber *limit = [self.backend respondsToSelector:@selector(maximumOutputTokenCountForRequest:)]
		? [self.backend maximumOutputTokenCountForRequest:request] : [self requestedOutputLimit:request];
	if (![limit isKindOfClass:NSNumber.class] || limit.longLongValue <= 0) {
		return 0;
	}
	id replies = request.parameters[@"n"];
	return limit.longLongValue * ([replies isKindOfClass:NSNumber.class] ? MAX([replies longLongValue], 1) : 1);
}

/*! The request's own limit, or nil when the backend says it does not read one. */
- (nullable NSNumber *)requestedOutputLimit:(NFKInferenceRequest *)request
{
	if ([self.backend respondsToSelector:@selector(supportedParameterKeys)]
		&& ![self.backend.supportedParameterKeys containsObject:NFKParameterMaxTokens]) {
		return nil;
	}
	return request.parameters[NFKParameterMaxTokens];
}

- (nullable NSNumber *)maximumInputTokensForRequest:(NFKInferenceRequest *)request error:(NSError **)error
{
	if ([self.backend respondsToSelector:@selector(tokenCountForRequest:error:)]) {
		return [self.backend tokenCountForRequest:request error:error];
	}
	NFKRemoteTokenCounter *counter = self.tokenCounter;
	BOOL countsWholeBody = counter != nil && (counter.apiStyle == NFKRemoteTokenCounterAPIStyleAnthropic
											  || counter.apiStyle == NFKRemoteTokenCounterAPIStyleResponses);
	if (countsWholeBody) {
		return [counter tokenCountForRequest:request error:error];
	}
	if (request.parameters[NFKParameterPreviousResponseIdentifier] != nil) {
		[self failWithoutQuote:@"the provider keeps the earlier turns, which nothing here counts" error:error];
		return nil;
	}
	NSNumber *bytes = [self textByteCountOfRequest:request];
	if (bytes == nil) {
		[self failWithoutQuote:@"it carries more than text, which nothing here counts" error:error];
		return nil;
	}
	return @(bytes.longLongValue + NFKPricedTemplateTokenAllowance);
}

/*! The bytes of everything a request sends as text, or nil when it sends anything else. A token covers at least
	a byte, so the count is never below the tokens'. */
- (nullable NSNumber *)textByteCountOfRequest:(NFKInferenceRequest *)request
{
	NSSet<NSString *> *textKeys = [NSSet setWithArray:@[ NFKInputPrompt, NFKInputNegativePrompt, NFKInputMessages, NFKInputSuffix ]];
	if (![[NSSet setWithArray:request.inputs.allKeys] isSubsetOfSet:textKeys]) {
		return nil;
	}
	for (NSDictionary *message in request.messages ?: @[]) {
		if (![self messageIsText:message]) {
			return nil;
		}
	}
	NSDictionary *sent = @{ @"inputs": request.inputs, @"parameters": request.parameters ?: @{} };
	if (![NSJSONSerialization isValidJSONObject:sent]) {
		return nil;
	}
	return @([NSJSONSerialization dataWithJSONObject:sent options:0 error:NULL].length);
}

- (BOOL)messageIsText:(id)message
{
	id content = [message isKindOfClass:NSDictionary.class] ? message[@"content"] : nil;
	if (![content isKindOfClass:NSArray.class]) {
		return content == nil || content == NSNull.null || [content isKindOfClass:NSString.class];
	}
	for (NSDictionary *part in content) {
		NSString *type = [part isKindOfClass:NSDictionary.class] ? part[@"type"] : nil;
		if (![type isEqual:@"text"]) {
			return NO;
		}
	}
	return YES;
}

/*! The price at that length with every input token at the highest of its input prices, since a provider can write
	any of them to its cache. */
- (NFKModelPrice *)dearestPriceForInputTokens:(long long)input
{
	NFKModelPrice *price = self.price;
	if (price.longPromptPrice != nil && price.longPromptThreshold != nil && input > price.longPromptThreshold.longLongValue) {
		price = price.longPromptPrice;
	}
	NSDecimalNumber *dearest = price.inputPrice;
	for (NSDecimalNumber *other in @[ price.cacheWritePrice ?: NSDecimalNumber.zero, price.longCacheWritePrice ?: NSDecimalNumber.zero ]) {
		if (dearest != nil && [other compare:dearest] == NSOrderedDescending) {
			dearest = other;
		}
	}
	NFKModelPrice *ceiling = [[NFKModelPrice alloc] init];
	ceiling.currency = price.currency;
	ceiling.inputPrice = dearest;
	ceiling.outputPrice = price.outputPrice;
	return ceiling;
}

#pragma mark Limit

- (NFKInferenceRequest *)requestWithOutputLimit:(NFKInferenceRequest *)request
{
	NSNumber *limit = self.defaultMaximumOutputTokens;
	if (limit == nil || request.parameters[NFKParameterMaxTokens] != nil) {
		return request;
	}
	NSMutableDictionary<NSString *, id> *parameters = [request.parameters mutableCopy] ?: [NSMutableDictionary dictionary];
	parameters[NFKParameterMaxTokens] = limit;
	return [[NFKInferenceRequest alloc] initWithInputs:request.inputs parameters:parameters outputModality:request.outputModality];
}

/*! The quote's amount where it is a cost of the whole run, or nil. Not-a-number sorts below every limit, so it counts
	as none. */
- (nullable NSDecimalNumber *)wholeAmountOfQuote:(nullable NSDictionary<NSString *, id> *)quote
{
	NSDecimalNumber *amount = NFKRunCostDecimal(quote[NFKCostAmount]);
	BOOL usable = amount != nil && [amount compare:NSDecimalNumber.zero] != NSOrderedAscending;
	return usable && quote[NFKCostIsPartial] == nil ? amount : nil;
}

/*! Whether the run may start. NO sets the error. */
- (BOOL)allowsRequest:(NFKInferenceRequest *)request error:(NSError **)error
{
	NSDecimalNumber *maximum = self.maximumCost;
	if (maximum == nil) {
		return YES;
	}
	NSError *reason = nil;
	NSDictionary<NSString *, id> *quote = [self quoteForBoundedRequest:request error:&reason];
	NSDecimalNumber *amount = [self wholeAmountOfQuote:quote];
	if (amount != nil && [amount compare:maximum] != NSOrderedDescending) {
		return YES;
	}
	if (error != NULL) {
		NSMutableDictionary<NSErrorUserInfoKey, id> *userInfo = [NSMutableDictionary dictionary];
		userInfo[NFKErrorCostQuoteKey] = quote;
		userInfo[NSUnderlyingErrorKey] = reason;
		userInfo[NSLocalizedDescriptionKey] = amount == nil
			? [NSString stringWithFormat:@"The run was not started: a limit of %@ is set, and what it would cost is not known. %@",
			   maximum, reason.localizedDescription ?: @""]
			: [NSString stringWithFormat:@"The run was not started: it can cost up to %@ %@, over the limit of %@.",
			   amount, quote[NFKCostCurrency] ?: @"", maximum];
		*error = [NSError errorWithDomain:NFKInferenceErrorDomain code:kNFKError_InferenceCostLimitExceeded userInfo:userInfo];
	}
	return NO;
}

#pragma mark Report

- (NFKInferenceResult *)result:(NFKInferenceResult *)result withCostOfRequest:(NFKInferenceRequest *)request
{
	if ([result outputForKey:NFKOutputCost] != nil) {
		return result;
	}
	NSDictionary *usage = [result outputForKey:NFKOutputUsage];
	NSDictionary<NSString *, id> *cost = [usage isKindOfClass:NSDictionary.class] ? [self.price costForUsage:usage] : nil;
	if (cost != nil && [self reasonTokensMissPartOfRequest:request] != nil) {
		cost = NFKRunCostAdding(cost, nil);
	}
	return NFKResultWithCost(result, cost);
}

#pragma mark NFKInferenceBackend

- (NFKInferenceResult *)runInferenceForRequest:(NFKInferenceRequest *)request error:(NSError **)error
{
	NFKInferenceRequest *bounded = [self requestWithOutputLimit:request];
	if (![self allowsRequest:bounded error:error]) {
		return nil;
	}
	NFKInferenceResult *result = [self.backend runInferenceForRequest:bounded error:error];
	return result != nil ? [self result:result withCostOfRequest:bounded] : nil;
}

- (NFKInferenceJob *)submitInferenceJobForRequest:(NFKInferenceRequest *)request
{
	NFKInferenceJob *job = [[NFKInferenceJob alloc] init];
	NFKInferenceRequest *bounded = [self requestWithOutputLimit:request];
	NFKJobDispatchGuarded(job, ^{
		NSError *refusal = nil;
		if (![self allowsRequest:bounded error:&refusal]) {
			[job finishWithError:refusal];
			return;
		}
		if (job.status == NFKInferenceJobStatusCancelled) {
			return;
		}
		[self relayRunOfRequest:bounded toJob:job];
	});
	return job;
}

- (void)relayRunOfRequest:(NFKInferenceRequest *)request toJob:(NFKInferenceJob *)job
{
	NFKInferenceJob *inner = NFKInferenceSubmit(self.backend, request, NULL);
	job.cancellationHandler = ^{
		[inner cancel];
	};
	inner.progressHandler = ^(NFKInferenceJob *progressed) {
		[job reportProgress:progressed.progress partialResult:progressed.partialResult];
	};
	inner.completionHandler = ^(NFKInferenceJob *finished) {
		if (finished.status == NFKInferenceJobStatusSucceeded) {
			[job finishWithResult:[self result:finished.result withCostOfRequest:request]];
		} else if (finished.status == NFKInferenceJobStatusCancelled) {
			[job cancel];
		} else {
			[job finishWithError:finished.error ?: [NSError errorWithDomain:NFKInferenceErrorDomain code:kNFKError_InferenceBackendFailure
																   userInfo:@{ NSLocalizedDescriptionKey: @"The run ended without a result." }]];
		}
	};
	// A cancel that landed before the handler was installed ran no handler.
	if (job.status == NFKInferenceJobStatusCancelled) {
		[inner cancel];
	}
}

- (BOOL)isReady
{
	return self.backend.isReady;
}

- (NSString *)backendIdentifier
{
	return self.backend.backendIdentifier;
}

- (BOOL)prepareWithError:(NSError **)error
{
	return NFKInferencePrepare(self.backend, error);
}

- (NSSet<NSString *> *)supportedInputKeys
{
	return [self.backend respondsToSelector:@selector(supportedInputKeys)] ? self.backend.supportedInputKeys : [NSSet set];
}

- (NSSet<NSString *> *)supportedParameterKeys
{
	return [self.backend respondsToSelector:@selector(supportedParameterKeys)] ? self.backend.supportedParameterKeys : [NSSet set];
}

- (NSSet<NSString *> *)supportedOutputKeys
{
	NSSet *keys = [self.backend respondsToSelector:@selector(supportedOutputKeys)] ? self.backend.supportedOutputKeys : [NSSet set];
	return [keys setByAddingObject:NFKOutputCost];
}

- (NSArray<NSString *> *)supportedTasks
{
	return [self.backend respondsToSelector:@selector(supportedTasks)] ? self.backend.supportedTasks : @[];
}

- (NSDictionary<NSString *, id> *)modelInfo
{
	return [self.backend respondsToSelector:@selector(modelInfo)] ? self.backend.modelInfo : @{};
}

@end
