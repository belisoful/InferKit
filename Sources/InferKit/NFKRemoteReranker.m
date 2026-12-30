//
//  NFKRemoteReranker.m
//  InferKit
//

#import <InferKit/NFKRemoteReranker.h>
#import <InferKit/NFKRemoteProvider.h>
#import <InferKit/NFKRemoteTransport.h>
#import <InferKit/NFKRemoteBackend.h>
#import <InferKit/NFKInferenceRequest.h>
#import <InferKit/NFKInferenceResult.h>
#import <InferKit/NFKInferenceKeys.h>
#import <InferKit/NFKModelVocabulary.h>
#import <InferKit/NFKErrors.h>
#import "NFKRemoteMediaSupport.h"
#import "NFKRemoteTransportPrivate.h"
#import "NFKRunCost.h"

@implementation NFKRemoteReranker

@synthesize session = _session;

+ (instancetype)rerankerWithEndpointURL:(nullable NSURL *)endpointURL
{
	NFKRemoteReranker *reranker = [[self alloc] init];
	reranker.endpointURL = endpointURL;
	return reranker;
}

+ (nullable instancetype)rerankerForProvider:(NFKRemoteProvider *)provider
									  apiKey:(nullable NSString *)apiKey
								   modelName:(nullable NSString *)modelName
{
	if (![@[ @"together", @"openrouter", @"llamacpp", @"vllm" ] containsObject:provider.identifier]) {
		return nil;
	}
	NFKRemoteReranker *reranker = [self rerankerWithEndpointURL:[provider URLForPath:@"rerank"]];
	NSURLSession *pinned = NFKRemotePinnedSessionForProvider(provider);
	if (pinned != nil) {
		reranker.session = pinned;
	}
	reranker.apiKey = apiKey;
	reranker.modelName = modelName;
	return reranker;
}

+ (nullable instancetype)backendForProvider:(NFKRemoteProvider *)provider
									 apiKey:(nullable NSString *)apiKey
								  modelName:(nullable NSString *)modelName
{
	return [self rerankerForProvider:provider apiKey:apiKey modelName:modelName];
}

- (instancetype)init
{
	self = [super init];
	if (self != nil) {
		_timeout = 60.0;
	}
	return self;
}

- (NSURLSession *)session
{
	if (_session == nil) {
		_session = [NSURLSession sharedSession];
	}
	return _session;
}

#pragma mark NFKInferenceBackend

- (BOOL)isReady
{
	return self.endpointURL != nil;
}

- (NSString *)backendIdentifier
{
	return @"remote-reranker";
}

- (NSArray<NSString *> *)supportedTasks
{
	return @[ NFKModelTaskReranking ];
}

- (NSSet<NSString *> *)supportedInputKeys
{
	return [NSSet setWithArray:@[ NFKInputPrompt, NFKInputDocuments ]];
}

- (NSSet<NSString *> *)supportedParameterKeys
{
	return [NSSet set];
}

- (NSSet<NSString *> *)supportedOutputKeys
{
	return [NSSet setWithArray:@[ NFKOutputStructured, NFKOutputUsage, NFKOutputCost, NFKRemoteBackendRawKey ]];
}

- (nullable NFKInferenceResult *)runInferenceForRequest:(NFKInferenceRequest *)request
												  error:(NSError * _Nullable *)outError
{
	NSString *query = request.prompt;
	NSArray<NSString *> *documents = [request inputForKey:NFKInputDocuments];
	if (query == nil || ![documents isKindOfClass:NSArray.class]) {
		return [self failWithCode:kNFKError_InferenceMissingInput
						   reason:@"a reranker reads a query under NFKInputPrompt and documents under NFKInputDocuments" error:outError];
	}
	for (id document in documents) {
		if (![document isKindOfClass:NSString.class]) {
			return [self failWithCode:kNFKError_InferenceUnsupported reason:@"a hosted reranker reads documents as text" error:outError];
		}
	}
	if (documents.count == 0) {
		return [NFKInferenceResult resultWithOutputs:@{ NFKOutputStructured: @{ NFKRerankScores: @[], NFKRerankRankedIndices: @[] } }];
	}
	NSDictionary *reply = [self replyForQuery:query documents:documents error:outError];
	NSArray<NSNumber *> *scores = reply != nil ? [self scoresInReply:reply count:documents.count error:outError] : nil;
	if (scores == nil) {
		return nil;
	}
	NSMutableDictionary<NSString *, id> *outputs = [NSMutableDictionary dictionary];
	outputs[NFKOutputStructured] = @{ NFKRerankScores: scores, NFKRerankRankedIndices: [self rankedIndicesOfScores:scores] };
	outputs[NFKRemoteBackendRawKey] = reply;
	NSDictionary *usage = [reply[@"usage"] isKindOfClass:NSDictionary.class] ? reply[@"usage"] : @{};
	// A reranker writes no tokens, so a service that states only a total states its input.
	NSNumber *read = [usage[@"prompt_tokens"] isKindOfClass:NSNumber.class] ? usage[@"prompt_tokens"] : usage[@"total_tokens"];
	outputs[NFKOutputUsage] = NFKRemoteUsage(read, nil, nil, nil);
	return NFKResultWithCost([NFKInferenceResult resultWithOutputs:outputs], NFKRemoteReportedCost(usage, self.endpointURL));
}

#pragma mark Scoring

- (nullable NSArray<NSNumber *> *)scoresForQuery:(NSString *)query
									   documents:(NSArray<NSString *> *)documents
										   error:(NSError * _Nullable *)outError
{
	NSDictionary *reply = [self replyForQuery:query documents:documents error:outError];
	return reply != nil ? [self scoresInReply:reply count:documents.count error:outError] : nil;
}

- (nullable NSDictionary *)replyForQuery:(NSString *)query
							   documents:(NSArray<NSString *> *)documents
								   error:(NSError * _Nullable *)outError
{
	if (self.endpointURL == nil) {
		return [self failWithCode:kNFKError_InferenceNotReady reason:@"no endpoint URL is set" error:outError];
	}
	if (documents.count == 0) {
		return [self failWithCode:kNFKError_InferenceMissingInput reason:@"no documents to rank" error:outError];
	}
	NSMutableDictionary<NSString *, id> *body = [NSMutableDictionary dictionary];
	if (self.modelName.length > 0) {
		body[@"model"] = self.modelName;
	}
	body[@"query"] = query;
	body[@"documents"] = documents;
	body[@"top_n"] = @(documents.count);
	body[@"return_documents"] = @NO;

	NSData *payload = [NFKRemoteTransport JSONDataWithObject:body error:outError];
	if (payload == nil) {
		return nil;
	}
	NSMutableURLRequest *request = [NSMutableURLRequest requestWithURL:self.endpointURL];
	request.HTTPMethod = @"POST";
	request.timeoutInterval = self.timeout;
	request.HTTPBody = payload;
	[request setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
	[NFKRemoteTransport authorizeRequest:request apiKey:self.apiKey style:NFKRemoteAPIStyleOpenAIChat];

	NSHTTPURLResponse *response = nil;
	NSError *sendError = nil;
	NSData *data = [self sendRequest:request response:&response error:&sendError];
	if (data == nil) {
		if (outError != NULL) { *outError = sendError; }
		return nil;
	}
	NSError *statusError = [NFKRemoteTransport errorForResponse:response data:data];
	if (statusError != nil) {
		if (outError != NULL) { *outError = statusError; }
		return nil;
	}
	id object = [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
	if (![object isKindOfClass:NSDictionary.class] || ![object[@"results"] isKindOfClass:NSArray.class]) {
		return [self failWithCode:kNFKError_InferenceBackendFailure reason:@"the response carries no results" error:outError];
	}
	return object;
}

// The reply lists {index, relevance_score} in relevance order; the scores are put back in the
// documents' order so the ith score belongs to the ith document.
- (nullable NSArray<NSNumber *> *)scoresInReply:(NSDictionary *)reply count:(NSUInteger)count error:(NSError * _Nullable *)outError
{
	NSArray *results = reply[@"results"];
	NSMutableArray<NSNumber *> *scores = [NSMutableArray array];
	for (NSUInteger i = 0; i < count; i++) {
		[scores addObject:@0];
	}
	NSMutableIndexSet *placed = [NSMutableIndexSet indexSet];
	for (NSDictionary *entry in results) {
		if (![entry isKindOfClass:NSDictionary.class]) {
			continue;
		}
		NSNumber *index = entry[@"index"];
		NSNumber *score = entry[@"relevance_score"] ?: entry[@"score"];
		if ([index isKindOfClass:NSNumber.class] && [score isKindOfClass:NSNumber.class]
			&& index.integerValue >= 0 && (NSUInteger)index.integerValue < count) {
			scores[(NSUInteger)index.integerValue] = score;
			[placed addIndex:(NSUInteger)index.integerValue];
		}
	}
	if (placed.count == 0) {
		return [self failWithCode:kNFKError_InferenceBackendFailure reason:@"the response scored none of the documents" error:outError];
	}
	if (placed.count < count) {
		return [self failWithCode:kNFKError_InferenceBackendFailure
						   reason:[NSString stringWithFormat:@"the response scored %lu of the %lu documents",
								   (unsigned long)placed.count, (unsigned long)count]
							error:outError];
	}
	return scores;
}

- (nullable NSArray<NSNumber *> *)rankedIndicesForQuery:(NSString *)query
											  documents:(NSArray<NSString *> *)documents
												  error:(NSError * _Nullable *)outError
{
	NSArray<NSNumber *> *scores = [self scoresForQuery:query documents:documents error:outError];
	return scores != nil ? [self rankedIndicesOfScores:scores] : nil;
}

- (NSArray<NSNumber *> *)rankedIndicesOfScores:(NSArray<NSNumber *> *)scores
{
	NSMutableArray<NSNumber *> *indices = [NSMutableArray array];
	for (NSUInteger i = 0; i < scores.count; i++) {
		[indices addObject:@(i)];
	}
	[indices sortWithOptions:NSSortStable usingComparator:^NSComparisonResult(NSNumber *a, NSNumber *b) {
		return [scores[b.unsignedIntegerValue] compare:scores[a.unsignedIntegerValue]];
	}];
	return indices;
}

- (nullable NSNumber *)scoreForQuery:(NSString *)query
							document:(NSString *)document
							   error:(NSError * _Nullable *)outError
{
	return [self scoresForQuery:query documents:@[ document ] error:outError].firstObject;
}

#pragma mark Transport

- (nullable NSData *)sendRequest:(NSURLRequest *)request
						response:(NSHTTPURLResponse * _Nullable * _Nullable)outResponse
						   error:(NSError * _Nullable *)outError
{
	return [NFKRemoteTransport sendRequest:request session:self.session response:outResponse error:outError];
}

#pragma mark Errors

- (nullable id)failWithCode:(NFKInferenceError)code reason:(NSString *)reason error:(NSError * _Nullable *)outError
{
	if (outError != NULL) {
		*outError = [NFKRemoteTransport errorWithCode:code reason:reason];
	}
	return nil;
}

@end
