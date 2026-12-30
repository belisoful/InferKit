//
//  NFKRemoteModelCatalog.m
//  InferKit
//

#import <InferKit/NFKRemoteModelCatalog.h>
#import <InferKit/NFKRemoteTransport.h>
#import <InferKit/NFKErrors.h>
#import "NFKRemoteTransportPrivate.h"

/*! Anthropic's page size ceiling; its default is 20, which for its list means several round trips. */
static NSString * const NFKAnthropicPageLimit = @"1000";

@interface NFKRemoteModelCatalog ()
@property (nonatomic, copy, readwrite) NFKRemoteProvider *provider;
@end

/*! A Gemini model name without the native list's "models/" prefix. */
static NSString *NFKGeminiBareModelName(NSString *name)
{
	return [name hasPrefix:@"models/"] ? [name substringFromIndex:7] : name;
}

/*! Perplexity's decision models as its Decisions API reference names them (2026-10-23), each with
	the alias that tracks it. Its GET /v1/models lists the Agent API's models alone. */
static NSArray<NSDictionary<NSString *, id> *> *NFKPerplexityDecisionModelEntries(void)
{
	return @[ @{ @"id": @"pplx-decider-v1.2", @"object": @"model", @"owned_by": @"perplexity",
				 @"alias": @"pplx-decider-latest" },
			  @{ @"id": @"pplx-decider-flash-v1.2", @"object": @"model", @"owned_by": @"perplexity",
				 @"alias": @"pplx-decider-flash-latest" } ];
}

/*! The endpoints Black Forest Labs' API reference names (2026-12-11). Its API lists none. */
static NSArray<NSString *> *NFKBlackForestLabsModelNames(void)
{
	return @[ @"flux-3.1-image", @"flux-3-image", @"flux-3.1-video", @"flux-3-video", @"flux-2-max", @"flux-2-pro",
			  @"flux-2-flex", @"flux-2-klein-9b", @"flux-2-klein-4b", @"flux-kontext-pro", @"flux-pro-1.1-ultra",
			  @"flux-pro-1.0-fill", @"flux-tools/erase-v1", @"flux-tools/outpainting-v1", @"flux-tools/deblur-v1",
			  @"flux-tools/vto-v2", @"flux-tools/video-edit-v1", @"flux-tools/video-upscale-v1" ];
}

@implementation NFKRemoteModelCatalog

@synthesize session = _session;

+ (instancetype)catalogForProvider:(NFKRemoteProvider *)provider apiKey:(nullable NSString *)apiKey
{
	NFKRemoteModelCatalog *catalog = [[self alloc] initWithProvider:provider];
	catalog.apiKey = apiKey;
	return catalog;
}

- (instancetype)initWithProvider:(NFKRemoteProvider *)provider
{
	self = [super init];
	if (self != nil) {
		_provider = [provider copy];
		_timeout = 30.0;
		_session = NFKRemotePinnedSessionForProvider(provider);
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

#pragma mark Listing

- (nullable NSArray<NFKRemoteModel *> *)modelsWithError:(NSError * _Nullable *)outError
{
	if (self.provider.apiStyle == NFKRemoteAPIStyleBlackForestLabs) {
		return self.publishedModels;
	}
	if (self.provider.apiStyle == NFKRemoteAPIStyleElevenLabs) {
		return [self elevenLabsModelsWithError:outError];
	}
	NSMutableArray<NFKRemoteModel *> *models = [NSMutableArray array];
	NSString *afterIdentifier = nil;
	do {
		NSDictionary *page = [self pageAfter:afterIdentifier error:outError];
		if (page == nil) {
			return nil;
		}
		NSArray *entries = page[@"data"];
		if (![entries isKindOfClass:NSArray.class]) {
			if (outError != NULL) {
				*outError = [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure
													   reason:@"the model list carries no data array"];
			}
			return nil;
		}
		for (id entry in entries) {
			NFKRemoteModel *model = [NFKRemoteModel modelWithEntry:entry];
			if (model != nil) {
				[models addObject:model];
			}
		}
		afterIdentifier = [self nextPageIdentifierIn:page];
	} while (afterIdentifier != nil);
	[models addObjectsFromArray:self.publishedModels];
	return [self modelsWithGeminiLimits:models];
}

- (void)modelsWithCompletionHandler:(void (^)(NSArray<NFKRemoteModel *> * _Nullable, NSError * _Nullable))completionHandler
{
	dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
		NSError *error = nil;
		NSArray<NFKRemoteModel *> *models = [self modelsWithError:&error];
		completionHandler(models, error);
	});
}

- (nullable NFKRemoteModel *)modelWithIdentifier:(NSString *)identifier
										   error:(NSError * _Nullable *)outError
{
	if ([@[ @(NFKRemoteAPIStylePerplexityAgent), @(NFKRemoteAPIStyleBlackForestLabs), @(NFKRemoteAPIStyleElevenLabs) ]
		 containsObject:@(self.provider.apiStyle)]) {
		return [self listedModelWithIdentifier:identifier error:outError];
	}
	// A colon is legal in a path segment and is how Ollama spells a tag (llama3.2:latest), though
	// Foundation's path set would encode it.
	NSMutableCharacterSet *allowed = [NSCharacterSet.URLPathAllowedCharacterSet mutableCopy];
	[allowed addCharactersInString:@":"];
	NSString *escaped = [identifier stringByAddingPercentEncodingWithAllowedCharacters:allowed] ?: identifier;
	NSURL *url = [NSURL URLWithString:[self.provider.modelsURL.absoluteString stringByAppendingFormat:@"/%@", escaped]];
	NSMutableURLRequest *request = [NSMutableURLRequest requestWithURL:url];
	request.HTTPMethod = @"GET";
	request.timeoutInterval = self.timeout;
	[request setValue:@"application/json" forHTTPHeaderField:@"Accept"];
	[NFKRemoteTransport authorizeRequest:request apiKey:self.apiKey style:self.provider.apiStyle];

	NSDictionary *entry = [self JSONObjectForRequest:request error:outError];
	if (entry == nil) {
		return nil;
	}
	NFKRemoteModel *model = [NFKRemoteModel modelWithEntry:entry];
	if (model == nil && outError != NULL) {
		*outError = [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure
											   reason:@"the model entry carries no id"];
	}
	return model != nil ? [self modelsWithGeminiLimits:@[ model ]].firstObject : nil;
}

- (BOOL)isReachableWithError:(NSError * _Nullable *)outError
{
	NSHTTPURLResponse *response = nil;
	NSError *error = nil;
	NSMutableURLRequest *request = [[self requestForPageAfter:nil] mutableCopy];
	request.cachePolicy = NSURLRequestReloadIgnoringLocalCacheData;
	[self sendRequest:request response:&response error:&error];
	if (response != nil) {
		return YES;
	}
	if (outError != NULL) {
		*outError = error;
	}
	return NO;
}

#pragma mark Published lists

/*! The models a provider publishes in its reference and its GET /models leaves out: Perplexity's
	decision models, and Black Forest Labs' endpoints. Empty for every other provider. */
- (NSArray<NFKRemoteModel *> *)publishedModels
{
	if (self.provider.apiStyle == NFKRemoteAPIStyleBlackForestLabs) {
		NSMutableArray<NFKRemoteModel *> *models = [NSMutableArray array];
		for (NSString *name in NFKBlackForestLabsModelNames()) {
			[models addObject:[NFKRemoteModel modelWithEntry:@{ @"id": name, @"object": @"model", @"owned_by": @"bfl" }]];
		}
		return models;
	}
	if (self.provider.apiStyle != NFKRemoteAPIStylePerplexityAgent) {
		return @[];
	}
	NSMutableArray<NFKRemoteModel *> *models = [NSMutableArray array];
	for (NSDictionary *entry in NFKPerplexityDecisionModelEntries()) {
		[models addObject:[NFKRemoteModel modelWithEntry:entry]];
	}
	return models;
}

/*! The listed model with the identifier or the alias, for a provider that serves no GET /models/{id}.
	A published model answers without a request. */
- (nullable NFKRemoteModel *)listedModelWithIdentifier:(NSString *)identifier error:(NSError * _Nullable *)outError
{
	NFKRemoteModel *published = [self modelWithIdentifier:identifier among:self.publishedModels];
	if (published != nil) {
		return published;
	}
	NSArray<NFKRemoteModel *> *models = [self modelsWithError:outError];
	if (models == nil) {
		return nil;
	}
	NFKRemoteModel *listed = [self modelWithIdentifier:identifier among:models];
	if (listed == nil && outError != NULL) {
		*outError = [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure
											   reason:[NSString stringWithFormat:@"the provider lists no model named %@", identifier]];
	}
	return listed;
}

- (nullable NFKRemoteModel *)modelWithIdentifier:(NSString *)identifier among:(NSArray<NFKRemoteModel *> *)models
{
	for (NFKRemoteModel *model in models) {
		if ([model.identifier isEqualToString:identifier] || [model.raw[@"alias"] isEqual:identifier]) {
			return model;
		}
	}
	return nil;
}

#pragma mark Gemini's limits

/*! Gemini's OpenAI layer lists names alone. Its native list beside it (…/v1beta/models) publishes each
	model's inputTokenLimit and outputTokenLimit, which join the layer's entries by name, a "models/" prefix
	aside. Another provider's entries, or a native list that fails, come back as they were. */
- (NSArray<NFKRemoteModel *> *)modelsWithGeminiLimits:(NSArray<NFKRemoteModel *> *)models
{
	NSURL *nativeURL = [self geminiNativeModelsURL];
	if (nativeURL == nil || models.count == 0) {
		return models;
	}
	// One model reads its own entry; a list reads the native list's pages.
	NSDictionary<NSString *, NSDictionary *> *limits = models.count == 1
		? [self geminiLimitsOfModelNamed:NFKGeminiBareModelName(models.firstObject.identifier) atURL:nativeURL]
		: [self geminiLimitsFromURL:nativeURL];
	if (limits.count == 0) {
		return models;
	}
	NSMutableArray<NFKRemoteModel *> *joined = [NSMutableArray arrayWithCapacity:models.count];
	for (NFKRemoteModel *model in models) {
		NSDictionary *native = limits[NFKGeminiBareModelName(model.identifier)];
		if (native == nil) {
			[joined addObject:model];
			continue;
		}
		NSMutableDictionary *entry = [model.raw mutableCopy];
		for (NSString *key in @[ @"inputTokenLimit", @"outputTokenLimit" ]) {
			if (native[key] != nil) {
				entry[key] = native[key];
			}
		}
		[joined addObject:[NFKRemoteModel modelWithEntry:entry] ?: model];
	}
	return joined;
}

/*! The native list beside a Gemini OpenAI layer (…/v1beta/openai → …/v1beta/models), or nil for another
	provider. */
- (nullable NSURL *)geminiNativeModelsURL
{
	NSURL *base = self.provider.baseURL;
	if (![base.host hasSuffix:@"generativelanguage.googleapis.com"] || ![base.path hasSuffix:@"/openai"]) {
		return nil;
	}
	return [base.URLByDeletingLastPathComponent URLByAppendingPathComponent:@"models"];
}

/*! The native entry of one model, by bare name, or none where it has no limit or the read fails. */
- (NSDictionary<NSString *, NSDictionary *> *)geminiLimitsOfModelNamed:(NSString *)name atURL:(NSURL *)url
{
	NSMutableURLRequest *request = [NSMutableURLRequest requestWithURL:[url URLByAppendingPathComponent:name]];
	request.HTTPMethod = @"GET";
	request.timeoutInterval = self.timeout;
	[request setValue:@"application/json" forHTTPHeaderField:@"Accept"];
	if (self.apiKey.length > 0) {
		[request setValue:self.apiKey forHTTPHeaderField:@"x-goog-api-key"];
	}
	NSDictionary *entry = [self JSONObjectForRequest:request error:NULL];
	BOOL limited = entry[@"inputTokenLimit"] != nil || entry[@"outputTokenLimit"] != nil;
	return limited ? @{ name: entry } : @{};
}

/*! Each native entry with a limit, by bare name, across the list's pages. A page token seen before ends
	the reading, so a list that repeats one cannot hold it. */
- (NSDictionary<NSString *, NSDictionary *> *)geminiLimitsFromURL:(NSURL *)url
{
	NSMutableDictionary<NSString *, NSDictionary *> *limits = [NSMutableDictionary dictionary];
	NSMutableSet<NSString *> *seenTokens = [NSMutableSet set];
	NSString *pageToken = nil;
	do {
		NSURLComponents *components = [NSURLComponents componentsWithURL:url resolvingAgainstBaseURL:NO];
		NSMutableArray<NSURLQueryItem *> *items = [NSMutableArray arrayWithObject:[NSURLQueryItem queryItemWithName:@"pageSize" value:@"1000"]];
		if (pageToken != nil) {
			[items addObject:[NSURLQueryItem queryItemWithName:@"pageToken" value:pageToken]];
		}
		components.queryItems = items;
		NSMutableURLRequest *request = [NSMutableURLRequest requestWithURL:components.URL ?: url];
		request.HTTPMethod = @"GET";
		request.timeoutInterval = self.timeout;
		[request setValue:@"application/json" forHTTPHeaderField:@"Accept"];
		if (self.apiKey.length > 0) {
			[request setValue:self.apiKey forHTTPHeaderField:@"x-goog-api-key"];
		}
		NSDictionary *page = [self JSONObjectForRequest:request error:NULL];
		NSArray *entries = [page[@"models"] isKindOfClass:NSArray.class] ? page[@"models"] : @[];
		for (NSDictionary *entry in entries) {
			NSString *name = [entry isKindOfClass:NSDictionary.class] && [entry[@"name"] isKindOfClass:NSString.class] ? entry[@"name"] : nil;
			if (name != nil && (entry[@"inputTokenLimit"] != nil || entry[@"outputTokenLimit"] != nil)) {
				limits[NFKGeminiBareModelName(name)] = entry;
			}
		}
		pageToken = [page[@"nextPageToken"] isKindOfClass:NSString.class] && [page[@"nextPageToken"] length] > 0 ? page[@"nextPageToken"] : nil;
		if (pageToken != nil && [seenTokens containsObject:pageToken]) {
			break;
		}
		if (pageToken != nil) {
			[seenTokens addObject:pageToken];
		}
	} while (pageToken != nil);
	return limits;
}

/*! ElevenLabs' bare array, each entry under its model_id. */
- (nullable NSArray<NFKRemoteModel *> *)elevenLabsModelsWithError:(NSError * _Nullable *)outError
{
	NSHTTPURLResponse *response = nil;
	NSError *error = nil;
	NSData *data = [self sendRequest:[self requestForPageAfter:nil] response:&response error:&error];
	NSError *failure = data == nil ? error : [NFKRemoteTransport errorForResponse:response data:data];
	if (failure != nil) {
		if (outError != NULL) {
			*outError = failure;
		}
		return nil;
	}
	id entries = [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
	if (![entries isKindOfClass:NSArray.class]) {
		if (outError != NULL) {
			*outError = [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"the model list is not a JSON array"];
		}
		return nil;
	}
	NSMutableArray<NFKRemoteModel *> *models = [NSMutableArray array];
	for (NSDictionary *entry in entries) {
		if (![entry isKindOfClass:NSDictionary.class] || ![entry[@"model_id"] isKindOfClass:NSString.class]) {
			continue;
		}
		NSMutableDictionary *named = [entry mutableCopy];
		named[@"id"] = entry[@"model_id"];
		[models addObject:[NFKRemoteModel modelWithEntry:named]];
	}
	return models;
}

#pragma mark Pages

- (nullable NSDictionary *)pageAfter:(nullable NSString *)afterIdentifier error:(NSError * _Nullable *)outError
{
	return [self JSONObjectForRequest:[self requestForPageAfter:afterIdentifier] error:outError];
}

- (nullable NSDictionary *)JSONObjectForRequest:(NSURLRequest *)request error:(NSError * _Nullable *)outError
{
	NSHTTPURLResponse *response = nil;
	NSError *error = nil;
	NSData *data = [self sendRequest:request response:&response error:&error];
	if (data == nil) {
		if (outError != NULL) {
			*outError = error;
		}
		return nil;
	}
	NSError *statusError = [NFKRemoteTransport errorForResponse:response data:data];
	if (statusError != nil) {
		if (outError != NULL) {
			*outError = statusError;
		}
		return nil;
	}
	id object = [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
	if (![object isKindOfClass:NSDictionary.class]) {
		if (outError != NULL) {
			*outError = [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure
												   reason:@"the model list is not a JSON object"];
		}
		return nil;
	}
	return object;
}

- (NSURLRequest *)requestForPageAfter:(nullable NSString *)afterIdentifier
{
	NSMutableURLRequest *request = [NSMutableURLRequest requestWithURL:[self pageURLAfter:afterIdentifier]];
	request.HTTPMethod = @"GET";
	request.timeoutInterval = self.timeout;
	[request setValue:@"application/json" forHTTPHeaderField:@"Accept"];
	[NFKRemoteTransport authorizeRequest:request apiKey:self.apiKey style:self.provider.apiStyle];
	return request;
}

- (NSURL *)pageURLAfter:(nullable NSString *)afterIdentifier
{
	NSURL *base = self.provider.modelsURL;
	if (!self.paginates) {
		return base;
	}
	NSURLComponents *components = [NSURLComponents componentsWithURL:base resolvingAgainstBaseURL:NO];
	NSMutableArray<NSURLQueryItem *> *items = [NSMutableArray array];
	[items addObject:[NSURLQueryItem queryItemWithName:@"limit" value:NFKAnthropicPageLimit]];
	if (afterIdentifier != nil) {
		[items addObject:[NSURLQueryItem queryItemWithName:@"after_id" value:afterIdentifier]];
	}
	components.queryItems = items;
	return components.URL ?: base;
}

- (BOOL)paginates
{
	return self.provider.apiStyle == NFKRemoteAPIStyleAnthropicMessages;
}

// Anthropic's envelope: has_more, and last_id to pass back as after_id.
- (nullable NSString *)nextPageIdentifierIn:(NSDictionary *)page
{
	if (!self.paginates || ![page[@"has_more"] isKindOfClass:NSNumber.class] || ![page[@"has_more"] boolValue]) {
		return nil;
	}
	id last = page[@"last_id"];
	return [last isKindOfClass:NSString.class] && [last length] > 0 ? last : nil;
}

#pragma mark Transport

- (nullable NSData *)sendRequest:(NSURLRequest *)request
						response:(NSHTTPURLResponse * _Nullable * _Nullable)outResponse
						   error:(NSError * _Nullable *)outError
{
	return [NFKRemoteTransport sendRequest:request session:self.session response:outResponse error:outError];
}

@end
