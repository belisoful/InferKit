//
//  NFKRemoteModerationBackend.m
//  InferKit
//

#import <InferKit/NFKRemoteModerationBackend.h>
#import <InferKit/NFKRemoteProvider.h>
#import <InferKit/NFKRemoteTransport.h>
#import <InferKit/NFKImageCoding.h>
#import <InferKit/NFKInferenceRequest.h>
#import <InferKit/NFKInferenceResult.h>
#import <InferKit/NFKInferenceKeys.h>
#import <InferKit/NFKClassification.h>
#import <InferKit/NFKErrors.h>
#import "NFKRemoteBatchPrivate.h"
#import "NFKRemoteTransportPrivate.h"

@implementation NFKRemoteModerationBackend

@synthesize session = _session;

+ (instancetype)backendWithEndpointURL:(nullable NSURL *)endpointURL
{
	NFKRemoteModerationBackend *backend = [[self alloc] init];
	backend.endpointURL = endpointURL;
	return backend;
}

+ (nullable instancetype)backendForProvider:(NFKRemoteProvider *)provider
									 apiKey:(nullable NSString *)apiKey
								  modelName:(nullable NSString *)modelName
{
	if (![@[ @"openai", @"mistral" ] containsObject:provider.identifier]) {
		return nil;
	}
	NFKRemoteModerationBackend *backend = [self backendWithEndpointURL:[provider URLForPath:@"moderations"]];
	backend.moderatesConversations = [provider.identifier isEqualToString:@"mistral"];
	NSURLSession *pinned = NFKRemotePinnedSessionForProvider(provider);
	if (pinned != nil) {
		backend.session = pinned;
	}
	backend.apiKey = apiKey;
	backend.modelName = modelName;
	return backend;
}

- (instancetype)init
{
	self = [super init];
	if (self != nil) {
		_timeout = 30.0;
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
	return @"remote-moderation";
}

- (NSSet<NSString *> *)supportedInputKeys
{
	return [NSSet setWithArray:@[ NFKInputPrompt, NFKInputMessages, NFKInputImage ]];
}

- (NSSet<NSString *> *)supportedParameterKeys
{
	return [NSSet set];
}

- (NSSet<NSString *> *)supportedOutputKeys
{
	return [NSSet setWithArray:@[ NFKOutputClassifications, NFKOutputStructured ]];
}

- (nullable NFKInferenceResult *)runInferenceForRequest:(NFKInferenceRequest *)request
												  error:(NSError * _Nullable *)outError
{
	NSMutableURLRequest *urlRequest = [self urlRequestForRequest:request error:outError];
	if (urlRequest == nil) {
		return nil;
	}
	NSHTTPURLResponse *response = nil;
	NSError *sendError = nil;
	NSData *data = [self sendRequest:urlRequest response:&response error:&sendError];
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
	return [self resultFromReply:[object isKindOfClass:NSDictionary.class] ? object : @{} error:outError];
}

- (nullable NFKInferenceResult *)resultFromReply:(NSDictionary *)reply error:(NSError * _Nullable *)outError
{
	NSArray *results = reply[@"results"];
	NSDictionary *verdict = [results isKindOfClass:NSArray.class] && results.count > 0 ? results.firstObject : nil;
	if (![verdict isKindOfClass:NSDictionary.class]) {
		return [self failWithCode:kNFKError_InferenceBackendFailure reason:@"the response carries no moderation result" error:outError];
	}
	return [NFKInferenceResult resultWithOutputs:@{ NFKOutputClassifications: [self classificationsInVerdict:verdict],
													NFKOutputStructured: [self verdictWithFlag:verdict] }];
}

- (nullable NSMutableURLRequest *)urlRequestForRequest:(NFKInferenceRequest *)request error:(NSError * _Nullable *)outError
{
	if (self.endpointURL == nil) {
		[self failWithCode:kNFKError_InferenceNotReady reason:@"no endpoint URL is set" error:outError];
		return nil;
	}
	NSString *text = [self textForRequest:request];
	id image = [request inputForKey:NFKInputImage];
	if (text == nil && image == nil) {
		[self failWithCode:kNFKError_InferenceMissingInput reason:@"the request carries neither text nor an image" error:outError];
		return nil;
	}

	NSMutableDictionary<NSString *, id> *body = [NSMutableDictionary dictionary];
	if (self.modelName.length > 0) {
		body[@"model"] = self.modelName;
	}
	// A conversation goes whole to chat/moderations where the service has that path; text alone goes
	// as a string; with an image the input is the multimodal parts list.
	NSURL *url = self.endpointURL;
	BOOL conversation = self.moderatesConversations && request.messages.count > 0 && request.prompt.length == 0 && image == nil;
	if (conversation) {
		url = [[self.endpointURL.URLByDeletingLastPathComponent URLByAppendingPathComponent:@"chat"] URLByAppendingPathComponent:@"moderations"];
		body[@"input"] = request.messages;
	} else if (image == nil) {
		body[@"input"] = text;
	} else {
		NSString *dataURL = [NFKImageCoding dataURLForImage:image];
		if (dataURL == nil) {
			[self failWithCode:kNFKError_InferenceMissingInput
						reason:@"the image under NFKInputImage is not a CGImage, a BGRA, RGBA, or 8-bit 4:2:0 CVPixelBuffer, or a BGRA/RGBA texture" error:outError];
			return nil;
		}
		NSMutableArray *parts = [NSMutableArray array];
		if (text != nil) {
			[parts addObject:@{ @"type": @"text", @"text": text }];
		}
		[parts addObject:@{ @"type": @"image_url", @"image_url": @{ @"url": dataURL } }];
		body[@"input"] = parts;
	}
	for (NSString *key in request.parameters) {
		body[key] = request.parameters[key];
	}

	NSError *encodeError = nil;
	NSData *payload = [NSJSONSerialization dataWithJSONObject:body options:0 error:&encodeError];
	if (payload == nil) {
		if (outError != NULL) { *outError = encodeError; }
		return nil;
	}
	NSMutableURLRequest *urlRequest = [NSMutableURLRequest requestWithURL:url];
	urlRequest.HTTPMethod = @"POST";
	urlRequest.timeoutInterval = self.timeout;
	urlRequest.HTTPBody = payload;
	[urlRequest setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
	[NFKRemoteTransport authorizeRequest:urlRequest apiKey:self.apiKey style:NFKRemoteAPIStyleOpenAIChat];
	return urlRequest;
}

// Mistral's verdict carries the per-category booleans without the flag OpenAI adds, so the flag is
// derived from them: the input is flagged when any category tripped.
- (NSDictionary *)verdictWithFlag:(NSDictionary *)verdict
{
	if (verdict[@"flagged"] != nil) {
		return verdict;
	}
	NSDictionary *categories = [verdict[@"categories"] isKindOfClass:NSDictionary.class] ? verdict[@"categories"] : @{};
	BOOL tripped = NO;
	for (id value in categories.allValues) {
		if ([value isKindOfClass:NSNumber.class] && [value boolValue]) {
			tripped = YES;
			break;
		}
	}
	NSMutableDictionary *flagged = [verdict mutableCopy];
	flagged[@"flagged"] = @(tripped);
	return flagged;
}

- (nullable NSString *)textForRequest:(NFKInferenceRequest *)request
{
	NSString *prompt = request.prompt;
	if (prompt.length > 0) {
		return prompt;
	}
	NSMutableArray<NSString *> *pieces = [NSMutableArray array];
	for (NSDictionary *message in request.messages) {
		if ([message isKindOfClass:NSDictionary.class] && [message[@"content"] isKindOfClass:NSString.class]) {
			[pieces addObject:message[@"content"]];
		}
	}
	return pieces.count > 0 ? [pieces componentsJoinedByString:@"\n"] : nil;
}

// Each category's score is its confidence; the categories keep the index the service listed them
// in, and the list is ordered most confident first.
- (NSArray<NFKClassification *> *)classificationsInVerdict:(NSDictionary *)verdict
{
	NSDictionary *scores = [verdict[@"category_scores"] isKindOfClass:NSDictionary.class] ? verdict[@"category_scores"] : @{};
	NSArray<NSString *> *names = [scores.allKeys sortedArrayUsingSelector:@selector(compare:)];
	NSMutableArray<NFKClassification *> *classifications = [NSMutableArray array];
	[names enumerateObjectsUsingBlock:^(NSString *name, NSUInteger index, BOOL *stop) {
		NSNumber *score = scores[name];
		if ([score isKindOfClass:NSNumber.class]) {
			[classifications addObject:[NFKClassification classificationWithLabel:name classIndex:(NSInteger)index confidence:score.doubleValue]];
		}
	}];
	[classifications sortUsingComparator:^NSComparisonResult(NFKClassification *a, NFKClassification *b) {
		return a.confidence > b.confidence ? NSOrderedAscending : a.confidence < b.confidence ? NSOrderedDescending : NSOrderedSame;
	}];
	return classifications;
}

#pragma mark Transport

- (nullable NSData *)sendRequest:(NSURLRequest *)request
						response:(NSHTTPURLResponse * _Nullable * _Nullable)outResponse
						   error:(NSError * _Nullable *)outError
{
	return [NFKRemoteTransport sendRequest:request session:self.session response:outResponse error:outError];
}

#pragma mark Errors

- (nullable NFKInferenceResult *)failWithCode:(NFKInferenceError)code reason:(NSString *)reason error:(NSError * _Nullable *)outError
{
	if (outError != NULL) {
		*outError = [NFKRemoteTransport errorWithCode:code reason:reason];
	}
	return nil;
}

@end

#pragma mark - Batches

@implementation NFKRemoteModerationBackend (NFKRemoteBatch)

- (nullable NSString *)batchModelName
{
	return self.modelName;
}

- (nullable NSURLRequest *)batchURLRequestForRequest:(NFKInferenceRequest *)request error:(NSError * _Nullable *)outError
{
	return [self urlRequestForRequest:request error:outError];
}

- (nullable NFKInferenceResult *)batchResultForReply:(NSDictionary *)reply
											 request:(NFKInferenceRequest *)request
											   error:(NSError * _Nullable *)outError
{
	return [self resultFromReply:reply error:outError];
}

@end
