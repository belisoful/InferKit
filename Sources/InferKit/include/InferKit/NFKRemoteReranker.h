//
//  NFKRemoteReranker.h
//  InferKit
//

#ifndef NFKRemoteReranker_h
#define NFKRemoteReranker_h

#import <Foundation/Foundation.h>
#import <InferKit/NFKInferenceBackend.h>

NS_ASSUME_NONNULL_BEGIN

@class NFKRemoteProvider;

/*!
	@class      NFKRemoteReranker
	@abstract   Scores documents against a query through a hosted rerank endpoint.
	@discussion A reranker reads a query and each document together and predicts one relevance
				score per document, which is what reorders an embedder's shortlist. POST /rerank, verified
				to be served by together and openrouter at release; openai and mistral serve none.
				Every call blocks; run it off the render thread. Introduced in InferKit 0.3.0.

				As a backend it reads and answers what an on-device reranking backend does: the query
				under NFKInputPrompt and the documents under NFKInputDocuments (an NSArray of NSString),
				and a dictionary under NFKOutputStructured holding NFKRerankScores and
				NFKRerankRankedIndices. No documents give an empty ranking and send nothing. The token
				count comes back under NFKOutputUsage and the cost under NFKOutputCost where the reply
				states them, and the parsed reply under NFKRemoteBackendRawKey. The backend conformance
				was introduced in InferKit 0.4.0.
*/
@interface NFKRemoteReranker : NSObject <NFKInferenceBackend>

/*! The rerank endpoint, for example https://api.together.xyz/v1/rerank. */
@property (nonatomic, copy, nullable) NSURL *endpointURL;

/*! The bearer token sent as Authorization. */
@property (nonatomic, copy, nullable) NSString *apiKey;

/*! The model name sent in the request body. Required by every service that serves this endpoint. */
@property (nonatomic, copy, nullable) NSString *modelName;

/*! The request timeout in seconds. Defaults to 60. */
@property (nonatomic, assign) NSTimeInterval timeout;

/*! The session used for the call. Defaults to the shared session. */
@property (nonatomic, strong) NSURLSession *session;

+ (instancetype)rerankerWithEndpointURL:(nullable NSURL *)endpointURL;

/*! A reranker pointed at the provider's rerank endpoint: together (dedicated endpoints),
	openrouter, llamacpp, and vllm serve one; every other preset returns nil. */
+ (nullable instancetype)rerankerForProvider:(NFKRemoteProvider *)provider
									  apiKey:(nullable NSString *)apiKey
								   modelName:(nullable NSString *)modelName;

/*! The reranker rerankerForProvider:apiKey:modelName: makes, under the name every hosted backend's factory has.
	Introduced in InferKit 0.4.0. */
+ (nullable instancetype)backendForProvider:(NFKRemoteProvider *)provider
									 apiKey:(nullable NSString *)apiKey
								  modelName:(nullable NSString *)modelName
	NS_SWIFT_NAME(backend(for:apiKey:modelName:));

/*! One relevance score per document, in the documents' order, or nil with an error. */
- (nullable NSArray<NSNumber *> *)scoresForQuery:(NSString *)query
									   documents:(NSArray<NSString *> *)documents
										   error:(NSError * _Nullable *)outError;

/*! The documents' indices from most to least relevant, or nil with an error. Equal scores keep the documents'
	order. */
- (nullable NSArray<NSNumber *> *)rankedIndicesForQuery:(NSString *)query
											  documents:(NSArray<NSString *> *)documents
												  error:(NSError * _Nullable *)outError;

/*! One document's relevance to the query, or nil with an error. */
- (nullable NSNumber *)scoreForQuery:(NSString *)query
							document:(NSString *)document
							   error:(NSError * _Nullable *)outError;

/*! The transport seam. The default delegates to NFKRemoteTransport; a test overrides it. */
- (nullable NSData *)sendRequest:(NSURLRequest *)request
						response:(NSHTTPURLResponse * _Nullable * _Nullable)outResponse
						   error:(NSError * _Nullable *)outError;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKRemoteReranker_h */
