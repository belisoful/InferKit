//
//  NFKRemoteEmbeddingBackend.h
//  InferKit
//

#ifndef NFKRemoteEmbeddingBackend_h
#define NFKRemoteEmbeddingBackend_h

#import <Foundation/Foundation.h>
#import <InferKit/NFKInferenceBackend.h>

NS_ASSUME_NONNULL_BEGIN

@class NFKRemoteProvider;

/*!
	@enum       NFKRemoteEmbeddingAPIStyle
	@abstract   The wire shape of a hosted embeddings service.
	@constant   NFKRemoteEmbeddingAPIStyleOpenAI POST /embeddings with input as text, a list of
				texts, or (OpenRouter) a list of {content: [parts]} for images and audio.
	@constant   NFKRemoteEmbeddingAPIStyleGeminiNative Gemini's models/{model}:embedContent and
				:batchEmbedContents, whose content parts take text, images, audio, video, and a
				PDF, answered with embedding.values.
	Introduced in InferKit 0.4.0.
*/
typedef NS_ENUM(NSInteger, NFKRemoteEmbeddingAPIStyle) {
	NFKRemoteEmbeddingAPIStyleOpenAI = 0,
	NFKRemoteEmbeddingAPIStyleGeminiNative,
};

/*!
	@class      NFKRemoteEmbeddingBackend
	@abstract   An inference backend that calls an OpenAI-compatible embeddings endpoint.
	@discussion POST /embeddings, which most hosted providers and every local runner serve. The
				request reads NFKInputPrompt, or joins the content of NFKInputMessages, and returns
				the vector under NFKOutputEmbedding (NSArray<NSNumber *>) with the parsed body under
				NFKRemoteBackendRawKey. Request parameters fold into the body, so a caller sets
				dimensions or encoding_format by name. embeddingsForTexts:error: embeds a batch in
				one call, which is how a corpus is indexed.

				A vector the service writes as base64 is decoded by the request's encoding_format:
				OpenAI's base64 → float32 values; Perplexity's base64_int8, its default → the signed
				int8 values, which Perplexity compares by cosine; base64_binary → one 0 or 1 per
				dimension, least significant bit first, which it compares by Hamming distance.
				Perplexity's contextualized models (pplx-embed-context-v1-*) embed each chunk with its
				document's context through POST /contextualizedembeddings beside the endpoint:
				contextualizedEmbeddingsForDocuments:error: sends the documents, and a request to one
				of those models sends its text as a document of one chunk.

				An image (NFKInputImage, NFKInputImages) or audio (NFKInputAudio, NFKInputAudios)
				beside the text is embedded with it where the service reads media: OpenRouter's content
				parts, and Gemini's native style, which also reads NFKInputVideo and a PDF under
				NFKInputDocument. On the Gemini style, dimensions becomes outputDimensionality and
				task_type taskType. Media the style cannot carry fails with
				kNFKError_InferenceUnsupported.

				This is the remote counterpart of the on-device text embedders in InferKitMLX; both
				answer with the same output key, so a consumer's search or clustering code does not
				change with the engine. runInferenceForRequest: blocks; run it off the render
				thread. Introduced in InferKit 0.3.0.
*/
@interface NFKRemoteEmbeddingBackend : NSObject <NFKInferenceBackend>

/*! The embeddings endpoint, for example http://localhost:11434/v1/embeddings. */
@property (nonatomic, copy, nullable) NSURL *endpointURL;

/*! The wire shape the backend speaks. Defaults to NFKRemoteEmbeddingAPIStyleOpenAI; for
	NFKRemoteEmbeddingAPIStyleGeminiNative the endpoint is the models collection
	(…/v1beta/models) and the model names the path. Introduced in InferKit 0.4.0. */
@property (nonatomic, assign) NFKRemoteEmbeddingAPIStyle apiStyle;

/*! The bearer token sent as Authorization, when the endpoint needs one. */
@property (nonatomic, copy, nullable) NSString *apiKey;

/*! The model name sent in the request body. */
@property (nonatomic, copy, nullable) NSString *modelName;

/*! The request timeout in seconds. Defaults to 60. */
@property (nonatomic, assign) NSTimeInterval timeout;

/*! The session used for the call. Defaults to the shared session. */
@property (nonatomic, strong) NSURLSession *session;

+ (instancetype)backendWithEndpointURL:(nullable NSURL *)endpointURL;

/*!
	@method     backendForProvider:apiKey:modelName:
	@abstract   A backend pointed at the provider's embeddings endpoint.
	@discussion openai, gemini, mistral, together (dedicated endpoints), openrouter, perplexity, the
				local runners, and an InferKit server serve one; anthropic, xai, groq, deepseek, and
				typesafe return nil. The local runners answer for any embedding model they have.
*/
+ (nullable instancetype)backendForProvider:(NFKRemoteProvider *)provider
									 apiKey:(nullable NSString *)apiKey
								  modelName:(nullable NSString *)modelName;

/*!
	@method     embeddingsForTexts:error:
	@abstract   Embeds several texts in one request, in the order given.
	@discussion The provider answers with an index per vector, and the result is ordered by it,
				so the ith vector belongs to the ith text whatever order the body listed them in.
*/
- (nullable NSArray<NSArray<NSNumber *> *> *)embeddingsForTexts:(NSArray<NSString *> *)texts
														  error:(NSError * _Nullable *)outError;

/*!
	@method     contextualizedEmbeddingsForDocuments:error:
	@abstract   Embeds each document's chunks in the context of the whole document.
	@discussion POST /contextualizedembeddings with input as a list of documents, each a list of
				chunk texts, which Perplexity serves for its pplx-embed-context-v1-* models. The
				result holds one list of chunk vectors per document, both in the order given.
				Blocks. Introduced in InferKit 0.4.0.
*/
- (nullable NSArray<NSArray<NSArray<NSNumber *> *> *> *)contextualizedEmbeddingsForDocuments:(NSArray<NSArray<NSString *> *> *)documents
																						 error:(NSError * _Nullable *)outError;

/*!
	@method     sendRequest:response:error:
	@abstract   Performs the HTTP request synchronously and returns the body data, or nil.
	@discussion The transport seam. The default delegates to NFKRemoteTransport; a test overrides it.
*/
- (nullable NSData *)sendRequest:(NSURLRequest *)request
						response:(NSHTTPURLResponse * _Nullable * _Nullable)outResponse
						   error:(NSError * _Nullable *)outError;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKRemoteEmbeddingBackend_h */
