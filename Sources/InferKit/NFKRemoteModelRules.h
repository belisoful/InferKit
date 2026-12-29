//
//  NFKRemoteModelRules.h
//  InferKit
//
//  Which request fields a model refuses: what the providers document for the names they use, and what a
//  service answered under a name that hides the model. Private to the core.
//

#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

@class NFKInferenceJob;

/*! Whether the name is OpenAI's own for a reasoning model: GPT-5 and later, or an o-series model, or a
	fine-tuned model of one. Later releases match with no row of their own. gpt-oss, gpt-35-turbo, and a
	router's namespaced openai/gpt-5.6-sol do not match. */
BOOL NFKRemoteModelIsOpenAIReasoning(NSString * _Nullable model);

/*! Whether the model takes sampling fields at an effort, nil for the model's default. A reasoning model of
	OpenAI takes them only at the effort none, which is the default of GPT-5.1, GPT-5.2, and GPT-5.4 and
	of no other. */
BOOL NFKRemoteModelTakesSampling(NSString * _Nullable model, NSString * _Nullable effort);

/*! The sampling fields NFKRemoteModelTakesSampling speaks of. */
NSArray<NSString *> *NFKRemoteSamplingFields(void);

/*! Whether the model's chat route refuses stop sequences: OpenAI's GPT-6 and later, Meta's Muse models,
	and every Grok model but Grok 2, Grok 3, and the variants named non-reasoning. */
BOOL NFKRemoteModelRefusesStopSequences(NSString * _Nullable model);

/*! Whether OpenAI's transcription model reads the expected languages as a list under languages, in place of one
	under language: every model on OpenAI's own endpoint but Whisper, GPT-Realtime-Whisper, and the GPT-4o
	transcribers. Other services read language. */
BOOL NFKRemoteTranscriptionReadsLanguages(NSString * _Nullable model, NSURL * _Nullable endpointURL);

/*! Whether the endpoint is OpenAI's own API, its regional hosts included. */
BOOL NFKRemoteEndpointIsOpenAI(NSURL * _Nullable endpointURL);

/*! Whether a request's output limit bounds everything the service charges as output. xAI's covers the visible reply
	alone: its API reference (read 2026-12-29) leaves out reasoning and function calls. A Grok model is taken the same
	way behind any endpoint, since a gateway passes the limit on. */
BOOL NFKRemoteOutputLimitBoundsCharge(NSString * _Nullable model, NSURL * _Nullable endpointURL);

/*!
	@class      NFKRemoteFieldRefusals
	@abstract   The fields an endpoint refused under a model name, so a request under a name that hides the
				model is sent again without the field and later requests start without it.
	@discussion Reads OpenAI's error object: an HTTP 400 whose error.code is unsupported_parameter, or
				unsupported_value for a sampling field, and whose error.param names the field. The service
				answers it before the model runs. A 400 that names no field stands. A sampling refusal
				holds for the reasoning effort it was answered at. Thread-safe.
*/
@interface NFKRemoteFieldRefusals : NSObject

/*! fields are the ones the backend can leave out of its body: sampling fields, and on chat completions
	max_tokens and stop. A refusal of any other field stands. */
- (instancetype)initWithFields:(NSArray<NSString *> *)fields NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;

/*! Records the field failure refuses, and returns whether a request built from now on differs from
	urlRequest: the field is one of fields, and was in urlRequest's body. */
- (BOOL)recordFailure:(nullable NSError *)failure ofRequest:(NSURLRequest *)urlRequest;

/*! Removes the refused fields from body, whose model and reasoning effort it reads. A refused max_tokens
	becomes max_completion_tokens. */
- (void)removeRefusedFieldsFrom:(NSMutableDictionary<NSString *, id> *)body endpointURL:(nullable NSURL *)endpointURL;

/*! Whether the endpoint refused stop sequences for the model. */
- (BOOL)refusesStopSequencesForModel:(nullable NSString *)model endpointURL:(nullable NSURL *)endpointURL;

@end

/*!
	@class      NFKRemoteStreamAttempts
	@abstract   Keeps a job's cancellation on the latest of the streams it was sent as.
	@discussion A refused stream can end, and its replacement start, before the call that started it returns
				its cancel block. Thread-safe.
*/
@interface NFKRemoteStreamAttempts : NSObject

/*! Counts a new attempt, and returns its number. */
- (NSUInteger)beginAttempt;

/*! Makes cancel the job's cancellation where attempt is still the latest, and runs it where the job was
	cancelled meanwhile. */
- (void)setCancellation:(void (^)(void))cancel ofAttempt:(NSUInteger)attempt forJob:(NFKInferenceJob *)job;

@end

NS_ASSUME_NONNULL_END
