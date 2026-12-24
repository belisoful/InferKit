//
//  NFKRemoteResponsesBackend.h
//  InferKit
//

#ifndef NFKRemoteResponsesBackend_h
#define NFKRemoteResponsesBackend_h

#import <Foundation/Foundation.h>
#import <InferKit/NFKInferenceBackend.h>
#import <InferKit/NFKRealtimeSession.h>
#import <InferKit/NFKSteerableInferenceJob.h>

NS_ASSUME_NONNULL_BEGIN

@class NFKRemoteProvider;
@class NFKRemoteFile;

/*!
	@enum       NFKRemoteResponsesDialect
	@abstract   How a service spells the parts of the Responses shape it renames.
	@constant   NFKRemoteResponsesDialectStandard OpenAI's spelling, which every other service
				follows.
	@constant   NFKRemoteResponsesDialectPerplexityAgent Perplexity's Agent API (POST /v1/agent): a
				schema goes as response_format {type: json_schema, json_schema: {name, schema}},
				reasoning carries its effort alone, and a background job polls and cancels under
				/v1/agent/{id}. NFKParameterSkills goes out as skills, a custom skill as {type: custom,
				id}. Its search, fetch, and sandbox result items come back under
				NFKOutputServerToolResults.
	@discussion Introduced in InferKit 0.4.0.
*/
typedef NS_ENUM(NSInteger, NFKRemoteResponsesDialect) {
	NFKRemoteResponsesDialectStandard = 0,
	NFKRemoteResponsesDialectPerplexityAgent = 1,
};

/*!
	@class      NFKRemoteResponsesBackend
	@abstract   An inference backend that calls a Responses API endpoint (POST /responses).
	@discussion The Responses API is the successor to chat completions that OpenAI, xAI, Groq,
				DeepSeek, OpenRouter, and the local runners serve; some models (OpenAI's -pro and
				codex models) are served there only, and the service-run tools live there.

				The request reads NFKInputPrompt or NFKInputMessages (a leading system turn becomes
				instructions), with NFKInputImage, NFKInputImages, and NFKInputDocument as
				input_image and input_file parts on the last user turn. With readsAudio set,
				NFKInputAudio and each of NFKInputAudios ride there too as input_audio parts, and an
				audio NFKRemoteFile under NFKInputDocument goes as input_audio by file_id.
				NFKInputVideo goes as sampled frames, or, with readsVideoLocally, as a clip whose
				reads this backend answers. NFKParameterTools become
				function tools; an entry already in the wire shape (it has a type) passes through,
				which is how a caller asks for a built-in tool such as {type: web_search},
				{type: code_interpreter}, or {type: image_generation}. NFKParameterJSONSchema becomes
				text.format, NFKParameterReasoningEffort reasoning.effort with a summary asked for,
				NFKParameterMaxTokens max_output_tokens, and NFKParameterPreviousResponseIdentifier
				previous_response_id, which continues a conversation the service keeps.
				NFKParameterConversationKey becomes prompt_cache_key, NFKParameterPromptCacheRetention
				prompt_cache_retention, and NFKParameterPromptCacheMode, NFKParameterPromptCacheTTL,
				and NFKParameterPromptCachePrewarm prompt_cache_options. A cache breakpoint is a
				prompt_cache_breakpoint on an input_text part the caller writes, which passes
				through; the instructions take none, so a cached preamble goes in a developer turn
				whose content is parts. NFKParameterReasoningDeadline becomes
				reasoning.experimental.persistent.deadline, adds the service's {type: clock} tool, and
				runs the turn as a background job; NFKParameterRenewsReasoningDeadline appends the
				configuration_update item that restarts the deadline. A message under
				NFKInputMessages that has a type and no role is an input item and goes as written: a
				configuration_update, or a video_read_call_output an app that reads its own video
				sends. Every other parameter goes out under its own name.

				The sampling fields (temperature, top_p, top_logprobs) are left out for an OpenAI
				reasoning model that reasons, as NFKRemoteBackend leaves them out. Where the service
				refuses one under a name that hides the model, with HTTP 400, a code of
				unsupported_parameter or unsupported_value, and the field as its param, the backend sends
				the request again without it and leaves it out of later requests to that endpoint and
				model name at that effort. A steerable job and a batch item are not sent again.

				With readsVideoThroughTool, an NFKRemoteFile of a video type is an
				input_video_reference part the service's video_read tool reads. A video the input
				names, as that part, a caller-written one, or a replayed video_read_call, adds
				{type: video_read, execution} in the video's execution unless the tools name one, and
				a background job that reads video sends store: false.

				A run the model needs several responses for (reads of a local clip, steering) finishes
				as one result. Its text, citations, and function calls are the last response's; its
				tool results, reasoning, images, and usage are every response's. The partialResult of
				a streamed run starts over with each response.

				The reply's text comes back under NFKOutputText, its reasoning summaries under
				NFKOutputReasoning, function calls under NFKOutputToolCalls, a parsed schema reply
				under NFKOutputStructured, url_citation annotations under NFKOutputCitations, images
				from the image_generation tool under NFKOutputImage (and NFKOutputImages), each
				built-in tool's call under NFKOutputServerToolResults, the token counts under
				NFKOutputUsage, and the reply's id under NFKOutputResponseIdentifier. A tool's result
				item (video_read_call_output, clock_call_output) becomes the output of the call with its
				call_id; a video_read_call's input is the read it asked for, and its output the
				service's {frames, audio}, or a string that says why the read failed. A turn's
				reasoning_deadline and current_time_reminder items come back under
				NFKOutputReasoningDeadline, and a turn its deadline cut short finishes with
				NFKFinishReasonDeadline. The assistant turn under NFKOutputAssistantMessage replays
				every output item, the timing items included, and a deadline renewal ahead of them. A
				refusal fails with kNFKError_InferenceRefused.

				runsInBackground submits the request as a background job and polls it until it ends,
				which is what a long -pro request needs. submitInferenceJobForRequest: streams the
				text and the reasoning summary into the job's partialResult. runInferenceForRequest:
				blocks; run it off the render thread. submitSteerableJobForRequest: runs the request
				over a WebSocket and takes more input while the model works. Introduced in InferKit
				0.4.0.
*/
@interface NFKRemoteResponsesBackend : NSObject <NFKInferenceBackend>

/*! The responses endpoint, for example https://api.openai.com/v1/responses. */
@property (nonatomic, copy, nullable) NSURL *endpointURL;

/*! The bearer token sent as Authorization, when the endpoint needs one. */
@property (nonatomic, copy, nullable) NSString *apiKey;

/*! The model name sent in the request body. */
@property (nonatomic, copy, nullable) NSString *modelName;

/*! The header that carries each request's session, or nil to send none (the default). The session is
	ses_ and a digest of the request's NFKParameterConversationKey, else of its messages through the
	first user message, else an identifier this backend keeps, which a follow-up request (a poll, a
	cancel, a lookup) also carries. The provider factories set it from NFKRemoteProvider's
	sessionHeaderName: x-opencode-session for the OpenCode presets. Introduced in InferKit 0.4.0. */
@property (nonatomic, copy, nullable) NSString *sessionHeaderName;

/*! The service's spelling. Defaults to NFKRemoteResponsesDialectStandard;
	backendForProvider:apiKey:modelName: sets it for the perplexity preset. Introduced in InferKit
	0.4.0. */
@property (nonatomic, assign) NFKRemoteResponsesDialect dialect;

/*!
	@property   readsAudio
	@abstract   Whether the service's Responses API reads audio input.
	@discussion Off by default; backendForProvider:apiKey:modelName: sets it for the openai preset,
				whose gpt-6.3-astra reads audio on Responses. When set:
				- NFKInputAudio, then each of NFKInputAudios → an input_audio part of its own on the
				  last user turn, in order, the clip inline as audio_url, a data URL whose media type
				  follows the file extension (.mp3 is audio/mpeg, .m4a audio/mp4, any other extension
				  audio/{extension}, and NSData is audio/wav). A .pcm clip adds format {type: audio/pcm, sample_rate} with the
				  NFKAudioAsset's sample rate, which the service reads as mono signed 16-bit
				  little-endian samples.
				- An NFKRemoteFile whose mimeType begins with audio/ → {type: input_audio,
				  file_id}, naming a Files API upload (purpose user_data).
				The service's limits pass through unchecked: OpenAI states 20 minutes a recording,
				50 MiB an inline data URL, 100 MiB an upload, and 64 MiB of decoded audio a request,
				earlier turns included, refused as audio_too_large.
				When clear, a request carrying NFKInputAudio or NFKInputAudios fails with
				kNFKError_InferenceUnsupported and an audio NFKRemoteFile goes as input_file. Introduced in InferKit 0.4.0.
*/
@property (nonatomic, assign) BOOL readsAudio;

/*! Runs the request as a background job the backend polls, rather than holding the connection open.
	Off by default. A request with NFKParameterReasoningDeadline runs as one either way. */
@property (nonatomic, assign) BOOL runsInBackground;

/*! Sends an NFKRemoteFile of a video type as an input_video_reference part that the service's
	video_read tool reads, {type, execution: server, file_id}, with the tool. Off, the file goes as
	input_file. backendForProvider:apiKey:modelName: sets it for openai, whose models read an uploaded
	clip (purpose user_data) this way. Introduced in InferKit 0.4.0. */
@property (nonatomic, assign) BOOL readsVideoThroughTool;

/*!
	@property   readsVideoLocally
	@abstract   Keeps the clip under NFKInputVideo on this machine and answers the model's reads of it.
	@discussion Off by default, when a clip goes as sampled frames. Set, the clip goes as an
				input_video_reference part in client execution, with the video_read tool, and the model
				asks for the parts it wants:
				- its duration, display size, frame rate, and whether it has sound.
				- an interval, at a frame rate, a crop, and a size it picks. The answer is JPEG frames
				  and a mono 24 kHz WAV clip.
				Each round of answers is another billed request, up to maximumVideoReadTurns. A run
				continues by previous_response_id, or, with the store parameter @NO or in the
				background, by sending the history again, encrypted reasoning included. The reads come
				back under NFKOutputServerToolResults, media included, and NFKOutputAssistantMessage
				replays them.
				- A read the clip cannot satisfy is answered with a sentence that says why, and the
				  model may ask again. The clip's path and name never leave this machine.
				- A reply that also calls a function finishes the run. The answers are in
				  NFKOutputAssistantMessage, so the turn that carries the function's result continues it.
				- NFKParameterVideoFrameCount on a request sends sampled frames for that request. A
				  batch sends sampled frames always.
				The media frameworks decode the clip in this process. The service must serve video_read,
				which OpenAI's gpt-6.3-astra does. Introduced in InferKit 0.4.0.
*/
@property (nonatomic, assign) BOOL readsVideoLocally;

/*! The most rounds of clip reads one run answers. Defaults to 32. A run that reaches it finishes with
	NFKOutputToolTurnLimitReached, its last reads answered in NFKOutputAssistantMessage and not sent.
	Introduced in InferKit 0.4.0. */
@property (nonatomic, assign) NSUInteger maximumVideoReadTurns;

/*! Seconds between polls of a background job. Defaults to 2. */
@property (nonatomic, assign) NSTimeInterval pollInterval;

/*! The request timeout in seconds. Defaults to 600; a reasoning model can think for minutes. */
@property (nonatomic, assign) NSTimeInterval timeout;

/*! The session used for the calls. Defaults to the shared session. */
@property (nonatomic, strong) NSURLSession *session;

+ (instancetype)backendWithEndpointURL:(nullable NSURL *)endpointURL;

/*!
	@method     backendForProvider:apiKey:modelName:
	@abstract   A backend pointed at the provider's responses endpoint, or nil for a provider that
				serves none.
	@discussion openai, xai, groq, deepseek, openrouter, opencode, opencode-go, meta, lmstudio, ollama,
				vllm, and llamacpp serve one; anthropic, gemini, mistral, together, and typesafe return
				nil. OpenCode answers this route only for the models it routes to Responses (see
				NFKRemoteProvider's modelAPIStyles). perplexity answers with its Agent API at /agent in
				the NFKRemoteResponsesDialectPerplexityAgent dialect, where a request names a model as
				provider/model, or names none and sets Perplexity's effort parameter.
*/
+ (nullable instancetype)backendForProvider:(NFKRemoteProvider *)provider
									 apiKey:(nullable NSString *)apiKey
								  modelName:(nullable NSString *)modelName;

/*!
	@method     outputFilesForResponseIdentifier:error:
	@abstract   The files a finished response's sandbox wrote, or nil with an error.
	@discussion GET {endpoint}/{id}/files, which Perplexity's Agent API serves. Each file's
				identifier names it to contentsOfOutputFileWithIdentifier:responseIdentifier:error:.
				Blocks. Introduced in InferKit 0.4.0.
*/
- (nullable NSArray<NFKRemoteFile *> *)outputFilesForResponseIdentifier:(NSString *)responseIdentifier
																  error:(NSError * _Nullable *)outError;

/*!
	@method     contentsOfOutputFileWithIdentifier:responseIdentifier:error:
	@abstract   The bytes of one file a response's sandbox wrote, or nil with an error.
	@discussion GET {endpoint}/{id}/files/{file_id}/content. Blocks. Introduced in InferKit 0.4.0.
*/
- (nullable NSData *)contentsOfOutputFileWithIdentifier:(NSString *)fileIdentifier
									 responseIdentifier:(NSString *)responseIdentifier
												  error:(NSError * _Nullable *)outError;

/*! Streams the reply into the job's partialResult, or, with runsInBackground, polls the background
	job; cancelling the job closes the connection or cancels the background job. */
- (NFKInferenceJob *)submitInferenceJobForRequest:(NFKInferenceRequest *)request;

/*!
	@method     submitSteerableJobForRequest:
	@abstract   Runs the request over the service's WebSocket, so the job takes more input while the model
				works.
	@discussion The request is the one submitInferenceJobForRequest: sends, over the endpoint's URL in the
				wss scheme (ws for an http endpoint) and never as a background job, so
				NFKParameterReasoningDeadline holds the connection open. steerWithRequest:completionHandler:
				sends response.steer for the response in progress, holding input that arrives before the
				first one starts. The service then ends that response or lets it finish, and starts another
				with the input, which the job follows to its end:
				- the result → the last response's, and NFKOutputAssistantMessage replays every response
				  with the steering messages between them.
				- a reply that calls a function → the job finishes, and input the service had queued fails.
				  Send it with the function's result.
				- a refused input → its completionHandler gets the service's reason, and the job goes on. A
				  response the service cut short for input it then refused is the job's result, with the
				  finish reason steered.
				- a connection that fails or closes → the job fails, unless a finished reply was waiting for
				  a steered one, which is then the result.
				Steering input is the user's text, images, and documents. A clip under NFKInputVideo in it
				goes as sampled frames. The service serves this for the GPT-6 family, with 60 minutes a
				connection, and refuses other models' steering. Introduced in InferKit 0.4.0.
*/
- (NFKSteerableInferenceJob *)submitSteerableJobForRequest:(NFKInferenceRequest *)request;

/*! The transport seam. The default delegates to NFKRemoteTransport; a test overrides it. */
- (nullable NSData *)sendRequest:(NSURLRequest *)request
						response:(NSHTTPURLResponse * _Nullable * _Nullable)outResponse
						   error:(NSError * _Nullable *)outError;

/*! The transport seam for the streamed form; the default delegates to NFKRemoteTransport and
	returns the block that cancels the request. */
- (void (^ NS_SWIFT_SENDABLE)(void))streamRequest:(NSURLRequest *)request
					lineHandler:(void (^ NS_SWIFT_SENDABLE)(NSString *line))lineHandler
			  completionHandler:(void (^ NS_SWIFT_SENDABLE)(NSHTTPURLResponse * _Nullable response,
										  NSData * _Nullable errorBody,
										  NSError * _Nullable error))completionHandler;

/*! The transport seam for a steerable run: an unopened socket for the wss request. The default is an
	NFKRealtimeWebSocket on session. Introduced in InferKit 0.4.0. */
- (id<NFKRealtimeSocket>)socketForRequest:(NSURLRequest *)request;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKRemoteResponsesBackend_h */
