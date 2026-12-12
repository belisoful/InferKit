//
//  NFKRealtimeSession.h
//  InferKit
//

#ifndef NFKRealtimeSession_h
#define NFKRealtimeSession_h

#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

@class NFKRemoteProvider;

/*!
	@protocol   NFKRealtimeSocket
	@abstract   A bidirectional message channel a realtime session speaks over.
	@discussion NFKRealtimeWebSocket is the shipped one; a test or an alternative transport adopts
				it. The handlers run on the socket's own queue. Introduced in InferKit 0.4.0.
*/
@protocol NFKRealtimeSocket <NSObject>

/*! Opens the channel. messageHandler receives each text frame as text and each binary frame as data;
	closeHandler runs once, with an error when the channel failed. A close the service makes with code
	1000 is not a failure. */
- (void)openWithMessageHandler:(void (^ NS_SWIFT_SENDABLE)(NSString * _Nullable text, NSData * _Nullable data))messageHandler
				  closeHandler:(void (^ NS_SWIFT_SENDABLE)(NSError * _Nullable error))closeHandler;

/*! Sends a text frame. */
- (void)sendText:(NSString *)text;

/*! Sends a binary frame. */
- (void)sendData:(NSData *)data;

/*! Closes the channel. */
- (void)close;

@end

/*!
	@class      NFKRealtimeWebSocket
	@abstract   An NFKRealtimeSocket on NSURLSessionWebSocketTask.
	@discussion Introduced in InferKit 0.4.0.
*/
@interface NFKRealtimeWebSocket : NSObject <NFKRealtimeSocket>

/*! A socket for the request, whose URL is the ws:// or wss:// endpoint and whose headers carry the
	key, on the session, or on the shared session for nil. On a session from NFKRemoteTransport's
	sessionWithPinnedCertificateSHA256:, the socket opens only to a wss:// URL whose server presents
	the pinned certificate; any other URL closes it unopened with kNFKError_InferenceBackendFailure.
	A close frame from the service with code 1000 ends the socket with no error; any other code ends it
	with kNFKError_InferenceBackendFailure naming the code and the service's reason. Foundation reports
	a code outside NSURLSessionWebSocketCloseCode, 1013 among them, as 1005 with no reason. */
- (instancetype)initWithRequest:(NSURLRequest *)request session:(nullable NSURLSession *)session NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;

@end

/*!
	@enum       NFKRealtimeAPIStyle
	@abstract   The realtime protocol a session speaks.
	@constant   NFKRealtimeAPIStyleOpenAIConversation OpenAI Realtime (wss …/v1/realtime): speech and
				text in, speech and text out, function tools.
	@constant   NFKRealtimeAPIStyleOpenAITranscription OpenAI Realtime in a transcription session.
	@constant   NFKRealtimeAPIStyleOpenAITranslation OpenAI's realtime translation
				(wss …/v1/realtime/translations): speech in one language, speech and text in another.
	@constant   NFKRealtimeAPIStyleXAIConversation xAI's Voice Agent (wss …/v1/realtime), OpenAI's
				event names.
	@constant   NFKRealtimeAPIStyleXAITranscription xAI's streaming speech-to-text (wss …/v1/stt):
				audio as binary frames.
	@constant   NFKRealtimeAPIStyleXAISpeech xAI's streaming text-to-speech (wss …/v1/tts).
	@constant   NFKRealtimeAPIStyleGeminiLive Gemini's Live API (BidiGenerateContent): setup, realtime
				input, server content with audio parts and transcriptions, tool calls.
	@constant   NFKRealtimeAPIStyleGeminiLiveMusic Lyria realtime (BidiGenerateMusic): weighted prompts,
				a generation config, and playback control; 48 kHz stereo audio out. Google shuts its
				one model, lyria-realtime-exp, down on 2026-12-15, so the style has no default model.
	@constant   NFKRealtimeAPIStyleMistralTranscription Mistral's realtime transcription
				(wss …/v1/audio/transcriptions/realtime).
	@constant   NFKRealtimeAPIStyleTogetherTranscription Together's realtime transcription
				(wss …/v1/realtime).
	@constant   NFKRealtimeAPIStyleTogetherSpeech Together's streaming text-to-speech
				(wss …/v1/audio/speech/websocket).
	@constant   NFKRealtimeAPIStyleVLLMTranscription vLLM's realtime transcription (ws …/v1/realtime).
	@constant   NFKRealtimeAPIStyleMetaTranscription Meta's realtime speech to text
				(wss …/v1/asr/realtime): the key in the first frame, audio as binary frames.
	Introduced in InferKit 0.4.0.
*/
typedef NS_ENUM(NSInteger, NFKRealtimeAPIStyle) {
	NFKRealtimeAPIStyleOpenAIConversation = 0,
	NFKRealtimeAPIStyleOpenAITranscription,
	NFKRealtimeAPIStyleOpenAITranslation,
	NFKRealtimeAPIStyleXAIConversation,
	NFKRealtimeAPIStyleXAITranscription,
	NFKRealtimeAPIStyleXAISpeech,
	NFKRealtimeAPIStyleGeminiLive,
	NFKRealtimeAPIStyleGeminiLiveMusic,
	NFKRealtimeAPIStyleMistralTranscription,
	NFKRealtimeAPIStyleTogetherTranscription,
	NFKRealtimeAPIStyleTogetherSpeech,
	NFKRealtimeAPIStyleVLLMTranscription,
	NFKRealtimeAPIStyleMetaTranscription,
};

/*!
	@enum       NFKRealtimeTextKind
	@abstract   What a piece of text a session reports is.
	@constant   NFKRealtimeTextKindResponse The model's text reply.
	@constant   NFKRealtimeTextKindOutputTranscript The transcript of the model's spoken reply.
	@constant   NFKRealtimeTextKindInputTranscript A piece of the transcript of the audio sent in, which
				a later piece may revise.
	@constant   NFKRealtimeTextKindInputTranscriptFinal A finished stretch of the input transcript.
	@constant   NFKRealtimeTextKindReasoning A thought the model reports while it reasons (Gemini Live with
				thinkingConfig {includeThoughts: true}). Introduced in InferKit 0.4.0.
	Introduced in InferKit 0.4.0.
*/
typedef NS_ENUM(NSInteger, NFKRealtimeTextKind) {
	NFKRealtimeTextKindResponse = 0,
	NFKRealtimeTextKindOutputTranscript,
	NFKRealtimeTextKindInputTranscript,
	NFKRealtimeTextKindInputTranscriptFinal,
	NFKRealtimeTextKindReasoning,
};

/*!
	@class      NFKRealtimeSession
	@abstract   A live, two-way session with a hosted model over a WebSocket: a spoken conversation,
				streaming transcription, streaming speech, live translation, or live music.
	@discussion The request-and-reply backends answer once; a realtime session stays open and both
				sides talk while it does. One class speaks every provider's protocol, chosen by
				apiStyle, behind the same calls and handlers:

				- appendAudio: sends 16-bit little-endian mono PCM at inputSampleRate
				- appendVideoFrame:mimeType: sends a camera or screen frame to a Gemini Live
				  conversation
				- commitAudio ends an utterance where the service waits for one; finishInput ends the
				  stream of audio or text
				- sendText: sends a user turn in a conversation, or text to speak in a speech session
				- requestResponse asks a conversation for a reply now
				- sendToolResult:forCallIdentifier: answers a function call
				- updateInstructions:tools: changes a conversation's instructions or tools while it
				  is open
				- setMusicPrompts:, setMusicConfiguration:, and playMusic / pauseMusic / stopMusic /
				  resetMusicContext steer a live-music session

				What comes back arrives on the handlers: audioHandler with 16-bit PCM at
				outputSampleRate, textHandler with each piece of text and its kind, toolCallHandler
				with {id, name, arguments}, turnHandler when a reply ends, mediaHandler with any
				other media the service streams (a Live Avatar's video), errorHandler, and
				eventHandler with every event as the service sent it. The handlers run on the
				socket's queue; hop to the main queue before touching UI.

				Gemini Live reads the model from modelName:
				- gemini-4-live → a spoken conversation. A thinking level and the model's thoughts
				  are asked for in extraConfiguration as generationConfig {thinkingConfig:
				  {thinkingLevel, includeThoughts: true}}, which merges into the session's own
				  generationConfig; the thoughts arrive as NFKRealtimeTextKindReasoning. At a
				  thinkingLevel of LOW, MEDIUM, or HIGH the model keeps reasoning after a spoken
				  filler, turnHandler waits for its interactionStatus to return to IDLE, and each
				  tool states behavior NON_BLOCKING. gemini-3.8-live answers without that
				  reasoning, and gemini-3.8-live-extended-thinking always reasons that way.
				- a …transcribe-live model → text only: the input transcript, interim pieces as
				  NFKRealtimeTextKindInputTranscript and finished ones as
				  NFKRealtimeTextKindInputTranscriptFinal; language becomes its languageCodes.
				- a …live-translate model (gemini-4-live-translate) → speech in the language
				  language names (translationConfig.targetLanguageCode); the source language is
				  detected.
				voice names a preset voice, a replicated voice by its voice_… identifier, or a
				stateless voice key (voicekey_…); NFKGeminiVoiceLibrary lists and makes them.
				gemini-4-live speaks unprompted about what the frames from appendVideoFrame:mimeType:
				show when extraConfiguration carries proactivity {proactiveVideo: true}.
				An apiKey of the form auth_tokens/… is an ephemeral token from Google's
				POST /v1beta/auth_tokens; the session then connects to BidiGenerateContentConstrained
				with the token as access_token, which keeps the long-lived key off the device.

				Meta's transcription (muse-voice-transcribe-1.0) sends the key in its first frame and
				no Authorization header:
				- connect sends the handshake {authorization, audioEncoding, model}. inputSampleRate
				  names the encoding: 24000 → PCM_24KHZ, 16000 → PCM_16KHZ. language becomes
				  languageBias, a language name such as English. extraConfiguration merges into the
				  handshake: mode (PUSH_TO_TALK, ENDPOINTING, DIARIZATION), partialMode, keywords,
				  emitAudioProgress, or a languageBias array.
				- appendAudio: sends binary frames. The service takes audio after it acknowledges the
				  handshake, so audio appended earlier is held and sent, in order, at the
				  acknowledgement. The service expects audio paced near real time.
				- finishInput sends endStream; the service then sends what is pending and closes with
				  code 1000, which closeHandler reports with no error. commitAudio sends nothing,
				  because the service has no per-turn commit.
				- a transcript event is an interim piece, NFKRealtimeTextKindInputTranscript. Under
				  the default partialMode, CUMULATIVE, each piece is the whole current hypothesis and
				  replaces the one before it; under DELTA each piece is new text to append.
				- with no mode, or PUSH_TO_TALK, the transcript event marked final is
				  NFKRealtimeTextKindInputTranscriptFinal with the whole transcript and ends the turn.
				- in ENDPOINTING and DIARIZATION every transcript event is interim, and each
				  speechComplete event is NFKRealtimeTextKindInputTranscriptFinal with its turn's
				  whole transcript and ends the turn.
				- the acknowledgement {sessionId}, speechStart, speechEnd, speaker, and audioProgress
				  arrive on eventHandler alone. A sessionId query on endpointURL names the session.

				OpenAI's WebRTC-only GPT-Live sessions are not reachable here: WebRTC needs a media
				stack outside the core's dependencies. Introduced in InferKit 0.4.0.
*/
@interface NFKRealtimeSession : NSObject

/*! The protocol the session speaks. */
@property (nonatomic, assign) NFKRealtimeAPIStyle apiStyle;

/*! The service's ws:// or wss:// endpoint, without the query the session adds. */
@property (nonatomic, copy, nullable) NSURL *endpointURL;

/*! The URL session the socket opens on, or nil for the shared session.
	sessionForProvider:apiStyle:apiKey:modelName: sets NFKRemoteTransport's pinned session for a
	provider that carries a pinnedCertificateSHA256. Introduced in InferKit 0.4.0. */
@property (nonatomic, strong, nullable) NSURLSession *URLSession;

/*! The key, sent the way the service reads it. */
@property (nonatomic, copy, nullable) NSString *apiKey;

/*! The model, for example gpt-realtime-2.1, grok-voice-latest, or gemini-4-live. */
@property (nonatomic, copy, nullable) NSString *modelName;

/*! The system instructions of a conversation. */
@property (nonatomic, copy, nullable) NSString *instructions;

/*! The voice a spoken reply uses. */
@property (nonatomic, copy, nullable) NSString *voice;

/*! The language: the spoken language a transcription expects, or the language a translation speaks. */
@property (nonatomic, copy, nullable) NSString *language;

/*! Function tools a conversation may call, in the contract's {name, description, parameters} shape.
	A Gemini Live tool may add behavior, NON_BLOCKING or BLOCKING. */
@property (nonatomic, copy, nullable) NSArray<NSDictionary *> *tools;

/*! The sample rate of the audio appendAudio: sends. Each style's default is the rate its service
	expects: 24000 for OpenAI and xAI conversations and for Meta's transcription, 16000 for Gemini Live
	and the other transcription services. */
@property (nonatomic, assign) NSUInteger inputSampleRate;

/*! The sample rate of the audio audioHandler receives: 24000, or 48000 (stereo) for live music. */
@property (nonatomic, readonly) NSUInteger outputSampleRate;

/*! Fields merged into the session's configuration message as the service spells them. */
@property (nonatomic, copy, nullable) NSDictionary<NSString *, id> *extraConfiguration;

/*! Whether the socket is open. */
@property (nonatomic, readonly, getter=isConnected) BOOL connected;

@property (nonatomic, copy, nullable) void (^ NS_SWIFT_SENDABLE audioHandler)(NSData *pcm);
@property (nonatomic, copy, nullable) void (^ NS_SWIFT_SENDABLE textHandler)(NSString *text, NFKRealtimeTextKind kind);
@property (nonatomic, copy, nullable) void (^ NS_SWIFT_SENDABLE toolCallHandler)(NSDictionary<NSString *, id> *call);
@property (nonatomic, copy, nullable) void (^ NS_SWIFT_SENDABLE turnHandler)(void);
/*! Media other than the reply's audio, with its MIME type: a Gemini Live Avatar's video. Introduced in
	InferKit 0.4.0. */
@property (nonatomic, copy, nullable) void (^ NS_SWIFT_SENDABLE mediaHandler)(NSData *data, NSString *mimeType);
@property (nonatomic, copy, nullable) void (^ NS_SWIFT_SENDABLE errorHandler)(NSError *error);
@property (nonatomic, copy, nullable) void (^ NS_SWIFT_SENDABLE eventHandler)(NSDictionary<NSString *, id> *event);
@property (nonatomic, copy, nullable) void (^ NS_SWIFT_SENDABLE closeHandler)(NSError * _Nullable error);

/*!
	@method     sessionForProvider:apiStyle:apiKey:modelName:
	@abstract   A session pointed at the provider's realtime endpoint for the style, or nil when the
				provider does not serve it.
	@discussion openai serves the three OpenAI styles; xai its conversation, transcription, and
				speech; gemini Live and live music; mistral, vllm, and meta transcription; together
				transcription and speech. A provider's pinnedCertificateSHA256 sets URLSession to
				NFKRemoteTransport's pinned session for that fingerprint.
*/
+ (nullable instancetype)sessionForProvider:(NFKRemoteProvider *)provider
								   apiStyle:(NFKRealtimeAPIStyle)apiStyle
									 apiKey:(nullable NSString *)apiKey
								  modelName:(nullable NSString *)modelName;

/*! Opens the socket and sends the session's configuration. */
- (void)connect;

/*! Sends a chunk of 16-bit little-endian mono PCM at inputSampleRate. */
- (void)appendAudio:(NSData *)pcm;

/*!
	@abstract   Sends one frame of a camera or screen feed to a Gemini Live conversation.
	@param      image The frame, encoded as a JPEG or PNG image.
	@param      mimeType The image's MIME type, for example image/jpeg.
	@discussion The service reads at most one frame per second. Every other style sends nothing.
				Introduced in InferKit 0.4.0.
*/
- (void)appendVideoFrame:(NSData *)image mimeType:(NSString *)mimeType;

/*! Ends an utterance: commits the buffered audio where the service waits for a commit. */
- (void)commitAudio;

/*! Ends the input stream: no more audio (or, for speech, text) follows. */
- (void)finishInput;

/*! Sends a user turn in a conversation, or text to speak in a speech session. */
- (void)sendText:(NSString *)text;

/*! Asks a conversation for a reply now. */
- (void)requestResponse;

/*!
	@abstract   Changes a conversation's instructions, its tools, or both while the session is open.
	@param      instructions The new system instructions, or nil to keep the current ones.
	@param      tools The new function tools, which replace the current ones; an empty array clears
				them, and nil keeps them.
	@discussion - Gemini Live (gemini-4-live) → a contextUpdate message.
				- OpenAI and xAI conversations → a session.update that carries the given fields.
				- Every other style sends nothing.

				The instructions and tools properties take the new values, so a later connect
				configures the session with them. Introduced in InferKit 0.4.0.
*/
- (void)updateInstructions:(nullable NSString *)instructions tools:(nullable NSArray<NSDictionary *> *)tools;

/*! Answers the function call the service named by its identifier. */
- (void)sendToolResult:(NSString *)output forCallIdentifier:(NSString *)callIdentifier name:(nullable NSString *)name;

/*! Sets a live-music session's prompts, each {text, weight}. */
- (void)setMusicPrompts:(NSArray<NSDictionary *> *)prompts;

/*! Sets a live-music session's generation config (bpm, density, brightness, scale, guidance, …). */
- (void)setMusicConfiguration:(NSDictionary<NSString *, id> *)configuration;

- (void)playMusic;
- (void)pauseMusic;
- (void)stopMusic;
/*! Clears a live-music session's context, which a bpm or scale change needs before it takes hold.
	Introduced in InferKit 0.4.0. */
- (void)resetMusicContext;

/*! Sends an event as the service spells it, for a feature the calls above do not name. */
- (void)sendEvent:(NSDictionary<NSString *, id> *)event;

/*! Closes the socket. */
- (void)close;

/*! The socket for the connection request. The default is an NFKRealtimeWebSocket; a test overrides
	it. */
- (id<NFKRealtimeSocket>)socketForRequest:(NSURLRequest *)request;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKRealtimeSession_h */
