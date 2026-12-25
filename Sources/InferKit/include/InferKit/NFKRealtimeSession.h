//
//  NFKRealtimeSession.h
//  InferKit
//

#ifndef NFKRealtimeSession_h
#define NFKRealtimeSession_h

#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

@class NFKRemoteProvider;
@class NFKWebRTCRuntime;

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
	@constant   NFKRealtimeAPIStyleOpenAILive OpenAI's GPT-Live
				(wss …/v1/live/sessions): full-duplex speech and text, with function tools through
				Responses delegation, and live video in over WebRTC. Introduced in InferKit 0.4.0.
	@constant   NFKRealtimeAPIStyleGeminiLiveInteractions Gemini's Live Interactions
				(wss …/v1beta/interactions/live) for gemini-live-duplex-1: an interaction created over
				REST, then full-duplex speech and camera frames on the socket. Introduced in InferKit
				0.4.0.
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
	NFKRealtimeAPIStyleOpenAILive,
	NFKRealtimeAPIStyleGeminiLiveInteractions,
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
	@enum       NFKRealtimeContextKind
	@abstract   The kind of context appendContext:kind:delegationIdentifier: adds to a GPT-Live session.
	@constant   NFKRealtimeContextKindInstructions An instruction the model follows from now on
				(session.instructions.append).
	@constant   NFKRealtimeContextKindThinking Context the model uses without saying it
				(session.thinking.append).
	@constant   NFKRealtimeContextKindCommentary Content the model may say aloud, paraphrased
				(session.commentary.append).
	Introduced in InferKit 0.4.0.
*/
typedef NS_ENUM(NSInteger, NFKRealtimeContextKind) {
	NFKRealtimeContextKindInstructions = 0,
	NFKRealtimeContextKindThinking,
	NFKRealtimeContextKindCommentary,
};

/*!
	@class      NFKRealtimeSession
	@abstract   A live, two-way session with a hosted model over a WebSocket, or WebRTC for GPT-Live: a
				spoken conversation, streaming transcription, streaming speech, live translation, or
				live music.
	@discussion The request-and-reply backends answer once; a realtime session stays open and both
				sides talk while it does. One class speaks every provider's protocol, chosen by
				apiStyle, behind the same calls and handlers:

				- appendAudio: sends 16-bit little-endian mono PCM at inputSampleRate
				- appendVideoFrame:mimeType: sends a camera or screen frame to a Gemini Live, Live
				  Interactions, or GPT-Live WebRTC conversation, and appendVideoPixelBuffer: to the
				  last of these
				- commitAudio ends an utterance where the service waits for one; finishInput ends the
				  stream of audio or text
				- sendText: sends a user turn in a conversation, or text to speak in a speech session
				- requestResponse asks a conversation for a reply now
				- sendToolResult:forCallIdentifier: answers a function call
				- updateInstructions:tools: changes a conversation's instructions or tools while it
				  is open
				- setInputMuted: and appendContext:kind:delegationIdentifier: steer a GPT-Live
				  session
				- setMusicPrompts:, setMusicConfiguration:, and playMusic / pauseMusic / stopMusic /
				  resetMusicContext steer a live-music session

				What comes back arrives on the handlers: audioHandler with 16-bit PCM at
				outputSampleRate, textHandler with each piece of text and its kind, toolCallHandler
				with {id, name, arguments}, turnHandler when a reply ends, mediaHandler with any
				other media the service streams (a Live Avatar's video), errorHandler, and
				eventHandler with every event as the service sent it. The handlers run on the
				socket's queue; hop to the main queue before touching UI. A connection that
				fails before its socket opens reaches errorHandler and closeHandler on that queue too,
				asynchronously, and so does errorHandler for an event that does not encode as JSON.
				close runs closeHandler on the caller's thread.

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

				OpenAI's GPT-Live (NFKRealtimeAPIStyleOpenAILive, gpt-live-1.2) is full duplex: it
				listens and speaks at once and has no turn boundary, so turnHandler does not run.
				- connect sends session.start {model, instructions, audio {format, output.voice},
				  delegation}. The audio format is 16-bit PCM at inputSampleRate (24000 or 16000) and
				  applies to both directions, so outputSampleRate equals inputSampleRate. tools go to
				  a Responses delegation (delegation.responses {model: gpt-6-luna, tools}).
				  extraConfiguration merges into the session object: speech_eagerness, store, input
				  (seed messages), a delegation of the caller's own, or an audio object for G.711
				  (audio/pcmu or audio/pcma at 8000, with inputSampleRate 8000).
				- the service takes audio and commands after its session.started, so everything sent
				  earlier, by any call, is held and sent then, in order. A close before
				  session.started discards what is held. A refused start reaches errorHandler.
				- appendAudio: sends session.input_audio.append; setInputMuted: mutes and unmutes
				  it; finishInput sends session.close, after which the service sends
				  session.closed and closes. commitAudio and sendText send nothing.
				- appendContext:kind:delegationIdentifier: adds instructions, thinking, or commentary.
				- updateInstructions:tools: sends a session.update for tools; the service does not
				  change the instructions of a running session.
				- a delegated Responses run arrives in response.event: its function call reaches
				  toolCallHandler, sendToolResult:forCallIdentifier:name: answers it with
				  response.item.create, and requestResponse resumes the run once every pending call
				  is answered. Its text reaches textHandler as NFKRealtimeTextKindResponse.
				GPT-Live takes video over WebRTC alone, which needs a libwebrtc build the app
				embeds (NFKWebRTCRuntime).
				webRTCSessionForProvider:apiStyle:apiKey:modelName:runtime:error: makes such a
				session, or returns nil with the reason where no build is found. It takes the same
				calls, with these differences:
				- connect makes the offer and sends it with the session's configuration in POST
				  …/v1/live/sessions {session, transport}. A failure at any step reaches errorHandler
				  and closeHandler. Events travel on a data channel.
				- audio travels on media tracks. appendAudio: queues PCM that goes out at the pace of
				  real time, with silence after its end, and finishInput sends session.close once the
				  queue is out. audioHandler receives 10 ms at a time from the moment the library
				  plays, silence included. libwebrtc resamples to and from inputSampleRate.
				- the samples appended are sent as given. A caller that plays the reply through a
				  speaker near its microphone cancels the echo itself, for example with
				  AVAudioEngine's voice processing.
				- appendVideoPixelBuffer: and appendVideoFrame:mimeType: send a frame as H.264. Of the
				  frames sent before session.started, the newest is kept and sent then.
				- session.closed ends the connection, and closeHandler runs with no error.

				Gemini's Live Interactions (NFKRealtimeAPIStyleGeminiLiveInteractions,
				gemini-live-duplex-1) binds a socket to an interaction:
				- connect with no interactionIdentifier first creates the interaction with POST
				  …/v1beta/interactions {model, store: false, system_instruction, tools,
				  generation_config {speech_config {voice, language}, audio_config.input_stream}},
				  then opens the socket and sends interaction.connect {id}. extraConfiguration merges
				  into the creation body, and its generation_config (thinking_level) into the
				  body's. Calls made before the socket opens are held and sent after
				  interaction.connect, in order. A failed creation reaches errorHandler and
				  closeHandler.
				- connect with an interactionIdentifier attaches to that interaction, which is how a
				  caller reconnects after interaction.requires_reconnection and the close that
				  follows. An apiKey of the form auth_tokens/… is a token minted for one interaction
				  and travels as the auth_token query; it needs interactionIdentifier.
				- appendAudio: sends input.audio.append. Turn-taking is the service's: the caller
				  keeps sending audio, zero PCM in silence every 100 to 500 ms, or inference stalls.
				- appendVideoFrame:mimeType: sends input.video.append, a JPEG at most once a second.
				- sendToolResult:forCallIdentifier:name: sends function_result; updateInstructions:tools:
				  sends interaction.update; finishInput sends interaction.complete. commitAudio,
				  sendText, and requestResponse send nothing. interaction.cancel and
				  interaction.disconnect go through sendEvent:.
				- output.audio.append reaches audioHandler at 24 kHz; a transcript from the user is
				  NFKRealtimeTextKindInputTranscript, or NFKRealtimeTextKindInputTranscriptFinal when
				  final, and one from the model NFKRealtimeTextKindOutputTranscript; function_call reaches toolCallHandler; an
				  interaction.status_update to idle runs turnHandler, and one to failed errorHandler.
				Introduced in InferKit 0.4.0.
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

/*! The language: the spoken language a transcription expects, or the language a translation speaks.
	OpenAI's gpt-live-transcribe and later models read it as the one entry of languages. */
@property (nonatomic, copy, nullable) NSString *language;

/*! Function tools a conversation may call, in the contract's {name, description, parameters} shape.
	A Gemini Live tool may add behavior, NON_BLOCKING or BLOCKING. */
@property (nonatomic, copy, nullable) NSArray<NSDictionary *> *tools;

/*! The sample rate of the audio appendAudio: sends. Each style's default is the rate its service
	expects: 24000 for OpenAI and xAI conversations and for Meta's transcription, 16000 for Gemini Live
	and the other transcription services. */
@property (nonatomic, assign) NSUInteger inputSampleRate;

/*! The sample rate of the audio audioHandler receives: 24000, 48000 (stereo) for live music, or
	inputSampleRate for GPT-Live, whose one audio format covers both directions. */
@property (nonatomic, readonly) NSUInteger outputSampleRate;

/*! The Live Interactions interaction the session attaches to. connect sets it from the interaction it
	creates; set it to attach to an existing one, or to nil to create a new one. Introduced in InferKit
	0.4.0. */
@property (nonatomic, copy, nullable) NSString *interactionIdentifier;

/*! Fields merged into the session's configuration message as the service spells them. */
@property (nonatomic, copy, nullable) NSDictionary<NSString *, id> *extraConfiguration;

/*! The libwebrtc build the session connects through, or nil for a session on a WebSocket.
	webRTCSessionForProvider:apiStyle:apiKey:modelName:runtime:error: sets it. Introduced in InferKit
	0.4.0. */
@property (nonatomic, readonly, strong, nullable) NFKWebRTCRuntime *webRTCRuntime;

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
	@discussion openai serves the four OpenAI styles, GPT-Live among them; xai its conversation,
				transcription, and speech; gemini Live, Live Interactions, and live music; mistral,
				vllm, and meta transcription; together transcription and speech. A provider's
				pinnedCertificateSHA256 sets URLSession to
				NFKRemoteTransport's pinned session for that fingerprint.
*/
+ (nullable instancetype)sessionForProvider:(NFKRemoteProvider *)provider
								   apiStyle:(NFKRealtimeAPIStyle)apiStyle
									 apiKey:(nullable NSString *)apiKey
								  modelName:(nullable NSString *)modelName;

/*!
	@method     webRTCSessionForProvider:apiStyle:apiKey:modelName:runtime:error:
	@abstract   A session that connects over WebRTC, or nil when this process has no libwebrtc or the
				provider does not serve the style over WebRTC.
	@param      provider The provider; openai is the one served.
	@param      apiStyle The protocol; NFKRealtimeAPIStyleOpenAILive is the one served.
	@param      apiKey The key.
	@param      modelName The model, for example gpt-live-1.2.
	@param      runtime The libwebrtc build to use, or nil for the one
				NFKWebRTCRuntime availableRuntimeWithError: finds.
	@param      outError kNFKError_InferenceUnsupported with what is missing.
	@discussion The session never falls back to a WebSocket, which would drop its video. OpenAI advises
				against shipping a project key in an app; a service of the caller's own holds the key and
				stands at endpointURL. Introduced in InferKit 0.4.0.
*/
+ (nullable instancetype)webRTCSessionForProvider:(NFKRemoteProvider *)provider
										 apiStyle:(NFKRealtimeAPIStyle)apiStyle
										   apiKey:(nullable NSString *)apiKey
										modelName:(nullable NSString *)modelName
										  runtime:(nullable NFKWebRTCRuntime *)runtime
											error:(NSError * _Nullable *)outError;

/*! Opens the socket and sends the session's configuration. */
- (void)connect;

/*! Sends a chunk of 16-bit little-endian mono PCM at inputSampleRate. */
- (void)appendAudio:(NSData *)pcm;

/*!
	@abstract   Sends one frame of a camera or screen feed to a Gemini Live, Live Interactions, or
				GPT-Live WebRTC conversation.
	@param      image The frame, encoded as a JPEG or PNG image.
	@param      mimeType The image's MIME type, for example image/jpeg.
	@discussion Gemini reads at most one frame per second. A WebRTC session decodes the image on the
				calling thread and sends nothing for one that does not decode. Every other style sends
				nothing. Introduced in InferKit 0.4.0.
*/
- (void)appendVideoFrame:(NSData *)image mimeType:(NSString *)mimeType;

/*!
	@abstract   Sends one frame of a camera or screen feed to a GPT-Live WebRTC conversation.
	@param      pixelBuffer The frame, upright, in a format the camera or ScreenCaptureKit delivers
				(biplanar 4:2:0 or 32BGRA).
	@discussion Takes frames at the rate the source makes them; libwebrtc encodes them as H.264 and the
				service samples what it reads. A session on a WebSocket sends nothing. Introduced in
				InferKit 0.4.0.
*/
- (void)appendVideoPixelBuffer:(CVPixelBufferRef)pixelBuffer;

/*! Ends an utterance: commits the buffered audio where the service waits for a commit. */
- (void)commitAudio;

/*! Ends the input stream: no more audio (or, for speech, text) follows. */
- (void)finishInput;

/*! Mutes or unmutes a GPT-Live session's input audio. Every other style sends nothing. Introduced in
	InferKit 0.4.0. */
- (void)setInputMuted:(BOOL)muted;

/*!
	@abstract   Adds context to a GPT-Live session while it runs.
	@param      text The content, up to 500 tokens.
	@param      kind What the content is to the model.
	@param      delegationIdentifier The delegation the content belongs to, from a
				session.delegation.created event, or nil for the whole session.
	@discussion Every other style sends nothing. Introduced in InferKit 0.4.0.
*/
- (void)appendContext:(NSString *)text kind:(NFKRealtimeContextKind)kind delegationIdentifier:(nullable NSString *)delegationIdentifier;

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
				- Gemini Live Interactions → an interaction.update that carries the given fields;
				  gemini-live-duplex-1 takes a tools-only update.
				- OpenAI and xAI conversations → a session.update that carries the given fields.
				- GPT-Live → a session.update of the Responses delegation's tools; instructions send
				  nothing.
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
