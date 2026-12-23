//
//  NFKRemoteSpeechBackend.h
//  InferKit
//

#ifndef NFKRemoteSpeechBackend_h
#define NFKRemoteSpeechBackend_h

#import <Foundation/Foundation.h>
#import "NFKInferenceBackend.h"

NS_ASSUME_NONNULL_BEGIN

@class NFKRemoteProvider;

/*!
	@enum       NFKRemoteSpeechAPIStyle
	@abstract   The wire shape of a hosted text-to-speech service.
	@constant   NFKRemoteSpeechAPIStyleOpenAI POST /audio/speech with model, input, voice, and
				response_format, answered with the audio bytes; the shape OpenAI, Groq, Together, and
				OpenRouter serve. Streamed as SSE audio deltas.
	@constant   NFKRemoteSpeechAPIStyleMistral Mistral's /audio/speech: voice_id or a reference clip
				as ref_audio, answered with JSON {audio_data} in base64; streamed as
				speech.audio.delta events.
	@constant   NFKRemoteSpeechAPIStyleXAI xAI's POST /v1/tts: text, voice_id, language, and an
				output_format object, answered with the audio bytes.
	@constant   NFKRemoteSpeechAPIStyleModelStudio Alibaba Model Studio's POST
				/api/v1/services/audio/tts/SpeechSynthesizer, which serves the Qwen-Audio TTS models
				(qwen-audio-3.1-tts-plus and its peers): model, and an input object with text, voice,
				format, sample_rate, and the service's other options. The reply names a URL that
				holds the audio for 24 hours, and the backend fetches it. Streamed as SSE frames whose
				output.audio.data carries base64 audio.
	@constant   NFKRemoteSpeechAPIStyleElevenLabs ElevenLabs' audio routes beside
				/v1/text-to-speech, each answered with the audio bytes in the output_format the query
				names: speech (POST /text-to-speech/{voice_id}), dialogue (/text-to-dialogue), sound
				effects (/sound-generation), music (/music), voice changing
				(/voice-changer/{voice_id}), and audio isolation (/audio-isolation). The request picks
				the route; see the class discussion.
	Introduced in InferKit 0.4.0.
*/
typedef NS_ENUM(NSInteger, NFKRemoteSpeechAPIStyle) {
	NFKRemoteSpeechAPIStyleOpenAI = 0,
	NFKRemoteSpeechAPIStyleMistral,
	NFKRemoteSpeechAPIStyleXAI,
	NFKRemoteSpeechAPIStyleModelStudio,
	NFKRemoteSpeechAPIStyleElevenLabs,
};

/*!
	@class      NFKRemoteVoice
	@abstract   A voice a speech service offers.
	@discussion Introduced in InferKit 0.4.0.
*/
@interface NFKRemoteVoice : NSObject

/*! The identifier a request names the voice by. */
@property (nonatomic, copy, readonly) NSString *identifier;

/*! The display name, or nil when the service gives none. */
@property (nonatomic, copy, readonly, nullable) NSString *name;

/*! The languages the voice speaks, as the service names them. */
@property (nonatomic, copy, readonly) NSArray<NSString *> *languages;

/*! The service's own record of the voice. */
@property (nonatomic, copy, readonly) NSDictionary *raw;

/*! The preview clip the service returned inline with the voice, decoded, or nil. A Gemini voice
	carries a WAV preview when it is designed and when it is looked up by identifier. Introduced in
	InferKit 0.4.0. */
@property (nonatomic, readonly, nullable) NSData *sampleAudioData;

- (instancetype)initWithIdentifier:(NSString *)identifier
							  name:(nullable NSString *)name
						 languages:(NSArray<NSString *> *)languages
							   raw:(NSDictionary *)raw NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;

@end

/*!
	@class      NFKRemoteSpeechBackend
	@abstract   An inference backend that speaks text through a hosted text-to-speech endpoint.
	@discussion The request reads NFKInputPrompt (or the joined content of NFKInputMessages) as the
				text. The contract keys map onto every style:

				- voice → the service's voice field (voice, or voice_id)
				- NFKInputVoiceReference → a reference clip the service clones the voice from
				  (Mistral ref_audio, OpenRouter input_references)
				- NFKParameterSourceLanguage → the language of the text, where the service takes one
				- NFKParameterSampleRate → the output sample rate, where the service takes one

				Every other parameter goes out under its own name (speed, instructions). Model Studio
				takes every option inside its input object, so there the other parameters go into
				input, instructions goes out as instruction, speed as rate, and
				NFKParameterSourceLanguage as the one-element language_hints. The reply
				is written to a file in outputDirectoryURL and returned as an NFKAudioAsset under
				NFKOutputAudio, which is what the on-device NFKMLXSpeechBackend answers with. The
				format defaults to wav, the container that backend writes. Text longer than
				maximumInputLength is spoken in pieces cut at sentence or word ends and the pieces
				joined. streams asks for the service's event stream; the audio received so far rides
				on the job's partialResult under NFKOutputAudio as NSData. A voice is required by
				every service here except the ones that take a reference clip, and there is no
				default: the names differ per provider and change. runInferenceForRequest: blocks;
				run it off the render thread.

				The ElevenLabs style picks its route from the request:

				- an "inputs" parameter (a list of {text, voice_id}) → text to dialogue, with no
				  prompt or voice
				- NFKInputAudio and a voice → the voice changer, which speaks the clip in that voice
				- NFKInputAudio and no voice → audio isolation, which strips the clip's background
				- a model beginning eleven_text_to_sound → sound effects from the prompt, with
				  NFKParameterDurationSeconds as duration_seconds
				- a model beginning music_ → music from the prompt (or a composition_plan parameter),
				  with NFKParameterDurationSeconds as music_length_ms
				- otherwise → text to speech in the voice

				The model goes out as model_id and NFKParameterSourceLanguage as language_code.
				Every other parameter goes out under its own name (voice_settings, audio_effects,
				seed, previous_text, loop, prompt_influence, force_instrumental); a multipart route
				sends a list or dictionary as JSON. The style answers bytes rather than events, so
				streams has no effect on it. Introduced in InferKit 0.3.0.
*/
@interface NFKRemoteSpeechBackend : NSObject <NFKInferenceBackend>

/*! The speech endpoint, for example https://api.openai.com/v1/audio/speech. */
@property (nonatomic, copy, nullable) NSURL *endpointURL;

/*! The wire shape the backend speaks. Defaults to NFKRemoteSpeechAPIStyleOpenAI. Introduced in
	InferKit 0.4.0. */
@property (nonatomic, assign) NFKRemoteSpeechAPIStyle apiStyle;

/*! The bearer token sent as Authorization, when the endpoint needs one. */
@property (nonatomic, copy, nullable) NSString *apiKey;

/*! The model name sent in the request body. */
@property (nonatomic, copy, nullable) NSString *modelName;

/*! The voice sent in the request body. A request parameter named "voice" overrides it. */
@property (nonatomic, copy, nullable) NSString *voice;

/*! Whether a request without a voice or a reference clip is refused before it is sent. Defaults to
	YES, since every hosted speech service here requires one. backendForProvider: sets NO for an
	InferKit server, whose hosted backend chooses its own voice. Introduced in InferKit 0.4.0. */
@property (nonatomic, assign) BOOL requiresVoice;

/*! The container asked for and the file extension written: wav (default), mp3, opus, aac, flac, or
	pcm. The ElevenLabs style sends its own format names: wav → wav_44100, mp3 → mp3_44100_128, pcm →
	pcm_24000, and opus → opus_48000_128, with NFKParameterSampleRate replacing the rate of wav and pcm.
	A name with an underscore (mp3_44100_192, ulaw_8000) goes as written, and the file takes the
	container the bytes begin with. */
@property (nonatomic, copy) NSString *responseFormat;

/*! The longest text one request carries, or 0 for no limit; longer text is spoken in pieces and
	joined. backendForProvider: sets 200 for Groq, whose Orpheus voices refuse more. Introduced in
	InferKit 0.4.0. */
@property (nonatomic, assign) NSUInteger maximumInputLength;

/*! Asks for the service's event stream when the request is submitted as a job. Off by default.
	Introduced in InferKit 0.4.0. */
@property (nonatomic, assign) BOOL streams;

/*! Where the audio files land. Defaults to an InferKit directory under the temporary directory. */
@property (nonatomic, copy, nullable) NSURL *outputDirectoryURL;

/*! The request timeout in seconds. Defaults to 120. */
@property (nonatomic, assign) NSTimeInterval timeout;

/*! The session used for the call. Defaults to the shared session. */
@property (nonatomic, strong) NSURLSession *session;

+ (instancetype)backendWithEndpointURL:(nullable NSURL *)endpointURL;

/*!
	@method     backendForProvider:apiKey:modelName:voice:
	@abstract   A backend pointed at the provider's speech endpoint in its style, or nil for a
				provider that serves none.
	@discussion openai, groq, together, openrouter, and inferkit take the OpenAI style; mistral its
				own; xai its /v1/tts; modelstudio its SpeechSynthesizer path on the preset's host;
				elevenlabs its own style at /v1/text-to-speech.
				anthropic, gemini (its OpenAI layer has no audio path), deepseek, typesafe, and the local
				runners return nil.
*/
+ (nullable instancetype)backendForProvider:(NFKRemoteProvider *)provider
									 apiKey:(nullable NSString *)apiKey
								  modelName:(nullable NSString *)modelName
									  voice:(nullable NSString *)voice;

/*! Runs the request as a job: streamed when streams is set and the style streams, and otherwise the
	blocking call on a background queue. Introduced in InferKit 0.4.0. */
- (NFKInferenceJob *)submitInferenceJobForRequest:(NFKInferenceRequest *)request;

/*!
	@method     availableVoicesWithError:
	@abstract   The voices the backend's model speaks in, blocking where the service lists them.
	@discussion xai (GET /v1/tts/voices), mistral (GET /v1/audio/voices), together
				(GET /v1/voices for modelName), and elevenlabs (GET /v2/voices, every page) list
				theirs. OpenAI, Groq, and Model Studio serve no list, so the answer is
				documentedVoices, without a request. A model with neither answers
				kNFKError_InferenceUnsupported. Introduced in InferKit 0.4.0.
*/
- (nullable NSArray<NFKRemoteVoice *> *)availableVoicesWithError:(NSError * _Nullable *)error;

/*!
	@property   documentedVoices
	@abstract   The voices the service's documentation lists for modelName, or nil.
	@discussion The sets are OpenAI's (gpt-4o-mini-tts, tts-1, tts-1-hd), Groq's (the English and Saudi
				Arabic Orpheus models), and Model Studio's (the Qwen-Audio 3.0 and 3.1 TTS models), as
				published on 2026-12-22. They hold for a dated snapshot of the same model. A service may
				change its set after that date, and it checks the voice a request names. Each voice's raw
				record has voice, name, languages, and, where the documentation states it, gender.

				- a Model Studio endpoint outside Beijing → the voices the Singapore region speaks
				- a Model Studio 3.0 model → its system voices, without the 500 basic voices the service
				  publishes as a spreadsheet
				- a service that lists its own voices, another host, or another model → nil

				Introduced in InferKit 0.4.0.
*/
@property (nonatomic, readonly, nullable) NSArray<NFKRemoteVoice *> *documentedVoices;

/*! The transport seam. The default delegates to NFKRemoteTransport; a test overrides it. */
- (nullable NSData *)sendRequest:(NSURLRequest *)request
						response:(NSHTTPURLResponse * _Nullable * _Nullable)outResponse
						   error:(NSError * _Nullable *)outError;

/*! The transport seam for the streamed form; the default delegates to NFKRemoteTransport and
	returns the block that cancels the request. Introduced in InferKit 0.4.0. */
- (void (^ NS_SWIFT_SENDABLE)(void))streamRequest:(NSURLRequest *)request
					lineHandler:(void (^ NS_SWIFT_SENDABLE)(NSString *line))lineHandler
			  completionHandler:(void (^ NS_SWIFT_SENDABLE)(NSHTTPURLResponse * _Nullable response,
										  NSData * _Nullable errorBody,
										  NSError * _Nullable error))completionHandler;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKRemoteSpeechBackend_h */
