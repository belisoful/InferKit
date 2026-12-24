//
//  NFKRemoteSpeechBackend.m
//  InferKit
//

#import <InferKit/NFKRemoteSpeechBackend.h>
#import <InferKit/NFKRemoteProvider.h>
#import <InferKit/NFKRemoteTransport.h>
#import <InferKit/NFKInferenceRequest.h>
#import <InferKit/NFKInferenceResult.h>
#import <InferKit/NFKInferenceJob.h>
#import <InferKit/NFKInferenceKeys.h>
#import <InferKit/NFKAudioAsset.h>
#import <InferKit/NFKErrors.h>
#import "NFKRemoteDocumentedVoices.h"
#import "NFKRemoteTransportPrivate.h"
#import "NFKJobGuard.h"

/*! The contract keys this backend translates; every other parameter goes out under its own name. */
static NSSet<NSString *> *NFKSpeechMappedParameters(void)
{
	static NSSet<NSString *> *mapped;
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		mapped = [NSSet setWithArray:@[ NFKParameterSourceLanguage, NFKParameterSampleRate ]];
	});
	return mapped;
}

/*! The name Model Studio gives a parameter inside its input object: instructions → instruction and
	speed → rate; every other name as given. */
static NSString *NFKModelStudioSpeechOptionName(NSString *key)
{
	static NSDictionary<NSString *, NSString *> *names;
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		names = @{ @"instructions": @"instruction", @"speed": @"rate" };
	});
	return names[key] ?: key;
}

/*! The chunk with the given four-character id in a RIFF file, as its range, or NSNotFound. A data
	chunk whose declared size runs past the file (a streamed WAV) ends at the file's end. */
static NSRange NFKSpeechWAVChunk(NSData *wav, const char *identifier)
{
	const uint8_t *bytes = wav.bytes;
	NSUInteger offset = 12;
	while (wav.length >= 12 && offset + 8 <= wav.length) {
		uint32_t size = (uint32_t)bytes[offset + 4] | ((uint32_t)bytes[offset + 5] << 8)
			| ((uint32_t)bytes[offset + 6] << 16) | ((uint32_t)bytes[offset + 7] << 24);
		NSUInteger start = offset + 8;
		NSUInteger length = MIN((NSUInteger)size, wav.length - start);
		if (memcmp(bytes + offset, identifier, 4) == 0) {
			return NSMakeRange(start, length);
		}
		offset = start + length + (length % 2);
	}
	return NSMakeRange(NSNotFound, 0);
}

static void NFKSpeechAppendUInt32(NSMutableData *data, uint32_t value)
{
	uint8_t bytes[4] = { (uint8_t)value, (uint8_t)(value >> 8), (uint8_t)(value >> 16), (uint8_t)(value >> 24) };
	[data appendBytes:bytes length:4];
}

/*! The routes the ElevenLabs style reaches. */
typedef NS_ENUM(NSInteger, NFKElevenLabsOperation) {
	NFKElevenLabsOperationSpeech,
	NFKElevenLabsOperationDialogue,
	NFKElevenLabsOperationSoundEffect,
	NFKElevenLabsOperationMusic,
	NFKElevenLabsOperationVoiceChange,
	NFKElevenLabsOperationIsolation,
};

/*! The ElevenLabs output_format for a container name, with the sample rate where the format takes one.
	A name that already carries an underscore is ElevenLabs' own and goes as written. */
static NSString *NFKElevenLabsOutputFormat(NSString *format, id _Nullable sampleRate)
{
	if ([format containsString:@"_"]) {
		return format;
	}
	NSString *rate = [sampleRate isKindOfClass:NSNumber.class] ? [sampleRate stringValue] : nil;
	NSString *lowered = format.lowercaseString;
	if ([lowered isEqualToString:@"wav"]) {
		return [@"wav_" stringByAppendingString:rate ?: @"44100"];
	}
	if ([lowered isEqualToString:@"pcm"]) {
		return [@"pcm_" stringByAppendingString:rate ?: @"24000"];
	}
	NSDictionary<NSString *, NSString *> *names = @{ @"mp3": @"mp3_44100_128", @"opus": @"opus_48000_128",
													 @"ulaw": @"ulaw_8000", @"alaw": @"alaw_8000" };
	return names[lowered] ?: format;
}

/*! The file extension for audio bytes: the container they begin with, or the format name's first part. */
static NSString *NFKElevenLabsExtension(NSData *audio, NSString *format)
{
	const uint8_t *bytes = audio.bytes;
	if (audio.length >= 4 && memcmp(bytes, "RIFF", 4) == 0) {
		return @"wav";
	}
	if (audio.length >= 4 && memcmp(bytes, "OggS", 4) == 0) {
		return @"opus";
	}
	if ((audio.length >= 3 && memcmp(bytes, "ID3", 3) == 0) || (audio.length >= 2 && bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0)) {
		return @"mp3";
	}
	return [format componentsSeparatedByString:@"_"].firstObject.lowercaseString ?: @"pcm";
}

/*! A multipart field's text: a list or dictionary as JSON, a Boolean as true or false. */
static NSString *NFKElevenLabsFieldValue(id value)
{
	if ([value isKindOfClass:NSArray.class] || [value isKindOfClass:NSDictionary.class]) {
		NSData *json = [NSJSONSerialization isValidJSONObject:value] ? [NSJSONSerialization dataWithJSONObject:value options:0 error:NULL] : nil;
		return json != nil ? [[NSString alloc] initWithData:json encoding:NSUTF8StringEncoding] : @"";
	}
	if ([value isKindOfClass:NSNumber.class] && CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID()) {
		return [value boolValue] ? @"true" : @"false";
	}
	return [value description];
}

@implementation NFKRemoteVoice

- (instancetype)initWithIdentifier:(NSString *)identifier
							  name:(nullable NSString *)name
						 languages:(NSArray<NSString *> *)languages
							   raw:(NSDictionary *)raw
{
	self = [super init];
	if (self != nil) {
		_identifier = [identifier copy];
		_name = [name copy];
		_languages = [languages copy];
		_raw = [raw copy];
	}
	return self;
}

- (nullable NSData *)sampleAudioData
{
	NSDictionary *sample = [self.raw[@"sample_audio"] isKindOfClass:NSDictionary.class] ? self.raw[@"sample_audio"] : nil;
	NSString *encoded = [sample[@"data"] isKindOfClass:NSString.class] ? sample[@"data"] : nil;
	return encoded == nil ? nil : [[NSData alloc] initWithBase64EncodedString:encoded options:0];
}

@end

/*! What a streamed reply assembles into: the decoded audio so far, and the data lines of the event
	being read. */
@interface NFKSpeechStreamState : NSObject
@property (nonatomic, strong) NSMutableData *audio;
@property (nonatomic, strong) NSMutableString *pendingEvent;
@property (nonatomic, assign) BOOL finished;
/*! The failure an event reported, which ends the reading. */
@property (nonatomic, strong, nullable) NSError *failure;
@end

@implementation NFKSpeechStreamState
@end

@implementation NFKRemoteSpeechBackend

@synthesize session = _session;

+ (instancetype)backendWithEndpointURL:(nullable NSURL *)endpointURL
{
	NFKRemoteSpeechBackend *backend = [[self alloc] init];
	backend.endpointURL = endpointURL;
	return backend;
}

+ (nullable instancetype)backendForProvider:(NFKRemoteProvider *)provider
									 apiKey:(nullable NSString *)apiKey
								  modelName:(nullable NSString *)modelName
									  voice:(nullable NSString *)voice
{
	NSString *identifier = provider.identifier;
	NFKRemoteSpeechBackend *backend = nil;
	if ([@[ @"openai", @"groq", @"together", @"openrouter", @"inferkit" ] containsObject:identifier]) {
		backend = [self backendWithEndpointURL:[provider URLForPath:@"audio/speech"]];
		backend.maximumInputLength = [identifier isEqualToString:@"groq"] ? 200 : 0;
		backend.requiresVoice = ![identifier isEqualToString:@"inferkit"];
	} else if ([identifier isEqualToString:@"mistral"]) {
		backend = [self backendWithEndpointURL:[provider URLForPath:@"audio/speech"]];
		backend.apiStyle = NFKRemoteSpeechAPIStyleMistral;
	} else if ([identifier isEqualToString:@"xai"]) {
		backend = [self backendWithEndpointURL:[provider URLForPath:@"tts"]];
		backend.apiStyle = NFKRemoteSpeechAPIStyleXAI;
	} else if ([identifier isEqualToString:@"elevenlabs"]) {
		backend = [self backendWithEndpointURL:[provider URLForPath:@"text-to-speech"]];
		backend.apiStyle = NFKRemoteSpeechAPIStyleElevenLabs;
	} else if ([identifier isEqualToString:@"modelstudio"]) {
		// The native route sits at the host's root, beside the OpenAI-compatible base.
		backend = [self backendWithEndpointURL:[NSURL URLWithString:@"/api/v1/services/audio/tts/SpeechSynthesizer"
													  relativeToURL:provider.baseURL].absoluteURL];
		backend.apiStyle = NFKRemoteSpeechAPIStyleModelStudio;
	}
	NSURLSession *pinned = NFKRemotePinnedSessionForProvider(provider);
	if (pinned != nil) {
		backend.session = pinned;
	}
	backend.apiKey = apiKey;
	backend.modelName = modelName;
	backend.voice = voice;
	return backend;
}

- (instancetype)init
{
	self = [super init];
	if (self != nil) {
		_responseFormat = @"wav";
		_timeout = 120.0;
		_requiresVoice = YES;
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
	return @"remote-speech";
}

// A reference clip goes out on the OpenAI and Mistral styles alone, and ElevenLabs takes audio for its
// voice changer and audio isolation.
- (NSSet<NSString *> *)supportedInputKeys
{
	NSMutableSet<NSString *> *keys = [NSMutableSet setWithArray:@[ NFKInputPrompt, NFKInputMessages ]];
	switch (self.apiStyle) {
		case NFKRemoteSpeechAPIStyleOpenAI:
		case NFKRemoteSpeechAPIStyleMistral:
			[keys addObject:NFKInputVoiceReference];
			break;
		case NFKRemoteSpeechAPIStyleElevenLabs:
			[keys addObject:NFKInputAudio];
			break;
		case NFKRemoteSpeechAPIStyleXAI:
		case NFKRemoteSpeechAPIStyleModelStudio:
			break;
	}
	return keys;
}

// ElevenLabs' sound effect and music models take a duration where its speech models take a language.
- (NSSet<NSString *> *)supportedParameterKeys
{
	switch (self.apiStyle) {
		case NFKRemoteSpeechAPIStyleOpenAI:
		case NFKRemoteSpeechAPIStyleXAI:
		case NFKRemoteSpeechAPIStyleModelStudio:
			break;
		case NFKRemoteSpeechAPIStyleMistral:
			return [NSSet setWithObject:NFKParameterVoice];
		case NFKRemoteSpeechAPIStyleElevenLabs:
			if (self.elevenLabsModelOperation != NFKElevenLabsOperationSpeech) {
				return [NSSet setWithArray:@[ NFKParameterVoice, NFKParameterSampleRate, NFKParameterDurationSeconds ]];
			}
			break;
	}
	return [NSSet setWithArray:@[ NFKParameterVoice, NFKParameterSourceLanguage, NFKParameterSampleRate ]];
}

- (NSSet<NSString *> *)supportedOutputKeys
{
	return [NSSet setWithObject:NFKOutputAudio];
}

- (nullable NFKInferenceResult *)runInferenceForRequest:(NFKInferenceRequest *)request
												  error:(NSError * _Nullable *)outError
{
	NSString *text = [self textForRequest:request];
	if (![self validateRequest:request text:text error:outError]) {
		return nil;
	}
	if (self.apiStyle == NFKRemoteSpeechAPIStyleElevenLabs) {
		NSData *audio = [self audioForText:text ?: @"" request:request error:outError];
		if (audio == nil) {
			return nil;
		}
		return [self resultForAudio:audio format:NFKElevenLabsExtension(audio, [self formatForRequest:request]) error:outError];
	}
	NSMutableData *joined = [NSMutableData data];
	NSMutableArray<NSData *> *pieces = [NSMutableArray array];
	for (NSString *piece in [self piecesOfText:text]) {
		NSData *audio = [self audioForText:piece request:request error:outError];
		if (audio == nil) {
			return nil;
		}
		[pieces addObject:audio];
	}
	NSString *format = [self formatForRequest:request];
	[joined appendData:[self joinedAudio:pieces format:format]];
	return [self resultForAudio:joined format:format error:outError];
}

- (NFKInferenceJob *)submitInferenceJobForRequest:(NFKInferenceRequest *)request
{
	NFKInferenceJob *job = [[NFKInferenceJob alloc] init];
	NSString *text = [self textForRequest:request];
	BOOL streamable = self.streams && self.apiStyle != NFKRemoteSpeechAPIStyleXAI && self.apiStyle != NFKRemoteSpeechAPIStyleElevenLabs
		&& (self.maximumInputLength == 0 || text.length <= self.maximumInputLength);
	if (!streamable) {
		NFKJobDispatchGuarded(job, ^{
			if (job.status == NFKInferenceJobStatusCancelled) {
				return;
			}
			[job reportProgress:-1.0];
			NSError *error = nil;
			NFKInferenceResult *result = [self runInferenceForRequest:request error:&error];
			if (result != nil) {
				[job finishWithResult:result];
			} else {
				[job finishWithError:error ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"the speech call failed"]];
			}
		});
		return job;
	}
	NSError *error = nil;
	if (![self validateRequest:request text:text error:&error]) {
		[job finishWithError:error ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"the speech call failed"]];
		return job;
	}
	NSMutableURLRequest *urlRequest = [self urlRequestForText:text request:request streaming:YES error:&error];
	if (urlRequest == nil) {
		[job finishWithError:error ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"the speech call failed"]];
		return job;
	}
	[job reportProgress:-1.0];
	NFKSpeechStreamState *state = [[NFKSpeechStreamState alloc] init];
	state.audio = [NSMutableData data];
	state.pendingEvent = [NSMutableString string];
	NSString *format = [self formatForRequest:request];
	void (^cancel)(void) = [self streamRequest:urlRequest lineHandler:^(NSString *line) {
		if (state.finished || state.failure != nil) {
			return;
		}
		if (line.length == 0) {
			[state.pendingEvent setString:@""];
			return;
		}
		NSString *payload = [NFKRemoteTransport SSEDataForLine:line];
		if (payload == nil) {
			return;
		}
		// One event may span several data lines (Model Studio's do), so the lines join until they parse.
		if (state.pendingEvent.length > 0) {
			[state.pendingEvent appendString:@"\n"];
		}
		[state.pendingEvent appendString:payload];
		id event = [NSJSONSerialization JSONObjectWithData:[state.pendingEvent dataUsingEncoding:NSUTF8StringEncoding] options:0 error:NULL];
		if (event == nil) {
			return;
		}
		[state.pendingEvent setString:@""];
		if (![event isKindOfClass:NSDictionary.class]) {
			return;
		}
		state.failure = [self failureInStreamEvent:event];
		NSData *chunk = state.failure == nil ? [self audioInStreamEvent:event] : nil;
		if (chunk.length > 0) {
			[state.audio appendData:chunk];
			[job reportProgress:-1.0 partialResult:[NFKInferenceResult resultWithOutputs:@{ NFKOutputAudio: [state.audio copy] }]];
		}
	} completionHandler:^(NSHTTPURLResponse * _Nullable response, NSData * _Nullable errorBody, NSError * _Nullable streamError) {
		NFKJobRunGuarded(job, ^{
			if (state.finished || job.status == NFKInferenceJobStatusCancelled) {
				return;
			}
			state.finished = YES;
			NSError *failure = state.failure ?: streamError ?: [NFKRemoteTransport errorForResponse:response data:errorBody];
			NFKInferenceResult *result = failure == nil ? [self resultForAudio:state.audio format:format error:&failure] : nil;
			if (result != nil) {
				[job finishWithResult:result];
			} else {
				[job finishWithError:failure ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"the speech call failed"]];
			}
		});
	}];
	job.cancellationHandler = cancel;
	return job;
}

#pragma mark Request

- (BOOL)validateRequest:(NFKInferenceRequest *)request text:(nullable NSString *)text error:(NSError * _Nullable *)outError
{
	if (self.endpointURL == nil) {
		return [self failWithCode:kNFKError_InferenceNotReady reason:@"no endpoint URL is set" error:outError] != nil;
	}
	if (self.apiStyle == NFKRemoteSpeechAPIStyleElevenLabs) {
		return [self validateElevenLabsRequest:request text:text error:outError];
	}
	if (text == nil) {
		return [self failWithCode:kNFKError_InferenceMissingInput
						   reason:@"the request carries neither a prompt nor messages" error:outError] != nil;
	}
	if ([self.supportedInputKeys containsObject:NFKInputVoiceReference] && [request inputForKey:NFKInputVoiceReference] != nil
		&& [self referenceClipForRequest:request] == nil) {
		return [self failWithCode:kNFKError_InferenceMissingInput
						   reason:@"the clip under NFKInputVoiceReference is not NSData or a readable NFKAudioAsset" error:outError] != nil;
	}
	BOOL hasVoice = [self voiceForRequest:request].length > 0;
	BOOL hasReference = [self referenceClipForRequest:request] != nil;
	if (!hasVoice && !hasReference && self.requiresVoice && self.apiStyle != NFKRemoteSpeechAPIStyleXAI) {
		return [self failWithCode:kNFKError_InferenceNotReady
						   reason:@"no voice is set; every speech service here requires one or a reference clip" error:outError] != nil;
	}
	return YES;
}

- (nullable NSString *)voiceForRequest:(NFKInferenceRequest *)request
{
	id voice = request.parameters[NFKParameterVoice] ?: request.parameters[@"voice_id"];
	if ([voice isKindOfClass:NSString.class] && [voice length] > 0) {
		return voice;
	}
	return self.voice;
}

- (NSString *)formatForRequest:(NFKInferenceRequest *)request
{
	id format = request.parameters[@"response_format"];
	return [format isKindOfClass:NSString.class] && [format length] > 0 ? format : self.responseFormat;
}

- (nullable NSData *)referenceClipForRequest:(NFKInferenceRequest *)request
{
	return [self fileDataForClip:[request inputForKey:NFKInputVoiceReference]];
}

/*! The bytes of a clip's audio file: NSData as given, a file clip's local file, or a clip held in memory
	as a WAV file. Nil for anything else. */
- (nullable NSData *)fileDataForClip:(nullable id)clip
{
	if ([clip isKindOfClass:NSData.class]) {
		return clip;
	}
	NFKAudioAsset *asset = [clip isKindOfClass:NFKAudioAsset.class] ? clip : nil;
	return asset.PCMData != nil || asset.fileURL.isFileURL ? [asset fileDataWithError:NULL] : nil;
}

- (NSDictionary<NSString *, id> *)bodyForText:(NSString *)text request:(NFKInferenceRequest *)request streaming:(BOOL)streaming
{
	NSMutableDictionary<NSString *, id> *body = [NSMutableDictionary dictionary];
	NSDictionary *parameters = request.parameters;
	NSString *voice = [self voiceForRequest:request];
	NSString *format = [self formatForRequest:request];
	NSData *reference = [self referenceClipForRequest:request];
	NSMutableDictionary<NSString *, id> *options = body;
	switch (self.apiStyle) {
		case NFKRemoteSpeechAPIStyleOpenAI:
			body[@"input"] = text;
			body[@"voice"] = voice;
			body[@"response_format"] = format;
			body[@"language"] = parameters[NFKParameterSourceLanguage];
			body[@"sample_rate"] = parameters[NFKParameterSampleRate];
			if (reference != nil) {
				body[@"input_references"] = @[ @{ @"type": @"input_audio",
												  @"input_audio": @{ @"data": [reference base64EncodedStringWithOptions:0] } } ];
			}
			if (streaming) {
				body[@"stream_format"] = @"sse";
				body[@"stream"] = @YES;
			}
			break;
		case NFKRemoteSpeechAPIStyleMistral:
			body[@"input"] = text;
			body[@"voice_id"] = voice;
			body[@"response_format"] = format;
			if (reference != nil) {
				body[@"ref_audio"] = [reference base64EncodedStringWithOptions:0];
			}
			if (streaming) {
				body[@"stream"] = @YES;
			}
			break;
		case NFKRemoteSpeechAPIStyleModelStudio: {
			NSMutableDictionary<NSString *, id> *input = [NSMutableDictionary dictionary];
			input[@"text"] = text;
			input[@"voice"] = voice;
			input[@"format"] = format;
			input[@"sample_rate"] = parameters[NFKParameterSampleRate];
			id language = parameters[NFKParameterSourceLanguage];
			input[@"language_hints"] = language != nil ? @[ language ] : nil;
			body[@"input"] = input;
			options = input;
			break;
		}
		case NFKRemoteSpeechAPIStyleElevenLabs:
			return [self elevenLabsBodyForText:text request:request operation:[self elevenLabsOperationForRequest:request]];
		case NFKRemoteSpeechAPIStyleXAI: {
			body[@"text"] = text;
			body[@"voice_id"] = voice;
			body[@"language"] = parameters[NFKParameterSourceLanguage] ?: @"auto";
			NSMutableDictionary *output = [NSMutableDictionary dictionaryWithObject:format forKey:@"codec"];
			output[@"sample_rate"] = parameters[NFKParameterSampleRate];
			body[@"output_format"] = output;
			break;
		}
	}
	if (self.modelName.length > 0) {
		body[@"model"] = self.modelName;
	}
	NSSet<NSString *> *mapped = NFKSpeechMappedParameters();
	for (NSString *key in parameters) {
		if (![mapped containsObject:key] && ![key isEqualToString:NFKParameterVoice] && ![key isEqualToString:@"response_format"]) {
			NSString *name = self.apiStyle == NFKRemoteSpeechAPIStyleModelStudio ? NFKModelStudioSpeechOptionName(key) : key;
			options[name] = parameters[key];
		}
	}
	return body;
}

- (nullable NSMutableURLRequest *)urlRequestForText:(NSString *)text
											request:(NFKInferenceRequest *)request
										  streaming:(BOOL)streaming
											  error:(NSError * _Nullable *)outError
{
	if (self.apiStyle == NFKRemoteSpeechAPIStyleElevenLabs) {
		return [self elevenLabsURLRequestForText:text request:request error:outError];
	}
	NSData *payload = [NFKRemoteTransport JSONDataWithObject:[self bodyForText:text request:request streaming:streaming] error:outError];
	if (payload == nil) {
		return nil;
	}
	NSMutableURLRequest *urlRequest = [NSMutableURLRequest requestWithURL:self.endpointURL];
	urlRequest.HTTPMethod = @"POST";
	urlRequest.timeoutInterval = self.timeout;
	urlRequest.HTTPBody = payload;
	[urlRequest setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
	if (streaming) {
		[urlRequest setValue:@"text/event-stream" forHTTPHeaderField:@"Accept"];
	}
	if (streaming && self.apiStyle == NFKRemoteSpeechAPIStyleModelStudio) {
		[urlRequest setValue:@"enable" forHTTPHeaderField:@"X-DashScope-SSE"];
	}
	[NFKRemoteTransport authorizeRequest:urlRequest apiKey:self.apiKey style:NFKRemoteAPIStyleOpenAIChat];
	return urlRequest;
}

// Mistral answers with the audio in base64 inside JSON, Model Studio with a URL that holds it; the
// other styles answer with the bytes.
- (nullable NSData *)audioForText:(NSString *)text request:(NFKInferenceRequest *)request error:(NSError * _Nullable *)outError
{
	NSMutableURLRequest *urlRequest = [self urlRequestForText:text request:request streaming:NO error:outError];
	if (urlRequest == nil) {
		return nil;
	}
	NSHTTPURLResponse *response = nil;
	NSError *sendError = nil;
	NSData *reply = [self sendRequest:urlRequest response:&response error:&sendError];
	if (reply == nil) {
		if (outError != NULL) { *outError = sendError; }
		return nil;
	}
	NSError *statusError = [NFKRemoteTransport errorForResponse:response data:reply];
	if (statusError != nil) {
		if (outError != NULL) { *outError = statusError; }
		return nil;
	}
	if (self.apiStyle == NFKRemoteSpeechAPIStyleMistral) {
		id body = [NSJSONSerialization JSONObjectWithData:reply options:0 error:NULL];
		NSString *encoded = [body isKindOfClass:NSDictionary.class] ? body[@"audio_data"] : nil;
		reply = [encoded isKindOfClass:NSString.class]
			? [[NSData alloc] initWithBase64EncodedString:encoded options:NSDataBase64DecodingIgnoreUnknownCharacters] : nil;
	}
	if (self.apiStyle == NFKRemoteSpeechAPIStyleModelStudio) {
		reply = [self modelStudioAudioInReply:reply error:outError];
		if (reply == nil) {
			return nil;
		}
	}
	if (reply.length == 0) {
		[self failWithCode:kNFKError_InferenceBackendFailure reason:@"the endpoint returned no audio" error:outError];
		return nil;
	}
	return reply;
}

// The reply's output.audio carries the audio inline as base64 data or, when data is empty, at a
// URL the service signs. The URL is fetched without the API key, which belongs to the service's host.
- (nullable NSData *)modelStudioAudioInReply:(NSData *)reply error:(NSError * _Nullable *)outError
{
	id body = [NSJSONSerialization JSONObjectWithData:reply options:0 error:NULL];
	NSDictionary *output = [body isKindOfClass:NSDictionary.class] && [body[@"output"] isKindOfClass:NSDictionary.class] ? body[@"output"] : nil;
	NSDictionary *audio = [output[@"audio"] isKindOfClass:NSDictionary.class] ? output[@"audio"] : nil;
	NSString *encoded = [audio[@"data"] isKindOfClass:NSString.class] ? audio[@"data"] : nil;
	if (encoded.length > 0) {
		NSData *decoded = [[NSData alloc] initWithBase64EncodedString:encoded options:NSDataBase64DecodingIgnoreUnknownCharacters];
		if (decoded.length == 0) {
			[self failWithCode:kNFKError_InferenceBackendFailure reason:@"the audio is not base64" error:outError];
			return nil;
		}
		return decoded;
	}
	NSURL *url = [audio[@"url"] isKindOfClass:NSString.class] ? [NSURL URLWithString:audio[@"url"]] : nil;
	if (![@[ @"https", @"http" ] containsObject:url.scheme.lowercaseString ?: @""]) {
		[self failWithCode:kNFKError_InferenceBackendFailure reason:@"the reply names no audio" error:outError];
		return nil;
	}
	NSMutableURLRequest *fetch = [NSMutableURLRequest requestWithURL:url];
	fetch.timeoutInterval = self.timeout;
	NSHTTPURLResponse *response = nil;
	NSError *sendError = nil;
	NSData *data = [self sendRequest:fetch response:&response error:&sendError];
	NSError *failure = data == nil ? sendError : [NFKRemoteTransport errorForResponse:response data:data];
	if (failure != nil) {
		if (outError != NULL) { *outError = failure; }
		return nil;
	}
	return data;
}

/*! The failure an event reports, or nil: an error object or string, a type of error, or Model Studio's
	frame of a code and a message with no output. */
- (nullable NSError *)failureInStreamEvent:(NSDictionary *)event
{
	id error = event[@"error"];
	BOOL carriesError = [error isKindOfClass:NSDictionary.class] || ([error isKindOfClass:NSString.class] && [error length] > 0);
	BOOL carriesCode = self.apiStyle == NFKRemoteSpeechAPIStyleModelStudio && [event[@"code"] isKindOfClass:NSString.class]
		&& [event[@"code"] length] > 0 && ![event[@"output"] isKindOfClass:NSDictionary.class];
	if (!carriesError && !carriesCode && ![event[@"type"] isEqual:@"error"]) {
		return nil;
	}
	id message = [error isKindOfClass:NSDictionary.class] ? error[@"message"] : [error isKindOfClass:NSString.class] ? error : event[@"message"];
	return [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure
									  reason:[message isKindOfClass:NSString.class] ? message : @"the service reported an error during the stream"];
}

// OpenAI's speech.audio.delta carries audio, Together's audio.tts.chunk b64, Mistral's
// speech.audio.delta audio_data, and Model Studio's frames output.audio.data.
- (nullable NSData *)audioInStreamEvent:(NSDictionary *)event
{
	NSDictionary *output = [event[@"output"] isKindOfClass:NSDictionary.class] ? event[@"output"] : nil;
	NSDictionary *audio = [output[@"audio"] isKindOfClass:NSDictionary.class] ? output[@"audio"] : nil;
	if ([audio[@"data"] isKindOfClass:NSString.class]) {
		return [[NSData alloc] initWithBase64EncodedString:audio[@"data"] options:NSDataBase64DecodingIgnoreUnknownCharacters];
	}
	for (NSString *key in @[ @"audio", @"b64", @"audio_data" ]) {
		if ([event[key] isKindOfClass:NSString.class]) {
			return [[NSData alloc] initWithBase64EncodedString:event[key] options:NSDataBase64DecodingIgnoreUnknownCharacters];
		}
	}
	return nil;
}

#pragma mark ElevenLabs

- (NFKElevenLabsOperation)elevenLabsOperationForRequest:(NFKInferenceRequest *)request
{
	if ([request.parameters[@"inputs"] isKindOfClass:NSArray.class]) {
		return NFKElevenLabsOperationDialogue;
	}
	if ([request inputForKey:NFKInputAudio] != nil) {
		return [self voiceForRequest:request].length > 0 ? NFKElevenLabsOperationVoiceChange : NFKElevenLabsOperationIsolation;
	}
	return self.elevenLabsModelOperation;
}

/*! The route the model's own name picks, for a request that carries text. */
- (NFKElevenLabsOperation)elevenLabsModelOperation
{
	if ([self.modelName hasPrefix:@"eleven_text_to_sound"]) {
		return NFKElevenLabsOperationSoundEffect;
	}
	if ([self.modelName hasPrefix:@"music_"]) {
		return NFKElevenLabsOperationMusic;
	}
	return NFKElevenLabsOperationSpeech;
}

- (BOOL)validateElevenLabsRequest:(NFKInferenceRequest *)request text:(nullable NSString *)text error:(NSError * _Nullable *)outError
{
	switch ([self elevenLabsOperationForRequest:request]) {
		case NFKElevenLabsOperationDialogue:
			return YES;
		case NFKElevenLabsOperationVoiceChange:
		case NFKElevenLabsOperationIsolation:
			if ([self audioInputForRequest:request] == nil) {
				return [self failWithCode:kNFKError_InferenceMissingInput
								   reason:@"the audio under NFKInputAudio is not NSData or a readable NFKAudioAsset" error:outError] != nil;
			}
			return YES;
		case NFKElevenLabsOperationMusic:
			if (text == nil && request.parameters[@"composition_plan"] == nil) {
				return [self failWithCode:kNFKError_InferenceMissingInput
								   reason:@"the request carries neither a prompt nor a composition_plan" error:outError] != nil;
			}
			return YES;
		case NFKElevenLabsOperationSoundEffect:
		case NFKElevenLabsOperationSpeech:
			break;
	}
	if (text == nil) {
		return [self failWithCode:kNFKError_InferenceMissingInput
						   reason:@"the request carries neither a prompt nor messages" error:outError] != nil;
	}
	if ([self elevenLabsOperationForRequest:request] == NFKElevenLabsOperationSpeech && [self voiceForRequest:request].length == 0) {
		return [self failWithCode:kNFKError_InferenceNotReady reason:@"no voice is set; ElevenLabs speaks in a voice_id" error:outError] != nil;
	}
	return YES;
}

- (nullable NSData *)audioInputForRequest:(NFKInferenceRequest *)request
{
	return [self fileDataForClip:[request inputForKey:NFKInputAudio]];
}

- (NSString *)audioFilenameForRequest:(NFKInferenceRequest *)request
{
	id audio = [request inputForKey:NFKInputAudio];
	NSString *name = [audio isKindOfClass:NFKAudioAsset.class] ? [(NFKAudioAsset *)audio fileURL].lastPathComponent : nil;
	return name.length > 0 ? name : @"audio.wav";
}

/*! The route's URL below the API root: the text-to-speech endpoint's parent. */
- (NSURL *)elevenLabsURLForOperation:(NFKElevenLabsOperation)operation request:(NFKInferenceRequest *)request
{
	NSURL *root = self.endpointURL.URLByDeletingLastPathComponent;
	NSString *voice = [self voiceForRequest:request] ?: @"";
	switch (operation) {
		case NFKElevenLabsOperationSpeech:
			return [self.endpointURL URLByAppendingPathComponent:voice];
		case NFKElevenLabsOperationDialogue:
			return [root URLByAppendingPathComponent:@"text-to-dialogue"];
		case NFKElevenLabsOperationSoundEffect:
			return [root URLByAppendingPathComponent:@"sound-generation"];
		case NFKElevenLabsOperationMusic:
			return [root URLByAppendingPathComponent:@"music"];
		case NFKElevenLabsOperationVoiceChange:
			return [[root URLByAppendingPathComponent:@"voice-changer"] URLByAppendingPathComponent:voice];
		case NFKElevenLabsOperationIsolation:
			return [root URLByAppendingPathComponent:@"audio-isolation"];
	}
	return self.endpointURL;
}

/*! The fields a route takes, with the contract keys under ElevenLabs' names and every other
	parameter under its own. */
- (NSDictionary<NSString *, id> *)elevenLabsBodyForText:(nullable NSString *)text
												request:(NFKInferenceRequest *)request
											  operation:(NFKElevenLabsOperation)operation
{
	NSDictionary *parameters = request.parameters;
	NSMutableDictionary<NSString *, id> *body = [NSMutableDictionary dictionary];
	if (self.modelName.length > 0 && operation != NFKElevenLabsOperationIsolation) {
		body[@"model_id"] = self.modelName;
	}
	id duration = parameters[NFKParameterDurationSeconds];
	switch (operation) {
		case NFKElevenLabsOperationSpeech:
			body[@"text"] = text;
			body[@"language_code"] = parameters[NFKParameterSourceLanguage];
			break;
		case NFKElevenLabsOperationSoundEffect:
			body[@"text"] = text;
			body[@"duration_seconds"] = duration;
			break;
		case NFKElevenLabsOperationMusic:
			body[@"prompt"] = text.length > 0 ? text : nil;
			body[@"music_length_ms"] = [duration isKindOfClass:NSNumber.class] ? @(llround([duration doubleValue] * 1000.0)) : nil;
			break;
		case NFKElevenLabsOperationDialogue:
		case NFKElevenLabsOperationVoiceChange:
		case NFKElevenLabsOperationIsolation:
			break;
	}
	NSSet<NSString *> *mapped = [NSSet setWithArray:@[ NFKParameterVoice, @"voice_id", @"response_format", NFKParameterSourceLanguage,
													   NFKParameterSampleRate, NFKParameterDurationSeconds ]];
	for (NSString *key in parameters) {
		if (![mapped containsObject:key]) {
			body[key] = parameters[key];
		}
	}
	return body;
}

- (nullable NSMutableURLRequest *)elevenLabsURLRequestForText:(nullable NSString *)text
													  request:(NFKInferenceRequest *)request
														error:(NSError * _Nullable *)outError
{
	NFKElevenLabsOperation operation = [self elevenLabsOperationForRequest:request];
	NSDictionary<NSString *, id> *body = [self elevenLabsBodyForText:text request:request operation:operation];
	NSData *payload = [NFKRemoteTransport JSONDataWithObject:body error:outError];
	if (payload == nil) {
		return nil;
	}
	NSURLComponents *components = [NSURLComponents componentsWithURL:[self elevenLabsURLForOperation:operation request:request]
											 resolvingAgainstBaseURL:NO];
	if (operation != NFKElevenLabsOperationIsolation) {
		NSString *format = NFKElevenLabsOutputFormat([self formatForRequest:request], request.parameters[NFKParameterSampleRate]);
		components.queryItems = @[ [NSURLQueryItem queryItemWithName:@"output_format" value:format] ];
	}
	NSMutableURLRequest *urlRequest = [NSMutableURLRequest requestWithURL:components.URL];
	urlRequest.HTTPMethod = @"POST";
	urlRequest.timeoutInterval = self.timeout;
	if (operation == NFKElevenLabsOperationVoiceChange || operation == NFKElevenLabsOperationIsolation) {
		NSString *boundary = [@"InferKitBoundary-" stringByAppendingString:NSUUID.UUID.UUIDString];
		urlRequest.HTTPBody = [self multipartBodyWithFields:body audio:[self audioInputForRequest:request] ?: [NSData data]
												   filename:[self audioFilenameForRequest:request] boundary:boundary];
		[urlRequest setValue:[NSString stringWithFormat:@"multipart/form-data; boundary=%@", boundary] forHTTPHeaderField:@"Content-Type"];
	} else {
		urlRequest.HTTPBody = payload;
		[urlRequest setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
	}
	[self authorize:urlRequest];
	return urlRequest;
}

// The fields in key order, then the clip as the audio part.
- (NSData *)multipartBodyWithFields:(NSDictionary<NSString *, id> *)fields
							  audio:(NSData *)audio
						   filename:(NSString *)filename
						   boundary:(NSString *)boundary
{
	NSMutableData *body = [NSMutableData data];
	NSData *dashBoundary = [[NSString stringWithFormat:@"--%@\r\n", boundary] dataUsingEncoding:NSUTF8StringEncoding];
	for (NSString *name in [fields.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
		[body appendData:dashBoundary];
		NSString *part = [NSString stringWithFormat:@"Content-Disposition: form-data; name=\"%@\"\r\n\r\n%@\r\n", name, NFKElevenLabsFieldValue(fields[name])];
		[body appendData:[part dataUsingEncoding:NSUTF8StringEncoding]];
	}
	[body appendData:dashBoundary];
	NSString *fileHeader = [NSString stringWithFormat:@"Content-Disposition: form-data; name=\"audio\"; filename=\"%@\"\r\nContent-Type: application/octet-stream\r\n\r\n", filename];
	[body appendData:[fileHeader dataUsingEncoding:NSUTF8StringEncoding]];
	[body appendData:audio];
	[body appendData:[[NSString stringWithFormat:@"\r\n--%@--\r\n", boundary] dataUsingEncoding:NSUTF8StringEncoding]];
	return body;
}

#pragma mark Text and audio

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

// Pieces no longer than the limit, cut after a sentence where one fits, after a word where a
// sentence does not, and mid-word only for a word longer than the limit.
- (NSArray<NSString *> *)piecesOfText:(NSString *)text
{
	NSUInteger limit = self.maximumInputLength;
	if (limit == 0 || text.length <= limit) {
		return @[ text ];
	}
	NSMutableArray<NSString *> *units = [NSMutableArray array];
	[text enumerateSubstringsInRange:NSMakeRange(0, text.length) options:NSStringEnumerationBySentences
						  usingBlock:^(NSString *sentence, NSRange range, NSRange enclosing, BOOL *stop) {
		NSString *trimmed = [[text substringWithRange:enclosing] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
		if (trimmed.length <= limit) {
			[units addObject:trimmed];
			return;
		}
		for (NSString *word in [trimmed componentsSeparatedByCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet]) {
			for (NSUInteger start = 0; start < word.length; start += limit) {
				[units addObject:[word substringWithRange:NSMakeRange(start, MIN(limit, word.length - start))]];
			}
		}
	}];
	NSMutableArray<NSString *> *pieces = [NSMutableArray array];
	NSMutableString *current = [NSMutableString string];
	for (NSString *unit in units) {
		if (unit.length == 0) {
			continue;
		}
		if (current.length > 0 && current.length + 1 + unit.length > limit) {
			[pieces addObject:[current copy]];
			[current setString:@""];
		}
		if (current.length > 0) {
			[current appendString:@" "];
		}
		[current appendString:unit];
	}
	if (current.length > 0) {
		[pieces addObject:[current copy]];
	}
	return pieces;
}

// WAV pieces are joined by their data chunks under the first piece's format; the other containers
// concatenate as they stand (MP3 frames and raw PCM both do).
- (NSData *)joinedAudio:(NSArray<NSData *> *)pieces format:(NSString *)format
{
	if (pieces.count == 1 || ![format.lowercaseString isEqualToString:@"wav"]) {
		NSMutableData *joined = [NSMutableData data];
		for (NSData *piece in pieces) {
			[joined appendData:piece];
		}
		return joined;
	}
	NSRange formatChunk = NFKSpeechWAVChunk(pieces.firstObject, "fmt ");
	if (formatChunk.location == NSNotFound) {
		return pieces.firstObject;
	}
	NSMutableData *samples = [NSMutableData data];
	for (NSData *piece in pieces) {
		NSRange data = NFKSpeechWAVChunk(piece, "data");
		if (data.location != NSNotFound) {
			[samples appendData:[piece subdataWithRange:data]];
		}
	}
	NSData *formatBytes = [pieces.firstObject subdataWithRange:formatChunk];
	NSMutableData *wav = [NSMutableData data];
	[wav appendBytes:"RIFF" length:4];
	NFKSpeechAppendUInt32(wav, (uint32_t)(4 + 8 + formatBytes.length + 8 + samples.length));
	[wav appendBytes:"WAVEfmt " length:8];
	NFKSpeechAppendUInt32(wav, (uint32_t)formatBytes.length);
	[wav appendData:formatBytes];
	[wav appendBytes:"data" length:4];
	NFKSpeechAppendUInt32(wav, (uint32_t)samples.length);
	[wav appendData:samples];
	return wav;
}

- (nullable NFKInferenceResult *)resultForAudio:(NSData *)audio format:(NSString *)format error:(NSError * _Nullable *)outError
{
	if (audio.length == 0) {
		return [self failWithCode:kNFKError_InferenceBackendFailure reason:@"the endpoint returned no audio" error:outError];
	}
	NSURL *fileURL = [self writeAudio:audio format:format error:outError];
	if (fileURL == nil) {
		return nil;
	}
	return [NFKInferenceResult resultWithOutputs:@{ NFKOutputAudio: [NFKAudioAsset audioAssetWithFileURL:fileURL] }];
}

- (nullable NSURL *)writeAudio:(NSData *)audio format:(NSString *)format error:(NSError * _Nullable *)outError
{
	NSURL *directory = self.outputDirectoryURL
		?: [[NSURL fileURLWithPath:NSTemporaryDirectory()] URLByAppendingPathComponent:@"InferKit" isDirectory:YES];
	NSError *error = nil;
	if (![NSFileManager.defaultManager createDirectoryAtURL:directory withIntermediateDirectories:YES attributes:nil error:&error]) {
		if (outError != NULL) { *outError = error; }
		return nil;
	}
	NSString *extension = format.length > 0 ? format : @"wav";
	NSURL *fileURL = [directory URLByAppendingPathComponent:[NSString stringWithFormat:@"speech-%@.%@", NSUUID.UUID.UUIDString, extension]];
	if (![audio writeToURL:fileURL options:NSDataWritingAtomic error:&error]) {
		if (outError != NULL) { *outError = error; }
		return nil;
	}
	return fileURL;
}

#pragma mark Voices

- (nullable NSArray<NFKRemoteVoice *> *)documentedVoices
{
	return NFKRemoteDocumentedVoices(self.apiStyle, self.endpointURL, self.modelName);
}

- (nullable NSArray<NFKRemoteVoice *> *)availableVoicesWithError:(NSError * _Nullable *)outError
{
	NSURL *url = [self voicesURL];
	if (url == nil) {
		NSArray<NFKRemoteVoice *> *documented = self.documentedVoices;
		if (documented == nil) {
			[self failWithCode:kNFKError_InferenceUnsupported reason:@"this service lists no voices, and InferKit knows no documented set for its model" error:outError];
		}
		return documented;
	}
	NSMutableArray<NFKRemoteVoice *> *voices = [NSMutableArray array];
	NSMutableSet<NSURL *> *seen = [NSMutableSet set];
	NSURL *pageURL = url;
	while (pageURL != nil && ![seen containsObject:pageURL]) {
		[seen addObject:pageURL];
		NSMutableURLRequest *request = [NSMutableURLRequest requestWithURL:pageURL];
		request.timeoutInterval = self.timeout;
		[self authorize:request];
		NSHTTPURLResponse *response = nil;
		NSError *sendError = nil;
		NSData *data = [self sendRequest:request response:&response error:&sendError];
		NSError *failure = data == nil ? sendError : [NFKRemoteTransport errorForResponse:response data:data];
		if (failure != nil) {
			if (outError != NULL) { *outError = failure; }
			return nil;
		}
		id body = [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
		NSArray *entries = [body isKindOfClass:NSArray.class] ? body : nil;
		for (NSString *key in @[ @"voices", @"data", @"items" ]) {
			if (entries == nil && [body isKindOfClass:NSDictionary.class] && [body[key] isKindOfClass:NSArray.class]) {
				entries = body[key];
			}
		}
		for (NSDictionary *entry in entries) {
			NFKRemoteVoice *voice = [entry isKindOfClass:NSDictionary.class] ? [self voiceFromEntry:entry] : nil;
			if (voice != nil) {
				[voices addObject:voice];
			}
		}
		pageURL = [body isKindOfClass:NSDictionary.class] ? [self voicesPageAfter:body listURL:url] : nil;
	}
	return voices;
}

// ElevenLabs pages its list: has_more, and a next_page_token to pass back. A page seen before ends the
// reading.
- (nullable NSURL *)voicesPageAfter:(NSDictionary *)body listURL:(NSURL *)listURL
{
	NSString *token = [body[@"next_page_token"] isKindOfClass:NSString.class] ? body[@"next_page_token"] : nil;
	if (self.apiStyle != NFKRemoteSpeechAPIStyleElevenLabs || !NFKRemoteBool(body[@"has_more"]) || token.length == 0) {
		return nil;
	}
	NSURLComponents *components = [NSURLComponents componentsWithURL:listURL resolvingAgainstBaseURL:NO];
	NSMutableArray<NSURLQueryItem *> *items = [components.queryItems mutableCopy] ?: [NSMutableArray array];
	[items addObject:[NSURLQueryItem queryItemWithName:@"next_page_token" value:token]];
	components.queryItems = items;
	return components.URL;
}

- (void)authorize:(NSMutableURLRequest *)request
{
	NFKRemoteAPIStyle style = self.apiStyle == NFKRemoteSpeechAPIStyleElevenLabs ? NFKRemoteAPIStyleElevenLabs : NFKRemoteAPIStyleOpenAIChat;
	[NFKRemoteTransport authorizeRequest:request apiKey:self.apiKey style:style];
}

// xAI lists at /tts/voices, Mistral at /audio/voices, Together at /voices?model=.
- (nullable NSURL *)voicesURL
{
	switch (self.apiStyle) {
		case NFKRemoteSpeechAPIStyleXAI:
			return [self.endpointURL URLByAppendingPathComponent:@"voices"];
		case NFKRemoteSpeechAPIStyleMistral:
			return [self.endpointURL.URLByDeletingLastPathComponent URLByAppendingPathComponent:@"voices"];
		case NFKRemoteSpeechAPIStyleModelStudio:
			return nil;
		case NFKRemoteSpeechAPIStyleElevenLabs:
			return [NSURL URLWithString:@"/v2/voices?page_size=100" relativeToURL:self.endpointURL].absoluteURL;
		case NFKRemoteSpeechAPIStyleOpenAI: {
			if (![self.endpointURL.host containsString:@"together"]) {
				return nil;
			}
			NSURLComponents *components = [NSURLComponents componentsWithURL:[self.endpointURL.URLByDeletingLastPathComponent.URLByDeletingLastPathComponent
																			  URLByAppendingPathComponent:@"voices"]
												   resolvingAgainstBaseURL:NO];
			if (self.modelName.length > 0) {
				components.queryItems = @[ [NSURLQueryItem queryItemWithName:@"model" value:self.modelName] ];
			}
			return components.URL;
		}
	}
	return nil;
}

- (nullable NFKRemoteVoice *)voiceFromEntry:(NSDictionary *)entry
{
	id identifier = entry[@"voice_id"] ?: entry[@"id"] ?: entry[@"name"];
	if (![identifier isKindOfClass:NSString.class]) {
		return nil;
	}
	NSMutableArray<NSString *> *languages = [NSMutableArray array];
	NSDictionary *labels = [entry[@"labels"] isKindOfClass:NSDictionary.class] ? entry[@"labels"] : nil;
	id language = entry[@"languages"] ?: entry[@"language"] ?: entry[@"verified_languages"] ?: labels[@"language"];
	if ([language isKindOfClass:NSString.class]) {
		[languages addObject:language];
	} else if ([language isKindOfClass:NSArray.class]) {
		for (id each in language) {
			// ElevenLabs lists {language, model_id, accent} per verified language.
			id name = [each isKindOfClass:NSDictionary.class] ? each[@"language"] : each;
			if ([name isKindOfClass:NSString.class] && ![languages containsObject:name]) {
				[languages addObject:name];
			}
		}
	}
	NSString *name = [entry[@"name"] isKindOfClass:NSString.class] ? entry[@"name"] : nil;
	return [[NFKRemoteVoice alloc] initWithIdentifier:identifier name:name languages:languages raw:entry];
}

#pragma mark Transport

- (nullable NSData *)sendRequest:(NSURLRequest *)request
						response:(NSHTTPURLResponse * _Nullable * _Nullable)outResponse
						   error:(NSError * _Nullable *)outError
{
	return [NFKRemoteTransport sendRequest:request session:self.session response:outResponse error:outError];
}

- (void (^)(void))streamRequest:(NSURLRequest *)request
					lineHandler:(void (^)(NSString *))lineHandler
			  completionHandler:(void (^)(NSHTTPURLResponse * _Nullable, NSData * _Nullable, NSError * _Nullable))completionHandler
{
	return [NFKRemoteTransport streamRequest:request session:self.session lineHandler:lineHandler completionHandler:completionHandler];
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
