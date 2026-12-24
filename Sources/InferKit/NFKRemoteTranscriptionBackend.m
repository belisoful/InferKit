//
//  NFKRemoteTranscriptionBackend.m
//  InferKit
//

#import "NFKRemoteTranscriptionBackend.h"
#import "NFKRemoteTransport.h"
#import "NFKRemoteProvider.h"
#import "NFKInferenceRequest.h"
#import "NFKInferenceResult.h"
#import "NFKInferenceJob.h"
#import "NFKInferenceKeys.h"
#import "NFKAudioAsset.h"
#import "NFKAudioSegment.h"
#import "NFKErrors.h"
#import "NFKRemoteBatchPrivate.h"
#import "NFKRemoteTransportPrivate.h"
#import "NFKJobGuard.h"
#import "NFKRemoteModelRules.h"

/*! The contract keys this backend translates; every other parameter goes out as a form field. */
static NSSet<NSString *> *NFKTranscriptionMappedParameters(void)
{
	static NSSet<NSString *> *mapped;
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		mapped = [NSSet setWithArray:@[ NFKParameterSourceLanguage, NFKParameterSpeakerDiarization,
										NFKParameterWordTimestamps, NFKParameterVocabulary ]];
	});
	return mapped;
}

/*! The audio a request carries: its bytes, or the hosted URL they live at. */
@interface NFKTranscriptionAudio : NSObject
@property (nonatomic, copy, nullable) NSData *data;
@property (nonatomic, copy, nullable) NSURL *remoteURL;
@property (nonatomic, copy) NSString *filename;
@end

@implementation NFKTranscriptionAudio
@end

/*! One turn of a Meta event stream. The turn a stream fills before it names any has no identifier
	and no times, which is the whole of a push-to-talk stream. */
@interface NFKMetaTranscriptionTurn : NSObject
@property (nonatomic, strong, nullable) id identifier;
@property (nonatomic, strong, nullable) NSNumber *startMilliseconds;
@property (nonatomic, strong, nullable) NSNumber *endMilliseconds;
@property (nonatomic, strong) NSMutableString *partial;
@property (nonatomic, copy, nullable) NSString *transcript;
@property (nonatomic, copy, nullable) NSString *speaker;
/*! The finished transcript, or the latest partial until speechComplete names one. */
@property (nonatomic, readonly) NSString *text;
@end

@implementation NFKMetaTranscriptionTurn
- (instancetype)init
{
	self = [super init];
	if (self != nil) {
		_partial = [NSMutableString string];
	}
	return self;
}

- (NSString *)text
{
	return self.transcript ?: [self.partial copy];
}
@end

/*! What a streamed transcription assembles into. The turns, the open turn, and the event name belong to
	the Meta style. */
@interface NFKTranscriptionStreamState : NSObject
@property (nonatomic, strong) NSMutableString *text;
@property (nonatomic, strong) NSMutableArray<NSDictionary *> *segments;
@property (nonatomic, copy, nullable) NSDictionary *finalBody;
@property (nonatomic, assign) BOOL finished;
@property (nonatomic, strong) NSMutableArray<NFKMetaTranscriptionTurn *> *turns;
/*! The turn the latest speechStart opened, which the partials and the speaker label belong to. */
@property (nonatomic, strong, nullable) NFKMetaTranscriptionTurn *openTurn;
/*! Whether a partial extends the one before it (partialMode DELTA) or replaces it. */
@property (nonatomic, assign) BOOL appendsPartials;
/*! The name on the latest SSE event line, until the blank line that ends its event. */
@property (nonatomic, copy, nullable) NSString *eventName;
/*! The failure an event reported, which ends the reading. */
@property (nonatomic, strong, nullable) NSError *failure;
/*! The turn with the identifier, added in arrival order when the stream first names it. Nil for an
	identifier that is neither a number nor a string. */
- (nullable NFKMetaTranscriptionTurn *)turnWithIdentifier:(nullable id)identifier;
/*! The open turn, or a new turn without an identifier when the stream has opened none. */
- (NFKMetaTranscriptionTurn *)turnForPartials;
@end

@implementation NFKTranscriptionStreamState
- (instancetype)init
{
	self = [super init];
	if (self != nil) {
		_text = [NSMutableString string];
		_segments = [NSMutableArray array];
		_turns = [NSMutableArray array];
	}
	return self;
}

- (nullable NFKMetaTranscriptionTurn *)turnWithIdentifier:(nullable id)identifier
{
	if (![identifier isKindOfClass:NSNumber.class] && ![identifier isKindOfClass:NSString.class]) {
		return nil;
	}
	for (NFKMetaTranscriptionTurn *turn in self.turns) {
		if ([turn.identifier isEqual:identifier]) {
			return turn;
		}
	}
	NFKMetaTranscriptionTurn *turn = [[NFKMetaTranscriptionTurn alloc] init];
	turn.identifier = identifier;
	[self.turns addObject:turn];
	return turn;
}

- (NFKMetaTranscriptionTurn *)turnForPartials
{
	if (self.openTurn == nil) {
		self.openTurn = [[NFKMetaTranscriptionTurn alloc] init];
		[self.turns addObject:self.openTurn];
	}
	return self.openTurn;
}
@end

@implementation NFKRemoteTranscriptionBackend

+ (instancetype)backendWithEndpointURL:(nullable NSURL *)endpointURL
{
	NFKRemoteTranscriptionBackend *backend = [[self alloc] init];
	backend.endpointURL = endpointURL;
	return backend;
}

+ (nullable instancetype)backendForProvider:(NFKRemoteProvider *)provider
									 apiKey:(nullable NSString *)apiKey
								  modelName:(nullable NSString *)modelName
{
	NSString *identifier = provider.identifier;
	NFKRemoteTranscriptionBackend *backend = nil;
	if ([@[ @"openai", @"groq", @"together", @"openrouter", @"vllm", @"inferkit" ] containsObject:identifier]) {
		backend = [self backendWithEndpointURL:[provider URLForPath:@"audio/transcriptions"]];
		NSDictionary<NSString *, NSString *> *urlFields = @{ @"groq": @"url", @"together": @"file" };
		backend.audioURLFieldName = urlFields[identifier];
	} else if ([identifier isEqualToString:@"mistral"]) {
		backend = [self backendWithEndpointURL:[provider URLForPath:@"audio/transcriptions"]];
		backend.apiStyle = NFKRemoteTranscriptionAPIStyleMistral;
		backend.audioURLFieldName = @"file_url";
	} else if ([identifier isEqualToString:@"xai"]) {
		backend = [self backendWithEndpointURL:[provider URLForPath:@"stt"]];
		backend.apiStyle = NFKRemoteTranscriptionAPIStyleXAI;
		backend.audioURLFieldName = @"url";
	} else if ([identifier isEqualToString:@"meta"]) {
		backend = [self backendWithEndpointURL:[provider URLForPath:@"asr/transcribe"]];
		backend.apiStyle = NFKRemoteTranscriptionAPIStyleMeta;
	} else if ([identifier isEqualToString:@"elevenlabs"]) {
		backend = [self backendWithEndpointURL:[provider URLForPath:@"speech-to-text"]];
		backend.apiStyle = NFKRemoteTranscriptionAPIStyleElevenLabs;
		backend.audioURLFieldName = @"source_url";
	}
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
		_timeout = 60.0;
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
	return @"remote-transcription";
}

- (NSSet<NSString *> *)supportedInputKeys
{
	return self.apiStyle == NFKRemoteTranscriptionAPIStyleOpenAI
		? [NSSet setWithArray:@[ NFKInputAudio, NFKInputPrompt ]] : [NSSet setWithObject:NFKInputAudio];
}

// xAI and Meta have no field that asks for word timing. The OpenAI style's temperature carries the
// endpoint's own name.
- (NSSet<NSString *> *)supportedParameterKeys
{
	NSMutableSet<NSString *> *keys = [NFKTranscriptionMappedParameters() mutableCopy];
	switch (self.apiStyle) {
		case NFKRemoteTranscriptionAPIStyleOpenAI:
			[keys addObject:NFKParameterTemperature];
			break;
		case NFKRemoteTranscriptionAPIStyleXAI:
		case NFKRemoteTranscriptionAPIStyleMeta:
			[keys removeObject:NFKParameterWordTimestamps];
			break;
		case NFKRemoteTranscriptionAPIStyleMistral:
		case NFKRemoteTranscriptionAPIStyleElevenLabs:
			break;
	}
	return keys;
}

- (NSSet<NSString *> *)supportedOutputKeys
{
	return [NSSet setWithArray:@[ NFKOutputText, NFKOutputStructured, NFKOutputWords, NFKOutputSegments ]];
}

- (nullable NFKInferenceResult *)runInferenceForRequest:(NFKInferenceRequest *)request
												  error:(NSError * _Nullable *)outError
{
	NSMutableURLRequest *urlRequest = [self urlRequestForRequest:request streaming:NO error:outError];
	if (urlRequest == nil) {
		return nil;
	}
	NSHTTPURLResponse *response = nil;
	NSError *sendError = nil;
	NSData *responseData = [self sendRequest:urlRequest response:&response error:&sendError];
	if (responseData == nil) {
		[self propagateError:sendError to:outError];
		return nil;
	}
	NSError *statusError = [NFKRemoteTransport errorForResponse:response data:responseData];
	if (statusError != nil) {
		[self propagateError:statusError to:outError];
		return nil;
	}
	return [self resultFromResponseData:responseData error:outError];
}

- (NFKInferenceJob *)submitInferenceJobForRequest:(NFKInferenceRequest *)request
{
	NFKInferenceJob *job = [[NFKInferenceJob alloc] init];
	if (!self.streams || !self.styleStreams) {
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
				[job finishWithError:error ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"the transcription call failed"]];
			}
		});
		return job;
	}
	NSError *error = nil;
	NSMutableURLRequest *urlRequest = [self urlRequestForRequest:request streaming:YES error:&error];
	if (urlRequest == nil) {
		[job finishWithError:error ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"the transcription call failed"]];
		return job;
	}
	[job reportProgress:-1.0];
	NFKTranscriptionStreamState *state = [[NFKTranscriptionStreamState alloc] init];
	state.appendsPartials = [self appendsPartialsForRequest:request];
	void (^cancel)(void) = [self streamRequest:urlRequest lineHandler:^(NSString *line) {
		if (state.finished) {
			return;
		}
		NSString *payload = [NFKRemoteTransport SSEDataForLine:line];
		if (payload == nil) {
			[self readEventNameInLine:line toState:state];
			return;
		}
		id event = [NSJSONSerialization JSONObjectWithData:[payload dataUsingEncoding:NSUTF8StringEncoding] options:0 error:NULL];
		if (![event isKindOfClass:NSDictionary.class]) {
			return;
		}
		if ([self applyStreamEvent:event toState:state]) {
			[job reportProgress:-1.0 partialResult:[NFKInferenceResult resultWithOutputs:@{ NFKOutputText: [state.text copy] }]];
		}
	} completionHandler:^(NSHTTPURLResponse * _Nullable response, NSData * _Nullable errorBody, NSError * _Nullable streamError) {
		NFKJobRunGuarded(job, ^{
			if (state.finished || job.status == NFKInferenceJobStatusCancelled) {
				return;
			}
			state.finished = YES;
			NSError *failure = state.failure ?: streamError ?: [NFKRemoteTransport errorForResponse:response data:errorBody];
			NFKInferenceResult *result = failure == nil ? [self resultFromStreamState:state error:&failure] : nil;
			if (result != nil) {
				[job finishWithResult:result];
			} else {
				[job finishWithError:failure ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"the transcription call failed"]];
			}
		});
	}];
	job.cancellationHandler = cancel;
	return job;
}

- (BOOL)styleStreams
{
	return self.apiStyle != NFKRemoteTranscriptionAPIStyleXAI && self.apiStyle != NFKRemoteTranscriptionAPIStyleElevenLabs;
}

#pragma mark Request

- (nullable NSMutableURLRequest *)urlRequestForRequest:(NFKInferenceRequest *)request
											 streaming:(BOOL)streaming
												 error:(NSError * _Nullable *)outError
{
	if (self.endpointURL == nil) {
		[self setError:outError code:kNFKError_InferenceNotReady reason:@"no endpoint URL is set"];
		return nil;
	}
	if (self.translates && self.apiStyle != NFKRemoteTranscriptionAPIStyleOpenAI) {
		[self setError:outError code:kNFKError_InferenceUnsupported reason:@"only the OpenAI-style services translate"];
		return nil;
	}
	NFKTranscriptionAudio *audio = [self audioForRequest:request];
	if (audio == nil) {
		[self setError:outError code:kNFKError_InferenceMissingInput reason:@"no audio is set under NFKInputAudio"];
		return nil;
	}
	if (audio.data == nil && self.audioURLFieldName == nil) {
		audio.data = [self fetchAudioAtURL:audio.remoteURL];
		if (audio.data == nil) {
			[self setError:outError code:kNFKError_InferenceMissingInput reason:@"the hosted audio could not be fetched"];
			return nil;
		}
	}

	NSDictionary<NSString *, id> *settings = self.apiStyle == NFKRemoteTranscriptionAPIStyleMeta ? [self metaSettingsForRequest:request] : nil;
	if (settings != nil && [NFKRemoteTransport JSONDataWithObject:settings error:outError] == nil) {
		return nil;
	}
	NSString *boundary = [@"InferKitBoundary-" stringByAppendingString:NSUUID.UUID.UUIDString];
	NSMutableURLRequest *urlRequest = [NSMutableURLRequest requestWithURL:[self requestURL]];
	urlRequest.HTTPMethod = @"POST";
	urlRequest.timeoutInterval = self.timeout;
	urlRequest.HTTPBody = settings != nil
		? [self metaMultipartBodyForAudio:audio settings:settings boundary:boundary]
		: [self multipartBodyForAudio:audio fields:[self fieldsForRequest:request streaming:streaming] boundary:boundary];
	[urlRequest setValue:[NSString stringWithFormat:@"multipart/form-data; boundary=%@", boundary] forHTTPHeaderField:@"Content-Type"];
	if (streaming) {
		[urlRequest setValue:@"text/event-stream" forHTTPHeaderField:@"Accept"];
	}
	NFKRemoteAPIStyle style = self.apiStyle == NFKRemoteTranscriptionAPIStyleElevenLabs ? NFKRemoteAPIStyleElevenLabs : NFKRemoteAPIStyleOpenAIChat;
	[NFKRemoteTransport authorizeRequest:urlRequest apiKey:self.apiKey style:style];
	return urlRequest;
}

// The translations endpoint is the transcriptions one's sibling, so the switch replaces the path's
// last component rather than asking for a second URL.
- (NSURL *)requestURL
{
	if (!self.translates) {
		return self.endpointURL;
	}
	NSURL *base = [self.endpointURL URLByDeletingLastPathComponent];
	return [base URLByAppendingPathComponent:@"translations"];
}

// Ordered name–value pairs; a list repeats its name, with [] where the style reads that spelling.
- (NSArray<NSArray<NSString *> *> *)fieldsForRequest:(NFKInferenceRequest *)request streaming:(BOOL)streaming
{
	NSMutableArray<NSArray<NSString *> *> *fields = [NSMutableArray array];
	void (^add)(NSString *, id) = ^(NSString *name, id value) {
		if (value != nil) {
			[fields addObject:@[ name, NFKRemoteFormFieldText(value) ]];
		}
	};
	NSDictionary *parameters = request.parameters;
	BOOL diarizes = [parameters[NFKParameterSpeakerDiarization] boolValue];
	BOOL words = [parameters[NFKParameterWordTimestamps] boolValue];
	NSArray *vocabulary = [parameters[NFKParameterVocabulary] isKindOfClass:NSArray.class] ? parameters[NFKParameterVocabulary] : nil;
	NSString *prompt = [request.prompt isKindOfClass:NSString.class] && request.prompt.length > 0 ? request.prompt : nil;

	BOOL elevenLabs = self.apiStyle == NFKRemoteTranscriptionAPIStyleElevenLabs;
	if (self.modelName.length > 0) {
		add(elevenLabs ? @"model_id" : @"model", self.modelName);
	}
	id language = parameters[NFKParameterSourceLanguage];
	if (language != nil && self.apiStyle == NFKRemoteTranscriptionAPIStyleOpenAI
		&& NFKRemoteTranscriptionReadsLanguages(self.modelName, self.endpointURL)) {
		for (id expected in [language isKindOfClass:NSArray.class] ? language : @[ language ]) {
			add(@"languages[]", expected);
		}
	} else {
		add(elevenLabs ? @"language_code" : @"language", language);
	}
	switch (self.apiStyle) {
		case NFKRemoteTranscriptionAPIStyleOpenAI: {
			add(@"prompt", prompt);
			// diarized_json is the diarizing model's own format, so a caller who asks for it names that model
			// where a deployment's name does not.
			BOOL diarizingModel = [self.modelName containsString:@"diarize"] || [parameters[@"response_format"] isEqual:@"diarized_json"];
			if (diarizes && diarizingModel && parameters[@"chunking_strategy"] == nil) {
				add(@"chunking_strategy", @"auto");
			}
			if (parameters[@"response_format"] == nil) {
				if (diarizes && diarizingModel) {
					add(@"response_format", @"diarized_json");
				} else if (self.emitsTimestamps || words || diarizes) {
					add(@"response_format", @"verbose_json");
				}
			}
			if (self.emitsTimestamps || words) {
				add(@"timestamp_granularities[]", @"segment");
			}
			if (words) {
				add(@"timestamp_granularities[]", @"word");
			}
			if (diarizes && !diarizingModel) {
				add(@"diarize", @"true");
			}
			for (NSString *term in vocabulary) {
				add(@"keywords[]", term);
			}
			break;
		}
		case NFKRemoteTranscriptionAPIStyleMistral:
			if (diarizes) {
				add(@"diarize", @"true");
			}
			if (self.emitsTimestamps || diarizes) {
				add(@"timestamp_granularities", @"segment");
			}
			if (words) {
				add(@"timestamp_granularities", @"word");
			}
			for (NSString *term in vocabulary) {
				add(@"context_bias", term);
			}
			break;
		case NFKRemoteTranscriptionAPIStyleXAI:
			if (diarizes) {
				add(@"diarize", @"true");
			}
			for (NSString *term in vocabulary) {
				add(@"keyterm", term);
			}
			break;
		case NFKRemoteTranscriptionAPIStyleMeta:
			// The settings travel in the JSON request part, built by metaSettingsForRequest:.
			break;
		case NFKRemoteTranscriptionAPIStyleElevenLabs:
			if (diarizes) {
				add(@"diarize", @"true");
			}
			if (words) {
				add(@"timestamps_granularity", @"word");
			}
			for (NSString *term in vocabulary) {
				add(@"keyterms", term);
			}
			break;
	}
	if (streaming) {
		add(@"stream", @"true");
	}
	NSSet<NSString *> *mapped = NFKTranscriptionMappedParameters();
	for (NSString *key in parameters) {
		if (![mapped containsObject:key]) {
			add(key, parameters[key]);
		}
	}
	return fields;
}

/*! The Meta style's request part: the model, the one encoding the service reads, and the contract
	keys under the service's names. A parameter the contract does not name goes in as written, so a
	caller's own mode replaces the one derived here. */
- (NSDictionary<NSString *, id> *)metaSettingsForRequest:(NFKInferenceRequest *)request
{
	NSDictionary *parameters = request.parameters;
	NSMutableDictionary<NSString *, id> *settings = [NSMutableDictionary dictionary];
	settings[@"model"] = self.modelName.length > 0 ? self.modelName : nil;
	settings[@"audioEncoding"] = @"WAV";
	if ([parameters[NFKParameterSpeakerDiarization] boolValue]) {
		settings[@"mode"] = @"DIARIZATION";
	} else if (self.emitsTimestamps) {
		settings[@"mode"] = @"ENDPOINTING";
	}
	id language = parameters[NFKParameterSourceLanguage];
	if ([language isKindOfClass:NSString.class]) {
		settings[@"languageBias"] = @[ language ];
	} else if ([language isKindOfClass:NSArray.class]) {
		settings[@"languageBias"] = language;
	}
	if ([parameters[NFKParameterVocabulary] isKindOfClass:NSArray.class]) {
		settings[@"keywords"] = parameters[NFKParameterVocabulary];
	}
	NSSet<NSString *> *mapped = NFKTranscriptionMappedParameters();
	for (NSString *key in parameters) {
		if (![mapped containsObject:key]) {
			settings[key] = parameters[key];
		}
	}
	return settings;
}

#pragma mark Audio and body

- (nullable NFKTranscriptionAudio *)audioForRequest:(NFKInferenceRequest *)request
{
	id input = [request inputForKey:NFKInputAudio];
	NFKTranscriptionAudio *audio = [[NFKTranscriptionAudio alloc] init];
	audio.filename = @"audio.wav";
	if ([input isKindOfClass:NSData.class]) {
		audio.data = input;
		return audio;
	}
	if ([input isKindOfClass:NFKAudioAsset.class] && [(NFKAudioAsset *)input PCMData] != nil) {
		audio.data = [(NFKAudioAsset *)input fileDataWithError:NULL];
		return audio.data != nil ? audio : nil;
	}
	NSURL *url = [input isKindOfClass:NFKAudioAsset.class] ? [(NFKAudioAsset *)input fileURL] : nil;
	if (url == nil) {
		return nil;
	}
	if (url.lastPathComponent.length > 0) {
		audio.filename = url.lastPathComponent;
	}
	if (url.isFileURL) {
		audio.data = [NSData dataWithContentsOfURL:url];
		return audio.data != nil ? audio : nil;
	}
	audio.remoteURL = url;
	return audio;
}

- (nullable NSData *)fetchAudioAtURL:(NSURL *)url
{
	NSMutableURLRequest *request = [NSMutableURLRequest requestWithURL:url];
	request.timeoutInterval = self.timeout;
	NSHTTPURLResponse *response = nil;
	NSData *data = [self sendRequest:request response:&response error:NULL];
	return data != nil && [NFKRemoteTransport errorForResponse:response data:data] == nil ? data : nil;
}

// The file goes last: xAI reads the fields before it and refuses them after.
- (NSData *)multipartBodyForAudio:(NFKTranscriptionAudio *)audio
						   fields:(NSArray<NSArray<NSString *> *> *)fields
						 boundary:(NSString *)boundary
{
	NSMutableData *body = [NSMutableData data];
	NSData *dashBoundary = [[NSString stringWithFormat:@"--%@\r\n", boundary] dataUsingEncoding:NSUTF8StringEncoding];
	void (^appendField)(NSString *, NSString *) = ^(NSString *name, NSString *value) {
		[body appendData:dashBoundary];
		NSString *disposition = [NSString stringWithFormat:@"Content-Disposition: form-data; name=\"%@\"\r\n\r\n%@\r\n", name, value];
		[body appendData:[disposition dataUsingEncoding:NSUTF8StringEncoding]];
	};
	for (NSArray<NSString *> *field in fields) {
		appendField(field[0], field[1]);
	}
	if (audio.data == nil) {
		appendField(self.audioURLFieldName, audio.remoteURL.absoluteString);
	} else {
		[body appendData:dashBoundary];
		NSString *fileHeader = [NSString stringWithFormat:@"Content-Disposition: form-data; name=\"file\"; filename=\"%@\"\r\nContent-Type: application/octet-stream\r\n\r\n", audio.filename];
		[body appendData:[fileHeader dataUsingEncoding:NSUTF8StringEncoding]];
		[body appendData:audio.data];
		[body appendData:[@"\r\n" dataUsingEncoding:NSUTF8StringEncoding]];
	}
	[body appendData:[[NSString stringWithFormat:@"--%@--\r\n", boundary] dataUsingEncoding:NSUTF8StringEncoding]];
	return body;
}

// The settings travel as one JSON part named request, ahead of the audio part.
- (NSData *)metaMultipartBodyForAudio:(NFKTranscriptionAudio *)audio
							 settings:(NSDictionary<NSString *, id> *)settings
							 boundary:(NSString *)boundary
{
	NSMutableData *body = [NSMutableData data];
	NSData *dashBoundary = [[NSString stringWithFormat:@"--%@\r\n", boundary] dataUsingEncoding:NSUTF8StringEncoding];
	NSData *json = [NSJSONSerialization dataWithJSONObject:settings options:NSJSONWritingSortedKeys error:NULL];
	[body appendData:dashBoundary];
	[body appendData:[@"Content-Disposition: form-data; name=\"request\"\r\nContent-Type: application/json\r\n\r\n" dataUsingEncoding:NSUTF8StringEncoding]];
	[body appendData:json ?: [@"{}" dataUsingEncoding:NSUTF8StringEncoding]];
	[body appendData:[@"\r\n" dataUsingEncoding:NSUTF8StringEncoding]];
	[body appendData:dashBoundary];
	NSString *fileHeader = [NSString stringWithFormat:@"Content-Disposition: form-data; name=\"audio\"; filename=\"%@\"\r\nContent-Type: audio/wav\r\n\r\n", audio.filename];
	[body appendData:[fileHeader dataUsingEncoding:NSUTF8StringEncoding]];
	[body appendData:audio.data];
	[body appendData:[[NSString stringWithFormat:@"\r\n--%@--\r\n", boundary] dataUsingEncoding:NSUTF8StringEncoding]];
	return body;
}

#pragma mark Response

- (nullable NFKInferenceResult *)resultFromResponseData:(NSData *)data error:(NSError * _Nullable *)outError
{
	id object = [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
	if ([object isKindOfClass:NSDictionary.class]) {
		return [self resultFromBody:object error:outError];
	}
	// response_format=text/srt/vtt returns a plain body, not JSON; take it as the transcript.
	NSString *text = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
	if (text == nil) {
		[self setError:outError code:kNFKError_InferenceBackendFailure reason:@"the response is neither JSON nor text"];
		return nil;
	}
	return [NFKInferenceResult resultWithOutputs:@{ NFKOutputText: text }];
}

// ElevenLabs answers a multi-channel clip with a transcript per channel under transcripts and no text,
// which stays readable as the structured output.
- (nullable NFKInferenceResult *)resultFromBody:(NSDictionary *)body error:(NSError * _Nullable *)outError
{
	NSString *textKey = self.apiStyle == NFKRemoteTranscriptionAPIStyleMeta ? @"transcript" : @"text";
	if (![body[textKey] isKindOfClass:NSString.class] && ![body[@"transcripts"] isKindOfClass:NSArray.class]
		&& ![self isWebhookAcknowledgement:body]) {
		[self setError:outError code:kNFKError_InferenceBackendFailure
				reason:[self reportedMessageIn:body] ?: @"the response carries no transcript"];
		return nil;
	}
	if (self.apiStyle == NFKRemoteTranscriptionAPIStyleMeta) {
		return [self resultFromMetaBody:body];
	}
	NSMutableDictionary<NSString *, id> *outputs = [NSMutableDictionary dictionary];
	if ([body[@"text"] isKindOfClass:NSString.class]) {
		outputs[NFKOutputText] = body[@"text"];
	}
	outputs[NFKOutputStructured] = body;
	id wordEntries = self.apiStyle == NFKRemoteTranscriptionAPIStyleElevenLabs ? [self elevenLabsWordsIn:body[@"words"]] : body[@"words"];
	NSArray<NFKAudioSegment *> *words = [self spansIn:wordEntries textKey:@"word" fallbackTextKey:@"text"];
	if (words.count > 0) {
		outputs[NFKOutputWords] = words;
	}
	NSArray<NFKAudioSegment *> *segments = [self spansIn:body[@"segments"] textKey:@"text" fallbackTextKey:nil];
	if (segments == nil && words.count > 0) {
		segments = [self turnsFromWords:words];
	}
	if (segments != nil) {
		outputs[NFKOutputSegments] = segments;
	}
	return [NFKInferenceResult resultWithOutputs:outputs];
}

/*! Whether an ElevenLabs body acknowledges a request sent with its webhook field: a request_id, with
	the transcript to follow at the caller's webhook. */
- (BOOL)isWebhookAcknowledgement:(NSDictionary *)body
{
	return self.apiStyle == NFKRemoteTranscriptionAPIStyleElevenLabs
		&& [body[@"request_id"] isKindOfClass:NSString.class] && [body[@"request_id"] length] > 0
		&& !NFKRemoteReportsError(body[@"error"]);
}

/*! The message of a body's error object, or its error string, or nil. */
- (nullable NSString *)reportedMessageIn:(NSDictionary *)body
{
	id error = body[@"error"];
	id message = [error isKindOfClass:NSDictionary.class] ? error[@"message"] : error;
	return [message isKindOfClass:NSString.class] && [message length] > 0 ? message : nil;
}

/*! ElevenLabs' words without its spacing and audio-event entries, each with its logprob as a
	confidence. */
- (NSArray<NSDictionary *> *)elevenLabsWordsIn:(id)entries
{
	NSMutableArray<NSDictionary *> *words = [NSMutableArray array];
	for (NSDictionary *entry in [entries isKindOfClass:NSArray.class] ? entries : @[]) {
		if (![entry isKindOfClass:NSDictionary.class] || (entry[@"type"] != nil && ![entry[@"type"] isEqual:@"word"])) {
			continue;
		}
		NSMutableDictionary *word = [entry mutableCopy];
		if ([entry[@"logprob"] isKindOfClass:NSNumber.class]) {
			word[@"confidence"] = @(MIN(1.0, exp([entry[@"logprob"] doubleValue])));
		}
		[words addObject:word];
	}
	return words;
}

/*! Meta's reply: the transcript, and a turn per stretch of speech timed in milliseconds, with its
	speaker when the request diarized. The push-to-talk mode returns no turns. */
- (NFKInferenceResult *)resultFromMetaBody:(NSDictionary *)body
{
	NSMutableDictionary<NSString *, id> *outputs = [NSMutableDictionary dictionary];
	if ([body[@"transcript"] isKindOfClass:NSString.class]) {
		outputs[NFKOutputText] = body[@"transcript"];
	}
	outputs[NFKOutputStructured] = body;
	NSArray *turns = [body[@"turns"] isKindOfClass:NSArray.class] ? body[@"turns"] : @[];
	NSMutableArray<NFKAudioSegment *> *segments = [NSMutableArray array];
	for (NSDictionary *turn in turns) {
		if (![turn isKindOfClass:NSDictionary.class] ||
			![turn[@"startMs"] isKindOfClass:NSNumber.class] || ![turn[@"endMs"] isKindOfClass:NSNumber.class]) {
			continue;
		}
		[segments addObject:[NFKAudioSegment segmentWithStartSeconds:[turn[@"startMs"] doubleValue] / 1000.0
														  endSeconds:[turn[@"endMs"] doubleValue] / 1000.0
															   label:[turn[@"transcript"] isKindOfClass:NSString.class] ? turn[@"transcript"] : nil
														  confidence:1.0
															 speaker:[turn[@"speaker"] isKindOfClass:NSString.class] ? turn[@"speaker"] : nil]];
	}
	if (segments.count > 0) {
		outputs[NFKOutputSegments] = segments;
	}
	return [NFKInferenceResult resultWithOutputs:outputs];
}

// A span's start, end, text, and speaker, under whichever of the services' spellings it carries. The
// decoder's mean log probability becomes the confidence as e to that power; a score or confidence
// is taken as it stands.
- (nullable NSArray<NFKAudioSegment *> *)spansIn:(id)entries textKey:(NSString *)textKey fallbackTextKey:(nullable NSString *)fallbackTextKey
{
	if (![entries isKindOfClass:NSArray.class]) {
		return nil;
	}
	NSMutableArray<NFKAudioSegment *> *spans = [NSMutableArray array];
	for (NSDictionary *entry in entries) {
		if (![entry isKindOfClass:NSDictionary.class] ||
			![entry[@"start"] isKindOfClass:NSNumber.class] || ![entry[@"end"] isKindOfClass:NSNumber.class]) {
			continue;
		}
		id rawText = entry[textKey] ?: (fallbackTextKey != nil ? entry[fallbackTextKey] : nil);
		NSString *text = [rawText isKindOfClass:NSString.class]
			? [rawText stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet] : nil;
		double confidence = 1.0;
		if ([entry[@"avg_logprob"] isKindOfClass:NSNumber.class]) {
			confidence = MIN(1.0, exp([entry[@"avg_logprob"] doubleValue]));
		} else if ([entry[@"confidence"] isKindOfClass:NSNumber.class]) {
			confidence = [entry[@"confidence"] doubleValue];
		} else if ([entry[@"score"] isKindOfClass:NSNumber.class]) {
			confidence = [entry[@"score"] doubleValue];
		}
		id speaker = entry[@"speaker"] ?: entry[@"speaker_id"];
		NSString *speakerName = [speaker isKindOfClass:NSString.class] ? speaker
							  : [speaker isKindOfClass:NSNumber.class] ? [speaker stringValue] : nil;
		[spans addObject:[NFKAudioSegment segmentWithStartSeconds:[entry[@"start"] doubleValue]
													   endSeconds:[entry[@"end"] doubleValue]
															label:text
													   confidence:confidence
														  speaker:speakerName]];
	}
	return spans;
}

// A reply that times words but not segments (xAI) is grouped into turns: a turn ends where the
// speaker changes or a word closes a sentence.
- (NSArray<NFKAudioSegment *> *)turnsFromWords:(NSArray<NFKAudioSegment *> *)words
{
	NSMutableArray<NFKAudioSegment *> *turns = [NSMutableArray array];
	NSMutableArray<NSString *> *pieces = [NSMutableArray array];
	NFKAudioSegment *first = nil;
	double confidenceSum = 0;
	NSCharacterSet *sentenceEnds = [NSCharacterSet characterSetWithCharactersInString:@".?!"];
	for (NSUInteger index = 0; index < words.count; index++) {
		NFKAudioSegment *word = words[index];
		first = first ?: word;
		[pieces addObject:word.label ?: @""];
		confidenceSum += word.confidence;
		NFKAudioSegment *next = index + 1 < words.count ? words[index + 1] : nil;
		BOOL speakerChanges = next != nil && !(next.speaker == word.speaker || [next.speaker isEqual:word.speaker]);
		BOOL closesSentence = word.label.length > 0
			&& [sentenceEnds characterIsMember:[word.label characterAtIndex:word.label.length - 1]];
		if (next == nil || speakerChanges || closesSentence) {
			[turns addObject:[NFKAudioSegment segmentWithStartSeconds:first.startSeconds
														   endSeconds:word.endSeconds
																label:[pieces componentsJoinedByString:@" "]
														   confidence:confidenceSum / pieces.count
															  speaker:first.speaker]];
			[pieces removeAllObjects];
			first = nil;
			confidenceSum = 0;
		}
	}
	return turns;
}

#pragma mark Streaming

// OpenAI streams transcript.text.delta and ends with transcript.text.done; Mistral streams
// transcription.text.delta and transcription.segment and ends with transcription.done. An event of
// type error, or one that carries an error, is the failure the job ends with. Returns whether the event
// changed the text.
- (BOOL)applyStreamEvent:(NSDictionary *)event toState:(NFKTranscriptionStreamState *)state
{
	if (state.failure != nil) {
		return NO;
	}
	if (NFKRemoteReportsError(event[@"error"])) {
		[self setStreamFailureWithMessage:[self reportedMessageIn:event] toState:state];
		return NO;
	}
	if (self.apiStyle == NFKRemoteTranscriptionAPIStyleMeta) {
		return [self applyMetaStreamEvent:event toState:state];
	}
	NSString *type = [event[@"type"] isKindOfClass:NSString.class] ? event[@"type"] : @"";
	if ([type isEqualToString:@"error"]) {
		[self setStreamFailureWithMessage:event[@"message"] toState:state];
		return NO;
	}
	if ([type hasSuffix:@".text.delta"] && [event[@"delta"] isKindOfClass:NSString.class]) {
		[state.text appendString:event[@"delta"]];
		return YES;
	}
	if ([type isEqualToString:@"transcription.segment"]) {
		[state.segments addObject:event];
		return NO;
	}
	if ([type isEqualToString:@"transcript.text.done"] || [type isEqualToString:@"transcription.done"]) {
		state.finalBody = event;
	}
	return NO;
}

- (void)setStreamFailureWithMessage:(nullable id)message toState:(NFKTranscriptionStreamState *)state
{
	BOOL readable = [message isKindOfClass:NSString.class] && [message length] > 0;
	state.failure = [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure
											   reason:readable ? message : @"the transcription stream reported an error"];
}

- (nullable NFKInferenceResult *)resultFromStreamState:(NFKTranscriptionStreamState *)state error:(NSError * _Nullable *)outError
{
	if (self.apiStyle == NFKRemoteTranscriptionAPIStyleMeta) {
		return [self resultFromBody:[self metaBodyFromStreamState:state] error:outError];
	}
	NSMutableDictionary *body = [state.finalBody mutableCopy] ?: [NSMutableDictionary dictionary];
	if (![body[@"text"] isKindOfClass:NSString.class]) {
		body[@"text"] = [state.text copy];
	}
	if (body[@"segments"] == nil && state.segments.count > 0) {
		body[@"segments"] = [state.segments copy];
	}
	return [self resultFromBody:body error:outError];
}

#pragma mark Meta's event stream

- (BOOL)appendsPartialsForRequest:(NFKInferenceRequest *)request
{
	id mode = request.parameters[@"partialMode"];
	return [mode isKindOfClass:NSString.class] && [mode caseInsensitiveCompare:@"DELTA"] == NSOrderedSame;
}

// Meta names an event on the SSE event line and again as the data object's type. The line's name
// stands in for an object that carries no type.
- (void)readEventNameInLine:(NSString *)line toState:(NFKTranscriptionStreamState *)state
{
	if (self.apiStyle != NFKRemoteTranscriptionAPIStyleMeta) {
		return;
	}
	if ([line hasPrefix:@"event:"]) {
		state.eventName = [[line substringFromIndex:6] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
	} else if (line.length == 0) {
		state.eventName = nil;
	}
}

/*! Applies one ServerMessage event and returns whether it changed the text.
	- speechStart → opens the turn, which starts at audioProcessedMs.
	- transcript → the open turn's partial, replaced, or extended under partialMode DELTA. A final
	  one carries the complete text under both modes.
	- speaker → the open turn's label.
	- speechEnd → the turn ends at audioProcessedMs.
	- speechComplete → the turn's finished transcript, found by turnId because turns overlap.
	- error → the failure the job ends with. Later events are not read.
	- audioProgress, or a type the backend does not know → no change. */
- (BOOL)applyMetaStreamEvent:(NSDictionary *)event toState:(NFKTranscriptionStreamState *)state
{
	NSString *type = [event[@"type"] isKindOfClass:NSString.class] ? event[@"type"] : state.eventName;
	NSNumber *processed = [event[@"audioProcessedMs"] isKindOfClass:NSNumber.class] ? event[@"audioProcessedMs"] : nil;
	NSString *transcript = [event[@"transcript"] isKindOfClass:NSString.class] ? event[@"transcript"] : nil;
	if ([type isEqualToString:@"error"]) {
		state.failure = [self errorForMetaErrorEvent:event];
		return NO;
	}
	if ([type isEqualToString:@"speechStart"]) {
		state.openTurn = [state turnWithIdentifier:event[@"turnId"]];
		state.openTurn.startMilliseconds = processed;
		return NO;
	}
	if ([type isEqualToString:@"speechEnd"]) {
		[state turnWithIdentifier:event[@"turnId"]].endMilliseconds = processed;
		return NO;
	}
	if ([type isEqualToString:@"speaker"]) {
		state.openTurn.speaker = [event[@"label"] isKindOfClass:NSString.class] ? event[@"label"] : nil;
		return NO;
	}
	if ([type isEqualToString:@"transcript"] && transcript != nil) {
		NSMutableString *partial = [state turnForPartials].partial;
		BOOL final = [event[@"final"] isKindOfClass:NSNumber.class] && [event[@"final"] boolValue];
		if (state.appendsPartials && !final) {
			[partial appendString:transcript];
		} else {
			[partial setString:transcript];
		}
	} else if ([type isEqualToString:@"speechComplete"] && transcript != nil) {
		[state turnWithIdentifier:event[@"turnId"]].transcript = transcript;
	} else {
		return NO;
	}
	NSString *text = [self metaTranscriptOfStreamState:state];
	if ([text isEqualToString:state.text]) {
		return NO;
	}
	[state.text setString:text];
	return YES;
}

// The turns' texts in arrival order, joined by a space as the buffered reply's transcript is.
- (NSString *)metaTranscriptOfStreamState:(NFKTranscriptionStreamState *)state
{
	NSMutableArray<NSString *> *pieces = [NSMutableArray array];
	for (NFKMetaTranscriptionTurn *turn in state.turns) {
		if (turn.text.length > 0) {
			[pieces addObject:turn.text];
		}
	}
	return [pieces componentsJoinedByString:@" "];
}

/*! The stream in the buffered reply's shape, so both read through resultFromMetaBody:. The stream
	carries no sessionId and no audioDurationMs. */
- (NSDictionary<NSString *, id> *)metaBodyFromStreamState:(NFKTranscriptionStreamState *)state
{
	NSMutableArray<NSDictionary *> *turns = [NSMutableArray array];
	for (NFKMetaTranscriptionTurn *turn in state.turns) {
		if (turn.identifier == nil) {
			continue;
		}
		NSMutableDictionary<NSString *, id> *entry = [NSMutableDictionary dictionary];
		entry[@"turnId"] = turn.identifier;
		entry[@"startMs"] = turn.startMilliseconds;
		entry[@"endMs"] = turn.endMilliseconds;
		entry[@"transcript"] = turn.text;
		entry[@"speaker"] = turn.speaker;
		[turns addObject:entry];
	}
	return @{ @"transcript": [self metaTranscriptOfStreamState:state], @"turns": turns };
}

// The event carries the error type an HTTP status carries on the buffered reply, so the code follows
// the transport's split: change the request, back off, or neither.
- (NSError *)errorForMetaErrorEvent:(NSDictionary *)event
{
	NSString *message = [event[@"message"] isKindOfClass:NSString.class] && [event[@"message"] length] > 0
		? event[@"message"] : @"the transcription stream reported an error";
	NSString *errorType = [event[@"errorType"] isKindOfClass:NSString.class] ? event[@"errorType"] : @"";
	NFKInferenceError code = [errorType isEqualToString:@"invalid_request_error"] ? kNFKError_InferenceRefused
						   : [errorType isEqualToString:@"rate_limit_error"] ? kNFKError_InferenceRateLimited
						   : kNFKError_InferenceBackendFailure;
	NSMutableDictionary<NSString *, id> *userInfo = [NSMutableDictionary dictionaryWithObject:message forKey:NSLocalizedDescriptionKey];
	NSData *body = [NSJSONSerialization isValidJSONObject:event]
		? [NSJSONSerialization dataWithJSONObject:event options:NSJSONWritingSortedKeys error:NULL] : nil;
	if (body != nil) {
		userInfo[NFKRemoteErrorBodyKey] = [[NSString alloc] initWithData:body encoding:NSUTF8StringEncoding];
	}
	return [NSError errorWithDomain:NFKInferenceErrorDomain code:code userInfo:userInfo];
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

- (BOOL)setError:(NSError * _Nullable *)outError code:(NSInteger)code reason:(NSString *)reason
{
	if (outError != NULL) {
		*outError = [NSError errorWithDomain:NFKInferenceErrorDomain
										code:code
									userInfo:@{ NSLocalizedDescriptionKey: reason }];
	}
	return NO;
}

- (BOOL)propagateError:(nullable NSError *)error to:(NSError * _Nullable *)outError
{
	if (outError == NULL) {
		return NO;
	}
	*outError = error != nil ? error
							: [NSError errorWithDomain:NFKInferenceErrorDomain
												  code:kNFKError_InferenceBackendFailure
											  userInfo:@{ NSLocalizedDescriptionKey: @"the transcription call failed" }];
	return NO;
}

@end

#pragma mark - Batches

@implementation NFKRemoteTranscriptionBackend (NFKRemoteBatch)

- (nullable NSString *)batchModelName
{
	return self.modelName;
}

// A batched request carries no file part, so the clip goes by its URL in a JSON body built from the
// fields a run sends: a repeated name, or one spelled with [], is a list; true and false are booleans;
// a temperature is a number.
- (nullable NSURLRequest *)batchURLRequestForRequest:(NFKInferenceRequest *)request error:(NSError * _Nullable *)outError
{
	NFKTranscriptionAudio *audio = [self audioForRequest:request];
	if (audio.remoteURL == nil || self.audioURLFieldName == nil) {
		[self setError:outError code:kNFKError_InferenceMissingInput reason:@"a batched transcription reads its audio from a URL under NFKInputAudio"];
		return nil;
	}
	NSMutableDictionary<NSString *, id> *body = [NSMutableDictionary dictionary];
	NSMutableSet<NSString *> *lists = [NSMutableSet set];
	for (NSArray<NSString *> *field in [self fieldsForRequest:request streaming:NO]) {
		BOOL bracketed = [field[0] hasSuffix:@"[]"];
		NSString *name = bracketed ? [field[0] substringToIndex:field[0].length - 2] : field[0];
		id value = [field[1] isEqualToString:@"true"] ? @YES : [field[1] isEqualToString:@"false"] ? @NO
				 : [name isEqualToString:@"temperature"] ? @(field[1].doubleValue) : field[1];
		if (bracketed || body[name] != nil || [lists containsObject:name]) {
			NSMutableArray *list = [body[name] isKindOfClass:NSArray.class] ? [body[name] mutableCopy]
								 : body[name] != nil ? [NSMutableArray arrayWithObject:body[name]] : [NSMutableArray array];
			[list addObject:value];
			body[name] = list;
			[lists addObject:name];
		} else {
			body[name] = value;
		}
	}
	body[self.audioURLFieldName] = audio.remoteURL.absoluteString;
	NSData *payload = [NFKRemoteTransport JSONDataWithObject:body error:outError];
	if (payload == nil) {
		return nil;
	}
	NSMutableURLRequest *urlRequest = [NSMutableURLRequest requestWithURL:[self requestURL]];
	urlRequest.HTTPMethod = @"POST";
	urlRequest.HTTPBody = payload;
	return urlRequest;
}

- (nullable NFKInferenceResult *)batchResultForReply:(NSDictionary *)reply
											 request:(NFKInferenceRequest *)request
											   error:(NSError * _Nullable *)outError
{
	return [self resultFromBody:reply error:outError];
}

@end
