//
//  NFKRealtimeSession.m
//  InferKit
//

#import <InferKit/NFKRealtimeSession.h>
#import <InferKit/NFKRemoteProvider.h>
#import <InferKit/NFKRemoteTransport.h>
#import <InferKit/NFKErrors.h>
#import <InferKit/NFKImageCoding.h>
#import "NFKRemoteTransportPrivate.h"
#import "NFKRemoteModelRules.h"
#import "NFKWebRTCConnection.h"

#pragma mark - WebSocket

/*! The largest message a socket receives. Foundation's 1 MiB default fails the socket on a message that
	carries a generated image or a long reply's whole output. */
static const NSInteger NFKRealtimeMaximumMessageSize = 64 * 1024 * 1024;

@interface NFKRealtimeWebSocket ()
@property (nonatomic, strong) NSURLRequest *request;
@property (nonatomic, strong) NSURLSession *session;
@property (nonatomic, strong, nullable) NSURLSessionWebSocketTask *task;
@property (nonatomic, copy, nullable) void (^messageHandler)(NSString * _Nullable, NSData * _Nullable);
@property (nonatomic, copy, nullable) void (^closeHandler)(NSError * _Nullable);
@end

@implementation NFKRealtimeWebSocket

- (instancetype)initWithRequest:(NSURLRequest *)request session:(nullable NSURLSession *)session
{
	self = [super init];
	if (self != nil) {
		_request = request;
		_session = session ?: NSURLSession.sharedSession;
	}
	return self;
}

- (void)openWithMessageHandler:(void (^)(NSString * _Nullable, NSData * _Nullable))messageHandler
				  closeHandler:(void (^)(NSError * _Nullable))closeHandler
{
	self.messageHandler = messageHandler;
	self.closeHandler = closeHandler;
	NSError *refusal = [self pinRefusal];
	if (refusal != nil) {
		// Asynchronous, as a network failure arrives, so the caller's connect finishes first.
		dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
			[self finishWithError:refusal];
		});
		return;
	}
	self.task = [self.session webSocketTaskWithRequest:self.request];
	self.task.maximumMessageSize = NFKRealtimeMaximumMessageSize;
	[self.task resume];
	[self receive];
}

- (nullable NSError *)pinRefusal
{
	return NFKRemotePinPreflightError(self.session, self.request.URL, @"wss");
}

// One receive per message; the next is asked for once this one is handled.
- (void)receive
{
	__weak NFKRealtimeWebSocket *weakSelf = self;
	[self.task receiveMessageWithCompletionHandler:^(NSURLSessionWebSocketMessage *message, NSError *error) {
		NFKRealtimeWebSocket *socket = weakSelf;
		if (socket == nil) {
			return;
		}
		if (error != nil) {
			[socket finishWithError:[socket errorForCloseCode:socket.task.closeCode reason:socket.task.closeReason receiveError:error]];
			return;
		}
		if (socket.messageHandler != nil) {
			socket.messageHandler(message.string, message.data);
		}
		[socket receive];
	}];
}

// A close frame from the service fails the pending receive with ENOTCONN, whatever its code; the
// task's close code tells a normal end from a refusal. The code is 0 when no close frame arrived.
- (nullable NSError *)errorForCloseCode:(NSURLSessionWebSocketCloseCode)closeCode reason:(nullable NSData *)reason receiveError:(NSError *)error
{
	if (closeCode == NSURLSessionWebSocketCloseCodeNormalClosure) {
		return nil;
	}
	if (closeCode == NSURLSessionWebSocketCloseCodeInvalid) {
		return error;
	}
	NSString *text = reason.length > 0 ? [[NSString alloc] initWithData:reason encoding:NSUTF8StringEncoding] : nil;
	NSString *description = [NSString stringWithFormat:@"the realtime service closed the socket with code %ld", (long)closeCode];
	if (text.length > 0) {
		description = [description stringByAppendingFormat:@": %@", text];
	}
	return [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:description];
}

- (void)finishWithError:(nullable NSError *)error
{
	void (^handler)(NSError * _Nullable) = self.closeHandler;
	self.closeHandler = nil;
	self.messageHandler = nil;
	if (handler != nil) {
		handler(error);
	}
}

- (void)sendText:(NSString *)text
{
	[self.task sendMessage:[[NSURLSessionWebSocketMessage alloc] initWithString:text] completionHandler:^(NSError *error) {}];
}

- (void)sendData:(NSData *)data
{
	[self.task sendMessage:[[NSURLSessionWebSocketMessage alloc] initWithData:data] completionHandler:^(NSError *error) {}];
}

- (void)close
{
	[self.task cancelWithCloseCode:NSURLSessionWebSocketCloseCodeNormalClosure reason:nil];
	[self finishWithError:nil];
}

@end

#pragma mark - Session

@interface NFKRealtimeSession ()
@property (nonatomic, strong, nullable) id<NFKRealtimeSocket> socket;
@property (nonatomic, readwrite, getter=isConnected) BOOL connected;
@property (nonatomic, readwrite, strong, nullable) NFKWebRTCRuntime *webRTCRuntime;
/*! The socket of a session with a webRTCRuntime, under the type that carries its media. */
@property (nonatomic, strong, nullable) NFKWebRTCConnection *webRTCConnection;
/*! A Gemini Live turn completed while its interaction was IN_PROGRESS; the turn reports at IDLE. */
@property (nonatomic, assign) BOOL geminiTurnAwaitsIdle;
/*! Meta's service answered the handshake with its {sessionId}, after which it takes audio. The three
	Meta properties are read and written inside @synchronized (self): appendAudio: runs on the caller's
	thread and the acknowledgement on the socket's queue. */
@property (nonatomic, assign) BOOL metaHandshakeAcknowledged;
/*! Audio appended before Meta's acknowledgement, in the order it was appended. */
@property (nonatomic, strong, nullable) NSMutableArray<NSData *> *metaHeldAudio;
/*! finishInput ran before Meta's acknowledgement; endStream follows the held audio. */
@property (nonatomic, assign) BOOL metaEndStreamHeld;
/*! The service does not take events yet, so sendEvent: holds them: a Live Interactions connect is creating
	its interaction, or a GPT-Live session has not started. This property and the two after it are read and
	written inside @synchronized (self): the hold ends on another queue while the caller keeps sending. */
@property (nonatomic, assign) BOOL holdsEvents;
/*! The held events as JSON text, in the order they were sent. */
@property (nonatomic, strong, nullable) NSMutableArray<NSString *> *heldEvents;
/*! Counts connects and closes, so a creation or a socket's close that arrives after a later close or
	connect leaves that later one alone. */
@property (nonatomic, assign) NSUInteger connectionGeneration;
/*! The source (user, model) of each open Live Interactions transcript, by transcript_id. Touched on the
	socket's queue alone. */
@property (nonatomic, strong, nullable) NSMutableDictionary<NSString *, NSString *> *interactionTranscriptSources;
@end

@implementation NFKRealtimeSession

+ (nullable instancetype)sessionForProvider:(NFKRemoteProvider *)provider
								   apiStyle:(NFKRealtimeAPIStyle)apiStyle
									 apiKey:(nullable NSString *)apiKey
								  modelName:(nullable NSString *)modelName
{
	NSURL *endpoint = [self endpointForProvider:provider apiStyle:apiStyle];
	if (endpoint == nil) {
		return nil;
	}
	NFKRealtimeSession *session = [[self alloc] init];
	session.apiStyle = apiStyle;
	session.endpointURL = endpoint;
	session.URLSession = NFKRemotePinnedSessionForProvider(provider);
	session.apiKey = apiKey;
	session.modelName = modelName;
	return session;
}

+ (nullable instancetype)webRTCSessionForProvider:(NFKRemoteProvider *)provider
										 apiStyle:(NFKRealtimeAPIStyle)apiStyle
										   apiKey:(nullable NSString *)apiKey
										modelName:(nullable NSString *)modelName
										  runtime:(nullable NFKWebRTCRuntime *)runtime
											error:(NSError **)outError
{
	NFKRealtimeSession *session = apiStyle == NFKRealtimeAPIStyleOpenAILive
		? [self sessionForProvider:provider apiStyle:apiStyle apiKey:apiKey modelName:modelName] : nil;
	if (session == nil) {
		if (outError != NULL) {
			*outError = [NFKRemoteTransport errorWithCode:kNFKError_InferenceUnsupported
												   reason:@"InferKit speaks WebRTC to OpenAI's GPT-Live alone (NFKRealtimeAPIStyleOpenAILive on the openai provider)."];
		}
		return nil;
	}
	session.webRTCRuntime = runtime ?: [NFKWebRTCRuntime availableRuntimeWithError:outError];
	return session.webRTCRuntime != nil ? session : nil;
}

// Each style's socket lives beside its provider's HTTPS base, on the wss (or, locally, ws) scheme.
+ (nullable NSURL *)endpointForProvider:(NFKRemoteProvider *)provider apiStyle:(NFKRealtimeAPIStyle)apiStyle
{
	NSString *identifier = provider.identifier;
	NSDictionary<NSNumber *, NSArray<NSString *> *> *routes = @{
		@(NFKRealtimeAPIStyleOpenAIConversation): @[ @"openai", @"realtime" ],
		@(NFKRealtimeAPIStyleOpenAITranscription): @[ @"openai", @"realtime" ],
		@(NFKRealtimeAPIStyleOpenAITranslation): @[ @"openai", @"realtime/translations" ],
		@(NFKRealtimeAPIStyleXAIConversation): @[ @"xai", @"realtime" ],
		@(NFKRealtimeAPIStyleXAITranscription): @[ @"xai", @"stt" ],
		@(NFKRealtimeAPIStyleXAISpeech): @[ @"xai", @"tts" ],
		@(NFKRealtimeAPIStyleMistralTranscription): @[ @"mistral", @"audio/transcriptions/realtime" ],
		@(NFKRealtimeAPIStyleTogetherTranscription): @[ @"together", @"realtime" ],
		@(NFKRealtimeAPIStyleTogetherSpeech): @[ @"together", @"audio/speech/websocket" ],
		@(NFKRealtimeAPIStyleVLLMTranscription): @[ @"vllm", @"realtime" ],
		@(NFKRealtimeAPIStyleMetaTranscription): @[ @"meta", @"asr/realtime" ],
		@(NFKRealtimeAPIStyleOpenAILive): @[ @"openai", @"live/sessions" ],
	};
	if (apiStyle == NFKRealtimeAPIStyleGeminiLive || apiStyle == NFKRealtimeAPIStyleGeminiLiveMusic) {
		if (![identifier isEqualToString:@"gemini"]) {
			return nil;
		}
		NSString *method = apiStyle == NFKRealtimeAPIStyleGeminiLive
			? @"v1beta.GenerativeService.BidiGenerateContent" : @"v1alpha.GenerativeService.BidiGenerateMusic";
		return [NSURL URLWithString:[@"wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage." stringByAppendingString:method]];
	}
	if (apiStyle == NFKRealtimeAPIStyleGeminiLiveInteractions) {
		return [identifier isEqualToString:@"gemini"] ? [NSURL URLWithString:@"wss://generativelanguage.googleapis.com/v1beta/interactions/live"] : nil;
	}
	NSArray<NSString *> *route = routes[@(apiStyle)];
	if (route == nil || ![route[0] isEqualToString:identifier]) {
		return nil;
	}
	NSURLComponents *components = [NSURLComponents componentsWithURL:[provider URLForPath:route[1]] resolvingAgainstBaseURL:NO];
	components.scheme = [components.scheme isEqualToString:@"http"] ? @"ws" : @"wss";
	return components.URL;
}

- (NSUInteger)inputSampleRate
{
	if (_inputSampleRate > 0) {
		return _inputSampleRate;
	}
	switch (self.apiStyle) {
		case NFKRealtimeAPIStyleOpenAIConversation:
		case NFKRealtimeAPIStyleOpenAITranscription:
		case NFKRealtimeAPIStyleOpenAITranslation:
		case NFKRealtimeAPIStyleXAIConversation:
		case NFKRealtimeAPIStyleMetaTranscription:
		case NFKRealtimeAPIStyleOpenAILive:
			return 24000;
		default:
			return 16000;
	}
}

- (NSUInteger)outputSampleRate
{
	switch (self.apiStyle) {
		case NFKRealtimeAPIStyleGeminiLiveMusic:
			return 48000;
		case NFKRealtimeAPIStyleOpenAILive:
			return self.inputSampleRate;
		default:
			return 24000;
	}
}

#pragma mark Connection

- (void)connect
{
	self.geminiTurnAwaitsIdle = NO;
	self.interactionTranscriptSources = [NSMutableDictionary dictionary];
	[self resetMetaHandshake];
	NSUInteger generation = [self beginConnectionGeneration];
	if (self.apiStyle == NFKRealtimeAPIStyleGeminiLiveInteractions && self.interactionIdentifier.length == 0) {
		[self createInteractionThenOpenForGeneration:generation];
		return;
	}
	if (self.apiStyle == NFKRealtimeAPIStyleOpenAILive) {
		[self holdEvents];
	}
	[self openSocketForGeneration:generation];
}

- (NSUInteger)beginConnectionGeneration
{
	@synchronized (self) {
		self.connectionGeneration += 1;
		[self discardHeldEvents];
		return self.connectionGeneration;
	}
}

- (void)holdEvents
{
	@synchronized (self) {
		self.holdsEvents = YES;
		self.heldEvents = [NSMutableArray array];
	}
}

// Sends inside the lock, so an event sent from another thread meanwhile follows the held ones.
- (void)releaseHeldEvents
{
	@synchronized (self) {
		for (NSString *text in self.heldEvents) {
			[self.socket sendText:text];
		}
		[self discardHeldEvents];
	}
}

- (void)discardHeldEvents
{
	@synchronized (self) {
		self.holdsEvents = NO;
		self.heldEvents = nil;
	}
}

- (void)discardHeldEventsForGeneration:(NSUInteger)generation
{
	@synchronized (self) {
		if (generation == self.connectionGeneration) {
			[self discardHeldEvents];
		}
	}
}

- (void)openSocketForGeneration:(NSUInteger)generation
{
	NSDictionary *message = [self configurationMessage];
	NSError *encodeError = nil;
	NSString *configuration = message != nil ? [self textForEvent:message error:&encodeError] : nil;
	if (message != nil && configuration == nil) {
		[self discardHeldEventsForGeneration:generation];
		[self failConnectionWithError:encodeError];
		return;
	}
	if (self.webRTCRuntime != nil) {
		// The configuration travels with the offer, and the service refuses a session.start.
		self.webRTCConnection = [self webRTCConnectionStartingSession:message[@"session"]];
		self.socket = self.webRTCConnection;
		configuration = nil;
	} else {
		self.socket = [self socketForRequest:[self connectionRequest]];
	}
	__weak NFKRealtimeSession *weakSelf = self;
	[self.socket openWithMessageHandler:^(NSString * _Nullable text, NSData * _Nullable data) {
		[weakSelf receiveText:text data:data];
	} closeHandler:^(NSError * _Nullable error) {
		NFKRealtimeSession *session = weakSelf;
		session.connected = NO;
		[session discardHeldEventsForGeneration:generation];
		if (error != nil && session.errorHandler != nil) {
			session.errorHandler(error);
		}
		if (session.closeHandler != nil) {
			session.closeHandler(error);
		}
	}];
	self.connected = YES;
	// Sent past the hold, so interaction.connect or session.start precedes the held events.
	if (configuration != nil) {
		[self.socket sendText:configuration];
	}
}

#pragma mark GPT-Live over WebRTC

- (NFKWebRTCConnection *)webRTCConnectionStartingSession:(NSDictionary *)start
{
	NSURLRequest *request = [self webRTCSessionRequest];
	NSURLSession *URLSession = self.URLSession ?: NSURLSession.sharedSession;
	NFKWebRTCConnection *connection = [[NFKWebRTCConnection alloc] initWithRuntime:self.webRTCRuntime channelLabel:@"oai-events"
																		sampleRate:self.inputSampleRate
																		  exchange:^NSString *(NSString *offer, NSError **outError) {
		return [NFKRealtimeSession answerToOffer:offer startingSession:start request:request URLSession:URLSession error:outError];
	}];
	__weak NFKRealtimeSession *weakSelf = self;
	connection.audioHandler = ^(NSData *pcm) {
		NFKRealtimeSession *session = weakSelf;
		if (session.audioHandler != nil) {
			session.audioHandler(pcm);
		}
	};
	return connection;
}

// The URL the WebSocket opens takes a WebRTC offer as a POST, on https (http for ws).
- (NSURLRequest *)webRTCSessionRequest
{
	NSURLComponents *components = [NSURLComponents componentsWithURL:self.endpointURL resolvingAgainstBaseURL:NO];
	components.scheme = [components.scheme isEqualToString:@"ws"] ? @"http" : @"https";
	NSMutableURLRequest *request = [NSMutableURLRequest requestWithURL:components.URL];
	request.HTTPMethod = @"POST";
	[request setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
	if (self.apiKey.length > 0) {
		[request setValue:[@"Bearer " stringByAppendingString:self.apiKey] forHTTPHeaderField:@"Authorization"];
	}
	return request;
}

+ (nullable NSString *)answerToOffer:(NSString *)offer
					 startingSession:(NSDictionary *)start
							 request:(NSURLRequest *)request
						  URLSession:(NSURLSession *)URLSession
							   error:(NSError **)outError
{
	NSError *error = nil;
	NSString *answer = nil;
	NSMutableURLRequest *posted = [request mutableCopy];
	posted.HTTPBody = [NFKRemoteTransport JSONDataWithObject:@{ @"session": start, @"transport": @{ @"type": @"webrtc", @"sdp": offer } } error:&error];
	if (posted.HTTPBody != nil) {
		NSHTTPURLResponse *response = nil;
		NSData *data = [NFKRemoteTransport sendRequest:posted session:URLSession response:&response error:&error];
		error = data != nil ? [NFKRemoteTransport errorForResponse:response data:data] : error;
		if (data != nil && error == nil) {
			id reply = [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
			id transport = [reply isKindOfClass:NSDictionary.class] ? reply[@"transport"] : nil;
			id description = [transport isKindOfClass:NSDictionary.class] ? transport[@"sdp"] : nil;
			answer = [description isKindOfClass:NSString.class] ? description : nil;
			if (answer == nil) {
				error = [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"The session was created without a WebRTC answer."];
			}
		}
	}
	if (answer == nil && outError != NULL) {
		*outError = error;
	}
	return answer;
}

#pragma mark Live Interactions creation

// The interaction is created over REST before the socket opens; events sent meanwhile are held and
// follow interaction.connect. A token minted for one interaction cannot create another.
- (void)createInteractionThenOpenForGeneration:(NSUInteger)generation
{
	if (self.usesInteractionAuthToken) {
		NSError *error = [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure
													reason:@"An auth_tokens/… key reaches only the interaction it was minted for; set interactionIdentifier."];
		[self failConnectionWithError:error];
		return;
	}
	NSError *encodeError = nil;
	NSURLRequest *request = [self interactionCreationRequestWithError:&encodeError];
	if (request == nil) {
		[self failConnectionWithError:encodeError];
		return;
	}
	[self holdEvents];
	NSURLSession *URLSession = self.URLSession ?: NSURLSession.sharedSession;
	dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
		NSError *error = nil;
		NSHTTPURLResponse *response = nil;
		NSData *data = [NFKRemoteTransport sendRequest:request session:URLSession response:&response error:&error];
		error = data != nil ? [NFKRemoteTransport errorForResponse:response data:data] : error;
		id reply = data != nil ? [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL] : nil;
		NSString *identifier = [reply isKindOfClass:NSDictionary.class] && [reply[@"id"] isKindOfClass:NSString.class] ? reply[@"id"] : nil;
		if (error != nil) {
			identifier = nil;
		} else if (identifier == nil) {
			error = [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"The interaction was created without an id."];
		}
		[self finishInteractionCreationWithIdentifier:identifier error:error generation:generation];
	});
}

- (void)finishInteractionCreationWithIdentifier:(nullable NSString *)identifier error:(nullable NSError *)error generation:(NSUInteger)generation
{
	@synchronized (self) {
		if (generation != self.connectionGeneration) {
			return;
		}
		if (identifier == nil) {
			[self discardHeldEvents];
		}
	}
	if (identifier == nil) {
		[self failConnectionWithError:error];
		return;
	}
	self.interactionIdentifier = identifier;
	[self openSocketForGeneration:generation];
	[self releaseHeldEvents];
}

- (void)failConnectionWithError:(NSError *)error
{
	self.connected = NO;
	[self.handlerQueue addOperationWithBlock:^{
		if (self.errorHandler != nil) {
			self.errorHandler(error);
		}
		if (self.closeHandler != nil) {
			self.closeHandler(error);
		}
	}];
}

/*! The queue the socket's messages arrive on, for a failure found on the caller's thread. */
- (NSOperationQueue *)handlerQueue
{
	return (self.URLSession ?: NSURLSession.sharedSession).delegateQueue;
}

// POST …/v1beta/interactions beside the socket's …/v1beta/interactions/live, on https (http for ws).
- (nullable NSURLRequest *)interactionCreationRequestWithError:(NSError * _Nullable *)outError
{
	NSData *body = [NFKRemoteTransport JSONDataWithObject:[self interactionCreationBody] error:outError];
	if (body == nil) {
		return nil;
	}
	NSURLComponents *components = [NSURLComponents componentsWithURL:self.endpointURL.URLByDeletingLastPathComponent resolvingAgainstBaseURL:NO];
	components.scheme = [components.scheme isEqualToString:@"ws"] ? @"http" : @"https";
	components.query = nil;
	NSString *path = components.path;
	components.path = [path hasSuffix:@"/"] ? [path substringToIndex:path.length - 1] : path;
	NSMutableURLRequest *request = [NSMutableURLRequest requestWithURL:components.URL];
	request.HTTPMethod = @"POST";
	[request setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
	if (self.apiKey.length > 0) {
		[request setValue:self.apiKey forHTTPHeaderField:@"x-goog-api-key"];
	}
	request.HTTPBody = body;
	return request;
}

// gemini-live-duplex-1 requires store: false. extraConfiguration's generation_config merges into the
// body's, and its other fields sit at the top level.
- (NSDictionary *)interactionCreationBody
{
	NSMutableDictionary *body = [NSMutableDictionary dictionary];
	body[@"model"] = self.modelName;
	body[@"store"] = @NO;
	if (self.instructions.length > 0) {
		body[@"system_instruction"] = self.instructions;
	}
	if (self.tools.count > 0) {
		body[@"tools"] = [self functionToolsNamedInline:YES];
	}
	NSMutableDictionary *generation = [NSMutableDictionary dictionary];
	NSMutableDictionary *speech = [NSMutableDictionary dictionary];
	speech[@"voice"] = self.voice.length > 0 ? self.voice : nil;
	speech[@"language"] = self.language.length > 0 ? self.language : nil;
	if (speech.count > 0) {
		generation[@"speech_config"] = speech;
	}
	generation[@"audio_config"] = @{ @"input_stream": [NSString stringWithFormat:@"audio/pcm;rate=%lu", (unsigned long)self.inputSampleRate] };
	id extraGeneration = self.extraConfiguration[@"generation_config"];
	if ([extraGeneration isKindOfClass:NSDictionary.class]) {
		[generation addEntriesFromDictionary:extraGeneration];
	}
	body[@"generation_config"] = generation;
	for (NSString *key in self.extraConfiguration) {
		if (![key isEqualToString:@"generation_config"]) {
			body[key] = self.extraConfiguration[key];
		}
	}
	return body;
}

- (BOOL)usesInteractionAuthToken
{
	return self.apiStyle == NFKRealtimeAPIStyleGeminiLiveInteractions && [self.apiKey hasPrefix:@"auth_tokens/"];
}

- (id<NFKRealtimeSocket>)socketForRequest:(NSURLRequest *)request
{
	return [[NFKRealtimeWebSocket alloc] initWithRequest:request session:self.URLSession];
}

// The query each style's handshake reads, and the key: Gemini Live's in the query, Live Interactions' in
// an x-goog-api-key header (a token in the query), Meta's in its first frame, every other's in a bearer
// header.
- (NSURLRequest *)connectionRequest
{
	NSURL *endpoint = self.endpointURL;
	if (self.usesGeminiEphemeralToken && [endpoint.lastPathComponent hasSuffix:@".BidiGenerateContent"]) {
		endpoint = [endpoint.URLByDeletingLastPathComponent URLByAppendingPathComponent:[endpoint.lastPathComponent stringByAppendingString:@"Constrained"]];
	}
	NSURLComponents *components = [NSURLComponents componentsWithURL:endpoint resolvingAgainstBaseURL:NO];
	NSMutableArray<NSURLQueryItem *> *query = [NSMutableArray arrayWithArray:components.queryItems ?: @[]];
	void (^add)(NSString *, id) = ^(NSString *name, id value) {
		if (value != nil) {
			[query addObject:[NSURLQueryItem queryItemWithName:name value:[value description]]];
		}
	};
	switch (self.apiStyle) {
		case NFKRealtimeAPIStyleOpenAIConversation:
		case NFKRealtimeAPIStyleOpenAITranslation:
		case NFKRealtimeAPIStyleXAIConversation:
		case NFKRealtimeAPIStyleMistralTranscription:
			add(@"model", self.modelName);
			break;
		case NFKRealtimeAPIStyleXAITranscription:
			add(@"sample_rate", @(self.inputSampleRate));
			add(@"encoding", @"pcm");
			add(@"interim_results", @"true");
			add(@"language", self.language);
			break;
		case NFKRealtimeAPIStyleXAISpeech:
			add(@"voice", self.voice);
			add(@"language", self.language ?: @"auto");
			add(@"codec", @"pcm");
			add(@"sample_rate", @(self.outputSampleRate));
			break;
		case NFKRealtimeAPIStyleTogetherTranscription:
			add(@"model", self.modelName);
			add(@"input_audio_format", [NSString stringWithFormat:@"pcm_s16le_%lu", (unsigned long)self.inputSampleRate]);
			break;
		case NFKRealtimeAPIStyleTogetherSpeech:
			add(@"model", self.modelName);
			add(@"voice", self.voice);
			break;
		case NFKRealtimeAPIStyleGeminiLive:
		case NFKRealtimeAPIStyleGeminiLiveMusic:
			add(self.usesGeminiEphemeralToken ? @"access_token" : @"key", self.apiKey);
			break;
		case NFKRealtimeAPIStyleGeminiLiveInteractions:
			if (self.usesInteractionAuthToken) {
				add(@"auth_token", self.apiKey);
			}
			break;
		case NFKRealtimeAPIStyleOpenAITranscription:
		case NFKRealtimeAPIStyleVLLMTranscription:
		case NFKRealtimeAPIStyleMetaTranscription:
		case NFKRealtimeAPIStyleOpenAILive:
			break;
	}
	components.queryItems = query.count > 0 ? query : nil;
	NSMutableURLRequest *request = [NSMutableURLRequest requestWithURL:components.URL ?: endpoint];
	if (self.apiKey.length == 0) {
		return request;
	}
	switch (self.apiStyle) {
		case NFKRealtimeAPIStyleGeminiLive:
		case NFKRealtimeAPIStyleGeminiLiveMusic:
		case NFKRealtimeAPIStyleMetaTranscription:
			break;
		case NFKRealtimeAPIStyleGeminiLiveInteractions:
			if (!self.usesInteractionAuthToken) {
				[request setValue:self.apiKey forHTTPHeaderField:@"x-goog-api-key"];
			}
			break;
		default:
			[request setValue:[@"Bearer " stringByAppendingString:self.apiKey] forHTTPHeaderField:@"Authorization"];
			break;
	}
	return request;
}

// An ephemeral token minted by POST /v1beta/auth_tokens is named auth_tokens/…; Google's Live socket
// reads it on the constrained method as access_token.
- (BOOL)usesGeminiEphemeralToken
{
	return self.apiStyle == NFKRealtimeAPIStyleGeminiLive && [self.apiKey hasPrefix:@"auth_tokens/"];
}

// The first message a style sends: the session's configuration, or nil for a style whose handshake
// query carries it.
- (nullable NSDictionary *)configurationMessage
{
	NSMutableDictionary *session = [NSMutableDictionary dictionary];
	NSDictionary *pcmIn = @{ @"type": @"audio/pcm", @"rate": @(self.inputSampleRate) };
	NSDictionary *message = nil;
	switch (self.apiStyle) {
		case NFKRealtimeAPIStyleOpenAIConversation:
		case NFKRealtimeAPIStyleXAIConversation: {
			if (self.apiStyle == NFKRealtimeAPIStyleOpenAIConversation) {
				session[@"type"] = @"realtime";
			}
			session[@"instructions"] = self.instructions;
			NSMutableDictionary *output = [NSMutableDictionary dictionaryWithObject:@{ @"type": @"audio/pcm", @"rate": @(self.outputSampleRate) } forKey:@"format"];
			output[@"voice"] = self.voice;
			session[@"audio"] = @{ @"input": @{ @"format": pcmIn }, @"output": output };
			if (self.tools.count > 0) {
				session[@"tools"] = [self functionToolsNamedInline:YES];
			}
			message = @{ @"type": @"session.update", @"session": session };
			break;
		}
		case NFKRealtimeAPIStyleOpenAITranscription: {
			NSMutableDictionary *transcription = [NSMutableDictionary dictionary];
			transcription[@"model"] = self.modelName;
			if (self.language != nil && NFKRemoteTranscriptionReadsLanguages(self.modelName, self.endpointURL)) {
				transcription[@"languages"] = @[ self.language ];
			} else {
				transcription[@"language"] = self.language;
			}
			session[@"type"] = @"transcription";
			session[@"audio"] = @{ @"input": @{ @"format": pcmIn, @"transcription": transcription } };
			message = @{ @"type": @"session.update", @"session": session };
			break;
		}
		case NFKRealtimeAPIStyleOpenAITranslation:
			session[@"audio"] = @{ @"output": @{ @"language": self.language ?: @"en" } };
			message = @{ @"type": @"session.update", @"session": session };
			break;
		case NFKRealtimeAPIStyleMistralTranscription:
			session[@"audio_format"] = @{ @"encoding": @"pcm_s16le", @"sample_rate": @(self.inputSampleRate) };
			message = @{ @"type": @"session.update", @"session": session };
			break;
		case NFKRealtimeAPIStyleVLLMTranscription:
			message = @{ @"type": @"session.update", @"model": self.modelName ?: @"" };
			break;
		case NFKRealtimeAPIStyleGeminiLive:
			return @{ @"setup": [self geminiLiveSetup] };
		case NFKRealtimeAPIStyleGeminiLiveMusic: {
			NSMutableDictionary *setup = [NSMutableDictionary dictionaryWithObject:[@"models/" stringByAppendingString:self.modelName ?: @""] forKey:@"model"];
			[setup addEntriesFromDictionary:self.extraConfiguration ?: @{}];
			return @{ @"setup": setup };
		}
		case NFKRealtimeAPIStyleMetaTranscription:
			return [self metaHandshake];
		case NFKRealtimeAPIStyleOpenAILive:
			message = @{ @"type": @"session.start", @"session": [self liveSessionStart] };
			break;
		case NFKRealtimeAPIStyleGeminiLiveInteractions:
			return @{ @"event_type": @"interaction.connect", @"id": self.interactionIdentifier ?: @"" };
		case NFKRealtimeAPIStyleXAITranscription:
		case NFKRealtimeAPIStyleXAISpeech:
		case NFKRealtimeAPIStyleTogetherTranscription:
		case NFKRealtimeAPIStyleTogetherSpeech:
			return nil;
	}
	if (self.extraConfiguration.count > 0 && message[@"session"] != nil) {
		NSMutableDictionary *merged = [message[@"session"] mutableCopy];
		[merged addEntriesFromDictionary:self.extraConfiguration];
		NSMutableDictionary *withExtras = [message mutableCopy];
		withExtras[@"session"] = merged;
		return withExtras;
	}
	return message;
}

// GPT-Live's one audio format covers both directions. Over WebRTC the media tracks settle the format, and
// the service refuses one here. Function tools need a Responses delegation, which runs them on the backend
// model the delegation names.
- (NSDictionary *)liveSessionStart
{
	NSMutableDictionary *session = [NSMutableDictionary dictionary];
	session[@"model"] = self.modelName;
	if (self.instructions.length > 0) {
		session[@"instructions"] = self.instructions;
	}
	NSMutableDictionary *audio = [NSMutableDictionary dictionary];
	if (self.webRTCRuntime == nil) {
		audio[@"format"] = @{ @"type": @"audio/pcm", @"rate": @(self.inputSampleRate) };
	}
	if (self.voice.length > 0) {
		audio[@"output"] = @{ @"voice": self.voice };
	}
	session[@"audio"] = audio.count > 0 ? audio : nil;
	if (self.tools.count > 0) {
		session[@"delegation"] = [self liveDelegationWithTools];
	}
	return session;
}

- (NSDictionary *)liveDelegationWithTools
{
	return @{ @"type": @"responses", @"responses": @{ @"model": @"gpt-6-luna", @"tools": [self functionToolsNamedInline:YES] } };
}

// Meta's socket reads the key from this frame and no header. The frame's fields sit at its top level,
// so extraConfiguration (mode, partialMode, keywords, emitAudioProgress) merges there. The encoding is
// named from the rate as given, so a rate the service does not take reaches it and is refused there.
- (NSDictionary *)metaHandshake
{
	NSMutableDictionary *handshake = [NSMutableDictionary dictionary];
	if (self.apiKey.length > 0) {
		handshake[@"authorization"] = @{ @"accessToken": [@"Bearer " stringByAppendingString:self.apiKey] };
	}
	handshake[@"audioEncoding"] = [NSString stringWithFormat:@"PCM_%luKHZ", (unsigned long)(self.inputSampleRate / 1000)];
	handshake[@"model"] = self.modelName;
	if (self.language.length > 0) {
		handshake[@"languageBias"] = @[ self.language ];
	}
	[handshake addEntriesFromDictionary:self.extraConfiguration ?: @{}];
	return handshake;
}

- (void)resetMetaHandshake
{
	@synchronized (self) {
		self.metaHandshakeAcknowledged = NO;
		self.metaHeldAudio = nil;
		self.metaEndStreamHeld = NO;
	}
}

- (void)acknowledgeMetaHandshake
{
	@synchronized (self) {
		if (self.metaHandshakeAcknowledged) {
			return;
		}
		self.metaHandshakeAcknowledged = YES;
		for (NSData *pcm in self.metaHeldAudio) {
			[self.socket sendData:pcm];
		}
		self.metaHeldAudio = nil;
		if (self.metaEndStreamHeld) {
			self.metaEndStreamHeld = NO;
			[self sendEvent:@{ @"type": @"endStream" }];
		}
	}
}

- (void)appendMetaAudio:(NSData *)pcm
{
	@synchronized (self) {
		if (self.metaHandshakeAcknowledged) {
			[self.socket sendData:pcm];
			return;
		}
		if (self.metaHeldAudio == nil) {
			self.metaHeldAudio = [NSMutableArray array];
		}
		[self.metaHeldAudio addObject:[pcm copy]];
	}
}

- (void)finishMetaInput
{
	@synchronized (self) {
		if (self.metaHandshakeAcknowledged) {
			[self sendEvent:@{ @"type": @"endStream" }];
		} else {
			self.metaEndStreamHeld = YES;
		}
	}
}

// Completion follows the mode the handshake asked for: a final transcript event in PUSH_TO_TALK, the
// service's default, and a speechComplete event for each turn in ENDPOINTING and DIARIZATION.
- (BOOL)metaTurnsEndAtSpeechComplete
{
	id mode = self.extraConfiguration[@"mode"];
	return [mode isKindOfClass:NSString.class] && ![mode isEqualToString:@"PUSH_TO_TALK"];
}

// A transcription model (gemini-3.5-transcribe-live) answers in text with the input transcript alone; a
// translation model (gemini-4-live-translate) speaks the language translationConfig names and
// takes neither instructions nor tools. An extra generationConfig merges into the session's own.
- (NSDictionary *)geminiLiveSetup
{
	NSString *model = self.modelName ?: @"";
	BOOL transcribes = [model containsString:@"transcribe"];
	BOOL translates = [model containsString:@"translate"];
	NSMutableDictionary *setup = [NSMutableDictionary dictionaryWithObject:[@"models/" stringByAppendingString:model] forKey:@"model"];
	NSMutableDictionary *generation = [NSMutableDictionary dictionaryWithObject:@[ transcribes ? @"TEXT" : @"AUDIO" ] forKey:@"responseModalities"];
	if (self.voice.length > 0 && !transcribes) {
		generation[@"speechConfig"] = @{ @"voiceConfig": [self geminiVoiceConfiguration] };
	}
	if (translates && self.language.length > 0) {
		generation[@"translationConfig"] = @{ @"targetLanguageCode": self.language };
	}
	NSDictionary *extraGeneration = [self.extraConfiguration[@"generationConfig"] isKindOfClass:NSDictionary.class] ? self.extraConfiguration[@"generationConfig"] : nil;
	[generation addEntriesFromDictionary:extraGeneration ?: @{}];
	setup[@"generationConfig"] = generation;
	if (self.instructions.length > 0 && !translates) {
		setup[@"systemInstruction"] = @{ @"parts": @[ @{ @"text": self.instructions } ] };
	}
	setup[@"inputAudioTranscription"] = transcribes && self.language.length > 0 ? @{ @"languageCodes": @[ self.language ] } : @{};
	if (!transcribes) {
		setup[@"outputAudioTranscription"] = @{};
	}
	if (self.tools.count > 0 && !translates) {
		setup[@"tools"] = [self geminiTools];
	}
	for (NSString *key in self.extraConfiguration) {
		if (![key isEqualToString:@"generationConfig"]) {
			setup[key] = self.extraConfiguration[key];
		}
	}
	return setup;
}

// A preset voice goes by name. A replicated voice's identifier (voice_…) and a stateless voice key
// (voicekey_…) go in voiceConfig.voice.
- (NSDictionary *)geminiVoiceConfiguration
{
	NSString *voice = self.voice;
	if ([voice hasPrefix:@"voice_"] || [voice hasPrefix:@"voicekey_"]) {
		return @{ @"voice": voice };
	}
	return @{ @"prebuiltVoiceConfig": @{ @"voiceName": voice } };
}

- (NSArray<NSDictionary *> *)geminiTools
{
	return self.tools.count > 0 ? @[ @{ @"functionDeclarations": [self functionToolsNamedInline:NO] } ] : @[];
}

// OpenAI's realtime tools are {type: function, name, …}; Gemini's are bare declarations, which may
// state a behavior (NON_BLOCKING, BLOCKING).
- (NSArray<NSDictionary *> *)functionToolsNamedInline:(BOOL)inlineType
{
	NSMutableArray<NSDictionary *> *tools = [NSMutableArray array];
	for (NSDictionary *tool in self.tools) {
		NSMutableDictionary *function = [NSMutableDictionary dictionary];
		if (inlineType) {
			function[@"type"] = @"function";
		} else {
			function[@"behavior"] = tool[@"behavior"];
		}
		function[@"name"] = tool[@"name"];
		function[@"description"] = tool[@"description"];
		function[@"parameters"] = tool[@"parameters"] ?: @{ @"type": @"object", @"properties": @{} };
		[tools addObject:function];
	}
	return tools;
}

#pragma mark Sending

- (nullable NSString *)textForEvent:(NSDictionary *)event error:(NSError * _Nullable *)outError
{
	NSData *json = [NFKRemoteTransport JSONDataWithObject:event error:outError];
	return json != nil ? [[NSString alloc] initWithData:json encoding:NSUTF8StringEncoding] : nil;
}

- (void)sendEvent:(NSDictionary<NSString *, id> *)event
{
	NSError *error = nil;
	NSString *text = [self textForEvent:event error:&error];
	if (text == nil) {
		[self.handlerQueue addOperationWithBlock:^{
			if (self.errorHandler != nil) {
				self.errorHandler(error);
			}
		}];
		return;
	}
	@synchronized (self) {
		if (self.holdsEvents) {
			[self.heldEvents addObject:text];
			return;
		}
	}
	[self.socket sendText:text];
}

- (void)appendAudio:(NSData *)pcm
{
	if (self.webRTCRuntime != nil) {
		[self.webRTCConnection appendAudio:pcm];
		return;
	}
	NSString *encoded = [pcm base64EncodedStringWithOptions:0];
	switch (self.apiStyle) {
		case NFKRealtimeAPIStyleXAITranscription:
			[self.socket sendData:pcm];
			break;
		case NFKRealtimeAPIStyleMetaTranscription:
			[self appendMetaAudio:pcm];
			break;
		case NFKRealtimeAPIStyleGeminiLive: {
			NSString *mimeType = [NSString stringWithFormat:@"audio/pcm;rate=%lu", (unsigned long)self.inputSampleRate];
			[self sendEvent:@{ @"realtimeInput": @{ @"audio": @{ @"data": encoded, @"mimeType": mimeType } } }];
			break;
		}
		case NFKRealtimeAPIStyleOpenAITranslation:
			[self sendEvent:@{ @"type": @"session.input_audio_buffer.append", @"audio": encoded }];
			break;
		case NFKRealtimeAPIStyleMistralTranscription:
			[self sendEvent:@{ @"type": @"input_audio.append", @"audio": encoded }];
			break;
		case NFKRealtimeAPIStyleOpenAILive:
			[self sendEvent:@{ @"type": @"session.input_audio.append", @"audio": encoded }];
			break;
		case NFKRealtimeAPIStyleGeminiLiveInteractions:
			[self sendEvent:@{ @"event_type": @"input.audio.append", @"data": encoded }];
			break;
		case NFKRealtimeAPIStyleXAISpeech:
		case NFKRealtimeAPIStyleTogetherSpeech:
		case NFKRealtimeAPIStyleGeminiLiveMusic:
			break;
		default:
			[self sendEvent:@{ @"type": @"input_audio_buffer.append", @"audio": encoded }];
			break;
	}
}

- (void)appendVideoFrame:(NSData *)image mimeType:(NSString *)mimeType
{
	if (self.webRTCRuntime != nil) {
		CVPixelBufferRef pixelBuffer = [NFKImageCoding pixelBufferWithImageData:image];
		if (pixelBuffer != NULL) {
			[self appendVideoPixelBuffer:pixelBuffer];
			CVPixelBufferRelease(pixelBuffer);
		}
		return;
	}
	NSString *encoded = [image base64EncodedStringWithOptions:0];
	if (self.apiStyle == NFKRealtimeAPIStyleGeminiLive) {
		[self sendEvent:@{ @"realtimeInput": @{ @"video": @{ @"data": encoded, @"mimeType": mimeType } } }];
	} else if (self.apiStyle == NFKRealtimeAPIStyleGeminiLiveInteractions) {
		[self sendEvent:@{ @"event_type": @"input.video.append", @"mime_type": mimeType, @"data": encoded }];
	}
}

- (void)appendVideoPixelBuffer:(CVPixelBufferRef)pixelBuffer
{
	[self.webRTCConnection appendPixelBuffer:pixelBuffer];
}

- (void)commitAudio
{
	switch (self.apiStyle) {
		case NFKRealtimeAPIStyleXAITranscription:
			[self sendEvent:@{ @"type": @"finalize" }];
			break;
		case NFKRealtimeAPIStyleMistralTranscription:
			[self sendEvent:@{ @"type": @"input_audio.flush" }];
			break;
		case NFKRealtimeAPIStyleGeminiLive:
			[self sendEvent:@{ @"realtimeInput": @{ @"audioStreamEnd": @YES } }];
			break;
		case NFKRealtimeAPIStyleOpenAITranslation:
		case NFKRealtimeAPIStyleXAISpeech:
		case NFKRealtimeAPIStyleTogetherSpeech:
		case NFKRealtimeAPIStyleGeminiLiveMusic:
		case NFKRealtimeAPIStyleMetaTranscription:
		case NFKRealtimeAPIStyleOpenAILive:
		case NFKRealtimeAPIStyleGeminiLiveInteractions:
			break;
		default:
			[self sendEvent:@{ @"type": @"input_audio_buffer.commit" }];
			break;
	}
}

- (void)finishInput
{
	switch (self.apiStyle) {
		case NFKRealtimeAPIStyleXAITranscription:
			[self sendEvent:@{ @"type": @"audio.done" }];
			break;
		case NFKRealtimeAPIStyleXAISpeech:
			[self sendEvent:@{ @"type": @"text.done" }];
			break;
		case NFKRealtimeAPIStyleTogetherSpeech:
			[self sendEvent:@{ @"type": @"input_text_buffer.commit" }];
			break;
		case NFKRealtimeAPIStyleMistralTranscription:
			[self sendEvent:@{ @"type": @"input_audio.end" }];
			break;
		case NFKRealtimeAPIStyleVLLMTranscription:
			[self sendEvent:@{ @"type": @"input_audio_buffer.commit", @"final": @YES }];
			break;
		case NFKRealtimeAPIStyleOpenAILive:
			[self finishLiveInput];
			break;
		case NFKRealtimeAPIStyleOpenAITranslation:
			[self sendEvent:@{ @"type": @"session.close" }];
			break;
		case NFKRealtimeAPIStyleGeminiLiveInteractions:
			[self sendEvent:@{ @"event_type": @"interaction.complete" }];
			break;
		case NFKRealtimeAPIStyleGeminiLive:
			[self sendEvent:@{ @"realtimeInput": @{ @"audioStreamEnd": @YES } }];
			break;
		case NFKRealtimeAPIStyleMetaTranscription:
			[self finishMetaInput];
			break;
		default:
			[self commitAudio];
			break;
	}
}

// A WebRTC track carries the appended audio at the pace of real time, so session.close waits for its end.
- (void)finishLiveInput
{
	NSDictionary *event = @{ @"type": @"session.close" };
	NFKWebRTCConnection *connection = self.webRTCConnection;
	if (connection == nil) {
		[self sendEvent:event];
		return;
	}
	__weak NFKRealtimeSession *weakSelf = self;
	[connection performAfterQueuedAudio:^{
		NFKRealtimeSession *session = weakSelf;
		if (session.webRTCConnection == connection) {
			[session sendEvent:event];
		}
	}];
}

- (void)sendText:(NSString *)text
{
	switch (self.apiStyle) {
		case NFKRealtimeAPIStyleXAISpeech:
			[self sendEvent:@{ @"type": @"text.delta", @"delta": text }];
			break;
		case NFKRealtimeAPIStyleTogetherSpeech:
			[self sendEvent:@{ @"type": @"input_text_buffer.append", @"text": text }];
			break;
		case NFKRealtimeAPIStyleGeminiLive:
			[self sendEvent:@{ @"clientContent": @{ @"turns": @[ @{ @"role": @"user", @"parts": @[ @{ @"text": text } ] } ],
													 @"turnComplete": @YES } }];
			break;
		case NFKRealtimeAPIStyleMetaTranscription:
		case NFKRealtimeAPIStyleOpenAILive:
		case NFKRealtimeAPIStyleGeminiLiveInteractions:
			break;
		default:
			[self sendEvent:@{ @"type": @"conversation.item.create",
							   @"item": @{ @"type": @"message", @"role": @"user",
										   @"content": @[ @{ @"type": @"input_text", @"text": text } ] } }];
			break;
	}
}

- (void)requestResponse
{
	switch (self.apiStyle) {
		case NFKRealtimeAPIStyleOpenAIConversation:
		case NFKRealtimeAPIStyleXAIConversation:
		case NFKRealtimeAPIStyleOpenAILive:
			[self sendEvent:@{ @"type": @"response.create" }];
			break;
		default:
			break;
	}
}

- (void)setInputMuted:(BOOL)muted
{
	if (self.apiStyle == NFKRealtimeAPIStyleOpenAILive) {
		[self sendEvent:@{ @"type": muted ? @"session.input_audio.mute" : @"session.input_audio.unmute" }];
	}
}

- (void)appendContext:(NSString *)text kind:(NFKRealtimeContextKind)kind delegationIdentifier:(nullable NSString *)delegationIdentifier
{
	if (self.apiStyle != NFKRealtimeAPIStyleOpenAILive) {
		return;
	}
	NSString *type = kind == NFKRealtimeContextKindThinking ? @"session.thinking.append"
				   : kind == NFKRealtimeContextKindCommentary ? @"session.commentary.append" : @"session.instructions.append";
	[self sendEvent:@{ @"type": type, @"delegation_id": delegationIdentifier ?: (id)NSNull.null, @"content": text }];
}

- (void)updateInstructions:(nullable NSString *)instructions tools:(nullable NSArray<NSDictionary *> *)tools
{
	if (instructions == nil && tools == nil) {
		return;
	}
	if (instructions != nil) {
		self.instructions = instructions;
	}
	if (tools != nil) {
		self.tools = tools;
	}
	switch (self.apiStyle) {
		case NFKRealtimeAPIStyleGeminiLive:
			[self sendEvent:@{ @"contextUpdate": [self geminiContextUpdateWithInstructions:instructions tools:tools] }];
			break;
		case NFKRealtimeAPIStyleOpenAIConversation:
		case NFKRealtimeAPIStyleXAIConversation:
			[self sendEvent:@{ @"type": @"session.update", @"session": [self sessionUpdateWithInstructions:instructions tools:tools] }];
			break;
		case NFKRealtimeAPIStyleGeminiLiveInteractions:
			[self sendEvent:[self interactionUpdateWithInstructions:instructions tools:tools]];
			break;
		case NFKRealtimeAPIStyleOpenAILive:
			// A running GPT-Live session changes its delegation's settings alone.
			if (tools != nil) {
				[self sendEvent:@{ @"type": @"session.update", @"session": @{ @"delegation": [self liveDelegationWithTools] } }];
			}
			break;
		default:
			break;
	}
}

- (NSDictionary *)interactionUpdateWithInstructions:(nullable NSString *)instructions tools:(nullable NSArray<NSDictionary *> *)tools
{
	NSMutableDictionary *update = [NSMutableDictionary dictionaryWithObject:@"interaction.update" forKey:@"event_type"];
	update[@"system_instruction"] = instructions;
	if (tools != nil) {
		update[@"tools"] = [self functionToolsNamedInline:YES];
	}
	return update;
}

// Gemini updates the fields the message carries; an empty tool list clears the tools.
- (NSDictionary *)geminiContextUpdateWithInstructions:(nullable NSString *)instructions tools:(nullable NSArray<NSDictionary *> *)tools
{
	NSMutableDictionary *update = [NSMutableDictionary dictionary];
	if (instructions != nil) {
		update[@"systemInstruction"] = @{ @"parts": @[ @{ @"text": instructions } ] };
	}
	if (tools != nil) {
		update[@"tools"] = @{ @"tools": [self geminiTools] };
	}
	return update;
}

// A session.update changes the fields it carries and leaves the rest of the session as it is.
- (NSDictionary *)sessionUpdateWithInstructions:(nullable NSString *)instructions tools:(nullable NSArray<NSDictionary *> *)tools
{
	NSMutableDictionary *session = [NSMutableDictionary dictionary];
	if (self.apiStyle == NFKRealtimeAPIStyleOpenAIConversation) {
		session[@"type"] = @"realtime";
	}
	session[@"instructions"] = instructions;
	if (tools != nil) {
		session[@"tools"] = [self functionToolsNamedInline:YES];
	}
	return session;
}

- (void)sendToolResult:(NSString *)output forCallIdentifier:(NSString *)callIdentifier name:(nullable NSString *)name
{
	if (self.apiStyle == NFKRealtimeAPIStyleGeminiLive) {
		NSMutableDictionary *response = [NSMutableDictionary dictionaryWithObject:callIdentifier forKey:@"id"];
		response[@"name"] = name;
		response[@"response"] = @{ @"output": output };
		[self sendEvent:@{ @"toolResponse": @{ @"functionResponses": @[ response ] } }];
		return;
	}
	if (self.apiStyle == NFKRealtimeAPIStyleGeminiLiveInteractions) {
		[self sendEvent:@{ @"event_type": @"function_result", @"call_id": callIdentifier, @"name": name ?: @"",
						   @"is_error": @NO, @"result": output }];
		return;
	}
	if (self.apiStyle == NFKRealtimeAPIStyleOpenAILive) {
		[self sendEvent:@{ @"type": @"response.item.create",
						   @"item": @{ @"type": @"function_call_output", @"call_id": callIdentifier, @"output": output } }];
		return;
	}
	[self sendEvent:@{ @"type": @"conversation.item.create",
					   @"item": @{ @"type": @"function_call_output", @"call_id": callIdentifier, @"output": output } }];
}

- (void)setMusicPrompts:(NSArray<NSDictionary *> *)prompts
{
	[self sendEvent:@{ @"clientContent": @{ @"weightedPrompts": prompts } }];
}

- (void)setMusicConfiguration:(NSDictionary<NSString *, id> *)configuration
{
	[self sendEvent:@{ @"musicGenerationConfig": configuration }];
}

- (void)playMusic
{
	[self sendEvent:@{ @"playbackControl": @"PLAY" }];
}

- (void)pauseMusic
{
	[self sendEvent:@{ @"playbackControl": @"PAUSE" }];
}

- (void)stopMusic
{
	[self sendEvent:@{ @"playbackControl": @"STOP" }];
}

- (void)resetMusicContext
{
	[self sendEvent:@{ @"playbackControl": @"RESET_CONTEXT" }];
}

- (void)close
{
	[self beginConnectionGeneration];
	[self.socket close];
	self.connected = NO;
	self.geminiTurnAwaitsIdle = NO;
	[self resetMetaHandshake];
}

#pragma mark Receiving

// Every service sends JSON; Gemini sends it in binary frames too.
- (void)receiveText:(nullable NSString *)text data:(nullable NSData *)data
{
	NSData *payload = data ?: [text dataUsingEncoding:NSUTF8StringEncoding];
	id event = payload != nil ? [NSJSONSerialization JSONObjectWithData:payload options:0 error:NULL] : nil;
	if (![event isKindOfClass:NSDictionary.class]) {
		return;
	}
	if (self.eventHandler != nil) {
		self.eventHandler(event);
	}
	if (self.apiStyle == NFKRealtimeAPIStyleGeminiLive || self.apiStyle == NFKRealtimeAPIStyleGeminiLiveMusic) {
		[self receiveGeminiEvent:event];
		return;
	}
	if (self.apiStyle == NFKRealtimeAPIStyleMetaTranscription) {
		[self receiveMetaEvent:event];
		return;
	}
	if (self.apiStyle == NFKRealtimeAPIStyleGeminiLiveInteractions) {
		[self receiveInteractionEvent:event];
		return;
	}
	if (self.apiStyle == NFKRealtimeAPIStyleOpenAILive) {
		[self receiveLiveEvent:event];
		return;
	}
	[self receiveTypedEvent:event];
}

// GPT-Live takes audio and commands only after session.started.
- (void)receiveLiveEvent:(NSDictionary *)event
{
	if ([event[@"type"] isEqual:@"session.started"]) {
		[self releaseHeldEvents];
		[self.webRTCConnection startMedia];
	} else if ([event[@"type"] isEqual:@"session.closed"]) {
		// The service ends a WebSocket itself and leaves a peer connection to the client.
		[self.webRTCConnection close];
	} else if ([event[@"type"] isEqual:@"response.event"]) {
		[self receiveDelegatedResponseEvent:[event[@"event"] isKindOfClass:NSDictionary.class] ? event[@"event"] : @{}];
	} else {
		[self receiveTypedEvent:event];
	}
}

// A GPT-Live Responses delegation's events arrive wrapped in response.event. A function call is read from
// its finished output item, the one place it is whole.
- (void)receiveDelegatedResponseEvent:(NSDictionary *)event
{
	NSString *type = [event[@"type"] isKindOfClass:NSString.class] ? event[@"type"] : @"";
	if ([type isEqualToString:@"error"] || [type isEqualToString:@"response.failed"]) {
		[self reportError:event];
	} else if ([type isEqualToString:@"response.output_text.delta"]) {
		[self reportText:event[@"delta"] kind:NFKRealtimeTextKindResponse];
	} else if ([type isEqualToString:@"response.output_item.done"]) {
		NSDictionary *item = [event[@"item"] isKindOfClass:NSDictionary.class] ? event[@"item"] : nil;
		if ([item[@"type"] isEqual:@"function_call"]) {
			[self reportToolCall:item[@"call_id"] name:item[@"name"] arguments:item[@"arguments"]];
		}
	}
}

// Live Interactions messages are keyed by event_type. A transcript names its source (user, model) on
// output.transcript.start alone, so the source is kept by transcript_id until .stop. step.*, the
// interaction's lifecycle events, and interaction.requires_reconnection reach eventHandler alone.
- (void)receiveInteractionEvent:(NSDictionary *)event
{
	NSString *type = [event[@"event_type"] isKindOfClass:NSString.class] ? event[@"event_type"] : @"";
	NSString *transcript = [event[@"transcript_id"] isKindOfClass:NSString.class] ? event[@"transcript_id"] : nil;
	if ([type isEqualToString:@"output.audio.append"]) {
		[self reportAudio:event[@"data"]];
	} else if ([type isEqualToString:@"output.transcript.start"]) {
		if (transcript != nil && [event[@"source"] isKindOfClass:NSString.class]) {
			self.interactionTranscriptSources[transcript] = event[@"source"];
		}
	} else if ([type isEqualToString:@"output.transcript.delta"]) {
		[self reportInteractionTranscript:event source:transcript != nil ? self.interactionTranscriptSources[transcript] : nil];
	} else if ([type isEqualToString:@"output.transcript.stop"]) {
		if (transcript != nil) {
			[self.interactionTranscriptSources removeObjectForKey:transcript];
		}
	} else if ([type isEqualToString:@"function_call"]) {
		[self reportToolCall:event[@"call_id"] name:event[@"name"] arguments:event[@"arguments"]];
	} else if ([type isEqualToString:@"interaction.status_update"]) {
		[self followInteractionStatus:event[@"status"] event:event];
	} else if ([type isEqualToString:@"interaction.created"] && [event[@"interaction_id"] isKindOfClass:NSString.class]) {
		self.interactionIdentifier = event[@"interaction_id"];
	} else if ([type isEqualToString:@"error"]) {
		[self reportError:event];
	}
}

// A transcript whose start was not seen (a reconnect mid-transcript) is taken as the model's.
- (void)reportInteractionTranscript:(NSDictionary *)event source:(nullable NSString *)source
{
	id named = [event[@"source"] isKindOfClass:NSString.class] ? event[@"source"] : source;
	if (![named isEqual:@"user"]) {
		[self reportText:event[@"text"] kind:NFKRealtimeTextKindOutputTranscript];
		return;
	}
	BOOL final = [event[@"transcription_type"] isEqual:@"final"];
	[self reportText:event[@"text"] kind:final ? NFKRealtimeTextKindInputTranscriptFinal : NFKRealtimeTextKindInputTranscript];
}

- (void)followInteractionStatus:(id)status event:(NSDictionary *)event
{
	if ([status isEqual:@"idle"]) {
		[self reportTurn];
	} else if ([status isEqual:@"failed"]) {
		[self reportError:event];
	}
}

- (void)receiveTypedEvent:(NSDictionary *)event
{
	NSString *type = [event[@"type"] isKindOfClass:NSString.class] ? event[@"type"] : @"";
	NSString *delta = [event[@"delta"] isKindOfClass:NSString.class] ? event[@"delta"] : nil;
	if ([type isEqualToString:@"error"] || [type hasSuffix:@".failed"]) {
		[self reportError:event];
		return;
	}
	// Audio: OpenAI and xAI response.output_audio.delta (response.audio.delta before), OpenAI's
	// translation session.output_audio.delta, xAI's TTS audio.delta, Together's audio_output.delta.
	if ([type hasSuffix:@"audio.delta"] && ![type containsString:@"transcript"]) {
		NSString *encoded = delta ?: ([event[@"audio"] isKindOfClass:NSString.class] ? event[@"audio"] : nil);
		NSData *pcm = encoded != nil ? [[NSData alloc] initWithBase64EncodedString:encoded options:NSDataBase64DecodingIgnoreUnknownCharacters] : nil;
		if (pcm != nil && self.audioHandler != nil) {
			self.audioHandler(pcm);
		}
		return;
	}
	if ([type isEqualToString:@"conversation.item.audio_output.delta"] && [event[@"delta"] isKindOfClass:NSString.class]) {
		NSData *pcm = [[NSData alloc] initWithBase64EncodedString:event[@"delta"] options:NSDataBase64DecodingIgnoreUnknownCharacters];
		if (pcm != nil && self.audioHandler != nil) {
			self.audioHandler(pcm);
		}
		return;
	}
	if ([type isEqualToString:@"response.output_text.delta"] || [type isEqualToString:@"response.text.delta"]) {
		[self reportText:delta kind:NFKRealtimeTextKindResponse];
	} else if ([type hasSuffix:@"output_audio_transcript.delta"] || [type isEqualToString:@"response.audio_transcript.delta"]
			   || [type isEqualToString:@"session.output_transcript.delta"]) {
		[self reportText:delta kind:NFKRealtimeTextKindOutputTranscript];
	} else if ([type isEqualToString:@"conversation.item.input_audio_transcription.delta"] || [type isEqualToString:@"session.input_transcript.delta"]
			   || [type isEqualToString:@"transcription.delta"]) {
		[self reportText:delta kind:NFKRealtimeTextKindInputTranscript];
	} else if ([type isEqualToString:@"transcription.text.delta"]) {
		[self reportText:event[@"text"] kind:NFKRealtimeTextKindInputTranscript];
	} else if ([type isEqualToString:@"transcript.partial"]) {
		NSString *text = event[@"text"] ?: event[@"transcript"];
		[self reportText:text kind:NFKRemoteBool(event[@"is_final"]) ? NFKRealtimeTextKindInputTranscriptFinal : NFKRealtimeTextKindInputTranscript];
	} else if ([type isEqualToString:@"conversation.item.input_audio_transcription.completed"]) {
		[self reportText:event[@"transcript"] kind:NFKRealtimeTextKindInputTranscriptFinal];
	} else if ([type isEqualToString:@"transcription.done"] || [type isEqualToString:@"transcript.done"]) {
		[self reportText:event[@"text"] ?: event[@"transcript"] kind:NFKRealtimeTextKindInputTranscriptFinal];
		[self reportTurn];
	} else if ([type isEqualToString:@"response.function_call_arguments.done"]) {
		[self reportToolCall:event[@"call_id"] name:event[@"name"] arguments:event[@"arguments"]];
	} else if ([type isEqualToString:@"response.done"] || [type isEqualToString:@"audio.done"]
			   || [type isEqualToString:@"conversation.item.audio_output.done"]) {
		[self reportTurn];
	}
}

// Meta's acknowledgement {sessionId} is its one frame with no type. speechStart, speechEnd, speaker, and
// audioProgress have no handler of their own and reach eventHandler alone.
- (void)receiveMetaEvent:(NSDictionary *)event
{
	NSString *type = [event[@"type"] isKindOfClass:NSString.class] ? event[@"type"] : nil;
	if (type == nil) {
		if ([event[@"sessionId"] isKindOfClass:NSString.class]) {
			[self acknowledgeMetaHandshake];
		}
		return;
	}
	if ([type isEqualToString:@"error"]) {
		[self reportError:event];
	} else if ([type isEqualToString:@"speechComplete"]) {
		[self reportText:event[@"transcript"] kind:NFKRealtimeTextKindInputTranscriptFinal];
		[self reportTurn];
	} else if ([type isEqualToString:@"transcript"]) {
		BOOL final = NFKRemoteBool(event[@"final"]);
		BOOL completes = final && !self.metaTurnsEndAtSpeechComplete;
		[self reportText:event[@"transcript"] kind:completes ? NFKRealtimeTextKindInputTranscriptFinal : NFKRealtimeTextKindInputTranscript];
		if (completes) {
			[self reportTurn];
		}
	}
}

// Gemini's server messages are keyed by kind rather than typed: serverContent (model turn parts,
// transcriptions, turnComplete), toolCall, and Lyria's audioChunks. A model that keeps reasoning in the
// background ends a spoken filler with turnComplete while interactionStatus is IN_PROGRESS; the turn
// ends when the status is IDLE, which may arrive in a message of its own. Google's samples put that
// status in serverContent and beside toolCall.
- (void)receiveGeminiEvent:(NSDictionary *)event
{
	NSDictionary *content = [event[@"serverContent"] isKindOfClass:NSDictionary.class] ? event[@"serverContent"] : nil;
	if (content != nil) {
		NSDictionary *turn = [content[@"modelTurn"] isKindOfClass:NSDictionary.class] ? content[@"modelTurn"] : nil;
		for (NSDictionary *part in [turn[@"parts"] isKindOfClass:NSArray.class] ? turn[@"parts"] : @[]) {
			NSDictionary *inlineData = [part isKindOfClass:NSDictionary.class] && [part[@"inlineData"] isKindOfClass:NSDictionary.class] ? part[@"inlineData"] : nil;
			if ([inlineData[@"data"] isKindOfClass:NSString.class]) {
				[self reportInlineData:inlineData];
			} else if ([part isKindOfClass:NSDictionary.class]) {
				[self reportText:part[@"text"] kind:NFKRemoteBool(part[@"thought"]) ? NFKRealtimeTextKindReasoning : NFKRealtimeTextKindResponse];
			}
		}
		for (NSDictionary *chunk in [content[@"audioChunks"] isKindOfClass:NSArray.class] ? content[@"audioChunks"] : @[]) {
			if ([chunk isKindOfClass:NSDictionary.class]) {
				[self reportAudio:chunk[@"data"]];
			}
		}
		NSDictionary *interim = [content[@"interimInputTranscription"] isKindOfClass:NSDictionary.class] ? content[@"interimInputTranscription"] : nil;
		[self reportText:interim[@"text"] kind:NFKRealtimeTextKindInputTranscript];
		NSDictionary *input = [content[@"inputTranscription"] isKindOfClass:NSDictionary.class] ? content[@"inputTranscription"] : nil;
		BOOL inputIsFinal = NFKRemoteBool(input[@"finished"]) || [self.modelName containsString:@"transcribe"];
		[self reportText:input[@"text"] kind:inputIsFinal ? NFKRealtimeTextKindInputTranscriptFinal : NFKRealtimeTextKindInputTranscript];
		NSDictionary *output = [content[@"outputTranscription"] isKindOfClass:NSDictionary.class] ? content[@"outputTranscription"] : nil;
		[self reportText:output[@"text"] kind:NFKRealtimeTextKindOutputTranscript];
	}
	NSDictionary *toolCall = [event[@"toolCall"] isKindOfClass:NSDictionary.class] ? event[@"toolCall"] : nil;
	for (NSDictionary *call in [toolCall[@"functionCalls"] isKindOfClass:NSArray.class] ? toolCall[@"functionCalls"] : @[]) {
		if ([call isKindOfClass:NSDictionary.class]) {
			[self reportToolCall:call[@"id"] name:call[@"name"] arguments:call[@"args"]];
		}
	}
	[self followGeminiTurnWithStatus:content[@"interactionStatus"] ?: event[@"interactionStatus"] turnComplete:NFKRemoteBool(content[@"turnComplete"])];
	if (NFKRemoteReportsError(event[@"error"])) {
		[self reportError:event];
	}
}

- (void)followGeminiTurnWithStatus:(nullable id)status turnComplete:(BOOL)turnComplete
{
	if (turnComplete && [status isEqual:@"IN_PROGRESS"]) {
		self.geminiTurnAwaitsIdle = YES;
		return;
	}
	if (turnComplete || (self.geminiTurnAwaitsIdle && [status isEqual:@"IDLE"])) {
		self.geminiTurnAwaitsIdle = NO;
		[self reportTurn];
	}
}

// Audio parts are PCM; anything else (a Live Avatar's video) goes to mediaHandler with its MIME type.
- (void)reportInlineData:(NSDictionary *)inlineData
{
	NSString *mimeType = [inlineData[@"mimeType"] isKindOfClass:NSString.class] ? inlineData[@"mimeType"] : @"";
	if (mimeType.length == 0 || [mimeType hasPrefix:@"audio/"]) {
		[self reportAudio:inlineData[@"data"]];
		return;
	}
	NSData *data = [[NSData alloc] initWithBase64EncodedString:inlineData[@"data"] options:NSDataBase64DecodingIgnoreUnknownCharacters];
	if (data != nil && self.mediaHandler != nil) {
		self.mediaHandler(data, mimeType);
	}
}

- (void)reportAudio:(id)encoded
{
	NSData *pcm = [encoded isKindOfClass:NSString.class]
		? [[NSData alloc] initWithBase64EncodedString:encoded options:NSDataBase64DecodingIgnoreUnknownCharacters] : nil;
	if (pcm != nil && self.audioHandler != nil) {
		self.audioHandler(pcm);
	}
}

- (void)reportText:(id)text kind:(NFKRealtimeTextKind)kind
{
	if ([text isKindOfClass:NSString.class] && [text length] > 0 && self.textHandler != nil) {
		self.textHandler(text, kind);
	}
}

// Arguments arrive as a JSON string (OpenAI, xAI) or an object (Gemini); both are handed on parsed.
- (void)reportToolCall:(id)identifier name:(id)name arguments:(id)arguments
{
	if (self.toolCallHandler == nil) {
		return;
	}
	id parsed = arguments;
	if ([arguments isKindOfClass:NSString.class]) {
		parsed = [NSJSONSerialization JSONObjectWithData:[arguments dataUsingEncoding:NSUTF8StringEncoding] options:0 error:NULL];
	}
	self.toolCallHandler(@{ @"id": [identifier isKindOfClass:NSString.class] ? identifier : @"",
							@"name": [name isKindOfClass:NSString.class] ? name : @"",
							@"arguments": [parsed isKindOfClass:NSDictionary.class] ? parsed : @{} });
}

- (void)reportTurn
{
	if (self.turnHandler != nil) {
		self.turnHandler();
	}
}

- (void)reportError:(NSDictionary *)event
{
	if (self.errorHandler == nil) {
		return;
	}
	id error = event[@"error"];
	NSString *message = [error isKindOfClass:NSDictionary.class] && [error[@"message"] isKindOfClass:NSString.class] ? error[@"message"]
					  : [error isKindOfClass:NSString.class] && [error length] > 0 ? error
					  : [event[@"message"] isKindOfClass:NSString.class] ? event[@"message"] : @"the realtime service reported an error";
	self.errorHandler([NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:message]);
}

@end
