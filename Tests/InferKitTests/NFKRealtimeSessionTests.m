//
//  NFKRealtimeSessionTests.m
//  InferKitTests
//
//  Realtime sessions against a scripted socket: each style's handshake URL and key, its
//  configuration message, the events the calls send, and what the service's events become on the
//  handlers.
//

#import <XCTest/XCTest.h>
#import <InferKit/NFKRealtimeSession.h>
#import <InferKit/NFKRemoteProvider.h>
#import <InferKit/NFKErrors.h>
#import "NFKStubHubProtocol.h"

/*! A socket that records what is sent and hands the session whatever the test pushes. */
@interface NFKScriptedSocket : NSObject <NFKRealtimeSocket>
@property (nonatomic, strong) NSURLRequest *request;
@property (nonatomic, strong) NSMutableArray<NSDictionary *> *sentEvents;
@property (nonatomic, strong) NSMutableArray<NSData *> *sentData;
/*! Every frame in the order it was sent: an event's dictionary for a text frame, the data for a binary one. */
@property (nonatomic, strong) NSMutableArray *sentFrames;
@property (nonatomic, copy) void (^messageHandler)(NSString *, NSData *);
@property (nonatomic, copy) void (^closeHandler)(NSError *);
@property (nonatomic, assign) BOOL closed;
/*! Fulfilled when the socket has sent expectedEventCount text frames. */
@property (nonatomic, strong, nullable) XCTestExpectation *eventsSent;
@property (nonatomic, assign) NSUInteger expectedEventCount;
@end

@implementation NFKScriptedSocket
- (void)openWithMessageHandler:(void (^)(NSString *, NSData *))messageHandler closeHandler:(void (^)(NSError *))closeHandler
{
	self.messageHandler = messageHandler;
	self.closeHandler = closeHandler;
	self.sentEvents = [NSMutableArray array];
	self.sentData = [NSMutableArray array];
	self.sentFrames = [NSMutableArray array];
}
- (void)sendText:(NSString *)text
{
	NSDictionary *event = [NSJSONSerialization JSONObjectWithData:[text dataUsingEncoding:NSUTF8StringEncoding] options:0 error:NULL];
	[self.sentEvents addObject:event];
	[self.sentFrames addObject:event];
	if (self.sentEvents.count == self.expectedEventCount) {
		[self.eventsSent fulfill];
	}
}
- (void)sendData:(NSData *)data
{
	[self.sentData addObject:data];
	[self.sentFrames addObject:data];
}
- (void)close
{
	self.closed = YES;
}
- (void)push:(NSString *)json
{
	self.messageHandler(json, nil);
}
@end

@interface NFKScriptedSession : NFKRealtimeSession
@property (nonatomic, strong) NFKScriptedSocket *scripted;
/*! Handed to the socket the session opens, for a socket that opens off the test's thread. */
@property (nonatomic, strong, nullable) XCTestExpectation *eventsSent;
@property (nonatomic, assign) NSUInteger expectedEventCount;
@end

@implementation NFKScriptedSession
- (id<NFKRealtimeSocket>)socketForRequest:(NSURLRequest *)request
{
	NFKScriptedSocket *socket = [[NFKScriptedSocket alloc] init];
	socket.request = request;
	socket.eventsSent = self.eventsSent;
	socket.expectedEventCount = self.expectedEventCount;
	self.scripted = socket;
	return socket;
}
@end

@interface NFKRealtimeSession (NFKRealtimeSessionTests)
- (NSDictionary *)interactionCreationBody;
@end

@interface NFKRealtimeWebSocket (NFKRealtimeSessionTests)
- (nullable NSError *)errorForCloseCode:(NSURLSessionWebSocketCloseCode)closeCode reason:(nullable NSData *)reason receiveError:(NSError *)error;
@end

@interface NFKRealtimeSessionTests : XCTestCase
@end

@implementation NFKRealtimeSessionTests

- (NFKScriptedSession *)sessionFor:(NFKRemoteProvider *)provider style:(NFKRealtimeAPIStyle)style model:(NSString *)model
{
	NFKRealtimeSession *made = [NFKRealtimeSession sessionForProvider:provider apiStyle:style apiKey:@"k" modelName:model];
	NFKScriptedSession *session = [[NFKScriptedSession alloc] init];
	session.apiStyle = made.apiStyle;
	session.endpointURL = made.endpointURL;
	session.apiKey = @"k";
	session.modelName = model;
	return session;
}

- (NSString *)base64:(NSString *)text
{
	return [[text dataUsingEncoding:NSUTF8StringEncoding] base64EncodedStringWithOptions:0];
}

- (void)testEachProviderGetsItsSocketAndTheOthersNone
{
	XCTAssertEqualObjects([NFKRealtimeSession sessionForProvider:NFKRemoteProvider.openAI apiStyle:NFKRealtimeAPIStyleOpenAITranslation apiKey:@"k" modelName:@"m"].endpointURL.absoluteString,
						  @"wss://api.openai.com/v1/realtime/translations");
	XCTAssertEqualObjects([NFKRealtimeSession sessionForProvider:NFKRemoteProvider.xAI apiStyle:NFKRealtimeAPIStyleXAITranscription apiKey:@"k" modelName:@"m"].endpointURL.absoluteString,
						  @"wss://api.x.ai/v1/stt");
	XCTAssertEqualObjects([NFKRealtimeSession sessionForProvider:NFKRemoteProvider.vLLM apiStyle:NFKRealtimeAPIStyleVLLMTranscription apiKey:nil modelName:@"m"].endpointURL.absoluteString,
						  @"ws://localhost:8000/v1/realtime");
	XCTAssertTrue([[NFKRealtimeSession sessionForProvider:NFKRemoteProvider.googleGemini apiStyle:NFKRealtimeAPIStyleGeminiLive apiKey:@"k" modelName:@"m"].endpointURL.absoluteString
				   hasSuffix:@"GenerativeService.BidiGenerateContent"]);
	XCTAssertEqualObjects([NFKRealtimeSession sessionForProvider:NFKRemoteProvider.meta apiStyle:NFKRealtimeAPIStyleMetaTranscription apiKey:@"k" modelName:@"m"].endpointURL.absoluteString,
						  @"wss://api.meta.ai/v1/asr/realtime");
	XCTAssertNil([NFKRealtimeSession sessionForProvider:NFKRemoteProvider.openAI apiStyle:NFKRealtimeAPIStyleMetaTranscription apiKey:@"k" modelName:@"m"]);
	XCTAssertNil([NFKRealtimeSession sessionForProvider:NFKRemoteProvider.meta apiStyle:NFKRealtimeAPIStyleOpenAITranscription apiKey:@"k" modelName:@"m"]);
	XCTAssertNil([NFKRealtimeSession sessionForProvider:NFKRemoteProvider.groq apiStyle:NFKRealtimeAPIStyleOpenAIConversation apiKey:@"k" modelName:@"m"]);
	XCTAssertNil([NFKRealtimeSession sessionForProvider:NFKRemoteProvider.openAI apiStyle:NFKRealtimeAPIStyleGeminiLive apiKey:@"k" modelName:@"m"]);
}

// OpenAI Realtime: session.update on connect, audio and text in, audio, transcripts, and a tool call out.
- (void)testAnOpenAIConversationConfiguresItselfAndReportsAudioTranscriptsAndToolCalls
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.openAI style:NFKRealtimeAPIStyleOpenAIConversation model:@"gpt-realtime-2.1"];
	session.instructions = @"Be warm.";
	session.voice = @"marin";
	session.tools = @[ @{ @"name": @"get_time", @"parameters": @{ @"type": @"object" } } ];
	NSMutableData *audio = [NSMutableData data];
	NSMutableArray<NSString *> *transcripts = [NSMutableArray array];
	__block NSDictionary *call = nil;
	__block NSUInteger turns = 0;
	session.audioHandler = ^(NSData *pcm) { [audio appendData:pcm]; };
	session.textHandler = ^(NSString *text, NFKRealtimeTextKind kind) {
		if (kind == NFKRealtimeTextKindOutputTranscript) { [transcripts addObject:text]; }
	};
	session.toolCallHandler = ^(NSDictionary *toolCall) { call = toolCall; };
	session.turnHandler = ^{ turns++; };
	[session connect];

	NSURLRequest *handshake = session.scripted.request;
	XCTAssertEqualObjects(handshake.URL.absoluteString, @"wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1");
	XCTAssertEqualObjects([handshake valueForHTTPHeaderField:@"Authorization"], @"Bearer k");
	NSDictionary *update = session.scripted.sentEvents.firstObject;
	XCTAssertEqualObjects(update[@"type"], @"session.update");
	XCTAssertEqualObjects(update[@"session"][@"instructions"], @"Be warm.");
	XCTAssertEqualObjects(update[@"session"][@"audio"][@"output"][@"voice"], @"marin");
	XCTAssertEqualObjects(update[@"session"][@"audio"][@"input"][@"format"], (@{ @"type": @"audio/pcm", @"rate": @24000 }));
	XCTAssertEqualObjects(update[@"session"][@"tools"][0][@"type"], @"function");

	[session appendAudio:[@"pcm" dataUsingEncoding:NSUTF8StringEncoding]];
	[session commitAudio];
	[session requestResponse];
	XCTAssertEqualObjects(session.scripted.sentEvents[1], (@{ @"type": @"input_audio_buffer.append", @"audio": [self base64:@"pcm"] }));
	XCTAssertEqualObjects(session.scripted.sentEvents[2][@"type"], @"input_audio_buffer.commit");
	XCTAssertEqualObjects(session.scripted.sentEvents[3][@"type"], @"response.create");

	[session.scripted push:[NSString stringWithFormat:@"{\"type\":\"response.output_audio.delta\",\"delta\":\"%@\"}", [self base64:@"ab"]]];
	[session.scripted push:@"{\"type\":\"response.output_audio_transcript.delta\",\"delta\":\"Hi\"}"];
	[session.scripted push:@"{\"type\":\"response.function_call_arguments.done\",\"call_id\":\"c1\",\"name\":\"get_time\",\"arguments\":\"{\\\"zone\\\":\\\"UTC\\\"}\"}"];
	[session.scripted push:@"{\"type\":\"response.done\"}"];
	XCTAssertEqualObjects(audio, [@"ab" dataUsingEncoding:NSUTF8StringEncoding]);
	XCTAssertEqualObjects(transcripts, @[ @"Hi" ]);
	XCTAssertEqualObjects(call, (@{ @"id": @"c1", @"name": @"get_time", @"arguments": @{ @"zone": @"UTC" } }));
	XCTAssertEqual(turns, 1);

	[session sendToolResult:@"12:00" forCallIdentifier:@"c1" name:@"get_time"];
	XCTAssertEqualObjects(session.scripted.sentEvents.lastObject[@"item"], (@{ @"type": @"function_call_output", @"call_id": @"c1", @"output": @"12:00" }));
}

// Gemini Live: the key in the query, a setup message, realtimeInput audio, and serverContent back.
- (void)testGeminiLiveSetsUpAndReadsServerContent
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.googleGemini style:NFKRealtimeAPIStyleGeminiLive model:@"gemini-3.8-live"];
	session.voice = @"Puck";
	session.instructions = @"Be brief.";
	NSMutableData *audio = [NSMutableData data];
	NSMutableArray *texts = [NSMutableArray array];
	__block BOOL turned = NO;
	session.audioHandler = ^(NSData *pcm) { [audio appendData:pcm]; };
	session.textHandler = ^(NSString *text, NFKRealtimeTextKind kind) { [texts addObject:@[ text, @(kind) ]]; };
	session.turnHandler = ^{ turned = YES; };
	[session connect];
	XCTAssertTrue([session.scripted.request.URL.absoluteString hasSuffix:@"BidiGenerateContent?key=k"]);
	XCTAssertNil([session.scripted.request valueForHTTPHeaderField:@"Authorization"]);
	NSDictionary *setup = session.scripted.sentEvents.firstObject[@"setup"];
	XCTAssertEqualObjects(setup[@"model"], @"models/gemini-3.8-live");
	XCTAssertEqualObjects(setup[@"generationConfig"][@"speechConfig"][@"voiceConfig"][@"prebuiltVoiceConfig"][@"voiceName"], @"Puck");
	XCTAssertEqualObjects(setup[@"systemInstruction"][@"parts"][0][@"text"], @"Be brief.");

	[session appendAudio:[@"pcm" dataUsingEncoding:NSUTF8StringEncoding]];
	XCTAssertEqualObjects(session.scripted.sentEvents[1][@"realtimeInput"][@"audio"][@"mimeType"], @"audio/pcm;rate=16000");

	[session.scripted push:[NSString stringWithFormat:@"{\"serverContent\":{\"modelTurn\":{\"parts\":[{\"inlineData\":{\"mimeType\":\"audio/pcm;rate=24000\",\"data\":\"%@\"}}]},"
							"\"inputTranscription\":{\"text\":\"hello\"},\"outputTranscription\":{\"text\":\"hi there\"},\"turnComplete\":true}}", [self base64:@"xy"]]];
	XCTAssertEqualObjects(audio, [@"xy" dataUsingEncoding:NSUTF8StringEncoding]);
	XCTAssertEqualObjects(texts, (@[ @[ @"hello", @(NFKRealtimeTextKindInputTranscript) ], @[ @"hi there", @(NFKRealtimeTextKindOutputTranscript) ] ]));
	XCTAssertTrue(turned);
}

// gemini-3.8-live-extended-thinking: the spoken filler's turnComplete arrives while the interaction is
// still IN_PROGRESS, and the turn ends when it is IDLE.
- (void)testGeminiLiveWaitsForAThinkingInteractionToGoIdle
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.googleGemini style:NFKRealtimeAPIStyleGeminiLive model:@"gemini-3.8-live-extended-thinking"];
	session.extraConfiguration = @{ @"generationConfig": @{ @"thinkingConfig": @{ @"thinkingLevel": @"LOW", @"includeThoughts": @YES } } };
	NSMutableArray *texts = [NSMutableArray array];
	__block NSUInteger turns = 0;
	session.textHandler = ^(NSString *text, NFKRealtimeTextKind kind) { [texts addObject:@[ text, @(kind) ]]; };
	session.turnHandler = ^{ turns += 1; };
	[session connect];
	NSDictionary *generation = session.scripted.sentEvents.firstObject[@"setup"][@"generationConfig"];
	XCTAssertEqualObjects(generation[@"responseModalities"], @[ @"AUDIO" ]);
	XCTAssertEqualObjects(generation[@"thinkingConfig"][@"thinkingLevel"], @"LOW");

	[session.scripted push:@"{\"serverContent\":{\"modelTurn\":{\"parts\":[{\"text\":\"checking flights\",\"thought\":true}]},"
							"\"turnComplete\":true,\"interactionStatus\":\"IN_PROGRESS\"}}"];
	[session.scripted push:@"{\"toolCall\":{\"functionCalls\":[{\"id\":\"call_123\",\"name\":\"searchFlights\",\"args\":{}}]},\"interactionStatus\":\"IN_PROGRESS\"}"];
	XCTAssertEqual(turns, 0u);
	[session.scripted push:@"{\"serverContent\":{\"turnComplete\":true,\"interactionStatus\":\"IDLE\"}}"];
	XCTAssertEqual(turns, 1u);
	XCTAssertEqualObjects(texts, (@[ @[ @"checking flights", @(NFKRealtimeTextKindReasoning) ] ]));
}

- (void)testGeminiLiveReportsTheTurnWhenIdleArrivesAloneOrBesideAToolCall
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.googleGemini style:NFKRealtimeAPIStyleGeminiLive model:@"gemini-3.8-live-extended-thinking"];
	__block NSUInteger turns = 0;
	__block NSUInteger calls = 0;
	session.turnHandler = ^{ turns += 1; };
	session.toolCallHandler = ^(NSDictionary *call) { calls += 1; };
	[session connect];
	[session.scripted push:@"{\"serverContent\":{\"turnComplete\":true,\"interactionStatus\":\"IN_PROGRESS\"}}"];
	[session.scripted push:@"{\"interactionStatus\":\"IDLE\"}"];
	XCTAssertEqual(turns, 1u);
	[session.scripted push:@"{\"interactionStatus\":\"IDLE\"}"];
	XCTAssertEqual(turns, 1u);

	[session.scripted push:@"{\"serverContent\":{\"turnComplete\":true,\"interactionStatus\":\"IN_PROGRESS\"}}"];
	[session.scripted push:@"{\"toolCall\":{\"functionCalls\":[{\"id\":\"c1\",\"name\":\"f\",\"args\":{}}]},\"interactionStatus\":\"IDLE\"}"];
	XCTAssertEqual(calls, 1u);
	XCTAssertEqual(turns, 2u);
}

- (void)testAReconnectedGeminiLiveSessionDoesNotFinishTheLastConnectionsTurn
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.googleGemini style:NFKRealtimeAPIStyleGeminiLive model:@"gemini-3.8-live-extended-thinking"];
	__block NSUInteger turns = 0;
	session.turnHandler = ^{ turns += 1; };
	[session connect];
	[session.scripted push:@"{\"serverContent\":{\"turnComplete\":true,\"interactionStatus\":\"IN_PROGRESS\"}}"];
	[session close];
	[session connect];
	[session.scripted push:@"{\"interactionStatus\":\"IDLE\"}"];
	XCTAssertEqual(turns, 0u);
}

// gemini-3.5-transcribe-live answers in text: interim pieces, then finished ones.
- (void)testGeminiLiveTranscriptionAsksForTextAndReportsInterimAndFinalPieces
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.googleGemini style:NFKRealtimeAPIStyleGeminiLive model:@"gemini-3.5-transcribe-live"];
	session.language = @"en-US";
	NSMutableArray *texts = [NSMutableArray array];
	session.textHandler = ^(NSString *text, NFKRealtimeTextKind kind) { [texts addObject:@[ text, @(kind) ]]; };
	[session connect];
	NSDictionary *setup = session.scripted.sentEvents.firstObject[@"setup"];
	XCTAssertEqualObjects(setup[@"generationConfig"][@"responseModalities"], @[ @"TEXT" ]);
	XCTAssertEqualObjects(setup[@"inputAudioTranscription"][@"languageCodes"], @[ @"en-US" ]);
	XCTAssertNil(setup[@"outputAudioTranscription"]);

	[session.scripted push:@"{\"serverContent\":{\"interimInputTranscription\":{\"text\":\"hel\"}}}"];
	[session.scripted push:@"{\"serverContent\":{\"inputTranscription\":{\"text\":\"hello there\"}}}"];
	XCTAssertEqualObjects(texts, (@[ @[ @"hel", @(NFKRealtimeTextKindInputTranscript) ],
									 @[ @"hello there", @(NFKRealtimeTextKindInputTranscriptFinal) ] ]));
}

// A live-translate model speaks the target language and takes no instructions or tools.
- (void)testGeminiLiveTranslationNamesItsTargetLanguage
{
	for (NSString *model in @[ @"gemini-4-live-translate", @"gemini-3.5-live-translate-preview" ]) {
		NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.googleGemini style:NFKRealtimeAPIStyleGeminiLive model:model];
		session.language = @"pl";
		session.instructions = @"ignored";
		session.tools = @[ @{ @"name": @"lookup", @"parameters": @{ @"type": @"object" } } ];
		[session connect];
		NSDictionary *setup = session.scripted.sentEvents.firstObject[@"setup"];
		XCTAssertEqualObjects(setup[@"generationConfig"][@"translationConfig"], (@{ @"targetLanguageCode": @"pl" }), @"%@", model);
		XCTAssertEqualObjects(setup[@"generationConfig"][@"responseModalities"], @[ @"AUDIO" ], @"%@", model);
		XCTAssertNil(setup[@"systemInstruction"], @"%@", model);
		XCTAssertNil(setup[@"tools"], @"%@", model);
	}
}

// gemini-4-live at a thinking level: the setup carries the level, and the turn ends at IDLE.
- (void)testGemini4LiveReasonsAtAThinkingLevelAndEndsItsTurnAtIdle
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.googleGemini style:NFKRealtimeAPIStyleGeminiLive model:@"gemini-4-live"];
	session.extraConfiguration = @{ @"generationConfig": @{ @"thinkingConfig": @{ @"thinkingLevel": @"LOW" } } };
	__block NSUInteger turns = 0;
	session.turnHandler = ^{ turns += 1; };
	[session connect];
	NSDictionary *setup = session.scripted.sentEvents.firstObject[@"setup"];
	XCTAssertEqualObjects(setup[@"model"], @"models/gemini-4-live");
	XCTAssertEqualObjects(setup[@"generationConfig"][@"thinkingConfig"][@"thinkingLevel"], @"LOW");
	XCTAssertEqualObjects(setup[@"generationConfig"][@"responseModalities"], @[ @"AUDIO" ]);

	[session.scripted push:@"{\"serverContent\":{\"turnComplete\":true,\"interactionStatus\":\"IN_PROGRESS\"}}"];
	XCTAssertEqual(turns, 0u);
	[session.scripted push:@"{\"serverContent\":{\"turnComplete\":true,\"interactionStatus\":\"IDLE\"}}"];
	XCTAssertEqual(turns, 1u);
}

- (void)testGeminiLiveSendsAPresetVoiceByNameAndACustomVoiceByIdentifier
{
	NSDictionary<NSString *, NSDictionary *> *expected = @{
		@"Kore": @{ @"prebuiltVoiceConfig": @{ @"voiceName": @"Kore" } },
		@"voice_abc123": @{ @"voice": @"voice_abc123" },
		@"voicekey_xyz789": @{ @"voice": @"voicekey_xyz789" },
	};
	for (NSString *voice in expected) {
		NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.googleGemini style:NFKRealtimeAPIStyleGeminiLive model:@"gemini-4-live"];
		session.voice = voice;
		[session connect];
		NSDictionary *generation = session.scripted.sentEvents.firstObject[@"setup"][@"generationConfig"];
		XCTAssertEqualObjects(generation[@"speechConfig"][@"voiceConfig"], expected[voice], @"%@", voice);
	}
}

// A Gemini declaration carries the behavior its tool states; an OpenAI tool has no such field.
- (void)testAGeminiLiveToolCarriesItsBehaviorAndAnOpenAIToolDoesNot
{
	NSArray<NSDictionary *> *tools = @[ @{ @"name": @"searchFlights", @"description": @"Finds flights.", @"behavior": @"NON_BLOCKING",
										   @"parameters": @{ @"type": @"object" } },
										@{ @"name": @"lights" } ];
	NFKScriptedSession *gemini = [self sessionFor:NFKRemoteProvider.googleGemini style:NFKRealtimeAPIStyleGeminiLive model:@"gemini-4-live"];
	gemini.tools = tools;
	[gemini connect];
	NSArray<NSDictionary *> *declarations = gemini.scripted.sentEvents.firstObject[@"setup"][@"tools"][0][@"functionDeclarations"];
	XCTAssertEqualObjects(declarations[0], (@{ @"name": @"searchFlights", @"description": @"Finds flights.", @"behavior": @"NON_BLOCKING",
											   @"parameters": @{ @"type": @"object" } }));
	XCTAssertNil(declarations[1][@"behavior"]);

	NFKScriptedSession *openAI = [self sessionFor:NFKRemoteProvider.openAI style:NFKRealtimeAPIStyleOpenAIConversation model:@"gpt-realtime-2.1"];
	openAI.tools = tools;
	[openAI connect];
	NSDictionary *tool = openAI.scripted.sentEvents.firstObject[@"session"][@"tools"][0];
	XCTAssertEqualObjects(tool[@"type"], @"function");
	XCTAssertNil(tool[@"behavior"]);
}

// Proactive video is a setup field; the frames it watches go out as realtimeInput video.
- (void)testGeminiLiveSendsVideoFramesAndAnOpenAIConversationSendsNone
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.googleGemini style:NFKRealtimeAPIStyleGeminiLive model:@"gemini-4-live"];
	session.extraConfiguration = @{ @"proactivity": @{ @"proactiveVideo": @YES } };
	[session connect];
	XCTAssertEqualObjects(session.scripted.sentEvents.firstObject[@"setup"][@"proactivity"], (@{ @"proactiveVideo": @YES }));
	[session appendVideoFrame:[@"jpeg" dataUsingEncoding:NSUTF8StringEncoding] mimeType:@"image/jpeg"];
	XCTAssertEqualObjects(session.scripted.sentEvents.lastObject,
						  (@{ @"realtimeInput": @{ @"video": @{ @"data": [self base64:@"jpeg"], @"mimeType": @"image/jpeg" } } }));

	NFKScriptedSession *openAI = [self sessionFor:NFKRemoteProvider.openAI style:NFKRealtimeAPIStyleOpenAIConversation model:@"gpt-realtime-2.1"];
	[openAI connect];
	NSUInteger sent = openAI.scripted.sentEvents.count;
	[openAI appendVideoFrame:[@"jpeg" dataUsingEncoding:NSUTF8StringEncoding] mimeType:@"image/jpeg"];
	XCTAssertEqual(openAI.scripted.sentEvents.count, sent);
}

// A context update carries the fields given, an empty tool list clears the tools, and a later connect
// sets up with the new values.
- (void)testUpdatingAGeminiLiveSessionSendsAContextUpdateWithTheFieldsGiven
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.googleGemini style:NFKRealtimeAPIStyleGeminiLive model:@"gemini-4-live"];
	session.instructions = @"Be brief.";
	[session connect];

	[session updateInstructions:@"You are a concise concierge." tools:nil];
	XCTAssertEqualObjects(session.scripted.sentEvents.lastObject,
						  (@{ @"contextUpdate": @{ @"systemInstruction": @{ @"parts": @[ @{ @"text": @"You are a concise concierge." } ] } } }));

	[session updateInstructions:nil tools:@[ @{ @"name": @"confirm_booking", @"description": @"Confirms a reservation." } ]];
	NSDictionary *update = session.scripted.sentEvents.lastObject[@"contextUpdate"];
	XCTAssertNil(update[@"systemInstruction"]);
	XCTAssertEqualObjects(update[@"tools"][@"tools"][0][@"functionDeclarations"][0][@"name"], @"confirm_booking");

	[session updateInstructions:nil tools:@[]];
	XCTAssertEqualObjects(session.scripted.sentEvents.lastObject, (@{ @"contextUpdate": @{ @"tools": @{ @"tools": @[] } } }));

	NSUInteger sent = session.scripted.sentEvents.count;
	[session updateInstructions:nil tools:nil];
	XCTAssertEqual(session.scripted.sentEvents.count, sent);

	[session close];
	[session connect];
	NSDictionary *setup = session.scripted.sentEvents.firstObject[@"setup"];
	XCTAssertEqualObjects(setup[@"systemInstruction"][@"parts"][0][@"text"], @"You are a concise concierge.");
	XCTAssertNil(setup[@"tools"]);
}

// OpenAI and xAI change the fields a session.update carries; a style with no instructions sends nothing.
- (void)testUpdatingAnOpenAIOrXAIConversationSendsASessionUpdateWithTheFieldsGiven
{
	NFKScriptedSession *openAI = [self sessionFor:NFKRemoteProvider.openAI style:NFKRealtimeAPIStyleOpenAIConversation model:@"gpt-realtime-2.1"];
	[openAI connect];
	[openAI updateInstructions:@"Speak slowly." tools:nil];
	XCTAssertEqualObjects(openAI.scripted.sentEvents.lastObject,
						  (@{ @"type": @"session.update", @"session": @{ @"type": @"realtime", @"instructions": @"Speak slowly." } }));
	[openAI updateInstructions:nil tools:@[]];
	XCTAssertEqualObjects(openAI.scripted.sentEvents.lastObject,
						  (@{ @"type": @"session.update", @"session": @{ @"type": @"realtime", @"tools": @[] } }));

	NFKScriptedSession *xAI = [self sessionFor:NFKRemoteProvider.xAI style:NFKRealtimeAPIStyleXAIConversation model:@"grok-voice-latest"];
	[xAI connect];
	[xAI updateInstructions:nil tools:@[ @{ @"name": @"get_time", @"parameters": @{ @"type": @"object" } } ]];
	NSDictionary *update = xAI.scripted.sentEvents.lastObject;
	XCTAssertEqualObjects(update[@"type"], @"session.update");
	XCTAssertNil(update[@"session"][@"type"]);
	XCTAssertNil(update[@"session"][@"instructions"]);
	XCTAssertEqualObjects(update[@"session"][@"tools"][0][@"name"], @"get_time");

	NFKScriptedSession *transcription = [self sessionFor:NFKRemoteProvider.openAI style:NFKRealtimeAPIStyleOpenAITranscription model:@"gpt-live-transcribe"];
	[transcription connect];
	NSUInteger sent = transcription.scripted.sentEvents.count;
	[transcription updateInstructions:@"ignored" tools:nil];
	XCTAssertEqual(transcription.scripted.sentEvents.count, sent);
}

// OpenAI's transcription sessions read a list of languages on the models since gpt-live-transcribe.
- (void)testATranscriptionSessionNamesItsLanguageInTheFieldTheModelReads
{
	NSDictionary<NSString *, NSDictionary *> *expected = @{
		@"gpt-live-transcribe": @{ @"model": @"gpt-live-transcribe", @"languages": @[ @"en" ] },
		@"a-model-added-later": @{ @"model": @"a-model-added-later", @"languages": @[ @"en" ] },
		@"gpt-realtime-whisper": @{ @"model": @"gpt-realtime-whisper", @"language": @"en" },
		@"gpt-4o-transcribe": @{ @"model": @"gpt-4o-transcribe", @"language": @"en" },
	};
	for (NSString *model in expected) {
		NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.openAI style:NFKRealtimeAPIStyleOpenAITranscription model:model];
		session.language = @"en";
		[session connect];
		NSDictionary *update = session.scripted.sentEvents.firstObject;
		XCTAssertEqualObjects(update[@"session"][@"audio"][@"input"][@"transcription"], expected[model], @"%@", model);
	}
}

// An ephemeral token connects to the constrained method as access_token; media other than audio goes to
// mediaHandler.
- (void)testGeminiLiveTakesAnEphemeralTokenAndHandsOnVideoFrames
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.googleGemini style:NFKRealtimeAPIStyleGeminiLive model:@"gemini-3.8-live"];
	session.apiKey = @"auth_tokens/abc";
	NSMutableData *audio = [NSMutableData data];
	NSMutableArray *media = [NSMutableArray array];
	session.audioHandler = ^(NSData *pcm) { [audio appendData:pcm]; };
	session.mediaHandler = ^(NSData *data, NSString *mimeType) { [media addObject:@[ data, mimeType ]]; };
	[session connect];
	NSURLComponents *url = [NSURLComponents componentsWithURL:session.scripted.request.URL resolvingAgainstBaseURL:NO];
	XCTAssertTrue([url.path hasSuffix:@"v1beta.GenerativeService.BidiGenerateContentConstrained"]);
	XCTAssertEqualObjects(url.queryItems, @[ [NSURLQueryItem queryItemWithName:@"access_token" value:@"auth_tokens/abc"] ]);

	[session.scripted push:[NSString stringWithFormat:@"{\"serverContent\":{\"modelTurn\":{\"parts\":[{\"inlineData\":{\"mimeType\":\"video/mp4\",\"data\":\"%@\"}},"
							"{\"inlineData\":{\"mimeType\":\"audio/pcm;rate=24000\",\"data\":\"%@\"}}]}}}", [self base64:@"frame"], [self base64:@"pcm"]]];
	XCTAssertEqualObjects(audio, [@"pcm" dataUsingEncoding:NSUTF8StringEncoding]);
	XCTAssertEqualObjects(media, (@[ @[ [@"frame" dataUsingEncoding:NSUTF8StringEncoding], @"video/mp4" ] ]));
}

// xAI's streaming STT takes the audio as binary frames and reports partial and final transcripts.
- (void)testXAIStreamingTranscriptionSendsBinaryAudioAndReportsPartials
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.xAI style:NFKRealtimeAPIStyleXAITranscription model:@"grok-voice-transcribe-2.0"];
	session.language = @"en";
	NSMutableArray *texts = [NSMutableArray array];
	session.textHandler = ^(NSString *text, NFKRealtimeTextKind kind) { [texts addObject:@[ text, @(kind) ]]; };
	[session connect];
	NSURLComponents *components = [NSURLComponents componentsWithURL:session.scripted.request.URL resolvingAgainstBaseURL:NO];
	XCTAssertTrue([components.queryItems containsObject:[NSURLQueryItem queryItemWithName:@"sample_rate" value:@"16000"]]);
	XCTAssertTrue([components.queryItems containsObject:[NSURLQueryItem queryItemWithName:@"language" value:@"en"]]);
	XCTAssertEqual(session.scripted.sentEvents.count, 0, @"the handshake query carries the configuration");
	[session appendAudio:[@"pcm" dataUsingEncoding:NSUTF8StringEncoding]];
	XCTAssertEqualObjects(session.scripted.sentData.firstObject, [@"pcm" dataUsingEncoding:NSUTF8StringEncoding]);
	[session finishInput];
	XCTAssertEqualObjects(session.scripted.sentEvents.lastObject, (@{ @"type": @"audio.done" }));
	[session.scripted push:@"{\"type\":\"transcript.partial\",\"text\":\"hel\",\"is_final\":false}"];
	[session.scripted push:@"{\"type\":\"transcript.partial\",\"text\":\"hello\",\"is_final\":true}"];
	XCTAssertEqualObjects(texts, (@[ @[ @"hel", @(NFKRealtimeTextKindInputTranscript) ], @[ @"hello", @(NFKRealtimeTextKindInputTranscriptFinal) ] ]));
}

- (void)testMistralRealtimeTranscriptionSpeaksItsProtocol
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.mistral style:NFKRealtimeAPIStyleMistralTranscription model:@"voxtral-mini-transcribe-realtime-2602"];
	NSMutableArray *texts = [NSMutableArray array];
	session.textHandler = ^(NSString *text, NFKRealtimeTextKind kind) { [texts addObject:text]; };
	[session connect];
	XCTAssertEqualObjects(session.scripted.request.URL.absoluteString,
						  @"wss://api.mistral.ai/v1/audio/transcriptions/realtime?model=voxtral-mini-transcribe-realtime-2602");
	XCTAssertEqualObjects(session.scripted.sentEvents.firstObject,
						  (@{ @"type": @"session.update", @"session": @{ @"audio_format": @{ @"encoding": @"pcm_s16le", @"sample_rate": @16000 } } }));
	[session appendAudio:[@"pcm" dataUsingEncoding:NSUTF8StringEncoding]];
	[session commitAudio];
	[session finishInput];
	XCTAssertEqualObjects(session.scripted.sentEvents[1][@"type"], @"input_audio.append");
	XCTAssertEqualObjects(session.scripted.sentEvents[2][@"type"], @"input_audio.flush");
	XCTAssertEqualObjects(session.scripted.sentEvents[3][@"type"], @"input_audio.end");
	[session.scripted push:@"{\"type\":\"transcription.text.delta\",\"text\":\"Bonjour\"}"];
	[session.scripted push:@"{\"type\":\"transcription.done\",\"text\":\"Bonjour.\",\"model\":\"v\"}"];
	XCTAssertEqualObjects(texts, (@[ @"Bonjour", @"Bonjour." ]));
}

// Meta's socket reads the key from the first frame: no header, no query the session adds.
- (void)testMetaTranscriptionSendsItsKeyInTheHandshakeFrameAndNoHeader
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.meta style:NFKRealtimeAPIStyleMetaTranscription model:@"muse-voice-transcribe-1.0"];
	[session connect];
	XCTAssertEqualObjects(session.scripted.request.URL.absoluteString, @"wss://api.meta.ai/v1/asr/realtime");
	XCTAssertNil([session.scripted.request valueForHTTPHeaderField:@"Authorization"]);
	XCTAssertEqual(session.inputSampleRate, 24000u);
	NSDictionary *handshake = @{ @"authorization": @{ @"accessToken": @"Bearer k" },
								 @"audioEncoding": @"PCM_24KHZ",
								 @"model": @"muse-voice-transcribe-1.0" };
	XCTAssertEqualObjects(session.scripted.sentFrames, (@[ handshake ]));
}

- (void)testMetaTranscriptionBuildsItsHandshakeFromTheSessionsProperties
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.meta style:NFKRealtimeAPIStyleMetaTranscription model:@"muse-voice-transcribe-1.0"];
	session.endpointURL = [NSURL URLWithString:@"wss://api.meta.ai/v1/asr/realtime?sessionId=mic-1"];
	session.inputSampleRate = 16000;
	session.language = @"English";
	session.extraConfiguration = @{ @"mode": @"DIARIZATION", @"partialMode": @"DELTA", @"emitAudioProgress": @NO,
									@"keywords": @[ @"Acme Mobile", @"eSIM" ] };
	[session connect];
	XCTAssertEqualObjects(session.scripted.request.URL.absoluteString, @"wss://api.meta.ai/v1/asr/realtime?sessionId=mic-1");
	XCTAssertNil([session.scripted.request valueForHTTPHeaderField:@"Authorization"]);
	NSDictionary *handshake = @{ @"authorization": @{ @"accessToken": @"Bearer k" },
								 @"audioEncoding": @"PCM_16KHZ",
								 @"model": @"muse-voice-transcribe-1.0",
								 @"languageBias": @[ @"English" ],
								 @"mode": @"DIARIZATION",
								 @"partialMode": @"DELTA",
								 @"emitAudioProgress": @NO,
								 @"keywords": @[ @"Acme Mobile", @"eSIM" ] };
	XCTAssertEqualObjects(session.scripted.sentEvents.firstObject, handshake);

	session.extraConfiguration = @{ @"languageBias": @[ @"English", @"French" ] };
	[session connect];
	NSArray *languages = @[ @"English", @"French" ];
	XCTAssertEqualObjects(session.scripted.sentEvents.firstObject[@"languageBias"], languages);
}

// The service takes audio after its {sessionId}; what is appended earlier goes out, in order, when it arrives.
- (void)testMetaTranscriptionHoldsAudioUntilTheAcknowledgementThenSendsBinaryFrames
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.meta style:NFKRealtimeAPIStyleMetaTranscription model:@"muse-voice-transcribe-1.0"];
	NSMutableArray<NSDictionary *> *events = [NSMutableArray array];
	session.eventHandler = ^(NSDictionary *event) { [events addObject:event]; };
	NSData *first = [@"pcm1" dataUsingEncoding:NSUTF8StringEncoding];
	NSData *second = [@"pcm2" dataUsingEncoding:NSUTF8StringEncoding];
	NSData *third = [@"pcm3" dataUsingEncoding:NSUTF8StringEncoding];
	[session connect];
	[session appendAudio:first];
	[session appendAudio:second];
	XCTAssertEqual(session.scripted.sentData.count, 0u);
	XCTAssertEqual(session.scripted.sentEvents.count, 1u);

	[session.scripted push:@"{\"sessionId\":\"550e8400\"}"];
	NSArray *flushed = @[ first, second ];
	XCTAssertEqualObjects(session.scripted.sentData, flushed);
	XCTAssertEqualObjects(events, (@[ @{ @"sessionId": @"550e8400" } ]));

	[session appendAudio:third];
	[session commitAudio];
	[session sendText:@"ignored"];
	[session finishInput];
	NSArray *afterHandshake = @[ first, second, third, @{ @"type": @"endStream" } ];
	XCTAssertEqualObjects([session.scripted.sentFrames subarrayWithRange:NSMakeRange(1, session.scripted.sentFrames.count - 1)], afterHandshake);
}

- (void)testMetaTranscriptionEndsTheStreamAfterTheHeldAudioWhenInputFinishesBeforeTheAcknowledgement
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.meta style:NFKRealtimeAPIStyleMetaTranscription model:@"muse-voice-transcribe-1.0"];
	NSData *audio = [@"pcm" dataUsingEncoding:NSUTF8StringEncoding];
	[session connect];
	[session appendAudio:audio];
	[session finishInput];
	XCTAssertEqual(session.scripted.sentFrames.count, 1u);
	[session.scripted push:@"{\"sessionId\":\"s1\"}"];
	[session.scripted push:@"{\"sessionId\":\"s1\"}"];
	NSArray *afterHandshake = @[ audio, @{ @"type": @"endStream" } ];
	XCTAssertEqualObjects([session.scripted.sentFrames subarrayWithRange:NSMakeRange(1, session.scripted.sentFrames.count - 1)], afterHandshake);
}

- (void)testAReconnectedMetaSessionHoldsAudioForItsOwnAcknowledgement
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.meta style:NFKRealtimeAPIStyleMetaTranscription model:@"muse-voice-transcribe-1.0"];
	NSData *stale = [@"old" dataUsingEncoding:NSUTF8StringEncoding];
	NSData *fresh = [@"new" dataUsingEncoding:NSUTF8StringEncoding];
	[session connect];
	[session appendAudio:stale];
	[session close];
	[session connect];
	[session.scripted push:@"{\"sessionId\":\"s2\"}"];
	XCTAssertEqual(session.scripted.sentData.count, 0u);

	[session close];
	[session connect];
	[session appendAudio:fresh];
	XCTAssertEqual(session.scripted.sentData.count, 0u);
	[session.scripted push:@"{\"sessionId\":\"s3\"}"];
	XCTAssertEqualObjects(session.scripted.sentData, (@[ fresh ]));
}

// PUSH_TO_TALK, the service's default: partials replace one another and the transcript marked final ends the turn.
- (void)testMetaPushToTalkReportsPartialsAndEndsTheTurnAtTheFinalTranscript
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.meta style:NFKRealtimeAPIStyleMetaTranscription model:@"muse-voice-transcribe-1.0"];
	NSMutableArray *texts = [NSMutableArray array];
	NSMutableArray<NSString *> *types = [NSMutableArray array];
	__block NSUInteger turns = 0;
	session.textHandler = ^(NSString *text, NFKRealtimeTextKind kind) { [texts addObject:@[ text, @(kind) ]]; };
	session.eventHandler = ^(NSDictionary *event) { [types addObject:event[@"type"] ?: @"acknowledgement"]; };
	session.turnHandler = ^{ turns += 1; };
	[session connect];
	[session.scripted push:@"{\"sessionId\":\"s1\"}"];
	[session.scripted push:@"{\"type\":\"audioProgress\",\"audioProcessedMs\":800}"];
	[session.scripted push:@"{\"type\":\"transcript\",\"transcript\":\"I fixed the bug\",\"final\":false,\"audioProcessedMs\":1600}"];
	[session.scripted push:@"{\"type\":\"transcript\",\"transcript\":\"I fixed the bug. By fixed\",\"final\":false,\"audioProcessedMs\":2400}"];
	[session.scripted push:@"{\"type\":\"somethingNew\",\"transcript\":\"ignored\"}"];
	XCTAssertEqual(turns, 0u);
	[session.scripted push:@"{\"type\":\"transcript\",\"transcript\":\"I fixed the bug. By fixed, I mean it.\",\"final\":true,\"audioProcessedMs\":4000}"];
	XCTAssertEqualObjects(texts, (@[ @[ @"I fixed the bug", @(NFKRealtimeTextKindInputTranscript) ],
									 @[ @"I fixed the bug. By fixed", @(NFKRealtimeTextKindInputTranscript) ],
									 @[ @"I fixed the bug. By fixed, I mean it.", @(NFKRealtimeTextKindInputTranscriptFinal) ] ]));
	XCTAssertEqual(turns, 1u);
	XCTAssertEqualObjects(types, (@[ @"acknowledgement", @"audioProgress", @"transcript", @"transcript", @"somethingNew", @"transcript" ]));
}

// ENDPOINTING and DIARIZATION: a turn ends at its speechComplete, whose transcript may differ from the last partial.
- (void)testMetaTurnDetectionEndsEachTurnAtItsSpeechComplete
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.meta style:NFKRealtimeAPIStyleMetaTranscription model:@"muse-voice-transcribe-1.0"];
	session.extraConfiguration = @{ @"mode": @"DIARIZATION" };
	NSMutableArray *texts = [NSMutableArray array];
	NSMutableArray<NSDictionary *> *events = [NSMutableArray array];
	__block NSUInteger turns = 0;
	session.textHandler = ^(NSString *text, NFKRealtimeTextKind kind) { [texts addObject:@[ text, @(kind) ]]; };
	session.eventHandler = ^(NSDictionary *event) { [events addObject:event]; };
	session.turnHandler = ^{ turns += 1; };
	[session connect];
	[session.scripted push:@"{\"sessionId\":\"s1\"}"];
	[session.scripted push:@"{\"type\":\"speechStart\",\"turnId\":1,\"audioProcessedMs\":1200}"];
	[session.scripted push:@"{\"type\":\"transcript\",\"transcript\":\"thanks for calling\",\"final\":false,\"audioProcessedMs\":2400}"];
	[session.scripted push:@"{\"type\":\"speaker\",\"label\":\"A\",\"audioProcessedMs\":2480}"];
	[session.scripted push:@"{\"type\":\"transcript\",\"transcript\":\"thanks for calling how can i help\",\"final\":true,\"audioProcessedMs\":3400}"];
	[session.scripted push:@"{\"type\":\"speechEnd\",\"turnId\":1,\"audioProcessedMs\":3600}"];
	XCTAssertEqual(turns, 0u);
	[session.scripted push:@"{\"type\":\"speechComplete\",\"turnId\":1,\"transcript\":\"Thanks for calling. How can I help?\",\"audioProcessedMs\":3600}"];
	XCTAssertEqualObjects(texts, (@[ @[ @"thanks for calling", @(NFKRealtimeTextKindInputTranscript) ],
									 @[ @"thanks for calling how can i help", @(NFKRealtimeTextKindInputTranscript) ],
									 @[ @"Thanks for calling. How can I help?", @(NFKRealtimeTextKindInputTranscriptFinal) ] ]));
	XCTAssertEqual(turns, 1u);
	XCTAssertEqualObjects([events valueForKey:@"type"], (@[ NSNull.null, @"speechStart", @"transcript", @"speaker", @"transcript", @"speechEnd", @"speechComplete" ]));
	XCTAssertEqualObjects(events[3][@"label"], @"A");
	XCTAssertEqualObjects(events[1][@"turnId"], @1);
}

- (void)testAMetaErrorFrameReachesTheErrorHandlerWithItsMessage
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.meta style:NFKRealtimeAPIStyleMetaTranscription model:@"muse-voice-transcribe-1.0"];
	__block NSError *reported = nil;
	__block NSDictionary *raw = nil;
	session.errorHandler = ^(NSError *error) { reported = error; };
	session.eventHandler = ^(NSDictionary *event) { raw = event; };
	[session connect];
	[session appendAudio:[@"pcm" dataUsingEncoding:NSUTF8StringEncoding]];
	[session.scripted push:@"{\"type\":\"error\",\"message\":\"Unsupported audioEncoding\",\"sessionId\":\"\",\"errorType\":\"invalid_request_error\","
							"\"errorCode\":\"invalid_value\",\"errorParam\":\"audioEncoding\"}"];
	XCTAssertEqualObjects(reported.localizedDescription, @"Unsupported audioEncoding");
	XCTAssertEqualObjects(raw[@"errorParam"], @"audioEncoding");
	XCTAssertEqual(session.scripted.sentData.count, 0u, @"an error frame is not the acknowledgement");
}

// A close frame from the service fails the pending receive whatever its code; only a code other than 1000 is a failure.
- (void)testAServiceCloseWithCode1000IsNotAnErrorAndAnyOtherCodeNamesItself
{
	NSURLRequest *request = [NSURLRequest requestWithURL:[NSURL URLWithString:@"wss://api.meta.ai/v1/asr/realtime"]];
	NFKRealtimeWebSocket *socket = [[NFKRealtimeWebSocket alloc] initWithRequest:request session:nil];
	NSError *notConnected = [NSError errorWithDomain:NSPOSIXErrorDomain code:ENOTCONN userInfo:nil];
	NSData *reason = [@"Max session duration reached" dataUsingEncoding:NSUTF8StringEncoding];
	XCTAssertNil([socket errorForCloseCode:NSURLSessionWebSocketCloseCodeNormalClosure reason:nil receiveError:notConnected]);
	XCTAssertEqualObjects([socket errorForCloseCode:NSURLSessionWebSocketCloseCodeInvalid reason:nil receiveError:notConnected], notConnected);
	XCTAssertEqualObjects([socket errorForCloseCode:NSURLSessionWebSocketCloseCodeInternalServerError reason:reason receiveError:notConnected].localizedDescription,
						  @"the realtime service closed the socket with code 1011: Max session duration reached");
	XCTAssertEqualObjects([socket errorForCloseCode:NSURLSessionWebSocketCloseCodePolicyViolation reason:nil receiveError:notConnected].localizedDescription,
						  @"the realtime service closed the socket with code 1008");
}

- (void)testStreamingSpeechSendsTextAndReportsAudio
{
	NFKScriptedSession *xai = [self sessionFor:NFKRemoteProvider.xAI style:NFKRealtimeAPIStyleXAISpeech model:@"m"];
	xai.voice = @"eve";
	NSMutableData *audio = [NSMutableData data];
	xai.audioHandler = ^(NSData *pcm) { [audio appendData:pcm]; };
	[xai connect];
	XCTAssertTrue([xai.scripted.request.URL.query containsString:@"voice=eve"]);
	[xai sendText:@"Hello"];
	[xai finishInput];
	XCTAssertEqualObjects(xai.scripted.sentEvents[0], (@{ @"type": @"text.delta", @"delta": @"Hello" }));
	XCTAssertEqualObjects(xai.scripted.sentEvents[1], (@{ @"type": @"text.done" }));
	[xai.scripted push:[NSString stringWithFormat:@"{\"type\":\"audio.delta\",\"delta\":\"%@\"}", [self base64:@"s1"]]];
	XCTAssertEqualObjects(audio, [@"s1" dataUsingEncoding:NSUTF8StringEncoding]);

	NFKScriptedSession *together = [self sessionFor:NFKRemoteProvider.together style:NFKRealtimeAPIStyleTogetherSpeech model:@"hexgrad/Kokoro-82M"];
	NSMutableData *spoken = [NSMutableData data];
	together.audioHandler = ^(NSData *pcm) { [spoken appendData:pcm]; };
	[together connect];
	[together sendText:@"Hi"];
	[together finishInput];
	XCTAssertEqualObjects(together.scripted.sentEvents[0], (@{ @"type": @"input_text_buffer.append", @"text": @"Hi" }));
	XCTAssertEqualObjects(together.scripted.sentEvents[1][@"type"], @"input_text_buffer.commit");
	[together.scripted push:[NSString stringWithFormat:@"{\"type\":\"conversation.item.audio_output.delta\",\"delta\":\"%@\"}", [self base64:@"t1"]]];
	XCTAssertEqualObjects(spoken, [@"t1" dataUsingEncoding:NSUTF8StringEncoding]);
}

- (void)testLiveMusicSetsPromptsConfigurationAndPlayback
{
	NFKScriptedSession *music = [self sessionFor:NFKRemoteProvider.googleGemini style:NFKRealtimeAPIStyleGeminiLiveMusic model:@"lyria-realtime-exp"];
	NSMutableData *audio = [NSMutableData data];
	music.audioHandler = ^(NSData *pcm) { [audio appendData:pcm]; };
	[music connect];
	XCTAssertEqual(music.outputSampleRate, 48000);
	XCTAssertTrue([music.scripted.request.URL.absoluteString containsString:@"v1alpha.GenerativeService.BidiGenerateMusic"]);
	[music setMusicPrompts:@[ @{ @"text": @"minimal techno", @"weight": @1.0 } ]];
	[music setMusicConfiguration:@{ @"bpm": @120 }];
	[music playMusic];
	XCTAssertEqualObjects(music.scripted.sentEvents[1][@"clientContent"][@"weightedPrompts"][0][@"text"], @"minimal techno");
	XCTAssertEqualObjects(music.scripted.sentEvents[2], (@{ @"musicGenerationConfig": @{ @"bpm": @120 } }));
	XCTAssertEqualObjects(music.scripted.sentEvents[3], (@{ @"playbackControl": @"PLAY" }));
	[music resetMusicContext];
	XCTAssertEqualObjects(music.scripted.sentEvents[4], (@{ @"playbackControl": @"RESET_CONTEXT" }));
	[music.scripted push:[NSString stringWithFormat:@"{\"serverContent\":{\"audioChunks\":[{\"data\":\"%@\",\"mimeType\":\"audio/l16;rate=48000;channels=2\"}]}}", [self base64:@"mu"]]];
	XCTAssertEqualObjects(audio, [@"mu" dataUsingEncoding:NSUTF8StringEncoding]);
}

- (void)testAnErrorEventReachesTheErrorHandlerAndCloseClosesTheSocket
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.together style:NFKRealtimeAPIStyleTogetherTranscription model:@"openai/whisper-large-v3"];
	__block NSError *reported = nil;
	session.errorHandler = ^(NSError *error) { reported = error; };
	[session connect];
	XCTAssertTrue([session.scripted.request.URL.query containsString:@"input_audio_format=pcm_s16le_16000"]);
	[session.scripted push:@"{\"type\":\"error\",\"error\":{\"message\":\"bad audio\"}}"];
	XCTAssertEqualObjects(reported.localizedDescription, @"bad audio");
	[session close];
	XCTAssertTrue(session.scripted.closed);
	XCTAssertFalse(session.isConnected);
}

#pragma mark GPT-Live

- (void)testGPTLiveStartsItsSessionWithoutAQueryAndDelegatesItsTools
{
	XCTAssertEqualObjects([NFKRealtimeSession sessionForProvider:NFKRemoteProvider.openAI apiStyle:NFKRealtimeAPIStyleOpenAILive apiKey:@"k" modelName:@"gpt-live-1.2"].endpointURL.absoluteString,
						  @"wss://api.openai.com/v1/live/sessions");
	XCTAssertNil([NFKRealtimeSession sessionForProvider:NFKRemoteProvider.xAI apiStyle:NFKRealtimeAPIStyleOpenAILive apiKey:@"k" modelName:@"m"]);
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.openAI style:NFKRealtimeAPIStyleOpenAILive model:@"gpt-live-1.2"];
	session.instructions = @"Be brief.";
	session.voice = @"marin";
	session.tools = @[ @{ @"name": @"lookup", @"parameters": @{ @"type": @"object" } } ];
	session.extraConfiguration = @{ @"speech_eagerness": @"high", @"store": @YES };
	[session connect];

	XCTAssertEqualObjects(session.scripted.request.URL.absoluteString, @"wss://api.openai.com/v1/live/sessions");
	XCTAssertEqualObjects([session.scripted.request valueForHTTPHeaderField:@"Authorization"], @"Bearer k");
	NSDictionary *start = session.scripted.sentEvents.firstObject;
	XCTAssertEqualObjects(start[@"type"], @"session.start");
	NSDictionary *configured = start[@"session"];
	XCTAssertEqualObjects(configured[@"model"], @"gpt-live-1.2");
	XCTAssertEqualObjects(configured[@"instructions"], @"Be brief.");
	XCTAssertEqualObjects(configured[@"audio"], (@{ @"format": @{ @"type": @"audio/pcm", @"rate": @24000 }, @"output": @{ @"voice": @"marin" } }));
	XCTAssertEqualObjects(configured[@"delegation"][@"type"], @"responses");
	XCTAssertEqualObjects(configured[@"delegation"][@"responses"][@"tools"][0][@"type"], @"function");
	XCTAssertEqualObjects(configured[@"delegation"][@"responses"][@"tools"][0][@"name"], @"lookup");
	XCTAssertEqualObjects(configured[@"speech_eagerness"], @"high");
	XCTAssertEqualObjects(configured[@"store"], @YES);
	XCTAssertEqual(session.outputSampleRate, 24000u);
}

- (void)testGPTLiveAtSixteenKilohertzStatesTheRateForBothDirections
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.openAI style:NFKRealtimeAPIStyleOpenAILive model:@"gpt-live-1.2"];
	session.inputSampleRate = 16000;
	[session connect];
	NSDictionary *configured = session.scripted.sentEvents.firstObject[@"session"];
	XCTAssertEqualObjects(configured[@"audio"], (@{ @"format": @{ @"type": @"audio/pcm", @"rate": @16000 } }));
	XCTAssertNil(configured[@"delegation"]);
	XCTAssertNil(configured[@"instructions"]);
	XCTAssertEqual(session.outputSampleRate, 16000u);
}

- (void)testGPTLiveHoldsWhatIsSentUntilTheSessionStarts
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.openAI style:NFKRealtimeAPIStyleOpenAILive model:@"gpt-live-1.2"];
	__weak NFKScriptedSession *weakSession = session;
	session.eventHandler = ^(NSDictionary *event) {
		if ([event[@"type"] isEqual:@"session.started"]) {
			[weakSession setInputMuted:YES];
		}
	};
	[session connect];
	[session appendAudio:[@"one" dataUsingEncoding:NSUTF8StringEncoding]];
	[session appendContext:@"Returning customer." kind:NFKRealtimeContextKindThinking delegationIdentifier:nil];
	[session appendAudio:[@"two" dataUsingEncoding:NSUTF8StringEncoding]];
	[session finishInput];
	XCTAssertEqualObjects([session.scripted.sentEvents valueForKey:@"type"], (@[ @"session.start" ]));

	[session.scripted push:@"{\"type\":\"error\",\"error\":{\"message\":\"slow\"}}"];
	XCTAssertEqual(session.scripted.sentEvents.count, 1u);
	[session.scripted push:@"{\"type\":\"session.started\",\"session\":{\"id\":\"sess_1\"}}"];
	XCTAssertEqualObjects([session.scripted.sentEvents valueForKey:@"type"],
						  (@[ @"session.start", @"session.input_audio.append", @"session.thinking.append",
							  @"session.input_audio.append", @"session.close", @"session.input_audio.mute" ]));
	XCTAssertEqualObjects(session.scripted.sentEvents[1][@"audio"], [self base64:@"one"]);
	XCTAssertEqualObjects(session.scripted.sentEvents[3][@"audio"], [self base64:@"two"]);

	[session appendAudio:[@"three" dataUsingEncoding:NSUTF8StringEncoding]];
	XCTAssertEqualObjects(session.scripted.sentEvents.lastObject[@"audio"], [self base64:@"three"]);
	XCTAssertEqual(session.scripted.sentEvents.count, 7u);
}

- (void)testAReconnectedGPTLiveSessionHoldsForItsOwnStartAndDropsTheEarlierHold
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.openAI style:NFKRealtimeAPIStyleOpenAILive model:@"gpt-live-1.2"];
	[session connect];
	[session appendAudio:[@"old" dataUsingEncoding:NSUTF8StringEncoding]];
	NFKScriptedSocket *first = session.scripted;
	[session close];
	[session connect];
	[session appendAudio:[@"new" dataUsingEncoding:NSUTF8StringEncoding]];
	first.closeHandler(nil);
	XCTAssertEqual(session.scripted.sentEvents.count, 1u);
	[session.scripted push:@"{\"type\":\"session.started\"}"];
	XCTAssertEqual(first.sentEvents.count, 1u);
	XCTAssertEqual(session.scripted.sentEvents.count, 2u);
	XCTAssertEqualObjects(session.scripted.sentEvents[1][@"audio"], [self base64:@"new"]);
}

- (void)testGPTLiveSendsItsClientEvents
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.openAI style:NFKRealtimeAPIStyleOpenAILive model:@"gpt-live-1.2"];
	[session connect];
	[session.scripted push:@"{\"type\":\"session.started\"}"];
	[session appendAudio:[@"pcm" dataUsingEncoding:NSUTF8StringEncoding]];
	[session commitAudio];
	[session sendText:@"typed"];
	[session setInputMuted:YES];
	[session setInputMuted:NO];
	[session appendContext:@"Use metric units." kind:NFKRealtimeContextKindInstructions delegationIdentifier:nil];
	[session appendContext:@"The order shipped." kind:NFKRealtimeContextKindThinking delegationIdentifier:@"del_1"];
	[session appendContext:@"Still checking." kind:NFKRealtimeContextKindCommentary delegationIdentifier:@"del_1"];
	[session updateInstructions:@"ignored" tools:nil];
	[session updateInstructions:nil tools:@[ @{ @"name": @"refund" } ]];
	[session sendToolResult:@"{\"ok\":true}" forCallIdentifier:@"call_1" name:@"lookup"];
	[session requestResponse];
	[session finishInput];

	NSArray<NSDictionary *> *sent = session.scripted.sentEvents;
	XCTAssertEqual(sent.count, 11u);
	XCTAssertEqualObjects(sent[1], (@{ @"type": @"session.input_audio.append", @"audio": [self base64:@"pcm"] }));
	XCTAssertEqualObjects(sent[2], (@{ @"type": @"session.input_audio.mute" }));
	XCTAssertEqualObjects(sent[3], (@{ @"type": @"session.input_audio.unmute" }));
	XCTAssertEqualObjects(sent[4], (@{ @"type": @"session.instructions.append", @"delegation_id": NSNull.null, @"content": @"Use metric units." }));
	XCTAssertEqualObjects(sent[5], (@{ @"type": @"session.thinking.append", @"delegation_id": @"del_1", @"content": @"The order shipped." }));
	XCTAssertEqualObjects(sent[6][@"type"], @"session.commentary.append");
	XCTAssertEqualObjects(sent[7][@"type"], @"session.update");
	XCTAssertEqualObjects(sent[7][@"session"][@"delegation"][@"responses"][@"tools"][0][@"name"], @"refund");
	XCTAssertEqualObjects(sent[8], (@{ @"type": @"response.item.create",
									   @"item": @{ @"type": @"function_call_output", @"call_id": @"call_1", @"output": @"{\"ok\":true}" } }));
	XCTAssertEqualObjects(sent[9], (@{ @"type": @"response.create" }));
	XCTAssertEqualObjects(sent[10], (@{ @"type": @"session.close" }));
}

- (void)testGPTLiveReportsAudioTranscriptsAndTheDelegatedRunsCallsAndText
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.openAI style:NFKRealtimeAPIStyleOpenAILive model:@"gpt-live-1.2"];
	NSMutableData *audio = [NSMutableData data];
	NSMutableArray<NSString *> *texts = [NSMutableArray array];
	__block NSDictionary *call = nil;
	__block NSUInteger turns = 0;
	__block NSError *reported = nil;
	session.audioHandler = ^(NSData *pcm) { [audio appendData:pcm]; };
	session.textHandler = ^(NSString *text, NFKRealtimeTextKind kind) { [texts addObject:[NSString stringWithFormat:@"%ld:%@", (long)kind, text]]; };
	session.toolCallHandler = ^(NSDictionary *toolCall) { call = toolCall; };
	session.turnHandler = ^{ turns++; };
	session.errorHandler = ^(NSError *error) { reported = error; };
	[session connect];

	[session.scripted push:@"{\"type\":\"session.started\",\"session\":{\"id\":\"sess_1\"}}"];
	[session.scripted push:[NSString stringWithFormat:@"{\"type\":\"session.output_audio.delta\",\"delta\":\"%@\"}", [self base64:@"out"]]];
	[session.scripted push:@"{\"type\":\"session.input_transcript.delta\",\"delta\":\"hi\",\"start_ms\":0,\"end_ms\":400}"];
	[session.scripted push:@"{\"type\":\"session.output_transcript.delta\",\"delta\":\"hello\",\"start_ms\":500,\"end_ms\":900}"];
	[session.scripted push:@"{\"type\":\"response.event\",\"delegation_id\":\"del_1\",\"event\":{\"type\":\"response.output_text.delta\",\"delta\":\"Found it.\"}}"];
	[session.scripted push:@"{\"type\":\"response.event\",\"delegation_id\":\"del_1\",\"event\":{\"type\":\"response.output_item.done\",\"item\":{\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"lookup\",\"arguments\":\"{\\\"q\\\":\\\"order\\\"}\"}}}"];
	[session.scripted push:@"{\"type\":\"response.event\",\"delegation_id\":\"del_1\",\"event\":{\"type\":\"response.completed\"}}"];
	[session.scripted push:@"{\"type\":\"error\",\"error\":{\"code\":\"immutable_field_update\",\"message\":\"delegation is immutable\"}}"];

	XCTAssertEqualObjects(audio, [@"out" dataUsingEncoding:NSUTF8StringEncoding]);
	XCTAssertEqualObjects(texts, (@[ [NSString stringWithFormat:@"%ld:hi", (long)NFKRealtimeTextKindInputTranscript],
									[NSString stringWithFormat:@"%ld:hello", (long)NFKRealtimeTextKindOutputTranscript],
									[NSString stringWithFormat:@"%ld:Found it.", (long)NFKRealtimeTextKindResponse] ]));
	XCTAssertEqualObjects(call, (@{ @"id": @"call_1", @"name": @"lookup", @"arguments": @{ @"q": @"order" } }));
	XCTAssertEqual(turns, 0u);
	XCTAssertEqualObjects(reported.localizedDescription, @"delegation is immutable");
}

#pragma mark Gemini Live Interactions

- (NFKScriptedSession *)interactionSessionAttachedTo:(nullable NSString *)identifier
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.googleGemini style:NFKRealtimeAPIStyleGeminiLiveInteractions model:@"gemini-live-duplex-1"];
	session.interactionIdentifier = identifier;
	return session;
}

- (void)testLiveInteractionsAttachesToAnInteractionWithItsKeyInAHeader
{
	XCTAssertEqualObjects([NFKRealtimeSession sessionForProvider:NFKRemoteProvider.googleGemini apiStyle:NFKRealtimeAPIStyleGeminiLiveInteractions apiKey:@"k" modelName:@"m"].endpointURL.absoluteString,
						  @"wss://generativelanguage.googleapis.com/v1beta/interactions/live");
	XCTAssertNil([NFKRealtimeSession sessionForProvider:NFKRemoteProvider.openAI apiStyle:NFKRealtimeAPIStyleGeminiLiveInteractions apiKey:@"k" modelName:@"m"]);
	NFKScriptedSession *session = [self interactionSessionAttachedTo:@"v1_abc"];
	[session connect];
	XCTAssertEqualObjects(session.scripted.request.URL.absoluteString, @"wss://generativelanguage.googleapis.com/v1beta/interactions/live");
	XCTAssertEqualObjects([session.scripted.request valueForHTTPHeaderField:@"x-goog-api-key"], @"k");
	XCTAssertNil([session.scripted.request valueForHTTPHeaderField:@"Authorization"]);
	XCTAssertEqualObjects(session.scripted.sentEvents.firstObject, (@{ @"event_type": @"interaction.connect", @"id": @"v1_abc" }));
	XCTAssertEqual(session.inputSampleRate, 16000u);
	XCTAssertEqual(session.outputSampleRate, 24000u);
}

- (void)testLiveInteractionsTakesATokenInTheQueryAndRefusesToCreateWithOne
{
	NFKScriptedSession *attached = [self interactionSessionAttachedTo:@"v1_abc"];
	attached.apiKey = @"auth_tokens/t";
	[attached connect];
	XCTAssertEqualObjects(attached.scripted.request.URL.query, @"auth_token=auth_tokens/t");
	XCTAssertNil([attached.scripted.request valueForHTTPHeaderField:@"x-goog-api-key"]);

	NFKScriptedSession *creating = [self interactionSessionAttachedTo:nil];
	creating.apiKey = @"auth_tokens/t";
	__block NSError *closedWith = nil;
	XCTestExpectation *closed = [self expectationWithDescription:@"closed"];
	creating.closeHandler = ^(NSError *error) {
		closedWith = error;
		[closed fulfill];
	};
	[creating connect];
	[self waitForExpectations:@[ closed ] timeout:5];
	XCTAssertNil(creating.scripted);
	XCTAssertTrue([closedWith.localizedDescription containsString:@"interactionIdentifier"]);
}

- (void)testLiveInteractionsSendsItsClientEvents
{
	NFKScriptedSession *session = [self interactionSessionAttachedTo:@"v1_abc"];
	[session connect];
	[session appendAudio:[@"pcm" dataUsingEncoding:NSUTF8StringEncoding]];
	[session appendVideoFrame:[@"jpg" dataUsingEncoding:NSUTF8StringEncoding] mimeType:@"image/jpeg"];
	[session commitAudio];
	[session sendText:@"typed"];
	[session requestResponse];
	[session sendToolResult:@"{\"temp\":21}" forCallIdentifier:@"fc_1" name:@"weather"];
	[session updateInstructions:nil tools:@[ @{ @"name": @"weather" } ]];
	[session finishInput];

	NSArray<NSDictionary *> *sent = session.scripted.sentEvents;
	XCTAssertEqual(sent.count, 6u);
	XCTAssertEqualObjects(sent[1], (@{ @"event_type": @"input.audio.append", @"data": [self base64:@"pcm"] }));
	XCTAssertEqualObjects(sent[2], (@{ @"event_type": @"input.video.append", @"mime_type": @"image/jpeg", @"data": [self base64:@"jpg"] }));
	XCTAssertEqualObjects(sent[3], (@{ @"event_type": @"function_result", @"call_id": @"fc_1", @"name": @"weather", @"is_error": @NO, @"result": @"{\"temp\":21}" }));
	XCTAssertEqualObjects(sent[4][@"event_type"], @"interaction.update");
	XCTAssertNil(sent[4][@"system_instruction"]);
	XCTAssertEqualObjects(sent[4][@"tools"], (@[ @{ @"type": @"function", @"name": @"weather", @"parameters": @{ @"type": @"object", @"properties": @{} } } ]));
	XCTAssertEqualObjects(sent[5], (@{ @"event_type": @"interaction.complete" }));
}

- (void)testLiveInteractionsReportsAudioTranscriptsByTheirSourceCallsAndStatus
{
	NFKScriptedSession *session = [self interactionSessionAttachedTo:@"v1_abc"];
	NSMutableData *audio = [NSMutableData data];
	NSMutableArray<NSString *> *texts = [NSMutableArray array];
	__block NSDictionary *call = nil;
	__block NSUInteger turns = 0;
	NSMutableArray<NSError *> *errors = [NSMutableArray array];
	session.audioHandler = ^(NSData *pcm) { [audio appendData:pcm]; };
	session.textHandler = ^(NSString *text, NFKRealtimeTextKind kind) { [texts addObject:[NSString stringWithFormat:@"%ld:%@", (long)kind, text]]; };
	session.toolCallHandler = ^(NSDictionary *toolCall) { call = toolCall; };
	session.turnHandler = ^{ turns++; };
	session.errorHandler = ^(NSError *error) { [errors addObject:error]; };
	[session connect];

	[session.scripted push:@"{\"event_type\":\"interaction.connected\"}"];
	[session.scripted push:[NSString stringWithFormat:@"{\"event_type\":\"output.audio.append\",\"mime_type\":\"audio/pcm;rate=24000\",\"data\":\"%@\"}", [self base64:@"out"]]];
	[session.scripted push:@"{\"event_type\":\"output.transcript.start\",\"transcript_id\":\"t1\",\"source\":\"user\"}"];
	[session.scripted push:@"{\"event_type\":\"output.transcript.delta\",\"transcript_id\":\"t1\",\"transcription_type\":\"interim\",\"text\":\"what's the\"}"];
	[session.scripted push:@"{\"event_type\":\"output.transcript.delta\",\"transcript_id\":\"t1\",\"transcription_type\":\"final\",\"text\":\"what's the weather\"}"];
	[session.scripted push:@"{\"event_type\":\"output.transcript.stop\",\"transcript_id\":\"t1\"}"];
	[session.scripted push:@"{\"event_type\":\"output.transcript.start\",\"transcript_id\":\"t2\",\"source\":\"model\"}"];
	[session.scripted push:@"{\"event_type\":\"output.transcript.delta\",\"transcript_id\":\"t2\",\"transcription_type\":\"interim\",\"text\":\"Let me check.\"}"];
	[session.scripted push:@"{\"event_type\":\"function_call\",\"call_id\":\"fc_1\",\"name\":\"weather\",\"arguments\":{\"city\":\"Oslo\"}}"];
	[session.scripted push:@"{\"event_type\":\"step.start\"}"];
	[session.scripted push:@"{\"event_type\":\"interaction.status_update\",\"status\":\"in_progress\"}"];
	[session.scripted push:@"{\"event_type\":\"interaction.status_update\",\"status\":\"idle\"}"];
	[session.scripted push:@"{\"event_type\":\"interaction.status_update\",\"status\":\"failed\"}"];
	[session.scripted push:@"{\"event_type\":\"error\",\"error\":{\"code\":\"INVALID_ARGUMENT\",\"message\":\"bad frame\"}}"];

	XCTAssertEqualObjects(audio, [@"out" dataUsingEncoding:NSUTF8StringEncoding]);
	XCTAssertEqualObjects(texts, (@[ [NSString stringWithFormat:@"%ld:what's the", (long)NFKRealtimeTextKindInputTranscript],
									[NSString stringWithFormat:@"%ld:what's the weather", (long)NFKRealtimeTextKindInputTranscriptFinal],
									[NSString stringWithFormat:@"%ld:Let me check.", (long)NFKRealtimeTextKindOutputTranscript] ]));
	XCTAssertEqualObjects(call, (@{ @"id": @"fc_1", @"name": @"weather", @"arguments": @{ @"city": @"Oslo" } }));
	XCTAssertEqual(turns, 1u);
	XCTAssertEqual(errors.count, 2u);
	XCTAssertEqualObjects(errors.lastObject.localizedDescription, @"bad frame");
}

- (void)testLiveInteractionsCreatesItsInteractionFromTheSessionsProperties
{
	NFKScriptedSession *session = [self interactionSessionAttachedTo:nil];
	session.instructions = @"Model backchannel frequency: LOW.";
	session.voice = @"Fola";
	session.language = @"en-US";
	session.tools = @[ @{ @"name": @"weather" } ];
	session.extraConfiguration = @{ @"generation_config": @{ @"thinking_level": @"low" } };
	NSDictionary *body = [session interactionCreationBody];
	XCTAssertEqualObjects(body[@"model"], @"gemini-live-duplex-1");
	XCTAssertEqualObjects(body[@"store"], @NO);
	XCTAssertEqualObjects(body[@"system_instruction"], @"Model backchannel frequency: LOW.");
	XCTAssertEqualObjects(body[@"tools"][0][@"type"], @"function");
	XCTAssertEqualObjects(body[@"generation_config"], (@{ @"speech_config": @{ @"voice": @"Fola", @"language": @"en-US" },
														  @"audio_config": @{ @"input_stream": @"audio/pcm;rate=16000" },
														  @"thinking_level": @"low" }));
}

- (void)testLiveInteractionsCreatesTheInteractionThenConnectsAndSendsWhatWasHeld
{
	[NFKStubHubProtocol reset];
	[NFKStubHubProtocol setResponse:[NFKStubHubResponse responseWithStatus:200 body:[@"{\"id\":\"v1_new\"}" dataUsingEncoding:NSUTF8StringEncoding]]
							forPath:@"/v1beta/interactions"];
	NFKScriptedSession *session = [self interactionSessionAttachedTo:nil];
	session.endpointURL = [NSURL URLWithString:@"ws://hub.test/v1beta/interactions/live"];
	session.URLSession = [NFKStubHubProtocol session];
	session.eventsSent = [self expectationWithDescription:@"connect and the held audio"];
	session.expectedEventCount = 2;
	[session connect];
	[session appendAudio:[@"pcm" dataUsingEncoding:NSUTF8StringEncoding]];
	[self waitForExpectations:@[ session.eventsSent ] timeout:10];

	NSURLRequest *creation = [NFKStubHubProtocol requestsForPath:@"/v1beta/interactions"].firstObject;
	XCTAssertEqualObjects(creation.HTTPMethod, @"POST");
	XCTAssertEqualObjects(creation.URL.absoluteString, @"http://hub.test/v1beta/interactions");
	XCTAssertEqualObjects([creation valueForHTTPHeaderField:@"x-goog-api-key"], @"k");
	XCTAssertEqualObjects(session.interactionIdentifier, @"v1_new");
	XCTAssertEqualObjects(session.scripted.sentEvents[0], (@{ @"event_type": @"interaction.connect", @"id": @"v1_new" }));
	XCTAssertEqualObjects(session.scripted.sentEvents[1][@"event_type"], @"input.audio.append");
	[NFKStubHubProtocol reset];
}

- (void)testAFailedInteractionCreationReachesTheErrorAndCloseHandlersAndOpensNoSocket
{
	[NFKStubHubProtocol reset];
	NSData *refusal = [@"{\"error\":{\"message\":\"API key not valid\"}}" dataUsingEncoding:NSUTF8StringEncoding];
	[NFKStubHubProtocol setResponse:[NFKStubHubResponse responseWithStatus:401 body:refusal] forPath:@"/v1beta/interactions"];
	NFKScriptedSession *session = [self interactionSessionAttachedTo:nil];
	session.endpointURL = [NSURL URLWithString:@"ws://hub.test/v1beta/interactions/live"];
	session.URLSession = [NFKStubHubProtocol session];
	XCTestExpectation *closed = [self expectationWithDescription:@"closed"];
	__block NSError *reported = nil;
	session.errorHandler = ^(NSError *error) { reported = error; };
	session.closeHandler = ^(NSError *error) { [closed fulfill]; };
	[session connect];
	[self waitForExpectations:@[ closed ] timeout:10];
	XCTAssertTrue([reported.localizedDescription containsString:@"API key not valid"], @"%@", reported);
	XCTAssertNil(session.scripted);
	XCTAssertFalse(session.isConnected);
	[NFKStubHubProtocol reset];
}

- (void)testAConfigurationThatIsNotJSONFailsTheConnectionAndOpensNoSocket
{
	NFKScriptedSession *conversation = [self sessionFor:NFKRemoteProvider.openAI style:NFKRealtimeAPIStyleOpenAIConversation model:@"gpt-realtime-2.1"];
	NFKScriptedSession *interaction = [self interactionSessionAttachedTo:nil];
	for (NFKScriptedSession *session in @[ conversation, interaction ]) {
		session.extraConfiguration = @{ @"metadata": @{ @"at": NSDate.date } };
		__block NSError *reported = nil;
		__block NSOperationQueue *queue = nil;
		XCTestExpectation *closed = [self expectationWithDescription:@"closed"];
		session.errorHandler = ^(NSError *error) { reported = error; queue = NSOperationQueue.currentQueue; };
		session.closeHandler = ^(NSError *error) { [closed fulfill]; };
		[session connect];
		[self waitForExpectations:@[ closed ] timeout:5];
		XCTAssertEqual(reported.code, (NSInteger)kNFKError_InferenceMissingInput);
		XCTAssertEqualObjects(queue, NSURLSession.sharedSession.delegateQueue, @"the queue the socket's messages arrive on");
		XCTAssertNil(session.scripted);
		XCTAssertFalse(session.isConnected);
	}
}

- (void)testAnEventThatIsNotJSONReachesTheErrorHandlerAndIsNotSent
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.openAI style:NFKRealtimeAPIStyleOpenAIConversation model:@"gpt-realtime-2.1"];
	__block NSError *reported = nil;
	__block NSOperationQueue *queue = nil;
	XCTestExpectation *failed = [self expectationWithDescription:@"failed"];
	session.errorHandler = ^(NSError *error) {
		reported = error;
		queue = NSOperationQueue.currentQueue;
		[failed fulfill];
	};
	[session connect];
	NSUInteger sent = session.scripted.sentEvents.count;
	[session sendEvent:@{ @"type": @"response.create", @"temperature": @(NAN) }];
	[self waitForExpectations:@[ failed ] timeout:5];
	XCTAssertEqualObjects(queue, NSURLSession.sharedSession.delegateQueue, @"the queue the socket's messages arrive on");
	XCTAssertEqual(reported.code, (NSInteger)kNFKError_InferenceMissingInput);
	XCTAssertEqual(session.scripted.sentEvents.count, sent);
	XCTAssertTrue(session.isConnected);
}

- (void)testNullFlagsInAGeminiEventReadAsFalseAndANullErrorIsNotReported
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.googleGemini style:NFKRealtimeAPIStyleGeminiLive model:@"gemini-4-live"];
	NSMutableArray *texts = [NSMutableArray array];
	NSMutableArray<NSError *> *errors = [NSMutableArray array];
	__block NSUInteger turns = 0;
	session.textHandler = ^(NSString *text, NFKRealtimeTextKind kind) { [texts addObject:@[ text, @(kind) ]]; };
	session.turnHandler = ^{ turns += 1; };
	session.errorHandler = ^(NSError *error) { [errors addObject:error]; };
	[session connect];
	[session.scripted push:(@"{\"error\":null,\"serverContent\":{\"turnComplete\":null,\"modelTurn\":{\"parts\":[{\"text\":\"Hi\",\"thought\":null}]},"
							"\"inputTranscription\":{\"text\":\"Hey\",\"finished\":null}}}")];
	NSArray *expected = @[ @[ @"Hi", @(NFKRealtimeTextKindResponse) ], @[ @"Hey", @(NFKRealtimeTextKindInputTranscript) ] ];
	XCTAssertEqualObjects(texts, expected);
	XCTAssertEqual(turns, 0u);
	XCTAssertEqual(errors.count, 0u);
	[session.scripted push:@"{\"error\":{\"message\":\"quota\"}}"];
	XCTAssertEqualObjects(errors.firstObject.localizedDescription, @"quota");
}

- (void)testANullFinalFlagIsAnInterimTranscript
{
	NFKScriptedSession *session = [self sessionFor:NFKRemoteProvider.xAI style:NFKRealtimeAPIStyleXAITranscription model:@"m"];
	__block NFKRealtimeTextKind reported = NFKRealtimeTextKindInputTranscriptFinal;
	session.textHandler = ^(NSString *text, NFKRealtimeTextKind kind) { reported = kind; };
	[session connect];
	[session.scripted push:@"{\"type\":\"transcript.partial\",\"text\":\"hel\",\"is_final\":null}"];
	XCTAssertEqual(reported, NFKRealtimeTextKindInputTranscript);
}

@end
