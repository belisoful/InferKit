//
//  NFKRemoteSpeechBackendTests.m
//  InferKitTests
//
//  The speech request and the file the reply becomes, through a stub transport, and the provider
//  factory's derivation.
//

#import <XCTest/XCTest.h>
#import <InferKit/NFKRemoteSpeechBackend.h>
#import <InferKit/NFKRemoteProvider.h>
#import <InferKit/NFKInferenceRequest.h>
#import <InferKit/NFKInferenceResult.h>
#import <InferKit/NFKInferenceKeys.h>
#import <InferKit/NFKAudioAsset.h>
#import <InferKit/NFKErrors.h>
#import <InferKit/NFKInferenceJob.h>

@interface NFKStubSpeechBackend : NFKRemoteSpeechBackend
@property (nonatomic, strong) NSURLRequest *lastRequest;
@property (nonatomic, strong, nullable) NSData *stagedData;
@property (nonatomic, assign) NSInteger stagedStatusCode;
@property (nonatomic, strong) NSMutableArray<NSURLRequest *> *requests;
@property (nonatomic, copy, nullable) NSData * _Nullable (^stagedReply)(NSURLRequest *request);
@property (nonatomic, copy, nullable) NSArray<NSString *> *stagedLines;
@end

@implementation NFKStubSpeechBackend

- (NSData *)sendRequest:(NSURLRequest *)request response:(NSHTTPURLResponse **)outResponse error:(NSError **)outError
{
	self.lastRequest = request;
	if (self.requests == nil) {
		self.requests = [NSMutableArray array];
	}
	[self.requests addObject:request];
	if (outResponse != NULL) {
		*outResponse = [[NSHTTPURLResponse alloc] initWithURL:request.URL statusCode:self.stagedStatusCode ?: 200
												  HTTPVersion:@"HTTP/1.1" headerFields:nil];
	}
	return self.stagedReply != nil ? self.stagedReply(request) : self.stagedData;
}

- (void (^)(void))streamRequest:(NSURLRequest *)request
					lineHandler:(void (^)(NSString *))lineHandler
			  completionHandler:(void (^)(NSHTTPURLResponse *, NSData *, NSError *))completionHandler
{
	self.lastRequest = request;
	for (NSString *line in self.stagedLines) {
		lineHandler(line);
	}
	completionHandler([[NSHTTPURLResponse alloc] initWithURL:request.URL statusCode:200 HTTPVersion:@"HTTP/1.1" headerFields:nil], nil, nil);
	return ^{};
}

- (NSDictionary *)decodedRequestBody
{
	return [NSJSONSerialization JSONObjectWithData:self.lastRequest.HTTPBody options:0 error:NULL];
}

@end

@interface NFKRemoteSpeechBackendTests : XCTestCase
@property (nonatomic, strong) NFKStubSpeechBackend *backend;
@property (nonatomic, strong) NSURL *directory;
@end

@implementation NFKRemoteSpeechBackendTests

- (void)setUp
{
	[super setUp];
	self.directory = [[NSURL fileURLWithPath:NSTemporaryDirectory()] URLByAppendingPathComponent:NSUUID.UUID.UUIDString isDirectory:YES];
	self.backend = [[NFKStubSpeechBackend alloc] init];
	self.backend.endpointURL = [NSURL URLWithString:@"https://api.openai.com/v1/audio/speech"];
	self.backend.modelName = @"tts-1";
	self.backend.voice = @"alloy";
	self.backend.outputDirectoryURL = self.directory;
	self.backend.stagedData = [@"RIFF....WAVEfmt " dataUsingEncoding:NSUTF8StringEncoding];
}

- (void)tearDown
{
	[NSFileManager.defaultManager removeItemAtURL:self.directory error:NULL];
	[super tearDown];
}

- (void)testTheBackendReportsItsIdentityAndDefaults
{
	XCTAssertEqualObjects(self.backend.backendIdentifier, @"remote-speech");
	XCTAssertTrue(self.backend.isReady);
	XCTAssertEqualObjects(self.backend.responseFormat, @"wav", @"the container the on-device speech backend writes");
	XCTAssertFalse([NFKRemoteSpeechBackend backendWithEndpointURL:nil].isReady);
}

- (void)testThePromptBecomesTheInputAndTheReplyBecomesAnAudioAsset
{
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Hello there." }];
	NSError *error = nil;
	NFKInferenceResult *result = [self.backend runInferenceForRequest:request error:&error];
	XCTAssertNotNil(result, @"%@", error);

	NSDictionary *body = [self.backend decodedRequestBody];
	XCTAssertEqualObjects(body[@"input"], @"Hello there.");
	XCTAssertEqualObjects(body[@"model"], @"tts-1");
	XCTAssertEqualObjects(body[@"voice"], @"alloy");
	XCTAssertEqualObjects(body[@"response_format"], @"wav");
	XCTAssertEqualObjects(self.backend.lastRequest.HTTPMethod, @"POST");

	NFKAudioAsset *asset = [result outputForKey:NFKOutputAudio];
	XCTAssertTrue([asset isKindOfClass:NFKAudioAsset.class]);
	XCTAssertEqualObjects(asset.fileURL.pathExtension, @"wav");
	XCTAssertEqualObjects([NSData dataWithContentsOfURL:asset.fileURL], self.backend.stagedData, @"the bytes land as received");
	XCTAssertTrue([asset.fileURL.path hasPrefix:self.directory.path]);
}

- (void)testParametersFoldInAndAVoiceParameterOverridesTheProperty
{
	self.backend.responseFormat = @"mp3";
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" }
															  parameters:@{ @"voice": @"nova", @"speed": @1.2 }
														  outputModality:NFKModalityAudio];
	NFKInferenceResult *result = [self.backend runInferenceForRequest:request error:NULL];
	NSDictionary *body = [self.backend decodedRequestBody];
	XCTAssertEqualObjects(body[@"voice"], @"nova");
	XCTAssertEqualObjects(body[@"speed"], @1.2);
	XCTAssertEqualObjects([[result outputForKey:NFKOutputAudio] fileURL].pathExtension, @"mp3");
}

- (void)testAMissingVoiceOrTextIsRefusedBeforeAnyRequest
{
	self.backend.voice = nil;
	NSError *error = nil;
	XCTAssertNil([self.backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" }] error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceNotReady);
	XCTAssertNil(self.backend.lastRequest, @"nothing was sent");

	self.backend.voice = @"alloy";
	XCTAssertNil([self.backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{}] error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceMissingInput);
}

- (void)testAFailingStatusAndAnEmptyReplyAreErrors
{
	self.backend.stagedStatusCode = 400;
	self.backend.stagedData = [@"{\"error\":{\"message\":\"voice not found\"}}" dataUsingEncoding:NSUTF8StringEncoding];
	NSError *error = nil;
	XCTAssertNil([self.backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" }] error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceRefused, @"a 400 is the request's problem");
	XCTAssertTrue([error.localizedDescription containsString:@"voice not found"]);

	self.backend.stagedStatusCode = 200;
	self.backend.stagedData = [NSData data];
	XCTAssertNil([self.backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"x" }] error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceBackendFailure);
}

#pragma mark Provider styles

- (NFKStubSpeechBackend *)stubFor:(NFKRemoteProvider *)provider model:(NSString *)model voice:(nullable NSString *)voice
{
	NFKRemoteSpeechBackend *made = [NFKRemoteSpeechBackend backendForProvider:provider apiKey:@"k" modelName:model voice:voice];
	NFKStubSpeechBackend *stub = [[NFKStubSpeechBackend alloc] init];
	stub.endpointURL = made.endpointURL;
	stub.apiStyle = made.apiStyle;
	stub.maximumInputLength = made.maximumInputLength;
	stub.modelName = model;
	stub.voice = voice;
	stub.apiKey = @"k";
	stub.outputDirectoryURL = self.directory;
	return stub;
}

/*! A minimal PCM WAV holding the given sample bytes. */
- (NSData *)wavWithSamples:(NSData *)samples
{
	NSMutableData *wav = [NSMutableData data];
	uint32_t riff = (uint32_t)(36 + samples.length), fmtSize = 16, rate = 24000, byteRate = 48000, dataSize = (uint32_t)samples.length;
	uint16_t pcm = 1, channels = 1, align = 2, bits = 16;
	[wav appendBytes:"RIFF" length:4]; [wav appendBytes:&riff length:4]; [wav appendBytes:"WAVEfmt " length:8];
	[wav appendBytes:&fmtSize length:4]; [wav appendBytes:&pcm length:2]; [wav appendBytes:&channels length:2];
	[wav appendBytes:&rate length:4]; [wav appendBytes:&byteRate length:4]; [wav appendBytes:&align length:2];
	[wav appendBytes:&bits length:2]; [wav appendBytes:"data" length:4]; [wav appendBytes:&dataSize length:4];
	[wav appendData:samples];
	return wav;
}

- (void)testEachProviderGetsItsOwnPathAndTheSilentOnesNone
{
	XCTAssertEqualObjects([NFKRemoteSpeechBackend backendForProvider:NFKRemoteProvider.xAI apiKey:@"k" modelName:nil voice:@"eve"].endpointURL.absoluteString,
						  @"https://api.x.ai/v1/tts");
	XCTAssertEqual([NFKRemoteSpeechBackend backendForProvider:NFKRemoteProvider.groq apiKey:@"k" modelName:@"m" voice:@"troy"].maximumInputLength, 200);
	for (NFKRemoteProvider *provider in @[ NFKRemoteProvider.googleGemini, NFKRemoteProvider.deepSeek, NFKRemoteProvider.ollama ]) {
		XCTAssertNil([NFKRemoteSpeechBackend backendForProvider:provider apiKey:@"k" modelName:@"m" voice:@"v"], @"%@", provider.identifier);
	}
}

- (void)testXAISpeaksThroughTTSWithAnOutputFormatAndAnAutoLanguage
{
	NFKStubSpeechBackend *xai = [self stubFor:NFKRemoteProvider.xAI model:nil voice:nil];
	xai.stagedData = [self wavWithSamples:[NSData dataWithBytes:"\x01\x02" length:2]];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Hello" }
															   parameters:@{ NFKParameterSampleRate: @24000, @"speed": @1.2 }];
	NSError *error = nil;
	XCTAssertNotNil([xai runInferenceForRequest:request error:&error], @"%@", error);
	NSDictionary *body = [xai decodedRequestBody];
	XCTAssertEqualObjects(body[@"text"], @"Hello");
	XCTAssertEqualObjects(body[@"language"], @"auto");
	XCTAssertEqualObjects(body[@"output_format"], (@{ @"codec": @"wav", @"sample_rate": @24000 }));
	XCTAssertEqualObjects(body[@"speed"], @1.2);
	XCTAssertNil(body[@"voice_id"], @"xAI defaults its own voice");
}

- (void)testMistralDecodesTheBase64ReplyAndClonesFromAReferenceClip
{
	NFKStubSpeechBackend *mistral = [self stubFor:NFKRemoteProvider.mistral model:@"voxtral-mini-tts-2603" voice:nil];
	NSData *audio = [@"ID3 fake mp3" dataUsingEncoding:NSUTF8StringEncoding];
	NSString *reply = [NSString stringWithFormat:@"{\"audio_data\":\"%@\"}", [audio base64EncodedStringWithOptions:0]];
	mistral.stagedData = [reply dataUsingEncoding:NSUTF8StringEncoding];
	mistral.responseFormat = @"mp3";
	NSData *clip = [@"RIFFclip" dataUsingEncoding:NSUTF8StringEncoding];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Bonjour", NFKInputVoiceReference: clip }];
	NSError *error = nil;
	NFKInferenceResult *result = [mistral runInferenceForRequest:request error:&error];
	XCTAssertNotNil(result, @"%@", error);
	NSDictionary *body = [mistral decodedRequestBody];
	XCTAssertEqualObjects(body[@"ref_audio"], [clip base64EncodedStringWithOptions:0]);
	XCTAssertEqualObjects(body[@"input"], @"Bonjour");
	NFKAudioAsset *spoken = [result outputForKey:NFKOutputAudio];
	XCTAssertEqualObjects([NSData dataWithContentsOfURL:spoken.fileURL], audio);
}

// Groq's Orpheus voices refuse more than 200 characters: the text is spoken in pieces cut at
// sentence ends and the WAV pieces joined by their samples.
- (void)testLongTextIsSpokenInPiecesAndTheWAVPiecesJoin
{
	NFKStubSpeechBackend *groq = [self stubFor:NFKRemoteProvider.groq model:@"canopylabs/orpheus-v1-english" voice:@"troy"];
	__block uint8_t sample = 0;
	groq.stagedReply = ^NSData *(NSURLRequest *request) {
		sample++;
		return [self wavWithSamples:[NSData dataWithBytes:&sample length:1]];
	};
	NSString *sentence = [@"The" stringByPaddingToLength:120 withString:@" word" startingAtIndex:0];
	NSString *text = [NSString stringWithFormat:@"%@. %@. %@.", sentence, sentence, sentence];
	NSError *error = nil;
	NFKInferenceResult *result = [groq runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: text }] error:&error];
	XCTAssertNotNil(result, @"%@", error);
	XCTAssertEqual(groq.requests.count, 3, @"one request per sentence that fits");
	for (NSURLRequest *request in groq.requests) {
		NSDictionary *body = [NSJSONSerialization JSONObjectWithData:request.HTTPBody options:0 error:NULL];
		XCTAssertLessThanOrEqual([body[@"input"] length], 200);
	}
	NSData *joined = [NSData dataWithContentsOfURL:[[result outputForKey:NFKOutputAudio] fileURL]];
	const uint8_t expected[] = { 1, 2, 3 };
	XCTAssertEqualObjects([joined subdataWithRange:NSMakeRange(joined.length - 3, 3)], [NSData dataWithBytes:expected length:3]);
	uint32_t dataSize = 0;
	[joined getBytes:&dataSize range:NSMakeRange(40, 4)];
	XCTAssertEqual(dataSize, 3);
}

- (void)testAStreamedReplyGrowsThePartialAudioAndFinishesWithTheWhole
{
	NFKStubSpeechBackend *openAI = [self stubFor:NFKRemoteProvider.openAI model:@"gpt-4o-mini-tts" voice:@"marin"];
	openAI.streams = YES;
	openAI.responseFormat = @"pcm";
	NSString *one = [[@"ab" dataUsingEncoding:NSUTF8StringEncoding] base64EncodedStringWithOptions:0];
	NSString *two = [[@"cd" dataUsingEncoding:NSUTF8StringEncoding] base64EncodedStringWithOptions:0];
	openAI.stagedLines = @[ [NSString stringWithFormat:@"data: {\"type\":\"speech.audio.delta\",\"audio\":\"%@\"}", one],
							[NSString stringWithFormat:@"data: {\"type\":\"speech.audio.delta\",\"audio\":\"%@\"}", two],
							@"data: {\"type\":\"speech.audio.done\"}" ];
	NFKInferenceJob *job = [openAI submitInferenceJobForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Hi" }]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded, @"%@", job.error);
	XCTAssertEqualObjects([openAI decodedRequestBody][@"stream_format"], @"sse");
	NSData *audio = [NSData dataWithContentsOfURL:[[job.result outputForKey:NFKOutputAudio] fileURL]];
	XCTAssertEqualObjects(audio, [@"abcd" dataUsingEncoding:NSUTF8StringEncoding]);
}

- (void)testAnErrorEventFailsAStreamedReplyWithTheServicesMessage
{
	NSString *audio = [[@"ab" dataUsingEncoding:NSUTF8StringEncoding] base64EncodedStringWithOptions:0];
	NSString *good = [NSString stringWithFormat:@"data: {\"type\":\"speech.audio.delta\",\"audio\":\"%@\"}", audio];
	NSArray<NSString *> *failures = @[ @"data: {\"error\":{\"message\":\"the voice stopped\"}}", @"data: {\"error\":\"the voice stopped\"}",
									   @"data: {\"type\":\"error\",\"message\":\"the voice stopped\"}" ];
	for (NFKRemoteProvider *provider in @[ NFKRemoteProvider.openAI, NFKRemoteProvider.mistral, NFKRemoteProvider.modelStudio ]) {
		NSArray<NSString *> *events = failures;
		if (provider == NFKRemoteProvider.modelStudio || [provider.identifier isEqualToString:@"modelstudio"]) {
			events = [failures arrayByAddingObject:@"data: {\"code\":\"Throttling\",\"message\":\"the voice stopped\",\"request_id\":\"r\"}"];
		}
		for (NSString *failure in events) {
			NFKStubSpeechBackend *stub = [self stubFor:provider model:@"m" voice:@"v"];
			stub.streams = YES;
			stub.stagedLines = @[ good, @"", failure, @"", good ];
			NFKInferenceJob *job = [stub submitInferenceJobForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Hi" }]];
			XCTAssertEqual(job.status, NFKInferenceJobStatusFailed, @"%@ %@", provider.identifier, failure);
			XCTAssertEqualObjects(job.error.localizedDescription, @"the voice stopped", @"%@ %@", provider.identifier, failure);
		}
	}
}

- (void)testAParameterJSONCannotCarryIsMissingInputOnEveryStyle
{
	NSDictionary *parameters = @{ @"speed": @(NAN), @"when": [NSDate date] };
	for (NFKRemoteProvider *provider in @[ NFKRemoteProvider.openAI, NFKRemoteProvider.mistral, NFKRemoteProvider.xAI,
										   NFKRemoteProvider.modelStudio, NFKRemoteProvider.elevenLabs ]) {
		NFKStubSpeechBackend *stub = [self stubFor:provider model:@"m" voice:@"v"];
		NSError *error = nil;
		XCTAssertNil([stub runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Hi" } parameters:parameters] error:&error]);
		XCTAssertEqual(error.code, kNFKError_InferenceMissingInput, @"%@: %@", provider.identifier, error);
		XCTAssertNil(stub.lastRequest, @"nothing was sent");
	}
	self.backend.streams = YES;
	NFKInferenceJob *job = [self.backend submitInferenceJobForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Hi" }
																								  parameters:parameters]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusFailed);
	XCTAssertEqual(job.error.code, kNFKError_InferenceMissingInput);
}

- (void)testAnUnreadableReferenceClipIsMissingInputBesideAVoice
{
	NFKAudioAsset *absent = [NFKAudioAsset audioAssetWithFileURL:[self.directory URLByAppendingPathComponent:@"absent.wav"]];
	for (id clip in @[ @"not a clip", absent ]) {
		NSError *error = nil;
		NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Hi", NFKInputVoiceReference: clip }];
		XCTAssertNil([self.backend runInferenceForRequest:request error:&error]);
		XCTAssertEqual(error.code, kNFKError_InferenceMissingInput);
		XCTAssertTrue([error.localizedDescription containsString:@"NFKInputVoiceReference"], @"%@", error);
	}
	XCTAssertNil(self.backend.lastRequest, @"nothing was sent");
}

- (void)testVoicesAreListedWhereTheServiceListsThem
{
	NFKStubSpeechBackend *xai = [self stubFor:NFKRemoteProvider.xAI model:nil voice:nil];
	xai.stagedData = [@"{\"voices\":[{\"voice_id\":\"eve\",\"name\":\"Eve\",\"language\":\"en\"}]}" dataUsingEncoding:NSUTF8StringEncoding];
	NSError *error = nil;
	NSArray<NFKRemoteVoice *> *voices = [xai availableVoicesWithError:&error];
	XCTAssertEqualObjects(xai.lastRequest.URL.absoluteString, @"https://api.x.ai/v1/tts/voices");
	XCTAssertEqualObjects(voices.firstObject.identifier, @"eve");
	XCTAssertEqualObjects(voices.firstObject.languages, @[ @"en" ]);

	NFKStubSpeechBackend *together = [self stubFor:NFKRemoteProvider.together model:@"cartesia/sonic" voice:@"v"];
	together.stagedData = [@"{\"data\":[{\"id\":\"v1\"}]}" dataUsingEncoding:NSUTF8StringEncoding];
	XCTAssertEqual([together availableVoicesWithError:NULL].count, 1);
	XCTAssertEqualObjects(together.lastRequest.URL.absoluteString, @"https://api.together.xyz/v1/voices?model=cartesia/sonic");

	XCTAssertNil(xai.documentedVoices);
	XCTAssertNil(together.documentedVoices);
}

- (NSArray<NSString *> *)voicesOf:(NFKRemoteProvider *)provider model:(NSString *)model
{
	NFKStubSpeechBackend *backend = [self stubFor:provider model:model voice:nil];
	NSError *error = nil;
	NSArray<NFKRemoteVoice *> *voices = [backend availableVoicesWithError:&error];
	XCTAssertNotNil(voices, @"%@: %@", model, error);
	XCTAssertNil(backend.lastRequest, @"%@: a documented set sends no request", model);
	NSArray<NSString *> *identifiers = [voices valueForKey:@"identifier"];
	XCTAssertEqual([NSSet setWithArray:identifiers].count, identifiers.count, @"%@: no voice twice", model);
	return identifiers;
}

- (void)testServicesWithoutAVoiceListAnswerTheirDocumentedVoices
{
	NSArray<NSString *> *mini = [self voicesOf:NFKRemoteProvider.openAI model:@"gpt-4o-mini-tts"];
	NSArray<NSString *> *tts1 = [self voicesOf:NFKRemoteProvider.openAI model:@"tts-1"];
	XCTAssertEqual(mini.count, 13);
	XCTAssertEqual(tts1.count, 9);
	XCTAssertTrue([mini containsObject:@"marin"]);
	XCTAssertFalse([tts1 containsObject:@"marin"], @"the tts-1 models speak the smaller set");
	XCTAssertEqualObjects([self voicesOf:NFKRemoteProvider.openAI model:@"tts-1-hd"], tts1);
	XCTAssertEqualObjects([self voicesOf:NFKRemoteProvider.openAI model:@"gpt-4o-mini-tts-2025-12-15"], mini);

	XCTAssertEqualObjects([self voicesOf:NFKRemoteProvider.groq model:@"canopylabs/orpheus-v1-english"],
						  (@[ @"autumn", @"diana", @"hannah", @"austin", @"daniel", @"troy" ]));
	XCTAssertEqualObjects([self voicesOf:NFKRemoteProvider.groq model:@"canopylabs/orpheus-arabic-saudi"],
						  (@[ @"abdullah", @"fahad", @"sultan", @"lulwa", @"noura", @"aisha" ]));

	XCTAssertEqual([self voicesOf:NFKRemoteProvider.modelStudio model:@"qwen-audio-3.1-tts-plus"].count, 4);
	XCTAssertEqual([self voicesOf:NFKRemoteProvider.modelStudio model:@"qwen-audio-3.0-tts-plus"].count, 2);
	XCTAssertEqual([self voicesOf:NFKRemoteProvider.modelStudio model:@"qwen-audio-3.0-tts-flash"].count, 12);
}

- (void)testModelStudioOffersTheBeijingVoicesInBeijingAlone
{
	NSString *model = @"qwen-audio-3.1-tts-flash";
	NSArray<NSString *> *singapore = [self voicesOf:NFKRemoteProvider.modelStudio model:model];
	XCTAssertEqual(singapore.count, 84);
	XCTAssertFalse([singapore containsObject:@"longxiaoxia_v3.1"]);
	for (NSString *host in @[ @"dashscope.aliyuncs.com", @"ws1.cn-beijing.maas.aliyuncs.com" ]) {
		NSURL *base = [NSURL URLWithString:[NSString stringWithFormat:@"https://%@/compatible-mode/v1", host]];
		NSArray<NSString *> *beijing = [self voicesOf:[NFKRemoteProvider.modelStudio providerWithBaseURL:base] model:model];
		XCTAssertEqual(beijing.count, 153);
		XCTAssertTrue([beijing containsObject:@"longxiaoxia_v3.1"]);
	}
}

- (void)testADocumentedVoiceCarriesWhatTheServiceStates
{
	NFKStubSpeechBackend *flash = [self stubFor:NFKRemoteProvider.modelStudio model:@"qwen-audio-3.1-tts-flash" voice:nil];
	NSUInteger index = [flash.documentedVoices indexOfObjectPassingTest:^BOOL(NFKRemoteVoice *voice, NSUInteger i, BOOL *stop) {
		return [voice.identifier isEqualToString:@"qwen-audio-3.1-tts-flash-zora_bg"];
	}];
	XCTAssertNotEqual(index, (NSUInteger)NSNotFound);
	NFKRemoteVoice *zora = flash.documentedVoices[index];
	XCTAssertEqualObjects(zora.name, @"Zora");
	XCTAssertEqualObjects(zora.languages, @[ @"Bulgarian" ]);
	XCTAssertEqualObjects(zora.raw[@"gender"], @"male");

	NFKRemoteVoice *alloy = [self stubFor:NFKRemoteProvider.openAI model:@"tts-1" voice:nil].documentedVoices.firstObject;
	XCTAssertEqualObjects(alloy.identifier, @"alloy");
	XCTAssertEqualObjects(alloy.languages, @[]);
	XCTAssertNil(alloy.raw[@"gender"]);
}

- (void)testAModelWithoutADocumentedSetIsRefused
{
	NFKRemoteProvider *elsewhere = [NFKRemoteProvider.openAI providerWithBaseURL:[NSURL URLWithString:@"https://notopenai.com/v1"]];
	NSArray<NFKStubSpeechBackend *> *unknown = @[ [self stubFor:NFKRemoteProvider.openAI model:@"unreleased-tts" voice:nil],
												  [self stubFor:NFKRemoteProvider.openAI model:nil voice:nil],
												  [self stubFor:elsewhere model:@"tts-1" voice:nil],
												  [self stubFor:NFKRemoteProvider.openRouter model:@"openai/gpt-4o-mini-tts" voice:nil] ];
	for (NFKStubSpeechBackend *backend in unknown) {
		NSError *error = nil;
		XCTAssertNil([backend availableVoicesWithError:&error]);
		XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceUnsupported);
		XCTAssertNil(backend.lastRequest);
	}
}

- (void)testModelStudioSpeaksThroughItsNativeRouteOnThePresetsHost
{
	NFKRemoteSpeechBackend *singapore = [NFKRemoteSpeechBackend backendForProvider:NFKRemoteProvider.modelStudio apiKey:@"k"
																		 modelName:@"qwen-audio-3.1-tts-plus" voice:@"longanhuan_v3.1"];
	XCTAssertEqual(singapore.apiStyle, NFKRemoteSpeechAPIStyleModelStudio);
	XCTAssertEqualObjects(singapore.endpointURL.absoluteString,
						  @"https://dashscope-intl.aliyuncs.com/api/v1/services/audio/tts/SpeechSynthesizer");
	NFKRemoteProvider *workspace = [NFKRemoteProvider.modelStudio providerWithBaseURL:
									[NSURL URLWithString:@"https://ws1.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"]];
	XCTAssertEqualObjects([NFKRemoteSpeechBackend backendForProvider:workspace apiKey:@"k" modelName:nil voice:@"v"].endpointURL.absoluteString,
						  @"https://ws1.ap-southeast-1.maas.aliyuncs.com/api/v1/services/audio/tts/SpeechSynthesizer");
}

- (void)testModelStudioSendsAnInputObjectAndFetchesTheSignedURLWithoutTheKey
{
	NFKStubSpeechBackend *studio = [self stubFor:NFKRemoteProvider.modelStudio model:@"qwen-audio-3.1-tts-plus" voice:@"longanhuan_v3.1"];
	NSData *wav = [self wavWithSamples:[NSData dataWithBytes:"\x01\x02" length:2]];
	NSString *signed_ = @"https://dashscope-result-sgp.oss-ap-southeast-1.aliyuncs.com/audio.wav?Expires=1";
	studio.stagedReply = ^NSData *(NSURLRequest *request) {
		if ([request.HTTPMethod isEqualToString:@"POST"]) {
			NSString *reply = [NSString stringWithFormat:@"{\"output\":{\"audio\":{\"data\":\"\",\"url\":\"%@\"},\"finish_reason\":\"stop\"}}", signed_];
			return [reply dataUsingEncoding:NSUTF8StringEncoding];
		}
		return wav;
	};
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Hello" }
															   parameters:@{ NFKParameterSampleRate: @24000, NFKParameterSourceLanguage: @"en",
																			 @"instructions": @"Speak warmly.", @"speed": @1.2, @"seed": @7 }];
	NSError *error = nil;
	NFKInferenceResult *result = [studio runInferenceForRequest:request error:&error];
	XCTAssertNotNil(result, @"%@", error);
	XCTAssertEqual(studio.requests.count, 2, @"the call, then the fetch of the audio");

	NSDictionary *body = [NSJSONSerialization JSONObjectWithData:studio.requests.firstObject.HTTPBody options:0 error:NULL];
	NSDictionary *expected = @{ @"text": @"Hello", @"voice": @"longanhuan_v3.1", @"format": @"wav", @"sample_rate": @24000,
								@"language_hints": @[ @"en" ], @"instruction": @"Speak warmly.", @"rate": @1.2, @"seed": @7 };
	XCTAssertEqualObjects(body[@"input"], expected);
	XCTAssertEqualObjects(body[@"model"], @"qwen-audio-3.1-tts-plus");
	XCTAssertEqual(body.count, 2, @"every option travels inside input");
	XCTAssertEqualObjects([studio.requests.firstObject valueForHTTPHeaderField:@"Authorization"], @"Bearer k");

	NSURLRequest *fetch = studio.requests.lastObject;
	XCTAssertEqualObjects(fetch.URL.absoluteString, signed_);
	XCTAssertEqualObjects(fetch.HTTPMethod, @"GET");
	XCTAssertNil([fetch valueForHTTPHeaderField:@"Authorization"], @"the key stays with the service's host");
	XCTAssertEqualObjects([NSData dataWithContentsOfURL:[[result outputForKey:NFKOutputAudio] fileURL]], wav);
}

- (void)testModelStudioReadsInlineAudioAndRefusesAReplyWithoutAudio
{
	NFKStubSpeechBackend *studio = [self stubFor:NFKRemoteProvider.modelStudio model:@"qwen-audio-3.1-tts-flash" voice:@"v"];
	NSData *audio = [@"RIFFinline" dataUsingEncoding:NSUTF8StringEncoding];
	NSString *reply = [NSString stringWithFormat:@"{\"output\":{\"audio\":{\"data\":\"%@\"}}}", [audio base64EncodedStringWithOptions:0]];
	studio.stagedData = [reply dataUsingEncoding:NSUTF8StringEncoding];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Hi" }];
	NSError *error = nil;
	NFKInferenceResult *result = [studio runInferenceForRequest:request error:&error];
	XCTAssertNotNil(result, @"%@", error);
	XCTAssertEqual(studio.requests.count, 1);
	XCTAssertEqualObjects([NSData dataWithContentsOfURL:[[result outputForKey:NFKOutputAudio] fileURL]], audio);

	studio.stagedData = [@"{\"output\":{\"audio\":{\"data\":\"\"}}}" dataUsingEncoding:NSUTF8StringEncoding];
	XCTAssertNil([studio runInferenceForRequest:request error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceBackendFailure);

	for (NSString *encoded in @[ @"abc", @"***" ]) {
		reply = [NSString stringWithFormat:@"{\"output\":{\"audio\":{\"data\":\"%@\"}}}", encoded];
		studio.stagedData = [reply dataUsingEncoding:NSUTF8StringEncoding];
		error = nil;
		XCTAssertNil([studio runInferenceForRequest:request error:&error]);
		XCTAssertEqualObjects(error.localizedDescription, @"the audio is not base64");
	}
}

// Model Studio's frames may spread one event over several data lines; they join before parsing.
- (void)testAModelStudioStreamJoinsAnEventsDataLines
{
	NFKStubSpeechBackend *studio = [self stubFor:NFKRemoteProvider.modelStudio model:@"qwen-audio-3.1-tts-plus" voice:@"v"];
	studio.streams = YES;
	studio.responseFormat = @"pcm";
	NSString *one = [[@"ab" dataUsingEncoding:NSUTF8StringEncoding] base64EncodedStringWithOptions:0];
	NSString *two = [[@"cd" dataUsingEncoding:NSUTF8StringEncoding] base64EncodedStringWithOptions:0];
	studio.stagedLines = @[ @"id:1", @"event:result",
							[NSString stringWithFormat:@"data:{\"output\":{\"type\":\"sentence-synthesis\",\"audio\":{\"data\":\"%@\"}},", one],
							@"data:\"request_id\":\"r\"}", @"",
							[NSString stringWithFormat:@"data:{\"output\":{\"audio\":{\"data\":\"%@\"}}}", two], @"",
							@"data:{\"output\":{\"type\":\"sentence-end\",\"audio\":{\"data\":\"\",\"url\":\"https://x.test/a\"},\"finish_reason\":\"stop\"}}" ];
	NFKInferenceJob *job = [studio submitInferenceJobForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Hi" }]];
	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded, @"%@", job.error);
	XCTAssertEqualObjects([studio.lastRequest valueForHTTPHeaderField:@"X-DashScope-SSE"], @"enable");
	XCTAssertEqualObjects([NSData dataWithContentsOfURL:[[job.result outputForKey:NFKOutputAudio] fileURL]],
						  [@"abcd" dataUsingEncoding:NSUTF8StringEncoding]);
}

- (void)testTheFactoryDerivesTheSpeechURLAndDeclinesAnthropic
{
	NFKRemoteSpeechBackend *groq = [NFKRemoteSpeechBackend backendForProvider:NFKRemoteProvider.groq
																	   apiKey:@"k" modelName:@"playai-tts" voice:@"Fritz-PlayAI"];
	XCTAssertEqualObjects(groq.endpointURL.absoluteString, @"https://api.groq.com/openai/v1/audio/speech");
	XCTAssertEqualObjects(groq.voice, @"Fritz-PlayAI");
	XCTAssertNil([NFKRemoteSpeechBackend backendForProvider:NFKRemoteProvider.anthropic apiKey:@"k" modelName:@"m" voice:@"v"]);
}

#pragma mark ElevenLabs

- (void)testElevenLabsSpeaksInTheVoiceOnItsPathWithAnOutputFormatQuery
{
	NFKRemoteSpeechBackend *made = [NFKRemoteSpeechBackend backendForProvider:NFKRemoteProvider.elevenLabs apiKey:@"k" modelName:@"eleven_v4" voice:nil];
	XCTAssertEqual(made.apiStyle, NFKRemoteSpeechAPIStyleElevenLabs);
	XCTAssertEqualObjects(made.endpointURL.absoluteString, @"https://api.elevenlabs.io/v1/text-to-speech");
	XCTAssertTrue([[NFKRemoteProvider backendForProvider:NFKRemoteProvider.elevenLabs apiKey:@"k" modelName:@"eleven_v4"]
				   isKindOfClass:NFKRemoteSpeechBackend.class]);

	NFKStubSpeechBackend *eleven = [self stubFor:NFKRemoteProvider.elevenLabs model:@"eleven_v4" voice:@"voice1"];
	eleven.stagedData = [self wavWithSamples:[NSData dataWithBytes:"\x01\x02" length:2]];
	NSDictionary *settings = @{ @"stability": @0.5 };
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Hello" }
															   parameters:@{ NFKParameterSourceLanguage: @"en", NFKParameterSampleRate: @16000,
																			 @"voice_settings": settings }];
	NSError *error = nil;
	NFKInferenceResult *result = [eleven runInferenceForRequest:request error:&error];
	XCTAssertNotNil(result, @"%@", error);
	XCTAssertEqualObjects(eleven.lastRequest.URL.absoluteString,
						  @"https://api.elevenlabs.io/v1/text-to-speech/voice1?output_format=wav_16000");
	XCTAssertEqualObjects([eleven.lastRequest valueForHTTPHeaderField:@"xi-api-key"], @"k");
	XCTAssertNil([eleven.lastRequest valueForHTTPHeaderField:@"Authorization"]);
	NSDictionary *body = [eleven decodedRequestBody];
	XCTAssertEqualObjects(body[@"text"], @"Hello");
	XCTAssertEqualObjects(body[@"model_id"], @"eleven_v4");
	XCTAssertEqualObjects(body[@"language_code"], @"en");
	XCTAssertEqualObjects(body[@"voice_settings"], settings);
	XCTAssertNil(body[@"voice"]);
	XCTAssertEqualObjects([[result outputForKey:NFKOutputAudio] fileURL].pathExtension, @"wav");

	NFKStubSpeechBackend *silent = [self stubFor:NFKRemoteProvider.elevenLabs model:@"eleven_v4" voice:nil];
	XCTAssertNil([silent runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Hello" }] error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceNotReady);
	XCTAssertNil(silent.lastRequest, @"refused before any request");
}

- (void)testElevenLabsPicksTheRouteFromTheRequest
{
	NSData *mp3 = [NSData dataWithBytes:"ID3\x04\x00" length:5];
	NSArray *inputs = @[ @{ @"text": @"Hi", @"voice_id": @"a" }, @{ @"text": @"Hello", @"voice_id": @"b" } ];
	NFKStubSpeechBackend *dialogue = [self stubFor:NFKRemoteProvider.elevenLabs model:@"eleven_v3" voice:nil];
	dialogue.responseFormat = @"mp3";
	dialogue.stagedData = mp3;
	NSError *error = nil;
	NFKInferenceResult *spoken = [dialogue runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{} parameters:@{ @"inputs": inputs }]
															error:&error];
	XCTAssertNotNil(spoken, @"%@", error);
	XCTAssertEqualObjects(dialogue.lastRequest.URL.absoluteString, @"https://api.elevenlabs.io/v1/text-to-dialogue?output_format=mp3_44100_128");
	XCTAssertEqualObjects([dialogue decodedRequestBody][@"inputs"], inputs);
	XCTAssertEqualObjects([[spoken outputForKey:NFKOutputAudio] fileURL].pathExtension, @"mp3");

	NFKStubSpeechBackend *sound = [self stubFor:NFKRemoteProvider.elevenLabs model:@"eleven_text_to_sound_v3" voice:nil];
	sound.stagedData = mp3;
	NFKInferenceRequest *effect = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Rain on a tin roof" }
															  parameters:@{ NFKParameterDurationSeconds: @4, @"loop": @YES }];
	XCTAssertNotNil([sound runInferenceForRequest:effect error:&error], @"%@", error);
	XCTAssertEqualObjects(sound.lastRequest.URL.path, @"/v1/sound-generation");
	XCTAssertEqualObjects([sound decodedRequestBody][@"text"], @"Rain on a tin roof");
	XCTAssertEqualObjects([sound decodedRequestBody][@"duration_seconds"], @4);
	XCTAssertEqualObjects([sound decodedRequestBody][@"loop"], @YES);

	NFKStubSpeechBackend *music = [self stubFor:NFKRemoteProvider.elevenLabs model:@"music_v2" voice:nil];
	music.stagedData = mp3;
	XCTAssertNotNil([music runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Lo-fi piano" }
																			  parameters:@{ NFKParameterDurationSeconds: @30 }]
											error:&error], @"%@", error);
	XCTAssertEqualObjects(music.lastRequest.URL.path, @"/v1/music");
	XCTAssertEqualObjects([music decodedRequestBody][@"prompt"], @"Lo-fi piano");
	XCTAssertEqualObjects([music decodedRequestBody][@"music_length_ms"], @30000);
	XCTAssertEqualObjects([music decodedRequestBody][@"model_id"], @"music_v2");

	NSData *clip = [self wavWithSamples:[NSData dataWithBytes:"\x03\x04" length:2]];
	NFKStubSpeechBackend *changer = [self stubFor:NFKRemoteProvider.elevenLabs model:@"eleven_voice_changer_v2" voice:@"voice1"];
	changer.stagedData = clip;
	XCTAssertNotNil([changer runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: clip }
																				parameters:@{ @"voice_settings": @{ @"stability": @0.5 } }]
											  error:&error], @"%@", error);
	XCTAssertEqualObjects(changer.lastRequest.URL.path, @"/v1/voice-changer/voice1");
	XCTAssertTrue([[changer.lastRequest valueForHTTPHeaderField:@"Content-Type"] hasPrefix:@"multipart/form-data; boundary="]);
	NSString *form = [[NSString alloc] initWithData:changer.lastRequest.HTTPBody encoding:NSISOLatin1StringEncoding];
	XCTAssertTrue([form containsString:@"name=\"model_id\"\r\n\r\neleven_voice_changer_v2\r\n"]);
	XCTAssertTrue([form containsString:@"name=\"voice_settings\"\r\n\r\n{\"stability\":0.5}\r\n"]);
	XCTAssertTrue([form containsString:@"name=\"audio\"; filename=\"audio.wav\""]);

	NFKStubSpeechBackend *isolation = [self stubFor:NFKRemoteProvider.elevenLabs model:nil voice:nil];
	isolation.stagedData = clip;
	XCTAssertNotNil([isolation runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: clip }] error:&error], @"%@", error);
	XCTAssertEqualObjects(isolation.lastRequest.URL.absoluteString, @"https://api.elevenlabs.io/v1/audio-isolation");
}

- (void)testElevenLabsListsEveryPageOfVoices
{
	NFKStubSpeechBackend *eleven = [self stubFor:NFKRemoteProvider.elevenLabs model:nil voice:nil];
	eleven.stagedReply = ^NSData *(NSURLRequest *request) {
		NSString *page = [request.URL.query containsString:@"next_page_token=t2"]
			? @"{\"voices\":[{\"voice_id\":\"b\",\"name\":\"B\",\"labels\":{\"language\":\"de\"}}],\"has_more\":false}"
			: @"{\"voices\":[{\"voice_id\":\"a\",\"name\":\"A\",\"verified_languages\":[{\"language\":\"en\"},{\"language\":\"fr\"}]}],"
			  @"\"has_more\":true,\"next_page_token\":\"t2\"}";
		return [page dataUsingEncoding:NSUTF8StringEncoding];
	};
	NSError *error = nil;
	NSArray<NFKRemoteVoice *> *voices = [eleven availableVoicesWithError:&error];
	XCTAssertEqual(voices.count, 2u, @"%@", error);
	XCTAssertEqualObjects(eleven.requests.firstObject.URL.absoluteString, @"https://api.elevenlabs.io/v2/voices?page_size=100");
	XCTAssertEqualObjects(eleven.requests.lastObject.URL.absoluteString, @"https://api.elevenlabs.io/v2/voices?page_size=100&next_page_token=t2");
	XCTAssertEqualObjects([eleven.requests.lastObject valueForHTTPHeaderField:@"xi-api-key"], @"k");
	XCTAssertEqualObjects(voices.firstObject.languages, (@[ @"en", @"fr" ]));
	XCTAssertEqualObjects(voices.lastObject.languages, @[ @"de" ]);
}

- (void)testAVoiceListingEndsAtANullHasMoreOrARepeatedPage
{
	NSError *error = nil;
	NFKStubSpeechBackend *ended = [self stubFor:NFKRemoteProvider.elevenLabs model:nil voice:nil];
	ended.stagedData = [@"{\"voices\":[{\"voice_id\":\"a\"}],\"has_more\":null,\"next_page_token\":\"t\"}" dataUsingEncoding:NSUTF8StringEncoding];
	XCTAssertEqual([ended availableVoicesWithError:&error].count, 1u, @"%@", error);

	NFKStubSpeechBackend *repeating = [self stubFor:NFKRemoteProvider.elevenLabs model:nil voice:nil];
	__block NSUInteger remaining = 4;
	repeating.stagedReply = ^NSData *(NSURLRequest *request) {
		NSString *more = remaining > 0 ? @"true" : @"false";
		remaining -= remaining > 0 ? 1 : 0;
		return [[NSString stringWithFormat:@"{\"voices\":[{\"voice_id\":\"a\"}],\"has_more\":%@,\"next_page_token\":\"t\"}", more]
				dataUsingEncoding:NSUTF8StringEncoding];
	};
	XCTAssertEqual([repeating availableVoicesWithError:&error].count, 2u, @"%@", error);
	XCTAssertEqual(repeating.requests.count, 2u);
}

@end
