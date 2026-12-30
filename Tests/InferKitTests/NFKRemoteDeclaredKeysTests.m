//
//  NFKRemoteDeclaredKeysTests.m
//  InferKitTests
//
//  The keys a hosted backend declares are the keys its request builder reads. Each probe sets one key
//  and compares the request with the one sent without it: a declared key changes the request, and an
//  undeclared key leaves it as it was or is refused before anything is sent.
//

#import <XCTest/XCTest.h>
#import <CoreGraphics/CoreGraphics.h>
#import <objc/runtime.h>
#import <InferKit/InferKit.h>
#import "NFKTestClip.h"

/*! One backend, the request its probes start from, and the keys to probe. */
@interface NFKDeclaredKeysCase : NSObject
@property (nonatomic, copy) NSString *name;
@property (nonatomic, strong) id<NFKInferenceBackend> backend;
@property (nonatomic, copy) NSDictionary<NSString *, id> *inputs;
@property (nonatomic, copy) NSArray<NSString *> *inputKeys;
@property (nonatomic, copy) NSArray<NSString *> *parameterKeys;
/*! Inputs and parameters a key is read beside, by the key; NSNull removes an input. */
@property (nonatomic, copy) NSDictionary<NSString *, NSDictionary<NSString *, id> *> *contexts;
@end

@implementation NFKDeclaredKeysCase
@end

@interface NFKRemoteDeclaredKeysTests : XCTestCase
/*! The first request a run sent; a job service sends from its own queue. */
@property (atomic, strong, nullable) NSURLRequest *sent;
@property (nonatomic, assign) IMP transport;
@property (nonatomic, assign) IMP jobTransport;
@property (nonatomic, copy) NSDictionary<NSString *, id> *values;
@end

@implementation NFKRemoteDeclaredKeysTests

- (void)setUp
{
	[super setUp];
	// The single-call backends send through one method and the job services through another, so the
	// probes reach no network and need no stub subclasses.
	__weak typeof(self) weakSelf = self;
	NSData * (^capture)(id, NSURLRequest *, NSURLSession *, NSHTTPURLResponse **, NSError **) =
		^NSData *(id transport, NSURLRequest *request, NSURLSession *session, NSHTTPURLResponse **outResponse, NSError **outError) {
		weakSelf.sent = weakSelf.sent ?: request;
		if (outResponse != NULL) {
			*outResponse = [[NSHTTPURLResponse alloc] initWithURL:request.URL statusCode:400 HTTPVersion:@"HTTP/1.1" headerFields:nil];
		}
		return [@"{}" dataUsingEncoding:NSUTF8StringEncoding];
	};
	self.transport = method_setImplementation(self.transportMethod, imp_implementationWithBlock(capture));

	NSDictionary * (^captureJob)(id, NSURLRequest *, NSError **) = ^NSDictionary *(id backend, NSURLRequest *request, NSError **outError) {
		weakSelf.sent = weakSelf.sent ?: request;
		return nil;
	};
	self.jobTransport = method_setImplementation(self.jobTransportMethod, imp_implementationWithBlock(captureJob));

	id image = [self image];
	self.values = @{ NFKInputPrompt: @"Another prompt", NFKInputNegativePrompt: @"blur", NFKInputSuffix: @"the end",
					 NFKInputMessages: @[ @{ @"role": @"user", @"content": @"A message" } ],
					 NFKInputImage: image, NFKInputImages: @[ image ], NFKInputMask: image, NFKInputLastFrame: image,
					 NFKInputVideo: [NFKVideoAsset videoAssetWithFileURL:[NSURL URLWithString:@"https://example.com/clip.mp4"]],
					 NFKInputAudio: [self bytes:@"other audio"], NFKInputAudios: @[ [self bytes:@"third audio"] ],
					 NFKInputVoiceReference: [self bytes:@"voice"],
					 NFKInputDocument: [self bytes:@"document"], NFKInputDocuments: @[ [self bytes:@"document"] ],
					 NFKParameterVoice: @"other-voice", NFKParameterSourceLanguage: @"fr", NFKParameterSampleRate: @16000,
					 NFKParameterDurationSeconds: @6, NFKParameterSpeakerDiarization: @YES, NFKParameterWordTimestamps: @YES,
					 NFKParameterVocabulary: @[ @"InferKit" ], NFKParameterTemperature: @0.5, NFKParameterWidth: @1280,
					 NFKParameterHeight: @720, NFKParameterSampleCount: @2, NFKParameterOutputFormat: @"webp",
					 NFKParameterAspectRatio: @"3:2", NFKParameterResolution: @"480p", NFKParameterSeed: @7, NFKParameterSteps: @20,
					 NFKParameterGuidanceScale: @3.5, NFKParameterFramesPerSecond: @24, NFKParameterGenerateAudio: @YES,
					 NFKParameterVideoOperation: NFKVideoOperationExtend, NFKParameterSourceVideoIdentifier: @"video-1",
					 NFKParameterJSONSchema: @{ @"type": @"object" }, NFKParameterEmbeddingDimensions: @256,
					 NFKParameterMaxTokens: @32, NFKParameterTopP: @0.9, NFKParameterTopK: @20, NFKParameterStopSequences: @[ @"END" ] };
}

- (void)tearDown
{
	method_setImplementation(self.transportMethod, self.transport);
	method_setImplementation(self.jobTransportMethod, self.jobTransport);
	[super tearDown];
}

- (Method)transportMethod
{
	return class_getClassMethod(NFKRemoteTransport.class, @selector(sendRequest:session:response:error:));
}

- (Method)jobTransportMethod
{
	return class_getInstanceMethod(NFKAsyncGenerationBackend.class, @selector(sendJSONRequest:error:));
}

- (NSData *)bytes:(NSString *)text
{
	return [text dataUsingEncoding:NSUTF8StringEncoding];
}

- (id)image
{
	CGColorSpaceRef space = CGColorSpaceCreateDeviceRGB();
	CGContextRef context = CGBitmapContextCreate(NULL, 2, 2, 8, 8, space, (CGBitmapInfo)kCGImageAlphaPremultipliedLast);
	id image = CFBridgingRelease(CGBitmapContextCreateImage(context));
	CGContextRelease(context);
	CGColorSpaceRelease(space);
	return image;
}

- (NFKRemoteProvider *)provider:(NSString *)identifier
{
	NFKRemoteProvider *provider = [NFKRemoteProvider providerWithIdentifier:identifier];
	XCTAssertNotNil(provider, @"%@", identifier);
	return provider;
}

#pragma mark Probing

/*! The request as values that compare: its URL, and its JSON body or its multipart parts in order. */
- (nullable NSArray *)sentForInputs:(NSDictionary *)inputs parameters:(NSDictionary *)parameters backend:(id<NFKInferenceBackend>)backend
{
	self.sent = nil;
	[backend runInferenceForRequest:[NFKInferenceRequest requestWithInputs:inputs parameters:parameters] error:NULL];
	if (self.sent == nil) {
		return nil;
	}
	id body = [NSJSONSerialization JSONObjectWithData:self.sent.HTTPBody options:0 error:NULL];
	if (body == nil) {
		NSString *text = [[NSString alloc] initWithData:self.sent.HTTPBody encoding:NSISOLatin1StringEncoding];
		NSString *boundary = [[self.sent valueForHTTPHeaderField:@"Content-Type"] componentsSeparatedByString:@"boundary="].lastObject;
		body = [[text componentsSeparatedByString:boundary] sortedArrayUsingSelector:@selector(compare:)];
	}
	return @[ self.sent.URL.absoluteString, body ];
}

- (BOOL)backendReadsKey:(NSString *)key isInput:(BOOL)isInput inCase:(NFKDeclaredKeysCase *)probe
{
	NSMutableDictionary *inputs = [probe.inputs mutableCopy];
	NSMutableDictionary *parameters = [NSMutableDictionary dictionary];
	NSDictionary<NSString *, id> *context = probe.contexts[key];
	for (NSString *name in context) {
		if (context[name] == NSNull.null) {
			[inputs removeObjectForKey:name];
		} else if ([probe.inputKeys containsObject:name]) {
			inputs[name] = context[name];
		} else {
			parameters[name] = context[name];
		}
	}
	NSArray *without = [self sentForInputs:inputs parameters:parameters backend:probe.backend];
	(isInput ? inputs : parameters)[key] = self.values[key];
	NSArray *with = [self sentForInputs:inputs parameters:parameters backend:probe.backend];
	return with != nil && ![with isEqual:without];
}

- (void)assertDeclaredKeysAreTheKeysReadInCase:(NFKDeclaredKeysCase *)probe
{
	NSSet *inputKeys = probe.backend.supportedInputKeys;
	NSSet *parameterKeys = probe.backend.supportedParameterKeys;
	XCTAssertTrue([inputKeys isSubsetOfSet:[NSSet setWithArray:probe.inputKeys]], @"%@ declares an input no probe covers", probe.name);
	XCTAssertTrue([parameterKeys isSubsetOfSet:[NSSet setWithArray:probe.parameterKeys]], @"%@ declares a parameter no probe covers", probe.name);
	for (NSString *key in probe.inputKeys) {
		XCTAssertEqual([self backendReadsKey:key isInput:YES inCase:probe], [inputKeys containsObject:key], @"%@: %@", probe.name, key);
	}
	for (NSString *key in probe.parameterKeys) {
		XCTAssertEqual([self backendReadsKey:key isInput:NO inCase:probe], [parameterKeys containsObject:key], @"%@: %@", probe.name, key);
	}
}

- (NFKDeclaredKeysCase *)caseNamed:(NSString *)name backend:(id<NFKInferenceBackend>)backend inputs:(NSDictionary *)inputs
						 inputKeys:(NSArray *)inputKeys parameterKeys:(NSArray *)parameterKeys contexts:(NSDictionary *)contexts
{
	XCTAssertNotNil(backend, @"%@", name);
	NFKDeclaredKeysCase *probe = [[NFKDeclaredKeysCase alloc] init];
	probe.name = name;
	probe.backend = backend;
	probe.inputs = inputs;
	probe.inputKeys = inputKeys;
	probe.parameterKeys = parameterKeys;
	probe.contexts = contexts;
	return probe;
}

#pragma mark Backends

- (void)testTheSpeechBackendDeclaresTheKeysEachStyleReads
{
	NSDictionary *messagesAlone = @{ NFKInputPrompt: NSNull.null };
	for (NSString *identifier in @[ @"openai", @"mistral", @"xai", @"modelstudio" ]) {
		NFKRemoteSpeechBackend *backend = [NFKRemoteSpeechBackend backendForProvider:[self provider:identifier] apiKey:@"k"
																		   modelName:@"m" voice:@"v"];
		[self assertDeclaredKeysAreTheKeysReadInCase:
		 [self caseNamed:identifier backend:backend inputs:@{ NFKInputPrompt: @"Hello" }
			   inputKeys:@[ NFKInputPrompt, NFKInputMessages, NFKInputVoiceReference, NFKInputAudio ]
		   parameterKeys:@[ NFKParameterVoice, NFKParameterSourceLanguage, NFKParameterSampleRate ]
				contexts:@{ NFKInputMessages: messagesAlone }]];
	}
}

// The model picks the ElevenLabs route: speech reads a language, sound effects and music a duration.
- (void)testTheSpeechBackendDeclaresTheKeysEachElevenLabsModelReads
{
	NSDictionary *contexts = @{ NFKInputMessages: @{ NFKInputPrompt: NSNull.null },
								NFKParameterVoice: @{ NFKInputAudio: [self bytes:@"audio"] } };
	for (NSString *model in @[ @"eleven_v3", @"eleven_text_to_sound_v2", @"music_v1" ]) {
		NFKRemoteSpeechBackend *backend = [NFKRemoteSpeechBackend backendForProvider:[self provider:@"elevenlabs"] apiKey:@"k"
																		   modelName:model voice:@"v"];
		[self assertDeclaredKeysAreTheKeysReadInCase:
		 [self caseNamed:model backend:backend inputs:@{ NFKInputPrompt: @"Hello" }
			   inputKeys:@[ NFKInputPrompt, NFKInputMessages, NFKInputVoiceReference, NFKInputAudio ]
		   parameterKeys:@[ NFKParameterVoice, NFKParameterSourceLanguage, NFKParameterSampleRate, NFKParameterDurationSeconds ]
				contexts:contexts]];
	}
}

- (void)testTheTranscriptionBackendDeclaresTheKeysEachStyleReads
{
	NSArray *shared = @[ NFKParameterSourceLanguage, NFKParameterSpeakerDiarization, NFKParameterWordTimestamps, NFKParameterVocabulary ];
	for (NSString *identifier in @[ @"openai", @"mistral", @"xai", @"meta", @"elevenlabs" ]) {
		NFKRemoteTranscriptionBackend *backend = [NFKRemoteTranscriptionBackend backendForProvider:[self provider:identifier]
																							apiKey:@"k" modelName:@"m"];
		BOOL openAI = [identifier isEqualToString:@"openai"];
		[self assertDeclaredKeysAreTheKeysReadInCase:
		 [self caseNamed:identifier backend:backend inputs:@{ NFKInputAudio: [self bytes:@"audio"] }
			   inputKeys:@[ NFKInputAudio, NFKInputPrompt ]
		   parameterKeys:openAI ? [shared arrayByAddingObject:NFKParameterTemperature] : shared contexts:@{}]];
	}
}

- (void)testTheImageBackendDeclaresTheKeysEachStyleReads
{
	NSDictionary *contexts = @{ NFKParameterWidth: @{ NFKParameterHeight: @512 }, NFKParameterHeight: @{ NFKParameterWidth: @512 },
								NFKInputMask: @{ NFKInputImage: [self image] } };
	// Gemini's layer is the OpenAI style without an edits endpoint.
	for (NSString *identifier in @[ @"openai", @"gemini", @"xai", @"together", @"openrouter", @"meta" ]) {
		NFKRemoteImageBackend *backend = [NFKRemoteImageBackend backendForProvider:[self provider:identifier] apiKey:@"k" modelName:@"m"];
		[self assertDeclaredKeysAreTheKeysReadInCase:
		 [self caseNamed:identifier backend:backend inputs:@{ NFKInputPrompt: @"A square" }
			   inputKeys:@[ NFKInputPrompt, NFKInputNegativePrompt, NFKInputImage, NFKInputImages, NFKInputMask ]
		   parameterKeys:@[ NFKParameterWidth, NFKParameterHeight, NFKParameterSeed, NFKParameterSteps, NFKParameterGuidanceScale,
							NFKParameterSampleCount, NFKParameterOutputFormat, NFKParameterAspectRatio, NFKParameterResolution ]
				contexts:contexts]];
	}
}

- (void)testTheVideoBackendDeclaresTheKeysEachStyleReads
{
	id clip = self.values[NFKInputVideo];
	NSDictionary *contexts = @{ NFKParameterWidth: @{ NFKParameterHeight: @512 }, NFKParameterHeight: @{ NFKParameterWidth: @512 },
								NFKInputVideo: @{ NFKParameterVideoOperation: NFKVideoOperationExtend },
								NFKParameterVideoOperation: @{ NFKInputVideo: clip, NFKParameterSourceVideoIdentifier: @"video-1" },
								NFKParameterSourceVideoIdentifier: @{ NFKInputVideo: clip, NFKParameterVideoOperation: NFKVideoOperationExtend } };
	NSArray<NSArray *> *styles = @[ @[ @"openai", @(NFKRemoteVideoAPIStyleOpenAI) ],
									@[ @"gemini", @(NFKRemoteVideoAPIStyleGeminiSoraCompatible) ],
									@[ @"gemini", @(NFKRemoteVideoAPIStyleGeminiVeo) ], @[ @"xai", @(NFKRemoteVideoAPIStyleXAI) ],
									@[ @"together", @(NFKRemoteVideoAPIStyleTogether) ],
									@[ @"openrouter", @(NFKRemoteVideoAPIStyleOpenRouter) ], @[ @"meta", @(NFKRemoteVideoAPIStyleMeta) ] ];
	for (NSArray *style in styles) {
		NFKRemoteVideoBackend *backend = [NFKRemoteVideoBackend backendForProvider:[self provider:style[0]] apiStyle:[style[1] integerValue]
																			apiKey:@"k" modelName:@"m"];
		[self assertDeclaredKeysAreTheKeysReadInCase:
		 [self caseNamed:[style componentsJoinedByString:@" "] backend:backend inputs:@{ NFKInputPrompt: @"A square" }
			   inputKeys:@[ NFKInputPrompt, NFKInputNegativePrompt, NFKInputImage, NFKInputImages, NFKInputLastFrame, NFKInputVideo ]
		   parameterKeys:@[ NFKParameterDurationSeconds, NFKParameterWidth, NFKParameterHeight, NFKParameterAspectRatio,
							NFKParameterResolution, NFKParameterSeed, NFKParameterSteps, NFKParameterGuidanceScale,
							NFKParameterFramesPerSecond, NFKParameterGenerateAudio, NFKParameterOutputFormat, NFKParameterSampleCount,
							NFKParameterVideoOperation, NFKParameterSourceVideoIdentifier ]
				contexts:contexts]];
	}
}

// An undeclared parameter goes to Black Forest Labs under its own name, so the probes cover the declared ones.
- (void)testTheBlackForestLabsBackendDeclaresTheKeysItReads
{
	NFKBlackForestLabsBackend *backend = [NFKBlackForestLabsBackend backendForProvider:[self provider:@"bfl"] apiKey:@"k" modelName:@"flux-2-pro"];
	[self assertDeclaredKeysAreTheKeysReadInCase:
	 [self caseNamed:@"bfl" backend:backend inputs:@{ NFKInputPrompt: @"A square" }
		   inputKeys:@[ NFKInputPrompt, NFKInputNegativePrompt, NFKInputImage, NFKInputImages, NFKInputMask, NFKInputLastFrame, NFKInputVideo ]
	   parameterKeys:@[ NFKParameterAspectRatio, NFKParameterResolution, NFKParameterWidth, NFKParameterHeight, NFKParameterSeed,
						NFKParameterOutputFormat, NFKParameterDurationSeconds, NFKParameterSteps, NFKParameterGuidanceScale ]
			contexts:@{}]];
}

- (void)testTheTextAndDocumentBackendsDeclareTheKeysTheyRead
{
	NSDictionary *messagesAlone = @{ NFKInputMessages: @{ NFKInputPrompt: NSNull.null } };
	NSDictionary *prompt = @{ NFKInputPrompt: @"Hello" };
	[self assertDeclaredKeysAreTheKeysReadInCase:
	 [self caseNamed:@"ocr" backend:[NFKRemoteOCRBackend backendForProvider:[self provider:@"mistral"] apiKey:@"k" modelName:@"m"]
			  inputs:@{} inputKeys:@[ NFKInputDocument, NFKInputImage, NFKInputPrompt ] parameterKeys:@[ NFKParameterJSONSchema ]
			contexts:@{ NFKParameterJSONSchema: @{ NFKInputImage: [self image] } }]];
	for (NSString *identifier in @[ @"openai", @"mistral" ]) {
		[self assertDeclaredKeysAreTheKeysReadInCase:
		 [self caseNamed:identifier backend:[NFKRemoteModerationBackend backendForProvider:[self provider:identifier] apiKey:@"k" modelName:@"m"]
				  inputs:prompt inputKeys:@[ NFKInputPrompt, NFKInputMessages, NFKInputImage ] parameterKeys:@[] contexts:messagesAlone]];
	}
	for (NSString *identifier in @[ @"mistral", @"vllm" ]) {
		[self assertDeclaredKeysAreTheKeysReadInCase:
		 [self caseNamed:identifier backend:[NFKRemoteClassifierBackend backendForProvider:[self provider:identifier] apiKey:@"k" modelName:@"m"]
				  inputs:prompt inputKeys:@[ NFKInputPrompt, NFKInputMessages ] parameterKeys:@[] contexts:messagesAlone]];
	}
	NSDictionary *values = self.values;
	NSMutableDictionary *texts = [values mutableCopy];
	texts[NFKInputDocuments] = @[ @"One", @"Two" ];
	self.values = texts;
	[self assertDeclaredKeysAreTheKeysReadInCase:
	 [self caseNamed:@"rerank" backend:[NFKRemoteReranker backendForProvider:[self provider:@"together"] apiKey:@"k" modelName:@"m"]
			  inputs:@{ NFKInputPrompt: @"Hello", NFKInputDocuments: texts[NFKInputDocuments] }
		   inputKeys:@[ NFKInputPrompt, NFKInputDocuments, NFKInputMessages, NFKInputImage ] parameterKeys:@[]
			contexts:@{ NFKInputPrompt: @{ NFKInputPrompt: NSNull.null }, NFKInputDocuments: @{ NFKInputDocuments: NSNull.null } }]];
	self.values = values;
	for (NSString *identifier in @[ @"openai", @"mistral", @"llamacpp" ]) {
		[self assertDeclaredKeysAreTheKeysReadInCase:
		 [self caseNamed:identifier backend:[NFKRemoteCompletionBackend backendForProvider:[self provider:identifier] apiKey:@"k" modelName:@"m"]
				  inputs:prompt inputKeys:@[ NFKInputPrompt, NFKInputSuffix ]
		   parameterKeys:@[ NFKParameterMaxTokens, NFKParameterTemperature, NFKParameterTopP, NFKParameterTopK,
							NFKParameterStopSequences, NFKParameterSeed ] contexts:@{}]];
	}
}

- (void)testTheEmbeddingBackendDeclaresTheKeysEachStyleReads
{
	NSError *error = nil;
	NSURL *clip = [NFKTestClip writeClipWithColors:@[ @[ @1, @0, @0 ], @[ @0, @0, @1 ] ] error:&error];
	XCTAssertNotNil(clip, @"%@", error);
	NSMutableDictionary *values = [self.values mutableCopy];
	values[NFKInputVideo] = [NFKVideoAsset videoAssetWithFileURL:clip];
	values[NFKParameterVideoFrameCount] = @1;
	self.values = values;
	NSDictionary *contexts = @{ NFKInputMessages: @{ NFKInputPrompt: NSNull.null },
								NFKParameterVideoFrameCount: @{ NFKInputVideo: values[NFKInputVideo] } };
	NSArray *inputKeys = @[ NFKInputPrompt, NFKInputMessages, NFKInputImage, NFKInputImages, NFKInputAudio, NFKInputAudios, NFKInputVideo,
							NFKInputDocument, NFKInputDocuments ];
	NFKRemoteEmbeddingBackend *openRouter = [NFKRemoteEmbeddingBackend backendForProvider:[self provider:@"openrouter"]
																				   apiKey:@"k" modelName:@"m"];
	[self assertDeclaredKeysAreTheKeysReadInCase:
	 [self caseNamed:@"openrouter" backend:openRouter inputs:@{ NFKInputPrompt: @"Hello" } inputKeys:inputKeys
	   parameterKeys:@[ NFKParameterEmbeddingDimensions ] contexts:contexts]];
	NFKRemoteEmbeddingBackend *gemini = [NFKRemoteEmbeddingBackend backendForProvider:[self provider:@"gemini"] apiKey:@"k" modelName:@"m"];
	[self assertDeclaredKeysAreTheKeysReadInCase:
	 [self caseNamed:@"gemini" backend:gemini inputs:@{ NFKInputPrompt: @"Hello" } inputKeys:inputKeys
	   parameterKeys:@[ NFKParameterEmbeddingDimensions, NFKParameterVideoFrameCount ] contexts:contexts]];

	// The frame count picks the frames and is no field of either service.
	for (NFKRemoteEmbeddingBackend *backend in @[ openRouter, gemini ]) {
		NSArray *sent = [self sentForInputs:@{ NFKInputVideo: values[NFKInputVideo] } parameters:@{ NFKParameterVideoFrameCount: @1 }
									backend:backend];
		XCTAssertNotNil(sent);
		XCTAssertNil([sent.lastObject objectForKey:NFKParameterVideoFrameCount]);
	}
	[NSFileManager.defaultManager removeItemAtURL:clip error:NULL];
}

#pragma mark Every provider backend

/*! The InferKit classes that build a backend for a provider, by the factory selectors they share. */
- (NSArray<Class> *)providerBackendClasses
{
	NSMutableArray<Class> *classes = [NSMutableArray array];
	unsigned int count = 0;
	Class *all = objc_copyClassList(&count);
	for (unsigned int index = 0; index < count; index++) {
		Class candidate = all[index];
		if (![NSStringFromClass(candidate) hasPrefix:@"NFK"]) {
			continue;
		}
		BOOL conforms = NO;
		for (Class each = candidate; each != Nil && !conforms; each = class_getSuperclass(each)) {
			conforms = class_conformsToProtocol(each, @protocol(NFKInferenceBackend));
		}
		if (conforms && (class_getClassMethod(candidate, @selector(backendForProvider:apiKey:modelName:)) != NULL
						 || class_getClassMethod(candidate, @selector(backendForProvider:apiKey:modelName:voice:)) != NULL)) {
			[classes addObject:candidate];
		}
	}
	free(all);
	return classes;
}

- (void)testEveryProviderBackendDeclaresItsInputsAndParameters
{
	NSArray<Class> *classes = self.providerBackendClasses;
	for (Class known in @[ NFKRemoteSpeechBackend.class, NFKRemoteTranscriptionBackend.class, NFKRemoteImageBackend.class,
						   NFKRemoteVideoBackend.class, NFKRemoteOCRBackend.class, NFKRemoteEmbeddingBackend.class,
						   NFKRemoteModerationBackend.class, NFKRemoteClassifierBackend.class, NFKRemoteCompletionBackend.class,
						   NFKRemoteReranker.class ]) {
		XCTAssertTrue([classes containsObject:known], @"%@", known);
	}
	for (Class candidate in classes) {
		id<NFKInferenceBackend> backend = [[candidate alloc] init];
		XCTAssertTrue([backend respondsToSelector:@selector(supportedParameterKeys)], @"%@ declares no parameters", candidate);
		XCTAssertTrue([backend respondsToSelector:@selector(supportedInputKeys)] && backend.supportedInputKeys.count > 0,
					  @"%@ declares no inputs", candidate);
	}
}

// A run panel builds its controls from the derived descriptor.
- (void)testADerivedDescriptorOffersAHostedModelsInputsAndOptions
{
	NFKRemoteTranscriptionBackend *transcription = [NFKRemoteTranscriptionBackend backendForProvider:[self provider:@"openai"]
																							  apiKey:@"k" modelName:@"m"];
	NFKModelDescriptor *descriptor = [NFKModelDescriptor descriptorWithIdentifier:@"m" derivedFromBackend:transcription];
	NSDictionary *types = [NSDictionary dictionaryWithObjects:[descriptor.inputs valueForKey:@"valueType"]
													  forKeys:[descriptor.inputs valueForKey:@"key"]];
	XCTAssertEqualObjects(types, (@{ NFKInputAudio: NFKModelValueTypeAudio, NFKInputPrompt: NFKModelValueTypeText }));
	NFKRemoteSpeechBackend *speech = [NFKRemoteSpeechBackend backendForProvider:[self provider:@"elevenlabs"] apiKey:@"k"
																	  modelName:@"eleven_v3" voice:nil];
	descriptor = [NFKModelDescriptor descriptorWithIdentifier:@"s" derivedFromBackend:speech];
	XCTAssertTrue([[descriptor.options valueForKey:@"key"] containsObject:NFKParameterVoice]);
}

@end
