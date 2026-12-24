//
//  NFKRemoteProviderTests.m
//  InferKitTests
//
//  The provider presets and Anthropic's wire format. Anthropic is stubbed through the same transport
//  seam NFKRemoteBackendTests uses, so the request shape is asserted without a network. A live test
//  against a local server is gated on it being present.
//

#import <XCTest/XCTest.h>
#import <InferKit/NFKRemoteProvider.h>
#import <InferKit/NFKRemoteTransport.h>
#import <InferKit/NFKAnthropicBackend.h>
#import <InferKit/NFKTypeSafeBackend.h>
#import <InferKit/NFKRemoteBackend.h>
#import <InferKit/NFKRemoteResponsesBackend.h>
#import <InferKit/NFKGeminiGenerateContentBackend.h>
#import <InferKit/NFKRemoteModel.h>
#import <InferKit/NFKInferenceRequest.h>
#import <InferKit/NFKInferenceResult.h>
#import <InferKit/NFKInferenceKeys.h>
#import <InferKit/NFKErrors.h>
#import <sys/socket.h>
#import <netinet/in.h>
#import <unistd.h>

/*! A loopback listener that answers every connection with an empty JSON object, so a discovery probe
	against its port is a real round trip rather than a stub. It binds port 0, which is the kernel
	handing out a free port, so a machine already running a real server does not change the result. */
@interface NFKLoopbackServer : NSObject
@property (nonatomic, assign, readonly) uint16_t port;
+ (nullable instancetype)startedServer;
- (void)stop;
@end

@interface NFKLoopbackServer ()
@property (nonatomic, assign) uint16_t port;
@property (nonatomic, assign) int listener;
@end

@implementation NFKLoopbackServer

+ (nullable instancetype)startedServer
{
	NFKLoopbackServer *server = [[self alloc] init];
	return [server start] ? server : nil;
}

- (BOOL)start
{
	int listener = socket(AF_INET, SOCK_STREAM, 0);
	if (listener < 0) {
		return NO;
	}
	int reuse = 1;
	(void)setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

	struct sockaddr_in address = { 0 };
	address.sin_len = sizeof(address);
	address.sin_family = AF_INET;
	address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	address.sin_port = 0;
	socklen_t length = sizeof(address);
	if (bind(listener, (const struct sockaddr *)&address, length) < 0 ||
		listen(listener, 8) < 0 ||
		getsockname(listener, (struct sockaddr *)&address, &length) < 0) {
		close(listener);
		return NO;
	}
	self.port = ntohs(address.sin_port);
	self.listener = listener;
	dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
		[self serve];
	});
	return YES;
}

- (void)serve
{
	static const char *reply = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
								"Content-Length: 2\r\nConnection: close\r\n\r\n{}";
	while (YES) {
		int connection = accept(self.listener, NULL, NULL);
		if (connection < 0) {
			return;
		}
		int nosignal = 1;
		(void)setsockopt(connection, SOL_SOCKET, SO_NOSIGPIPE, &nosignal, sizeof(nosignal));
		char request[1024];
		(void)recv(connection, request, sizeof(request), 0);
		(void)send(connection, reply, strlen(reply), 0);
		close(connection);
	}
}

- (void)stop
{
	int listener = self.listener;
	self.listener = -1;
	if (listener >= 0) {
		shutdown(listener, SHUT_RDWR);
		close(listener);
	}
}

@end

/*! A preset moved to a port on this machine, which is how a dead address and a live one are told
	apart without touching the ports a real runner uses. */
static NFKRemoteProvider *NFKProviderOnPort(NFKRemoteProvider *preset, uint16_t port)
{
	NSString *base = [NSString stringWithFormat:@"http://127.0.0.1:%u/v1", (unsigned)port];
	return [preset providerWithBaseURL:[NSURL URLWithString:base]];
}

/*! The discard port. Nothing listens on it, so a connection there is refused at once. */
static const uint16_t NFKDeadPort = 9;


/*! An Anthropic backend whose transport is stubbed: it records the request and returns staged data. */
@interface NFKAnthropicStubBackend : NFKAnthropicBackend
@property (nonatomic, strong) NSURLRequest *lastRequest;
@property (nonatomic, strong) NSMutableArray<NSURLRequest *> *requests;
@property (nonatomic, strong, nullable) NSData *stagedData;
@property (nonatomic, assign) NSInteger stagedStatusCode;
@end

@implementation NFKAnthropicStubBackend

- (instancetype)init
{
	self = [super init];
	if (self) {
		_stagedStatusCode = 200;
		_requests = [NSMutableArray array];
	}
	return self;
}

- (NSData *)sendRequest:(NSURLRequest *)request response:(NSHTTPURLResponse **)outResponse error:(NSError **)outError
{
	self.lastRequest = request;
	[self.requests addObject:request];
	if (outResponse != NULL) {
		*outResponse = [[NSHTTPURLResponse alloc] initWithURL:request.URL
												   statusCode:self.stagedStatusCode
												  HTTPVersion:@"HTTP/1.1"
												 headerFields:nil];
	}
	return self.stagedData;
}

- (NSDictionary *)decodedRequestBody
{
	return [NSJSONSerialization JSONObjectWithData:self.lastRequest.HTTPBody options:0 error:NULL];
}

@end

@interface NFKRemoteProviderTests : XCTestCase
@property (nonatomic, strong) NFKAnthropicStubBackend *anthropic;
@end

@implementation NFKRemoteProviderTests

- (void)setUp
{
	[super setUp];
	self.anthropic = [[NFKAnthropicStubBackend alloc] init];
	self.anthropic.modelName = @"a-model";
	self.anthropic.apiKey = @"a-key";
}

#pragma mark The presets

- (void)testEveryProviderCarriesAnEndpointAndAStyle
{
	NSArray<NFKRemoteProvider *> *providers = NFKRemoteProvider.allProviders;
	XCTAssertGreaterThan(providers.count, 0);
	NSMutableSet<NSString *> *seen = [NSMutableSet set];
	for (NFKRemoteProvider *provider in providers) {
		XCTAssertGreaterThan(provider.identifier.length, 0);
		XCTAssertGreaterThan(provider.displayName.length, 0);
		XCTAssertNotNil(provider.endpointURL, @"%@ has no endpoint", provider.identifier);
		XCTAssertNotNil(provider.endpointURL.scheme);
		XCTAssertFalse([seen containsObject:provider.identifier], @"%@ is duplicated", provider.identifier);
		[seen addObject:provider.identifier];
	}
}

// A model name is deliberately absent from every preset: identifiers change faster than a release,
// and a stale default fails with a message about the wrong thing. Readiness is NOT the assertion —
// an OpenAI-compatible backend is ready with an endpoint alone, which llama.cpp depends on: its
// server answers for whatever model it has loaded, with no model field in the request.
- (void)testNoProviderShipsADefaultModelName
{
	for (NFKRemoteProvider *provider in NFKRemoteProvider.allProviders) {
		id<NFKInferenceBackend> backend = [NFKRemoteProvider backendForProvider:provider
																		apiKey:@"k"
																	 modelName:nil];
		NSString *model = [(id)backend modelName];
		XCTAssertNil(model, @"%@ must not ship a default model name", provider.identifier);
	}
}

// Anthropic requires a model in every request, so its backend reports that rather than failing at the
// first call; the OpenAI-compatible one does not, for the llama.cpp reason above.
- (void)testAnthropicIsNotReadyWithoutAModelWhileAnOpenAIEndpointIs
{
	id<NFKInferenceBackend> claude = [NFKRemoteProvider backendForProvider:NFKRemoteProvider.anthropic
																	apiKey:@"k" modelName:nil];
	XCTAssertFalse(claude.isReady);

	id<NFKInferenceBackend> local = [NFKRemoteProvider backendForProvider:NFKRemoteProvider.llamaCpp
																   apiKey:nil modelName:nil];
	XCTAssertTrue(local.isReady, @"a local server answers for the model it already has loaded");
}

- (void)testLocalProvidersNeedNoKey
{
	for (NSString *identifier in @[ @"ollama", @"lmstudio", @"llamacpp", @"vllm" ]) {
		NFKRemoteProvider *provider = [NFKRemoteProvider providerWithIdentifier:identifier];
		XCTAssertNotNil(provider, @"%@ is missing", identifier);
		XCTAssertFalse(provider.requiresAPIKey, @"%@ is local", identifier);
		XCTAssertEqualObjects(provider.endpointURL.host, @"localhost");
	}
}

- (void)testHostedProvidersRequireAKey
{
	for (NSString *identifier in @[ @"openai", @"anthropic", @"xai", @"gemini", @"groq",
									@"mistral", @"deepseek", @"together", @"openrouter", @"typesafe",
									@"perplexity", @"opencode", @"opencode-go", @"modelstudio", @"meta", @"bfl", @"elevenlabs" ]) {
		NFKRemoteProvider *provider = [NFKRemoteProvider providerWithIdentifier:identifier];
		XCTAssertNotNil(provider, @"%@ is missing", identifier);
		XCTAssertTrue(provider.requiresAPIKey, @"%@ is hosted", identifier);
		XCTAssertEqualObjects(provider.endpointURL.scheme, @"https", @"%@ must be https", identifier);
	}
}

- (void)testAnUnknownIdentifierHasNoProvider
{
	XCTAssertNil([NFKRemoteProvider providerWithIdentifier:@"midjourney"]);
	XCTAssertNil([NFKRemoteProvider providerWithIdentifier:@"nonesuch"]);
}

#pragma mark URLs derived from the base

// Every operation's URL is the base plus a path, so a preset carries one address rather than one
// per operation. The chat and model-list URLs are what the presets carried as literals before the
// base existed, asserted here so the derivation reproduces them exactly.
- (void)testEveryOperationURLIsDerivedFromTheBase
{
	NSDictionary<NSString *, NSString *> *bases = @{
		@"openai": @"https://api.openai.com/v1",
		@"anthropic": @"https://api.anthropic.com/v1",
		@"gemini": @"https://generativelanguage.googleapis.com/v1beta/openai",
		@"groq": @"https://api.groq.com/openai/v1",
		@"openrouter": @"https://openrouter.ai/api/v1",
		@"typesafe": @"https://api.typesafe.ai/v1",
		@"perplexity": @"https://api.perplexity.ai/v1",
		@"opencode": @"https://opencode.ai/inference/v1",
		@"opencode-go": @"https://opencode.ai/inference/go/v1",
		@"modelstudio": @"https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
		@"meta": @"https://api.meta.ai/v1",
		@"ollama": @"http://localhost:11434/v1",
	};
	NSDictionary<NSNumber *, NSString *> *pathsByStyle = @{ @(NFKRemoteAPIStyleOpenAIChat): @"/chat/completions",
															@(NFKRemoteAPIStyleAnthropicMessages): @"/messages",
															@(NFKRemoteAPIStyleSystemOne): @"/systemone",
															@(NFKRemoteAPIStylePerplexityDecisions): @"/decisions",
															@(NFKRemoteAPIStylePerplexityAgent): @"/agent" };
	for (NSString *identifier in bases) {
		NFKRemoteProvider *provider = [NFKRemoteProvider providerWithIdentifier:identifier];
		XCTAssertEqualObjects(provider.baseURL.absoluteString, bases[identifier], @"%@", identifier);
		XCTAssertEqualObjects(provider.endpointURL.absoluteString,
							  [bases[identifier] stringByAppendingString:pathsByStyle[@(provider.apiStyle)]], @"%@", identifier);
		XCTAssertEqualObjects(provider.modelsURL.absoluteString,
							  [bases[identifier] stringByAppendingString:@"/models"], @"%@", identifier);
	}
	for (NFKRemoteProvider *provider in NFKRemoteProvider.allProviders) {
		XCTAssertNotNil(provider.baseURL, @"%@ has no base", provider.identifier);
		XCTAssertTrue([provider.modelsURL.path hasSuffix:@"/models"], @"%@", provider.identifier);
	}
}

// Black Forest Labs and ElevenLabs each take the key under a header of their own, with no Bearer token.
- (void)testBlackForestLabsAndElevenLabsSendTheKeyUnderTheirOwnHeaders
{
	NSDictionary<NSNumber *, NSString *> *headers = @{ @(NFKRemoteAPIStyleBlackForestLabs): @"x-key",
													   @(NFKRemoteAPIStyleElevenLabs): @"xi-api-key" };
	for (NSNumber *style in headers) {
		NSMutableURLRequest *request = [NSMutableURLRequest requestWithURL:[NSURL URLWithString:@"https://example.test"]];
		[NFKRemoteTransport authorizeRequest:request apiKey:@"k" style:(NFKRemoteAPIStyle)style.integerValue];
		XCTAssertEqualObjects([request valueForHTTPHeaderField:headers[style]], @"k");
		XCTAssertNil([request valueForHTTPHeaderField:@"Authorization"]);
	}
	XCTAssertEqualObjects(NFKRemoteProvider.blackForestLabs.baseURL.absoluteString, @"https://api.bfl.ai/v1");
	XCTAssertEqualObjects(NFKRemoteProvider.elevenLabs.endpointURL.absoluteString, @"https://api.elevenlabs.io/v1/text-to-speech");
}

- (void)testURLForPathJoinsWithExactlyOneSlash
{
	NFKRemoteProvider *provider = NFKRemoteProvider.openAI;
	XCTAssertEqualObjects([provider URLForPath:@"audio/transcriptions"].absoluteString,
						  @"https://api.openai.com/v1/audio/transcriptions");
	XCTAssertEqualObjects([provider URLForPath:@"/embeddings"].absoluteString,
						  @"https://api.openai.com/v1/embeddings", @"a leading slash is not doubled");

	NFKRemoteProvider *trailing = [provider providerWithBaseURL:[NSURL URLWithString:@"https://example.test/v1/"]];
	XCTAssertEqualObjects([trailing URLForPath:@"models"].absoluteString,
						  @"https://example.test/v1/models", @"a trailing slash on the base is not doubled");
}

// A runner on another port or another machine is the same preset with its base changed: the
// identity, protocol, and key requirement travel with it, and every derived URL follows.
- (void)testAPresetRepointedAtAnotherBaseKeepsItsIdentity
{
	NFKRemoteProvider *remote = [NFKRemoteProvider.ollama providerWithBaseURL:
								 [NSURL URLWithString:@"http://192.168.1.20:11434/v1"]];
	XCTAssertEqualObjects(remote.identifier, @"ollama");
	XCTAssertEqualObjects(remote.displayName, NFKRemoteProvider.ollama.displayName);
	XCTAssertEqual(remote.apiStyle, NFKRemoteAPIStyleOpenAIChat);
	XCTAssertFalse(remote.requiresAPIKey);
	XCTAssertEqualObjects(remote.endpointURL.absoluteString, @"http://192.168.1.20:11434/v1/chat/completions");
	XCTAssertEqualObjects(remote.modelsURL.absoluteString, @"http://192.168.1.20:11434/v1/models");
	XCTAssertEqualObjects(NFKRemoteProvider.ollama.endpointURL.host, @"localhost", @"the preset itself is unchanged");

	NFKRemoteProvider *proxied = [NFKRemoteProvider.anthropic providerWithBaseURL:[NSURL URLWithString:@"https://proxy.test/anthropic/v1"]];
	XCTAssertEqual(proxied.apiStyle, NFKRemoteAPIStyleAnthropicMessages);
	XCTAssertEqualObjects(proxied.endpointURL.absoluteString, @"https://proxy.test/anthropic/v1/messages");
	id<NFKInferenceBackend> backend = [NFKRemoteProvider backendForProvider:proxied apiKey:@"k" modelName:@"m"];
	XCTAssertEqualObjects([(NFKAnthropicBackend *)backend endpointURL], proxied.endpointURL,
						  @"the factory points the backend at the re-based endpoint");
}

// Anthropic and TypeSafe are the providers that are not OpenAI-compatible, so the factory has to
// hand back their own backends rather than a repointed remote one.
- (void)testTheFactoryChoosesTheBackendTheProviderNeeds
{
	id<NFKInferenceBackend> claude = [NFKRemoteProvider backendForProvider:NFKRemoteProvider.anthropic
																	apiKey:@"k" modelName:@"m"];
	XCTAssertTrue([claude isKindOfClass:NFKAnthropicBackend.class]);
	XCTAssertEqualObjects(claude.backendIdentifier, @"anthropic-messages");

	id<NFKInferenceBackend> jev = [NFKRemoteProvider backendForProvider:NFKRemoteProvider.typeSafe
																apiKey:@"k" modelName:@"jev-latest"];
	XCTAssertTrue([jev isKindOfClass:NFKTypeSafeBackend.class]);
	XCTAssertEqualObjects(jev.backendIdentifier, @"typesafe-systemone");
	XCTAssertFalse([NFKRemoteProvider backendForProvider:NFKRemoteProvider.typeSafe apiKey:@"k" modelName:nil].isReady,
				   @"the System One API requires a model, like the Messages API");

	id<NFKInferenceBackend> openAI = [NFKRemoteProvider backendForProvider:NFKRemoteProvider.openAI
																	apiKey:@"k" modelName:@"m"];
	XCTAssertTrue([openAI isKindOfClass:NFKRemoteBackend.class]);
}

#pragma mark Per-model routes

// Perplexity serves a model on its Agent API and a pplx-decider model on its Decisions API, a family
// routed by prefix, which a re-pointed preset keeps.
- (void)testPerplexityRoutesTheDecisionModelsByPrefixAndEveryOtherToTheAgentAPI
{
	NFKRemoteProvider *perplexity = NFKRemoteProvider.perplexity;
	XCTAssertEqual(perplexity.apiStyle, NFKRemoteAPIStylePerplexityAgent);
	XCTAssertEqual([perplexity apiStyleForModelName:@"pplx-decider-latest"], NFKRemoteAPIStylePerplexityDecisions);
	XCTAssertEqual([perplexity apiStyleForModelName:@"perplexity/pplx-decider-flash-v1.2"], NFKRemoteAPIStylePerplexityDecisions);
	XCTAssertEqual([perplexity apiStyleForModelName:@"openai/gpt-5.5"], NFKRemoteAPIStylePerplexityAgent);
	XCTAssertEqual([perplexity apiStyleForModelName:nil], NFKRemoteAPIStylePerplexityAgent);
	XCTAssertEqualObjects([perplexity endpointURLForModelName:@"pplx-decider-latest"].absoluteString, @"https://api.perplexity.ai/v1/decisions");
	XCTAssertEqualObjects([perplexity endpointURLForModelName:@"openai/gpt-5.5"].absoluteString, @"https://api.perplexity.ai/v1/agent");

	id<NFKInferenceBackend> agent = [NFKRemoteProvider backendForProvider:perplexity apiKey:@"k" modelName:@"anthropic/claude-sonnet-5-5"];
	XCTAssertTrue([agent isKindOfClass:NFKRemoteResponsesBackend.class]);
	XCTAssertEqual([(NFKRemoteResponsesBackend *)agent dialect], NFKRemoteResponsesDialectPerplexityAgent);
	XCTAssertTrue([[NFKRemoteProvider backendForProvider:perplexity apiKey:@"k" modelName:@"pplx-decider-latest"] isKindOfClass:NFKTypeSafeBackend.class]);

	NFKRemoteProvider *onDevice = [perplexity providerWithBaseURL:[NSURL URLWithString:@"http://127.0.0.1:8080/v1"]];
	XCTAssertEqualObjects(onDevice.modelPrefixAPIStyles, perplexity.modelPrefixAPIStyles);
	XCTAssertEqualObjects([onDevice endpointURLForModelName:@"pplx-decider-flash-latest"].absoluteString, @"http://127.0.0.1:8080/v1/decisions");
	XCTAssertEqualObjects(NFKRemoteProvider.openAI.modelPrefixAPIStyles, @{});
}

- (void)testASingleProtocolProviderRoutesEveryModelToItsOwnStyle
{
	NFKRemoteProvider *anthropic = NFKRemoteProvider.anthropic;
	XCTAssertEqual(anthropic.modelAPIStyles.count, 0u);
	XCTAssertEqual([anthropic apiStyleForModelName:@"claude-opus-5-5"], NFKRemoteAPIStyleAnthropicMessages);
	XCTAssertEqual([anthropic apiStyleForModelName:nil], NFKRemoteAPIStyleAnthropicMessages);
	XCTAssertEqualObjects([anthropic endpointURLForModelName:@"claude-opus-5-5"], anthropic.endpointURL);
}

// Each row is a model from OpenCode's published table, the protocol it lists, and the class that speaks it.
- (void)testOpenCodeZenSendsEachModelToItsMakersProtocol
{
	NFKRemoteProvider *zen = NFKRemoteProvider.openCodeZen;
	NSArray<NSArray *> *rows = @[
		@[ @"claude-opus-5-5", @"https://opencode.ai/inference/v1/messages", NFKAnthropicBackend.class ],
		@[ @"claude-opus-5-6", @"https://opencode.ai/inference/v1/messages", NFKAnthropicBackend.class ],
		@[ @"claude-sonnet-5-6", @"https://opencode.ai/inference/v1/messages", NFKAnthropicBackend.class ],
		@[ @"qwen3.8-flash", @"https://opencode.ai/inference/v1/messages", NFKAnthropicBackend.class ],
		@[ @"gpt-5.5", @"https://opencode.ai/inference/v1/responses", NFKRemoteResponsesBackend.class ],
		@[ @"grok-4.7", @"https://opencode.ai/inference/v1/responses", NFKRemoteResponsesBackend.class ],
		@[ @"jev-1.13", @"https://opencode.ai/inference/v1/systemone", NFKTypeSafeBackend.class ],
		@[ @"gemini-decision-1", @"https://opencode.ai/inference/v1/systemone", NFKTypeSafeBackend.class ],
		@[ @"gpt-6-luna-decision", @"https://opencode.ai/inference/v1/systemone", NFKTypeSafeBackend.class ],
		@[ @"gpt-6.2-sol", @"https://opencode.ai/inference/v1/responses", NFKRemoteResponsesBackend.class ],
		@[ @"muse-wonder-1.0", @"https://opencode.ai/inference/v1/responses", NFKRemoteResponsesBackend.class ],
		@[ @"claude-fable-5-2", @"https://opencode.ai/inference/v1/messages", NFKAnthropicBackend.class ],
		@[ @"gpt-6.3-astra", @"https://opencode.ai/inference/v1/responses", NFKRemoteResponsesBackend.class ],
		@[ @"muse-ember-1.1-free", @"https://opencode.ai/inference/v1/responses", NFKRemoteResponsesBackend.class ],
		@[ @"jev-1.16", @"https://opencode.ai/inference/v1/systemone", NFKTypeSafeBackend.class ],
		@[ @"gemini-decision-2", @"https://opencode.ai/inference/v1/systemone", NFKTypeSafeBackend.class ],
		@[ @"glm-5.3", @"https://opencode.ai/inference/v1/chat/completions", NFKRemoteBackend.class ],
		@[ @"qwen3.8-max", @"https://opencode.ai/inference/v1/chat/completions", NFKRemoteBackend.class ],
		@[ @"a-model-added-later", @"https://opencode.ai/inference/v1/chat/completions", NFKRemoteBackend.class ],
	];
	for (NSArray *row in rows) {
		XCTAssertEqualObjects([zen endpointURLForModelName:row[0]].absoluteString, row[1], @"%@", row[0]);
		id<NFKInferenceBackend> backend = [NFKRemoteProvider backendForProvider:zen apiKey:@"k" modelName:row[0]];
		XCTAssertTrue([backend isKindOfClass:row[2]], @"%@ got %@", row[0], backend.class);
		XCTAssertEqualObjects([(id)backend endpointURL].absoluteString, row[1], @"%@", row[0]);
		XCTAssertEqualObjects([(id)backend modelName], row[0]);
	}
}

// Go routes some names Zen also serves to a different protocol, so the two presets keep separate tables.
- (void)testOpenCodeGoRoutesSomeModelsDifferentlyFromZen
{
	NFKRemoteProvider *go = NFKRemoteProvider.openCodeGo;
	XCTAssertEqual([go apiStyleForModelName:@"qwen3.8-max"], NFKRemoteAPIStyleAnthropicMessages);
	XCTAssertEqual([NFKRemoteProvider.openCodeZen apiStyleForModelName:@"qwen3.8-max"], NFKRemoteAPIStyleOpenAIChat);
	XCTAssertEqual([go apiStyleForModelName:@"minimax-m3"], NFKRemoteAPIStyleAnthropicMessages);
	XCTAssertEqual([NFKRemoteProvider.openCodeZen apiStyleForModelName:@"minimax-m3"], NFKRemoteAPIStyleOpenAIChat);
	XCTAssertEqual([go apiStyleForModelName:@"gpt-6-luna"], NFKRemoteAPIStyleOpenAIResponses);
	XCTAssertEqual([go apiStyleForModelName:@"kimi-k3"], NFKRemoteAPIStyleOpenAIChat);
	XCTAssertEqual([go apiStyleForModelName:@"qwen4-max"], NFKRemoteAPIStyleAnthropicMessages);
	XCTAssertEqual([go apiStyleForModelName:@"minimax-m4"], NFKRemoteAPIStyleOpenAIChat);
	XCTAssertEqual([go apiStyleForModelName:@"muse-ember-1.1"], NFKRemoteAPIStyleOpenAIResponses);
	XCTAssertEqual([go apiStyleForModelName:@"subq-savant-1.5"], NFKRemoteAPIStyleOpenAIResponses);
	XCTAssertEqualObjects([go endpointURLForModelName:@"claude-haiku-5-5"].absoluteString,
						  @"https://opencode.ai/inference/go/v1/messages");
	for (NSString *name in @[ @"jev-1.14", @"jev-1.16", @"gemini-decision-1", @"gemini-decision-2", @"gpt-6-luna-decision" ]) {
		id<NFKInferenceBackend> backend = [NFKRemoteProvider backendForProvider:go apiKey:@"k" modelName:name];
		XCTAssertTrue([backend isKindOfClass:NFKTypeSafeBackend.class], @"%@ got %@", name, backend.class);
		XCTAssertEqualObjects([(id)backend endpointURL].absoluteString,
							  @"https://opencode.ai/inference/go/v1/systemone", @"%@", name);
	}
}

- (void)testANameOpenCodeNoLongerListsHasNoRoute
{
	for (NSString *name in @[ @"claude-sonnet-4-5", @"gpt-5-nano" ]) {
		XCTAssertNil(NFKRemoteProvider.openCodeZen.modelAPIStyles[name], @"%@", name);
	}
	for (NSString *name in @[ @"muse-spark-1.2-contributor", @"muse-spark-1.3-contributor" ]) {
		XCTAssertNil(NFKRemoteProvider.openCodeGo.modelAPIStyles[name], @"%@", name);
	}
}

- (void)testAGeminiModelOnOpenCodeGoesToGenerateContent
{
	NFKRemoteProvider *zen = NFKRemoteProvider.openCodeZen;
	XCTAssertEqual([zen apiStyleForModelName:@"gemini-3.5-flash"], NFKRemoteAPIStyleGeminiGenerateContent);
	XCTAssertEqualObjects([zen endpointURLForModelName:@"gemini-3.5-flash"].absoluteString,
						  @"https://opencode.ai/inference/v1/models/gemini-3.5-flash:generateContent");
	XCTAssertEqualObjects([zen endpointURLForModelName:@"gemini-4-neon"].absoluteString,
						  @"https://opencode.ai/inference/v1/models/gemini-4-neon:generateContent");
	XCTAssertEqualObjects([zen endpointURLForModelName:@"gemini-helium"].absoluteString,
						  @"https://opencode.ai/inference/v1/models/gemini-helium:generateContent");
	XCTAssertEqualObjects([NFKRemoteProvider.openCodeGo endpointURLForModelName:@"gemini-4-argon"].absoluteString,
						  @"https://opencode.ai/inference/go/v1/models/gemini-4-argon:generateContent");

	id<NFKInferenceBackend> backend = [NFKRemoteProvider backendForProvider:zen apiKey:@"k" modelName:@"gemini-3.5-flash"];
	XCTAssertTrue([backend isKindOfClass:NFKGeminiGenerateContentBackend.class]);
	XCTAssertTrue(backend.isReady);
	NFKGeminiGenerateContentBackend *gemini = (NFKGeminiGenerateContentBackend *)backend;
	XCTAssertEqualObjects(gemini.endpointURL.absoluteString, @"https://opencode.ai/inference/v1/models");
	XCTAssertEqualObjects(gemini.modelName, @"gemini-3.5-flash");
	XCTAssertEqualObjects(gemini.apiKey, @"k");
}

- (void)testARouteOverrideReplacesTheShippedRoute
{
	NFKRemoteProvider *zen = NFKRemoteProvider.openCodeZen;
	NFKRemoteProvider *viaChat = [zen providerWithAPIStyle:NFKRemoteAPIStyleOpenAIChat forModelName:@"gemini-3.5-flash"];
	XCTAssertNil(viaChat.modelAPIStyles[@"gemini-3.5-flash"], @"routing a model to apiStyle removes its entry");
	XCTAssertEqual(viaChat.modelAPIStyles.count, zen.modelAPIStyles.count - 1);
	id<NFKInferenceBackend> backend = [NFKRemoteProvider backendForProvider:viaChat apiKey:@"k" modelName:@"gemini-3.5-flash"];
	XCTAssertTrue([backend isKindOfClass:NFKRemoteBackend.class]);
	XCTAssertEqual([zen apiStyleForModelName:@"gemini-3.5-flash"], NFKRemoteAPIStyleGeminiGenerateContent,
				   @"the preset itself is unchanged");

	NFKRemoteProvider *added = [zen providerWithAPIStyle:NFKRemoteAPIStyleAnthropicMessages forModelName:@"claude-next"];
	XCTAssertEqual([added apiStyleForModelName:@"claude-next"], NFKRemoteAPIStyleAnthropicMessages);
	XCTAssertNotEqualObjects(added, zen, @"another route is another provider");
	XCTAssertEqualObjects(added.identifier, @"opencode");

	NFKRemoteProvider *moved = [added providerWithBaseURL:[NSURL URLWithString:@"https://proxy.test/v1"]];
	XCTAssertEqualObjects([moved endpointURLForModelName:@"claude-next"].absoluteString, @"https://proxy.test/v1/messages",
						  @"the routes travel with a re-based provider");
}

#pragma mark Meta's Messages route

// Meta's Model API serves POST /v1/messages for its Muse models; its documented key header is Bearer.
- (void)testTheMetaPresetReachesItsMessagesRouteWithABearerKey
{
	NFKRemoteProvider *meta = NFKRemoteProvider.meta;
	NFKAnthropicBackend *messages = [NFKAnthropicBackend backendForProvider:meta apiKey:@"k" modelName:@"muse-spark-1.3"];
	XCTAssertEqualObjects(messages.endpointURL.absoluteString, @"https://api.meta.ai/v1/messages");
	XCTAssertTrue(messages.authorizesWithBearerToken);
	XCTAssertEqualObjects(messages.modelName, @"muse-spark-1.3");
	XCTAssertTrue(messages.isReady);

	XCTAssertTrue([[NFKRemoteProvider backendForProvider:meta apiKey:@"k" modelName:@"muse-spark-1.3"] isKindOfClass:NFKRemoteBackend.class],
				  @"the preset's own style stays chat completions");
	NFKRemoteProvider *routed = [meta providerWithAPIStyle:NFKRemoteAPIStyleAnthropicMessages forModelName:@"muse-spark-1.3"];
	NFKAnthropicBackend *chosen = (NFKAnthropicBackend *)[NFKRemoteProvider backendForProvider:routed apiKey:@"k" modelName:@"muse-spark-1.3"];
	XCTAssertTrue([chosen isKindOfClass:NFKAnthropicBackend.class]);
	XCTAssertEqualObjects(chosen.endpointURL.absoluteString, @"https://api.meta.ai/v1/messages");
	XCTAssertTrue(chosen.authorizesWithBearerToken, @"a model routed to Messages on the preset takes the Bearer key too");
}

- (void)testTheMessagesFactoryServesThePresetsWithAMessagesRouteAndKeepsTheirKeyHeader
{
	NSDictionary<NSString *, NSString *> *endpoints = @{ @"anthropic": @"https://api.anthropic.com/v1/messages",
														 @"opencode": @"https://opencode.ai/inference/v1/messages",
														 @"opencode-go": @"https://opencode.ai/inference/go/v1/messages" };
	for (NSString *identifier in endpoints) {
		NFKAnthropicBackend *backend = [NFKAnthropicBackend backendForProvider:[NFKRemoteProvider providerWithIdentifier:identifier]
																		apiKey:@"k" modelName:@"claude-haiku-5-5"];
		XCTAssertEqualObjects(backend.endpointURL.absoluteString, endpoints[identifier], @"%@", identifier);
		XCTAssertFalse(backend.authorizesWithBearerToken, @"%@ takes x-api-key", identifier);
	}
	NFKAnthropicBackend *served = [NFKAnthropicBackend backendForProvider:NFKRemoteProvider.inferKit apiKey:nil modelName:@"m"];
	XCTAssertEqualObjects(served.endpointURL.path, @"/v1/messages");
	for (NSString *identifier in @[ @"openai", @"gemini", @"mistral", @"typesafe", @"ollama" ]) {
		XCTAssertNil([NFKAnthropicBackend backendForProvider:[NFKRemoteProvider providerWithIdentifier:identifier] apiKey:@"k" modelName:@"m"],
					 @"%@ serves no Messages route", identifier);
	}
	NFKAnthropicBackend *claude = (NFKAnthropicBackend *)[NFKRemoteProvider backendForProvider:NFKRemoteProvider.openCodeZen
																						apiKey:@"k" modelName:@"claude-opus-5-5"];
	XCTAssertFalse(claude.authorizesWithBearerToken);
}

// The run, the Models API lookup a run without a limit makes first, and count_tokens all carry the key
// the same way.
- (void)testABearerKeyTravelsInTheAuthorizationHeaderOnTheRunTheLookupAndTheCount
{
	self.anthropic.endpointURL = [NSURL URLWithString:@"https://api.meta.ai/v1/messages"];
	self.anthropic.modelName = @"muse-spark-1.3";
	self.anthropic.authorizesWithBearerToken = YES;
	self.anthropic.stagedData = [@"{\"content\":[{\"type\":\"text\",\"text\":\"Paris\"}],\"input_tokens\":14}" dataUsingEncoding:NSUTF8StringEncoding];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }];
	XCTAssertEqualObjects([self.anthropic runInferenceForRequest:request error:NULL].text, @"Paris");
	XCTAssertEqualObjects([self.anthropic tokenCountForRequest:request error:NULL], @14);

	XCTAssertEqual(self.anthropic.requests.count, 3);
	NSArray<NSString *> *expected = @[ @"GET https://api.meta.ai/v1/models/muse-spark-1.3",
									   @"POST https://api.meta.ai/v1/messages",
									   @"POST https://api.meta.ai/v1/messages/count_tokens" ];
	for (NSUInteger index = 0; index < self.anthropic.requests.count; index++) {
		NSURLRequest *sent = self.anthropic.requests[index];
		NSString *line = [NSString stringWithFormat:@"%@ %@", sent.HTTPMethod, sent.URL.absoluteString];
		XCTAssertEqualObjects(line, expected[index]);
		XCTAssertEqualObjects(sent.allHTTPHeaderFields[@"Authorization"], @"Bearer a-key", @"%@", line);
		XCTAssertNil(sent.allHTTPHeaderFields[@"x-api-key"], @"%@", line);
		XCTAssertGreaterThan([sent.allHTTPHeaderFields[@"anthropic-version"] length], 0, @"the route accepts the version header");
	}
	XCTAssertEqualObjects([self.anthropic decodedRequestBody][@"model"], @"muse-spark-1.3");
	XCTAssertNil([self.anthropic decodedRequestBody][@"max_tokens"], @"count_tokens takes no max_tokens");
	NSDictionary *run = [NSJSONSerialization JSONObjectWithData:self.anthropic.requests[1].HTTPBody options:0 error:NULL];
	XCTAssertEqualObjects(run[@"max_tokens"], @1024, @"Meta's Models API states no output limit, so the run sends the fallback");
}

#pragma mark Anthropic's wire format

- (void)testTheKeyTravelsInTheAnthropicHeaderNotAsABearerToken
{
	self.anthropic.stagedData = [@"{\"content\":[]}" dataUsingEncoding:NSUTF8StringEncoding];
	[self.anthropic runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }]
									 error:NULL];

	NSDictionary *headers = self.anthropic.lastRequest.allHTTPHeaderFields;
	XCTAssertEqualObjects(headers[@"x-api-key"], @"a-key");
	XCTAssertNil(headers[@"Authorization"], @"Anthropic does not take a Bearer token");
	XCTAssertGreaterThan([headers[@"anthropic-version"] length], 0, @"the version header is required");
}

/*! The stop reason becomes the finish reason, and the forced tool that carries a structured reply is not a
	tool call. */
- (void)testAnthropicsStopReasonIsTheFinishReason
{
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }];
	self.anthropic.stagedData = [@"{\"content\":[{\"type\":\"text\",\"text\":\"Once\"}],\"stop_reason\":\"max_tokens\"}" dataUsingEncoding:NSUTF8StringEncoding];
	XCTAssertEqualObjects([[self.anthropic runInferenceForRequest:request error:NULL] outputForKey:NFKOutputFinishReason], NFKFinishReasonLength);
	self.anthropic.stagedData = [(@"{\"content\":[{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"structured_output\",\"input\":{\"a\":1}}],"
								  "\"stop_reason\":\"tool_use\"}") dataUsingEncoding:NSUTF8StringEncoding];
	NFKInferenceRequest *structured = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }
																  parameters:@{ NFKParameterJSONSchema: @{ @"type": @"object" } }];
	NFKInferenceResult *result = [self.anthropic runInferenceForRequest:structured error:NULL];
	XCTAssertEqualObjects(result.structured, @{ @"a": @1 });
	XCTAssertEqualObjects([result outputForKey:NFKOutputFinishReason], NFKFinishReasonStop);
}

- (void)testMaxTokensIsAlwaysSentBecauseTheAPIRequiresIt
{
	self.anthropic.stagedData = [@"{\"content\":[]}" dataUsingEncoding:NSUTF8StringEncoding];
	[self.anthropic runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }]
									 error:NULL];
	XCTAssertNotNil([self.anthropic decodedRequestBody][@"max_tokens"]);

	NFKInferenceRequest *bounded = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }
															  parameters:@{ NFKParameterMaxTokens: @64 }
														  outputModality:NFKModalityText];
	[self.anthropic runInferenceForRequest:bounded error:NULL];
	XCTAssertEqualObjects([self.anthropic decodedRequestBody][@"max_tokens"], @64);
}

// The Messages API names these itself, so the core keys reach a model that takes sampling rather
// than being dropped.
- (void)testTheSamplingKeysReachTheMessagesAPI
{
	self.anthropic.modelName = @"claude-sonnet-4-6";
	self.anthropic.stagedData = [@"{\"content\":[]}" dataUsingEncoding:NSUTF8StringEncoding];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }
															   parameters:@{ NFKParameterTopP: @0.9,
																			 NFKParameterTopK: @40,
																			 NFKParameterStopSequences: @[ @"END" ] }];
	[self.anthropic runInferenceForRequest:request error:NULL];

	NSDictionary *body = [self.anthropic decodedRequestBody];
	XCTAssertEqualObjects(body[@"top_p"], @0.9);
	XCTAssertEqualObjects(body[@"top_k"], @40);
	XCTAssertEqualObjects(body[@"stop_sequences"], (@[ @"END" ]));
}

// A system turn is a top-level field here, not a message with a role, so a caller can write the same
// request for Anthropic as for an OpenAI-compatible provider.
- (void)testASystemMessageIsLiftedOutOfTheConversation
{
	self.anthropic.stagedData = [@"{\"content\":[]}" dataUsingEncoding:NSUTF8StringEncoding];
	NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputMessages: @[
		@{ @"role": @"system", @"content": @"be brief" },
		@{ @"role": @"user", @"content": @"hello" },
	] }];
	[self.anthropic runInferenceForRequest:request error:NULL];

	NSDictionary *body = [self.anthropic decodedRequestBody];
	XCTAssertEqualObjects(body[@"system"], @"be brief");
	XCTAssertEqual([body[@"messages"] count], 1, @"the system turn leaves the conversation");
	XCTAssertEqualObjects(body[@"messages"][0][@"role"], @"user");
}

- (void)testTextBlocksAreJoinedIntoTheTextOutput
{
	self.anthropic.stagedData = [@"{\"content\":[{\"type\":\"text\",\"text\":\"Hello\"},"
								  "{\"type\":\"thinking\",\"thinking\":\"ignored\"},"
								  "{\"type\":\"text\",\"text\":\", world\"}]}"
								 dataUsingEncoding:NSUTF8StringEncoding];
	NFKInferenceResult *result = [self.anthropic runInferenceForRequest:
								  [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }]
																  error:NULL];
	XCTAssertEqualObjects([result outputForKey:NFKRemoteBackendTextKey], @"Hello, world",
						  @"only text blocks are joined");
}

- (void)testAFailingStatusCodeBecomesAnError
{
	self.anthropic.stagedStatusCode = 401;
	self.anthropic.stagedData = [@"{\"error\":\"bad key\"}" dataUsingEncoding:NSUTF8StringEncoding];
	NSError *error = nil;
	XCTAssertNil([self.anthropic runInferenceForRequest:
				  [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }] error:&error]);
	XCTAssertNotNil(error);
	XCTAssertEqual(error.code, kNFKError_InferenceBackendFailure);

	self.anthropic.stagedStatusCode = 429;
	XCTAssertNil([self.anthropic runInferenceForRequest:
				  [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }] error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceRateLimited);
}

// The model itself may decline; the Messages API says so with a stop reason on a successful reply.
- (void)testARefusalStopReasonIsARefusal
{
	self.anthropic.stagedData = [@"{\"content\":[],\"stop_reason\":\"refusal\"}" dataUsingEncoding:NSUTF8StringEncoding];
	NSError *error = nil;
	XCTAssertNil([self.anthropic runInferenceForRequest:
				  [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }] error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceRefused);
}

// The reply is discarded whole: a tool call that precedes the mismatch is not one to run.
- (void)testAReplyThatMissesItsSchemaIsAFailureAndNotARefusal
{
	self.anthropic.stagedData = [@"{\"content\":[{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"pay\",\"input\":{\"amount\":5}},"
								 "{\"type\":\"text\",\"text\":\"{\\\"answer\\\":4\"}],\"stop_reason\":\"schema_enforcement_failed\"}"
								 dataUsingEncoding:NSUTF8StringEncoding];
	NSError *error = nil;
	XCTAssertNil([self.anthropic runInferenceForRequest:
				  [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }] error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceBackendFailure, @"the request is valid, so a retry can succeed");
	XCTAssertTrue([error.localizedDescription containsString:@"schema_enforcement_failed"], @"%@", error);
}

- (void)testAnEmptyRequestIsRejected
{
	NSError *error = nil;
	XCTAssertNil([self.anthropic runInferenceForRequest:
				  [NFKInferenceRequest requestWithInputs:@{}] error:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceMissingInput);
}

- (void)testTheBackendIsNotReadyWithoutAModel
{
	NFKAnthropicBackend *backend = [NFKAnthropicBackend backendWithEndpointURL:nil];
	XCTAssertFalse(backend.isReady, @"the API requires a model name");
	backend.modelName = @"m";
	XCTAssertTrue(backend.isReady, @"the endpoint defaults to Anthropic's own");
}

#pragma mark Discovery

// The order the discovery calls probe in is the order they answer in, so the same machine gives the
// same answer twice.
- (void)testTheLocalPresetsAreWhatDiscoveryProbes
{
	NSArray<NSString *> *identifiers = [NFKRemoteProvider.localProviders valueForKey:@"identifier"];
	NSArray<NSString *> *expected = @[ @"ollama", @"lmstudio", @"llamacpp", @"vllm", @"inferkit" ];
	XCTAssertEqualObjects(identifiers, expected);
	for (NFKRemoteProvider *provider in NFKRemoteProvider.localProviders) {
		XCTAssertFalse(provider.requiresAPIKey, @"%@ is local", provider.identifier);
	}
}

- (void)testNothingListeningLeavesTheDiscoveryEmpty
{
	NSArray<NFKRemoteProvider *> *dead = @[ NFKProviderOnPort(NFKRemoteProvider.ollama, NFKDeadPort),
											NFKProviderOnPort(NFKRemoteProvider.lmStudio, NFKDeadPort) ];
	XCTAssertEqualObjects([NFKRemoteProvider availableProvidersAmong:dead timeout:2.0], @[]);
	XCTAssertNil([NFKRemoteProvider firstAvailableProviderAmong:dead timeout:2.0]);

	XCTAssertEqualObjects([NFKRemoteProvider availableProvidersAmong:@[] timeout:2.0], @[]);
	XCTAssertNil([NFKRemoteProvider firstAvailableProviderAmong:@[] timeout:2.0]);
}

// The point of the whole call: the caller names no runner, and the one that is up is found. The
// server here is a real socket, so this measures the probe rather than a stubbed answer.
- (void)testDiscoveryFindsTheServerThatIsListening
{
	NFKLoopbackServer *server = [NFKLoopbackServer startedServer];
	XCTAssertNotNil(server, @"the test could not bind a loopback port");
	[self addTeardownBlock:^{ [server stop]; }];

	NSArray<NFKRemoteProvider *> *providers = @[ NFKProviderOnPort(NFKRemoteProvider.ollama, NFKDeadPort),
												 NFKProviderOnPort(NFKRemoteProvider.lmStudio, NFKDeadPort),
												 NFKProviderOnPort(NFKRemoteProvider.llamaCpp, server.port),
												 NFKProviderOnPort(NFKRemoteProvider.vLLM, NFKDeadPort) ];

	NSArray<NFKRemoteProvider *> *available = [NFKRemoteProvider availableProvidersAmong:providers timeout:2.0];
	XCTAssertEqual(available.count, 1u);
	XCTAssertEqualObjects(available.firstObject.identifier, @"llamacpp");

	NFKRemoteProvider *first = [NFKRemoteProvider firstAvailableProviderAmong:providers timeout:2.0];
	XCTAssertEqualObjects(first.identifier, @"llamacpp");
	XCTAssertEqual(first.baseURL.port.unsignedIntegerValue, (NSUInteger)server.port);
}

// Two servers running is the case a caller cannot resolve alone. The answer is the earlier one in
// the list, and the full list is there for a picker.
- (void)testTheEarlierServerInTheListWins
{
	NFKLoopbackServer *ollama = [NFKLoopbackServer startedServer];
	NFKLoopbackServer *studio = [NFKLoopbackServer startedServer];
	XCTAssertNotNil(ollama);
	XCTAssertNotNil(studio);
	[self addTeardownBlock:^{ [ollama stop]; [studio stop]; }];

	NSArray<NFKRemoteProvider *> *providers = @[ NFKProviderOnPort(NFKRemoteProvider.ollama, ollama.port),
												 NFKProviderOnPort(NFKRemoteProvider.lmStudio, studio.port) ];
	NSArray<NSString *> *available = [[NFKRemoteProvider availableProvidersAmong:providers timeout:2.0]
									  valueForKey:@"identifier"];
	NSArray<NSString *> *expected = @[ @"ollama", @"lmstudio" ];
	XCTAssertEqualObjects(available, expected);
	XCTAssertEqualObjects([NFKRemoteProvider firstAvailableProviderAmong:providers timeout:2.0].identifier,
						  @"ollama");
}

- (void)testAProviderReportsWhetherItAnswers
{
	NFKLoopbackServer *server = [NFKLoopbackServer startedServer];
	XCTAssertNotNil(server);
	[self addTeardownBlock:^{ [server stop]; }];

	NSError *error = nil;
	XCTAssertTrue([NFKProviderOnPort(NFKRemoteProvider.ollama, server.port) isReachableWithAPIKey:nil
																						  timeout:2.0
																							error:&error]);
	XCTAssertNil(error);
	XCTAssertFalse([NFKProviderOnPort(NFKRemoteProvider.ollama, NFKDeadPort) isReachableWithAPIKey:nil
																						   timeout:2.0
																							 error:&error]);
	XCTAssertEqual(error.code, kNFKError_RemoteUnreachable);
}

// The local ports of this machine, whatever is running on them: the assertion is the shape of the
// answer, since a developer's Ollama may or may not be up.
- (void)testTheAsynchronousDiscoveryAnswersOffTheCallingThread
{
	XCTestExpectation *listed = [self expectationWithDescription:@"the local servers are listed"];
	[NFKRemoteProvider availableLocalProvidersWithCompletionHandler:^(NSArray<NFKRemoteProvider *> *providers) {
		XCTAssertFalse(NSThread.isMainThread, @"the probes run off the calling thread");
		for (NFKRemoteProvider *provider in providers) {
			XCTAssertNotNil([NFKRemoteProvider providerWithIdentifier:provider.identifier]);
			XCTAssertFalse(provider.requiresAPIKey);
		}
		[listed fulfill];
	}];
	[self waitForExpectationsWithTimeout:30.0 handler:nil];
}

// The one-call path: a backend on whichever runner is up, with no runner named. Nothing may be
// running here, which is the nil answer. Measured with Ollama running: both calls answer ollama.
- (void)testTheLocalBackendComesFromARunningRunner
{
	NFKRemoteProvider *running = NFKRemoteProvider.firstAvailableLocalProvider;
	id<NFKInferenceBackend> backend = [NFKRemoteProvider backendForFirstAvailableLocalProviderWithModelName:@"a-model"];
	if (running == nil) {
		XCTAssertNil(backend, @"no runner is up on this machine");
		return;
	}
	XCTAssertTrue([NFKRemoteProvider.localProviders containsObject:running], @"a provider compares by value");
	XCTAssertEqualObjects([(NFKRemoteBackend *)backend endpointURL], running.endpointURL);
	XCTAssertTrue(backend.isReady);
}

// A discovered provider is a fresh instance, and so is every preset getter's answer, so the
// comparison a caller writes has to be by value.
- (void)testProvidersCompareByValue
{
	XCTAssertEqualObjects(NFKRemoteProvider.ollama, NFKRemoteProvider.ollama);
	XCTAssertEqual([NSSet setWithArray:(@[ NFKRemoteProvider.ollama, NFKRemoteProvider.ollama ])].count, 1u);
	XCTAssertNotEqualObjects(NFKRemoteProvider.ollama, NFKRemoteProvider.lmStudio);
	XCTAssertNotEqualObjects(NFKProviderOnPort(NFKRemoteProvider.ollama, NFKDeadPort), NFKRemoteProvider.ollama,
							 @"another address is another endpoint");
}

#pragma mark A live local server

// Runs only when a local OpenAI-compatible server is actually listening. This is the one test that
// exercises the whole path — request shaping, transport, and response parsing — against a real
// implementation rather than a stub. Set INFERKIT_LIVE_LOCAL_MODEL to the model to ask for.
- (void)testALocalServerAnswersWhenOneIsRunning
{
	NSDictionary *environment = NSProcessInfo.processInfo.environment;
	NSString *model = environment[@"INFERKIT_LIVE_LOCAL_MODEL"];
	if (model.length == 0) {
		XCTSkip("set INFERKIT_LIVE_LOCAL_MODEL (and run a local server) to exercise the live path");
	}
	NSString *identifier = environment[@"INFERKIT_LIVE_LOCAL_PROVIDER"] ?: @"ollama";
	NFKRemoteProvider *provider = [NFKRemoteProvider providerWithIdentifier:identifier];
	XCTAssertNotNil(provider, @"unknown provider %@", identifier);

	id<NFKInferenceBackend> backend = [NFKRemoteProvider backendForProvider:provider
																	 apiKey:nil
																  modelName:model];
	NFKInferenceRequest *request =
		[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Reply with exactly: OK" }
									parameters:@{ NFKParameterMaxTokens: @16 }
								outputModality:NFKModalityText];
	NSError *error = nil;
	NFKInferenceResult *result = [backend runInferenceForRequest:request error:&error];
	XCTAssertNotNil(result, @"%@", error.localizedDescription);
	XCTAssertGreaterThan([[result outputForKey:NFKRemoteBackendTextKey] length], 0);
}

#pragma mark Live OpenCode

// Runs only with INFERKIT_OPENCODE_API_KEY set. Lists both gateways, then asks one free model per
// routed protocol on Zen, so the shipped routes are checked against the service. Free models change,
// so each is picked from the live list.
- (void)testOpenCodeAnswersOnEachRoutedProtocol
{
	NSString *key = NSProcessInfo.processInfo.environment[@"INFERKIT_OPENCODE_API_KEY"];
	if (key.length == 0) {
		XCTSkip("set INFERKIT_OPENCODE_API_KEY to exercise the live path");
	}
	NSError *error = nil;
	NSArray<NFKRemoteModel *> *goModels = [NFKRemoteProvider.openCodeGo modelsWithAPIKey:key error:&error];
	XCTAssertGreaterThan(goModels.count, 0u, @"%@", error.localizedDescription);

	NFKRemoteProvider *zen = NFKRemoteProvider.openCodeZen;
	NSArray<NFKRemoteModel *> *zenModels = [zen modelsWithAPIKey:key error:&error];
	XCTAssertGreaterThan(zenModels.count, 0u, @"%@", error.localizedDescription);
	NSMutableSet<NSNumber *> *asked = [NSMutableSet set];
	for (NFKRemoteModel *model in zenModels) {
		NFKRemoteAPIStyle style = [zen apiStyleForModelName:model.identifier];
		BOOL textStyle = style == NFKRemoteAPIStyleOpenAIChat || style == NFKRemoteAPIStyleOpenAIResponses ||
						 style == NFKRemoteAPIStyleAnthropicMessages || style == NFKRemoteAPIStyleGeminiGenerateContent;
		if (![model.identifier hasSuffix:@"-free"] || !textStyle || [asked containsObject:@(style)]) {
			continue;
		}
		[asked addObject:@(style)];
		id<NFKInferenceBackend> backend = [NFKRemoteProvider backendForProvider:zen apiKey:key modelName:model.identifier];
		NFKInferenceRequest *request =
			[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Reply with exactly: OK" }
										parameters:@{ NFKParameterMaxTokens: @256 }
									outputModality:NFKModalityText];
		NFKInferenceResult *result = [backend runInferenceForRequest:request error:&error];
		XCTAssertNotNil(result, @"%@: %@", model.identifier, error.localizedDescription);
		XCTAssertGreaterThan([[result outputForKey:NFKOutputText] length], 0, @"%@", model.identifier);
	}
	XCTAssertTrue([asked containsObject:@(NFKRemoteAPIStyleOpenAIChat)], @"no free chat model was listed");
}

@end
