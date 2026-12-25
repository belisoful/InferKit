//
//  NFKWebRTCSessionTests.m
//  InferKitTests
//
//  GPT-Live over WebRTC against a stand-in library: classes with libwebrtc's names after a prefix of the
//  tests' own, found the way a real build is. They record what the session asks of them and exchange
//  audio through the session's audio device.
//

#import <XCTest/XCTest.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreVideo/CoreVideo.h>
#import <objc/runtime.h>
#import <InferKit/NFKErrors.h>
#import <InferKit/NFKImageCoding.h>
#import <InferKit/NFKRealtimeSession.h>
#import <InferKit/NFKRemoteProvider.h>
#import <InferKit/NFKWebRTCRuntime.h>
#import "NFKStubHubProtocol.h"

typedef OSStatus (^NFKStandInPlayout)(UInt32 *, const AudioTimeStamp *, NSInteger, UInt32, AudioBufferList *);
typedef OSStatus (^NFKStandInRecord)(UInt32 *, const AudioTimeStamp *, NSInteger, UInt32, const AudioBufferList *, void *, id);

/*! The selectors of RTCAudioDevice the stand-in calls. */
@protocol NFKStandInAudioDevice <NSObject>
@property (nonatomic, readonly) double deviceInputSampleRate;
@property (nonatomic, readonly) double deviceOutputSampleRate;
@property (nonatomic, readonly) NSInteger inputNumberOfChannels;
@property (nonatomic, readonly) NSInteger outputNumberOfChannels;
@property (nonatomic, readonly) BOOL isPlaying;
@property (nonatomic, readonly) BOOL isRecording;
- (BOOL)initializeWithDelegate:(id)delegate;
- (BOOL)initializePlayout;
- (BOOL)startPlayout;
- (BOOL)stopPlayout;
- (BOOL)initializeRecording;
- (BOOL)startRecording;
- (BOOL)stopRecording;
- (BOOL)terminateDevice;
@end

#pragma mark - Stand-in library

@interface NFKStandInRTCSessionDescription : NSObject
@property (nonatomic, assign) NSInteger type;
@property (nonatomic, copy) NSString *sdp;
- (instancetype)initWithType:(NSInteger)type sdp:(NSString *)sdp;
@end
@implementation NFKStandInRTCSessionDescription
- (instancetype)initWithType:(NSInteger)type sdp:(NSString *)sdp
{
	self = [super init];
	_type = type;
	_sdp = [sdp copy];
	return self;
}
@end

@interface NFKStandInRTCDataBuffer : NSObject
@property (nonatomic, strong) NSData *data;
@property (nonatomic, assign) BOOL isBinary;
- (instancetype)initWithData:(NSData *)data isBinary:(BOOL)isBinary;
@end
@implementation NFKStandInRTCDataBuffer
- (instancetype)initWithData:(NSData *)data isBinary:(BOOL)isBinary
{
	self = [super init];
	_data = data;
	_isBinary = isBinary;
	return self;
}
@end

@interface NFKStandInRTCDataChannelConfiguration : NSObject
@end
@implementation NFKStandInRTCDataChannelConfiguration
@end

@interface NFKStandInRTCDataChannel : NSObject
@property (nonatomic, weak) id delegate;
@property (atomic, assign) NSInteger readyState;
@property (nonatomic, copy) NSString *label;
@property (nonatomic, strong) NSMutableArray<NSDictionary *> *sent;
@property (atomic, copy) void (^sentHandler)(NSDictionary *event);
- (BOOL)sendData:(NFKStandInRTCDataBuffer *)buffer;
- (void)close;
- (void)push:(NSString *)json;
@end
@interface NSObject (NFKStandInDelegates)
- (void)dataChannel:(id)channel didReceiveMessageWithBuffer:(id)buffer;
- (void)dataChannelDidChangeState:(id)channel;
- (void)peerConnection:(id)peer didChangeIceGatheringState:(NSInteger)state;
- (void)peerConnection:(id)peer didChangeConnectionState:(NSInteger)state;
@end
@implementation NFKStandInRTCDataChannel
- (BOOL)sendData:(NFKStandInRTCDataBuffer *)buffer
{
	NSDictionary *event = [NSJSONSerialization JSONObjectWithData:buffer.data options:0 error:NULL];
	@synchronized (self) {
		[self.sent addObject:event];
	}
	if (self.sentHandler != nil) {
		self.sentHandler(event);
	}
	return YES;
}
- (NSArray<NSString *> *)sentTypes
{
	@synchronized (self) {
		return [self.sent valueForKey:@"type"];
	}
}
- (void)close
{
	self.readyState = 3;
}
- (void)push:(NSString *)json
{
	NSData *data = [json dataUsingEncoding:NSUTF8StringEncoding];
	[self.delegate dataChannel:self didReceiveMessageWithBuffer:[[NFKStandInRTCDataBuffer alloc] initWithData:data isBinary:NO]];
}
@end

@interface NFKStandInRTCMediaConstraints : NSObject
@property (nonatomic, copy) NSDictionary *mandatory;
- (instancetype)initWithMandatoryConstraints:(NSDictionary *)mandatory optionalConstraints:(NSDictionary *)optional;
@end
@implementation NFKStandInRTCMediaConstraints
- (instancetype)initWithMandatoryConstraints:(NSDictionary *)mandatory optionalConstraints:(NSDictionary *)optional
{
	self = [super init];
	_mandatory = [mandatory copy];
	return self;
}
@end

@interface NFKStandInRTCConfiguration : NSObject
@property (nonatomic, copy) NSArray *iceServers;
@property (nonatomic, assign) NSInteger sdpSemantics;
@end
@implementation NFKStandInRTCConfiguration
@end

@interface NFKStandInRTCRtpCodecCapability : NSObject
@property (nonatomic, copy) NSString *name;
@end
@implementation NFKStandInRTCRtpCodecCapability
@end

@interface NFKStandInRTCRtpCapabilities : NSObject
@property (nonatomic, copy) NSArray *codecs;
@end
@implementation NFKStandInRTCRtpCapabilities
@end

@interface NFKStandInRTCRtpTransceiverInit : NSObject
@property (nonatomic, assign) NSInteger direction;
@end
@implementation NFKStandInRTCRtpTransceiverInit
@end

@interface NFKStandInRTCRtpTransceiver : NSObject
@property (nonatomic, assign) NSInteger direction;
@property (nonatomic, copy) NSArray *preferences;
- (BOOL)setCodecPreferences:(NSArray *)codecs error:(NSError **)outError;
@end
@implementation NFKStandInRTCRtpTransceiver
- (BOOL)setCodecPreferences:(NSArray *)codecs error:(NSError **)outError
{
	self.preferences = codecs;
	return YES;
}
@end

@interface NFKStandInRTCCVPixelBuffer : NSObject
@property (nonatomic, strong) id pixelBuffer;
- (instancetype)initWithPixelBuffer:(CVPixelBufferRef)pixelBuffer;
@end
@implementation NFKStandInRTCCVPixelBuffer
- (instancetype)initWithPixelBuffer:(CVPixelBufferRef)pixelBuffer
{
	self = [super init];
	_pixelBuffer = (__bridge id)pixelBuffer;
	return self;
}
@end

@interface NFKStandInRTCVideoFrame : NSObject
@property (nonatomic, strong) NFKStandInRTCCVPixelBuffer *buffer;
@property (nonatomic, assign) int64_t timeStampNs;
- (instancetype)initWithBuffer:(id)buffer rotation:(NSInteger)rotation timeStampNs:(int64_t)timeStampNs;
@end
@implementation NFKStandInRTCVideoFrame
- (instancetype)initWithBuffer:(id)buffer rotation:(NSInteger)rotation timeStampNs:(int64_t)timeStampNs
{
	self = [super init];
	_buffer = buffer;
	_timeStampNs = timeStampNs;
	return self;
}
@end

@interface NFKStandInRTCVideoCapturer : NSObject
- (instancetype)initWithDelegate:(id)delegate;
@end
@implementation NFKStandInRTCVideoCapturer
- (instancetype)initWithDelegate:(id)delegate
{
	return [super init];
}
@end

@interface NFKStandInRTCVideoSource : NSObject
@property (nonatomic, strong) NSMutableArray<NFKStandInRTCVideoFrame *> *frames;
- (void)capturer:(id)capturer didCaptureVideoFrame:(id)frame;
@end
@implementation NFKStandInRTCVideoSource
- (void)capturer:(id)capturer didCaptureVideoFrame:(id)frame
{
	@synchronized (self) {
		[self.frames addObject:frame];
	}
}
- (NSArray<NFKStandInRTCVideoFrame *> *)capturedFrames
{
	@synchronized (self) {
		return [self.frames copy];
	}
}
@end

@interface NFKStandInRTCDefaultVideoEncoderFactory : NSObject
@end
@implementation NFKStandInRTCDefaultVideoEncoderFactory
@end
@interface NFKStandInRTCDefaultVideoDecoderFactory : NSObject
@end
@implementation NFKStandInRTCDefaultVideoDecoderFactory
@end

@interface NFKStandInRTCPeerConnection : NSObject
@property (nonatomic, weak) id delegate;
@property (nonatomic, strong) NFKStandInRTCConfiguration *configuration;
@property (nonatomic, strong) NFKStandInRTCSessionDescription *localDescription;
@property (nonatomic, strong) NFKStandInRTCSessionDescription *remoteDescription;
@property (atomic, assign) NSInteger iceGatheringState;
@property (nonatomic, strong) NSMutableArray *tracks;
@property (nonatomic, strong) NFKStandInRTCRtpTransceiver *videoTransceiver;
@property (nonatomic, strong) NFKStandInRTCDataChannel *channel;
@property (atomic, assign) BOOL closed;
@property (atomic, copy) dispatch_block_t closedHandler;
@end

@interface NFKStandInRTCPeerConnectionFactory : NSObject
@property (nonatomic, strong) id<NFKStandInAudioDevice> audioDevice;
@property (nonatomic, strong) NFKStandInRTCMediaConstraints *audioConstraints;
@property (nonatomic, strong) NFKStandInRTCVideoSource *videoSource;
@property (nonatomic, strong) NFKStandInRTCPeerConnection *peer;
/*! What the session recorded, once audio is moving. */
@property (nonatomic, strong) NSMutableData *recorded;
/*! Interruptions the device announced, one per direction each time its thread starts. */
@property (atomic, assign) NSUInteger interruptions;
/*! The sample value played to the session. */
@property (atomic, assign) int16_t playedSample;
@property (nonatomic, readonly, copy) NFKStandInRecord deliverRecordedData;
@property (nonatomic, readonly, copy) NFKStandInPlayout getPlayoutData;
/*! The factory a session made last, and how the next one behaves. */
@property (class, atomic, weak) NFKStandInRTCPeerConnectionFactory *latest;
@property (class, atomic, copy) NSArray<NSString *> *codecNames;
@property (class, atomic, copy, nullable) dispatch_block_t answeredHandler;
@property (class, atomic, assign) BOOL refusesAnswer;
- (void)stopAudio;
@end

@implementation NFKStandInRTCPeerConnection

- (id)addTrack:(id)track streamIds:(NSArray *)streamIds
{
	[self.tracks addObject:track];
	return track;
}
- (id)addTransceiverWithTrack:(id)track init:(NFKStandInRTCRtpTransceiverInit *)settings
{
	[self.tracks addObject:track];
	self.videoTransceiver = [[NFKStandInRTCRtpTransceiver alloc] init];
	self.videoTransceiver.direction = settings.direction;
	return self.videoTransceiver;
}
- (id)dataChannelForLabel:(NSString *)label configuration:(id)configuration
{
	self.channel = [[NFKStandInRTCDataChannel alloc] init];
	self.channel.label = label;
	self.channel.sent = [NSMutableArray array];
	return self.channel;
}
- (void)offerForConstraints:(id)constraints completionHandler:(void (^)(id, NSError *))handler
{
	// The offer names what was added before it, as a real one does.
	NSString *sdp = [NSString stringWithFormat:@"offer:%@:%@", [self.tracks componentsJoinedByString:@","], self.channel.label];
	handler([[NFKStandInRTCSessionDescription alloc] initWithType:0 sdp:sdp], nil);
}
- (void)setLocalDescription:(NFKStandInRTCSessionDescription *)description completionHandler:(void (^)(NSError *))handler
{
	self.localDescription = description;
	handler(nil);
	dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
		self.localDescription = [[NFKStandInRTCSessionDescription alloc] initWithType:0 sdp:[description.sdp stringByAppendingString:@":candidates"]];
		self.iceGatheringState = 2;
		[self.delegate peerConnection:self didChangeIceGatheringState:2];
	});
}
- (void)setRemoteDescription:(NFKStandInRTCSessionDescription *)description completionHandler:(void (^)(NSError *))handler
{
	if (NFKStandInRTCPeerConnectionFactory.refusesAnswer) {
		handler([NSError errorWithDomain:@"RTC" code:1 userInfo:@{ NSLocalizedDescriptionKey: @"bad answer" }]);
		return;
	}
	self.remoteDescription = description;
	handler(nil);
	self.channel.readyState = 1;
	dispatch_block_t answered = NFKStandInRTCPeerConnectionFactory.answeredHandler;
	if (answered != nil) {
		answered();
	}
}
- (void)close
{
	self.closed = YES;
	if (self.closedHandler != nil) {
		self.closedHandler();
	}
}
@end

static __weak NFKStandInRTCPeerConnectionFactory *NFKStandInLatest = nil;
static NSArray<NSString *> *NFKStandInCodecNames = nil;
static dispatch_block_t NFKStandInAnswered = nil;
static BOOL NFKStandInRefusesAnswer = NO;

@implementation NFKStandInRTCPeerConnectionFactory

+ (NFKStandInRTCPeerConnectionFactory *)latest { @synchronized (self) { return NFKStandInLatest; } }
+ (void)setLatest:(NFKStandInRTCPeerConnectionFactory *)latest { @synchronized (self) { NFKStandInLatest = latest; } }
+ (NSArray<NSString *> *)codecNames { @synchronized (self) { return NFKStandInCodecNames; } }
+ (void)setCodecNames:(NSArray<NSString *> *)codecNames { @synchronized (self) { NFKStandInCodecNames = [codecNames copy]; } }
+ (dispatch_block_t)answeredHandler { @synchronized (self) { return NFKStandInAnswered; } }
+ (void)setAnsweredHandler:(dispatch_block_t)handler { @synchronized (self) { NFKStandInAnswered = [handler copy]; } }
+ (BOOL)refusesAnswer { @synchronized (self) { return NFKStandInRefusesAnswer; } }
+ (void)setRefusesAnswer:(BOOL)refuses { @synchronized (self) { NFKStandInRefusesAnswer = refuses; } }

- (instancetype)initWithEncoderFactory:(id)encoderFactory decoderFactory:(id)decoderFactory audioDevice:(id)audioDevice
{
	self = [super init];
	_audioDevice = audioDevice;
	NSMutableData *recorded = [NSMutableData data];
	_recorded = recorded;
	_deliverRecordedData = ^OSStatus(UInt32 *flags, const AudioTimeStamp *time, NSInteger bus, UInt32 frameCount, const AudioBufferList *input, void *context, id render) {
		@synchronized (recorded) {
			[recorded appendBytes:input->mBuffers[0].mData length:frameCount * sizeof(int16_t)];
		}
		return noErr;
	};
	__weak NFKStandInRTCPeerConnectionFactory *weakSelf = self;
	_getPlayoutData = ^OSStatus(UInt32 *flags, const AudioTimeStamp *time, NSInteger bus, UInt32 frameCount, AudioBufferList *output) {
		int16_t *samples = output->mBuffers[0].mData;
		for (UInt32 index = 0; index < frameCount; index++) {
			samples[index] = weakSelf.playedSample;
		}
		return noErr;
	};
	NFKStandInRTCPeerConnectionFactory.latest = self;
	return self;
}
- (id)audioSourceWithConstraints:(id)constraints
{
	self.audioConstraints = constraints;
	return @"audio-source";
}
- (id)audioTrackWithSource:(id)source trackId:(NSString *)identifier { return identifier; }
- (id)videoSource
{
	if (_videoSource == nil) {
		_videoSource = [[NFKStandInRTCVideoSource alloc] init];
		_videoSource.frames = [NSMutableArray array];
	}
	return _videoSource;
}
- (id)videoTrackWithSource:(id)source trackId:(NSString *)identifier { return identifier; }
- (id)rtpSenderCapabilitiesForKind:(NSString *)kind
{
	NSMutableArray *codecs = [NSMutableArray array];
	for (NSString *name in NFKStandInRTCPeerConnectionFactory.codecNames) {
		NFKStandInRTCRtpCodecCapability *codec = [[NFKStandInRTCRtpCodecCapability alloc] init];
		codec.name = name;
		[codecs addObject:codec];
	}
	NFKStandInRTCRtpCapabilities *capabilities = [[NFKStandInRTCRtpCapabilities alloc] init];
	capabilities.codecs = codecs;
	return capabilities;
}
- (id)peerConnectionWithConfiguration:(id)configuration constraints:(id)constraints delegate:(id)delegate
{
	NFKStandInRTCPeerConnection *peer = [[NFKStandInRTCPeerConnection alloc] init];
	peer.configuration = configuration;
	peer.delegate = delegate;
	peer.tracks = [NSMutableArray array];
	self.peer = peer;
	return peer;
}
- (void)notifyAudioInputInterrupted { self.interruptions += 1; }
- (void)notifyAudioOutputInterrupted { self.interruptions += 1; }
- (void)startAudio
{
	[self.audioDevice initializeWithDelegate:self];
	[self.audioDevice initializeRecording];
	[self.audioDevice startRecording];
	[self.audioDevice initializePlayout];
	[self.audioDevice startPlayout];
}
- (void)stopAudio
{
	[self.audioDevice stopRecording];
	[self.audioDevice stopPlayout];
	[self.audioDevice terminateDevice];
}
- (NSData *)recordedSoFar
{
	@synchronized (self.recorded) {
		return [self.recorded copy];
	}
}
@end

#pragma mark - Tests

static NSString * const NFKLivePath = @"/v1/live/sessions";

@interface NFKWebRTCSessionTests : XCTestCase
@property (nonatomic, strong) NFKRealtimeSession *session;
/*! Kept past the session's own hold on them, so a test reads them after the close. */
@property (nonatomic, strong) NFKStandInRTCPeerConnectionFactory *library;
@property (nonatomic, strong) NFKStandInRTCPeerConnection *peer;
@end

@implementation NFKWebRTCSessionTests

- (void)setUp
{
	[super setUp];
	[NFKStubHubProtocol reset];
	NFKStandInRTCPeerConnectionFactory.codecNames = @[ @"VP8", @"H264", @"rtx", @"H264" ];
	NFKStandInRTCPeerConnectionFactory.refusesAnswer = NO;
	NFKStandInRTCPeerConnectionFactory.answeredHandler = nil;
}

- (void)tearDown
{
	[self.library stopAudio];
	[self.session close];
	self.session = nil;
	self.library = nil;
	self.peer = nil;
	NFKStandInRTCPeerConnectionFactory.answeredHandler = nil;
	[NFKStubHubProtocol reset];
	[super tearDown];
}

- (NFKWebRTCRuntime *)standIn
{
	NSError *error = nil;
	NFKWebRTCRuntime *runtime = [NFKWebRTCRuntime runtimeWithFrameworkURL:nil classPrefix:@"NFKStandInRTC" error:&error];
	XCTAssertNotNil(runtime, @"%@", error);
	return runtime;
}

- (void)answerWithStatus:(NSInteger)status body:(NSString *)body
{
	[NFKStubHubProtocol setResponse:[NFKStubHubResponse responseWithStatus:status body:[body dataUsingEncoding:NSUTF8StringEncoding]] forPath:NFKLivePath];
}

- (NFKRealtimeSession *)makeSession
{
	NSError *error = nil;
	self.session = [NFKRealtimeSession webRTCSessionForProvider:NFKRemoteProvider.openAI apiStyle:NFKRealtimeAPIStyleOpenAILive
														 apiKey:@"k" modelName:@"gpt-live-1.2" runtime:[self standIn] error:&error];
	XCTAssertNotNil(self.session, @"%@", error);
	self.session.endpointURL = [NSURL URLWithString:@"ws://hub.test/v1/live/sessions"];
	self.session.URLSession = [NFKStubHubProtocol session];
	[self answerWithStatus:201 body:@"{\"session\":{\"id\":\"live_1\"},\"transport\":{\"type\":\"webrtc\",\"sdp\":\"answer\"}}"];
	return self.session;
}

- (void)connectAndWaitForTheAnswer
{
	XCTestExpectation *answered = [self expectationWithDescription:@"the answer is set"];
	NFKStandInRTCPeerConnectionFactory.answeredHandler = ^{ [answered fulfill]; };
	[self.session connect];
	[self waitForExpectations:@[ answered ] timeout:10];
	self.library = NFKStandInRTCPeerConnectionFactory.latest;
	self.peer = self.library.peer;
}

/*! Starts the session at the service's word and waits until the handlers have seen it. */
- (void)startSession
{
	XCTestExpectation *started = [self expectationWithDescription:@"started"];
	self.session.textHandler = ^(NSString *text, NFKRealtimeTextKind kind) { [started fulfill]; };
	[self.peer.channel push:@"{\"type\":\"session.started\",\"session\":{\"id\":\"live_1\"}}"];
	[self.peer.channel push:@"{\"type\":\"session.output_transcript.delta\",\"delta\":\"hi\"}"];
	[self waitForExpectations:@[ started ] timeout:10];
	self.session.textHandler = nil;
}

- (NSDictionary *)postedBody
{
	NSURLRequest *request = [NFKStubHubProtocol requestsForPath:NFKLivePath].firstObject;
	NSData *body = request.HTTPBody;
	if (body == nil) {
		NSMutableData *read = [NSMutableData data];
		uint8_t bytes[4096];
		NSInputStream *stream = request.HTTPBodyStream;
		[stream open];
		NSInteger count = 0;
		while ((count = [stream read:bytes maxLength:sizeof(bytes)]) > 0) {
			[read appendBytes:bytes length:(NSUInteger)count];
		}
		[stream close];
		body = read;
	}
	return [NSJSONSerialization JSONObjectWithData:body options:0 error:NULL];
}

- (NSData *)samplesFrom:(int16_t)first count:(NSUInteger)count
{
	NSMutableData *samples = [NSMutableData dataWithLength:count * sizeof(int16_t)];
	int16_t *values = samples.mutableBytes;
	for (NSUInteger index = 0; index < count; index++) {
		values[index] = (int16_t)(first + index);
	}
	return samples;
}

- (id)pixelBuffer
{
	CVPixelBufferRef buffer = NULL;
	CVPixelBufferCreate(NULL, 4, 4, kCVPixelFormatType_32BGRA, NULL, &buffer);
	return CFBridgingRelease(buffer);
}

#pragma mark Finding the library

- (void)testAProcessWithoutTheLibraryGetsNilAndTheReason
{
	NSError *error = nil;
	XCTAssertNil([NFKWebRTCRuntime runtimeWithFrameworkURL:nil classPrefix:@"NFKAbsentRTC" error:&error]);
	XCTAssertEqualObjects(error.domain, NFKInferenceErrorDomain);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceUnsupported);
	XCTAssertTrue([error.localizedDescription containsString:@"NFKAbsentRTCPeerConnectionFactory"], @"%@", error);
	XCTAssertNil([NFKWebRTCRuntime runtimeWithFrameworkURL:nil classPrefix:@"NFKAbsentRTC" error:NULL]);
}

- (void)testAvailabilityFollowsTheLookup
{
	NSError *error = nil;
	NFKWebRTCRuntime *runtime = [NFKWebRTCRuntime availableRuntimeWithError:&error];
	XCTAssertEqual(NFKWebRTCRuntime.isAvailable, runtime != nil);
	XCTAssertEqual(runtime == nil, error != nil);
	NFKRealtimeSession *session = [NFKRealtimeSession webRTCSessionForProvider:NFKRemoteProvider.openAI apiStyle:NFKRealtimeAPIStyleOpenAILive
																		apiKey:@"k" modelName:@"m" runtime:nil error:NULL];
	XCTAssertEqual(session != nil, runtime != nil);
}

/*! Registers a class under prefix for each stand-in class, except that the factory's has no methods. */
- (void)registerBuildWithABareFactoryUnderPrefix:(NSString *)prefix
{
	NSString *standIn = @"NFKStandInRTC";
	unsigned int count = 0;
	const char **names = objc_copyClassNamesForImage(class_getImageName(self.class), &count);
	for (unsigned int index = 0; index < count; index++) {
		NSString *name = @(names[index]);
		if (![name hasPrefix:standIn]) {
			continue;
		}
		NSString *suffix = [name substringFromIndex:standIn.length];
		Class parent = [suffix isEqualToString:@"PeerConnectionFactory"] ? NSObject.class : NSClassFromString(name);
		Class made = objc_allocateClassPair(parent, [prefix stringByAppendingString:suffix].UTF8String, 0);
		if (made != Nil) {
			objc_registerClassPair(made);
		}
	}
	free(names);
}

- (void)testABuildWithoutAClassOrAMethodInferKitCallsIsRefusedByName
{
	NSError *error = nil;
	[self registerBuildWithABareFactoryUnderPrefix:@"NFKOldRTC"];
	XCTAssertNil([NFKWebRTCRuntime runtimeWithFrameworkURL:nil classPrefix:@"NFKOldRTC" error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceUnsupported);
	XCTAssertTrue([error.localizedDescription containsString:@"-[NFKOldRTCPeerConnectionFactory initWithEncoderFactory:decoderFactory:audioDevice:]"], @"%@", error);

	Class lone = objc_allocateClassPair(NSObject.class, "NFKLoneRTCPeerConnectionFactory", 0);
	if (lone != Nil) {
		objc_registerClassPair(lone);
	}
	XCTAssertNil([NFKWebRTCRuntime runtimeWithFrameworkURL:nil classPrefix:@"NFKLoneRTC" error:&error]);
	XCTAssertTrue([error.localizedDescription containsString:@"NFKLoneRTCCVPixelBuffer class"], @"%@", error);
}

- (void)testAFrameworkThatIsAbsentOrHoldsNoLibraryGivesNil
{
	NSError *error = nil;
	NSURL *absent = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
	XCTAssertNil([NFKWebRTCRuntime runtimeWithFrameworkURL:absent classPrefix:nil error:&error]);
	XCTAssertTrue([error.localizedDescription hasPrefix:@"No framework is at"], @"%@", error);
	NSURL *other = [NSBundle bundleForClass:NSString.class].bundleURL;
	XCTAssertNil([NFKWebRTCRuntime runtimeWithFrameworkURL:other classPrefix:@"NFKAbsentRTC" error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceUnsupported);
}

- (void)testABuildIsFoundByItsPrefix
{
	NFKWebRTCRuntime *runtime = [self standIn];
	XCTAssertEqualObjects(runtime.classPrefix, @"NFKStandInRTC");
	XCTAssertEqualObjects(runtime.libraryURL, [NSBundle bundleForClass:self.class].bundleURL);
}

- (void)testOnlyGPTLiveOnOpenAIConnectsOverWebRTC
{
	NSError *error = nil;
	XCTAssertNil([NFKRealtimeSession webRTCSessionForProvider:NFKRemoteProvider.openAI apiStyle:NFKRealtimeAPIStyleOpenAIConversation
													   apiKey:@"k" modelName:@"m" runtime:[self standIn] error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceUnsupported);
	error = nil;
	XCTAssertNil([NFKRealtimeSession webRTCSessionForProvider:NFKRemoteProvider.xAI apiStyle:NFKRealtimeAPIStyleOpenAILive
													   apiKey:@"k" modelName:@"m" runtime:[self standIn] error:&error]);
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceUnsupported);
	XCTAssertNil([NFKRealtimeSession sessionForProvider:NFKRemoteProvider.openAI apiStyle:NFKRealtimeAPIStyleOpenAILive apiKey:@"k" modelName:@"m"].webRTCRuntime);
}

#pragma mark Connecting

- (void)testConnectPostsTheWholeOfferWithTheConfigurationAndTakesTheAnswer
{
	NFKRealtimeSession *session = [self makeSession];
	session.voice = @"marin";
	session.instructions = @"Be brief.";
	session.extraConfiguration = @{ @"speech_eagerness": @"low" };
	[self connectAndWaitForTheAnswer];

	NSURLRequest *request = [NFKStubHubProtocol requestsForPath:NFKLivePath].firstObject;
	XCTAssertEqualObjects(request.HTTPMethod, @"POST");
	XCTAssertEqualObjects(request.URL.absoluteString, @"http://hub.test/v1/live/sessions");
	XCTAssertEqualObjects([request valueForHTTPHeaderField:@"Authorization"], @"Bearer k");
	XCTAssertEqualObjects([request valueForHTTPHeaderField:@"Content-Type"], @"application/json");
	NSDictionary *body = [self postedBody];
	XCTAssertEqualObjects(body[@"session"], (@{ @"model": @"gpt-live-1.2", @"instructions": @"Be brief.",
												@"audio": @{ @"output": @{ @"voice": @"marin" } }, @"speech_eagerness": @"low" }));
	XCTAssertEqualObjects(body[@"transport"], (@{ @"type": @"webrtc", @"sdp": @"offer:audio,video:oai-events:candidates" }));

	XCTAssertEqualObjects(self.peer.remoteDescription.sdp, @"answer");
	XCTAssertEqual(self.peer.remoteDescription.type, 2);
	XCTAssertEqual(self.peer.configuration.sdpSemantics, 1);
	XCTAssertEqual(self.peer.videoTransceiver.direction, 1);
	XCTAssertEqualObjects([self.peer.videoTransceiver.preferences valueForKey:@"name"], (@[ @"H264", @"H264" ]));
	XCTAssertEqualObjects(self.library.audioConstraints.mandatory[@"googEchoCancellation"], @"false");
	XCTAssertEqual(self.library.audioDevice.deviceInputSampleRate, 24000);
	XCTAssertEqual(self.library.audioDevice.outputNumberOfChannels, 1);
}

- (void)testAConfigurationWithoutAVoiceStatesNoAudio
{
	[self makeSession];
	[self connectAndWaitForTheAnswer];
	XCTAssertEqualObjects([self postedBody][@"session"], (@{ @"model": @"gpt-live-1.2" }));
}

- (void)testEventsWaitForTheStartAndTravelOnTheDataChannelWithoutASessionStart
{
	[self makeSession];
	[self.session appendContext:@"dropped before connect" kind:NFKRealtimeContextKindThinking delegationIdentifier:nil];
	[self connectAndWaitForTheAnswer];
	[self.session appendContext:@"Returning customer." kind:NFKRealtimeContextKindThinking delegationIdentifier:nil];
	[self.session setInputMuted:YES];
	XCTAssertEqual(self.peer.channel.sentTypes.count, 0u);
	XCTestExpectation *sent = [self expectationWithDescription:@"both events"];
	sent.expectedFulfillmentCount = 2;
	self.peer.channel.sentHandler = ^(NSDictionary *event) { [sent fulfill]; };
	[self startSession];
	[self waitForExpectations:@[ sent ] timeout:10];
	XCTAssertEqualObjects(self.peer.channel.sentTypes, (@[ @"session.thinking.append", @"session.input_audio.mute" ]));
}

#pragma mark Media

- (void)testAppendedAudioIsRecordedInOrderAfterTheStartAndTheCloseFollowsIt
{
	[self makeSession];
	[self connectAndWaitForTheAnswer];
	NSData *first = [self samplesFrom:1 count:300];
	NSData *second = [self samplesFrom:301 count:200];
	[self.session appendAudio:first];
	[self.library startAudio];
	XCTestExpectation *closed = [self expectationWithDescription:@"session.close"];
	__block NSData *recordedAtClose = nil;
	NFKStandInRTCPeerConnectionFactory *library = self.library;
	self.peer.channel.sentHandler = ^(NSDictionary *event) {
		recordedAtClose = [library recordedSoFar];
		[closed fulfill];
	};
	[self.session appendAudio:second];
	[self.session finishInput];
	[self startSession];
	[self waitForExpectations:@[ closed ] timeout:10];
	XCTAssertEqualObjects(self.peer.channel.sentTypes, (@[ @"session.close" ]));

	// Silence precedes the start, so the first nonzero sample begins the appended audio.
	const int16_t *samples = recordedAtClose.bytes;
	NSUInteger count = recordedAtClose.length / sizeof(int16_t);
	NSUInteger start = 0;
	while (start < count && samples[start] == 0) {
		start++;
	}
	XCTAssertEqual(start % 240, 0u);
	NSUInteger heard = 0;
	while (start + heard < count && heard < 500 && samples[start + heard] == (int16_t)(heard + 1)) {
		heard++;
	}
	XCTAssertEqual(heard, 500u);
}

- (void)testTheServicesAudioReachesTheHandlerTenMillisecondsAtATime
{
	[self makeSession];
	XCTestExpectation *heard = [self expectationWithDescription:@"audio"];
	heard.assertForOverFulfill = NO;
	__block NSData *received = nil;
	self.session.audioHandler = ^(NSData *pcm) {
		@synchronized (heard) {
			received = received ?: pcm;
		}
		[heard fulfill];
	};
	[self connectAndWaitForTheAnswer];
	self.library.playedSample = 1234;
	[self.library startAudio];
	[self waitForExpectations:@[ heard ] timeout:10];
	@synchronized (heard) {
		XCTAssertEqual(received.length, 240 * sizeof(int16_t));
		XCTAssertEqual(((const int16_t *)received.bytes)[239], 1234);
	}
}

- (void)testTheAudioThreadEndsWithTheAudioAndStartsAgain
{
	[self makeSession];
	[self connectAndWaitForTheAnswer];
	[self.library startAudio];
	XCTAssertEqual(self.library.interruptions, 2u);
	[self.library stopAudio];
	NSUInteger stopped = self.library.recordedSoFar.length;
	usleep(30000);
	XCTAssertEqual(self.library.recordedSoFar.length, stopped);
	XCTAssertFalse(self.library.audioDevice.isRecording);

	XCTestExpectation *heard = [self expectationWithDescription:@"audio again"];
	heard.assertForOverFulfill = NO;
	self.session.audioHandler = ^(NSData *pcm) { [heard fulfill]; };
	[self.library startAudio];
	[self waitForExpectations:@[ heard ] timeout:10];
	XCTAssertEqual(self.library.interruptions, 4u);
}

- (void)testTheNewestFrameWaitsForTheStartAndLaterOnesGoOutAsTheyCome
{
	[self makeSession];
	[self connectAndWaitForTheAnswer];
	id stale = [self pixelBuffer];
	id newest = [self pixelBuffer];
	id later = [self pixelBuffer];
	[self.session appendVideoPixelBuffer:(__bridge CVPixelBufferRef)stale];
	[self.session appendVideoPixelBuffer:(__bridge CVPixelBufferRef)newest];
	XCTAssertEqual(self.library.videoSource.capturedFrames.count, 0u);
	[self startSession];
	[self.session appendVideoPixelBuffer:(__bridge CVPixelBufferRef)later];
	NSArray<NFKStandInRTCVideoFrame *> *frames = self.library.videoSource.capturedFrames;
	XCTAssertEqual(frames.count, 2u);
	XCTAssertTrue(frames[0].buffer.pixelBuffer == newest);
	XCTAssertTrue(frames[1].buffer.pixelBuffer == later);
	XCTAssertGreaterThan(frames[1].timeStampNs, frames[0].timeStampNs);
}

- (void)testAnEncodedFrameIsDecodedAndOneThatDoesNotDecodeIsNotSent
{
	[self makeSession];
	[self connectAndWaitForTheAnswer];
	[self startSession];
	[self.session appendVideoFrame:[NFKImageCoding PNGDataForImage:[self pixelBuffer]] mimeType:@"image/png"];
	[self.session appendVideoFrame:[@"no image" dataUsingEncoding:NSUTF8StringEncoding] mimeType:@"image/jpeg"];
	NSArray<NFKStandInRTCVideoFrame *> *frames = self.library.videoSource.capturedFrames;
	XCTAssertEqual(frames.count, 1u);
	XCTAssertEqual(CVPixelBufferGetWidth((__bridge CVPixelBufferRef)frames[0].buffer.pixelBuffer), 4u);
}

#pragma mark Ending

/*! Connects, runs the block once the answer is set (nil for a connection that fails before), and returns
	the error the session closed with. */
- (nullable NSError *)errorClosingAfter:(nullable dispatch_block_t)action
{
	XCTestExpectation *closed = [self expectationWithDescription:@"closed"];
	__block NSError *closing = nil;
	__block NSError *reported = nil;
	self.session.errorHandler = ^(NSError *error) { reported = error; };
	self.session.closeHandler = ^(NSError *error) {
		closing = error;
		[closed fulfill];
	};
	if (action != nil) {
		[self connectAndWaitForTheAnswer];
		action();
	} else {
		[self.session connect];
	}
	[self waitForExpectations:@[ closed ] timeout:10];
	XCTAssertEqualObjects(reported, closing);
	return closing;
}

- (void)testTheServicesEndClosesThePeerConnectionWithNoError
{
	[self makeSession];
	XCTestExpectation *peerClosed = [self expectationWithDescription:@"peer closed"];
	NSError *error = [self errorClosingAfter:^{
		self.peer.closedHandler = ^{ [peerClosed fulfill]; };
		[self.peer.channel push:@"{\"type\":\"session.closed\",\"usage\":{\"seconds\":3}}"];
	}];
	XCTAssertNil(error);
	[self waitForExpectations:@[ peerClosed ] timeout:10];
	XCTAssertFalse(self.session.isConnected);
}

- (void)testCloseRunsTheCloseHandlerOnceOnTheCallersThread
{
	[self makeSession];
	[self connectAndWaitForTheAnswer];
	__block NSUInteger closes = 0;
	__block BOOL onMain = NO;
	self.session.closeHandler = ^(NSError *error) {
		closes += 1;
		onMain = NSThread.isMainThread;
	};
	[self.session close];
	[self.session close];
	XCTAssertEqual(closes, 1u);
	XCTAssertTrue(onMain);
}

- (void)testARefusedSessionReportsTheServicesReason
{
	[self makeSession];
	[self answerWithStatus:401 body:@"{\"error\":{\"message\":\"Incorrect API key\"}}"];
	NSError *error = [self errorClosingAfter:nil];
	XCTAssertTrue([error.localizedDescription containsString:@"Incorrect API key"], @"%@", error);
	XCTAssertFalse(self.session.isConnected);
}

- (void)testAReplyWithoutAnAnswerFailsTheConnection
{
	[self makeSession];
	[self answerWithStatus:201 body:@"{\"session\":{\"id\":\"live_1\"},\"transport\":null}"];
	XCTAssertEqual([self errorClosingAfter:nil].code, (NSInteger)kNFKError_InferenceBackendFailure);
}

- (void)testAnAnswerTheLibraryRefusesFailsTheConnection
{
	[self makeSession];
	NFKStandInRTCPeerConnectionFactory.refusesAnswer = YES;
	NSError *error = [self errorClosingAfter:nil];
	XCTAssertTrue([error.localizedDescription containsString:@"bad answer"], @"%@", error);
}

- (void)testABuildThatEncodesNoH264FailsTheConnectionBeforeAnythingIsPosted
{
	[self makeSession];
	NFKStandInRTCPeerConnectionFactory.codecNames = @[ @"VP8", @"AV1" ];
	XCTAssertEqual([self errorClosingAfter:nil].code, (NSInteger)kNFKError_InferenceUnsupported);
	XCTAssertEqual([NFKStubHubProtocol requestsForPath:NFKLivePath].count, 0u);
}

- (void)testALostPeerConnectionIsReportedAsUnreachable
{
	[self makeSession];
	NSError *error = [self errorClosingAfter:^{ [self.peer.delegate peerConnection:self.peer didChangeConnectionState:4]; }];
	XCTAssertEqual(error.code, (NSInteger)kNFKError_RemoteUnreachable);
}

- (void)testADataChannelTheServiceClosesEarlyIsAnError
{
	[self makeSession];
	NSError *error = [self errorClosingAfter:^{
		self.peer.channel.readyState = 3;
		[self.peer.channel.delegate dataChannelDidChangeState:self.peer.channel];
	}];
	XCTAssertEqual(error.code, (NSInteger)kNFKError_InferenceBackendFailure);
}

- (void)testAWebSocketSessionSendsNoPixelBuffer
{
	NFKRealtimeSession *session = [NFKRealtimeSession sessionForProvider:NFKRemoteProvider.openAI apiStyle:NFKRealtimeAPIStyleOpenAILive apiKey:@"k" modelName:@"m"];
	XCTAssertNoThrow([session appendVideoPixelBuffer:(__bridge CVPixelBufferRef)[self pixelBuffer]]);
}

@end
