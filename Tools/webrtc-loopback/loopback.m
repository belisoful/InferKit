//
//  loopback.m
//
//  A GPT-Live WebRTC session against a real libwebrtc. A URL protocol answers the session's POST with a
//  second peer connection from the same library, so the offer, the encryption, the codecs, and the media
//  are real and only the service is not. run.sh builds and runs it.
//
//  The library is loaded by NFKWebRTCRuntime and linked nowhere, so its classes are reached by name.
//

#import <Foundation/Foundation.h>
#import <WebRTC/WebRTC.h>
#import <objc/runtime.h>
#import <InferKit/InferKit.h>
#import "NFKWebRTCAudioDevice.h"
#import "NFKWebRTCInterface.h"

static const NSUInteger SampleRate = 24000;
static const double ClientTone = 440;
static const double ServiceTone = 1000;
static NSUInteger Failures = 0;

#define RTC(name) ((name *)[NSClassFromString(@#name) alloc])

static void Check(NSString *what, BOOL passed, NSString *detail)
{
	@synchronized (NSProcessInfo.processInfo) {
		Failures += passed ? 0 : 1;
	}
	printf("%s  %s%s%s\n", passed ? "ok  " : "FAIL", what.UTF8String, detail.length > 0 ? ": " : "", detail.UTF8String ?: "");
	fflush(stdout);
}

static NSData *Tone(double frequency, double seconds)
{
	NSUInteger count = (NSUInteger)(seconds * SampleRate);
	NSMutableData *data = [NSMutableData dataWithLength:count * sizeof(int16_t)];
	int16_t *samples = data.mutableBytes;
	for (NSUInteger index = 0; index < count; index++) {
		samples[index] = (int16_t)(8000 * sin(2 * M_PI * frequency * index / SampleRate));
	}
	return data;
}

/*! The share of the signal's energy at a frequency, over its loudest half second. */
static double ToneShare(NSData *pcm, double frequency)
{
	const int16_t *samples = pcm.bytes;
	NSUInteger count = pcm.length / sizeof(int16_t);
	NSUInteger window = SampleRate / 2;
	double best = 0;
	double loudest = 0;
	for (NSUInteger start = 0; start + window <= count; start += window / 2) {
		double real = 0, imaginary = 0, energy = 0;
		for (NSUInteger index = 0; index < window; index++) {
			double value = samples[start + index];
			real += value * cos(2 * M_PI * frequency * index / SampleRate);
			imaginary += value * sin(2 * M_PI * frequency * index / SampleRate);
			energy += value * value;
		}
		if (energy > loudest) {
			loudest = energy;
			best = 2 * (real * real + imaginary * imaginary) / (window * energy);
		}
	}
	return best;
}

#pragma mark - Service

/*! The far side: answers one offer, plays a tone, and keeps what it receives. */
@interface Service : NSObject <RTCPeerConnectionDelegate, RTCDataChannelDelegate, RTCVideoRenderer>
@property (nonatomic, strong) RTCPeerConnectionFactory *factory;
@property (nonatomic, strong) RTCPeerConnection *peer;
@property (nonatomic, strong) RTCDataChannel *channel;
@property (nonatomic, strong) RTCVideoTrack *videoTrack;
@property (nonatomic, strong) NFKWebRTCAudioDevice *audioDevice;
@property (nonatomic, strong) dispatch_semaphore_t gathered;
@property (nonatomic, strong) NSMutableData *heard;
@property (nonatomic, strong) NSMutableArray<NSDictionary *> *events;
@property (nonatomic, copy) NSDictionary *posted;
@property (atomic, assign) NSUInteger frameCount;
@property (atomic, assign) int frameWidth;
@property (atomic, assign) int frameHeight;
@property (atomic, assign) int frameLuma;
@property (class, nonatomic, readonly) Service *shared;
@end

@implementation Service

+ (Service *)shared
{
	static Service *service = nil;
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		service = [[Service alloc] init];
		service.gathered = dispatch_semaphore_create(0);
		service.heard = [NSMutableData data];
		service.events = [NSMutableArray array];
	});
	return service;
}

- (RTCMediaConstraints *)constraints:(NSDictionary *)mandatory
{
	return [RTC(RTCMediaConstraints) initWithMandatoryConstraints:mandatory optionalConstraints:nil];
}

- (NSString *)answerOffer:(NSString *)offer
{
	self.audioDevice = [[NFKWebRTCAudioDevice alloc] initWithSampleRate:SampleRate];
	__weak Service *weakSelf = self;
	self.audioDevice.playoutHandler = ^(NSData *pcm) {
		Service *service = weakSelf;
		@synchronized (service.heard) {
			[service.heard appendData:pcm];
		}
	};
	[self.audioDevice appendInput:Tone(ServiceTone, 30)];
	[self.audioDevice startInput];
	id<NFKRTCPeerConnectionFactory> factory = (id<NFKRTCPeerConnectionFactory>)[NSClassFromString(@"RTCPeerConnectionFactory") alloc];
	self.factory = (RTCPeerConnectionFactory *)[factory initWithEncoderFactory:[RTC(RTCDefaultVideoEncoderFactory) init]
																decoderFactory:[RTC(RTCDefaultVideoDecoderFactory) init] audioDevice:self.audioDevice];
	RTCConfiguration *configuration = [RTC(RTCConfiguration) init];
	configuration.sdpSemantics = RTCSdpSemanticsUnifiedPlan;
	self.peer = [self.factory peerConnectionWithConfiguration:configuration constraints:[self constraints:nil] delegate:self];

	dispatch_semaphore_t step = dispatch_semaphore_create(0);
	__block NSError *failure = nil;
	[self.peer setRemoteDescription:[RTC(RTCSessionDescription) initWithType:RTCSdpTypeOffer sdp:offer] completionHandler:^(NSError *error) {
		failure = error;
		dispatch_semaphore_signal(step);
	}];
	dispatch_semaphore_wait(step, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC));
	Check(@"the service's peer takes the offer", failure == nil, failure.localizedDescription);
	RTCAudioSource *source = [self.factory audioSourceWithConstraints:[self constraints:@{
		@"googEchoCancellation": @"false", @"googAutoGainControl": @"false", @"googNoiseSuppression": @"false", @"googHighpassFilter": @"false" }]];
	[self.peer addTrack:[self.factory audioTrackWithSource:source trackId:@"voice"] streamIds:@[ @"service" ]];
	for (RTCRtpTransceiver *transceiver in self.peer.transceivers) {
		if (transceiver.mediaType == RTCRtpMediaTypeVideo) {
			self.videoTrack = (RTCVideoTrack *)transceiver.receiver.track;
			[self.videoTrack addRenderer:self];
		}
	}
	__block RTCSessionDescription *answer = nil;
	[self.peer answerForConstraints:[self constraints:nil] completionHandler:^(RTCSessionDescription *description, NSError *error) {
		answer = description;
		dispatch_semaphore_signal(step);
	}];
	dispatch_semaphore_wait(step, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC));
	[self.peer setLocalDescription:answer completionHandler:^(NSError *error) {}];
	dispatch_semaphore_wait(self.gathered, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC));
	return self.peer.localDescription.sdp;
}

- (NSData *)heardSoFar
{
	@synchronized (self.heard) {
		return [self.heard copy];
	}
}

- (NSArray<NSDictionary *> *)eventsSoFar
{
	@synchronized (self.events) {
		return [self.events copy];
	}
}

- (void)send:(NSString *)json
{
	[self.channel sendData:[RTC(RTCDataBuffer) initWithData:[json dataUsingEncoding:NSUTF8StringEncoding] isBinary:NO]];
}

- (void)dataChannelDidChangeState:(RTCDataChannel *)channel
{
	if (channel.readyState == RTCDataChannelStateOpen) {
		[self startSessionOnce];
	}
}

- (void)startSessionOnce
{
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		[self send:@"{\"type\":\"session.started\",\"session\":{\"id\":\"live_loopback\"}}"];
	});
}

- (void)dataChannel:(RTCDataChannel *)channel didReceiveMessageWithBuffer:(RTCDataBuffer *)buffer
{
	NSDictionary *event = [NSJSONSerialization JSONObjectWithData:buffer.data options:0 error:NULL];
	@synchronized (self.events) {
		[self.events addObject:event ?: @{}];
	}
	if ([event[@"type"] isEqual:@"session.close"]) {
		[self send:@"{\"type\":\"session.closed\"}"];
	}
}

- (void)setSize:(CGSize)size {}

- (void)renderFrame:(RTCVideoFrame *)frame
{
	id<RTCI420Buffer> buffer = [frame.buffer toI420];
	self.frameWidth = frame.width;
	self.frameHeight = frame.height;
	self.frameLuma = buffer.dataY[(buffer.height / 2) * buffer.strideY + buffer.width / 2];
	self.frameCount += 1;
}

- (void)peerConnection:(RTCPeerConnection *)peer didOpenDataChannel:(RTCDataChannel *)channel
{
	self.channel = channel;
	channel.delegate = self;
	if (channel.readyState == RTCDataChannelStateOpen) {
		[self startSessionOnce];
	}
}

- (void)peerConnection:(RTCPeerConnection *)peer didChangeIceGatheringState:(RTCIceGatheringState)state
{
	if (state == RTCIceGatheringStateComplete) {
		dispatch_semaphore_signal(self.gathered);
	}
}

- (void)peerConnection:(RTCPeerConnection *)peer didChangeSignalingState:(RTCSignalingState)state {}
- (void)peerConnection:(RTCPeerConnection *)peer didAddStream:(RTCMediaStream *)stream {}
- (void)peerConnection:(RTCPeerConnection *)peer didRemoveStream:(RTCMediaStream *)stream {}
- (void)peerConnectionShouldNegotiate:(RTCPeerConnection *)peer {}
- (void)peerConnection:(RTCPeerConnection *)peer didChangeIceConnectionState:(RTCIceConnectionState)state {}
- (void)peerConnection:(RTCPeerConnection *)peer didGenerateIceCandidate:(RTCIceCandidate *)candidate {}
- (void)peerConnection:(RTCPeerConnection *)peer didRemoveIceCandidates:(NSArray<RTCIceCandidate *> *)candidates {}

@end

/*! Answers POST http://live.test/v1/live/sessions. */
@interface ServiceProtocol : NSURLProtocol
@end

@implementation ServiceProtocol

+ (BOOL)canInitWithRequest:(NSURLRequest *)request { return [request.URL.host isEqualToString:@"live.test"]; }
+ (NSURLRequest *)canonicalRequestForRequest:(NSURLRequest *)request { return request; }

- (void)startLoading
{
	NSMutableData *body = [NSMutableData dataWithData:self.request.HTTPBody ?: [NSData data]];
	NSInputStream *stream = self.request.HTTPBodyStream;
	[stream open];
	uint8_t bytes[4096];
	NSInteger count = 0;
	while (stream != nil && (count = [stream read:bytes maxLength:sizeof(bytes)]) > 0) {
		[body appendBytes:bytes length:(NSUInteger)count];
	}
	[stream close];
	Service.shared.posted = [NSJSONSerialization JSONObjectWithData:body options:0 error:NULL];
	NSString *answer = [Service.shared answerOffer:Service.shared.posted[@"transport"][@"sdp"] ?: @""];
	NSDictionary *reply = @{ @"session": @{ @"id": @"live_loopback" }, @"transport": @{ @"type": @"webrtc", @"sdp": answer ?: @"" } };
	NSHTTPURLResponse *response = [[NSHTTPURLResponse alloc] initWithURL:self.request.URL statusCode:201 HTTPVersion:@"HTTP/1.1"
															 headerFields:@{ @"Content-Type": @"application/json" }];
	[self.client URLProtocol:self didReceiveResponse:response cacheStoragePolicy:NSURLCacheStorageNotAllowed];
	[self.client URLProtocol:self didLoadData:[NSJSONSerialization dataWithJSONObject:reply options:0 error:NULL]];
	[self.client URLProtocolDidFinishLoading:self];
}

- (void)stopLoading {}

@end

#pragma mark - Checks

/*! An encoding without its frame offsets, which depend on how it was compiled, and without the names of
	classes and protocols, which InferKit's own protocols do not share with the library. */
static NSString *Signature(const char *encoding)
{
	NSString *text = encoding != NULL ? @(encoding) : @"";
	text = [text stringByReplacingOccurrencesOfString:@"\"[^\"]*\"" withString:@"" options:NSRegularExpressionSearch range:NSMakeRange(0, text.length)];
	text = [text stringByReplacingOccurrencesOfString:@"[0-9]+(?![^{(]*[=)}])" withString:@"" options:NSRegularExpressionSearch range:NSMakeRange(0, text.length)];
	return text;
}

/*! Holds each method InferKit declares to the signature the library compiled. */
static void CheckSignatures(void)
{
	NSDictionary<NSString *, Protocol *> *declared = @{
		@"RTCMediaConstraints": @protocol(NFKRTCMediaConstraints), @"RTCConfiguration": @protocol(NFKRTCConfiguration),
		@"RTCSessionDescription": @protocol(NFKRTCSessionDescription), @"RTCDataBuffer": @protocol(NFKRTCDataBuffer),
		@"RTCDataChannel": @protocol(NFKRTCDataChannel), @"RTCRtpCodecCapability": @protocol(NFKRTCCodecCapability),
		@"RTCRtpCapabilities": @protocol(NFKRTCCapabilities), @"RTCRtpTransceiverInit": @protocol(NFKRTCTransceiverInit),
		@"RTCRtpTransceiver": @protocol(NFKRTCTransceiver), @"RTCCVPixelBuffer": @protocol(NFKRTCPixelBuffer),
		@"RTCVideoFrame": @protocol(NFKRTCVideoFrame), @"RTCVideoCapturer": @protocol(NFKRTCVideoCapturer),
		@"RTCVideoSource": @protocol(NFKRTCVideoSource), @"RTCPeerConnection": @protocol(NFKRTCPeerConnection),
		@"RTCPeerConnectionFactory": @protocol(NFKRTCPeerConnectionFactory) };
	NSUInteger compared = 0;
	for (NSString *name in declared) {
		unsigned int count = 0;
		struct objc_method_description *methods = protocol_copyMethodDescriptionList(declared[name], YES, YES, &count);
		for (unsigned int index = 0; index < count; index++) {
			Method method = class_getInstanceMethod(NSClassFromString(name), methods[index].name);
			NSString *ours = Signature(methods[index].types);
			NSString *theirs = method != NULL ? Signature(method_getTypeEncoding(method)) : @"absent";
			compared += 1;
			if (![ours isEqualToString:theirs]) {
				Check([NSString stringWithFormat:@"-[%@ %@]", name, NSStringFromSelector(methods[index].name)], NO,
					  [NSString stringWithFormat:@"declared %@, compiled %@", ours, theirs]);
			}
		}
		free(methods);
	}
	Check(@"signatures compared", compared > 30, @(compared).stringValue);
	Check(@"the comparison tells a float from an int64", ![Signature("v24@0:8q16") isEqualToString:Signature("v20@0:8f16")], nil);
}

static BOOL WaitUntil(double seconds, BOOL (^condition)(void))
{
	NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:seconds];
	while (!condition()) {
		if (deadline.timeIntervalSinceNow < 0) {
			return NO;
		}
		usleep(20000);
	}
	return YES;
}

static CVPixelBufferRef GrayFrame(void) CF_RETURNS_RETAINED
{
	CVPixelBufferRef buffer = NULL;
	CVPixelBufferCreate(NULL, 320, 240, kCVPixelFormatType_32BGRA, (__bridge CFDictionaryRef)@{ (id)kCVPixelBufferIOSurfacePropertiesKey: @{} }, &buffer);
	CVPixelBufferLockBaseAddress(buffer, 0);
	memset(CVPixelBufferGetBaseAddress(buffer), 180, CVPixelBufferGetDataSize(buffer));
	CVPixelBufferUnlockBaseAddress(buffer, 0);
	return buffer;
}

int main(int argc, const char *argv[])
{
	@autoreleasepool {
		if (argc != 2) {
			fprintf(stderr, "usage: webrtc-loopback <WebRTC.framework>\n");
			return 2;
		}
		dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 60 * NSEC_PER_SEC), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
			Check(@"finished within a minute", NO, nil);
			_exit(1);
		});
		NSError *error = nil;
		NFKWebRTCRuntime *runtime = [NFKWebRTCRuntime runtimeWithFrameworkURL:[NSURL fileURLWithPath:@(argv[1])] classPrefix:nil error:&error];
		Check(@"the build loads and is accepted", runtime != nil, runtime != nil ? runtime.classPrefix : error.localizedDescription);
		if (runtime == nil) {
			return 1;
		}
		CheckSignatures();

		NFKRealtimeSession *session = [NFKRealtimeSession webRTCSessionForProvider:NFKRemoteProvider.openAI apiStyle:NFKRealtimeAPIStyleOpenAILive
																			apiKey:@"loopback" modelName:@"gpt-live-1.2" runtime:runtime error:&error];
		NSURLSessionConfiguration *configuration = NSURLSessionConfiguration.ephemeralSessionConfiguration;
		configuration.protocolClasses = @[ ServiceProtocol.class ];
		session.URLSession = [NSURLSession sessionWithConfiguration:configuration];
		session.endpointURL = [NSURL URLWithString:@"ws://live.test/v1/live/sessions"];
		NSMutableData *heard = [NSMutableData data];
		__block BOOL started = NO;
		__block BOOL closed = NO;
		__block NSError *closing = nil;
		session.audioHandler = ^(NSData *pcm) {
			@synchronized (heard) {
				[heard appendData:pcm];
			}
		};
		session.eventHandler = ^(NSDictionary *event) {
			if ([event[@"type"] isEqual:@"session.started"]) {
				started = YES;
			}
		};
		session.closeHandler = ^(NSError *closeError) {
			closing = closeError;
			closed = YES;
		};
		[session connect];
		[session appendAudio:Tone(ClientTone, 5)];
		[session appendContext:@"held" kind:NFKRealtimeContextKindThinking delegationIdentifier:nil];
		BOOL opened = WaitUntil(25, ^BOOL { return started || closed; }) && started;
		Check(@"the peers connect and the session starts", opened, closing.localizedDescription);
		NSString *offer = Service.shared.posted[@"transport"][@"sdp"] ?: @"";
		Check(@"the offer carries audio, events, and candidates", [offer containsString:@"m=audio"] && [offer containsString:@"m=application"] && [offer containsString:@"a=candidate"], nil);
		NSRange video = [offer rangeOfString:@"m=video"];
		NSString *videoSection = video.location != NSNotFound ? [offer substringFromIndex:video.location] : @"";
		Check(@"the offer's video is H.264 and sends alone", [videoSection containsString:@"H264/90000"] && [videoSection containsString:@"a=sendonly"]
			  && ![videoSection containsString:@"VP8"], nil);
		if (!opened) {
			printf("%s\n", offer.UTF8String);
			return 1;
		}

		CVPixelBufferRef frame = GrayFrame();
		for (NSUInteger index = 0; index < 60; index++) {
			[session appendVideoPixelBuffer:frame];
			usleep(66000);
		}
		CVPixelBufferRelease(frame);
		Service *service = Service.shared;
		Check(@"the service decodes the video", service.frameCount > 10,
			  [NSString stringWithFormat:@"%lu of 60 frames, %d x %d, luma %d", (unsigned long)service.frameCount, service.frameWidth, service.frameHeight, service.frameLuma]);
		Check(@"the picture is the gray that was sent", abs(service.frameLuma - 170) < 20, @(service.frameLuma).stringValue);

		[session finishInput];
		Check(@"finishInput ends the session with no error", WaitUntil(10, ^BOOL { return closed; }) && closing == nil, closing.localizedDescription);
		NSArray *types = [service.eventsSoFar valueForKey:@"type"];
		Check(@"events arrive in order", [types isEqual:(@[ @"session.thinking.append", @"session.close" ])], [types componentsJoinedByString:@", "]);
		NSData *sent = service.heardSoFar;
		double clientShare = ToneShare(sent, ClientTone);
		Check(@"the service hears the appended audio", clientShare > 0.9, [NSString stringWithFormat:@"%.3f of the energy at %.0f Hz", clientShare, ClientTone]);
		NSData *received = nil;
		@synchronized (heard) {
			received = [heard copy];
		}
		double serviceShare = ToneShare(received, ServiceTone);
		Check(@"the session hears the service's audio", serviceShare > 0.9,
			  [NSString stringWithFormat:@"%.3f of the energy at %.0f Hz over %.1f s", serviceShare, ServiceTone, received.length / 2.0 / SampleRate]);
		[service.peer close];
		usleep(300000);
		printf("%s\n", Failures == 0 ? "PASS" : "FAILED");
		return Failures == 0 ? 0 : 1;
	}
}
