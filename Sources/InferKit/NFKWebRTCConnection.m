//
//  NFKWebRTCConnection.m
//  InferKit
//

#import "NFKWebRTCConnection.h"
#import "NFKWebRTCAudioDevice.h"
#import "NFKWebRTCInterface.h"
#import <InferKit/NFKErrors.h>
#import <InferKit/NFKRemoteTransport.h>
#import <time.h>

/*! How long the offer waits for its network candidates. It then goes out with those found. */
static const int64_t NFKWebRTCGatheringSeconds = 10;

@interface NFKWebRTCConnection ()
@property (nonatomic, strong) NFKWebRTCRuntime *runtime;
@property (nonatomic, copy) NSString *channelLabel;
@property (nonatomic, copy) NFKWebRTCExchange exchange;
@property (nonatomic, strong) NFKWebRTCAudioDevice *audioDevice;
/*! The library calls its delegates on its own threads, and each call hops here first. */
@property (nonatomic, strong) dispatch_queue_t queue;

// Touched on the queue alone.
@property (nonatomic, strong, nullable) id<NFKRTCPeerConnectionFactory> factory;
@property (nonatomic, strong, nullable) id<NFKRTCPeerConnection> peer;
@property (nonatomic, strong, nullable) id<NFKRTCDataChannel> channel;
@property (nonatomic, assign) BOOL localDescriptionSet;
@property (nonatomic, assign) BOOL gatheringTimedOut;
@property (nonatomic, assign) BOOL offerSent;

// Touched inside @synchronized (self).
@property (nonatomic, copy, nullable) void (^messageHandler)(NSString * _Nullable, NSData * _Nullable);
@property (nonatomic, copy, nullable) void (^closeHandler)(NSError * _Nullable);
@property (nonatomic, assign) BOOL finished;
@property (nonatomic, assign) BOOL mediaStarted;
@property (nonatomic, strong, nullable) id waitingPixelBuffer;
@property (nonatomic, strong, nullable) id<NFKRTCVideoSource> videoSource;
@property (nonatomic, strong, nullable) id videoCapturer;
@end

@implementation NFKWebRTCConnection

- (instancetype)initWithRuntime:(NFKWebRTCRuntime *)runtime
				   channelLabel:(NSString *)channelLabel
					 sampleRate:(NSUInteger)sampleRate
					   exchange:(NFKWebRTCExchange)exchange
{
	self = [super init];
	if (self != nil) {
		_runtime = runtime;
		_channelLabel = [channelLabel copy];
		_exchange = [exchange copy];
		_audioDevice = [[NFKWebRTCAudioDevice alloc] initWithSampleRate:sampleRate];
		_queue = dispatch_queue_create("InferKit.WebRTCConnection", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0));
	}
	return self;
}

- (void)dealloc
{
	[_channel close];
	[_peer close];
}

#pragma mark Opening

- (void)openWithMessageHandler:(void (^)(NSString * _Nullable, NSData * _Nullable))messageHandler
				  closeHandler:(void (^)(NSError * _Nullable))closeHandler
{
	@synchronized (self) {
		self.messageHandler = messageHandler;
		self.closeHandler = closeHandler;
	}
	__weak NFKWebRTCConnection *weakSelf = self;
	self.audioDevice.playoutHandler = ^(NSData *pcm) {
		[weakSelf enqueue:^(NFKWebRTCConnection *connection) {
			if (connection.audioHandler != nil) {
				connection.audioHandler(pcm);
			}
		}];
	};
	[self enqueue:^(NFKWebRTCConnection *connection) {
		[connection offer];
	}];
}

/*! Runs the block on the queue unless the connection has finished or gone by then. */
- (void)enqueue:(void (^)(NFKWebRTCConnection *connection))block
{
	__weak NFKWebRTCConnection *weakSelf = self;
	dispatch_async(self.queue, ^{
		NFKWebRTCConnection *connection = weakSelf;
		if (connection != nil && !connection.isFinished) {
			block(connection);
		}
	});
}

- (BOOL)isFinished
{
	@synchronized (self) {
		return _finished;
	}
}

- (void)offer
{
	NSError *error = nil;
	if (![self makePeerWithError:&error]) {
		[self finishWithError:error];
		return;
	}
	__weak NFKWebRTCConnection *weakSelf = self;
	[self.peer offerForConstraints:[self constraints:nil] completionHandler:^(id<NFKRTCSessionDescription> description, NSError *offerError) {
		[weakSelf enqueue:^(NFKWebRTCConnection *connection) {
			if (description == nil) {
				[connection failAt:@"The offer" error:offerError];
				return;
			}
			[connection setLocalDescription:description];
		}];
	}];
}

- (void)setLocalDescription:(id<NFKRTCSessionDescription>)description
{
	__weak NFKWebRTCConnection *weakSelf = self;
	[self.peer setLocalDescription:description completionHandler:^(NSError *error) {
		[weakSelf enqueue:^(NFKWebRTCConnection *connection) {
			if (error != nil) {
				[connection failAt:@"The local description" error:error];
				return;
			}
			connection.localDescriptionSet = YES;
			[connection sendOfferOnceGathered];
		}];
	}];
	dispatch_after(dispatch_time(DISPATCH_TIME_NOW, NFKWebRTCGatheringSeconds * NSEC_PER_SEC), self.queue, ^{
		NFKWebRTCConnection *connection = weakSelf;
		if (connection != nil && !connection.isFinished) {
			connection.gatheringTimedOut = YES;
			[connection sendOfferOnceGathered];
		}
	});
}

// The service takes no trickled candidates, so the offer goes out whole.
- (void)sendOfferOnceGathered
{
	BOOL gathered = self.gatheringTimedOut || self.peer.iceGatheringState == NFKRTCGatheringStateComplete;
	if (self.offerSent || !self.localDescriptionSet || !gathered) {
		return;
	}
	self.offerSent = YES;
	NSString *offer = self.peer.localDescription.sdp ?: @"";
	NFKWebRTCExchange exchange = self.exchange;
	__weak NFKWebRTCConnection *weakSelf = self;
	dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
		NSError *error = nil;
		NSString *answer = exchange(offer, &error);
		[weakSelf enqueue:^(NFKWebRTCConnection *connection) {
			if (answer == nil) {
				[connection finishWithError:error];
				return;
			}
			[connection acceptAnswer:answer];
		}];
	});
}

- (void)acceptAnswer:(NSString *)answer
{
	id description = [(id<NFKRTCSessionDescription>)[[self.runtime classNamed:@"SessionDescription"] alloc] initWithType:NFKRTCSDPTypeAnswer sdp:answer];
	__weak NFKWebRTCConnection *weakSelf = self;
	[self.peer setRemoteDescription:description completionHandler:^(NSError *error) {
		if (error != nil) {
			[weakSelf enqueue:^(NFKWebRTCConnection *connection) {
				[connection failAt:@"The service's answer" error:error];
			}];
		}
	}];
}

#pragma mark Building the peer

- (id)constraints:(nullable NSDictionary<NSString *, NSString *> *)mandatory
{
	return [(id<NFKRTCMediaConstraints>)[[self.runtime classNamed:@"MediaConstraints"] alloc] initWithMandatoryConstraints:mandatory optionalConstraints:nil];
}

- (BOOL)makePeerWithError:(NSError **)outError
{
	id encoders = [[[self.runtime classNamed:@"DefaultVideoEncoderFactory"] alloc] init];
	id decoders = [[[self.runtime classNamed:@"DefaultVideoDecoderFactory"] alloc] init];
	self.factory = [(id<NFKRTCPeerConnectionFactory>)[[self.runtime classNamed:@"PeerConnectionFactory"] alloc]
					initWithEncoderFactory:encoders decoderFactory:decoders audioDevice:self.audioDevice];
	id<NFKRTCConfiguration> configuration = [[[self.runtime classNamed:@"Configuration"] alloc] init];
	configuration.iceServers = @[];
	configuration.sdpSemantics = NFKRTCSemanticsUnifiedPlan;
	self.peer = [self.factory peerConnectionWithConfiguration:configuration constraints:[self constraints:nil] delegate:self];
	if (self.peer == nil) {
		return [self refuse:kNFKError_InferenceBackendFailure reason:@"libwebrtc made no peer connection." error:outError];
	}
	self.channel = [self.peer dataChannelForLabel:self.channelLabel
									configuration:[[[self.runtime classNamed:@"DataChannelConfiguration"] alloc] init]];
	if (self.channel == nil) {
		return [self refuse:kNFKError_InferenceBackendFailure reason:@"libwebrtc made no data channel." error:outError];
	}
	self.channel.delegate = self;
	return [self addAudioWithError:outError] && [self addVideoWithError:outError];
}

// The caller's samples go out as given, as they do over a WebSocket: libwebrtc's voice processing expects
// a microphone and speaker of its own.
- (BOOL)addAudioWithError:(NSError **)outError
{
	id source = [self.factory audioSourceWithConstraints:[self constraints:@{
		@"googEchoCancellation": @"false", @"googAutoGainControl": @"false",
		@"googNoiseSuppression": @"false", @"googHighpassFilter": @"false" }]];
	id track = [self.factory audioTrackWithSource:source trackId:@"audio"];
	if ([self.peer addTrack:track streamIds:@[ @"inferkit" ]] == nil) {
		return [self refuse:kNFKError_InferenceBackendFailure reason:@"libwebrtc refused the audio track." error:outError];
	}
	return YES;
}

- (BOOL)addVideoWithError:(NSError **)outError
{
	NSMutableArray *codecs = [NSMutableArray array];
	for (id<NFKRTCCodecCapability> codec in [self.factory rtpSenderCapabilitiesForKind:@"video"].codecs) {
		if ([codec.name caseInsensitiveCompare:@"H264"] == NSOrderedSame) {
			[codecs addObject:codec];
		}
	}
	if (codecs.count == 0) {
		return [self refuse:kNFKError_InferenceUnsupported reason:@"This libwebrtc build encodes no H.264, the video the service takes." error:outError];
	}
	id<NFKRTCVideoSource> source = [self.factory videoSource];
	id track = [self.factory videoTrackWithSource:source trackId:@"video"];
	id<NFKRTCTransceiverInit> settings = [[[self.runtime classNamed:@"RtpTransceiverInit"] alloc] init];
	settings.direction = NFKRTCDirectionSendOnly;
	id<NFKRTCTransceiver> transceiver = [self.peer addTransceiverWithTrack:track init:settings];
	NSError *codecError = nil;
	if (transceiver == nil || ![transceiver setCodecPreferences:codecs error:&codecError]) {
		NSString *reason = [NSString stringWithFormat:@"libwebrtc refused the video track: %@", codecError.localizedDescription ?: @"no reason given"];
		return [self refuse:kNFKError_InferenceBackendFailure reason:reason error:outError];
	}
	id capturer = [(id<NFKRTCVideoCapturer>)[[self.runtime classNamed:@"VideoCapturer"] alloc] initWithDelegate:source];
	@synchronized (self) {
		self.videoSource = source;
		self.videoCapturer = capturer;
	}
	return YES;
}

- (BOOL)refuse:(NFKInferenceError)code reason:(NSString *)reason error:(NSError **)outError
{
	if (outError != NULL) {
		*outError = [NFKRemoteTransport errorWithCode:code reason:reason];
	}
	return NO;
}

#pragma mark Media

- (void)appendAudio:(NSData *)pcm
{
	[self.audioDevice appendInput:pcm];
}

- (void)performAfterQueuedAudio:(dispatch_block_t)block
{
	[self.audioDevice performAfterQueuedInput:block];
}

- (void)appendPixelBuffer:(CVPixelBufferRef)pixelBuffer
{
	id<NFKRTCVideoSource> source = nil;
	id capturer = nil;
	@synchronized (self) {
		if (self.finished) {
			return;
		}
		if (!self.mediaStarted) {
			self.waitingPixelBuffer = (__bridge id)pixelBuffer;
			return;
		}
		source = self.videoSource;
		capturer = self.videoCapturer;
	}
	id buffer = [(id<NFKRTCPixelBuffer>)[[self.runtime classNamed:@"CVPixelBuffer"] alloc] initWithPixelBuffer:pixelBuffer];
	id frame = [(id<NFKRTCVideoFrame>)[[self.runtime classNamed:@"VideoFrame"] alloc]
				initWithBuffer:buffer rotation:0 timeStampNs:(int64_t)clock_gettime_nsec_np(CLOCK_UPTIME_RAW)];
	[source capturer:capturer didCaptureVideoFrame:frame];
}

- (void)startMedia
{
	[self.audioDevice startInput];
	id waiting = nil;
	@synchronized (self) {
		self.mediaStarted = YES;
		waiting = self.waitingPixelBuffer;
		self.waitingPixelBuffer = nil;
	}
	if (waiting != nil) {
		[self appendPixelBuffer:(__bridge CVPixelBufferRef)waiting];
	}
}

#pragma mark Messages

- (void)sendText:(NSString *)text
{
	[self sendMessage:[text dataUsingEncoding:NSUTF8StringEncoding] isBinary:NO];
}

- (void)sendData:(NSData *)data
{
	[self sendMessage:data isBinary:YES];
}

- (void)sendMessage:(NSData *)data isBinary:(BOOL)isBinary
{
	[self enqueue:^(NFKWebRTCConnection *connection) {
		id buffer = [(id<NFKRTCDataBuffer>)[[connection.runtime classNamed:@"DataBuffer"] alloc] initWithData:data isBinary:isBinary];
		[connection.channel sendData:buffer];
	}];
}

#pragma mark Closing

- (void)close
{
	[self finishWithError:nil];
}

- (void)failAt:(NSString *)step error:(nullable NSError *)error
{
	NSString *reason = [NSString stringWithFormat:@"%@ failed: %@", step, error.localizedDescription ?: @"libwebrtc gave no reason"];
	[self finishWithError:[NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:reason]];
}

- (void)finishWithError:(nullable NSError *)error
{
	void (^handler)(NSError * _Nullable) = nil;
	@synchronized (self) {
		if (self.finished) {
			return;
		}
		self.finished = YES;
		handler = self.closeHandler;
		self.closeHandler = nil;
		self.messageHandler = nil;
		self.waitingPixelBuffer = nil;
		self.videoSource = nil;
		self.videoCapturer = nil;
	}
	dispatch_async(self.queue, ^{
		[self.channel close];
		[self.peer close];
		self.channel = nil;
		self.peer = nil;
		self.factory = nil;
	});
	if (handler != nil) {
		handler(error);
	}
}

#pragma mark RTCDataChannelDelegate

- (void)dataChannelDidChangeState:(id<NFKRTCDataChannel>)channel
{
	[self enqueue:^(NFKWebRTCConnection *connection) {
		if (connection.channel.readyState == NFKRTCChannelStateClosed) {
			[connection finishWithError:[NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"The service closed the data channel."]];
		}
	}];
}

- (void)dataChannel:(id)channel didReceiveMessageWithBuffer:(id<NFKRTCDataBuffer>)buffer
{
	NSData *data = buffer.data;
	NSString *text = buffer.isBinary ? nil : [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
	[self enqueue:^(NFKWebRTCConnection *connection) {
		void (^handler)(NSString * _Nullable, NSData * _Nullable) = nil;
		@synchronized (connection) {
			handler = connection.messageHandler;
		}
		if (handler != nil) {
			handler(text, text == nil ? data : nil);
		}
	}];
}

#pragma mark RTCPeerConnectionDelegate

- (void)peerConnection:(id)peer didChangeIceGatheringState:(NSInteger)state
{
	[self enqueue:^(NFKWebRTCConnection *connection) {
		[connection sendOfferOnceGathered];
	}];
}

- (void)peerConnection:(id)peer didChangeConnectionState:(NSInteger)state
{
	if (state != NFKRTCConnectionStateFailed) {
		return;
	}
	[self enqueue:^(NFKWebRTCConnection *connection) {
		[connection finishWithError:[NFKRemoteTransport errorWithCode:kNFKError_RemoteUnreachable reason:@"The WebRTC connection to the service failed."]];
	}];
}

// libwebrtc calls these without asking whether the delegate has them.
- (void)peerConnection:(id)peer didChangeSignalingState:(NSInteger)state {}
- (void)peerConnection:(id)peer didAddStream:(id)stream {}
- (void)peerConnection:(id)peer didRemoveStream:(id)stream {}
- (void)peerConnectionShouldNegotiate:(id)peer {}
- (void)peerConnection:(id)peer didChangeIceConnectionState:(NSInteger)state {}
- (void)peerConnection:(id)peer didGenerateIceCandidate:(id)candidate {}
- (void)peerConnection:(id)peer didRemoveIceCandidates:(NSArray *)candidates {}
- (void)peerConnection:(id)peer didOpenDataChannel:(id)channel {}

@end
