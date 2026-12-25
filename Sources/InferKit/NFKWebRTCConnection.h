//
//  NFKWebRTCConnection.h
//  InferKit
//

#ifndef NFKWebRTCConnection_h
#define NFKWebRTCConnection_h

#import <CoreVideo/CoreVideo.h>
#import <InferKit/NFKRealtimeSession.h>
#import <InferKit/NFKWebRTCRuntime.h>

NS_ASSUME_NONNULL_BEGIN

/*! Trades the local session description (the offer) for the service's (the answer). Runs on a background
	queue and may block. */
typedef NSString * _Nullable (^NFKWebRTCExchange)(NSString *offer, NSError * _Nullable * _Nullable outError);

/*! A realtime socket over a WebRTC peer connection: messages on a data channel, 16-bit mono PCM on an
	audio track each way, and H.264 video on a track that sends alone. The offer carries all three, so
	nothing is renegotiated. Every handler runs on the connection's own serial queue, except closeHandler
	after close, which runs on the caller's thread. */
@interface NFKWebRTCConnection : NSObject <NFKRealtimeSocket>

- (instancetype)initWithRuntime:(NFKWebRTCRuntime *)runtime
				   channelLabel:(NSString *)channelLabel
					 sampleRate:(NSUInteger)sampleRate
					   exchange:(NFKWebRTCExchange)exchange NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;

/*! Receives the service's audio, 10 ms at a time, silence included. Set before the connection opens. */
@property (nonatomic, copy, nullable) void (^audioHandler)(NSData *pcm);

- (void)appendAudio:(NSData *)pcm;

/*! Sends a frame now. Before startMedia the newest frame waits, and replaces the one before it. */
- (void)appendPixelBuffer:(CVPixelBufferRef)pixelBuffer;

/*! Sends the audio and the frame appended so far, and what follows as it comes. */
- (void)startMedia;

/*! Runs the block once the audio appended so far has gone out. */
- (void)performAfterQueuedAudio:(dispatch_block_t)block;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKWebRTCConnection_h */
