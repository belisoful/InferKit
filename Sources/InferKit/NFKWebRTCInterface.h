//
//  NFKWebRTCInterface.h
//  InferKit
//
//  The part of libwebrtc's Objective-C interface InferKit calls, as protocols of InferKit's own, so a
//  call is typed without the library's headers. No class adopts them: NFKWebRTCRuntime checks that a
//  build's classes answer the selectors before anything is cast to one. Enumerations are the library's
//  NSInteger values.
//

#ifndef NFKWebRTCInterface_h
#define NFKWebRTCInterface_h

#import <AVFoundation/AVFoundation.h>
#import <CoreVideo/CoreVideo.h>
#import <InferKit/NFKWebRTCRuntime.h>

NS_ASSUME_NONNULL_BEGIN

typedef NS_ENUM(NSInteger, NFKRTCSDPType) {
	NFKRTCSDPTypeOffer = 0,
	NFKRTCSDPTypeAnswer = 2,
};

typedef NS_ENUM(NSInteger, NFKRTCGatheringState) {
	NFKRTCGatheringStateComplete = 2,
};

typedef NS_ENUM(NSInteger, NFKRTCConnectionState) {
	NFKRTCConnectionStateFailed = 4,
};

typedef NS_ENUM(NSInteger, NFKRTCChannelState) {
	NFKRTCChannelStateClosed = 3,
};

typedef NS_ENUM(NSInteger, NFKRTCDirection) {
	NFKRTCDirectionSendOnly = 1,
};

typedef NS_ENUM(NSInteger, NFKRTCSemantics) {
	NFKRTCSemanticsUnifiedPlan = 1,
};

@protocol NFKRTCMediaConstraints <NSObject>
- (instancetype)initWithMandatoryConstraints:(nullable NSDictionary<NSString *, NSString *> *)mandatory
						 optionalConstraints:(nullable NSDictionary<NSString *, NSString *> *)optional;
@end

@protocol NFKRTCConfiguration <NSObject>
@property (nonatomic, copy) NSArray *iceServers;
@property (nonatomic, assign) NSInteger sdpSemantics;
@end

@protocol NFKRTCSessionDescription <NSObject>
- (instancetype)initWithType:(NSInteger)type sdp:(NSString *)sdp;
@property (nonatomic, readonly) NSString *sdp;
@end

@protocol NFKRTCDataBuffer <NSObject>
- (instancetype)initWithData:(NSData *)data isBinary:(BOOL)isBinary;
@property (nonatomic, readonly) NSData *data;
@property (nonatomic, readonly) BOOL isBinary;
@end

@protocol NFKRTCDataChannel <NSObject>
@property (nonatomic, weak, nullable) id delegate;
@property (nonatomic, readonly) NSInteger readyState;
- (BOOL)sendData:(id)buffer;
- (void)close;
@end

@protocol NFKRTCCodecCapability <NSObject>
@property (nonatomic, readonly) NSString *name;
@end

@protocol NFKRTCCapabilities <NSObject>
@property (nonatomic, readonly) NSArray<id<NFKRTCCodecCapability>> *codecs;
@end

@protocol NFKRTCTransceiverInit <NSObject>
@property (nonatomic, assign) NSInteger direction;
@end

@protocol NFKRTCTransceiver <NSObject>
- (BOOL)setCodecPreferences:(nullable NSArray *)codecs error:(NSError * _Nullable *)outError;
@end

@protocol NFKRTCPixelBuffer <NSObject>
- (instancetype)initWithPixelBuffer:(CVPixelBufferRef)pixelBuffer;
@end

@protocol NFKRTCVideoFrame <NSObject>
- (instancetype)initWithBuffer:(id)buffer rotation:(NSInteger)rotation timeStampNs:(int64_t)timeStampNs;
@end

@protocol NFKRTCVideoCapturer <NSObject>
- (instancetype)initWithDelegate:(id)delegate;
@end

@protocol NFKRTCVideoSource <NSObject>
- (void)capturer:(id)capturer didCaptureVideoFrame:(id)frame;
@end

@protocol NFKRTCPeerConnection <NSObject>
@property (nonatomic, readonly, nullable) id<NFKRTCSessionDescription> localDescription;
@property (nonatomic, readonly) NSInteger iceGatheringState;
- (nullable id)addTrack:(id)track streamIds:(NSArray<NSString *> *)streamIdentifiers;
- (nullable id<NFKRTCTransceiver>)addTransceiverWithTrack:(id)track init:(id)settings;
- (nullable id<NFKRTCDataChannel>)dataChannelForLabel:(NSString *)label configuration:(id)configuration;
- (void)offerForConstraints:(id)constraints completionHandler:(void (^)(id<NFKRTCSessionDescription> _Nullable description, NSError * _Nullable error))handler;
- (void)setLocalDescription:(id)description completionHandler:(void (^)(NSError * _Nullable error))handler;
- (void)setRemoteDescription:(id)description completionHandler:(void (^)(NSError * _Nullable error))handler;
- (void)close;
@end

@protocol NFKRTCPeerConnectionFactory <NSObject>
- (instancetype)initWithEncoderFactory:(id)encoderFactory decoderFactory:(id)decoderFactory audioDevice:(id)audioDevice;
- (id)audioSourceWithConstraints:(nullable id)constraints;
- (id)audioTrackWithSource:(id)source trackId:(NSString *)identifier;
- (id<NFKRTCVideoSource>)videoSource;
- (id)videoTrackWithSource:(id)source trackId:(NSString *)identifier;
- (nullable id<NFKRTCPeerConnection>)peerConnectionWithConfiguration:(id)configuration constraints:(id)constraints delegate:(id)delegate;
- (id<NFKRTCCapabilities>)rtpSenderCapabilitiesForKind:(NSString *)kind;
@end

typedef OSStatus (^NFKRTCGetPlayoutData)(UInt32 *flags, const AudioTimeStamp *time, NSInteger bus, UInt32 frameCount, AudioBufferList *output);
typedef OSStatus (^NFKRTCDeliverRecordedData)(UInt32 *flags, const AudioTimeStamp *time, NSInteger bus, UInt32 frameCount,
											  const AudioBufferList * _Nullable input, void * _Nullable renderContext, id _Nullable renderBlock);

/*! What the library hands an audio device to exchange samples through. */
@protocol NFKRTCAudioDeviceDelegate <NSObject>
@property (nonatomic, readonly) NFKRTCDeliverRecordedData deliverRecordedData;
@property (nonatomic, readonly) NFKRTCGetPlayoutData getPlayoutData;
- (void)notifyAudioInputInterrupted;
- (void)notifyAudioOutputInterrupted;
@end

@interface NFKWebRTCRuntime ()

/*! The build's class whose name is suffix after the prefix. */
- (Class)classNamed:(NSString *)suffix;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKWebRTCInterface_h */
