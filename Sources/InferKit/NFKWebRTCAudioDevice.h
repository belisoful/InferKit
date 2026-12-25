//
//  NFKWebRTCAudioDevice.h
//  InferKit
//

#ifndef NFKWebRTCAudioDevice_h
#define NFKWebRTCAudioDevice_h

#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/*! The audio device libwebrtc records from and plays to, backed by the caller's PCM: it touches no
	microphone or speaker. Samples are 16-bit mono at one rate. A thread of its own moves 10 ms each way
	in real time while the library records or plays. The library calls the device by its RTCAudioDevice
	selectors, which the implementation answers. */
@interface NFKWebRTCAudioDevice : NSObject

- (instancetype)initWithSampleRate:(NSUInteger)sampleRate NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;

/*! Receives each 10 ms of the far side's audio, on the device's thread. */
@property (atomic, copy, nullable) void (^playoutHandler)(NSData *pcm);

/*! Queues PCM to be recorded at the pace of real time. */
- (void)appendInput:(NSData *)pcm;

/*! Records the queued input from now on. Before this the library records silence. */
- (void)startInput;

/*! Runs the block once the input queued so far is recorded: at once when none is, and otherwise on the
	device's thread. */
- (void)performAfterQueuedInput:(dispatch_block_t)block;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKWebRTCAudioDevice_h */
