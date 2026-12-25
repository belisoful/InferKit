//
//  NFKWebRTCAudioDevice.m
//  InferKit
//

#import "NFKWebRTCAudioDevice.h"
#import "NFKWebRTCInterface.h"
#import <mach/mach_time.h>
#import <time.h>

static const uint64_t NFKWebRTCStepNanoseconds = 10 * NSEC_PER_MSEC;
/*! How far behind real time the thread may fall, after a sleep or a stall, before it starts afresh. */
static const uint64_t NFKWebRTCLongestLagNanoseconds = 200 * NSEC_PER_MSEC;

@interface NFKWebRTCAudioDevice ()
@property (nonatomic, assign) NSUInteger sampleRate;
/*! The run state below, and every call into the library, stay inside @synchronized (self), so a stop
	returns only once no exchange is in progress. */
@property (nonatomic, strong, nullable) id<NFKRTCAudioDeviceDelegate> delegate;
@property (nonatomic, assign, getter=isInitialized) BOOL initialized;
@property (nonatomic, assign, getter=isPlayoutInitialized) BOOL playoutInitialized;
@property (nonatomic, assign, getter=isPlaying) BOOL playing;
@property (nonatomic, assign, getter=isRecordingInitialized) BOOL recordingInitialized;
@property (nonatomic, assign, getter=isRecording) BOOL recording;
@property (nonatomic, assign) BOOL threadRuns;
@property (nonatomic, assign) double sampleTime;
/*! The queued input and its three companions stay inside @synchronized (self.inputChunks). A separate
	lock keeps appendInput: from waiting on the library. */
@property (nonatomic, strong) NSMutableArray<NSData *> *inputChunks;
@property (nonatomic, assign) NSUInteger consumedOfFirstChunk;
@property (nonatomic, assign) BOOL inputStarted;
@property (nonatomic, strong) NSMutableArray<dispatch_block_t> *drainBlocks;
@end

@implementation NFKWebRTCAudioDevice

- (instancetype)initWithSampleRate:(NSUInteger)sampleRate
{
	self = [super init];
	if (self != nil) {
		_sampleRate = sampleRate;
		_inputChunks = [NSMutableArray array];
		_drainBlocks = [NSMutableArray array];
	}
	return self;
}

#pragma mark Input

- (void)appendInput:(NSData *)pcm
{
	if (pcm.length == 0) {
		return;
	}
	@synchronized (self.inputChunks) {
		[self.inputChunks addObject:[pcm copy]];
	}
}

- (void)startInput
{
	@synchronized (self.inputChunks) {
		self.inputStarted = YES;
	}
}

- (void)performAfterQueuedInput:(dispatch_block_t)block
{
	@synchronized (self.inputChunks) {
		if (self.inputChunks.count > 0) {
			[self.drainBlocks addObject:[block copy]];
			return;
		}
	}
	block();
}

/*! Fills the samples from the queue, with silence after its end. Returns the blocks that waited for the
	queue to empty, once it has. */
- (NSArray<dispatch_block_t> *)readInputInto:(NSMutableData *)samples
{
	uint8_t *bytes = samples.mutableBytes;
	NSUInteger filled = 0;
	@synchronized (self.inputChunks) {
		if (!self.inputStarted) {
			return @[];
		}
		while (filled < samples.length && self.inputChunks.count > 0) {
			NSData *chunk = self.inputChunks.firstObject;
			NSUInteger count = MIN(samples.length - filled, chunk.length - self.consumedOfFirstChunk);
			[chunk getBytes:bytes + filled range:NSMakeRange(self.consumedOfFirstChunk, count)];
			filled += count;
			self.consumedOfFirstChunk += count;
			if (self.consumedOfFirstChunk == chunk.length) {
				[self.inputChunks removeObjectAtIndex:0];
				self.consumedOfFirstChunk = 0;
			}
		}
		if (self.inputChunks.count > 0) {
			return @[];
		}
		NSArray<dispatch_block_t> *drained = [self.drainBlocks copy];
		[self.drainBlocks removeAllObjects];
		return drained;
	}
}

#pragma mark Exchange

// The library binds each direction to the thread that first exchanges samples, and takes another thread
// only after an interruption is announced. The library's own thread runs this.
- (void)startThreadIfNeeded
{
	if (self.threadRuns) {
		return;
	}
	self.threadRuns = YES;
	[self.delegate notifyAudioInputInterrupted];
	[self.delegate notifyAudioOutputInterrupted];
	NSThread *thread = [[NSThread alloc] initWithBlock:^{
		[self run];
	}];
	thread.name = @"InferKit WebRTC audio";
	thread.qualityOfService = NSQualityOfServiceUserInitiated;
	[thread start];
}

- (void)run
{
	uint64_t deadline = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
	while ([self exchangeStep]) {
		deadline += NFKWebRTCStepNanoseconds;
		uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
		if (now > deadline + NFKWebRTCLongestLagNanoseconds) {
			deadline = now;
		} else if (deadline > now) {
			struct timespec pause = { .tv_sec = 0, .tv_nsec = (long)(deadline - now) };
			nanosleep(&pause, NULL);
		}
	}
}

/*! Moves 10 ms each way. Returns NO once the library neither records nor plays, which ends the thread. */
- (BOOL)exchangeStep
{
	@autoreleasepool {
		UInt32 frameCount = (UInt32)(self.sampleRate / 100);
		NSMutableData *played = nil;
		NSArray<dispatch_block_t> *drained = @[];
		@synchronized (self) {
			if (!self.isPlaying && !self.isRecording) {
				self.threadRuns = NO;
				return NO;
			}
			AudioTimeStamp time = { .mSampleTime = self.sampleTime, .mHostTime = mach_absolute_time(),
									.mFlags = kAudioTimeStampSampleTimeValid | kAudioTimeStampHostTimeValid };
			self.sampleTime += frameCount;
			if (self.isRecording) {
				drained = [self recordFrames:frameCount time:&time];
			}
			if (self.isPlaying) {
				played = [self playFrames:frameCount time:&time];
			}
		}
		for (dispatch_block_t block in drained) {
			block();
		}
		void (^handler)(NSData *) = self.playoutHandler;
		if (played != nil && handler != nil) {
			handler(played);
		}
		return YES;
	}
}

- (NSArray<dispatch_block_t> *)recordFrames:(UInt32)frameCount time:(const AudioTimeStamp *)time
{
	NSMutableData *samples = [NSMutableData dataWithLength:frameCount * sizeof(int16_t)];
	NSArray<dispatch_block_t> *drained = [self readInputInto:samples];
	NFKRTCDeliverRecordedData deliver = self.delegate.deliverRecordedData;
	if (deliver != nil) {
		AudioBufferList list = [self bufferListOver:samples];
		UInt32 flags = 0;
		deliver(&flags, time, 1, frameCount, &list, NULL, nil);
	}
	return drained;
}

- (nullable NSMutableData *)playFrames:(UInt32)frameCount time:(const AudioTimeStamp *)time
{
	NFKRTCGetPlayoutData getPlayout = self.delegate.getPlayoutData;
	if (getPlayout == nil) {
		return nil;
	}
	NSMutableData *samples = [NSMutableData dataWithLength:frameCount * sizeof(int16_t)];
	AudioBufferList list = [self bufferListOver:samples];
	UInt32 flags = 0;
	return getPlayout(&flags, time, 0, frameCount, &list) == noErr ? samples : nil;
}

- (AudioBufferList)bufferListOver:(NSMutableData *)samples
{
	return (AudioBufferList){ .mNumberBuffers = 1,
							  .mBuffers = { { .mNumberChannels = 1, .mDataByteSize = (UInt32)samples.length, .mData = samples.mutableBytes } } };
}

#pragma mark RTCAudioDevice

- (double)deviceInputSampleRate { return self.sampleRate; }
- (double)deviceOutputSampleRate { return self.sampleRate; }
- (NSTimeInterval)inputIOBufferDuration { return 0.01; }
- (NSTimeInterval)outputIOBufferDuration { return 0.01; }
- (NSInteger)inputNumberOfChannels { return 1; }
- (NSInteger)outputNumberOfChannels { return 1; }
- (NSTimeInterval)inputLatency { return 0; }
- (NSTimeInterval)outputLatency { return 0; }

- (BOOL)initializeWithDelegate:(id<NFKRTCAudioDeviceDelegate>)delegate
{
	@synchronized (self) {
		self.delegate = delegate;
		self.initialized = YES;
	}
	return YES;
}

- (BOOL)terminateDevice
{
	@synchronized (self) {
		self.playing = NO;
		self.recording = NO;
		self.playoutInitialized = NO;
		self.recordingInitialized = NO;
		self.initialized = NO;
		self.delegate = nil;
	}
	return YES;
}

- (BOOL)initializePlayout
{
	@synchronized (self) {
		self.playoutInitialized = YES;
	}
	return YES;
}

- (BOOL)startPlayout
{
	@synchronized (self) {
		self.playing = YES;
		[self startThreadIfNeeded];
	}
	return YES;
}

- (BOOL)stopPlayout
{
	@synchronized (self) {
		self.playing = NO;
		self.playoutInitialized = NO;
	}
	return YES;
}

- (BOOL)initializeRecording
{
	@synchronized (self) {
		self.recordingInitialized = YES;
	}
	return YES;
}

- (BOOL)startRecording
{
	@synchronized (self) {
		self.recording = YES;
		[self startThreadIfNeeded];
	}
	return YES;
}

- (BOOL)stopRecording
{
	@synchronized (self) {
		self.recording = NO;
		self.recordingInitialized = NO;
	}
	return YES;
}

@end
