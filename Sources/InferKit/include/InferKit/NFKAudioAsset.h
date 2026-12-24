//
//  NFKAudioAsset.h
//  InferKit
//

#ifndef NFKAudioAsset_h
#define NFKAudioAsset_h

#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/*!
	@class      NFKAudioAsset
	@abstract   A clip that flows through inference as an audio input or output.
	@discussion A clip is a media file, or samples held in memory.

				A file clip is a generated clip a text-to-speech or music model returns as a file
				URL, or a source clip a transcription or audio-to-audio model reads. The file is the
				identity; duration, sample rate, and channel count are optional metadata a producer
				fills when known (0 when not). A consumer opens fileURL with AVFoundation to decode
				or play it. The shipped backends return file clips.

				An in-memory clip holds its samples in PCMData, with the sample rate and channel
				count that describe them. Its fileURL is nil. A backend reads it as it reads a file
				of the same samples, and fileDataWithError: gives that file's bytes to an engine
				that takes a file.

				Samples also travel under the audio key as an AVAudioPCMBuffer, which states its
				own format, the same way an image input is a CVPixelBuffer or a texture.
*/
@interface NFKAudioAsset : NSObject <NSCopying>

/*! The clip's media file, or nil for a clip held in memory. */
@property (nonatomic, readonly, nullable) NSURL *fileURL;

/*! The samples of a clip held in memory: 32-bit float PCM in the host's byte order, interleaved frame
	by frame, sampleRate frames a second in channelCount channels. Nil for a file clip. Introduced in
	InferKit 0.4.0. */
@property (nonatomic, readonly, nullable) NSData *PCMData;

/*! The clip's duration in seconds, or 0 when unknown. */
@property (nonatomic, readonly) double durationSeconds;

/*! The clip's sample rate in hertz, or 0 when unknown. */
@property (nonatomic, readonly) double sampleRate;

/*! The clip's channel count, or 0 when unknown. */
@property (nonatomic, readonly) NSInteger channelCount;

+ (instancetype)audioAssetWithFileURL:(NSURL *)fileURL;

+ (instancetype)audioAssetWithFileURL:(nullable NSURL *)fileURL
					  durationSeconds:(double)durationSeconds
						   sampleRate:(double)sampleRate
						  channelCount:(NSInteger)channelCount;

- (instancetype)initWithFileURL:(nullable NSURL *)fileURL
				durationSeconds:(double)durationSeconds
					 sampleRate:(double)sampleRate
					channelCount:(NSInteger)channelCount NS_DESIGNATED_INITIALIZER;

/*!
	@method     audioAssetWithPCMData:sampleRate:channelCount:
	@abstract   A clip held in memory.
	@discussion durationSeconds is the frame count over the sample rate. The clip is read when a
				backend runs: a sample rate or channel count below 1, data that is empty, and data
				that is not a whole number of frames fail that run with
				kNFKError_InferenceUnreadableInput. Introduced in InferKit 0.4.0.
	@param      PCMData       32-bit float samples in the host's byte order, interleaved frame by frame.
	@param      sampleRate    The frames a second the samples were taken at.
	@param      channelCount  The channels in each frame.
*/
+ (instancetype)audioAssetWithPCMData:(NSData *)PCMData
						   sampleRate:(double)sampleRate
						  channelCount:(NSInteger)channelCount;

- (instancetype)initWithPCMData:(NSData *)PCMData
					 sampleRate:(double)sampleRate
					channelCount:(NSInteger)channelCount NS_DESIGNATED_INITIALIZER;

/*!
	@method     fileDataWithError:
	@abstract   The clip as the bytes of an audio file.
	@discussion - A file clip → the bytes of its file, as stored.
				- A clip held in memory → a WAV file of its 32-bit float samples.

				Fails with kNFKError_InferenceUnreadableInput in NFKInferenceErrorDomain for a clip
				with neither a file nor samples, a file that cannot be read (its URL under
				NSURLErrorKey, the read's error under NSUnderlyingErrorKey), and samples the sample
				rate and channel count do not describe. Introduced in InferKit 0.4.0.
*/
- (nullable NSData *)fileDataWithError:(NSError * _Nullable *)error;

- (instancetype)init NS_UNAVAILABLE;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKAudioAsset_h */
