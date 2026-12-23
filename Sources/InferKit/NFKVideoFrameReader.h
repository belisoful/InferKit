//
//  NFKVideoFrameReader.h
//  InferKit
//
//  One opened clip: what its tracks say, and its frames by time. NFKVideoSampling and the Responses
//  backend's own video reads decode through it. Private to the core.
//

#import <Foundation/Foundation.h>
#import <AVFoundation/AVFoundation.h>

NS_ASSUME_NONNULL_BEGIN

@interface NFKVideoFrameReader : NSObject

/*! Opens the clip and loads its duration and tracks, or nil with an error for a clip that cannot be
	read. Blocks. */
- (nullable instancetype)initWithURL:(NSURL *)url error:(NSError * _Nullable *)outError NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;

@property (nonatomic, readonly) AVURLAsset *asset;

/*! The clip's length in seconds, 0 when it declares none. */
@property (nonatomic, readonly) double durationSeconds;

/*! The first video track's nominal rate, 0 when the clip has none or does not say. */
@property (nonatomic, readonly) double framesPerSecond;

/*! The first video track's size as it displays, its preferred transform applied; zero for a clip with
	no video. */
@property (nonatomic, readonly) CGSize displaySize;

/*! The first audio track, or nil for a silent clip. */
@property (nonatomic, readonly, nullable) AVAssetTrack *audioTrack;

/*! The frame showing at a time, upright, or NULL with an error. */
- (nullable CGImageRef)copyImageAtSeconds:(double)seconds error:(NSError * _Nullable *)outError CF_RETURNS_RETAINED;

@end

NS_ASSUME_NONNULL_END
