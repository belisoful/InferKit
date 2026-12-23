//
//  NFKVideoFrameReader.m
//  InferKit
//

#import "NFKVideoFrameReader.h"
#import <InferKit/NFKRemoteTransport.h>
#import <InferKit/NFKErrors.h>

/*! Loads the keys and waits. The synchronous accessors are deprecated; this call blocks by contract. */
static void NFKVideoFrameReaderLoad(id<AVAsynchronousKeyValueLoading> source, NSArray<NSString *> *keys)
{
	dispatch_semaphore_t loaded = dispatch_semaphore_create(0);
	[source loadValuesAsynchronouslyForKeys:keys completionHandler:^{
		dispatch_semaphore_signal(loaded);
	}];
	dispatch_semaphore_wait(loaded, DISPATCH_TIME_FOREVER);
}

@interface NFKVideoFrameReader ()
@property (nonatomic, strong) AVAssetImageGenerator *generator;
@end

@implementation NFKVideoFrameReader

- (nullable instancetype)initWithURL:(NSURL *)url error:(NSError * _Nullable *)outError
{
	self = [super init];
	if (self == nil) {
		return nil;
	}
	_asset = [AVURLAsset URLAssetWithURL:url options:nil];
	NFKVideoFrameReaderLoad(_asset, @[ @"duration", @"tracks" ]);
	NSError *loadError = nil;
	if ([_asset statusOfValueForKey:@"duration" error:&loadError] != AVKeyValueStatusLoaded || CMTIME_IS_INVALID(_asset.duration)) {
		if (outError != NULL) {
			*outError = loadError ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceMissingInput reason:@"the clip could not be read"];
		}
		return nil;
	}
	double seconds = CMTimeGetSeconds(_asset.duration);
	_durationSeconds = isfinite(seconds) && seconds > 0 ? seconds : 0;
	if ([_asset statusOfValueForKey:@"tracks" error:NULL] == AVKeyValueStatusLoaded) {
		_audioTrack = [_asset tracksWithMediaType:AVMediaTypeAudio].firstObject;
		[self readVideoTrack:[_asset tracksWithMediaType:AVMediaTypeVideo].firstObject];
	}
	return self;
}

- (void)readVideoTrack:(nullable AVAssetTrack *)track
{
	if (track == nil) {
		return;
	}
	NSArray<NSString *> *keys = @[ @"nominalFrameRate", @"naturalSize", @"preferredTransform" ];
	NFKVideoFrameReaderLoad(track, keys);
	for (NSString *key in keys) {
		if ([track statusOfValueForKey:key error:NULL] != AVKeyValueStatusLoaded) {
			return;
		}
	}
	_framesPerSecond = track.nominalFrameRate;
	CGSize size = track.naturalSize;
	CGRect displayed = CGRectApplyAffineTransform(CGRectMake(0, 0, size.width, size.height), track.preferredTransform);
	_displaySize = CGSizeMake(round(displayed.size.width), round(displayed.size.height));
}

- (AVAssetImageGenerator *)generator
{
	if (_generator == nil) {
		// A sample time that lands exactly on a frame boundary is ambiguous under a zero tolerance and
		// can stall the generator; half a frame either way resolves it to the frame the time falls in.
		CMTime halfFrame = CMTimeMakeWithSeconds(0.5 / (self.framesPerSecond > 0 ? self.framesPerSecond : 30.0), 600);
		_generator = [[AVAssetImageGenerator alloc] initWithAsset:self.asset];
		_generator.appliesPreferredTrackTransform = YES;
		_generator.requestedTimeToleranceBefore = halfFrame;
		_generator.requestedTimeToleranceAfter = halfFrame;
	}
	return _generator;
}

- (nullable CGImageRef)copyImageAtSeconds:(double)seconds error:(NSError * _Nullable *)outError
{
	NSError *frameError = nil;
	CMTime time = CMTimeMakeWithSeconds(seconds, 600);
	CGImageRef image = [self.generator copyCGImageAtTime:time actualTime:NULL error:&frameError];
	// A hardware decode session can come up broken when the GPU has just been under another load
	// (measured: kVTVideoDecoderMalfunctionErr right after a large model ran on it), and the next
	// session works; one fresh generator is the retry.
	if (image == NULL && [frameError.domain isEqualToString:AVFoundationErrorDomain] && frameError.code == AVErrorDecodeFailed) {
		self.generator = nil;
		image = [self.generator copyCGImageAtTime:time actualTime:NULL error:&frameError];
	}
	if (image == NULL && outError != NULL) {
		*outError = frameError ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"no frame could be decoded"];
	}
	return image;
}

@end
