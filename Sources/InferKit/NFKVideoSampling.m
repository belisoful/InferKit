//
//  NFKVideoSampling.m
//  InferKit
//

#import <InferKit/NFKVideoSampling.h>
#import <InferKit/NFKRemoteTransport.h>
#import <InferKit/NFKErrors.h>
#import "NFKVideoFrameReader.h"

@implementation NFKVideoSampling

+ (nullable NSArray *)framesOfVideoAtURL:(NSURL *)url
								   count:(NSUInteger)count
								   error:(NSError * _Nullable *)outError
{
	NFKVideoFrameReader *reader = [[NFKVideoFrameReader alloc] initWithURL:url error:outError];
	if (reader == nil) {
		return nil;
	}
	double seconds = reader.durationSeconds;
	if (!(seconds > 0) || count == 0) {
		if (outError != NULL) {
			*outError = [NFKRemoteTransport errorWithCode:kNFKError_InferenceMissingInput reason:@"the clip has no duration to sample"];
		}
		return nil;
	}
	NSMutableArray *frames = [NSMutableArray array];
	for (NSUInteger index = 0; index < count; index++) {
		// A millisecond past the midpoint keeps a sample inside the frame its midpoint falls in
		// rather than on the edge between two, where a clip whose frames divide the count evenly
		// would land every sample.
		double at = MIN(seconds * ((double)index + 0.5) / (double)count + 0.001, seconds);
		NSError *frameError = nil;
		CGImageRef image = [reader copyImageAtSeconds:at error:&frameError];
		if (image == NULL) {
			if (frames.count > 0) {
				break;		// a clip shorter than its declared duration yields what it has
			}
			if (outError != NULL) {
				*outError = frameError;
			}
			return nil;
		}
		[frames addObject:(__bridge id)image];
		CGImageRelease(image);
	}
	return frames;
}

@end
