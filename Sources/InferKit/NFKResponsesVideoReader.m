//
//  NFKResponsesVideoReader.m
//  InferKit
//

#import "NFKResponsesVideoReader.h"
#import "NFKVideoFrameReader.h"
#import "NFKRemoteMediaSupport.h"
#import <CommonCrypto/CommonDigest.h>
#import <ImageIO/ImageIO.h>

static const uint32_t NFKVideoReadSampleRate = 24000;
// OpenAI's bounds on what one read carries. The model picks the interval and the rate, so the reader
// says when a read passes them and the model asks for less.
static const NSUInteger NFKVideoReadMaximumFrames = 16384;
static const NSUInteger NFKVideoReadMaximumAudioURLLength = 50u * 1024u * 1024u;
static const NSUInteger NFKVideoReadMaximumMediaLength = 512u * 1024u * 1024u - 1u;
// What one drawn frame may hold, 256 MiB at four bytes a pixel. An 8K frame is half of it.
static const double NFKVideoReadMaximumPixels = 8192.0 * 8192.0;
static NSString * const NFKVideoReadTooLarge =
	@"This read is too large to send. Ask for a shorter interval, fewer frames per second, or smaller frames.";

/*! The number under key, or fallback when there is none. */
static double NFKVideoReadNumber(id _Nullable object, NSString *key, double fallback)
{
	id value = [object isKindOfClass:NSDictionary.class] ? object[key] : nil;
	return [value isKindOfClass:NSNumber.class] && isfinite([value doubleValue]) ? [value doubleValue] : fallback;
}

@interface NFKResponsesVideoReader ()
@property (nonatomic, strong) NSURL *fileURL;
@property (nonatomic, strong, nullable) NFKVideoFrameReader *clip;
@end

@implementation NFKResponsesVideoReader

- (instancetype)initWithFileURL:(NSURL *)fileURL
{
	self = [super init];
	if (self != nil) {
		_fileURL = fileURL;
		NSData *path = [fileURL.path dataUsingEncoding:NSUTF8StringEncoding] ?: [NSData data];
		unsigned char digest[CC_SHA256_DIGEST_LENGTH];
		CC_SHA256(path.bytes, (CC_LONG)path.length, digest);
		NSMutableString *identifier = [NSMutableString stringWithString:@"video-"];
		for (NSUInteger index = 0; index < 8; index++) {
			[identifier appendFormat:@"%02x", digest[index]];
		}
		_videoIdentifier = [identifier copy];
	}
	return self;
}

- (NFKVideoFrameReader *)clip
{
	if (_clip == nil) {
		_clip = [[NFKVideoFrameReader alloc] initWithURL:self.fileURL error:NULL];
	}
	return _clip;
}

- (NSDictionary<NSString *, id> *)referencePart
{
	return @{ @"type": @"input_video_reference", @"execution": @"client", @"video_id": self.videoIdentifier };
}

+ (NSArray<NSDictionary *> *)unansweredCallsInItems:(nullable NSArray *)items
{
	NSMutableArray<NSDictionary *> *calls = [NSMutableArray array];
	NSMutableSet *answered = [NSMutableSet set];
	for (NSDictionary *item in [items isKindOfClass:NSArray.class] ? items : @[]) {
		if (![item isKindOfClass:NSDictionary.class] || ![item[@"call_id"] isKindOfClass:NSString.class]) {
			continue;
		}
		if ([@[ @"video_read_call_output", @"video_metadata_call_output" ] containsObject:item[@"type"] ?: @""]) {
			[answered addObject:item[@"call_id"]];
		} else if ([@[ @"video_read_call", @"video_metadata_call" ] containsObject:item[@"type"] ?: @""] && [item[@"execution"] isEqual:@"client"]) {
			[calls addObject:item];
		}
	}
	return [calls filteredArrayUsingPredicate:[NSPredicate predicateWithBlock:^BOOL(NSDictionary *call, NSDictionary *bindings) {
		return ![answered containsObject:call[@"call_id"]];
	}]];
}

- (NSDictionary<NSString *, id> *)outputItemForCall:(NSDictionary *)call
{
	BOOL metadata = [call[@"type"] isEqual:@"video_metadata_call"];
	NSMutableDictionary<NSString *, id> *item = [NSMutableDictionary dictionary];
	item[@"type"] = metadata ? @"video_metadata_call_output" : @"video_read_call_output";
	item[@"call_id"] = call[@"call_id"];
	item[@"execution"] = @"client";
	item[@"status"] = metadata ? nil : @"completed";
	if (call[@"video_id"] != nil && ![call[@"video_id"] isEqual:self.videoIdentifier]) {
		item[@"output"] = @"This app has no video with that video_id.";
	} else if (self.clip == nil || !(self.clip.durationSeconds > 0)) {
		item[@"output"] = @"The video could not be opened.";
	} else {
		item[@"output"] = metadata ? [self metadata] : [self mediaForRead:call];
	}
	return item;
}

- (NSDictionary<NSString *, id> *)metadata
{
	NSMutableDictionary<NSString *, id> *metadata = [NSMutableDictionary dictionary];
	metadata[@"duration_seconds"] = @(self.clip.durationSeconds);
	metadata[@"width"] = @((NSInteger)self.clip.displaySize.width);
	metadata[@"height"] = @((NSInteger)self.clip.displaySize.height);
	metadata[@"source_fps"] = self.clip.framesPerSecond > 0 ? @(self.clip.framesPerSecond) : nil;
	metadata[@"has_audio"] = @(self.clip.audioTrack != nil);
	return metadata;
}

/*! The {frames, audio} a read asked for, or the sentence that says why it has none. */
- (id)mediaForRead:(NSDictionary *)call
{
	double start = MAX(NFKVideoReadNumber(call, @"start_seconds", 0), 0);
	double end = MIN(NFKVideoReadNumber(call, @"end_seconds", self.clip.durationSeconds), self.clip.durationSeconds);
	if (!(start < end)) {
		return [NSString stringWithFormat:@"That interval holds no video. The video runs from 0 to %.3f seconds.", self.clip.durationSeconds];
	}
	NSArray *modalities = [call[@"modalities"] isKindOfClass:NSArray.class] ? call[@"modalities"] : @[ @"frames", @"audio" ];
	BOOL wantsFrames = [modalities containsObject:@"frames"];
	BOOL wantsAudio = [modalities containsObject:@"audio"];
	if (wantsAudio && !wantsFrames && self.clip.audioTrack == nil) {
		return @"The video has no sound.";
	}
	NSMutableDictionary<NSString *, id> *media = [NSMutableDictionary dictionary];
	NSString *failure = nil;
	NSUInteger length = 0;
	if (wantsAudio && self.clip.audioTrack != nil) {
		NSString *url = [self audioURLFrom:start to:end failure:&failure];
		if (url == nil) {
			return failure;
		}
		length = url.length;
		media[@"audio"] = @{ @"start_seconds": @(start), @"audio_url": url };
	}
	if (wantsFrames) {
		NSArray *frames = [self framesFor:call[@"frames"] from:start to:end mediaLength:length failure:&failure];
		if (frames == nil) {
			return failure;
		}
		media[@"frames"] = frames;
	}
	return media;
}

#pragma mark Frames

- (nullable NSArray<NSDictionary *> *)framesFor:(nullable NSDictionary *)options
										   from:(double)start
											 to:(double)end
									mediaLength:(NSUInteger)mediaLength
										failure:(NSString * _Nullable *)outFailure
{
	double rate = NFKVideoReadNumber(options, @"fps", 1);
	if (!(rate > 0)) {
		*outFailure = @"The frame rate must be above zero.";
		return nil;
	}
	if (ceil((end - start) * rate) > NFKVideoReadMaximumFrames || [self pixelsAskedFor:options] > NFKVideoReadMaximumPixels) {
		*outFailure = NFKVideoReadTooLarge;
		return nil;
	}
	NSMutableArray<NSDictionary *> *frames = [NSMutableArray array];
	for (NSUInteger index = 0; start + (double)index / rate < end; index++) {
		double at = start + (double)index / rate;
		NSString *url = nil;
		@autoreleasepool {
			url = [self frameURLAtSeconds:at options:options];
		}
		if (url == nil) {
			break;		// a clip shorter than its declared duration yields what it has
		}
		mediaLength += url.length;
		if (mediaLength > NFKVideoReadMaximumMediaLength) {
			*outFailure = NFKVideoReadTooLarge;
			return nil;
		}
		[frames addObject:@{ @"timestamp_seconds": @(at), @"image_url": url }];
	}
	if (frames.count == 0) {
		*outFailure = @"No frame in that interval could be decoded.";
		return nil;
	}
	return frames;
}

/*! The pixels of the size a read asks for, or zero when it asks for none and gets the frame's own. */
- (double)pixelsAskedFor:(nullable NSDictionary *)options
{
	NSDictionary *size = [options isKindOfClass:NSDictionary.class] ? options[@"size"] : nil;
	if (![size isKindOfClass:NSDictionary.class]) {
		return 0;
	}
	return MAX(NFKVideoReadNumber(size, @"width", self.clip.displaySize.width), 1)
		* MAX(NFKVideoReadNumber(size, @"height", self.clip.displaySize.height), 1);
}

- (nullable NSString *)frameURLAtSeconds:(double)seconds options:(nullable NSDictionary *)options
{
	// A millisecond in keeps a time that lands on a frame's first instant inside that frame.
	CGImageRef image = [self.clip copyImageAtSeconds:MIN(seconds + 0.001, self.clip.durationSeconds) error:NULL];
	if (image == NULL) {
		return nil;
	}
	CGImageRef drawn = [self copyImage:image options:options];
	CGImageRelease(image);
	NSMutableData *jpeg = [NSMutableData data];
	CGImageDestinationRef destination = drawn != NULL
		? CGImageDestinationCreateWithData((__bridge CFMutableDataRef)jpeg, CFSTR("public.jpeg"), 1, NULL) : NULL;
	BOOL written = NO;
	if (destination != NULL) {
		CGImageDestinationAddImage(destination, drawn, (__bridge CFDictionaryRef)@{ (id)kCGImageDestinationLossyCompressionQuality: @0.85 });
		written = CGImageDestinationFinalize(destination);
		CFRelease(destination);
	}
	CGImageRelease(drawn);
	return written ? [@"data:image/jpeg;base64," stringByAppendingString:[jpeg base64EncodedStringWithOptions:0]] : nil;
}

// The crop is in display pixels from the top left, scaled here to the decoded image, whose size can
// differ from the track's by its clean aperture. The crop comes before the resize.
- (nullable CGImageRef)copyImage:(CGImageRef)image options:(nullable NSDictionary *)options CF_RETURNS_RETAINED
{
	CGRect source = CGRectMake(0, 0, CGImageGetWidth(image), CGImageGetHeight(image));
	NSDictionary *crop = [options isKindOfClass:NSDictionary.class] ? options[@"crop"] : nil;
	if ([crop isKindOfClass:NSDictionary.class] && self.clip.displaySize.width > 0 && self.clip.displaySize.height > 0) {
		CGFloat across = source.size.width / self.clip.displaySize.width, down = source.size.height / self.clip.displaySize.height;
		CGRect asked = CGRectMake(NFKVideoReadNumber(crop, @"x", 0) * across, NFKVideoReadNumber(crop, @"y", 0) * down,
								  NFKVideoReadNumber(crop, @"width", 0) * across, NFKVideoReadNumber(crop, @"height", 0) * down);
		CGRect kept = CGRectIntersection(CGRectIntegral(asked), source);
		source = CGRectIsEmpty(kept) ? source : kept;
	}
	NSDictionary *size = [options isKindOfClass:NSDictionary.class] ? options[@"size"] : nil;
	size_t width = (size_t)MAX(NFKVideoReadNumber(size, @"width", source.size.width), 1);
	size_t height = (size_t)MAX(NFKVideoReadNumber(size, @"height", source.size.height), 1);
	CGColorSpaceRef colorSpace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
	CGContextRef context = CGBitmapContextCreate(NULL, width, height, 8, 0, colorSpace, (CGBitmapInfo)kCGImageAlphaNoneSkipLast);
	CGColorSpaceRelease(colorSpace);
	CGImageRef cropped = context != NULL ? CGImageCreateWithImageInRect(image, source) : NULL;
	CGImageRef drawn = NULL;
	if (cropped != NULL) {
		CGContextSetInterpolationQuality(context, kCGInterpolationHigh);
		CGContextDrawImage(context, CGRectMake(0, 0, width, height), cropped);
		drawn = CGBitmapContextCreateImage(context);
	}
	CGImageRelease(cropped);
	CGContextRelease(context);
	return drawn;
}

#pragma mark Audio

// The clip is laid out by each buffer's own time, so sound that starts after the interval does is
// preceded by silence and the audio lines up with start_seconds.
- (nullable NSString *)audioURLFrom:(double)start to:(double)end failure:(NSString * _Nullable *)outFailure
{
	// The service refuses audio under 12.5 milliseconds.
	NSUInteger sampleCount = (NSUInteger)MAX(llround((end - start) * NFKVideoReadSampleRate), llround(0.0125 * NFKVideoReadSampleRate));
	if (sampleCount * sizeof(int16_t) / 3 * 4 + 128 > NFKVideoReadMaximumAudioURLLength) {
		*outFailure = NFKVideoReadTooLarge;
		return nil;
	}
	NSMutableData *samples = [NSMutableData dataWithLength:sampleCount * sizeof(int16_t)];
	AVAssetReader *reader = [AVAssetReader assetReaderWithAsset:self.clip.asset error:NULL];
	NSDictionary *settings = @{ AVFormatIDKey: @(kAudioFormatLinearPCM), AVSampleRateKey: @(NFKVideoReadSampleRate), AVNumberOfChannelsKey: @1,
								AVLinearPCMBitDepthKey: @16, AVLinearPCMIsFloatKey: @NO, AVLinearPCMIsBigEndianKey: @NO,
								AVLinearPCMIsNonInterleaved: @NO };
	AVAssetReaderTrackOutput *output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:self.clip.audioTrack outputSettings:settings];
	if (reader != nil && [reader canAddOutput:output]) {
		[reader addOutput:output];
		reader.timeRange = CMTimeRangeFromTimeToTime(CMTimeMakeWithSeconds(start, 48000), CMTimeMakeWithSeconds(end, 48000));
		[reader startReading];
	}
	for (CMSampleBufferRef buffer = NULL; reader.status == AVAssetReaderStatusReading && (buffer = [output copyNextSampleBuffer]) != NULL; ) {
		[self copySamplesOf:buffer startingAt:start into:samples];
		CFRelease(buffer);
	}
	if (reader.status != AVAssetReaderStatusCompleted) {
		*outFailure = @"The sound in that interval could not be decoded.";
		return nil;
	}
	NSData *wav = NFKRemoteWAVFromPCM(samples, NFKVideoReadSampleRate, 1);
	return [@"data:audio/wav;base64," stringByAppendingString:[wav base64EncodedStringWithOptions:0]];
}

- (void)copySamplesOf:(CMSampleBufferRef)buffer startingAt:(double)start into:(NSMutableData *)samples
{
	CMBlockBufferRef block = CMSampleBufferGetDataBuffer(buffer);
	double at = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(buffer));
	if (block == NULL || !isfinite(at)) {
		return;
	}
	NSInteger capacity = (NSInteger)(samples.length / sizeof(int16_t));
	NSInteger count = (NSInteger)(CMBlockBufferGetDataLength(block) / sizeof(int16_t));
	NSInteger first = (NSInteger)llround((at - start) * NFKVideoReadSampleRate);
	NSInteger skipped = MAX(-first, 0);
	NSInteger kept = MIN(first + count, capacity) - (first + skipped);
	if (kept <= 0) {
		return;
	}
	CMBlockBufferCopyDataBytes(block, (size_t)skipped * sizeof(int16_t), (size_t)kept * sizeof(int16_t),
							   (int16_t *)samples.mutableBytes + first + skipped);
}

@end
