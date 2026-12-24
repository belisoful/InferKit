//
//  NFKAudioAssetTests.m
//  InferKitTests
//

#import <XCTest/XCTest.h>
#import <AVFoundation/AVFoundation.h>
#import <InferKit/NFKAudioAsset.h>
#import <InferKit/NFKErrors.h>
#import "../../Sources/InferKit/NFKRemoteMediaSupport.h"

@interface NFKAudioAssetTests : XCTestCase
@end

@implementation NFKAudioAssetTests

- (void)testFileURLFactoryLeavesMetadataUnknown
{
	NSURL *url = [NSURL fileURLWithPath:@"/clips/out.wav"];
	NFKAudioAsset *asset = [NFKAudioAsset audioAssetWithFileURL:url];
	XCTAssertEqualObjects(asset.fileURL, url);
	XCTAssertEqual(asset.durationSeconds, 0.0);
	XCTAssertEqual(asset.sampleRate, 0.0);
	XCTAssertEqual(asset.channelCount, 0);
}

- (void)testFullFactoryCarriesMetadata
{
	NSURL *url = [NSURL fileURLWithPath:@"/clips/out.wav"];
	NFKAudioAsset *asset = [NFKAudioAsset audioAssetWithFileURL:url
											   durationSeconds:3.5
													sampleRate:44100.0
												  channelCount:2];
	XCTAssertEqual(asset.durationSeconds, 3.5);
	XCTAssertEqual(asset.sampleRate, 44100.0);
	XCTAssertEqual(asset.channelCount, 2);
}

- (void)testEqualityAndImmutableCopy
{
	NSURL *url = [NSURL fileURLWithPath:@"/clips/out.wav"];
	NFKAudioAsset *a = [NFKAudioAsset audioAssetWithFileURL:url durationSeconds:3.5 sampleRate:44100 channelCount:2];
	NFKAudioAsset *b = [NFKAudioAsset audioAssetWithFileURL:url durationSeconds:3.5 sampleRate:44100 channelCount:2];
	NFKAudioAsset *c = [NFKAudioAsset audioAssetWithFileURL:url durationSeconds:3.5 sampleRate:48000 channelCount:2];
	XCTAssertEqualObjects(a, b);
	XCTAssertNotEqualObjects(a, c);
	XCTAssertEqual([a copy], a, @"an immutable value copies to itself");
}

#pragma mark Clips held in memory

/*! count 32-bit float samples, each its index over count. */
- (NSData *)samplesOfCount:(NSUInteger)count
{
	NSMutableData *samples = [NSMutableData dataWithLength:count * sizeof(float)];
	float *values = samples.mutableBytes;
	for (NSUInteger index = 0; index < count; index++) {
		values[index] = (float)index / (float)count - 0.5f;
	}
	return samples;
}

- (NSURL *)temporaryURLNamed:(NSString *)name
{
	return [[NSURL fileURLWithPath:NSTemporaryDirectory()]
		URLByAppendingPathComponent:[NSString stringWithFormat:@"%@-%@", NSUUID.UUID.UUIDString, name]];
}

- (void)assertUnreadable:(NFKAudioAsset *)asset reason:(NSString *)reason
{
	NSError *error = nil;
	XCTAssertNil([asset fileDataWithError:&error], @"%@", reason);
	XCTAssertEqualObjects(error.domain, NFKInferenceErrorDomain, @"%@", reason);
	XCTAssertEqual(error.code, kNFKError_InferenceUnreadableInput, @"%@: %@", reason, error);
	XCTAssertNil([asset fileDataWithError:NULL], @"%@", reason);
}

- (void)testAClipHeldInMemoryCarriesItsSamplesAndTheirDuration
{
	NSMutableData *samples = [[self samplesOfCount:96000] mutableCopy];
	NFKAudioAsset *asset = [NFKAudioAsset audioAssetWithPCMData:samples sampleRate:48000 channelCount:2];
	NSData *held = [samples copy];
	[samples setLength:0];
	XCTAssertEqualObjects(asset.PCMData, held, @"the clip keeps its own copy");
	XCTAssertNil(asset.fileURL);
	XCTAssertEqual(asset.sampleRate, 48000.0);
	XCTAssertEqual(asset.channelCount, 2);
	XCTAssertEqual(asset.durationSeconds, 1.0);
	XCTAssertNil([NFKAudioAsset audioAssetWithFileURL:[NSURL fileURLWithPath:@"/clips/out.wav"]].PCMData);
}

- (void)testAClipHeldInMemoryGivesAFloatWaveOfItsSamples
{
	NSData *samples = [self samplesOfCount:3000];
	NFKAudioAsset *asset = [NFKAudioAsset audioAssetWithPCMData:samples sampleRate:22050 channelCount:2];
	NSError *error = nil;
	NSData *file = [asset fileDataWithError:&error];
	XCTAssertNotNil(file, @"%@", error);
	XCTAssertEqual(file.length, 56 + samples.length);
	XCTAssertEqualObjects([file subdataWithRange:NSMakeRange(56, samples.length)], samples);

	NSURL *url = [self temporaryURLNamed:@"clip.wav"];
	XCTAssertTrue([file writeToURL:url atomically:YES]);
	AVAudioFile *decoded = [[AVAudioFile alloc] initForReading:url commonFormat:AVAudioPCMFormatFloat32 interleaved:YES error:&error];
	XCTAssertNotNil(decoded, @"%@", error);
	XCTAssertEqual(decoded.fileFormat.sampleRate, 22050.0);
	XCTAssertEqual(decoded.fileFormat.channelCount, 2u);
	XCTAssertEqual(decoded.length, 1500);
	AVAudioPCMBuffer *buffer = [[AVAudioPCMBuffer alloc] initWithPCMFormat:decoded.processingFormat frameCapacity:1500];
	XCTAssertTrue([decoded readIntoBuffer:buffer error:&error], @"%@", error);
	XCTAssertEqual(buffer.frameLength, 1500u);
	XCTAssertEqual(memcmp(buffer.floatChannelData[0], samples.bytes, samples.length), 0, @"Core Audio decodes the samples as given");
	[NSFileManager.defaultManager removeItemAtURL:url error:NULL];
}

- (void)testAFileClipGivesItsFilesBytes
{
	NSURL *url = [self temporaryURLNamed:@"clip.bin"];
	NSData *bytes = [@"the file as stored" dataUsingEncoding:NSUTF8StringEncoding];
	XCTAssertTrue([bytes writeToURL:url atomically:YES]);
	NSError *error = nil;
	XCTAssertEqualObjects([[NFKAudioAsset audioAssetWithFileURL:url] fileDataWithError:&error], bytes, @"%@", error);
	[NSFileManager.defaultManager removeItemAtURL:url error:NULL];

	NFKAudioAsset *absent = [NFKAudioAsset audioAssetWithFileURL:url];
	XCTAssertNil([absent fileDataWithError:&error]);
	XCTAssertEqual(error.code, kNFKError_InferenceUnreadableInput);
	XCTAssertEqualObjects(error.userInfo[NSURLErrorKey], url);
	XCTAssertEqualObjects([error.userInfo[NSUnderlyingErrorKey] domain], NSCocoaErrorDomain);
}

- (void)testAClipThatCannotBeReadIsAnUnreadableInput
{
	NSData *samples = [self samplesOfCount:8];
	[self assertUnreadable:[NFKAudioAsset audioAssetWithFileURL:nil durationSeconds:1 sampleRate:16000 channelCount:1]
					reason:@"neither a file nor samples"];
	[self assertUnreadable:[NFKAudioAsset audioAssetWithPCMData:[NSData data] sampleRate:16000 channelCount:1] reason:@"no samples"];
	[self assertUnreadable:[NFKAudioAsset audioAssetWithPCMData:samples sampleRate:16000 channelCount:3] reason:@"a part of a frame"];
	[self assertUnreadable:[NFKAudioAsset audioAssetWithPCMData:[samples subdataWithRange:NSMakeRange(0, 30)] sampleRate:16000 channelCount:1]
					reason:@"a part of a sample"];
	[self assertUnreadable:[NFKAudioAsset audioAssetWithPCMData:samples sampleRate:0 channelCount:1] reason:@"no sample rate"];
	[self assertUnreadable:[NFKAudioAsset audioAssetWithPCMData:samples sampleRate:NAN channelCount:1] reason:@"a rate that is no number"];
	[self assertUnreadable:[NFKAudioAsset audioAssetWithPCMData:samples sampleRate:16000 channelCount:0] reason:@"no channels"];
	XCTAssertEqual([NFKAudioAsset audioAssetWithPCMData:samples sampleRate:16000 channelCount:3].durationSeconds, 0.0);
}

- (void)testAnEngineThatReadsAFileGetsOneForAClipHeldInMemory
{
	NFKAudioAsset *held = [NFKAudioAsset audioAssetWithPCMData:[self samplesOfCount:64] sampleRate:16000 channelCount:1];
	BOOL written = NO;
	NSError *error = nil;
	NSURL *url = NFKAudioAssetReadableFileURL(held, &written, &error);
	XCTAssertNotNil(url, @"%@", error);
	XCTAssertTrue(written);
	XCTAssertEqualObjects(url.pathExtension, @"wav");
	XCTAssertEqualObjects([NSData dataWithContentsOfURL:url], [held fileDataWithError:NULL]);
	[NSFileManager.defaultManager removeItemAtURL:url error:NULL];

	NSURL *stored = [NSURL fileURLWithPath:@"/clips/out.wav"];
	XCTAssertEqualObjects(NFKAudioAssetReadableFileURL([NFKAudioAsset audioAssetWithFileURL:stored], &written, &error), stored);
	XCTAssertFalse(written, @"a file clip is read where it is");

	NFKAudioAsset *broken = [NFKAudioAsset audioAssetWithPCMData:[self samplesOfCount:8] sampleRate:16000 channelCount:3];
	XCTAssertNil(NFKAudioAssetReadableFileURL(broken, &written, &error));
	XCTAssertEqual(error.code, kNFKError_InferenceUnreadableInput);
	XCTAssertFalse(written);
}

- (void)testClipsHeldInMemoryCompareByTheirSamples
{
	NFKAudioAsset *a = [NFKAudioAsset audioAssetWithPCMData:[self samplesOfCount:64] sampleRate:16000 channelCount:1];
	NFKAudioAsset *b = [NFKAudioAsset audioAssetWithPCMData:[self samplesOfCount:64] sampleRate:16000 channelCount:1];
	NFKAudioAsset *c = [NFKAudioAsset audioAssetWithPCMData:[self samplesOfCount:32] sampleRate:16000 channelCount:1];
	NFKAudioAsset *d = [NFKAudioAsset audioAssetWithPCMData:[self samplesOfCount:64] sampleRate:16000 channelCount:2];
	XCTAssertEqualObjects(a, b);
	XCTAssertEqual(a.hash, b.hash);
	XCTAssertNotEqualObjects(a, c);
	XCTAssertNotEqualObjects(a, d);
	XCTAssertEqual([a copy], a);
}

@end
