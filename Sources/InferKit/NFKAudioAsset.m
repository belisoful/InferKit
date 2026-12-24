//
//  NFKAudioAsset.m
//  InferKit
//

#import "NFKAudioAsset.h"
#import "NFKErrors.h"

@implementation NFKAudioAsset

+ (instancetype)audioAssetWithFileURL:(NSURL *)fileURL
{
	return [[self alloc] initWithFileURL:fileURL durationSeconds:0 sampleRate:0 channelCount:0];
}

+ (instancetype)audioAssetWithFileURL:(nullable NSURL *)fileURL
					  durationSeconds:(double)durationSeconds
						   sampleRate:(double)sampleRate
						  channelCount:(NSInteger)channelCount
{
	return [[self alloc] initWithFileURL:fileURL
						 durationSeconds:durationSeconds
							  sampleRate:sampleRate
							 channelCount:channelCount];
}

- (instancetype)initWithFileURL:(nullable NSURL *)fileURL
				durationSeconds:(double)durationSeconds
					 sampleRate:(double)sampleRate
					channelCount:(NSInteger)channelCount
{
	self = [super init];
	if (self != nil) {
		_fileURL = [fileURL copy];
		_durationSeconds = durationSeconds;
		_sampleRate = sampleRate;
		_channelCount = channelCount;
	}
	return self;
}

+ (instancetype)audioAssetWithPCMData:(NSData *)PCMData
						   sampleRate:(double)sampleRate
						  channelCount:(NSInteger)channelCount
{
	return [[self alloc] initWithPCMData:PCMData sampleRate:sampleRate channelCount:channelCount];
}

- (instancetype)initWithPCMData:(NSData *)PCMData
					 sampleRate:(double)sampleRate
					channelCount:(NSInteger)channelCount
{
	self = [super init];
	if (self != nil) {
		_PCMData = [PCMData copy];
		_sampleRate = sampleRate;
		_channelCount = channelCount;
		_durationSeconds = [self.class describesFrames:PCMData.length sampleRate:sampleRate channelCount:channelCount]
			? (double)(PCMData.length / (sizeof(float) * (NSUInteger)channelCount)) / sampleRate : 0;
	}
	return self;
}

/*! Whether byteCount bytes are one or more whole frames of 32-bit float samples at the rate and count. */
+ (BOOL)describesFrames:(NSUInteger)byteCount sampleRate:(double)sampleRate channelCount:(NSInteger)channelCount
{
	if (!(sampleRate >= 1) || !isfinite(sampleRate) || channelCount < 1 || channelCount > UINT16_MAX || byteCount == 0) {
		return NO;
	}
	return byteCount % (sizeof(float) * (NSUInteger)channelCount) == 0;
}

#pragma mark File bytes

- (nullable NSData *)fileDataWithError:(NSError * _Nullable *)error
{
	NSData *samples = self.PCMData;
	if (samples != nil) {
		return [self waveDataForSamples:samples error:error];
	}
	NSURL *url = self.fileURL;
	if (url == nil) {
		[self.class unreadable:error reason:@"the NFKAudioAsset has neither a file URL nor samples" userInfo:nil];
		return nil;
	}
	NSError *readError = nil;
	NSData *bytes = [NSData dataWithContentsOfURL:url options:0 error:&readError];
	if (bytes == nil) {
		NSMutableDictionary<NSErrorUserInfoKey, id> *userInfo = [NSMutableDictionary dictionaryWithObject:url forKey:NSURLErrorKey];
		userInfo[NSUnderlyingErrorKey] = readError;
		[self.class unreadable:error reason:[NSString stringWithFormat:@"the NFKAudioAsset's file cannot be read: %@", url.path]
					  userInfo:userInfo];
	}
	return bytes;
}

/*! A WAV file of 32-bit float samples: the format chunk, the fact chunk a non-integer format carries,
	and the samples as they are stored. */
- (nullable NSData *)waveDataForSamples:(NSData *)samples error:(NSError * _Nullable *)error
{
	const uint32_t headerLength = 56;
	if (![self.class describesFrames:samples.length sampleRate:self.sampleRate channelCount:self.channelCount]) {
		[self.class unreadable:error
						reason:[NSString stringWithFormat:@"the NFKAudioAsset holds %lu bytes of samples, which are not whole frames of "
								@"32-bit float samples in %ld channels at %g Hz", (unsigned long)samples.length,
								(long)self.channelCount, self.sampleRate]
					  userInfo:nil];
		return nil;
	}
	if (samples.length > UINT32_MAX - headerLength || self.sampleRate > UINT32_MAX / (sizeof(float) * (double)self.channelCount)) {
		[self.class unreadable:error reason:@"the NFKAudioAsset's samples are past the 4 GB a WAV file holds" userInfo:nil];
		return nil;
	}
	uint16_t channels = (uint16_t)self.channelCount;
	uint32_t rate = (uint32_t)llround(self.sampleRate);
	uint16_t blockAlign = (uint16_t)(channels * sizeof(float));
	uint32_t dataLength = (uint32_t)samples.length;

	NSMutableData *file = [NSMutableData dataWithCapacity:headerLength + dataLength];
	void (^appendTag)(const char *) = ^(const char *tag) { [file appendBytes:tag length:4]; };
	void (^append32)(uint32_t) = ^(uint32_t value) { uint32_t little = CFSwapInt32HostToLittle(value); [file appendBytes:&little length:4]; };
	void (^append16)(uint16_t) = ^(uint16_t value) { uint16_t little = CFSwapInt16HostToLittle(value); [file appendBytes:&little length:2]; };
	const uint16_t IEEEFloat = 3;
	appendTag("RIFF");
	append32(headerLength - 8 + dataLength);
	appendTag("WAVE");
	appendTag("fmt ");
	append32(16);
	append16(IEEEFloat);
	append16(channels);
	append32(rate);
	append32(rate * blockAlign);
	append16(blockAlign);
	append16(8 * sizeof(float));
	appendTag("fact");
	append32(4);
	append32(dataLength / blockAlign);
	appendTag("data");
	append32(dataLength);
	[file appendData:samples];
	return file;
}

+ (BOOL)unreadable:(NSError * _Nullable *)error reason:(NSString *)reason userInfo:(nullable NSDictionary<NSErrorUserInfoKey, id> *)userInfo
{
	if (error != NULL) {
		NSMutableDictionary<NSErrorUserInfoKey, id> *info = [NSMutableDictionary dictionaryWithDictionary:userInfo ?: @{}];
		info[NSLocalizedDescriptionKey] = reason;
		*error = [NSError errorWithDomain:NFKInferenceErrorDomain code:kNFKError_InferenceUnreadableInput userInfo:info];
	}
	return NO;
}

- (id)copyWithZone:(NSZone *)zone
{
	// Immutable.
	return self;
}

- (BOOL)isEqual:(id)object
{
	if (self == object) {
		return YES;
	}
	if (![object isKindOfClass:NFKAudioAsset.class]) {
		return NO;
	}
	NFKAudioAsset *other = object;
	return (self.fileURL == other.fileURL || [self.fileURL isEqual:other.fileURL])
		&& (self.PCMData == other.PCMData || [self.PCMData isEqual:other.PCMData])
		&& self.durationSeconds == other.durationSeconds
		&& self.sampleRate == other.sampleRate
		&& self.channelCount == other.channelCount;
}

- (NSUInteger)hash
{
	return self.fileURL.hash ^ self.PCMData.length ^ (NSUInteger)self.durationSeconds ^ (NSUInteger)self.channelCount;
}

@end
