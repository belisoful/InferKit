//
//  NFKRemoteMediaSupport.m
//  InferKit
//

#import "NFKRemoteMediaSupport.h"
#import <InferKit/NFKRemoteFileStore.h>
#import <InferKit/NFKInferenceRequest.h>
#import <InferKit/NFKInferenceKeys.h>
#import <InferKit/NFKImageCoding.h>
#import <InferKit/NFKVideoSampling.h>
#import <InferKit/NFKAudioAsset.h>
#import <InferKit/NFKVideoAsset.h>
#import <InferKit/NFKRemoteTransport.h>
#import <InferKit/NFKErrors.h>

static const NSUInteger NFKRemoteDefaultVideoFrameCount = 8;

@implementation NFKRemoteAudioClip

- (instancetype)initWithData:(NSData *)data format:(NSString *)format sampleRate:(double)sampleRate
{
	self = [super init];
	if (self != nil) {
		_data = [data copy];
		_format = [format copy];
		_sampleRate = sampleRate;
	}
	return self;
}

@end

@interface NFKRemoteAttachments ()
@property (nonatomic, copy, readwrite) NSArray<NSData *> *imagePNGs;
@property (nonatomic, copy, readwrite) NSArray<NFKRemoteAudioClip *> *audioClips;
@property (nonatomic, copy, readwrite) NSArray<NSDictionary<NSString *, id> *> *documents;
@property (nonatomic, copy, readwrite, nullable) NSData *videoData;
@property (nonatomic, copy, readwrite, nullable) NSString *videoFormat;
@end

@implementation NFKRemoteAttachments

+ (nullable instancetype)attachmentsForRequest:(NFKInferenceRequest *)request error:(NSError * _Nullable *)outError
{
	return [self attachmentsForRequest:request keepsVideo:NO error:outError];
}

+ (nullable instancetype)attachmentsForRequest:(NFKInferenceRequest *)request
									keepsVideo:(BOOL)keepsVideo
										 error:(NSError * _Nullable *)outError
{
	NFKRemoteAttachments *attachments = [[self alloc] init];

	NSMutableArray<NSData *> *images = [NSMutableArray array];
	NSMutableArray *sources = [NSMutableArray array];
	id first = [request inputForKey:NFKInputImage];
	if (first != nil) {
		[sources addObject:first];
	}
	id more = [request inputForKey:NFKInputImages];
	if (more != nil && ![more isKindOfClass:NSArray.class]) {
		return [self fail:outError reason:@"the images under NFKInputImages are not in an array; one image goes under NFKInputImage"];
	}
	if (more != nil) {
		[sources addObjectsFromArray:more];
	}
	for (id image in sources) {
		NSData *png = [NFKImageCoding PNGDataForImage:image];
		if (png == nil) {
			return [self fail:outError reason:@"an image under NFKInputImage or NFKInputImages is not a CGImage, a BGRA, RGBA, or 8-bit 4:2:0 CVPixelBuffer, or a BGRA/RGBA texture"];
		}
		[images addObject:png];
	}

	id video = [request inputForKey:NFKInputVideo];
	if (video != nil) {
		NSURL *videoURL = [video isKindOfClass:NFKVideoAsset.class] ? [(NFKVideoAsset *)video fileURL]
			: [video isKindOfClass:NSURL.class] ? video : nil;
		if (videoURL == nil) {
			return [self fail:outError reason:@"the video under NFKInputVideo has no file to read"];
		}
		NSNumber *requested = request.parameters[NFKParameterVideoFrameCount];
		if (keepsVideo && ![requested isKindOfClass:NSNumber.class]) {
			attachments.videoData = [NSData dataWithContentsOfURL:videoURL];
			if (attachments.videoData == nil) {
				return [self fail:outError reason:@"the video under NFKInputVideo could not be read"];
			}
			attachments.videoFormat = videoURL.pathExtension.length > 0 ? videoURL.pathExtension.lowercaseString : @"mp4";
		} else if (![self addFramesOfVideoAtURL:videoURL requested:requested to:images error:outError]) {
			return nil;
		}
	}
	attachments.imagePNGs = images;
	return [self attachmentsFinishingAudioAndDocuments:attachments request:request error:outError];
}

+ (BOOL)addFramesOfVideoAtURL:(NSURL *)videoURL
					requested:(nullable NSNumber *)requested
						   to:(NSMutableArray<NSData *> *)images
						error:(NSError * _Nullable *)outError
{
	NSUInteger count = [requested isKindOfClass:NSNumber.class] && requested.integerValue > 0
		? (NSUInteger)requested.integerValue : NFKRemoteDefaultVideoFrameCount;
	NSError *sampleError = nil;
	NSArray *frames = [NFKVideoSampling framesOfVideoAtURL:videoURL count:count error:&sampleError];
	if (frames == nil) {
		return [self fail:outError reason:[NSString stringWithFormat:@"the video under NFKInputVideo could not be sampled: %@",
										   sampleError.localizedDescription ?: @"unknown"]] != nil;
	}
	for (id frame in frames) {
		NSData *png = [NFKImageCoding PNGDataForImage:frame];
		if (png != nil) {
			[images addObject:png];
		}
	}
	return YES;
}

+ (nullable instancetype)attachmentsFinishingAudioAndDocuments:(NFKRemoteAttachments *)attachments
													   request:(NFKInferenceRequest *)request
														 error:(NSError * _Nullable *)outError
{
	NSMutableArray<NFKRemoteAudioClip *> *clips = [NSMutableArray array];
	NSMutableArray *recordings = [NSMutableArray array];
	id audio = [request inputForKey:NFKInputAudio];
	if (audio != nil) {
		[recordings addObject:audio];
	}
	id moreAudio = [request inputForKey:NFKInputAudios];
	if (moreAudio != nil && ![moreAudio isKindOfClass:NSArray.class]) {
		return [self fail:outError reason:@"the clips under NFKInputAudios are not in an array; one clip goes under NFKInputAudio"];
	}
	if (moreAudio != nil) {
		[recordings addObjectsFromArray:moreAudio];
	}
	for (id recording in recordings) {
		NFKRemoteAudioClip *clip = [self clipForRecording:recording error:outError];
		if (clip == nil) {
			return nil;
		}
		[clips addObject:clip];
	}
	attachments.audioClips = clips;

	NSMutableArray<NSDictionary<NSString *, id> *> *documents = [NSMutableArray array];
	NSMutableArray *documentSources = [NSMutableArray array];
	id document = [request inputForKey:NFKInputDocument];
	if (document != nil) {
		[documentSources addObject:document];
	}
	id moreDocuments = [request inputForKey:NFKInputDocuments];
	if (moreDocuments != nil && ![moreDocuments isKindOfClass:NSArray.class]) {
		return [self fail:outError reason:@"the documents under NFKInputDocuments are not in an array; one document goes under NFKInputDocument"];
	}
	if (moreDocuments != nil) {
		[documentSources addObjectsFromArray:moreDocuments];
	}
	NSSet<NSString *> *textExtensions = [NSSet setWithArray:@[ @"txt", @"md", @"markdown", @"csv", @"json", @"html", @"xml" ]];
	for (id source in documentSources) {
		if ([source isKindOfClass:NSURL.class]) {
			NSData *data = [NSData dataWithContentsOfURL:source];
			if (data == nil) {
				return [self fail:outError reason:[NSString stringWithFormat:@"the document at %@ could not be read", [source path]]];
			}
			NSString *name = [(NSURL *)source lastPathComponent];
			BOOL isText = [textExtensions containsObject:[(NSURL *)source pathExtension].lowercaseString];
			[documents addObject:@{ @"data": data, @"filename": name.length > 0 ? name : @"document.pdf",
									@"mediaType": isText ? @"text/plain" : @"application/pdf" }];
		} else if ([source isKindOfClass:NSData.class]) {
			[documents addObject:@{ @"data": source, @"filename": @"document.pdf", @"mediaType": @"application/pdf" }];
		} else if ([source isKindOfClass:NFKRemoteFile.class]) {
			NFKRemoteFile *file = source;
			[documents addObject:@{ @"fileReference": file, @"filename": file.filename ?: file.identifier,
									@"mediaType": file.mimeType ?: @"application/pdf" }];
		} else if ([source isKindOfClass:NSString.class]) {
			[documents addObject:@{ @"data": [(NSString *)source dataUsingEncoding:NSUTF8StringEncoding],
									@"filename": @"document.txt", @"mediaType": @"text/plain" }];
		} else {
			return [self fail:outError reason:@"a document under NFKInputDocument or NFKInputDocuments is not an NSURL, NSData, NSString, or NFKRemoteFile"];
		}
	}
	attachments.documents = documents;
	return attachments;
}

+ (nullable NFKRemoteAudioClip *)clipForRecording:(id)recording error:(NSError * _Nullable *)outError
{
	if ([recording isKindOfClass:NSData.class]) {
		return [[NFKRemoteAudioClip alloc] initWithData:recording format:@"wav" sampleRate:0];
	}
	if (![recording isKindOfClass:NFKAudioAsset.class]) {
		[self fail:outError reason:@"the audio under NFKInputAudio or NFKInputAudios is not an NFKAudioAsset or NSData"];
		return nil;
	}
	NSURL *fileURL = [(NFKAudioAsset *)recording fileURL];
	NSData *data = [(NFKAudioAsset *)recording fileDataWithError:NULL];
	if (data == nil) {
		[self fail:outError reason:@"the audio under NFKInputAudio or NFKInputAudios has no file to read"];
		return nil;
	}
	NSString *extension = fileURL.pathExtension.lowercaseString;
	return [[NFKRemoteAudioClip alloc] initWithData:data format:extension.length > 0 ? extension : @"wav"
										 sampleRate:[(NFKAudioAsset *)recording sampleRate]];
}

- (BOOL)isEmpty
{
	return self.imagePNGs.count == 0 && self.audioClips.count == 0 && self.videoData == nil && self.documents.count == 0;
}

+ (nullable instancetype)fail:(NSError * _Nullable *)outError reason:(NSString *)reason
{
	if (outError != NULL) {
		*outError = [NFKRemoteTransport errorWithCode:kNFKError_InferenceMissingInput reason:reason];
	}
	return nil;
}

@end

NSURL * _Nullable NFKAudioAssetReadableFileURL(NFKAudioAsset *asset, BOOL * _Nullable outWritten,
											   NSError * _Nullable * _Nullable outError)
{
	if (outWritten != NULL) {
		*outWritten = NO;
	}
	if (asset.PCMData == nil) {
		return asset.fileURL;
	}
	NSData *file = [asset fileDataWithError:outError];
	NSURL *url = file != nil ? NFKRemoteWriteMediaFile(file, @"clip", @"wav", nil, outError) : nil;
	if (url != nil && outWritten != NULL) {
		*outWritten = YES;
	}
	return url;
}

NSURL * _Nullable NFKRemoteWriteMediaFile(NSData *data, NSString *prefix, NSString *extension,
										  NSURL * _Nullable directory, NSError * _Nullable * _Nullable outError)
{
	NSURL *target = directory
		?: [[NSURL fileURLWithPath:NSTemporaryDirectory()] URLByAppendingPathComponent:@"InferKit" isDirectory:YES];
	NSError *error = nil;
	if (![NSFileManager.defaultManager createDirectoryAtURL:target withIntermediateDirectories:YES attributes:nil error:&error]) {
		if (outError != NULL) { *outError = error; }
		return nil;
	}
	NSURL *fileURL = [target URLByAppendingPathComponent:[NSString stringWithFormat:@"%@-%@.%@", prefix, NSUUID.UUID.UUIDString, extension]];
	if (![data writeToURL:fileURL options:NSDataWritingAtomic error:&error]) {
		if (outError != NULL) { *outError = error; }
		return nil;
	}
	return fileURL;
}

NSData *NFKRemoteWAVFromPCM(NSData *pcm, uint32_t sampleRate, uint16_t channels)
{
	NSMutableData *wav = [NSMutableData data];
	uint32_t dataSize = (uint32_t)pcm.length, riffSize = 36 + dataSize, formatSize = 16;
	uint32_t byteRate = sampleRate * channels * 2;
	uint16_t format = 1, blockAlign = (uint16_t)(channels * 2), bits = 16;
	[wav appendBytes:"RIFF" length:4];
	[wav appendBytes:&riffSize length:4];
	[wav appendBytes:"WAVEfmt " length:8];
	[wav appendBytes:&formatSize length:4];
	[wav appendBytes:&format length:2];
	[wav appendBytes:&channels length:2];
	[wav appendBytes:&sampleRate length:4];
	[wav appendBytes:&byteRate length:4];
	[wav appendBytes:&blockAlign length:2];
	[wav appendBytes:&bits length:2];
	[wav appendBytes:"data" length:4];
	[wav appendBytes:&dataSize length:4];
	[wav appendData:pcm];
	return wav;
}

NSArray<NSMutableDictionary<NSString *, id> *> *NFKGeminiContentBlocks(NFKRemoteAttachments *attachments)
{
	NSMutableArray<NSMutableDictionary<NSString *, id> *> *blocks = [NSMutableArray array];
	for (NSData *png in attachments.imagePNGs) {
		[blocks addObject:[@{ @"type": @"image", @"mime_type": @"image/png", @"data": [png base64EncodedStringWithOptions:0] } mutableCopy]];
	}
	for (NFKRemoteAudioClip *clip in attachments.audioClips) {
		NSString *format = [clip.format isEqualToString:@"mp3"] ? @"mpeg" : clip.format;
		[blocks addObject:[@{ @"type": @"audio", @"mime_type": [@"audio/" stringByAppendingString:format],
							  @"data": [clip.data base64EncodedStringWithOptions:0] } mutableCopy]];
	}
	if (attachments.videoData != nil) {
		NSString *format = [attachments.videoFormat isEqualToString:@"mov"] ? @"quicktime" : attachments.videoFormat ?: @"mp4";
		[blocks addObject:[@{ @"type": @"video", @"mime_type": [@"video/" stringByAppendingString:format],
							  @"data": [attachments.videoData base64EncodedStringWithOptions:0] } mutableCopy]];
	}
	for (NSDictionary *document in attachments.documents) {
		NFKRemoteFile *file = document[@"fileReference"];
		if (file != nil) {
			NSString *mimeType = file.mimeType ?: @"application/pdf";
			NSString *type = [mimeType hasPrefix:@"image/"] ? @"image" : [mimeType hasPrefix:@"audio/"] ? @"audio"
						   : [mimeType hasPrefix:@"video/"] ? @"video" : @"document";
			[blocks addObject:[@{ @"type": type, @"uri": file.uri.absoluteString ?: file.identifier, @"mime_type": mimeType } mutableCopy]];
			continue;
		}
		if ([document[@"mediaType"] isEqual:@"text/plain"]) {
			NSString *text = [[NSString alloc] initWithData:document[@"data"] encoding:NSUTF8StringEncoding] ?: @"";
			[blocks addObject:[@{ @"type": @"text", @"text": [NSString stringWithFormat:@"%@:\n%@", document[@"filename"], text] } mutableCopy]];
			continue;
		}
		[blocks addObject:[@{ @"type": @"document", @"mime_type": @"application/pdf",
							  @"data": [document[@"data"] base64EncodedStringWithOptions:0] } mutableCopy]];
	}
	return blocks;
}

NSDictionary<NSString *, NSNumber *> * _Nullable NFKRemoteUsage(NSNumber * _Nullable inputTokens,
																 NSNumber * _Nullable cachedTokens,
																 NSNumber * _Nullable outputTokens,
																 NSNumber * _Nullable reasoningTokens)
{
	NSMutableDictionary<NSString *, NSNumber *> *usage = [NSMutableDictionary dictionary];
	if ([inputTokens isKindOfClass:NSNumber.class]) {
		usage[NFKUsageInputTokens] = inputTokens;
	}
	if ([cachedTokens isKindOfClass:NSNumber.class]) {
		usage[NFKUsageCachedTokens] = cachedTokens;
	}
	if ([outputTokens isKindOfClass:NSNumber.class]) {
		usage[NFKUsageOutputTokens] = outputTokens;
	}
	if ([reasoningTokens isKindOfClass:NSNumber.class]) {
		usage[NFKUsageReasoningTokens] = reasoningTokens;
	}
	return usage.count > 0 ? [usage copy] : nil;
}

NSDictionary<NSString *, NSNumber *> * _Nullable NFKRemoteUsageWithCacheWrites(NSDictionary<NSString *, NSNumber *> * _Nullable usage,
																			   id _Nullable writtenTokens,
																			   id _Nullable longWrittenTokens)
{
	if (usage == nil || ![writtenTokens isKindOfClass:NSNumber.class]) {
		return usage;
	}
	NSMutableDictionary<NSString *, NSNumber *> *whole = [usage mutableCopy];
	whole[NFKUsageCacheWriteTokens] = writtenTokens;
	if ([longWrittenTokens isKindOfClass:NSNumber.class]) {
		whole[NFKUsageLongCacheWriteTokens] = longWrittenTokens;
	}
	return whole;
}
