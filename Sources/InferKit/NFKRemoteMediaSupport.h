//
//  NFKRemoteMediaSupport.h
//  InferKit
//
//  Private: the media a chat request carries, gathered once for whichever wire shape a backend
//  writes, and the file writing a media reply needs.
//

#ifndef NFKRemoteMediaSupport_h
#define NFKRemoteMediaSupport_h

#import <Foundation/Foundation.h>

@class NFKInferenceRequest;
@class NFKAudioAsset;

NS_ASSUME_NONNULL_BEGIN

/*! One recording a request attaches. */
@interface NFKRemoteAudioClip : NSObject

/*! The recording's bytes, in its container. */
@property (nonatomic, copy, readonly) NSData *data;

/*! The container from the file extension (wav, mp3), wav for NSData. */
@property (nonatomic, copy, readonly) NSString *format;

/*! The sample rate its NFKAudioAsset states, or 0 when it states none. */
@property (nonatomic, readonly) double sampleRate;

@end

/*! Everything a request attaches beside its text, already encoded: images and sampled video
	frames as PNG in order, audio clips, and documents. Built once and read by each backend. */
@interface NFKRemoteAttachments : NSObject

/*! NFKInputImage, then NFKInputImages, then the frames sampled from NFKInputVideo, each as PNG. */
@property (nonatomic, copy, readonly) NSArray<NSData *> *imagePNGs;

/*! NFKInputAudio, then each of NFKInputAudios, in order. */
@property (nonatomic, copy, readonly) NSArray<NFKRemoteAudioClip *> *audioClips;

/*! The bytes of NFKInputVideo when it was kept whole rather than sampled, or nil. */
@property (nonatomic, copy, readonly, nullable) NSData *videoData;

/*! The video's container from its file extension (mp4, mov), when videoData is set. */
@property (nonatomic, copy, readonly, nullable) NSString *videoFormat;

/*! NFKInputDocument then NFKInputDocuments, each {data, filename, mediaType}: application/pdf for a
	PDF, text/plain for an NSString or a .txt/.md/.csv/.json file, whose data is its UTF-8 text. An
	NFKRemoteFile is {fileReference, filename, mediaType}, a file the service keeps, with no data. */
@property (nonatomic, copy, readonly) NSArray<NSDictionary<NSString *, id> *> *documents;

/*! Whether anything at all is attached. */
@property (nonatomic, readonly) BOOL isEmpty;

/*! Gathers the request's media, or nil with kNFKError_InferenceMissingInput naming what could not be read. */
+ (nullable instancetype)attachmentsForRequest:(NFKInferenceRequest *)request error:(NSError * _Nullable *)outError;

/*! As attachmentsForRequest:error:, keeping NFKInputVideo whole under videoData rather than sampling
	its frames when keepsVideo is set and the request names no NFKParameterVideoFrameCount. */
+ (nullable instancetype)attachmentsForRequest:(NFKInferenceRequest *)request
									keepsVideo:(BOOL)keepsVideo
										 error:(NSError * _Nullable *)outError;

@end

/*! The file an audio clip is read from: a file clip's own file, or a WAV file written to the InferKit
	temporary directory for a clip held in memory. Sets *outWritten when the file was written here; the
	caller removes that file once it has read it. Nil for a file clip with no file, and nil with an
	error for a clip held in memory that cannot be read. */
NSURL * _Nullable NFKAudioAssetReadableFileURL(NFKAudioAsset *asset, BOOL * _Nullable outWritten,
											   NSError * _Nullable * _Nullable outError);

/*! Writes media bytes to a uniquely named file under the directory (the InferKit temporary
	directory when nil), creating it as needed, and returns the file URL or nil with an error. */
NSURL * _Nullable NFKRemoteWriteMediaFile(NSData *data, NSString *prefix, NSString *extension,
										  NSURL * _Nullable directory, NSError * _Nullable * _Nullable outError);

/*! A 16-bit little-endian PCM stream wrapped in a WAV header. */
NSData *NFKRemoteWAVFromPCM(NSData *pcm, uint32_t sampleRate, uint16_t channels);

/*! The request's media as Gemini content blocks, {type, mime_type, data} or {type, mime_type, uri}
	for a file the service keeps: the shape the Interactions and Decisions APIs read. Images come
	first, then the audio clips, a video kept whole, and the documents. A plain-text document becomes a
	text block under its filename. Each block is mutable, so a backend adds the fields its API puts on
	a block. Introduced in InferKit 0.4.0. */
NSArray<NSMutableDictionary<NSString *, id> *> *NFKGeminiContentBlocks(NFKRemoteAttachments *attachments);

/*! The NFKOutputUsage dictionary for the token counts a provider reported, or nil when it reported
	none. A count the provider leaves out is left out here, so a caller reads a key that is present
	rather than trusting a zero. Introduced in InferKit 0.4.0. */
NSDictionary<NSString *, NSNumber *> * _Nullable NFKRemoteUsage(NSNumber * _Nullable inputTokens,
														 NSNumber * _Nullable cachedTokens,
														 NSNumber * _Nullable outputTokens,
														 NSNumber * _Nullable reasoningTokens);

/*! usage with the tokens a provider wrote to its cache, and how many of them for its longer retention. A
	count the provider leaves out is left out. Introduced in InferKit 0.4.0. */
NSDictionary<NSString *, NSNumber *> * _Nullable NFKRemoteUsageWithCacheWrites(NSDictionary<NSString *, NSNumber *> * _Nullable usage,
																			   id _Nullable writtenTokens,
																			   id _Nullable longWrittenTokens);

NS_ASSUME_NONNULL_END

#endif /* NFKRemoteMediaSupport_h */
