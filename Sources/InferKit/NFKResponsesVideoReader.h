//
//  NFKResponsesVideoReader.h
//  InferKit
//
//  Answers a Responses model's reads of a clip that stays on this machine. Private to the core.
//

#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/*!
	@class      NFKResponsesVideoReader
	@abstract   One local clip, and the output items for the calls a model makes on it.
	@discussion A video_metadata_call is answered with the clip's duration, display size, frame rate,
				and whether it has sound. A video_read_call is answered with JPEG frames sampled at
				frames.fps from start_seconds up to end_seconds, cropped in display pixels and then
				resized, and a mono 24 kHz WAV clip of the same interval. A call the reader cannot
				answer gets a sentence saying why, which the model reads to ask again; the sentence
				holds no path and no decoder error. Every method blocks while it decodes. Not
				thread-safe.
*/
@interface NFKResponsesVideoReader : NSObject

- (instancetype)initWithFileURL:(NSURL *)fileURL NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;

/*! The video_id the model knows the clip by: the same for the same file, and nothing of its path. */
@property (nonatomic, readonly) NSString *videoIdentifier;

/*! The input part that shows the model the clip: {type: input_video_reference, execution: client,
	video_id}. */
@property (nonatomic, readonly) NSDictionary<NSString *, id> *referencePart;

/*! The reply's calls the app answers: each video_metadata_call and video_read_call in client execution
	that has no output item beside it. */
+ (NSArray<NSDictionary *> *)unansweredCallsInItems:(nullable NSArray *)items;

/*! The output item that answers the call, with its call_id. */
- (NSDictionary<NSString *, id> *)outputItemForCall:(NSDictionary *)call;

@end

NS_ASSUME_NONNULL_END
