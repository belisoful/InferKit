//
//  NFKResponsesTurns.h
//  InferKit
//
//  What one run of the Responses backend carries from response to response, and what a response's
//  events add up to. Private to the core.
//

#import <Foundation/Foundation.h>
#import <InferKit/NFKInferenceResult.h>

NS_ASSUME_NONNULL_BEGIN

@class NFKResponsesVideoReader;

/*!
	@class      NFKResponsesTurns
	@abstract   The responses of one run: the body the next one sends, and everything the earlier ones
				returned.
	@discussion A run is one response unless the model reads a clip the app holds, whose calls videoReader
				answers, or the caller steers it. Not thread-safe.
*/
@interface NFKResponsesTurns : NSObject

/*! body is the first response's request; a nil videoReader answers no calls. */
- (instancetype)initWithBody:(NSDictionary<NSString *, id> *)body
				 videoReader:(nullable NFKResponsesVideoReader *)videoReader
			maximumReadTurns:(NSUInteger)maximumReadTurns NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;

/*! Sends the whole history each time, for a service that keeps nothing. A new instance reads it from
	the body's store. */
@property (nonatomic, assign) BOOL replaysHistory;

/*! The request body of the next response. */
@property (nonatomic, copy, readonly) NSDictionary<NSString *, id> *body;

/*! Whether a videoReader answers calls, so finishing a response can take a decode. */
@property (nonatomic, readonly) BOOL readsVideo;

/*!
	@method     continueAfterReply:
	@abstract   Takes a finished response, answers the reads it makes of the clip, and returns whether body
				is now a request that sends the answers.
	@discussion Returns NO for a response that made no read, that did not complete, that reports an error,
				that also calls a tool only the app can run, or that reached maximumReadTurns. The answers
				are recorded in every case. Blocks while it decodes.
*/
- (BOOL)continueAfterReply:(NSDictionary *)reply;

/*! Whether the latest reply calls a tool whose result it does not hold, so only the app can continue it. */
@property (nonatomic, readonly) BOOL awaitsApp;

/*! Records input the service took between two responses, such as a steering message. */
- (void)recordInputItems:(NSArray<NSDictionary *> *)items;

/*! The latest response as the service sent it. */
@property (nonatomic, copy, readonly, nullable) NSDictionary *reply;

/*! The output of the responses before the latest, with the answers and the input between them, in order. */
@property (nonatomic, copy, readonly) NSArray<NSDictionary *> *earlierItems;

/*! The answers to the latest response's calls, which no response has read. */
@property (nonatomic, copy, readonly) NSArray<NSDictionary *> *unsentAnswers;

/*! The usage of every response added up, or nil when none reported any. */
@property (nonatomic, copy, readonly, nullable) NSDictionary *usage;

/*! Whether the run stopped at maximumReadTurns with the model still reading. */
@property (nonatomic, readonly) BOOL reachedReadLimit;

@end

/*!
	@class      NFKResponsesStream
	@abstract   A response's events added up: its text, its reasoning, and how it ended.
	@discussion Not thread-safe.
*/
@interface NFKResponsesStream : NSObject

/*! Takes an event, and returns whether the text or the reasoning grew. */
- (BOOL)takeEvent:(NSDictionary *)event;

/*! The text and the reasoning so far. */
@property (nonatomic, readonly) NFKInferenceResult *partialResult;

/*! The response of a response.completed or response.incomplete event, or nil before one. */
@property (nonatomic, copy, readonly, nullable) NSDictionary *reply;

/*! Why the stream failed, from a response.failed or error event or an event of any type that reports
	an error, or nil. */
@property (nonatomic, copy, readonly, nullable) NSString *failure;

@end

/*! The message in a reply's or an event's error, or nil when it carries none or an empty one. */
FOUNDATION_EXPORT NSString * _Nullable NFKResponsesFailureReason(NSDictionary *reply);

NS_ASSUME_NONNULL_END
