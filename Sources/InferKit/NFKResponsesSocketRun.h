//
//  NFKResponsesSocketRun.h
//  InferKit
//
//  One steerable run of the Responses API over a WebSocket. Private to the core.
//

#import <Foundation/Foundation.h>
#import <InferKit/NFKRealtimeSession.h>
#import <InferKit/NFKSteerableInferenceJob.h>
#import "NFKResponsesTurns.h"

NS_ASSUME_NONNULL_BEGIN

/*!
	@class      NFKResponsesSocketRun
	@abstract   Drives a steerable job: opens the socket, sends the request, follows each response to the one
				after it, and closes the socket when the job ends.
	@discussion Steering input goes to the response in progress, by its id. The service answers it with
				another response, which the run follows without asking. The run keeps itself alive until the
				job ends. Its state is touched on its own serial queue alone.
*/
@interface NFKResponsesSocketRun : NSObject

/*! steeringItems turns a steering request into input items, or returns nil with an error; result builds
	the job's result from the finished turns. Both run on the run's queue. */
- (instancetype)initWithJob:(NFKSteerableInferenceJob *)job
					 socket:(id<NFKRealtimeSocket>)socket
					  turns:(NFKResponsesTurns *)turns
			  steeringItems:(NSArray<NSDictionary *> * _Nullable (^)(NFKInferenceRequest *request, NSError * _Nullable * _Nullable error))steeringItems
					 result:(NFKInferenceResult * _Nullable (^)(NFKResponsesTurns *turns, NSError * _Nullable * _Nullable error))result
	NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;

/*! Opens the socket and sends the first request. Call once. */
- (void)start;

@end

NS_ASSUME_NONNULL_END
