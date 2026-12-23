//
//  NFKSteerableInferenceJob.h
//  InferKit
//

#ifndef NFKSteerableInferenceJob_h
#define NFKSteerableInferenceJob_h

#import <Foundation/Foundation.h>
#import "NFKInferenceJob.h"
#import "NFKInferenceRequest.h"

NS_ASSUME_NONNULL_BEGIN

/*!
	@class      NFKSteerableInferenceJob
	@abstract   An inference job that takes more input while the model works.
	@discussion NFKRemoteResponsesBackend returns one from submitSteerableJobForRequest:. The job runs,
				streams, cancels, and finishes as every NFKInferenceJob does, and steerWithRequest:
				adds a message to the running job. Introduced in InferKit 0.4.0.
*/
@interface NFKSteerableInferenceJob : NFKInferenceJob

#pragma mark Consumer

/*!
	@method     steerWithRequest:completionHandler:
	@abstract   Sends the model more input without waiting for it to finish.
	@discussion The request's prompt or messages are the user's, with the images and documents beside
				them; its parameters are not sent, since the reply keeps the settings it started with.
				The input changes what the model does next. Output already reported and tools already
				run stand.

				completionHandler runs once, on the backend's queue:
				- a nil error → the model has the input, and the job's result answers it.
				- an error → the model never got the input. Send it as a new turn if it still applies.
				  A job that has finished fails the input this way too.
				Introduced in InferKit 0.4.0.
*/
- (void)steerWithRequest:(NFKInferenceRequest *)request
	   completionHandler:(void (^ _Nullable NS_SWIFT_SENDABLE)(NSError * _Nullable error))completionHandler
	NS_SWIFT_NAME(steer(with:completionHandler:));

#pragma mark Producer (backends)

/*! The block the job hands each steering request to, with a completion to call once. The backend sets
	it before returning the job. Introduced in InferKit 0.4.0. */
@property (atomic, copy, nullable) void (^ NS_SWIFT_SENDABLE steeringHandler)(NFKInferenceRequest *request,
	void (^completion)(NSError * _Nullable error));

@end

NS_ASSUME_NONNULL_END

#endif /* NFKSteerableInferenceJob_h */
