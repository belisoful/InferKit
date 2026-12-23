//
//  NFKSteerableInferenceJob.m
//  InferKit
//

#import <InferKit/NFKSteerableInferenceJob.h>
#import <InferKit/NFKRemoteTransport.h>
#import <InferKit/NFKErrors.h>

@implementation NFKSteerableInferenceJob

- (void)steerWithRequest:(NFKInferenceRequest *)request
	   completionHandler:(void (^ _Nullable)(NSError * _Nullable error))completionHandler
{
	void (^completion)(NSError * _Nullable) = completionHandler ?: ^(NSError *error) {};
	void (^handler)(NFKInferenceRequest *, void (^)(NSError * _Nullable)) = self.steeringHandler;
	if (handler == nil) {
		completion([NFKRemoteTransport errorWithCode:kNFKError_InferenceNotReady reason:@"this job takes no steering input"]);
		return;
	}
	handler(request, completion);
}

@end
