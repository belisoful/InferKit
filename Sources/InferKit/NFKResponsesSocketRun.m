//
//  NFKResponsesSocketRun.m
//  InferKit
//

#import "NFKResponsesSocketRun.h"
#import "NFKJobGuard.h"
#import "NFKRemoteTransportPrivate.h"
#import <InferKit/NFKRemoteTransport.h>
#import <InferKit/NFKErrors.h>

/*! One steering input, from the caller's call to the response that takes it. */
@interface NFKResponsesSteer : NSObject
@property (nonatomic, copy) NSArray<NSDictionary *> *items;
@property (nonatomic, copy) void (^completion)(NSError * _Nullable error);
/*! The response the input was sent to, or nil while it waits for one to start. */
@property (nonatomic, copy, nullable) NSString *target;
/*! The service queued the input, under identifier. */
@property (nonatomic, assign) BOOL accepted;
@property (nonatomic, copy, nullable) NSString *identifier;
@end

@implementation NFKResponsesSteer
@end

@interface NFKResponsesSocketRun ()
@property (nonatomic, strong) NFKSteerableInferenceJob *job;
@property (nonatomic, strong) id<NFKRealtimeSocket> socket;
@property (nonatomic, strong) NFKResponsesTurns *turns;
@property (nonatomic, copy) NSArray<NSDictionary *> * _Nullable (^steeringItems)(NFKInferenceRequest *, NSError **);
@property (nonatomic, copy) NFKInferenceResult * _Nullable (^result)(NFKResponsesTurns *, NSError **);
@property (nonatomic, strong) dispatch_queue_t queue;
@property (nonatomic, strong) NFKResponsesStream *stream;
/*! The response that takes steering now, or nil between responses. */
@property (nonatomic, copy, nullable) NSString *responseIdentifier;
@property (nonatomic, strong) NSMutableArray<NFKResponsesSteer *> *steers;
@property (nonatomic, assign) BOOL ended;
@end

@implementation NFKResponsesSocketRun

- (instancetype)initWithJob:(NFKSteerableInferenceJob *)job
					 socket:(id<NFKRealtimeSocket>)socket
					  turns:(NFKResponsesTurns *)turns
			  steeringItems:(NSArray<NSDictionary *> * _Nullable (^)(NFKInferenceRequest *, NSError **))steeringItems
					 result:(NFKInferenceResult * _Nullable (^)(NFKResponsesTurns *, NSError **))result
{
	self = [super init];
	if (self != nil) {
		_job = job;
		_socket = socket;
		_turns = turns;
		_steeringItems = [steeringItems copy];
		_result = [result copy];
		_queue = dispatch_queue_create("com.inferkit.responses.socket",
									   dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0));
		_stream = [[NFKResponsesStream alloc] init];
		_steers = [NSMutableArray array];
	}
	return self;
}

- (void)start
{
	// The blocks hold the run, and the run ends by letting the socket and the job go.
	NFKSteerableInferenceJob *job = self.job;
	job.steeringHandler = ^(NFKInferenceRequest *request, void (^completion)(NSError * _Nullable)) {
		[self perform:^{
			[self takeSteeringRequest:request completion:completion];
		}];
	};
	job.cancellationHandler = ^{
		[self perform:^{
			[self endWithError:[NSError errorWithDomain:NSCocoaErrorDomain code:NSUserCancelledError
											   userInfo:@{ NSLocalizedDescriptionKey: @"the job was cancelled" }]];
		}];
	};
	[self perform:^{
		[self.job reportProgress:-1.0];
		[self.socket openWithMessageHandler:^(NSString * _Nullable text, NSData * _Nullable data) {
			NSData *message = text != nil ? [text dataUsingEncoding:NSUTF8StringEncoding] : data;
			id event = message != nil ? [NSJSONSerialization JSONObjectWithData:message options:0 error:NULL] : nil;
			if ([event isKindOfClass:NSDictionary.class]) {
				[self perform:^{
					[self takeEvent:event];
				}];
			}
		} closeHandler:^(NSError * _Nullable error) {
			[self perform:^{
				[self endOnFailure:error ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure
																	   reason:@"the service closed the connection before the reply finished"]];
			}];
		}];
		[self sendCreate];
	}];
}

- (void)perform:(void (^)(void))work
{
	dispatch_async(self.queue, ^{
		@try {
			work();
		} @catch (NSException *exception) {
			[self endWithError:NFKJobExceptionError(exception)];
		}
	});
}

#pragma mark Sending

- (void)sendEvent:(NSDictionary<NSString *, id> *)event
{
	NSError *error = nil;
	NSData *data = [NFKRemoteTransport JSONDataWithObject:event error:&error];
	if (data == nil) {
		[self endWithError:error];
		return;
	}
	[self.socket sendText:[[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding]];
}

- (void)sendCreate
{
	NSMutableDictionary<NSString *, id> *event = [self.turns.body mutableCopy];
	event[@"type"] = @"response.create";
	[self sendEvent:event];
}

- (void)takeSteeringRequest:(NFKInferenceRequest *)request completion:(void (^)(NSError * _Nullable))completion
{
	if (self.ended) {
		completion([NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure
											  reason:@"the reply has finished; send the input as a new turn"]);
		return;
	}
	NSError *error = nil;
	NSArray<NSDictionary *> *items = self.steeringItems(request, &error);
	if (items == nil || [NFKRemoteTransport JSONDataWithObject:items error:&error] == nil) {
		completion(error);
		return;
	}
	NFKResponsesSteer *steer = [[NFKResponsesSteer alloc] init];
	steer.items = items;
	steer.completion = completion;
	[self.steers addObject:steer];
	[self sendWaitingSteers];
}

// The service takes input for a response it has announced; input that arrives earlier waits for it.
- (void)sendWaitingSteers
{
	if (self.responseIdentifier == nil) {
		return;
	}
	for (NFKResponsesSteer *steer in [self.steers copy]) {
		if (steer.target == nil) {
			steer.target = self.responseIdentifier;
			[self sendEvent:@{ @"type": @"response.steer", @"previous_response_id": self.responseIdentifier, @"input": steer.items }];
		}
	}
}

#pragma mark Receiving

- (void)takeEvent:(NSDictionary *)event
{
	if (self.ended) {
		return;
	}
	NSString *type = [event[@"type"] isKindOfClass:NSString.class] ? event[@"type"] : @"";
	if ([type isEqualToString:@"response.created"] && !NFKRemoteReportsError(event[@"error"])) {
		[self beginResponse:event[@"response"]];
		return;
	}
	if ([type hasPrefix:@"response.steer."]) {
		[self takeSteerEvent:event type:type];
		return;
	}
	if ([self.stream takeEvent:event]) {
		[self.job reportProgress:-1.0 partialResult:self.stream.partialResult];
		return;
	}
	if (self.stream.failure != nil) {
		[self endOnFailure:[NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:self.stream.failure]];
	} else if (self.stream.reply != nil) {
		[self finishResponse:self.stream.reply];
	} else if ([@[ @"response.completed", @"response.incomplete" ] containsObject:type]) {
		[self endOnFailure:[NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure
													  reason:@"the service ended the reply without sending it"]];
	}
}

- (void)beginResponse:(nullable NSDictionary *)response
{
	self.responseIdentifier = [response isKindOfClass:NSDictionary.class] && [response[@"id"] isKindOfClass:NSString.class] ? response[@"id"] : nil;
	self.stream = [[NFKResponsesStream alloc] init];
	NSMutableArray<NSDictionary *> *taken = [NSMutableArray array];
	for (NFKResponsesSteer *steer in [self.steers copy]) {
		if (steer.accepted) {
			[taken addObjectsFromArray:steer.items];
			[self.steers removeObject:steer];
			steer.completion(nil);
		}
	}
	[self.turns recordInputItems:taken];
	[self sendWaitingSteers];
}

- (void)finishResponse:(NSDictionary *)reply
{
	self.stream = [[NFKResponsesStream alloc] init];
	if ([self.turns continueAfterReply:reply]) {
		self.responseIdentifier = nil;
		[self sendCreate];
		return;
	}
	if (self.turns.awaitsApp || self.turns.reachedReadLimit || NFKRemoteReportsError(reply[@"error"]) || ![self awaitsSteeredResponse]) {
		[self end];
	}
}

/*! Whether the service has steering input it will start another response with, or is still to refuse. */
- (BOOL)awaitsSteeredResponse
{
	for (NFKResponsesSteer *steer in self.steers) {
		if (steer.target != nil) {
			return YES;
		}
	}
	return NO;
}

// The accepted event assigns the id a later event names. Until then an input is known by the response it
// was sent to and its place in line.
- (void)takeSteerEvent:(NSDictionary *)event type:(NSString *)type
{
	NSDictionary *named = [event[@"steer"] isKindOfClass:NSDictionary.class] ? event[@"steer"] : @{};
	NFKResponsesSteer *steer = [self steerNamedBy:named];
	if ([type isEqualToString:@"response.steer.accepted"]) {
		steer.accepted = YES;
		steer.identifier = named[@"id"];
	} else if ([type isEqualToString:@"response.steer.failed"] && steer != nil) {
		[self.steers removeObject:steer];
		steer.completion([NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure
													reason:NFKResponsesFailureReason(event) ?: @"the service refused the steering input"]);
		[self endUnlessAwaitingResponse];
	} else if ([type isEqualToString:@"response.steer.pending"] && self.turns.reply != nil) {
		[self end];
	}
}

- (nullable NFKResponsesSteer *)steerNamedBy:(NSDictionary *)named
{
	for (NFKResponsesSteer *steer in self.steers) {
		if (named[@"id"] != nil && [steer.identifier isEqual:named[@"id"]]) {
			return steer;
		}
	}
	for (NFKResponsesSteer *steer in self.steers) {
		if (!steer.accepted && steer.target != nil && [steer.target isEqual:named[@"previous_response_id"]]) {
			return steer;
		}
	}
	return nil;
}

// turns holds a reply only between a finished response and the next one.
- (void)endUnlessAwaitingResponse
{
	if (self.turns.reply != nil && ![self awaitsSteeredResponse]) {
		[self end];
	}
}

#pragma mark Ending

- (void)end
{
	NSError *error = nil;
	NFKInferenceResult *result = self.result(self.turns, &error);
	NSString *reason = self.turns.awaitsApp
		? @"the reply waits for a tool's result; send the input with it"
		: @"the reply finished before it took the input; send it as a new turn";
	[self closeWithSteeringError:[NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:reason] finishing:^(NFKInferenceJob *job) {
		if (result != nil) {
			[job finishWithResult:result];
		} else {
			[job finishWithError:error ?: [NFKRemoteTransport errorWithCode:kNFKError_InferenceBackendFailure reason:@"the responses call failed"]];
		}
	}];
}

// A failure while the run waits for a steered response leaves the finished reply before it whole.
- (void)endOnFailure:(NSError *)error
{
	if ([self.turns.reply[@"status"] isEqual:@"completed"]) {
		[self end];
	} else {
		[self endWithError:error];
	}
}

- (void)endWithError:(NSError *)error
{
	[self closeWithSteeringError:error finishing:^(NFKInferenceJob *job) {
		[job finishWithError:error];
	}];
}

// The job's own blocks keep this run, so a steer sent after the end still gets its answer.
- (void)closeWithSteeringError:(NSError *)steeringError finishing:(void (^)(NFKInferenceJob *job))finish
{
	if (self.ended) {
		return;
	}
	self.ended = YES;
	NFKInferenceJob *job = self.job;
	NSArray<NFKResponsesSteer *> *steers = [self.steers copy];
	[self.steers removeAllObjects];
	[self.socket close];
	self.socket = nil;
	self.job = nil;
	finish(job);
	for (NFKResponsesSteer *steer in steers) {
		steer.completion(steeringError);
	}
}

@end
