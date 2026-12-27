//
//  NFKTrainingJob.h
//  InferKit
//

#ifndef NFKTrainingJob_h
#define NFKTrainingJob_h

#import <Foundation/Foundation.h>
#import <InferKit/NFKInferenceJob.h>
#import <InferKit/NFKTrainingCheckpoint.h>

NS_ASSUME_NONNULL_BEGIN

/*!
	@enum       NFKTrainingPhase
	@abstract   What a training run is doing. A run moves through the phases in this order. Introduced in
				InferKit 0.4.0.
	@constant   NFKTrainingPhaseWaiting Another run of the engine is ahead of this one.
	@constant   NFKTrainingPhasePreparingItems The items are read and encoded.
	@constant   NFKTrainingPhaseLoading The model's files are read.
	@constant   NFKTrainingPhaseTraining The steps run.
	@constant   NFKTrainingPhaseSaving The output is written.
*/
typedef NS_ENUM(NSInteger, NFKTrainingPhase) {
	NFKTrainingPhaseWaiting			= 0,
	NFKTrainingPhasePreparingItems	= 1,
	NFKTrainingPhaseLoading			= 2,
	NFKTrainingPhaseTraining		= 3,
	NFKTrainingPhaseSaving			= 4,
};

/*!
	@class      NFKTrainingStepReport
	@abstract   What one training step measured. Introduced in InferKit 0.4.0.
*/
NS_SWIFT_SENDABLE
@interface NFKTrainingStepReport : NSObject <NSCopying>

/*! The step's zero-based position, counted from the first run where one resumed another. */
@property (nonatomic, readonly) NSInteger index;
/*! The step count the run ends at. */
@property (nonatomic, readonly) NSInteger count;
/*! The step's loss. */
@property (nonatomic, readonly) double loss;
/*! The learning rate of the step's update, or nil for an optimizer with no single rate. */
@property (nonatomic, readonly, copy, nullable) NSNumber *learningRate;
/*! The global norm of the step's gradient before it was bounded, or nil for a run that bounds nothing. */
@property (nonatomic, readonly, copy, nullable) NSNumber *gradientNorm;
/*! The seconds the step took, without the checkpoint a step may be followed by. */
@property (nonatomic, readonly) NSTimeInterval duration;

/*! A report with every field. */
- (instancetype)initWithIndex:(NSInteger)index
						count:(NSInteger)count
						 loss:(double)loss
				 learningRate:(nullable NSNumber *)learningRate
				 gradientNorm:(nullable NSNumber *)gradientNorm
					 duration:(NSTimeInterval)duration NS_DESIGNATED_INITIALIZER;

- (instancetype)init NS_UNAVAILABLE;
+ (instancetype)new NS_UNAVAILABLE;

@end

/*!
	@class      NFKTrainingResult
	@abstract   What a training run wrote. Introduced in InferKit 0.4.0.
*/
NS_SWIFT_SENDABLE
@interface NFKTrainingResult : NSObject <NSCopying>

/*! The trained adapter or weights. */
@property (nonatomic, readonly, copy) NSURL *outputURL;
/*! What outputURL holds, an NFKTrainingOutputKind* string. */
@property (nonatomic, readonly, copy) NSString *outputKind;
/*! The catalog descriptor of the model that was trained. */
@property (nonatomic, readonly, copy) NSString *modelIdentifier;
/*! The steps completed, counted from the first run where one resumed another. */
@property (nonatomic, readonly) NSInteger completedSteps;
/*! YES when stopAndSave ended the run before its last step. */
@property (nonatomic, readonly) BOOL stoppedEarly;
/*! The checkpoint of the last step, which a request that continues or extends the run resumes from. A run
	with a checkpoint directory writes one there whatever the interval; nil for a run without. */
@property (nonatomic, readonly, copy, nullable) NFKTrainingCheckpoint *finalCheckpoint;
/*! The load options that build the model with the output, as NFKTrainingCheckpoint.loadOptions gives them. */
@property (nonatomic, readonly, copy) NSDictionary<NSString *, id> *loadOptions;

/*! A result with every field. */
- (instancetype)initWithOutputURL:(NSURL *)outputURL
					   outputKind:(NSString *)outputKind
				  modelIdentifier:(NSString *)modelIdentifier
				   completedSteps:(NSInteger)completedSteps
					 stoppedEarly:(BOOL)stoppedEarly
				  finalCheckpoint:(nullable NFKTrainingCheckpoint *)finalCheckpoint NS_DESIGNATED_INITIALIZER;

- (instancetype)init NS_UNAVAILABLE;
+ (instancetype)new NS_UNAVAILABLE;

@end

/*!
	@class      NFKTrainingJob
	@abstract   A handle to a training run that has started.
	@discussion The job is thread-safe, and its terminal states (succeeded, failed, cancelled) are final.

				**Handlers.** Every handler runs on a serial queue of the job's own, so one runs at a time
				and in the order the run reported. completionHandler runs last. A stepHandler or
				checkpointHandler set after the run began first receives every report made before it, and a
				completionHandler set after the job finished still runs. A handler that touches a user
				interface dispatches to the main queue.

				**Stopping.** cancel ends the run and writes no output. stopAndSave ends it after the step
				that is running and writes the output as of that step. Neither removes a checkpoint already
				written. Introduced in InferKit 0.4.0.
*/
NS_SWIFT_SENDABLE
@interface NFKTrainingJob : NSObject

#pragma mark Consumer

/*! The current lifecycle state. */
@property (atomic, readonly) NFKInferenceJobStatus status;
/*! What the run is doing. A finished job keeps the phase it ended in. */
@property (atomic, readonly) NFKTrainingPhase phase;
/*! How many of the phase's parts are done: items while they are prepared, steps while the run trains. */
@property (atomic, readonly) NSInteger phaseCompletedCount;
/*! How many parts the phase has, or 0 for a phase that counts none. */
@property (atomic, readonly) NSInteger phaseTotalCount;
/*! The fraction of the run's steps that are complete, from 0 to 1, or a negative value before the first
	phase that trains. */
@property (atomic, readonly) double progress;
/*! The bytes the encoded items take in the temporary directory while the run lasts; 0 until they exist. */
@property (atomic, readonly) NSInteger preparedItemsByteCount;
/*! Every step reported so far, in order. */
@property (atomic, readonly, copy) NSArray<NFKTrainingStepReport *> *stepReports;
/*! Every checkpoint reported so far, in order. checkpointsToKeep may have removed an earlier one's files. */
@property (atomic, readonly, copy) NSArray<NFKTrainingCheckpoint *> *checkpoints;
/*! The result once the job has succeeded, otherwise nil. */
@property (atomic, readonly, nullable) NFKTrainingResult *result;
/*! The error once the job has failed, otherwise nil. */
@property (atomic, readonly, nullable) NSError *error;

/*! Runs once for each completed step. */
@property (atomic, copy, nullable) void (^ NS_SWIFT_SENDABLE stepHandler)(NFKTrainingJob *job, NFKTrainingStepReport *report);
/*! Runs once for each checkpoint, after its directory has its final name. */
@property (atomic, copy, nullable) void (^ NS_SWIFT_SENDABLE checkpointHandler)(NFKTrainingJob *job,
																			   NFKTrainingCheckpoint *checkpoint);
/*! Runs when the phase or its count changes. Changes that arrive while a handler runs are reported once, with
	the job's latest values. */
@property (atomic, copy, nullable) void (^ NS_SWIFT_SENDABLE progressHandler)(NFKTrainingJob *job);
/*! Runs once when the job reaches a terminal state, after every other handler. The run holds no model
	memory by then. */
@property (atomic, copy, nullable) void (^ NS_SWIFT_SENDABLE completionHandler)(NFKTrainingJob *job);

/*! Ends the run and writes no output. A job still waiting is cancelled at once. A running one keeps its
	status until the step or the item in progress ends, then turns to cancelled. An output already being
	written completes, and the job succeeds. */
- (void)cancel;

/*! Ends the run after the step in progress, writes the output as of that step, and writes a checkpoint first
	when the request has a checkpoint directory, whatever the interval. The job then succeeds with
	stoppedEarly set. A run stopped before it trains has nothing new to save, and ends as cancel ends it. */
- (void)stopAndSave;

#pragma mark Producer (engines)

/*! YES once cancel was called on a running job. The engine ends the run and calls finishCancelled. */
@property (atomic, readonly, getter=isCancellationRequested) BOOL cancellationRequested;
/*! YES once stopAndSave was called. */
@property (atomic, readonly, getter=isStopRequested) BOOL stopRequested;

/*! Moves the job to running and enters a phase. Returns NO, and changes nothing, once the job is terminal. */
- (BOOL)beginPhase:(NFKTrainingPhase)phase totalCount:(NSInteger)totalCount;
/*! Records how many of the phase's parts are done. */
- (void)reportCompletedCount:(NSInteger)completedCount;
/*! Records the size of the encoded items. */
- (void)reportPreparedItemsByteCount:(NSInteger)byteCount;
/*! Records a completed step, and the phase's count from it. */
- (void)reportStep:(NFKTrainingStepReport *)report;
/*! Records a checkpoint whose directory is complete. */
- (void)reportCheckpoint:(NFKTrainingCheckpoint *)checkpoint;
/*! Finishes the job with a result. Ignored once terminal. */
- (void)finishWithResult:(NFKTrainingResult *)result NS_SWIFT_NAME(finish(with:));
/*! Finishes the job with an error. Ignored once terminal. */
- (void)finishWithError:(NSError *)error NS_SWIFT_NAME(finish(withError:));
/*! Finishes the job as cancelled. Ignored once terminal. */
- (void)finishCancelled;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKTrainingJob_h */
