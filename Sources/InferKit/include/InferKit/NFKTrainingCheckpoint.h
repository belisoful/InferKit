//
//  NFKTrainingCheckpoint.h
//  InferKit
//

#ifndef NFKTrainingCheckpoint_h
#define NFKTrainingCheckpoint_h

#import <Foundation/Foundation.h>
#import <InferKit/NFKTrainingRequest.h>

NS_ASSUME_NONNULL_BEGIN

@class NFKTrainingRecipe;

/*!
	@class      NFKTrainingCheckpoint
	@abstract   A training run's state at one step, in a directory of its own.
	@discussion The directory holds:
				- checkpoint.json, which records the recipe, the settings, the item set, and the step
				- the adapter or the weights as of that step, a file the model loads as it loads a finished
				  run's output
				- the engine's own files, which a resumed run continues from
				The files are written under a temporary name and the directory takes its final name once it is
				complete, so a directory that reads as a checkpoint is whole. Introduced in InferKit 0.4.0.
*/
NS_SWIFT_SENDABLE
@interface NFKTrainingCheckpoint : NSObject <NSCopying>

/*! The checkpoint's directory. */
@property (nonatomic, readonly, copy) NSURL *directoryURL;
/*! The recipe of the run that wrote it. */
@property (nonatomic, readonly, copy) NSString *recipeIdentifier;
/*! How many steps the run had completed, counted from the first run where one resumed another. */
@property (nonatomic, readonly) NSInteger completedSteps;
/*! Every setting of the run, the defaults included. */
@property (nonatomic, readonly, copy) NSDictionary<NSString *, id> *settings;
/*! The run's itemsIdentifier, or nil when it had none. */
@property (nonatomic, readonly, copy, nullable) NSString *itemsIdentifier;
/*! How many items the run learned from. */
@property (nonatomic, readonly) NSUInteger itemCount;
/*! The adapter or the weights as of this step. */
@property (nonatomic, readonly, copy) NSURL *outputURL;
/*! What outputURL holds, an NFKTrainingOutputKind* string. */
@property (nonatomic, readonly, copy) NSString *outputKind;
/*! The load options that build the model with this checkpoint's adapter: NFKModelLoadOptionAdapters with
	outputURL at strength 1. Empty for weights, which load in place of the model's own file. */
@property (nonatomic, readonly, copy) NSDictionary<NSString *, id> *loadOptions;

/*! Reads a checkpoint's directory. Returns nil and sets error (NFKTrainingErrorUnreadableCheckpoint) when
	it is missing, incomplete, or of a later format. */
+ (nullable instancetype)checkpointWithDirectoryURL:(NSURL *)directoryURL error:(NSError **)error;

/*! The complete checkpoints in a run's checkpointDirectoryURL, fewest steps first. A directory that is
	missing or holds none gives an empty array. An app calls it to offer a resume after it was closed
	during a run. */
+ (NSArray<NFKTrainingCheckpoint *> *)checkpointsInDirectoryURL:(NSURL *)directoryURL;

/*! Each way a request that resumes this checkpoint differs from the run that wrote it: the recipe, a
	setting, the item set, or a step count the checkpoint has already reached. */
- (NSArray<NFKTrainingProblem *> *)problemsResumingRequest:(NFKTrainingRequest *)request
													recipe:(NFKTrainingRecipe *)recipe;

#pragma mark Producer (engines)

/*!
	@method     writeCheckpointForRequest:recipe:completedSteps:contents:error:
	@abstract   Writes a checkpoint in the request's checkpointDirectoryURL, whole or not at all.
	@discussion contents writes the output to outputURL and any files of the engine's own to directoryURL,
				the temporary directory. The directory is then renamed to step- and the step count, with a
				further number when that name is taken. A contents block that returns NO leaves no checkpoint,
				and its error is returned.
*/
+ (nullable instancetype)writeCheckpointForRequest:(NFKTrainingRequest *)request
											recipe:(NFKTrainingRecipe *)recipe
									completedSteps:(NSInteger)completedSteps
										  contents:(NS_NOESCAPE BOOL (^)(NSURL *directoryURL, NSURL *outputURL,
																		 NSError **error))contents
											 error:(NSError **)error
	NS_SWIFT_NAME(write(request:recipe:completedSteps:contents:));

- (instancetype)init NS_UNAVAILABLE;
+ (instancetype)new NS_UNAVAILABLE;

@end

/*! The load options that build a model with a training run's output: the adapter at strength 1, or none for
	weights. */
extern NSDictionary<NSString *, id> *NFKTrainingLoadOptions(NSURL *outputURL, NSString *outputKind);

NS_ASSUME_NONNULL_END

#endif /* NFKTrainingCheckpoint_h */
