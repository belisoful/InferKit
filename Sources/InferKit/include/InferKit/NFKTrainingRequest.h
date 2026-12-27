//
//  NFKTrainingRequest.h
//  InferKit
//

#ifndef NFKTrainingRequest_h
#define NFKTrainingRequest_h

#import <Foundation/Foundation.h>
#import <InferKit/NFKTrainingItem.h>

NS_ASSUME_NONNULL_BEGIN

/*! The error domain of a training run. Introduced in InferKit 0.4.0. */
extern NSErrorDomain const NFKTrainingErrorDomain;

/*!
	@enum       NFKTrainingError
	@abstract   Why a training run did not start or did not finish, in NFKTrainingErrorDomain. Introduced in
				InferKit 0.4.0.
	@constant   NFKTrainingErrorInvalidRequest The request does not fit the recipe. NFKTrainingProblemsKey
				holds every problem.
	@constant   NFKTrainingErrorUnusableItem An item is missing a value or holds one the recipe cannot read.
				NFKTrainingProblemsKey holds the problem with the item's index.
	@constant   NFKTrainingErrorDiverged A step's loss was not a finite number. The run writes no output, and
				the checkpoints it wrote before that step stay.
	@constant   NFKTrainingErrorUnreadableCheckpoint A checkpoint directory is missing, incomplete, or of a
				later format.
	@constant   NFKTrainingErrorUnwritableOutput The output or a checkpoint could not be written.
	@constant   NFKTrainingErrorEngineFailure The engine failed. NSUnderlyingErrorKey holds its error.
*/
typedef NS_ERROR_ENUM(NFKTrainingErrorDomain, NFKTrainingError) {
	NFKTrainingErrorInvalidRequest			= 1,
	NFKTrainingErrorUnusableItem			= 2,
	NFKTrainingErrorDiverged				= 3,
	NFKTrainingErrorUnreadableCheckpoint	= 4,
	NFKTrainingErrorUnwritableOutput		= 5,
	NFKTrainingErrorEngineFailure			= 6,
};

/*! The userInfo key of an NFKTrainingErrorDomain error: the NSArray of NFKTrainingProblem. Introduced in
	InferKit 0.4.0. */
extern NSString * const NFKTrainingProblemsKey;

#pragma mark Problem codes

/*! The recipe cannot run on this machine. Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingProblemRecipeUnavailable;
/*! No recipe has the request's identifier. Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingProblemUnknownRecipe;
/*! A setting's value does not fit its option. Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingProblemInvalidSetting;
/*! The model's files are missing. Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingProblemMissingModel;
/*! The request holds no items. Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingProblemNoItems;
/*! An item leaves out a value the recipe requires. Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingProblemMissingValue;
/*! An item's value cannot be read. Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingProblemUnreadableValue;
/*! The output's location cannot be written. Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingProblemUnwritableOutput;
/*! A checkpoint interval is set and no directory is, or the interval is negative. Introduced in
	InferKit 0.4.0. */
extern NSString * const NFKTrainingProblemInvalidCheckpoints;
/*! The checkpoint to resume from cannot be read. Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingProblemUnreadableCheckpoint;
/*! The request differs from the run that wrote the checkpoint. Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingProblemCheckpointMismatch;

/*!
	@class      NFKTrainingProblem
	@abstract   One thing about a training request a recipe cannot use, and why.
	@discussion key names the setting, the item's value, or the request's property; code is an
				NFKTrainingProblem* string; and message is a sentence a user interface shows. Introduced in
				InferKit 0.4.0.
*/
NS_SWIFT_SENDABLE
@interface NFKTrainingProblem : NSObject <NSCopying>

/*! The setting, value, or property the problem is with. */
@property (nonatomic, readonly, copy) NSString *key;
/*! What is wrong, an NFKTrainingProblem* string. */
@property (nonatomic, readonly, copy) NSString *code;
/*! The sentence that explains the problem. */
@property (nonatomic, readonly, copy) NSString *message;
/*! The item's index, or NSNotFound for a problem with no item. */
@property (nonatomic, readonly) NSUInteger itemIndex;

/*! A problem with an item, or with no item when itemIndex is NSNotFound. */
- (instancetype)initWithKey:(NSString *)key
					   code:(NSString *)code
					message:(NSString *)message
				  itemIndex:(NSUInteger)itemIndex NS_DESIGNATED_INITIALIZER;

/*! A problem with no item. */
- (instancetype)initWithKey:(NSString *)key code:(NSString *)code message:(NSString *)message;

/*! The problem as JSON values: key, code, message, and itemIndex when there is one. */
- (NSDictionary<NSString *, id> *)dictionaryRepresentation;

- (instancetype)init NS_UNAVAILABLE;
+ (instancetype)new NS_UNAVAILABLE;

@end

/*!
	@class      NFKTrainingRequest
	@abstract   What a training run reads and where it writes.
	@discussion An engine copies the request when the run starts, so a later change does not reach the run.

				A run pauses by stopAndSave with a checkpoint directory set. A new request with
				resumeCheckpointURL continues it. The new request names the same recipe, item set, and
				settings. The step count alone may differ, for a recipe whose canExtendSteps is YES.
				Introduced in InferKit 0.4.0.
*/
@interface NFKTrainingRequest : NSObject <NSCopying>

/*! The recipe to run, an NFKTrainingRecipe identifier. */
@property (nonatomic, copy) NSString *recipeIdentifier;
/*! The model to train: its release directory, or its weights file where the recipe reads one. */
@property (nonatomic, copy) NSURL *modelURL;
/*! The items to learn from. */
@property (nonatomic, strong) id<NFKTrainingItemSource> items;
/*! A name for the item set, such as a hash of its files. A checkpoint stores it, and a request that
	resumes the checkpoint must carry the same one. nil compares the sets by their counts alone. */
@property (nonatomic, copy, nullable) NSString *itemsIdentifier;
/*! The recipe's settings by option key. A setting left out takes the option's default. */
@property (nonatomic, copy) NSDictionary<NSString *, id> *settings;
/*! The file the trained adapter or weights are written to. */
@property (nonatomic, copy) NSURL *outputURL;

/*! The directory checkpoints are written to, each in a directory of its own; nil writes none. */
@property (nonatomic, copy, nullable) NSURL *checkpointDirectoryURL;
/*! How many steps pass between checkpoints. A run with a checkpoint directory also writes one after its
	last step. 0, the default, writes that one alone. */
@property (nonatomic) NSInteger checkpointInterval;
/*! How many of the checkpoints this run writes stay on disk, the newest ones. 0, the default, keeps all. A
	run never deletes a checkpoint it did not write. */
@property (nonatomic) NSInteger checkpointsToKeep;
/*! The checkpoint directory to continue from, or nil to start at the first step. */
@property (nonatomic, copy, nullable) NSURL *resumeCheckpointURL;

/*! A request with every required field and no settings or checkpoints. */
- (instancetype)initWithRecipeIdentifier:(NSString *)recipeIdentifier
								modelURL:(NSURL *)modelURL
								   items:(id<NFKTrainingItemSource>)items
							   outputURL:(NSURL *)outputURL NS_DESIGNATED_INITIALIZER;

- (instancetype)init NS_UNAVAILABLE;
+ (instancetype)new NS_UNAVAILABLE;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKTrainingRequest_h */
