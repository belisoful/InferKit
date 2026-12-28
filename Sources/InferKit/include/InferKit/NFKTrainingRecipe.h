//
//  NFKTrainingRecipe.h
//  InferKit
//

#ifndef NFKTrainingRecipe_h
#define NFKTrainingRecipe_h

#import <Foundation/Foundation.h>
#import <InferKit/NFKModelDescriptor.h>
#import <InferKit/NFKTrainingRequest.h>

NS_ASSUME_NONNULL_BEGIN

#pragma mark Levels

/*! Low-rank adapters train beside a frozen network. Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingLevelLoRA;
/*! A small classifier trains over a frozen network's embedding. Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingLevelProbe;
/*! The network's head trains for new classes, the backbone frozen or slowed. Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingLevelHead;
/*! The network trains with no wanted outputs, on a loss of the input alone. Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingLevelZeroReference;
/*! Every weight trains. Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingLevelFull;

#pragma mark Output kinds

/*! The run writes an adapter, which loads beside the base model. Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingOutputKindAdapter;
/*! The run writes the model's weights, which load in place of the base model's. Introduced in
	InferKit 0.4.0. */
extern NSString * const NFKTrainingOutputKindWeights;

#pragma mark Setting keys

/*! How many updates the run makes (integer). Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingSettingSteps;
/*! The adapters' rank (integer). Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingSettingRank;
/*! The adapters' alpha; their scale is alpha over rank (number). Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingSettingAlpha;
/*! The optimizer's learning rate (number). Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingSettingLearningRate;
/*! The optimizer's weight decay (number). Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingSettingWeightDecay;
/*! The bound on the global gradient norm; 0 bounds nothing (number). Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingSettingGradientNorm;
/*! How many items each update reads (integer). Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingSettingBatchSize;
/*! The seed of every draw the run makes (integer). Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingSettingSeed;
/*! The side in pixels of the square whose area each training image is scaled to (integer). Introduced in
	InferKit 0.4.0. */
extern NSString * const NFKTrainingSettingResolution;
/*! The bits the frozen base's weights are packed to; 0 keeps the stored precision (integer). Introduced in
	InferKit 0.4.0. */
extern NSString * const NFKTrainingSettingBaseBits;

#pragma mark Memory

/*! The estimate is a peak recorded from a run with these settings. Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingMemoryBasisMeasured;
/*! The estimate is derived from recorded peaks or from the weights' sizes. Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingMemoryBasisApproximate;
/*! There is no estimate. Introduced in InferKit 0.4.0. */
extern NSString * const NFKTrainingMemoryBasisUnknown;

/*!
	@class      NFKTrainingMemoryEstimate
	@abstract   The memory a training run needs at its peak. Introduced in InferKit 0.4.0.
*/
NS_SWIFT_SENDABLE
@interface NFKTrainingMemoryEstimate : NSObject <NSCopying>

/*! The most memory the run needs in bytes, beside what the process holds without it: the greater of the
	process's footprint and the engine's active memory, which can exceed it. nil when basis is
	NFKTrainingMemoryBasisUnknown. */
@property (nonatomic, readonly, copy, nullable) NSNumber *peakByteCount;
/*! Where the figure comes from, an NFKTrainingMemoryBasis* string. */
@property (nonatomic, readonly, copy) NSString *basis;

/*! An estimate recorded or derived from recorded figures. */
- (instancetype)initWithPeakByteCount:(NSInteger)peakByteCount basis:(NSString *)basis;
/*! The estimate of a run nothing is known about. */
+ (instancetype)unknownEstimate;

- (instancetype)init NS_UNAVAILABLE;
+ (instancetype)new NS_UNAVAILABLE;

@end

#pragma mark - NFKTrainingRecipe

/*!
	@class      NFKTrainingRecipe
	@abstract   One way to train one model, described for a user interface: what an item holds, which
				settings the run takes, and what it writes.
	@discussion settings are NFKModelOption values whose defaults are the published recipe's. A recipe this
				machine cannot run states why in problem. Introduced in InferKit 0.4.0.
*/
NS_SWIFT_SENDABLE
@interface NFKTrainingRecipe : NSObject <NSCopying>

/*! The recipe's unique name, such as "flux-3-image-klein-base/lora". */
@property (nonatomic, readonly, copy) NSString *identifier;
/*! The catalog descriptor of the model the recipe trains. */
@property (nonatomic, readonly, copy) NSString *modelIdentifier;
/*! The recipe's name for a user interface. */
@property (nonatomic, readonly, copy) NSString *displayName;
/*! A sentence or two on what the recipe trains and whose recipe it is. */
@property (nonatomic, readonly, copy, nullable) NSString *summary;
/*! How much of the model trains, an NFKTrainingLevel* string. */
@property (nonatomic, readonly, copy) NSString *level;
/*! The values an item's inputs hold. */
@property (nonatomic, readonly, copy) NSArray<NFKModelPort *> *inputPorts;
/*! The values an item's outputs hold. */
@property (nonatomic, readonly, copy) NSArray<NFKModelPort *> *outputPorts;
/*! The settings the run takes. */
@property (nonatomic, readonly, copy) NSArray<NFKModelOption *> *settings;
/*! What the run writes, an NFKTrainingOutputKind* string. */
@property (nonatomic, readonly, copy) NSString *outputKind;
/*! The base an adapter names in its file, one of the model descriptor's adapterBases; nil for weights. */
@property (nonatomic, readonly, copy, nullable) NSString *adapterBase;
/*! YES when a resumed run may ask for more steps and still equal one uninterrupted run. NO where the
	learning-rate schedule depends on the step count. */
@property (nonatomic, readonly) BOOL canExtendSteps;
/*! Why this machine cannot run the recipe, or nil when it can. */
@property (nonatomic, readonly, copy, nullable) NSString *problem;

/*! A recipe with every field. */
- (instancetype)initWithIdentifier:(NSString *)identifier
				   modelIdentifier:(NSString *)modelIdentifier
					   displayName:(NSString *)displayName
						   summary:(nullable NSString *)summary
							 level:(NSString *)level
						inputPorts:(NSArray<NFKModelPort *> *)inputPorts
					   outputPorts:(NSArray<NFKModelPort *> *)outputPorts
						  settings:(NSArray<NFKModelOption *> *)settings
						outputKind:(NSString *)outputKind
					   adapterBase:(nullable NSString *)adapterBase
					canExtendSteps:(BOOL)canExtendSteps
						   problem:(nullable NSString *)problem NS_DESIGNATED_INITIALIZER;

/*! The setting with the key, or nil. */
- (nullable NFKModelOption *)settingWithKey:(NSString *)key;

/*! The values converted to each setting's kind, with each absent setting at its default. Returns nil and
	sets error (NFKTrainingErrorInvalidRequest, the problems under NFKTrainingProblemsKey) when a value does
	not fit its setting. */
- (nullable NSDictionary<NSString *, id> *)resolvedSettings:(nullable NSDictionary<NSString *, id> *)settings
													  error:(NSError **)error;

/*!
	@method     problemsWithRequest:
	@abstract   Everything about a request the recipe cannot use, found without loading the model.
	@discussion Checks the machine, the settings, the model's and the output's locations, the checkpoint
				fields, and the checkpoint to resume. Items held in an NFKTrainingItemList are checked for
				the values the recipe requires. Another source's items are read only by the run, which ends
				at the first one it cannot use.
*/
- (NSArray<NFKTrainingProblem *> *)problemsWithRequest:(NFKTrainingRequest *)request;

/*! The problems of one item: each required value it leaves out. An engine calls it on every item a source
	gives. */
- (NSArray<NFKTrainingProblem *> *)problemsWithItem:(NFKTrainingItem *)item atIndex:(NSUInteger)index;

/*! The recipe as JSON values. */
- (NSDictionary<NSString *, id> *)dictionaryRepresentation;

- (instancetype)init NS_UNAVAILABLE;
+ (instancetype)new NS_UNAVAILABLE;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKTrainingRecipe_h */
