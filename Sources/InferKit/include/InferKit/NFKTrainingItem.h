//
//  NFKTrainingItem.h
//  InferKit
//

#ifndef NFKTrainingItem_h
#define NFKTrainingItem_h

#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/*!
	@class      NFKTrainingItem
	@abstract   One example a training run learns from: what the model is given, and what it should answer.
	@discussion inputs holds values under the NFKInput* keys an NFKInferenceRequest uses, and outputs the
				wanted values under the NFKOutput* keys an NFKInferenceResult uses. The two are separate
				because an input and an output key can be the same string: NFKInputImage and NFKOutputImage
				both read "image". Examples:
				- an image with its caption, for a text-to-image model → inputs {NFKInputPrompt},
				  outputs {NFKOutputImage}
				- a picture before and after, for a restoration model → inputs {NFKInputImage},
				  outputs {NFKOutputImage}
				- a clip with its transcript, for speech recognition → inputs {NFKInputAudio},
				  outputs {NFKOutputText}
				An image value is a file NSURL or any value NFKInputImage takes. A recipe's inputPorts and
				outputPorts name the keys it reads. Introduced in InferKit 0.4.0.
*/
@interface NFKTrainingItem : NSObject <NSCopying>

/*! What the model is given, by NFKInput* key. */
@property (nonatomic, readonly, copy) NSDictionary<NSString *, id> *inputs;
/*! What the model should answer, by NFKOutput* key. */
@property (nonatomic, readonly, copy) NSDictionary<NSString *, id> *outputs;

/*! An item with its inputs and outputs. */
- (instancetype)initWithInputs:(NSDictionary<NSString *, id> *)inputs
					   outputs:(NSDictionary<NSString *, id> *)outputs NS_DESIGNATED_INITIALIZER;

- (instancetype)init NS_UNAVAILABLE;
+ (instancetype)new NS_UNAVAILABLE;

@end

/*!
	@protocol   NFKTrainingItemSource
	@abstract   A set of training items a run reads one at a time, so a large set stays on disk.
	@discussion An engine reads the source on the run's own thread, in index order, while the job's phase is
				NFKTrainingPhasePreparingItems. It asks for each item once in a run, encodes it, and keeps
				the encoded form, so a source can render an item when asked and hold none. The count does not
				change during a run. Introduced in InferKit 0.4.0.
*/
@protocol NFKTrainingItemSource <NSObject>

/*! How many items the set holds. */
@property (nonatomic, readonly) NSUInteger trainingItemCount;

/*! The item at index, or nil with error set. A nil item ends the run with
	NFKTrainingErrorUnusableItem, the source's error under NSUnderlyingErrorKey. */
- (nullable NFKTrainingItem *)trainingItemAtIndex:(NSUInteger)index error:(NSError **)error;

@end

/*!
	@class      NFKTrainingItemList
	@abstract   An item source over items held in memory. Introduced in InferKit 0.4.0.
*/
@interface NFKTrainingItemList : NSObject <NFKTrainingItemSource>

/*! The items, in order. */
@property (nonatomic, readonly, copy) NSArray<NFKTrainingItem *> *items;

/*! A source over the items. */
- (instancetype)initWithItems:(NSArray<NFKTrainingItem *> *)items NS_DESIGNATED_INITIALIZER;

- (instancetype)init NS_UNAVAILABLE;
+ (instancetype)new NS_UNAVAILABLE;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKTrainingItem_h */
