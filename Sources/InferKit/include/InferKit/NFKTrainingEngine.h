//
//  NFKTrainingEngine.h
//  InferKit
//

#ifndef NFKTrainingEngine_h
#define NFKTrainingEngine_h

#import <Foundation/Foundation.h>
#import <InferKit/NFKTrainingItem.h>
#import <InferKit/NFKTrainingRequest.h>
#import <InferKit/NFKTrainingRecipe.h>
#import <InferKit/NFKTrainingCheckpoint.h>
#import <InferKit/NFKTrainingJob.h>

NS_ASSUME_NONNULL_BEGIN

/*!
	@protocol   NFKTrainingEngine
	@abstract   An object that trains the models it has recipes for.
	@discussion NFKMLXTrainingEngine in InferKitMLX trains the MLX models. An app lists the recipes, shows a
				recipe's ports and settings, checks a request with problemsWithRequest:, and starts it. An
				engine runs one request at a time and holds the others in the order they were started.
				Introduced in InferKit 0.4.0.
*/
@protocol NFKTrainingEngine <NSObject>

/*! Every recipe, the ones this machine cannot run included. */
@property (nonatomic, readonly, copy) NSArray<NFKTrainingRecipe *> *recipes;

/*! The recipes that train the model with a catalog identifier. */
- (NSArray<NFKTrainingRecipe *> *)recipesForModelIdentifier:(NSString *)modelIdentifier;

/*! The recipe with an identifier, or nil. */
- (nullable NFKTrainingRecipe *)recipeWithIdentifier:(NSString *)identifier;

/*! Everything about the request that keeps it from running, found without loading the model. Empty when it
	can start. */
- (NSArray<NFKTrainingProblem *> *)problemsWithRequest:(NFKTrainingRequest *)request;

/*! The memory the request's run needs at its peak. */
- (NFKTrainingMemoryEstimate *)memoryEstimateForRequest:(NFKTrainingRequest *)request;

/*! Starts the run and returns its job at once. The run has a thread of its own. Returns nil and sets error
	(NFKTrainingErrorInvalidRequest, the problems under NFKTrainingProblemsKey) when the request has
	problems. */
- (nullable NFKTrainingJob *)startTrainingWithRequest:(NFKTrainingRequest *)request error:(NSError **)error
	NS_SWIFT_NAME(startTraining(_:));

@end

NS_ASSUME_NONNULL_END

#endif /* NFKTrainingEngine_h */
