//
//  NFKTrainingRequest.m
//  InferKit
//

#import "NFKTrainingRequest.h"

NSErrorDomain const NFKTrainingErrorDomain = @"NFKTrainingErrorDomain";
NSString * const NFKTrainingProblemsKey = @"NFKTrainingProblems";

NSString * const NFKTrainingProblemRecipeUnavailable	= @"recipe-unavailable";
NSString * const NFKTrainingProblemUnknownRecipe		= @"unknown-recipe";
NSString * const NFKTrainingProblemInvalidSetting		= @"invalid-setting";
NSString * const NFKTrainingProblemMissingModel			= @"missing-model";
NSString * const NFKTrainingProblemNoItems				= @"no-items";
NSString * const NFKTrainingProblemMissingValue			= @"missing-value";
NSString * const NFKTrainingProblemUnreadableValue		= @"unreadable-value";
NSString * const NFKTrainingProblemUnwritableOutput		= @"unwritable-output";
NSString * const NFKTrainingProblemInvalidCheckpoints	= @"invalid-checkpoints";
NSString * const NFKTrainingProblemUnreadableCheckpoint	= @"unreadable-checkpoint";
NSString * const NFKTrainingProblemCheckpointMismatch	= @"checkpoint-mismatch";

#pragma mark - NFKTrainingProblem

@implementation NFKTrainingProblem

- (instancetype)initWithKey:(NSString *)key code:(NSString *)code message:(NSString *)message itemIndex:(NSUInteger)itemIndex
{
	self = [super init];
	if (self != nil) {
		_key = [key copy];
		_code = [code copy];
		_message = [message copy];
		_itemIndex = itemIndex;
	}
	return self;
}

- (instancetype)initWithKey:(NSString *)key code:(NSString *)code message:(NSString *)message
{
	return [self initWithKey:key code:code message:message itemIndex:NSNotFound];
}

- (NSDictionary<NSString *, id> *)dictionaryRepresentation
{
	NSMutableDictionary<NSString *, id> *dictionary = [@{ @"key": self.key, @"code": self.code,
														  @"message": self.message } mutableCopy];
	if (self.itemIndex != NSNotFound) {
		dictionary[@"itemIndex"] = @(self.itemIndex);
	}
	return [dictionary copy];
}

- (id)copyWithZone:(nullable NSZone *)zone
{
	return self;
}

- (BOOL)isEqual:(id)object
{
	if (![object isKindOfClass:NFKTrainingProblem.class]) {
		return NO;
	}
	return [[object dictionaryRepresentation] isEqualToDictionary:self.dictionaryRepresentation];
}

- (NSUInteger)hash
{
	return self.key.hash ^ self.code.hash ^ self.itemIndex;
}

- (NSString *)description
{
	return [NSString stringWithFormat:@"<%@ %@>", NSStringFromClass(self.class), self.dictionaryRepresentation];
}

@end

#pragma mark - NFKTrainingRequest

@implementation NFKTrainingRequest

- (instancetype)initWithRecipeIdentifier:(NSString *)recipeIdentifier modelURL:(NSURL *)modelURL
								   items:(id<NFKTrainingItemSource>)items outputURL:(NSURL *)outputURL
{
	self = [super init];
	if (self != nil) {
		_recipeIdentifier = [recipeIdentifier copy];
		_modelURL = [modelURL copy];
		_items = items;
		_outputURL = [outputURL copy];
		_settings = @{};
	}
	return self;
}

- (id)copyWithZone:(nullable NSZone *)zone
{
	NFKTrainingRequest *copy = [[NFKTrainingRequest allocWithZone:zone] initWithRecipeIdentifier:self.recipeIdentifier
																						modelURL:self.modelURL
																						   items:self.items
																					   outputURL:self.outputURL];
	copy.itemsIdentifier = self.itemsIdentifier;
	copy.settings = self.settings;
	copy.checkpointDirectoryURL = self.checkpointDirectoryURL;
	copy.checkpointInterval = self.checkpointInterval;
	copy.checkpointsToKeep = self.checkpointsToKeep;
	copy.resumeCheckpointURL = self.resumeCheckpointURL;
	return copy;
}

@end
