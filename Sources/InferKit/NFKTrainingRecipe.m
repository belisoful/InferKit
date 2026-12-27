//
//  NFKTrainingRecipe.m
//  InferKit
//

#import "NFKTrainingRecipe.h"
#import "NFKTrainingCheckpoint.h"
#import "NFKModelDescriptorPrivate.h"

NSString * const NFKTrainingLevelLoRA			= @"lora";
NSString * const NFKTrainingLevelProbe			= @"probe";
NSString * const NFKTrainingLevelHead			= @"head";
NSString * const NFKTrainingLevelZeroReference	= @"zero-reference";
NSString * const NFKTrainingLevelFull			= @"full";

NSString * const NFKTrainingOutputKindAdapter	= @"adapter";
NSString * const NFKTrainingOutputKindWeights	= @"weights";

NSString * const NFKTrainingSettingSteps		= @"steps";
NSString * const NFKTrainingSettingRank			= @"rank";
NSString * const NFKTrainingSettingAlpha		= @"alpha";
NSString * const NFKTrainingSettingLearningRate	= @"learningRate";
NSString * const NFKTrainingSettingWeightDecay	= @"weightDecay";
NSString * const NFKTrainingSettingGradientNorm	= @"gradientNorm";
NSString * const NFKTrainingSettingBatchSize	= @"batchSize";
NSString * const NFKTrainingSettingSeed			= @"seed";
NSString * const NFKTrainingSettingResolution	= @"resolution";
NSString * const NFKTrainingSettingBaseBits		= @"baseBits";

NSString * const NFKTrainingMemoryBasisMeasured		= @"measured";
NSString * const NFKTrainingMemoryBasisApproximate	= @"approximate";
NSString * const NFKTrainingMemoryBasisUnknown		= @"unknown";

#pragma mark - NFKTrainingMemoryEstimate

@implementation NFKTrainingMemoryEstimate

- (instancetype)initWithOptionalPeakByteCount:(nullable NSNumber *)peakByteCount basis:(NSString *)basis
{
	self = [super init];
	if (self != nil) {
		_peakByteCount = [peakByteCount copy];
		_basis = [basis copy];
	}
	return self;
}

- (instancetype)initWithPeakByteCount:(NSInteger)peakByteCount basis:(NSString *)basis
{
	return [self initWithOptionalPeakByteCount:@(peakByteCount) basis:basis];
}

+ (instancetype)unknownEstimate
{
	return [[self alloc] initWithOptionalPeakByteCount:nil basis:NFKTrainingMemoryBasisUnknown];
}

- (id)copyWithZone:(nullable NSZone *)zone
{
	return self;
}

@end

#pragma mark - NFKTrainingRecipe

@implementation NFKTrainingRecipe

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
						   problem:(nullable NSString *)problem
{
	self = [super init];
	if (self != nil) {
		_identifier = [identifier copy];
		_modelIdentifier = [modelIdentifier copy];
		_displayName = [displayName copy];
		_summary = [summary copy];
		_level = [level copy];
		_inputPorts = [inputPorts copy];
		_outputPorts = [outputPorts copy];
		_settings = [settings copy];
		_outputKind = [outputKind copy];
		_adapterBase = [adapterBase copy];
		_canExtendSteps = canExtendSteps;
		_problem = [problem copy];
	}
	return self;
}

- (nullable NFKModelOption *)settingWithKey:(NSString *)key
{
	for (NFKModelOption *setting in self.settings) {
		if ([setting.key isEqualToString:key]) {
			return setting;
		}
	}
	return nil;
}

#pragma mark Settings

// The descriptor whose option validation the settings go through.
- (NFKModelDescriptor *)settingsDescriptor
{
	return [[NFKModelDescriptor alloc] initWithIdentifier:self.identifier displayName:nil family:self.identifier
												  summary:nil engine:NFKModelEnginePlugin registryName:nil
										providerClassName:nil tasks:nil inputModalities:nil outputModalities:nil
												   inputs:nil outputs:nil options:self.settings variants:nil license:nil
											 requirements:nil residencies:nil standIn:NO introducedVersion:nil
											   extensions:nil];
}

- (NSArray<NFKTrainingProblem *> *)problemsWithSettings:(nullable NSDictionary<NSString *, id> *)settings
{
	NSMutableArray<NFKTrainingProblem *> *problems = [NSMutableArray array];
	for (NFKModelOptionProblem *problem in [self.settingsDescriptor problemsWithOptions:settings stage:nil]) {
		[problems addObject:[[NFKTrainingProblem alloc] initWithKey:problem.key code:NFKTrainingProblemInvalidSetting
															message:problem.message]];
	}
	return problems;
}

- (nullable NSDictionary<NSString *, id> *)resolvedSettings:(nullable NSDictionary<NSString *, id> *)settings
													  error:(NSError **)error
{
	NSDictionary<NSString *, id> *resolved = [self.settingsDescriptor resolvedOptions:settings stage:nil error:NULL];
	if (resolved == nil && error != NULL) {
		NSArray<NFKTrainingProblem *> *problems = [self problemsWithSettings:settings];
		*error = [NSError errorWithDomain:NFKTrainingErrorDomain code:NFKTrainingErrorInvalidRequest userInfo:@{
			NSLocalizedDescriptionKey: problems.firstObject.message ?: @"A setting does not fit the recipe.",
			NFKTrainingProblemsKey: problems }];
	}
	return resolved;
}

#pragma mark Request

- (NSArray<NFKTrainingProblem *> *)problemsWithRequest:(NFKTrainingRequest *)request
{
	NSMutableArray<NFKTrainingProblem *> *problems = [NSMutableArray array];
	if (self.problem != nil) {
		[problems addObject:[[NFKTrainingProblem alloc] initWithKey:@"recipeIdentifier"
															   code:NFKTrainingProblemRecipeUnavailable
															message:self.problem]];
	}
	NSArray<NFKTrainingProblem *> *settingProblems = [self problemsWithSettings:request.settings];
	[problems addObjectsFromArray:settingProblems];
	[problems addObjectsFromArray:[self problemsWithLocationsOfRequest:request]];
	[problems addObjectsFromArray:[self problemsWithItemsOfRequest:request]];
	if (request.resumeCheckpointURL != nil && settingProblems.count == 0) {
		[problems addObjectsFromArray:[self problemsWithResumeOfRequest:request]];
	}
	return [problems copy];
}

- (NSArray<NFKTrainingProblem *> *)problemsWithLocationsOfRequest:(NFKTrainingRequest *)request
{
	NSMutableArray<NFKTrainingProblem *> *problems = [NSMutableArray array];
	NSFileManager *files = NSFileManager.defaultManager;
	if (!request.modelURL.isFileURL || ![files fileExistsAtPath:request.modelURL.path]) {
		[problems addObject:[[NFKTrainingProblem alloc]
			initWithKey:@"modelURL" code:NFKTrainingProblemMissingModel
				message:[NSString stringWithFormat:@"There is no model at %@.", request.modelURL.path]]];
	}
	BOOL isDirectory = NO;
	BOOL exists = [files fileExistsAtPath:request.outputURL.path isDirectory:&isDirectory];
	NSString *folder = request.outputURL.URLByDeletingLastPathComponent.path;
	if (!request.outputURL.isFileURL || ![request.outputURL.pathExtension isEqualToString:@"safetensors"]) {
		[problems addObject:[[NFKTrainingProblem alloc]
			initWithKey:@"outputURL" code:NFKTrainingProblemUnwritableOutput
				message:@"The output is a file whose name ends in .safetensors."]];
	} else if ((exists && isDirectory) || ![files isWritableFileAtPath:folder]) {
		[problems addObject:[[NFKTrainingProblem alloc]
			initWithKey:@"outputURL" code:NFKTrainingProblemUnwritableOutput
				message:[NSString stringWithFormat:@"The output cannot be written at %@.", request.outputURL.path]]];
	}
	if (request.checkpointInterval < 0 || request.checkpointsToKeep < 0) {
		[problems addObject:[[NFKTrainingProblem alloc]
			initWithKey:request.checkpointInterval < 0 ? @"checkpointInterval" : @"checkpointsToKeep"
				   code:NFKTrainingProblemInvalidCheckpoints message:@"The checkpoint counts are 0 or more."]];
	} else if (request.checkpointInterval > 0 && request.checkpointDirectoryURL == nil) {
		[problems addObject:[[NFKTrainingProblem alloc]
			initWithKey:@"checkpointDirectoryURL" code:NFKTrainingProblemInvalidCheckpoints
				message:@"A checkpoint interval needs a directory to write the checkpoints to."]];
	}
	return problems;
}

- (NSArray<NFKTrainingProblem *> *)problemsWithItemsOfRequest:(NFKTrainingRequest *)request
{
	if (request.items.trainingItemCount == 0) {
		return @[ [[NFKTrainingProblem alloc] initWithKey:@"items" code:NFKTrainingProblemNoItems
												  message:@"A run needs at least one training item."] ];
	}
	if (![request.items isKindOfClass:NFKTrainingItemList.class]) {
		return @[];
	}
	NSMutableArray<NFKTrainingProblem *> *problems = [NSMutableArray array];
	NSArray<NFKTrainingItem *> *items = [(NFKTrainingItemList *)request.items items];
	[items enumerateObjectsUsingBlock:^(NFKTrainingItem *item, NSUInteger index, BOOL *stop) {
		[problems addObjectsFromArray:[self problemsWithItem:item atIndex:index]];
	}];
	return problems;
}

- (NSArray<NFKTrainingProblem *> *)problemsWithItem:(NFKTrainingItem *)item atIndex:(NSUInteger)index
{
	NSMutableArray<NFKTrainingProblem *> *problems = [NSMutableArray array];
	void (^check)(NSArray<NFKModelPort *> *, NSDictionary<NSString *, id> *, NSString *) =
		^(NSArray<NFKModelPort *> *ports, NSDictionary<NSString *, id> *values, NSString *side) {
		for (NFKModelPort *port in ports) {
			if (port.required && values[port.key] == nil) {
				NSString *message = [NSString stringWithFormat:@"Item %lu has no %@ \"%@\".", (unsigned long)index, side, port.key];
				[problems addObject:[[NFKTrainingProblem alloc]
					initWithKey:[NSString stringWithFormat:@"%@s.%@", side, port.key]
						   code:NFKTrainingProblemMissingValue message:message itemIndex:index]];
			}
		}
	};
	check(self.inputPorts, item.inputs, @"input");
	check(self.outputPorts, item.outputs, @"output");
	return problems;
}

- (NSArray<NFKTrainingProblem *> *)problemsWithResumeOfRequest:(NFKTrainingRequest *)request
{
	NSError *error = nil;
	NFKTrainingCheckpoint *checkpoint = [NFKTrainingCheckpoint checkpointWithDirectoryURL:request.resumeCheckpointURL
																					error:&error];
	if (checkpoint == nil) {
		return @[ [[NFKTrainingProblem alloc] initWithKey:@"resumeCheckpointURL" code:NFKTrainingProblemUnreadableCheckpoint
												  message:error.localizedDescription] ];
	}
	return [checkpoint problemsResumingRequest:request recipe:self];
}

#pragma mark Values

- (NSDictionary<NSString *, id> *)dictionaryRepresentation
{
	NSMutableDictionary<NSString *, id> *dictionary = [@{
		@"id": self.identifier, @"model": self.modelIdentifier, @"displayName": self.displayName,
		@"level": self.level, @"outputKind": self.outputKind, @"canExtendSteps": @(self.canExtendSteps),
		@"inputs": NFKModelDictionariesOf(self.inputPorts), @"outputs": NFKModelDictionariesOf(self.outputPorts),
		@"settings": NFKModelDictionariesOf(self.settings),
	} mutableCopy];
	dictionary[@"summary"] = self.summary;
	dictionary[@"adapterBase"] = self.adapterBase;
	dictionary[@"problem"] = self.problem;
	return [dictionary copy];
}

- (id)copyWithZone:(nullable NSZone *)zone
{
	return self;
}

- (BOOL)isEqual:(id)object
{
	return NFKModelIsEqualDescription(self, object, NFKTrainingRecipe.class);
}

- (NSUInteger)hash
{
	return self.identifier.hash;
}

@end
