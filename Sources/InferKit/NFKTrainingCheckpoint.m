//
//  NFKTrainingCheckpoint.m
//  InferKit
//

#import "NFKTrainingCheckpoint.h"
#import "NFKTrainingRecipe.h"
#import "NFKModelAdapter.h"
#import "NFKModelDescriptorPrivate.h"

static NSString * const NFKTrainingManifestName = @"checkpoint.json";
static const NSInteger NFKTrainingManifestFormat = 1;

NSDictionary<NSString *, id> *NFKTrainingLoadOptions(NSURL *outputURL, NSString *outputKind)
{
	if (![outputKind isEqualToString:NFKTrainingOutputKindAdapter]) {
		return @{};
	}
	NSDictionary<NSString *, id> *adapter = @{ NFKModelAdapterPath: outputURL.path, NFKModelAdapterStrength: @1 };
	return @{ NFKModelLoadOptionAdapters: @[ adapter ] };
}

@implementation NFKTrainingCheckpoint

+ (BOOL)failCode:(NFKTrainingError)code reason:(NSString *)reason underlying:(nullable NSError *)underlying
		   error:(NSError **)error
{
	if (error != NULL) {
		NSMutableDictionary<NSErrorUserInfoKey, id> *userInfo = [@{ NSLocalizedDescriptionKey: reason } mutableCopy];
		userInfo[NSUnderlyingErrorKey] = underlying;
		*error = [NSError errorWithDomain:NFKTrainingErrorDomain code:code userInfo:userInfo];
	}
	return NO;
}

- (instancetype)initWithDirectoryURL:(NSURL *)directoryURL
					recipeIdentifier:(NSString *)recipeIdentifier outputName:(NSString *)outputName
						  outputKind:(NSString *)outputKind completedSteps:(NSInteger)completedSteps
						   itemCount:(NSUInteger)itemCount settings:(NSDictionary<NSString *, id> *)settings
					 itemsIdentifier:(nullable NSString *)itemsIdentifier
{
	self = [super init];
	if (self != nil) {
		_directoryURL = [directoryURL copy];
		_recipeIdentifier = [recipeIdentifier copy];
		_completedSteps = completedSteps;
		_settings = [settings copy];
		_itemsIdentifier = [itemsIdentifier copy];
		_itemCount = itemCount;
		_outputURL = [directoryURL URLByAppendingPathComponent:outputName isDirectory:NO];
		_outputKind = [outputKind copy];
	}
	return self;
}

#pragma mark Reading

+ (nullable instancetype)checkpointWithDirectoryURL:(NSURL *)directoryURL error:(NSError **)error
{
	NSURL *manifestURL = [directoryURL URLByAppendingPathComponent:NFKTrainingManifestName isDirectory:NO];
	NSError *underlying = nil;
	NSData *data = [NSData dataWithContentsOfURL:manifestURL options:0 error:&underlying];
	id object = data != nil ? [NSJSONSerialization JSONObjectWithData:data options:0 error:&underlying] : nil;
	NFKModelFieldReader *reader = object != nil
		? [NFKModelFieldReader readerWithObject:object path:NFKTrainingManifestName error:&underlying] : nil;
	NFKTrainingCheckpoint *checkpoint = reader != nil
		? [self checkpointWithDirectoryURL:directoryURL reader:reader error:&underlying] : nil;
	if (checkpoint == nil) {
		[self failCode:NFKTrainingErrorUnreadableCheckpoint
				reason:[NSString stringWithFormat:@"There is no readable training checkpoint at %@. %@", directoryURL.path,
						underlying.localizedDescription ?: @""]
			underlying:underlying error:error];
	}
	return checkpoint;
}

+ (nullable instancetype)checkpointWithDirectoryURL:(NSURL *)directoryURL reader:(NFKModelFieldReader *)reader
											  error:(NSError **)error
{
	NSNumber *format = nil;
	NSNumber *completedSteps = nil;
	NSNumber *itemCount = nil;
	NSString *recipe = nil;
	NSString *outputName = nil;
	NSString *outputKind = nil;
	NSString *itemsIdentifier = nil;
	NSDictionary<NSString *, id> *settings = nil;
	BOOL read = [reader readNumber:@"format" into:&format error:error]
		&& [reader readString:@"recipe" required:YES into:&recipe error:error]
		&& [reader readString:@"output" required:YES into:&outputName error:error]
		&& [reader readString:@"outputKind" required:YES into:&outputKind error:error]
		&& [reader readString:@"itemsIdentifier" required:NO into:&itemsIdentifier error:error]
		&& [reader readNumber:@"completedSteps" into:&completedSteps error:error]
		&& [reader readNumber:@"itemCount" into:&itemCount error:error]
		&& [reader readJSONDictionary:@"settings" into:&settings error:error];
	if (!read) {
		return nil;
	}
	if (format.integerValue != NFKTrainingManifestFormat) {
		[reader failField:@"format" reason:@"is not one this version reads" error:error];
		return nil;
	}
	if (completedSteps.integerValue < 1 || itemCount.integerValue < 1) {
		[reader failField:completedSteps.integerValue < 1 ? @"completedSteps" : @"itemCount"
				   reason:@"is not a positive count" error:error];
		return nil;
	}
	NSURL *outputURL = [directoryURL URLByAppendingPathComponent:outputName isDirectory:NO];
	if (![outputName.lastPathComponent isEqualToString:outputName]
		|| ![NSFileManager.defaultManager fileExistsAtPath:outputURL.path]) {
		[reader failField:@"output" reason:@"names no file in the checkpoint" error:error];
		return nil;
	}
	return [[self alloc] initWithDirectoryURL:directoryURL recipeIdentifier:recipe outputName:outputName
								   outputKind:outputKind completedSteps:completedSteps.integerValue
									itemCount:itemCount.unsignedIntegerValue settings:settings ?: @{}
							  itemsIdentifier:itemsIdentifier];
}

+ (NSArray<NFKTrainingCheckpoint *> *)checkpointsInDirectoryURL:(NSURL *)directoryURL
{
	NSArray<NSURL *> *contents = [NSFileManager.defaultManager
		contentsOfDirectoryAtURL:directoryURL includingPropertiesForKeys:nil
						 options:NSDirectoryEnumerationSkipsHiddenFiles error:NULL];
	NSMutableArray<NFKTrainingCheckpoint *> *checkpoints = [NSMutableArray array];
	for (NSURL *url in contents) {
		NFKTrainingCheckpoint *checkpoint = [self checkpointWithDirectoryURL:url error:NULL];
		if (checkpoint != nil) {
			[checkpoints addObject:checkpoint];
		}
	}
	return [checkpoints sortedArrayUsingComparator:^NSComparisonResult(NFKTrainingCheckpoint *a, NFKTrainingCheckpoint *b) {
		if (a.completedSteps != b.completedSteps) {
			return a.completedSteps < b.completedSteps ? NSOrderedAscending : NSOrderedDescending;
		}
		return [a.directoryURL.lastPathComponent localizedStandardCompare:b.directoryURL.lastPathComponent];
	}];
}

- (NSDictionary<NSString *, id> *)loadOptions
{
	return NFKTrainingLoadOptions(self.outputURL, self.outputKind);
}

- (id)copyWithZone:(nullable NSZone *)zone
{
	return self;
}

#pragma mark Resuming

- (NSArray<NFKTrainingProblem *> *)problemsResumingRequest:(NFKTrainingRequest *)request recipe:(NFKTrainingRecipe *)recipe
{
	if (![self.recipeIdentifier isEqualToString:recipe.identifier]) {
		return @[ [[NFKTrainingProblem alloc]
			initWithKey:@"recipeIdentifier" code:NFKTrainingProblemCheckpointMismatch
				message:[NSString stringWithFormat:@"The checkpoint is of the recipe %@, not %@.", self.recipeIdentifier,
						 recipe.identifier]] ];
	}
	NSError *error = nil;
	NSDictionary<NSString *, id> *settings = [recipe resolvedSettings:request.settings error:&error];
	if (settings == nil) {
		return error.userInfo[NFKTrainingProblemsKey] ?: @[];
	}
	NSMutableArray<NFKTrainingProblem *> *problems = [NSMutableArray array];
	NSMutableSet<NSString *> *keys = [NSMutableSet setWithArray:settings.allKeys];
	[keys addObjectsFromArray:self.settings.allKeys];
	for (NSString *key in [keys.allObjects sortedArrayUsingSelector:@selector(compare:)]) {
		NFKTrainingProblem *problem = [self problemWithSetting:key value:settings[key] recipe:recipe];
		if (problem != nil) {
			[problems addObject:problem];
		}
	}
	NFKTrainingProblem *itemsProblem = [self problemWithItemsOfRequest:request];
	if (itemsProblem != nil) {
		[problems addObject:itemsProblem];
	}
	return [problems copy];
}

- (nullable NFKTrainingProblem *)problemWithSetting:(NSString *)key value:(nullable id)value recipe:(NFKTrainingRecipe *)recipe
{
	id recorded = self.settings[key];
	if ([key isEqualToString:NFKTrainingSettingSteps] && [value integerValue] <= self.completedSteps) {
		return [[NFKTrainingProblem alloc]
			initWithKey:key code:NFKTrainingProblemCheckpointMismatch
				message:[NSString stringWithFormat:@"The checkpoint has already completed %ld steps, and the request asks for %@.",
						 (long)self.completedSteps, NFKModelOptionValueText(value)]];
	}
	BOOL extends = recipe.canExtendSteps && [key isEqualToString:NFKTrainingSettingSteps];
	if (extends || (value == recorded) || [value isEqual:recorded]) {
		return nil;
	}
	return [[NFKTrainingProblem alloc]
		initWithKey:key code:NFKTrainingProblemCheckpointMismatch
			message:[NSString stringWithFormat:@"The checkpoint's \"%@\" is %@, and the request's is %@.", key,
					 NFKModelOptionValueText(recorded), NFKModelOptionValueText(value)]];
}

- (nullable NFKTrainingProblem *)problemWithItemsOfRequest:(NFKTrainingRequest *)request
{
	NSUInteger count = request.items.trainingItemCount;
	if (count != self.itemCount) {
		return [[NFKTrainingProblem alloc]
			initWithKey:@"items" code:NFKTrainingProblemCheckpointMismatch
				message:[NSString stringWithFormat:@"The checkpoint learned from %lu items, and the request holds %lu.",
						 (unsigned long)self.itemCount, (unsigned long)count]];
	}
	NSString *identifier = request.itemsIdentifier;
	if ((identifier == self.itemsIdentifier) || [identifier isEqualToString:self.itemsIdentifier ?: @""]) {
		return nil;
	}
	return [[NFKTrainingProblem alloc]
		initWithKey:@"itemsIdentifier" code:NFKTrainingProblemCheckpointMismatch
			message:@"The checkpoint learned from another set of items."];
}

#pragma mark Writing

+ (nullable instancetype)writeCheckpointForRequest:(NFKTrainingRequest *)request
											recipe:(NFKTrainingRecipe *)recipe
									completedSteps:(NSInteger)completedSteps
										  contents:(NS_NOESCAPE BOOL (^)(NSURL *, NSURL *, NSError **))contents
											 error:(NSError **)error
{
	NSURL *parent = request.checkpointDirectoryURL;
	NSDictionary<NSString *, id> *settings = [recipe resolvedSettings:request.settings error:error];
	if (parent == nil || settings == nil) {
		if (parent == nil) {
			[self failCode:NFKTrainingErrorUnwritableOutput reason:@"The request names no checkpoint directory."
				underlying:nil error:error];
		}
		return nil;
	}
	NSFileManager *files = NSFileManager.defaultManager;
	NSURL *temporary = [parent URLByAppendingPathComponent:[@".writing-" stringByAppendingString:NSUUID.UUID.UUIDString]
											   isDirectory:YES];
	NSError *underlying = nil;
	if (![files createDirectoryAtURL:temporary withIntermediateDirectories:YES attributes:nil error:&underlying]) {
		[self failCode:NFKTrainingErrorUnwritableOutput
				reason:[NSString stringWithFormat:@"A checkpoint cannot be written in %@.", parent.path]
			underlying:underlying error:error];
		return nil;
	}
	BOOL adapter = [recipe.outputKind isEqualToString:NFKTrainingOutputKindAdapter];
	NSString *outputName = adapter ? @"adapter.safetensors" : @"weights.safetensors";
	NSMutableDictionary<NSString *, id> *manifest = [@{
		@"format": @(NFKTrainingManifestFormat), @"recipe": recipe.identifier, @"model": recipe.modelIdentifier,
		@"completedSteps": @(completedSteps), @"settings": settings, @"itemCount": @(request.items.trainingItemCount),
		@"output": outputName, @"outputKind": recipe.outputKind,
	} mutableCopy];
	manifest[@"itemsIdentifier"] = request.itemsIdentifier;
	NSData *data = [NSJSONSerialization dataWithJSONObject:manifest
												   options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys
													 error:&underlying];
	NSURL *destination = data != nil
		&& contents(temporary, [temporary URLByAppendingPathComponent:outputName isDirectory:NO], &underlying)
		&& [data writeToURL:[temporary URLByAppendingPathComponent:NFKTrainingManifestName isDirectory:NO]
					options:NSDataWritingAtomic error:&underlying]
		? [self renameDirectory:temporary intoDirectory:parent completedSteps:completedSteps error:&underlying] : nil;
	if (destination == nil) {
		[files removeItemAtURL:temporary error:NULL];
		[self failCode:NFKTrainingErrorUnwritableOutput
				reason:[NSString stringWithFormat:@"The checkpoint of step %ld was not written. %@", (long)completedSteps,
						underlying.localizedDescription ?: @""]
			underlying:underlying error:error];
		return nil;
	}
	return [self checkpointWithDirectoryURL:destination error:error];
}

+ (nullable NSURL *)renameDirectory:(NSURL *)temporary intoDirectory:(NSURL *)parent completedSteps:(NSInteger)completedSteps
							  error:(NSError **)error
{
	NSFileManager *files = NSFileManager.defaultManager;
	NSString *name = [NSString stringWithFormat:@"step-%06ld", (long)completedSteps];
	for (NSUInteger attempt = 1; ; attempt++) {
		NSString *candidate = attempt == 1 ? name : [NSString stringWithFormat:@"%@-%lu", name, (unsigned long)attempt];
		NSURL *destination = [parent URLByAppendingPathComponent:candidate isDirectory:YES];
		if ([files fileExistsAtPath:destination.path]) {
			continue;
		}
		return [files moveItemAtURL:temporary toURL:destination error:error] ? destination : nil;
	}
}

@end
