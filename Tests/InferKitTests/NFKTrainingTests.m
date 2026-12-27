//
//  NFKTrainingTests.m
//  InferKitTests
//

#import <XCTest/XCTest.h>
#import <InferKit/InferKit.h>

/*! A source that is no NFKTrainingItemList, whose items only a run reads. */
@interface NFKTrainingUnreadSource : NSObject <NFKTrainingItemSource>
@end

@implementation NFKTrainingUnreadSource

- (NSUInteger)trainingItemCount
{
	return 3;
}

- (nullable NFKTrainingItem *)trainingItemAtIndex:(NSUInteger)index error:(NSError **)error
{
	[NSException raise:NSInternalInconsistencyException format:@"validation reads no item of a source"];
	return nil;
}

@end

@interface NFKTrainingTests : XCTestCase
@property (nonatomic, copy) NSURL *directory;
@end

@implementation NFKTrainingTests

- (void)setUp
{
	[super setUp];
	self.directory = [[NSURL fileURLWithPath:NSTemporaryDirectory() isDirectory:YES]
		URLByAppendingPathComponent:NSUUID.UUID.UUIDString isDirectory:YES];
	XCTAssertTrue([NSFileManager.defaultManager createDirectoryAtURL:self.directory withIntermediateDirectories:YES
														  attributes:nil error:NULL]);
}

- (void)tearDown
{
	[NSFileManager.defaultManager removeItemAtURL:self.directory error:NULL];
	[super tearDown];
}

#pragma mark Fixtures

- (NFKModelOption *)settingWithKey:(NSString *)key kind:(NSString *)kind defaultValue:(id)defaultValue minimum:(NSNumber *)minimum
{
	return [[NFKModelOption alloc] initWithKey:key kind:kind title:nil help:nil defaultValue:defaultValue minimum:minimum
									   maximum:nil step:nil choices:nil stage:nil group:nil extensions:nil];
}

- (NFKTrainingRecipe *)recipeExtending:(BOOL)extends problem:(nullable NSString *)problem
{
	NSArray *settings = @[
		[self settingWithKey:NFKTrainingSettingSteps kind:NFKModelOptionKindInteger defaultValue:@100 minimum:@1],
		[self settingWithKey:NFKTrainingSettingLearningRate kind:NFKModelOptionKindNumber defaultValue:@1e-4 minimum:@0],
	];
	return [[NFKTrainingRecipe alloc] initWithIdentifier:@"tiny/lora" modelIdentifier:@"tiny" displayName:@"Tiny" summary:nil
												   level:NFKTrainingLevelLoRA
											  inputPorts:@[ [NFKModelPort portWithKey:NFKInputPrompt required:YES] ]
											 outputPorts:@[ [NFKModelPort outputPortWithKey:NFKOutputImage required:YES] ]
												settings:settings outputKind:NFKTrainingOutputKindAdapter
											 adapterBase:nil canExtendSteps:extends problem:problem];
}

- (NFKTrainingItem *)item
{
	return [[NFKTrainingItem alloc] initWithInputs:@{ NFKInputPrompt: @"a cat" } outputs:@{ NFKOutputImage: self.directory }];
}

- (NFKTrainingRequest *)request
{
	NFKTrainingItemList *items = [[NFKTrainingItemList alloc] initWithItems:@[ self.item, self.item ]];
	NSURL *output = [self.directory URLByAppendingPathComponent:@"out.safetensors"];
	return [[NFKTrainingRequest alloc] initWithRecipeIdentifier:@"tiny/lora" modelURL:self.directory items:items outputURL:output];
}

- (NFKTrainingCheckpoint *)checkpointOf:(NFKTrainingRequest *)request recipe:(NFKTrainingRecipe *)recipe steps:(NSInteger)steps
{
	NSError *error = nil;
	NFKTrainingCheckpoint *checkpoint =
		[NFKTrainingCheckpoint writeCheckpointForRequest:request recipe:recipe completedSteps:steps
												contents:^BOOL(NSURL *directoryURL, NSURL *outputURL, NSError **failure) {
			return [[@"adapter" dataUsingEncoding:NSUTF8StringEncoding] writeToURL:outputURL options:0 error:failure];
		} error:&error];
	XCTAssertNotNil(checkpoint, @"%@", error);
	return checkpoint;
}

- (NSArray<NSString *> *)codesOf:(NSArray<NFKTrainingProblem *> *)problems
{
	return [problems valueForKey:@"code"];
}

- (NFKTrainingStepReport *)step:(NSInteger)index of:(NSInteger)count
{
	return [[NFKTrainingStepReport alloc] initWithIndex:index count:count loss:1 learningRate:@1e-4 gradientNorm:nil duration:0.5];
}

- (NFKTrainingResult *)resultAfterSteps:(NSInteger)steps
{
	return [[NFKTrainingResult alloc] initWithOutputURL:self.request.outputURL outputKind:NFKTrainingOutputKindAdapter
										modelIdentifier:@"tiny" completedSteps:steps stoppedEarly:NO finalCheckpoint:nil];
}

#pragma mark Items and settings

- (void)testAnItemKeepsAnInputAndAnOutputOfTheSameKeyApart
{
	XCTAssertEqualObjects(NFKInputImage, NFKOutputImage, @"the two keys are one string");
	NFKTrainingItem *item = [[NFKTrainingItem alloc] initWithInputs:@{ NFKInputImage: @"before" }
															outputs:@{ NFKOutputImage: @"after" }];
	XCTAssertEqualObjects(item.inputs[NFKInputImage], @"before");
	XCTAssertEqualObjects(item.outputs[NFKOutputImage], @"after");
}

- (void)testAListRefusesAnIndexPastItsEnd
{
	NFKTrainingItemList *list = [[NFKTrainingItemList alloc] initWithItems:@[ self.item ]];
	NSError *error = nil;
	XCTAssertNotNil([list trainingItemAtIndex:0 error:NULL]);
	XCTAssertNil([list trainingItemAtIndex:1 error:&error]);
	XCTAssertEqualObjects(error.domain, NFKTrainingErrorDomain);
	XCTAssertEqual(error.code, NFKTrainingErrorUnusableItem);
}

- (void)testSettingsTakeTheRecipesDefaults
{
	NSDictionary *settings = [[self recipeExtending:YES problem:nil] resolvedSettings:@{ NFKTrainingSettingSteps: @"20" } error:NULL];
	XCTAssertEqualObjects(settings[NFKTrainingSettingSteps], @20);
	XCTAssertEqualObjects(settings[NFKTrainingSettingLearningRate], @1e-4);
}

- (void)testAWrongSettingIsRefusedWithItsProblem
{
	NSError *error = nil;
	NSDictionary *wrong = @{ NFKTrainingSettingSteps: @0, @"momentum": @1 };
	XCTAssertNil([[self recipeExtending:YES problem:nil] resolvedSettings:wrong error:&error]);
	XCTAssertEqual(error.code, NFKTrainingErrorInvalidRequest);
	NSArray<NFKTrainingProblem *> *problems = error.userInfo[NFKTrainingProblemsKey];
	XCTAssertEqualObjects([NSSet setWithArray:[problems valueForKey:@"key"]],
						  ([NSSet setWithObjects:NFKTrainingSettingSteps, @"momentum", nil]));
}

#pragma mark Requests

- (void)testAWholeRequestHasNoProblem
{
	XCTAssertEqualObjects([[self recipeExtending:YES problem:nil] problemsWithRequest:self.request], @[]);
}

- (void)testEveryProblemOfARequestIsReported
{
	NFKTrainingRequest *request = self.request;
	request.modelURL = [self.directory URLByAppendingPathComponent:@"missing"];
	request.outputURL = [self.directory URLByAppendingPathComponent:@"out.bin"];
	request.checkpointInterval = 5;
	request.settings = @{ NFKTrainingSettingSteps: @"many" };
	NFKTrainingItem *uncaptioned = [[NFKTrainingItem alloc] initWithInputs:@{} outputs:@{ NFKOutputImage: self.directory }];
	request.items = [[NFKTrainingItemList alloc] initWithItems:@[ self.item, uncaptioned ]];
	NSArray<NFKTrainingProblem *> *problems = [[self recipeExtending:YES problem:@"Needs more memory."] problemsWithRequest:request];
	NSArray *expected = @[ NFKTrainingProblemRecipeUnavailable, NFKTrainingProblemInvalidSetting, NFKTrainingProblemMissingModel,
						   NFKTrainingProblemUnwritableOutput, NFKTrainingProblemInvalidCheckpoints, NFKTrainingProblemMissingValue ];
	XCTAssertEqualObjects([self codesOf:problems], expected);
	XCTAssertEqual(problems.lastObject.itemIndex, 1u);
	XCTAssertEqual(problems.firstObject.itemIndex, (NSUInteger)NSNotFound);
}

- (void)testARequestWithoutItemsIsAProblem
{
	NFKTrainingRequest *request = self.request;
	request.items = [[NFKTrainingItemList alloc] initWithItems:@[]];
	NSArray *problems = [[self recipeExtending:YES problem:nil] problemsWithRequest:request];
	XCTAssertEqualObjects([self codesOf:problems], @[ NFKTrainingProblemNoItems ]);
}

- (void)testValidationReadsNoItemOfASource
{
	NFKTrainingRequest *request = self.request;
	request.items = [[NFKTrainingUnreadSource alloc] init];
	XCTAssertEqualObjects([[self recipeExtending:YES problem:nil] problemsWithRequest:request], @[]);
}

- (void)testACopiedRequestKeepsEveryField
{
	NFKTrainingRequest *request = self.request;
	request.settings = @{ NFKTrainingSettingSteps: @7 };
	request.itemsIdentifier = @"set";
	request.checkpointDirectoryURL = self.directory;
	request.checkpointInterval = 2;
	request.checkpointsToKeep = 3;
	request.resumeCheckpointURL = self.directory;
	NFKTrainingRequest *copy = [request copy];
	request.settings = @{};
	XCTAssertEqualObjects(copy.settings, @{ NFKTrainingSettingSteps: @7 });
	for (NSString *key in @[ @"recipeIdentifier", @"modelURL", @"items", @"itemsIdentifier", @"outputURL",
							 @"checkpointDirectoryURL", @"checkpointInterval", @"checkpointsToKeep", @"resumeCheckpointURL" ]) {
		XCTAssertEqualObjects([copy valueForKey:key], [request valueForKey:key], @"%@", key);
	}
}

#pragma mark Checkpoints

- (void)testACheckpointReadsBackWhatWasWritten
{
	NFKTrainingRequest *request = self.request;
	request.checkpointDirectoryURL = [self.directory URLByAppendingPathComponent:@"checkpoints"];
	request.itemsIdentifier = @"set";
	NFKTrainingCheckpoint *written = [self checkpointOf:request recipe:[self recipeExtending:YES problem:nil] steps:40];
	NFKTrainingCheckpoint *read = [NFKTrainingCheckpoint checkpointWithDirectoryURL:written.directoryURL error:NULL];
	XCTAssertEqualObjects(read.directoryURL.lastPathComponent, @"step-000040");
	XCTAssertEqual(read.completedSteps, 40);
	XCTAssertEqual(read.itemCount, 2u);
	XCTAssertEqualObjects(read.itemsIdentifier, @"set");
	XCTAssertEqualObjects(read.settings, (@{ NFKTrainingSettingSteps: @100, NFKTrainingSettingLearningRate: @1e-4 }));
	NSDictionary *adapter = [read.loadOptions[NFKModelLoadOptionAdapters] firstObject];
	XCTAssertEqualObjects(adapter[NFKModelAdapterPath], read.outputURL.path);
	XCTAssertEqualObjects(adapter[NFKModelAdapterStrength], @1);
}

- (void)testCheckpointsListFewestStepsFirstAndNeverReplaceOneAnother
{
	NFKTrainingRequest *request = self.request;
	request.checkpointDirectoryURL = [self.directory URLByAppendingPathComponent:@"checkpoints"];
	NFKTrainingRecipe *recipe = [self recipeExtending:YES problem:nil];
	[self checkpointOf:request recipe:recipe steps:20];
	[self checkpointOf:request recipe:recipe steps:10];
	[self checkpointOf:request recipe:recipe steps:10];
	NSArray<NFKTrainingCheckpoint *> *found = [NFKTrainingCheckpoint checkpointsInDirectoryURL:request.checkpointDirectoryURL];
	NSArray *names = @[ @"step-000010", @"step-000010-2", @"step-000020" ];
	XCTAssertEqualObjects([found valueForKeyPath:@"directoryURL.lastPathComponent"], names);
	XCTAssertEqualObjects([NFKTrainingCheckpoint checkpointsInDirectoryURL:[self.directory URLByAppendingPathComponent:@"none"]], @[]);
}

- (void)testAFailedWriteLeavesNothingBehind
{
	NFKTrainingRequest *request = self.request;
	request.checkpointDirectoryURL = [self.directory URLByAppendingPathComponent:@"checkpoints"];
	NSError *error = nil;
	XCTAssertNil([NFKTrainingCheckpoint writeCheckpointForRequest:request recipe:[self recipeExtending:YES problem:nil]
												   completedSteps:3
														 contents:^BOOL(NSURL *directoryURL, NSURL *outputURL, NSError **failure) {
		[[NSData data] writeToURL:outputURL atomically:NO];
		*failure = [NSError errorWithDomain:NSCocoaErrorDomain code:NSFileWriteOutOfSpaceError userInfo:nil];
		return NO;
	} error:&error]);
	XCTAssertEqual(error.code, NFKTrainingErrorUnwritableOutput);
	NSError *underlying = error.userInfo[NSUnderlyingErrorKey];
	XCTAssertEqual(underlying.code, NSFileWriteOutOfSpaceError);
	NSArray *left = [NSFileManager.defaultManager contentsOfDirectoryAtPath:request.checkpointDirectoryURL.path error:NULL];
	XCTAssertEqualObjects(left, @[]);
}

- (void)testAnIncompleteCheckpointIsUnreadable
{
	NFKTrainingRequest *request = self.request;
	request.checkpointDirectoryURL = [self.directory URLByAppendingPathComponent:@"checkpoints"];
	NFKTrainingCheckpoint *checkpoint = [self checkpointOf:request recipe:[self recipeExtending:YES problem:nil] steps:10];
	[NSFileManager.defaultManager removeItemAtURL:checkpoint.outputURL error:NULL];
	NSError *error = nil;
	XCTAssertNil([NFKTrainingCheckpoint checkpointWithDirectoryURL:checkpoint.directoryURL error:&error]);
	XCTAssertEqual(error.code, NFKTrainingErrorUnreadableCheckpoint);
	request.resumeCheckpointURL = checkpoint.directoryURL;
	NSArray *problems = [[self recipeExtending:YES problem:nil] problemsWithRequest:request];
	XCTAssertEqualObjects([self codesOf:problems], @[ NFKTrainingProblemUnreadableCheckpoint ]);
}

- (void)testAnExtendingRecipeResumesWithMoreStepsAndNothingElseChanged
{
	NFKTrainingRequest *request = self.request;
	request.checkpointDirectoryURL = [self.directory URLByAppendingPathComponent:@"checkpoints"];
	NFKTrainingCheckpoint *checkpoint = [self checkpointOf:request recipe:[self recipeExtending:YES problem:nil] steps:100];
	request.resumeCheckpointURL = checkpoint.directoryURL;
	request.settings = @{ NFKTrainingSettingSteps: @150 };
	XCTAssertEqualObjects([[self recipeExtending:YES problem:nil] problemsWithRequest:request], @[]);
	NSArray<NFKTrainingProblem *> *fixed = [[self recipeExtending:NO problem:nil] problemsWithRequest:request];
	XCTAssertEqualObjects([fixed valueForKey:@"key"], @[ NFKTrainingSettingSteps ]);

	request.settings = @{ NFKTrainingSettingSteps: @100 };
	NSArray<NFKTrainingProblem *> *finished = [[self recipeExtending:YES problem:nil] problemsWithRequest:request];
	XCTAssertEqualObjects([finished valueForKey:@"key"], @[ NFKTrainingSettingSteps ], @"no step is left to run");
}

- (void)testAResumeListsEveryDifference
{
	NFKTrainingRequest *request = self.request;
	request.checkpointDirectoryURL = [self.directory URLByAppendingPathComponent:@"checkpoints"];
	request.itemsIdentifier = @"set";
	NFKTrainingCheckpoint *checkpoint = [self checkpointOf:request recipe:[self recipeExtending:YES problem:nil] steps:10];
	request.resumeCheckpointURL = checkpoint.directoryURL;
	request.settings = @{ NFKTrainingSettingLearningRate: @1e-3 };
	request.itemsIdentifier = @"other";
	NSArray<NFKTrainingProblem *> *problems = [[self recipeExtending:YES problem:nil] problemsWithRequest:request];
	XCTAssertEqualObjects([problems valueForKey:@"key"], (@[ NFKTrainingSettingLearningRate, @"itemsIdentifier" ]));
	request.items = [[NFKTrainingItemList alloc] initWithItems:@[ self.item ]];
	problems = [[self recipeExtending:YES problem:nil] problemsWithRequest:request];
	XCTAssertEqualObjects([problems valueForKey:@"key"], (@[ NFKTrainingSettingLearningRate, @"items" ]));
}

#pragma mark Jobs

- (void)testAHandlerSetLateReceivesEveryReportInOrder
{
	NFKTrainingJob *job = [[NFKTrainingJob alloc] init];
	XCTAssertLessThan(job.progress, 0);
	XCTAssertTrue([job beginPhase:NFKTrainingPhaseTraining totalCount:4]);
	[job reportStep:[self step:0 of:4]];
	[job reportStep:[self step:1 of:4]];
	XCTAssertEqual(job.phaseCompletedCount, 2);
	XCTAssertEqual(job.progress, 0.5);

	NSMutableArray<NSString *> *calls = [NSMutableArray array];
	XCTestExpectation *finished = [self expectationWithDescription:@"finished"];
	job.stepHandler = ^(NFKTrainingJob *running, NFKTrainingStepReport *report) {
		[calls addObject:[NSString stringWithFormat:@"%ld", (long)report.index]];
	};
	job.completionHandler = ^(NFKTrainingJob *ended) {
		[calls addObject:@"end"];
		[finished fulfill];
	};
	[job reportStep:[self step:2 of:4]];
	[job reportStep:[self step:3 of:4]];
	[job finishWithResult:[self resultAfterSteps:4]];
	[self waitForExpectations:@[ finished ] timeout:10];
	XCTAssertEqualObjects(calls, (@[ @"0", @"1", @"2", @"3", @"end" ]));
	XCTAssertEqual(job.status, NFKInferenceJobStatusSucceeded);
	XCTAssertEqual(job.stepReports.count, 4u);
}

- (void)testACompletionHandlerSetAfterTheEndRunsOnce
{
	NFKTrainingJob *job = [[NFKTrainingJob alloc] init];
	[job finishWithError:[NSError errorWithDomain:NFKTrainingErrorDomain code:NFKTrainingErrorDiverged userInfo:nil]];
	XCTestExpectation *finished = [self expectationWithDescription:@"finished"];
	job.completionHandler = ^(NFKTrainingJob *ended) {
		XCTAssertEqual(ended.error.code, NFKTrainingErrorDiverged);
		[finished fulfill];
	};
	[self waitForExpectations:@[ finished ] timeout:10];
}

- (void)testAWaitingJobIsCancelledAtOnceAndNeverRuns
{
	NFKTrainingJob *cancelled = [[NFKTrainingJob alloc] init];
	[cancelled cancel];
	XCTAssertEqual(cancelled.status, NFKInferenceJobStatusCancelled);
	XCTAssertFalse([cancelled beginPhase:NFKTrainingPhaseLoading totalCount:0]);
	NFKTrainingJob *stopped = [[NFKTrainingJob alloc] init];
	[stopped stopAndSave];
	XCTAssertEqual(stopped.status, NFKInferenceJobStatusCancelled);
}

- (void)testARunningJobKeepsItsStatusUntilTheEngineEndsIt
{
	NFKTrainingJob *job = [[NFKTrainingJob alloc] init];
	[job beginPhase:NFKTrainingPhaseTraining totalCount:4];
	[job cancel];
	XCTAssertEqual(job.status, NFKInferenceJobStatusRunning);
	XCTAssertTrue(job.isCancellationRequested);
	[job finishCancelled];
	XCTAssertEqual(job.status, NFKInferenceJobStatusCancelled);
	[job finishWithResult:[self resultAfterSteps:4]];
	XCTAssertNil(job.result, @"a terminal state is final");
}

- (void)testAnOutputOfWeightsNeedsNoLoadOption
{
	XCTAssertEqualObjects(NFKTrainingLoadOptions(self.directory, NFKTrainingOutputKindWeights), @{});
	XCTAssertEqualObjects([self resultAfterSteps:1].loadOptions.allKeys, @[ NFKModelLoadOptionAdapters ]);
}

- (void)testAnUnknownMemoryEstimateHoldsNoFigure
{
	XCTAssertNil(NFKTrainingMemoryEstimate.unknownEstimate.peakByteCount);
	NFKTrainingMemoryEstimate *measured = [[NFKTrainingMemoryEstimate alloc] initWithPeakByteCount:5
																							 basis:NFKTrainingMemoryBasisMeasured];
	XCTAssertEqualObjects(measured.peakByteCount, @5);
}

@end
