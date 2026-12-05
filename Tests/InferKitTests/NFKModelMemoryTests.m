//
//  NFKModelMemoryTests.m
//  InferKitTests
//

#import <XCTest/XCTest.h>
#import <InferKit/InferKit.h>

static const NSInteger NFKTestGiB = (NSInteger)1 << 30;

// The constraints a build's refusal asks for, which rank against the requested options.
@interface NFKModelDescriptor (NFKModelMemoryTestsPreferred)
- (NFKModelMemoryConstraints *)constraintsForOptions:(nullable NSDictionary<NSString *, id> *)options
										memoryBudget:(NFKModelMemoryBudget *)budget
											 profile:(nullable NFKHardwareProfile *)profile
											 catalog:(NFKModelCatalog *)catalog
										   preferred:(nullable NSDictionary<NSString *, id> *)preferred;
@end

@interface NFKModelMemoryTests : XCTestCase
@end

@implementation NFKModelMemoryTests

#pragma mark Fixtures

- (NFKModelOptionChoice *)choice:(id)value title:(NSString *)title
{
	return [NFKModelOptionChoice choiceWithValue:value title:title];
}

- (NFKModelOption *)loadOptionWithKey:(NSString *)key
								 kind:(NSString *)kind
								title:(NSString *)title
						 defaultValue:(id)defaultValue
							  choices:(nullable NSArray<NFKModelOptionChoice *> *)choices
							  minimum:(nullable NSNumber *)minimum
							  maximum:(nullable NSNumber *)maximum
								 step:(nullable NSNumber *)step
{
	return [[NFKModelOption alloc] initWithKey:key kind:kind title:title help:nil defaultValue:defaultValue minimum:minimum
									   maximum:maximum step:step choices:choices stage:NFKModelOptionStageLoad group:nil
									extensions:nil];
}

// A one-stage decoder: 1e9 parameters stored at bfloat16, 9e8 of them quantizable, a growing cache of
// 100,000 bytes per position at 16 bits, and 1,000,000 bytes of bounded cache.
- (NFKModelDescriptor *)decoderWithOverhead:(NSInteger)overhead
{
	NFKModelStageFacts *stage = [[NFKModelStageFacts alloc] initWithIdentifier:@"decoder" title:@"Decoder"
														  byteCountByPrecision:@{ NFKModelPrecisionCheckpoint: @2000000000,
																				  NFKModelPrecisionFloat32: @4000000000 }
													   quantizableElementCount:900000000 pageableByteCountByPrecision:nil
																	layerCount:0 largestLayerByteCountByPrecision:nil layerByteCountByPrecision:nil
															  widenedPrecision:nil extensions:nil];
	NFKModelMemoryFacts *facts = [[NFKModelMemoryFacts alloc] initWithStages:@[ stage ] keyValueByteCountPerToken:@100000
													boundedKeyValueByteCount:@1000000 maximumContextLength:@32768
															  vocabularySize:@151936 loadOverheadByteCount:overhead
																	   basis:nil extensions:nil];
	NFKModelVariant *variant = [[NFKModelVariant alloc] initWithIdentifier:@"1b" displayName:@"1B" isDefault:YES
															  registryName:nil source:nil downloadByteCount:nil
														 residentByteCount:nil peakByteCount:nil
															parameterCount:@1000000000 precision:NFKModelPrecisionBFloat16
													minimumMemoryByteCount:nil license:nil memoryFacts:facts
																extensions:nil];
	NSArray<NFKModelOptionChoice *> *bits = @[ [self choice:@0 title:@"None"], [self choice:@8 title:@"8-bit"],
											   [self choice:@4 title:@"4-bit"] ];
	NSArray<NFKModelOption *> *options = @[
		[self loadOptionWithKey:NFKModelLoadOptionPrecision kind:NFKModelOptionKindChoice title:@"Precision"
				   defaultValue:NFKModelPrecisionCheckpoint
						choices:@[ [self choice:NFKModelPrecisionCheckpoint title:@"Checkpoint"],
								   [self choice:NFKModelPrecisionFloat32 title:@"Float32"] ]
						minimum:nil maximum:nil step:nil],
		[self loadOptionWithKey:NFKModelLoadOptionQuantizationBits kind:NFKModelOptionKindChoice title:@"Quantization"
				   defaultValue:@0 choices:bits minimum:nil maximum:nil step:nil],
		[self loadOptionWithKey:NFKModelLoadOptionContextLength kind:NFKModelOptionKindInteger title:@"Context length"
				   defaultValue:@8192 choices:nil minimum:@512 maximum:@32768 step:@512],
		[self loadOptionWithKey:NFKModelLoadOptionCacheBits kind:NFKModelOptionKindChoice title:@"Cache quantization"
				   defaultValue:@0 choices:bits minimum:nil maximum:nil step:nil],
	];
	NFKModelMemoryModel *model = [[NFKModelMemoryModel alloc] initWithPrecisionOptionKey:NFKModelLoadOptionPrecision
															   quantizationBitsOptionKey:NFKModelLoadOptionQuantizationBits
														  quantizationGroupSizeOptionKey:nil
																  contextLengthOptionKey:NFKModelLoadOptionContextLength
																	  cacheBitsOptionKey:NFKModelLoadOptionCacheBits
																 cacheGroupSizeOptionKey:nil draftOptionKey:nil
																	  draftBitsOptionKey:nil residencyOptionKey:nil
																			  adaptersOptionKey:nil cacheStage:nil draftStage:nil adapterStage:nil
																		 stagePrecisions:nil extensions:nil];
	return [[NFKModelDescriptor alloc] initWithIdentifier:@"test.decoder" displayName:@"Test Decoder" family:@"test"
												  summary:nil engine:NFKModelEnginePlugin registryName:nil
										providerClassName:nil tasks:@[ NFKModelTaskTextGeneration ] inputModalities:nil
										 outputModalities:nil inputs:nil outputs:nil options:options variants:@[ variant ]
												  license:nil requirements:nil residencies:nil memoryModel:model presets:nil
												  standIn:NO introducedVersion:nil extensions:nil];
}

// One stage of 41 GiB whose routed experts are 32 GiB, with a residency option.
- (NFKModelDescriptor *)mixtureOfExperts
{
	return [self mixtureOfExpertsWithOverhead:0];
}

- (NFKModelDescriptor *)mixtureOfExpertsWithOverhead:(NSInteger)overhead
{
	NSInteger stored = 41 * NFKTestGiB;
	NFKModelStageFacts *stage = [[NFKModelStageFacts alloc] initWithIdentifier:@"decoder" title:nil
														  byteCountByPrecision:@{ NFKModelPrecisionCheckpoint: @(stored) }
													   quantizableElementCount:0
												  pageableByteCountByPrecision:@{ NFKModelPrecisionCheckpoint: @(32 * NFKTestGiB) }
																	layerCount:0 largestLayerByteCountByPrecision:nil layerByteCountByPrecision:nil
															  widenedPrecision:nil extensions:nil];
	NFKModelMemoryFacts *facts = [[NFKModelMemoryFacts alloc] initWithStages:@[ stage ] keyValueByteCountPerToken:nil
													boundedKeyValueByteCount:nil maximumContextLength:nil vocabularySize:nil
													   loadOverheadByteCount:overhead basis:nil extensions:nil];
	NFKModelVariant *variant = [[NFKModelVariant alloc] initWithIdentifier:@"base" displayName:nil isDefault:YES
															  registryName:nil source:nil downloadByteCount:nil
														 residentByteCount:nil peakByteCount:nil parameterCount:nil
																 precision:NFKModelPrecisionBFloat16 minimumMemoryByteCount:nil
																   license:nil memoryFacts:facts extensions:nil];
	NFKModelOption *residency = [self loadOptionWithKey:NFKModelLoadOptionResidency kind:NFKModelOptionKindChoice
												  title:@"Residency" defaultValue:NFKModelResidencyAutomatic
												choices:@[ [self choice:NFKModelResidencyAutomatic title:@"Automatic"],
														   [self choice:NFKModelResidencyResident title:@"Resident"],
														   [self choice:NFKModelResidencyStaged title:@"Staged"],
														   [self choice:NFKModelResidencyPaged title:@"Paged"] ]
												minimum:nil maximum:nil step:nil];
	NFKModelMemoryModel *model = [[NFKModelMemoryModel alloc] initWithPrecisionOptionKey:nil quantizationBitsOptionKey:nil
														  quantizationGroupSizeOptionKey:nil contextLengthOptionKey:nil
																	  cacheBitsOptionKey:nil cacheGroupSizeOptionKey:nil
																		  draftOptionKey:nil draftBitsOptionKey:nil
																	  residencyOptionKey:NFKModelLoadOptionResidency
																			  adaptersOptionKey:nil cacheStage:nil draftStage:nil adapterStage:nil
																		 stagePrecisions:nil extensions:nil];
	return [[NFKModelDescriptor alloc] initWithIdentifier:@"test.moe" displayName:nil family:@"test" summary:nil
												   engine:NFKModelEnginePlugin registryName:nil providerClassName:nil
													tasks:nil inputModalities:nil outputModalities:nil inputs:nil outputs:nil
												  options:@[ residency ] variants:@[ variant ] license:nil requirements:nil
											  residencies:nil memoryModel:model presets:nil standIn:NO
										introducedVersion:nil extensions:nil];
}

// One stage of 20 GiB with ten repeated layers, the largest 2 GiB, and a residency option that streams.
// Where the stage states its layers' total, 16 GiB, the other 4 GiB lie outside the layers.
- (NFKModelDescriptor *)layeredStackStatingItsLayerTotal:(BOOL)statesTotal
{
	return [self layeredStackStatingItsLayerTotal:statesTotal overhead:0];
}

- (NFKModelDescriptor *)layeredStackStatingItsLayerTotal:(BOOL)statesTotal overhead:(NSInteger)overhead
{
	NFKModelStageFacts *stage = [[NFKModelStageFacts alloc]
			initWithIdentifier:@"decoder" title:nil
		  byteCountByPrecision:@{ NFKModelPrecisionCheckpoint: @(20 * NFKTestGiB) }
	   quantizableElementCount:0 pageableByteCountByPrecision:nil layerCount:10
	largestLayerByteCountByPrecision:@{ NFKModelPrecisionCheckpoint: @(2 * NFKTestGiB) }
	   layerByteCountByPrecision:statesTotal ? @{ NFKModelPrecisionCheckpoint: @(16 * NFKTestGiB) } : nil
			  widenedPrecision:nil extensions:nil];
	NFKModelMemoryFacts *facts = [[NFKModelMemoryFacts alloc] initWithStages:@[ stage ] keyValueByteCountPerToken:nil
													boundedKeyValueByteCount:nil maximumContextLength:nil vocabularySize:nil
													   loadOverheadByteCount:overhead basis:nil extensions:nil];
	NFKModelVariant *variant = [[NFKModelVariant alloc] initWithIdentifier:@"base" displayName:nil isDefault:YES
															  registryName:nil source:nil downloadByteCount:nil
														 residentByteCount:nil peakByteCount:nil parameterCount:nil
																 precision:NFKModelPrecisionBFloat16 minimumMemoryByteCount:nil
																   license:nil memoryFacts:facts extensions:nil];
	NFKModelOption *residency = [self loadOptionWithKey:NFKModelLoadOptionResidency kind:NFKModelOptionKindChoice
												  title:@"Residency" defaultValue:NFKModelResidencyAutomatic
												choices:@[ [self choice:NFKModelResidencyAutomatic title:@"Automatic"],
														   [self choice:NFKModelResidencyResident title:@"Resident"],
														   [self choice:NFKModelResidencyStreamed title:@"Streamed"] ]
												minimum:nil maximum:nil step:nil];
	NFKModelMemoryModel *model = [[NFKModelMemoryModel alloc] initWithPrecisionOptionKey:nil quantizationBitsOptionKey:nil
														  quantizationGroupSizeOptionKey:nil contextLengthOptionKey:nil
																	  cacheBitsOptionKey:nil cacheGroupSizeOptionKey:nil
																		  draftOptionKey:nil draftBitsOptionKey:nil
																	  residencyOptionKey:NFKModelLoadOptionResidency
																			  adaptersOptionKey:nil cacheStage:nil draftStage:nil adapterStage:nil
																		 stagePrecisions:nil extensions:nil];
	return [[NFKModelDescriptor alloc] initWithIdentifier:@"test.hybrid" displayName:nil family:@"test" summary:nil
												   engine:NFKModelEnginePlugin registryName:nil providerClassName:nil
													tasks:nil inputModalities:nil outputModalities:nil inputs:nil outputs:nil
												  options:@[ residency ] variants:@[ variant ] license:nil requirements:nil
											  residencies:nil memoryModel:model presets:nil standIn:NO
										introducedVersion:nil extensions:nil];
}

- (NFKModelMemoryEstimate *)estimateOf:(NFKModelDescriptor *)descriptor options:(NSDictionary *)options
{
	NSError *error = nil;
	NFKModelMemoryEstimate *estimate = [descriptor estimatedMemoryForOptions:options error:&error];
	XCTAssertNotNil(estimate, @"%@", error);
	return estimate;
}

#pragma mark Budget

- (void)testTheBudgetIsEightyFivePercentOfTheWorkingSetBesideAFourGiBReserve
{
	XCTAssertEqual(NFKModelMemoryBudget.workingSetFraction, 0.85);
	XCTAssertEqual(NFKModelMemoryBudget.maximumReserveByteCount, 4 * NFKTestGiB);
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:32 * NFKTestGiB];
	XCTAssertEqual(budget.byteCount, 29205777612);
	XCTAssertEqual(budget.reserveByteCount, 4 * NFKTestGiB);
	XCTAssertTrue(budget.isKnown);
	XCTAssertTrue([budget holdsByteCount:29205777612 - 4 * NFKTestGiB]);
	XCTAssertFalse([budget holdsByteCount:29205777612 - 4 * NFKTestGiB + 1]);
	XCTAssertEqualObjects([NFKModelMemoryBudget formattedByteCount:budget.byteCount], @"27.2 GiB");
}

- (void)testAnUnknownBudgetAdmitsEveryStageAndHoldsNone
{
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:0];
	XCTAssertFalse(budget.isKnown);
	XCTAssertEqual(budget.byteCount, 0);
	XCTAssertEqual(budget.reserveByteCount, 0);
	XCTAssertTrue([budget admitsByteCount:1000 * NFKTestGiB]);
	XCTAssertFalse([budget holdsByteCount:1]);
}

- (void)testTheReserveIsHalfOfABudgetBelowEightGiBAndFourGiBFromIt
{
	NSArray<NSArray<NSNumber *> *> *rows = @[
		// The budget's bytes, and the reserve it keeps.
		@[ @(2 * NFKTestGiB), @(1 * NFKTestGiB) ],
		@[ @(4 * NFKTestGiB), @(2 * NFKTestGiB) ],
		@[ @(6 * NFKTestGiB), @(3 * NFKTestGiB) ],
		@[ @(8 * NFKTestGiB), @(4 * NFKTestGiB) ],
		@[ @(8 * NFKTestGiB - 1), @(4 * NFKTestGiB) ],
		@[ @(64 * NFKTestGiB), @(4 * NFKTestGiB) ],
		@[ @3, @2 ],
		@[ @1, @1 ],
		@[ @0, @0 ],
		@[ @(-1), @0 ],
	];
	for (NSArray<NSNumber *> *row in rows) {
		NSInteger budget = row[0].integerValue, reserve = row[1].integerValue;
		XCTAssertEqual([NFKModelMemoryBudget reserveByteCountForBudgetByteCount:budget], reserve, @"%@", row);
		if (budget <= 0) {
			continue;
		}
		NSArray *fitting = @[ [NFKModelStageFootprint footprintWithByteCount:budget - reserve] ];
		NSArray *over = @[ [NFKModelStageFootprint footprintWithByteCount:budget - reserve + 1] ];
		NFKModelResidencyPlan *held = [NFKModelResidencyPlan planForStages:fitting residency:NFKModelResidencyAutomatic
																	budget:budget error:NULL];
		NFKModelResidencyPlan *staged = [NFKModelResidencyPlan planForStages:over residency:NFKModelResidencyAutomatic
																	  budget:budget error:NULL];
		XCTAssertEqualObjects(held.residency, NFKModelResidencyResident, @"%@", row);
		XCTAssertEqualObjects(staged.residency, NFKModelResidencyStaged, @"%@", row);
	}
}

- (void)testABudgetKeepsTheReserveOfItsByteCount
{
	NFKModelMemoryBudget *small = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:6 * NFKTestGiB];
	XCTAssertEqual(small.byteCount, 5476083302);
	XCTAssertEqual(small.reserveByteCount, 2738041651, @"half the budget");
	XCTAssertTrue([small holdsByteCount:2738041651]);
	XCTAssertFalse([small holdsByteCount:2738041652]);
	XCTAssertFalse([small admitsByteCount:2738041652]);
	XCTAssertEqualObjects(small.dictionaryRepresentation[@"reserveBytes"], @2738041651);

	NFKModelMemoryBudget *tiny = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:2];
	XCTAssertEqual(tiny.byteCount, 1);
	XCTAssertTrue([tiny holdsByteCount:0], @"a model that needs nothing fits every budget a machine reports");
	XCTAssertFalse([tiny holdsByteCount:1]);
}

- (void)testTheLeastWorkingSetAddsTheReserveAndDividesByTheFraction
{
	XCTAssertEqual([NFKModelMemoryBudget leastWorkingSetHoldingByteCount:0], 2, @"the least working set with a budget");
	XCTAssertEqual([NFKModelMemoryBudget leastWorkingSetHoldingByteCount:2 * NFKTestGiB], 5052902702,
				   @"twice the bytes, divided by the fraction");
	XCTAssertEqual([NFKModelMemoryBudget leastWorkingSetHoldingByteCount:4 * NFKTestGiB], 10105805403);
	XCTAssertEqual([NFKModelMemoryBudget leastWorkingSetHoldingByteCount:10 * NFKTestGiB], 17685159455,
				   @"the bytes and 4 GiB, divided by the fraction");
	XCTAssertEqual([NFKModelMemoryBudget leastBudgetByteCountHoldingByteCount:0], 1);
	XCTAssertEqual([NFKModelMemoryBudget leastBudgetByteCountHoldingByteCount:-5], 1);
	XCTAssertEqual([NFKModelMemoryBudget leastBudgetByteCountHoldingByteCount:3 * NFKTestGiB], 6 * NFKTestGiB);
	XCTAssertEqual([NFKModelMemoryBudget leastBudgetByteCountHoldingByteCount:10 * NFKTestGiB], 14 * NFKTestGiB);
}

- (void)testTheLeastWorkingSetIsTheLeastWhoseBudgetHoldsTheBytes
{
	NSArray<NSNumber *> *byteCounts = @[ @0, @1, @2000, @((NSInteger)1 << 20), @(NFKTestGiB), @(3 * NFKTestGiB + 1),
										 @(4 * NFKTestGiB - 1), @(4 * NFKTestGiB), @(4 * NFKTestGiB + 1),
										 @(17 * NFKTestGiB), @(27 * NFKTestGiB + 123457), @(512 * NFKTestGiB) ];
	for (NSNumber *count in byteCounts) {
		NSInteger bytes = count.integerValue;
		NSInteger workingSet = [NFKModelMemoryBudget leastWorkingSetHoldingByteCount:bytes];
		XCTAssertTrue([[NFKModelMemoryBudget budgetWithWorkingSetByteCount:workingSet] holdsByteCount:bytes], @"%@", count);
		XCTAssertFalse([[NFKModelMemoryBudget budgetWithWorkingSetByteCount:workingSet - 1] holdsByteCount:bytes], @"%@", count);
		NSInteger budget = [NFKModelMemoryBudget leastBudgetByteCountHoldingByteCount:bytes];
		XCTAssertLessThanOrEqual(bytes + [NFKModelMemoryBudget reserveByteCountForBudgetByteCount:budget], budget, @"%@", count);
		// A budget of 0 is a machine that reports no working set, which holds nothing.
		if (budget - 1 > 0) {
			XCTAssertGreaterThan(bytes + [NFKModelMemoryBudget reserveByteCountForBudgetByteCount:budget - 1], budget - 1,
								 @"%@", count);
		} else {
			XCTAssertEqual(budget, 1, @"the least budget that holds nothing is the least that is known: %@", count);
		}
	}
}

- (void)testABudgetRoundTripsThroughItsDictionary
{
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:32 * NFKTestGiB];
	NSDictionary *dictionary = budget.dictionaryRepresentation;
	XCTAssertEqualObjects(dictionary[@"budgetBytes"], @29205777612);
	XCTAssertEqualObjects(dictionary[@"reserveBytes"], @(4 * NFKTestGiB));
	XCTAssertEqualObjects([NFKModelMemoryBudget budgetWithDictionary:dictionary error:NULL], budget);
	NSError *error = nil;
	XCTAssertNil([NFKModelMemoryBudget budgetWithDictionary:@{} error:&error]);
	XCTAssertEqualObjects(error.localizedDescription, @"budget.workingSetBytes is missing");
}

#pragma mark Estimate arithmetic

- (void)testTheEstimateFollowsTheArithmeticOfEachOption
{
	NFKModelDescriptor *decoder = [self decoderWithOverhead:0];
	// Each row: the options, the weights, and the key-value cache.
	NSArray<NSArray *> *rows = @[
		// 2e9 weights; (100,000 × 8192 + 1,000,000) bytes of cache at 16 bits.
		@[ @{}, @2000000000, @820200000 ],
		// float32 doubles the weights and the cache's elements.
		@[ @{ NFKModelLoadOptionPrecision: NFKModelPrecisionFloat32 }, @4000000000, @1640400000 ],
		// 4-bit: 2e9 − 9e8 × 2 + 9e8 × (4/8 + 4/64).
		@[ @{ NFKModelLoadOptionQuantizationBits: @4 }, @706250000, @820200000 ],
		// 8-bit: 2e9 − 9e8 × 2 + 9e8 × (8/8 + 4/64).
		@[ @{ NFKModelLoadOptionQuantizationBits: @8 }, @1156250000, @820200000 ],
		// An 8-bit cache: 820,200,000 / 2 × (8/8 + 4/64).
		@[ @{ NFKModelLoadOptionCacheBits: @8 }, @2000000000, @435731250 ],
		// A 4-bit cache: 820,200,000 / 2 × (4/8 + 4/64).
		@[ @{ NFKModelLoadOptionCacheBits: @4 }, @2000000000, @230681250 ],
		// 16384 positions.
		@[ @{ NFKModelLoadOptionContextLength: @16384 }, @2000000000, @1639400000 ],
		// A string converts the way a request body carries it.
		@[ @{ NFKModelLoadOptionContextLength: @"16384" }, @2000000000, @1639400000 ],
	];
	for (NSArray *row in rows) {
		NFKModelMemoryEstimate *estimate = [self estimateOf:decoder options:row[0]];
		NSInteger weights = [row[1] integerValue], cache = [row[2] integerValue];
		XCTAssertEqualObjects(estimate.components[NFKModelMemoryComponentWeights], row[1], @"%@", row[0]);
		XCTAssertEqualObjects(estimate.components[NFKModelMemoryComponentKeyValueCache], row[2], @"%@", row[0]);
		XCTAssertEqual(estimate.residentByteCount, weights + cache, @"%@", row[0]);
		XCTAssertEqual(estimate.peakByteCount, weights + cache, @"%@", row[0]);
		XCTAssertTrue(estimate.fits, @"an estimate without a budget fits");
		XCTAssertEqualObjects(estimate.basis, NFKModelMemoryBasisMeasured);
	}
}

- (void)testThePeakAddsTheLoadOverhead
{
	NFKModelMemoryEstimate *estimate = [self estimateOf:[self decoderWithOverhead:100000000] options:@{}];
	XCTAssertEqual(estimate.residentByteCount, 2820200000);
	XCTAssertEqual(estimate.peakByteCount, 2920200000);
	XCTAssertEqualObjects(estimate.components[NFKModelMemoryComponentLoadOverhead], @100000000);
	XCTAssertEqual(estimate.minimumWorkingSetByteCount, [NFKModelMemoryBudget leastWorkingSetHoldingByteCount:2920200000]);
}

- (void)testAnEstimateWithoutABudgetIsStagedAndOneWithABudgetIsResident
{
	NFKModelDescriptor *decoder = [self decoderWithOverhead:0];
	XCTAssertEqualObjects([self estimateOf:decoder options:@{}].residency, NFKModelResidencyStaged);
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:64 * NFKTestGiB];
	NFKModelMemoryEstimate *estimate = [decoder estimatedMemoryForOptions:@{} memoryBudget:budget error:NULL];
	XCTAssertEqualObjects(estimate.requestedResidency, NFKModelResidencyAutomatic);
	XCTAssertEqualObjects(estimate.residency, NFKModelResidencyResident);
	XCTAssertEqualObjects(estimate.stageByteCounts, (@{ @"decoder": @2820200000 }));
}

- (void)testAnEstimateThatDoesNotFitSaysWhy
{
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:4 * NFKTestGiB];
	NFKModelMemoryEstimate *estimate = [[self decoderWithOverhead:0] estimatedMemoryForOptions:@{} memoryBudget:budget
																						 error:NULL];
	XCTAssertFalse(estimate.fits);
	XCTAssertEqualObjects(estimate.reason, @"The model needs 2.6 GiB plus a 1.7 GiB reserve, against a 3.4 GiB budget.",
						  @"a budget below 8 GiB keeps half of itself");
}

- (void)testAnEstimateRefusesOptionsThatDoNotResolve
{
	NSError *error = nil;
	XCTAssertNil([[self decoderWithOverhead:0] estimatedMemoryForOptions:@{ NFKModelLoadOptionContextLength: @100 }
																   error:&error]);
	XCTAssertEqual(error.code, NFKModelCatalogErrorInvalidOptions);
}

// A float32 release whose stage states its bytes at float32 and at bfloat16, the bfloat16 figure above half
// the float32 one because an integer tensor keeps its width.
- (void)testAPrecisionTheFactsDoNotListReadsAListedOneOfTheSameElementSize
{
	NSDictionary *bytes = @{ NFKModelPrecisionCheckpoint: @4000000000, NFKModelPrecisionFloat32: @4000000000,
							 NFKModelPrecisionBFloat16: @2100000000 };
	NFKModelStageFacts *stage = [[NFKModelStageFacts alloc] initWithIdentifier:@"model" title:nil byteCountByPrecision:bytes
													   quantizableElementCount:0 pageableByteCountByPrecision:nil
																	layerCount:0 largestLayerByteCountByPrecision:nil layerByteCountByPrecision:nil
															  widenedPrecision:nil extensions:nil];
	NFKModelMemoryFacts *facts = [[NFKModelMemoryFacts alloc] initWithStages:@[ stage ] keyValueByteCountPerToken:nil
													boundedKeyValueByteCount:nil maximumContextLength:nil vocabularySize:nil
													   loadOverheadByteCount:0 basis:nil extensions:nil];
	NFKModelVariant *variant = [[NFKModelVariant alloc] initWithIdentifier:@"v" displayName:nil isDefault:YES
															  registryName:nil source:nil downloadByteCount:nil
														 residentByteCount:nil peakByteCount:nil parameterCount:nil
																 precision:NFKModelPrecisionFloat32 minimumMemoryByteCount:nil
																   license:nil memoryFacts:facts extensions:nil];
	NSArray<NFKModelOptionChoice *> *precisions = @[ [self choice:NFKModelPrecisionCheckpoint title:@"As published"],
													 [self choice:NFKModelPrecisionFloat16 title:@"Float16"] ];
	NFKModelOption *precision = [self loadOptionWithKey:NFKModelLoadOptionPrecision kind:NFKModelOptionKindChoice
												  title:@"Precision" defaultValue:NFKModelPrecisionCheckpoint
												choices:precisions minimum:nil maximum:nil step:nil];
	NFKModelMemoryModel *model = [[NFKModelMemoryModel alloc] initWithPrecisionOptionKey:NFKModelLoadOptionPrecision
															   quantizationBitsOptionKey:nil quantizationGroupSizeOptionKey:nil
																  contextLengthOptionKey:nil cacheBitsOptionKey:nil
																 cacheGroupSizeOptionKey:nil draftOptionKey:nil
																	  draftBitsOptionKey:nil residencyOptionKey:nil
																			  adaptersOptionKey:nil cacheStage:nil draftStage:nil adapterStage:nil
																		 stagePrecisions:nil extensions:nil];
	NFKModelDescriptor *descriptor = [[NFKModelDescriptor alloc] initWithIdentifier:@"test.image" displayName:nil
																			 family:@"test" summary:nil
																			 engine:NFKModelEnginePlugin registryName:nil
																  providerClassName:nil tasks:nil inputModalities:nil
																   outputModalities:nil inputs:nil outputs:nil
																			options:@[ precision ] variants:@[ variant ]
																			license:nil requirements:nil residencies:nil
																		memoryModel:model presets:nil standIn:NO
																  introducedVersion:nil extensions:nil];
	NSDictionary *half = @{ NFKModelLoadOptionPrecision: NFKModelPrecisionFloat16 };
	XCTAssertEqualObjects([self estimateOf:descriptor options:half].components[NFKModelMemoryComponentWeights], @2100000000);
	XCTAssertEqualObjects([self estimateOf:descriptor options:@{}].components[NFKModelMemoryComponentWeights], @4000000000);
}

- (void)testAVariantWithoutFactsEstimatesItsDeclaredBytes
{
	NFKModelVariant *variant = [[NFKModelVariant alloc] initWithIdentifier:@"v" displayName:nil isDefault:YES
															  registryName:nil source:nil downloadByteCount:nil
														 residentByteCount:@1000 peakByteCount:@1500 parameterCount:nil
																 precision:nil minimumMemoryByteCount:nil extensions:nil];
	NFKModelDescriptor *declared = [[NFKModelDescriptor alloc] initWithIdentifier:@"d" displayName:nil family:@"f"
																		  summary:nil engine:NFKModelEnginePlugin
																	 registryName:nil providerClassName:nil tasks:nil
																  inputModalities:nil outputModalities:nil inputs:nil
																		  outputs:nil options:nil variants:@[ variant ]
																		  license:nil requirements:nil residencies:nil
																		  standIn:NO introducedVersion:nil extensions:nil];
	NFKModelMemoryEstimate *estimate = [self estimateOf:declared options:@{}];
	XCTAssertEqual(estimate.residentByteCount, 1000);
	XCTAssertEqual(estimate.peakByteCount, 1500);
	XCTAssertEqualObjects(estimate.basis, NFKModelMemoryBasisDeclared);
}

- (void)testADraftModelAddsItsDraftStageAndItsOwnCacheToTheCacheStage
{
	NFKModelStageFacts *draftStage = [NFKModelStageFacts stageWithIdentifier:@"decoder"
														byteCountByPrecision:@{ NFKModelPrecisionCheckpoint: @200000000 }];
	NFKModelMemoryFacts *draftFacts = [[NFKModelMemoryFacts alloc] initWithStages:@[ draftStage ] keyValueByteCountPerToken:@10000
														 boundedKeyValueByteCount:nil maximumContextLength:nil
																   vocabularySize:@151936 loadOverheadByteCount:0 basis:nil
																	   extensions:nil];
	NFKModelVariant *draftVariant = [[NFKModelVariant alloc] initWithIdentifier:@"small" displayName:nil isDefault:YES
																   registryName:nil source:nil downloadByteCount:nil
															  residentByteCount:nil peakByteCount:nil
																 parameterCount:@100000000 precision:NFKModelPrecisionBFloat16
														 minimumMemoryByteCount:nil license:nil memoryFacts:draftFacts
																	 extensions:nil];
	NFKModelDescriptor *draft = [[NFKModelDescriptor alloc] initWithIdentifier:@"test.draft" displayName:nil family:@"test"
																	   summary:nil engine:NFKModelEnginePlugin registryName:nil
															 providerClassName:nil tasks:nil inputModalities:nil
															  outputModalities:nil inputs:nil outputs:nil options:nil
																	  variants:@[ draftVariant ] license:nil requirements:nil
																   residencies:nil standIn:NO introducedVersion:nil
																	extensions:nil];
	NFKModelDescriptor *decoder = [self decoderWithDraftOption];
	[NFKModelCatalog.sharedCatalog addDescriptor:draft];
	[self addTeardownBlock:^{
		[NFKModelCatalog.sharedCatalog removeDescriptorWithIdentifier:@"test.draft"];
	}];

	XCTAssertEqualObjects([[decoder draftDescriptorsForVariant:nil inCatalog:NFKModelCatalog.sharedCatalog]
						   valueForKey:@"identifier"], (@[ @"test.draft" ]));
	// The draft's weights, and its own cache at the run's 8192 positions: 10,000 × 8192 bytes at 16 bits.
	NFKModelMemoryEstimate *estimate = [self estimateOf:decoder options:@{ NFKModelLoadOptionDraftModel: @"test.draft" }];
	XCTAssertEqualObjects(estimate.components[NFKModelMemoryComponentDraft], @281920000);
	XCTAssertEqual(estimate.residentByteCount, (NSInteger)2000000000 + 820200000 + 281920000);

	// An 8-bit cache quantizes the draft's cache too: 81,920,000 / 2 × (8/8 + 4/64).
	NFKModelMemoryEstimate *quantized = [self estimateOf:decoder options:@{ NFKModelLoadOptionDraftModel: @"test.draft",
																			NFKModelLoadOptionCacheBits: @8 }];
	XCTAssertEqualObjects(quantized.components[NFKModelMemoryComponentDraft], @243520000);
	XCTAssertEqualObjects(quantized.components[NFKModelMemoryComponentKeyValueCache], @435731250);

	// A longer context grows both caches: the draft's at 16384 positions is 163,840,000 bytes.
	NFKModelMemoryEstimate *longer = [self estimateOf:decoder options:@{ NFKModelLoadOptionDraftModel: @"test.draft",
																		 NFKModelLoadOptionContextLength: @16384 }];
	XCTAssertEqualObjects(longer.components[NFKModelMemoryComponentDraft], @363840000);

	// The context length's bytes per position count the draft's cache beside the model's.
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:8 * NFKTestGiB];
	NSDictionary *fixed = @{ NFKModelLoadOptionDraftModel: @"test.draft", NFKModelLoadOptionPrecision: NFKModelPrecisionCheckpoint,
							 NFKModelLoadOptionQuantizationBits: @0, NFKModelLoadOptionCacheBits: @0 };
	NFKModelMemoryConstraints *constraints = [decoder constraintsForOptions:fixed memoryBudget:budget];
	// The 7,301,444,403-byte budget keeps half of itself, 3,650,722,202 bytes:
	// (7,301,444,403 − 3,650,722,202 − 2,201,000,000) / 110,000 = 13,179, rounded down to a step of 512 from 512.
	XCTAssertEqualObjects([constraints constraintForOptionKey:NFKModelLoadOptionContextLength].maximumValue, @12800);
}

// The decoder with a draft-model option and no choices: its drafts are the compatible descriptors.
- (NFKModelDescriptor *)decoderWithDraftOption
{
	NFKModelDescriptor *decoder = [self decoderWithOverhead:0];
	NFKModelOption *draft = [[NFKModelOption alloc] initWithKey:NFKModelLoadOptionDraftModel
														   kind:NFKModelOptionKindModelReference title:@"Draft model"
														   help:nil defaultValue:nil minimum:nil maximum:nil step:nil
														choices:nil stage:NFKModelOptionStageLoad group:nil extensions:nil];
	NFKModelMemoryModel *model = decoder.memoryModel;
	NFKModelMemoryModel *withDraft = [[NFKModelMemoryModel alloc] initWithPrecisionOptionKey:model.precisionOptionKey
																   quantizationBitsOptionKey:model.quantizationBitsOptionKey
															  quantizationGroupSizeOptionKey:nil
																	  contextLengthOptionKey:model.contextLengthOptionKey
																		  cacheBitsOptionKey:model.cacheBitsOptionKey
																	 cacheGroupSizeOptionKey:nil
																			  draftOptionKey:NFKModelLoadOptionDraftModel
																		  draftBitsOptionKey:nil residencyOptionKey:nil
																				  adaptersOptionKey:nil cacheStage:nil draftStage:nil adapterStage:nil
																			 stagePrecisions:nil extensions:nil];
	return [[NFKModelDescriptor alloc] initWithIdentifier:decoder.identifier displayName:nil family:decoder.family
												  summary:nil engine:decoder.engine registryName:nil providerClassName:nil
													tasks:nil inputModalities:nil outputModalities:nil inputs:nil outputs:nil
												  options:[decoder.options arrayByAddingObject:draft] variants:decoder.variants
												  license:nil requirements:nil residencies:nil memoryModel:withDraft
												  presets:nil standIn:NO introducedVersion:nil extensions:nil];
}

#pragma mark Constraints

- (void)testAModelTooLargeToHoldWholeRequiresPaging
{
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:32 * NFKTestGiB];
	NFKModelMemoryConstraints *constraints = [[self mixtureOfExperts] constraintsForMemoryBudget:budget];
	XCTAssertTrue(constraints.anyCombinationFits);
	NFKModelOptionConstraint *residency = [constraints constraintForOptionKey:NFKModelLoadOptionResidency];
	XCTAssertEqualObjects(residency.requiredValue, NFKModelResidencyPaged);
	XCTAssertEqualObjects(residency.reason, @"The model needs 41.0 GiB fully resident plus a 4.0 GiB reserve, against a 27.2 GiB budget. Paged, it needs 16.1 GiB.");
	XCTAssertEqualObjects(residency.fullyResidentByteCount, @(41 * NFKTestGiB));
	XCTAssertEqualObjects(residency.budgetByteCount, @29205777612);
	XCTAssertEqualObjects(residency.techniqueByteCount, @17287243366);

	XCTAssertEqual([residency constraintForChoiceValue:NFKModelResidencyPaged].status, NFKModelChoiceStatusRequired);
	XCTAssertEqual([residency constraintForChoiceValue:NFKModelResidencyAutomatic].status, NFKModelChoiceStatusAllowed);
	NFKModelChoiceConstraint *resident = [residency constraintForChoiceValue:NFKModelResidencyResident];
	XCTAssertEqual(resident.status, NFKModelChoiceStatusRuledOut);
	XCTAssertEqualObjects(resident.reason, @"Resident needs at least 41.0 GiB plus a 4.0 GiB reserve, against a 27.2 GiB budget.");
	XCTAssertEqual([residency constraintForChoiceValue:NFKModelResidencyStaged].status, NFKModelChoiceStatusRuledOut);

	XCTAssertEqualObjects(constraints.fittingOptions[NFKModelLoadOptionResidency], NFKModelResidencyAutomatic);
	XCTAssertEqualObjects(constraints.fittingEstimate.residency, NFKModelResidencyPaged);
	XCTAssertEqual(constraints.fittingEstimate.residentByteCount, 17287243366);
	XCTAssertEqualObjects(constraints.fittingEstimate.components[NFKModelMemoryComponentExpertCache], @7623566950);
}

- (void)testAnIntegerOptionStatesTheLargestValueThatFits
{
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:8 * NFKTestGiB];
	NFKModelMemoryConstraints *constraints = [[self decoderWithOverhead:0]
											  constraintsForOptions:@{ NFKModelLoadOptionPrecision: NFKModelPrecisionCheckpoint,
																	   NFKModelLoadOptionQuantizationBits: @0,
																	   NFKModelLoadOptionCacheBits: @0 }
											  memoryBudget:budget];
	// (7,301,444,403 − its 3,650,722,202 reserve − 2,001,000,000) / 100,000 = 16,497, rounded down to a
	// step of 512 from 512.
	NFKModelOptionConstraint *context = [constraints constraintForOptionKey:NFKModelLoadOptionContextLength];
	XCTAssertEqualObjects(context.maximumValue, @16384);
	XCTAssertEqualObjects(context.reason, @"Context length fits up to 16384 against a 6.8 GiB budget.");
	XCTAssertEqualObjects(constraints.fittingOptions[NFKModelLoadOptionContextLength], @8192);
}

- (void)testAChoiceThatFitsNowhereIsRuledOut
{
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:8 * NFKTestGiB];
	// Unquantized, float32 holds 4e9 bytes of weights, which a 6.8 GiB budget does not hold beside the reserve.
	NFKModelMemoryConstraints *constraints = [[self decoderWithOverhead:0]
											  constraintsForOptions:@{ NFKModelLoadOptionQuantizationBits: @0,
																	   NFKModelLoadOptionCacheBits: @0 }
											  memoryBudget:budget];
	NFKModelOptionConstraint *precision = [constraints constraintForOptionKey:NFKModelLoadOptionPrecision];
	XCTAssertEqual([precision constraintForChoiceValue:NFKModelPrecisionCheckpoint].status, NFKModelChoiceStatusRequired);
	XCTAssertEqual([precision constraintForChoiceValue:NFKModelPrecisionFloat32].status, NFKModelChoiceStatusRuledOut);
	XCTAssertEqualObjects(precision.requiredValue, NFKModelPrecisionCheckpoint);
	XCTAssertEqualObjects(precision.reason, @"Only Checkpoint fits: it needs 1.9 GiB plus a 3.4 GiB reserve, against a 6.8 GiB budget.");

	// Quantized, float32 fits as well, so no precision is required.
	NFKModelMemoryConstraints *free = [[self decoderWithOverhead:0] constraintsForMemoryBudget:budget];
	NFKModelOptionConstraint *freePrecision = [free constraintForOptionKey:NFKModelLoadOptionPrecision];
	XCTAssertNil(freePrecision.requiredValue);
	XCTAssertEqual([freePrecision constraintForChoiceValue:NFKModelPrecisionFloat32].status, NFKModelChoiceStatusAllowed);
}

- (void)testNoCombinationFittingIsReported
{
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:4 * NFKTestGiB];
	NFKModelMemoryConstraints *constraints = [[self mixtureOfExperts] constraintsForMemoryBudget:budget];
	XCTAssertFalse(constraints.anyCombinationFits);
	XCTAssertNil(constraints.fittingOptions);
	XCTAssertTrue([constraints.reason hasPrefix:@"No combination of options fits: the smallest needs "]);
}

// One stage of forty layers stored at bfloat16 with a residency that streams, a cache of 1,000,000 bytes per
// position at 16 bits with 0/8/4-bit choices, and a context-length option. With quantization the stage
// stores 8e10 bytes, all of them 4e10 quantizable elements, with 0/8/6/5/4/3/2-bit choices; without it the
// stage stores 1.75e10 bytes and the memory model names no quantization option.
- (NFKModelDescriptor *)fittingDecoderWithTask:(NSString *)task quantizes:(BOOL)quantizes
{
	return [self fittingDecoderWithTask:task quantizes:quantizes cacheChoices:@[ @0, @8, @4 ]];
}

// fittingDecoderWithTask:quantizes: with the cache-quantization choices listed in the given order.
- (NFKModelDescriptor *)fittingDecoderWithTask:(NSString *)task quantizes:(BOOL)quantizes
								  cacheChoices:(NSArray<NSNumber *> *)cacheChoiceValues
{
	return [self fittingDecoderWithTask:task quantizes:quantizes cacheChoices:cacheChoiceValues holdsEveryLayer:NO];
}

// fittingDecoderWithTask:quantizes:cacheChoices: whose memory model says a quantization at load holds every layer.
- (NFKModelDescriptor *)fittingDecoderWithTask:(NSString *)task quantizes:(BOOL)quantizes
								  cacheChoices:(NSArray<NSNumber *> *)cacheChoiceValues
							   holdsEveryLayer:(BOOL)holdsEveryLayer
{
	NSInteger stored = quantizes ? 80000000000 : 17500000000;
	NFKModelStageFacts *stage = [[NFKModelStageFacts alloc]
			initWithIdentifier:@"decoder" title:nil
		  byteCountByPrecision:@{ NFKModelPrecisionCheckpoint: @(stored) }
	   quantizableElementCount:quantizes ? stored / 2 : 0 pageableByteCountByPrecision:nil layerCount:40
	largestLayerByteCountByPrecision:@{ NFKModelPrecisionCheckpoint: @(stored / 40) } layerByteCountByPrecision:nil
			  widenedPrecision:nil extensions:nil];
	NFKModelMemoryFacts *facts = [[NFKModelMemoryFacts alloc] initWithStages:@[ stage ] keyValueByteCountPerToken:@1000000
													boundedKeyValueByteCount:nil maximumContextLength:@32768
															  vocabularySize:nil loadOverheadByteCount:0 basis:nil
																  extensions:nil];
	NFKModelVariant *variant = [[NFKModelVariant alloc] initWithIdentifier:@"base" displayName:nil isDefault:YES
															  registryName:nil source:nil downloadByteCount:nil
														 residentByteCount:nil peakByteCount:nil parameterCount:nil
																 precision:NFKModelPrecisionBFloat16 minimumMemoryByteCount:nil
																   license:nil memoryFacts:facts extensions:nil];
	NSMutableArray<NFKModelOption *> *options = [NSMutableArray array];
	if (quantizes) {
		NSArray<NFKModelOptionChoice *> *bits = @[ [self choice:@0 title:@"None"], [self choice:@8 title:@"8-bit"],
												   [self choice:@6 title:@"6-bit"], [self choice:@5 title:@"5-bit"],
												   [self choice:@4 title:@"4-bit"], [self choice:@3 title:@"3-bit"],
												   [self choice:@2 title:@"2-bit"] ];
		[options addObject:[self loadOptionWithKey:NFKModelLoadOptionQuantizationBits kind:NFKModelOptionKindChoice
											 title:@"Quantization" defaultValue:@0 choices:bits minimum:nil maximum:nil
											  step:nil]];
	}
	NSMutableArray<NFKModelOptionChoice *> *cacheBits = [NSMutableArray array];
	for (NSNumber *bits in cacheChoiceValues) {
		[cacheBits addObject:[self choice:bits title:bits.integerValue == 0 ? @"None" : [NSString stringWithFormat:@"%@-bit", bits]]];
	}
	[options addObjectsFromArray:@[
		[self loadOptionWithKey:NFKModelLoadOptionContextLength kind:NFKModelOptionKindInteger title:@"Context length"
				   defaultValue:@4096 choices:nil minimum:@512 maximum:@32768 step:@512],
		[self loadOptionWithKey:NFKModelLoadOptionCacheBits kind:NFKModelOptionKindChoice title:@"Cache quantization"
				   defaultValue:@0 choices:cacheBits minimum:nil maximum:nil step:nil],
		[self loadOptionWithKey:NFKModelLoadOptionResidency kind:NFKModelOptionKindChoice title:@"Residency"
				   defaultValue:NFKModelResidencyAutomatic
						choices:@[ [self choice:NFKModelResidencyAutomatic title:@"Automatic"],
								   [self choice:NFKModelResidencyResident title:@"Resident"],
								   [self choice:NFKModelResidencyStreamed title:@"Streamed"] ]
						minimum:nil maximum:nil step:nil],
	]];
	NFKModelMemoryModel *model = [[NFKModelMemoryModel alloc] initWithPrecisionOptionKey:nil
															   quantizationBitsOptionKey:quantizes ? NFKModelLoadOptionQuantizationBits : nil
														  quantizationGroupSizeOptionKey:nil
																  contextLengthOptionKey:NFKModelLoadOptionContextLength
																	  cacheBitsOptionKey:NFKModelLoadOptionCacheBits
																 cacheGroupSizeOptionKey:nil draftOptionKey:nil
																	  draftBitsOptionKey:nil
																	  residencyOptionKey:NFKModelLoadOptionResidency
																	   adaptersOptionKey:nil cacheStage:nil draftStage:nil
																			adapterStage:nil stagePrecisions:nil
																	   fallbackPrecision:nil
															 quantizationHoldsEveryLayer:holdsEveryLayer extensions:nil];
	return [[NFKModelDescriptor alloc] initWithIdentifier:@"test.fitting" displayName:nil family:@"test" summary:nil
												   engine:NFKModelEnginePlugin registryName:nil providerClassName:nil
													tasks:@[ task ] inputModalities:nil outputModalities:nil inputs:nil
												  outputs:nil options:options variants:@[ variant ] license:nil
											 requirements:nil residencies:nil memoryModel:model presets:nil standIn:NO
										introducedVersion:nil extensions:nil];
}

- (void)testADecoderNarrowsItsCacheBeforeItsWeightsAndStaysResident
{
	// The 29,205,777,612-byte budget holds 24,910,810,316 bytes beside its reserve. At 10240 positions the
	// cache is 10,240,000,000 bytes, 5,440,000,000 at 8 bits, and 2,880,000,000 at 4 bits. Streamed, the
	// unquantized weights fit. Resident, 2-bit weights (12,500,000,000 bytes) fit beside the whole cache,
	// 3-bit weights (17,500,000,000) beside an 8-bit cache, and 4-bit weights (22,500,000,000) beside none.
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:32 * NFKTestGiB];
	NFKModelDescriptor *decoder = [self fittingDecoderWithTask:NFKModelTaskTextGeneration quantizes:YES];
	NFKModelMemoryConstraints *constraints = [decoder constraintsForOptions:@{ NFKModelLoadOptionContextLength: @10240 }
															   memoryBudget:budget];
	XCTAssertEqualObjects(constraints.fittingOptions[NFKModelLoadOptionQuantizationBits], @3);
	XCTAssertEqualObjects(constraints.fittingOptions[NFKModelLoadOptionCacheBits], @8);
	XCTAssertEqualObjects(constraints.fittingOptions[NFKModelLoadOptionContextLength], @10240);
	XCTAssertEqualObjects(constraints.fittingOptions[NFKModelLoadOptionResidency], NFKModelResidencyAutomatic);
	XCTAssertEqualObjects(constraints.fittingEstimate.residency, NFKModelResidencyResident);
	XCTAssertEqual(constraints.fittingEstimate.peakByteCount, 22940000000);

	NFKModelMemoryConstraints *pinned = [decoder constraintsForOptions:@{ NFKModelLoadOptionContextLength: @10240,
																		  NFKModelLoadOptionResidency: NFKModelResidencyResident }
														  memoryBudget:budget];
	XCTAssertEqualObjects(pinned.fittingOptions[NFKModelLoadOptionQuantizationBits], @3);
	XCTAssertEqualObjects(pinned.fittingOptions[NFKModelLoadOptionCacheBits], @8);
}

// The cache narrows only as far as the fit needs whatever order its choices are listed in: 3-bit weights fit
// beside an 8-bit or a 4-bit cache, and the wider wins.
- (void)testTheCacheNarrowsOnlyAsFarAsTheFitNeeds
{
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:32 * NFKTestGiB];
	NFKModelDescriptor *decoder = [self fittingDecoderWithTask:NFKModelTaskTextGeneration quantizes:YES
												  cacheChoices:@[ @0, @4, @8 ]];
	NFKModelMemoryConstraints *constraints = [decoder constraintsForOptions:@{ NFKModelLoadOptionContextLength: @10240 }
															   memoryBudget:budget];
	XCTAssertEqualObjects(constraints.fittingOptions[NFKModelLoadOptionQuantizationBits], @3);
	XCTAssertEqualObjects(constraints.fittingOptions[NFKModelLoadOptionCacheBits], @8);
}

// A refusal's way out keeps the requested weights where they fit: a once-per-request model asked for 4-bit
// weights held resident at a window that does not hold beside them is answered with 4-bit weights streamed,
// not the unquantized weights the widest-first key would otherwise reach.
- (void)testTheRequestedQuantizationRanksFirstWhereItFits
{
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:32 * NFKTestGiB];
	NFKModelDescriptor *model = [self fittingDecoderWithTask:NFKModelTaskTextToImage quantizes:YES];
	NSDictionary *requested = @{ NFKModelLoadOptionQuantizationBits: @4, NFKModelLoadOptionContextLength: @10240,
								 NFKModelLoadOptionResidency: NFKModelResidencyResident };
	NFKModelMemoryConstraints *constraints = [model constraintsForOptions:nil memoryBudget:budget profile:nil
																   catalog:NFKModelCatalog.sharedCatalog
																 preferred:requested];
	XCTAssertEqualObjects(constraints.fittingOptions[NFKModelLoadOptionQuantizationBits], @4);
	XCTAssertTrue(constraints.fittingEstimate.fits);
}

// The same request where a quantization at load holds every layer: 4-bit weights do not stream, so the way out
// keeps every layer it quantizes, and a streamed quantized load is refused outright.
- (void)testAQuantizationThatHoldsEveryLayerIsNeverStreamed
{
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:32 * NFKTestGiB];
	NFKModelDescriptor *model = [self fittingDecoderWithTask:NFKModelTaskTextToImage quantizes:YES
												  cacheChoices:@[ @0, @8, @4 ] holdsEveryLayer:YES];
	NSDictionary *requested = @{ NFKModelLoadOptionQuantizationBits: @4, NFKModelLoadOptionContextLength: @10240,
								 NFKModelLoadOptionResidency: NFKModelResidencyResident };
	NFKModelMemoryConstraints *constraints = [model constraintsForOptions:nil memoryBudget:budget profile:nil
																   catalog:NFKModelCatalog.sharedCatalog
																 preferred:requested];
	XCTAssertTrue(constraints.fittingEstimate.fits);
	NSInteger bits = [constraints.fittingOptions[NFKModelLoadOptionQuantizationBits] integerValue];
	XCTAssertTrue(bits == 0 || ![constraints.fittingEstimate.residency isEqualToString:NFKModelResidencyStreamed],
				  @"%@ resolves to %@", constraints.fittingOptions, constraints.fittingEstimate.residency);

	NSDictionary *streamed = @{ NFKModelLoadOptionQuantizationBits: @4, NFKModelLoadOptionContextLength: @10240,
								NFKModelLoadOptionResidency: NFKModelResidencyStreamed };
	NFKModelMemoryEstimate *estimate = [model estimatedMemoryForOptions:streamed memoryBudget:budget error:NULL];
	XCTAssertFalse(estimate.fits, @"a stage quantized at load has no layers to stream");
}

- (void)testADecoderKeepsItsCacheWhereItsWeightsFitBesideIt
{
	// At 1024 positions the cache is 1,024,000,000 bytes, which 4-bit weights hold beside them unquantized.
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:32 * NFKTestGiB];
	NFKModelDescriptor *decoder = [self fittingDecoderWithTask:NFKModelTaskTextGeneration quantizes:YES];
	NFKModelMemoryConstraints *constraints = [decoder constraintsForOptions:@{ NFKModelLoadOptionContextLength: @1024 }
															   memoryBudget:budget];
	XCTAssertEqualObjects(constraints.fittingOptions[NFKModelLoadOptionQuantizationBits], @4);
	XCTAssertEqualObjects(constraints.fittingOptions[NFKModelLoadOptionCacheBits], @0);
	XCTAssertEqualObjects(constraints.fittingEstimate.residency, NFKModelResidencyResident);
}

- (void)testAModelThatRunsOncePerRequestStreamsToKeepItsWidestWeights
{
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:32 * NFKTestGiB];
	NFKModelDescriptor *diffusion = [self fittingDecoderWithTask:NFKModelTaskTextToImage quantizes:YES];
	NFKModelMemoryConstraints *constraints = [diffusion constraintsForOptions:@{ NFKModelLoadOptionContextLength: @10240 }
																 memoryBudget:budget];
	XCTAssertEqualObjects(constraints.fittingOptions[NFKModelLoadOptionQuantizationBits], @0);
	XCTAssertEqualObjects(constraints.fittingOptions[NFKModelLoadOptionCacheBits], @0);
	XCTAssertEqualObjects(constraints.fittingOptions[NFKModelLoadOptionResidency], NFKModelResidencyAutomatic);
	XCTAssertEqualObjects(constraints.fittingEstimate.residency, NFKModelResidencyStreamed);
}

- (void)testWithoutAQuantizationOptionTheFewestChangesDecide
{
	// 1.75e10 bytes of weights hold an 8-bit cache of 10240 positions resident and stream beside the whole cache.
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:32 * NFKTestGiB];
	NFKModelDescriptor *model = [self fittingDecoderWithTask:NFKModelTaskTextToImage quantizes:NO];
	NFKModelMemoryConstraints *constraints = [model constraintsForOptions:@{ NFKModelLoadOptionContextLength: @10240 }
															 memoryBudget:budget];
	XCTAssertEqualObjects(constraints.fittingOptions[NFKModelLoadOptionCacheBits], @0);
	XCTAssertEqualObjects(constraints.fittingOptions[NFKModelLoadOptionResidency], NFKModelResidencyAutomatic);
	XCTAssertEqualObjects(constraints.fittingEstimate.residency, NFKModelResidencyStreamed);

	NFKModelMemoryConstraints *resident = [model constraintsForOptions:@{ NFKModelLoadOptionContextLength: @10240,
																		  NFKModelLoadOptionResidency: NFKModelResidencyResident }
														  memoryBudget:budget];
	XCTAssertEqualObjects(resident.fittingOptions[NFKModelLoadOptionCacheBits], @8);
	XCTAssertEqualObjects(resident.fittingEstimate.residency, NFKModelResidencyResident);
}

- (void)testConstraintsRoundTripThroughTheirDictionary
{
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:32 * NFKTestGiB];
	NFKModelMemoryConstraints *constraints = [[self mixtureOfExperts] constraintsForMemoryBudget:budget];
	NSDictionary *dictionary = constraints.dictionaryRepresentation;
	XCTAssertTrue([NSJSONSerialization isValidJSONObject:dictionary]);
	NSError *error = nil;
	NFKModelMemoryConstraints *read = [NFKModelMemoryConstraints constraintsWithDictionary:dictionary error:&error];
	XCTAssertNotNil(read, @"%@", error);
	XCTAssertEqualObjects(read.dictionaryRepresentation, dictionary);
	XCTAssertEqualObjects(dictionary[@"options"][NFKModelLoadOptionResidency][@"requiredValue"], NFKModelResidencyPaged);
}

- (void)testAnEstimateRoundTripsThroughItsDictionary
{
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:64 * NFKTestGiB];
	NFKModelMemoryEstimate *estimate = [[self decoderWithOverhead:5] estimatedMemoryForOptions:@{} memoryBudget:budget
																						 error:NULL];
	NSDictionary *dictionary = estimate.dictionaryRepresentation;
	XCTAssertTrue([NSJSONSerialization isValidJSONObject:dictionary]);
	XCTAssertEqualObjects([NFKModelMemoryEstimate estimateWithDictionary:dictionary error:NULL], estimate);
	XCTAssertEqualObjects(dictionary[@"options"][NFKModelLoadOptionContextLength], @8192);
}

#pragma mark The enumeration cap

// The decoder with seven memory-affecting choice options over five variants: 5 × 4 × 3 × 3 × 3 × 3 × 3
// = 4860 combinations, past the cap of 4096.
- (NFKModelDescriptor *)decoderWithManyCombinations
{
	NFKModelDescriptor *decoder = [self decoderWithOverhead:0];
	NFKModelVariant *base = decoder.defaultVariant;
	NSMutableArray<NFKModelVariant *> *variants = [NSMutableArray array];
	for (NSInteger index = 0; index < 5; index += 1) {
		[variants addObject:[[NFKModelVariant alloc] initWithIdentifier:[NSString stringWithFormat:@"v%ld", (long)index]
															displayName:nil isDefault:index == 0 registryName:nil source:nil
													  downloadByteCount:nil residentByteCount:nil peakByteCount:nil
														 parameterCount:base.parameterCount precision:base.precision
												 minimumMemoryByteCount:nil license:nil memoryFacts:base.memoryFacts
															 extensions:nil]];
	}
	NSArray<NFKModelOptionChoice *> *bits = @[ [self choice:@0 title:@"None"], [self choice:@8 title:@"8-bit"],
											   [self choice:@4 title:@"4-bit"] ];
	NSArray<NFKModelOptionChoice *> *groups = @[ [self choice:@32 title:@"32"], [self choice:@64 title:@"64"],
												 [self choice:@128 title:@"128"] ];
	NSArray<NFKModelOption *> *options = @[
		[self loadOptionWithKey:NFKModelLoadOptionPrecision kind:NFKModelOptionKindChoice title:@"Precision"
				   defaultValue:NFKModelPrecisionCheckpoint
						choices:@[ [self choice:NFKModelPrecisionCheckpoint title:@"Checkpoint"],
								   [self choice:NFKModelPrecisionFloat32 title:@"Float32"],
								   [self choice:NFKModelPrecisionFloat16 title:@"Float16"],
								   [self choice:NFKModelPrecisionBFloat16 title:@"BFloat16"] ]
						minimum:nil maximum:nil step:nil],
		[self loadOptionWithKey:NFKModelLoadOptionQuantizationBits kind:NFKModelOptionKindChoice title:@"Quantization"
				   defaultValue:@0 choices:bits minimum:nil maximum:nil step:nil],
		[self loadOptionWithKey:NFKModelLoadOptionQuantizationGroupSize kind:NFKModelOptionKindChoice title:@"Group"
				   defaultValue:@64 choices:groups minimum:nil maximum:nil step:nil],
		[self loadOptionWithKey:NFKModelLoadOptionContextLength kind:NFKModelOptionKindInteger title:@"Context length"
				   defaultValue:@8192 choices:nil minimum:@512 maximum:@32768 step:@512],
		[self loadOptionWithKey:NFKModelLoadOptionCacheBits kind:NFKModelOptionKindChoice title:@"Cache quantization"
				   defaultValue:@0 choices:bits minimum:nil maximum:nil step:nil],
		[self loadOptionWithKey:NFKModelLoadOptionCacheGroupSize kind:NFKModelOptionKindChoice title:@"Cache group"
				   defaultValue:@64 choices:groups minimum:nil maximum:nil step:nil],
		[self loadOptionWithKey:NFKModelLoadOptionResidency kind:NFKModelOptionKindChoice title:@"Residency"
				   defaultValue:NFKModelResidencyAutomatic
						choices:@[ [self choice:NFKModelResidencyAutomatic title:@"Automatic"],
								   [self choice:NFKModelResidencyResident title:@"Resident"],
								   [self choice:NFKModelResidencyStaged title:@"Staged"] ]
						minimum:nil maximum:nil step:nil],
	];
	NFKModelMemoryModel *model = [[NFKModelMemoryModel alloc] initWithPrecisionOptionKey:NFKModelLoadOptionPrecision
															   quantizationBitsOptionKey:NFKModelLoadOptionQuantizationBits
														  quantizationGroupSizeOptionKey:NFKModelLoadOptionQuantizationGroupSize
																  contextLengthOptionKey:NFKModelLoadOptionContextLength
																	  cacheBitsOptionKey:NFKModelLoadOptionCacheBits
																 cacheGroupSizeOptionKey:NFKModelLoadOptionCacheGroupSize
																		  draftOptionKey:nil draftBitsOptionKey:nil
																	  residencyOptionKey:NFKModelLoadOptionResidency
																			  adaptersOptionKey:nil cacheStage:nil draftStage:nil adapterStage:nil
																		 stagePrecisions:nil extensions:nil];
	return [[NFKModelDescriptor alloc] initWithIdentifier:@"test.many" displayName:nil family:@"test" summary:nil
												   engine:NFKModelEnginePlugin registryName:nil providerClassName:nil
													tasks:nil inputModalities:nil outputModalities:nil inputs:nil outputs:nil
												  options:options variants:variants license:nil requirements:nil
											  residencies:nil memoryModel:model presets:nil standIn:NO
										introducedVersion:nil extensions:nil];
}

- (void)testPastTheCapEachChoiceIsJudgedAloneAndTheResultIsNotExhaustive
{
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:8 * NFKTestGiB];
	NFKModelDescriptor *many = [self decoderWithManyCombinations];
	NFKModelMemoryConstraints *constraints = [many constraintsForMemoryBudget:budget];
	XCTAssertFalse(constraints.isExhaustive);
	NSDictionary *expectedCounts = @{ NFKModelLoadOptionVariant: @5, NFKModelLoadOptionPrecision: @4,
									  NFKModelLoadOptionQuantizationBits: @3, NFKModelLoadOptionQuantizationGroupSize: @3,
									  NFKModelLoadOptionCacheBits: @3, NFKModelLoadOptionCacheGroupSize: @3,
									  NFKModelLoadOptionResidency: @3 };
	for (NSString *key in expectedCounts) {
		XCTAssertEqual([constraints constraintForOptionKey:key].choices.count, [expectedCounts[key] unsignedIntegerValue],
					   @"every choice of %@ has a status", key);
	}
	// Alone, with every other option at its default, float32 holds 4e9 bytes of weights.
	NFKModelOptionConstraint *precision = [constraints constraintForOptionKey:NFKModelLoadOptionPrecision];
	XCTAssertEqual([precision constraintForChoiceValue:NFKModelPrecisionFloat32].status, NFKModelChoiceStatusRuledOut);
	XCTAssertEqual([precision constraintForChoiceValue:NFKModelPrecisionFloat16].status, NFKModelChoiceStatusAllowed);
	XCTAssertEqual([[constraints constraintForOptionKey:NFKModelLoadOptionVariant] constraintForChoiceValue:@"v4"].status,
				   NFKModelChoiceStatusAllowed);
	XCTAssertTrue(constraints.anyCombinationFits);

	NSDictionary *dictionary = constraints.dictionaryRepresentation;
	XCTAssertEqualObjects(dictionary[@"exhaustive"], @NO);
	XCTAssertFalse([NFKModelMemoryConstraints constraintsWithDictionary:dictionary error:NULL].isExhaustive);
}

- (void)testUnderTheCapTheEnumerationIsExhaustive
{
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:8 * NFKTestGiB];
	NFKModelMemoryConstraints *constraints = [[self decoderWithOverhead:0] constraintsForMemoryBudget:budget];
	XCTAssertTrue(constraints.isExhaustive);
	XCTAssertEqualObjects(constraints.dictionaryRepresentation[@"exhaustive"], @YES);
	NSMutableDictionary *withoutField = [constraints.dictionaryRepresentation mutableCopy];
	[withoutField removeObjectForKey:@"exhaustive"];
	XCTAssertTrue([NFKModelMemoryConstraints constraintsWithDictionary:withoutField error:NULL].isExhaustive);
}

#pragma mark Facts and figures

- (void)testFactsRoundTripThroughTheirDictionary
{
	NSDictionary *dictionary = @{
		@"stages": @[ @{ @"id": @"text_encoder", @"title": @"Text encoder",
						 @"bytesByPrecision": @{ @"checkpoint": @100, @"float32": @200 }, @"widenedPrecision": @"float32" },
					  @{ @"id": @"transformer", @"title": @"transformer", @"bytesByPrecision": @{ @"checkpoint": @1000 },
						 @"quantizableElements": @400, @"pageableBytesByPrecision": @{ @"checkpoint": @600 },
						 @"layerCount": @8, @"largestLayerBytesByPrecision": @{ @"checkpoint": @110 },
						 @"layerBytesByPrecision": @{ @"checkpoint": @800 }, @"x-note": @"kept" } ],
		@"keyValueBytesPerToken": @4096, @"boundedKeyValueBytes": @0, @"maximumContextLength": @40960,
		@"vocabularySize": @151936, @"loadOverheadBytes": @0, @"basis": NFKModelMemoryBasisStoredDType,
	};
	NSError *error = nil;
	NFKModelMemoryFacts *facts = [NFKModelMemoryFacts factsWithDictionary:dictionary error:&error];
	XCTAssertNotNil(facts, @"%@", error);
	XCTAssertEqualObjects(facts.dictionaryRepresentation, dictionary);
	XCTAssertEqualObjects([facts stageWithIdentifier:@"transformer"].extensions, (@{ @"x-note": @"kept" }));
	XCTAssertEqual([facts stageWithIdentifier:@"transformer"].layerCount, 8);
	XCTAssertEqualObjects([facts stageWithIdentifier:@"transformer"].layerByteCountByPrecision, (@{ @"checkpoint": @800 }));

	XCTAssertNil([NFKModelMemoryFacts factsWithDictionary:@{ @"stages": @[ @{ @"id": @"x" } ] } error:&error]);
	XCTAssertEqualObjects(error.localizedDescription, @"memoryFacts.stages[0].bytesByPrecision is missing");
}

- (void)testALayerCountOutsideTheMaximumIsMalformed
{
	XCTAssertEqual(NFKModelStageFacts.maximumLayerCount, 4096);
	NSArray<NSNumber *> *malformed = @[ @1e12, @(NFKModelStageFacts.maximumLayerCount + 1), @-1, @2.5 ];
	for (NSNumber *layerCount in malformed) {
		NSDictionary *dictionary = @{ @"stages": @[ @{ @"id": @"decoder", @"bytesByPrecision": @{ @"checkpoint": @1000 },
														@"layerCount": layerCount } ] };
		NSError *error = nil;
		XCTAssertNil([NFKModelMemoryFacts factsWithDictionary:dictionary error:&error], @"%@", layerCount);
		XCTAssertEqualObjects(error.domain, NFKModelCatalogErrorDomain);
		XCTAssertEqual(error.code, NFKModelCatalogErrorMalformedDescriptor);
		XCTAssertEqualObjects(error.localizedDescription,
							  @"memoryFacts.stages[0].layerCount is not a whole number from 0 to 4096");
	}
	NSDictionary *atMaximum = @{ @"id": @"decoder", @"bytesByPrecision": @{ @"checkpoint": @1000 },
								 @"layerCount": @(NFKModelStageFacts.maximumLayerCount) };
	XCTAssertEqual([NFKModelStageFacts stageWithDictionary:atMaximum error:NULL].layerCount,
				   NFKModelStageFacts.maximumLayerCount);
}

- (void)testADescriptorWhoseStageStatesATrillionLayersIsMalformed
{
	NSMutableDictionary *dictionary = [[self decoderWithOverhead:0].dictionaryRepresentation mutableCopy];
	NSMutableDictionary *variant = [dictionary[@"variants"][0] mutableCopy];
	NSMutableDictionary *facts = [variant[@"memoryFacts"] mutableCopy];
	NSMutableDictionary *stage = [facts[@"stages"][0] mutableCopy];
	stage[@"layerCount"] = @1e12;
	stage[@"largestLayerBytesByPrecision"] = @{ @"checkpoint": @1 };
	facts[@"stages"] = @[ stage ];
	variant[@"memoryFacts"] = facts;
	dictionary[@"variants"] = @[ variant ];
	NSError *error = nil;
	XCTAssertNil([NFKModelDescriptor descriptorWithDictionary:dictionary error:&error]);
	XCTAssertEqual(error.code, NFKModelCatalogErrorMalformedDescriptor);
	XCTAssertTrue([error.localizedDescription hasSuffix:@"layerCount is not a whole number from 0 to 4096"], @"%@",
				  error.localizedDescription);
}

- (void)testTheInitializerClampsTheLayerCountToItsRange
{
	NFKModelStageFacts *(^stage)(NSInteger) = ^NFKModelStageFacts *(NSInteger layerCount) {
		return [[NFKModelStageFacts alloc] initWithIdentifier:@"decoder" title:nil
										 byteCountByPrecision:@{ NFKModelPrecisionCheckpoint: @1000 }
									  quantizableElementCount:0 pageableByteCountByPrecision:nil layerCount:layerCount
							 largestLayerByteCountByPrecision:nil layerByteCountByPrecision:nil widenedPrecision:nil extensions:nil];
	};
	XCTAssertEqual(stage(1000000000000).layerCount, NFKModelStageFacts.maximumLayerCount);
	XCTAssertEqual(stage(-5).layerCount, 0);
	XCTAssertEqual(stage(32).layerCount, 32);
}

- (void)testAMemoryModelRoundTripsThroughItsDictionary
{
	NSDictionary *dictionary = @{ @"precision": @"precision", @"quantizationBits": @"quantizationBits",
								  @"contextLength": @"contextLength", @"draft": @"draftModel", @"residency": @"residency",
								  @"cacheStage": @"decoder", @"draftStage": @"decoder",
								  @"stagePrecisions": @{ @"vision": @"float32" } };
	NFKModelMemoryModel *model = [NFKModelMemoryModel memoryModelWithDictionary:dictionary error:NULL];
	XCTAssertEqualObjects(model.dictionaryRepresentation, dictionary);
	XCTAssertEqualObjects(model.optionKeys, (@[ @"precision", @"quantizationBits", @"contextLength", @"draftModel",
											   @"residency" ]));
}

- (void)testAMemoryModelStatesThatItsQuantizationHoldsEveryLayerOnlyWhereItDoes
{
	NFKModelMemoryModel *holds = [NFKModelMemoryModel memoryModelWithDictionary:@{ @"quantizationBits": @"quantizationBits",
																				   @"quantizationHoldsEveryLayer": @YES }
																		 error:NULL];
	XCTAssertTrue(holds.quantizationHoldsEveryLayer);
	XCTAssertEqualObjects(holds.dictionaryRepresentation[@"quantizationHoldsEveryLayer"], @YES);
	XCTAssertNil(holds.extensions[@"quantizationHoldsEveryLayer"]);
	NFKModelMemoryModel *streams = [NFKModelMemoryModel memoryModelWithDictionary:@{ @"quantizationBits": @"quantizationBits" }
																			error:NULL];
	XCTAssertFalse(streams.quantizationHoldsEveryLayer);
	XCTAssertNil(streams.dictionaryRepresentation[@"quantizationHoldsEveryLayer"]);
	NSError *error = nil;
	XCTAssertNil([NFKModelMemoryModel memoryModelWithDictionary:@{ @"quantizationHoldsEveryLayer": @"yes" } error:&error]);
	XCTAssertNotNil(error);
}

- (void)testAFigureRoundTripsAndAMissingPeakIsTheResidentBytes
{
	NFKModelMemoryFigure *figure = [NFKModelMemoryFigure figureWithDictionary:@{ @"residentBytes": @10 } error:NULL];
	XCTAssertEqual(figure.peakByteCount, 10);
	XCTAssertEqualObjects(figure.dictionaryRepresentation, (@{ @"residentBytes": @10, @"peakBytes": @10 }));
}

- (void)testAVariantCarriesItsFactsThroughTheManifest
{
	NFKModelDescriptor *decoder = [self decoderWithOverhead:0];
	NSDictionary *dictionary = decoder.dictionaryRepresentation;
	XCTAssertNotNil(dictionary[@"variants"][0][@"memoryFacts"]);
	XCTAssertNotNil(dictionary[@"memoryModel"]);
	NFKModelDescriptor *read = [NFKModelDescriptor descriptorWithDictionary:dictionary error:NULL];
	XCTAssertEqualObjects(read, decoder);
	XCTAssertEqualObjects(read.defaultVariant.memoryFacts, decoder.defaultVariant.memoryFacts);
}

- (void)testDerivingFiguresFillsEachMemoryChoice
{
	NFKModelDescriptor *derived = [[self decoderWithOverhead:0] descriptorByDerivingMemoryFigures];
	NFKModelOption *bits = [derived optionWithKey:NFKModelLoadOptionQuantizationBits];
	XCTAssertEqual([bits choiceWithValue:@4].memory.residentByteCount, 706250000 + 820200000);
	XCTAssertEqual([bits choiceWithValue:@0].memory.residentByteCount, 2820200000);
	XCTAssertEqualObjects([derived optionWithKey:NFKModelLoadOptionContextLength].memoryBytesPerUnit, @100000);
	XCTAssertEqualObjects(derived.defaultVariant.residentByteCount, @2820200000);
	XCTAssertEqualObjects(derived.defaultVariant.minimumMemoryByteCount,
						  @([NFKModelMemoryBudget leastWorkingSetHoldingByteCount:2820200000]));
}

- (void)testDerivingTheMinimumOfAMixtureCountsItsExpertsPaged
{
	NFKModelDescriptor *derived = [[self mixtureOfExperts] descriptorByDerivingMemoryFigures];
	XCTAssertEqualObjects(derived.defaultVariant.peakByteCount, @(41 * NFKTestGiB));
	XCTAssertEqualObjects(derived.defaultVariant.minimumMemoryByteCount,
						  @([NFKModelMemoryBudget leastWorkingSetHoldingByteCount:(9 + 4) * NFKTestGiB]),
						  @"the 9 GiB left resident and the 4 GiB expert cache of a paged load without a budget");
}

// The decoder with float32 as its default precision and the checkpoint's as its fallback.
- (NFKModelDescriptor *)decoderFallingBack
{
	NSMutableDictionary<NSString *, id> *dictionary = [[self decoderWithOverhead:0].dictionaryRepresentation mutableCopy];
	NSMutableArray *options = [NSMutableArray array];
	for (NSDictionary *option in dictionary[@"options"]) {
		NSMutableDictionary *copy = [option mutableCopy];
		if ([copy[@"key"] isEqual:NFKModelLoadOptionPrecision]) {
			copy[@"default"] = NFKModelPrecisionFloat32;
		}
		[options addObject:copy];
	}
	dictionary[@"options"] = options;
	NSMutableDictionary *memoryModel = [dictionary[@"memoryModel"] mutableCopy];
	memoryModel[@"fallbackPrecision"] = NFKModelPrecisionCheckpoint;
	dictionary[@"memoryModel"] = memoryModel;
	NSError *error = nil;
	NFKModelDescriptor *descriptor = [NFKModelDescriptor descriptorWithDictionary:dictionary error:&error];
	XCTAssertNotNil(descriptor, @"%@", error);
	return descriptor;
}

- (void)testAnUnstatedPrecisionFallsBackOnlyWhereTheDefaultDoesNotFitAndTheFallbackDoes
{
	NFKModelDescriptor *decoder = [self decoderFallingBack];
	NSInteger wide = [decoder estimatedMemoryForOptions:nil error:NULL].peakByteCount;
	NSInteger narrow = [decoder estimatedMemoryForOptions:@{ NFKModelLoadOptionPrecision: NFKModelPrecisionCheckpoint }
													error:NULL].peakByteCount;
	XCTAssertGreaterThan(wide, narrow);
	NFKModelMemoryBudget *holdsWide = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:
									   [NFKModelMemoryBudget leastWorkingSetHoldingByteCount:wide]];
	NFKModelMemoryBudget *holdsNarrow = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:
										 [NFKModelMemoryBudget leastWorkingSetHoldingByteCount:narrow]];
	NFKModelMemoryBudget *holdsNeither = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:
										  [NFKModelMemoryBudget leastWorkingSetHoldingByteCount:narrow / 2]];
	NFKModelMemoryEstimate *kept = [decoder estimatedMemoryForOptions:nil memoryBudget:holdsWide error:NULL];
	XCTAssertEqualObjects(kept.resolvedOptions[NFKModelLoadOptionPrecision], NFKModelPrecisionFloat32);
	NFKModelMemoryEstimate *fallen = [decoder estimatedMemoryForOptions:nil memoryBudget:holdsNarrow error:NULL];
	XCTAssertTrue(fallen.fits);
	XCTAssertEqualObjects(fallen.resolvedOptions[NFKModelLoadOptionPrecision], NFKModelPrecisionCheckpoint);
	XCTAssertEqual(fallen.peakByteCount, narrow);
	NFKModelMemoryEstimate *stated = [decoder estimatedMemoryForOptions:@{ NFKModelLoadOptionPrecision: NFKModelPrecisionFloat32 }
														   memoryBudget:holdsNarrow error:NULL];
	XCTAssertFalse(stated.fits);
	XCTAssertEqualObjects(stated.resolvedOptions[NFKModelLoadOptionPrecision], NFKModelPrecisionFloat32);
	NFKModelMemoryEstimate *refused = [decoder estimatedMemoryForOptions:nil memoryBudget:holdsNeither error:NULL];
	XCTAssertFalse(refused.fits);
	XCTAssertEqualObjects(refused.resolvedOptions[NFKModelLoadOptionPrecision], NFKModelPrecisionFloat32);
}

- (void)testABuildLoadsAtTheFallbackAndAStatedPrecisionIsRefused
{
	NFKModelDescriptor *decoder = [self decoderFallingBack];
	NSInteger narrow = [decoder estimatedMemoryForOptions:@{ NFKModelLoadOptionPrecision: NFKModelPrecisionCheckpoint }
													error:NULL].peakByteCount;
	NFKModelCatalog *catalog = [[NFKModelCatalog alloc] init];
	[catalog addDescriptor:decoder];
	catalog.memoryBudget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:
							[NFKModelMemoryBudget leastWorkingSetHoldingByteCount:narrow]];
	NSError *error = nil;
	NFKModelBuildRequest *request = [catalog buildRequestForModelIdentifier:decoder.identifier options:nil location:nil
																	  error:&error];
	XCTAssertNotNil(request, @"%@", error);
	XCTAssertEqualObjects(request.loadOptions[NFKModelLoadOptionPrecision], NFKModelPrecisionCheckpoint);
	XCTAssertEqual(request.memoryEstimate.peakByteCount, narrow);
	XCTAssertNil([catalog buildRequestForModelIdentifier:decoder.identifier
												 options:@{ NFKModelLoadOptionPrecision: NFKModelPrecisionFloat32 }
												location:nil error:&error]);
	XCTAssertEqual(error.code, NFKModelCatalogErrorDoesNotFit);
}

- (void)testTheFallbackPrecisionRoundTripsThroughTheDictionary
{
	NFKModelMemoryModel *model = [self decoderFallingBack].memoryModel;
	XCTAssertEqualObjects(model.fallbackPrecision, NFKModelPrecisionCheckpoint);
	XCTAssertEqualObjects(model.dictionaryRepresentation[@"fallbackPrecision"], NFKModelPrecisionCheckpoint);
}

- (void)testDerivingInACatalogFindsTheDraftThere
{
	NFKModelStageFacts *draftStage = [NFKModelStageFacts stageWithIdentifier:@"decoder"
														byteCountByPrecision:@{ NFKModelPrecisionCheckpoint: @200000000 }];
	NFKModelMemoryFacts *draftFacts = [[NFKModelMemoryFacts alloc] initWithStages:@[ draftStage ] keyValueByteCountPerToken:@10000
														 boundedKeyValueByteCount:nil maximumContextLength:nil
																   vocabularySize:@151936 loadOverheadByteCount:0 basis:nil
																	   extensions:nil];
	NFKModelVariant *draftVariant = [[NFKModelVariant alloc] initWithIdentifier:@"small" displayName:nil isDefault:YES
																   registryName:nil source:nil downloadByteCount:nil
															  residentByteCount:nil peakByteCount:nil
																 parameterCount:@100000000 precision:NFKModelPrecisionBFloat16
														 minimumMemoryByteCount:nil license:nil memoryFacts:draftFacts
																	 extensions:nil];
	NFKModelDescriptor *draft = [[NFKModelDescriptor alloc] initWithIdentifier:@"test.local-draft" displayName:nil
																		family:@"test" summary:nil engine:NFKModelEnginePlugin
																  registryName:nil providerClassName:nil tasks:nil
															   inputModalities:nil outputModalities:nil inputs:nil outputs:nil
																	   options:nil variants:@[ draftVariant ] license:nil
																  requirements:nil residencies:nil standIn:NO
															 introducedVersion:nil extensions:nil];
	NFKModelDescriptor *decoder = [self decoderWithDraftOption];
	NFKModelOption *listed = [[NFKModelOption alloc] initWithKey:NFKModelLoadOptionDraftModel
															kind:NFKModelOptionKindModelReference title:@"Draft model" help:nil
													defaultValue:nil minimum:nil maximum:nil step:nil
														 choices:@[ [self choice:@"test.local-draft" title:@"Local draft"] ]
														   stage:NFKModelOptionStageLoad group:nil extensions:nil];
	NSMutableArray<NFKModelOption *> *options = [decoder.options mutableCopy];
	[options replaceObjectAtIndex:options.count - 1 withObject:listed];
	NFKModelDescriptor *listing = [[NFKModelDescriptor alloc] initWithIdentifier:decoder.identifier displayName:nil
																		 family:decoder.family summary:nil
																		 engine:decoder.engine registryName:nil
															  providerClassName:nil tasks:nil inputModalities:nil
															   outputModalities:nil inputs:nil outputs:nil options:options
																	   variants:decoder.variants license:nil
																   requirements:nil residencies:nil
																	memoryModel:decoder.memoryModel presets:nil standIn:NO
															  introducedVersion:nil extensions:nil];
	NFKModelCatalog *catalog = [[NFKModelCatalog alloc] init];
	[catalog addDescriptors:@[ draft, listing ]];
	XCTAssertNil([NFKModelCatalog.sharedCatalog descriptorWithIdentifier:@"test.local-draft"]);

	NFKModelDescriptor *derived = [listing descriptorByDerivingMemoryFiguresInCatalog:catalog];
	NFKModelOptionChoice *choice = [[derived optionWithKey:NFKModelLoadOptionDraftModel] choiceWithValue:@"test.local-draft"];
	// The model at its defaults, and the draft's weights with its own cache at 8192 positions.
	XCTAssertEqual(choice.memory.residentByteCount, (NSInteger)2820200000 + 200000000 + 81920000);
}

- (void)testDerivingLeavesTheAutomaticResidencyWithoutAFigure
{
	NFKModelDescriptor *derived = [[self mixtureOfExperts] descriptorByDerivingMemoryFigures];
	NFKModelOption *residency = [derived optionWithKey:NFKModelLoadOptionResidency];
	XCTAssertNil([residency choiceWithValue:NFKModelResidencyAutomatic].memory);
	XCTAssertEqual([residency choiceWithValue:NFKModelResidencyResident].memory.residentByteCount, 41 * NFKTestGiB);
}

- (void)testAStatedFigureWinsOverTheDerivedOne
{
	NFKModelDescriptor *decoder = [self decoderWithOverhead:0];
	NFKModelMemoryFigure *stated = [[NFKModelMemoryFigure alloc] initWithResidentByteCount:7 peakByteCount:9];
	NFKModelOptionChoice *choice = [[NFKModelOptionChoice alloc] initWithValue:NFKModelPrecisionFloat32 title:@"Float32"
																  requirements:nil memory:stated memoryByVariant:nil
																	extensions:nil];
	NFKModelOption *precision = [[NFKModelOption alloc] initWithKey:NFKModelLoadOptionPrecision kind:NFKModelOptionKindChoice
															  title:nil help:nil defaultValue:NFKModelPrecisionCheckpoint
															minimum:nil maximum:nil step:nil
															choices:@[ [self choice:NFKModelPrecisionCheckpoint title:@"Checkpoint"], choice ]
															  stage:NFKModelOptionStageLoad group:nil extensions:nil];
	NSMutableArray *options = [decoder.options mutableCopy];
	options[0] = precision;
	NFKModelDescriptor *stating = [[NFKModelDescriptor alloc] initWithIdentifier:decoder.identifier displayName:nil
																		  family:decoder.family summary:nil
																		  engine:decoder.engine registryName:nil
															   providerClassName:nil tasks:nil inputModalities:nil
																outputModalities:nil inputs:nil outputs:nil options:options
																		variants:decoder.variants license:nil
																	requirements:nil residencies:nil
																	 memoryModel:decoder.memoryModel presets:nil standIn:NO
															   introducedVersion:nil extensions:nil];
	NFKModelDescriptor *derived = [stating descriptorByDerivingMemoryFigures];
	XCTAssertEqualObjects([[derived optionWithKey:NFKModelLoadOptionPrecision] choiceWithValue:NFKModelPrecisionFloat32].memory,
						  stated);
}

#pragma mark Residency planner

- (void)testThePlannerRefusesWithTheSwiftPlannersSentences
{
	NSInteger budget = 24 * NFKTestGiB;
	NFKModelStageFootprint *moe = [[NFKModelStageFootprint alloc] initWithByteCount:41 * NFKTestGiB
																  pageableByteCount:32 * NFKTestGiB
																   widenedByteCount:nil layerByteCounts:nil];
	NSError *error = nil;
	XCTAssertNil([NFKModelResidencyPlan planForStages:@[ moe ] residency:NFKModelResidencyResident budget:29205777612
												error:&error]);
	XCTAssertEqual(error.code, NFKModelCatalogErrorDoesNotFit);
	XCTAssertEqualObjects(error.localizedDescription,
						  @"the stages need 41.0 GiB together plus a 4.0 GiB reserve, against a 27.2 GiB budget; hold them staged or paged");

	NFKModelStageFootprint *heavyExperts = [[NFKModelStageFootprint alloc] initWithByteCount:40 * NFKTestGiB
																		   pageableByteCount:10 * NFKTestGiB
																			widenedByteCount:nil layerByteCounts:nil];
	XCTAssertNil([NFKModelResidencyPlan planForStages:@[ heavyExperts ] residency:NFKModelResidencyPaged budget:budget
												error:&error]);
	XCTAssertEqualObjects(error.localizedDescription,
						  @"the largest stage needs 30.0 GiB with its routed experts paged, plus a 4.0 GiB reserve, against a 24.0 GiB budget");

	NFKModelStageFootprint *dense = [[NFKModelStageFootprint alloc] initWithByteCount:30 * NFKTestGiB pageableByteCount:0
																	 widenedByteCount:nil
																	  layerByteCounts:@[ @(10 * NFKTestGiB), @(10 * NFKTestGiB),
																						 @(8 * NFKTestGiB) ]];
	XCTAssertNil([NFKModelResidencyPlan planForStages:@[ dense ] residency:NFKModelResidencyStreamed budget:budget
												error:&error]);
	XCTAssertEqualObjects(error.localizedDescription,
						  @"stage 0 needs 22.0 GiB streamed, two layers in flight, plus a 4.0 GiB reserve, against a 24.0 GiB budget");

	XCTAssertNil([NFKModelResidencyPlan planForStages:@[ dense ] residency:NFKModelResidencyResident budget:budget
												error:&error]);
	XCTAssertEqualObjects(error.localizedDescription,
						  @"the stages need 30.0 GiB together plus a 4.0 GiB reserve, against a 24.0 GiB budget; hold them staged or streamed");
}

- (void)testARefusalAtASmallBudgetNamesThatBudgetsReserve
{
	NSInteger budget = 6 * NFKTestGiB;
	NFKModelStageFootprint *stage = [NFKModelStageFootprint footprintWithByteCount:5 * NFKTestGiB];
	NSError *error = nil;
	XCTAssertNil([NFKModelResidencyPlan planForStages:@[ stage ] residency:NFKModelResidencyResident budget:budget
												error:&error]);
	XCTAssertEqualObjects(error.localizedDescription,
						  @"the stages need 5.0 GiB together plus a 3.0 GiB reserve, against a 6.0 GiB budget; hold them staged");
	NSArray *stages = @[ [NFKModelStageFootprint footprintWithByteCount:NFKTestGiB], stage ];
	NFKModelResidencyPlan *plan = [NFKModelResidencyPlan planForStages:stages residency:NFKModelResidencyStaged
																budget:budget error:NULL];
	NSArray<NSString *> *names = @[ @"encoder", @"decoder" ];
	XCTAssertFalse([NFKModelResidencyPlan verifyEachStageLoads:stages plan:plan budget:budget names:names error:&error]);
	XCTAssertEqualObjects(error.localizedDescription, @"decoder alone needs 5.0 GiB plus a 3.0 GiB reserve, against a 6.0 GiB budget");

	NFKModelStageFootprint *moe = [[NFKModelStageFootprint alloc] initWithByteCount:8 * NFKTestGiB
																  pageableByteCount:7 * NFKTestGiB
																   widenedByteCount:nil layerByteCounts:nil];
	NFKModelResidencyPlan *paged = [NFKModelResidencyPlan planForStages:@[ moe ] residency:NFKModelResidencyAutomatic
																 budget:budget error:NULL];
	XCTAssertTrue(paged.pagesExperts);
	XCTAssertEqual(paged.expertCacheByteCount, (6 * NFKTestGiB - 3 * NFKTestGiB - NFKTestGiB) / 2,
				   @"half of what the budget leaves beside its reserve and the unpaged gigabyte");
}

- (void)testAPlannerRefusalPrintsTheBudgetAndNotTheWorkingSet
{
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:32 * NFKTestGiB];
	NFKModelStageFootprint *stage = [NFKModelStageFootprint footprintWithByteCount:30 * NFKTestGiB];
	NSError *error = nil;
	XCTAssertNil([NFKModelResidencyPlan planForStages:@[ stage ] residency:NFKModelResidencyResident
											   budget:budget.byteCount error:&error]);
	XCTAssertEqualObjects(error.localizedDescription,
						  @"the stages need 30.0 GiB together plus a 4.0 GiB reserve, against a 27.2 GiB budget; hold them staged");
	XCTAssertFalse([error.localizedDescription containsString:@"working set"]);
	XCTAssertFalse([error.localizedDescription containsString:@"32.0 GiB"]);
}

- (void)testVerifyingEachStageNamesTheStageThatDoesNotLoad
{
	NSInteger budget = 24 * NFKTestGiB;
	NSArray *stages = @[ [NFKModelStageFootprint footprintWithByteCount:2 * NFKTestGiB],
						 [NFKModelStageFootprint footprintWithByteCount:30 * NFKTestGiB] ];
	NFKModelResidencyPlan *plan = [NFKModelResidencyPlan planForStages:stages residency:NFKModelResidencyStaged
																budget:budget error:NULL];
	NSError *error = nil;
	XCTAssertFalse([NFKModelResidencyPlan verifyEachStageLoads:stages plan:plan budget:budget names:@[ @"text encoder" ]
														 error:&error]);
	XCTAssertEqualObjects(error.localizedDescription,
						  @"stage 1 alone needs 30.0 GiB plus a 4.0 GiB reserve, against a 24.0 GiB budget");
	NSArray<NSString *> *names = @[ @"text encoder", @"transformer" ];
	XCTAssertFalse([NFKModelResidencyPlan verifyEachStageLoads:stages plan:plan budget:budget names:names error:&error]);
	XCTAssertEqualObjects(error.localizedDescription,
						  @"transformer alone needs 30.0 GiB plus a 4.0 GiB reserve, against a 24.0 GiB budget");
}

- (void)testAutomaticPicksTheFirstResidencyThatFits
{
	NSInteger budget = 40 * NFKTestGiB;
	NSArray *small = @[ [NFKModelStageFootprint footprintWithByteCount:10 * NFKTestGiB],
						[NFKModelStageFootprint footprintWithByteCount:5 * NFKTestGiB] ];
	XCTAssertTrue([NFKModelResidencyPlan planForStages:small residency:NFKModelResidencyAutomatic budget:budget
												 error:NULL].holdsStagesResident);
	NFKModelResidencyPlan *unknown = [NFKModelResidencyPlan planForStages:small residency:NFKModelResidencyAutomatic
																   budget:0 error:NULL];
	XCTAssertEqualObjects(unknown.residency, NFKModelResidencyStaged);

	NFKModelStageFootprint *moe = [[NFKModelStageFootprint alloc] initWithByteCount:50 * NFKTestGiB
																  pageableByteCount:40 * NFKTestGiB
																   widenedByteCount:nil layerByteCounts:nil];
	NFKModelResidencyPlan *paged = [NFKModelResidencyPlan planForStages:@[ moe ] residency:NFKModelResidencyAutomatic
																 budget:budget error:NULL];
	XCTAssertTrue(paged.pagesExperts);
	XCTAssertEqual(paged.expertCacheByteCount, (40 * NFKTestGiB - 4 * NFKTestGiB - 10 * NFKTestGiB) / 2);
	NFKModelResidencyPlan *pagedWithoutBudget = [NFKModelResidencyPlan planForStages:@[ moe ]
																		   residency:NFKModelResidencyPaged budget:0
																			   error:NULL];
	XCTAssertEqual(pagedWithoutBudget.expertCacheByteCount, 4 * NFKTestGiB);
}

- (void)testAStreamedStageHoldsTheLayersThatFit
{
	NSMutableArray<NSNumber *> *layers = [NSMutableArray array];
	for (NSInteger index = 0; index < 10; index += 1) {
		[layers addObject:@(4 * NFKTestGiB)];
	}
	NFKModelStageFootprint *dense = [[NFKModelStageFootprint alloc] initWithByteCount:50 * NFKTestGiB pageableByteCount:0
																	 widenedByteCount:nil layerByteCounts:layers];
	XCTAssertEqual(dense.streamedMinimumByteCount, 18 * NFKTestGiB);
	NFKModelResidencyPlan *plan = [NFKModelResidencyPlan planForStages:@[ dense ] residency:NFKModelResidencyAutomatic
																budget:40 * NFKTestGiB error:NULL];
	XCTAssertTrue([plan streamsStageAtIndex:0]);
	XCTAssertEqualObjects(plan.streamedStageByteCounts[@0], @(18 * NFKTestGiB));
	XCTAssertTrue(NSEqualRanges([plan heldLayerRangeOfStageAtIndex:0 footprint:dense], NSMakeRange(0, 4)));
}

- (void)testAStreamedEstimateCountsTheBytesOutsideTheLayersAStageStates
{
	NSDictionary *streamed = @{ NFKModelLoadOptionResidency: NFKModelResidencyStreamed };
	NFKModelMemoryEstimate *stated = [self estimateOf:[self layeredStackStatingItsLayerTotal:YES] options:streamed];
	XCTAssertEqualObjects(stated.residency, NFKModelResidencyStreamed);
	XCTAssertEqual(stated.residentByteCount, 8 * NFKTestGiB, @"4 GiB outside the layers and the two in flight");
	NFKModelMemoryEstimate *unstated = [self estimateOf:[self layeredStackStatingItsLayerTotal:NO] options:streamed];
	XCTAssertEqual(unstated.residentByteCount, 4 * NFKTestGiB, @"every layer sized as the largest");
}

// 20 GiB of weights hold resident in a 27.2 GiB budget beside its 4 GiB reserve; a 4 GiB overhead does not.
// Streamed, the layers leave room for the overhead: 8 GiB outside and in flight plus the first six layers,
// 10 GiB, under the 11.2 GiB the budget leaves.
- (void)testAnAutomaticPlacementStreamsWhereTheOverheadDoesNotFitResident
{
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:32 * NFKTestGiB];
	NFKModelMemoryEstimate *light = [[self layeredStackStatingItsLayerTotal:YES overhead:0]
									 estimatedMemoryForOptions:@{} memoryBudget:budget error:NULL];
	XCTAssertEqualObjects(light.residency, NFKModelResidencyResident);
	XCTAssertTrue(light.fits);

	NFKModelMemoryEstimate *heavy = [[self layeredStackStatingItsLayerTotal:YES overhead:4 * NFKTestGiB]
									 estimatedMemoryForOptions:@{} memoryBudget:budget error:NULL];
	XCTAssertEqualObjects(heavy.requestedResidency, NFKModelResidencyAutomatic);
	XCTAssertEqualObjects(heavy.residency, NFKModelResidencyStreamed);
	XCTAssertEqual(heavy.residentByteCount, 18 * NFKTestGiB);
	XCTAssertEqual(heavy.peakByteCount, 22 * NFKTestGiB);
	XCTAssertTrue(heavy.fits, @"%@", heavy.reason);
}

// An explicit residency is not exchanged for another, and its plan holds the overhead too: resident is
// refused with its overhead, and streamed holds what automatic holds, the room a load built from the
// automatic estimate's residency plans.
- (void)testAnExplicitResidencyKeepsItsPlacementAndHoldsTheOverheadBesideIt
{
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:32 * NFKTestGiB];
	NFKModelDescriptor *heavy = [self layeredStackStatingItsLayerTotal:YES overhead:4 * NFKTestGiB];
	NFKModelMemoryEstimate *resident = [heavy estimatedMemoryForOptions:@{ NFKModelLoadOptionResidency: NFKModelResidencyResident }
														   memoryBudget:budget error:NULL];
	XCTAssertEqualObjects(resident.residency, NFKModelResidencyResident);
	XCTAssertEqual(resident.peakByteCount, 24 * NFKTestGiB);
	XCTAssertFalse(resident.fits);
	NFKModelMemoryEstimate *streamed = [heavy estimatedMemoryForOptions:@{ NFKModelLoadOptionResidency: NFKModelResidencyStreamed }
														   memoryBudget:budget error:NULL];
	XCTAssertEqualObjects(streamed.residency, NFKModelResidencyStreamed);
	XCTAssertEqual(streamed.residentByteCount, 18 * NFKTestGiB);
	XCTAssertTrue(streamed.fits, @"%@", streamed.reason);
}

// The plan a loader makes from the same stages, budget, and overhead is the plan the estimate states.
- (void)testAnEstimateStatesThePlanOfItsStagesWithItsOverhead
{
	NSMutableArray<NSNumber *> *layers = [NSMutableArray arrayWithArray:@[ @(2 * NFKTestGiB), @(2 * NFKTestGiB) ]];
	for (NSInteger index = 2; index < 10; index += 1) {
		[layers addObject:@(3 * NFKTestGiB / 2)];
	}
	NFKModelStageFootprint *stage = [[NFKModelStageFootprint alloc] initWithByteCount:20 * NFKTestGiB pageableByteCount:0
																	 widenedByteCount:nil layerByteCounts:layers];
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:32 * NFKTestGiB];
	NFKModelDescriptor *heavy = [self layeredStackStatingItsLayerTotal:YES overhead:4 * NFKTestGiB];
	for (NSString *residency in @[ NFKModelResidencyAutomatic, NFKModelResidencyStreamed ]) {
		NFKModelMemoryEstimate *estimate = [heavy estimatedMemoryForOptions:@{ NFKModelLoadOptionResidency: residency }
															   memoryBudget:budget error:NULL];
		NFKModelResidencyPlan *plan = [NFKModelResidencyPlan planForStages:@[ stage ] residency:residency
																	budget:budget.byteCount overhead:4 * NFKTestGiB
																	 error:NULL];
		XCTAssertEqualObjects(plan.residency, estimate.residency, @"%@", residency);
		NSRange held = [plan heldLayerRangeOfStageAtIndex:0 footprint:stage];
		NSInteger bytes = stage.streamedMinimumByteCount;
		for (NSUInteger layer = held.location; layer < NSMaxRange(held); layer += 1) {
			bytes += layers[layer].integerValue;
		}
		XCTAssertEqual(MIN(bytes, stage.byteCount), estimate.residentByteCount, @"%@", residency);
	}
	XCTAssertEqualObjects([NFKModelResidencyPlan planForStages:@[ stage ] residency:NFKModelResidencyAutomatic
														budget:budget.byteCount error:NULL].residency,
						  NFKModelResidencyResident, @"without the overhead the stage holds resident");
}

// 41 GiB hold resident in a 54.4 GiB budget beside its 4 GiB reserve; a 10 GiB overhead does not, so the
// experts page, and the cache takes half of what the 9 GiB unpaged, the reserve, and the overhead leave.
- (void)testAnAutomaticPlacementPagesWhereTheOverheadDoesNotFitResident
{
	NFKModelMemoryBudget *budget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:64 * NFKTestGiB];
	NFKModelMemoryEstimate *estimate = [[self mixtureOfExpertsWithOverhead:10 * NFKTestGiB]
										estimatedMemoryForOptions:@{} memoryBudget:budget error:NULL];
	XCTAssertEqualObjects(estimate.residency, NFKModelResidencyPaged);
	NSInteger cache = (budget.byteCount - budget.reserveByteCount - 9 * NFKTestGiB - 10 * NFKTestGiB) / 2;
	XCTAssertEqualObjects(estimate.components[NFKModelMemoryComponentExpertCache], @(cache));
	XCTAssertEqual(estimate.peakByteCount, 9 * NFKTestGiB + cache + 10 * NFKTestGiB);
	XCTAssertTrue(estimate.fits, @"%@", estimate.reason);
}

- (void)testAStageWidensWhereTheWiderPrecisionFits
{
	NSArray *stages = @[ [[NFKModelStageFootprint alloc] initWithByteCount:10 * NFKTestGiB pageableByteCount:0
														  widenedByteCount:@(20 * NFKTestGiB) layerByteCounts:nil],
						 [NFKModelStageFootprint footprintWithByteCount:5 * NFKTestGiB] ];
	NFKModelResidencyPlan *roomy = [NFKModelResidencyPlan planForStages:stages residency:NFKModelResidencyResident
																 budget:40 * NFKTestGiB error:NULL];
	XCTAssertTrue([roomy widensStageAtIndex:0]);
	NFKModelResidencyPlan *tight = [NFKModelResidencyPlan planForStages:stages residency:NFKModelResidencyResident
																 budget:25 * NFKTestGiB error:NULL];
	XCTAssertFalse([tight widensStageAtIndex:0]);
	NFKModelResidencyPlan *unknown = [NFKModelResidencyPlan planForStages:stages residency:NFKModelResidencyStaged
																   budget:0 error:NULL];
	XCTAssertEqual(unknown.widenedStageIndexes.count, 0u);
}


#pragma mark Adapters

- (void)testAMemoryModelRoundTripsItsAdaptersFields
{
	NSDictionary *dictionary = @{ @"precision": @"precision", @"adapters": NFKModelLoadOptionAdapters,
								  @"adapterStage": @"unet" };
	NFKModelMemoryModel *model = [NFKModelMemoryModel memoryModelWithDictionary:dictionary error:NULL];
	XCTAssertEqualObjects(model.adaptersOptionKey, NFKModelLoadOptionAdapters);
	XCTAssertEqualObjects(model.adapterStage, @"unet");
	XCTAssertEqualObjects(model.dictionaryRepresentation, dictionary);
	XCTAssertEqualObjects(model.optionKeys, (@[ @"precision", NFKModelLoadOptionAdapters ]));
}

// A safetensors file of float32 zeros, one tensor per shape.
- (NSString *)adapterFileWithShapes:(NSArray<NSArray<NSNumber *> *> *)shapes
{
	NSMutableDictionary *header = [NSMutableDictionary dictionary];
	NSUInteger offset = 0;
	for (NSUInteger index = 0; index < shapes.count; index += 1) {
		NSUInteger elements = 1;
		for (NSNumber *dimension in shapes[index]) {
			elements *= dimension.unsignedIntegerValue;
		}
		NSString *name = [NSString stringWithFormat:@"lora_unet_block_%lu.lora_down.weight", (unsigned long)index];
		header[name] = @{ @"dtype": @"F32", @"shape": shapes[index], @"data_offsets": @[ @(offset), @(offset + elements * 4) ] };
		offset += elements * 4;
	}
	NSData *json = [NSJSONSerialization dataWithJSONObject:header options:0 error:NULL];
	uint64_t length = CFSwapInt64HostToLittle(json.length);
	NSMutableData *data = [NSMutableData dataWithBytes:&length length:8];
	[data appendData:json];
	[data increaseLengthBy:offset];
	NSString *directory = [NSTemporaryDirectory() stringByAppendingPathComponent:
						   [@"NFKModelMemoryTests-" stringByAppendingString:NSUUID.UUID.UUIDString]];
	[NSFileManager.defaultManager createDirectoryAtPath:directory withIntermediateDirectories:YES attributes:nil error:NULL];
	NSString *path = [directory stringByAppendingPathComponent:@"style.safetensors"];
	XCTAssertTrue([data writeToFile:path atomically:YES]);
	return path;
}

// A text encoder of 1,000,000 bytes and a UNet of 4,000,000 bytes stored at bfloat16, whose adapters run
// beside the UNet.
- (NFKModelDescriptor *)diffusionModelWithAdapterStage:(nullable NSString *)adapterStage
{
	NFKModelStageFacts *encoder = [[NFKModelStageFacts alloc] initWithIdentifier:@"text_encoder" title:nil
															byteCountByPrecision:@{ NFKModelPrecisionCheckpoint: @1000000 }
														 quantizableElementCount:0 pageableByteCountByPrecision:nil layerCount:0
												largestLayerByteCountByPrecision:nil layerByteCountByPrecision:nil
																widenedPrecision:nil extensions:nil];
	NFKModelStageFacts *unet = [[NFKModelStageFacts alloc] initWithIdentifier:@"unet" title:nil
														 byteCountByPrecision:@{ NFKModelPrecisionCheckpoint: @4000000 }
													  quantizableElementCount:0 pageableByteCountByPrecision:nil layerCount:0
											 largestLayerByteCountByPrecision:nil layerByteCountByPrecision:nil
															 widenedPrecision:nil extensions:nil];
	NFKModelStageFacts *decoder = [[NFKModelStageFacts alloc] initWithIdentifier:@"vae" title:nil
															byteCountByPrecision:@{ NFKModelPrecisionCheckpoint: @500000 }
														 quantizableElementCount:0 pageableByteCountByPrecision:nil layerCount:0
												largestLayerByteCountByPrecision:nil layerByteCountByPrecision:nil
																widenedPrecision:nil extensions:nil];
	NFKModelMemoryFacts *facts = [[NFKModelMemoryFacts alloc] initWithStages:@[ encoder, unet, decoder ]
												   keyValueByteCountPerToken:nil boundedKeyValueByteCount:nil
														maximumContextLength:nil vocabularySize:nil loadOverheadByteCount:0
																	   basis:nil extensions:nil];
	NFKModelVariant *variant = [[NFKModelVariant alloc] initWithIdentifier:@"base" displayName:nil isDefault:YES
															  registryName:nil source:nil downloadByteCount:nil
														 residentByteCount:nil peakByteCount:nil parameterCount:nil
																 precision:NFKModelPrecisionBFloat16 minimumMemoryByteCount:nil
																   license:nil memoryFacts:facts extensions:nil];
	NSArray<NFKModelOption *> *options = @[
		[self loadOptionWithKey:NFKModelLoadOptionPrecision kind:NFKModelOptionKindChoice title:@"Precision"
				   defaultValue:NFKModelPrecisionCheckpoint
						choices:@[ [self choice:NFKModelPrecisionCheckpoint title:@"Checkpoint"],
								   [self choice:NFKModelPrecisionFloat32 title:@"Float32"] ]
						minimum:nil maximum:nil step:nil],
		[self loadOptionWithKey:NFKModelLoadOptionAdapters kind:NFKModelOptionKindJSON title:@"Adapters" defaultValue:@[]
						choices:nil minimum:nil maximum:nil step:nil],
	];
	NFKModelMemoryModel *model = [[NFKModelMemoryModel alloc] initWithPrecisionOptionKey:NFKModelLoadOptionPrecision
															   quantizationBitsOptionKey:nil quantizationGroupSizeOptionKey:nil
																  contextLengthOptionKey:nil cacheBitsOptionKey:nil
																 cacheGroupSizeOptionKey:nil draftOptionKey:nil
																	  draftBitsOptionKey:nil residencyOptionKey:nil
																	   adaptersOptionKey:NFKModelLoadOptionAdapters
																			  cacheStage:nil draftStage:nil
																			adapterStage:adapterStage stagePrecisions:nil
																			  extensions:nil];
	return [[NFKModelDescriptor alloc] initWithIdentifier:@"test.diffusion" displayName:nil family:@"test" summary:nil
												   engine:NFKModelEnginePlugin registryName:nil providerClassName:nil
													tasks:nil inputModalities:nil outputModalities:nil inputs:nil outputs:nil
												  options:options variants:@[ variant ] license:nil requirements:nil
											  residencies:@[ NFKModelResidencyResident ] memoryModel:model presets:nil
												  standIn:NO introducedVersion:nil extensions:nil];
}

- (void)testAdaptersAddTheirElementsAtTheAdapterStagesPrecision
{
	NFKModelDescriptor *model = [self diffusionModelWithAdapterStage:@"unet"];
	NSString *path = [self adapterFileWithShapes:@[ @[ @8, @768 ], @[ @320, @8 ] ]];
	NSInteger elements = 8 * 768 + 320 * 8;
	NFKModelMemoryEstimate *bare = [self estimateOf:model options:@{}];
	XCTAssertEqualObjects(bare.components[NFKModelMemoryComponentAdapters], @0);
	NSArray *adapters = @[ @{ NFKModelAdapterPath: path, NFKModelAdapterStrength: @0.8 } ];
	NFKModelMemoryEstimate *checkpoint = [self estimateOf:model options:@{ NFKModelLoadOptionAdapters: adapters }];
	XCTAssertEqual(checkpoint.residentByteCount - bare.residentByteCount, elements * 2);
	XCTAssertEqual(checkpoint.peakByteCount - bare.peakByteCount, elements * 2);
	XCTAssertEqualObjects(checkpoint.components[NFKModelMemoryComponentAdapters], @(elements * 2));
	XCTAssertEqualObjects(checkpoint.stageByteCounts[@"unet"], @(4000000 + elements * 2));
	XCTAssertEqualObjects(checkpoint.stageByteCounts[@"vae"], @500000);
	NSArray *twice = [adapters arrayByAddingObjectsFromArray:adapters];
	NFKModelMemoryEstimate *wide = [self estimateOf:model options:@{ NFKModelLoadOptionAdapters: twice,
																	 NFKModelLoadOptionPrecision: NFKModelPrecisionFloat32 }];
	XCTAssertEqualObjects(wide.components[NFKModelMemoryComponentAdapters], @(2 * elements * 4));
}

- (void)testAdaptersRunBesideTheLastStageWithoutAnAdapterStage
{
	NFKModelDescriptor *model = [self diffusionModelWithAdapterStage:nil];
	NSString *path = [self adapterFileWithShapes:@[ @[ @4, @100 ] ]];
	NFKModelMemoryEstimate *estimate = [self estimateOf:model options:@{ NFKModelLoadOptionAdapters: @[ @{ NFKModelAdapterPath: path } ] }];
	XCTAssertEqualObjects(estimate.stageByteCounts[@"vae"], @(500000 + 400 * 2));
}

- (void)testAnUnreadableAdapterFailsTheEstimateAsAnInvalidOption
{
	NFKModelDescriptor *model = [self diffusionModelWithAdapterStage:@"unet"];
	NSString *missing = [NSTemporaryDirectory() stringByAppendingPathComponent:
						 [NSUUID.UUID.UUIDString stringByAppendingString:@".safetensors"]];
	NSError *error = nil;
	XCTAssertNil([model estimatedMemoryForOptions:@{ NFKModelLoadOptionAdapters: @[ @{ NFKModelAdapterPath: missing } ] }
											error:&error]);
	XCTAssertEqualObjects(error.domain, NFKModelCatalogErrorDomain);
	XCTAssertEqual(error.code, NFKModelCatalogErrorInvalidOptions);
	NFKModelOptionProblem *problem = [error.userInfo[NFKModelOptionProblemsKey] firstObject];
	XCTAssertEqualObjects(problem.code, NFKModelOptionProblemMissingFile);
	NSString *notSafetensors = [NSTemporaryDirectory() stringByAppendingPathComponent:
								[NSUUID.UUID.UUIDString stringByAppendingString:@".safetensors"]];
	XCTAssertTrue([[NSData dataWithBytes:"not a header" length:12] writeToFile:notSafetensors atomically:YES]);
	XCTAssertNil([model estimatedMemoryForOptions:@{ NFKModelLoadOptionAdapters: @[ @{ NFKModelAdapterPath: notSafetensors } ] }
											error:&error]);
	XCTAssertEqual(error.code, NFKModelCatalogErrorInvalidOptions);
}

- (void)testTheAdaptersOptionIsNotAChoiceTheConstraintsVary
{
	NFKModelDescriptor *model = [self diffusionModelWithAdapterStage:@"unet"];
	NFKModelMemoryConstraints *constraints = [model constraintsForMemoryBudget:[NFKModelMemoryBudget
																			   budgetWithWorkingSetByteCount:16 * NFKTestGiB]];
	XCTAssertNotNil([constraints constraintForOptionKey:NFKModelLoadOptionPrecision]);
	XCTAssertNil([constraints constraintForOptionKey:NFKModelLoadOptionAdapters]);
}

@end
