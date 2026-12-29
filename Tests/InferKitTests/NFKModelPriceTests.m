//
//  NFKModelPriceTests.m
//  InferKitTests
//
//  What a run's token counts come to at a price, the prices read on the providers' pages, and the ones a
//  model list carries.
//

#import <XCTest/XCTest.h>
#import <InferKit/InferKit.h>
#import "../../Sources/InferKit/NFKPublishedPrices.h"

@interface NFKModelPriceTests : XCTestCase
@end

@implementation NFKModelPriceTests

- (NSDecimalNumber *)decimal:(NSString *)text
{
	return [NSDecimalNumber decimalNumberWithString:text locale:[NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"]];
}

- (NSDate *)day:(NSString *)day
{
	NSISO8601DateFormatter *formatter = [[NSISO8601DateFormatter alloc] init];
	formatter.formatOptions = NSISO8601DateFormatWithFullDate;
	return [formatter dateFromString:day];
}

/*! A dollar for input, a tenth of it for cached, 1.25 and 2 for the writes, and 5 for output. */
- (NFKModelPrice *)price
{
	NFKModelPrice *price = [NFKModelPrice priceWithInputPrice:[self decimal:@"1"] outputPrice:[self decimal:@"5"]];
	price.cachedInputPrice = [self decimal:@"0.1"];
	price.cacheWritePrice = [self decimal:@"1.25"];
	price.longCacheWritePrice = [self decimal:@"2"];
	return price;
}

#pragma mark Cost

- (void)testEveryKindOfTokenIsChargedAtItsOwnPriceOnce
{
	NSDictionary *cost = [[self price] costForUsage:@{ NFKUsageInputTokens: @12000, NFKUsageCachedTokens: @4000, NFKUsageCacheWriteTokens: @7000,
													   NFKUsageLongCacheWriteTokens: @4000, NFKUsageOutputTokens: @500,
													   NFKUsageReasoningTokens: @200 }];
	// 1,000 at 1, 4,000 at 0.1, 3,000 at 1.25, 4,000 at 2, and 500 at 5.
	XCTAssertEqualObjects(cost[NFKCostAmount], [self decimal:@"0.01565"]);
	XCTAssertEqualObjects(cost[NFKCostCurrency], @"USD");
	XCTAssertEqualObjects(cost[NFKCostBasis], NFKCostBasisEstimated);
	XCTAssertNil(cost[NFKCostIsPartial]);
}

- (void)testAPriceTheProviderDoesNotStateFallsBackToTheNextOne
{
	NFKModelPrice *price = [NFKModelPrice priceWithInputPrice:[self decimal:@"1"] outputPrice:[self decimal:@"5"]];
	NSDictionary *usage = @{ NFKUsageInputTokens: @1000000, NFKUsageCachedTokens: @400000, NFKUsageCacheWriteTokens: @300000,
							 NFKUsageLongCacheWriteTokens: @300000, NFKUsageOutputTokens: @0 };
	XCTAssertEqualObjects([price costForUsage:usage][NFKCostAmount], [self decimal:@"1"]);
	price.cacheWritePrice = [self decimal:@"2"];
	XCTAssertEqualObjects([price costForUsage:usage][NFKCostAmount], [self decimal:@"1.3"], @"the longer writes take the write price");
}

- (void)testALongPromptMovesTheWholeRunToItsPrice
{
	NFKModelPrice *price = [self price];
	price.longPromptThreshold = @200000;
	price.longPromptPrice = [NFKModelPrice priceWithInputPrice:[self decimal:@"2"] outputPrice:[self decimal:@"7.5"]];
	XCTAssertEqualObjects(([price costForUsage:@{ NFKUsageInputTokens: @200000, NFKUsageOutputTokens: @1000 }][NFKCostAmount]), [self decimal:@"0.205"]);
	XCTAssertEqualObjects(([price costForUsage:@{ NFKUsageInputTokens: @200001, NFKUsageOutputTokens: @1000 }][NFKCostAmount]), [self decimal:@"0.407502"]);
}

- (void)testCountsThatMissAPartMakeAPartialCostOrNone
{
	XCTAssertNil([[self price] costForUsage:nil]);
	XCTAssertNil([[self price] costForUsage:@{}]);
	XCTAssertNil([[self price] costForUsage:@{ NFKUsageReasoningTokens: @5 }]);
	XCTAssertNil(([[[NFKModelPrice alloc] init] costForUsage:@{ NFKUsageInputTokens: @5, NFKUsageOutputTokens: @5 }]));
	NSDictionary *inputAlone = [[self price] costForUsage:@{ NFKUsageInputTokens: @1000 }];
	XCTAssertEqualObjects(inputAlone[NFKCostAmount], [self decimal:@"0.001"]);
	XCTAssertEqualObjects(inputAlone[NFKCostIsPartial], @YES);
}

- (void)testCountsThatContradictEachOtherNeverChargeATokenTwice
{
	NSDictionary *usage = @{ NFKUsageInputTokens: @1000, NFKUsageCachedTokens: @900, NFKUsageCacheWriteTokens: @900,
							 NFKUsageLongCacheWriteTokens: @5000, NFKUsageOutputTokens: @(-3) };
	// 900 cached at 0.1 and the other 100 written at 2.
	XCTAssertEqualObjects([[self price] costForUsage:usage][NFKCostAmount], [self decimal:@"0.00029"]);
}

- (void)testACopyKeepsEveryPrice
{
	NFKModelPrice *price = [NFKModelPrice publishedPriceForModelName:@"claude-haiku-5-5" provider:NFKRemoteProvider.anthropic];
	NFKModelPrice *copy = [price copy];
	for (NSString *key in @[ @"currency", @"inputPrice", @"cachedInputPrice", @"cacheWritePrice", @"longCacheWritePrice", @"outputPrice",
							 @"longPromptThreshold", @"longPromptPrice.outputPrice", @"sourceURL", @"readDate" ]) {
		XCTAssertNotNil([price valueForKeyPath:key], @"%@", key);
		XCTAssertEqualObjects([copy valueForKeyPath:key], [price valueForKeyPath:key], @"%@", key);
	}
}

#pragma mark Published prices

- (void)testAPublishedPriceNamesItsPageAndItsDay
{
	NFKModelPrice *price = [NFKModelPrice publishedPriceForModelName:@"claude-opus-5-6" provider:NFKRemoteProvider.anthropic];
	XCTAssertEqualObjects(price.inputPrice, [self decimal:@"4"]);
	XCTAssertEqualObjects(price.cachedInputPrice, [self decimal:@"0.2"]);
	XCTAssertEqualObjects(price.cacheWritePrice, [self decimal:@"5"]);
	XCTAssertEqualObjects(price.longCacheWritePrice, [self decimal:@"8"]);
	XCTAssertEqualObjects(price.outputPrice, [self decimal:@"20"]);
	XCTAssertEqualObjects(price.sourceURL.host, @"platform.claude.com");
	XCTAssertNotNil(price.readDate);
}

- (void)testAReleaseDayAndAPathPrefixReadAsTheModel
{
	NFKModelPrice *haiku = [NFKModelPrice publishedPriceForModelName:@"claude-haiku-4-5-20251001" provider:NFKRemoteProvider.anthropic];
	XCTAssertEqualObjects(haiku.inputPrice, [self decimal:@"1"]);
	NFKModelPrice *mini = [NFKModelPrice publishedPriceForModelName:@"gpt-4o-mini-2024-07-18" provider:NFKRemoteProvider.openAI];
	XCTAssertEqualObjects(mini.inputPrice, [self decimal:@"0.15"]);
	XCTAssertNotNil([NFKModelPrice publishedPriceForModelName:@"models/gemini-4-neon" provider:NFKRemoteProvider.googleGemini]);
}

- (void)testAModelWithoutAPublishedPriceHasNone
{
	XCTAssertNil([NFKModelPrice publishedPriceForModelName:@"gpt-image-2" provider:NFKRemoteProvider.openAI]);
	XCTAssertNil([NFKModelPrice publishedPriceForModelName:@"gpt-4o-2024-05-13" provider:NFKRemoteProvider.openAI],
				 @"its price is not the undated name's");
	XCTAssertNil([NFKModelPrice publishedPriceForModelName:@"claude-opus-5-6" provider:NFKRemoteProvider.openAI]);
	XCTAssertNil([NFKModelPrice publishedPriceForModelName:@"llama3.2" provider:NFKRemoteProvider.ollama]);
	XCTAssertNil([NFKModelPrice publishedPriceForModelName:@"" provider:NFKRemoteProvider.openAI]);
}

- (void)testAnAnnouncedPriceHoldsFromItsFirstDay
{
	NFKModelPrice *before = [NFKModelPrice publishedPriceForModelName:@"gemini-3.8-flash" provider:NFKRemoteProvider.googleGemini
																 date:[self day:@"2026-12-31"]];
	NFKModelPrice *from = [NFKModelPrice publishedPriceForModelName:@"gemini-3.8-flash" provider:NFKRemoteProvider.googleGemini
															   date:[self day:@"2027-01-01"]];
	XCTAssertEqualObjects(before.outputPrice, [self decimal:@"3.75"]);
	XCTAssertEqualObjects(from.outputPrice, [self decimal:@"7.5"]);
}

- (void)testEveryEntryOfTheTableReadsAndIsInOrder
{
	size_t lists = 0;
	const NFKPublishedPriceList *list = NFKPublishedPriceLists(&lists);
	XCTAssertGreaterThan(lists, 0u);
	for (size_t at = 0; at < lists; at++, list++) {
		NFKRemoteProvider *provider = [NFKRemoteProvider providerWithIdentifier:@(list->provider)];
		XCTAssertNotNil(provider, @"%s", list->provider);
		XCTAssertNotNil([self day:@(list->readDay)], @"%s", list->provider);
		NSMutableDictionary<NSString *, NSString *> *firstDays = [NSMutableDictionary dictionary];
		for (size_t index = 0; index < list->count; index++) {
			const NFKPublishedPrice *entry = &list->prices[index];
			NSString *name = @(entry->model), *firstDay = entry->firstDay != NULL ? @(entry->firstDay) : @"0000-00-00";
			XCTAssertTrue(firstDays[name] == nil || [firstDays[name] compare:firstDay] == NSOrderedAscending, @"%@ is listed twice or out of order", name);
			firstDays[name] = firstDay;
			if (entry->rates.output == NULL) {
				continue;
			}
			NSDate *day = entry->firstDay != NULL ? [self day:firstDay] : [self day:@(list->readDay)];
			NFKModelPrice *price = [NFKModelPrice publishedPriceForModelName:name provider:provider date:day];
			XCTAssertEqual([price.inputPrice compare:NSDecimalNumber.zero], NSOrderedDescending, @"%@", name);
			XCTAssertEqual([price.outputPrice compare:price.inputPrice], NSOrderedDescending, @"%@: output costs more than input", name);
			if (price.cachedInputPrice != nil) {
				XCTAssertEqual([price.cachedInputPrice compare:price.inputPrice], NSOrderedAscending, @"%@: a cached token costs less", name);
			}
			if (price.cacheWritePrice != nil) {
				XCTAssertEqual([price.cacheWritePrice compare:price.inputPrice], NSOrderedDescending, @"%@: a written token costs more", name);
				XCTAssertEqual([price.longCacheWritePrice compare:price.cacheWritePrice], NSOrderedDescending, @"%@", name);
			}
			XCTAssertEqual(price.longPromptPrice != nil, entry->longPromptThreshold > 0, @"%@", name);
			if (price.longPromptPrice != nil) {
				XCTAssertEqual([price.longPromptPrice.inputPrice compare:price.inputPrice], NSOrderedDescending, @"%@", name);
				XCTAssertEqual([price.longPromptPrice.outputPrice compare:price.outputPrice], NSOrderedDescending, @"%@", name);
			}
		}
	}
}

#pragma mark Model lists

- (nullable NFKModelPrice *)listedPrice:(NSDictionary *)pricing
{
	return [NFKRemoteModel modelWithEntry:@{ @"id": @"m", @"pricing": pricing }].price;
}

- (void)testOpenRoutersListCarriesAPricePerToken
{
	NFKModelPrice *price = [self listedPrice:@{ @"prompt": @"0.000008", @"completion": @"0.00004", @"input_cache_read": @"0.0000004",
												@"input_cache_write": @"0.00001",
												@"overrides": @[ @{ @"min_prompt_tokens": @272000, @"prompt": @"0.000016", @"completion": @"0.00006" } ] }];
	XCTAssertEqualObjects(price.inputPrice, [self decimal:@"8"]);
	XCTAssertEqualObjects(price.cachedInputPrice, [self decimal:@"0.4"]);
	XCTAssertEqualObjects(price.cacheWritePrice, [self decimal:@"10"]);
	XCTAssertEqualObjects(price.outputPrice, [self decimal:@"40"]);
	XCTAssertEqualObjects(price.longPromptThreshold, @272000);
	XCTAssertEqualObjects(price.longPromptPrice.inputPrice, [self decimal:@"16"]);
	XCTAssertEqualObjects(price.longPromptPrice.cacheWritePrice, [self decimal:@"10"], @"a price the override leaves out stays");
	XCTAssertNil(price.longPromptPrice.longPromptPrice);
}

- (void)testAFreeModelCostsZeroAndARoutedOneHasNoPrice
{
	NFKModelPrice *free = [self listedPrice:@{ @"prompt": @"0", @"completion": @"0" }];
	XCTAssertEqualObjects(([free costForUsage:@{ NFKUsageInputTokens: @900, NFKUsageOutputTokens: @90 }][NFKCostAmount]), NSDecimalNumber.zero);
	XCTAssertNil(([self listedPrice:@{ @"prompt": @"-1", @"completion": @"-1" }]), @"OpenRouter's router models list -1");
	XCTAssertNil(([self listedPrice:@{ @"input": @0.27, @"output": @1.1 }]), @"another service's shape");
	XCTAssertNil(([NFKRemoteModel modelWithEntry:@{ @"id": @"m", @"pricing": @"free" }].price));
	XCTAssertNil([NFKRemoteModel modelWithEntry:@{ @"id": @"m" }].price);
}

@end
