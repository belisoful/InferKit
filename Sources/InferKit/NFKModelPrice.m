//
//  NFKModelPrice.m
//  InferKit
//
//  Introduced in InferKit 0.4.0.
//

#import <InferKit/NFKModelPrice.h>
#import <InferKit/NFKInferenceKeys.h>
#import <InferKit/NFKRemoteProvider.h>
#import "NFKModelPricePrivate.h"
#import "NFKPublishedPrices.h"
#import "NFKRunCost.h"

static NSDecimalNumber * _Nullable NFKPriceFromText(id _Nullable text)
{
	if (![text isKindOfClass:NSString.class] || [text length] == 0) {
		return nil;
	}
	NSDecimalNumber *price = [NSDecimalNumber decimalNumberWithString:text locale:[NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"]];
	BOOL isPrice = ![price isEqual:NSDecimalNumber.notANumber] && [price compare:NSDecimalNumber.zero] != NSOrderedAscending;
	return isPrice ? price : nil;
}

static NSDate * _Nullable NFKPriceDay(const char * _Nullable day)
{
	if (day == NULL) {
		return nil;
	}
	NSISO8601DateFormatter *formatter = [[NSISO8601DateFormatter alloc] init];
	formatter.formatOptions = NSISO8601DateFormatWithFullDate;
	return [formatter dateFromString:@(day)];
}

static long long NFKPriceCount(id _Nullable value)
{
	return [value isKindOfClass:NSNumber.class] ? MAX([value longLongValue], 0) : 0;
}

/*! The last entry of that name whose first day has come, since a model's entries stand in the order of their days. */
static const NFKPublishedPrice * _Nullable NFKPriceEntry(const NFKPublishedPriceList *list, NSString *name, NSDate *date)
{
	const NFKPublishedPrice *found = NULL;
	for (size_t index = 0; index < list->count; index++) {
		const NFKPublishedPrice *entry = &list->prices[index];
		if (![name isEqualToString:@(entry->model)]) {
			continue;
		}
		NSDate *firstDay = NFKPriceDay(entry->firstDay);
		if (firstDay == nil || [firstDay compare:date] != NSOrderedDescending) {
			found = entry;
		}
	}
	return found;
}

@implementation NFKModelPrice

- (instancetype)init
{
	self = [super init];
	if (self != nil) {
		_currency = @"USD";
	}
	return self;
}

+ (instancetype)priceWithInputPrice:(NSDecimalNumber *)inputPrice outputPrice:(NSDecimalNumber *)outputPrice
{
	NFKModelPrice *price = [[self alloc] init];
	price.inputPrice = inputPrice;
	price.outputPrice = outputPrice;
	return price;
}

- (id)copyWithZone:(NSZone *)zone
{
	NFKModelPrice *copy = [[self.class allocWithZone:zone] init];
	copy.currency = self.currency;
	copy.inputPrice = self.inputPrice;
	copy.cachedInputPrice = self.cachedInputPrice;
	copy.cacheWritePrice = self.cacheWritePrice;
	copy.longCacheWritePrice = self.longCacheWritePrice;
	copy.outputPrice = self.outputPrice;
	copy.longPromptThreshold = self.longPromptThreshold;
	copy.longPromptPrice = self.longPromptPrice;
	copy.sourceURL = self.sourceURL;
	copy.readDate = self.readDate;
	return copy;
}

- (NSString *)description
{
	return [NSString stringWithFormat:@"<%@: %p input %@, output %@ %@ a million tokens>", self.class, self,
			self.inputPrice, self.outputPrice, self.currency];
}

#pragma mark Published prices

+ (instancetype)publishedPriceForModelName:(NSString *)modelName provider:(NFKRemoteProvider *)provider
{
	return [self publishedPriceForModelName:modelName provider:provider date:NSDate.date];
}

+ (instancetype)publishedPriceForModelName:(NSString *)modelName provider:(NFKRemoteProvider *)provider date:(NSDate *)date
{
	const NFKPublishedPriceList *list = NFKPublishedPriceListForProvider(provider.identifier);
	if (list == NULL || modelName.length == 0) {
		return nil;
	}
	NSString *name = [modelName hasPrefix:@"models/"] ? [modelName substringFromIndex:7] : modelName;
	const NFKPublishedPrice *entry = NFKPriceEntry(list, name, date) ?: NFKPriceEntry(list, [self nameWithoutReleaseDay:name], date);
	return entry != NULL && entry->rates.output != NULL ? [self priceWithEntry:entry ofList:list] : nil;
}

+ (NSString *)nameWithoutReleaseDay:(NSString *)name
{
	NSRange day = [name rangeOfString:@"-(\\d{8}|\\d{4}-\\d{2}-\\d{2})$" options:NSRegularExpressionSearch];
	return day.location == NSNotFound ? name : [name substringToIndex:day.location];
}

+ (instancetype)priceWithEntry:(const NFKPublishedPrice *)entry ofList:(const NFKPublishedPriceList *)list
{
	NFKModelPrice *price = [self priceWithRates:&entry->rates];
	if (entry->longPromptThreshold > 0) {
		price.longPromptThreshold = @(entry->longPromptThreshold);
		price.longPromptPrice = [self priceWithRates:&entry->longRates];
	}
	price.sourceURL = [NSURL URLWithString:@(list->source)];
	price.readDate = NFKPriceDay(list->readDay);
	return price;
}

+ (instancetype)priceWithRates:(const NFKPublishedRates *)rates
{
	NFKModelPrice *price = [[self alloc] init];
	price.inputPrice = NFKPriceFromText(@(rates->input));
	price.cachedInputPrice = rates->cached != NULL ? NFKPriceFromText(@(rates->cached)) : nil;
	price.cacheWritePrice = rates->cacheWrite != NULL ? NFKPriceFromText(@(rates->cacheWrite)) : nil;
	price.longCacheWritePrice = rates->longCacheWrite != NULL ? NFKPriceFromText(@(rates->longCacheWrite)) : nil;
	price.outputPrice = NFKPriceFromText(@(rates->output));
	return price;
}

#pragma mark Cost

- (NSDictionary<NSString *, id> *)costForUsage:(NSDictionary<NSString *, NSNumber *> *)usage
{
	long long input = NFKPriceCount(usage[NFKUsageInputTokens]);
	if (self.longPromptPrice != nil && self.longPromptThreshold != nil && input > self.longPromptThreshold.longLongValue) {
		return [self.longPromptPrice costForUsage:usage];
	}
	BOOL countsInput = [usage[NFKUsageInputTokens] isKindOfClass:NSNumber.class] && self.inputPrice != nil;
	BOOL countsOutput = [usage[NFKUsageOutputTokens] isKindOfClass:NSNumber.class] && self.outputPrice != nil;
	if (!countsInput && !countsOutput) {
		return nil;
	}
	NSDecimalNumber *total = NSDecimalNumber.zero;
	if (countsInput) {
		long long cached = MIN(NFKPriceCount(usage[NFKUsageCachedTokens]), input);
		long long written = MIN(NFKPriceCount(usage[NFKUsageCacheWriteTokens]), input - cached);
		long long writtenLong = MIN(NFKPriceCount(usage[NFKUsageLongCacheWriteTokens]), written);
		NSDecimalNumber *writePrice = self.cacheWritePrice ?: self.inputPrice;
		total = [self total:total addingTokens:input - cached - written at:self.inputPrice];
		total = [self total:total addingTokens:cached at:self.cachedInputPrice ?: self.inputPrice];
		total = [self total:total addingTokens:written - writtenLong at:writePrice];
		total = [self total:total addingTokens:writtenLong at:self.longCacheWritePrice ?: writePrice];
	}
	if (countsOutput) {
		total = [self total:total addingTokens:NFKPriceCount(usage[NFKUsageOutputTokens]) at:self.outputPrice];
	}
	if ([total isEqual:NSDecimalNumber.notANumber]) {
		return nil;
	}
	NSMutableDictionary<NSString *, id> *cost = [@{ NFKCostAmount: total, NFKCostCurrency: self.currency,
													NFKCostBasis: NFKCostBasisEstimated } mutableCopy];
	if (!countsInput || !countsOutput) {
		cost[NFKCostIsPartial] = @YES;
	}
	return cost;
}

- (NSDecimalNumber *)total:(NSDecimalNumber *)total addingTokens:(long long)tokens at:(NSDecimalNumber *)pricePerMillion
{
	NSDecimalNumberHandler *arithmetic = NFKRunCostArithmetic();
	NSDecimalNumber *count = [NSDecimalNumber decimalNumberWithMantissa:(unsigned long long)tokens exponent:-6 isNegative:NO];
	return [total decimalNumberByAdding:[pricePerMillion decimalNumberByMultiplyingBy:count withBehavior:arithmetic] withBehavior:arithmetic];
}

@end

@implementation NFKModelPrice (NFKModelListing)

+ (instancetype)priceInModelEntry:(NSDictionary<NSString *, id> *)entry
{
	NSDictionary *pricing = [entry[@"pricing"] isKindOfClass:NSDictionary.class] ? entry[@"pricing"] : nil;
	NFKModelPrice *price = [self priceInTokenRates:pricing];
	NSArray *overrides = [pricing[@"overrides"] isKindOfClass:NSArray.class] ? pricing[@"overrides"] : @[];
	for (NSDictionary *override in overrides) {
		NSNumber *threshold = [override isKindOfClass:NSDictionary.class] ? override[@"min_prompt_tokens"] : nil;
		if (![threshold isKindOfClass:NSNumber.class] || price.longPromptPrice != nil) {
			continue;
		}
		NSMutableDictionary *rates = [pricing mutableCopy];
		[rates addEntriesFromDictionary:override];
		price.longPromptPrice = [self priceInTokenRates:rates];
		price.longPromptThreshold = price.longPromptPrice != nil ? threshold : nil;
	}
	return price;
}

+ (nullable instancetype)priceInTokenRates:(nullable NSDictionary<NSString *, id> *)rates
{
	NSDecimalNumber *input = [self millionTokensAt:rates[@"prompt"]], *output = [self millionTokensAt:rates[@"completion"]];
	if (input == nil || output == nil) {
		return nil;
	}
	NFKModelPrice *price = [self priceWithInputPrice:input outputPrice:output];
	price.cachedInputPrice = [self millionTokensAt:rates[@"input_cache_read"]];
	price.cacheWritePrice = [self millionTokensAt:rates[@"input_cache_write"]];
	price.longCacheWritePrice = [self millionTokensAt:rates[@"input_cache_write_1h"]];
	return price;
}

+ (nullable NSDecimalNumber *)millionTokensAt:(nullable id)tokenRate
{
	NSDecimalNumber *price = [NFKPriceFromText(tokenRate) decimalNumberByMultiplyingByPowerOf10:6 withBehavior:NFKRunCostArithmetic()];
	return [price isEqual:NSDecimalNumber.notANumber] ? nil : price;
}

@end
