//
//  NFKRunCost.m
//  InferKit
//
//  Introduced in InferKit 0.4.0.
//

#import "NFKRunCost.h"
#import <InferKit/NFKInferenceKeys.h>

/*! Answers not-a-number where the default behavior raises, so no number in a reply can end a run. */
static NSDecimalNumberHandler *NFKRunCostArithmetic(void)
{
	return [NSDecimalNumberHandler decimalNumberHandlerWithRoundingMode:NSRoundPlain scale:NSDecimalNoScale
													   raiseOnExactness:NO raiseOnOverflow:NO raiseOnUnderflow:NO
													raiseOnDivideByZero:NO];
}

static NSDecimalNumber * _Nullable NFKRunCostSum(NSDecimalNumber *first, NSDecimalNumber *second)
{
	NSDecimalNumber *sum = [first decimalNumberByAdding:second withBehavior:NFKRunCostArithmetic()];
	return [sum isEqual:NSDecimalNumber.notANumber] ? nil : sum;
}

NSDecimalNumber * _Nullable NFKRunCostDecimal(id _Nullable value)
{
	if (![value isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID()) {
		return nil;
	}
	if ([value isKindOfClass:NSDecimalNumber.class]) {
		return [value isEqual:NSDecimalNumber.notANumber] ? nil : value;
	}
	NSString *text = CFNumberIsFloatType((__bridge CFNumberRef)value) ? [NSString stringWithFormat:@"%.15g", [value doubleValue]]
																	  : [value stringValue];
	NSDecimalNumber *decimal = [NSDecimalNumber decimalNumberWithString:text
																 locale:[NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"]];
	return [decimal isEqual:NSDecimalNumber.notANumber] ? nil : decimal;
}

NSNumber *NFKRunCostNumberSum(NSNumber *first, NSNumber *second)
{
	NSDecimalNumber *left = NFKRunCostDecimal(first), *right = NFKRunCostDecimal(second);
	if (left == nil || right == nil) {
		return left ?: right ?: @0;
	}
	NSDecimalNumber *sum = NFKRunCostSum(left, right);
	if (sum == nil) {
		return first;
	}
	NSNumber *whole = @(sum.longLongValue);
	return [whole compare:sum] == NSOrderedSame ? whole : sum;
}

NFKInferenceResult *NFKResultWithCost(NFKInferenceResult *result, NSDictionary<NSString *, id> *cost)
{
	if (result == nil || cost == nil) {
		return result;
	}
	NSMutableDictionary<NSString *, id> *outputs = [result.outputs mutableCopy];
	outputs[NFKOutputCost] = cost;
	return [NFKInferenceResult resultWithOutputs:outputs];
}

NSDictionary<NSString *, id> *NFKRunCostInDollars(id amount, NSInteger powerOfTen, NSString *basis)
{
	NSDecimalNumber *decimal = NFKRunCostDecimal(amount);
	if (decimal == nil || [decimal compare:NSDecimalNumber.zero] == NSOrderedAscending) {
		return nil;
	}
	NSDecimalNumber *dollars = [decimal decimalNumberByMultiplyingByPowerOf10:(short)powerOfTen withBehavior:NFKRunCostArithmetic()];
	if ([dollars isEqual:NSDecimalNumber.notANumber]) {
		return nil;
	}
	return @{ NFKCostAmount: dollars, NFKCostCurrency: @"USD", NFKCostBasis: basis };
}

static BOOL NFKRunCostIsOpenRouter(NSURL * _Nullable endpoint)
{
	NSString *host = endpoint.host.lowercaseString;
	return [host isEqualToString:@"openrouter.ai"] || [host hasSuffix:@".openrouter.ai"];
}

/*! OpenRouter charges its own fee alone for a run on the account's own provider key, and states what that
	provider charged beside it. */
static NSDictionary<NSString *, id> * _Nullable NFKRunCostFromOpenRouter(NSDictionary *usage)
{
	NSDictionary *fee = NFKRunCostInDollars(usage[@"cost"], 0, NFKCostBasisCharged);
	if (fee == nil || ![usage[@"is_byok"] isKindOfClass:NSNumber.class] || ![usage[@"is_byok"] boolValue]) {
		return fee;
	}
	NSDictionary *details = [usage[@"cost_details"] isKindOfClass:NSDictionary.class] ? usage[@"cost_details"] : nil;
	return NFKRunCostAdding(fee, NFKRunCostInDollars(details[@"upstream_inference_cost"], 0, NFKCostBasisCharged));
}

NSDictionary<NSString *, id> *NFKRemoteReportedCost(id usage, NSURL *endpoint)
{
	if (![usage isKindOfClass:NSDictionary.class]) {
		return nil;
	}
	NSDictionary *charged = NFKRunCostInDollars(usage[@"cost_in_usd_ticks"], -10, NFKCostBasisCharged);
	if (charged != nil) {
		return charged;
	}
	id cost = usage[@"cost"];
	if ([cost isKindOfClass:NSDictionary.class]) {
		return NFKRunCostInDollars(cost[@"total_cost"], 0, NFKCostBasisListPrice);
	}
	return NFKRunCostIsOpenRouter(endpoint) ? NFKRunCostFromOpenRouter(usage) : nil;
}

NSDictionary<NSString *, id> *NFKRunCostAdding(NSDictionary<NSString *, id> *total, NSDictionary<NSString *, id> *cost)
{
	NSMutableDictionary<NSString *, id> *sum = [total mutableCopy];
	NSDecimalNumber *before = NFKRunCostDecimal(total[NFKCostAmount]), *added = NFKRunCostDecimal(cost[NFKCostAmount]);
	NSDecimalNumber *amount = before != nil && added != nil ? NFKRunCostSum(before, added) : nil;
	if (amount == nil || ![total[NFKCostCurrency] isEqual:cost[NFKCostCurrency]]) {
		sum[NFKCostIsPartial] = @YES;
		return sum;
	}
	sum[NFKCostAmount] = amount;
	NSArray<NSString *> *byCertainty = @[ NFKCostBasisCharged, NFKCostBasisListPrice, NFKCostBasisEstimated ];
	NSUInteger first = [byCertainty indexOfObject:total[NFKCostBasis] ?: @""], second = [byCertainty indexOfObject:cost[NFKCostBasis] ?: @""];
	NSUInteger least = MAX(first, second);
	sum[NFKCostBasis] = least < byCertainty.count ? byCertainty[least] : NFKCostBasisEstimated;
	if ([cost[NFKCostIsPartial] isEqual:@YES]) {
		sum[NFKCostIsPartial] = @YES;
	}
	return sum;
}
