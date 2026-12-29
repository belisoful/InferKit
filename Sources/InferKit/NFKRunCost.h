//
//  NFKRunCost.h
//  InferKit
//
//  The NFKOutputCost dictionary: read from a provider's reply, and added up over several runs.
//
//  Introduced in InferKit 0.4.0.
//

#ifndef NFKRunCost_h
#define NFKRunCost_h

#import <Foundation/Foundation.h>
#import <InferKit/NFKInferenceResult.h>

NS_ASSUME_NONNULL_BEGIN

/*! Answers not-a-number where the default behavior raises, so no number in a reply can end a run. */
NSDecimalNumberHandler *NFKRunCostArithmetic(void);

/*! The decimal number a reply wrote, or nil for a value that is no number. A JSON fraction arrives as a double that can
	be one step off (70.4 reads back as 70.40000000000001), so it is taken at the 15 digits a double keeps. A longer
	fraction arrives as an NSDecimalNumber and stays as it is. */
NSDecimalNumber * _Nullable NFKRunCostDecimal(id _Nullable value);

/*! The cost a reply's usage object states, or nil when it states none. usage is an object as the service
	wrote it. xAI's cost_in_usd_ticks and OpenRouter's cost are what the account was charged; Perplexity's
	cost.total_cost is a list price. A plain cost number is read from OpenRouter's hosts alone, since
	another service can count it in another unit. */
NSDictionary<NSString *, id> * _Nullable NFKRemoteReportedCost(id _Nullable usage, NSURL * _Nullable endpoint);

/*! An NFKOutputCost dictionary in US dollars, or nil for a number that is no amount. */
NSDictionary<NSString *, id> * _Nullable NFKRunCostInDollars(id _Nullable amount, NSInteger powerOfTen, NSString *basis);

/*! total with cost added. The sum takes the less certain basis of the two. Where cost is nil or in another
	currency, the sum keeps total's amount and is marked NFKCostIsPartial. */
NSDictionary<NSString *, id> *NFKRunCostAdding(NSDictionary<NSString *, id> *total, NSDictionary<NSString *, id> * _Nullable cost);

/*! result with cost under NFKOutputCost, or result itself without one. */
NFKInferenceResult * _Nullable NFKResultWithCost(NFKInferenceResult * _Nullable result, NSDictionary<NSString *, id> * _Nullable cost);

/*! The sum of two numbers of a reply, exact for decimal fractions as for whole numbers. */
NSNumber *NFKRunCostNumberSum(NSNumber *first, NSNumber *second);

NS_ASSUME_NONNULL_END

#endif /* NFKRunCost_h */
