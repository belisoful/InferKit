//
//  NFKModelPrice.h
//  InferKit
//

#ifndef NFKModelPrice_h
#define NFKModelPrice_h

#import <Foundation/Foundation.h>

@class NFKRemoteProvider;

NS_ASSUME_NONNULL_BEGIN

/*!
	@class      NFKModelPrice
	@abstract   What a model charges for its tokens, and what a run's token counts come to at that price.
	@discussion Every price is for one million tokens, in the currency's main unit. A price comes from one of
				three places:

				- NFKRemoteModel's price, where the service lists prices with its models (OpenRouter).
				- publishedPriceForModelName:provider:, from the prices InferKit read on a provider's own
				  page. sourceURL and readDate say where and when.
				- An application that knows its own terms, which sets the properties.

				costForUsage: is an estimate at the standard rate. It leaves out what the token counts do
				not show: tools billed per call, stored files and caches, batch and fast tiers, regional
				surcharges, and an account's own discounts. Where a result carries NFKOutputCost, the
				provider's own figure is the better one. Introduced in InferKit 0.4.0.
*/
@interface NFKModelPrice : NSObject <NSCopying>

/*! The ISO currency code, upper case. "USD" by default. */
@property (nonatomic, copy) NSString *currency;

/*! A million input tokens that no cache serves or stores. */
@property (nonatomic, copy, nullable) NSDecimalNumber *inputPrice;

/*! A million input tokens served from the provider's cache. nil charges them as inputPrice. */
@property (nonatomic, copy, nullable) NSDecimalNumber *cachedInputPrice;

/*! A million input tokens written to the provider's cache, the whole charge and not a surcharge. nil charges
	them as inputPrice. */
@property (nonatomic, copy, nullable) NSDecimalNumber *cacheWritePrice;

/*! A million input tokens written to the cache for the provider's longer retention, one hour at Anthropic
	and twelve at OpenAI. nil charges them as cacheWritePrice. */
@property (nonatomic, copy, nullable) NSDecimalNumber *longCacheWritePrice;

/*! A million output tokens, the reasoning ones included. */
@property (nonatomic, copy, nullable) NSDecimalNumber *outputPrice;

/*! The longest prompt, in tokens, that these prices cover. A longer one is charged at longPromptPrice,
	every token of it and of its reply. nil where one price covers every length. */
@property (nonatomic, copy, nullable) NSNumber *longPromptThreshold;

/*! The price of a run whose prompt is longer than longPromptThreshold. */
@property (nonatomic, copy, nullable) NFKModelPrice *longPromptPrice;

/*! The page the prices were read on, or nil for a price that names none. */
@property (nonatomic, copy, nullable) NSURL *sourceURL;

/*! The day the prices were read, or nil. A provider can change its prices after it. */
@property (nonatomic, copy, nullable) NSDate *readDate;

/*! A price in US dollars for a million input tokens and a million output tokens. Introduced in InferKit
	0.4.0. */
+ (instancetype)priceWithInputPrice:(NSDecimalNumber *)inputPrice outputPrice:(NSDecimalNumber *)outputPrice;

/*! The price publishedPriceForModelName:provider:date: gives for today. Introduced in InferKit 0.4.0. */
+ (nullable instancetype)publishedPriceForModelName:(NSString *)modelName provider:(NFKRemoteProvider *)provider;

/*!
	@method     publishedPriceForModelName:provider:date:
	@abstract   The provider's published standard price for a text model on a day, or nil where InferKit holds none.
	@discussion InferKit holds prices for OpenAI, Anthropic, xAI, Google Gemini, and DeepSeek, each read on the
				provider's own page. A name that carries a release day ("claude-haiku-4-5-20251001") takes the
				price of the name without it. DeepSeek charges half outside its peak hours, and its price here
				is the peak one. nil means unknown, not free. Introduced in InferKit 0.4.0.
*/
+ (nullable instancetype)publishedPriceForModelName:(NSString *)modelName
										   provider:(NFKRemoteProvider *)provider
											   date:(NSDate *)date;

/*!
	@method     costForUsage:
	@abstract   What a run's token counts come to at this price.
	@param      usage   The dictionary under NFKOutputUsage.
	@return     An NFKOutputCost dictionary with NFKCostBasisEstimated, or nil when usage counts neither input
				nor output or no price covers what it counts. NFKCostIsPartial marks an amount that misses the
				input or the output.
	@discussion Introduced in InferKit 0.4.0.
*/
- (nullable NSDictionary<NSString *, id> *)costForUsage:(nullable NSDictionary<NSString *, NSNumber *> *)usage;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKModelPrice_h */
