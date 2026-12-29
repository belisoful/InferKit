//
//  NFKPublishedPrices.h
//  InferKit
//
//  The token prices read on the providers' own pages.
//

#ifndef NFKPublishedPrices_h
#define NFKPublishedPrices_h

#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/*! Dollars a million tokens, as the page writes them. NULL where the page gives no price. */
typedef struct {
	const char * _Nullable input;
	const char * _Nullable cached;
	const char * _Nullable cacheWrite;
	const char * _Nullable longCacheWrite;
	const char * _Nullable output;
} NFKPublishedRates;

typedef struct {
	const char *model;
	/*! The first day the price holds, or NULL for a price already in force. */
	const char * _Nullable firstDay;
	NFKPublishedRates rates;
	/*! The longest prompt rates covers, or 0 where it covers every length. */
	long long longPromptThreshold;
	NFKPublishedRates longRates;
} NFKPublishedPrice;

typedef struct {
	const char *provider;
	const char *source;
	const char *readDay;
	const NFKPublishedPrice *prices;
	size_t count;
} NFKPublishedPriceList;

const NFKPublishedPriceList * _Nullable NFKPublishedPriceListForProvider(NSString * _Nullable identifier);

/*! Every list, for a check over the whole table. */
const NFKPublishedPriceList *NFKPublishedPriceLists(size_t *count);

NS_ASSUME_NONNULL_END

#endif /* NFKPublishedPrices_h */
