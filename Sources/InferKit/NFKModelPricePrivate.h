//
//  NFKModelPricePrivate.h
//  InferKit
//

#ifndef NFKModelPricePrivate_h
#define NFKModelPricePrivate_h

#import <InferKit/NFKModelPrice.h>

NS_ASSUME_NONNULL_BEGIN

@interface NFKModelPrice (NFKModelListing)

/*! The price an entry of a model list carries under pricing, in OpenRouter's shape: dollars a token, as
	decimal strings, with a second set for a long prompt under overrides. nil for another shape and for a
	model whose price depends on where its request is routed. */
+ (nullable instancetype)priceInModelEntry:(NSDictionary<NSString *, id> *)entry;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKModelPricePrivate_h */
