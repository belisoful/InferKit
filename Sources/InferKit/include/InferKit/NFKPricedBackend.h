//
//  NFKPricedBackend.h
//  InferKit
//

#ifndef NFKPricedBackend_h
#define NFKPricedBackend_h

#import <Foundation/Foundation.h>
#import <InferKit/NFKInferenceBackend.h>

@class NFKModelPrice;
@class NFKRemoteTokenCounter;

NS_ASSUME_NONNULL_BEGIN

/*!
	@class      NFKPricedBackend
	@abstract   Runs another backend at a known price: it says what a run can cost, refuses one that can cost too
				much, and reports what a run cost.
	@discussion - A result without NFKOutputCost gains an estimate from its token counts at price. A cost the
				  provider stated stays as it is.
				- quoteForRequest:error: gives the most a run can cost, before it runs.
				- maximumCost refuses a run whose quote is higher, and one that has no quote, before the wrapped
				  backend sees the request. The error is kNFKError_InferenceCostLimitExceeded.

				The quote charges every input token at the dearest input price and assumes the longest reply the
				request allows, so a run usually costs less. Input is counted by the backend or by tokenCounter.
				Without a count, one token a byte of text is assumed, which is several times the usual figure.

				A run is not quoted where its price cannot be known beforehand: no limit on the reply, media
				without a count from the backend, a spoken reply, tools and servers the provider runs itself, history
				the provider keeps, a field of the provider's own that InferKit does not know, or a Grok model,
				whose limit leaves its reasoning out. quoteHandler answers for those.

				A price covers tokens alone. A fee the provider adds to each request is in neither the quote nor
				the estimate.

				The limit is for one run. Inside an NFKToolLoop, wrap the loop's backend, and each turn is held to
				it. A running total stays with the application, which adds up the results. Only the two run
				methods of the protocol pass through, so a batch or a live stream cannot start around the limit.
				Introduced in InferKit 0.4.0.
*/
@interface NFKPricedBackend : NSObject <NFKInferenceBackend>

- (instancetype)init NS_UNAVAILABLE;
+ (instancetype)new NS_UNAVAILABLE;

/*! A backend that runs backend at price. A nil price leaves quotes to quoteHandler. Introduced in InferKit 0.4.0. */
- (instancetype)initWithBackend:(id<NFKInferenceBackend>)backend price:(nullable NFKModelPrice *)price NS_DESIGNATED_INITIALIZER;

@property (nonatomic, readonly, strong) id<NFKInferenceBackend> backend;

@property (atomic, copy, nullable) NFKModelPrice *price;

/*! The most one run may cost, in the currency of the quote, or nil for no limit. */
@property (atomic, copy, nullable) NSDecimalNumber *maximumCost;

/*! The NFKParameterMaxTokens a request without one is given, or nil to leave it without. */
@property (atomic, copy, nullable) NSNumber *defaultMaximumOutputTokens;

/*! Counts a quote's input where the backend does not count its own. */
@property (atomic, strong, nullable) NFKRemoteTokenCounter *tokenCounter;

/*! The application's own quote, asked before any other: an NFKOutputCost dictionary with the most the run can
	cost, or nil to leave the request to price. It answers for images, video, and anything else token prices do
	not cover. */
@property (atomic, copy, nullable) NSDictionary<NSString *, id> * _Nullable (^ NS_SWIFT_SENDABLE quoteHandler)(NFKInferenceRequest *request);

/*!
	@method     quoteForRequest:error:
	@abstract   The most a run of the request can cost, or nil with an error that says why it is not known.
	@return     An NFKOutputCost dictionary with NFKCostBasisEstimated.
	@discussion A backend or a counter that counts through a service makes a network call, so ask off the main
				thread. Introduced in InferKit 0.4.0.
*/
- (nullable NSDictionary<NSString *, id> *)quoteForRequest:(NFKInferenceRequest *)request error:(NSError **)error;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKPricedBackend_h */
