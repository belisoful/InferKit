//
//  NFKTokenizerPrivate.h
//  InferKit
//
//  Shared between NFKTokenizer and its concrete subclasses; not part of the public API.
//

#ifndef NFKTokenizerPrivate_h
#define NFKTokenizerPrivate_h

#import "NFKTokenizer.h"

NS_ASSUME_NONNULL_BEGIN

@interface NFKTokenizer ()

/*! The designated initializer a subclass calls to record the special token ids. */
- (instancetype)initWithEOS:(NSInteger)eosTokenId bos:(NSInteger)bosTokenId;

/*! Sets *outError to an NFKInferenceErrorDomain error, when outError is non-NULL. */
+ (BOOL)setError:(NSError * _Nullable *)outError code:(NSInteger)code reason:(NSString *)reason;

/*! Splits text into segments at any special-token literal, keeping the literals as their own
	segments (longest literal wins on overlap). Returns @[text] when specialTokens is empty. A
	subclass encodes an ordinary segment and emits a matched literal's id directly. */
- (NSArray<NSString *> *)segmentsOfText:(NSString *)text
						bySpecialTokens:(nullable NSDictionary<NSString *, NSNumber *> *)specialTokens;

/*! The text for decoded bytes that need not be valid UTF-8. Each ill-formed sequence becomes one
	U+FFFD, which is what the reference tokenizers' "replace" decoding produces. A sequence that is
	well formed as far as it goes and stops at the end of the bytes is a character cut by the token
	limit or still arriving in a stream: with holdsIncompleteTail it yields nothing, so the text before
	it stands and the character appears once its remaining bytes are decoded. */
+ (NSString *)textFromUTF8Bytes:(NSData *)bytes holdingIncompleteTail:(BOOL)holdsIncompleteTail;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKTokenizerPrivate_h */
