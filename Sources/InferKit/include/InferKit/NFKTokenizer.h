//
//  NFKTokenizer.h
//  InferKit
//

#ifndef NFKTokenizer_h
#define NFKTokenizer_h

#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/*!
	@class      NFKTokenizer
	@abstract   Converts text to and from the integer token ids a language model consumes.
	@discussion A Core ML language model takes token ids, not text, and
				Core ML does not tokenize. This class cluster fills that gap.

				tokenizerForManifest:directory:error: reads the manifest a converted model ships and
				returns the concrete tokenizer named by its "tokenizer.type". The shipped subclasses are
				byte-level BPE ("bpe-bytelevel", the GPT-2 and Qwen family), the CLIP variant of it
				("clip", which the Stable Diffusion text encoders take), unigram/SentencePiece
				("unigram"), and WordPiece ("wordpiece"). The factory returns an unsupported error for
				a type it has no subclass for, so the boundary is explicit.

				encode: and decode: are the round trip; subclasses implement them. The base is
				abstract: build an instance through the factory.
*/
@interface NFKTokenizer : NSObject

/*!
	@method     tokenizerForManifest:directory:error:
	@abstract   Builds the tokenizer a model's manifest describes, reading its files from directory.
	@discussion Reads manifest["tokenizer"]["type"] and the vocab file names beside it, resolving
				them against directory. Returns nil and sets error when the manifest has no tokenizer
				section, the type is unsupported, or a vocab file cannot be read.
*/
+ (nullable instancetype)tokenizerForManifest:(NSDictionary<NSString *, id> *)manifest
									directory:(NSURL *)directory
										error:(NSError * _Nullable *)outError;

/*! The token ids for text. */
- (NSArray<NSNumber *> *)encode:(NSString *)text;

/*!
	@method     decode:
	@abstract   The text for a sequence of token ids.
	@discussion A byte-level vocabulary can end a sequence inside a multi-byte character: a reply cut by
				the token limit, or a stream decoded one token at a time. The text before that character
				is returned and the unfinished character is left out, so a streamed partial never shrinks
				and the character appears with the token that completes it. Bytes that are ill formed
				anywhere else decode to U+FFFD, as the reference tokenizers' "replace" decoding does.
*/
- (NSString *)decode:(NSArray<NSNumber *> *)tokenIds;

/*!
	@method     bytesForTokenId:
	@abstract   The bytes one token contributes to decoded text, or nil for an id the vocabulary
				does not hold.
	@discussion Decoding a sequence concatenates these bytes, so a token that is a fragment of a
				multi-byte character returns that fragment rather than a replacement character. A
				constrained decoder reads them to decide which tokens a grammar admits next. A
				word-piece token that starts a new word carries its leading space. Introduced in
				0.3.0.
*/
- (nullable NSData *)bytesForTokenId:(NSInteger)tokenId;

/*! The end-of-sequence token id, or -1 when the model defines none. */
@property (nonatomic, readonly) NSInteger eosTokenId;

/*! The beginning-of-sequence token id, or -1 when the model defines none. */
@property (nonatomic, readonly) NSInteger bosTokenId;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKTokenizer_h */
