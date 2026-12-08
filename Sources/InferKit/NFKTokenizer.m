//
//  NFKTokenizer.m
//  InferKit
//

#import "NFKTokenizer.h"
#import "NFKTokenizerPrivate.h"
#import "NFKByteLevelBPETokenizer.h"
#import "NFKCLIPTokenizer.h"
#import "NFKUnigramTokenizer.h"
#import "NFKWordPieceTokenizer.h"
#import "NFKErrors.h"

@implementation NFKTokenizer

@synthesize eosTokenId = _eosTokenId;
@synthesize bosTokenId = _bosTokenId;

+ (nullable instancetype)tokenizerForManifest:(NSDictionary<NSString *, id> *)manifest
									directory:(NSURL *)directory
										error:(NSError * _Nullable *)outError
{
	NSDictionary *spec = manifest[@"tokenizer"];
	if (![spec isKindOfClass:NSDictionary.class]) {
		[self setError:outError code:kNFKError_InferenceUnsupported reason:@"the manifest has no tokenizer section"];
		return nil;
	}

	NSInteger eos = [self tokenId:manifest[@"eosTokenId"]];
	NSInteger bos = [self tokenId:manifest[@"bosTokenId"]];
	NSDictionary<NSString *, NSNumber *> *specialTokens =
		[spec[@"specialTokens"] isKindOfClass:NSDictionary.class] ? spec[@"specialTokens"] : nil;

	NSString *type = spec[@"type"];
	if ([type isEqualToString:@"clip"] || [type isEqualToString:@"bpe-clip"]) {
		NSString *vocabName = [spec[@"vocab"] isKindOfClass:NSString.class] ? spec[@"vocab"] : @"vocab.json";
		NSString *mergesName = [spec[@"merges"] isKindOfClass:NSString.class] ? spec[@"merges"] : @"merges.txt";
		return [[NFKCLIPTokenizer alloc] initWithVocabURL:[directory URLByAppendingPathComponent:vocabName]
											   mergesURL:[directory URLByAppendingPathComponent:mergesName]
										   specialTokens:specialTokens
													 eos:eos
													 bos:bos
												   error:outError];
	}
	if ([type isEqualToString:@"bpe-bytelevel"] || [type isEqualToString:@"bytelevel-bpe"] || [type isEqualToString:@"bpe"]) {
		NSString *vocabName = [spec[@"vocab"] isKindOfClass:NSString.class] ? spec[@"vocab"] : @"vocab.json";
		NSString *mergesName = [spec[@"merges"] isKindOfClass:NSString.class] ? spec[@"merges"] : @"merges.txt";
		NSString *pretokenization = [spec[@"pretokenizer"] isKindOfClass:NSString.class] ? spec[@"pretokenizer"] : nil;
		NSString *normalization = [spec[@"normalizer"] isKindOfClass:NSString.class] ? spec[@"normalizer"] : nil;
		BOOL ignoresMerges = [spec[@"ignoreMerges"] isKindOfClass:NSNumber.class] && [spec[@"ignoreMerges"] boolValue];
		return [[NFKByteLevelBPETokenizer alloc] initWithVocabURL:[directory URLByAppendingPathComponent:vocabName]
													   mergesURL:[directory URLByAppendingPathComponent:mergesName]
												   specialTokens:specialTokens
												 pretokenization:pretokenization
												   normalization:normalization
												   ignoresMerges:ignoresMerges
															 eos:eos
															 bos:bos
														   error:outError];
	}
	if ([type isEqualToString:@"unigram"] || [type isEqualToString:@"sentencepiece"]) {
		NSString *vocabName = [spec[@"vocab"] isKindOfClass:NSString.class] ? spec[@"vocab"] : @"unigram.json";
		return [[NFKUnigramTokenizer alloc] initWithVocabURL:[directory URLByAppendingPathComponent:vocabName]
											   specialTokens:specialTokens
														 eos:eos
														 bos:bos
													   error:outError];
	}
	if ([type isEqualToString:@"wordpiece"]) {
		NSString *vocabName = [spec[@"vocab"] isKindOfClass:NSString.class] ? spec[@"vocab"] : @"wordpiece.json";
		return [[NFKWordPieceTokenizer alloc] initWithVocabURL:[directory URLByAppendingPathComponent:vocabName]
												 specialTokens:specialTokens
														   eos:eos
														   bos:bos
														 error:outError];
	}

	[self setError:outError
			  code:kNFKError_InferenceUnsupported
			reason:[NSString stringWithFormat:@"unsupported tokenizer type '%@'", type ?: @"(none)"]];
	return nil;
}

// A missing id is -1, not 0: 0 is a valid token in most vocabularies.
+ (NSInteger)tokenId:(nullable id)value
{
	return [value isKindOfClass:NSNumber.class] ? [value integerValue] : -1;
}

- (instancetype)initWithEOS:(NSInteger)eosTokenId bos:(NSInteger)bosTokenId
{
	self = [super init];
	if (self != nil) {
		_eosTokenId = eosTokenId;
		_bosTokenId = bosTokenId;
	}
	return self;
}

- (NSArray<NSString *> *)segmentsOfText:(NSString *)text
						bySpecialTokens:(nullable NSDictionary<NSString *, NSNumber *> *)specialTokens
{
	if (specialTokens.count == 0) {
		return @[text];
	}
	NSArray<NSString *> *literals = [specialTokens.allKeys sortedArrayUsingComparator:^NSComparisonResult(NSString *a, NSString *b) {
		return [@(b.length) compare:@(a.length)];
	}];
	NSMutableArray<NSString *> *escaped = [NSMutableArray arrayWithCapacity:literals.count];
	for (NSString *literal in literals) {
		[escaped addObject:[NSRegularExpression escapedPatternForString:literal]];
	}
	NSRegularExpression *expression =
		[NSRegularExpression regularExpressionWithPattern:[escaped componentsJoinedByString:@"|"] options:0 error:NULL];
	if (expression == nil) {
		return @[text];
	}

	NSMutableArray<NSString *> *segments = [NSMutableArray array];
	__block NSUInteger cursor = 0;
	[expression enumerateMatchesInString:text options:0 range:NSMakeRange(0, text.length)
							  usingBlock:^(NSTextCheckingResult *match, NSMatchingFlags flags, BOOL *stop) {
		if (match.range.location > cursor) {
			[segments addObject:[text substringWithRange:NSMakeRange(cursor, match.range.location - cursor)]];
		}
		[segments addObject:[text substringWithRange:match.range]];
		cursor = match.range.location + match.range.length;
	}];
	if (cursor < text.length) {
		[segments addObject:[text substringFromIndex:cursor]];
	}
	return segments;
}

- (NSArray<NSNumber *> *)encode:(NSString *)text
{
	[self doesNotRecognizeSelector:_cmd];
	return @[];
}

- (NSString *)decode:(NSArray<NSNumber *> *)tokenIds
{
	[self doesNotRecognizeSelector:_cmd];
	return @"";
}

- (nullable NSData *)bytesForTokenId:(NSInteger)tokenId
{
	return nil;
}

+ (BOOL)setError:(NSError * _Nullable *)outError code:(NSInteger)code reason:(NSString *)reason
{
	if (outError != NULL) {
		*outError = [NSError errorWithDomain:NFKInferenceErrorDomain
										code:code
									userInfo:@{ NSLocalizedDescriptionKey: reason }];
	}
	return NO;
}

#pragma mark Decoded bytes

/*! The length of the UTF-8 sequence a lead byte opens and the range its second byte must fall in, or
	0 for a byte that opens none. The ranges exclude overlong forms, surrogates, and code points past
	U+10FFFF. */
static NSUInteger NFKUTF8SequenceLength(uint8_t lead, uint8_t *secondLow, uint8_t *secondHigh)
{
	*secondLow = 0x80;
	*secondHigh = 0xBF;
	if (lead < 0x80) {
		return 1;
	}
	if (lead >= 0xC2 && lead <= 0xDF) {
		return 2;
	}
	if (lead >= 0xE0 && lead <= 0xEF) {
		if (lead == 0xE0) {
			*secondLow = 0xA0;
		} else if (lead == 0xED) {
			*secondHigh = 0x9F;
		}
		return 3;
	}
	if (lead >= 0xF0 && lead <= 0xF4) {
		if (lead == 0xF0) {
			*secondLow = 0x90;
		} else if (lead == 0xF4) {
			*secondHigh = 0x8F;
		}
		return 4;
	}
	return 0;
}

+ (NSString *)textFromUTF8Bytes:(NSData *)bytes holdingIncompleteTail:(BOOL)holdsIncompleteTail
{
	NSString *whole = [[NSString alloc] initWithData:bytes encoding:NSUTF8StringEncoding];
	if (whole != nil) {
		return whole;
	}

	const uint8_t *values = bytes.bytes;
	NSUInteger length = bytes.length;
	NSMutableString *text = [NSMutableString string];
	NSUInteger runStart = 0;
	NSUInteger index = 0;
	while (index < length) {
		uint8_t secondLow = 0;
		uint8_t secondHigh = 0;
		NSUInteger expected = NFKUTF8SequenceLength(values[index], &secondLow, &secondHigh);
		NSUInteger taken = expected > 0 ? 1 : 0;
		while (taken > 0 && taken < expected && index + taken < length) {
			uint8_t next = values[index + taken];
			BOOL continues = taken == 1 ? (next >= secondLow && next <= secondHigh) : (next >= 0x80 && next <= 0xBF);
			if (!continues) {
				break;
			}
			taken += 1;
		}
		if (expected > 0 && taken == expected) {
			index += taken;
			continue;
		}
		[self appendUTF8Bytes:values + runStart length:index - runStart to:text];
		BOOL incompleteTail = expected > 0 && index + taken == length;
		if (!(incompleteTail && holdsIncompleteTail)) {
			[text appendString:@"\uFFFD"];
		}
		index += MAX(taken, (NSUInteger)1);
		runStart = index;
	}
	[self appendUTF8Bytes:values + runStart length:length - runStart to:text];
	return text;
}

+ (void)appendUTF8Bytes:(const uint8_t *)bytes length:(NSUInteger)length to:(NSMutableString *)text
{
	if (length > 0) {
		[text appendString:[[NSString alloc] initWithBytes:bytes length:length encoding:NSUTF8StringEncoding] ?: @""];
	}
}

@end
