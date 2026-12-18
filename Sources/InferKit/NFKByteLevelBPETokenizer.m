//
//  NFKByteLevelBPETokenizer.m
//  InferKit
//

#import "NFKByteLevelBPETokenizer.h"
#import "NFKTokenizerPrivate.h"
#import "NFKErrors.h"

// GPT-2 pre-tokenization: contractions, then runs of letters, digits, other non-space, and
// whitespace, each optionally led by a single space.
static NSString * const kNFKBPEPattern =
	@"'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";

// Qwen2 pre-tokenization, from the released tokenizer.json: case-insensitive contractions, a letter
// run optionally led by ONE non-letter/digit character, single digits, a punctuation run absorbing
// trailing newlines, and whitespace runs ending in a newline held together.
static NSString * const kNFKQwen2BPEPattern =
	@"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

// Qwen3.5 pre-tokenization, from the released tokenizer.json: Qwen2's, with combining marks (\p{M})
// counted as part of a letter run and never as punctuation, so a decomposed accent stays in its word.
// The release also normalizes each segment to NFC first.
static NSString * const kNFKQwen35BPEPattern =
	@"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

// o200k pre-tokenization (OpenAI's o200k_base / o200k_harmony, from the released tokenizer.json): a
// word is a run of letters and marks whose case pattern is either lower-led or one-capital-led, each
// optionally led by ONE non-letter/digit character and optionally followed by a case-insensitive
// contraction; digits split in runs of at most THREE; a punctuation run may absorb trailing newlines
// or slashes; whitespace runs ending in a newline hold together.
static NSString * const kNFKO200kBPEPattern =
	@"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
	@"|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
	@"|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

// Llama 3 pre-tokenization, from the released tokenizer.json: Qwen2's, with digits in runs of at most
// THREE. Mistral's Tekken releases (Mistral-Small 3, Pixtral) and Granite 4.0 ship the same pattern.
static NSString * const kNFKLlama3BPEPattern =
	@"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

// Nemotron-H pre-tokenization, from the released tokenizer.json: o200k's case-pattern words without
// the trailing contraction, and single digits.
static NSString * const kNFKNemotronBPEPattern =
	@"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
	@"|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
	@"|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

// Hunyuan pre-tokenization (HY-MT 1.8B), from the released tokenizer.json: three Splits in turn, each
// keeping what lies between its matches as pieces of their own. Digits split first in runs of at most
// THREE, then runs of CJK ideographs and kana, then this pattern: one ASCII punctuation character
// leading a Latin word, a letter-and-mark run optionally led by one character that is no letter,
// punctuation, symbol, or line break, a punctuation-and-symbol run absorbing trailing newlines, and
// whitespace runs ending in a newline held together.
static NSString * const kNFKHunyuanDigitPattern = @"\\p{N}{1,3}";
static NSString * const kNFKHunyuanCJKPattern = @"[\\u4e00-\\u9fa5\\u3040-\\u309f\\u30a0-\\u30ff]+";
static NSString * const kNFKHunyuanBPEPattern =
	@"[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+"
	@"| ?[\\p{P}\\p{S}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

@implementation NFKByteLevelBPETokenizer
{
	NSDictionary<NSString *, NSNumber *> *_encoder;			// token string -> id
	NSDictionary<NSNumber *, NSString *> *_decoder;			// id -> token string
	NSDictionary<NSString *, NSNumber *> *_ranks;			// "first\nsecond" -> merge rank
	NSDictionary<NSString *, NSNumber *> *_specialTokens;	// literal -> id
	NSString *_pretokenization;								// "gpt2" (nil), "qwen2", "qwen35", "o200k", "llama3", "nemotron", "smollm", or "hunyuan"
	BOOL _composesText;										// NFC before splitting
	BOOL _ignoresMerges;									// a pretoken in the vocabulary is one token
	NSRegularExpression *_pattern;
	unichar _byteToUnicode[256];
	NSDictionary<NSNumber *, NSNumber *> *_unicodeToByte;	// unichar value -> byte
}

- (nullable instancetype)initWithVocabURL:(NSURL *)vocabURL
								mergesURL:(NSURL *)mergesURL
							specialTokens:(nullable NSDictionary<NSString *, NSNumber *> *)specialTokens
									  eos:(NSInteger)eosTokenId
									  bos:(NSInteger)bosTokenId
									error:(NSError * _Nullable *)outError
{
	return [self initWithVocabURL:vocabURL
						mergesURL:mergesURL
					specialTokens:specialTokens
				  pretokenization:nil
							  eos:eosTokenId
							  bos:bosTokenId
							error:outError];
}

- (nullable instancetype)initWithVocabURL:(NSURL *)vocabURL
								mergesURL:(NSURL *)mergesURL
							specialTokens:(nullable NSDictionary<NSString *, NSNumber *> *)specialTokens
						  pretokenization:(nullable NSString *)pretokenization
									  eos:(NSInteger)eosTokenId
									  bos:(NSInteger)bosTokenId
									error:(NSError * _Nullable *)outError
{
	return [self initWithVocabURL:vocabURL
						mergesURL:mergesURL
					specialTokens:specialTokens
				  pretokenization:pretokenization
					normalization:nil
					ignoresMerges:NO
							  eos:eosTokenId
							  bos:bosTokenId
							error:outError];
}

- (nullable instancetype)initWithVocabURL:(NSURL *)vocabURL
								mergesURL:(NSURL *)mergesURL
							specialTokens:(nullable NSDictionary<NSString *, NSNumber *> *)specialTokens
						  pretokenization:(nullable NSString *)pretokenization
							normalization:(nullable NSString *)normalization
							ignoresMerges:(BOOL)ignoresMerges
									  eos:(NSInteger)eosTokenId
									  bos:(NSInteger)bosTokenId
									error:(NSError * _Nullable *)outError
{
	self = [super initWithEOS:eosTokenId bos:bosTokenId];
	if (self == nil) {
		return nil;
	}
	NSArray<NSString *> *pretokenizations = @[@"gpt2", @"qwen2", @"qwen35", @"o200k", @"llama3", @"nemotron", @"smollm",
											   @"hunyuan"];
	if (pretokenization != nil && ![pretokenizations containsObject:pretokenization]) {
		[NFKTokenizer setError:outError code:kNFKError_InferenceUnsupported
						reason:[NSString stringWithFormat:@"unknown pretokenization \"%@\"", pretokenization]];
		return nil;
	}
	if (normalization != nil && ![normalization isEqualToString:@"nfc"]) {
		[NFKTokenizer setError:outError code:kNFKError_InferenceUnsupported
						reason:[NSString stringWithFormat:@"unknown normalization \"%@\"", normalization]];
		return nil;
	}
	_pretokenization = [pretokenization copy];
	_composesText = [normalization isEqualToString:@"nfc"] || [pretokenization isEqualToString:@"qwen35"];
	_ignoresMerges = ignoresMerges;

	if (![self loadEncoderFromURL:vocabURL error:outError]) {
		return nil;
	}
	if (![self loadRanksFromURL:mergesURL error:outError]) {
		return nil;
	}

	_specialTokens = [specialTokens copy];
	[self buildByteMaps];

	NSError *patternError = nil;
	_pattern = [NSRegularExpression regularExpressionWithPattern:[self pretokenizationPattern] options:0 error:&patternError];
	if (_pattern == nil) {
		if (outError != NULL) {
			*outError = patternError;
		}
		return nil;
	}

	return self;
}

#pragma mark Loading

- (BOOL)loadEncoderFromURL:(NSURL *)url error:(NSError * _Nullable *)outError
{
	NSData *data = [NSData dataWithContentsOfURL:url options:0 error:outError];
	if (data == nil) {
		return NO;
	}
	id json = [NSJSONSerialization JSONObjectWithData:data options:0 error:outError];
	if (![json isKindOfClass:NSDictionary.class]) {
		[NFKTokenizer setError:outError code:kNFKError_InferenceBackendFailure reason:@"vocab.json is not a JSON object"];
		return NO;
	}
	_encoder = [json copy];

	NSMutableDictionary<NSNumber *, NSString *> *decoder = [NSMutableDictionary dictionaryWithCapacity:_encoder.count];
	[_encoder enumerateKeysAndObjectsUsingBlock:^(NSString *token, NSNumber *tokenId, BOOL *stop) {
		decoder[tokenId] = token;
	}];
	_decoder = [decoder copy];
	return YES;
}

- (BOOL)loadRanksFromURL:(NSURL *)url error:(NSError * _Nullable *)outError
{
	NSString *text = [NSString stringWithContentsOfURL:url encoding:NSUTF8StringEncoding error:outError];
	if (text == nil) {
		return NO;
	}
	NSMutableDictionary<NSString *, NSNumber *> *ranks = [NSMutableDictionary dictionary];
	__block NSInteger rank = 0;
	[text enumerateLinesUsingBlock:^(NSString *line, BOOL *stop) {
		// Only the "#version" header is skipped: a merge may itself begin with "#" ("# #").
		if (line.length == 0 || [line hasPrefix:@"#version"]) {
			return;
		}
		NSArray<NSString *> *parts = [line componentsSeparatedByString:@" "];
		if (parts.count != 2) {
			return;
		}
		ranks[[self pairKeyForFirst:parts[0] second:parts[1]]] = @(rank);
		rank += 1;
	}];
	_ranks = [ranks copy];
	return YES;
}

// A byte's mapped character is never U+000A, so newline separates the pair halves unambiguously.
- (NSString *)pairKeyForFirst:(NSString *)first second:(NSString *)second
{
	return [NSString stringWithFormat:@"%@\n%@", first, second];
}

// GPT-2 bytes_to_unicode: printable bytes map to themselves, the rest to code points above 255,
// so every byte becomes a character the merges can operate on.
- (void)buildByteMaps
{
	NSMutableDictionary<NSNumber *, NSNumber *> *unicodeToByte = [NSMutableDictionary dictionaryWithCapacity:256];
	int shifted = 0;
	for (int b = 0; b < 256; b++) {
		BOOL printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
		unichar mapped;
		if (printable) {
			mapped = (unichar)b;
		} else {
			mapped = (unichar)(256 + shifted);
			shifted += 1;
		}
		_byteToUnicode[b] = mapped;
		unicodeToByte[@(mapped)] = @(b);
	}
	_unicodeToByte = [unicodeToByte copy];
}

#pragma mark Subclass hooks

- (NSString *)pretokenizationPattern
{
	if ([_pretokenization isEqualToString:@"qwen2"]) {
		return kNFKQwen2BPEPattern;
	}
	if ([_pretokenization isEqualToString:@"qwen35"]) {
		return kNFKQwen35BPEPattern;
	}
	if ([_pretokenization isEqualToString:@"o200k"]) {
		return kNFKO200kBPEPattern;
	}
	if ([_pretokenization isEqualToString:@"llama3"]) {
		return kNFKLlama3BPEPattern;
	}
	if ([_pretokenization isEqualToString:@"nemotron"]) {
		return kNFKNemotronBPEPattern;
	}
	if ([_pretokenization isEqualToString:@"hunyuan"]) {
		return kNFKHunyuanBPEPattern;
	}
	return kNFKBPEPattern;
}

- (NSString *)normalizedText:(NSString *)text
{
	if (_composesText) {
		return text.precomposedStringWithCanonicalMapping;
	}
	return text;
}

- (NSArray<NSString *> *)symbolsForWord:(NSString *)word
{
	NSMutableArray<NSString *> *symbols = [NSMutableArray arrayWithCapacity:word.length];
	for (NSUInteger i = 0; i < word.length; i++) {
		[symbols addObject:[word substringWithRange:NSMakeRange(i, 1)]];
	}
	return symbols;
}

- (NSString *)finalizedText:(NSString *)text
{
	return text;
}

#pragma mark Encoding

- (NSArray<NSNumber *> *)encode:(NSString *)text
{
	NSMutableArray<NSNumber *> *ids = [NSMutableArray array];
	for (NSString *segment in [self segmentsOfText:text bySpecialTokens:_specialTokens]) {
		NSNumber *special = _specialTokens[segment];
		if (special != nil) {
			[ids addObject:special];
			continue;
		}
		[self encodeSegment:[self normalizedText:segment] into:ids];
	}
	return ids;
}

- (void)encodeSegment:(NSString *)text into:(NSMutableArray<NSNumber *> *)ids
{
	if ([_pretokenization isEqualToString:@"smollm"]) {
		[self encodeIsolatingDigits:text into:ids];
		return;
	}
	if ([_pretokenization isEqualToString:@"hunyuan"]) {
		[self encodeHunyuanSegment:text into:ids];
		return;
	}
	[self encodeRun:text into:ids];
}

// Hunyuan's three Splits, each applied to every piece the one before it left. A piece no pattern
// matches, such as a digit run, is a pretoken of its own.
- (void)encodeHunyuanSegment:(NSString *)text into:(NSMutableArray<NSNumber *> *)ids
{
	static NSRegularExpression *digits;
	static NSRegularExpression *ideographs;
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		digits = [NSRegularExpression regularExpressionWithPattern:kNFKHunyuanDigitPattern options:0 error:NULL];
		ideographs = [NSRegularExpression regularExpressionWithPattern:kNFKHunyuanCJKPattern options:0 error:NULL];
	});
	for (NSString *numbered in [self piecesOfText:text isolatingMatchesOf:digits]) {
		for (NSString *scripted in [self piecesOfText:numbered isolatingMatchesOf:ideographs]) {
			for (NSString *piece in [self piecesOfText:scripted isolatingMatchesOf:_pattern]) {
				[self encodePretoken:piece into:ids];
			}
		}
	}
}

// The pieces an Isolated Split leaves: each match, and each non-empty stretch between matches.
- (NSArray<NSString *> *)piecesOfText:(NSString *)text isolatingMatchesOf:(NSRegularExpression *)pattern
{
	NSMutableArray<NSString *> *pieces = [NSMutableArray array];
	__block NSUInteger cursor = 0;
	[pattern enumerateMatchesInString:text options:0 range:NSMakeRange(0, text.length)
						   usingBlock:^(NSTextCheckingResult *match, NSMatchingFlags flags, BOOL *stop) {
		if (match.range.length == 0) {
			return;
		}
		if (match.range.location > cursor) {
			[pieces addObject:[text substringWithRange:NSMakeRange(cursor, match.range.location - cursor)]];
		}
		[pieces addObject:[text substringWithRange:match.range]];
		cursor = NSMaxRange(match.range);
	}];
	if (cursor < text.length) {
		[pieces addObject:[text substringFromIndex:cursor]];
	}
	return pieces;
}

// SmolLM's pre-tokenization isolates each digit, then splits each run between digits by the GPT-2
// pattern on its own: a whitespace run ending before a digit ends at the run's end, where the single
// pattern would hand its last space to the digit.
- (void)encodeIsolatingDigits:(NSString *)text into:(NSMutableArray<NSNumber *> *)ids
{
	static NSRegularExpression *digit;
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		digit = [NSRegularExpression regularExpressionWithPattern:@"\\p{N}" options:0 error:NULL];
	});
	__block NSUInteger cursor = 0;
	[digit enumerateMatchesInString:text options:0 range:NSMakeRange(0, text.length)
						 usingBlock:^(NSTextCheckingResult *match, NSMatchingFlags flags, BOOL *stop) {
		if (match.range.location > cursor) {
			[self encodeRun:[text substringWithRange:NSMakeRange(cursor, match.range.location - cursor)] into:ids];
		}
		[self encodeRun:[text substringWithRange:match.range] into:ids];
		cursor = NSMaxRange(match.range);
	}];
	if (cursor < text.length) {
		[self encodeRun:[text substringFromIndex:cursor] into:ids];
	}
}

- (void)encodeRun:(NSString *)text into:(NSMutableArray<NSNumber *> *)ids
{
	NSArray<NSTextCheckingResult *> *matches =
		[_pattern matchesInString:text options:0 range:NSMakeRange(0, text.length)];
	for (NSTextCheckingResult *match in matches) {
		[self encodePretoken:[text substringWithRange:match.range] into:ids];
	}
}

- (void)encodePretoken:(NSString *)pretoken into:(NSMutableArray<NSNumber *> *)ids
{
	NSString *piece = [self byteStringForPiece:pretoken];
	NSNumber *whole = _ignoresMerges ? _encoder[piece] : nil;
	if (whole != nil) {
		[ids addObject:whole];
		return;
	}
	for (NSString *token in [self mergedTokensForWord:piece]) {
		NSNumber *tokenId = _encoder[token];
		if (tokenId != nil) {
			[ids addObject:tokenId];
		}
	}
}

- (NSString *)byteStringForPiece:(NSString *)piece
{
	NSData *data = [piece dataUsingEncoding:NSUTF8StringEncoding];
	const unsigned char *bytes = data.bytes;
	unichar *characters = malloc(sizeof(unichar) * data.length);
	for (NSUInteger i = 0; i < data.length; i++) {
		characters[i] = _byteToUnicode[bytes[i]];
	}
	NSString *result = [NSString stringWithCharacters:characters length:data.length];
	free(characters);
	return result;
}

- (NSArray<NSString *> *)mergedTokensForWord:(NSString *)word
{
	NSMutableArray<NSString *> *symbols = [[self symbolsForWord:word] mutableCopy];

	while (symbols.count >= 2) {
		NSInteger bestRank = NSIntegerMax;
		NSUInteger bestIndex = NSNotFound;
		for (NSUInteger i = 0; i + 1 < symbols.count; i++) {
			NSNumber *rank = _ranks[[self pairKeyForFirst:symbols[i] second:symbols[i + 1]]];
			if (rank != nil && rank.integerValue < bestRank) {
				bestRank = rank.integerValue;
				bestIndex = i;
			}
		}
		if (bestIndex == NSNotFound) {
			break;
		}

		NSString *first = symbols[bestIndex];
		NSString *second = symbols[bestIndex + 1];
		NSMutableArray<NSString *> *merged = [NSMutableArray arrayWithCapacity:symbols.count];
		NSUInteger i = 0;
		while (i < symbols.count) {
			if (i + 1 < symbols.count && [symbols[i] isEqualToString:first] && [symbols[i + 1] isEqualToString:second]) {
				[merged addObject:[first stringByAppendingString:second]];
				i += 2;
			} else {
				[merged addObject:symbols[i]];
				i += 1;
			}
		}
		symbols = merged;
	}
	return symbols;
}

#pragma mark Decoding

- (NSString *)decode:(NSArray<NSNumber *> *)tokenIds
{
	NSMutableString *byteString = [NSMutableString string];
	for (NSNumber *tokenId in tokenIds) {
		NSString *token = _decoder[tokenId];
		if (token == nil) {
			token = [self specialTokenForId:tokenId];
		}
		if (token != nil) {
			[byteString appendString:token];
		}
	}

	NSUInteger length = byteString.length;
	unsigned char *bytes = malloc(length > 0 ? length : 1);
	NSUInteger count = 0;
	for (NSUInteger i = 0; i < length; i++) {
		NSNumber *byte = _unicodeToByte[@([byteString characterAtIndex:i])];
		if (byte != nil) {
			bytes[count++] = (unsigned char)byte.integerValue;
		}
	}
	NSString *text = [NFKTokenizer textFromUTF8Bytes:[NSData dataWithBytesNoCopy:bytes length:count freeWhenDone:YES]
							   holdingIncompleteTail:YES];
	return [self finalizedText:text];
}

- (nullable NSData *)bytesForTokenId:(NSInteger)tokenId
{
	NSString *token = _decoder[@(tokenId)] ?: [self specialTokenForId:@(tokenId)];
	if (token == nil) {
		return nil;
	}
	if (_decoder[@(tokenId)] == nil) {
		return [token dataUsingEncoding:NSUTF8StringEncoding];
	}
	NSMutableData *bytes = [NSMutableData dataWithCapacity:token.length];
	for (NSUInteger i = 0; i < token.length; i++) {
		NSNumber *byte = _unicodeToByte[@([token characterAtIndex:i])];
		if (byte != nil) {
			unsigned char value = (unsigned char)byte.integerValue;
			[bytes appendBytes:&value length:1];
		}
	}
	return bytes;
}

- (nullable NSString *)specialTokenForId:(NSNumber *)tokenId
{
	for (NSString *literal in _specialTokens) {
		if ([_specialTokens[literal] isEqualToNumber:tokenId]) {
			return literal;
		}
	}
	return nil;
}

@end
