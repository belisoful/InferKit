//
//  NFKRemoteTransportPrivate.h
//  InferKit
//

#import <InferKit/NFKRemoteTransport.h>

NS_ASSUME_NONNULL_BEGIN

@class NFKRemoteProvider;

/*! A SHA-256 fingerprint as 64 lowercase hexadecimal digits, from 64 hexadecimal digits in either case
	with or without colons or spaces between the byte pairs, or nil when the value is not one. */
NSString * _Nullable NFKRemoteNormalizedFingerprint(NSString *value);

/*! Why a pinned session will not send to url, or nil when it will or the session is not pinned: the pin
	is not 64 hexadecimal digits, or url's scheme is not secureScheme ("https", or "wss" for a socket).
	Every task a pinned session runs is checked first, so a key never leaves over a plaintext scheme. */
NSError * _Nullable NFKRemotePinPreflightError(NSURLSession *session, NSURL * _Nullable url, NSString *secureScheme);

/*! NFKRemoteTransport's pinned session for the provider's pinnedCertificateSHA256, or nil for a
	provider without a pin. Every class that builds a client from an NFKRemoteProvider sends through
	this session when it is non-nil. */
NSURLSession * _Nullable NFKRemotePinnedSessionForProvider(NFKRemoteProvider *provider);

/*! The session a reachability probe sends through by default. It keeps no cache, cookies, or credentials on disk, so opening
	those stores cannot use up a probe's short timeout. */
NSURLSession *NFKRemoteProbeSession(void);

@class NFKInferenceResult;

/*! The NFKFinishReason a provider's stop value names: OpenAI's finish_reason, Anthropic's stop_reason,
	Gemini's finishReason, or a Responses status reason. nil for a value none of them uses. */
NSString * _Nullable NFKFinishReasonForProviderValue(id _Nullable value);

/*! result with NFKOutputFinishReason set from the provider's stop value, kept to what the result holds: a
	stop beside tool calls is NFKFinishReasonToolCalls (Gemini reports STOP for a call), and a tool stop
	without any is NFKFinishReasonStop (a forced structured-output tool). An unknown value leaves result as it
	is. */
NFKInferenceResult * _Nullable NFKResultWithFinishReason(NFKInferenceResult * _Nullable result, id _Nullable value);

/*! The text up to the earliest of the stop sequences, which is what an endpoint returns when it applies
	them itself. A backend applies them to the reply for a model whose route refuses them on the wire. */
NSString *NFKRemoteTextBeforeStops(NSString *text, NSArray<NSString *> *stops);

/*! The contract keys OpenAI's prompt-cache fields carry: NFKParameterConversationKey and the four
	NFKParameterPromptCache keys. */
NSArray<NSString *> *NFKRemotePromptCacheParameterKeys(void);

/*! OpenAI's prompt-cache fields for a request's parameters: NFKParameterConversationKey as
	prompt_cache_key, NFKParameterPromptCacheRetention as prompt_cache_retention, and the TTL, mode, and
	prewarm as prompt_cache_options. Prewarm goes out only when responsesRoute is YES, since chat
	completions has no such field. A key that is unset, or set to a value of another type, sends nothing. */
NSDictionary<NSString *, id> *NFKRemotePromptCacheFields(NSDictionary<NSString *, id> *parameters, BOOL responsesRoute);

/*! The inverse, for a served route: the contract parameters a body's prompt-cache fields name. */
NSDictionary<NSString *, id> *NFKRemotePromptCacheParameters(NSDictionary *body);

@class NFKInferenceRequest;

/*! A new session identifier: ses_ and 32 lowercase hexadecimal digits from a random UUID. */
NSString *NFKRemoteNewSessionIdentifier(void);

/*! The session a request belongs to, as ses_ and 32 lowercase hexadecimal digits of a SHA-256 digest:
	of its NFKParameterConversationKey, else of its NFKInputMessages through the first user message,
	which stay the same as the conversation grows. fallback when the request has neither, or its
	messages are not JSON. The digest keeps the caller's key and text off the wire. */
NSString *NFKRemoteSessionIdentifier(NFKInferenceRequest * _Nullable request, NSString *fallback);

/*! A session identifier made once for owner and kept for its life: the session of a request that names
	no conversation, and of the follow-up requests (a poll, a cancel, a lookup) that carry no request. */
NSString *NFKRemoteOwnerSessionIdentifier(id owner);

/*! Writes the session of request under headerName, with owner's identifier as the fallback. Does
	nothing when headerName is nil or empty. */
void NFKRemoteApplySessionHeader(NSMutableURLRequest *urlRequest, NSString * _Nullable headerName,
								 NFKInferenceRequest * _Nullable request, id owner);

/*! value when it is an NSNumber, or nil. A reply field read through this never sends a number
	selector to NSNull or a string. */
static inline NSNumber * _Nullable NFKRemoteNumber(id _Nullable value)
{
	return [value isKindOfClass:NSNumber.class] ? value : nil;
}

/*! YES when value is an NSNumber that is true. NSNull, a string, and an absent field are NO. */
static inline BOOL NFKRemoteBool(id _Nullable value)
{
	return [value isKindOfClass:NSNumber.class] && [value boolValue];
}

/*! Whether a reply's "error" value reports a failure: a dictionary with an entry, or a string with a
	character. A null, an empty object, an empty string, and a value of another class report none. */
static inline BOOL NFKRemoteReportsError(id _Nullable value)
{
	return ([value isKindOfClass:NSDictionary.class] && [(NSDictionary *)value count] > 0)
		|| ([value isKindOfClass:NSString.class] && [(NSString *)value length] > 0);
}

/*! A form field's text for a value: true or false for a Boolean, the description for every other
	value. A Boolean NSNumber describes itself as 1 or 0, which a service reads as a number. */
static inline NSString *NFKRemoteFormFieldText(id value)
{
	if ([value isKindOfClass:NSNumber.class] && CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID()) {
		return [value boolValue] ? @"true" : @"false";
	}
	return [value description];
}

@interface NFKRemoteTransport (NFKPrivate)

/*! object as JSON data, or nil with a kNFKError_InferenceMissingInput error when it is not a valid JSON
	object: a date, a URL, data, or a non-finite number among its values. NSJSONSerialization raises
	on those, so every request body built from a caller's parameters is encoded here. */
+ (nullable NSData *)JSONDataWithObject:(id)object error:(NSError * _Nullable *)outError;

/*! One attempt, with no retry, for a caller that answers a busy server by going elsewhere. A failure
	with no response is kNFKError_RemoteUnreachable, as from sendRequest:session:response:error:. */
+ (nullable NSData *)sendOnce:(NSURLRequest *)request
					  session:(NSURLSession *)session
					 response:(NSHTTPURLResponse * _Nullable * _Nullable)outResponse
						error:(NSError * _Nullable *)outError;

@end

NS_ASSUME_NONNULL_END
