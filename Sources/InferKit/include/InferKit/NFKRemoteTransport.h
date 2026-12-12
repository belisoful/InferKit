//
//  NFKRemoteTransport.h
//  InferKit
//

#ifndef NFKRemoteTransport_h
#define NFKRemoteTransport_h

#import <Foundation/Foundation.h>
#import <InferKit/NFKRemoteProvider.h>
#import <InferKit/NFKErrors.h>

NS_ASSUME_NONNULL_BEGIN

/*! The Anthropic API version the remote classes send when a caller sets no other. */
extern NSString * const NFKAnthropicAPIVersion;

/*! userInfo keys on an error built from a failing HTTP status. Introduced in InferKit 0.4.0. */
/*! The HTTP status the provider answered with (NSNumber). */
extern NSString * const NFKRemoteErrorStatusCodeKey;
/*! The body the provider sent with the status (NSString), which is where it explains itself. */
extern NSString * const NFKRemoteErrorBodyKey;
/*! When the provider says to try again (NSDate), from its Retry-After header; absent when it named
	none. Present only on kNFKError_InferenceRateLimited. */
extern NSString * const NFKRemoteErrorRetryAfterKey;

/*! What a streamed request ends with: the response, the body collected when the status was not a
	success (the provider's explanation), and the transport error when the connection failed. */
typedef void (^ NS_SWIFT_SENDABLE NFKRemoteStreamCompletion)(NSHTTPURLResponse * _Nullable response,
										  NSData * _Nullable errorBody,
										  NSError * _Nullable error);

/*!
	@class      NFKRemoteTransport
	@abstract   The HTTP plumbing every remote class shares.
	@discussion The remote classes each perform a request, authorize it in the provider's header
				style, and turn a failing status into an error; this class holds those steps once,
				for blocking requests and for streamed ones. Each remote class keeps its own
				overridable seam that delegates here by default, so a test stubs one class without
				touching the others. Introduced in InferKit 0.3.0.

				A blocking request is retried on a rate limit, a gateway error, or an overload (429,
				502, 503, 504, 529): retryAttempts more tries, each after the Retry-After the provider
				names or an exponential delay from half a second, and never after a delay above
				maximumRetryDelay, where waiting would cost more than failing. A refused connection
				is not retried: a server that is not there is an answer in itself.
*/
@interface NFKRemoteTransport : NSObject

- (instancetype)init NS_UNAVAILABLE;

/*! Further attempts after a rate limit or gateway error. Defaults to 2, so three tries in all. */
@property (class, nonatomic, assign) NSUInteger retryAttempts;

/*! The longest wait before a retry, in seconds. Defaults to 8. A longer Retry-After ends the retries. */
@property (class, nonatomic, assign) NSTimeInterval maximumRetryDelay;

/*!
	@method     sendRequest:session:response:error:
	@abstract   Performs the request on the session and blocks until it completes, retrying as above.
	@discussion Returns the body data, or nil with an error. A failure that produced no response at all
				(the host is down, the connection was refused) is reported as
				kNFKError_RemoteUnreachable with the URL-loading error under NSUnderlyingErrorKey, so a
				caller can tell a server that is not running from one that answered with an error.
*/
+ (nullable NSData *)sendRequest:(NSURLRequest *)request
						 session:(NSURLSession *)session
						response:(NSHTTPURLResponse * _Nullable * _Nullable)outResponse
						   error:(NSError * _Nullable *)outError;

/*!
	@method     streamRequest:session:lineHandler:completionHandler:
	@abstract   Performs a request whose reply arrives as lines, delivering each as it does.
	@discussion The shape of server-sent events and of newline-delimited JSON alike. lineHandler runs
				once per complete line, without its newline, on the session's delegate queue; a
				success status streams, while any other status is collected whole and handed to the
				completion as errorBody, since a provider explains a rejected request in a JSON body.
				A connection failure arrives as kNFKError_RemoteUnreachable. The
				returned block cancels the request; a cancelled request completes with
				NSURLErrorCancelled. The session's configuration is reused, so a caller's proxy or
				headers carry over, and so does the pin of a session from
				sessionWithPinnedCertificateSHA256:. A lineHandler that raises an Objective-C exception
				ends the stream: no further line arrives, and the completion receives
				kNFKError_InferenceBackendFailure naming the exception. The completion runs exactly
				once. An exception it raises is caught and logged as a fault, so a completion that
				finishes a job guards its own work and ends the job on its own error path.
*/
+ (void (^ NS_SWIFT_SENDABLE)(void))streamRequest:(NSURLRequest *)request
						session:(NSURLSession *)session
					lineHandler:(void (^ NS_SWIFT_SENDABLE)(NSString *line))lineHandler
			  completionHandler:(NFKRemoteStreamCompletion)completionHandler;

/*!
	@method     SSEDataForLine:
	@abstract   The payload of a server-sent-events data line, or nil for any other line.
	@discussion A stream's comments, event names, and blank separators answer nil; "data: [DONE]"
				answers the literal "[DONE]", which the OpenAI stream ends with.
*/
+ (nullable NSString *)SSEDataForLine:(NSString *)line;

/*!
	@method     authorizeRequest:apiKey:style:
	@abstract   Adds the credential headers a provider style expects.
	@discussion An OpenAI-compatible provider takes a Bearer token. Anthropic takes the key as
				x-api-key and requires an anthropic-version header, set here to NFKAnthropicAPIVersion.
				Black Forest Labs takes it as x-key, and ElevenLabs as xi-api-key.
				A nil or empty key adds no credential, which is what a local server wants.
*/
+ (void)authorizeRequest:(NSMutableURLRequest *)request
				  apiKey:(nullable NSString *)apiKey
				   style:(NFKRemoteAPIStyle)style;

/*!
	@method     errorForResponse:data:
	@abstract   Returns an error for a status outside 200–299, or nil when the response is acceptable.
	@discussion The code says what a caller does about the status. A rate limit, a quota, or an
				overload (429, 402, 529) is kNFKError_InferenceRateLimited: the request is fine and a
				later one may succeed, and the provider's Retry-After rides under
				NFKRemoteErrorRetryAfterKey as a date. A request the provider will not take as written
				(400, 413, 422) is kNFKError_InferenceRefused: sending it again gives the same answer,
				which is also where an OpenAI-compatible content-policy rejection arrives. Every other
				status, a rejected key, an unknown model, a missing path, a server fault, is
				kNFKError_InferenceBackendFailure. The description carries the status and the body,
				and both ride under NFKRemoteErrorStatusCodeKey and NFKRemoteErrorBodyKey. An
				NFKInferenceServer names the served run's own code in its error body
				(error.inferkit_domain and error.inferkit_code), and that code is taken over the
				status's. Since a blocking send retries 429 and 529 first, the error a caller sees is
				the last answer.
*/
+ (nullable NSError *)errorForResponse:(nullable NSHTTPURLResponse *)response
								  data:(nullable NSData *)data;

/*! An error in NFKInferenceErrorDomain with the given code and description. */
+ (NSError *)errorWithCode:(NFKInferenceError)code reason:(NSString *)reason;

/*!
	@method     sessionWithPinnedCertificateSHA256:
	@abstract   A session that trusts a server only when its certificate has this SHA-256 fingerprint.
	@discussion The fingerprint is the SHA-256 digest of the server's leaf certificate in DER, as 64
				hexadecimal digits in either case, with or without colons or spaces between the byte
				pairs: NFKServerIdentity's SHA256Fingerprint and colonSeparatedSHA256Fingerprint
				both work. Set the session as any remote class's session to pin that class.

				Through a pinned session:
				- A server whose leaf certificate matches is trusted. The match replaces the system's
				  evaluation of the chain, the host name, and the dates, so a self-signed
				  certificate reached by any name or address is trusted.
				- A server whose certificate does not match is refused before the request is sent.
				  The failure is kNFKError_RemoteUnreachable whose underlying error is
				  NSURLErrorServerCertificateUntrusted, for blocking and streamed requests alike.
				- A request or redirect to a URL that is not https is refused unsent, with
				  kNFKError_InferenceBackendFailure, so a credential never crosses in clear text.
				- A fingerprint that is not 64 hexadecimal digits matches no server, and every
				  request fails with kNFKError_InferenceBackendFailure naming it.

				Calls with the same fingerprint return the same session, built on the default
				configuration, so a client created per request does not create a session per request.
				Introduced in InferKit 0.4.0.
*/
+ (NSURLSession *)sessionWithPinnedCertificateSHA256:(NSString *)fingerprint;

/*! A pinned session as sessionWithPinnedCertificateSHA256: builds it, on the caller's configuration
	(a timeout, a proxy, extra headers). Each call creates a new session. Introduced in InferKit 0.4.0. */
+ (NSURLSession *)sessionWithPinnedCertificateSHA256:(NSString *)fingerprint
									   configuration:(NSURLSessionConfiguration *)configuration;

/*! The fingerprint a pinned session trusts, as 64 lowercase hexadecimal digits (or as given when it
	is malformed), or nil for a session that is not pinned. Introduced in InferKit 0.4.0. */
+ (nullable NSString *)pinnedCertificateSHA256ForSession:(NSURLSession *)session;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKRemoteTransport_h */
