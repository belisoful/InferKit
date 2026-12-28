//
//  NFKHTTPServer.h
//  InferKit
//

#import <Foundation/Foundation.h>
#import <Security/Security.h>

NS_ASSUME_NONNULL_BEGIN

/*! One HTTP request as the listener parsed it. Header names are lowercased. */
@interface NFKHTTPRequest : NSObject
@property (nonatomic, copy, readonly) NSString *method;
/*! The percent-decoded path, without the query. */
@property (nonatomic, copy, readonly) NSString *path;
@property (nonatomic, copy, readonly) NSDictionary<NSString *, NSString *> *query;
@property (nonatomic, copy, readonly) NSDictionary<NSString *, NSString *> *headers;
@property (nonatomic, copy, readonly) NSData *body;
/*! Whether the peer's address is a loopback address, which is to say the client runs on this machine. */
@property (nonatomic, readonly) BOOL fromLoopback;
/*! The peer's IP address as text; an IPv4-mapped IPv6 address reads as its IPv4 address. */
@property (nonatomic, copy, readonly) NSString *clientAddress;
/*! Whether the request is the first its connection carried. */
@property (nonatomic, readonly) BOOL firstOnConnection;
/*! The name of the server key the request presented, set by the server's key check; nil when it
	presented none the server holds. */
@property (nonatomic, copy, nullable) NSString *keyName;
- (nullable NSString *)valueForHeader:(NSString *)name;
@end

/*! One part of a multipart/form-data body. */
@interface NFKHTTPFormPart : NSObject
@property (nonatomic, copy, readonly) NSString *name;
@property (nonatomic, copy, readonly, nullable) NSString *filename;
@property (nonatomic, copy, readonly, nullable) NSString *contentType;
@property (nonatomic, copy, readonly) NSData *data;
/*! The part's bytes as UTF-8 text. */
@property (nonatomic, copy, readonly) NSString *stringValue;
@end

/*! The parts of a multipart/form-data request, or nil when the body is not one or is malformed. */
NSArray<NFKHTTPFormPart *> * _Nullable NFKHTTPFormParts(NFKHTTPRequest *request);

/*!
	@class      NFKHTTPWebSocket
	@abstract   A connection a request upgraded to a WebSocket (RFC 6455).
	@discussion The handlers run on the connection's queue, in the order messages arrive, and must not block
				it. A message arrives whole, its fragments joined. A ping is answered with a pong. A client
				frame without a mask, with a reserved opcode or bits, or with text that is not UTF-8 closes the
				socket with 1002 or 1007, and a message past the listener's maximumBodyBytes with 1009.
				closeHandler runs once, when either side closes or the connection drops. The send methods may
				be called from any thread; the frames reach the connection in call order.
*/
@interface NFKHTTPWebSocket : NSObject
/*! Receives each binary message as binary, or each text message as text. */
@property (nonatomic, copy, nullable) void (^messageHandler)(NSData * _Nullable binary, NSString * _Nullable text);
@property (nonatomic, copy, nullable) void (^closeHandler)(void);
@property (nonatomic, readonly) BOOL closed;
- (void)sendText:(NSString *)text;
- (void)sendBinary:(NSData *)data;
/*! Sends a close frame with code and reason, then ends the connection. */
- (void)closeWithCode:(uint16_t)code reason:(nullable NSString *)reason;
@end

/*!
	@class      NFKHTTPResponse
	@abstract   The writer for one request's reply.
	@discussion Every method may be called from any thread; the writes reach the connection in call
				order. A reply is either whole (sendStatus:headers:body:) or streamed with chunked
				transfer encoding (beginStream…, sendStreamData:, endStream). disconnectHandler runs
				at most once, when the client goes away before the reply ends; one set after the
				client has gone runs at once, and one set after the reply ends never runs and is
				not kept.
*/
@interface NFKHTTPResponse : NSObject
@property (nonatomic, readonly) BOOL headersSent;
@property (nonatomic, readonly) BOOL finished;
@property (nonatomic, readonly) BOOL disconnected;
@property (nonatomic, copy, nullable) void (^disconnectHandler)(void);
/*! Header fields added to the reply's head, read when the head is written, so they describe that
	moment. A field the send names itself takes precedence. */
@property (nonatomic, copy, nullable) NSDictionary<NSString *, NSString *> * _Nullable (^headerProvider)(void);
- (void)sendStatus:(NSInteger)status headers:(nullable NSDictionary<NSString *, NSString *> *)headers body:(nullable NSData *)body;
- (void)sendStatus:(NSInteger)status JSONObject:(id)object headers:(nullable NSDictionary<NSString *, NSString *> *)headers;
- (void)beginStreamWithStatus:(NSInteger)status headers:(nullable NSDictionary<NSString *, NSString *> *)headers;
- (void)sendStreamData:(NSData *)data;
/*! A server-sent event: "data: <payload>" and the blank line that ends it. */
- (void)sendEventData:(NSString *)payload;
/*! A named server-sent event: "event: <name>", "data: <payload>", and the blank line that ends it. */
- (void)sendEventNamed:(NSString *)name data:(NSString *)payload;
- (void)endStream;
/*! Answers the request's WebSocket upgrade with 101 Switching Protocols, and the connection becomes a
	socket.
	- configure sets the socket's handlers. It runs once, on the calling thread, before the 101 goes out,
	  so the handlers receive the client's first message and its close.
	- The client is gone by the time the socket opens → closeHandler runs.
	- The request is not a GET carrying Upgrade: websocket, Connection: Upgrade, Sec-WebSocket-Version: 13,
	  and a Sec-WebSocket-Key → 400 is answered, and configure does not run. */
- (void)acceptWebSocketForRequest:(NFKHTTPRequest *)request
						configure:(void (NS_NOESCAPE ^)(NFKHTTPWebSocket *socket))configure;
@end

typedef void (^NFKHTTPRequestHandler)(NFKHTTPRequest *request, NFKHTTPResponse *response);

/*!
	@class      NFKHTTPListener
	@abstract   An HTTP/1.1 server over Network.framework.
	@discussion Keeps connections alive, answers Expect: 100-continue, reads Content-Length and chunked
				request bodies, and serves one request at a time per connection. A connection whose
				client closes it while a reply is pending fires that reply's disconnectHandler, which
				is how a served run learns to stop. The handler runs on the connection's queue and
				must not block it.
*/
@interface NFKHTTPListener : NSObject
- (instancetype)init NS_UNAVAILABLE;
- (instancetype)initWithHandler:(NFKHTTPRequestHandler)handler NS_DESIGNATED_INITIALIZER;

@property (nonatomic, assign) uint16_t port;
@property (nonatomic, assign) BOOL loopbackOnly;
/*! A SecIdentityRef; when set, the listener speaks TLS with it. */
@property (nonatomic, strong, nullable) id TLSIdentity;
/*! The lowest TLS version served with TLSIdentity set: tls_protocol_version_TLSv13, the default, or
	tls_protocol_version_TLSv12. Any other value serves TLS 1.3. */
@property (nonatomic, assign) tls_protocol_version_t minimumTLSVersion;
/*! The Bonjour service type to advertise under, or nil for none. */
@property (nonatomic, copy, nullable) NSString *serviceType;
/*! The advertised name; nil lets the system use the computer's name. */
@property (nonatomic, copy, nullable) NSString *serviceName;
@property (nonatomic, copy, nullable) NSDictionary<NSString *, NSString *> *TXTRecord;
@property (nonatomic, assign) NSUInteger maximumBodyBytes;
@property (nonatomic, assign) NSTimeInterval idleTimeout;

/*! The port the listener is bound to once started. */
@property (nonatomic, readonly) uint16_t boundPort;

/*! Binds and starts listening; blocks until the listener is ready or has failed. */
- (BOOL)startWithError:(NSError * _Nullable *)outError;
/*! Stops listening and closes every connection. Returns once the port is free, or after 2 seconds;
	called on a listener's queue, it returns at once. */
- (void)stop;
@end

NS_ASSUME_NONNULL_END
