//
//  NFKWebRTCRuntime.m
//  InferKit
//

#import <InferKit/NFKWebRTCRuntime.h>
#import <InferKit/NFKErrors.h>
#import "NFKWebRTCInterface.h"

@interface NFKWebRTCRuntime ()
@property (nonatomic, readwrite, copy) NSString *classPrefix;
@property (nonatomic, readwrite, copy) NSURL *libraryURL;
@end

@implementation NFKWebRTCRuntime

+ (BOOL)isAvailable
{
	return [self availableRuntimeWithError:NULL] != nil;
}

+ (nullable instancetype)availableRuntimeWithError:(NSError **)outError
{
	NSError *failure = nil;
	NFKWebRTCRuntime *loaded = [self runtimeWithFrameworkURL:nil classPrefix:nil error:&failure];
	if (loaded != nil) {
		return loaded;
	}
	for (NSURL *frameworkURL in [self embeddedFrameworkURLs]) {
		NFKWebRTCRuntime *embedded = [self runtimeWithFrameworkURL:frameworkURL classPrefix:nil error:&failure];
		if (embedded != nil) {
			return embedded;
		}
	}
	if (outError != NULL) {
		*outError = failure;
	}
	return nil;
}

+ (NSArray<NSURL *> *)embeddedFrameworkURLs
{
	NSURL *directory = NSBundle.mainBundle.privateFrameworksURL;
	NSMutableArray<NSURL *> *urls = [NSMutableArray array];
	for (NSString *name in @[ @"WebRTC.framework", @"LiveKitWebRTC.framework" ]) {
		NSURL *url = [directory URLByAppendingPathComponent:name isDirectory:YES];
		if (url != nil && [url checkResourceIsReachableAndReturnError:NULL]) {
			[urls addObject:url];
		}
	}
	return urls;
}

+ (nullable instancetype)runtimeWithFrameworkURL:(nullable NSURL *)frameworkURL
									 classPrefix:(nullable NSString *)classPrefix
										   error:(NSError **)outError
{
	if (frameworkURL != nil && ![self loadFrameworkAtURL:frameworkURL error:outError]) {
		return nil;
	}
	NSArray<NSString *> *prefixes = classPrefix != nil ? @[ classPrefix ] : @[ @"RTC", @"LKRTC" ];
	NSString *missing = nil;
	for (NSString *prefix in prefixes) {
		Class factory = NSClassFromString([prefix stringByAppendingString:@"PeerConnectionFactory"]);
		if (factory == Nil) {
			continue;
		}
		NSString *requirement = [self missingRequirementForPrefix:prefix];
		if (requirement == nil) {
			NFKWebRTCRuntime *runtime = [[self alloc] initWithClassPrefix:prefix libraryURL:[NSBundle bundleForClass:factory].bundleURL];
			return runtime;
		}
		missing = missing ?: requirement;
	}
	NSString *reason = missing != nil
		? [NSString stringWithFormat:@"The libwebrtc build in this process has no %@, which InferKit calls. Embed a current build.", missing]
		: [NSString stringWithFormat:@"libwebrtc is not in this process: no class is named %@PeerConnectionFactory. "
		   @"Embed a WebRTC framework in the app, or load one with runtimeWithFrameworkURL:classPrefix:error:.",
		   [prefixes componentsJoinedByString:@"PeerConnectionFactory or "]];
	[self refuseWithReason:reason underlyingError:nil error:outError];
	return nil;
}

+ (BOOL)loadFrameworkAtURL:(NSURL *)url error:(NSError **)outError
{
	NSBundle *bundle = [NSBundle bundleWithURL:url];
	if (bundle == nil) {
		return [self refuseWithReason:[NSString stringWithFormat:@"No framework is at %@.", url.path] underlyingError:nil error:outError];
	}
	NSError *loadError = nil;
	if (![bundle loadAndReturnError:&loadError]) {
		return [self refuseWithReason:[NSString stringWithFormat:@"%@ did not load: %@", url.lastPathComponent, loadError.localizedDescription]
					  underlyingError:loadError error:outError];
	}
	return YES;
}

+ (BOOL)refuseWithReason:(NSString *)reason underlyingError:(nullable NSError *)underlyingError error:(NSError **)outError
{
	if (outError != NULL) {
		NSMutableDictionary *userInfo = [NSMutableDictionary dictionaryWithObject:reason forKey:NSLocalizedDescriptionKey];
		userInfo[NSUnderlyingErrorKey] = underlyingError;
		*outError = [NSError errorWithDomain:NFKInferenceErrorDomain code:kNFKError_InferenceUnsupported userInfo:userInfo];
	}
	return NO;
}

/*! The classes InferKit creates or receives, by the name after the prefix, with the methods it calls. */
+ (NSDictionary<NSString *, NSArray<NSString *> *> *)requirements
{
	return @{
		@"PeerConnectionFactory": @[ @"initWithEncoderFactory:decoderFactory:audioDevice:", @"audioSourceWithConstraints:",
									 @"audioTrackWithSource:trackId:", @"videoSource", @"videoTrackWithSource:trackId:",
									 @"peerConnectionWithConfiguration:constraints:delegate:", @"rtpSenderCapabilitiesForKind:" ],
		@"DefaultVideoEncoderFactory": @[ @"init" ],
		@"DefaultVideoDecoderFactory": @[ @"init" ],
		@"Configuration": @[ @"setIceServers:", @"setSdpSemantics:" ],
		@"MediaConstraints": @[ @"initWithMandatoryConstraints:optionalConstraints:" ],
		@"PeerConnection": @[ @"localDescription", @"iceGatheringState", @"addTrack:streamIds:", @"addTransceiverWithTrack:init:",
							  @"dataChannelForLabel:configuration:", @"offerForConstraints:completionHandler:",
							  @"setLocalDescription:completionHandler:", @"setRemoteDescription:completionHandler:", @"close" ],
		@"RtpTransceiverInit": @[ @"setDirection:" ],
		@"RtpTransceiver": @[ @"setCodecPreferences:error:" ],
		@"RtpCapabilities": @[ @"codecs" ],
		@"RtpCodecCapability": @[ @"name" ],
		@"SessionDescription": @[ @"initWithType:sdp:", @"sdp" ],
		@"DataChannelConfiguration": @[ @"init" ],
		@"DataChannel": @[ @"setDelegate:", @"readyState", @"sendData:", @"close" ],
		@"DataBuffer": @[ @"initWithData:isBinary:", @"data", @"isBinary" ],
		@"VideoSource": @[ @"capturer:didCaptureVideoFrame:" ],
		@"VideoCapturer": @[ @"initWithDelegate:" ],
		@"VideoFrame": @[ @"initWithBuffer:rotation:timeStampNs:" ],
		@"CVPixelBuffer": @[ @"initWithPixelBuffer:" ],
	};
}

+ (nullable NSString *)missingRequirementForPrefix:(NSString *)prefix
{
	NSDictionary<NSString *, NSArray<NSString *> *> *requirements = [self requirements];
	for (NSString *suffix in [requirements.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
		NSString *name = [prefix stringByAppendingString:suffix];
		Class found = NSClassFromString(name);
		if (found == Nil) {
			return [NSString stringWithFormat:@"%@ class", name];
		}
		for (NSString *selector in requirements[suffix]) {
			if (![found instancesRespondToSelector:NSSelectorFromString(selector)]) {
				return [NSString stringWithFormat:@"-[%@ %@]", name, selector];
			}
		}
	}
	return nil;
}

- (instancetype)initWithClassPrefix:(NSString *)classPrefix libraryURL:(NSURL *)libraryURL
{
	self = [super init];
	if (self != nil) {
		_classPrefix = [classPrefix copy];
		_libraryURL = [libraryURL copy];
	}
	return self;
}

- (Class)classNamed:(NSString *)suffix
{
	return NSClassFromString([self.classPrefix stringByAppendingString:suffix]);
}

@end
