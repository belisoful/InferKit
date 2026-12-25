//
//  NFKWebRTCRuntime.h
//  InferKit
//

#ifndef NFKWebRTCRuntime_h
#define NFKWebRTCRuntime_h

#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/*!
	@class      NFKWebRTCRuntime
	@abstract   A libwebrtc build found in the running process or loaded into it.
	@discussion InferKit neither links nor ships libwebrtc. An app that wants a WebRTC session embeds a
				build of its choice, and this class finds that build by its Objective-C class names at
				run time. An app without one builds, links, and launches the same, and every lookup here
				returns nil with kNFKError_InferenceUnsupported in NFKInferenceErrorDomain, whose
				description names what is missing.

				- A build's classes carry a prefix. Upstream's is RTC (RTCPeerConnectionFactory), and
				  LiveKit's build uses LKRTC. A lookup with no prefix tries both.
				- A build is accepted when it has every class and method InferKit calls. An older or
				  trimmed build is refused with the first one it lacks.
				- iOS and tvOS load code from the app's own bundle alone. On macOS an app under the
				  hardened runtime's library validation loads frameworks signed by Apple or by its own
				  team.
				Introduced in InferKit 0.4.0.
*/
@interface NFKWebRTCRuntime : NSObject

/*! Whether availableRuntimeWithError: finds a build. The first call may load an embedded framework.
	Introduced in InferKit 0.4.0. */
@property (class, nonatomic, readonly, getter=isAvailable) BOOL available;

/*! The prefix of the build's class names, such as RTC. Introduced in InferKit 0.4.0. */
@property (nonatomic, readonly, copy) NSString *classPrefix;

/*! The framework or program that holds the build's classes. Introduced in InferKit 0.4.0. */
@property (nonatomic, readonly, copy) NSURL *libraryURL;

/*!
	@method     availableRuntimeWithError:
	@abstract   The libwebrtc build this process has, or nil when it has none.
	@discussion Looks for classes already in the process, then loads WebRTC.framework or
				LiveKitWebRTC.framework from the app's embedded frameworks. Introduced in InferKit 0.4.0.
*/
+ (nullable instancetype)availableRuntimeWithError:(NSError * _Nullable *)outError;

/*!
	@method     runtimeWithFrameworkURL:classPrefix:error:
	@abstract   A libwebrtc build at a location, or under a class prefix, of the caller's choice.
	@param      frameworkURL The framework to load, or nil to look among the classes already loaded.
				Loading runs the framework's code in this process, so name one the app trusts.
	@param      classPrefix The prefix of its class names, or nil to try RTC and LKRTC.
	@param      outError Why no build was found.
	@discussion Introduced in InferKit 0.4.0.
*/
+ (nullable instancetype)runtimeWithFrameworkURL:(nullable NSURL *)frameworkURL
									 classPrefix:(nullable NSString *)classPrefix
										   error:(NSError * _Nullable *)outError;

- (instancetype)init NS_UNAVAILABLE;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKWebRTCRuntime_h */
