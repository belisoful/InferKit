//
//  NFKRemoteDocumentedVoices.h
//  InferKit
//

#import <InferKit/NFKRemoteSpeechBackend.h>

NS_ASSUME_NONNULL_BEGIN

/*! The voices the documentation of the service behind endpointURL lists for modelName, in its order,
	or nil for a service or a model without a documented set. OpenAI, Groq, and Alibaba Model Studio
	publish a fixed set and serve no voice list. */
NSArray<NFKRemoteVoice *> * _Nullable NFKRemoteDocumentedVoices(NFKRemoteSpeechAPIStyle style, NSURL * _Nullable endpointURL,
																 NSString * _Nullable modelName);

NS_ASSUME_NONNULL_END
