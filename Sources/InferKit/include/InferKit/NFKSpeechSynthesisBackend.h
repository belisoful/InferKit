//
//  NFKSpeechSynthesisBackend.h
//  InferKit
//

#ifndef NFKSpeechSynthesisBackend_h
#define NFKSpeechSynthesisBackend_h

#import <Foundation/Foundation.h>
#import "NFKInferenceBackend.h"

NS_ASSUME_NONNULL_BEGIN

/*! The speaking rate of one request (NSNumber), AVFoundation's scale from 0, its slowest rate
	(AVSpeechUtteranceMinimumSpeechRate), to 1, its fastest. 0.5 is the system's default rate.
	Introduced in InferKit 0.4.0. */
extern NSString * const NFKSpeechSynthesisParameterRate;
/*! The pitch multiplier of one request (NSNumber), 0.5 to 2. Introduced in InferKit 0.4.0. */
extern NSString * const NFKSpeechSynthesisParameterPitch;
/*! The volume of one request (NSNumber), 0 to 1. Introduced in InferKit 0.4.0. */
extern NSString * const NFKSpeechSynthesisParameterVolume;

/*!
	@class      NFKSpeechSynthesisBackend
	@abstract   Speaks text with the system's own voices, through AVFoundation.
	@discussion The same contract `NFKRemoteSpeechBackend` and the MLX voices answer, from voices the
				machine already has. There is nothing to download and no key to hold, which is what
				makes it the sensible default for an app that wants speech at all rather than a
				particular voice.

				NFKInputPrompt in. An NFKAudioAsset under NFKOutputAudio, a Core Audio Format (.caf)
				file of linear PCM written to the temporary directory. The asset states the file's
				sample rate, channel count, and duration, which are the voice's own: voices differ
				in rate.

				`voiceIdentifier` names a voice; `availableVoices` lists what the machine has, each
				entry an identifier a caller can set. Without one, the voice follows `language`, and
				without that, the user's own setting. `rate`, `pitch`, and `volume` are AVFoundation's
				own scales. The properties are the defaults a request overrides: NFKParameterVoice,
				NFKParameterSourceLanguage, and the NFKSpeechSynthesisParameter* keys set them for that
				request alone. A value of the wrong type or outside its range is refused with
				kNFKError_InferenceUnsupported.

				A chosen voice, a cloned voice, or a voice the machine does not have is Kokoro or
				Chatterbox in InferKitMLX. Personal Voice belongs to the person, so the system only
				offers it once they have allowed it; this backend reports it in availableVoices when
				they have. Introduced in InferKit 0.4.0.
*/
@interface NFKSpeechSynthesisBackend : NSObject <NFKInferenceBackend>

/*! The voice to speak with, by identifier. nil follows `language`. */
@property (nonatomic, copy, nullable) NSString *voiceIdentifier;

/*! The language to pick a voice for, BCP-47. nil follows the user's setting. */
@property (nonatomic, copy, nullable) NSString *language;

/*! Speaking rate, AVFoundation's scale from 0 (slowest) to 1 (fastest).
	AVSpeechUtteranceDefaultSpeechRate, 0.5, by default. */
@property (nonatomic) double rate;

/*! Pitch multiplier, 0.5 to 2. 1 by default. */
@property (nonatomic) double pitch;

/*! Volume, 0 to 1. 1 by default. */
@property (nonatomic) double volume;

/*! The voices this machine has, as identifiers. */
@property (class, nonatomic, readonly, copy) NSArray<NSString *> *availableVoices;

+ (instancetype)backend;

@end

NS_ASSUME_NONNULL_END

#endif /* NFKSpeechSynthesisBackend_h */
