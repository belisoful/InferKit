//
//  NFKSpeechSynthesisCompletion.h
//  InferKit
//
//  Private to the speech-synthesis backend, and reachable from the tests by relative path so the
//  cancelled branch can be exercised: nothing in AVSpeechSynthesizer's public API cancels a write in
//  progress.
//

#import <Foundation/Foundation.h>
#import <AVFoundation/AVFoundation.h>

NS_ASSUME_NONNULL_BEGIN

/*!
	@class      NFKSpeechSynthesisCompletion
	@abstract   Reports that the synthesizer has stopped writing an utterance, and whether it finished.
	@discussion The synthesizer signals the end of a write two ways, and which one it uses depends on
				the OS. macOS 26 delivers a final zero-length buffer to the write callback. macOS 27
				delivers nothing to that callback and calls the delegate instead (measured on 27.3:
				114 buffers, 20883 frames, zero zero-length buffers, `didFinishSpeechUtterance` at the
				same 0.52 s as the last buffer). A caller that waits for one signal alone waits out its
				whole deadline on the other OS, so the backend takes both.

				A cancelled utterance stops early with whatever was written already, so it is reported
				apart from a finished one. Introduced in InferKit 0.4.0.
*/
@interface NFKSpeechSynthesisCompletion : NSObject <AVSpeechSynthesizerDelegate>

/*! Called when the write stops. `cancelled` is YES when the utterance ended early. */
@property (nonatomic, copy, nullable) void (^whenStopped)(BOOL cancelled);

@end

NS_ASSUME_NONNULL_END
