//
//  NFKSpeechRecognitionBackend.m
//  InferKit
//

#import "NFKSpeechRecognitionBackend.h"
#import "NFKInferenceKeys.h"
#import "NFKInferenceRequest.h"
#import "NFKInferenceResult.h"
#import "NFKInferenceJob.h"
#import "NFKAudioAsset.h"
#import "NFKAudioSegment.h"
#import "NFKErrors.h"
#import "NFKJobGuard.h"

// Apple ships no speech recognizer on tvOS, so the class is there and says so rather than the
// header changing shape per platform.
#if TARGET_OS_TV
	#define NFK_HAS_SPEECH_RECOGNITION 0
#else
	#define NFK_HAS_SPEECH_RECOGNITION 1
	#import <Speech/Speech.h>
#endif

@interface NFKSpeechRecognitionBackend ()
@property (nonatomic, copy, nullable) NSLocale *explicitLocale;
@end

@implementation NFKSpeechRecognitionBackend

+ (instancetype)backend
{
	return [[self alloc] init];
}

+ (instancetype)backendWithLocale:(NSLocale *)locale
{
	NFKSpeechRecognitionBackend *backend = [[self alloc] init];
	backend.locale = locale;
	return backend;
}

- (instancetype)init
{
	self = [super init];
	if (self != nil) {
		_requiresOnDeviceRecognition = YES;
		_addsPunctuation = YES;
	}
	return self;
}

- (NSLocale *)locale
{
	return self.explicitLocale ?: NSLocale.currentLocale;
}

- (void)setLocale:(nullable NSLocale *)locale
{
	self.explicitLocale = locale;
}

- (NSString *)backendIdentifier
{
	return @"apple-speech";
}

- (NSSet<NSString *> *)supportedInputKeys
{
	return [NSSet setWithObject:NFKInputAudio];
}

- (NSSet<NSString *> *)supportedOutputKeys
{
	return [NSSet setWithArray:@[ NFKOutputText, NFKOutputSegments ]];
}

- (NSSet<NSString *> *)supportedParameterKeys
{
	return [NSSet setWithObject:NFKParameterSourceLanguage];
}

+ (BOOL)isAuthorized
{
#if NFK_HAS_SPEECH_RECOGNITION
	return SFSpeechRecognizer.authorizationStatus == SFSpeechRecognizerAuthorizationStatusAuthorized;
#else
	return NO;
#endif
}

/*! The main bundle's NSSpeechRecognitionUsageDescription. A test overrides it. */
+ (nullable NSString *)usageDescription
{
	return [NSBundle.mainBundle objectForInfoDictionaryKey:@"NSSpeechRecognitionUsageDescription"];
}

+ (void)requestAuthorizationWithCompletionHandler:(void (^)(BOOL authorized))handler
{
#if NFK_HAS_SPEECH_RECOGNITION
	// The Speech framework ends a process that asks without a usage description.
	if (self.usageDescription == nil) {
		handler(NO);
		return;
	}
	[SFSpeechRecognizer requestAuthorization:^(SFSpeechRecognizerAuthorizationStatus status) {
		handler(status == SFSpeechRecognizerAuthorizationStatusAuthorized);
	}];
#else
	handler(NO);
#endif
}

- (BOOL)isReady
{
#if NFK_HAS_SPEECH_RECOGNITION
	if (!self.class.isAuthorized) {
		return NO;
	}
	SFSpeechRecognizer *recognizer = [self recognizer];
	return recognizer != nil && recognizer.isAvailable;
#else
	return NO;
#endif
}

- (nullable NFKInferenceResult *)runInferenceForRequest:(NFKInferenceRequest *)request
												  error:(NSError **)outError
{
	NFKInferenceJob *job = [self submitInferenceJobForRequest:request];
	dispatch_semaphore_t finished = dispatch_semaphore_create(0);
	job.completionHandler = ^(NFKInferenceJob *completed) {
		(void)completed;
		dispatch_semaphore_signal(finished);
	};
	dispatch_semaphore_wait(finished, DISPATCH_TIME_FOREVER);
	if (job.result != nil) {
		return job.result;
	}
	if (outError != NULL) {
		*outError = job.error ?: [NSError errorWithDomain:NFKInferenceErrorDomain
													 code:kNFKError_InferenceBackendFailure
												 userInfo:@{ NSLocalizedDescriptionKey: @"the transcription produced nothing" }];
	}
	return nil;
}

// Recognition reports partial transcriptions as it goes, which is the job's progress, so the
// asynchronous path is the real one and the synchronous call waits on it.
- (NFKInferenceJob *)submitInferenceJobForRequest:(NFKInferenceRequest *)request
{
	NFKInferenceJob *job = [[NFKInferenceJob alloc] init];
#if NFK_HAS_SPEECH_RECOGNITION
	id audio = [request inputForKey:NFKInputAudio];
	NSData *audioData = [audio isKindOfClass:NSData.class] ? audio : nil;
	if ([audio isKindOfClass:NFKAudioAsset.class] && [(NFKAudioAsset *)audio PCMData] != nil) {
		audioData = [(NFKAudioAsset *)audio fileDataWithError:NULL];
	}
	NSURL *audioURL = [self audioURLForInput:audio];
	if (audioURL == nil && audioData == nil) {
		[job finishWithError:[self errorWithCode:kNFKError_InferenceMissingInput
										  reason:@"no audio file is set under NFKInputAudio"]];
		return job;
	}
	id language = request.parameters[NFKParameterSourceLanguage];
	if (language != nil && ![language isKindOfClass:NSString.class]) {
		[job finishWithError:[self errorWithCode:kNFKError_InferenceUnsupported
										  reason:@"\"sourceLanguage\" is a locale identifier such as en-US"]];
		return job;
	}
	if (!self.class.isAuthorized) {
		[job finishWithError:[self errorWithCode:kNFKError_InferenceNotReady
										  reason:@"speech recognition is not authorized; ask with requestAuthorizationWithCompletionHandler:"]];
		return job;
	}
	NSLocale *locale = language != nil ? [NSLocale localeWithLocaleIdentifier:language] : self.locale;
	SFSpeechRecognizer *recognizer = [self recognizerForLocale:locale];
	if (recognizer == nil || !recognizer.isAvailable) {
		[job finishWithError:[self errorWithCode:kNFKError_InferenceNotReady
										  reason:@"no recognizer is available for this locale"]];
		return job;
	}
	NSURL *temporaryURL = nil;
	if (audioData != nil) {
		temporaryURL = [self temporaryURLForAudioData:audioData];
		if (temporaryURL == nil) {
			[job finishWithError:[self errorWithCode:kNFKError_InferenceBackendFailure
											  reason:@"the audio could not be written to a temporary file"]];
			return job;
		}
		audioURL = temporaryURL;
	}
	void (^discardTemporaryAudio)(void) = ^{
		if (temporaryURL != nil) {
			[NSFileManager.defaultManager removeItemAtURL:temporaryURL error:NULL];
		}
	};

	SFSpeechURLRecognitionRequest *speechRequest = [[SFSpeechURLRecognitionRequest alloc] initWithURL:audioURL];
	speechRequest.requiresOnDeviceRecognition = self.requiresOnDeviceRecognition;
	speechRequest.shouldReportPartialResults = YES;
	if (@available(macOS 13.0, iOS 16.0, *)) {
		speechRequest.addsPunctuation = self.addsPunctuation;
	}

	NFKSpeechRecognitionBackend *backend = self;
	SFSpeechRecognitionTask *task =
		[recognizer recognitionTaskWithRequest:speechRequest
								 resultHandler:^(SFSpeechRecognitionResult * _Nullable result, NSError * _Nullable error) {
		if (error != nil || result.isFinal) {
			discardTemporaryAudio();
		}
		if (error != nil) {
			[job finishWithError:error];
			return;
		}
		if (result == nil) {
			return;
		}
		NFKJobRunGuarded(job, ^{
			NFKInferenceResult *mapped = [backend resultFromTranscription:result.bestTranscription];
			if (!result.isFinal) {
				[job reportProgress:-1.0 partialResult:mapped];
				return;
			}
			[job finishWithResult:mapped];
		});
		if (job.status == NFKInferenceJobStatusFailed) {
			discardTemporaryAudio();
		}
	}];
	job.cancellationHandler = ^{
		[task cancel];
		discardTemporaryAudio();
	};
#else
	[job finishWithError:[self errorWithCode:kNFKError_InferenceUnsupported
									  reason:@"Apple ships no speech recognizer on this platform"]];
#endif
	return job;
}

#if NFK_HAS_SPEECH_RECOGNITION

- (nullable SFSpeechRecognizer *)recognizer
{
	return [self recognizerForLocale:self.locale];
}

- (nullable SFSpeechRecognizer *)recognizerForLocale:(NSLocale *)locale
{
	SFSpeechRecognizer *recognizer = [[SFSpeechRecognizer alloc] initWithLocale:locale];
	// The recognizer calls back on the main queue by default, where a synchronous run on the main thread
	// waits for the callback.
	NSOperationQueue *queue = [[NSOperationQueue alloc] init];
	queue.name = @"com.inferkit.speech-recognition";
	queue.maxConcurrentOperationCount = 1;
	queue.qualityOfService = NSQualityOfServiceUserInitiated;
	recognizer.queue = queue;
	return recognizer;
}

- (nullable NSURL *)audioURLForInput:(nullable id)audio
{
	if ([audio isKindOfClass:NFKAudioAsset.class]) {
		return ((NFKAudioAsset *)audio).fileURL;
	}
	if ([audio isKindOfClass:NSURL.class]) {
		return audio;
	}
	return nil;
}

// Recognition reads a file, so audio held in memory is written to one the caller never sees.
- (nullable NSURL *)temporaryURLForAudioData:(NSData *)audio
{
	NSURL *directory = [[NSURL fileURLWithPath:NSTemporaryDirectory()] URLByAppendingPathComponent:@"InferKit" isDirectory:YES];
	if (![NSFileManager.defaultManager createDirectoryAtURL:directory withIntermediateDirectories:YES attributes:nil error:NULL]) {
		return nil;
	}
	NSURL *url = [directory URLByAppendingPathComponent:[NSString stringWithFormat:@"speech-%@.wav", NSUUID.UUID.UUIDString]];
	return [audio writeToURL:url atomically:YES] ? url : nil;
}

- (NFKInferenceResult *)resultFromTranscription:(SFTranscription *)transcription
{
	NSMutableArray<NFKAudioSegment *> *segments = [NSMutableArray arrayWithCapacity:transcription.segments.count];
	for (SFTranscriptionSegment *segment in transcription.segments) {
		[segments addObject:[NFKAudioSegment segmentWithStartSeconds:segment.timestamp
														 endSeconds:segment.timestamp + segment.duration
															  label:segment.substring
														 confidence:segment.confidence]];
	}
	return [NFKInferenceResult resultWithOutputs:@{ NFKOutputText: transcription.formattedString,
													NFKOutputSegments: segments }];
}

#endif

- (NSError *)errorWithCode:(NSInteger)code reason:(NSString *)reason
{
	return [NSError errorWithDomain:NFKInferenceErrorDomain
							   code:code
						   userInfo:@{ NSLocalizedDescriptionKey: reason }];
}

@end
