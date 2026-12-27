<!-- Auxiliary reference for AGENTS.md / CLAUDE.md. This file holds the accumulated maintainer
notes that used to live inline in those files; the agent guidelines point here. Add new notes on
this subject to this file, not to AGENTS.md / CLAUDE.md. Keep the Documentation Style rules. -->

# Apple-framework backends in the core

The engines that wrap Apple's own inference frameworks: Vision, VideoToolbox, Speech, AVFoundation's
voices, SoundAnalysis, NaturalLanguage, and the Swift-only APIs InferKitAppleSwift hosts. The core's
engines ship there because they depend on Apple frameworks only, which is the core's rule. They are
alternatives to the MLX models they overlap, never replacements: `Docs/agent-reference/xcode27-foundation-models-and-neural-accelerators.md`
records the overlap survey that produced them.

These are fixed system models with no weights and no training path, so the MLX parity checklist and
the "customization is part of parity" rule do not apply to them. They carry no entry in
`Docs/model-index.md` or `Docs/model-parity.md`.

## The Swift host (InferKitAppleSwift)

Four Apple APIs cannot live in the core, which is a pure Objective-C target: `SpeechAnalyzer` (an
actor whose results are an `AsyncSequence`), Vision's `RecognizeDocumentsRequest` and
`DetectLensSmudgeRequest` (in `Vision.swiftmodule`, no `VN*` header), and the Translation framework,
which is Swift-only throughout. `InferKitAppleSwift/` is the
host, at macOS 26 / iOS 26, and every type it adds is `@objc`.

- **The analyzer's readiness is not a question a property can answer.** `SpeechTranscriber.isAvailable`,
  `.supportedLocales`, and `.installedLocales` are all `async`, so `isReady` reports what `prepare()`
  found rather than probing. The locale lists are exposed as completion-handler class methods, which
  is also their Objective-C shape. Preparing twice is cheap: `assetInstallationRequest` is nil when
  nothing needs installing.
- **Option descriptions.** The translator's `sourceLanguage` and `targetLanguage` options carry a title
  and help (2026-10-27) and no choices: `supportedLanguages` is asynchronous and the framework answers
  nothing in a test bundle, so the descriptor cannot wait on it.
- **The analyzer's locale is a request option (2026-10-28).** `NFKSpeechAnalyzerBackend` reads
  `NFKParameterSourceLanguage`, a locale identifier, with `locale` as the default. Its assets are
  reserved and installed per locale, so the backend records each locale it has prepared, and a request
  naming one it has not runs the same reserve-and-install step `prepare()` runs before it transcribes; a
  locale already installed costs a nil install request. `isReady` answers for the default locale. Both
  waits are bounded, as the package rule requires: `assetInstallTimeout` (600 s, `NotReady`) on the
  install, which is a download the first time a request names a locale, and `transcriptionTimeout`
  (600 s, `BackendFailure`) on the analysis. Reaching either cancels the detached task.
- **The analyzer streams (2026-11-10).** `openLiveStream(parameters:)` (`NFKSpeechAnalyzerLiveStream.swift`)
  opens one `SpeechAnalyzer` session per stream on an `AsyncStream<AnalyzerInput>`, with a transcriber at
  `reportingOptions: [.volatileResults]` and `attributeOptions: [.audioTimeRange]`. The decisions:
  - A unit's audio is converted to `bestAvailableAudioFormat(compatibleWith:)` by one `AVAudioConverter`
    per input format, so a resampler keeps its filter state across units, and each buffer carries its
    `bufferStartTime` counted in the analyzer's frames from the stream's first sample.
  - The analyzer answers asynchronously and a stream answers synchronously, so a unit's result holds what
    the transcriber reported since the unit before: finalized spans (`NFKOutputSegments`, their joined
    text under `NFKOutputText`) and the latest volatile transcript under the core's
    `NFKOutputTentativeText`, which a final result clears. A unit does not wait for its own audio's
    results; they arrive in a later unit's result.
  - Opening installs the locale's assets when the backend has not prepared it, and waits for the
    analyzer's format under `transcriptionTimeout`. `reset` cancels the session and opens another, whose
    times start at zero; `close` cancels it.
  - The descriptor's live profile states 100 ms units of 16 kHz mono, the analyzer's usual format, and
    no lookahead, since the analyzer, not the stream, decides when a span is final.
  - `NFKSpeechAnalyzerLiveStreamTests` speaks a sentence through the system voice, streams it in 100 ms
    units, and waits for the finalized spans; it skips where no English assets are installed.
- **No wait in the package is unbounded (2026-10-28).** `NFKAppleWait.wait(_:seconds:cancelling:code:reason:)`,
  beside `NFKAppleOutcome`, bounds a synchronous caller's wait, cancels the detached task when the
  deadline passes, and reports it. The analyzer and both Swift Vision backends use it:
  `NFKVisionDocumentBackend` and `NFKVisionSmudgeBackend` each take a `responseTimeout` (60 s,
  `BackendFailure`). The translator keeps its own `responseTimeout` wait, which reports `NotReady`.
  `testEveryVisionWaitHasADeadline` sets a deadline of 0 and expects it reported, since Vision cannot
  answer before the wait starts. Its
  descriptor option has the analyzer's own title and help through the engine table's
  `optionDescriptions`, because the shared description is the translator's.
- The Swift Vision API performs with `try await request.perform(on: cgImage)`, so each backend hops a
  detached task and waits on a semaphore, the same shape `NFKFoundationModelsBackend` uses for its
  own asynchronous reads.
- A smudge verdict is a classification labeled `smudge` rather than a new output key: a confidence is
  exactly what the request returns.

## Discovery

`NFKAppleProviders.h` declares eight providers (text, segmentation, pose, face, feature print,
upscaling, optical flow, and speech recognition), and `NFKDynamicBackend` names them last for
their capabilities (2026-09-22). The order is deliberate: a companion's model wins where the consumer
linked one, and the core answers where nothing is linked. The VideoToolbox providers return nil when
their processor is absent, which discovery treats as a pass rather than a failure. The segmentation
provider hands back the subject mask where the OS has it and the saliency mask below that, so the
capability resolves at the core's floor.

## Declared outputs and catalog descriptors

Every Apple engine declares `supportedOutputKeys` (2026-10-15), in the core and in InferKitAppleSwift.
Each engine writes every key it declares on every result, so a descriptor marks its outputs required.
Two sets follow configuration: the face backend's (`NFKOutputPose` only with `detectsLandmarks`, which
`vision-face` marks optional because its `detectsLandmarks` load option can drop it) and the tracking
backend's (by `kind`, one descriptor per kind).

- The core's descriptors come from `NFKAppleModelDescriptors`, which the shared catalog loads first.
  The identifier is the `backendIdentifier`, except where one class runs tasks with different keys:
  VideoToolbox (`videotoolbox-super-resolution`, `videotoolbox-frame-interpolation`,
  `videotoolbox-optical-flow`) and tracking (`vision-tracking`, `vision-tracking-trajectory`).
  `+backendNamed:` builds the backend for a registry name, which equals the identifier.
- Floors per descriptor, from the `@available` checks: the core's floor (macOS 11, iOS 14, tvOS 14)
  for Vision, the voices, and the sentence embedding; macOS 11 and iOS 14 with no tvOS for the
  speech recognizer; macOS 12, iOS 15, tvOS 15 for SoundAnalysis; and the VideoToolbox processors'
  own floors (super resolution macOS 26 / iOS 26, interpolation macOS 26 / iOS 26 / tvOS 26, optical
  flow macOS 15.4 / iOS 26). A backend whose default kind postdates the floor (the subject mask,
  aesthetics) takes the floor of its oldest kind, since the backend runs there with another kind.
- Tasks reuse the vocabulary: measurement is `classification`, contours are `segmentation`,
  registration is `optical-flow`, and tracking and rectangles are `object-detection`.
- `NFKAppleSwiftModelDescriptors` describes the companion's four engines the same way, engine
  `apple-swift`, at macOS 26 / iOS 26, with `+backendNamed:` as its registry.

## Options

Every setting that changes an engine's output is a descriptor option (2026-10-27), because a backend
the catalog builds is reached through its options alone.
- **Load options set properties.** `+engineOptions` maps each identifier to its options. A load
  option's key is the property it sets through `propertyKeyPath`, and `+backendForBuildRequest:`
  applies them. A load option's default is the property's default, because a build fills every
  default; `maximumCount` on `vision-rectangle` declares none, since its default follows `kind` (16,
  or 1 for a document page). `NFKAppleModelDescriptorsTests` builds every load option with a
  non-default value and reads the property back.
- An enumeration property's choices are its integer values, titled. A choice that needs a later OS
  than the descriptor's floor carries the requirement, so the catalog refuses it on an older machine:
  the subject mask and up to four people (macOS 14, iOS 17, tvOS 17), the people mask and the document
  page (macOS 12, iOS 15, tvOS 15), the animal joints (macOS 14), and aesthetics (macOS 15, iOS 18,
  tvOS 18).
- **Request options are read per request**, with the properties as defaults: the voices'
  five, the tracker's region, restart, and level, and the speech recognizer's
  `NFKParameterSourceLanguage`, which a load option could not set because `locale` is an `NSLocale`.
  `supportedParameterKeys` lists exactly the request options; the descriptor test compares the two.
- **An output a load option switches off is optional.** `detectsLandmarks` NO drops
  `NFKOutputPose`, so `vision-face` marks that port not required. Every other port stays required.
- Engines with nothing to set declare no options: `vision-animal`, `vision-feature-print`, and
  `videotoolbox-frame-interpolation`.

## Geometry: the flip that nothing in the type system catches

`NFKDetection.boundingBox` and `NFKKeypoint.position` are normalized 0...1 with the origin at the
**top left**. Vision normalizes with the origin at the **lower left**. Every box and every point
crossing the boundary is flipped in `NFKVisionSupport`: `contractRect:` and `contractPoint:`. A
missing flip produces plausible-looking output, so `testARecognizedLineIsBoxedInTheContractsGeometry`
reads text drawn near the top and near the bottom of one picture and checks both, which a missing
flip and a doubled flip each fail.

A face landmark is normalized inside the face's own box, not the image, so `NFKVisionFaceBackend`
maps each point through the box before flipping it.

Three more values cross the same boundary and are restated by `NFKVisionSupport` (2026-12-07):

- **A trajectory's equation.** `VNTrajectoryObservation.equationCoefficients` are a, b, c of
  y = a*x^2 + b*x + c through Vision's own points. The points are flipped, so `contractParabola:` reports
  -a, -b, 1 - c. `testATrajectorysEquationDescribesItsPoints` throws a drawn ball and checks every
  projected point against the reported equation. Vision finds a white disc on a dark 640 × 640 frame from
  the seventh frame on, with a confidence of 1.
- **A registration transform.** Vision solves in pixels with the origin at the lower left: a frame whose
  content moved 30 pixels up the picture reports a `ty` of -30 (measured, translational and homographic
  alike). `contractTransform:sourceHeight:destinationHeight:` and `contractWarp:…` restate it for rows
  counted from the top, F(destination height) · T · F(source height) with F the flip y → h - y, so the
  same move reports +30 and a move down the picture reports -30.
- The homographic request is a weak estimator on drawn textures and on photographs alike: a 30 pixel
  shift read as about 12. Only its sign and its geometry are tested, the second with fixed matrices.

## Class indexes

`NFKDetection.classIndex` and `NFKClassification.classIndex` hold the model's class id (2026-12-07). Until
then every core engine wrote the result's position in its array.

- `NFKVisionCoreMLBackend` → the index of the label in `MLModelDescription.classLabels`, which Core ML
  documents as the map from class index to label, read once at construction. A model that publishes no
  labels reports -1.
- `NFKVisionClassificationBackend`, `NFKVisionAnimalBackend`, `NFKSoundClassificationBackend` → -1. Their
  frameworks name a class by identifier and list the identifiers as a collection, with no index.
- `NFKVisionTextBackend`, `NFKVisionFaceBackend`, `NFKVisionRectangleBackend`, `NFKVisionTrackingBackend`
  → 0, the one class each detects. The MLX face detector and the companion's smudge verdict report 0 the
  same way.

## Vision

- One class per capability, which is the core's convention and keeps `supportedInputKeys` meaningful:
  `NFKVisionTextBackend`, `NFKVisionSegmentationBackend`, `NFKVisionPoseBackend`,
  `NFKVisionFaceBackend`, `NFKVisionFeaturePrintBackend`, `NFKVisionClassificationBackend`,
  `NFKVisionAnimalBackend`, `NFKVisionRectangleBackend`, `NFKVisionMeasurementBackend`,
  `NFKVisionContourBackend`, `NFKVisionRegistrationBackend`, `NFKVisionCoreMLBackend`, and
  `NFKVisionTrackingBackend`. Shared plumbing is the private
  `NFKVisionSupport`, beside `NFKRemoteMediaSupport`.
- Floors, checked in the headers: text recognition, saliency, and feature print are macOS 10.15;
  face landmarks 10.13; body and hand pose 11.0. All clear the core's floor. The two that do not are
  person segmentation (macOS 12, iOS 15, tvOS 15) and the subject mask (macOS 14, iOS 17, tvOS 17);
  `isReady` is NO below them and a run reports `kNFKError_InferenceUnsupported`. Two listing
  methods are macOS 12, iOS 15, tvOS 15 as well: `+[NFKVisionRectangleBackend supportedSymbologies]`
  and `+[NFKVisionAnimalBackend supportedIdentifiers]` answer an empty array below that floor. The
  detectors themselves clear the core's floor.
- The text reader has failed once as a group. `testTheTextBackendReadsRenderedText`,
  `testARecognizedLineIsBoxedInTheContractsGeometry`, and
  `testADetectorOfOneClassReportsClassZeroForEveryDetection` all reported
  `TextRecognition.CRImageReaderError error 1` in one run (2026-12-24, 00:57:57 to 00:58:03), with
  E5RT `create_precompiled_compute_operation` failures, code 13, in the system log at the same
  moment. The machine was very busy then, load above 100. The class passed three times afterward
  from 01:37, with load around 60. No cause is established, and the machine's state is not shown to
  be one. Three reds together in that class → rerun the class before looking for a defect in it.
- A subject mask comes from the observation and the handler that produced it
  (`generateScaledMaskForImageForInstances:fromRequestHandler:error:`), so the run keeps the handler
  alive. Person and saliency masks carry their buffer on the observation.
- Vision hands joints back in an unordered dictionary, so the pose backend sorts by joint name for a
  stable `index`. Several subjects concatenate, and `index` restarting at zero is where the next one
  begins.
- Four corners are no longer a reason to leave a request out: `NFKQuadrilateral` (2026-09-22) holds
  them and `NFKDetection.quadrilateral` carries one, so barcodes, rectangles, and document
  segmentation ship. A barcode's payload is the detection's label; the symbology is an input, chosen
  through the backend's `symbologies`, because one label cannot hold both.
- The readings that are numbers rather than geometry go under `NFKOutputStructured`, which is what
  made them shippable: aesthetics (`overallScore`, `isUtility`), the horizon (`angleRadians`,
  `transform`), contours, and registration. Their keys are the observation's own names.
- `NFKVisionTrackingBackend` is the one backend in the toolkit that holds state, because Vision's
  sequence requests need a handler that lives across frames. `startTrackingBoundingBox:` or
  `NFKVisionTrackingParameterRegion` names the region, each run advances it, and `reset` or
  `NFKVisionTrackingParameterRestart` ends the sequence. A request's region restarts the sequence only
  when it differs from the region the sequence started from or the region was lost, so a catalog
  build that sets the region as a request default follows it frame after frame; the test compares
  that run's boxes with a run that names the region once and finds them equal. Trajectory detection needs real
  timestamps, so the backend builds `CMSampleBuffer`s with synthetic ones at `framesPerSecond`.
- Registration answers a sparse or repeating image confidently and wrongly: a periodic test pattern
  produced a confident reading with the wrong sign. A test that measures alignment gives Vision a
  texture that does not repeat and keeps the shift on canvas. The measured truth for the API's
  direction: perform on the reference image and target the moved frame.
- `NFKVisionCoreMLBackend` dispatches by observation type, so one class covers whatever the model
  emits. It is the alternative to `NFKCoreMLBackend`, not a replacement: Vision resizes and crops the
  image the model's description asks for, where `NFKCoreMLBackend` takes tensors the caller built.
- Left out on purpose: 3D body pose, because `NFKKeypoint.position` is a `CGPoint` and a third axis
  would change the value type for every engine.
  `RecognizeDocumentsRequest`, `DetectLensSmudgeRequest`, and `GenerateIterativeSegmentationRequest`
  ship only in Vision.swiftmodule with no `VN*` header, so they need a Swift host, as
  `SpeechAnalyzer` does.

## Apple inference APIs with no engine, and why

The gap fill of 2026-12-22 went through the 27 SDK framework by framework. What is left out is left
out for a reason, so a later session does not re-derive it:

- **ImagePlayground's `ImageCreator`** generates an image from concepts and a style. Apple deprecates
  the programmatic entry point at 27 in favor of `ImagePlaygroundViewController` and the
  `imagePlaygroundSheet` modifier, which need a person in front of a sheet. A backend cannot drive a
  sheet, so wrapping the deprecated call would ship an engine with a removal date. The diffusion
  models cover text-to-image on chosen weights.
- **Cinematic** (`CNDetection`, `CNDetectionTrack`, `CNObjectTracker`, `CNRenderingSession`) reads the
  decisions a cinematic-mode recording already carries and renders depth of field from them. It reads
  a file's script rather than running a model on a request, so it does not fit the contract.
- **Create ML** trains on the Mac (`MLImageClassifier`, `MLObjectDetector`, `MLStyleTransfer`,
  `MLSoundClassifier`, the tabular learners). It is Swift-only, macOS-only, and it produces a model
  rather than a result; the trained model then runs through `NFKVisionCoreMLBackend` or
  `NFKCoreMLBackend`, which is the engine for it.
- **Core ML's `MLUpdateTask`** fine-tunes an updatable model on device. It takes training data and
  returns a model, which is not `runInferenceForRequest:`'s shape. If it is ever wanted, it belongs
  beside InferKitMLX's fine-tuning as its own class, not as a backend.
- **3D body pose** stays out because `NFKKeypoint.position` is a `CGPoint`, recorded under Vision
  above.
- **The segmenter's scribble seed** (`init(seedScribbleBuffer:)`) has no contract key. A point and a
  box cover the prompt shapes SAM answers for; a scribble buffer waits for a caller that wants one.

## The iterative segmenter (InferKitAppleSwift, macOS 27)

`NFKVisionIterativeSegmentationBackend` wraps `GenerateIterativeSegmentationRequest` (2026-12-22),
the prompted segmenter SAM answers for on chosen weights.

- The request is seeded by a point, a box, or a scribble buffer, and refined by
  `addIncludedPoint` / `addExcludedPoint`, which throw. The backend takes the point and the box; a
  scribble buffer has no contract key and waits for one to earn its place.
- Every seed and refinement is normalized 0...1 from the **top left**, as `NFKDetection.boundingBox`
  is, and is flipped on the way to Vision. The core flips through the private `NFKVisionSupport`,
  which a companion cannot reach, so the flip is `flipped(_:)` here and is tested on its own: a
  missing flip segments whatever sits at the mirrored height, which looks like a plausible mask.
- The quality levels are the core's `NFKVisionSegmentationQuality`, reused rather than redeclared.
  A second enum of the same name broke the generated Swift header with a redefinition, which is how
  the duplicate was found.
- The segmenter runs a model the system downloads. `assetStatus` is `get async`, so `assetState`
  bounds its wait (`assetTimeout`, 5 s) and an unanswered read is `.failed` rather than a guess.
  `prepare()` fetches with `downloadAssets()` and then reads `assetState` again. The state the fetch
  leaves behind decides the outcome, because `downloadAssets()` returns without an error on a machine
  where it installs nothing (measured below). Anything short of `.ready` reports
  `kNFKError_InferenceNotReady`, so a pending or refused download is a backend that is not ready
  rather than a request that fails. `requireReady(_:)` carries that decision, which is how the tests
  cover all four states without starting a download; the live test runs only where the assets are
  already present.
- The whole type is inside `#if compiler(>=6.4)` with `@available(macOS 27, iOS 27, *)`, because
  CI's `apple-swift` job builds the package against whatever macOS SDK the runner has and only
  checks that it is 26 or newer. The parameter-key class and the asset-state enum stay outside the
  gate, so the API surface a caller compiles against is the same on both SDKs.
- `NFKAppleSwiftModelDescriptors` lists it only where `#available(macOS 27)` holds, because reading
  a descriptor's ports means building the backend and the type cannot be built below 27. The
  engine's floor moved into the `Engine` struct for this, where it was hardcoded at 26 before, and
  `testEveryDescriptorIsASystemModelOfThisPackage` checks each engine's own floor: 27.0 for this one,
  exactly 26.0 for the rest. The first version of that change left the test pinned at 26.0 for every
  engine, which gate gw-applegap1 caught.
- **The mask itself has never been produced on this machine, and the assets do not install.**
  `assetState` reports `absent` on an M1 Max running macOS 27.3 (gate gw-applegap1, 2026-12-22), so
  `testASeededSubjectComesBackAsAMask` skips with that reason. A standalone command-line program
  calling `downloadAssets()` on `GenerateIterativeSegmentationRequest(seedPoint: 0.5, 0.5)` returned
  without an error in under 10 s on two runs (2026-12-23, 19:59 and 20:00). `assetStatus` read
  `.notReady` before and after each, free disk space did not drop, and `log show` held nothing for
  `mobileassetd` or the process. No cause is established. Two accounts are untested: the call may
  need an app bundle or an entitlement, or the model may not be offered for this build. A minimal
  signed app bundle making the same call is the next probe. This measurement is why `prepare()`
  re-reads the state instead of trusting the fetch's return.
  What runs is the contract around it: the declared keys, the seed and refinement parsing, the
  coordinate flip, the quality mapping, and the two refusals. The mask's own shape, the included and
  excluded points' effect, and the asset states other than `absent` are unmeasured. Installing the
  assets once would exercise the whole path and is the one thing that would close this.

## VideoToolbox

Measured on an M1 Max with a probe program, because none of this is in the headers. The readings
below are from macOS 26.6.2, and the ones dated 2026-12-22 from macOS 27.3 on the same machine. One
processor on this list has never run here at all, which its own bullet names.

**The Simulator SDK declares no frame processor.** Every `VTFrameProcessor_*.h` wraps its contents in
`#if ! TARGET_OS_SIMULATOR`, so `VTSuperResolutionScalerConfiguration`,
`VTLowLatencySuperResolutionScalerConfiguration`, `VTLowLatencyFrameInterpolationConfiguration`,
`VTOpticalFlowConfiguration`, `VTMotionBlurConfiguration`, `VTTemporalNoiseFilterConfiguration`, and
`VTFrameRateConversionConfiguration` are all absent there (probed against the iPhoneSimulator 27.0
SDK, 2026-12-26). `VTFrameProcessor` and `VTFrameProcessorFrame` remain, which is why a file can look
half-compilable. `NFK_VT_HAS_*` therefore keys on `TARGET_OS_SIMULATOR` before `TARGET_OS_TV`, and
interpolation has its own `NFK_VT_HAS_FRAME_INTERPOLATION`: it is the one processor tvOS carries, so
before this it was the one path with no macro, and it was also the only path failing on the tvOS
Simulator. A device compile cannot catch this. From a76043b3 (2026-09-24) to 2026-12-26 the core did
not compile for the iOS Simulator at all, 106 errors in that one file, 13 on the tvOS Simulator, and
neither the full check nor hosted CI noticed because both built `generic/platform=iOS` alone. The
xcframework build's simulator slice is what surfaced it. Both now compile the iOS Simulator by
destination and the tvOS Simulator by SDK, which covers all three states the switches take: every
processor, interpolation alone, and none.

- `VTSuperResolutionScalerConfiguration.supportedScaleFactors` is **[4]** on this machine. A
  configuration built with any other factor returns nil and logs "unsupported scaleFactor". The
  backend's `scaleFactor` therefore defaults to 0, meaning the smallest factor the machine offers,
  and an unsupported explicit factor is refused with the supported list in the message.
- Pixel formats are not negotiable and are not BGRA. Interpolation reads and writes `420v`
  (`kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange`); optical flow reads `RGhA`
  (`kCVPixelFormatType_64RGBAHalf`). A BGRA frame handed straight to a processor fails with
  `VTFrameProcessorProcessingError` (-19740), which names nothing. Every buffer crossing the boundary
  goes through `VTPixelTransferSession` into the shape the configuration publishes, and the result is
  transferred back to BGRA.
- `kCVPixelBufferPixelFormatTypeKey` in a configuration's attributes may hold an **array** of formats
  rather than one number. Reading it as an `NSNumber` throws `unrecognized selector`.
- The flow field is smaller than the frame, in `kCVPixelFormatType_TwoComponent16Half`. Allocating
  it at frame size and reading it at frame size is a segmentation fault. Destination buffers are
  allocated from the configuration's `destinationPixelBufferAttributes`, which carry the size as
  well as the format, and that is the reliable rule. One measurement, 80 by 60 for a 320 by 240
  input, is a quarter per axis; whether that ratio holds at other frame sizes or on other silicon is
  unverified, so do not compute the size from it.
- Interpolation rejects two frames that share a presentation timestamp, so the pair is stamped 0 and
  600 in a 600 timescale with the interpolated frame at its phase between them.
- `NFKParameterTimestep` chooses the processor. Measured 2026-11-10, M1 Max, macOS 26.6, a square moving
  80 pixels:
  - `VTLowLatencyFrameInterpolation` rounds a phase to the nearest eighth at every
    `numberOfInterpolatedFrames` from 1 to 4 (0.4 lands at 0.361, 0.8 at 0.777, the positions it gives
    0.375 and 0.75), runs in about 48 ms at 1280 × 720, and fails at 1920 × 1080 with "Processor is not
    initialized".
  - `VTFrameRateConversion` reaches any phase within 0.002 (0.4 at 0.398, 0.8 at 0.801) and takes
    1920 × 1080, at about 470 ms a run at either size, most of it the session each run starts. The first
    run on a machine takes about 12 s.
    It takes up to 8192 × 4320 (7680 × 4320 and 8192 × 4320 measured, the phase within 0.007), and a
    larger frame is refused by size. The first run at a new size takes 10–18 s.
  - The backend holds the converter's session between requests (`converterIdleTimeout`, 30 s): about 72 ms
    a run at 1920 × 1080, against about 470 ms with a session per run. Each run still submits in
    `VTFrameRateConversionParametersSubmissionModeRandom`, which clears the processor's caches: 8 runs
    over unrelated frame pairs through one session equal a fresh session's bytes. Sequential submission is
    not used, because a served request does not say whether its pair follows the last. A size change ends
    the session and starts another, and a lock takes concurrent runs in turn.
  - A request that names a timestep runs the converter, and one that names none stays on the low-latency
    path. tvOS has no converter, so there the timestep rounds to eighths.
- The packed flow map follows `NFKMLXRAFT`: red and green carry `0.5 + component / (2 * flowScale)`
  with `flowScale` 32 by default, blue is zero. A consumer decodes with
  `(value - 0.5) * 2 * flowScale` and reads either engine the same way. Changing the default is a
  silent numeric change for every consumer, not a compile error.
- A buffer is reused across the boundary only when its format, width, and height all match the
  configuration's. Any other buffer is transferred into a new one of the stated shape.
- `isSupported` is not a promise the session keeps. In a virtual machine (the hosted CI runner)
  interpolation and optical flow both report support and then fail, with -19740 and -19736. The
  backend reports the framework's error as `kNFKError_InferenceBackendFailure`, and a test keys its
  skip on `NFKHardwareProfile.isVirtualMachine`.
- Availability is per processor and per platform: upscaling and flow are unavailable on tvOS
  entirely, interpolation exists there at tvOS 26. `VTFrameProcessor` itself is macOS 15.4 / iOS 26 /
  tvOS 26. The implementation compiles the unavailable paths out with `TARGET_OS_TV` and checks the
  rest with `@available`.
- Upscaling runs a model the system downloads once. `configurationModelStatus` reports it, and
  `prepare` starts the download and fails with `kNFKError_InferenceNotReady` while it runs, so a
  pending model is a backend that is not ready rather than a request that fails.
- Motion blur and the temporal noise filter joined on 2026-12-22, which closes the framework's
  processor set. Both read a run of frames under `NFKInputImages` in presentation order, because
  neither takes one frame alone:
  - **Motion blur** (macOS 15.4, iOS 26, no tvOS) blurs the **second** frame of two, or the
    **middle** of three, so the frame to blur is always at index 1 and the others are its neighbors.
    `usePrecomputedFlow` is NO, so by the header's account the processor estimates the motion
    itself rather than taking a flow map the optical-flow task produced. Nothing here measures that
    claim; what the choice buys is that the two tasks' pixel formats stay independent.
  - **The temporal noise filter** (macOS 26, iOS 26, no tvOS, no visionOS) denoises the **last**
    frame and reads the frames before it as references. `previousFrameCount` on the configuration
    caps how many it accepts, so a longer run keeps the frames nearest the source. Future references
    (`nextFrames`) stay empty: a streaming caller has none, and the contract has no way to say which
    frame of a run is the one to denoise. `hasDiscontinuity` is YES because every run opens its own
    session. **`VTTemporalNoiseFilterConfiguration.isSupported` is false on an M1 Max running
    macOS 27.3** (gate gw-applegap1, 2026-12-22), and Apple's header names no hardware requirement,
    only that the property "reports whether the system supports this processor". So the processor has
    never run on any machine here. What is tested is the contract around it: the declared keys, the
    clamp, the descriptor, and the example. The filtering itself, the reference count the
    configuration publishes, and the source pixel format it asks for are unmeasured, and the bullets
    above about them are read from the headers.
  - The configuration's init takes the **source pixel format**, unlike the other processors, and
    `supportedSourcePixelFormats` is a class property; the backend takes the first. The class also
    publishes `minimumDimensions` and `maximumDimensions`, and a frame outside them is refused by
    name with both bounds.
  - Strength has no core key with the right meaning (`NFKParameterStrength` is the diffusion
    image-to-image strength), so each takes an engine key beside a property default, as the tracker's
    region does: `NFKVideoToolboxParameterMotionBlurStrength` (1 to 100, the processor's own default
    50) and `NFKVideoToolboxParameterNoiseFilterStrength` (0 to 1, 0.5 here). Both clamp.
  - The blur test asserts where the blur lands rather than what it looks like: the mean difference
    along a row the subject crosses exceeds the difference along a row it never touches, which holds
    whatever the pixel-format round trip does. It ran on this machine in 0.748 s. The filter test
    compares the filtered frame with the clean plate it was built from, and has only ever skipped,
    with the reason; it is the test to watch on the first machine whose `isSupported` answers true.

## Speech

- `SFSpeechRecognizer` is Objective-C and fits the core; `SpeechAnalyzer` and its modules
  (macOS 26) are a Swift actor and cannot live in the pure Objective-C core target.
  `InferKitAppleSwift` hosts them as `NFKSpeechAnalyzerBackend`.
- Recognition needs the user's consent and an `NSSpeechRecognitionUsageDescription` in the app's
  Info.plist. A test bundle has neither, so the tests cover the contract and the refusals:
  `isReady` is NO and a run reports `kNFKError_InferenceNotReady`.
- The recognizer reads a file, so audio held as `NSData` is written to a temporary one.
  `requiresOnDeviceRecognition` defaults to YES here, which is not Apple's default; the toolkit's
  other on-device engines keep the audio on the machine and this one matches them.
- Unavailable on tvOS. The class is still there and reports `kNFKError_InferenceUnsupported`, so the
  API surface does not change shape per platform.

## Speech synthesis

`AVSpeechSynthesizer` writes samples through `writeUtterance:toBufferCallback:`. Three measured
conditions each produce the same nameless failure: the callback is never called, no error is
reported, and a blocking wait reaches its deadline. All three were found by probe, not by reading
the documentation, and each one alone is enough to yield silence.

- **How the write reports that it has ended is not the same on macOS 26 and macOS 27, and the backend
  takes both signals.** macOS 26 delivers a final zero-length buffer to the write callback. macOS 27
  delivers no such buffer and calls `speechSynthesizer:didFinishSpeechUtterance:` instead. Measured on
  27.3: 114 buffers, 20883 frames, **zero** zero-length buffers, the delegate called at the same
  0.52 s as the last buffer. A backend that waits for the zero-length buffer alone therefore writes
  correct audio on 27 and then blocks its caller for the full 120-second deadline, which is a
  two-minute hang per utterance in an app and a suite that still passes. The delegate is held weakly,
  so the object that carries the handler is kept alive for the write the same way the synthesizer is.
  Reaching the deadline now fails the request: with no signal, the audio cannot be called whole. The
  zero-length branch stays for macOS 26 and was not run after 2026-12-22, since this machine no
  longer has that OS.
- **A cancelled write is reported apart from a finished one.** `didCancelSpeechUtterance:` ends the
  wait the same way, and the request then fails: the file holds the audio up to the cancellation and
  nothing states how much is missing. Treating the two signals alike returns a short file and calls
  it a success. Nothing in the public API cancels a write in progress, so the test drives the delegate
  directly through the private `NFKSpeechSynthesisCompletion.h`.
- **A buffer arriving after the completion signal would be dropped**, because the wait is over by
  then. The write drains the run loop for 100 ms after the signal so the callback can still write
  one. No such buffer has been observed on macOS 27.3: a 15-second probe put the last buffer at the
  same 0.52 s as the signal. That is evidence, not proof, which is why the drain is there. The
  backend's count of frames delivered against frames written catches a buffer the file refused, and
  not a late one, since both counts are taken in the same callback.

- **The buffers arrive on the main run loop, and only there.** A secondary thread running its own
  run loop receives nothing, with or without a Mach port attached to keep the loop alive (measured
  on macOS 26.6.2: 83 callbacks on the main run loop, 0 on a secondary one). So the utterance starts
  on the main thread either way. A caller already on the main thread pumps the loop itself, which
  lets that thread's own timers and sources run during the write. A caller off the main thread, which
  is what the synchronous contract asks for, dispatches to the main queue and waits, which needs the
  program's main run loop to be running. A program that blocks its main thread instead reaches the
  deadline.
- **The synthesizer has to outlive the call that issues the write.** It holds no reference to itself
  for the duration. Built as a local inside the block that starts the utterance, ARC releases it on
  return and delivery stops.
- **An utterance with no voice is speakable but not writable.** `speakUtterance:` with
  `utterance.voice` nil plays through the system default. The same utterance through
  `writeUtterance:` produces no buffers. The backend resolves a voice for every request:
  `voiceWithIdentifier:`, then `voiceWithLanguage:`, then
  `voiceWithLanguage:AVSpeechSynthesisVoice.currentLanguageCode`, then the first of `speechVoices`.
  A named voice or language that does not resolve fails with `kNFKError_InferenceUnsupported`
  instead of writing an empty file.
- **The asset states the file.** The result's `NFKAudioAsset` carries the written file's sample rate,
  channel count, and duration (frames written over the rate). The file is Core Audio Format, linear PCM,
  at the voice's own rate.
- **The rate is AVFoundation's scale as it is.** 0 is `AVSpeechUtteranceMinimumSpeechRate`, the slowest
  rate, and the property defaults to `AVSpeechUtteranceDefaultSpeechRate` (2026-12-07). Until then a rate
  of 0 left the default in place, so the option's declared minimum could not be requested.
- **A request overrides the properties.** `NFKParameterVoice`, `NFKParameterSourceLanguage`, and the
  `NFKSpeechSynthesisParameter*` keys apply to one request, so a catalog-built backend hosted by
  `NFKInferenceServer` is configurable at all. The descriptor's voice choices are read from
  `AVSpeechSynthesisVoice.speechVoices` each time `modelDescriptors` runs; the catalog snapshot sets
  `NFKAppleModelDescriptors.includesMachineChoices` to NO so it does not depend on the machine.
  `NFKAppleEngineTests` checks the volume through the written samples: a request at volume 0 writes a
  file whose peak is 0.

`NFKAppleEngineTests` covers this live: the three conditions together took the suite from 12 tests
with 8 failures in 361 seconds, all of them deadlines, to 12 green in 2.1 seconds.

## Translation (InferKitAppleSwift)

`NFKTranslationBackend` wraps the Translation framework, which is Swift-only and therefore lives in
the companion. Two measured facts shape it.

- **The framework answers nothing in a test bundle.** `LanguageAvailability.status(from:to:)` and
  `supportedLanguages` both return neither a value nor an error, and `TranslationSession` behaves the
  same way. The framework is built around a SwiftUI presentation, and outside one it stays silent.
  The synchronous contract turns an async call into a blocking wait, so the wait needs a deadline:
  without one the calling thread is gone for the life of the process. `responseTimeout` is public,
  defaults to 60 seconds, and reaching it reports `kNFKError_InferenceNotReady`.
- **An unknown language code never returns either.** Asked about a code it does not know, the
  framework does not report `unsupported`; it reports nothing. The backend checks both codes against
  the published `supportedLanguages` before it puts a pair to the system, so an unknown code is
  refused with `kNFKError_InferenceUnsupported` rather than waiting.
- **A session detects no source language.** `TranslationSession(installedSource:target:)` takes a
  concrete source; the "und" the backend once passed for an absent one failed every call with "Unable to
  Translate" (2026-10-26). The backend detects the source with `NLLanguageRecognizer`. A short text
  misreads ("Hi" reads as Catalan), so a detected language outside `supportedLanguages` is detected again
  with `languageConstraints` set to the supported codes, plus `zh-Hans` and `zh-Hant` for `zh`, since
  NaturalLanguage names Chinese by script. A detected language equivalent to the target
  (`Locale.Language.isEquivalent(to:)`) returns the text unchanged; an undetectable text is refused
  before any framework call.

The three outcomes stay distinct: a pair the system will not translate is `unsupported`, a pair whose
model is not installed is `notReady`, and silence is also `notReady`. The tests reflect what this
environment can prove: the contract and the refusals run everywhere, and a test that needs the
framework to answer skips when it does not.

`NFKDynamicBackend` names `NFKMLXTranslationProvider` ahead of `NFKTranslationProvider` for
`NFKCapabilityTranslation`, so an MLX translator answers where one is linked and Apple's framework
answers otherwise.

## SoundAnalysis and NaturalLanguage

- `NFKSoundClassificationBackend` runs `SNClassifySoundRequest` over Apple's built-in taxonomy. Each
  analysis window becomes an `NFKAudioSegment` under `NFKOutputSegments`, and the clip's own best
  guesses arrive under `NFKOutputClassifications`. `minimumConfidence` is 0.3 by default, which a
  short clip of a single sound does not always clear; the examples set it lower and say why.
  The built-in classifier (`initWithClassifierIdentifier:error:`, `SNClassifierIdentifierVersion1`,
  `knownClassifications`, `windowDuration`) is macOS 12, iOS 15, tvOS 15, above the core's floor:
  `isReady` is NO below it, `knownSounds` is empty, and a run reports `kNFKError_InferenceUnsupported`.
- `NFKTextEmbeddingBackend` reads `NLEmbedding.sentenceEmbeddingForLanguage:`, and only that. The
  language is the one set on the backend, or English when none is set, and the text's own language is
  detected where the caller asks for it. `+availableLanguages` probes a candidate list rather than
  naming what the OS ought to have, because which languages carry a sentence embedding is the
  installed system's answer.
