<!-- Auxiliary reference for AGENTS.md / CLAUDE.md. This file holds the accumulated maintainer
notes that used to live inline in those files; the agent guidelines point here. Add new notes on
this subject to this file, not to AGENTS.md / CLAUDE.md. Keep the Documentation Style rules. -->

# InferKitMLX (companion package)

Package overview, the bring-your-own backend seams, and the Objective-C bridging layer.

Everything here builds for iOS. `mlx-swift-examples` is gone: it was pulled in for one thing, the
bundled text-to-image model, and its pinned revision declared an iOS 16 floor while depending on
mlx-swift products that require 17 (upstream `main` has the same defect), which failed every iOS build
from deep inside the graph. `NFKMLXBackend` is now built from this package's own parts —
`NFKMLXSDTextEncoderNet`, `NFKMLXSDUNet`, `NFKDDIMScheduler`, `NFKMLXSDAutoencoder` — so the gating
(`condition: .when(platforms: [.macOS])` and the matching `#if os(macOS)`) is gone with it, along with
17 of the 18 transitive packages the companion used to resolve.

`InferKitMLX/` is a separate SwiftPM package (Apple Silicon, macOS 14 / iOS 17 — MLX's floor). It
depends on the core (`.package(path: "..")`) and `mlx-swift`, and on nothing else at runtime
(`swift-numerics` arrives through mlx-swift; the swift-docc-plugin chain is dev-only). It keeps MLX
out of the core so the core stays cross-platform and dependency-free.

Backends there adopt the same `NFKInferenceBackend` protocol from Swift:

## Backends, factories, and the Objective-C surface

- `NFKMLXBackend` (`@objc`) — a bundled Stable Diffusion release: `.stableDiffusion15`,
  `.stableDiffusion21Base`, or `.sdxlTurbo`. No image input runs text-to-image; a `CGImage` under
  `NFKInputImage` runs image-to-image (`NFKParameterStrength` controls source retention). It resolves
  the release's repository, downloads its files through the core's `NFKHFHub` (which caches at
  `<cache>/<repo>/<revision>/<path>`, reproducing the release's own tree), and builds
  `NFKMLXTextToImage` around them. SD 2.1 base is a **gated** repository: `NFKHFHub.accessToken` or
  `HF_TOKEN` supplies the credential. The backend loads a release at the precision it was published in
  (`precision`, an `@objc` `NFKMLXWeightPrecision`, default `.checkpoint`); the parity records were
  measured at `.float32`, which a half-precision release costs twice the memory to reach.
- `NFKMLXModuleBackend` — a bring-your-own MLX image model: supply a `@Sendable (MLXArray) -> MLXArray`
  forward closure; the backend handles the InferKit contract and the RGB `CGImage ↔ MLXArray` bridge.
- `NFKMLXMattingBackend` — a bring-your-own MLX matting model (keyer / background remover): plate under
  `NFKInputImage` + optional hint under `NFKInputMask` → `(plate, hint) -> [H,W,4]` closure → straight
  RGBA image. `NFKMattingConfiguration` adds the matte under `NFKOutputMask`, premultiply, color space,
  byte-level tiling for large plates, and `MTLTexture` output.
- `NFKMLXTensorBackend` — general named-tensor backend, `[String: MLXArray] -> [String: MLXArray]` over
  `NFKMLXTensorPort`s, for multi-input/multi-output image models.
- `NFKMLXSpeechBackend` (`@objc`) — a bring-your-own MLX text-to-speech backend: supply a
  `@Sendable (String) -> MLXArray` closure returning a mono waveform in `-1...1`; the backend reads the
  prompt (`NFKInputPrompt` or `NFKInputMessages`), writes a 16-bit PCM WAV via `NFKMLXWaveFile`
  (Foundation-only, unit-tested), and returns an `NFKAudioAsset` under `NFKOutputAudio`.
  `NFKMLXReferenceModels.registerToneSpeech` is the shipped reference (`tone-speech`), so ObjC builds
  the text→audio path by name. This is the first backend for the audio modality.
- **The shared audio read (2026-12-06).** Every audio backend decodes its input through
  `NFKMLXWaveFile.read` (mono mix) or `readChannels` (channels kept), from an `NFKAudioAsset`'s file or
  from `NSData` holding a file.
  - A 16-bit PCM WAV, plain or `WAVE_FORMAT_EXTENSIBLE` → parsed directly, each sample divided by 32767,
    the inverse of the writer. Parity records that read a WAV depend on this path staying exact.
  - Any other data → decoded by Core Audio (`AudioFileOpenWithCallbacks` over the bytes, then
    `ExtAudioFile` with a float32 client format at the file's own rate and channel count). That covers
    WAV at other widths and in floating point, RF64, AIFF, CAF, FLAC, MP3, and AAC. Core Audio scales an
    integer sample by 2^(bits − 1).
  - Data Core Audio does not read, and a file with no samples → nil, which `NFKMLXAudioInput` reports as
    `kNFKError_InferenceUnreadableInput` (see "Audio inputs: one reader").
  - The read never resamples. A backend whose model has a native rate calls `NFKMLXAudioRate.matched`
    on what it reads and writes its result at the model's rate, which the asset states.
  - `read` averages the channels, which is what a mono model takes. A model that reads channels calls
    `readChannels` and `NFKMLXWaveFile.planar`. A model with a fixed channel count converts with
    `NFKMLXWaveFile.converted(_:to:)`, the rule of Demucs's `convert_audio_channels`: a mono clip
    repeats, a wider clip keeps its first channels, and fewer channels that are not mono are refused.
    Demucs, HT Demucs, and All-In-One's mixture path convert to the separator's two channels. Apollo and
    DAC run each channel on its own and write the file's channel count back.
- **Declared keys (2026-09-18).** Every backend class here implements the core protocol's optional
  `supportedParameterKeys` / `supportedInputKeys`, so a caller reads what an engine acts on: the
  Foundation Models provider bridge derives Apple's capabilities from them, and a router picks the
  engine a request needs. A backend that reads one input and no parameters declares exactly that,
  which is a different answer from declaring nothing. Rules that keep the declarations honest:
  - Declare only what the code reads. `NFKMLXLanguageBackend` declares the core sampling keys,
    `NFKParameterJSONSchema`, `NFKParameterOutputFormat`, `NFKParameterChoices`, and every
    `NFKMLXGenerationParameterKey`; it does not declare `NFKParameterTopK` or `NFKParameterTools`,
    which it does not read.
  - A closure backend cannot know what its closure reads, so the caller names it:
    `NFKMLXModuleBackend` and `NFKMLXMattingBackend` take `forwardInputKeys` / `forwardParameterKeys`
    on the request-aware initializer, whose forward may throw to refuse a request, and `NFKMLXDiffusionBackend` takes `encodedInputKeys` /
    `encodedParameterKeys`. Each unions them with the keys the class itself reads. AdaIN passes
    `NFKInputControl` and `NFKParameterStrength`, SAM passes `NFKSAMPointKey`
    (`NFKMLXSAMParameterKey.point` from Objective-C), and
    `NFKMLXTextToImage` passes the prompt pair and `NFKParameterWidth` / `NFKParameterHeight`. Those
    two sets are `NFKMLXTextToImage.encodedInputKeys` / `.encodedParameterKeys`, and the lazy
    `NFKMLXBackend` reads the same two: asking the backend it builds would download the release.
  - `NFKMLXTensorBackend` derives its inputs from the configured ports.
  - A new model that reads a request key beyond its class's own adds it at the construction site, or
    the declaration lies. `NFKMLXDeclaredKeysTests` covers the fixed sets, the unions, and the ports.
- **Model catalog (2026-10-15).** `NFKMLXModelDescriptors` (`NFKMLXCatalog.swift`) is the
  `NFKModelDescriptorProvider` that `NFKModelCatalog.sharedCatalog` looks up by name, so linking the
  package lists its models.
  - An entry is an internal `NFKMLXCatalogEntry` whose defaults are the package's: engine `mlx`, macOS 14
    and iOS 17 on Apple silicon, resident weights, introduced in 0.4.0. Its `descriptor()` reads the
    entry through `descriptorWithDictionary:error:`, the reader a plugin's manifest goes through. The
    internal helpers `NFKModelPort.input` / `.output`, `NFKModelOption.option`, `NFKModelLicense.license`
    / `.apache2` / `.mit` / `.inferKit`, `NFKModelSource.hub` / `.noDownload`, and
    `NFKModelVariant.variant` keep an entry short.
  - Entries live per modality. `NFKMLXCatalogReference.swift` holds the six stand-ins: `standIn`, source
    kind `none`, InferKit's MIT license. `NFKMLXCatalogImage`, `…Video`, `…Language`, and `…Audio` each
    hold `entries` and `registerAdditionalModels()`, which `NFKMLXReferenceModels.registerAll` calls. A
    model with a factory and no registry name registers there, under its entry's `registryName`, with
    no edit to `NFKMLXReferenceModels.swift`.
  - Every backend class declares `supportedOutputKeys`: each result key it can write, conditional ones
    included. The language backends share `NFKMLXToolCalling.outputKeys` (text, tool calls, assistant
    turn). A set the configuration fixes follows it: the matting backend adds `NFKOutputMask` when it
    emits the matte, the tensor backend lists its output ports, and the separators list their stems.
    `NFKMLXGenerationBackend.init` takes a required `outputKeys:`, so each closure backend names what
    its closure writes.
  - `NFKMLXCatalogTests` checks that the shared catalog finds the provider and hides the stand-ins, that
    every descriptor round-trips through its dictionary, that identifiers are unique, that every
    registry name is registered after `registerAll()`, and that each stand-in backend declares exactly
    its descriptor's ports and options.
  - The measurements, the snapshot, and the completeness rules are in "Model catalog" below.
  - The families with a judge list their `model_type` (`modelTypes`), and
    `NFKMLXModelDescriptors.descriptor(for:matching:)` (`NFKMLXRepositoryMatching.swift`, one judge per
    family in `NFKMLXFamilyJudge`, grouped in `NFKMLXRepositoryMatching{Audio,Forecasting,Gemma,Vision,
    Translation,Hybrid}.swift`) answers the
    core resolver for them: it judges another repository against the family's loader and measures it the
    way `Tools/catalog/measure.py` does. The judgments' refusals and the measurement are in
    `model-resolver.md`.
- **Reasoning and usage (2026-09-19).** The core's three reasoning keys reach the MLX text backends.
  `NFKMLXReasoning.swift` holds the pieces; `NFKMLXReasoningTests` covers them without the runtime,
  since all of it is text work.
  - **The markers are a value, not a constant, because the shipped families disagree.** Qwen3 writes
    `<think>` … `</think>` and continues with the answer. gpt-oss writes the harmony channels:
    `<|channel|>analysis<|message|>` … `<|end|>` and then `<|start|>assistant<|channel|>final<|message|>`,
    so the format carries an `answerPrefix` as well, or the scaffolding would land in the answer.
    `NFKMLXReasoningFormat` is `@objc` with both as presets, and a request names one under
    `NFKMLXGenerationParameterKey.reasoningFormat` by preset name or by the markers themselves.
  - The format is **detected from the release's own chat template**, which is what renders a prior
    chain back into the prompt and so states the markers. Either marker is enough. A run with no
    Jinja template splits nothing, because there is no way to know what the model wraps a chain in;
    it does not guess from the text.
  - **The reasoning effort can be honored, through the template rather than the backend.** The two
    families spell the control differently and neither is a number: Qwen3's template tests
    `enable_thinking` and pre-closes the block with `<think>\n\n</think>` when it is false, while
    gpt-oss's takes a `reasoning_effort` string and writes `Reasoning: <level>` into its system
    message. So the backend binds BOTH variables (`enable_thinking` = the level is not light;
    `reasoning_effort` = light/moderate/deep renamed to low/medium/high, another string as written)
    and lets the release's own Jinja decide. A template that reads neither renders unchanged, which
    is what an unused binding means in Jinja. `NFKMLXChatTemplateRenderer.render` gained a
    `variables:` parameter for this. Gemma 4 is the third format (`NFKMLXReasoningFormat.gemmaChannels`,
    `<|channel>thought` … `<channel|>`), and its backends bind `enable_thinking` alone
    (mlx-models-gemma.md, "Thinking"). A request that names a level with no Jinja template is refused,
    and the Gemma backends refuse it outright, since neither has anywhere to put it.
  - Usage: the runtime knows the prompt, the reply, and what a retained prompt cache served, so all
    three are always reported. `NFKMLXPromptCache.sharedPrefixLength` records what `align(to:)`
    matched, which is the only way to recover the cached share after generation. The chain's share
    is reported only where a format applied, because without one the backend cannot say whether the
    text holds a chain; it is found by **bisecting** the decoded prefix rather than re-encoding the
    chain, since a detokenizer's output grows with its input.
  - `NFKMLXLanguage.chatTemplate(inDirectory:)` reads the release's template (`chat_template.jinja`
    beside the weights, else `tokenizer_config.json`, including the 5.x named-template list), shared
    with the Gemma 3 backend, which had the only copy. The release factory still defaults
    `chatTemplate` to `.none`, so a caller sets it; without it the chain is not split and the effort
    is refused.
  - Measured live on the released Qwen3-0.6B: "What is 2 + 2?" costs 19 input and 156 output tokens
    with 147 in the chain, and the answer comes back as "2 + 2 = 4." alone; at
    `NFKReasoningEffortLight` the same question costs 8 output tokens with no chain. A second
    request sharing a prefix reported 5 of its 6 input tokens as cached. gpt-oss is covered by the
    marker and detection tests only, not by a run.
  - A backend that samples text reads `NFKParameterRepetitionPenalty` through `NFKMLXRepetitionPenalty`
    (or `NFKMLXStepSampling.readRepetitionPenalty`) and `NFKParameterStopSequences` through
    `NFKMLXStopSequences`, and declares both keys. `watching(_:decode:onToken:)` ends the run,
    `cut(_:at:)` trims the reply, and `settled(_:)` holds a partial back. The penalty covers the prompt's
    tokens and the reply's on every decode path, drafted and constrained runs included. Sa2VA, the
    transcribers, Florence-2, TrOCR, and the translators decode greedily or by beam and read neither key.
  - A chat backend reads its messages through `NFKMLXMessageContent.messages(of:)`, which joins text
    parts and refuses any other part. `NFKMLXContextRoom.bounded` refuses a negative token limit and a
    prompt of no tokens, and `NFKMLXStepSampling.topP(from:)` refuses a top-p outside (0, 1].
  - `NFKMLXLanguageBackend`, `NFKMLXDecoderBackend`, and the Gemma, Gemma 4 multimodal, Mamba, Granite,
    Nemotron, DeepSeek, vision chat, T5Gemma 2, Voxtral, and Granite Speech backends stream a submitted
    job through `NFKMLXGenerationJob`: the generation loop's `onToken`
    (`NFKMLXLanguageBackend.tokenObserver`) reports each token, and answering false ends the run at the
    next token once the job is cancelled. `NFKMLXPartialReply` splits the reply
    so far at the run's reasoning markers, holds back a trailing piece of a marker or a trailing
    replacement character so each partial extends the last (`NFKInferenceServer` sends the difference
    and skips a partial that does not), and stops the answer at a call marker when the request offers
    tools. A partial decodes the whole reply, so one is built at most every 50 ms
    (`partialResultInterval`, 0 in the tests). A prompt that ends by opening the chain makes the
    first tokens reasoning before any marker arrives. The run is inside `NFKMLXRunScope.running`, so a
    loop reads the cancel anywhere. A backend calls `NFKMLXRunScope.verify()` once it holds its
    generation lock, and passes `NFKMLXRunScope.wasInterrupted` as a conversation's `failed`, so a
    cancelled run drops the conversation it continued and the next turn prefills its whole prompt. A
    decode without partial text (the translators, Florence-2, TrOCR, Sa2VA, Canary) submits through
    `NFKMLXRunScope.submit` and calls `continues(after:of:)` each step, or passes `tokenCounter(of:)`
    as its `onToken`.
- `NFKStableDiffusionProvider` (`@objc`) — the bridge that lets the core activate the bundled
  `NFKMLXBackend` (Stable Diffusion) without depending on InferKitMLX. It conforms to the core's
  `NFKDynamicBackendProvider` and is named exactly the default the core tries for its `stable-diffusion`
  capability, so linking InferKitMLX makes `NFKDynamicBackend.stableDiffusionBackend()` return a working
  SD backend, built lazily. It returns SD 1.5: the ungated release, so the capability activates with
  no credential. See "Dynamic backend discovery" in `core-runtime-notes.md`.
- `NFKMLXImageBridge` — shared image ↔ `MLXArray` conversion, preserving alpha, so a matting model
  returns a cutout rather than three channels. It reads every representation the core accepts under an
  image key: a `CGImage`, a 32BGRA or 32RGBA `CVPixelBuffer` (drawn through `NFKImageCoding`, which is
  what `NFKValueCoding` makes of an image file), and a BGRA8 or RGBA8 `MTLTexture`. A backend that
  needs a `CGImage` takes it from `cgImage(fromValue:)`, never from a `CGImage` type check of its own.
  Every read returns straight RGBA, the form Pillow decodes a PNG into:
  - `CGImage` → drawn into a 16-bit premultiplied context and divided back by alpha. The 16 bits recover
    every straight 8-bit value under nonzero alpha exactly (a 256 × 256 color-by-alpha sweep); the 8-bit
    context read before returned premultiplied color (200 under alpha 128 read as 100), and dividing an
    8-bit draw loses up to 127 levels at low alpha. Opaque pixels read as the 8-bit draw read them,
    color matching included. Zero alpha reads as zero color.
  - `CVPixelBuffer` → the premultiplied `CGImage` `NFKImageCoding` makes of it, divided back. A buffer
    `NFKImageCoding.pixelBuffer(with:)` drew stores 8-bit premultiplied color, so 200 under alpha 128
    reads back as 199.
  - `MTLTexture` → its bytes as stored, read as straight, the form `texture(rgba:…)` writes by default.
  A processor whose reference makes an RGB image first takes the opaque `CGImage` it would make before
  resizing. `droppingAlpha` is Pillow's `convert("RGB")`: a straight 8-bit image re-reads its own pixels
  as opaque, so the color under zero alpha survives. `compositedOnWhite` is Pillow's `alpha_composite`
  onto white and its alpha-masked `paste` onto white, which both round `(c·a + 255·(255 − a)) / 255` to
  nearest (a 256 × 256 sweep against Pillow 11.3, 0 mismatches). Each returns an opaque input as it is,
  so opaque pictures reach the processors unchanged. The readers:
  - Pixtral (`PixtralImageProcessor`, slow) → onto white.
  - SmolVLM2 (`SmolVLMImageProcessor`, slow) → onto white.
  - Gemma 4 (transformers 5.16, torchvision backend) → alpha dropped.
  - A ControlNet control image (diffusers `VaeImageProcessor`, `do_convert_rgb=True`) → alpha dropped.
  The releases name the slow processors in `preprocessor_config.json`, and transformers 4.57 loads the
  slow one when `use_fast` is unset. Both fast processors drop alpha instead. Face alignment's crop and
  paste-back draw into contexts whose images keep their premultiplied tag, so they need neither.
  `opaqueBytes(from:opaque:colorSpace:)` and `rgbTensor(from:opaque:colorSpace:)` (2026-12-07) are the
  same two choices for any input value, as bytes or as the `[H, W, 3]` tensor a backend takes: `.stored`
  or `.compositedOnWhite`. A texture reads from its stored bytes. `tensor(from:channels:colorSpace:)`
  with three channels still reads black under zero alpha, which no reference loader does; a backend
  whose reference loads through Pillow or OpenCV calls `rgbTensor(from:opaque: .stored, …)`. The
  detectors, the pose estimators, CLIP, and SigLIP 2 do. `grayImage(_:width:height:)` makes the 8-bit
  gray image without alpha that an instance mask is returned as.
  The audit of 2026-12-16 moved every remaining three-channel read whose reference keeps the stored
  color to `.stored`. Each reference, as read that day:
  - SAM 3 → transformers' `Sam3ImageProcessor`, `do_convert_rgb` true, `convert("RGB")`. The `sam3`
    package's `set_image` converts nothing and fails on four channels.
  - SAM 2 video → the `sam2` package's frame loader, `convert("RGB")`; transformers decodes to `rgb24`.
  - Depth Anything 3 (the estimator backend, `camera(for:)`, `rays(for:)`) → `InputProcessor._load_image`,
    `convert("RGB")` for a path, an array, and a PIL image.
  - Cosmos tokenizer (images and video frames) → `cosmos_tokenizer/utils.py` `read_image`, `[..., :3]`.
  - TAESD → `taesd.py`, `convert("RGB")` for the three-channel releases.
  - FLUX.2 (references, the inpainting image and its mask, both entry points) → `Flux2ImageProcessor`,
    `do_convert_rgb` true; the mask processor's `convert("L")` drops alpha too.
  - FLUX 3 references → diffusers' `Flux3ImageProcessor`, `do_convert_rgb` true. Its prompt upsampler
    composites onto white, a separate read in the upsampler's own backend.
  - The diffusion backend's three-channel plate and the ControlNet control image → diffusers'
    `load_image` and `VaeImageProcessor(do_convert_rgb=True)`.
  - V-JEPA 2 (image, video frames, `NFKMLXVJEPA2Processor.clip(frames:configuration:)`) → transformers
    decodes video to `rgb24`; its video processor sets no RGB conversion and fails on four channels.
  - `NFKMLXTrainingData.tensor` and `batch` → the training scripts' `convert("RGB")`. `matte` and
    `labels` keep the plain read, so an unpainted pixel of a painted mask reads 0.
  - Matting with a three-channel plate, TrOCR, Grounding DINO (inference and training), Sa2VA, a
    three-channel `NFKMLXTensorBackend` port, and `NFKMLXVideoBackend` frames → switched on 2026-12-23 so
    every picture read agrees with the detectors. A four-channel plate or port keeps its alpha.
  Left on the plain read, with no reference loader: `NFKMLXMatteRefiner` (its operations are this
  package's own), the SIGGRAPH 17 colorizer's hint image (the reference builds hints from clicks), the
  matting hint, and a one-channel `NFKMLXTensorBackend` port (a mask, whose transparent pixels are
  unpainted).
  `NFKMLXTransparentImage` (tests) makes a transparent picture beside the opaque one of its stored
  color; each switched read answers the two alike. A model whose forward is slow (Depth Anything 3,
  SAM 2, SAM 3, Cosmos, TAESD) routes its sites through one read helper, and the test reads that
  helper against the stored color and a blackened control. A randomly initialized network can map
  every input to one output, so a comparison of its outputs alone tells the two reads apart only with
  that control.
  **Resizes (`NFKMLXResample`).** `resizeBilinear` is `F.interpolate(mode="bilinear")`: two source
  samples an axis at any scale, which is right inside a network and aliases an image reduction.
  `resizeAntialiased(_:height:width:filter:)` (2026-12-07) is an image processor's resize, Pillow's
  `Image.resize` and torchvision's `resize(antialias=True)`: the filter's window widens with the
  reduction, each output's weights sum to one, and the result is clamped to `0...1`. It runs as two
  matrix products on the tensor and equals `NFKMLXPILResample`'s 8-bit result within that resize's
  rounding, one level a pass (`NFKMLXResampleTests`). `NFKMLXPILResample` stays the choice where a
  parity record needs the exact bytes.
  Its CoreGraphics, CoreVideo, and Metal byte halves are unit-tested.
- `NFKMLXPillowLanczos` and `NFKMLXPILResample` (`.pil`) — Pillow's 8-bit `Image.resize`: one fixed-point
  pass an axis at 22 fractional bits, the intermediate rounded to 8 bits, an axis whose size is unchanged
  skipped. When both axes change, the order decides the bytes:
  - the height shrinks and `2 · (outWidth − width) > outHeight − height` → height first;
  - otherwise → width first (`NFKMLXPillowLanczos.resamplesHeightFirst`).
  The rule comes from black-box probes of Pillow 13.0. Every probed resize matched exactly one of the two
  orders, and the boundary is the same for bilinear, bicubic, and Lanczos. It held on 1,859 random sizes up
  to 80 px (388 of them under all three filters), 60 up to 1,300 px, and 690 sizes at the boundary up to
  1,500 px, where a margin
  `2 · (outWidth − width) − (outHeight − height)` of −1 or 0 takes the width first and 1 the height first.
  An aspect-preserving shrink takes the height first exactly when the image is more than twice as tall as
  wide; a square-to-square resize never does. `.torchvision` keeps the width first, which was not
  re-measured. `NFKMLXTripoSGPreparationTests` holds the cases.
- Direct `@objc` factories (the primary ObjC path for shipped real models, no registry): every real
  model class exposes `+backendWith[Variant:]weightsURL:error:` (local weights, nil → random weights,
  `isReady` true) and a download companion `+backendWith[Variant:]repo:weightsPath:revision:cacheDirectoryURL:error:`
  (downloads via `NFKHFHub` then builds; blocking — run off the render thread). Each blocking download
  factory has an async peer `+backendWith[Variant:]repo:weightsPath:revision:cacheDirectoryURL:completionHandler:`
  (the handler gets `(id<NFKInferenceBackend>, NSError *)`; it runs on the download's background queue over
  the core's async `NFKHFHub`), so the caller does not hand-thread the fetch. `NFKMLXHub` has the same
  `…completionHandler:` peer. Variant models take an
  `@objc` enum: `NFKMLXRealESRGANVariant` (x4/anime/x2), `NFKMLXDepthVariant` (small/base/large),
  `NFKMLXDepth3Variant` (small/base/large), `NFKMLXNAFNetVariant` (sidd/goPro/reds/siddWidth64/goProWidth64),
  `NFKMLXYOLOVariant` (nano/small/medium/large/extraLarge), `NFKMLXU2NetVariant` (full/light),
  `NFKMLXWhisperVariant`, `NFKMLXSAMVariant` (compact/vitB/vitL/vitH), `NFKMLXSwinIRVariant`,
  `NFKMLXRVMVariant` (mobileNetV3/resNet50), `NFKMLXRTDetrVariant` (r50vd/r18vd/r34vd/r101vd, and the four v2 releases),
  `NFKMLXRFDetrVariant` (base/nano/small/medium/large), `NFKMLXCLIPVariant` (vitB32/vitB16/vitL14/vitL14At336),
  `NFKMLXSigLIP2Variant` (every release), `NFKMLXSNACVariant` (speech24kHz/music32kHz/music44kHz),
  `NFKMLXHTDemucsVariant` (fourStem/sixStem); single-config models omit it. Every size a family's
  authors released is a case on its enum — that was audited against the release lists in September
  2026 and closed (`NFKMLXReleasedSizesTests`), so a missing size is a defect, not a backlog item. Each `register()` delegates to the
  local factory (DRY), so registry/`registerAll()`/`NFKMLXHub` behavior is unchanged. The `*Configuration`
  structs stay Swift-only; the enum is the ObjC knob. The shared `NFKMLXDownload` helper wraps both the
  blocking (`weightsURL`) and async (`backend(…build:completionHandler:)`) download (used by `NFKMLXHub`
  and these factories). A model that builds from a whole release directory downloads through
  `NFKMLXReleaseDownload.directory(repo:revision:cacheDirectoryURL:required:optional:weights:)` (in
  `NFKMLXMarian.swift`): required files fail the download when absent, optional ones are fetched when
  served, and the first weights entry served is fetched with every shard its index names, relative to
  the index's own folder. It returns the snapshot root whatever folders the files sit in, and a
  weights entry that fails reports each candidate's error, so a refused credential reads as one. A
  release laid out in component folders (FLUX, FLUX.2, Music 3) goes through the `components:` overload
  in `NFKMLXReleaseComponents.swift`. Each class keeps its lists as `requiredFiles` / `optionalFiles`
  / `weightFiles`, and the tests prove them complete offline: `NFKMLXReleaseStore.offline` (test
  support) links only the listed files from the validation store into a cache and runs the factory
  through `NFKMLXReleaseDownload.using(NFKOfflineHub)`, which refuses the network, so a list that
  misses a file the model reads fails its build. Releases whose weights exceed about 8 GB are checked
  download-only (configuration and tokenizer loaded, every shard present). One test reaches the network:
  `testKokoroDownloadsItsReleaseLive` (opt-in, `INFERKIT_LIVE_RELEASE_DOWNLOADS=1`, run through the LMC
  lock) fetches `hexgrad/Kokoro-82M` into a fresh cache and speaks; measured 2026-09-23, 18.5 s for the
  first build (about 330 MB) and 0.1 s for the cached rebuild, with only the named voice fetched then. From
  2026-10-27 the download also fetches the other 53 voicepacks as optional files (about 360 MB), and the
  test checks that one of them arrives. Not every directory is a
  release: none is left without a download today, and Kokoro's became one when the native reader
  learned a bare-tensor root (`torch.save(tensor)`, its voicepacks). All
- `NFKMLXModelRegistry` (`@objc`) — lets an Objective-C consumer build and run an MLX model without
  writing Swift: a model author registers a factory by name from Swift (capturing the `MLXArray`
  forward), and ObjC calls `+backendNamed:weightsURL:error:` to get an `id<NFKInferenceBackend>`. The
  bring-your-own-closure backends (`NFKMLXModuleBackend`/`MattingBackend`/`TensorBackend`/`SpeechBackend`)
  stay registry/Swift-only (their init takes a Swift closure); the shipped real models use the direct
  factories above.
  `NFKMLXReferenceModels.registerGreenScreenKeyer` is the shipped reference; a learned keyer
  (CorridorKey's GreenFormer) registers the same way. `InferKitMLXObjCExamples` proves the ObjC path.
  `NFKMLXReferenceModels.registerAll` registers every shipped model at once — the real models
  (`real-esrgan-x4` + `-anime` + `real-esrgan-general-x4v3` + `real-esrgan-anime-video-x4v3`, `depth-anything-v2-small`/`-base`/`-large`, `depth-anything-3-small`/`-base`/`-large`, `triposr`, `stable-fast-3d`, `spar3d`, `trellis-image-large` + `trellis-text-base`/`-large`/`-xlarge`, `hi3dgen`, `triposg` + `triposg-scribble`, `midi-3d`, `lama-inpaint`, `sd-inpaint`,
  `fast-style-transfer`, `adain`, `clip-vit-b-32`/`-b-16`/`-l-14`/`-l-14-336`, `siglip2-base-patch16-224` and every other SigLIP 2 release under its own name, `taesd`, `robust-video-matting` + `-resnet50`, `codeformer`, `zero-dce`, `zero-dce-plus`, `modnet`, `yolo`, every YOLOv9/v10/11/12/26 release under its checkpoint stem (`yolo11n` … `yolo26x`),
  `segformer-b0`, `swinir-x4`, `hat-x4`/`hat-l-x4`/`real-hat-gan-x4`, `colorizer-eccv16`, `ddcolor`/`ddcolor-paper`/`-artistic`, `pose-simplebaseline`, `vitpose-base-simple`/`vitpose-base`, `deeplabv3`, `conv-tasnet`, `denoiser`,
  `vad-marblenet`, `silero-vad`, `dac`, `snac`/`snac-32khz`/`snac-44khz`, `bigvgan-v2-24khz`, `mimi`, `audio-tagger-panns`, `bisenet`, `video-super-resolution`, `cosmos-tokenizer-ci8x8`/`-ci16x16`/`-di8x8`/`-di16x16`/`-cv4x8x8`/`-cv8x8x8`/`-cv8x16x16`/`-dv4x8x8`/`-dv8x8x8`/`-dv8x16x16`, `htdemucs`/`htdemucs-6s`, `rtdetr`/`rtdetr-r18vd`/`-r34vd`/`-r101vd`, `rtdetr-v2-r18vd`/`-r34vd`/`-r50vd`/`-r101vd`, `rf-detr`/`rf-detr-nano`/`-small`/`-medium`/`-large`, `rf-detr-seg`/`rf-detr-seg-small`/`-preview`/`-medium`/`-large`/`-xlarge`/`-xxlarge`, `birefnet`, `sam`, `sam2`, `u2net`/`u2netp`, `isnet`, `mpsenet`, `gtcrn`, `sgmse`, `storm`, `mossformer2-se`, `deepfilternet3`, `voicerestore`, `resemble-enhance`, `metricgan-plus`, `cmgan`, `frcrn`, `mossformer2-sr`, `nuwave2`, `apollo`, `basic-pitch`, `allin1`, `muscriptor`/`muscriptor-small`/`muscriptor-large`, `hft-transformer`, `opus-mt`, `m2m100`, `small100`, `nllb-200`, `madlad400-3b-mt`, `translategemma`, `seed-x`, `hy-mt1.5`, `hy-mt2`, `real-esrgan-x2`, `nafnet`, `colorizer-siggraph17`, `marigold-depth`, `stablenormal-turbo`, `sd-x4-upscaler`, `retinaface-mobile025`, `bisenet-v2`, `rife`, `rife-v4`, `raft`, `whisper-tiny`, `demucs`, `minimax-music3`, `stable-audio-open-1.0`, `chronos-bolt-base`, the clip backends `rife-clip`, `rife-v4-clip`, `video-super-resolution-clip`, `robust-video-matting-clip`/`-resnet50-clip`, `sam2-video`, and the release-directory models `parakeet-tdt`, `nemotron-asr-streaming`, `canary-1b-v2`, `voxtral-mini-3b`, `granite-speech-3.3-2b`, `qwen3-tts-12hz-0.6b-base`/`-0.6b-customvoice`/`-1.7b-base`/`-1.7b-customvoice`/`-1.7b-voicedesign`, `phi-4-multimodal`, `bagel-7b-mot`, `codestral-mamba`, `granite-4.0-h`, `nemotron-nano-2`, `nemotron-3-nano-4b`, `qwen4-exp`, `qwen3.5`, `ltx-video-0.9.0`, `ltx-2.3`/`ltx-2.3-distilled-1.1`/`ltx-2.5`/`ltx-2.5-full`, `wan`, `wan2.2-animate-14b`/`wan2.2-animate-14b-distilled`, `wan2.2-fun-5b-control`/`-5b-inp`/`-5b-control-camera`/`-a14b-control`/`-a14b-inp`/`-a14b-control-camera`, `wan2.2-vace-fun-a14b`, `wan2.2-s2v-14b`, `wan-dancer-14b`, `skyreels-v2-df`, `self-forcing-dmd`, `krea-realtime-14b`, `skyreels-v3-r2v-14b`, `skyreels-v3-v2v-14b`, `skyreels-v3-a2v-19b`, `z-image`, `qwen-image-2.1`, `sd3`, `flux.1-schnell`, `flux.2-klein-4b`, `flux-3-image-klein`/`flux-3-image-klein-base`, `sana`, `flux.1-controlnet`, `sd3-controlnet`, `smolvlm2-500m`, `qwen3-vl-2b`, `pixtral-12b`, `gemma4-multimodal`, `gte-reranker-modernbert-base`, `qwen3-vl-reranker-2b`, `pplx-decider-flash-v1.2`/`pplx-decider-v1.2`, `timesfm-2.5-200m`, `sam3`, `grounding-dino-tiny`/`grounding-dino-base`, `grounded-sam`/`grounded-sam-base`, `fastspeech2-voice`, `clip-probe`, which refuse to build without a directory URL)
  and the reference stand-ins (`green-screen-keyer`, `tone-speech`, and the `diffusion-*` oracle
  pipelines, which are distinct from the real models of the same task). Depth `register` uses the
  `NFKMLXDepthConfiguration.small`/`.base`/`.large` presets; Real-ESRGAN `register` varies `blocks`
  (23 vs 6).
- `NFKMLXHub` (`@objc`) — combines the core's `NFKHFHub` download with the registry:
  `+backendNamed:repo:weightsPath:revision:cacheDirectoryURL:error:` downloads a model's weights from
  Hugging Face and builds the registered backend around them (fail-fast if the name is unregistered).
  `NFKHFHub` stays MLX-free in the core; this companion helper is where HF-download and MLX meet.
  `+backendForModel:variant:cacheDirectoryURL:progressHandler:completionHandler:` is the catalog-level
  call: it downloads a descriptor variant's source with progress and builds its registered backend, and
  `+hubWithCacheDirectoryURL:` returns the hub the factories use, for status and removal. Progress and
  cancellation reach every factory through the core's current `NFKDownload`; see "Release download
  layer" in `mlx-weights-and-formats.md`.
- `NFKMLXRandom` / `NFKMLXGPU` / `NFKMLXDevice` (`@objc`) — thin `NSObject` wrappers that expose MLX's
  global runtime knobs to Objective-C, which mlx-swift ships as a free `seed(_:)` function, a
  `GPU`/`Memory` enum, and a `Device` struct (none of which bridges to ObjC). `NFKMLXRandom.seed:` seeds
  the global RNG for reproducible weight init/sampling; `NFKMLXGPU` surfaces GPU memory management
  (`activeMemory`/`cacheMemory`/`peakMemory`/`cacheLimit`/`memoryLimit` getters,
  `setCacheLimit:`/`setMemoryLimit:`/`clearCache`/`resetPeakMemory`, all bytes). Use `MLX.Memory.*` (not
  the deprecated `MLX.GPU.*` memory members) to stay warning-free. It also reports what the machine
  has — `physicalMemory` (sysctl), `recommendedWorkingSetSize` (Metal's own budget, which is what a
  model should be sized against rather than the physical total), `reclaimableMemory` (the cache, which
  `clearCache` returns), `memoryPressure`, and `deviceArchitecture` — and
  `applyStandingLimits(cacheBytes:fractionOfRecommendedWorkingSet:)` sets a standing cache cap plus a
  soft memory limit derived from that budget. The standing cap is the version of `clearCache()` that
  does not have to be remembered at every model boundary.
  `NFKMLXGPU` adopts the core's `NFKServingRuntimeStatus` for `NFKInferenceServer`'s status route. Its
  report checks `metalLibraryURL` first, because a memory reading without the library aborts the
  process, and it never reads `cacheLimit`: mlx-swift 0.32's getter calls `mlx_set_cache_limit` twice
  on the first read in a process (to learn the value), which trims the cache. `memoryLimit`,
  `activeMemory`, `cacheMemory`, and `peakMemory` are plain reads.
  It also implements the protocol's optional `releaseCachedMemory` (2026-10-13), which the server calls
  after it unloads a model while none of its models runs or builds: `synchronize()` then
  `clearCache()`, skipped without the Metal library. Without it an unloaded model's buffers stay in
  MLX's cache.
  There is deliberately no `setWiredLimit:`. mlx-swift 0.31.6 admits a wired limit only through an
  async, scoped ticket — its synchronous `withWiredLimit` is deprecated and a documented no-op — so a
  persistent setter could only be a knob that silently did nothing. `NFKMLXGPU.withWiredLimit(_:_:)` is
  the scoped async Swift form, and stays Swift-only for the same reason the closure backends do.
  `NFKMLXDevice` selects the compute device — `currentType` and
  `performOnDeviceType:block:`, over the **scoped** `withDefaultDevice(_:_:)` rather than the deprecated
  global `setDefault(device:)`. The selection is task-local, so it does not cross a dispatch:
  measured, a block dispatched asynchronously inside the scope reports the global default, and so does a
  fresh `Thread`, while a synchronous call on the calling thread inherits it. That makes it the wrapper
  for `runInferenceForRequest:` and not for `submitInferenceJobForRequest:`, whose background queue takes
  the global device; a caller wanting a whole inference on the CPU runs the synchronous call inside the
  block on their own thread, which is where the contract puts a multi-second inference anyway. The `@objc`
  case names are given explicitly (`NFKMLXDeviceTypeCPU`/`…GPU`), since Swift would generate `…Cpu`/`…Gpu`.
- `NFKMLXHalfPrecision` / `NFKMLXArithmetic` (`@objc`): the arithmetic of a flash attention's exponentials
  (`softmaxExponential`), the shared softmax (`softmaxProbabilities`: the eager, math, upcast, and sink
  attentions and the routers), a router's kept-weight sum (`routingSum`), a half-precision forward's layer
  norms (`NFKReferenceRounding.layerNorm`, reached by `NFKLayerNorm`, `sd3AffineFreeLayerNorm`, and the float32
  norms of Wan, Wan Animate, and SAM 3), and the float32 exponentials a reference forms with `torch.exp`
  (`NFKReferenceRounding.exponential`). `.fast` is the default. `.reference` runs the Metal kernels in
  `NFKMLXReferenceKernels.swift` (`torchExp`, `torchSoftmax`, `torchHalfSoftmax`, `torchSoftplus`,
  `torchWindowPool`, `torchPackedSoftmax`, `torchLayerNorm`, `torchGroupNorm`, `torchSinusoid`, `torchLog`, and
  `torchSigmoid`), the host function `torchPower`, and the scans in `NFKMLXReferenceScans.swift`,
  each wrapped in a
  `CustomFunction` whose VJP is the gradient of the MLX operations it stands for. A kernel cannot dispatch on
  the CPU stream, so there the exponential takes MLX operations (`torchExpOperations`) and the softmax and
  layer norm take MLX's own. `NFKMLXBFloat16ParityTests` sets `.reference` in `setUp` and `.fast` in
  `tearDown`.
  - `torchExp` is Sleef's `expf` (`Sleef_expf4_u10`), which torch 2.8 computes for every vectorized float32
    exponential on ARM, `exp_u20` included, with `fma` where Sleef fuses. 0 of 1,048,576 results differ from
    torch's. `torchExpOperations` rounds each multiply-add and leaves 1.1% one unit apart.
  - `torchSoftmax` is torch's float32 `softmax`: the row maximum, Sleef's exponential of each
    `x − maximum`, their sum over 4 lanes (each lane's elements in order, a partial last vector into the
    first lanes, the lanes joined as `(a₀ + a₂) + (a₁ + a₃)`, a row shorter than 4 in order), and each
    exponential times `1 / sum`. A row gets a threadgroup of 32 threads, 4 of them carrying the lanes.
  - `torchRowSum` is torch's float32 `sum` over a row of up to 19 values: 4-lane vectors, the values past
    them summed in order and added into the first lane, then the lanes in order. MLX's sums in order and
    differs on 44% of 8-wide rows.
  - `torchLayerNorm` is torch's `RowwiseMoments` and `LayerNormKernelImpl`. A half-precision input is read in
    8-wide vectors, each widened to two 4-lane float32 vectors, and a float32 input in 4-wide vectors. The
    moments take Welford updates over chunks of 16 vectors, a binary cascade, the remainder one element at a
    time, and the lanes' join. A half-precision row's output is `(x · rstd + (−rstd · mean)) · γ + β`, and a
    float32 row's `((x − mean) · rstd) · γ + β`. torch's vector code rounds every operation, and its compiled
    scalar code fuses the lanes' join, each remaining element's second moment, and the output of a
    half-precision row narrower than 8. A row gets a threadgroup that computes up to 32 chunks in parallel and
    replays torch's cascade; a wider row's lanes compute their chunks in order. 0 of 13.7 million
    half-precision outputs differ from torch's, and the float32 cases of
    `testReferenceArithmeticComputesTorchsLayerNorm` (rows 7 to 5,120 wide, with and without the affine) match
    torch's SHA-256. The float32 kernel takes 4.4 to 4.9 times `MLXFast`'s time over Wan's 7,800 tokens at
    widths 1,536 and 5,120. A probe over torch's own `native_layer_norm` mean and rstd separated the two
    differences from the half-precision kernel: the moments match at 4-wide vectors exactly, and only
    `((x − mean) · rstd) · γ + β` of eleven output forms matches torch's output.
  - torch 2.13 changed the moment arithmetic. Its Welford update fuses both multiply-adds, and a merge of two
    partial moments fuses the second moment's spread into the sum of the two second moments. `torchLayerNorm`
    takes the release's form through `moments:` (`NFKTorchMoments.rounded` for torch 2.9 and earlier, `.fused`
    for 2.13 and later). Grounding DINO's oracle runs torch 2.14 and its layer norms take `.fused`.
  - `torchGroupNorm` is torch's float32 `group_norm`, reached by `NFKReferenceGroupNorm` (MLXNN's
    PyTorch-compatible `GroupNorm`) in `.reference`. torch reads each group's channels of a contiguous
    `[batch, channels, …]` tensor as one row and sums its moments as a float32 layer-norm row with `.fused`
    moments. It forms `rstd = 1 / sqrt(max(variance, 0) + eps)` in float64 from the module's float64 `eps` and
    rounds it once, then `scale = rstd · γ`, `shift = fma(−scale, mean, β)`, and each value
    `fma(x, scale, shift)`. The GPU has no float64, so the kernel writes the moments, the CPU stream forms `rstd`
    with `eps` carried as three float32 parts whose float64 sum is the `double`, and a second kernel applies it.
    A probe over torch 2.14's own moments separated the steps: the moments matched, `rstd` in float32 differed
    in 8 to 13 of 32 groups, and only the float64 `rstd` with the fused output matched every value.
  - `torchSinusoid`, `torchLog`, and `torchSigmoid` are torch's float32 `sin` and `cos`, `log`, and `sigmoid`.
    torch's vectorized float32 `sin`, `cos`, `log`, and `pow` on ARM are Sleef's `Sleef_sinf4_u10`,
    `Sleef_cosf4_u10`, `Sleef_logf4_u10`, and `Sleef_powf4_u10` (`vec128_float_neon.h`), and its `sigmoid` is
    `1 / (1 + exp(0 − x))` with Sleef's `expf`. Over Grounding DINO's position embeddings the sine and cosine
    round 5% of results apart from the correctly rounded value. The sine reduces the argument by a multiple of π in three parts carried in double-float, the cosine
    by an odd multiple of π/2, and both evaluate a degree-9 odd polynomial with its last two terms in
    double-float. The logarithm splits the exponent off against 0.75 and sums the `atanh` series of
    `(m − 1) / (m + 1)` in double-float. Each model was checked against torch 2.14 before the kernel: the sine
    and cosine over 38 million arguments below 125 in magnitude, the logarithm over 12 million positive values,
    and the sigmoid's form over 4 million, each with 0 differing. Sleef reduces a sine or cosine argument of 125
    or more by a table of 2/π's bits, which the kernel does not carry; it keeps the three-part reduction there.
    torch computes the elements past a tensor's last whole 8 with the C library's function, which the kernels do
    not follow either.
    The GPU flushes subnormal arithmetic to zero, so the logarithm builds Sleef's 2^64 scaling of a subnormal
    argument from the argument's bits.
  - `torchPower` is Sleef's `powf` on the host: the logarithm in double-float, multiplied by the exponent,
    then the exponential in double-float reduced by both parts of ln 2. transformers raises a sine embedding's
    frequencies as `temperature ** (2 · ⌊k / 2⌋ / features)` in float32, and at Grounding DINO's temperature 20
    the float64 power rounded once sets 6 of the 128 frequencies one unit apart. The model matched torch on
    every frequency table and on 10 million random positive bases and exponents.
  - `NFKReferenceRounding.exponential` takes `torchExp` at the float32 exponentials of a diffusion model's
    timestep frequencies (SD 1.5, 2.1, and SDXL, SD3, FLUX, FLUX.2, SANA, Wan, Wan Animate, LTX-Video, LTX-2,
    Z-Image, Qwen-Image), a state-space layer's `exp(A_log)` (the Mamba-2 layers of Codestral, Nemotron-H, and
    Granite-4.0-H, and the gated-delta layers of Qwen3.5 and Qwen4-Exp), and Wan Animate's masked attention.
    DeepSeek V4's sink attention takes torch's softmax over the scores with the sink appended as the last
    column (`deepSeekSinkWeights`), and its hyper-connections and Gemma 3n's and Gemma 4's audio attention take
    `softmaxProbabilities`. Each torch counterpart is a vectorized float32 `torch.exp` or `softmax` whose
    length is a whole number of 8-wide vectors, where torch computes every element with Sleef.
  - GELU and SiLU at a half precision take `torchGELU` and `torchSiLU` in either mode: torch's vectorized
    `erf` (the Abramowitz–Stegun polynomial with `fma` and Sleef's exponential) and `x / (1 + exp(−x))`. On the
    GPU each matches torch over every float16 and bfloat16 input the GPU keeps normal and runs faster than the
    MLX operations it replaced, which the CPU stream takes: GELU over 2 × 4,096 × 5,120 values in 1.1 ms against
    30.4 ms, SiLU over 2 × 128 × 128 × 640 values in 0.9 ms against 2.3 ms.
  - Softplus at a half precision takes `torchSoftplus` in either mode: `x` above 20, otherwise
    `log1p(exp(x))` with Sleef's `expf` and `log1pf`, formed in float32 and rounded once. The `log1pf` port
    matches torch's `log1p` below 10³⁸. The kernel matches torch over every float16 and bfloat16 input whose
    result is a normal float32 value and runs in 1.4 ms against 2.9 ms for
    MLX's float32 `softplus` over 2 × 4,096 × 5,120 bfloat16 values. A float32 softplus through
    `NFKReferenceRounding.softplus` takes it in either mode too: a Mamba-2 step,
    the gated-delta decay of Qwen3.5 and Qwen4-Exp, DeepSeek V4's router, TimesFM's query scale, and Gemma 3n's
    and Gemma 4's audio query scales. In float32 the kernel runs at the memory floor: ten batched calls over
    2 × 4,096 × 5,120 values take 0.96 ms each on an M1 Max, as MLX's `softplus` and a copy kernel do. A single call in a debug build costs 15 to 45 µs more than
    MLX's `softplus`. That cost is the graph construction and evaluation of an `MLXFast.metalKernel` call and
    its custom gradient, and a copy kernel launched the same way pays it too, so the timing test's float32 row
    reads 1.03x to 1.06x. The `log1pf` port leaves out Sleef's cases that `exp(x) ≥ 0` cannot reach, which
    takes about 7% off a bfloat16 call and leaves every result unchanged over all 2³² float32 inputs.
    In a release build a one-token call over 32 values costs about 4 µs more than MLX's `softplus` (22 to 23 µs
    against 26 to 28 µs with the matrix product before it), 0.1 ms a token over 24 layers.
  - MLX's own float32 `softplus` (`logAddExp(x, 0)`) is inexact on the GPU where `exp(x)` is small. Its
    Goldberg `log1p` divides `metal::log(1 + e)` by `(1 + e) − 1`, and Metal's precise `log` holds only an
    absolute error of 2⁻²¹ on [0.5, 2], so the relative error grows as `e` shrinks: up to 0.386 over TRELLIS's
    Gaussian scales (softplus of about −5.5), where the CPU stream matches torch. TRELLIS's scales take
    `torchSoftplus` in either arithmetic. MLX's `log1p` on the GPU carries the same error.
  - The error by argument, over 4,096 values an octave against float64: the absolute error of MLX's `log1p(e)`
    stays under 1.9e-7 near 1 and under 9e-8 below 2⁻⁷. The relative error is 2e-5 at 2⁻⁸, 0.4% at 2⁻¹⁶, 3.9%
    at 2⁻²⁰, and 38.6% at 2⁻²³ and 2⁻²⁴; from 2⁻²⁵ down `1 + e` is 1 and the result is exact. The kernels
    (`torchSoftplus`, and `torchLog1p` for an argument from 0) stay within 1.2e-7. MLX's gradients of both
    operations do not read the logarithm, so they carry no such error.
  - The float32 sites, audited 2026-12-31. Each port is compared with torch's CPU float32, whose `softplus` and
    `log1p` are Sleef's and accurate at small arguments. The loss records draw their logits from a unit normal,
    so no parity record reaches the small arguments.
    - The step and decay rates (Mamba-2, Qwen3.5, Qwen4-Exp) → `torchSoftplus`. A released `dt_bias` alone puts
      the softplus at 3.1e-5 (Codestral) and 1.1e-5 (Qwen4-Exp) at its smallest, and a rate's relative error
      is the relative error of the memory it sets. Nemotron-H clamps its step at `time_step_min`, 0.001.
    - DeepSeek's router → `torchSoftplus`. The square root magnifies an absolute error near zero: with synthetic
      scores around −10 and −12, MLX's `softplus` changes the top 6 of 256 experts in 3 of 2,048 rows and the
      kernel in none; from −8 up neither changes a row.
    - TimesFM's and Gemma 3n's query scales → `torchSoftplus` through the same function, with no effect to
      expect. TimesFM's smallest is 0.43. Gemma 3n's reach 4.6e-10, where the dimension contributes nothing to a
      score.
    - Stable Fast 3D's and SPAR3D's concentrations and light amplitudes, and Stable Audio's posterior deviation →
      `torchSoftplus`. The recorded values sit where the error is at most 2e-5 (amplitudes from 6.1e-3,
      deviations from 4.4e-3); the kernel equals torch's operation at the same cost.
    - MetricGAN+'s features and Resemble Enhance's log-mel → `torchLog1p`. The masked features return to a
      magnitude through `expm1` and the clip is normalized to its peak, so a quiet clip's relative error
      reaches the output. The recorded clip's features start at 3.0e-4, an error near 2e-4.
    - YOLO's class loss → `torchSoftplus(−|x|)`. It sums 8,400 × 80 confident negatives: MLX's `log1p` reads the
      sum 0.16% high around the initial prior, 0.11% at −13 ± 2, and 0.59% with every logit at the prior, the
      kernel within 4e-8. torch's own `binary_cross_entropy_with_logits` cancels `x` against `log σ(x)` and reads single
      elements up to 100% apart and a sum at −13 ± 2 0.14% low, so a record at such logits is held to float64.
    - The other binary cross-entropies (RT-DETR, SAM 2, SAM 3, Sa2VA, All-in-One, the Qwen3-VL and ModernBERT
      rerankers) keep MLX's `log1p`. Over synthetic logits their values move by at most 4e-6 of the loss, and by
      9e-5 for 32 pairs already at a loss of 1e-4. The gradients are unaffected.
    - Wan Dancer's tempo score and DeepFilterNet's band step call the C library's `log1p` on the CPU.
    Over bfloat16 MLX's `softplus` already rounds every normal result as torch does; over float16 it rounds
    471 of 63,488 inputs apart.
  - torch softmaxes half-precision scores without widening them at Whisper's and Voxtral's attention, the
    T5 encoders' under transformers 5 (4.57 widens them), SigLIP 2's pooling head, Granite Speech's
    mid-encoder CTC skip and Q-Former, Phi-4-MM's speech Conformer, Sa2VA's InternViT, and gpt-oss's sink
    attention and router. Its reduced-type kernel widens the row, sums the exponentials of whole 4-value
    vectors over 4 lanes, joins the lanes, adds the remaining exponentials in order with the C library's
    `expf`, and multiplies by the sum's reciprocal. `halfSoftmax(_:fast:)` takes `torchHalfSoftmax` in
    `.reference` and the site's own softmax otherwise; `attention(…halfSoftmax:)` marks the T5 and InternViT
    calls. Sleef's `expf` stands in for the remaining exponentials and leaves 0 to 3 outputs in a million
    apart; MLX's float32 softmax rounded once leaves 1 in 1,000 to 7,000. Apple's `expf` is faithfully
    rounded and leaves 0.6% of float32 results one unit from the correctly rounded value, so no kernel
    reproduces it. The kernel takes 4.55 times MLX's softmax over 8 × 4,096 rows of
    4,096 bfloat16 values.
  - DeepSeek V4's compressor pools each window by `(values · softmax(scores, dim)).sum(dim)` along a
    non-trailing axis, which torch vectorizes over the trailing axis: per column the exponentials summed in
    order, a true division, each product, and torch's cascade sum (blocks of up to 16 rows summed in order,
    the block sums joined in order). `torchWindowPool` computes it in one kernel in either mode, in
    1.0 ms against 2.0 ms for the MLX operations over 1,024 windows of 8 at
    width 1,024.
  - A Mamba-2 layer's prefill in `.reference` takes `torchMamba2ChunkScan`, transformers' `mamba2_chunk_scan` in
    chunks of the release's `chunk_size` (Codestral and Granite-4.0-H 256, Nemotron-H 128). Its cumulative and
    segment sums run in float64 on the CPU stream, where torch's `cumsum` accumulates, and its exponentials are
    Sleef's. Five kernels form its products and sums in torch's orders. A sum along the last axis reads
    4-lane vectors in groups of 4 under torch's cascade. A sum along another axis takes the cascade for whole
    groups of 16 columns and `row_sum` for the rest. The result equals torch's float32 scan bit for bit from 8
    state values a head; at 4 a few sums take another order.
  - A gated delta layer's prefill in `.reference` (Qwen3.5 under transformers 5.17's normalization, Qwen4-Exp)
    takes `torchChunkGatedDeltaRule`, transformers 5.17's `torch_chunk_gated_delta_rule` with its in-kernel
    normalization. torch's CPU float32 `matmul` and `linalg.solve_triangular` call Accelerate's `sgemm` and
    `strsm`. The rule's products run on MLX's CPU stream, which calls the same `sgemm`, and its solves call
    `cblas_strsm` through its C symbol, since the Swift declaration is deprecated in favor of an interface a C
    macro selects. torch's float32 `rsqrt` is `1 / round(sqrt(x))`. The result equals torch's bit for bit.
  - Each scan's gradient is its sequential recurrence's, and the fast arithmetic keeps the recurrences. A
    whole model's float32 states move at the 1e-13 level, where the layers' other matrix products run on the
    GPU. At bf16 the isolated Mamba and linear-attention seams move closer to the reference.
  - Granite-4.0-H-1B's bf16 logits move with one-unit changes to the embeddings more than the bar of twice the
    floor allows. The final RMSNorm scales token 0's channels 441, 830, and 1186 by 70, 251, and 24.75, so a
    small change layer 39 makes in them moves the logits at the floor's own scale. The reference moves the same
    way: one of its 20 twins sits past twice its floor. Under 20 seeded jitters of 16 token-embedding values
    (`IK_GRANITE_EMBED_JITTER=1…20`), the reference's bf16 sits a median 2.203e-05 and at most 4.696e-05 from
    float32. The port with the chunked scan sits a median 2.517e-05 (rank z +0.37 against the reference),
    and with the sequential scan a median 3.185e-05 (z +2.10). The test runs the 20 jitters and holds z ≤ 2.
  - Wan Animate's generation attention in `.reference` follows the reference's eager flex attention: float32
    scores, torch's float32 softmax over each query's row of the packed buffer (the generation span padded to
    a multiple of 128, then one slot of `videoArea` positions a frame), summed over 4 lanes by buffer
    position (`torchPackedSoftmax`), and the probabilities rounded to the operands' type before the product
    with the values. The fast mode adds the row's zero keys to the denominator as a count.
  - The GPU flushes a subnormal float32 result to zero, where torch and bfloat16 keep it: a bfloat16 softmax
    whose scores spread past about 87, and a softplus below −87.
  - Overall, a whole half-precision forward in `.reference` takes 0.97 to 1.30 times the time of the fast mode
    in a diffusion denoiser (SDXL's UNet, at 1.30, under the standing limits) and up to 2.27 times in an
    encoder (`NFKMLXHalfPrecisionArithmeticTimingTests`, `IK_ARITHMETIC_TIMING=1`; the table is in
    `Docs/examples.md`).
  Measured, and kept out of the switch:
  - Sigmoid and swish, over every float16 and bf16 input: Sleef's exponential and MLX's leave the same
    count of rounded outputs apart from torch's.
  - Sleef's `expf` from MLX operations on the GPU: 20 to 25 times MLX's `exp`, and a whole denoiser forward
    2.3 to 4.7 times slower. `compile` of it is 3.2 times faster and 98% of its results are wrong.
  - A float32 flow sampler's timestep modulation (the sinusoid, the timestep embedder, and each block's adaptive
    shift, scale, and gate) is one vector applied to every token, so its rounding moves the whole latent the same
    way each step, and a flow's last steps amplify that direction. TRELLIS's text releases sampled their structure
    at 3.5 and 4.7 times the reference's float32 floor with every forward at its floor; the modulation formed in
    float64 on the CPU stream and rounded once brings them to 1.00 and 1.43 (`NFKTrellisTimestepEmbedder`'s
    `wideModulation(at:linears:)`, its weights evaluated on the default stream first so no GPU command buffer
    waits on the CPU). Matching torch's float32 bits for the sinusoid alone moved the results non-monotonically.
  A half-precision flash attention without a `queryBlock` attends `automaticQueryBlock` rows at a time when
  its float32 scores would pass 1 GiB, each row computed as before: Wan at 480×832 and 33 frames held 9.5 GB
  of scores, and at 81 frames would hold 51 GB.
- `NFKMLXModelDescription` (internal) is what a backend's `modelInfo` reads: it walks
  `parameters().flattened()` and matches each key's owner against `namedModules()` paths, which use
  the same dotted form. A `Quantized` owner's `weight` counts `size × 32 / bits` parameters and its
  `scales`/`biases` count bytes only; a `Linear`'s own `bias` counts as a parameter. Precision is the
  floating type holding the most bytes. `NFKMLXModelInfoCache` computes it once per backend, since a
  status poll would otherwise walk a large net each second. `NFKMLXGemmaBackend`,
  `NFKMLXGraniteBackend`, `NFKMLXMambaBackend`, `NFKMLXNemotronBackend`, and `NFKMLXDecoderBackend`
  run a logits closure, so their init also takes the `modules` the closure runs and the release
  directory; `info(of:releaseDirectoryURL:)` adds the `model_type` and `max_position_embeddings` its
  `config.json` states, at the top level or under `text_config`. A factory that builds one of them
  passes its net, or the walk reports nothing. A paged mixture's experts sit in its
  `NFKMLXExpertStore`, outside `parameters()`, so each paged layer adopts `NFKMLXPagedParameters`
  and states what it stands for from its geometry, which every storage format shares: the paged
  switch linear experts × out × in (and its quantization), Gemma's and Qwen4-Exp's paged experts the
  element count of the stacked tensors they replaced (passed in at the swap), and DeepSeek's paged
  mixture routed experts × 3 × hidden × intermediate (its experts carry no biases), and a DeepSeek
  n-gram table held stored rows × columns. The walker adds these to the parameter count, and to the
  bytes only `pagedHeldBytes`: what a held load keeps in memory (`NFKMLXExpertStore.heldBytes(group:)`,
  the stored table's bytes), nothing for a mapped one. The paging tests hold a paged net's count to
  the resident net's, and DeepSeek's held load's bytes to its parameters plus the stored bytes. Reading the stored tensors instead would
  take one rule per format (stacked matrices, packed quantized words with scales, MXFP4 blocks,
  DeepSeek's FP8/FP4 store). `storageBytes(at:)` measures a release directory, every file under it,
  or a single file (a GGUF), a symbolic link counted at its target (a Python Hugging Face cache links
  snapshot files to blobs). `NFKMLXLanguageBackend` takes `releaseURL` from its directory and GGUF
  factories, `NFKMLXDeepSeekBackend` `releaseDirectoryURL` from its directory factory.
- HF vs MLX: `NFKHFHub` is a download/cache layer, not a runtime. Every model here downloads through
  it, the bundled Stable Diffusion releases included (`NFKMLXBackend.cacheDirectoryURL` chooses where).
  A gated repository needs a credential: `NFKHFHub.accessToken` sends it as a bearer token and falls
  back to the `HF_TOKEN` environment variable, which is where the tooling around the hub keeps one.
  The companion creates a hub per download, so the cache size limit and backup exclusion reach it
  only through the class defaults (`NFKHFHub.defaultCacheSizeLimit`,
  `defaultExcludesCacheFromBackup`); see `core-runtime-notes.md`, "Hugging Face hub cache policy".
- Weights are downloaded at runtime, not bundled at build time (size / redistribution-licensing /
  update reasons). `NFKHFHub.downloadRepo:` resolves `<endpoint>/<repo>/resolve/<revision>/<path>`,
  fetches with `NSURLSession`, and caches at `<cacheDirectoryURL>/<repo>/<revision>/<path>`. The download
  **blocks** (a semaphore wait), so the caller runs it off the main/render thread — or uses the async
  `downloadRepo:…completionHandler:` (Swift `try await`). `cacheDirectoryURL` is host-supplied
  (security-scoped for sandboxed apps); `+defaultCacheDirectoryURL` gives a ready `Application
  Support/InferKit/models` location, and the `NFKMLXDownload`/`NFKMLXHub` factories substitute it when a
  caller passes `nil`. The core hub stays strict (explicit `nil` cache → fails, asserted by a test).

## Audio inputs: one reader

- `NFKMLXAudioInput` (`NFKMLXAudioInput.swift`) reads the audio every batch backend takes under
  `NFKInputAudio` and `NFKInputAudios`. No backend carries its own reader, and a new audio backend calls
  the shared one: `mono(from:)` for a mono model, `clip(from:)` where the channels are kept,
  `optionalClip(from:)` where audio is optional, `clips(from:)` for the first key followed by the array.
- Forms:
  - `NFKAudioAsset` → the file at its URL. The file states the rate and channel count. An asset that holds
    its samples (`pcmData`, 32-bit float, interleaved) gives them at its own rate and channel count, with
    no file written.
  - `Data` → an encoded file in any format `NFKMLXWaveFile.readChannels` decodes. `Data` is never bare
    samples, which have no rate or channel count to read.
  - `AVAudioPCMBuffer` → its samples: float32, float64, int16, or int32, interleaved or planar. Another
    linear PCM layout converts through `AVAudioConverter`.
- A file reads exactly as `NFKMLXWaveFile.readChannels` reads it, and `NFKMLXAudioClip.mono` is the mean
  `NFKMLXWaveFile.read` takes, so no model's output for a file changed when the backends moved to the reader.
- A 16-bit integer buffer divides by 32767, the 16-bit WAV reader's divisor, so a buffer of a file's
  integers reads as the file reads. Core Audio divides by 32768. A float32 buffer that `AVAudioFile`
  decoded from a 16-bit WAV therefore differs from the same file read here by the factor 32767/32768.
- Failures are `NSError`s in `NFKInferenceErrorDomain`:
  - no value under the key → `kNFKError_InferenceMissingInput`;
  - a value of another type → `kNFKError_InferenceUnsupported`, naming the type;
  - an asset with no file URL, a file that cannot be opened (`NSURLErrorKey`, `NSUnderlyingErrorKey`), data
    that does not decode, or a clip with no samples → `kNFKError_InferenceUnreadableInput`.
- `NFKMLXGenerationBackend.audio(_:missing:)` wraps the reader for the audio-driven video generators and
  keeps each generator's own sentence for a request without audio, under the missing-input code.
- `NFKMLXAudioInputTests` holds every form to the file of the same samples and every failure to its code,
  without MLX. `NFKMLXDACTests.testABufferOfAFilesSamplesReconstructsAsTheFileDoes` holds a backend's
  output for a buffer to its output for the file.
- Outside the reader:
  - `NFKMLXLiveAudio` reads a live stream's unit. It takes a unit with no frames and divides int16 by 32768.
    It reads an asset through `fileData()`, so an asset that holds its samples reads as their float WAV.
  - Chatterbox and Qwen3-TTS read `NFKInputVoiceReference` as file data, which keys their cloned-voice cache.
    An asset that holds its samples gives its `fileData()` there.

## Cancelling a generation run, and the numbers it refuses

`NFKMLXRunScope.swift` holds both rules for every backend built on `NFKMLXGenerationBackend`.

- The backend runs each request inside `NFKMLXRunScope.running(job)`, a task-local value. A denoising loop calls
  `NFKMLXRunScope.finished(_:of:)` after it evaluates a step (`continues(after:of:)` in a loop that does not
  throw), which reports the step and ends a cancelled run. A loop with its own progress closure calls
  `NFKMLXRunScope.verify()`. `NFKMLXStagedModel.use` checks before it loads a stage and after the body returns.
- A step under way is one evaluation and runs to its end, so a cancelled run holds the backend for at most one
  step, one stage load, or one decode.
- The 3D backends (TripoSG, MIDI-3D, TRELLIS, Hi3DGen, Stable Fast 3D, TripoSR) submit through
  `NFKMLXRunScope.submit(_:)`. TripoSG, MIDI-3D, TRELLIS, and Hi3DGen stop at a denoising step or a stage, and
  TripoSG and MIDI-3D also at each chunk of field points their extraction reads. TripoSR stops between its passes.
  Stable Fast 3D runs one reconstruction with no step to stop at, so a cancelled run ends with it.
- A clip sampled in several windows wraps each in `NFKMLXRunScope.part(_:of:)`, so its progress rises once.
- A new denoising loop makes the call. A loop without it runs a cancelled request to its last step while the next
  request waits.
- `NFKMLXRunLimits` refuses a number that is not finite or lies outside its key's range before the run starts, with
  `kNFKError_InferenceUnsupported`. A step count below 1 and a frame rate of 0 trap in the schedules and the clip
  timing, and a Swift trap ends the process. A new numeric parameter with a hard range is added to its table.
- A generator verifies its own `steps` and frame rate too, since a caller sets them outside a request.
- `NFKMLXFlowMatchScheduler`, `NFKMLXUniPCScheduler`, `NFKMLXDPMSolverScheduler`, and `NFKMLXFlux3Pipeline.schedule`
  throw for a step count outside 1 to 1000 and for a schedule that is empty or not finite, and
  `NFKMLXLTX2Pipeline.grid` throws for a clip it cannot time. A pipeline that builds a schedule throws with them.
  They throw because a clamp would run a schedule the caller did not ask for.
- The flow-match terminal stretch is skipped for a ramp that ends at 1, which a one-step ramp does. The reference's
  arithmetic there is 0 / 0, so this is the one schedule that departs from it.
- `NFKInferenceServer` refuses the same step, frame, side, and frame-rate values for every backend it hosts, with
  status 400.

## Objective-C reachability gaps

`CLAUDE.md` requires every model to run from Objective-C as an `NFKInferenceBackend`. The 2026-10-13 inventory
found 35 gaps; all 35 are closed. A model object wraps itself through `-inferenceBackend`, and its class carries
`backendWith…` factories beside its object factories. The shared closure backend is `NFKMLXGenerationBackend`
(`NFKMLXGenerationBackend.swift`): one request at a time, so a request's settings apply to that request only.
`MLXObjCExample.testEveryModelReachesObjectiveCAsABackend` asserts every factory selector and registered name.

New request and result keys from the closure:

- `NFKMLXRerankKey`: results under `NFKOutputStructured` (`scores`, `rankedIndices`, which are the core's
  `NFKRerankScores` and `NFKRerankRankedIndices`) and the reranker `instruction` parameter.
- `NFKMLXForecastKey`: the input `series` (`NSArray<NSNumber>`), the `horizon` parameter, and the forecast fields
  (`median`, `mean`, `quantiles`, `quantileLevels`). `NFKMLXTimesFMParameterKey` carries TimesFM's options.
- `NFKMLXControlNetParameterKey` (`conditioningScale`, `controlMode`), `NFKMLXSAM3ParameterKey`,
  `NFKMLXSAM2ParameterKey.box`, `NFKMLXChatterboxParameterKey.exaggeration`, `NFKMLXQwen3TTSParameterKey`, `NFKMLXFlux2ParameterKey`,
  `NFKMLXTextToImageInputKey.imageEmbedding`, `NFKMLXDetectionParameterKey` (`confidenceThreshold`,
  `overlapThreshold`), `NFKMLXVoiceActivityParameterKey` (`speechThreshold`, and Silero VAD's `exitThreshold`,
  `minimumSpeechSeconds`, `minimumSilenceSeconds`, `speechPadSeconds`), `NFKMLXDemucsParameterKey.shifts`,
  `NFKMLXVoiceRestoreParameterKey.normalizesPeak`.
- `NFKMLXPhonemizing`: the Objective-C phonemizer protocol. `NFKMLXNeuralG2P` adopts it; a caller's own object
  can supply phonemes to the FastSpeech2 voice and the hand-chained TTS.

**Open: none.** Wan 2.2 Animate and LTX-2, the last two, run through `NFKMLXWanAnimateBackend` and
`NFKMLXLTX2Backend`.

**Limits of closed bridges.**

- SAM 3.1: `facebook/sam3.1` ships `sam3.1_multiplex.pt` only, whose names the loader does not read; a 3.1
  checkpoint in the transformers layout loads through the directory factory. The catalog lists the `.pt`
  with `requiresConversion` and a source `note`: the file is the `facebook/sam3` codebase's layout with the
  Object Multiplex tracker, and its key names are behind the gate (the model card states the codebase
  layout and no transformers integration), so a reader change is not a small remap. Preprocessing omits the reference's
  antialiasing when shrinking.
- SANA: no resolution binning and no `clean_caption`. The pipeline loads its Gemma 2 encoder through its own
  loader, because `NFKMLXGemma2Net.load(directoryURL:)` keeps only `model.`-prefixed keys and SANA's are unprefixed.
- Z-Image: the backend is text-to-image; `NFKMLXZImageGenerator` does not expose the pipeline's image-to-image path.
- SAM 2 video: the prompt applies to the first frame. The mask clip comes back under `NFKOutputVideo` with
  per-frame scores under `NFKOutputStructured`, since `NFKOutputMask` holds one image.
- The variant check covered download peers only; each variant factory's internal use of the variant is
  unverified.
- Five download peers are covered by no test (they need a full-size checkpoint or the network): Cosmos,
  SigLIP 2, Depth Anything 3, CodeFormer photo, SD and IP-Adapter.

## Residency: staging, paging, and streaming

`NFKMLXResidency` (`NFKMLXResidency.swift`) is how a model holds its weights against the working set,
and one plan, `NFKMLXResidencyBudget.plan(_:residency:budget:)`, chooses between three mechanisms from
each stage's `NFKMLXStageFootprint` (its bytes, how many of them are routed experts, and its repeated
layers' bytes).

- Staging changes WHEN whole stages are loaded. A model built from stages that run strictly in turn
  loads each for its turn and releases it after. FLUX.1 (CLIP-L and T5-XXL, then transformer and
  autoencoder), the FLUX.1 ControlNet (the same encoders, then transformer, ControlNet, and
  autoencoder), FLUX.2 (text encoder, then transformer), Stable Diffusion 3 (two CLIP encoders and
  T5-XXL, then transformer and autoencoder), the SD3 ControlNet (the same encoders, then transformer,
  ControlNet, and autoencoder), SANA (Gemma 2, then transformer and DC-AE), Z-Image (Qwen3, then
  transformer and autoencoder), Qwen-Image 2.1 (Qwen3-VL 8B, then transformer and autoencoder),
  LTX-Video (T5-XXL, then transformer and autoencoder), LTX-2 (the Gemma text encoder, then the text
  connectors, then transformer, both autoencoders, and the vocoder), Wan (umT5-XXL, then transformer and
  autoencoder) and MiniMax Music 3 (language model and depth decoder, then condition encoder and DiT,
  then vocoder) stage. Each builds an `NFKMLXStagedModel` of `NFKMLXStage`s (`NFKMLXSD3Generator.swift`,
  `NFKMLXSD3ControlNetGenerator.swift`, `NFKMLXSANAGenerator.swift`, `NFKMLXZImageGenerator.swift`,
  `NFKMLXFluxControlNetGenerator.swift`). The stage bytes come from shard headers at the load
  precision (`NFKMLXStageWeights`), not file sizes.
- Paging changes WHERE part of one stage lives. A mixture's routed experts stay in the release and are
  materialized as the router reaches them (`NFKMLXExpertStore.swift`, `NFKMLXExpertPaging.swift`).
  The language family (Qwen2-MoE, Qwen3-MoE, Mixtral, gpt-oss bf16 and MXFP4, a quantized save), the
  Gemma 4 26B-A4B mixture, the Qwen3-VL 30B-A3B decoder (fused `gate_up_proj` split per expert),
  Qwen4-Exp, Granite 4.0-H's mixtures and DeepSeek page.
- Streaming changes WHEN one stage's layers are loaded. A dense stage too large to hold whole holds
  the repeated layers that fit and reads each of the others from the release in its turn, on every pass
  (`NFKMLXLayerStreaming.swift`). Gemma 3, TranslateGemma, MADLAD-400's T5 encoder-decoder, the
  dense `NFKMLXLanguageNet` (Qwen3, Mistral Small, and the Qwen3-VL and Pixtral decoders), the dense
  Gemma 4 decoders (the E-series, the 31B, and the 12B unified), Nemotron Nano 2, the SD3
  transformer's blocks, the FLUX.1 transformer's double and single blocks under one index, the
  encoder-only T5's blocks past block 0 (FLUX.1's T5-XXL), and the Z-Image transformer's 30 main layers
  stream. Z-Image holds its four refiner blocks.

The cases: `.resident` holds everything and throws where it is known not to fit; `.staged` stages and
never pages; `.paged` stages and pages; `.streamed` stages and streams each stage with layers that is
known not to fit whole (`!admits`), and on a machine that reports no budget streams every such stage
holding none of its layers; `.automatic` holds everything where the total fits (`holds`), pages where
the largest stage is known not to fit whole and has experts (`!admits`), streams where a stage with
layers is known not to fit whole, and stages otherwise. Staging is tried first: it costs a load per run,
paging a read per step, streaming a read of every unheld layer per pass. A model without
experts reads `.paged` as `.staged`; a single-stage backend (a language model) has nothing to stage and
loads resident under `.staged`.

Staging:

- Each stage is an `NFKMLXStage`, loaded on use; `NFKMLXStagedModel` serializes runs on one lock,
  releases a stage after its use where the model is staged, and clears MLX's buffer cache before the
  next loads.
- A stage's result is EVALUATED before the stage is released. An unevaluated result is a graph over
  the stage's weights and keeps them alive, so releasing the stage frees nothing. The `with` forms
  evaluate arrays for the caller; `use` leaves it to a caller whose result is not an array.
- A model that can be built before its weights exist plans at each run (Music 3); one that reads its
  release at construction plans once (FLUX.1, FLUX.2).

The budget:

- `NFKMLXResidencyBudget` plans against 0.85 of Metal's recommended working set with the core's reserve,
  never live free memory, which a resident model's own weights would count against. The reserve is 4 GiB
  (`maximumReserve`) from a budget of 8 GiB and half the budget below it (`reserve(forBudget:)`, since
  2026-10-17); `holds` and `admits` read it per budget. A test that builds a budget from a footprint
  uses `leastBudget(holding:)`, the least budget that holds those bytes beside its own reserve, which
  equals `maximumReserve` plus the bytes from 4 GiB of bytes up; the layer-streaming tests' tiny
  releases need the scaled form, since 4 GiB plus a few kilobytes is a budget below 8 GiB.
- The planner is the core's (`NFKModelResidencyPlan`, `NFKModelMemoryBudget`, 2026-10-15).
  `NFKMLXResidencyBudget` keeps its Swift API and calls through: `NFKMLXStageFootprint.core` converts a
  footprint, `NFKMLXResidencyPlan` reads the core plan it holds, and a refusal arrives as
  `NFKMLXError.unsupportedConfiguration` with the core's sentence. `NFKMLXPlannerDifferentialTests`
  keeps the Swift planner's last body, with the reserve scaled as the core's is, as its reference and
  compares it with the core planner and the call-through over 18 footprint sets × 5 residencies × 34
  budgets: equal plans, held layers, and stage checks, and identical refusal sentences.
- `NFKMLXResidencyBudget.loadOverhead` is a `@TaskLocal` that `plan` passes to the core as
  `planForStages:residency:budget:overhead:error:`. The registry's build closure sets it from
  `NFKMLXLoadOptions.loadOverheadBytes`, which the catalog build fills from the request's estimate and
  `NFKMLXHub.backend(for:variant:…)` from the variant's facts, so the first build and every build after an
  unload plan with the overhead the estimate counts. A planner that
  runs on a request instead of at build (Music 3) takes the value at build and runs its plan inside
  `holdingLoadOverhead(_:_:)`; a detached task does not inherit a task-local value.
- A machine that reports no budget gets two answers. It is not held resident, and no larger precision
  is chosen for it (`holds`), because staging always runs and holding everything may not: Music 3's
  "an unreadable budget stages rather than gambling". A single stage is not refused there (`admits`),
  as `NFKMLXReleaseWeights.verifyFits` does not refuse a load it cannot judge. It is never paged.
- A paged load's cache gets half of what the largest stage leaves once its unpaged weights and the
  reserve are counted, capped at that stage's experts; the other half is left to the page cache that
  holds recently read release bytes. The split is unmeasured policy.

Paging:

- The store is an `@objc` class: Objective-C reaches it through `NFKMLXLanguageBackend.expertStore`
  and `NFKMLXGemmaBackend.expertStore` for the budget, the counters and `clearCache`. Filing sources
  takes `MLXArray`s and stays internal.
- The store is family-agnostic. Experts are filed by group (the module path of the expert-holding
  layer, or `layers.N` for DeepSeek) and index, each with named parts (`weight`, `scales`, `biases`, or
  DeepSeek's `w1`/`w2`/`w3`). A source is an `NFKMLXExpertSource`: a held array, a byte range of an
  `NFKMLXMappedFile`, or DeepSeek's stored fp8/fp4 matrix with its decode. The cache is LRU by bytes.
- The loader half, `NFKMLXExpertInventory`, weighs a release from its shard headers alone and
  classifies each tensor into `NFKMLXExpertSlice`s. A family supplies the classifier and an install step
  that swaps its expert layers for paged ones; `NFKMLXExpertInventory.load` runs the rest. A stacked
  `[experts, …]` tensor pages one contiguous byte range per expert.
- Two seams take a paged layer. The stacked `gatherMM` families put an `NFKLMPagedSwitchLinear` (no
  parameters) where an `NFKLMSwitchLinear` was, both `NFKLMExpertLinear`; Gemma 4 and Qwen4-Exp build
  their experts module in its paged form. The paged call stacks the routed experts into a bank,
  renumbers the indices into it, runs the same gathered multiply, and evaluates the result, so a lazy
  forward pass never holds every layer's bank at once.
- A paged model computes the resident model's logits EXACTLY (`NFKMLXExpertPagingTests`, every
  layout at a tiny geometry, and the released gpt-oss-20b under `IK_VAL_GPT_OSS`: max abs difference
  0.0, greedy continuation identical, 407 s for both loads under the LMC lock). Two traps found making that true: gpt-oss's `[experts, in, out]` stack multiplies as stored
  (the resident path transposes twice), and a paged bank rebuilt `[out, in]` selects another kernel and
  accumulates in another order, so such a slice is marked `inputMajor`. And MLX refuses to set a
  `@ParameterInfo` to nil after init ("please call update() on the array"), so a paged module is built
  paged and swapped in through `update(modules:)`.
- A request's missed experts are acquired as one batch: each part's mapped range gets a page-aligned
  `madvise(MADV_WILLNEED)` first, is copied once (`NFKMLXMappedFile.array(at:count:shape:dtype:)`,
  `bytesNoCopy` into `MLXArray`), and the batch is evaluated in a single `eval`. Measured by
  `testPagedGatherThroughput` (`IK_BENCH_EXPERT_PAGING=1`, 64 bf16 experts, two back-to-back repeats
  each, 2026-09-24): uncached 424–429 ms/call (0.95 GB/s) before, 19.6–20.2 ms/call (≈20 GB/s) after;
  cached 8.6–9.3 ms/call both ways. The per-expert materialize-then-eval loop was the cost.
- A half-precision release loaded at `.float32` caches its experts as stored and widens each stacked
  bank (`NFKMLXExpertSource.computeType`). The conversion is exact, so the bank equals a stack of
  widened experts, and the cache holds twice the experts it would hold widened. Widened, Hy-MT2
  30B-A3B's 5.9 GB cache held about 940 expert projections, fewer than the 1,128 one decode pass reaches
  across its 47 mixture layers, so the least-recently-used order evicted each before its next use and the
  float32 run scored no cache hits (2026-11-22).
- Every request frees the bank it stacked and the experts the cache evicts. Their sizes follow the
  routing, so MLX's allocator keeps buffers it cannot reuse, and under MLX's default limits they
  accumulate up to the allocator's trim point (`mlx-runtime-gotchas.md`, "Under MLX's default limits").
  An idle cached buffer counts toward the footprint and is what macOS moves to swap. A request that finds
  more than `runtimeCacheByteBound` (1 GiB by default) cached clears MLX's buffer cache before it
  materializes, and `runtimeCacheClearCount` counts the clears; both are `@objc`. Measured on Hy-MT2
  30B-A3B at float32 (2026-11-22): unbounded, MLX's cache grew from 3.0 to 11.1 GB over the first two
  passes while swap grew 11.7 GB; bounded, it stays at or below 1.2 GB over 268 clears, the footprint
  peaks at 14.9 GB, and every parity figure is unchanged.
- A paged layer holds no parameters, so the load's coverage check cannot see a missing expert;
  `NFKMLXExpertInventory.verifyComplete` is that check.
- A paged load is inference-only: the paged layers evaluate inside the forward pass and hold nothing
  trainable.
- The key-value cache is not paged. Paged attention would be a separate feature over
  `NFKMLXKeyValueCache`.
- DeepSeek plans through the shared planner as one stage whose pageable bytes are what
  `NFKMLXDeepSeekPaging.fullyMapped` leaves in the release (routed experts and n-gram tables):
  `NFKMLXDeepSeek.paging(for:residency:budget:includesDraftStack:)` turns the plan into a preset.
  `.resident`/`.staged` → `none`; `.paged` → `fullyMapped`; `.automatic` → `none` where the decoded
  weights fit, `mapped` (experts held stored in memory, decoded without a read) where that fits beside
  the plan's cache, `fullyMapped` otherwise. `backend(directoryURL:)` and
  `deepSeekBackendWithDirectoryURL:error:` are `.automatic`; the explicit `paging:` presets and
  `deepSeekPagedBackendWithDirectoryURL:…` stay for a caller choosing groups itself, and an
  `NFKMLXDeepSeekLoadOptions.paging` preset overrides its `residency`.

Streaming:

- A stage declares its repeated layers' bytes (`NFKMLXStageFootprint.layerBytes`, counted inside
  `bytes`). Streamed, it needs everything outside the layers plus the two largest layers, the one
  computing and the one being read (`streamedMinimumBytes`); a stage short of that beside the reserve is
  refused. The plan gives each streamed stage what the budget leaves past that minimum
  (`streamedStages`), and the stage holds its first layers, in order, while they fit (`heldLayers`).
  `verifyEachStageLoads` skips a streamed stage.
- `NFKMLXLayerStream` opens the release's shards with `F_NOCACHE` and reads each tensor of a layer in
  one `pread` into page-aligned memory of its own (`posix_memalign`), which `MLXArray(rawPointer:…)`
  wraps. MLX's Metal allocator wraps a page-aligned pointer with `newBuffer(bytesNoCopy:)` and copies
  once, calling the finalizer at once, where Metal refuses it. A serial `.userInitiated` queue reads the
  next streamed layer while the current one computes, cyclically, so the next pass's first layer is read
  at the end of a pass and held until it starts.
- A streamed layer's module is built, the parameters the release holds replaced with zero-length
  placeholders before anything evaluates the random initialization (`vacate`), filled through
  `NFKMLXWeights.apply` for its turn (`install`, non-strict), and emptied again once its output and the
  cache arrays it wrote are evaluated (`release`). An unevaluated output is a graph over the layer's
  weights and would keep them alive. The held-weight apply includes the placeholders, so its strict
  coverage check still sees every layer, and a tensor the release lacks is refused there. A parameter
  the release does not hold (a LoRA adapter's `lora_a`/`lora_b`) is never emptied: the loader passes it
  to the held apply as the net already has it (`retaining:` on the hybrid loader).
- A held adapter's detours beside an `NFKMLXAdaptedLinear` or `NFKMLXAdaptedConv2d` are no parameters, so
  a stream never reads or empties them. Each write to a streamed block (`install`, `release`, `vacate`) ends
  with `NFKMLXAdapterLayers.followWeights(in:)`, which hands each adapted layer's base layer
  (`detourList.base`, kept for its own rounding) the arrays the stream wrote. A detour beside an empty
  placeholder takes its shape and type from `NFKMLXLayerStream.installed(parameterAt:)`. FLUX.1, Z-Image,
  and SD3 hold adapters this way and count the detours beside the streamed stage; the decoder families
  refuse adapters while layers stream.
- A read failure skips the layer and is sticky (`readFailure`). `NFKMLXGemma3Net.verifyStream()` throws
  it; `NFKMLXGemma3Model.generate` checks after every pass and empties the prompt cache it was writing.
  The non-throwing forward APIs (`hiddenStates`, `logits`) cannot report it themselves.
- Gemma 3 plans one stage (decoder, and the vision tower and projector where they load) from its shard
  headers at the load precision (`NFKMLXGemma3.decoderFootprint`). `.automatic` holds the release whole
  where `verifyFits` passes, so every load that worked before loads the same way, and plans only where
  it fails. `.resident`, `.staged`, and `.paged` keep `verifyFits`'s refusal. A streamed decoder does
  not fine-tune (`requireHeldLayers`).
- MADLAD-400 (`NFKMLXT5Seq2SeqNet`) streams both T5 stacks through two streams, one a stack, each
  cyclic over its own blocks. The plan is one stage (`NFKMLXMADLAD.footprint`) whose `layerBytes` list
  the decoder's blocks from 1 and then the encoder's, so the decoder, which runs on every token, is held
  before the encoder, which runs once per source. Block 0 of each stack stays fixed: it carries the
  relative-position table every block's bias is computed from before the loop. The fixed bytes also
  count one more block, because each stream keeps its next pass's first block read while the other
  stack runs. `.automatic` holds the network whole where its bytes at the load precision fit Metal's
  working set (`NFKMLXMADLAD.verifyFits`; the release-wide `verifyFits` doubles every stored byte at
  `.float32` and would refuse the 3B). A `half` load streams through `converting: .bfloat16`, the
  conversion its held blocks take. A failed read stops every block of every later pass
  (`streamFailed`): a skipped decoder block leaves no cache entry, and the next pass would attend over
  keys of the wrong length. `NFKMLXTranslationBackend.streamedLayerCount` and `streamedBytesPerPass`
  report any translator's streams through `NFKMLXTranslator.layerStreams`. Measured on the 7B at float32
  on this M1 Max: 38 of 48 decoder blocks and encoder block 0 held, the rest streamed; the parity test
  read 63.4 GB of encoder blocks at 1.76 GB/s and 181.5 GB of decoder blocks at 2.32 GB/s in 332 s, and
  its footprint peaked at 18.0 GB, above the planner's budget of 0.85 of Metal's recommended working
  set. On the 3B with half its decoder streamed, the decoder read 45.6 GB at 1.92 GB/s.
- The dense `NFKMLXLanguageNet` streams through the same helpers Gemma 3 plans with:
  `NFKMLXLayerStream.footprint` weighs one stage from the shard headers, `plannedLayers` is the
  `.automatic`-holds-what-`verifyFits`-passes rule, and `vacating` builds the stream and the
  placeholders. A module key `model.layers.N.…` names the layer (`NFKMLXLanguage.streamedLayer(ofModuleKey:)`);
  each loader passes its release-to-module key map, so `NFKMLXLanguage.loadWeights(…residency:budget:reserving:)`
  (keys as stored), `NFKMLXQwen3VL.loadDecoderWeights` (`model.language_model.` → `model.`, converting
  through the stream's `converting:` where a caller names a type), and `NFKMLXPixtral.decoder(directoryURL:precision:residency:)`
  (`language_model.` dropped) share `loadStreamedWeights`. A mixture of experts never streams, so a
  `.streamed` request on one is paged or held as before. A single-file quantized checkpoint is refused,
  and an mlx_lm quantized release (`statesMLXQuantization`) loads resident: their layers are rebuilt to
  the packing before a load, and a stream installs into the layers as built.
  A streamed net does not fine-tune or quantize at load (`requireHeldLayers(for:)`).
- A quantization at load holds every layer and never streams; an explicit `.streamed` with a
  quantization is refused before a weight is read. A dense sharded decoder packs as it reads
  (`NFKMLXReadQuantization`, the `quantization:` argument on `NFKMLXLanguage.loadedRelease` and
  `NFKMLXQwen3VL.loadDecoderWeights`, from `NFKMLXLoadOptions.readQuantization`):
  - `prepare` gives the net its `QuantizedLinear` structure before the read; the initial values stay
    unevaluated, so the replacement holds nothing.
  - `NFKMLXReleaseWeights.materializedArrays(…expand:)` packs each eligible weight with MLX's
    `quantized` at the type the group converted it to, so the arrays equal those of a load then
    `applyWeightQuantization`, element for element.
  - The fit check counts the packed bytes, and the load holds the packed layers and one 256 MB group:
    a 1 GB bfloat16 release peaks below four fifths of its bytes, where a load then a quantization holds
    it whole first (`NFKMLXReadQuantizationTests`).
  - A mixture, a paged load, an mlx_lm release, and a single file keep the load then the quantization.
  - The catalog's decoder memory models state `quantizationHoldsEveryLayer`, so the estimate never streams
    a stage it quantizes, where a quantized Qwen3 14B was offered a stream the loader refused.
- Streaming is opt-in at the loader (`streams:` on `NFKMLXLanguage.loadedRelease`,
  `NFKMLXQwen3VL.loadDecoderWeights`, and Pixtral's internal `decoder`), because only a caller that
  checks the stream after a pass may receive one. The public residency factories stream: the language
  backends, `NFKMLXQwen3VL.model`/`decoder(directoryURL:precision:residency:)`, and
  `NFKMLXPixtral.model`/`decoder(directoryURL:precision:residency:)`. Every other caller holds the
  release as it did before streaming existed: the Qwen3-VL embedder and reranker, the
  Sa2VA decoder (whose float32 4B fails the release-wide `verifyFits`, which doubles every stored byte),
  `NFKMLXPixtral.decoder(directoryURL:)`, and every draft.
  The FLUX.2 and Qwen-Image generators stream their text encoders through their own stage plans
  (`NFKMLXLanguage.loadStreamedWeights`).
- From the first failed read on, every layer of every pass is skipped, held ones included, so no
  layer's cache gains rows another lacks and a later multi-token pass never builds a mask too narrow
  for some layer's keys. Generation, plain and speculative, stops there. The backend then throws,
  resets the prompt or conversation cache the pass wrote, and clears the failure
  (`NFKMLXLayerStream.clearFailure()`, which drops the reads in flight), so the next request reads
  every streamed layer again. `NFKMLXQwen3VL.answer` and `NFKMLXPixtral.answer` throw the failure.
- A stream's plan counts what the caller already holds beside the decoder from the same release
  (`besides:`): Qwen3-VL's vision tower, and Pixtral's tower and connector, at their held bytes. The
  drafted factories load the draft first, held, and plan the model against the working set less the
  draft's held bytes, as Gemma 3's do.
- A draft cuts the passes (`NFKMLXGemma3Model.useDraft(_:)`, `speculate`): a smaller release of the
  same vocabulary, held, proposes `draftTokens` tokens a round and one pass of the streamed decoder scores
  them, through the language family's `verifyGreedily` / `verifyBySampling`. The target's rollback of
  the rejected proposals always succeeds: the sliding cache trims to `window - 1` before it appends, so a
  multi-token pass leaves every row a rollback of up to its length removes. The draft feeds itself one
  token a pass, and past its window a single-token cache keeps too few rows to roll back more than one;
  the draft then prefills again from every token the target holds rows for. The drafted factories load
  the draft's decoder alone (`load(…, vision: false)`), at the release's own precision, quantize it to
  `draftBits` (4 by default), and plan the target against the working set less the draft's held bytes,
  passing those bytes to `verifyFits` as its reserve. Unquantized, a 4B draft (about 9 GB with its
  vision tower) left this machine's planner budget of about 15.4 GB too little for the 12B's streamed
  minimum (3.75 GB plus the 4 GiB reserve) or the 27B's (5.3 GB plus the reserve).
- The Gemma 4 decoders stream through `NFKMLXLayerStream.run(_:layer:index:_:keeping:)`, the stream
  wrapper `NFKMLXLanguageNet` also runs its layers through: it skips every layer after a failed read,
  installs and releases a streamed one, and evaluates what the layer `kept` (its output, and the keys
  and values a later layer shares) before the weights go. `NFKMLXGemmaLanguage.loadWeights(…streams:besides:budget:reserving:)`
  and `loadUnifiedWeights(…residency:streams:…)` stream only where `streams` is set; the text backend,
  the multimodal backend (`besides:` its towers), and the drafted factory set it. The decoders run
  without a key-value cache, so a failed read leaves nothing to empty, and a draft is verified by one
  pass over the sequence and every proposal (mlx-models-gemma.md, `NFKMLXGemmaBackend`).
- The decoders without a key-value cache (the Qwen3.5 hybrid, Codestral Mamba, Nemotron-H) stream through
  the same `run` wrapper: each re-runs the sequence every step, so a pass reads every streamed layer once
  per generated token, or once per round of proposals with a draft (`NFKMLXPrefillDrafting`).
  `NFKMLXDecoderBackend`, `NFKMLXMambaBackend`, and `NFKMLXNemotronBackend` check the stream after each pass
  and clear a failure as they throw it. The hybrid loader converts a streamed layer at `.checkpoint` to
  the type most of the release carries (`releasedType`), as its whole load does for `A_log` and the
  recurrence's norm, and both shape the stored depthwise convolution as their whole loads do.
- Open-Jev builds its network with the adapter in place before the base loads (`adapt()` first), so a
  streamed layer's projections are `NFKMLXLoRALinear` whose base weight streams and whose adapter stays
  held. `NFKMLXOpenJev.logits` and `decide` check the stream after each pass. The 27B base, about 52 GB at
  bfloat16, streams under `.automatic`. Its reference, `run_reference.py open_jev_layerwise`, runs the
  loader's own `DecisionModel.load` over a meta-device base whose layers are read in turn: PEFT wraps
  meta layers and leaves the adapter unread in them, so `_place_adapter` places it at float32, as PEFT
  holds it over a held base, and `_read_adapted_layers_in_turn` reads only the release's tensors (a wrapped
  projection's as `base_layer.weight`) so the adapter stays held across passes. `OPEN_JEV_CHECK=1` runs the
  whole load over the same base and requires every recorded tensor to be bit-identical.
- The reference for a release too large to hold, `run_reference.py dense_layerwise`, reads a Gemma text
  model's non-layer modules as the release builds them (`_read_scaled_text_model`) and reads into each
  layer only the tensors it holds, as `from_pretrained` does for Gemma 4 layers that share keys and
  values. `DENSE_CHECK=1` also loads a release small enough to hold and requires the layer-by-layer
  run's logits, hidden states, and greedy continuation to equal the whole load's bit for bit; the
  Gemma 4 31B and 12B six-layer cuts, the E4B, and Qwen3 4B pass.
- A streamed pass computes the held pass's values exactly: the same stored tensors, the same exact
  bfloat16 → float32 widening at `.float32`, the same kernels; only the evaluation boundaries move.
- The drive: the store's 4 TB Thunderbolt SSD reads uncached at 2.12 GB/s in 64 MB `pread`s at one
  request in flight and 2.27–2.30 GB/s at two to four (2026-10-03, cold 27B shards); 1 MB reads reach
  0.91 GB/s, and a mapped range faulted in after `MADV_WILLNEED` 0.80 GB/s. Hence `pread` per tensor,
  not the expert store's mapping, which suits small reads that repeat. Decode is read-bound: a layer's
  compute is milliseconds against hundreds of milliseconds of read.
- macOS keeps an `F_NOCACHE` read out of the file cache only when its file offset is page-aligned
  (2026-10-21, TranslateGemma 27B layers, `vm_stat` file-backed pages): reads at a release's own tensor
  offsets grew the cache by 2.46 of the 2.48 GB they read, and reading them again ran at 5.66 GB/s; the
  same tensors read as their page-aligned ranges grew it by 0.01 GB and read again at drive speed. A
  release stores its tensors at arbitrary offsets, so the stream reads each tensor's aligned range and
  moves it down to the start of its memory. Read at the tensors' own offsets, every pass had filled
  the cache with the release.
- A streamed run reads at the drive's rate when the machine is otherwise idle. Measured 2026-10-21 on the
  Qwen3 14B with the aligned reads, logging every read: the preads ran at 2.14 GB/s (1.9–2.35 GB/s per
  large tensor) at user-initiated QoS and the default disk policy, and after the first two layers the
  reader waited about 0.34 s per layer for the compute, so the pass was compute-bound. The same test
  read at 0.52 GB/s twice while other sessions' builds held every core, which is CPU contention, not the
  read path. Memory pressure is not the cause: aligned reads into fresh memory ran at 1.98 GB/s beside
  14 GB of touched ballast, and into one reused buffer at 2.09 GB/s. The slower in-run rates recorded
  earlier (the 12B at 1.02 GB/s, the 27B at 0.69, a buffer pool at 0.78) were measured while the
  unaligned reads were filling the file cache and with concurrent builds unrecorded, so a read rate is
  recorded only with the machine otherwise idle. The stream allocates fresh memory per tensor; a reused
  buffer gained about 5%. What lowers a run's footprint is what it holds beside the stream:
  quantizing a draft left its replaced bfloat16 weights in MLX's buffer cache, 7 GB. `quantize(module:)`
  leaves lazy arrays over the weights it replaces, so the drafted factory evaluates the draft before it
  clears the cache; clearing first freed nothing. With the evaluation the drafted 12B and 27B runs hold
  0.5–0.7 GB of cache, peak in the 18 GB bucket in place of 24.6, and take 93 s and 183 s in place of
  234 s and 467 s.

Precision choice:

- A stage may declare a wider precision it prefers (`NFKMLXStageFootprint.widenedBytes`), and the plan
  reports the stages that take it (`widenedStages` / `widens(_:)`). Residency is decided first, at each
  stage's own precision; then a resident placement widens stages in order while the widened total still
  `holds`, and a staged or paged one widens a stage that `holds` alone. No budget, no widening.
- FLUX.2's text encoder (float32 over its stored bfloat16), Wan's umT5 and SD3's T5-XXL (float32 over
  bfloat16) declare one. FLUX.2's `plan(encoderStoredBytes:…)` is now a wrapper over the shared plan, and
  its planning test pins the placements it had.
- `verifyEachStageLoads(_:plan:budget:names:)` refuses a staged placement with a stage known not to load
  on its own, at the precision the plan chose. It is separate from `plan` because Music 3 plans from one
  total footprint, where "the total does not fit" means stage, not refuse. FLUX.2 calls it.

## Model catalog

Where the entries live:

- One file per modality: `NFKMLXCatalogImage.swift`, `NFKMLXCatalogVideo.swift`,
  `NFKMLXCatalogLanguage.swift`, `NFKMLXCatalogAudio.swift`, and the stand-ins in
  `NFKMLXCatalogReference.swift`. `NFKMLXModelDescriptors.entries` concatenates them.
- Each registry name is one entry, or one variant of an entry whose variants share a factory (OPUS-MT's
  pairs, Qwen3.5's sizes). A released size with its own factory gets its own name and entry: Granite
  4.0-H registers `granite-4.0-h` (1B, dense) and `granite-4.0-h-tiny` (routed experts, paged where
  the release does not fit under `.automatic`).
- A file a variant reads from another repository names it (`NFKModelFile.repository` / `revision` /
  `url`, the Swift helper `NFKModelFile.file(_:role:optional:repository:revision:)`): VoiceRestore's
  BigVGAN vocoder, Open-Jev's base model at the commit its adapter was trained over, and the base
  releases the two ControlNets steer. The ControlNets' registry directory holds the base under `base/`
  and the ControlNet under `controlnet/`; the catalog lists each file at its path in its own repository.
- A released LoRA merged into its base release is an entry of its own (`lcm-lora-sdv1-5`,
  `sdxl-lightning-4step-lora`; `NFKMLXCatalogImage.stableDiffusionAdapters`). Its source is the base
  release's files plus the adapter file from the adapter's repository, its options are the base's at
  the steps and guidance the adapter is trained for, and its factory reads the adapter beside the
  release, else from the default Hugging Face cache, downloading it when absent. Decision (2026-10-15):
  an entry per adapter. An option choice carries no files, so the download, its status, and the
  measurement would miss the adapter file. Every declared load option belongs to the memory model, and
  an in-place merge changes no memory figure. The measured stage counts the adapter's tensors beside the
  base, which is what the merge holds while it runs.
- A variant whose weights carry another license names it (`NFKModelVariant.license`): OPUS-MT's en-de
  and zh-en pairs are CC BY 4.0 under an Apache 2.0 entry, as each model card states.
- A decision model's tasks are `decision`, then `classification`: Laya, Open-Jev, and the Open-Jev
  DeBERTa model.
- A source carries a `note` a user should read (SAM 3.1's unconverted `.pt`), and
  `publiclyServed: false` where the publisher withdrew the repository and no faithful mirror serves it. The
  entry and its registry name stay, because a local copy builds; `NFKModelSource.noting(_:publiclyServed:)`
  writes both, `inferkit-catalog sources` passes them on, and `measure.py` records such a source as
  unmeasurable. Stability AI withdrew every `stabilityai/stable-diffusion-2*` repository (401 since
  2026-10). Stable Diffusion 2.1 base downloads from `sd2-community/stable-diffusion-2-1-base` at `4e63672c`:
  its UNet, text encoder, autoencoder, tokenizer, and configurations are the same LFS objects as
  `LanguageMachines/stable-diffusion-2-1-base`, which Hugging Face duplicated from Stability's repository on
  2023-06-28, and as three other independent mirrors.
- A backend reports its registry name as its identifier: each Whisper size (`whisper-base`; a `large`
  backend built outside the registry reports `whisper-large`), each wav2vec 2.0 and HuBERT release (the
  repository's name, or the configuration's `model_type` from a bare directory), and Granite's two names.

The measurement:

- `Tools/catalog/measure.py` writes `NFKMLXCatalogMeasurements.swift` (generated: two arrays, the files
  and the variants). `NFKMLXCatalogMeasurement.swift` holds the row types, the lookup, and
  `NFKMLXCatalogEntry.measured()`, which `NFKMLXModelDescriptors.modelDescriptors()` applies to every
  entry. The figures and the extension fields are documented in `Docs/model-catalog.md`.
- The download the script sizes is the one `NFKMLXReleaseDownload` makes: required files, served
  optional files, the first served weight candidate per directory, and the shards of a shard index. A
  gated repository lists its files without a token, so its sizes and digests are measured; its shard
  index and tensor headers are refused, so the shards come from the file names beside the index and the
  safetensors bytes count as opaque (no parameter count). A repository that refuses the listing is
  `gated`; a URL on a host that serves no size (a Google Drive page) is `unmeasurable`; a required file
  the repository does not serve is `missing`. A page source (`NFKModelSourceKindPage`) is not measured,
  since its files are downloaded by hand.
- `residentBytes` follows `NFKMLXLoadPlan.plan(for:)`: the precision each family's registered loader
  holds its weights at, read from the loaders. The default is stored, which is where the decoders held
  to their bfloat16 references load by default: Gemma 3, Gemma 3n, and the `NFKMLXLanguage` families
  (Qwen3, Qwen3-MoE, Qwen2-MoE, Mixtral, Mistral). Float32: BiRefNet, Cosmos tokenizer, DeBERTa
  (Open-Jev), Florence-2, Gemma 4, Laya, M2M-100, Marian, NLLB, ModernBERT, Pixtral, Qwen3-Embedding,
  Qwen3-VL, SmolLM2 (the GGUF), SmolVLM, and TrOCR. Bfloat16: DeepSeek V4, MADLAD-400 (registered `half: true`), and Sa2VA. Phi-4
  multimodal loads its decoder stored and its towers at float32 from the same shards, so it is an
  estimate (`residentEstimate`). The staged generators' plans give each component directory its own
  precision; a component that widens only where the budget holds it (FLUX.2's text encoder, SD3's
  T5-XXL, Wan's umT5) counts at its narrower precision.
- A variant with memory facts takes `residentBytes`, `peakBytes`, and `minimumMemoryBytes` from the
  core's estimate at the default options (`descriptorByDerivingMemoryFiguresInCatalog:`): the plan's
  precisions, a decoder's key-value cache at 4096 positions, and `automatic` residency, which without a
  budget holds the largest stage. Gemma 4's dense sizes, Qwen3-VL's dense sizes, and Pixtral default to float32
  and name the published precision as `fallbackPrecision`, the families the bf16 program holds to their floors;
  the builder and `estimatedMemory(forOptions:memoryBudget:)` take it for a caller who states no precision where
  float32 does not fit and the published precision does (developer decision, 2026-11-08). A repository the runner
  matches takes no fallback, and a factory or a registry call without the builder keeps float32. The minimum of an entry that pages reads its `paged` choice instead: the
  bytes left resident and an expert cache of up to 4 GiB. A variant without facts keeps `NFKMLXVariantFigures`: the bytes at the
  plan's precisions and `NFKMLXResidencyBudget.leastWorkingSet(holding:)` of the largest stage. A
  model's requirement is the least of its variants' figures, set after the derivation.
- Rerun the script after adding a source or changing a file list. It runs in a few minutes on a fresh
  network and sends `HF_TOKEN` when set, which measures the gated repositories' tensor headers. It stops
  when the hub refuses the token (an expired token draws a 401 from public repositories too).
- A change re-measures its own models with `--models <name>,…`, which keeps every other row. A full run
  measures each source without a revision at its repository's newest commit, so it moves other models'
  rows wherever their publishers committed since. A moved row that changes only files the download does
  not fetch (a README) takes the new commit; one that changes a file a loader reads (a tokenizer, a chat
  template) is pinned to the measured commit until the store holds the new file and its tests pass on it:
  the source names the commit's full SHA, the model's repo factories read it when no revision is named, the
  table's file rows carry it as their revision, and the model's entry names the commit it waits on (Gemma 4
  E2B, E4B, and 12B, and Qwen3.8-Flash-Next, 2026-11-22). `NFKMLXMeasuredFile` rows are looked up by key, so their
  order in the table does not matter; the script writes them sorted, 25 rows a literal.

Memory facts, load options, and presets (`NFKMLXCatalogOptions.swift`, 2026-10-15):

- `measure.py` also writes, per top-level directory, the repeated layers of the largest layer container
  (`NFKMLXMeasuredLayers`: the count, the largest, and their total; T5's two stacks, and FLUX's double and
  single blocks, count as one container), the output projection's bytes (`lm_head.*`, `headBytes`), the
  routed-expert bytes (`.experts.`, and Granite's two `block_sparse_moe` linears), the quantizable elements (rank-2 `.weight`, input
  width divisible by 64, no embedding or norm), and the `config.json` geometry (`NFKMLXMeasuredGeometry`,
  root and `text_config`). The fields default to empty, so a row the script wrote before them still
  compiles. A gated repository refuses `config.json` without a token: Gemma 3, Gemma 3n, TranslateGemma,
  and the gated generators have no geometry; a run with `HF_TOKEN` fills it.
- `NFKMLXLoadProfile.readLayerCounts` names a directory whose load reads only its first N repeated layers
  and no output projection (FLUX.2's text encoder, 27 of 36). The facts take that directory's bytes and
  layers less the unread layers, each weighed as the largest, and less its `headBytes`.
- `NFKMLXLoadProfile` describes what a family's registered factory reads; `familyProfiles` maps a family
  to profiles filtered by the entry's primary task (Qwen3's embedding model and EmbeddingGemma take none),
  and `NFKMLXCatalogEntry.load` overrides it (`gemma4-multimodal` takes `.plain`). The residency option
  comes from the entry's `residencies` when it lists more than one. The option registrations (`NFKMLXOptionRegistrations.swift`) consume
  the same keys; a profile's `declaration(for:…).consumes` lists them.
- `NFKMLXVariantFacts` builds a variant's facts. The recipe (`NFKMLXFactsRecipe`) leaves out a figure the
  loader cannot act on, because the core planner's `automatic` would otherwise plan a residency the
  factory does not offer: experts only for an entry that pages, layers only for one that streams,
  quantizable elements only where the profile quantizes, the key-value cache only with a context option
  (a model without one would be estimated at its maximum context).
- A profile's `streamedStages` names a stage by its identifier or by its first directory. A stage whose
  first directory is the release's root (`""`) is identified as `model`, so the original Wan layout's
  root transformer (Wan 2.2 S2V, the Fun 5B releases, SkyReels V3 A2V) is named `""`. A name that
  matches neither leaves the stage without layers or quantizable elements, and its tier rows plan it
  staged.
- A stage whose directories load at different precisions states `"loaded"` bytes and the memory model's
  `stagePrecisions` names it; a uniform stage names its precision. The precision option, where declared,
  replaces `stagePrecisions` for the stages it governs: every stage, or the profile's `precisionStage`
  alone (Wan's `transformer`), whose siblings keep their plan's precisions.
- `NFKMLXLoadPlan.castDirectories` names the directories a precision option converts. A stage holding
  some converted directories and some not states its `checkpoint`, `float32`, and `bfloat16` figures with
  the converted directories at that precision and the others at the precision the plan gives them, so
  Wan's `transformer` stage at `bfloat16` counts the transformer at bfloat16 and the VAE at float32. A
  stage holding none, or only converted ones, states its figures as every other stage does. A
  directory's figure converts every floating tensor, so Wan's `bfloat16` figure counts the parameters
  diffusers keeps float32 (`NFKMLXWanRelease.keepsFloat32`) at bfloat16, about 55 MB short on the 14B.
  The loaded size counts them at float32, as the generator's residency plan does (`transformerBytes`);
  that figure is the right one.
- `NFKMLXKeyValueRule` gives the 16-bit cache per position: `.dense` is
  `NFKMLXModelSizing.keyValueBytesPerToken(of:precision: .checkpoint)` (the tests compare it on the
  released configurations), `.slidingWindow` bounds Gemma 3's sliding layers to the window (pattern by
  `NFKMLXGemma3Configuration.layerTypes(count:pattern:)` when `layer_types` is absent), `.sharedLayers`
  skips the trailing `num_kv_shared_layers` and widens full layers to `global_head_dim` /
  `num_global_key_value_heads` (Gemma 3n, Gemma 4), `.attentionLayers` counts `full_attention` /
  `attention` kinds (Granite 4.0-H; Qwen3.5's attention). gpt-oss is `.dense` because its sliding layers
  keep every key. Only the `NFKMLXLanguage` decoders declare cache options (2026-10-15): Gemma 3, Gemma
  3n, Gemma 4, Qwen3.5, Granite 4.0-H, and Qwen3-VL read no cache parameter, so their profiles declare
  none and their facts state no cache. The other rules are tested and wait for a backend that reads the
  options; a cache without an option would be estimated at the maximum context.
- Draft choices are computed after every entry is measured (`draftChoices`), from the default variants'
  `vocabularySize` and `parameterCount`, among entries whose profile takes drafts (the `NFKMLXLanguage`
  families); `declaringDrafts` adds the options. The figures derive in a catalog of the package's raw
  descriptors: the shared catalog calls `modelDescriptors()` from inside its `dispatch_once`, so touching
  it there would recurse.
- Presets: `fast` (4-bit weights and 8-bit cache) where both options exist, `fast` (half the steps, as a
  request default) for a generator profile with at least 8 default steps, `precise` (float32) where
  float32 is a choice and not the default. All are `suggested`.
- `NFKMLXCatalogMemoryTests` holds them: facts on every measured variant with figures equal to the
  derived estimate, a figure on every memory choice but `automatic`, every profile's defaults resolving,
  the rules against the built configurations, draft choices, and every preset validating.

The snapshot:

- `Docs/model-catalog.json` is `swift run inferkit-catalog export` (from `InferKitMLX/`): the core's
  Apple engines and the MLX models. `NFKMLXCatalogCompletenessTests.testTheCommittedSnapshotIsTheCatalogsManifest`
  builds the same manifest in process from the two provider classes and fails with the regenerate
  command when the file differs.
- `inferkit-catalog` is an `executableTarget` with no product, so a consumer never builds it. It calls
  `NFKMLXReferenceModels.registerAll()`, builds descriptors, and evaluates no array, so `swift run`
  needs no Metal library and no `Tools/mlx-metallib.sh`.

The completeness rules (`NFKMLXCatalogCompletenessTests`, no MLX runtime):

- After `registerAll()`, the registry's names and the descriptors' and variants' registry names are the
  same set (a test's own registrations use the `test-` prefix and are left out).
- Identifiers are unique, and no MLX identifier is an Apple engine's.
- The stand-ins are exactly the six reference models, `sam`, and `swinir-x4`.
- Every other model has an output, a task, a license, and a default variant with a source.
- Every Hugging Face or URL source has `downloadBytes > 0`, except the sources the test lists by
  `model/variant` with the reason they are not sized.

### Published quality scores

`NFKMLXCatalogQuality.swift` holds the published score of each entry on its task's reference benchmark
(`NFKModelQuality.h`, `core-runtime-notes.md`). `modelDescriptors()` applies it before measuring, so a
repository-matching template, which describes another release, carries none. An entry with a
`code-generation` score lists that task after its own.

The table as read on 2026-11-05:

- MMLU-Pro `v1`: 20 decoders, from their cards, the Gemma 3 report, and the TIGER-Lab leaderboard. The
  setting differs by source and stays in each record's note. A release scores in its default mode:
  Qwen3.5-2B in non-thinking, gpt-oss-20b at medium effort.
- LiveCodeBench: `v6` (9 decoders) ranks. The Qwen3 sizes carry `v5-2410-2502`, Gemma 3n `v5`, and
  Nemotron Nano 2 `v5-2407-2412`, which do not rank against `v6`.
- Open ASR Leaderboard `2026-11-02`: five recognizers. That day the leaderboard took LibriSpeech out of
  its default average, so older figures do not compare.
- FLORES-200 `devtest-602` chrF++: the three NLLB releases of the NLLB report's Table 41, the only
  published FLORES-200 chrF++ averages among the translators.
- GenEval `v1`: 12 image generators.
- TTS Arena `v2-2026-11-05`: Kokoro only.

Left out, each because the published figure measures another release:

- Chatterbox's arena rating measures Resemble's hosted service.
- The GenEval figure labeled SD 2.1 measures the 768 model. The SD3 Medium figure measures the
  report's 512 research checkpoint. The Z-Image base figure may measure a pre-release checkpoint.
- Nemotron Nano 2's only MMLU-Pro figure comes from another paper's baseline row.
- The Gemma 3 report gives two disagreeing, unversioned LiveCodeBench figures per size.
- Base-model tables (DeepSeek V4.1, Qwen3, Qwen3.8) do not score the instruction-tuned release.
- The MADLAD-400 (chrF), SMaLL-100 and M2M-100 (spBLEU), and OPUS-MT (en-de chrF) figures use another
  metric or another FLORES version.

To refresh a benchmark:

1. Read each source page again; never take a figure from a search snippet.
2. Put a changed leaderboard figure under a new snapshot.
3. Update `retrieved`.
4. Regenerate `Docs/model-catalog.json`.

`NFKMLXCatalogQualityTests` pins each task's leader.

### Live profiles

`NFKMLXCatalogLive.swift` declares the entries that run on a live source (`NFKModelLive.h`,
`core-runtime-notes.md`). `modelDescriptors()` applies it with the quality table, before measuring. The
first table holds the stateless video-frame models, image in and each output key out: MODNet, IS-Net,
BiSeNet and BiSeNet V2, SegFormer-B0, DeepLabV3, Depth Anything V2 Small and 3 Small, SimpleBaseline pose,
RetinaFace MobileNet-0.25, RF-DETR Nano, Small, and Seg Small, RT-DETRv2 R18vd, Real-ESRGAN general x4v3,
and the three SwinIR lightweight scales. `statefulVideoFrameOutputs` holds the two RVM releases. `audioChunks`
holds Silero VAD (512 samples at 16 kHz), the three streamed speech enhancers, and Nemotron ASR Streaming
(a 1.12 s chunk at the release's default lookahead of 13 frames, 1,139 ms of lookahead: the chunk's
last frame and half a window past it). An enhancer's chunk is its
own step: GTCRN's 16 ms hop, DeepFilterNet3's 10 ms hop, and FRCRN's 0.75 s decoding stride. Its lookahead
is the most audio its stream reads past a sample before it answers that sample, rounded up to a
millisecond: GTCRN 511 samples (32 ms), DeepFilterNet3 1,919 samples (40 ms), and FRCRN 15,999 samples
(1 s).
`NFKMLXCatalogLiveTests` holds the tables to the shipped entries and their ports.

`NFKMLXCatalogLive.timings` holds each live model's measured time per unit, which `live(_:)` attaches to its
profile: a video model at 1280 × 720 and 1920 × 1080, an audio model per chunk. The figures come from
`NFKMLXLiveTimingTests` (`IK_TIME_LIVE`, the report's path), which opens each model's stream on its released
weights and times `resultForUnit:` on a BGRA frame or a chunk of the profile's duration: the median of 30
units after 3 warm-up units, at most a minute per size. A unit slower than 5 s warms up once and is timed at
least once (SwinIR, 4 to 15 frames, named in the timing's note). The time includes the unit's conversion to
and from tensors. The core's `NFKLiveTimingTests` (`IK_TIME_LIVE_APPLE`) times the Vision engines the same
way, and InferKitAppleSwift's `testTheStreamIsTimedPerChunk` (`IK_TIME_LIVE_SPEECH`) times the speech
analyzer by throughput, since its stream answers a unit before the analyzer has read it.
- Time in a release build (`swift test -c release -Xswiftc -enable-testing`, then
  `Tools/mlx-metallib.sh --release`). Each test skips in a debug build. A debug build's per-pixel conversion
  loops alone take about 2 s of BiSeNet's 2.2 s at 720p, against 89 ms for the whole request in release.
- The 2026-11-11 figures are an M1 Max at rest. Per frame at 720p: detectors 17 to 30 ms, matting, depth, and
  segmentation models 52 to 280 ms, Real-ESRGAN 673 ms, SwinIR 4.1 s. IS-Net (176 ms at 720p, 205 ms at 1080p)
  and RT-DETRv2 R18vd (37 ms, 46 ms) were measured at rest on 2026-11-29 on the same machine; v1 R18vd timed
  36 ms and 45 ms on 11-11 with the same geometry. Real-time factors per chunk: Silero VAD 0.027,
  Nemotron ASR Streaming 0.028, FRCRN 0.065, DeepFilterNet3 0.63, and GTCRN 0.95, which keeps up by 0.7 ms
  per 16 ms hop.

### Live streams

A backend whose model carries state answers `openLiveStream(parameters:)` with an `NFKBlockLiveStream`
whose blocks hold that state:

- `NFKMLXMattingBackend` takes `streamForward`, a maker of one stream's forward. The stream makes it on
  its first unit and again when the backend's model was reloaded (`NFKMattingStreamState`), so a reload
  starts the stream from a fresh state rather than reading a freed model. A matter without one streams
  frame by frame through its per-frame forward.
- RVM's stream forward is `NFKMLXRVM.streamForward(net:)`, which shares `matteFrame` with the clip
  backend: the automatic downsample ratio `min(512 / max(H, W), 1)` and the evaluated state per frame.
  `NFKMLXRVMLiveStreamTests` holds it equal to `matteClip` frame by frame.
- Silero VAD's stream keeps the LSTM's hidden and cell state, the last 64 samples, and the samples short of
  a chunk (`NFKSileroStreamState`). Units of any length score the same chunks as one clip, bit for bit
  (`NFKMLXSileroVADLiveStreamTests`, uneven units of 60 to 2000 samples, random weights).
- A causal network streams through `NFKMLXStreamCarry` (`NFKMLXStreamCarry.swift`). A streamed forward
  runs inside the carry's `streaming(_:)`, and each causal layer reads it through the task-local `current`:
  a time-padded convolution prepends the last input frames its owner kept (`causallyPadded`), and a
  time-recurrent `NFKMLXGRUCell` starts from the hidden state it ended with (`recurrent`). Outside a stream
  `current` is nil, so the same layers zero-pad and start from zero, which is the clip forward, and a
  stream's first unit runs exactly as a clip's start. A GRU that runs over frequency within a frame (GTCRN's
  intra-frame pass) reads no carry.
- GTCRN's stream (`NFKGTCRNStreamState`) takes `torch.stft`'s centered frames, the first reflected about
  sample 0, and answers each hop once the next frame is complete. DeepFilterNet3's (`NFKDFStreamState`)
  analyzes a hop at a time from the window's last `nFFT - hop` samples, continues both normalization
  scans, crops the first `convLookahead` feature frames as `padFeat` does, keeps the spectrum frames the
  deep filter reads around each frame, and drops the first synthesis hop as `enhance` trims it. Both
  overlap-add in the clip's order of addition, the frame before's half first.
- FRCRN's network is not causal: each squeeze-excite pools over the whole input. Its stream
  (`NFKFRCRNStreamState`) runs ClearerVoice's windowed decoding a window at a time, the path
  `NFKMLXFRCRNBackend.enhance` takes for a clip past `oneTimeDecodeSeconds`, and keeps the samples
  `NFKMLXClearerVoiceDecoding.stitched` keeps. It enhances at the audio's own level: the clip forward's
  `audio_norm` reads the whole recording.
- Nemotron ASR Streaming's stream (`NFKNemotronASRStreamState`) computes the clip's log-mel frames as
  their samples arrive (each waits for half a transform past its center), takes chunks of
  `1 + 8·lookahead` then `8·(lookahead + 1)` frames, runs the encoder inside the carry, and decodes the
  chunk's frames from the carried transducer state. The subsampler's stride-2 convolutions keep their
  last input frame (two zero frames before the first chunk), the depthwise convolutions their last
  eight, and each attention layer its last 70 projected keys and values through
  `NFKMLXStreamCarry.history`. Because 70 is a whole number of chunks at every trained lookahead, the
  window holds exactly the keys the clip's chunked mask shows, so the stream needs no mask.
  `NFKMLXNemotronASRTests` holds the stream to the clip under the chunked mask on random weights, and on
  the released weights to the reference's own stream-to-clip gap.
- `NFKMLXSpeechEnhancerLiveStreamTests` holds each stream to its clip forward on random weights, with
  units of uneven length.
- `NFKMLXLiveAudio` reads an audio unit from an `AVAudioPCMBuffer` (float32 or int16), an encoded file's
  bytes, or an `NFKAudioAsset` file. A stream refuses another rate or channel count with `kNFKError_InferenceUnsupported`
  rather than resampling each unit, which would put a seam at every unit boundary.
- Objective-C reaches both streams through `NFKInferenceOpenLiveStream` on a factory's backend
  (`MLXObjCExample.testObjectiveCOpensALiveStreamOnAStatefulModel`). A Silero VAD that a registry, hub, or
  asynchronous factory wraps in `NFKMLXReloadableBackend` opens its stream through the wrapper's message
  forwarding, and the stream keeps the model it holds after an unload.

## Unload, reload, and load measurement

The core protocol's optional `unload`, `isLoaded`, `residentByteCount`, and `peakByteCount`
(2026-10-15) reach every MLX model through one shared mechanism in `NFKMLXLifecycle.swift`.

- `NFKMLXLifecycle<State>` holds a backend's loaded state, the closure that loads it again, the runs in
  flight, and the last measurement. `withState` counts a run (loading first when unloaded, under a
  separate load lock so concurrent runs share one load) and `begin`/`end` do the same for a run that
  outlives a call. `ifLoaded` reads the state without loading it and counts as a run meanwhile, so a
  `modelInfo` walk never races a free. `prepare` loads and withdraws a pending unload.
- An unload during a load is recorded like one during a run (`isLoading`): the load completes, the run
  that asked for it proceeds, and its `end` frees the state. A failed load withdraws the request. An
  unload that finds the state neither loaded nor loading records nothing, so it cannot free a later
  load.
- A load after an unload reads local files only (2026-10-16). The lifecycle runs every load inside
  `NFKMLXReload.reloading(_:)`, a task-local flag. Every package download site fetches through
  `NFKHFHub.fetchFile(repo:revision:path:)` (`NFKMLXHub.swift`), which under the flag returns the
  cached file's URL or throws `NFKMLXReloadError.modelFilesRemoved` without calling `downloadRepo`, so
  no request is possible. Under the flag the release helpers in `NFKMLXMarian.swift` skip the listing,
  read only the cached optional files, throw the same error when no weights candidate is cached, and
  write no completion record. A build from a local source (the registry's `weightsURL`,
  `NFKMLXDownload.backend`'s file) records the model's own files (`NFKMLXLocalFiles`), and the reload
  checks them before it builds: the source itself, the files the first build opened, and, for a
  catalog build (`NFKMLXCatalogBuilding`, `NFKMLXHub.backend(for:variant:…)`), the variant's listed
  files under the folder that were on disk (`NFKModelSource.localFilePaths`, which drops a file fetched
  from another repository). A build records what it opens through `NFKMLXFileReads`, a task-local
  record that `NFKMLXWeights.loadCheckpoint`, `NFKMLXSafetensors.entries`, `NFKMLXMappedFile`,
  `NFKMLXGGUFFormat`, and `fetchFile` note into; reads on another thread, and configuration and
  tokenizer reads through `Data(contentsOf:)`, are not noted. A folder's other files are never
  recorded: a shared snapshot holds other variants' files, and a `*.download` partial goes away when
  its transfer completes, and either would fail a reload whose model is intact (2026-10-16, Commit
  Manager review). A reload's build error that reports a missing file under the source
  (`NSFileReadNoSuchFileError`, `NSFileNoSuchFileError`, or `ENOENT`, directly or underlying) becomes
  the same error naming that file, which covers the unrecorded reads. The error carries
  `NSFilePathErrorKey`; the same backend loads on its next run once a download puts the files back.
  The core's `NFKDownloadErrorInUse` describes a removal refused during a download and does not fit,
  so the error is the package's own `@objc` enum (`NFKMLXReloadErrorDomain`). A reload does not mark
  the snapshot used in the hub's eviction order, since the cache-only path never calls `downloadRepo`.
- Decision: an unload never waits. With no run in flight it frees before returning; otherwise it is
  recorded and the last run's `end` frees. A blocking unload would deadlock a job completion handler
  that unloads, since `NFKMLXReloadableBackend` finishes its job before it ends the run. The free calls the backend's
  free handler (the language backend drops its prompt caches and vocabulary), drops the state inside an
  `autoreleasepool`, then calls `NFKMLXActivity.releaseCachedMemoryWhenIdle`.
- `NFKMLXActivity` counts runs and loads in flight across every lifecycle in the process. The cache
  release (`NFKMLXGPU.releaseCachedMemory`: synchronize, then clear) runs only at a count of zero and
  under the count's lock, so no managed run or load starts during the trim (`mlx-runtime-gotchas.md`).
  MLX work outside a lifecycle (a caller's own forward) is not counted.
- A lifecycle unloads only after `enableReload` gives it a closure. `NFKMLXReload.reloadable(_:)` is the
  one place that happens: `NFKMLXModelRegistry.backend(named:weightsURL:)` with a URL,
  `NFKMLXDownload.backend(…build:completionHandler:)` (every asynchronous `repo:` factory and
  `NFKMLXHub`'s), and `NFKMLXReleaseDownload.async` (every asynchronous release factory that delivers a
  backend), so registry and asynchronous-factory builds are reloadable. A factory that delivers a model
  object or a concrete class goes through `NFKMLXReleaseDownload.asyncValue`, which carries the download
  but cannot wrap the result. Decision (2026-10-15): the synchronous `@objc`
  factories stay as they are, and a backend built by a direct call reloads only when wrapped in
  `NFKMLXReloadableBackend`.
  `reloadable` measures the first build, then:
  - a backend adopting the internal `NFKMLXReloading` (module, matting, speech, generation, language)
    keeps its class and takes the closure. Its reload builds a fresh backend of the same class and takes
    that backend's state (`enableReload(building:as:measurement:state:)`), so the closure the factory
    captured (a holder over the network) moves over and the fresh shell is dropped;
  - any other backend is wrapped in `NFKMLXReloadableBackend`, whose state is the backend itself.
- A registry build without a URL is not made reloadable: random weights would not come back the same.
  `NFKMLXReloadableBackend.init(build:)` does not check this, and its documentation states the rule.
- `NFKMLXReloadableBackend` keeps the first backend's identifier and declared keys, and `responds(to:)`
  answers for the held class on the optional keys, `backendStatus`, and `tokenCountForRequest:error:`,
  so a wrapper does not claim a member the model lacks. It implements the token count itself, inside
  `withState`. An Objective-C message it does not implement goes to the held backend through the
  runtime's full forwarding path, as a run from before the message to its return. Swift cannot declare
  `methodSignatureForSelector:` or `forwardInvocation:` (both `OBJC_SWIFT_UNAVAILABLE`, and a method
  with either selector conflicts with `NSObject`'s), so the class adds both as block implementations
  (`imp_implementationWithBlock`, `class_replaceMethod`) once. The signature comes from the held class's
  method encoding through `+[NSMethodSignature signatureWithObjCTypes:]`, and `NSObject`'s own lookup
  answers for the wrapper's methods. `forwardInvocation:` begins a run (loading the model), calls
  `-[NSInvocation invokeWithTarget:]` on the held backend, and ends the run when that returns. Both
  `NSInvocation` calls go through the method implementations, cast to `@convention(c)` types. A probe
  forwarding integer, object, error-pointer, and `CGRect` messages 100,000 times leaked nothing. A
  backend that cannot be built raises `NSInvalidArgumentException` with the build error's reason. A
  Swift frame an Objective-C exception unwinds runs no cleanup: its `defer` blocks skip, and every
  strong reference it holds stays retained. A raise through the forward would leave the run and
  `NFKMLXActivity` counted, so the model never unloads and no cache release runs again in the process,
  and would keep the held backend and its weights alive past an unload. So no Swift frame of the forward
  is on the stack during a raise: `NFKMLXInvokeCatching` sends the message from Objective-C and catches
  what it raises, restoring the invocation's target so a leaked invocation does not keep the backend;
  `forward(_:)` ends the run and returns the exception; and `forwardInvocation:` is the support
  target's implementation (`NFKMLXForwardInvocationImplementation`, receiver and invocation held
  unretained), which raises the exception after the Swift handler has returned. A Swift `@objc` method
  that raises still leaks its own receiver, since its thunk retains it: measured in a probe, a Swift
  class raising from an `@objc` method stayed alive after its last reference went, and the same class
  raising from an Objective-C method deallocated. The test therefore raises from an Objective-C backend
  (`InferKitMLXTestSupport`, a target only the tests depend on). The helpers live in the package's
  Objective-C target `InferKitMLXSupport` (`Sources/InferKitMLXSupport`, compiled under ARC, which its
  source checks), which `InferKitMLX` imports with `internal import`, so its module stays out of the
  public interface and of a binary consumer's imports; `Tools/xcframework/build-mlx.sh` sweeps its
  objects into the archive with every other target's. The name `InferKitMLXObjC` is taken by the
  xcframework's module over the generated header. A run that
  `forwardingTarget(for:)` begins and an autoreleased object ends outlives the call: a block on a global
  queue drains no autorelease pool per block. Calling the protocol's optional throwing `tokenCount?(for:)` from
  Swift crashes the Swift 6.4 compiler in IRGen (a reabstraction thunk), so the wrapper and its test
  send the message through a private `@objc` protocol after a `responds(to:)` check. Registry and asynchronous results of classes
  other than the five lifecycle classes arrive wrapped, so a Swift cast to the model's class fails
  (decided acceptable, 2026-10-15; no shipped caller casts one). `wrappedBackend` returns the held backend
  for that cast, and is nil while the model is unloaded. Its `submitInferenceJob` runs a held
  backend's own job and counts the run until that job completes, or runs the synchronous method on its
  detached task, so a cancelled synchronous run is still counted until it returns.
- Measurement (`NFKMLXLoadMeasurement.measuring`): active memory before, `resetPeakMemory`, the load,
  then active and peak after; resident = the rise, peak = the peak less the start (at least the rise).
  Without the Metal library the load runs unmeasured, since a memory reading aborts. Arrays a loader
  `residentByteCount` reads 0 while unloaded; `peakByteCount` and the `modelInfo` keys keep the last
  measurement. Accuracy limits:
  - The peak is one reading for the whole process, so overlapping loads and runs fall into each other's
    figures.
  - Arrays a loader leaves lazy for the first run are not counted, since forcing them would defeat the
    streamed and paged loads.
  - The cache release sees only the runs and loads of the lifecycle backends, not MLX work a caller
    runs itself.
- The language backend records `isReady`, `hasDraftModel`, and `pagesExperts` at creation, and
  `expertStore` reads nil while unloaded. `modelInfo` keeps the description read while loaded
  (`NFKMLXModelInfoCache.currentValue`).
- `NFKMLXGPU` adopts the server's optional runtime members (`allocatedByteCount`, `peakAllocatedByteCount`,
  `resetPeakAllocatedByteCount`), so a server measures a provider build that measures nothing itself.
- Tests: `NFKMLXLifecycleTests` (24), on seeded 8 MiB weights behind test registry factories with a
  placeholder URL: a closure backend and a URL-less registry build stay loaded, unload frees within 10%
  (plus 1 MiB) of the measured bytes and a run reloads to identical output, prepare reloads, a generation
  backend reloads, an unload during a gated run frees at its end, a plain backend is wrapped and built
  twice with `wrappedBackend` reaching its class while loaded, the wrapper over a direct build, and the
  server's figures and unload. Twelve more run without weights or MLX: an unload during a gated load
  frees when the run ends, a double unload leaves the next load resident, an unload during a gated
  forwarded message sent from a global-queue block with no autorelease pool frees when the message
  returns while the block still runs, a forwarded message carries its arguments and result and loads an
  unloaded model, an unload during a gated token count frees after it returns, a wrapper over a class
  without a token count neither claims nor answers one, a fetch inside `reloading` makes no request, a
  release removed from a failing-transport hub's cache fails the reload with the error and no request and
  loads again once reseeded, a removed weights file and a removed file the build read inside a release
  folder fail the reload naming the file, a sibling variant's file and a `*.download` partial removed
  from the folder leave the reload working while the removed file the build opened fails it, a listed
  file removed fails the reload while an unlisted one does not, a forwarded message that raises reaches
  the sender through `NFKMLXCatchException` with the activity count back where it was and an unload
  deallocating the held backend (a weak reference reads nil), a release fetched inside
  `NFKMLXBuildHolds.keeping` refuses removal (`NFKDownloadErrorInUse`) until the scope returns, and one
  fetched outside a scope is released when the fetch returns.
- Holds across a build (2026-10-16). `NFKHFHub.holdRelease(repo:revision:)` hands its hold to the
  `NFKMLXBuildHolds` scope open on the calling task, which ends it when the build returns; with no scope
  open it returns the hold, and the helper ends it when the fetch returns. Scopes open at every public
  synchronous factory that takes a `cacheDirectoryURL` (each body runs in `NFKMLXBuildHolds.keeping`),
  at `NFKMLXReleaseDownload.asyncValue` (every asynchronous release factory), and around every load
  after an unload; a nested scope joins the outer one. `NFKMLXDownload.weightsURL` holds the single
  file's snapshot too, `NFKMLXDownload.backend` takes its hold before the asynchronous download and
  ends it after the build, and `NFKMLXHub.backend(for:variant:…)` holds a repository source's snapshot
  the same way. A new public download factory with a `cacheDirectoryURL` parameter wraps its body in
  `NFKMLXBuildHolds.keeping` the same way.

## Load options and the build entry

`NFKModelCatalog`'s build entry (`backendForModelIdentifier:options:error:`, core, 2026-10-15) reaches an
MLX model through the registry. The pieces:

- `NFKMLXModelRegistry` holds an `OptionsFactory` per name, `(URL?, NFKMLXLoadOptions)`, with the set of
  `NFKModelLoadOption*` keys it consumes. `register(name:factory:)` stores `{ url, _ in factory(url) }`
  consuming none, so every existing registration is unchanged. `register(name:consumes:factory:)` takes
  an options factory. `consumedOptionKeysForModelNamed:` reads the set, and
  `backendNamed:weightsURL:options:error:` is the Objective-C entry with a dictionary of resolved values;
  its draft is a file URL, an absolute path, or a descriptor identifier the shared catalog's locator finds.
- `NFKMLXLoadOptions` (`NFKMLXLoadOptions.swift`) reads the resolved dictionary: `residency`
  (`NFKMLXResidency(optionValue:)`, `.automatic` when absent), `precision` (`float32` → `.float32`;
  `checkpoint`, `bfloat16`, `float16` → `.checkpoint`; nil when absent, so a factory keeps its default),
  `halfPrecision`, `quantizationBits` (0 → nil) at `quantizationGroupSize` (64), `contextLength`,
  `cacheBits` (0 → nil) at `cacheGroupSize` (64), `draftModel`, `draftURL`, `draftBits` (0 → nil;
  `draftBits(orDefault:)` keeps a factory's default when the key is absent). `generationOptions(base:)`
  maps the context length to `contextWindow` and the cache bits to `cacheQuantization`.
  `applyWeightQuantization(to:)` is the runtime weight quantization: `NFKMLXQuantization.quantize` at
  the bits and group size, embeddings untouched (a tied head), then `eval` and `NFKMLXGPU.clearCache()`.
  Paged experts are not `NFKLMSwitchLinear`, so a paged mixture packs only its resident layers.
- `NFKMLXModelDescriptors.backend(for:)` (`NFKMLXCatalogBuilding.swift`, `+backendForBuildRequest:error:`)
  is the provider's builder; `registerBackendBuilder()` registers `NFKMLXEngineBuilder` for
  `NFKModelEngineMLX`, so a descriptor a manifest or another provider adds builds the same way. The name
  is the variant's registry name, else the descriptor's, else its identifier; an unregistered name runs
  `registerAll()` once, then fails `NoBuilder`. The draft is located through the request's catalog. The
  build goes through `NFKMLXModelRegistry.backend(named:weightsURL:loadOptions:configure:)`, whose
  `configure` sets the property options, so a reload sets them again.
- Property options: one the factory consumes is skipped (the factory read it as an argument; Stable
  Diffusion's precision). A string value naming an `NFKModelPrecision*` or `NFKModelResidency*` case is
  converted to the enumeration's raw value where the property currently holds an `NSNumber`, so
  `NFKMLXBackend.precision` takes `"float32"`. Key-value coding a string into an `@objc` enum property
  raises otherwise.
- `loadOptionValues`: the requested options with defaults filled, `automatic`
  included, so an app's comparison with the options it would build with matches.
  `NFKMLXLifecycle.setLoadOptions` keeps the options, and the five lifecycle classes and
  `NFKMLXReloadableBackend` report `NFKMLXLoadOptions.values`. The residency the load resolved to goes to
  `modelInfo` under the core's `NFKModelInfoResidency`: a factory reports it (`reportResidency`, the
  staged generators from `holdsStagesResident`), then the registry reads the built backend
  (`pagesExperts` → paged or resident, `streamedLayerCount > 0` → streamed, `holdsStagesResident` →
  resident or staged), and `NFKMLXLifecycle.loadInfo` adds it beside the measured figures. The language
  backend, `NFKMLXGemmaBackend` (`pagesExperts`), and `NFKMLXGemma3Backend` (`streamedLayerCount`) also
  write it into their own description, so a direct build reports it. A measured build whose factory and
  backend say nothing is `resident` (`NFKMLXLifecycle.modelInfo(over:)`): the factory read its weights,
  and every MLX catalog build is measured. MiniMax Music 3 reports `resident` where resident was asked
  for and `staged` otherwise, since each run reads its stages.
- The language backend reads `NFKModelLoadOptionContextLength`, `…CacheBits`, and `…CacheGroupSize` as
  request parameters (`applyLoadDefaults`, before the `NFKMLXGenerationParameterKey` keys, which win), so
  the defaults `NFKDefaultedBackend` fills are honored and a request overrides them.

The registrations (`NFKMLXOptionRegistrations.swift`, called last by `registerAll()`, after the catalog
files' `registerAdditionalModels`, so they replace those names' factories without editing the catalog
files). Names come from `NFKMLXModelDescriptors.entries` by family (and task where a family mixes
kinds). Consumed keys:

| Families | Consumes | Factory |
|---|---|---|
| qwen3, qwen3-moe, qwen2-moe, mixtral, gpt-oss, mistral (text generation) | residency, precision, quantizationBits, quantizationGroupSize, contextLength, cacheBits, cacheGroupSize, draftModel, draftBits | `NFKMLXLanguage.backend(directoryURL:loadOptions:)` |
| smollm2 (GGUF) | contextLength, cacheBits, cacheGroupSize | `backend(ggufURL:options:)` |
| gemma3 (text generation) | residency, precision, draftModel, draftBits (draft default 4 bits) | `NFKMLXGemma3.backend` / `model(…draftDirectoryURL:…draftBits:)` |
| gemma3 (translation: TranslateGemma) | residency, precision, draftModel, draftBits | `NFKMLXTranslateGemma` |
| seed-x | residency, precision | `NFKMLXSeedX` |
| hy-mt (`hy-mt1.5`, `hy-mt2`, `hy-mt2-30b-a3b`, `hunyuan-mt`, `hunyuan-mt-chimera`) | residency, precision, quantizationBits, quantizationGroupSize | `NFKMLXHYMT` |
| gemma3n | precision | `NFKMLXGemma3n.backend(directoryURL:precision:)` |
| gemma4 (not the multimodal entry) | residency, precision | `NFKMLXGemmaLanguage.backend(directoryURL:precision:residency:)` |
| qwen3.5 | precision | `NFKMLXHybridLanguage.backend(directoryURL:precision:)` |
| qwen4-exp, granite-4.0-h | residency, precision | their `backend(directoryURL:precision:residency:…)` |
| qwen3-vl (question answering) | residency, precision, quantizationBits, quantizationGroupSize | `NFKMLXQwen3VL.model(directoryURL:loadOptions:)` |
| madlad | residency, precision (`halfPrecision`, default half) | `NFKMLXMADLAD.backend(directoryURL:half:residency:)` |
| deepseek-v4 | residency, paging, expertCacheBytes, speculates, quantizesActivations, computesInFloat32 | key-value coding onto `NFKMLXDeepSeekLoadOptions` |
| stable-diffusion (the five text-to-image releases) | precision | `NFKMLXTextToImage.backend(configuration:directoryURL:precision:)` |
| stable-diffusion (the two released adapters) | precision | `NFKMLXTextToImage.backend(configuration:directoryURL:adapterURL:adapterScale:precision:)` |
| ltx-2 | residency, precision (the transformer), quantizationBits, quantizationGroupSize (the transformer, held whole); LTX-2.5's decode-side components load at float32 when a request turns their path on, and DFR's detailing IC-LoRA loads as adapters through `loadDetailingLoRA` | `NFKMLXLTX2Generator.generator(directoryURL:residency:options:)` |
| flux, flux2, stable-diffusion-3, sana, z-image, qwen-image, wan, ltx-video, minimax-music | residency | each generator's `generator(directoryURL:residency:)`; `flux.1-dev` takes the `.flux` schedule |
| flux3 | residency, adapters | `NFKMLXFlux3.flux3(directoryURL:residency:adapters:)`, its stages held as `residency` says and the adapters held beside the transformer |
| wan-animate | residency (streamed included), precision, quantizationBits, quantizationGroupSize | `NFKMLXWanAnimateGenerator.generator(directoryURL:residency:precision:quantizationBits:)` |
| wan-fun-5b, wan-fun-a14b | residency (streamed included), precision, quantizationBits, quantizationGroupSize | `NFKMLXWanFunGenerator.generator(directoryURL:residency:precision:bits:groupSize:)`, refusing a directory that holds another variant |
| wan-s2v | residency (streamed included), precision, quantizationBits, quantizationGroupSize | `NFKMLXWanS2VGenerator.generator(directoryURL:residency:precision:bits:groupSize:)` |
| wan-dancer | residency (streamed included), precision, quantizationBits, quantizationGroupSize | `NFKMLXWanDancerGenerator.generator(directoryURL:residency:precision:bits:groupSize:)` |
| skyreels-v2 | residency (streamed included), precision, quantizationBits, quantizationGroupSize | `NFKMLXSkyReelsV2Generator.generator(directoryURL:residency:transformerType:variant:precision:bits:groupSize:)` at the resolution of the release the name registers (`variant(forModelName:)`), refusing a transformer that is not `SkyReelsV2Transformer3DModel` |
| self-forcing | residency, precision, quantizationBits, quantizationGroupSize | `NFKMLXSelfForcingGenerator.generator(checkpointURL:baseDirectoryURL:residency:precision:bits:groupSize:)` over `baseDirectory(in:)`, refusing a checkpoint without a `generator_ema` or `generator` entry |
| krea-realtime | residency (streamed included), precision, quantizationBits, quantizationGroupSize | `NFKMLXKreaRealtimeGenerator.generator(directoryURL:residency:precision:bits:groupSize:)`, refusing a directory without `transformer/`'s weights or the single file |
| skyreels-v3-r2v | residency (streamed included), precision, quantizationBits, quantizationGroupSize | `NFKMLXSkyReelsV3ReferenceGenerator.generator(directoryURL:residency:precision:bits:groupSize:)`, refusing a transformer that is not `SkyReelsC1WanI2v3DModel` |
| skyreels-v3-a2v | residency (streamed included), precision, quantizationBits, quantizationGroupSize | `NFKMLXSkyReelsV3AvatarGenerator.generator(directoryURL:residency:precision:bits:groupSize:)`, refusing a configuration other than `i2v` |
| skyreels-v3-v2v | residency (streamed included), precision, quantizationBits, quantizationGroupSize | `NFKMLXSkyReelsV3ExtensionGenerator.generator(directoryURL:residency:precision:bits:groupSize:)`, refusing a transformer that is not a text-to-video `WanModel` |
| whisper | precision | `NFKMLXWhisper.backend(variant:…precision:identifier:)` by `whisperVariants` |

Each factory keeps its family's default for an absent key: stored for the `NFKMLXLanguage` families,
Gemma 3, Gemma 3n, Qwen3.5, Qwen4-Exp, Granite, TranslateGemma, Whisper, and Stable Diffusion; float32
for Gemma 4 and Qwen3-VL; half for MADLAD; automatic residency.

Not consumed: the context and cache keys on Gemma 3, Gemma 3n, Gemma 4, Qwen3.5 (no key-value cache),
Granite, and Qwen3-VL, whose backends read no cache parameters, so their descriptors do not declare them;
and the weight quantization outside the language families and Qwen3-VL.
`NFKMLXModelBuilderTests.testEveryDeclaredArgumentLoadOptionIsConsumed` fails for a descriptor that
declares an argument load option its factory does not read.

Tests: `NFKMLXLoadOptionsTests` (13: readings, defaults, generation defaults, the language backend's
request defaults, the draft's location, the reported residency, and the 4-bit and 8-bit quantization of
the tiny random-weight decoder behind `requireMLXRuntime`), `NFKMLXModelBuilderTests` (14: the options
factory, the requested values beside the resolved residency, the Objective-C draft path, a reload that rebuilds with the same options, the catalog's build
entry through the MLX builder with a placeholder location, `NFKMLXBackend.precision` set from
`"float32"` without a download, a consumed property option, `NoBuilder`, the registrations, Whisper's
sizes, DeepSeek's key-value coding, and the declared-versus-consumed check), and
`NFKMLXPlannerDifferentialTests` (3).

## Release tokenizers

`NFKMLXLanguage.readTokenizer(inDirectory:)` builds the tokenizer of a release directory, and
`releaseTokenizer(inDirectory:)` is its optional form. `tokenizerScheme(tokenizerJSON:tokenizerConfiguration:)`
decides what the files state, from parsed JSON, so the resolver judges a repository before downloading it.
The reader accepts only what it reproduces token for token:

- A `Split` followed by a `ByteLevel` that does not split again → byte-level BPE under the named pattern
  the regex equals byte for byte (`qwen2`, `qwen35`, `o200k`, `llama3`, `nemotron`). `Isolated` and
  `Removed` with `invert` cut identically, because every pattern matches every character.
- A lone `ByteLevel` with its own regex, no prefix space → `gpt2` (Granite Speech).
- Individual `Digits` before that `ByteLevel` → `smollm` (SmolLM2, SmolVLM2): each digit is a pretoken,
  and each run between digits splits by the GPT-2 pattern on its own.
- A normalizer that is none, NFC, or an empty sequence → NFC where stated. `ignore_merges` passes through.
- Mistral's Metaspace form (`▁` prepended to the first segment only, no split, byte fallback, the
  Replace/ByteFallback/Fuse/Strip decoder) → `NFKMLXMetaspaceTokenizer` over `NFKMLXMistralTokenizer`
  (Mixtral). A run that follows an added token takes no `▁`: `<s>[INST]` encodes `[` bare, as
  `tokenizers` does.
- No `tokenizer.json` → read only when `tokenizer_config.json` names `Qwen2Tokenizer`, whose pattern
  and NFC normalization the class fixes.
- Anything else (another regex, Digits before the GPT-2 regex, BPE dropout, subword affixes, byte
  fallback outside Metaspace, a Unigram model, Llama 2's legacy Prepend normalizer) →
  `NFKMLXError.unsupportedConfiguration` naming the part.

A GGUF names its pre-tokenization in `tokenizer.ggml.pre`, mapped strictly by
`NFKMLXLanguage.ggufPretokenizations` (`qwen2` with NFC, `llama-bpe` / `llama3` with `ignore_merges`,
`smollm`, `gpt-2`); any other name builds no tokenizer.

`NFKMLXLanguageBackend` renders a message request through the release's own template
(`releaseChatTemplate(inDirectory:)`, with `bos_token` and `eos_token` from `tokenizer_config.json`, or a
GGUF's `tokenizer.chat_template` with the markers its ids name) unless the options or the request choose
one; `NFKMLXGenerationParameterKey.chatTemplate` = `none` keeps the plain join. A raw prompt is read
verbatim. Until 2026-10-20 the backend took the release's template for tool requests only, so a hosted
instruct model answered a chat as one plain line, and a GGUF's never.

The special tokens are the union of `tokenizer.json`'s `added_tokens`, `tokenizer_config.json`'s
`added_tokens_decoder`, and `added_tokens.json`. `NFKMLXReleaseTokenizerTests` holds every shipped family
(Qwen3, Qwen3.5, gpt-oss, Mistral-Small 3, Pixtral, Granite 4.0, Nemotron-H, Granite Speech, Phi-4
multimodal, Mixtral, and Llama 3.2) to the `tokenizers` library's ids on nine strings that separate the
schemes: digit runs, contractions, whitespace runs, decomposed accents, case changes, code, and added
tokens written literally.

## Swift and Objective-C gotchas

Swift↔ObjC gotchas seen here: an `MLXArray` is not `Sendable`, so a backend hands its networks to the
generation task through an `@unchecked Sendable` holder rather than capturing them across an isolation
boundary; the `@unchecked Sendable` extensions on the ObjC value types carry `@retroactive`.

An array of a Core Foundation type in an `@objc` signature compiles in Swift and produces an invalid
header. `references: [CGImage]` builds cleanly; the generated `InferKitMLX-Swift.h` then declares
`NSArray<CGImageRef>`, which is not Objective-C, because `CGImageRef` is not an object type, and the
module's precompile fails. The Swift build is not the check for an `@objc` change; the generated
header is. A method that takes several images declares them `[Any]`, which bridges to `NSArray *`,
and reads each through `NFKMLXImageBridge.tensor(from:channels:colorSpace:)`, which already accepts a
`CGImage`, a `CVPixelBuffer`, or an `MTLTexture` as `Any`. An Objective-C caller passes `@[(__bridge id)image]`. A single
`CGImage` parameter is fine, since a lone `CGImageRef` is valid Objective-C
(`NFKMLXFlux2.cgImage(forPrompt:negativePrompt:references:width:height:seed:)`).
