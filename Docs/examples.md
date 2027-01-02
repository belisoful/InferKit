# InferKit examples

Complete examples for InferKit v0.1.0: the input/output modality matrix, every backend (local,
remote, Apple on-device, MLX), and each subsystem. Objective-C for the core, Swift for the companion
packages; the two interoperate through the same `NFKInferenceBackend` protocol.

See also the [inference guide](inference-guide.md) for the concepts behind these examples.

> The snippets here are mirrored by compiled example targets that `swift test` builds and runs so this
> document cannot silently drift: `InferKitExamples` ([`Examples/NFKExamples.m`](../Examples/NFKExamples.m))
> for the core, `InferKitMLXExamples` and `InferKitMLXObjCExamples` for MLX, and
> `InferKitFoundationModelsExamples` for Apple. **Changing an example in one place may require changing
> it in the other** — keep the doc snippet and its example method in sync.

## Contents

- [Setup](#setup)
- [The modality matrix](#the-modality-matrix)
- [The shared contract](#the-shared-contract)
- [Text → text](#text--text) — local, remote, Apple
- [Text → image and image → image](#text--image-and-image--image) — MLX Stable Diffusion
- [Image → image](#image--image) — bring-your-own MLX, Core ML
- [Image → image + mask](#image--image--mask) — matting
- [Image → 3D object](#image--3d-object) — TripoSR, Stable Fast 3D, SPAR3D, TRELLIS, Hi3DGen, TripoSG, `NFKMesh`, `NFKMeshMaterial`,
  `NFKMeshSimplifier`, `NFKGaussianSplats`, `NFKPointCloud`
- [Many tensors in and out](#many-tensors-in-and-out)
- [Diffusion: upscale, depth, inpaint](#diffusion-upscale-depth-inpaint) — bring-your-own MLX diffusion
- [Text → video](#text--video) — LTX-Video, LTX-2 (with its soundtrack), and Wan, staged
- [Structured output and tools](#structured-output-and-tools) — Apple
- [Models as tools](#models-as-tools) — one model calls another: `NFKBackendTool`, `NFKToolLoop`
- [Audio → text](#audio--text-transcription) — remote transcription (Whisper)
- [Text → audio](#text--audio-speech) — bring-your-own MLX speech
- [Loading a PyTorch checkpoint directly](#loading-a-pytorch-checkpoint-directly) — no Python toolchain
- [Model catalog](#model-catalog) — `NFKModelCatalog`: the models an app lists, downloads, and configures, and the plugins that add models (`NFKPluginRegistry`)
- [Choosing a backend at runtime](#choosing-a-backend-at-runtime)
- [Serving a model to other machines](#serving-a-model-to-other-machines) — `NFKInferenceServer`, found by address or Bonjour
- [Subsystems](#subsystems) — jobs, tokenizers, tensor conversion, Hugging Face hub, downloads with progress and removal, library and API version, conversion tool
- [Testing without weights](#testing-without-weights)

## Setup

Swift Package Manager:

```swift
.package(url: "https://github.com/belisoful/InferKit.git", from: "0.1.0")
```

Add `"InferKit"` to a target. The companions are separate packages in the same repository:
`InferKitMLX` (Apple Silicon, macOS 14 / iOS 17) and `InferKitFoundationModels` (macOS 26 / iOS 26).
CocoaPods installs the core with `pod 'InferKit'`; the companions are SwiftPM only.

## The modality matrix

InferKit's modalities are text, image, video, and audio (`NFKModality`). The shipped backends cover
the following cells; each links to its example.

| Input | Output | Backend(s) | Example |
| --- | --- | --- | --- |
| text | text | `NFKCoreMLLanguageBackend`, `NFKRemoteBackend`, `NFKFoundationModelsBackend` | [Text → text](#text--text) |
| text | structured | `NFKFoundationModelsBackend`, `NFKRemoteBackend` | [Structured output](#structured-output-and-tools) |
| text | image | `NFKMLXBackend` (text-to-image) | [Text → image](#text--image-and-image--image) |
| text + image | image | `NFKMLXBackend` (image-to-image) | [Image → image](#text--image-and-image--image) |
| image | image | `NFKMLXModuleBackend`, `NFKMLXRealESRGAN` (upscale), `NFKMLXDepthAnything` (depth), `NFKMLXStableNormal` (normals), `NFKMLXNAFNet` (restore), `NFKCoreMLBackend` | [Image → image](#image--image) |
| image (+ hint) | image + mask | `NFKMLXMattingBackend`, `NFKMLXU2Net` (bg removal), `NFKMLXSAM` (segment) | [Image → image + mask](#image--image--mask) |
| image | mesh | `NFKMLXTripoSR` (one image to a 3D object), `NFKMLXStableFast3D` (one image to a textured 3D object), `NFKMLXTrellisFactory` (one image or a prompt to a mesh and Gaussians), `NFKMLXHi3DGenFactory` (one image to a normal map and a mesh), `NFKMLXTripoSGFactory` (one image, or a scribble and a prompt, to a mesh) | [Image → 3D object](#image--3d-object) |
| image + mask | image | `NFKMLXLaMa` (inpaint) | [LaMa inpainting](#lama-inpainting-mtimlxlama-a-shipped-mlx-model) |
| image(s) | image(s) | `NFKMLXTensorBackend`, `NFKMLXRIFE` (frame interpolation), `NFKMLXRAFT` (optical flow) | [Many tensors](#many-tensors-in-and-out) |
| image (+ mask) | image | `NFKMLXDiffusionBackend` (upscale, depth, inpaint) | [Diffusion](#diffusion-upscale-depth-inpaint) |
| audio | text | `NFKRemoteTranscriptionBackend` (remote), `NFKMLXWhisper` (local) | [Audio → text](#audio--text-transcription) |
| text | text (translation) | `NFKMLXMarian`, `NFKMLXM2M100`, `NFKMLXNLLB`, `NFKMLXMADLAD`, `NFKMLXTranslateGemma`, `NFKMLXSeedX`, `NFKMLXHYMT` (local) | [Translation](#translation-nfkmlxmarian-nfkmlxm2m100-nfkmlxmadlad-swift-and-objective-c) |
| text | audio | `NFKMLXSpeechBackend` | [Text → audio](#text--audio-speech) |
| audio | audio(s) | `NFKMLXDemucsBackend` / `NFKMLXHTDemucsBackend` (stem separation) | [Audio → stems](#audio--stems-demucs) |
| any | unchanged | `NFKPassthroughBackend` | [Testing](#testing-without-weights) |

Audio uses `NFKModalityAudio` and `NFKAudioAsset` (under `NFKInputAudio` / `NFKOutputAudio`), with the
`sampleRate` / `channelCount` / `durationSeconds` parameters. `NFKAudioAsset` is a media file, like
the video asset, or samples held in memory. `NSData` under the audio key is always an encoded audio
file. Samples that have no file go under the key in one of two forms:

- An `NFKAudioAsset` built from 32-bit float samples, their rate, and their channel count. Every
  backend takes it: the on-device backends read the samples, and a hosted backend uploads them as a
  WAV file.
- An `AVAudioPCMBuffer` (float32, float64, int16, or int32, interleaved or planar), which the
  InferKitMLX audio backends and a live stream's unit take.

A backend reads either form as it reads the file of the same samples.

<!-- objc-check: given NSData *floatSamples = nil; -->
```objc
// 32-bit float samples in the host's byte order, interleaved frame by frame.
NFKAudioAsset *clip = [NFKAudioAsset audioAssetWithPCMData:floatSamples sampleRate:16000 channelCount:1];
NFKInferenceRequest *heard = [NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: clip }];

NSError *error = nil;
NSData *waveFile = [clip fileDataWithError:&error];    // the same clip as a WAV file's bytes
```

Video uses `NFKVideoAsset` under `NFKInputVideo` / `NFKOutputVideo`, with the `frameCount` /
`framesPerSecond` / `durationSeconds` / `motionScale` parameters. InferKitMLX's `NFKMLXVideoBackend`
produces it; see [Video](#video-clip--clip) below.

## The shared contract

Every backend consumes an `NFKInferenceRequest` and returns an `NFKInferenceResult`. Inference is
multi-second, so submit it as a job and keep it off the render thread.

```objc
#import <InferKit/InferKit.h>

NFKInferenceRequest *request =
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Explain diffraction in one sentence." }
                                parameters:@{ NFKParameterMaxTokens: @64 }
                            outputModality:NFKModalityText];

// Synchronous (already off the main thread):
NSError *error = nil;
NFKInferenceResult *result = [backend runInferenceForRequest:request error:&error];
NSString *text = result.text;                       // convenience for [result outputForKey:NFKOutputText]

// Or as a job, uniformly across sync and async backends:
NFKInferenceJob *job = NFKInferenceSubmit(backend, request, NULL);
job.progressHandler = ^(NFKInferenceJob *j) {
    NSString *partial = [j.partialResult outputForKey:NFKOutputText];   // streamed text, when supported
};
job.completionHandler = ^(NFKInferenceJob *j) {
    if (j.result) { /* j.result outputs */ } else { /* j.error */ }
};
// [job cancel];  // cooperative cancellation
```

For the keys with a single natural type there are typed convenience accessors — `result.text`,
`result.structured`, `request.prompt`, `request.negativePrompt`, `request.messages` — each returning
nil when the value is absent or the wrong type. Image, mask, and video values stay on `outputForKey:`
/ `inputForKey:` because the backend or caller chooses their representation (a `CVPixelBuffer`, a
texture, a `CGImage`).

### Freeing a model's memory

A backend that holds a model in memory can free it and keep its configuration. `unload` frees the
weights and caches, and the next run or `prepareWithError:` loads them again. `residentByteCount` is
what the loaded model holds, measured when it loaded, and `peakByteCount` is the most the load needed
at once. The functions below reach any backend: one without the members keeps its model, reports 0
bytes, and reads as loaded while it is ready.

```objc
NSInteger resident = NFKInferenceResidentByteCount(backend);   // 0 when the backend measures nothing
NSInteger peak = NFKInferencePeakByteCount(backend);           // what loading again costs at its peak

NFKInferenceUnload(backend);                    // frees the model now, or when its runs in flight end
BOOL loaded = NFKInferenceIsLoaded(backend);    // NO until a run or a prepare loads it again
NFKInferencePrepare(backend, &error);           // load ahead of the next run, off the main thread
```

## Text → text

The same request runs against a converted local model, a remote endpoint, or Apple's on-device
model — only the backend differs.

### Local, on device (`NFKCoreMLLanguageBackend`)

A model directory produced by [`Tools/inferkit-convert`](../Tools/inferkit-convert). macOS 15 / iOS 18.

```objc
NSURL *directory = [NSURL fileURLWithPath:@"…/qwen2.5-0.5b-instruct"];
NFKCoreMLLanguageBackend *backend = [NFKCoreMLLanguageBackend backendWithModelDirectoryURL:directory];
backend.computeUnits = MLComputeUnitsAll;                 // default; avoid CPUAndNeuralEngine for this graph
NSError *error = nil;
[backend prepareWithError:&error];                        // slow; do once, off the render thread

NSArray *messages = @[ @{ @"role": @"user", @"content": @"Name one color." } ];
NFKInferenceRequest *request =
    [NFKInferenceRequest requestWithInputs:@{ NFKInputMessages: messages }
                                parameters:@{ NFKParameterMaxTokens: @64, NFKParameterTemperature: @0 }
                            outputModality:NFKModalityText];
NSString *reply = [backend runInferenceForRequest:request error:&error].text;
// "One color is blue."
```

**Constraining its output.** The core carries the byte-level JSON and fixed-choice grammars
(`NFKJSONConstraint`, `NFKChoiceConstraint` over an `NFKTokenVocabulary`), and the backend masks its
logits with one before sampling when a request asks: `NFKParameterOutputFormat` (`"json"`,
`"json-object"`, `"json-array"`) or `NFKParameterChoices`. JSON that was asked for comes back parsed under
`NFKOutputStructured` beside the text. The same keys are honored by the MLX backend, so the request is
engine-agnostic; the schema grammar (`NFKMLXJSONSchemaConstraint`) is MLX-only.

```objc
NFKInferenceRequest *request =
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Describe Paris as JSON." }
                                parameters:@{ NFKParameterOutputFormat: @"json-object",
                                              NFKParameterMaxTokens: @96, NFKParameterTemperature: @0 }
                            outputModality:NFKModalityText];
NSDictionary *object = [backend runInferenceForRequest:request error:&error].structured;

// A classification: the answer is exactly one of the choices.
NFKInferenceRequest *pick =
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Is the sky blue? Answer yes or no." }
                                parameters:@{ NFKParameterChoices: @[ @"yes", @"no" ] }];

// The grammar can be inspected on its own, over any byte-level vocabulary:
NFKJSONConstraint *json = [[NFKJSONConstraint alloc] initWithVocabulary:vocabulary root:NFKJSONRootObject];
[json acceptsText:@"{\"city\": \"Par"];                     // YES: a prefix the grammar can complete
[json isCompleteText:@"{\"city\": \"Paris\"}"];             // YES
```

### Local, on device through MLX (`NFKMLXLanguageBackend`, Swift)

The dense decoder — Qwen3 and Llama are the same structure at different settings — reading a released
Hugging Face directory. The module's keys are the checkpoint's, so nothing is remapped.

```swift
let backend = try NFKMLXLanguage.backend(directoryURL: releaseDirectory)
let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "Explain diffraction in one sentence."])
let text = try backend.runInference(for: request).text
```

The Mamba-2 state-space decoder (Codestral-Mamba) loads the same way through
`NFKMLXMamba.backend(directoryURL:)` (`mambaBackendWithDirectoryURL:error:`); every layer is a selective
scan rather than attention, so it carries a fixed-size state, which the prompt fills and each new token
then advances; a follow-up turn continues a conversation's kept state. At float32 (29 GB)
it streams the blocks past the working set, as `backend(directoryURL:precision:residency:)` chooses.

The Granite 4.0-H hybrid decoder loads through `NFKMLXGraniteHybrid.backend(directoryURL:)`
(`graniteBackendWithDirectoryURL:error:`); most layers are the Mamba-2 scan and the few its
`layer_types` names are grouped-query attention, and it decodes through both layers' caches. The dense sizes carry a shared MLP and the MoE
sizes add a routed mixture of experts.

The Nemotron Nano 2 hybrid decoder loads through `NFKMLXNemotronH.backend(directoryURL:)`
(`nemotronBackendWithDirectoryURL:error:`); its layers interleave the Mamba-2 scan, a ReLU-squared
feed-forward, and grouped-query attention with no positional embedding, one mixer per block from the
release's `hybrid_override_pattern`, and it decodes and continues conversations as Codestral-Mamba does. Nemotron 3 Nano 4B shares the 9B's
vocabulary and drafts for it: each round the 4B proposes a few tokens and one pass of the 9B scores them.
Measured on the 9B streamed beside the 4B at 4 bits: its 16-token greedy reply in 8 passes of the 9B.

<!-- objc-check: given NSURL *draftDirectory; -->
```objc
id<NFKInferenceBackend> drafted = [NFKMLXNemotronH nemotronBackendWithDirectoryURL:releaseDirectory
                                                                 draftDirectoryURL:draftDirectory
                                                                         precision:NFKMLXWeightPrecisionCheckpoint
                                                                         residency:NFKMLXResidencyAutomatic
                                                                             error:&error];
```

The Qwen3.5 hybrid decoder (the Qwen3.5, 3.6, and 3.8 releases) loads through
`NFKMLXHybridLanguage.backend(directoryURL:)`, and Qwen3.8-Flash-Next, the Qwen4-Exp architecture,
through `NFKMLXQwen4Exp.backend(directoryURL:)`; from Objective-C both are `backendWithDirectoryURL:error:`.
Each returns an `NFKMLXDecoderBackend`. The decoder runs prefill-only, and a message list renders through
the release's own chat template before it is encoded:

```swift
let qwen = try NFKMLXHybridLanguage.backend(directoryURL: releaseDirectory)
let reply = try qwen.runInference(for: NFKInferenceRequest(
    inputs: [NFKInputMessages: [["role": "user", "content": "Explain diffraction in one sentence."]]])).text
```

`network(directoryURL:)` on either type returns the decoder alone, whose call maps token ids `[1, length]`
to logits `[1, length, vocabularySize]`.

A Qwen3.5 release that does not fit the working set (Qwen3.8 27B at bfloat16) streams the layers past
what fits on every pass, as `backend(directoryURL:precision:residency:)` chooses. Qwen3.5 2B, 4B, and 9B
share the vocabulary of every larger release and draft for it: each round the draft proposes a few tokens
and one pass of the larger release scores them. Measured on the 9B streamed beside the 2B at 4 bits: its
greedy reply in 4 rounds, 12 of 14 proposals kept.

<!-- objc-check: given NSURL *draftDirectory; -->
```objc
NFKMLXDecoderBackend *qwen = [NFKMLXHybridLanguage backendWithDirectoryURL:releaseDirectory
                                                         draftDirectoryURL:draftDirectory
                                                                 precision:NFKMLXWeightPrecisionCheckpoint
                                                                 residency:NFKMLXResidencyAutomatic error:&error];
NSLog(@"%ld layers streamed, drafted: %d", (long)qwen.streamedLayerCount, qwen.hasDraftModel);
```

Granite Speech 3.3-2b transcribes audio through `NFKMLXGraniteSpeech.backend(directoryURL:)`
(`graniteSpeechBackendWithDirectoryURL:error:`): a Conformer encoder and a BLIP-2 Q-former projector
turn the audio into embeddings that scatter into a dense Granite decoder's prompt. Pass the clip under
`NFKInputAudio` and an optional instruction under `NFKInputPrompt`; the transcript comes back under
`NFKOutputText`.

Voxtral-Mini 3B transcribes through `NFKMLXVoxtral.backend(directoryURL:)` (`voxtralBackendWithDirectoryURL:error:`): the Whisper encoder and a projector feed a Llama decoder. Pass the clip under `NFKInputAudio` and a language code (default `en`) under `NFKInputPrompt`; the transcript comes back under `NFKOutputText`.

Canary-1B-v2 transcribes and translates through `NFKMLXCanary.backend(directoryURL:)` (`backendWithDirectoryURL:error:`): the biased FastConformer encoder feeds a Transformer attention encoder-decoder. Pass the clip under `NFKInputAudio`, the spoken language under `NFKParameterSourceLanguage` (default `en`), and, to translate, the other under `NFKParameterTargetLanguage` (English on one side); the transcript or translation comes back under `NFKOutputText`. `NFKMLXCanary.supportedLanguages` lists the 25 codes.

Wav2Vec2 and HuBERT read the raw waveform through `NFKMLXWav2Vec2.backend(directoryURL:)` (`backendWithDirectoryURL:error:`), any size from a release directory. A CTC release (`facebook/wav2vec2-base-960h`, `-large-960h`, `facebook/hubert-large-ls960-ft`) returns the transcript under `NFKOutputText`; every release returns the mean of its frame features under `NFKOutputEmbedding`, the speech representation downstream classifiers read. W2V-BERT 2.0 (`NFKMLXWav2Vec2Bert.backend(directoryURL:)`) is the multilingual encoder behind Seamless; it reads the clip's filterbanks and returns the same embedding.

**Bounding the cache.** A key-value cache that keeps every position grows with the conversation, and
past a certain length that growth is what ends the run. `contextWindow` drops the oldest positions
instead:

```swift
var options = NFKMLXGenerationOptions()
options.maxTokens = 512
// Retain at most 4096 positions. Size it from what the machine can hold.
options.contextWindow = 4096
let backend = try NFKMLXLanguage.backend(directoryURL: releaseDirectory, options: options)
```

It is off by default, and turning it on is a decision rather than a tuning. While the conversation is
shorter than the window nothing has been dropped and the result is bit-identical; past the window the
model stops seeing its beginning. For a model whose attention is not natively windowed that is an
approximation, and it is the caller's to make.

`NFKMLXGPU.recommendedWorkingSetSize` is the budget to divide when choosing the number — Metal's own
recommendation, which sits well below the machine's physical memory.

**Quantizing the cache, chunking the prefill, applying a chat template.** Three more options, each off
by default so an existing caller is unchanged:

```swift
var options = NFKMLXGenerationOptions()
// Store the key-value cache 8-bit instead of a float per element, so a long conversation reaches
// further before the cache is the memory ceiling. Lossy but close; the group size divides the head
// dimension (64 or 128 divide by the default 64).
options.cacheQuantization = .init(bits: 8, groupSize: 64)
// Run a long prompt through the cache in slices, bounding the prefill's attention peak. Exact — each
// chunk attends to the same prefix a single pass would — so only the memory differs.
options.prefillChunkSize = 512
// Render a message list in the ChatML format an instruct release is trained on, with its own special
// tokens. A raw NFKInputPrompt is always used verbatim; a base model wants the default plain text.
options.chatTemplate = .chatML
let backend = try NFKMLXLanguage.backend(directoryURL: releaseDirectory, options: options)
```

**Rendering the release's own chat template.** `.chatML` approximates; the faithful path renders the
Jinja `chat_template` the release ships (from its `tokenizer_config.json`), so the model reads exactly
what it was trained on. `NFKMLXChatTemplateRenderer` is a compact Jinja interpreter held to
transformers' `apply_chat_template`, and it is pure Foundation — no runtime, no MLX:

```swift
// The template text comes from the release's tokenizer_config.json ("chat_template").
options.chatTemplate = .jinja(template: releaseTemplate, bosToken: "<|begin_of_text|>")

// Or render it directly, without a backend:
let prompt = try NFKMLXChatTemplateRenderer.render(
    releaseTemplate,
    messages: [["role": "system", "content": "You are terse."],
               ["role": "user", "content": "What is 2+2?"]],
    addGenerationPrompt: true)
```

**A reasoning model's chain, and what the turn cost.** A reasoning release writes its chain before its
answer. The backend splits the two, so `NFKOutputText` holds the answer alone and the chain rides under
`NFKOutputReasoning`. The markers come from the release's own template, which is also what takes
`NFKParameterReasoningEffort`:

```swift
var options = NFKMLXGenerationOptions()
// The template states the markers and takes the level, so it is what the backend renders with.
options.chatTemplate = .jinja(template: NFKMLXLanguage.chatTemplate(inDirectory: releaseDirectory)!)
let backend = try NFKMLXLanguage.backend(directoryURL: releaseDirectory, options: options)

let request = NFKInferenceRequest(
    inputs: [NFKInputMessages: [["role": "user", "content": "What is 2 + 2? Answer briefly."]]],
    parameters: [NFKParameterReasoningEffort: NFKReasoningEffortDeep])   // light, moderate, or deep
let result = try backend.runInference(for: request)

result.text                                       // "2 + 2 = 4."
result.output(forKey: NFKOutputReasoning)         // the chain, apart from the answer
result.output(forKey: NFKOutputUsage)             // ["inputTokens": 19, "cachedTokens": 0,
                                                  //  "outputTokens": 156, "reasoningTokens": 147]
```

Measured on the released Qwen3-0.6B. `NFKReasoningEffortLight` closes the block through the release's
own template, which took the same question to 8 output tokens and no chain. The level reaches the
model only through a Jinja template, so a request that names one without a template is refused. A
caller who renders its own prompt names the markers instead, through
`NFKMLXGenerationParameterKey.reasoningFormat` (`"think"`, `"harmony"`, or the markers themselves).
`NFKUsageCachedTokens` counts what a kept conversation's cache served, so it is above zero only on a
request that shares a prefix with a kept conversation.

**Refusing a release that will not fit.** The dense loader checks a release's weight bytes against the
memory budget before materializing any, so a load that would kill the process is an error instead:

```swift
// Throws "needs about N GiB resident, but the machine's working set is M GiB" rather than OOM-killing.
try NFKMLXReleaseWeights.verifyFits(inDirectory: releaseDirectory, precision: .checkpoint)
```

**Sizing it to the machine.** The window above is a number someone has to choose, and choosing it by
hand is a guess about a machine the author was not using. `NFKMLXModelSizing` derives it:

```swift
// Throws if the weights alone do not fit — no window helps then, and failing here beats failing
// at the load, where it is a process kill rather than an error.
let options = try NFKMLXModelSizing.options(for: configuration, requesting: 32_768,
                                            precision: .checkpoint)
// contextWindow is left unset when the requested length already fits.
let backend = try NFKMLXLanguage.backend(directoryURL: releaseDirectory, options: options)
```

The verdict on its own, for a report or a model picker:

```swift
let fit = NFKMLXModelSizing.fit(of: .qwen3_4B, tokens: 32_768, precision: .checkpoint)
print(fit.describedFit)
// "7.49 GB weights + 4.50 GB cache at 32768 tokens, against 13.41 GB — fits"
```

And what it could possibly decode at, which is bounded by memory traffic rather than by arithmetic:

```swift
let ceiling = NFKMLXModelSizing.decodeCeiling(for: .qwen3_4B, contextLength: 4096,
                                              precision: .checkpoint)   // ~35 tok/s on an M1 Max
// Inverted, it becomes a diagnostic: a rate above the ceiling means the model is not reading every
// parameter, which is what a sparse model doing its job looks like.
let reached = NFKMLXModelSizing.achievedFraction(tokensPerSecond: measured, for: .qwen3_4B)
```

The bandwidth is **measured**, not tabulated — no sysctl reports it, and a per-chip table would be
numbers copied from somewhere rather than a property of the machine running the code. The probe reads
a large array and times it; it is sized from the working-set budget because a small array measures
launch overhead instead (on an M1 Max: 40 GB/s at 16 MB, 158 at 256 MB, settling near 330 from 1 GB).

**Extended context.** A release that was trained short and extended long says so in its config's
`rope_scaling`, and `NFKMLXLanguage.configuration(fromHuggingFace:)` reads it — there is nothing to
switch on. `linear`, `yarn`, and `llama3` are implemented and measured against `transformers`' own
initializers. A kind that is not implemented throws rather than loading:

```swift
// Throws NFKMLXError.unsupportedConfiguration for `dynamic` or `longrope`.
let configuration = try NFKMLXLanguage.configuration(fromHuggingFace: configURL)
```

Refusing is the point. Those kinds compute different frequencies, and a model loaded under a rotary it
was not trained with runs perfectly well and produces fluent nonsense — there is no error to notice.

**Continuing a conversation without re-reading it.** A chat turn's prompt is the previous prompt plus
the reply plus the new message, and prefilling that prefix again is the largest cost in a
conversation. A prompt cache keeps the key-value rows between generations and rolls back to the
point where a new prompt diverges, so only the new tokens run through the model. The result is exact:

```swift
var options = NFKMLXGenerationOptions()
options.reusesPromptCache = true                       // the default: the backend keeps caches between requests
let backend = try NFKMLXLanguage.backend(directoryURL: releaseDirectory, options: options)

// Or hold one yourself, and persist a long system prompt's prefill for the next launch:
let cache = NFKMLXPromptCache(layerCount: net.configuration.layerCount)
let reply = net.generate(prompt: turn, options: options, promptCache: cache)
let next = net.generate(prompt: turn + reply + newMessage, options: options, promptCache: cache)
try cache.save(to: url)                                // NFKMLXPromptCache.load(from:) restores it

// Serving several chats, the backend keeps a cache for each conversation a request names:
let request = NFKInferenceRequest(inputs: [NFKInputMessages: messages],
                                  parameters: [NFKParameterConversationKey: "chat-7"])
(backend as? NFKMLXLanguageBackend)?.conversationCacheByteBudget = 4 << 30   // least recently used go first
```

**Speculative decoding.** A smaller release of the same family proposes a few tokens, the model
verifies them in one cached pass, and the rejected tail is rolled back. The output is the model's own
greedy run, token for token; above temperature 0 the standard rejection test keeps the distribution
the model's. Measured on Qwen3-1.7B drafted by 0.6B, both float32: 73% of proposals accepted and no
wall-clock gain, because a 28-layer step on this machine is bound by kernel launches rather than by
memory traffic, so the draft's step costs nearly what the target's does. The lever is real where a
decode step is bandwidth-bound: a large or quantized target and a draft with far fewer layers.

```swift
let backend = try NFKMLXLanguage.backend(directoryURL: qwen4B, draftDirectoryURL: qwen06B)
var options = NFKMLXGenerationOptions()
options.draftTokens = 4                                // proposals per round; 0 turns it off

// At the network level, with a report of what the draft achieved:
var report = NFKMLXSpeculativeReport()
let tokens = target.generate(prompt: prompt, options: options, draft: draft, report: &report)
print(report.acceptanceRate)
```

**A mixture of experts.** Qwen3-MoE, Qwen2-MoE, Mixtral, and gpt-oss are this decoder with a routed
feed-forward, and the same factory reads them: the config names the family, the loader stacks the
released per-expert tensors into one `[experts, out, in]` tensor per projection, and a step runs one
gathered matrix multiplication over the experts each token chose. Qwen2-MoE adds a shared expert every
token runs beside the routed ones, gated by a sigmoid; gpt-oss alternates sliding-window and full
attention, carries a learned sink per head, and runs fused clamped experts whose released MXFP4 blocks
stay packed. All four families match `transformers`' arithmetic layer by layer at a tiny configuration, and every one of Qwen3-30B-A3B's 18,867 released tensors is
accounted for by shape. Quantizing packs the stacked experts too. The released sizes need quantized
weights to fit a 32 GB machine.

```swift
let configuration = try NFKMLXLanguage.configuration(fromHuggingFace: configURL)   // Qwen3MoeForCausalLM
configuration.isMixtureOfExperts        // true; expertCount 128, activeExpertCount 8
let backend = try NFKMLXLanguage.backend(directoryURL: releaseDirectory)
```

**Paging a mixture's routed experts.** A token reaches a few of a mixture's experts, so most of what
a resident load holds is not read on any one step. `NFKMLXResidency.paged` leaves the routed experts
in the release and reads each one as the router reaches it, through a bounded cache of recently used
experts; every other tensor loads as usual. `.automatic`, the default, pages only where the release is
known not to fit the machine's working set whole. A paged model computes the resident model's logits
exactly, and runs slower by what each step reads from the release. The release directory stays in
place for the life of the backend. The same residency reaches Qwen3-MoE, Qwen2-MoE, Mixtral, gpt-oss
(bf16 or MXFP4), a quantized checkpoint this package saved, the Gemma 4 26B-A4B mixture, the Qwen3-VL
30B-A3B decoder, Qwen4-Exp, and Granite 4.0-H's mixture sizes. A dense release has nothing to page and loads resident.

```swift
let paged = try NFKMLXLanguage.backend(directoryURL: releaseDirectory, residency: .paged)
if let language = paged as? NFKMLXLanguageBackend, let store = language.expertStore {
    store.cacheByteBudget = 8 << 30          // what the cache may hold in materialized experts
    print(language.pagesExperts, store.mappedBytes, store.materializeCount, store.cacheHitCount)
}
```

```objc
id<NFKInferenceBackend> paged = [NFKMLXLanguage backendWithDirectoryURL:releaseDirectory
                                                              residency:NFKMLXResidencyPaged error:&error];
NFKMLXLanguageBackend *language = (NFKMLXLanguageBackend *)paged;
if (language.pagesExperts) {
    language.expertStore.cacheByteBudget = 8LL << 30;
    NSLog(@"%ld mapped bytes, %ld materialized", (long)language.expertStore.mappedBytes,
          (long)language.expertStore.materializeCount);
}
```

**Gemma 4's mixture.** The Gemma 4 26B-A4B release (`enable_moe_block`) is a different shape of
mixture: each layer keeps its dense feed-forward and adds a routed-expert branch beside it, and the two
are summed. `NFKMLXGemmaLanguage.configuration(fromHuggingFace:)` reads the flag from the release
directory and turns the branch on; the decoder matches `transformers`' own `Gemma4ForCausalLM` layer by
layer at a tiny configuration (logit cosine 0.9999999999996).

```swift
let gemma = try NFKMLXGemmaLanguage.configuration(fromHuggingFace: configURL)   // gemma4 + enable_moe_block
gemma.isMixtureOfExperts                 // true for the 26B-A4B, false for the dense E-series
```

**Gemma 3.** `NFKMLXGemma3` runs the Gemma 3 releases (270M to 27B, instruction-tuned, pretrained, and quantization-aware, and FunctionGemma) from their directories: the
decoder generates through a hybrid key-value cache (the full-attention layers keep everything, the
sliding-window layers keep the window), a message list is rendered through the release's own chat
template, a submitted job streams each token, and the multimodal 4B takes an image beside the text.
The same factory sits behind `NFKMLXGemmaLanguage.backend(directoryURL:)`, which reads the model
type and routes a Gemma 3 release here.

```swift
let backend = try NFKMLXGemma3.backend(directoryURL: releaseDirectory)      // unsloth/gemma-3-1b-it
let request = NFKInferenceRequest(inputs: [NFKInputMessages: [["role": "user", "content": "Name one colour of the rainbow."]]],
                                  parameters: [NFKParameterMaxTokens: 32, NFKParameterTemperature: 0])
let reply = try backend.runInference(for: request).text
```

```objc
id<NFKInferenceBackend> backend = [NFKMLXGemma3 backendWithDirectoryURL:releaseDirectory error:&error];
NFKInferenceRequest *request =
    [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)cgImage,       // the 4B only
                                              NFKInputMessages: @[ @{ @"role": @"user", @"content": @"Describe this image." } ] }
                                parameters:@{ NFKParameterMaxTokens: @64 }
                            outputModality:NFKModalityText];
NSString *answer = [backend runInferenceForRequest:request error:&error].text;
```

**ShieldGemma 2.** `NFKMLXShieldGemma2` judges an image against written safety policies through Gemma 3
4B: the release's three by default, a subset by name, or a consumer's own text. Each verdict is the
probability the image violates its policy.

```swift
let shield = try NFKMLXShieldGemma2Backend.backend(directoryURL: releaseDirectory)   // google/shieldgemma-2-4b-it
let request = NFKInferenceRequest(inputs: [NFKInputImage: cgImage],
                                  parameters: [NFKMLXShieldGemmaParameterKey.policies: ["violence"]])
let verdicts = try shield.runInference(for: request).output(forKey: NFKOutputClassifications) as? [NFKClassification]
```

```objc
id<NFKInferenceBackend> shield = [NFKMLXShieldGemma2 backendWithDirectoryURL:releaseDirectory error:&error];
NFKInferenceRequest *judged =
    [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)cgImage }
                                parameters:@{ NFKMLXShieldGemmaParameterKey.customPolicies:
                                                  @{ @"weapons": @"The image shall not show a weapon." } }
                            outputModality:NFKModalityText];
NSArray<NFKClassification *> *verdicts =
    [[shield runInferenceForRequest:judged error:&error] outputForKey:NFKOutputClassifications];
```

**T5Gemma 2.** `NFKMLXT5Gemma2` runs Gemma 3's encoder-decoder: the encoder reads the prompt and any
images, and the decoder writes the continuation. The releases are pretrained, so the prompt is text to
continue, not a chat.

```swift
let t5gemma = try NFKMLXT5Gemma2.backend(directoryURL: releaseDirectory)         // google/t5gemma-2-270m-270m
let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "<start_of_image> A photograph of", NFKInputImage: cgImage],
                                  parameters: [NFKParameterMaxTokens: 24, NFKParameterTemperature: 0])
let caption = try t5gemma.runInference(for: request).text
```

```objc
id<NFKInferenceBackend> t5gemma = [NFKMLXT5Gemma2 backendWithDirectoryURL:releaseDirectory error:&error];
NFKInferenceRequest *continued =
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"The capital of France is" }
                                parameters:@{ NFKParameterMaxTokens: @12 }
                            outputModality:NFKModalityText];
NSString *continuation = [t5gemma runInferenceForRequest:continued error:&error].text;
```

**Streaming a dense decoder larger than the working set.** A dense decoder computes every layer on
every token, so it has no experts to page. `NFKMLXResidency.streamed` holds the decoder layers that
fit the machine's working set and reads each of the others from the release in its turn, on every
pass, the next one read while the current one computes. `.automatic`, the default, streams only where
the release does not fit whole, so a release that loads today loads the same way. A streamed decoder
computes the held decoder's values exactly, and each pass costs a read of every layer it does not
hold: the 27B TranslateGemma streams about 40 GB a pass from a 2 GB/s drive. Gemma 3, TranslateGemma,
MADLAD-400, the dense decoders `NFKMLXLanguage` loads (Qwen3, Mistral Small), and the decoders of
Qwen3-VL and Pixtral stream; a streamed model runs and does not fine-tune or quantize at load. A
release loaded at `.checkpoint` streams its layers as stored, half what a pass reads at `.float32`
from a 16-bit release. MADLAD-400's T5 holds its
decoder's blocks first, since the decoder runs on every token and the encoder once per source; the 7B at
its released float32 (33 GB) streams under `.automatic`.

```swift
let madlad = try NFKMLXMADLAD.backend(directoryURL: releaseDirectory, half: false, residency: .automatic)
print((madlad as? NFKMLXTranslationBackend)?.streamedLayerCount ?? 0)   // blocks read in their turn
```

```objc
id<NFKInferenceBackend> madlad = [NFKMLXMADLAD backendWithDirectoryURL:releaseDirectory halfPrecision:NO
                                                             residency:NFKMLXResidencyAutomatic error:&error];
NSLog(@"%ld blocks streamed", (long)((NFKMLXTranslationBackend *)madlad).streamedLayerCount);
```

```swift
let big = try NFKMLXGemma3.backend(directoryURL: releaseDirectory, precision: .checkpoint, residency: .streamed)
if let gemma = big as? NFKMLXGemma3Backend {
    print(gemma.streamedLayerCount, gemma.streamedBytesPerPass)   // layers read per pass, and their bytes
}
```

```objc
id<NFKInferenceBackend> big = [NFKMLXGemma3 backendWithDirectoryURL:releaseDirectory
                                                          residency:NFKMLXResidencyStreamed error:&error];
NSLog(@"%ld layers streamed", (long)((NFKMLXGemma3Backend *)big).streamedLayerCount);
```

```swift
let qwen = try NFKMLXLanguage.backend(directoryURL: releaseDirectory, precision: .checkpoint, residency: .automatic)
print((qwen as? NFKMLXLanguageBackend)?.streamedLayerCount ?? 0)   // 0 where the release fits whole
```

```objc
id<NFKInferenceBackend> qwen = [NFKMLXLanguage backendWithDirectoryURL:releaseDirectory
                                                             precision:NFKMLXWeightPrecisionCheckpoint
                                                             residency:NFKMLXResidencyAutomatic error:&error];
NSLog(@"%ld layers streamed", (long)((NFKMLXLanguageBackend *)qwen).streamedLayerCount);
```

A smaller release of the same vocabulary held beside a streamed one cuts the passes: it drafts a few
tokens, one pass of the streamed decoder scores them all, and the leading ones it agrees with are kept.
At temperature 0 the output is the streamed decoder's own greedy output. The draft's decoder is held
alone at 4 bits (`draftBits`), since its precision moves how many proposals are kept and never the
output, and the release is planned against what the draft leaves of the working set. `NFKMLXGenerationParameterKey.draftTokens` sets the proposals
per round (4 by default; 0 decodes without the draft).

```swift
let drafted = try NFKMLXTranslateGemma.translator(directoryURL: translateGemma27B, draftDirectoryURL: translateGemma4B,
                                                  precision: .checkpoint, residency: .streamed)
let german = try drafted.translate("The quick brown fox.", from: "en", to: "de", decoding: drafted.defaultDecoding)
print(drafted.model.lastSpeculativeReport.acceptanceRate)
```

<!-- objc-check: given NSURL *draftDirectory; -->
```objc
id<NFKInferenceBackend> drafted = [NFKMLXGemma3 backendWithDirectoryURL:releaseDirectory
                                                      draftDirectoryURL:draftDirectory
                                                              precision:NFKMLXWeightPrecisionCheckpoint
                                                              residency:NFKMLXResidencyStreamed error:&error];
```

**Gemma 4 pictures and clips.** `NFKMLXGemmaLanguage.gemmaMultimodalBackend(directoryURL:)`
(`gemma4-multimodal`) reads pictures under `NFKInputImage` and `NFKInputImages` and a clip under
`NFKInputAudio` beside a prompt or a conversation. Each picture opens the user turn whose
`NFKMessageMetadataKey` `imageCount` names it, or the first user turn. `NFKMLXGenerationParameterKey.imageTokenBudget`
sets the most soft tokens each picture takes (70, 140, 280, 560, or 1120); a larger budget reads finer
detail and fills more of the context. Without it the budget is the release's own. MedGemma 2
(`google/medgemma-2-E4B-it`, `google/medgemma-2-26B-A4B-it`) loads through the same factory; its release
takes 1120 tokens per picture, and its card sends a CT or MRI volume as its slices at 70 or 140 each.

```swift
let gemma = try NFKMLXGemmaLanguage.gemmaMultimodalBackend(directoryURL: releaseDirectory)
let request = NFKInferenceRequest(inputs: [NFKInputImage: cgImage,
                                           NFKInputImages: [secondImage],
                                           NFKInputPrompt: "What differs between these pictures?"],
                                  parameters: [NFKMLXGenerationParameterKey.imageTokenBudget: 560,
                                               NFKParameterMaxTokens: 64])
let answer = try gemma.runInference(for: request).text
```

```objc
id<NFKInferenceBackend> gemma = [NFKMLXGemmaLanguage gemmaMultimodalBackendWithDirectoryURL:releaseDirectory
                                                                                  residency:NFKMLXResidencyAutomatic
                                                                                      error:&error];
NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{
    NFKInputImage: (__bridge id)cgImage,
    NFKInputImages: @[ (__bridge id)secondImage ],
    NFKInputPrompt: @"What differs between these pictures?"
} parameters:@{ NFKMLXGenerationParameterKey.imageTokenBudget: @560, NFKParameterMaxTokens: @64 }];
NSString *answer = [[gemma runInferenceForRequest:request error:&error] outputForKey:NFKOutputText];
```

**Gemma 3n.** `NFKMLXGemma3n` runs the tri-modal E2B and E4B releases: a picture through
MobileNetV5-300M, a clip through the Universal Speech Model Conformer, and the decoder over the fused
prompt. It is a separate architecture from Gemma 3 — AltUp's four parallel residual copies, the LAuReL
detour, per-layer embeddings, activation sparsity, and a trailing run of layers that computes no keys
or values — so it has its own factory rather than being routed through `NFKMLXGemmaLanguage`.

```swift
let gemma = try NFKMLXGemma3n.load(directoryURL: releaseDirectory)   // unsloth/gemma-3n-E2B-it
let answer = try gemma.answer(image: cgImage, question: "Describe this image.")

// Or through the contract, which also takes audio:
let backend = try NFKMLXGemma3n.backend(directoryURL: releaseDirectory)
let request = NFKInferenceRequest(inputs: [NFKInputAudio: clip,
                                           NFKInputPrompt: "Transcribe this."],
                                  parameters: [NFKParameterMaxTokens: 64])
let reply = try backend.runInference(for: request).text
```

```objc
NFKMLXGemma3n *gemma = [NFKMLXGemma3n gemma3nWithDirectoryURL:releaseDirectory error:&error];
NSString *answer = [gemma answerForImage:cgImage question:@"Describe this image." error:&error];
```

**DeepSeek V4.1 Flash.** `NFKMLXDeepSeek` runs the V4 and V4.1 decoders. Generation is incremental
through `NFKMLXDeepSeekCache`, which carries what a step cannot recompute: each layer's sliding
window, the compressed key-value its four source layers publish, the index keys those sources
publish, the group a compressor has pooled but not emitted, and the n-gram memory's id history. The
factory derives the collapsed token map that memory addresses through from the release's own
tokenizer. The same factories load the `-1017` and `-1214` snapshots. `NFKParameterReasoningEffort`
reaches the release template's thinking switch and effort, the reply's reasoning returns under
`NFKOutputReasoning`, and a tool request's DSML calls return under `NFKOutputToolCalls`.

A load computes in bf16, the dtype the release declares and its own inference code runs in, and
matches that code bit for bit. The release stores its weights fp8 and fp4, so a load needs two to four
times what the directory measures: V4.1 Flash is 510 GB stored and 1.39 TiB decoded to bf16. The
directory factory holds the release as an `NFKMLXResidency` says. Under the default `.automatic` a
release that fits loads resident, one that does not is paged, holding its experts stored where that fits
and mapping every paged group otherwise, and one that does not fit even mapped is refused before any
weight is read. `.resident` loads decoded or refuses.

```swift
let automatic = try NFKMLXDeepSeek.backend(directoryURL: releaseDirectory)
let decoded = try NFKMLXDeepSeek.backend(directoryURL: releaseDirectory, residency: .resident)
```

The `paging:` presets choose the groups explicitly.

`NFKMLXDeepSeekPaging` holds a group in the form the release stores it and decodes only what a step
reads: the routed experts an expert at a time as the router reaches them, and the n-gram tables a
row at a time as they are looked up. The release stores those tables with one scale per row per 32
channels precisely so a row can decode on its own.

```swift
let paged = try NFKMLXDeepSeek.backend(directoryURL: releaseDirectory, paging: .all)
```

`.mapped` and `.fullyMapped` go further: a mapped group is left in the release and only the bytes a
step reads are copied out, so its cost becomes the operating system's page cache. What the V4.1
Flash decoder allocates goes 1396.4 GiB resident, 475.5 with both groups held stored, 286.6 with the
n-gram tables mapped, and 17.7 GiB with every group mapped. The release has to stay where it was
loaded from, and a mapped decoder produces the same logits as a held one.

```swift
let mapped = try NFKMLXDeepSeek.backend(directoryURL: releaseDirectory, paging: .fullyMapped)
```

`quantizesActivations` adds the release's own activation rounding: activations and GEMM inputs
rounded where its inference code rounds them.
`computesInFloat32` opts out of bf16 for the float32 model the release's arithmetic approximates,
at twice the bytes a step reads (a fully mapped decoder goes from 17.7 GiB to 32.7).

```swift
let served = try NFKMLXDeepSeek.backend(directoryURL: releaseDirectory, paging: .fullyMapped,
                                        quantizesActivations: true)
let wide = try NFKMLXDeepSeek.backend(directoryURL: releaseDirectory, paging: .fullyMapped,
                                      computesInFloat32: true)
```

A long prompt prefills in chunks through the same cache, which bounds the peak by the chunk rather
than by the prompt, and a release carrying an image tower answers about a picture.

```swift
let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "What is in this picture?",
                                           NFKInputImage: photograph],
                                  parameters: [NFKMLXGenerationParameterKey.prefillChunkSize: 512])
let answer = try paged.runInference(for: request).output(forKey: NFKOutputText)
```

```swift
let backend = try NFKMLXDeepSeek.backend(directoryURL: releaseDirectory)
let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "Explain latent attention in one sentence."],
                                  parameters: [NFKParameterMaxTokens: 64])
let text = try backend.runInference(for: request).text

// What a load would need, without reading the release:
let bytes = NFKMLXDeepSeek.residentBytes(for: .v41Flash)
try NFKMLXDeepSeek.verifyFits(.v41Flash)               // throws, naming the shortfall
```

```objc
id<NFKInferenceBackend> deepSeek =
	[NFKMLXDeepSeek deepSeekBackendWithDirectoryURL:releaseDirectory error:&error];
id<NFKInferenceBackend> decoded =
	[NFKMLXDeepSeek deepSeekBackendWithDirectoryURL:releaseDirectory residency:NFKMLXResidencyResident error:&error];

// Every load choice sits on one options object; a paging preset overrides its residency.
NFKMLXDeepSeekLoadOptions *options = [NFKMLXDeepSeekLoadOptions new];
options.paging = NFKMLXDeepSeekPagingModeFullyMapped;
options.quantizesActivations = YES;
id<NFKInferenceBackend> served =
	[NFKMLXDeepSeek deepSeekBackendWithDirectoryURL:releaseDirectory options:options error:&error];
```

**Constraining the output.** A grammar mask over the logits admits only the tokens that keep the
output inside the grammar, so structured output needs no model change and no retry. JSON syntax and
a fixed set of choices ship; a custom constraint adopts `NFKMLXTokenConstraint`. The mask is applied
before temperature and nucleus filtering, so sampling stays inside the grammar too.

```swift
var options = NFKMLXGenerationOptions()
options.jsonOutput = true                              // well-formed JSON, ended when it closes
options.jsonRoot = .object                             // an object rather than an array
// options.choices = ["yes", "no", "unsure"]           // exactly one of these

// A JSON Schema guarantees the keys, the types, the enumerations, and the array bounds as well:
options.jsonSchema = try NFKMLXJSONSchema(jsonText: """
    {"type": "object",
     "properties": {"city": {"type": "string"}, "population": {"type": "integer"},
                    "mood": {"enum": ["sunny", "rainy"]}},
     "required": ["city", "population"], "additionalProperties": false}
    """)

// Or build one against the release's own token bytes:
let vocabulary = NFKMLXVocabulary(tokenizer: tokenizer, size: configuration.vocabularySize)
options.constraint = NFKMLXJSONConstraint(vocabulary: vocabulary, root: .object)
```

Through a request, the schema is the core's own `NFKParameterJSONSchema` (a dictionary, the key the
remote backends read too), so the same request runs against a hosted provider or the on-device model;
the reply comes back parsed under `NFKOutputStructured` beside the text. A schema the grammar cannot
enforce (`allOf`, `not`, a `required` name not under `properties`) is an error, not an unconstrained run.

Two things the grammar cannot do for the model. JSON admits unbounded whitespace, and a model whose
preferred next token is forbidden takes the whitespace it is offered indefinitely, so the grammar
caps a whitespace run (eight bytes by default). And a thinking model opens with a `<think>` block the
grammar forbids; the prompt closes that block itself (`<think>\n\n</think>\n\n` after the assistant
marker, as Qwen3's own template does for its no-think mode) so the answer starts at the document.

### Text embeddings (`NFKMLXQwen3Embedding`)

The decoder read one layer earlier is a text embedder: the post-final-norm hidden states are pooled to
one vector per text and L2-normalized, so a dot product between two embeddings is their cosine
similarity. Qwen3-Embedding-0.6B is the Qwen3-0.6B backbone this package already runs, pooled at the
last token over an appended `<|endoftext|>`. A query carries a one-sentence task instruction and a
document carries none; the two are asymmetric on purpose.

```objc
id<NFKInferenceBackend> embedder =
    [NFKMLXQwen3Embedding backendWithDirectoryURL:releaseDirectory error:&error];

NSString *query = [NFKMLXQwen3Embedding instructWithTask:@"Retrieve passages that answer the query"
                                                   query:@"What is the capital of France?"];
NFKInferenceResult *result =
    [embedder runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: query }]
                               error:&error];
NSArray<NSNumber *> *embedding = result.embedding;                 // 1024 floats, unit length
```

`backendWithDirectoryURL:outputDimensions:error:` truncates each embedding to a smaller Matryoshka
width before normalizing, trading accuracy for storage with no second model. A request sets the width
for itself under `NFKParameterEmbeddingDimensions` (the OpenAI `dimensions` field), which is how a
catalog-built or server-hosted embedder takes it. A Swift caller that has
token ids already reads them straight through `embedding(forTokens:)`; the request path needs the
tokenizer the backend was built with.

Reference parity against the model card's own transformers recipe on the released 0.6B weights: query
embedding cosine 0.99999999999, document 0.99999999999, and the retrieval score reproduced to 1e-6 end
to end.

**A second embedder, a second architecture.** `NFKMLXEmbeddingGemma` is EmbeddingGemma-300M: the
bidirectional Gemma 3 encoder (no causal mask, sandwich normalization, dual RoPE), mean-pooled over
every token, run through a Dense bottleneck (768 → 3072 → 768), and L2-normalized. It reads Gemma's
`tokenizer.json` directly, so the text path needs no conversion.

```objc
id<NFKInferenceBackend> embedder =
    [NFKMLXEmbeddingGemma backendWithDirectoryURL:releaseDirectory error:&error];       // unsloth mirror
NSString *query = [NFKMLXEmbeddingGemma query:@"What is the capital of France?"];       // task prompt
NSArray<NSNumber *> *embedding =
    [embedder runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: query }]
                               error:&error].embedding;                                  // 768 floats
```

The backbone is Gemma 3 (`gemma3_text`), not the causal Gemma 4 the language model runs; the two
differ in their normalization, rotary, and per-layer embeddings, so the encoder is its own
implementation. Reference parity against the sentence-transformers pipeline on the released 300M
weights: every one of the 24 layers exact, query and document embedding cosine 0.99999999999, and the
Gemma byte-fallback BPE tokenizer reproduces the reference's ids token for token.

### Reranking (`NFKMLXModernBERTReranker`)

An embedder scores a query and a document independently; a **cross-encoder** reads the pair together —
`[CLS] query [SEP] document [SEP]` — through one bidirectional pass and predicts a single relevance
score, which is more accurate and is what reorders an embedder's shortlist. `NFKMLXModernBERTReranker`
is the released `gte-reranker-modernbert-base`.

```objc
NFKMLXModernBERTReranker *reranker =
    [NFKMLXModernBERTReranker rerankerWithDirectoryURL:releaseDirectory error:&error];
NSArray<NSNumber *> *order =                                    // documents, most relevant first
    [reranker rankedIndicesForQuery:@"What is the capital of France?"
                          documents:@[ @"The Great Barrier Reef is off Australia.",
                                       @"Paris is the capital of France." ]];   // → [1, 0]
double score = [reranker scoreForQuery:@"What is the capital of France?"
                              document:@"Paris is the capital of France."];      // a relevance logit
```

ModernBERT is a modernized BERT encoder: rotary position embeddings (a global base every third layer, a
smaller local base with a 128-token sliding window elsewhere), a GeGLU feed-forward, LayerNorm without
biases, and no absolute position embeddings. Reference parity against transformers' own
`ModernBertForSequenceClassification` on the released weights: every one of the 22 layers exact, and both
the relevant and irrelevant scores reproduced to within 5e-3. The tokenizer is GPT-2-family byte-level
BPE, read from the release's `tokenizer.json`.

### Typed decisions on device (`NFKMLXLaya`)

Laya (`convaiinnovations/laya`, Apache-2.0) is the open reproduction of TypeSafe's Jev: it answers the
same three question types about a state in one bidirectional pass, without generating text. It takes the
same `NFKDecisionQuestion`s and returns the same `NFKDecisionAnswer`s as `NFKTypeSafeBackend`, so a
feature written against the hosted model runs on device by swapping the object. Every option is scored
at its own mask token; a softmax over the question's markers is the answer distribution.

```objc
NFKMLXLaya *laya = [NFKMLXLaya layaWithDirectoryURL:releaseDirectory error:&error];   // the root, typed-decisions, or multilingual folder
NSDictionary<NSString *, NFKDecisionAnswer *> *answers =
    [laya answersForState:@"Help! My payouts have been failing for 3 days."
                questions:@{ @"department": [NFKDecisionQuestion choiceQuestionWithInstructions:@"Which team should handle this?"
                                                                                       options:@[ @"billing", @"technical", @"sales" ]],
                             @"urgent":     [NFKDecisionQuestion noulQuestionWithInstructions:@"The customer needs an answer today."] }];
answers[@"department"].choice;          // "technical"
answers[@"urgent"].probability;         // 0.9

// The same through the contract, the request NFKTypeSafeBackend reads:
NFKMLXLayaBackend *backend = [NFKMLXLaya backendWithDirectoryURL:releaseDirectory error:&error];
NFKInferenceResult *decided = [backend runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputState: record, NFKInputQuestions: questions }] error:&error];
decided.answers[@"urgent"].probability;
```

```swift
let laya = try NFKMLXLaya.laya(directoryURL: releaseDirectory)
let answers = laya.decide(state: "Help! My payouts have been failing for 3 days.", questions: [
    "department": .choiceQuestion(withInstructions: "Which team should handle this?", options: ["billing", "technical", "sales"]),
    "urgent": .noulQuestion(withInstructions: "The customer needs an answer today."),
])
```

The network is the ModernBERT encoder plus a decision head: a question-type embedding, two pre-norm
transformer layers, a scorer read at each marker, and an act-or-escalate head whose probability rides
under `raw["rl_agent"]["act_probability"]`. Three variants ship: the root (ModernBERT-large, 421M),
`typed-decisions` (the same geometry fine-tuned on that benchmark), and `multilingual` (mmBERT-base
with Gemma's tokenizer, 100-plus languages). Reference parity against the release's own inference code
on all three: the prompt token for token, the raw logits, the calibrated probabilities, and the act
probability. The release's README says the base checkpoints sit near chance on a new decision task
and that the capability comes from fine-tuning, which is the recipe under "Customizing a model".

#### Downloading and setting up Laya

The weights are on Hugging Face as `convaiinnovations/laya` (Apache-2.0, ungated, no token). Each
variant is five files in its own folder; `NFKMLXLayaVariant` names the three, and one call downloads a
variant into the `NFKHFHub` cache and builds it. A cached file is read from disk, so later launches make
no network request.

| Variant | Folder | Download | Memory once loaded |
| --- | --- | --- | --- |
| `NFKMLXLayaVariantRoot` | repository root | 846 MB | about 1.7 GB |
| `NFKMLXLayaVariantTypedDecisions` | `typed-decisions/` | 846 MB | about 1.7 GB |
| `NFKMLXLayaVariantMultilingual` | `multilingual/` | 678 MB | about 1.3 GB |

```objc
// Blocks on the network and the load: call it off the main thread.
NFKMLXLaya *laya = [NFKMLXLaya layaWithVariant:NFKMLXLayaVariantTypedDecisions
                                      revision:NFKMLXLaya.measuredRevision   // the commit parity was measured at
                             cacheDirectoryURL:nil                          // Application Support/InferKit/models
                                         error:&error];

// Or on a background queue, delivered to the handler there:
[NFKMLXLaya backendWithVariant:NFKMLXLayaVariantMultilingual revision:NFKMLXLaya.measuredRevision
             cacheDirectoryURL:nil completionHandler:^(NFKMLXLayaBackend *backend, NSError *error) { /* keep it */ }];
```

```swift
let laya = try NFKMLXLaya.laya(variant: .typedDecisions, revision: NFKMLXLaya.measuredRevision,
                               cacheDirectoryURL: nil)

// Fetch now, build later (an onboarding download); the folder holds the five files.
let folder = try NFKMLXLaya.download(variant: .root, revision: NFKMLXLaya.measuredRevision, cacheDirectoryURL: nil)
let later = try NFKMLXLaya.laya(directoryURL: folder)

// Keep the release through a cache size limit; eviction removes a whole repo revision at once.
try NFKHFHub(cacheDirectoryURL: NFKHFHub.defaultCacheDirectoryURL())
    .pinCachedRepo(NFKMLXLaya.repository, revision: NFKMLXLaya.measuredRevision)
```

A nil revision caches `main` and never re-checks it, so pin `measuredRevision` when two devices must
answer identically. The cache folder is excluded from backup by default. An app that bundles the
release skips the download and passes the variant folder to `laya(directoryURL:)`. The weights load at
float32, twice their download size, and the factory refuses a release the machine cannot hold. The
DocC article for `NFKMLXLaya` covers the cache, sandboxed folders, and the tuned-weights reload.

### Community Jev reproductions (`NFKMLXOpenJevDeBERTa`, `NFKMLXOpenJev`)

Two more open reproductions of Jev take the same `NFKDecisionQuestion`s and return the same
`NFKDecisionAnswer`s as Laya and `NFKTypeSafeBackend`. Each is a different design, so the choice is a
trade between cost and how each question is read:

| Model | Design | Download | A question costs |
| --- | --- | --- | --- |
| `NFKMLXOpenJevDeBERTa` (`com-kotobalabs/open-jev-deberta-v3-large`, Apache-2.0) | DeBERTa-v3-large reads the state and every question in one pass; a head scores each option from the mean of its text and its question's text | 1.76 GB | a share of one 512-token pass |
| `NFKMLXOpenJev`, `.twoB` (`ZefanCai/Open-Jev-2B`) | a LoRA adapter on Qwen3.5-2B scores each candidate as its own Yes/No prompt | 10 MB adapter + the 4.6 GB base | one prompt per option |
| `NFKMLXOpenJev`, `.nineB` (`ZefanCai/Open-Jev-9B`) | the same recipe on Qwen3.5-9B | 24 MB adapter + the 19.3 GB base | one prompt per option |
| `NFKMLXOpenJev`, `.twentySevenB` (`ZefanCai/Open-Jev-27B-v1.1`) | the same recipe on Qwen3.8-27B | 62 MB adapter + the base, about 54 GB | one prompt per option |

```objc
// One DeBERTa pass answers every question; the list form keeps your order, which the model reads by.
NFKMLXOpenJevDeBERTa *deberta = [NFKMLXOpenJevDeBERTa openJevWithRevision:NFKMLXOpenJevDeBERTa.measuredRevision
                                                         cacheDirectoryURL:nil error:&error];
NSArray<NFKDecisionAnswer *> *ordered = [deberta answersForState:@"I was charged twice." questionList:questions error:&error];

// Open-Jev downloads the adapter and the Qwen3.5 base revision the adapter names.
NFKMLXOpenJev *openJev = [NFKMLXOpenJev openJevWithVariant:NFKMLXOpenJevVariantTwoB revision:nil
                                         cacheDirectoryURL:nil error:&error];
NSDictionary<NSString *, NFKDecisionAnswer *> *answers =
    [openJev answersForState:record questions:@{ @"intent": intent, @"refund": refund } error:&error];
```

```swift
let deberta = try NFKMLXOpenJevDeBERTa.openJev(revision: NFKMLXOpenJevDeBERTa.measuredRevision, cacheDirectoryURL: nil)
let ordered = try deberta.decide(state: "I was charged twice.", questions: [intent, refund])

let openJev = try NFKMLXOpenJev.openJev(variant: .twoB, revision: nil, cacheDirectoryURL: nil)
let backend = openJev.makeBackend()        // NFKInputState + NFKInputQuestions in, NFKOutputAnswers out
```

Both download through the `NFKHFHub` cache the way Laya does, and both build from local folders too:
`openJev(directoryURL:)` for the DeBERTa release, `openJev(checkpointDirectoryURL:baseDirectoryURL:)`
for an Open-Jev `package/checkpoint` folder and its base. Open-Jev loads the base at its own bfloat16 by
default; `precision: .float32` doubles the memory and is what a fine-tune needs. A base that does not fit
the working set (the 27B's, about 52 GB) streams the decoder layers past what fits on every pass, its
adapter and head held; `residency:` on `openJev` and `backend` chooses (`.automatic` by default).

```objc
NFKMLXDecisionBackend *jev = [NFKMLXOpenJev backendWithVariant:NFKMLXOpenJevVariantTwentySevenB revision:nil
                                             cacheDirectoryURL:nil precision:NFKMLXWeightPrecisionCheckpoint
                                                     residency:NFKMLXResidencyAutomatic error:&error];
```

- **open-jev-deberta** refuses questions that cannot fit in 512 tokens beside the state, and cuts the
  state to 256 tokens or to whatever room the questions leave. The confidence is the largest
  probability, at the release's fitted temperature of 1.05.
- **Open-Jev** refuses a candidate prompt longer than 4,096 tokens rather than truncating it. A noul
  takes both meanings or neither. The confidence follows the loader's formulas: a choice's is how far
  its top probability sits above uniform, a score's is how concentrated it is around its mode.
- A described option reads as `name: description` in both, as in Laya.

Reference parity against each release's own code: open-jev-deberta through its bundled
`typed_decisions` package (every encoder layer, the logits, the answers, a padded batch), and
Open-Jev-2B through the loader's `DecisionModel` at float32 (every candidate's tokens, every hidden
state of the adapted text model, the logits, the answers). The 9B release does not fit at float32 on a
32 GB machine, so it is compared at bfloat16 against the loader at bfloat16: the same decisions, with
probabilities within 0.004.

### pplx-decider (`NFKMLXPplxDecider`)

Perplexity's open-weight decision models take the same `NFKDecisionQuestion`s and return the same
`NFKDecisionAnswer`s. A fine-tuned Qwen3.5-architecture text model reads the state and every question in
one sequence, and a readout scores each question's options at the question's own marker:

| Release | Base | Download | Memory here |
| --- | --- | --- | --- |
| `.flash` (`perplexity-ai/pplx-decider-flash-v1.2`, Apache-2.0) | Qwen3.5-4B | 9.1 GB | the published bfloat16, or float32 at twice that |
| `.twentySevenB` (`perplexity-ai/pplx-decider-v1.2`, Apache-2.0) | Qwen3.8-27B | 52.2 GB | packed to 4 bits as it loads, about 15 GB |

```objc
// One pass answers every question; the questions are numbered in sorted identifier order.
NFKMLXPplxDecider *decider = [NFKMLXPplxDecider deciderWithVariant:NFKMLXPplxDeciderVariantFlash revision:nil
                                                 cacheDirectoryURL:nil quantizationBits:0 error:&error];
NSDictionary<NSString *, NFKDecisionAnswer *> *answers =
    [decider answersForState:record questions:@{ @"intent": intent, @"refund": refund } error:&error];

// The 27B release packs its decoder to 4 bits as it loads.
NFKMLXPplxDecider *large = [NFKMLXPplxDecider deciderWithVariant:NFKMLXPplxDeciderVariantTwentySevenB revision:nil
                                               cacheDirectoryURL:nil quantizationBits:4 error:&error];
```

```swift
let decider = try NFKMLXPplxDecider.decider(variant: .flash, revision: nil, cacheDirectoryURL: nil, quantizationBits: 0)
let answers = try decider.answers(state: record, questions: ["intent": intent, "refund": refund])
let backend = decider.makeBackend()        // NFKInputState + NFKInputQuestions in, NFKOutputAnswers out
```

- The questions of a request see each other. The release recommends grouping related questions (facets
  of one decision) and sending independent candidates, such as documents to rank, as separate requests.
- A choice takes 1 to 255 options, shown under the codes `A` … `Z`, `AA` …; a score takes 2 to 255 levels;
  a noul's meanings default to "No / false" and "Yes / true" apart. A question without instructions reads
  "Choose the best matching option."
- Special tokens in the state and the questions are escaped with full-width brackets, so user text cannot
  write a marker or a chat turn.
- A request longer than `maxLength` (262,144 tokens, the backbone's limit) splits its questions in
  halves, each half with the whole state; the release trained on sequences up to about 32k tokens.
- `temperature` defaults to the saved calibration (1.554 for Flash, 1.382 for the 27B).
- Images are not read: the release's vision tower is not ported.

Reference parity against the release's own `pplx_decider` package on the CPU at float32: the prompt token
for token, every hidden state, the readouts, the logits, and the answers, on a tiny checkpoint and on the
Flash release; Flash at its published bfloat16 is held to the release's own bfloat16 run layer by layer. The
27B release, packed to 4 bits, decides every question as the reference's float32 run
does, with probabilities within 0.076.

### Time-series forecasting (`NFKMLXChronos`)

Chronos-Bolt reads a numeric context window and forecasts a horizon as quantiles (0.1 … 0.9), so the
median row is the point forecast and the outer rows form a prediction interval. It is an object, not a
backend — a numeric series has no core input key.

```swift
let chronos = try NFKMLXChronos.chronos(weightsURL: weightsURL)    // amazon/chronos-bolt-base
let rows = chronos.forecast(context: history, horizon: 64)          // [9 quantiles][64 steps]
let median = rows[4]                                                // the 0.5-quantile point forecast
```

Chronos-Bolt is a patched T5 encoder-decoder: it standardizes the series, splits it into 16-sample
patches, runs the encoder and a single-token decoder, and maps that vector to `quantiles × horizon`.
Reference parity against the `chronos` package's own `ChronosBoltPipeline`: every seam ~1.0 and all nine
quantile rows matching.

### Time-series forecasting with TimesFM (`NFKMLXTimesFM`)

TimesFM 2.5 is Google's decoder-only forecaster. It reads up to 16,384 steps, forecasts 128 at a time, and
continues autoregressively past that; its quantile head spans 1,024 steps.

```swift
let timesFM = try NFKMLXTimesFM.timesFM(directoryURL: release)         // google/timesfm-2.5-200m-pytorch
let forecast = try timesFM.forecast(context: history, horizon: 300)
let median = forecast.pointForecast                                    // [NSNumber], 300 steps
let interval = (forecast.quantileForecasts[0], forecast.quantileForecasts[8])   // 0.1 and 0.9
```

The options are the official forecasting flags, the release card's settings by default:
`NFKMLXTimesFMForecastOptions` holds the context length (1,024), global normalization, flip invariance,
the continuous quantile head, quantile-crossing repair, and nonnegativity for a nonnegative series. From
Objective-C, `-forecastForContext:horizon:options:error:` takes the same options. NaN gaps are filled by
linear interpolation, as the reference fills them. Reference parity against the official
`google-research/timesfm` package: ten forecasts under both flag settings within 1.6e-6 of the reference.

### Multimodal retrieval (`NFKMLXQwen3VLEmbedder`, `NFKMLXQwen3VLReranker`)

The two embedders above read text. `NFKMLXQwen3VLEmbedder` is the released `Qwen3-VL-Embedding-2B`,
which embeds a text, an image, or both into one space, so a text query retrieves an image and an image
query retrieves a document. `NFKMLXQwen3VLReranker` is `Qwen3-VL-Reranker-2B`, the cross-encoder over
the same backbone. An instruction conditions both.

```objc
NFKMLXQwen3VLEmbedder *embedder =
    [NFKMLXQwen3VLEmbedder embedderWithDirectoryURL:releaseDirectory error:&error];
NSArray<NSNumber *> *query = [embedder embeddingForText:@"a red bicycle leaning on a wall"];
NSArray<NSNumber *> *picture = [embedder embeddingForImage:cgImage text:@"" instruction:@""];
// Both are L2-normalized, so their dot product is a cosine similarity.

NFKMLXQwen3VLReranker *reranker =
    [NFKMLXQwen3VLReranker rerankerWithDirectoryURL:rerankerDirectory error:&error];
NSArray<NSNumber *> *order =                                    // documents, most relevant first
    [reranker rankedIndicesForQuery:@"How tall is the Eiffel Tower?"
                          documents:@[ @"Sourdough needs a starter kept at room temperature.",
                                       @"The Eiffel Tower stands 330 metres tall." ]];   // → [1, 0]
```

The embedder pools the last position of the prompt and normalizes it; the reranker reads the same
position through the output projection and takes the difference between the "yes" and "no" logits
through a sigmoid, which is a relevance between 0 and 1. The pooled position differs between the two
releases because their tokenizer files differ: the embedding release appends `<|endoftext|>` to every
encoding and the reranker release does not. Reference parity against each release's own script on the
released 2B weights: the prompts tokenize to the reference's ids exactly, the text embedding cosine is
0.9999999999866735, the image embedding 0.9999999999310225, and the reranker's scores agree to 2.4e-6.

### Vision-language (`NFKMLXSmolVLM`)

SmolVLM2-500M answers a question about an image. A SigLIP vision encoder turns each tile into patch
features, a pixel-shuffle connector projects them to the decoder width, and a Llama decoder reads the
text with the projected vision tokens spliced in at the image-token positions.

```objc
NFKMLXSmolVLM *model = [NFKMLXSmolVLM smolVLMWithDirectoryURL:releaseDirectory error:&error];
NSString *answer = [model answerForImage:cgImage question:@"What is in this image?"];   // a caption
```

The prompt expansion (`User:` + the tiled `<image>` structure + the question) is token-exact against the
processor, and the network is at reference parity against transformers'
`SmolVLMForConditionalGeneration`: the vision encoder, the connector, and the fused decoder logits are
exact, and the greedy continuation matches token for token. The image processor is CoreGraphics-based, so
a caption is not token-identical to the reference's PIL pipeline; it is coherent and accurate.

### Vision-language (`NFKMLXPixtral`)

Pixtral 12B answers a question about an image. A from-scratch 2D-rotary vision tower reads the picture at
its native aspect ratio, a two-layer GELU connector projects the patch features to the decoder width, and
a Mistral-Nemo decoder reads the text with the projected vision tokens spliced in at the `[IMG]`
positions.

```objc
NFKMLXPixtral *model = [NFKMLXPixtral modelWithDirectoryURL:releaseDirectory error:&error];   // mistral-experimental/pixtral-12b
NSString *answer = [model answerForImage:cgImage question:@"Describe this image in detail." maxTokens:64
                                    error:&error];
```

The vision tower and connector are at reference parity against transformers'
`LlavaForConditionalGeneration` (patch embedding, ln_pre, blocks, and connector measured in float32), and
the whole fused pipeline matches a tiny float32 oracle with the reference's argmax at every position. The
image processor is CoreGraphics-based, so a caption is not token-identical to the reference's PIL
pipeline; it is coherent and accurate.

Behind the InferKit contract (`inferenceBackend()`, or `backendWithDirectoryURL:error:`), Pixtral, Qwen3-VL, and
SmolVLM2 take a prompt or a conversation under `NFKInputMessages` with its images under `NFKInputImage` and
`NFKInputImages`, and keep each conversation's cache: a follow-up turn, or a new question about the same image,
prefills only what it adds.

### Unified vision (`NFKMLXFlorence2`)

Florence-2 (base or large, whichever release directory it is given) reads one image and a task token and writes text: a caption, detected objects, or
grounded regions. A DaViT vision tower (windowed spatial attention paired with grouped channel attention
in every block) feeds a projector, whose image tokens concatenate before the prompt for a BART
encoder-decoder; the localization tasks come back as `NFKDetection`s with boxes.

```objc
id<NFKInferenceBackend> florence = [NFKMLXFlorence2 backendWithDirectoryURL:releaseDirectory error:&error];
NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{
    NFKInputImage: (__bridge id)cgImage,
    NFKInputPrompt: @"<OD>"                                   // or <CAPTION>, <DENSE_REGION_CAPTION>, …
}];
NFKInferenceResult *result = [florence runInferenceForRequest:request error:&error];
NSArray<NFKDetection *> *objects = result.detections;        // for the localization tasks
```

The DaViT tower, projector, BART encoder, and first-step logits are at reference parity against the
release's own implementation. Generation follows the release's settings (three beams, no repeated
3-gram) and matches the release's own `generate` token for token on captioning, OCR, and detection.
`NFKParameterMaxTokens` and `NFKMLXTranslationParameterKey.beamCount` override them per request.

### Handwriting reading (`NFKMLXTrOCR`)

TrOCR reads a line of handwriting into text. A plain `google/vit` image encoder patchifies the 384-square
image; its patch tokens are the memory a BART-style decoder cross-attends while generating the
transcription.

```objc
id<NFKInferenceBackend> trocr = [NFKMLXTrOCR backendWithDirectoryURL:releaseDirectory error:&error];
NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{
    NFKInputImage: (__bridge id)cgImage
}];
NFKInferenceResult *result = [trocr runInferenceForRequest:request error:&error];
NSString *transcription = [result outputForKey:NFKOutputText];
```

The ViT encoder and the decoder's first-step logits are at reference parity against transformers' own
`VisionEncoderDecoderModel`, and greedy generation matches its transcription token for token.

### Referring segmentation (`NFKMLXSa2VA`)

Sa2VA reads an image and a referring prompt, answers in text, and segments the object it refers to. An
InternViT-300M encoder and a pixel-shuffle projector feed a Qwen2.5-3B decoder; when the decoder emits a
`[SEG]` token, its hidden state becomes a prompt for a SAM 2 grounding encoder, which returns the mask
under `NFKOutputMask`.

```objc
id<NFKInferenceBackend> sa2va = [NFKMLXSa2VA backendWithDirectoryURL:releaseDirectory error:&error];
NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{
    NFKInputImage: (__bridge id)cgImage,
    NFKInputPrompt: @"<image>Please segment the person on the left."
}];
NFKInferenceResult *result = [sa2va runInferenceForRequest:request error:&error];
NSString *answer = [result outputForKey:NFKOutputText];
CGImageRef mask = (__bridge CGImageRef)[result outputForKey:NFKOutputMask];
```

Every seam is at reference parity against the model's own code — the InternViT tower, the projector, the
image/text fusion, the `[SEG]` bridge, and the mask itself (IoU 0.9998) — and generation is token-exact.

### Image, speech, and text in one model (`NFKMLXPhi4MM`)

Phi-4-multimodal answers a prompt or a conversation that may carry pictures, clips, or both. The inputs
choose the mode: a picture runs the decoder's vision adapter, audio alone runs its speech adapter, and text
alone runs the base decoder. Audio with no prompt is transcribed. WAV audio at any rate from 8 kHz up is
read the way the release's own processor reads it.

```objc
id<NFKInferenceBackend> phi = [NFKMLXPhi4MM backendWithDirectoryURL:releaseDirectory error:&error];

// Caption or question over a picture.
NFKInferenceRequest *describe = [NFKInferenceRequest requestWithInputs:@{
    NFKInputImage: (__bridge id)cgImage,
    NFKInputPrompt: @"Describe the image in one sentence."
}];
NSString *caption = [[phi runInferenceForRequest:describe error:&error] outputForKey:NFKOutputText];

// A spoken question about the same picture: both inputs in one request.
NFKInferenceRequest *ask = [NFKInferenceRequest requestWithInputs:@{
    NFKInputImage: (__bridge id)cgImage,
    NFKInputAudio: wavData
}];
NSString *answer = [[phi runInferenceForRequest:ask error:&error] outputForKey:NFKOutputText];

// A conversation over two pictures, sampled. Pictures and clips open the first user turn unless the text
// places them with <|image_1|>… and <|audio_1|>…; further ones go under NFKInputImages and NFKInputAudios.
NFKInferenceRequest *chat = [NFKInferenceRequest requestWithInputs:@{
    NFKInputMessages: @[
        @{ @"role": @"system", @"content": @"You answer in one short sentence." },
        @{ @"role": @"user", @"content": @"<|image_1|><|image_2|>How many pictures are there?" },
        @{ @"role": @"assistant", @"content": @"There are two pictures." },
        @{ @"role": @"user", @"content": @"What differs between them?" },
    ],
    NFKInputImage: (__bridge id)firstImage,
    NFKInputImages: @[ (__bridge id)secondImage ],
} parameters:@{ NFKParameterTemperature: @0.7, NFKParameterTopP: @0.95, NFKParameterSeed: @7 }];
NSString *reply = [[phi runInferenceForRequest:chat error:&error] outputForKey:NFKOutputText];
```

`backendWithDirectoryURL:precision:error:` loads the decoder at float32 instead of the released bfloat16,
and `backendWithRepo:revision:cacheDirectoryURL:precision:error:` downloads the release
(`NFKMLXPhi4MM.releaseRepo`) first. Every mode is at reference parity against the release's own code, with
token-exact answers from raw inputs, including a multi-turn conversation over two pictures and two clips
and a clip past 40 seconds; both preprocessors match the reference processor. The compiled weight-free
counterpart is `testPhi4Multimodal` in `InferKitMLX/Examples/MLXModelGalleryExamples.swift`, which runs both
preprocessors, tiny towers (two clips as one batch), and a tiny LongRoPE decoder fusing a picture and the
clips.

### Answering, generating, and editing images (`NFKMLXBagel`)

BAGEL-7B-MoT answers questions about an image, generates an image from a prompt, and edits an image as a
prompt describes. A Qwen2.5-7B decoder reads text and SigLIP tokens through one weight set and autoencoder
latents through a second, over one shared key-value cache; images come out of a flow-matching sampler and
FLUX.1's autoencoder. A request carrying an image answers and one without generates;
`NFKMLXBagelParameterKey.task` names the task where that default does not fit.

```objc
id<NFKInferenceBackend> bagel = [NFKMLXBagel backendWithDirectoryURL:releaseDirectory error:&error];   // ByteDance-Seed/BAGEL-7B-MoT
NFKInferenceRequest *question = [NFKInferenceRequest requestWithInputs:@{
    NFKInputImage: (__bridge id)cgImage,
    NFKInputPrompt: @"What is in this picture?"
}];
NSString *answer = [[bagel runInferenceForRequest:question error:&error] outputForKey:NFKOutputText];

NFKInferenceRequest *edit = [NFKInferenceRequest requestWithInputs:@{
    NFKInputImage: (__bridge id)cgImage,
    NFKInputPrompt: @"Turn the sky into a sunset."
} parameters:@{ NFKMLXBagelParameterKey.task: NFKMLXBagelParameterKey.taskEdit, NFKParameterSteps: @30 }];
CGImageRef edited = (__bridge CGImageRef)[[bagel runInferenceForRequest:edit error:&error] outputForKey:NFKOutputImage];
```

`backendWithDirectoryURL:includesGeneration:residency:error:` with `NO` loads the understanding half alone
and leaves the generation weights and the autoencoder on disk; the decoder streams its layers where the
release does not fit whole. `backendWithRepo:revision:cacheDirectoryURL:includesGeneration:residency:error:`
downloads the release (`NFKMLXBagel.releaseRepo`) first. The compiled weight-free counterpart is
`testBagel` in `InferKitMLX/Examples/MLXModelGalleryExamples.swift`, which reads a tiny random model's
answer and generates its latent.

### Table structure recognition (`NFKMLXTableTransformer`)

Table Transformer recognizes the structure of a table crop. A ResNet-18 backbone reads the image, and a
DETR encoder-decoder predicts one box per structural element: the table, its rows, its columns, and its
headers. The backend reads the release's `config.json` for the class names, so the detections arrive
labeled.

```objc
id<NFKInferenceBackend> tableTransformer = [NFKMLXTableTransformer backendWithDirectoryURL:releaseDirectory error:&error];
NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{
    NFKInputImage: (__bridge id)cgImage
}];
NFKInferenceResult *result = [tableTransformer runInferenceForRequest:request error:&error];
NSArray<NFKDetection *> *structure = [result outputForKey:NFKOutputDetections];   // "table", "table row", "table column", …
```

Every seam is at reference parity against transformers' own `TableTransformerForObjectDetection` on the
released weights, and the backend recognizes a clean grid end to end as a table with its rows and columns.

### Open-vocabulary detection (`NFKMLXGroundingDINO`)

Grounding DINO boxes whatever a list of phrases names. A Swin backbone reads the image, a BERT tower
reads each phrase, and a fusion encoder and a two-stage decoder return the boxes that match the phrase.
Each detection carries its phrase as the label.

```objc
id<NFKInferenceBackend> groundingDINO = [NFKMLXGroundingDINO backendWithDirectoryURL:releaseDirectory error:&error];
NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{
    NFKInputImage: (__bridge id)cgImage,
    NFKInputPrompt: @[@"chair", @"potted plant"]
}];
NFKInferenceResult *result = [groundingDINO runInferenceForRequest:request error:&error];
NSArray<NFKDetection *> *objects = [result outputForKey:NFKOutputDetections];   // label "chair", "potted plant"
```

Both releases are at reference parity against transformers' `GroundingDinoForObjectDetection`, and the
backend returns the zero-shot pipeline's detections on the released weights.

### Grounded segmentation (`NFKMLXGroundedSegmentation`)

Grounded SAM segments whatever a list of phrases names, as MIDI-3D's segmentation script runs it. Grounding DINO
boxes each phrase's objects, SAM ViT-B segments each box, and each mask is refined to its largest outer polygon. The
label map under `NFKOutputMask` paints detection k in palette color k + 1, most confident first, and is the
segmentation MIDI-3D reads. The detections are under `NFKOutputDetections`.

<!-- objc-check: given NSURL *groundingDINODirectoryURL; NSURL *samDirectoryURL; -->
```objc
id<NFKInferenceBackend> grounded = [NFKMLXGroundedSegmentation backendWithDetectorDirectoryURL:groundingDINODirectoryURL
                                                                         segmenterDirectoryURL:samDirectoryURL error:&error];
NFKInferenceRequest *phrases = [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)cgImage,
                                                                         NFKInputPrompt: @"chair, potted plant" }];
NFKInferenceResult *segmented = [grounded runInferenceForRequest:phrases error:&error];
CGImageRef labels = (__bridge CGImageRef)[segmented outputForKey:NFKOutputMask];
```

The segmenter directory is the transformers release `facebook/sam-vit-base`. The registered names
`grounded-sam` (the tiny detector) and `grounded-sam-base` take the detector's release directory and fetch the
segmenter into the cache.

### Vision-language (`NFKMLXGemma3`, the 4B)

Gemma 3 4B answers a question about an image. The SigLIP so400m tower reads the picture at 896×896, the
projector average-pools its 4096 patch features to 256 soft tokens, and the decoder reads them in front
of the question with the image's tokens attending to each other in both directions.

```objc
NFKMLXGemma3 *gemma = [NFKMLXGemma3 gemma3WithDirectoryURL:releaseDirectory error:&error];   // unsloth/gemma-3-4b-it
NSString *answer = [gemma answerForImage:cgImage question:@"Describe this image in one sentence." error:&error];
```

The prompt (the release's chat template, then the processor's `\n\n<start_of_image>` + 256 soft tokens +
`<end_of_image>\n\n` expansion) is token-exact against the processor, and the network is at reference
parity against transformers' `Gemma3ForConditionalGeneration` on the released weights: the vision tower,
the projector, the fused decoder's argmax at every position, and the greedy continuation. The image
processor is CoreGraphics-based, so an answer to a real photograph is not token-identical to the
reference's PIL pipeline; it is coherent and accurate.

### Remote, OpenAI-compatible (`NFKRemoteBackend`)

A localhost server (Ollama, `mlx_lm`) or a hosted API.

```objc
NSURL *endpoint = [NSURL URLWithString:@"http://localhost:11434/v1/chat/completions"];
NFKRemoteBackend *backend = [NFKRemoteBackend backendWithEndpointURL:endpoint];
backend.modelName = @"llama3.2";
backend.apiKey = nil;                                     // set for a hosted API

NFKInferenceRequest *request =
    [NFKInferenceRequest requestWithInputs:@{ NFKInputMessages: @[ @{ @"role": @"user", @"content": @"Hi" } ] }
                                parameters:@{ @"temperature": @0.7 }];   // parameters fold into the request body
NSError *error = nil;
NSString *reply = [backend runInferenceForRequest:request error:&error].text;
```

`NFKRemoteBackendPromptKey` / `NFKRemoteBackendMessagesKey` / `NFKRemoteBackendTextKey` are the same
strings as `NFKInputPrompt` / `NFKInputMessages` / `NFKOutputText`, so the shared keys work here too.

### Async generation service (`NFKAsyncGenerationBackend`, submit → poll → fetch)

For a service that returns a job id and is polled for completion (many image/video generation APIs),
subclass `NFKAsyncGenerationBackend` and map the service's JSON through its template methods; the base
owns the submit/poll/fetch loop and the `NFKInferenceJob` (progress, cancellation).

```objc
@interface MyGenerationBackend : NFKAsyncGenerationBackend @end
@implementation MyGenerationBackend
- (NSDictionary<NSString *, id> *)submitBodyForRequest:(NFKInferenceRequest *)request {
    return @{ @"prompt": request.prompt ?: @"", @"model": self.modelName ?: @"" };
}
- (nullable NSString *)jobIdentifierFromResponse:(NSDictionary *)response { return response[@"id"]; }
- (nullable NSURL *)statusURLForJobIdentifier:(NSString *)jobID { return [self.submitURL URLByAppendingPathComponent:jobID]; }
- (BOOL)isSucceededStatusResponse:(NSDictionary *)response { return [response[@"status"] isEqual:@"succeeded"]; }
- (nullable NFKInferenceResult *)resultFromStatusResponse:(NSDictionary *)response error:(NSError **)error {
    return [NFKInferenceResult resultWithOutputs:@{ NFKOutputText: response[@"output"] ?: @"" }];
}
@end

MyGenerationBackend *backend = [[MyGenerationBackend alloc] init];
backend.submitURL = [NSURL URLWithString:@"https://api.example.com/v1/generations"];
backend.apiKey = @"…"; backend.modelName = @"my-generator"; backend.pollInterval = 1.0;
// submitInferenceJobForRequest: submits, polls at pollInterval, and fetches the result off-thread.
```

### Apple on-device (`NFKFoundationModelsBackend`, Swift)

macOS 26 / iOS 26 with Apple Intelligence. Streams and cancels through the job.

```swift
import InferKit
import InferKitFoundationModels

let backend = NFKFoundationModelsBackend()
guard backend.isReady else { /* SystemLanguageModel unavailable */ return }

let request = NFKInferenceRequest(
    inputs: [NFKInputMessages: [["role": "system", "content": "Answer in one word."],
                                ["role": "user", "content": "Name a primary color."]]],
    parameters: [NFKParameterMaxTokens: 16])
let reply = try backend.runInference(for: request).text
```

Choosing the model: on-device by default, specialized by `useCase` and `guardrails`; Private Cloud
Compute on macOS 27 / iOS 27, with the quota read before switching to it.

```swift
let backend = NFKFoundationModelsBackend()
backend.useCase = .contentTagging                    // the on-device tagging specialization
backend.guardrails = .permissiveContentTransformations
if #available(macOS 27, iOS 27, *) {
    if let quota = backend.privateCloudComputeQuota, !quota.isLimitReached {
        backend.model = .privateCloudCompute         // Apple's larger model; leaves the device
    }
}
```

The provider bridge, the other direction: an InferKit backend behind `LanguageModelSession`
(macOS 27 / iOS 27, built with the macOS 27 SDK).

```swift
let backend = NFKRemoteBackend(endpointURL: url)
backend.modelName = "qwen3:8b"
let model = NFKInferKitLanguageModel(backend: backend)   // capabilities from the keys it declares
let session = LanguageModelSession(model: model)
let reply = try await session.respond(to: "Name three sea birds.")
```

What the backend offers the bridge is readable from Objective-C, where `LanguageModelSession` is
not:

```objc
NFKInferKitLanguageModelCapabilities *capabilities =
    [[NFKInferKitLanguageModelCapabilities alloc] initWithBackend:remote];
BOOL tools = capabilities.toolCalling;                          // NFKParameterTools
BOOL images = capabilities.vision;                              // NFKInputImage
BOOL declared = [remote.supportedParameterKeys containsObject:NFKParameterJSONSchema];
```

### Translation (`NFKMLXMarian`, `NFKMLXM2M100`, `NFKMLXNLLB`, `NFKMLXMADLAD`, Swift and Objective-C)

Four open-weight translators answer the same contract Apple's translator does in
`InferKitAppleSwift`: text under `NFKInputPrompt`, the target under `NFKParameterTargetLanguage`
(BCP-47, required), the source under `NFKParameterSourceLanguage` (optional; M2M-100 detects it), and
the translation under `NFKOutputText`. OPUS-MT is one small model per language pair, named by two
tags; M2M-100 covers 100 languages in one release and NLLB-200 202 on the same network (`NFKMLXNLLB`,
four sizes from 600M to 3.3B); MADLAD-400 covers 400+ through a `<2xx>` marker;
TranslateGemma (`NFKMLXTranslateGemma`, gated on Hugging Face) is Gemma 3 driven by its translation
template, the strongest of the four and the largest. Seed-X (`NFKMLXSeedX`) is a Mistral 7B trained to
translate among 28 languages, prompted as its model card writes it; it needs the source language, which
the backend detects when a request omits it. HY-MT1.5, Hy-MT2, and Hunyuan-MT (`NFKMLXHYMT`) are
Tencent's Hunyuan decoders trained to translate among 38 languages; each model card's instruction names
only the target. Hy-MT2-30B-A3B (`hy-mt2-30b-a3b`) is their mixture of experts, which pages its experts
from the release. Hunyuan-MT-Chimera fuses candidate translations of the whole text, which a request
names under `NFKMLXTranslationParameterKey.candidateTranslations`, into one.

```swift
let translator = try NFKMLXMarian.backend(sourceLanguage: "en", targetLanguage: "de", cacheDirectoryURL: nil)
let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "The quick brown fox jumps over the lazy dog."],
                                  parameters: [NFKParameterTargetLanguage: "de",
                                               NFKMLXTranslationParameterKey.beamCount: 4])
let result = try translator.runInference(for: request)
print(result.text ?? "")                      // Der schnelle Braunfuchs springt über den faulen Hund.

let manyToMany = try NFKMLXM2M100.backend(variant: .m418M, revision: nil, cacheDirectoryURL: nil)
let japanese = try manyToMany.runInference(for: NFKInferenceRequest(
    inputs: [NFKInputPrompt: "Where is the station?"],
    parameters: [NFKParameterTargetLanguage: "ja"]))   // the source is detected
```

```objc
NSError *error = nil;
id<NFKInferenceBackend> translator = [NFKMLXMADLAD backendWithRepo:@"google/madlad400-3b-mt" revision:nil
                                                  cacheDirectoryURL:nil halfPrecision:YES error:&error];
NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{NFKInputPrompt: @"Good morning."}
                                                           parameters:@{NFKParameterTargetLanguage: @"zh-Hant",
                                                                        NFKMLXTranslationParameterKey.beamCount: @4}];
NFKInferenceResult *result = [translator runInferenceForRequest:request error:&error];
```

The decode follows each release's generation config (Marian 4 beams, M2M-100 5, MADLAD greedy);
`NFKMLXTranslationParameterKey.beamCount`, `.lengthPenalty`, and `NFKParameterMaxTokens` override it.
Input is translated paragraph by paragraph; `NFKMLXTranslationParameterKey.splitsSentences` splits each
paragraph into sentences first. Linking InferKitMLX also registers `NFKMLXTranslationProvider` for the
core's `translation` capability (M2M-100 when its release is cached; Apple's translator otherwise).

### Streaming and cancellation

```swift
let job = backend.submitInferenceJob(for: request)
job.progressHandler = { j in
    if let text = j.partialResult?.output(forKey: NFKOutputText) as? String { render(text) }
}
job.completionHandler = { j in /* j.result or j.error */ }
// job.cancel()
```

### A live source, one unit at a time

`NFKInferenceOpenLiveStream` runs a model on a camera or microphone one unit at a time. A backend whose
model carries state from unit to unit keeps it in its own stream; any other backend runs each unit as a
request. A backend of your own returns an `NFKBlockLiveStream` holding its state:

```objc
__block double level = 0;                                      // the state the stream carries
NFKBlockLiveStream *smoother =
    [[NFKBlockLiveStream alloc] initWithParameters:@{ @"weight": @0.5 }
                                       unitHandler:^NFKInferenceResult *(NFKInferenceRequest *unit, NSError **error) {
        double weight = [[unit parameterForKey:@"weight"] doubleValue];
        level = weight * [[unit inputForKey:@"value"] doubleValue] + (1 - weight) * level;
        return [NFKInferenceResult resultWithOutputs:@{ @"level": @(level) }];
    } resetHandler:^{ level = 0; } closeHandler:nil];

NFKInferenceResult *first = [smoother resultForUnit:[NFKInferenceRequest requestWithInputs:@{ @"value": @4 }]
                                              error:&error];   // level 2
NFKInferenceResult *second = [smoother resultForUnit:[NFKInferenceRequest requestWithInputs:@{ @"value": @4 }]
                                               error:&error];  // level 3: it read the unit before
[smoother reset];                                              // the next unit runs as the first
[smoother close];
```

### Reasoning and what the turn cost

`NFKParameterReasoningEffort` asks a reasoning model how hard to think. The three levels the contract
names are `NFKReasoningEffortLight`, `NFKReasoningEffortModerate`, and `NFKReasoningEffortDeep`, and
each backend maps them to its provider's control: `reasoning_effort` on an OpenAI-compatible endpoint,
a thinking budget on the Messages API, `ContextOptions.reasoningLevel` on Apple's model.

```objc
NFKInferenceRequest *request =
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Why is the sky blue?" }
                                parameters:@{ NFKParameterReasoningEffort: NFKReasoningEffortDeep }];
NFKInferenceResult *result = [backend runInferenceForRequest:request error:&error];

NSString *chain = [result outputForKey:NFKOutputReasoning];      // what the model showed, where it does
NSDictionary *usage = [result outputForKey:NFKOutputUsage];      // nil where the provider reports none
NSNumber *inputTokens = usage[NFKUsageInputTokens];              // beside NFKUsageCachedTokens,
NSNumber *outputTokens = usage[NFKUsageOutputTokens];            // NFKUsageOutputTokens, NFKUsageReasoningTokens
```

A count the provider leaves out is absent from the dictionary rather than zero, so read the key you
need and treat a missing one as unreported. A streamed reply carries the chain as it grows under
`NFKOutputReasoning` on the partial result, beside the text.

Reading what a run cost. OpenRouter, xAI, Perplexity's Agent API, and Black Forest Labs state it in the
reply, and it comes back under `NFKOutputCost` for text, images, and video alike:

```objc
NFKInferenceResult *paid = [backend runInferenceForRequest:request error:&error];
NSDictionary *cost = [paid outputForKey:NFKOutputCost];          // nil where the provider states none
NSDecimalNumber *amount = cost[NFKCostAmount];                   // 0.0037756, exact, in dollars and not cents
NSString *currency = cost[NFKCostCurrency];                      // "USD"
BOOL wasCharged = [cost[NFKCostBasis] isEqual:NFKCostBasisCharged];
BOOL isIncomplete = [cost[NFKCostIsPartial] boolValue];          // a turn of a tool run stated no cost
```

An absent cost means the provider did not say, so show it as unknown and not as free. A list price
(`NFKCostBasisListPrice`, Perplexity's) leaves an account's discounts out. `NFKToolLoop` adds up its turns:
the sum is as certain as its least certain turn.

Estimating a cost the provider does not state. `NFKModelPrice` holds the token prices read on the providers' own
pages and applies them to a run's counts:

<!-- objc-check: continues -->
```objc
NFKModelPrice *price = [NFKModelPrice publishedPriceForModelName:@"claude-opus-5-6"
                                                        provider:NFKRemoteProvider.anthropic];
NSDictionary *spent = [paid outputForKey:NFKOutputCost]                       // what the provider says, first
    ?: [price costForUsage:[paid outputForKey:NFKOutputUsage]];               // else NFKCostBasisEstimated, or nil
NSLog(@"%@ %@, prices read %@", spent[NFKCostAmount], spent[NFKCostCurrency], price.readDate);
```

A provider can change its prices after `readDate`, so show an estimate as one. A model from OpenRouter's list
carries its price under `price`, and an application that has terms of its own sets them on
`[NFKModelPrice priceWithInputPrice:outputPrice:]`.

Limiting what a run may cost. `NFKPricedBackend` puts the price around the backend, so every result carries a cost
and a run that can cost too much never starts:

<!-- objc-check: continues -->
```objc
NFKPricedBackend *priced = [[NFKPricedBackend alloc] initWithBackend:claude price:price];
priced.maximumCost = [NSDecimalNumber decimalNumberWithString:@"0.25"];
priced.defaultMaximumOutputTokens = @2000;                       // a quote needs a longest reply

NSDictionary *most = [priced quoteForRequest:request error:&error];         // show it before the run
NFKInferenceResult *answer = [priced runInferenceForRequest:request error:&error];
if (answer == nil && error.code == kNFKError_InferenceCostLimitExceeded) {
    NSLog(@"Nothing was spent. %@ (up to %@)", error.localizedDescription, error.userInfo[NFKErrorCostQuoteKey][NFKCostAmount]);
}
```

The quote is the most the run can cost, so a run usually costs less. Claude's own backend counts its input exactly.
Another backend takes a `tokenCounter`, and without one a byte of text counts as a token, which overstates the input
several times.

Reading a failure. The code is the decision, and it is the same code from any engine.

```objc
NFKInferenceResult *result = [backend runInferenceForRequest:request error:&error];
if (result == nil) {
    switch (error.code) {
        case kNFKError_InferenceRefused:      /* change the request; retrying gives the same answer */ break;
        case kNFKError_InferenceRateLimited: {
            NSDate *reset = error.userInfo[NFKFoundationModelsErrorKey.resetDate];   // back off until then
            break;
        }
        case kNFKError_InferenceNotReady:     /* the model is unavailable; prepare() says why */ break;
        default: break;
    }
}
```

## Apple's own engines

The core wraps the Apple frameworks that overlap the model gallery, so a consumer reaches them
through the same contract with nothing to download. Each is an alternative to a shipped model rather
than a replacement for it: the models keep chosen weights, finer mattes, translation, and training.

Reading the text in an image. Vision does this on device at the core's floor, and the toolkit ships
no text-recognition model, so this is the one capability that arrives only here.

```objc
NFKVisionTextBackend *reader = [NFKVisionTextBackend backend];
reader.languages = @[ @"en-US" ];
NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)image }];
NFKInferenceResult *result = [reader runInferenceForRequest:request error:&error];
NSString *text = result.text;                       // the lines, in reading order
NFKDetection *first = result.detections.firstObject; // the first line, boxed
```

A mask, a pose, a face, or an image embedding, each from the same shape of request:

```objc
NFKVisionSegmentationBackend *subject =
    [NFKVisionSegmentationBackend backendWithKind:NFKVisionSegmentationKindForegroundInstance];
CVPixelBufferRef matte = (__bridge CVPixelBufferRef)[[subject runInferenceForRequest:request error:NULL]
                                                     outputForKey:NFKOutputMask];

NSArray<NFKKeypoint *> *joints = [[[NFKVisionPoseBackend backend] runInferenceForRequest:request error:NULL]
                                  outputForKey:NFKOutputPose];
NSArray<NFKDetection *> *faces = [[[NFKVisionFaceBackend backend] runInferenceForRequest:request error:NULL]
                                  outputForKey:NFKOutputDetections];
NSArray<NSNumber *> *print = [[[NFKVisionFeaturePrintBackend backend] runInferenceForRequest:request error:NULL] embedding];
```

Every box and joint is normalized 0...1 with the origin at the top left, the contract's geometry,
which is not Vision's; the backend converts.

A shape a box cannot describe arrives as four corners. A barcode's payload is its label, so reading
one is a detection like any other:

```objc
NFKVisionRectangleBackend *codes = [NFKVisionRectangleBackend backendWithKind:NFKVisionRectangleKindBarcode];
NFKDetection *code = [[codes runInferenceForRequest:request error:NULL] detections].firstObject;
NSString *payload = code.label;
NFKQuadrilateral *corners = code.quadrilateral;     // nil from an engine that reports no corners
CGPoint topLeft = corners.topLeft;                  // normalized, origin top left, like the box
```

Following a region across frames is the one stateful backend in the toolkit. It takes the region
once and a frame per run:

```objc
NFKVisionTrackingBackend *tracker = [NFKVisionTrackingBackend backend];
[tracker startTrackingBoundingBox:CGRectMake(0.4, 0.4, 0.2, 0.2)];
for (id frame in frames) {
    NFKInferenceRequest *step = [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: frame }];
    NFKDetection *now = [[tracker runInferenceForRequest:step error:NULL] detections].firstObject;
}
[tracker reset];                                    // ends the sequence
```

The readings Vision puts a name to arrive under `NFKOutputStructured`: the aesthetics score, whether
a photograph is a utility shot, the horizon, the contours it traced, and the alignment between two
frames (a transform in pixels from the top-left, carrying the second frame onto the first).

```objc
NSDictionary *reading = [[[NFKVisionMeasurementBackend backendWithKind:NFKVisionMeasurementKindAesthetics]
                          runInferenceForRequest:request error:NULL] structured];
NSNumber *score = reading[@"overallScore"];
```

A Core ML model can run through Vision instead of through `NFKCoreMLBackend`, which is the choice
between letting Vision resize and crop the image the model's way and handing the model tensors the
caller built:

```objc
NFKVisionCoreMLBackend *backend = [NFKVisionCoreMLBackend backendWithCompiledModelURL:url error:&error];
NFKInferenceResult *result = [backend runInferenceForRequest:request error:&error];
```

Four of Apple's APIs ship only in Swift, so `InferKitAppleSwift/` hosts them and every type there
is `@objc`. A photographed page becomes a transcript and a structure:

```swift
let read = try NFKVisionDocumentBackend()
    .runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: page]))
read.text                                   // the whole transcript
read.structured?["tables"]                  // rows of cells, as strings
read.structured?["paragraphs"]              // and the paragraphs and lists beside them

let speech = NFKSpeechAnalyzerBackend(locale: Locale(identifier: "en-US"))
try speech.prepare()                        // reserves the locale and installs its assets
let words = try speech.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: asset]))
let swedish = try speech.runInference(for: NFKInferenceRequest(       // another locale, this request
    inputs: [NFKInputAudio: asset], parameters: [NFKParameterSourceLanguage: "sv-SE"]))
```

Apple's prompted segmenter masks the subject a caller points at, the way SAM does, on macOS 27. The
seed and its refinements are normalized 0...1 from the top left, as every point in the contract is:

```swift
let segmenter = NFKVisionIterativeSegmentationBackend()
try segmenter.prepare()                     // fetches the model it runs; throws unless it arrived
let masked = try segmenter.runInference(for: NFKInferenceRequest(
    inputs: [NFKInputImage: photograph],
    parameters: [NFKVisionIterativeSegmentationParameterKey.seedPoint: [0.5, 0.4],
                 NFKVisionIterativeSegmentationParameterKey.excludedPoints: [[0.1, 0.1]]]))
let mask = masked.output(forKey: NFKOutputMask)          // a gray CGImage
```

From Objective-C, which is why the package exists:

```objc
NFKVisionDocumentBackend *reader = [[NFKVisionDocumentBackend alloc] init];
NFKInferenceResult *read = [reader runInferenceForRequest:request error:&error];
NSDictionary *structure = read.structured;   // paragraphs, lists, tables
```

The analyzer captions a live source: its stream feeds one analyzer session, and each unit's result holds
what the analyzer reported since the unit before. Final spans arrive under `NFKOutputSegments`, and the
words after them, which the analyzer may still revise, under `NFKOutputTentativeText`:

<!-- objc-check: given AVAudioPCMBuffer *microphoneBuffer = nil; -->
```objc
@import InferKitAppleSwift;
NSError *error = nil;
NFKSpeechAnalyzerBackend *speech =
    [[NFKSpeechAnalyzerBackend alloc] initWithLocale:[NSLocale localeWithLocaleIdentifier:@"en-US"]];
id<NFKLiveStream> captions = NFKInferenceOpenLiveStream(speech, nil, &error);   // installs the locale first
NFKInferenceResult *heard = [captions resultForUnit:[NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: microphoneBuffer }]
                                              error:&error];
NSArray<NFKAudioSegment *> *final = heard.segments;           // timed from the stream's first sample
NSString *tentative = [heard outputForKey:NFKOutputTentativeText];
[captions close];
```

Apple's neural video processors. Upscaling and interpolation need macOS 26 on Apple silicon, and
upscaling runs a model the system downloads once, which `prepare` asks for.

```swift
let upscaler = NFKVideoToolboxBackend(task: .superResolution)
guard upscaler.isReady else { return }
try upscaler.prepare()                              // starts the model download, or throws notReady
let larger = try upscaler.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: frame]))

let flow = NFKVideoToolboxBackend(task: .opticalFlow)
let field = try flow.runInference(for: NFKInferenceRequest(inputs: [NFKInputImages: [previous, next]]))
// Packed as NFKMLXRAFT packs it: decode a channel with (value - 0.5) * 2 * flowScale.
```

Motion blur and the temporal noise filter read a run of frames in presentation order. Blur takes two
frames or three and blurs the second along the motion around it; the filter denoises the last frame
from the frames before it.

```swift
let blur = NFKVideoToolboxBackend(task: .motionBlur)
blur.motionBlurStrength = 70                        // 1 to 100, or per request
let smeared = try blur.runInference(for: NFKInferenceRequest(inputs: [NFKInputImages: [previous, frame, next]]))

let denoiser = NFKVideoToolboxBackend(task: .temporalNoiseFilter)
let clean = try denoiser.runInference(
    for: NFKInferenceRequest(inputs: [NFKInputImages: [twoBack, oneBack, frame]],
                             parameters: [NFKVideoToolboxParameterNoiseFilterStrength: 0.8]))
```

Apple's field is smaller than the frame, where RAFT's is frame-sized, and how much smaller is the
processor's business rather than a fixed ratio. The values decode the same way from either, so read
the map's own dimensions, sample it in normalized coordinates, and scale to the destination rather
than pairing a pixel of the map with a pixel of the frame.

Transcribing with Apple's recognizer, which needs the user's consent once and keeps the audio on the
machine:

```swift
NFKSpeechRecognitionBackend.requestAuthorization { authorized in
    guard authorized else { return }
    let backend = NFKSpeechRecognitionBackend()
    backend.requiresOnDeviceRecognition = true
    let job = NFKInferenceSubmit(backend, NFKInferenceRequest(inputs: [NFKInputAudio: asset]), nil)
    job.completionHandler = { finished in
        let text = finished.result?.text
        let words = finished.result?.segments        // one per word, with its time range
    }
}
```

Apple classifies several hundred everyday sounds with nothing to download. Each analysis window
becomes a segment, and the clip's best guesses arrive beside them:

```objc
NFKSoundClassificationBackend *sounds = [NFKSoundClassificationBackend backend];
sounds.minimumConfidence = 0.05;                    // 0.3 by default, which a short clip may not clear
NFKInferenceResult *heard = [sounds runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: asset }] error:&error];
NSArray<NFKAudioSegment *> *windows = heard.segments;          // labeled, with time ranges
NSArray<NFKClassification *> *overall = heard.classifications; // the whole clip
```

Speaking text answers the same contract as the remote and MLX voices, from voices already on the
machine:

```objc
NFKSpeechSynthesisBackend *voice = [NFKSpeechSynthesisBackend backend];
voice.language = @"en-US";                          // or voiceIdentifier, from +availableVoices
NFKInferenceResult *spoken = [voice runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"The plate is ready." }] error:&error];
NFKAudioAsset *audio = [spoken outputForKey:NFKOutputAudio];   // a .caf file; rate, channels, duration
```

`rate` is AVFoundation's scale from 0, the slowest rate, to 1, the fastest; it starts at 0.5, the
system's default pace. The asset states the file's sample rate, channel count, and duration, which are
the voice's own.

The utterance is written on the main run loop, which is where Apple delivers its buffers. A caller
on the main thread has its own timers and sources run during the write; a caller off it, which is
what the contract asks for, needs the program's main run loop to be running.

Word and sentence vectors come from NaturalLanguage, with no model to ship:

```objc
NFKTextEmbeddingBackend *embedder = [NFKTextEmbeddingBackend backend];
NSArray<NSNumber *> *vector = [[embedder runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a lighthouse at dawn" }]
    error:&error] embedding];
```

Translating on device is Swift-only in Apple's framework, so it lives in `InferKitAppleSwift/` and
reads the same keys the MLX translators read:

```swift
let backend = NFKTranslationBackend(sourceLanguage: "en", targetLanguage: "es")
backend.responseTimeout = 30                        // every wait on the framework is bounded
let request = NFKInferenceRequest(
    inputs: [NFKInputPrompt: "Good morning."],
    parameters: [NFKParameterTargetLanguage: "es"]) // the request's pair wins over the backend's
let translated = try backend.runInference(for: request).text
```

A pair Apple does not translate reports `kNFKError_InferenceUnsupported`. A pair whose model is not
installed reports `kNFKError_InferenceNotReady`, and so does a framework that does not answer, which
is why the wait has a bound rather than hanging the calling thread.

## Text → image and image → image

`NFKMLXBackend` runs a bundled Stable Diffusion release (Swift; Apple Silicon, macOS and iOS). No
image input runs text-to-image; a `CGImage` under `NFKInputImage` runs image-to-image. Five releases
are bundled: `.stableDiffusion15`, `.stableDiffusion21Base`, `.sdxlTurbo`, `.sdxlBase`, and
`.lcmDreamshaperV7` (a four-step latent consistency distillation of SD 1.5). The release's files
download from Hugging Face on first use; Stable Diffusion 2.1 base is a gated repository, so it needs
an access token: set `NFKHFHub.defaultAccessToken` before the first download (the backend makes its own
hub), or `HF_TOKEN` in the environment.

```swift
import InferKit
import InferKitMLX

let backend = NFKMLXBackend(model: .sdxlTurbo)

// text → image
let toImage = NFKInferenceRequest(
    inputs: [NFKInputPrompt: "a watercolor lighthouse at dawn"],
    parameters: [NFKParameterSteps: 2, NFKParameterSeed: 42],
    outputModality: .image)
let job = backend.submitInferenceJob(for: toImage)         // GPU work: prefer the job
job.completionHandler = { j in let image = j.result?.output(forKey: NFKOutputImage) }  // CGImage

// text + image → image
let img2img = NFKInferenceRequest(
    inputs: [NFKInputPrompt: "make it snowy", NFKInputImage: sourceCGImage],
    parameters: [NFKParameterStrength: 0.6],               // how much of the source survives
    outputModality: .image)
```

A caller holding a release already — downloaded, converted, or fine-tuned — builds the same model from
its directory, and chooses the precision it runs at:

```swift
let backend = try NFKMLXTextToImage.backend(configuration: .stableDiffusion15,
                                            directoryURL: releaseDirectory,
                                            precision: .checkpoint)
```

The directory is the release's own tree: `unet/`, `vae/`, `text_encoder/`, `tokenizer/`, plus
`text_encoder_2/` and `tokenizer_2/` for SDXL. `.float32` converts a half-precision release to the
module's own precision, which is what the parity records were measured at; `.checkpoint` runs it as
published.

### IP-Adapter image prompts (`NFKMLXTextToImage.imageAdapterBackend`)

An IP-Adapter steers Stable Diffusion with a reference image beside the prompt. The adapter adds an
image projection and a second key/value pair to every cross-attention of the UNet; the base weights stay
as released. The reference arrives as its CLIP image embedding under `NFKMLXInputImageEmbedding`,
computed with the adapter's own image encoder (CLIP-ViT-H/14 for the h94 SD 1.5 adapter). A request
without it runs as ordinary text-to-image.

```swift
let backend = try NFKMLXTextToImage.imageAdapterBackend(configuration: .stableDiffusion15,
                                                        directoryURL: releaseDirectory,
                                                        adapterURL: adapterURL,   // ip-adapter_sd15.safetensors
                                                        scale: 0.7)
let request = NFKInferenceRequest(
    inputs: [NFKInputPrompt: "a watercolor lighthouse at dawn",
             NFKMLXInputImageEmbedding: referenceEmbedding],          // [NSNumber], 1024 values
    parameters: [NFKParameterSteps: 30, NFKParameterSeed: 42])
let image = try backend.runInference(for: request).output(forKey: NFKOutputImage)
```

`scale` weights the image attention against the text attention, and 0 leaves the text-to-image result
unchanged. From Objective-C, `imageAdapterBackendWithModel:directoryURL:adapterURL:scale:error:` takes the
release by name.

### Training an IP-Adapter

An IP-Adapter trains over a frozen Stable Diffusion release from pictures, their captions, and the image embedding of
each reference. The published trainer embeds the picture itself. The embeddings come from the encoder that serves the
finished adapter: CLIP-ViT-H/14 continues the published adapter, and a new adapter takes any encoder, such as
`NFKMLXCLIP`'s ViT-L/14 with its 768 values.

```swift
let examples: [NFKMLXIPAdapterTrainingExample], emptyCaption: MLXArray
do {
    let reader = try NFKMLXSDExampleReader(directoryURL: releaseDirectory)
    examples = try mySet.map {
        NFKMLXIPAdapterTrainingExample(picture: try reader.example(image: $0.image, caption: $0.caption),
                                       imageEmbedding: MLXArray($0.embedding))
    }
    emptyCaption = reader.captionStates("")
}
let net = try NFKMLXIPAdapter.network(directoryURL: releaseDirectory, imageEmbeddingDimensions: 768)
try NFKMLXIPAdapter.fineTune(net, examples: { [examples[$0 % examples.count]] }, emptyCaption: emptyCaption, steps: 5000)
try NFKMLXIPAdapter.save(net, to: adapterURL)
let backend = try NFKMLXTextToImage.imageAdapterBackend(configuration: .stableDiffusion15, directoryURL: releaseDirectory,
                                                        adapterURL: adapterURL, scale: 0.7)
```

From Objective-C, one call reads the images, trains, and writes the adapter:

<!-- objc-check: given NSURL *diffusionDirectory; NSArray *pictures; NSArray<NSString *> *captions; NSArray<NSArray<NSNumber *> *> *embeddings; NSURL *adapterURL; -->
```objc
NFKMLXIPAdapterFineTuneOptions *options = [[NFKMLXIPAdapterFineTuneOptions alloc] init];
options.steps = 5000;
NSArray<NSNumber *> *losses = [NFKMLXIPAdapterFineTuning fineTuneWithModel:NFKMLXStableDiffusionModelStableDiffusion15
                                                              directoryURL:diffusionDirectory
                                                                adapterURL:nil
                                                                    images:pictures
                                                                  captions:captions
                                                           imageEmbeddings:embeddings
                                                                   options:options
                                                                 outputURL:adapterURL
                                                                     error:&error];
id<NFKInferenceBackend> steered = [NFKMLXTextToImage imageAdapterBackendWithModel:NFKMLXStableDiffusionModelStableDiffusion15
                                                                     directoryURL:diffusionDirectory
                                                                       adapterURL:adapterURL
                                                                            scale:0.7
                                                                            error:&error];
```

- `adapterURL:` on `network` continues from a published or a trained adapter.
- `dropRates` sets how often a step leaves out the reference, the caption, or both, which classifier-free guidance
  relies on. Each is 0.05 by default.
- The published adapters come from millions of pictures. A small set suits continuing from one of them.
- The Plus, FaceID, and SDXL adapters have other projections, which InferKit does not load or train.

### Teaching Marigold your own depth

Marigold learns a camera, a scene, or a sensor's style from pictures and their depth maps. Zero marks a pixel whose depth
is unknown, and the loss leaves it out. The depth needs no unit: each map is normalized to its own range.

```swift
let examples: [NFKMLXMarigoldTrainingExample]
do {
    let reader = try NFKMLXMarigoldExampleReader(directoryURL: marigoldDirectory)
    examples = try mySet.map { try reader.example(image: $0.image, depthImage: $0.depth) }
}
let unet = try NFKMLXMarigold.network(directoryURL: marigoldDirectory)
try NFKMLXMarigold.fineTune(unet, examples: { [examples[$0 % examples.count]] },
                            objective: .release(directoryURL: marigoldDirectory), steps: 1000)
let adapter = try NFKMLXTextToImage.saveAdapters(of: unet, toDirectoryURL: tunedDirectory)
let backend = try NFKMLXMarigold.backend(directoryURL: marigoldDirectory, adapterURLs: [adapter], strengths: [1])
```

From Objective-C, one call reads the pictures, trains, and writes the result:

<!-- objc-check: given NSURL *marigoldDirectory; NSArray *pictures; NSArray *depthMaps; NSURL *tunedDirectory; -->
```objc
NFKMLXMarigoldFineTuneOptions *options = [[NFKMLXMarigoldFineTuneOptions alloc] init];
options.steps = 1000;
NSArray<NSNumber *> *losses = [NFKMLXMarigold fineTuneWithDirectoryURL:marigoldDirectory
                                                                images:pictures
                                                                depths:depthMaps
                                                               options:options
                                                    outputDirectoryURL:tunedDirectory
                                                                 error:&error];
NSURL *adapter = [tunedDirectory URLByAppendingPathComponent:@"pytorch_lora_weights.safetensors"];
id<NFKInferenceBackend> tuned = [NFKMLXMarigold backendWithDirectoryURL:marigoldDirectory
                                                            adapterURLs:@[adapter]
                                                              strengths:@[@1]
                                                                  error:&error];
```

- A depth image is gray, at 8 or 16 bits, brighter farther away. `example(image:depth:)` takes `[H, W]` distances.
- `trainable: .everything` trains the whole UNet, as the authors do. `NFKMLXWeights.save` writes it, and
  `backend(directoryURL:unetWeightsURL:)` runs it. The authors publish no adapter training.
- The authors average 32 pictures an update; `accumulationSteps` raises the count without more memory.

### Teaching the ×4 upscaler your own pictures

The upscaler learns the detail of a kind of picture: a film stock, a product line, a game's textures. Each example is a cut
of a large picture and the same cut at a quarter of the size.

```swift
let examples: [NFKMLXSDUpscalerTrainingExample]
do {
    let reader = try NFKMLXSDUpscalerExampleReader(directoryURL: upscalerDirectory)
    examples = try mySet.enumerated().map {
        try reader.example(image: $1.image, caption: $1.caption, cropSeed: UInt64($0))
    }
}
let unet = try NFKMLXSDUpscaler.network(directoryURL: upscalerDirectory)
try NFKMLXSDUpscaler.fineTune(unet, examples: { [examples[$0 % examples.count]] }, steps: 1000)
let adapter = try NFKMLXTextToImage.saveAdapters(of: unet, toDirectoryURL: tunedDirectory)
let backend = try NFKMLXSDUpscaler.backend(directoryURL: upscalerDirectory, adapterURLs: [adapter], strengths: [1])
```

<!-- objc-check: given NSURL *upscalerDirectory; NSArray *pictures; NSURL *tunedDirectory; -->
```objc
NFKMLXSDUpscalerFineTuneOptions *options = [[NFKMLXSDUpscalerFineTuneOptions alloc] init];
options.steps = 1000;
NSArray<NSNumber *> *losses = [NFKMLXSDUpscaler fineTuneWithDirectoryURL:upscalerDirectory
                                                                  images:pictures
                                                             smallImages:nil
                                                                captions:nil
                                                                 options:options
                                                      outputDirectoryURL:tunedDirectory
                                                                   error:&error];
```

- The published code does not say how its small pictures were made. The reader reduces by bicubic resampling; pass
  `small:` with your own to teach a camera's blur or a codec's damage.
- `trainable: .everything` trains the whole UNet, as with Marigold.

### Few-step adapters: LCM-LoRA, SDXL-Lightning, and Hyper-SD (`NFKMLXSDLoRA`)

A released LoRA merges into the UNet's weights, so the adapted model runs at the base model's cost.
The reader takes the kohya layout over diffusers module names (`lora_unet_…`, `lora_down` /
`lora_up` / `alpha`) that the LCM-LoRA, SDXL-Lightning, and Hyper-SD releases publish, and the PEFT
layout diffusers writes (`unet.…lora_A` / `lora_B`), on linear and convolution targets alike; a file
written against the original model's block names is refused, and so is one that also adapts the text
towers. The configuration names the sampler the adapter was distilled for: `.lcm` steps
`NFKLCMScheduler` (four steps, guidance 1), `.ddimTrailing` counts DDIM down from the end of the
training range with no guidance (SDXL-Lightning, SDXL-Turbo, the Hyper-SD N-step adapters; the
CFG-preserved Hyper-SD adapters keep guidance 5 to 8), and `.tcd` steps `NFKTCDScheduler` (one step,
no guidance; the Hyper-SD unified adapters run one to eight). A request's `NFKParameterSteps` and
`NFKParameterGuidanceScale` override the adapter's defaults. The compiled mirror of this snippet is
`testTextToImageAdapter` in `InferKitMLX/Examples/MLXModelGalleryExamples.swift`.

```swift
// LCM-LoRA on Stable Diffusion 1.5: latent-consistency/lcm-lora-sdv1-5
let lcm = try NFKMLXTextToImage.backend(configuration: .stableDiffusion15.withSampler(.lcm),
                                        directoryURL: sd15Directory,
                                        adapterURL: lcmLoRAURL)        // pytorch_lora_weights.safetensors

// SDXL-Lightning on SDXL base 1.0: ByteDance/SDXL-Lightning's sdxl_lightning_4step_lora.safetensors
let lightning = try NFKMLXTextToImage.backend(configuration: .sdxlLightning,
                                              directoryURL: sdxlBaseDirectory,
                                              adapterURL: lightningLoRAURL)
let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "a watercolor lighthouse at dawn"],
                                  parameters: [NFKParameterSeed: 42])  // 4 steps, no guidance
let image = try lightning.runInference(for: request).output(forKey: NFKOutputImage)

// Hyper-SD's unified adapter on Stable Diffusion 1.5: ByteDance/Hyper-SD Hyper-SD15-1step-lora.safetensors
let hyper = try NFKMLXTextToImage.backend(configuration: .stableDiffusion15.withSampler(.tcd),
                                          directoryURL: sd15Directory,
                                          adapterURL: hyperUnifiedLoRAURL)   // 1 step; NFKParameterSteps runs up to 8
```

From Objective-C, `backendWithModel:directoryURL:adapterURL:adapterScale:sampler:error:` takes the
release by name and the sampler as `NFKMLXSDSamplerLCM`, `NFKMLXSDSamplerDDIMTrailing`, or
`NFKMLXSDSamplerTCD` (whose `eta` a request sets under
`NFKMLXTextToImageParameterKey.trajectoryConsistencyEta`), and
`backendWithModel:adapterRepo:adapterWeightsPath:adapterRevision:adapterScale:sampler:cacheDirectoryURL:error:`
downloads both. A whole LCM distillation needs no adapter: `NFKMLXBackend(model: .lcmDreamshaperV7)`
conditions on its guidance scale through the time embedding and runs four steps without
classifier-free guidance.

### FLUX.2 [klein] text-to-image, editing and inpainting

A diffusers FLUX.2 [klein] release directory in, an image out. The facade renders the release's own
chat template, reads three intermediate layers of its Qwen3 text encoder, denoises over FLUX.2's
empirical sigma schedule, and decodes through the autoencoder and its latent codec.

```swift
let flux2 = try NFKMLXFlux2.flux2(directoryURL: releaseDirectory)
flux2.steps = 28
let image = try flux2.image(forPrompt: "a red fox in the snow", width: 1024, height: 1024, seed: 0)
```

```objc
NSError *error = nil;
NFKMLXFlux2 *flux2 = [NFKMLXFlux2 flux2WithDirectoryURL:releaseDirectory error:&error];
CGImageRef image = [flux2 imageForPrompt:@"a red fox in the snow"
                          negativePrompt:nil width:1024 height:1024 seed:0 error:&error];
```

Editing conditions on reference images, and inpainting repaints the white part of a mask and keeps
the rest. `strength` is how far into the schedule inpainting starts from the image: 1 regenerates the
masked region from noise, and lower values keep more of it. It is a `Double`, because the start step
is computed in double precision and a `Float` strength can start one step off. Guidance applies only
where the release is not step distilled (`isDistilled`, read from its `model_index.json`).

```swift
let edited = try flux2.image(forPrompt: "the same fox, at night", references: [photo])
let repainted = try flux2.inpaint(prompt: "a snowman", image: photo, mask: mask, strength: 0.8)
```

<!-- objc-check: continues -->
```objc
CGImageRef edited = [flux2 imageForPrompt:@"the same fox, at night" negativePrompt:nil
                               references:@[(__bridge id)photo] width:1024 height:1024 seed:0
                                    error:&error];
CGImageRef repainted = [flux2 inpaintImage:photo mask:mask prompt:@"a snowman" negativePrompt:nil
                                  strength:0.8 seed:0 error:&error];
```

A `CGImageRef` goes into the references array as `(__bridge id)`, because an array of a Core
Foundation type is not an Objective-C collection.

A release that does not fit the machine whole is staged: the text encoder loads, encodes, and is
released before the transformer loads, for every image. `.automatic` decides from the machine's
working set; FLUX.2 [klein] 9B stages on a 32 GB machine.

```swift
let nine = try NFKMLXFlux2.flux2(directoryURL: klein9BDirectory, residency: .automatic)
print(nine.holdsStagesResident, nine.encodesInFloat32)
```

<!-- objc-check: given NSURL *klein9BDirectory = nil; -->
```objc
NFKMLXFlux2 *nine = [NFKMLXFlux2 flux2WithDirectoryURL:klein9BDirectory
                                             residency:NFKMLXResidencyAutomatic error:&error];
```

FLUX.2 [klein] 9B KV runs its references once and reuses their keys and values on every later step.
Its files do not mark it, so the caller says so; it has no guidance and is meant for few steps.

```swift
let kv = try NFKMLXFlux2.flux2(directoryURL: kleinKVDirectory)
kv.cachesReferences = true
kv.steps = 4
let edited = try kv.image(forPrompt: "the same fox, at night", references: [photo])
```

FLUX.2 [dev] is gated, so the end-to-end path is [klein]'s. Its text front end ships: [dev] conditions
on Mistral-Small 3, which `NFKMLXLanguageConfiguration.mistralSmall3` carries and
`NFKMLXFlux2TextEncoder` drives at [dev]'s own layer spacing.

### FLUX 3 Image Klein text-to-image, editing and layout

A FLUX 3 Image Klein release directory in, an image out. The distilled release (`flux-3-image-klein`) is a
flow map that draws in 16 steps without guidance; the base release (`flux-3-image-klein-base`) draws in 50
steps and guides against the negative prompt at 3.5. Both condition on eight layers of a Qwen3-VL 4B text
encoder and decode through FLUX.2's autoencoder. Black Forest Labs asks that prompts go through its prompt
upsampler, `flux-3-image-klein-pup`, a Qwen3.5 9B that rewrites a request into the caption the transformer
was trained on; set it as `promptUpsampler`. A staged release releases the upsampler before the transformer
loads.

```swift
let flux3 = try NFKMLXFlux3.flux3(directoryURL: releaseDirectory)
flux3.promptUpsampler = try NFKMLXFlux3PromptUpsampling(directoryURL: upsamplerDirectory)
let fox = NFKMLXFlux3Box(identifier: "fox", desc: "a red fox", bbox: [0.2, 0.1, 0.9, 0.6])
let image = try flux3.cgImage(forPrompt: "a fox in the snow", negativePrompt: nil, references: [],
                              boxes: [fox], width: 1024, height: 1024, seed: 0)
```

<!-- objc-check: given NSURL *upsamplerDirectory; -->
```objc
NSError *error = nil;
NFKMLXFlux3 *flux3 = [NFKMLXFlux3 flux3WithDirectoryURL:releaseDirectory error:&error];
flux3.promptUpsampler = [[NFKMLXFlux3PromptUpsampling alloc] initWithDirectoryURL:upsamplerDirectory
                                                                            error:&error];
NFKMLXFlux3Box *fox = [[NFKMLXFlux3Box alloc] initWithIdentifier:@"fox" desc:@"a red fox"
                                                            bbox:@[ @0.2, @0.1, @0.9, @0.6 ]];
CGImageRef image = [flux3 imageForPrompt:@"a fox in the snow" negativePrompt:nil references:@[]
                                   boxes:@[ fox ] width:1024 height:1024 seed:0 error:&error];
```

A box's coordinates are `[y_min, x_min, y_max, x_max]` from 0 to 1. An edit passes up to ten reference images
and places an element with `initWithIdentifier:desc:origin:source:target:`, where `origin` names the reference
(`ref_image_0`, …). The upsampler reads references through Qwen3.5's vision tower, which InferKit does not
port, so it refuses an edit; leave `promptUpsampler` nil for one, and the prompt is followed by the box table
the transformer reads. Through the backend, the boxes go under `NFKMLXFlux3ParameterKey.boxes` as box values
or as JSON rows, and the schedule's shift under `NFKMLXFlux3ParameterKey.alpha` (6.93 by
default).

The base release fine-tunes as diffusers' DreamBooth LoRA trainer does; see "Fine-tuning FLUX 3 Image Klein
on your own images". `backendWithDirectoryURL:residency:adapterURLs:strengths:error:` loads the trainer's
file.

### Qwen-Image 2.1 (`NFKMLXQwenImagePipeline`)

Qwen-Image 2.1 is a 7.1B block-causal DiT with a vision-language text encoder. The weights are under
the Qwen Research License, which is non-commercial. `NFKMLXQwenImageGenerator` assembles the whole model
from the release directory and holds it as an `NFKMLXResidency` says. The 16 GB text encoder and the
14 GB transformer do not fit a 32 GB machine together, so `.automatic` stages them there: the encoder
loads, encodes, and is released before the transformer loads. A staged 256×256 image at 4 steps took
29 s on a 32 GB M-series machine.

```swift
let qwen = try NFKMLXQwenImageGenerator.generator(directoryURL: release, residency: .automatic)
let rgba = try qwen.image(forPrompt: "a calico cat asleep on a stack of books",
                          width: 1024, height: 1024, seed: 0)          // [1024, 1024, 4] in 0…1
```

```objc
NFKMLXQwenImageGenerator *qwen = [NFKMLXQwenImageGenerator generatorWithDirectoryURL:releaseDirectory
                                                                            residency:NFKMLXResidencyAutomatic
                                                                                error:&error];
CGImageRef cat = [qwen imageForPrompt:@"a calico cat asleep on a stack of books" negativePrompt:nil
                                width:1024 height:1024 seed:0 error:&error];
```

`guidance` is 1 by default, the reference's: the release is meant to be sampled without guidance, and a
negative prompt guides only above 1. Each stage also loads on its own, and the pipeline chains them:

```swift
let release = URL(fileURLWithPath: "…/Qwen-Image-2.1")

// The transformer is 7.1B in bfloat16, which is the precision it runs at.
let transformer = NFKMLXQwenImage.makeNet(try NFKMLXQwenImage.configuration(
    fromHuggingFace: release.appending(path: "transformer/config.json")))
try NFKMLXQwenImage.loadWeights(into: transformer,
                                fromDirectory: release.appending(path: "transformer"))

let vaeDirectory = release.appending(path: "vae")
let vae = try NFKMLXQwenImageVAE.net(directoryURL: vaeDirectory)
let (mean, deviation) = try NFKMLXQwenImageVAE.latentStatistics(
    fromHuggingFace: vaeDirectory.appending(path: "config.json"))

let pipeline = NFKMLXQwenImagePipeline(transformer: transformer, vae: vae, latentMean: mean,
                                       latentStandardDeviation: deviation)

// The text encoder is Qwen3-VL at the 8B geometry; its tokenizer lives in the release's processor.
let decoder = try NFKMLXQwen3VL.decoder(directoryURL: release.appending(path: "text_encoder"),
                                        precision: .checkpoint)
let tokenizer = NFKMLXLanguage.releaseTokenizer(inDirectory: release.appending(path: "processor"))!
let embeddings = NFKMLXQwenImagePipeline.promptEmbeddings(
    "a calico cat asleep on a stack of books", decoder: decoder, tokenizer: tokenizer)

let image = try pipeline.generate(promptEmbeddings: embeddings, height: 1024, width: 1024, steps: 40)
```

The image comes back `[height, width, 4]` in −1…1, and the fourth channel is the release's own: its
autoencoder reads and writes four channels rather than three. Generation is multi-second per step at
this size; run it off the render thread.

### Z-Image (`NFKMLXZImageGenerator`)

Z-Image is a 6B single-stream DiT conditioned on Qwen3-4B, under the Apache 2.0 license.
`NFKMLXZImageGenerator` assembles it from a diffusers release directory (`Tongyi-MAI/Z-Image-Turbo` or
`Tongyi-MAI/Z-Image`) and holds it as an `NFKMLXResidency` says. The text encoder loads at its stored
bfloat16, about 8 GB, and the transformer at bfloat16, about 12 GB. A 32 GB machine runs the two staged.
Where the transformer does not fit whole, `.automatic` and `.streamed` hold its first main layers and read
the others from the release on every pass; `streamedLayerCount` says how many. A load through the model
catalog counts the request's working memory too, and on a 32 GB machine it streams. The schedule is read
from the release's `scheduler_config.json`.

```swift
let zImage = try NFKMLXZImageGenerator.generator(directoryURL: release, residency: .automatic)
let rgb = try zImage.image(forPrompt: "a red fox walking through fresh snow",
                           width: 1024, height: 1024, seed: 0)          // [1024, 1024, 3] in 0…1
```

```objc
NFKMLXZImageGenerator *zImage = [NFKMLXZImageGenerator generatorWithDirectoryURL:releaseDirectory
                                                                        residency:NFKMLXResidencyAutomatic
                                                                            error:&error];
CGImageRef fox = [zImage imageForPrompt:@"a red fox walking through fresh snow" negativePrompt:nil
                                  width:1024 height:1024 seed:0 error:&error];
```

The defaults are Turbo's published settings: 9 steps, the last of which lands on sigma 0, and a
`guidance` of 0. The base release samples at the reference pipeline's 50 steps and a guidance of 5; above
1 the image guides against the negative prompt, or against an empty one. The sides are multiples of 16.

### SANA (`NFKMLXSANAPipeline`)

SANA is NVIDIA's linear-attention DiT over a Deep-Compression Autoencoder that compresses 32× on each
side, so a 1024-pixel image is a 32×32 latent. `pipeline(directoryURL:)` reads a diffusers release's
`transformer/` at the geometry its `config.json` declares and its `vae/`:

```swift
let sana = try NFKMLXSANAPipeline.pipeline(directoryURL: sanaRelease)
let caption = gemma2(promptTokenIDs)              // NFKMLXGemma2Net.load(directoryURL: sanaRelease/text_encoder)
let image = try sana.generate(promptEmbeds: caption, negativeEmbeds: emptyCaption,
                              latentHeight: 32, latentWidth: 32, steps: 20, guidance: 4.5)   // [1, 1024, 1024, 3]
```

The caption is the release's Gemma 2 text encoder's last hidden state over the prompt's token ids,
`[tokens, 2304]`, which the caller runs. A negative caption turns on classifier-free guidance. The image
comes back in −1…1. `init(transformer:vae:)` chains stages the caller built, such as a transformer loaded
through `NFKMLXSANATransformerNet.loadWeights(into:fromDirectory:)`.

### Fine-tuning SANA on your own pictures

SANA learns a subject or a style from a few pictures and a sentence for each. The adapters are LoRA halves on the query, key,
and value projections of both attentions, as NVlabs' trainer places them.

```swift
let examples = try NFKMLXSANAGenerator.trainingExamples(directoryURL: sanaRelease, images: myPictures,
                                                        captions: myPictures.map { _ in "a photo of sks dog" })
let net = try NFKMLXSANAGenerator.network(directoryURL: sanaRelease)
try NFKMLXSANAGenerator.fineTune(net, examples: { [examples[$0 % examples.count]] }, steps: 500)
try NFKMLXSANAGenerator.saveAdapters(of: net, to: adapterURL)
let backend = try NFKMLXSANAGenerator.backend(directoryURL: sanaRelease, residency: .automatic,
                                              adapterURLs: [adapterURL], strengths: [1])
```

From Objective-C, one call reads the pictures, trains, and writes the adapters:

<!-- objc-check: given NSURL *sanaRelease; NSArray *pictures; NSArray<NSString *> *captions; NSURL *adapterURL; -->
```objc
NFKMLXSANAFineTuneOptions *options = [[NFKMLXSANAFineTuneOptions alloc] init];
options.steps = 500;
NSArray<NSNumber *> *losses = [NFKMLXSANAGenerator fineTuneWithDirectoryURL:sanaRelease
                                                                     images:pictures
                                                                   captions:captions
                                                                    options:options
                                                                  outputURL:adapterURL
                                                                      error:&error];
id<NFKInferenceBackend> tuned = [NFKMLXSANAGenerator backendWithDirectoryURL:sanaRelease
                                                                   residency:NFKMLXResidencyAutomatic
                                                                 adapterURLs:@[adapterURL]
                                                                   strengths:@[@1]
                                                                       error:&error];
```

- Each picture's shorter side is resized to 1024 pixels and its center square cut. `resolution: 512` suits the 512-pixel
  releases and trains in less memory. `cropSeed:` cuts from a random place, and `mirrors: true` adds each mirror image.
- The generator puts its complex human instruction before a prompt by default. The trainer does not;
  `followsHumanInstruction: true` encodes the captions as the generator encodes a prompt.
- The trainer draws noise levels at shift 1 while the release samples at 3. `shift: 3` trains on the levels it samples.

### Stable Diffusion 3 and 3.5 (`NFKMLXSD3Generator`)

`NFKMLXSD3Generator` assembles SD3 Medium or SD3.5 Medium or Large from a diffusers release directory
and holds it as an `NFKMLXResidency` says. The text stage is CLIP-L, OpenCLIP bigG and T5-XXL; T5 runs at
float32 where it fits the working set on its own and at bfloat16 otherwise, and a release without
`text_encoder_3/` conditions on zeros in its place. The transformer loads at bfloat16. The repositories
are gated: the license is accepted once on the Hub.

```swift
let sd3 = try NFKMLXSD3Generator.generator(directoryURL: release, residency: .automatic)
let rgb = try sd3.image(forPrompt: "a red fox walking through fresh snow",
                        width: 1024, height: 1024, seed: 0)             // [1024, 1024, 3] in 0…1
```

```objc
NFKMLXSD3Generator *sd3 = [NFKMLXSD3Generator generatorWithDirectoryURL:releaseDirectory
                                                               residency:NFKMLXResidencyAutomatic
                                                                   error:&error];
CGImageRef fox = [sd3 imageForPrompt:@"a red fox walking through fresh snow" negativePrompt:nil
                               width:1024 height:1024 seed:0 error:&error];
```

`steps` and `guidance` default to the reference pipeline's 28 and 7. Above a guidance of 1 the image
guides against the negative prompt, or against an empty one. The sides are multiples of 16.

### SD3 ControlNet (`NFKMLXSD3ControlNetPipeline`)

A ControlNet steers the SD3 transformer with a spatial control image: edges, depth, pose, or blur. It runs
a partial copy of the transformer over the control image's latent and adds its residuals to the base
blocks. Two released arrangements build from the same type: `.instantXMedium`, the InstantX SD3 Medium
ControlNets (Canny, Pose, Tile), and `.stabilitySD35Large`, Stability's SD3.5 Large ControlNets (Blur,
Canny, Depth). The configuration reader picks the arrangement from the release's `config.json`.

```swift
let base = try NFKMLXSD3Generator.generator(directoryURL: sd35MediumRelease)
let (promptEmbeds, pooled) = try base.promptEmbeddings(for: "a red fox in fresh snow")
let (negativeEmbeds, negativePooled) = try base.promptEmbeddings(for: "")

let controlnet = NFKMLXSD3ControlNetNet(try NFKMLXSD3ControlNetNet.configuration(
    fromHuggingFace: controlnetDirectory.appending(path: "config.json")))
try NFKMLXSD3ControlNetNet.loadWeights(into: controlnet, from: controlnetDirectory)

let pipeline = NFKMLXSD3ControlNetPipeline(transformer: transformer, controlnet: controlnet, vae: vae)
let image = try pipeline.generate(promptEmbeds: promptEmbeds, pooled: pooled,
                                  negativeEmbeds: negativeEmbeds, negativePooled: negativePooled,
                                  controlImage: cannyEdges,               // [1, 1024, 1024, 3] in −1…1
                                  controlnetScale: 0.7, latentHeight: 128, latentWidth: 128)
```

`transformer` and `vae` are the base release's stages: `NFKMLXSD3TransformerNet.loadWeights(into:from:)`
reads its `transformer/` directory, and `NFKMLXStableDiffusionModels.loadVAEWeights(into:from:)` its
autoencoder. `promptEmbeddings(for:)` runs the base release's text stage (CLIP-L, OpenCLIP bigG, and
T5-XXL) and returns the joint sequence `[333, 4096]` and the pooled projection `[2048]`. The image comes back `[1, H, W, 3]` in −1…1, eight pixels per latent
cell. `controlnetScale` weights the residuals, and the negatives guide at `guidance` (7 by default, over
28 steps).

### FLUX.1 [schnell] (`NFKMLXFlux`)

FLUX.1 [schnell] turns a prompt into an image in four steps. `NFKMLXFlux` assembles the whole model
from a diffusers release directory — the 12B transformer, the autoencoder, and the two text encoders
(CLIP-L for the pooled projection, T5-XXL for the sequence) — and `image(forPrompt:)` runs the text
encoding, the flow-match sampler, and the decode.

```objc
NFKMLXFlux *flux = [NFKMLXFlux fluxWithDirectoryURL:releaseDirectory error:&error];   // black-forest-labs/FLUX.1-schnell
CGImageRef image = [flux imageForPrompt:@"a photograph of an astronaut riding a horse on the moon"
                                  width:1024 height:1024 seed:0 error:&error];
```

The text front end is at reference parity against transformers' `CLIPTextModel` and `T5EncoderModel`
(CLIP-L pooled 0.99997, T5-XXL sequence 0.9995), and the transformer at released-weight parity against
diffusers' `FluxTransformer2DModel`.

A release that does not fit the machine whole is staged as FLUX.2 is: CLIP-L and T5-XXL (about 19 GB at
the float32 T5 runs at) load, encode, and are released before the 12B transformer (about 24 GB) loads,
for every image. `.automatic` decides from the machine's working set.

```swift
let staged = try NFKMLXFlux.flux(directoryURL: releaseDirectory, residency: .staged)
print(staged.holdsStagesResident)                       // false
let image = try staged.image(forPrompt: "a red fox in the snow")
```

```objc
NFKMLXFlux *staged = [NFKMLXFlux fluxWithDirectoryURL:releaseDirectory
                                            residency:NFKMLXResidencyStaged error:&error];
```

### FLUX.1 ControlNet (`NFKMLXFluxControlNetPipeline`)

A FLUX.1 [dev] ControlNet steers the transformer with a spatial control image the same way.
`.unionPro` is the InstantX / Shakker-Labs ControlNet-Union-Pro, one network for ten control types, which
a run selects with `controlnetMode`. `.single` is a ControlNet for one control type (Canny, depth).

```swift
let controlnet = NFKMLXFluxControlNetNet(try NFKMLXFluxControlNetNet.configuration(
    fromHuggingFace: controlnetDirectory.appending(path: "config.json")))
try NFKMLXFluxControlNetNet.loadWeights(into: controlnet, from: controlnetDirectory)

let (promptEmbeds, pooled) = try NFKMLXFluxTextEncoder.textEncoder(directoryURL: fluxDevRelease, t5Context: 512)
    .encode(prompt: "a red fox in the snow")
let pipeline = NFKMLXFluxControlNetPipeline(transformer: transformer, controlnet: controlnet, vae: vae)
let image = try pipeline.generate(promptEmbeds: promptEmbeds, pooled: pooled,
                                  controlImage: cannyEdges,               // [1, 1024, 1024, 3] in −1…1
                                  controlnetScale: 0.7, controlnetMode: 0, latentHeight: 128, latentWidth: 128)
```

`transformer` and `vae` are the [dev] release's stages: `NFKMLXFluxTransformerNet.loadWeights(into:from:)`
reads its `transformer/` directory, and `NFKMLXStableDiffusionModels.loadVAEWeights(into:from:)` reads
`vae/diffusion_pytorch_model.safetensors` into `NFKMLXSDAutoencoder(configuration: .flux)`. The latent
sides are even, and the image comes back `[1, H, W, 3]` in −1…1, eight pixels per latent cell.
`controlnetMode` is nil for a single-type ControlNet. `guidance` (3.5 by default) is the distilled
guidance [dev] embeds, so a run takes no negative prompt.

## Image → image

### Bring-your-own MLX image model (`NFKMLXModuleBackend`, Swift)

Supply a `(MLXArray) -> MLXArray` forward closure; the backend bridges the image (a `CGImage` or an
`MTLTexture`) in and out.

```swift
import InferKit
import InferKitMLX
import MLX

let superResolution = NFKMLXModuleBackend(identifier: "sr", isReady: true) { input in
    myModel(input)                                          // [H, W, 3] in 0...1 -> [H, W, 3]
}
let request = NFKInferenceRequest(inputs: [NFKInputImage: sourceCGImage])
let out = try superResolution.runInference(for: request).output(forKey: NFKOutputImage)  // CGImage
```

### Real-ESRGAN ×4 upscaling (`NFKMLXRealESRGAN`, a shipped MLX model)

`NFKMLXRealESRGAN` is a real single-forward model, not a bring-your-own closure: it implements the
Real-ESRGAN generator (RRDBNet) in MLXNN and runs it through `NFKMLXModuleBackend`. Register it once,
then build it by name — from Swift or Objective-C. A downloaded **safetensors** checkpoint makes the
output a true ×4 upscale (with random weights the pipeline runs but the output is not meaningful).

```swift
NFKMLXRealESRGAN.register()                                 // once, at launch
let upscaler = try NFKMLXModelRegistry.backend(named: NFKMLXRealESRGAN.modelName, weightsURL: checkpointURL)
let out = try upscaler.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: plate])).output(forKey: NFKOutputImage)
```

Downloading the checkpoint and building in one call (the Objective-C path MetalForge uses):

```objc
[NFKMLXRealESRGAN register];
NSError *error = nil;
id<NFKInferenceBackend> upscaler =
    [NFKMLXHub backendNamed:@"real-esrgan-x4"
                       repo:@"org/real-esrgan"
                weightsPath:@"RealESRGAN_x4plus.pth"           // .pth or safetensors — both load
                   revision:nil
          cacheDirectoryURL:nil
                      error:&error];
```

The loader matches the reference RRDBNet parameter names (`conv_first.*`, `body.N.rdbM.convK.*`,
`conv_last.*`) and transposes 4-D convolution weights from PyTorch's `[out, in, kH, kW]` to MLX's
`[out, kH, kW, in]`. A PyTorch `.pth` release loads directly (see
[Loading a PyTorch checkpoint directly](#loading-a-pytorch-checkpoint-directly));
`Tools/realesrgan-to-safetensors/convert.py` remains the offline path. `register` adds `real-esrgan-x4` (23 blocks),
`real-esrgan-x4-anime` (6 blocks), and `real-esrgan-x2` (pixel-unshuffle front-end for ×2).

### Depth Anything V2 (`NFKMLXDepthAnything`, a shipped MLX model)

`NFKMLXDepthAnything` is a real single-forward depth model: a DINOv2 ViT encoder and a DPT head in
MLXNN, run through `NFKMLXModuleBackend`. An RGB image in, a grayscale depth map out under
`NFKOutputImage` (near = bright). Register once, build by name, and load a **safetensors** checkpoint
for meaningful depth.

```swift
NFKMLXDepthAnything.register()
let depth = try NFKMLXModelRegistry.backend(named: NFKMLXDepthAnything.modelName, weightsURL: checkpointURL)
let map = try depth.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: frame])).output(forKey: NFKOutputImage)
```

The DINOv2 + DPT key layout is intricate, so `Tools/depth-anything-to-safetensors/convert.py` is
self-validating: it matches every checkpoint key against the layout the module expects and reports
mismatches (adjust with the `remap` on `NFKMLXDepthAnything.loadWeights`). `register` adds all three
sizes — `depth-anything-v2-small` / `-base` / `-large` — via the `NFKMLXDepthConfiguration.small`,
`.base`, and `.large` presets (which set `embedDimensions`, `depth`, `heads`, and the DPT widths).

### Depth Anything 3 (`NFKMLXDepthAnything3`, a shipped MLX model)

`NFKMLXDepthAnything3` predicts depth, a ray map, and the camera. The depth path is an ordinary
backend: an RGB image in, a grayscale depth map out under `NFKOutputImage`, at one of the three
released sizes.

```swift
let depth = try NFKMLXDepthAnything3.backend(variant: .small, weightsURL: checkpointURL)
let map = try depth.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: frame])).output(forKey: NFKOutputImage)
```

The camera and the ray map do not fit a single-image backend, so `NFKMLXDepth3Estimator` carries them.
The focal lengths come back in pixels at the image's own size, so a caller can build an intrinsic
matrix directly.

```swift
let estimator = try NFKMLXDepth3Estimator.estimator(variant: .small, weightsURL: checkpointURL)
let camera = try estimator.camera(for: frame)
let (ray, confidence) = try estimator.rays(for: frame)          // Swift-only: both are MLXArrays
```

A caller who already knows the camera conditions the model on it instead of letting it predict one,
which is what the release's camera encoder is for.

```swift
let known = try estimator.camera(for: frame, knownRotation: rotation, translation: translation,
                                 focalLengthX: 320, focalLengthY: 300)
```

### StableNormal-turbo (`NFKMLXStableNormal`, a shipped MLX model)

`NFKMLXStableNormal` estimates surface normals in one deterministic step over Stable Diffusion 2's
networks. An image in, its normal map out under `NFKOutputImage` at the image's size, each component of the
unit normal mapped from [−1, 1] to 8 bits. An image with alpha is composited on white and its alpha above
128 is the object; outside the object the normals read (1, 1, 1). The release directory holds `unet/`,
`controlnet/`, and `vae/`.

```swift
let normals = try NFKMLXStableNormal.backend(directoryURL: releaseDirectoryURL)
let map = try normals.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: frame])).output(forKey: NFKOutputImage)
```

<!-- objc-check: given NSURL *releaseDirectoryURL; -->
```objc
id<NFKInferenceBackend> normals = [NFKMLXStableNormal backendWithDirectoryURL:releaseDirectoryURL error:&error];
id map = [[normals runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputImage: frame }] error:&error]
          outputForKey:NFKOutputImage];
```

The step runs at 768 on the longer side and resizes back. `backendWithRepo:revision:cacheDirectoryURL:error:`
downloads the release.

### NAFNet restoration (`NFKMLXNAFNet`, a shipped MLX model)

`NFKMLXNAFNet` is a real single-forward restoration network (denoise / deblur) — a U-shaped stack of
NAFBlocks (SimpleGate + Simplified Channel Attention). A degraded image in, the restored image out
under `NFKOutputImage`, at the input resolution (the net pads to a multiple of `2^levels` and crops
back).

```swift
NFKMLXNAFNet.register()
let restore = try NFKMLXModelRegistry.backend(named: NFKMLXNAFNet.modelName, weightsURL: checkpointURL)
let clean = try restore.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: noisy])).output(forKey: NFKOutputImage)
```

`NFKMLXNAFNetConfiguration` sets `width` and the encoder/middle/decoder block counts (the default is
the SIDD denoiser, width 32). `Tools/nafnet-to-safetensors/convert.py` converts the release and renames
`middle_blks` / `ups.N.0` / `sca.1` to the module's keys so it loads directly.

### In-process Core ML image model (`NFKCoreMLBackend`, Objective-C)

Runs any `.mlpackage` / `.mlmodelc`, keyed by the model's own input/output feature names. An
`id<MTLTexture>` input becomes a `CVPixelBuffer`; an image output returns as an `id<MTLTexture>`.

```objc
NSURL *modelURL = [NSURL fileURLWithPath:@"…/StyleTransfer.mlpackage"];
NFKCoreMLBackend *backend = [NFKCoreMLBackend backendWithModelURL:modelURL];
NSError *error = nil;
[backend prepareWithError:&error];

// "image" here is the model's own input feature name.
NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ @"image": inputTexture }];
id<MTLTexture> styled = [[backend runInferenceForRequest:request error:&error] outputForKey:@"stylized"];
```

### Where Core ML actually runs (`NFKComputePlan`, Objective-C)

`MLComputeUnits` is a request. Core ML places an operation the Neural Engine cannot run somewhere else
and reports nothing about having done so, so a model asked for the Neural Engine can run entirely on
the CPU and behave exactly as if it had not. `NFKComputePlan` reads the placement per operation from a
compiled model, without running it.

```objc
NFKCoreMLBackend *backend = [NFKCoreMLBackend backendWithModelURL:modelURL];
backend.computeUnits = MLComputeUnitsAll;     // the default; CPUOnly is zero, so it is set explicitly

// The plan takes an .mlmodelc and the compute units the backend will load with.
NSError *error = nil;
NFKComputePlan *plan = [NFKComputePlan planForCompiledModelAtURL:compiledURL
                                                    computeUnits:backend.computeUnits
                                                           error:&error];
if (plan != nil) {
    NSLog(@"%@", plan.describedPlacement);     // "142 operations: 138 Neural Engine, 4 GPU, 0 CPU, …"
    if (!plan.runsEntirelyOnNeuralEngine) {
        // The operators to work on when tuning a conversion, most frequent first.
        NSLog(@"off the ANE: %@", [plan.operatorNamesOffNeuralEngine componentsJoinedByString:@", "]);
    }
}
```

`neuralEngineFraction` is the single number to watch; one unsupported operator in the middle of a
network splits it and costs more than its own share of the time, because the intermediate results
cross devices.

This needs macOS 14.4 / iOS 17.4 / tvOS 17.4, which is where Core ML began publishing the information.
Check `NFKComputePlan.isAvailable` first: an older system fails with `kNFKError_InferenceUnsupported`
rather than reporting an empty plan, because zero operations on the Neural Engine and "cannot tell" are
different answers. Where the API is unavailable, `powermetrics --samplers ane_power` is the runtime
cross-check, and it needs elevated privileges.

The same in Swift:

```swift
// The ObjC factory imports as a throwing initializer, so a Swift caller writes it as a constructor.
let plan = try NFKComputePlan(forCompiledModelAt: compiledURL, computeUnits: .all)
print(plan.describedPlacement, plan.neuralEngineFraction)
```

### Will this model fit? (`NFKHardwareProfile`, Objective-C)

Loading a model that does not fit is not a polite failure: the process is killed, or the system pages
until the run is useless. Both are decidable first.

```objc
NFKHardwareProfile *machine = NFKHardwareProfile.currentProfile;
NSLog(@"%@", machine.describedMachine);
// "Apple M1 Max (MacBookPro18,2), 8P+2E, 32.0 GB physical, 25.0 GB recommended working set"

// Three different ceilings, and they are not interchangeable:
machine.physicalMemory;             // what is installed
machine.recommendedWorkingSetSize;  // what Metal expects to stay resident — size against THIS
machine.maximumBufferLength;        // the largest single allocation, whatever else is free

// Live, and the one that decides whether a load succeeds right now.
NSInteger free = [NFKHardwareProfile availableMemory];
```

On macOS `availableMemory` counts the free, inactive and purgeable pages the kernel reports, all of
which are reclaimable under pressure. On iOS and tvOS it is the process's own remaining allowance
before the system terminates it, which is the ceiling that actually applies there.

Every reading degrades rather than throwing: an unknown chip reports an empty name and zero counts, so
a profile is still usable on a machine this was never run on.

## Image → 3D object

TripoSR (`NFKMLXTripoSR`) reconstructs an object from one image in a single forward and returns it as
an `NFKMesh` under `NFKOutputMesh`: positions, triangle indices, and a color per vertex. The mesh is a
core value type, so a consumer reads it, and writes it as OBJ, PLY, or GLB, without linking InferKitMLX.
The release's `model.ckpt` loads directly.

```swift
let triposr = try NFKMLXTripoSR.backend(weightsURL: checkpointURL)
let request = NFKInferenceRequest(inputs: [NFKInputImage: photo],
                                  parameters: [NFKMLXTripoSRParameterKey.resolution: 256])
let mesh = try triposr.runInference(for: request).mesh!
try mesh.write(to: outputDirectory.appendingPathComponent("object.glb"))
```

<!-- objc-check: given NSURL *outputDirectory; -->
```objc
id<NFKInferenceBackend> triposr = [NFKMLXTripoSR backendWithWeightsURL:checkpointURL error:&error];
NFKInferenceResult *result = [triposr runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)photo }] error:&error];
NFKMesh *mesh = result.mesh;
[mesh writeToURL:[outputDirectory URLByAppendingPathComponent:@"object.obj"] error:&error];
```

The model expects the object on a plain background. An image with alpha is prepared the way the
reference demo prepares it: cropped to its foreground, framed so the object fills
`NFKMLXTripoSRParameterKey.foregroundRatio` of a square (0.85), and composited on mid-gray. An opaque
image is centered on a mid-gray square of its longer side, so a picture that is not square keeps its
proportions. `.resolution` is the side of the marching-cubes grid (256; its cube sets the
time and memory of the surface pass), `.threshold` the density the surface is drawn at (25), and
`.vertexColors` turns the per-vertex color off. Positions lie in a cube of half-side 0.87 in glTF's
frame: y up, and the object facing +z, so the GLB, OBJ, and PLY open upright in a y-up viewer.

`NFKMesh` reads the three formats it writes (`meshWithContentsOfURL:error:`), exposes each attribute as a
packed float32 array with typed accessors (`positionAtIndex:`, `colorAtIndex:`, `faceAtIndex:`), and
crosses the plugin and server wire as its PLY bytes, or as its GLB when it carries a material.

Stable Fast 3D (`NFKMLXStableFast3D`) returns a UV-textured mesh instead: texture coordinates, vertex
normals, and an `NFKMeshMaterial` holding a base color texture, a tangent-space normal texture, and the
estimated roughness and metalness. The GLB embeds the textures, so a viewer shows the object as baked.
The release directory holds the checkpoint (`model.safetensors`) and, beside it, the tetrahedral grid
the surface is extracted on (`160_tets.npz`, from the release's code repository).

```swift
let stableFast3D = try NFKMLXStableFast3D.backend(directoryURL: releaseDirectoryURL)
let request = NFKInferenceRequest(inputs: [NFKInputImage: photo],
                                  parameters: [NFKMLXStableFast3DParameterKey.textureResolution: 1024])
let textured = try stableFast3D.runInference(for: request).mesh!
let roughness = textured.material?.roughnessFactor
try textured.write(to: outputDirectory.appendingPathComponent("object.glb"))
```

<!-- objc-check: given NSURL *outputDirectory; NSURL *releaseDirectoryURL; -->
```objc
id<NFKInferenceBackend> stableFast3D = [NFKMLXStableFast3D backendWithDirectoryURL:releaseDirectoryURL error:&error];
NFKInferenceResult *textured = [stableFast3D runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)photo }] error:&error];
NFKMeshMaterial *material = textured.mesh.material;
NSData *baseColorPNG = material.baseColorTexture.data;
[textured.mesh writeToURL:[outputDirectory URLByAppendingPathComponent:@"object.glb"] error:&error];
```

The model expects a cut-out: an image with alpha is cropped to its foreground and framed on gray as the
reference demo frames it (`NFKMLXStableFast3DParameterKey.foregroundRatio`, 0.85), after Pillow's
resize of the RGBA image to 512. The release's demo removes an opaque image's background first, which
the backend does not; pass a cut-out, such as a foreground mask from the core's Vision backend. The
textures are PNG unless `.textureFormat` asks for the release's JPEG, the atlas is
`.textureResolution` on a side (1024), and `.estimateIllumination` adds the illumination head's 24
light amplitudes under `NFKMLXStableFast3DOutputKey.illuminationAmplitudes`.

SPAR3D (`NFKMLXSPAR3D`) reconstructs the same kind of textured mesh through a point cloud: a diffusion
model samples 512 colored points from the image, and the reconstruction reads them beside the image. The
points come back under `NFKOutputPointCloud` in the mesh's frame. Passing a cloud under
`NFKInputPointCloud` reconstructs from it in place of a new sample, which is how an edit to the points
(a moved part, a filled gap) reshapes the object. `NFKParameterSeed` and `NFKParameterGuidanceScale` (3)
set the sampler; the Stable Fast 3D keys set the rest, with `foregroundRatio` the framing's scale (1.3)
and `threshold` 9.5. `.estimateIllumination` adds the lighting as a float image under
`NFKMLXSPAR3DOutputKey.environmentMap`.

```swift
let spar3D = try NFKMLXSPAR3D.backend(directoryURL: releaseDirectoryURL)
let first = try spar3D.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: photo]))
let points = first.output(forKey: NFKOutputPointCloud) as! NFKPointCloud
// …edit the points, keeping their colors…
let reshaped = try spar3D.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: photo, NFKInputPointCloud: points]))
try reshaped.mesh!.write(to: outputDirectory.appendingPathComponent("object.glb"))
```

<!-- objc-check: given NSURL *outputDirectory; NSURL *releaseDirectoryURL; -->
```objc
id<NFKInferenceBackend> spar3D = [NFKMLXSPAR3D backendWithDirectoryURL:releaseDirectoryURL error:&error];
NFKInferenceResult *first = [spar3D runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)photo }] error:&error];
NFKPointCloud *points = [first outputForKey:NFKOutputPointCloud];
NFKInferenceResult *reshaped = [spar3D runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)photo, NFKInputPointCloud: points }] error:&error];
[reshaped.mesh writeToURL:[outputDirectory URLByAppendingPathComponent:@"object.glb"] error:&error];
```

TRELLIS (`NFKMLXTrellisFactory`) generates the object in two sampled stages and returns it twice: an
`NFKMesh` with a color per vertex under `NFKOutputMesh`, and 3D Gaussians as an `NFKGaussianSplats` under
`NFKOutputGaussianSplats`. The image release reads its directory (`microsoft/TRELLIS-image-large`) and
DINOv2 ViT-L/14 with registers (`dinov2_vitl14_reg4_pretrain.pth`, from Meta's server); the download
factory fetches both.

```swift
let trellis = try NFKMLXTrellisFactory.backend(directoryURL: releaseDirectoryURL, encoderWeightsURL: dinov2URL,
                                               residency: .automatic)
let generated = try trellis.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: photo],
                                                                  parameters: [NFKParameterSeed: 42]))
try generated.mesh!.write(to: outputDirectory.appendingPathComponent("object.glb"))
try generated.gaussianSplats!.write(to: outputDirectory.appendingPathComponent("object.ply"))
```

<!-- objc-check: given NSURL *outputDirectory; NSURL *releaseDirectoryURL; NSURL *dinov2URL; -->
```objc
id<NFKInferenceBackend> trellis = [NFKMLXTrellisFactory backendWithDirectoryURL:releaseDirectoryURL encoderWeightsURL:dinov2URL
                                                                     residency:NFKMLXResidencyAutomatic error:&error];
NFKInferenceResult *generated = [trellis runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)photo }] error:&error];
NFKGaussianSplats *splats = generated.gaussianSplats;
[splats writeToURL:[outputDirectory URLByAppendingPathComponent:@"object.ply"] error:&error];
```

The image is cropped to its alpha's box widened by a fifth and resized to 518, as the release prepares it;
an opaque image is used whole, so pass a cut-out. A text release reads a prompt under `NFKInputPrompt`
instead: `backendWithVariant:directoryURL:imageReleaseDirectoryURL:textEncoderDirectoryURL:residency:error:`
takes its directory, the image release's (whose decoders it shares), and CLIP ViT-L/14's
(`openai/clip-vit-large-patch14`). `NFKMLXTrellisParameterKey` sets each stage's steps (25) and guidance
(5 for the image release, 7.5 for text), and `.outputs` limits the decoding to one of the two keys. The
Gaussians' PLY is the layout 3D Gaussian splatting viewers read, in their frame.

Hi3DGen (`NFKMLXHi3DGenFactory`) generates the object from the image's normal map. BiRefNet cuts out an
opaque image, StableNormal-turbo estimates the normals, and TRELLIS's two stages run on the normal map with
Hi3DGen's own flows. The result holds the vertex-colored `NFKMesh` under `NFKOutputMesh` and the 1024² normal
map under `NFKOutputImage`. The directory factory reads the Hi3DGen release (`Stable-X/trellis-normal-v0-1`),
StableNormal-turbo's (`Stable-X/yoso-normal-v1-8-1`), DINOv2 ViT-L/14 with registers, and BiRefNet's
`model.safetensors`; the download factory fetches all four.

```swift
let hi3dgen = try NFKMLXHi3DGenFactory.backend(directoryURL: releaseDirectoryURL, normalDirectoryURL: normalsDirectoryURL,
                                               encoderWeightsURL: dinov2URL, birefnetWeightsURL: birefnetURL,
                                               residency: .automatic)
let object = try hi3dgen.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: photo]))
try object.mesh!.write(to: outputDirectory.appendingPathComponent("object.glb"))
```

<!-- objc-check: given NSURL *outputDirectory; NSURL *releaseDirectoryURL; NSURL *normalsDirectoryURL; NSURL *dinov2URL; NSURL *birefnetURL; -->
```objc
id<NFKInferenceBackend> hi3dgen = [NFKMLXHi3DGenFactory backendWithDirectoryURL:releaseDirectoryURL
                                                              normalDirectoryURL:normalsDirectoryURL
                                                               encoderWeightsURL:dinov2URL
                                                              birefnetWeightsURL:birefnetURL
                                                                       residency:NFKMLXResidencyAutomatic error:&error];
NFKInferenceResult *object = [hi3dgen runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)photo }] error:&error];
[object.mesh writeToURL:[outputDirectory URLByAppendingPathComponent:@"object.glb"] error:&error];
```

The sampler runs the release app's settings: 50 structure steps and 6 latent steps, both at guidance 3.
`NFKMLXTrellisParameterKey` overrides them, and `NFKParameterSeed` sets the noise (42).

TripoSG (`NFKMLXTripoSGFactory`) samples an unordered set of latent tokens with a rectified-flow transformer
conditioned on DINOv2's tokens of the image, and its autoencoder's decoder answers occupancy queries over the set.
The result holds the surface as an `NFKMesh` under `NFKOutputMesh`, in glTF's frame. The directory factory reads
the release (`VAST-AI/TripoSG`) and BiRefNet's `model.safetensors`, whose mask cuts out an image without a
usable alpha; the download factory fetches both. TripoSG-scribble (`VAST-AI/TripoSG-scribble`) reads a scribble under
`NFKInputImage` and a prompt under `NFKInputPrompt`, and no BiRefNet.

```swift
let tripoSG = try NFKMLXTripoSGFactory.backend(directoryURL: releaseDirectoryURL, birefnetWeightsURL: birefnetURL,
                                               residency: .automatic)
let surface = try tripoSG.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: photo],
                                                                parameters: [NFKMLXTripoSGParameterKey.faces: 50_000]))
try surface.mesh!.write(to: outputDirectory.appendingPathComponent("object.glb"))
```

<!-- objc-check: given NSURL *outputDirectory; NSURL *scribbleDirectoryURL; CGImageRef scribble = NULL; -->
```objc
id<NFKInferenceBackend> scribbler = [NFKMLXTripoSGFactory backendWithVariant:NFKMLXTripoSGVariantScribble
                                                                directoryURL:scribbleDirectoryURL
                                                          birefnetWeightsURL:nil
                                                                   residency:NFKMLXResidencyAutomatic error:&error];
NFKInferenceRequest *sketch = [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)scribble, NFKInputPrompt: @"a teapot" }];
NFKInferenceResult *surface = [scribbler runInferenceForRequest:sketch error:&error];
[surface.mesh writeToURL:[outputDirectory URLByAppendingPathComponent:@"object.glb"] error:&error];
```

The image release samples 50 steps at guidance 7 and extracts the surface by dual marching cubes over an octree
of depth 9; scribble samples 16 steps without guidance and extracts by hierarchical marching cubes at depth 8.
`NFKMLXTripoSGParameterKey` overrides each (`.steps`, `.guidance`, `.extraction`, `.octreeDepth`), `.faces`
simplifies the mesh to that face count, and `NFKParameterSeed` sets the noise (42).

MIDI-3D (`NFKMLXMIDI3DFactory`) generates a scene's objects from a photograph and its segmentation. The
segmentation is a label map under `NFKInputMask` whose luminance names each pixel's object, 0 for none. The result
holds one `NFKMesh` per object under `NFKOutputMeshes`, in ascending label order and in one frame, and their merge
under `NFKOutputMesh`. The directory factory reads the release (`VAST-AI/MIDI-3D`); the download factory fetches it.

<!-- objc-check: given NSURL *outputDirectory; NSURL *midi3DDirectoryURL; CGImageRef labelMap = NULL; -->
```objc
id<NFKInferenceBackend> scene = [NFKMLXMIDI3DFactory backendWithDirectoryURL:midi3DDirectoryURL
                                                                   residency:NFKMLXResidencyAutomatic error:&error];
NFKInferenceRequest *segmented = [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)photo,
                                                                           NFKInputMask: (__bridge id)labelMap }];
NFKInferenceResult *objects = [scene runInferenceForRequest:segmented error:&error];
[objects.meshes enumerateObjectsUsingBlock:^(NFKMesh *mesh, NSUInteger index, BOOL *stop) {
	[mesh writeToURL:[outputDirectory URLByAppendingPathComponent:[NSString stringWithFormat:@"object-%lu.glb", (unsigned long)index]]
			   error:NULL];
}];
```

The sampler runs 50 steps at guidance 7, and each object's extraction reads a grid of 2^8 + 1 points a side, twice.
`NFKMLXMIDI3DParameterKey` overrides them (`.steps`, `.guidance`, `.octreeDepth`), `.padsImage` grows the image about
objects near its border first, and `NFKParameterSeed` sets the noise (42).

A backend built with a grounded segmentation reads phrases under `NFKInputPrompt` where a request carries no label
map, and segments the photograph as the release's demo does.

<!-- objc-check: given NSURL *midi3DDirectoryURL; NFKMLXGroundedSegmentation *segmentation; -->
```objc
id<NFKInferenceBackend> prompted = [NFKMLXMIDI3DFactory backendWithDirectoryURL:midi3DDirectoryURL
                                                                      residency:NFKMLXResidencyAutomatic
                                                                   segmentation:segmentation error:&error];
NFKInferenceResult *named = [prompted runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{
    NFKInputImage: (__bridge id)photo, NFKInputPrompt: @"chair, table, potted plant" }] error:&error];
```

### Simplifying a mesh (`NFKMeshSimplifier`)

A generated mesh holds hundreds of thousands of faces. `meshBySimplifyingToFaceCount:options:error:`
reduces it by quadric-error edge collapse (Garland and Heckbert): each vertex sums its faces' planes, the
edge whose merged vertex strays least from them collapses first, and collapses continue until the face
count reaches the target. The default options weld vertices within 1/10000 of the bounding box's
diagonal first and follow the defaults MeshLab's decimation documents; `preservesNormalOrientation` rejects
collapses that flip a face, and `preservesBoundary` keeps an open mesh's rim in place. Normals, colors,
and texture coordinates interpolate along each collapsed edge, and the material carries over. The core
simplifies on the CPU, so a consumer reduces a mesh without linking InferKitMLX.

```swift
let options = NFKMeshSimplifierOptions()
options.preservesNormalOrientation = true
let simplified = try mesh.simplified(toFaceCount: 200, options: options)
let glb = simplified.glbData()
```

<!-- objc-check: given NFKMesh *mesh; -->
```objc
NFKMeshSimplifierOptions *options = [[NFKMeshSimplifierOptions alloc] init];
options.preservesNormalOrientation = YES;
NFKMesh *simplified = [mesh meshBySimplifyingToFaceCount:200 options:options error:&error];
NSData *glb = simplified.GLBData;
```

A closed mesh's face count is even, so an odd target is reached one below it. A textured mesh sets
`mergeDistanceFraction` to 0, because the weld joins the coincident vertices along a texture seam.

### Point clouds (`NFKPointCloud`)

A backend that samples points on the way to its object returns them as an `NFKPointCloud` under
`NFKOutputPointCloud`, and a backend that builds its object from points reads them under
`NFKInputPointCloud`. A point has a position and an optional normal and sRGB color, each three packed
float32s, in `NFKMesh`'s frame. `PLYData` writes a binary PLY with the colors as float, so a cloud read
back from its own file is the cloud written; `pointCloudWithPLYData:error:` reads the vertices of any
PLY that `NFKMesh` reads, which lets a point cloud edited in another tool go back in as an input.

```swift
let cloud = try NFKPointCloud(positions: positions, normals: nil, colors: colors)
let ply = cloud.plyData()
let edited = try NFKPointCloud(plyData: ply)
let request = NFKInferenceRequest(inputs: [NFKInputPointCloud: edited])
```

<!-- objc-check: given NSData *positions; NSData *colors; -->
```objc
NFKPointCloud *cloud = [[NFKPointCloud alloc] initWithPositions:positions normals:nil colors:colors error:&error];
NSData *ply = cloud.PLYData;
NFKPointCloud *edited = [NFKPointCloud pointCloudWithPLYData:ply error:&error];
NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputPointCloud: edited }];
```

On the native route and in `NFKValueCoding`'s JSON, a cloud is a `pointCloud` object carrying its count
and its PLY, inline as base64 or as a file beside the JSON.

## Image → image + mask

`NFKMLXMattingBackend` runs a bring-your-own MLX matting model (a keyer, a background remover). The
plate under `NFKInputImage` and an optional hint under `NFKInputMask` become tensors; the forward
returns `[H, W, 4]` (straight foreground + alpha matte).

```swift
import InferKit
import InferKitMLX
import MLX

var configuration = NFKMattingConfiguration()
configuration.emitsMatte = true                            // also return the matte on its own
configuration.tileSize = 1024                              // process a large plate in tiles
configuration.imageOptions.premultiply = false             // straight foreground (default)
configuration.outputsTexture = false                       // CGImage out (true for MTLTexture)

let keyer = NFKMLXMattingBackend(identifier: "keyer", configuration: configuration) { plate, hint in
    greenFormer(plate, hint)                               // -> [H, W, 4]
}

let request = NFKInferenceRequest(inputs: [NFKInputImage: plateCGImage,
                                           NFKInputMask: trimapCGImage])
let result = try keyer.runInference(for: request)
let composited = result.output(forKey: NFKOutputImage)     // RGBA: foreground + alpha
let matte = result.output(forKey: NFKOutputMask)           // gray matte on its own
```

The plate and hint may equally be `MTLTexture`s from a Metal pipeline, and `outputsTexture` returns
`MTLTexture`s — no CGImage detour.

### Finishing a matte

`NFKMLXMatteRefiner` finishes any matting model's matte: clip levels that spare the plate's edges,
gamma, speck removal and hole filling, the guided filter against the plate, growth or shrinkage by a
disc, a feather, and garbage and core mattes. Every setting starts neutral, so a new refiner returns
the matte unchanged. `NFKMLXMatteOperations` holds each step as a Swift function on `MLXArray`, along
with edge decontamination (multi-level foreground estimation), light wrap, additive keying, and source
passthrough. `NFKMLXMatteTemporalBlender` steadies a clip's mattes where the picture holds still.

```swift
let refiner = NFKMLXMatteRefiner()
refiner.clipBlack = 0.05                                 // near-transparent goes to 0
refiner.clipWhite = 0.95                                 // near-solid goes to 1
refiner.edgeProtectionRadius = 2                         // except along the plate's edges
refiner.minimumSpeckArea = 400                           // drop tracking markers
refiner.maximumHoleArea = 200                            // close small holes
refiner.guidedFilterRadius = 8                           // carry the plate's edges into the matte
let matte = refiner.refined(alpha, plate: plate)         // [H, W, 1] and [H, W, 3] MLXArrays

let colors = NFKMLXMatteOperations.estimatedColors(image: plate, alpha: matte)   // edge decontamination
let blender = NFKMLXMatteTemporalBlender()               // one per clip; reset() at a cut
let steady = blender.blended(matte, plate: plate)
```

From Objective-C the refiner takes the images a matting backend returns:

<!-- objc-check: given id matte = nil; id background = nil; -->
```objc
NSError *error = nil;
NFKMLXMatteRefiner *refiner = [[NFKMLXMatteRefiner alloc] init];
refiner.clipBlack = 0.05;
refiner.clipWhite = 0.95;
refiner.minimumSpeckArea = 400;
refiner.guidedFilterRadius = 8;
CGImageRef refined = [refiner refineMatte:matte plate:plate garbageMatte:nil coreMatte:nil error:&error];
CGImageRef foreground = [refiner decontaminatedForegroundForPlate:plate matte:(__bridge id)refined error:&error];
CGImageRef composite = [refiner compositeForeground:(__bridge id)foreground
                                              matte:(__bridge id)refined
                                     overBackground:background
                                    lightWrapRadius:12
                                  lightWrapStrength:0.5
                                              error:&error];

NFKMLXMatteTemporalBlender *blender = [[NFKMLXMatteTemporalBlender alloc] init];   // one per clip
CGImageRef steady = [blender blendMatte:(__bridge id)refined plate:plate error:&error];
```

### U²-Net background removal (`NFKMLXU2Net`, a shipped MLX model)

`NFKMLXU2Net` is a real salient-object / background-removal network (a nested U of Residual U-blocks),
run through the matting backend: the plate stays as the straight foreground and the saliency map
becomes the alpha, so it produces a cutout with no hint needed. `register` adds the full `u2net` and
the light `u2netp`.

```objc
[NFKMLXU2Net register];
NSError *error = nil;
id<NFKInferenceBackend> cutout = [NFKMLXModelRegistry backendNamed:@"u2net" weightsURL:weightsURL error:&error];
NFKInferenceResult *result = [cutout runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputImage: plate }] error:&error];
id foreground = [result outputForKey:NFKOutputImage];      // RGBA cutout
id matte = [result outputForKey:NFKOutputMask];            // the alpha on its own
```

`Tools/u2net-to-safetensors/convert.py` converts `u2net.pth` / `u2netp.pth` and renames each RSU
block's `rebnconvN` convolutions to the module's `enc`/`dec` keys, so the file loads directly.

`NFKMLXISNet` is the successor the same authors published: the same Residual U-blocks behind a
stride-2 stem, wider stages, and six separate side maps instead of a fused one. It loads a released
`.pth` directly and runs the same matting contract under the name `isnet`.

```objc
[NFKMLXISNet register];
id<NFKInferenceBackend> dichotomous = [NFKMLXISNet backendWithWeightsURL:weightsURL error:&error];
NFKInferenceResult *cut = [dichotomous runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputImage: plate }] error:&error];
id alpha = [cut outputForKey:NFKOutputMask];
```

### Segment Anything (`NFKMLXSAM`, a shipped MLX model)

`NFKMLXSAM` is promptable segmentation: a ViT image encoder, a prompt encoder, and a two-way-transformer
mask decoder. Run through the matting backend — the plate under `NFKInputImage` and a click point under
the `NFKSAMPointKey` parameter (`NFKMLXSAMParameterKey.point` from Objective-C; pixels, defaults to the center) → the mask as alpha under `NFKOutputImage`
and on its own under `NFKOutputMask`.

```swift
NFKMLXSAM.register()
let sam = try NFKMLXModelRegistry.backend(named: NFKMLXSAM.modelName, weightsURL: checkpointURL)
let result = try sam.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: plate]))
let mask = result.output(forKey: NFKOutputMask)
```

The ViT encoder uses real windowed attention (with global-attention layers) and decomposed
relative-position embeddings, matching the reference; `Tools/sam-to-safetensors/convert.py --list-keys`
covers the remaining block/neck key remap.

SAM 2 and SAM 2.1 ship as `NFKMLXSAM2`, registered as `sam2`, over the same plate-and-click contract.
A clip is tracked rather than segmented frame by frame: one session carries the memory of what came
before, and a frame without clicks reads it.

```swift
let net = NFKMLXSAM2.makeTracker(variant: .tiny, release: .sam21)
try NFKMLXSAM2.loadWeights(into: net, from: checkpointURL)

let session = NFKMLXSAM2TrackerSession(frameCount: frames.count)
for (index, frame) in frames.enumerated() {
    // The click is in pixels of the model's 1024-square input, on the frame that starts the track.
    let prediction = net.track(image: frame, frameIndex: index,
                               points: index == 0 ? [(512, 512, 1)] : nil, session: session)
    masks.append(sigmoid(prediction.maskLogits))
}
```

SAM 3 takes a prompt in words instead of a click, and returns every instance the words name. Its
three networks load from one released checkpoint, and `detect` returns masks, boxes, a logit per
query, and a single presence logit saying whether the prompt names anything in the plate at all.
Box prompts and video tracking are not ported.

```swift
let sam3 = try NFKMLXSAM3.makeImageModel(fromHuggingFace: configURL)
try NFKMLXSAM3.loadWeights(into: sam3, from: checkpointURL)

// `ids` is the prompt through a CLIP tokenizer, padded to the trained 32-position context, and
// `valid` marks the real tokens.
let found = sam3.detect(image: plate, tokens: ids, valid: valid)
let keep = (0 ..< found.logits.dim(1)).filter { found.logits[0, $0].item(Float.self) > 0 }
```

### RF-DETR detection (`NFKMLXRFDetr`, a shipped MLX model)

`NFKMLXRFDetr` is Roboflow's RF-DETR detector: a windowed DINOv2 backbone under a Group-DETR decoder.
The image goes under `NFKInputImage`, and the boxes come back as `NFKDetection`s under
`NFKOutputDetections`, normalized 0…1 with a top-left origin. The decoder predicts one box per query, so
no non-max suppression runs.

```swift
let detector = try NFKMLXRFDetr.backend(variant: .nano, weightsURL: checkpointURL, labels: cocoLabels)
let result = try detector.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: photo]))
let boxes = result.detections ?? []                      // [NFKDetection]: label, confidence, boundingBox
```

Every released size is a variant, `.nano` through `.large`, and `.base` is the default. A checkpoint fits
only its own size. `backend(variant:repo:weightsPath:revision:cacheDirectoryURL:labels:)` downloads the
checkpoint first.

The image resizes to the square input without antialiasing, as the `rfdetr` package resizes and the
checkpoints train. `NFKMLXDetectionParameterKey.antialiasedResize` switches one request, detection or
segmentation, to the antialiased resize of transformers' `RfDetrImageProcessor`.

```swift
let smooth = NFKInferenceRequest(inputs: [NFKInputImage: photo],
                                 parameters: [NFKMLXDetectionParameterKey.antialiasedResize: true])
let smoothBoxes = try detector.runInference(for: smooth).detections ?? []
```

### RF-DETR instance segmentation (`NFKMLXRFDetrSegmentation`, a shipped MLX model)

`NFKMLXRFDetrSegmentation` adds a mask head to the RF-DETR detector. The image goes under
`NFKInputImage`. The instances come back under `NFKOutputDetections`, and the per-pixel maximum over
their masks under `NFKOutputMask`. As in the detector, no non-max suppression runs.

```swift
let segmenter = try NFKMLXRFDetrSegmentation.backend(variant: .nano, weightsURL: checkpointURL, labels: cocoLabels)
let result = try segmenter.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: photo]))
let instances = result.detections                        // [NFKDetection]
let foreground = result.output(forKey: NFKOutputMask)    // every instance's mask, combined

// Each instance's own mask comes from the network: [K, h, w] probabilities at the mask resolution,
// one for each detection, in the same order.
let net = NFKMLXRFDetrSegmentationNet(.segNano)
try NFKMLXRFDetr.loadWeights(into: net, from: checkpointURL)
let (found, masks) = net.segment(try NFKMLXTrainingData.tensor(photo), labels: cocoLabels)
```

Every released `Roboflow/rf-detr-seg-*` size is a variant, `.nano` through `.extraExtraLarge`. A
checkpoint fits only its own size.

### Teaching RF-DETR your own classes

RF-DETR trains on images with a box for each object, and the segmentation releases with a mask beside each box.
The objective, the optimizer's groups, and the moving average are the `rfdetr` package's.

```swift
let names = ["ship", "buoy", "gull"]
let net = try NFKMLXRFDetr.network(variant: .nano, classCount: names.count, weightsURL: checkpointURL)
let side = net.config.inputResolution

try NFKMLXRFDetr.fineTune(net, batches: { step in
    let members = (0 ..< 4).map { mySet[(step * 4 + $0) % mySet.count] }
    return try NFKMLXRFDetrBatch(images: members.map(\.image), detections: members.map(\.objects), resolution: side)
}, steps: 2000)
try NFKMLXRFDetr.save(net, labels: names, toDirectory: tuned)
let detector = try NFKMLXRFDetr.backend(variant: .nano, weightsURL: tuned.appendingPathComponent("model.safetensors"),
                                        labels: nil)
```

An object is an `NFKDetection`: `classIndex` names the class and `boundingBox` the place, normalized with a
top-left origin. From Objective-C, one call loads the release, trains, and writes the directory:

<!-- objc-check: given NSArray *photos; NSArray<NSArray<NFKDetection *> *> *objects; NSArray<NSArray *> *objectMasks; NSURL *tunedDirectory; -->
```objc
NFKMLXRFDetrFineTuneOptions *options = [[NFKMLXRFDetrFineTuneOptions alloc] init];
options.steps = 2000;
options.batchSize = 4;
NSArray<NSString *> *names = @[ @"ship", @"buoy", @"gull" ];
NSArray<NSNumber *> *losses = [NFKMLXRFDetrFineTuning fineTuneWithSegmentationVariant:NFKMLXRFDetrSegmentationVariantNano
                                                                          weightsURL:checkpointURL
                                                                              images:photos
                                                                          detections:objects
                                                                               masks:objectMasks
                                                                          classNames:names
                                                                             options:options
                                                                  outputDirectoryURL:tunedDirectory
                                                                               error:&error];
NSURL *tunedWeights = [tunedDirectory URLByAppendingPathComponent:@"model.safetensors"];
id<NFKInferenceBackend> tuned = [NFKMLXRFDetrSegmentation backendWithVariant:NFKMLXRFDetrSegmentationVariantNano
                                                                  weightsURL:tunedWeights
                                                                      labels:nil
                                                                       error:&error];
```

- `fineTuneWithVariant:weightsURL:images:detections:classNames:options:outputDirectoryURL:error:` trains a
  detector, without masks.
- The package trains at random scales with flips and crops. The images here train as they arrive, so augment
  them beforehand, their boxes and masks with them.
- An image without objects teaches the network what to leave alone.
- `trainable: .allButTheBackbone` (`freezesBackbone = YES`) holds the backbone, for a small set.
- The network a run leaves is the weights' moving average. It follows slowly: a run under a few hundred steps
  wants `averagesWeights: false`.

### Thresholds and lengths a request sets

The detectors read their score threshold under `NFKMLXDetectionParameterKey.confidenceThreshold`, and
the ones that run non-max suppression (YOLOv8, YOLOv9, YOLO11, YOLO12, RetinaFace) their overlap under
`.overlapThreshold`. The voice activity detectors read `NFKMLXVoiceActivityParameterKey.speechThreshold`.
Silero VAD also reads the options it forms spans with, as `get_speech_timestamps` does: `.exitThreshold`,
`.minimumSpeechSeconds`, `.minimumSilenceSeconds`, and `.speechPadSeconds`. TrOCR and Sa2VA read their
output length under `NFKParameterMaxTokens`. Each applies to one request, and the catalog declares each as
an option at the model's default.

```swift
let confident = NFKInferenceRequest(inputs: [NFKInputImage: photo],
                                    parameters: [NFKMLXDetectionParameterKey.confidenceThreshold: 0.6,
                                                 NFKMLXDetectionParameterKey.overlapThreshold: 0.5])
let boxes = try detector.runInference(for: confident).detections ?? []
let speech = NFKInferenceRequest(inputs: [NFKInputAudio: clip],
                                 parameters: [NFKMLXVoiceActivityParameterKey.speechThreshold: 0.7])
let spans = NFKInferenceRequest(inputs: [NFKInputAudio: clip],
                                parameters: [NFKMLXVoiceActivityParameterKey.exitThreshold: 0.3,
                                             NFKMLXVoiceActivityParameterKey.minimumSpeechSeconds: 0.5,
                                             NFKMLXVoiceActivityParameterKey.minimumSilenceSeconds: 0.3,
                                             NFKMLXVoiceActivityParameterKey.speechPadSeconds: 0.1])
let longLine = NFKInferenceRequest(inputs: [NFKInputImage: lineCrop], parameters: [NFKParameterMaxTokens: 128])
```

### Arbitrary style transfer (`NFKMLXAdaIN`, a shipped MLX model)

`NFKMLXAdaIN` stylizes a photograph with any style image, where `NFKMLXStyleTransfer` bakes one style
into each checkpoint. A normalized VGG-19 encodes both images, adaptive instance normalization moves
the content features onto the style's per-channel statistics, and a mirrored decoder inverts the
result. The reference publishes the encoder and the decoder as separate files, so the factory takes
both. The content image goes under `NFKInputImage`, the style image under `NFKInputControl`, and
`NFKParameterStrength` blends between the content reconstruction and the full transfer.

```swift
let stylizer = try NFKMLXAdaIN.backend(encoderURL: vggURL, decoderURL: decoderURL)
let request = NFKInferenceRequest(inputs: [NFKInputImage: photo, NFKInputControl: painting],
                                  parameters: [NFKParameterStrength: NSNumber(value: 0.8)])
let stylized = try stylizer.runInference(for: request).output(forKey: NFKOutputImage)
```

### LaMa inpainting (`NFKMLXLaMa`, a shipped MLX model)

`NFKMLXLaMa` is a real single-forward inpainter built on Fast Fourier Convolutions (each layer runs a
spatial branch and an FFT-based spectral branch). The plate goes under `NFKInputImage`, the mask under
`NFKInputMask` (white regenerates), and the inpainted image returns under `NFKOutputImage`.

```swift
NFKMLXLaMa.register()
let inpainter = try NFKMLXModelRegistry.backend(named: NFKMLXLaMa.modelName, weightsURL: checkpointURL)
let filled = try inpainter.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: plate, NFKInputMask: hole]))
    .output(forKey: NFKOutputImage)
```

The big-lama checkpoint stores the generator in a flat `model.N` sequence; `Tools/lama-to-safetensors/convert.py`
extracts and converts it, and the reference names map to the module's names with the `remap` on
`NFKMLXLaMa.loadWeights` (a validation-sweep task). The FFT uses orthogonal normalization; reflection
padding is approximated with edge padding.

## Many tensors in and out

`NFKMLXTensorBackend` is the general case: several named image inputs in, several out (a compositing
model reading a foreground and a background, a model returning both an image and a mask).

```swift
import InferKit
import InferKitMLX
import MLX

let configuration = NFKMLXTensorConfiguration(
    inputs: [
        NFKMLXTensorPort(key: NFKInputImage, tensorName: "foreground", channels: 4),
        NFKMLXTensorPort(key: NFKInputMask, tensorName: "background", channels: 3),
    ],
    outputs: [
        NFKMLXTensorPort(key: NFKOutputImage, tensorName: "composite"),
        NFKMLXTensorPort(key: NFKOutputMask, tensorName: "matte"),
    ])

let backend = NFKMLXTensorBackend(identifier: "compositor", configuration: configuration) { inputs in
    let (composite, matte) = compose(inputs["foreground"]!, inputs["background"]!)
    return ["composite": composite, "matte": matte]
}
```

### RIFE frame interpolation (`NFKMLXRIFE`, a shipped MLX model)

`NFKMLXRIFE` interpolates a frame between two inputs (slow-motion, retiming). It runs through
`NFKMLXTensorBackend`: two frames in under the keys `frame0` / `frame1`, the middle frame out under
`NFKOutputImage`. The IFNet estimates bidirectional flow coarse-to-fine and blends the backward-warped
frames with a learned mask.

```objc
[NFKMLXRIFE register];
NSError *error = nil;
id<NFKInferenceBackend> rife = [NFKMLXModelRegistry backendNamed:@"rife" weightsURL:weightsURL error:&error];
NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ @"frame0": frameA, @"frame1": frameB }];
CGImageRef middle = (__bridge CGImageRef)[[rife runInferenceForRequest:request error:&error] outputForKey:NFKOutputImage];
```

`Tools/rife-to-safetensors/convert.py` converts an HDv3 `flownet.pkl` and renames the nested
`conv0.i.0`/`.1` (Conv / PReLU) to the module keys. RIFE has several incompatible versions; confirm the
block count / channels (this targets HDv3, `c` 240/150/90).

### RAFT optical flow (`NFKMLXRAFT`, a shipped MLX model)

`NFKMLXRAFT` estimates dense optical flow between two frames (motion vectors for warping, retiming,
temporal consistency). It runs through `NFKMLXTensorBackend`: two frames under keys `frame0` / `frame1`,
a packed flow map under `NFKOutputImage` (`R = 0.5 + fx/64`, `G = 0.5 + fy/64`, `B = 0`, mid-gray = no
motion, each component clipped to ±32 pixels, so a channel value `v` in `0...1` decodes to `(v − 0.5) × 64`
pixels). The raw flow `[H, W, 2]` is available from `NFKMLXRAFTNet.flow`. The two frames share one size;
a request missing either or holding two sizes fails with an error. The pipeline is a shared
feature encoder, an all-pairs correlation pyramid, a context encoder, and an iterative ConvGRU.

```objc
[NFKMLXRAFT register];
id<NFKInferenceBackend> raft = [NFKMLXModelRegistry backendNamed:@"raft" weightsURL:weightsURL error:&error];
NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ @"frame0": frameA, @"frame1": frameB }];
CGImageRef flowMap = (__bridge CGImageRef)[[raft runInferenceForRequest:request error:&error] outputForKey:NFKOutputImage];
```

Faithful to RAFT-large (feature 256, 4 correlation levels, radius 4, the learned convex ×8 upsampling)
with a low default iteration count. `Tools/raft-to-safetensors/convert.py` converts the release and
renames the nested `update_block` / `downsample` / `flow_head` / `mask` keys.

## Diffusion: upscale, depth, inpaint

The single-forward backends above run a model once. A diffusion model runs an iterative sampler:
encode conditioning, start from noise, denoise over N steps through a scheduler, decode.
`NFKMLXDiffusionBackend` owns that loop and the InferKit contract (progress per step, cancellation
between steps); the consumer supplies three closures and a scheduler.

- `encode`: request + bridged input image + optional mask → an `NFKDiffusionContext` (conditioning,
  output size, and — for image-to-image / inpainting — a source latent and a mask).
- `denoise`: latent + timestep + context + guidance → the model's prediction for that step (per the
  scheduler's prediction type: `epsilon`, `vPrediction`, or `sample`).
- `decode`: the final latent → an image tensor `[H, W, C]` in `0...1` (identity, or a VAE decode).
- `scheduler`: the sampler. `NFKDDIMScheduler` is provided; a flow-matching model (FLUX, SD3) adopts
  `NFKDiffusionScheduler`.

```swift
import InferKit
import InferKitMLX
import MLX

let backend = NFKMLXDiffusionBackend(
    identifier: "my-diffusion",
    configuration: NFKDiffusionConfiguration(steps: 20, guidanceScale: 7.5),
    scheduler: NFKDDIMScheduler(predictionType: .epsilon),
    encode: { request, image, mask in
        // Encode text/image conditioning into MLXArrays; return the latent size and any source.
        NFKDiffusionContext(conditioning: ["text": encodePrompt(request.prompt)], width: 512, height: 512)
    },
    denoise: { latent, timestep, context, guidance in
        unet(latent, timestep.train, context.conditioning["text"]!, guidance)
    },
    decode: { latent in vaeDecode(latent) })
```

Text-to-image runs when `encode` returns no source latent. A source latent starts image-to-image,
with `NFKParameterStrength` controlling how much of the source survives. A source latent and a mask
run inpainting: the kept region (mask `0`) is held to the source each step, the masked region (mask
`1`) is generated.

InferKitMLX ships three reference pipelines, registered by name for the Objective-C path. Each wires
the backend for a real task and I/O shape; a real integration keeps the wiring and swaps the reference
forward for a trained UNet (and a VAE in `decode`):

```swift
NFKMLXReferenceModels.registerDiffusionUpscaler()      // "diffusion-upscaler": image → 2× image
NFKMLXReferenceModels.registerDiffusionDepth()         // "diffusion-depth": image → grayscale depth
NFKMLXReferenceModels.registerDiffusionInpainter()     // "diffusion-inpaint": plate + mask → filled
```

```objc
// Objective-C, after the Swift side registered the reference (or a real model under the same name):
id<NFKInferenceBackend> depth = [NFKMLXModelRegistry backendNamed:@"diffusion-depth" weightsURL:nil error:&error];
NFKInferenceResult *result = [depth runInferenceForRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputImage: frame }] error:&error];
CGImageRef map = (__bridge CGImageRef)[result outputForKey:NFKOutputImage];
```

### A live preview of each step (`NFKDiffusionLatentPreview`, Swift)

A sampler takes tens of seconds and a step count says nothing about what is being made. Decoding the
latent through the autoencoder every step costs more than the sampling does, so the preview is a 1×1
convolution over the channel axis — twelve weights and three biases for a four-channel latent. It
arrives as the job's `partialResult`, the same mechanism a streaming text backend uses.

```swift
var configuration = NFKDiffusionConfiguration(steps: 30, latentChannels: 4)
configuration.latentPreview = .stableDiffusion   // or .stableDiffusionXL, or .passthrough
configuration.previewEverySteps = 2              // thin it; 1 previews every step

let job = backend.submitInferenceJob(for: request)
job.progressHandler = { job in
    // The preview is a CGImage under the configuration's own output key.
    if let preview = job.partialResult?.output(forKey: NFKOutputImage) {
        display(preview)
    }
}
```

`partialResult` holds the **last** non-nil value, so a step that reports no preview still reads as
having one. Compare identity, not presence, if you need the preview rate.

The shipped coefficients approximate the decode and make no parity claim: against the released SD 1.5
autoencoder, on a latent encoded from a real photograph, they reproduce the decode's structure at a
mean-removed correlation of 0.93. Note the map is applied to the **sampler's** latent, which is the
scaled one — handing it a latent at the autoencoder's own scale washes the preview toward flat grey.

For a model with no published factors, derive one from its own decoder:

```swift
let map = NFKDiffusionLatentPreview.fitted(
    latentChannels: 4,
    decode: { latent in myAutoencoder.decode(latent) },
    sample: { index in MLXRandom.normal([32, 32, 4], key: MLXRandom.key(UInt64(index))) })
```

A preview is a progress indicator, so a map whose channel count does not match the latent returns nil
rather than failing the run it is only reporting on.

### Stable Diffusion inpainting (`NFKMLXStableDiffusionInpaint`)

`NFKMLXStableDiffusionInpaint` is a latent-diffusion inpainter on top of `NFKMLXDiffusionBackend`: a
VAE encodes the plate and the masked plate to latents, the UNet denoises a 9-channel input, and the
VAE decodes the result. The backend runs the DDIM loop and holds the kept region to the source latent
each step.

```swift
NFKMLXStableDiffusionInpaint.register()
let inpaint = try NFKMLXModelRegistry.backend(named: NFKMLXStableDiffusionInpaint.modelName, weightsURL: checkpointURL)
let filled = try inpaint.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: plate, NFKInputMask: hole]))
    .output(forKey: NFKOutputImage)
```

The VAE and UNet are the real released networks (`NFKMLXSDUNet` / `NFKMLXSDAutoencoder`, both at
reference parity against diffusers), sized by `NFKMLXSDInpaintConfiguration` — the default is the
released SD 1.5 inpainting geometry. Loading the released two-checkpoint layout and the text
conditioning is shown under "Latent diffusion with real weights" below.

Built from a release directory, the inpainter fills the region from a prompt and holds LoRA adapters:

```swift
let painter = try NFKMLXStableDiffusionInpaint.backend(directoryURL: releaseDirectory, adapterURLs: [adapterURL], strengths: [1])
let filled = try painter.runInference(for: NFKInferenceRequest(
    inputs: [NFKInputImage: plate, NFKInputMask: mask, NFKInputPrompt: "a wooden bench"],
    parameters: [NFKParameterAdapterStrengths: [0.8]]))
```

An adapter trained on Stable Diffusion 1.5 fits the inpainting release too. A request without a prompt
continues the plate.

### Teaching Stable Diffusion your own pictures

A LoRA fine-tune teaches Stable Diffusion 1.5 or 2.1 a subject or a style from captioned images. The objective
and the settings are those of diffusers' trainers. The autoencoder and the text encoder run once, for the
examples, and only the UNet stays loaded for the training.

```swift
let examples: [NFKMLXSDTrainingExample]
do {
    let reader = try NFKMLXSDExampleReader(directoryURL: releaseDirectory)
    examples = try mySet.map { try reader.example(image: $0.image, caption: $0.caption) }
}
let unet = try NFKMLXTextToImage.network(directoryURL: releaseDirectory)
try NFKMLXTextToImage.fineTune(unet, examples: { [examples[$0 % examples.count]] }, steps: 500)
let adapter = try NFKMLXTextToImage.saveAdapters(of: unet, toDirectoryURL: tuned)
let painter = try NFKMLXTextToImage.backend(model: .stableDiffusion15, directoryURL: releaseDirectory,
                                            adapterURLs: [adapter], strengths: [1])
```

From Objective-C, one call reads the images, trains, and writes the adapter:

<!-- objc-check: given NSURL *diffusionDirectory; NSArray *pictures; NSArray<NSString *> *captions; NSURL *loraDirectory; -->
```objc
NFKMLXStableDiffusionFineTuneOptions *options = [[NFKMLXStableDiffusionFineTuneOptions alloc] init];
options.steps = 500;
NSArray<NSNumber *> *losses = [NFKMLXStableDiffusionFineTuning fineTuneWithModel:NFKMLXStableDiffusionModelStableDiffusion15
                                                                    directoryURL:diffusionDirectory
                                                                          images:pictures
                                                                        captions:captions
                                                                         options:options
                                                              outputDirectoryURL:loraDirectory
                                                                           error:&error];
NSURL *lora = [loraDirectory URLByAppendingPathComponent:@"pytorch_lora_weights.safetensors"];
id<NFKInferenceBackend> tuned = [NFKMLXTextToImage backendWithModel:NFKMLXStableDiffusionModelStableDiffusion15
                                                       directoryURL:diffusionDirectory
                                                        adapterURLs:@[ lora ]
                                                          strengths:@[ @1 ]
                                                              error:&error];
```

- Inpainting trains through the same recipe. `NFKMLXStableDiffusionInpaint.network(directoryURL:)` opens the
  release and `reader.inpaintingExample(image:mask:caption:seed:)` reads a picture with your mask, or with a
  random one that a new `seed` redraws. Objective-C calls
  `fineTuneInpaintingWithDirectoryURL:images:masks:captions:options:outputDirectoryURL:error:`.
- `objective: .init(snrGamma: 5)` weighs the timesteps by their signal-to-noise ratio, which often converges in
  fewer steps. A release that predicts the velocity takes `.init(predictionType: .vPrediction)`.
- A smaller `resolution` for the reader needs less memory. It is a multiple of 64.
- The reader cuts each picture to a square, as the trainers do. `reader.example(image:caption:width:height:)` keeps
  the whole picture, scaled to sides that are multiples of 64. The pictures of one batch share a size.
- SDXL and the few-step distillations have no recipe, and `network` refuses them.

### Training from an app

`NFKMLXTrainingEngine` runs a recipe as a job that reports its steps, writes checkpoints, and resumes from one. An
app lists the recipes and their settings, so it needs no code of its own per model. Stable Diffusion 1.5's LoRA is
the first recipe.

<!-- objc-check: given NSURL *diffusionDirectory; CGImageRef picture = NULL; NSURL *loraDirectory; -->
```objc
NFKMLXTrainingEngine *engine = NFKMLXTrainingEngine.sharedEngine;
NFKTrainingItem *item = [[NFKTrainingItem alloc] initWithInputs:@{ NFKInputPrompt: @"rain over a bridge, my style" }
                                                        outputs:@{ NFKOutputImage: (__bridge id)picture }];
NFKTrainingRequest *training =
    [[NFKTrainingRequest alloc] initWithRecipeIdentifier:@"stable-diffusion-v1-5/lora"
                                                modelURL:diffusionDirectory
                                                   items:[[NFKTrainingItemList alloc] initWithItems:@[ item ]]
                                               outputURL:[loraDirectory URLByAppendingPathComponent:@"style.safetensors"]];
training.settings = @{ NFKTrainingSettingSteps: @500, NFKTrainingSettingBatchSize: @2 };
training.checkpointDirectoryURL = [loraDirectory URLByAppendingPathComponent:@"checkpoints"];
training.checkpointInterval = 100;
NFKMLXTrainingImageFit *fit = [engine imageFitForRequest:training
                                              imageWidth:CGImageGetWidth(picture)
                                             imageHeight:CGImageGetHeight(picture)];
NSLog(@"trains at %ld x %ld, cutting %.1f%%", (long)fit.width, (long)fit.height, fit.trimmedFraction * 100);
NFKTrainingJob *job = [engine startTrainingWithRequest:training error:&error];
job.completionHandler = ^(NFKTrainingJob *finished) {
    NSLog(@"%@", finished.result.outputURL ?: finished.error);
};
```

- An image is scaled to the area of `NFKTrainingSettingResolution`, a square's side, at its own proportions. The
  sides are multiples of 64. An image between two such sizes loses an equal strip from both ends of one axis,
  which `NFKMLXTrainingImageFit` states. No image is stretched. These sizes are the engine's own: diffusers'
  trainer cuts every image to a square.
- A batch holds images of one size. The last batch of a size can be smaller, and an epoch reads every image once.
- `NFKMLXTrainingSettingKey.halfPrecision` takes less memory, 3.9 GB in place of 5.2 GB at the default settings. Each
  step takes 1.4 to 1.5 times as long on an M1 Max. `memoryEstimateForRequest:` answers for a request's settings.
- `resumeCheckpointURL` continues a stopped run. It ends where an uninterrupted run ends.

The run writes an adapter. Loaded beside the model it keeps an adjustable strength. `NFKMLXAdapterMerging` writes a
model that has it built in:

<!-- objc-check: given NSURL *diffusionDirectory; NSURL *styleURL; NSURL *mergedDirectory; -->
```objc
[NFKMLXAdapterMerging mergeAdapterURLs:@[ styleURL ]
                             strengths:@[ @0.8 ]
                        intoModelAtURL:diffusionDirectory
                             outputURL:mergedDirectory
                                 error:&error];
```

- The output is a release folder in diffusers' layout with the same tensor names. The model's own folder is unchanged.
- Several adapters merge in one call, each at its own strength, into the UNet and the text encoders.
- Stable Diffusion 1.5, 2.1, inpainting, and SDXL folders are taken. The merge writes a whole model, so check the free
  space, and call it off the main thread.

### ControlNet and LCM — without reimplementing Stable Diffusion

ControlNet and LCM plug into the existing diffusion seam; neither needs a from-scratch SD UNet+VAE.
**LCM is a scheduler** — swap `NFKDDIMScheduler` for `NFKLCMScheduler` and drop the step count. Whoever
supplies the UNet (your own `denoise`, or a dynamically linked SD engine via `NFKDynamicBackend`) keeps
the same wiring:

```swift
let fast = NFKMLXDiffusionBackend(
    configuration: NFKDiffusionConfiguration(steps: 4),   // few-step
    scheduler: NFKLCMScheduler(predictionType: .epsilon), // LCM consistency sampling, seed-repeatable
    encode: myEncode, denoise: myUNet, decode: myVAEDecode)
```

**ControlNet is a `denoise` closure** plus a control map. The control image arrives under the core key
`NFKInputControl`; `encode` bridges it into `context.conditioning["control"]`; a real `denoise` runs the
control network on it and adds the residuals to its UNet blocks. The `diffusion-controlnet` reference
shows the wiring (its oracle steers the output toward the control map):

```swift
NFKMLXReferenceModels.registerControlNet()
let controlNet = try NFKMLXModelRegistry.backend(named: "diffusion-controlnet", weightsURL: nil)
let image = try controlNet.runInference(for: NFKInferenceRequest(inputs: [NFKInputControl: edgeMap]))
    .output(forKey: NFKOutputImage)
```

The backend still owns the sampler loop, guidance, per-step progress, and the image bridge — so real
ControlNet/LCM is a `denoise` + scheduler choice, not a model reimplementation.

## Running MLX models from Objective-C

### Direct construction — the primary path for shipped models

Every shipped real model has an Objective-C factory, so a consumer (an FCPX plugin, an app) builds and
runs it directly — no registration, no name lookup. Each returns `id<NFKInferenceBackend>` (or nil with
an `NSError`), takes an optional local `weightsURL` (nil builds random weights, `isReady` true), and —
for models with variants — an `@objc` variant enum. A companion factory downloads the checkpoint from
Hugging Face and builds in one call.

```objc
@import InferKitMLX;
NSError *error = nil;

// Local weights (or nil), no registry:
id<NFKInferenceBackend> depth = [NFKMLXDepthAnything backendWithVariant:NFKMLXDepthVariantBase
															 weightsURL:localURL error:&error];
id<NFKInferenceBackend> restore = [NFKMLXNAFNet backendWithWeightsURL:localURL error:&error];

// Download from Hugging Face, then build (blocking — run off the render thread):
id<NFKInferenceBackend> depthDL =
	[NFKMLXDepthAnything backendWithVariant:NFKMLXDepthVariantBase
									   repo:@"org/dav2"
								weightsPath:@"model.safetensors"
								   revision:nil
						  cacheDirectoryURL:nil            // nil = default cache
									  error:&error];

// Text-to-image takes a whole release rather than one checkpoint: either the bundled backend, which
// downloads its release on first use, or a release directory already on disk.
NFKMLXBackend *diffusion = [[NFKMLXBackend alloc] initWithModel:NFKMLXStableDiffusionModelStableDiffusion15];
id<NFKInferenceBackend> fromDisk =
	[NFKMLXTextToImage backendWithModel:NFKMLXStableDiffusionModelSdxlTurbo
						   directoryURL:releaseDirectory
								  error:&error];

// The language model builds from a downloaded release directory (config.json + tokenizer + shards):
id<NFKInferenceBackend> llm = [NFKMLXLanguage backendWithDirectoryURL:releaseDirectory error:&error];
```

Generation options that have no core parameter key — the cache bound and quantization, prefill
chunking, the chat template — are set on the request through `NFKMLXGenerationParameterKey`, the same
way `NFKParameterTemperature` is, so Objective-C reaches every option the Swift `NFKMLXGenerationOptions`
struct carries:

```objc
NFKInferenceRequest *request = [[NFKInferenceRequest alloc]
	initWithInputs:@{ NFKInputMessages: messages }        // or NFKInputPrompt for raw text
	parameters:@{
		NFKParameterTemperature: @0.7,
		NFKMLXGenerationParameterKey.contextWindow: @4096,          // bound the cache
		NFKMLXGenerationParameterKey.cacheQuantizationBits: @8,     // store it 8-bit
		NFKMLXGenerationParameterKey.prefillChunkSize: @512,        // chunk a long prompt
		NFKMLXGenerationParameterKey.chatTemplate: @"chatml",       // instruct format
	}];
NSString *text = [llm runInferenceForRequest:request error:&error].text;
```

The generation runtime's later additions take the same route — a draft model for speculative
decoding, a cache kept between the turns of a conversation, and a JSON or fixed-choice constraint on
the output:

```objc
// Built with a smaller release of the same family as the draft:
id<NFKInferenceBackend> llm =
	[NFKMLXLanguage backendWithDirectoryURL:qwen4B draftDirectoryURL:qwen06B error:&error];

NFKInferenceRequest *request = [[NFKInferenceRequest alloc]
	initWithInputs:@{ NFKInputMessages: messages }
	parameters:@{
		NFKMLXGenerationParameterKey.chatTemplate: @"chatml",
		NFKMLXGenerationParameterKey.draftTokens: @4,               // proposals per round; 0 disables
		NFKMLXGenerationParameterKey.reusesPromptCache: @YES,       // prefill only what this turn adds
		NFKMLXGenerationParameterKey.outputFormat: @"json-object",  // "json", "json-object", "json-array"
	}];
// A classification: the answer is exactly one of the choices.
NFKInferenceRequest *pick = [[NFKInferenceRequest alloc]
	initWithInputs:@{ NFKInputPrompt: @"Is the sky blue? Answer yes or no." }
	parameters:@{ NFKMLXGenerationParameterKey.choices: @[ @"yes", @"no" ] }];
// Serving several chats, a request names its conversation and continues that conversation's cache:
NFKInferenceRequest *turn = [[NFKInferenceRequest alloc]
	initWithInputs:@{ NFKInputMessages: messages }
	parameters:@{ NFKParameterConversationKey: @"chat-7" }];
((NFKMLXLanguageBackend *)llm).conversationCacheByteBudget = 4LL << 30;   // least recently used go first
// When a conversation ends, drop its cache, or every retained cache:
[(NFKMLXLanguageBackend *)llm resetPromptCacheForConversation:@"chat-7"];
[(NFKMLXLanguageBackend *)llm resetPromptCache];
```

The two checks a Swift caller reaches through `NFKMLXReleaseWeights` and `contextWindow` are on the
same request path from Objective-C. A release larger than the machine is refused by the directory
factory before any weight is read, with an error naming the shortfall, and the window is a request key:

```objc
NSError *error = nil;
id<NFKInferenceBackend> llm = [NFKMLXLanguage backendWithDirectoryURL:hugeRelease error:&error];
// llm == nil; error: "… needs about 54.0 GiB resident, but the machine's working set is 25.0 GiB;
//                     load at .checkpoint precision, quantize, or use a smaller size"

NFKInferenceRequest *bounded = [[NFKInferenceRequest alloc]
	initWithInputs:@{ NFKInputPrompt: prompt }
	parameters:@{ NFKMLXGenerationParameterKey.contextWindow: @4096,     // retain at most this many positions
				  NFKMLXGenerationParameterKey.prefillChunkSize: @512 }];  // prefill a long prompt in slices
```

The compiled Objective-C example writes a tiny release on the fly (config, vocabulary, random weights
in a hand-written safetensors) and runs both through the public factory with no download.

Every model with released sizes exposes a variant enum to *all* its factories — local, download, and
async — so an ObjC caller reaches every size, and a face detector hands back the five landmarks, not
only a box:

```objc
// Whisper at any released size (small/medium/large-v3), not only tiny:
id<NFKInferenceBackend> whisper =
	[NFKMLXWhisper backendWithVariant:NFKMLXWhisperVariantSmall weightsURL:localURL error:&error];

// A reusable face detector; each NFKFaceObservation carries its box, confidence, and five landmarks:
NFKMLXRetinaFaceDetector *detector =
	[NFKMLXRetinaFace detectorWithWeightsURL:localURL confidenceThreshold:0.8 suppressionThreshold:0.4 error:&error];
for (NFKFaceObservation *face in [detector facesInImage:image error:&error]) {
	CGPoint leftEye = face.leftEye, nose = face.nose;   // image pixels, top-left origin
}

// The machine's measured memory bandwidth, beside the other NFKMLXGPU machine properties:
double bytesPerSecond = [NFKMLXGPU measuredMemoryBandwidthWithMegabytes:0 repetitions:4];
```

Every backend declares the request keys it acts on, so a caller sets what the engine honors and a
router picks the engine a request needs:

```objc
id<NFKInferenceBackend> style = [NFKMLXAdaIN backendWithEncoderURL:nil decoderURL:nil error:&error];
BOOL takesStyle = [style.supportedInputKeys containsObject:NFKInputControl];       // YES
BOOL takesBlend = [style.supportedParameterKeys containsObject:NFKParameterStrength];  // YES
```

The language backend declares the core sampling keys, `NFKParameterJSONSchema`,
`NFKParameterOutputFormat`, `NFKParameterChoices`, and every `NFKMLXGenerationParameterKey`. A
backend that reads one input and no parameters declares exactly that, which is a different answer
from declaring nothing.

Variant models expose an `@objc` enum: `NFKMLXRealESRGANVariant` (x4 / anime / x2), `NFKMLXDepthVariant`
(small / base / large), `NFKMLXU2NetVariant` (full / light). Single-config models
(`NFKMLXNAFNet`, `NFKMLXSAM`, `NFKMLXLaMa`, `NFKMLXStableDiffusionInpaint`, `NFKMLXMarigold`,
`NFKMLXSDUpscaler`, `NFKMLXRIFE`, `NFKMLXRAFT`, `NFKMLXWhisper`, `NFKMLXDemucs`) use
`backendWithWeightsURL:error:` and `backendWithRepo:weightsPath:revision:cacheDirectoryURL:error:`. The
`register()` / `registerAll()` / `NFKMLXHub` registry path below still works and is unchanged.

### The registry — for custom / bring-your-own models

An MLX model's forward pass is Swift over `MLXArray`, so the bring-your-own-closure backends
(`NFKMLXModuleBackend` / `NFKMLXMattingBackend` / `NFKMLXTensorBackend` / `NFKMLXSpeechBackend`) are
constructed from Swift. To let an Objective-C consumer build and run one of *those* without writing
Swift, register it once by name with `NFKMLXModelRegistry` from Swift, then construct it by that name
from Objective-C.

A model author registers a factory (Swift) — the forward and any weight loading live here:

```swift
NFKMLXModelRegistry.register(name: "corridor-key") { weightsURL in
    let model = GreenFormer(weightsURL: weightsURL)         // load the learned keyer's weights
    var configuration = NFKMattingConfiguration()
    configuration.emitsMatte = true
    configuration.outputsTexture = true                     // hand a Metal host textures
    return NFKMLXMattingBackend(identifier: "corridor-key", configuration: configuration) { plate, hint in
        model.matte(plate: plate, hint: hint)               // [H, W, 4]: straight foreground + matte
    }
}
```

The consumer builds and drives it (Objective-C) — no `MLXArray` in sight:

```objc
@import InferKitMLX;

NSError *error = nil;
id<NFKInferenceBackend> keyer = [NFKMLXModelRegistry backendNamed:@"corridor-key" weightsURL:weightsURL error:&error];
NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: plate, NFKInputMask: hint }];
NFKInferenceResult *result = [keyer runInferenceForRequest:request error:&error];
id<MTLTexture> composited = [result outputForKey:NFKOutputImage];   // MTLTexture, per the configuration
id<MTLTexture> matte = [result outputForKey:NFKOutputMask];
```

InferKitMLX ships a reference model — a simple green-screen keyer registered with
`[NFKMLXReferenceModels registerGreenScreenKeyer]` under `"green-screen-keyer"`; CorridorKey's
GreenFormer registers the same way. Everything else — the `CGImage` or `MTLTexture` bridge, the alpha
matte, tiling — is already handled by `NFKMLXMattingBackend`, so implementing a keyer is writing its
forward and registering it.

#### Registered model names

`[NFKMLXReferenceModels registerAll]` registers every shipped model at once; then build any by name.
Two categories share the registry:

| Category | Names | What they are |
| --- | --- | --- |
| Real models | `real-esrgan-x4` / `-x4-anime` / `-x2`, `depth-anything-v2-small` / `-base` / `-large`, `u2net`, `u2netp`, `nafnet`, `sam`, `rife`, `raft`, `whisper-tiny`, `demucs`, `htdemucs`, `lama-inpaint`, `sd-inpaint`, `marigold-depth`, `sd-x4-upscaler`, `minimax-music3` | Real architectures that load a real safetensors checkpoint (upscale, depth, background removal, restoration, segmentation, interpolation, optical flow, transcription, stem separation, inpaint, music generation — `minimax-music3` takes the release DIRECTORY as its weights URL). |
| Reference stand-ins | `green-screen-keyer`, `tone-speech`, `diffusion-upscaler`, `diffusion-depth`, `diffusion-inpaint` | Working pipelines with a synthetic (non-trained) forward. They prove the I/O shape and the loop; the `diffusion-*` ones are oracle-driven stand-ins for the diffusion backend, not trained models. |

So `diffusion-depth` (a diffusion-loop stand-in) and `depth-anything-v2-small` (a real depth network)
are distinct entries; use the real name for a real result.

#### Latent diffusion with real weights

Three latent-diffusion models build on `NFKMLXDiffusionBackend` over one shared pair of networks,
`NFKMLXSDUNet` and `NFKMLXSDAutoencoder`: `sd-inpaint` (`NFKMLXStableDiffusionInpaint`),
`marigold-depth` (`NFKMLXMarigold`, image → depth), and `sd-x4-upscaler` (`NFKMLXSDUpscaler`,
image → ×4 image). They differ in a configuration, not in structure.

The released weights come as two diffusers checkpoints, one per network, plus the text embedding the
trained UNet cross-attends to. The text tower is not part of the model here — the caller supplies the
embedding, and a model that takes no prompt still expects the embedding of an empty one.

<!-- objc-check: given id mask = nil; -->
```objc
id<NFKInferenceBackend> inpainter = [NFKMLXStableDiffusionInpaint backendWithUNetWeightsURL:unetURL
                                                                             vaeWeightsURL:vaeURL
                                                                            textContextURL:promptURL
                                                                                     error:&error];
NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{NFKInputImage: plate,
                                                                        NFKInputMask: mask}];
CGImageRef filled = (__bridge CGImageRef)[[inpainter runInferenceForRequest:request error:&error]
                                          outputForKey:NFKOutputImage];
```

`backendWithWeightsURL:` takes the single-file form instead — both networks under `unet.`/`vae.`,
which is what `NFKMLXWeights` writes, so a fine-tuned pipeline reloads through one path.

### Download the weights from Hugging Face and build in one call

`NFKMLXHub` combines the core's `NFKHFHub` download layer with the registry: it downloads a model's
weights and builds the registered backend around them. The registered factory receives the local
weights URL.

```objc
NSError *error = nil;
id<NFKInferenceBackend> keyer =
    [NFKMLXHub backendNamed:@"corridor-key"
                       repo:@"org/corridor-key"
                weightsPath:@"model.safetensors"
                   revision:nil
          cacheDirectoryURL:nil            // nil = default cache
                      error:&error];       // downloads (blocking) then builds; run off the render thread
```

The blocking form has an asynchronous peer on `NFKMLXHub` and on every direct model factory — the
`…completionHandler:` selector runs the download on a background queue and delivers the backend (or an
error) to the handler, so the caller does not hand-thread it off the render thread:

```objc
[NFKMLXHub backendNamed:@"corridor-key"
                   repo:@"org/corridor-key"
            weightsPath:@"model.safetensors"
               revision:nil
      cacheDirectoryURL:nil
      completionHandler:^(id<NFKInferenceBackend> backend, NSError *error) {
          // runs on the download's background queue; hop to the main thread if the UI needs it
      }];
```

`NFKHFHub` itself has no MLX and does not run models — it fetches files. The bundled Stable Diffusion
backend downloads through it as well, into `NFKMLXBackend.cacheDirectoryURL`. A gated repository needs
an access token: set `accessToken` on a hub you make, or `NFKHFHub.defaultAccessToken` for the hubs the
download-and-build factories make on their own. With neither, `HF_TOKEN` in the environment supplies
one, which a command-line tool has and an app does not.

### Downloading a whole release

Every model that builds from a release directory has a download peer: the directory selector with
`DirectoryURL:` replaced by `Repo:revision:cacheDirectoryURL:`, plus its `…completionHandler:` form. It
fetches the files the model reads, and nothing else, into the `NFKHFHub` cache, then builds from the
snapshot folder. That covers the language models (`NFKMLXLanguage`, the Gemma family, Granite 4.0-H,
Nemotron-H, Mamba), the vision-language models (SmolVLM2, Qwen3-VL, Pixtral, Florence-2, Sa2VA, TrOCR,
Table Transformer, V-JEPA 2), the embedders and rerankers, the speech recognizers (Parakeet and Canary
from their `.nemo` archives, Nemotron ASR Streaming, Granite Speech, Voxtral), Kokoro (every voice), Chatterbox, VoiceRestore,
Resemble Enhance, MossFormer2 super-resolution, FLUX, FLUX.2, and MiniMax Music 3.

```objc
NFKHFHub.defaultAccessToken = token;     // only for a gated repository; from the app's own secure storage
id<NFKInferenceBackend> chat = [NFKMLXLanguage backendWithRepo:@"Qwen/Qwen3-0.6B" revision:nil
                                              cacheDirectoryURL:nil error:&error];
[NFKMLXParakeet backendWithRepo:@"nvidia/parakeet-tdt-0.6b-v2" revision:nil cacheDirectoryURL:nil
              completionHandler:^(id<NFKInferenceBackend> backend, NSError *error) { /* background queue */ }];
```

```swift
let speculative = try NFKMLXLanguage.backend(repo: "Qwen/Qwen3-4B", revision: nil,
                                             draftRepo: "Qwen/Qwen3-0.6B", draftRevision: nil,
                                             cacheDirectoryURL: nil)
let embedder = try NFKMLXQwen3Embedding.backend(repo: "Qwen/Qwen3-Embedding-0.6B", revision: nil,
                                                cacheDirectoryURL: nil)
```

Pass a commit as `revision` to pin a release; nil follows `main`, and a cached `main` is not checked
again. The weights of the larger releases run from several gigabytes (Qwen3-VL-2B) to tens of gigabytes
(FLUX, MiniMax Music 3), and the download blocks until every shard is in the cache.

Every one of these factories reports progress and stops on cancellation through the core's
`NFKDownload`, with no progress variant of its own. Make a download current around the call: the
asynchronous factory carries it to its background queue, the release lists its files' sizes before
the bytes arrive, and the download finishes when the factory delivers its result. Cancelling it stops
the transfer in flight, removes the partial file, and fails the factory with
`NFKDownloadErrorCancelled`.

```objc
NFKDownload *download = [NFKDownload downloadWithProgressHandler:^(NFKDownloadProgress *progress) {
    // progress.fractionCompleted, progress.currentFile.path, progress.bytesPerSecond
}];
[download performAsCurrent:^{
    [NFKMLXParakeet backendWithRepo:@"nvidia/parakeet-tdt-0.6b-v2" revision:nil cacheDirectoryURL:nil
                  completionHandler:^(id<NFKInferenceBackend> backend, NSError *error) { /* background queue */ }];
}];
[download cancel];                       // from a Cancel button
```

A catalog model downloads and builds in one call that returns its download. The variant's source
names the files, and the registered model builds from them:

<!-- objc-check: given NFKModelDescriptor *model = nil; -->
```objc
NFKDownload *catalogDownload =
    [NFKMLXHub backendForModel:model variant:nil cacheDirectoryURL:nil
               progressHandler:^(NFKDownloadProgress *progress) { /* a progress bar */ }
             completionHandler:^(id<NFKInferenceBackend> backend, NSError *error) { /* background queue */ }];
```

A release a factory fetched is recorded complete in its snapshot. `+[NFKMLXHub hubWithCacheDirectoryURL:]`
returns the hub the factories use, so an app reads whether a release is downloaded and removes it the
way the [hub section](#downloading-with-progress-then-removing-nfkdownload) shows, with nil paths for the
whole release:

```objc
NFKHFHub *factoryHub = [NFKMLXHub hubWithCacheDirectoryURL:nil];
NFKDownloadStatus *status = [factoryHub downloadStatusForRepo:@"Qwen/Qwen3-0.6B" revision:nil paths:nil];
NFKRemovalPlan *plan = [factoryHub removalPlanForRepo:@"Qwen/Qwen3-0.6B" revision:nil paths:nil error:&error];
```

### Unloading a model and loading it again

A backend that `NFKMLXModelRegistry`, `NFKMLXHub`, or an asynchronous download factory builds from a
weights file or a release directory can unload and load again. The bring-your-own backends (module,
matting, speech, generation) and the language backend keep their class and unload in place. Any other
model comes back as an `NFKMLXReloadableBackend` that holds it, and its `wrappedBackend` is the model's
own backend while loaded, nil while unloaded. `residentByteCount` is the rise in MLX's active memory over
the load, and `peakByteCount` the peak above where the load started. A backend from a direct synchronous
factory call reloads only when it is wrapped:

```objc
@import InferKitMLX;
NSError *error = nil;

id<NFKInferenceBackend> upscaler = [NFKMLXModelRegistry backendNamed:@"real-esrgan-x4" weightsURL:checkpointURL error:&error];
NSInteger held = upscaler.residentByteCount;    // what the weights hold in MLX's memory
[upscaler unload];                               // frees them; upscaler.isLoaded is NO
// The next run loads the checkpoint again.

NFKMLXReloadableBackend *depth =
	[[NFKMLXReloadableBackend alloc] initWithProvider:^id<NFKInferenceBackend>(NSError **buildError) {
		return [NFKMLXDepthAnything backendWithVariant:NFKMLXDepthVariantBase weightsURL:localURL error:buildError];
	} error:&error];
[depth unload];
```

### Building a catalog model with load options

The model catalog builds any MLX model from its identifier and the load options a user chose, such as
the residency, the precision, a draft model, the context length, and a runtime weight quantization of
the language decoders to 2 to 8 bits. A quantized decoder holds less memory, and its output approximates
the published weights. The catalog checks the options against the model's declared choices and the
machine before it builds. The backend that comes back unloads and loads again with the same options.
`NFKInferenceLoadOptionValues` reports them as requested, and `modelInfo` names the residency the load
resolved to under `NFKModelInfoResidency`:

```objc
@import InferKitMLX;
NSError *error = nil;

NSDictionary<NSString *, id> *options = @{
    NFKModelLoadOptionQuantizationBits: @4,           // 4-bit weights in groups of 64
    NFKModelLoadOptionContextLength: @8192,           // the cache's default window; a request may change it
    NFKModelLoadOptionDraftModel: @"qwen3-0.6b",      // speculative decoding, from the 0.6B's downloaded files
};
id<NFKInferenceBackend> chat = [NFKModelCatalog.sharedCatalog backendForModelIdentifier:@"qwen3-4b"
                                                                                 options:options
                                                                                location:releaseDirectory
                                                                                   error:&error];
NSDictionary *built = NFKInferenceLoadOptionValues(chat);  // the options as requested, defaults filled
NSString *held = chat.modelInfo[NFKModelInfoResidency];     // "resident" here; "paged" for a paged mixture

// The registry takes the same keys for a model registered by name, without a descriptor to check them.
id<NFKInferenceBackend> mixture =
    [NFKMLXModelRegistry backendNamed:@"qwen3-30b-a3b" weightsURL:releaseDirectory
                              options:@{ NFKModelLoadOptionResidency: NFKModelResidencyPaged }
                                error:&error];
```

A Swift model author registers a factory that reads the options through `NFKMLXLoadOptions`, and lists
the keys it reads:

```swift
NFKMLXModelRegistry.register(name: "my-whisper", consumes: [NFKModelLoadOptionPrecision]) { weightsURL, options in
    let precision = options.precision ?? .checkpoint    // "float32" → .float32; absent keeps the default
    return try NFKMLXWhisper.backend(variant: .tiny, weightsURL: weightsURL, precision: precision)
}
let whisper = try NFKMLXModelRegistry.backend(named: "my-whisper", weightsURL: checkpointURL,
                                              options: [NFKModelLoadOptionPrecision: NFKModelPrecisionFloat32])
```

### Live captions from a streaming recognizer

Nemotron ASR Streaming is built for a live source: its encoder keeps a key/value window and its
convolutions' past frames from chunk to chunk, so each chunk of audio costs one chunk's forward and its
tokens are final when they arrive. The stream's lookahead picks the chunk: 0, 1, 6, or 13 frames of
80 ms, for chunks of 80 ms to 1.12 s. A shorter chunk answers sooner and transcribes less accurately.

<!-- objc-check: given NSURL *releaseURL = nil; AVAudioPCMBuffer *microphoneBuffer = nil; -->
```objc
@import InferKitMLX;
NSError *error = nil;
id<NFKInferenceBackend> recognizer = [NFKMLXNemotronASR backendWithDirectoryURL:releaseURL error:&error];
id<NFKLiveStream> captions =
    NFKInferenceOpenLiveStream(recognizer, @{ NFKMLXGenerationParameterKey.lookaheadFrames: @1 }, &error);   // 160 ms chunks
NFKInferenceResult *heard = [captions resultForUnit:[NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: microphoneBuffer }]
                                              error:&error];
NSString *more = heard.text;                       // the words the completed chunks added, final
NSArray<NFKAudioSegment *> *tokens = heard.segments;   // one per token, in seconds from the stream's start
```

### A live stream on a stateful model

Robust Video Matting carries its recurrent state from frame to frame, and Silero VAD its LSTM state and
look-back from chunk to chunk. Each backend opens its own live stream, which `NFKInferenceOpenLiveStream`
returns, and the catalog descriptor's `liveProfile` names the unit each takes. A Silero unit is mono
16 kHz audio of any length; the stream scores each whole 512-sample chunk and keeps the rest for the next
unit:

<!-- objc-check: given AVAudioPCMBuffer *microphoneBuffer = nil; -->
```objc
@import InferKitMLX;
NSError *error = nil;

id<NFKInferenceBackend> matter = [NFKMLXRVM backendWithVariant:NFKMLXRVMVariantMobileNetV3 weightsURL:localURL error:&error];
id<NFKLiveStream> matting = NFKInferenceOpenLiveStream(matter, nil, &error);
NFKInferenceResult *matted = [matting resultForUnit:[NFKInferenceRequest requestWithInputs:@{ NFKInputImage: frame }]
                                              error:&error];   // runs from the state the frames before left
[matting reset];                                               // a scene cut: the next frame starts fresh

id<NFKInferenceBackend> vad = [NFKMLXSileroVAD backendWithWeightsURL:localURL error:&error];
id<NFKLiveStream> listening =
    NFKInferenceOpenLiveStream(vad, @{ NFKMLXVoiceActivityParameterKey.speechThreshold: @0.6 }, &error);
NFKInferenceResult *heard = [listening resultForUnit:[NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: microphoneBuffer }]
                                               error:&error];
NSArray<NFKAudioSegment *> *speech = heard.segments;           // a segment per chunk of speech, in seconds from the start
[listening close];
```

### MLX runtime knobs from Objective-C

MLX's global seed, GPU memory management, and device selection ship as Swift-only free functions,
enums, and a struct; `NFKMLXRandom` / `NFKMLXGPU` / `NFKMLXDevice` wrap them for Objective-C. Seed for
reproducible weight init and sampling; cap the GPU cache to bound memory in a plugin or app; select the
CPU where a graphics device is contended.

```objc
[NFKMLXRandom seed:42];                       // reproducible init/sampling

// Where MLX loads its Metal library from, found the way its loader looks. nil means the first
// evaluation fails, so check it at launch rather than at the first inference.
NSURL *metalLibrary = NFKMLXGPU.metalLibraryURL;

[NFKMLXGPU setCacheLimit:48 * 1024 * 1024];   // bound the buffer cache (bytes)
NSInteger active = NFKMLXGPU.activeMemory;    // live bytes; also cacheMemory / peakMemory
[NFKMLXGPU clearCache];                        // return the cache to the system

// What the machine has, for sizing a model before loading it. The recommended working set is
// Metal's own budget and is well below the physical total, which is the number to size against.
NSInteger budget = NFKMLXGPU.recommendedWorkingSetSize;
NSInteger reclaimable = NFKMLXGPU.reclaimableMemory;   // the cache; clearCache returns exactly this
double pressure = NFKMLXGPU.memoryPressure;            // active memory as a share of the budget

// One call at startup instead of remembering clearCache at every model boundary: a standing cache
// cap plus a soft memory limit derived from that budget.
[NFKMLXGPU applyStandingLimits];

__block NFKInferenceResult *result = nil;
__block NSError *deviceError = nil;
[NFKMLXDevice performOnDeviceType:NFKMLXDeviceTypeCPU block:^{
    result = [backend runInferenceForRequest:request error:&deviceError];
}];
```

The device selection covers work the block does **on the calling thread**. It does not reach another
thread, so it wraps a synchronous `runInferenceForRequest:` and not `submitInferenceJobForRequest:`,
whose queue takes the global device. Run the synchronous call inside the block from your own background
thread. Selecting the CPU does not avoid shipping the Metal library: MLX builds the Metal device when it
initializes, whichever device the work names.

### Half-precision arithmetic

Some operations give a result that depends on how they are computed: the exponentials of a flash attention
(the diffusion UNets and transformers, the Wan autoencoder, SAM, SAM 2, SAM 3, and MiniMax Music 3), the
softmax of an eager, math, upcast, or sink attention and of a mixture-of-experts router, the sum that
renormalizes a router's kept weights, a half-precision forward's layer norms (over its half-precision input,
and over the float32 input of Wan's `FP32LayerNorm` and SAM 3's norms under autocast), the float32
exponentials a reference forms with `torch.exp` (a diffusion model's timestep frequencies and a state-space
layer's decay rates), the softmax PyTorch takes over half-precision scores without widening them (Whisper,
Voxtral, the T5 encoders, SigLIP 2's pooling head, Granite Speech, Phi-4-MM's speech encoder, Sa2VA's
InternViT, and gpt-oss), a float32 softplus, and Wan Animate's attention over its packed key buffer.
`NFKMLXHalfPrecision.arithmetic` selects how they are computed. A forward reads the setting as it starts, so
set it before the inference it applies to.

GELU and SiLU at a half precision compute PyTorch's arithmetic on the GPU in either mode, and take MLX
operations, which round each multiply-add, on the CPU stream. Each kernel matches PyTorch over every float16
and bfloat16 input the GPU keeps normal and runs faster than the MLX operations it replaces: GELU over
2 × 4,096 × 5,120 values in 1.1 ms against 30.4 ms, SiLU over 2 × 128 × 128 × 640 values in 0.9 ms against
2.3 ms. Softplus at a half precision and DeepSeek V4's compressor pooling do the same: softplus over
2 × 4,096 × 5,120 bfloat16 values in 1.4 ms against 2.9 ms, the pooling
over 1,024 windows of 8 in 1.0 ms against 2.0 ms.

```objc
NFKMLXHalfPrecision.arithmetic = NFKMLXArithmeticReference;   // PyTorch's arithmetic, as parity is measured
NFKMLXHalfPrecision.arithmetic = NFKMLXArithmeticFast;        // MLX's own kernels (default)
```

`NFKMLXArithmeticFast`, the default, computes MLX's `exp`, `softmax`, and `sum`, and `MLXFast.layerNorm` in
float32 rounded once.

- Pro: every forward runs at MLX's own speed.
- Con: 24% of float32 exponentials differ from PyTorch's by one unit, MLX's softmax sums apart from
  PyTorch's on most rows, and a router's eight kept weights sum apart from PyTorch's on 44% of tokens. A
  layer norm rounds 1 float16 output in 4,000 to 5,300, and 1 bfloat16 output in 30,000 to 55,000, apart
  from PyTorch's. A forward sits farther from the reference's: in Stable Diffusion 1.5's UNet at float16,
  MLX's layer norm moves a transformer block by up to 9% of the spread its reference shows from summation
  order, and MLX's exponential by up to 1.8%. A float32 layer norm sums its moments apart from PyTorch's.
  A half-precision softmax PyTorch takes without widening rounds 1 output in 1,000 to 7,000 apart from
  PyTorch's.

`NFKMLXArithmeticReference` computes PyTorch's CPU arithmetic: Sleef's `expf`, the softmax, and the layer
norm in Metal kernels that sum in PyTorch's order (a float32 input read in 4-wide vectors and normalized as
`(x − mean) · rstd`), and the router's kept-weight sum in PyTorch's order.

- Pro: each exponential, softmax, and layer-norm output equals PyTorch's: 0 of 1,048,576 exponentials, 0
  of 13.7 million layer-norm outputs over rows 7 to 4,096 wide at float16 and bfloat16, the float32 layer
  norm over rows 7 to 5,120 wide with and without the affine, every softmax row from 1 to 4,097 values, the
  softplus over every float16 and bfloat16 input with a normal result, DeepSeek V4's window pooling, and Wan
  Animate's packed rows. A half-precision softmax leaves 0 to 3 outputs in a million apart, where PyTorch
  takes its last few exponentials from the C library.
  Every half-precision parity figure is measured in this mode.
- Con: a diffusion denoiser's forward takes 0.97 to 1.30 times its fast time (SDXL's UNet, at 1.30, under the
  standing limits), and an encoder up to 2.27 times. The softmax kernel takes up to twice
  MLX's time over long rows, the half-precision softmax kernel 4.55 times, and the
  float32 layer norm 4.4 to 4.9 times. On the CPU stream the exponential takes MLX operations,
  which leave 1.1% of exponentials one unit from PyTorch's, and the softmax and the layer norm take MLX's own.

The overall change in one whole forward of each network, measured on an M1 Max at the network's released
width and input with random weights at its half precision (`NFKMLXHalfPrecisionArithmeticTimingTests`,
`IK_ARITHMETIC_TIMING=1`). A network cut to fewer blocks keeps each block whole, so its ratio is the full
network's to within its embeddings and head. Each time is the median of three rounds, the two modes
alternating.

| Network | Measured as | Reference | Fast | Reference ÷ fast |
| --- | --- | --- | --- | --- |
| SD 1.5 UNet | released, float16, 64×64 latent at batch 2 | 844 ms | 794 ms | 1.06 |
| SDXL UNet | released, float16, 128×128 latent at batch 2, under `NFKMLXGPU.applyStandingLimits()`; under MLX's default limits single rounds ran 2 to 6 times the others' time, so the ratio was not resolved there | 6,110 ms | 4,687 ms | 1.30 |
| SD 3.5 Medium transformer | released, bfloat16, 1024×1024 | 4,804 ms | 4,365 ms | 1.10 |
| FLUX.1 schnell transformer | 3 of 19 double and 6 of 38 single blocks, 1024×1024 | 2,773 ms | 2,636 ms | 1.05 |
| FLUX.2 klein 4B transformer | 3 of 5 double and 12 of 20 single blocks, 1024×1024 | 4,408 ms | 4,180 ms | 1.05 |
| Qwen-Image 2.1 transformer | 12 of 32 layers, 1024×1024 | 5,264 ms | 5,058 ms | 1.04 |
| Z-Image transformer | 10 of 30 layers and both refiners, 1024×1024 | 4,835 ms | 4,983 ms | 0.97 |
| Wan 2.1 T2V 1.3B transformer | released, 480×832, 17 frames | 11,733 ms | 9,926 ms | 1.18 |
| Wan 2.2 Animate 14B, extract pass | 6 of 40 layers, 480×832, one reference frame, under `NFKMLXGPU.applyStandingLimits()`; under MLX's default limits it measured 1.04 to 1.08 | 1,509 ms | 1,165 ms | 1.29 |
| Wan 2.2 Animate 14B, generation pass | 6 of 40 layers, 480×832, a two-latent-frame chunk, under `NFKMLXGPU.applyStandingLimits()`; under MLX's default limits single rounds ran up to 2.3 times the others' time as the machine swapped, so the ratio was not resolved there | 3,270 ms | 2,745 ms | 1.19 |
| LTX-2.3 transformer | 5 of 48 layers, 512×768, 49 frames | 4,020 ms | 3,907 ms | 1.03 |
| SD 1.5 autoencoder decode | released, float16, 512×512 | 488 ms | 473 ms | 1.03 |
| FLUX autoencoder decode | released, bfloat16, 1024×1024, under `NFKMLXGPU.applyStandingLimits()` | 4,034 ms | 3,282 ms | 1.22 |
| SD 1.5 CLIP text encoder | released, float16, 2×77 tokens | 47.6 ms | 21.0 ms | 2.27 |
| SigLIP 2 so400m vision tower | released, 384×384 | 223 ms | 170 ms | 1.31 |
| Gemma 3 vision tower | released, 896×896 | 2,166 ms | 1,525 ms | 1.42 |
| Whisper large-v3 encoder | released, float16, 30 s | 609 ms | 490 ms | 1.24 |
| Whisper large-v3 decode step | released, float16, a 100-token prefix | 217 ms | 104 ms | 2.08 |
| SAM ViT-B, an image and one click | released, 1024×1024 | 258 ms | 234 ms | 1.10 |
| SAM ViT-B mask decoder, one click | released | 53.6 ms | 24.0 ms | 2.23 |
| SAM 2 Hiera-tiny grounding | released, 1024×1024 | 192 ms | 141 ms | 1.36 |
| SAM 3 grounding | released, 1008×1008 | 2,490 ms | 1,841 ms | 1.35 |
| MiniMax Music 3 depth decoder, one frame | released, 7 steps at batch 2 | 142 ms | 110 ms | 1.29 |
| Float32 layer norm alone (Wan's) | 7,800 tokens of 1,536, no affine | 3.5 ms | 0.8 ms | 4.38 |
| Float32 layer norm alone (Wan 14B's) | 7,800 tokens of 5,120, no affine | 6.8 ms | 1.4 ms | 4.86 |

## Text → video

`NFKMLXLTXVideoGenerator` (LTX-Video 0.9.0) and `NFKMLXWanVideoGenerator` (Wan 2.1 T2V and Wan 2.2
TI2V-5B) assemble a text-to-video model from its diffusers release directory, and hold it as an
`NFKMLXResidency` says. The T5 text encoder runs once per clip and the transformer and autoencoder
after it, so `.automatic` stages a release that does not fit whole: LTX-Video's float32 T5-XXL is 19 GB
beside a 7.7 GB transformer. Each generator's glue (the prompt padded and masked, the schedule, guidance,
the latent statistics, the decode) matches diffusers' own `LTXPipeline` and `WanPipeline`.

```swift
let ltx = try NFKMLXLTXVideoGenerator.generator(directoryURL: ltxRelease, residency: .automatic)
let clip = try ltx.video(forPrompt: "a red fox walking through fresh snow", frames: 121,
                         width: 704, height: 480, seed: 0)           // [121, 480, 704, 3] in 0…1

let wan = try NFKMLXWanVideoGenerator.generator(repo: nil, revision: nil, cacheDirectoryURL: nil,
                                                residency: .automatic)  // Wan-AI/Wan2.1-T2V-1.3B-Diffusers
wan.steps = 30
let frames = try wan.video(forPrompt: "a red fox walking through fresh snow", frames: 33)
```

<!-- objc-check: given NSURL *wanRelease; -->
```objc
NFKMLXWanVideoGenerator *wan = [NFKMLXWanVideoGenerator generatorWithDirectoryURL:wanRelease
                                                                        residency:NFKMLXResidencyAutomatic
                                                                            error:&error];
NSArray *frames = [wan framesForPrompt:@"a red fox walking through fresh snow" negativePrompt:nil
                                frames:33 width:832 height:480 seed:0 error:&error];
CGImageRef first = (__bridge CGImageRef)frames[0];
```

A caller that runs its own text encoder builds the pipeline alone. `NFKMLXLTXPipeline.pipeline(directoryURL:)`
and `NFKMLXWanPipeline.pipeline(directoryURL:)` read a release's `transformer/` and `vae/` (and Wan's
`scheduler/`), and `denoise` and `decode` take the T5 or umT5 features. Each stage also builds on its own
through its `configuration(fromHuggingFace:)` and `loadWeights`, and the pipelines' initializers chain
stages built that way.

A frame count rounds down to one more than a multiple of the autoencoder's temporal compression (8 for
LTX-Video, 4 for Wan), and a side to a multiple of its spatial compression. Both negative prompts
default to empty, and guidance above 1 guides against it. The Wan 2.1 14B transformer is 28 GB on its
own; `generator(directoryURL:residency:precision:quantizationBits:)` packs a 14B transformer's blocks as
they load, or streams the blocks a machine cannot hold.

Released Wan LoRAs (`NFKMLXWanLoRA`) merge into the transformer: the PEFT layout diffusers writes, the
original Wan layout most releases publish (`diffusion_model.…`, with `.alpha` and `.diff_b` bias deltas),
and musubi-tuner's. `addAdapter(at:scale:)` merges one now where the transformer is loaded and again on
every later load; adapters merge in the order they are added, and `removeAdapters()` returns to the base
weights. `NFKMLXWanAnimateGenerator` takes them the same way, in a packed transformer before each block
packs. Each merge matches diffusers' `fuse_lora` of the same file.

```swift
try wan.addAdapter(at: distillLoRAURL, scale: 1)      // e.g. a step-distillation LoRA, original Wan layout
try wan.addAdapter(at: styleLoRAURL, scale: 0.8)      // a second adapter merges after the first
wan.removeAdapters()
```

<!-- objc-check: given NFKMLXWanVideoGenerator *wan; NSURL *styleLoRA; -->
```objc
BOOL merged = [wan addAdapterAtURL:styleLoRA scale:0.8f error:&error];
```

Wan 2.2 T2V-A14B and I2V-A14B split the schedule between two 14B transformers: the high-noise expert
(`transformer/`) runs the steps at or above the release's boundary (timestep 875 for T2V, 900 for I2V) and
the low-noise expert (`transformer_2/`) the rest, each at its own guidance scale. The same generator reads
both releases. Each expert is a stage of its own, so a machine that cannot hold both loads the low-noise
expert when the schedule reaches it. Both releases store their experts at float32 (57 GB each), so a
packed load is the practical one. I2V-A14B starts the clip from an image, resized to the clip's size with
PIL's Lanczos filter as diffusers resizes it, and ends it at a second image where one is given. Wan 2.2
TI2V-5B takes an image too (`startsFromImage`): the image becomes the clip's first latent frame, held clean
through every step, and the clip takes no last frame. A Wan 2.2 LoRA ships as a pair of files, one per
expert.

```swift
let i2v = try NFKMLXWanVideoGenerator.generator(directoryURL: i2vRelease, residency: .automatic,
                                                precision: .checkpoint, quantizationBits: 4)
i2v.guidance = 3.5
i2v.lowNoiseGuidance = 3.5                       // the reference's guidance_scale_2
try i2v.addAdapter(at: highNoiseLoRA, scale: 1, expert: .highNoise)
try i2v.addAdapter(at: lowNoiseLoRA, scale: 1, expert: .lowNoise)
let clip = try i2v.video(forPrompt: "the fox turns and runs into the trees", image: firstFrame,
                         frames: 81, width: 832, height: 480)    // [81, 480, 832, 3] in 0…1
```

<!-- objc-check: given NSURL *i2vRelease; -->
```objc
NFKMLXWanVideoGenerator *i2v = [NFKMLXWanVideoGenerator generatorWithDirectoryURL:i2vRelease
                                                                        residency:NFKMLXResidencyAutomatic
                                                                        precision:NFKMLXWeightPrecisionCheckpoint
                                                                 quantizationBits:4 error:&error];
i2v.lowNoiseGuidance = @3.5;
NSArray *frames = [i2v framesForPrompt:@"the fox turns and runs into the trees" image:firstFrame lastImage:NULL
                        negativePrompt:nil frames:81 width:832 height:480 seed:0 error:&error];
```

### LTX-2 audio and video (`NFKMLXLTX2Generator`)

LTX-2 generates a clip and its soundtrack together. One transformer denoises a video latent and an audio
latent in the same pass: every block runs self-attention and text cross-attention in each modality, and
attention from each modality to the other. `NFKMLXLTX2Generator` assembles LTX-2.3 or LTX-2.5 from its
diffusers release directory: the Gemma text encoder, the text connectors, the transformer, the video and
audio decoders, and the vocoder with bandwidth extension, which brings the soundtrack to 48 kHz. Each
denoising step runs the guided pair, a spatio-temporal guidance pass, and a modality-isolation pass, as
diffusers' `LTX2Pipeline` does, and the generator's properties set each scale.

```swift
let ltx2 = try NFKMLXLTX2Generator.generator(directoryURL: ltx2Release, residency: .automatic)
ltx2.steps = 30
let (frames, soundtrack) = try ltx2.clip(forPrompt: "a drummer playing in the rain", frames: 121,
                                         width: 768, height: 512, seed: 0)
// frames [121, 512, 768, 3] in 0…1; soundtrack [samples, 2] at ltx2.audioSampleRate (48 kHz)
```

<!-- objc-check: given NSURL *ltx2Release; -->
```objc
id<NFKInferenceBackend> ltx2 = [NFKMLXLTX2Generator backendWithDirectoryURL:ltx2Release
                                                                  residency:NFKMLXResidencyAutomatic
                                                                      error:&error];
NFKInferenceRequest *request = [[NFKInferenceRequest alloc]
    initWithInputs:@{ NFKInputPrompt: @"a drummer playing in the rain" }
        parameters:@{ NFKParameterFrameCount: @121, NFKParameterSteps: @30,
                      NFKMLXLTX2ParameterKey.audioGuidanceScale: @7 }];
NFKInferenceResult *clip = [ltx2 runInferenceForRequest:request error:&error];
NFKVideoAsset *movie = [clip outputForKey:NFKOutputVideo];       // its audio track is the soundtrack
NFKAudioAsset *soundtrack = [clip outputForKey:NFKOutputAudio];  // the soundtrack alone, a stereo WAV
```

The release's transformer says which release it is, and `generator(variant:repo:revision:cacheDirectoryURL:residency:)`
downloads one by `NFKMLXLTX2Variant`: `.ltx23` reads `diffusers/LTX-2.3-Diffusers` (about 95 GB) and `.ltx25`
the gated `Lightricks/LTX-2.5-Diffusers` (about 70 GB), whose distilled transformer samples `NFKMLXLTX2Generator.distilledSigmas` unguided by default. Its distilled passes step plain Euler, as diffusers' release does; `sampler = .eulerAncestral` (request key `NFKMLXLTX2ParameterKey.sampler`) steps them with ltx-pipelines' Euler ancestral sampler at `eta` 1, which renoises each step from the clip's seed; `.ltx25Full` reads the same repository's full transformer (`transformer_full/`) and samples it guided. `.ltx23Distilled11` reads `Lightricks/LTX-2.3`'s distilled 1.1 single file (`ltx-2.3-22b-distilled-1.1.safetensors`, 46 GB) in place of the dev transformer, over `diffusers/LTX-2.3-Diffusers`'s other components, and samples the distilled sigmas unguided; its download also fetches the spatial ×2 1.1 and temporal ×2 1.0 upscalers that `refinesUpsampled` and `upsamplesTemporally` read. The distilled LoRA 1.1 (`ltx-2.3-22b-distilled-lora-384-1.1.safetensors`) fuses into `.ltx23`'s transformer through `fuseLoRA(at:strength:)` (Objective-C: `fuseLoRAAtURL:strength:error:`), as ltx-pipelines fuses a LoRA it loads. LTX-2.5 picks a clip's length from its prompt when `frames` is nil, and rewrites the prompt with its enhancer where `enhancesPrompts` is set and the release directory holds `prompt_enhancer/` and `processor/`. The stages load in turn where they do not fit together, and a stage
that does not fit alone streams its layers from the release on every pass. The 22B transformer is 38 GB at
the released bfloat16, so LTX-2 runs streamed on a 32 GB machine and resident on a large one.

A caller that runs its own sampler builds the pieces. `NFKMLXLTX2Pipeline` chains the transformer, the
decoders and the vocoder; `textStates(_:tokens:)` stacks a Gemma 3 decoder's hidden states and
`NFKMLXLTX2ConnectorsNet` turns them into the two text streams.

```swift
let pipeline = NFKMLXLTX2Pipeline(
    transformer: transformer, videoDecoder: videoDecoder, videoStatistics: videoStatistics,
    audioDecoder: audioDecoder, audioStatistics: audioStatistics, vocoder: vocoder)
let (videoLatents, audioLatents) = try pipeline.denoise(
    video: videoNoise, audio: audioNoise, text: videoText, audioText: audioText,   // negative row, then positive
    frames: 16, height: 16, width: 24, audioFrames: 126, frameRate: 24, steps: 30, perturbedBlocks: [28])
let clip = pipeline.decodeVideo(videoLatents, frames: 16, height: 16, width: 24)    // [1, 121, 512, 768, 3]
let waveform = pipeline.decodeAudio(audioLatents)                                   // [1, samples, 2]
```

LTX-2.5's release adds three decode-side components, each behind a switch that is off by default. The
diffusion decoder (`diffusion_decoder/`, the default decode of LTX-2.5's modular pipeline) decodes the
same latents as the autoencoder, itself a one-step diffusion over pixels in the reference's overlapping
tiles. The two-stage distilled recipe samples at half the width and height, doubles the latent with the
spatial upsampler (`latent_upsampler/`), and refines it over three sigmas at the full size. The temporal
upsampler (`temporal_latent_upsampler/`) doubles the frame count, and the clip plays at twice the frame
rate. A download of `.ltx25` fetches all three.

```swift
ltx25.refinesUpsampled = true              // stage 1 at 384×256, refined at 768×512
ltx25.sampler = .eulerAncestral            // both stages renoise each step, as ltx-pipelines samples LTX-2.5
ltx25.decodesWithDiffusionDecoder = true
ltx25.upsamplesTemporally = true           // 121 frames become 241, at ltx25.outputFrameRate (48)
let (refined, refinedSoundtrack) = try ltx25.clip(forPrompt: "a drummer playing in the rain", frames: 121,
                                                  width: 768, height: 512, seed: 0)
```

<!-- objc-check: given id<NFKInferenceBackend> ltx25; -->
```objc
NFKInferenceRequest *twoStage = [[NFKInferenceRequest alloc]
    initWithInputs:@{ NFKInputPrompt: @"a drummer playing in the rain" }
        parameters:@{ NFKMLXLTX2ParameterKey.twoStageRefinement: @YES,
                      NFKMLXLTX2ParameterKey.diffusionDecode: @YES,
                      NFKMLXLTX2ParameterKey.temporalUpsampling: @NO,
                      NFKMLXLTX2ParameterKey.sampler: @(NFKMLXLTX2SamplerEulerAncestral) }];
NFKInferenceResult *refinedClip = [ltx25 runInferenceForRequest:twoStage error:&error];
```

The pieces stand on their own: `NFKMLXLTX2DiffusionDecoders.load(from:)` and
`NFKMLXLTX2LatentUpsamplers.load(from:)` read the release's folders, and `NFKMLXLTX2Pipeline.refine` runs the
second stage from a caller's own noise.

```swift
let decoder = try NFKMLXLTX2DiffusionDecoders.load(from: ltx25Release.appendingPathComponent("diffusion_decoder"))
let upsampler = try NFKMLXLTX2LatentUpsamplers.load(from: ltx25Release.appendingPathComponent("latent_upsampler"))
let doubled = NFKMLXLTX2Pipeline.upsampled(latent, by: upsampler)           // [1, F, 2 H, 2 W, 128]
let decoded = decoder.decodeLatent(doubled) { shape in MLXRandom.normal(shape) }  // [1, 8 (F − 1) + 1, …, 3]
```

A keyframe decode anchors the diffusion decode on single-frame latents at known pixel frames, each the
latent of a one-frame clip on the decoded latent's grid. It needs the keyframe tag `decoder.type_emb`, which
the release's decoder carries.

```swift
let anchors = NFKMLXLTX2DecodeKeyframes(latents: planes, frameIndices: [0, 48])  // planes [1, 2, 2 H, 2 W, 128]
let anchored = try decoder.decodeLatent(doubled, keyframes: anchors) { shape in MLXRandom.normal(shape) }
```

LTX-2.5's Diffusion Fidelity Rendering (DFR) recipe trades time for detail. Stage 1 samples at half the
width and height and generates a keyframe slot at the end of every 24- or 32-frame segment; stage 2 refines
the upsampled video and slots at the full size, attending to stage 1 through the spatial detailing IC-LoRA
(`Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler`, gated) at weight 0.5; each temporal round doubles
the frame count and the frame rate; the epilogue refines again at twice the size in tiles. Each side is a
multiple of 64. With `decodesWithDiffusionDecoder`, the diffusion decoder attends to the last pass's
keyframes that lie inside the clip. A still conditions the clip without the reference's optional H.264 re-compression.

```swift
try ltx25.loadDetailingLoRA(repo: nil, revision: nil, cacheDirectoryURL: nil)
ltx25.rendersWithDFR = true
ltx25.dfrTemporalRounds = 1                // 121 frames become 241, at ltx25.outputFrameRate (48)
ltx25.imageConditions = [NFKMLXLTX2ImageCondition(image: firstFrame)]
let (rendered, renderedSoundtrack) = try ltx25.clip(forPrompt: "a drummer playing in the rain", frames: 121,
                                                    width: 1920, height: 1088, seed: 0)
```

<!-- objc-check: given NFKMLXLTX2Generator *ltx25Generator; -->
```objc
[ltx25Generator loadDetailingLoRAFromRepo:nil revision:nil cacheDirectoryURL:nil error:&error];
ltx25Generator.rendersWithDFR = YES;
ltx25Generator.dfrTemporalRounds = 1;
ltx25Generator.dfrEpilogue = NO;
ltx25Generator.firstFrameImage = firstFrame;
NFKInferenceResult *fidelity = [[ltx25Generator inferenceBackend]
    runInferenceForRequest:[[NFKInferenceRequest alloc]
                               initWithInputs:@{ NFKInputPrompt: @"a drummer playing in the rain" }
                                   parameters:@{ NFKParameterWidth: @1920, NFKParameterHeight: @1088 }]
                     error:&error];
```

### Wan 2.2 Animate (`NFKMLXWanAnimateGenerator`, `NFKMLXWanAnimateNet`)

Wan 2.2 Animate 2 animates the character in a reference image with the motion of a driving video. The
generator assembles a diffusers release directory (`Wan-AI/Wan2.2-Animate-2-14B-Diffusers`, or the
distilled `…-Distilled-Diffusers`): umT5-XXL, the CLIP ViT-H/14 image encoder, the 14B transformer, and
the Wan 2.1 autoencoder.

```swift
let animator = try NFKMLXWanAnimateGenerator.generator(directoryURL: animateRelease, residency: .automatic)
let clip = try animator.video(referenceImage: character, drivingFrames: motionFrames,
                              drivingFramesPerSecond: 30, prompt: appearance)   // [frames, H, W, 3] in 0...1
let animation = animator.inferenceBackend()   // NFKInputImage + NFKInputVideo in, NFKOutputVideo out
```

Both inputs are letterboxed into one frame, `width` × `height` in area (640 × 800 by default) at the
reference image's aspect ratio, and the driving video is resampled to 24 frames per second. The clip is
denoised in segments of `segmentLength` frames (81) that each carry `carriedFrames` (1) from the one
before, so a clip of any length takes the memory of one segment. The release is about 50 GB; a 4-bit
load (`generator(directoryURL:residency:precision:quantizationBits:)`) holds the transformer in about
9.6 GB, and `NFKMLXResidency.streamed` reads the blocks it cannot hold from the release on every pass.
The pipeline is at reference parity against diffusers' modular `WanAnimate2Blocks` end to end, over a
small random release in the released layout.

The transformer runs on its own in two passes. The reference pass runs the character's latents
through the stack and stores every block's keys and values in an `NFKMLXWanAnimateKVCache`. Each
denoising step over a chunk of the video then attends over that cache.

```swift
let animate = NFKMLXWanAnimate.makeNet(.base)                 // the Wan2.2-Animate-2-14B geometry
try NFKMLXWanAnimate.loadWeights(into: animate, fromDirectory: animateRelease.appendingPathComponent("transformer"),
                                 precision: .checkpoint)
let cache = NFKMLXWanAnimate.makeCache(layerCount: 40)
_ = try animate.extractReference(latent: referenceLatent, condition: referenceCondition,
                                 text: textStates, imageEmbeddings: clipFeatures, into: cache)
let velocity = try animate.generate(latent: chunkLatent, condition: chunkCondition, text: textStates,
                                    imageEmbeddings: clipFeatures, timestep: timestep, cache: cache,
                                    referenceGrid: referenceGrid, videoFrames: latentFrames,
                                    videoArea: patchesPerFrame)
```

Latents are `[channels, frames, height, width]`, `text` is the text encoder's states, zero-padded to
the configured length, and `imageEmbeddings` is the CLIP image encoder's features, `[tokens, 1280]`. `referenceGrid` is the patch grid the reference pass read, `videoFrames` the whole
video's latent frame count, and `videoArea` its patch count per frame. The released model is 32.8 GB in
bfloat16 and its pipeline about 50 GB, which no 32 GiB machine holds; `loadWeights(into:fromDirectory:precision:)`
reads the diffusers release's `transformer/` as stored and maps the original release's names onto the module, and the tensor inventory is held to the release. The transformer is at reference parity against diffusers'
`WanAnimate2Transformer3DModel` at a tiny configuration, across both passes and a chunked generation, and
held to the release by shape.

## Video (clip → clip)

A video backend reads an `NFKVideoAsset`, hands **every frame** to its transform as `[H, W, 3]` in
`0...1`, and writes the result back out as a new asset. The transform takes the whole sequence rather
than one frame, because that is what the models need: interpolation reads pairs and returns more
frames than it took, and BasicVSR propagates state forward and backward through time.

```swift
// Frame interpolation: n frames become 2n - 1, at twice the source rate. The clip plays smoother,
// not slower — the duration is what stays fixed.
let interpolator = try NFKMLXRIFEv4.clipBackend(weightsURL: weights)   // RIFE v4; NFKMLXRIFE.clipBackend is HDv3
let request = NFKInferenceRequest(inputs: [NFKInputVideo: NFKVideoAsset(fileURL: sourceURL)])
let smoothed = try interpolator.runInference(for: request).output(forKey: NFKOutputVideo) as? NFKVideoAsset

// Video super-resolution: ×4 at the same rate.
let upscaler = try NFKMLXVideoSR.clipBackend(weightsURL: weights)

// Bring your own model: any [MLXArray] -> [MLXArray] over the frames.
var configuration = NFKMLXVideoConfiguration()
configuration.frameRateMultiplier = 2            // the transform returns twice as many frames
let custom = NFKMLXVideoBackend(identifier: "my-video-model", configuration: configuration) { frames in
    frames.flatMap { [$0, $0] }
}
```

Run a clip off the render thread: it is one forward pass per frame. `NFKMLXVideoFile` is the
decode/encode layer underneath, and is usable on its own. It returns frames upright, as a player shows
them, and refuses a clip longer than `NFKMLXVideoConfiguration.frameLimit` (900 frames by default).

### Wan 2.2 Fun (`NFKMLXWanFunGenerator`)

The six Wan 2.2 Fun releases film a clip from a prompt under one kind of condition each: Control follows a
pose, depth, or edge video and an optional reference image, InP fills the frames between a start and an end
image (or the masked part of a video), and Control-Camera follows a camera trajectory. Each comes at 5B
(Wan 2.2 TI2V-5B's geometry) and A14B (two 14B experts). The generator reads alibaba-pai's own release
directory, in the original Wan layout:

```swift
let fun = try NFKMLXWanFunGenerator.generator(directoryURL: funRelease, residency: .automatic)
let clip = try fun.video(forPrompt: "a dancer on a pier at dusk",
                         conditions: NFKMLXWanFunConditions(controlVideo: poseFrames, referenceImage: dancer),
                         frames: 81, width: 832, height: 480)   // [frames, H, W, 3] in 0...1
let poses = try NFKMLXWanCameraTrajectory(poseFileURL: zoomIn)   // a Control-Camera release's trajectory
let backend = fun.inferenceBackend()   // NFKInputVideo, NFKInputImage, NFKMLXVideoInputKey.* in, NFKOutputVideo out
```

Every video and image in the conditions is `[F, H, W, 3]` or `[H, W, 3]` in `0...1` at the clip's size;
`NFKMLXWanFunConditions.startImage(_:endImage:frames:)` builds an InP release's video and mask from two
pictures. The defaults are VideoX-Fun's: Euler at a flow shift of 5, 50 steps, guidance 6. An A14B release is
about 70 GB; `generator(directoryURL:residency:precision:quantizationBits:)` packs its experts, and a staged
load holds one expert at a time. The sampler is at reference parity against VideoX-Fun's own pipelines over
small random releases in the released layout.

### Wan 2.2 VACE-Fun (`NFKMLXWanFunGenerator`, `.vaceA14B`)

Wan 2.2 VACE-Fun A14B films a clip that follows a control video, or fills the masked part of a video, while
subject reference images keep a character or an object: its VACE blocks read them as a context beside the
clip. The generator reads alibaba-pai's own release directory, in the original Wan layout:

```swift
let vace = try NFKMLXWanFunGenerator.generator(directoryURL: vaceRelease, residency: .automatic)
let clip = try vace.video(forPrompt: "a dancer on a pier at dusk",
                          vace: NFKMLXWanVACEConditions(controlVideo: poseFrames, subjectImages: [dancer]),
                          frames: 81, width: 832, height: 480)   // [frames, H, W, 3] in 0...1
```

The defaults are VideoX-Fun's: Euler at a flow shift of 12, 50 steps, guidance 5, the high-noise expert at and
above timestep 875. Its VACE blocks train with LoRA as DiffSynth-Studio's VACE-Fun script trains them:

```swift
let vaceExample = try vace.trainingExample(video: clipFrames, prompt: caption,
                                           vace: NFKMLXWanVACEConditions(controlVideo: poseFrames))
let vacePreset = NFKMLXWanFunGenerator.vaceDiffSynthPreset(expert: .lowNoise)
let vaceNet = try NFKMLXWanFunGenerator.network(directoryURL: vaceRelease, expert: .lowNoise, quantizationBits: 4)
try NFKMLXWanFunGenerator.fineTune(vaceNet, examples: { _ in [vaceExample] }, preset: vacePreset, steps: 1_000)
try NFKMLXWanFunGenerator.saveAdapters(of: vaceNet, to: vaceLoRAURL, preset: vacePreset)
try vace.addAdapter(at: vaceLoRAURL, scale: 1, expert: .lowNoise)
```

### Wan 2.2 S2V (`NFKMLXWanS2VGenerator`)

Wan 2.2 S2V-14B films the person in a reference image speaking or singing a speech track. The clip is as long
as the speech, generated segment after segment, and a pose video can drive the body. The generator reads
Wan-AI's own release directory, in the original Wan layout:

```swift
let s2v = try NFKMLXWanS2VGenerator.generator(directoryURL: s2vRelease, residency: .automatic)
let talking = try s2v.video(forPrompt: "a singer on a stage, warm light", referenceImage: portrait,
                            audio: speechSamples)   // mono 16 kHz; [frames, H, W, 3] in 0...1
let posed = try s2v.video(forPrompt: "a dancer", referenceImage: portrait, audio: speechSamples,
                          poseFrames: poseVideoFrames, startsFromReference: true)
let backend = s2v.inferenceBackend()   // NFKInputImage, NFKInputAudio, NFKInputVideo (pose) in, NFKOutputVideo out
```

The defaults are the release's: segments of 80 frames at 16 fps, 40 UniPC steps at a flow shift of 3,
guidance 4.5, and a clip within 1280 × 720 pixels shaped like the reference image (`maximumArea`). The
release is 49 GB; `generator(directoryURL:residency:precision:quantizationBits:)` packs the transformer, and a
staged load holds umT5, wav2vec2, and the transformer one at a time. The sampler is at reference parity against
Wan-Video/Wan2.2's own `WanS2V.generate` over a small random release in the released layout.

The transformer trains with LoRA as DiffSynth-Studio's `Wan2.2-S2V-14B.sh` trains it, on examples the
generator builds from a clip, its caption, and its speech:

```swift
let s2vExample = try s2v.trainingExample(video: clipFrames, prompt: caption, audio: clipSpeech)
let s2vNet = try NFKMLXWanS2VGenerator.network(directoryURL: s2vRelease, quantizationBits: 4)
try NFKMLXWanS2VGenerator.fineTune(s2vNet, examples: { _ in [s2vExample] }, steps: 1_000)
try NFKMLXWanS2VGenerator.saveAdapters(of: s2vNet, to: s2vLoRAURL)
try s2v.addAdapter(at: s2vLoRAURL, scale: 1)  // Objective-C: addAdapterAtURL:scale:error:
```

### Wan-Dancer (`NFKMLXWanDancerGenerator`)

Wan-Dancer-14B films the dancer in a reference image dancing to a music track, as long as the track. A global stage
plans keyframes over the whole track at a reduced frame rate, then a local stage renders it at 30 frames a second
in 149-frame segments keyed by them. The generator reads Wan-AI's own release directory:

```swift
let dancer = try NFKMLXWanDancerGenerator.generator(directoryURL: dancerRelease, residency: .automatic)
let picture = NFKMLXWanDancerPicture(rgb: dancerPixels, width: 720, height: 1280)   // 8-bit RGB
let dance = try dancer.video(prompt: kPopStylePrompt, reference: picture, music: musicSamples,
                             sampleRate: 44_100, seed: 0)   // [frames, H, W, 3] in 0...1 at 30 fps
let keyframes = try dancer.keyframeVideo(prompt: kPopStylePrompt, reference: picture, music: musicSamples,
                                         sampleRate: 44_100, seed: 0)   // the global stage alone
let backend = dancer.inferenceBackend()   // NFKInputImage, NFKInputAudio in, NFKOutputVideo out
```

The defaults are the released scripts': 720 × 1280 clips, 48 keyframe and 24 local steps of DiffSynth-Studio's
flow match at shift 5, and guidance 5 whose unconditional pass skips block 9. The release is 85 GB; a staged load
holds umT5 and each transformer one at a time, and `generator(directoryURL:residency:precision:quantizationBits:)`
packs the transformers. The music features (`NFKMLXWanDancerMusic.features(samples:sampleRate:)`) port librosa's,
and the sampler is at reference parity against Wan-Video/Wan-Dancer's own pipeline over a small random release in
the released layout.

Either transformer trains with LoRA as DiffSynth-Studio's Wan-Dancer scripts train it, on examples the generator builds from a clip,
its keyframes, and its music:

```swift
let dancerClip = NFKMLXWanDancerClip(keyframes: clipKeyframes, keyframeMask: keyframeMask, reference: referenceImage,
                                     music: NFKMLXWanDancerMusic.features(samples: clipMusic, sampleRate: 44_100), fps: 30)
let dancerExample = try dancer.trainingExample(video: clipFrames, prompt: caption + ", 帧率是30fps。", clip: dancerClip)
let dancerNet = try NFKMLXWanDancerGenerator.network(directoryURL: dancerRelease, stage: "local")
try NFKMLXWanDancerGenerator.fineTune(dancerNet, examples: { _ in [dancerExample] }, steps: 1_000)
try NFKMLXWanDancerGenerator.saveAdapters(of: dancerNet, to: dancerLoRAURL)
try dancer.addAdapter(at: dancerLoRAURL, scale: 1, global: false)  // Objective-C: addAdapterAtURL:scale:global:error:
```

### SkyReels V2 diffusion forcing (`NFKMLXSkyReelsV2Generator`)

SkyReels V2's diffusion-forcing releases film a clip of any length: every latent frame denoises on its own UniPC
schedule, together or in a staggered wave of block-causal frames, and a clip longer than one window grows from the
last frames of the window before. The generator reads Skywork's diffusers release directories:

```swift
let skyReels = try NFKMLXSkyReelsV2Generator.generator(directoryURL: skyReelsRelease, residency: .automatic)
let clip = try skyReels.video(forPrompt: "A paper boat drifts down a rain-soaked street", frames: 97)
skyReels.overlapHistory = 17                  // a long clip grows window by window
skyReels.addNoiseCondition = 20
let long = try skyReels.video(forPrompt: "A paper boat drifts down a rain-soaked street", frames: 257)
let fromImage = try skyReels.video(forPrompt: "The boat sails on", image: firstFrame, frames: 97)
let extended = try skyReels.video(forPrompt: "The boat sails on", extending: sourceFrames, frames: 120)
skyReels.arStep = 5                           // the staggered wave, over 5-frame causal blocks
skyReels.causalBlockSize = 5
let backend = skyReels.inferenceBackend()     // NFKInputImage or NFKMLXVideoInputKey.sourceVideo in, NFKOutputVideo out
let skyReels720 = try NFKMLXSkyReelsV2Generator.generator(directoryURL: skyReels720Release, variant: .resolution720P,
                                                          residency: .automatic)
let wide = try skyReels720.video(forPrompt: "A paper boat drifts down a rain-soaked street")  // 1280 × 720, 121 frames
```

The defaults are diffusers': 50 steps, guidance 6 (5 from an image), and the flow shift SkyReels recommends, 8 (5 from
an image). The clip size, length, and window follow the release's resolution, `NFKMLXSkyReelsV2Variant`: 960 × 544
and 97 frames at 540P, 1280 × 720 and 121 frames at 720P. A release directory does not state its resolution, so the
720P release is read with `variant: .resolution720P`; the download factories take the variant too, and the registry
names each release at its own. The 1.3B release also reads the frame rate, `framesPerSecond`. The 14B releases are
80 GB at float32; `generator(directoryURL:residency:precision:quantizationBits:)` packs the transformer, and a
staged load holds umT5 and the transformer one at a time. The sampler is at reference parity against diffusers'
three diffusion-forcing pipelines over a small random release in the released layout.

The transformer trains with LoRA as finetrainers trains Wan, over SkyReels' own forward and the clip's frame rate.
SkyReels publishes no trainer, so the per-frame noise levels its own training draws have no recipe to follow:

```swift
let skyReelsExample = try skyReels.trainingExample(video: clipFrames, prompt: caption, framesPerSecond: 24)
let skyReelsNet = try NFKMLXSkyReelsV2Generator.network(directoryURL: skyReelsRelease)
try NFKMLXSkyReelsV2Generator.fineTune(skyReelsNet, examples: { _ in [skyReelsExample] }, steps: 1_000)
try NFKMLXSkyReelsV2Generator.saveAdapters(of: skyReelsNet, to: skyReelsLoRAURL)
try skyReels.addAdapter(at: skyReelsLoRAURL, scale: 1)  // Objective-C: addAdapterAtURL:scale:error:
```

### Self-Forcing (`NFKMLXSelfForcingGenerator`)

Self-Forcing makes Wan 2.1 T2V 1.3B causal and distills it to four steps. A clip films three latent frames at a
time: each block denoises through a key-value cache of the blocks before it, and a pass at timestep 0 records the
block in the cache. The generator reads the release's checkpoint beside Wan 2.1 T2V 1.3B's original layout:

```swift
let selfForcing = try NFKMLXSelfForcingGenerator.generator(directoryURL: selfForcingRelease, residency: .automatic)
let clip = try selfForcing.video(forPrompt: "A paper boat drifts down a rain-soaked street")  // 81 frames, 832 × 480
let backend = selfForcing.inferenceBackend()     // NFKInputPrompt in, NFKOutputVideo out
```

The defaults are the release's: 832 × 480 clips of 81 frames, the cache's limit at that size
(`maximumLatentFrames(width:height:)`), at 16 frames per second, over the steps 1000, 750, 500, and 250 of a schedule
shifted by 5. There is no guidance. The generator is 5.7 GB at float32 and umT5 11.4 GB at bfloat16;
`generator(directoryURL:residency:precision:quantizationBits:)` packs the transformer's blocks. The sampler is at
reference parity against guandeh17/Self-Forcing's `CausalInferencePipeline` over a small random release in the
released layout.

The generator trains as the official DMD trainer distills it: a critic, initialized from Wan 2.1 T2V 1.3B, learns
the generator's rollouts every iteration, and every fifth the generator steps along the critic's x0 less the
teacher's guided x0. Both use AdamW at the trainer's rates, and the generator keeps an EMA:

```swift
let models = selfForcingRelease.appendingPathComponent("wan_models")
let networks = try NFKMLXSelfForcingGenerator.distillationNetworks(
    checkpointURL: selfForcingRelease.appendingPathComponent(NFKMLXSelfForcingGenerator.checkpointPath),
    baseDirectoryURL: models.appendingPathComponent("Wan2.1-T2V-1.3B"),
    criticDirectoryURL: models.appendingPathComponent("Wan2.1-T2V-1.3B"),
    teacherDirectoryURL: models.appendingPathComponent("Wan2.1-T2V-14B"))
let features = try selfForcing.encodedFeatures(captions + [NFKMLXSelfForcingDistillation.negativePrompt])
let (_, average) = try NFKMLXSelfForcingGenerator.distill(
    generator: networks.generator, critic: networks.critic, teacher: networks.teacher,
    prompts: { features[$0 % captions.count] }, negativePrompt: features[captions.count], steps: 1_000,
    draws: NFKMLXSelfForcingSeededDraws(seed: 0))
try NFKMLXSelfForcingGenerator.saveCheckpoint(generator: networks.generator, ema: average, to: selfForcingCheckpointURL)
let distilled = try NFKMLXSelfForcingGenerator.generator(
    checkpointURL: selfForcingCheckpointURL, baseDirectoryURL: models.appendingPathComponent("Wan2.1-T2V-1.3B"),
    residency: .automatic, precision: .checkpoint, quantizationBits: 0)
```

### Krea Realtime (`NFKMLXKreaRealtimeGenerator`)

Krea Realtime 14B is Wan 2.1 T2V 14B made causal and distilled to four steps with Self-Forcing. A clip films three
latent frames at a time. Before each block the key-value cache is rebuilt from the latest three latent frames, so a
stream has no length bound, and each block decodes as soon as it is denoised. The generator reads the release's
`transformer/` (or its single file) beside Wan 2.1 T2V 14B's diffusers text encoder, tokenizer, and autoencoder:

```swift
let krea = try NFKMLXKreaRealtimeGenerator.generator(directoryURL: kreaRelease, residency: .automatic)
let clip = try krea.video(forPrompt: "A paper boat drifts down a rain-soaked street")      // 81 frames, 832 × 480
let restyled = try krea.video(forPrompt: "A car racing down a snowy mountain", transforming: clipFrames,
                              strength: 0.3)
let backend = krea.inferenceBackend()   // NFKInputPrompt (and NFKMLXVideoInputKey.sourceVideo) in, NFKOutputVideo out

let session = try krea.session(width: 832, height: 480, seed: 0)
let first = try session.nextBlock(prompt: "A lantern sways over a quiet harbor at dusk")   // 9 frames
let next = try session.nextBlock(prompt: "The lantern's flame gutters in the wind")        // 12 frames, the new prompt
```

The defaults are the pipeline's: four steps of a schedule shifted by 5, no guidance, 832 × 480, written at 24 frames
per second. Video to video encodes the source, noises it to the first step's level, and denoises it a block at a time;
a session takes either a prompt alone or the input frames that arrived since the last block
(`nextBlock(prompt:inputFrames:)`), which it encodes with the 24 before them. The transformer is 28.6 GB at float16 and
umT5 11.4 GB at bfloat16; a 32 GB machine streams the transformer's blocks, and
`generator(directoryURL:residency:precision:quantizationBits:)` packs them. The sampler is at reference parity against
the release's own modular blocks over a small random release in the released layout.

The transformer trains as DiffSynth-Studio's Krea Realtime LoRA script trains it, as a Wan 2.1 transformer over whole
clips, and the adapters load into the streaming sampler:

```swift
let kreaExample = try krea.trainingExample(video: clipFrames, prompt: caption)
let kreaNet = try NFKMLXKreaRealtimeGenerator.network(directoryURL: kreaRelease, quantizationBits: 4)
try NFKMLXKreaRealtimeGenerator.fineTune(kreaNet, examples: { _ in [kreaExample] }, steps: 1_000)
try NFKMLXKreaRealtimeGenerator.saveAdapters(of: kreaNet, to: kreaLoRAURL)
try krea.addAdapter(at: kreaLoRAURL, scale: 1)  // Objective-C: addAdapterAtURL:scale:error:
```

### SkyReels V3 reference-to-video (`NFKMLXSkyReelsV3ReferenceGenerator`)

SkyReels V3's R2V release films the subjects of up to four reference images. Each image is letterboxed onto white at
the clip's size and read as a latent frame after the clip's own; the clip's size is the closest of SkyReels' sizes
for `resolution` (`480P`, `540P`, or `720P`) to the first image's shape, and it runs `24 · seconds + 1` frames:

```swift
let skyReelsV3 = try NFKMLXSkyReelsV3ReferenceGenerator.generator(directoryURL: skyReelsV3Release, residency: .automatic)
skyReelsV3.resolution = "540P"
let clip = try skyReelsV3.video(forPrompt: "The woman walks her dog along the beach at sunset",
                                references: [womanPhoto, dogPhoto], seconds: 5)
let backend = skyReelsV3.inferenceBackend()   // NFKInputPrompt and NFKInputImage (1 to 4 images) in, NFKOutputVideo out
```

The release is distilled: eight UniPC steps at a shift of 5 without guidance. A `guidance` above 1 adds a pass without
the prompt and one without the prompt or the references, weighted by `guidance` and `imageGuidance`. The transformer is
28.6 GB at bfloat16 and streams its blocks on a 32 GB machine. The sampler is at reference parity against SkyReels-V3's
own `WanSkyReelsA2WanT2VPipeline` over a small random release in the released layout.

### SkyReels V3 video extension (`NFKMLXSkyReelsV3ExtensionGenerator`)

SkyReels V3's V2V release continues a video with one of two transformers. In the same shot (`.singleShot`, 5 to 30
seconds) the last 25 frames lead each roll of up to 5 seconds; across a cut (`.shotSwitching`, 2 to 5 seconds) the last
frames follow the new shot, whose prompt names the cut with a prefix such as `[ZOOM_IN_CUT]`. The result is the new
frames alone, at the closest of SkyReels' sizes for `resolution` to the source's shape:

```swift
let extender = try NFKMLXSkyReelsV3ExtensionGenerator.generator(directoryURL: skyReelsV3V2VRelease, residency: .automatic)
let more = try extender.video(forPrompt: "The man keeps walking along the path", extending: sourceClip,
                              mode: .singleShot, seconds: 10)
let cut = try extender.video(forPrompt: "[ZOOM_IN_CUT] A close-up of the man's face", extending: sourceClip,
                             mode: .shotSwitching, seconds: 3)
let backend = extender.inferenceBackend()   // NFKMLXVideoInputKey.sourceVideo in, NFKOutputVideo out
```

Both transformers are distilled to eight steps of the original flow UniPC at a shift of 8 without guidance; each is
28.6 GB at bfloat16, loads with the autoencoder when its mode runs, and streams its blocks on a 32 GB machine. The
samplers are at reference parity against SkyReels-V3's own `SingleShotExtensionPipeline` and
`ShotSwitchingExtensionPipeline` over a small random release in the released layout.

### SkyReels V3 talking avatar (`NFKMLXSkyReelsV3AvatarGenerator`)

SkyReels V3's A2V release films a portrait speaking a 16 kHz track, a frame for each 40 ms of speech. The portrait is
resized and center-cropped to the closest of the release's sizes for `resolution` (`480P` or `720P`); a long track is
filmed clip after clip:

```swift
let avatar = try NFKMLXSkyReelsV3AvatarGenerator.generator(directoryURL: skyReelsV3A2VRelease, residency: .automatic)
let speaking = try avatar.video(forPrompt: "A woman gives a speech, confident and joyful", image: portrait,
                                speech: speechSamples)   // 16 kHz mono
let backend = avatar.inferenceBackend()   // NFKInputImage and NFKInputAudio in, NFKOutputVideo out
```

The transformer is distilled to four Euler steps at a shift of 11 without guidance; it is 37.8 GB at bfloat16 and
shares its stage with the autoencoder and the CLIP vision tower. The sampler and the speech front end are at reference
parity against SkyReels-V3's own `TalkingAvatarPipeline` and audio preprocessing over a small random release in the
released layout.

### V-JEPA 2 video features (`NFKMLXVJEPA2`)

V-JEPA 2 is a self-supervised video encoder: a clip (or a single image) becomes a mean-pooled feature
embedding for retrieval or as a video encoder for a vision-language model. A classification release
(Something-Something v2 or Diving48) also ranks its classes. The directory factory reads the release's
`config.json` for the geometry (ViT-L, ViT-H, or ViT-g), and the backend accepts a video or an image.

```objc
NSError *error = nil;
id<NFKInferenceBackend> vjepa2 = [NFKMLXVJEPA2 backendWithDirectoryURL:releaseDirectory error:&error];

NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputVideo: asset }];
NFKInferenceResult *result = [vjepa2 runInferenceForRequest:request error:&error];
NSArray<NSNumber *> *embedding = [result outputForKey:NFKOutputEmbedding];   // the pooled feature vector
NSArray<NFKClassification *> *classes = [result outputForKey:NFKOutputClassifications];   // a classifier's
```

Each release is at reference parity against transformers' own `VJEPA2Model` or
`VJEPA2ForVideoClassification`; [model-parity.md](model-parity.md) lists the measured cosines. A probe on
your own classes trains on the device ("Training a video classifier on your own clips").

### Cosmos image and video tokens (`NFKMLXCosmosTokenizer`)

The Cosmos Tokenizer compresses an image or a clip into a continuous latent or a grid of discrete tokens
and reconstructs it. Each of the ten releases (`nvidia/Cosmos-0.1-Tokenizer-*`) is one
`NFKMLXCosmosTokenizerVariant`, and each loads from the release's own `autoencoder.jit`. The backend
reconstructs an image (and, for a video variant, a clip under `NFKInputVideo`); the tokenizer object
returns the tokens themselves.

<!-- objc-check: given NSURL *autoencoderJIT = nil; -->
```objc
NSError *error = nil;
id<NFKInferenceBackend> cosmos = [NFKMLXCosmosTokenizer backendWithVariant:NFKMLXCosmosTokenizerVariantContinuousVideo8x8x8
                                                                 weightsURL:autoencoderJIT
                                                                      error:&error];
NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputVideo: asset }];
NFKInferenceResult *result = [cosmos runInferenceForRequest:request error:&error];
NFKVideoAsset *reconstruction = [result outputForKey:NFKOutputVideo];

// Discrete tokens for an image: a 64,000-entry vocabulary, one token per 16×16 block.
NFKMLXCosmosTokenizer *tokenizer = [NFKMLXCosmosTokenizer tokenizerWithVariant:NFKMLXCosmosTokenizerVariantDiscreteImage16x16
                                                                    weightsURL:autoencoderJIT
                                                                         error:&error];
NFKMLXCosmosTokenizerCode *tokens = [tokenizer codeForImage:photo error:&error];   // int32 [h, w]
NSArray *decoded = [tokenizer framesForCode:tokens error:&error];                   // one CGImage
```

The image's sides must be multiples of 16 for `codeForImage:error:` (the backend pads and crops as the
reference does), and a clip for `codeForFrames:error:` holds one more frame than a multiple of the
temporal compression. Every variant is at reference parity against NVIDIA's own tokenizer modules on
its released weights.

## Faces in a photograph

`NFKMLXCodeFormer` restores an **aligned** 512×512 face. `photoBackend` does the finding for you —
detect, align, restore, composite back — using Vision for detection and alignment, so that step needs
no weights and no download. It is not the reference pipeline's RetinaFace, so a crop differs slightly
from facexlib's; what the model does to a crop is unchanged.

```objc
id<NFKInferenceBackend> restorer =
    [NFKMLXCodeFormer photoBackendWithFidelity:0.5
                                    weightsURL:weights
                            detectorWeightsURL:detectorWeights
                                         error:&error];
NFKInferenceRequest *request =
    [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)photograph }];
CGImageRef restored = (__bridge CGImageRef)[[restorer runInferenceForRequest:request error:&error]
                                            outputForKey:NFKOutputImage];
```

An image with no detectable face passes through unchanged. `NFKMLXFaceAlignment` is usable directly
when you want the crop rather than the restoration.

**Which detector.** The call above uses RetinaFace, the detector the reference pipeline runs, at
measured parity and in a 1.7 MB checkpoint. It is the default because it makes the crop the
reference's own. Vision is the alternative when a download-free path matters more:

```swift
let restorer = try NFKMLXCodeFormer.photoBackend(fidelity: 0.5, weightsURL: weights,
                                                 detector: NFKMLXVisionFaceDetector())
```

The two disagree enough to matter: on a 960×1200 portrait their boxes overlap at IoU 0.65 and their
landmarks differ by up to 15.7 px, which moves the aligned crop and therefore the restoration.

## Remote providers

Point at a hosted or local service by name. Every preset carries the endpoint and protocol; you supply
the key and the model.

```objc
// Any OpenAI-compatible provider — OpenAI, Grok, Gemini, Groq, Mistral, DeepSeek, Together,
// OpenRouter, or a local Ollama / LM Studio / llama.cpp / vLLM server.
NFKRemoteProvider *provider = [NFKRemoteProvider providerWithIdentifier:@"ollama"];
id<NFKInferenceBackend> backend = [NFKRemoteProvider backendForProvider:provider
                                                                apiKey:nil            // local: no key
                                                             modelName:@"llama3.2"];

NFKInferenceRequest *request =
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Summarize this in one line." }
                                parameters:@{ NFKParameterMaxTokens: @128 }
                            outputModality:NFKModalityText];
NSString *reply = [[backend runInferenceForRequest:request error:&error]
                   outputForKey:NFKRemoteBackendTextKey];
```

Anthropic speaks a different protocol, and the factory returns the right backend for it — the calling
code above is unchanged:

```objc
id<NFKInferenceBackend> claude =
    [NFKRemoteProvider backendForProvider:NFKRemoteProvider.anthropic
                                   apiKey:key
                                modelName:@"claude-sonnet-4-5"];
```

OpenCode Zen and Go serve each model on its maker's protocol behind one key, and the factory follows
the model's route:

```objc
NFKRemoteProvider *zen = NFKRemoteProvider.openCodeZen;
id<NFKInferenceBackend> sonnet = [NFKRemoteProvider backendForProvider:zen apiKey:key modelName:@"claude-sonnet-5-5"]; // Messages
id<NFKInferenceBackend> gpt = [NFKRemoteProvider backendForProvider:zen apiKey:key modelName:@"gpt-5.5"];              // Responses
id<NFKInferenceBackend> glm = [NFKRemoteProvider backendForProvider:zen apiKey:key modelName:@"glm-5.3"];              // chat

// A model added after this release is routed by hand.
NFKRemoteProvider *routed = [zen providerWithAPIStyle:NFKRemoteAPIStyleAnthropicMessages forModelName:@"claude-next"];
```

Zen's Gemini models use Google's `generateContent` protocol, so their backend is an
`NFKGeminiGenerateContentBackend`.

A system turn is written the same way for both; Anthropic's backend lifts it into the top-level field
the Messages API expects:

```objc
NFKInferenceRequest *chat = [NFKInferenceRequest requestWithInputs:@{ NFKInputMessages: @[
    @{ @"role": @"system", @"content": @"Answer in one sentence." },
    @{ @"role": @"user",   @"content": @"What is InferKit?" },
] }];
```

**No preset carries a default model name** — identifiers change faster than releases do. Ask the
provider for its current list instead, and set `modelName` from one of those. Every preset answers the
same way, so one call serves a hosted API and a local runner alike:

```objc
// Blocks; run it off the render thread. A runner that is not running fails with
// kNFKError_RemoteUnreachable, which is a different answer from an empty list.
NSError *error = nil;
NSArray<NFKRemoteModel *> *models = [NFKRemoteProvider.ollama modelsWithAPIKey:nil error:&error];
if (error.code == kNFKError_RemoteUnreachable) {
    // Ollama is not running.
}
for (NFKRemoteModel *model in models) {
    NSLog(@"%@ (%@)", model.identifier, model.displayName);   // "llama3.2:latest"
}

// The same, off the calling thread.
[NFKRemoteProvider.openAI modelsWithAPIKey:key completionHandler:^(NSArray<NFKRemoteModel *> *models,
                                                                    NSError *error) {
    // populate a picker
}];
```

```swift
let models = try NFKRemoteProvider.ollama.models(withAPIKey: nil)
let names = models.map(\.identifier)
```

The list is returned as the provider orders it and is not filtered: the envelope says nothing about
what a model does, so a hosted list includes embedding and speech models the chat endpoint rejects.
`NFKRemoteModel.raw` keeps each entry for a field the type does not normalize (`ownedBy`, `createdAt`,
and `contextLength` are read where the provider publishes them). `NFKRemoteModelCatalog` is the object
under the convenience, for a timeout, a session, or `isReachableWithError:`.

A preset re-points at another address with one field changed — a runner on another port, or on another
machine on the network — keeping its identity and protocol:

```objc
NFKRemoteProvider *lanOllama = [NFKRemoteProvider.ollama providerWithBaseURL:
                                [NSURL URLWithString:@"http://192.168.1.20:11434/v1"]];
NSURL *transcribe = [NFKRemoteProvider.openAI URLForPath:@"audio/transcriptions"];
```

Embeddings are the same shape everywhere (`POST /embeddings`), and the vector comes back under the
core key the on-device embedders use, so search code does not change with the engine:

```objc
NFKRemoteEmbeddingBackend *embedder =
    [NFKRemoteEmbeddingBackend backendForProvider:NFKRemoteProvider.ollama
                                           apiKey:nil
                                        modelName:@"nomic-embed-text"];   // nil for Anthropic: no endpoint
NFKInferenceResult *one = [embedder runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a red barn" }] error:&error];
NSArray<NSNumber *> *vector = one.embedding;

// A corpus, one request; the ith vector belongs to the ith text.
NSArray<NSArray<NSNumber *> *> *vectors = [embedder embeddingsForTexts:documents error:&error];
```

**Which local runner is up is a question the code should not have to answer.** Discovery probes the
local presets and hands back the ones that reply, so an app serves a user running Ollama, LM Studio,
llama.cpp, vLLM, or an InferKit server without being told which:

```objc
// The five local presets, in the order discovery probes them.
NSArray<NFKRemoteProvider *> *local = NFKRemoteProvider.localProviders;   // ollama, lmstudio, llamacpp, vllm, inferkit

// One call instead of a choice the app cannot make. nil means none of them is running. Blocks, so
// run it off the render thread.
NFKRemoteProvider *running = NFKRemoteProvider.firstAvailableLocalProvider;
id<NFKInferenceBackend> backend =
    [NFKRemoteProvider backendForFirstAvailableLocalProviderWithModelName:@"llama3.2"];

// The whole list, for a picker of the runners this machine has up right now.
for (NFKRemoteProvider *provider in NFKRemoteProvider.availableLocalProviders) {
    NSLog(@"%@ is running", provider.displayName);
}

// One address on its own: any HTTP reply counts, so a rejected key is still a server that is there.
NFKRemoteProvider *stopped = [NFKRemoteProvider.ollama providerWithBaseURL:
                              [NSURL URLWithString:@"http://127.0.0.1:9/v1"]];
NSError *error = nil;
BOOL up = [stopped isReachableWithAPIKey:nil timeout:2.0 error:&error];   // NO, kNFKError_RemoteUnreachable
```

```swift
let running = NFKRemoteProvider.firstAvailableLocalProvider()
let backend = NFKRemoteProvider.backendForFirstAvailableLocalProvider(withModelName: "llama3.2")

// Another port or another machine: pass the list to probe.
let lan = [NFKRemoteProvider.ollama.withBaseURL(URL(string: "http://192.168.1.20:11434/v1")!)]
let reachable = NFKRemoteProvider.availableProviders(among: lan, timeout: 2)

// The completion-handler forms import as async calls under a probe name.
let discovered = await NFKRemoteProvider.probeAvailableLocalProviders()
```

`availableProvidersAmong:timeout:` probes concurrently, so the call costs one timeout rather than one
per address; `firstAvailableProviderAmong:timeout:` probes in order and stops at the first reply. Two
providers are equal when their identifier and base match, so a discovered provider compares to the
preset it came from. `availableLocalProvidersWithCompletionHandler:` and
`firstAvailableLocalProviderWithCompletionHandler:` are the forms that do not block the caller.

**Local runners have a second surface.** The OpenAI-compatible endpoints say nothing about what is
installed, what is loaded, how large a model is, or how to get one. The preset hands back an adapter
over the runner's native API — Ollama and LM Studio have one; llama.cpp and vLLM have nothing beyond
the OpenAI surface, so they answer nil:

```objc
id<NFKLocalModelRunner> runner = NFKRemoteProvider.ollama.localRunner;   // http://localhost:11434
if (!runner.isRunning) { /* show "start Ollama" */ }

for (NFKRemoteModel *model in [runner installedModelsWithError:&error]) {
    // "gpt-oss:20b" · 13.8 GB · MXFP4 · 131072 tokens · completion, tools, thinking
    NSLog(@"%@ %@ %@ %@ %@", model.identifier, model.sizeBytes, model.quantization,
          model.contextLength, model.capabilities);
}
NSArray<NFKRemoteModel *> *loaded = [runner loadedModelsWithError:&error];   // in memory now

// The actions that change the machine are offered only where the runner has them.
if ([runner respondsToSelector:@selector(pullModel:)]) {
    NFKInferenceJob *pull = [runner pullModel:@"llama3.2"];   // Ollama: streams the download
    pull.progressHandler = ^(NFKInferenceJob *job) {
        // job.progress is the fraction of the layer being fetched;
        // job.partialResult carries the runner's status line under NFKOutputText
    };
    pull.completionHandler = ^(NFKInferenceJob *job) { /* job.result or job.error */ };
    // [pull cancel] stops the download
}
```

```swift
let runner = NFKRemoteProvider.ollama.localRunner
let installed = try runner?.installedModels()
let embedder = NFKRemoteEmbeddingBackend.backend(for: .ollama, apiKey: nil, modelName: "nomic-embed-text")
```

A pull of a name the registry does not have fails with the runner's own message — measured against
Ollama 0.33, which answers HTTP 200 and puts the failure in an error line inside the stream, so the
job reads every line rather than trusting the status.

**The remaining modalities have remote backends too**, so every direction an on-device engine serves
has a hosted counterpart answering with the same key. Text to speech (`POST /audio/speech`; served by
openai, groq, together, xai, mistral, and openrouter, and modelstudio's Qwen-Audio voices on its own
route, verified at release) returns an `NFKAudioAsset`
under `NFKOutputAudio`, a WAV by default, which is what `NFKMLXSpeechBackend` writes; a voice is required
and has no default, for the reason a model name has none:

```objc
NFKRemoteSpeechBackend *speaker =
    [NFKRemoteSpeechBackend backendForProvider:NFKRemoteProvider.openAI
                                        apiKey:key modelName:@"gpt-4o-mini-tts" voice:@"alloy"];
NFKAudioAsset *clip = [[speaker runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Rendering complete." }] error:&error]
    outputForKey:NFKOutputAudio];                       // clip.fileURL is a .wav
```

`availableVoicesWithError:` answers the voices the model speaks in. xai, mistral, together, and elevenlabs
serve the list. OpenAI, Groq, and Model Studio publish a fixed set, which `documentedVoices` holds and the
call returns without a request:

<!-- objc-check: given NFKRemoteSpeechBackend *speaker; -->
```objc
for (NFKRemoteVoice *each in [speaker availableVoicesWithError:&error]) {
    NSLog(@"%@ (%@)", each.identifier, [each.languages componentsJoinedByString:@", "]);
}
```

Image generation chooses its operation from the request the way `NFKMLXBackend` does: a prompt alone is
text-to-image (`POST /images/generations`; openai, together, xai, openrouter), an image under
`NFKInputImage` is an edit of it (`POST /images/edits`, multipart; openai, xai), and an image with a
mask under `NFKInputMask` is an inpaint of the mask's region. `NFKParameterWidth`/`Height` become the
service's size; the result is a 32BGRA `CVPixelBuffer` under `NFKOutputImage`:

```objc
NFKRemoteImageBackend *painter =
    [NFKRemoteImageBackend backendForProvider:NFKRemoteProvider.openAI apiKey:key modelName:@"gpt-image-1"];
NFKInferenceRequest *generate =
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a lighthouse at dusk" }
                                parameters:@{ NFKParameterWidth: @1024, NFKParameterHeight: @1024 }
                            outputModality:NFKModalityImage];
CVPixelBufferRef image = (__bridge CVPixelBufferRef)[[painter runInferenceForRequest:generate error:&error]
                                                      outputForKey:NFKOutputImage];

NFKInferenceRequest *edit =                             // image + prompt → image
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"make the sky stormy",
                                              NFKInputImage: (__bridge id)image }];
NFKInferenceRequest *inpaint =                          // + mask → the masked region only
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"add a sailboat",
                                              NFKInputImage: (__bridge id)image,
                                              NFKInputMask: (__bridge id)mask }];
```

A reply that is not a still comes back whole. An animated GIF (`gpt-image-2.6-*` with `output_format`
`gif`) keeps its first frame under `NFKOutputImage` and returns the file as an `NFKVideoAsset` under
`NFKOutputVideo`, written to the backend's `outputDirectoryURL`. An SVG has no bitmap, so its source
comes back under `NFKOutputText` and `NFKOutputImage` is absent. Meta's `muse-image-1.0` answers on the
`meta` preset, where an image under `NFKInputImage` makes the request an edit:

```objc
NFKRemoteImageBackend *flare =
    [NFKRemoteImageBackend backendForProvider:NFKRemoteProvider.openAI apiKey:key modelName:@"gpt-image-2.6-flare"];
NFKInferenceResult *animated = [flare runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a lantern swaying, seamless loop" }
                                parameters:@{ NFKParameterOutputFormat: @"gif", @"frame_count": @9 }] error:&error];
NFKVideoAsset *animation = [animated outputForKey:NFKOutputVideo];      // animation.fileURL is the .gif
NSString *svg = [flare runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a compass icon" }
                                parameters:@{ NFKParameterOutputFormat: @"svg" }] error:&error].text;

NFKRemoteImageBackend *muse =
    [NFKRemoteImageBackend backendForProvider:NFKRemoteProvider.meta apiKey:key modelName:@"muse-image-1.0"];
NFKInferenceResult *fox = [muse runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a red fox in snow" }
                                parameters:@{ NFKParameterWidth: @1792, NFKParameterHeight: @1024 }] error:&error];
```

Black Forest Labs' FLUX API is a job per request, so `NFKBlackForestLabsBackend` submits, polls, and
fetches the sample the way `NFKRemoteVideoBackend` does. The model name is the endpoint's path. Images
and a mask go as the family names them, and a video model's sample comes back as an `NFKVideoAsset`:

```objc
NFKBlackForestLabsBackend *flux =
    [NFKBlackForestLabsBackend backendForProvider:NFKRemoteProvider.blackForestLabs apiKey:key modelName:@"flux-3.1-image"];
NFKInferenceRequest *door =                             // images[] and mask on the FLUX.3 models
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a red door",
                                              NFKInputImage: (__bridge id)photo,
                                              NFKInputMask: (__bridge id)mask }
                                parameters:@{ NFKParameterAspectRatio: @"16:9", @"mode": @"quality" }
                            outputModality:NFKModalityImage];
CVPixelBufferRef painted = (__bridge CVPixelBufferRef)[[flux runInferenceForRequest:door error:&error]
                                                        outputForKey:NFKOutputImage];
```

ElevenLabs answers through the speech backend, whose request picks the route: a prompt and a voice
are speech, an `inputs` list is dialogue, an `eleven_text_to_sound` model is a sound effect, a `music_`
model is music, and audio under `NFKInputAudio` is the voice changer, or audio isolation without a voice:

```objc
NFKRemoteSpeechBackend *eleven =
    [NFKRemoteSpeechBackend backendForProvider:NFKRemoteProvider.elevenLabs
                                        apiKey:key modelName:@"eleven_v4" voice:@"JBFqnCBsd6RMkjVDRZzb"];
NFKAudioAsset *voiceover = [[eleven runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Rendering complete." }
                                parameters:@{ @"voice_settings": @{ @"stability": @0.5 } }] error:&error]
    outputForKey:NFKOutputAudio];
```

And an image beside a prompt is a vision question through the ordinary chat backend — no new class.
`NFKRemoteBackend` puts it on the last user turn as an `image_url` content part (inline, base64 PNG),
which every OpenAI-compatible vision model reads, local runners included; `NFKAnthropicBackend` puts
it there as an `image` block. Measured against a live Ollama with `qwen3.5:27b`: a flat blue square
and "what color is this?" come back "blue".

<!-- objc-check: given CGImageRef frame = NULL; -->
```objc
id<NFKInferenceBackend> eyes = [NFKRemoteProvider backendForProvider:NFKRemoteProvider.ollama
                                                              apiKey:nil modelName:@"qwen3.5:27b"];
NFKInferenceRequest *look = [NFKInferenceRequest requestWithInputs:@{
    NFKInputPrompt: @"What is in this frame?",
    NFKInputImage: (__bridge id)frame }];               // CGImage, CVPixelBuffer, or a BGRA/RGBA MTLTexture
NSString *answer = [[eyes runInferenceForRequest:look error:&error] outputForKey:NFKRemoteBackendTextKey];
```

```swift
let speaker = NFKRemoteSpeechBackend(for: .openAI, apiKey: key, modelName: "gpt-4o-mini-tts", voice: "alloy")
let painter = NFKRemoteImageBackend(for: .openAI, apiKey: key, modelName: "gpt-image-1")
let png = NFKImageCoding.pngData(for: image)            // the codec under both, public
```

The three image representations the contract carries (`CGImage`, `CVPixelBuffer`, `MTLTexture`) are
accepted wherever an image is taken, through `NFKImageCoding`, which is public: PNG bytes or a data
URL out of any of them, and a 32BGRA pixel buffer back from any format ImageIO reads. A pixel buffer
is 32BGRA, 32RGBA, or a camera's 8-bit 4:2:0 format (420v, 420f). Decoded bytes come back upright, with
a photograph's orientation tag applied. A file with a color profile (a Display P3 photograph) is matched
into sRGB by default; set `NFKImageCoding.colorReading` to `NFKImageColorReadingStored` to read its stored
samples, as the reference pipelines' PIL does. Several images
go under `NFKInputImages` (an array), attached in order after `NFKInputImage`.

**The chat backends stream.** `submitInferenceJobForRequest:` on `NFKRemoteBackend` and
`NFKAnthropicBackend` sends the request with streaming on and reads the reply as server-sent events:
each token appends to the job's `partialResult`, the job finishes with the same result the blocking
form returns, and **cancelling the job cancels the request**, so an abandoned completion stops costing
at that moment. `NFKInferenceSubmit` reaches this form too, so the snippet in the contract section
above streams from a remote provider exactly as it does from an on-device one. Measured against a live
Ollama: the reply arrives in more than one piece and the last partial is the final text.

```objc
NFKInferenceJob *job = [backend submitInferenceJobForRequest:request];   // any remote chat backend
job.progressHandler = ^(NFKInferenceJob *j) {
    NSString *soFar = j.partialResult.text;                                 // the text so far, not the delta
};
job.completionHandler = ^(NFKInferenceJob *j) {
    NSString *text = j.result.text;                                         // or j.error
};
[job cancel];                                                               // closes the connection
```

**Tools and structured output** use two contract keys, each translated into the provider's own shape:

```objc
NSDictionary *weather = @{ @"name": @"get_weather",
                           @"description": @"Current weather in a city.",
                           @"parameters": @{ @"type": @"object",
                                             @"properties": @{ @"city": @{ @"type": @"string" } },
                                             @"required": @[ @"city" ] } };
NFKInferenceRequest *ask =
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"What's the weather in Paris?" }
                                parameters:@{ NFKParameterTools: @[ weather ] }
                            outputModality:NFKModalityText];
NFKInferenceResult *turn = [backend runInferenceForRequest:ask error:&error];
for (NSDictionary *call in turn.toolCalls) {          // {id, name, arguments (parsed), argumentsJSON}
    // run the tool, then send its result back as a tool message (NFKToolLoop does both)
}

NSDictionary *schema = @{ @"type": @"object", @"properties": @{ @"answer": @{ @"type": @"integer" } } };
NFKInferenceRequest *structured =
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"What is 6 × 7?" }
                                parameters:@{ NFKParameterJSONSchema: schema }
                            outputModality:NFKModalityText];
NSDictionary *answer = [backend runInferenceForRequest:structured error:&error].structured;   // @{ answer: 42 }
```

`NFKRemoteBackend` sends the tools as OpenAI `function` tools and the schema as a `json_schema`
response format; `NFKAnthropicBackend` sends the tools in the Messages shape and, since that API has
no response format, asks for the schema through a forced tool whose input is the reply. Both assemble
a streamed tool call across its argument deltas. A tool already written in a provider's wire shape
passes through unwrapped. Measured against a live Ollama: asked for the weather with the tool declared,
`qwen3.5:27b` calls `get_weather` with `{"city": "Paris"}`.

**A rate limit is retried.** Every blocking remote call retries a 429, 502, 503, or 504 after the
provider's `Retry-After` or an exponential delay from half a second — `NFKRemoteTransport.retryAttempts`
(default 2) more times, never after a delay above `NFKRemoteTransport.maximumRetryDelay` (default 8 s),
where waiting would cost more than failing. A refused connection is not retried: a server that is not
there is an answer in itself.

**More directions, in and out.** The chat backends take three more inputs beside the prompt, each
riding on the last user turn in the provider's own shape, and one more output:

```objc
// Audio in (OpenAI-compatible only; the Messages API refuses it rather than dropping it):
NFKInferenceRequest *heard = [NFKInferenceRequest requestWithInputs:@{
    NFKInputPrompt: @"What did I ask for?",
    NFKInputAudio: [NFKAudioAsset audioAssetWithFileURL:recording] }];    // wav or mp3, by extension

// A document (PDF), on both — a `file` part for OpenAI, a `document` block for Anthropic:
NFKInferenceRequest *summarized = [NFKInferenceRequest requestWithInputs:@{
    NFKInputPrompt: @"Summarize the brief.",
    NFKInputDocument: briefPDFURL,                                      // NSURL or NSData
    NFKInputDocuments: @[ appendixPDFData ] }];

// A clip, sampled into frames for a vision model (video → text), on both:
NFKInferenceRequest *watched = [NFKInferenceRequest requestWithInputs:@{
    NFKInputPrompt: @"What happens in this clip?",
    NFKInputVideo: [NFKVideoAsset videoAssetWithFileURL:clipURL] }
    parameters:@{ NFKParameterVideoFrameCount: @8 }                    // evenly spaced; 8 by default
    outputModality:NFKModalityText];

// A spoken reply beside the text (OpenAI-compatible only), streamed or not:
NFKInferenceRequest *spoken = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Read me the summary." }
    parameters:@{ NFKParameterAudioOutput: @{ @"voice": @"alloy" } }      // format wav by default
    outputModality:NFKModalityAudio];
NFKInferenceResult *turn = [backend runInferenceForRequest:spoken error:&error];
NFKAudioAsset *voice = [turn outputForKey:NFKOutputAudio];                // turn.text is the transcript
```

`NFKVideoSampling` is the public piece under the clip input: `framesOfVideoAtURL:count:error:` returns
evenly spaced `CGImage`s. Measured against a live Ollama: four frames of a red–green–blue–white clip
and `qwen3.5:27b` names the colours.

The transcription backend gains what the on-device Whisper backend has: `emitsTimestamps` asks for the
verbose reply and adds the segments under `NFKOutputSegments` as `NFKAudioSegment`s, and `translates`
sends the audio to the sibling `/audio/translations` endpoint for an English transcript.

```objc
NFKRemoteTranscriptionBackend *ears = [NFKRemoteTranscriptionBackend backendForProvider:NFKRemoteProvider.groq
                                                                                 apiKey:key modelName:@"whisper-large-v3"];
ears.emitsTimestamps = YES;
NSArray<NFKAudioSegment *> *segments = [ears runInferenceForRequest:request error:&error].segments;
```

Three more services round out the remote surface:

```objc
// Text/image → video, the job-style shape: submit, poll, download. Gemini's Veo through its
// Sora-compatible path; naming xAI, Together, OpenRouter, or Meta instead reaches their video APIs
// with the same request, and apiStyle:NFKRemoteVideoAPIStyleGeminiVeo reaches Veo's native API.
NFKRemoteVideoBackend *director = [NFKRemoteVideoBackend backendForProvider:NFKRemoteProvider.googleGemini
                                                                     apiKey:key modelName:@"veo-3.1-generate-preview"];
NFKInferenceJob *shoot = [director submitInferenceJobForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"a lighthouse at dusk",
                                              NFKInputImage: (__bridge id)firstFrame,        // optional
                                              NFKInputLastFrame: (__bridge id)lastFrame }    // optional
                                parameters:@{ NFKParameterDurationSeconds: @8,
                                              NFKParameterAspectRatio: @"16:9",
                                              NFKParameterResolution: @"1080p",
                                              @"person_generation": @"allow_adult" }         // a Veo option, by name
                            outputModality:NFKModalityVideo]];
shoot.completionHandler = ^(NFKInferenceJob *job) {
    NFKVideoAsset *clip = [job.result outputForKey:NFKOutputVideo];       // an .mp4 on disk
};

// The Responses API: a wire-shaped tool asks for a service-run one; the reply's id continues the
// conversation on the next request under NFKParameterPreviousResponseIdentifier.
NFKRemoteResponsesBackend *responses = [NFKRemoteResponsesBackend backendForProvider:NFKRemoteProvider.openAI
                                                                              apiKey:key modelName:@"gpt-5.6-sol"];
NFKInferenceResult *answer = [responses runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"What changed in Swift 7?" }
                                parameters:@{ NFKParameterTools: @[ @{ @"type": @"web_search" } ] }] error:&error];
NSArray *sources = [answer outputForKey:NFKOutputCitations];            // url_citation annotations
NSString *next = [answer outputForKey:NFKOutputResponseIdentifier];

// GPT-6.3 Astra reads an uploaded clip with the service's video_read tool, which the openai preset adds
// for a video file. A deadline lets it work on a hard task for up to a day as a background job the
// backend polls; the service answers its own clock, and a turn the deadline cuts short says so.
NFKRemoteFileStore *openAIFiles = [NFKRemoteFileStore fileStoreForProvider:NFKRemoteProvider.openAI apiKey:key];
NFKRemoteFile *rally = [openAIFiles uploadFileAtURL:clipURL purpose:@"user_data" error:&error];   // video/mp4
NFKRemoteResponsesBackend *astra = [NFKRemoteResponsesBackend backendForProvider:NFKRemoteProvider.openAI
                                                                          apiKey:key modelName:@"gpt-6.3-astra"];
NFKInferenceResult *watched = [astra runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Where did each shot land?", NFKInputDocument: rally }]
                                                      error:&error];
NSArray *reads = [watched outputForKey:NFKOutputServerToolResults];     // each video_read_call with its frames
NFKInferenceResult *season = [astra runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Schedule an 11-week season for 12 teams." }
                                parameters:@{ NFKParameterReasoningDeadline: @"24h" }] error:&error];
NSString *cutoff = [season outputForKey:NFKOutputReasoningDeadline][@"deadline"];   // ISO 8601 UTC
BOOL ranOut = [[season outputForKey:NFKOutputFinishReason] isEqual:NFKFinishReasonDeadline];

// Astra also hears audio: readsAudio, set on the openai preset, sends NFKInputAudio inline. A service
// whose Responses API takes no audio refuses it.
NSString *heard = [[astra runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"What interrupted the speaker, and when?",
                                              NFKInputAudio: [NFKAudioAsset audioAssetWithFileURL:recordingURL] }]
                                           error:&error] outputForKey:NFKOutputText];

// Further clips go under NFKInputAudios, each as a part of its own, in order.
NFKInferenceRequest *compare = [NFKInferenceRequest requestWithInputs:@{
    NFKInputPrompt: @"Which take is cleaner?",
    NFKInputAudio: [NFKAudioAsset audioAssetWithFileURL:recordingURL],
    NFKInputAudios: @[ [NFKAudioAsset audioAssetWithFileURL:clipURL] ] }];

// readsVideoLocally keeps a clip on this machine: the model asks for the intervals it wants, and the
// backend answers with frames and sound decoded here. Each round of answers is another request.
astra.readsVideoLocally = YES;
NFKInferenceResult *found = [astra runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"When does the door open?",
                                              NFKInputVideo: [NFKVideoAsset videoAssetWithFileURL:clipURL] }] error:&error];
BOOL stoppedEarly = [[found outputForKey:NFKOutputToolTurnLimitReached] boolValue];   // after maximumVideoReadTurns

// A steerable job runs over OpenAI's WebSocket and takes more input while the model works.
NFKSteerableInferenceJob *draft = [astra submitSteerableJobForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Draft a launch plan." }]];
draft.completionHandler = ^(NFKInferenceJob *job) {
    NSLog(@"%@", job.result.text);                                       // answers both messages
};
[draft steerWithRequest:[NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"One developer, two weeks." }]
      completionHandler:^(NSError *refused) {
    // nil once the model has the input; an error when it never got it
}];

// Gemini's Interactions API: the output modality picks speech, an image, music, or video.
NFKGeminiInteractionsBackend *gemini = [NFKGeminiInteractionsBackend backendWithAPIKey:key
                                                                             modelName:@"gemini-3.1-flash-tts-preview"];
gemini.voice = @"Kore";
NFKAudioAsset *spoken = [[gemini runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Say cheerfully: good morning!" }
                                parameters:@{} outputModality:NFKModalityAudio] error:&error] outputForKey:NFKOutputAudio];

// Gemini's generateContent API: the native chat surface Google serves beside Interactions, and the
// one the OpenCode gateways serve their Gemini models on.
NFKGeminiGenerateContentBackend *flash = [NFKGeminiGenerateContentBackend backendForProvider:NFKRemoteProvider.googleGemini
                                                                                      apiKey:key modelName:@"gemini-3.8-flash"];
NFKInferenceResult *plan = [flash runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Plan a day in Oslo." }
                                parameters:@{ NFKParameterReasoningEffort: NFKReasoningEffortModerate }] error:&error];
NSString *thoughts = [plan outputForKey:NFKOutputReasoning];           // thought summaries

// Gemini's voice library: list the voices, design one from a description, and speak with it.
NFKGeminiVoiceLibrary *voices = [NFKGeminiVoiceLibrary voiceLibraryForProvider:NFKRemoteProvider.googleGemini apiKey:key];
NSArray<NFKRemoteVoice *> *british = [voices voicesMatchingFilters:@{ @"language_code": @"en-GB", @"gender": @"female" } error:&error];
NFKRemoteVoice *astronomer = [voices designVoiceWithDescription:@"A warm astronomer in his late sixties with a gentle British accent."
                                                    displayName:@"Astronomer"
                                                     attributes:@{ @"gender": @"male", @"language_code": @"en-GB" }
                                                          error:&error];
NSData *preview = astronomer.sampleAudioData;                           // a WAV of the new voice
gemini.modelName = @"gemini-3.8-flash-tts";
gemini.voice = astronomer.identifier;                                   // voice_…

// Remix a voice by describing the change; the result is a new stored voice and the base is unchanged.
NFKRemoteVoice *older = [voices remixVoiceWithIdentifier:@"Puck"
                                            instructions:@"Slightly older, with a warm British accent and audiobook pacing."
                                             displayName:@"Older Puck" attributes:nil error:&error];

// Voice editing: spoken instructions edit a text, and the whole edited text comes back.
NFKGeminiInteractionsBackend *editor = [NFKGeminiInteractionsBackend backendWithAPIKey:key modelName:@"gemini-3.5-transcribe"];
NSString *edited = [editor runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: wavData }             // "Change the time to 3:30 PM."
                                parameters:@{ @"source_text": @"The meeting is at 2:00 PM tomorrow." }] error:&error].text;

// Gemini's Antigravity agent writes and runs code in a hosted sandbox; what it writes (here an STL
// mesh for a 3D printer) is read back from its environment.
NFKGeminiInteractionsBackend *maker = [NFKGeminiInteractionsBackend backendWithAPIKey:key modelName:@"gemini-4-argon"];
maker.agentName = @"antigravity-preview-09-2026";                       // runs in the background
NFKInferenceResult *built = [maker runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Model a 120 mm laptop stand and save it as out/stand.stl." }
                                parameters:@{ @"environment": @"remote" }] error:&error];
NSString *sandbox = [built outputForKey:NFKGeminiOutputEnvironmentIdentifier];
NFKGeminiEnvironmentStore *environments = [NFKGeminiEnvironmentStore environmentStoreForProvider:NFKRemoteProvider.googleGemini
                                                                                          apiKey:key];
NSData *stl = [environments contentsOfFileAtPath:@"out/stand.stl" inEnvironment:sandbox recursive:NO error:&error];

// Fill-in-the-middle, OCR, and a token count before sending.
NFKRemoteCompletionBackend *infill = [NFKRemoteCompletionBackend backendForProvider:NFKRemoteProvider.mistral
                                                                             apiKey:key modelName:@"codestral-latest"];
NSString *middle = [infill runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"def add(a, b):\n", NFKInputSuffix: @"\nprint(add(1, 2))" }]
                                            error:&error].text;
NFKRemoteOCRBackend *reader = [NFKRemoteOCRBackend backendForProvider:NFKRemoteProvider.mistral apiKey:key modelName:@"mistral-ocr-latest"];
NSString *markdown = [reader runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputDocument: pdfURL }] error:&error].text;
NFKRemoteTokenCounter *counter = [NFKRemoteTokenCounter counterForProvider:NFKRemoteProvider.anthropic apiKey:key modelName:@"claude-opus-5-5"];
NSNumber *tokens = [counter tokenCountForRequest:request error:&error];
NFKRemoteTokenCounter *museCounter = [NFKRemoteTokenCounter counterForProvider:NFKRemoteProvider.meta apiKey:key modelName:@"muse-spark-1.3"];
NSNumber *museTokens = [museCounter tokenCountForRequest:request error:&error];   // POST /responses/input_tokens

// A live spoken conversation over a WebSocket; the same calls reach xAI, Gemini Live, and the
// streaming transcription and speech sockets through apiStyle.
NFKRealtimeSession *live = [NFKRealtimeSession sessionForProvider:NFKRemoteProvider.openAI
                                                         apiStyle:NFKRealtimeAPIStyleOpenAIConversation
                                                           apiKey:key modelName:@"gpt-realtime-2.1"];
live.voice = @"marin";
live.audioHandler = ^(NSData *pcm) { /* 16-bit PCM at live.outputSampleRate, on the socket's queue */ };
live.textHandler = ^(NSString *text, NFKRealtimeTextKind kind) { NSLog(@"%@", text); };
[live connect];
[live appendAudio:microphonePCM];          // 16-bit mono at live.inputSampleRate
[live commitAudio];
[live requestResponse];

// Gemini 4 Live watches a camera or screen feed and speaks when the scene changes. Its instructions
// and tools change while the session stays open.
NFKRealtimeSession *watcher = [NFKRealtimeSession sessionForProvider:NFKRemoteProvider.googleGemini
                                                            apiStyle:NFKRealtimeAPIStyleGeminiLive
                                                              apiKey:key modelName:@"gemini-4-live"];
watcher.extraConfiguration = @{ @"proactivity": @{ @"proactiveVideo": @YES } };
watcher.audioHandler = ^(NSData *pcm) { /* 24 kHz 16-bit PCM to play */ };
[watcher connect];
[watcher appendVideoFrame:cameraJPEG mimeType:@"image/jpeg"];   // at most one frame per second
[watcher updateInstructions:@"Describe only what changed." tools:nil];

// Live dictation on Meta's speech-to-text socket. The key rides in the first frame, and audio
// appended before the service acknowledges is held and sent in order.
NFKRealtimeSession *dictation = [NFKRealtimeSession sessionForProvider:NFKRemoteProvider.meta
                                                              apiStyle:NFKRealtimeAPIStyleMetaTranscription
                                                                apiKey:key modelName:@"muse-voice-transcribe-1.0"];
dictation.language = @"English";
dictation.extraConfiguration = @{ @"mode": @"ENDPOINTING" };            // a final text per turn
dictation.textHandler = ^(NSString *text, NFKRealtimeTextKind kind) { NSLog(@"%@", text); };
dictation.closeHandler = ^(NSError *closeError) { /* nil after the service's normal close */ };
[dictation connect];
[dictation appendAudio:microphonePCM];     // 16-bit mono at dictation.inputSampleRate (24 kHz)
[dictation finishInput];                   // endStream; keep the session until closeHandler runs

// Full duplex: GPT-Live and Gemini Live Duplex listen and speak at once, with no turn to commit.
NFKRealtimeSession *duplex = [NFKRealtimeSession sessionForProvider:NFKRemoteProvider.openAI
                                                           apiStyle:NFKRealtimeAPIStyleOpenAILive
                                                             apiKey:key modelName:@"gpt-live-1.2"];
duplex.voice = @"marin";
duplex.extraConfiguration = @{ @"speech_eagerness": @"low" };
[duplex connect];                          // session.start; what follows is held until session.started
[duplex appendAudio:microphonePCM];        // 24 kHz, or 16 kHz when inputSampleRate says so
[duplex appendContext:@"The caller is a returning customer." kind:NFKRealtimeContextKindThinking
 delegationIdentifier:nil];
[duplex finishInput];                      // session.close

// Video reaches GPT-Live over WebRTC alone, through a libwebrtc build the app embeds
// (WebRTC.framework or LiveKitWebRTC.framework). Without one the session is nil and the error says
// what is missing.
NFKRealtimeSession *sighted = [NFKRealtimeSession webRTCSessionForProvider:NFKRemoteProvider.openAI
                                                                  apiStyle:NFKRealtimeAPIStyleOpenAILive
                                                                    apiKey:key modelName:@"gpt-live-1.2"
                                                                   runtime:nil error:&error];
sighted.audioHandler = ^(NSData *pcm) { /* 10 ms at a time, silence included */ };
[sighted connect];                         // posts the offer; failures reach errorHandler and closeHandler
[sighted appendAudio:microphonePCM];       // goes out at the pace of real time
[sighted appendVideoFrame:cameraJPEG mimeType:@"image/jpeg"];   // or appendVideoPixelBuffer: at camera rate

NFKRealtimeSession *partner = [NFKRealtimeSession sessionForProvider:NFKRemoteProvider.googleGemini
                                                            apiStyle:NFKRealtimeAPIStyleGeminiLiveInteractions
                                                              apiKey:key modelName:@"gemini-live-duplex-1"];
partner.voice = @"Fola";
partner.extraConfiguration = @{ @"generation_config": @{ @"thinking_level": @"low" } };
[partner connect];                         // creates the interaction, then attaches the socket to it
[partner appendAudio:microphonePCM];       // 16 kHz; zero PCM in silence keeps inference running
[partner appendVideoFrame:cameraJPEG mimeType:@"image/jpeg"];   // at most one frame per second

// Files: upload once, then name the file in any request that takes a document or image.
NFKRemoteFileStore *files = [NFKRemoteFileStore fileStoreForProvider:NFKRemoteProvider.anthropic apiKey:key];
NFKRemoteFile *contract = [files uploadFileAtURL:pdfURL purpose:nil error:&error];
NFKInferenceResult *summary = [claude runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Summarize the termination clause.",
                                              NFKInputDocument: contract }] error:&error];

// A hosted retrieval store: create it, add the uploaded file, search it.
NFKRemoteRetrievalStore *library = [NFKRemoteRetrievalStore retrievalStoreForProvider:NFKRemoteProvider.openAI apiKey:key];
NFKRetrievalStoreRecord *store = [library createStoreNamed:@"Contracts" options:nil error:&error];
[library uploadData:pdfData filename:@"contract.pdf" toStore:store.identifier error:&error];
NSArray<NFKRetrievalMatch *> *matches = [library searchStores:@[ store.identifier ] query:@"notice period"
                                                        limit:5 filter:nil error:&error];

// Usage and spend. The admin key comes from the app's user at run time, never from the binary.
NFKRemoteUsageReporter *usage = [NFKRemoteUsageReporter reporterForProvider:NFKRemoteProvider.anthropic apiKey:userAdminKey];
NSArray<NFKCostEntry *> *spend = [usage costsFromDate:monthStart toDate:nil groupBy:@[ @"description" ] error:&error];
NSDecimalNumber *total = [spend valueForKeyPath:@"@sum.amount"];   // dollars

// Rerank, the same shape as the on-device NFKMLXModernBERTReranker (Together and OpenRouter serve it):
NFKRemoteReranker *ranker = [NFKRemoteReranker rerankerForProvider:NFKRemoteProvider.together
                                                            apiKey:key modelName:@"Salesforce/Llama-Rank-V1"];
NSArray<NSNumber *> *order = [ranker rankedIndicesForQuery:query documents:shortlist error:&error];
// The same reranker as a backend, which also states the usage and, on OpenRouter, the cost:
NFKInferenceResult *ranking = [ranker runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: query, NFKInputDocuments: shortlist }] error:&error];
NSArray<NSNumber *> *sameOrder = ranking.structured[NFKRerankRankedIndices];

// Moderation (OpenAI and Mistral): per-category scores, most confident first, and the verdict.
NFKRemoteModerationBackend *gate = [NFKRemoteModerationBackend backendForProvider:NFKRemoteProvider.openAI
                                                                           apiKey:key modelName:@"omni-moderation-latest"];
NFKInferenceResult *verdict = [gate runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: userText }] error:&error];
BOOL flagged = [verdict.structured[@"flagged"] boolValue];
NFKClassification *top = verdict.classifications.firstObject;           // e.g. "harassment" 0.91
```

### Typed decisions (`NFKTypeSafeBackend`, Jev)

Jev, TypeSafe AI's System One model, answers typed questions about a state instead of generating text:
a choice among named options, a score on an ordered scale, or a noul, which is the probability that a
statement holds. The wire shape shares nothing with the chat protocols, so the `typesafe` preset has
its own backend; the factory hands it back. The model is required, and `jev-latest` is the alias of the
current release.

```objc
NFKTypeSafeBackend *jev = (NFKTypeSafeBackend *)[NFKRemoteProvider backendForProvider:NFKRemoteProvider.typeSafe
                                                                               apiKey:key modelName:@"jev-latest"];

NSDictionary<NSString *, NFKDecisionQuestion *> *questions = @{
    @"department": [NFKDecisionQuestion choiceQuestionWithInstructions:@"Which team should handle this?"
                                                               options:@[ @"billing", @"technical", @"sales" ]
                                                          descriptions:@{ @"billing": @"Payments, invoicing, refunds",
                                                                          @"technical": @"Bugs, outages, integrations" }],
    @"severity": [NFKDecisionQuestion scoreQuestionWithInstructions:@"How severe is the problem?"
                                                             levels:@[ @"low", @"medium", @"high" ]],
    @"urgent":   [NFKDecisionQuestion noulQuestionWithInstructions:@"The customer needs an answer today."],
};

// The state is a string, or a JSON-serializable record or conversation. The answers come back keyed
// as the questions were, each carrying the fields its type has and the probabilities behind it.
NSDictionary<NSString *, NFKDecisionAnswer *> *answers =
    [jev answersForState:@"Help! My payouts have been failing for 3 days." questions:questions error:&error];
answers[@"department"].choice;                          // "technical"
answers[@"department"].probabilities[@"technical"];     // 0.85
answers[@"severity"].score;                             // 1.6, between "medium" and "high"
answers[@"urgent"].probability;                         // 0.91

// The same through the contract: NFKInputState + NFKInputQuestions in, NFKOutputAnswers out, the
// whole reply under NFKOutputStructured and the token count under NFKOutputUsage.
NFKInferenceRequest *ask = [NFKInferenceRequest requestWithInputs:@{ NFKInputState: record,
                                                                    NFKInputQuestions: questions }];
NFKInferenceResult *decided = [jev runInferenceForRequest:ask error:&error];
decided.answers[@"urgent"].probability;
```

```swift
let jev = NFKRemoteProvider.backend(for: .typeSafe, apiKey: key, modelName: "jev-latest") as! NFKTypeSafeBackend
let questions = [
    "department": NFKDecisionQuestion.choiceQuestion(withInstructions: "Which team should handle this?",
                                                     options: ["billing", "technical", "sales"]),
    "urgent": NFKDecisionQuestion.noulQuestion(withInstructions: "The customer needs an answer today."),
]
let answers = try jev.answers(forState: "Help! My payouts have been failing for 3 days.", questions: questions)
answers["department"]?.choice        // "technical"
```

A question already in the service's own shape (`{type, instructions, criteria}`) goes under
`NFKInputQuestions` as a dictionary and passes through. A rate limit or an overload (429, 529) is
retried through `NFKRemoteTransport` like every other blocking remote call.

### Typed decisions (`NFKOpenAIDecisionsBackend`, OpenAI's Decisions API)

OpenAI's Decisions API answers the same three question types as Jev and takes the same request, so
`NFKOpenAIDecisionsBackend` reads the questions and returns the answers `NFKTypeSafeBackend` does. It
is one more route on the `openai` preset (`POST /decisions`). The model is required, and `gpt-6-luna`
is the one the service accepts. A noul is sent as the service's predicate, each question is named by
its identifier, and an image beside the state rides inline.

```objc
NFKOpenAIDecisionsBackend *luna = [NFKOpenAIDecisionsBackend backendForProvider:NFKRemoteProvider.openAI
                                                                        apiKey:key modelName:@"gpt-6-luna"];
NSDictionary<NSString *, NFKDecisionAnswer *> *answers =
    [luna answersForState:@"Help! My payouts have been failing for 3 days."
                questions:@{ @"department": [NFKDecisionQuestion choiceQuestionWithInstructions:@"Which team should handle this?"
                                                                                       options:@[ @"billing", @"technical", @"sales" ]],
                             @"urgent":     [NFKDecisionQuestion noulQuestionWithInstructions:@"The customer needs an answer today."] }
                    error:&error];
answers[@"department"].choice;                          // "technical"
answers[@"urgent"].probability;                         // 0.91

// Text and an image as the shared evidence; the photo is sent as a PNG data URL.
NFKInferenceRequest *inspect = [NFKInferenceRequest requestWithInputs:@{
    NFKInputState: @"Inspect the product in this photo.",
    NFKInputImage: (__bridge id)photo,
    NFKInputQuestions: @{ @"damaged": [NFKDecisionQuestion noulQuestionWithInstructions:@"The product has visible damage."] } }];
NFKDecisionAnswer *damaged = [luna runInferenceForRequest:inspect error:&error].answers[@"damaged"];
if (damaged.isRefused) {
    // The service declined this one question; the others are answered.
}
```

```swift
let luna = NFKOpenAIDecisionsBackend(for: .openAI, apiKey: key, modelName: "gpt-6-luna")!
let answers = try luna.answers(forState: "Help! My payouts have been failing for 3 days.", questions: questions)
answers["urgent"]?.probability       // 0.91
```

A dictionary state is sent as its JSON text and `NFKInputMessages` as a "role: content" transcript,
because the service reads a string or user messages only. A question already in the service's shape
(`{type, name, instructions, choices | levels}`) passes through. `safety_identifier` and any other body
field go in as request parameters.

### Typed decisions (`NFKGeminiDecisionsBackend`, Gemini's Decisions API)

Gemini's Decisions API (`POST /v1beta/decisions`) answers the same three question types and takes the
same request, so `NFKGeminiDecisionsBackend` reads the questions and returns the answers
`NFKTypeSafeBackend` does. It is one more route beside the `gemini` preset's OpenAI layer. The model is
required, and `gemini-decision-1` is the one the service accepts. The evidence can be text, images,
audio, video, and PDFs together.

```objc
NFKGeminiDecisionsBackend *decider = [NFKGeminiDecisionsBackend backendForProvider:NFKRemoteProvider.googleGemini
                                                                            apiKey:key modelName:@"gemini-decision-1"];
NSDictionary<NSString *, NFKDecisionAnswer *> *answers =
    [decider answersForState:@"Help! My payouts have been failing for 3 days."
                   questions:@{ @"department": [NFKDecisionQuestion choiceQuestionWithInstructions:@"Which team should handle this?"
                                                                                          options:@[ @"billing", @"technical", @"sales" ]],
                                @"urgent":     [NFKDecisionQuestion noulQuestionWithInstructions:@"The customer needs an answer today."] }
                       error:&error];
answers[@"department"].choice;                          // "technical"
answers[@"urgent"].probability;                         // 0.91
answers[@"urgent"].confidence;                          // 0.91; this service reports one for a noul too

// A photo and a voice memo as the shared evidence, each sent as a content block after the text.
NFKInferenceRequest *inspect = [NFKInferenceRequest requestWithInputs:@{
    NFKInputState: @"Inspect the returned parcel.",
    NFKInputImage: (__bridge id)photo,
    NFKInputAudio: [NFKAudioAsset audioAssetWithFileURL:recordingURL],
    NFKInputQuestions: @{ @"damaged": [NFKDecisionQuestion noulQuestionWithInstructions:@"The parcel has visible damage."
                                                                           trueMeaning:@"a crack, a dent, or a tear"
                                                                          falseMeaning:nil] } }
                                                           parameters:@{ @"resolution": @"low" }
                                                       outputModality:NFKModalityText];
NFKDecisionAnswer *damaged = [decider runInferenceForRequest:inspect error:&error].answers[@"damaged"];
```

```swift
let decider = NFKGeminiDecisionsBackend(for: .googleGemini, apiKey: key, modelName: "gemini-decision-1")!
let answers = try decider.answers(forState: "Help! My payouts have been failing for 3 days.", questions: questions)
answers["urgent"]?.probability       // 0.91
```

A dictionary state is sent as its JSON text and `NFKInputMessages` as a "role: content" transcript. An
array state is taken as the service's own content blocks and sent as is, and so is a question
already in the service's shape (`{type, instructions, criteria}`). An `NFKRemoteFile` the Files API
keeps rides by its URI. A `resolution` request parameter (`low`, `medium`, `high`, `ultra_high`) rides
on each image and video block. The service blocks a whole request its safety filters refuse with
HTTP 400, so no single question comes back refused.

### The Messages route beyond Anthropic, and the prefix check (`NFKAnthropicBackend`)

`+backendForProvider:apiKey:modelName:` builds the Messages backend for a preset that serves the
route. Meta serves its Muse models there behind a Bearer key, which the factory sets. The route
refuses stop sequences, so the backend applies them to the reply:

```objc
NFKAnthropicBackend *museChat = [NFKAnthropicBackend backendForProvider:NFKRemoteProvider.meta
                                                                 apiKey:key modelName:@"muse-spark-1.3"];
museChat.maxTokens = 4096;
NFKInferenceRequest *rivers = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Name three rivers." }
                                                          parameters:@{ NFKParameterReasoningEffort: NFKReasoningEffortModerate,
                                                                        NFKParameterStopSequences: @[ @"\n\n" ] }];
NFKInferenceResult *named = [museChat runInferenceForRequest:rivers error:&error];
NSNumber *inputTokens = [museChat tokenCountForRequest:rivers error:&error];
```

Claude Opus 5.6, Claude Sonnet 5.6, Claude Fable 5.2, and Claude Mythos 5.2 refuse a request that
replays a thinking block after the system prompt, the tools, or an earlier message changed. The backend sends such a request once more
without the refused thinking and reports what it removed. Asking the API to drop the blocks itself
saves the refused request on every later turn of that conversation:

<!-- objc-check: given NFKInferenceRequest *conversation = nil; -->
```objc
NFKAnthropicBackend *fable = [NFKAnthropicBackend backendForProvider:NFKRemoteProvider.anthropic
                                                              apiKey:key modelName:@"claude-fable-5-2"];
NFKInferenceResult *reply = [fable runInferenceForRequest:conversation error:&error];
NSArray<NSDictionary *> *changed = [reply outputForKey:NFKAnthropicBackendInputTransformationsKey];
if (changed.count > 0) {
    // The history holds a change. The API drops the invalid blocks for the rest of this conversation.
    fable.prefixMismatchBehavior = NFKAnthropicPrefixMismatchBehaviorDropBlock;
}
fable.recoversFromPrefixMismatch = NO;       // for a caller that wants the 400 itself
```

```swift
let fable = NFKAnthropicBackend(for: .anthropic, apiKey: key, modelName: "claude-fable-5-2")!
let reply = try fable.runInference(for: conversation)
if let changed = reply.output(forKey: NFKAnthropicBackendInputTransformationsKey) as? [[String: Any]], !changed.isEmpty {
    fable.prefixMismatchBehavior = .dropBlock
}
```

Midjourney has no official public API, so there is no preset for it. Codex is OpenAI's agent using
the OpenAI API, so it is the `openai` preset. OpenCode's gateways are the `opencode` and `opencode-go`
presets.

## Serving a model to other machines

`NFKInferenceServer` hosts any backend under a model name and serves it over HTTP, so a Mac with the
weights answers for a phone, a tvOS box, or another Mac. Two surfaces share one port:

- The OpenAI-compatible routes (`/v1/chat/completions`, `/embeddings`, `/audio/transcriptions`,
  `/audio/speech`, `/images/generations`, `/images/edits`, `/models`), which the core's remote clients
  and any OpenAI client library reach unchanged.
- The native route, `/v1/inferkit/run`, which carries the whole request and result, so a depth map,
  a mask, a multi-array, detections, or an audio file crosses exactly. `NFKRemoteInferKitBackend` is
  its client, and it is what `backendForProvider:` builds for the `inferKit` preset.

On the machine that has the model:

<!-- objc-check: given id<NFKInferenceBackend> depthBackend = nil, chatBackend = nil; -->
```objc
NFKInferenceServer *server = [[NFKInferenceServer alloc] init];
server.apiKey = key;                     // required for clients on other machines unless requiresAPIKey is NO
server.serviceName = @"Studio";          // the name it advertises over Bonjour
[server addBackend:depthBackend forModelName:@"depth"];
[server addBackend:chatBackend forModelName:@"qwen3"];
if (![server startWithError:&error]) {
    // NFKInferenceServerErrorAPIKeyRequired, or NFKInferenceServerErrorListenFailed when the port is taken.
}
```

On another machine, find the server over Bonjour or name its address, then use the backend the preset
builds. A client on the server's own machine needs no key.

```objc
NFKRemoteProvider *studio = [NFKRemoteProvider discoverInferKitServersWithTimeout:2.0].firstObject;
NFKRemoteProvider *byAddress = [NFKRemoteProvider.inferKit providerWithBaseURL:
                                [NSURL URLWithString:@"http://studio.local:11480/v1"]];

id<NFKInferenceBackend> depth = [NFKRemoteProvider backendForProvider:studio ?: byAddress
                                                              apiKey:key modelName:@"depth"];
NFKInferenceResult *result = [depth runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: frame }] error:&error];
id map = [result outputForKey:NFKOutputImage];   // the hosted model's own float map, byte for byte

// The OpenAI-compatible routes serve the same models to the core's other clients.
NFKRemoteBackend *chat = [NFKRemoteBackend backendWithEndpointURL:[byAddress URLForPath:@"chat/completions"]];
chat.apiKey = key;
chat.modelName = @"qwen3";
NFKRemoteEmbeddingBackend *embedder = [NFKRemoteEmbeddingBackend backendForProvider:byAddress apiKey:key
                                                                          modelName:@"qwen3"];
```

```swift
let server = NFKInferenceServer()
server.apiKey = key
server.addBackend(depth, forModelName: "depth")
try server.start()

// Elsewhere: the awaited discovery is named probeInferKitServers(timeout:).
let studio = await NFKRemoteProvider.probeInferKitServers(timeout: 2).first
```

A streamed request (`submitInferenceJobForRequest:` on either client) reports the hosted job's partial
results as they arrive, and cancelling it cancels the run on the server. Each hosted backend runs one
request at a time by default (`maximumConcurrentRunsPerModel`) and later ones queue. A failure keeps
its code: the native client receives the hosted backend's `NSError` with its domain and code, and the
OpenAI-compatible clients receive the core code through `NFKRemoteTransport`. Setting `TLSIdentity`
serves HTTPS, at TLS 1.3 unless `minimumTLSVersion` lowers the floor to TLS 1.2. On iOS, an app that serves or browses lists `_inferkit._tcp` under `NSBonjourServices`
and carries `NSLocalNetworkUsageDescription`.

### Load and model status

A server reports each model's load and what its backend loaded, and the machine's state, at
`GET /v1/inferkit/status`. `NFKServerStatus` reads it typed. Every run reply carries the model's load
too, in `X-InferKit-Limit`, `X-InferKit-Running`, `X-InferKit-Queued`, and
`X-InferKit-Estimated-Wait`.

<!-- objc-check: given NFKInferenceServer *server = nil; NFKRemoteProvider *studio = nil; -->
```objc
server.maximumQueuedRunsPerModel = 8;    // a ninth waiting request gets 503 with a Retry-After
server.reportsHostDetails = NO;          // leaves out the machine; the models' load stays

NFKServerStatus *status = [NFKServerStatus fetchFromBaseURL:studio.baseURL apiKey:key error:&error];
NFKServerModelStatus *chat = [status modelNamed:@"qwen3"];
NSNumber *wait = chat.estimatedWaitSeconds;                  // nil until a run has finished
NSNumber *reused = chat.cachedInputShare;                     // input the prompt cache served, 0...1
NSDictionary *live = chat.backendStatus;                      // e.g. an MLX backend's conversation caches
NSNumber *parameters = chat.modelInfo[NFKModelInfoParameterCount];
BOOL hot = status.host.thermalState >= NFKServerThermalStateSerious;
NSString *chip = studio.advertisedProperties[@"chip"];      // from the Bonjour record, no request
```

```swift
let status = try NFKServerStatus.fetch(baseURL: studio.baseURL, apiKey: key)
let wait = status.modelNamed("qwen3")?.estimatedWaitSeconds
let reused = status.modelNamed("qwen3")?.cachedInputShare      // nil until a backend reports a cached count
let awaited = try await NFKServerStatus.fetchStatus(baseURL: studio.baseURL, apiKey: key)
```

The host's GPU utilization counts every process and reads near 1 while a single run executes, so a
client choosing a server compares the queue figures and the estimated wait.

### Catalog models under presets and aliases

A server hosts a catalog model by identifier and options; the catalog's build entry builds it when a
request first needs it. A preset that changes load options becomes a model of its own, one that only
fills request defaults shares the base's backend, and a suggested request-defaults preset of the
model's descriptor is served as `model@preset` without being added. A client reads the server's
catalog, its machine, and a model's memory estimate there.

```objc
NFKInferenceServer *server = [[NFKInferenceServer alloc] init];
[server addModelWithIdentifier:@"example.chat" options:nil catalog:nil forModelName:@"chat" error:&error];
NFKModelPreset *q4 = [[NFKModelPreset alloc] initWithIdentifier:@"q4" title:@"4-bit" help:nil
                                            baseModelIdentifier:nil
                                                    loadOptions:@{ NFKModelLoadOptionQuantizationBits: @4 }
                                                requestDefaults:nil suggested:NO extensions:nil];
NFKModelPreset *cool = [[NFKModelPreset alloc] initWithIdentifier:@"cool" title:nil help:nil
                                              baseModelIdentifier:nil loadOptions:nil
                                                  requestDefaults:@{ NFKParameterTemperature: @0.2 }
                                                        suggested:NO extensions:nil];
[server addPreset:q4 forBaseModelName:@"chat" error:&error];     // chat@q4 loads on its own
[server addPreset:cool forBaseModelName:@"chat" error:&error];   // chat@cool shares chat's backend
[server addAlias:@"gpt-4o" forModelName:@"chat" requestDefaults:nil error:&error];
[server addToolForModelName:@"chat@q4" outputModality:NFKModalityText purpose:nil error:&error];  // MCP tool chat__q4
[server startWithError:&error];

NFKRemoteInferKitBackend *client = [NFKRemoteInferKitBackend backendWithBaseURL:server.localBaseURL];
client.modelName = @"chat@q4";
NFKInferenceResult *result = [client runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"hi" }] error:&error];
NSString *base = client.lastReportedLoad.baseModelName;           // "chat", from X-InferKit-Base-Model

NFKModelCatalog *served = [client fetchModelCatalogWithError:&error];          // GET /v1/inferkit/catalog
NFKHardwareProfile *machine = [client fetchServerHardwareProfileWithError:&error];  // the status route's snapshot
NFKModelMemoryConstraints *limits = nil;
NFKModelMemoryEstimate *needs = [client fetchMemoryEstimateForModelNamed:@"chat@q4" options:nil
                                                             constraints:&limits error:&error];
```

```swift
try server.addModel(identifier: "example.chat", options: nil, catalog: nil, forModelName: "chat")
try server.addPreset(q4, forBaseModelName: "chat")
try server.addAlias("gpt-4o", forModelName: "chat", requestDefaults: [NFKParameterTemperature: 0.2])
let tool = try server.addTool(forModelName: "chat@q4", outputModality: .text, purpose: nil)  // "chat__q4"
```

### Balancing across servers

`NFKBalancedBackend` sends each request to whichever server hosting the model is expected to start
it soonest. It moves a request that never started (the server was unreachable, its queue was full, or
it does not host the model) to the next server. A server running hot or under critical memory
pressure serves only when no other can. A conversation stays on the server that answered it, where a
backend that keeps its prompt reuses it; `NFKParameterConversationKey` names one, and a chat without
a key is known by its opening messages.

<!-- objc-check: given NFKInferenceServer *server = nil; -->
```objc
NFKBalancedBackend *balanced = [NFKBalancedBackend backendWithModelName:@"qwen3"];
balanced.apiKey = key;
[balanced addServerWithBaseURL:[NSURL URLWithString:@"http://studio.local:11480/v1"] apiKey:nil];
[balanced startDiscoveryWithInterval:30];       // and every server Bonjour finds
NFKInferenceResult *reply = [balanced runInferenceForRequest:
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Summarize the meeting." }] error:&error];
NSURL *answeredBy = balanced.lastServerBaseURL;

// A conversation's turns go to one server.
NFKInferenceRequest *turn = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"And the action items?" }
                                                        parameters:@{ NFKParameterConversationKey: @"meeting-42" }];
reply = [balanced runInferenceForRequest:turn error:&error];

// Hosted in a server of its own, it makes that server the load balancer for the others.
[server addBackend:balanced forModelName:@"qwen3"];
```

```swift
let balanced = NFKBalancedBackend(modelName: "qwen3")
balanced.policy = .fewestOutstanding
balanced.addServer(withBaseURL: studio, apiKey: key)
let reply = try balanced.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "Summarize the meeting."]))
balanced.conversationWaitAllowance = 30   // seconds a conversation waits for its own server
let turn = NFKInferenceRequest(inputs: [NFKInputPrompt: "And the action items?"],
                               parameters: [NFKParameterConversationKey: "meeting-42"])
```

## Model gallery

Every shipped MLX model is built the same way: a direct `@objc` factory (`+backendWith…weightsURL:` for
local weights, `nil` → random weights that run; `+backendWith…repo:weightsPath:…` to download and build).
The compiled `MLXModelGalleryExamples` builds and runs each of these. Grouped by task:

```swift
// Upscaling & restoration (image → image)
let upscaler   = try NFKMLXRealESRGAN.backend(variant: .x4, weightsURL: nil)   // "real-esrgan-x4"; .generalX4V3/.animeVideoV3 run the compact generator
let swinIR     = try NFKMLXSwinIR.backend(weightsURL: nil)                      // "swinir-x4"; every release: .classicalX2…X8, .lightweightSRX2…X4, .realWorldX4Medium/Large
let realWorld  = try NFKMLXSwinIR.backend(variant: .realWorldX4Large, weightsURL: nil)
let hat        = try NFKMLXHAT.backend(variant: .large, weightsURL: nil)        // "hat-l-x4"; .base / .realWorld
let denoiser   = try NFKMLXNAFNet.backend(weightsURL: nil)                      // "nafnet"; .sidd/.goPro/.reds/.siddWidth64/.goProWidth64
let lowLight   = try NFKMLXZeroDCE.backend(weightsURL: nil)                     // "zero-dce"
let lowLight2  = try NFKMLXZeroDCEPlus.backend(weightsURL: nil)                 // "zero-dce-plus"
let stylizer   = try NFKMLXStyleTransfer.backend(weightsURL: nil)              // "fast-style-transfer"
let adain      = try NFKMLXAdaIN.backend(encoderURL: nil, decoderURL: nil)      // "adain"; style image under NFKInputControl
let colorizer  = try NFKMLXColorizer.backend(weightsURL: nil)                  // "colorizer-eccv16"
let siggraph   = try NFKMLXSiggraphColorizer.backend(weightsURL: nil)          // "colorizer-siggraph17"; a hint image under .hintKey applies where the mask under .hintMaskKey is white
let ddcolor    = try NFKMLXDDColor.backend(variant: .modelscope, weightsURL: nil)  // "ddcolor"; .paper / .artistic
let faceRestore = try NFKMLXCodeFormer.backend(weightsURL: nil)                // "codeformer"

// Depth (image → grayscale depth)
let depth = try NFKMLXDepthAnything.backend(variant: .small, weightsURL: nil)  // "depth-anything-v2-small"

// Surface normals (image → normal map), from the release directory
let normals = try NFKMLXStableNormal.backend(directoryURL: yosoDir)           // "stablenormal-turbo"

// 3D reconstruction (image → NFKMesh under NFKOutputMesh)
let triposr = try NFKMLXTripoSR.backend(weightsURL: nil)                      // "triposr"; .resolution / .threshold / .foregroundRatio / .vertexColors under NFKMLXTripoSRParameterKey
let stableFast3D = try NFKMLXStableFast3D.backend(weightsURL: nil, grid: .lattice(divisions: 8))  // "stable-fast-3d"; a textured mesh with an NFKMeshMaterial
let spar3D = try NFKMLXSPAR3D.backend(weightsURL: nil, grid: .lattice(divisions: 8))  // "spar3d"; the mesh and its points under NFKOutputPointCloud
let hi3dgen = try NFKMLXHi3DGenFactory.backend(directoryURL: hi3dgenDir, normalDirectoryURL: yosoDir, encoderWeightsURL: dinov2URL,
                                               birefnetWeightsURL: birefnetURL, residency: .staged)  // "hi3dgen"; the mesh and the normal map it conditions on
let tripoSG = try NFKMLXTripoSGFactory.backend(directoryURL: tripoSGDir, birefnetWeightsURL: birefnetURL,
                                               residency: .staged)  // "triposg"; .backend(variant: .scribble, …) is "triposg-scribble"
let midi3D = try NFKMLXMIDI3DFactory.backend(directoryURL: midi3DDir, residency: .staged)  // "midi-3d"; a photo and its label map under NFKInputMask, one mesh an object under NFKOutputMeshes
let groundedSAM = try NFKMLXGroundedSegmentation.backend(detectorDirectoryURL: groundingDINODir,
                                                         segmenterDirectoryURL: samDir)  // "grounded-sam"; phrases under NFKInputPrompt, MIDI-3D's label map under NFKOutputMask

// Matting (plate → foreground image + alpha under NFKOutputMask)
let cutout   = try NFKMLXU2Net.backend(variant: .full, weightsURL: nil)        // "u2net"
let dichotomous = try NFKMLXISNet.backend(weightsURL: nil)                     // "isnet"
let highRes  = try NFKMLXBiRefNet.backend(weightsURL: nil)                     // "birefnet"; resizes to 1024
let videoKey = try NFKMLXRVM.backend(weightsURL: nil)                          // "robust-video-matting" (MobileNetV3); .resNet50 is the heavier release
let portrait = try NFKMLXMODNet.backend(weightsURL: nil)                       // "modnet"
let sam2     = try NFKMLXSAM2.backend(variant: .tiny, release: .sam21, weightsURL: nil)  // "sam2"; a click under NFKSAMPointKey

// Semantic segmentation (image → grayscale label map; index = round(gray·(classCount−1)))
let segformer = try NFKMLXSegFormer.backend(weightsURL: nil)                   // "segformer-b0"
let deeplab   = try NFKMLXDeepLab.backend(weightsURL: nil)                     // "deeplabv3"
let bisenet   = try NFKMLXBiSeNet.backend(weightsURL: nil)                     // "bisenet"
let bisenetV2 = try NFKMLXBiSeNetV2.backend(weightsURL: nil)                   // "bisenet-v2"; detail and semantic branches

// Detection & pose (new core value types)
let yolo = try NFKMLXYOLO.backend(weightsURL: nil, labels: nil)                // result.detections : [NFKDetection]; an 80-class network names the COCO classes
let yolo26 = try NFKMLXYOLOGenerations.backend(release: .v26Nano, weightsURL: nil, labels: nil)   // "yolo26n"; every v9/v10/11/12/26 size is a release
let rtdetr = try NFKMLXRTDetr.backend(weightsURL: nil, labels: nil)            // "rtdetr" (r50vd), no NMS; .r18vd / .r34vd / .r101vd and the .v2 releases
let rfdetr = try NFKMLXRFDetr.backend(weightsURL: nil, labels: cocoLabels)     // "rf-detr" (base), no NMS; .nano / .small / .medium / .large
let segmenter = try NFKMLXRFDetrSegmentation.backend(variant: .nano, weightsURL: nil, labels: cocoLabels)  // "rf-detr-seg"; result.detections and their combined mask under NFKOutputMask
let pose = try NFKMLXPose.backend(weightsURL: nil, jointNames: cocoJoints)     // result.pose : [NFKKeypoint]
let vitPose = try NFKMLXVitPose.backend(variant: .base, weightsURL: nil, jointNames: cocoJoints)  // "vitpose-base"; .baseSimple is the simple decoder; DARK-refined [NFKKeypoint]
let faces = try NFKMLXRetinaFace.backend(weightsURL: nil)                      // "retinaface-mobile025"; result.detections, and NFKMLXRetinaFace.detector(weightsURL:) adds five landmarks per face

// Documents and unified vision (every model loads a release directory)
let florence = try NFKMLXFlorence2.backend(directoryURL: florenceDir)          // "florence-2-large"; a task token (<OD>, <CAPTION>, <OCR>, …) under NFKInputPrompt → NFKOutputText or result.detections
let trocr    = try NFKMLXTrOCR.backend(directoryURL: trocrDir)                 // "trocr-base-handwritten"; a line of handwriting → NFKOutputText
let tables   = try NFKMLXTableTransformer.backend(directoryURL: tatrDir)       // "table-transformer-structure-recognition"; a table crop → labeled row, column, and header boxes
let sa2va    = try NFKMLXSa2VA.backend(directoryURL: sa2vaDir)                 // "sa2va-4b"; image + referring prompt → NFKOutputText and a mask under NFKOutputMask

// Embeddings, video, promptable segmentation
let clip    = try NFKMLXCLIP.backend(weightsURL: nil)                          // result.embedding : [NSNumber] for NFKInputImage or NFKInputPrompt; backend(variant:directoryURL:) reads a release's checkpoint and tokenizer; .vitB16 / .vitL14 / .vitL14At336 too
let siglip2 = try NFKMLXSigLIP2.backend(weightsURL: nil)                       // SigLIP 2: result.embedding (NFKMLXSigLIP2.textEmbedding for text); every release under NFKMLXSigLIP2Variant
let taesd   = try NFKMLXTAESD.backend(weightsURL: nil)                         // tiny AE: image → latent → image (NFKMLXTAESD.encode/decode for previews)
let videoSR = try NFKMLXVideoSR.backend(weightsURL: nil)                       // "video-super-resolution"
let rifeV4  = try NFKMLXRIFEv4.backend(weightsURL: nil)                        // "rife-v4"; frame0 + frame1 → the frame at .timestepKey (0...1, default 0.5)
let rifeV4Clip = try NFKMLXRIFEv4.clipBackend(weightsURL: nil)                // "rife-v4-clip"; a clip → n frames become 2n − 1, at twice the source rate
let cosmos  = try NFKMLXCosmosTokenizer.backend(variant: .discreteImage8x8, weightsURL: nil)  // image/clip → latent or tokens → reconstruction; "cosmos-tokenizer-di8x8" (one name per variant)
let sam     = try NFKMLXSAM.backend(weightsURL: nil)                           // plate + point under NFKSAMPointKey; .vitB / .vitL / .vitH
let sam3    = NFKMLXSAM3.makeImageModel()                                      // SAM 3: detect(image:tokens:valid:) → boxes, masks, and scores for every instance a text prompt names
let vjepa2  = try NFKMLXVJEPA2.backend(directoryURL: vjepa2Dir)                // "vjepa2-vitl-fpc64-256"; a clip or image → NFKOutputEmbedding, plus NFKOutputClassifications from a classifier release

// Time-series forecasting (forecaster objects: a numeric series has no core input key)
let timesFM = try NFKMLXTimesFM.timesFM(directoryURL: timesFMDir)              // TimesFM 2.5; forecast(context:horizon:) → pointForecast and quantileForecasts
let chronos = try NFKMLXChronos.chronos(weightsURL: nil)                       // Chronos-Bolt; forecast(context:horizon:) → nine quantile rows

// Language models outside the backend factories (Swift)
let qwen4Exp = try NFKMLXQwen4Exp.backend(directoryURL: qwen4ExpDir)           // "qwen4-exp", Qwen3.8-Flash-Next: an NFKMLXDecoderBackend, routed experts held as NFKMLXResidency plans them
let hybrid   = try NFKMLXHybridLanguage.backend(directoryURL: qwen35Dir)        // "qwen3.5", the Qwen3.5 family: gated linear attention, full attention every fourth layer
let gemma4mm = NFKMLXGemma4ConditionalGeneration(decoder: gemmaDecoder, visionTower: visionTower,
                                                 visionEmbedder: visionEmbedder, imageTokenId: 258_880,
                                                 audioTokenId: 258_881, padTokenId: 0)  // generate(promptTokens:image:waveform:) splices soft tokens at the placeholders

// The Gemma 3 family beside the decoder (release directories, Swift and Objective-C)
let shield  = try NFKMLXShieldGemma2Backend.backend(directoryURL: shieldDir)   // "shieldgemma-2-4b"; an image → NFKOutputClassifications, one verdict per policy
let t5gemma = try NFKMLXT5Gemma2.backend(directoryURL: t5gemmaDir)              // "t5gemma-2-270m-270m"; a prompt and images → NFKOutputText through the encoder-decoder

// Text → image, text → video, and audio-video DiTs (release directories, Swift and Objective-C)
let zImage   = try NFKMLXZImageGenerator.generator(directoryURL: zImageDir, residency: .automatic)    // "z-image"; image(forPrompt:width:height:seed:)
let sd3      = try NFKMLXSD3Generator.generator(directoryURL: sd3Dir, residency: .automatic)          // "sd3"; SD3 Medium, SD3.5 Medium and Large
let ltxVideo = try NFKMLXLTXVideoGenerator.generator(directoryURL: ltxDir, residency: .automatic)    // "ltx-video-0.9.0"; video(forPrompt:frames:width:height:seed:)
let wan      = try NFKMLXWanVideoGenerator.generator(directoryURL: wanDir, residency: .automatic)    // "wan"; Wan 2.1 T2V and Wan 2.2 TI2V-5B
let sana     = try NFKMLXSANAPipeline.pipeline(directoryURL: sanaDir)          // SANA: the linear-attention DiT chained with NFKMLXDCAutoencoderNet(.sana)
let ltx2     = try NFKMLXLTX2Generator.generator(directoryURL: ltx2Dir, residency: .automatic)   // "ltx-2.3" / "ltx-2.3-distilled-1.1" / "ltx-2.5" / "ltx-2.5-full"; clip(forPrompt:frames:width:height:seed:) → frames and soundtrack
let animate  = NFKMLXWanAnimate.makeNet(.base)                                 // Wan 2.2 Animate 14B: loadWeights(into:fromDirectory:), extractReference(…) fills an NFKMLXWanAnimateKVCache, generate(…) reads it
let animator = try NFKMLXWanAnimateGenerator.generator(directoryURL: animateDir, residency: .automatic)  // "wan2.2-animate-14b"; video(referenceImage:drivingFrames:drivingFramesPerSecond:prompt:)

// ControlNet and image prompts
let sdControl   = try NFKMLXModelRegistry.backend(named: "diffusion-controlnet", weightsURL: nil)  // the SD ControlNet wiring, a control map under NFKInputControl; NFKMLXReferenceModels.registerControlNet() first
let sd3Control  = NFKMLXSD3ControlNetPipeline(transformer: sd3DiT, controlnet: sd3ControlNet, vae: sd3VAE)      // .instantXMedium / .stabilitySD35Large ControlNets steer the SD3 MMDiT
let fluxControl = NFKMLXFluxControlNetPipeline(transformer: fluxDiT, controlnet: fluxControlNet, vae: fluxVAE)  // .unionPro (with controlnetMode:) / .single steer FLUX.1 [dev]
let ipAdapter   = try NFKMLXTextToImage.imageAdapterBackend(configuration: .stableDiffusion15, directoryURL: sd15Dir,
                                                            adapterURL: adapterURL)  // a CLIP image embedding under NFKMLXInputImageEmbedding steers SD 1.5
let lcmLoRA     = try NFKMLXTextToImage.backend(configuration: .stableDiffusion15.withSampler(.lcm), directoryURL: sd15Dir,
                                                adapterURL: lcmLoRAURL)   // a released LoRA merged into the UNet (NFKMLXSDLoRA); .sdxlLightning on SDXL base for ByteDance's four-step adapter

// Audio
// Translation (text → text; every translator loads a release directory)
let opusMT     = try NFKMLXMarian.backend(sourceLanguage: "en", targetLanguage: "de", cacheDirectoryURL: nil) // "opus-mt"; downloads Helsinki-NLP/opus-mt-en-de
let m2m100     = try NFKMLXM2M100.backend(variant: .m418M, directoryURL: m2mDir)   // "m2m100"; .m1_2B, .small100 → "small100"
let nllb       = try NFKMLXNLLB.backend(variant: .distilled600M, directoryURL: nllbDir) // "nllb-200"; 202 languages; .m1_3B, .distilled1_3B, .m3_3B
let madlad     = try NFKMLXMADLAD.backend(directoryURL: madladDir, half: true)     // "madlad400-3b-mt"; 400+ languages, bfloat16
let tgemma     = try NFKMLXTranslateGemma.backend(directoryURL: tgDir, precision: .checkpoint) // "translategemma"; Gemma 3 + the translation template
let seedX      = try NFKMLXSeedX.backend(directoryURL: seedXDir, precision: .checkpoint) // "seed-x"; Mistral 7B, 28 languages
let hymt       = try NFKMLXHYMT.backend(release: .hyMT2, directoryURL: hymtDir, precision: .checkpoint) // "hy-mt2"; Hunyuan 1.8B / 7B, 38 languages
let transcriber = try NFKMLXWhisper.backend(weightsURL: nil)                   // audio → NFKOutputText; .tiny … .largeV3Turbo
let wav2vec2    = try NFKMLXWav2Vec2.backend(directoryURL: wav2vec2Dir)        // "wav2vec2"; Wav2Vec2 and HuBERT: NFKOutputText with a CTC head, else NFKOutputEmbedding
let w2vBert     = try NFKMLXWav2Vec2Bert.backend(directoryURL: w2vBertDir)     // "w2v-bert-2.0"; a Conformer over stacked filterbanks
let voice       = try NFKMLXVoice.voice(acousticURL: acousticURL, vocoderURL: vocoderURL, vocabularyURL: vocabURL)  // FastSpeech2 + paired HiFi-GAN; makeSpeechBackend(phonemize:) → "fastspeech2-voice"
let stems       = try NFKMLXDemucs.backend(weightsURL: nil)                    // audio → "drums"/"bass"/"other"/"vocals"
let speakers    = try NFKMLXConvTasNet.backend(weightsURL: nil)               // audio → "speaker-1"/"speaker-2"
let clean       = try NFKMLXDenoiser.backend(weightsURL: nil)                  // audio → NFKOutputAudio
let enhanced    = try NFKMLXMPSENetFactory.backend(weightsURL: nil)            // MP-SENet: magnitude+phase transformer → NFKOutputAudio
let realtime    = try NFKMLXGTCRNFactory.backend(weightsURL: nil)             // GTCRN: ~48K-param real-time enhancer → NFKOutputAudio
let dereverbed  = try NFKMLXSGMSE.backend(weightsURL: nil)                     // SGMSE+: score-based generative dereverb (reverse-SDE sampler) → NFKOutputAudio
let regenerated = try NFKMLXStoRM.backend(weightsURL: nil)                     // StoRM: few-step stochastic regeneration (predictor + conditioned score) → NFKOutputAudio
let fullband    = try NFKMLXMossFormer2Factory.backend(weightsURL: nil)       // MossFormer2 SE: full-band 48 kHz enhancement (Kaldi-fbank mask) → NFKOutputAudio
let bandwidth   = try NFKMLXMossFormer2SRFactory.backend(directoryURL: nil)   // MossFormer2 SR: mel→mel backbone + Snake HiFi-GAN + bandwidth substitution → 48 kHz NFKOutputAudio
let deepfilter  = try NFKMLXDeepFilterNetFactory.backend(weightsURL: nil)     // DeepFilterNet3: ~2.3M-param real-time 48 kHz denoiser (ERB mask + deep filter) → NFKOutputAudio
let voicerestore = try NFKMLXVoiceRestoreFactory.backend(weightsURL: transformerURL, vocoderURL: bigvganURL, steps: 32, cfgStrength: 0.5)  // VoiceRestore: ~301M flow-matching universal restorer (E2-TTS transformer + BigVGAN) → NFKOutputAudio
let resemble    = try NFKMLXResembleEnhanceFactory.backend(directoryURL: enhancerStage2Dir)  // Resemble Enhance: 5-network general restorer (STFT-mask denoiser + IRMAE/CFM + UnivNet LVC vocoder) → NFKOutputAudio
let metricgan   = try NFKMLXMetricGANPlus.backend(weightsURL: nil)             // MetricGAN+: 2-layer BLSTM magnitude mask over log1p(|X|) → NFKOutputAudio
let cmgan       = try NFKMLXCMGAN.backend(weightsURL: nil)                     // CMGAN: conformer metric GAN (mask + complex residual) → NFKOutputAudio
let frcrn       = try NFKMLXFRCRN.backend(weightsURL: nil)                     // FRCRN: two complex UNets with frequency-recurrent FSMNs → NFKOutputAudio
let nuwave      = try NFKMLXNUWave2.backend(weightsURL: nil)                   // NU-Wave 2: diffusion bandwidth extension (8-step DDIM) → 48 kHz NFKOutputAudio
let apollo      = try NFKMLXApollo.backend(weightsURL: nil)                    // Apollo: music codec-artifact restoration (80-band Roformer) → 44.1 kHz NFKOutputAudio
let vad         = try NFKMLXVAD.backend(weightsURL: nil)                       // result.segments : [NFKAudioSegment]
let sileroVAD   = try NFKMLXSileroVAD.backend(weightsURL: nil)                  // Silero v6: result.segments : [NFKAudioSegment]
let dac         = try NFKMLXDAC.backend(weightsURL: nil)                        // neural codec: audio → codes → audio (NFKMLXDAC.encode for the tokens)
let snac        = try NFKMLXSNAC.backend(weightsURL: nil)                       // multi-scale codec (NFKMLXSNAC.encode → per-codebook streams at different rates); .music32kHz / .music44kHz
let bigvgan     = try NFKMLXBigVGANFactory.backend(weightsURL: nil)             // BigVGAN v2 vocoder: audio → mel → waveform copy-synthesis (net(mel) is the generator)
let mimi        = try NFKMLXMimi.backend(weightsURL: nil)                       // Mimi: transformer-in-codec (NFKMLXMimi.encode → per-codebook streams, semantic + acoustic); audio → codes → audio
let tagger      = try NFKMLXAudioTagger.backend(weightsURL: nil, labels: nil)  // result.classifications : [NFKClassification]
let basicPitch  = try NFKMLXBasicPitch.backend(weightsURL: nil)                 // music transcription: result.midi : NFKMIDISequence (notes, bends, standardMIDIFileData())
let hft         = try NFKMLXHFTTransformer.backend(weightsURL: nil)             // piano transcription: onset/offset/multi-pitch/velocity → result.midi
let muscriptor  = try NFKMLXMuScriptor.backend(variant: .medium, weightsURL: nil)  // multi-instrument transcription: result.midi, one program per instrument
let allinone    = try NFKMLXAllInOne.backend(weightsURL: nil)                   // music structure: result.segments (sections), result.beats, NFKOutputTempo. Four stems in, or a mixture with demucsWeightsURL:

// Music generation (MiniMax Music 3): a description under NFKInputPrompt and lyrics under
// NFKInputLyrics become a stereo 44.1 kHz NFKAudioAsset. The factory takes the downloaded release
// DIRECTORY (the MiniMaxAI/MiniMax-Music3 tree, ~27 GB) — there is no random-weights form, and
// isReady reports whether the weights are present. The weights carry the MiniMax-Music3 Community
// License (UI attribution in commercial products); see Docs/companions.md.
let music = try NFKMLXMusic3.backend(directoryURL: releaseDirectory)           // "minimax-music3"
// NFKParameterDurationSeconds bounds the clip (the model may stop earlier, cap six minutes);
// NFKParameterSeed makes a take repeatable; NFKParameterSteps and NFKParameterGuidanceScale drive
// the flow-matching stage.
// A one-time quantize (4-bit language model, 8-bit DiT — the measured split) shrinks the release
// to ~9 GiB; the same factory takes the result, and a stack that small stays loaded between runs:
try NFKMLXMusic3.quantizeRelease(at: releaseDirectory, to: quantizedDirectory)
let residentMusic = try NFKMLXMusic3.backend(directoryURL: quantizedDirectory)
// The plain factory decides at each run whether the stages stay loaded (.automatic). .staged loads
// each stage for its turn and releases it; .resident holds them and fails a run they do not fit.
// Either choice writes the same audio.
let stagedMusic = try NFKMLXMusic3.backend(directoryURL: quantizedDirectory, residency: .staged)

// Sound and music generation (Stable Audio Open 1.0): a description under NFKInputPrompt becomes a
// stereo 44.1 kHz NFKAudioAsset of up to 47.55 seconds. The factory takes the downloaded release
// directory (stabilityai/stable-audio-open-1.0, ~5.3 GB, gated, Stability AI Community License).
let stableAudio = try NFKMLXStableAudioGenerator.backend(directoryURL: releaseDirectory)  // "stable-audio-open-1.0"
// NFKParameterDurationSeconds sets the clip's length and NFKMLXStableAudioParameterKey.startSeconds
// where it starts within the model's 47.55 s window; NFKInputNegativePrompt steers away and NFKInputAudio
// starts from a 44.1 kHz WAV. The generator writes a clip directly:
let audioGenerator = try NFKMLXStableAudioGenerator.generator(directoryURL: releaseDirectory)
try audioGenerator.writeAudio(forPrompt: "Rain on a tin roof, distant thunder", negativePrompt: nil,
                              startSeconds: 0, endSeconds: 10, seed: 7, to: clipURL)
```

Video models expose a clip-level Swift API, while the module/matting backend does one frame at a time.
The two work differently: `NFKMLXRVMNet.forward(_:state:)` threads a recurrent state forward through
the frames, so a caller passes each frame in turn and carries the state along.
`NFKMLXVideoSRNet.upscaleSequence(_:)` takes the whole clip at once instead, because BasicVSR
propagates in both directions — a frame's result draws on the frames after it, which no
frame-at-a-time call can supply.

## Customizing a model on a consumer's own data

`NFKMLXTrainer` fine-tunes a shipped MLX model in the app. The result of training is an ordinary
safetensors checkpoint, so the model's existing factory loads it with no separate route:

```swift
// 1. Build the network itself rather than a backend. nil weights trains from scratch; the released
//    checkpoint fine-tunes from it.
let net = try NFKMLXZeroDCE.network(weightsURL: releasedWeights)

// 2. Train. Zero-DCE is zero-reference — no brightened target, only the consumer's own dark photos.
//    `wellExposedLevel` is the preferred brightness, which is what personalizing this model means.
var objective = NFKMLXZeroDCEObjective()
objective.wellExposedLevel = 0.65

let history = try NFKMLXZeroDCE.fineTune(net, photos: { step in myPhotos[step % myPhotos.count] },
                                         objective: objective, steps: 400,
                                         checkpoint: NFKMLXTrainingCheckpoint(url: tuned, everySteps: 50)) { step in
    progress(Double(step.index) / Double(step.count))
    return !cancelled                        // return false to end the run early
}

// 3. Save, then load through the same factory a converted checkpoint uses.
try NFKMLXWeights.save(net, to: tuned)
let backend = try NFKMLXZeroDCE.backend(weightsURL: tuned)
```

### Retargeting a segmentation model to your own classes

A consumer rarely wants ADE20K's 150 classes and usually wants their own few,
which is a decode-head problem — freezing the encoder is what makes the run fit on a device:

```swift
// A different class count leaves the classifier freshly initialized and loads everything else. This
// is not optional: MLX adopts a checkpoint's shapes rather than validating them, so keeping the old
// classifier would silently restore the old class set.
let net = try NFKMLXSegFormer.network(weightsURL: releasedWeights, classCount: 3)

let sampler = NFKMLXBatchSampler(count: myFrames.count, seed: 7)
try NFKMLXSegFormer.fineTune(net, examples: { step in
    let index = sampler.indices(forStep: step)[0]
    return (image: try! NFKMLXTrainingData.tensor(myFrames[index]),
            labels: try! NFKMLXTrainingData.labels(myMasks[index], classCount: 3))
}, trainable: .decodeHead, steps: 300)

try NFKMLXWeights.save(net, to: tuned)
```

`NFKMLXTrainingData` converts an app's `CGImage`s into what the trainer takes: `tensor` for an image,
`matte` for an alpha target, and `labels` for a class-index map — which inverts the encoding the
segmentation backends emit, so a mask painted in the app and a mask the model outputs are the same
thing. `NFKMLXBatchSampler` draws reshuffled passes from a seed, because cycling a handful of examples
in a fixed order lets the optimizer chase the sequence rather than the data.

The optimizer and schedule default to NVlabs' configuration: the head at 6e-4, the `poly` decay, and a
1,500-step linear warm-up, which a 300-step run never leaves. Pass `learningRateSchedule: .constant` to
hold the rate instead.

### Retargeting DeepLabV3 or BiSeNet to your own classes

DeepLabV3 and BiSeNet V1 retarget the same way, each with its reference's own recipe: torchvision's
cross-entropy over the main and auxiliary heads for DeepLab, and CoinCheung's OHEM cross-entropy over
three heads for BiSeNet. Both train on batches of at least two images, because their pooled branches
normalize one value per image:

```swift
let net = try NFKMLXDeepLab.network(weightsURL: releasedWeights,
                                    configuration: NFKMLXDeepLabConfiguration(classCount: 3))

let sampler = NFKMLXBatchSampler(count: myFrames.count, batchSize: 4, seed: 7)
try NFKMLXDeepLab.fineTune(net, examples: { step in
    let indices = sampler.indices(forStep: step)
    return (images: try! NFKMLXTrainingData.batch(indices.map { myFrames[$0] }),
            labels: stacked(indices.map { try! NFKMLXTrainingData.labels(myMasks[$0], classCount: 3) }))
}, steps: 300)                                           // .head: the backbone stays frozen

try NFKMLXWeights.save(net, to: tuned)
let segmenter = try NFKMLXDeepLab.backend(weightsURL: tuned)      // Objective-C: backendWithWeightsURL:error:
```

`NFKMLXBiSeNet.network(weightsURL:configuration:)` and `NFKMLXBiSeNet.fineTune` take the same shapes;
the default `.allButBackbone` freezes the ResNet-18 the reference starts from ImageNet. A label of 255
leaves a pixel unscored in both. The loaded backend's label map encodes the retargeted classes, so
`round(gray · 2)` recovers each of the three.

BiSeNetV2 trains its own way. Its number of classes is an argument, its default trains every weight as its author does, and
one call reads a picture as the reference's loader reads it:

```swift
let street = try NFKMLXBiSeNetV2.network(weightsURL: releasedV2, classCount: 3)
try NFKMLXBiSeNetV2.fineTune(street, examples: { step in
    let crops = try sampler.indices(forStep: step).map { index in
        try NFKMLXBiSeNetV2.trainingExample(image: myFrames[index],
                                            labels: try NFKMLXTrainingData.labels(myMasks[index], classCount: 3),
                                            seed: UInt64(step * 100 + index), width: 512, height: 256)
    }
    return (stacked(crops.map(\.image)), stacked(crops.map(\.labels)))
}, trainable: .heads, steps: 2000)
try NFKMLXWeights.save(street, to: tunedV2)
```

From Objective-C, one call reads the pictures and their label maps, trains, and writes the file:

<!-- objc-check: given NSURL *bisenetV2Weights; NSURL *tunedV2; NSArray *frames; NSArray *labelMaps; -->
```objc
NFKMLXBiSeNetV2FineTuneOptions *options = [[NFKMLXBiSeNetV2FineTuneOptions alloc] init];
options.classCount = 3;
options.trainable = NFKMLXBiSeNetV2TrainableHeads;
options.steps = 2000;
options.batchSize = 4;
options.cropWidth = 512;
options.cropHeight = 256;
NSArray<NSNumber *> *losses = [NFKMLXBiSeNetV2 fineTuneWithWeightsURL:bisenetV2Weights
                                                               images:frames
                                                            labelMaps:labelMaps
                                                              options:options
                                                            outputURL:tunedV2
                                                                error:&error];
id<NFKInferenceBackend> street = [NFKMLXBiSeNetV2 backendWithWeightsURL:tunedV2 error:&error];
```

### Retargeting a promptable segmenter to your own subject

SAM 2 already segments what a click points at; what a consumer usually wants changed is what it reads
as the subject in THEIR images. That is the prompt encoder and mask decoder, with the Hiera trunk and
the whole memory path frozen — about 5M parameters of the tiny release's 39M.

```swift
let net = try NFKMLXSAM2.network(weightsURL: releasedWeights, variant: .tiny, release: .sam21)

try NFKMLXSAM2.fineTune(net, examples: { step in
    let index = sampler.indices(forStep: step)[0]
    // The click is in pixels of the model's own 1024-square input.
    return (image: myFrames[index], points: [(myClicks[index].x, myClicks[index].y, 1)],
            target: myMasks[index])
}, trainable: .maskDecoder, steps: 300)

try NFKMLXWeights.save(net, to: tuned)
let backend = try NFKMLXSAM2.backend(variant: .tiny, release: .sam21, weightsURL: tuned)
```

The objective is the reference's own, and its shape matters: an annotated frame with nothing in it
still trains, because the mask terms are multiplied by whether the target holds an object and the
object-score term is not. A consumer's negative examples are worth collecting.

### Retargeting a text-prompted detector to your own instances

SAM 3 names what a consumer asks for in words. What changes between datasets is what counts as an
instance, which is a detector problem: the ViT and the text tower stay frozen, and because they are
separate modules their output is computed once per image and reused at every step.

```swift
let detector = try NFKMLXSAM3.network(weightsURL: releasedWeights,
                                      configuration: try NFKMLXSAM3.detectorConfiguration(fromHuggingFace: configURL))

// The frozen half runs once per image, not once per step.
let encoded = myImages.map { NFKMLXSAM3.encode(image: $0.plate, tokens: $0.ids, valid: $0.mask,
                                               using: frozenModel) }

try NFKMLXSAM3.fineTune(detector, examples: { step in
    let index = sampler.indices(forStep: step)[0]
    let cached = encoded[index]
    // Boxes are (cx, cy, w, h) in 0...1. An empty set is an image the prompt names nothing in,
    // which trains the presence head.
    return (cached.levels, cached.positions, cached.prompt, myImages[index].mask, myBoxes[index])
}, trainable: .detector, steps: 300)

try NFKMLXWeights.save(detector, to: tuned)
```

### Adapting retrieval to your own corpus

Qwen3-VL-Embedding and Qwen3-VL-Reranker are general retrievers, and a consumer's corpus has its own
vocabulary and its own notion of relevance. What changes is small: a linear adapter over the
embeddings, or the pair scorer. The 2B backbone stays frozen and produces its embeddings once, so
nothing about it enters the training graph.

```swift
let embedder = try NFKMLXQwen3VLEmbedder.embedder(directoryURL: releaseDirectory)

// The frozen half runs once per example, not once per step.
let queries = MLXArray(myPairs.flatMap { embedder.embedding(forText: $0.query).map(\.floatValue) })
    .reshaped([myPairs.count, embedder.embeddingDimensions])
let documents = MLXArray(myPairs.flatMap { embedder.embedding(forText: $0.document).map(\.floatValue) })
    .reshaped([myPairs.count, embedder.embeddingDimensions])

// The adapter starts as the identity, so training moves away from the released space rather than
// from a random one. Every other document in the batch is a negative.
let adapter = try embedder.makeAdapter()
try embedder.fineTune(adapter: adapter, queries: queries, documents: [documents], steps: 200)

try NFKMLXWeights.save(adapter, to: tuned)
try embedder.loadAdapter(from: tuned)        // every later embedding is the adapted one
```

The reranker retargets the same way, over the last-position hidden states of labeled pairs and a
binary objective:

```swift
let head = try reranker.makeHead()           // starts at the release's own scoring direction
try reranker.fineTune(head: head, hidden: myPairStates, labels: myLabels, steps: 200)
try NFKMLXWeights.save(head, to: tunedHead)
try reranker.loadHead(from: tunedHead)
```

Both objectives are the ones sentence-transformers trains these releases with:
`MultipleNegativesRankingLoss` at its defaults for the embedder, `BinaryCrossEntropyLoss` over the
raw pair logit for the reranker. A full fine-tune of the backbone is an offline run: it needs the
optimizer state of 2 billion parameters and a batch of negatives large enough for the contrastive
objective to mean anything.

The text embedders carry the same adapter. `NFKMLXQwen3Embedding` and `NFKMLXEmbeddingGemma` return an
`NFKMLXTextEmbeddingBackend`, which encodes a corpus once, trains an adapter over the cached vectors, and
installs it so every later embedding is the adapted one:

```swift
let embedder = try NFKMLXEmbeddingGemma.backend(directoryURL: releaseDirectory) as! NFKMLXTextEmbeddingBackend

let queries = try embedder.embeddings(for: myPairs.map(\.query))          // run once
let documents = try embedder.embeddings(for: myPairs.map(\.document))

let adapter = try embedder.makeAdapter()
try embedder.fineTune(adapter: adapter, queries: queries, documents: [documents], steps: 200)

try NFKMLXWeights.save(adapter, to: tuned)
try embedder.loadAdapter(from: tuned)        // Objective-C: loadAdapterFromURL:error:
```

### Teaching the text reranker your own relevance

`NFKMLXModernBERTReranker` trains on labeled pairs: a query, a document, and whether the document answers it. The
published script pairs each relevant document with five irrelevant ones that an embedder ranked high, and weights the
relevant pairs by that count. The recipe reads the count from the pairs.

```swift
let reranker = try NFKMLXModernBERTReranker.reranker(directoryURL: releaseDirectory)
let pairs = myJudgments.map {
    NFKMLXModernBERTTrainingPair(query: $0.query, document: $0.document, isRelevant: $0.isRelevant)
}
try reranker.fineTune(pairs: pairs, steps: 500)          // scores with the tuned weights from here on
try reranker.save(toDirectoryURL: tunedDirectory, releaseDirectoryURL: releaseDirectory)
let tuned = try NFKMLXModernBERTReranker.reranker(directoryURL: tunedDirectory)
```

From Objective-C:

<!-- objc-check: given NSURL *rerankerDirectory; NSURL *tunedRerankerDirectory; NSArray<NSString *> *queries; NSArray<NSString *> *judged; NSArray<NSNumber *> *relevance; -->
```objc
NFKMLXModernBERTReranker *ranker = [NFKMLXModernBERTReranker rerankerWithDirectoryURL:rerankerDirectory error:&error];
NFKMLXModernBERTFineTuneOptions *options = [[NFKMLXModernBERTFineTuneOptions alloc] init];
options.steps = 500;
NSArray<NSNumber *> *losses = [ranker fineTuneWithQueries:queries
                                                documents:judged
                                                   labels:relevance
                                                  options:options
                                                    error:&error];
[ranker saveToDirectoryURL:tunedRerankerDirectory releaseDirectoryURL:rerankerDirectory error:&error];
```

- `trainable: .head` trains the prediction head alone, which takes the least memory and suits a few hundred pairs.
- `recomputesBlocksInBackward` holds one encoder block's activations at a time, for long documents.
- `maximumTokens` cuts the longer side of a long pair, as the release's tokenizer cuts it.
- `NFKMLXTrainingEngine` runs the same recipe as `gte-reranker-modernbert-base/full`, with progress, checkpoints, and resuming. An
  item holds a query under `NFKInputPrompt`, its documents under `NFKInputDocuments`, and one label for each document under
  `NFKMLXRerankKey.scores` in `NFKOutputStructured`. The output takes the place of `model.safetensors` in a copy of the release
  directory. There a pair is cut to 512 tokens unless the setting says otherwise: 8 such pairs peak at 10.42 GB, and 8 pairs of
  2,048 tokens take more than 27 GB. Recomputing blocks holds 2 pairs of 2,048 tokens in 4.89 GB, against 17.78 GB.

### LoRA, for models with no small head to train

A transformer stack has nowhere cheap to fine-tune: adapting CLIP or Whisper to a domain means reaching
into the attention blocks, and doing that fully needs optimizer state proportional to the whole model.
LoRA adds a trainable rank-r detour to each targeted `Linear` and freezes everything else:

```swift
// Target the attention projections rather than every Linear — far cheaper, and usually enough.
try NFKMLXLoRA.apply(to: net, rank: 8, alpha: 16) { path, _ in
    path.hasSuffix("q") || path.hasSuffix("v")
}

try NFKMLXTrainer.train(net, optimizer: AdamW(learningRate: 1e-4), steps: 500,
                        batch: { step in (inputs[step], targets[step]) },
                        loss: myLoss)

// Fold the detours back into the base weights, then save one ordinary checkpoint.
try NFKMLXLoRA.merge(into: net)
try NFKMLXWeights.save(net, to: tuned)
```

`apply` returns how many layers it adapted, so a predicate that matched nothing is visible rather than
silent. An adapted model starts out producing exactly what it produced before, because the adapter's
second factor begins at zero. After `merge` there are no adapter keys in the file and no adapter format
to carry around: the model's own factory loads it.

### A custom image classifier from a handful of photos

The cheapest useful customization here. CLIP's embedding already separates most visual concepts; what a
consumer lacks is the mapping to *their* categories. Both towers stay frozen, so the embeddings are
computed **once** and the training loop runs over cached vectors — seconds, not minutes:

```swift
let clip = try NFKMLXCLIP.network(weightsURL: releasedWeights)
let cached = try NFKMLXCLIP.embeddings(for: myPhotos, using: clip)      // run once

let probe = NFKMLXCLIPProbe(embedDimensions: 512, classCount: 3)
try NFKMLXCLIP.trainProbe(probe, embeddings: cached, labels: myLabels, steps: 300)

let classifier = NFKMLXCLIP.probeBackend(net: clip, probe: probe, labels: ["cat", "dog", "neither"])
let result = try classifier.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: photo]))
result.classifications      // [NFKClassification], most confident first, confidences summing to 1
```

A probe is a separate small model, so `NFKMLXWeights.save(probe, to:)` writes a companion file rather
than modified CLIP weights. Contrast a contrastive fine-tune of CLIP itself, which needs large batches
for negatives and is not a device workload.

SigLIP 2 trains the same probe, `NFKMLXEmbeddingProbe` (`NFKMLXCLIPProbe` is its CLIP name), over its
attention-pooled image embedding. The model encodes the photos, and a saved probe reloads through the
model, which is also how an Objective-C app installs one:

```swift
let siglip = try NFKMLXSigLIP2.model(variant: .basePatch16At224, weightsURL: releasedWeights)
let cached = try siglip.imageEmbeddings(for: myPhotos)                  // run once

let probe = NFKMLXEmbeddingProbe(embedDimensions: siglip.embeddingDimensions, classCount: 3)
try NFKMLXEmbeddingProbe.train(probe, embeddings: cached, labels: myLabels, steps: 300)
try NFKMLXWeights.save(probe, to: savedProbe)

let classifier = try siglip.probeBackend(probeURL: savedProbe, labels: ["cat", "dog", "neither"])
```

Gemma 4 trains the same probe over the mean of a picture's soft tokens, or a recording's on a release that
carries the audio tower. The backend encodes the examples and reloads a saved probe; Objective-C reaches it
through `imageProbeBackendWithProbeURL:labels:error:` and `audioProbeBackendWithProbeURL:labels:error:`:

```swift
let gemma = try NFKMLXGemmaLanguage.gemmaMultimodalBackend(directoryURL: gemma4Release)
let cached = try gemma.audioEmbeddings(for: myRecordings)              // 16 kHz waveforms, run once

let probe = NFKMLXEmbeddingProbe(embedDimensions: gemma.embeddingDimensions, classCount: 2)
try NFKMLXEmbeddingProbe.train(probe, embeddings: cached, labels: myLabels, steps: 300)
try NFKMLXWeights.save(probe, to: savedProbe)

let classifier = try gemma.audioProbeBackend(probeURL: savedProbe, labels: ["speech", "music"])
```

### Adapting speech recognition to your own domain

Whisper has no small head to retrain, so this is the recipe LoRA exists for. Only the decoder's query and
value projections are adapted; the encoder's audio features transfer across domains and stay frozen:

```swift
let net = try NFKMLXWhisper.network(weightsURL: releasedWeights)
try NFKMLXWhisper.fineTune(net, examples: { step in
    (mel: NFKMLXWhisper.spectrogram(for: myClips[step].samples, sampleRate: 16000),
     tokens: myClips[step].tokenIds)          // the full target sequence, decode prompt included
}, rank: 8, steps: 500)

try NFKMLXLoRA.merge(into: net)
try NFKMLXWeights.save(net, to: tuned)
```

`spectrogram` pads or trims to the 30-second window Whisper is trained on. That is not a detail: it was
the single biggest accuracy factor when this model was brought to reference parity.

### Teaching Granite Speech your own recordings

Granite Speech fine-tunes by the notebook its authors publish: the projector between the encoder and the
decoder trains, and so does the audio adapter the release ships on the decoder. The reader turns a clip and
its transcript into an example under the prompt the backend asks with.

```swift
let net = try NFKMLXGraniteSpeech.network(directoryURL: graniteRelease, precision: .checkpoint)
let reader = try NFKMLXGraniteSpeechExampleReader(net: net, directoryURL: graniteRelease)
let examples = try mySet.map { try reader.example(samples: $0.samples, sampleRate: 16_000, transcript: $0.text) }

try NFKMLXGraniteSpeech.fineTune(net, examples: { examples[$0 % examples.count] }, steps: 500,
                                 accumulationSteps: NFKMLXGraniteSpeech.referenceAccumulationSteps, precision: .bfloat16)
try NFKMLXGraniteSpeech.save(net, toDirectoryURL: tuned, release: graniteRelease)
let transcriber = try NFKMLXGraniteSpeech.backend(directoryURL: tuned)
```

From Objective-C, one call loads the release, trains, and writes the directory. A clip is an `NFKAudioAsset`
or WAV data:

<!-- objc-check: given NSArray *clips; NSArray<NSString *> *transcripts; NSURL *tunedDirectory; -->
```objc
NFKMLXGraniteSpeechFineTuneOptions *options = [[NFKMLXGraniteSpeechFineTuneOptions alloc] init];
options.steps = 500;
options.accumulationSteps = NFKMLXGraniteSpeech.referenceAccumulationSteps;
options.trainsInHalfPrecision = YES;
NSArray<NSNumber *> *losses = [NFKMLXGraniteSpeechFineTuning fineTuneWithDirectoryURL:releaseDirectory
                                                                               audio:clips
                                                                         transcripts:transcripts
                                                                             options:options
                                                                  outputDirectoryURL:tunedDirectory
                                                                               error:&error];
id<NFKInferenceBackend> tuned = [NFKMLXGraniteSpeech graniteSpeechBackendWithDirectoryURL:tunedDirectory error:&error];
```

- The transcript is scored through its end; the prompt and the clip are not.
- Write transcripts the way the model is to write them. The authors' notebook lowercases its set's.
- An `instruction` other than the backend's default has to be asked again at inference, under `NFKInputPrompt`.
- `trainable: .projector` (`trainsProjectorAlone` in Objective-C) leaves the audio adapter as released.
- The result is a whole release directory, the size of the original.

### Teaching Canary your own recordings

Canary trains LoRA adapters on the self-attention and cross-attention of its decoder, with NeMo's loss and the
release's masking and dropout. The text of an example is the clip's transcript, or its translation where the
example names another target language.

```swift
let net = try NFKMLXCanary.network(directoryURL: canaryRelease)
let reader = try NFKMLXCanaryExampleReader(net: net, directoryURL: canaryRelease)
let examples = try mySet.map {
    try reader.example(samples: $0.samples, sampleRate: 16_000, text: $0.german, source: "en", target: "de")
}

try NFKMLXCanary.fineTune(net, examples: { examples[$0 % examples.count] }, steps: 500, accumulationSteps: 4,
                          precision: .bfloat16)
try NFKMLXCanary.saveAdapters(of: net, toDirectoryURL: tuned, baseModel: "nvidia/canary-1b-v2")
let adapter = tuned.appendingPathComponent("adapter_model.safetensors")
let translator = try NFKMLXCanary.backend(directoryURL: canaryRelease, adapters: [(url: adapter, strength: 1)])
```

From Objective-C, one call loads the release, trains, and writes the adapter, which the registry loads beside
the release. A clip is an `NFKAudioAsset` or WAV data:

<!-- objc-check: given NSArray *clips; NSArray<NSString *> *translations; NSURL *tunedDirectory; -->
```objc
NFKMLXCanaryFineTuneOptions *options = [[NFKMLXCanaryFineTuneOptions alloc] init];
options.steps = 500;
options.accumulationSteps = 4;
options.sourceLanguage = @"en";
options.targetLanguage = @"de";
options.trainsInHalfPrecision = YES;
NSArray<NSNumber *> *losses = [NFKMLXCanaryFineTuning fineTuneWithDirectoryURL:releaseDirectory
                                                                        audio:clips
                                                                        texts:translations
                                                                      options:options
                                                           outputDirectoryURL:tunedDirectory
                                                                        error:&error];
NSString *adapter = [tunedDirectory URLByAppendingPathComponent:@"adapter_model.safetensors"].path;
id<NFKInferenceBackend> tuned = [NFKMLXModelRegistry backendNamed:NFKMLXCanary.modelName
                                                      weightsURL:releaseDirectory
                                                         options:@{ NFKModelLoadOptionAdapters:
                                                                        @[ @{ NFKModelAdapterPath: adapter } ] }
                                                           error:&error];
```

- A clip lasts under 40 seconds, the length the backend reads whole. Cut a longer one with its text.
- The languages are Canary's 25, with English on one side of a translation. Inference names the same pair
  under `NFKParameterSourceLanguage` and `NFKParameterTargetLanguage`.
- NVIDIA trains every weight and publishes no adapter recipe, so the rank and the rate are starting points.
- `trainable: .lora()` (`adaptsEncoder = YES` in Objective-C) adapts the encoder's attention too, for
  recordings that sound unlike the release's training data. A step then holds the encoder's activations.
- The loss scores the prompt beside the text, as the release's does.
  `objective: NFKMLXCanaryObjective(scoresPrompt: false)` scores the text alone.

### Teaching Parakeet your own recordings

Parakeet learns new words, names, and spellings from clips and their transcripts, with NeMo's transducer loss at the
settings of the release's own configuration. By default the encoder stays as released and the prediction network and
the joint train.

```swift
let net = try NFKMLXParakeet.network(releaseURL: parakeetRelease)
let reader = try NFKMLXParakeetExampleReader(net: net, releaseURL: parakeetRelease)
let examples = try mySet.map { try reader.example(samples: $0.samples, sampleRate: 16_000, text: $0.transcript) }
let sampler = NFKMLXBatchSampler(count: examples.count, batchSize: 4, seed: 7)

try NFKMLXParakeet.fineTune(net, examples: { sampler.indices(forStep: $0).map { examples[$0] } }, steps: 500)
try NFKMLXParakeet.save(net, toDirectoryURL: tuned, release: parakeetRelease)
let recognizer = try NFKMLXParakeet.backend(directoryURL: tuned)
```

From Objective-C, one call loads the release, trains, and writes a directory the backend loads. A clip is an
`NFKAudioAsset` or WAV data:

<!-- objc-check: given NSURL *parakeetRelease; NSArray *clips; NSArray<NSString *> *transcripts; NSURL *tunedDirectory; -->
```objc
NFKMLXParakeetFineTuneOptions *options = [[NFKMLXParakeetFineTuneOptions alloc] init];
options.steps = 500;
NSArray<NSNumber *> *losses = [NFKMLXParakeetFineTuning fineTuneWithReleaseURL:parakeetRelease
                                                                         audio:clips
                                                                         texts:transcripts
                                                                       options:options
                                                            outputDirectoryURL:tunedDirectory
                                                                         error:&error];
id<NFKInferenceBackend> tuned = [NFKMLXParakeet backendWithDirectoryURL:tunedDirectory error:&error];
```

- A release is its `.nemo` archive or the unpacked directory. A clip lasts from 0.1 to 40 seconds.
- Write the transcripts the way the model is to write: cased, with punctuation.
- `trainable: .everything` (`trainsEncoder = YES` in Objective-C) trains the encoder too, for recordings that
  sound unlike the release's training data. A step then holds the encoder's activations and gradients.
- The rate starts at the release's own, 1e-4 for v2 and 1e-5 for v3, and falls to 1e-6 along a cosine.

### Teaching Voxtral your own recordings

Voxtral trains LoRA adapters on the attention of its decoder and its audio encoder. Mistral publishes no
training code for the model; the recipe follows a community one, Deep-unlearning/Finetune-Voxtral-ASR. The
reader turns a clip and its transcript into an example under the request the backend transcribes with.

```swift
let net = try NFKMLXVoxtral.network(directoryURL: voxtralRelease, precision: .checkpoint)
let reader = try NFKMLXVoxtralExampleReader(net: net, directoryURL: voxtralRelease)
let examples = try mySet.map { try reader.example(samples: $0.samples, sampleRate: 16_000, transcript: $0.text) }

try NFKMLXVoxtral.fineTune(net, examples: { examples[$0 % examples.count] }, steps: 500,
                           accumulationSteps: NFKMLXVoxtral.referenceAccumulationSteps, precision: .bfloat16)
try NFKMLXVoxtral.saveAdapters(of: net, toDirectoryURL: tuned, baseModel: "mistralai/Voxtral-Mini-3B-2507")
let adapter = tuned.appendingPathComponent("adapter_model.safetensors")
let transcriber = try NFKMLXVoxtral.backend(directoryURL: voxtralRelease, adapters: [(url: adapter, strength: 1)])
```

From Objective-C, one call loads the release, trains, and writes the adapter, which the registry loads beside
the release. A clip is an `NFKAudioAsset` or WAV data:

<!-- objc-check: given NSArray *clips; NSArray<NSString *> *transcripts; NSURL *tunedDirectory; -->
```objc
NFKMLXVoxtralFineTuneOptions *options = [[NFKMLXVoxtralFineTuneOptions alloc] init];
options.steps = 500;
options.accumulationSteps = NFKMLXVoxtral.referenceAccumulationSteps;
options.trainsInHalfPrecision = YES;
NSArray<NSNumber *> *losses = [NFKMLXVoxtralFineTuning fineTuneWithDirectoryURL:releaseDirectory
                                                                         audio:clips
                                                                   transcripts:transcripts
                                                                       options:options
                                                            outputDirectoryURL:tunedDirectory
                                                                         error:&error];
NSString *adapter = [tunedDirectory URLByAppendingPathComponent:@"adapter_model.safetensors"].path;
id<NFKInferenceBackend> tuned = [NFKMLXModelRegistry backendNamed:NFKMLXVoxtral.voxtralModelName
                                                      weightsURL:releaseDirectory
                                                         options:@{ NFKModelLoadOptionAdapters:
                                                                        @[ @{ NFKModelAdapterPath: adapter } ] }
                                                           error:&error];
```

- A clip runs up to 30 seconds, the window the backend reads. Cut a longer one with its transcript.
- The transcript is scored through its end; the prompt and the clip are not.
- A clip in another language names it (`language: "fr"`), and inference states the same code under `NFKInputPrompt`.
- `trainable: .decoderLoRA()` (`adaptsEncoder = NO` in Objective-C) freezes the encoder, which then runs once a
  step without its activations held.
- `NFKMLXLoRA.merge(into:)` and `save(_:toDirectoryURL:release:)` (`mergesAdapters` in Objective-C) write a whole
  release directory in place of the adapter.

### Fine-tuning a speech denoiser on your own recordings

GTCRN is 48.2K parameters, so every weight trains on a device. Pair each noisy recording with the same
speech recorded clean, at 16 kHz. The objective is the reference's own `HybridLoss`: compressed spectral
errors plus the scale-invariant SNR of the resynthesized waveform.

```swift
let net = try NFKMLXGTCRNFactory.network(weightsURL: releasedWeights)
try NFKMLXGTCRNFactory.fineTune(net, examples: { step in
    (noisy: myPairs[step].noisy, clean: myPairs[step].clean)
}, steps: 500)

try NFKMLXWeights.save(net, to: tuned)
let denoiser = try NFKMLXGTCRNFactory.backend(weightsURL: tuned)   // Objective-C: backendWithWeightsURL:error:
```

### Teaching SGMSE+ and StoRM your own room

SGMSE+ and StoRM train on takes recorded twice: once as your microphone hears them, and once clean. Clip *n* of each list holds the
same take, sample for sample, at 16 kHz:

```swift
let net = try NFKMLXSGMSE.network(weightsURL: releasedWeights)
try NFKMLXSGMSE.fineTune(net, examples: { step in
    let take = step % noisyTakes.count
    return [try NFKMLXSGMSE.trainingExample(noisy: noisyTakes[take], clean: cleanTakes[take], seed: UInt64(step))]
}, steps: 2000)

try NFKMLXWeights.save(net, to: tuned)
let enhancer = try NFKMLXSGMSE.backend(weightsURL: tuned)
```

From Objective-C, one call reads WAV files at any rate, trains, and writes the file:

<!-- objc-check: given NSURL *enhancerWeights; NSURL *tunedEnhancer; NSArray<NFKAudioAsset *> *roomTakes; NSArray<NFKAudioAsset *> *closeTakes; -->
```objc
NFKMLXSGMSEFineTuneOptions *options = [[NFKMLXSGMSEFineTuneOptions alloc] init];
options.steps = 2000;
NSArray<NSNumber *> *losses = [NFKMLXSGMSE fineTuneWithWeightsURL:enhancerWeights
                                                       noisyClips:roomTakes
                                                       cleanClips:closeTakes
                                                          options:options
                                                        outputURL:tunedEnhancer
                                                            error:&error];
id<NFKInferenceBackend> enhancer = [NFKMLXSGMSE backendWithWeightsURL:tunedEnhancer error:&error];
```

- `NFKMLXStoRM` has the same three calls. `trainsPredictor: false` holds its first network still and trains the second alone.
- The loss moves up and down from step to step, because each step draws how much noise it adds. Compare averages over many steps.
- An example is `frames` spectrogram frames long, a multiple of 64. The 256 it starts at are two seconds.

### Teaching DeepFilterNet3 your own speech and noise

DeepFilterNet3 trains on speech and noise recorded apart: each step mixes them at a level it draws, and the clean speech is the
answer. Give it the sounds it should keep as speech, and the ones it should remove as noise, all at 48 kHz:

```swift
let net = try NFKMLXDeepFilterNetFactory.network(weightsURL: releasedWeights)
try NFKMLXDeepFilterNetFactory.fineTune(net, examples: { step in
    try (0 ..< 8).map { clip in
        let seed = UInt64(step * 8 + clip)
        return try NFKMLXDeepFilterNetFactory.trainingExample(speech: mySpeech[Int(seed) % mySpeech.count], noises: myNoises,
                                                              seed: seed)
    }
}, learningRate: 1e-4, steps: 1000)

try NFKMLXWeights.save(net, to: tuned)
let denoiser = try NFKMLXDeepFilterNetFactory.backend(weightsURL: tuned)
```

From Objective-C, one call reads WAV files at any rate, trains, and writes the file:

<!-- objc-check: given NSURL *denoiserWeights; NSURL *tunedDenoiser; NSArray<NFKAudioAsset *> *voices; NSArray<NFKAudioAsset *> *roomNoises; -->
```objc
NFKMLXDeepFilterNetFineTuneOptions *options = [[NFKMLXDeepFilterNetFineTuneOptions alloc] init];
options.steps = 1000;
options.batchSize = 8;
NSArray<NSNumber *> *losses = [NFKMLXDeepFilterNet_Factory fineTuneWithWeightsURL:denoiserWeights
                                                                      speechClips:voices
                                                                       noiseClips:roomNoises
                                                                          options:options
                                                                        outputURL:tunedDenoiser
                                                                            error:&error];
id<NFKInferenceBackend> denoiser = [NFKMLXDeepFilterNet_Factory backendWithWeightsURL:tunedDenoiser error:&error];
```

- `fineTuneWithWeightsURL:noisyClips:cleanClips:options:outputURL:error:` trains on takes recorded in pairs, with no mixing.
- `mixture(speech:noise:reverberant:ratio:gain:)` takes the speech as a room recorded it, which teaches the network to remove
  the room as well.

### Training the Demucs denoiser on your own recordings

The released DNS denoiser trains every weight the way facebookresearch/denoiser trains it: an L1
distance between the estimate and the clean speech, Adam at 3e-4, and, as `.dns`, the reverb and shift
the released models were augmented with. Each step takes a batch of noisy clips and the clean speech
under them, `[N, L]` mono at 16 kHz.

```swift
let net = try NFKMLXDenoiser.network(weightsURL: releasedWeights)     // dns48 or dns64
try NFKMLXDenoiser.fineTune(net, examples: { step in
    (noisy: myBatches[step].noisy, clean: myBatches[step].clean)
}, augmentation: .dns, steps: 2000)

try NFKMLXWeights.save(net, to: tuned)
let denoiser = try NFKMLXDenoiser.backend(weightsURL: tuned)   // Objective-C: backendWithWeightsURL:error:
```

`NFKMLXDenoiserObjective.valentini` adds the multi-resolution STFT term the Valentini recipe uses.

### Training FRCRN on your own recordings

The released FRCRN speech enhancer trains every weight the way ClearerVoice-Studio trains it: the
complex-mask error plus the negative SI-SNR, and Adam at 1e-3 with a small weight decay. Each step takes
a batch of noisy clips and the clean speech under them, `[N, L]` mono at 16 kHz. The reference scales
each recording with `NFKMLXTrainingData.speechLevelNormalized(_:)` before cutting one-second clips.

```swift
let net = try NFKMLXFRCRN.network(weightsURL: releasedWeights)       // last_best_checkpoint.pt
try NFKMLXFRCRN.fineTune(net, examples: { step in
    (noisy: myBatches[step].noisy, clean: myBatches[step].clean)
}, steps: 2000)

try NFKMLXWeights.save(net, to: tuned)
let enhancer = try NFKMLXFRCRN.backend(weightsURL: tuned)   // Objective-C: backendWithWeightsURL:error:
```

### Training MossFormer2 SE on your own recordings

The released 48 kHz MossFormer2 enhancer trains every weight the way ClearerVoice-Studio trains it: the
phase-sensitive mask error, Adam at 5e-4, and the reference's dropout. Each step takes a batch of noisy
clips and the clean speech under them, `[N, L]` mono at 48 kHz in [-1, 1].

```swift
let net = try NFKMLXMossFormer2Factory.network(weightsURL: releasedWeights)   // last_best_checkpoint.pt
try NFKMLXMossFormer2Factory.fineTune(net, examples: { step in
    (noisy: myBatches[step].noisy, clean: myBatches[step].clean)
}, steps: 2000, dither: NFKMLXMossFormer2Factory.referenceDither)

try NFKMLXWeights.save(net, to: tuned)
let enhancer = try NFKMLXMossFormer2Factory.backend(weightsURL: tuned)   // Objective-C: backendWithWeightsURL:error:
```

### Training RetinaFace on your own faces

The released RetinaFace detector trains every weight the way biubug6/Pytorch_Retinaface trains it: prior
matching, box and landmark regression, and mined cross-entropy, under SGD with its step schedule. Each
step takes RGB images `[N, H, W, 3]` in [0, 1] and each image's faces, every coordinate a fraction of the
image; a face without landmarks trains its box alone.

```swift
let net = try NFKMLXRetinaFace.network(weightsURL: releasedWeights)
try NFKMLXRetinaFace.fineTune(net, examples: { step in
    (images: myBatches[step].images,
     faces: myBatches[step].faces.map { image in
         image.map { NFKMLXRetinaFaceAnnotation(x1: $0.x1, y1: $0.y1, x2: $0.x2, y2: $0.y2, landmarks: $0.points) }
     })
}, steps: 2000)

try NFKMLXWeights.save(net, to: tuned)
let detector = try NFKMLXRetinaFace.detector(weightsURL: tuned)   // Objective-C: detectorWithWeightsURL:…
```

### Fine-tuning Depth Anything V2 to metric depth

Depth Anything V2's metric models start from the relative release's encoder with a new head that predicts
meters, then train the way Depth-Anything-V2's `metric_depth/train.py` trains them. Each step takes RGB
images `[N, 518, 518, 3]` in [0, 1], their measured depth in meters, and a mask of the pixels that carry a
measurement.

```swift
var metric = NFKMLXDepthConfiguration.small
metric.maxDepth = 20                                                    // meters; 80 for outdoor scenes
let net = try NFKMLXDepthAnything.network(weightsURL: relativeWeights, configuration: metric, encoderOnly: true)
try NFKMLXDepthAnything.fineTune(net, examples: { step in
    (images: myBatches[step].images, depth: myBatches[step].depth, valid: myBatches[step].valid)
}, steps: 2000, mirrors: true)

try NFKMLXWeights.save(net, to: tuned)
let reloaded = try NFKMLXDepthAnything.network(weightsURL: tuned, configuration: metric)
```

### Teaching video matting your own subjects

Robust Video Matting trains on clips of a cut-out subject: its colors, its matte, and a scene to put it in. Each step reads
whole clips, so the network learns to hold a matte steady from frame to frame:

```swift
let net = try NFKMLXRVM.network(weightsURL: releasedWeights)
let footage = try NFKMLXRVMFootage(foregrounds: colorFrames, mattes: matteFrames, backgrounds: sceneFrames)
try NFKMLXRVM.fineTune(net, clips: { step in
    [try NFKMLXRVM.trainingClip(footage, length: 12, width: 512, height: 512, seed: UInt64(step))]
}, stage: .refinement, steps: 1000)
try NFKMLXWeights.save(net, to: tuned)
let matter = try NFKMLXRVM.backend(weightsURL: tuned)
```

From Objective-C:

<!-- objc-check: given NSURL *matterWeights; NSURL *tunedMatter; NSArray *colorFrames; NSArray *matteFrames; NSArray *sceneFrames; -->
```objc
NFKMLXRVMFootage *footage = [[NFKMLXRVMFootage alloc] initWithForegrounds:colorFrames
                                                                   mattes:matteFrames
                                                              backgrounds:sceneFrames
                                                                    error:&error];
NFKMLXRVMFineTuneOptions *matterOptions = [[NFKMLXRVMFineTuneOptions alloc] init];
matterOptions.steps = 1000;
[NFKMLXRVM fineTuneWithVariant:NFKMLXRVMVariantMobileNetV3
                    weightsURL:matterWeights
                       footage:@[ footage ]
                       options:matterOptions
                     outputURL:tunedMatter
                         error:&error];
id<NFKInferenceBackend> tunedVideoMatter = [NFKMLXRVM backendWithVariant:NFKMLXRVMVariantMobileNetV3
                                                              weightsURL:tunedMatter
                                                                   error:&error];
```

- A `downsampleRatio` below one runs the network on reduced frames and trains the guided filter that lifts the result.
- For a run of fewer than a few hundred updates, pass `trainable: .decoder`. With everything training, the encoder's running
  statistics move by 1% an update, and the matte at inference follows them.
- Footage of whole people with a hard mask, from `NFKMLXRVMFootage(frames:masks:)`, trains the segmentation head. The authors
  mix such steps in so that the network keeps to whole people.
- The normalizations read every frame of a step together, so a clip needs several frames. Memory grows with their number and
  their area.

### Fine-tuning the colorizers

Both colorizers fine-tune on color images alone: each recipe derives the lightness, the target colors, and
(for SIGGRAPH-17) the random color hints from the batch, as the reference training code does. Each step takes
RGB images `[N, 176, 176, 3]` in [0, 1].

```swift
let eccv16 = try NFKMLXColorizer.network(weightsURL: eccv16Weights)
try NFKMLXColorizer.fineTune(eccv16, examples: { step in myBatches[step] }, steps: 2000)
try NFKMLXWeights.save(eccv16, to: tunedECCV16)

let siggraph17 = try NFKMLXSiggraphColorizer.network(weightsURL: siggraph17Weights)
try NFKMLXSiggraphColorizer.fineTune(siggraph17, examples: { step in myBatches[step] }, steps: 2000, hintSeed: 7)
try NFKMLXWeights.save(siggraph17, to: tunedSIGGRAPH17)

let colorizer = try NFKMLXSiggraphColorizer.backend(weightsURL: tunedSIGGRAPH17)   // Objective-C: backendWithWeightsURL:…
```

### Fine-tuning RIFE v4

RIFE v4 fine-tunes on frame triplets: the two outer frames, the frame between them, and where it falls between
them. The objective compares the result with a VGG-19 perceptual term and the network's own frame encoder,
whose moving-average copy it keeps, so it is built over the network and needs torchvision's VGG-19 weights. Each
step takes frames `[N, 448, 448, 3]` in [0, 1] and timesteps `[N]`.

```swift
let net = try NFKMLXRIFEv4.network(weightsURL: rifeWeights)
let objective = try NFKMLXRIFEv4Objective(vggWeightsURL: vgg19Weights, net: net)
try NFKMLXRIFEv4.fineTune(net, examples: { step in
    (frame0: myTriplets[step].first, frame1: myTriplets[step].last, middle: myTriplets[step].middle,
     timestep: myTriplets[step].timestep)
}, objective: objective, steps: 2000)

try NFKMLXWeights.save(net, to: tuned)
let interpolator = try NFKMLXRIFEv4.backend(weightsURL: tuned)   // Objective-C: backendWithWeightsURL:…
```

### Fine-tuning Zero-DCE++

Zero-DCE++ fine-tunes on unlabeled dark photos, as Zero-DCE does, with the weights and the training scale
factor of its own training script. The estimator trains at a factor of 1 and the backend runs the result at 12.
Each step takes photos `[N, H, W, 3]` in [0, 1]; the reference resizes them to 512 × 512.

```swift
let net = try NFKMLXZeroDCEPlus.network(weightsURL: releasedWeights)
var objective = NFKMLXZeroDCEPlusObjective()
objective.wellExposedLevel = 0.65
try NFKMLXZeroDCEPlus.fineTune(net, photos: { step in myPhotos[step % myPhotos.count] },
                               objective: objective, steps: 400)

try NFKMLXWeights.save(net, to: tuned)
let enhancer = try NFKMLXZeroDCEPlus.backend(weightsURL: tuned)   // Objective-C: backendWithWeightsURL:…
```

### Fine-tuning Demucs

Demucs v2 fine-tunes on separated stems as its training script trains it: each batch of stems is
augmented, summed into the mix, and the separation is held to the stems by L1. Each step takes stems
`[N, 4, 2, clip]` at 44.1 kHz in the order drums, bass, other, vocals. The remix shuffles stems in groups of
four, so `N` is a multiple of four.

```swift
let net = try NFKMLXDemucs.network(weightsURL: releasedWeights)
// Ten seconds rounded to the length the network round-trips, plus the one-second random crop.
let clip = net.validLength(NFKMLXDemucs.referenceSegmentSamples) + NFKMLXDemucsAugmentation.demucsV2.shift
try NFKMLXDemucs.fineTune(net, stems: { step in myStems[step % myStems.count] }, steps: 2000)

try NFKMLXWeights.save(net, to: tuned)
let separator = try NFKMLXDemucs.backend(weightsURL: tuned)       // Objective-C: backendWithWeightsURL:error:
```

### Fine-tuning Hybrid Transformer Demucs

Hybrid Transformer Demucs trains through both of its branches. `htdemucsFineTune` is the recipe that made
`htdemucs_ft` from the release, one model per stem: AdamW at 1e-4 with weight decay on the transformer, the
gradient clipped at 5, and only the crop and the flips. `htdemucs` is the grid that trained the release.

```swift
let net = try NFKMLXHTDemucs.network(weightsURL: releasedWeights)
try NFKMLXHTDemucs.fineTune(net, stems: { step in myStems[step % myStems.count] },
                            objective: .stem(3, of: 4),              // vocals
                            recipe: .htdemucsFineTune, steps: 2000)

try NFKMLXWeights.save(net, to: tuned)
let separator = try NFKMLXHTDemucs.backend(weightsURL: tuned)     // Objective-C: backendWithWeightsURL:error:
```

### Fine-tuning an upscaler

SwinIR and HAT learn to undo the way your pictures were made small. With the full-size pictures alone, the small ones come
from the references' bicubic reduction. With small pictures of your own, a scan or a stream's low rendition, the network
learns that:

```swift
let net = try NFKMLXSwinIR.network(weightsURL: releasedWeights, configuration: .lightweightSRx2)
let sampler = NFKMLXBatchSampler(count: originals.count, batchSize: 4, seed: 7)
try NFKMLXSwinIR.fineTune(net, examples: { step in
    let pairs = try sampler.indices(forStep: step).enumerated().map { slot, index in
        try NFKMLXSuperResolutionData.trainingExample(image: originals[index], small: scans[index], scale: 2, patchSize: 64,
                                                      seed: UInt64(step * 4 + slot))
    }
    return (stacked(pairs.map(\.small)), stacked(pairs.map(\.large)))
}, steps: 2000)
try NFKMLXWeights.save(net, to: tuned)
let upscaler = try NFKMLXSwinIR.backend(variant: .lightweightSRX2, weightsURL: tuned)
```

From Objective-C, one call reads the pictures, trains, and writes the file:

<!-- objc-check: given NSURL *upscalerWeights; NSURL *tunedUpscaler; NSArray *originals; NSArray *scans; -->
```objc
NFKMLXSuperResolutionFineTuneOptions *options = [[NFKMLXSuperResolutionFineTuneOptions alloc] init];
options.steps = 2000;
options.batchSize = 4;
NSArray<NSNumber *> *losses = [NFKMLXHAT fineTuneWithVariant:NFKMLXHATVariantBase
                                                  weightsURL:upscalerWeights
                                                      images:originals
                                                 smallImages:scans
                                                     options:options
                                                   outputURL:tunedUpscaler
                                                       error:&error];
id<NFKInferenceBackend> upscaler = [NFKMLXHAT backendWithVariant:NFKMLXHATVariantBase
                                                      weightsURL:tunedUpscaler
                                                           error:&error];
```

- Weights for another scale start a new one: the body loads, and the convolutions that do not fit start over.
- `averageDecay: 0.999` writes the weight average the references publish. It remembers about 1,000 updates, so leave it off in a
  short run.
- The real-world releases also trained against a discriminator, which this recipe does not run. Fine-tuning one trades some of
  its invented texture for accuracy.

### Fine-tuning a video upscaler

BasicVSR reads a whole clip, so it learns from consecutive frames. An example is the same patch of each frame, and the small
clip comes from the originals or from a rendition of your own:

```swift
let net = try NFKMLXVideoSR.network(weightsURL: releasedWeights)
try NFKMLXVideoSR.fineTune(net, examples: { step in
    let start = step % (originalFrames.count - 14)
    let pair = try NFKMLXVideoSR.trainingExample(frames: Array(originalFrames[start ..< start + 15]),
                                                 smallFrames: Array(streamFrames[start ..< start + 15]),
                                                 seed: UInt64(step))
    return (pair.small.expandedDimensions(axis: 0), pair.large.expandedDimensions(axis: 0))
}, learningRate: 5e-5, steps: 1000)
try NFKMLXWeights.save(net, to: tuned)
let upscaler = try NFKMLXVideoSR.clipBackend(weightsURL: tuned)
```

From Objective-C, one call reads the clips, trains, and writes the file:

<!-- objc-check: given NSURL *videoUpscalerWeights; NSURL *tunedVideoUpscaler; NSArray<NFKVideoAsset *> *masters; NSArray<NFKVideoAsset *> *streams; -->
```objc
NFKMLXVideoSRFineTuneOptions *options = [[NFKMLXVideoSRFineTuneOptions alloc] init];
options.steps = 1000;
options.learningRate = 5e-5;
NSArray<NSNumber *> *losses = [NFKMLXVideoSR fineTuneWithWeightsURL:videoUpscalerWeights
                                                              clips:masters
                                                         smallClips:streams
                                                            options:options
                                                          outputURL:tunedVideoUpscaler
                                                              error:&error];
id<NFKInferenceBackend> upscaler = [NFKMLXVideoSR clipBackendWithWeightsURL:tunedVideoUpscaler error:&error];
```

- The default rate, 2e-4, is the one the release trained at from scratch. A lower one keeps more of what it knows.
- Memory grows with the frames in an example. Fewer frames or a smaller patch fit a smaller machine.

### Fine-tuning NAFNet

NAFNet fine-tunes on pairs of degraded and clean images as its option files train it. Each step takes both
as `[N, H, W, 3]` in `0...1`; the recipe crops 256-pixel patches at the same place in each pair, and the
GoPro and REDS recipes also flip and transpose them. Pick the recipe for the release being tuned.

```swift
let net = try NFKMLXNAFNet.network(weightsURL: releasedWeights, configuration: .sidd)
try NFKMLXNAFNet.fineTune(net, examples: { step in myPairs[step % myPairs.count] },
                          recipe: .sidd, steps: 2000)

try NFKMLXWeights.save(net, to: tuned)
let denoiser = try NFKMLXNAFNet.backend(variant: .sidd, weightsURL: tuned)  // Objective-C: backendWithVariant:weightsURL:error:
```

### Teaching pose estimation your own joints

ViTPose and SimpleBaseline train on pictures of one person, or one subject, with their joints. A joint is an
`NFKKeypoint`: its `index` names the joint, its position is normalized to the picture from the top left, and a joint you
leave out is not scored. A detector's box says where the person is.

```swift
let net = try NFKMLXVitPose.network(weightsURL: releasedWeights, keypointCount: 6)
let paws = NFKMLXPoseSkeleton(flipPairs: [[2, 3], [4, 5]])
try NFKMLXVitPose.fineTune(net, examples: { step in
    try (0 ..< 8).map { slot in
        let index = step * 8 + slot
        return try NFKMLXVitPose.trainingExample(myPictures[index % myPictures.count], configuration: net.configuration,
                                                 skeleton: paws, seed: UInt64(index))
    }
}, trainable: .head, learningRate: 1e-3, steps: 2000)
try NFKMLXWeights.save(net, to: tuned)
let pose = try NFKMLXVitPose.backend(weightsURL: tuned, jointNames: pawNames)
```

From Objective-C, one call reads the pictures, trains, and writes the file:

<!-- objc-check: given NSURL *vitPoseWeights; NSURL *tunedPose; NSArray *labeled; CGImageRef dog = NULL; NFKDetection *dogBox; -->
```objc
NFKKeypoint *nose = [NFKKeypoint keypointWithName:@"nose" index:0 position:CGPointMake(0.4, 0.2) confidence:1];
NFKMLXPoseTrainingPicture *picture = [[NFKMLXPoseTrainingPicture alloc] initWithImage:(__bridge id)dog
                                                                                 pose:@[ nose ]
                                                                               person:dogBox];
NFKMLXPoseFineTuneOptions *options = [[NFKMLXPoseFineTuneOptions alloc] init];
options.keypointCount = 6;
options.skeleton = [[NFKMLXPoseSkeleton alloc] initWithFlipPairs:@[ @[ @2, @3 ], @[ @4, @5 ] ] upperBody:@[]];
options.trainable = NFKMLXPoseTrainableHead;
options.learningRate = 1e-3f;
options.steps = 2000;
NSArray<NSNumber *> *losses = [NFKMLXVitPose fineTuneWithVariant:NFKMLXVitPoseVariantBaseSimple
                                                      weightsURL:vitPoseWeights
                                                        pictures:[labeled arrayByAddingObject:picture]
                                                         options:options
                                                       outputURL:tunedPose
                                                           error:&error];
id<NFKInferenceBackend> pose = [NFKMLXVitPose backendWithWeightsURL:tunedPose jointNames:nil error:&error];
```

- Another number of joints starts the network's last convolution over. The same number keeps it.
- `flipPairs` names the joints that trade places in a mirror. Without a skeleton, a picture of anything but COCO's 17 joints
  is never mirrored.
- The references train every weight on batches of 64 and 32. `.head` suits a small set.
- `NFKMLXPose` takes the same calls without a variant.

### Teaching background removal your own subjects

IS-Net and U²-Net train on pictures and their mattes. A matte is a grayscale image of its picture's size, white on the
subject.

```swift
let net = try NFKMLXISNet.network(weightsURL: releasedWeights)
try NFKMLXISNet.fineTune(net, examples: { step in
    let pair = mySet[step % mySet.count]
    return [try NFKMLXISNet.trainingExample(image: pair.image, matte: pair.matte, seed: UInt64(step), side: 512)]
}, trainable: .decoder, learningRate: 1e-4, steps: 1000)
try NFKMLXWeights.save(net, to: tuned)
let cutout = try NFKMLXISNet.backend(weightsURL: tuned)
```

From Objective-C, one call reads the images, trains, and writes the file:

<!-- objc-check: given NSURL *isnetWeights; NSURL *tunedMatte; NSArray *subjects; NSArray *subjectMattes; -->
```objc
NFKMLXMatteFineTuneOptions *options = [[NFKMLXMatteFineTuneOptions alloc] init];
options.steps = 1000;
options.side = 512;
options.trainable = NFKMLXMatteTrainableDecoder;
options.learningRate = 1e-4f;
NSArray<NSNumber *> *losses = [NFKMLXISNet fineTuneWithWeightsURL:isnetWeights
                                                           images:subjects
                                                           mattes:subjectMattes
                                                          options:options
                                                        outputURL:tunedMatte
                                                            error:&error];
id<NFKInferenceBackend> cutout = [NFKMLXISNet backendWithWeightsURL:tunedMatte error:&error];
```

- The references train every weight at 1e-3 on thousands of pictures, eight or twelve a step. A smaller set suits
  `.decoder` and a lower rate, as here.
- IS-Net's memory grows with the square of `side`. The release trained at 1024.
- `NFKMLXU2Net` takes the same calls with a `variant:`. Its examples are cut to 288 pixels, as its authors cut them.

### Fitting portrait matting to your own pictures

MODNet trains two ways. With mattes, `fineTune` scores its three branches against each one. Without them, `adapt` asks
the branches of the released network to agree with each other on your pictures, which suits a camera or a setting the
release did not see.

```swift
let net = try NFKMLXMODNet.network(weightsURL: releasedWeights)
try NFKMLXMODNet.fineTune(net, examples: { step in
    let pair = myPortraits[step % myPortraits.count]
    return [try NFKMLXMODNet.trainingExample(image: pair.image, matte: pair.matte, seed: UInt64(step))]
}, trainable: .decoder, learningRate: 1e-3, steps: 1000)
try NFKMLXWeights.save(net, to: tuned)

let released = try NFKMLXMODNet.network(weightsURL: releasedWeights)
try NFKMLXMODNet.adapt(released, images: { step in
    try NFKMLXMODNet.adaptationImage(frames[step % frames.count], seed: UInt64(step)).expandedDimensions(axis: 0)
}, stepsPerPass: frames.count, steps: 10 * frames.count)
```

From Objective-C:

<!-- objc-check: given NSURL *modnetWeights; NSURL *tunedModnet; NSURL *adaptedModnet; NSArray *portraits; NSArray *portraitMattes; NSArray *unlabeledFrames; -->
```objc
NFKMLXMatteFineTuneOptions *portraitOptions = [[NFKMLXMatteFineTuneOptions alloc] init];
portraitOptions.steps = 1000;
portraitOptions.trainable = NFKMLXMatteTrainableDecoder;
[NFKMLXMODNet fineTuneWithWeightsURL:modnetWeights
                              images:portraits
                              mattes:portraitMattes
                             options:portraitOptions
                           outputURL:tunedModnet
                               error:&error];
[NFKMLXMODNet adaptWithWeightsURL:modnetWeights
                           images:unlabeledFrames
                          options:portraitOptions
                        outputURL:adaptedModnet
                            error:&error];
id<NFKInferenceBackend> matting = [NFKMLXMODNet backendWithWeightsURL:adaptedModnet error:&error];
```

- `trimap(of:band:)` marks where a matte is uncertain. The authors leave their trimaps to the caller.
- `adapt` needs a network that mattes already, and keeps the release's normalization statistics.

### Teaching the high-resolution background remover your own subjects

BiRefNet trains on the same pictures and mattes. The task picks its authors' loss weights and learning rate:

```swift
let net = try NFKMLXBiRefNet.network(weightsURL: releasedWeights)
try NFKMLXBiRefNet.fineTune(net, examples: { step in
    let pair = mySet[step % mySet.count]
    return [try NFKMLXBiRefNet.trainingExample(image: pair.image, matte: pair.matte, seed: UInt64(step), side: 512)]
}, task: .general, steps: 1000)
try NFKMLXWeights.save(net, to: tuned)
let cutout = try NFKMLXBiRefNet.backend(weightsURL: tuned)
```

From Objective-C:

<!-- objc-check: given NSURL *birefnetWeights; NSURL *tunedBiRefNet; NSArray *objectPictures; NSArray *objectMattes; -->
```objc
NFKMLXBiRefNetFineTuneOptions *cutoutOptions = [[NFKMLXBiRefNetFineTuneOptions alloc] init];
cutoutOptions.steps = 1000;
cutoutOptions.side = 512;
cutoutOptions.task = NFKMLXBiRefNetTaskGeneral;
[NFKMLXBiRefNet fineTuneWithWeightsURL:birefnetWeights
                                images:objectPictures
                                mattes:objectMattes
                               options:cutoutOptions
                             outputURL:tunedBiRefNet
                                 error:&error];
id<NFKInferenceBackend> highResolutionCutout = [NFKMLXBiRefNet backendWithWeightsURL:tunedBiRefNet error:&error];
```

- `.dichotomous` suits crisp masks of one object, and `.matting` suits hair, fur, and glass.
- The decoder trains and the backbone stays as released. `trainable: .everything` trains both, as the authors do, and takes
  several times the memory.
- `side` is a multiple of 32. The release trained at 1024.

### Training fast style transfer on your own style

Fast style transfer bakes one style into a network, and the reference trains each style from scratch:
a style image, a stream of content photos, a content term over VGG-16's relu2_2, and a style term over
the Gram matrices of four of its activations. Content images arrive as `[N, H, W, 3]` in `0...1`; the
reference crops them to 256 × 256. The objective takes torchvision's VGG-16 weights and the style image.

```swift
let objective = try NFKMLXStyleTransferObjective(vggWeightsURL: vgg16Weights, styleImage: myStyle)
let net = try NFKMLXStyleTransfer.network(weightsURL: nil)
try NFKMLXStyleTransfer.fineTune(net, contentImages: { step in myPhotos[step % myPhotos.count] },
                                 objective: objective, steps: 40_000)

try NFKMLXWeights.save(net, to: tuned)
let stylizer = try NFKMLXStyleTransfer.backend(weightsURL: tuned)  // Objective-C: backendWithWeightsURL:error:
```

### Training AdaIN's decoder

AdaIN's decoder trains on pairs of content and style images with the released VGG-19 encoder frozen,
which is also the loss network. Each step takes both batches as `[N, H, W, 3]` in `0...1`; the recipe
takes a random 256-pixel crop of each image, so supply them at 512 × 512 as the reference does.

```swift
let net = try NFKMLXAdaIN.network(encoderURL: releasedEncoder, decoderURL: releasedDecoder)
try NFKMLXAdaIN.fineTune(net, examples: { step in (myPhotos[step % myPhotos.count], myStyles[step % myStyles.count]) },
                         steps: 10_000)

try NFKMLXWeights.save(net.decoder, to: tunedDecoder)
let stylizer = try NFKMLXAdaIN.backend(encoderURL: releasedEncoder, decoderURL: tunedDecoder)
// Objective-C: backendWithEncoderURL:decoderURL:error:
```

### Teaching bandwidth extension your own audio

NU-Wave 2 restores the high band of a narrow-band recording. Fine-tuning it on wide-band audio of the
kind it will restore trains every weight on the reference's own objective: the clip is noised along
the diffusion schedule and the network learns to predict the noise, given the narrow-band copy.

```swift
let net = try NFKMLXNUWave2.network(weightsURL: releasedWeights)
try NFKMLXNUWave2.fineTune(net, examples: { step in
    // 48 kHz wide-band audio; the narrow-band copy is band-limited to the rate you will restore from.
    NFKMLXNUWave2.trainingPair(wideband: myClips[step], narrowbandRate: 16000)
}, steps: 500)

try NFKMLXWeights.save(net, to: tuned)
let extender = try NFKMLXNUWave2.backend(weightsURL: tuned)       // Objective-C: backendWithWeightsURL:error:
```

### Teaching music structure analysis your own annotations

All-In-One reads a track's four stems and marks its beats, downbeats, section boundaries, and section
functions. Fine-tuning trains every weight on annotated tracks with the authors' own objective and
optimizer; the annotation becomes frame targets the way their dataset builds them.

```swift
let net = try NFKMLXAllInOne.network(weightsURL: releasedWeights)
let examples = try myTracks.map { track in
    let spectrograms = net.spectrograms(stems: track.stems)            // bass, drums, other, vocals
    let targets = try NFKMLXAllInOneTargets(beatTimes: track.beats, downbeatTimes: track.downbeats,
                                            sectionBoundaries: track.boundaries,
                                            sectionLabels: track.labels,      // e.g. start, intro, verse, …, end
                                            frameCount: spectrograms.dim(2))
    return (spectrograms: spectrograms, targets: targets)
}
try NFKMLXAllInOne.fineTune(net, examples: { examples[$0 % examples.count] }, steps: 500)

try NFKMLXWeights.save(net, to: tuned)
let analyzer = try NFKMLXAllInOne.backend(weightsURL: tuned)      // Objective-C: backendWithWeightsURL:error:
```

### Teaching note transcription your own instrument

Basic Pitch's 16,864 trained weights all fit a device, so its fine-tune is a full one. It trains on a
recording and the notes played in it, cut into two-second windows the way the reference cuts them. The
objective, the optimizer, and the unit-norm constraint on every convolution are the reference's own.
Training needs the batch normalizations the released ONNX graph folds away, so it starts from
`Tools/basic-pitch-to-safetensors --saved-model`, which converts the release's Keras model instead.

```swift
let net = try NFKMLXBasicPitch.network(weightsURL: trainableRelease)
let notes = NFKMIDISequence(notes: myNotes)          // what the recording plays, times in seconds
let windows = try NFKMLXBasicPitch.trainingExamples(samples: myRecording, sampleRate: 22050,
                                                    notes: notes, count: 64)
let sampler = NFKMLXBatchSampler(count: windows.count, batchSize: 16, seed: 7)   // train.py batches 16
try NFKMLXBasicPitch.fineTune(net, examples: { step in
    NFKMLXBasicPitchExample.batch(sampler.indices(forStep: step).map { windows[$0] })
}, steps: 200)

try NFKMLXWeights.save(net, to: tuned)
let transcriber = try NFKMLXBasicPitch.backend(weightsURL: tuned)   // Objective-C: backendWithWeightsURL:error:
```

### Teaching piano transcription your own piano

hFT-Transformer learns a piano, a room, or a recording chain from recordings and the MIDI files played on it. A digital piano
records both at once. The targets and the objective are Sony's trainer's.

```swift
let net = try NFKMLXHFTTransformer.network(weightsURL: hftWeights)
let notes = try NFKMLXHFTTransformer.soundingNotes(standardMIDIFileData: Data(contentsOf: midiURL))
let segments = try NFKMLXHFTTransformer.trainingExamples(net, samples: myRecording, sampleRate: 44100, notes: notes)
let sampler = NFKMLXBatchSampler(count: segments.count, seed: 7)
try NFKMLXHFTTransformer.fineTune(net, examples: { sampler.indices(forStep: $0).map { segments[$0] } },
                                  steps: 500, accumulationSteps: 8)

try NFKMLXWeights.save(net, to: tuned)
let transcriber = try NFKMLXHFTTransformer.backend(weightsURL: tuned)
```

From Objective-C, one call reads the recordings, trains, and writes the result:

<!-- objc-check: given NSURL *hftWeights; NSURL *recordingURL; NSURL *midiURL; NSURL *tunedURL; -->
```objc
NFKMIDISequence *played = [NFKMLXHFTTransformer soundingNotesFromStandardMIDIFileData:[NSData dataWithContentsOfURL:midiURL]
                                                                                error:&error];
NFKMLXHFTTransformerFineTuneOptions *options = [[NFKMLXHFTTransformerFineTuneOptions alloc] init];
options.steps = 500;
NSArray<NSNumber *> *losses = [NFKMLXHFTTransformer fineTuneWithWeightsURL:hftWeights
                                                                 audioURLs:@[recordingURL]
                                                                     notes:@[played]
                                                                   options:options
                                                                 outputURL:tunedURL
                                                                     error:&error];
id<NFKInferenceBackend> transcriber = [NFKMLXHFTTransformer backendWithWeightsURL:tunedURL error:&error];
```

- The recording and the MIDI file start at the same moment. The targets reach 50 ms on either side of a note, so an offset
  between the two teaches the wrong frames.
- A note lasts as long as it sounds. `soundingNotes` holds it through the sustain pedal, as the trainer does.
- `trainable: .decoder` leaves the frequency encoder as released and holds less memory.
- The released weights are CC BY-NC-SA 4.0. A model tuned from them carries the same license.

### Teaching voice activity detection your own audio

The MarbleNet VAD trains every weight with the release's own recipe: masked per-frame cross-entropy,
SGD with momentum, NeMo's warm-up, hold, and polynomial decay, and SpecAugment, dither, and dropout
while it trains. Label each 20 ms frame from the spans that hold speech.

```swift
let net = try NFKMLXVAD.network(weightsURL: releasedWeights)
let examples = myClips.map { clip in                     // 16 kHz samples and the seconds that are speech
    (samples: clip.samples,
     labels: NFKMLXVAD.frameLabels(speech: clip.speechSpans,
                                   frameCount: NFKMLXVAD.frameCount(samples: clip.samples.count)))
}
try NFKMLXVAD.fineTune(net, examples: { examples[$0 % examples.count] }, steps: 1000)

try NFKMLXWeights.save(net, to: tuned)
let detector = try NFKMLXVAD.backend(weightsURL: tuned)            // Objective-C: backendWithWeightsURL:error:
```

### Teaching Silero VAD your own audio

Silero VAD retrains its decoder alone, as snakers4's `tuning/` does: the learned STFT and the encoder
stay as released. `chunkTargets` labels each 512-sample chunk from the spans that hold speech and
weighs a non-speech chunk by half.

```swift
let net = try NFKMLXSileroVAD.network(weightsURL: releasedWeights)
let examples = myClips.map { clip -> (samples: [Float], labels: [Float], mask: [Float]) in
    let targets = NFKMLXSileroVAD.chunkTargets(speech: clip.speechSpans, sampleCount: clip.samples.count)
    return (clip.samples, targets.labels, targets.mask)            // 16 kHz samples
}
try NFKMLXSileroVAD.fineTune(net, examples: { examples[$0 % examples.count] }, steps: 1000)

try NFKMLXWeights.save(net, to: tuned)
let detector = try NFKMLXSileroVAD.backend(weightsURL: tuned)     // Objective-C: backendWithWeightsURL:error:
```

### Teaching the audio tagger your own sounds

The PANNs tagger retargets its classifier over the frozen Cnn14, scored by the reference's clip-level
binary cross-entropy, so one clip can carry several of the consumer's classes:

```swift
var configuration = NFKMLXAudioTaggerConfiguration.panns
configuration.classCount = 4                                       // doorbell, knock, kettle, dog
let net = try NFKMLXAudioTagger.network(weightsURL: releasedWeights, configuration: configuration)
try NFKMLXAudioTagger.fineTune(net, examples: { step in
    let clip = myClips[step % myClips.count]
    return (samples: clip.samples, sampleRate: clip.sampleRate, targets: clip.presentClasses)
}, steps: 500)

try NFKMLXAudioTagger.save(net, to: tuned)                        // carries the release's filterbank
let tagger = try NFKMLXAudioTagger.backend(weightsURL: tuned, labels: ["doorbell", "knock", "kettle", "dog"])
```

### Teaching speech separation your own speakers

Conv-TasNet trains every weight on mixtures paired with each speaker's own signal, with asteroid's
recipe for the release: the permutation-invariant negative SI-SDR, Adam at 1e-3, and gradient clipping
at 5. The speakers can come back in either order; the objective scores the better assignment.

```swift
let net = try NFKMLXConvTasNet.network(weightsURL: releasedWeights)     // the geometry comes from the file
try NFKMLXConvTasNet.fineTune(net, examples: { step in
    (mixture: myMixtures[step].samples, sources: myMixtures[step].speakers)   // 16 kHz, one length
}, steps: 1000)

try NFKMLXWeights.save(net, to: tuned)
let separator = try NFKMLXConvTasNet.backend(weightsURL: tuned)   // Objective-C: backendWithWeightsURL:error:
```

### Teaching Chatterbox your own recordings

Chatterbox's T3, the network that turns text into speech codes, learns from transcribed recordings: a speaker's
pacing and pronunciation, or a style the release does not speak in. LoRA adapts the attention of its decoder, and
the result is saved as a whole release:

```swift
let tts = try NFKMLXChatterboxTTS(directoryURL: chatterboxRelease)
let voice = tts.conditionals(voice: referenceClip, sampleRate: 24_000)
let examples = try mySet.map {
    try tts.trainingExample(text: $0.transcript, samples: $0.samples, sampleRate: 24_000, conditionals: voice)
}

try NFKMLXChatterbox.fineTuneT3(tts.t3, examples: { examples[$0 % examples.count] }, steps: 500, accumulationSteps: 4,
                                precision: .bfloat16)
try NFKMLXChatterbox.saveRelease(tts.t3, baseDirectoryURL: chatterboxRelease, to: tuned)
let speaker = try NFKMLXChatterbox.speechBackend(directoryURL: tuned, voiceURL: referenceClipURL)
```

From Objective-C, one call loads the release, trains, and writes the tuned one. A recording is an `NFKAudioAsset`
or WAV data:

<!-- objc-check: given NSArray *recordings; NSArray<NSString *> *transcripts; NSURL *referenceClipURL; NSURL *tunedDirectory; -->
```objc
NFKMLXChatterboxFineTuneOptions *options = [[NFKMLXChatterboxFineTuneOptions alloc] init];
options.steps = 500;
options.accumulationSteps = 4;
options.trainsInHalfPrecision = YES;
NSData *voice = [NSData dataWithContentsOfURL:referenceClipURL];
NSArray<NSNumber *> *losses = [NFKMLXChatterboxFineTuning fineTuneWithDirectoryURL:releaseDirectory
                                                                            voice:voice
                                                                            audio:recordings
                                                                            texts:transcripts
                                                                          options:options
                                                               outputDirectoryURL:tunedDirectory
                                                                            error:&error];
id<NFKInferenceBackend> speaker = [NFKMLXChatterbox chatterboxBackendWithDirectoryURL:tunedDirectory
                                                                             voiceURL:referenceClipURL
                                                                                error:&error];
```

- Keep the reference clip out of the recordings. A clip that conditions on itself shows the model the codes it is
  asked to predict.
- A recording lasts up to 30 seconds. Cut a longer one with its text.
- A multilingual release takes the text's language, `language: "fr"` on an example and `options.language` in
  Objective-C.
- The voice encoder, the speech tokenizer, and the vocoder stay as released, so the timbre comes from the reference
  clip at synthesis.
- Resemble AI publishes no training script. The rank, the rate, and the schedule are this package's starting points.
- The recipe is for the original Chatterbox, English and multilingual.

### Teaching Qwen3-TTS a new speaker

A Qwen3-TTS Base release learns one speaker from transcribed 24 kHz clips and is saved as a CustomVoice
release that speaks as that speaker by name. The speaker encoder's x-vector of one reference clip becomes
the speaker's codec row:

```swift
let model = try NFKMLXQwen3TTS.load(directoryURL: baseRelease, precision: .float32)
let speaker = try model.net.speakerEmbedding(samples: myReferenceClip24kHz)
let examples = try myClips.map { try model.trainingExample(text: $0.transcript, samples: $0.samples24kHz, speaker: speaker) }
try NFKMLXQwen3TTS.fineTune(model.net, examples: { examples[$0 % examples.count] }, steps: 3 * examples.count)

try NFKMLXQwen3TTS.saveCustomVoice(model.net, speakerName: "ada", speaker: speaker,
                                   baseDirectoryURL: baseRelease, to: tuned)
let backend = try NFKMLXQwen3TTS.backend(directoryURL: tuned)  // Objective-C: backendWithDirectoryURL:error:
// A request then names the speaker: NFKParameterVoice = "ada".
```

The recipe is the reference's `finetuning/sft_12hz.py`: AdamW at 2e-5 with weight decay 0.01, four
utterances to an update, the gradient clipped at 1, and the speaker encoder frozen. The objective scores
each frame's first code and the end marker with the talker and the other fifteen codes with the code
predictor at a weight of 0.3, paired as generation pairs them. The saved release holds the talker without
the speaker encoder, so it no longer clones a voice.

### Retargeting YOLO to your own classes

ultralytics' recipe, whole: a release transfers everything shaped alike into a network built for your
class count (the class branches start fresh at the reference's bias priors), every weight trains under
`v8DetectionLoss` with AdamW sized to the class count, the warm-up and per-epoch linear schedule, and
clipping at 10, and a moving average of the weights is what the run leaves behind. Boxes are corners in
each image's own pixels; augmentation is yours.

```swift
let net = try NFKMLXYOLO.network(variant: .nano, classCount: 3, weightsURL: releasedWeights)
try NFKMLXYOLO.fineTune(net, examples: { step in
    (images: myBatches[step].images,        // [batch, 640, 640, 3] in 0…1
     targets: myBatches[step].boxes)        // [[NFKMLXYOLOBox]], one list per image
}, steps: 3000, stepsPerEpoch: myBatches.count)

try NFKMLXWeights.save(net, to: tuned)
let detector = try NFKMLXYOLO.backend(variant: .nano, weightsURL: tuned, labels: ["cat", "dog", "fox"])
```

The later generations take the same shape: `NFKMLXYOLOGenerations.network(release:classCount:weightsURL:)`
and `fineTune`, and the end-to-end releases (v10, YOLO26) train both branches under `E2ELoss`.

### Retargeting RT-DETR to your own classes

The original repository's recipe for the release you start from. A release transfers everything
shaped alike into a network built for your class count; the class heads and the denoising embedding
start fresh. Every step adds the contrastive-denoising queries, matches each prediction set to your
boxes under the Hungarian assignment, and sums varifocal, L1, and GIoU terms over every decoder layer
and the encoder's proposals. That release's configuration file sets the freezing, the AdamW groups,
the RT-DETRv2 warm-up, and clipping at 0.1, and a moving average of the weights is what the run leaves
behind. Boxes are normalized centers and sizes; augmentation is yours.

```swift
let net = try NFKMLXRTDetr.network(variant: .r18vd, classCount: 3, weightsURL: releasedWeights)
try NFKMLXRTDetr.fineTune(net, variant: .r18vd, examples: { step in
    (images: myBatches[step].images,        // [batch, 640, 640, 3] in 0…1
     targets: myBatches[step].targets)      // [NFKMLXRTDetrTarget], classes and (cx, cy, w, h) per image
}, steps: 3000)

try NFKMLXWeights.save(net, to: tuned)
let detector = try NFKMLXRTDetr.backend(variant: .r18vd, weightsURL: tuned, labels: ["cat", "dog", "fox"])
```

`variant:` names the release the network came from; RT-DETR and RT-DETRv2 share each size's geometry
and differ in their recipes. `trainable: .decoder` freezes the backbone and the hybrid encoder.

### Adapting a language model to your own text

Granite 4.0-H is a decoder with no small head to retrain, so LoRA is the recipe. Only the attention
query and value projections are adapted; the Mamba layers, the embeddings, and the feed-forward stay
frozen. The objective is causal language-model teacher forcing: each position predicts the next token.

```swift
let config = try NFKMLXGraniteHybrid.configuration(fromDirectory: releaseDirectory)
let net = try NFKMLXGraniteHybrid.network(weightsURL: releaseWeights, configuration: config)
try NFKMLXGraniteHybrid.fineTune(net, examples: { step in myTokenizedText[step % myTokenizedText.count] },
                                 rank: 8, steps: 500)

try NFKMLXLoRA.merge(into: net)
try NFKMLXWeights.save(net, to: tuned)                       // reloads through network(weightsURL:)
```

Each example is one token sequence (the consumer's own text as ids). After `merge` the file carries no
adapter keys, so `NFKMLXGraniteHybrid.network(weightsURL:configuration:)` reads it back.

Nemotron Nano 2 uses the identical recipe through `NFKMLXNemotronH` — `configuration(fromDirectory:)`,
`network(weightsURL:configuration:)`, `fineTune`, and `NFKMLXNemotronObjective` — with the same LoRA
target (the attention query and value projections, its Mamba layers and feed-forwards frozen). Swap the
type name and the same four calls apply.

### Adapting a Qwen, Qwen3.5, or Gemma 3 decoder to your own conversations

The dense decoder (`NFKMLXLanguage`: Qwen3, Qwen2.5, Llama, Mistral), the Qwen3.5 hybrid
(`NFKMLXHybridLanguage`), and Gemma 3 (`NFKMLXGemma3Language`) take one recipe at 4B and under. Each
example is a token sequence and the count of its leading prompt tokens. The prompt is context and is
not scored, as transformers' `labels=-100` leaves it; a count of 0 scores the whole sequence. LoRA
adapts the attention query and value projections, PEFT's default for these architectures; the hybrid
also adapts its recurrence's input and output projections.

```swift
let net = try NFKMLXLanguage.network(directoryURL: releaseDirectory)       // float32, what LoRA adapts
let tokenizer = NFKMLXLanguage.tokenizer(directoryURL: releaseDirectory)!
let examples = myConversations.map { turn -> (tokens: MLXArray, promptLength: Int) in
    let prompt = tokenizer.encode(turn.prompt).map(\.int32Value)       // rendered through the chat template
    let reply = tokenizer.encode(turn.reply).map(\.int32Value)
    return (MLXArray(prompt + reply), prompt.count)
}
try NFKMLXLanguage.fineTune(net, examples: { examples[$0 % examples.count] }, rank: 8, steps: 500)

try NFKMLXLoRA.merge(into: net)
let chat = try NFKMLXLanguage.backend(network: net, directoryURL: releaseDirectory)
try NFKMLXWeights.save(net, to: tuned)                     // reloads through network(weightsURL:configuration:)
```

The hybrid takes the same calls on `NFKMLXHybridLanguage`, and reads its tokenizer through
`NFKMLXLanguage.tokenizer(directoryURL:)`. Gemma 3 builds its tokens with
`NFKMLXGemma3Model.chatTokens(messages:)`, trains through `NFKMLXGemma3Language.fineTune`, and serves
the adapted decoder through `NFKMLXGemma3.backend(model:)` over
`NFKMLXGemma3.model(decoder:directoryURL:)`. `precision: .bfloat16` computes the passes in bfloat16 and
is off by default.

### Training an EAGLE-3 draft for your decoder

An EAGLE-3 draft proposes a dense decoder's next tokens from that decoder's own hidden states.
`NFKMLXEagle3Draft.fineTune` trains one against its target with speculators' recipe: each step runs the
target over an example, and the draft unrolls three chained proposals over it, scored against the
target's own next-token distribution. An example is a prompt's ids followed by a reply and the count of
the prompt's tokens, which are not scored. Replies the target generated itself teach the draft what the
target says. The target and the embedding it shares stay frozen.

```swift
let target = try NFKMLXLanguage.network(directoryURL: releaseDirectory)
var draft = try NFKMLXEagle3Draft.load(directoryURL: draftRelease, precision: .float32, target: target)
// or a new draft: the tokens the examples use most become its vocabulary
draft = try NFKMLXEagle3Draft.network(configurationJSON: draftConfigJSON, target: target,
                                      draftVocabulary: NFKMLXEagle3Draft.draftVocabulary(tokenCounts: counts, size: 32_000))
try NFKMLXEagle3Draft.fineTune(draft, target: target, examples: { examples[$0 % examples.count] }, steps: 2_000)
try draft.save(to: tunedDraft)              // a release that draftDirectoryURL: and the draft load option read
```

The optimizer is the reference's: Muon over the draft's matrices and AdamW over its norms at 1e-3, with
a linear warm-up over the first hundredth of the steps and a linear decay to zero.

A P-EAGLE draft (a release with `ptd_token_id` or `mask_token_id`) trains through the same call on
speculators' parallel objective: each step samples anchors at shrinking rates for up to eight depths, and
each deeper position reads the parallel-drafting token beside the trained `mask_hidden`.
`parallelObjective: NFKMLXPEagleObjective(depths:)` sets the depths.

### Adapting a decision model to your own decisions

Laya's own README says the base checkpoints are near chance on a new decision task and that the
capability comes from fine-tuning on that task's examples. An example is a state, the question, and the
right answer; the objective is the reference's strictly proper scoring rule (`rl_common.proper_reward`:
log plus half the spherical score, minus the ranked probability score for an ordinal question), so
honest probabilities are the only way to lower it. The head alone trains by default, which a device
holds comfortably; `.all` trains the encoder too.

```swift
let laya = try NFKMLXLaya.laya(directoryURL: releaseDirectory)
let department = NFKDecisionQuestion.choiceQuestion(withInstructions: "Which team?", options: ["billing", "technical"])
let examples = [
    NFKMLXLayaExample(state: "My invoice is wrong.", question: department, label: 0),
    NFKMLXLayaExample(state: "The app crashes on launch.", question: department, label: 1),
    NFKMLXLayaExample(state: "I need this today.", question: .noulQuestion(withInstructions: "Urgent?"), holds: true),
]
let history = try laya.fineTune(examples: examples, steps: 200, learningRate: 1e-4, trainable: .head)
try NFKMLXWeights.save(laya.net, to: tunedURL)

// The fine-tuned file reloads through the factory, from Swift or Objective-C.
let tuned = try NFKMLXLaya.laya(directoryURL: releaseDirectory, weightsURL: tunedURL)
```

```objc
NFKMLXLaya *tuned = [NFKMLXLaya layaWithDirectoryURL:releaseDirectory weightsURL:tunedURL error:&error];
```

### Adapting a decision model to your own conversations

The reference trains a conversation as its prefixes, so the model learns to judge the outcome early:
each prefix is the context plus the turns so far under `conversation`, cut from the left so the newest
turns survive, and a longer conversation is sampled evenly down to the release's `max_prefixes` (6).
Every prefix asks the same noul, and its target is a TD(λ) blend of the outcome and the model's own
prediction on the next prefix; λ = 1, the release's setting, trains every prefix toward the outcome.

```swift
let resolved = NFKDecisionQuestion.noulQuestion(withInstructions: "The problem will be resolved by the end of the conversation.")
let episodes = [
    NFKMLXLayaEpisode(context: ["account": 88213, "channel": "chat"],
                      turns: [["role": "customer", "text": "My payouts keep failing."],
                              ["role": "agent", "text": "Escalating to payments now."]],
                      question: resolved, holds: true),
]
let history = try laya.fineTune(episodes: episodes, steps: 200, learningRate: 1e-4, lambda: 1)
laya.prefixes(of: episodes[0]).map(\.length)      // [1, 2]: the prompts each prefix builds
```

The prefix builder and the TD targets are measured against the release's own `rl_common`: an
eight-turn episode samples to prefixes `[1, 2, 4, 5, 7, 8]`, each token for token, and the targets at
λ = 1 and λ = 0.5 match.

### Adapting the community Jev reproductions

open-jev-deberta trains its head, or the encoder too, on labeled states with the release's objective,
cross-entropy plus the Brier score. One state carries any number of questions, and each label indexes
the right option:

```swift
let model = try NFKMLXOpenJevDeBERTa.openJev(directoryURL: releaseDirectory)
let examples = [
    NFKMLXOpenJevDeBERTaExample(state: "Charged twice, refund me.", questions: [team, refund], labels: [0, 1]),
    NFKMLXOpenJevDeBERTaExample(state: "The app crashes.", question: team, label: 1),
]
try model.fineTune(examples: examples, steps: 200, trainable: .head, batchSize: 8)   // .all: the encoder too, at 3e-5
try NFKMLXWeights.save(model.net, to: tunedURL)
let tuned = try NFKMLXOpenJevDeBERTa.openJev(directoryURL: releaseDirectory, weightsURL: tunedURL)
```

Open-Jev trains its LoRA adapter and head at the release's rates, the base frozen, and saves in the
release's own `checkpoint` layout, so the same factory reloads it over the same base:

```swift
let release = try NFKMLXOpenJev.download(variant: .twoB, revision: nil, cacheDirectoryURL: nil)
let model = try NFKMLXOpenJev.openJev(checkpointDirectoryURL: release.checkpointDirectoryURL,
                                      baseDirectoryURL: release.baseDirectoryURL, precision: .float32)
try model.fineTune(examples: [NFKMLXOpenJevExample(state: record, question: intent, label: 0),
                              NFKMLXOpenJevExample(state: record, question: refund, holds: true)],
                   steps: 100, batchSize: 4)
try model.save(to: tunedDirectory)          // adapter/, head.safetensors, model.json, temperature.json
let tuned = try NFKMLXOpenJev.openJev(checkpointDirectoryURL: tunedDirectory, baseDirectoryURL: release.baseDirectoryURL)
```

Both objectives are measured against the reference training code: open-jev-deberta's `decision_loss`
on a padded batch at Brier weights 1 and 0.5, and Open-Jev's per-record loss on each of the 2B record's
questions. Both recipes use PyTorch's AdamW with the releases' two learning rates. open-jev-deberta
follows its release's schedule, a warm-up over the first 6% of the run then a linear decay to zero,
unless `learningRateSchedule:` names another; Open-Jev's release trains at a constant rate. The
temperature is not refitted by a fine-tune.

### Adapting pplx-decider to your own decisions

pplx-decider trains a LoRA adapter over its text model's attention and recurrence projections and its
readout, the backbone frozen, on target distributions over each question's options: the distillation the
model card describes for the Flash release. One request carries any number of questions:

```swift
let model = try NFKMLXPplxDecider.decider(directoryURL: releaseDirectory, precision: .float32)
let examples = [
    NFKMLXPplxDeciderExample(state: "Charged twice, refund me.", questions: [team, refund], labels: [0, 1]),
    NFKMLXPplxDeciderExample(state: "The app crashes.", questions: [team], targets: [[0.1, 0.9]]),
]
try model.fineTune(examples: examples, steps: 200, batchSize: 4)
try model.saveAdapter(to: tunedDirectory)   // adapter_model.safetensors, adapter_config.json, readout.safetensors
let tuned = try NFKMLXPplxDecider.decider(directoryURL: releaseDirectory, adapterDirectoryURL: tunedDirectory,
                                          precision: .checkpoint)
```

The release publishes no training code, so the objective is the cross-entropy against each target,
measured against PyTorch's on the reference's own logits; the defaults (rank 8, AdamW at 5e-5 for the
adapter and 1e-4 for the readout) are Open-Jev's on the same decoder. A fine-tune needs the Flash release
at float32, about 18 GB; the 27B does not fit at float32 here. The temperature is not refitted.

### Adapting a translator to your own sentence pairs

The three translators share one recipe: LoRA on the decoder's query and value projections, the encoder
frozen, teacher forcing as the objective. The release's tokenizers produce each pair's ids:

```swift
let net = try NFKMLXMarian.network(directoryURL: releaseDir)   // the release's config.json and weights
let release = try NFKMLXMarian.translator(net: net, directoryURL: releaseDir)
try NFKMLXMarian.fineTune(net, examples: { step in
    let pair = myPairs[step % myPairs.count]
    return (source: MLXArray(release.sourceIds(for: pair.source, target: nil).map { Int32($0) }),
            target: MLXArray((release.targetTokenizer.encode(pair.target, dummyPrefix: nil) + [0]).map { Int32($0) }))
}, rank: 8, steps: 500)

try NFKMLXLoRA.merge(into: net)
try NFKMLXWeights.save(net, to: tunedDir.appendingPathComponent("model.safetensors"))
let tuned = try NFKMLXMarian.translator(
    net: try NFKMLXMarian.network(directoryURL: tunedDir, configuration: net.configuration), directoryURL: releaseDir)
```

A tuned directory holds the weights alone, so the release's geometry comes along with it as
`net.configuration`.

`NFKMLXM2M100.fineTune`, `NFKMLXNLLB.fineTune`, and `NFKMLXMADLAD.fineTune` take the same shape (M2M-100's
target ids lead with the `__xx__` marker, NLLB's with the `xxx_Xxxx` code; MADLAD adapts a float32 load). `NFKMLXTranslateGemma.fineTune` adapts the Gemma 3
decoder on (prompt ids, model-turn ids) pairs from `promptTokens(text:sourceCode:targetCode:)`, the prompt
positions masked in the loss.

### Adapting an image or video tokenizer to your own footage

NVIDIA post-trains the Cosmos Tokenizers to new domains, and the recipe fits a device: the network is
about 80M parameters and trains on crops. The objective is the reference's post-training one, a mean
absolute pixel error plus 0.1 times a VGG-16 perceptual term, so it needs the VGG-16 ImageNet weights
(`timm/vgg16.tv_in1k`, `model.safetensors`):

```swift
let net = try NFKMLXCosmosTokenizer.network(variant: .continuousVideo8x8x8, weightsURL: autoencoderJIT)
let objective = try NFKMLXCosmosTokenizerObjective(vggWeightsURL: vggWeights)

try NFKMLXCosmosTokenizer.fineTune(net, examples: { step in
    myClips[step % myClips.count]          // [1, 17, 256, 256, 3] in [-1, 1]
}, trainable: .decoder, objective: objective, steps: 1_000)

try NFKMLXWeights.save(net, to: tuned)
let backend = try NFKMLXCosmosTokenizer.backend(variant: .continuousVideo8x8x8, weightsURL: tuned)
```

`.decoder` keeps the encoder, and so every latent and token, exactly as released, which is what a world
model trained on the released latents needs; `.everything` trains the whole network as the reference's
post-training does. The optimizer defaults to the reference's AdamW (1e-4, betas 0.5 and 0.999, weight
decay 0.01) and its 5,000-step linear warm-up; pass `learningRateSchedule: .constant` to hold the rate.

### Teaching Gemma 2 your own text

Gemma 2 trains LoRA adapters on the attention of its decoder, by the Gemma cookbook's notebook. An example is a
prompt and its reply, a conversation that ends in a reply, or plain text.

```swift
let net = try NFKMLXGemma2.network(directoryURL: gemma2Release, precision: .checkpoint)
let reader = try NFKMLXGemma2ExampleReader(net: net, directoryURL: gemma2Release)
let examples = try mySet.map { try reader.example(prompt: $0.question, reply: $0.answer) }

try NFKMLXGemma2.fineTune(net, examples: { examples[$0 % examples.count] }, steps: 500, precision: .bfloat16)
try NFKMLXGemma2.saveAdapters(of: net, toDirectoryURL: tuned, baseModel: NFKMLXGemma2.repository)
let adapter = tuned.appendingPathComponent("adapter_model.safetensors")
let assistant = try NFKMLXGemma2.backend(directoryURL: gemma2Release, precision: .checkpoint,
                                         adapters: [(url: adapter, strength: 1)])
```

From Objective-C, one call loads the release, trains, and writes the adapter, which the registry loads beside the
release:

<!-- objc-check: given NSArray<NSString *> *questions; NSArray<NSString *> *answers; NSURL *tunedDirectory; -->
```objc
NFKMLXGemma2FineTuneOptions *options = [[NFKMLXGemma2FineTuneOptions alloc] init];
options.steps = 500;
options.trainsInHalfPrecision = YES;
options.baseModel = NFKMLXGemma2.repository;
NSArray<NSNumber *> *losses = [NFKMLXGemma2FineTuning fineTuneWithDirectoryURL:releaseDirectory
                                                                      prompts:questions
                                                                        texts:answers
                                                                      options:options
                                                           outputDirectoryURL:tunedDirectory
                                                                        error:&error];
NSString *adapter = [tunedDirectory URLByAppendingPathComponent:@"adapter_model.safetensors"].path;
id<NFKInferenceBackend> tuned = [NFKMLXModelRegistry backendNamed:@"gemma-2-2b-it"
                                                      weightsURL:releaseDirectory
                                                         options:@{ NFKModelLoadOptionAdapters:
                                                                        @[ @{ NFKModelAdapterPath: adapter } ] }
                                                           error:&error];
```

- `reader.example(text:)`, or nil `prompts` in Objective-C, learns plain text with every token scored, as the
  notebook does. `NFKInputPrompt` asks the result for a continuation. A reply is scored alone, its prompt unscored.
- `.checkpoint` weights and `.bfloat16` passes hold the 2B in 5.2 GB, where float32 takes 10.5. The adapters keep a
  float32 copy.
- `NFKMLXLoRA.merge(into:)`, then `NFKMLXGemma2.save(_:toDirectoryURL:release:)` (`mergesAdapters` in Objective-C),
  writes a release directory instead of an adapter.

### Teaching SmolVLM2 your own images and questions

SmolVLM2 fine-tunes by the notebook its authors publish: LoRA at rank 8 on every projection of the decoder and
on the image tower's queries, keys, and values. The model builds an example from an image, a question, and the
answer to teach, through the release's own tiling, chat template, and tokenizer.

```swift
let model = try NFKMLXSmolVLM.load(directoryURL: smolVLMRelease)               // float32
let examples = try mySet.map { try model.trainingExample(image: $0.photo, question: $0.question, answer: $0.answer) }

try NFKMLXSmolVLM.fineTune(model.network, examples: { examples[$0 % examples.count] }, steps: 500,
                           accumulationSteps: NFKMLXSmolVLM.referenceAccumulationSteps)
try NFKMLXLoRA.merge(into: model.network)
try NFKMLXSmolVLM.save(model.network, toDirectoryURL: tuned, release: smolVLMRelease)
let backend = try NFKMLXSmolVLM.backend(directoryURL: tuned)
```

`save` writes a release directory: the weights under the release's tensor names beside its configuration,
tokenizer, and processor files. From Objective-C, one call loads the release, trains, merges, and writes that
directory:

<!-- objc-check: given NSArray *photos; NSArray<NSString *> *questions; NSArray<NSString *> *answers; NSURL *tunedDirectory; -->
```objc
NFKMLXSmolVLMFineTuneOptions *options = [[NFKMLXSmolVLMFineTuneOptions alloc] init];
options.steps = 500;
options.accumulationSteps = NFKMLXSmolVLM.referenceAccumulationSteps;
NSArray<NSNumber *> *losses = [NFKMLXSmolVLMFineTuning fineTuneWithDirectoryURL:releaseDirectory
                                                                         images:photos
                                                                      questions:questions
                                                                        answers:answers
                                                                        options:options
                                                             outputDirectoryURL:tunedDirectory
                                                                          error:&error];
id<NFKInferenceBackend> tuned = [NFKMLXSmolVLM backendWithDirectoryURL:tunedDirectory error:&error];
```

- `trainable: .decoderLoRA()` leaves the image tower alone, so a step holds none of its activations.
  `.connectorAndDecoder` trains every weight past the image tower, the notebook's run without LoRA.
- Every token of the conversation is scored except the image tokens, the question among them, as the
  notebook's collator does. An example's `labels` are yours to change: set a position to
  `NFKMLXCausalLanguageObjective.ignoredLabel` to leave it out.
- The rate warms up over 50 updates and falls to zero at the last one. A run shorter than that needs its own
  `learningRateSchedule` (`warmupSteps` in Objective-C).
- Each layer is recomputed in the backward pass, so a step holds one layer's activations at a time.

### Teaching Qwen3-VL your own images and conversations

Qwen3-VL's 2B and 4B fine-tune by the training code their authors publish: LoRA on the decoder's query, key,
value, and output projections, the image tower frozen. The model builds an example from an image, a question,
and the answer to teach, or from a whole conversation.

```swift
let model = try NFKMLXQwen3VL.model(directoryURL: qwen3VLRelease, precision: .checkpoint, residency: .resident)
let examples = try mySet.map { try model.trainingExample(image: $0.photo, question: $0.question, answer: $0.answer) }

try NFKMLXQwen3VL.fineTune(model.network, examples: { examples[$0 % examples.count] }, steps: 500,
                           accumulationSteps: NFKMLXQwen3VL.referenceAccumulationSteps, precision: .bfloat16)
try NFKMLXQwen3VL.saveAdapters(of: model.network, toDirectoryURL: tuned, baseModel: "Qwen/Qwen3-VL-2B-Instruct")

let adapter = [NFKModelAdapterPath: tuned.appendingPathComponent("adapter_model.safetensors").path, NFKModelAdapterStrength: 1]
let backend = try NFKMLXModelRegistry.backend(named: NFKMLXQwen3VL.modelName, weightsURL: qwen3VLRelease,
                                              options: [NFKModelLoadOptionAdapters: [adapter]])
```

`saveAdapters` writes what PEFT writes, a few megabytes that load beside the release and that PEFT loads over
the published model. From Objective-C, one call loads the release, trains, and writes that directory:

<!-- objc-check: given NSArray *photos; NSArray<NSString *> *questions; NSArray<NSString *> *answers; NSURL *tunedDirectory; -->
```objc
NFKMLXQwen3VLFineTuneOptions *options = [[NFKMLXQwen3VLFineTuneOptions alloc] init];
options.steps = 500;
options.accumulationSteps = NFKMLXQwen3VL.referenceAccumulationSteps;
options.trainsInHalfPrecision = YES;
options.baseModel = @"Qwen/Qwen3-VL-2B-Instruct";
NSArray<NSNumber *> *losses = [NFKMLXQwen3VLFineTuning fineTuneWithDirectoryURL:releaseDirectory
                                                                         images:photos
                                                                      questions:questions
                                                                        answers:answers
                                                                        options:options
                                                             outputDirectoryURL:tunedDirectory
                                                                          error:&error];
NSString *file = [tunedDirectory URLByAppendingPathComponent:@"adapter_model.safetensors"].path;
NSDictionary *adapter = @{ NFKModelAdapterPath: file, NFKModelAdapterStrength: @1 };
NSDictionary *loadOptions = @{ NFKModelLoadOptionAdapters: @[ adapter ] };
id<NFKInferenceBackend> tuned = [NFKMLXModelRegistry backendNamed:NFKMLXQwen3VL.modelName
                                                       weightsURL:releaseDirectory
                                                          options:loadOptions
                                                            error:&error];
```

- Every assistant turn is scored through its end; the questions and the images are not.
- To write a release directory instead, merge and save: `NFKMLXLoRA.merge(into:)`, then
  `save(_:toDirectoryURL:release:)` (`mergesAdapters` in Objective-C).
- `trainable: .mergerAndDecoder` trains every weight of the image merger and the decoder, and needs memory for
  their gradients and optimizer state. Load the release at float32 for it.
- `maximumPixels` bounds an example's image, 451,584 pixels by default, which is 441 tokens. Inference reads a
  larger image at the release's own bound.
- The rate, 1e-5, is the authors' script for the 4B, which trains without LoRA. They publish no LoRA rate, so
  treat it as a starting point.

### Teaching Sa2VA your own referring segmentation

Sa2VA's authors fine-tune it with LoRA on the language model while training the `[SEG]` bridge and SAM's
mask decoder, scoring the answer text and each mask together. An example is an image, a turn in the
release's template whose answer carries one `[SEG]` per object, the labels with the prompt masked, and
one mask per `[SEG]`:

```swift
let net = try NFKMLXSa2VA.network(directoryURL: sa2vaRelease)                  // float32
let tokenizer = NFKMLXSa2VA.tokenizer(inDirectory: sa2vaRelease)!
let examples = try myPhotos.map { photo, request, mask in                        // CGImage, String, [1, H, W]
    let tiles = try NFKMLXSa2VAProcessor.dynamicTiles(photo, side: net.configuration.imageSize)
    let prompt = NFKMLXSa2VAProcessor.promptText("<image>" + request, imageTokens: tiles.count * net.configuration.tokensPerTile,
                                                 template: net.configuration.template)
    let promptIds = tokenizer.encode(prompt).map(\.int32Value)
    let answerIds = tokenizer.encode("Sure, [SEG].<|im_end|>").map(\.int32Value)
    return NFKMLXSa2VAExample(pixelValues: NFKMLXSa2VAProcessor.tilePixels(tiles, side: net.configuration.imageSize),
                              inputIds: MLXArray(promptIds + answerIds),
                              labels: MLXArray([Int32](repeating: -100, count: promptIds.count) + answerIds),
                              groundingImage: try NFKMLXSa2VAProcessor.groundingPixels(photo).transposed(0, 2, 3, 1),
                              masks: mask)
}
try NFKMLXSa2VA.fineTune(net, examples: { examples[$0 % examples.count] }, steps: 2_000)

try NFKMLXLoRA.merge(into: net)
try NFKMLXSa2VA.save(net, toDirectoryURL: tuned, release: sa2vaRelease)
let backend = try NFKMLXSa2VA.backend(directoryURL: tuned)
```

The defaults are the authors' (LoRA rank 128, AdamW at 4e-5 with weight decay 0.05, a 5% warm-up then a
cosine to zero); a smaller `rank` fits a smaller device. A Qwen-VL release builds its example through
`NFKMLXSa2VAQwenNet.imageProcessor` and passes the patch grid as `grid`; the LLaVA release uses
`NFKMLXSa2VALLaVA.pixelValues`. Both fine-tune through their own `fineTune` overloads.

### Adapting Florence-2 to your own task

Florence-2 answers a task prompt about an image. LoRA on its text decoder teaches it a new answer
format or domain from a few hundred examples; the objective is the release's own training loss:

```swift
let net = try NFKMLXFlorence2.network(directoryURL: florenceRelease)
let tokenizer = NFKMLXFlorence2Processor.tokenizer(inDirectory: florenceRelease)!
let prompt = NFKMLXFlorence2Processor.encodePrompt(NFKMLXFlorence2Processor.expandPrompt("<CAPTION>"),
                                                   tokenizer: tokenizer, eosTokenId: 2).reshaped([-1])
let examples = try myPhotos.map { image, caption in
    (try NFKMLXFlorence2Processor.pixelValues(image), prompt,
     NFKMLXFlorence2Processor.encodePrompt(caption, tokenizer: tokenizer, eosTokenId: 2).reshaped([-1]))
}
try NFKMLXFlorence2.fineTune(net, examples: { examples[$0 % examples.count] }, steps: 1_000)

try NFKMLXLoRA.merge(into: net)
try NFKMLXFlorence2.save(net, toDirectoryURL: tuned, release: florenceRelease)
let backend = try NFKMLXFlorence2.backend(directoryURL: tuned)
```

The adapters sit on the decoder's query and value projections (rank 8); `rank: nil` trains the whole
language model with the image tower frozen. Microsoft publishes no fine-tuning script, so the optimizer is
the translators' default (AdamW at 1e-4, clip 1).

### Retargeting a table detector to your own document classes

Table Transformer is a DETR detector; its authors train it with DETR's set objective, which assigns each
labeled box its query before scoring the class and the box. A new class set replaces the class head and
keeps everything else:

```swift
let net = try NFKMLXTableTransformer.network(directoryURL: tatrRelease, labels: ["table", "figure", "chart"])

// Each page: its pixels and an [N, 5] array of [class, cx, cy, w, h] rows, the box normalized to 0...1.
let pages = try myPages.map { image, boxes in
    (try NFKMLXTableTransformerProcessor.pixelValues(image, sizing: .release(at: tatrRelease)), boxes)
}
try NFKMLXTableTransformer.fineTune(net, examples: { pages[$0 % pages.count] }, steps: 2_000,
                                    stepsPerEpoch: pages.count)

try NFKMLXTableTransformer.save(net, toDirectoryURL: tuned, release: tatrRelease)
let backend = try NFKMLXTableTransformer.backend(directoryURL: tuned)     // detects "table", "figure", "chart"
```

The default trains what the reference trains (the transformer, the heads, and the backbone's last three
stages) with its AdamW, its gradient clip at 0.1, and its 0.9-per-epoch decay; `trainable: .heads`
trains the class and box heads alone.

### Adapting a handwriting reader to your own writing

TrOCR's authors fine-tuned every release the same way: all the weights, teacher-forced on transcribed
lines. The recipe runs on the device, from any release directory:

```swift
let net = try NFKMLXTrOCR.network(directoryURL: trocrRelease)
let tokenizer = NFKMLXTrOCRProcessor.tokenizer(inDirectory: trocrRelease)!
let lines = try myLines.map { image, text in                      // CGImage, its transcription
    (try NFKMLXTrOCRProcessor.pixelValues(image), NFKMLXTrOCRProcessor.targetIds(for: text, tokenizer: tokenizer, endToken: 2))
}
try NFKMLXTrOCR.fineTune(net, examples: { lines[$0 % lines.count] }, steps: 3_000)

try NFKMLXTrOCR.save(net, toDirectoryURL: tuned, release: trocrRelease)
let backend = try NFKMLXTrOCR.backend(directoryURL: tuned)
```

The small releases resize with a bicubic filter: pass `bicubic: true` to `pixelValues` for them, as the
backend does when the release's `preprocessor_config.json` names it. The optimizer is the reference's
(Adam with decoupled weight decay 1e-4 at 2e-5, a 500-update warm-up, then an inverse-square-root
decay); `trainable: .decoder` freezes the image encoder for a lighter run.

### Teaching optical flow the motion in your own footage

RAFT trains on frame pairs whose motion is known: rendered footage, where the renderer writes it, or a recording measured by
other means. `NFKMLXFlowField` holds the motion of each pixel of the first frame, and reads `.flo` files and KITTI's flow
pictures:

```swift
let net = try NFKMLXRAFT.network(weightsURL: releasedWeights, iterations: 12)
try NFKMLXRAFT.fineTune(net, examples: { step in
    let pair = myPairs[step % myPairs.count]
    return [try NFKMLXRAFT.trainingExample(frame0: pair.first, frame1: pair.second,
                                           flow: NFKMLXFlowField(contentsOf: pair.motion), seed: UInt64(step))]
}, stage: .sintel, steps: 1000)
try NFKMLXWeights.save(net, to: tuned)
let estimator = try NFKMLXRAFT.backend(weightsURL: tuned)
```

From Objective-C:

<!-- objc-check: given NSURL *raftWeights; NSURL *tunedRAFT; NSArray *firstFrames; NSArray *secondFrames; NSArray<NFKMLXFlowField *> *motions; -->
```objc
NFKMLXRAFTFineTuneOptions *flowOptions = [[NFKMLXRAFTFineTuneOptions alloc] init];
flowOptions.steps = 1000;
flowOptions.stage = NFKMLXRAFTStageSintel;
[NFKMLXRAFT fineTuneWithWeightsURL:raftWeights
                       firstFrames:firstFrames
                      secondFrames:secondFrames
                             flows:motions
                           options:flowOptions
                         outputURL:tunedRAFT
                             error:&error];
id<NFKInferenceBackend> flowEstimator = [NFKMLXRAFT backendWithWeightsURL:tunedRAFT error:&error];
```

- `.sintel` suits motion known at every pixel, and `.kitti` motion measured at some of them.
- A crop's sides are multiples of 8, 128 or more. Memory grows with the square of the crop's area.
- `trainable: .update` keeps the encoders as released and trains the recurrent part alone.

### Training a video classifier on your own clips

V-JEPA 2's authors classify video by training an attentive probe on the frozen encoder: a few attention
layers and a linear classifier over the encoder's tokens. The recipe is the same on a device. Start from
an encoder release, or from a classification release to reuse its trained pooler:

```swift
let net = try NFKMLXVJEPA2.network(directoryURL: vjepa2Release, labels: ["pour", "stir", "whisk"])

let clips = try myClips.map { frames, label in                   // [CGImage], class index
    (try NFKMLXVJEPA2Processor.clip(frames: frames, configuration: net.configuration), label)
}
try NFKMLXVJEPA2.fineTune(net, examples: { clips[$0 % clips.count] }, steps: 2_000)

try NFKMLXVJEPA2.save(net, toDirectoryURL: tuned)
let backend = try NFKMLXVJEPA2.backend(directoryURL: tuned)     // ranks "pour", "stir", "whisk"
```

`.probe` trains the pooler and the classifier and `.classifier` the classifier alone; the encoder stays
frozen in both. The optimizer is the reference's AdamW at 5e-3 with weight decay 0.01 on a cosine to
zero. The reference sweeps twenty rate and decay pairs and keeps the best on validation; pass
`learningRate:` and `weightDecay:` to run another. The saved directory loads through the Objective-C
`+[NFKMLXVJEPA2 backendWithDirectoryURL:error:]` as well.

### Teaching speech recognition your own vocabulary (Wav2Vec2, HuBERT, W2V-BERT)

A CTC recognizer spells its transcript one character a frame, so it adapts to a new alphabet by swapping
its head. Build the network with your characters, train on transcribed clips, and save:

```swift
let tokenizer = try NFKMLXWav2Vec2Tokenizer(characters: Array("abcdefghijklmnopqrstuvwxyz'").map(String.init))
let net = try NFKMLXWav2Vec2.network(directoryURL: release, vocabulary: tokenizer.characters)
try NFKMLXWav2Vec2.fineTune(net, examples: { step in
    (samples: myClips[step].samples16kHz, labels: tokenizer.labels(for: myClips[step].transcript))
}, steps: 2_000)

try NFKMLXWav2Vec2.save(net, tokenizer: tokenizer, toDirectoryURL: tuned)
let backend = try NFKMLXWav2Vec2.backend(directoryURL: tuned)    // Objective-C: backendWithDirectoryURL:error:
```

The recipe is transformers' `run_speech_recognition_ctc.py`: the convolutional feature encoder stays
frozen, SpecAugment masks spans of frames, and the loss is `ctc_loss`, with AdamW at 5e-5 on a linear
decay. `trainable: .head` trains the head alone over frozen features. W2V-BERT's recipe
(`NFKMLXWav2Vec2Bert.network(directoryURL:vocabulary:)`, `fineTune`, `save`) adds the output adapter
Hugging Face's recipe adds, a strided layer that halves the frame rate, and trains every parameter after a
500-step warm-up.

### Adapting a forecaster to your own series

TimesFM's authors fine-tune with LoRA: rank-4 adapters on every linear layer, the base frozen. Cut your
series into windows of context and the values that follow:

```swift
let net = try NFKMLXTimesFM.network(directoryURL: release)
try NFKMLXTimesFM.fineTune(net, windows: { _ in
    myWindows.shuffled().prefix(32).map { (context: $0.history, target: $0.next13) }
}, steps: 1_000)

try NFKMLXTimesFM.save(net, toDirectoryURL: tuned)             // folds the adapters into the weights
let forecaster = try NFKMLXTimesFM.timesFM(directoryURL: tuned) // Objective-C: timesFMWithDirectoryURL:error:
```

A context window works best as a whole number of 32-step patches with no padding, since padding enters the
normalization's statistics. Every target in a batch holds the same number of steps, at most 128. The loss
is the one transformers computes for this model; the optimizer is AdamW at 1e-4 with weight decay 0.01 on
a cosine to zero.

### Adapting Chronos-Bolt to your own series

Chronos-Bolt trains on windows cut from your series: a context, and up to 64 values that follow it. A NaN marks a missing
value:

```swift
let net = try NFKMLXChronos.network(weightsURL: releasedWeights)
net.dropout = NFKMLXSeq2SeqDropout(dropout: 0.1, attentionDropout: 0.1, activationDropout: 0.1)   // the release's rate
try NFKMLXChronos.fineTune(net, windows: { step in
    try (0 ..< 32).map { slot in
        let seed = UInt64(step * 32 + slot)
        return try NFKMLXChronos.trainingWindow(mySeries[Int(seed) % mySeries.count], seed: seed)
    }
}, steps: 1_000)
try NFKMLXWeights.save(net, to: tuned)
let forecaster = try NFKMLXChronos.chronos(weightsURL: tuned)
```

From Objective-C:

<!-- objc-check: given NSURL *chronosWeights; NSURL *tunedChronos; NSArray<NSArray<NSNumber *> *> *mySeries; -->
```objc
NFKMLXChronosFineTuneOptions *chronosOptions = [[NFKMLXChronosFineTuneOptions alloc] init];
chronosOptions.steps = 1000;
[NFKMLXChronos fineTuneWithWeightsURL:chronosWeights
                               series:mySeries
                              options:chronosOptions
                            outputURL:tunedChronos
                                error:&error];
NFKMLXChronos *tunedForecaster = [NFKMLXChronos chronosWithWeightsURL:tunedChronos error:&error];
```

- The network has 205 million parameters. Training all of them takes about four times the memory of loading it, and
  `trainable: .head` trains the output block alone.
- A window needs one value before the cut. Its target may be shorter than 64 values, and then weighs less.
- `NFKMLXTrainingEngine` runs the same recipe as `chronos-bolt-base/full`, with progress, checkpoints, and resuming. An
  item holds one series under `NFKMLXForecastKey.series` and no outputs.

### Teaching the pronunciation model a lexicon

`NFKMLXNeuralG2P` turns written words into phonemes and ships without a checkpoint. A lexicon in CMUdict's format, one word and its
phonemes on each line, trains one. For the FastSpeech2 voice the phoneme symbols are its `vocab.json` in the order of its ids:

```swift
let lexicon = try NFKMLXPronunciation.lexicon(contentsOf: lexiconURL)
let g2p = NFKMLXNeuralG2P(phonemeSymbols: symbols)
let sampler = NFKMLXBatchSampler(count: lexicon.count, batchSize: 128, seed: 0)
try NFKMLXNeuralG2P.fineTune(g2p, pronunciations: { sampler.indices(forStep: $0).map { lexicon[$0] } }, steps: 20_000)
try NFKMLXWeights.save(g2p.model, to: voiceDirectory.appendingPathComponent("g2p.safetensors"))
```

From Objective-C:

<!-- objc-check: given NSURL *lexiconFile; NSArray<NSString *> *voiceSymbols; NSURL *pronunciationFile; -->
```objc
NFKMLXNeuralG2PFineTuneOptions *lexiconOptions = [[NFKMLXNeuralG2PFineTuneOptions alloc] init];
[NFKMLXNeuralG2P fineTuneWithWeightsURL:nil
                             lexiconURL:lexiconFile
                         phonemeSymbols:voiceSymbols
                                options:lexiconOptions
                              outputURL:pronunciationFile
                                  error:&error];
```

- The first two symbols are the start and end tokens. The voice's `<blank>` and `<unk>` hold those places.
- Saved as `g2p.safetensors` in the voice's release directory, the file lets the voice read text.
- `NFKMLXTrainingEngine` runs the same recipe as `fastspeech2-voice/pronunciation`, given the voice's release directory. An
  item holds a word under `NFKInputPrompt` and its phonemes, separated by spaces, under `NFKOutputText`. A run continues from
  the directory's `g2p.safetensors` where there is one.

### Teaching the FastSpeech2 voice your own recordings

The FastSpeech2 voice trains on recordings whose phonemes are aligned. Each one brings its phonemes, how many frames each lasts
(a forced aligner measures them), and its pitch in hertz every 256 samples. The statistics directory holds `feats_stats.npz`,
`pitch_stats.npz`, and `energy_stats.npz` from `espnet/kan-bayashi_ljspeech_conformer_fastspeech2`, which the release normalizes
its targets with:

```swift
let net = try NFKMLXFastSpeech2.network(weightsURL: acousticURL)
net.dropout = .reference
let statistics = try NFKMLXFastSpeech2Statistics(directoryURL: statisticsDirectory)
let utterances = try myRecordings.map {
    try NFKMLXFastSpeech2.utterance(tokens: NFKMLXFastSpeech2.tokens(phonemes: $0.phonemes, vocabularyURL: vocabularyURL),
                                    durations: $0.durations, samples: $0.samples, pitch: $0.pitch, statistics: statistics)
}
let sampler = NFKMLXBatchSampler(count: utterances.count, batchSize: 8, seed: 0)
try NFKMLXFastSpeech2.fineTune(net, utterances: { sampler.indices(forStep: $0).map { utterances[$0] } }, steps: 10_000)
try NFKMLXWeights.save(net, to: tuned)
let voice = try NFKMLXVoice.voice(acousticURL: tuned, vocoderURL: vocoderURL, vocabularyURL: vocabularyURL)
```

From Objective-C:

<!-- objc-check: given NSURL *acousticWeights; NSURL *voiceVocabulary; NSURL *voiceStatistics; NSURL *tunedVoice; NFKAudioAsset *spokenClip; NSArray<NSNumber *> *spokenDurations; NSArray<NSNumber *> *spokenPitch; -->
```objc
NFKMLXFastSpeech2Recording *recording =
    [[NFKMLXFastSpeech2Recording alloc] initWithClip:spokenClip
                                            phonemes:@[ @"HH", @"AH0", @"L", @"OW1" ]
                                           durations:spokenDurations
                                               pitch:spokenPitch];
NFKMLXFastSpeech2FineTuneOptions *voiceOptions = [[NFKMLXFastSpeech2FineTuneOptions alloc] init];
voiceOptions.warmupSteps = 400;
[NFKMLXFastSpeech2 fineTuneWithAcousticURL:acousticWeights
                             vocabularyURL:voiceVocabulary
                    statisticsDirectoryURL:voiceStatistics
                                recordings:@[ recording ]
                                   options:voiceOptions
                                 outputURL:tunedVoice
                                     error:&error];
```

- The durations add up to `NFKMLXFastSpeech2.frameCount(sampleCount:)`. The last one is the closing silence, which has no
  phoneme of its own.
- The rate climbs for `warmupSteps` updates, 4,000 in the reference. A shorter run takes a shorter climb.
- The released postnet scales its signal by zero, so a fine-tune of the release cannot train the postnet's convolutions. The rest of the
  network learns the voice.

### Fine-tuning Stable Audio on your own sounds

stable-audio-tools fine-tunes Stable Audio Open with LoRA: rank-8 adapters on every linear layer of the
transformer and of its two seconds conditioners, the base and t5-base frozen. Each clip becomes an example
through the release's own front end, its latents drawn from the autoencoder's posterior and its
description encoded by t5-base:

```swift
let generator = try NFKMLXStableAudioGenerator.generator(directoryURL: release)
let examples = try myClips.map { try generator.trainingExample(waveform: $0.audio, prompt: $0.description) }
let net = try NFKMLXStableAudio.network(directoryURL: release)
try NFKMLXStableAudio.fineTune(net, examples: { _ in Array(examples.shuffled().prefix(4)) }, steps: 2_000)

// Folds the adapters into the weights and writes transformer/ and projection_model/; a copy of the
// release with these in place of its own loads through the same factories.
try NFKMLXStableAudio.save(net, toDirectoryURL: tunedRelease)
let backend = try NFKMLXStableAudioGenerator.backend(directoryURL: tunedRelease)  // Objective-C: backendWithDirectoryURL:error:
```

The objective is stable-audio-tools' v-diffusion: each clip's latents noised at a cosine-schedule level,
the transformer's v-prediction held to its target by the mean squared error over the clip's unpadded
frames, and one example in ten trained without its conditioning so guidance keeps its unconditional
branch. The optimizer is the release's: AdamW at 5e-5 with weight decay 1e-3 under `InverseLR`. A batch
holds examples of the same latent length, which `trainingExample` gives by padding each clip to the
release's 47.55-second window.

### Fine-tuning LTX-2.5 on your own clips

Lightricks' trainer fine-tunes the LTX-2 transformer with LoRA: rank-32 adapters on the query, key, value,
and output projections of all six attentions in every block, everything else frozen. Each clip becomes an
example through the release's own encoders: its frames through the video autoencoder, its soundtrack
through the trainer's log-mel front end and the audio autoencoder, and its caption through the text
encoder and the connectors. A 4-bit build loads and quantizes the 22B transformer one block at a time, so
the adapters train over the packed weights (QLoRA):

```swift
let generator = try NFKMLXLTX2Generator.generator(directoryURL: release, residency: .staged)
let examples = try myClips.map {
    try generator.trainingExample(video: $0.frames, frameRate: 24, audio: $0.soundtrack, sampleRate: 48_000,
                                  prompt: $0.caption)
}
let net = try NFKMLXLTX2Generator.network(directoryURL: release, variant: .ltx25Full, quantizationBits: 4)
try NFKMLXLTX2Generator.fineTune(net, examples: { _ in [examples.randomElement()!] }, steps: 2_000)

// The adapters are the whole run; the base stays as the release ships it.
try NFKMLXLTX2Generator.saveAdapters(of: net, to: adaptersURL)
let tuned = try NFKMLXLTX2Generator.generator(directoryURL: release, variant: .ltx25Full, residency: .staged)
try tuned.applyAdapters(at: adaptersURL)  // Objective-C: applyAdaptersAtURL:error:
```

The objective is the trainer's flow matching: each modality noised at a sigma from its stretched
shifted-logit-normal sampler, the velocity `noise − clean` held to its target by the mean squared error,
video and audio summed. The default is the trainer's text-to-video recipe (`t2v_lora.yaml`), where video and
audio draw their own sigmas; `NFKMLXLTX2Objective.textToVideo` shares one and conditions the first frame for
one clip in ten. The optimizer is the trainer's: AdamW at 1e-4 with the gradient norm clipped to 1, under a
linear decay to a tenth of the rate. A batch holds clips of the same latent grid and audio length. Each
block's activations are recomputed in the backward pass, as the trainer's recipes do, so a 4-bit step on the
22B transformer fits a 32 GB Mac: about 24.5 GB at its peak and 80 seconds for a 49-frame 512×320 clip.

### Fine-tuning LTX-Video on your own clips

Lightricks' LTX-Video-Trainer fine-tunes the LTX-Video 0.9.0 transformer with LoRA: rank-32 adapters on the
query, key, value, and output projections of both attentions in every block, everything else frozen. Each
clip becomes an example through the release's own stages: its frames through the autoencoder, a draw from the
posterior normalized by the stored latent statistics, and its caption through T5, padded to 256 tokens. The
2B transformer trains over its float32 release or over a 4-bit build that loads and quantizes it one block at
a time (QLoRA):

```swift
let generator = try NFKMLXLTXVideoGenerator.generator(directoryURL: release, residency: .staged)
let examples = try myClips.map { try generator.trainingExample(video: $0.frames, frameRate: 24, prompt: $0.caption) }
let net = try NFKMLXLTXVideoGenerator.network(directoryURL: release, quantizationBits: 4)
try NFKMLXLTXVideoGenerator.fineTune(net, examples: { _ in [examples.randomElement()!] }, steps: 1_500)

// The adapters are the whole run, written in the trainer's own layout; the base stays as the release ships it.
try NFKMLXLTXVideoGenerator.saveAdapters(of: net, to: adaptersURL)
let tuned = try NFKMLXLTXVideoGenerator.backend(directoryURL: release, residency: .staged,
                                                adapterURLs: [adaptersURL], strengths: [1])
```

The objective is the trainer's flow matching: each clip noised at a sigma from its shifted logit-normal
sampler, the transformer reading `round(1000·σ)` as its timestep, and the velocity `noise − clean` held to
its target by the mean squared error. One batch in ten keeps its first latent frame clean, at timestep zero
and out of the loss. The optimizer is the trainer's: AdamW at 2e-4 with the gradient norm clipped to 1, under
a linear decay to a tenth of the rate. A batch holds clips of the same latent grid. Each block's activations
are recomputed in the backward pass, as the trainer's low-memory recipe does. A file the trainer wrote loads
the same way, and `NFKMLXLTXTransformer.holdAdapters(at:strengths:in:)` holds one beside a transformer the
caller built.

### Fine-tuning FLUX 3 Image Klein on your own images

diffusers' DreamBooth LoRA trainer (`train_dreambooth_lora_flux3_klein.py`) fine-tunes the base release's
transformer: rank-4 adapters on the query, key, value, and output projections and both feed-forward
projections of every block, everything else frozen. The distilled release is a flow map and takes no
recipe. Each image becomes an example through the release's own stages: its pixels through the autoencoder
and the latent whitening, and its caption through the Qwen3-VL text encoder under the trainer's chat
template. A 4-bit build packs the transformer, so the adapters train over the packed weights (QLoRA):

```swift
let flux3 = try NFKMLXFlux3.flux3(directoryURL: baseRelease, residency: .staged)
let examples = try myImages.map { try flux3.trainingExample(image: $0.pixels, prompt: $0.caption) }
let net = try NFKMLXFlux3.network(directoryURL: baseRelease, quantizationBits: 4)
try NFKMLXFlux3.fineTune(net, examples: { _ in [examples.randomElement()!] }, steps: 500)

// The adapters are the whole run; the base stays as the release ships it.
try NFKMLXFlux3.saveAdapters(of: net, to: adaptersURL)
let tuned = try NFKMLXFlux3.backend(directoryURL: baseRelease, residency: .staged,
                                    adapterURLs: [adaptersURL], strengths: [1])
```

The objective is the trainer's flow matching: a sigma drawn by a uniform index into the scheduler's table at
shift 6.93, the transformer reading the sigma as its timestep, and the velocity `noise − clean` held to its
target by the mean squared error. The adapters start from a Gaussian down projection and a zero up projection.
The optimizer is the trainer's: AdamW at 1e-4 with weight decay 1e-4 and the gradient norm clipped to 1. Each
block's activations are recomputed in the backward pass. The saved file is the trainer's own layout, with its
adapter metadata, so a file the trainer wrote loads the same way.

### Fine-tuning Wan on your own clips

Wan-Video publishes no training code, so the Wan text-to-video transformer fine-tunes as a community
trainer does, chosen by a preset: `.finetrainers`, `.diffSynth`, or `.musubi`. Each preset carries its
trainer's noise-level draw, loss weight, adapted layers, rank and alpha, and optimizer, and saves the
adapters in the layout that trainer writes. A clip becomes an example through the release's autoencoder and
umT5, prepared as the preset's trainer prepares it:

```swift
let generator = try NFKMLXWanVideoGenerator.generator(directoryURL: release)
let examples = try myClips.map { try generator.trainingExample(video: $0.frames, prompt: $0.caption, preset: .diffSynth) }
let net = try NFKMLXWanVideoGenerator.network(directoryURL: release)
try NFKMLXWanVideoGenerator.fineTune(net, examples: { _ in [examples.randomElement()!] }, preset: .diffSynth,
                                     steps: 2_000)

try NFKMLXWanVideoGenerator.saveAdapters(of: net, to: adaptersURL, preset: .diffSynth)
try generator.addAdapter(at: adaptersURL, scale: 1)  // Objective-C: addAdapterAtURL:scale:error:
```

A Wan 2.2 A14B release trains one LoRA per expert, as DiffSynth-Studio's scripts do: each draws its noise
levels from its own side of the release's boundary, and an image-to-video example carries the condition
built from the clip's first frame. The 14B experts train over a packed base:

```swift
let preset = NFKMLXWanTrainingPreset.diffSynth(expert: .lowNoise, imageToVideo: true)
let i2vExamples = try myClips.map { try i2v.trainingExample(video: $0.frames, prompt: $0.caption, preset: preset) }
let lowNoise = try NFKMLXWanVideoGenerator.network(directoryURL: i2vRelease, expert: .lowNoise, quantizationBits: 4)
try NFKMLXWanVideoGenerator.fineTune(lowNoise, examples: { _ in [i2vExamples.randomElement()!] }, preset: preset,
                                     steps: 2_000)
try NFKMLXWanVideoGenerator.saveAdapters(of: lowNoise, to: lowNoiseURL, preset: preset)
try i2v.addAdapter(at: lowNoiseURL, scale: 1, expert: .lowNoise)
```

Wan 2.2 Animate 2 fine-tunes as DiffSynth-Studio trains it: LoRA on the blocks' self-attention, both of
the model's passes in one forward, the reference image's latent noised and learned with the clip's. The
generator turns a clip, its driving video, and the character's image into an example with its own
encoders:

```swift
let example = try animator.trainingExample(referenceImage: character, drivingVideo: motion, video: clip,
                                           prompt: appearance)
let animateNet = try NFKMLXWanAnimate.network(directoryURL: animateRelease, quantizationBits: 4)
try NFKMLXWanAnimate.fineTune(animateNet, examples: { _ in [example] }, steps: 1_000)
try NFKMLXWanAnimate.saveAdapters(of: animateNet, to: animateLoRAURL)
try animator.addAdapter(at: animateLoRAURL, scale: 1)
```

A Wan 2.2 Fun release trains on examples the generator builds from a clip and its conditions. An A14B
expert trains as DiffSynth-Studio's Fun scripts do; a 5B release as VideoX-Fun's `train_control_lora`
does:

```swift
let funExample = try fun.trainingExample(video: clipFrames, prompt: caption,
                                         conditions: NFKMLXWanFunConditions(controlVideo: poseFrames))
let funPreset = NFKMLXWanFunGenerator.referencePreset(variant: fun.variant, expert: .lowNoise)
let funNet = try NFKMLXWanFunGenerator.network(directoryURL: funRelease, expert: .lowNoise, quantizationBits: 4)
try NFKMLXWanFunGenerator.fineTune(funNet, examples: { _ in [funExample] }, preset: funPreset, steps: 1_000)
try NFKMLXWanFunGenerator.saveAdapters(of: funNet, to: funLoRAURL, preset: funPreset)
try fun.addAdapter(at: funLoRAURL, scale: 1, expert: .lowNoise)  // Objective-C: addAdapterAtURL:scale:expert:error:
```

Krea Realtime 14B trains as DiffSynth-Studio's Krea Realtime script trains it: the causal transformer as a Wan 2.1
transformer over whole clips (`NFKMLXKreaRealtimeGenerator.diffSynthPreset`), and the adapters load into the
streaming sampler:

```swift
let kreaClip = try krea.trainingExample(video: clipFrames, prompt: caption)
let kreaTuned = try NFKMLXKreaRealtimeGenerator.network(directoryURL: kreaRelease, quantizationBits: 4)
try NFKMLXKreaRealtimeGenerator.fineTune(kreaTuned, examples: { _ in [kreaClip] }, steps: 1_000)
try NFKMLXKreaRealtimeGenerator.saveAdapters(of: kreaTuned, to: kreaAdaptersURL)
try krea.addAdapter(at: kreaAdaptersURL, scale: 1)  // Objective-C: addAdapterAtURL:scale:error:
```

Every preset noises the clean latent to `(1 − σ)·clean + σ·noise` and holds the prediction to
`noise − clean` by the mean squared error. finetrainers draws σ from a logit-normal over the unshifted
table and samples the encoder's posterior; DiffSynth-Studio draws a uniform index over its shift-5 table
and weights the loss by a Gaussian over the timestep; musubi-tuner shifts a sigmoid-normal draw by 3. A
preset is a value, so a run can change its rank, targets, or sampler before training.

### Resuming, validating, and training in half precision

A checkpoint that names an optimizer-state file lets a suspended run continue where it stopped. A
validation observer scores held-out data in evaluation mode and can end the run. `precision:` runs the
forward and backward passes in half precision over float32 masters:

```swift
// The weights and the optimizer's state, written every 50 updates. A later run given the same
// checkpoint with `resumes` continues from both, at the update where this one stopped.
let checkpoint = NFKMLXTrainingCheckpoint(url: tuned, everySteps: 50,
                                          optimizerStateURL: optimizerState, resumes: true)

let net = try NFKMLXCosmosTokenizer.network(variant: .continuousVideo4x8x8, weightsURL: autoencoderJIT)
// Scores the held-out clip in evaluation mode every 50 updates; returning false ends the run.
var best = Float.infinity
let validation = NFKMLXTrainer.validating(net, every: 50, evaluate: { net in
    abs(net.decode(net.encode(heldOutClip)) - heldOutClip).mean().item(Float.self)
}, report: { _, score in
    best = min(best, score)
    return score <= best * 1.5
})
let objective = try NFKMLXCosmosTokenizerObjective(vggWeightsURL: vggWeights)
try NFKMLXCosmosTokenizer.fineTune(net, examples: { step in myClips[step % myClips.count] }, trainable: .decoder,
                                   objective: objective, steps: 1_000, precision: .bfloat16,
                                   checkpoint: checkpoint, observer: validation)

// After a suspension, a fresh network picks the run up at the update after its last checkpoint.
let resumedNet = try NFKMLXCosmosTokenizer.network(variant: .continuousVideo4x8x8, weightsURL: autoencoderJIT)
try NFKMLXCosmosTokenizer.fineTune(resumedNet, examples: { step in myClips[step % myClips.count] },
                                   trainable: .decoder, objective: objective, steps: 1_000,
                                   precision: .bfloat16, checkpoint: checkpoint)
```

An optimizer-state file needs an `NFKMLXResumableOptimizer`. Every recipe's reference optimizer is one.
A direct `NFKMLXTrainer.train` run takes `NFKMLXAdam` or `NFKMLXSGD`, because mlx-swift's `Adam`,
`AdamW`, and `SGD` keep their state where a checkpoint cannot read it. `.float16` adds PyTorch's dynamic
loss scaling. A half-precision run computes every operation of the forward in the half type, where a
PyTorch autocast chooses per operation, so it follows a PyTorch reference closely and not exactly.

### Training with a reference's dropout

The networks that carry a dropout switch ship with it off, so their fine-tunes are deterministic unless
the caller asks for the release's rates. The rates apply while training, frozen layers included, and never
at inference. All-In-One, the MarbleNet VAD, DeepLabV3, Silero VAD, and the PANNs tagger build their
references' dropout in and drop while they train.

```swift
let net = try NFKMLXMarian.network(directoryURL: releaseDir)
net.dropout = try NFKMLXSeq2SeqDropout(releaseDirectoryURL: releaseDir)   // the rates config.json declares

// LoRA's own dropout drops each adapter's input, as peft's `lora_dropout` does.
try NFKMLXLoRA.apply(to: net, rank: 4, alpha: 8, dropout: 0.05)
```

The Sa2VA and TimesFM recipes take LoRA's dropout as `loraDropout:`. `NFKMLXSeq2SeqDropout(releaseDirectoryURL:)`
also reads a Florence-2 release's `text_config` and a TrOCR release's `decoder`, for their networks'
`dropout`. SegFormer, DeBERTa-v2, and W2V-BERT carry their own: `NFKMLXSegFormerDropout.reference`, `NFKMLXDeBERTaV2Dropout(configURL:)`, and
`NFKMLXWav2Vec2BertDropout(configurationURL:)`. Laya's decision head (`headDropout`), SAM 3's detector and
Table Transformer (`dropout`), and the Sa2VA and Florence-2 vision towers (`visionDropPath`) carry a rate
of their own.

### Any model

The loop is model-agnostic. Supply the loss for a supervised model, and freeze what should not move:

```swift
net.freeze()                                 // frozen parameters cost no gradient and no optimizer
net.head.unfreeze()                          // state, which is what makes a large model trainable here

try NFKMLXTrainer.train(net, optimizer: AdamW(learningRate: 1e-4), steps: 200,
                        batch: { step in (inputs[step], targets[step]) },
                        loss: { model, input, target in (model(input) - target).abs().mean() },
                        clipGradientNorm: 1.0)
```

Notes:

- A run is multi-second. Call it off the render thread.
- `train` throws `NFKMLXError.trainingDiverged` if a step's loss stops being finite, before that step
  can overwrite a checkpoint with ruined weights.
- `train` throws `NFKMLXError.nothingToTrain` when every parameter is frozen, so a predicate that
  matched no layer reports itself rather than running a loss curve over an update that changes nothing.
- A frozen normalization stays in evaluation mode for the run, so a frozen `BatchNorm` backbone
  normalizes with the statistics it was released with and does not fold the training batches into
  them. A frozen dropout still drops, as it does under PyTorch's `model.train()`.
- A checkpoint without an optimizer-state file records the model's parameters alone, so a resumed
  `Adam` run starts its moment estimates at zero and takes its first updates several times too large.
  "Resuming, validating, and training in half precision" above records the optimizer's state as well.

### Fine-tuning TRELLIS on your own objects

TRELLIS trains its flows on the release's rectified-flow objective. The structure stage trains on device
from your images and meshes: the release's structure encoder turns each mesh's surface voxels into the
latent the flow learns to produce from the image. LoRA on the attention projections is the default.

```swift
let pipeline = try NFKMLXTrellisPipeline.image(directoryURL: releaseDirectory, encoderWeightsURL: dinov2URL)
let encoder = try NFKMLXTrellis.structureEncoder(weightsURL: releaseDirectory.appendingPathComponent("ckpts/ss_enc_conv3d_16l8_fp16.safetensors"))
let examples = try myObjects.map { object in
    NFKMLXTrellisStructureExample(
        condition: try pipeline.condition(prepared: pipeline.preparedImage(rgba: object.rgba, width: object.width,
                                                                          height: object.height)).condition,
        latent: NFKMLXTrellisTraining.structureLatent(of: object.mesh, encoder: encoder))
}
let flow = try NFKMLXTrellis.structureFlow(weightsURL: releaseDirectory.appendingPathComponent("ckpts/ss_flow_img_dit_L_16l8_fp16.safetensors"))
try NFKMLXTrellisTraining.fineTuneStructureFlow(flow, examples: examples, steps: 500)
try NFKMLXLoRA.merge(into: flow)
try NFKMLXWeights.save(flow, to: tunedFlowURL)
let tuned = try NFKMLXTrellisFactory.backend(directoryURL: releaseDirectory, encoderWeightsURL: dinov2URL,
                                             structureFlowWeightsURL: tunedFlowURL, latentFlowWeightsURL: nil,
                                             residency: .automatic)
```

The defaults are the release trainers': AdamW at 1e-4, the condition dropped to zeros one step in ten, times
drawn logit-normal around 1, and the gradient clipped to norm 1. `fineTuneLatentFlow` trains the
appearance stage the same way on structured latents, which the release's toolkit encodes offline from
rendered views. Both recipes recompute each transformer block in the backward pass
(`recomputesBlocksInBackward: true`, the default), so a LoRA step holds one block's attention at a time: on the
released structure flow it peaks within 7.8 GB and fits a 32 GB machine.

### Fine-tuning Hi3DGen on your own objects

Hi3DGen's flows train through the same recipes. Its structure and mesh decoders are TRELLIS-image-large's, so
TRELLIS-image-large's structure encoder makes each mesh's latent, and the pipeline makes each image's
condition from its normal map.

```swift
let hi3dgen = try NFKMLXHi3DGenPipeline(directoryURL: releaseDirectory, normalDirectoryURL: normalsDirectory,
                                        encoderWeightsURL: dinov2URL, birefnetWeightsURL: birefnetURL)
let encoder = try NFKMLXTrellis.structureEncoder(weightsURL: trellisDirectory.appendingPathComponent("ckpts/ss_enc_conv3d_16l8_fp16.safetensors"))
let examples = try myObjects.map { object in
    NFKMLXTrellisStructureExample(
        condition: try hi3dgen.condition(rgba: object.rgba, width: object.width, height: object.height).condition,
        latent: NFKMLXTrellisTraining.structureLatent(of: object.mesh, encoder: encoder))
}
let flow = try NFKMLXTrellis.structureFlow(weightsURL: releaseDirectory.appendingPathComponent("ckpts/ss_flow_normal_dit_L_16l8_fp16.safetensors"))
try NFKMLXTrellisTraining.fineTuneStructureFlow(flow, examples: examples, steps: 500)
try NFKMLXLoRA.merge(into: flow)
try NFKMLXWeights.save(flow, to: tunedFlowURL)
let tuned = try NFKMLXHi3DGenFactory.backend(directoryURL: releaseDirectory, normalDirectoryURL: normalsDirectory,
                                             encoderWeightsURL: dinov2URL, birefnetWeightsURL: birefnetURL,
                                             structureFlowWeightsURL: tunedFlowURL, latentFlowWeightsURL: nil,
                                             residency: .automatic)
```

Stable3DGen publishes no training code, so the objective and its defaults are TRELLIS's trainers'. The recipe
recomputes each transformer block in the backward pass, as for TRELLIS, so a LoRA step on the released
structure flow peaks within 7.8 GB and fits a 32 GB machine.

### Fine-tuning TripoSG on your own objects

TripoSG's transformer trains on device from your images and meshes. Each mesh's surface is sampled with its
face normals and encoded by the release's autoencoder into the latent set the transformer learns to produce
from the image. LoRA on the attention projections is the default, and the adapters are written as one file
that a backend holds beside the released transformer.

```swift
let pipeline = try NFKMLXTripoSGPipeline(directoryURL: releaseDirectory, birefnetWeightsURL: birefnetURL,
                                         options: NFKMLXTripoSGLoadOptions(residency: .staged))
let conditions = try pipeline.trainingConditions(images: myObjects.map { ($0.rgba, $0.width, $0.height) })
let encoder = try NFKMLXTripoSGTraining.surfaceEncoder(directoryURL: releaseDirectory)
let examples = try zip(myObjects, conditions).map { object, condition in
    NFKMLXTripoSGTrainingExample(latent: encoder.latent(of: try NFKMLXTripoSGTraining.surface(of: object.mesh)),
                                 condition: condition)
}
let transformer = try NFKMLXTripoSGTraining.network(directoryURL: releaseDirectory)
try NFKMLXTripoSGTraining.fineTune(transformer, examples: examples, steps: 500)
try NFKMLXTripoSGTraining.saveAdapters(of: transformer, to: adapterURL)
let tuned = try NFKMLXTripoSGFactory.backend(variant: .base, directoryURL: releaseDirectory, birefnetWeightsURL: birefnetURL,
                                             residency: .automatic, adapterURLs: [adapterURL], strengths: [1])
```

From Objective-C, one call runs the same sequence: the conditions, the latents, and the training, each stage
released before the next loads.

<!-- objc-check: given NSURL *birefnetURL; NSArray<NFKMesh *> *meshes; NSArray *images; NSURL *adapterURL; -->
```objc
NFKMLXTripoSGFineTuneOptions *options = [[NFKMLXTripoSGFineTuneOptions alloc] init];
options.steps = 500;
NSArray<NSNumber *> *losses = [NFKMLXTripoSGFineTuning fineTuneWithDirectoryURL:releaseDirectory
                                                             birefnetWeightsURL:birefnetURL
                                                                         meshes:meshes
                                                                         images:images
                                                                        prompts:nil
                                                                        options:options
                                                                     adapterURL:adapterURL
                                                                          error:&error];
id<NFKInferenceBackend> tuned = [NFKMLXTripoSGFactory backendWithVariant:NFKMLXTripoSGVariantBase
                                                            directoryURL:releaseDirectory
                                                      birefnetWeightsURL:birefnetURL
                                                               residency:NFKMLXResidencyAutomatic
                                                             adapterURLs:@[ adapterURL ]
                                                               strengths:@[ @1 ]
                                                                   error:&error];
```

MIDI-3D, which extends TripoSG to scenes, publishes its training pieces but not its training step, so the
objective is assembled from those pieces: noise levels drawn as the sigmoid of a standard normal, the
velocity target x₀ − ε, an unweighted squared error, the condition dropped to zeros one step in ten, AdamW
at 5e-5 with weight decay 0.01 at a constant rate, and the gradient clipped to norm 1. The meshes lie in the
decoder's frame, glTF's, inside the ±1 cube. The recipe recomputes each transformer block in the backward
pass, so a step holds one block's activations at a time. A float32 transformer is the default and holds the
reference's arithmetic; for a 16 GB machine the transformer loads at bfloat16
(`network(directoryURL:precision: .bfloat16)`) or packed to 8 bits (`quantizationBits: 8`), and the adapters
train over it. A backend that holds adapters holds every transformer block, so it is held or staged, never
streamed.

`NFKMLXTrainingEngine` runs the same recipe as `triposg/lora` and `triposg-scribble/lora`, with progress, checkpoints, and
resuming. An item holds an object's picture under `NFKInputImage`, scribble's prompt under `NFKInputPrompt`, and its mesh
under `NFKOutputMesh`. `midi-3d/lora` trains MIDI-3D on scenes: the picture, its segmentation under `NFKInputMask`, and one
mesh for each object under `NFKOutputMeshes`, in ascending order of the segmentation's levels.

## Dynamic backend discovery (optional engines)

`NFKDynamicBackend` (core) activates a heavier engine only when its classes are linked into the build,
with no build dependency on it. Link a companion and its capability lights up:

```swift
// Linking InferKitMLX ships NFKStableDiffusionProvider and NFKMLXWhisperProvider.
if NFKDynamicBackend.isCapabilityAvailable(NFKCapabilityStableDiffusion) {
    let sd = try NFKDynamicBackend.stableDiffusionBackend()          // "mlx-stable-diffusion"
}
let stt = try NFKDynamicBackend.backend(forCapability: NFKCapabilityTranscription)

// Linking InferKitFoundationModels ships NFKFoundationModelsProvider for text generation.
let llm = try NFKDynamicBackend.backend(forCapability: NFKCapabilityTextGeneration)
```

A consumer brings any engine by adding a class conforming to `NFKDynamicBackendProvider`
(`+makeInferenceBackend`) and either naming it the built-in default (e.g. `NFKControlNetProvider` for
`NFKCapabilityControlNet`) or registering it: `NFKDynamicBackend.register(providerClassName:forCapability:)`.

## Model catalog

`NFKModelCatalog` lists the models the engines linked into the process run. Each entry is an
`NFKModelDescriptor`: the tasks the model does, the inputs and outputs it uses, the options it reads,
its releases with their download and memory figures, its license, and what a machine needs to run it.
The JSON form, field by field, is in the [model catalog reference](model-catalog.md).

A plugin ships its descriptors as a manifest, and an app adds the manifest to the shared catalog:

```json
{
  "schemaVersion": 1,
  "kind": "inferkit.model-catalog",
  "models": [
    {
      "id": "example.upscaler",
      "displayName": "Example Upscaler",
      "family": "example",
      "engine": "plugin",
      "providerClass": "ExampleUpscalerProvider",
      "tasks": ["upscaling"],
      "inputs": [{ "key": "image", "required": true }],
      "outputs": [{ "key": "image", "required": true }],
      "options": [{ "key": "strength", "kind": "number", "default": 0.5, "minimum": 0, "maximum": 1 }],
      "variants": [{ "id": "x4", "displayName": "×4", "isDefault": true, "downloadBytes": 67040989 }]
    }
  ]
}
```

<!-- objc-check: given NSURL *manifestURL = nil; -->
```objc
NSData *manifest = [NSData dataWithContentsOfURL:manifestURL];
NSError *error = nil;
if (![NFKModelCatalog.sharedCatalog addDescriptorsFromManifestData:manifest error:&error]) {
    // NFKModelCatalogErrorUnsupportedSchemaVersion: the manifest comes from a newer InferKit
}

for (NFKModelDescriptor *model in [NFKModelCatalog.sharedCatalog descriptorsForTask:NFKModelTaskUpscaling]) {
    if (model.isStandIn) {
        continue;                                              // a reference or test stand-in
    }
    NFKModelVariant *variant = model.defaultVariant;
    NSNumber *downloadBytes = variant.downloadByteCount;
    NFKModelLicense *license = [model licenseForVariant:variant];   // the variant's own, else the model's
    for (NFKModelFile *file in variant.source.files) {
        NSString *repository = file.repository ?: variant.source.repository;  // a file can name another repository
    }
    for (NFKModelOption *option in model.options) {
        // option.kind picks the control; option.minimum, maximum, and defaultValue configure it
    }
}
```

A field the catalog does not know stays in `extensions` and is written back by
`manifestDataWithError:`, so a manifest from a newer writer survives a pass through an older reader.

A descriptor carries the published benchmark scores of its releases. The catalog ranks a task's models on
the task's reference benchmark, using each model's default variant, and hands back the score beside the
rank so a list shows both:

```objc
for (NFKModelQualityRanking *ranking in [NFKModelCatalog.sharedCatalog qualityRankingsForTask:NFKModelTaskTranscription]) {
    NFKModelQualityScore *score = ranking.score;               // the Open ASR Leaderboard's average WER
    NSString *line = [NSString stringWithFormat:@"#%ld of %ld: %@ %.2f %@", (long)ranking.rank,
                      (long)ranking.rankedCount, ranking.modelIdentifier, score.value, score.metric];
    NSURL *source = score.sourceURL;                           // where the score is published
}
NFKModelQualityRanking *turbo =
    [NFKModelCatalog.sharedCatalog qualityRankingForModelIdentifier:@"whisper-large-v3-turbo"
                                                               task:NFKModelTaskTranscription];  // nil when unscored
```

A descriptor whose model runs on a live source carries a live profile: the unit (a video frame or an audio
chunk), the keys a unit carries in and out, whether the model keeps state from unit to unit, and its
measured time per unit. A client offers the models that keep up with its source:

```objc
for (NFKModelDescriptor *model in [NFKModelCatalog.sharedCatalog liveDescriptorsForUnit:NFKModelLiveUnitVideoFrame]) {
    NFKModelLiveProfile *live = model.liveProfile;             // image in, mask out, one frame at a time
    NSNumber *keepsUp = [live keepsUpWithRate:60 variant:nil width:1920 height:1080
                                         chip:NFKHardwareProfile.currentProfile.chipName];
    if (keepsUp.boolValue) {                                   // nil when no timing answers
        // offer model.identifier for a 1080p60 source
    }
}
```

A variant's `source` is what `NFKHFHub` plans, downloads, reports on, and removes, so an app fetches
every catalog model the same way. A source that needs a converter fails with
`NFKDownloadErrorRequiresConversion`; one of kind `system` or `none` holds no files and completes at
once. The [hub section](#downloading-with-progress-then-removing-nfkdownload) shows the plan, the
progress, and the removal.

<!-- objc-check: given NFKModelDescriptor *model = nil; -->
```objc
NFKModelSource *source = model.defaultVariant.source;
NFKDownload *download = [hub downloadModelSource:source
                                 progressHandler:^(NFKDownloadProgress *progress) { /* a progress bar */ }
                               completionHandler:^(NSURL *localURL, NSError *error) { /* background queue */ }];
NFKDownloadPresence presence = [hub downloadStatusForModelSource:source].presence;   // complete, partial, absent
```

A package lists its descriptors from a class that adopts `NFKModelDescriptorProvider`. The shared
catalog looks the class up by name, so it contributes only when it is linked:

```objc
@interface ExampleModelDescriptors : NSObject <NFKModelDescriptorProvider>
@end

@implementation ExampleModelDescriptors
+ (NSArray<NFKModelDescriptor *> *)modelDescriptors
{
    NFKModelDescriptor *upscaler =
        [[NFKModelDescriptor alloc] initWithIdentifier:@"example.upscaler" displayName:@"Example Upscaler"
                                                family:@"example" summary:@"Enlarges an image four times."
                                                engine:NFKModelEnginePlugin registryName:nil
                                     providerClassName:@"ExampleUpscalerProvider"
                                                 tasks:@[ NFKModelTaskUpscaling ]
                                       inputModalities:nil outputModalities:nil
                                                inputs:@[ [NFKModelPort portWithKey:NFKInputImage required:YES] ]
                                               outputs:@[ [NFKModelPort outputPortWithKey:NFKOutputImage required:YES] ]
                                               options:nil variants:nil license:nil requirements:nil
                                           residencies:@[ NFKModelResidencyResident ] standIn:NO
                                     introducedVersion:nil extensions:nil];
    return @[ upscaler ];
}
@end

[NFKModelCatalog registerProviderClassName:@"ExampleModelDescriptors"];
```

A backend an app builds itself is described from the keys it declares (`supportedInputKeys`,
`supportedParameterKeys`, `supportedOutputKeys`), each typed from the core's table:

<!-- objc-check: given id<NFKInferenceBackend> captioner = nil; -->
```objc
NFKModelDescriptor *described = [NFKModelDescriptor descriptorWithIdentifier:@"app.captioner"
                                                          derivedFromBackend:captioner];
[NFKModelCatalog.sharedCatalog addDescriptor:described];
NSString *promptType = NFKModelValueTypeForKey(NFKInputPrompt);            // NFKModelValueTypeText
```

### Memory, load options, and building

A variant's `memoryFacts` record what its stages weigh, and the descriptor's `memoryModel` names the
options that change the figure. This chat model has a weight quantization and a context length; the
[model catalog reference](model-catalog.md#memory) gives the arithmetic.

```json
{
  "id": "example.chat",
  "family": "example",
  "engine": "example-engine",
  "tasks": ["text-generation"],
  "options": [
    { "key": "quantizationBits", "kind": "choice", "stage": "load", "default": 0,
      "choices": [{ "value": 0, "title": "None" }, { "value": 8, "title": "8-bit" }, { "value": 4, "title": "4-bit" }] },
    { "key": "contextLength", "kind": "integer", "stage": "load", "default": 8192,
      "minimum": 512, "maximum": 32768, "step": 512 },
    { "key": "temperature", "kind": "number", "default": 0.7, "minimum": 0, "maximum": 2 }
  ],
  "memoryModel": { "quantizationBits": "quantizationBits", "contextLength": "contextLength" },
  "variants": [{
    "id": "1b", "isDefault": true, "precision": "bfloat16", "parameterCount": 1000000000,
    "memoryFacts": {
      "stages": [{ "id": "decoder", "bytesByPrecision": { "checkpoint": 2000000000 },
                   "quantizableElements": 900000000 }],
      "keyValueBytesPerToken": 114688, "maximumContextLength": 32768, "basis": "measured"
    }
  }]
}
```

An app asks what a combination of options holds, and what a machine leaves of each option, before it
loads anything:

```objc
NFKModelDescriptor *chat = [NFKModelCatalog.sharedCatalog descriptorWithIdentifier:@"example.chat"];
NSError *error = nil;
NFKModelMemoryEstimate *estimate = [chat estimatedMemoryForOptions:@{ NFKModelLoadOptionQuantizationBits: @4 }
                                                      memoryBudget:[NFKModelMemoryBudget currentBudget]
                                                             error:&error];
NSInteger peakBytes = estimate.peakByteCount;                  // weights plus the cache at 8192 positions
if (!estimate.fits) {
    NSString *why = estimate.reason;                           // "The model needs … against a … budget."
}

NFKModelMemoryConstraints *constraints =
    [chat constraintsForHardwareProfile:NFKHardwareProfile.currentProfile];
NFKModelOptionConstraint *context = [constraints constraintForOptionKey:NFKModelLoadOptionContextLength];
NSNumber *longest = context.maximumValue;                      // nil when the option's own maximum fits
for (NFKModelChoiceConstraint *choice in [constraints constraintForOptionKey:NFKModelLoadOptionQuantizationBits].choices) {
    // choice.status is allowed, required, or ruled out; choice.reason says why
}
NSDictionary<NSString *, id> *fitting = constraints.fittingOptions;  // the defaults where they fit
```

The catalog builds a backend from a model's identifier and the options a user chose. It checks the
options, the machine, and the memory estimate first, and an engine registers the builder that
constructs its backends:

```objc
@interface ExampleChatBuilder : NSObject <NFKModelBackendBuilding>
@end

@implementation ExampleChatBuilder
- (nullable id<NFKInferenceBackend>)backendForBuildRequest:(NFKModelBuildRequest *)request error:(NSError **)error
{
    NSNumber *bits = request.argumentOptions[NFKModelLoadOptionQuantizationBits];  // a construction argument
    NSURL *files = request.location;                                               // the variant's local files
    id<NFKInferenceBackend> backend = [NFKPassthroughBackend backend];             // the engine's own backend
    return [request applyPropertyOptionsToBackend:backend error:error] ? backend : nil;
}
@end
```

<!-- objc-check: continues -->
```objc
[NFKModelCatalog registerBackendBuilder:[[ExampleChatBuilder alloc] init] forEngine:@"example-engine"];

id<NFKInferenceBackend> backend =
    [NFKModelCatalog.sharedCatalog backendForModelIdentifier:@"example.chat"
                                                     options:@{ NFKModelLoadOptionQuantizationBits: @"4",
                                                                NFKParameterTemperature: @0.2 }
                                                       error:&error];
if (backend == nil && error.code == NFKModelCatalogErrorDoesNotFit) {
    // "… Choosing quantizationBits 4 fits: it holds 1.5 GiB." names the way out, and the options are here:
    NSDictionary *fitting = error.userInfo[NFKModelMemoryFittingOptionsKey];   // nil when nothing fits
    // Build anyway only when the user asks: add NFKModelLoadOptionIgnoreMemoryBudget: @YES to the options.
}
NSDictionary *loaded = NFKInferenceLoadOptionValues(backend);  // what the backend was built with
```

The options split by stage. The load options reach the builder, and the request options become
defaults the returned `NFKDefaultedBackend` fills into each request that leaves them out. A model with
presets is also reached as `model@preset`, such as `example.chat@fast`.

The build checks the estimate against the catalog's `memoryBudget`, this machine's by default. An app
that plans for a known machine sets that machine's budget. Every budget keeps a reserve beside the
weights: 4 GiB from a budget of 8 GiB, and half the budget below it.

```objc
NFKModelCatalog *catalog = [[NFKModelCatalog alloc] init];
catalog.memoryBudget = [NFKModelMemoryBudget budgetWithWorkingSetByteCount:(NSInteger)48 << 30];  // a known host
NSInteger reserveBytes = catalog.memoryBudget.reserveByteCount;  // 4 GiB from a budget of 8 GiB, half below it
catalog.memoryBudget = nil;                                      // this machine's budget again
```

### Resolving a Hugging Face repository

`NFKModelResolver` answers how InferKit runs a repository before any weights download: a shipped
variant (`measured`), or, when the app allows it, a shipped loader that reads the repository's
configuration (`configCompatible`), a Core ML package, or a model server on this machine (`external`). A
local-server resolution carries the action a host takes first, and a pull downloads into the server, so
the host asks the user before it pulls. A repository no route reads comes back with one reason per route,
each an `NFKModelResolutionErrorDomain` code an interface shows as it is. The
[model catalog reference](model-catalog.md#resolving-a-repository) lists the routes and the codes.

```objc
NFKModelResolver *resolver = [[NFKModelResolver alloc] init];   // the shared catalog, the default hub cache
resolver.allowsUnverifiedRoutes = YES;                          // a shipped loader may read another repository
[resolver resolveRepository:@"org/qwen3-fine-tune" revision:nil
          completionHandler:^(NFKModelResolution *resolution, NSError *error) {
    if (resolution == nil) {
        return;                                                 // the hub's error: offline, or no such repository
    }
    if (resolution.route == NFKModelRouteConversion) {
        NSString *command = resolution.action.command;          // runs from Tools/inferkit-convert in a checkout
        return;                                                 // the repository runs once converted
    }
    if (!resolution.isResolved) {
        for (NSError *reason in resolution.reasons) {
            // reason.code is an NFKModelResolutionError; reason.localizedDescription says why
        }
        return;
    }
    NFKModelVerification verification = resolution.verification;  // measured, configCompatible, or external
    BOOL fits = resolution.memoryEstimate.fits;                     // against this machine's budget
    NFKModelResolutionAction *action = resolution.action;          // a local server: use it, or pull first
    if (action.kind == NFKModelResolutionActionKindPull) {
        id<NFKLocalModelRunner> runner = action.provider.localRunner;  // the server the resolver asked
        // Ask the user: action.byteCount bytes download into the server. Then [runner pullModel:action.model].
    }
    NSDictionary *saved = resolution.descriptor.dictionaryRepresentation;  // restores with no network request
    [NFKModelCatalog.sharedCatalog addDescriptor:resolution.descriptor];
}];
```

The resolved descriptor builds as any other, through
`backendForModelIdentifier:options:error:` with the repository name as its identifier.

A route no reference measured can load a model that runs wrong. `NFKModelSanityCheck` runs one short
greedy generation on the built backend and reports empty, garbled, and looping output. Fluent but wrong
text passes it.

```objc
NFKPassthroughBackend *backend = [NFKPassthroughBackend backend];
backend.outputMap = @{ NFKOutputText: NFKInputPrompt };          // stands in for a resolved model's backend
NSError *error = nil;
NFKModelSanityResult *sanity = [NFKModelSanityCheck checkBackend:backend error:&error];   // blocks: off the main thread
if (!sanity.isPassed) {
    NFKModelSanityFinding findings = sanity.findings;            // empty, garbled, or repetitive
}
```

### Plugins

A plugin lists its models in the catalog from its manifest, without loading code. `NFKPluginRegistry`
adds every `.inferkitplugin` bundle in a folder, and each model joins the catalog as
`<plugin id>/<model id>`. The catalog builds it as any other model; its process starts when it first
prepares or runs. The [plugin guide](plugins.md) covers writing, signing, trusting, and hosting plugins.

<!-- objc-check: given NSURL *pluginsFolder = nil; -->
```objc
NFKPluginRegistry *plugins = NFKPluginRegistry.sharedRegistry;
NSArray<NSError *> *errors = nil;
NSArray<NFKPluginManifest *> *added = [plugins addPluginsInDirectoryURL:pluginsFolder errors:&errors];
for (NFKPluginManifest *manifest in added) {
    NSString *name = manifest.displayName;                     // manifest.version, manifest.entryKind
}
NSError *error = nil;
id<NFKInferenceBackend> echo =
    [NFKModelCatalog.sharedCatalog backendForModelIdentifier:@"com.example.echo/echo" options:nil error:&error];
NFKModelDescriptor *listed = [NFKModelCatalog.sharedCatalog descriptorWithIdentifier:@"com.example.echo/echo"];
NSString *version = listed.extensions[@"plugin"][@"version"];

if (![plugins setOptionValues:@{ @"greeting": @"hi" } forPluginIdentifier:@"com.example.echo" error:&error]) {
    // NFKModelCatalogErrorInvalidOptions: the problems are under NFKModelOptionProblemsKey
}
[plugins reloadPluginWithIdentifier:@"com.example.echo" completionHandler:^(NSError *reloadError) {
    // nil once the new version runs, or at once when no process runs
}];
```

The app persists option values and trust (`setTrusted:forPluginIdentifier:`) itself, and sets them again
after it adds the plugin at launch.

## Structured output and tools

Apple's model (through `NFKFoundationModelsBackend`) returns a JSON object or calls app-provided
tools through the same core keys a remote backend and the MLX language backend read, with no
compile-time `@Generable` type.

### Structured output

```swift
let request = NFKInferenceRequest(
    inputs: [NFKInputPrompt: "Invent a fictional character."],
    parameters: [NFKParameterJSONSchema: [
        "type": "object",
        "properties": ["name": ["type": "string", "description": "the character's full name"],
                       "age": ["type": "integer", "description": "the character's age in years"]],
        "required": ["name", "age"],
    ]])
let result = try backend.runInference(for: request)
let fields = result.structured    // ["name": "Elara Windrider", "age": 28]
let json = result.text            // the same as JSON
// NFKParameterChoices: ["yes", "no"] constrains the reply to exactly one of the strings instead.
```

### Tool calling

```swift
backend.tools = [
    NFKFoundationTool(
        name: "get_temperature",
        description: "Get the current temperature for a city.",
        parameters: ["type": "object",
                     "properties": ["city": ["type": "string", "description": "the city"]],
                     "required": ["city"]],
        handler: { arguments in
            let city = arguments["city"] as? String ?? ""
            return "It is 21°C in \(city)."                 // the model reads this and continues its reply
        })
]
// "How warm is it in Paris?" → the model calls get_temperature(city: "Paris").
// A request carrying NFKParameterTools offers its own declarations and takes handlers from
// backend.tools by name; a declared tool with no handler ends the turn with the call under
// NFKOutputToolCalls, and the next request answers it with a `tool` message.
```

A tool crosses between Apple's tool subsystem and the core's both ways: a core `NFKInferenceTool`
runs on Apple's model, and an app's own Apple `Tool` reaches every other model, and MCP clients, as
an `NFKInferenceTool`:

```swift
let speak = NFKBackendTool(backend: kokoro, name: "speak", outputModality: .audio,
                           purpose: "the user asks to hear the answer")
backend.tools = [NFKFoundationTool(tool: speak)]          // Apple's model calls a local speech model
let reply = try backend.runInference(for: request)
let ran = reply.output(forKey: NFKOutputToolInvocations) as? [NFKToolInvocation]   // with the audio it made

let forecast = try NFKFoundationTool(appleTool: ForecastTool())   // any `Tool` the app already has
let loop = NFKToolLoop(backend: claude, tools: [forecast.inferenceTool])
server.addTool(forecast.inferenceTool)                    // and over MCP
```

### Sampling

```swift
let request = NFKInferenceRequest(
    inputs: [NFKInputPrompt: "Name one color."],
    parameters: [NFKParameterTopK: 40, NFKParameterSeed: 7, NFKParameterMaxTokens: 16])
// NFKParameterTopK / NFKParameterTopP / NFKParameterSeed choose Apple's sampling mode;
// NFKParameterTemperature: 0 is greedy decoding.
```

## Models as tools

One model reaches another as a tool. `NFKBackendTool` makes any backend a tool, and `NFKToolLoop`
runs the conversation: it offers the tools, runs each call the model makes, returns each result to
the model, and repeats until the model answers. Here a remote Claude model reaches a local model:

<!-- objc-check: given id<NFKInferenceBackend> localQwen = nil; -->
```objc
NFKBackendTool *askQwen = [NFKBackendTool toolWithBackend:localQwen
                                                     name:@"ask_local_model"
                                           outputModality:NFKModalityText
                                                  purpose:@"the text is private and must stay on this machine"];
NFKToolLoop *loop = [[NFKToolLoop alloc] initWithBackend:claude tools:@[ askQwen ]];

NFKInferenceRequest *ask = [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Summarize my notes with the local model." }
                                                       parameters:nil
                                                   outputModality:NFKModalityText];
NSError *error = nil;
NFKInferenceResult *result = [loop runInferenceForRequest:ask error:&error];   // off the main thread
NSString *answer = result.text;
NSArray<NFKToolInvocation *> *ran = [result outputForKey:NFKOutputToolInvocations];  // each call and its result
NSArray *conversation = [result outputForKey:NFKOutputMessages];                     // append a user turn to continue
```

The tool's description is what the model reads to decide whether and when to call it, so the
default states what the tool does, when to use it, and what it returns. `purpose` completes "Use it
when …". The default for each output modality:

| `outputModality` | Arguments | The model reads | The application receives |
|---|---|---|---|
| `NFKModalityText` | `prompt`, optional `system` | the reply's text | the whole result |
| `NFKModalityAudio` | `prompt`, optional `durationSeconds` | the audio's length and format | the `NFKAudioAsset` |
| `NFKModalityImage` | `prompt`, optional `negativePrompt`, `width`, `height`, `seed` | the image's size, and the image itself | the image |
| `NFKModalityVideo` | `prompt`, optional `durationSeconds`, `seed` | the clip's length and frame size | the `NFKVideoAsset` |

An argument named for an `NFKInput*` key becomes that input and any other becomes the parameter of
that name, so the defaults need no mapping. `fixedParameters` holds the settings the application
chooses (a voice, a token limit); `requestBuilder` and `resultDescriber` replace the mapping and the
description of a result.

A tool that is not a model is a handler block. The loop checks the arguments against the schema's
required properties and top-level types before the handler runs, and a failure reaches the model as
an error result it can correct:

<!-- objc-check: continues -->
```objc
NFKInferenceTool *weather =
    [NFKInferenceTool toolWithName:@"get_weather"
                       description:@"Current weather in a city. Use it when the user asks about weather now. Returns the temperature and sky."
                        parameters:@{ @"type": @"object",
                                      @"properties": @{ @"city": @{ @"type": @"string", @"description": @"The city name." } },
                                      @"required": @[ @"city" ] }
                           handler:^NFKToolResult *(NSDictionary *arguments, NSError **error) {
        return [NFKToolResult resultWithText:[NSString stringWithFormat:@"18 C and clear in %@", arguments[@"city"]]];
    }];
loop.approvalHandler = ^BOOL(NSString *toolName, NSDictionary *arguments) {
    return YES;                                    // a declined call reaches the model as an error result
};
loop.invocationHandler = ^(NFKToolInvocation *invocation) {
    // runs as each tool finishes: play the audio a speech tool made before the model answers
};
```

**On device.** A local language model calls tools the same way: the MLX language backends, and the
vision chat backend over Qwen3-VL and Pixtral, render `NFKParameterTools` into the release's own chat template
and read the calls back in the syntax that template shows (`NFKMLXToolCallFormat`: Hermes JSON for Qwen3,
Qwen3-VL, and Granite, XML parameters for Qwen3.5 and Qwen4, Gemma 4's `call:` form, harmony for gpt-oss,
Phi-4-mini's `<|tool_call|>` list for Phi-4-multimodal, `[TOOL_CALLS]` for Mistral Small 3 and Pixtral, and
the DeepSeek, Granite 3, Llama, and Nemotron forms). Here Qwen3.5 speaks its answer through a local speech model:

<!-- objc-check: given NSURL *qwen35Directory = nil; id<NFKInferenceBackend> speech = nil; NFKInferenceRequest *ask = nil; -->
```objc
id<NFKInferenceBackend> qwen = [NFKMLXHybridLanguage backendWithDirectoryURL:qwen35Directory error:&error];
NFKBackendTool *speak = [NFKBackendTool toolWithBackend:speech
                                                   name:@"speak"
                                         outputModality:NFKModalityAudio
                                                purpose:@"the user asks to hear the answer"];
NFKToolLoop *onDevice = [[NFKToolLoop alloc] initWithBackend:qwen tools:@[ speak ]];
NFKInferenceResult *spoken = [onDevice runInferenceForRequest:ask error:&error];
NFKToolInvocation *speech0 = [[spoken outputForKey:NFKOutputToolInvocations] firstObject];
NFKAudioAsset *clip = [speech0.result.outputs objectForKey:NFKOutputAudio];          // the audio to play
```

A tool request renders the release's own `chat_template` even on a backend built without one, since
only that template writes the release's tool format. A caller rendering its own prompt names the
syntax under `NFKMLXGenerationParameterKey.toolCallFormat`.

**Over MCP.** `NFKInferenceServer` serves the tools added to it over the Model Context Protocol at
`/mcp`, so an MCP client reaches a local model as a tool: Claude Code, Claude Desktop, an agent
framework, or another InferKit process. Only the added tools are listed. A tool's text, the images it
shows the model, and the audio it generates come back as MCP content.

<!-- objc-check: given NFKBackendTool *askQwen = nil; NFKBackendTool *speak = nil; -->
```objc
NFKInferenceServer *server = [[NFKInferenceServer alloc] init];
server.apiKey = apiKey;                      // the same key rules as the other routes
server.MCPInstructions = @"Use ask_local_model for anything private.";
[server addTool:askQwen];
[server addTool:speak];
[server startWithError:&error];
NSURL *endpoint = server.localMCPURL;        // http://localhost:8765/mcp
```

Claude Code connects to it by URL:

```bash
claude mcp add --transport http inferkit http://localhost:8765/mcp --header "Authorization: Bearer $INFERKIT_KEY"
```

On macOS an application registers the server itself. `NFKAgentCLI` runs a coding agent's own `mcp`
commands: Claude Code, Codex, Gemini CLI, Qwen Code, and Antigravity (`agy`, whose registration the
Antigravity desktop app and IDE share). `linkServer:…` leaves a registration that already reaches the
server alone and replaces one that names an earlier port. A token travels by environment variable
name, which the agent reads when it connects, so no key lands in its configuration. A loopback server
that leaves `requiresAPIKeyOnLoopback` off takes none, and Antigravity takes only such a server, since
it does not read a token from the environment.

<!-- objc-check: given NFKInferenceServer *server = nil; -->
```objc
NFKAgentCLI *claude = NFKAgentCLI.claudeCode;
if (claude.isInstalled) {
    [claude linkServer:server name:@"inferkit" scope:NFKAgentCLIScopeUser
        bearerTokenEnvironmentVariable:nil error:&error];
}
NFKAgentMCPLink *link = [claude MCPLinkNamed:@"inferkit" scope:NFKAgentCLIScopeUser error:&error];  // nil when absent
BOOL reached = link.isConnected;                     // Claude Code's check reached the server
[claude unlinkMCPServerNamed:@"inferkit" scope:NFKAgentCLIScopeUser error:&error];
```

`NFKMCPClient` is the other end: any MCP server's tools become `NFKInferenceTool`, which a loop offers
to any model, local or remote. A remote tool's audio arrives as an `NFKAudioAsset` and its images as
images.

<!-- objc-check: given NSURL *mcpEndpoint = nil; NFKInferenceRequest *ask = nil; -->
```objc
NFKMCPClient *client = [[NFKMCPClient alloc] initWithEndpointURL:mcpEndpoint apiKey:apiKey];
NSArray<NFKInferenceTool *> *remoteTools = [client toolsWithError:&error];
NFKToolLoop *withRemoteTools = [[NFKToolLoop alloc] initWithBackend:llm tools:remoteTools];
NFKInferenceResult *done = [withRemoteTools runInferenceForRequest:ask error:&error];
```

On macOS a server that runs as a program takes the stdio transport. The client launches it with an
argument array, an environment, and a working directory, the way `claude mcp add --transport stdio`
registers one, and reaches its tools through the same calls. The server starts on the first call and
stops on `disconnect`. A server that exits stays down, and its calls fail, until `connectWithError:`
launches it again or the restart policy relaunches it. `serverProcess` holds the restart policy, the
stop timeouts, and the server's log. The server inherits only `HOME`, `LOGNAME`, `PATH`, `SHELL`,
`TERM`, `USER`, `TMPDIR`, `LANG`, and `LC_ALL`, plus the variables given, so a third party's server
does not see an application's credentials; `inheritsFullEnvironment` passes everything. A bare
command name that `PATH` does not hold is looked for where `NFKAgentCLI` looks: Homebrew,
`~/.local/bin`, and the Node, Bun, and Cargo bins.

```objc
NFKMCPClient *files = [[NFKMCPClient alloc] initWithCommand:@"/opt/homebrew/bin/npx"
                                                  arguments:@[ @"-y", @"@modelcontextprotocol/server-filesystem", folder.path ]
                                                environment:@{ @"NODE_ENV": @"production" }
                                        workingDirectoryURL:folder];
files.serverProcess.restartPolicy = NFKSubprocessRestartPolicyOnCrash;
files.serverProcess.stateHandler = ^(NFKSubprocess *process, NFKSubprocessState state) {
    if (state == NFKSubprocessStateExited) {
        NSLog(@"exited %d: %@", process.terminationStatus, process.recentStandardError);   // the server's log
    }
};
NSArray<NFKInferenceTool *> *fileTools = [files toolsWithError:&error];   // launches the server
if (fileTools == nil && files.serverProcess.state == NFKSubprocessStateExited) {
    [files connectWithError:&error];   // a server that exited stays down until this
}
[files disconnect];   // closes its input, then SIGTERM, then SIGKILL
```

A provider can call the server itself when it is public. Behind a tunnel that serves HTTPS,
`NFKParameterMCPServers` hands it to Claude's MCP connector (`NFKAnthropicBackend`) or to the
Responses API's `mcp` tool (`NFKRemoteResponsesBackend`), and what the service ran comes back under
`NFKOutputServerToolResults`:

```objc
NFKInferenceRequest *viaConnector =
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Summarize my notes with the local model." }
                                parameters:@{ NFKParameterMCPServers: @[ @{ @"url": @"https://tools.example.com/mcp",
                                                                           @"name": @"inferkit",
                                                                           @"authorizationToken": apiKey } ] }
                            outputModality:NFKModalityText];
NFKInferenceResult *ran = [claude runInferenceForRequest:viaConnector error:&error];
NSArray *calls = [ran outputForKey:NFKOutputServerToolResults];   // {name, input, output} each
```

The loop is itself a backend, so `submitInferenceJobForRequest:` streams each model turn's partial
text and cancels inside a turn, `NFKInferenceServer` serves a loop under a model name, and one loop is
a tool of another. The conversation keeps the OpenAI chat shape (`tool_calls` on the assistant turn,
a `tool` turn per answer); each chat backend converts it to its provider's form and replays its own
record of an assistant turn, so Claude's signed thinking and Gemini's thought signatures go back
intact. A caller running its own loop builds the same turns through `NFKToolMessages`.

## Audio → text (transcription)

`NFKRemoteTranscriptionBackend` transcribes audio through an OpenAI-compatible audio-transcriptions
endpoint (a Whisper API, or a local server that speaks the same protocol). Audio goes under
`NFKInputAudio` as an `NFKAudioAsset` (its file is read) or `NSData` holding an encoded file; the
transcript returns under `NFKOutputText` and the parsed response under `NFKOutputStructured`.

```objc
NFKRemoteTranscriptionBackend *backend =
    [NFKRemoteTranscriptionBackend backendWithEndpointURL:[NSURL URLWithString:@"https://api.example.com/v1/audio/transcriptions"]];
backend.modelName = @"whisper-1";
backend.apiKey = apiKey;

NFKAudioAsset *clip = [NFKAudioAsset audioAssetWithFileURL:recordingURL];
NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: clip }
                                                          parameters:@{ @"language": @"en" }
                                                      outputModality:NFKModalityText];
NSError *error = nil;
NFKInferenceResult *result = [backend runInferenceForRequest:request error:&error];   // off the render thread
NSString *transcript = result.text;
```

Request parameters fold in as multipart form fields, so a caller sets `language`, `prompt`,
`response_format`, and `temperature` by name.

Meta's Muse Voice Transcribe answers on the `meta` preset's own route (`POST /asr/transcribe`), which
the provider factory selects. The service reads WAV only (mono 16-bit PCM at 16 or 24 kHz), names a
language by its name, and returns a turn per speaker when the request diarizes:

```objc
NFKRemoteTranscriptionBackend *muse = [NFKRemoteTranscriptionBackend backendForProvider:NFKRemoteProvider.meta
                                                                                 apiKey:apiKey
                                                                              modelName:@"muse-voice-transcribe-1.0"];
NFKInferenceRequest *meeting = [NFKInferenceRequest requestWithInputs:@{ NFKInputAudio: [NFKAudioAsset audioAssetWithFileURL:recordingURL] }
                                                          parameters:@{ NFKParameterSpeakerDiarization: @YES,
                                                                        NFKParameterSourceLanguage: @"English",
                                                                        NFKParameterVocabulary: @[ @"InferKit" ] }
                                                      outputModality:NFKModalityText];
NFKInferenceResult *minutes = [muse runInferenceForRequest:meeting error:&error];
for (NFKAudioSegment *turn in [minutes outputForKey:NFKOutputSegments]) {
    NSLog(@"%@ %.1fs: %@", turn.speaker, turn.startSeconds, turn.label);     // "A 0.0s: Hello."
}

muse.streams = YES;                                                      // the transcript as it is heard
NFKInferenceJob *job = [muse submitInferenceJobForRequest:meeting];
job.progressHandler = ^(NFKInferenceJob *running) {
    NSLog(@"%@", running.partialResult.text);                            // replaces what it showed before
};
```

```swift
let muse = NFKRemoteTranscriptionBackend(for: .meta, apiKey: apiKey, modelName: "muse-voice-transcribe-1.0")!
let minutes = try muse.runInference(for: NFKInferenceRequest(
    inputs: [NFKInputAudio: NFKAudioAsset.audioAsset(withFileURL: recordingURL)],
    parameters: [NFKParameterSpeakerDiarization: true]))
```

For **on-device** transcription, `NFKMLXWhisper` runs the Whisper encoder-decoder transformer in MLX
(audio → log-mel → encoder → greedy decoder). Register it, then read audio under `NFKInputAudio`:

```swift
NFKMLXWhisper.register()
let whisper = try NFKMLXModelRegistry.backend(named: NFKMLXWhisper.modelName, weightsURL: checkpointURL)
let text = try whisper.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: NFKAudioAsset.audioAsset(withFileURL: recordingURL)]))
    .text
```

`Tools/whisper-to-safetensors/convert.py` converts an OpenAI Whisper `.pt` (names already match the
module). The backend reads any audio file Core Audio decodes; without a supplied `NFKTokenizer` it returns token ids, and
the mel filterbank / 16 kHz assumption are sweep items for exact parity.

### Segment times

`emitsTimestamps` asks the decoder for the spans as well as the words. The result then carries
`NSArray<NFKAudioSegment *>` under `NFKOutputSegments`, each span labelled with the text inside it,
beside the whole transcript under `NFKOutputText`.

```swift
let backend = try NFKMLXWhisper.backend(weightsURL: checkpointURL, tokenizer: tokenizer,
                                        timestamps: true)

let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: clip]))
for span in result.segments ?? [] {
    print("\(span.startSeconds)-\(span.endSeconds): \(span.label ?? "")")
}
```

This is a different decode rather than a different reading of one — the prompt drops
`<|notimestamps|>` and the timestamp range stays open — so the model may choose different words than
the plain path does. That is why it is off by default.

## Text → audio (speech)

`NFKMLXVoice` is the complete trained voice: the espnet FastSpeech2 conformer acoustic model, its
paired HiFi-GAN vocoder, and the release's own 78-symbol ARPAbet phoneme vocabulary. Both checkpoints
are at measured reference parity, and the end-to-end test has the package's own Whisper transcribe
the synthesized audio back.

```swift
let voice = try NFKMLXVoice.voice(acousticURL: acousticWeights,      // espnet/fastspeech2_conformer
                                  vocoderURL: vocoderWeights,        // its PAIRED HiFi-GAN
                                  vocabularyURL: vocabularyJSON)     // the release's vocab.json
let samples = voice.speak(phonemes: ["HH", "AH0", "L", "OW1"])       // 22050 Hz, -1...1

let backend = voice.makeSpeechBackend { text in myPhonemizer(text) } // text → NFKOutputAudio
```

The vocoder must be the paired release (`espnet/fastspeech2_conformer_with_hifigan`): the acoustic
model emits mels normalized by its training statistics, and a raw-log-mel vocoder — the universal
jik876 generator has the identical geometry — turns them into loud noise.

A fine-tuned acoustic model or another paired vocoder composes the same voice through
`NFKMLXVoice(acoustic:vocoder:vocabulary:)`, over nets from `NFKMLXFastSpeech2.makeNet()` and
`NFKMLXHiFiGAN.makeNet()` that each type's `loadWeights(into:from:)` fills.

`NFKMLXSpeechBackend` runs a bring-your-own MLX text-to-speech model: supply a
`@Sendable (String, Int) -> MLXArray` closure returning a mono waveform in `-1...1`, generated at the
given sample rate. The backend reads the prompt (`NFKInputPrompt`, or the user content of
`NFKInputMessages`), runs the closure, writes a 16-bit PCM WAV file, and returns an `NFKAudioAsset`
under `NFKOutputAudio`. `NFKParameterSampleRate` on the request overrides the configured rate and
reaches the closure, so the pitch stays correct. A rate outside 8000 to 192000 hertz is refused.

```swift
import InferKit
import InferKitMLX
import MLX

let speech = NFKMLXSpeechBackend(configuration: NFKMLXSpeechConfiguration(sampleRate: 24000)) { text, sampleRate in
    myTTSModel(text, sampleRate: sampleRate)               // -> [N] samples in -1...1
}
let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "Hello there."],
                                  parameters: [NFKParameterSampleRate: 16000])
let result = try speech.runInference(for: request)
let audio = result.output(forKey: NFKOutputAudio) as? NFKAudioAsset   // asset.fileURL is a playable WAV
```

InferKitMLX ships a reference synth registered under `"tone-speech"`
(`NFKMLXReferenceModels.registerToneSpeech()`) that turns each character into a tone, so an Objective-C
consumer builds and runs the text-to-audio path by name (the WAV writer is Foundation-only, unit-tested).

A full TTS voice needs a text→phoneme front-end. Two paths ship (both conform to `NFKMLXPhonemizer`):

```swift
// In-toolkit neural G2P — no external dependency, works on iOS and macOS:
let g2p = NFKMLXNeuralG2P(phonemeSymbols: symbols)      // load a checkpoint for real output
let phonemes = g2p.phonemes(for: "hello world")

// Or a system espeak-ng if installed (macOS; run Tools/espeak/install.sh first):
if let espeak = NFKMLXEspeakPhonemizer() {              // nil when not installed
    let phonemes = espeak.phonemes(for: "hello world")
}
```

espeak-ng is GPLv3, so InferKit does not bundle it — `Tools/espeak/install.sh` installs it onto your
system and the phonemizer uses it only when present.

`NFKMLXTTS` completes the voice: it chains a phonemizer + an acoustic model (`NFKMLXAcousticNet`,
FastSpeech2-style, phonemes → mel) + the HiFi-GAN vocoder (`NFKMLXHiFiGAN`, mel → waveform), and hands
back a speech backend that renders text to a WAV.

```swift
let g2p = NFKMLXNeuralG2P(phonemeSymbols: symbols)
let tts = NFKMLXTTS(phonemizer: g2p, symbols: symbols)
try tts.loadWeights(acousticURL: acousticURL, vocoderURL: vocoderURL)   // trained checkpoints
let speech = tts.makeSpeechBackend(sampleRate: 22050)
let audio = try speech.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "Hello there."]))
    .output(forKey: NFKOutputAudio) as? NFKAudioAsset                   // a playable WAV
```

### Kokoro (`NFKMLXKokoro`)

Kokoro-82M (`hexgrad/Kokoro-82M`, Apache-2.0) speaks a phoneme string in one of the release's voices. A
PL-BERT encoder predicts each phoneme's duration, pitch, and energy, and an iSTFTNet decoder renders a
24 kHz waveform. The backend reads phonemes under `NFKInputPrompt`; Kokoro's grapheme-to-phoneme front
end (misaki) is a separate step.

```swift
let kokoro = try NFKMLXKokoro.backend(repo: "hexgrad/Kokoro-82M", revision: nil, cacheDirectoryURL: nil,
                                      voiceName: "af_heart")             // about 360 MB, every voice
let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "həlˈoʊ wˈɜːld"])
let audio = try kokoro.runInference(for: request).output(forKey: NFKOutputAudio) as? NFKAudioAsset
let british = NFKInferenceRequest(inputs: [NFKInputPrompt: "həlˈoʊ wˈɜːld"],
                                  parameters: [NFKParameterVoice: "bm_george"])   // another voice, this request
```

`voiceName` is the voice the backend speaks in, and a request names another of
`NFKMLXKokoro.releaseVoiceNames` under `NFKParameterVoice`. The download fetches every voicepack the
release has. `NFKMLXKokoro.backend(directoryURL:voiceName:)` builds from a release already on disk and
reads a voicepack from its `voices/` the first time a request names it.

### Chatterbox voice cloning (`NFKMLXChatterbox`)

Chatterbox (`ResembleAI/chatterbox`) speaks text in the voice of a short reference recording. A voice
encoder and the S3 speech tokenizer read the reference, T3 samples speech tokens for the text, and S3Gen
(flow matching and a HiFT vocoder) renders them at 24 kHz.

```swift
let chatterbox = try NFKMLXChatterbox.backend(repo: "ResembleAI/chatterbox", revision: nil,
                                              cacheDirectoryURL: nil, voiceURL: referenceWAV)   // about 3.2 GB
let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "The quick brown fox jumps over the lazy dog."])
let audio = try chatterbox.runInference(for: request).output(forKey: NFKOutputAudio) as? NFKAudioAsset
```

A nil `voiceURL` speaks in the release's built-in voice. A request that carries a WAV clip under
`NFKInputVoiceReference` speaks in that clip's voice instead, so one backend clones any voice:

```swift
let clip = NFKAudioAsset(fileURL: otherVoiceWAV)
let cloned = NFKInferenceRequest(inputs: [NFKInputPrompt: "Hello there.", NFKInputVoiceReference: clip])
let voiced = try chatterbox.runInference(for: cloned).output(forKey: NFKOutputAudio) as? NFKAudioAsset
```

T3 samples from a fixed seed. The flow's starting
noise and the vocoder's source noise come from MLX's global random state, so a run that must repeat calls
`NFKMLXRandom.seed` first.

## Audio → notes and structure (music)

A music-transcription backend returns its notes as an `NFKMIDISequence` under `NFKOutputMIDI`, and a
music-structure backend returns labeled spans under `NFKOutputSegments`, beats under
`NFKOutputBeats`, and the tempo under `NFKOutputTempo`. All four are core value types, so a consumer
reads them without linking InferKitMLX.

```objc
NFKMIDINote *root = [NFKMIDINote noteWithPitch:60 startSeconds:0.0 endSeconds:0.5 velocity:100];
NFKMIDINote *third = [[NFKMIDINote alloc] initWithPitch:64
										   startSeconds:0.5
											 endSeconds:1.0
											   velocity:90
												program:4
											 percussion:NO
											  pitchBend:@[ @0.0, @0.25, @0.5 ]];
NFKMIDISequence *sequence = [NFKMIDISequence sequenceWithNotes:@[ third, root ] tempoBPM:96.0];

// The notes are ordered by time whatever order they arrive in.
sequence.notes.firstObject.pitch;            // 60
sequence.durationSeconds;                    // 1.0

// A Standard MIDI File a DAW opens: a conductor track with the tempo, one track per program,
// percussion on channel 10, and each note's pitch bend written across it.
NSData *midi = [sequence standardMIDIFileData];
[sequence writeToURL:url error:&error];
```

The structure result reads the same way. `positionInBar` counts from 1, so position 1 is a downbeat
and the highest position a track reaches is its bar length.

```objc
NFKInferenceResult *result = [backend runInferenceForRequest:request error:&error];   // a music-structure backend
for (NFKAudioSegment *section in result.segments) {
	NSLog(@"%@ %.2f–%.2fs", section.label, section.startSeconds, section.endSeconds);
}
result.beats.firstObject.isDownbeat;         // YES when the beat starts a bar
[[result outputForKey:NFKOutputTempo] doubleValue];
```

In Swift the importer renames the file writer to a method:

```swift
let sequence = NFKMIDISequence(notes: notes, tempoBPM: 96)
let data = sequence.standardMIDIFileData()
result.midi?.notes.count
result.segments?.first?.label                // "intro"
result.beats?.first?.isDownbeat              // true
```

The models behind these results are in InferKitMLX: `NFKMLXBasicPitch` transcribes any instrument to
notes, `NFKMLXHFTTransformer` transcribes piano more accurately, `NFKMLXMuScriptor` transcribes a
mixture to one MIDI track per instrument, and `NFKMLXAllInOne` divides a track into sections and
tracks its beats.

```swift
let transcriber = try NFKMLXBasicPitch.backend(weightsURL: basicPitchURL)
let midi = try transcriber.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: asset])).midi

// All-In-One reads the four HT Demucs stems, so it takes either an array of them or a mixture with a
// separator attached.
let analyzer = try NFKMLXAllInOne.backend(weightsURL: allInOneURL, demucsWeightsURL: demucsURL)
let structure = try analyzer.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: mixture]))
// The separator averages two random time shifts, as the reference's `demucs.separate` defaults to one.
let averaged = try analyzer.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: mixture],
                                                                  parameters: [NFKMLXDemucsParameterKey.shifts: 2]))
```

## Audio → stems (Demucs)

`NFKMLXDemucsBackend` separates a music mix into stems (drums, bass, other, vocals) — a time-domain
convolutional U-Net. Audio goes under `NFKInputAudio`; each stem returns as an `NFKAudioAsset` (a WAV)
under its name.

```swift
NFKMLXDemucs.register()
let demucs = try NFKMLXModelRegistry.backend(named: NFKMLXDemucs.modelName, weightsURL: checkpointURL)
let result = try demucs.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: NFKAudioAsset.audioAsset(withFileURL: songURL)]))
let vocals = result.output(forKey: "vocals") as? NFKAudioAsset      // also "drums", "bass", "other"
```

`NFKMLXDemucsParameterKey.shifts` averages that many passes over the track, each delayed by a random
amount of up to half a second, as the reference's `--shifts` does. Demucs, HT Demucs, and All-In-One's
separator read it. The default, 0, runs the network once, so a separation repeats.

### Audio → stems (Demucs v4)

`NFKMLXHTDemucs` is the hybrid transformer release: a spectrogram branch and a waveform branch run in
parallel, a cross-transformer at the bottleneck lets each read the other, and the two reconstructions
are added. Same request and result shape as `NFKMLXDemucs`.

```objc
id<NFKInferenceBackend> htdemucs = [NFKMLXHTDemucs backendWithWeightsURL:checkpointURL error:&error];
NFKInferenceRequest *request = [NFKInferenceRequest requestWithInputs:@{NFKInputAudio: song}];
NFKAudioAsset *vocals = [[htdemucs runInferenceForRequest:request error:&error] outputForKey:@"vocals"];
```

A clip shorter than the release's 7.8-second training segment is zero-padded up to it and the result
trimmed back, which is what the reference does at inference.

## Loading a PyTorch checkpoint directly

A consumer's own `.pth` (or `.pt`, `.ckpt`, `.th`, HF `.bin`) loads with no Python toolchain.
`NFKMLXWeights` sniffs a checkpoint's leading bytes, so every `weightsURL:` factory and registry
build accepts a raw PyTorch file wherever it accepts a converted safetensors — both the modern ZIP
container and the pre-1.6 stream, memory-mapped, with no pickle code ever executing.
`NFKMLXTorchCheckpoint` is the inspection and conversion API over the same reader:

```swift
let checkpoint = try NFKMLXTorchCheckpoint.checkpoint(contentsOf: pthURL)
print(checkpoint.tensorNames)                                // the flattened state dict
let info = checkpoint.info(forTensor: "conv_first.weight")   // shape + stored element type
try checkpoint.writeSafetensors(to: convertedURL)            // what the Tools converter produces
let arrays = try checkpoint.arrays()                         // Swift-only: [String: MLXArray]
```

```objc
NSError *error = nil;
NFKMLXTorchCheckpoint *checkpoint = [NFKMLXTorchCheckpoint checkpointWithContentsOfURL:pthURL error:&error];
NFKMLXTorchTensorInfo *info = [checkpoint infoForTensor:@"conv_first.weight"];
[checkpoint writeSafetensorsToURL:convertedURL error:&error];
```

Training wrappers unwrap as the offline converters do (`state_dict`, `params_ema`, `model`, …),
non-tensor sidecars drop, tensors stored as strided views (Whisper's transposed Linear weights)
gather to row-major, and float64 narrows to float32 on conversion. Every model's loader carries its
converter's renames and transforms itself (U²-Net's index rename, HiFi-GAN's weight-norm fusion,
the colorizer's Sequential table), so a raw release loads end to end wherever a converted one does.
Every checkpoint shape the shipped models use loads: a plain state dict, a pickled live
`nn.Module` tree (YOLO's ultralytics DetectionModel), a TorchScript archive (CLIP, walked through
its attribute-keyed scripted-module state), and a `.nemo` tar (unwrapped to the checkpoint inside).
No class is constructed and no serialized code is interpreted.

### Reading a GGUF model (`NFKMLXGGUF`)

GGUF is the format most quantized language models are distributed in. `NFKMLXGGUF` reads the container
and dequantizes the block-quant formats a real model uses — the k-quants `Q4_K`/`Q6_K` a `Q4_K_M` model
is built from, plus `Q8_0`, `Q5_0`, `Q4_0`, `F16`, `F32` — with no Python and no llama.cpp.

```objc
NFKMLXGGUF *gguf = [NFKMLXGGUF GGUFWithContentsOfURL:ggufURL error:&error];
NSString *architecture = [gguf metadataStringForKey:@"general.architecture"];
NFKMLXGGUFTensorInfo *info = [gguf infoForTensor:@"token_embd.weight"];   // .shape, .typeName (@"Q8_0")
```

```swift
let weight = try gguf.array(forTensor: "blk.0.ffn_down.weight")    // Swift-only: a dequantized MLXArray
let all = try gguf.arrays()                                        // every tensor, keyed by name
```

The dequantization is bit-exact against the `gguf` package on a real Q4_K_M model. A type the reader does
not implement is refused per-tensor (the tensor is still listed, reading it throws), not per-file. GGUF
stores the fastest-varying dimension first, so a tensor's row-major shape is the reverse of its stored
dimensions.

**Running a GGUF release end to end.** One `.gguf` file is the whole model — geometry, weights, and
tokenizer — so a single call builds a text-generation backend from it. The reader maps the metadata to a
configuration, remaps the llama.cpp tensor names onto the decoder's keys (un-permuting the rotary
query/key projections, which llama.cpp stores interleaved), dequantizes the weights, and rebuilds the
embedded byte-level BPE tokenizer:

```objc
// Objective-C — the dominant path for a quantized release.
id<NFKInferenceBackend> llm = [NFKMLXLanguage backendWithGGUFURL:ggufURL error:&error];
NFKInferenceRequest *request = [[NFKInferenceRequest alloc]
    initWithInputs:@{ NFKInputPrompt: @"The capital of France is" } parameters:@{}];
NFKInferenceResult *result = [llm runInferenceForRequest:request error:&error];   // off the render thread
```

```swift
let llm = try NFKMLXLanguage.backend(ggufURL: ggufURL)   // Swift
```

Only the dense `llama`/`qwen2`/`qwen3` families are read; another architecture throws. Loaded against
transformers reading the same GGUF, the decoder's logits match to cosine 0.9999999999.

**Running a Gemma 4 decoder.** The Gemma decoders (E2B/E4B, the 26B-A4B mixture, the 12B unified) have
their own backend, dispatched from the release's config model type. Generation runs through a key-value
cache that a follow-up turn continues, and the byte-fallback BPE tokenizer is read from the release:

```objc
// Objective-C.
id<NFKInferenceBackend> gemma = [NFKMLXGemmaLanguage gemmaBackendWithDirectoryURL:releaseDirectory error:&error];
```

```swift
let gemma = try NFKMLXGemmaLanguage.backend(directoryURL: releaseDirectory)   // Swift
// "The capital of France is" → " Paris." on the released E2B.
```

Gemma 4 thinks before it answers when a conversation asks for it. `NFKParameterReasoningEffort` at
moderate or deep turns the release's thinking on, and the thinking comes back under
`NFKOutputReasoning`, apart from the answer under `NFKOutputText`. Without the key, or at light, the
release answers directly. The image and audio backend reads the same key.

<!-- objc-check: given id<NFKInferenceBackend> gemma = nil; -->
```objc
// Objective-C.
NFKInferenceRequest *thinking = [NFKInferenceRequest requestWithInputs:@{
    NFKInputMessages: @[ @{ @"role": @"user", @"content": @"A train leaves at 9:40 and takes 2 hours 35 minutes. When does it arrive?" } ]
} parameters:@{ NFKParameterReasoningEffort: NFKReasoningEffortDeep }];
NFKInferenceResult *thought = [gemma runInferenceForRequest:thinking error:&error];
NSString *reasoning = [thought outputForKey:NFKOutputReasoning];   // the steps the model worked through
NSString *arrival = [thought outputForKey:NFKOutputText];          // the answer alone
```

```swift
let thought = try gemma.runInference(for: NFKInferenceRequest(
    inputs: [NFKInputMessages: [["role": "user", "content": "A train leaves at 9:40 and takes 2 hours 35 minutes. When does it arrive?"]]],
    parameters: [NFKParameterReasoningEffort: NFKReasoningEffortDeep]))
let reasoning = thought.output(forKey: NFKOutputReasoning) as? String   // Swift
```

The 26B-A4B mixture takes a residency, and pages its routed experts as the language backend does:

```objc
id<NFKInferenceBackend> mixture = [NFKMLXGemmaLanguage gemmaBackendWithDirectoryURL:releaseDirectory
                                                                          residency:NFKMLXResidencyPaged
                                                                              error:&error];
```

The dense sizes stream the layers they cannot hold, so the 31B runs at its released bfloat16 on a
machine that cannot hold it. A smaller Gemma 4 release drafts for it: the decoders run
without a key-value cache, so each round the draft proposes a few tokens and one pass of the 31B
scores them all. Measured on the streamed 31B drafted by the E2B at 4 bits: its 16-token greedy reply
in 6 passes of the release.

<!-- objc-check: given NSURL *draftDirectory; -->
```objc
id<NFKInferenceBackend> streamed = [NFKMLXGemmaLanguage gemmaBackendWithDirectoryURL:releaseDirectory
                                                                           precision:NFKMLXWeightPrecisionCheckpoint
                                                                           residency:NFKMLXResidencyStreamed
                                                                               error:&error];
id<NFKInferenceBackend> drafted = [NFKMLXGemmaLanguage gemmaBackendWithDirectoryURL:releaseDirectory
                                                                  draftDirectoryURL:draftDirectory
                                                                          precision:NFKMLXWeightPrecisionCheckpoint
                                                                          residency:NFKMLXResidencyStreamed
                                                                              error:&error];
```

## Choosing a backend at runtime

Because every engine adopts `NFKInferenceBackend`, a caller selects one at runtime and builds the
request the same way — the hub pattern.

```swift
func makeTextBackend() -> NFKInferenceBackend {
    let apple = NFKFoundationModelsBackend()
    if apple.isReady { return apple }                       // Apple's model when available
    if let local = try? loadedLocalBackend() { return local }   // else a converted local model
    let remote = NFKRemoteBackend()                         // else a remote endpoint
    remote.endpointURL = serverURL
    return remote
}
```

## Subsystems

### Jobs, progress, streaming, cancellation

`NFKInferenceJob` is the async handle: thread-safe, terminal states are final, and a `completionHandler`
set after the job finishes fires immediately. `NFKInferenceSubmit(backend, request, queue)` wraps a
synchronous backend into a job (default background queue when `queue` is `NULL`), so a caller gets a
job either way. A streaming backend reports partial text through `partialResult` (see above).

### Tokenizers (`NFKTokenizer`)

The tokenizer a converted model ships, built from its manifest. A class cluster: byte-level BPE
(`bpe-bytelevel`), its CLIP variant (`clip`, which CLIP and the Stable Diffusion text encoders take),
SentencePiece unigram (`unigram`), or WordPiece (`wordpiece`), per `tokenizer.type`.

```objc
NSData *data = [NSData dataWithContentsOfURL:[dir URLByAppendingPathComponent:@"manifest.json"]];
NSDictionary *manifest = [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
NSError *error = nil;
NFKTokenizer *tokenizer = [NFKTokenizer tokenizerForManifest:manifest directory:dir error:&error];
NSArray<NSNumber *> *ids = [tokenizer encode:@"hello world"];
NSString *text = [tokenizer decode:ids];
```

`encode:` returns the ids for the text alone. A model input's start and end markers and its padding
belong to the model's geometry, so they are added where the context length is known — for the
diffusion path, by `NFKMLXSDPromptTokenizer`.

`decode:` of ids that end inside a character returns the text before it, so a partial decoded at every
step of a stream only grows. Bytes that form no character decode to U+FFFD, as Python's
`decode("utf-8", "replace")` does.

### Tensor conversion (`NFKTensorConversion`, `NFKMLMultiArray`)

RGBA-interleaved float images ↔ planar CHW / HWC tensors with per-channel normalization, and the
`MLMultiArray` bridge most Core ML vision models expect.

```objc
// Normalize an RGBA image (tightly packed floats, 0...1) into a planar [1, 3, H, W] tensor.
NFKTensorSpec spec = NFKTensorSpecMake(width, height, 3);       // defaults: CHW, RGBA order, mean 0 / scale 1
float *tensor = malloc(sizeof(float) * NFKTensorElementCount(spec));
NFKInterleavedToTensor(interleavedRGBA, tensor, spec);

MLMultiArray *array = NFKMultiArrayFromInterleaved(interleavedRGBA, spec, &error);  // [1, 3, H, W] float32
// … run a Core ML model, then read a model output back:
NFKInterleavedFromMultiArray(outputArray, interleavedRGBA, spec);   // NO for an array of another shape; reads by stride
```

### Hugging Face hub (`NFKHFHub`)

Resolve, download, checksum, and cache public model files. The raw hub takes an explicit cache folder;
`+defaultCacheDirectoryURL` is a ready location under Application Support (`InferKit/models`). A
sandboxed host passes its own security-scoped URL instead. The download blocks, so run it off the main
thread — or use the async form.

```objc
NFKHFHub *hub = [NFKHFHub hubWithCacheDirectoryURL:NFKHFHub.defaultCacheDirectoryURL];
NSError *error = nil;
NSURL *localURL = [hub downloadRepo:@"Qwen/Qwen2.5-0.5B-Instruct"
                          revision:nil                          // defaults to main
                              path:@"tokenizer.json"
                            sha256:nil
                             error:&error];                     // blocking; call off the main thread

// Or asynchronously (background queue; Swift imports it as `try await hub.downloadRepo(...)`):
[hub downloadRepo:@"Qwen/Qwen2.5-0.5B-Instruct" revision:nil path:@"tokenizer.json" sha256:nil
completionHandler:^(NSURL *url, NSError *asyncError) { /* ready */ }];
```

The cache has a size limit and a backup setting. Each has a process-wide class default that every new
hub starts from, the hubs the companion factories create included, and a per-hub override. The limit
defaults to `NFKHFHubUnlimitedCacheSize` (-1). Over the limit, a download evicts whole
`<repo>/<revision>` snapshots, least recently used first, and keeps the one it just fetched. Only a
snapshot the hub owns is evicted: one it downloaded into, or one adopted from an older cache. A
pinned snapshot is never evicted. Backup
exclusion defaults to `YES`, because the cache can always be downloaded again: the first download
marks the folder with `NSURLIsExcludedFromBackupKey`, which is Time Machine's sticky exclusion on
macOS and the iCloud backup exclusion on iOS.

```objc
NFKHFHub.defaultCacheSizeLimit = 20LL * 1024 * 1024 * 1024;   // every new hub, companions' included
hub.cacheSizeLimit = NFKHFHubUnlimitedCacheSize;              // this hub only

[NFKHFHub setExcludedFromBackup:YES forURL:folder error:&error];   // any folder, managed or not
[hub pinCachedRepo:@"Qwen/Qwen2.5-0.5B-Instruct" revision:nil error:&error];    // never evicted
[hub adoptCachedRepo:@"org/older-model" revision:nil error:&error];  // cached before 0.4.0
[hub trimCacheToSizeLimitWithError:&error];                   // after lowering a limit
[hub removeCachedRepo:@"Qwen/Qwen2.5-0.5B-Instruct" revision:nil error:&error];
long long bytes = [hub cacheSize];
```

### Library and API version (`NFKInferKit`)

`NFKInferKit.releaseVersion` is the release. `NFKInferKit.APIVersion` is the binary interface, `"major.minor"`:
the major version changes only on an incompatible change to the Objective-C interface or the C ABI,
and the minor version counts additions. The `NFK_API_VERSION_MAJOR` and `NFK_API_VERSION_MINOR` macros
record the headers a client compiled against, so a client that loads the library at run time checks
that the library supports it.

```objc
BOOL supported = NFKInferKit.APIMajorVersion == NFK_API_VERSION_MAJOR
              && NFKInferKit.APIMinorVersion >= NFK_API_VERSION_MINOR;
NSLog(@"InferKit %@, API %@", NFKInferKit.releaseVersion, NFKInferKit.APIVersion);   // "InferKit 0.4.0, API 1.0"
```

[Installation](installation.md#side-by-side-releases) describes the release folders an app installs
and how it picks the newest one it supports.

### Downloading with progress, then removing (`NFKDownload`)

A download is planned first: the hub lists what it would fetch, each file's size and SHA-256, and what
the cache already holds. A repository's listing comes from the Hugging Face API, a URL's size from a
HEAD request, and a catalog model's from its variant's source. A path may be a glob. A gated
repository without an accepted access token fails with `NFKDownloadErrorAuthenticationRequired`.

```objc
NSError *error = nil;
NFKDownloadPlan *plan = [hub planDownloadOfRepo:@"Qwen/Qwen3-0.6B" revision:nil
                                          paths:@[ @"config.json", @"*.safetensors" ] error:&error];
long long remaining = plan.remainingByteCount;      // the bytes the cache lacks
for (NFKDownloadPlanFile *file in plan.files) {
    // file.path, file.byteCount, file.sha256, file.cached
}
```

`downloadWithPlan:` runs the plan as an `NFKDownload`. Its progress handler gets a snapshot at most ten
times a second and at every change of file or state: bytes received and expected overall and per file,
the current file, the transfer rate, and the time remaining. `download.progress` is the same as an
`NSProgress`. Cancelling stops the transfer in flight and leaves no partial file in the cache: a file
streams into a temporary name and moves into place whole. Pausing stops the same way and keeps the
partial file, and the next download of the same files, in this process or after a restart, continues
it with an HTTP Range request; a file that changed in between starts over. A transfer that drops
resumes the same way. The download refuses to start when the plan is larger than `cacheSizeLimit` or
than the volume's free space.

<!-- objc-check: given NFKDownloadPlan *plan = nil; NFKModelSource *source = nil; -->
```objc
NFKDownload *download = [hub downloadWithPlan:plan
                              progressHandler:^(NFKDownloadProgress *progress) {
    double fraction = progress.fractionCompleted;                  // a progress bar
    NSString *file = progress.currentFile.path;
    double rate = progress.bytesPerSecond;
} completionHandler:^(NSURL *localURL, NSError *downloadError) {
    // background queue; localURL is the snapshot folder or the single file
}];
[download pause];                                                  // from a Pause button
[download cancel];                                                 // from a Cancel button

// "Downloaded · 4.2 GB", "Paused · 3.1 GB", and a Delete button. The status reads the cache only.
NFKDownloadStatus *status = [hub downloadStatusForModelSource:source];
long long held = status.byteCount + status.partialByteCount;       // whole files and kept partials
NSString *label = [NSByteCountFormatter stringFromByteCount:status.byteCount
                                                 countStyle:NSByteCountFormatterCountStyleFile];

NFKRemovalPlan *removal = [hub removalPlanForModelSource:source error:&error];
for (NFKCachedFile *kept in removal.keptFiles) {
    // kept.reason: another downloaded model uses the file, or it lies outside the cache
}
NFKRemovalPlan *removed = [hub removeFilesInPlan:removal error:&error];
long long freed = removed.freedByteCount;
```

A removal deletes only downloaded files, all of them or none, and keeps a file another catalog model
whose download is complete still uses. It refuses with `NFKDownloadErrorInUse` while a download in
the process writes into the same snapshot. The app's own settings for the model are not in the cache,
so a removal never touches them.

```swift
let plan = try await hub.planDownload(source: source)
let download = hub.download(plan: plan, progressHandler: { progress in
    // progress.fractionCompleted, progress.currentFile?.path
}, completionHandler: { localURL, error in })
let status = hub.downloadStatus(source: source)            // .complete, .partial, .absent
let removed = try await hub.removeFiles(in: try hub.removalPlan(source: source))
```

### Converting a model (`Tools/inferkit-convert`)

Convert a Hugging Face causal-LM checkpoint to a Core ML model directory for
`NFKCoreMLLanguageBackend`. See [the tool's README](../Tools/inferkit-convert/README.md).

```bash
cd Tools/inferkit-convert
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python convert.py --model Qwen/Qwen2.5-0.5B-Instruct --output ./out --quantize int8
```

## Testing without weights

`NFKPassthroughBackend` returns its inputs as outputs (optionally remapping keys), so an effect
renders its source unchanged when no model is present and tests stay green.

```objc
NFKPassthroughBackend *backend = [NFKPassthroughBackend backend];
backend.outputMap = @{ NFKOutputImage: NFKInputImage };        // each output key maps to an input key
NFKInferenceResult *result = [backend runInferenceForRequest:request error:NULL];
```

## Running notes

- Run inference off the main/render thread; cache results by frame.
- MLX evaluation needs its Metal library, which the Xcode build system bundles but a plain CLI
  `swift build`/`swift test` does not. Build and test the MLX companion with
  `xcodebuild test -scheme InferKitMLX -destination 'platform=macOS' -skipPackagePluginValidation`.
- `NFKCoreMLLanguageBackend` needs macOS 15 / iOS 18 (Core ML state); `NFKFoundationModelsBackend`
  needs macOS 26 / iOS 26 with Apple Intelligence.
