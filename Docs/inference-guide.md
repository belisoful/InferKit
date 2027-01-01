# On-device and remote inference with InferKit

InferKit is a hub for inference on Apple platforms. One backend protocol,
[`NFKInferenceBackend`](../Sources/InferKit/include/InferKit/NFKInferenceBackend.h), fronts several
engines: a converted local Core ML language model, an MLX language model read straight from its
Hugging Face release, Apple's on-device Foundation Model, a named remote provider (OpenAI-compatible or
Anthropic), and the MLX image, audio, video, and music models. A caller writes one request and swaps
the engine underneath.

This guide covers the contract, each text engine, how to use Apple's Foundation Models framework
(streaming, multi-turn, tool calling, structured output) both directly and through InferKit, and where
the toolkit is going. [Examples](examples.md) has a compiled snippet for every backend and modality;
[Companion packages](companions.md) has the full MLX model gallery.

## Contents

- [The one contract](#the-one-contract)
- [Managing a model's memory](#managing-a-models-memory)
- [Backends at a glance](#backends-at-a-glance)
- [Running a language model locally (Core ML)](#running-a-language-model-locally-core-ml)
- [Running a language model locally (MLX)](#running-a-language-model-locally-mlx)
- [Downloading models](#downloading-models)
- [Apple's Foundation Models](#apples-foundation-models)
  - [Availability](#availability)
  - [Choosing the model](#choosing-the-model)
  - [Text generation and options](#text-generation-and-options)
  - [Streaming](#streaming)
  - [Multi-turn conversation](#multi-turn-conversation)
  - [Tool calling: app tools for the model](#tool-calling-app-tools-for-the-model)
  - [Structured output](#structured-output)
  - [What a failure means](#what-a-failure-means)
  - [What stays Swift](#what-stays-swift)
  - [The provider bridge](#the-provider-bridge)
- [Remote providers](#remote-providers)
- [Serving a model to other machines](#serving-a-model-to-other-machines)
- [Models as tools](#models-as-tools)
- [Speech in, text out](#speech-in-text-out)
- [Live sources](#live-sources)
- [Optional engines discovered at runtime](#optional-engines-discovered-at-runtime)
- [Choosing and combining engines](#choosing-and-combining-engines)
- [Roadmap](#roadmap)

## The one contract

Every engine consumes an [`NFKInferenceRequest`](../Sources/InferKit/include/InferKit/NFKInferenceRequest.h)
and returns an [`NFKInferenceResult`](../Sources/InferKit/include/InferKit/NFKInferenceResult.h):

- **inputs** — the conditioning content and media, keyed by name. Text engines read `NFKInputPrompt`
  (a string) or `NFKInputMessages` (an OpenAI-style `[{role, content}]` array).
- **parameters** — scalar controls. Text engines read `NFKParameterTemperature`, `NFKParameterTopP`,
  `NFKParameterTopK`, `NFKParameterMaxTokens`, `NFKParameterRepetitionPenalty`,
  `NFKParameterStopSequences`, and `NFKParameterSeed`. Each engine honors the subset it can and
  ignores the rest. A remote engine reads them under its own spelling, which the backend writes
  (`NFKParameterMaxTokens` goes out as `max_tokens`), so one request carries the same meaning to an
  in-process model and to a service.
  The repetition penalty covers the prompt's tokens and the reply's: a positive score is divided by it and
  a negative one multiplied. A stop sequence ends the reply before its first match, and the reply does not
  hold it. On the MLX backends a stop sequence inside the reasoning or a tool call ends nothing, and
  `NFKOutputFinishReason` is `stop`.
  `NFKParameterReasoningEffort` asks a reasoning model how hard to think, in the three levels
  `NFKReasoningEffortLight`, `NFKReasoningEffortModerate`, and `NFKReasoningEffortDeep`.
- **outputs** — the result, keyed by name: `NFKOutputText` (a string), `NFKOutputStructured` (a
  dictionary), `NFKOutputEmbedding`, `NFKOutputImage`, `NFKOutputAudio`, `NFKOutputVideo`, and the
  typed lists (`NFKOutputDetections`, `NFKOutputPose`, `NFKOutputClassifications`,
  `NFKOutputSegments`). A reasoning model adds `NFKOutputReasoning` (the chain it showed) and
  `NFKOutputUsage` (the turn's token counts, keyed by `NFKUsageInputTokens`, `NFKUsageCachedTokens`,
  `NFKUsageOutputTokens`, and `NFKUsageReasoningTokens`). A count the provider leaves out is absent
  rather than zero. A run whose provider states its price adds `NFKOutputCost`: the amount
  (`NFKCostAmount`), its currency (`NFKCostCurrency`), and whether it was charged, is a list price, or is
  an estimate (`NFKCostBasis`). See [What a run cost](#what-a-run-cost).

A generated movie, and the WAV file LTX-2 returns beside its movie, is written to the temporary directory
under a unique name. The caller owns the file: move it to keep it, or delete it once it is used.

A lone `NFKInputPrompt` reaches an MLX language model in one of two forms. `NFKMLXLanguageBackend`,
`NFKMLXDecoderBackend`, `NFKMLXDeepSeekBackend`, `NFKMLXGraniteBackend`, `NFKMLXNemotronBackend`,
`NFKMLXMambaBackend`, `NFKMLXGemmaBackend`, `NFKMLXGemma3Backend`, and `NFKMLXT5Gemma2Backend` read the
text as written, with no chat turn around it. `NFKMLXGemma3nBackend`, `NFKMLXGemma4MultimodalBackend`,
`NFKMLXPhi4MMBackend`, `NFKMLXVisionChatBackend` (Qwen3-VL, Pixtral, and SmolVLM2), and
`NFKMLXSa2VABackend` read it as one user turn in the release's chat format. To ask an instruct release a
question, pass `NFKInputMessages` with one user message to a backend that reads it.

The vocabulary lives in [`NFKInferenceKeys.h`](../Sources/InferKit/include/InferKit/NFKInferenceKeys.h).
A backend maps the shared keys to its provider's own names and ignores what it does not use. The keys
with a single natural type have typed accessors (`result.text`, `result.structured`,
`result.embedding`, `result.toolCalls`, `request.prompt`, `request.messages`), each returning nil on
a type mismatch rather than crashing.

A failure is an `NSError` in `NFKInferenceErrorDomain`, and the code says what to do about it:
`kNFKError_InferenceNotReady` (wait, the engine is loading or unavailable),
`kNFKError_InferenceMissingInput` (a key is absent), `kNFKError_InferenceUnsupported` (the engine
cannot take this request as written), `kNFKError_InferenceUnreadableInput` (an input is present and
cannot be read: a missing or damaged file, data in no format the engine decodes, or an empty clip), `kNFKError_InferenceRefused` (the engine declined the content,
so retrying gives the same answer), `kNFKError_InferenceRateLimited` (back off and try later),
`kNFKError_InferenceContextExceeded` (the prompt fills the model's context or the run's window, with the
prompt's tokens under `NFKErrorPromptTokenCountKey` and the limit under `NFKErrorContextLimitKey`: shorten
it), `kNFKError_RemoteUnreachable` (nothing answered), and `kNFKError_InferenceBackendFailure` for the
rest. An engine that wraps another framework keeps the original error under `NSUnderlyingErrorKey`.

A backend states what it acts on. `supportedParameterKeys` and `supportedInputKeys` are optional
members of the protocol: a caller that has to know in advance reads them, a router picks the engine
that honors the key a request needs, and the Foundation Models bridge derives Apple's capabilities
from them. A backend that declares nothing is used the way it always was, since a request carries
whatever keys a caller sets and a backend ignores the ones it does not implement.

Inference is multi-second, so run it off the render thread. `runInferenceForRequest:error:` blocks;
`submitInferenceJobForRequest:` returns an [`NFKInferenceJob`](../Sources/InferKit/include/InferKit/NFKInferenceJob.h)
that reports progress, streams partial results (`partialResult`), and cancels. A backend whose decode
settles only at its end (a beam-search translator, Sa2VA) reports progress without a partial result. The
asynchronous path runs at user-initiated quality of service, so a decode loop is not scheduled onto the
efficiency cores.

```objc
NFKInferenceRequest *request =
    [NFKInferenceRequest requestWithInputs:@{ NFKInputPrompt: @"Explain diffraction in one sentence." }
                                parameters:@{ NFKParameterMaxTokens: @64 }
                            outputModality:NFKModalityText];
NFKInferenceJob *job = NFKInferenceSubmit(backend, request, NULL);
job.progressHandler = ^(NFKInferenceJob *j) {
    NSString *sofar = [j.partialResult outputForKey:NFKOutputText];   // streamed text
    // update UI
};
job.completionHandler = ^(NFKInferenceJob *j) {
    NSString *text = [j.result outputForKey:NFKOutputText];
};
```

## Managing a model's memory

A backend that holds a model can free it and keep everything it needs to load it again. The protocol's
optional members state the contract, and a function for each reaches any backend:

- `unload` (`NFKInferenceUnload`) frees the model's weights and caches. The next run, or
  `prepareWithError:` (`NFKInferencePrepare`), loads them again from the same source. The identifier,
  the declared keys, and `isReady` keep their answers meanwhile.
- `isLoaded` (`NFKInferenceIsLoaded`) is NO from the unload until the next load. A backend without the
  member reads as loaded while it is ready.
- `residentByteCount` (`NFKInferenceResidentByteCount`) is what the loaded model holds: the rise in the
  runtime's allocated memory over the load, measured with the weights read. It is 0 while the model is
  unloaded and from a backend that measures nothing.
- `peakByteCount` (`NFKInferencePeakByteCount`) is the most the load needed at once, which can exceed
  what the model keeps. It stays after an unload, so an app knows what loading again costs.

An unload never cuts a run. With no run in flight, the model is freed before `unload` returns. With runs
in flight, `unload` returns at once and the model is freed when the last of them ends; a run's
completion handler may call it. A backend that cannot load its model again, such as one built from
objects in memory, keeps the model and reads as loaded. The readings cover the whole process, so work
that overlaps a load falls into its figures. `modelInfo` carries the last load's figures under
`NFKModelInfoResidentBytes` and `NFKModelInfoPeakBytes`, and a server reports them for each hosted
model. A backend that knows how the load held its weights adds `NFKModelInfoResidency`, such as
`paged` for a mixture whose routed experts stayed in the release.

<!-- objc-check: given NSInteger budget = 0; -->
```objc
NSInteger resident = NFKInferenceResidentByteCount(backend);
if (resident > budget) {
    NFKInferenceUnload(backend);              // the backend stays configured; a later run loads again
}
NFKInferencePrepare(backend, &error);         // or load ahead of the next run, off the main thread
```

In InferKitMLX, every model that `NFKMLXModelRegistry`, `NFKMLXHub`, or an asynchronous download
factory builds from a weights file or a release directory implements the members. The module, matting,
speech, generation, and language backends keep their class; any other model arrives wrapped in
`NFKMLXReloadableBackend`, whose `wrappedBackend` reaches the model's class while it is loaded and is nil
while it is unloaded. A model built by a direct synchronous factory call reloads only when it is wrapped
in `NFKMLXReloadableBackend`.

## Backends at a glance

The core ships only backends built on Apple frameworks, with no third-party dependency. The three
companion packages add engines the core cannot host, without raising the core's platform floor.

| Backend | Where | Runs | Notes |
| --- | --- | --- | --- |
| `NFKCoreMLLanguageBackend` | core | A converted Core ML LLM, on device | Streaming, chat templates, chunked prefill, int8. macOS 15 / iOS 18. |
| `NFKMLXLanguageBackend` | `InferKitMLX/` | A Hugging Face LLM release, on device through MLX | Qwen3 / Llama dense decoders, Gemma 4, the Qwen3.5 hybrid, the Codestral-Mamba SSM, the Granite 4.0-H and Nemotron Nano 2 hybrids, each at reference parity. Cache window and quantization, chunked prefill, ChatML. Apple Silicon, macOS 14 / iOS 17. |
| `NFKFoundationModelsBackend` | `InferKitFoundationModels/` | Apple's on-device system model, or Private Cloud Compute (macOS 27 / iOS 27) | Streaming, multi-turn, tool calling, structured output. macOS 26 / iOS 26, Apple Intelligence. |
| `NFKVisionTextBackend` | core | Apple's text recognition | An image in, the reading under `NFKOutputText` and a detection per line. No weights, no download. |
| `NFKVisionSegmentationBackend` | core | Apple's subject, person, and saliency masks | `NFKOutputMask`. The subject mask needs macOS 14, the person mask macOS 12. |
| `NFKVisionPoseBackend` | core | Apple's body and hand pose | `NFKOutputPose`, normalized top-left like every other engine. |
| `NFKVisionFaceBackend` | core | Apple's face detector and landmarks | `NFKOutputDetections` plus landmarks under `NFKOutputPose`. |
| `NFKVisionFeaturePrintBackend` | core | Apple's image embedding | `NFKOutputEmbedding`, for image-to-image similarity. No text tower. |
| `NFKVisionClassificationBackend` | core | Apple's scene taxonomy | `NFKOutputClassifications`, filtered by confidence or by Vision's precision-recall curve. Vision names classes by label alone, so `classIndex` is -1. |
| `NFKVisionAnimalBackend` | core | Apple's cat and dog detector | `NFKOutputDetections`. The species the installed revision knows, which is two, named by label with `classIndex` -1. |
| `NFKVisionRectangleBackend` | core | Apple's rectangles, documents, and barcodes | `NFKOutputDetections` carrying four corners; a barcode's payload is its label. |
| `NFKVisionMeasurementBackend` | core | Apple's aesthetics score and horizon | Named readings under `NFKOutputStructured`. The horizon angle stays in Vision's space, because its transform is applied to pixels. |
| `NFKVisionContourBackend` | core | Apple's contour tracing | `contours` under `NFKOutputStructured`, each a normalized point list. |
| `NFKVisionRegistrationBackend` | core | Apple's frame alignment | Two frames in, the translation or the homography under `NFKOutputStructured`, in pixels from the top-left like every other engine. |
| `NFKVisionCoreMLBackend` | core | A Core ML model through Vision | Vision resizes and crops the image the model's way; `NFKCoreMLBackend` is the path for tensors a caller builds. A classification's `classIndex` is its label's index in the model's class labels. |
| `NFKVisionTrackingBackend` | core | Apple's object tracking | Stateful: a box to start, under `NFKVisionTrackingParameterRegion` or `startTrackingBoundingBox:`, a frame per run, the new position under `NFKOutputDetections`. A trajectory's equation is stated in the normalized top-left space its points are in. |
| `NFKSoundClassificationBackend` | core | Apple's everyday-sound classifier | A segment per window under `NFKOutputSegments`, the clip's best guesses under `NFKOutputClassifications`, named by label with `classIndex` -1. |
| `NFKSpeechSynthesisBackend` | core | Apple's speech voices | Text in, an `NFKAudioAsset` (a .caf file with its rate, channels, and duration) out, the contract the remote and MLX voices answer. `rate` is AVFoundation's 0 (slowest) to 1 (fastest), 0.5 by default. |
| `NFKTextEmbeddingBackend` | core | Apple's word and sentence vectors | `NFKOutputEmbedding` from NaturalLanguage, with no model to ship. |
| `NFKVideoToolboxBackend` | core | Apple's neural video processors | Upscaling, interpolation, and the temporal noise filter (macOS 26), optical flow and motion blur (macOS 15.4). Apple silicon, no Simulator. The flow map is smaller than the frame; sample it in normalized coordinates. |
| `NFKVisionDocumentBackend` | `InferKitAppleSwift/` | Apple's document reader | Transcript plus paragraphs, lists, and tables. Swift-only in Vision, so it needs the companion. macOS 26. |
| `NFKVisionSmudgeBackend` | `InferKitAppleSwift/` | Apple's lens-smudge judgement | One classification labeled `smudge`. macOS 26. |
| `NFKVisionIterativeSegmentationBackend` | `InferKitAppleSwift/` | Apple's prompted segmenter | A mask from a seed point or box, refined by included and excluded points, as SAM takes a prompt. Runs a downloaded model. macOS 27. |
| `NFKSpeechAnalyzerBackend` | `InferKitAppleSwift/` | Apple's newer speech stack | Per-range segments. `prepare()` installs the locale's assets. macOS 26. |
| `NFKTranslationBackend` | `InferKitAppleSwift/` | Apple's on-device translation | `NFKParameterTargetLanguage` in, `NFKOutputText` out. The pair's model is installed by the system. macOS 26. |
| `NFKSpeechRecognitionBackend` | core | Apple's speech recognizer | `NFKInputAudio` in, the transcription and per-word segments out. Needs the user's consent. |
| `NFKRemoteBackend` | core | An OpenAI-compatible endpoint | Twelve named presets, hosted and local (Ollama, LM Studio, llama.cpp, vLLM). Foundation-only. |
| `NFKAnthropicBackend` | core | Anthropic's Messages API | Its own backend, because the protocol differs; the same request shape. |
| `NFKTypeSafeBackend` | core | TypeSafe AI's System One API (Jev) | Typed decisions rather than text: `NFKInputState` + `NFKInputQuestions` in, `NFKDecisionAnswer`s under `NFKOutputAnswers` out. |
| `NFKOpenAIDecisionsBackend` | core | OpenAI's Decisions API | The request `NFKTypeSafeBackend` reads, answered by `gpt-6-luna`; images ride beside the state, and a declined question comes back with `refused` set. |
| `NFKGeminiDecisionsBackend` | core | Gemini's Decisions API | The request `NFKTypeSafeBackend` reads, answered by `gemini-decision-1`; images, audio, video, and PDFs ride beside the state as content blocks. |
| `NFKRemoteTranscriptionBackend` | core | An OpenAI-compatible audio→text (Whisper) endpoint | `NFKInputAudio` in, `NFKOutputText` out. |
| `NFKRemoteEmbeddingBackend` | core | An OpenAI-compatible embeddings endpoint | `NFKInputPrompt` in, `NFKOutputEmbedding` out; batches through `embeddingsForTexts:error:`. |
| `NFKRemoteSpeechBackend` | core | An OpenAI-compatible text→speech endpoint, and ElevenLabs' audio routes | `NFKInputPrompt` in, an `NFKAudioAsset` (WAV by default) under `NFKOutputAudio`. A voice is required. On ElevenLabs the request also picks dialogue, sound effects, music, the voice changer, or audio isolation. |
| `NFKRemoteImageBackend` | core | OpenAI-compatible image generation and edits | Prompt → image; `NFKInputImage` → edit; `+ NFKInputMask` → inpaint. 32BGRA `CVPixelBuffer` under `NFKOutputImage`. |
| `NFKBlackForestLabsBackend` | core | Black Forest Labs' FLUX API (job-style) | Prompt, images, a mask, or a video → an image under `NFKOutputImage` or an `NFKVideoAsset` under `NFKOutputVideo`; the model name is the endpoint's path (`flux-3.1-image`, `flux-3.1-video`, `flux-tools/erase-v1`). |
| `NFKRemoteVideoBackend` | core | A hosted video service (job-style): Gemini Veo (Sora-compatible or native), xAI, Together, OpenRouter, OpenAI | Prompt, first and last frame, reference images, or a source clip to edit or extend → an `NFKVideoAsset` under `NFKOutputVideo` (every clip under `NFKOutputVideos`); `apiStyle` picks the service's wire shape; submit, poll, download on `NFKAsyncGenerationBackend`. |
| `NFKRemoteResponsesBackend` | core | A Responses API endpoint (OpenAI, xAI, Groq, DeepSeek, OpenRouter, local runners) | Text, images, files → text, reasoning summaries, function calls, service-run tools (web search, code, image generation, OpenAI's video reader), citations; audio and a local clip the model reads parts of (`readsVideoLocally`) on OpenAI; background jobs, reasoning to a deadline (`NFKParameterReasoningDeadline`), more input to a running reply (`submitSteerableJobForRequest:`), and continuation by response id. |
| `NFKGeminiGenerateContentBackend` | core | Gemini's generateContent API (Google, OpenCode Zen and Go) | Text, images, audio, video, PDFs → text, thought summaries, function calls, structured output, grounding citations; replays its own parts with their thought signatures. |
| `NFKGeminiInteractionsBackend` | core | Gemini's Interactions API | Text, images, audio, video, PDFs → text, images, speech, music, a transcription with speakers, or video, chosen by `outputModality`. `agentName` runs Google's Deep Research (a cited report) or Antigravity (code and files in a hosted sandbox) agents. |
| `NFKGeminiVoiceLibrary` | core | Gemini's Voices API | Lists the prebuilt and custom voices, designs a voice from a description, remixes an existing voice, replicates one from a recording, and deletes a stored one. Its voice identifiers are what `NFKGeminiInteractionsBackend` speaks with. |
| `NFKGeminiEnvironmentStore` | core | Gemini's Environments API | Lists an Antigravity agent's sandbox files, reads what the agent wrote (a file's bytes or a directory as a tar), writes files in, and deletes the sandbox. |
| `NFKRemoteCompletionBackend` | core | A raw completion or fill-in-the-middle endpoint | `NFKInputPrompt` (+ `NFKInputSuffix`) → the continuation or the code between. |
| `NFKRemoteOCRBackend` | core | Mistral OCR | A PDF or image → markdown per page, a schema filled from the document, the page images. |
| `NFKRemoteClassifierBackend` | core | Mistral classifiers, vLLM `/classify` | Text or a conversation → `NFKClassification`s. |
| `NFKRealtimeSession` | core | A realtime WebSocket (OpenAI Realtime and GPT-Live, xAI, Gemini Live, Live Interactions, and Lyria, Mistral, Together, vLLM, Meta), or WebRTC for GPT-Live with video, through a libwebrtc build the app embeds (`NFKWebRTCRuntime`) | Live speech ↔ speech, full-duplex voice, streaming transcription and speech, live translation, live music; audio, text by kind, and tool calls arrive on handlers. A session object, not a backend. |
| `NFKRemoteTokenCounter` | core | Anthropic, Gemini, xAI, Meta, llama.cpp counting | A request → its token count, and the ids where the service returns them. A counting object, not a backend. |
| `NFKRemoteFileStore` | core | OpenAI-shape, Anthropic, and Gemini Files APIs | Upload, list, download, and delete; an `NFKRemoteFile` under a document or image key goes out as a file reference. A storage object, not a backend. |
| `NFKRemoteRetrievalStore` | core | OpenAI vector stores, xAI collections, Gemini file search stores, Mistral libraries | Create, fill, list, and delete stores; search → `NFKRetrievalMatch`es where the service searches directly. A storage object, not a backend. |
| `NFKPricedBackend` | core | Any backend, at a price | Quotes a run, refuses one over a limit, and reports what it cost. |
| `NFKModelPrice` | core | OpenAI, Anthropic, xAI, Gemini, DeepSeek, OpenRouter | A model's token prices, and what a run's token counts come to. |
| `NFKRemoteUsageReporter` | core | Anthropic, OpenAI, xAI, OpenRouter, DeepSeek, Mistral, Black Forest Labs reporting | Usage buckets, spend in dollars, and balances. Read only; most calls take an administrative key the app's user supplies. |
| `NFKRemoteModerationBackend` | core | An OpenAI-compatible moderation endpoint | Text (and an image) → per-category `NFKClassification`s and the verdict under `NFKOutputStructured`. |
| `NFKRemoteReranker` | core | A hosted rerank endpoint | `NFKInputPrompt` + `NFKInputDocuments` in, `NFKRerankScores` and `NFKRerankRankedIndices` under `NFKOutputStructured` out, as the on-device rerankers answer. |
| `NFKRemoteInferKitBackend` | core | A model another InferKit process serves | The whole request and result cross the server's native route. |
| `NFKInferenceServer` | core | Hosts any backend for other machines | OpenAI-compatible routes plus a native route. Found by address or Bonjour. A serving object, not a backend. |
| `NFKAsyncGenerationBackend` | core | A submit → poll → fetch generation service | Subclass and fill in the five request-shape methods. |
| `NFKCoreMLBackend` | core | A Core ML image/tensor model | Image and MLMultiArray I/O; `NFKComputePlan` reports where each operation lands. |
| `NFKMLXBackend` | `InferKitMLX/` | A bundled Stable Diffusion release | Text-to-image / image-to-image. SD 1.5, SD 2.1 base, or SDXL-Turbo, at end-to-end parity. |
| `NFKMLXLayaBackend` | `InferKitMLX/` | Laya, the open Jev, on device | The request `NFKTypeSafeBackend` reads, answered by a ModernBERT decision head: `NFKInputState` + `NFKInputQuestions` in, `NFKDecisionAnswer`s under `NFKOutputAnswers` out. Three variants at reference parity; a head fine-tune ships with it. |
| `NFKMLXDecisionBackend` | `InferKitMLX/` | The community Jev reproductions and pplx-decider, on device | The same request, answered by `NFKMLXOpenJevDeBERTa` (one DeBERTa-v3 pass over the state and every question), `NFKMLXOpenJev` (a LoRA-adapted Qwen3.5 scoring each candidate), or `NFKMLXPplxDecider` (Perplexity's fine-tuned Qwen3.5-4B or Qwen3.8-27B reading every question in one pass). Each at reference parity, each with a fine-tune. |
| `NFKMLXWhisperBackend` | `InferKitMLX/` | Whisper, on device | Tiny through large-v3, optional timestamps under `NFKOutputSegments`. |
| `NFKMLXMusicBackend` | `InferKitMLX/` | MiniMax Music 3 | `NFKInputPrompt` + `NFKInputLyrics` → stereo 44.1 kHz audio. Restrictive weight license. |
| `NFKMLXModuleBackend` / `MattingBackend` / `TensorBackend` / `DiffusionBackend` / `SpeechBackend` / `VideoBackend` | `InferKitMLX/` | A bring-your-own MLX model | The InferKit contract around a forward closure; the shipped model gallery is built on these. |
| `NFKPassthroughBackend` | core | Nothing — returns inputs | Keeps builds and tests green with no weights. |

The MLX image backends share `NFKMLXImageBridge`, which converts a `CGImage` **or an `MTLTexture`** to
and from `MLXArray` in either direction (alpha-preserving), so a Metal render pipeline passes textures
straight through.

## Running a language model locally (Core ML)

Two steps: convert a model once, then run it. [Core ML language models](coreml-llm.md) is the
full walkthrough.

**Convert** a Hugging Face causal-LM checkpoint to a Core ML model directory with the offline tool in
[`Tools/inferkit-convert`](../Tools/inferkit-convert). It writes a stateful multifunction
`model.mlpackage` (KV cache as Core ML state; a `decode` function and a `prefill` function sharing
the weights), the tokenizer files, and a `manifest.json`. Validated architectures: `llama`, `qwen2`,
`mistral`, `gemma2`, `phi3`, `stablelm`, `starcoder2`, `gpt2`. Mixture-of-experts models do not
convert; see the MLX path for where that is heading.

```bash
cd Tools/inferkit-convert
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python convert.py --model Qwen/Qwen2.5-0.5B-Instruct --output ../../Local/models/qwen --quantize int8
```

**Run** the directory through `NFKCoreMLLanguageBackend`:

```objc
NSURL *dir = [NSURL fileURLWithPath:@"…/qwen"];
NFKCoreMLLanguageBackend *backend = [NFKCoreMLLanguageBackend backendWithModelDirectoryURL:dir];
NSError *error = nil;
[backend prepareWithError:&error];

NSArray *messages = @[ @{ @"role": @"user", @"content": @"Name one color." } ];
NFKInferenceRequest *request =
    [NFKInferenceRequest requestWithInputs:@{ NFKInputMessages: messages }
                                parameters:@{ NFKParameterMaxTokens: @64, NFKParameterTemperature: @0 }
                            outputModality:NFKModalityText];
NFKInferenceResult *result = [backend runInferenceForRequest:request error:&error];
NSString *reply = [result outputForKey:NFKOutputText];   // "One color is blue."
```

The backend owns everything Core ML does not: tokenization (byte-level BPE, SentencePiece unigram, or
WordPiece per the manifest), the autoregressive sampling loop, chat-template rendering for
`NFKInputMessages`, and turn-stop at the assistant boundary. It prefills a prompt in chunks through
the `prefill` function and decodes token by token. `computeUnits` selects the Core ML compute units.
`MLComputeUnitsAll` is the default and the fastest measured; a compute plan shows the converted
model placed on the GPU rather than the Neural Engine, because a multifunction package takes one
placement decision and the single-token decode function is not Neural Engine eligible.
[`NFKComputePlan`](../Sources/InferKit/include/InferKit/NFKComputePlan.h) is how to measure that for
any model rather than assume it.

## Running a language model locally (MLX)

`InferKitMLX/` reads a released Hugging Face directory directly: its `config.json`, tokenizer files,
and safetensors shards. The module's parameter names are the checkpoint's, so nothing is remapped, and
a raw PyTorch `.pth`/`.bin` loads through the native checkpoint reader with no Python toolchain.

Nine decoder families are implemented, each measured against `transformers`' own implementation on
released weights: the dense decoder Qwen3 and Llama share (`NFKMLXLanguage`), which also reads the
Qwen3-MoE, Qwen2-MoE, Mixtral, and gpt-oss mixtures of experts through a routed feed-forward, Gemma 3
(`NFKMLXGemma3`, with the 4B's vision tower for an image beside the text), Gemma 4
(`NFKMLXGemmaLanguage`), the Qwen3.5 / 3.6 / 3.8 hybrid with its gated delta-rule recurrence
(`NFKMLXHybridLanguage`), Qwen4-Exp (`NFKMLXQwen4Exp`, which Qwen3.8-Flash-Next is the released 180B
instance of: hyper-connections in place of the residual stream, a per-layer embedding over hashed
n-grams, and a sparse-attention indexer choosing what each query may see), and DeepSeek V4's latent
attention over a mixture of experts (`NFKMLXDeepSeek`, which also reads V4.1), and the Codestral-Mamba
state-space decoder whose every layer is a selective scan rather than attention (`NFKMLXMamba`, the
toolkit's first state-space model, at released-weight parity — Codestral-Mamba-7B fits at bfloat16, so
it is measured numerically on the real weights, not by shape alone), and the Granite 4.0-H hybrid whose
Mamba scan and grouped-query attention interleave (`NFKMLXGraniteHybrid`, at released-weight parity on
granite-4.0-h-1b, the routed mixture of experts on the MoE sizes measured at a small configuration; it
reuses the Codestral selective-scan mixer), and the Nemotron Nano 2 hybrid whose Mamba scan, ReLU-squared
feed-forward, and grouped-query attention interleave (`NFKMLXNemotronH`, tiny-config logit cosine 1.0 and
structural parity across all 341 tensors of Nemotron-Nano-9B-v2; it too reuses the Codestral mixer, its
gated norm grouped by `n_groups`). Qwen4-Exp and DeepSeek are
measured at a small configuration and held to their releases by shape, because those releases do not
fit a 32 GB machine. V4.1's decoder, its image tower, its DSpark draft stack and its incremental
decode all run at reference parity; `NFKMLXDeepSeek.backend(directoryURL:)` derives the collapsed
token map its n-gram memory hashes over from the release's own tokenizer, and refuses a
configuration handed none rather than hashing over raw ids.

```swift
let backend = try NFKMLXLanguage.backend(directoryURL: releaseDirectory)
let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "Explain diffraction in one sentence."])
let text = try backend.runInference(for: request).text
```

```objc
id<NFKInferenceBackend> backend = [NFKMLXLanguage backendWithDirectoryURL:releaseDirectory error:&error];
NFKInferenceRequest *request =
    [NFKInferenceRequest requestWithInputs:@{ NFKInputMessages: messages }
                                parameters:@{ NFKParameterMaxTokens: @256,
                                              NFKMLXGenerationParameterKey.chatTemplate: @"chatml",
                                              NFKMLXGenerationParameterKey.contextWindow: @4096 }
                            outputModality:NFKModalityText];
```

The generation options beyond the core's sampling parameters are `NFKMLXGenerationOptions` in Swift
and the `NFKMLXGenerationParameterKey` request keys in Objective-C, the same set either way:

- **`contextWindow`** bounds the key-value cache by dropping the oldest positions. Exact while the
  conversation fits inside the window; an approximation past it, so off by default.
- **`cacheQuantization`** stores the cache at 2 to 8 bits per element, with the keys
  grouped per channel along the sequence (the layout that keeps their precision; `keyAxis`). 8-bit was
  measured to track the full-precision logits at cosine above 0.99.
- **`prefillChunkSize`** runs a long prompt through the cache in slices, bounding the attention peak.
  Exact, pinned by a test against the single-pass result.
- **`chatTemplate`** renders `NFKInputMessages` in ChatML with the release's own special tokens, which
  is what an instruct release was trained on. Off by default, because a base model wants plain text.
- **`reusesPromptCache`**, on by default, keeps the key-value cache between requests, so a
  conversation's next turn prefills only what it adds. Exact, since the cache rolls back to where the
  prompts diverge. A request continues the conversation its `NFKParameterConversationKey` names
  (OpenAI's `prompt_cache_key` on a served chat route), or, naming none, the kept conversation its
  prompt shares the longest prefix with, so a server answering several chats at once keeps each one's
  prefix whatever its clients send. The caches share `conversationCacheByteBudget`, by default what
  the memory beside the model affords after one run's cache, and the least recently used are written
  to `conversationSpillDirectoryURL` (a directory under the user's caches, 8 GiB) and read back by a
  later request, after a restart too. Set `reusesPromptCache` to NO on a request to keep nothing. The Gemma 3
  and DeepSeek backends keep conversation caches the same way; DeepSeek continues only a prompt that
  extends the last one by at least its largest compression ratio.
- **`draftTokens`**, with a backend built from a main release and a draft release, decodes
  speculatively: the draft proposes, the model verifies in one pass, and the output is the model's own.
- **`jsonOutput`** and **`choices`** constrain sampling through a grammar mask, so the reply is
  well-formed JSON or exactly one of a fixed set of answers. **`jsonSchema`** (filled from the core's
  `NFKParameterJSONSchema` request parameter, the same key the remote backends read) narrows the grammar
  to a JSON Schema, so the keys, the types, the enumerations, and the array bounds are guaranteed too;
  JSON that was asked for comes back parsed under `NFKOutputStructured` beside the text.
- **`reasoningFormat`** names the markers a reasoning release wraps its chain in, so the chain comes
  back under `NFKOutputReasoning` and `NFKOutputText` holds the answer alone. Without it the markers
  come from the release's chat template, which is where they are written: `<think>` and `</think>` in
  the Qwen3 family, the harmony channels in gpt-oss, and the `<|channel>thought` … `<channel|>` channel
  in Gemma 4.

`NFKParameterReasoningEffort` binds the reasoning variables the release's own template reads, so one
core key reaches each family: Qwen3 and Gemma 4 test an `enable_thinking` flag, which the lightest
level turns off, and gpt-oss writes a `reasoning_effort` level into its system message. The template is
the only thing that takes the level, so a request that names one without a Jinja template is refused,
and a model that does not reason refuses it outright. The Gemma 4 backends (`NFKMLXGemmaBackend` and
`gemma4-multimodal`) take the level on a conversation: without one, or at the lightest, the release
answers directly, and at any other level it thinks first and the thinking comes back under
`NFKOutputReasoning`.

Every run reports `NFKOutputUsage`: the prompt's tokens, what a retained prompt cache served, the
reply's tokens, and the chain's share of them where a reasoning format applied. Measured on the
released Qwen3-0.6B, "What is 2 + 2?" costs 19 input tokens and 156 output tokens, 147 of them the
chain; at `NFKReasoningEffortLight` the same question costs 8 output tokens and no chain.

Generation stops at the release's end-of-sequence token unless the request names its own stop tokens.

Two things are refused rather than approximated, because both load cleanly and produce fluent
nonsense: a mixture-of-experts or hybrid config handed to the dense loader, and a `rope_scaling` kind
the port does not implement (`dynamic`, `longrope`; `linear`, `yarn`, and `llama3` are implemented).
A release whose weights exceed the memory budget is refused before any are materialized
(`NFKMLXReleaseWeights.verifyFits`), and `NFKMLXModelSizing` derives the context window from what the
machine can hold and reports the decode rate memory bandwidth allows. `NFKMLXQuantization` packs a
model's linear layers to 2 to 8 bits for a release that would not otherwise fit.

The [MLX language section of the examples](examples.md#local-on-device-through-mlx-nfkmlxlanguagebackend-swift)
shows each option in use.

## Downloading models

Weights download at runtime into the `NFKHFHub` cache, `<cache>/<repo>/<revision>/<path>`. A file
reaches its place only whole, so an interrupted download leaves no half-written weights behind. Three
calls cover what an app shows for a model:

- Plan → `planDownloadOfRepo:revision:paths:error:` (or `…OfURL:`, `…OfModelSource:`) lists what a
  download would fetch, each file's size and SHA-256, and the bytes the cache lacks. A gated
  repository without an accepted access token fails with `NFKDownloadErrorAuthenticationRequired`.
- Download → `downloadWithPlan:progressHandler:completionHandler:` (or `downloadModelSource:…` for a
  catalog variant) returns an `NFKDownload`: progress overall and per file, the transfer rate, an
  `NSProgress`, and `cancel`.
- Status and removal → `downloadStatusForModelSource:` reads complete, partial, or absent with the
  bytes on disk. A file the catalog lists after a download makes it partial until the next download
  fetches it (`uncheckedOptionalPaths`), and the model still builds meanwhile, and `removalPlanForModelSource:error:` then `removeFilesInPlan:error:` delete the
  downloaded files, keeping any another downloaded model uses.

<!-- objc-check: given NFKModelDescriptor *model = nil; -->
```objc
NFKHFHub *hub = [NFKHFHub hubWithCacheDirectoryURL:NFKHFHub.defaultCacheDirectoryURL];
NFKModelSource *source = model.defaultVariant.source;
NFKDownload *download = [hub downloadModelSource:source
                                 progressHandler:^(NFKDownloadProgress *progress) { /* a progress bar */ }
                               completionHandler:^(NSURL *localURL, NSError *error) { /* background queue */ }];
```

The InferKitMLX download factories report through the same object: a download made current around a
factory's `…completionHandler:` call observes the whole release and cancels it, and
`+[NFKMLXHub backendForModel:variant:cacheDirectoryURL:progressHandler:completionHandler:]` downloads
and builds a catalog model in one call. The [examples](examples.md#downloading-with-progress-then-removing-nfkdownload)
show each step.

## Apple's Foundation Models

Apple's Foundation Models framework (macOS 26 / iOS 26) exposes an on-device large language model
through Swift. `InferKitFoundationModels/` wraps it as `NFKFoundationModelsBackend`, so the same
InferKit request that runs against a converted model or a remote endpoint runs against Apple's model.
The sections below show the framework API directly and the InferKit mapping.

### Availability

The model needs Apple Intelligence enabled on supported hardware and the assets downloaded. Check
before use:

```swift
switch SystemLanguageModel.default.availability {
case .available:            break                       // ready
case .unavailable(let why): // .deviceNotEligible, .appleIntelligenceNotEnabled, .modelNotReady
    print(why)
}
```

`NFKFoundationModelsBackend.isReady` mirrors this, and `prepare()` throws
`NFKInferenceError.error_InferenceNotReady` with the reason when the model is unavailable.

### Choosing the model

`backend.model` picks the Apple model: `.onDevice` (the default) runs the system model, which
`backend.useCase` (`.general`, `.contentTagging`) and `backend.guardrails` (`.default`,
`.permissiveContentTransformations`) specialize; `.privateCloudCompute` runs Apple's larger model on
Private Cloud Compute (macOS 27 / iOS 27), where the request leaves the device and usage counts
against a quota. Below macOS 27 a Private Cloud Compute backend is not ready and a request fails with
`kNFKError_InferenceUnsupported`.


Private Cloud Compute generation is unverified. On the only macOS 27 machine available to the project
the service reports itself available, with quota below its limit, and then refuses every request with
`ModelManagerError 1046`, which a program outside InferKit gets as well. The path is implemented and
the availability, quota, and capability readings are measured; a reply has never been received from
it. Its test skips on that refusal, so a green suite says nothing about whether generation works.

```swift
let backend = NFKFoundationModelsBackend()
if #available(macOS 27, iOS 27, *) {
    // Readable whatever `model` is set to; nil in a build with an SDK before macOS 27.
    if let quota = backend.privateCloudComputeQuota, !quota.isLimitReached {
        backend.model = .privateCloudCompute
    }
}
```

`privateCloudComputeQuota` reports `isLimitReached`, `isApproachingLimit`, `resetDate`, and shows the
system's limit-increase suggestion. A reached quota makes the backend not ready, so the runtime pick
below falls through to the next engine before the quota error. `variantDisplayName` (macOS 27 /
iOS 27) names the on-device model's variant.

### Text generation and options

Directly:

```swift
let session = LanguageModelSession(instructions: "Answer in one word.")
let response = try await session.respond(to: "Name a primary color.",
                                         options: GenerationOptions(temperature: 0.5, maximumResponseTokens: 16))
print(response.content)
```

Through InferKit: `NFKInputPrompt` becomes the prompt, a system message in `NFKInputMessages` becomes
the session instructions, and `NFKParameterTemperature` / `NFKParameterMaxTokens` map to
`GenerationOptions`. `NFKParameterTopK`, `NFKParameterTopP`, and `NFKParameterSeed` choose the
sampling mode (`.random(top:seed:)`, `.random(probabilityThreshold:seed:)`), and a temperature of zero
is `.greedy`. The reply arrives under `NFKOutputText`. `backend.contextSize` reports the tokens the
context holds; a request that needs more fails before the session runs, with both counts in the
error's `userInfo`.

On macOS 27 / iOS 27 the backend also reads `NFKInputImage` and `NFKInputImages`, which attach to the
prompt, and `NFKParameterReasoningEffort`, which becomes `ContextOptions.reasoningLevel`. What the
model showed comes back under `NFKOutputReasoning` and what the turn cost under `NFKOutputUsage`.
Below 27 the framework has none of the three: `supportedParameterKeys` and `supportedInputKeys` leave
the keys out, and a request that carries one fails with `kNFKError_InferenceUnsupported` rather than
answering without it.

### Streaming

The session streams a growing snapshot; read `.content` off each partial:

```swift
for try await partial in session.streamResponse(to: prompt) {
    render(partial.content)          // the text so far
}
```

Through InferKit, `submitInferenceJobForRequest:` runs the stream and reports each snapshot as the
job's `partialResult` (text under `NFKOutputText`); cancelling the job cancels the task.

### Multi-turn conversation

A stateless InferKit request carries the whole conversation in `NFKInputMessages`. The backend seeds
a Foundation Models `Transcript` so the model sees a real conversation, not a flattened string:
a system message becomes an `.instructions` entry, prior user turns `.prompt` entries, prior
assistant turns `.response` entries, and the final turn is the prompt.

```swift
let transcript = Transcript(entries: [
    .instructions(Transcript.Instructions(segments: [.text(Transcript.TextSegment(content: "Be terse."))],
                                          toolDefinitions: [])),
    .prompt(Transcript.Prompt(segments: [.text(Transcript.TextSegment(content: "My favorite color is teal."))])),
    .response(Transcript.Response(assetIDs: [], segments: [.text(Transcript.TextSegment(content: "Got it."))])),
])
let session = LanguageModelSession(transcript: transcript)
let answer = try await session.respond(to: "In one word, my favorite color?")   // "Teal."
```

### Tool calling: app tools for the model

The model can call app-provided functions mid-generation. Apple's `Tool` protocol pairs a
description with a `@Generable` argument type; the framework runs the call-and-continue loop.
InferKit declares tools at **runtime**, in the shape a remote backend takes under
`NFKParameterTools` (a name, a description, a JSON Schema for the arguments), and registers the
handler on the backend:

```swift
let backend = NFKFoundationModelsBackend()
backend.tools = [
    NFKFoundationTool(
        name: "get_temperature",
        description: "Get the current temperature for a city.",
        parameters: ["type": "object",
                     "properties": ["city": ["type": "string", "description": "the city"]],
                     "required": ["city"]],
        handler: { arguments in
            let city = arguments["city"] as? String ?? ""
            return "It is 21°C in \(city)."
        })
]
// "How warm is it in Paris?" → the model calls get_temperature(city: "Paris") and folds the result in.
```

A request without `NFKParameterTools` offers every registered tool. A request with the key offers its
own declarations and takes handlers from the registered tools by name. A declared tool with no
handler keeps the remote contract: the turn ends with the call under `NFKOutputToolCalls`
(`{id, name, arguments, argumentsJSON}`), the caller runs it, and the next request carries the
assistant `tool_calls` message and a `tool` message with the result. Those seed the transcript as
`.toolCalls` and `.toolOutput` entries, and the last user turn is asked again over them.

Under the hood each tool becomes an Apple `Tool` whose parameters are a runtime `GenerationSchema`
built from the JSON Schema; the model's arguments arrive as `GeneratedContent`, are read into a
`[String: Any]`, and passed to the handler. Objective-C callers use the synchronous `syncHandler:`
initializer.

Tools cross between Apple's tool subsystem and the core's both ways. `NFKFoundationTool(tool:)` puts a
core `NFKInferenceTool` on Apple's model, so the system model calls a local Qwen or a speech
generator through an `NFKBackendTool`. `NFKFoundationTool(appleTool:)` takes an app's own `Tool`, and
`inferenceTool` presents any Foundation tool as an `NFKInferenceTool`, which `NFKToolLoop` offers to a
remote or local model and `NFKInferenceServer` serves over MCP. The tools the model ran come back under
`NFKOutputToolInvocations`. The provider bridge covers the third path: a `LanguageModelSession` with
Apple tools runs on an InferKit backend that reads tools, such as a local MLX model, and Apple's
framework runs the loop.

### Structured output

Ask the model for a JSON object instead of free text. Apple's `@Generable` marks a type the model
fills; InferKit does the runtime equivalent with the core's `NFKParameterJSONSchema`, the key the
remote backends and the MLX language backend read:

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
let fields = result.output(forKey: NFKOutputStructured) as? [String: Any]   // ["name": "Elara Windrider", "age": 28]
let json = result.output(forKey: NFKOutputText) as? String
```

This calls `session.streamResponse(to:schema:)` with a runtime `GenerationSchema` built from the JSON
Schema (object, array, string with `pattern` / `const` / `enum`, integer and number with bounds,
boolean, `anyOf`, `$ref` into `$defs`) and reads the result out of `GeneratedContent`. The parsed
object lands under `NFKOutputStructured`; the JSON under `NFKOutputText`. A keyword outside the subset
is refused by path rather than dropped. `NFKParameterChoices` constrains the reply to exactly one of
its strings; `NFKParameterOutputFormat` is refused, because guided generation needs a schema.

### What a failure means

The framework's errors become the contract's, so one `switch` covers Apple's model, a remote
endpoint, and an MLX model. A guardrail violation or a refusal is `kNFKError_InferenceRefused`, which
an app does not retry. A rate limit or a reached Private Cloud Compute quota is
`kNFKError_InferenceRateLimited`, with the reset date under `NFKFoundationModelsErrorKey.resetDate`
when the service names one. A context overflow and an unsupported capability, guide, or locale are
`kNFKError_InferenceUnsupported`; missing assets are `kNFKError_InferenceNotReady`; a Private Cloud
Compute network failure is `kNFKError_RemoteUnreachable`. The framework's own error stays under
`NSUnderlyingErrorKey`.

On macOS 27 a context overflow carries both token counts under `NFKFoundationModelsErrorKey`. The
macOS 26 error carries neither, which is why the backend counts the request itself first.

### What stays Swift

Dynamic instructions, profiles, `@Generable(name:)`, `ImageReference`, the session's own properties,
and `transcriptErrorHandlingPolicy` are result builders, macros, and generics, so no request key can
carry them and an Objective-C app cannot reach them. Each has a path in the contract instead: a
system message for instructions, `NFKParameterJSONSchema` for a named schema, `NFKInputImage` for
pictures, `NFKOutputUsage` for what a turn cost, and the caller's own message array for the history a
transcript policy would govern. The companion's documentation lists them one by one.

### The provider bridge

The bridge runs the other way as well. `NFKInferKitLanguageModel` adopts Apple's provider protocols
(`LanguageModel` / `LanguageModelExecutor`, macOS 27 / iOS 27), so an InferKit backend stands behind
`LanguageModelSession` and an app written against Apple's session API reaches any engine InferKit
has:

```swift
let backend = NFKRemoteBackend(endpointURL: url)
let session = LanguageModelSession(model: NFKInferKitLanguageModel(backend: backend))
let reply = try await session.respond(to: "Name three sea birds.")
```

The session's transcript becomes `NFKInputMessages` (instructions a system message, tool calls and
outputs the `tool_calls` and `tool` shapes, attached images `NFKInputImage`), its tool definitions
`NFKParameterTools`, its response schema `NFKParameterJSONSchema`, its context's reasoning level
`NFKParameterReasoningEffort`, and its generation options the sampling keys, including the sampling
mode that `NFKFoundationModelsBackend` reads in the other direction. The job's partial results stream
into the executor's channel, its `NFKOutputReasoning` into the channel's reasoning, and its
`NFKOutputToolCalls` into the channel's tool calls. A backend that reports `NFKOutputUsage` closes
the turn with the channel's token counts; one that reports none sends no counts.

The model reports the capabilities the backend declares: `NFKParameterJSONSchema` is guided
generation, `NFKParameterTools` is tool calling, `NFKInputImage` is vision. A session refuses what
the backend does not declare. A backend that declares no keys takes them from the caller through
`NFKInferKitLanguageModel(backend:capabilities:)`. The counts are the turn's totals, which arrive
once the turn is over, so each appended fragment carries a count of zero.

## Remote providers

[`NFKRemoteProvider`](../Sources/InferKit/include/InferKit/NFKRemoteProvider.h) names the services a
consumer is likely to call, so pointing at one is an identifier rather than a hand-typed URL. Every
preset carries its API base and protocol, derives each operation's URL from the base (`endpointURL`
for chat, `modelsURL` for the list, `URLForPath:` for anything else), and deliberately carries
**no default model name**: model identifiers change faster than a release does.
`modelsWithAPIKey:error:` (and its completion-handler form) asks the provider for its current list as
`NFKRemoteModel`s, so an app populates a picker from the server rather than from a constant; every
preset answers the same envelope, and Anthropic's pagination is followed to the end. A local runner
that is not running fails with `kNFKError_RemoteUnreachable`, which is a different answer from an
empty list. `providerWithBaseURL:` re-points a preset at another port or another machine, keeping its
identity and protocol. `NFKRemoteModelCatalog` is the object under that convenience, with a timeout, a
session, and two calls of its own: `isReachableWithError:` answers whether the server is there at all
(a rejected key still counts; for a local runner, this is "is it running"), and
`modelWithIdentifier:error:` reads one model by name (`GET /models/{id}`), which answers 404 for a
name the provider does not know, so it is the cheap check before a request carries one.

- **OpenAI-compatible**, served by `NFKRemoteBackend`: `openai`, `xai`, `gemini`, `groq`, `mistral`,
  `deepseek`, `together`, `openrouter`, `modelstudio` (Alibaba Model Studio, Singapore; another region
  is the preset re-pointed with `providerWithBaseURL:`, since a key is bound to its region), `meta`
  (Meta's Model API, which serves the Muse models; its chat route refuses stop sequences, so the
  backend applies them to the reply), and the
  local servers `ollama`, `lmstudio`, `llamacpp`,
  `vllm`. A local server needs no key, and llama.cpp needs no model name either, since it answers for
  whatever it has loaded.
- **`anthropic`**, served by `NFKAnthropicBackend`: the key travels as `x-api-key`, an
  `anthropic-version` header is required, `max_tokens` is required, and a system prompt is a top-level
  field. The backend lifts a leading system turn out of `NFKInputMessages` into that field, so the
  request is written the same way for both.
- **`typesafe`**, served by `NFKTypeSafeBackend`: TypeSafe AI's System One API, which serves Jev. It
  answers typed questions about a state rather than generating text, so the request is a state under
  `NFKInputState` (or the prompt, or the messages) and `NFKDecisionQuestion`s under
  `NFKInputQuestions`, and the reply is an `NFKDecisionAnswer` per question under `NFKOutputAnswers`.
  The key is a Bearer token and the model is required; `jev-latest` is the alias of the current
  release, and `modelsWithAPIKey:error:` lists the rest. OpenAI's Decisions API answers the same
  request on the `openai` preset, through `NFKOpenAIDecisionsBackend`, which
  `[NFKOpenAIDecisionsBackend backendForProvider:NFKRemoteProvider.openAI apiKey:key modelName:@"gpt-6-luna"]`
  builds. Gemini's Decisions API answers it beside the `gemini` preset, through
  `NFKGeminiDecisionsBackend`, which
  `[NFKGeminiDecisionsBackend backendForProvider:NFKRemoteProvider.googleGemini apiKey:key modelName:@"gemini-decision-1"]`
  builds.
- **`perplexity`**: one key reaches four APIs.
  - A model named `provider/model` (`openai/gpt-5.5`) goes to the Agent API (`/v1/agent`) through
    `NFKRemoteResponsesBackend` in its Perplexity dialect; a request with no model sets Perplexity's
    `effort` parameter (`fast` through `xhigh`) instead. Built-in tools go by wire shape
    (`{type: web_search}`, `fetch_url`, `sandbox`), and their results come back under
    `NFKOutputServerToolResults`. `outputFilesForResponseIdentifier:error:` lists what a sandbox wrote.
  - A `pplx-decider` model goes to the Decisions API (`/v1/decisions`) through `NFKTypeSafeBackend`,
    which takes Jev's request and answers with the same `NFKDecisionAnswer`s: `pplx-decider-latest` or
    `pplx-decider-flash-latest`, the aliases of `pplx-decider-v1.2` and `pplx-decider-flash-v1.2`. An
    image goes in the state as an `image_url` part holding a data URL. Decider for Mac serves the same
    API on the device, at the preset re-pointed with `providerWithBaseURL:` to `http://127.0.0.1:8080/v1`.
  - `NFKRemoteEmbeddingBackend` embeds with `pplx-embed-v1-*` and decodes the int8 or binary vectors;
    `contextualizedEmbeddingsForDocuments:error:` embeds document chunks with `pplx-embed-context-v1-*`.
  - `NFKRemoteWebSearch` searches the web and answers ranked `NFKWebSearchResult`s.
  - `NFKRemoteBatch` runs Agent API requests as one batch, through the batch-only Files API.
  - `NFKRemoteSkillStore` uploads and versions Agent Skills bundles (a folder with a `SKILL.md`), and
    `NFKParameterSkills` loads them in an Agent API request. The same store and key serve Anthropic's
    Skills API, where `NFKAnthropicBackend` loads them in its code-execution container.
  - `modelsWithAPIKey:error:` lists the Agent API's models and then the two decision models.
- **`opencode`** (OpenCode Zen) and **`opencode-go`** (OpenCode Go): gateways that serve each model
  on its maker's protocol behind one key. `modelAPIStyles` holds the routes OpenCode publishes, and
  `backendForProvider:apiKey:modelName:` follows the model's route:
  - GPT, Grok, Muse, and SubQ models → `NFKRemoteResponsesBackend` (`/responses`)
  - Claude models, and on Zen most Qwen models → `NFKAnthropicBackend` (`/messages`)
  - Jev and the GPT and Gemini decision models → `NFKTypeSafeBackend` (`/systemone`)
  - Gemini models → `NFKGeminiGenerateContentBackend` (`/models/{id}:generateContent`)
  - Every request carries the `x-opencode-session` header, which Go requires. Its value is a digest
    of `NFKParameterConversationKey`, or of the messages through the first user message, so set the
    key to keep a conversation on one session.
  - every other model → `NFKRemoteBackend` (`/chat/completions`)

  The two gateways route some names differently (Qwen3.8 Max and MiniMax M3 are on
  `/messages` on Go and on chat on Zen). `providerWithAPIStyle:forModelName:` routes a model the
  shipped table does not know.
- **`bfl`** (Black Forest Labs), served by `NFKBlackForestLabsBackend`: FLUX image and video
  generation and editing and the FLUX tools, one endpoint per model, each a job the backend polls.
  The key travels as `x-key`. The service lists no models, so the catalog answers the published ones.
- **`elevenlabs`**, served by `NFKRemoteSpeechBackend` (speech, dialogue, sound effects, music, the
  voice changer, audio isolation, and the voice list) and `NFKRemoteTranscriptionBackend` (Scribe). The
  key travels as `xi-api-key`.

```objc
NFKRemoteProvider *provider = [NFKRemoteProvider providerWithIdentifier:@"ollama"];
id<NFKInferenceBackend> backend = [NFKRemoteProvider backendForProvider:provider
                                                                apiKey:nil
                                                             modelName:@"llama3.2"];
```

The contract's sampling keys reach a service under the name it reads: `NFKParameterMaxTokens` goes
out as `max_tokens` (`max_completion_tokens` for OpenAI's reasoning models and on OpenAI's own
endpoint), `NFKParameterTopP` as `top_p`, `NFKParameterTopK` as `top_k`, and
`NFKParameterStopSequences` as `stop` (`stop_sequences` on Anthropic). `NFKParameterRepetitionPenalty`
goes out as both `repetition_penalty` and `repeat_penalty`, since the servers disagree on the name and
agree on the meaning. `NFKParameterConversationKey` goes out as `prompt_cache_key`, the name OpenAI
routes its prompt cache by. `NFKParameterReasoningEffort` goes out as `reasoning_effort` with the level
renamed to the one the service reads (light → low, moderate → medium, deep → high). On the Messages
API it goes out as adaptive thinking at the same named effort from Claude Opus 4.6 on, and as a
`thinking` budget in tokens on earlier models. Claude models from Opus 4.7 on refuse sampling, so the
backend drops `temperature`, `top_p`, and `top_k` for them. What came back
rides under `NFKOutputReasoning` and `NFKOutputUsage`. Every other parameter folds into the request body under its own name, which is
how a caller reaches a field the contract does not name, and a parameter written in the service's own
spelling keeps the value the caller wrote.

`backendForProvider:apiKey:modelName:` returns whichever backend the provider's protocol needs, so
switching from a local server to Anthropic changes one argument. The chat backends speak the
synchronous text protocol and block, so run them off the render thread. `NFKRemoteTranscriptionBackend` is the
audio→text counterpart for an OpenAI-compatible transcription endpoint, and
`NFKAsyncGenerationBackend` is the base for a service that answers with a job identifier to poll. It reads
the job's status every `pollInterval` seconds and fails a job still unfinished after `pollTimeout` (30
minutes by default; zero waits without limit).
`NFKRemoteEmbeddingBackend` is the embeddings counterpart (`POST /embeddings`, served by OpenAI, Gemini,
Mistral, Together, OpenRouter, every local runner, and an InferKit server; the factory returns nil for
the other presets): `NFKInputPrompt` in, the vector under `NFKOutputEmbedding`
out, the same key the on-device embedders in InferKitMLX answer with, so search or clustering code does
not change with the engine; `embeddingsForTexts:error:` embeds a batch in one call.

**Discovery answers which local runner is up.** `localProviders` is the five local presets;
`availableLocalProviders` probes them and returns the ones that reply, `firstAvailableLocalProvider`
returns the first, and `backendForFirstAvailableLocalProviderWithModelName:` hands back a backend on
it, so an app serves a user running Ollama, LM Studio, llama.cpp, vLLM, or an InferKit server without
naming one.
`availableProvidersAmong:timeout:` takes a list of the caller's own, for another port or another
machine, and probes it concurrently; `firstAvailableProviderAmong:timeout:` probes in order and stops
at the first reply. `isReachableWithAPIKey:timeout:error:` is the single-address form and the seam the
rest go through. They send through `reachabilitySession`, an ephemeral session an app replaces with its own for a
proxy or a URL protocol class. Every one of them blocks, so the two local calls have completion-handler forms, and a
provider compares by value, which is how a discovered one is recognized as the preset it came from.

**Local runners have a second surface.** The OpenAI-compatible endpoints say nothing about what is
installed, what is loaded, how large a model is, or how to get one. `-[NFKRemoteProvider localRunner]`
hands back an adapter over the runner's native API (`NFKOllamaRunner`, `NFKLMStudioRunner`; llama.cpp
and vLLM have nothing beyond the OpenAI surface, so they answer nil), each adopting `NFKLocalModelRunner`:
`isRunning`, `installedModelsWithError:` (size, quantization, context length, and capabilities per
model), `loadedModelsWithError:`, and `detailsForModel:error:`. The optional actions change the machine
and are offered only where the runner has them, so a caller checks `respondsToSelector:` before showing
a button: Ollama's `pullModel:` streams a download as an `NFKInferenceJob` (progress, a status line
under `partialResult`, cancellation), and `deleteModel:error:` removes weights. Shapes were measured
against Ollama 0.33.

**The other directions have remote backends too.** `NFKRemoteSpeechBackend` (text → an `NFKAudioAsset`
under `NFKOutputAudio`, `POST /audio/speech`, Model Studio's own route for the Qwen-Audio voices, and ElevenLabs' routes) and `NFKRemoteImageBackend` (a prompt → image, an image →
an edit of it, an image and mask → an inpaint; `POST /images/generations` and `/images/edits`) answer
with the keys the on-device speech and Stable Diffusion backends use, so a feature built on one engine
falls back to a hosted one without leaving the contract. Which presets serve each path was verified by
probe at release and is recorded on each factory. An image beside a prompt is a vision question through
the ordinary chat backends: `NFKRemoteBackend` sends it as an inline `image_url` content part, which the
local runners' vision models read too (measured against Ollama with `qwen3.5:27b`), and
`NFKAnthropicBackend` as an `image` block. `NFKImageCoding` is the public codec under all of it —
`CGImage`, `CVPixelBuffer`, or `MTLTexture` to PNG, and any ImageIO-readable bytes back to a 32BGRA
pixel buffer. Bytes decode upright: a photograph's orientation tag is applied, as the reference
pipelines' `exif_transpose` does. A file with a color profile, such as a Display P3 photograph, is matched
into sRGB by default; `NFKImageCoding.colorReading = NFKImageColorReadingStored` reads its stored samples
instead, which is what PIL hands the reference models. The setting is process-wide and covers every
route that decodes bytes: file inputs, server image parts, provider replies, and the wire coding.

**The chat backends stream, and a cancelled job cancels the request.** `submitInferenceJobForRequest:`
on both sends the request with streaming on and reads server-sent events into the job's
`partialResult` token by token, so a chat interface on a remote provider fills in exactly as it does
on the on-device engines; `[job cancel]` closes the connection, so an abandoned completion stops
costing then. Tools go under `NFKParameterTools` (`{name, description, parameters}`, translated into
each provider's shape) and what the model called comes back under `NFKOutputToolCalls`
(`result.toolCalls`, arguments parsed); a JSON Schema under `NFKParameterJSONSchema` comes back parsed
under `NFKOutputStructured`: a `json_schema` response format on the OpenAI shape, and on Anthropic's a
forced tool, or `output_config.format` for the models that refuse one (Claude Opus and Sonnet 5.5 and
5.6, Claude Fable and Mythos 5.1 and 5.2) and for a Claude name the backend does not know. A deployment whose own name hides such a model is
sent the format after its first refusal. Several images go under `NFKInputImages`. Every blocking remote call
retries a rate limit or gateway error after the provider's `Retry-After` or an exponential delay,
bounded by `NFKRemoteTransport.retryAttempts` and `maximumRetryDelay`; a refused connection is not
retried. A status that survives the retries arrives under the code an app acts on: a rate limit, a
quota, or an overload is `kNFKError_InferenceRateLimited` with the provider's reset date under
`NFKRemoteErrorRetryAfterKey`; a request the provider will not take as written, a content-policy
rejection included, is `kNFKError_InferenceRefused`; a rejected key or an unknown model is
`kNFKError_InferenceBackendFailure`. A reply the model itself declined (a content-filter stop, a
`refusal` message, Anthropic's `refusal` stop reason) is a refusal too, streamed or not. A reply that
Claude Opus 5.6 or Claude Sonnet 5.6 ends with `schema_enforcement_failed` does not match its schema, so
the run fails with `kNFKError_InferenceBackendFailure`, and sending the request again can succeed. Streaming and the tool call are measured against a live Ollama.

**Audio, documents, and video in; speech out.** Beside images, the chat backends take `NFKInputAudio`
and further clips under `NFKInputAudios` (an `input_audio` part each, in order; the Messages API refuses audio rather than dropping it), `NFKInputDocument` /
`NFKInputDocuments` (PDFs, as `file` parts or `document` blocks), and `NFKInputVideo`, which
`NFKVideoSampling` turns into `NFKParameterVideoFrameCount` evenly spaced frames for a vision model —
measured against a live Ollama, which names the colours of a sampled clip. With `readsVideoLocally`,
`NFKRemoteResponsesBackend` keeps the clip on this machine and answers the model's own reads of it
instead: the frames and sound of each interval it asks for. `NFKParameterAudioOutput`
asks an OpenAI-compatible chat model to speak its reply, which arrives as an `NFKAudioAsset` under
`NFKOutputAudio` beside the text, streamed or not. The transcription backend gains `emitsTimestamps`
(segments under `NFKOutputSegments`, as the on-device Whisper backend emits) and `translates`. Three
more services complete the surface: `NFKRemoteVideoBackend` (job-style video generation on
`NFKAsyncGenerationBackend`, the on-device LTX pipeline's counterpart, speaking Gemini Veo, xAI, Together,
OpenRouter, and OpenAI's videos API, which OpenAI removes on 2026-09-24), `NFKRemoteReranker` (Together,
OpenRouter, llama.cpp, vLLM; the on-device reranker's shape), and `NFKRemoteModerationBackend` (OpenAI, Mistral).
`NFKTypeSafeBackend`, `NFKOpenAIDecisionsBackend`, and `NFKGeminiDecisionsBackend` are the remote
backends that do not generate: Jev, OpenAI's Decisions API, and Gemini's Decisions API answer typed
questions about a state, with the probabilities behind each answer, at the latency and price of a
classifier.

### What a run cost

A result carries `NFKOutputCost` where the provider's reply states a price:

| Provider | Runs | Basis |
|---|---|---|
| OpenRouter | text, images, video | `NFKCostBasisCharged` |
| xAI | text, images, video | `NFKCostBasisCharged` |
| Black Forest Labs | images, video | `NFKCostBasisCharged` |
| Perplexity (Agent API) | text | `NFKCostBasisListPrice`: an account's discounts can make its invoice lower |

- The amount is in dollars, exact to the digit the provider wrote.
- Every other provider states no cost in its reply, so the output is absent. An absent cost is unknown, not zero.
- A failed run has no result, so anything the provider charged for it is not reported here.
- `NFKToolLoop` adds up the turns of its run. `NFKCostIsPartial` marks a sum that misses a turn.
- `NFKModelPrice` estimates the cost of a run whose provider states none. `publishedPriceForModelName:provider:`
  holds the prices of OpenAI, Anthropic, xAI, Google Gemini, and DeepSeek text models, with the page and the day
  they were read, and `costForUsage:` applies them to `NFKOutputUsage`. The estimate leaves out tools billed per
  call, batch and fast tiers, regional surcharges, and an account's discounts.
- `NFKPricedBackend` wraps a backend with a price. Its results always carry a cost where one can be known: the
  provider's own figure, or else the estimate.
- `maximumCost` on that wrapper refuses a run that can cost more than the limit, before anything is sent, with
  `kNFKError_InferenceCostLimitExceeded`. `quoteForRequest:error:` gives the figure it compares: the most the run
  can cost, which is usually well above what it does. A run whose cost cannot be known beforehand is refused too. Grok
  is one such case: xAI's limit on a reply leaves its reasoning out, so `quoteHandler` has to answer for it.
- A model from OpenRouter's list carries its price (`NFKRemoteModel`'s `price`). An application that knows its own
  terms fills in an `NFKModelPrice` itself.
- What the account spent over days or by model comes from `NFKRemoteUsageReporter`, which reads the provider's own
  reports.

**More input while the model works.** `submitSteerableJobForRequest:` on `NFKRemoteResponsesBackend` runs
a request over OpenAI's WebSocket and returns an `NFKSteerableInferenceJob`. It is an `NFKInferenceJob`
that also takes `steerWithRequest:completionHandler:` (`steer(with:completionHandler:)` in Swift). The
handler's nil error says the model has the input, and an error says it never got it. The job's result
answers everything the model took.

## Serving a model to other machines

`NFKInferenceServer` is the other end of the remote clients. It hosts backends by model name and
answers HTTP on one port, under `/v1`:

- The OpenAI-compatible routes: the model list, chat completions (streamed as server-sent events when
  asked), embeddings, transcription and translation, speech, and image generation and edits. Each
  route reads what the core's matching client sends and hands the hosted backend the keys that client
  was given, so `NFKRemoteBackend` on another machine reaches a hosted MLX language model with its
  tools, schema, images, and sampling parameters intact.
- OpenAI's Responses API, `POST /v1/responses`, and Anthropic's Messages API, `POST /v1/messages`, each
  streamed in its own event format when asked. `NFKRemoteResponsesBackend` and `NFKAnthropicBackend`
  reach them unchanged, and so do Codex and Claude Code (see
  [Coding agents on a hosted model](#coding-agents-on-a-hosted-model)). The Responses route takes audio
  as `input_audio` parts with a data URL, which the hosted backend reads under `NFKInputAudio` and
  `NFKInputAudios`.
- Google's generateContent API under `/v1beta/models`: `{model}:generateContent`,
  `{model}:streamGenerateContent` (server-sent events with `alt=sse`), `{model}:countTokens`, and the
  model list. `NFKGeminiGenerateContentBackend` reaches it unchanged, and so does Gemini CLI.
- The MCP endpoint, `POST /mcp`, which serves the tools added with `addTool:` to MCP clients (see
  [Models as tools](#models-as-tools)).
- The native route, `POST /v1/inferkit/run`, which carries a whole `NFKInferenceRequest` and
  `NFKInferenceResult` as tagged JSON. Pixel buffers cross with their format and rows, so a float depth
  map arrives exactly; multi-arrays, the core's value types, and audio and video files cross too.
  `NFKRemoteInferKitBackend` is its client, and `backendForProvider:` builds it for the `inferKit`
  preset. Its streamed form reports the hosted job's progress and partial results. `NFKValueCoding`
  reads and writes the same JSON in an app (see [Values as JSON and files](#values-as-json-and-files)).
  The value classes (detections, meshes, MIDI, and the rest) cross as keyed archives by default. A body
  field `"valueObjects": "json"` answers them as JSON objects of their fields instead, the form
  `NFKValueCoding` writes, so a client without the classes reads them: a mesh arrives as its counts with
  its PLY inline as base64, or its GLB when it has a material, and a point cloud as its count with its
  PLY.
- The catalog route, `GET /v1/inferkit/catalog`, and the estimate route, `POST /v1/inferkit/estimate`,
  which tell a client what the server can build and what a model would hold on the server's machine
  (see [Catalog models, presets, and aliases](#catalog-models-presets-and-aliases)).

A client reaches the server by address (`[NFKRemoteProvider.inferKit providerWithBaseURL:…]`) or by
discovery: the server advertises `_inferkit._tcp` over Bonjour, and
`discoverInferKitServersWithTimeout:` resolves each advertisement to a provider at the advertising
machine's host name. Access follows where the client is. A client on the same machine needs no key.
A client on another machine presents `apiKey` as a Bearer token unless the host sets
`requiresAPIKey` to NO, and a server that would admit other machines refuses to start without a key.
`loopbackOnly` keeps other machines out entirely, and `TLSIdentity` serves HTTPS. HTTPS is TLS 1.3
unless the host lowers `minimumTLSVersion` to TLS 1.2 for an older client. With HTTPS on,
`servesPlainHTTPOnLoopback` adds a plain-HTTP listener on loopback only, for local clients such as agent
CLIs that do not trust a self-signed certificate. Both listeners serve the same models and keys;
`localBaseURL` and `localMCPURL` name the plain one, and `networkBaseURL` and `networkMCPURL` the HTTPS
one. A request from this machine whose `Host` header names another host, as a browser page reaching the
server through DNS rebinding sends, needs a key whatever the exemptions.

A browser request to a `/v1` route or `/mcp` whose `Origin` names another site is refused with 403,
whatever key it presents; a client that is not a browser sends no `Origin` and passes. By default an
origin passes when its host is the host the request was sent to. A reverse proxy that rewrites `Host`,
as nginx's `proxy_pass` does by default, hides that host, so a page served through it is refused: set
`allowedOrigins` to the page's origin, such as `https://models.example.com`, or have the proxy pass the
original `Host`.

A server can hold several keys, each named and limited to the routes it opens: inference, the status
route, MCP, and the app's own routes. Removing a key refuses it from the next request.
`loopbackExemptScopes` chooses which of those a client on the same machine reaches without a key.
`apiKey` is the key named `default`, with every scope.

<!-- objc-check: given NFKInferenceServer *server = nil; NSString *balancerKey = nil, *agentKey = nil; -->
```objc
[server addAPIKey:balancerKey named:@"balancer" scopes:NFKServerKeyScopeInference | NFKServerKeyScopeStatus];
[server addAPIKey:agentKey named:@"claude-code" scopes:NFKServerKeyScopeMCP];
server.loopbackExemptScopes = NFKServerKeyScopeStatus;   // local agents present their key too
[server removeAPIKeyNamed:@"claude-code"];               // revoked for the next request
```

The server keeps each backend's contract. A hosted backend runs one request at a time unless the host
raises `maximumConcurrentRunsPerModel`, and later requests queue in order. A change to that limit or to
`maximumQueuedRunsPerModel` applies to the models already hosted, and `stop` keeps the hosted models in
memory, so a port or exposure change is a stop and a start of the same server. A client that disconnects
cancels its run. A failure reaches the client with its code: the native client receives the hosted
backend's error with its domain and code, and the OpenAI-compatible clients read the code the server
names in its error body.

The server reports its load for a load balancer or a dashboard. `GET /v1/inferkit/status` lists each
model's running and queued runs, its average run and wait times, and the estimated wait for a
request arriving now, with the share of input tokens a backend's prompt cache served
(`cached_input_share`), which shows whether keeping conversations together is paying off, and what
the backend reports about its state now under `status`: a balancer its servers' health and its
conversations, an MLX language backend its conversation caches. It also describes the machine:
thermal state, memory and its pressure, CPU load, free storage, and on macOS the GPU utilization.
Every run reply carries the model's load in `X-InferKit-*` headers, so a balancer learns it from the
replies it already receives. `maximumQueuedRunsPerModel` bounds the queue: a request that finds it
full gets 503 with a `Retry-After` of the estimated wait. Each model's entry also carries what its
backend reports about the loaded model through `modelInfo` (parameter count, weight bytes,
precision, quantization, context length, compute units), so a balancer can confirm two machines host
the same model, and a linked runtime such as MLX reports its memory beside the machine's.
`NFKServerStatus` reads the route typed, and a discovered provider's `advertisedProperties` carries
the chip and memory the server advertised.

`NFKBalancedBackend` spreads one model over several servers. It sends each request to the server
expected to start it soonest, learns each server's load from its replies between status readings,
and moves a request that never started to the next server. A conversation's requests go to the
server that answered the previous one, so a backend that keeps its prompt between requests reuses
it: the caller names the conversation with `NFKParameterConversationKey` (OpenAI's
`prompt_cache_key` on the chat route), or the balancer knows a chat by its messages through the
first user turn and sends that name to the server under the same key. The conversation moves when
its server leaves, fails over, or is expected to wait more than `conversationWaitAllowance` longer
than another. Servers come from URLs, Bonjour, or both. Hosted in a server of its own, it makes that
server a load balancer for the others. `reportsHostDetails` set to NO leaves out everything about
the machine and keeps the models' load. GPU utilization counts every process and stays high while
one run executes, so a balancer routes on the queue figures and the estimated wait.

### Coding agents on a hosted model

Claude Code speaks Anthropic's Messages API, Codex speaks OpenAI's Responses API, and Gemini CLI speaks
Google's generateContent API. The server answers all three, so each agent runs on a model the server
hosts. The agent's conversation reaches the
backend under `NFKInputMessages` in the contract's chat shape, with its tools under
`NFKParameterTools`, and the backend's `NFKOutputToolCalls` go back as the agent's own tool calls. The
hosted backend therefore needs to call tools: an MLX language model whose chat template takes tools,
or a remote backend.

The model name the agent sends must be a name the server serves (a hosted model, an alias, or
`model@preset`), since the server resolves it the way it resolves every route's `model` field. A server
that hosts one model answers a request that names none.

Claude Code reads the server's root URL, without `/v1`, from `ANTHROPIC_BASE_URL`, and its key from
`ANTHROPIC_API_KEY` (sent as `x-api-key`) or `ANTHROPIC_AUTH_TOKEN` (sent as a Bearer token). It uses
a second, smaller model for background work, which needs a hosted name too:

```sh
export ANTHROPIC_BASE_URL=http://localhost:11480
export ANTHROPIC_API_KEY=<a key with the inference scope>   # any value where loopback needs no key
export ANTHROPIC_MODEL=qwen3
export ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen3
claude
```

Codex reads a base URL that includes `/v1` from `OPENAI_BASE_URL`, and sends `OPENAI_API_KEY` as a
Bearer token. Its model is the `--model` option or `model` in `~/.codex/config.toml`:

```sh
export OPENAI_BASE_URL=http://localhost:11480/v1
export OPENAI_API_KEY=<a key with the inference scope>      # any value where loopback needs no key
codex --model qwen3
```

Gemini CLI reads the server's root URL, without `/v1beta`, from `GOOGLE_GEMINI_BASE_URL`, and sends
`GEMINI_API_KEY` as `x-goog-api-key`. The server also takes the key as the `key` query parameter. Its
model is the `-m` option:

```sh
export GOOGLE_GEMINI_BASE_URL=http://localhost:11480
export GEMINI_API_KEY=<a key with the inference scope>      # any value where loopback needs no key
gemini -m qwen3
```

Every agent's route family takes a key with the inference scope. A client on the same machine needs none
unless `loopbackExemptScopes` leaves the inference scope out. What the routes do with each agent's
requests:

- Images arrive as `NFKInputImage` and `NFKInputImages`, and PDFs as `NFKInputDocument`. Media must be
  inline; a URL or an uploaded file's identifier is refused, since the server fetches nothing and keeps
  no files.
- Thinking settings arrive as `NFKParameterReasoningEffort`: Anthropic's and OpenAI's `low`, `medium`,
  and `high` efforts as the contract's three levels, and a thinking budget as its token count. The
  backend's `NFKOutputReasoning` returns as a thinking block or a reasoning summary.
- A reply stops for a tool call when the backend called a tool, and for the token limit when the output
  tokens the backend reports reach `max_tokens` or `max_output_tokens`.
- Codex's custom tools, such as `apply_patch`, reach the backend as functions that take one string
  argument, `input`, and the backend's call returns to Codex as a custom tool call. Built-in tools such
  as web search are not offered, since the server runs none.
- The tools of Codex's MCP servers arrive in named groups. Each reaches the backend under one name, the
  group's and its own joined by two underscores, and a call to it returns to Codex with both names.
- The server stores no responses. Codex sends each turn's whole conversation, which is what the server
  needs; `previous_response_id` is refused.
- A backend that implements `tokenCountForRequest:error:` answers `POST /v1/messages/count_tokens` and
  `POST /v1/responses/input_tokens`: the MLX language backends that read a conversation (a release
  directory or a GGUF file, the Gemma, Granite, Nemotron, Mamba, DeepSeek, Qwen4-Exp, and Phi-4
  families), counting the prompt their run builds, the system language model on macOS 26.4 and
  iOS 26.4, and `NFKAnthropicBackend` through Anthropic's own count.
- `GET /v1/models` with an `anthropic-version` header answers in Anthropic's list shape and takes the
  key as `x-api-key`, so an Anthropic client lists the hosted models.
- Errors come back in each API's own shape and status, so an agent retries an overloaded or
  rate-limited server and reports a refused request.

### Models loaded on demand

A server can list a model before it is in memory. `addBackendProvider:forModelName:` hosts a block
that builds the backend, and the model's first request builds it. Requests that arrive during the
build wait for the same build. A failed build fails those requests with its error, and the next
request builds again. `unloadModelNamed:` releases the backend and keeps the model listed; it waits
for the model's runs to end. A model added with `addBackend:forModelName:` stays resident.

Two options unload a model that sits unused, each independent of the other:

- `idleUnloadInterval` unloads a model after a fixed idle time, and `setIdleUnloadInterval:forModelName:`
  sets one model's own.
- `unloadsUnderMemoryPressure` shortens that time as memory pressure rises past
  `memoryPressureOnset`, down to `shortestIdleUnloadInterval` at full pressure. With idle unloading
  off, models leave only under pressure, after `pressureUnloadInterval`.

A model just built is kept for `unloadGracePeriod`, a model with a run in flight or queued is never
unloaded, a model pinned with `setPinned:forModelName:` is never unloaded by either option, and under
pressure the least recently used model goes first. Before a model goes for pressure, the server releases
what costs nothing to rebuild: idle models' conversation caches, their cached routed experts, and then the
runtimes' cached memory, which on MLX is where the first two land until the runtime returns it.
`relieveMemoryByteCount:completionHandler:` climbs the same steps on request and releases idle models only
after them, reporting what each step freed in an `NFKMemoryRelief`.

Before a hosted model builds, the server makes room for it (`admitsModelsByMemory`, on by default). It
holds the build beside what the other models hold to `admissionMemoryBudget`, this machine's budget by
default, or to a smaller budget the app set on the model's catalog, its reserve included. A catalog model whose residency is automatic loads at the residency
planned for the room left: resident where it fits, else staged, paged, or streamed. The build runs with
that room as `+[NFKModelMemoryBudget currentBudget]`, so the engine sizes its placement to it. A build that
does not fit releases idle models, least recently used first, and then the runtimes' caches. A build that
still does not fit waits up to `admissionWaitInterval` for a model to become releasable, then fails with
`NFKModelCatalogErrorDoesNotFit`, naming each model it considered and why it stayed (pinned, running,
queued, or within its grace period). Each model's entry in the status route reports its `residency`:
whether it is loaded, when it was last used, its idle timeout at the current pressure, and
`resident_bytes` and `peak_bytes` from its last load (`NFKServerModelStatus.residentBytes` and
`peakBytes`). A backend that measures its own load gives
those figures; for any other, the server reads each linked runtime's allocated memory around the build.
An unload calls the backend's `unload` before the server releases it, and then the server asks MLX to
return its buffer cache to the system.

```objc
NFKInferenceServer *server = [[NFKInferenceServer alloc] init];
[server addBackendProvider:^id<NFKInferenceBackend>(NSError **buildError) {
	return [NFKMLXLanguage backendWithDirectoryURL:releaseDirectory error:buildError];
} forModelName:@"qwen3"];
server.idleUnloadInterval = 15 * 60;          // unload after fifteen idle minutes
server.unloadsUnderMemoryPressure = YES;      // and sooner as memory runs short
[server startWithError:&error];
```

Swift imports the provider, and every other block InferKit calls on its own queue, as `@Sendable`, so a
closure written in main-actor code runs nonisolated on the server's queue. `addBackendBuilder:forModelName:`
takes an object whose build method Swift imports as throwing, and one builder can serve several models:

```swift
final class Builder: NSObject, NFKServedBackendBuilder {
    func backend(forModelName modelName: String) throws -> any NFKInferenceBackend {
        try BackendFactory.makeBackend(named: modelName)
    }
}
server.addBackendBuilder(Builder(), forModelName: "qwen3")
```

### Catalog models, presets, and aliases

A server hosts a [catalog](model-catalog.md) model by its identifier and options with
`addModelWithIdentifier:options:catalog:forModelName:error:`. The options are checked when the model is
added, and the model is built through the catalog's build entry when a request first needs it, so the
memory check runs against the machine as it is then. Each build reuses the same options.

A request names a model as `base@preset`. The server resolves every route's `model` field in one place:

1. A hosted model's name or an alias wins.
2. Otherwise the name splits at its last `@`. `base` must be a model hosted from the catalog, and
   `preset` a suggested preset of its descriptor that sets only request defaults; such presets need no
   setup.
3. Any other name is not served. `claude-3@20240620` stays whole and reaches a model hosted under that
   exact name.

A preset that changes load options is served only once `addPreset:forBaseModelName:error:` adds it. The
server compares the preset's resolved load options with the base's and with its other presets' models:
equal options share that model's backend, and different options become a model of their own under
`base@preset`, loaded and unloaded on its own. `addAlias:forModelName:requestDefaults:error:` serves a
hosted model under a second name. An alias's or a preset's request defaults fill what a request leaves
out.

<!-- objc-check: given NFKInferenceServer *server = nil; NFKModelPreset *q4 = nil; -->
```objc
[server addModelWithIdentifier:@"qwen3-14b" options:@{ NFKModelLoadOptionContextLength: @16384 }
                       catalog:nil forModelName:@"qwen3" error:&error];
[server addPreset:q4 forBaseModelName:@"qwen3" error:&error];          // qwen3@q4: its own load
[server addAlias:@"gpt-4o" forModelName:@"qwen3" requestDefaults:@{ NFKParameterTemperature: @0.2 } error:&error];
```

Every run reply names the model as the request sent it and carries `X-InferKit-Base-Model` and
`X-InferKit-Preset`. Each model's entry in the status route and in `GET /v1/models` adds `catalogModel`,
`loadOptions`, `base`, `preset`, and its `aliases`, and the model list includes the aliases.

A client decides what to load on a server before it asks. `GET /v1/inferkit/catalog` answers the
catalog's manifest, the status route's `host.hardware` is the server machine's `NFKHardwareProfile`
snapshot, and `POST /v1/inferkit/estimate` with `{model, options}` answers the memory estimate against
the server's budget and the constraints the budget leaves of each option. A server with
`reportsHostDetails` set to NO answers the estimate alone, without the budget or the constraints, as
its status route leaves out the machine. `NFKRemoteInferKitBackend` reads all three:

<!-- objc-check: given NFKRemoteInferKitBackend *client = nil; -->
```objc
NFKModelCatalog *served = [client fetchModelCatalogWithError:&error];
NFKHardwareProfile *machine = [client fetchServerHardwareProfileWithError:&error];
NFKModelMemoryConstraints *constraints = nil;
NFKModelMemoryEstimate *estimate = [client fetchMemoryEstimateForModelNamed:@"qwen3"
                                                                    options:@{ NFKModelLoadOptionContextLength: @32768 }
                                                                constraints:&constraints error:&error];
BOOL fits = estimate.fits;                                       // against the server's budget
```

An MCP client reaches a hosted model as a tool once `addToolForModelName:outputModality:purpose:error:`
adds one. The tool's name is `NFKModelToolName` of the model's name (`qwen3@q4` is `qwen3__q4`), and a
second model whose tool name an existing tool already has is refused.

A model hosted from the catalog takes its tool's schema and description from its descriptor:

- each input port is an argument of its value type;
- a file input (an image, mask, audio, video, or document, or a list of them) is a `data:` URL or the
  native route's tagged form, and a path on the server's machine is refused;
- each request-stage option is an argument with its kind, choices, bounds, default, and help, and a
  preset's or alias's default replaces the descriptor's;
- a required input, and a required option no default covers, is listed under `required`;
- the description names the model's tasks and summary and what it returns.

A model added with `addBackend:forModelName:` takes the generic schema, a prompt and a system
instruction.

### The app's own routes

An app serves its own requests on the server's port with `addRouteForPathPrefix:handler:error:`. The
route shares the listener, TLS, the Bonjour advertisement, the body limit, and the key checks. A handler
runs on a background queue with the parsed request (method, path, query, headers, body, and the client's
address) and replies through its response object, at once or later, whole or as a stream. The root, `/v1`,
`/v1beta`, and `/mcp` stay the server's.

<!-- objc-check: given NFKInferenceServer *server = nil; -->
```objc
[server addRouteForPathPrefix:@"/myapp/" handler:^(NFKServerRouteRequest *request, NFKServerRouteResponse *response) {
	if (![request.method isEqualToString:@"GET"]) {
		[response sendStatus:405 headers:@{ @"Allow": @"GET" } body:nil];
		return;
	}
	[response sendStatus:200 JSONObject:@{ @"path": request.path, @"client": request.clientAddress } headers:nil];
} error:&error];
```

### Running a hosted model in the host's process

`submitInferenceJobForRequest:modelName:` runs a request on a hosted model as one of the server's runs,
without the listener: the name resolves as a route's model field does (an alias or `model@preset`
included), a model that is not resident builds through admission, the run waits for a slot under the
model's limits, and no unload takes the model while the run holds or waits for its slot. The delegate
reports the run with `NFKServerRunRouteInProcess` as its route. The server need not be started, and
`stop` leaves these runs to finish, so an app runs its own models with serving turned off.

<!-- objc-check: given NFKInferenceServer *server = nil; NFKInferenceRequest *request = nil; -->
```objc
NFKInferenceJob *job = [server submitInferenceJobForRequest:request modelName:@"smol"];
job.progressHandler = ^(NFKInferenceJob *running) {
	NSLog(@"%.0f%% %@", running.progress * 100, running.partialResult.text ?: @"");
};
job.completionHandler = ^(NFKInferenceJob *finished) {
	NSLog(@"%@", finished.result.text ?: finished.error.localizedDescription);
};
```

A backend taken with `backendForModelName:` and run directly is outside the server's accounting: it
takes no slot, and an idle or pressure unload may release it during the run.

### Watching the server

A host observes its server in process through `delegate` (`NFKInferenceServerDelegate`), on
`delegateQueue` and in order: each run's start and end with its model, route, client, key name, wait,
duration, and outcome; each model's load, failed load, and unload with its reason (a request, the host,
idleness, pressure, or removal); each client connection; and each MCP session's start and end.
`currentStatus` reads what the status route would answer, without a request.

An MCP client that initializes is issued a session id (`Mcp-Session-Id`), and its session starts at its
first request that carries the id. The server pings it on its event
stream every `MCPPingInterval` and ends the session when it misses `MCPMissedPingLimit` pings, or,
without a stream, after `MCPSessionIdleTimeout` of silence; `MCPSessions` lists the clients connected
now, with their names and versions.

<!-- objc-check: given NFKInferenceServer *server = nil; id<NFKInferenceServerDelegate> monitor = nil; -->
```objc
server.delegate = monitor;                  // runs, loads, clients, and MCP sessions as they happen
server.delegateQueue = dispatch_get_main_queue();
for (NFKServerMCPSession *session in server.MCPSessions) {
	NSLog(@"%@ %@ since %@", session.clientName, session.clientVersion, session.startDate);
}
NFKServerStatus *status = [server currentStatus];
```

### Values as JSON and files

`NFKValueCoding` writes a request, a result, or one value in the native route's tagged JSON, and reads
it back. `init` makes the inline form, which carries every value's bytes in the JSON.
`initWithDirectoryURL:` makes the file form, which writes the values a person opens as files into
the directory and names each by its relative path: an 8-bit image as a PNG that keeps every byte, PCM
as a WAV, an audio or video file as itself (copied in when it lies elsewhere), a MIDI sequence beside
a Standard MIDI File of it, and data or arrays above `inlineByteLimit` as a `.bin` or a NumPy `.npy`.
The detections, keypoints, and the other value classes are JSON objects of their fields.

`valueOfType:fromFileURL:error:` turns a file into what a model port of an `NFKModelValueType` takes:
an image into a 32BGRA pixel buffer, a recording into an `NFKAudioAsset`, a `.mid` into an
`NFKMIDISequence`, text into a number or a list, and a `.json` file into the type's values.

<!-- objc-check: given NFKInferenceResult *result = nil; NSURL *runDirectory = nil; NSURL *picked = nil; -->
```objc
NFKValueCoding *files = [[NFKValueCoding alloc] initWithDirectoryURL:runDirectory];
NSError *error = nil;
NSDictionary *saved = [files JSONObjectForResult:result error:&error];   // image.png, audio.wav, …
NFKInferenceResult *again = [files resultFromJSONObject:saved error:&error];
id input = [files valueOfType:NFKModelValueTypeImage fromFileURL:picked error:&error];
```

### A pool of chat servers

Several machines serving one chat model to OpenAI clients, each chat keeping its prompt on the
machine that has it, take three parts:

- **Workers.** Each hosts the MLX language backend (or the Gemma 3 or DeepSeek backend) in an
  `NFKInferenceServer`. The backend keeps a prompt cache for each conversation a request names,
  under `conversationCacheByteBudget`; size it to the memory the model leaves free.
  `maximumQueuedRunsPerModel` keeps a worker's queue short, so a request that would wait behind it
  is refused at once and goes to another worker.
- **The front.** An `NFKBalancedBackend` over the workers, hosted in an `NFKInferenceServer` of its
  own under the same model name. Clients reach the pool through the front alone. It keeps each
  conversation on the worker that answered it, and a conversation moves only when its worker leaves,
  fails over, or is expected to wait more than `conversationWaitAllowance` longer than another.
- **Clients.** Any OpenAI client sends chat completions to the front. A client that sends
  `prompt_cache_key` names its conversations; without it the front names a chat by its system and
  first user messages and sends that name on, so each worker still keeps one cache per chat.

<!-- objc-check: given NFKBalancedBackend *pool = nil; -->
```objc
// On each worker: the model, a cache budget sized to its memory, and a short queue.
id<NFKInferenceBackend> qwen = [NFKMLXLanguage backendWithDirectoryURL:releaseDirectory error:&error];
((NFKMLXLanguageBackend *)qwen).conversationCacheByteBudget = 8LL << 30;
NFKInferenceServer *worker = [[NFKInferenceServer alloc] init];
worker.apiKey = key;
worker.maximumQueuedRunsPerModel = 4;              // a fifth waiting request goes to another worker
[worker addBackend:qwen forModelName:@"qwen3"];
[worker startWithError:&error];

// On the front machine: the workers Bonjour finds, served under the same model name.
pool = [NFKBalancedBackend backendWithModelName:@"qwen3"];
pool.apiKey = key;
[pool startDiscoveryWithInterval:30];
NFKInferenceServer *front = [[NFKInferenceServer alloc] init];
front.apiKey = key;
[front addBackend:pool forModelName:@"qwen3"];
[front startWithError:&error];
```

A client's request body names its conversation beside the usual fields:

```json
{ "model": "qwen3", "prompt_cache_key": "chat-7",
  "messages": [{ "role": "user", "content": "And the action items?" }] }
```

Each machine's `GET /v1/inferkit/status` shows whether the pool works as intended. On the front,
the model's `status` lists every worker's health and outstanding requests, the conversations kept,
and `conversation_moves`; moves that climb with steady traffic mean the allowance is too tight or a
worker too slow. On a worker, `cached_input_share` is the share of input its cache served, and the
backend's `status` gives its conversation caches against the budget; a share near 0 on multi-turn
traffic means chats are not returning to the worker that holds them, or the budget evicts them
before their next turn.

## Models as tools

A model calls another model the way it calls any tool. The calling model is any backend that
returns `NFKOutputToolCalls`: a remote chat model, or an on-device language model. The tool is any
`NFKInferenceTool`, and `NFKBackendTool` makes any backend one: a second language model, or a
speech, music, image, or video generator.

<!-- objc-check: given id<NFKInferenceBackend> localQwen = nil; -->
```objc
NFKBackendTool *askQwen = [NFKBackendTool toolWithBackend:localQwen name:@"ask_local_model"
                                           outputModality:NFKModalityText
                                                  purpose:@"the text is private and must stay on this machine"];
NFKToolLoop *loop = [[NFKToolLoop alloc] initWithBackend:claude tools:@[ askQwen ]];
NFKInferenceResult *result = [loop runInferenceForRequest:request error:&error];
```

**What the model is told.** A model chooses a tool from its description, so the description states
what the tool does, when to use it, and what comes back, and each argument's schema entry says what
the argument means. `NFKBackendTool`'s default follows that pattern for the backend's output
modality. `purpose` completes "Use it when …", and it is where an application says what the model is
good at. The default schema names the core's own keys (`prompt`, `negativePrompt`, `width`,
`durationSeconds`), so each argument reaches the backend as the input or parameter of that name with
no mapping. A generated image is shown to the calling model; generated audio and video are
described to it by length and format, and the media itself reaches the application.

**The loop.** `NFKToolLoop` sends the conversation and the tools' declarations, appends the model's
turn, runs each call, appends each result, and repeats until a turn makes no call. A call to a tool
the loop does not hold ends the loop with that call under `NFKOutputToolCalls`, for the caller to
run; the request's own `NFKParameterTools` entries are offered for that purpose. `maximumTurns`
(default 8) bounds the model turns, and the last turn's calls come back unrun under
`NFKOutputToolTurnLimitReached`. A tool's failure reaches the model as an error result, and the
model corrects its arguments or answers without the tool. The result carries the whole conversation
(`NFKOutputMessages`), each call with its result (`NFKOutputToolInvocations`, where the audio a tool
generated rides in `result.outputs`), and the usage summed over every turn. `approvalHandler` decides
whether each call runs, and `invocationHandler` reports each one as it finishes.

**The conversation's shape.** The turns keep the OpenAI chat shape that `NFKInputMessages` already
takes: the assistant turn's `tool_calls`, then one `{role: "tool", tool_call_id, content}` per call.
`NFKAnthropicBackend` sends them as `tool_use` and `tool_result` blocks, `NFKRemoteResponsesBackend`
as `function_call` and `function_call_output` items, `NFKGeminiInteractionsBackend` as
`function_call` and `function_result` steps, and `NFKGeminiGenerateContentBackend` as `functionCall`
and `functionResponse` parts. Each backend records its own form of an assistant turn
under `NFKMessageMetadataKey` and replays it to the endpoint that wrote it, which keeps what the
provider requires back during tool use: Claude's signed thinking blocks, Gemini's thought signatures,
the Responses reasoning items, and DeepSeek's `reasoning_content`. A tool's error flag and images go
where the provider takes them, and into the text where it does not. `NFKToolMessages` builds the
same turns for a caller that runs its own loop.

**On device.** The MLX language backends take tools the same way: the declarations render into the
release's own chat template, and the calls come back in the syntax that template shows
(`NFKMLXToolCallFormat`), read after the reasoning chain is split off. A local Qwen3.5 that calls a
local speech model, or a local model a remote Claude calls, runs through the same loop. A tool request
renders the release's own template even on a backend built without one, since only that template
writes the release's tool format.

**Over MCP.** `NFKInferenceServer` serves the tools added with `addTool:` over the Model Context
Protocol at `/mcp` (Streamable HTTP), so Claude Code, Claude Desktop, and any MCP client call a local
model as a tool. Only the added tools are listed, each with its description and schema, and a call's
text, images, and audio come back as MCP content. The route takes the server's key, and refuses a
browser request whose `Origin` names another site, so a page elsewhere cannot post to a local server;
the `Host` check above is what stops DNS rebinding. A tool built with a caller handler, or a subclass
that overrides `resultForArguments:caller:error:`, learns who called it as an `NFKToolCaller`: the MCP
session, the client's name and version, the key name, the address, and the request's headers. A tool
built with a start handler answers later without holding a thread, for a call that waits.
`NFKMCPClient` reads any MCP server's tools back as `NFKInferenceTool`, so a loop gives a
model a remote server's tools beside its own. On macOS it also launches a server as a program and
speaks to it over stdio, given the command, arguments, environment, and working directory an agent's
`mcp add --transport stdio` takes. The server inherits only a few variables (`HOME`, `PATH`, `USER`,
the locale), so a third party's program does not see an application's credentials. Its
`serverProcess` reports the server's exits, keeps its log, restarts it after a crash when asked, and
stops it by closing its input, then SIGTERM, then SIGKILL. A server that exits on its own stays down
until `connectWithError:`. A provider that calls MCP servers itself reaches a public
server through `NFKParameterMCPServers`: Claude's MCP connector and the Responses API's `mcp` tool.

**A loop is a backend.** `submitInferenceJobForRequest:` streams each model turn's partial text and
cancels inside a turn. `NFKInferenceServer` serves a loop under a model name, and the native route
carries its invocations, so another machine runs the whole tool conversation by name. One loop is a
tool of another through `NFKBackendTool`.

## Speech in, text out

Transcription follows the same contract with `NFKInputAudio` in and `NFKOutputText` out. The audio is
an `NFKAudioAsset` or `NSData` holding an encoded file. Samples that have no file go in an
`NFKAudioAsset` built from them (`audioAssetWithPCMData:sampleRate:channelCount:`), which both engines
take; the InferKitMLX backends also take an `AVAudioPCMBuffer`. Two engines serve it: `NFKRemoteTranscriptionBackend` for a hosted Whisper
endpoint, and `NFKMLXWhisperBackend` for Whisper on device, every released size at an exact token
match against the reference decoder, with `emitsTimestamps` adding per-segment times under
`NFKOutputSegments`. `NFKMLXVADBackend` (voice activity) and `NFKMLXAudioTaggerBackend` (audio
tagging) answer the questions around a transcript; the text→speech direction is `NFKMLXVoice`.
[Companion packages](companions.md) lists them all.

`NFKSpeechRecognitionBackend` is the third, in the core: Apple's own recognizer, with no weights to
download. It needs the user's consent, which the app asks for once through
`requestAuthorizationWithCompletionHandler:`, and it keeps the audio on the machine unless
`requiresOnDeviceRecognition` is turned off. Each word arrives under `NFKOutputSegments` with its
time range. Whisper keeps translation, word timestamps for any locale, and a chosen model size;
Apple's recognizer keeps the download at zero.

## Live sources

A model that runs on a camera, a screen, or a microphone takes one unit at a time: a video frame or an
audio chunk. Its catalog descriptor says so with a live profile (`NFKModelLive.h`): the unit, the keys a
unit carries in and out, whether the model keeps state from unit to unit, and its measured time per unit
(see [Live profiles](model-catalog.md#live-profiles)).

A live stream (`NFKLiveStream.h`) runs those units. `NFKInferenceOpenLiveStream` opens one on any
backend with parameters every unit runs with. A backend whose model carries state, such as Robust Video
Matting's recurrent decoder or Silero VAD's LSTM, opens its own stream, which keeps that state between
units; any other backend runs each unit as a request. `reset` starts the state again, at a scene cut or a
new speaker, and `close` releases the stream.

<!-- objc-check: given id<NFKInferenceBackend> matter = nil; CGImageRef frame = NULL; -->
```objc
NSError *error = nil;
id<NFKLiveStream> stream = NFKInferenceOpenLiveStream(matter, nil, &error);
NFKInferenceRequest *unit = [NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)frame }];
NFKInferenceResult *matted = [stream resultForUnit:unit error:&error];   // reads the frames before it
id mask = [matted outputForKey:NFKOutputMask];
[stream reset];                                                          // a cut: forget the state
[stream close];
```

A stream answers its units one at a time, in the order they arrive. Several streams of one backend keep
their own state and share the loaded model. An audio unit is an `AVAudioPCMBuffer`, WAV bytes, or an
`NFKAudioAsset` at the profile's sample rate and channel count.

A streaming recognizer (Nemotron ASR Streaming in InferKitMLX) answers each unit with the final text and
tokens of the chunks the unit completed; `NFKMLXGenerationParameterKey.lookaheadFrames` trades latency
for accuracy. Apple's speech analyzer (InferKitAppleSwift) answers with its finalized spans and the
tentative words after them under `NFKOutputTentativeText`.

The streamed speech enhancers (GTCRN, DeepFilterNet3, and FRCRN in InferKitMLX) answer each unit with the
enhanced samples they completed, an `AVAudioPCMBuffer` under `NFKOutputAudio`. The samples are those the
clip forward of everything pushed so far returns, at most the profile's lookahead behind the input. The
first units answer empty buffers while the stream fills its first frames. The C interface opens the same streams
with `nfk_live_stream_open` (see [C interface](c-api.md#a-live-stream)).

A server streams a hosted model on its live route, `GET /v1/inferkit/live`, a WebSocket; each connection
is one stream. `NFKRemoteInferKitBackend` opens streams through it, so a model that carries state keeps
it on the serving machine:

<!-- objc-check: given NSURL *serverURL = nil; CVPixelBufferRef frame = NULL; -->
```objc
NFKRemoteInferKitBackend *remote = [NFKRemoteInferKitBackend backendWithBaseURL:serverURL];
remote.modelName = @"robust-video-matting";
NSError *error = nil;
id<NFKLiveStream> stream = NFKInferenceOpenLiveStream(remote, nil, &error);   // the route's WebSocket
NFKInferenceResult *matted = [stream resultForUnit:[NFKInferenceRequest requestWithInputs:@{ NFKInputImage: (__bridge id)frame }]
                                             error:&error];
```

A client in another language speaks the route directly. Text messages are JSON objects:

| Message | Direction | Fields |
|---|---|---|
| `start` | to the server | `model` (or the `model` query parameter), `parameters` every unit runs with, `valueObjects` (`"archive"` or `"json"`, as on the run route). A second `start` opens a new stream. |
| `started` | to the client | `model`, `base`, `preset`, and `live`, the model's [live profile](model-catalog.md#live-profiles) or null |
| `unit` | to the server | `seq` (echoed back), `inputs` in the run route's tagged JSON, `parameters` of the unit's own |
| `reset` | both ways | forgets the stream's state after the units before it, answered with `reset` |
| `result` | to the client | `seq`, `outputs` in tagged JSON, `milliseconds` the unit ran, `dropped` (the `seq`s left out since the last answer) |
| `error` | to the client | `seq` and `error` in the run route's shape; the stream goes on |

A unit with raw buffers, and a result with an image or audio output, is a binary message: a 4-byte
little-endian header length, the header (the message above with `buffers`), then the buffers' bytes. Each
buffer names its `key`, its `offset` and `length` in the bytes after the header, and its `format`:

| Format | Fields | Value |
|---|---|---|
| `bgra` | `width`, `height`, `bytesPerRow` | a 32BGRA pixel buffer, premultiplied |
| `nv12`, `nv12-full` | `width`, `height`, `bytesPerRow`, `chromaBytesPerRow` | a 4:2:0 biplanar pixel buffer, video or full range: the luma plane, then the chroma plane (in only) |
| `gray8`, `gray-f32` | `width`, `height`, `bytesPerRow` | a one-component pixel buffer, such as a matte or a depth map (out only) |
| `pcm-f32`, `pcm-s16` | `sampleRate`, `channels` | interleaved PCM (`pcm-s16` in only) |

Each unit runs in the hosted model's slot, as a request does. A unit carrying a pixel buffer replaces the
units queued behind the one in flight, so the newest frame runs next; other units queue in order, at most
256. The route takes the same key and origin checks as the run route.

## Optional engines discovered at runtime

[`NFKDynamicBackend`](../Sources/InferKit/include/InferKit/NFKDynamicBackend.h) activates a heavier
engine only when its classes are linked into the consumer's build, with no build dependency on it.
The core resolves a provider class by name through `NSClassFromString`; when the companion is absent,
resolution returns nil and the feature is unavailable, with no link error. Each capability has a
default provider the companions ship:

- `NFKCapabilityStableDiffusion` → InferKitMLX's `NFKStableDiffusionProvider` (SD 1.5, the ungated release).
- `NFKCapabilityTranscription` → InferKitMLX's `NFKMLXWhisperProvider`, then InferKitAppleSwift's
  `NFKSpeechAnalyzerProvider`, then the core's `NFKSpeechRecognitionProvider`.
- `NFKCapabilityTranslation` → InferKitMLX's `NFKMLXTranslationProvider`, then InferKitAppleSwift's
  `NFKTranslationProvider`.
- `NFKCapabilityTextGeneration` → InferKitFoundationModels' `NFKFoundationModelsProvider`.
- `NFKCapabilityControlNet` → no shipped default; a consumer registers their own.

A consumer's own engine registers under a capability with `registerProviderClassName:forCapability:`,
and the most recently registered present provider wins.

Eight capabilities resolve with nothing linked at all, because the core's own Apple-framework engines
are named last for them: `NFKCapabilityTextRecognition`, `NFKCapabilitySegmentation`,
`NFKCapabilityPose`, `NFKCapabilityFaceDetection`, `NFKCapabilityImageEmbedding`,
`NFKCapabilityUpscaling`, `NFKCapabilityOpticalFlow`, and `NFKCapabilityTranscription`. Linking
InferKitMLX puts its model in front for the capabilities it serves; linking nothing still answers.
A provider that cannot serve the machine returns nil and discovery moves to the next candidate, which
is how upscaling and optical flow decline on hardware without the processor.

## Choosing and combining engines

- **Private, offline, no download infrastructure, latest OS** → `NFKFoundationModelsBackend` (Apple's
  model, zero weights to ship). On macOS 27 / iOS 27 the same backend runs Apple's larger model on
  Private Cloud Compute (`model = .privateCloudCompute`), off the device and against a quota.
- **Private, offline, a specific open model, Apple Silicon** → `NFKMLXLanguageBackend` (the release
  directory as published, no conversion step; Qwen3, Llama, Gemma 4, Qwen3.5).
- **Private, offline, Intel Macs or a Core ML deployment** → `NFKCoreMLLanguageBackend` (convert
  once; macOS 15 / iOS 18).
- **A hosted or local server model** → `NFKRemoteProvider` and whichever backend it returns.

Because every engine adopts `NFKInferenceBackend`, a caller can pick at runtime: prefer Apple's model
when `isReady`, fall back to a local model, fall back to a remote endpoint, without changing
request-building code. Tool calling runs on the remote chat backends and on Foundation Models.
Structured output runs on those and on the MLX and Core ML language backends. The text, message,
streaming, and parameter contract is shared across all of them.

## Roadmap

What the toolkit does not do yet, in the order the work is likely to pay off. Each entry names the
constraint that gates it. Kept beside the code so a stale entry is a diff rather than a memory. The
wider field of unported open-weight models this roadmap draws from is surveyed in
[Porting candidates](porting-candidates.md).

### Foundational gaps

Each of these unlocks a category rather than a model.

- **Text translation — SHIPPED.** Four open-weight translators behind the core's translation
  contract (`NFKParameterSourceLanguage` / `NFKParameterTargetLanguage`, `NFKCapabilityTranslation`):
  OPUS-MT (`NFKMLXMarian`, one Helsinki-NLP release per pair, named by two language tags), M2M-100
  (`NFKMLXM2M100`, 100 languages, plus SMaLL-100), NLLB-200 (`NFKMLXNLLB`, 202 languages in four
  sizes from 600M to 3.3B), and MADLAD-400 (`NFKMLXMADLAD`, 400+ languages over T5, 3B and 7B). All
  four are at reference parity against transformers (tokenizers, encoders, logits, greedy and beam
  outputs exact) with LoRA fine-tuning, and `NFKMLXTranslationProvider` sits ahead of Apple's
  translator in the capability chain. TranslateGemma (`NFKMLXTranslateGemma`, 4B / 12B / 27B) is
  Gemma 3 driven by its translation template, at reference parity on every size. Seed-X (`NFKMLXSeedX`,
  PPO and Instruct 7B) is a Mistral 7B prompted for 28 languages, at reference parity. HY-MT1.5, Hy-MT2,
  and Hunyuan-MT (`NFKMLXHYMT`, 1.8B and 7B, and Hy-MT2's 30B-A3B mixture of experts) are Tencent's
  Hunyuan decoders prompted for 38 languages, and Hunyuan-MT-Chimera fuses candidate translations into
  one, all at reference parity. SeamlessM4T is not
  ported: its text path is NLLB's architecture, and its speech paths add a unit decoder and a vocoder.
- **Text embeddings and reranking — SHIPPED.** Two embedders and a reranker. `Qwen3-Embedding-0.6B`
  (`NFKMLXQwen3Embedding`) is the dense decoder read one layer earlier, last-token pooled over an
  appended `<|endoftext|>` and L2-normalized. `EmbeddingGemma-300M` (`NFKMLXEmbeddingGemma`) is the
  bidirectional Gemma 3 encoder mean-pooled through a Dense bottleneck, with its own byte-fallback BPE
  tokenizer. `NFKMLXModernBERTReranker` (`gte-reranker-modernbert-base`) is a cross-encoder that reads a
  query and document together and predicts a relevance score, which reorders an embedder's shortlist. All
  three are at reference parity against their own recipes. `Qwen3-VL-Embedding-2B`
  (`NFKMLXQwen3VLEmbedder`) and `Qwen3-VL-Reranker-2B` (`NFKMLXQwen3VLReranker`) extend the same
  surface to images: a text, an image, or both embed into one space under an instruction, and the
  reranker reads a pair whichever side carries the image. Both are the Qwen3-VL backbone already
  ported, at reference parity against each release's own script.
- **A vision-language model — SHIPPED.** `SmolVLM2-500M` (`NFKMLXSmolVLM`): a SigLIP vision encoder, a
  pixel-shuffle connector, and a Llama decoder the dense stack already runs, with the projected vision
  tokens spliced into the decoder's embeddings at the image-token positions. At reference parity against
  transformers' own SmolVLMForConditionalGeneration (vision, connector, and fused logits exact, greedy
  continuation token for token), with a CoreGraphics image processor and token-exact prompt expansion
  for the consumer `answer(image:question:)` path. **`Qwen3-VL-2B`'s vision tower also ships**
  (`NFKMLXQwen3VLVisionNet`): a 2D-rotary ViT whose patches are laid out in 2×2 merge blocks, a
  bilinearly interpolated position embedding, a merger that folds each block to the decoder width, and
  the three-layer "deepstack", all at reference parity. Qwen3-VL turned out far more than "reuses the
  Qwen3 decoder": the decoder adds interleaved M-RoPE (3D positions) and deepstack injection at its first
  layers. **That decoder integration is SHIPPED too**, as an opt-in path in the shared dense decoder (an
  `NFKLMMultimodal` carrying the 3-D rotary and the deepstack features, nil by default so every other user
  of the decoder is unchanged), with `get_rope_index` reproduced for the single-image layout. At reference
  parity on the released Qwen3-VL-2B weights: logit cosine 0.99999999998, argmax 80/80, the first
  continuation token matching.
- **A native GGUF reader — SHIPPED.** `NFKMLXGGUF` reads a GGUF model natively — the container's typed
  metadata and tensor table — and dequantizes the block-quant formats a real model uses (`Q4_K`, `Q6_K`,
  `Q8_0`, `Q5_0`, `Q4_0`, `F16`, `F32`) into `MLXArray`s, with no Python and no llama.cpp. Bit-exact
  against the `gguf` package on a real Q4_K_M model (worst |difference| 0.0 across every dequantizer). A
  type it does not implement is refused per-tensor rather than failing the file. **It is now wired into
  the language-model loader**, so a GGUF release generates text end to end (`backend(ggufURL:)`): the
  metadata becomes a configuration, the llama.cpp tensor names are remapped and the query/key
  projections un-permuted for the decoder's rotary, and the embedded tokenizer is rebuilt. Reference
  parity against transformers loading the same GGUF (logit cosine 0.9999999999). Only the dense
  `llama`/`qwen2`/`qwen3` families are read.
- **A chat-template engine — SHIPPED.** `NFKMLXChatTemplateRenderer` renders the Jinja `chat_template`
  an instruct release ships, so the backend reproduces the model's trained input instead of the ChatML
  approximation — a wrong render is a wrong input of the same class as the Qwen2 pre-tokenization defect.
  A compact interpreter for the subset chat templates use (for / if / set, `namespace`, slicing, the
  `loop` variable, `is` tests, string methods, `tojson`/`trim`, and the `trim_blocks`/`lstrip_blocks`
  whitespace model), pure Foundation so it runs under `swift test`. Reference parity against
  transformers' own `apply_chat_template` over six cases (Qwen3 with its tool-call/tool-role branches,
  Llama-3, Gemma). Exposed as `NFKMLXChatTemplate.jinja(template:…)`, and from Objective-C a
  `chatTemplate` request parameter carrying Jinja delimiters.
- **Gemma 3, end to end.** `NFKMLXGemma3` runs the Gemma 3 line at reference parity on the released
  weights: the text decoder for 270M, 1B, and 4B (every hidden state exact, the greedy continuation
  through the hybrid key-value cache token for token), the 4B's SigLIP vision tower and projector,
  and the full `Gemma3ForConditionalGeneration` chain with the processor's image expansion and the
  bidirectional attention among an image's 256 soft tokens. A tiny record additionally pins the
  4-position sliding window, the linear rotary scaling, and both soft-caps, and a bidirectional tiny
  record measures the encoder's `span / 2 + 1` window bound. The decoder blocks are shared with
  EmbeddingGemma's encoder.
- **Gemma 3n, tri-modal and end to end.** `NFKMLXGemma3n` runs the E2B and E4B releases at reference
  parity on the released weights for every stage: the decoder layer by layer (AltUp's four parallel
  residual copies, the LAuReL detour, per-layer embeddings, activation sparsity, and the trailing
  layers that reuse an earlier layer's keys and values), the Universal Speech Model Conformer audio
  encoder over its cumulative group normalization, the MobileNetV5-300M vision tower reached through
  `timm`, the HTK-scale mel front end, and the whole fused chain — the release processor's prompt
  reproduced id for id and every one of its 272 positions predicting the reference's token. A tiny
  record additionally pins the mechanisms the release does not exercise, including the audio
  attention's right context.
- **Gemma 4 and its variants.** The Gemma 4 TEXT decoder (`gemma4_text`) ships at parity for E2B and
  E4B (`NFKMLXGemmaLanguage`). Three more of the family now ship at parity, each against transformers'
  own Gemma 4 at a tiny configuration under the gemma oracle interpreter:
  - the **26B-A4B mixture** (`enable_moe_block`) — every layer's dense feed-forward gains a parallel
    routed-expert branch (`NFKGemmaRouter`/`NFKGemmaExperts`), summed (`gemma4_moe`, logits
    0.9999999999996). Two geometry facts were load-bearing: the per-layer input embedding is a fixed
    262144 rows (`vocab_size_per_layer_input`), and a full-attention layer runs a 512-wide head.
  - the **12B `gemma4_unified_text`** decoder (`NFKMLXGemma4UnifiedNet`) — a different architecture (no
    per-layer input embeddings, no mixture), reusing the E-series attention directly (`gemma4_unified`,
    every layer exact, logits 0.9999999999995).
  - the **vision encoder** (`NFKMLXGemma4VisionNet`) — patch embedder plus bidirectional sandwich
    encoder, no rotary (`gemma4_vision`, encoder cosine 0.9999999850).
  - the **audio Conformer** (`NFKMLXGemma4AudioNet`) — a 2-D convolutional subsampler and Conformer
    layers (blocked relative-position attention, a causal light conv, macaron feed-forwards), running
    end to end from the mel features with its own sliding-window mask (`gemma4_audio`, subsampler
    0.99999999999998, full tower 0.999999999999996).
  **All four Gemma 4 architectures are at reference parity**, both towers run their full forward to soft
  tokens (vision through its pooler, audio through its mask), the text decoders generate through
  `NFKMLXGemmaBackend` ("The capital of France is" → " Paris." on E2B), and the tri-modal input adapters
  and fusion are in: `NFKMLXGemma4ImageProcessor` (`CGImage` → patches, resize a documented
  approximation), `NFKMLXGemma4AudioFeatureExtractor` (audio → log-mel, `gemma4_mel` cosine
  0.9999999999928), `NFKMLXGemma4MultimodalEmbedder` (soft tokens → decoder space, `gemma4_embedder`
  cosine 0.99999999999999), and `NFKMLXGemma4Fusion.fuse` (the placeholder splice).
  `NFKMLXGemma4ConditionalGeneration` wires the whole chain end to end (image/audio + a
  placeholder-carrying prompt → generated continuation). **The E2B release is the full tri-modal
  `Gemma4ForConditionalGeneration`** (its checkpoint carries the vision tower, audio Conformer, both
  embedders, and the decoder), so the whole family is now at reference parity **on the released
  weights**: the vision path (`gemma4_vision_real`, ≥ 0.99999999999), the audio path
  (`gemma4_audio_real`, ≥ 0.99999999999), and the full conditional chain end to end
  (`gemma4_conditional_real`, an image → four soft tokens → fused logits at cosine 0.999999999959,
  argmax 8/8). The real weights exposed two bugs the tiny tests could not: the vision attention's 2-D
  rope, and the finite `use_clipped_linears` clamp bounds. The optional vision standardization
  (`std_bias`/`std_scale` after the pooler, which no released size enables) is implemented and exercised
  at the tiny configuration, so nothing in the family remains.

- **A cost gate for paid generation — SHIPPED for text; image, video, and speech prices are open.**
  `NFKPricedBackend` quotes, limits, and reports a run (see [What a run cost](#what-a-run-cost)). The limit sits on
  one wrapper around the backend, since a request parameter would have to be read by every way a run can start. Open:
  - Prices for images, video, and speech, from a provider's own price endpoint where one exists. Until then an
    application answers for them in `quoteHandler`.
  - A served route that quotes a request for a remote client.
  - The duration and frame rate a provider delivered, which can differ from the request.

  Approving a spend and keeping a budget across calls stay with the application, which holds the user and
  the session. Local models cost nothing here and need no quote.

### Released sizes

- **Every size of every shipped family — SHIPPED.** An audit of the model list against each family's
  released sizes found the vision and audio families carried one hardcoded geometry each while the
  language families already read `config.json`. Every gap now has a preset, a case on the family's
  `@objc` variant enum, the full factory set, and a registered name: Whisper base / large / large-v3-turbo,
  SAM ViT-L / ViT-H, SAM 2 small, Depth Anything 3 base / large, NAFNet width 64 (SIDD and GoPro), the
  five remaining SwinIR releases (classical ×2, lightweight ×3 / ×4, real-world ×4 medium / large), RVM
  ResNet-50, RT-DETR r18 / r34 / r101, RF-DETR nano / small / medium / large, SNAC 32 / 44 kHz, the
  six-stem and fine-tuned HT Demucs releases, CLIP B/16 / L/14 / L/14-336, every SigLIP 2 release, and
  presets for Qwen3 14B / 32B and Gemma 2 9B / 27B. A size whose checkpoint is a modest download is at
  reference parity; the ones too large to run here (Qwen3 14B / 32B, Qwen3-Embedding 4B / 8B, Qwen3-VL
  4B / 8B / 32B / 30B-A3B, Gemma 3 12B / 27B, Gemma 2 9B / 27B, the fourteen SigLIP 2 releases) are held
  to the module by shape against their released safetensors headers (`Tools/validation-assets/shapes.py`,
  `NFKMLXReleasedSizesTests`), and Gemma 3n E4B is measured at bf16 on both sides. Qwen3 14B / 32B,
  Gemma 3 12B / 27B, Gemma 2 27B, Codestral-Mamba 7B, and Nemotron-Nano 9B are also measured
  numerically on their first layers (four; fifteen for Nemotron, to reach an attention layer), cut from the release by `Tools/validation-assets/truncate.py`, at float32 and at bf16. The numbers are in
  [model-parity.md](model-parity.md).
- **Left out, deliberately.** BiRefNet's lite release loads, its size read from the file, and is not measured
  against its reference. Whisper's `.en` releases share the multilingual geometry and differ
  only in their tokenizer files, so they load through the same presets. RT-DETRv2 and Parakeet 1.1B are
  architecture changes rather than sizes. RT-DETRv2 has since shipped through the same `NFKMLXRTDetr`
  port; Parakeet 1.1B stays on the list below.

### Language-model runtime

Shipped since the roadmap was written: cache rollback and the prompt cache, speculative decoding, the
Qwen3-MoE and Mixtral mixture-of-experts feed-forward, and JSON and fixed-choice constrained decoding.
What remains of each:

- **Speculative decoding that pays — MEASURED, and it does not, on this machine.** Qwen3-1.7B drafted
  by 0.6B at float32: 73% acceptance, wall clock unchanged. The bandwidth-bound case was then measured
  too (`testSpeculativeDecodingPaysOnABandwidthBoundTarget`): Qwen3-4B at its released bf16 (8 GB read
  per token) drafted by the 0.6B at bf16, both warmed up, best of two — the plain run decodes at 26.3
  tokens/s and the speculative run at 14.9, a ratio of **0.57×**, with acceptance down to 0.435. The 4B
  step is fast enough (38 ms) that four draft steps plus a verification pass cost more than the 1.7
  tokens a round yields on average. Two things the measurement settled: at bf16 the speculative run
  can PART from the plain greedy run — it did at token 39 — and the two tokens there were the target's
  own top two with a logit margin of 0.125, so the batched verification pass and the single-token pass
  round a near-tie differently rather than either being wrong (at float32 the runs are identical). A
  gain needs a target several times slower per step than any that fits here, or a draft an order of
  magnitude cheaper than 0.6B; the mechanism stays, greedy-exact at float32, off by default.
- **More expert families — SHIPPED.** `qwen2_moe` (a shared expert gated by a sigmoid beside the
  routed ones, unnormalized routing weights, attention biases) and `gpt_oss` (alternating
  sliding-window and full layers, a learned attention sink per head, biases on every projection and
  the router, fused interleaved experts with the clamped SwiGLU, YaRN with a fractional correction
  band) both read through the dense decoder, each at reference parity against transformers' own
  implementation at a tiny configuration (logit cosine 0.9999999999999813 and 0.9999999999999721).
  gpt-oss's MXFP4 experts stay packed: the released blocks are MLX's `mxfp4` words as stored,
  measured against transformers' own decode of the real bytes at worst difference 0.0, and the 20B
  loads at 13.8 GB resident. The o200k tokenizer it ships is a core pre-tokenization now, token-exact
  against the `tokenizers` library.
- **Schema-constrained decoding — SHIPPED.** `NFKMLXJSONSchemaConstraint` walks a compiled JSON
  Schema (`NFKMLXJSONSchema`: types, properties / required / additionalProperties, items and count
  bounds, enum / const, anyOf / oneOf, `$ref` with recursion) over the same byte-level engine as the
  JSON grammar, so the keys and types are guaranteed as well as the syntax. A keyword the grammar
  cannot enforce byte by byte is refused at compile time rather than ignored where it would change
  what is admissible. It is reached through the core's `NFKParameterJSONSchema`, and the parsed
  document rides under `NFKOutputStructured`; measured live on Qwen3-0.6B. **The Core ML language
  backend has a constraint path too**: the byte-level JSON and fixed-choice grammars are ported into
  the core as `NFKJSONConstraint` / `NFKChoiceConstraint` over an `NFKTokenVocabulary`, and
  `NFKCoreMLLanguageBackend` masks its logit buffer with a cursor before sampling when a request
  carries the core `NFKParameterOutputFormat` or `NFKParameterChoices` (keys the MLX backend honors
  too), returning the parsed document under `NFKOutputStructured`. The schema grammar stays MLX-only.
- **4-bit cache quantization — MEASURED, then FIXED by the key axis.** On the released Qwen3-0.6B
  against the reference record, 8-bit tracked the float cache while 4-bit per-position collapsed
  (0.577 at group 64, 0.928 at group 32, a different next token). The axis was the cause: the keys'
  4-bit reconstruction error is 0.133 grouped per position and 0.045 grouped per channel along the
  sequence (the KIVI axis), while the values barely differ between axes. The cache now stores keys per
  channel by default (`Quantization.keyAxis`), with a full-precision residual for the positions that
  have not yet filled a group and the window and rollback re-derived over groups. Measured over a
  132-token prompt against the float cache: 8-bit per-channel keys reproduce it (last-logit cosine
  0.99997, the 24-token greedy continuation exact) where 8-bit per-position read 0.994; 4-bit
  per-channel reads 0.994–0.997 where per-position read 0.68–0.97.

### Foundation Models

- **Exact-type structured output** through Apple's `@Generable` macro for compile-time result types
  (the runtime-schema path here covers the dynamic case).

### Model additions

The standout pick per modality, each entry naming what makes it worth the port ahead of its
alternatives.

- **Audio.**
  - `Kokoro-82M` TTS (Apache) — **SHIPPED** (`NFKMLXKokoro`): the StyleTTS2 / iSTFTNet voice (PL-BERT
    phoneme encoder, duration and F0/energy predictors, an iSTFTNet decoder with a harmonic sine
    source), at reference parity on the released weights stage by stage. The deterministic seams are
    exact and the vocoder is float-precision-limited by the sine phase (waveform cosine ~0.997), the
    same class as the Music 3 end to end. The backend takes a phoneme string, so a caller brings the
    grapheme-to-phoneme front end (`NFKMLXNeuralG2P` or espeak).
  - `Silero VAD v6` (~1 MB) — **SHIPPED** (`NFKMLXSileroVAD`). A streaming STFT + conv encoder + LSTM
    decoder scoring one speech probability per 512-sample chunk, beside the existing MarbleNet VAD.
    At reference parity against the released snakers4 JIT (silero_vad 6.2.1): per-chunk cosine
    0.9999999999998, max |difference| 6.9e-7, threshold agreement 32/32. Loads the released `.jit`
    through its own `_model.*` weights (the converter keeps them; the 8 kHz branch is dropped).
  - `Parakeet` ASR — **SHIPPED** (`NFKMLXParakeet`): Parakeet-TDT 0.6B v2 (CC-BY-4.0), the FastConformer
    encoder and the token-and-duration transducer at reference parity against NeMo on the released
    weights and the validation clip (encoder 0.99999999999, tokens and frame timestamps exact), reading
    the unpacked `.nemo` through the native torch reader. A faster second speech-to-text engine beside
    Whisper, with a timestamp per token.
  - `Granite Speech 3.3-2b` — **SHIPPED** (`NFKMLXGraniteSpeech`): the first speech language model, a
    Conformer acoustic encoder and a BLIP-2 Q-former projector feeding a dense Granite decoder, with the
    released audio LoRA adapter folded into the decoder on load. At reference parity against transformers
    on the released weights (937 base tensors by shape, encoder/projector/logit cosine ~1.0, greedy 8/8);
    the backend transcribes the validation clip exactly. `NFKMLXGraniteSpeech.backend(directoryURL:)`
    reads `NFKInputAudio` and an instruction under `NFKInputPrompt`.
  - `Voxtral-Mini 3B` — **SHIPPED** (`NFKMLXVoxtral`): a second speech language model, the Whisper
    large-v3 encoder (reused) and a two-linear projector feeding a Llama decoder (reused), at reference
    parity against transformers on the released weights (761 base tensors, encoder/audio/logit cosine
    ~1.0, greedy 8/8); the backend transcribes the validation clip exactly, reading `NFKInputAudio` and
    a language code under `NFKInputPrompt`. Its tokenizer is Mistral's tekken (`NFKMLXTekkenTokenizer`).
  - `Canary-1B-v2` — **SHIPPED** (`NFKMLXCanary`): a multitask ASR/translation model, the biased
    FastConformer encoder (reused from Parakeet) feeding a Transformer attention encoder-decoder, at
    reference parity against NeMo's `EncDecMultiTaskModel` on the released weights (1475 base tensors,
    encoder/decoder seam cosine ~1.0, greedy decode transcribes the validation clip exactly). The backend
    reads `NFKInputAudio`, with its languages under `NFKParameterSourceLanguage` and `NFKParameterTargetLanguage`.
  - `Phi-4-multimodal` — **SHIPPED** (`NFKMLXPhi4MM`): image, speech, and text in one Phi-4-mini
    decoder whose per-modality LoRAs run as a mixture, fed by a SigLIP image tower in dynamic-HD crops and
    a Conformer speech tower. At reference parity against the release's own code on the released weights
    in all four of its modes (seam and logit cosines ~1.0, every answer token-exact from raw inputs); the
    backend transcribes the validation clip and captions the validation photo exactly. It reads a
    conversation under `NFKInputMessages` (or `NFKInputPrompt`), any number of pictures under
    `NFKInputImage` / `NFKInputImages` and clips under `NFKInputAudio` / `NFKInputAudios`, and samples
    under `NFKParameterTemperature` / `NFKParameterTopP` / `NFKParameterSeed`.
  - the `SNAC` and `DAC` neural codecs — the codec class the toolkit had no path for. Codec tokens are
    what a speech-LLM TTS generates, so this unlocks that whole approach. **`DAC` is SHIPPED**
    (`NFKMLXDAC`): the 44.1 kHz model (encoder + residual vector quantizer + decoder, the decoder reusing
    the Music 3 Snake blocks), at reference parity against `descript-audio-codec` — codebook tokens
    matching exactly (783/783) and the decoder reconstructing at cosine 0.99999999999986. `encode`
    returns the tokens; `decode` and the backend reconstruct. **`SNAC` is SHIPPED too** (`NFKMLXSNAC`,
    the 24 kHz speech model): a multi-scale codec whose codebooks code at different temporal rates (strides
    `[4,2,1]`), with depthwise convolutions and a decoder noise block, at reference parity against the
    `snac` package — per-codebook tokens matching exactly (42/42) and the decoder reconstructing at cosine
    0.9999999999998 (noise disabled, its expected contribution zero).
  - `pyannote` diarization — who-spoke-when over a recording. BLOCKED: `pyannote/segmentation-3.0`
    is a gated repository and no token is available here.
  - `Chatterbox` voice cloning (MIT) — **SHIPPED** (`NFKMLXChatterbox`): all five networks (VoiceEncoder,
    S3 speech tokenizer, the T3 Llama with llama3 rope scaling, S3Gen's flow-matching decoder, the HiFT
    vocoder) at reference parity on the released weights, stage by stage; a clip synthesized in the
    validation clip's voice transcribes back through the package's own Parakeet exactly.
  - **Speech restoration (dereverberation, denoising, bandwidth extension)** — the remaining audio
    capability, widened from the earlier four-model note into a full build order by a 2026-09-05
    survey of the family. The ordering favors redistributable weights, a runnable CPU oracle, and
    reuse of shipped infrastructure.

    Two shared primitives come first, because most models here read them: a complex-STFT front end
    that carries phase (SGMSE+, MP-SENet, CMGAN, FRCRN, DeepFilterNet, and MossFormer2 all need it)
    and an ERB filterbank (GTCRN and DeepFilterNet). Building these two well de-risks two thirds of
    the table.

    1. **MP-SENet** (`yxlu-0102/MP-SENet`, MIT) — **SHIPPED** (`NFKMLXMPSENet`): a single-forward
       enhancer denoising magnitude and phase in parallel, about 2M parameters, at reference parity on
       the released 16 kHz `g_best_dns` (end-to-end waveform cosine > 0.999). The released core is a
       TS-TRANSFORMER (the repo's `conformer.py` is unused): `norm1` → fused-QKV self-attention →
       `norm2` → an FFN of a bidirectional GRU, leaky-ReLU, and a linear → `norm3`. Its attention and
       GRU are `batch_first=False`, so they run over the leading axis of the reshaped tensor (the
       batch_first trap); the fix is one transpose in the transformer block. The shared complex STFT
       (`NFKMLXComplexSTFT`) and GRU (`NFKMLXRecurrent`) come from here.
    2. **GTCRN** (`Xiaobin-Rong/gtcrn`, MIT) — **SHIPPED** (`NFKMLXGTCRN`): a 48.2K-parameter grouped
       TCRN (ERB, subband features, grouped-conv encoder/decoder, a dual-path grouped RNN, a complex
       ratio mask) small enough to run per frame in real time, at reference parity on the released
       `model_trained_on_dns3` (waveform cosine > 0.999, every seam exact). Five load-bearing facts,
       each caught by seam isolation: the ERB projections are bias-free fixed filterbanks; the
       transposed-convolution weight transpose is group-aware; the shared GRU must add the new-gate
       hidden bias on the first step (MLX's GRU omits it); the deconv front-pads time and lets its own
       padding remove the excess; and MLX's grouped transposed convolution is run one group at a time,
       because its grouping does not match PyTorch's. Its STFT window is a square-root Hann.
    3. **SGMSE+** (`sp-uhh/sgmse`, MIT) — **SHIPPED** (`NFKMLXSGMSE`): the generative dereverberation
       anchor, with a dedicated dereverb checkpoint (16 kHz WSJ0-REVERB, 48 kHz EARS-Reverb) matching
       the mic-room task. The `NFKMLXNCSNppNet` score network is standard MLXNN but for the FIR
       anti-aliasing resample (`NFKSGMSEFIR.upfirdn2d`, kernel [1,3,3,1], a depthwise pad-plus-strided
       conv the DAC/SNAC resamplers resemble); it is ported as the reference's flat `all_modules` list
       (a `[Module]` array, keys match with no remap) walked by an index counter that mirrors the
       reference forward. The complex spectrogram packs into four real channels
       ([xt.re, xt.im, y.re, y.im]); the EMA weights are what inference reads (the converter lets
       torch_ema apply them, then dumps `dnn.state_dict()`). The sampler is the OUVE variance-exploding
       SDE (`NFKMLXOUVEScheduler`, a value type with the grounded closed-form mean / std / diffusion)
       driven by a reverse-diffusion predictor plus an annealed-Langevin corrector. The front end is a
       Hann STFT (n_fft 510 / hop 128 → 256 bins) with the `|X|^0.5 · 0.15` amplitude compression
       and the time axis padded to a multiple of 64. This port implements the classic backbone='ncsnpp'
       path (score = `-dnn(cat[x_t, y], t)`); backbone='ncsnpp_v2' is a different forward and is out of
       scope. **At reference parity on the released EMA weights** — the net-seam cosine is
       1.000000000000 on BOTH released backbone variants: the classic `ncsnpp` (attention + progressive,
       `sp-uhh/speech-enhancement-sgmse`) and `ncsnpp_48k` (no attention, `progressive='none'`, plain
       Hann, output projection before the sigma division; the ReverbFX release). The port is
       config-driven for both (`progressiveOutputSkip` / `windowPower` / `attentionResolutions`), and the
       oracle records the geometry so the parity test builds a matching config from the record. Parity is
       measured at the deterministic net seam (a sampled clip's random stream is not reproducible). It
       unlocks StoRM.
    4. **StoRM** (`sp-uhh/storm`, MIT) — **SHIPPED** (`NFKMLXStoRM`): a stochastic-regeneration follow-on
       on SGMSE+. A DISCRIMINATIVE predictor (`NFKMLXNCSNppNet` in discriminative mode — no time embedding,
       no sigma scaling) produces an initial estimate, then the score net REGENERATES from it: the reverse
       SDE is re-centered on the denoised estimate and the score conditions on `[noisy, denoised]` (6 input
       channels), so the diffusion repairs only residual artifacts in far fewer steps. The NCSN++ backbone
       was generalized (`inputChannels` / `conditional` / `scaleBySigma`) to serve both roles, and SGMSE+
       stayed at parity. Both networks are at reference parity (denoiser and score seams cosine
       1.000000000000) at a tiny random configuration — the released combined checkpoints are GDrive-only,
       and the NCSN++ backbone itself is already at released-weight parity via SGMSE+.
    5. **MossFormer2 SE 48K** (`alibabasglab/MossFormer2_SE_48K`, Apache) — **SHIPPED**
       (`NFKMLXMossFormer2SENet`): a full-band 48 kHz production denoiser, the one high-fidelity denoiser
       in the family with redistributable weights and a clean oracle (Alibaba's ClearerVoice). The
       mask-predicting MossFormer2 backbone (FLASH gated attention + `Gated_FSMN` — the FSMN memory
       reused from Chatterbox's S3 tokenizer) over a Kaldi-fbank front end is at reference parity on the
       released weights, measured on the M1 (float32): the fbank 1.0, the encoder and FLASH block 0
       0.99999994, FLASH block last and the mask 1.0, and the enhanced waveform 0.9999998. **Its
       super-resolution sibling is SHIPPED too** (`NFKMLXMossFormer2SRNet`, `mossformer2-sr`): the same
       backbone as a mel-to-mel restorer, a Snake HiFi-GAN generator, and the decode path's scipy
       bandwidth substitution ported in double precision, at reference parity on the released weights
       on the first numeric run (mel 1.0, backbone 1.0, generator 0.9999999999987, substitution 1.0,
       end to end 0.9999999999992).
    6. **DeepFilterNet3** (`Rikorose/DeepFilterNet`, MIT/Apache) — **SHIPPED** (`NFKMLXDeepFilterNet`):
       a real-time 48 kHz denoiser beside `NFKMLXDenoiser` (about 2.3M parameters, a `SqueezedGRU_S`
       ERB encoder / decoder plus a 5-tap per-bin complex deep-filtering FIR on the lowest 96 bins). Its
       Rust `libdf` STFT / ERB / normalization DSP is reproduced in MLX + Swift. At reference parity on
       the released weights: every net seam and the DSP features exact, and the enhanced waveform
       0.9999999. Its dereverberation is weak, so it ships as a denoiser rather than the dereverb answer.
    7. **VoiceRestore** (`skirdey/voicerestore`, MIT) — **SHIPPED** (`NFKMLXVoiceRestore` /
       `NFKMLXBigVGAN`): a 301M flow-matching transformer over mel with a BigVGAN v2 vocoder, trained to
       fix noise, reverberation, clipping, and band-limiting together. The E2-TTS transformer (a
       `SimpleGateLoopLayer` gated-linear recurrence + adaLN attention/FFN over 32 register tokens), the
       BigVGAN vocoder (SnakeBeta + anti-aliased activations), the BigVGAN mel front end, and the midpoint
       CFM sampler are all at reference parity, seam by seam and end to end. It is the permissively
       licensed one-model general restorer, preferred over VoiceFixer and Resemble Enhance for the
       license and infrastructure fit.
    8. **Resemble Enhance** (`resemble-ai/resemble-enhance`, MIT) — **SHIPPED** (`NFKMLXResembleEnhance`):
       a five-network general restorer — a stage-1 STFT-mask 2-D UNet denoiser, a Latent Conditional Flow
       Matching stage (an IRMAE autoencoder + a WaveNet CFM velocity net over an exponential-decay midpoint
       ODE), and a UnivNet location-variable-convolution vocoder. All five networks plus the mel front end
       are at reference parity on the released enhancer_stage2 weights, seam by seam and end to end. (No
       community MLX port existed to diff against; the torch source is the only oracle.) VoiceFixer is the
       remaining alternative, superseded by this for the flow-matching + alias-free-vocoder infrastructure fit.
    9. **MetricGAN+** (`speechbrain/metricgan-plus-voicebank`, Apache) — **SHIPPED**
       (`NFKMLXMetricGANPlus`): the near-trivial BLSTM magnitude mask, run first as the plumbing smoke
       test. At reference parity on the released weights on the first numeric run against speechbrain's
       own `SpectralMaskEnhancement` (features 1.0, mask 1.0000001, waveform 1.0000001). The plumbing it
       tested moved two things into the shared complex STFT: speechbrain's zero padding
       (`pad_mode="constant"`, where `torch.stft` reflects) and `torch.istft`'s `length`, which keeps the
       last frame's tail past the center trim (the reference passes the input length as `sig_length`).
    10. **CMGAN** (`ruizhecao96/CMGAN`, MIT) — **SHIPPED** (`NFKMLXCMGAN`): the conformer metric GAN's
       generator (a dense encoder, four two-stage conformer blocks with Shaw's relative position
       embedding, mask + complex-residual decoders over a `mag^0.3` compressed spectrogram), at reference
       parity on the repository's released checkpoint on the first numeric run (every seam ≥ 0.9999998,
       enhanced waveform 0.99999994). MP-SENet descends from it, so the dense and sub-pixel blocks are
       reused; the conformer and the complex decoder are what it adds.
    11. **FRCRN** (`alibabasglab/FRCRN_SE_16K`, Apache) — **SHIPPED** (`NFKMLXFRCRN`): the
       frequency-recurrent complex CRN (two complex UNets over a conv-STFT, a frequency-recurrent FSMN
       memory per stage, complex squeeze-excites, a time FSMN bottleneck, the mask `tanh(unet2) +
       tanh(unet1)`), at reference parity on the released weights on the first numeric run (every seam
       ≥ 0.99999994, enhanced waveform 1.0). The checkpoint stores every stage twice (flat attributes
       and ModuleLists); the consumer path reproduces ClearerVoice's decode padding grid because the
       frequency memories and the global pools read the padded clip.
    12. **NU-Wave 2** (`maum-ai/nuwave2`, BSD-3) — **SHIPPED** (`NFKMLXNUWave2`): diffusion bandwidth
       extension through short-time Fourier convolutions with BSFT band modulation and the released
       eight-step logSNR DDIM, at reference parity on the official checkpoint on the first numeric run
       (every seam and every step 1.0 from the reference's own start noise).
    13. **Apollo** (`JusperLee/Apollo`, CC-BY-SA-4.0) — **SHIPPED** (`NFKMLXApollo`): music
       codec-artifact restoration through an 80-band split, six band-Roformer + time-convolution layers,
       and GLU band heads, at reference parity on the released weights on the first numeric run (band
       features 0.9999988, every band-sequence layer 1.0, restored waveform 0.9999973). The weights are
       CC-BY-SA, which a consumer's attribution and share-alike terms inherit. **Every audio filler on
       this list is now shipped**; MossFormer2 SR covers speech bandwidth extension under Apache (item 5).

  - **Music transcription and structure**, two capabilities with no path here before, scoped together
    by a 2026-09-21 survey because they share a value-type foundation and both read a whole song.
    Transcription is audio to MIDI; structure is beats, downbeats, tempo, and the functional sections
    (intro, verse, chorus) a track divides into. The core gained `NFKMIDINote`, `NFKMIDISequence` (with
    a Standard MIDI File writer), and `NFKMusicBeat`, under `NFKOutputMIDI`, `NFKOutputBeats`, and
    `NFKOutputTempo`; a section is a labeled span, which `NFKAudioSegment` already carries.
    `Basic Pitch` (Apache-2.0) is **SHIPPED** (`NFKMLXBasicPitch`): the instrument-agnostic note
    transcriber, 35,736 parameters, at reference parity against Spotify's own released ONNX graph on
    the first numeric run (front end and all three heads at cosine 1.0, the ten notes of the reference
    clip matching in pitch, start, and end, every pitch-bend curve identical). `All-In-One` (MIT) is **SHIPPED** too (`NFKMLXAllInOne`): beats, downbeats, tempo, and labeled
    sections, read from the four stems the shipped HT Demucs produces, at reference parity seam by
    seam and through its post-processing, with madmom's bar-pointer beat decoder ported beside it
    (`NFKMLXBarTracker`). `MuScriptor` is **SHIPPED** too
    (`NFKMLXMuScriptor`): the 2026 multi-instrument transcriber, mel in and MT3 tokens out, one MIDI
    track per instrument, at reference parity both at a tiny random configuration and on the released
    medium weights (prefill logits 1.0000002, all 17 decoded tokens and every decode action
    identical, four notes end to end). Its weights are CC BY-NC 4.0 behind an auto-approve gate, so
    they ship gated the way Music 3's are; the vendor attribution reported in the press is not
    confirmed by any vendor organization on Hugging Face. `hFT-Transformer` (code
    MIT, weights CC BY-NC-SA 4.0) is
    **SHIPPED** too (`NFKMLXHFTTransformer`): Sony's ISMIR 2023 piano transcriber, which attends
    across frequency to turn mel bins into note queries and then across time to refine them, at
    reference parity on the released MAESTRO weights (every head 1.0, the velocity argmax exact on
    22528 of 22528 frame-note pairs, all nine notes of the validation clip matching). It is the
    accuracy counterpart to the instrument-agnostic Basic Pitch. The bucket is closed; ByteDance's
    high-resolution piano transcriber, which `xavriley/midi-transcription-models` carries fine-tuned
    to guitar, bass, and saxophone under MIT, is the natural next addition. Notes:
    `Docs/agent-reference/mlx-models-music-transcription-structure.md`.

    Skipped or blocked: `Miipher-2` has no open weights (the USM encoder is proprietary); `AudioSR`
    carries AudioLDM-derived weights with a CC-BY-NC-SA risk; `SEMamba` needs a Mamba selective-scan
    subsystem the toolkit has not built; `AnyEnhance` has an unclear research license. Declipping has
    no strong dedicated redistributable model, so the general restorers cover it.
- **Image.**
  - `Z-Image Turbo` (6B, Apache) — the leading open text-to-image model, it fits a Mac. **The DiT stage
    is SHIPPED** (`NFKMLXZImageTransformerNet`): the single-stream S3-DiT — image and caption tokens
    concatenated into one self-attention sequence, a `noise_refiner` / `context_refiner` / unified
    `layers` structure, sandwich RMS norms, 4-chunk adaptive modulation, SwiGLU FFN, and a 3-axis complex
    rotary — at reference parity against diffusers on the first numeric run (velocity cosine
    0.9999999999999653, pad-token path exercised), verified in isolation with recorded Qwen3 captions.
    **The full text-to-image pipeline is now COMPLETE** (`NFKMLXZImagePipeline`): the Flux VAE is the
    shared `NFKMLXSDAutoencoder` under a `.flux` preset (quant convolutions dropped, a centering
    shift/scale), at reference parity against diffusers; the Qwen3-4B text step is the shipped Qwen3
    decoder read at its penultimate hidden state, so it needs no new port; and the flow sampler was
    already shipped. The image-to-image edit path also ships (`generate(image:strength:)`), diffusers'
    own Z-Image img2img.
  - `SANA` (0.6B) — the only new text-to-image model small enough for a phone. **The DiT stage is
    SHIPPED** (`NFKMLXSANATransformerNet`): the linear-attention DiT — ReLU O(N) self-attention, GLUMBConv
    gated-depthwise Mix-FFN, softmax cross-attention to the Gemma text, PixArt-α shared-timestep
    modulation — at reference parity against diffusers on the first numeric run (velocity cosine
    0.9999999999999959). **The DC-AE stage is SHIPPED too** (`NFKMLXDCAutoencoderNet`): the 32×
    deep-compression autoencoder — ResBlocks + EfficientViTBlocks (multiscale ReLU linear attention +
    GLUMBConv) + pixel-shuffle up/down blocks — at reference parity against diffusers (latent cosine
    0.99999999999993, decode 0.99999999999998). **`NFKMLXSANAPipeline` chains it end to end** (DiT + flow
    → DC-AE decode; caller supplies the Gemma embedding). The released DPM-Solver sampler is now ported
    (`NFKMLXDPMSolverScheduler`, at reference parity), and the Gemma-2 text encoder is ported
    too (`NFKMLXGemma2Net`, at parity) — SANA runs end to end from a raw prompt.
  - `Stable Diffusion 3 / 3.5` and `FLUX.1` — the leading open text-to-image families. **SHIPPED.** The
    SD3 MMDiT (`NFKMLXSD3TransformerNet`, dual-stream joint attention, RMS q/k norm, MMDiT-X dual
    attention, cropped sincos positions) and the FLUX transformer (`NFKMLXFluxTransformerNet`, double +
    single stream, axial rotary, guidance embedding) are at reference parity against diffusers at a tiny
    random configuration (SD3 velocity 0.9999999999999865, FLUX 0.9999999999998679). `NFKMLXSD3Pipeline`
    and `NFKMLXFluxPipeline` chain each with the rectified-flow schedule and the autoencoder (SD3's VAE
    keeps the quant convolutions, FLUX's is the `.flux` VAE); FLUX packs the latent and takes the
    guidance embedding (`[dev]`) or none (`[schnell]`). The released sizes are held to the module by
    shape against their transformers' own safetensors headers: SD3.5-large (1227 tensors), SD3.5-medium
    (909, the dual-attention path), FLUX.1 [schnell] (1156), FLUX.1 [dev] (1160), each 0 missing /
    mismatched / unaccounted. The caller supplies the text embedding (T5-XXL + CLIP, the shipped
    encoders); the FLUX.1 [dev] weights are research-licensed and gated, so ungated mirrors provide the
    structural headers. FLUX.1 [schnell] is now measured on its released weights too, from the ungated
    `cocktailpeanut/xulf-s` mirror: the transformer at numeric parity against diffusers (velocity
    0.99998, bfloat16), and the end-to-end text path `NFKMLXFlux` (`NFKMLXFluxTextEncoder`: CLIP-L pooled
    + T5-XXL sequence, `image(forPrompt:)`) at reference parity against transformers' `CLIPTextModel` and
    `T5EncoderModel` (CLIP-L pooled 0.99997, T5-XXL 0.9995). A whole 24 GB generation runs on a machine
    that can hold it.
  - `FLUX.2` (32B [dev] / 3.88B [klein] 4B, non-commercial) — **[klein] is SHIPPED END TO END**
    (`NFKMLXFlux2TransformerNet`), at reference parity against diffusers (velocity
    0.9999999999999934, first numeric run) and held to the released FLUX.2 [klein] 4B headers by shape
    (169 tensors, 0 missing / mismatched / unaccounted). It moves the modulation onto the model, fuses
    the single-stream block's attention and MLP into one projection each way, uses a SwiGLU
    feed-forward, and rotates over four axes. [dev] and [klein] 9B are gated; the [dev] geometry is
    pinned instead by the release's published parameter total, which the declared configuration
    reproduces to the tensor. `NFKMLXFlux2` runs [klein] end to end from a release directory: the
    autoencoder (the shared `AutoencoderKL` at 32 latent channels) with `NFKMLXFlux2LatentCodec` (a
    2×2 patch folded into the channel axis, then a BatchNorm's running statistics in place of a scalar
    scale and shift, decode 0.9999999999998801), the text front end (THREE intermediate Qwen3 layers
    concatenated per token, 1.0000000000000013, over a right-padded sequence whose attention mask
    moves the conditioning by 7e-4 if dropped), the release's own chat template (text and ids exact,
    including the empty think block `enable_thinking=False` appends), and the empirical sigma shift
    that depends on the step count as well as the sequence length. [dev] reads Mistral-Small 3, which
    this package does not carry, and is gated besides, so the end-to-end path is klein's.
  - `LTX-2` (22B, community license) — **SHIPPED end to end** (`NFKMLXLTX2Generator`, registered as
    `ltx-2.3` and `ltx-2.5`), the first model here that denoises video and AUDIO together. Six attentions a block, an
    across-heads query/key norm, per-head sigmoid gates, and a split rotary positioned by each patch's
    midpoint in seconds and pixels. At reference parity against diffusers in both released
    arrangements (LTX-2.3 video 0.9999999999996182 / audio 0.9999999999999584; LTX-2.5 video
    0.9999999999996512 / audio 0.9999999999996835) and held to the released LTX-2.3 headers by shape
    (4186 tensors, 0 missing / mismatched / unaccounted), and LTX-2.5 too (4091 tensors). Every LTX-2.5 repository was gated when the transformer shipped, so the
    shape check runs against LTX-2.3, the same class. The video and audio decoders, the text
    connectors, the vocoder with bandwidth extension, and the pipeline with its three guidance passes
    ship at parity too (tiny pipeline clip 0.9999999999993114, waveform 0.9999999999988513), each
    released LTX-2.3 stage held to its headers by shape. LTX-2.5's diffusion decoder, both latent
    upsamplers, and the two-stage distilled recipe ship behind opt-in switches (released decoder
    0.9999999999995941, spatial upsampler 0.9999999999958689, temporal 0.9999999999915022). Its Diffusion
    Fidelity Rendering recipe ships end to end too (keyframe slots, the detailing IC-LoRA, temporal refine
    rounds, the tiled third spatial stage, image conditions, the keyframe-aware diffusion decode), each stage at
    parity against diffusers. LTX-2.5's full
    transformer (`ltx-2.5-full`), duration head (released weights 3.6821983 s against 3.682198 s), and prompt enhancer ship too, with
    LoRA and QLoRA fine-tuning measured against Lightricks' own trainer (loss 4.416752 equal, worst of 96
    adapter gradients 0.99999913). **LTX-2.3's distilled 1.1 refresh is SHIPPED** (`ltx-2.3-distilled-1.1`): the
    single-file distilled transformer over the dev release's components, the three LTX-2.3 upscalers (spatial
    ×2 1.1, ×1.5 1.0, temporal ×2 1.0) at their released weights against Lightricks' ltx-core, and the distilled
    LoRA 1.1 over the dev transformer.
  - `Qwen-Image 2.1` (7.1B, Qwen Research License) — **SHIPPED end to end.** A single-stream DiT whose
    attention is BLOCK-CAUSAL (`q >= kv or same image block`), so the caption reads causally while each
    image block stays bidirectional within itself, and whose text half modulates from timestep zero so
    its keys and values are identical at every step. `NFKMLXQwenImageNet` is at reference parity
    against diffusers (tiny random 0.9999999999995779; released 7.1B at its own bfloat16
    0.9988178088700854; structurally 297 tensors, 0 missing). Its autoencoder is not a new
    architecture: it is the Wan 2.2 residual VAE at `NFKMLXWanVAEConfiguration.imageOnly`, measured on
    the released weights at 0.9999999999995695. `NFKMLXQwenImagePipeline` chains them with the
    release's own flow schedule (`NFKMLXFlowMatchConfiguration.qwenImage21`, dynamic shift and a 0.02
    terminal stretch), and it matches diffusers' own pipeline at 0.9999999999998141 with and without
    the prefix KV cache the reference uses. The text encoder is the Qwen3-VL decoder this package
    already runs, read one layer before its final normalization, at 0.998 in aggregate on the released
    8B weights and 0.9996 or better at every token after the first, which carries a massive activation
    the last two layers cancel and so reads bfloat16 rounding rather than disagreement. The weights are non-commercial, which is the constraint on shipping it in a product.
  - `IP-Adapter` — image conditioning. **SHIPPED** (`NFKMLXIPAdapterImageProjection` /
    `NFKMLXIPAdapterAttention`): the image projection (a CLIP image embedding to a short token
    sequence) and the decoupled cross-attention (`text_attn + scale·ip_attn` through its own
    `to_k_ip` / `to_v_ip`), at reference parity against diffusers (cosine ~1.0). The ip tokens and
    scale are threaded into the shipped `NFKMLXSDUNet` cross-attention (attached per layer via
    `attachIPAdapter`), at reference parity on the released SD 1.5 adapter weights; the base UNet is
    frozen, so an adapter is a small file over a shipped SD model.
  - `TAESD` — **SHIPPED** (`NFKMLXTAESD`): the tiny SD autoencoder for an instant latent preview, at
    reference parity against madebyollin's own taesd (latent and decode cosine 0.9999999999, mean
    |difference| 1.9e-7). Encoder + decoder modeled as `[Module]` arrays so the numeric Sequential keys
    load with no remap.
  - `SigLIP 2` — **SHIPPED** (`NFKMLXSigLIP2`, base-patch16-224): the CLIP upgrade that doubles as a VLM
    vision tower. Vision ViT (reusing the SigLIP encoder) + attention-pooling head + a 256k-vocab text
    tower + sigmoid logit scale/bias, at reference parity against transformers (image and text embedding
    cosine 0.999999999999, logits to 1e-5).
- **Vision.** Scoped by a Sept 2026 recon; the build order was Depth Anything 3, then RT-DETR, then
  RF-DETR, and BiRefNet (all SHIPPED), with SAM 3 awaiting accepted terms on its gated repository.
  - `Depth Anything 3` (monocular) — **SHIPPED** (`NFKMLXDepthAnything3`): DA3-SMALL, at reference
    parity on the released weights, seam by seam, against the authors' `depth_anything_3` package (the
    four hooked backbone features ≥ 0.9999999999962167; the exp-depth map 0.9999999999999011,
    mean-removed 0.9999999999101674; the ray map 0.9999999999998513; the predicted pose encoding
    0.9999999999992621). The backbone is a DINOv2 ViT variant, not a reuse of
    the V2 encoder: from block 4 it adds a 2D rotary embedding, per-head query/key normalization, a
    learned camera token injected into the class-token slot, and alternating local/global attention
    whose cross-view "global" blocks collapse to query/key-normalized self-attention for a single
    image. Each hooked feature concatenates the preceding local block's output with the current
    global block's (`cat_token`), so the DualDPT head reads twice the embedding width. The whole
    released model is built and every released tensor loads: both DualDPT branches, the camera decoder,
    and the camera encoder, with `NFKMLXDepth3Estimator` carrying the camera and the Plücker ray map
    beside the depth backend. The output convention is exp-depth, not V2's
    relative disparity. Reaching parity found that the head's two `ConvTranspose2d` resize layers need
    the transposed-convolution axis order (`[C_in, C_out, kH, kW]` → `[C_out, kH, kW, C_in]`), not a
    regular convolution's — both are square, so the wrong order loaded silently and scrambled the
    kernel (stage cosines ~0.01), a latent defect the shipped V2 port carried too and that is now
    fixed there — along with the larger V2 bug the audit surfaced: its DPT fusion upsampled nearest
    where the reference uses bilinear with align_corners, which was the dominant cause of V2's ~0.998
    parity (now ~0.9999 across all three sizes).
  - `RT-DETR` — a detector that avoids YOLO's AGPL. **SHIPPED** (`NFKMLXRTDetr`): the ResNet-D
    backbone, hybrid encoder, query selection, and the deformable-attention decoder (a `grid_sample`
    gather MLX expresses with `takeAlong`), at reference parity against transformers seam by seam and
    on the released `rtdetr_r50vd` weights end to end. RT-DETRv2 is **SHIPPED** through the same port:
    v2 changes only the decoder's deformable sampling, which `NFKMLXRTDetrConfiguration` carries as
    `decoderOffsetScale` and `decoderMethod` (`NFKMLXRTDetrSamplingMethod`, bilinear or nearest-cell).
    Every released v2 configuration repeats its RT-DETR namesake's geometry and its sampling settings, so
    the four presets are their v1 counterparts, at reference parity against transformers'
    `RTDetrV2ForObjectDetection` on all four released checkpoints and on a tiny configuration that sets
    the discrete sampling no release uses.
  - `RF-DETR` (base) — the license-clean detector following RT-DETR. **SHIPPED** (`NFKMLXRFDetr`): a
    windowed DINOv2 backbone (per-block window partition, global attention at the out-index layers), a
    C2f/RepVGG projector, two-stage Group-DETR query selection, mixed queries, and an LW-DETR deformable
    decoder, at reference parity against transformers' `RfDetrForObjectDetection` (5.16) on a tiny config
    and on the released `Roboflow/rf-detr-base` weights end to end. The released file loads directly on
    device — `loadWeights` converts the original Roboflow naming (`backbone.0.encoder.encoder.*`,
    `transformer.*`, `refpoint_embed`) and splits the fused self-attention projection into q/k/v — and
    `detect()` applies the image processor's ImageNet normalization. Two seam bugs were caught: the
    global-attention re-partition shape (it reads the unpartitioned shape), and the position-embedding
    interpolation's antialiased-bicubic coefficient (torch's antialias uses the PIL a=-0.5, not the
    -0.75 of the non-antialias path).
  - `BiRefNet` (MIT) — high-resolution matting. **SHIPPED** (`NFKMLXBiRefNet`): at reference parity on
    the released weights, every seam ~1e-12. The `ASPPDeformable` decoder's deformable convolution
    reduces to the same bilinear-gather (`takeAlong`) primitive used for RAFT/RIFE/RVM and RT-DETR's
    deformable attention, so no DCNv2 Metal kernel was needed for correctness; the work was the
    Swin-v1-L backbone (which reuses SwinIR's window attention).
  - **The single-image successors of the older shipped models — SHIPPED.** Each replaces a model the
    toolkit already carried with the newer network its own authors published, so the older entry stays
    for the checkpoints that exist only for it. `NFKMLXISNet` (IS-Net, the DIS project) follows U²-Net:
    the same Residual U-blocks behind a stride-2 stem, wider stages, and six separate side maps.
    `NFKMLXHAT` follows SwinIR: window attention plus a channel-attention convolution branch in every
    block and an overlapping cross-attention block closing every group, whose relative-position index
    relies on PyTorch reading negative indices from the end of the bias table. `NFKMLXAdaIN` follows
    fast style transfer, handling any style image instead of one baked per checkpoint.
    `NFKMLXZeroDCEPlus` follows Zero-DCE with depthwise-separable convolutions and one shared curve.
    Real-ESRGAN gained its two later compact releases, and the CLIP towers gained MetaCLIP's weights.
    All at reference parity. MetricGAN+ keeps its place as the deliberate smoke-test baseline: the
    MetricGAN-U weights are not served.
  - **YOLOv9 through YOLO26 — SHIPPED.** `NFKMLXYOLOGenerations` covers every generation after the
    shipped v8 and every released size of each, at reference parity against ultralytics. One graph
    interpreter builds them from the reference's own layer rows rather than five separate ports. Three
    of the load-bearing details are visible only in the released checkpoints: YOLOv12's positional
    encoding carries a bias no other generation's does, YOLO26's pooling stage drops its activation and
    adds its input, and the end-to-end heads select over anchor-and-class pairs so one anchor can be
    reported twice. The licence is ultralytics' AGPL-3.0, so RT-DETR and RF-DETR remain the
    licence-clean detectors.
  - `SAM 3 / 3.1` — the successor to the shipped SAM 2, and a large staged effort rather than an
    increment. The SAM 2 Hiera encoder does not transfer: SAM 3 uses a different Perception Encoder, a
    CLIP-style text encoder, and a DETR detector, and only the tracker and mask decoder reuse SAM 2.
    transformers v5 carries a CPU `Sam3Model` oracle, and the released stack is `Sam3VideoModel` over a
    detector and a `sam3_tracker_video`. The project accepts Meta's SAM License and the terms are
    accepted for the token's account, so both repositories are reachable; at 3.45 GB (3.0) and 3.50 GB
    (3.1) either runs here. The two ship an identical `config.json`, so 3.1 is a checkpoint over the
    same geometry. Much of the stack has a precedent in the toolkit: the CLIP text tower, the DETR
    encoder and decoder (RT-DETR / RF-DETR), and the mask decoder and tracker (SAM 2). The backbone is
    the new piece.
  - `SAM 2.1` — the four `facebook/sam2.1-hiera-*` sizes, Apache-2.0 and ungated, refreshing the
    checkpoints behind the shipped SAM 2 encoder, memory encoder, and memory attention.
- **Video generation**, a new capability the toolkit lacks (it only interpolates and upscales today).
  - `LTX-Video` / `LTX-2` — the first video generator here, with MLX ports available as parity
    references. **The VAE stage is SHIPPED** (`NFKMLXLTXVideoVAE`): the causal 3D autoencoder
    (`AutoencoderKLLTXVideo`) — causal Conv3d, RMSNorm resnets, stride-2 downsamples, a 3D pixel-shuffle
    upsampler, patchify/unpatchify — at reference parity against diffusers on the first numeric run
    (latent cosine 0.99999999999, decode cosine 0.99999999996; every encoder seam exact). **The DiT stage
    is SHIPPED too** (`NFKMLXLTXTransformer`): the 2B denoising transformer — 28 adaLN blocks with 3D
    rotary self-attention, cross-attention to text, RMS qk-norm, gelu-approx feed-forward — at reference
    parity against diffusers (velocity cosine 0.99999999999, every seam exact), verified in isolation with
    recorded text embeddings. **The full text-to-video pipeline is now COMPLETE**: the T5-XXL text encoder
    (`NFKMLXT5Encoder`, text-embedding cosine 0.99999999998 against transformers), the rectified-flow
    sampler (`NFKMLXFlowMatchScheduler`, `FlowMatchEulerDiscreteScheduler` with dynamic shifting, schedule
    exact to the reference), and the pipeline glue (`NFKMLXLTXPipeline`: T5 → DiT+flow loop with
    classifier-free guidance → VAE decode) all ship, so LTX-Video runs end to end. The T5 encoder and the
    flow sampler are reusable across the other flow-matching models (Wan 2.2 shares the T5 family; Z-Image
    / SANA / Flux share the flow sampler).
  - `Wan 2.2` — for quality. **The DiT stage is SHIPPED** (`NFKMLXWanTransformerNet`): the text-to-video
    transformer — a `Conv3d`-patchified video latent, a 3-axis interleaved rotary (the Z-Image rope
    reused), self + cross attention with an across-heads RMS q/k norm, gelu FFN, and PixArt-α adaptive
    norms — at reference parity against diffusers on the first numeric run (velocity cosine
    0.9999999999999767). **The 3D causal VAE is SHIPPED too** (`NFKMLXWanVideoVAENet`, the hardest port
    of the batch): a stateful feat_cache STREAMING autoencoder (chunked encode, per-frame decode) at
    reference parity (encoder 0.9999999999999997, decode 0.999999999999892). **`NFKMLXWanPipeline` chains
    it end to end** (DiT + UniPC flow sampler → 3D VAE decode; caller supplies the umT5 embedding).
    The released UniPC sampler is now ported (`NFKMLXUniPCScheduler`, at reference parity), and umT5
    is verified (`NFKMLXT5Encoder` per-layer-bias mode) — Wan runs end to end from a raw prompt.
    **Wan 2.2 Animate 2 is SHIPPED** (`NFKMLXWanAnimateGenerator`, `wan2.2-animate-14b` and the distilled
    `wan2.2-animate-14b-distilled`): a reference image and a driving video in, a clip out, end to end from
    the diffusers release directory. The transformer (`NFKMLXWanAnimateNet`) is the
    character-animation DiT, which adds an image cross-attention branch and an in-context reference
    mechanism — one pass stores the reference latents' keys and values, each denoising pass attends
    over them per frame. Reference parity across both passes at a tiny configuration (reference pass
    0.9999999999999781, generation 0.99999999999998, a chunked generation 0.9999999999999801), and
    the released 14B file held to the module by shape (1303 tensors, nothing missing or unaccounted).
    The pipeline adds the CLIP ViT-H/14 image encoder and the segment loop (frame-rate resampling,
    letterboxing, zigzag padding, a per-segment encode and reference pass, and a per-segment decode whose
    last frames condition the next segment), at reference parity against diffusers' modular
    `WanAnimate2Blocks` end to end over a small random release in the released layout. The 50 GB
    release runs where the transformer streams its blocks or packs them (about 9.6 GB at 4 bits).
    **Wan 2.2 Fun is SHIPPED** (`NFKMLXWanFunGenerator`, the six `wan2.2-fun-*` releases): Control, InP, and
    Control-Camera at 5B and A14B, read from alibaba-pai's original-layout directories and at reference parity
    against VideoX-Fun's own pipelines on test-dev releases, with LoRA fine-tuning against DiffSynth-Studio
    (A14B) and VideoX-Fun (5B).
    **Wan 2.2 VACE-Fun is SHIPPED** (`NFKMLXWanFunGenerator`, `wan2.2-vace-fun-a14b`): two experts with VACE blocks
    that follow a control video or fill a masked video with subject reference images, at reference parity against
    VideoX-Fun's own `Wan2_2VaceFunPipeline` on a test-dev release, with LoRA fine-tuning of the VACE blocks against
    DiffSynth-Studio.
    **Wan 2.2 S2V is SHIPPED** (`NFKMLXWanS2VGenerator`, `wan2.2-s2v-14b`): a reference image speaking or singing a
    speech track, read from Wan-AI's original-layout directory and at reference parity against Wan-Video/Wan2.2's own
    `WanS2V.generate` on a test-dev release, pose-driven segments included, with LoRA fine-tuning against
    DiffSynth-Studio.
    **Wan-Dancer is SHIPPED** (`NFKMLXWanDancerGenerator`, `wan-dancer-14b`): a reference image dancing to a music
    track, keyframes planned over the whole track and rendered at 30 frames a second, read from Wan-AI's release
    directory and at reference parity against Wan-Video/Wan-Dancer's own pipeline on a test-dev release, librosa's
    music features ported, with LoRA fine-tuning against DiffSynth-Studio.
    **SkyReels V2 diffusion forcing is SHIPPED** (`NFKMLXSkyReelsV2Generator`, `skyreels-v2-df`, `-14b-540p`,
    `-14b-720p`): text-to-video, image-to-video, and video extension of any length, each latent frame on its own
    schedule, read from Skywork's diffusers release directories and at reference parity against diffusers'
    diffusion-forcing pipelines on a test-dev release, with LoRA fine-tuning against finetrainers' Wan recipe over
    SkyReels' own forward.
    **Self-Forcing is SHIPPED** (`NFKMLXSelfForcingGenerator`, `self-forcing-dmd`): four-step causal text-to-video
    over Wan 2.1 T2V 1.3B, three latent frames a block through a key-value cache, read from the release's pickle
    checkpoint and the base's original layout, at reference parity against guandeh17/Self-Forcing's causal pipeline
    on a test-dev release, with its DMD distillation measured against the official trainer.
    **Krea Realtime 14B is SHIPPED** (`NFKMLXKreaRealtimeGenerator`, `krea-realtime-14b`): streaming four-step causal
    text-to-video and video-to-video over Wan 2.1 T2V 14B, the cache rebuilt from the latest frames before each block,
    at reference parity against the release's own modular blocks on a test-dev release, with LoRA fine-tuning
    against DiffSynth-Studio's recipe.
    **SkyReels V3 reference-to-video is SHIPPED** (`NFKMLXSkyReelsV3ReferenceGenerator`, `skyreels-v3-r2v-14b`): up
    to four reference images read as latent frames after the clip's, eight steps without guidance, at reference parity
    against SkyReels-V3's own pipeline on a test-dev release. **Its video extension is SHIPPED**
    (`NFKMLXSkyReelsV3ExtensionGenerator`, `skyreels-v3-v2v-14b`): a video continued in its shot for 5 to 30 seconds or
    across a cut for 2 to 5, each by its own transformer, at reference parity against SkyReels-V3's own pipelines on a
    test-dev release. **Its talking avatar is SHIPPED** (`NFKMLXSkyReelsV3AvatarGenerator`, `skyreels-v3-a2v-19b`): a
    portrait speaking a track as long as the track, at reference parity against SkyReels-V3's own pipeline and audio
    preprocessing on a test-dev release.

One port waits on weight access here rather than on engineering: pyannote diarization (gated
`pyannote/segmentation-3.0`). It needs a credential the way the gated Stable Diffusion 2.1 base does,
which `NFKHFHub.accessToken` / `HF_TOKEN` supply. SAM 3 / 3.1 needed the same and no longer does: its
licence terms are accepted for this project and the terms are accepted for the token's account, so
`facebook/sam3` and `facebook/sam3.1` both answer 200.

**SAM 3's image path is SHIPPED at released-weight parity** (`NFKMLXSAM3ImageModel`): a worded
prompt goes in and every instance it names comes out. The 32-layer 2-D-rotary ViT with its four-scale
FPN neck (ViT cosine 0.9999999999787), the causal CLIP text tower (0.99999999999980), and the
detector — a DETR encoder, a 200-query decoder with a presence token and a box-conditioned position
bias, a dot-product scoring head, and a mask decoder (boxes 0.99999999999422, masks
0.99999999996086). Chained end to end from a plate and token ids, masks 0.9999999962 and boxes
0.9999999998. What remains is box prompts and video — the geometry encoder and the tracker, 423 of
the release's 1797 tensors.

Licensing gates what ships as a default: permissive weights ship, research-only and vendor-licensed
weights (FLUX.1-dev, F5-TTS, DMD2, Apple's FastVLM and Depth Pro, Parakeet under NVIDIA/NeMo, and
MuScriptor under CC BY-NC 4.0) are gated the way Music 3's are, and a permissively licensed detector is preferred over an AGPL one. `ml-explore/mlx-lm` and `Blaizzy/mlx-audio` are the
standing parity oracles for the language and audio work.
