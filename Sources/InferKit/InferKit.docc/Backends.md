# Backends

One protocol, many engines — shipped, companion, and consumer-brought.

## Overview

A backend is any object conforming to ``NFKInferenceBackend``: `isReady`, a synchronous
`runInferenceForRequest:error:`, and an asynchronous `submitInferenceJobForRequest:`. The protocol is
the seam where an engine plugs in.

![One protocol, with shipped zero-dependency backends, companion engines, and consumer-brought engines.](backend-taxonomy)

### Shipped, zero-dependency

Pure Apple frameworks, always available:

- ``NFKPassthroughBackend`` — returns its inputs, so an effect renders unchanged with no model present;
  keeps builds and tests green without weights.
- ``NFKCoreMLBackend`` — in-process Core ML with image and tensor I/O.
- ``NFKCoreMLLanguageBackend`` — a Core ML causal-LM runner.
- ``NFKVisionTextBackend``, ``NFKVisionSegmentationBackend``, ``NFKVisionPoseBackend``,
  ``NFKVisionFaceBackend``, and ``NFKVisionFeaturePrintBackend`` — Apple's Vision framework behind the
  contract: text recognition, masks, pose, faces, and an image embedding, with no weights to ship.
- ``NFKVisionClassificationBackend``, ``NFKVisionAnimalBackend``, ``NFKVisionRectangleBackend``,
  ``NFKVisionContourBackend``, ``NFKVisionMeasurementBackend``, and ``NFKVisionRegistrationBackend`` —
  the rest of what Vision reports: a scene taxonomy, cats and dogs, four-cornered shapes and barcodes,
  traced outlines, named readings, and the alignment between two frames.
- ``NFKVisionTrackingBackend`` — a region followed across frames. It holds state, which no other
  backend does.
- ``NFKVisionCoreMLBackend`` — a Core ML model run through Vision, which resizes and crops the image
  the model's description asks for.
- ``NFKVideoToolboxBackend`` — Apple's neural video processors: upscaling, frame interpolation,
  optical flow, motion blur, and the temporal noise filter, on Apple silicon. The Simulator carries
  none of them.
- ``NFKSpeechRecognitionBackend`` — Apple's speech recognizer, transcribing a recording into text and
  per-word segments once the user allows it.
- ``NFKSoundClassificationBackend`` — Apple's everyday-sound taxonomy, a segment per analysis window.
- ``NFKSpeechSynthesisBackend`` — the system voices, answering the contract the remote and MLX voices
  answer.
- ``NFKTextEmbeddingBackend`` — NaturalLanguage's sentence vectors, with no model to ship.
- ``NFKRemoteBackend`` and ``NFKAnthropicBackend`` — the chat clients: one OpenAI-compatible, one for
  Anthropic's Messages API, which differs in its headers, its required `max_tokens`, and its top-level
  system prompt. ``NFKRemoteProvider`` names the services
  it is pointed at (hosted APIs, the OpenCode gateways that route each model to its maker's protocol,
  and the local runners Ollama, LM Studio, llama.cpp, and vLLM), and
  ``NFKRemoteModelCatalog`` lists the models a provider serves so a caller chooses one from the
  server's own list. Discovery probes the local ports and answers which runner is up, so calling code
  names none. A local runner's native API — what is installed and loaded, and Ollama's
  download and delete — is reached through ``NFKLocalModelRunner``. Both chat clients stream through
  the job form, cancel the request when the job is cancelled, take tools and a JSON Schema, and retry
  a rate limit through ``NFKRemoteTransport``, which reports a failing status under the core code an
  app acts on: rate limited (with the reset date), refused, or a backend failure.
- ``NFKRemoteEmbeddingBackend`` — an OpenAI-compatible embeddings client; the vector comes back under
  the same key the on-device embedders use.
- ``NFKRemoteSpeechBackend`` — an OpenAI-compatible text-to-speech client, answering with an
  `NFKAudioAsset` the way the on-device speech backend does.
- ``NFKRemoteImageBackend`` — OpenAI-compatible image generation, edits, and inpainting, chosen from the
  request the way the Stable Diffusion backend chooses. An image beside a prompt through the chat
  backends is a vision question; ``NFKImageCoding`` is the codec under all of it. Audio, PDFs, and a
  clip's sampled frames (``NFKVideoSampling``) ride beside the prompt the same way, and a chat model can
  speak its reply.
- ``NFKRemoteVideoBackend`` — video generation as a job (Gemini Veo, xAI, Together, OpenRouter, OpenAI), the first shipped
  ``NFKAsyncGenerationBackend``.
- ``NFKRemoteModerationBackend`` — per-category moderation scores and a verdict for text or an image.
- ``NFKTypeSafeBackend`` — TypeSafe AI's System One API, which serves Jev: typed answers to
  ``NFKDecisionQuestion``s about a state, rather than text.
- ``NFKOpenAIDecisionsBackend`` — OpenAI's Decisions API: the same questions and answers, with images
  beside the state.
- ``NFKGeminiDecisionsBackend`` — Gemini's Decisions API: the same questions and answers, with images,
  audio, video, and PDFs beside the state.
- ``NFKRemoteReranker`` — a query and documents in, their relevance scores and ranking out, the shape of the
  on-device rerankers.
- ``NFKRemoteResponsesBackend`` — the Responses API: service-run tools, reasoning summaries, background
  jobs, and continuation by response id.
- ``NFKGeminiGenerateContentBackend`` — Gemini's generateContent API, the native chat surface Google
  serves beside Interactions and the OpenCode gateways serve their Gemini models on.
- ``NFKGeminiInteractionsBackend`` — Gemini's native Interactions API: text, images, speech, music,
  transcription, and video from one endpoint, and Google's Deep Research and Antigravity agents.
- ``NFKGeminiVoiceLibrary`` — Gemini's voice library: list, design, remix, replicate, and delete the
  voices the Interactions backend speaks with.
- ``NFKGeminiEnvironmentStore`` — the sandboxes Gemini's Antigravity agent works in: list their files,
  read what the agent wrote, write files in, and delete them.
- ``NFKRemoteCompletionBackend`` — raw continuation and fill-in-the-middle for code.
- ``NFKRemoteOCRBackend`` — a document or image read into markdown, with a schema filled from it.
- ``NFKRemoteClassifierBackend`` — a hosted classifier's scores as classifications.
- ``NFKRemoteTokenCounter`` — what a request costs in the hosted model's own tokens.
- ``NFKRealtimeSession`` — a live WebSocket session: spoken conversation, full-duplex voice, streaming transcription and
  speech, live translation, and live music, one set of calls across the providers. GPT-Live also runs over WebRTC,
  with video, through a libwebrtc build the app embeds.
- ``NFKWebRTCRuntime`` — finds that build in the process, or reports what is missing.
- ``NFKRemoteFileStore`` — a hosted Files API: upload once, then name the file in requests.
- ``NFKRemoteRetrievalStore`` — hosted retrieval stores: create, fill, search, and delete.
- ``NFKPricedBackend`` — quotes a run of any backend, refuses one over a limit, and reports what it cost.
- ``NFKModelPrice`` — a model's token prices, and what a run's token counts come to.
- ``NFKRemoteUsageReporter`` — usage, spend, and balance, read with an administrative key.
- ``NFKRemoteTranscriptionBackend`` — an OpenAI-compatible audio-to-text client.
- ``NFKInferenceServer`` — serves the backends this process hosts to other machines: the
  OpenAI-compatible routes the clients above speak, OpenAI's Responses API and Anthropic's Messages API
  (so Codex and Claude Code run on a hosted model), and a native route that carries a whole request.
  Clients find it by address or over Bonjour. It hosts catalog models built on demand from their options,
  serves them under presets (`model@preset`) and aliases, and answers the catalog and memory estimates
  for its own machine.
- ``NFKServerIdentity`` — a self-signed TLS identity for the server, kept in a directory across
  launches without the keychain. Clients pin its certificate's SHA-256 fingerprint.
- ``NFKPinnedServers`` — the fingerprints automatic pinning remembers, one per Bonjour service
  name. Set as `NFKRemoteProvider.discoveryPinnedServers`, discovery pins each TLS server's advertised
  fingerprint on first use and reports a later different one.
- ``NFKRemoteInferKitBackend`` — the native route's client: every key of a request crosses, and the
  hosted backend's result and error come back as they were. It also reads the server's catalog, its
  machine's hardware profile, and a model's memory estimate there.
- ``NFKBalancedBackend`` — sends each request to one of several servers hosting the model, by expected
  wait, and moves a request that never started to the next server. Hosted in a server of its own, it
  makes that server a load balancer.
- ``NFKServerStatus`` — a server's status route read typed: each model's load and what its backend
  loaded, and the machine's state.
- ``NFKAsyncGenerationBackend`` — a subclassable submit → poll → fetch base for job-style generation
  services. Map the service's JSON through its template methods; the base owns the loop and the
  ``NFKInferenceJob``.
- ``NFKToolLoop`` — runs a conversation in which a model calls tools, with any backend that returns
  tool calls. ``NFKBackendTool`` makes any backend a tool, so one model calls another.
- ``NFKMCPClient`` — reads a Model Context Protocol server's tools as ``NFKInferenceTool``, over
  Streamable HTTP or, on macOS, over stdio from a server it launches and supervises through
  ``NFKSubprocess``.

### Companion (link to enable)

Bringing a heavier runtime is a matter of linking a package: InferKitMLX (60-plus MLX models across
image, video, audio, and language, plus the bundled Stable Diffusion `NFKMLXBackend`),
InferKitFoundationModels (Apple's on-device LLM), and InferKitAppleSwift (Apple's Swift-only speech,
document, lens-smudge, and translation APIs).

### Brought by you

Adopt ``NFKInferenceBackend`` directly, or expose an engine through ``NFKDynamicBackendProvider`` so
the core discovers it by name at runtime — see <doc:DynamicDiscovery>.

### Writing a subclassed async backend

```objc
@interface MyGenerationBackend : NFKAsyncGenerationBackend @end
@implementation MyGenerationBackend
- (NSDictionary<NSString *, id> *)submitBodyForRequest:(NFKInferenceRequest *)request {
    return @{ @"prompt": request.prompt ?: @"", @"model": self.modelName ?: @"" };
}
- (nullable NSString *)jobIdentifierFromResponse:(NSDictionary *)response { return response[@"id"]; }
- (BOOL)isSucceededStatusResponse:(NSDictionary *)response { return [response[@"status"] isEqual:@"succeeded"]; }
- (nullable NFKInferenceResult *)resultFromStatusResponse:(NSDictionary *)response error:(NSError **)error {
    return [NFKInferenceResult resultWithOutputs:@{ NFKOutputText: response[@"output"] ?: @"" }];
}
@end
```

## Topics

### Shipped backends

- ``NFKPassthroughBackend``
- ``NFKCoreMLBackend``
- ``NFKCoreMLLanguageBackend``
- ``NFKVisionTextBackend``
- ``NFKVisionSegmentationBackend``
- ``NFKVisionPoseBackend``
- ``NFKVisionFaceBackend``
- ``NFKVisionFeaturePrintBackend``
- ``NFKVisionClassificationBackend``
- ``NFKVisionAnimalBackend``
- ``NFKVisionRectangleBackend``
- ``NFKVisionContourBackend``
- ``NFKVisionMeasurementBackend``
- ``NFKVisionRegistrationBackend``
- ``NFKVisionTrackingBackend``
- ``NFKVisionCoreMLBackend``
- ``NFKVideoToolboxBackend``
- ``NFKSpeechRecognitionBackend``
- ``NFKSoundClassificationBackend``
- ``NFKSpeechSynthesisBackend``
- ``NFKTextEmbeddingBackend``
- ``NFKRemoteBackend``
- ``NFKAnthropicBackend``
- ``NFKRemoteEmbeddingBackend``
- ``NFKRemoteSpeechBackend``
- ``NFKRemoteImageBackend``
- ``NFKRemoteTranscriptionBackend``
- ``NFKAsyncGenerationBackend``

### Remote providers

- ``NFKRemoteProvider``
- ``NFKRemoteModelCatalog``
- ``NFKRemoteModel``
- ``NFKRemoteTransport``

### Tools

- ``NFKToolLoop``
- ``NFKToolInvocation``
- ``NFKInferenceTool``
- ``NFKBackendTool``
- ``NFKToolResult``
- ``NFKToolMessages``
- ``NFKMCPClient``
- ``NFKMCPTransport``
- ``NFKSubprocess``
- ``NFKSubprocessState``
- ``NFKSubprocessRestartPolicy``

### Serving

- ``NFKInferenceServer``
- ``NFKServedBackendBuilder``
- ``NFKServerRouteRequest``
- ``NFKServerRouteResponse``
- ``NFKServerKeyScope``
- ``NFKInferenceServerDelegate``
- ``NFKServerRunEvent``
- ``NFKServerRunState``
- ``NFKServerModelEvent``
- ``NFKServerModelEventKind``
- ``NFKServerModelEventReason``
- ``NFKServerClientEvent``
- ``NFKServerMCPSession``
- ``NFKServerMCPSessionEndReason``
- ``NFKServerIdentity``
- ``NFKServerIdentityError``
- ``NFKPinnedServers``
- ``NFKDiscoveredPinning``
- ``NFKRemoteInferKitBackend``
- ``NFKInferenceServerError``
- ``NFKBalancedBackend``
- ``NFKBalancingPolicy``
- ``NFKServerStatus``
- ``NFKServerModelStatus``
- ``NFKServerModelResidency``
- ``NFKServerRunStatus``
- ``NFKServerHostStatus``
- ``NFKServerLoad``
- ``NFKServingRuntimeStatus``

### Local runners

- ``NFKLocalModelRunner``
- ``NFKOllamaRunner``
- ``NFKLMStudioRunner``

### More remote services

- ``NFKRemoteVideoBackend``
- ``NFKRemoteModerationBackend``
- ``NFKRemoteReranker``
- ``NFKRemoteResponsesBackend``
- ``NFKGeminiGenerateContentBackend``
- ``NFKGeminiInteractionsBackend``
- ``NFKGeminiVoiceLibrary``
- ``NFKGeminiEnvironmentStore``
- ``NFKGeminiEnvironmentFile``
- ``NFKRemoteCompletionBackend``
- ``NFKRemoteOCRBackend``
- ``NFKRemoteClassifierBackend``
- ``NFKRemoteTokenCounter``
- ``NFKRealtimeSession``
- ``NFKRealtimeWebSocket``
- ``NFKWebRTCRuntime``
- ``NFKRemoteFileStore``
- ``NFKRemoteFile``
- ``NFKRemoteRetrievalStore``
- ``NFKModelPrice``
- ``NFKPricedBackend``
- ``NFKRemoteUsageReporter``
- ``NFKTypeSafeBackend``
- ``NFKOpenAIDecisionsBackend``
- ``NFKGeminiDecisionsBackend``

### Media coding

- ``NFKImageCoding``
- ``NFKImageColorReading``
- ``NFKVideoSampling``
