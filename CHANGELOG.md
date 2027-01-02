# Changelog

All notable changes to InferKit are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

While the version is below 1.0.0, a minor bump may change public API. SwiftPM treats a 0.x minor as
breaking, so `from: "0.1.0"` resolves 0.1.x only and a consumer opts into each minor deliberately.

## [Unreleased]

### InferKitFoundationModels (companion)

#### A capability belongs to the model, not to the OS

- `NFKFoundationModelsBackend` declares the image keys, `NFKParameterReasoningEffort`, and
  `NFKOutputReasoning` from the selected model's own `capabilities`, where it read the OS version
  before. Measured on macOS 27.3: the on-device model reports vision and guided generation and no
  reasoning, and Private Cloud Compute reports all three.
- A request that asks for a reasoning level the model does not report is refused with
  `kNFKError_InferenceUnsupported` before generation starts, in place of the framework's
  `unsupportedCapability` arriving partway through.
- The pure mappers stay gated on the OS alone, so they are still exercised without a model.

#### A constrained choice comes back as the request wrote it

- `NFKParameterChoices` promises exactly one of the caller's strings, and a guided reply can carry
  surrounding white space. The backend maps the reply to the caller's own string: an exact match
  first, then a match once both sides are trimmed.
- A reply that matches no choice fails with `kNFKError_InferenceBackendFailure` in place of returning
  a string the caller cannot compare.

### InferKit (core)

#### A result reports what the run cost

- `NFKOutputCost` holds the amount, the currency, and the basis: charged, list price, or estimated. OpenRouter,
  xAI, Perplexity's Agent API, and Black Forest Labs state a cost, for text, images, and video. Where a provider
  states none the output is absent, which does not mean the run was free.
- `NFKToolLoop` reports what all its turns cost together, and marks the sum with `NFKCostIsPartial` when a turn
  states no cost.
- Amounts are `NSDecimalNumber` values and add up exactly. Usage summed over the turns of a Responses run keeps
  fractions, which were cut off before.
- The server's chat route passes a charged cost on as `usage.cost`.

#### A price estimates the cost a provider does not state

- `NFKModelPrice` holds what a model charges for its input, cached, cache-written, and output tokens, with a
  second price for a long prompt, and `costForUsage:` applies it to a run's counts.
- `publishedPriceForModelName:provider:` answers the standard prices of OpenAI, Anthropic, xAI, Google Gemini, and
  DeepSeek text models as their own pages stated them, with the page and the day. A price announced for a later
  day holds from that day.
- `NFKRemoteModel` carries the price OpenRouter's list gives each model.
- `NFKRemoteUsageReporter` reads the credits left at Black Forest Labs, in dollars.
- It reads Mistral's usage by day, hour, or minute, for each model. Mistral's monthly report with its price list is
  now the report named `monthly`; it was the only one before.
- A balance or a cost it reports keeps the digits the service wrote. 70.4 could come back as 70.40000000000001.
- `NFKPricedBackend` runs any backend at a price. Every result gains a cost, `quoteForRequest:error:` gives the most a
  run can cost before it starts, and `maximumCost` refuses a run that can cost more, or whose cost cannot be known,
  with `kNFKError_InferenceCostLimitExceeded`.
- A backend can state the longest reply it lets a run have (`maximumOutputTokenCountForRequest:`).
  `NFKAnthropicBackend` does, since it raises a request's limit to make room for thinking.
- `NFKOutputUsage` counts the tokens written to the provider's cache (`NFKUsageCacheWriteTokens`), and those kept
  for the longer retention (`NFKUsageLongCacheWriteTokens`), for Anthropic, OpenAI, and OpenRouter.

#### A hosted reranker is a backend

- `NFKRemoteReranker` runs a request as the on-device rerankers do: a query and documents in, scores and a ranking
  out, with the token count, and the cost where OpenRouter states it.
- `NFKRerankScores` and `NFKRerankRankedIndices` name the two result fields in the core.
- Documents with equal scores keep their order in a hosted ranking.
- A backend can name its model's tasks (`supportedTasks`), and a descriptor derived from it carries them.

#### A hosted model sees Codex's MCP tools

- The served Responses route offers the tools Codex sends in named groups, which it had dropped. A call to one
  returns with its own name and its group's.

#### A server check reads no cache

- Checking whether a server answers no longer reads a stored reply, which could report a stopped server as running.
  A provider's check also opens no cache or cookie store on disk, which could use up its two seconds.
- `NFKRemoteProvider.reachabilitySession` sends these checks through an app's own session, for a proxy or a URL protocol
  class. A class registered with `registerClass:` no longer sees a check unless the app sets the shared session there.

#### The core compiles for the Simulator

- The Simulator SDK declares none of VideoToolbox's frame-processor configurations, because every
  `VTFrameProcessor_*.h` wraps its contents in `#if ! TARGET_OS_SIMULATOR`. `NFKVideoToolboxBackend`
  named them whenever the platform was not tvOS, so an app built for the iOS Simulator failed to
  compile against the core. The `NFK_VT_HAS_*` switches now read `TARGET_OS_SIMULATOR` first, and
  frame interpolation has its own switch, which is what the tvOS Simulator needed.
- Every task reports `isReady` NO in the Simulator and a run reports
  `kNFKError_InferenceUnsupported`, as on a machine whose processor is absent.
- The full check and CI compile `generic/platform=iOS Simulator` beside the device destination, which
  is the leg that would have caught this.

#### A live stream receives its client's first message

- The live route (`/v1/inferkit/live`) takes messages from the moment it answers the upgrade. A `start` sent right
  after the answer could be lost, and the client then waited for a reply that never came.
- A client that leaves right after the upgrade ends its session, and a message that arrives together with the upgrade
  request is answered.

#### Training from Objective-C and Swift

- `NFKTrainingEngine` is the protocol of an object that trains models. It lists `NFKTrainingRecipe` values (what
  an item holds, the settings and their defaults, what the run writes), reports a request's problems before
  anything loads, estimates the run's memory, and starts an `NFKTrainingJob`.
- `NFKTrainingItem` holds one example as inputs and outputs under the model's own keys. `NFKTrainingItemSource`
  gives the items one at a time, and `NFKTrainingItemList` holds them in memory.
- `NFKTrainingJob` reports the phase, each step (loss, learning rate, gradient norm, duration), and each
  checkpoint. Its handlers run one at a time and in order, and one set late receives the earlier reports.
  `cancel` writes no output, and `stopAndSave` writes the output as of the last step.
- `NFKTrainingCheckpoint` is a directory that takes its name once it is complete. It holds the adapter or the
  weights as of its step, with the options that load them.

#### An adapter report reads the base model diffusers states

- `NFKModelAdapterReport.baseModelName` reads the base model from the metadata diffusers writes into an adapter file, for a
  file without an `adapter_config.json` beside it.

#### An input that cannot be read has its own error code

- `kNFKError_InferenceUnreadableInput` (9) reports an input that is present and cannot be read: a file that is
  missing or cannot be opened, data in no format the backend decodes, or a clip with no samples. A file that
  cannot be opened carries its URL under `NSURLErrorKey` and the read's error under `NSUnderlyingErrorKey`.
- `NFKInferenceServer` answers it with 400 and the code `unreadable_input`, and a client reads the code back.
- `NFKInputAudio` states its forms: an `NFKAudioAsset`, `NSData` holding an encoded audio file, and, for the
  InferKitMLX backends and a live stream's unit, an `AVAudioPCMBuffer`.

#### An audio asset holds samples in memory

- `+[NFKAudioAsset audioAssetWithPCMData:sampleRate:channelCount:]` builds a clip from 32-bit float samples
  that have no file. `PCMData` holds them, `fileURL` is nil, and `durationSeconds` is the frame count over
  the rate.
- `-[NFKAudioAsset fileDataWithError:]` gives any clip as the bytes of an audio file: a file clip's file as
  stored, and a clip held in memory as a WAV of its float samples.
- Every backend that reads an audio asset takes the new form. The hosted chat, transcription, and speech
  backends upload it as a WAV file. `NFKSpeechRecognitionBackend` and `NFKSoundClassificationBackend` read it
  through a temporary file they remove. The InferKitMLX backends read the samples directly, and the
  InferKitAppleSwift speech backends read it as they read `NSData`.
- A clip held in memory crosses to a server, a plugin, and a served model's tool as its samples
  (`audioSamples` on the wire), and arrives as the same asset.
- A clip whose samples its rate and channel count do not describe fails the run with
  `kNFKError_InferenceUnreadableInput`.

#### Point clouds

- `NFKPointCloud` holds points, each with a position and an optional normal and sRGB color, in
  `NFKMesh`'s frame. It writes a binary PLY with float colors and reads the vertices of any PLY that
  `NFKMesh` reads. It copies, compares, and archives with secure coding.
- A backend reads one under `NFKInputPointCloud` and returns one under `NFKOutputPointCloud` (value type
  `NFKModelValueTypePointCloud`; `NFKInferenceResult.pointCloud`). It crosses the plugin and server wire
  as a `pointCloud` object carrying its PLY, and `NFKValueCoding` reads one from a PLY file.

#### Claude Opus 5.6 and Claude Sonnet 5.6

- `NFKAnthropicBackend` asks Claude Opus 5.6 and Claude Sonnet 5.6 for a JSON schema through
  `output_config.format`, because both refuse a forced `tool_choice` with HTTP 400, as the 5.5 models do.
- A Claude model name the backend does not know takes `output_config.format` too, so a schema request to a
  later release that refuses a forced tool is answered. The models that take a forced tool keep it.
- A schema request under a name that hides the model, such as a deployment's own name, recovers when the
  model refuses the forced tool. The backend sends the request once more with `output_config.format` and
  opens later requests to that name with it.
- `prefixMismatchBehavior` reaches both models, which run the prefix check on every account, and every
  Claude name the backend does not know.
- `claude-sonnet-4`, `claude-opus-4`, and dotted names such as `claude-opus-4.6` are read as the earlier
  models they are, and keep the forced tool.
- A reply that stops with `schema_enforcement_failed` does not match its schema. The run, the streamed
  job, or the batch item fails with `kNFKError_InferenceBackendFailure` and returns no part of the
  reply. The request is valid, so sending it again can succeed.
- The OpenCode Zen preset routes `claude-opus-5-6` and `claude-sonnet-5-6` to the Messages API.

#### Remote requests fit a model name the backend does not know

- `NFKRemoteBackend` and `NFKRemoteResponsesBackend` recognize OpenAI's reasoning models by generation, so
  a release after GPT-6 gets the accepted request shape with no update here.
- Under a name that hides the model, such as an Azure deployment, a service that refuses `max_tokens`,
  `stop`, or a sampling field is sent the request again in the accepted shape. The backend reads the
  refusal from OpenAI's `error.code` and `error.param`, and opens later requests to that endpoint and
  model name the same way. A batch item is not sent again.
- GPT-5.1, GPT-5.2, and GPT-5.4 keep `temperature` and `top_p` when the request names no effort. The
  backends dropped them, although these models do not reason by default.
- Every chat model on OpenAI's own endpoint reads the limit as `max_completion_tokens`, `chat-latest`
  included.
- Stop sequences are applied to the reply for GPT-6 and later, and for every Grok model but Grok 2, Grok 3,
  and the non-reasoning variants. `grok-code-fast-1` and later Grok releases were sent `stop` before.
- `NFKBlackForestLabsBackend` sends images as `image_prompt` to FLUX 1.1 and `flux-dev`, as `image` to
  `flux-pro-1.0-expand`, and as `keyframes` to `flux-3-video`. A model released later takes `images`.
- OpenAI's `gpt-transcribe`, `gpt-live-transcribe`, and later models take the spoken language under
  `languages`, on `NFKRemoteTranscriptionBackend` and on a realtime transcription session.
- A `response_format` of `diarized_json` marks a deployment of the diarizing model, whose name need not
  contain `diarize`.

#### OpenCode's routes for GPT-6.3, Muse Ember 1.1, Jev 1.16, and the decision models on Go

- `NFKRemoteProvider.openCodeZen` routes `gpt-6.3-astra`, `muse-ember-1.1`, and `muse-ember-1.1-free`
  to Responses, `jev-1.14`, `jev-1.16`, and `gemini-decision-2` to System One, and `gemini-helium` to
  generateContent, from OpenCode's lists of 2026-12-23. These names went to chat completions before.
- `NFKRemoteProvider.openCodeGo` routes `muse-ember-1.1`, `subq-savant-1.4`, and `subq-savant-1.5` to
  Responses, and `jev-1.14`, `jev-1.16`, `gemini-decision-1`, `gemini-decision-2`, and
  `gpt-6-luna-decision` to System One, so `NFKTypeSafeBackend` now answers for the Go preset.
- Names OpenCode no longer lists lose their route and fall back to chat completions:
  `claude-sonnet-4-5` and `gpt-5-nano` on Zen, and `muse-spark-1.2-contributor` and
  `muse-spark-1.3-contributor` on Go.

#### The server refuses a sampling number no backend can run at

- `NFKInferenceServer` answers 400 to a step count, a frame count, a width, or a height below 1, and to a
  frame rate that is not above 0, before the request reaches the backend.

#### Responses: local video reads, steering, and several clips

- `NFKRemoteResponsesBackend.readsVideoLocally` keeps the clip under `NFKInputVideo` on this machine. The
  model asks for the parts it wants (`gpt-6.3-astra`'s `video_read` tool in client execution), and the
  backend answers with JPEG frames and WAV audio, up to `maximumVideoReadTurns` rounds.
- `submitSteerableJobForRequest:` runs a request over the Responses WebSocket and returns an
  `NFKSteerableInferenceJob`, whose `steerWithRequest:completionHandler:` sends the model more input while
  it works.
- Each clip under `NFKInputAudios` goes to a remote model as an audio part of its own, after
  `NFKInputAudio`: chat completions, Responses, the Gemini backends, and embeddings.
- `NFKInferenceServer`'s Responses route takes `input_audio` parts with a data URL, raw PCM with its
  sample rate included, and hands them to the hosted backend as the chat route does.

#### A generation job has a default deadline

- `NFKAsyncGenerationBackend.pollTimeout` bounds the wait on a submitted job, 1800 seconds by default.
  `NFKRemoteVideoBackend` and `NFKBlackForestLabsBackend` inherit it. A job whose status reports neither
  success nor failure by then is read once more and fails with `kNFKError_InferenceBackendFailure`, naming
  its job identifier. A status with no state and a status the backend does not know polled without end.
- Zero or a negative `pollTimeout` waits without limit. The wait between two reads stops at the deadline.

#### Malformed input fails the request and the process keeps running

An audit of every backend's inputs and outputs found requests, replies, and files that ended the
process or returned a wrong result without an error. Each case below now fails its own request.

Server and native route:

- The chat route answers 400 for an `input_audio`, `input_video`, or `video_url` part whose data decodes
  to no bytes. The hosted backend received an empty file before.
- A chunk size or a WebSocket frame length near `UINT64_MAX` wrapped the bounds check and read past the
  buffer. The chunk answers 413 and the frame closes the socket with 1009.
- A live-stream message whose `type` is not a string, or whose buffer offset and length overflow, is
  answered with an error and the stream goes on. PCM entries are held to 1–64 channels and a positive
  sample rate. `NFKRemoteInferKitBackend` applies the same checks to a server's replies.
- An exception in a WebSocket message handler closes that socket with 1011.
- A negative token limit answers 400 on every route. An image past 8192 × 8192 pixels is refused on
  every route, an Anthropic `tool_result` image included.
- A streamed chat reply carries its images and annotations in the final delta.

Value types and file readers:

- `NFKMesh` PLY: a list count is bounded by the bytes that remain, a negative or non-finite face index
  is a corrupt file, and an element count past the body is refused. GLB: accessor and buffer-view
  arithmetic is checked for wrap, and an attribute whose count differs from `POSITION` is refused.
- `-[NFKMesh writeToURL:error:]` returns NO with `kNFKError_InferenceUnsupported` for a mesh that holds
  a non-finite position. `GLBData` returns empty data for one, and the wire encoder fails the value.
- `NFKGaussianSplats` refuses a negative count and an accessor past its buffer.
- `NFKMIDISequence` writes a delta time of any size as a valid variable-length quantity, a non-finite
  time as zero, and a note that starts and ends on one tick as a zero-length note.

Wire coding, plugins, and MCP:

- A wire boolean or number of another JSON class reads as absent. A multi-array shape whose product
  overflows is refused. A non-finite number, a date's included, encodes as a tagged value.
- The server holds an image a request carries to its pixel limit on the native route, the live route,
  and a served model tool's arguments (`NFKInferenceWireCoding.holdsImagesToPixelLimit`). A reply the
  caller asked for decodes at any size, as before.
- A GLB index outside its own primitive is refused. It reached another primitive's vertices before.
- A `Content-Length` near `UINT64_MAX` under an unlimited body size leaves the request incomplete.
  A live stream's start parameters pass the checks a unit's parameters pass.
- `NFKMCPClient` leaves an image past the pixel limit out of a tool result.
- `NFKMCPClient` ends a listing whose cursor repeats and stops at 1000 pages. Arguments JSON cannot
  carry fail with `kNFKError_InferenceMissingInput`. `isError` reads as a boolean only.
- An exception in a plugin tool or in a C plugin's callback fails that call.
- A plugin service moves the files inside a tool result and a tool invocation.

Hosted chat backends:

- An `NFKInputImages` or `NFKInputDocuments` that is not an array fails the call with
  `kNFKError_InferenceMissingInput` in every backend that attaches media. It was ignored before.
- A parameter or an input JSON cannot carry (a NaN temperature, a date in `metadata`) fails the call
  with `kNFKError_InferenceMissingInput` before anything is sent. It raised before. The realtime
  session reports an event it cannot encode to `errorHandler`, on the queue its other handlers use.
- `-[NFKRealtimeSession connect]` reports a connection that fails before its socket opens
  (a configuration JSON cannot carry, an `auth_tokens/…` key with no `interactionIdentifier`) to
  `errorHandler` and `closeHandler` asynchronously, on the queue the other handlers use. The handlers
  ran on the caller's thread, inside `connect`, before. A caller that read the failure when `connect`
  returned waits for `closeHandler`.
- A steerable Responses run fails when the service reports an error on the response it announces or on
  the one it finishes, and stops answering a local clip's reads at a reply that reports an error.
  Steering input JSON cannot carry fails its own `steerWithRequest:completionHandler:` call, and the
  run goes on. An `NFKParameterRenewsReasoningDeadline` that is not a number renews nothing.
- A 200 reply whose body reports an `error` (an object with an entry or a non-empty string) fails with
  the provider's message in the chat, Responses, completion, Gemini, Interactions, Mistral, and
  Anthropic backends. A streamed error event fails the job whatever its event type.
- A background Responses run ends at a reply that reports an error, at a reply without an `id` or a
  `status`, and at `canceled` and `expired`. Each polled without end before.
- A reply flag that is `null` (`thought`, `turnComplete`, `is_final`) reads as false in the Gemini
  backend and the realtime session. Each raised on `NSNull` before.
- Anthropic: a streamed thinking block keeps its signature, so the turn replays. A streamed
  `mcp_tool_use` keeps its input, from its deltas or from the block that opened it. A content block
  or a message role of another JSON class is skipped.
- Every system turn reaches the provider's instruction field, joined in order, a turn written as text
  parts included. The last one won before in the Responses, Gemini, Interactions, Mistral, and
  Anthropic backends.
- The Interactions backend sends the text parts of a message and refuses a part it cannot send.
- An image with no user turn to carry it, and a mask that cannot be placed, are refused.
- A tool handler that raises fails the job once.
- `NFKAnthropicBackend` declares the citations and frame count it reads and no audio.
  `NFKGeminiInteractionsBackend` declares its environment identifier output.

Hosted media and store backends:

- A reply field that is `null` reads as absent across the embedding, moderation, file-store, batch,
  retrieval-store, usage, speech, and video backends. Each raised on `NSNull` before.
- An `error` event in a streamed speech, image, or transcription reply fails the job.
- A listing whose cursor repeats ends with what was read.
- `NFKAsyncGenerationBackend` reads an input it cannot encode before it submits, and ends its polling
  at `cancelled`, `expired`, and `timed_out`, and at a reply that carries an error and no status.
- A finished clip or sample that does not download fails with the host and the HTTP status.
- An OCR, classification, or transcription reply without its payload is a failure. An ElevenLabs
  webhook acknowledgement stays a success with its body as structured output.
- The reranker fails when the reply leaves a document unscored.
- A streamed image edit writes booleans as `true` and `false`. So do the transcription form and the
  video form with a reference image, for a parameter the backend passes through; each wrote `1` or `0`.
- An image edit refuses a parameter a form cannot carry (a NaN) with `kNFKError_InferenceMissingInput`,
  as the JSON routes do. It sent the text `nan` before.
- A batch row whose Anthropic message is an error object fails that row with the error's type and
  message. It read as an empty reply before.
- `-[NFKMistralConversationsBackend historyOfConversationWithIdentifier:error:]` fails on a reply that
  reports an error. It returned an empty history before.
- `NFKSpeechRecognitionBackend` writes the audio it is given as bytes under the temporary directory's
  `InferKit` folder, where the other backends write. It wrote into the temporary directory itself.
- `NFKBlackForestLabsBackend` sends every parameter it declares.

Runtime:

- `NFKSubprocess` reads one pipe's worth per event, so a child that never stops writing leaves the
  queue free to stop and reap it.
- `NFKInferenceJob` reads and replaces `progressHandler` and `cancellationHandler` under its lock, and
  releases a replaced handler outside it.
- `NFKSpeechRecognitionBackend` answers NO to an authorization request in a process with no
  `NSSpeechRecognitionUsageDescription`, where the framework ends the process. Its recognizer calls
  back on a private queue, and its temporary audio file is removed on every exit path.
- `NFKCoreMLBackend` leaves an absent optional input to the model, returns a sequence output's
  values, and keeps an image output's pixel format. A format it has no texture format for stays a
  pixel buffer.
- `NFKCoreMLLanguageBackend` fails a run whose logits have an unreadable shape or type, and checks
  for cancellation between prompt chunks. Whether a reply is JSON belongs to its own run, so a JSON
  request overlapping a plain one on one backend no longer changes how the plain reply is read.
- `NFKInferKitC.m` and the public-interface table import `NFKLiveStream.h` in every include layout,
  which a CocoaPods build needs.
- The `NFKVisionCropAndScale` header describes scale-to-fit and scale-to-fill the right way round.

#### Speaking ends when the synthesizer says so

- `NFKSpeechSynthesisBackend` takes both of the signals `AVSpeechSynthesizer` uses to report the end
  of a write. macOS 26 sends a final zero-length buffer. macOS 27 sends no such buffer and calls the
  delegate. Reading only the buffer, the backend wrote correct audio on macOS 27 and then held its
  caller for the whole 120-second deadline.
- A write that reaches its deadline now fails with `kNFKError_InferenceBackendFailure`. Without a
  completion signal the audio cannot be called whole, and a request that silently returns a short
  file is worse than one that says it did not finish.
- A cancelled utterance fails rather than succeeding. `didCancelSpeechUtterance:` ends the wait like
  the finish signal, and the two are now told apart: a cancelled write leaves the file short by an
  unstated amount.
- The write drains the run loop briefly after the completion signal, so a buffer arriving after it is
  written rather than dropped. No such buffer has been seen on macOS 27.3.
- The backend counts the frames the synthesizer delivered against the frames it wrote, and fails when
  they differ. Both counts come from the write callback, so this catches a buffer the file refused.

#### The documented voices of OpenAI, Groq, and Model Studio

- `documentedVoices` on `NFKRemoteSpeechBackend` holds the voices the service's documentation lists for
  the model: OpenAI's `gpt-4o-mini-tts`, `tts-1`, and `tts-1-hd`, Groq's English and Saudi Arabic Orpheus,
  and Model Studio's Qwen-Audio 3.0 and 3.1. These services serve no voice list.
- `availableVoicesWithError:` returns that set for them without a request. Before, it answered
  `kNFKError_InferenceUnsupported`, which a model outside the documented sets still gets.
- Model Studio serves 69 of the 153 `qwen-audio-3.1-tts-flash` voices in the Beijing region alone, and an
  endpoint in another region leaves them out.

#### Apple's last two frame processors

- `NFKVideoToolboxBackend` gained `NFKVideoToolboxTaskMotionBlur` (macOS 15.4 / iOS 26) and
  `NFKVideoToolboxTaskTemporalNoiseFilter` (macOS 26 / iOS 26), which completes VideoToolbox's
  processor set. Both read frames in presentation order under `NFKInputImages`: blur smears the second
  of two or the middle of three along the motion around it, and the filter denoises the last frame
  from the frames before it, as many as the processor accepts.
- `motionBlurStrength` (1 to 100, 50 by default) and `noiseFilterStrength` (0 to 1, 0.5 by default) set
  the defaults, and `NFKVideoToolboxParameterMotionBlurStrength` and
  `NFKVideoToolboxParameterNoiseFilterStrength` override them per request. Both clamp to the
  processor's range. The catalog carries them as `videotoolbox-motion-blur` and
  `videotoolbox-temporal-noise-filter`.
- Nothing in the toolkit synthesizes motion blur, and NAFNet is the alternative for denoising a still.

#### The hosted media and text backends declare what they read

- `NFKRemoteSpeechBackend`, `NFKRemoteTranscriptionBackend`, `NFKRemoteImageBackend`,
  `NFKRemoteVideoBackend`, `NFKRemoteOCRBackend`, `NFKRemoteEmbeddingBackend`,
  `NFKRemoteModerationBackend`, `NFKRemoteClassifierBackend`, and `NFKRemoteCompletionBackend` declare
  `supportedInputKeys` and `supportedParameterKeys`. A descriptor derived from one lists the inputs and
  options its request reads. Before, it listed outputs alone.
- The sets follow `apiStyle`. An image backend without an edits endpoint offers no source image, and
  ElevenLabs' sound effect and music models offer a duration where its speech models offer a language.
- The embedding backend samples a video's frames by `NFKParameterVideoFrameCount` and no longer sends the
  key to the service as a field of its own.

#### Full-duplex realtime sessions: GPT-Live and Gemini Live Duplex

- `NFKRealtimeAPIStyleOpenAILive` speaks OpenAI's GPT-Live WebSocket (`wss …/v1/live/sessions`,
  `gpt-live-1.2`): `session.start` on connect, what is sent before the service's `session.started`
  held until it arrives, audio in and out at one shared rate, input and output transcripts, and
  function tools through a Responses delegation whose calls reach `toolCallHandler`.
  `setInputMuted:` and `appendContext:kind:delegationIdentifier:` (`NFKRealtimeContextKind`) mute the
  input and add instructions, thinking, or commentary while the session runs.
- `+[NFKRealtimeSession webRTCSessionForProvider:apiStyle:apiKey:modelName:runtime:error:]` runs GPT-Live
  over WebRTC, the one transport that carries its video. The session uses a libwebrtc build the app
  embeds, found at run time by `NFKWebRTCRuntime`: InferKit neither links nor ships one. Without a usable
  build the result is nil and the error (`kNFKError_InferenceUnsupported`) names what is missing.
  `appendVideoPixelBuffer:` and `appendVideoFrame:mimeType:` send frames, and the caller's PCM travels on
  audio tracks through the session's existing calls and handlers.
- `NFKRealtimeAPIStyleGeminiLiveInteractions` speaks Gemini's Live Interactions socket
  (`wss …/v1beta/interactions/live`, `gemini-live-duplex-1`). `connect` creates the interaction over
  REST and attaches the socket with `interaction.connect`, holding what is sent meanwhile;
  `interactionIdentifier` names the interaction and reattaches to it after
  `interaction.requires_reconnection`. Audio, camera frames, transcripts by speaker, function calls,
  and results go through the session's usual calls and handlers.

#### Black Forest Labs' FLUX API

- `NFKRemoteProvider.blackForestLabs` (`bfl`, `https://api.bfl.ai/v1`, the new
  `NFKRemoteAPIStyleBlackForestLabs`) reaches FLUX image and video generation and editing and the FLUX
  tools. The key travels as `x-key`; a regional base is the preset re-pointed with `providerWithBaseURL:`.
- `NFKBlackForestLabsBackend`, an `NFKAsyncGenerationBackend`, posts to `{base}/{model}`, polls the
  `polling_url` the submit returns, and fetches `result.sample` without the key. The model name is the
  endpoint's path (`flux-3.1-image`, `flux-2-pro`, `flux-3.1-video`, `flux-tools/erase-v1`).
  `NFKInputImage`, `NFKInputImages`, `NFKInputMask`, and `NFKInputVideo` go under each family's field
  names. An image comes back under `NFKOutputImage` and a video model's clip as an `NFKVideoAsset` under
  `NFKOutputVideo`. A moderated job fails with the service's reasons.
- `backendForProvider:apiKey:modelName:` builds it for the preset, and the model catalog answers the
  published endpoints, since the service lists none.

#### ElevenLabs

- `NFKRemoteProvider.elevenLabs` (`elevenlabs`, `https://api.elevenlabs.io/v1`, the new
  `NFKRemoteAPIStyleElevenLabs`) sends the key as `xi-api-key`.
- `NFKRemoteSpeechAPIStyleElevenLabs` speaks in a voice through `/text-to-speech/{voice_id}`, and the
  request picks the other routes: an `inputs` list is text to dialogue, an `eleven_text_to_sound` model
  is a sound effect, a `music_` model is music, and audio under `NFKInputAudio` goes to the voice changer
  with a voice or to audio isolation without one. `responseFormat` maps to ElevenLabs' `output_format`
  names, and `availableVoicesWithError:` reads every page of `/v2/voices`.
- `NFKRemoteTranscriptionAPIStyleElevenLabs` transcribes through Scribe (`/speech-to-text`) with
  diarization, word timing, and key terms. The words come back without the reply's spacing entries.
- The model catalog reads ElevenLabs' bare model array under each entry's `model_id`.

#### Nano Banana 3 in the Gemini backends

- `NFKGeminiInteractionsBackend` and `NFKGeminiGenerateContentBackend` take a mask under `NFKInputMask`.
  It follows the first image, and the two carry the annotations that name them the base and the mask of
  a hard-masked edit.
- A `background` parameter (`transparent`, `opaque`, `auto`) rides on the Interactions image
  `response_format`. `image_config` and generateContent's `imageConfig` pass by name, which carries the
  `upscale` and `svg_layering` tasks.
- An SVG answer (`image/svg+xml`) comes back as its source under `NFKOutputText`, beside the PNG preview
  under `NFKOutputImage`.
- `NFKImageCoding` clears a new pixel buffer before it draws, so a transparent image decodes transparent.

#### Lyria RealTime is shut down

- Google shuts `lyria-realtime-exp` down on 2026-12-15 and names no successor. `NFKRealtimeSession`'s
  `NFKRealtimeAPIStyleGeminiLiveMusic` no longer defaults to it, so a live music session names its model.

#### Encoded images decode upright, and a profile's colors are read as the caller chooses

- Image bytes decode upright on every route that decodes them (`NFKImageCoding`, file inputs, server
  image parts, provider replies, and the wire coding): a file's orientation tag is applied to the
  pixels, as the reference pipelines' `exif_transpose` does. A portrait photograph from a phone read
  sideways. `+[NFKImageCoding CGImageWithImageData:]` is the decode, public. A `CGImage`, pixel buffer,
  or texture handed in carries no orientation and is read as it is.
- `NFKImageCoding.colorReading` chooses how bytes with a color profile decode:
  `NFKImageColorReadingMatched` (the default) matches them into sRGB, and `NFKImageColorReadingStored`
  reads their stored samples, which is what PIL hands the reference models. An sRGB or untagged file
  reads the same either way.
- A Display P3 file reads the same colors through a file input as through every other route. The file
  reader copied its stored samples while the others matched them into sRGB.
- A camera's 8-bit 4:2:0 pixel buffer (`420v`, `420f`) is converted by its own color attachments
  wherever an image is taken. It was refused with a message saying it was not a pixel buffer; the
  message for a format still refused now names the accepted ones.

#### A URL source downloads each file that names its own URL

- A later file of an `NFKModelSourceKindURL` source that sets its own `URL` downloads from that URL into
  its own cache folder. `NFKHFHub` plans, checks, and removes every such file with the first, a status
  reads complete only when each is present, and a build still reads the first file.

#### Class indexes, Vision geometry, and the Apple engines' outputs

- `classIndex` is the model's class id on every core engine: the label's index in a Core ML model's
  class labels through `NFKVisionCoreMLBackend` (-1 for a model that publishes none), 0 from the
  one-class detectors (faces, rectangles, text, tracking), and -1 from the engines that name classes by
  label alone (Vision's classifier and animal detector, SoundAnalysis). They reported each result's
  position in its list, so the same class carried different indexes from frame to frame.
- `NFKVisionRegistrationBackend` states its translation and homography in pixels from the top-left,
  carrying the second frame onto the first. It passed Vision's bottom-left values through, so a
  vertical shift came back with its sign reversed.
- A trajectory from `NFKVisionTrackingBackend` states its equation in the normalized top-left space its
  points are in. The coefficients were Vision's bottom-left ones.
- `NFKVideoToolboxBackend` transfers a frame whose height differs from its buffer's. It reused a buffer
  of the same width and another height.
- `NFKSpeechSynthesisBackend`'s asset states the file's sample rate, channel count, and duration, which
  were 0. `rate` is AVFoundation's scale and starts at 0.5, the system's default; 0 is the slowest rate.
  0 read as the default, so the slowest rate could not be asked for.

#### Tokenizer decoding and the tensor bridge

- Byte-level BPE and unigram `decode:` return the text before a character that the ids end inside, so a
  partial decoded at every step of a stream only grows. Byte-level BPE returned an empty string for the
  whole text, and unigram dropped the whole run of byte tokens, the complete characters in it included.
  Bytes that form no character decode to U+FFFD, as Python's `decode("utf-8", "replace")` does.
- `NFKInterleavedFromMultiArray` returns NO, writing nothing, for an array whose shape is not the
  spec's, and reads a padded or stepped array by its strides. It checked the data type alone, so a
  smaller array was read out of bounds and a view read sheared.

#### The server's HTTPS listener requires TLS 1.3

- `NFKInferenceServer.minimumTLSVersion` is the lowest TLS version the HTTPS listener accepts. It
  defaults to TLS 1.3, where the listener accepted TLS 1.2 before. Set `tls_protocol_version_TLSv12`
  to serve a client that cannot speak TLS 1.3.
- On macOS 26 the listener negotiates the hybrid post-quantum `X25519MLKEM768` key exchange with a
  client that offers it first, which URLSession clients do from macOS 26, iOS 26, and tvOS 26. A
  TLS 1.3 client that offers only classical groups is served with one.

#### Gemini 4 Live in the realtime session

- `NFKRealtimeSession` sends a Gemini Live voice identifier (`voice_…`, `voicekey_…`) in
  `voiceConfig.voice` and a preset voice by name, and passes a tool's `behavior`
  (`NON_BLOCKING`, `BLOCKING`) through.
- `appendVideoFrame:mimeType:` sends a camera or screen frame to a Gemini Live session.
- `updateInstructions:tools:` changes the instructions, the tools, or both in an open session: a
  `contextUpdate` on Gemini Live and a `session.update` on the OpenAI and xAI conversation styles.

#### Mesh simplification

- `-[NFKMesh meshBySimplifyingToFaceCount:options:error:]` (Swift `simplified(toFaceCount:options:)`)
  reduces a mesh to a face count by quadric-error edge collapse (Garland and Heckbert, 1997), on the CPU
  in the core. `NFKMeshSimplifierOptions` holds the weld distance (a fraction of the bounding box's
  diagonal, 0.0001 by default), boundary preservation and weight, the face-flip check, optimal placement,
  the shape threshold (0.3), and planar simplification, with the defaults MeshLab's decimation documents.
  Normals, colors, and texture coordinates interpolate along each collapsed edge; the material carries over.
- `-[NFKMesh meshByMergingVerticesWithinDistance:]` (Swift `mergingVertices(within:)`) welds vertices within
  a distance and drops the faces that lose a corner.

#### OpenCode's routes for GPT-6.2, Claude Fable 5.2, Gemini 4, and the decision models

- `NFKRemoteProvider.openCodeZen` routes `gpt-6.2-astra`, `gpt-6.2-sol`, `muse-ember-1.0`, and
  `muse-wonder-1.0` to Responses, `claude-fable-5-2` to Messages, `gpt-6-luna-decision` and
  `gemini-decision-1` to System One, and the four Gemini 4 models to generateContent, from
  OpenCode's table of 2026-11-20. Names OpenCode no longer serves fall back to chat completions.
- `NFKRemoteProvider.openCodeGo` routes `qwen4-max` to Messages and `gemini-4-argon` to
  generateContent, so `NFKGeminiGenerateContentBackend` now answers for the Go preset.
- OpenCode Go refuses a request without an `x-opencode-session` header, and now gets one. The
  OpenCode presets name it in the new `NFKRemoteProvider.sessionHeaderName`, and the provider
  factories copy it to the new `sessionHeaderName` on `NFKRemoteBackend`, `NFKRemoteResponsesBackend`,
  `NFKAnthropicBackend`, `NFKGeminiGenerateContentBackend`, and `NFKTypeSafeBackend`. Each request
  carries `ses_` and a digest of its `NFKParameterConversationKey`, or of its messages through the
  first user message, or an identifier the backend keeps.

#### Typed decisions from Gemini's Decisions API

- `NFKGeminiDecisionsBackend` calls Gemini's Decisions API (`POST /v1beta/decisions`, beside the
  `gemini` preset's OpenAI layer). It reads the request `NFKTypeSafeBackend` and
  `NFKOpenAIDecisionsBackend` read and returns the same `NFKDecisionAnswer`s. Images, audio, a video,
  PDFs, and Files API references ride beside the state as content blocks, and a `resolution` request
  parameter rides on each image and video block. `backendForProvider:apiKey:modelName:` builds it for
  the `gemini` preset; the model is required, and `gemini-decision-1` is the one the service accepts.
- A reply that names a block reason comes back with every question refused.

#### Meta's Model API and Muse Voice Transcribe

- `NFKRemoteProvider.meta` (`meta`, `https://api.meta.ai/v1`) reaches Meta's Muse models (Muse Wonder,
  Muse Spark, Muse Ember) through chat completions. `NFKRemoteResponsesBackend` reaches its Responses
  API and `NFKRemoteFileStore` its Files API.
- `NFKRemoteBackend` applies a request's stop sequences to the reply for a `muse-` model, because the
  chat route answers HTTP 400 to a `stop` field.
- `NFKRemoteTranscriptionAPIStyleMeta` speaks Meta's speech-to-text route (`POST /asr/transcribe`),
  which serves `muse-voice-transcribe-1.0`: a JSON request part beside the audio part, and a reply of
  turns that come back under `NFKOutputSegments`, each with its speaker when the request diarizes.
- `NFKRealtimeAPIStyleMetaTranscription` transcribes a live stream on Meta's realtime speech-to-text
  socket (`wss …/v1/asr/realtime`): the key travels in the handshake frame, audio goes as binary PCM
  frames held until the service acknowledges, and `finishInput` sends `endStream`. Turn detection and
  speaker labels are asked for in `extraConfiguration` (`mode`, `partialMode`, `keywords`).
- `NFKAnthropicBackend` reaches Meta's Anthropic-format Messages route (`POST /v1/messages`).
  `+[NFKAnthropicBackend backendForProvider:apiKey:modelName:]` builds a backend for the `meta`,
  `anthropic`, `opencode`, `opencode-go`, and `inferkit` presets, and `authorizesWithBearerToken`
  sends the key as a Bearer token, which the factories set for `meta`.
- For a `muse-` model `NFKAnthropicBackend` keeps `stop_sequences` and `top_k` off the wire and
  applies the stop sequences to the reply, sends `temperature` and `top_p`, asks for a JSON schema
  through `output_config.format`, and reads the thinking token count into `NFKUsageReasoningTokens`.
  `tokenCountForRequest:error:` reaches `POST /v1/messages/count_tokens` on the same key. A video
  goes whole as the route's `video` block, soundtrack included, unless the request asks for sampled
  frames.
- `NFKRemoteTranscriptionBackend` streams Meta's speech-to-text route when `streams` is set: the
  transcript grows on the job's `partialResult`, each turn comes back under `NFKOutputSegments` with
  its speaker when the request diarizes, and an `error` event fails the job with the service's message.
  The `partialMode` parameter `DELTA` appends each partial.
- `NFKRemoteTokenCounter` counts for the `meta` preset through `POST /v1/responses/input_tokens`
  (`NFKRemoteTokenCounterAPIStyleResponses`), sending the body `NFKRemoteResponsesBackend` sends for a run.
- `NFKRemoteImageAPIStyleMeta`: `NFKRemoteImageBackend` serves the `meta` preset (`muse-image-1.0`)
  with JSON generations and JSON edits, sending only the fields Meta names, and streams its completed
  events.

#### Animated GIF and SVG replies from the remote image backend

- `NFKRemoteImageBackend` returns an animated GIF whole: the first frame stays under `NFKOutputImage`,
  and the file is written to the new `outputDirectoryURL` and returned as an `NFKVideoAsset` under
  `NFKOutputVideo` (`NFKOutputVideos` for several) with its duration, frame rate, and frame size.
- `NFKRemoteImageBackend` returns an SVG reply as its XML source under `NFKOutputText`. The request
  previously failed with "the response's image could not be decoded".
- The image backend's stream reader takes an event's name from the SSE `event:` line when the data
  carries no `type`.

#### A realtime service's normal close is no error

- `NFKRealtimeWebSocket` reports a service's close with code 1000 as a clean close, for every realtime
  style. Any other close code reports an error naming the code and the service's reason.

#### Claude Fable 5.2, Claude Mythos 5.2, and Gemini 4

- `NFKAnthropicBackend` asks Claude Fable 5.2 and Claude Mythos 5.2 for a JSON schema through
  `output_config.format`, because both refuse a forced `tool_choice` with HTTP 400, as the 5.1 models do.
- `NFKGeminiInteractionsBackend` and `NFKGeminiGenerateContentBackend` pass the `xhigh` thinking level
  to Gemini 4 Hydrogen and Gemini 4 Neon as written.
- `NFKAnthropicBackend` recovers from the prefix check that Claude Fable 5.2 and Claude Mythos 5.2
  run on every request. A request refused with HTTP 400 because its system prompt, tools, or an
  earlier message changed after a thinking block was produced is sent once more without the
  refused block and the thinking blocks after it. `recoversFromPrefixMismatch` turns this off.
- `prefixMismatchBehavior` sends `thinking.block_binding.prefix_mismatch_behavior` (`error` or
  `drop_block`) under the `thinking-binding-controls-2026-08-01` beta.
  `NFKAnthropicBackendInputTransformationsKey` lists the thinking blocks the backend removed and
  the ones the API dropped.

#### Gemini voice remixing and voice editing

- `NFKGeminiVoiceLibrary` remixes a voice: `remixVoiceWithIdentifier:instructions:displayName:attributes:error:`
  stores a new voice changed from a prebuilt, catalog, or stored designed voice by a description of
  the changes, and returns its id and a WAV preview.
- `NFKGeminiInteractionsBackend` sends a `source_text` request parameter beside audio as
  `transcription_config.mode {type: smart, source_text}`, Gemini 3.5 Transcribe's voice editing: the
  spoken instructions edit that text and the edited text is the reply.

#### The server's chat route counts each turn's media

- Flattening a chat message's content parts, the server records how many images and audio clips the message
  carried under its `NFKMessageMetadataKey` (`imageCount`, `audioCount`), so a local multimodal backend places each
  in the turn that sent it, and passes every audio clip after the first under `NFKInputAudios`.

#### Gaussian splats are a core value type

- `NFKGaussianSplats` holds 3D Gaussians (positions, scales, rotations, opacities, and degree-0 spherical-
  harmonic colors) in `NFKMesh`'s frame, writes and reads the binary PLY that splatting tools read, and
  archives. A backend returns it under `NFKOutputGaussianSplats` (value type `NFKModelValueTypeGaussianSplats`;
  `NFKInferenceResult.gaussianSplats`), and it crosses the plugin and server wire. `NFKModelTaskTextTo3D`
  names prompt-to-object generation.

#### A scene's objects as meshes

- `NFKOutputMeshes` holds a generated scene's objects, one `NFKMesh` per object in the scene's frame (value
  type `NFKModelValueTypeMeshes`; `NFKInferenceResult.meshes`). The server's file form writes each object's
  mesh to its own file, and a single mesh file reads as a scene of one object.

### InferKitAppleSwift (companion)

#### Apple's prompted segmenter

- `NFKVisionIterativeSegmentationBackend` wraps Vision's `GenerateIterativeSegmentationRequest`
  (macOS 27 / iOS 27): a seed point or seed box starts a mask, and
  `NFKVisionIterativeSegmentationParameterKey.includedPoints` and `.excludedPoints` refine it, the way
  SAM takes a prompt. The mask arrives under `NFKOutputMask` as a gray `CGImage`. Every point and box
  is normalized 0...1 from the top left, as the rest of the contract is, and is flipped for Vision.
- The segmenter runs a model the system downloads. `assetState` reports what the assets are doing
  within a bounded wait, and `prepare()` fetches them and reads the state again afterward: anything
  short of ready reports `kNFKError_InferenceNotReady`, because `downloadAssets()` returns without an
  error on a machine where it installs nothing. The quality levels are the core's
  `NFKVisionSegmentationQuality`.
- The catalog lists the engine as `vision-iterative-segmentation` on macOS 27, where its request
  exists. The type needs a build against the macOS 27 SDK; the package floor stays at macOS 26.

### InferKitMLX (companion)

#### Robust Video Matting learns from your own clips

- `NFKMLXRVM.fineTune` trains the video matting network on whole clips at its authors' objective: a matting step at a reduced
  size, a full-size step through the guided filter, and a segmentation step on frames with a hard mask.
- `NFKMLXRVMFootage` holds the material, and `NFKMLXRVM.trainingClip` reads a clip from it: a cut-out subject over a scene,
  played at a drawn speed and direction.
- `NFKMLXRVMNet` and `NFKMLXRVM.network(weightsURL:configuration:)` are public, so Swift threads the recurrent state itself.
- Objective-C trains through `fineTuneWithVariant:weightsURL:footage:options:outputURL:error:`.
- The MobileNetV3 encoder's running statistics follow a training batch at torchvision's momentum of 0.01. They followed at 0.1.
- A seeded clip moves its subject and its scene and changes their colors, grain, focus, and pace, as the authors' data sets do.

#### A resumed fine-tune ends where the uninterrupted one would

- A checkpoint with an optimizer-state file now also records what a recipe keeps from step to step, and a resumed run
  continues it:
  - The average of the weights, in YOLO, RT-DETR, RF-DETR, SGMSE, StoRM, SwinIR, HAT, and the Cosmos tokenizer. The average
    restarted from the starting weights before.
  - The seeded augmentations and time masks of AdaIN, the denoiser, NAFNet, Demucs, HT-Demucs, wav2vec 2.0, and W2V-BERT.
    A resumed run repeated the first steps' draws before.
  - The random state of a run without a seed, so its dropout masks and other unkeyed draws continue: HT-Demucs's dropout and
    RT-DETR's denoising noise among them. Resuming such a run sets MLX's global random state for the process.
  - Which heads a Robust Video Matting run has trained, and the copy a MODNet adaptation stays near.
  - A float16 run's loss scale.
- A run that averages its weights refuses a state file written without the average, and says so. Turn averaging off to
  continue from such a file.
- `timeMasking: true` masks frames in a W2V-BERT network built for a new vocabulary. The network's `mask_time_prob` was set
  to zero, so the option did nothing there. A network saved after training now records the release's value.

#### Chatterbox fine-tunes on your own recordings

- `NFKMLXChatterbox.fineTuneT3` trains the T3 of the English and multilingual releases on recordings and their
  texts: LoRA on the decoder's query and value projections at rank 8, alpha 16, and a constant 1e-4. Resemble AI
  publishes no training script, so those settings are this package's choices.
- The objective scores each next speech code. `T3.loss` in the reference scores each code against itself, over the
  wrong axis; the recipe corrects both. The dropout on the voice prompt's attention is the reference's.
- `NFKMLXChatterboxTTS.trainingExample(text:samples:sampleRate:conditionals:language:)` builds an example from a
  recording of up to 30 seconds and its text.
- `NFKMLXChatterbox.saveRelease(_:baseDirectoryURL:to:)` merges the adapters and writes a release directory that the
  existing factories load.
- Objective-C runs the whole sequence through `NFKMLXChatterboxFineTuning` and `NFKMLXChatterboxFineTuneOptions`.

#### Parakeet fine-tunes on your own recordings

- `NFKMLXParakeet.fineTune` trains Parakeet-TDT v2 and v3 on clips and their transcripts with NeMo's
  token-and-duration transducer loss and the releases' masks, dropout, optimizer, and schedule. By default the
  prediction network and the joint train and the encoder stays as released; `NFKMLXParakeetTrainable.everything`
  trains the encoder too.
- `NFKMLXParakeetExampleReader` builds an example from a clip of up to 40 seconds and its transcript.
- `network(releaseURL:)` opens the `.nemo` archive, the unpacked directory, or a directory a run saved.
- Objective-C runs the whole sequence through `NFKMLXParakeetFineTuning` and `NFKMLXParakeetFineTuneOptions`.
- Nemotron ASR's reference optimizer decays the prediction network's bias once. It decayed it twice.

#### RF-DETR fine-tunes on your own boxes and masks

- `NFKMLXRFDetr.fineTune` and `NFKMLXRFDetrSegmentation.fineTune` train every released size with the `rfdetr`
  package's objective: all thirteen query groups, each matched to the objects on its own, over the final layer,
  the earlier layers, and the first stage's proposals. The optimizer's groups, the gradient bound, and the
  weights' moving average are the package's. `NFKMLXRFDetrTrainable.allButTheBackbone` holds the DINOv2 backbone.
- `network(variant:classCount:weightsURL:)` builds a network for your classes. A release's class rows repeat
  where the counts differ, as the package resizes them.
- `NFKMLXRFDetrBatch` reads images, `NFKDetection`s, and mask images.
- `save(_:labels:toDirectory:)` writes `model.safetensors` and the class names. The RF-DETR factories read the
  class count from the file's head and the names from the `config.json` beside it.
- Objective-C runs the whole sequence through `NFKMLXRFDetrFineTuning` and `NFKMLXRFDetrFineTuneOptions`.
- Examples are cropped, mirrored, and scaled as the package's are: `NFKMLXRFDetrBatch` takes a seed, and
  `trainingResolutions` lists the sides each batch is scaled to. `variesImages` switches it off for Objective-C.

#### Gemma 2 generates text and fine-tunes on your own text

- `NFKMLXGemma2` runs a Gemma 2 release as a language model, `gemma-2-2b-it` in the registry and the catalog. It
  is an `NFKMLXGemma3Backend`: Gemma 2 runs on the cached Gemma 3 decoder at its own geometry, with that decoder's
  conversations, streamed layers, drafting, and held adapters. The 9B and 27B load through the same factories.
  `NFKMLXGemmaLanguage` routes a Gemma 2 release there, and the universal runner reads `gemma2` repositories.
- `NFKMLXGemma2.fineTune` trains LoRA on the attention by the Gemma cookbook's notebook: rank 8, alpha 16, dropout
  0.2, AdamW at 2e-4 with weight decay 0.001, a gradient norm of 0.3, and a cosine schedule.
- `NFKMLXGemma2ExampleReader` builds an example from plain text, every token scored, or from a conversation, its last
  reply scored.
- `saveAdapters(of:toDirectoryURL:baseModel:)` writes PEFT's two files, which `backend(directoryURL:precision:residency:adapters:)`
  and the `adapters` load option hold. `save(_:toDirectoryURL:release:)` writes merged weights as a release.
- Objective-C runs the whole sequence through `NFKMLXGemma2FineTuning` and `NFKMLXGemma2FineTuneOptions`.
- `NFKMLXGemma3Configuration` takes `normalizesQueryAndKey`, and `NFKMLXGemma2Configuration` takes `finalLogitSoftcap`
  and gives its `decoder` geometry.
- `NFKMLXGemma2Configuration.configuration(fromHuggingFace:)` refuses a scaled rotary and `layer_types` other than
  sliding and full attention in turn, and reads `rope_parameters`. It ignored all three before.

#### Canary fine-tunes on your own recordings and holds LoRA adapters

- `NFKMLXCanary.fineTune` trains Canary-1B-v2 on clips and their transcripts or translations with NeMo's loss,
  the release's masks on the spectrogram, and its dropout. NVIDIA trains every weight and publishes no adapter
  recipe. A run here trains LoRA on the decoder's attention, at rank 8, alpha 16, and a constant 1e-4, which are
  this package's choices. `NFKMLXCanaryTrainable.lora` adapts the encoder's attention as well.
- `NFKMLXCanaryExampleReader` builds an example from a clip under 40 seconds and its text, with the release's
  tokenizer and the prompt the backend writes for the two languages.
- Canary's prompt starts with the bare `▁` token NeMo trains and transcribes with. The backend left it out.
- `NFKMLXCanaryObjective` scores the prompt beside the text, as the release does, or the text alone, and
  takes NeMo's label smoothing.
- `NFKMLXLearningRateSchedule.nemoInverseSquareRoot` is NeMo's `InverseSquareRootAnnealing`, the schedule the
  release trained with. `NFKMLXCanary.referenceSchedule(steps:)` gives it at the release's settings.
- `saveAdapters(of:toDirectoryURL:baseModel:)` writes PEFT's two files under NeMo's layer names. The Canary
  entry takes the `adapters` load option, lists `nvidia/canary-1b-v2` under `adapterBases`, and reads
  `NFKParameterAdapterStrengths` per request. `NFKMLXCanary.backend(directoryURL:adapters:configuration:)`
  holds the same files.
- Objective-C runs the whole sequence through `NFKMLXCanaryFineTuning` and `NFKMLXCanaryFineTuneOptions`.

#### Voxtral fine-tunes on your own recordings and holds LoRA adapters

- `NFKMLXVoxtral.fineTune` trains Voxtral Mini 3B by a community recipe, Deep-unlearning/Finetune-Voxtral-ASR;
  Mistral publishes no training code for it. LoRA at rank 8 and alpha 32 on the attention projections of the
  decoder and the audio encoder, AdamW at 5e-5, and a linear fall to zero. `NFKMLXVoxtralTrainable.decoderLoRA`
  leaves the encoder frozen.
- `NFKMLXVoxtralExampleReader` builds an example from a clip of up to 30 seconds and its transcript, with the
  release's tokenizer and the transcription request the backend writes.
- `saveAdapters(of:toDirectoryURL:baseModel:)` writes PEFT's two files. `NFKMLXLoRA.merge(into:)` and
  `save(_:toDirectoryURL:release:)` write a release directory instead.
- The Voxtral entry takes the `adapters` load option, lists `mistralai/Voxtral-Mini-3B-2507` under
  `adapterBases`, and reads `NFKParameterAdapterStrengths` per request.
  `NFKMLXVoxtral.backend(directoryURL:precision:adapters:)` holds the same files. A model that holds adapters
  writes no conversation cache to disk.
- Objective-C runs the whole sequence through `NFKMLXVoxtralFineTuning` and `NFKMLXVoxtralFineTuneOptions`.

#### Granite Speech fine-tunes on your own recordings

- `NFKMLXGraniteSpeech.fineTune` trains the 3.3-2b by the notebook its authors publish: the projector and the
  release's own audio adapter, AdamW at 3e-5, a warm-up over a fifth of the updates, and a linear fall to zero.
  `NFKMLXGraniteSpeechTrainable.projector` trains the projector alone.
- `network(directoryURL:precision:)` loads a release with its audio adapter held beside the decoder's weights,
  where a run trains it. `backend(directoryURL:precision:)` folds it in, as before.
- `NFKMLXGraniteSpeechExampleReader` builds an example from a clip and its transcript, with the release's
  tokenizer and the prompt the backend writes.
- `save(_:toDirectoryURL:release:)` writes a release directory with the adapter in its own files, which
  `backend(directoryURL:precision:)` loads.
- A network loaded at `.checkpoint` trains over the release's bfloat16 weights and keeps what trains in float32.
- Objective-C runs the whole sequence through `NFKMLXGraniteSpeechFineTuning` and
  `NFKMLXGraniteSpeechFineTuneOptions`.
- The encoder and projector configurations hold the release's dropout rates, which act in training alone.

#### Qwen3-VL fine-tunes on your own images and conversations

- `NFKMLXQwen3VL.fineTune` trains the 2B and the 4B by their authors' training code: LoRA at rank 8 and alpha
  16 on the decoder's attention projections, AdamW at 1e-5, a warm-up over 3% of the updates, and a cosine
  to zero. `NFKMLXQwen3VLTrainable.mergerAndDecoder` trains the image merger and the decoder instead.
- `trainingExample(image:question:answer:maximumPixels:)` and `trainingExample(messages:images:maximumPixels:)`
  build an example through the release's processor, chat template, and tokenizer. Every assistant turn is
  scored, and nothing else.
- `saveAdapters(of:toDirectoryURL:baseModel:)` writes PEFT's `adapter_model.safetensors` and
  `adapter_config.json`, which `NFKModelLoadOptionAdapters` loads beside the release.
  `save(_:toDirectoryURL:release:)` writes a release directory once the adapters are merged.
- A decoder loaded at `.checkpoint` trains its adapters over the release's bfloat16 weights.
- Objective-C runs the whole sequence through `NFKMLXQwen3VLFineTuning` and `NFKMLXQwen3VLFineTuneOptions`.
- `NFKMLXQwen3VLNet` joins the image tower and the decoder as one network, and
  `NFKMLXLearningRateSchedule.cosineWithWarmup(steps:warmupSteps:)` is transformers' cosine schedule.

#### SmolVLM2 fine-tunes on your own images and questions

- `NFKMLXSmolVLM.fineTune` trains the 256M, 500M, and 2.2B by the notebook their authors publish: LoRA at
  rank 8 on every projection of the decoder and on the image tower's queries, keys, and values, AdamW at
  1e-4 with decay 0.01, a 50-update warm-up, and a linear fall to zero. `NFKMLXSmolVLMTrainable` also names
  the decoder alone, and the notebook's run without LoRA, which trains the connector and the decoder.
- `trainingExample(image:question:answer:)` and `trainingExample(messages:images:)` build an example through
  the release's tiling, chat template, and tokenizer. Every token is scored except the image tokens.
- `save(_:toDirectoryURL:release:)` writes a release directory under the release's own tensor names, which
  `load(directoryURL:)` and the backend factories read. It refuses a network whose adapters are not merged.
- Objective-C runs the whole sequence through `NFKMLXSmolVLMFineTuning` and `NFKMLXSmolVLMFineTuneOptions`.
- Each layer is recomputed in the backward pass, and its LoRA dropout draws the same mask in the rerun.
- `NFKMLXCausalLanguageObjective.loss(logits:labels:)` scores logits against per-token labels, with
  `ignoredLabel` (-100) for a position left out.
- `NFKMLXSmolVLMNet` is a `Module`, `NFKMLXSmolVLM.network(release:)` builds one from a geometry, and
  `NFKMLXSmolVLM.network` is the one a loaded model answers through.

#### hFT-Transformer fine-tunes on your own piano

- `NFKMLXHFTTransformer.fineTune` trains the piano transcriber on recordings and the notes played in them, at the objective of
  Sony's own trainer: eight equally weighted terms over the model's two levels, and Adam with dropout.
- `trainingExamples` cuts a recording into segments with the trainer's targets. `soundingNotes(standardMIDIFileData:)` reads a
  performance's MIDI file with the sustain pedal folded into each note's end.
- A file `NFKMLXWeights.save` wrote loads. The loader had turned its convolution a second time.
- Objective-C runs the whole fine-tune with one call. The released weights are non-commercial, and so is a model tuned from them.

#### SANA fine-tunes on your own pictures

- `NFKMLXSANAGenerator.fineTune` trains LoRA adapters on a SANA release at the objective of NVlabs' own trainer: uniform
  noise levels at shift 1, the velocity target, and AdamW with the gradient norm clipped.
- `trainingExamples(directoryURL:images:captions:)` makes the examples from pictures and captions, and `saveAdapters` writes
  the file diffusers' trainer writes, which `backend(directoryURL:residency:adapterURLs:strengths:)` holds.
- Each block's activations are recomputed in the backward pass, so a step holds one block's at a time.
- Objective-C runs the whole fine-tune with one call.

#### BasicVSR learns your own clips

- `NFKMLXVideoSR.fineTune` trains the clip upscaler at its authors' objective: the Charbonnier loss over every frame, Adam, the
  flow network at an eighth of the rate, and a cosine schedule. A run recomputes each step's activations to save memory.
- `NFKMLXVideoSR.trainingExample(frames:smallFrames:patchSize:seed:)` cuts the same patch from consecutive frames, reduced with
  the references' bicubic or paired with a small clip of your own.
- Objective-C trains from clips through `fineTuneWithWeightsURL:clips:smallClips:options:outputURL:error:`.

#### SPAR3D reconstructs a textured object through a point cloud

- `NFKMLXSPAR3D` (`spar3d`) reconstructs an object with a PBR material from one image in two steps: a
  Point-E transformer samples 512 colored points from the image in 32 guided DDIM steps, and Stable Fast
  3D's reconstruction network reads the points beside the image. An Alpha-CLIP ViT-L/14 over the image and
  its mask estimates the roughness and metalness, and a RENI++ field estimates the lighting.
- The result is the textured `NFKMesh` under `NFKOutputMesh` and the points as an `NFKPointCloud` under
  `NFKOutputPointCloud`, in the mesh's frame. A point cloud under `NFKInputPointCloud` replaces the
  sampled one, so an edit to the points reshapes the object. `NFKMLXSPAR3DOutputKey.environmentMap`
  holds the lighting as a 128 × 64 float image where `estimateIllumination` asks for it.
- The release's `model.safetensors` loads directly beside the tetrahedral grid; the three networks load
  together or one at a time (`NFKModelLoadOptionResidency`), at float32 (Alpha-CLIP's float16 tower
  widened) or at bfloat16, and their linear layers pack to 2 to 8 bits. The catalog's precision option
  offers `float32`, the default, and `bfloat16`, and refuses `checkpoint`; the backend's own load options
  read `checkpoint` as float32. The catalog counts each network's bytes on its own, so a staged load needs
  the largest of them. `NFKParameterGuidanceScale` and `NFKParameterSeed` set the sampler
  beside Stable Fast 3D's keys.

#### A half-precision fine-tune keeps the normalization statistics it learns

- A `bfloat16` or `float16` run put every normalization's running mean and variance back to their starting values at each
  checkpoint and at the end. It now keeps them in float32 and leaves them as learned, as a float32 run does. This affects a
  half-precision fine-tune that trained a network's batch normalizations: BiSeNet, BiRefNet, U²-Net, IS-Net, the pose models,
  RAFT's first stage, RetinaFace, FastSpeech 2, or the colorizers. The weights it learned were kept.
- A half-precision batch's mean and variance are summed in float32, as PyTorch sums them. MLX's GPU sums float16 in float16,
  whose range the squares of a large picture exceed.

#### A half-precision fine-tune starts in less memory

- A run in bfloat16 or float16 over float32 weights held the frozen weights twice while it began, 2.5 times their size with the
  half-precision copy. It holds them once now, 1.5 times.
- `NFKMLXStableDiffusionFineTuning` and `NFKMLXIPAdapterFineTuning` hold the UNet itself in bfloat16 when
  `trainsInHalfPrecision` is set, so the option takes less memory than float32. Each step is slower.
- Those two, Marigold's entry, and the ×4 upscaler's encode their pictures without filling MLX's buffer cache.

#### SwinIR and HAT learn your own pictures

- `NFKMLXSwinIR.fineTune` and `NFKMLXHAT.fineTune` train the upscalers at their authors' objective: mean absolute error, Adam,
  stochastic depth, and a rate that halves as the run ends. `averageDecay` keeps the weight average the releases publish.
- `NFKMLXSuperResolutionData.trainingExample(image:small:scale:patchSize:seed:)` cuts a pair from a picture with the
  references' bicubic reduction, or pairs it with a small picture of your own.
- `network(weightsURL:configuration:)` builds either network and starts another scale from a release's body.
- A SwinIR ×8 file `NFKMLXWeights.save` wrote loads. Its second and third upsampler stages collided before.
- Objective-C runs both through `fineTuneWithVariant:weightsURL:images:smallImages:options:outputURL:error:` and
  `NFKMLXSuperResolutionFineTuneOptions`.

#### SGMSE+ and StoRM learn your own recordings

- `NFKMLXSGMSE.fineTune` and `NFKMLXStoRM.fineTune` train on takes recorded in pairs, noisy and clean, at their authors'
  objectives, and leave the moving average of the weights, which the references enhance with.
- `network(weightsURL:config:)` builds either model for training, and `trainingExample(noisy:clean:frames:seed:config:)` cuts an
  example as each reference's data set does. Objective-C trains from WAV files.
- **Fixed:** SGMSE+ and StoRM read a clip through a plain Hann window, the one the releases were trained on. They read it through
  that window's square root before, so an enhanced clip changes. `windowPower` now defaults to 1.

#### Pose estimation learns your own joints

- `NFKMLXVitPose.fineTune` and `NFKMLXPose.fineTune` train ViTPose and SimpleBaseline on labeled people at their authors'
  objective, optimizer, and schedule. A label is the `NFKKeypoint` the backends return.
- `trainingExample(_:configuration:skeleton:seed:)` crops a person and draws their joints' heatmaps as each reference's
  loader does, with its augmentation under a seed.
- `network(weightsURL:keypointCount:)` retargets a release to another number of joints, and
  `NFKMLXPoseTrainable.head` trains the head alone. The backends read the number of joints from the weights.
- Objective-C runs the sequence through `fineTuneWithVariant:weightsURL:pictures:options:outputURL:error:`,
  `fineTuneWithWeightsURL:pictures:options:outputURL:error:`, and `NFKMLXPoseFineTuneOptions`.
- Fixed: ViTPose's joint positions divided a heatmap's cells by its width. Its unbiased processing spans one cell less, so
  positions leaned toward the top left, by 2% of the width and 1.6% of the height at the far edges.

#### Marigold and the ×4 upscaler fine-tune on your own pictures

- `NFKMLXMarigold.fineTune` trains on pictures and their depth maps at the objective of Marigold's own trainer:
  a masked latent loss on the velocity, under multi-resolution noise. `NFKMLXSDUpscaler.fineTune` trains on
  pictures at the published upscaler's objective, with the small picture noised at a random level.
- Both train LoRA adapters by default, and the whole UNet as their authors do with `.everything`.
- `NFKMLXMarigoldExampleReader` and `NFKMLXSDUpscalerExampleReader` make the training examples.
- `marigold-depth` and `sd-x4-upscaler` hold LoRA adapters beside their weights
  (`backendWithDirectoryURL:adapterURLs:strengths:error:`, the `NFKModelLoadOptionAdapters` load option, and
  `NFKParameterAdapterStrengths` per request), and `backendWithDirectoryURL:unetWeightsURL:error:` runs a
  fine-tuned UNet in the release's place.
- Marigold reads its noise schedule and step spacing from the release's `scheduler/scheduler_config.json`, so a
  release that states its own schedule samples on it.
- Objective-C runs both fine-tunes with one call each.

#### Train your own IP-Adapter over Stable Diffusion

- `NFKMLXIPAdapter.fineTune` trains an IP-Adapter over Stable Diffusion 1.5 or 2.1 as its authors'
  `tutorial_train.py` does: the image projection and each cross-attention's key and value projections learn over the
  frozen UNet. `NFKMLXIPAdapter.network(configuration:directoryURL:adapterURL:)` starts a new adapter or continues from
  a published one, and `save(_:to:)` writes the published layout.
- `NFKMLXIPAdapter.load(from:into:)` reads the embedding width and the token count from the file, so an adapter
  trained on another image encoder's embeddings loads. It refuses a file whose projections do not fit the UNet.
- Objective-C runs the whole sequence through `NFKMLXIPAdapterFineTuning` and `NFKMLXIPAdapterFineTuneOptions`.

#### Stable Diffusion fine-tunes on your own pictures

- `NFKMLXTextToImage.fineTune` trains LoRA adapters on Stable Diffusion 1.5 and 2.1 with the objective and the
  settings of diffusers' `train_text_to_image_lora.py`: the noise or the velocity, optionally weighted by the
  clamped signal-to-noise ratio. `NFKMLXStableDiffusionInpaint.network(directoryURL:)` opens the inpainting
  release to the same recipe, as `train_dreambooth_inpaint_lora.py` trains it.
- `NFKMLXSDExampleReader` turns an image and its caption into a training example, with your mask or a random one
  for inpainting. `example(image:caption:width:height:)` keeps the whole picture at a size of your choice.
- A drawn mask covers the pixels Pillow paints for the inpainting trainer.
- `saveAdapters(of:toDirectoryURL:baseModel:)` writes the `pytorch_lora_weights.safetensors` diffusers' trainers write, and
  `saveAdapters(of:toFileURL:baseModel:)` writes the same to a file you name. The file states the Stable Diffusion
  generation and the base model you give.
- `sd-inpaint` holds LoRA adapters beside its weights (`backendWithDirectoryURL:adapterURLs:strengths:error:`, the
  `NFKModelLoadOptionAdapters` load option, and `NFKParameterAdapterStrengths` per request). Built from a release
  directory it reads `NFKInputPrompt` and `NFKInputNegativePrompt` under classifier-free guidance; a request
  without a prompt runs as before.
- Objective-C runs the whole sequence through `NFKMLXStableDiffusionFineTuning` and
  `NFKMLXStableDiffusionFineTuneOptions`.

#### BiRefNet learns your own mattes

- `NFKMLXBiRefNet.fineTune` trains the high-resolution background remover on pictures and mattes at its authors' objective:
  four maps scored for entropy, overlap, and structure, and three heads that learn the object's edges. `NFKMLXBiRefNetTask`
  carries the authors' weights and rates for general use, crisp masks, and soft mattes.
- The decoder trains over a frozen backbone unless asked for everything. A training pass recomputes the attention blocks and
  the deformable samples, which keeps a step's memory down.
- `network(weightsURL:)` and the backend read the backbone's size from the file, so a BiRefNet over a smaller Swin loads. The
  released large one is the size measured against the reference.
- Objective-C trains through `fineTuneWithWeightsURL:images:mattes:options:outputURL:error:` and `NFKMLXBiRefNetFineTuneOptions`.
- A seeded example is mirrored, recolored, turned, and specked as the authors' are, and `seed` fixes a run's drop path.

#### RAFT learns the motion in your own footage

- `NFKMLXRAFT.fineTune` trains the optical-flow estimator on frame pairs whose motion is known, at its authors' objective:
  every update's flow scored against the truth. `NFKMLXRAFTStage` carries the rate, the decay, and the weights of each of the
  authors' four training stages.
- `NFKMLXFlowField` holds the known motion. It reads Middlebury `.flo` files and KITTI's 16-bit pictures.
- `NFKMLXRAFTNet` and `NFKMLXRAFT.network(weightsURL:iterations:)` are public, so Swift reads the flow in pixels, without the
  flow map's 32-pixel limit.
- `NFKMLXLearningRateSchedule.linearOneCycle` is torch's one-cycle schedule in its linear shape.
- Objective-C trains through `fineTuneWithWeightsURL:firstFrames:secondFrames:flows:options:outputURL:error:`.
- `trainingExample` draws the authors' augmentation: resizing, mirroring, cropping, color changes, and patches that hide parts of
  the second frame. A field with gaps keeps its measured vectors, each moved to its nearest pixel.

#### The FastSpeech2 voice learns your own recordings

- `NFKMLXFastSpeech2.fineTune` trains the acoustic model on aligned recordings at ESPnet's objective and fine-tuning settings.
  The caller brings each phoneme's duration, from a forced aligner, and a pitch track.
- `NFKMLXFastSpeech2.utterance` makes the network's targets from a recording: the mel, and the pitch and energy of each phoneme.
  `NFKMLXFastSpeech2Statistics` reads the statistics the release normalizes them with from ESPnet's own archives.
- `NFKMLXFastSpeech2Net.dropout` carries the release's dropout. It is off until a caller sets it, and a run's
  `seed` fixes what it drops.
- The released postnet scales its signal by zero, so its convolutions stay as released through a fine-tune.
- Objective-C trains through
  `fineTuneWithAcousticURL:vocabularyURL:statisticsDirectoryURL:recordings:options:outputURL:error:`.

#### DeepFilterNet3 learns your own speech and noise

- `NFKMLXDeepFilterNetFactory.fineTune` trains the 48 kHz denoiser at its authors' objective: the multi-resolution spectral loss,
  the local signal-to-noise error, AdamW with AMSGrad, and their schedules for the rate and the weight decay.
- `mixture(speech:noise:reverberant:ratio:gain:)` and `trainingExample(speech:noises:…)` mix clips as the reference does.
- Objective-C trains from WAV files, either speech and noise recorded apart or takes recorded in pairs.
- Training examples vary as the authors' do: filtered and resampled recordings, clipped and synthesized noises, and rooms, from
  impulse responses you bring (`rooms:`, or `roomResponses` in Objective-C).

#### mlx core 0.32.5

- `InferKitMLX` pins mlx-swift at `5062160`, two commits after 0.33.1. It vendors mlx core 0.32.5 and leaves mlx's
  debug checks out of release builds. A debug build runs them, Run in Xcode included, and a large decoder generates
  at about 0.4 of its speed there. `Docs/mlx-runtime-hazards.md` says how to leave them out.
- Core 0.32.2 freed the zero that pads a convolution's channels before the GPU read it. A process with no buffer cache
  could end with Metal's "Invalid Resource", and one whose other threads made arrays could get a wrong picture with no
  error. ml-explore/mlx#4660 fixes it, and `NFKMLXPaddedConvolutionTests` watches for it.
- A gradient, and a gather with several indices, no longer place part of their work on a second GPU queue.
- Every model runs attention from separate operations while a gradient is taken, in `NFKMLXTrainer` and in an app's
  own loop. Core 0.32.5's fused attention ends the process on a short query there, and returns a wrong gradient for a
  view into a larger array. Inference keeps the fused kernel.

#### Grounding DINO sits closer to its reference by default

- `NFKMLXGroundingDINO` computes its layer norms, sigmoids, logarithms, and sine embeddings with PyTorch's arithmetic in
  either `NFKMLXHalfPrecision.arithmetic`. The mean distance from a float64 run falls by 29% (tiny) and 19% (base), below
  PyTorch's own float32 run's. A detection takes 3.5% to 3.8% longer, and scores can change in their last digits.

#### A training engine for Objective-C and Swift

- `NFKMLXTrainingEngine` adopts the core's `NFKTrainingEngine`: it runs one request at a time on a thread of its
  own, reads each item once, writes checkpoints, and resumes from one. A resumed run continues the item order,
  the random draws, and the optimizer's state, so it ends where an uninterrupted run ends.
- `stable-diffusion-v1-5/lora` is its first recipe. It trains on images of mixed proportions: each is scaled to the
  resolution's area, and a batch holds images of one size. `NFKMLXTrainingImageFit` states an image's training size and
  the strip it loses, and `imageFitForRequest:imageWidth:imageHeight:` answers it before a run.
- The engine keeps MLX's buffer cache off from the first item. Reading images filled it before: at 768 pixels a Stable
  Diffusion run's process peaks at 5.6 GB, where it peaked at 14.0 GB.
- `NFKMLXTrainingSettingKey` names the recipe's Min-SNR, noise offset, and half-precision settings.
- `triposg/lora`, `triposg-scribble/lora`, and `midi-3d/lora` teach the 3D generators an app's own objects and scenes.
- `gte-reranker-modernbert-base/full` teaches the ModernBERT reranker which documents answer an app's queries. It cuts
  a pair to 512 tokens by default, where the direct call reads up to 8,192.
- `fastspeech2-voice/pronunciation` teaches the FastSpeech2 voice to read text from words and their phonemes.
- `chronos-bolt-base/full` trains Chronos-Bolt on an app's own series, each an item under `NFKMLXForecastKey.series`.
- `NFKMLXAdapterMerging` writes a copy of a Stable Diffusion release with LoRA adapters merged into its UNet and text
  encoders, through `mergeAdapterURLs:strengths:intoModelAtURL:outputURL:error:`.
- `NFKMLXTrainingStep` reports the learning rate, the gradient norm before the clip, and the step's duration.
- `NFKMLXTrainer.train(arrays:)`, `NFKMLXFineTune.run(arrays:)`, and `NFKMLXFlux3.fineTune(examples:)` take a
  closure that can throw, and an error it throws ends the run.
- A FLUX 3 fine-tune draws its noise by the step's index, so a resumed run does not repeat the first steps'
  draws. A run from the first step draws what it drew before.
- A resumed fine-tune of LTX-2, LTX-Video, SkyReels V3 avatar, Stable Audio, Wan, Wan Animate, Wan Dancer, or Wan
  S2V continues the random draws, where it repeated the first steps' draws before. A run from the first step
  draws what it drew before.
- An `NFKMLXTrainingCheckpoint` with an `optimizerStateURL` also records the random state of a seeded run, so a
  resumed run continues its dropout masks. A file written without that state still loads.

#### Background removal learns your own mattes

- `NFKMLXISNet.fineTune` and `NFKMLXU2Net.fineTune` train the two saliency networks on pictures and grayscale mattes at
  their authors' objective: the binary cross-entropy of every side map against the matte, added up, under Adam at 1e-3.
  `trainingExample(image:matte:)` reads a picture as each reference's loader does.
- `NFKMLXU2Net` reads a picture with a side under 320 pixels as its reference does at the border, in the backend and in
  training. It repeated the border pixel where scikit-image blends it with black.
- `NFKMLXMODNet.fineTune` trains MODNet on portraits and mattes at its authors' three-branch objective, building the
  trimap it needs from the matte.
- `NFKMLXMODNet.adapt` fits a trained MODNet to your pictures without any matte: the authors' step that asks the
  network's branches to agree with each other. A picture in which it finds no subject adds nothing to the boundary
  term, where the reference's step turns nearly every weight into NaN.
- `NFKMLXMatteTrainable.decoder` trains the decoder over a frozen encoder, for a small set or a batch of one.
- `NFKMLXWeights.save` writes a file the models' own backends load. Objective-C runs the sequence through
  `fineTuneWithWeightsURL:images:mattes:options:outputURL:error:`, with a `variant:` for U²-Net,
  `adaptWithWeightsURL:images:options:outputURL:error:`, and `NFKMLXMatteFineTuneOptions`.

#### The pronunciation model trains on your own lexicon

- `NFKMLXNeuralG2P.fineTune` trains the grapheme-to-phoneme model on a lexicon in CMUdict's format. The model has no published
  checkpoint, so a trained one is a consumer's own.
- `phonemes(for:)` reads a sentence one word at a time, which is how the model is trained, and passes a punctuation mark through
  where it is one of the phoneme symbols. It read the whole text as one word.
- Objective-C trains through `fineTuneWithWeightsURL:lexiconURL:phonemeSymbols:options:outputURL:error:`.

#### BiSeNetV2 learns your own classes

- `NFKMLXBiSeNetV2.fineTune` trains the segmenter at its author's objective: OHEM cross-entropy over the main head and four
  auxiliary heads. `network(weightsURL:classCount:)` loads or retargets all five, and `NFKMLXBiSeNetV2Trainable.heads` trains
  them alone.
- `trainingExample(image:labels:seed:)` crops, mirrors, and recolors a picture with its labels as the reference's loader does.
- The backend reads the number of classes from the weights. Objective-C runs the sequence through
  `fineTuneWithWeightsURL:images:labelMaps:options:outputURL:error:` and `NFKMLXBiSeNetV2FineTuneOptions`.

#### Chronos-Bolt learns your own series

- `NFKMLXChronos.fineTune` trains the forecaster on windows of your series at its authors' objective, twice the pinball loss at
  each quantile level, with the settings their AutoGluon trainer uses.
- `NFKMLXChronos.trainingWindow` cuts a window from a series, and `NFKMLXChronos.network(weightsURL:)` builds the network.
- `NFKMLXChronosNet.dropout` carries the release's dropout. It is off until a caller sets it, and `fineTune`'s `seed` draws it, so
  a run repeats.
- `NFKMLXChronos(net:)` is public, so a trained network forecasts without a file between.
- Objective-C trains through `fineTuneWithWeightsURL:series:options:outputURL:error:`.

#### Teach the reranker what is relevant to you

- `NFKMLXModernBERTReranker.fineTune(pairs:steps:)` trains `gte-reranker-modernbert-base` on labeled query and
  document pairs with sentence-transformers' `BinaryCrossEntropyLoss` and the settings of its ModernBERT
  cross-encoder script. The reranker scores with the tuned weights when the run returns.
- `save(toDirectoryURL:releaseDirectoryURL:)` writes a release directory in the published names, which
  `rerankerWithDirectoryURL:error:` loads.
- `NFKMLXModernBERTTrainable.head` trains the prediction head alone over a frozen encoder.
- Objective-C runs the same through `fineTuneWithQueries:documents:labels:options:error:` and
  `NFKMLXModernBERTFineTuneOptions`.

#### The Wan family, DINOv2, and MIDI-3D's image encoder read back a network InferKit saved

- The loaders of the Wan video transformer and autoencoder, and of the Wan Animate, WanDancer, Wan S2V, and
  SkyReels V3 avatar transformers, read the layout `NFKMLXWeights.save` records. So does the block-by-block
  load those transformers and Krea Realtime share. They transposed a saved file's convolutions a second time.
- `NFKMLXDinov2.model(directoryURL:configuration:dtype:)` and the MIDI-3D image encoder's loader do the same.
- `NFKMLXWanAnimate.loadWeights(into:fromDirectory:precision:)` loads a saved file's patch embedding as stored.
  It took the file without an error and left wrong weights there, where the other loaders refused it.

#### Ten more loaders read back a network InferKit saved

- The Stable Diffusion 3 transformer, SD3 ControlNet, FLUX ControlNet, LTX-2 vocoder, LTX-2 latent
  upsampler, Wan Animate image encoder, Qwen-Image 2.1 autoencoder, and Qwen4-Exp loaders read the layout
  `NFKMLXWeights.save` records. They transposed a saved file's convolutions a second time.
- The Kokoro and Mimi loaders apply a saved file as it is. They also renamed or reshaped its tensors as if
  they were a release's.
- `NFKMLXKokoro.backend(directoryURL:voiceName:)` reads a network saved in the directory as
  `kokoro-v1_0.safetensors` in place of the release's `kokoro-v1_0.pth`.

#### Audio in memory goes to every audio backend, and each failure to read audio has its own code

- Every batch audio backend takes an `AVAudioPCMBuffer` under `NFKInputAudio` and `NFKInputAudios`, beside an
  `NFKAudioAsset` and `NSData` holding an encoded file. The buffer is float32, float64, int16, or int32,
  interleaved or planar, at any rate and channel count; another linear PCM layout is converted. The backends
  took a file or encoded data only.
- A buffer of a file's samples gives the result the file gives. `NSData` is always an encoded file: samples
  with no header have no rate or channel count, and travel in a buffer.
- The backends read audio through one reader. Each read a file through a private copy.
- A request with no audio fails with `kNFKError_InferenceMissingInput`, a value of another type with
  `kNFKError_InferenceUnsupported` naming the type, and a file, data, or buffer that yields no samples with
  `kNFKError_InferenceUnreadableInput` naming what was read. All three were `NFKMLXError.unsupportedInput`, and
  the audio-driven video generators reported `NFKMLXError.unsupportedConfiguration`.
- Phi-4-multimodal and All-In-One fail on a clip that cannot be read. Phi-4-multimodal reported a
  configuration error, and All-In-One dropped an unreadable stem from the array.
- The catalog's audio inputs read "A recording" where they read "A WAV recording": the backends decode every
  format Core Audio reads.

#### An MLX error fails the run, on every backend and on the job path

- An MLX error during a run, such as an allocation past Metal's largest buffer, now fails that run with
  `NFKMLXError.runtimeFailure` on every backend. It ended the process for a job submitted through
  `submitInferenceJobForRequest:`, and for a backend built by a synchronous `backendWith…error:` factory;
  only the synchronous run of a registry-built backend reported it.
- A weights load without MLX's Metal library throws `NFKMLXError.metalLibraryNotFound`, which names the
  bundle to add. MLX ended the process at the first evaluation.
- `NFKMLXGPU`'s memory calls answer without MLX's Metal library: the readings and the limits are 0, and
  `setCacheLimit`, `setMemoryLimit`, `clearCache`, `synchronize` and `resetPeakMemory` return. MLX ended the
  process at each.
- `NFKMLXWeights.apply` throws `weightsMismatch` for a tensor under a part the model was built without, or at
  a nesting the model does not have. `Module.update(parameters:)` ended the process there.
- `NFKMLXGenerationBackend` and `NFKMLXReloadableBackend` run their jobs on dispatch queues. On Swift's
  cooperative pool, enough queued runs that read a video left no thread for the reads they waited on, and
  none finished.

#### Stop sequences and the repetition penalty reach the MLX language backends

- The MLX language backends end a reply before the first match of `NFKParameterStopSequences`, with finish
  reason `stop`, and a partial result never shows text the finished reply lacks. They ignored the key before.
  A stop sequence inside a reasoning chain or a tool call ends nothing.
- The MLX language backends apply `NFKParameterRepetitionPenalty` to the prompt's tokens and the reply's, on
  every decode path: a positive score is divided by it and a negative one multiplied, as the Core ML language
  backend does. They ignored the key before. `NFKMLXGenerationOptions.repetitionPenalty` is new, default 1.
- A repetition penalty that is not a finite number above 0, and a stop-sequence value that is neither a
  string nor an array of strings, fail the request by name.
- `supportedParameterKeys` and the catalog list both options for these backends.
- A constrained run (`choices`, a JSON schema) over a tokenizer that names no end token ends once its grammar
  admits no further token. It wrote on to the token limit before. `NFKMLXConstraintCursor.isExhausted` is new,
  and defaults to false.

#### Every MLX text backend runs as a job

- `submitInferenceJobForRequest:` on the Gemma, Gemma 4 multimodal, Mamba, Granite, Nemotron, DeepSeek,
  vision chat, T5Gemma 2, Voxtral, and Granite Speech backends reports the reply as it generates and ends at
  the next token once cancelled. Each partial reply begins the next one and the final one, and obeys the stop
  sequences. Before, the whole reply ran on a queue with no partial text, and a cancelled run kept the GPU to
  the token limit.
- The translators, Florence-2, TrOCR, Sa2VA, and Canary report progress without partial text and end at the
  next decode step once cancelled.
- These backends drop the conversation a cancelled run continued. The next turn prefills its whole prompt.
- A cancel sent to `NFKMLXReloadableBackend` as its job starts reaches the held backend, and a finished job
  is released.

#### A request an MLX backend cannot take is refused by name

Each of these ended the process, ran with a silently changed value, or failed late with a shape error.

- Images. A Metal texture whose pixel format, storage mode, or sample count the bridge cannot read is refused.
  An unreadable AdaIN style image or colorizer hint, and a malformed SAM or SAM 2 click or box, is an error.
  A detection threshold that is not finite is refused. Zero-DCE++, Grounding DINO, Table Transformer, and RAFT
  refuse a picture below their smallest side. V-JEPA 2 refuses an unreadable video.
- Audio. A clip shorter than a model's front end takes is refused with the shortest length it takes
  (Parakeet, Canary, MossFormer2 SR, NU-Wave 2, Apollo, the audio tagger, Granite Speech, wav2vec 2.0). A
  text-to-speech sample rate outside 8000 to 192000 hertz is refused. MuScriptor refuses a class outside its
  range. Music 3 refuses numbers no run can take. The WAV writer refuses samples that are not finite.
- Language. A negative token limit, a top-p outside (0, 1], an empty prompt, a message part that is not
  text, and an unknown `outputFormat`, `choices`, `reasoningFormat`, or `toolCallFormat` value are refused.
  Qwen3-TTS, Granite Speech, and Voxtral take the same limit and top-p checks.
- Generation. Wan Fun refuses input combinations it cannot use. Wan S2V refuses sizes and segment counts it cannot take.
  Wan-Dancer refuses a size its music conditioning cannot divide, before a stage loads. SkyReels V3 refuses a
  `resolution` that is not one of its names.
- 3D. TripoSR takes a resolution of 16 to 512; TripoSR and Stable Fast 3D take a foreground ratio of 0.05 to
  1 and refuse a framed square past 8,192 pixels. An object under 3 pixels is refused.

#### What the MLX backends answer

- YOLOv8, the later YOLO generations, RT-DETR, and RT-DETRv2 name their detections with the COCO classes
  when a network has 80 classes and the caller passes no labels. A caller's labels replace them.
- Matting with a three-channel plate, TrOCR, Grounding DINO, Sa2VA, a three-channel tensor port, and video
  frames read the color stored under a fully transparent pixel, as the detectors do. They read black there.
  An opaque image reads as before.
- Chatterbox and Qwen3-TTS report why the speech ended under `NFKOutputFinishReason`: `length` when the token
  limit cut it short, `stop` otherwise.
- Kokoro lists the symbols it cannot speak under `NFKMLXKokoroOutputKey.droppedSymbols`, and refuses text with
  no symbol it reads.
- A constrained reply (`outputFormat`, `choices`) is the answer on a template that opens a reasoning chain.
  Partial replies hold back an incomplete character. Gemma 3 reports `tool_calls` as its finish reason when
  it calls a tool, and throws when its chat template cannot render in place of falling back to a hand-built
  prompt. A Gemma 4 reasoning effort of "none" keeps thinking off.
- Message content given as a list of text parts is the parts joined by a newline, on every chat backend.
- Basic Pitch reads a note limit of 0, a negative one, or one that is not finite as no limit. CMGAN runs a
  clip past 100 segments. MP-SENet returns silence for a silent clip. Parakeet's labels keep their leading
  space. Granite Speech reads an empty prompt as its default instruction. MuScriptor passes the dataset class.
- RF-DETR Seg lifts one mask at a time, which bounds its memory on a picture with many detections.
- Hi3DGen returns its 1024 × 1024 normal map for every image, and no longer ends the process on a picture
  with no foreground. Its residency plan counts StableNormal and BiRefNet. TRELLIS verifies each stage. A
  build from a local folder does not ask the hub first.
- `NFKMLXLTX2Generator.firstFrameImage` returns the image that was set. It returned nil.
- SkyReels V2 writes its movie at the frame rate the request gives, fraction included. It dropped the fraction.

#### Declared keys match what each MLX backend reads

- `NFKMLXSAMParameterKey.point` reaches SAM's click from Objective-C.
- A matting backend declares the hint only where its model reads one (`NFKMattingConfiguration.readsHint`).
- Qwen3-TTS declares the keys of the release it loaded. LTX-2 does the same.
- The decoders, Granite Speech, and Voxtral declare `reusesPromptCache`.
- The catalog rows for the models above state the options and outputs their backends read; the snapshot is
  regenerated.

#### A generation run stops when it is cancelled, and refuses numbers it cannot take

- Cancelling a diffusion job, image or video, ends its run at the denoising step or the stage it is in. It ran
  every remaining step before, and the next request waited behind it.
- A cancelled TripoSG, MIDI-3D, TRELLIS, or Hi3DGen job ends at its denoising step or stage, and reports each
  step. Their step counts are refused outside 1 to 1000, where a count below 1 ran as 1 before.
- Every diffusion backend reports progress after each denoising step.
- A step count below 1 or above 1000, a frame rate outside 1 to 1000, and any number that is not finite fail
  with `kNFKError_InferenceUnsupported` before the run starts. A negative step count and a frame rate of 0
  ended the process before, and a step count of 0 returned undenoised noise.
- The flow-match, UniPC, and DPM-Solver++ schedulers' `setTimesteps`, and the pipelines' `generate` and `denoise`
  that call it, now throw, so a Swift caller adds `try`. A bad step count, an empty sigma ramp, or a flow shift that
  is not finite is an error, where it ended the process or left a schedule of NaN before.
- One step on LTX-Video, an LTX-2 release with a terminal stretch, or Qwen-Image runs from pure noise. The stretch
  divided 0 by 0 there and the run took a schedule of NaN.
- `NFKMLXLTX2Pipeline.grid` throws for a frame count below 1 or a frame rate it cannot time. A frame rate of 0 ended
  the process before.

#### A save into its own release saves in place, and every save replaces a file in one rename

- `save(_:toDirectoryURL:release:)` of `NFKMLXSa2VA`, `NFKMLXFlorence2`, `NFKMLXTrOCR`, and
  `NFKMLXTableTransformer` saves in place when the directory is the release itself: the new weights replace
  the release's, and its other files stay. The Sa2VA save deleted a file of the release and then failed. The
  other three deleted the release's configuration when the directory reached the release through a symbolic
  link.
- An in-place save removes the numbered weight parts that the release's `model.safetensors.index.json`
  names, and the index, once the new `model.safetensors` is in place. A part held as a symbolic link loses
  the link, and the file it names stays.
- `NFKMLXQwen3TTS.saveCustomVoice` into the base release itself saves in place, weights first and the
  configuration last, and it writes nothing when the talker cannot be saved. A directory inside the base
  fails with `NFKMLXError.checkpointNotWritable`. It was copied into itself until the path grew too long.
- `NFKMLXMusic3.quantizeRelease(at:to:)` onto its source fails with `NFKMLXError.checkpointNotWritable`. It
  deleted a file of the release and then failed. A destination whose `language_model`, `rvq_depth_decoder`,
  or `transformer` folder is a link into the source, is the source, or is a folder the source links to
  fails the same way, before anything is read, and so does one where a weight file to write is a file the
  source links to; the quantized weights would land among the source's own or take their place.
- Every file a save writes is written whole beside its destination and renamed over it: the weights of
  `NFKMLXWeights.save`, a rewritten `config.json`, and each copied file. A save that stops part way leaves
  each file as it was or as the save meant it.
- A destination that is a symbolic link, as in a Hugging Face cache snapshot, is replaced by the saved file,
  and the file the link names is left as it is. `NFKMLXWeights.save` failed on such a destination.
- A release file that is a symbolic link is saved as the file it names. It was saved as the link, which did
  not resolve from the new directory.
- The directories are compared by file identity after their symbolic links resolve. The Parakeet and Canary
  saves use the same comparison.

#### A cache quantization MLX cannot pack fails the request

- A language request whose `NFKMLXGenerationParameterKey.cacheQuantizationBits` is not 2, 3, 4, 5, 6, or 8,
  whose `cacheQuantizationGroupSize` is not 32, 64, or 128, or whose group size does not divide the
  model's head dimension fails with `NFKMLXError.unsupportedConfiguration`. MLX ended the process on each
  of the three. The check covers the same settings from a model's load options.
- `NFKMLXKeyValueCache.Quantization` gains `supportedBits`, `supportedGroupSizes`, and
  `validate(headDimensions:)`.
- The catalog lists the request's cache group size as a choice of 32, 64, or 128. It listed any integer
  from 1.

#### Fine-tuned Granite Speech, Voxtral, SANA, hFT-Transformer, Canary, and Parakeet networks reload

- The Granite Speech, Voxtral, SANA transformer, and hFT-Transformer loaders read the layout
  `NFKMLXWeights.save` records. They transposed a saved file's convolutions a second time.
- Granite Speech no longer folds its audio adapter into saved weights that already hold it.
- `NFKMLXCanary.save(_:toDirectoryURL:release:)` and `NFKMLXParakeet.save(_:toDirectoryURL:release:)` write a
  network, its mel window and filterbank, and the release's tokenizer as a directory that
  `backend(directoryURL:)` loads.

#### The catalog flags a conversion only where one is needed

- 79 catalog sources no longer state `requiresConversion`, so `NFKHFHub` downloads them. InferKit reads
  their published files directly, and the flag had it refuse each one with
  `NFKDownloadErrorRequiresConversion`. They include Real-ESRGAN, SwinIR, NAFNet, SAM, SAM 2, Depth Anything
  V2, YOLOv8, Robust Video Matting, CodeFormer, and the single-file SigLIP 2 releases.
- 11 sources keep the flag because their published files need work first: `allin1`, `basic-pitch`,
  `deepfilternet3`, `hft-transformer`, `raft`, `sam3.1`, `sgmse`, `siglip2-giant-opt-patch16-256`,
  `siglip2-giant-opt-patch16-384`, `storm`, and `taesd`. `rife-v4`, `rife-v4-clip`, and `u2netp` keep it
  because no test has loaded their published files.
- `NFKMLXRawReleaseTests` builds these models from the files their publishers serve, and lists the flagged
  sources with their reasons. For SigLIP 2 it loads the base release; the other sizes are held to their
  published names and shapes.
- `bisenet-v2` names `model_final_v2.pth`, the release its network matches. It named
  `model_final_v2_city.pth`, whose heads have another shape, so the file did not load.

#### hFT-Transformer's weights are non-commercial

- The `hft-transformer` catalog entry states CC BY-NC-SA 4.0 and `restrictsCommercialUse`. It stated MIT,
  which covers Sony's code alone.

#### Gemma 3 takes every decoder key, calls tools, and ships in every release

- The Gemma 3 backend takes JSON, schema, and choice output, the quantized key-value cache, the context
  window, chunked prefill, prompt-cache reuse, draft tokens, and the looped-depth keys. It reads several
  pictures per prompt (`NFKInputImages`) and pan-and-scan (`NFKMLXParameterPanAndScan`), cropped as the
  release's image processor crops.
- Tools run through InferKit's own Gemma 3 template, since Google publishes none: the declarations in the
  first user turn, a call as a Python list, results in a user turn. `NFKMLXToolCallFormat.pythonic` reads
  the calls. FunctionGemma 270M (`functiongemma-270m-it`) keeps its own template and call tokens
  (`NFKMLXToolCallFormat.functionGemma`).
- The catalog lists the pretrained (`gemma-3-{270m,1b,4b,12b,27b}-pt`) and quantization-aware
  (`gemma-3-{size}-it-qat`) releases beside the instruction-tuned ones.

#### ShieldGemma 2: image safety policies

- `NFKMLXShieldGemma2` judges an image against written safety policies through Gemma 3 4B
  (`shieldgemma-2-4b`): the release's three default policies, a chosen subset
  (`NFKMLXParameterShieldGemmaPolicies`), or a consumer's own (`NFKMLXParameterShieldGemmaCustomPolicies`).
  It returns `NFKOutputClassifications` and a structured verdict per policy, at parity with
  `ShieldGemma2ForImageClassification`.
- `NFKMLXShieldGemma2Backend.fineTune` adapts the decoder with LoRA on a consumer's own judgments;
  `backendWithDirectoryURL:decoderWeightsURL:error:` reloads the merged decoder.

#### T5Gemma 2: Gemma 3's encoder-decoder

- `NFKMLXT5Gemma2` runs T5Gemma 2 270M-270M, 1B-1B, and 4B-4B (`t5gemma-2-*`): a bidirectional Gemma 3
  encoder that reads the prompt and its images through a SigLIP tower, and a decoder whose self- and
  cross-attention are merged into one. At parity with `T5Gemma2ForConditionalGeneration`.
- `NFKMLXT5Gemma2.fineTune` adapts both stacks with LoRA under the `labels=` loss;
  `backendWithDirectoryURL:weightsURL:error:` serves the merged network.

#### Every catalog port names its value type

- The Wan, SkyReels, Krea Realtime, and Stable Fast 3D descriptors state the value type of the ports under
  InferKitMLX's own keys: the last, reference, source, and inpainting images and videos, the inpainting mask
  (a video), the local prompt, the camera trajectory (a CameraCtrl pose file's text), and the illumination
  amplitudes (JSON). Before, the type was absent, and an app that picks a control by it had none to pick.
- The input modalities of these models follow their ports, so a model that takes a source video lists video.

#### FLUX 3 Image Klein packs and streams its transformer, and its prompt upsampler reads an edit's references

- `NFKMLXFlux3` takes the precision option and packs the transformer's linear layers to 2 to 8 bits as they
  are read (`flux3WithDirectoryURL:residency:precision:quantizationBits:error:`), so the stored bfloat16 is
  never held whole. On the released transformer the 8-bit velocity reads 0.99966152 and the 4-bit 0.99806035
  against the reference packed as MLX packs, each within twice that width's own bfloat16 floor.
- Under the streamed residency the transformer streams its blocks in pass order and the text encoder streams
  its decoder layers. A streamed pass computes the held velocity exactly. The text encoder reads only the
  32 of 36 layers its conditioning reads.
- The prompt upsampler (`flux-3-image-klein-pup`, Qwen3.5 9B) rewrites an edit's prompt with its reference
  images, as diffusers' pipeline does: each reference composited on white, resized under the release's
  budget, and read through the release's vision tower, with the decoder's multimodal rotary positions.
  `NFKMLXHybridConfiguration.mropeSection` and `NFKMLXQwen3VLVisionConfiguration`'s
  `interpolatesPositionsInFloat32` and `attendsThroughFlashKernel` carry Qwen3.5's tower and rotary.
- A LoRA step on the released base transformer peaks at 13.75 GB at 512 pixels and 16.75 GB at 1024 at
  bfloat16, and at 5.02 GB and 8.33 GB over a 4-bit base.
- A training attention in bfloat16 or float16 past two query blocks takes the blocked backward and keeps its
  reference-rounding forward. A 4-bit base's adapters train in bfloat16, and a FLUX 3 Image Klein step at 1024
  pixels passed 32 GB before.
- A Qwen3.5 decoder whose recurrence layers compiled their one-position step is released with its last
  reference. Each such layer held itself through its compiled step before, so a released decoder kept
  most of its weights for the life of the process.

#### EAGLE-3 drafts for the dense decoders

- `NFKMLXEagle3Draft` reads an EAGLE-3 draft release, in the speculators layout (`Eagle3Speculator`) or
  the EAGLE layout (`midlayer.*`). The draft proposes a decoder's next tokens from that decoder's own
  hidden states: the residual stream entering three of its layers, layers 2, L/2, and L − 3 unless the
  release names them.
- `NFKMLXLanguageNet.generate(prompt:options:eagleDraft:promptCache:report:onToken:)` drafts with it.
  A greedy run is the decoder's own greedy run; a sampled run keeps the decoder's distribution.
- The draft factories detect a draft release from its `config.json`:
  `backend(directoryURL:draftDirectoryURL:)` and the `NFKModelLoadOptionDraftModel` load option, so
  Objective-C reaches it through the same keys. The release's `speculative_tokens` becomes the default
  `draftTokens`.
- `NFKMLXLanguageBackend.lastSpeculativeReport` reports the last drafted request's rounds and kept
  proposals.
- On M1 and M2 a language decoder verifies 2 to 8 drafted tokens through a quantized kernel that reads
  each 4- or 8-bit weight once for every row. MLX's own product runs a pass per row on those GPUs.
  Qwen3-14B at 8 bits verifies 4 tokens in 1.38 decode steps instead of 1.92, and EAGLE-3 with three
  proposals decodes at 1.26× to 1.57× the plain rate instead of 0.97× to 1.20×.
- `NFKMLXEagle3Draft.fineTune` trains an EAGLE-3 draft against its target with the speculators recipe:
  three unrolled proposals per sequence, scored by the forward KL to the target's own distribution, under
  Muon and AdamW. `save(to:)` writes a release that the draft factories read, and
  `network(configurationJSON:target:draftVocabulary:)` starts a new draft for a decoder.
- `NFKMLXMuon` is torch's Muon: decoupled weight decay and the AdamW-matched rate.
- A draft release that leaves out `embed_tokens` loads. The loader shared the target's embedding before
  applying the release's weights and refused the release as incomplete.
- P-EAGLE drafts: `NFKMLXEagle3Draft` reads a P-EAGLE release (`ptd_token_id` or `mask_token_id`, and
  `mask_hidden`), which proposes a round's tokens in one pass. amazon/GPT-OSS-20B-P-EAGLE drafts for
  gpt-oss-20b through the same factories.
- `NFKMLXEagle3Draft.fineTune` trains a P-EAGLE draft on `NFKMLXPEagleObjective`, speculators' parallel
  objective over conditional-on-distribution samples, with `mask_hidden` trained.
- The Gemma 4 text backend drafts with an EAGLE-3 release: `backend(directoryURL:draftDirectoryURL:)` and
  `NFKModelLoadOptionDraftModel` detect it, and the 31B runs RedHatAI's draft. A greedy run is the decoder's
  own greedy run.
- RedHatAI's Qwen3-32B EAGLE-3 draft is measured beside Qwen3-32B at 3 bits, where it decodes at 1.48× the
  plain rate on a 32 GB M1 Max.
- A language decoder's few-row verification pass reads 3-bit weights through the rows quantized kernel, as
  it does 4- and 8-bit ones. A 4-token pass on Qwen3-32B at 3 bits costs 1.59 one-token passes, 1.92 before.

#### Qwen-Image 2.1 streams its transformer's blocks and its Qwen3-VL text encoder's layers, so it fits a 32 GB Mac

- `NFKMLXQwenImageNet` streams its blocks. A streamed pass computes the held velocity bit for bit.
- `NFKMLXQwenImageGenerator` plans each stage with its layers. Where a stage does not fit on its own,
  `.automatic` and `.streamed` stage the release and hold the first layers of that stage that fit, reading
  the others from the release on every pass: the transformer's blocks on every step, and the Qwen3-VL
  decoder's layers on every prompt. `.resident` and `.staged` hold each stage whole.
- `NFKMLXQwenImageGenerator` reports `streamedLayerCount`, `streamedBytesPerPass`,
  `streamedTextEncoderLayerCount`, and `streamedTextEncoderBytesPerPass`, and a registry load that streams
  reports the streamed residency. A failed read throws at the end of the encoding or the image.
- The catalog offers the streamed residency for Qwen-Image 2.1, which fits a 32 GB Mac at an 18.38 GB peak.
#### A language decoder's biased linear layers read their weight at the matrix-vector rate on one row

- A biased `NFKLinear` inside a language decoder computes a single bfloat16 or float16 row through a
  matrix-vector kernel that accumulates in float32, adds the bias in float32, and rounds once, as torch's
  `linear` does. The two-row product it used before rounds the same way but reads the weight at less than
  half the rate. Every decode step's biased projections take it. Every other model keeps the two-row
  product: the kernel sums in another order, which moved FLUX.1's streamed-adapter parity from 0.99910 to
  0.99893. On an M1 Max release build, gpt-oss-20b's attention projections go from 12.05 ms to
  4.72 ms a token, and its decode step from 36.96 ms to 26.81 ms, 27.1 to 37.3 tokens a second.
#### Sa2VA streams its decoder's layers, so the LLaVA-1.5 7B and Qwen3-VL 4B (SAM 3) releases fit a 32 GB Mac

- `NFKMLXSa2VA` takes a residency: `backendWithDirectoryURL:residency:error:`, and the download factory and
  its asynchronous form. A Qwen-VL or LLaVA release that does not fit holds the first decoder layers that
  do and reads the others from the release on every token. A failed read throws at the end of the answer.
- `NFKMLXSa2VABackend` reports `streamedLayerCount` and `streamedBytesPerPass`, and a registry load that
  streams reports the streamed residency.
- The catalog offers the streamed residency for the Qwen-VL and LLaVA releases. LLaVA-1.5 7B fits a
  32 GB Mac at an 18.35 GB peak and Qwen3-VL 4B (SAM 3) at 18.39 GB, where each was refused, and
  Qwen2.5-VL 3B fits 24 GB at 10.18 GB.

#### FLUX.2 streams its transformer's blocks and its Qwen3 text encoder's layers, so FLUX.2 [klein] 9B fits a 32 GB Mac

- `NFKMLXFlux2TransformerNet` streams blocks from both of its stacks under one index, the double blocks
  first. A streamed pass computes the held velocity bit for bit, through the 9B KV release's reference
  cache as well, and a streamed block holds adapters as a held one does.
- `NFKMLXFlux2` plans each stage with its layers. Where a stage does not fit on its own, `.automatic` and
  `.streamed` stage the release and hold the first layers of that stage that fit, reading the others from
  the release on every pass: the transformer's blocks on every step, and the Qwen3 encoder's layers on
  every prompt. A streamed encoder runs as stored. `.resident` and `.staged` hold each stage whole.
- `NFKMLXFlux2` reports `streamedLayerCount`, `streamedBytesPerPass`, `streamedTextEncoderLayerCount`, and
  `streamedTextEncoderBytesPerPass`, and a registry load that streams reports the streamed residency. A
  failed read throws at the end of the encoding or the image.
- The catalog offers the streamed residency for every FLUX.2 [klein] release. klein 9B, base 9B, and 9B KV
  fit a 32 GB Mac at an 18.26 GB peak, and klein 4B and base 4B fit 24 GB at 10.23 GB.

#### FLUX.2's text encoder loads only the layers its conditioning reads

- The conditioning reads the Qwen3 encoder's states after layers 9, 18, and 27 of 36. `NFKMLXFlux2` builds
  the encoder 27 layers deep with no output projection and leaves the other 9 layers and `lm_head` in the
  release. The encoding is bit for bit the whole encoder's, and every encode runs a quarter fewer layers.
- The residency plan and the catalog weigh the encoder stage by what the load reads. `measure.py` records
  each directory's output-projection bytes. klein 9B's encoder stage drops from 16.39 GB to 11.67 GB and
  its resident peak from 43.15 GB to 38.43 GB.

#### Qwen3-VL calls tools

- `NFKMLXVisionChatBackend` takes `NFKParameterTools` and `NFKMLXGenerationParameterKey.toolCallFormat` where
  the release's chat template renders tools (Qwen3-VL's). The declarations render into that template beside
  the request's images, a lone prompt that offers tools renders as one user turn, and an assistant turn's
  `tool_calls` and the `tool` answers render back as the template's `<tool_call>` and `<tool_response>`.
- The backend writes the Hermes calls under `NFKOutputToolCalls`, the turn to append under
  `NFKOutputAssistantMessage`, and `tool_calls` under `NFKOutputFinishReason`. A tool request stops at the
  generation config's ids, and `tokenCount` counts the declarations. Kept conversations and image digests work
  in a tool conversation. SmolVLM2, whose template renders no tools, declares neither tool key.
- The four Qwen3-VL catalog entries declare the tool options and outputs.

#### Mistral Small 3 calls tools

- Mistral Small 3 (2501)'s chat template renders no tools, and its tools are encoded by `mistral_common`'s v7
  instruct tokenizer. `NFKMLXLanguageBackend` renders a tool request on that release through
  `NFKMLXToolCalling.mistralToolTemplate`, written to the v7 encoding: the declarations in `[AVAILABLE_TOOLS]`
  before the last run of user turns, calls after `[TOOL_CALLS]`, and answers in `[TOOL_RESULTS]` under the
  call's id. A call id becomes the last nine letters and digits of its own, the id shape the release reads.
  The rendered text, and the ids the release's tokenizer reads it as, match `mistral_common`'s.
- The calls come back through `NFKMLXToolCallFormat.mistral` under `NFKOutputToolCalls`, with the turn to
  append under `NFKOutputAssistantMessage` and `tool_calls` under `NFKOutputFinishReason`.
- `NFKMLXLanguageBackend` declares `NFKParameterTools`, `NFKMLXGenerationParameterKey.toolCallFormat`,
  `NFKOutputToolCalls`, and `NFKOutputAssistantMessage` only where its release's template renders tools, or
  has no release template. Qwen1.5-MoE-A2.7B, Mixtral 8x7B Instruct v0.1, and SmolLM2 135M Instruct (GGUF)
  render none, so their backends and catalog entries no longer offer tools.

#### Pixtral 12B calls tools

- Pixtral 12B's chat template renders no tools, and its tools are encoded by `mistral_common`'s v3 instruct
  tokenizer. `NFKMLXVisionChatBackend` renders a tool request on that release through
  `NFKMLXToolCalling.mistralV3ToolTemplate`, written to the v3 encoding: the system turns joined before the last
  run of user turns, the declarations in `[AVAILABLE_TOOLS]` before that run, calls after `[TOOL_CALLS]`, and each
  answer in `[TOOL_RESULTS]` as `{"content", "call_id"}`. A picture keeps its place in its turn. The rendered
  text, and the ids the release's tokenizer reads it as, match `mistral_common`'s.
- The calls come back through `NFKMLXToolCallFormat.mistral` under `NFKOutputToolCalls`, with the turn to append
  under `NFKOutputAssistantMessage` and `tool_calls` under `NFKOutputFinishReason`. The catalog entry declares the
  tool options and outputs.
- A Pixtral conversation ends each assistant turn with `</s>`, which the release's template writes through
  `eos_token`.
- A Pixtral 12B built from its release renders conversations. The release keeps its chat template only in
  `chat_template.json`, which the template reader now reads after `chat_template.jinja` and
  `tokenizer_config.json`, and which the download now fetches. Before, every conversation was refused for a
  missing template.

#### Phi-4-multimodal calls tools

- `NFKMLXPhi4MMBackend` takes `NFKParameterTools` and `NFKMLXGenerationParameterKey.toolCallFormat`. The
  declarations render as the system turn's `tools` string, `json.dumps` of the function objects, in the
  release template's `<|tool|>…<|/tool|>` block; a conversation without a system turn opens with the model
  card's. An assistant turn's calls render as `<|tool_call|>[…]<|/tool_call|>` and a tool's answer as a
  `<|tool_response|>` turn.
- The backend writes the calls under `NFKOutputToolCalls`, the turn to append under
  `NFKOutputAssistantMessage`, and `NFKOutputFinishReason`. A run stops at the generation config's ids, and
  `tokenCount` counts the declarations. Pictures, clips, and kept conversations work in a tool conversation.
- `NFKMLXToolCallFormat.phi` reads Phi-4-mini's call syntax: a JSON list of `{"name", "arguments"}` between
  `<|tool_call|>` and `<|/tool_call|>`, a call wrapped as `{"type": "function", …}`, and a `functools[…]`
  list. The catalog entry declares the tool options and outputs, and every language entry's tool-call
  format option lists `phi`.

#### The reference arithmetic's kernels take an input of fewer than eight values

- MLX binds a custom-kernel input of fewer than eight values in the constant address space. The reference
  arithmetic's GELU, softmax, half-precision softmax, window pooling, layer norm, last-axis sum, Mamba-2 chunk
  scan, and gated-delta kernels bound their inputs as device memory and failed to compile on such an input. A
  mixture router's 4-wide softmax during a single-token decode was one. Each kernel now takes the address space
  of its input.

#### FLUX.1 streams its transformer's blocks

- `NFKMLXFluxTransformerNet` streams blocks from both of its stacks under one index: the double blocks first,
  then the single blocks. A pass that streams computes the held velocity bit for bit, with or without a
  ControlNet's residuals.
- `NFKMLXFlux` and `NFKMLXFluxControlNetGenerator` plan the transformer stage with the blocks as its layers.
  Where the transformer and the autoencoder do not fit together, `.automatic` and `.streamed` hold the first
  blocks that fit and read the others from the release on every step. `.resident`, `.staged`, and `.paged`
  hold the transformer whole, as before. The ControlNet generator holds the ControlNet beside the base and
  streams the base's blocks.
- Both report `streamedLayerCount` and `streamedBytesPerPass`, and a registry load with streamed blocks
  reports the streamed residency. A failed block read throws at the end of the image.
- A streamed block holds adapters as a held one does (see below).
- The catalog offers the streamed residency for `flux.1-schnell`, `flux.1-dev`, and `flux.1-controlnet`. The
  transformer stage's layer facts wait on a measurement of the gated releases, so the memory tiers are
  unchanged.

#### FLUX.1 streams T5-XXL's blocks, and loads T5-XXL at bfloat16 on request

- `NFKMLXT5EncoderNet`, the encoder-only T5 that FLUX.1, SD3, LTX-Video, and Wan share, streams its blocks
  through `NFKMLXLayerStream`. A plain T5 holds block 0, whose relative-position table gives every block its
  bias; umT5 streams any block. A streamed encoding computes the held one bit for bit, reads nothing ahead
  between encodings, and reports a failed block read through `verifyStream()` on `NFKMLXT5Encoder` and
  `NFKMLXFluxTextEncoder`.
- `NFKMLXFlux` and `NFKMLXFluxControlNetGenerator` plan the text-encoder stage with T5-XXL's blocks as its
  layers. Where CLIP-L and T5-XXL do not fit together, `.automatic` and `.streamed` hold T5-XXL's block 0 and
  the blocks after it that fit, and read the others from the release on every prompt. The two stages load in
  turn, and each stage's stream holds what the budget leaves beside that stage alone. On a 32 GB Mac the plan
  holds blocks 0 to 19 at float32 and reads blocks 20 to 23, 3.09 GB, per prompt. Both report
  `streamedTextEncoderLayerCount` and `streamedTextEncoderBytesPerPass`, and a registry load with streamed T5
  blocks reports the streamed residency.
- T5-XXL runs at float32 by default. `fluxWithDirectoryURL:residency:bfloat16TextEncoder:error:` and
  `generatorWithDirectoryURL:controlNetDirectoryURL:residency:bfloat16TextEncoder:error:` load it at
  bfloat16, and `encodesInFloat32` reports the choice. The catalog does not offer the bfloat16 text encoder
  until its FLUX.1 bfloat16 parity record (`flux_t5_xxl_bf16` / `flux_t5_xxl_f32`) passes.
- The catalog names `text_encoder_2` as a streamed directory of the three FLUX.1 entries, with block 0 held
  (`NFKMLXLoadProfile.heldLayerCounts`). Its layer facts wait on a measurement of the gated releases, so the
  memory tiers are unchanged.

#### Wan streams umT5's blocks, so Wan 2.1 T2V 1.3B and 14B and Wan 2.2 TI2V 5B fit a 32 GB Mac

- `NFKMLXWanVideoGenerator` plans umT5's stage with its blocks after block 0 as its layers. Where umT5 does not
  fit whole, `.automatic` and `.streamed` run it at bfloat16, hold block 0, the embedding, and the blocks that
  fit, and read the others from the release on every encoding. A streamed encoding computes the held one bit for
  bit, and a failed block read throws from the call that encoded. `streamedTextEncoderLayerCount` and
  `streamedTextEncoderBytesPerPass` report the stream. The A14B releases share the loader. A registry load
  whose umT5 or transformer streams reports the streamed residency.
- The catalog lists the streamed residency for Wan 2.1 T2V 1.3B and 14B and Wan 2.2 TI2V 5B, and names umT5
  as a streamed stage of every Wan release with its block 0 held. The three releases move from refused at
  32 GB to streamed, and Wan 2.2 T2V A14B and I2V A14B fit 16 GB and 24 GB streamed.

#### Z-Image streams its transformer's main layers, so Z-Image and Z-Image-Turbo fit a 32 GB Mac

- The Z-Image transformer streams its 30 main layers the way the SD3 transformer streams its blocks; the
  refiners stay held. Under `.automatic` and `.streamed`, `NFKMLXZImageGenerator` holds the first main
  layers that fit beside the autoencoder and reads the others from the release on every pass. A guided
  step runs its two predictions through each layer while it is held, so one read serves both.
  `.resident`, `.staged`, and `.paged` hold the transformer whole, as before.
- `NFKMLXZImageGenerator` reports `streamedLayerCount` and `streamedBytesPerPass`, and a failed read fails
  the image.
- The catalog's `z-image` and `z-image-base` entries offer the streamed residency. With their measured load
  overhead counted, the 32 GB tier holds both streamed, where it refused them staged before.

#### FLUX.1, Z-Image, and SD3 hold adapters beside streamed blocks

- A held adapter's detours stay resident while a streamed block's own weights are read in their turn. The
  adapted layer's base product runs on the weights the stream installs, with the base layer's own rounding,
  and a block between its turns holds no weights through its base layers either. A detour beside a streamed
  block takes its shape and type from the weight the stream installs.
- A streamed transformer with held adapters computes the held transformer's values bit for bit at every
  strength, a request's `NFKParameterAdapterStrengths` and 0 included. Adapters held before the blocks stream
  compute the same values.
- `NFKMLXFlux`, `NFKMLXZImageGenerator`, and `NFKMLXSD3Generator` count the detours beside the transformer
  when they plan it, so a load with adapters streams the blocks the detours leave no room for. A quantized
  layer of a streamed block refuses an adapter; none of the three streams a quantized transformer.

#### Gemma 4 classifies pictures and recordings with a trained probe

- `NFKMLXGemma4MultimodalBackend` encodes pictures and recordings for `NFKMLXEmbeddingProbe`
  (`imageEmbeddings(for:)`, `audioEmbeddings(for:)`, `embeddingDimensions`) and wraps a trained or saved probe
  as a backend (`imageProbeBackend`, `audioProbeBackend`, and `imageProbeBackendWithProbeURL:labels:error:` /
  `audioProbeBackendWithProbeURL:labels:error:` from Objective-C).
- `NFKMLXEmbeddingProbeBackend` reads the input its embedder names, `NFKInputAudio` for a recording probe.
- The synchronous `gemmaMultimodalBackend…` factories return `NFKMLXGemma4MultimodalBackend`.

#### Gemma 4 decoders run at a looped depth

- `NFKMLXGemmaNet` and `NFKMLXGemma4UnifiedNet` take `setLoopedDepth(_:)`: a core of whole layer-pattern periods,
  ending before the layers that share earlier keys and values, runs several passes a token, with per-loop or
  last-loop caching. One pass is the stock decoder bit for bit. No Gemma 4 release is trained looped, so a
  looped run is unmeasured against a reference.
- The Gemma 4 text and multimodal backends read the loop request keys (`NFKMLXGenerationParameterKey.loopCount`,
  `loopCore`, `loopCacheMode`, `loopExtrapolation`, `loopExtrapolationReference`) for one run and list them in
  `supportedParameterKeys` where they run them (a text backend with a cache). Gemma 4 has no
  looped core of its own, so a request for more than one pass names one under `loopCore`. A kept conversation
  continues only at the depth it was computed at.
- A Gemma 4 drafter refuses a looped decoder, and a drafted request with loop keys is refused unless it sets
  `draftTokens` to 0.

#### Gemma 4 drafts with its MTP drafters

- `NFKMLXGemmaLanguage.backend(directoryURL:draftDirectoryURL:...)` takes a `gemma-4-*-it-assistant` release as
  the draft: the multi-token-prediction drafter (`NFKMLXGemma4AssistantNet`) reads the release's hidden state and
  two of its layers' keys and values, proposes tokens a round, and the release verifies them in one pass. At temperature 0 the reply is the release's greedy reply.
- The release verifies a round through its key-value cache and rolls back the rejected proposals. The E2B with
  its drafter decodes code at 1.91× its plain rate and a story at 1.05× at 6 proposals a round, and the story at
  1.34× at 2 a round.
- The drafter is held at the release's precision; `draftBits` quantizes a draft release only. At 4 bits the E2B
  drafter kept 1.6% of its proposals where float32 keeps 12%.
- A release drafter proposes 3 tokens a round by default (`NFKMLXGemmaBackend.defaultDraftTokens`), which matched
  the release's 6 on code and outran it on prose. `releaseDraftTokens` reads the release's own count, and
  `NFKMLXGenerationParameterKey.draftTokens` still sets a request's.

#### Gemma 4 answers about a video

- `gemma4-multimodal` reads a video under `NFKInputVideo` on every size: `NFKParameterVideoFrameCount` evenly
  spaced frames (32 by default, as the releases sample), each through the release's vision path at 70 soft
  tokens, behind its `MM:SS` timestamp in the first user turn (`NFKMLXGemma4Video`).

#### Gemma 4 12B, 26B-A4B, and 31B answer about pictures, and the 12B about recordings

- `gemma4-multimodal` builds over the 12B unified release, which `gemmaMultimodalBackend` refused before. Its
  pictures pass through the release's block embedder (`NFKMLXGemma4UnifiedVisionEmbedder`) and its recordings
  through 640-sample frames (`NFKMLXGemma4UnifiedAudio`), 25 soft tokens a second.
- The 12B, 26B-A4B, and 31B decoders attend over a picture's soft tokens in both directions, as their
  `use_bidirectional_attention` states (`NFKMLXGemmaConfiguration.mediaAttention`): the 26B-A4B and the 31B on
  their sliding layers, the 12B on every layer. A prompt prefill keeps each picture in one pass, and a
  conversation resumes before a picture, never inside one.
- The catalog's `gemma4-multimodal` entry lists the 12B, 26B-A4B, and 31B.

#### The Gemma 4 image and audio backend calls tools

- `gemma4-multimodal` reads `NFKParameterTools` and `NFKMLXGenerationParameterKey.toolCallFormat`, as
  `NFKMLXGemmaBackend` does. The release's chat template writes the declarations and the tool exchange, the
  pictures still open their turn, and a call comes back under `NFKOutputToolCalls` with the turn under
  `NFKOutputAssistantMessage`. A release without a chat template refuses a tool request.
- The catalog's `gemma4-multimodal` entry lists the tool options and outputs.

#### Gemma 4 thinks before it answers when a request asks for it

- `NFKMLXGemmaBackend` and the image and audio backend (`gemma4-multimodal`) read `NFKParameterReasoningEffort`
  on a conversation. Moderate and deep turn the release's thinking on through its chat template's
  `enable_thinking`, light turns it off, and a request without the key renders as before. Both backends
  refused the key before. MedGemma 2 takes it through the same backends.
- The reply's thinking channel comes back under `NFKOutputReasoning`, `NFKOutputText` holds the answer alone,
  and `NFKOutputUsage` reports the channel's tokens. A tool request keeps the turn's thinking in
  `NFKOutputAssistantMessage`, which the release's template renders back until the next user turn.
- `NFKMLXReasoningFormat.gemmaChannels` is Gemma 4's `<|channel>thought` … `<channel|>` format, and
  `NFKMLXReasoningFormat.detected(inChatTemplate:)` reads it from a Gemma 4 template.
- The catalog's Gemma 4 and MedGemma 2 entries list the reasoning effort and the reasoning output.

#### The shared audio and video reads take what a consumer hands them

- Every audio backend reads any file Core Audio decodes: WAV at 24 or 32 bits and in floating point, RF64,
  AIFF, CAF, FLAC, MP3, and AAC in an MPEG-4 container. The read took 16-bit PCM WAV alone and refused every
  other file as an unsupported input. A 16-bit PCM WAV reads sample for sample as before.
- A file that holds no samples is refused as an unsupported input.
- `NFKMLXVideoFile.read` returns each frame as a player shows it. A clip recorded in portrait is stored
  sideways with a display transform, and the read returned the stored orientation, so every clip backend
  ran on a sideways picture and wrote one back.
- `NFKMLXVideoFile.read` throws for a clip that holds more than `frameLimit` frames (900 by default, and
  `NFKMLXVideoConfiguration.frameLimit` for a clip backend). It returned the first `frameLimit` frames with
  no sign that the clip went on. `truncating: true` reads the prefix, which is what the V-JEPA 2 backend does.
- A clip whose track states no nominal frame rate reads at the mean rate of its frames' presentation times.
  It read as 30 frames per second.
- Demucs, HT Demucs (`htdemucs`, `htdemucs_6s`, `htdemucs_ft`), and All-In-One's mixture path separate a
  stereo file from its own two channels. They read the file's mono mix into both channels, so every stem
  came back with identical left and right. A mono file still drives both channels, and a file with more
  than two channels is read by its first two, as Demucs's `convert_audio_channels` converts.
- Apollo and DAC return as many channels as the file holds, each restored or coded on its own, as their
  references fold channels into the batch. They returned the mono mix of a stereo file.
- GTCRN, the speech denoiser, Demucs, and Conv-TasNet resample a clip to the rate the model is trained at
  (16 kHz, 16 kHz, 44.1 kHz, and 16 kHz) and return the result at that rate. They ran a clip at any other
  rate as if it were at the model's: GTCRN labeled the result 16 kHz, so a 48 kHz clip came back three
  times as long. `NFKMLXDemucsConfiguration.sampleRate` and `NFKMLXConvTasNetConfiguration.sampleRate`
  state the rate.
- A Whisper backend built through a weights or download factory resamples a clip to 16 kHz. It computed
  the log-mel at the file's own rate. The catalog and registry builds already resampled.

#### Image models prepare a picture as their references do

- RT-DETR, RF-DETR and its segmentation, Table Transformer, YOLO, SimpleBaseline, ViTPose, RetinaFace, CLIP,
  and SigLIP 2 read a transparent pixel's stored color, as their references' loaders do. They read black.
  `NFKMLXImageBridge.rgbTensor(from:opaque:…)` is the opt-in read; the bridge's other reads are unchanged.
- RT-DETR, Table Transformer, and SigLIP 2 resize with antialiasing through
  `NFKMLXResample.resizeAntialiased`, as their processors do. RF-DETR keeps the `rfdetr` package's
  non-antialiased resize, which its checkpoints train with.
- CLIP resizes the shortest side with bicubic filtering and crops the center square. It squashed the
  picture to a square with nearest-neighbor sampling.
- RF-DETR names each detection's class, from the caller's labels, the release's `config.json`, or
  `NFKMLXRFDetr.cocoLabels` (indexed by COCO category id). RF-DETR segmentation returns each object's mask
  at the image's size under `NFKMLXRFDetrSegmentationOutputKey.objectMasks`, `NFKMLXMaskedDetection` pairs a
  mask with its detection, and `NFKOutputMask` is their union. A detection whose mask is empty is dropped.
- Image restorers and upscalers keep the input's alpha and process a transparent pixel with its stored
  color. Real-ESRGAN, SwinIR, HAT, and LaMa pad an odd-sized image as their references do and return it at
  its own size. SwinIR and NAFNet releases each report their own name, and NAFNet pools over the
  reference's local window.
- Depth Anything 3 sizes its input as the reference does (longest side 504, then a multiple of 14), runs a
  non-square image with a resampled position embedding, and draws the nearest depth brightest.
- MODNet, RVM, U2-Net, BiRefNet, ISNet, SAM, SegFormer, DeepLab, and BiSeNet resize and normalize as their
  reference preprocessing does, and return a matte or mask at the input's size. A matting hint of another
  size is resampled to the plate.
- The ECCV16, SIGGRAPH-17, and DDColor colorizers resize as their references do. SIGGRAPH-17 runs a size
  its downsampling does not divide and averages hints down to its grid by area.
- CodeFormer skips faces whose eyes are closer together than the reference's threshold, detects on a copy
  scaled to 640, and fills outside the photo with the reference's gray. AdaIN resizes the shorter side to
  512, and its registry build refuses a release without the encoder file. The catalog row lists the
  encoder, `vgg_normalised.pth`, so a catalog download fetches it beside the decoder and the build
  finds it in the same cache.

#### Vision-language models follow their release processors

- Qwen3-VL and Sa2VA-Qwen round a picture's sides half to even, as Python does: 1280 × 720 reads at
  1280 × 704 at factor 32. They read 736 × 1280. An image with alpha reads composited onto white, and the
  Qwen3-VL reranker positions each image by its own grid. It positioned both by the first image's grid.
- Sa2VA returns its mask at the image's size, resizing the logits before the threshold, resizes a Qwen-VL
  picture as `process_vision_info` does, and generates up to 2048 tokens by default (was 256).
- SmolVLM2 splits a picture into the reference's tile grid. A 1999 × 1000 picture took 3 × 4 tiles where the
  reference takes 2 × 4.
- Gemma 3, Gemma 3n, and Florence-2 resize a picture with their release processors' antialiased filters and
  keep the stored color under alpha. Florence-2 returns `<OCR_WITH_REGION>` text as quadrilateral detections.
- Gemma 3n and Gemma 4 read the first 30 seconds of a clip. Gemma 3n follows the release's chat layout and
  refuses audio it cannot decode. Gemma 3n and Phi-4 refuse a clip shorter than one frame, where Phi-4
  trapped and Gemma 3n read past the clip's end.
- Phi-4-multimodal reads a clip at its true speed: a rate other than 8 kHz or a whole multiple of 16 kHz is
  resampled to 16 kHz. Its processor's whole-number decimation read 44.1 kHz as 22.05 kHz, and 22.05, 24,
  and 11.025 kHz unchanged.

#### Language models render prompts and stops as their releases do

- A chat template passed in `NFKMLXParameterChatTemplate` renders with the release's `bos_token` and
  `eos_token`. It takes a Jinja template, `chatml`, or `none`, and refuses any other value. A Jinja template
  that does not render fails the request; the language backend fell back to ChatML.
- A raw prompt carries the begin marker exactly when the release's tokenizer writes one, read from
  `tokenizer.json`'s post-processor or a GGUF's `add_bos_token`.
- A reply to a prompt that opened `<think>` is reasoning until the model closes it. An unclosed block came
  back as the answer.
- A GGUF's `rope_freqs.weight` (Llama 3.1 and 3.2) is applied, and a rotary scaling the reader does not
  reproduce is refused.
- Gemma ends a raw prompt on `<turn|>` and on the generation config's ids, as it ends a chat.
- Codestral-Mamba writes a message list in its v3 instruct format. Nemotron Nano 2 and Nemotron 3 Nano
  render a chat through the release template and return the reasoning under `NFKOutputReasoning`.
- EmbeddingGemma reads at most 2048 tokens. Chronos-Bolt reads a NaN as a missing observation; one NaN made
  every forecast NaN.

#### Speech recognition and synthesis read and write as their references do

- Whisper's factories and `NFKMLXWhisperProvider` transcribe the whole recording in the language Whisper
  detects, unless `NFKParameterSourceLanguage` names one, and write it under `NFKOutputLanguage`. They read
  the first 30 seconds in English, at most 64 tokens. A backend built directly from a network reads one
  window and writes `NFKOutputFinishReason`.
- A Nemotron ASR live unit that sets `NFKMLXNemotronASRParameterKey.endOfStream` transcribes the audio after
  the last whole chunk, so the stream's tokens equal the clip's.
- Canary reads a recording of 40 seconds or more in overlapping chunks and merges their transcripts, as
  NeMo's `transcribe` does. MuScriptor pads the last chunk to five seconds.
- Kokoro speaks a phoneme string longer than 510 phonemes in pieces cut after sentence, clause, or phrase
  marks. A multilingual Chatterbox build reads the text's language under
  `NFKMLXChatterboxParameterKey.language`.
- A speech backend resamples its speech to a requested `NFKParameterSampleRate`; Kokoro, Chatterbox, the
  FastSpeech2 voice, and `NFKMLXTTS` generate at their own rate. The rate relabeled the file.
- The FastSpeech2 voice builds from its release directory alone through
  `NFKMLXFastSpeech2.voiceBackend(directoryURL:)`: it reads a prompt of the release's ARPAbet symbols, or text
  through a `g2p.safetensors` beside the release, and closes each sequence with the end-of-sequence id. The
  registry required that file, which the release does not include.
- Voxtral replies run to 500 tokens by default (was 200), Granite Speech to 200, and both write
  `NFKOutputFinishReason`. Granite Speech's prompt carries the date and newlines its chat template writes.

#### Audio enhancement, separation, and codecs follow their references

- The shared STFT extends a clip shorter than its reflection with zeros, so GTCRN, MP-SENet, SGMSE+, and
  StoRM take a clip of any length and return it at its own length.
- Demucs, HT Demucs, and All-In-One's mixture path separate a track as the reference's `separate` does:
  standardized, in overlapping segments under a triangular weight. HT Demucs ran a long track as one pass.
  `NFKMLXDemucsConfiguration.segmentSamples` sets the segment.
- VoiceRestore restores a clip past 2,000 mel frames in overlapping 5 s windows, as `inference_long.py`
  does. Resemble Enhance returns a clip at its input level and enhances a long clip in 30 s chunks that
  overlap by 1 s.
- MossFormer2 SE takes a clip shorter than one window, and CMGAN enhances a silent clip to silence where it
  returned NaN.
- Silero VAD builds spans as `get_speech_timestamps` does, with an exit threshold, minimum speech and
  silence durations, and padding, each an `NFKMLXSileroVADConfiguration` option. A request sets each under
  `NFKMLXVoiceActivityParameterKey.exitThreshold`, `.minimumSpeechSeconds`, `.minimumSilenceSeconds`, and
  `.speechPadSeconds`, and the catalog lists them as Silero VAD's options.
- `NFKMLXDemucsParameterKey.shifts` sets the random time shifts Demucs, HT Demucs, and All-In-One's
  separator average, as the reference's `--shifts` does. The default, 0, runs the network once, so a
  separation repeats.
- `NFKMLXVoiceRestoreParameterKey.normalizesPeak` scales VoiceRestore's output to a peak of 1, as
  `inference_long.py` writes it. The default keeps the restoration's level.
- DAC, SNAC, and Mimi return a reconstruction at the input's length.

#### Image generators sample at their releases' settings

- Marigold depth samples the velocity its release predicts, conditions on the encoded empty prompt from a
  release directory (`+backendWithDirectoryURL:error:`), resizes the longer side to 768, and returns the
  decoded channels' mean at the input's size.
- The Stable Diffusion ×4 upscaler samples velocity over its release's schedule, noises the low-resolution
  image to its noise level, and from a release directory reads `NFKInputPrompt` and
  `NFKInputNegativePrompt` at guidance 9 and 75 steps.
- Stable Diffusion text-to-image inpaints with a source image and `NFKInputMask`. An inpainting mask of
  another size is resized to the image. A Stable Diffusion, LCM, or SDXL size the UNet does not divide runs
  at that size, and an MLX error during a run throws `NFKMLXError.runtimeFailure`.
- `NFKParameterStrength` runs `int(steps · strength)` steps, as diffusers does.
  `NFKDiffusionConfiguration.strength` is a `Double`.
- FLUX.1 floors a side to a multiple of 16, and [dev] defaults to 28 steps under its resolution-dependent
  shift. FLUX.2 [klein] reduces a large reference to 1024 × 1024 in area, center-crops it to a multiple of
  16, and draws at the first reference's size when no size is requested.
- Defaults follow each release, on the catalog and the load-option paths alike: FLUX.2 [klein] distilled 4
  steps at guidance 1 and base 50 at 4; Z-Image base 50 at 4; SD3.5 Medium 40 at 4.5; SD3.5 Large guidance
  3.5; SD3.5 Large Turbo 4 at 0; LCM Dreamshaper v7 768 pixels.
- Stable Diffusion 3 and its ControlNet refuse an image larger than the position table by name.
- Z-Image follows diffusers 0.42.1's `ZImagePipeline`: the schedule shifts `linspace(1, 1/steps, steps)`, so
  every step evaluates the transformer, and guidance applies above a scale of 0. Z-Image-Turbo defaults to 8
  steps, the same eight evaluations at the same sigmas its card's 9 steps made under the ramp to sigma 0.
  `NFKMLXFlowMatchConfiguration.rampEndsAtZero` is removed; `.zImage` and `.zImageTurbo` set
  `rampEndsAtStepFraction`.
- The model catalog downloads Marigold depth and the Stable Diffusion ×4 upscaler as release directories, so
  a catalog load reaches `+backendWithDirectoryURL:error:` and `+backendWithDirectoryURL:noiseLevel:error:`,
  which read the release's text encoder and tokenizer.
- The ×4 upscaler's `+backendWithDirectoryURL:noiseLevel:residency:textEncoderPrecision:error:`, and the
  `NFKModelLoadOptionResidency` and `NFKModelLoadOptionPrecision` load options, hold its text encoder
  loaded between requests or load it for each request's prompts. `automatic` keeps it where both stages
  fit, so a 32 GB Mac stages it. `NFKModelPrecisionBFloat16` loads the text encoder at bfloat16.

#### Video models take requests as their references do

- Video files are written with BT.709 color tags, so saturated colors survive a write and read at small
  sizes. A variable-rate clip keeps its own frame times, and a long source is read only where a model needs
  it: named frames, the last frames, or its count and rate.
- Wan 2.2 TI2V-5B and A14B requests default to each release's steps, guidance, length, and size (TI2V-5B
  121 frames at 1280 × 704; T2V-A14B 40 steps, guidance 4 and 3; I2V-A14B 40 steps at 3.5), and an
  image-to-video request with no size takes the image's shape.
- SkyReels V2 crops its start image to the clip's shape and turns a portrait image to 544 × 960. Extending a
  video defaults to overlap 17 and prefix noise 20.
- The LTX-2.5 and LTX-2.3 distilled rows state their unguided sampling. The catalog offered the guided
  options, so a caller sending them ran four passes per step.
- Wan S2V, SkyReels V3 avatar, and Wan Dancer clips carry their driving speech or music, and the speech
  models resample it to 16 kHz.
- RIFE, RIFE v4, and RAFT refuse a missing or mismatched frame pair, Cosmos refuses a shape it cannot code
  whole, Wan Dancer refuses music too short to plan, and Wan Animate refuses a reference under 16 pixels.
  Each crashed the process.
- V-JEPA 2 reads a clip's first frames and resizes with antialiasing, as the reference processor does.

#### Grounding DINO detects what a list of phrases names

- `NFKMLXGroundingDINO` (`@objc`; `grounding-dino-tiny`, `grounding-dino-base`) ports IDEA Research's
  open-vocabulary detector: a Swin backbone, a BERT text tower, a fusion encoder, and a two-stage decoder.
  A request carries `NFKInputImage` and phrases under `NFKInputPrompt`; the boxes above
  `NFKMLXGroundingDINOParameterKey.boxThreshold` arrive under `NFKOutputDetections`, labeled by phrase,
  as the zero-shot pipeline returns them. In `NFKMLXHalfPrecision.arithmetic = .reference` every recorded seam of
  both releases sits within the reference's widest summation-order rerun, and the port reproduces the rerun
  that sums as MLX does bit for bit. The labels' logits and boxes reach cosines 0.9999999944 (tiny) and
  0.9999999985 (base) against the reference. In the default fast arithmetic they reach 0.99999995 and
  0.99999999, and the detections match the pipeline's labels and pixel boxes.
- The reference arithmetic gains torch's float32 group norm (`NFKReferenceGroupNorm`), torch 2.13's fused
  layer-norm moments, and Sleef's `sinf`, `cosf`, `logf`, and `powf` with torch's `sigmoid`, each matching
  torch 2.14's CPU kernels.
- The factories read a release directory (`backendWithDirectoryURL:error:`) or download either release
  (`backendWithVariant:repo:revision:cacheDirectoryURL:error:` and its asynchronous peer). A family judge
  reads other `grounding-dino` repositories and refuses the configurations the network does not build.
- Fine-tuning follows transformers' current objective, with the paper's optimizer groups:
  `model(directoryURL:weightsURL:)`, `fineTune`, then `save(to:)`, which
  `backendWithDirectoryURL:weightsURL:error:` loads. `NFKMLXGroundingDINONet` and
  `NFKMLXGroundingDINOObjective` are public for a training loop of one's own.

#### Grounded segmentation turns phrases into MIDI-3D's label map

- `NFKMLXGroundedSegmentation` (`@objc`; `grounded-sam`, `grounded-sam-base`) runs MIDI-3D's
  `grounding_sam.py`: Grounding DINO boxes each phrase, SAM ViT-B segments each box, each mask is refined to
  its largest polygon, and the detections paint a palette label map. The backend reads `NFKInputImage` and
  phrases under `NFKInputPrompt` and returns the map under `NFKOutputMask` and the detections under
  `NFKOutputDetections`. On MIDI-3D's example scene the label map matches the reference pipeline's in every
  pixel.
- `NFKMLXMIDI3DBackend.segmentation` and `backendWithDirectoryURL:residency:segmentation:error:` let MIDI-3D
  take phrases under `NFKInputPrompt` in place of a label map.
- SAM reads the transformers releases (`facebook/sam-vit-base`, `-large`, `-huge`).
- SAM's image encoder and neck normalize with ε = 1e-6, as both references do; they used MLXNN's 1e-5.
  `NFKMLXSAMConfiguration.decoderNormEpsilon` gives the two-way transformer its reference's value: 1e-5 for
  `segment-anything`, 1e-6 for transformers. The encoder now matches `segment-anything` at cosine
  0.999999999999 (ViT-B), where it stood at 0.9999986, and the selected mask at 0.999999999999, where it stood
  at 0.99995. ViT-L and ViT-H reach 0.999999999998 at the encoder.

#### MedGemma 2 runs through the Gemma 4 backends, and a clip follows its turn's text

- MedGemma 2 E4B and 26B-A4B (`medgemma-2-e4b-it`, `medgemma-2-26b-a4b-it`, and a `medgemma-2-e4b-it` variant of
  `gemma4-multimodal`) are Gemma 4 post-trained on medical data, under the Health AI Developer Foundations terms.
  Their releases load through `NFKMLXGemmaLanguage`, and a download reads the measured commits.
- The E4B answers a picture at its release's 1120-token budget, a question, and a clip at reference parity
  against the release's own processor and `Gemma4ForConditionalGeneration`: logits 0.999999996, argmax 16/16,
  and the greedy reply token for token.
- The 26B-A4B, cut to its first six layers, matches the reference at float32 to 0.9999999999973 and reads
  0.074 of the bf16 floor at worst, routed as the reference routed.
- The 26B-A4B answers a picture at its release's 1120-token budget at reference parity on that cut: picture
  soft tokens 0.99999999998, logits 0.99999999993, argmax 16/16, and the 8-token greedy reply token for token.
- `NFKMLXGemmaLanguage` reads a full-attention key-value head count from `per_layer_config`, where the
  MedGemma 2 26B-A4B release states it. It read only the head width there and refused that release.
- `NFKMLXGemma4MultimodalBackend` places a clip after the text of the first user turn, where the Gemma 4 and
  MedGemma 2 cards place audio. It placed the clip before the text.
- The unified decoder's reader (`NFKMLXGemmaLanguage.unifiedConfiguration(fromHuggingFace:)`) reads the
  full-attention head width and key-value head count from `per_layer_config` as the E-series reader does.
- The MedGemma 2 E4B's and 26B-A4B's load overheads are measured, 1.58 GB and 2.95 GB, where both read the
  `gemma4` family's 7.82 GB. The E4B now streams on a 24 GB Mac and the 26B-A4B pages on a 32 GB one.

#### Gemma 4 reads several pictures at a chosen token budget, and its vision tower masks padding

- `NFKMLXGemma4MultimodalBackend` takes further pictures under `NFKInputImages`. Each opens the user turn whose
  `NFKMessageMetadataKey` `imageCount` names it, or the first user turn, and a kept conversation resumes inside
  the picture that holds its first new position.
- `NFKMLXGenerationParameterKey.imageTokenBudget` sets the most soft tokens each picture takes: 70, 140, 280,
  560, or 1120, as the released processor accepts. `NFKMLXGemma4ImageProcessor.budgeted(_:)` and
  `supportedSoftTokenBudgets` are the processor's side. The catalog entry gains the option and the input.
- The Gemma 4 vision tower masks padding patches from attention and zeroes them before pooling, as the
  reference does. Every picture short of its budget is padded, and the tower read those at encoder cosine
  0.714 before; it now reads 0.99999999996 on the released E2B weights. Two pictures at a 560 budget match
  transformers end to end: logits 0.9999999997, argmax 16/16.
- The image processor rescales by multiplying by the float32 reciprocal of 255, as the released processor does,
  so an unresized picture's patches equal the reference's exactly.

#### RT-DETR v1, U²-Net, RIFE HDv3, and Table Transformer structure v1 move to support level 3

- `NFKMLXRIFEv4.clipBackend(weightsURL:)` and its download peers (`rife-v4-clip`, `+registerClip`) double a
  clip's frame rate, as `rife-clip` does for HDv3: each adjacent pair gains its frame at timestep 0.5.
- The live entries move to the successors: `rtdetr-v2-r18vd` replaces `rtdetr-r18vd`, and `isnet` replaces
  `u2netp`, each timed on its released weights. `IK_TIME_LIVE_MODELS` times only the named live models.
- RT-DETR v1's four releases, U²-Net and U²-Net-p, RIFE HDv3, and Table Transformer structure v1.0 stay
  shipped; their released-weight tests skip by default, and `IK_TEST_RETIRED=1` runs them. Table
  Transformer's backend, confidence-threshold, and offline-download tests run on v1.1-all, and RIFE v4's
  parity test now covers its backend path too.

#### LTX-Video 0.9.0 moves to support level 3

- LTX-Video 0.9.0 and its LoRA recipe stay shipped; its four reference-parity tests and the recipe's step on
  the released weights skip by default, and `IK_TEST_RETIRED=1` runs them. LTX-2.3 and LTX-2.5 cover the
  newer Lightricks release. The recipe's oracle, round trip, and data-adapter tests keep running.

#### Superseded releases move to their support levels

- The levels in `Docs/removal-candidates.md` apply. Colorizer ECCV-16, Zero-DCE, the original SAM,
  Hunyuan-MT 7B, and Whisper large-v2 are at level 3. YOLOv8 keeps nano, Depth Anything V2 small, Gemma 2 2B,
  M2M-100 418M, Gemma 3n E2B, and RT-DETR v1 r50vd, each at level 2. Every model still builds, loads, and
  downloads as before; only the retired releases' released-weight tests stop running. `Docs/model-index.md` and the
  customization ledger list each model's level.

#### Released models follow their publishers' newest commits where measured, Mistral Small 3 and Mixtral keep their measured commits, and Stable Diffusion 2.1 base downloads from a mirror

- `NFKMLXGemmaLanguage.measuredRevisions` names the Gemma 4 E2B, E4B, and 12B commits whose `tokenizer.json`
  drops the merges behind Google's glitch tokens. A word one of those merges built encodes as Google's fixed
  tokenizer encodes it; every other text encodes as before.
- `NFKMLXPplxDeciderVariant.measuredRevision` names the pplx-decider commits whose `tokenizer.json` splits words
  as Qwen3.5 does, keeping combining marks inside a word.
- `NFKMLXLanguage.measuredRevisions` lists the commits Mistral Small 3 24B Instruct and Mixtral 8x7B Instruct were
  measured at. The catalog's sources name them, and `backendWithRepo:…` reads them when `revision` is nil.
  Mistral's later commits move the chat template into `chat_template.jinja` and change the prompt it renders.
- Stable Diffusion 2.1 base downloads from `sd2-community/stable-diffusion-2-1-base`, pinned to a commit whose files
  are the ones Stability AI published, since Stability AI withdrew `stabilityai/stable-diffusion-2-1-base`. The
  catalog entry is served and measured again.
- Qwen3.8-Flash-Next reads Qwen's commit that marks assistant turns for training; it renders the same prompts.
  Laya and the Open-Jev DeBERTa model read their repositories' newest commits, which change only the model cards
  and add a configuration file the readers do not take.

#### Gemma 4 and Qwen3.8-Flash-Next download their measured commits, and SmolVLM2's download carries its chat template

- The catalog's Gemma 4 E2B, E4B, and 12B sources and the `gemma4-multimodal` variants name the commits
  they were measured at, listed in `NFKMLXGemmaLanguage.measuredRevisions`. Google's later commits change
  `tokenizer.json`. `gemmaBackendWithRepo:…` and `gemmaMultimodalBackendWithRepo:…` read those commits
  when `revision` is nil.
- The catalog's `qwen4-exp` source names `NFKMLXQwen4Exp.measuredRevision` of `NFKMLXQwen4Exp.repository`,
  which `backendWithRepo:revision:cacheDirectoryURL:…` reads when `revision` is nil. Qwen's later commit
  changes `chat_template.jinja` and `tokenizer_config.json`.
- SmolVLM2's download fetches `tokenizer_config.json`, which carries the release's chat template, so a
  release downloaded from the catalog or through `smolVLMWithRepo:…` renders a message list.

#### Voxtral and Granite Speech decode through a key-value cache and continue conversations about a clip

- The two speech language models' shared Granite decoder runs the prompt once into a key-value cache and each new
  token alone, where every token used to re-run the whole sequence.
- `NFKMLXVoxtralBackend` and `NFKMLXGraniteSpeechBackend` keep each conversation's cache, keyed by the prompt with
  the clip's positions keyed by a digest of its features: a request continues the conversation its
  `NFKParameterConversationKey` names, or the one its prompt continues furthest, so another instruction or language
  about the same clip prefills only what it adds. Both write `NFKOutputUsage`, the reused positions under
  `NFKUsageCachedTokens`.

#### Gemma 3, 3n, and 4, Phi-4-multimodal, and DeepSeek continue conversations with images and audio

- A prompt with a picture or a clip continues a kept conversation as a text prompt does: the media's positions are
  kept under digests of their pixels or features, so a follow-up about the same media prefills only what it adds,
  keyed or not, and one with other media continues nothing past the first position where they differ. Where a
  medium's token count is known before its tower (Gemma 3, 3n, and Gemma 4's pictures, Phi-4-multimodal), a kept
  medium does not run through its tower again.
- Gemma 4's image and audio backend (`NFKMLXGemma4MultimodalBackend`) keeps conversations, with the conversation
  API the text backends carry, and takes `NFKParameterConversationKey`; so does `NFKMLXPhi4MMBackend`, whose
  conversation starts over when a turn runs another modality's adapter.

#### Qwen3-VL, Pixtral, and SmolVLM2 chat over images and continue conversations

- Their backends (`inferenceBackend()`, `NFKMLXVisionChatBackend`) take a prompt or a conversation under
  `NFKInputMessages`, rendered through the release's chat template, with its images under `NFKInputImage` and
  `NFKInputImages`; a message takes the images its `NFKMessageMetadataKey` `imageCount` states, and without counts
  the first user turn takes them all. A prompt without an image is answered as text. The parameters are
  `NFKParameterTemperature`, `NFKParameterTopP`, `NFKParameterTopK` (greedy unless set), `NFKParameterMaxTokens`
  (128), `NFKParameterSeed`, and `NFKParameterConversationKey`; the result carries the usage and the finish reason.
- Each conversation's cache is kept between requests: a request continues the conversation its key names, or the
  one its prompt continues furthest, under a budget the memory affords, and spills to
  `conversationSpillDirectoryURL`. The cache is keyed by the prompt with each image's positions keyed by a digest
  of its pixels, so an image the kept prefix holds is not encoded again and another image at its place continues
  nothing past it. The usage reports the reused positions under `NFKUsageCachedTokens`.

#### Nemotron ASR Streaming loads at bfloat16 and fine-tunes from transcripts

- `nemotron-asr-streaming` offers `NFKModelPrecisionBFloat16` under `NFKModelLoadOptionPrecision`, and
  `NFKMLXNemotronASR.backend(directoryURL:castingTo:)` converts the float32 release as it loads, at half the
  resident memory. Every encoder layer rounds as the reference does at bfloat16, held to the reference's own
  bfloat16-to-float32 distance, and greedy decoding reads the reference's tokens.
- `NFKMLXNemotronASRTokenizer.encode(_:)` encodes text as the SentencePiece model NeMo trained the release with
  does, its precompiled normalization included, from the release's `tokenizer.json`. `NFKMLXNemotronASRTraining.fineTune(_:transcribed:tokenizer:…)`
  trains on transcripts given as text, and `tokenizer(directoryURL:)` reads the release's tokenizer.

#### Codestral Mamba and Nemotron-H decode through their state and continue conversations

- The Mamba-2 decoder (Codestral Mamba) and the Nemotron-H decoders (Nemotron Nano 2, Nemotron 3 Nano 4B)
  generate through a cache: the prompt fills each Mamba layer's convolution inputs and scan state, and
  Nemotron-H's attention layers' keys and values, and each new token runs alone, where every token used to
  re-run the whole sequence. A drafted Nemotron run still re-runs the growing sequence each round.
- `NFKMLXMambaBackend` and `NFKMLXNemotronBackend` keep each conversation's cache between requests: a request
  continues the conversation its `NFKParameterConversationKey` names, or, naming none, the kept conversation
  its prompt continues furthest, under a budget the memory affords, and conversations the budget or an unload
  lets go are written to `conversationSpillDirectoryURL`. The Mamba layers' state is snapshotted at the
  prompt's end and every 4096 positions, so a follow-up whose last reply differs from what was generated
  resumes at the last prompt's end. The usage reports the reused positions under `NFKUsageCachedTokens`.

#### Gemma 4 decodes through a key-value cache and continues conversations

- The Gemma 4 decoders (E2B, E4B, the 26B-A4B mixture, the 12B unified, and the 31B) generate through a
  key-value cache: the prompt prefills it in passes, and each new token runs alone, where every token used to
  re-run the whole sequence. The full-attention layers keep every position and the sliding layers their window,
  as the reference's cache does. The image and audio backend decodes the same way after its fused prompt. A
  drafted run still re-runs the growing sequence each round.
- `NFKMLXGemmaBackend` keeps each conversation's cache between requests: a request continues the conversation
  its `NFKParameterConversationKey` names, or, naming none, the kept conversation its prompt continues
  furthest, under a budget the memory affords, and conversations the budget or an unload lets go are written to
  `conversationSpillDirectoryURL`. The sliding layers' window rows are snapshotted at each turn's generation
  prompt and at the prompt's end, so a follow-up whose template drops the last reply's thinking resumes there
  however long the reply was. The usage reports the reused positions under `NFKUsageCachedTokens`.

#### Gemma 3n continues a conversation from its kept cache

- `NFKMLXGemma3nBackend` keeps each conversation's cache between requests, so a follow-up turn prefills only what
  it adds. A request continues the conversation its `NFKParameterConversationKey` names, or, naming none, the kept
  conversation its prompt continues furthest; `NFKMLXGenerationParameterKey.reusesPromptCache` set to NO keeps
  nothing. The usage reports the reused positions under `NFKUsageCachedTokens`.
- The cache keeps every layer's keys and values whole, so a prompt that parts anywhere in the held history,
  further back than the sliding window too, resumes there exactly.
- The conversations share a budget the memory beside the model affords (`conversationCacheByteBudget`), and the
  ones it lets go, or that `releaseIdleConversationCaches` or an unload releases, are written to
  `conversationSpillDirectoryURL` and read back by a later request. A model that holds adapters writes nothing to
  disk.

#### TRELLIS generates a 3D object from an image or a prompt

- `NFKMLXTrellisFactory` builds TRELLIS image-large (`trellis-image-large`, conditioned on DINOv2 ViT-L/14
  with registers) and TRELLIS text base, large, and xlarge (`trellis-text-*`, conditioned on CLIP ViT-L/14's
  text tower). Two rectified-flow stages sample a sparse structure and a structured latent; the backend
  returns a vertex-colored `NFKMesh` (FlexiCubes) under `NFKOutputMesh` and `NFKGaussianSplats` under
  `NFKOutputGaussianSplats`. The stages load together or one at a time, and the flows quantize.
  `NFKMLXTrellisTraining` fine-tunes either flow (LoRA or full) on the release's objective, the structure
  stage from images and meshes on device. Both recipes recompute each transformer block in the backward pass
  (`recomputesBlocksInBackward` on either flow), so a LoRA step on the released structure flow fits a 32 GB
  machine.
- The native PyTorch reader reads a tensor pickled through `_rebuild_from_type_v2` as a plain `Tensor` or
  `Parameter` (DINOv2's checkpoints), and still refuses a tensor subclass.

#### Wan, Wan Animate, and LTX-2 recompute each block as TRELLIS does

- Wan's and LTX-2's training recompute each block in the backward pass through the helper TRELLIS's flows use,
  which orders each block's backward after the next block's and its input gradients after its parameter
  gradients. The losses and gradients are unchanged. The released LoRA steps peak lower: Wan 2.1 T2V 1.3B at
  11.03 GB (11.58 before), LTX-2.5's full transformer at 4 bits at 17.59 GB (18.67 before).
- `NFKMLXWanAnimateNet.recomputesBlocksInBackward` recomputes each block's reference and generation passes
  together, as DiffSynth-Studio's recipe checkpoints them, and `NFKMLXWanAnimate.fineTune` turns it on for its
  run (`recomputesBlocksInBackward`). At the release's geometry a recomputed block adds 1.258 GB to a LoRA
  step, where a plain one adds 15.825 GB. The training forward runs the two passes block by block, so no
  block's keys and values outlive it.

#### The linear layers' products can sum in chunks while a model trains

- `NFKMLXChunkedProducts.isEnabled = true` sums every recipe's float32 linear products 64 terms at a time,
  the chunks added in a pairwise tree, in the forward and in both products of the backward. MLX's product
  adds a long contraction into one running sum. TripoSG's LoRA objective moves from just inside torch's
  float32 reruns (signed-rank z 1.94) to clearly nearer float64 (z −7.19), and its float32 pass peaks at
  15.4 GB against 13.3 GB. Off by default. Inference, half-precision products, and quantized bases keep
  MLX's product.

#### The blocked attention's key gradient sums in 64-query chunks

- `NFKMLXBlockedAttention` forms each query block's key gradient over 64 queries per matrix product and adds
  the chunks in order. The key gradient lands closer to its float64 value: TripoSG's cross-attention key
  gradient moves from 2.2 times torch's distance to 0.28 times. The recipes that train through it (Wan, Wan
  Animate, Wan Dancer, Wan S2V, Self-Forcing, SkyReels V3 Avatar, LTX-2, LTX-Video, FLUX 3 Image Klein,
  TRELLIS, Hi3DGen, Stable Audio, TripoSG) round their key gradients this way.

#### TripoSG generates a 3D object's surface from an image or a scribble

- `NFKMLXTripoSGFactory` builds TripoSG (`triposg`, conditioned on DINOv2 ViT-L/14) and TripoSG-scribble
  (`triposg-scribble`, a scribble and a prompt, CLIP's text tower beside DINOv2). A 21-block rectified-flow
  transformer with long skips samples a set of latent tokens, and the autoencoder's decoder gives an occupancy
  field. The backend returns an `NFKMesh` under `NFKOutputMesh`, extracted by dual marching cubes over an
  octree (TripoSG) or hierarchical marching cubes (scribble) and simplified to a face count when one is set. An
  image without a valid alpha is cut out by BiRefNet. The stages load together, one at a time, or with the
  transformer streamed, and the transformer quantizes.
- `NFKMLXTripoSGTraining` fine-tunes the transformer (LoRA or full) on an objective assembled from MIDI-3D's
  published pieces, from meshes and images on device, and recomputes each block in the backward pass. A LoRA
  step on the released transformer peaks at 7.97 GB, 4.63 GB over a bfloat16 base, and 3.90 GB over an 8-bit one.
  Adapters save in diffusers' layout and are held beside the transformer through the factory or the
  catalog's `NFKModelLoadOptionAdapters`. `NFKMLXTripoSGFineTuning` runs the whole path from Objective-C.

#### MIDI-3D generates a scene's objects from an image and its segmentation

- `NFKMLXMIDI3DFactory` builds MIDI-3D (`midi-3d`). The backend reads a photograph under `NFKInputImage` and a
  label map under `NFKInputMask`, one object per nonzero label. TripoSG's transformer samples one latent set per
  object, conditioned on CLIP ViT-L/14's embedding of the object and on a seven-channel DINOv2's tokens of the
  object, the scene, and the mask; blocks 8 to 12 attend across the scene's objects. Each object's surface is
  extracted on a grid fitted to it, and the backend returns one `NFKMesh` per object under `NFKOutputMeshes` and
  their merge under `NFKOutputMesh`. The stages load together, one at a time, or with the transformer streamed,
  and the transformer quantizes. Against the reference's float32 run, the image encoders reach 0.99999999995106
  or closer, the sampler's final latents 0.99974059332358 after 50 steps, and the extraction matches bit for bit.
- `NFKMLXMIDI3DTraining` fine-tunes the transformer with LoRA over whole scenes, padding or subsetting each to a
  step's object count as MIDI-3D's data module does. `NFKMLXMIDI3DFineTuning` runs the whole path from
  Objective-C, and the factory holds the trained adapters beside the released transformer.

#### Pillow's resize takes Pillow's pass order

- `NFKMLXPillowLanczos` resamples the height first when the height shrinks and
  2 · (outWidth − width) > outHeight − height, and the width first otherwise, as Pillow does. An axis whose
  size does not change takes no pass. Every backend that resizes as Pillow does reads the same bytes as its
  reference in both cases; before, each resize took the width first.

### InferKitAppleSwift (companion)

#### The speech analyzer's live profile carries its measured time

- `apple-speech-analyzer`'s live profile holds its time per 0.1 s chunk on an M1 Max, 1.25 ms, a real-time
  factor of 0.013. The analyzer answers a unit before it has read it, so the time is its throughput: fed
  faster than real time, the wall time until the transcript reaches the last word, over the chunks fed.

#### The speech analyzer captions a live source

- `NFKSpeechAnalyzerBackend` opens a live stream (`openLiveStream(parameters:)`) that feeds one analyzer
  session from an input sequence. Each unit's audio, in any format, is converted to the analyzer's and
  appended, timed from the stream's first sample. A unit's result holds the spans the analyzer finalized
  since the unit before under `NFKOutputSegments`, their transcripts joined under `NFKOutputText`, and the
  words after them that it may still revise under `NFKOutputTentativeText`. `reset` starts a new session.
- The `apple-speech-analyzer` descriptor carries a stateful audio-chunk live profile, and its outputs list
  `NFKOutputTentativeText` as optional.

#### The Vision document and smudge readers bound their waits

- `NFKVisionDocumentBackend` and `NFKVisionSmudgeBackend` take a `responseTimeout`, 60 seconds by default.
  A Vision request that has not answered by then is cancelled and reported as
  `kNFKError_InferenceBackendFailure`. Before, a request that never answered held the calling thread
  for the life of the process. No wait in the package is now unbounded.

#### The speech analyzer takes its locale from a request

- `NFKSpeechAnalyzerBackend` reads the language to transcribe from `NFKParameterSourceLanguage`, a locale
  identifier, with `locale` as the default. A request naming a locale the backend has not prepared
  reserves and installs that locale's assets before it transcribes. The `apple-speech-analyzer`
  descriptor declares the option.
- Every wait on the analyzer has a deadline: `assetInstallTimeout` (600 seconds) bounds an asset install,
  reported as `kNFKError_InferenceNotReady`, and `transcriptionTimeout` (600 seconds) bounds a
  transcription, reported as `kNFKError_InferenceBackendFailure`. Before, a stalled download or analysis
  held the calling thread for the life of the process. Before, only the `locale` property chose the language, so a backend the
  catalog built or a server hosted transcribed in the user's current locale alone.

#### The translator's options describe themselves

- `apple-translation`'s `sourceLanguage` and `targetLanguage` options carry a title and help, so a user
  interface and a model's MCP tool describe them. They list no choices, because the framework lists its
  languages only asynchronously.

#### A framework beside the dynamic InferKitMLX

- `Tools/xcframework/build-companions.sh` builds `InferKitAppleSwift.xcframework` and
  `InferKitFoundationModels.xcframework`, each a dynamic framework with a macOS 26 / iOS 26 minimum that
  links the core from `InferKitMLX.framework`. A host embeds the companions beside it, so the process
  holds one copy of every `NFK` class. A host with a lower floor opens a companion with `dlopen` on
  macOS 26 or later and adds its descriptors by provider class name. `build-mlx.sh --companions` runs
  the script after the dynamic framework, and `verify-companions.sh` opens each companion in an
  app-shaped layout and builds its engines through the catalog.

#### The translator detects the source language

- A request without `NFKParameterSourceLanguage` translates from the language NaturalLanguage detects
  in the text. A detected language Apple does not translate, as a short text can read, is detected again
  among the languages Apple translates. A text whose language cannot be detected is refused with
  `kNFKError_InferenceMissingInput`, naming the parameter to set, and a text already in the target
  language comes back unchanged. Before, every such request failed with "Unable to Translate", because a
  translation session detects no source language itself.

#### The translator requires its target language

- `apple-translation`'s `targetLanguage` option is required, so the model's MCP tool lists it under
  `required`.

#### The catalog builds every engine

- `NFKAppleSwiftModelDescriptors` answers `+backendForBuildRequest:error:`, so
  `backendForModelIdentifier:options:error:` builds `vision-document` and `vision-smudge`, which name no
  provider class. Before, their build failed with `NFKModelCatalogErrorNoBuilder`.

#### The Swift-only engines in the catalog

- `NFKAppleSwiftModelDescriptors` describes SpeechAnalyzer, Translation, document reading, and lens-smudge
  detection for `NFKModelCatalog`, and each backend declares its outputs.

#### Apple's Swift-only APIs, reachable from Objective-C

- A third companion package hosts the Apple inference APIs the core cannot: `SpeechAnalyzer` is an
  actor whose results arrive as an `AsyncSequence`, and Vision's `RecognizeDocumentsRequest` and
  `DetectLensSmudgeRequest` ship with no `VN*` header. The core is a pure Objective-C target, so it
  can reach none of them. Every type the package adds is `@objc`, which is its purpose.
- `NFKVisionDocumentBackend` reads a page into a transcript and a structure: paragraphs, lists, and
  tables as rows of cells. `NFKVisionSmudgeBackend` judges the lens. `NFKSpeechAnalyzerBackend`
  transcribes with a segment per reported range.
- `isReady` on the analyzer answers from what `prepare()` found, because the system reports
  availability and installed locales asynchronously and the property cannot wait.
- Linking the package names `NFKSpeechAnalyzerProvider` for `NFKCapabilityTranscription`, between
  `NFKMLXWhisperProvider` and the core's own recognizer.
- `NFKTranslationBackend` translates on device through Apple's Translation framework, which is
  Swift-only. Text arrives under `NFKInputPrompt`, `NFKParameterTargetLanguage` names the language to
  translate into, and `NFKParameterSourceLanguage` is optional: without it NaturalLanguage detects the
  text's language (`detectedLanguage(of:among:)`), and a text already in the target language comes back
  unchanged. The translation comes back under `NFKOutputText`. A pair Apple does not translate reports
  `kNFKError_InferenceUnsupported`, and a pair whose model is not installed reports
  `kNFKError_InferenceNotReady`, which are different answers.
- `NFKTranslationProvider` answers `NFKCapabilityTranslation`, behind `NFKMLXTranslationProvider` in
  the core's default chain.

### InferKitFoundationModels (companion)

#### A schema's numeric bounds are checked

- `NFKSchema` refuses a `minimum` above its `maximum` and a bound that is not finite. Each built a
  range that trapped, which ended the process from a request's JSON schema or a tool's parameters.
- The refusal reaches the caller as `kNFKError_InferenceUnsupported` with the schema path in its
  reason.
- The reasoning example skips where the system model is unavailable, as the other generation
  examples do.

#### The system model's settings are catalog options

- The `foundation-models` descriptor gives each request option a title, help, and the range the framework
  takes: temperature, the token limit, top-k, top-p, the seed, a JSON schema, choices, tools, and on
  macOS 27 the reasoning level, whose choices are light, moderate, and deep.
- Three load options set the backend's `model`, `useCase`, and `guardrails` when the catalog builds it,
  each a choice of the enum's values. Private Cloud Compute is a choice that needs macOS 27 / iOS 27, and
  the catalog refuses it below. Before, a catalog-built backend ran the on-device model at its general use
  case and default guardrails, whatever the caller needed.

### Core (`InferKit`)

#### The live Vision engines carry their measured times

- The live profiles of `vision-face`, `vision-pose`, and `vision-segmentation` hold their time per frame on an
  M1 Max at 1280 × 720 and 1920 × 1080: 6.7 / 6.6 ms, 8.1 / 8.8 ms, and 26.3 / 28.3 ms.

#### VideoToolbox's frame rate converter keeps its session between frames

- `NFKVideoToolboxBackend` holds the frame rate converter's session between requests, so a run at 1920 × 1080
  takes about 72 ms in place of about 470 ms. Results equal a fresh session's. Another frame size opens a new
  session, concurrent runs take the session in turn, and `converterIdleTimeout` (30 seconds) ends it when idle.

#### VideoToolbox interpolates at any point between two frames

- `NFKParameterTimestep` places an interpolated frame between two frames, from 0 at the first to 1 at the
  second. `videotoolbox-frame-interpolation` declares it as a request option.
- `NFKVideoToolboxBackend` runs a request that names a timestep through VideoToolbox's frame rate converter,
  which reaches any point and takes 1920 × 1080. A request without one keeps the faster low-latency
  interpolator and its middle frame. On tvOS, which has only that interpolator, the point rounds to the
  nearest eighth.

#### A live transcription's tentative words have a key

- `NFKOutputTentativeText` (`tentativeText`) carries the transcript a live transcription holds past its
  final text: the words a recognizer has heard but may still revise. Each unit's result carries the whole
  tentative transcript, which replaces the one before.

#### An unstated precision falls back where the default does not fit

- `NFKModelMemoryModel.fallbackPrecision` names the precision a build or a budgeted estimate takes where the
  caller states no precision, the default does not fit the budget, and the fallback does. A stated precision
  stands. The request's load options and estimate name the precision taken.

#### A mixture's minimum memory counts its experts paged

- `descriptorByDerivingMemoryFigures` gives a variant whose residency option offers `paged` the minimum of that
  choice: the bytes left resident and the expert cache of a paged load without a budget. The variant's resident
  and peak figures stay the whole model's. Qwen3 30B-A3B states 14.2 GB in place of 77.3 GB.

#### The server streams a hosted model on its live route

- `GET /v1/inferkit/live` is a WebSocket that runs a hosted model on a live source through a live stream,
  so a model that carries state keeps it on the server. A client sends `start`, then units, as tagged
  JSON or as raw BGRA or NV12 frames and PCM chunks in binary messages; each unit is answered in order
  with its result, images and audio as raw buffers. When the model falls behind, the newest frame runs
  next and the replaced frames are reported under `dropped`. The route takes the run route's key and
  origin checks, and each unit runs in the hosted model's slot.
- `NFKRemoteInferKitBackend` opens live streams through the route.
- `NFKDefaultedBackend` opens the wrapped backend's stream with its defaults under the stream's
  parameters.

#### Live streams carry a model's state from unit to unit

- `NFKLiveStream` (`NFKLiveStream.h`) runs a model on a live source one unit at a time: `resultForUnit:error:`,
  `reset`, and `close`. `NFKInferenceOpenLiveStream` opens one on any backend with parameters every unit
  runs with. A backend whose model carries state implements the optional
  `-[NFKInferenceBackend openLiveStreamWithParameters:error:]`, and its stream keeps that state between
  units; another backend runs each unit as a request.
- `NFKBlockLiveStream` is a stream of blocks for a backend to return: it merges the stream's parameters
  under each unit's, answers one unit at a time, and refuses units after `close`.
- The C interface opens streams with `nfk_live_stream_open`, pushes units with `nfk_live_stream_push`, and
  ends them with `nfk_live_stream_reset` and `nfk_live_stream_free`.

#### Models declare that they run on a live source

- `NFKModelLiveProfile` (`NFKModelLive.h`) declares how a model runs on a stream: its unit, a video frame
  (`NFKModelLiveUnitVideoFrame`) or an audio chunk (`NFKModelLiveUnitAudioChunk`) with its duration,
  sample rate, and channel count; the input and output keys a unit carries; whether the model keeps
  state from unit to unit; and the latency it adds. A descriptor carries one as `liveProfile` (manifest
  field `live`).
- `NFKModelLiveTiming` is a measured median time per unit of one release on one chip, at a frame size for
  video. `keepsUpWithRate:variant:width:height:chip:` answers whether a release keeps up with a source.
- `-[NFKModelCatalog liveDescriptorsForUnit:]` lists the live models. The catalog route and
  `nfk_catalog_copy_json` carry the profiles.
- `vision-segmentation`, `vision-pose`, and `vision-face` are live video-frame models.

#### The native route answers value objects as JSON on request

- `POST /v1/inferkit/run` takes `valueObjects`: `"archive"` (the default) or `"json"`. With `"json"` the
  result and the streamed `partial` and `result` events carry InferKit's value classes as JSON objects of
  their fields, the form `NFKValueCoding` writes, in place of keyed archives. A mesh arrives as its counts
  with its PLY inline, or its GLB when it has a material. A client outside Apple's platforms reads them
  without the classes' archive keys. Another value is refused with 400.

#### A mesh's colors are sRGB, and its GLB writes them linear

- `NFKMesh.colors` are sRGB-encoded, the display values a backend returns. OBJ and PLY carry them as they
  are.
- glTF defines `COLOR_0` as linear, so the GLB writer converts the colors from sRGB to linear and the GLB
  reader converts them back. A round trip through a GLB returns each color within 3e-8. Before, the GLB
  carried the sRGB values as `COLOR_0`, so a reader that follows glTF showed them washed out.

#### Published benchmark scores and a computed quality rank

- `NFKModelQualityScore` (`NFKModelQuality.h`) is one published score of one release on one benchmark: its
  task, benchmark, snapshot, metric, value, direction, the variant it measures, its source URL, and the day
  it was read. A descriptor carries them as `qualityScores` (manifest field `qualityScores`), and
  `qualityScoresForVariant:` returns one variant's. A score that names no variant belongs to the default
  variant. A quantized variant has only the scores that name it.
- `-[NFKModelCatalog qualityRankingsForTask:]` ranks the visible models of a task on its reference benchmark,
  best first, using each model's default variant and the snapshot the most of them report.
  `qualityRankingForModelIdentifier:task:` is one model's `NFKModelQualityRanking`: its rank, the count
  ranked, and the score the rank was computed from.
- The reference benchmarks (`+referenceBenchmarkForTask:`): MMLU-Pro for text generation, LiveCodeBench for
  code generation, the Open ASR Leaderboard's average WER for transcription, FLORES-200 chrF++ for
  translation, GenEval for text-to-image, and TTS Arena for speech synthesis.
- `NFKModelTaskCodeGeneration` (`code-generation`) is a task of its own.

#### A prompt past the context is refused in each API's words

- `kNFKError_InferenceContextExceeded` states that a prompt does not fit the model's context or the window a load
  or request sets, with the prompt's tokens under `NFKErrorPromptTokenCountKey` and the limit under
  `NFKErrorContextLimitKey`.
- The served routes answer it with 400: the Messages route as `invalid_request_error` "prompt is too long: N
  tokens > W maximum", which Claude Code reads to compact its conversation; the chat and Responses routes with
  `code: "context_length_exceeded"`; the Gemini route as `INVALID_ARGUMENT`. `NFKRemoteTransport` reads the
  code and both counts back from an InferKit server.

#### The served Messages route takes system messages in the conversation

- `POST /v1/messages` and `/v1/messages/count_tokens` accept a message whose role is `system`, its content a
  string or text blocks. Its text joins the system prompt after the `system` field, in the order the
  messages carry it, since a chat template may take a system message only first. A block of any other type
  is 400, and a conversation of system messages alone is 400. Before, every system message was 400, which
  refused each request Claude Code 2.1.314 sends.
- Adjacent user turns that carry text alone combine into one turn, their texts separated by a blank line,
  as the Messages API combines them. A chat template that requires alternating roles refused two in a row.
- `context_management` is read and not applied: the conversation the request carries is the one the model
  sees. `thinking.display` is read and not applied: the reply's thinking blocks carry the whole reasoning.

#### A release in Hugging Face's own cache is found without a download

- `NFKHFHub.huggingFaceCacheURLs` names caches in Hugging Face's layout, the one transformers,
  huggingface_hub, and mlx-lm download into: `models--owner--name/refs/<branch>` holds a commit, and
  `models--owner--name/snapshots/<commit>/` holds the files, usually as links into `blobs/`. A new hub
  starts from the process-wide `+defaultHuggingFaceCacheURLs`, which defaults to the root
  huggingface_hub reads: `HF_HUB_CACHE`, else `HUGGINGFACE_HUB_CACHE`, else `$HF_HOME/hub`, else
  `$XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub`. An empty array turns the lookup
  off. The hub reads these roots and never writes into them.
- `-huggingFaceCacheLocationForModelSource:` reports where a root holds a Hugging Face source. The
  repository folder matches without regard to case. A revision of 40 hexadecimal digits names its
  snapshot; any other revision, `main` for none, is read from `refs/`, and a missing ref or snapshot is
  no match. The snapshot holds every required file of the source's own repository with its links
  followed, so a link whose blob an interrupted download left missing counts as absent. The location
  is the snapshot for a directory layout and the weights file's path in the snapshot for a file layout.
- `-downloadStatusForModelSource:` and the catalog locators read the model folders, then the Hugging
  Face caches in order, then the cache. A matching snapshot reads complete, its files counted at the
  size of the blobs their links resolve to and its `localURL` in the snapshot, once the files the source
  takes from other repositories are in the cache. Before, a release another tool had downloaded read
  absent, and an app downloaded it again into the cache.
- A removal plans and deletes cache files only. A source found only in a Hugging Face cache yields a
  plan that removes nothing, and the snapshot and its blobs stay in place.
- A glob in a model folder no longer matches a link whose target is missing, the same as a listed path.

#### LoRA adapters at load, and their inspection

- `NFKModelLoadOptionAdapters` (`adapters`) lists LoRA adapters a catalog model holds beside its weights,
  each `{NFKModelAdapterPath, NFKModelAdapterStrength}` with strength 1 when absent. A model whose
  descriptor lists `adapterBases` declares the option; `backendForModelIdentifier:options:error:` builds
  with it like any other option. A path that is missing, not a safetensors file, or a pickle file
  (`.bin`, `.pt`, `.pth`, `.ckpt`, `.pkl`) is an invalid option.
- `NFKParameterAdapterStrengths` sets each loaded adapter's strength for one request, in load order. It
  is declared with the new option kind `NFKModelOptionKindNumberList`, whose minimum, maximum, and step
  apply to each element.
- `NFKModelDescriptor.adapterBases` lists the `NFKModelAdapterBase*` values of the adapters a model takes
  (`stable-diffusion-1`, `stable-diffusion-2`, `stable-diffusion-xl`, `flux-1`, `stable-diffusion-3`).
- `NFKModelMemoryModel.adaptersOptionKey` and `adapterStage` add each adapter's tensors, at the adapter
  stage's precision, to `estimatedMemoryForOptions:memoryBudget:`, under `NFKModelMemoryComponentAdapters`.
- `-[NFKModelCatalog inspectAdapterAtURL:forModelIdentifier:error:]` and
  `inspectAdapterInRepository:revision:path:forModelIdentifier:completionHandler:` read an adapter's
  safetensors header, and no model, into an `NFKModelAdapterReport`: its layout (`peft`, `kohya`,
  `mlx-lm`), the base it was trained on, its rank, the parts it adapts, its trigger words, its size and
  SHA-256, and whether the named model, other catalog models, or no model takes it, with an
  `NFKModelAdapterErrorDomain` reason. The repository form reads the header with range requests and the
  size and checksum from the Hub's listing; a gated repository fails with
  `NFKDownloadErrorAuthenticationRequired` without a token that opens it. LoHa, LoKr, and DoRA files and
  pickle files are reported unsupported.

#### The fitting options keep the widest weights, and a token-by-token decoder stays in memory

- `NFKModelMemoryConstraints.fittingOptions`, and the `NFKModelMemoryFittingOptionsKey` of a build's
  refusal, rank the fitting combinations by four keys, each deciding where the keys before it tie:
  - A model whose primary task decodes token by token (text generation, visual question answering,
    transcription, translation, text recognition) → a combination held in memory before one that
    streams its layers or pages its experts, which read weights again for every token. A model with
    another primary task, such as a diffusion model, still streams or pages to fit.
  - The weights' packing → the requested quantization bits, then unquantized, then the most bits. A
    memory model without a quantization option ties here.
  - The key-value cache's packing → the requested cache bits, then unquantized, then the most bits, so
    the cache narrows only as far as the fit needs, and before the weights.
  - Fewer choice options changed from their defaults, the earlier combination winning a tie.
- Before, the fewest changed options alone decided:
  a large language model whose automatic residency streamed was answered unquantized and streamed, and
  with its residency pinned resident it was answered with 2-bit weights beside an unquantized cache,
  one change away, over 3-bit weights beside an 8-bit cache, two changes away.

#### A release kept in a folder outside the cache is found without a download

- `NFKHFHub.modelFolderURLs` names roots whose direct subfolders each hold one Hugging Face release, or
  part of one, in the repository's own file layout, keyed by a `REVISION` file. `REVISION` is read line
  by line in any order: 40 hexadecimal digits are the revision, `owner/name` is the repository, and
  other lines are ignored. A folder whose `REVISION` names no repository matches no source. A new hub
  starts from the process-wide `+defaultModelFolderURLs`, empty by default.
- `-modelFolderLocationForModelSource:` reports where a folder holds a Hugging Face source: the
  repository matches without regard to case, a source revision other than `main` must equal the
  folder's, and the folder holds every required file of the source's own repository. The location is
  the folder for a directory layout and the weights file for a file layout. Several matches take the
  roots in order, then folder names in ascending order.
- `-downloadStatusForModelSource:` reports a matching folder complete, its files counted at their size
  on disk and its `localURL` in the folder, once the files the source takes from other repositories are
  in the cache. A folder that lacks a required file leaves the cache's answer unchanged. Before, a
  release on another volume read absent, and an app downloaded it again into the cache.
- `+[NFKModelCatalog locatorForHub:]` finds a variant in a hub's model folders, then in its cache.
  `hubCacheLocator` and `hubCacheLocatorForCacheDirectoryURL:` are that locator over a hub made at each
  lookup, which reads `+defaultModelFolderURLs`, so the build and the status agree.
- A removal plans and deletes cache files only. A source found only in a model folder yields a plan
  that removes nothing, and the folder's files stay in place.

#### A tool served on /mcp learns its caller

- Every `tools/call` through an `NFKInferenceServer`'s `/mcp` reaches its tool with an `NFKToolCaller`:
  the session's `Mcp-Session-Id`, the client name and version from that session's `initialize`, the key
  name, the client address, and the request's headers by lowercase name. The headers that carry a
  credential (`authorization`, `proxy-authorization`, `cookie`, `x-api-key`, `x-goog-api-key`) are left
  out. A request without a session carries
  no session, client name, or version. Before, a tool received only its arguments, so it could not tell
  two MCP clients apart.
- `+toolWithName:description:parameters:callerHandler:` builds a tool whose handler receives the caller.
  A subclass overrides `-resultForArguments:caller:error:`, whose base runs the handler or calls
  `-resultForArguments:error:`, so an existing subclass runs unchanged.
- `+toolWithName:description:parameters:startHandler:` builds a tool that starts without holding the
  calling thread, calls its completion once, and returns a cancel block, which the server runs when the
  client leaves. The calls of a batch then run at once. `-startWithArguments:caller:completion:` starts
  any tool; a tool without a start handler runs on the calling thread and completes before returning.
- `-invokeWithArguments:caller:` runs a tool for a caller. A tool run anywhere other than `/mcp` (a tool
  loop, `-invokeWithArguments:`) sees a nil caller.
- A plugin's tool receives the caller wherever it runs: in process, in its own process, where
  `callTool` carries it as an optional `caller` object, and in a C library, through plugin ABI 1.1's
  `call_tool_for_caller`. A plugin process's tool also starts without holding the calling thread.

#### A texture's PNG keeps its straight color

- `NFKImageCoding` reads a BGRA8 or RGBA8 `MTLTexture` as straight (unpremultiplied) color, the
  convention InferKitMLX's image bridge reads and writes. Its PNG, data URL, and `CGImageForImage:`
  keep every byte, including the color under zero alpha. Before, the codec read a texture as
  premultiplied, so a straight 200 under alpha 128 encoded as 255 and color under zero alpha was lost.
  A pixel buffer still reads as premultiplied, as `pixelBufferWithCGImage:` draws it.

#### A catalog download fetches the shards its index names

- `-downloadModelSource:progressHandler:completionHandler:` reads a listed shard index
  (`model.safetensors.index.json` and the like) and fetches every shard its `weight_map` names, as
  required files. Before, a sharded release such as Qwen3 1.7B downloaded its index alone and read
  complete with no weights.
- `-downloadStatusForModelSource:` counts the shards a cached index names, so a release cached with its
  index and without its shards reads partial and names them in `missingPaths`; the next download fetches
  only those. `-removalPlanForModelSource:error:` removes the shards with the index.
- An index that names a file the repository lacks fails the plan with `NFKDownloadErrorNotFound`.

#### A mesh carries a material

- `NFKMeshMaterial` is glTF's metallic-roughness material: a base color factor, a metallic and a
  roughness factor, and an optional base color, normal, and metallic-roughness texture, each an
  `NFKMeshTexture` holding an encoded PNG or JPEG and its MIME type. `NFKMesh.material` holds one, set
  through `initWithPositions:normals:colors:textureCoordinates:indices:material:error:`, which refuses a
  textured material on a mesh without texture coordinates.
- The GLB writer embeds the material and its images, and the GLB reader reads them back. OBJ and PLY
  carry no material.
- On the wire, a mesh with a material travels as its GLB (`glb` inline, a `.glb` file in the file form),
  so the material survives; a mesh without one keeps its PLY.

#### A triangle mesh value type

- `NFKMesh` is the core's triangle mesh: packed float32 positions, optional normals, vertex colors, and
  texture coordinates, and uint32 triangle indices, with typed accessors per vertex and face. It writes
  itself as a Wavefront OBJ, a binary PLY, or a glTF binary (GLB), and reads each of the three.
- A 3D-generation backend returns one under `NFKOutputMesh`, which `NFKInferenceResult.mesh` reads. The
  catalog names the value type `NFKModelValueTypeMesh` and the task `NFKModelTaskImageTo3D`.
- A mesh is in glTF's frame: right-handed, y up, and an object reconstructed from a picture facing +z,
  toward the camera that took it.
- On the wire, a mesh is a JSON object of its counts with its PLY bytes inline, or, in the file form,
  beside the JSON as a `.ply`; `NFKValueCoding` reads a mesh from an OBJ, PLY, or GLB file.

#### The resolver's Core ML and local-server entries declare their sampling

- A Core ML language package's descriptor declares every parameter `NFKCoreMLLanguageBackend` reads, at
  the defaults it applies: temperature, top-p, top-k, the repetition penalty, the seed, the stop sequences,
  the output format, and choices, beside the token limit. Before, it declared the token limit alone, so a
  catalog build refused a temperature as an unknown option.
- A local server's descriptor declares the text options its OpenAI-compatible backend reads: the token
  limit, the sampling keys, a JSON schema, and tools, without defaults, since the server applies its own.
  Before, it declared none.
- `NFKParameterEmbeddingDimensions` (`"dimensions"`) is the core's key for an embedding's width: a
  Matryoshka embedding is truncated to it and normalized again. It is the field an OpenAI-compatible
  embeddings endpoint reads, so a remote embedder and the server's embeddings route carry it as is.

#### Apple's engines declare their settings as catalog options

- Every configurable Apple engine's descriptor declares its settings, so a backend the catalog builds,
  and a server hosts, is set up through its options alone. A load option sets the backend property of
  the same name, and an enumeration's choices are its integer values, titled, each choice that needs a
  later OS than the core's floor naming it:
  - `vision-text`: `usesAccurateRecognition`, `correctsLanguage`, `languages`, `customWords`,
    `minimumTextHeight`.
  - `vision-segmentation`: `kind` (subject, people, attention or objectness saliency, up to four
    people) and `quality`.
  - `vision-pose`: `kind` (body, hand, animal) and `maximumHandCount`.
  - `vision-face`: `detectsLandmarks`. The descriptor marks its pose output optional.
  - `vision-classification`: `minimumConfidence` and `minimumRecallForPrecision`.
  - `vision-rectangle`: `kind` (rectangle, document page, barcode), `maximumCount`, `minimumSize`,
    `quadratureTolerance`, `symbologies`.
  - `vision-measurement`: `kind` (aesthetics, horizon). `vision-registration`: `kind` (translation,
    homography).
  - `vision-contour`: `detail`, `contrastAdjustment`, `detectsDarkOnLight`, `maximumPointsPerContour`.
  - `vision-tracking-trajectory`: `trajectoryLength` and `framesPerSecond`.
  - `apple-speech`: `requiresOnDeviceRecognition` and `addsPunctuation` (macOS 13, iOS 16).
  - `sound-analysis`: `minimumConfidence` and `windowSeconds`. `natural-language-embedding`:
    `language`.
  - `videotoolbox-super-resolution`: `scaleFactor`. `videotoolbox-optical-flow`: `flowScale`.
- `NFKVisionTrackingBackend` takes its region from a request, so `vision-tracking` runs when the
  catalog builds it. Before, every request failed, because only `startTrackingBoundingBox:` named the
  region. `NFKVisionTrackingParameterRegion` (`"trackingRegion"`) is `[x, y, width, height]` in the
  contract's geometry. A region other than the one the sequence started from starts a new sequence;
  the same region continues it, so a region set as a request default is followed.
  `NFKVisionTrackingParameterRestart` (`"restartTracking"`) ends the sequence before the frame, and
  `NFKVisionTrackingParameterLevel` (`"trackingLevel"`, `"accurate"` or `"fast"`) chooses Vision's
  tracker over the new `trackingLevel` property, which was fixed at accurate. A malformed value is
  refused with `kNFKError_InferenceUnsupported`.
- `NFKSpeechRecognitionBackend` reads the language to transcribe from `NFKParameterSourceLanguage`, a
  locale identifier, with `locale` as the default, and `apple-speech` declares it as a request option.

#### Apple's voices take their voice, language, rate, pitch, and volume from a request

- `NFKSpeechSynthesisBackend` reads `NFKParameterVoice`, `NFKParameterSourceLanguage`, and the new
  `NFKSpeechSynthesisParameterRate`, `NFKSpeechSynthesisParameterPitch`, and
  `NFKSpeechSynthesisParameterVolume` from each request, with its properties as the defaults, and
  refuses a value of the wrong type or outside its range with `kNFKError_InferenceUnsupported`.
- The `apple-speech-synthesis` descriptor declares the five as request options with AVFoundation's
  ranges and defaults. The voice option's choices are the voices the machine has when the catalog is
  built, each titled with its name, language, and quality.
  `NFKAppleModelDescriptors.includesMachineChoices` set to NO leaves them out, as the catalog
  snapshot does.
- `NFKParameterVoice` (`"voice"`) is the core's key for a speech voice. `NFKRemoteSpeechBackend`
  reads it, as it read the same name before.

#### A release page is a source kind of its own

- `NFKModelSourceKindPage` (`"page"`) names a source whose files a person downloads from the page its
  URL names. `NFKHFHub` refuses it before any request with `NFKDownloadErrorManualDownload`, which
  names the page under `NSURLErrorKey`, and a catalog build without the files' location fails with
  `NFKModelCatalogErrorNotDownloaded`, naming the page. Before, a release page was a `url` source with
  no files, which a manifest reader could not tell from a direct download, and the hub fetched the
  page's HTML when the release needed no converter.

#### Byte-level BPE: HY-MT's three Splits

- `NFKByteLevelBPETokenizer` takes a `hunyuan` pre-tokenization, the three Splits HY-MT 1.8B's
  `tokenizer.json` states, applied in turn: digits in runs of at most three, then runs of CJK
  ideographs and kana, then a word pattern. Each stage keeps the text between its matches as pieces of
  their own, since the word pattern does not cover every character.

#### A hosted model's MCP tool reads its descriptor

- `addToolForModelName:outputModality:purpose:error:` builds the tool of a model hosted from the catalog
  from its descriptor. Each input port and request-stage option is an argument, with each option's kind,
  choices, bounds, default, and help. A preset's or alias's default replaces the descriptor's. Required
  inputs, and required options no default covers, are listed under `required`. The description names the
  model's tasks and summary and what it returns. Before, every model took a language model's prompt and
  system instruction, so a translator that needs a target language could not be called.
- A file argument is a `data:` URL or the native route's tagged form with its bytes. A path on the
  server's machine is refused. The decoded files are removed before the caller hears the answer.
- A model added with `addBackend:forModelName:` keeps the generic schema.
- `NFKModelOption.required` states that the backend refuses a request without the option, read from and
  written to the manifest field `required`. `+optionWithKey:required:` builds one. Option resolution
  does not enforce it.

#### Perplexity

- `NFKRemoteProvider.perplexity` reaches Perplexity's Agent, Decisions, Search, and Embeddings APIs with one key.
  A model goes to the Agent API (`POST /v1/agent`, the new `NFKRemoteAPIStylePerplexityAgent`) and a `pplx-decider`
  model to the Decisions API (`POST /v1/decisions`, the new `NFKRemoteAPIStylePerplexityDecisions`), routed by the
  new `modelPrefixAPIStyles`, a provider's protocol for every model whose name begins with a prefix.
- `NFKRemoteResponsesBackend` speaks the Agent API in `NFKRemoteResponsesDialectPerplexityAgent` (the new `dialect`
  property): a schema goes as `response_format`, reasoning carries its effort alone, and a background job polls and
  cancels under `/v1/agent/{id}`. Perplexity's tool result items (`search_results`, `fetch_url_results`,
  `sandbox_results`, and their kin) come back under `NFKOutputServerToolResults`.
  `outputFilesForResponseIdentifier:error:` and `contentsOfOutputFileWithIdentifier:responseIdentifier:error:` list
  and download the files a sandbox wrote.
- The Decisions API takes System One's request and answers, so `NFKTypeSafeBackend` serves it. An image is an
  `image_url` part holding a data URL anywhere in the state. Decider for Mac serves the same API on the device, which
  the preset re-pointed at `http://127.0.0.1:8080/v1` reaches.
- `NFKRemoteEmbeddingBackend` serves `pplx-embed-v1-*` and decodes a vector a service writes as base64 by the
  request's `encoding_format`: OpenAI's `base64` as float32, Perplexity's `base64_int8` (its default) as the signed
  values, and `base64_binary` as one 0 or 1 per dimension. `contextualizedEmbeddingsForDocuments:error:` embeds
  document chunks through `/contextualizedembeddings` for the `pplx-embed-context-v1-*` models.
- `NFKRemoteWebSearch` searches the web through Perplexity's `POST /search` and answers ranked `NFKWebSearchResult`s
  (title, URL, snippet, and dates).
- The model catalog lists the Agent API's models and then the two decision models Perplexity publishes,
  `pplx-decider-v1.2` and `pplx-decider-flash-v1.2`, each entry naming its `-latest` alias. Perplexity serves no
  single-model route, so `modelWithIdentifier:error:` finds a model in the list.

#### Mistral's Conversations API

- `NFKMistralConversationsBackend` calls `POST /v1/conversations`, which runs a model or a saved agent (`agentIdentifier`)
  with Mistral's built-in tools: web search, the code interpreter, image generation, document libraries, and custom
  connectors, named by wire shape under `NFKParameterTools` beside function tools. The sampling keys, the limit, the
  stop sequences, the seed, the effort, and a JSON schema go under `completion_args`.
- `NFKParameterPreviousResponseIdentifier` continues a conversation the service keeps, and a `from_entry_id` parameter
  restarts it from an entry; `historyOfConversationWithIdentifier:error:` and `deleteConversationWithIdentifier:error:`
  read and remove one.
- The reply's thinking, function calls, tool references (as citations), tool runs, handoffs, and the files the tools
  wrote come back under the contract's keys, and an image the image-generation tool wrote downloads into
  `NFKOutputImage`. `submitInferenceJobForRequest:` streams the text.

#### Batches

- `NFKRemoteBatch` runs many requests as one hosted batch on openai, groq, modelstudio, perplexity, together,
  anthropic, gemini, mistral, openrouter, and xai, each through its own wire shape (`NFKRemoteBatchAPIStyle`). It takes
  requests keyed by the caller's identifiers and the backend that would run one: `NFKRemoteBackend`,
  `NFKAnthropicBackend`, `NFKRemoteResponsesBackend`, `NFKGeminiGenerateContentBackend`, or `NFKRemoteEmbeddingBackend`.
  Each request goes out as that backend's body, and each result is read the way that backend reads a reply.
- `NFKRemoteBatchRecord` reports a batch in one vocabulary (`NFKRemoteBatchStatus`) with its counts and times, and
  `NFKRemoteBatchResult` carries each request's result or error. Batches list, cancel, delete where the service serves
  it, and poll until they finish.
- `NFKRemoteFileStore` serves Perplexity's Files API and Alibaba Model Studio's, both with purpose `batch`.
- A batch also takes Gemini embedding requests (`:asyncBatchEmbedContent`) and goes as a file past Gemini's 20 MB inline
  limit; xAI image and video requests; Groq transcriptions and translations; and Mistral's FIM, OCR, moderation,
  classification, and transcription requests. `NFKRemoteCompletionBackend`, `NFKRemoteOCRBackend`,
  `NFKRemoteModerationBackend`, `NFKRemoteClassifierBackend`, `NFKRemoteTranscriptionBackend` (a clip by its URL),
  `NFKRemoteImageBackend`, and `NFKRemoteVideoBackend` submit them. A batch whose requests name two routes is refused.
- OpenAI image generations batch, and image edits batch as the JSON edit body (sources and mask as data URLs). Mistral
  conversations batch through `NFKMistralConversationsBackend`.

#### Skills

- `NFKRemoteSkillStore` uploads, versions, lists, downloads, and deletes Agent Skills bundles (one folder holding a
  `SKILL.md` with its `name` and `description`) on Anthropic's and Perplexity's Skills APIs, as `NFKRemoteSkill` and
  `NFKRemoteSkillVersion`. A bundle is a zip or a folder on disk; Perplexity receives the folder zipped. Perplexity's
  replace and delete name the revision they expect.
- `NFKParameterSkills` loads skills in a request: `NFKAnthropicBackend` sends them as `container.skills` with the
  code-execution tool when the request names none, and `NFKRemoteResponsesBackend` in its Perplexity dialect as
  `skills`. `NFKRemoteSkill.skillReference` writes an entry, and an entry in a service's own shape passes through.
- `NFKAnthropicBackend` passes a tool that carries a `type`, such as a web search or code-execution server tool, through
  as written.

#### OpenAI's prompt-cache controls

- `NFKParameterPromptCacheRetention` is `prompt_cache_retention` (`in_memory` or `24h`) for the models before
  GPT-5.6. `NFKParameterPromptCacheTTL`, `NFKParameterPromptCacheMode`, and `NFKParameterPromptCachePrewarm` are
  `prompt_cache_options` (`ttl`, `mode`, and `prewarm`) for GPT-5.6 and later. `NFKRemoteBackend` and
  `NFKRemoteResponsesBackend` send each only when it is set, and chat completions takes no prewarm.
- `NFKRemoteResponsesBackend` sends `NFKParameterConversationKey` as `prompt_cache_key`, as the chat backend does.
- A `prompt_cache_breakpoint` on a content part the caller writes passes through both backends.
- `NFKInferenceServer`'s chat and Responses routes read `prompt_cache_retention` and `prompt_cache_options` into the
  same keys and check their types.

#### The Responses, generateContent, Interactions, and Conversations clients declare what they read

- `NFKRemoteResponsesBackend`, `NFKGeminiGenerateContentBackend`, and `NFKGeminiInteractionsBackend` declare
  `supportedInputKeys` and `supportedParameterKeys`, and `NFKMistralConversationsBackend` declares
  `supportedInputKeys`. A descriptor derived from one of them lists the inputs and options its request reads.
  Before, it listed outputs alone.
- The Responses backend offers `NFKParameterSkills` in its Perplexity dialect only. The generateContent backend
  leaves out the contract keys its route has no field for.
- The Responses and Conversations backends sample a video's frames by `NFKParameterVideoFrameCount` and no longer
  send the key to the service as a field of its own.
- The Interactions backend sends `NFKParameterTopP` as `generation_config.top_p`. Before, it went as `topP`.

#### A download fetches the optional files its catalog lists later

- `NFKDownloadStatus.uncheckedOptionalPaths` lists a catalog source's optional files that are not cached and that
  no download has found missing from the server. Such a file makes the source partial, so the next download
  fetches it. A release downloaded before the catalog listed `generation_config.json` reads partial until then.
  Before, the status read complete and the file never arrived.
- A catalog source download records the optional files the server lacks in the snapshot, so the status reads
  complete after it with no network.
- The hub cache locator builds a model whose only gaps are unchecked optional files, and a removal keeps the files
  such a download uses.

#### The server answers Google's generateContent API

- `NFKInferenceServer` serves `/v1beta/models/{model}:generateContent`, `:streamGenerateContent` (server-sent
  events with `alt=sse`), and `:countTokens`, and lists its models at `GET /v1beta/models`, so Gemini CLI and
  `NFKGeminiGenerateContentBackend` run on a hosted model.
- Contents, system instructions, function declarations, function calls and responses, inline images and PDFs,
  and the generation config's limit, sampling, stop sequences, JSON schema, and thinking reach the hosted backend
  in the contract's shape; the reply carries thought, text, and function-call parts, the finish reason, and the
  usage metadata.
- These routes take the key as `x-goog-api-key` or the `key` query parameter beside the Bearer token, and
  answer errors in Google's shape.
- `/v1beta` is the server's own prefix: `addRouteForPathPrefix:handler:error:` refuses an app route under it, as it
  refuses one under `/v1` and `/mcp`.
- A model whose name carries a colon, as `qwen3:8b` does, is named whole on these routes. The server reads a query
  value up to the next `&`, every `=` in it kept, so a key with base64 padding authenticates as `?key=`.

#### A Core ML language reply runs to the room its context leaves

- `NFKCoreMLLanguageBackend` bounds a run's token limit by the positions its package's `contextLength` leaves after
  the prompt, and refuses a prompt that fills them. The resolver's descriptor of a Core ML package declares
  `NFKParameterMaxTokens` with that context as its maximum.

#### A text run says why it stopped

- `NFKOutputFinishReason` (`finishReason`) is why a text run stopped: `NFKFinishReasonStop` (the model ended its
  turn), `NFKFinishReasonLength` (its token limit), `NFKFinishReasonStopSequence`, `NFKFinishReasonToolCalls`, or
  `NFKFinishReasonContentFilter`. Its value type is text.
- The chat-completions, Anthropic, Gemini generateContent, and Responses clients read it from their provider's own
  stop value. A stop beside tool calls reads as tool calls, and Anthropic's forced structured-output tool as a stop.
  A client-side stop sequence that cut the reply reads as a stop sequence.
- The server's routes report a backend's finish reason: the OpenAI route's `length` and `content_filter`, the
  Anthropic route's `max_tokens`, `stop_sequence`, and `refusal`, and the Responses route's incomplete reply at its
  limit. A backend that reports none is judged by its output count against the request's limit, as before.

#### Remote models state their output limit, and Anthropic replies run to the model's

- `NFKRemoteModel.maximumOutputTokens` is the most tokens one reply may run to, where the provider's list
  states it: Anthropic's `max_tokens`, Gemini's `outputTokenLimit`, Groq's `max_completion_tokens`, and
  OpenRouter's top provider's `max_completion_tokens`. `contextLength` also reads Anthropic's
  `max_input_tokens`, Gemini's `inputTokenLimit`, Groq's `context_window`, and OpenRouter's top provider's.
- The Gemini preset's list joins each model's limits from Gemini's native list beside its OpenAI layer, which
  states none.
- `NFKAnthropicBackend.maxTokens` defaults to 0, which sends the model's own maximum when a request sets no
  `NFKParameterMaxTokens`: the `max_tokens` the Models API states for the model, asked with the backend's key
  within 10 seconds and remembered from a 200 answer. A model the API states none for, a failed lookup, or a
  backend without a key sends 1024 as before. A submitted job asks off the caller's thread. A synchronous run
  that sends the model's maximum reads the reply as a stream, not retried on an overload, with the assembled
  assistant turn as its raw output. A model released before Claude 4.5 sent its maximum is sent the beta that
  ends the reply at the context window in place of refusing the request.

#### The language a recognizer heard

- `NFKOutputLanguage` (`language`) carries the language a speech recognizer detected or was told under
  `NFKParameterSourceLanguage`. Its value type is text.

#### A hosted model runs in the host's process

- `-[NFKInferenceServer submitInferenceJobForRequest:modelName:]` runs a request on a hosted model as one
  of the server's runs and returns its `NFKInferenceJob`. The name resolves as on the routes, a model
  that is not resident builds through admission and its wait, the run counts against the model's limits,
  and no unload takes the model during it. It works on a server that was never started or was stopped.
- The delegate reports such a run with `NFKServerRunRouteInProcess` as its route and an empty client
  address.

#### Values as JSON and files

- `NFKValueCoding` reads and writes requests, results, and single values in the native route's tagged
  JSON. The inline form carries every value in the JSON. The file form (`initWithDirectoryURL:`) writes
  images as PNGs that keep every byte, PCM as WAV, audio and video files as themselves, a MIDI sequence
  beside a Standard MIDI File of it, and large data and arrays as `.bin` and NumPy `.npy` files, named
  after their keys and read back in place.
- `valueOfType:fromFileURL:error:` and `valueOfType:fromJSONValue:error:` turn a file or a JSON value into
  what a model port of an `NFKModelValueType` takes.
- `+[NFKMIDISequence sequenceWithStandardMIDIFileData:error:]` and `sequenceWithContentsOfURL:error:` read
  a format-0 or format-1 Standard MIDI File, following its tempo map.

#### Admission makes room for a build

- `NFKInferenceServer` admits each hosted model's build against `admissionMemoryBudget`, or a smaller
  `memoryBudget` the app set on the model's catalog, and its reserve, beside what the other hosted models
  hold (`admitsModelsByMemory`, on by default). A catalog model whose residency is automatic builds at the
  residency planned for the room left: resident where it fits, else staged, paged, or streamed. An
  admitted build runs with that room as `+[NFKModelMemoryBudget currentBudget]`, set on its thread by the
  new `+[NFKModelMemoryBudget withCurrentBudget:perform:]`, so the catalog and an engine that sizes its
  placement from the current budget plan in it. A build that does not fit releases idle models, least
  recently used first, reported with `NFKServerModelEventReasonAdmission`, and then the runtimes' caches.
  A build that still does not fit waits up to `admissionWaitInterval` for a model to become releasable,
  then fails with `NFKModelCatalogErrorDoesNotFit`, its userInfo naming each model it considered and why
  under `NFKInferenceServerAdmissionModelsKey`.

#### Memory relief before a model is released

- `-[NFKInferenceServer relieveMemoryByteCount:completionHandler:]` frees memory in steps and stops once
  it has freed the bytes asked: idle models' conversation caches, their cached routed experts down to
  `expertCacheReliefFloor`, the runtimes' cached memory while nothing runs, and only then idle models,
  least recently used first. The runtimes go after the model caches because MLX holds what those free
  until it returns its cache. `NFKMemoryRelief` reports what each step freed, and a released model's event
  carries `NFKServerModelEventReasonRelief`. Memory-pressure unloading climbs the cache steps first and
  keeps a model when they free its bytes.
- `NFKInferenceBackend` gains the optional `releaseIdleConversationCaches` and
  `releaseExpertCacheByteCount:keepingByteCount:`. The MLX language and DeepSeek V4 backends implement
  both, Gemma 3 the conversation release, and Gemma 4 the expert release. `NFKServingRuntimeStatus` gains
  the optional `+cachedByteCount`.
  `NFKServerModelEventReasonAdmission` names a release that makes room for another model's build.

#### The audio-generation task

- `NFKModelTaskAudioGeneration` (`audio-generation`) names making sound effects and other audio from a
  description, beside `NFKModelTaskMusicGeneration`. Stable Audio Open lists both.

#### Plugin launches allow for a loaded Mac

- A plugin's hello may take 30 seconds, up from 10. The first launch of new plugin code waits on the
  system's assessment of it, which on a loaded Mac took longer than 10 seconds.
- `NFKPluginRegistry` sets `handshakeTimeout`, `verificationTimeout`, and `buildTimeout` for the processes
  it makes, and a change reaches the processes already made.

#### Plugin options set during a reload keep the reloaded version

- `-[NFKPluginRegistry setOptionValues:forPluginIdentifier:error:]` restarts a running plugin with the
  manifest the registry lists. Before, it restarted with the manifest its process last started, so values
  set while a reload's restart was under way restarted the plugin back onto the version it was leaving,
  and the next request failed with `NFKPluginErrorHandshakeFailed`.
- Setting the values a running process already holds leaves it running.
- A reload and an option change queue their restarts in the order they change the listed manifest.

#### Plugin options reach every plugin, defaults included

- A plugin's context carries the manifest's `default` for each plugin option the app left unset. Before,
  it carried only the values the app set.
- `-[NFKPluginService initWithManifest:pluginFactory:]` makes an executable plugin's plugin when the app's
  hello arrives, with the context an `objc` plugin receives, so an executable plugin reads its options.
  `NFKPluginService.plugin` is nil until then.

#### The plugin host keeps InferKit's whole public interface

- A release-built `inferkit-plugin-host` keeps every public constant and function, so an Objective-C
  plugin that names one the host never uses, such as `NFKCapabilityTextRecognition`, loads. Before, the
  release link dead-stripped those and the plugin failed to load.
- `NFKPluginRetainPublicInterface()` is what the host calls. An app that links InferKit statically and
  trusts plugins to run in its process calls it once.

#### Plugin status, start, and stop

- `-[NFKPluginRegistry statusForPluginIdentifier:]` reports a plugin's `NFKPluginStatus`: its process
  state, failure, pid, start time, version, and whether it runs in its own process or the app's.
  `statusHandler` and `NFKPluginRegistryStatusDidChangeNotification` deliver each change, whatever started
  the plugin, a signature refused at a start included.
- `startPluginWithIdentifier:` starts a plugin ahead of its first request and runs its signature checks
  then. `stopPluginWithIdentifier:completionHandler:` drains its runs in flight and ends its process; the
  next request starts it again. A plugin in the app's process refuses a stop with
  `NFKPluginErrorInProcessUnloadable`.
- A plugin can have a signature policy of its own (`setSignaturePolicy:forPluginIdentifier:`), and
  `addPluginsInDirectoryURL:signaturePolicy:errors:` gives a folder's plugins one.
- `+[NFKPluginSignaturePolicy signingTeamIdentifierOfCodeAtURL:error:]` reads the team that signed a
  bundle without loading it.

#### Downloads pause and resume

- `-[NFKDownload pause]` stops the transfer in flight and keeps its partial file, finishing in
  `NFKDownloadStatePaused` with `NFKDownloadErrorPaused`. The next download of the same files, in this
  process or after a restart, continues the partial with an HTTP Range request that the file's ETag
  guards, and starts it over when the file changed. The `NSProgress`'s pause pauses the download.
- `-[NFKDownload cancel]` on a paused download removes the partial files the pause kept and finishes
  it in `NFKDownloadStateCancelled`. A pause that arrives once every file is whole leaves the download
  to complete.
- `NFKDownloadStatus` reports kept partials (`partialPaths`, `partialByteCount`), and a source with only
  a kept partial reads as `NFKDownloadPresencePartial`. A removal plan removes a source's kept partials.
- A download's progress counts the bytes of the files already in the cache and of a kept partial as
  received, so a resumed download reports the share already present. The transfer rate counts only
  the bytes transferred.

#### A catalog build never runs on weights it did not read

- `-[NFKModelCatalog backendForModelIdentifier:options:error:]` refuses a variant whose source downloads
  files when they are not in the hub cache and no location is given, with
  `NFKModelCatalogErrorNotDownloaded`. Before, an MLX factory given no location built its network on
  initial values: a hosted Whisper "loaded" in 8 ms and transcribed with random weights.
- The hub cache locator finds a URL source's download (Whisper, YOLO, SwinIR, Real-ESRGAN, CLIP, SAM,
  Demucs) as it finds a Hugging Face snapshot, and locates a source only when every file it requires is
  present. `+[NFKModelCatalog hubCacheLocatorForCacheDirectoryURL:]` locates in a host's own cache.

#### Byte-level BPE: the Llama 3 and Nemotron patterns, NFC, and `ignore_merges`

- `NFKByteLevelBPETokenizer` takes two more pre-tokenizations: `llama3` (Qwen2's pattern with digits in
  runs of at most three, which Llama 3, Mistral's Tekken, and Granite 4.0 ship) and `nemotron`
  (o200k's case-pattern words without the contraction, and single digits).
- A `smollm` pre-tokenization isolates each digit, then splits each run between digits by the GPT-2
  pattern.
- The manifest's tokenizer spec takes `"normalizer": "nfc"`, which composes each segment under any
  pattern, and `"ignoreMerges": true`, which takes a pretoken the vocabulary holds whole as one token.

#### Breaking: `NFKInferKit.version` is `NFKInferKit.releaseVersion`

- The class property `version` overrode `+[NSObject version]`, the integer class version archiving
  reads, with a string, and Swift saw NSObject's `version()` function in its place. The release
  version is now `NFKInferKit.releaseVersion` in both languages, and `version` is removed with no
  alias, since an alias keeps the clash. `+[NFKInferKit version]` is NSObject's integer again.
- The server's status route, its Bonjour record, and the MCP handshakes keep their `"version"` field,
  which reads `releaseVersion`.

#### The API version

- `NFKInferKit.APIVersion` (`"major.minor"`), `APIMajorVersion`, and `APIMinorVersion` version the
  binary interface apart from the release version, starting at 1.0. The major version changes only on
  an incompatible change to the Objective-C interface or the C ABI, and the minor version counts
  additions. The promise covers the core and InferKitMLX's Objective-C interface, not InferKitMLX's
  Swift interface. `NFK_API_VERSION_MAJOR` and `NFK_API_VERSION_MINOR` record the headers a client
  compiled against. `Docs/installation.md` lists which change moves which number.
- `Tools/abi/check-abi.sh` holds a built framework to a baseline's binary interface: it reads both
  sets of public headers through clang, applies the API version rule to the differences, and loads the
  framework into a client compiled against the baseline headers to find every class, selector,
  conformance, constant, and function. The baseline is a framework, a git ref, or `current` (a
  self-check until 0.4.0, the first release with an API version, ships).

#### The package gains a C target and a plugin host

- `InferKitC` is a pure-C target the core depends on. `NFKAPIVersion.h` now holds
  `NFK_API_VERSION_MAJOR` and `NFK_API_VERSION_MINOR`, with the packed `NFK_API_VERSION`, and
  `NFKInferKit.h` imports it, so an Objective-C client reads the same macros as before.
  `NFKPluginABI.h` is the interface a C, C++, or Rust plugin implements, and `NFKInferKitC.h` the C
  interface a program calls InferKit through. The Objective-C umbrella imports neither.
- `inferkit-plugin-host` is the package's second product, a macOS executable that serves one plugin
  bundle out of the app's process. Its entitlement files ship beside it for the app that signs it.
- The plugin classes' headers are in the umbrella: `NFKPlugin`, `NFKPluginManifest`,
  `NFKPluginSignaturePolicy`, `NFKPluginLoader`, `NFKPluginProcess`, `NFKPluginBackend`,
  `NFKPluginService`, and `NFKPluginRegistry`. The next section describes their behavior.

#### Plugins are read, verified, loaded, and served

- `NFKPluginManifest` reads `Contents/Resources/inferkit-plugin.json` from a `.inferkitplugin` bundle
  without loading code, checks it against the bundle's `Info.plist` and executable, and writes it back as
  sorted JSON. A newer schema is `NFKPluginErrorUnsupportedManifestVersion`, a disagreement with the
  bundle `NFKPluginErrorManifestMismatch`, and any other problem `NFKPluginErrorMalformedManifest`
  naming the field. `checkCompatibilityWithAPIVersion:error:` needs the same major version and at least
  the manifest's minor version.
- `NFKPluginSignaturePolicy` checks code on disk for every architecture with strict validation, and a
  running process by its audit token. The default policy refuses ad hoc signatures and the development
  policy accepts them. A pinned team is proved by the certificate chain. A success is cached by cdhash
  and a fingerprint of the bundle's files, so a later edit is validated again.
- `NFKPluginLoader` loads an Objective-C bundle through its principal class and a C library through
  `nfk_plugin_entry`. It refuses a bundle that another account could change: the bundle, everything in
  it, and the folder that holds it must belong to the user or root and be writable by neither group nor
  others. It verifies the signature immediately before the code loads, and on every call for a plugin
  already loaded. An executable plugin
  is `NFKPluginErrorNotTrusted`, a bundle that defines an `NFK` class
  `NFKPluginErrorDuplicateRuntime`, and a second version of a loaded plugin `NFKPluginErrorLoadFailed`.
  Loading the same bundle again returns the same object.
- A C plugin's function table becomes an `NFKPlugin` whose backends are `NFKInferenceBackend`s. Large
  values cross as buffers, a result's buffers are used without a copy and freed through the plugin's
  `free_payload` when released, and progress, partial results, cancellation, and tools work as they do
  for an Objective-C plugin. A table of another plugin ABI major version is
  `NFKPluginErrorIncompatible`.
- `NFKPluginService` answers every protocol message for one plugin: hello, describe, build, prepare,
  run with progress and partial results, cancel, unload, release, status, callTool, ping, and shutdown.
  An unknown message with an id is `NFKPluginErrorProtocolUnsupported`. Result files outside the run's
  directory are copied into it.
- `inferkit-plugin-host` runs `NFKPluginHostMain`: it hands over its channel first, then checks the
  bundle's ownership and verifies its signature in its own process, then loads the plugin with the
  options the hello carries, and answers a refused load with its error. It takes every field of the
  app's signature policy: `--team-id`, `--requirement`, `--allow-ad-hoc`, and `--allow-unsigned`, which is
  for local development and needs `--allow-ad-hoc`.
- `NFKPluginProcess.verificationTimeout` (120 s) covers the plugin host's verification, and
  `handshakeTimeout` then covers hello, so a large bundle's verification does not fail the hello.
  Verification hashes every file the bundle's seal covers on each launch, so a plugin keeps large weights
  outside its bundle.
- A run waiting for one of a backend's run slots holds no thread, in the plugin process and in a C
  plugin loaded in process: 64 runs queued on one slot run in order on a handful of threads.
- `NFKPluginABI.h` states that an array of buffers strides by its first element's `struct_size`.
- The plugin's executable, `entry.executable` or else `CFBundleExecutable`, is a relative path with no
  "." or ".." component whose file, with symbolic links resolved, lies in the bundle's `Contents/MacOS`.
  Any other is `NFKPluginErrorManifestMismatch` when the manifest is read, and again immediately before
  `dlopen`, the bundle's load, or a launch, so nothing outside the bundle loads or runs.
- A load that fails before its code enters the process, such as a library `dlopen` refuses, is not
  remembered, so loading the bundle again after it is fixed succeeds. A failure after the code entered
  the process still answers the same error, since that code stays.
- A `teamIdentifier` that is not ten uppercase letters and digits refuses every signer with
  `NFKPluginErrorTeamMismatch`, and is never placed in a code requirement.
- A file a plugin's result names by path is checked with its symbolic links resolved, so a link inside
  the run's directory cannot name a file outside it.
- Every `struct_size` a C plugin writes is compared with the structure's size at plugin ABI 1.0, so a
  plugin built against a later minor version loads, and an array of buffers whose stride would misalign
  an element is refused. The sample C plugin strides a request's buffers by `struct_size`.

#### A plugin's process is supervised, and its models run as backends

- `NFKPluginProcess` verifies a plugin's code signature before it launches anything, launches the
  plugin host or the plugin's own program with its channel on descriptor 3, takes the socket the
  plugin hands over, checks that the process on the other end runs the verified code, and completes the
  hello exchange. A manifest model the plugin does not describe fails the start. `state` moves through
  NotRunning, Starting, Ready, Restarting, and Failed, and `failureError` names the reason.
- A process that exits fails its runs with `NFKPluginErrorProcessExited`, carrying the exit status or
  signal and the end of its standard error, and the next request launches it again. `crashLimit` exits
  within `crashLimitInterval` leave it Failed until `startWithError:`.
- `restartWithManifest:completionHandler:` holds new requests in order, lets the runs in flight finish
  on the old process (cancelling them after `restartDrainTimeout`), stops it, starts the new version, and
  hands it the held requests. A launch failure fails them with its reason.
- Every deadline the supervisor keeps fails with the new `NFKPluginErrorTimedOut`, naming the step and
  the limit: the bundle's verification (`verificationTimeout`), hello (`handshakeTimeout`), and a build
  or preparation (`buildTimeout`, 300 s by default, since either may load large weights). A build or
  preparation that times out fails only its own request and lets the next one go. Runs and tool calls
  have no deadline; a job's cancel, a stop, or the process's exit ends them.
- An idle process with no live backends exits after `idleExitInterval`, shortened under memory pressure
  by the formula `NFKInferenceServer` uses for idle unloads. `stopWithCompletionHandler:` fails the runs
  in flight with `NFKPluginErrorStopped` and stops the process with `NFKSubprocess`'s escalation.
  `logHandler` receives the plugin's log.
- `NFKPluginBackend` reads its keys and model information from the manifest without a process, starts
  the process on its first preparation or run, and builds its model again after a restart. A submitted
  job relays progress and partial results, and cancelling it cancels the run in the plugin. Large values
  travel in shared memory, result files land in a directory made for the run and removed with the
  result, and a plugin's error keeps its domain and code. `unload`, `isLoaded`, `residentByteCount`, and
  `peakByteCount` follow the plugin's replies and events, and releasing the backend releases the
  plugin's.
- `NFKPluginProcess.tools` calls the plugin's tools in its process.
- A process that exits during hello or describe fails the start at once with
  `NFKPluginErrorProcessExited`, its signal or status, and the end of its standard error.
- A frame that carries more descriptors than its header counts, or descriptors that arrive inside a
  frame, ends the channel with `NFKPluginErrorProtocolViolation`, and every descriptor it received is
  closed, so a plugin cannot pile up descriptors in the app.
- The plugin host is checked under the policy pinned to the team that signed the app, since the app's
  team signs the host. An app that names no team, and a policy that accepts ad hoc signatures, pin none.
- `NFKSubprocess` marks its standard-stream pipes close-on-exec as soon as it creates them, so a process
  another thread spawns during the launch inherits no end.

#### Sample plugins of every kind, and the C headers held to C99 and C++11

- `Tests/PluginFixtures/` holds a plugin of each kind: an Objective-C bundle, a C library that links
  nothing from InferKit, and a program that speaks the protocol by hand with Foundation alone. Each
  serves an `invert` model, a `slow` model that reports progress and honors cancellation, and an `echo`
  tool. The test suite builds, lays out, and signs them at test time, in any version it names.
- `Docs/agent-reference/plugins.md` ("Building plugins") gives the bundle layout, the compiler command
  for each kind, and the signing steps a plugin author follows.
- The test suite compiles `NFKPluginABI.h` and `NFKInferKitC.h` as C99 and as C++11 under `-pedantic
  -Werror`, and a program that uses every declaration of `NFKInferKitC.h` in both languages.

#### Installed plugins join the model catalog

- `NFKPluginRegistry` lists plugins in a model catalog from their manifests and loads no code:
  `addPluginAtURL:error:` and `addPluginsInDirectoryURL:errors:` add a bundle or a folder of them,
  `removePluginWithIdentifier:` removes one, and `manifests`, `manifestForModelIdentifier:`, and `tools`
  read them. `sharedRegistry` lists them in `NFKModelCatalog.sharedCatalog`.
- Each model joins the catalog as `<plugin id>/<model id>`, with engine `plugin`, the model's own
  identifier as its `registryName`, and `extensions.plugin` naming the plugin's identifier, version, and
  kind. A plugin that would replace a model the catalog lists, or a second bundle under one plugin
  identifier, is `NFKPluginErrorIdentifierInUse`. A bundle another account could change is refused when
  it is listed.
- The registry registers the `plugin` engine's builder, so `-[NFKModelCatalog
  backendForModelIdentifier:options:error:]` builds a plugin's model after the options, machine, and
  memory checks every model gets. `-[NFKPluginRegistry backendForModelIdentifier:options:error:]`
  returns the `NFKPluginBackend` itself. Neither starts the plugin's process.
- `reloadPluginWithIdentifier:error:` reads a new version from disk, updates the catalog, and restarts a
  running process with it while runs in flight finish; it returns before the restart ends.
  `reloadPluginWithIdentifier:completionHandler:` reports the restart's end or its error. A plugin the
  registry does not list is the new `NFKPluginErrorUnknownPlugin`.
- A tool name is unique across the listed plugins: a plugin that declares a tool another listed plugin
  declares is `NFKPluginErrorIdentifierInUse`, naming the tool and the plugin that holds it.
- `setOptionValues:forPluginIdentifier:error:` sets a plugin's own options, resolved against its
  manifest as model options are (`NFKModelCatalogErrorInvalidOptions` with `NFKModelOptionProblemsKey`),
  and `optionValuesForPluginIdentifier:` reads them. The plugin reads them from its context's `options`;
  a running process restarts to receive them.
- `sharedMemoryPrefix` on the registry and on `NFKPluginProcess` names a sandboxed app's app group. Hello
  then offers the `file-descriptors` capability and the prefix, so large values cross in app-group shared
  memory and files as open descriptors, with the temporary-file fallback kept.
- `setTrusted:forPluginIdentifier:` runs a plugin in the app's process from its next load, and the
  `NFKPluginInProcessWarning…` texts say what that costs. A trusted plugin whose manifest does not allow
  it, and every `executable` plugin, is `NFKPluginErrorNotTrusted`, for its backends and its tools
  alike.
- `hostExecutableURL` finds `inferkit-plugin-host` in the main bundle's `Contents/Helpers`, among its
  auxiliary executables, beside its executable, or beside the image that contains InferKit.
- A backend `NFKInferenceServer` unloads is freed by the unload. The idle unload, a lazy build, and a run
  each drain their own autorelease pool, so a plugin backend's process exits after its idle interval
  instead of living as long as the thread that last touched the backend. The plugin channel's and
  supervisor's queues drain a pool per block for the same reason.
- `NFKPluginSignaturePolicy` has value equality: two policies are equal when their four demands are.
- `Docs/plugins.md` is the guide to writing, signing, listing, trusting, and hosting plugins, with the
  `codesign` line for the embedded host and the rules for sandboxed apps.

#### Every plugin form, end to end

- `NFKPluginCompletenessTests` walks the three plugin kinds, an Objective-C bundle, a C library, and a
  program, through the registry: listing without loading code, inline and attached images and float
  buffers, a detection crossing as JSON both ways, progress, cancellation, a tool, unloading, the idle
  exit, a restart to a second version mid-run, trust in the app's process, signature and team refusals,
  the C API, and a server's idle unload. `Docs/plugins.md` lists what it proves.
- The sample plugins' `invert` model mirrors a detection under `region` into `detections`.
- `NFKPluginBackend.peakByteCount` keeps the most the backend has held. A build result's `peakBytes` and
  `residentBytes` count, a load raises the peak to at least the resident bytes, and a message that omits
  the peak or reports less no longer lowers it.
- A reload, or adding a plugin again, checks the stored option values against the new manifest: a key it
  no longer declares, and a value that no longer resolves, are dropped.
- The DocC catalog documents `NFKPluginABI.h` in the article "The C plugin interface".

#### Example plugins to copy

- `PluginExamples/` holds six plugins a plugin author copies as a starting point. Each folder has its
  sources, its `inferkit-plugin.json` manifest, an `Info.plist` template, a README, and a `build.sh` that
  builds the code from the source root, assembles the `.inferkitplugin` bundle in `build/`, and signs it
  ad hoc. None loads weights or touches the network when it runs, except the remote chat model, which
  calls its server. The folder ships in no distribution.
- `NewFamily-ObjC` introduces the `color-palette` family: `palette-5` and `palette-8` return an image's
  dominant colors by k-means under `NFKOutputStructured`, with a per-model `samples` option and a plugin
  option `order`. Its README states the family contract another plugin implements.
- `ExistingFamily-ObjC` joins that family with a median-cut model, and its README shows an app running
  every member of a family through `descriptorsInFamily:` and joining a family InferKit ships.
- `Filter-C` is a sepia and grayscale filter against `NFKPluginABI.h` alone: request and result buffers,
  progress, cancellation by polling, and the ownership of payloads and strings, with notes for C++ and
  Rust.
- `Tools-ObjC` offers two tools and no models, for an `NFKToolLoop` or an `NFKInferenceServer`'s MCP
  route.
- `RemoteService-ObjC` serves a `text-generation` model from an OpenAI-compatible server through
  `NFKRemoteBackend`, configured by the plugin options `baseURL`, `model`, and `apiKey`.
- `Executable-Swift` is a Swift program that links InferKit through a SwiftPM package and serves its own
  `NFKPlugin` with `NFKPluginService`, the form a plugin takes when it needs libraries the plugin host
  lacks.
- `Docs/plugins.md` points to the folder.

#### A C interface for programs that call InferKit

- `NFKInferKitC.h` is implemented. A C, C++, or Rust program builds a backend by its catalog identifier
  with a JSON object of options (`nfk_backend_create`), runs it with tagged JSON and buffers
  (`nfk_backend_run`), or submits the run with progress and completion callbacks (`nfk_backend_submit`,
  `nfk_job_cancel`, `nfk_job_free`). `nfk_catalog_copy_json` returns the shared catalog's manifest and
  `nfk_plugins_add_directory` adds a directory of plugins on macOS.
- A refused build reports the catalog's own domain and code: `UnknownModel`, `InvalidOptions`,
  `Unavailable`, `DoesNotFit`, `NoBuilder`.
- A request's bytes and IOSurfaces are wrapped without a copy, and a file buffer is read from its path or
  descriptor. A result carries every value with bytes as a buffer, so a C reader decodes no base64.
- Everything InferKit returns has its own `*_free`, and each accepts NULL. A job's callbacks run one at
  a time on a queue of its own at user-initiated quality of service. Its completion fires exactly once,
  and a cancelled run's completion waits until the backend no longer holds the request's buffers. After
  `nfk_job_free` returns no callback runs. No Objective-C exception reaches the caller.
- `nfk_job_free` on a job whose completion has not fired cancels the run and returns once the run no
  longer reads the request's buffers, so a caller frees them right after it: at once for a run that
  returned, and when the backend stops for one in progress. From inside the job's progress callback it
  waits the same way; from inside the completion it returns at once. A backend that ignores the
  cancellation holds it until its run ends, and InferKit logs a fault every 10 seconds of that wait.
- A partial result reaches the job's queue as copies, and the job keeps no partial, so nothing the job
  holds keeps a wrapper over the caller's memory. `NFKInferenceSubmit` drains the run's autorelease pool
  when the run ends, so a wrapper the backend autoreleased is released then.
- A request's `struct_size` is compared with `nfk_payload`'s and `nfk_buffer`'s sizes at version 1.0, so
  a program built against a later minor version runs. A result keeps the owner of the files its JSON
  names and none of the result's values, so an echoed request surface is released, with its read-only
  lock, when the run returns.
- `nfk_backend_copy_description` adds `residentBytes` and `peakBytes`, and `nfk_plugins_add_directory`
  reports the first bundle it skipped while it counts the others.
- `nfk_backend_prepare` loads a model ahead of its first run. `nfk_error_copy_details_json` returns an
  error's user info as JSON: a refused build's option problems (key, code, message, value), a `DoesNotFit`
  refusal's estimate and the options that fit, a plugin failure's underlying error, and every string and
  number, with values JSON cannot carry left out.
- A result or a partial carries InferKit's value classes as JSON objects tagged by class, never as keyed
  archives: `detection`, `keypoint`, `classification`, `audioSegment`, `midiSequence`, `midiNote`,
  `musicBeat`, `quadrilateral`, and `decisionAnswer`, with points as `{x, y}` and rectangles as
  `{x, y, width, height}`. A request may carry them in the same form. `NFKInferenceWireCoding` writes
  the form while `encodesValueObjectsAsJSON` is set and reads it always. The plugin channel writes it
  in both directions, so a C or executable plugin never receives a keyed archive and an Objective-C
  plugin reads either form. The HTTP route keeps its archives.
- The wire coding gains forms for two outputs it refused before: a dictionary keyed by numbers, as a
  Core ML classifier's probabilities by class index are (`numberKeyedDictionary`), and a Core ML
  `MLFeatureValue`, written as the value it holds. A Metal texture PNG cannot hold, such as the half or
  float image a Core ML model returns, crosses as a pixel buffer of its own format.
- The xcframeworks built by `Tools/xcframework/build.sh` and `build-mlx.sh` carry `NFKInferKitC.h` and
  `NFKPluginABI.h` beside the core's headers, and the module maps leave both out of the umbrella.
- `Tools/abi/check-abi.sh` covers the C interface under the API version, its callback typedefs included,
  and the plugin ABI as a section of its own under `NFK_PLUGIN_ABI_VERSION`.
- `Docs/c-api.md` gives the linking recipes for C, C++, and Rust, the ownership and threading rules, the
  request and result forms, and examples. The DocC catalog documents every C function.

#### Downloads are planned, observed, cancelled, and removed

- `NFKHFHub` plans a download before it starts: `planDownloadOfRepo:revision:paths:error:` (paths may
  be globs), `planDownloadOfURL:sha256:error:`, and `planDownloadOfModelSource:error:` return an
  `NFKDownloadPlan` with each file's size, its SHA-256 where the repository records one, whether the
  cache holds it, and the bytes still to fetch. Each has a `…completionHandler:` form.
- `downloadWithPlan:progressHandler:completionHandler:`, `downloadRepo:revision:paths:…`, and
  `downloadModelSource:…` return an `NFKDownload`: bytes received and expected per file and overall,
  the current file, the transfer rate, the time remaining, the state, an `NSProgress`, and `cancel`.
  A cancelled download leaves no partial file in the cache, a dropped transfer resumes with an HTTP
  Range request, and a plan larger than `cacheSizeLimit` or the volume's free space is refused before
  any transfer.
- A download made current on a thread (`performAsCurrent:`) collects every hub download that thread
  makes, so code that knows nothing of it reports its progress and stops when it is cancelled.
- A catalog variant's `NFKModelSource` downloads into the hub cache with one call. A source that needs
  a converter fails with `NFKDownloadErrorRequiresConversion`; a `system` or `none` source completes
  at once. A URL source caches under `<cache>/@url/<host>/<digest>/`.
- `downloadStatusForModelSource:` (and the repository and URL forms) reads complete, partial, or absent
  with the bytes on disk, from the cache alone.
- A completion record lists a download's files and the optional files the server refused
  (`recordCompleteDownloadOfRepo:revision:paths:absentPaths:error:`, `recordedAbsentPathsOfRepo:revision:`,
  `forgetRecordedAbsentPathsOfRepo:revision:error:`), so a layer that fetches file by file loads a
  cached release offline.
- `removalPlanForModelSource:error:` lists the files a removal deletes and the ones it keeps, each with
  its reason: a file another catalog model whose download is complete uses, or a link target something
  else needs. `removeFilesInPlan:error:` and its asynchronous form delete them all or none, return the
  bytes freed, keep a pin, and refuse with `NFKDownloadErrorInUse` while a download writes into the
  snapshot.
- A gated repository without an accepted token fails with `NFKDownloadErrorAuthenticationRequired`.
  Download failures are in the new `NFKDownloadErrorDomain`; a checksum mismatch, which was
  `kNFKError_InferenceBackendFailure`, is now `NFKDownloadErrorChecksumMismatch`.
- The access token goes only to the hub's own host.
- Every repository, revision, path, repository-listing entry, and URL file name names a place inside
  the cache. One that is empty or absolute, holds an empty, `.`, or `..` component, or holds a
  backslash or a NUL character is refused with `NFKDownloadErrorUnsafePath` before the hub reads,
  writes, or removes anything, and every write and removal checks that its location lies inside the
  cache folder. A folder inside the cache that links to a place outside it is refused unless
  `followsFolderLinksOutOfCache` is set; a cache folder that is itself a link, and file links inside a
  snapshot, stay usable.
- A revision is one cache folder: `/` in it is stored as `%2F`, so `refs/pr/1` caches at
  `<repo>/refs%2Fpr%2F1` and a revision `main/x` no longer nests inside `main`.
- A transfer stops with `NFKDownloadErrorSizeMismatch` once it streams past the file's listed size,
  the length the server announced, or, for a file of unknown size, the cache volume's free space.
  `NFKHFHub.maximumFileByteCount` lowers every limit.
- A downloaded file whose size differs from its listed size fails with `NFKDownloadErrorSizeMismatch`
  and is not kept. A URL source's listed size takes precedence over the server's HEAD answer.
- A removal keeps a file that a link in another snapshot resolves to, and the target of a removed link
  when that target is a file of another snapshot, so the other snapshot stays complete.
- A catalog file that names its own repository, revision, or URL downloads from there and caches in
  that repository's or URL's snapshot. A model's plan, status, and removal cover every repository its
  files come from, and removing an adapter keeps the base-repository files another complete model
  uses.
- `trimCacheToSizeLimitWithError:` and the eviction after each download skip a snapshot an unfinished
  `NFKDownload` writes into, including between its files, and `removeCachedRepo:revision:error:`
  refuses one with `NFKDownloadErrorInUse`. Each `downloadRepo:revision:path:sha256:error:` call keeps
  its snapshot in use while it runs, and `holdSnapshotOfRepo:revision:error:` returns an
  `NFKHFHubSnapshotHold` that keeps one in use across calls until it is invalidated.

#### A catalog of the models a process can run

- `NFKModelCatalog` lists `NFKModelDescriptor`s: each model's engine and how it is built (a registry
  name or a provider class), its tasks, its inputs and outputs typed for a user interface, its
  settings with their kinds, ranges, choices, and defaults, its releases with download, resident, and
  peak byte counts, the license of its weights, and the operating system, processor, and memory it
  needs.
- The shared catalog loads from provider classes adopting `NFKModelDescriptorProvider`, looked up by
  name: `NFKAppleModelDescriptors`, `NFKMLXModelDescriptors`, `NFKFoundationModelsDescriptors`,
  `NFKAppleSwiftModelDescriptors`, and any `registerProviderClassName:` adds. A package that is not
  linked contributes nothing.
- A catalog reads and writes a JSON manifest (`schemaVersion` 1, `kind` `"inferkit.model-catalog"`),
  the shape a plugin ships its descriptors in. A newer schema version is refused. Every object keeps
  the fields it does not know in `extensions` and writes them back, and the vocabularies
  (`NFKModelVocabulary.h`) are plain strings a plugin extends. `Docs/model-catalog.md` documents
  every field.
- `NFKModelValueTypeForKey` and `NFKModelValueTypeForOutputKey` give the value type of every core
  request and result key.
- `+[NFKModelDescriptor descriptorWithIdentifier:derivedFromBackend:]` describes a backend an app
  builds from the keys it declares. `NFKInferenceBackend` gains the optional `supportedOutputKeys`,
  the result keys a backend writes, beside `supportedInputKeys` and `supportedParameterKeys`.
- Every core backend declares `supportedOutputKeys`, the remote ones included. `NFKInferenceServer` lists
  a hosted model's outputs as `outputs` in its description, and `NFKRemoteInferKitBackend` and
  `NFKBalancedBackend` read them back.
- `NFKAppleModelDescriptors` describes the Apple-framework engines (engine `apple`): one descriptor per
  engine and task, built by `+backendNamed:`, with the operating system each needs.
- A file can come from another repository than its variant's source: `NFKModelFile` gains `repository`,
  `revision`, `URL`, and `overridesSource` (JSON `"repository"`, `"revision"`, `"url"`).
- A variant can carry its own license (`NFKModelVariant.license`, JSON `"license"`), and
  `-[NFKModelDescriptor licenseForVariant:]` reads the one that applies.
- `NFKModelTaskDecision` (`"decision"`) names the task of a model that answers typed questions about a
  state.
- A manifest is refused when it repeats an identifier: two models with one `id`
  (`NFKModelCatalogErrorMalformedManifest`), or, within a model, two inputs, outputs, or options with one
  `key`, two variants or presets with one `id`, or two stages of a variant with one `id`
  (`NFKModelCatalogErrorMalformedDescriptor`). The error names both entries.
- Data that is not valid JSON fails with the parser's account in the description and its error as
  `NSUnderlyingErrorKey`.
- A stage's `layerCount` is at most `NFKModelStageFacts.maximumLayerCount` (4096). A manifest with more
  is malformed, and the initializer clamps the count to that range.
- `NFKModelStageFacts.layerByteCountByPrecision` (JSON `layerBytesByPrecision`) states the bytes of a
  stage's repeated layers together, and a streamed estimate counts the stage's bytes outside its layers
  as its bytes less these. Before, every layer counted as the largest one, which understated a stage
  whose layers differ in size: Nemotron Nano 2's streamed estimate read 1.85 GB against the 2.94 GB its
  embedding, output projection, and two layers in flight hold. The designated initializer takes
  `layerByteCountByPrecision:`. The MLX catalog's measurements record the total for every variant with
  repeated layers.

#### Load options, memory estimates, and building from the catalog

- A descriptor's settings are its `options` (JSON `"options"`). `loadOptions` and `requestOptions` split
  them by stage, and a descriptor with several variants derives an `NFKModelLoadOptionVariant` choice.
- An option gains `requirements` (JSON `"requires"`), `propertyKeyPath` (`"property"`, a backend
  property the build sets by key-value coding), and `memoryBytesPerUnit`. A choice gains `requirements`,
  a `memory` figure, and `memoryByVariant`. `NFKModelRequirements` gains `requiredFeatures`
  (`NFKModelFeatureAppleSilicon`, `NFKModelFeatureNeuralAccelerators`), `unmetReason`, and
  `problemForHardwareProfile:`.
- `NFKModelMemory.h`: a variant's `memoryFacts` record its stages' bytes per precision, quantizable
  elements, routed experts, repeated layers, and key-value cache per position, and a descriptor's
  `memoryModel` names the options that change them. `estimatedMemoryForOptions:memoryBudget:error:`
  computes what a combination holds resident and at its peak, and `constraintsForHardwareProfile:` and
  `constraintsForOptions:memoryBudget:` say which choices fit a machine, which one is required, and the
  largest context length that fits, each with a sentence and its numbers. Up to 4096 combinations are
  enumerated in full; past that, each choice is judged alone and `exhaustive` is NO. A draft model
  counts its weights and its own key-value cache. `descriptorByDerivingMemoryFigures` fills each
  choice's figure, and `automatic` takes none, because its memory depends on the machine.
  `descriptorByDerivingMemoryFiguresInCatalog:` looks the drafts up in a given catalog, which a provider
  uses inside `+modelDescriptors` while the shared catalog loads it.
- `NFKModelMemoryBudget` (0.85 of the recommended working set) and the residency planner
  (`NFKModelStageFootprint`, `NFKModelResidencyPlan`, with `NFKModelResidencyAutomatic`) move to the core,
  with the MLX planner's arithmetic and refusal sentences. A refusal names the budget it compares
  against, 0.85 of the working set, as "against a 27.2 GiB budget".
- The reserve a budget keeps beside the weights scales with it: 4 GiB (`maximumReserveByteCount`) from a
  budget of 8 GiB, and half the budget below it (`reserveByteCount`,
  `+reserveByteCountForBudgetByteCount:`), so a machine whose budget is under 8 GiB, such as a 6 to 8 GB
  iPhone or iPad, fits a model of up to half its budget. Each refusal names the reserve of its
  budget, as "plus a 1.7 GiB reserve, against a 3.4 GiB budget".
  `+leastBudgetByteCountHoldingByteCount:` gives the least budget that holds a byte count, and
  `minimumMemoryBytes` follows the rule, so a variant whose largest stage is under 4 GiB states a
  smaller figure.
- `NFKModelOptions.h`: `problemsWithOptions:stage:` and `resolvedOptions:stage:error:` check option values,
  convert strings such as `"8192"` and `"true"`, and fill defaults. `NFKModelCatalogError` gains
  `InvalidOptions`, `UnknownModel`, `NoBuilder`, `Unavailable`, and `DoesNotFit`.
- `NFKModelBuilding.h`: `-[NFKModelCatalog backendForModelIdentifier:options:error:]` builds a backend from
  a model's identifier and options. It refuses options that do not resolve, a model this machine cannot
  run, and a combination that does not fit the memory budget unless `NFKModelLoadOptionIgnoreMemoryBudget`
  is YES. The refusal names the nearest combination that fits (`NFKModelMemoryFittingOptionsKey`,
  `NFKModelMemoryFittingEstimateKey`), or the smallest need when nothing fits. The catalog's
  `memoryBudget` is the budget it checks against: this machine's, or one an app sets for a known host.
  A provider class, an engine's `NFKModelBackendBuilding` builder, or the descriptor's provider class
  builds it, and `NFKDefaultedBackend` fills the request defaults. `NFKAppleModelDescriptors`
  builds its engines through it.
- `NFKModelPreset.h`: a descriptor's `presets` are named load options and request defaults, reached as
  `model@preset`; `NFKModelNameSplitAtPreset` and `NFKModelToolName` map the names.
- `NFKInferenceBackend` gains the optional `loadOptionValues`, read by `NFKInferenceLoadOptionValues`.
  The values are the requested options with defaults filled. `NFKModelInfoResidency` reports in
  `modelInfo` how the load held the weights, such as `paged` for an automatic load that paged.
  `NFKHardwareProfile` gains `isAppleSilicon`, `operatingSystemName`, `operatingSystemVersion`, and a
  snapshot (`dictionaryRepresentation`, `+profileWithDictionary:`).

#### Resolving a Hugging Face repository before it downloads

- `NFKModelResolver.h`: `NFKModelResolver` reads a repository's commit, model card, file listing,
  `config.json`, and safetensors headers, with no weights downloaded, and answers with an
  `NFKModelResolution`: the route that runs it, its verification, the descriptor, the download size, the
  memory estimate against a budget, and one reason per route passed over.
  - `NFKModelRouteCatalog` → a shipped variant reads the repository. Verification `measured`. A
    repository named at the variant's revision resolves with no network request.
  - `NFKModelRouteFamily` → a shipped model's loader reads the repository's configuration. Verification
    `configCompatible`.
  - `NFKModelRouteCoreMLPackage` → the repository holds a Core ML language model with the
    `Tools/inferkit-convert` manifest, which `NFKCoreMLLanguageBackend` runs (engine `coreml`).
    Verification `external`.
  - `NFKModelRouteLocalServer` → a model server on this machine holds the repository, or Ollama pulls its
    GGUF (engine `local-server`). Verification `external`. The resolution's `NFKModelResolutionAction`
    says `use` or `pull` on the server at its `baseURL`; the resolver performs neither, and a host asks the
    user before a pull.
  - Every route after the first resolves only when `allowsUnverifiedRoutes` is YES, and a route's
    refusal passes to the next route: a GGUF repository with no `config.json` reaches the local server.
  - `NFKModelRouteConversion` → no route runs the repository, and `Tools/inferkit-convert` converts its
    architecture (`+[NFKModelResolver convertibleModelTypes]`). Verification `conversionRequired`, no
    descriptor, `isResolved` NO; the action (kind `convert`) holds the `convert.py` command for the
    resolved commit. The hint needs safetensors weights and follows no consent refusal.
- `Tools/inferkit-convert/convert.py --revision` converts a branch, tag, or commit of a hub repository.
- `NFKModelSanityCheck.h`: `NFKModelSanityCheck` runs one greedy generation on a built backend and reports
  empty, garbled, and looping output (`NFKModelSanityResult`, `NFKModelSanityFinding`), a check for a model
  resolved through a route no reference measured. It is never a parity figure.
- The core registers builders for the `coreml` and `local-server` engines (`NFKModelEngineCoreML`,
  `NFKModelEngineLocalServer`), so a resolved Core ML or local-server descriptor builds through the
  catalog. The resolver's `localServers` lists the servers asked, `+[NFKRemoteProvider localProviders]`
  by default; none is asked without the opt-in, and one that requires a key is skipped. New refusals: `NFKModelResolutionErrorNoServer`, `NFKModelResolutionErrorUnsupportedPackage`.
- A refusal is an `NSError` in `NFKModelResolutionErrorDomain` with the route and the shipped model it
  concerns in its `userInfo`. A failure to read the repository (a transport failure, a revision or a file
  the hub does not serve) fails the call with the hub's error. A refused read is the gated refusal, which
  also covers a misspelled name: without a token, the hub answers a missing repository and a private one
  alike. The resolution and the resolved descriptor carry themselves as JSON values, so an app saves a
  resolved model and adds it to a catalog at launch with no network request.
- `NFKModelDescriptorProvider` gains the optional `+descriptorForRepository:matchingDescriptor:error:`,
  which the class that supplied a matching descriptor answers.
- A descriptor gains `modelTypes` (JSON `"modelTypes"`): the `config.json` `model_type` values its loader
  reads. The manifest's `schemaVersion` is 2; a reader takes 1 and 2.
- `-[NFKHFHub safetensorsHeaderOfRepo:revision:path:error:]` reads a safetensors file's header by two
  range requests, or from the cache, without its tensors.

#### Serving catalog models under presets and aliases

- `-[NFKInferenceServer addModelWithIdentifier:options:catalog:forModelName:error:]` hosts a catalog model
  by identifier (or `identifier@preset`) and options. The options are checked when the model is added,
  and the catalog's build entry builds it on the first request, checking the machine and the memory
  budget then and on every rebuild. `modelCatalog` names the catalog (the shared one by default).
- `addPreset:forBaseModelName:error:` serves a hosted model as `base@preset`. A preset that sets only
  request defaults is an alias of the base. A preset that sets load options is compared with the base's
  and its other presets' load options by `canonicalLoadOptionsKey:`: equal options share that model's
  backend, and different ones become a model of their own with its own load and residency.
  `addAlias:forModelName:requestDefaults:error:` serves a hosted model under a second name;
  `removeAlias:`, `aliasNames`, and `modelNameForAlias:` manage them.
- Every route resolves its `model` field in one place: a hosted model or an alias, then `base@preset`
  split at the last `@` where `base` is a hosted catalog model and `preset` a suggested preset of its
  descriptor that sets only request defaults, which needs no setup. Any other name stays whole, so
  `claude-3@20240620` reaches a model hosted under exactly that name.
- Replies name the model as the request sent it, and every run reply carries `X-InferKit-Base-Model` and
  `X-InferKit-Preset` (`NFKServerLoad.baseModelName`, `presetIdentifier`). The native reply adds `model`,
  `base`, `preset`, and `loadOptions`. Each model's status and `/v1/models` entry adds `catalogModel`,
  `loadOptions`, `base`, `preset`, and `aliases`; the model list includes the aliases, and the status
  route lists them with their models and defaults (`NFKServerModelStatus.catalogModelIdentifier`,
  `loadOptions`, `baseModelName`, `presetIdentifier`, `aliasNames`; `NFKServerStatus.aliases`).
- `addToolForModelName:outputModality:purpose:error:` serves a model as an MCP tool named
  `NFKModelToolName` of its name, running in the model's queue. `modelNameForToolName:` reads the
  table, and a second model whose tool name is already a served tool's is refused with the new
  `NFKInferenceServerErrorNameConflict`.
- `GET /v1/inferkit/catalog` answers the server's catalog as a manifest, and `POST /v1/inferkit/estimate`
  answers a model's memory estimate and constraints against the server's budget; with
  `reportsHostDetails` NO it answers the estimate alone, without the budget or the constraints. The
  status route's host object carries the machine's `NFKHardwareProfile` snapshot (`NFKServerHostStatus.hardwareProfile`).
  `NFKRemoteInferKitBackend` reads the three with `fetchModelCatalogWithError:`,
  `fetchMemoryEstimateForModelNamed:options:constraints:error:`, and
  `fetchServerHardwareProfileWithError:`.

#### MCP servers launched as programs

- `NFKMCPClient` speaks MCP's stdio transport on macOS.
  `initWithCommand:arguments:environment:workingDirectoryURL:` takes what
  `claude mcp add --transport stdio NAME -e KEY=value -- command args` takes. The first call launches
  the server, and the client lists and calls its tools through the same API it uses over Streamable
  HTTP. The client answers the server's `ping` and refuses its other requests with JSON-RPC error
  `-32601`.
- Every request has a deadline: `timeout` (600 s) for a tool call, and `protocolTimeout` (30 s) for
  `initialize`, `ping`, and `tools/list`. A request past its deadline returns
  `kNFKError_RemoteUnreachable`, and over stdio the client also sends `notifications/cancelled`.
  A server that exits fails every pending call with `kNFKError_RemoteUnreachable`, naming its exit
  status or signal and its last log line. It stays down, and later calls fail the same way, until
  `connectWithError:` launches it or `NFKSubprocessRestartPolicyOnCrash` relaunches it; the client
  initializes a new session with the relaunched process.
- A stdio server inherits only `HOME`, `LOGNAME`, `PATH`, `SHELL`, `TERM`, `USER`, `TMPDIR`, `LANG`,
  and `LC_ALL` (`defaultInheritedEnvironmentVariables`), then the variables given, as the MCP
  reference SDKs do, so a third party's server does not see an application's credentials.
  `inheritsFullEnvironment` passes the whole environment.
- `transport` names the client's transport, and `endpointURL` is nil over stdio.
  `pingWithError:` sends `ping`. `disconnect` ends an HTTP session with DELETE, or stops a stdio
  server.
- `NFKSubprocess` launches and supervises a program on macOS: an argument array with no shell, an
  inherited or clean environment, and a working directory. Its standard output arrives line by line,
  its standard error is kept in a bounded buffer and forwarded line by line, and writes block while
  the child's pipe is full. A bare command name that `PATH` does not hold is searched in the
  directories `NFKAgentCLI` searches (Homebrew, `~/.local/bin`, the npm-global, Bun, Volta, Cargo,
  and nvm bins), and a command found nowhere fails with an error naming every directory searched.
  `inheritedEnvironmentVariables` limits what the child inherits; by default it inherits everything. `stop` closes standard input, then sends SIGTERM, then SIGKILL, to the
  child's own process group. `restartPolicy` relaunches a crashed process with a doubling delay, up
  to `maximumRestarts` times in a row. `stateHandler` reports starting, running, exited (with the
  exit status or signal), and a failed launch (with its reason). An `NFKMCPClient`'s
  `serverProcess` is one.
- `NFKSubprocess` reaps a child whose exit event arrives before `waitpid` reports it. It retries the
  reap until it succeeds, where it used to leave the child a zombie and the subprocess Running for
  good: measured as 8 short `codesign` runs in 16,000 started on six threads at once, and the cause of
  the test fixtures' 300-second `codesign` timeouts.

#### A backend frees its model and keeps its configuration

- `NFKInferenceBackend` gains four optional members: `unload` frees the model's weights and caches,
  and the next run or `prepareWithError:` loads them again; `isLoaded` reports whether the model is in
  memory; `residentByteCount` is what the loaded model holds, measured at load; `peakByteCount` is the
  most the load needed at once.
- An unload never cuts a run. With runs in flight it returns at once, and the last run to end frees
  the model. A backend that cannot load its model again keeps it and reads as loaded.
- `NFKInferenceUnload`, `NFKInferenceIsLoaded`, `NFKInferenceResidentByteCount`, and
  `NFKInferencePeakByteCount` reach the members on any backend. `NFKModelInfoResidentBytes` and
  `NFKModelInfoPeakBytes` carry the figures in `modelInfo`.
- A server reports `resident_bytes` and `peak_bytes` in each model's `residency` object, read as
  `NFKServerModelStatus.residentBytes` and `peakBytes`. A backend that measures its own load gives
  them; for any other, the server reads the allocated memory of each linked runtime around the build,
  through the new optional `NFKServingRuntimeStatus` members `allocatedByteCount`,
  `peakAllocatedByteCount`, and `resetPeakAllocatedByteCount`.
- A server unloads a backend before it releases it, and when a model is removed or replaced, so a model
  another object also holds frees its memory.

#### Models as tools

- `NFKInferenceTool` is a tool a language model calls: a name, a description, a JSON Schema for the
  arguments, and a handler. `invokeWithArguments:` checks the schema's required properties and
  top-level types before the handler runs, and turns a failure into an error result the model reads.
  `NFKToolResult` carries the text the model reads, the images it is shown, and the outputs the
  application keeps.
- `NFKBackendTool` makes any backend a tool, so one model calls another: a remote Claude model calls
  a local language model, and a local model calls a speech or image generator. Its default
  description states what the tool does, when to use it (`purpose`), and what comes back, for each
  output modality. Arguments named for the core's keys become those inputs and parameters.
- `NFKToolLoop` runs a tool conversation with any backend that returns `NFKOutputToolCalls`: it offers
  the tools, runs each call, returns each result, and repeats until the model answers, up to
  `maximumTurns`. It returns the conversation (`NFKOutputMessages`), each call with its result
  (`NFKOutputToolInvocations`), and the usage summed over the turns. It adopts `NFKInferenceBackend`,
  so a server hosts it and its job streams and cancels.
- A tool conversation keeps the OpenAI chat shape under `NFKInputMessages`. `NFKAnthropicBackend`,
  `NFKRemoteResponsesBackend`, and `NFKGeminiInteractionsBackend` convert its calls and answers to
  their provider's form. Each chat backend returns its reply as the next assistant turn under
  `NFKOutputAssistantMessage`, with its own record under `NFKMessageMetadataKey`, and replays that
  record to the endpoint that wrote it: Claude's signed thinking, Gemini's thought signatures, the
  Responses reasoning items, and DeepSeek's `reasoning_content` return intact. `NFKToolMessages`
  builds the turns for a caller that runs its own loop.
- The native route carries `NFKToolResult` and `NFKToolInvocation`, so a served tool loop's result
  crosses to another machine with the media its tools made.
- `NFKInferenceServer` serves the tools added with `addTool:` over the Model Context Protocol at
  `/mcp` (Streamable HTTP: `initialize`, `ping`, `tools/list`, `tools/call`, batches, and
  notifications). Claude Code, Claude Desktop, and other MCP clients reach a local model as a tool.
  Only the added tools are listed. A call's text, the images it shows the model, and the audio it
  generates come back as MCP `text`, `image`, and `audio` content, a video as an embedded resource,
  and structured output as `structuredContent`. The route takes the server's key, and refuses a
  browser request whose `Origin` names another host. `MCPInstructions` tells a client's model about
  the server, and `localMCPURL` names the endpoint.
- `NFKMCPClient` reads any MCP server's tools as `NFKInferenceTool`, over JSON or event-stream
  replies and with the session a server assigns, so `NFKToolLoop` offers a remote server's tools to
  any model. A remote tool's audio and video arrive as asset files, and its images as images.
- `NFKAgentCLI` registers an MCP server with a coding agent's command-line tool on macOS by running
  the tool's own `mcp` commands: Claude Code (`claude`), Codex (`codex`), Gemini CLI (`gemini`),
  Qwen Code (`qwen`), and Google's Antigravity (`agy`).
  `linkServer:name:scope:bearerTokenEnvironmentVariable:error:` registers a running server's
  `localMCPURL`, leaves a current registration alone, and replaces one that names another URL.
  `MCPLinkNamed:scope:error:` reads a registration back as an `NFKAgentMCPLink` (its URL, its token
  variable, and whether the agent's check reached it), and `unlinkMCPServerNamed:scope:error:`
  removes it. A token goes by environment variable name, so no key lands in a command line or an
  agent's configuration.
- `NFKParameterMCPServers` hands public MCP servers to a provider that calls them itself: Claude's
  MCP connector (`mcp_servers` and an `mcp_toolset` each, under the `mcp-client-2025-11-20` beta) and
  the Responses API's `mcp` tool, without an approval round trip. What the service ran comes back
  under `NFKOutputServerToolResults`, Claude's `mcp_tool_use` blocks included.
- `NFKToolMessages` gives a backend outside the core the same turns: `assistantMessageWithText:…`
  records a backend's own form of a turn, `recordOfMessage:format:source:` reads it back, and the tool
  turn's name, text, error flag, and images are read through the class.

#### OpenCode Zen and Go

- `NFKRemoteProvider.openCodeZen` (`opencode`, `https://opencode.ai/inference/v1`) and
  `openCodeGo` (`opencode-go`, `https://opencode.ai/inference/go/v1`) reach OpenCode's two
  gateways with one key. Each serves a model on its maker's protocol, so a provider now carries
  `modelAPIStyles`, the routes that differ from its `apiStyle`, read through
  `apiStyleForModelName:` and `endpointURLForModelName:`. `backendForProvider:apiKey:modelName:`
  builds the backend the model's route names. The presets carry OpenCode's published table of
  2026-10-13; a model it does not list goes to chat completions.
- `NFKRemoteAPIStyleOpenAIResponses` routes a model to `NFKRemoteResponsesBackend`, whose factory
  now answers for both OpenCode presets.
- `NFKRemoteAPIStyleGeminiGenerateContent` routes a model to `NFKGeminiGenerateContentBackend`;
  OpenCode Zen serves its Gemini models this way.
- `providerWithAPIStyle:forModelName:` routes one model by hand, for a model added after the
  release or a route that changed.

#### Alibaba Model Studio and the Qwen-Audio voices

- `NFKRemoteProvider.modelStudio` (`modelstudio`, `https://dashscope-intl.aliyuncs.com/compatible-mode/v1`)
  reaches Alibaba Model Studio in its Singapore region through chat completions. A key is bound to
  its region, so another region is the preset re-pointed with `providerWithBaseURL:`.
- `NFKRemoteSpeechAPIStyleModelStudio` speaks the Qwen-Audio TTS models (`qwen-audio-3.1-tts-plus`,
  `qwen-audio-3.1-tts-flash`, and the 3.0 pair) through Model Studio's `SpeechSynthesizer` route.
  Options travel inside its `input` object, `instructions` as `instruction` and `speed` as `rate`; the
  backend fetches the signed audio URL the reply names, without the API key, and streams base64
  frames under `X-DashScope-SSE`.
- A streamed speech event spread over several `data:` lines is joined before it is read.

#### Gemini's generateContent API

- `NFKGeminiGenerateContentBackend` calls `POST {models}/{model}:generateContent` with the key as
  `x-goog-api-key`, and streams through `streamGenerateContent` with `alt=sse`. A system turn becomes
  `systemInstruction`, the media ride as `inlineData` parts, a tool answer is a `functionResponse`
  part, and the model's parts come back under `NFKOutputAssistantMessage` with their thought
  signatures, which the API requires on the next turn.
- The contract keys map onto `generationConfig`: `NFKParameterReasoningEffort` becomes a thinking
  level or budget with thought summaries under `NFKOutputReasoning`, and `NFKParameterJSONSchema`
  becomes `responseFormat.text`. Grounding and recitation sources come back under
  `NFKOutputCitations`, and a blocked prompt or a withheld reply fails with
  `kNFKError_InferenceRefused`.
- `backendForProvider:apiKey:modelName:` builds it for the `gemini` preset and for OpenCode Zen, whose
  Gemini models `NFKRemoteProvider` now routes to it.
- `safetySettings`, `toolConfig`, `cachedContent`, `labels`, `serviceTier`, and `store` go at the top
  of the request under their own names; every other parameter goes into `generationConfig`.

#### Gemini's voice library

- `NFKGeminiVoiceLibrary` reaches the Gemini API's Voices endpoint (`/v1beta/voices`). It lists the
  prebuilt and custom voices by filter across every page, looks one up, designs and stores a voice
  from a description, replicates one from a recording and a consent clip, and deletes a stored one.
  Each voice is an `NFKRemoteVoice` whose identifier `NFKGeminiInteractionsBackend` speaks with.
  `voiceLibraryForProvider:apiKey:` builds it for the `gemini` preset.
- `NFKRemoteVoice.sampleAudioData` is the preview clip a service returns inline with a voice, decoded.
- `NFKGeminiInteractionsBackend` sends a two-speaker reply's `speakers` parameter as `speech_config`
  `{speakers: […]}`, the multi-speaker form Google documents, rather than a bare array. A `speakers`
  dictionary passes through as written.

#### Gemini's agents, long decode, and Live models

- `NFKGeminiInteractionsBackend.agentName` runs one of Google's agents in place of a model, in the
  background with `agent_config`: Deep Research (a cited report, with thinking summaries when
  `NFKParameterReasoningEffort` is set) and Antigravity (`antigravity-preview-09-2026`, a coding agent
  in a hosted sandbox on `modelName`, for example `gemini-4-argon`). The sandbox's id comes back
  under `NFKGeminiOutputEnvironmentIdentifier`.
- `NFKGeminiEnvironmentStore` reaches the Gemini API's environments (`/v1beta/environments`): it lists
  the sandboxes and their files, downloads a file or a directory as a tar archive, writes a file or
  unpacks an archive into one, and deletes a sandbox. An STL mesh an Antigravity agent writes from a
  CAD script is read back this way. `environmentStoreForProvider:apiKey:` builds it for the `gemini`
  preset and honors the provider's pin.
- `NFKGeminiInteractionsBackend` sends `NFKParameterMCPServers` as `mcp_server` tools, sends
  `service_tier`, `safety_settings`, `webhook_config`, `labels`, `store`, `environment`, and
  `agent_config` at the top of the interaction, sends a `processing` parameter on each video block,
  and reads a thought's `summary`. `NFKParameterMaxTokens` above 65536 runs in the background as a long
  decode, its text joined across every hop.
- A background interaction (an agent, a long decode, or `runsInBackground`) waits at most
  `backgroundTimeout` seconds (3600 by default), then is cancelled on the service and fails. A failed
  poll is polled again; three in a row end the wait with an error that names the stored interaction.
- `NFKGeminiGenerateContentBackend` continues a reply that ends with `finishReason: CONTINUATION` by
  resending the request with its `continuationToken`, streamed or not, and joins the hops into one
  reply. A reply that ends at `MAX_TOKENS` is not continued. A reply that asks to continue without a
  token, repeats a token, or is still continuing after 64 hops fails with
  `kNFKError_InferenceBackendFailure`.
- `NFKRealtimeSession`'s Gemini Live follows `interactionStatus`, so `turnHandler` waits for an
  extended-thinking model to return to idle; thoughts arrive as `NFKRealtimeTextKindReasoning`, and
  interim input transcripts as partial ones. A transcribe model (`gemini-3.5-transcribe-live`) answers
  in text only, and a translate model (`gemini-3.5-live-translate-preview`) takes
  `translationConfig`. An ephemeral `auth_tokens/…` key connects to the constrained endpoint.
  `mediaHandler` receives the non-audio media the service streams, and `resetMusicContext` sends
  Lyria's `RESET_CONTEXT`.

#### Claude Sonnet 5.5 structured output

- `NFKAnthropicBackend` asks Claude Sonnet 5.5 for a JSON schema through `output_config.format`,
  because the model refuses a forced `tool_choice` with HTTP 400, as Claude Opus 5.5 does.

#### Typed decisions from OpenAI's Decisions API

- `NFKOpenAIDecisionsBackend` calls OpenAI's Decisions API (`POST /decisions` on the `openai` preset).
  It reads the request `NFKTypeSafeBackend` reads and returns the same `NFKDecisionAnswer`s, so a
  feature moves between Jev, OpenAI, and the on-device decision models by swapping the object. A
  noul is sent as the service's predicate, and each question is named by its identifier. An image
  beside the state rides as an inline PNG data URL. `backendForProvider:apiKey:modelName:` builds it
  for the `openai` preset; the model is required, and `gpt-6-luna` is the one the service accepts.
- `NFKDecisionAnswer` reads the Decisions API's shapes beside Jev's: a `predicate` answer fills
  `probability`, and probabilities given as an array of entries fill `probabilities`, with a score's
  labels filling `legend`. `refused` marks a question the service declined, and
  `refusalForType:raw:` builds that answer.

#### Serving a model to other machines

- `NFKInferenceServer` hosts any `NFKInferenceBackend` under a model name and serves it over HTTP on
  Network.framework. The OpenAI-compatible routes under `/v1` answer the model list, chat completions
  (streamed as server-sent events on request), embeddings (float or base64), transcription and
  translation (json, text, verbose_json, diarized_json, srt, vtt, streamed on request), speech (wav,
  pcm, flac, aac, m4a, or caf, converted from the hosted clip when its container differs), and image
  generation and edits. Each route reads what the core's matching client sends, so those clients and
  any OpenAI client library reach a hosted model unchanged.
- The native route, `POST /v1/inferkit/run`, carries a whole `NFKInferenceRequest` and
  `NFKInferenceResult` as tagged JSON: pixel buffers in any format with their rows, CGImages,
  multi-arrays, PCM buffers, audio and video files, dates, data, non-finite numbers, decision
  questions, and the core's secure-coding value types, decoded against an allowlist. An array of
  floating values travels as packed words, so an embedding arrives bit for bit.
  `NFKRemoteInferKitBackend` is its client. Its streamed form reports the hosted job's progress and
  partial results, and `prepareWithError:` reads the hosted backend's supported keys.
- Access: a client on the same machine needs no key unless `requiresAPIKeyOnLoopback` is set. A client
  on another machine presents `apiKey` as a Bearer token unless `requiresAPIKey` is NO, and a server
  that admits other machines refuses to start without a key. `loopbackOnly` binds the loopback
  interface only, and `TLSIdentity` serves HTTPS.
- Each hosted backend serves `maximumConcurrentRunsPerModel` runs at once (1 by default) and later
  requests queue in order. A client that disconnects cancels its run. A client-named file extension is
  reduced to letters and digits, and a shape or size that would allocate past the body is refused.
- `maximumQueuedRunsPerModel` bounds each model's queue (0, the default, queues without limit). A
  request that finds the queue full is refused with `NFKInferenceServerErrorBusy`, served as 503 with
  a `Retry-After` of the estimated wait, so a client or a load balancer can try another server.
- `GET /v1/inferkit/status` reports each model's load and the machine's state, and each model's
  `GET /v1/models` entry carries the same load. A model's load is its limit, running and queued runs,
  run counts by outcome, moving averages of run and wait time, output tokens per second where results
  report usage, the input tokens they reported and the share of it a backend's cache served
  (`cached_input_share`, `NFKServerModelStatus.cachedInputShare`), what the backend reports about its
  state now under `status` (the optional `backendStatus`, `NFKServerModelStatus.backendStatus`), the
  estimated wait for a new request, and each running run's elapsed time, progress,
  and estimated remaining time. The host object names the chip and cores, the thermal state, Low
  Power Mode, memory (physical, available, working set, pressure, this process's footprint), CPU usage
  and load averages, storage on `storageDirectoryURL`'s volume, and on macOS the GPU utilization the
  IORegistry reports.
- Every run reply carries the model's load in `X-InferKit-Limit`, `X-InferKit-Running`,
  `X-InferKit-Queued`, and `X-InferKit-Estimated-Wait`, plus `X-InferKit-Thermal-State`, and the
  Bonjour advertisement adds the chip and the physical memory. `reportsHostDetails` set to NO leaves out
  every host detail: the host object, the thermal header, and the advertisement entries.
- The server advertises `_inferkit._tcp` over Bonjour. `+[NFKRemoteProvider discoverInferKitServersWithTimeout:]`
  resolves each advertisement to a provider at the advertising machine's host name, and the
  `inferKit` preset (`NFKRemoteAPIStyleInferKit`, `http://localhost:11480/v1`) joins `localProviders`.
  `backendForProvider:` builds the native client for it, and the embedding, transcription, speech, and
  image factories serve it.
- An error keeps its code across the wire. The error body names the domain and code beside the OpenAI
  fields, `NFKRemoteTransport` takes that code over the status's reading, and `NFKRemoteBackend` ends a
  stream that carries an error object with that error rather than the partial text.
- `NFKRemoteSpeechBackend.requiresVoice` (YES by default) lets a request go out without a voice; its
  factory clears it for an InferKit server, whose hosted backend chooses its own.
- A backend describes its loaded model through the protocol's optional `modelInfo`, keyed by the
  `NFKModelInfo*` keys: architecture, parameter count, weight and storage bytes, precision,
  quantization bits and group size, context length, key-value bytes per token, compute units, and
  version. The server serves it under `model` in each model's status and `/v1/models` entry. The three
  Core ML backends report their compute units, version, and compiled size, and the Core ML language
  backend adds the context length its manifest states.
- A linked runtime reports its own state under the status route's `host.runtimes` by adopting
  `NFKServingRuntimeStatus`. The server finds InferKitMLX's `NFKMLXGPU` by name, and
  `+registerRuntimeStatusClassName:` adds another class.
- A client reads the status route typed: `+[NFKServerStatus fetchFromBaseURL:apiKey:error:]` (and its
  completion-handler form) or `-[NFKRemoteInferKitBackend fetchServerStatusWithError:]` returns
  `NFKServerStatus`, with an `NFKServerModelStatus` per model, its running runs as
  `NFKServerRunStatus`, and the machine as `NFKServerHostStatus` (thermal state and memory pressure as
  enums). A discovered provider's `advertisedProperties` carries the server's Bonjour record, chip
  and memory included, without a request.
- `NFKBalancedBackend` sends each request to one of several InferKit servers hosting the model:
  by shortest expected wait (the default), fewest outstanding runs, or round robin. It reads each
  server's status at most every `statusInterval`, learns load from every reply's headers between
  readings (`-[NFKRemoteInferKitBackend lastReportedLoad]`, an `NFKServerLoad`), and counts what it
  sent since. A server at the serious or critical thermal state, or under critical memory pressure,
  serves only when no other can. A request moves to the next server only when it never started: the
  server could not be connected to, its queue was full, its model was not ready, or it does not host
  the model. Its client sends once, so a full queue fails over at once rather than after the
  transport's retry delay. An unreachable server sits out a backoff from 2 to 60 seconds.
  `startDiscoveryWithInterval:` adds the servers Bonjour finds. Hosted in an `NFKInferenceServer`,
  it makes that server a load balancer, and it never routes to a server whose model is itself a
  balancer.
- `NFKBalancedBackend` keeps a conversation on the server that answered its previous request, where
  a backend that keeps its prompt between requests reuses it. `NFKParameterConversationKey` names
  the conversation; without one, a chat is known by its messages through the first user message. The
  conversation moves when its server stops being a candidate, when the request fails over, or when
  another candidate's expected wait is more than `conversationWaitAllowance` (10 seconds) shorter,
  and is forgotten after `conversationIdleInterval` (600 seconds) idle. `conversationAffinity` turns
  it off. A conversation named from its messages is sent to the server under the key, so the
  server's backend can keep its prompt as it would for a caller's key. `NFKRemoteBackend` sends the
  key as `prompt_cache_key`, and `NFKInferenceServer`'s chat route reads `prompt_cache_key` into it.
  Its `backendStatus` reports the policy, each server's health and outstanding requests, the
  conversations it keeps, and how many times one moved.
- `NFKBalancedBackend` keeps a server's previous status reading when a reading times out, so a slow
  server stays a candidate. A server whose first reading times out is not a candidate until a
  reading succeeds.
- The core links Network and Security, and IOKit on macOS.

#### Claude Code and Codex on a hosted model

- `NFKInferenceServer` serves Anthropic's Messages API: `POST /v1/messages`, streamed as
  `message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`,
  and `message_stop` events on request. The system prompt, text, base64 images and PDFs, `tool_use` and
  `tool_result` blocks (their error flag and images included), tools, the tool choice, sampling, stop
  sequences, `max_tokens`, and thinking settings reach the hosted backend under the same keys the chat
  route uses. The reply carries thinking, text, and `tool_use` blocks, the stop reason (`tool_use`,
  `max_tokens`, or `end_turn`), and the usage, with the cached tokens under `cache_read_input_tokens`.
  A tool choice that forces one tool is answered as structured output through that tool. Errors take
  Anthropic's shape and status. The routes take the key as `x-api-key` too, and accept any
  `anthropic-version`, so Claude Code runs on a hosted model through `ANTHROPIC_BASE_URL`.
- `NFKInferenceServer` serves OpenAI's Responses API: `POST /v1/responses`, streamed as `response.*`
  events with sequence numbers on request. Instructions, message, function call, and function call
  output items, images and files, function tools, `max_output_tokens`, sampling, reasoning effort, a
  JSON schema, and `prompt_cache_key` reach the hosted backend under the chat route's keys. A custom
  tool reaches the backend as a function taking one string, and its call returns as a
  `custom_tool_call`, so Codex's `apply_patch` works through `OPENAI_BASE_URL`. The reply lists
  reasoning, message, and call items with the usage, and is `incomplete` when the output reaches
  `max_output_tokens`. The server keeps no responses: replies say `store: false`,
  `previous_response_id` is refused, and `GET` and `DELETE /v1/responses/{id}` answer 404.
- `NFKInferenceBackend` gains the optional `tokenCountForRequest:error:`, the number of input tokens a
  request would cost. A hosted backend that implements it answers `POST /v1/messages/count_tokens` and
  `POST /v1/responses/input_tokens`; a count runs in the model's run slot and stays out of its averages.
- `NFKAnthropicBackend` and `NFKRemoteResponsesBackend` pointed at an `NFKInferenceServer` run its models,
  streamed or not, with tool calls, images, schemas, and the hosted backend's error codes.
- `GET /v1/models` and `/v1/models/{id}` answer in Anthropic's list shape (`type`, `id`,
  `display_name`, `created_at`, with `has_more`, `first_id`, and `last_id`) when the request carries an
  `anthropic-version` header, and then take the key as `x-api-key`.
- `NFKAnthropicBackend` implements `tokenCountForRequest:error:`: it posts the body a run would send,
  tools and media included, to the endpoint's `count_tokens`. `NFKRemoteTokenCounter`'s Anthropic style
  sends the same body, so a conversation with tool calls, tool results, images, and tools counts what
  a run of it costs.

#### The server checks a request before it runs it

- Every field a JSON route documents is checked for its type before the route reads it, on the chat,
  embeddings, speech, image, Messages, Responses, token-counting, native, and estimate routes, and in
  nested values: messages, content blocks, tool calls, input items, `tool_choice`, `thinking`,
  `stream_options`, and the native request. A field that is present carries its documented type, and
  a wrong type is refused with 400 (`NFKInferenceServerErrorInvalidRequest`) in the route's error
  shape. A null field is an absent one, as the providers' APIs read it, since clients send null for an
  optional parameter they leave unset; a required field that is null is missing. `"stream": null` runs
  unstreamed, and an array in place of a flag is refused. Neither raises and ends the process any
  longer.
- An input or parameter that reaches a backend with a value of another kind than its contract key
  carries (`NFKModelValueTypeForKey`), such as a `temperature` that is a string, is refused with 400
  before it queues. A form field of the transcription and image-edit routes is read as its contract
  kind, and one that does not read as that kind is refused.
- A `model` that is not a string is refused with 400.
- An integer field takes a value a `long long` holds; 2^63 and past is refused.
- The `/v1` routes refuse a browser request whose `Origin` names a site other than `localhost`,
  127.0.0.1, `[::1]`, or the host the request was sent to, with 403
  (`NFKInferenceServerErrorOriginRefused`), as `/mcp` does. A client that sends no `Origin`, which is
  every agent CLI and SDK, passes, and loopback stays key-free for it. `/mcp` answers the refusal with
  a JSON-RPC error whose `data` names the domain and code.
- `allowedOrigins` on `NFKInferenceServer` lists the browser origins the `/v1` routes and `/mcp` admit
  in place of the same-host rule, as `scheme://host[:port]` strings, so a page served through a reverse
  proxy that rewrites `Host` (nginx's default) reaches the server.
- A JSON route and `/mcp` read the body as JSON whatever its Content-Type, so `curl -d` is served.
- An exception raised while a request is served, in a route, an app route, a backend's run or build,
  or a reply that JSON cannot carry, answers 500 and leaves the server serving. The core's job
  backends fail the job with `kNFKError_InferenceBackendFailure` when work on their own queues raises:
  every stream `NFKRemoteTransport` reads, the queued work of the remote, Core ML language, async
  generation, balanced, and speech recognition backends, Ollama's model pull, a plugin's reply, and the
  run `NFKInferenceSubmit` queues. A third-party backend's own queues are its own to guard.
- `/mcp` runs a hosted model's tool (`addToolForModelName:outputModality:purpose:error:`) as a run in
  the model's queue that holds no thread while it waits, so a hundred concurrent `tools/call` requests
  all answer, and so does a model tool another server added. The calls in a batch run at once, and a
  client that leaves cancels them. A message whose
  envelope or params are of the wrong type is a JSON-RPC error, answered with 400 when it is the
  request's only message.

#### Claude's usage counts the whole input

- `NFKAnthropicBackend` reports the whole input under `NFKUsageInputTokens`: `input_tokens` plus
  `cache_read_input_tokens` plus `cache_creation_input_tokens`, with the cache reads under
  `NFKUsageCachedTokens`, as the contract defines the two. It reported only the uncached part.

#### Several clips in one request

- `NFKInputAudios` carries further clips beside `NFKInputAudio` (an array of `NFKAudioAsset` or `NSData`),
  the audio counterpart of `NFKInputImages`. A backend attaches them in order after `NFKInputAudio`.

#### Qwen3.5 tokenizes the way its release declares

- The byte-level BPE tokenizer takes a `qwen35` pre-tokenization: Qwen2's pattern with combining marks
  kept inside letter runs, and each segment normalized to NFC first, as Qwen3.5's `tokenizer.json` declares.

#### Current Claude and OpenAI reasoning models take the request shape they accept

- `NFKAnthropicBackend` reads the model's generation from `modelName`. From Claude Opus 4.6 on,
  `NFKParameterReasoningEffort` goes out as adaptive thinking at an `output_config.effort`
  (light → `low`, moderate → `medium`, deep → `high`, any other level string as written), because
  these models refuse a `budget_tokens` thinking budget. A model before 4.6 keeps the budget.
- From Claude Opus 4.7 on, `temperature`, `top_p`, and `top_k` are dropped, because those models
  refuse them. The thinking display is asked for as `summarized`, so `NFKOutputReasoning` carries
  text where the default is omitted. Empty thinking blocks contribute no reasoning.
- Claude Opus 5.5 (`claude-opus-5-5`), Claude Fable 5.1, and Claude Mythos 5.1 refuse a forced
  `tool_choice`. On these models `NFKParameterJSONSchema` goes out as
  `output_config: {format: {type: json_schema, schema}}`, and the JSON reply becomes
  `NFKOutputStructured`.
- `NFKRemoteBackend` sends `NFKParameterMaxTokens` as `max_completion_tokens` for a model named
  `gpt-5…`, `gpt-6…`, `o1…`, `o3…`, or `o4…`, OpenAI's reasoning families, which refuse
  `max_tokens` on Chat Completions. This covers GPT-5.6 Sol (`gpt-5.6-sol`) and GPT-5.6 Luna
  (`gpt-5.6-luna`), whose `reasoning_effort` levels (`none` through `max`) already pass through.
- For the same OpenAI families, `temperature`, `top_p`, `logprobs`, and `top_logprobs` are dropped
  unless `reasoning_effort` is `none`, because OpenAI refuses them beside reasoning.
- For xAI's reasoning models (`grok-4…`, `grok-3-mini…`, except `non-reasoning` variants),
  `NFKParameterStopSequences` is not sent, because xAI refuses `stop` there. The backend cuts the
  finished reply at the earliest stop instead.
- A Mistral reasoning reply, whose `content` is a list of `thinking` and `text` chunks, now fills
  `NFKOutputText` and `NFKOutputReasoning`, blocking and streamed. Before, the text came back empty.
- `NFKRemoteVideoBackend` speaks every hosted video API through `apiStyle`
  (`NFKRemoteVideoAPIStyle`): Gemini Veo through its Sora-compatible path (the default for the
  `gemini` preset) or its native `predictLongRunning` API, xAI, Together, OpenRouter, and OpenAI's
  videos API, which OpenAI removes on 2026-09-24. `backendForProvider:` picks each preset's style and
  returns nil for a preset with no video service; `backendForProvider:apiStyle:apiKey:modelName:` names
  one. First and last frames, reference images, edits and extensions of a source clip, and every
  service's own options by name are supported; a request a service cannot express fails before the
  submit.
- New hosted backends, each with a `backendForProvider:` that returns nil for a preset without the
  endpoint:
  - `NFKRemoteResponsesBackend`: the Responses API (`/responses`) on OpenAI, xAI, Groq, DeepSeek,
    OpenRouter, LM Studio, Ollama, vLLM, and llama.cpp. Input items with images and files, function
    tools and wire-shaped built-in tools (`web_search`, `code_interpreter`, `image_generation`),
    `text.format` schemas, reasoning effort with summaries, `previous_response_id` continuation,
    background jobs polled to their end (`runsInBackground`), and streaming. Replies carry text,
    reasoning summaries, function calls, citations, generated images, each built-in tool's call, usage,
    and the reply's id.
  - `NFKGeminiInteractionsBackend`: Gemini's Interactions API, Google's native surface. Text, images,
    audio, video, and PDFs in; text, images (Nano Banana), speech (TTS voices, two speakers), music
    (Lyria), and video (Omni Flash) out, chosen by the request's `outputModality`. Audio in with the
    transcription keys asks `gemini-3.5-transcribe` for words and speaker turns. Thinking levels,
    tools, `previous_interaction_id`, background interactions, and streaming.
  - `NFKRemoteCompletionBackend`: raw text continuation and fill-in-the-middle through `/completions`
    (Together, vLLM, Ollama, LM Studio, OpenAI's legacy models), DeepSeek's `/beta/completions`,
    Mistral's `/fim/completions`, and llama.cpp's `/completion` and `/infill`. The code after the gap
    is the new `NFKInputSuffix`.
  - `NFKRemoteOCRBackend`: Mistral's `/ocr`, a document or image to markdown per page, a schema filled
    as a document annotation, and the images cut from the pages.
  - `NFKRemoteClassifierBackend`: Mistral's `/classifications` and `/chat/classifications`, and vLLM's
    `/classify`, as `NFKClassification`s.
  - `NFKRealtimeSession`: live WebSocket sessions behind one set of calls and handlers
    (`appendAudio:`, `commitAudio`, `finishInput`, `sendText:`, `requestResponse`,
    `sendToolResult:forCallIdentifier:name:`, the music controls; `audioHandler`, `textHandler` with an
    `NFKRealtimeTextKind`, `toolCallHandler`, `turnHandler`, `errorHandler`, `eventHandler`). Twelve
    protocols through `NFKRealtimeAPIStyle`: OpenAI Realtime conversation, transcription, and
    translation; xAI's Voice Agent, streaming speech-to-text, and streaming speech; Gemini Live and
    Lyria live music; Mistral's, Together's, and vLLM's realtime transcription; and Together's streaming
    speech. The transport is the `NFKRealtimeSocket` protocol, shipped as `NFKRealtimeWebSocket` on
    `NSURLSessionWebSocketTask`. OpenAI's WebRTC-only GPT-Live sessions are out of reach, because WebRTC
    needs a media stack outside the core's dependencies.
  - `NFKRemoteTokenCounter`: token counts from Anthropic's `count_tokens`, Gemini's `countTokens`, xAI's
    `tokenize-text`, and llama.cpp's `/tokenize`, with the ids where the service returns them.
  - `NFKRemoteFileStore`: upload, list, fetch, download, and delete files through OpenAI's Files API
    shape (OpenAI, xAI, Mistral, DeepSeek, Groq, Together), Anthropic's, and Gemini's resumable
    upload. `fileWhenReadyWithIdentifier:timeout:` waits for Gemini to finish processing, and
    `signedURLForFileWithIdentifier:expiryHours:` asks Mistral for a signed URL. An `NFKRemoteFile`
    under `NFKInputDocument`, `NFKInputImage`, or their plural keys goes out as a file reference in
    each backend's own shape: a `file` part on Chat Completions (flat on DeepSeek, a signed
    `document_url` on Mistral), a `file` source on Anthropic, `input_file` / `input_image` on the
    Responses API, a `uri` block on Gemini Interactions, `file_data` on Gemini embeddings, and a
    `file` document on Mistral OCR.
  - `NFKRemoteRetrievalStore`: hosted retrieval stores with management: OpenAI vector stores, xAI
    collections (managed on xAI's management host with its own key, searched on the API host),
    Gemini file search stores, and Mistral libraries. Create, list, fetch, and delete stores; add a
    file by id or upload bytes; list and remove documents; and search directly where the service has
    a search endpoint (OpenAI, xAI). Gemini's and Mistral's stores are reached through the model's
    retrieval tool, whose results return under `NFKOutputServerToolResults`.
  - `NFKRemoteUsageReporter`: read-only usage, spend, and balance. Anthropic's usage and cost reports
    (including Claude Code usage), OpenAI's usage per report and costs, xAI's billing usage and
    prepaid balance, OpenRouter's activity and credits, DeepSeek's balance per currency, and
    Mistral's monthly admin usage. Money arrives as dollars in an `NSDecimalNumber` and time as
    `NSDate` whatever the service wrote; every page is read. Member, workspace, and key management
    are not offered. Most of these calls take an administrative key, which an app takes from its own
    user at run time.
- `NFKRemoteTranscriptionBackend` speaks each service's speech-to-text shape through `apiStyle`
  (`NFKRemoteTranscriptionAPIStyle`): OpenAI's multipart shape (OpenAI, Groq, Together, OpenRouter,
  vLLM), Mistral's (no `response_format`; `diarize`, `context_bias`, segments with `speaker_id`), and
  xAI's `POST /v1/stt`, where the backend used to post a path xAI does not serve.
  `NFKParameterSpeakerDiarization`, `NFKParameterWordTimestamps`, and `NFKParameterVocabulary` map
  onto each service's fields; OpenAI's diarizing model gets `diarized_json`. Words come back under
  `NFKOutputWords`, speakers on `NFKAudioSegment.speaker`, and a reply that times only words is grouped
  into segments by speaker and sentence. A hosted clip goes by URL where the service takes one and is
  fetched and uploaded where it does not. `streams` reads OpenAI's and Mistral's event streams into the
  job's partial result. Gemini, DeepSeek, and the local runners without an audio path return nil.
- `NFKRemoteSpeechBackend` speaks each service's text-to-speech shape through `apiStyle`
  (`NFKRemoteSpeechAPIStyle`): OpenAI's (OpenAI, Groq, Together, OpenRouter), Mistral's JSON
  `{audio_data}` reply, which the backend used to write out as audio, and xAI's `POST /v1/tts`.
  `NFKInputVoiceReference` sends a clip to clone the voice from. `maximumInputLength` (200 on Groq)
  speaks longer text in pieces cut at sentence and word ends and joins them, WAV pieces by their
  samples. `streams` reads the services' audio deltas into the job's partial result.
  `availableVoicesWithError:` lists xAI's, Mistral's, and Together's voices as `NFKRemoteVoice`s.
- `NFKRemoteImageBackend` speaks each service's image shape through `apiStyle`
  (`NFKRemoteImageAPIStyle`): OpenAI's (with several sources as repeated `image[]` files), xAI's JSON
  edits with `images[]` and a ratio in place of a size, Together's single path with width, height,
  steps, and the source as `image_url`, and OpenRouter's `/images` with `input_references`. Gemini's
  OpenAI layer generates but does not edit. Every image in a reply is decoded; several land under
  `NFKOutputImages`. `streams` reports OpenAI's and OpenRouter's partial images.
- `NFKRemoteBackend` has a `chatDialect` (`NFKRemoteChatDialect`) that `backendForProvider:` sets
  per preset. Mistral gets `document_url` parts and its bare-string `input_audio`. OpenRouter and vLLM
  read a whole clip as `video_url`, and llama.cpp as `input_video`, unless the request names
  `NFKParameterVideoFrameCount`, which still asks for sampled frames. A request whose
  `outputModality` is `NFKModalityImage` asks for image output, and the reply's `message.images`
  decode under `NFKOutputImage` and `NFKOutputImages`. `url_citation` annotations come back under
  the new `NFKOutputCitations`, and Groq's `executed_tools` under the new
  `NFKOutputServerToolResults`. A plain-text document (an `NSString`, or a `.txt`, `.md`, `.csv`,
  or `.json` file) under `NFKInputDocument` rides as a text part.
- `NFKAnthropicBackend` sends a plain-text document as a `text` source, turns on citations for every
  document when `NFKParameterCitations` is set, and returns the reply's citations under
  `NFKOutputCitations` and each server tool's call and result (web search, web fetch, code execution)
  under `NFKOutputServerToolResults`, streamed or not.
- `NFKRemoteEmbeddingBackend` embeds images and audio beside the text as OpenRouter's content parts,
  and speaks Gemini's native `embedContent` / `batchEmbedContents` (`apiStyle`
  `NFKRemoteEmbeddingAPIStyleGeminiNative`, the Gemini preset's default), which also reads a video and
  a PDF and takes `outputDimensionality`.
- `NFKRemoteModerationBackend` sends a conversation whole to Mistral's `chat/moderations`
  (`moderatesConversations`).
- The embeddings, moderation, and rerank factories return nil for a preset that serves no such
  endpoint, where they used to hand back a backend that failed at its first call.
- New contract keys: `NFKInputLastFrame`, `NFKParameterAspectRatio`, `NFKParameterResolution`,
  `NFKParameterGenerateAudio`, `NFKParameterVideoOperation` (`NFKVideoOperationEdit`,
  `NFKVideoOperationExtend`), `NFKParameterSourceVideoIdentifier`, `NFKOutputVideos`, `NFKInputVoiceReference`,
  `NFKParameterSpeakerDiarization`, `NFKParameterWordTimestamps`, `NFKParameterVocabulary`,
  `NFKOutputWords`, `NFKOutputImages`, `NFKParameterCitations`, `NFKOutputCitations`, and
  `NFKOutputServerToolResults`, `NFKInputSuffix`, `NFKParameterPreviousResponseIdentifier`, and
  `NFKOutputResponseIdentifier`. `NFKAudioSegment` gains `speaker`.
- `NFKAsyncGenerationBackend` exposes `statusRequestForURL:` for a service that authenticates its polls
  another way.
- `NFKRemoteModerationBackend` adds `flagged` to a verdict that lacks it, as Mistral's does, from its
  per-category booleans.
- `NFKAnthropicBackend` asks for a schema through `output_config.format` when a thinking budget is
  set on a pre-4.6 model, because every model refuses a forced tool beside `budget_tokens`.

#### Gated models download from an app

- `NFKHFHub.defaultAccessToken` is the token every hub without its own sends, process-wide. The
  download-and-build factories make their own hubs, so this is how an app, which has no `HF_TOKEN`
  environment, reaches a gated repository through them. A hub's own `accessToken` still wins, and
  `HF_TOKEN` is the fallback.

#### The model cache has a size limit and stays out of backups

- `NFKHFHub.cacheSizeLimit` caps the bytes the cache holds; `NFKHFHubUnlimitedCacheSize` (-1), the
  default, is no cap. Over the limit, a download evicts whole `<repo>/<revision>` snapshots, least
  recently used first. The snapshot just requested stays even when it alone exceeds the limit.
- Only a snapshot the hub owns is evicted: the hub marks every snapshot it downloads into with an
  `.inferkit-owned` file, so other files in a shared folder are never deleted. A snapshot cached
  before this release becomes owned on its next download or cache hit, or through
  `adoptCachedRepo:revision:error:`.
- `pinCachedRepo:revision:error:` keeps a snapshot through every eviction, before or after its first
  download; `unpinCachedRepo:revision:error:` and `isCachedRepoPinned:revision:` go with it.
- `excludesCacheFromBackup` defaults to `YES`: the first download excludes the cache folder from
  Time Machine on macOS and from iCloud backup on iOS and tvOS. This changes the default behavior; a
  cache already on disk is excluded on its next download or cache hit.
- `defaultCacheSizeLimit` and `defaultExcludesCacheFromBackup` are process-wide class defaults that
  every new hub starts from, including the hubs the companion factories create.
- `+setExcludedFromBackup:forURL:error:`, `+isExcludedFromBackup:`, `cacheSize`,
  `trimCacheToSizeLimitWithError:`, and `removeCachedRepo:revision:error:` manage the cache directly.
- `Tools/validation-assets/fetch.py` excludes its asset root and the Hugging Face cache from Time
  Machine (`--keep-in-backup` skips it).
- The asynchronous `downloadRepo:revision:path:sha256:completionHandler:` runs at user-initiated
  quality of service, like every other core queue. It ran at utility, which Apple Silicon schedules
  on the efficiency cores.

#### Typed decisions from Jev

- `NFKTypeSafeBackend` calls TypeSafe AI's System One API, which serves Jev. Jev does not generate
  text: a request carries a state and typed questions about it, and the reply carries a typed answer
  per question with the probabilities behind it. The wire shape shares nothing with the chat
  protocols, so it is its own backend, and the `typesafe` preset (`NFKRemoteAPIStyleSystemOne`)
  hands it back from `backendForProvider:apiKey:modelName:`. The model is required, as on Anthropic.
- `NFKDecisionQuestion` builds the three question types: a choice among named options, a score on an
  ordered scale, and a noul, which is whether a statement holds. `NFKDecisionAnswer` reads the three
  answer types, archives with the rest of the result family, and keeps the service's raw answer.
  Three request keys carry them through the contract: `NFKInputState`, `NFKInputQuestions`, and
  `NFKOutputAnswers`, with `result.answers` as the typed accessor. The vocabulary is engine-neutral,
  so an on-device decision model answers through the same keys.
- `NFKRemoteTransport` retries HTTP 529, the overload status Anthropic and TypeSafe answer with,
  the way it retries a 503.

#### Four corners, where a box will not do

- `NFKQuadrilateral` holds the four corners of a shape an axis-aligned box cannot: a page
  photographed at an angle, a barcode in perspective. Corners are normalized 0...1 with the origin at
  the top left, the geometry every engine reports, and the type archives with the rest of the family.
- `NFKDetection` gains a nullable `quadrilateral` and an initializer that takes one, deriving the
  bounding box from it. A detection from an engine that reports no corners is unchanged.

#### More of Vision behind the contract

- `NFKVisionClassificationBackend` names what an image shows from Vision's taxonomy, filtered by a
  confidence floor or by Vision's own precision-recall curve.
- `NFKVisionAnimalBackend` finds cats and dogs, and reports which animals the installed revision
  knows rather than assuming the list.
- `NFKVisionRectangleBackend` finds rectangles, the page in a photograph, and barcodes, each with its
  corners. A barcode's payload is its label, and the symbologies to look for are chosen on the way in.
- `NFKVisionPoseBackend` gains animal pose, and `NFKVisionSegmentationBackend` gains the mask over
  the people in a frame. Both need macOS 14.

#### The rest of what Vision reports

- `NFKVisionMeasurementBackend` reads the numbers Vision puts a name to: the aesthetics score, and
  whether a photograph is a utility shot such as a screenshot or a receipt, and the horizon's angle.
  They arrive under `NFKOutputStructured`, which is where a named reading belongs. The horizon angle
  is the one geometry in the toolkit left in Vision's bottom-left space, because Vision hands back a
  transform meant to be applied to pixels and flipping it would describe a different rotation.
- `NFKVisionContourBackend` traces outlines, each a normalized point list under `contours`.
- `NFKVisionRegistrationBackend` aligns two frames and reports either the translation or the
  homography. Vision answers a sparse or repeating image confidently and wrongly, so a caller
  measuring alignment on synthetic frames gives it texture that does not repeat.
- `NFKVisionCoreMLBackend` hands a Core ML model to Vision, which resizes and crops the image the way
  the model's description asks. `NFKCoreMLBackend` remains the path for tensors the caller builds.
- `NFKVisionTrackingBackend` follows a region across frames. It holds state, which no other backend
  in the toolkit does: `startTrackingBoundingBox:` sets the region, each run takes the next frame and
  returns the region's new position, and `reset` ends the sequence.

#### Sound, speech, and text, from frameworks already on the machine

- `NFKSoundClassificationBackend` runs Apple's classifier over several hundred everyday sounds. Each
  analysis window becomes an `NFKAudioSegment` under `NFKOutputSegments`, and the clip's best guesses
  arrive under `NFKOutputClassifications`.
- `NFKSpeechSynthesisBackend` speaks text into an `NFKAudioAsset`, answering the contract the remote
  and MLX voices already answer. Three conditions govern `AVSpeechSynthesizer`'s offline write, and
  each one alone yields a silent file with no error reported: the buffers arrive on the main run loop
  and nowhere else, the synthesizer has to outlive the call that starts the utterance, and an
  utterance with no voice set is speakable but not writable. The backend resolves a voice for every
  request and reports `kNFKError_InferenceUnsupported` when a named voice or language does not
  resolve.
- `NFKTextEmbeddingBackend` returns NaturalLanguage's word and sentence vectors under
  `NFKOutputEmbedding`, with no model to ship.
- `Package.swift` and the podspec link SoundAnalysis and NaturalLanguage alongside Vision,
  VideoToolbox, and Speech.

#### The Apple engines answer through discovery

- `NFKDynamicBackend` names an ordered list of default providers per capability instead of one, and
  the core's Apple-framework engines are last on each list. Eight capabilities now resolve with no
  companion linked: text recognition, segmentation, pose, face detection, image embedding,
  upscaling, optical flow, and transcription, which falls back to Apple's recognizer behind
  `NFKMLXWhisperProvider`. A registered provider still wins over every default.
- A provider that returns nil from `makeInferenceBackend` is passed over and the next candidate gets
  a turn, so an engine that cannot serve the machine is not a failed lookup. The VideoToolbox
  providers use it to decline where the hardware has no such processor.

#### The machine reports its neural accelerators

- `NFKHardwareProfile` gains `graphicsGeneration` and `hasNeuralAccelerators`, the matrix units Apple
  silicon carries from the M5 on. Both are MLX's gate verbatim, so a reading here and a kernel there
  agree: the OS is 26.2 or newer and the architecture generation is at least 17, or 18 on a phone
  GPU. `graphicsGenerationForArchitecture:` and `architectureHasNeuralAccelerators:` take a name, so
  a caller asks about hardware the machine does not have.
- The accelerators speed up matmul-bound work. Decode stays bandwidth-bound, so `NFKMLXModelFit`'s
  sizing keeps its meaning on the new hardware.

#### The machine reports whether it is virtual

- `NFKHardwareProfile` gains `isVirtualMachine`, read from `kern.hv_vmm_present`. A guest of Apple's
  Virtualization framework has a Metal device and paravirtualized hardware behind it, where the
  VideoToolbox processors report support and then fail and some system models answer with an
  internal error. A caller that offers one of them checks the reading first. `describedMachine`
  names a guest.

#### Two error codes an app can act on

- `kNFKError_InferenceRefused` and `kNFKError_InferenceRateLimited` join `NFKInferenceError`. A
  refusal is the request's fault and sending it again gives the same answer; a rate limit is not,
  and a later request may succeed. The core flattened both into `kNFKError_InferenceBackendFailure`
  before, which left a caller unable to tell "change this" from "wait".
- The remote family fills them. `NFKRemoteTransport` maps a failing status to the code an app acts
  on: 429, 402, and 529 are rate limited, with the provider's `Retry-After` as a date under
  `NFKRemoteErrorRetryAfterKey`; 400, 413, and 422 are refused; the rest stay backend failures, with
  the status and body under `NFKRemoteErrorStatusCodeKey` and `NFKRemoteErrorBodyKey`. Every remote
  backend, the catalog, the local runners, and `NFKAsyncGenerationBackend`, whose own transport used
  to parse a failing status as a job body, go through it. The two chat backends also report a reply
  the model declined as a refusal: a content-filter stop or a `refusal` message on the OpenAI shape,
  and the `refusal` stop reason on the Messages API, streamed or not; an Anthropic stream error event
  maps its type the same way.

#### The result value types archive

- `NFKDetection`, `NFKKeypoint`, `NFKClassification`, `NFKAudioSegment`, `NFKMIDINote`,
  `NFKMusicBeat`, and `NFKMIDISequence` conform to `NSSecureCoding`. A consumer that records a
  result per frame archives the array a backend returned through `NSKeyedArchiver` with secure
  coding on, instead of flattening each object to plist form by hand. A rect and a point go out as
  separate numbers rather than an `NSValue`, so every platform reads them back the same way, and a
  label decodes through `decodeObjectOfClass:`. A sequence names its notes' class as well as the
  array's when it decodes them, which is what secure coding requires of a container.
- `NFKMIDISequence` gains `isEqual:` and `hash`, so it compares by its notes and its meter the way
  every other value type in the family compares by its fields. It compared by pointer identity
  before, which a round trip through an archive made visible.

#### Apple's own engines behind the contract

- Seven backends wrap the Apple frameworks that overlap the model gallery, so a consumer reaches
  them through `NFKInferenceBackend` with nothing to download. `NFKVisionTextBackend` recognizes
  text, which no shipped model does; `NFKVisionSegmentationBackend` produces the subject, person, or
  saliency mask; `NFKVisionPoseBackend` estimates body and hand pose; `NFKVisionFaceBackend` finds
  faces and landmarks; `NFKVisionFeaturePrintBackend` embeds an image; `NFKVideoToolboxBackend` runs
  Apple's neural upscaling, frame interpolation, and optical flow; `NFKSpeechRecognitionBackend`
  transcribes a recording.
- Vision normalizes from the lower left and the contract from the top left, so every box and point
  is flipped on the way out and a face landmark is mapped out of its face box first.
- The frame processors take pixel formats of their own (`420v` for interpolation, `RGhA` for flow),
  so a frame is transferred into the format the processor publishes and the result comes back as
  BGRA. A flow field arrives at the processor's own smaller resolution, packed the way
  `NFKMLXRAFT` packs one, so either engine reads the same. The upscaler's scale factor defaults to
  the smallest the machine offers, and one it does not offer is refused by name.
- Each engine is an alternative rather than a replacement: the MLX models keep chosen weights, finer
  mattes, translation, word timestamps, and a training path. `Docs/inference-guide.md` lists which
  overlaps which.

- The contract's text parameters reach a remote service. The core keys are camelCase
  (`maxTokens`, `topP`, `topK`, `stopSequences`) and `NFKRemoteBackend` folded every untranslated
  parameter into the request body under its own name, so those four never reached an
  OpenAI-compatible endpoint, which reads `max_tokens`, `top_p`, `top_k`, and `stop`. The backend now
  writes the endpoint's spelling. `NFKParameterRepetitionPenalty` goes out as both
  `repetition_penalty` and `repeat_penalty`, the two names the servers use for the same penalty. The
  renaming happens before the fold, so a caller who sets the endpoint's own name keeps the value they
  wrote. `NFKAnthropicBackend` maps `NFKParameterTopP`, `NFKParameterTopK`, and
  `NFKParameterStopSequences` to the Messages API's `top_p`, `top_k`, and `stop_sequences`, which it
  had been dropping.
- `NFKInferenceBackend` gains two optional declarations: `supportedParameterKeys` and
  `supportedInputKeys`, the keys a backend acts on. A caller that has to know in advance reads them,
  and the Foundation Models provider bridge derives Apple's capabilities from them. The remote
  backend, the Anthropic backend, the Core ML language backend, the Foundation Models backend, and
  every InferKitMLX backend declare their own. A backend that declares nothing behaves as before.
- `NFKInferencePrepare(backend, &error)` prepares a backend uniformly, calling `prepareWithError:`
  where the backend implements it and returning `YES` where it does not, the way
  `NFKInferenceSubmit` covers both submission paths.
- Three request keys and their vocabulary for reasoning models. `NFKParameterReasoningEffort` asks
  how hard to think, in the levels `NFKReasoningEffortLight`, `NFKReasoningEffortModerate`, and
  `NFKReasoningEffortDeep`; `NFKOutputReasoning` carries the chain the model showed;
  `NFKOutputUsage` carries what the turn cost, keyed by `NFKUsageInputTokens`,
  `NFKUsageCachedTokens`, `NFKUsageOutputTokens`, and `NFKUsageReasoningTokens`. A count the
  provider leaves out is absent rather than zero.
- `NFKRemoteBackend` sends the effort as `reasoning_effort` with the level renamed to the one an
  OpenAI-compatible service reads (light → low, moderate → medium, deep → high) and any other string
  written as it stands. It fills `NFKOutputReasoning` from `reasoning_content` or `reasoning` and
  `NFKOutputUsage` from the response's `usage`, streamed or not; a streamed chain grows on the
  partial result beside the text.
- `NFKAnthropicBackend` turns the effort into a `thinking` budget, which is the control the Messages
  API takes, and accepts a numeric string as an exact budget. Extended thinking rules the sampling,
  so temperature, `top_p`, and `top_k` are dropped beside it and `max_tokens` is raised to leave the
  answer room. Thinking blocks become `NFKOutputReasoning` and the message events' counts become
  `NFKOutputUsage`.

### InferKitMLX (companion)

#### Every live model carries its measured time

- Each live model's profile holds its time per unit on an M1 Max, measured in a release build through the
  stream a client opens, the unit's conversion to and from tensors included: a video model at 1280 × 720 and
  1920 × 1080, an audio model per chunk. `-[NFKModelLiveProfile keepsUpWithRate:variant:width:height:chip:]`
  reads them. At 720p the detectors take 17 to 36 ms a frame, the matting, depth, and segmentation models 52 to 282 ms,
  Real-ESRGAN 673 ms, and SwinIR about 4.1 s. The audio models answer a chunk at real-time factors of 0.027
  (Silero VAD) to 0.95 (GTCRN).

#### RIFE v4 reads the core's timestep key

- `NFKMLXRIFEv4.timestepKey` is `NFKParameterTimestep`, the key every frame interpolator reads. Its value
  changes from `NFKMLXParameterTimestep` to `timestep`.

#### A keyless request continues the conversation its prompt extends

- `NFKMLXLanguageBackend` keeps the cache of a request that names no conversation among its unnamed
  conversations, and a later keyless request continues the one its prompt resumes furthest into, so a
  served chat whose client sends no `prompt_cache_key` (the Messages route has none) prefills only its new
  turn. `reusesPromptCache` now defaults to YES; a request that sets NO keeps nothing. The single retained
  unnamed cache is gone; `promptCacheLength` reads the last unnamed conversation.
- The conversations' budget is what the memory beside the model affords after one run's keys and values at
  the window, unless `conversationCacheByteBudget` is set; it was 2 GiB.
- Conversations the budget lets go, or that `releaseIdleConversationCaches` or an unload releases, are written to
  `conversationSpillDirectoryURL` within `conversationSpillByteBudget` and read back by a later request, as the
  hybrid decoder's are.

#### Gemma 3, DeepSeek, and Granite continue keyless conversations and spill them

- `NFKMLXGemma3Backend`, `NFKMLXDeepSeekBackend`, and `NFKMLXGraniteBackend` continue a request that names no
  conversation from the unnamed conversation its prompt continues furthest, and set their budget from the memory
  beside the model unless `conversationCacheByteBudget` is set; it was 2 GiB. A keyless Gemma 3 prompt with an
  image keeps nothing, since its placeholder ids are the same for every image.
- Each writes the conversations its budget, `releaseIdleConversationCaches`, or an unload lets go to
  `conversationSpillDirectoryURL` within `conversationSpillByteBudget`, and a later request reads one back. DeepSeek
  and Granite default to a directory under the user's caches for their release; Gemma 3, built without its release,
  writes none until the directory is set. A Gemma 3 or Granite model that holds adapters writes none, and a kept
  conversation computed at other adapter strengths starts over.

#### The hybrid decoder continues a conversation from its kept cache

- `NFKMLXDecoderBackend` over a Qwen3.5 or Qwen3.8 release keeps each conversation's cache between requests, so
  a follow-up turn prefills only what it adds. A request continues the conversation its
  `NFKParameterConversationKey` names, or, naming none, the kept conversation its prompt shares the longest
  prefix with. `NFKMLXGenerationParameterKey.reusesPromptCache` set to NO keeps nothing. The usage reports the
  reused positions under `NFKUsageCachedTokens`.
- The recurrence layers' state cannot roll back, so a conversation snapshots it at the 64-position chunk
  boundary before each turn's generation prompt, every 4096 positions, and at each reply's end, keeping the
  newest four. A follow-up whose template renders the last reply in other tokens than the model wrote resumes
  from the turn-start snapshot; the attention layers' keys and values roll back to it, 8-bit ones included.
- The conversations share a budget the memory affords beside the model, after the weights, the reserve, and
  one run's cache at the window (`conversationCacheByteBudget`, which a caller may fix). The conversation a
  request just ran is always kept.
- A conversation the budget lets go, or that `releaseIdleConversationCaches` or an unload releases, is written to
  `conversationSpillDirectoryURL`, a directory under the user's caches that only the same release and weights
  read, within `conversationSpillByteBudget` (8 GiB). A later request continues it from disk, after a restart
  too. A model that holds adapters writes none.
- A prefill pass short of the prompt now ends on a multiple of 64 counted from the sequence's start, so a pass
  that starts mid-chunk splits the delta rule where a prefill from the start splits it.
#### The diffusion transformers hold LoRA adapters beside their weights

- FLUX.2, Stable Diffusion 3 and 3.5, SANA, Z-Image, LTX-Video, and Stable Audio Open take the
  `adapters` load option and declare `NFKParameterAdapterStrengths`. SD3 lists the `stable-diffusion-3` base;
  the others list their releases' repositories. Each holds the adapters beside its transformer's layers, again at
  each staged load, and each `@objc` generator gains `backendWithDirectoryURL:residency:adapterURLs:strengths:error:`.
- One reader (`NFKMLXDiTAdapters`) serves them and FLUX.1. It reads diffusers' layout with or without its
  `transformer.` prefix, PEFT's `save_pretrained` directory scaled by the `adapter_config.json` beside it, the
  original model's `diffusion_model.` names, and kohya's. A fused original-model layer splits onto the
  transformer's separate layers, as diffusers' converters split it. A LyCORIS LoKr or LoHa, a DoRA, a grouped
  convolution's adapter, and a layer the transformer lacks are refused before any layer changes. SD3 holds
  adapters beside streamed blocks.
- Measured against diffusers with the adapters active together:
  - FLUX.2 [klein] 4B at float32, a released diffusers adapter and a released kohya adapter: output cosine
    0.9999999999973.
  - SD3.5 Medium, LTX-Video, Stable Audio Open, and a tiny SANA, each with two made adapters at float32: 0.9999999999961
    or closer.
  - Z-Image-Turbo with two released adapters at bfloat16: inside the reference's own bfloat16 distance from its
    float32 run, at 0.94 of it for the output and 0.85 for the adapters' change.
  - FLUX.1 through the shared reader reads its earlier figures.

#### Every remaining decoder family holds LoRA adapters beside its weights

- Gemma 3, Gemma 4, Gemma 3n, Qwen3-VL, Pixtral, Nemotron-H, Granite 4.0-H, and Codestral Mamba take the
  `adapters` load option, as do the translators TranslateGemma, MADLAD-400, Seed-X, and HY-MT. Each entry lists
  its repositories under `adapterBases` and declares `NFKParameterAdapterStrengths`. The adapters stay unmerged
  beside the decoder's linear layers, through the reader the Qwen3 decoders use: PEFT's and mlx-lm's layouts,
  each scaled by the `adapter_config.json` beside the file.
- Each family reads transformers' layer names as the port names them: a multimodal release's
  `model.language_model.` and the earlier `language_model.model.`, Nemotron-H's `backbone.`, and a Gemma adapter
  trained on the bare text model's `layers.`. An adapter of a vision or audio tower is refused. Gemma 3n's key and
  value projections on a layer that reads an earlier layer's keys and values are left out, since transformers
  computes nothing from them and the port does not hold them.
- A run's strengths reach the translators through `NFKMLXTranslationBackend` and the image-question models
  through `NFKMLXGenerationBackend`. Gemma 3's and Granite's kept conversation caches serve only the strengths
  they were computed at. A decoder that streams layers refuses adapters.
- Measured against PEFT with the adapters active together at float32. Released adapters, stacked two at a time
  except Gemma 3n's one:
  - Gemma 3 1B: logit cosine 0.99999999999.
  - Gemma 4 E2B: 0.99999999998.
  - Gemma 3n E2B: 0.99999998.
  - Qwen3-VL 2B on an image prompt: 0.99999999999.
  - MADLAD-400 3B into Dhivehi: 1.0, the adapters' change 1.0, at the test's float32 cosine.
- Measured the same way with two adapters PEFT made, since none is released for these bases:
  - Granite 4.0-H 1B: 0.99999781, the adapters' own change 0.99999984.
  - Nemotron Nano 9B v2, cut to fifteen layers: 0.99999999995.
  - HY-MT1.5 1.8B: 0.99999999998.
  - A tiny Pixtral: 1.0, the adapters' change 1.0, at the test's float32 cosine.

#### Nemotron ASR Streaming transcribes a live source

- `NFKMLXNemotronASR` ports NVIDIA's cache-aware streaming recognizer (`nvidia/nemotron-speech-streaming-en-0.6b`,
  NVIDIA Open Model License): a causal FastConformer (a front-padded subsampler, causal depthwise
  convolutions with LayerNorm, attention under a chunked mask over a 70-frame left context) and an RNN-T
  transducer. `backend(directoryURL:)` and the repository factories read the Hugging Face release; the
  registry name is `nemotron-asr-streaming`, and the family judge reads `nemotron_asr_streaming`.
- Its backend opens a live stream: the log-mel frames, the subsampler's and depthwise convolutions' past
  frames, each layer's key/value window, and the transducer's state carry from chunk to chunk, so the
  stream answers each chunk as the clip forward under the chunked mask does. A unit's result holds the
  final text and tokens its completed chunks added. `NFKMLXGenerationParameterKey.lookaheadFrames`
  picks 0, 1, 6, or 13 frames of lookahead (80 ms to 1.12 s chunks); the catalog's live profile declares
  the release's default.
- `NFKMLXNemotronASR.fineTune` retrains the transducer over the frozen encoder with NeMo's `RNNTLoss`
  (`NFKMLXNemotronASRObjective`), and a saved checkpoint reloads through `network(directoryURL:weightsURL:)`.
- `NFKMLXStreamCarry.history` keeps a layer's last frames without padding the first unit, the form a
  key/value window takes.

#### GTCRN, DeepFilterNet3, and FRCRN stream

- `NFKMLXGTCRNBackend` and `NFKMLXDeepFilterNetBackend` open live streams that answer each sample as the
  clip forward of every sample so far answers it. Each stream frames its samples as the clip's STFT does,
  runs the frames each unit completes through the network from the convolution history and recurrent
  state the frames before left, and overlap-adds the synthesis frames in the clip's order of addition.
  DeepFilterNet3's stream also carries its two feature normalizations, the convolutions' two frames of
  lookahead, and the spectrum frames its deep filter reads. A GTCRN stream answers a sample once it has
  read at most 32 ms of audio past it, and a DeepFilterNet3 stream at most 40 ms.
- `NFKMLXFRCRNBackend` opens a live stream through ClearerVoice's windowed decoding, the path a clip past
  two minutes takes: FRCRN's squeeze-excite gates pool over the whole input, so it answers a 1 s window
  every 0.75 s rather than a frame at a time, and each window's kept samples are those the windowed clip
  forward writes. The stream enhances the audio at its own level.
- A unit's result holds the enhanced samples as an `AVAudioPCMBuffer` under `NFKOutputAudio`, empty while
  the stream fills its first frames. A unit at another rate or channel count fails with
  `kNFKError_InferenceUnsupported`.
- The three carry stateful audio-chunk live profiles: GTCRN a 16 ms hop at 16 kHz with 32 ms of
  lookahead, DeepFilterNet3 a 10 ms hop at 48 kHz with 40 ms, and FRCRN a 0.75 s stride at 16 kHz with
  1 s.

#### Gemma 4, Qwen3-VL, and Pixtral fall back to the published precision

- The dense sizes of these families keep float32 as their default and load as published where float32 does not
  fit the budget and the published precision does. Through the catalog's builder this admits Qwen3-VL 2B on an
  8 GB Mac, Gemma 4 12B, Qwen3-VL 8B, and Pixtral 12B on 16 GB, and Gemma 4 E2B, E4B, and 31B and Qwen3-VL 32B on
  24 GB. A stated float32 stands and is refused where it does not fit.

#### The catalog states the layers and experts more models stream and page

- MADLAD-400 counts its two T5 stacks as its streamed layers. Wan 2.2 A14B and Animate split their facts into
  the stages their loaders plan, and each expert or Animate transformer states its blocks. Granite 4.0-H Tiny
  states its experts, so its `paged` choice falls from 13.8 GB to 6.0 GB.
- `measure.py` counts FLUX's double and single blocks together and reads T5's stacks in every release. FLUX.1 dev
  and schnell still refuse their headers to the measuring token.
- `-[NFKModelCatalog memoryTierSnapshotData]` and `inferkit-catalog tiers` write `Docs/model-memory-tiers.json`, the
  planner's figures for each variant on Macs of 8, 16, 24, and 32 GB, and a test compares the file with the planner.

#### A quantized hybrid release keeps its packed copy

- A Qwen3.5 or Qwen3.8 release loaded with `quantizationBits` writes its packed weights beside the release on
  the first load, in `inferkit-packed/q<bits>-g<group>.safetensors` with a manifest of the release files it
  was packed from, and later loads read that copy directly: Qwen3.8-27B at 4 bits reads about 15 GB in place
  of 54 GB and runs no packing. The copy is the packing element for element. A release file that changes
  is packed again; a folder that cannot be written, or a volume without room, packs on every load.
  `NFKMLXHybridLanguage.loadPackedWeights(into:fromDirectory:bits:groupSize:)` is the entry.

#### A quantized hybrid load reads each layer before it packs it

- `NFKMLXHybridLanguage.loadQuantizedWeights` evaluates a layer's tensors as they are read, then converts
  and packs them, and reads the embedding and output projection the same way. Before, the packing ran on
  the GPU in the same evaluation as the reads, so its command buffer waited on the disk, and under memory
  pressure a Qwen3.8-27B load at 4 bits could end in a GPU timeout.

#### Robust Video Matting and Silero VAD stream

- `NFKMLXRVM`'s backends open a live stream that carries the decoder's four recurrent states from frame to
  frame, as the clip backend does, at the reference's automatic downsample ratio. `NFKMLXMattingBackend`
  takes a `streamForward` for any matter that carries state.
- `NFKMLXSileroVADBackend` opens a live stream over 16 kHz mono audio: each 512-sample chunk is scored from
  the LSTM state and the look-back the chunks before it left, exactly as a clip of the same samples is
  scored. A unit's result holds a segment per chunk at or above the threshold, timed from the stream's
  start.
- Both RVM releases and Silero VAD carry stateful live profiles.

#### The stateless video-frame models are live

- MODNet, U²-Net-p, BiSeNet and BiSeNet V2, SegFormer-B0, DeepLabV3, Depth Anything V2 Small and 3 Small,
  SimpleBaseline pose, RetinaFace MobileNet-0.25, RF-DETR Nano, Small, and Seg Small, RT-DETR R18vd,
  Real-ESRGAN general x4v3, and the SwinIR lightweight scales carry a stateless video-frame live profile
  (`NFKMLXCatalogLive.swift`), image in and their output keys out.

#### Published benchmark scores for the catalog's models

- The catalog's descriptors carry the published score of each model on its task's reference benchmark
  (`NFKModelQualityScore`), each with its source and the day it was read:
  - MMLU-Pro: 20 language decoders.
  - LiveCodeBench: 18, ranked on v6.
  - The Open ASR Leaderboard: 5 recognizers.
  - FLORES-200 chrF++: the 3 NLLB releases.
  - GenEval: 12 image generators.
  - TTS Arena: Kokoro.
- `-[NFKModelCatalog qualityRankingsForTask:]` ranks them. A decoder with a LiveCodeBench score lists
  `code-generation` after its own tasks.

#### A decoder refuses a prompt that fills its window

- A prompt that fills the window a decoder's cache keeps (the `contextLength` load option, or a request's
  `NFKMLXGenerationParameterKey.contextWindow`) is refused before it runs, with `kNFKError_InferenceContextExceeded`,
  as one that fills the trained context is. Before, the cache dropped the prompt's first positions, such as a
  system prompt and its tools, and nothing told the caller. A reply that runs past the window still keeps the
  latest positions.

#### FLUX.1 holds LoRA adapters beside its transformer

- `flux.1-schnell` and `flux.1-dev` take the `adapters` load option under the `flux-1` base and declare
  `NFKParameterAdapterStrengths`, and `+[NFKMLXFlux backendWithDirectoryURL:residency:adapterURLs:strengths:error:]`
  builds one from Objective-C. The adapters stay unmerged beside the transformer's layers, and a staged release
  holds them again each time it loads the transformer.
- The reader takes diffusers' layout and the two that name the original model, kohya's and Black Forest Labs',
  whose fused attention and single-block projections split onto the transformer's separate layers. A [dev]
  adapter's guidance-embedding part is left out on [schnell]. A text encoder's adapter or an XLabs file is
  refused.
- A kohya adapter and a diffusers adapter held together at 0.8 and 0.6 give diffusers' velocity at bfloat16 at a
  cosine of 0.99999.

#### LTX-2.5's detailing IC-LoRA adapts a streamed transformer, at its type

- `NFKMLXLTX2LoRA.apply(_:to:strength:)` adapts a transformer whose blocks stream from the release. Before,
  a streamed block's empty placeholder stopped the process when the adapter read its shape, so DFR with the
  IC-LoRA loaded stopped on any machine that streams LTX-2.5's 22B transformer. Each adapter now takes its
  shape from the file, checked against the release's stored weight.
- The adapter's halves are held at the type the transformer computes in, and a float layer's sum is cast back
  to it, as peft holds an adapter at its base layer's type. Before, a bfloat16 transformer's adapted layers
  returned float32.
- Measured on the released weights: the IC-LoRA on LTX-2.5's distilled transformer at DFR stage 2's first call
  holds to diffusers with peft at float32 (prediction 0.9999999968550127, the adapter's contribution
  0.9999999721748168), and at bfloat16 inside the reference's own bfloat16 floor.

#### Whisper holds LoRA adapters beside its weights

- Every Whisper entry takes the `adapters` load option, lists its repository (`openai/whisper-small`, …) under
  `adapterBases`, and declares `NFKParameterAdapterStrengths`. A PEFT adapter trained with transformers names
  transformers' modules, and the port, which names them as openai-whisper does, reads each layer under its own
  name: `model.encoder.layers.N.self_attn.q_proj` is `encoder.blocks.N.attn.query`, and `encoder_attn` is the
  decoder's cross-attention. The tied output projection takes no adapter.
- Two released whisper-small adapters held at 0.7 and 0.6, one over every attention and feed-forward projection
  and one over the query and value projections, change the decoder's logits as PEFT's change them, at a cosine
  of 0.99999995, on transformers' own log-mel.
- A held adapter whose configuration names another PEFT type, or whose file holds an AdaLoRA's singular values
  (`lora_E`), is refused with that reason.

#### The language decoders hold LoRA adapters beside their weights

- The dense and mixture decoders (`qwen3`, `qwen3-moe`, `qwen2-moe`, `mixtral`, `gpt-oss`, `mistral`) and the
  Qwen3.5 hybrids take the `adapters` load option. Each entry lists its own repository under `adapterBases`,
  which a PEFT adapter names as its `base_model_name_or_path`, and declares `NFKParameterAdapterStrengths`.
- The option reads PEFT's `adapter_model.safetensors` and mlx-lm's `adapters.safetensors`, each
  scaled by the `adapter_config.json` beside it: `lora_alpha / r` (rsLoRA and the rank and alpha patterns
  included) for PEFT, `lora_parameters.scale` for mlx-lm. Each adapter stays unmerged beside the layers it
  names, a quantized layer included, so adapters stack and a request changes their strengths without a
  reload. A file without its configuration, a DoRA, a file that carries whole layers (`modules_to_save`), an
  embedding's adapter, or a layer that does not fit is refused before any layer changes.
- A conversation's kept prompt cache serves only the strengths it was computed at. The Qwen3.5 hybrid runs its
  cached single-position step uncompiled while it holds adapters, since a compiled step keeps the strengths it
  was traced at. Adapters need every layer held: a streamed decoder is refused.
- Two released Qwen3-0.6B adapters held at 0.8 and 0.5, one over the query and value projections and one over
  every projection, give PEFT's logits with both active at those strengths at a cosine of 0.99999999999, and
  the reference's greedy continuation.

#### Stable Diffusion holds LoRA adapters beside its weights

- Every Stable Diffusion entry (`stable-diffusion-v1-5`, `stable-diffusion-2-1-base`,
  `stable-diffusion-xl-base-1.0`, `sdxl-turbo`, `lcm-dreamshaper-v7`, and the fixed adapter entries) takes
  the `adapters` load option. Each adapter stays unmerged: an adapted layer adds
  `strength · alpha / rank · up(down(x))` to its own output, as PEFT's unmerged layer does, in the UNet and
  in both text towers, so adapters stack and a request changes their strengths through
  `NFKParameterAdapterStrengths` without a reload. A fixed adapter entry holds the adapters over its
  merged adapter.
- Two adapters held at their own strengths match diffusers' `load_lora_weights` + `set_adapters` at the
  reference picture's own 8-bit floor: on SD 1.5 a kohya style adapter over the UNet and the text tower
  stacked with the LCM-LoRA (image cosine 0.99999889), and on SDXL two kohya adapters, one over both
  text towers and one over the UNet's residual convolutions, one at a negative strength (0.99999926).
- `NFKMLXSDLoRA` reads kohya files spelled with the original model's block names
  (`lora_unet_input_blocks_…`, `middle_block_…`, `output_blocks_…`), which kohya writes for SDXL, and the
  text towers' keys (`lora_te_`, `lora_te1_`, `lora_te2_`, `text_encoder.`, `text_encoder_2.`). A PEFT file
  takes its scaling from diffusers' `lora_adapter_metadata`. Before, a file over the original block names
  was refused, and a merge read no metadata.
- `+[NFKMLXTextToImage backendWithModel:directoryURL:adapterURLs:strengths:error:]` builds a release with
  adapters held, from Objective-C; `NFKMLXLoadOptions.adapters()` reads the option.

#### LTX-2.5 renders by Diffusion Fidelity Rendering

- `NFKMLXLTX2Generator.rendersWithDFR` runs LTX-2.5's DFR recipe: stage 1 at half size with a generated keyframe
  slot at each segment end, the spatial upsampler, stage 2 at the full size with the detailing IC-LoRA
  (`loadDetailingLoRA(repo:revision:cacheDirectoryURL:)`) at weight 0.5, `dfrTemporalRounds` refine rounds that
  each double the frame count and the frame rate, and an optional tiled third spatial stage (`dfrEpilogue`).
  The backend reads `NFKMLXLTX2ParameterKey.dfr`, `.dfrTemporalRounds`, `.dfrEpilogue`, and a first frame under
  `NFKInputImage`.
- The pieces are public: `NFKMLXLTX2Pipeline.dfrPass`, `.temporalRound`, and `.rebuiltKeyframes`,
  `NFKMLXLTX2DFRLayout`, `NFKMLXLTX2AncestralScheduler`, `NFKMLXLTX2ImageCondition`, and `NFKMLXLTX2LoRA`, which
  loads LTX-2 LoRAs in Lightricks' key format. The transformer takes explicit token coordinates
  (`videoCoordinates`), and a LoRA adapter takes a `strength`.

#### Qwen3.5, 3.6, and 3.8 generate through a cache, quantized and windowed from the catalog

- `NFKMLXHybridLanguageNet` keeps a cache between passes: the full-attention layers' keys and values, and
  each gated delta-rule layer's convolution inputs and recurrent state. The prompt fills it in passes of up
  to 2048 positions, shortened while a pass's attention scores would pass 1 GiB and cut at whole 64-position
  chunks of the rule, and each generated token then runs alone. Before, every token ran the whole sequence
  through every layer again, and a long prompt's pass held its full attention scores and its logits for
  every position at once.
- `NFKMLXDecoderBackend.isCached` reports the cached path, and a request sets the window and the cache's
  quantization through `NFKMLXGenerationParameterKey.contextWindow` and the `cacheQuantization*` keys. A drafted
  run (`draftTokens` above 0 with a draft model loaded) keeps the drafting path.
- The `qwen3.5` family's entries (`qwen3.5-2b`, `qwen3.5`, `qwen3.5-9b`, `qwen3.8-27b`) declare
  `quantizationBits` (8, 6, 5, 4, 3, or 2, each layer packed as its last tensor arrives, then the token
  embedding and the output projection, and the decoder held resident), `contextLength` (4096 by default, up
  to the release's 262 144 positions), `cacheBits`, and `cacheGroupSize`, and the memory estimate counts the
  packed embedding and the attention layers' keys and values for the window. Qwen3.8-27B at 4 bits is
  estimated at 16.1 GB with a 4K window and 18.1 GB with a 64K window and an 8-bit cache.
- Under the fast arithmetic the delta rule runs as one Metal kernel (`NFKMLXGatedDeltaKernel`, a thread per
  value channel holding its column of the state), a single cached position of a recurrence layer runs as one
  compiled step, and the attention layers read the cache through MLX's fused attention. The cached path of
  `NFKMLXDecoderBackend` builds each token's pass on the previous token before reading it, so the graph is
  built while the GPU runs the pass before. Generating Qwen3.5-2B through the cache at float32 gives every
  greedy token of the uncached pass, with a worst logit cosine of 0.9999999999947 over 16 steps.
- Measured on an M1 Max in a release build, Qwen3.8-27B at 4 bits with an 8-bit cache decodes 13.3 tokens a
  second after a 64-token prompt and 8.9 after a 23,000-token one, fills the 23,000-token prompt at 64 tokens
  a second, and peaks at 17.6 GiB under `NFKMLXGPU.applyStandingLimits()`.

#### Custom functions run on the caller's stream

- Every custom function in InferKitMLX (the PyTorch-exact kernels, the reference scans, the staged batch norm)
  is made through `NFKMLXCustomFunction.make`, which places the nodes carrying its gradient on the stream the
  caller's operations run on. Before, each call waited on a fence into MLX's C++ default stream and another
  back, about half a millisecond whatever the input's size. A chain of 64 PyTorch-exact SiLU calls over 17,408
  values takes 5.4 ms where it took 34 ms.

#### LaMa and SD inpainting download from the catalog

- `lama-inpaint` downloads `big-lama/models/best.ckpt` from `camenduru/big-lama`, the checkpoint inside the
  publisher's `big-lama.zip` byte for byte, which the loader reads as published. Before, the catalog listed
  the archive and refused the download as needing a converter.
- `sd-inpaint` downloads the release directory as published (the UNet, autoencoder, and text encoder as
  half-precision safetensors, with the tokenizer and configurations) and builds from it through
  `+[NFKMLXStableDiffusionInpaint backendWithDirectoryURL:error:]`, which loads the networks at float32 and
  encodes the empty prompt with the release's text encoder. Before, the catalog listed three pickle
  checkpoints for a conversion and refused the download.

#### Qwen3.5, Codestral Mamba, and Open-Jev stream the layers past the working set

- `NFKMLXHybridLanguage.backend(directoryURL:precision:residency:)` holds the Qwen3.5 decoder as the
  residency says. Under `.automatic` a release that fits loads whole, and one that does not (Qwen3.8 27B at
  bfloat16 on a 32 GB machine) holds the first layers that fit and reads the others from the release on
  every pass. `NFKMLXDecoderBackend` reports `streamedLayerCount` and `streamedBytesPerPass`, and its
  `modelInfo` names the streamed residency. A failed read fails the request, and the next request reads
  every layer again.
- `NFKMLXMamba.backend(directoryURL:precision:residency:)` streams Codestral Mamba's blocks the same way
  (`NFKMLXMambaBackend.streamedLayerCount`).
- `NFKMLXOpenJev` builds at a residency (`network`, `openJev`, and `backend` with `precision:residency:`, and
  the variant download factories). The factories without one plan under `.automatic`, so Open-Jev 27B
  builds where its 52 GB base does not fit. The adapter and the head stay held, and a streamed layer keeps
  its adapter between passes. A failed read fails the question, and the next question reads the base again.
- A layer stream empties only the tensors the release holds, so a parameter the release lacks (an
  adapter's) stays resident.
- Open-Jev holds its adapter at float32, and each adapted projection's output takes the decoder's element
  type, as PEFT holds an adapter over a bfloat16 base. `NFKMLXLoRALinear.resultType` sets that type; nil,
  the default, keeps the type the sum promotes to.
- The catalog entries of all three declare the residency and precision options.
- Measured against layer-by-layer references that equal a whole load bit for bit: Qwen3.5-9B at float32
  with 23 of 32 layers streamed (logit cosine 0.99999999999711, greedy 16/16), Qwen3.8-27B at bfloat16 with
  49 of 64 streamed (logits 0.99998287 against the bfloat16 reference, greedy 16/16), Codestral Mamba 7B at
  float32 with 27 of 64 blocks streamed (logits 0.99999999999894, greedy 12/12), and Open-Jev 27B at
  bfloat16 with 56 of 64 streamed (every question decides as the loader does, logits within 0.0634).

#### Qwen3.5 drafts with a smaller Qwen3.5

- The catalog lists the Qwen3.5 releases as entries of their own: `qwen3.5-2b`, `qwen3.5` (4B), `qwen3.5-9b`,
  and `qwen3.8-27b`. The `qwen3.5` entry is Qwen3.5 4B alone. Each larger release takes the smaller ones as
  its draft model (`NFKModelLoadOptionDraftModel`, `NFKModelLoadOptionDraftBits`).
- `NFKMLXHybridLanguage.backend(directoryURL:draftDirectoryURL:precision:residency:draftBits:)` builds a
  drafted backend. The draft loads at its release's precision and is quantized to 4 bits by default, its
  embeddings included, and the release is planned against what the draft leaves of the working set.
  `NFKMLXDecoderBackend.hasDraftModel` and `lastSpeculativeReport` describe it, and
  `NFKMLXGenerationParameterKey.draftTokens` sets the proposals a round (4 by default, 0 to decode without
  the draft). At temperature 0 the reply is the release's greedy reply. A drafted job reports the reply as
  it grows.

#### LTX-2.5 decodes through its diffusion decoder and refines in two stages

- `NFKMLXLTX2DiffusionDecoderNet` runs LTX-2.5's diffusion video decoder (`diffusion_decoder/`): four
  stages of 3-D neighborhood attention build a context volume from the latent, and a one-step diffusion
  over patchified pixels decodes it, untiled or in the reference's blended tiles.
- `NFKMLXLTX2LatentUpsamplerNet` runs the spatial ×2 (`latent_upsampler/`) and temporal ×2
  (`temporal_latent_upsampler/`) latent upsamplers; `NFKMLXLTX2Pipeline.refine` runs the two-stage distilled
  recipe's second stage.
- `NFKMLXLTX2Generator` gains `decodesWithDiffusionDecoder`, `refinesUpsampled`, and `upsamplesTemporally`,
  each off by default, and the backend reads `NFKMLXLTX2ParameterKey.diffusionDecode`, `.twoStageRefinement`,
  and `.temporalUpsampling`. A download of LTX-2.5 fetches the three folders (2.1 GB).

#### A long prompt prefills within memory

- The language decoder (`NFKMLXLanguageNet`) prefills a prompt in passes of at most 2048 tokens
  (`defaultPrefillChunk`, mlx_lm's step) when `prefillChunkSize` is unset. A pass is shortened further
  while its attention scores, four bytes for each head, query, and key it sees, would pass 1 GiB
  (`prefillScoreBudget`). Each pass attends through the cache to the prefix before it, so the logits
  are those of one pass. Before, an unset chunk size ran the prompt as one pass: a 23 000-token prompt
  on Qwen3-1.7B in bfloat16 asked Metal for 34 GB of scores at once and ended the process.

#### An MLX error fails the run

- A run through an MLX backend's lifecycle records an MLX error and throws it as
  `NFKMLXError.runtimeFailure`, with MLX's message, in place of mlx-swift ending the process. The
  language, Granite, and DeepSeek backends stop generating at the first failed evaluation and empty the
  prompt cache or the conversation cache the run wrote into. Loading a model still ends the process on
  an MLX error, as does a run on a Granite, DeepSeek, or Gemma 3 backend built directly rather than
  through the registry or the catalog.

#### Vision processors treat alpha as their references do

- Pixtral and SmolVLM2 composite an image with alpha onto white before resizing, as their reference
  processors' `convert_to_rgb` does. Gemma 4 and the FLUX.1 and SD3 ControlNet control images drop
  alpha and keep the stored color, as Pillow's `convert("RGB")` does. Before, each drew the image into
  a premultiplied or opaque 8-bit context, which composited it onto black, so a transparent background
  reached the model black. Opaque images read as before.

#### An image with alpha reads as straight color

- Every MLX backend reads an input image's color unpremultiplied by its alpha, as Pillow decodes a PNG.
  Before, a `CGImage` or `CVPixelBuffer` input was drawn into a premultiplied 8-bit context and its color
  arrived multiplied by alpha: 200 under alpha 128 read as 100. TripoSR's framing, the matting backends,
  and the detectors saw translucent edges darkened. The image is now drawn at 16 bits and divided back by
  alpha, which recovers every 8-bit color under a nonzero alpha exactly. Opaque images read as before.
  A pixel of zero alpha reads as zero color. An `MTLTexture` still reads as its bytes.

#### TripoSR keeps an opaque picture's proportions

- An opaque image is centered on a mid-gray square of its longer side before the square resize, so a
  picture that is not square keeps its proportions. Before, it was resized straight to the square, as
  the reference does, and an 800 × 533 photograph came out squeezed across its front. A square opaque
  image is used as it is, and an image with alpha is framed as before.

#### Stable Fast 3D reconstructs a textured object from one image

- `NFKMLXStableFast3D` (`stable-fast-3d`) reconstructs an object with a PBR material from one image: a
  DINOv2-large tokenizer modulated by the camera, a two-stream transformer over a 3 × 96 × 96 bank of
  triplane tokens and a set of latents, a pixel-shuffle upsampler, and MLP heads for density, a vertex
  offset, the albedo, and a perturbed normal. Marching tetrahedra over the release's deformed tetrahedral
  grid gives the surface, a box projection unwraps it into an atlas, and the albedo and the normal are
  baked into textures. An OpenCLIP ViT-B/32 estimates the roughness and metalness, and an illumination
  head estimates 24 spherical-Gaussian light amplitudes.
- The result is an `NFKMesh` under `NFKOutputMesh` with texture coordinates, normals, and an
  `NFKMeshMaterial`, in glTF's frame. The release's `model.safetensors` loads directly beside the grid
  (`160_tets.npz`, from the release's code repository); the catalog download fetches both.
  `NFKMLXStableFast3DParameterKey` sets the atlas size, the density threshold, the foreground framing,
  the texture format (PNG, or the release's JPEG), and the illumination estimate.
- `NFKMLXStableFast3DParameterKey.referenceArithmetic` runs the network and its field decoder on the CPU
  in float32, each operation as the release's torch runs it on Apple silicon. The run takes longer and
  returns the release's own mesh, which the GPU path cannot reproduce: the unwrapper's atlas changes
  with ulp-level differences in the scene code.

#### TripoSR's mesh stands upright in glTF's frame

- TripoSR returns its `NFKMesh` in glTF's frame, which `NFKMesh` documents: y up, and the object facing
  +z, toward the camera that took the picture. The reference's own frame has the up along +z and the
  front toward +x, so a GLB, PLY, or OBJ written from the mesh lay on its side and edge-on in a y-up
  viewer. The positions turn `(x, y, z) → (y, z, x)`, a rotation that keeps the winding.

#### Every MLX image input takes a pixel buffer

- An MLX backend reads a `CVPixelBuffer` under an image key, as the core's contract has every taker
  do, beside a `CGImage` and an `MTLTexture`. A pixel buffer is 32BGRA or 32RGBA, which is what
  `NFKValueCoding` and `NFKImageCoding` make of an image file. Before, the image bridge refused it, so
  TripoSR, the detectors, the segmenters, and every other backend reading through the bridge failed
  on an image read from a file, and Face Alignment, RetinaFace, SigLIP 2, its probe, and the Qwen-VL
  Sa2VA releases took a `CGImage` alone.

#### Granite 4.0-H continues a named conversation

- A request that names its conversation under `NFKParameterConversationKey` continues from the
  prefill of that conversation's last prompt where its own prompt extends it, and reports the kept
  tokens under `cachedTokens`. A prompt that does not extend the last one starts again. On the
  released 1B, a tool turn of 335 tokens with 295 kept answered in 3.08 s, against 5.82 s fresh, with
  the same reply.
- `NFKMLXGraniteBackend` takes the conversation-cache controls the other language backends have:
  `conversationCacheByteBudget` (2 GiB), `conversationCacheCount`, `conversationCacheBytes`,
  `resetPromptCache(forConversation:)`, `resetPromptCache()`, `releaseIdleConversationCaches()`,
  and the cache figures in `backendStatus`. The catalog declares the conversation key.

#### Granite 4.0-H generates against its caches

- The Granite 4.0-H backend runs the prompt once and then each new token alone. The Mamba-2 layers
  carry their convolution's last inputs and their scan's state (`NFKMLXMamba2Cache`), and the
  attention layers their keys and values. Before, every token reran the whole sequence. On the
  released 1B, a 1076-token tool prompt answered in 14.6 s where it took 352.6 s, with the same 28
  greedy tokens.
- The cached steps give the whole sequence's logits within 9.3e-7 on the tiny dense and mixture
  geometries.

#### Granite 4.0-H answers a chat

- A message list renders through the release's chat template, plain chats as well as tool requests,
  and the reply stops at the generation config's end markers. Before, a plain chat was joined into
  text, and Granite 4.0-H 1B, an instruct release, ended its reply before its first token.
- The download fetches `chat_template.jinja` and `generation_config.json`, which the Granite releases
  ship beside the tokenizer. Before, a downloaded release had no template, so a tool request's tools
  never reached the prompt. A release downloaded before reads partial until the next download fetches
  them.
- A raw `NFKInputPrompt` is read verbatim, as before, and a release without a template joins the
  messages.

#### TripoSR reconstructs an object from one image

- `NFKMLXTripoSR` (`triposr`) is the toolkit's first 3D-generation model: a DINO ViT-B/16 image
  tokenizer, a 16-block transformer that turns a learned bank of triplane tokens into three feature
  planes by cross-attending to the image, a transposed-convolution upsampler, and a 9-layer MLP that
  reads density and color from the planes. Marching cubes over the density grid gives the mesh and the
  decoder colors its vertices; the result is an `NFKMesh` under `NFKOutputMesh`.
- The release's `model.ckpt` loads directly. `NFKMLXTripoSRParameterKey` sets the grid resolution, the
  density threshold, the foreground framing of an image with alpha (the reference demo's preparation),
  and whether vertices are colored.

#### A tool call whose arguments do not read is still a call

- A call whose name reads comes back under `NFKOutputToolCalls`, with finish reason `tool_calls`, in
  every tool-call format. Before, a call whose JSON did not read stayed in `NFKOutputText` as markup,
  with finish reason `stop`.
  - A JSON call that is not one whole value, such as one missing its closing brace, is read from its
    `name` and the first whole value after its `arguments` key.
  - Arguments that do not read as an object leave `arguments` empty and keep the model's text under
    `argumentsJSON`, the shape the core gives a remote provider's call whose arguments are not an
    object. A tool loop answers such a call with an error, and the model can write it again.
  - A call is read whatever tool it names, and the caller answers a name it did not declare. A span
    with no name to read stays in the text.

#### A request sets an embedding's width and Canary's languages

- Qwen3-Embedding, EmbeddingGemma, and Qwen3-VL-Embedding read `NFKParameterEmbeddingDimensions`: the
  embedding is truncated to that width and normalized again, as the `outputDimensions:` factories build
  it. The catalog declares it within each model card's range: 32 to 1024 for Qwen3-Embedding 0.6B, 64 to
  2048 for Qwen3-VL-Embedding 2B, and 768, 512, 256, or 128 for EmbeddingGemma.
- Breaking: Canary reads the spoken language under `NFKParameterSourceLanguage` (default `en`) and a
  translation's target under `NFKParameterTargetLanguage`, and no longer reads a language or a `src>tgt`
  pair from `NFKInputPrompt`. Each is one of `NFKMLXCanary.supportedLanguages`, the 25 codes the model
  card lists, and a translation has English on one side; a request outside these is refused. The catalog
  declares both as choices.

#### A request sets the detectors' thresholds and the readers' output length

- `NFKMLXDetectionParameterKey.confidenceThreshold` sets the score a detection must reach, and
  `NFKMLXDetectionParameterKey.overlapThreshold` the IoU above which non-max suppression drops a box,
  for one request. Each defaults to the model's own value.
  - YOLOv8, YOLOv9, YOLO11, and YOLO12 read both (0.25 and 0.7), and YOLOv10 and YOLO26, which suppress
    nothing, read the confidence alone.
  - RT-DETR, RT-DETRv2, RF-DETR, and RF-DETR segmentation read the confidence (0.3), and the Table
    Transformer reads it with `NFKMLXTableTransformer.confidenceThreshold` (0.6) as the default.
  - RetinaFace's backend reads both (0.8 and 0.4).
- `NFKMLXVoiceActivityParameterKey.speechThreshold` sets the speech probability a frame must reach for
  Silero VAD and the MarbleNet VAD (0.5).
- TrOCR and Sa2VA read `NFKParameterMaxTokens`, with `NFKMLXTrOCR.maximumTokens` (64) and
  `NFKMLXSa2VA.maximumTokens` (256) as the defaults. The option's maximum is the decoder's position limit:
  511 or 1023 tokens for TrOCR, by release. Before, those process-wide values cut every long
  line or answer short, and a request could not lengthen one.
- Every catalog entry of these models declares the keys its backend reads, as request options at the
  backend's default, and each backend lists them in `supportedParameterKeys`. Before, the thresholds
  were fixed at build, so a backend the catalog built applied its defaults to every request.

#### Kokoro speaks in any released voice, and Chatterbox clones the voice a request brings

- Kokoro reads `NFKParameterVoice` from each request, naming one of the release's voicepacks, with the
  build's `voiceName` as the default. A voicepack is read from the release's `voices/` the first time a
  request names it and kept. A name that is not a voicepack's, or that is not letters, digits, `_`, and
  `-`, is refused.
- `NFKMLXKokoro.releaseVoiceNames` lists the 54 voicepacks of the v1.0 release, and
  `NFKMLXKokoro.defaultVoiceName` is `af_heart`. The `kokoro-82m` descriptor declares the voice as a
  request option with every voicepack as a choice, titled with its language and voice.
- The Kokoro download, through the catalog and through `kokoroBackendWithRepo:…`, fetches every
  voicepack: the build's voice is required and the other 53 are optional, which adds 27.7 MB, about
  360 MB in all. Before, only the build's voice was downloaded, so no other voice could be chosen.
- Chatterbox reads a WAV clip under `NFKInputVoiceReference`, an `NFKAudioAsset` or its data, and speaks
  that request in the clip's voice. The `chatterbox` descriptor declares the input. Before, a voice was
  cloned only through the factory's `voiceURL`, which the catalog's build leaves nil, so a backend the
  catalog built spoke only the release's built-in voice.
- `NFKMLXSpeechBackend` takes `inputKeys:` beside `parameterKeys:`, the request inputs its closure reads,
  and declares them in `supportedInputKeys`.

#### The language models stream a submitted job and stop when it is cancelled

- `NFKMLXLanguageBackend` and `NFKMLXDecoderBackend` implement `submitInferenceJobForRequest:`. Each
  partial result holds the answer so far under `NFKOutputText` and a reasoning model's chain so far under
  `NFKOutputReasoning`, split at the markers the finished result is split at, and each extends the one
  before it. Text that may still become a marker is held back, and the answer stops at a call marker
  when the request offers tools. The progress is the share of the token limit produced. Cancelling the
  job ends generation at the next token. Before, a job ran the whole generation with no partial result
  and kept generating after it was cancelled, so `NFKInferenceServer` streamed nothing for these models
  until the reply was finished.

#### Release pages are page sources, and NU-Wave 2 downloads

- HAT ×4, MODNet, U²-NetP, RIFE v4.13, Fast Neural Style, and StoRM name their release pages as
  `NFKModelSourceKindPage` sources. NU-Wave 2 downloads the release's checkpoint from Google Drive's
  direct address (20,887,965 bytes), so it has a download size and downloads through `NFKHFHub`.

#### Hunyuan-MT, Hunyuan-MT-Chimera, and Hy-MT2-30B-A3B translate

- `NFKMLXHYMT` translates with Tencent's Hunyuan-MT 7B (Tencent Hunyuan Community License) through its
  card's instruction (`NFKMLXHYMTRelease.hunyuanMT`, `hunyuan-mt`), and with Hy-MT2-30B-A3B (Apache-2.0),
  Hunyuan's mixture of experts, whose experts page from the release (`NFKMLXHYMTVariant.hyMT2_30B_A3B`,
  `hy-mt2-30b-a3b`, its own template with reasoning turned off). Both are at reference parity against
  transformers.
- Hunyuan-MT-Chimera 7B fuses candidate translations of a segment into one (`.hunyuanMTChimera`,
  `hunyuan-mt-chimera`). A request names the candidates under
  `NFKMLXTranslationParameterKey.candidateTranslations`; a translator that fuses candidates adopts
  `NFKMLXTranslationRefiner`, and every other translator refuses a request that names them.
- The language decoder reads Hunyuan's mixture of experts (`hy_v3`): a dense first layer
  (`denseLeadingLayerCount`), a sigmoid router whose per-expert bias shifts the choice and whose kept
  scores are renormalized and scaled (`sigmoidRouterScale`), an ungated shared expert
  (`gatesSharedExpert`), and the experts summed in float32 as transformers 5 dispatches them
  (`sumsExpertsInFloat32`). The resolver's `hymt` judge reads a `hy_v3` repository through
  Hy-MT2-30B-A3B's entry.

#### HY-MT1.5 and Hy-MT2 translate 38 languages

- `NFKMLXHYMT` translates with Tencent's HY-MT1.5 (Tencent HY Community License) and Hy-MT2 (Apache-2.0),
  1.8B and 7B each, prompted with each model card's instruction inside the release's chat template: the
  shipped language decoder underneath, the `hy-mt1.5` and `hy-mt2` registry names, the `@objc`
  factories by directory and `NFKMLXHYMTRelease` and by `NFKMLXHYMTVariant`, a LoRA recipe over the
  language family's, and reference parity against transformers.
- The language decoder reads Hunyuan's dense configuration (`hunyuan_v1_dense`):
  `normalizesRotatedQueryAndKey` normalizes each head's queries and keys after the rotary embedding,
  and a `dynamic` `rope_scaling` that states `alpha` raises the rotary base. Cross-layer attention is
  refused. The release tokenizer reader takes the 1.8B releases' three-Split pre-tokenization.
- The resolver's `hymt` judge reads a `hunyuan_v1_dense` repository whose tokenizer carries one of the
  HY-MT chat templates' markers, through Hy-MT2's entry.

#### The exact GELU takes torch 2.13's error-function exponential

- The GELU kernels' error function takes torch's `exp_u20`, with Sleef's `expf` for a 4-lane group that holds an
  argument beyond 87.34, as torch 2.13 and later compute it. A float32 GELU and its gradient match torch 2.14 bit
  for bit; torch 2.2 to 2.8 round about 7% of values one or two units apart at the same accuracy.
- Every reference kernel compiles with Metal's multiply-add fusing off, so a multiply and an add fuse only where
  the kernel writes `fma`.
- `run_reference.py` names the torch release in each record's safetensors metadata.

#### A half-precision GELU returns torch's gradient, and MetricGAN+ computes torch's `expm1`

- `NFKReferenceRounding.gelu` over bf16 and float16 returns torch's `GeluBackward` gradient, formed in float32 and
  rounded once. It matches torch 2.2 to 2.14 on every bf16 input whose gradient is a normal float32.
- MetricGAN+'s enhanced magnitude takes `torchExpm1`, Sleef's `expm1f` as torch computes it. MLX's GPU `expm1`
  reads up to 336 units high, because its argument reduction drops the low part of `ln 2`.

#### Depth Anything V2's metric training holds every figure to twice the reference's float32 distance

- The head's 1×1 output convolution sums its weight gradient one image row at a time
  (`NFKMLXStagedReduction.pointwiseConvolution`). MLX's one-product gradient over the 518-pixel map landed 3.6
  times as far from float64 as the reference's float32 gradient, and the row-staged one lands 1.3 times as
  far. The prediction and the inference path are unchanged bit for bit.
- The training parity test drops its absolute minimums: the prediction, the loss, the global norm, each recorded
  gradient, and the loss after one step are held to twice the reference's float32 distance from float64.

#### Every exact GELU computes torch's error function

- Each model's exact GELU takes `NFKReferenceRounding.gelu`. A float32 input runs the error function of torch's
  vectorized kernels and returns the gradient of torch's `GeluBackward` formula, at torch's distance from float64
  (8.8e-8 forward, 9.9e-8 gradient).
  MLXNN's `gelu` reads 2.0e-7 and 1.6e-7, because MLX's GPU error function reads up to 13 units high for
  arguments from 0.93 to 2. A half-precision input forms in float32 and rounds once, as torch rounds it.
- The models that called MLXNN's `gelu` directly take it as well: All-In-One, BiRefNet, Chatterbox, CodeFormer,
  DDColor, DeBERTa-v2, Depth Anything V2 and 3, Florence-2, HAT, Laya, ModernBERT, Mimi, MuScriptor,
  open-jev-deberta, Pixtral, RF-DETR, RT-DETR, Resemble Enhance, SAM, SAM 2, SAM 3, SegFormer, SwinIR, TrOCR,
  V-JEPA 2, ViTPose, VoiceRestore, wav2vec 2.0, and Whisper.

#### A reply with no token limit runs to the room its context leaves

- The language, Qwen3.5 and Qwen4, Granite, Nemotron, Mamba, Gemma, Gemma 3, 3n, and Gemma 4 multimodal, DeepSeek,
  and Phi-4-multimodal backends run a request that sets no `NFKParameterMaxTokens`, over build options that set no
  `maxTokens`, to an end token or to the positions the context leaves after the prompt, as OpenAI's API does.
  Where the cache keeps a window the prompt does not fill, the window bounds the run. Before, such a request stopped
  at 256 tokens. A release that states no context still stops at 256.
- `NFKMLXGenerationOptions.maxTokens` counts as set even at its default, so a backend built with `maxTokens = 256`
  stops at 256. A direct `generate` call and `NFKMLXPhi4MM.generate(messages:options:)` keep 256 by default.
- The catalog's Maximum tokens option declares no default for these models. The image-question backends keep their
  128-token answers.

#### Fast style transfer trains a new style as the PyTorch examples train it

- `NFKMLXStyleTransfer.fineTune` trains `TransformerNet` as `neural_style.py train` does: every parameter from a fresh
  draw, a content term over VGG-16's relu2_2 at 1e5, a style term over the Gram matrices of relu1_2, relu2_2,
  relu3_3, and relu4_3 at 1e10, and Adam at 1e-3 with no schedule.
- `NFKMLXStyleTransferObjective` is the loss. It takes torchvision's VGG-16 weights and the style image, whose Gram
  matrices it computes once.
- `NFKMLXStyleTransferNet` is public, and `NFKMLXStyleTransfer.network(weightsURL:)` builds it. A fresh network
  draws its convolution biases as `torch.nn.Conv2d` does.
- `NFKMLXVGG16Features` stops at the last activation an objective reads.
- `NFKMLXStyleTransferNet`, `NFKMLXVGG16Features`, and the objective run in float64 on MLX's CPU, which has no
  float64 convolution: a float64 input takes one matrix product per kernel tap.

#### AdaIN's decoder trains as naoto0804's `train.py` trains it

- `NFKMLXAdaIN.fineTune` trains the decoder with the normalized VGG-19 encoder frozen: a content term between the
  decoded image's relu4_1 features and the normalized features, a style term over the per-channel means and
  deviations of relu1_1 through relu4_1 at 10, and Adam at 1e-4 divided by `1 + 5e-5 · i` before update `i`.
- `NFKMLXAdaINObjective` is the loss, and `NFKMLXAdaINAugmentation` the training transform's random 256-pixel crop.
- `NFKMLXAdaINNet`, `NFKMLXAdaINEncoder`, and `NFKMLXAdaINDecoder` are public, and
  `NFKMLXAdaIN.network(encoderURL:decoderURL:)` builds them. The encoder returns relu1_1 through relu4_1 through
  `intermediates(_:)`. The decoder loader reads a decoder saved after fine-tuning.
- `NFKMLXLearningRateSchedule.inverseTime(decay:)` divides the rate by `1 + decay · k`.

#### NAFNet fine-tunes on degraded and clean pairs as its option files train it

- `NFKMLXNAFNet.fineTune` trains NAFNet as megvii-research's basicsr `ImageRestorationModel` does: every parameter,
  `PSNRLoss`, AdamW with betas 0.9 and 0.9, the gradient clipped at 0.01, and a cosine schedule to 1e-7.
  `NFKMLXNAFNetTrainingRecipe` holds each release's option file: `.sidd`, `.siddWidth64`, `.goPro`,
  `.goProWidth64`, and `.reds`.
- `NFKMLXNAFNetObjective` is the loss, and `NFKMLXNAFNetAugmentation` the paired dataset's random crop, flips,
  and transpose, with an undersized pair mirrored to the crop size.
- `NFKMLXNAFNetNet` is public, and `NFKMLXNAFNet.network(weightsURL:configuration:)` builds it. Its forward
  zero-pads to a multiple of 16 and crops back, as the reference's does; it had padded by repeating the edge.
- The channel layer norms use basicsr's epsilon of 1e-6 in place of 1e-5.

#### Hybrid Transformer Demucs fine-tunes through both branches as demucs v4's solver trains it

- `NFKMLXHTDemucs.fineTune` trains Hybrid Transformer Demucs as demucs v4's `solver.py` does, every parameter
  through both branches. `NFKMLXHTDemucsTrainingRecipe.htdemucs` is the grid that trained the release, Adam at
  3e-4 with every augmentation, and `.htdemucsFineTune` the per-stem fine-tune that made `htdemucs_ft`: AdamW at
  1e-4 with 0.05 decay on the transformer, the gradient clipped at 5, and only the crop and the flips.
- `NFKMLXHTDemucsNet.estimate(_:)` separates a batch at the clips' own length, each clip normalized by its own
  statistics. The STFT pair runs in MLX, so a gradient reaches the spectrogram branch through the inverse. The
  bottleneck drops activations at `NFKMLXHTDemucsConfiguration.transformerDropout` (0.02, every release's) in
  training.
- The 4,096-point transforms run as radix-4 stages with exactly rounded twiddles, at the reference pocketfft's
  1.2e-7 relative error. MLX's direct GPU transform carries 6.9e-7, and the spectrogram branch's gradients
  carried the difference.
- The loader copies the releases' float16 tensors into float32 parameters, as the reference's
  `load_state_dict` does. A half-precision parameter returned its gradient at half precision.
- The GELUs compute torch's error function and return torch's closed-form gradient,
  `dy · (x · φ(x) + Φ(x))`. MLX's GPU error function reads up to 13 units high for arguments from 0.93 to 2,
  and the bias added up in the gradients summed over every position behind a GELU.
- A new network's attention projections, layer scales, and residual-branch widths start at the reference's
  values: Xavier-uniform projections, scales of 1e-4 and 1e-3, and branches compressed by 8.
- `NFKMLXHTDemucs.network(weightsURL:configuration:)` builds the network, and a checkpoint `NFKMLXWeights` saved
  reloads through `backend(weightsURL:)`.

#### A conversation's cache past its window, and a one-message chat

- A prompt cache, a conversation's under `NFKParameterConversationKey` or the retained one, starts over when its
  window has dropped the sequence's first positions, since every prompt reads from position 0. Before, a later
  turn reused the prefix it matched from a cache that no longer held its start, and Qwen3 0.6B past its default
  4,096-position window answered one repeated character.
- The language, Qwen3.5 and Qwen4, Granite, Nemotron, Mamba, Gemma, Gemma 3, 3n, and Gemma 4 multimodal backends
  read `NFKInputMessages` before `NFKInputPrompt`, as the key states, so a request carrying both renders its
  message list through the chat template. The server's chat routes send both for a conversation of one user
  message, which reached these backends as raw text.

#### Demucs v2 fine-tunes on separated stems as its training script trains it

- `NFKMLXDemucs.fineTune` trains Demucs v2 as the `v2` branch's `train.py` does: the stems are augmented and summed
  into the mix, and the network's unpadded estimate is held to the stems trimmed to its middle by L1, under
  torch's Adam at 3e-4. `NFKMLXDemucsNet.estimate(_:)` is that forward, and `validLength(_:)` is public.
- `NFKMLXDemucsObjective` is the solver's loss, L1 or L2 over per-stem weights; `stem(_:of:)` trains one stem.
  `NFKMLXDemucsAugmentation` holds the solver's augmentations in each branch's order: the crop, the channel and
  sign flips, the gain, and the remix.
- `NFKMLXDemucs.network(weightsURL:configuration:)` and `backend(weightsURL:)` read a checkpoint's width, depth,
  bottleneck layers, stems, and channels from the file, so a checkpoint `NFKMLXWeights` saved at any size
  reloads.

#### pplx-decider v1.2: typed decisions in one pass

- `NFKMLXPplxDecider` runs Perplexity's open-weight decision models, `perplexity-ai/pplx-decider-flash-v1.2`
  (fine-tuned from Qwen3.5-4B) and `perplexity-ai/pplx-decider-v1.2` (from Qwen3.8-27B), behind
  `NFKMLXDecisionBackend`: `NFKDecisionQuestion`s in, `NFKDecisionAnswer`s out, as `NFKTypeSafeBackend` answers.
  One sequence holds the state and every question, each question's options under answer codes and a
  `<|fim_suffix|>` marker, and a readout scores the options at each marker. The prompt, the special-token
  escaping, the calibrated temperature, and the answers follow the release's `pplx_decider` package (protocol
  version 3), and a request past the length limit splits its questions in halves as the reference splits them.
- The factories build a release directory at its published bfloat16, at float32, or with the decoder packed to 2
  to 8 bits as it loads (`deciderWithDirectoryURL:quantizationBits:error:`), which fits the 27B in about 15 GB at
  4 bits. The download factories take the variant and the bits. The registry names are
  `pplx-decider-flash-v1.2` and `pplx-decider-v1.2`, and the catalog entries declare the precision and the
  quantization; the resolver reads another `qwen3_5` repository that carries the readout and the protocol files.
- `fineTune(examples:steps:)` trains a LoRA adapter over the text model and the readout on target distributions,
  `saveAdapter(to:)` writes the adapter in PEFT's layout with the readout, and
  `deciderWithDirectoryURL:adapterDirectoryURL:precision:error:` reloads it over the release.
- `NFKMLXHybridLanguageNet` reads its full-attention layers bidirectionally where asked (`NFKMLXHybridAttention`),
  reads a `Qwen3_5Model` save's `language_model.` layout, and `NFKMLXHybridLanguage.loadQuantizedWeights` packs a
  release layer by layer as it reads the shards.
- At bfloat16, pplx-decider's full-attention layers compute as torch's MATH `scaled_dot_product_attention` does
  (`NFKMLXHybridConfiguration.halfPrecisionAttention`), the attention its release asks for, and the published
  precision is held to the release's own bfloat16 run layer by layer.
- Images are not read: the releases' vision tower is not ported.

#### A reply runs to the room its model's context leaves

- Every catalog model that takes `NFKParameterMaxTokens` declares the option's maximum, the most tokens one reply
  may run to: a decoder's trained context (`max_position_embeddings`, the least across its variants), and a
  translator's or Florence-2's decoder positions. Where no measurement reads it, the entry states it: 131,072 for
  Gemma 3 4B, 12B, and 27B, 262,144 for Codestral Mamba, 8,192 for the SmolLM2 GGUF, and 512 for MADLAD-400.
- The language, Qwen3.5 and Qwen4, Granite, Nemotron, Gemma 3, 3n, and 4, DeepSeek, Phi-4-multimodal, Qwen3-VL, and
  Pixtral backends bound a run's token limit by the positions the context leaves after the prompt, and refuse a
  prompt that fills it, naming both counts. SmolVLM decodes nothing for such a prompt. The context-length load
  option still bounds the cache, which keeps a window of the latest positions.
- A GGUF release reads its context length from `<architecture>.context_length`.
- Gemma 4's rotary embedding turns positions past its 4,096-position table, so a sequence runs past them.

#### A language run says why it stopped

- `NFKMLXLanguageBackend`, the Qwen3.5 and Qwen4, Granite, Nemotron, Mamba, Gemma 3, 3n, and 4 (text and
  multimodal), and DeepSeek backends answer `NFKOutputFinishReason`: tool calls where the reply calls tools, length
  where it reached its limit (`NFKParameterMaxTokens` or the room its context left), and stop otherwise. Their
  catalog entries declare the output.

#### A language release samples as its generation config says, with top-k

- `NFKMLXGenerationOptions.topK` keeps the most probable tokens, with their ties, before the nucleus filter, as
  transformers' top-k does. Every MLX backend that samples through the shared sampler reads it, and
  `NFKMLXLanguageBackend` takes it from `NFKParameterTopK`.
- A release whose `generation_config.json` sets `do_sample` supplies the temperature, top-p, and top-k that
  neither the request nor the options a backend is built with set, a value the file leaves out taking
  transformers' default (1, 1, 50). A release without `do_sample` decodes greedily as before.
  `NFKMLXGenerationOptions` states the whole order: request parameter, then build option (set counts even at
  the default), then the release, then the library default; `usesReleaseSampling = false` skips the release.
- The catalog's language releases declare the same defaults, with a Top K option: Qwen3 at 0.6, 0.95, and 20;
  gpt-oss at 1, 1, and 50; Mistral Small 3 at 0.15, 1, and 50. Mixtral and Qwen1.5-MoE stay greedy.
- The Qwen3.5 and Qwen4, Granite, Nemotron, Mamba, Gemma 3, 3n, and 4 (text and multimodal), and DeepSeek backends
  read their release's sampling too, and take `NFKParameterTopP` and `NFKParameterTopK`. Their catalog entries
  declare it: Gemma 3, 3n, and 4 at 1, 0.95, and 64; Qwen4 at 1, 0.95, and 20; DeepSeek V4 Flash and V4 Pro at 1, 1,
  and 50. Granite, Nemotron, Codestral Mamba, DeepSeek V4.1 Flash, and the Qwen3.5 entry stay greedy; the Qwen3.5
  entry's 27B release samples at run time, as its configuration says.

#### A language release ends where its generation config says and answers text without special tokens

- A catalog language release downloads its `generation_config.json`. The backend ends every request on the
  ids its `eos_token_id` lists, with the tokenizer's `eos_token`, as the reference's `generate` does. Qwen3
  ends on `<|endoftext|>` as well as `<|im_end|>`. Before, only a tool request read the file.
- A reply decodes without the token ids the release marks special, as the reference decodes with
  `skip_special_tokens`, so `NFKOutputText`, `NFKOutputReasoning`, and `NFKOutputStructured` read the same text.
  The tokens a run's reasoning or tool-call reader finds stay: harmony's channel markers for gpt-oss, and
  Mistral's `[TOOL_CALLS]`. Added tokens that are not special, such as `</think>` and `<tool_call>`, stay, and so
  does a special token's literal that ordinary tokens spell.
- gpt-oss run without a reasoning format (a raw prompt, or the format `none`) answers its channels' text without
  the `<|channel|>` and `<|message|>` markers, as the reference's decode gives it: `analysis…assistantfinal…`.

#### Zero-DCE++ fine-tunes as its training script trains it

- `NFKMLXZeroDCEPlus.fineTune` trains Zero-DCE++ as Li-Chongyi/Zero-DCE_extension's `lowlight_train.py` does:
  Zero-DCE's four zero-reference losses with the smoothness term at 1600 over the shared curve map, torch's Adam
  at 1e-4 with its L2 decay, a clip at 0.1, and the estimator at scale factor 1.
- `NFKMLXZeroDCEPlusObjective` is the loss. `NFKMLXZeroDCEPlusNet` is public, with
  `enhancedWithCurve(_:scaleFactor:)`, and `NFKMLXZeroDCEPlus.network(weightsURL:scaleFactor:)` builds it. A
  checkpoint `NFKMLXWeights` saved reloads through `backend(weightsURL:)`.

#### The catalog's Whisper models answer text and timed segments

- Each catalog Whisper release downloads its tokenizer (`vocab.json` and `merges.txt`) from its Hugging Face
  repository at a pinned commit, beside OpenAI's `.pt` checkpoint, which stays the weights. A catalog build
  decodes the transcript to text with the reference's non-speech suppression. Before, it wrote the token
  ids.
- A catalog build answers `NFKOutputSegments` (`NFKAudioSegment`, each span's text as its label) by default,
  as the reference's `transcribe` does. The request option `NFKMLXGenerationParameterKey.timestamps` turns
  the timed decode off, and `NFKMLXWhisperBackend.emitsTimestamps` is its default.
- A catalog build decodes up to 224 tokens per window, the reference's `sample_len`, up from 64.
- A catalog build transcribes the whole recording, not only its first 30 seconds, as the reference's
  `transcribe` does at temperature 0: window after window from the last closed timestamp, each conditioned
  on the text before it, a silent window skipped, and the segments in seconds from the start of the file.
  `NFKMLXWhisperBackend.transcribesWholeRecording` turns it on for a backend built another way, and
  `NFKMLXWhisperNet.transcribeRecording` and `decodeWindow` are the Swift steps.
- The long-form decode keeps each decoder block's keys and values from step to step, as the reference's
  decoder does, so each step runs the new token alone.
- A submitted Whisper job reports the share of the recording read after each window, with the transcript
  and segments so far as its partial result, and a cancelled job ends at the next window.
- The long-form decode masks the reference's suppressed tokens alone, so the language tokens stay open
  to it as they do to the reference.
- A catalog build detects the spoken language from the first 30 seconds unless `NFKParameterSourceLanguage`
  names one (Whisper's codes, which the catalog lists as the option's choices), and answers it under
  `NFKOutputLanguage`. `NFKMLXGenerationParameterKey.speechTask` chooses "transcribe" or "translate", for
  English text. The language tokens come from the release's `added_tokens.json`, which the catalog now
  downloads beside the tokenizer.

#### Word times from the CTC speech recognizers

- The wav2vec 2.0 and HuBERT releases with a CTC head answer `NFKOutputWords` beside their transcript:
  each word as an `NFKAudioSegment` from its first frame to the end of its last, at 20 ms a frame, as
  transformers' `Wav2Vec2CTCTokenizer` reports word offsets. `NFKMLXWav2Vec2Tokenizer.words(forFrameTokens:)`
  gives the frames. The catalog entries declare the output.

#### The reference arithmetic runs transformers' chunked scans

- In `NFKMLXArithmeticReference`, a Mamba-2 layer's prefill (Codestral, Nemotron-H, Granite-4.0-H) takes
  transformers' `mamba2_chunk_scan` in chunks of the release's `chunk_size`, and a gated delta layer's
  (Qwen3.5, Qwen4-Exp) takes transformers 5.17's `torch_chunk_gated_delta_rule`. Each equals torch's float32
  result bit for bit on the shapes measured. The fast arithmetic keeps the sequential recurrences.
- torch's CPU float32 matrix products and triangular solves call Accelerate's `sgemm` and `strsm`. The gated
  delta rule's products run on MLX's CPU stream, which calls the same `sgemm`, and its solves call
  `cblas_strsm`. torch's `cumsum` accumulates in float64, which MLX's CPU stream reproduces.
- Granite-4.0-H-1B's bf16 logits are held to the reference's own spread. Under 20 seeded jitters that raise
  16 token-embedding values one unit in the last place, a rank test holds the port's distances from float32
  no farther than the reference's under the same jitters (z ≤ 2).

#### Expert-cache bytes in a backend's status

- The language, Gemma 4, and DeepSeek V4 backends report `expert_cache_bytes` and
  `expert_cache_byte_budget` in `backendStatus` where their model pages its routed experts, so a server's
  status attributes the expert cache to its model. `NFKMLXDeepSeekBackend.expertStore` reaches DeepSeek's
  store from Objective-C.

#### The reference arithmetic computes torch's softplus, half-precision softmax, and window pooling

- `NFKMLXArithmeticReference` takes four more Metal kernels, each equal to PyTorch's output on every case
  measured:
  - softplus with Sleef's `log1pf`, over every float16 and bfloat16 input with a normal result and over
    float32 values. A half-precision softplus takes it in either mode, in 1.4 ms against
    2.9 ms for MLX's over 2 × 4,096 × 5,120 bfloat16 values.
  - the softmax PyTorch takes over half-precision scores without widening them: Whisper, Voxtral, the T5
    encoders, SigLIP 2's pooling head, Granite Speech, Phi-4-MM's speech encoder, Sa2VA's InternViT, and
    gpt-oss's sink attention and router. PyTorch takes the exponentials past the last whole 4-value vector
    from the C library, which Sleef's stand in for: 0 to 3 outputs in a million round apart.
  - DeepSeek V4's compressor pooling, the softmax and sum along each window, in either mode, in
    1.0 ms against 2.0 ms for the MLX operations over 1,024 windows of 8.
  - Wan Animate's generation attention over its packed key buffer, each row summed by buffer position.
- Image-to-image and inpainting draw their latents from the autoencoder's distribution, as diffusers'
  `retrieve_latents` samples them: Z-Image, Stable Diffusion and SDXL image-to-image, Stable Diffusion
  inpainting (the source and the masked image), and the FLUX and SD3 ControlNets' control latents. Each
  draw is repeatable from the request's seed.

#### A bfloat16 choice for float32 releases held to a bfloat16 reference

- SigLIP 2's registered factories and catalog entries take `NFKModelLoadOptionPrecision` `bfloat16`,
  which converts the float32 release to bfloat16 as it loads, half the memory. "As published" stays the
  default. `NFKMLXBFloat16ParityTests` holds the cast to transformers' bfloat16 run of the same weights.
- Through the registry, the SigLIP 2 and Wan factories refuse any precision other than `checkpoint` and
  `bfloat16` with `NFKMLXError.unsupportedConfiguration`, where they ignored one before, and Wan 2.2 TI2V
  5B refuses `bfloat16`, which has no parity check for it.
- Wan 2.1 T2V 1.3B and 14B take `bfloat16` for their float32 transformer. The stage that holds the
  transformer and its float32 VAE takes 5.7 GiB and 53.7 GiB as published, and about half that with the
  transformer at bfloat16.
  The option governs the transformer stage alone, and the memory estimate keeps the VAE at float32 within
  it. The transformer loads as diffusers loads it at bfloat16, with the time embedder, the modulation
  tables, and `norm2` kept float32. The released 1.3B transformer, cut to two blocks, is held to diffusers'
  bfloat16 run: the worst seam at 0.18 of its floor, the velocity at 2.550e-05 against the reference's
  2.433e-05.
- Stable Diffusion 1.5 and SDXL-Turbo take `float16`, which converts their float32 releases to float16 as
  they load. SD 1.5 holds about 2.0 GiB in place of 4.0 GiB, and SDXL-Turbo about 6.6 GiB in place of 12.9
  GiB. "As published" stays the default. The float16 parity tests on the released weights hold every
  network the conversion reaches: SD 1.5's UNet, autoencoder, and text tower, which is SDXL-Turbo's CLIP-L
  tower rounded to float16 tensor for tensor, and SDXL-Turbo's UNet and two text towers. SDXL-Turbo's
  autoencoder decodes at float32, as diffusers' SDXL pipelines decode a release that sets `force_upcast`.
  The other Stable Diffusion releases and adapters refuse `float16`, and every Stable Diffusion factory
  refuses `bfloat16`.
- The SDXL releases and the adapters merged into them count their autoencoder at float32 in the memory
  estimate as published, the precision `force_upcast` decodes it at.
- A precision that a stage's memory facts do not list reads a listed precision of the same element size
  before it converts from the checkpoint's bytes, so a `float16` estimate reads the `bfloat16` figure.

#### The quantization ladder and the published-precision default

- The weight, cache, and draft quantization options offer 8, 6, 5, 4, 3, and 2 bits beside none, and the
  request-time `NFKMLXGenerationParameterKey.cacheQuantizationBits` takes the same widths. The memory
  estimate scales with the width.
- A decoder held to its bfloat16 reference loads as published by default: Qwen3, Mistral, the Qwen3,
  Qwen1.5, and Mixtral mixtures, Gemma 3's text decoder, and Gemma 3n. Each gains the `precise` preset,
  which loads it at float32. A registered decoder of these families built without a precision option
  loads as published. Gemma 3n's catalog variants state their bfloat16 storage, so a float32 load is
  estimated at twice the stored bytes.

#### Every measured build reports its residency

- An MLX catalog build reports `NFKModelInfoResidency` beside its measured resident and peak bytes: what
  the factory or the backend reports, else `resident`. MiniMax Music 3 reports `resident` where resident
  was asked for and `staged` otherwise, since each run reads its stages.

#### The language loader judges repositories it was not measured on

- `NFKMLXModelDescriptors` answers the resolver for the dense and mixture decoders `NFKMLXLanguage` loads.
  The Qwen3, Qwen3-MoE, Qwen1.5-MoE, Mixtral, gpt-oss, and Mistral releases list their `model_type`, and
  Mistral Small 3 lists `llama` as well. A repository of one of those types is measured as
  `Tools/catalog/measure.py` measures a shipped release, and its descriptor takes the family's load
  options, memory model, and memory facts.
- The judgment reads what the loader reads, through the loader's own predicates: mlx_lm's quantized
  releases and single-file InferKit saves (measured at their stored bytes, with no precision or weight
  quantization option, and with the parameters of their float original), gpt-oss's MXFP4 experts, and
  every tokenizer the release reader reproduces. `mlx-community/Qwen3-0.6B-4bit` and
  `mlx-community/Llama-3.2-1B-Instruct-4bit` resolve.
- It refuses what the loader would read wrongly with no error, or would refuse at load: a configuration
  the loader rejects or that states what the loader does not read (an MLP bias, an activation other than
  SiLU, no rotary base, a sliding window narrower than the context), another quantization method, MXFP4
  outside gpt-oss's experts, packed or 8-bit float weights no configuration describes, an InferKit save
  split across files, mlx_lm's gpt-oss layout, a tokenizer the reader does not reproduce, a safetensors
  header whose shape or offsets are outside what a release holds, and weights outside
  `model.safetensors` or a `model.safetensors.index.json`.
- The speech encoders judge repositories: Wav2Vec2 and HuBERT (`wav2vec2`, `hubert`) and W2V-BERT 2.0
  (`wav2vec2-bert`). A CTC repository resolves on a transcribing release of its family, another on an
  encoder release, and a fine-tuned head's vocabulary joins the source. A head the loader does not build,
  a configuration its reader refuses, a CTC vocabulary it cannot decode, weights outside one
  `model.safetensors`, and a quantization are refused.
- A repository of a `model_type` its template's loader also reads names its own family: a Llama
  repository resolved on Mistral Small 3's loader is family `llama`, with Mistral Small 3's load options.
- So do TimesFM 2.5, Gemma 3, 3n, and 4, Qwen3-VL, SmolVLM2, TrOCR, OPUS-MT, M2M-100 and SMaLL-100,
  NLLB-200, Granite 4.0-H, and Nemotron-H, each by its own readers. Each refuses what its loader would
  read wrongly: TimesFM 1.0 and 2.0 under the shared `timesfm` type, a tokenizer outside Gemma's form, a
  Gemma head untied from the embedding, the Qwen3-VL token ids and M-RoPE sections the integration fixes, a vision-encoder-decoder other
  than TrOCR's, a translator's unshared embeddings or decoder head count, Granite 4.0's rotary
  attention-only releases, and Nemotron-H's routed-expert layers. M2M-100 and NLLB-200 share `m2m_100`
  and tell their repositories apart by tokenizer. A resolved variant downloads the weight files its
  judgment measured.

#### Stable Audio Open 1.0

- `NFKMLXStableAudioGenerator` generates sound effects, field recordings, and short music samples from a
  description, as stereo 44.1 kHz audio of up to 47.55 seconds, from the `stabilityai/stable-audio-open-1.0`
  release directory (`backend(directoryURL:)`, the download factories, and `register()` under
  `stable-audio-open-1.0`). t5-base and two seconds conditioners condition a 1.05B-parameter diffusion
  transformer (`NFKMLXStableAudioDiTNet`) over the latents of the Oobleck waveform autoencoder
  (`NFKMLXOobleckAutoencoderNet`), sampled by the cosine-schedule DPM-Solver++ SDE
  (`NFKMLXCosineDPMSolverScheduler`) with classifier-free guidance against zeroed conditioning or a
  negative prompt. An initial clip under `NFKInputAudio`, mono or stereo, starts the generation from its
  latents, and `NFKMLXStableAudioParameterKey.startSeconds` sets where the clip starts within the model's
  47.55-second window. A span that ends past the window, a step count outside `1...1000`, and an initial
  clip with another channel count are refused.
- Every network, the sampler, and the pipeline end to end are at reference parity against diffusers'
  `StableAudioPipeline` on the released weights: the transformer 0.9999999999899 or better at three noise
  levels, and teacher-forced from the reference's own noise, the waveform 0.9999999958 or better.
- The transformer and its seconds conditioners fine-tune on a consumer's own clips as stable-audio-tools
  trains them: LoRA on every linear layer (rank 8), the v-objective over each clip's unpadded frames with
  its conditioning dropout (`NFKMLXStableAudioObjective`), and the release's AdamW under `InverseLR`
  (`NFKMLXLearningRateSchedule.inverse`). `NFKMLXStableAudioGenerator.trainingExample` prepares a clip
  through the release's own autoencoder and t5-base, and `NFKMLXStableAudio.save(_:toDirectoryURL:)` writes
  the `transformer/` and `projection_model/` a copy of the release loads in place of its own.
- `NFKMLXT5Configuration.gatedFeedForward` and `.base` read the original T5's ReLU feed-forward, which a
  `config.json` without `feed_forward_proj` names, as transformers reads it.
- The weights are under the Stability AI Community License: free below USD 1 million in annual revenue.

#### Release tokenizers are read strictly

- `NFKMLXLanguage.readTokenizer(inDirectory:)` builds a release's tokenizer only when this package
  reproduces its scheme, and throws naming the part it does not. The pre-tokenization is the one the
  release's `Split` regex equals byte for byte.
- Mistral-Small 3, Pixtral, FLUX.2's Mistral text encoder, and Granite 4.0 encode under Llama 3's
  pattern, and Nemotron-H under its own. Each read as another pattern before and split multi-digit
  numbers differently from its release. Granite Speech encodes under GPT-2's pattern, as its
  `tokenizer.json` states.
- Mixtral encodes through Mistral's Metaspace tokenizer. Its text path read the vocabulary as
  byte-level BPE before and dropped most of the text.
- The Metaspace tokenizer leaves the `▁` off a run that follows an added token, as `tokenizers` does,
  so a Mixtral or Codestral-Mamba prompt that writes `<s>[INST]` encodes `[` bare.
- SmolLM2 and SmolVLM2 encode under their own pre-tokenization, which isolates each digit before the
  GPT-2 pattern. A GGUF's `tokenizer.ggml.pre` is read by name, and a name the core does not reproduce
  builds no tokenizer.

#### Message requests take the release's chat template

- The language backend renders a message list through the release's own chat template, with the begin
  and end markers its tokenizer names, unless the request or the options choose a template. A GGUF
  supplies its `tokenizer.chat_template`. Before, a hosted Qwen3, Llama, Mistral, Mixtral, gpt-oss, or
  GGUF release answered a chat on the messages joined as plain text, and SmolLM2's GGUF ended its reply
  at once.

#### mlx_lm quantized releases load

- The language loader reads a release mlx_lm published quantized (`mlx-community/*-4bit` and the
  like), single-file or sharded, dense or a mixture, and pages its packed experts where the plan pages.
  Each layer's bits, group size, and mode come from its tensors, so per-layer overrides load as stored.
- `NFKMLXQuantization.releaseQuantization(configJSON:)` names what a `config.json` states, and refuses
  GPTQ, AWQ, bitsandbytes, FP8, and compressed-tensors releases by name. mlx_lm's gpt-oss layout, which
  stores the expert gate and up projections apart, is refused.
- An mlx_lm release runs with mlx_lm's half-precision placement (`NFKMLXHalfPrecisionPlacement.mlx`,
  set from its `quantization` block): MLX's fused rotary and attention, and mlx_lm's compiled
  `swiglu`. Qwen3-0.6B and Llama 3.2 1B in mlx-community's 4-bit releases are held to mlx_lm's logits
  and to every seam of its forward bit for bit under mlx_lm's own compiled kernels, and under this
  package's kernels to mlx_lm's token at every position and its greedy tokens. A scaled rotary's period
  table is held within 14 float32 steps of mlx_lm's, since mlx_lm computes it with a GPU pow mlx-swift
  does not reproduce; Llama 3.2 on mlx_lm's own table is bit-exact. A transformers release keeps the
  torch placement.

#### The SD-family autoencoder decodes step by step when the GPU cannot hold the decode whole

- Before each decode, `NFKMLXSDAutoencoder` estimates the one-graph peak beyond its weights: 1.4 GB plus
  50.4 bytes per element of the widest map at the output size, for each image. The SD, FLUX.1, FLUX.2,
  and FLUX.2 small decoders peaked at 46 to 70 bytes per element, measured at 512 × 512 to 1024 × 1024 in
  float16, bfloat16, and float32. When the estimate exceeds the smaller of Metal's recommended working set
  and MLX's memory limit, less the active memory, the decode evaluates each intermediate of 256 MiB or
  more before the next step reads it. Both paths give the same bits. FLUX.1's decoder at 1024 × 1024 in
  bfloat16, under `NFKMLXGPU.applyStandingLimits()`:
  - one graph → 3.32 s, 13.5 GB.
  - step by step → 3.93 s, 8.4 GB.
- The group norm forms its statistics as before and normalizes in its input's own layout, so no
  transposed copy of the input outlives the statistics. Every output bit is unchanged. Under MLX's
  default limits that FLUX.1 decode peaked at 14.06 GB before both changes and peaks at 8.42 GB staged.

#### A release stays cached while it loads

- A release download holds its snapshot (`NFKHFHubSnapshotHold`) while it fetches every file, so a
  cache trim another download runs between two of its files cannot evict the files fetched first.
  The Open-Jev, Open-Jev DeBERTa, Laya, VoiceRestore, and Stable Diffusion downloads hold each
  repository they fetch from the same way.

#### Catalog models build with load options

- `NFKModelCatalog`'s `backendForModelIdentifier:options:error:` builds every MLX model:
  `+[NFKMLXModelDescriptors backendForBuildRequest:error:]` builds a descriptor of the package, and
  `+[NFKMLXModelDescriptors registerBackendBuilder]` registers the same builder for the MLX engine, so a
  descriptor a manifest adds builds too. A backend built from a location unloads and builds again with
  the same options, and `loadOptionValues` reports them as requested. `modelInfo` reports the residency
  the load resolved to under `NFKModelInfoResidency`.
- `+[NFKMLXModelRegistry backendNamed:weightsURL:options:error:]` builds a registered model with load
  options keyed by `NFKModelLoadOption*`, and `consumedOptionKeysForModelNamed:` names the keys its factory
  reads. In Swift, `NFKMLXModelRegistry.register(name:consumes:factory:)` registers a factory that takes
  `NFKMLXLoadOptions`: the residency, precision, runtime weight quantization, context length, cache
  settings, and draft model as the MLX types the factories take.
- The registered families read their options: the dense and mixture decoders (Qwen3, Qwen3-MoE,
  Qwen2-MoE, Mixtral, gpt-oss, Mistral) the residency, the precision, a runtime weight quantization to 8
  or 4 bits in groups of 64, a draft model and its bits, and the context length and cache settings as
  generation defaults; Gemma 3 and TranslateGemma the residency, precision, and draft; Gemma 4, Qwen4-Exp,
  Granite 4.0-H, and MADLAD-400 the residency and precision; Qwen3-VL the residency, precision, and
  weight quantization; Gemma 3n, Qwen3.5, Whisper, and Stable Diffusion the precision; DeepSeek V4 the
  residency and the `NFKMLXDeepSeekLoadOptions` properties; and the staged generators (FLUX.1 and its
  ControlNet, FLUX.2, SD3 and its ControlNet, SANA, Z-Image, Qwen-Image, Wan, LTX-Video, MiniMax
  Music 3) the residency.
- The language backend reads `NFKModelLoadOptionContextLength`, `NFKModelLoadOptionCacheBits`, and
  `NFKModelLoadOptionCacheGroupSize` as request parameters, which the `NFKMLXGenerationParameterKey`
  keys override.
- The module, matting, speech, generation, and language backends and `NFKMLXReloadableBackend` implement
  `loadOptionValues`. Their `modelInfo`, and that of `NFKMLXGemmaBackend` and `NFKMLXGemma3Backend`,
  carries `NFKModelInfoResidency` where the backend knows it: paged experts, streamed layers, or the
  stages a generator holds.
- `NFKMLXResidencyBudget` calls through to the core's `NFKModelResidencyPlan` and `NFKModelMemoryBudget`,
  with the same plans and refusal sentences, and takes the core's reserve for each budget.

#### The language backends count tokens

- `NFKMLXLanguageBackend` (a release directory or a GGUF file), `NFKMLXDecoderBackend` (the hybrid
  decoder and Qwen4-Exp), `NFKMLXGemmaBackend`, `NFKMLXGemma3Backend`, `NFKMLXGemma3nBackend`,
  `NFKMLXGraniteBackend`, `NFKMLXNemotronBackend`, `NFKMLXMambaBackend`, `NFKMLXDeepSeekBackend`, and
  `NFKMLXPhi4MMBackend` implement `tokenCountForRequest:error:`: the input tokens a run of the request
  uses, chat template, tools, and an image's or a clip's tokens included, counted without running the
  decoder. An `NFKInferenceServer` hosting one answers Anthropic's
  `count_tokens` and OpenAI's `input_tokens`.

#### Releases an app installs side by side

- The dynamic `InferKitMLX.framework` carries its Metal library as `Resources/mlx.metallib`, which MLX
  finds before any `mlx-swift_Cmlx.bundle` the host app ships, so the framework always runs the shaders
  it was built with. It was `Resources/default.metallib`, which MLX reaches only after the host's
  bundles.
- The framework carries the core's module in `Headers/InferKit`, and a consumer passes
  `-I InferKitMLX.framework/Headers`. The separate `CoreHeaders/` folder beside the xcframework is
  gone, along with its `-fmodule-map-file` flag.
- `import InferKitMLXObjC` gives a Swift client the Objective-C interface of InferKitMLX, with the core
  re-exported and no Swift interface of InferKitMLX or MLX loaded. Calls go through Objective-C
  dispatch, which the API version covers. It works with `--no-swift-interfaces`.
- `build-mlx.sh` writes `release/`: each macOS slice's framework zipped, the xcframework zips, and
  `release.json` with the release and API versions, minimum systems, the InferKit commit, the
  mlx-swift pin and mlx core version, each zip's size and SHA-256, and an empty `signature` for the
  signing step (`Tools/xcframework/release.sh`; `--no-release` skips it). The framework's
  `Info.plist` records the release version and `NFKAPIVersion`.
- A release build refuses an inconsistent version before it compiles: `NFKInferKit.releaseVersion` and
  the podspec's `s.version` must agree, a `v*` tag on `HEAD` must name that version, and the version
  must be newer than every other `vX.Y.Z` tag. The scripts never move the version.
  `commitHasLocalChanges` also counts an untracked file `.gitignore` does not exclude, since SwiftPM
  compiles the files it globs.
- `Docs/installation.md` describes the release folders an app installs (`<root>/<version>/`), how it
  picks the newest release it supports, and a sample loader.
- Every public class has an Objective-C name equal to its Swift name, so `NSClassFromString` finds it:
  `NFKMLXFlorence2Backend`, `NFKMLXHTDemucsBackend`, `NFKMLXKokoro`, `NFKMLXPhotoFaceBackend`,
  `NFKMLXSa2VABackend`, `NFKMLXTableTransformerBackend`, `NFKMLXTekkenTokenizer`, `NFKMLXTrOCRBackend`,
  `NFKMLXVJEPA2Backend`, `NFKMLXVideoBackend`, and `NFKMLXWav2Vec2Tokenizer` had Swift's mangled
  runtime names. `Tools/abi/check-abi.sh` fails on a mangled name.

#### Downloads report progress and cancel

- Every download factory reports to the core's current `NFKDownload` and stops when it is cancelled,
  with no new selector: make a download current around an asynchronous factory and it observes the
  whole release, its sizes known before the bytes arrive.
- A release a factory fetched is recorded complete, so the core hub's status and removal cover it.
  `+[NFKMLXHub hubWithCacheDirectoryURL:]` returns the hub the factories use.
- A cached release loads with no network. A weights candidate whole in the cache is used without asking
  the server about earlier candidates, and the optional files the server refused are recorded with the
  release and not asked for again. `-[NFKHFHub forgetRecordedAbsentPathsOfRepo:revision:error:]` makes
  the next build ask for them again.
- `+[NFKMLXHub backendForModel:variant:cacheDirectoryURL:progressHandler:completionHandler:]` downloads
  a catalog model's variant and builds its registered backend, returning the download.

#### Models unload and load again

- Every model `NFKMLXModelRegistry`, `NFKMLXHub`, or an asynchronous download factory builds from a
  weights file or a release directory can unload and load again. The module, matting, speech,
  generation, and language backends keep their class and unload in place; any other model comes back
  as an `NFKMLXReloadableBackend`, whose `wrappedBackend` reaches the model's class while it is loaded.
  A backend from a direct synchronous factory call reloads when wrapped in one.
- `residentByteCount` is the rise in MLX's active memory over a load, and `peakByteCount` the peak
  above where the load started. Both appear in `modelInfo`.
- An unload frees the model's arrays and returns MLX's buffer cache when no other run or load is in
  flight.
- `NFKMLXGPU` reports its allocation to an `NFKInferenceServer`, which measures an MLX model built
  without its own figures.
- A load after an unload reads local files only and makes no network request. When the files the model
  was built from are gone, the run fails with `NFKMLXReloadErrorModelFilesRemoved` in
  `NFKMLXReloadErrorDomain`, its `NSFilePathErrorKey` naming the first missing file. Downloading the
  files again through an `NFKDownload` lets the same backend load on its next run.
- An unload during a load frees the model when the run that asked for the load ends.
- `NFKMLXReloadableBackend` implements `tokenCountForRequest:error:` as a run in flight. Any other
  message it forwards to the held backend counts as a run until the message returns, so an unload
  during the message frees the model when it returns.
- The files a reload requires are the model's own: the source, the files the first build opened, and a
  catalog variant's listed files. Another variant's file in a shared snapshot, or a partial transfer,
  that goes away leaves the reload working. A reload build error that reports a missing file under the
  source becomes `NFKMLXReloadErrorModelFilesRemoved` naming that file.
- A forwarded message that raises an Objective-C exception ends its run before the exception reaches
  the sender, and no frame of the wrapper keeps the held backend, so an unload still frees the model
  and the cache release still runs.
- A download factory keeps the release's snapshot held until its build returns, so a trim another
  download runs cannot delete the files between the fetch and the read. A load after an unload holds
  the same way.

#### Every model describes itself in the catalog

- `NFKMLXModelDescriptors` adds the MLX models to `NFKModelCatalog.sharedCatalog` when the package is
  linked, the six reference stand-ins marked as such.
- Every released size of a family registers under its own name, and every registry name has a
  descriptor.
- The catalog writes each model's settings as `"options"`, the core's renamed field, and the snapshot
  `Docs/model-catalog.json` follows.
- Each variant carries measured figures: its files' sizes and Git LFS digests, its download bytes, its
  parameter count, its resident bytes at the precision its loader holds the weights in, and the least
  working set the residency planner runs it in. `Tools/catalog/measure.py` measures the sources without
  downloading their weights and regenerates the table the descriptors read.
- `Docs/model-catalog.json` is the manifest of the core's Apple engines and the MLX models. The package's
  `inferkit-catalog` tool writes it (`swift run inferkit-catalog export`) and lists the sources the
  measurement reads (`swift run inferkit-catalog sources`). No product names the tool.
- VoiceRestore names its vocoder's repository, Open-Jev its base model's at the commit the adapter was
  trained over, and the two ControlNets the base releases they steer. OPUS-MT's en-de and zh-en pairs
  state CC BY 4.0, the others Apache 2.0. Laya and Open-Jev answer the `decision` task.
- Four Sa2VA releases carry the license of a component whose own repository states a narrower one,
  with the repository's Apache-2.0 in the note: `sa2va-4b` and `sa2va-qwen2.5-vl-3b` the Qwen Research
  License, `sa2va-qwen3-vl-4b-sam3` the SAM License, and `sa2va-llava-1.5-7b` the Llama 2 Community
  License. Every RF-DETR release in the catalog is Apache-2.0, as Roboflow states.
- SAM 3.1 lists the `sam3.1_multiplex.pt` its repository serves, marked as needing a converter, with a
  note on why. Stable Diffusion 2.1 base keeps its entry and registry name for a local copy, and its source
  notes that the publisher no longer serves the repository publicly (`"publiclyServed": false`).
- `granite-4.0-h-tiny` registers Granite 4.0-H Tiny, whose routed experts page where the release does not
  fit, and `+[NFKMLXGraniteHybrid graniteBackendWithDirectoryURL:residency:error:]` loads a release as a
  residency says.
- Each Whisper size reports its registry name as its identifier (`whisper-base`), and each wav2vec 2.0 or
  HuBERT release reports its repository's name.
- The MADLAD-400 download fetches a sharded release's index and shards, so the 7B downloads.
- A Stable Diffusion backend with an IP-Adapter attached lists `NFKMLXInputImageEmbedding` in its
  `supportedInputKeys`.
- Canary-1B-v2's directory factory and registry name read the `canary-1b-v2.nemo` archive the repository
  serves, so its download needs no conversion. A directory with the unpacked `model_weights.ckpt` still
  loads.
- Every MLX backend declares `supportedOutputKeys`. `NFKMLXGenerationBackend` takes its output keys as a
  required argument, so each model it wraps states what it returns.

#### Each model declares its load options and their memory

- Every measured variant carries `memoryFacts`: each stage's bytes at the checkpoint's types, at float32,
  and at bfloat16, and the figures its loader acts on. These are the quantizable elements where the
  factory quantizes, the routed experts where the model pages, and the repeated layers where it streams.
  A decoder with a context-length option (the Qwen3, Mistral, and mixture decoders and gpt-oss) adds
  its key-value cache per position from its release's geometry. A gated configuration leaves its
  geometry unmeasured.
- Each family declares the load options its factory reads, with a memory model: residency (`automatic`
  the default), precision, the runtime weight quantization (none, 8-bit, or 4-bit, an approximation of
  the published weights), the context length and the key-value cache's bits and group size, and a draft
  model with its quantization. `Docs/model-catalog.md` lists them by family.
- A decoder's draft-model choices are the decoders of its family with its vocabulary and fewer
  parameters, so Qwen3 4B offers Qwen3 0.6B and 1.7B.
- Every memory-affecting choice carries its derived figure, `memoryByVariant` included, and a variant's
  `residentBytes`, `peakBytes`, and `minimumMemoryBytes` are the estimate at the defaults, the key-value
  cache at a 4096-position context included.
- Suggested presets: `fast` on a decoder (4-bit weights, an 8-bit cache), `fast` on a generator (half the
  default steps), and `precise` where float32 is offered and not the default.
- `Tools/catalog/measure.py` reads the repeated layers, routed experts, and quantizable elements from the
  safetensors headers and the cache geometry from each release's `config.json`. The regenerated table
  and `Docs/model-catalog.json` carry them.

#### Hyper-SD adapters and the trajectory consistency sampler

- `NFKTCDScheduler` is diffusers' `TCDScheduler`: the latent consistency schedule, each step's clean
  estimate re-noised to `floor((1 − eta) · next)` and carried to the next step's level with fresh
  noise, the final step returning the estimate; `eta` 1 is the Hyper-SD recipe and 0 is
  deterministic. The sampler takes the request's seed and a caller's own draws as `NFKLCMScheduler`
  does. `NFKMLXSDSampler.tcd` (`NFKMLXSDSamplerTCD`) and `withSampler(.tcd)` run it at 1 step
  without guidance; `NFKMLXSDTextToImageConfiguration.trajectoryConsistencyEta` sets `eta`.
  `NFKMLXTextToImageParameterKey.trajectoryConsistencyEta` (`@objc`) sets it per request, which an
  `NFKMLXDiffusionBackend` reaches through its `schedulerForRequest` seam.
- ByteDance's Hyper-SD adapters over Stable Diffusion 1.5 and SDXL base 1.0 merge through
  `NFKMLXSDLoRA` and join the catalog under `hyper-sd15-4steps-lora`, `hyper-sdxl-4steps-lora`
  (trailing DDIM, 4 steps, no guidance), `hyper-sd15-8steps-cfg-lora`, `hyper-sdxl-8steps-cfg-lora`
  (trailing DDIM, 8 steps, guidance 5; the adapters keep classifier-free guidance at 5 to 8), and
  `hyper-sd15-1step-lora`, `hyper-sdxl-1step-lora` (the unified adapters under the trajectory
  consistency sampler, one to eight steps). The SD adapters are under ByteDance's
  CreativeML Open RAIL++-M License; the FLUX and SD3 halves of the release are not taken.
- Each adapter is measured end to end against diffusers with the adapter fused, from the reference's
  own initial latent (and, under TCD, its per-step draws): image cosine SD 1.5 4-step 0.99999862,
  SDXL 4-step 0.99999953, SD 1.5 8-step CFG 0.99999558, SDXL 8-step CFG 0.99999947, SD 1.5 unified
  0.99999725, SDXL unified 0.99999938.
- The SD 1.5 8-step CFG figure's 3e-6 gap to its picture's floor is the trajectory's own
  sensitivity: two reference runs whose initial latents differ by 1e-6 unit noise end ×3478 apart on
  SD 1.5 and ×60 on SDXL at the same recipe, and each step's prediction from the reference's own
  latent matches at every branch ≥ 0.9999999999972 at all eight steps. `run_reference.py
  sd_text_to_image` records every step's branch and guided predictions and takes
  `IK_SD_LATENT_JITTER`; the parity helper prints the teacher-forced per-step comparison and reads
  `IK_DIAG_<key>` ahead of the stored record key.

#### SD3.5 Large Turbo

- `sd3.5-large-turbo` joins the registry and the catalog:
  `stabilityai/stable-diffusion-3.5-large-turbo`, the four-step distillation of SD3.5 Large, built
  by `NFKMLXSD3Generator` from its release directory as the other SD3 releases are. The release
  shares Large's geometry (`.sd35Large`), autoencoder, and text encoders, and runs without
  classifier-free guidance; the registry and the catalog's option defaults set 4 steps and a
  guidance of 0, where the other releases keep 28 and 7. A caller building from a directory sets
  `steps` and `guidance` itself.
- The released SD3.5-large and SD3.5-large-turbo transformers are at reference parity against
  diffusers at float32 on four-block cuts (the first three blocks and the final `context_pre_only`
  block): velocity 0.99999999999951 and 0.99999999999950, every recorded seam 0.9999999999994 or
  better.
- `NFKMLXFlowMatchScheduler` at `.sd3` over four steps lands on the sigmas 1, 0.8576, 0.6021,
  0.0089, as diffusers' scheduler does over its own ramp under the static shift of 3.0 (assertion,
  under `swift test`).

#### Released Stable Diffusion LoRAs merge into the UNet; LCM-LoRA, SDXL-Lightning, and LCM Dreamshaper

- `NFKMLXSDLoRA` reads a released Stable Diffusion adapter in the kohya layout over diffusers module names
  (`lora_unet_…`, `lora_down` / `lora_up` / `alpha`) or the PEFT layout diffusers writes (`unet.…lora_A` /
  `lora_B`), on linear and convolution targets, and merges it into `NFKMLXSDUNet` at a caller's scale. The
  product forms in float32 and takes the base weight's type, as diffusers' `fuse_lora` does. A key that
  names no layer of the UNet is refused before any weight changes, and a file that also adapts the text
  towers is refused unless the caller asks for its UNet half alone.
- `NFKMLXSDSampler` (`@objc`: DDIM, DDIM trailing, LCM) and
  `NFKMLXSDTextToImageConfiguration.withSampler(_:steps:guidanceScale:)` give an adapter the sampler it
  was distilled for, with the step count and guidance it is trained at; a request's `NFKParameterSteps`
  and `NFKParameterGuidanceScale` still override them.
- `NFKMLXTextToImage.backend(configuration:directoryURL:adapterURL:adapterScale:precision:)` and the
  Objective-C `backendWithModel:directoryURL:adapterURL:adapterScale:sampler:error:` build the adapted
  model;
  `backendWithModel:adapterRepo:adapterWeightsPath:adapterRevision:adapterScale:sampler:cacheDirectoryURL:error:`
  and its completion-handler peer download the release and the adapter first.
- `NFKLCMScheduler` steps the reference's schedule: the training range divided into
  `originalInferenceSteps` (50) distillation steps, an inference schedule taking every `50 / n`-th from the
  top (4 steps visit 999, 759, 499, 259), each step's signal ratio after it the next step's, and the final
  step returning the clean estimate. A `noise` hook substitutes a caller's draws for the seeded stream, and
  `NFKDiffusionScheduler.seeded(_:)` hands a request's `NFKParameterSeed` to a sampler that draws.
- `NFKMLXSDUNetConfiguration.timeConditionProjectionDimensions` adds the reference's `time_cond_proj_dim`:
  a latent consistency model's guidance embedding, projected by `time_embedding.cond_proj` into the time
  embedding's input. `NFKMLXSDUNet.guidanceEmbedding(scale:channels:)` forms it, the UNet forward takes it
  as `guidanceEmbedding:`, and `NFKMLXTextToImage` runs one pass with it and no classifier-free guidance,
  as the reference pipeline does.
- Configurations `.sdxl` (SDXL base 1.0 at its own schedule), `.sdxlLightning` (the base under trailing
  DDIM, four steps, no guidance), and `.latentConsistency15` (LCM Dreamshaper v7: SD 1.5 geometry with the
  256-wide guidance projection under the LCM sampler, guidance 8). `NFKMLXStableDiffusionModel` gains
  `.sdxlBase` (the half-precision files) and `.lcmDreamshaperV7`. A bundled release's download carries the
  UNet and autoencoder `config.json`, which `upcast_attention` and `force_upcast` are read from.
- Measured end to end against diffusers with the adapter fused, from the reference's own initial latent
  and, under LCM, its own per-step draws: LCM-LoRA on SD 1.5 image cosine 0.99999858 (mean abs 0.00089),
  SDXL-Lightning four-step on SDXL base 0.99999917 (mean abs 0.00056), LCM Dreamshaper v7 0.99999278
  (mean abs 0.00098).
- The catalog lists SDXL base 1.0 (`stable-diffusion-xl-base-1.0`) and LCM Dreamshaper v7
  (`lcm-dreamshaper-v7`, MIT), and each adapter merged into its base under a registry name of its own:
  `lcm-lora-sdv1-5` (Stable Diffusion 1.5 with LCM-LoRA, 4 steps at guidance 1) and
  `sdxl-lightning-4step-lora` (SDXL base 1.0 with the four-step SDXL-Lightning adapter, 4 steps without
  guidance). An adapter's source is its base release's files and the adapter file from its own
  repository. Its factory reads the adapter from the release directory where the directory holds it,
  else from the default Hugging Face cache, downloading it when absent. Each takes the precision load
  option, and `Tools/catalog/measure.py` sizes all four.

#### Half-precision forwards compute MLX's arithmetic, or PyTorch's

- `NFKMLXHalfPrecision.arithmetic` (`@objc`, `NFKMLXArithmetic`) selects the arithmetic of a forward's
  flash-attention exponentials, its softmax and router sums, a half-precision forward's layer norms, and the
  float32 exponentials a reference forms with `torch.exp`.
- `NFKMLXArithmeticFast`, the default, computes MLX's `exp`, `softmax`, `sum`, and `MLXFast.layerNorm`.
- `NFKMLXArithmeticReference` computes PyTorch's CPU arithmetic: Sleef's `expf`, the softmax, and the layer
  norm in Metal kernels that sum in PyTorch's order, and a router's kept-weight sum in PyTorch's order. Each
  output equals PyTorch's. A whole half-precision forward in this mode takes 0.97 to 1.30 times the time of
  the fast mode in a diffusion denoiser (SDXL's UNet, at 1.30, under `NFKMLXGPU.applyStandingLimits()`), and
  up to 2.27 times in an encoder.
- The reference arithmetic computes a layer norm over a float32 input inside a half-precision forward (Wan's
  `FP32LayerNorm`, Wan Animate's, and SAM 3's under autocast) as PyTorch does: read in 4-wide vectors and
  normalized as `(x − mean) · rstd`. The kernel takes 4.4 to 4.9 times `MLXFast`'s time.
- It also computes PyTorch's exponential for the diffusion models' timestep frequencies (SD 1.5, 2.1, and
  SDXL, SD3, FLUX, FLUX.2, SANA, Wan, Wan Animate, LTX-Video, LTX-2, Z-Image, Qwen-Image), the state-space
  decay rates of the Mamba-2 and gated-delta layers, and Wan Animate's attention, and PyTorch's softmax for
  DeepSeek V4's sink attention and hyper-connections and Gemma 3n's and Gemma 4's audio attention.
- GELU and SiLU at a half precision take PyTorch's kernels on the GPU in either mode, and MLX operations on
  the CPU stream. Each kernel matches every float16 and bfloat16 input the GPU keeps normal and runs faster
  than the MLX operations it replaces: GELU in 1.1 ms against 30.4 ms over 2 × 4,096 × 5,120 values, SiLU in
  0.9 ms against 2.3 ms over 2 × 128 × 128 × 640.
- Qwen-Image's timestep exponent forms as diffusers forms it, `(−log P · i) / half`.
- A half-precision flash attention attends its queries in blocks whose float32 scores fit in 1 GiB, so a long
  sequence (Wan's video tokens, FLUX at high resolution) never holds the whole score matrix.
- Gemma 4's experts sum as transformers' default `grouped_mm` does, in float32 in top-k order and rounded
  once, and every mixture layer is held to a quarter of the floor.
- The half-precision parity tests run in `NFKMLXArithmeticReference`.

#### The FLUX autoencoder and the SD3 transformer compute in bfloat16 as diffusers does

- The autoencoder FLUX and SD3.5 share, and the Stable Diffusion UNet's blocks, round as torch does at a
  half-precision load: the group norm computes in float32 and rounds once, each convolution rounds once
  with its bias, SiLU rounds once, and the autoencoder's mid attention walks torch's 512-key blocks. A
  float32 load is unchanged.
- torch's half-precision `linear` with a bias rounds once on a contiguous input and twice, the product
  and then the bias, on a strided one. diffusers feeds the autoencoder's query, key, and value
  projections a transposed view, and SD3's joint attention projects slices of its joint sequence, which
  are strided past a batch of one. Those projections round twice, as the reference's do.
- SD3's timestep sinusoids take the pooled projection's type before the conditioning MLP, as diffusers
  casts them. A float32 table had promoted the whole conditioning to float32 under a bf16 load. The
  patch embedding's convolution rounds once.
- The FLUX, FLUX ControlNet, SD3, SD3 ControlNet, and SANA pipelines scale a half-precision latent by a
  factor held in float32 and round the result once. The four that shift add the shift at the latent's
  type, as torch adds a Python float.
- Measured at bf16: the FLUX.1 autoencoder holds every resnet, sampler, and attention of both coders
  within 0.036 of its own block floor, and the SD3 transformer's velocity matches the reference's bit for
  bit.

#### Whisper computes at the precision it loads

- Whisper loaded from OpenAI's float16 `.pt` held float16 weights but computed in float32, because the
  log-mel entered as float32. The mel now takes the encoder's type, so a float16 release computes at
  float16 at half the memory.
- The variant factories take a precision, `NFKMLXWeightPrecisionCheckpoint` (the file's type, which the
  existing factories keep) or `NFKMLXWeightPrecisionFloat32`, for local, downloaded, and asynchronously
  downloaded weights.
- Measured at float16 on tiny: every encoder and decoder layer within 0.35 of its own block floor.

#### The exact GELU computes torch's error function at a half precision

- `NFKReferenceRounding.gelu` forms the exact GELU of a half-precision input in float32 in one Metal kernel
  (`torchGELU`), with the error function torch's vectorized CPU kernels compute: the Abramowitz–Stegun 7.1.26
  polynomial with its multiply-adds fused, and Sleef's exponential. It rounds once. MLX's own, faithfully
  rounded error function rounded 277 of all finite float16 inputs apart from torch.
- Every exact GELU at a half precision takes it: the Stable Diffusion UNets' feed-forward, CLIP's OpenCLIP
  towers, SAM 2, Qwen2.5-VL and Qwen3-VL, Phi-4's audio and vision projections, Granite Speech, Sa2VA,
  Wan Animate, Whisper, Voxtral, and DeepSeek's vision aligner. A float32 input is unchanged.
- Over every finite input whose magnitude is at least twice the least normal float32, the kernel leaves no
  bf16 or float16 input apart from torch's GELU, where MLXNN's GELU leaves 133 and 277.
- Sa2VA-Qwen3-VL-4B-SAM3 at bfloat16 answers `Sure, [SEG].`, as the release's own code does at bfloat16. Its
  float32 reference scores ` the`, ` it`, and ` ` within 0.075 of each other at the third step, under one
  bfloat16 spacing (0.125), and MLXNN's GELU had broken that tie toward the float32 answer. The Qwen-VL
  releases' bfloat16 generation and backend answer are held to the float32 reference as the InternVL
  releases' are: token for token, or departing where the reference's own top scores tie within one bfloat16
  spacing (`run_reference.py sa2va_qwen_generate`).

#### Stable Diffusion 1.5's transformer blocks are held to the reference's summation-order spread

- `sd_unet_probe` with `IK_PROBE_ORDER_FLOOR=1` reruns each of the reference's float16 transformer blocks
  with every reduction summed in a fixed set of orders, and records the farthest as the block's order
  floor. The set covers the linears and the attention's two products (including the split-K order MLX's GPU
  matmul uses), the layer and group norms' moments, the softmax's sum, and the convolutions' channel sums,
  paired and each group alone.
- `IK_PROBE_OUTPUT_ORDER_FLOOR=1` reruns the whole UNet once per order, and SD 2.1's end-to-end noise is held
  to the farthest rerun from float32.
- Each transformer block is held to its order floor, and every other stage to a quarter of the accumulated
  floor. In PyTorch's arithmetic (`NFKMLXArithmeticReference`) every SD 1.5 transformer block sits within its
  order floor, the farthest at 0.89 of it, and SD 2.1's end-to-end distance from float32 is 1.37 of its
  floor, inside its widest rerun's 4.21.

#### The ControlNets, LTX-2, Wan Animate, and the Wan autoencoders are held at bf16

- The FLUX and SD3 ControlNets multiply their conditioning scale in float32 and compute their
  convolutions and SiLU in float32, rounded once. Their zero-initialized projections read a strided
  residual in the reference, so they round the product before the bias
  (`NFKReferenceRounding.stridedLinear`).
- The Wan autoencoders compute each causal 3-D convolution in float32 and round once, normalize as
  torch's `F.normalize`, and take SiLU, attention, and the resample convolutions as torch does. The
  upsampler's first-frame cache pads with zeros at the frame's type: float32 zeros had promoted every
  later frame's time convolution to float32.
- LTX-2 and Wan Animate form each step at bf16 as diffusers does, their timestep sinusoids, rotary
  tables, norms, and attention included. Wan Animate's caption padding takes the stream's type.
- The tiny oracles round every input of a bf16 record, a list's tensors included, and record each Wan
  decoder stage per latent frame.
- Measured at bf16: the FLUX ControlNet within 0.0044 of the floor, the SD3 ControlNet's velocity at its
  floor, LTX-2 within 0.041, Wan Animate within 0.10, and every stage of both Wan autoencoders, on every
  frame, at 0.0000.

#### Pipeline glue rounds as torch does at a half precision

- Adding a Python float to a half-precision tensor rounds the float to the tensor's type first in torch,
  unlike a multiply or a divide. `shifted` had added in float32, so the FLUX, FLUX ControlNet, SD3, and
  SD3 ControlNet pipelines shifted their bf16 latents, and FLUX.2 added its batch-norm epsilon, apart
  from diffusers. It now adds as MLX does.
- Classifier-free guidance combines with the scale multiplied in float32 (`guided`) in the Stable Diffusion,
  FLUX.2, Qwen-Image, Wan, LTX-Video, SANA, and SD3 ControlNet pipelines. SD3 combines at the
  transformer's type before its float32 step, as diffusers does.
- Z-Image's image-to-image encodes at the autoencoder's type and normalizes its latent there.

#### Every held bf16 seam carries a block floor

- Gemma 3 4B's vision post-norm, soft-token norm, and projector; Gemma 4 E2B's vision projection; Gemma 3n
  E4B's AltUp expansion and output path; and the Stable Diffusion UNets' final SiLU now record a block floor,
  so each is held inside the rounding its own step adds.
- Measured: every one within its floor (Gemma 3 4B vision at most 0.214, Gemma 4 E2B vision 0.142, Gemma 3n
  E4B 0.104).

#### Stable Diffusion 1.5 and 2.1 at float16

- A UNet whose release sets `upcast_attention` (Stable Diffusion 2.1) forms its attention scores and softmax
  in float32, as diffusers' classic attention does. At float16 the raw scores overflowed and the run
  returned NaN. `loadUNetWeights(into:from:precision:)` reads the flag from the release's `config.json`.
- The IP-Adapter's image projection normalizes as torch does at float16, and its attention is added at a
  scale multiplied in float32.
- Measured at float16, cast from the float32 releases: Stable Diffusion 1.5's UNet with the IP-Adapter,
  2.1's UNet, and 1.5's autoencoder, every stage within its own block floor.

#### FLUX.2 decodes at bfloat16 as diffusers does

- The latent codec read its batch-norm statistics at float32, so a bf16 latent left un-whitening as
  float32 and the bf16 autoencoder decoded in float32. The codec now loads at the release's type with the
  autoencoder (`codec(fromReleaseDirectory:epsilon:patch:precision:)`), and the decoder takes its type.
- Whitening divides by `sqrt(variance + epsilon)` as the pipeline computes it: the epsilon added at the
  statistics' type, then the root taken in float32 and rounded once.
- Images encode at the autoencoder's type, for references and inpainting alike.
- Measured at bf16 on klein 4B: every stage of both coders and both codec directions within 0.045 of its
  own block floor.

#### SDXL's text towers are held at float16

- SDXL-Turbo's CLIP-L and OpenCLIP-bigG towers, which the Objective-C factories load at the release's
  float16, are measured against transformers at float16, bigG's pooled projection included.
- `clip_text_probe` reads a `CLIPTextModelWithProjection` tower and a release that ships only fp16 files.
- Measured: every layer of CLIP-L within 0.032 of its own block floor, and of bigG within 0.39.

#### Z-Image computes at bfloat16 as diffusers does

- Z-Image's timestep embedding ran in float32 at a bf16 load: its float32 sinusoids promoted the
  embedding MLP. They now take the MLP's type, as diffusers casts them.
- The feed-forward, the timestep MLP, and the final layer's modulation use torch's `silu`, which rounds
  once. The attention follows torch's CPU flash kernel. The tanh gates and the final norm compute in
  float32 and round once.
- Measured at bf16 on Z-Image-Turbo's refiners and first two unified layers: every embedder and block
  within 0.023 of its own block floor.

#### Sa2VA-LLaVA loads at bfloat16

- `NFKMLXSa2VALLaVANet.load(directoryURL:dtype:)` loads at bf16 by default, as the other Sa2VA families do,
  and the backend builds it that way. The 7B release at float32 is about 28 GB before SAM 2; at bf16 it
  is half. The weights are read and converted in groups, so the float32 checkpoint never sits whole.
- Its CLIP tower rounds as the reference does at bf16: the layer norms, QuickGELU's three steps, the eager
  attention, and the projector's GELU, with the pixels cast to the tower's type.
- Measured at bf16 on the four-layer cut: every tower and decoder layer within 0.20 of its own block floor.

#### The Stable Diffusion UNet computes at float16 at a float16 load

- The UNet's timestep sinusoids, and SDXL's size descriptor beside the pooled embedding, take the
  sample's type before their embeddings, as diffusers casts them. A float32 table had promoted the time
  embedding to float32, and through every resnet's time add the whole network, so a float16 load ran in
  float32.
- The text-to-image loop hands the UNet the latent in the UNet's own type and takes the prediction back in
  the sampler's.
- The transformer blocks' layer norms, their GEGLU's GELU, and their attention round as torch does at
  float16. torch's CPU flash attention at float16 rounds each key block's raw scores and each block's
  product with the values, which `flashAttention` now follows, and the projection into tokens rounds its
  product and then its bias, as torch's `linear` does on the strided view diffusers hands it.
- Measured at float16 on SDXL-Turbo: every resnet, sampler, and each of the 70 transformer blocks within
  0.62 of its own block floor.

#### SDXL decodes in float32 where its release asks

- A two-tower Stable Diffusion release (SDXL, SDXL-Turbo) loaded at its published float16 widens its
  autoencoder to float32 when the release's `vae/config.json` sets `force_upcast`, as diffusers' SDXL
  pipelines do, because the autoencoder's activations leave float16's range. The UNet and the text towers
  stay float16. The Objective-C factories load a release as published, so this is their path.
- The latent takes the autoencoder's type before it is unscaled, and the scale divides with the factor
  held in float32, rounded once.

#### The Gemma 3n audio encoder computes in bfloat16 at a bfloat16 load

- The audio encoder's activation clamp built its bounds in float32, which promoted every activation it
  touched to float32, so a bf16 load ran the whole tower in float32. The bounds take the input's type, as
  the reference's 0-dimensional bounds do, and the tower computes at bf16.
- Its gated linear unit, the tanh around the attention's logit cap, the per-dimension query scale's
  softplus, and its SiLUs round once, as torch's do, and its convolutions round once with their bias.
- Measured at bf16: every Conformer block within 0.17 of its own block floor, and every piece of the first
  and last blocks within 0.012.

#### Local language models call tools

- The MLX language backends render `NFKParameterTools` into the release's own chat template and
  return the calls the model writes under `NFKOutputToolCalls`, with the text around them under
  `NFKOutputText`. They take the tool conversation `NFKToolLoop` builds, so a local model calls a
  local speech, image, or language model as a tool, or serves as the tool of a remote model.
- `NFKMLXToolCallFormat` reads each family's call syntax: Hermes JSON (Qwen3, Qwen3-VL, Granite 4),
  XML parameters typed by the tool's schema (Qwen3.5, Qwen4), Gemma 4's `call:` form, harmony
  (gpt-oss), DeepSeek, Mistral, Granite 3, Llama, and Nemotron-H. The format comes from the release's
  template, or from `NFKMLXGenerationParameterKey.toolCallFormat`.
- A tool request renders the release's own `chat_template` on a backend built without one. Gemma 4,
  Granite 4, and Nemotron-H render it for tool requests and keep their own turns for plain chats.
- The chat-template renderer follows Jinja and Python where it did not before: assignments inside a
  loop stay in the loop, macros (recursive ones included), block `set`, loop unpacking and
  `break`/`continue`, Python's printing (`None`, reprs) and arithmetic (`/`, `//`, `%`), and the
  filters, tests, and methods the shipped templates use. A dictionary keeps its key order, so a
  call's arguments render back as the model wrote them. An unknown filter is an error. Every
  template in the validation store renders byte-for-byte as transformers renders it over a chat,
  declared tools, and a tool conversation.
- `NFKMLXDecoderBackend` (Qwen3.5, Qwen4-Exp) returns the reasoning chain under `NFKOutputReasoning`
  rather than inside `NFKOutputText`, and takes `NFKParameterReasoningEffort` where the release's
  template reads one.

#### NLLB-200 translates 202 languages on the M2M-100 network

- `NFKMLXNLLB` loads the four NLLB-200 releases (distilled 600M, 1.3B, distilled 1.3B, 3.3B) through
  `NFKMLXSeq2SeqNet`, numbering the vocabulary as fairseq did and resolving a BCP-47 tag to the
  release's `xxx_Xxxx` code and script. Every size is at reference parity, the 600M on the eight
  probe languages as well, and `NFKMLXNLLB.fineTune` adapts the decoder with LoRA. Registered as
  `nllb-200`.

#### A dense decoder larger than the working set streams its layers

- `NFKMLXResidency.streamed` holds the decoder layers that fit the working set and reads each of the
  others from the release in its turn, on every pass, the next layer read while the current one
  computes. `.automatic` streams only a release that does not fit whole, so every release that loaded
  before loads the same way. Gemma 3 and TranslateGemma take it: `NFKMLXGemma3.load`, `model`,
  `backend`, `NFKMLXGemma3Language.network`, and `NFKMLXTranslateGemma.translator` and `backend` gain a
  `residency:` argument, and Objective-C reaches it through `gemma3WithDirectoryURL:residency:error:`,
  `backendWithDirectoryURL:residency:error:`, and TranslateGemma's
  `backendWithDirectoryURL:precision:residency:error:`.
- A streamed decoder computes the held decoder's values exactly. Each pass costs a read of every layer
  it does not hold, uncached, in one `pread` per tensor into memory MLX wraps without copying.
- `NFKMLXGemma3Backend` and `NFKMLXGemma3` report `streamedLayerCount` and `streamedBytesPerPass`. A
  failed read is thrown from generation (`NFKMLXGemma3Net.verifyStream()`), and a streamed decoder
  refuses to fine-tune.
- The planner gains streamed stages: a stage declares its layers' bytes, needs everything outside them
  plus two layers in flight, and holds its first layers while they fit what the budget leaves.
- `NFKMLXSeedX` translates with Seed-X (ByteDance-Seed/Seed-X-PPO-7B and -Instruct-7B, OpenMDW), a
  Mistral 7B prompted as its model card writes it, among 28 languages: the shipped language decoder
  underneath, the `seed-x` registry name, the `@objc` factories by directory and by `NFKMLXSeedXVariant`,
  a LoRA recipe over the language family's, and reference parity against transformers. A Mistral release
  that states `sliding_window` now bands every layer to it; before, the window was read nowhere and the
  layers attended fully. The release tokenizer reader reads the Llama-style Mistral BPE (a prepending
  normalizer and no pre-tokenizer), which puts a `▁` before every run of text between added tokens.
- Seed-X and TranslateGemma search beams when `NFKMLXParameterBeamCount` is above 1; before, both decoded
  greedily whatever the request asked. `NFKMLXLanguageNet.beamSearch(prompt:decoding:)` and
  `NFKMLXGemma3Model.beamSearch(tokens:decoding:)` search any language-family or Gemma 3 decoder,
  `NFKMLXKeyValueCache.reorder(_:)` and `NFKMLXGemma3Cache.reorder(_:)` keep chosen batch rows, and
  `NFKMLXSeq2SeqDecoding.additionalEndTokens` names further end ids. The search is transformers'
  `generate(num_beams:)`, matched on the released Seed-X PPO and TranslateGemma 4B. The seq2seq
  translators run the same search, which keeps `max(2, 1 + end tokens) × beams` candidates per step,
  finishes every top hypothesis at the length limit, and takes the log-softmax of float32 logits, as
  transformers does.
- MADLAD-400 streams both T5 stacks the same way, holding the decoder's blocks before the encoder's.
  `NFKMLXMADLAD.network`, `translator`, and `backend` gain a `residency:` argument, reached from
  Objective-C through `backendWithDirectoryURL:halfPrecision:residency:error:`. Under `.automatic` the
  7B at its released float32 streams on a 32 GB machine and matches a float32 reference that reads one
  block at a time. `NFKMLXTranslationBackend` reports `streamedLayerCount` and `streamedBytesPerPass`
  for any translator through `NFKMLXTranslator.layerStreams`.
- The dense decoders `NFKMLXLanguage` loads (Qwen3, Mistral Small 24B) and the Qwen3-VL and Pixtral
  decoders stream the same way, so Qwen3 14B and 32B, Mistral Small, Qwen3-VL 8B and 32B, and Pixtral
  12B run on a machine that cannot hold them. `NFKMLXLanguage.backend(directoryURL:precision:residency:)`,
  `NFKMLXQwen3VL.model(directoryURL:precision:residency:)`, `NFKMLXPixtral.model(directoryURL:precision:residency:)`
  and `decoder(directoryURL:precision:residency:)`, and their backends take the choice, reached from
  Objective-C through `backendWithDirectoryURL:precision:residency:error:` and
  `modelWithDirectoryURL:precision:residency:error:`. `NFKMLXLanguageBackend` reports `streamedLayerCount`
  and `streamedBytesPerPass`, and `NFKMLXQwen3VL` and `NFKMLXPixtral` report `streamedLayerCount`. A
  failed read stops the pass and the generation, fails the request, and empties the cache it wrote, and
  the next request reads the release again; a streamed decoder refuses to fine-tune or to quantize at
  load. `NFKMLXQwen3VL.answer(image:question:maxTokens:)` and `NFKMLXPixtral`'s throw
  (`answerForImage:question:maxTokens:error:`). The embedders, text encoders, and drafts that read
  these releases hold them whole, as before. A drafted language backend loads its draft first and plans the model against
  what the draft leaves.
- The dense Gemma 4 decoders stream the same way, so the 31B and the 12B unified decoder run on a machine
  that cannot hold them. `NFKMLXGemmaLanguage.backend(directoryURL:precision:residency:)` and the
  multimodal backend take the choice, reached from Objective-C through
  `gemmaBackendWithDirectoryURL:precision:residency:error:` and
  `gemmaMultimodalBackendWithDirectoryURL:precision:residency:error:`; `NFKMLXGemmaBackend` reports
  `streamedLayerCount` and `streamedBytesPerPass`. The multimodal backend loads its towers before the
  decoder and plans the decoder against what they hold. The 26B-A4B mixture pages its experts as before.
  A smaller Gemma 4 release drafts for a larger one
  (`NFKMLXGemmaLanguage.backend(directoryURL:draftDirectoryURL:precision:residency:draftBits:)`,
  `gemmaBackendWithDirectoryURL:draftDirectoryURL:precision:residency:error:`): the decoders run without a
  key-value cache, so each round the draft proposes `NFKMLXGenerationParameterKey.draftTokens` tokens and
  one pass of the release scores them all. The draft is held at 4 bits, embeddings included, and the
  catalog's dense Gemma 4 entries offer it as their draft model. At temperature 0 the reply is the
  release's greedy reply.
- The SD3 transformer streams its blocks the same way, so SD3.5 Large draws where Metal recommends a
  working set below about 24.6 GB, the room its 16.3 GB transformer needs beside the autoencoder and the
  reserve. Under `.automatic` and `.streamed`, `NFKMLXSD3Generator` holds the first blocks that fit and
  reads the others on every pass, and a guided step runs its two predictions through each block while it
  is held, so one read serves both. The generator reports `streamedLayerCount` and
  `streamedBytesPerPass`, a failed read fails the image, and the catalog's Stable Diffusion 3 entries offer
  the streamed residency. The whole 8B transformer streamed at float32 (19 of 38 blocks) matches diffusers
  reading one block at a time: every seam at 0.9999999999948 or above, the velocity 0.99999999999879.
- Nemotron Nano 2 streams its blocks the same way, so the 9B runs at float32 on a 32 GB machine.
  `NFKMLXNemotronH.backend(directoryURL:precision:residency:)` takes the choice, reached from Objective-C
  through `nemotronBackendWithDirectoryURL:precision:residency:error:`; `NFKMLXNemotronBackend` reports
  `streamedLayerCount` and `streamedBytesPerPass`, and a failed read fails the request. The catalog's
  `nemotron-nano-2` entry offers the residency and the precision. A stream reshapes a tensor its block
  holds with a unit axis dropped, such as the Mamba convolution stored `[C, 1, K]`. The 9B streamed at
  float32 (33 of 56 blocks) matches transformers reading one block at a time: the worst block state
  0.99999999996990, the logits 0.99999999997890, the greedy continuation 12 of 12 tokens.
- Nemotron Nano 9B v2 drafts with Nemotron 3 Nano 4B (`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, NVIDIA
  Nemotron Open Model License), a Nemotron-H release of its vocabulary that the catalog ships as
  `nemotron-3-nano-4b`. `NFKMLXNemotronH.backend(directoryURL:draftDirectoryURL:precision:residency:draftBits:)`
  takes the draft, reached from Objective-C through
  `nemotronBackendWithDirectoryURL:draftDirectoryURL:precision:residency:error:`. The draft is held at 4
  bits by default, and the release is planned against what it leaves. `NFKMLXNemotronBackend` reports
  `hasDraftModel` and reads `NFKMLXGenerationParameterKey.draftTokens`, and the catalog's `nemotron-nano-2`
  entry offers the 4B as its draft model. At temperature 0 the reply is the release's greedy reply: on the
  9B, 16 tokens in 8 passes of the release. Gemma 4 and Nemotron-H draft through one prefill-only loop.
- Nemotron 3 Nano 4B matches transformers at float32, the worst block state 0.99999999999469. The 9B and
  the 4B hold at bf16 against float32 references read one block at a time: each block alone reads at most
  0.0081 of the reference's own bf16 rounding, and the logits sit within 1.1 times the reference's own
  bf16 distance from float32. A Nemotron download fetches `chat_template.jinja` and
  `generation_config.json`, which the backend reads.
- Pixtral 12B's released fused decoder is measured streamed, given the recorded projected image features:
  at float32 it matches the reference at every position after every layer, and at bfloat16 each layer
  stays inside its block floor and the whole pass ranks within torch's own jittered bfloat16 runs. The
  figures are in `Docs/model-parity.md`. The `IK_PIXTRAL_FUSED` opt-in is gone, and the tests run where
  the validation store holds the records.
- A smaller Gemma 3 release of the same vocabulary drafts for a larger one
  (`NFKMLXGemma3Model.useDraft(_:)`, the `draftDirectoryURL:` factories on `NFKMLXGemma3` and
  `NFKMLXTranslateGemma`): it proposes `NFKMLXGenerationParameterKey.draftTokens` tokens a round and one
  pass of the larger model verifies them, so a streamed decoder reads its release fewer times than it
  produces tokens. At temperature 0 the output is the larger model's greedy output. The factories hold
  the draft's decoder alone at 4 bits (`draftBits`), since a draft's precision moves how many proposals
  are kept and never the output, and plan the larger release against what the draft leaves of the
  working set.

#### Each bfloat16 block held to the rounding it adds itself

- Every bf16 record a parity test holds an isolated seam to carries each block's own floor, `<key>.floor`:
  the reference's block run again in float32 on the bf16 run's own input. The accumulated floor the
  isolated checks used carries every earlier block's drift, so a deep block passed it while 10% to 60% of
  its elements differed. Each isolated seam is now also held inside its block floor, and the reports print
  `ours/block-floor` beside the accumulated floor. Across the families the median seam sits at under
  0.0001 to 0.35 of it, and the widest, SAM 3's mask decoder, at 0.87.
- SigLIP 2's pooling head (0.66) and CLIP's vision layers (up to 0.49) were taken apart piece by piece:
  every piece matches the reference to a step in under 0.3% of its elements, and a wide projection spreads
  those steps over the block.
- `run_reference.py` records the floors under `IK_PROBE_BLOCK_FLOOR=1`. A mixture layer's float32 copy
  keeps the bf16 run's experts, a sparse attention its indexer selection, and a last decoder layer's floor
  follows the final norm where that reproduces the recorded state.

#### Wan decodes a clip in bounded memory

- `NFKMLXWanVideoVAENet` keeps a copy of each causal convolution's trailing frames between chunks and
  evaluates each chunk before the next, so a chunk's intermediates are released as the decode moves on.
  The released Wan 2.1 T2V 1.3B generator makes a 17-frame 480×832 clip at a 28.7 GB peak, down from
  33.8 GB, with its output unchanged. Qwen-Image's autoencoder and `NFKMLXWanAnimate` decode through
  the same path.
- Each causal convolution in the Wan autoencoder runs one output frame at a time, with its spatial
  padding applied by the convolution, so MLX releases a convolution's workspace frame by frame. One
  four-frame chunk of a 480×832 decode takes 10.3 GB of working memory beside the weights, down from
  13.8 GB, with the output bit-identical. `NFKMLXWanVideoGenerator` clears MLX's buffer cache after its
  text stage, which held 5.7 GB of freed buffers from umT5's load and encode.
- The Wan autoencoder's spatial resample works one frame at a time. A chunk's decode falls to 7.3 GB of
  working memory and the released 17-frame 480×832 end-to-end run to a 25.6 GB peak, with the decode
  bit-identical.
- Each causal convolution in the Wan autoencoder reads its input frames in place and writes into one
  output. A chunk's decode falls to 6.4 GB of working memory and the released end-to-end run to a
  24.6 GB peak, with the decode bit-identical.
- The Wan autoencoder's residual blocks normalize and activate one frame at a time and release the first
  convolution's output before the second runs. A chunk's decode falls to 4.8 GB of working memory, with
  the decode bit-identical.
- `NFKMLXWanVideoGenerator.releasesTextEncoderAfterEncoding`, off by default, releases umT5 once a
  clip's prompts are encoded and loads it again for the next clip. With `NFKMLXGPU.applyStandingLimits()`
  the released 17-frame 480×832 run peaks at 17.8 GB and holds 6.4 GB between clips, against 24.9 GB
  with neither. Under MLX's default cache limit the freed buffers stay in MLX's cache, and the release
  alone peaks at 24.4 GB.
- A release load that converts its weights to a 16-bit type reads each group of about 256 MB in one
  evaluation and converts it in the next. The Wan transformer and autoencoder load the same way.

#### Qwen4-Exp's sparse-attention indexer measured on its release

- The indexer of Qwen3.8-Flash-Next's first sparse-attention layer is held to transformers on the released
  weights, cut to four layers, over 3,072 tokens, where it keeps 512 of up to 768 blocks. At float32 it
  selects what the reference selects for every query; at bfloat16 the 6 blocks it decides differently
  are near-ties, within one bfloat16 step of the reference's 512th score. The sparse-attention layer on
  the reference's input matches at 0.9999999999990795 at float32.
- The reference oracle takes a prompt from a file, records each indexer's block scores, and reads a
  mixture's routing from the mixture alone, where it had also counted the indexer's own `topk`. Its
  float32 streaming puts each module's stored tensors back as they were, so a memory-mapped release is
  not copied.

#### Gemma 3n and Gemma 4 read a release before converting it

- `NFKMLXReleaseWeights.materializedArrays(inDirectory:precision:remap:transform:)` reads a release
  in groups of about 256 MB: each group is read from disk in one evaluation, then converted on the
  default device in the next, and returned materialized. `arrays(inDirectory:converting:)` converts
  the same way, so no GPU command buffer waits on a file read while a release loads. On the GPU the
  conversion gives the CPU's bits for every value but a NaN and runs 3 to 16 times faster:
  umT5-XXL's float32 release converts to bfloat16 in 1.9 s in place of 31.2 s, and FLUX.1-schnell's
  bfloat16 transformer to float32 in 2.2 s in place of 30.4 s. The Gemma 4 and Gemma 3n loaders
  (decoders, towers, and the MatFormer slice) read through it. Their earlier reader left every file
  read and float32 widening to the model's first evaluation; Gemma 4 E2B's float32 load now peaks at
  15.4 GB in place of 23.6 GB. The values are the same bytes converted by the same operations.
- `transform` reshapes one tensor at its stored type before the conversion, or drops it. MatFormer
  slices E4B to E2B through it, one tensor at a time.
- Qwen4-Exp's loader reads through it too, so a resident load's first GPU evaluation waits on no file
  read. Its two-layer release cut's first-layer pieces peak at 5.0 GB in place of 8.3 GB.
- Every other release loader whose tensors are renamed, transposed, or converted one at a time reads
  through it as well: the dense and paged language loaders, the hybrid, Mamba-2, Granite, Nemotron-H,
  Gemma 2 and 3, the text embedders and ModernBERT, the FLUX, FLUX.2, SD3, SANA, LTX, LTX-2,
  Qwen-Image, and Music 3 transformers and ControlNets, the T5 and MADLAD encoders, and the Pixtral,
  Phi-4 towers, Qwen3-VL, SmolVLM, Sa2VA, Voxtral, and WanAnimate loaders. A language release that
  stores each expert as its own tensor keeps those tensors lazy, so stacking reads each one as the stack
  forms. The values are the same bytes converted by the same operations.
- `NFKMLXWeights.materializedCheckpoint(url:reading:)` reads a single-file checkpoint and evaluates
  the arrays `reading` keeps, in groups of about 256 MB, before it returns. Every loader that applies
  a whole checkpoint reads through it, 108 of them, so a model's first evaluation waits on no file read.
  The single-file language loaders read all but the per-expert and paged expert tensors, and the SAM 3
  and V-JEPA 2 loaders read only the towers they apply. `loadCheckpoint(url:)` stays lazy for the loaders
  that probe a few keys, take one part of a shared file, or fuse weight norms, LoRA adapters, or
  projections across tensors. The values are unchanged: only when each file is read moves.

#### Finishing a matte from any matting model

- `NFKMLXMatteOperations` holds model-agnostic matte operations on `MLXArray`: clip levels that can
  spare the plate's edges, gamma, garbage and core mattes, growth and shrinkage by a disc with partial
  values kept, a feather, speck removal and hole filling by 8-connected component area, the color
  guided filter in its subsampled fast form, foreground and background color estimation (multi-level,
  for edge decontamination), light wrap, additive keying, source passthrough, and a temporal blend that
  stops where the picture moves. Each runs on the whole image, since the matting backend's 8-bit tiles
  cannot carry an operation that reaches across them.
- `NFKMLXMatteRefiner` (`@objc`) runs the matte steps in a fixed order from settings that start
  neutral, on `MLXArray`s from Swift or on the `CGImage` and `MTLTexture` a matting backend returns
  from Objective-C, and composites a foreground with a light wrap. `NFKMLXMatteTemporalBlender`
  (`@objc`) carries one clip's previous frame and resets at a cut.

#### The language backends describe their loaded model

- `NFKMLXLanguageBackend`, `NFKMLXPhi4MMBackend`, `NFKMLXSa2VABackend`, `NFKMLXDeepSeekBackend`,
  `NFKMLXGemma3Backend`, and `NFKMLXGemma3nBackend` report `modelInfo`: the parameter count, the bytes
  the loaded arrays hold, the precision, and the quantization bits and group size, read from the
  loaded networks. A quantized weight counts its packed words times 32 over its bits. The language
  backend adds the release's `model_type` and `max_position_embeddings`, which
  `NFKMLXLanguageConfiguration` now keeps as `modelType` and `maximumPositions`, and the key-value
  bytes per token while its cache is unquantized.
- `NFKMLXGemmaBackend`, `NFKMLXGraniteBackend`, `NFKMLXMambaBackend`, `NFKMLXNemotronBackend`, and
  `NFKMLXDecoderBackend` (Qwen3.5 and Qwen4-Exp) report the same description of their decoder, with
  the `model_type` and `max_position_embeddings` their release's `config.json` states, at its top
  level or under `text_config`.
- A language backend built from a release directory or a GGUF file reports the bytes the release
  occupies on disk (`NFKModelInfoStorageBytes`), a linked file counted at its target.
  `NFKMLXLanguageBackend`, `NFKMLXDeepSeekBackend`, and the five backends above report it.
- A paged model's routed experts, and DeepSeek's stored n-gram tables, count toward its parameter
  count, from each paged layer's geometry. Its weight bytes are what memory holds: the stored bytes
  a held load keeps, and nothing for weights read from the release. A quantized paged layer counts
  toward the reported quantization too.
- `NFKMLXGPU` adopts `NFKServingRuntimeStatus`, so a server's status route reports MLX's active,
  cached, and peak memory and its memory limit under `host.runtimes.mlx`. A process without MLX's
  Metal library reports only that the library is missing, because MLX aborts at its first memory
  reading there. The cache limit is left out: mlx-swift's getter sets the limit on its first read,
  which trims the cache under a run in flight.

#### Vision towers compute in their half-precision load's type

- The Qwen3-VL and Qwen2.5-VL towers (Sa2VA's Qwen releases, Qwen3-VL, and its retrieval models),
  Gemma 3's SigLIP, Gemma 3n's MobileNetV5, Gemma 4's tower, SigLIP 2, and CLIP cast their pixels to the
  tower's weight type and round as their references do at bfloat16 and float16: norms, patch
  convolutions, rotary, attention, activations, and pooling. Before, float32 pixels promoted a tower on
  half-precision weights to float32, and through the fused embeddings the decoder after it. Float32
  loads are unchanged.
- Each VLM's fused embeddings take the decoder's type, and Qwen3-VL's deepstack adds in the decoder's
  type. A float32 zero in the deepstack promoted a bfloat16 decoder to float32 from its first layer.
- Qwen2.5-VL's tower attends each window on its own in half precision, as the reference splits them.

#### Sa2VA-Qwen3-VL-4B-SAM3 grounds in bfloat16 as its release does on CUDA

- At a bfloat16 load the SAM 3 grounding encoder holds bfloat16 weights and computes as the release
  does under CUDA's bfloat16 autocast, which its tracker enters for the whole process: projections and
  convolutions in bfloat16, layer norms in float32 with float32 outputs, so the ViT's residual stream
  stays float32, and the ViT MLP's first projection with its tanh GELU rounded once, as cuBLASLt fuses
  them. Its ViT attends 512 query rows at a time and evaluates each block before the next, which holds
  its float32 scores to one block's. Its tracker neck evaluates each level before the next, and the
  3×3 convolutions of the 288- and 144-row levels run in 48-row bands, each evaluated, with values
  identical to the whole convolution's. The grounding's weights take 0.95 GB in place of 1.89 GB, and
  the backend's peak falls from 11.1 GB to 10.4 GB while it loads and from 12.3 GB to 11.5 GB while it
  answers. Float32 loads are unchanged.
- The SAM 3 grounding returns no mask where its decoder finds no object: the release replaces the masks
  with -1024 when the object score is not positive. Sa2VA's SAM 2 releases leave that rule out.
- The SAM and SAM 2 mask decoders' upscaling `LayerNorm2d` uses ε = 1e-6, the references' value. It used
  MLXNN's default of 1e-5.

#### A language backend keeps a prompt cache for each conversation

- `NFKMLXLanguageBackend` keeps a key-value cache for each conversation a request names under
  `NFKParameterConversationKey`, so a server answering several chats at once prefills only what each
  turn adds. A named request reuses its conversation's cache without
  `NFKMLXGenerationParameterKey.reusesPromptCache`, and setting that key to NO opts out. The caches
  share `conversationCacheByteBudget` (2 GiB by default), the least recently used go first, and the
  conversation a request is running is never dropped for it. `conversationCacheCount` and
  `conversationCacheBytes` report them, `resetPromptCacheForConversation:` drops one, and
  `resetPromptCache` drops every one. A request without a conversation keeps the single retained
  cache as before. Its `backendStatus` reports the caches as of the last run, so a server's status
  route shows them without waiting on a run in progress. With `NFKBalancedBackend` keeping a conversation on one server and the server's
  chat route reading OpenAI's `prompt_cache_key` into the key, an OpenAI client's chat reuses its
  prefix on a balanced pool of MLX servers. A chat sent without a key reuses it too, under the name
  the balancer derives from its opening messages.
- `NFKMLXGemma3Backend` and `NFKMLXDeepSeekBackend` keep conversation caches too, with the same
  properties and status. Gemma 3 continues its hybrid cache, rolled back to where a prompt parts, and
  starts over when the prompt parts further back than the sliding window or carries an image.
  DeepSeek keeps the prefill of its last prompt and continues it where the next prompt extends it by
  at least the configuration's largest compression ratio, the shortest chunk its chunked prefill
  holds exact; a shorter extension, a draft-stack run, or a run with pictures prefills from the start.

#### Translation at parity in eight more languages and three more sizes

- The SentencePiece reader runs each model's own precompiled character map as its normalizer
  (`NFKMLXSentencePieceNormalizer`) and keys every piece table by the exact scalar sequence, as
  SentencePiece does. Before, Foundation's NFKC stood in for the map and Swift `String` keys merged
  canonically equivalent pieces, so Arabic diacritics in the other order, a decomposed Devanagari
  letter, NFD Vietnamese and Korean, and a zero-width joiner tokenized differently from the reference.
  The Gemma tokenizer's vocabulary and merge tables take the same keys. An unknown run is looked up
  by its text in a release's `vocab.json`, as MarianTokenizer does over OPUS-MT's union vocabulary.
- `NFKMLXM2M100` is measured on the 1.2B and SMaLL-100, `NFKMLXMADLAD` on the 7B at bfloat16 (loaded
  `half` by converting shards as they are read), and `NFKMLXTranslateGemma` on the 27B, all 62 layers,
  its decoder streamed against a reference that reads each layer as its forward reaches it. Nine OPUS-MT
  pairs and the three multilingual families are held id-exact and text-exact on Japanese, Chinese in
  both scripts, Arabic, Vietnamese, Thai, Hindi, and Korean probes.
- `NFKMLXMarian` resolves `zh` to an OPUS group's `cmn_Hans` / `cmn_Hant` markers, and `zh-TW`, `zh-HK`,
  and `zh-MO` imply the Traditional script for OPUS-MT and MADLAD alike.

#### SAM 2 returns IoU estimates as probabilities

- The SAM 2 mask decoder applies the sigmoid every released SAM 2 and SAM 2.1 configuration sets
  (`iou_prediction_use_sigmoid`), so the quality estimate it returns is in 0…1, and the fine-tune's
  IoU term scores a probability against the measured IoU. The mask choice is unchanged.

#### A single bfloat16 row through a biased Linear rounds once

- MLX's `addmm` on one bfloat16 row rounds the product and then the bias; torch rounds once. Every
  biased `Linear` a loader fills now rounds once on one row, which moves decode steps and small heads
  at bfloat16 to the reference's arithmetic. Other inputs, and float32, are unchanged.

#### Sa2VA's grounding at bfloat16

- The SAM 2 grounding branch computes as the release does at its bfloat16 load: the grounding image is
  cast to the encoder's type, the neck keeps its float32 top-down level, the decoder casts its inputs
  once, and attention walks its keys in torch's 512-key blocks.
- That blocked attention also serves FLUX, FLUX.2, Qwen-Image, Wan, and the MiniMax Music 3 depth
  decoder at bfloat16: an attention over more than 512 keys now follows torch's blocks.

#### Sa2VA computes in bfloat16 at its bfloat16 load

- An InternVL-family Sa2VA net loaded at bfloat16, the backend's default, now computes its image path
  and decoder in bfloat16 as the release does: the pixels are cast to the tower's weight type, and the
  tower and projector round their norms, patch convolution, attention, and GELU as the release's code
  does. Before, float32 pixels promoted the tower and the whole decoder to float32 on bfloat16
  weights. A float32 load is unchanged.
- The prompt places the image as the releases do: no newline after `</img>` (InternVL family) or
  after the image tokens that replace `<image>` (LLaVA family). The extra newline changed some
  answers.

#### T5 at bfloat16 rounds as transformers does

- The T5 and umT5 text encoders, at bfloat16, normalize in float32 before scaling, round the attention
  scores and the position bias as transformers' eager attention does, and compute `gelu_new` one torch
  operation at a time. This changes the bfloat16 output of Wan's umT5 and SD3's T5-XXL where they load
  at bfloat16, and of MADLAD-7B loaded `half`. Float32 output is unchanged.

#### Qwen3.5 follows transformers 5.17's delta rule

- The Qwen3.5 linear attention widens its queries and keys to float32 before normalizing them, as
  transformers 5.17's chunked delta rule does, so bfloat16 output moves to the 5.17 reference's.
  Float32 output is unchanged.
- `NFKMLXHybridConfiguration.normalizesKeysInFloat32` selects the order. False normalizes at the input's
  type and then widens, as transformers 5.16 and earlier do; Open-Jev sets it, because its adapters
  pin transformers 5.10.2.

#### Qwen4-Exp's delta rule normalizes in float32

- The Qwen4-Exp linear attention widens its queries and keys to float32 before normalizing them, as
  transformers' chunked delta rule does. At bfloat16 the normalized values round once fewer, which moves
  every linear-attention layer's output toward the reference's.

#### gpt-oss at bfloat16 normalizes as its reference does

- gpt-oss's RMSNorm multiplies by its weight in float32 and rounds once, as transformers' does; the
  other families keep rounding first. `NFKMLXLanguageConfiguration.normWeightInFloat32` carries the
  choice, and the gpt-oss reader sets it.
- A release directory loaded at `.float32` keeps its integer tensors as stored, so gpt-oss loads at
  float32 with its MXFP4 experts packed. Before, the packed bytes were cast to float and the load failed.

#### RIFE v4 fine-tunes as its v4.15 training code trains it

- `NFKMLXRIFEv4.fineTune` trains RIFE v4 as Practical-RIFE's v4.15 training code does: a VGG-19 perceptual term
  less a tenth of SSIM, each block's frame and encoder features against the target, a teacher blended from the
  blocks' own flows with a consistency term toward it, AdamW under a warm-up and cosine, a clip at 1, the
  mirror-doubled batch, and the random block scales.
- `NFKMLXRIFEv4Objective` is the loss and keeps the moving-average copy of the frame encoder the reference
  scores features with. `NFKMLXVGG19Features` is torchvision's VGG-19 trunk to `relu5_1`.
  `NFKMLXRIFEv4Net` is public with a training forward.
- The RIFE warp runs a batch, and a v4 checkpoint `NFKMLXWeights` saved reloads through `backend(weightsURL:)`.

#### Both colorizers fine-tune as their references train them

- `NFKMLXColorizer.fineTune` trains ECCV-16 as richzhang/colorization's `caffe` branch does: the 313-bin
  cross-entropy on soft-encoded targets, each pixel rebalanced by the ImageNet prior and gray images masked
  out, and `solver.prototxt`'s Adam with its L2 decay and step schedule. The normalizations and the
  annealed-mean readout hold, and the normalizations use each batch's statistics, as Caffe's do under
  `lr_mult: 0`. `NFKMLXColorizerObjective` is the loss; `NFKMLXColorizerNet` is public and returns the logits.
- `NFKMLXSiggraphColorizer.fineTune` trains SIGGRAPH-17's regression phase as colorization-pytorch does: its
  CIELAB, its grayscale filter, its random hint patches, the 10× L1, and Adam at 1e-5.
  `NFKMLXSiggraphColorizerObjective` is the loss; `NFKMLXSiggraphNet` is public and runs a batch.
- `NFKMLXKerasAdam` takes an `l2` term, added to the gradient before the moments, as Caffe's `AdamSolver`
  regularizes.
- The trainer keeps an `NFKCaffeBatchNorm` that trains nothing on each batch's statistics. Every other
  normalization that trains nothing still runs on its running statistics.

#### Depth Anything V2 fine-tunes to metric depth, and its maps match the reference

- `NFKMLXDepthAnything.fineTune` trains the metric fine-tune of Depth-Anything-V2's `metric_depth/train.py`:
  SiLog over the valid depth range, AdamW with the encoder at 5e-6 and the head at ten times that, and the
  reference's per-iteration poly schedule.
- `NFKMLXDepthConfiguration.maxDepth` builds the metric head, a sigmoid scaled to the range.
  `NFKMLXDepthAnything.network(weightsURL:configuration:encoderOnly:)` starts one from a relative release's
  encoder. `NFKMLXDepthAnythingNet` is public and runs a batch; `NFKMLXDepthSiLogObjective` is the loss.
- The DINOv2 encoder's LayerNorms use the reference's eps of 1e-6, and the DPT head resizes to the input size
  before its last convolutions with corners aligned, as the reference's does. The depth map matches the
  reference at cosine 0.999996 on every size, where it matched at 0.998.

#### Every BatchNorm a recipe trains follows PyTorch's statistics

- The normalizations of FRCRN, RetinaFace, GTCRN, PANNs, SegFormer's decode head, YOLO v8 and v10–26,
  RT-DETR, MarbleNet, and DeepLab's ResNet backbone fold the unbiased batch variance into their running
  variance, as PyTorch does. They folded the population variance, so a fine-tuned checkpoint carried
  `(n − 1) / n` of the reference's statistics: 2% low over a 5×5 map at a batch of two.
- Every normalization a recipe trains, BiSeNet's, DeepLab's head's, and Basic Pitch's included, sums
  its batch statistics one axis at a time in the corrected two-pass form. MLX's own reductions lose
  the digits of a channel that barely varies, the CPU's most. Inference is unchanged.

#### RetinaFace trains on a consumer's own faces

- `NFKMLXRetinaFace.fineTune` trains every parameter on images and the faces annotated in them, as
  biubug6/Pytorch_Retinaface's `train.py` does, with its SGD at 1e-3 and its step schedule by default.
- `NFKMLXRetinaFaceObjective` is `MultiBoxLoss`: prior matching, smooth-L1 boxes and landmarks, and
  cross-entropy with hard negative mining. `NFKMLXRetinaFaceAnnotation` is one face, its landmarks
  optional.
- `NFKMLXRetinaFaceNet` is public, with a batched training forward, `logits(_:)`.
  `NFKMLXRetinaFace.network(weightsURL:)` builds it, and `trainingInput(_:)` prepares a batch.
- `NFKMLXLearningRateSchedule.multiStep(milestones:gamma:)` is torch's `MultiStepLR`.
- `NFKMLXRetinaFace.detector(weightsURL:)` and `backend(weightsURL:)` load a fine-tuned file.
- RetinaFace's normalizations take their training statistics one axis at a time. On the CPU a training
  step's gradients landed 4% to 5% from float64 on random weights, and now land within 1.6e-5 on either
  device. Inference is unchanged.

#### MossFormer2 SE trains on a consumer's own recordings

- `NFKMLXMossFormer2Factory.fineTune` trains every parameter on noisy and clean batches, as
  ClearerVoice-Studio's `train/speech_enhancement` does, with `train.py`'s Adam at 5e-4 and clipping at
  10 by default.
- `NFKMLXMossFormer2Objective` is `psm_loss`, the magnitude-weighted error against the clamped
  phase-sensitive mask.
- `NFKMLXMossFormer2Factory.features` computes the network's input as the reference loader does, with
  its fbank dither available. `network(weightsURL:configuration:)` builds the network from the release,
  a fine-tuned file, or a random initialization.
- `NFKMLXMossFormer2Configuration.dropout` is the reference's training dropout, 0.1 at six sites in
  every block. A built network evaluates without it.
- `NFKMLXMossFormer2Factory.backend(weightsURL:)` loads a fine-tuned file.
- The MossFormer2 SE backend computes its features on the clip scaled by 32768, as ClearerVoice's
  decoder does, and floors the log-mel at float32's epsilon as torchaudio does. It previously read the
  unscaled clip, a feature the released network was not trained on.

#### FRCRN trains on a consumer's own recordings

- `NFKMLXFRCRN.fineTune` trains every parameter on noisy and clean batches, as ClearerVoice-Studio's
  `train/speech_enhancement` does, with `train.py`'s Adam at 1e-3, an L2 decay of 1e-5 outside the
  biases, and clipping at 10 by default.
- `NFKMLXFRCRNObjective` is `loss_frcrn_se_16k`: the clamped complex-mask MSE plus the negative SI-SNR.
- `NFKMLXFRCRN.network(weightsURL:)` builds the network from the release, a fine-tuned file, or a random
  initialization. `referenceBatchSize` and `referenceAccumulationSteps` are the reference loader's batch.
- `NFKMLXTrainingData.speechLevelNormalized(_:)` scales a recording as the reference loader does.
- FRCRN's BatchNorms and squeeze-excite pools take their training statistics one axis at a time, in the
  corrected two-pass form. MLX's reductions lose the digits of a channel that barely varies, and the
  release has many: a training step's gradients landed up to 4.3% from float64 on the GPU and 3.0% on
  the CPU, and now land within 0.32% on either device. Inference is unchanged.

#### MossFormer2 SE and FRCRN enhance a clip as ClearerVoice's inference does

- The MossFormer2 SE backend decodes a clip longer than 20 s in 4 s windows at a 3 s stride and keeps
  each window less 0.5 s at its inner edges, as ClearerVoice's `decode_one_audio_mossformer2_se_48k`
  does. It previously ran the whole clip through the network, whose input normalization and global
  attention read the whole sequence.
- `NFKMLXMossFormer2Configuration.oneTimeDecodeSeconds` and `decodeWindowSeconds` are the reference's
  decode settings. `decodeWindow` and `decodeStride` are the window and the stride in samples.
- The MossFormer2 SE and FRCRN backends normalize a clip's level with `audio_norm` before decoding and
  restore it after, as ClearerVoice's inference reader does. They previously decoded the clip at its
  own level, which moved FRCRN's output 16% and MossFormer2 SE's 0.5% from the reference's.
- The FRCRN backend decodes a clip longer than 120 s in 1 s windows at a 0.75 s stride, as
  `decode_one_audio_frcrn_se_16k` does. `NFKMLXFRCRNConfiguration.oneTimeDecodeSeconds` is the
  reference's one-pass limit.

#### The Demucs denoiser trains on a consumer's own recordings

- `NFKMLXDenoiser.fineTune` trains every parameter on noisy and clean batches, as facebookresearch/
  denoiser's `solver.py` does, with `train.py`'s Adam at 3e-4 by default.
- `NFKMLXDenoiserObjective` is the solver's L1, L2, or Huber distance, plus the multi-resolution STFT
  loss when it is on. `.dns` and `.valentini` are the two launch scripts' objectives.
- `NFKMLXDenoiserAugmentation` applies the solver's remix, band mask, shift, and reverb. It is off by
  default; `.dns` and `.valentini` are each launch script's set.
- `NFKMLXDenoiser.network(weightsURL:baseChannels:)` reads the base width from the checkpoint.
  `backend(weightsURL:)` reads it too, so the released dns64 loads; it previously built width 48 for
  every file.
- `NFKMLXDemucsNet` is public and runs a batch `[N, L, channels]`.
- A training pass through a Demucs, Conv-TasNet, HiFi-GAN, Music 3, SNAC, or DAC transposed convolution
  computes the right weight gradient on clips past 8,192 positions. MLX's GPU weight gradient of the
  form the layer uses at inference is wrong there. Those networks are built in evaluation mode.

#### The dense Qwen, Qwen3.5 hybrid, and Gemma 3 decoders fine-tune with LoRA

- `NFKMLXLanguage.fineTune`, `NFKMLXHybridLanguage.fineTune`, and `NFKMLXGemma3Language.fineTune` adapt
  a decoder to a consumer's own text. Each example is a token sequence and the count of its leading
  prompt tokens, which are not scored, as transformers' `labels=-100` leaves them.
- `NFKMLXCausalLanguageObjective` is the `labels=` loss of transformers' `*ForCausalLM`, measured against
  `Qwen3ForCausalLM`, `Qwen3_5ForCausalLM`, and `Gemma3ForCausalLM`.
- LoRA adapts the attention query and value projections, PEFT's default for these architectures. The
  hybrid also adapts its recurrence's input and output projections, the target set of the adapter
  released for it.
- `NFKMLXLanguage` gains public `makeNet`, `loadWeights`, `network(directoryURL:precision:)`,
  `network(weightsURL:configuration:)`, `tokenizer(directoryURL:)`, and `backend(network:directoryURL:options:)`;
  `NFKMLXLanguageNet` makes its forward and `configuration` public.
- `NFKMLXHybridLanguage` gains `network(weightsURL:configuration:)`, a single-file `loadWeights`, and
  `backend(network:directoryURL:)`.
- `NFKMLXGemma3Language` gains public `makeNet` and `loadWeights`, `network(directoryURL:precision:)`, and
  `network(weightsURL:configuration:)`. `NFKMLXGemma3.model(decoder:directoryURL:precision:)` and
  `backend(model:)` serve an adapted decoder.

#### The siggraph17 colorizer follows color hints, and RIFE v4 interpolates at any timestep

- `NFKMLXSiggraphColorizer`'s backend reads a hint image under `hintKey` and a grayscale mask under
  `hintMaskKey`. The hint's colors guide the result where the mask is white, and a hint with no mask
  applies everywhere. Without either, the backend colorizes automatically, as before.
- `NFKMLXRIFEv4`'s backend reads an `NSNumber` under `timestepKey` (`NFKMLXParameterTimestep`) that
  places the frame between the two inputs, from 0 to 1. Without it, the backend interpolates the
  midpoint, as before.
- `NFKMLXTensorBackend` takes a request-aware forward,
  `init(identifier:isReady:configuration:forwardParameterKeys:requestForward:)`, and reports those keys
  as its `supportedParameterKeys`.

#### The Wan and LTX-Video pipelines build from their stages or a release directory

- `NFKMLXWanPipeline.pipeline(directoryURL:)` and `NFKMLXLTXPipeline.pipeline(directoryURL:)` read a
  diffusers release's transformer and autoencoder (and Wan's scheduler) without its text encoder, which
  the caller runs. `NFKMLXLTXPipeline(transformer:vae:scalingFactor:schedule:)` is public.
- `NFKMLXWanTransformerNet` and `NFKMLXWanVideoVAENet` gain `configuration(fromHuggingFace:)` and
  `loadWeights(into:fromDirectory:precision:)`. `NFKMLXLTXTransformerNet` and `NFKMLXLTXVideoVAENet` are
  public, and `NFKMLXLTXTransformer` and `NFKMLXLTXVideoVAE` gain public `makeNet`, `loadWeights`, and
  `configuration(fromHuggingFace:)`.

#### Qwen4-Exp, the Qwen3.5 hybrid, SANA, SD3 conditioning, the FastSpeech2 voice, and Wan Animate are public

- `NFKMLXQwen4Exp.backend(directoryURL:)` and `NFKMLXHybridLanguage.backend(directoryURL:)` (both
  `backendWithDirectoryURL:error:`, with download and asynchronous forms, registered as `qwen4-exp`
  and `qwen3.5`) build text backends from a release directory. Each returns an `NFKMLXDecoderBackend`, a
  prefill-only backend that renders a message list through the release's chat template and stops at
  the ids `generation_config.json` names. `network(directoryURL:)` on either type returns the decoder
  alone, and its forward is public. `NFKMLXQwen4Exp.backend(directoryURL:precision:residency:)`, which
  returned the decoder, is now `network(directoryURL:precision:residency:)`.
- `NFKMLXSANAPipeline.pipeline(directoryURL:)` reads a diffusers SANA release, and
  `init(transformer:vae:)` chains stages a caller built. `NFKMLXSANATransformerNet` gains
  `configuration(fromHuggingFace:)`, which refuses the parts the port does not carry, and
  `loadWeights(into:fromDirectory:)`.
- `NFKMLXSD3Generator.promptEmbeddings(for:)` returns the joint text sequence and pooled projection a
  release's text stage produces, which `NFKMLXSD3ControlNetPipeline` takes.
  `NFKMLXStableDiffusionModels.vaeConfiguration(fromHuggingFace:)` is public.
- `NFKMLXVoice(acoustic:vocoder:vocabulary:)` composes a voice from `NFKMLXFastSpeech2.makeNet()` and
  `NFKMLXHiFiGAN.makeNet()`, each filled by its type's public `loadWeights`; `NFKMLXHiFiGANNet` is public.
- `NFKMLXWanAnimate.loadWeights(into:fromDirectory:precision:)` loads the released transformer.

#### `registerAll` registers the speech-LLM and state-space models

- `NFKMLXReferenceModels.registerAll` calls the `register()` of Canary (`canary-1b-v2`), Voxtral
  (`voxtral-mini-3b`), Granite Speech (`granite-speech-3.3-2b`), Phi-4-multimodal (`phi-4-multimodal`),
  Codestral-Mamba (`codestral-mamba`), Granite 4.0-H (`granite-4.0-h`), and Nemotron Nano 2
  (`nemotron-nano-2`), so an Objective-C caller builds each by name from a release directory.
- `NFKMLXParakeet.register()` registers `parakeet-tdt` over an unpacked release directory or the
  release's `.nemo` archive, and `registerAll` calls it.

#### A translator's network factory reads the release's geometry

- `NFKMLXMarian`, `NFKMLXM2M100`, and `NFKMLXMADLAD` `network(directoryURL:configuration:)` build a
  release directory at the geometry its `config.json` declares. The configuration defaults to nil, and
  the tiny test geometry applies only to a network built without a directory. Before, a release
  directory loaded into the test geometry unless the caller passed the release's configuration.

#### Every mixture of experts pages its routed experts

- `NFKMLXResidency.paged` leaves a mixture's routed experts in the release and reads each as the
  router reaches it, through a bounded cache of recently used experts. Every other tensor loads as
  before. A paged model computes the resident model's logits exactly, which a test holds for every
  layout the loaders read and on the released gpt-oss-20b (max abs difference 0.0, 9.5 GiB of MXFP4
  experts left in the release).
- One plan chooses staging and paging together. `.automatic` holds a model resident where it fits,
  pages where its largest stage is known not to fit whole and has experts to page, and stages
  otherwise. A machine that reports no budget is never paged.
- `NFKMLXExpertStore` is the store every paged mixture reads: experts filed by layer and index, held in
  memory or as byte ranges of the mapped release, with an LRU cache whose `cacheByteBudget` can change
  between requests. `materializeCount`, `cacheHitCount`, `heldBytes`, `mappedBytes` and `cachedBytes`
  report what it did. The store is an Objective-C class, reached through the language and Gemma
  backends' `expertStore`, so an Objective-C caller sets the budget and reads the counters too.
  `NFKMLXDeepSeekExpertStore` keeps its API and files its experts there.
- A paged request reads its missed experts in one batch: each mapped byte range is hinted to the
  kernel ahead of the read, copied once into its array, and the batch is evaluated together. An
  uncached call on a 64-expert bf16 bench layer takes 20 ms instead of 426 ms (about 20 GB/s of
  experts against 0.95 GB/s); a cached call is unchanged at 9 ms.
- The language family takes a residency: `NFKMLXLanguage.backend(directoryURL:residency:)`
  (`backendWithDirectoryURL:residency:error:`) and the download and async `residency:` forms, reading
  Qwen2-MoE, Qwen3-MoE, Mixtral, gpt-oss at bf16 or as its released MXFP4 blocks, and a quantized
  checkpoint this package saved. `NFKMLXLanguageBackend.pagesExperts` and `expertStore` report it.
  Under the default `.automatic`, a mixture too large for the working set now pages where it was
  refused before.
- The Gemma 4 26B-A4B mixture (`gemmaBackendWithDirectoryURL:residency:error:` and the download
  forms, `NFKMLXGemmaBackend.pagesExperts`), the Qwen3-VL 30B-A3B decoder
  (`NFKMLXQwen3VL.decoder(directoryURL:precision:residency:)`, its fused experts split per expert), Qwen4-Exp (`NFKMLXQwen4Exp.backend(directoryURL:precision:residency:)`)
  and Granite 4.0-H's mixture sizes (`NFKMLXGraniteHybrid.loadWeights(into:fromDirectory:precision:residency:)`)
  page the same way.
- DeepSeek loads under an `NFKMLXResidency`: `NFKMLXDeepSeek.backend(directoryURL:residency:)`,
  `deepSeekBackendWithDirectoryURL:residency:error:`, and `NFKMLXDeepSeekLoadOptions.residency`. The
  default `.automatic` loads resident where the decoded weights fit, holds the experts stored and maps
  the n-gram tables where that fits, and maps every paged group otherwise, with the plan's expert cache;
  `backend(directoryURL:)` and `deepSeekBackendWithDirectoryURL:error:` had refused a release larger than
  the machine. The explicit `paging:` presets remain.

#### Qwen3-VL retrieval embeds text and images in one space

- `NFKMLXQwen3VLEmbedder` and `NFKMLXQwen3VLReranker` put the Qwen3-VL retrieval releases on the
  embedding and rerank surface: one backbone, an image or a text or both, pooled at the last position.
  The pooled position is set by the release's `tokenizer.json`, not by any configuration — the
  embedder's template post-processor appends `<|endoftext|>` to every encoding and that appended token
  is what carries the embedding, while the reranker ships no such post-processor and pools elsewhere.
  Both fine-tune on device: a multiple-negatives objective for the embedder, binary cross-entropy for
  the reranker, each measured against sentence-transformers' own loss.

#### Qwen-Image 2.1 runs end to end

- `NFKMLXQwenImage` runs Qwen-Image 2.1 end to end — the block-causal DiT, the autoencoder (the Wan 2.2
  residual VAE specialized to one frame), the release's flow schedule, and `NFKMLXQwenImagePipeline`
  chaining them with the Qwen3-VL text encoder this package already carries. The weights are
  research-licensed, which is the constraint on shipping it in a product.

#### FLUX.2 runs end to end, edits, and inpaints

- `NFKMLXFlux2TransformerNet` runs the FLUX.2 transformer (`Flux2Transformer2DModel`). It keeps
  FLUX.1's two block kinds and moves the modulation onto the model: three heads are evaluated once
  from the timestep embedding and every block of a kind reads the same vector, so the checkpoint
  carries three modulation tensors where FLUX.1 carries one per block. The feed-forward is a SwiGLU
  behind one fused projection, the single-stream block fuses its attention and MLP into one projection
  each way, the rotary runs over four axes at theta 2000, and the text ids number their tokens rather
  than sitting at zero. Velocity cosine 0.9999999999999934 against diffusers on the first numeric run.
  The released FLUX.2 [klein] 4B is held to the module by shape (169 tensors, none missing, mismatched
  or unaccounted); it is the one FLUX.2 release that is not gated, so the inventory is Black Forest
  Labs' own rather than a mirror's. FLUX.2 [dev] is gated, and its published parameter total pins the
  geometry in the headers' place: the declared 32B configuration sums to 32,223,281,152 parameters,
  the release's own figure to the tensor. FLUX.2 [klein] 9B gets no preset, because its total leaves
  the split between double and single blocks open — a double block costs exactly two single blocks, so
  seventeen splits reach the same number. The autoencoder, the text front end and the pipeline are the
  remaining stages.
- `NFKMLXFlux2Configuration.klein9B` is the FLUX.2 [klein] 9B geometry: 8 double blocks and 24 single
  blocks, 32 heads, a 12288-wide text sequence, no guidance embedding. The split is read from
  `FLUX.2-klein-base-9B`'s `transformer/config.json`, which is the reachable 9B release and whose own
  `_name_or_path` is the klein-9b conversion. That split is the one thing the 9,078,581,248 parameter
  total cannot pin, because a double block costs exactly two single blocks and seventeen splits reach
  the same number, which is why the preset was withheld until a 9B release opened. Held to the
  released headers by shape: 233 tensors consumed, none missing, mismatched or unaccounted. The
  weights themselves are still unread; klein 9B and `klein-9b-kv` remain gated.
- `NFKMLXFlux2` runs FLUX.2 [klein] text-to-image end to end, a prompt string in and an image out.
  Four stages are measured separately against diffusers and chained by `NFKMLXFlux2Pipeline`. The
  autoencoder is the one the Stable Diffusion family already uses, at 32 latent channels;
  `NFKMLXFlux2LatentCodec` carries what FLUX.2 puts between it and the transformer, a 2×2 patch folded
  into the channel axis and a BatchNorm's running statistics in place of the scalar scale and shift
  every earlier release ships. The conditioning is three intermediate layers of a Qwen3 concatenated
  per token, encoded over a right-padded sequence whose attention mask is load-bearing: the pad
  positions' own states reach the transformer, and dropping the mask moves the conditioning by 7e-4.
  The prompt runs through the release's own chat template rather than a reimplementation of it,
  because at `enable_thinking=False` a Qwen3 template appends an empty think block that a bare prompt
  would miss. The sigma schedule uses FLUX.2's empirical shift, which depends on the step count as
  well as the sequence length and replaces the `base_shift` and `max_shift` the released scheduler
  config still carries. Measured: velocity 0.9999999999999934, decode 0.9999999999998801,
  conditioning 1.0000000000000013, prompt text and ids exact, sigmas within 1e-5 across both branches
  of the empirical fit. FLUX.2 [dev] is gated, so the end-to-end path is [klein]'s.
- FLUX.2 [klein] base 9B is measured on its released weights: velocity 0.99784 at the released bfloat16.
  Float32 does not fit whole (36 GB), so the release is also cut to its first two double and two single
  blocks, which keeps everything the 9B geometry adds, and measured at float32: 0.9999999999994. On
  that cut this port's bfloat16 is closer to the reference's float32 (0.99999931) than the reference's
  own bfloat16 is (0.99999024), so the whole-depth figure reads as bfloat16 accumulation over 32 blocks.
- FLUX.2 [klein] 9B KV's reference cache: `NFKMLXFlux2TransformerNet.extractingReferences`, a cached
  step through `callAsFunction(…referenceCache:)`, `NFKMLXFlux2ReferenceCache`,
  `NFKMLXFlux2Pipeline.generateCachingReferences`, and `NFKMLXFlux2.cachesReferences` at the facade.
  On the first step the reference tokens lead the image stream, take the modulation of timestep 0,
  attend only to one another, and have their post-rotary keys and values cached per layer; every later
  step runs the generated tokens alone against that cache. The release's transformer is the base 9B's
  to the tensor and its files do not mark it, so the caller sets `cachesReferences`. Measured against the
  reference transformer under its own KV processors and its own `Flux2KleinKVPipeline.__call__`:
  extracting 0.9999999999998865, cached 0.9999999999999287, the 4-step image 0.9999999999999968, with
  ordinary reference conditioning at 0.9119 on the same tokens, a separation the test asserts. The
  release's headers are read by `.klein9B`, 233 tensors. On the released `FLUX.2-klein-9b-kv` weights at
  bfloat16, whole: extracting 0.99946, cached 0.99972, with ordinary conditioning at 0.93298. Cut to
  two double and two single blocks at float32: extracting and cached both 0.9999999999994, with
  ordinary conditioning at 0.99984, and the reference's own bfloat16 against its float32 at 0.999989
  extracting and 0.999991 cached.
- FLUX.2 [klein] 9B's text encoder (a Qwen3-8B) is measured on its released weights from the prompt
  string: conditioning 0.99998016 and 0.99997714 on two prompts at the released bfloat16, whole, and
  0.9999999999965 and 0.9999999999971 at float32 on the encoder cut to the 28 layers the conditioning
  reads. The reference's own bfloat16 agrees with its float32 to 0.99993.
- FLUX.2 inpainting: `NFKMLXFlux2Pipeline.inpaint`, `NFKMLXFlux2.inpaint(prompt:image:mask:…)`, and
  `inpaintImage:mask:prompt:negativePrompt:strength:seed:error:` from Objective-C. The source image is
  both the first reference, at time coordinate 10, and the starting point: the loop starts
  `strength` of the way into the schedule from the image noised to that sigma, and after every step
  the kept region is overwritten with the image noised to the next sigma, using the noise drawn at the
  start. The mask is binarized at one half and resampled bilinearly to the packed grid. `strength` is
  a `Double`: at the reference pipeline's defaults of 50 steps and 0.8, a single-precision strength
  starts at step 9 where the reference starts at 10. Measured against the reference's own
  `Flux2KleinInpaintPipeline.__call__` at those defaults: 0.9999999999999998 unguided and
  1.0000000000000007 guided, over 40 steps, with the packed mask exact.
- FLUX.2 guidance follows the reference pipelines' rule: a release guides where `guidance > 1` and it
  is not step distilled, against an empty negative prompt when none is given. `NFKMLXFlux2.isDistilled`
  is read from the release's `model_index.json`. The facade had guided only when given a negative
  prompt, so a base release generated unguided by default, and a negative prompt switched guidance on
  for the distilled klein 4B, which the reference never guides.
- Objective-C reaches FLUX.2 editing through
  `imageForPrompt:negativePrompt:references:width:height:seed:error:`, whose references are an
  `NSArray` of `CGImage` or `MTLTexture`.
- FLUX.2 [klein] 4B is measured on its released weights at every stage, where every earlier FLUX.2
  figure came from a tiny random configuration. The transformer's velocity is 0.99999999990117 at
  float32 and 0.99892858 at the released bfloat16; the reference's own bfloat16 output agrees with its
  own float32 output only to 0.99919, so the bfloat16 figure is the architecture's precision floor and
  the float32 run is what rules out a defect. The autoencoder and latent codec decode at
  0.9999999999887 through the loaders the pipeline uses. The prompt path runs from the prompt string
  through `NFKMLXFlux2.encode(prompt:)` to a conditioning at 0.99999999995, with token ids exact,
  against the reference pipeline's own `_get_qwen3_prompt_embeds`.

#### A staged model holds its stages by a residency

- `NFKMLXResidency` is how a model built from stages that run in turn holds them: `.automatic` holds
  every stage between runs where they fit the machine's working set together and stages them where
  they do not, `.staged` loads each for its turn and releases it after, and `.resident` holds them and
  fails where they cannot fit. The budget is 0.85 of Metal's recommended working set with a 4 GiB
  reserve; a machine that reports no budget is staged rather than risked. Two models take it.
  - `NFKMLXFlux2` (`flux2WithDirectoryURL:residency:error:` and the download factories' `residency:`
    forms). A staged release loads the text encoder, encodes, releases it, and loads the transformer,
    for every image; nothing changes in what either computes. FLUX.2 [klein] 9B (a 15.3 GB encoder
    and a 17 GB transformer) runs staged on a 32 GB machine, where it was refused before. Klein 4B
    stays resident with its encoder at the stored bfloat16, diffusers' default, where it used to hold
    a float32 encoder beside the transformer beyond that budget; `.staged` keeps a float32 encoder.
    `holdsStagesResident` and `encodesInFloat32` report the placement.
  - MiniMax Music 3 (`backendWithDirectoryURL:residency:error:`, the download factories' `residency:`
    forms, and `NFKMLXMusicBackend.residency`). Its automatic decision is unchanged; `.staged` and
    `.resident` are new. A staged and a resident backend over the quantized release write the same WAV
    to the byte.

#### Mistral-Small 3 has a decoder geometry

- `NFKMLXLanguageConfiguration.mistralSmall3` is the Mistral-Small 3.1/3.2 24B decoder, the text front
  end FLUX.2 [dev] conditions on: 5120 over 40 layers of 32 heads and 8 key/value heads, feed-forward
  32768, untied, rope base 1e9. Its head width is stated rather than implied — 5120 over 32 heads
  divides to 160 while the release sets `head_dim` 128 — so the attention projections are narrower
  than the residual, which a reader that infers the head width gets wrong. The release is
  multimodal, so `configuration(fromHuggingFace:)` now unwraps `text_config` before the causal-model
  guard reads `architectures`, which names the wrapper `Mistral3ForConditionalGeneration`; every
  Gemma and DeepSeek reader here already used that idiom. Held to the released headers by shape: 363
  decoder tensors consumed, none missing, mismatched or unaccounted, with the 218-tensor vision tower
  and its connector named as dropped. `NFKMLXFlux2TextEncoder` drives it at [dev]'s own layer
  spacing, 10, 20 and 30 of 40, derived from `jointAttentionDim / hiddenSize` rather than written
  down. Conditioning cosine 1.0 against transformers' `MistralForCausalLM`, every hidden state at or
  above 0.9999999999999976. The 24 billion parameters are 48 GB at the released bfloat16, above what
  a 32 GB machine holds, so the numeric half runs a small configuration of the same shape.

#### The Stable Diffusion autoencoder normalizes at its own epsilon

- The Stable Diffusion autoencoder's resnets normalized at the UNet's epsilon of 1e-5 where diffusers
  builds every autoencoder block at 1e-6. Five shipped models decode through that block. The error is
  relative, so it hid at the released 512-channel widths and showed at a tiny FLUX.2 configuration;
  the epsilon is now the caller's, the UNet keeps 1e-5, and the FLUX.1, SD 1.5 and upscaler
  autoencoder rows in `Docs/model-parity.md` moved because they had been recording the bug.

#### LTX-2's audio-video transformer runs

- `NFKMLXLTX2TransformerNet` runs the LTX-2 audio-video transformer
  (`LTX2VideoTransformer3DModel`), where one transformer denoises a video latent and an audio latent
  together so a generated clip carries its own sound. Six attentions a block: video and audio
  self-attention, each stream over its own text, and the two cross-modal directions, both of which run
  at the audio head geometry whichever way they point. Every attention normalizes its query and key
  across the whole projected width before the heads split, and scales each head by twice the sigmoid
  of a per-head logit. The rotary halves each head into a real and an imaginary block and positions a
  token by the midpoint of the interval its patch covers, in seconds on the frame axis. Video velocity
  0.9999999999996182 and audio 0.9999999999999584 against diffusers on the first numeric run, and
  4186 released tensors matched by shape. Every LTX-2.5 repository is gated, so the shape check runs
  against LTX-2.3, the same class; LTX-2.5's three declared differences are switches rather than
  shapes, and both arrangements are measured, so the arithmetic of each switch is verified even where
  which switch the release sets cannot be read. Reading a release that turns the text
  cross-attention's modulation off is refused rather than mis-built: that arrangement carries six
  modulation parameters instead of nine, and a module built for nine would read the wrong slices of a
  vector that still loaded.

#### Qwen4-Exp runs, the architecture Qwen3.8-Flash-Next releases

- `NFKMLXQwen4Exp` runs the Qwen4-Exp decoder, which Qwen3.8-Flash-Next is the released 180B instance
  of. Four mechanisms nothing else here uses: hyper-connections carrying the residual stream four
  times over in place of a block's pre-normalization, a per-layer embedding over hashed n-grams whose
  every head has its own prime vocabulary, a query-sparse-attention indexer that pools blocks of keys
  and keeps the best of them for each query, and 512 experts with a shared expert beside them. The
  release is 360 GB, so the arithmetic is measured at a small configuration and the 180B is held to
  the module by shape.

#### Granite Speech, Voxtral, Canary, and Phi-4-multimodal read speech into a decoder

- `NFKMLXGraniteSpeech`, `NFKMLXVoxtral`, `NFKMLXCanary`, and `NFKMLXPhi4MM` port Granite Speech 3.3-2b,
  Voxtral-Mini 3B, Canary-1B-v2, and Phi-4-multimodal. Each loads a release directory
  (`graniteSpeechBackendWithDirectoryURL:error:`, `voxtralBackendWithDirectoryURL:error:`,
  `backendWithDirectoryURL:error:`) and has a repository download form with its
  `completionHandler:` peer. The measured figures are in `Docs/model-parity.md`.

#### Basic Pitch, hFT-Transformer, MuScriptor, All-In-One, Mimi, and Chronos-Bolt

- `NFKMLXBasicPitch`, `NFKMLXHFTTransformer`, and `NFKMLXMuScriptor` transcribe audio to an
  `NFKMIDISequence`. `NFKMLXAllInOne` reports beats, downbeats, tempo, and sections.
- `NFKMLXMimi` is the Mimi codec, and `NFKMLXChronos` forecasts with Chronos-Bolt
  (`chronosWithWeightsURL:error:`). The measured figures are in `Docs/model-parity.md`.

#### Pixtral, SAM 3, and RF-DETR segmentation

- `NFKMLXPixtral` (`modelWithDirectoryURL:error:`), `NFKMLXSAM3`, and `NFKMLXRFDetrSegmentation`
  (`backendWithVariant:weightsURL:labels:error:`) ship at the parity recorded in
  `Docs/model-parity.md`. SAM 3's detector recipe is `NFKMLXSAM3.fineTune`.

#### Codestral-Mamba, Granite 4.0-H, and Nemotron-H add state-space decoders

- `NFKMLXMamba` and `NFKMLXMambaBackend` (`mambaBackendWithDirectoryURL:error:`) port Codestral-Mamba.
  `NFKMLXGraniteHybrid` and `NFKMLXGraniteBackend` (`graniteBackendWithDirectoryURL:error:`) port
  Granite 4.0-H. `NFKMLXNemotronH` and `NFKMLXNemotronBackend`
  (`nemotronBackendWithDirectoryURL:error:`) port Nemotron-H. The measured figures are in
  `Docs/model-parity.md`.

#### Every directory model downloads by repository

- Every model that loads a release directory gains a `…WithRepo:revision:cacheDirectoryURL:error:`
  factory and its `completionHandler:` peer. A gated repository reads `NFKHFHub.defaultAccessToken`.

#### FLUX.1 stages

- `NFKMLXFlux` holds its release as `NFKMLXResidency` says (`fluxWithDirectoryURL:residency:error:` and
  the download and async `residency:` forms). A staged release loads CLIP-L and T5-XXL, encodes,
  releases them, and loads the transformer and the autoencoder, for every image, so a machine that
  cannot hold the 43 GB together runs it. `holdsStagesResident` reports the placement.
- `image(forPrompt:width:height:seed:)` and `encode(prompt:)` now throw, since a staged image loads its
  stages.

#### Qwen-Image, Z-Image, Stable Diffusion 3, LTX-Video and Wan run end to end, staged

- `NFKMLXQwenImageGenerator`, `NFKMLXLTXVideoGenerator` and `NFKMLXWanVideoGenerator` (`@objc`) assemble
  a model from its diffusers release directory (`generatorWithDirectoryURL:residency:error:`) or download
  it (`generatorWithRepo:revision:cacheDirectoryURL:residency:error:` and the async form). Each holds its
  text encoder and its transformer and autoencoder as `NFKMLXResidency` says, so `.automatic` stages a
  release that does not fit whole. `holdsStagesResident` reports the placement.
- Qwen-Image 2.1 (`Qwen/Qwen-Image-2.1`) returns an RGBA image, the four channels its autoencoder
  decodes. On a 32 GB machine it runs staged: a 256×256 image at 4 steps took 29 s end to end on the
  released weights.
- LTX-Video 0.9.0 (`Lightricks/LTX-Video`) pads the prompt to 128 T5 tokens and masks the padding out
  of the transformer's cross-attention (`textMask:`, new), runs the pipeline's own
  `linspace(1, 1 / steps)` ramp (`NFKMLXFlowMatchConfiguration.ltxVideoPipeline`, new), scales the
  rotary by `(8 / frameRate, 32, 32)`, and denormalizes the latents by the autoencoder's stored
  statistics before the decode. Measured against diffusers' `LTXPipeline` at a tiny geometry: prompt
  features 0.99999999999999, final latents 0.9999999999986, video 0.9999999999989. A 0.9.1 or later
  autoencoder conditions its decode on a timestep, which is not ported; its config is refused.
- Wan 2.1 T2V and Wan 2.2 TI2V-5B gained release loaders for the transformer, the autoencoder (its
  latent statistics and geometry read from `vae/config.json`) and umT5. The prompt is cleaned, padded
  to 512, encoded through umT5 WITH its attention mask (`NFKMLXT5EncoderNet` takes `mask:`, new), cut
  at its length and zero-padded; the UniPC flow shift comes from `scheduler/scheduler_config.json`.
  Measured against diffusers' `WanPipeline`: prompt features 0.9999999999999956, final latents
  0.9999999999993 (and against Wan 2.2's per-token timestep form), video 0.99999999999999. The
  release's umT5 tokenizer reproduces the reference's ids on 9 of 9 prompts across several scripts. Every
  tensor of the released Wan 2.1 1.3B and Wan 2.2 5B transformer, autoencoder and umT5, and of
  LTX-Video's transformer and autoencoder, is held to its loader by shape.
- `NFKMLXZImageGenerator` (`@objc`) assembles Z-Image-Turbo and Z-Image from their diffusers release
  directories, with the same factories and staging. The prompt runs through the Qwen3 chat template with
  thinking enabled and is read at Qwen3-4B's penultimate hidden state; the transformer's geometry comes
  from `transformer/config.json`, and the Turbo release's float32 transformer loads at bfloat16. The
  defaults are Turbo's published 9 steps and guidance 0. Measured against diffusers' `ZImagePipeline`:
  prompt features 0.9999999999999989, final latents 0.9999999999973 (unguided 0.9999999999975), image
  0.9999999999999971.
- `NFKMLXSD3Generator` (`@objc`) assembles SD3 Medium and SD3.5 Medium and Large from their diffusers
  release directories, with the same factories and staging. The text stage is CLIP-L and OpenCLIP bigG
  read at their penultimate states with their pooled projections, and T5-XXL at float32 where it fits
  alone and at bfloat16 otherwise; a release without T5 conditions on zeros, as the reference does. The
  transformer loads at bfloat16. Measured against diffusers' `StableDiffusion3Pipeline`: joint sequence
  0.99999999999993, pooled projection 0.99999999999999, final latents 0.9999999998 (unguided
  0.99999999998), image 0.9999999999999. `NFKMLXSD3Pipeline` gained
  `denoise(_:promptEmbeds:pooled:negativeEmbeds:negativePooled:steps:guidance:)` and `decode(_:)`, guides
  only above a guidance of 1, and runs its transformer in the transformer's parameter type. The
  autoencoder and CLIP config readers it uses read any diffusers `AutoencoderKL` and `CLIPTextConfig`.
- The residency plan chooses precision as well as placement. A stage may declare a wider precision
  (`NFKMLXStageFootprint.widenedBytes`, such as a float32 text encoder stored at bfloat16); a resident
  placement takes it where the total still fits, and a staged one where the stage fits alone. FLUX.2's
  planner is now the shared one with its encoder declared that way, and Wan's umT5 and SD3's T5-XXL
  choose float32 by the same rule. Wan's umT5 had taken float32 wherever it fit alone, even beside a
  resident transformer that it then pushed into staging.
- `NFKMLXFlowMatchConfiguration.zImage` is now the base release's schedule (a static shift of 6 over a
  ramp to sigma 0, `rampEndsAtZero`, new) and `.zImageTurbo` (new) Turbo's (a static shift of 3); the
  resolution-dependent shift it carried before is not what either release's scheduler config states. A
  step onto the same sigma is skipped, so nine Turbo steps evaluate the transformer eight times.
  `NFKMLXZImagePipeline` gained `denoise(_:promptEmbeds:negativeEmbeds:steps:guidance:)` and `decode(_:)`,
  guides only above a guidance of 1 as the reference does, and runs its transformer in the transformer's
  parameter type.
- A float32 release held at a 16-bit type converts a group of tensors at a time as it is read, so the
  stored copy never sits whole beside the converted one (umT5-XXL in Wan, Z-Image-Turbo's transformer).
- `NFKMLXLTXPipeline` and `NFKMLXWanPipeline` split into `denoise` and `decode`. `NFKMLXLTXPipeline` no
  longer holds the text encoder, and `NFKMLXWanPipeline`'s `latentsStd` is the release's standard
  deviation, multiplied in as the reference does.

#### DeepSeek V4.1 Flash runs at reference parity

- `NFKMLXDeepSeek` runs DeepSeek V4.1 Flash (`DeepseekV41ForCausalLM`, MIT, 763B) at reference
  parity: logit cosine 0.9999999991704168 against the release's own `inference/model.py`, which
  `run_reference.py deepseek_v41` stands up on the CPU behind a substitute `kernel` module. The
  release is 510 GB, so the arithmetic is measured at a small configuration and the 763B is held to
  the checkpoint's own safetensors headers — 48,496 declared parameters and 47,589 block scales,
  summing to the 96,085 tensors its index holds, with none missing, none mismatched, none
  unaccounted and none named as out of scope. Nine differences from V4 are implemented and measured:
  four layers own a compressor and every other compressed layer reads what they publish, a
  compressor that pools one position per group is a plain projection with no gate, the indexer takes
  its keys from that compressor's latent, candidate block selection filters the compressed positions
  before the indexer ranks within them, the copies collapse without a learned head, two layers carry
  an n-gram memory of 384 million rows, the hyper-connection read weight is pipelined across
  sub-blocks, the query heads are not normalized again after their projection, and a compressed
  layer builds its whole rotary at the compressed base. Three of those are invisible in the shapes
  and only the oracle finds them.
  The n-gram memory's addressing is derived rather than read, in both halves. Each bucket count is
  the next unused prime above a floor, which reproduces the released 384,006,168 and 384,016,682 row
  counts exactly; each hash multiplier comes from NumPy's own generator seeded by the layer id,
  which `NFKDeepSeekNumPyGenerator` reproduces down to `SeedSequence`'s entropy mixing and Lemire's
  bounded draw; and the collapsed id space every multiplier is derived from comes from
  `NFKMLXDeepSeek.compressedTokens(fromTokenizerJSON:in:)`, which runs the reference's normalizer
  chain over a release's own `tokenizer.json` and reproduces its partition exactly — 129,280 ids to
  99,092 buckets, with no id grouped differently. The size is checked against what the release
  states, so a collapse that drifts is a load-time error instead of a forward pass reading the wrong
  rows.
- `NFKMLXDeepSeekVisionNet` and `NFKMLXDeepSeekAligner` run DeepSeek V4.1's image tower, at
  reference parity against the release's own `vision.py` (patch features 0.9999999999999925,
  aligned tokens 0.9999999999999974). A patch enters as raw pixels, so the patch embedding is a
  Linear over the flattened patch; each 3x3 block of patches pools into one text token, with the
  grid padded up to whole blocks; and the three learned span delimiters live in the decoder's width,
  which is why the release stores them beside the tower rather than inside it.
- `NFKMLXDeepSeekDraftStack` runs DeepSeek V4.1's DSpark speculative-decoding stack, loop included.
  One call proposes a block of tokens after a committed one, reading what the decoder already
  computed rather than running it again. Against the release's own code the drafted block is exact
  token for token, with the draft attention at 0.9999999999999438 and 0.999999999998557 across its
  two stages, the draft logits at 0.9999999999967738 and the confidence at 0.9999999999998043. A
  drafted position attends to the whole drafted block including the positions after it — the block
  is one parallel proposal, and the order among its tokens is imposed afterwards by a Markov head
  that biases each position by the token chosen for the one before it.

#### DeepSeek V4.1 generates

- `NFKMLXDeepSeekCache` carries what a decode step cannot recompute: each layer's sliding window,
  the compressed key-value its four source layers publish, the index keys those sources publish, the
  partial group a compressor has pooled but not emitted, and the n-gram memory's id history. All of
  them are indexed by absolute position, which is what makes a step equal to the same position
  inside a longer prefill. `NFKMLXDeepSeekNet.generate(prompt:options:onToken:)` runs the prompt as
  one chunk and each token as a chunk of one.
- `NFKMLXDeepSeekBackend` (`@objc`) answers `NFKInputPrompt` and `NFKInputMessages` with
  `NFKOutputText`, honoring temperature, top-p, max-tokens, seed, a JSON schema, and the release's
  own chat template. A context window, a quantized key-value cache and speculative verification are
  deliberately absent: the first two would be a second policy over state this architecture already
  bounds, and the third would mean rolling all five buffers back.
- `NFKMLXDeepSeek.backend(directoryURL:)` (`@objc` `deepSeekBackendWithDirectoryURL:error:`) builds
  from a release directory, reading its `config.json` and `tokenizer.json`, deriving the collapsed
  token map the n-gram memory addresses through, and decoding the weights a shard at a time. A
  machine that cannot hold the decoded weights is told so, with the shortfall, before any are read:
  the released 763B decodes to 1.39 TiB of bf16 parameters.
- `NFKMLXDeepSeekExpertStore` and `backend(directoryURL:paging:options:)`
  (`@objc` `deepSeekPagedBackendWithDirectoryURL:expertCacheBytes:error:`) hold the routed experts in
  the form the release stores them and decode one as the router reaches it, which takes the fit
  figure from 1423.0 GiB of bf16 parameters to 679.4 GiB. A paged mixture groups a chunk's tokens by the
  expert they route to, so an expert decodes once for the chunk, and applies it one token at a time,
  so a paged decoder produces the same logits as a resident one rather than close ones. Paging the
  n-gram tables as well takes it to 502.0 GiB.
- `NFKMLXDeepSeekPaging.mapsNgramTables` / `.mapsRoutedExperts` leave a group in the release and copy
  out the bytes a step reads, so its resident cost becomes the page cache. Measured on V4.1 Flash,
  what the decoder allocates goes 1396.4 GiB resident, 475.5 held stored, 286.6 with the tables
  mapped, and 17.7 GiB with every group mapped. A mapped decoder produces the same logits as a held
  one: the mapping never becomes an `MLXArray`, so the same bytes reach the same dequantizer.
- `NFKMLXDeepSeekNet.generate(prompt:draft:options:report:onToken:)` verifies a DSpark block at
  decode: the draft stack proposes `dsparkBlockSize` tokens, the decoder scores the block in one
  pass, and the leading proposals matching its own argmax are kept. A greedy speculative run is the
  greedy run token for token. `NFKMLXDeepSeekCache.Snapshot` is what makes a rejection possible —
  the sliding window is a ring and cannot be trimmed back — and it copies the compressor's parked
  group, the one buffer a step writes through rather than replaces.
- `NFKMLXDeepSeekConfiguration.quantizesActivations` (default off) rounds activations where the
  release's own `inference/model.py` rounds them: the window key-value, the compressed latent, the
  indexer's keys and queries, the draft stack's two key-values, the n-gram rows, and the input of
  every GEMM whose weight the release stores fp8 or fp4. Measured against that code with its
  quantizers running, the decoder's logits agree at 0.9999946 with the round trips and 0.99994
  without them; the one layer that differs does so at an exact tie in the reference's own top-k
  scores. Off, the decoder is the unquantized model, as before.
- A DeepSeek decoder computes in bf16, the dtype every V4 and V4.1 release declares and its own
  inference code runs in (`NFKMLXDeepSeekConfiguration.computesInBFloat16`, read from `config.json`). It holds float32
  exactly the parameters the reference's constructor holds float32, and it halves what the decoder
  holds and what a step reads for every parameter not already stored narrow: a fully mapped V4.1
  Flash decoder is 17.7 GiB, where float32 is 32.7. Measured against the release's code built in
  bf16, every stream is identical, bit for bit: every decoder layer at prefill, with and without
  `quantizesActivations`, every buffer a decode step carries, the draft stack, the image tower and
  the image router. V4 and V4 Pro, measured against their own releases' code the same way, are
  bit-exact at every layer, at prefill and at decode. `computesInFloat32:` opts out.
- V4 Pro 0813's DSpark draft stack is built, loaded from the release's own tensor names, and
  measured against its code: three stages over the decoder's experts, reading the target layers'
  outputs and collapsing through the last stage's own learned head. The release's `config.json`
  says one draft stage where its checkpoint holds three, so the stage count is read from the
  checkpoint's index. A greedy speculative run on V4 Pro is the plain run token for token.
- V4 and V4 Pro are measured against their releases' own `inference/model.py`, which reaches both
  compression ratios, the overlapping pool, the indexer and YaRN: logits 0.99999999999998 at prefill
  and every token the reference's over five decode steps. The comparison with transformers covered
  only an all-sliding configuration.
- `NFKMLXDeepSeekLoadOptions` carries every load choice to Objective-C through
  `deepSeekBackendWithDirectoryURL:options:error:`: paging (`NFKMLXDeepSeekPagingMode`), the expert
  cache, speculation, activation rounding, and the float32 opt-out.
- `NFKDeepSeekStoredTable` holds the n-gram tables as the release stores them and decodes a row as
  it is looked up, which is what their per-row scales exist for. `NFKMLXDeepSeekPaging` selects the
  groups; `.all` holds both. A paged decoder produces the same logits as a resident one.
- `NFKMLXDeepSeekNet.prefill(_:embeddings:images:cache:chunkSize:)` feeds a prompt in chunks through
  the cache, bounding the peak by the chunk rather than by the prompt, and
  `NFKMLXGenerationParameterKey.prefillChunkSize` reaches it from a request. A chunk boundary can
  land inside a ratio-2 compressor's group, which the cache's parked partial carries across.
- `NFKMLXDeepSeekImageProcessor` and `NFKMLXDeepSeekImageStack` turn a picture into the span the
  decoder reads, and `NFKMLXDeepSeekBackend` accepts `NFKInputImage` where the release carries a
  tower. The patches match the release's own `image_processor.py` exactly, including PIL's two-pass
  8-bit resample.
- Measured against the release's own `inference/model.py`: a prefill of 11 tokens then three
  single-token steps, with every carried buffer compared after each, match at 0.99999999999999 and
  0.99999999999999 at each step, every token the reference's.

#### Half precision rounds where the reference rounds

- A `.checkpoint` load of a bf16 release now places each rounding where transformers places it at
  bf16, so the port reproduces the reference's own bf16 run rather than a different bf16 answer.
  `NFKMLXReferenceRounding` holds the placements: norms computed wide and rounded once, `gelu`,
  `silu` and `softplus` rounded once, the rotary tables rounded before the three-op rotation, eager
  attention's rounded scores and probabilities, and a tensor times a non-representable scalar
  multiplied in float32. A float32 forward takes the fused path it took before, byte for byte.
- It covers the Gemma 2, 3, 3n and 4 decoders, the dense decoder that Qwen3, Llama, Mistral, Qwen3-VL
  and Granite Speech share, Granite 4.0-H, Nemotron-H's attention, and the Mamba-2 mixer that
  Codestral, Granite and Nemotron-H share. Each layer, run alone on the reference's own bf16 input,
  now reads at most 0.17 of the reference's own bf16-versus-float32 distance, and what remains is
  GEMM summation order and Metal's `tanh`. Where it was measured before the change, the first layer read 3.3 of that distance
  (Gemma 3 270M), 1.0 (Qwen3-0.6B) and 1.6 (Granite 4.0-H 1B).
- The same holds for the rest of the bf16 loads: the Qwen3.5 and Qwen3.8 hybrid decoders, Qwen4-Exp,
  the Qwen2-MoE, Qwen3-MoE, Mixtral and gpt-oss routers, Gemma 4's mixture (26B-A4B) and unified (12B)
  stacks, Granite Speech's Conformer, projector and decoder, Voxtral's Whisper encoder,
  Phi-4-multimodal's decoder and towers, the MiniMax Music 3 depth decoder, and the FLUX, FLUX.2,
  Qwen-Image and Wan transformers with the SD3, SANA and Z-Image pieces they share. New placements:
  layer, group and batch norms and biased convolutions computed in float32 and rounded once
  (`NFKLayerNorm`, `NFKGroupNorm`, `NFKBatchNorm`, `NFKConv1d`, `NFKConv2d`); torch's MATH attention
  and its default CPU flash attention, each where the reference calls it; a Swish written as
  `x * sigmoid(x)`; diffusers' float32 rotary. FLUX, FLUX.2 and the Gemma 4 mixture and unified
  stacks are bit-exact against their tiny references at bf16; every other piece reads at most 0.24 of
  the reference's own bf16-versus-float32 distance.

#### Gemma 2 loads a released directory

- `NFKMLXGemma2Net.load(directoryURL:precision:)` loads a released Gemma 2 directory, and
  `NFKMLXGemma2Configuration.configuration(fromHuggingFace:)` reads its geometry. The 2B release
  matches transformers at float32 in every hidden state, the worst at 0.99999999999838.

#### Sizes too large for float32 are measured on their first layers

- `Tools/validation-assets/truncate.py` cuts a release to its first N layers by fetching only those
  tensors, so a size too large for float32 here is measured at float32 on its first layers. Qwen3 14B
  and 32B, Gemma 3 12B and 27B, Gemma 2 27B, Nemotron-Nano 9B, and Codestral-Mamba 7B, previously held
  only by shape or at bf16, match transformers at float32 on their first four layers (every state
  0.99999999999 or closer) and at bf16 within the same bounds as the sizes that run whole.

#### Fixed

- Four presets built a different model from their release while every shape check passed:
  `NFKMLXLanguageConfiguration.mistralSmall3` normalized queries and keys, which Mistral does not;
  `NFKMLXGemmaConfiguration.e2b` made every layer sliding where the release attends globally every
  fifth layer; `.twelveB` carried the E-series shape (per-layer inputs, 20 key-value-sharing layers,
  separate values); and `NFKMLXGraniteHybridConfiguration.h1B` placed attention every sixth layer
  where the release places it at 5, 15, 25 and 35. A test now compares every preset that has a reader
  with its release's `config.json`, field by field.
- A bf16 Gemma 3n load drifted to float32 partway through the stream: the AltUp magnitude floor was a
  float32 array, which promotes. The multimodal rotary tables of the dense decoder did the same.
- A bf16 load of Voxtral, FLUX or FLUX.2 computed its activations in float32 against bf16 weights: a
  float32 table (Voxtral's computed Whisper sinusoids, FLUX's rotary tables, the sinusoidal timestep
  projections) promoted every operation after it. Each now takes the stream's type where the
  reference casts it.
- The FLUX, FLUX.2, Qwen-Image and Wan pipelines handed a bf16 transformer float32 latents and
  conditioning, so the transformer ran its activations in float32. They now run them in the
  transformer's type and take each step as diffusers does. A bf16 load's images change accordingly;
  a float32 load's do not.
- The Gemma 4 mixture router rounded its probabilities to bf16 and weighted the experts in bf16. The
  reference keeps the probabilities, their renormalization and the per-expert scale in float32, and
  rounds each weighted expert output once.
- MLXNN's `BatchNorm` at bf16 added its epsilon to the bf16 variance and took the reciprocal root
  there. Granite Speech's Conformer, whose convolution module normalizes by running statistics, now
  forms the scale and shift in float32 (`NFKBatchNorm`).
- The Mamba-2 mixer summed its convolution in bf16 at each tap, never rounded the step size, and
  rounded the scan output before the gated norm rather than after it. A Codestral load also ignored
  `residual_in_fp32`, which the release sets: the residual stream between blocks now stays float32,
  as the reference keeps it.
- A DeepSeek V4 or V4 Pro layer that compresses never attended to its compressed positions: the
  compressor and indexer ran and their output was dropped. It now attends to them, and to the
  release's sliding window, where every V4 layer previously attended to every earlier position.
  Decoding carries the ratio-4 compressor's two overlapping windows, its per-slot bias, and the
  indexer's own compressor and keys, as the release's buffers do.
- The DeepSeek rotary multiplied its channels by YaRN's attention factor, about 1.28 on every
  release, and again on the de-rotation. The releases interpolate the frequencies and rotate at unit
  magnitude.
- `NFKMLXDeepSeek.configuration(fromHuggingFace:)` left two version switches at their defaults, so a
  V4.1 release read from its directory normalized its query heads and rotated its compressed layers at
  the wrong base, unlike the `v41Flash` preset. The `v4Pro` preset carried V4 Flash's routing scale,
  output groups, index top-k and layout, and no preset carried YaRN. Every preset now equals its
  release's configuration in every field, which a test checks by reflection.
- DeepSeek V4, V4 Pro and V4.1 never mixed the residual across the hyper-connection copies. Copy j
  of the release's `hc_post` receives the sum over i of `comb[i, j]` times residual copy i; the port
  summed `comb[i, j]` times copy j, which is copy j scaled by a column sum the Sinkhorn projection
  makes 1. The oracles' copies never diverge far enough to show it, so the decoders measured
  0.9999999992 (V4.1) and 0.99999999991 (V4) end to end. A probe with independent copies now holds
  `hc_post` and `hc_pre` exact, and the decoders measure 0.99999999999998 and 0.99999999999999.
- `NFKMLXDeepSeek.dequantized(_:shapes:)` decoded a parameter against itself. It derived a block
  scale's name by replacing `.weight` with `.scale`, so any key without that substring — the
  hyper-connection weights, the n-gram memory's `q_weight` and `k_weight`, a router bias — found
  itself as its own scale and was decoded through the fp8 table against its own bytes. The name is
  now derived from the suffix, and a parameter that legitimately ends in `.scale` is told from a
  block scale by what the module declares.
- Ten fine-tuning recipes built mlx-swift's `Adam` or `AdamW` without bias correction, which PyTorch
  always applies, so their first steps were three to sixteen times the reference's. Every recipe now
  defaults to its reference's optimizer, bias-corrected, with the reference's parameter groups: no
  weight decay on the groups its configuration exempts, SegFormer's decode head at ten times the base
  rate, and SAM 2's image encoder at its own rate, decayed per trunk layer. SAM 2 and SAM 3 clip at
  0.1, SAM 3 trains at 8e-5, and SegFormer no longer clips, each as its configuration sets.
- Florence-2 captioning and OCR degenerated to a run of `<s>` under the greedy decode the backend
  used. Generation now follows the release's settings (three beams, early stopping, no repeated
  3-gram, `<s>` forced first and `</s>` at the length limit), which the shared seq2seq decoder gained.
  A request sets `NFKParameterMaxTokens` and `NFKMLXTranslationParameterKey.beamCount`; the
  process-wide `NFKMLXFlorence2.beams` is removed. Both releases match the release's own `generate`
  token for token on captioning, OCR, and detection.
- A forced token (M2M-100's target language, Florence-2's `<s>`) kept its own log-probability in a beam
  hypothesis's score. transformers scores a forced token 0, and the difference changes which
  hypothesis wins once scores are divided by length.
- The Sa2VA backend returned the whole prompt, thousands of image-context markers included, before its
  answer under `NFKOutputText`, and never stopped at the template's `<|end|>`: it matched the stop word
  as the token run the word encodes to alone, which the model's own tokens around it never reproduce.
  The answer is now the generated text alone, trimmed, and generation stops the way the reference's
  `StopWordStoppingCriteria` does, on the decoded text. An end-to-end test on Sa2VA-4B returns the
  reference's answer and a mask.
- A Sa2VA answer that ends on the release's end token (`<|im_end|>` under the qwen template, `</s>`
  under Vicuna) lost that token. The reference decodes `generate`'s output with its special tokens, and
  that output keeps the end token, so the answer now keeps it too.
- A TrOCR release with sinusoidal positions (the stage-1 releases and `trocr-large-printed`) crashed
  the loader on the `_float_tensor` placeholder fairseq stores beside the table.
- Sa2VA's own preprocessing now matches each release's code on any image, where every seam test fed the
  reference's recorded pixels. InternVL's tiles and thumbnail and every family's grounding image resize
  with PIL's bicubic on 8-bit pixels (they resized bilinearly), and the grounding image is normalized by
  the bfloat16-rounded ImageNet statistics the releases' `preprocess_image` builds. On a 640×360 picture
  every family's pixels and grounding image are exact.
- `NFKMLXQwen3VLImageProcessor` resizes as `Qwen2VLImageProcessorFast` does: torchvision's antialiased
  bicubic on the 8-bit image, whose `int16` weights round differently from PIL's (one to two levels in
  thousands of pixels). It resized through CoreGraphics. The Qwen3-VL retrieval models share it.
- On the Sa2VA Qwen3-VL releases the `[SEG]` bridge read the normalized final hidden state, where the
  releases train and infer on transformers 4.57's `hidden_states[-1]`, the last layer's output before the
  final norm (decoder seam 0.66, now 1.0000002).
- A saved Sa2VA-Qwen fine-tune reloaded with a tied head and failed to apply its trained one. The Qwen2.5-VL
  releases were refused by the decoder reader, whose `text_config.architectures` names the wrapper, and
  their prompt lacked the default system turn their chat template opens with.
- `NFKMLXSileroVADBackend` ends a span that reaches its zero-padded last chunk at the clip's end, as
  `get_speech_timestamps` does.
- A retargeted segmenter's label map encodes its own classes. `NFKMLXSegFormer`, `NFKMLXDeepLab`, and
  `NFKMLXBiSeNet` scaled the class index by the configuration's class count, which each factory builds
  at the release's, so a SegFormer retargeted to three classes and loaded through
  `backendWithWeightsURL:error:` encoded class 2 as 2/149 of white. The map now scales by the
  classifier's own width.

#### Learning-rate schedules

- `NFKMLXTrainer.train(…learningRateSchedule:)` scales every parameter group's rate by an
  `NFKMLXLearningRateSchedule` before each step. The schedules are the references' own: fvcore's
  cosine (SAM 2), mmcv's `poly` with its linear warm-up (SegFormer), SAM 3's inverse square root, and
  cosmos-predict1's linear warm-up (the Cosmos Tokenizer). A recipe running its reference optimizer
  follows its reference's schedule; a caller's own optimizer keeps its rate unless a schedule is given.

#### Every YOLO generation retargets to a consumer's own classes

- `NFKMLXYOLO.network(variant:classCount:weightsURL:)` and `NFKMLXYOLOGenerations.network(release:classCount:weightsURL:)`
  build for the consumer's class count, transfer everything shaped alike from a release, and start the
  head at ultralytics' bias priors. `fineTune` runs ultralytics 8.4.120's recipe: `v8DetectionLoss`
  with its task-aligned assigner (`NFKMLXYOLOObjective`), `E2ELoss` for v10 and YOLO26
  (`NFKMLXYOLOEndToEndObjective`), `optimizer=auto`'s AdamW and decay groups, the warm-up and linear
  schedule (`NFKMLXLearningRateSchedule.ultralytics`), clipping at 10, and `ModelEMA`. The loss, the
  end-to-end loss, and the setup each match ultralytics' own code.
- The backends read a fine-tuned checkpoint's class count. The attention blocks of v10, 11, 12, and
  YOLO26 follow the input's batch; they had assumed one image.

#### RT-DETR and RT-DETRv2 retarget to a consumer's own classes, each under its release's recipe

- `NFKMLXRTDetr.network(variant:classCount:weightsURL:)` builds for the consumer's class count with the
  contrastive-denoising queries, starts the heads at the original implementation's initialization, and
  transfers everything shaped alike from a release. `fineTune(_:variant:examples:…)` runs the original
  repository's recipe for that release (lyuwenyu/RT-DETR at 29320b6): `NFKMLXRTDetrObjective` (Hungarian
  matching, varifocal, L1, and GIoU over every decoder layer, the encoder's proposals, and the denoising
  queries), `NFKMLXRTDetrDenoisingGroup`, and the configuration file's freezing, AdamW groups, v2's
  warm-up, clipping at 0.1, and the weight average. The recipe differs by release: r18vd and r34vd train
  their whole backbone, and v1 r101vd's own groups exempt nothing from decay.
- The loss matches transformers' `RTDetrLoss` term for term; the training forward matches transformers'
  model in training mode with its random draws replayed; each release's optimizer groups match the
  original's own configuration loader. Where transformers departs from the original (its model loss
  scores the denoising queries in the final layer, and it detaches each layer's boxes from the previous
  layer's gradient), the recipe follows the original.
- `NFKMLXRTDetrNet` runs a batch of images, and the backend reads a fine-tuned checkpoint's class count.
  A released checkpoint's `denoising_class_embed` is skipped by an inference network, which has none.
- `NFKMLXModelWeightAverage` is the moving average YOLO and RT-DETR share.

#### DeepLabV3, BiSeNet, Silero VAD, and the PANNs tagger retarget to a consumer's own data

- `NFKMLXDeepLab.network(weightsURL:configuration:)` and `fineTune(_:examples:…)` retrain the ASPP head
  over the frozen backbone, or every weight, under torchvision's `references/segmentation`:
  cross-entropy over the main and auxiliary heads ignoring label 255, SGD with the auxiliary head at
  ten times the rate, and `PolynomialLR`. The network now builds the auxiliary head the release
  carries, and drops at the reference's rates while training.
- `NFKMLXBiSeNet.network(weightsURL:configuration:)` and `fineTune(_:examples:…)` follow CoinCheung's
  `train_amp.py`: `NFKMLXBiSeNetObjective` is its OHEM cross-entropy on all three heads, under SGD's four
  parameter groups and `NFKMLXLearningRateSchedule.exponentialWarmupPoly`. Both segmenters train on
  batches of two or more images, because a batch normalization after a global pool has one value per
  image to normalize.
- `NFKMLXSileroVAD.network(weightsURL:)`, `chunkTargets(speech:sampleCount:noiseWeight:configuration:)`,
  and `fineTune(_:examples:…)` retrain the decoder as snakers4's `tuning/` does, with its masked binary
  cross-entropy and Adam. The folded LSTM bias steps at twice the rate, which moves it as the
  reference's two biases move together.
- `NFKMLXAudioTagger.network(weightsURL:configuration:)`, `fineTune(_:examples:…)`, and `save(_:to:)`
  retarget the classifier over the frozen Cnn14 with PANNs' `clip_bce` and Adam with AMSGrad, while
  Cnn14's dropouts and `NFKMLXAudioTaggerSpecAugment` run. A saved file carries the release's mel
  filterbank, which a recomputed one does not equal.
- Each objective, schedule, and optimizer step is measured against its reference, the steps on the
  released weights (`run_reference.py deeplab_loss`, `deeplab_training`, `bisenet_loss`,
  `bisenet_training`, `silero_vad_training`, `audio_tagger_training`).

#### A saved checkpoint carries the arrays a model keeps off its parameters

- `NFKMLXWeights.save(_:extraArrays:to:)` writes arrays a model keeps off its parameters beside them.

#### The recipes take their references' precision, LoRA dropout, and update sizes on request

- The recipes whose references train in half precision take `precision:`, float32 by default: Cosmos
  Tokenizer, Sa2VA, V-JEPA 2, W2V-BERT, TimesFM, TrOCR, BiSeNet, and Laya.
- Sa2VA's and TimesFM's recipes take `loraDropout:`, the references' 0.05 off by default.
- TrOCR trains under fairseq's own `adam` by default, which places epsilon before the second-moment
  bias correction.
- `NFKMLXYOLO.fineTune` takes `nominalBatchSize:`, which accumulates toward 64 images an update as
  ultralytics does. It sums its batches and ramps the count through the warm-up. `steps` counts batches
  under it, and the weight average updates only on an update.
- Each recipe names its reference's update as a constant to pass to `accumulationSteps:`, among them
  `NFKMLXSa2VA.referenceAccumulationSteps`, `NFKMLXTrOCR.iamAccumulationSteps`, and
  `NFKMLXFineTune.transformersTrainerBatchSize`.

#### The MarbleNet VAD fine-tunes on a consumer's own audio, and follows NeMo 3.0

- `NFKMLXVAD.network(weightsURL:)`, `frameLabels(speech:frameCount:)`, and `fineTune(_:examples:…)` run
  the release's own training configuration: NeMo's masked per-frame cross-entropy, SGD with momentum,
  and `PolynomialHoldDecayAnnealing`, now `NFKMLXLearningRateSchedule.nemoPolynomialHoldDecay`, with
  dither, `NFKMLXVADSpecAugment`, and dropout while training. The loss matches the release on its
  logits and on the port's, and the schedule matches exactly.
- The front end and encoder follow NeMo 3.0: the transform pads with zeros, the last frame past
  `floor(samples / hop)` is zeroed, and every convolution masks its input past the valid length. The
  first record came from an older NeMo that reflected and counted one more frame; the edges of a clip
  now match the current reference.
- `NFKMLXVADBackend` builds speech spans only from the frames inside the encoder's valid length, and
  ends each span no later than the clip. The frame that the even-count padding adds scores padding
  alone, so it could open a span past the end of the audio.

#### Training resumes from optimizer state, validates in evaluation mode, computes in half precision, and accumulates by a reference's rule

- `NFKMLXTrainingCheckpoint(url:everySteps:optimizerStateURL:resumes:)` writes the optimizer's state and
  the completed-update count beside the weights, and a run given the same checkpoint with `resumes`
  continues at the next update with the schedule and the batches where they would have been. A
  weights-only resume restarted Adam's moments at zero and took several-times-too-large first steps.
- The reference optimizers are the package's own so their state can be read: `NFKMLXAdam` and
  `NFKMLXSGD` compute exactly what mlx-swift's `Adam`, `AdamW`, and `SGD` compute, and the Keras,
  RAdam, fairseq, and AMSGrad forms keep their state by parameter path (`NFKMLXResumableOptimizer`).
  A checkpoint that names a state file refuses an optimizer whose state it cannot read.
- `NFKMLXTrainer.validating(_:every:evaluate:report:observer:)` scores the model in evaluation mode
  every few updates and ends the run when `report` returns false.
- `NFKMLXTrainingPrecision` runs the passes in bfloat16, or in float16 under PyTorch `GradScaler`'s
  dynamic loss scaling, over float32 master weights. Float32 stays the default.
- `NFKMLXGradientAccumulation` groups batches into updates by a reference's own rule;
  `.ultralytics(batchSize:warmupBatches:nominalBatchSize:)` sums them and ramps the count through the
  warm-up, as YOLO's trainer does. Each `NFKMLXTrainingStep` reports whether it updated. Under an
  `NFKMLXGradientAccumulation`, `steps` counts batches and the observer sees each batch.

#### Conv-TasNet fine-tunes on a consumer's own mixtures

- `NFKMLXConvTasNet.network(weightsURL:)` and `fineTune(_:examples:…)` train every weight with asteroid
  v0.5.2's Libri2Mix recipe: `NFKMLXConvTasNetObjective` is its permutation-invariant negative SI-SDR,
  matched on identical tensors (−11.85322 against −11.853218), with Adam at 1e-3 and clipping at 5.
- `backendWithWeightsURL:error:` reads the network's geometry from the checkpoint. It built the 8 kHz
  geometry for every file, so the 16 kHz release loaded into the wrong stride and separated wrongly
  without an error.

#### LoRA adapts a layer held inside a module array or dictionary without changing the container

- MLX's `update(modules:)` rebuilds an array or a dictionary of modules from the entries an update
  names. `NFKMLXLoRA` updated from the model's root, so adapting the `Linear`s of an array such as
  `[Linear, GELU, Linear, Dropout]` dropped the `Dropout` without an error, and a `Linear` held directly
  in an array could be refused. No shipped recipe adapted such a layer.
- `NFKMLXLoRA.apply` and `merge` now put each layer in place through the module that owns it, passing
  a held container whole. The gradient-safe convolution swap uses the same placement.

#### A masked umT5 encode runs in bfloat16

- A umT5 or T5 encode with a padding mask built the mask in float32. The fused attention takes a mask
  only in the queries' type, so a bfloat16 release such as Wan's text encoder aborted the process.
- The mask is now built in the encoder's own type, at that type's most negative finite value, as
  transformers builds it. Float32 encodes are unchanged.

#### An unreadable checkpoint says it cannot be read

- `NFKMLXWeights.loadCheckpoint(url:)` read a file's first bytes to recognize a PyTorch checkpoint and
  treated a file it could not open as empty. A `.pth` on a volume the process may not access then went
  to the safetensors reader, which failed with `unknownExtension("pth")`.
- A file that exists but cannot be read now throws `NFKMLXError.checkpointNotReadable`, naming the
  path and the system's reason. A missing file raises the reader's own error, as before.

#### The recipes take an accumulation count

- Every fine-tune recipe built on `NFKMLXFineTune.run` gains `accumulationSteps`, 1 by default, and
  passes it to the trainer: each update averages that many consecutive batches, and `steps` counts
  updates. A recipe's documentation names its reference's update where it is known (Sa2VA, TrOCR,
  W2V-BERT, YOLO, Table Transformer, TimesFM, and the `Trainer`'s default of 8 for the language
  recipes). Open-Jev and open-jev-deberta keep their own batching. Laya, the Qwen3-VL adapter and
  reranker head, the text-embedder adapter, and `NFKMLXCLIP.trainProbe` take no accumulation count.

#### The translators, Florence-2, and TrOCR train with their releases' dropout on request

- `NFKMLXSeq2SeqDropout` holds the five rates transformers applies to a BART-family network (dropout,
  attention dropout, activation dropout, encoder and decoder layer drop), and
  `init(releaseDirectoryURL:)` reads a release's `config.json`: the top level for a translator,
  `text_config` for Florence-2, `decoder` for TrOCR, and T5's single `dropout_rate` for MADLAD-400.
- `NFKMLXSeq2SeqNet`, `NFKMLXT5Seq2SeqNet`, `NFKMLXFlorence2Net`, and `NFKMLXTrOCRNet` gain a
  `dropout` property, none by default, applied at the reference's positions while a module trains. Each
  of these four recipes runs deterministically until a caller sets it.
- The four networks are built in evaluation mode, so a fine-tune restores evaluation afterward and
  inference never drops.

#### Training accumulates gradients over several batches

- `NFKMLXTrainer.train` and `NFKMLXFineTune.run` gain `accumulationSteps`. Each update averages the
  gradients of that many consecutive batches, so an update can be larger than one batch fits in
  memory. `steps` counts updates: the schedule, the clip, the checkpoint, and the observer act once per
  update, and the loss reported for a step is the mean over its batches. The default of 1 runs as
  before.

#### DeepLabV3 and BiSeNet fine-tunes keep the running statistics PyTorch keeps

- MLXNN's `BatchNorm` folds the batch's population variance into its running variance, where PyTorch
  folds the unbiased one. DeepLab's ASPP pooling branch and BiSeNet's attention and fusion modules
  normalize one pooled value per image, so a fine-tune at a batch of two left half the variance the
  reference keeps. Their normalizations now fold the unbiased variance (`NFKTorchBatchNorm`); inference
  is unchanged.

#### Every network with a BatchNorm is built in evaluation mode

- BiSeNet, BiSeNetV2, MODNet, RF-DETR, RF-DETR segmentation, RVM, BiRefNet, U²-Net, IS-Net, Parakeet,
  Canary, Granite Speech, and Chatterbox's S3Gen switched to evaluation mode in their backends or
  weight loaders, so a network built with `makeNet` and run without one of them normalized each input
  by its own statistics. Each now switches when built, as the rest of the package does.

#### Sa2VA trains with its release's vision drop path on request

- The InternVL3 releases set the InternViT tower's `drop_path_rate` to 0.1, and the reference runs it
  during a fine-tune: xtuner freezes the tower without leaving training mode, and mmengine's loop calls
  `model.train()`.
- `NFKMLXSa2VAConfiguration.visionDropPathRate` reads the rate from `config.json`.
  `NFKMLXSa2VANet.visionDropPath`, 0 by default, applies it while the network trains, rising linearly
  from 0 at the first block to the rate at the last, and drops a tile's whole residual branch.
- `NFKMLXSa2VANet` is built in evaluation mode, so a fine-tune restores evaluation afterward and
  inference never drops.

#### SegFormer and LaMa backends normalize with their released statistics

- `NFKMLXSegFormer` and `NFKMLXLaMa` built their networks in training mode, so the decode head's
  `BatchNorm` (SegFormer) and every `BatchNorm` in the generator (LaMa) normalized each image by its
  own statistics and folded them into the running statistics on every call. Their reference parity
  tests switched the network to evaluation themselves, so the recorded figures describe the corrected
  path, not what the backends ran.
- Both networks now switch to evaluation mode when built. A fine-tune switches training on for its run
  and restores evaluation afterward.

#### Training over a quantized network keeps its packed weights frozen

- A quantized layer freezes its packed weight, scales, and biases when built. A recipe's `unfreeze()`
  on the network thawed them, because a parent's recursive `unfreeze()` never calls a child's
  override, and MLXNN's `QuantizedEmbedding` thawed under its own `unfreeze()`. The next gradient
  aborted the process (`[QuantizedMatmul::vjp] no gradient wrt the quantized weights`).
- `NFKMLXTrainer` now freezes every quantized layer's arrays along with the running statistics before
  each run, and `NFKMLXLoRA.merge` does the same after it unfreezes the model. The package's packed
  expert layer re-freezes under its own `unfreeze()`.
- `NFKMLXLoRA.trainableParameterCount` no longer counts running statistics or quantized arrays an
  `unfreeze()` thawed; a run freezes them again before it starts.

#### Runtime quantization keeps the layers it skips inside a module array

- `NFKMLXQuantization.quantize(module:bits:groupSize:includeEmbeddings:)` went through MLXNN's
  `quantize(model:)`, which updates the root with every replaced path at once. MLX rebuilds a module
  array from the entries an update names, so a `Linear` the quantizer skipped at the end of an array
  was dropped without an error, and one skipped at the start aborted the process. The shipped models
  that quantize (the language models, Music 3) hold `Linear` arrays whose entries share one input
  width, so each array was packed whole or left whole; a mixed array in any other model was exposed.
- The quantizer now replaces each layer through the module that owns it, the placement LoRA uses.
  `quantize` and `matchStructure(of:on:)` throw, naming a layer held directly in a nested array, which
  MLX cannot update in place.

#### The Cosmos Tokenizer fine-tune can keep its reference's weight average

- `NFKMLXCosmosTokenizer.fineTune` gains `weightAverageDecay`. Set to the reference's 0.9999, it keeps
  cosmos-predict1's `EMAModelTracker` average of the trainable weights, updated after every step, and
  leaves the average on the network when the run ends. It is off by default: at 0.9999 the average
  takes on the order of 10,000 steps to follow the training.

#### The Cosmos Tokenizer fine-tunes with its reference's gradient clip

- `NFKMLXCosmosTokenizer.fineTune` defaulted to no gradient clip and documented that the reference does
  not clip. cosmos-predict1's tokenizer training registers `GradClipCallback` with `grad_clip_norm=1` in
  the `basic` callbacks every experiment uses, so the recipe now defaults to 1.

#### All-In-One fine-tunes with its reference's gradient clip

- `NFKMLXAllInOne.fineTune` defaulted to no gradient clip and documented that the reference does not
  clip. The reference passes `gradient_clip` 0.5 to Lightning's `Trainer`, which clips the global norm,
  and the released checkpoint's stored configuration records 0.5. The recipe now defaults to 0.5.

#### A frozen encoder's dropout drops during training, as PyTorch's does

- `NFKMLXTrainer` returned every wholly frozen subtree to evaluation mode, which protected a frozen
  `BatchNorm`'s statistics and also switched off any dropout in that subtree. A PyTorch reference that
  freezes by `requires_grad_(False)` and calls `model.train()` keeps that dropout on.
- The trainer now returns only the modules that keep running statistics and have no trainable
  parameter to evaluation mode. A dropout or drop path in a frozen part drops for the run, so a LoRA
  fine-tune with a network's `dropout` set applies it in the frozen encoder too. No shipped recipe's
  default changes: every module that held a nonzero dropout already trained.

#### Training gets the right gradient through a wide convolution on the GPU

- mlx 0.32.2's GPU backward of a stride-1 `conv1d`, `conv2d`, or `conv3d` with a kernel axis wider
  than 16 taps returns a wrong gradient with respect to its input; the forward and the weight gradient
  are exact. Parameters before such a convolution trained on that wrong gradient. Basic Pitch's 3×39
  contour convolution was one (cosine 0.959 against the CPU), reaching its log normalization's two
  parameters: their gradient was 2.5% off the reference, and is within 6.7e-5 now.
- `NFKMLXGradientSafeConvolution` computes the same convolution as a sum over kernel slices of at most
  16 taps, whose input gradient matches the CPU. `NFKMLXTrainer` swaps every affected MLXNN
  convolution for that form for the length of a run and restores the originals afterward, so every
  recipe and any caller of the trainer gets the right gradient and inference is unchanged. A loop
  built directly on `valueAndGrad` calls `install(in:)` and `restore()` itself.
- An affected convolution held in a plain property cannot be swapped, and the run throws naming it.

#### Basic Pitch fine-tunes on a consumer's own recordings and notes

- `NFKMLXBasicPitch.network(weightsURL:reinitializing:)`, `trainingExample(s)`, and
  `fineTune(_:examples:…)` port the `basic-pitch` 0.4.0 distribution's own training code: a recording
  and its `NFKMIDISequence` become two-second windows and note, onset, and contour targets as mirdata
  and `extract_window` build them, the objective is `models.loss()`, and the optimizer is Keras's
  `Adam` at `train.py`'s 1e-3 with the `UnitNorm` constraint on every convolution kernel. Every target
  cell, every loss term, the gradient, and three `train_on_batch` steps match the reference.
- The network gained a `.separate` normalization layout (`NFKMLXBasicPitchNormalization`,
  `NFKMLXBasicPitchConfiguration.icassp2022Trainable`) with the three Keras batch normalizations the
  released ONNX graph folds. `Tools/basic-pitch-to-safetensors --saved-model` converts the release's
  Keras model into it. The factory reads the layout from the checkpoint, so a fine-tuned file loads
  through `backendWithWeightsURL:error:`.
- The loader transposes convolution weights only for a PyTorch-layout checkpoint; it had transposed
  every file, so a file `NFKMLXWeights.save` wrote would have loaded transposed.
- `NFKMLXTrainer.train(…constraint:)` and `NFKMLXFineTune.run(…constraint:)` project the model after
  every update, where a Keras weight constraint belongs.
- `NFKMLXTrainer` keeps every normalization's running statistics out of the trainable set. A parent's
  recursive `unfreeze()` had made MLXNN `BatchNorm` statistics trainable, and a weight-decaying
  optimizer then shrank them; SegFormer's decode-head recipe was affected, by about six parts in ten
  million a step.

#### Table Transformer trains with DETR's dropout on request

- microsoft/table-transformer trains with DETR's dropout of 0.1 on each residual branch, on the
  attention probabilities, and inside the feed-forward (`detr/models/transformer.py`).
- `NFKMLXTableTransformerConfiguration.dropout` reads the rate from `config.json`, and
  `NFKMLXTableTransformerNet.dropout`, 0 by default, applies it at those positions while the network
  trains.
- `NFKMLXTableTransformerNet` is built in evaluation mode, so a fine-tune restores evaluation afterward
  and inference never drops.

#### All-In-One fine-tunes on a consumer's own annotated tracks

- `NFKMLXAllInOne.network(weightsURL:)`, `NFKMLXAllInOneTargets`, and `fineTune(_:examples:…)` port the
  authors' trainer: annotations become widened frame targets as their dataset builds them, the
  objective is their `compute_losses`, and the optimizer is timm's `RAdam`, now in the package as
  `NFKMLXRAdam` with timm's decay groups. Every target, every loss term, and twelve RAdam steps match
  the authors' sources.
- The network runs the reference's dropouts and stochastic depth while it trains and starts in
  evaluation mode. The loader transposes convolution weights only for a PyTorch-layout checkpoint, so a
  fine-tuned save reloads; it had transposed every file.

#### SegFormer trains with NVlabs' dropout and drop path on request

- NVlabs' SegFormer trains with a classifier dropout of 0.1 (`Dropout2d`, which zeroes whole feature
  channels before the decode head's classifier) and a drop path of 0.1 at the encoder's last block,
  rising linearly from 0 across the blocks of all four stages (`mix_transformer.py`).
- `NFKMLXSegFormerDropout` holds the two rates, and `.reference` is NVlabs'. `NFKMLXSegFormerNet.dropout`,
  none by default, applies them while the network trains.

#### NU-Wave 2 fine-tunes on a consumer's own wide-band audio

- `NFKMLXNUWave2.network(weightsURL:)`, `trainingPair(wideband:narrowbandRate:)`, and
  `fineTune(_:examples:…)` train every weight of the bandwidth extender with the reference's Adam
  (2e-4, betas 0.9 and 0.99, epsilon 1e-9), its random gain, and its stratified diffusion-time draw.
  The result loads through the released factories.
- `NFKMLXNUWave2Objective` is `NuWave2.common_step`'s noise-prediction L1 along the continuous logSNR
  schedule, measured on the official checkpoint with the time and noise fixed: 0.025521424 against the
  reference's 0.025521573, the noise estimate at cosine 0.9999999999995.

#### W2V-BERT trains with the dropouts its fine-tuning recipe keeps on request

- Hugging Face's W2V-BERT recipe sets every dropout to zero except `conformer_conv_dropout` and
  `final_dropout`, which stay at the release's 0.1. transformers applies the first at the end of each
  Conformer convolution module and to each adapter layer's attention output, and the second to the
  features the CTC head reads.
- `NFKMLXWav2Vec2BertDropout(configurationURL:)` reads the two rates, and `NFKMLXWav2Vec2BertNet.dropout`,
  none by default, applies them while the network trains.
- `NFKMLXWav2Vec2BertNet` is built in evaluation mode, so a fine-tune restores evaluation afterward and
  inference never drops.

#### GTCRN fine-tunes on a consumer's own recordings

- `NFKMLXGTCRNFactory.network(weightsURL:)`, `spectrogram(for:)`, and `fineTune(_:examples:…)` train
  every one of GTCRN's 48.2K weights on noisy and clean 16 kHz pairs. The result saves with
  `NFKMLXWeights.save` and loads through the released factories.
- `NFKMLXGTCRNObjective` is the repo's own `HybridLoss`, matched exactly on identical spectrograms
  (96.21211 on both sides, every term to float precision). Its SI-SNR term runs through an inverse STFT
  built from array operations, so the gradient reaches the network; it matches `torch.istft` at
  waveform cosine 0.99999999999994.

#### open-jev-deberta trains with its encoder's dropout on request

- The release's `train_encoder.py` trains in `model.train()`, so the DeBERTa-v3 encoder runs
  `hidden_dropout_prob` (after the embedding norm, on each layer's relative-position embeddings, and
  before each residual) and `attention_probs_dropout_prob` on the attention probabilities, 0.1 each.
- `NFKMLXDeBERTaV2Dropout(configURL:)` reads the two rates, and `NFKMLXDeBERTaV2Net.dropout`, none by
  default, applies them while the encoder trains.
- `NFKMLXDeBERTaV2Net` and `NFKMLXOpenJevDeBERTaNet` are built in evaluation mode, so a fine-tune
  restores evaluation afterward and inference never drops.

#### Probes for SigLIP 2, Qwen3-Embedding, and EmbeddingGemma

- `NFKMLXEmbeddingProbe` and `NFKMLXEmbeddingProbeBackend` are the linear probe over any frozen image
  embedding: cross entropy over cached vectors, and a backend that ranks classes under
  `NFKOutputClassifications`. `NFKMLXCLIPProbe` and `NFKMLXCLIPProbeBackend` are now CLIP's names for
  them. `init(weightsURL:)` reads a saved probe's width and class count from the file.
- SigLIP 2 trains the same probe over its attention-pooled image embedding.
  `NFKMLXSigLIP2.model(variant:weightsURL:)` builds the model object from Objective-C,
  `imageEmbeddings(for:)` encodes a consumer's images once, and `probeBackend(probeURL:labels:)` installs
  a saved probe, from Objective-C as `probeBackendWithProbeURL:labels:error:`.
- `NFKMLXEmbeddingAdapter` and `NFKMLXEmbeddingRankingObjective` are the retrieval adapter the Qwen3-VL
  embedder trained under its own names, which now alias them. `NFKMLXTextEmbeddingBackend` carries the
  adapter for Qwen3-Embedding and EmbeddingGemma. `embeddings(for:)` encodes a corpus once without it,
  `fineTune(adapter:queries:documents:steps:)` trains it under `MultipleNegativesRankingLoss`, and
  `loadAdapter(from:)` (`loadAdapterFromURL:error:`) installs a saved one for every later embedding.
- The customization ledger records the three as shipped probes. An unloaded SigLIP 2 tower embeds every
  image identically because its pooling attention is built as zeros for a checkpoint to fill, so a
  weight-free probe test first asserts that its categories embed apart.

#### Florence-2 trains with its vision tower's drop path on request

- Every Florence-2 release sets the DaViT tower's `drop_path_rate` to 0.1, and its remote code
  (`modeling_florence2.py`) spreads it from 0 across every spatial and channel block, over all four
  stages, on each block's attention and feed-forward branch. A fine-tune that freezes the tower still
  runs it, because the model trains in training mode.
- `NFKMLXFlorence2Net.visionDropPath`, 0 by default, applies it while the network trains.
  `NFKMLXFlorence2VisionNet` is built in evaluation mode.

#### One fine-tuning sequence, and a per-model customization ledger

- `NFKMLXFineTune.run` holds the sequence every recipe repeats: freeze, take the caller's optimizer or
  build the reference's, resolve the schedule, and run the loop. Freezing runs before the optimizer is
  built, so a frozen parameter carries no optimizer state. The schedule resolves against the caller's
  optimizer rather than the recipe's, so a caller who chose a rate keeps it and a caller who passed
  none gets the reference's schedule. The reference optimizer builds lazily, so a recipe whose
  reference walks the parameter tree does not pay for it when the caller supplied one.
- Each of those three rules is a place a recipe has already been wrong, and each is pinned by a test
  in `NFKMLXFineTuneTests`. Every recipe runs through it: `NFKMLXSegFormer`, `NFKMLXVJEPA2`,
  `NFKMLXTrOCR`, `NFKMLXTableTransformer`, `NFKMLXFlorence2`, all three `NFKMLXSa2VA` overloads,
  `NFKMLXSAM2`, `NFKMLXSAM3`, the Cosmos Tokenizer, `NFKMLXZeroDCE`, `NFKMLXWhisper`, the CLIP probe,
  both `NFKMLXLaya` recipes, the two Open-Jev recipes, the Marian, M2M-100, and MADLAD-400
  translators, `NFKMLXTranslateGemma`, the Granite and Nemotron hybrids, and the Qwen3-VL embedding
  adapter and reranker head. It takes the trainer's `batch:`, `sample:`,
  and `arrays:` forms.
- A freezing policy may throw, so a LoRA policy whose predicate matches no layer ends the run before
  the optimizer is built or a step is taken.
- A caller's optimizer with no schedule now runs untouched. The recipes held its rate by applying a
  constant schedule, which asks for a single rate per group, so a caller's Adafactor threw
  `unsupportedConfiguration` from a recipe that never scheduled it.
- `Docs/agent-reference/mlx-customization-ledger.md` records every model's customization outcome,
  level, and reachability, over its 167 model entries. Forty-one recipes ship, 57 models are trainable
  with none written, 39 are offline, and 13 are untrainable.
- The triage corrected the assumption that detector training is too expensive to port. ultralytics
  publishes `v8DetectionLoss` over `TaskAlignedAssigner`, and transformers maps the RT-DETR and
  RF-DETR families onto Hungarian matchers `NFKMLXHungarian` already reproduces.
- Ten model entries now agree with the code and the references. Basic Pitch is trainable at full, as
  its reference publishes `train.py` and its losses. Granite Speech, Voxtral, and Canary are trainable
  at LoRA, because the shipped Whisper recipe already trains on audio-and-transcript pairs. The
  SegFormer, Zero-DCE, Whisper, and CLIP entries name the recipes they ship, and BigVGAN and Mimi are
  offline on their unshipped discriminators.

#### Laya trains with its decision head's dropout on request

- The release's `DecisionModel` builds its two-layer decision head with dropout 0.1 (`rl_common.py`),
  which PyTorch's `TransformerEncoderLayer` applies to the attention probabilities, after the
  attention, and around the feed-forward. The ModernBERT encoder's dropouts are 0.
- `NFKMLXLayaNet.headDropout`, 0 by default, applies it at those positions while the network trains,
  and the network is built in evaluation mode.

#### Florence-2

- `NFKMLXFlorence2` ports Florence-2 (Microsoft, MIT): a DaViT image tower, a projector, and a BART
  encoder-decoder that caption, caption in detail, read text, and detect objects from one image, the
  task named by its prompt token. All four releases run at reference parity against each release's own
  remote code, the geometry read from its `config.json`: `Florence-2-large` (vision tower 0.99999976,
  encoder 1.0000001, first-step logits 0.9999998), `Florence-2-base` (1.0000002 at the projector,
  encoder, and logits), and the fine-tuned `-base-ft` and `-large-ft`. Under each release's generation
  settings (three beams, early stopping, no repeated 3-gram) every task matches the reference token for
  token, and detection returns the reference's objects and boxes as `NFKDetection`s.
- Factories: `backendWithDirectoryURL:error:`, the download `backendWithRepo:revision:cacheDirectoryURL:error:`,
  and its `completionHandler:` peer.
- Customization: `NFKMLXFlorence2.network(directoryURL:)`, `NFKMLXFlorence2Objective` (the release's own
  `labels=` loss, 0.4842833 through the port's forward against 0.48428318 in float64), and `fineTune`
  (LoRA rank 8 on the decoder's query and value projections, or the language model and projector
  with the vision tower frozen). Microsoft publishes no fine-tuning script, so the default optimizer,
  AdamW at 1e-4, is this package's choice. `save(_:toDirectoryURL:release:)` writes a directory the
  factory loads.

#### SAM 3's detector trains with its reference's dropout on request

- facebookresearch/sam3 builds the DETR encoder, the decoder, and the scoring head's prompt MLP with
  dropout 0.1 (`model_builder.py`): on the attention probabilities, after each attention, and inside
  and after each feed-forward (`model/encoder.py`, `model/decoder.py`, `model/model_misc.py`). Its
  ODinW training configuration sets the same 0.1.
- `NFKMLXSAM3DetectorNet.dropout`, 0 by default, applies it at those positions while the detector
  trains, and the detector is built in evaluation mode. The mask decoder's prompt attention and the
  box, presence, and position MLPs have none, as in the reference.

#### TrOCR

- `NFKMLXTrOCR` ports TrOCR (Microsoft, MIT): a ViT encoder and a transformer decoder that
  read one line of printed, handwritten, or scene text. All eleven releases run at reference parity
  against transformers' `VisionEncoderDecoderModel`: the processor bit-exact on every release, the
  first-step logits within 1e-6 of 1, and greedy transcription token for token. The stage-1 releases
  and `trocr-large-printed` use sinusoidal positions; the small releases read XLM-R's SentencePiece
  vocabulary.
- Factories: `backendWithDirectoryURL:error:`, the download `backendWithRepo:revision:cacheDirectoryURL:error:`,
  and its `completionHandler:` peer. `maximumTokens` and `beams` bound the decode.
- Customization follows the authors' fairseq recipe: `NFKMLXTrOCR.network(directoryURL:)`,
  `NFKMLXTrOCRTrainable` (`.everything` or `.decoder`), `NFKMLXTrOCRObjective` (cross-entropy
  normalized by tokens), and `fineTune` (fairseq's `adam` at 2e-5 with decoupled weight decay 1e-4, fairseq's inverse square root
  with 500 warm-up updates, `NFKMLXLearningRateSchedule.fairseqInverseSquareRoot`). On identical logits
  the loss is 0.27900872 against 0.27900857 in float64 (small-handwritten) and 0.17066547 against
  0.17066573 (base-printed). transformers 4.57's own `labels=` loss for this model shifts the labels
  twice, so the recipe follows fairseq. `save(_:toDirectoryURL:release:)` writes a directory the
  factory loads.

#### Table Transformer

- `NFKMLXTableTransformer` ports Table Transformer (Microsoft, MIT), the pre-norm DETR that finds
  tables in a page and the rows, columns, and headers of a table, returned as `NFKDetection`s. All five
  releases run at reference parity against transformers' `TableTransformerForObjectDetection`: table
  detection (15 queries, two classes; logits 0.99999976, boxes 1.0) and structure recognition v1.0 and
  v1.1 (`-all`, `-fin`, `-pub`; every seam within 3e-7 of 1). The v1.1 releases' transformers ResNet
  loads through the timm layout, and each release's `preprocessor_config.json` sets its input size
  (`NFKMLXTableTransformerSizing`).
- Factories: `backendWithDirectoryURL:error:`, the download `backendWithRepo:revision:cacheDirectoryURL:error:`,
  and their `completionHandler:` peers. `confidenceThreshold` (0.6 by default) sets which detections
  are returned.
- Customization is the authors' DETR recipe: `NFKMLXTableTransformer.network(directoryURL:labels:)`
  (a new label set starts a fresh classifier), `NFKMLXTableTransformerTrainable` (`.heads`,
  `.transformer`, or `.everything`), `NFKMLXTableTransformerObjective` (Hungarian matching over
  `NFKMLXHungarian`, then class cross-entropy with the no-object weight 0.4, L1, and GIoU at 1, 5, and
  2), and `fineTune` (AdamW 5e-5, the backbone at a fifth of that, weight decay 1e-4, clip 0.1, and a
  0.9 step decay per epoch). Against the authors' `HungarianMatcher` and `SetCriterion` the matching is
  equal and the totals are 10.560086 against 10.560085 (detection) and 3.6116304 against 3.6116302
  (v1.1 structure). `save(_:toDirectoryURL:release:)` writes a directory the factory loads.

#### V-JEPA 2

- `NFKMLXVJEPA2` ports V-JEPA 2 (Meta, MIT), a self-supervised video encoder: a clip or an image in, a
  mean-pooled feature vector out under `NFKOutputEmbedding`, and, from the four classification
  releases, every class ranked under `NFKOutputClassifications`. The position signal is a 3D rotary
  embedding whose cosine and sine tables tile as two halves, which the port reproduces. All eight
  releases run at reference parity against transformers' `VJEPA2Model` and
  `VJEPA2ForVideoClassification`: ViT-L, ViT-H, and ViT-g at 256 and 384, and the SSv2 and Diving-48
  classifiers. Every seam of every release is within 1e-6 of 1, the attentive pooler and class logits
  included.
- Factories: `backendWithDirectoryURL:error:`, the download `backendWithRepo:revision:cacheDirectoryURL:error:`,
  and their `completionHandler:` peers. `frameLimit` sets how many frames are sampled from a video.
- Customization is Meta's frozen-encoder probe: `NFKMLXVJEPA2.network(directoryURL:labels:)` (a release
  without a pooler gets a fresh one initialized as the reference's `AttentivePooler`),
  `NFKMLXVJEPA2Trainable` (`.probe` or `.classifier`), `NFKMLXVJEPA2Objective` (cross-entropy, 2.8547907
  against 2.8547912 on identical logits), `NFKMLXVJEPA2Processor.clip(frames:configuration:)`, and
  `fineTune` (AdamW 5e-3, weight decay 0.01, a cosine to zero, `NFKMLXLearningRateSchedule.warmupCosine`,
  equal to the reference's at every step). `save(_:toDirectoryURL:)` writes a directory, labels included,
  that the factory loads.

#### LoRA adapters train with peft's dropout on request

- `NFKMLXLoRA.apply(to:rank:alpha:dropout:where:)` and `NFKMLXLoRALinear.dropout` apply peft's
  `lora_dropout` to each detour's input while the model trains (`lora_B(lora_A(dropout(x)))`); the
  base path never drops. 0, the default, drops nothing.
- A new adapter takes the training mode of the layer it wraps, so adapting a model in evaluation mode
  leaves its inference deterministic.

#### Sa2VA

- `NFKMLXSa2VA` ports Sa2VA (ByteDance, Apache-2.0), a segmentation VLM: one image and a referring
  prompt in, the answer under `NFKOutputText`, and a mask under `NFKOutputMask` when the answer carries
  `[SEG]`. The decoder's hidden state at `[SEG]` becomes a SAM prompt. One directory factory serves the
  four families the releases span, read from `config.json`: InternVL (`NFKMLXSa2VANet`, InternViT-300M or
  InternViT-6B under a qwen2, phi3, or InternLM2 decoder), Qwen-VL (`NFKMLXSa2VAQwenNet`, Qwen3-VL or
  Qwen2.5-VL), LLaVA-1.5 (`NFKMLXSa2VALLaVANet`), and SAM 3 grounding (`Sa2VA-Qwen3-VL-4B-SAM3`); the rest
  ground with SAM 2's tracker. Each release's chat template (`NFKMLXSa2VATemplate`), end token, and
  tokenizer come from its directory; `NFKMLXInternLM2Tokenizer` reads InternLM2's SentencePiece model.
- At reference parity at float32 against the repo's own `Sa2VAChatModel`: `Sa2VA-4B` (InternViT
  1.0000001, `[SEG]` bridge 1.0, mask 0.9999997, IoU 1.0), `Sa2VA-1B`, and `Sa2VA-InternVL3-2B`, each
  with greedy generation token for token and the backend returning the reference's answer; four-layer
  cuts of `Sa2VA-8B`, `-26B`, `Sa2VA-InternVL3-8B`, `-14B`, `Sa2VA-LLaVA-1.5-7B`, and
  `Sa2VA-Qwen2_5-VL-7B`, every seam within
  1e-6 of 1; and `Sa2VA-Qwen3-VL-2B`, `-4B`, `-4B-SAM3` (SAM 3 grounding), and `Sa2VA-Qwen2_5-VL-3B`,
  token for token with every seam within 5e-6 of 1 and mask IoU 1.0. That is every released size. On Qwen3-VL the `[SEG]` bridge reads the last decoder layer's
  output before the final norm, as the reference does under transformers 4.57.
  `NFKMLXSa2VANet.loadWeights(fromDirectory:dtype:)` loads at bfloat16, the dtype the releases declare,
  or at float32; the bfloat16 load measures InternViT 0.99959 and mask IoU 0.99981 against float32.
  The Qwen-VL releases' backend loads bfloat16 as well (`NFKMLXSa2VAQwenNet.load(directoryURL:dtype:)`),
  converting each tensor as it is read: a 4B release answers at a 12.6 GB peak instead of 24.5 GB, with
  the float32 reference's text, every seam within 1.1e-4, and generation token for token.
- Factories: `backendWithDirectoryURL:error:`, the download `backendWithRepo:revision:cacheDirectoryURL:error:`,
  and its `completionHandler:` peer.
- Customization is the authors' own recipe: LoRA (rank 128, alpha 256) on the language model's linear
  layers, the embeddings and head, the `[SEG]` bridge, the mask decoder, and InternVL's projector
  trained. `NFKMLXSa2VAObjective` is the language model's cross-entropy over the answer plus 2 × sigmoid
  cross-entropy and 0.5 × dice on 12,544 uncertainty-sampled points of each of five masks. Against the
  authors' `_compute_loss` on Sa2VA-1B: mask term 0.34273592 against 0.34273607, dice 0.14848039
  against 0.1484804, language 0.26715532 against 0.26715347 in float64. `fineTune` (one overload per
  family) runs AdamW 4e-5, weight decay 0.05, clip 1, under mmengine's linear warm-up and cosine
  (`NFKMLXLearningRateSchedule.mmengineWarmupCosine`, equal to mmengine's at every step). `NFKMLXSa2VAExample`
  carries a training sample; `NFKMLXLoRA.merge(into:)` then `save(_:toDirectoryURL:release:)` writes a
  directory the factory loads.

#### Cosmos Tokenizer

- `NFKMLXCosmosTokenizer` ports NVIDIA's Cosmos Tokenizer (weights under the NVIDIA Open Model License,
  code Apache-2.0): all ten `Cosmos-0.1-Tokenizer-*` releases, continuous and discrete, image and causal
  video, one per `NFKMLXCosmosTokenizerVariant`. An image or clip becomes a latent grid or FSQ tokens
  (`NFKMLXCosmosTokenizerCode`, `codeForImage:error:`, `codeForFrames:error:`) and back
  (`framesForCode:error:`); the backend reconstructs an image or a clip. The loader reads the
  release's TorchScript directly.
- At reference parity against NVIDIA's own `cosmos_predict1.tokenizer` modules at float32, seam by seam
  on every variant: encoder output 0.9999999999961 or closer, reconstructions 0.99999999999911 or
  closer, every discrete token equal. The four releases whose `autoencoder.jit` holds different
  weights from their encoder and decoder pair carry a second record each. The releases store the Haar
  taps as a bfloat16 buffer, so the port computes them.
- Factories: `backendWithVariant:weightsURL:error:`, the download
  `backendWithVariant:repo:weightsPath:revision:cacheDirectoryURL:error:` and its `completionHandler:`
  peer, `tokenizerWithVariant:weightsURL:error:`, `tokenizerWithVariant:encoderWeightsURL:decoderWeightsURL:error:`,
  and `register()` (all ten under `cosmos-tokenizer-<variant>`).
- Customization is NVIDIA's post-training objective: `NFKMLXCosmosTokenizerObjective` (L1 plus 0.1 × a
  VGG-16 perceptual term over `NFKMLXVGG16Features`, with the optional Gram term), measured against
  `ColorLoss` and `PerceptualLoss` on identical tensors (perceptual 1.052784 against 1.0527844);
  `NFKMLXCosmosTokenizerTrainable` (`.everything`, or `.decoder`, which keeps every latent and token the
  release's); and `fineTune` (AdamW 1e-4, betas 0.5 and 0.999, weight decay 0.01, a 5,000-step linear
  warm-up).

#### Wav2Vec2, HuBERT, and W2V-BERT

- `NFKMLXWav2Vec2` ports Wav2Vec2 and HuBERT (Meta, Apache-2.0), the self-supervised speech encoders that
  read the raw waveform, in one configuration-driven network: post-norm base and pre-norm large, the
  group- and layer-normalized feature encoders, and the CTC head. A CTC release transcribes under
  `NFKOutputText`; every release returns a mean-pooled `NFKOutputEmbedding`.
- At reference parity against transformers on every release measured, each against its own record:
  `wav2vec2-base-960h` last hidden state 0.999999995 and logits 0.999999999 with the transcription
  exact, and the base, large-960h, XLS-R 300M and 1B, and HuBERT base, large, and large-ft releases
  each at 0.99999999 or better.
- `NFKMLXWav2Vec2Bert` ports W2V-BERT 2.0 (Meta, MIT), the 600M Conformer encoder behind Seamless, with
  SeamlessM4T's filterbank extractor computed in double precision as the reference computes it: output
  0.99999999999633 from its own features.
- Factories: `backendWithDirectoryURL:error:`, the download `backendWithRepo:revision:cacheDirectoryURL:error:`,
  and both `completionHandler:` peers, for each.
- Customization ships for both. Wav2Vec2 and HuBERT follow transformers' `run_speech_recognition_ctc.py`:
  `NFKMLXWav2Vec2.network(directoryURL:vocabulary:)` retargets the CTC head to a consumer's characters
  (`NFKMLXWav2Vec2Tokenizer(characters:)`), `fineTune` trains with the feature encoder frozen under
  `NFKMLXWav2Vec2Objective` and `NFKMLXSpecAugment`, and `save(_:tokenizer:toDirectoryURL:)` writes a
  directory the factory loads. The CTC loss matches `ctc_loss` within 1.2e-7 relative; three recipe steps'
  losses are within 6.2e-6, 2.0e-4, and 1.6e-4 of a float64 replay, against the reference's own float32
  drift of 1.5e-5, 4.7e-5, and 3.2e-4. W2V-BERT follows Hugging Face's recipe:
  the output adapter and a CTC head added, every parameter trained after a linear warm-up
  (`NFKMLXLearningRateSchedule.linearWithWarmup`, transformers' `get_linear_schedule_with_warmup`).

#### TimesFM 2.5

- `NFKMLXTimesFM` ports TimesFM 2.5 (Google, Apache-2.0), a decoder-only time-series forecaster, from the
  official `google-research/timesfm` torch module: running per-patch normalization, a ten-channel
  quantile head and a 1024-step continuous quantile head, autoregressive decoding past 128 steps, and the
  official forecasting flags (`NFKMLXTimesFMForecastOptions`). `forecast(context:horizon:options:)` and
  `forecastForContext:horizon:options:error:` return an `NFKMLXTimesFMForecast`.
- At reference parity against the official package: ten forecasts under two flag settings within 1.6e-6
  relative at every step and channel, and every prefill seam at 0.9999999999984 or better. The
  transformers-format release loads the bit-identical network.
- Factories: `timesFMWithDirectoryURL:error:`, the download `timesFMWithRepo:revision:cacheDirectoryURL:error:`,
  and both `completionHandler:` peers.
- Customization is the official LoRA fine-tune (`finetune_lora.py`): rank-4 adapters on every linear layer
  under the loss transformers computes for this model (`NFKMLXTimesFMObjective`), measured against
  transformers from the reference's own adapter initialization (three step losses within 1.2e-6
  relative); `save(_:toDirectoryURL:)` folds the adapters in.

#### Stable Diffusion 3.5 on released weights

- The released SD3.5-medium transformer and VAE are at reference parity against diffusers at float32:
  velocity 0.99999999999971, every block seam 0.9999999999992 or better, VAE decode 0.9999999999907.
  All three SD3.5 releases share that VAE byte for byte, and their text encoders are the SDXL towers and
  the T5-XXL already at parity.
- `Tools/validation-assets/truncate.py --diffusers-transformer` cuts a diffusers MMDiT to its first blocks
  plus its final block, for measuring a release too large for float32 on one machine.

#### Typed decisions on device

- `NFKMLXLaya` ports Laya (`convaiinnovations/laya`, Apache-2.0), the open reproduction of TypeSafe's
  Jev. It answers the core's `NFKDecisionQuestion`s with `NFKDecisionAnswer`s, the objects
  `NFKTypeSafeBackend` returns, so a feature moves between the hosted model and the device by
  swapping the object, and `NFKMLXLayaBackend` answers the same request through the contract. The
  network is the ModernBERT encoder the reranker already ships plus a decision head that scores every
  option at its own mask token. The three released variants load from their directories: the root
  (ModernBERT-large), `typed-decisions`, and `multilingual` (mmBERT-base under Gemma's tokenizer with
  its Metaspace pre-tokenizer, whose local rotary base equals the global one). Each is at reference
  parity against the release's own inference code, the prompt token for token.
- Customization ships with it: `NFKMLXLaya.network(weightsURL:)`, a `NFKMLXLayaTrainable` policy
  (the head, or the encoder too), `NFKMLXLayaObjective` (the reference's proper-scoring reward,
  measured against `rl_common.proper_reward` on identical tensors), `NFKMLXLayaExample`, and
  `fineTune(examples:steps:)`, with the fine-tuned file reloading through
  `layaWithDirectoryURL:weightsURL:error:`.
- The reference's conversation-prefix training path ships too: `NFKMLXLayaEpisode` is a context, the
  turns, a noul, and the outcome; `fineTune(episodes:steps:lambda:)` trains every sampled prefix
  toward a TD(λ) target built from the outcome and the model's own next-prefix prediction. The prefix
  sampling, the left-cut prompts, and the targets are measured against the release's `rl_common`.
- Laya downloads in one call: `NFKMLXLayaVariant` names the three releases,
  `NFKMLXLaya.laya(variant:revision:cacheDirectoryURL:)` (`layaWithVariant:revision:cacheDirectoryURL:error:`)
  fetches a variant's five files through the `NFKHFHub` cache and builds it, and `download(variant:…)` and
  `backend(variant:…)` fetch alone or build the backend. Each has a completion-handler form.
  `NFKMLXLaya.measuredRevision` names the commit the parity measurements were taken at. The `NFKMLXLaya`
  DocC article covers variant choice, pinning, the cache, and the tuned-weights reload.
- Two community reproductions of Jev ship at reference parity, both answering `NFKDecisionQuestion`s
  with `NFKDecisionAnswer`s and running behind the new `NFKMLXDecisionBackend`:
  `NFKMLXOpenJevDeBERTa` (`com-kotobalabs/open-jev-deberta-v3-large`: one DeBERTa-v3-large pass over the
  state and every question, on the package's first DeBERTa encoder, `NFKMLXDeBERTaV2Net`) and
  `NFKMLXOpenJev` (`ZefanCai/Open-Jev-2B`, `-9B`, and `-27B-v1.1`: a LoRA adapter and scalar head over
  the Qwen3.5 or Qwen3.8 text model, each candidate its own prompt). Each downloads through the `NFKHFHub` cache, Open-Jev fetching
  the exact base revision its adapter names, and each ships its release's fine-tune with the objective
  measured against the reference training code, the releases' AdamW groups, and open-jev-deberta's
  warm-up-then-decay schedule (`NFKMLXLearningRateSchedule.openJevDeBERTa(steps:)`). Open-Jev saves a
  tuned model in the release's own layout.
- `NFKMLXSentencePieceSegmenter` can sum piece scores in double precision, as the `tokenizers` library
  does; the default stays SentencePiece's float.
- Every model that builds from a release directory now downloads one: each directory factory has a
  peer taking the Hugging Face repository (`…WithRepo:revision:cacheDirectoryURL:…`, blocking and
  completion-handler forms) that fetches exactly the files the model reads and builds from the cache.
  That adds downloads to 31 classes across the language, vision-language, embedding, speech-recognition,
  speech, and generation models. Parakeet and Canary read their weights straight from the `.nemo`
  archive their repositories serve; Kokoro reads its released `.pt` voicepacks directly.
- The shared release download fetches a shard index's shards beside the index (a component folder's
  index had asked the repository root for them), returns the snapshot root rather than the last
  required file's folder, and reports what each weights candidate's download said instead of "serves
  none".
- The native checkpoint reader takes a file that saved one bare tensor, and prefers a `.nemo` archive's
  `model_weights.ckpt` to whichever checkpoint member comes first.
- Florence-2 builds the geometry its release's `config.json` states, so Florence-2-base loads (at
  reference parity: projector, encoder, and logits 1.0000002, greedy generation token for token). The
  `.base` vision preset carries base's 768-wide projection, and `NFKMLXFlorence2Net.bartBase` is added.
- A release that cannot be read without its tokenizer is refused when it is built: the language backend
  (`NFKMLXLanguage.backend(directoryURL:)` and the speculative pair), SmolVLM2, and Open-Jev throw
  instead of building a model whose every answer would be empty. The language backend's `isReady` now
  reports whether it has a tokenizer, since it reads text prompts only.
- Pixtral's references name its current repository, `mistral-experimental/pixtral-12b`; the former
  `mistral-community/pixtral-12b` redirects there.

#### Text translation

- Three open-weight translators answer the core's translation contract (`NFKInputPrompt` in,
  `NFKParameterTargetLanguage` required, `NFKParameterSourceLanguage` optional, `NFKOutputText` out):
  `NFKMLXMarian` (OPUS-MT, one Helsinki-NLP release per language pair or target group, built from a
  directory, a repo, or two language tags), `NFKMLXM2M100` (M2M-100 418M and 1.2B, SMaLL-100; the
  source detected when a request omits it), and `NFKMLXMADLAD` (MADLAD-400 3B-MT over T5, 400+
  languages, float32 or bfloat16), and `NFKMLXTranslateGemma` (TranslateGemma 4B / 12B / 27B: the
  shipped Gemma 3 driven by the release's translation template, rendered in Swift from its
  `chat_template.jinja` language table; the 4B at float32, the 12B bfloat16 against bfloat16). Each is at reference parity against transformers: tokenizations
  id-exact, encoder and teacher-forced logit cosines at 1.0 within float error, greedy and beam
  outputs token-exact, the training loss within 3e-5.
- `NFKMLXTranslationParameterKey` tunes the decode per request (`beamCount`, `lengthPenalty`,
  `splitsSentences`); the defaults follow each release's generation config.
- `NFKMLXTranslationProvider` registers ahead of the core's chain for `NFKCapabilityTranslation` and
  serves M2M-100 when its release is cached, declining otherwise so Apple's translator answers.
- Under them: `NFKMLXSentencePieceModel` / `NFKMLXSentencePieceSegmenter` / `NFKMLXSentencePieceTokenizer`
  read a SentencePiece `.model` file directly (unigram and BPE, `nmt_nfkc`, byte fallback, a release's
  own `vocab.json` numbering); `NFKMLXSeq2SeqNet` is the BART-family encoder-decoder (Marian, M2M-100,
  NLLB, BART, mBART by configuration) with a key-value cache; `NFKMLXT5Seq2SeqNet` adds the T5 decoder
  to the shipped T5 encoder; `NFKMLXSeq2SeqDecoder` runs greedy and transformers-equivalent beam search
  over either.
- Every translator fine-tunes with LoRA on its decoder (`fineTune` on each entry class over
  `NFKMLXTranslationObjective`), and an adapted network reloads through the same factories.

- **On-device fine-tuning was producing wrong gradients on the GPU.** Every gradient after the first
  in a process can come back wrong by a factor of about a million, silently and with no infinity or
  not-a-number to give it away. MLX's Metal buffer cache is involved, and the mechanism is not
  established. Of 25 backward passes in one process, 1 matched the arbitrated gradient.
  `NFKMLXTrainer` now holds MLX's buffer cache at zero for the duration of a GPU run, which is the
  new `cachePolicy` parameter and its `NFKMLXTrainingCachePolicy` values. Over 60 six-step matting
  fine-tunes the loss ended above where it started 8 times with the cache left alone, 4 times
  reclaiming the cache per step, and 0 times under the default. The default costs 15% to 26% of
  throughput on a 23.6M-parameter stack, and returns 4.58 GB of buffers the run previously held.
  Code calling `valueAndGrad` directly wants the same setting; `Docs/mlx-runtime-hazards.md` carries
  the reproduction, and `NFKMLXUpstreamWatchTests` reports when MLX stops needing it. The defect is
  in mlx core and mlx core 0.32.0 fixes it, measured in Python at 0 of 25 correct on core 0.31.1
  against 25 of 25 on 0.32.0. mlx-swift 0.31.6 vendors core 0.31.1 and is the newest tag, so the
  workaround stays until a release brings core 0.32.0 into the package, at which point the default
  becomes `NFKMLXTrainingCachePolicy.unchanged`.
- **Training runs are no longer pinned to the CPU, which was killing test processes.** A CPU
  training-mode forward pass faults on unmapped memory inside MLX's own convolution about one time in
  ten, with no exception to catch. Evaluation-mode inference on the CPU is unaffected, measured at 0
  in 1200 forwards. `Docs/mlx-runtime-hazards.md` records both stacks and which models take the
  faulting path.
- `Docs/mlx-runtime-hazards.md`: the gradient nondeterminism above is the composed backward pass, not
  a broken kernel. Every layer on its own gives a bitwise identical gradient on repeat on both
  devices and the two agree to five or six digits; the composed backward moves by far more, and only
  on the GPU. Which value is accurate is now established on a graph whose output carries no clamp:
  the CPU is accurate, confirmed by central finite differences at a ratio of 1.000.
  `NFKMLXGradientDeterminismTests` keeps the layer agreement as a probe.
- `Docs/mlx-runtime-hazards.md`: a seed makes a training run's weights reproducible, not the run.
  MLX's gradients are not reproducible on either device, so a short run's loss moves by less than
  the noise does. Measured over the recurrent matting net's tiny configuration: the weights are
  bit-identical from the seed, while six SGD steps from them ended higher than they started 5 times
  out of 12 on the GPU. `NFKMLXRVMTests.testAFineTuneMovesTheSqueezeExciteAndHardswishBlocks` was reading that
  noise. It was pinned to the CPU, and now runs on the GPU under the trainer's cache policy, where
  the six steps fall every time; its assertion is unchanged.
- The core's reasoning keys reach the on-device text backends. A reasoning release's chain comes back
  under `NFKOutputReasoning` and `NFKOutputText` holds the answer alone; the markers come from the
  release's own chat template (`<think>` … `</think>` in the Qwen3 family, the harmony channels in
  gpt-oss), or from the new `NFKMLXGenerationParameterKey.reasoningFormat` for a caller that renders
  its own prompt. ``NFKMLXReasoningFormat`` is `@objc` and carries both as presets.
- `NFKParameterReasoningEffort` binds the reasoning variables a release's template reads, so one core
  key reaches either family: Qwen3 tests `enable_thinking`, which `NFKReasoningEffortLight` turns off,
  and gpt-oss takes a `reasoning_effort` level. The template is what takes the level, so a request
  that names one without a Jinja template is refused, and the Gemma backends refuse it outright.
  `NFKMLXChatTemplateRenderer.render` takes a `variables:` dictionary for these bindings.
- Every text backend reports `NFKOutputUsage`: the prompt's tokens, what a retained prompt cache
  served (`NFKMLXPromptCache.sharedPrefixLength`), the reply's tokens, and the chain's share of them
  where a reasoning format applied. Measured on the released Qwen3-0.6B: "What is 2 + 2?" costs 19
  input and 156 output tokens with 147 in the chain, and 8 output tokens with no chain at the
  lightest level.
- Structured output is parsed from the answer rather than the whole reply, so a schema-constrained
  request against a reasoning model is no longer read across its chain.
- `NFKMLXLanguage.chatTemplate(inDirectory:)` reads a release's own Jinja template, which is what a
  caller sets to render a message list faithfully and what states a reasoning model's markers.
- **The FLUX sampling schedule ended on the wrong sigma.** `NFKMLXFlowMatchConfiguration.flux` and
  `.fluxSchnell` now carry `rampEndsAtStepFraction`, the `linspace(1, 1/steps, steps)` sigma ramp
  diffusers' `pipeline_flux.py` and `pipeline_flux_controlnet.py` hand the scheduler, in place of the
  scheduler's own ramp to `1/num_train_timesteps`. Under dynamic shifting the two ramps differ at
  every step after the first: at 4 steps over 4096 tokens FLUX.1 [dev] now ends on sigma 0.5128 where
  it ended on 0.0032, [schnell] runs its four steps at 1, 0.75, 0.5, 0.25 where it ran 1, 0.667,
  0.334, 0.001, and at 28 steps the worst per-step gap was 0.10. `NFKMLXFluxPipeline` and
  `NFKMLXFluxControlNetPipeline` take the change through their default schedule. The SD3 pipelines
  pass no ramp of their own and stay on the scheduler's default, which the same measurement
  corrected at its end: under a static shift diffusers' scheduler shifts its `sigma_min` at
  construction and shifts the ramp built down to it again in `set_timesteps`, so SD3's last sigma
  is 0.0089 (timestep 8.9), where `.sd3` ended on 0.0030 (timestep 3.0). `NFKMLXSD3Pipeline` and
  `NFKMLXSD3ControlNetPipeline` take that through their default schedule; a dynamic-shift schedule
  (LTX-Video, Z-Image, Qwen-Image) is unchanged. `NFKMLXFlowMatchSchedulerTests` holds diffusers'
  sigmas for all three presets.

### InferKitFoundationModels (companion)

#### A framework beside the dynamic InferKitMLX

- `Tools/xcframework/build-companions.sh` builds `InferKitFoundationModels.xcframework`, a dynamic
  framework that links the core from `InferKitMLX.framework`; see the InferKitAppleSwift entry.

#### The system language model counts tokens

- `NFKFoundationModelsBackend` implements `tokenCountForRequest:error:` on macOS 26.4 and iOS 26.4: the
  prompt, the conversation, the tools, and the schema, as the context check counts them. Below those
  versions, and on Private Cloud Compute, it reports `kNFKError_InferenceUnsupported`.

#### The system language model in the catalog

- `NFKFoundationModelsDescriptors` describes the system language model for `NFKModelCatalog`, and
  `NFKFoundationModelsBackend` declares its outputs.

#### Apple's tools and the core's, both ways

- `NFKFoundationTool(tool:)` (`initWithInferenceTool:`) puts any core `NFKInferenceTool` on Apple's
  on-device model, an `NFKBackendTool` among them, so the system model calls a local language,
  speech, or image model.
- `NFKFoundationTool(appleTool:)` takes an app's own Foundation Models `Tool`. Its `GenerationSchema`
  becomes the JSON Schema, and the model's JSON becomes its `Arguments`. `inferenceTool` presents any
  Foundation tool as an `NFKInferenceTool` for `NFKToolLoop`, remote models, and `NFKInferenceServer`'s
  MCP endpoint, waiting on the handler at most `timeout` seconds.
- `NFKFoundationModelsBackend` returns the tools the model ran in a turn under
  `NFKOutputToolInvocations`, with what each made for the app. A failed run reaches the model as an
  error, and a tool turn from the core's conversation keeps its name and its error flag in the
  transcript.

#### The backend describes its model

- `NFKFoundationModelsBackend.modelInfo` reports the context length once it is known and, on
  macOS 27 / iOS 27, the on-device variant's name as its version.

#### Every option is a core request key

- `NFKParameterJSONSchema` constrains generation to a JSON Schema object (object, array, string with
  `pattern` / `const` / `enum`, integer and number with bounds, boolean, `anyOf` / `oneOf`, `$ref` into
  `$defs`); the parsed object rides under `NFKOutputStructured` and its JSON under `NFKOutputText`. A
  keyword outside that subset is refused by path. `NFKParameterChoices` constrains the reply to one of
  its strings. `NFKParameterOutputFormat` is refused, since guided generation needs a schema.
- `NFKParameterTools` declares the tools a request offers, in the `{name, description, parameters}`
  shape the remote backends take; handlers come from the `NFKFoundationTool`s registered on
  `backend.tools` by name, and a request without the key offers every registered tool. A declared
  tool with no handler ends the turn with the call under `NFKOutputToolCalls`, and an assistant
  `tool_calls` message with a `tool` result message in the next request seeds the transcript.
- `NFKParameterTopK`, `NFKParameterTopP`, and `NFKParameterSeed` choose Apple's sampling mode; a
  temperature of zero is greedy decoding.
- `contextSize` on the backend, and a request that needs more tokens than the context holds fails
  before the session runs (macOS 26.4 / iOS 26.4 and later), with both counts under
  `NFKFoundationModelsErrorKey` in the error's `userInfo`. `prepare()` prewarms the model once.

#### Model selection

- `model` on `NFKFoundationModelsBackend` picks the on-device system model (the default) or Apple's
  larger model on Private Cloud Compute (macOS 27 / iOS 27); `useCase` (`general`, `contentTagging`)
  and `guardrails` (`default`, `permissiveContentTransformations`) specialize the on-device model.
  `isReady` and `prepare()` consult the chosen model, and a Private Cloud Compute request below
  macOS 27 fails with `kNFKError_InferenceUnsupported`. A request captures the model when submitted.
- `privateCloudComputeQuota` (macOS 27 / iOS 27) reads the quota whatever `model` is set to:
  `isLimitReached`, `isApproachingLimit`, `resetDate`, and `showLimitIncreaseSuggestion()`; nil in a
  build with an SDK before macOS 27. A reached quota makes the backend not ready, with the reset date
  under `NFKFoundationModelsErrorKey.resetDate`.
  `variantDisplayName` (macOS 27 / iOS 27) names the on-device model's variant. All of it is `@objc`.

#### Failures read like every other engine's

- A Foundation Models failure becomes an error in `NFKInferenceErrorDomain`, so a consumer reads it
  the way it reads one from a remote endpoint or an MLX model, with the framework's own error under
  `NSUnderlyingErrorKey`. A guardrail violation or a refusal is `kNFKError_InferenceRefused`; a rate
  limit or a reached Private Cloud Compute quota is `kNFKError_InferenceRateLimited`, carrying the
  reset date; a context overflow, an unsupported capability, guide, or locale is
  `kNFKError_InferenceUnsupported`; missing assets are `kNFKError_InferenceNotReady`; a Private Cloud
  Compute network failure is `kNFKError_RemoteUnreachable`.
- On macOS 27 a context overflow also carries the two counts under `NFKFoundationModelsErrorKey`,
  which the macOS 26 error does not report; the backend's own preflight is what supplies them there.

#### What stays Swift is written down

- The companion's documentation names the six parts of Foundation Models that carry no request key,
  because they are result builders, macros, or generics: dynamic instructions, profiles,
  `@Generable(name:)`, `ImageReference`, the session's own properties, and
  `transcriptErrorHandlingPolicy`. Each entry names what the contract offers instead, so an
  Objective-C caller knows what it is missing and a Swift caller knows when to open a session
  directly.

#### The provider bridge

- `NFKInferKitLanguageModel` adopts Apple's provider protocols (`LanguageModel` /
  `LanguageModelExecutor`, macOS 27 / iOS 27), so `LanguageModelSession(model:)` runs any
  `NFKInferenceBackend`: a remote endpoint, a converted Core ML model, an MLX model. The session's
  transcript becomes `NFKInputMessages`, its tool definitions `NFKParameterTools`, its schema
  `NFKParameterJSONSchema`, its generation options the sampling keys, and its attached images
  `NFKInputImage`. The job's partial results stream into the executor's channel, and the result's
  `NFKOutputToolCalls` become the channel's tool calls.
- The model reports the capabilities the backend declares: `NFKParameterJSONSchema` is guided
  generation, `NFKParameterTools` is tool calling, `NFKInputImage` is vision.
  `NFKInferKitLanguageModelCapabilities` reads them, is `@objc`, and can be stated by the caller for
  a backend that declares none. The type needs a build with the macOS 27 SDK, which is where the
  provider protocols are; the package floor stays at macOS 26 / iOS 26.

#### Images, reasoning, and usage (macOS 27 / iOS 27)

- `NFKFoundationModelsBackend` reads `NFKInputImage` and `NFKInputImages`, which attach to the
  prompt, and `NFKParameterReasoningEffort`, which becomes `ContextOptions.reasoningLevel`. What the
  model showed comes back under `NFKOutputReasoning` and what the turn cost under `NFKOutputUsage`,
  on the partial results as well as the final one. Below macOS 27 the framework has none of the
  three: the backend leaves the keys out of `supportedParameterKeys` / `supportedInputKeys` and
  refuses a request that carries one, rather than answering without it.
- The provider bridge carries the same three the other way: `ContextOptions.reasoningLevel` becomes
  `NFKParameterReasoningEffort`, the backend's `NFKOutputReasoning` streams into the channel's
  reasoning, and its `NFKOutputUsage` closes the turn with the channel's token counts. A backend
  that reports no counts sends none.

#### Removed

- `NFKFoundationModelsBackend.responseSchema`, `NFKFoundationToolParameter`, and `NFKToolParameterType`.
  `NFKFoundationTool.parameters` is a JSON Schema dictionary. The core keys above replace them; a
  request written for a remote or MLX backend now runs here unchanged.

### Documentation

- Every Objective-C code block in `README.md`, `Docs/examples.md`, and `Docs/inference-guide.md`
  compiles. Fourteen did not: seven called an `-initWithInputs:` initializer that
  `NFKInferenceRequest` does not declare (the single-argument form is `+requestWithInputs:`), two
  typed a backend as `NFKInferenceBackend *` (it is a protocol, so `id<NFKInferenceBackend>`), one
  called `NFKVisionCoreMLBackend` through a `backendWithModelURL:error:` it does not have (the factory
  is `backendWithCompiledModelURL:error:`), one assigned to captured variables inside a block without
  `__block`, one called a method no type declares, and two were fragments of a statement.

## [0.3.1] — 2026-09-15

### Core (`InferKit`)

- Grammar-constrained sampling for the Core ML language backend: `NFKTokenVocabulary`,
  `NFKJSONConstraint` (well-formed JSON with a chosen root), and `NFKChoiceConstraint` (exactly one of a
  fixed set) mask the sampler's logit buffer through an `NFKTokenConstraintCursor`, so sampling and
  greedy decoding alike stay inside the grammar. `NFKCoreMLLanguageBackend` reads the new
  `NFKParameterOutputFormat` and `NFKParameterChoices` request parameters and returns JSON it was asked
  for parsed under `NFKOutputStructured`; the MLX language backend honors the same keys.
- `NFKByteLevelBPETokenizer` reads the `o200k` pre-tokenization (see the gpt-oss entry below).
- Local-runner discovery on `NFKRemoteProvider`: `localProviders` names the four local presets, and
  `availableLocalProviders` / `firstAvailableLocalProvider` probe them and answer with the ones that
  reply, so calling code no longer names the app the user happens to be running.
  `backendForFirstAvailableLocalProviderWithModelName:` is the one-call path to a backend on it, and
  `availableProvidersAmong:timeout:` (concurrent) and `firstAvailableProviderAmong:timeout:` (in order,
  stopping at the first reply) take a list of the caller's own, for another port or another machine.
  `isReachableWithAPIKey:timeout:error:` is the single-address form and the seam the rest go through.
  The two local calls have completion-handler forms, which Swift imports as
  `probeAvailableLocalProviders()` and `probeFirstAvailableLocalProvider()`.
- `NFKRemoteProvider` compares by value (identifier, base, protocol, key requirement), so a discovered
  provider is recognized as the preset it came from. Each preset getter builds a new instance, which
  identity comparison read as a different provider.

### InferKitMLX (companion)

#### Every backend declares the keys it reads

- Each backend implements the core protocol's `supportedParameterKeys` and `supportedInputKeys`, so a
  caller reads what an engine acts on: the language backend declares the core sampling keys,
  `NFKParameterJSONSchema`, `NFKParameterOutputFormat`, `NFKParameterChoices`, and every
  `NFKMLXGenerationParameterKey`; Gemma 3 declares its image input; an audio model declares
  `NFKInputAudio` and no parameters. The Foundation Models provider bridge reads the declarations to
  report what a session may ask of the backend.
- The closure backends take the keys their closures read, since the class cannot know them:
  `NFKMLXModuleBackend` and `NFKMLXMattingBackend` gain `forwardInputKeys` / `forwardParameterKeys` on
  the request-aware initializer, and `NFKMLXDiffusionBackend` gains `encodedInputKeys` /
  `encodedParameterKeys`; each unions them with its own. `NFKMLXTensorBackend` derives its inputs from
  the configured ports. AdaIN declares `NFKInputControl` and `NFKParameterStrength`, SAM declares
  `NFKSAMPointKey`, and text-to-image declares the prompt pair with `NFKParameterWidth` /
  `NFKParameterHeight`.

#### Fine-tuning is reachable, and a frozen backbone stays frozen

- `NFKMLXWeights`, `NFKMLXQuantization`, and `NFKMLXError` are public. `NFKMLXWeights.save` is the
  output of every fine-tune and the input of the model's own `weightsURL:` factory, and it was
  internal: the customization recipes in `Docs/examples.md` compiled only because the examples target
  imports the package `@testable`, so an app that linked InferKitMLX could train a model and not write
  the result. Quantization is public for the same reason. The LoRA guidance is to merge at float
  precision and quantize afterward, which a consumer could not do. The error type is public because a
  public call that documents what it throws has to let a caller act on it.
- `Examples/MLXCustomizationExamples.swift` holds the customization snippets and imports
  `InferKitMLX` without `@testable`, so a recipe that slips back behind `internal` breaks the build
  rather than being found by a consumer.
- A training run leaves every fully frozen subtree in evaluation mode. `train(true)` sets the flag on
  every module in the tree and freezing does not touch it, so a frozen `BatchNorm` normalized with the
  batch's own mean and variance and folded them into the running statistics it was released with.
  `NFKMLXWeights.save` writes those statistics, so a head-only fine-tune over a pretrained
  convolutional backbone shipped the damage in the checkpoint. A subtree with no parameters at all
  follows its parent, so a dropout inside the trainable group still drops. No shipped recipe reached
  the defect; every head-only recipe over a BatchNorm backbone would have.
- A run over a model with no trainable parameter left throws `NFKMLXError.nothingToTrain` instead of
  reporting a loss curve for an update that changes nothing. A LoRA predicate that matched no layer
  leaves exactly that state.
- `NFKMLXTrainingCheckpoint` clamps `everySteps` to at least one. The loop writes on
  `(step + 1) % everySteps`, which trapped on zero.

#### Depth Anything 3, complete

- The port built only the DualDPT depth branch and dropped 168 of the 437 released tensors. It now
  builds and loads the whole model on all three sizes, and every released tensor is consumed.
- The aux branch predicts the ray map: its own four fusion blocks over the same reassembled pyramid, a
  per-level neck of five convolutions, and a per-level head to seven channels — six Plücker channels and
  a confidence. Inference reads the finest level, which stays at the fusion resolution rather than being
  interpolated to the image size, as the reference does.
- The camera decoder predicts the camera from the last hook's camera token (a translation, a scalar-last
  quaternion, and two fields of view), and the camera encoder turns a known camera into the token the
  backbone reads in place of its learned one.
- The aux head carries a **shared module instance**: the reference splices one `nn.LayerNorm` into all
  four `output_conv2_aux` Sequentials, and PyTorch deduplicates it in the state dict under level 0.
  Reading that absence as an unlearned norm scored the ray logits 0.9991 against 0.9999999999.
- The reference carries two Block implementations with different LayerNorm epsilons — the backbone's
  defaults to 1e-6, the camera encoder's to torch's 1e-5 — so the epsilon is now a parameter.
- New: `NFKMLXDepth3Estimator` (`@objc`) with `cameraForImage:error:`, the camera-encoder conditioning
  path, and a Swift-only `rays(for:)`; the `@objc` value type `NFKMLXDepth3Camera`.

#### RT-DETRv2

- `NFKMLXRTDetr` runs the RT-DETRv2 releases. v2 changes the deformable decoder's sampling and nothing
  else: `NFKMLXRTDetrConfiguration` gained `decoderOffsetScale` and `decoderMethod`, the latter an
  `@objc` enum `NFKMLXRTDetrSamplingMethod` whose `.discrete` case samples the nearest cell with a
  clamp rather than interpolating.
- Every released v2 configuration repeats its RT-DETR namesake's geometry and states the RT-DETR
  sampling settings, so `.v2R18VD` / `.v2R34VD` / `.v2R50VD` / `.v2R101VD` are their v1 counterparts and
  the releases differ only in their trained weights. All four are at reference parity, and a tiny
  configuration measures the discrete path that no release exercises.

#### ViTPose

- `NFKMLXVitPose` (`@objc`) is the modern pose estimator beside SimpleBaseline: a plain ViT backbone
  under either released decoder, at reference parity against transformers' own
  `VitPoseForPoseEstimation` on `vitpose-base-simple` and `vitpose-base`.
- The decode is DARK, not the classic quarter-cell shift: the heatmap is blurred, logged, and its peak
  refined by one Newton step against the local derivative and Hessian.
- Three load-bearing facts: the patch-embedding convolution pads by two (which leaves the patch count
  alone at the trained geometry, so a plain patchify loads cleanly and samples two pixels early); the
  position table's class-token row is added to every patch as a constant bias; and the release's own
  decode passes `kernel=11`, so the Gaussian radius is 5 rather than the callee signature's 3.
- A `vitpose-plus-*` release routes its feed-forward through per-dataset experts and is refused rather
  than loaded into a dense stack.

#### DDColor

- `NFKMLXDDColor` (`@objc`) is the modern colorizer beside the 2016 and 2017 ports: a ConvNeXt-L
  encoder, a spectral-normalized U-Net, and a Mask2Former-style decoder whose 100 learned color queries
  become per-pixel attention maps. At reference parity against the authors' own `DDColor` on the
  released weights, first numeric run, every seam at or above 0.99999999984.
- The loader fuses the spectral normalization the way the weight-norm fusions elsewhere fuse `g·v/‖v‖`.
- Two reference quirks are reproduced: `forward_features` calls each `norm{i}` for its hook's side
  effect only, so the trunk carries the un-normalized stage output forward; and a `custom_conv_layer`
  Sequential's ReLU slot still consumes its index, so a BatchNorm after an activation lands at 2.

#### SmolVLM2's other sizes

- The port read one release's geometry from frozen presets and one `model.safetensors`. It now reads
  every axis from the release's own `config.json` — the vision tower, the decoder, the pixel-shuffle
  factor, the image token, and the tiling from `preprocessor_config.json` — settles the tied head from
  the weights rather than the config, and loads through the shard-index-aware reader.
- `NFKMLXSmolVLM.Release` carries what a release states, and the tokens one tile expands to are derived
  from the geometry rather than fixed at 64.
- SmolVLM2-256M and SmolVLM2-2.2B are both at reference parity. The 2.2B config states no
  `num_attention_heads`, so the language reader now derives the head count from `head_dim` rather than
  falling back to 16; transformers derives 32, and the wrong count would have loaded silently.

#### YOLOv9 through YOLO26

- `NFKMLXYOLOGenerations` (`@objc`) runs every YOLO generation after the shipped v8: YOLOv9, YOLOv10,
  YOLO11, YOLOv12 and YOLO26, at every released size — twenty-six checkpoints, all at reference parity
  against ultralytics over the full pre-suppression tensor.
- The releases are built from the reference's own layer rows (`NFKYOLONode`, `NFKYOLOGraphs`) rather
  than written out one graph at a time, so every module lands at the reference's index and a released
  checkpoint loads with a remap only inside the detection head.
- New blocks: v9's GELAN set (`RepNCSPELAN4`, `ELAN1`, `RepCSP`, `RepConv`, `SPPELAN`, `AConv`,
  `ADown`, and the `CBLinear` / `CBFuse` branch YOLOv9e keeps at inference), v10's `SCDown`, `PSA`,
  `C2fCIB`, `CIB` and `RepVGGDW`, YOLO11's `C3k2` / `C3k` / `C2PSA`, and YOLOv12's `A2C2f` area
  attention.
- Three details are stated only by the released checkpoints, not by the current reference source:
  YOLOv12's positional-encoding convolution carries a bias, YOLO26's `SPPF` drops its narrowing
  activation and adds the input, and the end-to-end heads select over anchor-and-CLASS pairs so one
  anchor is reported twice when two classes clear the threshold.
- `NFKYOLOConv` gained `groups`, `activates` and `bias` parameters, all defaulted to the v8 behavior.

#### The successors of the older shipped image models

Each entry is the newer network the same authors published. The older model stays, because checkpoints
exist only for it.

- `NFKMLXISNet` (`@objc`, `isnet`) is IS-Net from the DIS project, U²-Net's successor. The Residual
  U-blocks are U²-Net's unchanged, so `NFKU2NetRSU` and `NFKMLXU2Net.remapReferenceKey` carry over and a
  released `.pth` loads directly. What differs: a stride-2 stem with no norm and no activation, wider
  stages, and six separate side maps with no fusion convolution.
- `NFKMLXHAT` (`@objc`, `hat-x4` / `hat-l-x4` / `real-hat-gan-x4`) is HAT, SwinIR's successor. It reuses
  `NFKSwinOps` and `NFKSwinWindowAttention`, and adds a channel-attention convolution branch inside every
  block and an overlapping cross-attention block closing every group. The reference's own arithmetic
  leaves negative entries in the overlapping relative-position index and relies on PyTorch reading them
  from the end of the bias table; the port takes the index modulo the table size and the parity test
  compares both index tables against the checkpoint's own buffers.
- `NFKMLXAdaIN` (`@objc`, `adain`) is arbitrary style transfer, where `NFKMLXStyleTransfer` bakes one
  style per checkpoint. The content image is `NFKInputImage`, the style image is `NFKInputControl`, and
  the core's `NFKParameterStrength` blends the two. `NFKMLXModuleBackend` gained a request-aware
  `forward` for it.
- `NFKMLXZeroDCEPlus` (`@objc`, `zero-dce-plus`) is Zero-DCE++: depthwise-separable convolutions, one
  shared curve reused across all eight iterations, and an estimator run at a twelfth of the resolution.
- `NFKMLXRealESRGAN` gained the two later compact releases, which run `SRVGGNetCompact` rather than
  RRDBNet (`.generalX4V3`, `.animeVideoV3`).
- The CLIP towers load MetaCLIP's released weights through the same variants, at reference parity
  against the same transformers path pointed at `facebook/metaclip-b32-400m`.
- `NFKMLXU2Net` and `NFKMLXISNet` call `train(false)` after loading. MLXNN modules start in training
  mode, and a `BatchNorm` left there normalizes over the plate instead of reading its released running
  statistics. U²-Net's measured parity rose from 0.99918 to 0.9999993 once it was fixed, and its test
  thresholds moved with it.

#### Stable Diffusion 3 / 3.5 and FLUX.1

- `NFKMLXSD3TransformerNet` is the Stable Diffusion 3 MMDiT (diffusers `SD3Transformer2DModel`), the
  dual-stream multimodal diffusion transformer of the SD3 / SD3.5 text-to-image models. Image and text
  tokens each carry their own projections, feed-forward, and adaptive-norm modulation, with attention
  over the concatenation. The SD3.5 additions are covered: RMS query/key normalization and, on
  SD3.5-medium (MMDiT-X), dual attention (a second image-only self-attention on the first thirteen
  layers). At reference parity against diffusers at a tiny random configuration (velocity cosine
  0.9999999999999865, patch-embed seam 0.9999999999999942). Presets: `.sd3Medium`, `.sd35Medium`,
  `.sd35Large`; `configuration(fromHuggingFace:)` reads a release's `transformer/config.json`, and
  `loadWeights(into:from:)` loads the release shards (the patch-embed convolution transposed to NHWC).
- `NFKMLXFluxTransformerNet` is the FLUX.1 transformer (diffusers `FluxTransformer2DModel`), with the
  double-stream MMDiT blocks and the single-stream parallel-attention/MLP blocks over an axial rotary.
  The guidance-distilled `[dev]` and four-step `[schnell]` variants are both configured. At reference
  parity against diffusers at a tiny random configuration (velocity cosine 0.9999999999998679). Presets
  `.dev` / `.schnell`; a config reader and shard loader as above.
- `NFKMLXSD3Pipeline` and `NFKMLXFluxPipeline` chain each transformer with the rectified-flow schedule
  and the autoencoder (the shared `NFKMLXSDAutoencoder`: SD3's VAE keeps the quant convolutions, FLUX's
  drops them). SD3 runs classifier-free guidance; FLUX takes the guidance embedding (`[dev]`) or none
  (`[schnell]`). Each is validated by a weight-free glue test on matching tiny configurations, with the
  FLUX latent packing (`pack` / `unpack`) round-tripped. `NFKMLXFlowMatchScheduler` gained `.sd3`,
  `.flux`, and `.fluxSchnell` presets.
- The released sizes are held to the module by shape against their transformers' own safetensors
  headers: SD3.5-large (1227 tensors), SD3.5-medium (909, the dual-attention path), FLUX.1 [schnell]
  (1156), FLUX.1 [dev] (1160), each 0 missing, 0 mismatched, 0 unaccounted.
- `NFKMLXSD3ControlNetNet` / `NFKMLXSD3ControlNetPipeline` add the Stable Diffusion 3 ControlNet
  (diffusers `SD3ControlNetModel`): a partial MMDiT that steers a generation with a spatial control
  image and emits per-block residuals the base transformer injects (`blockControlnetHiddenStates`,
  threaded into `NFKMLXSD3TransformerNet`, nil for plain text-to-image). Both released shapes are
  configurable — the InstantX dual-stream ControlNets and Stability's official SD3.5-large 8B
  single-stream ControlNets. At reference parity against diffusers (residuals 0.99999999999999, base
  transformer with them injected 0.9999999999999859).
- `NFKMLXFluxControlNetNet` / `NFKMLXFluxControlNetPipeline` add the FLUX.1 ControlNet (diffusers
  `FluxControlNetModel`): a partial FLUX transformer emitting double- and single-block residuals the base
  transformer injects (`controlnetBlockSamples` / `controlnetSingleBlockSamples`; the union control-type
  embedding and the `input_hint_block` full-resolution-image pyramid both supported). At reference parity
  against diffusers (residuals 0.99999999999999, base transformer with them injected 0.9999999999999251;
  the hint variant 0.9999999999999771).

#### Released sizes

Every shipped family now covers every size its authors released, each with a configuration preset, a
case on the family's `@objc` variant enum, the full factory set, and a registered name. A size whose
checkpoint is a modest download is measured at reference parity; a size too large to run here is held to
the module by shape against its released safetensors headers (`Tools/validation-assets/shapes.py`,
`NFKMLXReleasedSizesTests`). The measured numbers are in `Docs/model-parity.md`.

- Whisper `base`, `large` (fits large-v1 and large-v2), and `largeV3Turbo` (large-v3's encoder over a
  4-layer decoder), each at an exact greedy token match.
- SAM `vitL` and `vitH` (encoder cosine 0.9999980 and 0.9999967, binary mask agreement 1.0); SAM 2
  Hiera `small` (FPN levels 0.9999999999996 / 0.999999999998), so all four Hiera sizes are at parity.
- Depth Anything 3 `base` and `large` (`NFKMLXDepth3Variant`, registered as `depth-anything-3-base` /
  `-large`; every hooked feature ≥ 0.99999999999, the depth mean-removed 0.99999999999 / 0.99999999998).
- NAFNet `siddWidth64` and `goProWidth64` (the REDS geometry trained on GoPro), 0.99999986 and
  0.9999999966.
- SwinIR `classicalX2`, `lightweightSRX3`, `lightweightSRX4`, and the two real-world ×4 releases,
  `realWorldX4Medium` (the reference's `nearest+conv` upsampler) and `realWorldX4Large` (240 wide, nine
  six-block groups, the `3conv` residual connection), every one ≥ 0.9999999999993.
- Robust Video Matting `resNet50` (`NFKMLXRVMVariant`, `robust-video-matting-resnet50`): the
  torchvision bottleneck backbone with its last stage dilated, tapped through
  `NFKMLXResNetBackbone.taps`, LR-ASPP 2048 → 256, and no ImageNet normalization on this encoder, as
  the reference; alpha 0.99999999995, foreground 0.9999999999997.
- RT-DETR `r18vd`, `r34vd`, `r101vd` (`NFKMLXRTDetrVariant`; the two smaller run basic blocks and
  fewer decoder layers, the 101 a 384-wide encoder), logits ≥ 0.99999999998 over the reference's
  selection.
- RF-DETR `nano`, `small`, `medium`, `large` (`NFKMLXRFDetrVariant`; the later releases run a patch-16
  DINOv2 at 384 / 512 / 576 / 704 with two windows), logits ≥ 0.99999999988.
- SNAC `music32kHz` and `music44kHz`: four codebooks at strides 8/4/2/1 and a 32-frame windowed
  attention at the bottleneck (`NFKSNACLocalAttention`, rotary over the window positions), which the
  24 kHz speech model omits; codes 60/60 exact, reconstruction ≥ 0.9999999999998.
- Hybrid Transformer Demucs `sixStem` (`htdemucs_6s`: guitar and piano after the four base stems; the
  release sets `bottom_channels` to 0, so it carries no channel samplers and runs its cross-transformer
  at the encoder's own width) and `NFKMLXHTDemucsBag` for the fine-tuned `htdemucs_ft` release (four
  checkpoints combined by per-source weights, `backendWithFineTunedWeightsURLs:error:`); both
  0.99999999999995.
- CLIP `vitB16`, `vitL14`, `vitL14At336` (`NFKMLXCLIPVariant`), and every SigLIP 2 release
  (`NFKMLXSigLIP2Variant`: base at patch 16 / 32, large, so400m at patch 14 / 16, giant-opt, each at its
  released resolutions; the giant-opt text tower projects 1152 → 1536), registered under their release
  names.
- Language presets `qwen3_14B`, `qwen3_32B`, `gemma2_9B`, `gemma2_27B`; `NFKMLXLanguage.configuration(fromJSON:)`
  reads a config already parsed, which is what a multimodal release's `text_config` needs.
  `NFKMLXQwen3VL` gained `visionNet(directoryURL:)`, `decoderConfiguration(directoryURL:)`, and
  `decoder(directoryURL:)`, reading the release's own `config.json` and sharded weights (the 30B-A3B's
  fused experts split into the module's gate and up projections). Structurally verified: Qwen3 14B /
  32B, Qwen3-Embedding 4B / 8B, Qwen3-VL 4B / 8B / 32B / 30B-A3B, Gemma 3 12B / 27B, Gemma 2 9B / 27B,
  SigLIP 2 ×14, Gemma 3n E4B, each with 0 missing, 0 mismatched, 0 unaccounted.
- Gemma 3n E4B measured at bf16 on both sides (logit cosine 0.99989, argmax 5/6); the E2B, exact at
  float32, reads the same 0.99989 at bf16, which is the rounding floor the E4B is held to.
- Added `NFKMLXGPU.metalLibraryURL`: the Metal library MLX will load at its first evaluation, found
  the way its own loader looks (colocated `mlx.metallib`, the `mlx-swift_Cmlx.bundle` beside the main
  bundle, in any loaded bundle, or as a framework, then `Resources/default.metallib`), or nil when
  none is there. MLX needs the library whether or not anything runs on the GPU and a missing one
  surfaces only at the first evaluation, so this is the check to run before the first array is
  touched. Objective-C reads the same class property.
- Added `Tools/mlx-metallib.sh`: SwiftPM cannot compile Metal shaders, so the script compiles
  mlx-swift's kernels with `xcrun metal` and places `mlx.metallib` beside the SwiftPM test binary,
  the first place MLX's loader looks. `swift test` on the InferKitMLX package then runs every test in
  all three test targets instead of only the pure-Foundation ones (measured: 1192 run, 6 opt-in
  probes skipped, 0 failures).
- Fixed: `swift test` on the InferKitMLX package aborted at the first test that reached MLX without a
  Metal library, truncating the run with "0 failures" printed for what had run. Every test, setup,
  teardown, and shared helper that constructs a module, seeds, clears the cache, reads the device, or
  loads a record now skips when `NFKMLXGPU.metalLibraryURL` is nil, so without the script the leg
  exits 0 with the MLX-dependent tests reported as skipped and the pure-Foundation tests (pickle,
  zip, GGUF, chat templates, schedulers, configuration readers) still executed. The guard reads the
  library's presence, not the build directory, so the xcodebuild schemes run exactly what they ran
  before and a `swift test` with the library placed runs everything.
- Fixed: SwinIR's classical reconstruction tail activated with a plain ReLU where the reference's
  `conv_before_upsample` uses a leaky ReLU at 0.01. On the released classical ×4 through the 8-bit
  backend bridge the mean pixel difference falls from 0.0037 to 0.00136 (×3 from 0.0036 to 0.00119, ×8
  from 0.0035 to 0.00095); the lightweight release has no such tail and is unchanged.

#### Gemma 3n

- `NFKMLXGemma3n` runs Gemma 3n tri-modally from a release directory, at reference parity on the
  released E2B weights for every stage. It is a distinct architecture rather than a Gemma 3 variant:
  the decoder (`NFKMLXGemma3nNet`) carries **AltUp**, which makes the residual stream four parallel
  copies with a learned per-token map predicting them before each block and correcting them after;
  **LAuReL**, a rank-64 detour beside the attention residual; **per-layer embeddings**, a second wide
  table giving every layer its own slice, gated into the inactive copies; and **activation sparsity**,
  which holds the first ten layers' feed-forward gates at zero below a per-token Gaussian cutoff.
  Attention runs at scale 1.0, the values carry an unweighted normalization, and the trailing
  `num_kv_shared_layers` compute no keys or values at all, reusing the last non-shared layer of their
  own kind. Measured: every one of the 30 hidden states 1.0000000000, logit cosine 0.9999999999943566,
  and the cached greedy continuation 11/11 token for token; a tiny record additionally pins every
  mechanism and both attention kinds.
- `NFKMLXGemma3nAudioNet` is the Universal Speech Model Conformer: two strided convolutions under a
  **cumulative group normalization**, then twelve blocks of feed-forward, chunked attention with a
  Transformer-XL relative-position shift, a causal depthwise convolution, and a second feed-forward,
  with the activation clamp applied at inference. Released-weight parity: front end
  0.9999999999999402, first block 0.9999999999998025, encoded 0.9999999999999257.
- `NFKMLXGemma3nVisionNet` is **MobileNetV5-300M**, a convolutional encoder the release reaches
  through `timm`: edge residuals, universal inverted residuals, and multi-query attention over the
  feature map, joined by a multi-scale fusion adapter. Padding is TensorFlow's `SAME`, asymmetric at
  stride two. Released-weight parity: stem 0.9999999999996717, every stage ≥ 0.9999999999571081,
  fused grid 0.9999999999981896.
- `NFKMLXGemma3nModel` splices the towers into the prompt in two stages — a hard per-modality
  embedding of the placeholder ids, then the soft tokens over them. End to end on the released E2B the
  prompt reproduces the release processor's 272 ids exactly, the argmax matches at **272/272** fused
  positions, the last-16 logit cosine is 0.9999999999785188, and the cached greedy continuation
  reproduces the reference's caption token for token.
- `NFKMLXGemma3nBackend` reads `NFKInputPrompt` / `NFKInputMessages` with `NFKInputImage` or
  `NFKInputAudio` beside them, honors temperature / top-p / max-tokens / seed, and streams through a
  submitted job. `NFKMLXGemma3nAudioFeatures` is the mel front end (HTK's mel scale with no area
  normalization, frames cut one sample longer than the window, the transform at twice its length),
  measured at 0.999999999999857. From Objective-C: `[NFKMLXGemma3n backendWithDirectoryURL:error:]`,
  `gemma3nWithDirectoryURL:error:`, `answerForImage:question:error:`, `answerForQuestion:error:`.
- `NFKMLXGemma3Language.configuration(fromHuggingFace:)` still refuses a `gemma3n` config, which now
  names the reader that takes it rather than only saying no.

#### Gemma 3

- `NFKMLXGemma3` runs the Gemma 3 line end to end from a release directory. The text decoder
  (`NFKMLXGemma3Net`: `(1 + w)` RMS norms, sandwich blocks, five sliding-window layers to one
  full-attention layer at a local and a global rotary base, the 4B's 8× linear rotary scaling on the
  full layers, per-head QK norm, GeGLU, a tied head) is at reference parity on the released 270M, 1B,
  and 4B against transformers' own Gemma 3 (every hidden state exact; logit cosine 0.99999999999368,
  0.99999999999821, and 0.99999999999735; the greedy continuation through the cache token for token). A
  tiny record pins the 4-position sliding window, the linear rotary scaling, both soft-caps, and the
  cached step-by-step decode against a teacher-forced pass (worst step 1 − cosine 6.7e-8).
- `NFKMLXGemma3Backend` generates through a hybrid key-value cache (`NFKMLXGemma3Cache`: unbounded for
  the full layers, bounded to the window for the sliding ones), streams each token through a submitted
  job, honors cancellation between tokens, renders `NFKInputMessages` through the release's own Jinja
  chat template (token-exact against `apply_chat_template`), and takes `NFKInputImage` beside the text
  on the multimodal 4B. `NFKMLXGemmaLanguage.backend(directoryURL:)` routes a `gemma3` / `gemma3_text`
  release here. Objective-C: `backendWithDirectoryURL:error:`, `gemma3WithDirectoryURL:error:`,
  `answerForImage:question:error:`, `answerForQuestion:error:`.
- The multimodal 4B: `NFKMLXGemma3VisionNet` (SigLIP so400m at 896×896, reusing the shared SigLIP
  encoder with row-major positions), `NFKMLXGemma3MultimodalProjector` (a 4×4 average pool of the 64×64
  patch grid to 256 soft tokens, a Gemma norm, one `[1152, 2560]` matrix), the processor's
  `\n\n<start_of_image>` + 256 soft tokens + `<end_of_image>\n\n` expansion done in the text before
  tokenizing (the newlines merge with their neighbours' into one token), and the reference's
  bidirectional attention among an image's tokens (`NFKMLXGemma3Masks`) — the full
  `Gemma3ForConditionalGeneration` chain at reference parity on the released weights (vision tower
  0.99999999875, soft tokens 0.99999999971, the fused decoder's argmax 275/275 with every layer
  ≥ 0.99999995, the greedy continuation token for token; see `Docs/model-parity.md`).
- The loader reads both checkpoint layouts: the released files' transformers 4.x naming
  (`language_model.model.`, `vision_tower.vision_model.`, `multi_modal_projector.`) and the 5.x
  `model.`-nested one.
- `NFKMLXGemmaTokenizer` matches a release's `added_tokens` (`<bos>`, `<start_of_turn>`,
  `<start_of_image>`, `<image_soft_token>`, …) as literals before the merge, as the reference does, and
  `decode(_:skipSpecial:)` leaves the markers out; `specialIds` lists them.
- `NFKMLXGemma3EncoderNet` (EmbeddingGemma's backbone) is now built on the decoder's blocks, and its
  bidirectional window is the reference's exclusive bound `span / 2 + 1` (257 for the released 512),
  where it had used the span itself — measured at a tiny configuration whose sequence exceeds the
  window (last hidden cosine 0.99999999999967); no EmbeddingGemma input had reached either number.

#### MetricGAN+

- `NFKMLXMetricGANPlus` runs MetricGAN+ (speechbrain, Apache-2.0), a two-layer bidirectional LSTM
  magnitude mask over `log1p(|X|)` frames with a per-bin learnable sigmoid, at reference parity on the
  released weights against speechbrain's own `SpectralMaskEnhancement` (features 1.0, mask 1.0000001,
  enhanced waveform 1.0000001). Registered under `metricgan-plus`.
- `NFKMLXComplexSTFT` gained `zeroPadded` (speechbrain's `pad_mode="constant"`, where `torch.stft`
  reflects) and a `length` on both inverses (`torch.istft`'s `length`, which keeps the last frame's
  tail past the center trim); the default behavior is unchanged.

#### CMGAN

- `NFKMLXCMGAN` runs CMGAN (ruizhecao96/CMGAN, MIT), a conformer metric GAN's generator: a dense
  encoder, four two-stage (time, frequency) conformer blocks with Shaw's relative position embedding,
  and magnitude-mask + complex-residual decoders over a `mag^0.3` compressed spectrogram, at reference
  parity on the released checkpoint (every seam ≥ 0.9999998, enhanced waveform 0.99999994). Registered
  under `cmgan`.

#### FRCRN

- `NFKMLXFRCRN` runs FRCRN SE 16K (ClearerVoice, Apache-2.0), a frequency-recurrent complex CRN: two
  complex UNets over a conv-STFT with frequency-recurrent FSMN memories, complex squeeze-excites, and
  a time FSMN bottleneck, the mask `tanh(unet2) + tanh(unet1)` as a complex product, at reference
  parity on the released weights (every seam ≥ 0.99999994, enhanced waveform 1.0). The backend
  reproduces the reference decode path's zero-padding grid. Registered under `frcrn`.
- `NFKMLXComplexSTFT` gained `centered: false` (a convolutional STFT with no padding); the default
  behavior is unchanged.

#### MossFormer2 SR

- `NFKMLXMossFormer2SRNet` runs MossFormer2 SR 48K (ClearerVoice, Apache-2.0), speech
  super-resolution: the HiFi-GAN log-mel, the shipped MossFormer2 backbone as a mel-to-mel restorer,
  a Snake HiFi-GAN generator, and the decode path's `bandwidth_sub` post-process (Butterworth
  low-pass / high-pass under `filtfilt`, ported in double precision), at reference parity on the
  released weights (mel 1.0, backbone 1.0, generator 0.9999999999987, substitution 1.0, end to end
  0.9999999999992). Registered under `mossformer2-sr`; `backendWithDirectoryURL:error:`.
- `NFKMLXMossFormer2Configuration.superResolution` configures the SE MaskNet as the SR backbone, and
  the BigVGAN mel front end takes its geometry as parameters.

#### NU-Wave 2

- `NFKMLXNUWave2` runs NU-Wave 2 (maum-ai, BSD-3), diffusion bandwidth extension to 48 kHz: a noise
  predictor of short-time Fourier convolutions with BSFT band modulation, sampled by the released
  eight-step logSNR DDIM from seeded noise (`NFKParameterSeed`), at reference parity on the official
  checkpoint from the reference's own start noise (every seam and every step 1.0). Registered under
  `nuwave2`.

#### Apollo

- `NFKMLXApollo` runs Apollo (JusperLee, CC-BY-SA-4.0 code and weights), music restoration of
  lossy-codec artifacts at 44.1 kHz: an 80-band split of a 20 ms STFT, six band-sequence layers (a
  rotary transformer across the bands, a depthwise convolutional block along time), and GLU band
  heads, at reference parity on the released weights (band features 0.9999988, every band-sequence
  layer 1.0, restored waveform 0.9999973). Registered under `apollo`.

#### Schema-constrained decoding

- `NFKMLXJSONSchemaConstraint` constrains generation to a JSON Schema, so the keys, the types, the
  enumerations, and the array bounds are guaranteed as well as the syntax. `NFKMLXJSONSchema` compiles
  the schema (`type` as a name or a list, `properties` / `required` / `additionalProperties`, `items` /
  `minItems` / `maxItems`, `enum` / `const`, `anyOf` / `oneOf`, `$ref` into `$defs` or `definitions`
  with recursion; an empty schema admits any value) into nodes the byte-level engine walks. An `anyOf`
  keeps every alternative alive until the bytes decide; keys are written in any order and an object
  closes only once its required keys are present. A keyword the grammar cannot enforce byte by byte is
  ignored when it only narrows content (`pattern`, `minimum`, `minLength`) and refused at compile time
  when it changes what is admissible (`allOf`, `not`, `if`).
- `NFKMLXGenerationOptions.jsonSchema` carries it, and `NFKMLXLanguageBackend` fills it from the
  core's `NFKParameterJSONSchema` request parameter — the key the remote backends read — so a
  structured-output request is engine-agnostic. A schema the grammar cannot enforce is an error rather
  than a silently unconstrained run.
- JSON that was asked for (a schema or `outputFormat`) now comes back parsed under `NFKOutputStructured`
  beside `NFKOutputText`, as the remote backends return it.

#### Qwen2-MoE

- The dense decoder reads `qwen2_moe` (Qwen1.5-MoE-A2.7B, Qwen2-57B-A14B): the routed feed-forward plus
  a shared expert every token runs, gated by `sigmoid(shared_expert_gate(x))` and summed with the routed
  output. Its releases leave the routing weights unnormalized, which the reader defaults for this type,
  and carry query/key/value biases (`qkv_bias`, true by default and absent from the released config).
  Reference parity against transformers' own `Qwen2MoeForCausalLM` at a tiny configuration: every hidden
  state exact, logit cosine 0.9999999999999813.
- Dense Qwen2 releases load: their config carries no `attention_bias`, and the reader now defaults the
  bias to true for `qwen2` as the architecture does, where the previous default refused their bias
  tensors at load.

#### gpt-oss

- The dense decoder reads `gpt_oss` (gpt-oss-20b, Apache-2.0): layers alternating a sliding window with
  full attention, a learned attention sink per head (the softmax is written out for it), biases on every
  attention projection and the router, fused interleaved experts with biases and the clamped SwiGLU,
  and YaRN whose correction band is left fractional (`NFKMLXRoPEScaling.truncatesCorrectionRange`).
  Reference parity against transformers' own `GptOssForCausalLM` at a tiny configuration: every hidden
  state exact, logit cosine 0.9999999999999721.
- The released MXFP4 experts stay packed: the `_blocks` bytes viewed as `uint32` are MLX's `mxfp4`
  words as stored, measured against MLX's own decode and against transformers' decode of the real
  released bytes (worst difference 0.0), and `gatherQuantizedMM` runs them in `mxfp4` mode. A release
  declaring `quant_method: mxfp4` loads at `.checkpoint` precision, so the 20B is 13.8 GB resident.
  `NFKLMQuantizedSwitchLinear` carries its mode; a saved checkpoint records `bits:groupSize[:mode]`.
- `NFKByteLevelBPETokenizer` gains the `o200k` pre-tokenization (digit runs of at most three, words
  split by their case pattern, case-insensitive contractions), and the language backend's release
  tokenizer reads a `tokenizer.json`-only release, choosing the pattern from its `Split` regex. Token-exact
  against the `tokenizers` library on gpt-oss's o200k_harmony.

#### Measurements

- Speculative decoding on a bandwidth-bound target (Qwen3-4B at bf16 drafted by the 0.6B) runs at 0.57×
  the plain wall clock with 0.435 acceptance, so it stays off by default; at bf16 the speculative and
  plain greedy runs can part at a near-tie (the target's own top two, margin 0.125), where at float32
  they are identical.

#### Key-value cache: keys grouped per channel

- `NFKMLXKeyValueCache.Quantization` gains `keyAxis`. `.sequence`, now the default, groups each key
  channel over `groupSize` consecutive positions (KIVI's axis) and holds the positions of the unfinished
  group in full precision; `.headDimension` is the previous per-position layout. Values stay per
  position. The window and rollback work over groups, a rollback that cuts into a packed group returns
  its surviving positions to the residual, and a saved prompt cache records the axis (an older file
  loads as the layout it was written with). From Objective-C, `cacheQuantizationPerChannelKeys`
  (default true) selects it.
- Measured on the released Qwen3-0.6B. Per position, 8-bit tracked the reference record on a short
  prompt (cosine 0.99956, continuation 16/16) but 4-bit collapsed (0.577 at group 64, 0.928 at group
  32), and the keys' 4-bit reconstruction error was 0.133 per position against 0.045 per channel while
  the values barely differed by axis. Over a 132-token prompt against the float cache, 8-bit per-channel
  keys reproduce it (last-logit cosine 0.99997, the 24-token greedy continuation exact) where 8-bit
  per-position read 0.994; 4-bit per-channel reads 0.994 (group 64) and 0.997 (group 32) where
  per-position read 0.68 and 0.97.

### Changed

- The quantized key-value cache groups keys per channel by default
  (`NFKMLXKeyValueCache.Quantization.keyAxis` is `.sequence`; from Objective-C,
  `cacheQuantizationPerChannelKeys` defaults to true). Source stays compatible because the initializer
  defaults the new argument, and a run at the same bit width and group size produces different logits.
  `.headDimension` selects the previous per-position layout.
- `NFKMLXTrainer` keeps every fully frozen subtree in evaluation mode for the whole run. A fine-tune
  over a frozen `BatchNorm` backbone produces different weights than before, with the backbone's
  released normalization statistics intact.
- `NFKMLXTrainer.train` throws `NFKMLXError.nothingToTrain` for a model with no trainable parameter,
  where it previously returned a loss curve for an update that changed nothing.
- `NFKMLXError` is public and gains cases as the package grows. A `switch` over it includes
  `@unknown default`.
- `NFKMLXJSONSchemaConstraint.startValue(_:node:byte:)` compiles with optimization disabled.
  Xcode 27's Swift 6.4 optimizer aborts on it, so every Release build of InferKitMLX failed,
  including a consumer's own. The attribute comes off once the compiler is fixed.

### Documentation

- "At reference parity" in this release's model documentation describes inference. From 0.4.0 a model
  reaches parity only when its customization path also ships end to end, or its entry names why it
  cannot. No model entry records that outcome yet.
- `Docs/companions.md` claimed a reference-parity loss for the Whisper recipe. The measured training
  objectives are Zero-DCE's and SegFormer's.

## [0.3.0] — 2026-09-06

### InferKitMLX (companion)

#### Text embeddings

- `NFKMLXQwen3Embedding` embeds text on device: the Qwen3-0.6B dense decoder read one layer earlier
  (its post-final-norm hidden states), pooled at the last token over an appended `<|endoftext|>` and
  L2-normalized, so a dot product between two embeddings is their cosine similarity. It reuses
  `NFKMLXLanguageNet` through its `hiddenStates(fromEmbeddings:)` seam, so nothing about the transformer
  is re-implemented. The package embedded images (CLIP) and had no path for text; this adds semantic
  search, retrieval, clustering, and reranking over a consumer's own corpus.
- The released checkpoint is the base model (`AutoModel`/`Qwen3Model`), so its keys carry no `model.`
  prefix and no `lm_head`; the embedder's loader prepends `model.` and drops the absent projection.
- `NFKMLXTextEmbeddingBackend` reads `NFKInputPrompt` (or a joined `NFKInputMessages`) and returns the
  vector under `NFKOutputEmbedding`. `NFKMLXQwen3Embedding.instruct(task:query:)` formats a retrieval
  query the way the model is trained to read it; a document is embedded as-is.
  `backendWithDirectoryURL:outputDimensions:error:` truncates each embedding to a smaller Matryoshka
  width before normalizing, and a Swift caller with token ids already reads them through
  `embedding(forTokens:)`.
- Reference parity against the model card's own transformers recipe on the released 0.6B weights: query
  embedding cosine 0.99999999999, document 0.99999999999, and the retrieval score reproduced to 1e-6
  end to end. A separate tokenizer-agreement test reproduces the reference's ids from the shared text,
  since the `qwen2` pre-tokenization is what makes them right.
- `NFKMLXEmbeddingGemma` is a second text embedder over a second architecture: EmbeddingGemma-300M, the
  bidirectional Gemma 3 encoder (`gemma3_text`, `use_bidirectional_attention`) mean-pooled over every
  token, run through a Dense bottleneck (768 → 3072 → 768, no bias), and L2-normalized. The backbone is
  Gemma 3, not the causal Gemma 4 (`gemma4_text`) the language model runs — `(1 + w)` normalization,
  sandwich norms, dual RoPE (local 10000 / global 1000000), QK-norm, GeGLU, no per-layer embeddings — so
  it is `NFKMLXGemma3EncoderNet`, its own implementation.
- `NFKMLXGemmaTokenizer` reads Gemma's byte-fallback BPE `tokenizer.json` directly (a metaspace
  normalizer, the whole string one pre-token, merges by rank), so the text path needs no offline
  conversion. Gemma's SentencePiece scores are merge ranks, so the unigram Viterbi `NFKUnigramTokenizer`
  runs is the wrong algorithm for it — measured, then implemented as BPE.
- The gated `google/embeddinggemma-300m` is mirrored ungated at `unsloth/embeddinggemma-300m`, as SD 2.1
  is. Reference parity against the sentence-transformers pipeline on the released 300M weights on the
  first numeric run: every one of the 24 layers exact, query and document embedding cosine
  0.99999999999, retrieval score to 1e-7, and the tokenizer reproducing the reference's ids token for
  token.
- `NFKMLXTextEmbeddingBackend` now serves both families through a small `NFKTextEmbedding` protocol and
  a tokenization closure, so a family with its own pooling, projection, and tokenizer (EmbeddingGemma's
  mean pooling, Dense head, and BPE) plugs into the same backend as the last-token pooled decoder.

#### Reranking

- `NFKMLXModernBERTReranker` is a cross-encoder reranker over `gte-reranker-modernbert-base`: a
  bidirectional ModernBERT encoder reads a `[CLS] query [SEP] document [SEP]` pair, mean-pools, and a
  prediction head plus a single-logit classifier gives a relevance score. An embedder scores a query and
  a document independently; a cross-encoder reads the pair together and is more accurate, which reorders
  an embedder's shortlist. `scores(query:documents:)` and `rankedIndices(query:documents:)` score and
  order candidates; ObjC reaches them through `scoresForQuery:documents:` and `rankedIndicesForQuery:documents:`.
- `NFKMLXModernBertRerankerNet` is the encoder: RoPE (global base 160000 every third layer, local base
  10000 with a 128-token sliding window elsewhere), a GeGLU feed-forward, LayerNorm without biases, no
  absolute position embeddings, and layer 0's `attn_norm` an identity (the embeddings are pre-normed).
- The tokenizer is GPT-2-family byte-level BPE, which the core `NFKByteLevelBPETokenizer` reads; the
  release ships only `tokenizer.json`, so its vocabulary and merges are extracted into the
  `vocab.json`/`merges.txt` the core reader takes.
- Reference parity against transformers' own `ModernBertForSequenceClassification` on the released
  weights: every one of the 22 layers exact by the per-layer isolation harness (over a pair long enough
  to engage the local sliding window), and both the relevant and irrelevant scores reproduced to within
  5e-3, with the tokenizer reproducing the reference's ids token for token. ModernBERT's
  `output_hidden_states` does not final-norm its last entry, which the harness matches.

#### Vision-language model

- `NFKMLXSmolVLM` is the package's first vision-language model, SmolVLM2-500M: an image and a question
  in, an answer out. Three parts — a SigLIP vision encoder (`NFKMLXSigLIPNet`), a pixel-shuffle
  connector (`NFKMLXSmolVLMConnector`, scale 4: 1024 patch tokens per tile fold to 64), and a Llama
  decoder (`NFKMLXLanguageNet`, loaded from the checkpoint's `text_model` subtree) — with the projected
  vision tokens spliced into the decoder's input embeddings at the image-token positions.
- The consumer path: a CoreGraphics image processor (`NFKMLXSmolVLMImageProcessor`) tiles an image the
  way SmolVLM does (longest edge to 2048, split into 512×512 sub-tiles plus a global thumbnail), a
  token-exact prompt builder expands the `<image>` structure, and `answerForImage:question:` greedily
  decodes an answer. The tokenizer is GPT-2-family byte-level BPE from the release's `tokenizer.json`.
- Reference parity against transformers' own SmolVLMForConditionalGeneration on the released 500M
  weights, staged by the isolation harness: the SigLIP embeddings, encoder, and connector each exact,
  the fused decoder logits predicting the reference's token at every one of the 1140 positions (last
  position cosine 0.9999999999), and the greedy continuation token for token. The prompt expansion is
  token-exact. Two bugs the harness located: SigLIP's position ids use a `1 - 1e-6` bucketize (a full
  32-patch row maps to `[0, 0, 1, …, 30]`, not `0 … 31`), and SmolVLM's `lm_head` is NOT tied to the
  embedding despite the geometry.

#### A second vision-language model's vision tower (Qwen3-VL)

- `NFKMLXQwen3VLVisionNet` is Qwen3-VL-2B's vision encoder, a second vision architecture beside SmolVLM's
  SigLIP: a 2D-rotary ViT whose patches are laid out in 2×2 merge blocks, a bilinearly interpolated
  position embedding (the learned 48×48 grid resampled to the image's grid), a merger that folds each
  block to the decoder width, and a three-layer "deepstack" of feature maps (from vision layers 5/11/17).
  The patch embedding is the reference's full-kernel convolution written as one linear projection.
- Reference parity against transformers' own Qwen3-VL vision model on the released 2B weights, on the
  first numeric run: the patch embedding, the interpolated position embedding, the merged output, and
  every one of the three deepstack features exact (cosine 0.9999999997+).
- The decoder is the Qwen3 dense stack the language model already runs. Qwen3-VL turned out to be much
  more than "reuses the Qwen3 decoder": the decoder adds interleaved M-RoPE (3D positions) and deepstack
  injection at its first layers, so the decoder integration is the remaining wiring.

#### Native GGUF reader

- `NFKMLXGGUF` reads a GGUF model natively — the container's header, typed key/value metadata, and tensor
  table — and dequantizes the block-quant formats a real model uses into `MLXArray`s, with no Python and
  no llama.cpp. The sequel to the native PyTorch checkpoint reader, and the same contract: pure Foundation
  below the MLX materialization (so parsing and dequantization run under `swift test`), and a type it does
  not implement is refused per-tensor rather than misread.
- Dequantizers: `F32`, `F16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, and `Q6_K` — the k-quants a `Q4_K_M` model
  is built from, plus the legacy and full-precision types. GGUF stores the fastest-varying dimension
  first, so a tensor's row-major shape is the reverse of its stored dimensions.
- Bit-exact against the `gguf` package on the released SmolLM2-135M-Instruct Q4_K_M model: for the first
  tensor of each type, the dequantized values match to worst |difference| 0.0 across 262144 values each.
  `NFKMLXGGUFTensorInfo` and the `metadataString`/`metadataInteger` accessors inspect a model before
  reading it; `array(forTensor:)` and `arrays()` dequantize.
- The GGUF reader is **wired into the language-model loader**, so a GGUF release generates text end to
  end (`NFKMLXLanguage.backend(ggufURL:)` / `@objc backendWithGGUFURL:error:`). The metadata becomes an
  `NFKMLXLanguageConfiguration`, the llama.cpp tensor names are remapped onto the decoder's keys, the
  weights are dequantized by the reader, and the embedded byte-level BPE tokenizer is rebuilt. Only the
  dense `llama`/`qwen2`/`qwen3` families are read. The query and key projections are un-permuted per
  head — llama.cpp stores them interleaved for its own rotary, and loading them raw runs mostly-right
  and subtly wrong (logit cosine 0.95). Reference parity against transformers loading the same GGUF
  (`run_reference.py gguf_lm`): logit cosine 0.9999999999971 with the same argmax at every prompt
  position, on the released SmolLM2-135M-Instruct Q4_K_M.

#### Chat-template renderer

- `NFKMLXChatTemplateRenderer` renders the Jinja `chat_template` an instruct release ships, so the
  language backend reproduces the model's trained input rather than approximating it. Rendering the
  template wrong silently changes the model's input — the same failure class as the `qwen2`
  pre-tokenization defect — so the faithful path is to render the release's own template.
- A compact Jinja interpreter for the subset chat templates use: text with `{{ … }}` output and
  `{% … %}` control (for / if / elif / else / set), the whitespace controls transformers compiles a
  template with (`trim_blocks`, `lstrip_blocks`, and the explicit `{%-`/`-%}` markers), and the
  expression language — attribute and index access, slicing (`messages[::-1]`), `namespace`, the `loop`
  variable, the operators and `is` tests, string methods (`startswith`/`split`/`strip`/…), and the
  `tojson`/`trim` filters. Pure Foundation, so it runs under `swift test`.
- Reference parity against transformers' own `apply_chat_template` over six shipped cases — the Qwen3
  template (namespaces, reversed slicing, `is` tests, the tool-call and tool-role branches), Llama-3
  (`bos_token` and `| trim` precedence), and Gemma (`%`, `!=` on booleans, `set role`, the
  `raise_exception` guards) — rendered byte-for-byte. Regenerate with
  `Tools/reference-parity/generate_chat_templates.py`.
- `NFKMLXChatTemplate.jinja(template:bosToken:eosToken:)` is the new generation option; from
  Objective-C, a `chatTemplate` request parameter carrying Jinja delimiters is rendered the same way.
  One documented divergence: `tojson` emits an object's keys in sorted order, where transformers emits
  insertion order (Foundation dictionaries do not preserve it), which affects a tool schema's key
  order, not a plain or multi-turn chat.

#### Native PyTorch checkpoint reader

- Every `weightsURL:` factory and every registry build accepts a raw PyTorch checkpoint (`.pth`,
  `.pt`, `.ckpt`, `.th`, HF `.bin`) wherever it accepted a converted safetensors, with no Python
  toolchain. The loader sniffs a file's leading bytes rather than its extension, so an HF torch `.bin`
  and a safetensors `.bin` are told apart by content. Both containers parse: the modern ZIP archive
  (zip64 and deflate) and the pre-1.6 five-pickle stream. The file stays memory-mapped, and the
  restricted pickle machine never executes a global; every construction it does not recognize becomes
  inert data that flattening drops.
- Training wrappers unwrap in the offline converters' own precedence (`state_dict`,
  `model_state_dict`, `params_ema`, `params`, `model`, `generator`, `state`) before the root is
  flattened, non-tensor sidecars drop, a tensor stored as a strided view (Whisper's transposed
  `Linear` weights) is gathered to row-major, and float64 narrows to float32.
- Three checkpoint shapes beyond a plain state dict load: a pickled live `nn.Module` tree (YOLO's
  `ultralytics` DetectionModel, walked through its `_parameters` / `_buffers` / `_modules` state), a
  TorchScript archive (CLIP, walked through its attribute-keyed scripted-module state), and a `.nemo`
  tar (VAD, unwrapped to the checkpoint inside). No class is constructed and no serialized `code/` is
  interpreted.
- `NFKMLXTorchCheckpoint` (`@objc`) is the inspection and conversion API over the same reader:
  `checkpointWithContentsOfURL:error:`, `tensorNames`, `infoForTensor:` (an `NFKMLXTorchTensorInfo`
  with `shape` and `NFKMLXTorchScalarType`), `dataForTensor:error:`, and `writeSafetensorsToURL:error:`,
  which converts on device to the file the model's `Tools` converter produces. Swift adds `arrays()`
  for feeding a model directly.
- Each model's loader carries its converter's renames and transforms, so a raw release loads end to
  end wherever a converted one does: U²-Net's `rebnconvN` index rename, the colorizer's `Sequential`
  table and transposed-convolution axis swap, HiFi-GAN's weight-norm fusion and `vocoder.` / `ups.N`
  renames, the NAFNet / RAFT / RIFE renames, LaMa's `generator.` and FastSpeech2's `model.` prefixes,
  and the pose head's transposed-convolution axis order. Conv-TasNet and the denoiser needed no change.
  `NFKMLXTorchParityTests` holds each raw load to its converted file, parameter for parameter.
- A big-endian save and a storage kind the reader has no counterpart for are refused with an error
  naming the offline converter; a file whose bytes do not parse fails as a malformed checkpoint rather
  than crashing.

#### Generation runtime (dense decoder)

- `NFKMLXGenerationOptions.cacheQuantization` stores the key-value cache affine-packed at 4 or 8 bits
  (`NFKMLXKeyValueCache.Quantization(bits:groupSize:)`; `groupSize` must divide the head dimension).
  It changes storage, not positions, so the window and mask accounting are untouched. Off by default
  because it is lossy; measured, 8-bit decoding tracks the full-precision logits at a cosine above 0.99.
- `NFKMLXGenerationOptions.prefillChunkSize` runs a long prompt through the cache in slices, bounding
  the prefill's attention peak by the chunk rather than the prompt. It is exact: each chunk attends
  through the cache to the keys a single pass would.
- `NFKMLXGenerationOptions.chatTemplate` (`NFKMLXChatTemplate.none` or `.chatML`) renders an
  `NFKInputMessages` list in the `<|im_start|>role … <|im_end|>` format an instruct release is trained
  on, using the release's own special tokens. Off by default; a base model wants the plain text, and a
  raw `NFKInputPrompt` is always used verbatim.
- `NFKMLXLanguage.backend(directoryURL:…)` refuses a release whose weights exceed the memory budget
  before materializing any of them. The stored bytes are compared against Metal's recommended working
  set, doubled for a `.float32` load of a 16-bit release, and the error names the shortfall and the
  remedies (`.checkpoint` precision, quantization, a smaller size). A machine with no readable budget
  does not gate the load.
- The dense loader validates every checkpoint shape against the built module, so a checkpoint whose
  shapes disagree fails at load instead of computing wrong numbers. The check is scoped to the dense
  decoder alone: shape adoption is load-bearing in the Gemma E4B and Conv-TasNet builders.

#### Long-form diffusion output

- `NFKMLXDiffusionBackend.windowedContinuation(totalWidth:height:channels:windowWidth:hop:scheduler:steps:seed:denoiseWindow:progress:)`
  denoises a latent longer than the model's native window by tiling one axis into overlapping windows
  and keeping continuity inside the sampler. Each window's overlap is held to the previous window's
  finished latent, re-noised to the current step's level through `scheduler.addNoise` (the same
  primitive the inpaint path uses, so any `NFKDiffusionScheduler` serves), locked after the loop, and
  the windows are stitched at the hop stride; the final window is pulled back to end exactly at the
  total. Window `i` draws its noise from `seed + i`; `progress` runs once per solver step and cancels
  by returning false. This is the `NFKMLXMusic3` mechanism lifted out for the shared-conditioning case
  (text-to-long-image, an extendable texture). Swift-only: it takes a closure over `MLXArray`.

#### Speech: a second recognizer and voice cloning

- `NFKMLXParakeet` runs Parakeet-TDT 0.6B v2 (NVIDIA NeMo, CC-BY-4.0): a FastConformer encoder with a
  depthwise-striding 8× subsampler and 24 relative-position conformer layers, and a token-and-duration
  transducer decoded greedily, so each step scores the next token AND how many frames to skip.
  `NFKMLXParakeetBackend` reads `NFKInputAudio` and returns the transcript under `NFKOutputText` plus one
  `NFKAudioSegment` per token under `NFKOutputSegments`. `backend(directoryURL:)` /
  `backendWithDirectoryURL:error:` read an unpacked `.nemo` through the native torch reader. At reference
  parity against NeMo's own model on the released weights and the validation clip: every encoder seam
  ≥ 0.99999999999, tokens and frame timestamps exact.
- `NFKMLXChatterbox` runs Chatterbox (Resemble AI, MIT), zero-shot voice cloning, ported stage by stage:
  the VoiceEncoder speaker embedding (`NFKMLXChatterboxVoiceEncoderNet`), the S3 speech tokenizer
  (`NFKMLXS3TokenizerNet`, FSMN attention over Whisper's log-mel, an 8-channel base-3 FSQ), T3
  (`NFKMLXT3Net`, the shipped dense decoder as a Llama 520M under llama3 rope scaling with a Perceiver
  prompt resampler, sampled with the reference's guidance, repetition-penalty, min-p, top-p chain), and
  S3Gen (`NFKMLXS3GenNet`: a CAMPPlus x-vector over a Kaldi filterbank, an upsampling conformer encoder,
  a causal conditional flow-matching U-Net, and the HiFT vocoder). `NFKMLXChatterboxTTS(directoryURL:)`
  loads the release; `conditionals(voice:sampleRate:)` prepares a voice from any WAV;
  `speechBackend(directoryURL:voiceURL:)` / `chatterboxBackendWithDirectoryURL:voiceURL:error:` return an
  `NFKMLXSpeechBackend` (24 kHz WAV under `NFKOutputAudio`; nil voice uses the built-in `conds.pt`).
  Every stage at reference parity on the released weights (speech codes 87/87 exact, teacher-forced T3
  argmax 79/79, waveform 0.99999999999); the validation sentence synthesized in the validation clip's
  voice transcribes back through `NFKMLXParakeet` exactly.
- `NFKMLXRoPEScaling` implements `llama3` beside `linear` and `yarn` (Chatterbox's T3 declares it), at
  parity with transformers' own initializer; `dynamic` and `longrope` stay refused.

#### Objective-C parity

- `NFKMLXGenerationParameterKey` carries the MLX generation options that have no core parameter key
  as request-parameter strings, read by `runInference` and overriding the backend's build-time
  options for that request: `contextWindow`, `cacheQuantizationBits` (4 or 8),
  `cacheQuantizationGroupSize` (default 64), `prefillChunkSize`, and `chatTemplate` (`"chatml"`).
- `NFKMLXLanguage.backendWithDirectoryURL:error:` builds the dense language model from a downloaded
  release directory (`config.json`, tokenizer, shards) at the default options.
- Every released size reaches every factory. Whisper: `backendWithVariant:weightsURL:tokenizer:timestamps:error:`,
  `backendWithVariant:weightsURL:error:`, `backendWithVariant:repo:weightsPath:revision:cacheDirectoryURL:error:`,
  and its `…completionHandler:` peer, over `NFKMLXWhisperVariant` (tiny / small / medium / large-v3),
  which was declared and reached by no factory. NAFNet and SwinIR gain
  `backendWithVariant:repo:weightsPath:revision:cacheDirectoryURL:error:` and the asynchronous peer;
  YOLO gains `backendWithVariant:repo:weightsPath:revision:cacheDirectoryURL:labels:error:` and its
  peer.
- RetinaFace: `NFKMLXRetinaFace.backendWithRepo:weightsPath:revision:cacheDirectoryURL:completionHandler:`
  is the asynchronous download peer. `detectorWithWeightsURL:confidenceThreshold:suppressionThreshold:error:`
  returns an `NFKMLXRetinaFaceDetector`, now an `@objc` class, whose `facesInImage:error:` hands back
  `NFKFaceObservation` objects. `NFKFaceObservation` is now an `@objc` class carrying `boundingBox`,
  `confidence`, and the five landmarks by name (`leftEye`, `rightEye`, `nose`, `leftMouthCorner`,
  `rightMouthCorner`; the `landmarks` array stays Swift-only).
- `NFKMLXGPU.measuredMemoryBandwidth`, `measuredMemoryBandwidthWithMegabytes:repetitions:`, and
  `resetMeasuredBandwidth` expose the bandwidth probe `NFKMLXModelSizing` measures, beside the other
  machine readings.

#### Language models (continued)

- `NFKMLXDeepSeek` runs DeepSeek V4: Multi-head Latent Attention over a mixture of experts, with a
  learned per-head attention sink, a compressor and a sparse indexer, and Hyper-Connections that carry
  the residual as parallel copies. The arithmetic is at reference parity against transformers' own
  DeepSeek V4 at a tiny all-sliding configuration (every layer ≥ 0.9999995, logits 0.9999999999); the
  released Flash and Pro checkpoints are accounted for by shape, and `NFKMLXDeepSeekQuantization`
  decodes the release's fp8 and packed-fp4 storage exactly.
- `NFKMLXHybridLanguage` runs the hybrid Qwen3.5 / 3.6 / 3.8 decoder: three quarters of its layers
  replace attention with a gated delta-rule recurrence (a fixed-size state, cost linear in sequence
  length), every fourth layer a gated full attention. At reference parity on the released Qwen3.5-4B
  (all 33 hidden states exact, logit cosine 0.9999999999962); the 27B is accounted for by shape.

#### Text-to-image and video generation

- LTX-Video text-to-video, end to end: `NFKMLXLTXTransformer` (a 2B 3-D DiT), `NFKMLXLTXVideoVAE` (a
  causal 3-D autoencoder), `NFKMLXT5Encoder` (a T5-XXL v1.1 text encoder), and a rectified-flow
  sampler, assembled by `NFKMLXLTXPipeline`. Each stage is at reference parity against diffusers or
  transformers (DiT velocity 0.99999999999, VAE decode 0.99999999996, T5 embedding 0.99999999998).
- Z-Image text-to-image: `NFKMLXZImageTransformerNet`, a 6B single-stream S3-DiT over the shared
  `NFKMLXSDAutoencoder` in a new Flux configuration, with the shipped Qwen3 decoder as its text encoder
  (`NFKMLXZImagePipeline`). DiT velocity cosine 0.9999999999999 against diffusers.
- SANA text-to-image: `NFKMLXSANATransformerNet`, a linear-attention DiT over the Deep-Compression
  autoencoder `NFKMLXDCAutoencoderNet` (32× spatial), with Gemma-2 (`NFKMLXGemma2Net`) as its text
  encoder and the released DPM-Solver++ sampler (`NFKMLXSANAPipeline`). DiT velocity 0.9999999999999,
  DC-AE decode on the released Sana_600M VAE 0.9999999998.
- Wan text-to-video: `NFKMLXWanTransformerNet` (a 3-D DiT), `NFKMLXWanVideoVAENet` (a stateful causal
  3-D VAE, the 2.1 and 2.2 residual paths), the umT5 text encoder, and the released UniPC sampler
  (`NFKMLXWanPipeline`). DiT velocity 0.9999999999999.
- `NFKMLXTAESD` — the tiny Stable Diffusion autoencoder for an instant latent preview, at parity
  against madebyollin's taesd (latent and decode 0.9999999999996).
- `NFKMLXIPAdapterImageProjection` / `NFKMLXIPAdapterAttention` — IP-Adapter image conditioning,
  threaded into the shipped `NFKMLXSDUNet` cross-attention, at reference parity against diffusers.
- The released multistep samplers ship as value types, each verified exactly against diffusers:
  `NFKMLXDPMSolverScheduler` (DPM-Solver++) and `NFKMLXUniPCScheduler` (UniPC).

#### Speech synthesis, restoration, and enhancement

- `NFKMLXKokoro` runs Kokoro-82M (StyleTTS2 / iSTFTNet), a phoneme-to-waveform voice at reference
  parity seam by seam against the vendored `KModel`: the deterministic seams exact, the NSF vocoder
  float-precision-limited (waveform ~0.997). It takes a phoneme string, so a caller brings the
  grapheme-to-phoneme front end.
- Eight speech restoration and enhancement models, each at measured reference parity on the released
  weights and reached through an `NFKMLXSpeechBackend`: `NFKMLXMPSENet` (MP-SENet, magnitude and
  phase), `NFKMLXGTCRN` (GTCRN, ~48K parameters, real-time), `NFKMLXSGMSE` (SGMSE+, score-based
  generative dereverberation), `NFKMLXStoRM` (StoRM, few-step stochastic regeneration),
  `NFKMLXMossFormer2SENet` (MossFormer2 SE 48K), `NFKMLXDeepFilterNet` (DeepFilterNet3, real-time
  48 kHz denoising), `NFKMLXVoiceRestore` (a flow-matching universal restorer with a BigVGAN v2
  vocoder), and `NFKMLXResembleEnhance` (a five-network general restorer). Waveform cosines run from
  above 0.999 to 0.9999999.

#### Detection, matting, depth, vision, and audio codecs

- `NFKMLXRTDetr` (RT-DETR) and `NFKMLXRFDetr` (RF-DETR) — transformer object detectors under Apache
  licenses, each at reference parity on the released weights (RT-DETR r50vd logits 0.9999999999,
  RF-DETR base decoder 0.9999999999). Both return `NFKDetection`s with no non-max suppression.
- `NFKMLXBiRefNet` — high-resolution background removal (MIT), at reference parity on the released
  weights (every seam ~1e-12). Its `ASPPDeformable` decoder's deformable convolution reduces to the
  shared bilinear-gather primitive, so no DCNv2 Metal kernel is needed.
- `NFKMLXDepthAnything3` — Depth Anything 3 monocular depth (DA3-SMALL), at reference parity against
  the authors' package (every backbone and head stage ≥ 0.9999999999, the exp-depth map 0.9999999999).
- `NFKMLXSigLIP2` — SigLIP 2 image and text embeddings (base-patch16-224), at reference parity against
  transformers (image and text embedding 0.999999999999, sigmoid logits to 1e-5).
- `NFKMLXDAC` (Descript Audio Codec) and `NFKMLXSNAC` (multi-scale) — the first neural audio codecs,
  each at reference parity (codes exact, reconstruction 0.99999999999).
- `NFKMLXSileroVAD` — Silero VAD v6, a streaming STFT-plus-convolution-plus-LSTM voice-activity
  detector, at reference parity against the released JIT (per-chunk 0.99999999999, threshold agreement
  exact).

### Changed

- `NFKFaceObservation` and `NFKMLXRetinaFaceDetector` are classes rather than structs. Reads are
  source-compatible; a Swift consumer that relied on value semantics now holds a reference.
  `NFKFaceObservation` gains a public `init(boundingBox:landmarks:confidence:)`.
- A dense-decoder release that does not fit the working set now throws at
  `NFKMLXLanguage.backend(directoryURL:…)` instead of proceeding to a process kill. A release that
  loaded at `.float32` with little margin may now be refused; load it at `.checkpoint` precision.
- A dense-decoder checkpoint whose tensor shapes disagree with `config.json` now fails at load.

### Documentation

- `Docs/examples.md`: a "Loading a PyTorch checkpoint directly" section in Swift and Objective-C;
  generation-option examples (cache quantization, chunked prefill, chat template, the fit refusal);
  an Objective-C example configuring generation through `NFKMLXGenerationParameterKey`, building the
  language model from a directory, reaching Whisper's sizes, reading a face's landmarks, and the
  bandwidth probe. Each is mirrored by a compiled example test in `InferKitMLX/Examples` and
  `InferKitMLX/ObjCExamples`.
- The `WeightsAndConversion` DocC article gains "Reading a PyTorch checkpoint natively" and a
  "PyTorch checkpoints" topic group (`NFKMLXTorchCheckpoint`, `NFKMLXTorchTensorInfo`,
  `NFKMLXTorchScalarType`).
- `Docs/mlx-runtime-hazards.md`: duplicate keys crash `ModuleParameters.unflattened` with a stack
  overflow (found by loading the raw RAFT checkpoint, whose `norm3` / `downsample.1` rename collides
  deliberately). Build remapped parameters into a dictionary first.
- `Docs/companions.md`: the quantized Music 3 stack is 7.7 GiB, and `transformerBits: 6` is documented
  as the measured fallback (DiT velocity cosine 0.99844 against 0.99990 at 8-bit).
- `Tools/README.md` (new) records that nothing under `Tools/` ships in any distribution, that a
  consumer needs no Python, and why the converters and the Python reference-parity tooling remain.
  Every `*-to-safetensors/convert.py` docstring now says the converter is optional.
- `CLAUDE.md` / `AGENTS.md`: Objective-C parity is a written, required rule for new and changed code,
  with the fixed list of what legitimately stays Swift-only.

### Tooling

- `Tools/validation-assets/fetch.py` gains two acquisition routes for a raw checkpoint, `gdrive` (a
  Google Drive id, MODNet) and `extract` (a member of a zip at `url`, LaMa's Lightning `best.ckpt`),
  and stamps `IK_RAW_<KEY>` for every asset whose raw download is on disk; the manifest adds the raw
  NAFNet, RIFE, LaMa, MODNet, and YOLO entries. The raw-versus-converted parity tests read those keys
  and skip when absent.
- `NFKMLXZipArchiveTests`, `NFKMLXPickleTests`, and `NFKMLXTorchCheckpointTests` run under
  `swift test`: the parsing layers are pure Foundation below the MLX materialization.

#### Language-model runtime, continued

- `NFKMLXKeyValueCache.rollback(by:)` discards the newest positions by moving cursors; it returns
  false, changing nothing, where a window has already dropped what it would reach.
- `NFKMLXPromptCache` keeps a key-value cache and its token ids between generations and rolls back to
  the longest prefix a new prompt shares, so a conversation's next turn prefills only what it adds.
  `save(to:)` / `load(from:)` persist it, quantized rows included.
  `NFKMLXGenerationOptions.reusesPromptCache` (request key `NFKMLXGenerationParameterKey.reusesPromptCache`)
  makes the backend keep one; `NFKMLXLanguageBackend.resetPromptCache` and `promptCacheLength` reach it.
- Speculative decoding: `NFKMLXLanguageNet.generate(prompt:options:draft:promptCache:report:onToken:)`
  verifies a draft model's proposals in one cached pass and keeps the leading run that agrees, so the
  output is the model's own greedy run token for token (measured on Qwen3-1.7B drafted by 0.6B:
  identical, 73% of proposals accepted, no wall-clock gain at float32 on an M1 Max, where a step is
  launch-bound). `NFKMLXLanguage.backend(directoryURL:draftDirectoryURL:options:)`, the `@objc`
  `backendWithDirectoryURL:draftDirectoryURL:error:`, `NFKMLXGenerationOptions.draftTokens`, the
  request key `draftTokens`, and `NFKMLXSpeculativeReport`.
- Mixture of experts: the dense decoder reads Qwen3-MoE (`qwen3_moe`) and Mixtral (`mixtral`)
  releases through the same factories. `NFKMLXLanguageConfiguration` gains `expertCount`,
  `activeExpertCount`, `expertIntermediateSize`, and `normalizesExpertWeights`; the loader stacks the
  released per-expert tensors into one tensor per projection and runs the chosen experts through a
  gathered matrix multiplication; `NFKMLXQuantization` packs the stacked experts and the checkpoint
  contract carries them. Both families match `transformers`' arithmetic layer by layer at a tiny
  configuration, and every released tensor of Qwen3-30B-A3B is accounted for by shape. Configs that
  interleave dense layers, use a sliding window, or name another expert family are refused.
- Constrained decoding: `NFKMLXTokenConstraint` masks the logits before sampling. `NFKMLXJSONConstraint`
  admits only well-formed JSON (root `.container` / `.object` / `.array` / `.any`, whitespace runs
  capped) and ends the run when the document closes; `NFKMLXChoiceConstraint` admits exactly one of a
  fixed set of strings; `NFKMLXByteConstraint` is the base for any byte-level grammar with a hashable
  state, with the admissible mask cached per state. `NFKMLXVocabulary` reads every token's bytes from
  the tokenizer. `NFKMLXGenerationOptions.constraint`, `jsonOutput`, `jsonRoot`, and `choices`; the
  request keys `outputFormat` (`"json"`, `"json-object"`, `"json-array"`) and `choices`.

### Core (`InferKit`)

- `NFKTokenizer.bytesForTokenId:` returns the bytes one id contributes to decoded text (a fragment of
  a multi-byte character as that fragment, a special token as its literal), implemented by the
  byte-level BPE, unigram, and word-piece tokenizers.
- Remote model discovery. `NFKRemoteProvider.modelsWithAPIKey:error:` (and a completion-handler form)
  lists the models a provider currently serves as `NFKRemoteModel`s (identifier, display name, owner,
  creation time, and context length where the provider publishes them, plus the entry as received),
  so an app fills a picker from the server rather than from a constant. Every preset answers the
  same `data[].id` envelope, hosted and local alike; the credential travels in the provider's own
  header style, and Anthropic's pagination is followed to the end. `NFKRemoteModelCatalog` is the
  object under the convenience, with a timeout, a session, `isReachableWithError:`, and the
  overridable transport seam the other remote classes carry.
- `NFKRemoteProvider.baseURL` is the one address a preset carries; `endpointURL` and `modelsURL` are
  derived from it, and `URLForPath:` builds any other operation's URL. `providerWithBaseURL:` re-points
  a preset at another port or another machine, keeping its identity, protocol, and key requirement.
- `NFKRemoteTransport` holds the blocking request, the per-style credential headers, and the
  status-to-error mapping the chat, Anthropic, transcription, and catalog classes each carried a copy
  of. Each class keeps its own `sendRequest:response:error:` seam, delegating there by default.
- `kNFKError_RemoteUnreachable`: a remote endpoint produced no response at all (the host is down or
  refused the connection), with the URL-loading error under `NSUnderlyingErrorKey`. A local runner that
  is not running is now told apart from one that answered with an error or an empty list.
- `NFKRemoteEmbeddingBackend`, the embeddings counterpart of the chat client (`POST /embeddings`, which
  the hosted providers and every local runner serve): `NFKInputPrompt` (or joined `NFKInputMessages`)
  in, the vector under `NFKOutputEmbedding` out, the key the on-device embedders in InferKitMLX
  answer with. `embeddingsForTexts:error:` embeds a batch in one request, ordered by the provider's
  index rather than by arrival. `backendForProvider:apiKey:modelName:` derives the endpoint and
  answers nil for Anthropic, which serves none.
- Local-runner management. `NFKLocalModelRunner` is the shape a runner's native API is reached
  through — `isRunning`, `installedModelsWithError:`, `loadedModelsWithError:`,
  `detailsForModel:error:`, and the optional `versionWithError:`, `pullModel:`, and
  `deleteModel:error:` that change the machine — and `-[NFKRemoteProvider localRunner]` hands back
  the adapter for a preset. `NFKOllamaRunner` adopts the whole set over `/api/tags`, `/api/ps`,
  `/api/show`, `/api/version`, `/api/pull`, and `/api/delete`; the pull is streamed as an
  `NFKInferenceJob` with the layer fraction as progress, the runner's status line as `partialResult`,
  and cancellation. `NFKLMStudioRunner` adopts the reading set over `/api/v0/models`, whose entries
  carry the loaded state. llama.cpp and vLLM have nothing beyond the OpenAI surface, so their presets
  answer nil. Measured against Ollama 0.33: the installed list already carries each model's context
  length, quantization, and capabilities, and a failing pull answers HTTP 200 with the failure in an
  error line inside the stream, which the job reads rather than trusting the status.
- `NFKRemoteModel` gains `sizeBytes`, `quantization`, and `capabilities`, read where a runner reports
  them, and takes its identifier from `model` or `name` where a list carries no `id`.
  `NFKRemoteModelCatalog.modelWithIdentifier:error:` reads one model (`GET /models/{id}`), which
  answers 404 for a name the provider does not know.
- `NFKRemoteSpeechBackend` (text → speech, `POST /audio/speech`): `NFKInputPrompt` in, an
  `NFKAudioAsset` under `NFKOutputAudio` out, a WAV by default so it is interchangeable with what
  `NFKMLXSpeechBackend` writes; the voice is required and has no default. Verified by probe to be
  served by openai, groq, together, xai, mistral, and openrouter.
- `NFKRemoteImageBackend` (`POST /images/generations` and `/images/edits`): a prompt alone generates,
  an image under `NFKInputImage` edits it (a multipart body carrying the image as PNG), and a mask
  under `NFKInputMask` inpaints — the operation chosen from the request the way `NFKMLXBackend`
  chooses. `NFKParameterWidth`/`Height` become the service's size, seed and steps pass through, and an
  inline base64 reply or a URL the backend fetches both decode to a 32BGRA `CVPixelBuffer` under
  `NFKOutputImage`. Generations verified for openai, together, xai, and openrouter; edits for openai
  and xai. This is the synchronous shape; `NFKAsyncGenerationBackend` remains the job-style one.
- Vision through the chat backends. An image under `NFKInputImage` beside a prompt or a conversation
  rides on the last user turn: `NFKRemoteBackend` sends it as an inline `image_url` content part
  (base64 PNG), which the OpenAI-compatible vision models read, the local runners' included —
  measured against Ollama with `qwen3.5:27b` — and `NFKAnthropicBackend` as a base64 `image` block
  before the text. An image that is not one of the accepted representations is refused before any
  request as `kNFKError_InferenceMissingInput`.
- `NFKImageCoding`, the public codec under the above: PNG bytes or a data URL from a `CGImage`, a
  32BGRA/32RGBA `CVPixelBuffer`, or a BGRA8/RGBA8 `MTLTexture`, and a 32BGRA pixel buffer back from
  any format ImageIO reads. The core now links ImageIO.
- The chat backends stream. `submitInferenceJobForRequest:` on `NFKRemoteBackend` and
  `NFKAnthropicBackend` sends the request with streaming on and reads the reply as server-sent
  events: each text delta appends to the job's `partialResult`, a tool call assembles across its
  argument deltas, and the job finishes with the same result the blocking form returns.
  **Cancelling the job cancels the request**, where the generic wrapper let a cancelled remote call
  run to the end on the server. `NFKInferenceSubmit` reaches the streamed form. Measured against a
  live Ollama: the text arrives in more than one piece and the last partial is the final text.
- Tool calling and structured output over remote. `NFKParameterTools` (`{name, description,
  parameters}`) becomes OpenAI `function` tools or Anthropic's tool shape; what the model called comes
  back under `NFKOutputToolCalls` (`result.toolCalls`: `{id, name, arguments, argumentsJSON}`, the
  arguments parsed). `NFKParameterJSONSchema` becomes a `json_schema` response format, or on Anthropic
  a forced tool whose input is the reply, and the parsed reply comes back under `NFKOutputStructured`;
  a `response_format` folded in by name is parsed the same way. A tool already in a provider's wire
  shape passes through unwrapped. Measured against a live Ollama: `qwen3.5:27b` calls `get_weather`
  with `{"city": "Paris"}`.
- `NFKInputImages` carries further images beside `NFKInputImage`, attached in order.
- `NFKRemoteTransport` retries a blocking call on 429, 502, 503, or 504 after the provider's
  `Retry-After` or an exponential delay from half a second, `retryAttempts` (default 2) more times and
  never after a delay above `maximumRetryDelay` (default 8 s); a refused connection is not retried.
  `streamRequest:session:lineHandler:completionHandler:` is the line-delimited streaming primitive the
  chat backends and the Ollama pull share, delivering a failing status's body whole; `SSEDataForLine:`
  reads a server-sent-events data line.
- More directions in and out of the chat backends. `NFKInputAudio` beside the prompt is sent as an
  `input_audio` part (the Messages API refuses audio rather than dropping it); `NFKInputDocument` and
  `NFKInputDocuments` (PDFs, as an NSURL or NSData) as `file` parts or `document` blocks;
  `NFKInputVideo` is sampled into `NFKParameterVideoFrameCount` evenly spaced frames (default 8) for
  a vision model, on both backends — measured against a live Ollama, which names the colours of a
  sampled clip. `NFKParameterAudioOutput` (`{voice, format}`) asks an OpenAI-compatible model to
  speak its reply, returned as an `NFKAudioAsset` under `NFKOutputAudio` beside the text, its chunks
  assembled when streamed.
- `NFKVideoSampling`, the public piece under the clip input: `framesOfVideoAtURL:count:error:`
  returns evenly spaced `CGImage`s through AVFoundation, which the core now links. A sample is taken
  a millisecond into the frame its midpoint falls in rather than on a frame edge, and a decode
  session that comes up broken is recreated once — measured: right after a large model had
  occupied the GPU, the hardware decoder reported `kVTVideoDecoderMalfunctionErr` after a
  four-minute timeout, and the next session decoded correctly.
- `NFKRemoteTranscriptionBackend.emitsTimestamps` asks for the verbose reply and adds its segments
  under `NFKOutputSegments` as `NFKAudioSegment`s (confidence from the decoder's mean log
  probability), which is what the on-device Whisper backend emits; `translates` sends the audio to
  the sibling `/audio/translations` endpoint for an English transcript. `backendForProvider:apiKey:
  modelName:` derives the endpoint.
- `NFKRemoteVideoBackend`, the first shipped `NFKAsyncGenerationBackend`: OpenAI's videos API
  (verified by probe; no other preset serves one) as submit, poll, and download. A prompt, or a
  prompt with `NFKInputImage` as the reference frame (a multipart submit), `NFKParameterDurationSeconds`
  and the size; the service's percentage progress becomes the job's fraction, and the finished clip
  is downloaded as an `.mp4` `NFKVideoAsset` under `NFKOutputVideo`. The base gained two hooks:
  `submitRequestForRequest:` (a subclass building a multipart submit) and
  `failureReasonFromStatusResponse:` (the service's own message in the job's error).
- `NFKRemoteReranker`: query and documents → one relevance score each (`POST /rerank`; verified on
  together and openrouter), put back in the documents' order; `rankedIndicesForQuery:documents:error:`
  and `scoreForQuery:document:error:` beside it, the shape of the on-device `NFKMLXModernBERTReranker`.
- `NFKRemoteModerationBackend` (`POST /moderations`; verified on openai and mistral): text, and an
  image where the service reads one, → per-category `NFKClassification`s under
  `NFKOutputClassifications`, most confident first, and the verdict under `NFKOutputStructured`
  (`flagged`).

### Changed

- The remote backends report a connection-level failure as `kNFKError_RemoteUnreachable` in
  `NFKInferenceErrorDomain` where they previously passed the `NSURLErrorDomain` error through; that
  error is now the underlying one. A failing HTTP status carries the response body in its description
  for every remote backend, where only the Anthropic backend included it before.
- `NFKMLXLanguage.backend(directoryURL:)` now reads the release's special tokens and `eos_token` from
  `tokenizer_config.json`. A ChatML marker encodes to its single id where it previously encoded as
  plain text, and generation stops at the release's end-of-sequence token when a request names no
  stop tokens where it previously ran to `maxTokens`.
- `NFKMLXLanguageBackend` is exported to Objective-C under that name (`@objc(NFKMLXLanguageBackend)`).

### Tooling

- `Tools/validation-assets/shapes.py` fetches a release's `config.json` and every tensor's shape and
  dtype by HTTP range request over the safetensors headers, without downloading weights.
- `run_reference.py` gains the `qwen3_moe` and `mixtral` tiny-configuration modes, and parses under
  the LLM oracle environment's Python 3.9 again (a backslash inside an f-string expression, legal
  only from 3.12, had made every mode there unrunnable).

### Documentation

- `Docs/inference-guide.md`, deleted in an earlier commit, is restored and rewritten for the current
  backends, with a roadmap. `Docs/examples.md` gains prompt-cache, speculative-decoding,
  mixture-of-experts, and constrained-decoding sections in Swift and Objective-C, each mirrored by a
  compiled example, and Objective-C examples for the fit-before-load refusal and the context window,
  both run through the directory factory against a release written on the fly;
  `Docs/companions.md` lists the language backend.
- `AGENTS.md` is again a byte-identical copy of `CLAUDE.md`. The two had drifted since v0.2.0, with
  `AGENTS.md` taking abbreviated versions of the same edits; `CLAUDE.md` is the one to edit.


## [0.2.0] — 2026-08-29

### Core (`InferKit`)

- `NFKInferKit.version` — a class property returning the core's semantic-version string
  (`NFKInferKit.h`, in the umbrella).
- `NFKComputePlan` reports where Core ML plans to run each operation of a compiled model, without
  running it: `planForCompiledModelAtURL:…` (synchronous and completion-handler forms),
  `neuralEngineOperationCount` / `gpuOperationCount` / `cpuOperationCount` / `unknownOperationCount`,
  `neuralEngineFraction`, `runsEntirelyOnNeuralEngine`, `operatorNamesOffNeuralEngine`, and
  `describedPlacement`. `MLComputeUnits` is a request, and Core ML says nothing about moving an
  operation the Neural Engine cannot run; this is the answer. Needs macOS 14.4 / iOS 17.4 / tvOS 17.4
  (`isAvailable`); an older system fails with `kNFKError_InferenceUnsupported` rather than returning
  an empty plan.
- `NFKHardwareProfile` reports what the machine is and how much of it is left: `currentProfile` with
  `chipName`, `modelIdentifier`, `graphicsArchitecture`, `performanceCoreCount`,
  `efficiencyCoreCount`, `hasUnifiedMemory`, and three distinct ceilings (`physicalMemory`,
  `recommendedWorkingSetSize`, `maximumBufferLength`); `+availableMemory` is a live reading. Every
  reading degrades to zero or an empty string rather than throwing.
- `NFKCoreMLBackend.computeUnits` selects the compute units a model loads with (default
  `MLComputeUnitsAll`; set before `loadModelFromURL:error:`).
- `NFKInputLyrics` — the lyrics a music-generation backend sings, distinct from `NFKInputPrompt`.
- `NFKByteLevelBPETokenizer` takes a `pretokenization:` name (`"gpt2"`, the default, or `"qwen2"`),
  and `NFKTokenizer.tokenizerForManifest:` reads it from the manifest's `tokenizer.pretokenizer`
  key. An unknown name is refused rather than defaulted.

### InferKitMLX (companion)

- MiniMax Music 3: `NFKMLXMusic3` and `NFKMLXMusicBackend` (`@objc`, `backendWithDirectoryURL:error:`,
  registry name `minimax-music3`) generate stereo 44.1 kHz music from a description
  (`NFKInputPrompt`) and lyrics (`NFKInputLyrics`), honoring `NFKParameterDurationSeconds`, `Seed`,
  `Steps`, and `GuidanceScale`. The five networks are each at measured reference parity against
  diffusers' own implementation, and the prompt contract is token-exact against the release
  tokenizer. The weights are under the MiniMax-Music3 Community License, which is not permissive.
- Runtime MLX quantization. `NFKMLXMusic3.quantizeRelease(at:to:bits:transformerBits:groupSize:)`
  writes a quantized copy of the release in the release's own layout (4-bit language model including
  its untied input embedding, 8-bit DiT, the split measured), which brings the stack from 27 GB to
  7.7 GiB and lets it stay resident between runs. A quantized checkpoint records its bits and group
  size in metadata (`inferkit.quantization`), the language-model and music loaders rebuild the
  matching packed structure before applying it, and it loads at its stored types whatever precision
  the caller requests.
- `NFKMLXGenerationOptions.contextWindow` bounds the key-value cache (`NFKMLXKeyValueCache(layerCount:window:)`):
  the oldest positions are dropped, so memory stops growing with the conversation, while rotary
  offsets stay absolute. The cache holds its rows in a buffer that grows in blocks rather than
  concatenating per token. Off by default; for a model whose attention is not natively windowed it
  is exact while the conversation fits and an approximation past that.
- `NFKMLXModelSizing` / `NFKMLXModelFit` decide whether a language model fits before anything is
  allocated: `parameterCount(of:)` counts a dense decoder from its geometry, `keyValueBytesPerToken`
  counts the cache at the key-value head count, `fit(of:tokens:precision:budget:)` returns `fits` /
  `fitsWithinWindow(n)` / `tooLarge(shortfall:)`, and `options(for:requesting:…)` derives a
  `contextWindow` from the machine. `measuredMemoryBandwidth` times a large read rather than
  tabulating per chip; `decodeCeiling` and `achievedFraction` turn it into tokens per second.
  Swift-only (it takes `NFKMLXLanguageConfiguration`).
- `NFKMLXGPU` reports the machine beside MLX's counters: `physicalMemory`,
  `recommendedWorkingSetSize`, `reclaimableMemory`, `memoryPressure`, `deviceArchitecture`, and
  `applyStandingLimits` / `applyStandingLimitsWithCacheBytes:fractionOfRecommendedWorkingSet:`
  (a standing cache cap, default 256 MB, plus a soft memory limit). Swift adds the scoped async
  `withWiredLimit(_:_:)`; there is deliberately no persistent wired-limit setter.
- `NFKMLXRoPEScaling` applies a release's `rope_scaling` (`linear` and `yarn`) in the dense decoder
  and DeepSeek, at reference parity against transformers' own frequency functions. `dynamic`,
  `llama3`, and `longrope` are refused rather than approximated.
- `NFKMLXLanguage.configuration(fromHuggingFace:)` reads transformers-5.x-shaped configs: a
  `layer_types` list naming only `full_attention` is dense (a mixed stack is still rejected), and
  `rope_theta` is read from `rope_parameters`. A release directory in the diffusers spelling
  (`diffusion_pytorch_model.safetensors`, single or sharded) also resolves.
- `NFKDiffusionLatentPreview` gives a diffusion job's progress callback an image: a per-channel map
  from latent to RGB, reported as the job's `partialResult` each step through
  `NFKDiffusionConfiguration.latentPreview` and thinned by `previewEverySteps`. `.passthrough`,
  `.stableDiffusion`, and `.stableDiffusionXL` are the published factors (the SD map tracks a real
  decode at a mean-removed correlation of 0.93); `fitted(latentChannels:decode:sample:)` derives a
  map for any decoder by least squares.
- RAFT's correlation lookup runs as one fused Metal kernel per pyramid level on the GPU
  (`MLXFast.metalKernel`, compiled and cached by MLX on first use): 3.98 ms against 2753 ms at the
  model's eighth-resolution geometry. The gather path remains for the CPU stream and is what the
  kernel is held to, bit for bit.
- `NFKMLXTrainer.clipGradientNorm` sanitizes before it clips: non-finite entries are zeroed and the
  norm is taken relative to the largest magnitude, so a finite gradient set whose sum of squares
  overflows is scaled to the norm rather than to zero.
- `NFKMLXLoRA.apply` and `merge` refuse a quantized model with `loRANotApplicable`: a
  `QuantizedLinear` satisfies a `Linear` type test while holding packed integers, and merging a delta
  into a quantized base then requantizing rounds the training away.
- `NFKMLXReferenceModels.registerAll` registers `minimax-music3`.

### Changed

- The Qwen text path (`NFKMLXLanguage.backend(directoryURL:)`) tokenizes with the `qwen2`
  pre-tokenization pattern rather than the byte-level BPE GPT-2 default, which encodes the same prompt
  to different, valid-looking token ids. A consumer that cached Qwen-encoded text from an earlier
  build re-encodes it.
- Every asynchronous path in InferKitMLX runs at user-initiated quality of service (`Task.detached(priority: .userInitiated)`).
  An unprioritized task inherits the default, which Apple Silicon schedules on the efficiency cores; a
  decode loop there ran several times slower.

### Documentation

- `Docs/mlx-runtime-hazards.md` (new, linked from the README): where MLX, Metal, and Core ML return a
  wrong answer quietly, each entry with an executable probe in `NFKMLXRuntimeHazardTests`. Four
  hazards reported elsewhere against mlx-swift 0.31.6 were reduced and do not reproduce here.
- `Docs/companions.md`: the `NFKMLXMusicBackend` entry and a "Model weight licenses" section
  recording the MiniMax-Music3 Community License obligations.
- `Docs/examples.md`: the MLX language backend in Swift, bounding the cache, sizing a model to the
  machine, extended context, `NFKComputePlan`, `NFKHardwareProfile`, and the latent preview, each
  mirrored by a compiled example.
- DocC pages for `NFKMLXMusic3` and `NFKMLXMusicBackend`, and a "Text → music" topic group.

### Tooling

- `Tools/ane-placement/`: paired Core ML models differing in exactly one property, to measure what
  lands on the Neural Engine. The measurement isolated why a converted language model runs on the
  GPU: a single-token forward is not placed on the Neural Engine, and a multifunction package takes
  one placement decision for both functions.
- `Tools/reference-parity/run_reference.py` gains the `music_vocoder`, `music_depth`,
  `music_condition`, `music_dit`, `music_ar`, `music_tokenizer`, and `rope_scaling` modes; the
  validation manifest gains the `MUSIC3` entry and records the music oracle's own interpreter under
  `oracle_environments`. `fetch.py` lands an `input` asset under `inputs/` as-is.

## [0.1.0] — 2026-08-22

First public release.

### Core (`InferKit`)

- `NFKInferenceBackend`, `NFKInferenceRequest`, `NFKInferenceResult`, and the thread-safe
  `NFKInferenceJob` handle, with a shared input/parameter/output key vocabulary.
- Backends with no third-party dependency: the passthrough mock, in-process Core ML (image and tensor),
  an on-device Core ML language model, OpenAI-compatible chat and transcription clients, and a
  submit-poll-fetch base for generation services.
- `NFKDynamicBackend` — runtime discovery, so an optional engine activates only when its classes are
  linked, with no build dependency on it.
- `NFKRemoteProvider` — named presets for the services a consumer is likely to call: OpenAI, xAI Grok,
  Google Gemini, Groq, Mistral, DeepSeek, Together, OpenRouter, and the local servers Ollama, LM
  Studio, llama.cpp, and vLLM, all OpenAI-compatible. `NFKAnthropicBackend` covers Anthropic's Messages
  API, whose authentication, required fields, and response envelope differ.
- Value types for detections, pose keypoints, classifications, audio segments, video, and audio.
- Tokenizers as a class cluster: byte-level BPE, CLIP, WordPiece, and Unigram, built from tokenizer
  files.
- `NFKHFHub` — Hugging Face resolve, download, checksum, and cache, with bearer-token support for a
  gated repository through `accessToken` or `HF_TOKEN`.
- RGBA-interleaved ↔ planar tensor conversion and an `MLMultiArray` bridge.
- A DocC catalog, and examples compiled in both Objective-C and Swift so a documented snippet cannot
  drift from the API.

### InferKitMLX (companion)

- Around thirty-five models implemented in `MLXNN` and validated at measured reference parity against
  each model's own reference implementation, spanning image, video, audio, and text.
- Stable Diffusion text-to-image built entirely from this package's own components — CLIP text tower,
  UNet, DDIM sampler, autoencoder — at end-to-end parity for SD 1.5, SD 2.1, and SDXL-Turbo.
- On-device text generation: `NFKMLXLanguage`, a dense decoder (grouped-query attention, rotary
  embeddings, SwiGLU) with a key-value cache and sampling, at measured parity against Qwen3 0.6B, 1.7B,
  and 4B, including sharded checkpoints.
- `NFKMLXHybridLanguage` — the Qwen3.5 / 3.6 / 3.8 hybrid decoder (gated delta-rule recurrence with
  full attention every fourth layer). Built and verified structurally against the released Qwen3.8-27B
  checkpoint; its numerics are unmeasured, because the smallest release does not fit on the machine
  that built it.
- `NFKMLXDeepSeek` — the DeepSeek V4 decoder (multi-head latent attention over a mixture of experts),
  with `NFKMLXDeepSeekQuantization` decoding the block-scaled fp8 and 4-bit formats the release is
  stored in.
  Built and verified structurally against the released Flash checkpoint; unmeasured numerically, and
  verified more weakly than the hybrid because that release is quantized.
- `NFKMLXGemmaLanguage` — the Gemma 4 text decoder (per-layer input embeddings, sliding and full
  attention at different head widths, soft-capped logits). E2B and E4B at reference parity; the config
  guard is exact, so the family's other members are refused rather than run wrong.
- The Gemma 4 **mixture of experts** (the 26B-A4B family, `enable_moe_block`) now runs: every layer's
  dense feed-forward gains a parallel routed-expert branch, and the two normed halves are summed. The
  router normalizes without a scale, applies a learned per-channel scale and the `hidden^-0.5` factor,
  softmaxes, keeps the top `k`, renormalizes them, and multiplies by a learned per-expert scale; the
  experts are a fused gate-and-up projection and a down projection, dispatched through `gatherMM`. At
  reference parity against transformers' own `Gemma4ForCausalLM` at a tiny configuration exercising
  both layer kinds (`run_reference.py gemma4_moe`, `IK_PARITY_GEMMA4_MOE`): every hidden state exact
  layer by layer, logit cosine 0.9999999999996. Two geometry facts were load-bearing: the per-layer
  input embedding is a fixed 262144 rows (`vocab_size_per_layer_input`), not the token vocabulary
  (the two coincide on the E-series, which is why reading the token vocabulary there was invisible),
  and a full-attention layer runs a 512-wide head where the sliding layers run their own `head_dim`.
  The mixture is read from `config.json` through `NFKMLXGemmaLanguage.configuration(fromHuggingFace:)`,
  the same entry the dense sizes use. (The Gemma 4 decoder does not yet expose a public
  `NFKInferenceBackend` factory — a pre-existing gap for the whole family, dense sizes included.)
- The Gemma 4 **12B unified text decoder** (`gemma4_unified_text`) runs, a different architecture from
  the E-series: no per-layer input embeddings and no mixture, only the sandwich block with a per-layer
  scalar, over the same attention (learned query/key norms, a scale-free value norm, per-layer head
  widths, the proportional rotary on the full layers). `NFKMLXGemma4UnifiedNet` reuses the E-series
  attention and feed-forward directly. At reference parity against transformers' own
  `Gemma4UnifiedForCausalLM` at a tiny configuration (`run_reference.py gemma4_unified`): every layer
  exact, logit cosine 0.9999999999995, on the first numeric run.
- The Gemma 4 **vision encoder** (`Gemma4VisionModel`) runs, the image tower of the tri-modal release:
  a patch embedder (one linear projection plus a learned 2-D position embedding) and the sandwich block
  run bidirectionally with no rotary. `NFKMLXGemma4VisionNet`; the projections are clippable linears
  (a linear under a `.linear` key). At reference parity against transformers' own encoder output
  (`run_reference.py gemma4_vision`): cosine 0.9999999850. The **pooler** runs too (`softTokens`) — a
  position-based average pool plus `√hidden` scaling — at parity against the full model output (pooled
  cosine 0.9999999835).
- The Gemma 4 **audio Conformer** (`Gemma4AudioModel`) runs, the most complex tower: a 2-D convolutional
  subsampler, then Conformer layers — a macaron feed-forward, a blocked relative-position attention
  (Transformer-XL rel-shift, a per-dimension softplus scale, a logit softcap), a causal light depthwise
  convolution, a second macaron feed-forward, sandwich norms — and an output projection.
  `NFKMLXGemma4AudioNet` runs end to end from the mel features, building its own sliding-window blocked
  mask, at reference parity against transformers' own `Gemma4AudioModel` (`run_reference.py gemma4_audio`,
  subsampler cosine 0.9999999999999845, full tower 0.999999999999996). All four Gemma 4 architectures
  (MoE, unified, vision, audio) are at reference parity, and both towers run their full forward to soft
  tokens.
- The Gemma 4 decoders **generate text through a backend**: `NFKMLXGemmaLanguage.backend(directoryURL:)`
  / `@objc gemmaBackendWithDirectoryURL:error:` reads a release directory and dispatches on its config
  model type (E-series and 26B-A4B mixture, or the 12B unified). Gemma runs prefill-only (no key-value
  cache), so generation re-runs the growing sequence each step. The tokenizer is `NFKMLXGemmaTokenizer`
  (gained `decode`/`id(forToken:)`); a message list builds Gemma's turn format from special-token ids.
  Measured end to end on the released E2B: "The capital of France is" → " Paris."
- The Gemma 4 tri-modal **input adapters and fusion** are implemented. `NFKMLXGemma4ImageProcessor`
  turns a `CGImage` into the tower's flattened patches and positions (aspect-ratio-preserving resize,
  `(row, column, channel)` patches, `(x, y)` positions; the resize is a documented CoreGraphics
  approximation, the layout exact). `NFKMLXGemma4AudioFeatureExtractor` turns raw audio into the log-mel
  features (semicausal framing, Hann window, magnitude FFT, HTK mel bank, `log(mel + 1e-3)`), at
  reference parity (`run_reference.py gemma4_mel`, cosine 0.9999999999928). `NFKMLXGemma4MultimodalEmbedder`
  projects a tower's soft tokens into the decoder's space at parity (`gemma4_embedder`, cosine
  0.9999999999999927), and `NFKMLXGemma4Fusion.fuse` splices them at the placeholder positions.
  `NFKMLXGemma4ConditionalGeneration` wires the whole chain end to end — image/audio and a
  placeholder-carrying prompt in, a generated continuation out — running the processors, towers, and
  embedders, splicing the soft tokens, and generating prefill-only over the fused embeddings (the
  decoder gained an `embed` / `logits(fromEmbeddings:tokens:)` seam so the main stream is pre-spliced
  while the per-layer identity reads the placeholder-padded ids). **The full chain is at reference parity
  on the RELEASED E2B weights, end to end** (`run_reference.py gemma4_conditional_real`): an image fills
  four placeholder tokens and the fused sequence's logits match transformers' own
  `Gemma4ForConditionalGeneration` at logit cosine 0.999999999959, argmax 8/8. The E2B release IS the
  full tri-modal model (its 10 GB checkpoint carries the vision tower, audio Conformer, both embedders,
  and the decoder), so the vision and audio towers were verified on the real weights too
  (`gemma4_vision_real`, `gemma4_audio_real`, each ≥ 0.99999999999). Two bugs only the real weights
  exposed: the vision attention applies a **2-D rope** (base 100) the tiny test could not see (2e-8 at
  head_dim 8, but 0.77 on the real tower), and both towers train their `Gemma4ClippableLinear`
  projections with **finite clamp bounds** (`use_clipped_linears`, a QAT artifact) that are load-bearing.
- DeepSeek V4 arithmetic measured against transformers' own implementation at a tiny all-sliding
  configuration — every layer exact, logits 0.9999999999 — which found and fixed the head collapse
  being built as the wrong class. The release's fp8/fp4 storage decodes exactly; DeepSeek V4 Pro is
  accounted structurally.
- A complete trained text-to-speech voice: the espnet FastSpeech2 conformer acoustic model at
  reference parity on its released LJSpeech weights (durations exact, mel 0.9999999999), chained
  through its paired HiFi-GAN and the release's own phoneme vocabulary by `NFKMLXVoice`. The
  end-to-end test synthesizes "hello world" and the package's own Whisper transcribes it back.
- HiFi-GAN vocoder at reference parity on the released UNIVERSAL_V1 weights (0.9999999999); the
  converter fuses the release's weight normalization and reads the espnet-paired layout too.
- Whisper reads transformers-layout checkpoints (`model.encoder.layers.N.self_attn.q_proj` …) as
  well as OpenAI-layout ones.
- Whisper timestamped decoding — `transcribeWithTimestamps`, and `emitsTimestamps` on the backend,
  which adds `NSArray<NFKAudioSegment *>` under `NFKOutputSegments`. Off by default: it is a
  different decode, not a different reading of one.
- Additional sizes in ported families, each at measured parity: Whisper small / medium / large-v3,
  YOLOv8 l / x, SwinIR ×8 and the lightweight ×2 (a different upsampler), SAM 2 base_plus and large,
  and Gemma 4 E4B (measured at the bf16 the release ships in). DeepSeek V4 Pro is verified
  structurally — its 149782-tensor index accounted for exactly, never run.
- Bring-your-own-model backends: module, matting, tensor, diffusion, speech, and video.
- Video as a produced modality: `NFKMLXVideoBackend` reads and writes `NFKVideoAsset`, with clip-level
  frame interpolation (RIFE) and super-resolution (BasicVSR) over whole sequences.
- Face detection and alignment, so `NFKMLXCodeFormer` restores a photograph rather than only a
  pre-aligned crop. Two detectors: `NFKMLXRetinaFace` (the reference pipeline's own, at measured
  parity, 1.7 MB) and `NFKMLXVisionFaceDetector` (no weights, no download).
- On-device fine-tuning: `NFKMLXTrainer`, LoRA, training data helpers, and recipes for Zero-DCE,
  SegFormer, CLIP probes, and Whisper.
- `NFKMLXModelRegistry`, `NFKMLXHub`, and direct `@objc` factories, so an Objective-C consumer builds
  and runs a model without writing Swift.
- `NFKMLXRandom`, `NFKMLXGPU`, and `NFKMLXDevice` expose MLX's global runtime knobs to Objective-C.
- Every model's weight loader reads through `NFKMLXWeights.loadCheckpoint`, so a checkpoint written by
  fine-tuning reloads through the model's existing factory without being transposed twice.

### InferKitFoundationModels (companion)

- `NFKFoundationModelsBackend` over Apple's on-device system language model, with streaming, multi-turn
  transcripts, runtime-schema tool calling, and structured output.

### Distribution

- Source through Swift Package Manager and CocoaPods, from the same files.
- Prebuilt XCFrameworks for the MLX companion in static and dynamic variants, arm64, with macOS, iOS
  device, and iOS simulator slices. The static variant carries the Metal library each slice's consumer
  ships. Linking recipes per consumer shape are in `Docs/installation.md`.
