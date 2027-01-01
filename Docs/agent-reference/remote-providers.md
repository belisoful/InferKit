<!-- Auxiliary reference for AGENTS.md / CLAUDE.md. This file holds the accumulated maintainer
notes that used to live inline in those files; the agent guidelines point here. Add new notes on
this subject to this file, not to AGENTS.md / CLAUDE.md. Keep the Documentation Style rules. -->

# Remote providers

`NFKRemoteProvider` carries the endpoint and protocol for the services a consumer is likely to call, so
pointing at one is a name rather than a hand-typed URL. Every endpoint was verified to exist when the
preset was added (a 401 or 405 without credentials is what confirms the path).

- **OpenAI-compatible** — one wire format, so `NFKRemoteBackend` serves them all: `openai`, `xai`
  (Grok), `gemini` (Google's OpenAI-compatible layer), `groq`, `mistral`, `deepseek`, `together`,
  `openrouter`, and the local servers `ollama`, `lmstudio`, `llamacpp`, `vllm`.
- **`inferkit`** is an `NFKInferenceServer` (see "Serving" below). It speaks the OpenAI shape, the
  Responses and Messages APIs, and a native route, and `backendForProvider:` builds the native client,
  `NFKRemoteInferKitBackend`.
- **`typesafe`** (TypeSafe AI's System One API, which serves Jev) has its own backend,
  `NFKTypeSafeBackend`, because it does not generate text: see "Typed decisions" below.
- **`perplexity`** serves a model on its Agent API (`/agent`, the Responses shape, so
  `NFKRemoteResponsesBackend` in a Perplexity dialect) and a `pplx-decider` model on its Decisions API
  (`/decisions`, System One's request, so `NFKTypeSafeBackend`): see "Perplexity" below.
- **`anthropic`** is the other exception and has its own backend, `NFKAnthropicBackend`. Four differences a
  URL swap cannot cover: the key is an `x-api-key` header rather than a Bearer token, an
  `anthropic-version` header is required, `max_tokens` is required rather than optional, and a system
  prompt is a top-level field rather than a message with a role. The reply is a list of typed blocks,
  so the text blocks are joined. A caller writes the same `NFKInputMessages` either way — a leading
  system turn is lifted into the top-level field.

No preset carries a default model name. Model identifiers change faster than a release does, and a
stale default fails at the first call with a message about the model rather than about the default.
The provider's own list is the source instead: `modelsWithAPIKey:error:` (and a completion-handler
form at user-initiated QoS) returns `NFKRemoteModel`s — identifier, display name, and where the
provider publishes them `ownedBy` / `createdAt` / `contextLength` / `maximumOutputTokens`, with the
entry kept under `raw`. The output limit is stated by Anthropic (`max_tokens`, with `max_input_tokens`),
Gemini's native list (`outputTokenLimit`, `inputTokenLimit`; its OpenAI layer's list states neither, so
the `gemini` preset's list joins them from `…/v1beta/models` with `x-goog-api-key`, by name without the
`models/` prefix), OpenRouter (`top_provider.max_completion_tokens`), and Groq (`max_completion_tokens`
on a single model's entry only). OpenAI's and xAI's lists state none; xAI's Responses API defaults
`max_output_tokens` to 128,000 when unset (2026-10-22). `NFKAnthropicBackend` with `maxTokens` 0 (the
default) sends the model's Models API `max_tokens` when a request names no limit, asked once per model
name and only with a key, so the token counter's keyless builder never asks; a synchronous run that
sends it reads a stream, because a non-streamed reply that long would idle past `timeout` (Anthropic's
long-request guidance).

**Finish reasons (2026-10-22).** `NFKOutputFinishReason` takes OpenAI's vocabulary (`stop`, `length`,
`stop_sequence`, `tool_calls`, `content_filter`). `NFKFinishReasonForProviderValue` (private, in
`NFKRemoteTransport.m`) maps every provider spelling: OpenAI `finish_reason`, Anthropic `stop_reason`
(`end_turn`, `max_tokens`, `stop_sequence`, `tool_use`, `refusal`, `model_context_window_exceeded`),
Gemini `finishReason` (`STOP`, `MAX_TOKENS`, and the safety family), and a Responses `status` or its
`incomplete_details.reason`. `NFKResultWithFinishReason` keeps it consistent with the result, because
Gemini reports `STOP` with a function call and Anthropic's forced `structured_output` tool stops on
`tool_use`. `pause_turn` and Gemini's `OTHER`, `MALFORMED_FUNCTION_CALL`, `LANGUAGE`, and
`TOO_MANY_TOOL_CALLS` map to nothing, which leaves the output absent. The served
routes prefer the backend's reason and fall back to the usage-versus-limit guess.
Every preset answers the same `data[].id` envelope, hosted and local alike, so one parser serves all
fifteen; only the credential headers differ, and Anthropic paginates (`has_more` / `last_id` →
`after_id`, page size raised to 1000 from its default 20), which the catalog follows to the end. The
list is deliberately not filtered to chat models: the envelope carries no capability field, so any
filter would be a name heuristic that breaks on the next release. `NFKRemoteModelCatalog` is the
object under the convenience (timeout, session, `isReachableWithError:`, and the overridable
`sendRequest:` seam the tests stub). Readiness is not the same question:
`NFKAnthropicBackend` reports not-ready without a model because the API requires one, while an
OpenAI-compatible backend is ready with an endpoint alone, which **llama.cpp depends on** — its server
answers for whatever model it has loaded.

A preset carries one address, `baseURL`, and derives the rest (`endpointURL` = base +
`/chat/completions`, `/messages` for Anthropic, `/systemone` for TypeSafe, `/agent` and `/decisions` for
Perplexity, or `/inferkit/run` for an InferKit server; `modelsURL` = base + `/models`; `URLForPath:` for
anything else, joining with exactly one slash). The bases differ per provider in ways a caller should
not have to know (Gemini's is `/v1beta/openai`, Groq's `/openai/v1`, OpenRouter's `/api/v1`), and the
derivation reproduces the literals the presets carried before, asserted by
`testEveryOperationURLIsDerivedFromTheBase`. `providerWithBaseURL:` re-points a preset — Ollama on
another port, or on a LAN machine — keeping its identity, protocol, and key requirement.

`NFKRemoteTransport` is the shared plumbing the chat, Anthropic, transcription, and catalog classes
used to each carry a copy of: the semaphore-blocked send, `authorizeRequest:apiKey:style:` (Bearer,
or `x-api-key` + `anthropic-version`), and `errorForResponse:data:`, which turns a non-2xx status into
the code an app acts on: 429, 402, and 529 are `kNFKError_InferenceRateLimited` (back off; the
provider's `Retry-After`, seconds or an HTTP-date, rides as a date under `NFKRemoteErrorRetryAfterKey`),
400, 413, and 422 are `kNFKError_InferenceRefused` (the request is the problem, which is also where an
OpenAI-compatible content-policy rejection arrives), and every other status, a rejected key, an
unknown model, a missing path, a server fault, is `kNFKError_InferenceBackendFailure`; the status and
the body ride under `NFKRemoteErrorStatusCodeKey` / `NFKRemoteErrorBodyKey` beside the description,
which is where a provider explains itself. The two chat backends also read the model's own refusal
from a successful reply: `finish_reason: content_filter` or a `message.refusal` string on the OpenAI
shape (streamed too, from the chunk's `finish_reason` and `delta.refusal`), and `stop_reason: refusal`
on the Messages API (streamed as `message_delta`'s `stop_reason`), each `kNFKError_InferenceRefused`;
the Messages API's `stop_reason: schema_enforcement_failed` is `kNFKError_InferenceBackendFailure`;
an Anthropic stream `error` event maps its `type` (`overloaded_error` / `rate_limit_error` → rate
limited, `invalid_request_error` → refused). `NFKAsyncGenerationBackend`'s own transport goes through
the same mapping, so a 429 on submit fails the job under its code instead of being parsed for a job
id. Each class keeps its own `sendRequest:response:error:` override seam delegating there, so a test
stubs one class without touching the others. A failure that produced no response
at all is `kNFKError_RemoteUnreachable` with the URL-loading error under `NSUnderlyingErrorKey` — a
runner that is not running is a different answer from one that answered with an error or an empty
list, and an app shows "start Ollama" on that code. It is measured against a refused connection on the
discard port (`testTheTransportReportsARefusedConnectionAsUnreachable`), not stubbed.

`NFKRemoteEmbeddingBackend` is the embeddings counterpart (`POST /embeddings`; openai, gemini,
mistral, together, openrouter, perplexity, the four local runners, and an InferKit server): `NFKInputPrompt` or joined `NFKInputMessages` → `NFKOutputEmbedding`, the key the MLX
embedders answer with, so a consumer's search code is engine-agnostic. `embeddingsForTexts:error:`
batches, ordered by the provider's `index` rather than by arrival (measured: a stub returning
index 1 before index 0 comes back in text order). `backendForProvider:apiKey:modelName:` answers nil
for every other preset — it imports to Swift as the failable initializer `NFKRemoteEmbeddingBackend(for:apiKey:modelName:)`,
which the Swift example pins.

The local runners' native APIs are a second surface, and they are built (`NFKLocalModelRunner`,
`-[NFKRemoteProvider localRunner]` — a property, so Swift reads `.localRunner`; as a method it imported
as a function value and `runner?.x` failed to compile). The OpenAI endpoints say nothing about what is
installed, loaded, how large, or how to get one; the protocol's required set reads (`isRunning`,
`installedModelsWithError:`, `loadedModelsWithError:`, `detailsForModel:error:`) and its `@optional`
set changes the machine (`versionWithError:`, `pullModel:` → `NFKInferenceJob`, `deleteModel:error:`),
so an adapter adopts only what its runner has and a caller checks `respondsToSelector:` before
offering a button. `NFKOllamaRunner` adopts everything; `NFKLMStudioRunner` the reading set over
`/api/v0/models` (entries carry `state: loaded`, `type`, `quantization`, `max_context_length`; LM
Studio was not running here, so its shapes are its documented v0 rest API, stub-tested only);
llama.cpp and vLLM answer nil (nothing beyond the OpenAI surface to adapt — `/health` is what
`isReachableWithError:` already answers via `/v1/models`). The native base is the provider's base
minus `/v1` (`NFKLocalRunnerNativeBase`, private `NFKLocalRunnerSupport.h`), so a re-based preset
keeps its runner.
Measured against a live Ollama 0.33.2, read-only plus a pull/delete of a nonexistent name
(`testALiveOllamaAnswersItsNativeAPI`, gated on `INFERKIT_LIVE_LOCAL_MODEL`): `/api/tags` Already
carries `details.context_length`, `details.quantization_level`, and `capabilities` per model, so a
picker fills in one call with no `/api/show` per model; `/api/show` carries no id and keys the context
length by architecture inside `model_info` (`gptoss.context_length`), which the adapter lifts to where
`NFKRemoteModel` reads it; and a failing `/api/pull` answers HTTP 200 with `{"error":…}` as a line
Inside the NDJSON stream, so the pull job reads every line and treats an error line as failure and
`status: success` as completion — trusting the status code would report a failed pull as success. The
stream seam is `streamRequest:lineHandler:completionHandler:cancellation:` (overridable; the stub feeds
staged lines), distinct from `sendRequest:` because a streamed body cannot go through a blocking send.
`NFKRemoteModel` gained `sizeBytes` / `quantization` / `capabilities` and takes its id from `model` or
`name` where a list carries no `id` (Ollama's). A colon is legal in a URL path segment and is how
Ollama spells a tag (`llama3.2:latest`), but Foundation's `URLPathAllowedCharacterSet` encodes it to
`%3A`; `modelWithIdentifier:error:` and the LM Studio detail add `:` to the allowed set, pinned by a test.
**Two hazards from this round:** an `@[ a, b ]` literal inside an `XCTAssert…` macro argument splits
the macro on its comma unless the whole expression is parenthesized; and adjacent string-literal
concatenation as a direct element of an `@[ ]`/`@{ }` literal raises `-Wobjc-string-concatenation`
(parenthesize the element) — four of those had shipped in the catalog tests a round earlier because a
`tail` on the test log hid them. Grep the log for `warning:` without a tail.

**Pulling a Hugging Face GGUF.** Probed 2026-10-21 against a live Ollama 0.40.2 for the resolver's
local-server route (`NFKModelRouteLocalServer`), with the developer's consent to the download:

- `POST /api/pull {"model": "hf.co/bartowski/SmolLM2-135M-Instruct-GGUF:Q4_K_M", "stream": true}` streams
  `pulling manifest`, then the weights layer (`pulling 2e8040ceae78`, `total` 105454432, the GGUF's own
  size, with `completed`), then a 675-byte layer: the chat template Hugging Face's Ollama endpoint
  derives (`GET https://hf.co/v2/<repo>/blobs/<digest>` serves it in about a second).
- Ollama 0.40.2 stalled on that 675-byte layer on every attempt: its log repeats
  `d502d55c1d60 part 0 stalled; retrying` every 30 seconds, and the pull never reported `success`. The
  weights layer had completed. A client that disconnects ends the pull (`POST /api/pull` returns 200).
  So the installed listing's name for a pulled `hf.co` model was not observed here; the route matches
  the requested `hf.co/<repo>:<tag>` and `huggingface.co/<repo>:<tag>` without case.
- A tag that is no quantization (`:Q9_ZZ`) → HTTP 200, `pulling manifest`, then
  `{"error":"pull model manifest: 400: {\"error\":\"The specified tag is not a valid quantization
  scheme. …\"}"}`.
- A repository that does not exist, or one that is gated (`meta-llama/Llama-3.2-1B`), under `hf.co/` →
  `{"error":"pull model manifest: realm host \"huggingface.co\" does not match original host \"hf.co\""}`:
  the hub's 401 challenge names `huggingface.co`, which Ollama refuses to follow. Under `huggingface.co/`
  the same request answers `{"error":"pull model manifest: 401: {\"error\":\"Invalid username or
  password.\"}"}`. Ollama sends no Hugging Face token, so the route refuses a gated repository itself.

**Discovery of the local runners** removes the question a consumer cannot answer, which app the user
has running. `localProviders` is the five local presets in probe order (ollama, lmstudio, llamacpp,
vllm, inferkit); `availableProvidersAmong:timeout:` probes a list concurrently through a `dispatch_group` and
answers in the list's order, so the call costs one timeout rather than one per address and the same machine gives
the same answer twice; `firstAvailableProviderAmong:timeout:` probes in order and stops at the first
reply, which is one probe when the first address is up; `availableLocalProviders` /
`firstAvailableLocalProvider` are those two over `localProviders` at
`NFKRemoteProviderProbeTimeout` (2 s), with completion-handler forms and
`backendForFirstAvailableLocalProviderWithModelName:` as the one-call path. Every probe goes through
the instance seam `isReachableWithAPIKey:timeout:error:`, which is `NFKRemoteModelCatalog`'s
`isReachableWithError:` with the timeout set, so any HTTP reply counts and a subclass decides what
available means. The probe sends through `NFKRemoteProbeSession()`, an ephemeral session without a URL cache,
unless the provider pins a certificate or an app sets `reachabilitySession`. A class registered with
`+[NSURLProtocol registerClass:]` serves the shared session alone: measured, an ephemeral session does not reach it
even when made after the registration, and does with the class in its configuration. The separate session has a
reason: in a process that replaced itself with `execv`, opening the shared
session's stores on disk was observed to hold the first requests for about a second. `isReachableWithError:`
ignores the local cache on any session, so a stored model list never stands in for a stopped server. No key is sent, so a hosted preset answers 401 and reads as reachable; the call is
aimed at the local ports, where nothing listening is the answer that matters.
`NFKRemoteProvider` gained value equality for it: every preset getter builds a new instance, so
`firstAvailableLocalProvider` used to compare unequal to `NFKRemoteProvider.ollama` under `==` and
`containsObject:`, which the Swift example caught.

Two things this round pinned. **The tests bind a real loopback socket** (`NFKLoopbackServer` in
`NFKRemoteProviderTests`, port 0 so the kernel picks a free one, one 200 with `{}` per connection):
`NSURLProtocol` cannot serve the probe, because the catalog uses `NSURLSession.sharedSession` and a
session only consults the protocol classes in its own configuration, so a stubbed protocol is
invisible to it. Dead addresses in those tests are the discard port (9), which loopback refuses at
once. **The Swift async import shadows a blocking method of the same name:**
`+availableLocalProvidersWithCompletionHandler:` imports as `availableLocalProviders() async`, which
took the blocking `+availableLocalProviders`'s Swift name and made it unreachable ("'async' call in a
function that does not support concurrency" at the *sync* call site). The completion forms therefore
carry `NS_SWIFT_ASYNC_NAME(probeAvailableLocalProviders())` /
`NS_SWIFT_ASYNC_NAME(probeFirstAvailableLocalProvider())`. The pair that already shipped,
`modelsWithAPIKey:error:` and `modelsWithAPIKey:completionHandler:`, escapes this because the blocking
one throws and `try` disambiguates. The importer also drops a trailing noun that repeats the return
type, so `+firstAvailableLocalProvider` arrived as `firstAvailableLocal()` and now carries
`NS_SWIFT_NAME(firstAvailableLocalProvider())`; `availableProvidersAmong:timeout:` and
`firstAvailableProviderAmong:timeout:` carry their `among:timeout:` names for the same reason.
Measured on this machine with Ollama 0.33 on 11434 and nothing on 1234 / 8080 / 8000:
`firstAvailableLocalProvider` answers ollama, `availableLocalProviders` answers ollama alone.

The remaining modalities have remote backends, so every on-device direction has a hosted
counterpart on the same key (`NFKRemoteSpeechBackend` → `NFKOutputAudio` as an `NFKAudioAsset`, WAV
by default to match `NFKMLXSpeechBackend`; `NFKRemoteImageBackend` → 32BGRA `CVPixelBuffer` under
`NFKOutputImage`, choosing generations / edits / inpaint from `NFKInputImage` + `NFKInputMask` exactly
as `NFKMLXBackend` chooses; vision rides through the existing chat backends — `NFKRemoteBackend` attaches
`NFKInputImage` to the last user turn as an inline `image_url` content part, `NFKAnthropicBackend` as a
base64 `image` block before the text). Which presets serve which path was measured by probe, and the
probe needs a control: a `401` on a host that walls every path (DeepSeek answers 401 to
`/v1/nonesuch` too) proves nothing, so each host was also sent a nonsense path — served means the real
path answers 401/422/validation while the nonsense path 404s. Speech: openai, groq, together, xai,
mistral, openrouter. Generations: openai, together, xai, openrouter. Edits: openai, xai. Gemini's
OpenAI layer serves generations and no speech or edits. The four local runners serve none; DeepSeek is
undeterminable. Recorded on each
factory's `@discussion`. Vision is measured live (`testALocalVisionModelSeesTheImage`, gated on
`INFERKIT_LIVE_VISION_MODEL`): Ollama `qwen3.5:27b` given a flat blue square answers "blue" through the
content-parts shape, 23 s with the model load. `NFKImageCoding` is the public codec (ImageIO, now linked
by the core in `Package.swift` And the podspec): CGImage / 32BGRA-32RGBA CVPixelBuffer / BGRA8-RGBA8
MTLTexture → PNG or data URL; ImageIO-readable bytes → 32BGRA pixel buffer. A texture's bytes read as
straight color (`kCGImageAlphaFirst` / `kCGImageAlphaLast`), the convention InferKitMLX's image bridge
also follows, so a texture's PNG keeps every byte. The premultiplied tag the codec used before turned
straight 200 under alpha 128 into 255 and cleared the color under zero alpha. A pixel buffer reads as
premultiplied color, the form `pixelBufferWithCGImage:` draws. Its private `CGImage…`
helpers must carry `CF_RETURNS_RETAINED` in a class extension — the public method promises +1 and the
analyzer reported five RetainCount issues when the helpers it delegates to did not. Importer names the
Swift examples pin: the class factories are failable initializers
(`NFKRemoteSpeechBackend(for:apiKey:modelName:voice:)`, `NFKRemoteImageBackend(for:apiKey:modelName:)`),
`NFKImageCoding.pngData(forImage:)` keeps `forImage:` (the parameter is not the type name), and a
`CF_RETURNS_RETAINED` CF return imports managed (no `takeRetainedValue()`). Two more ObjC traps from the
round: `inline` is a C keyword and not a variable name; and the `@{ a, b }`-inside-an-XCTAssert-macro
comma split struck twice more — hoist the request into a local before the macro, every time.

The remote chat path streams, cancels, calls tools, and returns structured output — the last
asymmetries with the on-device engines are closed. `submitInferenceJobForRequest:` on
`NFKRemoteBackend` / `NFKAnthropicBackend` sends `stream: true` and parses SSE through
`NFKRemoteTransport.streamRequest:session:lineHandler:completionHandler:` (the line-delimited primitive
the Ollama pull now shares; a failing status's body is collected whole and handed to the completion,
since a provider explains a rejected request in JSON, not a stream) and `SSEDataForLine:`. Each backend
keeps an overridable `streamRequest:lineHandler:completionHandler:` seam returning the cancel block,
which becomes `job.cancellationHandler` — the generic `NFKInferenceSubmit` wrapper never wired
cancellation, so a cancelled remote job used to run to the end on the server; now it reaches the
streamed form (`respondsToSelector:`) and the task is cancelled. OpenAI deltas: `choices[0].delta.content`
appends; `delta.tool_calls[]` assemble by index (id/name in the first delta, `function.arguments`
fragments after); `data: [DONE]` finishes; a stream closing without `[DONE]` still delivers what it
delivered. Anthropic events: `content_block_start` opens a block by index, `text_delta` /
`input_json_delta` append, `message_stop` finishes, an `error` event fails. **Sampling keys (2026-09-19):** the contract's text parameters are camelCase and the services read
underscored names, so `NFKRemoteWireNames()` in `NFKRemoteBackend.m` renames them: `maxTokens` →
`max_tokens`, `topP` → `top_p`, `topK` → `top_k`, `stopSequences` → `stop`, and `repetitionPenalty`
→ **both** `repetition_penalty` (vLLM, TGI) and `repeat_penalty` (llama.cpp, Ollama), which name the
same multiplicative penalty with no server reading both. `temperature` and `seed` already carry the
wire spelling. The renaming runs before the fold, so a caller who writes `max_tokens` themselves
keeps their value. Before that, those four keys folded in as `maxTokens` and friends and every
OpenAI-compatible service ignored them, while `Docs/inference-guide.md` promised the contract's keys
work on any text engine. `NFKAnthropicBackend` reads the same five explicitly (`stop_sequences` is
its spelling for the stops) and has no repetition penalty. **Reasoning and usage (2026-09-19):**
`NFKParameterReasoningEffort` renames its value as well as its key, so it has its own table,
`NFKRemoteReasoningEfforts()`: light → `low`, moderate → `medium`, deep → `high` under
`reasoning_effort`, any other string written as it stands. The Messages API takes a budget rather
than a level only on models before Claude Opus 4.6, so there `NFKAnthropicThinkingBudgets()` maps the
three to 2048 / 8192 / 16384 under `thinking: {type: enabled, budget_tokens}`, a numeric string is an
exact budget, and anything else is refused in `urlRequestForRequest:streaming:error:`. **Model generations
(2026-09-22):** the Anthropic backend picks the shape from `modelName` by family substring (so
`anthropic.claude-…` and `claude-…@date` match). `NFKAnthropicBudgetThinkingFamilies()` (claude-3, the
4.0 / 4.1 / 4.5 models) keeps the budget. Every other name takes `thinking: {type: adaptive}` plus
`output_config.effort` (light → `low`, moderate → `medium`, deep → `high`, other strings as written,
a numeric string refused) because Opus 4.6 onward returns 400 on `budget_tokens`. An unknown name is
treated as current, because every release since 4.6 refuses the budget. Sampling goes out only on the
budget families and `NFKAnthropicSummarizingFamilies()` (Opus / Sonnet 4.6), and only when the model is
not thinking: Opus 4.7 onward, Sonnet 5, Fable, and Opus 5 / 5.5 return 400 on `temperature` / `top_p` /
`top_k`. Outside the 4.6 families the request adds `display: summarized`, since the default display
from 4.7 on is `omitted` (an empty `thinking` string, now skipped when joining the reasoning).
Thinking counts toward `max_tokens`, so an effort raises the limit by the same budget table (deep for a
pass-through level). Opus 5.5 and 5.6, Sonnet 5.5 and 5.6, Fable 5.1 and 5.2, and Mythos 5.1 and 5.2 return 400 on a forced
`tool_choice`, so there the schema goes out as `output_config.format` and the reply's JSON text is
parsed into `NFKOutputStructured`. Every model also refuses a forced tool beside
`thinking: {type: enabled}`, so a budget-family request that carries both a schema and an effort takes
`output_config.format` too. Opus 5.5 also always thinks: it refuses `thinking: {type: disabled}`,
which the backend never sends. Its effort default is `medium`, one level below Opus 5. Sonnet 5.5
(2026-09-28) refuses a forced tool, from its release notes ("Forced tool use returns 400"). Haiku
5.5 (2026-10-07) does not: its notes list sampling, `budget_tokens`, prefill, and `computer_20250124`
as 400s and say nothing about `tool_choice`. Neither 5.5 model takes sampling, which the
current-model default already covers. Fable 5.2 and Mythos 5.2 (`claude-fable-5-2`,
`claude-mythos-5-2`, 2026-11-09) refuse a forced tool, from the tool-use page's forced-tool table
("`any` and `tool` return a 400 error", the token-counting endpoint included). Read 2026-11-18 from
the release notes, the 5.2 migration guide, and the thinking and prefix-check pages:
- Both have a 1M context and 128K output, and always think adaptively: `thinking: {type: disabled}`
  and a budget return 400. The effort levels are `low` to `max`, and the API default is `high`.
- A non-default `temperature`, `top_p`, or `top_k` returns 400 whether or not the model thinks.
  `top_p` defaults to 0.99, so 1 is refused. From API version `2026-10-21` any value returns 400 on
  every model. `NFKAnthropicAPIVersion` is `2023-06-01`, and the current-model default sends none.
- The prefix check applies to every account. An assistant turn that carries thinking blocks goes
  back as the API returned it. A request whose `system`, `tools`, or an earlier message changed
  after a thinking block was produced returns 400 (`messages.{i}.content.{j}: Invalid `signature`
  in `thinking` block. The block is bound to a different conversation.`), and a retry of the same
  body fails again. Fable 5.1, Mythos 5.1, Opus 5.5, Sonnet 5.5, and Haiku 5.5 run the same check;
  Mythos 5.1 answers 400, and the other four answer 400 or let the failing block through. The
  backend replays an assistant turn's blocks with their signatures, so a caller that edits the
  system prompt or the tools in the middle of a conversation meets this error.
- `recoversFromPrefixMismatch` (YES by default, user decision 2026-11-18) handles the 400. The
  match is the sentence "The block is bound to a different conversation", which Anthropic's
  error page says to match alone. The backend removes the named block and every `thinking` and
  `redacted_thinking` block after it, keeps every other block, and sends once more. Two
  neighbouring wire messages of one role make the named position unreadable against the array
  (the API counts them as one message), and every thinking block is removed then. A second
  refusal is the error. The run, the streamed job, and `tokenCountForRequest:error:` recover. The
  result lists each removed block under `NFKAnthropicBackendInputTransformationsKey` as
  `{type: thinking_removed, path}`. The caller's messages still hold the refused blocks, so each
  later run of that conversation costs a refused request and a resend, and loses the thinking
  produced since.
- `prefixMismatchBehavior` sends `thinking.block_binding.prefix_mismatch_behavior` (`error` or
  `drop_block`) with the beta `thinking-binding-controls-2026-08-01`. The field without the
  header is a 400 ending `block_binding: Extra inputs are not permitted`. With `drop_block` the
  API drops the invalid blocks and answers, and its `input_transformations` entries
  (`{type: thinking_dropped | thinking_mismatch_allowed, path, reason}`) come back under the same
  output key, from the body, a batch item, or the stream's `message_start`. The setting acts on
  one request, so it stays set for the rest of a conversation whose history holds the change.
  The object needs `thinking.type: adaptive`, so a request without an effort gains
  `{type: adaptive}`, which is what these models run unasked. `NFKAnthropicModelRunsPrefixCheck()`
  says who is sent it: every `claude-` name outside `NFKAnthropicEarlierModelPattern`, which covers
  the nine models the prefix-check page lists and any later release. An earlier Claude model, a
  `muse-` model, and a deployment's own name are sent neither the field nor the header. `count_tokens` takes the
  setting under the same header and returns no `input_transformations`. A batch item with the
  setting unset is never refused: the API drops the failing blocks.
- Unverified live: the 400's text and the recovery rule are quoted from Anthropic's error page.
  The pages do not say which cloud platforms and gateways pass the beta header, or where
  `message_delta` carries `input_transformations` after a mid-stream fallback. A mid-conversation
  `role: system` message is lifted into the top-level `system` field, which is itself a prefix
  change on these models; that handling predates the recovery and is unchanged.
- Fast mode is `speed: "fast"` with no beta header, a body field the backend passes by name.
  `computer_toolset_20260801` replaces `computer_20251124`, which returns 400 outside Bedrock.
- Fable 5.1 drops 5.2's thinking blocks without an error, and 5.2 reads Opus 5.5's.

Opus 5.6 and Sonnet 5.6 (`claude-opus-5-6`, `claude-sonnet-5-6`; `global.anthropic.` / `us.anthropic.`
on Bedrock's `bedrock-runtime`) joined the prefix-check list on 2026-12-23. Read that day
from their release notes, the 5.6 migration guide, and the prefix-check and structured-output pages:
- Both have a 1M context and 128K output, always think adaptively, and take the efforts `low` to `max`
  with `medium` as the default. `thinking: {type: disabled}`, a budget, sampling, a forced
  `tool_choice`, and a prefill return 400, as on Opus 5.5. Sonnet 5.6 refuses the `between_tools`
  thinking type that Sonnet 5.5 takes.
- `NFKAnthropicEarlierModelPattern` names the Claude models released before preserved thinking: the 3
  and 4 generations, Mythos Preview, and the 5.0 models, in the dotted and dated spellings too. The set
  is closed, so a new release needs no row. `NFKAnthropicModelTakesForcedTool()` is that set, Haiku
  5.5, and any name without `claude-`. Every other `claude-` name takes `output_config.format` (user
  decision).
- A name without `claude-` can hide a model that refuses a forced tool. The refusal is a 400 before the
  model runs: `tool_choice: type "tool" and "any" are not supported for this model.` The backend then
  moves the schema to `output_config.format`, sends once more, and remembers the endpoint and the model
  name for the life of the backend. The run, the streamed job, and `tokenCountForRequest:error:`
  recover; the count drops the tool alone, since `count_tokens` takes no `output_config`. A batch item
  is not sent again. A request can meet this refusal and then the prefix check's, and each recovery
  applies once.
- `NFKAnthropicLiveTests` runs the schema shapes, the renamed deployment, and the prefix recovery
  against the API where `INFERKIT_ANTHROPIC_API_KEY` is set.
- `stop_reason: schema_enforcement_failed` is new: the output misses the schema of
  `output_config.format` or of a strict tool. The reply is a billed 200, `content` can be empty or cut
  short, an earlier tool call can stay in it, and a batch item that carries it is `succeeded`.
  Anthropic's page says to discard the reply, run none of its calls, and send the request again.
  `errorForStopReason:` fails the run, the streamed job, and the batch item. The backend does not
  resend, because server tools may already have run. On Bedrock the case is a 400, which arrives as
  `kNFKError_InferenceRefused`.
- Most schema keywords outside JSON Schema (`nullable`) return 400, and so do some MCP server names
  (`localhost:8080`, for its colon). The backend sends both as the caller wrote them.
- A failed prefix check is a 400 on every account. Opus 5.6 reads the thinking of Opus 5.5, Sonnet 5.6,
  Fable 5.2, and Mythos 5.2. No other model reads Opus 5.6's blocks, and Opus 5.6 alone reads Sonnet
  5.6's. Opus 5.6's blocks work only in the account that produced them or a linked one. The API drops a
  block it cannot use without an error.
- A `summarized` display arrives when the thinking block ends. Until then the stream carries an empty
  `thinking_delta` about once a second, which reports no partial result.
- Opus 5.6 requires 30-day data retention: an organization under zero data retention that is not
  eligible gets a 400. Sonnet 5.6 has no such requirement.
- `speed: "fast"` can return an error, the `output-300k-2026-03-24` batch beta has no effect, and
  `computer_20251124` returns 400 on Bedrock too. The backend passes these through as body fields.

**OpenAI reasoning families (2026-12-24).** The rules live in `NFKRemoteModelRules`, which the chat and
Responses backends share.
- `NFKRemoteModelIsOpenAIReasoning` matches `gpt-5` and later and the o-series by pattern, with an optional
  `ft:`, so a release needs no row. `gpt-oss-*`, `gpt-35-turbo` (the usual Azure name of GPT-3.5), and a
  router's `openai/gpt-…` do not match. These models refuse `max_tokens` on Chat Completions, which
  becomes `max_completion_tokens`.
- OpenAI deprecates `max_tokens` for every chat model, so its own host (`api.openai.com` and the regional
  hosts) always gets `max_completion_tokens`. That covers `chat-latest` and `gpt-rosalind-research`.
- `temperature`, `top_p`, `logprobs`, and `top_logprobs` go out only at the effort `none`. The default effort
  is `none` on `gpt-5.1`, `gpt-5.2`, `gpt-5.4`, `gpt-5.4-mini`, and `gpt-5.4-nano`, a closed set, and `medium`
  on GPT-5.5 and later. The `-pro` and codex models have no `none`.
- The Chat Completions reference says to omit `stop` "for models that do not support stop sequences,
  including `gpt-6.3-astra` and `gpt-6-luna`". The backend applies stops to the reply for GPT-6 and later.
  Whether GPT-5.x refuses `stop` is unconfirmed, so it is sent there and a refusal is recovered from.
- GPT-5.6 Sol (`gpt-5.6-sol`) and Luna (`gpt-5.6-luna`, the low-cost tier; Terra sits between them) take
  `reasoning_effort` `none` / `low` / `medium` / `high` / `xhigh` / `max`, which pass through.

**A name that hides the model (2026-12-24).** An Azure `model` is the deployment's name, and a gateway can
use any other. `NFKRemoteFieldRefusals` reads the refusal.
- The error-codes guide says to check `error.code` for the reason and `error.param` for the field on an
  HTTP 400, and that either can be missing. The class acts on `unsupported_parameter`, and on
  `unsupported_value` for a sampling field, when the field was in the body and is one the backend can leave
  out: the four sampling fields, and on chat `max_tokens` and `stop`. It never reads the message text. A 400
  that names no field stands.
- The refusal is recorded for the endpoint, the model name, and (for sampling) the effort, for the life of
  the backend. Each resend drops or renames one field, so the loop ends.
- The blocking, streamed, background, and local-video paths resend. The steering socket, the token count,
  and a batch only read the record.
- Azure's reasoning page also lists `presence_penalty`, `frequency_penalty`, and `logit_bias` as refused.
  They have no contract key, so a caller who writes one gets the service's error.
- Not tried against a live service: no key was available. Whether xAI, Azure, or a gateway answers with
  both `code` and `param` is unconfirmed, and one that does not fails the run as before.

**Audit of name-dependent requests (2026-12-24).** Every backend but `NFKAnthropicBackend`, which has its
own notes above. Each was checked for a later model, a custom name, and a prefixed or dotted spelling.

| Place | Verdict |
|---|---|
| Chat: token limit, sampling, stops | Fixed: pattern, closed older sets, recovery from a refusal |
| Responses: sampling | Fixed the same way; its limit is `max_output_tokens` for every model |
| Black Forest Labs image fields | Fixed: closed older sets; a later model takes `images` or `start_frame` |
| Transcription: diarizing model, `languages` | Fixed: read from `response_format`; closed set for `language` |
| Realtime: OpenAI transcription `language` | Fixed: the same closed set |
| Realtime: Gemini `transcribe` / `translate` | Fine: Google's ids are fixed and carry the word, and `extraConfiguration` overrides the setup |
| Speech: ElevenLabs music and sound routes | Fine: fixed ids whose family prefix is stable |
| Embeddings: Perplexity contextualized | Fine: both spellings are read |
| Documented voices | Fine: a listing only; an unknown model answers `kNFKError_InferenceUnsupported` |
| Gemini generateContent, Interactions, Decisions | Fine: only a `models/` prefix is added; the caller picks a level or a budget |
| OpenCode and Perplexity routes | Fine: an unknown name goes to chat completions, and `providerWithAPIStyle:forModelName:` states another route |
| Mistral Conversations, OpenAI Decisions, image, video, OCR, moderation, classifier, reranker, completion | Fine: the style comes from the provider or the caller, never from the name |
| Token counter, batches, catalog, the server, the companions | Fine: no name rule of their own |

**Model audit (2026-09-22).** The providers' official model pages were checked against the request
shapes:
- **Anthropic:** there is no Claude Opus 5.1. The Opus line runs `claude-opus-5` → `claude-opus-5-5`
  (released 2026-09-22) → `claude-opus-5-6` (2026-12-21); "5.1" is Fable 5.1 and Mythos 5.1, and "5.2" is Fable 5.2 and Mythos 5.2
  (released 2026-11-09). The deprecations table and the thinking
  troubleshooting page are the sources for the family tables above. `claude-mythos-preview` is
  deprecated but served, accepts a budget, and does not refuse a forced tool.
- **OpenAI:** `gpt-6-astra` / `-sol` / `-luna`, `gpt-5.6-sol` / `-terra` / `-luna`, `gpt-5.5`, and
  `gpt-5.4` (+ mini / nano) serve Chat Completions; the `-pro` models and `gpt-5.3-codex` are
  Responses-only. `gpt-6-astra` has no `none` effort. `max` exists only on the GPT-6 and GPT-5.6 families.
  None of the model pages says whether `max_tokens` is refused; `max_completion_tokens` is the
  documented field. `gpt-6-cyber` (model page read 2026-11-18, no release date on it) serves Chat
  Completions and Responses and no Batch or Realtime, with a 1,050,000-token context, 128,000 output
  tokens, text and image input, and access limited to organizations approved for Daybreak Red. The
  `gpt-6` prefix rules cover it.
- **GPT-6.2 Astra and Sol (`gpt-6.2-astra`, `gpt-6.2-sol`, model pages and "Using GPT-6.2" read
  2026-11-20):** the `gpt-6` prefix rules cover both. The model pages state:
  - Chat Completions, Responses, and Batch; no Realtime, Assistants, or fine-tuning, and no Flex
    processing (`service_tier: flex`). "Tool calling requires Responses", so a tool request belongs on
    `NFKRemoteResponsesBackend`; the chat backend sends it and the service's error passes through.
  - Context 1,050,000 tokens, input up to 922,000, output up to 128,000; text and image in, text out.
  - Efforts `low`, `medium`, `high`, `xhigh`, and `max`. The API rejects `none`; the guide says to send
    `low` where `none` or `minimal` was sent. The guide tells callers to omit `temperature`, `top_p`,
    `logprobs`, and `top_logprobs`, which the backends already drop for a reasoning model.
  - Pro is a request mode, `reasoning.mode: pro` on Responses, not a model name. The mode passes by
    name. OpenRouter lists `openai/gpt-6.2-astra-pro` and `openai/gpt-6.2-sol-pro` as names of its own.
  - From GPT-6.2 on, Responses drops reasoning items after an edit to the earlier conversation (a
    prefix edit) or a model downgrade, and appends top-level `instructions` after `input`, billed at
    the uncached rate.
  - Per million tokens: Astra $8 input, $0.40 cached, $40 output; Sol $2, $0.10, $10. Input past
    272K tokens doubles the input rate and raises output 1.5 times for the whole request.
- **GPT-6.3 Astra (`gpt-6.3-astra`; the launch post, model page, "Using GPT-6.3" migration guide, and
  the persistent-reasoning, video-understanding, reasoning, and pricing guides, read 2026-12-18 as their
  `developers.openai.com` `.md` twins):** the `gpt-6` prefix rules cover it. No Sol or Luna 6.3 and no
  snapshot id is listed.
  - Chat Completions, Responses, and Batch; no Realtime and no fine-tuning. Context 1,050,000 tokens,
    input up to 922,000, output up to 128,000. Text, image, and audio in; text out. Knowledge cutoff
    2026-05-18.
  - Efforts `low`, `medium`, `high`, `xhigh`, and `max`; `none` and `minimal` are not listed. Pro mode
    (`reasoning.mode: pro`) is not supported, and the migration guide says to remove it. The guide also
    says to send `service_tier: fast` where `ultrafast` was sent; Ultrafast is not offered for 6.3.
  - Video is read by a service-run tool, on Responses only: `{type: video_read, execution: server}` in
    `tools`, and the clip as an `input_video_reference` part `{type, execution: server, file_id}` naming
    a Files API upload (`purpose: user_data`). The reply adds `video_read_call` items (`video_id`,
    `start_seconds`, `end_seconds`, `modalities`, `frames {fps, size, crop}`, `compression`) and
    `video_read_call_output` items (`frames` of `{timestamp_seconds, image_url}`, `audio` of
    `{start_seconds, audio_url}`). The model picks the frame rate. A failed read still reports
    `status: completed`, with the reason in `output`. With `execution: client` the app serves the reads
    and answers `video_metadata_call_output` items itself. Background mode with video reads requires
    `store: false`. Frames bill as image input and audio at about 20 input tokens a second.
    Built 2026-12-19 (stub-transport tests; unverified live):
    - `readsVideoThroughTool`, which `backendForProvider:` sets for openai alone, sends an
      `NFKRemoteFile` whose `mimeType` starts `video/` as `input_video_reference {execution: server,
      file_id}`. Off, as on Meta and every other preset, the file stays `input_file`. OpenAI's upload
      record names no MIME type, so `NFKRemoteFileStore` keeps the type the upload went up with.
    - A video the input names (that part, a caller-written one, or a replayed `video_read_call`) adds
      `{type: video_read, execution}` in the video's execution unless the tools already name one. A
      continuation over `previous_response_id` that sends no video names the tool itself.
    - A background run whose tools include `video_read` sends `store: false`; a caller's `store`
      parameter wins.
    - Each `*_call_output` item becomes the `output` of the server-tool entry with its `call_id`: a
      read's `{frames, audio}` object, or the failure string. A `video_read_call` entry's `input` is the
      read it asked for (`video_id`, `start_seconds`, `end_seconds`, `modalities`, `frames`,
      `compression`).
    - Client execution goes by wire shape: the caller writes the part with `execution: client` and a
      `video_id`, and answers each read with a `video_read_call_output` (or
      `video_metadata_call_output`) item as a message that has a `type` and no `role`, which goes into
      `input` as written. With `readsVideoLocally` the backend does this itself.
    Local reads, built 2026-12-22 (stub-transport tests; unverified live):
    - `readsVideoLocally` (off by default) sends `NFKInputVideo` as `input_video_reference {execution:
      client, video_id}` with `{type: video_read, execution: client}`, and answers the reads. The
      `video_id` is `video-` and 16 hex digits of the path's SHA-256, so the path and name stay here and
      a later turn names the same clip. A `video_id` from any other clip gets a sentence for an answer.
    - `NFKResponsesVideoReader` answers one call. Metadata is `{duration_seconds, width, height,
      source_fps, has_audio}`, in display orientation. Frames are JPEG from `start_seconds` up to
      `end_seconds` at `frames.fps`, the crop taken in display pixels before the resize. Audio is mono
      16-bit WAV at 24 kHz whose first sample is `start_seconds`. OpenAI's sample caps a read at 16,384
      frames; the reader answers a larger one with a sentence, and a `frames.size` over 8192 × 8192 pixels
      the same way. A failed read is `status: completed`
      with the sentence in `output`, which is what the service's own reader reports.
    - `NFKResponsesTurns` holds the run across responses. A stored run continues with
      `previous_response_id` and the answers alone. A run with `store: false`, which a background run
      is, sends the whole history again and asks for `reasoning.encrypted_content`.
    - A reply that also calls a function finishes the run: the app owes that answer. The answered reads
      travel in `NFKOutputAssistantMessage`. `maximumVideoReadTurns` (32) bounds the rounds and reports
      `NFKOutputToolTurnLimitReached`.
    - Text, citations, and function calls are the last response's; tool results, reasoning, images, and
      usage are every response's. A streamed run's partial text starts over with each response.
    - `NFKParameterVideoFrameCount` and `NFKRemoteBatch` send sampled frames: a batch has nothing to
      answer its reads.
  - Audio understanding, on Responses only (the audio-understanding guide, read 2026-12-19 as its `.md`
    twin, which names GPT-6.3 Astra as the one model that reads audio on Responses). The part
    is `{type: input_audio, file_id}` for a Files API upload (`purpose: user_data`) or
    `{type: input_audio, audio_url}` with a base64 data URL. Media types: `.wav` `audio/wav`, `.mp3`
    `audio/mpeg`, `.m4a` `audio/mp4`, `.webm` `audio/webm`, `.ogg` `audio/ogg`, `.pcm` `audio/pcm`.
    Raw PCM is mono signed 16-bit little-endian and adds `format: {type: audio/pcm, sample_rate}`,
    8,000 to 48,000 Hz; the guide shows `format` on no other case. Limits: 20 minutes a recording,
    100 MiB an upload, 50 MiB an inline data URL with its prefix, and 64 MiB of decoded audio a
    request across every recording, earlier turns and tool results included, refused as
    `audio_too_large`. No count limit. About 600 context tokens a minute; billing counts 1,200 input
    tokens a minute, the 2x audio multiplier included. A `prompt_cache_breakpoint` on the audio item
    caches it. The guide shows no audio output and no audio in a tool result. Built 2026-12-19:
    `readsAudio`, set by `backendForProvider:` for openai only, sends `NFKInputAudio` as `audio_url`
    (the extension picks the media type; NSData goes as `audio/wav`; a `.pcm` `NFKAudioAsset` adds
    `format` with its sample rate when it states one) and an audio `NFKRemoteFile` by `file_id`, which
    an `NFKRemoteFileStore` upload qualifies as because the store keeps its upload's MIME type. The
    limits pass through unchecked. Every other preset still refuses `NFKInputAudio` and sends an audio
    `NFKRemoteFile` as `input_file`. Several clips, built 2026-12-22: `NFKRemoteAttachments` lists
    `NFKInputAudio` and then each of `NFKInputAudios`, and every remote backend that sends a clip sends
    each as a part of its own, in order: chat completions, Responses, generateContent, Interactions,
    Gemini's Decisions API, and the embedding backend. The Messages route refuses either key.
  - Persistent reasoning (beta; the launch post calls it "persistent mode"):
    `reasoning: {experimental: {persistent: {deadline: "24h"}}}` with `background: true`, a
    `{type: clock}` tool, and no `reasoning.effort`. `"24h"` is the only value. The reply adds
    `reasoning_deadline`, `current_time_reminder`, `clock_call`, and `clock_call_output` items. A
    `configuration_update` input item renews the deadline mid-turn. A turn past the deadline ends
    `incomplete` with `incomplete_details.reason: reasoning_deadline_exceeded`, and a tool result sent
    after it answers 400. Each continuation repeats the `reasoning` settings and the tools. Not with the
    Conversations API or `truncation`. Over WebSocket, `response.steer` adds input to a running turn.
    The guide says the client sends no result for a `clock_call`; the service answers it with the
    `clock_call_output`. Built 2026-12-19 (stub-transport tests; unverified live):
    - `NFKParameterReasoningDeadline` (the service's string, `"24h"`) becomes
      `reasoning.experimental.persistent.deadline`, adds `{type: clock}` unless the tools name it, and
      runs the request as a background job whatever `runsInBackground` says, polled like any other, a
      stream included. `NFKParameterReasoningEffort` beside it goes out too, and the service refuses
      the pair. A continuation repeats the parameter, which repeats the settings and the clock.
    - `NFKParameterRenewsReasoningDeadline` appends `{type: configuration_update, reasoning:
      {experimental: {persistent: {deadline}}}}` after the request's input, which follows a tool
      result. The reply's assistant turn (`NFKOutputAssistantMessage`) records the update ahead of its
      output items, so a replayed history puts it back between the tool result and the reply.
    - `reasoning_deadline` and `current_time_reminder` items, and a `clock_call_output`'s time, come
      back under `NFKOutputReasoningDeadline` as `{deadline, reason, currentTime}` strings. The
      `clock_call` and its output are a server-tool entry. Every timing item replays in the assistant
      turn.
    - `incomplete_details.reason: reasoning_deadline_exceeded` maps to `NFKFinishReasonDeadline`; the
      background job finishes with its partial result and that reason, not an error.
    - A message that is an input item (`type`, no `role`) goes into `input` as written, which is how a
      `configuration_update` for an effort change reaches the service.
  - Steering a running reply (the steering and WebSocket-mode guides, read 2026-12-22 as their `.md`
    twins). The socket is `wss …/v1/responses`. `response.create` carries the Responses body without
    `stream` and `background`, and `response.steer {previous_response_id, input}` adds input to the
    response in progress. The service answers `response.steer.accepted {steer: {id,
    previous_response_id}}`, `.pending`, or `.failed` with an error. An accepted input ends the response
    `incomplete` with the reason `steered`, or lets it complete, and the service then starts the next
    response itself. The client sends `response.create` again only to return tool results, and the
    accepted input is prepended to them. A connection lasts 60 minutes. Built 2026-12-22 (scripted-socket
    tests; unverified live):
    - `submitSteerableJobForRequest:` returns an `NFKSteerableInferenceJob`, whose
      `steerWithRequest:completionHandler:` sends the input. `NFKResponsesSocketRun` drives the socket on
      a serial queue. `socketForRequest:` is the seam and defaults to `NFKRealtimeWebSocket`.
    - Input sent before the first `response.created` waits for it. An input's handler reports success
      when the following response starts, because that is when the model has it: an accepted input can
      still fail (`successor_creation_failed`).
    - A reply that calls a function finishes the job and fails the input still queued, since the service
      holds it for a tool result that arrives over another connection.
    - A connection lost while a finished reply waits for a steered one leaves that reply as the result.
      Lost at any other point it fails the job.
    - Reads of a local clip are answered on the same connection with `previous_response_id`, stored or
      not, since the connection keeps its latest response.
    - A steering request with any turn but the user's is refused here, since the service takes user
      messages alone. Its parameters are not sent.
    - `NFKRealtimeWebSocket` takes messages up to 64 MiB; `NSURLSessionWebSocketTask` stops at 1 MiB,
      below one event that carries a read's frames.
  - Per million tokens, unchanged from GPT-6.2 Astra: $8 input, $0.40 cached, $40 output; past 272,000
    input tokens, $16, $0.80, and $60 for the whole request. Batch is half the standard rate, Fast mode
    twice it, and an eligible background request 30% (2-hour window) or 40% (8-hour window) below it.
  - No retirement date for `gpt-6.2-astra` is stated.
- **GPT-Live 1.2 (`gpt-live-1.2`, released 2026-12-18; the announcement, model page, and the live,
  live-conversations, voice-webrtc, voice-websockets, pricing, and deprecations guides read 2026-12-18
  as their `.md` twins, the last only in part):** audio, text, and video in; audio and text out; full
  duplex, with function calling through delegation. GA or preview is not stated.
  - The live guides now document a WebSocket beside WebRTC: `wss://api.openai.com/v1/live/sessions`, no
    query parameters, `Authorization: Bearer`. This is not the Realtime API's `/v1/realtime`: the first
    message is `session.start`, and the events are `session.*`. Client: `session.start`,
    `session.update` (only the fields marked changeable), `session.close`, `session.input_audio.append
    {audio}` (base64), `.mute`, `.unmute`, `session.instructions.append`, `session.thinking.append`,
    `session.commentary.append`, and `response.create`. Server: `session.started`, `session.updated`,
    `session.closed`, `session.output_audio.delta`, `session.input_transcript.delta`,
    `session.output_transcript.delta {delta, start_ms, end_ms}`, `session.thinking.appended`,
    `session.input_audio.muted` / `.unmuted`, `response.event` (a nested Responses event), and `error`.
  - Session fields: `model`, `instructions` (up to 16,384 tokens), `input` (up to 128 messages, 8,192
    tokens), `audio.format` (`audio/pcm` at 24 kHz by default or 16 kHz, `audio/pcmu` or `audio/pcma` at
    8 kHz, fixed at start), `audio.output.voice` (default `marin`), `speech_eagerness` (`low`, `medium`,
    `high`), `delegation {type: client | responses}` with tools under `delegation.responses.tools`, and
    `store` (default false).
  - Video goes only over WebRTC: a send-only H.264 video track on the same peer connection. The
    WebSocket page lists no video event.
  - $0.05 a minute active audio, $0.07 with video, $0.02 standby, billed per second; a WebRTC session
    bills 15 s at creation, credited later. `gpt-live-1` is deprecated (notice 2026-12-01, shutdown
    2027-06-01, replacement `gpt-live-1.1`).
  - Built 2026-12-19 as `NFKRealtimeAPIStyleOpenAILive`; see "Realtime sessions". The pages do not say
    whether `gpt-live-1` or `1.1` accept the WebSocket.
  - Re-read 2026-12-19 (voice-websockets and live-conversations in full, live and live-delegation, the
    last verbatim to about 40,000 of 61,000 characters):
    - `session.start` is `{type, event_id, session: {…}}`: the fields sit under `session`. The format
      is `session.audio.format {type, rate}` and covers input and output; no `audio.input` exists.
      `delegation` omitted or null is client mode; `delegation.responses` takes `model` (marked
      required; `gpt-6-luna` is the guide's default), `instructions`, `tools`, `tool_choice`,
      `parallel_tool_calls`, `max_output_tokens`, `service_tier`, `reasoning`, `text`, and
      `include_input_audio`. Seed `input` items are `{type: message, role, content: [{type: input_text,
      text}]}`. "Wait for `session.started` before sending audio or application commands"
      (re-read 2026-12-22); the pages do not say what becomes of audio sent earlier, whether
      `session.close` may precede it, or whether the socket survives a refused `session.start`. Their
      samples read audio only after it. A fork is `wss …/v1/live/sessions/{id}/fork`.
    - Client events not in the first reading: `response.item.create {item}` (Responses mode; a function
      result is `{type: function_call_output, call_id, output}`, and `response.create` resumes the run
      once every pending call has a result). `session.update` changes `delegation.responses` alone.
      The append events carry `{event_id, delegation_id, content}`, `delegation_id` null for the whole
      session, `content` up to 500 tokens.
    - Server events not in the first reading: `session.usage.updated {usage.seconds, context_window
      {usage_ratio}}`, `session.delegation.created {offset_ms, delegation {id, target: client |
      responses}}`, `session.paused` / `.resumed` (standby, tied to WebRTC), and append
      acknowledgements carrying `client_event_id`. `session.output_audio.delta` carries `delta`; the
      transcript deltas carry `delta`, `start_ms`, `end_ms`. `response.event` is `{delegation_id,
      event}`; a function call arrives as the inner `response.output_item.done` with a
      `function_call` item. `error` is `{error: {type, code, message, param, client_event_id}}`.
    - No event marks the end of a spoken turn or of output audio.
    - Unconfirmed: whether `event_id` is required (the session sends none), the shapes of
      `session.input_audio.unmute` and the WebSocket `session.update` envelope (sent as
      `{type: session.update, session: {delegation}}`), how a client-mode delegation receives its task
      (`session.delegation.created` carries no task text), and the delegation model's default (the
      session names `gpt-6-luna` when it sends tools).
- **xAI:** "presencePenalty, frequencyPenalty, and stop cannot be used with reasoning models"
  (grok-4.5 / 4.6 / 4.7, the 4.20 reasoning models). `NFKRemoteModelRefusesStopSequences` covers every
  `grok-` name but the closed set that takes stops: Grok 2, Grok 3 without `mini`, the beta and vision
  models, and names containing `non-reasoning`. The backend drops `stop` and cuts the finished text at the earliest stop (the streamed partials run past it). Chat Completions is
  xAI's legacy endpoint. On the realtime socket `grok-voice-latest` points to `grok-voice-3.0` and
  `grok-voice-2.0` is deprecated (voice agent guide read 2026-11-18). The socket also takes
  `audio/pcmu` and `audio/pcma` at 8 kHz, `audio/opus` at 24 kHz, and a `binary` transport;
  `NFKRealtimeSession` configures `audio/pcm` and sends base64 JSON events.
- **Mistral:** a reasoning reply (`reasoning_effort` set on `mistral-medium-3-5` / `mistral-small-4`)
  returns `message.content` as chunks, `{type: thinking, thinking: [{type: text, text}]}` then
  `{type: text, text}`, blocking and streamed; `appendContentChunks:toText:reasoning:` reads both into
  the text and `NFKOutputReasoning`. Its effort values are `none|minimal|low|medium|high|xhigh`.
- **Mistral 5 (`mistral-5-nano`, `mistral-5-flash`; the announcement and both model pages, read
  2026-12-18):** public previews released 2026-12-17 with NVIDIA, version v5.0. Each page also shows
  `mistral-5-0-nano` / `mistral-5-0-flash` without saying what that string is. Both serve chat
  completions, function calling, structured outputs, Agents and Conversations, connectors, prefix, and
  batches; FIM is not listed. Context 1M tokens and output up to 256K. Neither page names a
  `reasoning_effort` or a thinking switch. Per million tokens: Nano $0.105 input, $0.0125 cached, $0.30
  output; Flash $0.21, $0.025, $0.60. The weights are open (see `Docs/porting-candidates.md`). The
  presets need no change: the model name is the caller's.
- **Mistral retirements (the models page, read 2026-12-18):** `codestral-2508` / `codestral-latest`
  retire 2026-12-31 with no replacement named; `mistral-medium-3-5` / `mistral-medium-latest` and
  `mistral-large-2512` retire 2027-04-30 in favor of Mistral Large 4.
- **Gemini (OpenAI layer):** current `gemini-4-argon` (GA 2026-10-13), `gemini-3.8-flash`,
  `gemini-3.6-flash`, `3.5-flash-lite`, `3.1-pro-preview`, `3.1-flash-lite`; `gemini-3.7-flash` and
  `gemini-3.5-flash` were deprecated 2026-10-08 and their names route to 3.8 and 3.6. The 2.0 models
  shut down 2026-06-01. 3.x cannot turn reasoning off. `temperature` / `top_p` / `top_k` were
  deprecated 2026-07-21 with no stated rejection, so the backend still sends them; Argon ignores them.
  The OpenAI page maps Argon's `reasoning_effort` minimal→low and documents no long decode on this
  layer.
- **Gemini 4 Carbon, Hydrogen, and Neon (read 2026-11-18):** `gemini-4-carbon` (GA 2026-11-10, paid
  tier only), `gemini-4-hydrogen` (GA 2026-11-12), and `gemini-4-neon` (GA 2026-11-18, paid tier
  only) join Argon. Each takes text, image, audio, video, and PDF input and writes text, on
  generateContent, Interactions, the OpenAI layer, and Batch. None is served on Live. The request
  rules, from each model's page and "what's new" page:
  - The context is 1,048,576 tokens shared by input, thinking, and output. A request writes 65,536
    tokens, or up to 1,048,576 through long decode, which works as it does for Argon on both native
    APIs and is absent from the OpenAI layer.
  - Thinking cannot be turned off, and `minimal` is an error on the native APIs. Carbon takes `low`,
    `medium` (its default), and `high`. Hydrogen and Neon take `low`, `medium`, `high` (their
    default), and `xhigh`. Both native backends pass a level the contract does not name as written,
    so `xhigh` reaches the service; the OpenAI layer accepts `xhigh` for Hydrogen and Neon only.
  - Carbon ignores `temperature`, `top_p`, and `top_k`. Hydrogen and Neon ignore an in-range value
    and answer 400 to an out-of-range one. The backends send what the request carries.
  - Explicit caching is not supported on Carbon; implicit caching is.
- **Gemini Helium (`gemini-helium`; the announcement, the model page, "what's new in Gemini Helium",
  the long-decode guide, pricing, and deprecations, read 2026-12-18 as their `.md` twins):** stable,
  released 2026-12-18 on the free and paid tiers, on generateContent and Interactions. The id has no
  `gemini-4-` prefix. It succeeds Gemini 4 Hydrogen, which has no shutdown date.
  - Text, image, video, audio, and documents (PDF, Office, OpenDocument) in; text out. Context
    1,048,576 tokens shared by input and output; 65,536 output tokens a request, or up to the rest of
    the context through long decode (Interactions `background: true` with `max_output_tokens` above
    65,536, or `requires_continuation` with a `continuation_token`).
  - `thinking_level` takes `minimal`, `low`, `medium`, `high` (the default), and `xhigh`; `minimal` is
    new against Hydrogen. The backends pass the level as written.
  - The migration section says to remove `temperature`, `top_p`, and `top_k`; `top_k` answers 400 on
    Interactions. The backends send what the request carries.
  - No Live API, no explicit caching (implicit only), and no image or audio output. A video's
    `processing` defaults to `auto`, except on a background request, where it is `static`. A PDF reads
    as `page_image` by default.
  - Per million tokens: $1.50 input, $7.50 output including thinking, $0.075 cached; Batch and Flex
    half, Priority $2.70 and $13.50. No long-context tier is listed.
  - Not stated: whether the OpenAI layer serves it.
- **Gemini changes since the 2026-10-13 audit (changelog read 2026-11-18):**
  - 2026-10-26: new paid-tier projects store generateContent requests by default; `store: false`
    opts out, and it passes by name.
  - 2026-11-02: `gemini-2.5-pro` and `gemini-2.5-flash` are deprecated and route to
    `gemini-3.8-flash` and `gemini-3.5-flash-lite` from 2026-12-01. `gemini-2.5-flash-lite` stays.
  - 2026-11-04: voice remixing. `POST /v1beta/voices` with `type: prompted` and
    `prompted {base_voice, input}` stores a new voice changed from an existing one. Built as
    `remixVoiceWithIdentifier:instructions:displayName:attributes:error:` (2026-11-18); see "Gemini's
    voice library".
  - 2026-11-05: `gemini-omni-1.2-flash` is GA. Function results accept audio, video, and document
    parts on both native APIs. Not built.
  - 2026-11-06: `gemini-embedding-2-preview` routes to `gemini-embedding-2`.
  - 2026-11-11: the Decisions API ("Gemini's Decisions API" below).
  - 2026-11-17: voice editing. `gemini-3.5-transcribe` takes `transcription_config.mode {type: smart,
    source_text}` and returns the whole edited text; the Interactions backend maps a `source_text`
    parameter to it (2026-11-18). `gemini-3.5-transcribe-live` takes `inputAudioTranscription {mode:
    SMART, sourceText}` at setup, reachable through `extraConfiguration` and not built into the session.
  - 2026-11-18: `gemini-4-neon` GA ("Gemini 4 Carbon, Hydrogen, and Neon" above).
  - 2026-11-19: `genie-4` GA, a world model on Interactions (changelog, `docs/genie.md`, and
    `docs/models/genie-4.md` read 2026-11-20). A `POST /v1beta/interactions` with `{model: genie-4}`
    creates the session; `interactions.connect` drives it over WebSocket (the SDKs) or WebRTC
    (browsers, token from `POST …/interactions/{id}/auth_tokens`). The client sends `world_setup`
    once (`world_prompt {text}`, an optional 16:9 `reference_image {mime_type, data}`), then
    `user_action` (`key_down`, `key_up`, or `key_click` on `key_w`/`a`/`s`/`d` and the arrow keys)
    and `input` events with new text. The server streams `step.delta` events (`video`: one base64
    JPEG at 1280×720, 24 fps; `audio`: base64 16-bit stereo PCM at 48 kHz) and ends with
    `interaction.completed`. A session runs up to 120 s and cannot be resumed; `complete()` stops
    billing and a detach does not. Paid tier only: $1.50 per million input tokens and $17.50 per
    million video output tokens (240 tokens a frame, about $0.10 a second). Not built: the raw
    WebSocket URL and subprotocol are not published.
  - 2026-11-19: tool retrieval (Preview) on Interactions for Gemini 3.6 onward: a tool marked
    `defer_loading: true` stays out of the context until a `{type: tool_search}` tool finds it. Not
    built.
  - 2026-12-18: `gemini-3.1-flash-tts-preview`, `gemini-2.5-flash-preview-tts`, and
    `gemini-2.5-pro-preview-tts` shut down.
- **Microsoft MAI (no preset; announcements and model pages read 2026-11-20):** nothing is reachable
  with a published wire contract yet.
  - `MAI Code 2` and `MAI Code 2 Flash`: GitHub Copilot, and Code 2 Flash in a limited-access
    Microsoft Foundry preview. OpenRouter, Vercel, Hermes, OpenCode, and Kilo are announced as
    "soon". Neither gateway listed them on 2026-11-20.
  - `MAI Image 2.7` and `2.7 Flash`: public preview on Foundry and through fal, Genspark, OpenRouter,
    and Vercel, about $35 and $10 per 1,000 images. OpenRouter did not list them on 2026-11-20.
  - `MAI Realtime 1`: speech to speech in a limited-access Foundry preview, described as
    "compatible with the OpenAI Realtime API", $0.01 per audio minute plus $1 / $5 per million
    reasoning tokens.
  - No page names a model id, an endpoint, or an auth header. When one does, `NFKRealtimeSession`'s
    OpenAI style is the first candidate for Realtime 1.
- **DeepSeek:** `deepseek-flash` (V4.1-Flash) and `deepseek-v4-pro`; effort `none|low|high|max`
  (`medium` is not listed), and thinking mode ignores `temperature`. Only `json_object` is documented,
  so a `json_schema` response format may be refused (unverified).
- **DeepSeek V4.1-Flash-1214 (the 2026-12-14 news page, changelog, pricing, chat-completion reference,
  and thinking guide, read 2026-12-18):** `deepseek-flash` now serves DeepSeek-V4.1-Flash-1214;
  `deepseek-v4-pro` serves V4-Pro-0813. The ids, the request shape, and the prices are unchanged.
  - The model issues parallel tool calls and runs longer computer-use tasks. No request field names
    parallel calls; `parallel_tool_calls` is not documented.
  - `reasoning_effort` takes `none`, `low`, `high` (the default), and `max`; `minimal` maps to `low`
    and `medium` and `xhigh` to `high`. A `thinking {type: enabled | disabled}` field wins over the
    effort. `tool_choice` `required` or a named function answers 400 in thinking mode. With `tools`,
    every earlier `reasoning_content` goes back, or the request answers 400.
  - `max_tokens` runs to 393,216; the default is 8K without thinking, 64K with it, and 128K at `max`.
    The context is 1M. `frequency_penalty` and `presence_penalty` are deprecated with no effect.
  - `deepseek-v4-flash` and `deepseek-v4-flash-vision-exp` are retired; requests to them are served
    by V4.1-Flash-1214 at the Flash price. `deepseek-flash` reads images; `deepseek-v4-pro` does not.
  - Per million tokens, `deepseek-flash`: $0.15 input on a cache miss, $0.003 on a hit, $0.60 output
    off-peak, doubled at peak (01:00–04:00 and 06:00–10:00 UTC on weekdays).
  - The weights are a new release, `deepseek-ai/DeepSeek-V4.1-Flash-1214` (see
    `Docs/porting-candidates.md`, Tier B notes).
- **Groq:** `max_tokens` is deprecated for `max_completion_tokens`, not refused; `openai/gpt-oss-*`
  take `low|medium|high`, `qwen/qwen3.8-27b` `none|default|low|medium|high`.
- **Together / OpenRouter:** both accept the request shape. OpenRouter lists `anthropic/claude-opus-5.5`,
  `openai/gpt-5.6-sol`, and `openai/gpt-6-*`, accepts `max_tokens` for OpenAI models, and drops
  parameters a model does not take rather than refusing them. The prefix match leaves those
  namespaced names alone on purpose.
Unknown-field rejection (`top_k`, `repetition_penalty`, `repeat_penalty`) is undocumented for Gemini,
xAI, Mistral, DeepSeek, and Together; those go out only when a caller sets them.

**OpenAI's prompt cache (2026-10-23).** The fields come from OpenAI's prompt-caching guide
(`developers.openai.com/api/docs/guides/prompt-caching`) and the openai-python SDK's generated types
(v3.37.0, `completion_create_params.py`, `response_create_params.py`, and the text-part params):
- `prompt_cache_key` (string) routes related requests to one cache on the models before GPT-5.6 and
  separates cache accounting on GPT-5.6 and later. Both routes take it.
- `prompt_cache_retention` (`in_memory` or `24h`) is for the models before GPT-5.6. GPT-5.5 and
  GPT-5.5 Pro take `24h` only. Without the field, an organization without Zero Data Retention gets
  `24h`, one with it `in_memory`. The SDK marks it deprecated in favor of `prompt_cache_options.ttl`.
- `prompt_cache_options` is for GPT-5.6 and later: `mode` (`implicit`, the default, places one
  breakpoint at the end of the latest eligible message; `explicit` writes only the caller's
  breakpoints, and none means no caching), `ttl` (`30m`, the default, or `12h`, which the guide calls
  Responses-only), and `prewarm` (Responses only: prepares the cache without generating). The chat
  SDK type has `mode` and `ttl` alone.
- `prompt_cache_breakpoint {mode: explicit, ttl?}` sits on a content part: `input_text` on the
  Responses route, `text` on chat. Top-level `instructions` takes none. A request writes at most
  four breakpoints, one of them the implicit one when the mode is implicit.
- The usage reports `input_tokens_details.cached_tokens` (reads) and `cache_write_tokens` with
  `cache_write_tokens_details.ttl_30m_tokens` / `ttl_12h_tokens`.

The contract carries them as `NFKParameterConversationKey` → `prompt_cache_key`,
`NFKParameterPromptCacheRetention` → `prompt_cache_retention`, and `NFKParameterPromptCacheMode`,
`NFKParameterPromptCacheTTL`, `NFKParameterPromptCachePrewarm` → `prompt_cache_options`. The private
`NFKRemotePromptCacheFields` (`NFKRemoteTransport.m`) writes them for `NFKRemoteBackend` and
`NFKRemoteResponsesBackend`, each only when set; the chat backend leaves out `prewarm`. A breakpoint
has no key: a caller writes it on its own content part, which both backends pass through. The served
chat and Responses routes read the fields back through `NFKRemotePromptCacheParameters` and
type-check `prompt_cache_options`. `NFKGeminiGenerateContentBackend` consumes the keys and sends
nothing. The usage's cache-write counts are not read into `NFKOutputUsage`.

**Media and retrieval backends audit (2026-09-22).** Every `backendForProvider:` factory below returns
nil for a preset that does not serve the path.
- **Video (`NFKRemoteVideoBackend`):** OpenAI removes the Videos API and `sora-2` / `sora-2-pro` on
  **2026-09-24**, with no replacement named (announced 2026-03-24). The backend now speaks every
  hosted video API through `apiStyle` (2026-09-22); the per-style contract is below.
- **Images (`NFKRemoteImageBackend`):** OpenAI `gpt-image-2` (plus `gpt-image-2.5-sunburst` /
  `-flare`) takes any `WxH` with sides a multiple of 16 and returns `b64_json` only; `seed` and `steps`
  are undocumented there. `gpt-image-1.5` / `-1-mini` shut down 2026-12-01; DALL·E shut down
  2026-05-12. xAI takes `aspect_ratio` / `resolution` instead of `size` and edits by JSON only (the
  multipart edit is refused). Together takes `width` / `height`, `steps`, and `seed` instead of `size`.
  Gemini ignores unknown fields and documents no edits. OpenRouter's path is `/api/v1/images`, so
  `images/generations` does not reach it. Groq, Mistral, and DeepSeek serve no images.
  - 2026-11-06 check (OpenAI's image generation guide and the `gpt-image-2.6-flare` model page,
    Images 2.6 announced 2026-11-04):
    - `gpt-image-2.6-sunburst` (quality, edit consistency) and `gpt-image-2.6-flare` (speed) serve
      `/v1/images/generations` and `/v1/images/edits`. The Flare page lists no Batch and no Responses
      support.
    - Sizes are `WIDTHxHEIGHT` with edges a multiple of 16, an aspect ratio from 1:3 to 3:1, no edge
      over 3840, and 655,360 to 8,294,400 pixels; above `2560x1440` is experimental. `complexity`
      takes `low | medium | high` (default `high`).
    - `output_format: "gif"` returns an animated GIF on both paths. `frame_count` is 2 to 16 (default
      9) and `frame_duration_ms` is 20 to 2000 rounded to 10 (default 200); `size` names one frame.
      Still images sent to the edits path guide the animation. GIF takes no streaming, partial
      images, or `output_compression`.
    - `output_format: "svg"` returns static SVG XML in `b64_json`, generations only, with `n` 1. An
      SVG is not an edit input.
    - In the backend, `output_format`, `frame_count`, and `frame_duration_ms` reach the request by
      name. The reply is read by its bytes (2026-11-18):
      - A GIF of two or more frames → its first frame under `NFKOutputImage`, and the whole file
        written to `outputDirectoryURL` and returned as an `NFKVideoAsset` under `NFKOutputVideo`
        (`NFKOutputVideos` for several). The asset's duration is the sum of the file's frame delays.
        ImageIO reads the frames; AVFoundation does not open a GIF.
      - An SVG → its XML source under `NFKOutputText`, with `NFKOutputImage` absent. ImageIO has no
        SVG decoder. The SVG test runs before ImageIO, so the result is the same on every OS
        release. Several SVG entries keep the first; OpenAI documents `n` 1.
      - The guide (read 2026-11-18) says both formats arrive in `b64_json` and take no streaming.
        It does not say whether either can arrive as a `url` or whether the response echoes
        `output_format`. The backend reads the bytes either way.
- **Transcription:** `whisper-1` and the `gpt-4o-*-transcribe` models shut down 2027-02-26 for
  `gpt-transcribe` (same path, no documented `verbose_json` / `segments[]`) or `gpt-live-transcribe`
  (Realtime only). `whisper-1` is also OpenAI's only `/audio/translations` model. Groq `whisper-large-v3`
  (+ turbo, no translations) returns the verbose shape with `avg_logprob`; Together's segments lack
  `avg_logprob` (confidence reads 1); Mistral's Voxtral 3 models (`voxtral-mini-transcribe-3-0`,
  `voxtral-small-transcribe-3-0`) take no `response_format` field and return `segments[]` with
  `speaker_id` and `score` (see "Mistral Voxtral 3" below). xAI transcribes on `/v1/stt` and Gemini's layer has no audio path.
- **Speech:** OpenAI `gpt-4o-mini-tts` (13 voices, `instructions`), `tts-1` / `tts-1-hd` (9 voices);
  `wav` works everywhere it is served. Groq Orpheus (`canopylabs/orpheus-v1-english`) is wav-only and
  caps input at 200 characters. xAI speaks on `/v1/tts`.
- **Documented voices** (`NFKRemoteDocumentedVoices.m`, read 2026-12-22): OpenAI, Groq, and Model Studio
  serve no voice list, so `documentedVoices` holds the sets their documentation publishes and
  `availableVoicesWithError:` returns them without a request.
  - The set is chosen by the endpoint's host and the model name's prefix. A proxy in front of one of
    these services answers `kNFKError_InferenceUnsupported`, as does a model the table does not name.
  - OpenAI (`developers.openai.com/api/docs/guides/text-to-speech`): `gpt-4o-mini-tts` 13, `tts-1` and
    `tts-1-hd` the 9 without `ballad`, `verse`, `marin`, and `cedar`. Custom voices are absent.
  - Groq (`console.groq.com/docs/text-to-speech/orpheus`): six English, six Saudi Arabic.
  - Model Studio (`alibabacloud.com/help/en/model-studio/qwen-audio-tts-voice-list`): 3.1 Plus 4, 3.1
    Flash 153, 3.0 Plus 2, 3.0 Flash 12. The page serves 69 of the 3.1 Flash voices in the Beijing region
    alone, so an endpoint elsewhere answers the other 84. It names Singapore and no further region.
  - Absent: the 500 and more basic voices of each 3.0 model, which the page links as a spreadsheet.
  - A new speech model or a changed page needs the table read again; no test can see the change.
- **Embeddings:** served by openai (`text-embedding-3-*`), mistral (`mistral-embed-23-12`,
  `codestral-embed-25-05`), gemini (`gemini-embedding-2`, `-001`; `embedding-2-preview` shut down
  2026-08-10), and openrouter; not xai, groq, deepseek, or serverless Together.
- **Moderation:** openai (`omni-moderation-latest`) and mistral (Moderation 2, written both
  `mistral-moderation-2603` and `-26-03`; `-2411` retired 2026-06-30). Mistral returns `categories` and
  `category_scores` without `flagged` and takes strings only, so `verdictWithFlag:` derives the flag
  from the categories.
- **Rerank:** together (dedicated endpoints only: `mixedbread-ai/mxbai-rerank-large-v2`,
  `Salesforce/Llama-Rank-V1`) and openrouter (`cohere/rerank-v3.5` and others). OpenRouter's schema has
  no `return_documents`; whether it ignores the field is unconfirmed.
- **TypeSafe:** `jev-latest` and `jev-preview` still resolve to `jev-1.13.0`.

**Audio and image styles (2026-09-22).** The transcription, speech, and image backends choose a wire
shape the way the video backend does, and their factories return nil for a preset without the path.
- **Transcription** (`NFKRemoteTranscriptionAPIStyle`): OpenAI style for openai / groq / together /
  openrouter / vllm (`verbose_json` plus `timestamp_granularities[]`, `diarized_json` +
  `chunking_strategy: auto` when the model name contains `diarize` or the caller asks for
  `diarized_json`, a plain `diarize` field otherwise; on OpenAI's host `languages[]` in place of
  `language`, except for `whisper-*`, `gpt-4o-*`, and `gpt-realtime-whisper`, which the guide says keep the
  one hint, though whether `gpt-transcribe` refuses `language` is unconfirmed;
  `keywords[]` for the vocabulary); Mistral (no `response_format` field at all, repeated
  `timestamp_granularities`, `diarize`, `context_bias`, segments with `speaker_id` and `score`); xAI
  `/v1/stt` (`diarize`, `keyterm`, a reply of `words[]` only, grouped into turns at a speaker change or a
  sentence end). The file part always goes last, because xAI ignores fields after it. A hosted clip
  travels as `url` (Groq, xAI), `file` (Together), or `file_url` (Mistral); elsewhere it is fetched and
  uploaded. Streaming (`streams`): OpenAI `transcript.text.delta` / `.done`, Mistral
  `transcription.text.delta` / `.segment` / `.done`; `whisper-1` refuses `stream`, so it is opt-in.
- **Speech** (`NFKRemoteSpeechAPIStyle`): OpenAI style for openai / groq / together / openrouter
  (`stream_format: sse` + `stream` when streamed; OpenRouter's voice clone as `input_references`);
  Mistral (`voice_id` or `ref_audio`, reply `{audio_data}` base64, stream `speech.audio.delta
  {audio_data}`); xAI `/v1/tts` (`text`, `voice_id` optional, `language` defaulting to `auto`,
  `output_format {codec, sample_rate}`); Model Studio (see "Alibaba Model Studio" below). Stream
  deltas are read from `audio`, `b64`, `audio_data`, or Model Studio's `output.audio.data`.
  Groq's 200-character cap is `maximumInputLength`; pieces are cut with
  `NSStringEnumerationBySentences`, which needs a capitalized next sentence to see a break. Voice
  listing: xAI `/v1/tts/voices`, Mistral `/v1/audio/voices`, Together `/v1/voices?model=`.
- **Mistral Voxtral 3 (2026-10-23).** The API ids are `voxtral-mini-transcribe-3-0`,
  `voxtral-small-transcribe-3-0` (transcription only at launch), `voxtral-mini-transcribe-realtime-3-0`,
  `voxtral-mini-tts-3-0`, and `voxtral-mini-tts-realtime-3-0`, all Premier and none open-weight;
  Mistral's quickstart also spells `voxtral-mini-transcribe-3`. The preset carries no model listing,
  so its catalog is Mistral's `GET /v1/models`. The mistralai SDK (v3.4.0) transcription request still
  names `diarize`, `context_bias`, and `timestamp_granularities` (`segment`, `word`), which the Mistral
  style sends, and its segments `speaker_id` and `score`, which it reads. It adds `speaker_references`
  (a map of speaker name to reference audio, with `diarize` true), which the backend does not send.
  The speech request adds `expressiveness` (at least 1.0), `phoneme_hints`, and
  `conversation_history`, each of which folds in under its own name. Mistral's model page serves
  `voxtral-mini-tts-realtime-3-0` on `/v1/audio/speech`, where the speech backend's stream reads
  `speech.audio.delta {audio_data}` and ends at `speech.audio.done`; for the realtime websocket, see
  "Realtime sessions" below.
- **Images** (`NFKRemoteImageAPIStyle`): OpenAI (openai; gemini with no edits URL), xAI (JSON edits,
  `image` for one source and `images[]` for several, `{url: data URI}`, ratio from the size,
  `response_format: b64_json`), Together (edits on the generations path, `width` / `height`,
  `image_url` + `reference_images` as data URIs, `response_format: base64`), OpenRouter (`/images`,
  `input_references`), Meta (JSON edits as `images[]` of `{image_url}`, `size` as a ratio, no
  seed, steps, or aspect ratio). A mask is OpenAI-only. Streaming reads `*.partial_image` into the partial
  result and `*.completed` into the final one.

**Chat dialects and reply extras (2026-09-22).** `NFKRemoteBackend.chatDialect` is set by
`NFKRemoteProvider backendForProvider:` (mistral, openrouter, vllm, llamacpp, deepseek; every other preset is
standard). `NFKRemoteAttachments attachmentsForRequest:keepsVideo:error:` keeps a clip whole under
`videoData` for the OpenRouter / vLLM / llama.cpp dialects unless `NFKParameterVideoFrameCount` is set.
Whole-clip parts: `video_url {url: data:video/<ext>;base64}` (OpenRouter, vLLM), `input_video {data,
format}` (llama.cpp; the shape is inferred from its `input_audio` and not yet verified live). Mistral:
`document_url` + `document_name`, and `input_audio` as a bare base64 string. Documents carry a
`mediaType`: `text/plain` for an `NSString` or a `.txt` / `.md` / `.markdown` / `.csv` / `.json` /
`.html` / `.xml` file, which rides as a text part on chat and as a `text` source on Anthropic. Reply
extras read by `extraOutputsInMessage:` from the blocking reply only: `message.images[]`
(OpenRouter, data URLs), `message.annotations[].url_citation`, and Groq's `message.executed_tools`.
Anthropic reads `citations[]` on text blocks (and `citations_delta` when streamed) and pairs
`server_tool_use` blocks with `*_tool_result` blocks by `tool_use_id`. Gemini embeddings use the native
`models/{m}:embedContent` with `inline_data` parts and `x-goog-api-key`, `:batchEmbedContents` for
`embeddingsForTexts:error:`, `dimensions` → `outputDimensionality`, `task_type` → `taskType`.

**Responses, Interactions, and the single-purpose backends (2026-09-22).**
- Every client declares `supportedInputKeys` and `supportedParameterKeys` as the keys its request builder
  reads (2026-10-25). `NFKModelDescriptor`'s `derivedFromBackend:` builds a model's inputs and options from
  them, so a client that declares none offers an app no option fields. A key a client samples or translates
  (`NFKParameterVideoFrameCount`) is in its mapped set, or it also leaks to the service under its own name.
- The single-purpose backends declare both sets by `apiStyle` (2026-12-22). `NFKRemoteDeclaredKeysTests`
  sets one key at a time and compares the request with the one sent without it, so a style that starts or
  stops reading a key fails until its set follows. The same class fails when a backend with a
  `backendForProvider:` factory declares no inputs. Two keys carry the endpoint's own name and pass through:
  `NFKParameterEmbeddingDimensions` (`dimensions`) and, on OpenAI-style transcription,
  `NFKParameterTemperature`. The OpenAI-style embedding takes a video only as sampled frames, beside
  `NFKParameterVideoFrameCount`, and offers neither key.
- `NFKRemoteResponsesBackend` (`/responses`; openai, xai, groq, deepseek, openrouter, lmstudio, ollama,
  vllm, llamacpp): a leading system turn → `instructions`; turns → `{role, content: [input_text |
  output_text]}` with `input_image` (data URL) and `input_file {filename, file_data}` on the last user
  turn (a text document as `input_text`); audio is refused. Tools flatten to `{type: function, name,
  description, parameters}`; a wire-shaped tool passes through. `text.format {type: json_schema, name,
  schema}`, `reasoning {effort, summary: auto}`, `max_output_tokens`, `previous_response_id`. OpenAI's
  reasoning families lose `temperature` / `top_p` unless the effort is `none`, as on chat. Output items:
  `message` (text, `url_citation` annotations, `refusal` → kNFKError_InferenceRefused), `reasoning`
  (`summary[].text`), `function_call` (`call_id`, JSON-string `arguments`), `image_generation_call`
  (`result` base64), any other `*_call` → server tool results, with a `*_call_output` item as the
  output of the call it names by `call_id`. A message with a `type` and no `role` is an input item and
  goes as written. Background: `background: true`, then
  `GET /responses/{id}` until `completed` / `failed` / `cancelled` / `incomplete`; cancelling the job
  posts `/responses/{id}/cancel`. Stream: `response.output_text.delta`, `response.reasoning*.delta`,
  `response.completed` / `.incomplete` carry the whole response, `response.failed` / `error`.
- `NFKGeminiGenerateContentBackend` (`POST {models}/{model}:generateContent`, `x-goog-api-key`,
  2026-10-13; read from the API reference at `ai.google.dev/api/generate-content`). Google serves it
  at `/v1beta/models` beside the OpenAI layer the `gemini` preset points at, and OpenCode Zen at
  `/inference/v1/models`.
  - Request: `contents[] {role: user | model, parts[]}`, `systemInstruction {parts}`, media as
    `inlineData {mimeType, data}` on the last user turn, an `NFKRemoteFile` as `fileData {mimeType,
    fileUri}`, a tool answer as `functionResponse {id?, name, response: {output | error}, parts?}`
    with consecutive answers in one user turn. Tools are `[{functionDeclarations: [{name,
    description, parametersJsonSchema}]}]`; an entry without a name (`{googleSearch: {}}`) passes as
    its own tool.
  - `generationConfig`: `maxOutputTokens`, `temperature`, `topP`, `topK`, `seed`, `stopSequences`,
    `thinkingConfig {thinkingLevel: LOW | MEDIUM | HIGH | thinkingBudget, includeThoughts: true}`, and
    `responseFormat {text: {mimeType: APPLICATION_JSON, schema}}`. The reference marks
    `responseSchema` and `_responseJsonSchema` deprecated in favor of `responseFormat`.
    `safetySettings`, `toolConfig`, `cachedContent`, `labels`, `serviceTier`, and `store` go to the
    top level; the contract keys without a field (repetition penalty, conversation key, MCP servers)
    are dropped and left out of `supportedParameterKeys`.
  - Reply: `candidates[0].content.parts[]`. A `thought: true` part is a summary, a `functionCall`
    `{id?, name, args}` a call (one without an id gets `gemini-call-N`, and its answer goes back
    without an id), an image `inlineData` an image output. `usageMetadata` `promptTokenCount`,
    `cachedContentTokenCount`, `candidatesTokenCount + thoughtsTokenCount` (output), and
    `thoughtsTokenCount` (reasoning). `groundingSupports` pair a segment with `groundingChunks[].web`;
    `citationMetadata.citationSources` spans are byte offsets into the reply.
  - Thought signatures: the thinking guide says generateContent has no thought blocks, so a
    `thoughtSignature` can sit on any part (a `functionCall`, or the last part). The backend records
    the parts verbatim under the `gemini-generatecontent` turn format and replays them to the same
    endpoint. The stream merges text into the previous part of the same kind until that part is
    signed, so a signature that arrives on an empty trailing text part lands on the text it closes.
  - Refusals: `promptFeedback.blockReason`, and a finish reason of SAFETY, RECITATION, BLOCKLIST,
    PROHIBITED_CONTENT, SPII, or an image-safety reason with no text, call, or image.
  - Long decode (the Gemini 4 models; `gemini-4-argon` 2026-10-13, `ai.google.dev/gemini-api/docs/generate-content/
    long-decode`): a hop ends with `finishReason: CONTINUATION` and a top-level `continuationToken`;
    the next hop resends the same `contents` and `generationConfig` with `continuationToken` at the top
    level. On Argon and Carbon a non-streaming REST hop caps at 32K tokens and a streaming hop at
    64K; on Hydrogen and Neon every hop caps at 64K. `MAX_TOKENS` also carries a
    token, which the backend does not follow: the caller's `maxOutputTokens` stands. Both paths join
    the hops through the stream state's part merge. A `CONTINUATION` without a token, a token seen
    on an earlier hop, or a 65th hop fails with `kNFKError_InferenceBackendFailure`, so a cut reply
    never reads as a whole one and a service that never stops cannot hold the call. A streamed hop
    checks the job for a cancel that arrived during the handover and cancels its own stream.
  - Not verified live: no Gemini or OpenCode key is set on this machine.
    `testALiveGenerateContentCallAnswers` is gated on `INFERKIT_GEMINI_API_KEY`.
- `NFKGeminiInteractionsBackend` (`POST /v1beta/interactions`, `x-goog-api-key`, which Google's curl
  uses although the reference page shows a Bearer header): a prompt alone goes as the string `input`;
  otherwise steps `{type: user_input | model_output, content: [blocks]}` with `system_instruction`, and
  media blocks `{type: image | audio | video | document, mime_type, data}`. `outputModality` picks
  `response_format`: image (`aspect_ratio`, `image_size`, `mime_type`), audio (`speech_config` is a
  one-entry array `[{voice}]` for one voice and the object `{speakers: [{speaker, voice}]}` for two),
  video (`aspect_ratio`, `resolution`), or JSON text
  (`mime_type: application/json`, `schema`). Transcription: `transcription_config {language_codes,
  custom_vocabulary, mode: {type: verbatim, diarization_mode: speaker, timestamp_granularities:
  [word]}}`, read back from `word_info` annotations (`start_offset` / `end_offset` as `"1.2s"` strings
  or numbers). `mode` is the string `smart` or `verbatim`, or an object; verbatim is the default. A
  `source_text` parameter beside audio becomes `mode {type: smart, source_text}` (voice editing, up
  to 64 KiB), and the edited text is the reply's text. Requests are independent, so a second edit
  sends the first reply as `source_text`. Diarization or word times beside it stay in the same mode
  object and the service answers the conflict. Smart mode without a source text goes as a
  `transcription_config` parameter, which passes by name and replaces the mapped configuration.
  `thinking_level` + `thinking_summaries: auto`, `NFKParameterTopP` as `top_p`; everything else goes
  into `generation_config`. Reply steps: `thought` → reasoning, `function_call` (`id`, `name`, object
  `arguments`), `model_output` blocks → text / image / audio (PCM wrapped in a 24 kHz mono WAV unless
  the MIME type names mp3 or wav) / video (`uri` fetched with the key on Google's host); other step types
  → server tool results. An `image/svg+xml` block is markup, so its source joins the text. Usage fields are `total_input_tokens`, `total_cached_tokens`,
  `total_output_tokens`, `total_thought_tokens`. Background polls `GET /interactions/{id}` until a
  terminal status (`requires_action` included). The stream is `?alt=sse` with `event_type` events;
  `step.delta {delta: {type: text, text}}` grows the text and the finished interaction is read back by
  the id from `interaction.created`.
  - 2026-11-06 check (the Omni guide, `aistudio.google.com/docs/omni`; Omni 1.2 Flash generally
    available 2026-11-05):
    - `gemini-omni-1.2-flash` replaces `gemini-omni-1.1-flash`. From 2026-12-03 a 1.1 request routes
      to 1.2 and bills at 1.2's rate. 720p costs $0.07 per second.
    - `response_format` carries `duration` as a string of whole seconds, `"3s"` to `"15s"` (default
      `"10s"`; over 15 is an invalid argument), and it overrides a length in the prompt.
      `resolution` is `360p | 720p | 1080p | 4k` (default 720p); `aspect_ratio` is `16:9 | 9:16`.
    - Inputs: up to 6 reference images (3 per character, 2 characters) as `image` blocks. Reference
      videos of up to 3 s each: 3 for a 3–10 s clip, 1 for an 11–15 s clip, new generation only. An
      edited video is a `video` block of 15 s or less; `previous_interaction_id` edits a generated one.
    - Extension and first/last-frame interpolation take 3–10 s per turn, read the input's final 10 s,
      and reach 30 s in total.
    - The backend's video `response_format` writes `duration` from `NFKParameterDurationSeconds` as
      whole seconds (`@15` → `"15s"`) beside `aspect_ratio` and `resolution`, and keeps the key out
      of `generation_config`. It does not clamp the value; the service refuses one out of range.
      Without the parameter the field is absent and the clip is the 10 s default.
  - 2026-10-13 audit (the API reference and the agent, long-decode, and video guides; the guides send
    `Api-Revision: 2026-05-20`, which the backend does not):
    - Top-level fields by parameter name: `service_tier` (`flex | standard | priority | deferred`),
      `safety_settings [{type, threshold, method}]` (the harm category goes in `type`),
      `webhook_config {uris, user_metadata}` (background only), `labels`, `store`, `environment`,
      `agent_config`.
    - Agents: `agent` replaces `model`, `agent_config` replaces `generation_config` (a union on `type`:
      `antigravity | deep-research | code-mender | dynamic`). Agents need `background: true` and
      `store: true`. Deep Research config: `thinking_summaries`, `visualization`,
      `collaborative_planning` (a plan comes back as a completed interaction; the next turn approves
      it with `false`). Antigravity config: `model` (`gemini-3.8-flash` default, `gemini-4-argon`,
      `gemini-3.6-flash`, `gemini-3.5-flash-lite`), `max_total_tokens` (reaching it ends `incomplete`;
      `input: "continue"` with `previous_interaction_id` and `environment` resumes). Antigravity
      rejects `temperature`, `top_p`, `top_k`, `stop_sequences`, `max_output_tokens` with a 400.
    - The reference's agent enum still says `antigravity-preview-05-2026` (shut down 2026-10-05); the
      guides and the deprecations page say `-09-2026`. `deep-research-pro-preview-12-2025` shuts down
      2026-10-23.
    - An agent's built-in tools (`write_to_file`, `replace_file_content`, `view_file`, `list_dir`,
      `find_by_name`, `grep_search`, PascalCase arguments) come back as `function_call` steps with a
      matching `function_result` (`call_id`). The backend reports an answered call as a server tool
      and only an unanswered call as `NFKOutputToolCalls`; a caller's answer goes back as a
      `function_result` step with `previous_interaction_id` and `environment`.
    - `thought` steps carry `{signature, summary: [blocks]}` in the reference and `content` in the Omni
      guide; both are read.
    - Long decode (the Gemini 4 models): `max_output_tokens` above 65536 needs `background: true` (400
      otherwise) and `store: true`; each 64K hop adds a `model_output` step; `queued` means waiting for
      off-peak capacity. The backend switches to background above 65536 on its own.
    - Background polling: the blocking call and the job share one loop. `backgroundTimeout` (3600 s
      by default, 0 for none) cancels the run on the service and fails. A failed poll, which the
      transport has already retried for 429 and 5xx, is polled again; the third in a row fails with
      an error naming the interaction, which `store: true` keeps on the service.
    - MCP: `NFKParameterMCPServers` → `{type: mcp_server, name, url,
      headers: {Authorization: Bearer …}, allowed_tools: [{tools}]}` (streamable HTTP only; SSE is not
      supported). The name must match
      `^[a-z0-9_-]+$` (an uppercase letter is a bare 400), so the backend lowercases it and turns other
      characters into `-`. The reference types `allowed_tools` as `[{mode, tools}]`; the Antigravity
      guide calls it a list of names. Calls come back as `mcp_server_tool_call` /
      `mcp_server_tool_result` steps with `server_name`. This is how the hosted Antigravity agent
      reaches an `NFKInferenceServer`'s MCP endpoint behind a public tunnel.
    - Agentic video: `processing: "agentic"` on a video block; the model's `processing_call` /
      `processing_result` steps need no answer and come back as server tools.
    - `ResponseModality` `document` appears only in the usage breakdowns (`*_tokens_by_modality`). No
      model produces document or 3D output; `response_format` types are text, image, audio, video.
    - Cancel is `POST /interactions/{id}/cancel` in the reference (the Antigravity guide writes
      `:cancel`); delete is `DELETE /interactions/{id}`.
- `NFKGeminiEnvironmentStore` (`/v1beta/environments`, 2026-10-13, `ai.google.dev/gemini-api/docs/
  agent-environment`): the Antigravity sandbox. `GET /environments` → `{environments: [{id, status,
  sources, network}], next_page_token}` (the page parameter is taken to be `page_token`, as on the
  voices and credentials collections; the environments page shows only `pageSize`). `GET
  /environments/{id}/files[/{path}][?recursive=true]` → `{files: [{name, path, type: FILE | DIRECTORY,
  size_bytes (a string), mime_type, created, modified}]}`; `?alt=media` returns a file's bytes or a
  directory as an uncompressed POSIX tar. Writes are `PUT /upload/v1beta/environments/{id}/files/{path}`
  with `overwrite=true` and `extract=true` (a tar into a directory); a write without the `/upload`
  prefix is a 400 and an existing file without `overwrite` a 409. `DELETE /environments/{id}`. An
  environment idles after 15 minutes and is deleted after 7 days without use. Files never come back
  inside the interaction. The store puts `upload/` before the endpoint's version segment, so a proxy
  base `…/g/v1beta/environments` uploads to `…/g/upload/v1beta/environments`. An id or path component
  that is empty, `.`, `..`, or carries a slash is refused before sending, since the URL would resolve
  it to another resource under the same key; every other character is percent-encoded per component.
- `NFKRemoteCompletionBackend`: OpenAI style `{prompt, suffix}` → `choices[].text`; DeepSeek's path is
  `…/beta/completions` off the version root; Mistral `/fim/completions` answers in the chat shape and
  names the seed `random_seed`; llama.cpp posts `/infill {input_prefix, input_suffix}` or `/completion
  {prompt}` at the server root with `n_predict`, answered with `content`.
- `NFKRemoteOCRBackend` (Mistral `/ocr`): `document {type: document_url, document_url}` (a data URI for
  local bytes) or `{type: image_url, image_url}`; `document_annotation_format {type: json_schema,
  json_schema: {name, schema}}` from `NFKParameterJSONSchema`, whose reply `document_annotation` is a JSON
  string; `pages[].markdown` joined by blank lines; `pages[].images[].image_base64` (a data URI) decoded.
- `NFKRemoteClassifierBackend`: Mistral `results[0]` is `{target: {scores: {label: score}}}` (labels
  prefixed `target/` when there are several targets), chat input `{messages}` on `/chat/classifications`;
  vLLM `/classify` at the server root answers `data[0] {label, probs[]}`, only the top class named.
- `NFKRemoteTokenCounter`: Anthropic `count_tokens` (Messages body, system lifted) → `input_tokens`;
  Gemini `models/{m}:countTokens` → `totalTokens`; xAI `tokenize-text` → `token_ids[{token_id}]`;
  llama.cpp `/tokenize {content}` → `tokens`; Meta `responses/input_tokens` (the Responses run body)
  → `input_tokens`.

**Realtime sessions (`NFKRealtimeSession`, 2026-09-22).** One class, fifteen protocols (Meta's speech to text joined 2026-11-18; see "Meta's Model API"; GPT-Live and Gemini Live Interactions 2026-12-19, below); the socket is
`NFKRealtimeSocket` (`NFKRealtimeWebSocket` on `NSURLSessionWebSocketTask`, one receive per message),
and `socketForRequest:` is the test seam. `sessionForProvider:apiStyle:apiKey:modelName:` builds the ws(s) URL from the
provider's base (`http` → `ws`, else `wss`); Gemini's two sockets are fixed `…/ws/google.ai.
generativelanguage.v1beta.GenerativeService.BidiGenerateContent` and `….v1alpha.…BidiGenerateMusic`
with the key as `?key=`; Meta's key travels in its first frame; every other style sends `Authorization: Bearer`. Handshake queries: `model`
(OpenAI conversation and translation, xAI conversation, Mistral), xAI STT `sample_rate`, `encoding=pcm`,
`interim_results=true`, `language`; xAI TTS `voice`, `language` (default `auto`), `codec=pcm`,
`sample_rate`; Together STT `model`, `input_audio_format=pcm_s16le_<rate>`; Together TTS `model`,
`voice`. Configuration on connect: OpenAI / xAI `session.update {session: {type: realtime (OpenAI only),
instructions, audio: {input: {format: {type: audio/pcm, rate}}, output: {format, voice}}, tools}}`;
OpenAI transcription `session.update {session: {type: transcription, audio: {input: {format,
transcription: {model, language}}}}}` (the transcription-session URL shape is inferred, not seen in a
raw example); OpenAI translation `session.update {session: {audio: {output: {language}}}}`; Mistral
`session.update {session: {audio_format: {encoding: pcm_s16le, sample_rate}}}` (from the mistralai SDK
source, which is the only raw spelling Mistral publishes); vLLM `session.update {model}`; Gemini
`{setup: {model: models/<m>, generationConfig: {responseModalities: [AUDIO], speechConfig},
systemInstruction, inputAudioTranscription: {}, outputAudioTranscription: {}, tools:
[{functionDeclarations}]}}`; Lyria `{setup: {model}}`. Sending: audio is `input_audio_buffer.append
{audio}` (OpenAI, xAI conversation, Together, vLLM), `session.input_audio_buffer.append` (translation),
`input_audio.append` (Mistral), `realtimeInput.audio {data, mimeType: audio/pcm;rate=N}` (Gemini), or
binary frames (xAI STT). Commit / finish per style: `input_audio_buffer.commit` (+ `final: true` for
vLLM), `input_audio.flush` / `input_audio.end` (Mistral), `finalize` / `audio.done` (xAI STT),
`text.done` (xAI TTS), `input_text_buffer.commit` (Together TTS), `session.close` (translation),
`realtimeInput.audioStreamEnd` (Gemini). Lyria: `clientContent.weightedPrompts`,
`musicGenerationConfig`, `playbackControl: PLAY | PAUSE | STOP | RESET_CONTEXT`. Receiving: any typed
event ending `audio.delta` (not a transcript) or `conversation.item.audio_output.delta` is audio; text
deltas are sorted into response text, output transcript, and input transcript (partial or final,
including xAI's `transcript.partial.is_final`); `response.function_call_arguments.done` and Gemini
`toolCall.functionCalls` become tool calls with parsed arguments; `response.done`, `audio.done`,
`transcription.done`, and Gemini `turnComplete` end a turn. Mistral realtime speech has no style
(2026-10-23): neither Mistral's documentation (whose "Stream text as it's written" section is empty)
nor the mistralai SDK (v3.4.0) publishes a speech socket, and every path under `api.mistral.ai/v1/audio/`
answers 401 without a key, a nonexistent one included, so a probe confirms nothing. A draft LiveKit
plugin (livekit/agents#8061) describes `wss://…/v1/audio/speech/realtime?model=`, `session.update`,
`input_text.append`, `input_text.flush`, and float32 `speech.audio.delta {audio_data}` ending at
`speech.audio.done`, and reports that the realtime names answered 403 on the public API on 2026-10-22.
That shape is the lead and is unconfirmed; no keyed probe was made, because no Mistral key was set.
The gap reopens when Mistral publishes a reference or an SDK client for the socket, or when a keyed
request to that path answers with something other than 403 (a 403 means the path exists and is
withheld, a 404 that it does not exist). Gemini frames may arrive binary; both are
parsed as JSON.

Full-duplex styles (2026-12-19). Neither has a turn to commit: `commitAudio` and `sendText` send
nothing, and audio streams the whole session. The wire contracts and what is unconfirmed are in
"GPT-Live 1.2" and "Gemini Live Duplex 1".
- GPT-Live (`NFKRealtimeAPIStyleOpenAILive`, `openai` preset, `wss …/v1/live/sessions`, no query,
  Bearer). Connect sends `session.start {session: {model, instructions, audio: {format: {type:
  audio/pcm, rate}, output: {voice}}, delegation}}`; `tools` become `delegation {type: responses,
  responses: {model: gpt-6-luna, tools}}`, and `extraConfiguration` merges into `session`. The one
  format covers both directions, so `outputSampleRate` is `inputSampleRate` (24000 by default).
  `sendEvent:` holds every event sent before `session.started` and sends them in order when it arrives
  (2026-12-22); a close from either side before then discards them. Until 2026-12-22 the session sent
  them at once.
  Sending: `session.input_audio.append {audio}`, `setInputMuted:` → `.mute` / `.unmute`,
  `appendContext:kind:delegationIdentifier:` → `session.{instructions,thinking,commentary}.append
  {delegation_id, content}`, `sendToolResult:…` → `response.item.create {item: function_call_output}`,
  `requestResponse` → `response.create`, `updateInstructions:tools:` → `session.update {session:
  {delegation}}` for tools only, `finishInput` → `session.close`. Receiving: the shared typed reader
  takes `session.output_audio.delta`, `session.input_transcript.delta`, `session.output_transcript.delta`,
  and `error`; `response.event` is unwrapped, its `response.output_item.done` function call goes to
  `toolCallHandler` and its `response.output_text.delta` to `NFKRealtimeTextKindResponse`. No event
  ends a turn, so `turnHandler` does not run.
- GPT-Live over WebRTC (2026-12-24, `webRTCSessionForProvider:apiStyle:apiKey:modelName:runtime:error:`).
  No libwebrtc is linked. Tested against a stand-in library in `NFKWebRTCSessionTests`, and against
  stasel/WebRTC 159.0.0 on macOS through `Tools/webrtc-loopback` (2026-12-25). No live session has run,
  no iOS or tvOS device has run it, and LiveKit's build is untried.
  - The service's contract (voice-webrtc and live-conversations, read 2026-12-24): `POST
    https://api.openai.com/v1/live/sessions {session, transport: {type: webrtc, sdp}}` answers 201
    `{session: {id}, transport: {type, sdp}}`. `session` is the WebSocket's with `audio.format`
    omitted. Events travel on a data channel labelled `oai-events`, made before the offer, and
    `session.start` is not sent on it. Audio travels on tracks, so `session.input_audio.append` and
    `session.output_audio.delta` are not used. A send-only H.264 video transceiver goes in the first
    offer, because the service does not renegotiate. The client gathers its candidates before posting,
    and closes the peer connection after `session.closed`. The page states no Authorization header for
    this call; the session sends Bearer, as `/v1/live/connections` documents. It documents no ephemeral
    key for GPT-Live.
  - `NFKWebRTCRuntime` finds the build by class name: prefix `RTC` (upstream, stasel/WebRTC), then
    `LKRTC` (LiveKit), among the loaded classes and then in `WebRTC.framework` or
    `LiveKitWebRTC.framework` inside the app. `requirements` lists each class and selector the
    connection calls; a new call adds its selector there, or a build without it crashes where it should
    be refused.
  - `NFKWebRTCInterface.h` types the calls through protocols of InferKit's own, written from the
    selectors and enumeration values in upstream's headers. The compiler cannot hold them to the real
    library, so a changed argument type upstream shows only at run time.
  - `NFKWebRTCAudioDevice` answers `RTCAudioDevice`'s selectors in place of a microphone and speaker: a
    thread moves 10 ms of 16-bit mono each way at real time. It records silence until
    `session.started`, so audio appended earlier is held as on the WebSocket. `finishInput` waits for
    the queue to empty before `session.close`. Upstream's factory takes the `audioDevice` argument on
    macOS as on iOS. The macOS framework does not publish the header and upstream tests the path on
    iOS alone; the loopback run carries audio both ways through it on macOS.
  - The offer's video is H.264 because the connection encodes with `RTCVideoEncoderFactoryH264`, and an
    offer lists what its encoder factory makes. Filtering `rtpSenderCapabilitiesForKind:` found nothing
    in stasel/WebRTC 159: the library compares the kind to `kRTCMediaStreamTrackKindVideo` by pointer,
    so an equal string of the caller's own reads as an unsupported kind and lists no codec
    (2026-12-25, read in the arm64 code; measured, the literal lists 0 codecs and the constant 9). A
    library constant passed by value needs the same suspicion.
  - `Tools/webrtc-loopback/run.sh <WebRTC.framework>` runs a session against a real macOS build, with a
    second peer from the same library in the service's place. It compares every declared method's type
    encoding to the compiled one, then checks the offer, a tone each way, decoded video, the events, and
    the close. It needs no key and no internet. On 159.0.0 it passes (2026-12-25): 36 signatures
    match, 58 of 60 frames decode at 320 x 240 with the gray that was sent, 0.997 of the energy the
    service hears is at the 440 Hz sent, and 0.975 of what the session hears is at the 1000 Hz sent.
  - The audio source turns off libwebrtc's echo cancellation, gain control, noise suppression, and
    high-pass filter through the `goog…` constraints, so the caller's samples go out as given.
- Gemini Live Interactions (`NFKRealtimeAPIStyleGeminiLiveInteractions`, `gemini` preset, fixed
  `wss://generativelanguage.googleapis.com/v1beta/interactions/live`, `x-goog-api-key`; an
  `auth_tokens/…` key goes as `?auth_token=` and needs `interactionIdentifier`). With no
  `interactionIdentifier`, `connect` POSTs `{model, store: false, system_instruction, tools,
  generation_config {speech_config {voice, language}, audio_config {input_stream:
  audio/pcm;rate=N}}}` to the socket URL's parent on https (http for ws), merging
  `extraConfiguration` (its `generation_config` into the body's), through
  `NFKRemoteTransport sendRequest:` on a user-initiated queue. The reply's `id` becomes
  `interactionIdentifier`; the socket then opens and sends `interaction.connect {id}`, then every
  event sent meanwhile (the same hold as GPT-Live's, as JSON text under `@synchronized`). A close or a new connect during
  the creation drops its result (a generation counter). A failed creation reaches `errorHandler` and
  `closeHandler` and opens no socket. Sending: `input.audio.append {data}`, `input.video.append
  {mime_type, data}`, `function_result {call_id, name, is_error: false, result}`,
  `interaction.update {system_instruction, tools}`, `finishInput` → `interaction.complete`.
  Receiving: `output.audio.append` → audio; a transcript's `source` from `.start` is kept by
  `transcript_id` until `.stop`, user deltas are input transcript (final when `transcription_type` is
  `final`) and every other delta output transcript; `function_call` → `toolCallHandler`;
  `interaction.status_update` `idle` → `turnHandler`, `failed` → `errorHandler`; `interaction.created`
  sets `interactionIdentifier`; `error` → `errorHandler`. `interaction.requires_reconnection` reaches
  `eventHandler` alone; the caller reconnects by calling `connect` again, which attaches to the kept
  id.

Gemini Live, 2026-10-13 audit (`ai.google.dev/api/live` updated 2026-10-09, the thinking,
live-translate, live-transcribe, and ephemeral-token guides, google-genai v2.30.1):
- `gemini-3.8-live`: audio out only, no `thinkingConfig`, proactive audio always on (`proactive_audio:
  false` is an error), `NON_BLOCKING` functions by default, `scheduling` on a function response
  (`INTERRUPT | WHEN_IDLE | SILENT`; the model page's `INTERRUPTED` is a typo against the SDK).
- `gemini-3.8-live-extended-thinking`: `thinkingConfig {thinkingLevel: low | medium | high}`
  (`minimal` rejected), non-blocking functions only. Background reasoning adds
  `serverContent.interactionStatus: IN_PROGRESS | IDLE` beside `turnComplete`; a filler's
  `turnComplete` arrives with `IN_PROGRESS` and the task ends at `IDLE`. The thinking guide's sample
  also puts `interactionStatus` at the top level beside `toolCall`; the session reads both places and
  ends a turn only when the status is not `IN_PROGRESS`: a `turnComplete` with `IN_PROGRESS` waits,
  and the `IDLE` that follows, alone or beside a `toolCall`, reports it. Thoughts arrive as
  `thought: true` text parts (`NFKRealtimeTextKindReasoning`) when the caller asks for them. The
  guide shows no `includeThoughts` sample; the caller puts it in `extraConfiguration` as
  `generationConfig.thinkingConfig.includeThoughts`, the field generateContent's `ThinkingConfig`
  documents, and the session sends it as given.
- An extra `generationConfig` merges into the session's own (responseModalities, speechConfig), so
  `thinkingConfig` reaches the setup without dropping the rest.
- `gemini-3.5-transcribe-live`: `responseModalities: [TEXT]`, `inputAudioTranscription {languageCodes,
  customVocabulary, mode: VERBATIM | SMART}`; `serverContent.interimInputTranscription` is speculative
  and `inputTranscription` final. Ten-minute sessions, no diarization. (Vertex names it
  `…-live-preview`.)
  Voice editing: `inputAudioTranscription {mode: SMART, sourceText}` (setup only, up to 64 KiB). In
  SMART mode each `inputTranscription.text` is the whole replacement text, unset when an edit clears
  it, and `interimInputTranscription` is the spoken instruction. Reached through `extraConfiguration`,
  which replaces the session's own `inputAudioTranscription` (repeat `languageCodes` there). The
  session drops an empty final transcript.
- `gemini-3.5-live-translate-preview`: `generationConfig.translationConfig {targetLanguageCode,
  echoTargetLanguage}`; the source is detected; audio in only, no instructions or tools.
- Live Avatar (`setup.avatarConfig {avatarName | customizedAvatar {imageData, imageMimeType}}`,
  `responseModalities: [VIDEO]`) is documented for Vertex AI only, and no frame shape is published. The
  session hands any non-audio `inlineData` to `mediaHandler` with its MIME type.
- Ephemeral tokens: `POST /v1beta/auth_tokens` (server side, with the real key) returns a `name` of the
  form `auth_tokens/…`. A session whose `apiKey` has that prefix connects to
  `…v1beta.GenerativeService.BidiGenerateContentConstrained?access_token=…`. The ephemeral-token
  guide (updated 2026-09-15) says tokens work only with `v1beta`, for minting and for the socket, and
  the SDK's v1alpha-only warning is older than that page. Minting is not wrapped: it belongs on the
  app's server, beside the key.
- New server fields read through `eventHandler` only: `voiceActivity`, `waitingForInput`,
  `turnCompleteReason`, `setupComplete.sessionId`, `goAway`, `sessionResumptionUpdate`,
  `toolCallCancellation`.
- Lyria RealTime: `lyria-realtime-exp` was its one model, and Google shuts it down on 2026-12-15 with no
  successor named (the Lyria RealTime page, read 2026-12-11). The music style keeps its protocol and
  has no default model, so a session names one. `RESET_CONTEXT` applies a bpm or scale change.
  The deprecations table (read 2026-12-18) lists its replacement as "None" and the `BidiGenerateMusic`
  API as shut down; the music-generation guide points non-realtime use to `lyria-4`, `lyria-3.5`, or
  `lyria-3-clip-preview`.

Lyria 4, 2026-12-15 (`lyria-4`; the announcement and the model page read 2026-12-18, the
music-generation guide read in part): stable, `v1beta`, paid tier only, $0.10 a song billed per request,
each edit turn included. Interactions (`POST /v1beta/interactions`, with `previous_interaction_id` for
multi-turn edits, `background`, and `stream`) and generateContent (multi-turn edits through
`thought_signature`). Text and instrumental audio in (WAV or MP3, 3 s to about 5 minutes, through the
Files API or inline; a vocal upload fails with `prohibited_content`); 48 kHz stereo audio (MP3 at 192
kbps by default, WAV through `response_format {type: audio, mime_type: audio/wav}`) and a text song plan
out. The prompt sets the length, about 45 s to 5 minutes; no duration field exists. Edits replace,
extend, or change one stem a call; no stem field is named. No thinking, tools, caching, Batch, or Live.
The Interactions backend's music path reaches it by model name, unverified live.

Gemini Live Duplex 1, 2026-12-16 (`gemini-live-duplex-1`; the announcement, the model page, and the
duplex and Live Interactions guides, read 2026-12-18 as their `.md` twins; the last only in part): a
full-duplex model on `v1beta` that listens, watches, and speaks at once. It is served on the Live
Interactions API alone; `BidiGenerateContent` does not serve it. `NFKRealtimeAPIStyleGeminiLiveInteractions`
reaches it (2026-12-19; see "Realtime sessions").
- Creating: `POST /v1beta/interactions` with `model`, `store: false` (required), and optionally
  `system_instruction`, `tools` (functions and `google_search`), and `generation_config`
  (`thinking_level` `low`, `medium` (the default), or `high`; `minimal` answers `INVALID_ARGUMENT`;
  `speech_config {voice, language}`, default voice `Fola`; `audio_config.input_stream`, default
  `audio/pcm;rate=16000`). `POST …/interactions/{id}/auth_tokens` mints a token for a browser (30
  minutes by default, 20 hours at most); `POST …/interactions/{id}:webrtc` takes `{offer_sdp}`.
- The WebSocket is `wss://generativelanguage.googleapis.com/v1beta/interactions/live`, with
  `x-goog-api-key` or an `auth_token` query. Messages are keyed by `event_type`. Client:
  `input.audio.append {data}` (16 kHz 16-bit mono PCM), `input.video.append {mime_type: image/jpeg,
  data}` (at most one frame a second; more are dropped), `function_result {call_id, name, is_error,
  result}`, `interaction.update`, `interaction.complete`, `interaction.cancel`, and
  `interaction.disconnect`. Server: `output.audio.append` (24 kHz PCM), `output.transcript.start`,
  `.delta`, `.stop` (with `source` `user` or `model`), `function_call`, `step.start`, `.delta`, `.stop`,
  `interaction.status_update` (cumulative audio seconds and thinking tokens, about every 15 s),
  `interaction.requires_reconnection`, `interaction.completed`, `interaction.cancelled`, and `error`.
  The guide's summarized part also names `interaction.create`, `interaction.connect`,
  `interaction.created`, `interaction.connected`, and `output.audio.start`.
- Turn-taking is automatic: no manual VAD, no `output.interrupted`, and no mid-session text turns. A
  client keeps sending audio, zero PCM in silence every 100 to 500 ms, or inference stalls. Backchannel
  and interruption frequency are steered by fixed lines in `system_instruction` ("Model backchannel
  frequency: LOW." / "HIGH.", then "Model interruption frequency: …"), set at creation only. A leg runs
  up to 60 minutes and the session up to 24 hours while connected; it ends after 60 s idle.
- Paid tier: $0.09 a minute of audio, $0.105 with video, billed per second; thinking $1.50 input and
  $7.50 output per million tokens. Free tier: free. No Vertex AI, no 8 kHz telephony, and no partner
  plugins yet.
- `gemini-live-1` (stable) is the companion model on `BidiGenerateContent`, beside `gemini-4-live`;
  the session reaches it by name.
- Re-read 2026-12-19 (the duplex and Live Interactions guides, both in full):
  - The creation reply is `{id}`. `system_instruction` is a plain string in every example.
    `speech_config` is an object or a one-element array (the duplex examples use the array); custom
    tools are `{type: function, name, description, parameters}`. VAD settings are not taken on duplex.
  - Binding: the SDKs' `interactions.connect(id)` sends `interaction.connect` with the field `id`
    ("Attaches a WebSocket client to a pre-created interaction"); the server answers
    `interaction.connected`, which omits the id. The alternative, `interaction.create {model, store,
    system_instruction, tools, generation_config}` over the socket, answered by `interaction.created
    {interaction_id}`, is documented on the Live Interactions page and not shown for duplex. The URL
    carries no interaction id. The session uses the REST create and `interaction.connect`.
  - Messages: `input.video.append` takes an optional `stream_id`, one frame a second per stream.
    `output.audio.start` and `.append` carry `mime_type` and `stream_id`; `.append` carries `data`.
    `output.transcript.start {transcript_id, source}`, `.delta {transcript_id, transcription_type:
    interim | final, text}`, `.stop {transcript_id}`. `function_call {call_id, name, arguments}`.
    `interaction.status_update {status}`: `in_progress`, `requires_action`, `idle`, `completed`,
    `failed`, `cancelled`. `interaction.update` on duplex takes a tools-only update and is refused on a
    token's session. `interaction.disconnect` detaches without ending, and duplex then ends after its
    60 s idle timeout.
  - Reconnection: `interaction.requires_reconnection` precedes a clean 1000 close; the client
    reconnects to the same id, one transport at a time, and the SDK does not reconnect on its own. On a
    warm reconnect `output.audio.start` is not sent again.
  - Unconfirmed: the `error` shape (`error.code` and `error.message` in the table, `event.error` in
    the duplex examples; the session reads both), whether `idle` marks a turn on duplex (the Live
    Interactions page says so for thinking levels with `gemini-live-1` examples), whether a model
    transcript's `final` delta repeats its interim text, the `result` type of `function_result` (sent
    as the caller's string), the usage field names, the `step.*` fields, and whether audio may follow
    `interaction.connect` before `interaction.connected` (the session sends it at once).

Nano Banana 3, 2026-12-11 (`gemini-nano-banana-3`; the model page and the image-generation guide, read
as their `.md` twins; the guide's examples send `Api-Revision: 2026-05-20`, which the backends do not):
- Interactions: `response_format.background` is `auto`, `opaque`, or `transparent`. Transparent with a
  JPEG `mime_type` answers 400, and opaque defaults to JPEG. The backend maps a `background` parameter
  there for an image request; for any other modality it goes into `generation_config` by name.
- A hard mask: two image blocks, each with `annotations: [{type: image_metadata, reference_type:
  base_image | mask}]`. The mask is a PNG the size of the base, white (above 127) where the edit goes.
  generateContent spells it `Part.imageMetadata.referenceType` `BASE_IMAGE` / `MASK`. `NFKInputMask`
  follows the first image in both backends; a mask without an image is not sent.
- `generation_config.image_config.task` (`imageConfig.task` `UPSCALE` / `SVG_LAYERING` on
  generateContent) passes by name. Upscale takes an image alone, no `aspect_ratio`, and `image_size`
  2K, 4K, or 8K. SVG layering answers an `image/svg+xml` block and a PNG preview, single turn only; the
  SVG's source comes back under `NFKOutputText`, the convention `NFKRemoteImageBackend` set for
  gpt-image's SVG. Layer decomposition and segmentation answer several image blocks, which come back
  under `NFKOutputImages`.
- Thinking levels: minimal, medium, high, through `NFKParameterReasoningEffort` or by name.
- `NFKImageCoding` now clears a new pixel buffer before drawing, so a transparent PNG decodes with zero
  alpha rather than over whatever the buffer's memory held.

Gemini 4 Live, 2026-12-04 (the `gemini-4-live` and `gemini-4-live-translate` model pages and the Live
capabilities, thinking, tools, and session-management guides, read as their `.md` twins):
- `gemini-4-live` is one model for both 3.8 modes. With `thinkingLevel` unset or `MINIMAL` it keeps the
  `turnComplete` lifecycle and takes `NON_BLOCKING` (the default) and `BLOCKING` functions and response
  scheduling. At `LOW | MEDIUM | HIGH` it reasons in the background with `interactionStatus`, takes
  `NON_BLOCKING` functions only, and takes no scheduling. `thinkingBudget` and `XHIGH` are rejected.
  The session follows `interactionStatus` on every model name, so a caller changes the model string
  and nothing else.
- A function declaration states `behavior`. The session copies a tool's `behavior` into its Gemini
  declaration and leaves it out of an OpenAI or xAI tool.
- Voices: over 2,000 preset voices (`GET /v1beta/voices?type=prebuilt`) and, for Tier 3 projects,
  replicated voices. A preset goes in `speechConfig.voiceConfig.prebuiltVoiceConfig.voiceName`; a
  `voice_…` id or a `voicekey_…` key goes in `speechConfig.voiceConfig.voice`, which the session
  chooses by the prefix. The guide states that field path and shows no WebSocket sample of it. Designed
  voices are refused. `speechConfig.languageCode` (a BCP-47 locale) conditions the voice's accent; the
  session does not set it, and an extra `generationConfig.speechConfig` replaces the session's own.
- Proactive video: `setup.proactivity {proactiveVideo: true}`, reached through `extraConfiguration`.
  It is off by default and needs the default `turnCoverage`. Frames go out as
  `realtimeInput.video {data, mimeType}` (JPEG or PNG, at most one per second) through
  `appendVideoFrame:mimeType:`.
- Mid-session updates: `contextUpdate {systemInstruction, tools {tools: […]}}` changes the fields it
  carries, and an empty tool list clears the tools. `updateInstructions:tools:` sends it. The same
  call sends an OpenAI or xAI conversation a `session.update` with the given fields; OpenAI's
  reference says only the fields present change and an empty array clears the tools.
- `gemini-4-live-translate`: over 70 languages, the speaker's own voice replicated by default or a
  preset voice, no Voices-API voices. The session reads it as a translation model by the `translate`
  in its name.
- No live call has been made for the voice field, proactive video, or the context update.
- `gemini-4-argon` routes to `gemini-4-carbon` from 2026-12-15.

**Files, retrieval stores, and usage reports (2026-09-22).** Three storage and reporting objects, none
of them a backend. Each has a `sendRequest:response:error:` seam and a `…ForProvider:apiKey:` factory
that returns nil for a preset without the API.

- `NFKRemoteFileStore` styles: OpenAI (openai and deepseek purpose `user_data`, xai `assistants`,
  mistral `ocr`, groq `batch`, together `fine-tune`; Together's multipart names the part `upload`
  beside `file_name`; DeepSeek's root is `https://api.deepseek.com/files`, off the `/v1` base),
  Anthropic (`/v1/files`), and Gemini (resumable two-step upload: `X-Goog-Upload-Protocol: resumable`
  start, then `upload, finalize`; files are named `files/…`, referenced by `uri`, and wait in
  `PROCESSING` until `ACTIVE`, which `fileWhenReadyWithIdentifier:timeout:` polls). Listing reads every
  page. Mistral's signed URL is `GET /files/{id}/url?expiry=`.
- File references by request shape: Chat Completions `{type: file, file: {file_id}}`; DeepSeek the
  flat `{type: file, file_id}`; Mistral chat a `document_url` holding the signed URL, fetched through
  the chat backend's own `sendRequest` so a test stub sees it; Anthropic a `document` or `image` block
  with source `{type: file, file_id}`; Responses `input_file` / `input_image` with `file_id`; Gemini
  Interactions `{uri, mime_type}`; Mistral OCR `{type: file, file_id}`; Gemini embeddings
  `file_data {mime_type, file_uri}`.
- `NFKRemoteRetrievalStore` styles: OpenAI `/vector_stores` with `OpenAI-Beta: assistants=v2`, files
  added by id, `POST /vector_stores/{id}/search` (`query`, `max_num_results`, `filters`); xAI
  collections on `https://management-api.x.ai/v1` with `managementAPIKey`, search on
  `api.x.ai/v1/documents/search` with `apiKey` and an AIP-160 filter string; Gemini
  `v1beta/fileSearchStores`, add by `:importFile` (answers an operation), delete with `force=true`, no
  direct search; Mistral `/libraries`, documents only by multipart upload, no direct search.
- `NFKRemoteUsageReporter` contracts. Money is normalized to dollars, time to `NSDate`, and every page
  (`has_more` / `next_page` → `page`) is read.
  - Black Forest Labs: `GET v1/credits` with `x-key` answers `{credits}`, one credit being a cent. It has no usage or
    spend route. Not confirmed against a live call.
  - Anthropic: `x-api-key` + `anthropic-version`; `organizations/usage_report/messages` (`starting_at`
    / `ending_at` RFC 3339, `bucket_width` 1d / 1h / 1m, repeated `group_by[]`); `cost_report` (1d
    only, `amount` a decimal string in cents, divided by 100); `usage_report/claude_code` takes
    `starting_at` as a bare day and answers one record per actor and day.
  - OpenAI: Bearer admin key; `organization/usage/{report}` (completions, embeddings, images,
    audio_speeches, audio_transcriptions, moderations, vector_stores, code_interpreter_sessions,
    web_search_calls, file_search_calls) with Unix-second `start_time` / `end_time`; `organization/costs`
    answers `amount {value (dollars), currency (lower case)}` and `line_item`. The repeated
    `group_by` spelling is not confirmed against a live call.
  - xAI: `POST billing/teams/{team}/usage` with an `analyticsRequest` (`timeRange` in
    `yyyy-MM-dd HH:mm:ss`, `Etc/GMT`, `TIME_UNIT_DAY`, `usd` summed, `groupBy` default `description`);
    each `timeSeries[].dataPoints[]` becomes a row. `prepaid/balance` answers `total.val`, read as
    negative cents (credit); the unit is inferred, not documented.
  - OpenRouter: `credits` (`total_credits − total_usage`, management key), `activity` (last 30
    completed days, `usage` in dollars), filtered to the asked span and bucketed by day.
  - DeepSeek: `user/balance` → one balance per `balance_infos[]` currency. No usage or cost API.
  - Mistral (its OpenAPI file, read 2026-12-29; not confirmed against a live call), the admin key as `x-api-key`,
    given to Enterprise plans alone:
    - `POST v1/admin/usage/query` is the default report: RFC 3339 `start` and exclusive `end`, both required;
      `time_bucket` (`1min`, `hour`, `day`, …), `group_by`, and paging by `limit` (at most 50,000) and `offset` (at
      most 100,000). Each of `groups[]` holds `time_bucket`, `value`, and the dimensions it was grouped by;
      `metadata.has_more` names a further page. It states quantities and no money.
    - `GET v1/admin/usage?month=&year=` is the `monthly` report, with `currency` and `prices[]`. The specification
      leaves the usage rows under `models` open, and no unit is stated for a price, so the reply returns whole and
      no cost is worked out from it.
  - No reporting API: Groq, Together, Gemini.

**What a run cost (`NFKOutputCost`, `NFKRunCost.m`; provider docs read 2026-12-28).**

- xAI: `usage.cost_in_usd_ticks` on chat, Responses, images, and finished videos. 10^10 ticks are one dollar,
  charged after discounts.
- OpenRouter: `usage.cost` in dollars, charged, on chat (the last chunk of a stream), images, and videos. With
  `is_byok` the figure is OpenRouter's fee alone and `cost_details.upstream_inference_cost` is what the account's
  own provider key was charged; the two are added.
- Perplexity: `usage.cost.total_cost`, a list price before discounts, or an estimate on the Agent API. Its billing
  console holds the charged amount.
- Black Forest Labs: `cost` in credits on the submit reply, one credit being a cent. A video of automatic duration
  holds credits at submit and the finished status states the settled cost, which wins.
- A plain `usage.cost` number is read from OpenRouter's hosts alone, since another service can count it in cents or
  credits. An app that reaches OpenRouter through its own proxy therefore sees no cost.
- fal states no cost in a reply. OpenAI, Anthropic, Gemini, DeepSeek, and Together publish prices on documentation
  pages.
- The chat route answers `usage.cost` for a charged, complete, dollar amount only, since a client reads that field
  as OpenRouter's. The native route carries the whole dictionary.
- No live call has confirmed the fields; each is read from the provider's reference.

**Token prices (`NFKModelPrice`, the table in `NFKPublishedPrices.m`; pages read 2026-12-28).**

- To refresh a list, read its page again, replace the whole list, and move its day. `NFKModelPriceTests` checks
  every entry for order and for the relations the pages hold to (cached < input < written < written long, input <
  output, long prompt > short). OpenRouter's model list is an independent check of the figures: its Anthropic,
  xAI, OpenAI, and Gemini prices agreed, except `openai/gpt-5.6-sol` and `google/gemini-3.8-flash`, which it sells
  at 1.1 times the provider's price.
- A long prompt moves the whole run to the higher price. OpenAI (272,000), Anthropic's Haiku 5.5 (100,000), and
  Gemini 3.1 Pro (200,000) charge it above the threshold, xAI from 200,000 on.
- `gemini-3.8-flash` and `gemini-3.6-flash` double on 2027-01-01, which the table holds as a second entry.
- DeepSeek charges half off-peak. The table holds the peak price, so an off-peak run is estimated at twice its charge.
- `gpt-4o-2024-05-13` is held without a price: OpenAI's page does not list it, and OpenRouter sells it at twice
  the undated name's.
- The cached and written tokens are part of `NFKUsageInputTokens`, so each token is charged once. OpenAI reports
  the writes by retention under `input_tokens_details.cache_write_tokens_details` on Responses alone, Anthropic
  under `cache_creation`.
- `NFKPricedBackend` limits a run on one wrapper and not through a request parameter, because about twenty methods
  start a remote run (run, submit, steerable, and batch over the remote backends) and an unwrapped backend would send
  the parameter on as an unknown field. A quote refuses to guess: a parameter outside the `NFKParameter` vocabulary
  goes to the provider by name and could raise the output limit or the price, so it leaves the run without a quote
  unless the wrapper lists it as harmless. Without a count, input is bounded by the request's bytes plus 1,024 tokens
  for the provider's template and tool instructions. That allowance is an assumption, not a documented bound.
  xAI's `max_completion_tokens` and `max_output_tokens` leave reasoning and function calls out (its OpenAPI schema, read
  2026-12-29), so a Grok run has no quote. Anthropic, OpenAI, and Gemini count reasoning inside the limit. The other
  compatible services are assumed to, and their references were not checked.
- Not held: Mistral, Groq, Together, Meta, Model Studio, and every image, video, and speech price.

**Video styles (`NFKRemoteVideoAPIStyle`, 2026-09-22).** `backendForProvider:` picks gemini →
Sora-compatible, openai → OpenAI, xai / together / openrouter → their own, and nil for every other
preset; `backendForProvider:apiStyle:apiKey:modelName:` reaches Gemini's native Veo. Moving the default between
services is a change of provider, not of code. Shared behavior: a contract key the service has no
field for is dropped, every other parameter goes out by name (into Veo's `parameters`), a request the
style cannot express fails with `kNFKError_InferenceUnsupported` before the submit (`refusalForRequest:`),
the key goes with a download only to the submit host, and a download whose bytes open with the EBML
signature is written `.webm`. Width and height become a reduced ratio and a short-side tier
(`720p`, `1080p`, `4k`) for services that take those.
- **OpenAI** (`/v1/videos`): JSON `model`, `prompt`, `seconds` (string), `size`; a first frame makes it
  multipart with an `input_reference` file; edit → `/videos/edits`, extend → `/videos/extensions`, both
  `{prompt, video: {id}}` from `NFKParameterSourceVideoIdentifier`; clip at `/videos/{id}/content`.
- **Gemini Sora-compatible** (`v1beta/openai/videos`, the default for `gemini`): always multipart, as
  Google's curl sample is. `model` and `prompt` are the documented top-level fields; the Veo options
  (`duration_seconds`, `aspect_ratio`, `resolution`, `frame_rate`, `negative_prompt`, `seed`,
  `image` base64, `last_frame` base64, `reference_images[]`, `extend_video_id`, `person_generation`,
  `style`) go out as further form fields, which is where the OpenAI SDKs put `extra_body` on a multipart
  request. Google shows no wire example of those fields, and the `last_frame` object shape is
  undocumented; both are unverified live. Status `processing` → `completed` / `failed`; clip at `url`.
  Edit is refused (Veo extends only).
- **Gemini Veo native** (`v1beta/models/{model}:predictLongRunning`, `x-goog-api-key`): `instances[0]`
  carries `prompt`, `image` / `lastFrame` as `{inlineData: {mimeType, data}}`, `referenceImages`
  (`referenceType: asset`), and `video: {uri}` to extend; `parameters` carries `durationSeconds`,
  `aspectRatio`, `resolution`, `numberOfVideos`, `negativePrompt`, `seed`, `personGeneration`. The job
  is the operation `name`, polled at `v1beta/{name}` until `done`; every
  `generateVideoResponse.generatedSamples[].video.uri` is downloaded. Veo facts: 4/6/8 s (8 for 1080p,
  4k, references, extension), 16:9 or 9:16, audio always on, clips deleted after 2 days.
- **xAI** (`/v1/videos/generations`, `/edits`, `/extensions`): JSON `duration`, `aspect_ratio`,
  `resolution` (480p/720p/1080p), `image` / `last_frame` / `reference_images[]` as `{url: data URI}`,
  `generate_audio`; edit and extend send `video: {url}` (a local clip inline as a data URI) or
  `{file_id}`. No seed. Job `request_id`; status `pending` → `done` / `failed` / `expired`, progress
  0–100; clip at `video.url` on `vidgen.x.ai` (fetched without the key).
- **Together** (`/v2/videos` on the preset's host): JSON `width`, `height`, `seconds` (string), `fps`,
  `steps`, `seed`, `guidance_scale`, `output_format` (`MP4` / `WEBM`), `negative_prompt`,
  `generate_audio`, `resolution` (`720P`), `ratio`, and `media.frame_images` (`{input_image: raw base64,
  frame: first | last}`), `media.reference_images`, `media.source_video` (edit), `media.frame_videos`
  (extend). A source clip must be a hosted URL. Status `queued` / `in_progress` → `completed` /
  `failed` / `cancelled`; clip at `outputs.video_url` (expires).
- **OpenRouter** (`/api/v1/videos`): JSON `duration`, `size`, `aspect_ratio`, `resolution`, `seed`,
  `generate_audio`, `frame_images` (`{type: image_url, image_url: {url}, frame_type: first_frame |
  last_frame}`), `input_references`, `previous_job_id` for edit and extend, `provider` and the rest by
  name. Status `pending` / `in_progress` → `completed` / `failed` / `cancelled` / `expired`; clips at
  `unsigned_urls`, relative ones resolved on its host. Coming back: `message.reasoning_content` or `message.reasoning` (both spellings are in use)
and Anthropic's `thinking` blocks → `NFKOutputReasoning`; `usage` → `NFKOutputUsage` through the
shared `NFKRemoteUsage(...)`, which leaves out a count the provider did not report. Streaming:
`reasoning_content` deltas and `thinking_delta` grow the chain on the partial result beside the
text; OpenAI puts the counts on a choice-less final chunk, which it sends only when the request set
`stream_options.include_usage` (a caller adds that itself, since it folds in by name), while
Anthropic splits them across `message_start` (input) and `message_delta` (output). **Tools:**
`NFKParameterTools` (`{name, description, parameters}`) → OpenAI `{type: function, function}` /
Anthropic `{name, description, input_schema}`; replies → `NFKOutputToolCalls` = `{id, name, arguments
(parsed), argumentsJSON}` (`result.toolCalls`). The key is spelled `"tools"`, the wire field's own
name, so an entry already in wire shape (has `type`, or `input_schema`) passes through unwrapped —
otherwise a caller who folded OpenAI tools by name gets double-wrapped. **Tool conversations
(2026-10-10):** a conversation in the chat shape (assistant `tool_calls`, `role: tool` answers; see
`core-runtime-notes.md`, "Tools and the tool loop") converts per backend. OpenAI chat: sent as is,
with an answer's error flag as an `Error: ` text prefix and a tool's images in a user turn after the
answers (a `tool` message carries text only). Anthropic: calls → `tool_use` blocks after the turn's
text; a run of answers → `tool_result` blocks (`is_error`, image blocks in `content`) opening the next
user turn, which absorbs a following user message (conversion runs after the media attach, so request
images stay on the real user turn). Responses: calls → `function_call` items, answers →
`function_call_output` (`Error: ` prefix; `input_text` + `input_image` parts for images). Interactions:
calls → `function_call` steps, answers → `function_result` (`call_id`, `name` looked up from the call
when the answer lacks one, `is_error`, image content). Every chat backend returns
`NFKOutputAssistantMessage` with its record: OpenAI chat keeps `content`, `reasoning_content`,
`reasoning`, `reasoning_details`, and `audio.id` (DeepSeek and OpenRouter read reasoning back during
tool use); Anthropic its content blocks minus the forced `structured_output` call (nothing answers
it); Responses its whole `output` (reasoning items by id, which `store` keeps); Interactions every
step but `user_input` (thought `signature`s). **Schema:**
`NFKParameterJSONSchema` → `response_format: {type: json_schema, json_schema: {name: response, schema}}`
(no `strict`, which demands `additionalProperties: false` throughout) / Anthropic has no response
format on most models, so it is a forced tool `structured_output` (`tool_choice: {type: tool, name}`) whose `input` is
`NFKOutputStructured` and is not listed as a tool call. JSON is promoted to `structured` only when JSON
was asked for (schema, or a folded `response_format` of type `json_object`/`json_schema`) — JSON-looking
text is not guessed at. `NFKInputImages` attaches further images after `NFKInputImage`. **Retry:** the
transport's blocking send retries 429/502/503/504/529 after `Retry-After` (seconds; an HTTP-date falls to
the schedule) or `0.5·2^attempt`, `retryAttempts` (2) more times, never past `maximumRetryDelay` (8 s)
— a longer Retry-After ends the retries rather than waiting; a refused connection is not retried
(unreachable is an answer). Tested through an `NSURLProtocol` registered on a session configuration,
which drives a real `NSURLSession` with no network — the retry schedule, the ragged-chunk line splitter
(a CR is dropped, an unterminated last line arrives), and the whole-body collection on a 401.
Measured live on Ollama `qwen3.5:27b`: streaming delivers the reply in more than one partial with
the last partial equal to the final text (`testALocalRunnerStreamsTokenByToken`,
`INFERKIT_LIVE_LOCAL_MODEL`), and a declared `get_weather` tool is called with `{"city": "Paris"}`
(`testALocalModelCallsTheTool`, `INFERKIT_LIVE_TOOL_MODEL`). Swift importer: `submitInferenceJob(for:)`,
`result.toolCalls`, `NFKRemoteTransport.retryAttempts` as a class property. The two stubs' stream seams
deliver lines synchronously, so a test that wants to read a partial holds the stream open
(`holdOpen`) and asserts `.running`; a `[DONE]` inside the staged lines finishes the job before the
call returns.

The chat backends take audio, documents, and video in, and speak out; three more services close
the surface. `NFKRemoteAttachments` (private, `NFKRemoteMediaSupport.h`) gathers a request's media
Once — images + `NFKInputImages` + the frames sampled from `NFKInputVideo` as PNG, `NFKInputAudio` as
bytes + a format from the file extension, `NFKInputDocument(s)` as `{data, filename}` — and each backend
writes its own wire shape: OpenAI `image_url` / `input_audio` / `file` parts, Anthropic `image` /
`document` blocks (the Messages API takes no audio, so `NFKAnthropicBackend` Refuses `NFKInputAudio`
and `NFKParameterAudioOutput` with `kNFKError_InferenceUnsupported` rather than dropping them).
`NFKParameterAudioOutput` → `modalities: [text, audio]` + `audio: {voice, format}` (format defaults to
wav, the container `NFKMLXSpeechBackend` writes); the reply's `message.audio.data` (base64) is written
through `NFKRemoteWriteMediaFile` → `NFKOutputAudio`, and `message.audio.transcript` stands in for the
null `content`; streamed `delta.audio.data` chunks are concatenated AS BASE64 then decoded once.
`NFKVideoSampling` (public; core now links AVFoundation — Package.swift and the podspec) samples
`count` frames at `(i + 0.5)/count` of the duration **plus one millisecond**, because a clip whose
frames divide the count evenly lands every midpoint on a frame edge, with a half-frame seek tolerance
from the track's `nominalFrameRate` (loaded through `loadValuesAsynchronouslyForKeys:@[@"tracks"]` —
`loadTracksWithMediaType:` is macOS 12 / iOS 15, above the core's floor, and trips
`-Wunguarded-availability-new`). **Measured on this machine:** sampling a clip
right after Ollama's 27B model had occupied the GPU fails with `AVFoundationErrorDomain -11821`
"Cannot Decode", underlying OSStatus **-12911 `kVTVideoDecoderMalfunctionErr`**, after a ~4-minute
timeout — a broken hardware decode session — and the next session works; the sampler recreates its
generator once on `AVErrorDecodeFailed`, which turns that run from a failure into a slow pass
(`testFewerSamplesAreSpacedEvenlyThroughTheClip` at 245 s in the live ordering, 0.1 s otherwise). Two
boundary theories preceded that finding and were wrong; the sampler's own error, once the test
printed it, was what settled it. The test clip writer (`NFKTestClip`, AVAssetWriter, 64×64 H.264 at
2 fps) must hold every pixel buffer until `finishWriting` — the pool hands a released buffer straight
back and the encoder may still be reading it — and H.264 chroma subsampling bleeds ~0.27 into a pure
primary's other channels, so colour assertions carry a 0.35 tolerance. Video → text is measured
live: `qwen3.5:27b` names red and blue from four frames of a red–green–blue–white clip
(`testALocalVisionModelDescribesASampledClip`, `INFERKIT_LIVE_VISION_MODEL`).
`NFKRemoteTranscriptionBackend` gained `emitsTimestamps` (`response_format=verbose_json` unless the
caller set one; `segments[]` → `NFKAudioSegment` with `exp(avg_logprob)` as confidence, matching the
on-device Whisper backend's `NFKOutputSegments`) and `translates` (the path's last component swapped
to `translations`). `NFKRemoteVideoBackend` is the first shipped `NFKAsyncGenerationBackend`
subclass (OpenAI `/v1/videos` first; the styles for Gemini, xAI, Together, and OpenRouter are under
"Video styles"): JSON submit, or
multipart with `input_reference` when `NFKInputImage` is present — the base gained the
`submitRequestForRequest:` hook for that and `failureReasonFromStatusResponse:` so the service's
`error.message` reaches the job — percentage `progress` → fraction, poll every 5 s, then get
`/videos/{id}/content` → `.mp4` `NFKVideoAsset`. `NFKRemoteReranker` (`/rerank`; the factory accepts
together, openrouter, llamacpp, and vllm, with together and openrouter verified; results arrive in relevance order and are put back in the documents' order; it is a backend
from 0.4.0, and reads `usage.prompt_tokens`, else `usage.total_tokens`, as the input count, and OpenRouter's
`usage.cost`, per Together's, OpenRouter's, and vLLM's references of 2026-12-29) and
`NFKRemoteModerationBackend` (`/moderations`, openai + mistral; `category_scores` →
`NFKClassification`s most confident first, the verdict under `NFKOutputStructured`). Unverified live:
audio in/out, PDFs, video generation, rerank, moderation — all need paid keys; their envelopes are
stub-tested and their paths probe-verified.

**Typed decisions (`NFKTypeSafeBackend`, the `typesafe` preset).** TypeSafe AI released Jev on
2026-09-15 as a "System One" model: `POST https://api.typesafe.ai/v1/systemone` with a Bearer token
takes `{model, state, questions}` and answers `{model, answers, usage}`, no text anywhere. `state` is a
string, an object, or an array; each question is `{type, instructions, criteria}` where `type` is
`choice` (criteria a map of up to 255 option names to a description or null), `score` (criteria an
ordered array of 2 to 10 level descriptions), or `noul` (criteria optional, the meanings of `true`
and `false`); each answer is `{type: choice, choice, probabilities, confidence}`,
`{type: score, score, legend, probabilities, confidence}`, or `{type: noul, noul}`, where `noul` is the
probability the statement holds. The model is required; `jev-latest` and `jev-preview` alias
`jev-1.13.0` at release, and `GET /v1/models` lists them, so the catalog serves the preset through the
Bearer path (the style is `NFKRemoteAPIStyleSystemOne`, and `authorizeRequest:apiKey:style:` treats every style but
Anthropic's as Bearer). Limits at release: 64k tokens per request, 32k for the state plus the longest
question; pricing $0.042 per million input tokens, output free. Errors: 401, 422 (invalid body), 429,
and 529 (overloaded), the last two to be retried with backoff, which is why 529 joined the transport's
retried statuses (Anthropic uses the same code). The endpoint answered **403** to an unauthenticated
POST at release, not the 401/405 the other presets answer, so the path exists but the house probe
rule is not met the same way; the answer shape is asserted only by `testALiveEndpointAnswersATypedDecision`,
gated on `INFERKIT_TYPESAFE_API_KEY`, which no machine here has had (access is waitlisted). One
community write-up names `thejevai.com` as the API host; it is not TypeSafe's and is not used.

The core's vocabulary for the shape is engine-neutral, because the open reproduction (Laya,
`convaiinnovations/laya`, Apache 2.0, ModernBERT-large plus a decision head that scores every option
at its own mask token) speaks the same request; it ships as `NFKMLXLaya` in InferKitMLX
(`mlx-models-embeddings-retrieval.md`), so a feature moves between the hosted model and the device by
swapping the object:
`NFKInputState` / `NFKInputQuestions` in, `NFKOutputAnswers` out, `NFKDecisionQuestion` (five
factories over the three question types; `dictionaryRepresentation` is the wire shape, and a dictionary already in that shape passes
through) and `NFKDecisionAnswer` (`answerWithDictionary:`, secure coding like the rest of the result
family, `raw` for what the type does not read). The backend accepts `NFKInputPrompt` and then
`NFKInputMessages` as the state when `NFKInputState` is absent, folds any other parameter into the
body under its own name without overriding `model` / `state` / `questions`, declares no supported
parameter key (nothing is sampled), and puts the whole reply under `NFKOutputStructured` beside
`NFKOutputUsage`. The Swift importer turns `+answerWithDictionary:` into `NFKDecisionAnswer(dictionary:)`
and leaves the question factories as static methods (`choiceQuestion(withInstructions:options:)`),
which the Swift example pins.

**OpenAI's Decisions API (`NFKOpenAIDecisionsBackend`).** Announced at DevDay on 2026-09-29 as a
limited preview, then opened to every developer as a public beta on 2026-10-06. `POST
https://api.openai.com/v1/decisions` with a Bearer token takes `{model, input, questions,
safety_identifier?}` and answers `{model, answers, usage}`. The schema here comes from the
openai-python SDK's generated types (`src/openai/types/decision*.py`, v3.28.0), because the guide at
`developers.openai.com/api/docs/guides/decisions` shows only excerpts and no API reference page is
published. The differences from System One:

- `input` is a string or an array of user messages (`{role: user, content}`, where content is a
  string or `input_text` / `input_image` parts). Images are base64 data URLs only: no hosted URL, no
  `file_id`, at most 128 image parts a request. Non-user roles, audio, and files are rejected.
- `questions` is an array. Each question has an optional `name` that must be unique; `predicate`
  takes only instructions, `choice` takes `choices: [{value, description?}]` (a value may be a JSON
  boolean, distinct from the string), and `score` takes `levels: [{label, description?}]`, lowest first.
- Each answer echoes `name`. `predicate` → `probability`; `choice` → `choice`, `probabilities: [{value,
  probability}]`, `confidence`; `score` → `score` (the probability-weighted level index, from 0),
  `probabilities: [{value, label, probability}]`, `confidence`; `refusal` → `name` only (the host
  declines one question without disclosing its score).
- `usage` is the Responses shape (`input_tokens`, `input_tokens_details.cached_tokens`,
  `output_tokens`, `output_tokens_details.reasoning_tokens`, `total_tokens`).
- Only `gpt-6-luna` is accepted at release. Pricing is $0.10 per million input tokens, with output and
  cache reads and writes free. The guide documents no error codes, rate limits, or size limits.

The backend maps this onto the engine-neutral vocabulary rather than adding a type:

- The question's `NFKInputQuestions` identifier is its `name`, and questions go in sorted identifier
  order, so an unnamed answer is matched by position.
- A noul is sent as a predicate. Its true/false meanings have no field, so they follow the
  instructions as `True means:` / `False means:` lines.
- A score's level descriptions go as labels. A dictionary state is sent as its sorted-key JSON text,
  and `NFKInputMessages` as a `role: content` transcript.
- `NFKDecisionAnswer.answerWithDictionary:` reads `predicate` and the array forms. A refusal names no
  type, so the backend builds it with `refusalForType:raw:` from its question's type.
- No `NFKDecisionType` case was added for a refusal. The InferKitMLX decision models switch over the
  enum, and a new case warns there. `refused` is a flag on the answer instead.
- The Decisions API is a route on the `openai` preset, like `/moderations`, so it has no
  `NFKRemoteAPIStyle` value. `+backendForProvider:apiKey:modelName:` answers for `openai` only, at
  its own base or a re-pointed one.

A standard key got **403** `"Decision API is not enabled for this user."` (`invalid_request_error`)
during the preview (eesel AI, 2026-10-01/02). That body reaches the caller through
`NFKRemoteTransport`'s error. The answer shape is asserted live only by
`-[NFKOpenAIDecisionsBackendTests testALiveEndpointAnswersATypedDecision]`, gated on
`INFERKIT_OPENAI_API_KEY`.

**Gemini's Decisions API (`NFKGeminiDecisionsBackend`).** Released 2026-11-11 with Gemini Decision 1
and marked Beta in its reference. `POST https://generativelanguage.googleapis.com/v1beta/decisions`
with an `x-goog-api-key` header takes `{model, input, questions}` and answers `{answers, usage}`.
The facts come from the guide (`aistudio.google.com/docs/decisions-api`), the reference
(`/api-reference/decisions/create-decision`), and the model page, read 2026-11-18. It is System
One's shape with these differences:

- `input` is a string, one content block, or an array of them, in the Interactions block format:
  `text`, `image`, `audio`, `video`, and `document`, each media block with `data` or `uri` and a
  `mime_type`. A `uri` is a Files API URI or a public or signed HTTPS URL up to 15 MB. Image and
  video blocks take an optional `resolution` (`low`, `medium`, `high`, `ultra_high`, the last for
  images only). An empty input is refused.
- `questions` is a map of 1 to 1,000 questions, keyed by `[A-Za-z0-9_-]+` up to 64 characters.
  Instructions are text only. A `noul`'s criteria are optional and named `true_description` and
  `false_description`. A `choice`'s criteria map 2 to 255 option ids to a description string, the
  empty string for none; whether null is accepted is not stated. A `score`'s criteria are 2 to 255
  non-empty strings, lowest first.
- Every answer carries `confidence`, a `noul` included (`max(noul, 1 - noul)`), and a `noul` falls
  between 0.01 and 0.99. `choice` and `score` answers are System One's, with `probabilities` and
  `legend` as maps.
- `usage` is `total_input_tokens`, `input_tokens_by_modality`, `total_output_tokens` (always 0),
  and `total_tokens`. The reference's type also lists `total_cached_tokens` and
  `total_thought_tokens`, which the backend reads when present.
- Only `gemini-decision-1` is accepted: 262,144 input tokens, $0.10 per million with output free,
  and a free tier. Batch, caching, Flex, Priority, and Vertex AI are not served.
- A limit or key-rule violation answers 400 with a message naming the rule.

The guide and the reference disagree on a safety block, and no live call has settled it. The guide
answers HTTP 400 with `error {code, message}`, the code one of `safety`, `prohibited_content`,
`blocklist`, `image_safety`, or `content_blocked`. The reference answers 200 with
`prompt_feedback.block_reason` and empty `answers`. The backend handles both: the 400 reaches the
caller as the transport's error, and a block reason turns every question into a refused answer of
its own type with the feedback as its `raw`.

The backend maps the request onto the engine-neutral vocabulary:

- `NFKDecisionQuestion`s go under their identifiers with the criteria respelled as above. A
  dictionary question passes through.
- The state is a string, a dictionary sent as sorted-key JSON text, or an array taken as content
  blocks. `NFKInputMessages` become a `role: content` transcript.
- Images, audio, a whole video, PDFs, and `NFKRemoteFile` references follow the text as blocks,
  built by `NFKGeminiContentBlocks`, which the Interactions backend shares. A `resolution` request
  parameter rides on each image and video block.
- The Decisions API is a route beside the `gemini` preset's OpenAI layer, so it has no
  `NFKRemoteAPIStyle` value. `+backendForProvider:apiKey:modelName:` answers for `gemini` only.

OpenRouter lists the model as `google/gemini-decision-1`; how it serves a decision request is not
surveyed. The answer shape is asserted live only by
`-[NFKGeminiDecisionsBackendTests testALiveEndpointAnswersATypedDecision]`, gated on
`INFERKIT_GEMINI_API_KEY`.

**Perplexity (the `perplexity` preset, 2026-10-23).** One key reaches Perplexity's Agent, Decisions,
Search, and Embeddings APIs at `https://api.perplexity.ai`. The preset's style is
`NFKRemoteAPIStylePerplexityAgent`, and `modelPrefixAPIStyles` sends `pplx-decider` and
`perplexity/pplx-decider` names to `NFKRemoteAPIStylePerplexityDecisions`, the one preset with a
prefix route, because the Agent API's model names (`provider/model`) are too many for a table. The
facts come from each API's reference under `docs.perplexity.ai/api-reference/`.

*The Decisions API.* Perplexity serves its decision models at `POST /v1/decisions` with a Bearer
token; an `x-api-key` header answers 401. The request is System One's `{model, state, questions}` and
the answer System One's `{model, answers, usage}`, so the Decisions style builds an
`NFKTypeSafeBackend` at that path (`decisions-post`):
- Models: `pplx-decider-v1.2` (27B, $0.02 per million input tokens) and `pplx-decider-flash-v1.2` (4B,
  $0.01), aliased `pplx-decider-latest` and `pplx-decider-flash-latest`. The `perplexity/`-prefixed
  forms are accepted, and the legacy `pplx-decider-v1.1-27b` and `pplx-decider-v1-27b` route to v1.2.
  Output tokens are free.
- `state` is a string, object, or array; `null` answers 400. `questions` is a map of 1 to 128 named
  questions: `noul` (`criteria {true?, false?}`; instructions or criteria required), `choice`
  (criteria a map of 1 to 255 options), or `score` (criteria an array of 1 to 10 levels, index 0
  lowest). An unknown top-level field answers 400, so a parameter that folds into the body must be
  one the service names.
- Answers: `noul` → `noul`; `choice` → `choice`, `confidence`, `probabilities` (a map by option);
  `score` → `score` (probability-weighted index), `confidence`, `legend` and `probabilities` (maps by
  level index as a string). `NFKDecisionAnswer` reads them as Jev's.
- Images are `{type: image_url, image_url: {url}}` parts holding PNG, JPEG, or WebP data URLs, as array
  items, object values at any depth, or the whole state; an http(s) URL answers 400. At most 8 images
  a question, each at most 2,048 tiles of 32×32 pixels (a larger one times out with 504).
- Limits: under 256K input tokens for the state, its images, and each question; a 32 MiB body (413
  past it); 10 requests a second per organization across both models; 15M (v1.2) and 4M (Flash)
  tokens a minute. Errors: 400, 401, 404 (a wrong path, a trailing slash included), 405, 413, 429 with
  `Retry-After`, and 500, 502, 503, 504, each with an `error {message, type, code?, param?}` body.
- `GET /v1/models` lists the Agent API's models and no decision model, so `NFKRemoteModelCatalog`
  follows that list with the two published models, each entry's `alias` naming its `-latest`
  alias. `GET /v1/models/{id}` answers 404 without a key while `/v1/models` answers 401, so no
  single-model route exists: `modelWithIdentifier:error:` matches a decision model by either name
  without a request and finds any other in the list.
- No preset carries a default model, this one included, so a decision request names its model.
- Decider for Mac runs the Flash model on the device and serves the same API at
  `http://127.0.0.1:8080/v1/decisions`, which is this preset re-pointed with `providerWithBaseURL:`.

Probed 2026-10-23 without a key: `POST /v1/decisions` answers 401 with `{"error": {"type":
"invalid_api_key"}}`, while `/v1/decisionsx` and `/v1/decisions/` answer 404, so the 401 confirms the
path. The answer shape is asserted live only by
`-[NFKTypeSafeBackendTests testALivePerplexityEndpointAnswersATypedDecision]`, gated on
`INFERKIT_PERPLEXITY_API_KEY`.

*The Agent API* (`agent-post`, `agent-get`, `agent-cancel-post`, `agent-files-get`,
`agent-file-content-get`). `POST /v1/agent` takes the Responses API's request with its own fields and
answers the Responses API's reply, so `NFKRemoteResponsesBackend` serves it in
`NFKRemoteResponsesDialectPerplexityAgent`:
- Request: `input` (a string or items: `message` with `input_text`, `input_image {image_url}`,
  `input_file {file_data | file_url, filename}`, up to 30 documents and 50 MiB inline; and the
  function and MCP items), `model` as `provider/model`, or `models` (a fallback chain of 1 to 5), or
  `effort` (`name`, `name@latest`, `name@<version>`, the presets that replaced Sonar), or `profile`.
  Also `instructions`, `language_preference`, `max_output_tokens` (required for `anthropic/*`),
  `max_steps` (1 to 100), `reasoning {effort: minimal|low|medium|high|xhigh|max}`, `response_format
  {type: json_schema, json_schema: {name, schema, description?, strict?}}`, `tools`, `tool_choice`,
  `skills`, `background`, `previous_response_id`, `store`, `stream`, `temperature`, `top_p`.
- The dialect writes `NFKParameterJSONSchema` as that `response_format` (not `text.format`), the
  reasoning effort without `summary`, and `NFKParameterSkills` as `skills` (see "Skills" below).
  `effort`, `models`, `max_steps`, and `language_preference` fold in by name; a request with `effort` and no model is ready, since the endpoint alone
  makes the backend ready.
- Tools by wire shape: `web_search` (filters, `search_type: web|fast`, `max_results` 1 to 50,
  `max_tokens`, `max_tokens_per_page`, `user_location`), `image_search`, `finance_search`,
  `people_search`, `fetch_url` (`max_urls` 1 to 10), `function`, `sandbox`, `mcp` (OpenAI's fields
  plus `authorization`, `headers`, `defer_loading`), and `connector`. `NFKParameterMCPServers` goes
  out as OpenAI's `mcp` tools.
- Reply: `output` items `message` (`output_text` with `url_citation` annotations), `function_call`,
  `mcp_*`, and a result item per built-in tool: `search_results`, `image_search_results`,
  `fetch_url_results`, `finance_results`, `people_search_results`, `sandbox_results {code, stdout,
  stderr, exit_code}`, `tool_search_output`. Those come back under `NFKOutputServerToolResults`, with
  `input` from `queries` / `code` / `urls` and `output` from `results` / `stdout`. `usage` adds
  `input_tokens_details.cache_read_input_tokens`, which is not read, and a `cost` breakdown, whose
  `total_cost` is read as a list price ("What a run cost").
- Streaming is the Responses event set (`response.output_text.delta`, `response.completed`) plus
  `response.reasoning.*` progress events that carry no delta.
- A background job (`background: true`) is polled at `GET /v1/agent/{id}` and cancelled with
  `POST /v1/agent/{id}/cancel` (200 `{response_id, status: cancelling}`, 400 once terminal), both
  derived from the endpoint as on OpenAI. The `background` field's description names
  `GET /v1/responses/{id}`, which also answers 401, but the retrieve reference names `/v1/agent/{id}`.
- A sandbox's files: `GET /v1/agent/{id}/files` lists `{id, object: file, filename, bytes,
  created_at}` and `GET /v1/agent/{id}/files/{file_id}/content` answers the bytes;
  `outputFilesForResponseIdentifier:error:` and `contentsOfOutputFileWithIdentifier:responseIdentifier:error:`
  call them, the list as `NFKRemoteFile`s.

*Embeddings* (`embeddings-post`, `contextualized-embeddings-post`). `POST /v1/embeddings` takes `input`
(a string, or 1 to 512 strings; 32K tokens each, 120,000 in all), `model` (`pplx-embed-v1-0.6b`, 1024
dimensions, or `pplx-embed-v1-4b`, 2560), `dimensions` (Matryoshka, 128 up to the model's size), and
`encoding_format` (`base64_int8`, the default, or `base64_binary`; there is no float). The reply is the
OpenAI envelope with each `embedding` a base64 string. `POST /v1/contextualizedembeddings` takes
`input` as documents of chunks (512 documents, 16,000 chunks, 32K tokens a document, 120,000 in all)
for `pplx-embed-context-v1-0.6b` / `-4b` and answers `data` per document, each with `data` per chunk.
Perplexity's best-practices page reads int8 as signed values compared by cosine (the vectors are not
normalized) and binary as packed bits, least significant bit first, compared by Hamming distance.
`NFKRemoteEmbeddingBackend` decodes a string vector by the request's `encoding_format` (OpenAI's
`base64` as little-endian float32, `base64_binary` as 0/1 per dimension, otherwise int8), serves the
contextualized route through `contextualizedEmbeddingsForDocuments:error:`, and sends a request to a
`pplx-embed-context` model there as a document of one chunk.

*Search* (`search-post`). `POST https://api.perplexity.ai/search`, at the host's root rather than under
`/v1`, takes `query` (a string or a list) and `search_type` (`web`, `fast`, `people`), `max_results`
(default 10; above 20 only for `people`), `max_tokens`, `max_tokens_per_page`, `country`,
`search_language_filter`, `search_domain_filter` (20 each), `search_recency_filter`
(`hour|day|week|month|year`), and the four date filters (`MM/DD/YYYY` in, `YYYY-MM-DD` out). It
answers `{id, server_time, results: [{title, url, snippet, date?, last_updated?}]}` and 422 with a
`detail` list for a bad field. The reference shows no multi-query reply; the quickstart reads one
flat list. `NFKRemoteWebSearch` is a query object like `NFKRemoteReranker`, answering
`NFKWebSearchResult`s and reading a nested list in order as well.

Probed 2026-10-23 without a key: `POST /v1/agent`, `POST /search`, `POST /v1/embeddings`, and
`POST /v1/contextualizedembeddings` answer 401 while `/v1/agentx`, `/searchx`, `/v1/embeddingsx`, and
`/v1/contextualizedembeddingsx` answer 404, which confirms those four. Every path under
`/v1/agent/{id}/` answers 401, a nonexistent one included, so the retrieve, cancel, and file routes are
the references' and are not confirmed by a probe. The live shapes are asserted only by the tests gated on
`INFERKIT_PERPLEXITY_API_KEY`: `testALivePerplexityAgentAnswers`,
`testALivePerplexityEmbeddingIsItsDimensionsLong`, and `testALiveSearchAnswersRankedPages`.

*Files and batches.* The Files API (`/v1/files`, OpenAI's shape) takes `purpose: batch` alone, and
the Batch API (`/v1/batches`) takes Agent API requests at `/v1/responses` alone, one model a batch; both
are in "Batches" below. *Left out.* `POST /generate_auth_token` mints a new
long-lived API key (shown once, with no expiry or scope) and `revoke_auth_token` revokes one, which is
key management, outside the read-only account scope; the Computer analytics are account
administration. Sonar Chat Completions support ended 2026-09-27:
`POST /chat/completions` and `/v1/sonar` still answer 401, synchronous and streamed requests are being
reformulated as Agent API requests, and the migration guide maps Sonar and Sonar Pro to effort
`fast`, Sonar Reasoning Pro to `low`, and Sonar Deep Research to `high`. The Router API (Perplexity's
OpenAI-compatible orchestrator at `https://api.perplexity.ai/router/v1`: chat completions, responses,
messages, and a model list) is a private preview. Its probe does not confirm a path: every path under
`/router/v1`, a nonexistent one included, answers 401.

**Skills (`NFKRemoteSkillStore`, 2026-10-23).** Anthropic and Perplexity keep Agent Skills bundles
(the open format at agentskills.io): one top-level folder holding `SKILL.md`, whose YAML frontmatter
carries `name` and `description` and whose body is the instructions, beside reference files and
scripts the model runs in its sandbox. The model sees each skill's name and description and loads the
rest when it applies. Both read the name and description from the file; the uploads differ:
- Anthropic (the Python SDK v2.3.0's `types/skill*.py` and `resources/skills/`, and the skills
  guide; GA, no beta header): `POST /v1/skills` multipart with `files[]` parts named by their path
  under the folder (or one zip) and an optional `display_name`, answering `{type: skill, id,
  display_name, latest_version_id, source: {type: custom|anthropic|anthropic_example|plugin},
  created_at, updated_at}`. `GET /v1/skills?limit=&page=&source=` pages with `next_page`. `GET`
  and `DELETE /v1/skills/{id}` (a delete takes every version). `POST /v1/skills/{id}/versions` adds a
  whole snapshot (its `SKILL.md` name must match), `GET …/versions` lists `{type: skill_version, id
  (skver_…), name, description, skill_id, created_at}`, and `GET` / `DELETE …/versions/{version}`.
  Frontmatter `name` is at most 64 lowercase letters, digits, and hyphens, without "anthropic" or
  "claude"; `description` at most 1,024 characters; an upload under 30 MB. No bundle download.
- Perplexity (`skills-*` references and the skills guide): `POST /v1/skills` multipart with one zip
  under `file` (201), answering `{skill_id, name, description, revision, latest_revision,
  created_at, updated_at}`. `GET /v1/skills?limit=&page_token=` pages `skills` with
  `next_page_token`; `GET /v1/skills/{id}?revision=`; `PUT /v1/skills/{id}?expected_revision=`
  replaces the bundle and `DELETE /v1/skills/{id}?expected_revision=` (204) removes the skill, both
  409 when the skill moved past that revision; `GET …/revisions` lists `{revision, name, created_at}`;
  `GET …/download?revision=` answers a short-lived `download_url`. No single revision deletes. Limits:
  32 MiB, 100 files, one top-level folder, 500 custom skills a Project (409 past it).

`NFKRemoteSkillStore` speaks both (`NFKRemoteSkillStoreAPIStyleAnthropic` / `…Perplexity`, from
`skillStoreForProvider:apiKey:`), as `NFKRemoteSkill` and `NFKRemoteSkillVersion`. A folder on disk goes
to Anthropic file by file and to Perplexity zipped through `NSFileCoordinatorReadingForUploading`, which
writes the folder at the archive's root. A Perplexity write without an expected revision reads the
skill's latest first, which gives up the concurrency guard. A call a style does not serve (an Anthropic
download, a Perplexity version delete) fails with `kNFKError_InferenceUnsupported`.

A request names skills under `NFKParameterSkills`, a JSON list of `{id, version?, source?}`
(`NFKRemoteSkill.skillReference` writes one); an entry with a `type` is the service's own shape and
passes through, which is how a built-in skill is named. JSON, so a backend that folds unknown
parameters can serialize it. `NFKAnthropicBackend` sends `container: {skills: [{type: anthropic |
custom, skill_id, version: latest}]}` (at most 20 a request) and adds `{type: code_execution_20260521,
name: code_execution}` when the request names no code-execution tool; the files a skill writes come
back as `file_id`s in the code-execution result for `NFKRemoteFileStore`. Perplexity's Agent dialect
sends `skills: [{type: custom, id, version?}]` (at most 16; built-in `office`, `office/docx`,
`office/pdf`, `office/pptx`, `office/xlsx`, and `inline {name, description, instructions}` by wire
shape), and a skill turns on the sandbox. Chat completions, OpenAI's Responses API, and the Gemini
backends send nothing for the key. `NFKAnthropicBackend` passes a tool that carries a `type` (a server
tool such as `{type: web_search_20260209, name: web_search}`, or the caller's own code-execution
version) through as written, beside one that carries an `input_schema`.

Probed 2026-10-23 without a key: `GET /v1/skills` answers 401 on both hosts and `/v1/skillsx` 404.
Every path under a skill id answers 401 on Perplexity, a nonexistent one included, so those are the
references'. The live listing is `-[NFKRemoteSkillStoreTests testALiveStoreListsItsSkills]`, gated on
`INFERKIT_ANTHROPIC_API_KEY` or `INFERKIT_PERPLEXITY_API_KEY`.

**Batches (`NFKRemoteBatch`, 2026-10-23).** Ten presets run many requests as one hosted job, most at a
discount and within a day. The shapes come from each service's reference and its SDK's generated types
(openai-python, groq-python, together-py, anthropic-sdk-python, python-genai, mistralai client-python,
xai-proto, Perplexity's, OpenRouter's, and DashScope's references), read 2026-10-23:
- OpenAI style (openai, groq, modelstudio, perplexity): a JSONL file of `{custom_id, method: POST,
  url, body}` uploaded with `purpose: batch`, `POST /batches {input_file_id, endpoint,
  completion_window: 24h}`, a batch of `{id, status (validating, in_progress, finalizing, completed,
  failed, expired, cancelling, cancelled), request_counts {total, completed, failed}, output_file_id,
  error_file_id}`, Unix-second times, and output lines `{custom_id, response: {status_code,
  request_id, body}, error}` in no order, error lines `{response: null, error: {code, message}}`.
  `GET /batches?after=&limit=`, `POST /batches/{id}/cancel`. OpenAI batches chat, Responses,
  embeddings, completions, moderations, and images (its SDK still lists videos, which answer 404), 50,000 lines and 200 MB a file, at half
  price. Groq batches chat (audio by its guide) over a 24h–7d window and pages by `cursor` /
  `paging.next_cursor`. Model Studio batches chat and embeddings over 24h–336h, 500 MB a file.
  Perplexity batches `/v1/responses` alone: one model on every line, no `models`, no streaming, no
  function or connector tools, `max_output_tokens` for `anthropic/*`; 50,000 lines, 200 MB, 4 MB a
  line, 30-day files, a 48-hour deadline, a 403 under zero data retention, and no discount beyond
  OpenAI models' flex tier.
- Together: `POST /v1/files/upload` with `purpose: batch-api` and `file_name`, lines `{custom_id,
  body}`, `POST /v1/batches {endpoint, input_file_id}` answering `{job, warning}`, a job of `{id,
  status (VALIDATING, IN_PROGRESS, COMPLETED, FAILED, EXPIRED, CANCELLED), progress, output_file_id,
  error_file_id}` with RFC 3339 times and no request counts, and `GET /v1/batches` as a bare array.
- Anthropic: `POST /v1/messages/batches {requests: [{custom_id, params}]}` (100,000 requests or
  256 MB; `custom_id` of `[a-zA-Z0-9_-]{1,64}`), a batch of `{id, processing_status (in_progress,
  canceling, ended), request_counts {processing, succeeded, errored, canceled, expired}, results_url,
  created_at, ended_at, expires_at, cancel_initiated_at}`, results as JSONL from `results_url` with
  the key, `{custom_id, result: {type: succeeded | errored | canceled | expired, message | error}}`,
  in no order. `GET ?after_id=&limit=`, `POST …/cancel`, and `DELETE` once ended. No beta header;
  half price; `stream`, `speed`, `fallbacks`, and `max_tokens: 0` are refused.
- Gemini: `POST /v1beta/models/{model}:batchGenerateContent {batch: {displayName, inputConfig:
  {requests: {requests: [{request, metadata: {key}}]}}}}` (inline under 20 MB; a JSONL file to 2 GB),
  answering an operation `{name: batches/…, metadata: {state (BATCH_STATE_PENDING, RUNNING, SUCCEEDED,
  FAILED, CANCELLED, EXPIRED), batchStats {requestCount, successfulRequestCount, failedRequestCount}
  as int64 strings}, response}`. The guide reads the inlined responses under `response`, the SDK under
  `metadata.output`, so both are read; `{metadata, response | error}` comes in input order, so an entry
  without its key is named by position. A `responsesFile` downloads from
  `/download/v1beta/{file}:download?alt=media`. `GET /v1beta/batches?pageSize=&pageToken=`, `POST
  …:cancel`, `DELETE`. Half price; 48-hour expiry.
- Mistral: `POST /v1/batch/jobs {endpoint, model, requests: [{custom_id, body}] (to 10,000) |
  input_files}`, a job of `{id, status (QUEUED, RUNNING, SUCCESS, FAILED, TIMEOUT_EXCEEDED,
  CANCELLATION_REQUESTED, CANCELLED), total_requests, succeeded_requests, failed_requests,
  output_file, error_file}`, output lines in OpenAI's shape. `GET ?page=&page_size=` with `total`,
  `POST …/cancel`, `DELETE`. Half price; ten endpoints, of which chat and embeddings are reachable here.
- OpenRouter: `POST /api/v1/batches {endpoint, model, requests: [{custom_id, body}]}` (202; every
  other field must precede `requests`, so the body is written with sorted keys), results inline in the
  finished batch in OpenAI's line shape, no cancel, `DELETE` once finished.
- xAI: `POST /v1/batches {name}`, `POST /v1/batches/{id}/requests {batch_requests: [{batch_request_id,
  batch_request: {chat_get_completion | responses: body}}]}` (25 MB a call), a batch of `{batch_id,
  state {num_requests, num_pending, num_success, num_error, num_cancelled}, cancel_time}` with no status
  (pending > 0 runs), `GET /v1/batches/{id}/results?limit=&pagination_token=` of `{batch_request_id,
  batch_result: {response: {…: body}} | {error}}`, and `POST /v1/batches/{id}:cancel`. 20% off listed
  Grok models.
- No batch API: DeepSeek (off-peak pricing instead), and the local runners.

The third round (2026-10-24):
- OpenAI images: `/v1/images/generations` lines carry the generation's JSON body, and `/v1/images/edits`
  lines the JSON edit body the OpenAPI spec (`openai/openai-openapi`, `EditImageBodyJsonParam`)
  documents for GPT image models: `images` (1 to 16 `ImageRefParam`s, each `{image_url}` — a URL or a
  data URL up to 20 MB — or `{file_id}`, never both), `mask` in the same shape, and the generation
  fields. A run still posts an edit as multipart. The batch guide names `gpt-image-2.5-flare` and
  `-sunburst` (and their `2026-09-08` snapshots) for batched generation and editing; `gpt-image-1`
  shut down 2026-10-23. `/v1/videos`, which the SDK's endpoint enum still lists, answers 404 to an
  unauthenticated POST like a nonexistent path, and the guide omits it: no video batch.
- Mistral conversations: a `/v1/conversations` line carries the start body
  `NFKMistralConversationsBackend` sends (see "Mistral's Conversations API" below); a request that
  continues or restarts a conversation names `/v1/conversations/{id}`, which no batch route takes, and
  is refused.

The second round (2026-10-24):
- Gemini file input: past 19 MB of inline JSON the lines `{key, request}` go as a file through the
  resumable upload under the MIME type `jsonl` (the guide's), and `inputConfig: {fileName}`. The
  responses come as `responsesFile`, downloaded from `/download/v1beta/{file}:download?alt=media`, of
  `{key, response | error}` lines; the SDK reads `metadata.output`, the guide `response`, and both are
  read, `metadata.output` first.
- Gemini embeddings: `POST /v1beta/models/{model}:asyncBatchEmbedContent` with the same envelope; each
  request is the `embedContent` body the native embedding style sends (`content`, `outputDimensionality`,
  `taskType`; no `model`, as the SDK sends it), each response `{embedding: {values}}` (a file line adds
  `tokenCount`).
- xAI media: `image_generation` and `image_edit` carry the JSON `/images/generations` and `/images/edits`
  bodies, and answer `{data: [{url | b64_json}]}`; `video_generation` carries a generation or, with
  `video`, an edit, and `video_extension` an extension; a video answers the finished `{video: {url,
  duration}}`, which the video backend downloads as a run does. Media URLs expire after an hour. Which
  key an edit's or an extension's result comes back under is unconfirmed; the first value under
  `response` is read.
- Groq audio: a line names `/v1/audio/transcriptions` or `/translations` and carries the clip as `url`
  (no file part in a batch), while the batch names `/v1/chat/completions`, the only value Groq's
  endpoint takes. Transcription: `whisper-large-v3` and `-turbo`; translation: `whisper-large-v3`.
- Mistral: FIM (`/v1/fim/completions`), OCR, `/v1/moderations` and `/v1/chat/moderations`,
  `/v1/classifications` and `/v1/chat/classifications`, and `/v1/audio/transcriptions` with `file_url`,
  each line the endpoint's JSON body. `/v1/conversations` has no backend here.
- A transcription goes as a JSON body built from the multipart fields a run sends (a repeated name or
  one with `[]` becomes a list, `true` / `false` booleans, a temperature a number), with the clip's URL
  under the style's URL field; a clip without a URL is refused.

`NFKRemoteBatch` takes the requests as custom identifier → `NFKInferenceRequest` and the backend that
would run one: the chat, Messages, Responses, generateContent, embedding, completion, OCR, moderation,
classifier, transcription, image, and video backends. The private seam `NFKRemoteBatchableBackend`
(`NFKRemoteBatchPrivate.h`) answers each backend's unstreamed request, whose URL names the line's route
(the path's ending: Groq's `/openai/v1` and Perplexity's `/agent` map to the routes a batch names;
Gemini's `:generateContent` and `:embedContent`) and whose JSON body is the line's body; a batch whose
requests name two routes is refused. The seam reads a reply into the result a run would answer, so a schema,
tools, and the finish reason read as in a run; `resultsOfBatchWithIdentifier:requests:backend:error:`
takes the submitted requests for that. The lines go in identifier order. A Messages request's
`anthropic-beta` headers ride on the batch. An Anthropic request takes its own `max_tokens` or the
fallback, since a batch never asks the Models API. Embeddings batch text through the OpenAI style alone.
`NFKRemoteBatchRecord` maps every status onto `NFKRemoteBatchStatus`, and `NFKRemoteBatchResult` carries a
failed line's status mapped as `NFKRemoteTransport` maps a response (a 400 is
`kNFKError_InferenceRefused`). `NFKRemoteFileStore` gained perplexity and modelstudio, purpose `batch`.

Probed 2026-10-23 without a key, each beside a nonexistent sibling: OpenAI, Groq, Together,
Perplexity, xAI, and OpenRouter `/batches` and Anthropic `/v1/messages/batches` answer 401 beside a
404, and Gemini's routes 403 beside a 404. Every path under Together's and Perplexity's `/batches/`
and under Mistral's `/v1/batch` answers 401, a nonexistent one included, so those are the
references'. DashScope's paths are confirmed only by OPTIONS (200 beside a 404). Unconfirmed: Groq's audio batch
endpoint values, Together's and Mistral's error-line shapes, the exact place of Gemini's inlined
responses (both are read), and xAI's single-result route. The live listing is
`-[NFKRemoteBatchTests testALiveListingAnswers]`, gated on `INFERKIT_OPENAI_API_KEY`,
`INFERKIT_ANTHROPIC_API_KEY`, or `INFERKIT_PERPLEXITY_API_KEY`.

**Mistral's Conversations API (`NFKMistralConversationsBackend`, 2026-10-24).** The shapes come from the
mistralai client-python SDK (`docs/models/conversation*.md`, `*entry.md`, `*event.md`, the tool models,
`docs/sdks/conversations/README.md`), which is generated from Mistral's OpenAPI spec.
- `POST /v1/conversations {inputs, model | agent_id (+ agent_version), instructions, tools,
  completion_args, guardrails, store, handoff_execution, name, description, metadata, stream}`;
  `inputs` is a string or a list of entries.
- Entries carry `{object: entry, type, id, created_at, completed_at}` and: `message.input {role:
  user | assistant, content, prefix}`, `message.output {role: assistant, content, model, agent_id}`,
  `function.call {tool_call_id, name, arguments (a string or an object), confirmation_status}`,
  `function.result {tool_call_id, result}`, `tool.execution {name, arguments, info}`, `agent.handoff
  {previous_agent_id/name, next_agent_id/name}`. Every kind is also an input, so a turn's outputs
  replay verbatim.
- Content is a string or chunks: `text`, `image_url`, `document_url`, `thinking {thinking: [text
  chunks]}`, `tool_reference {tool, title, url, favicon, description}`, `tool_file {tool, file_id,
  file_name, file_type}`.
- Tools: `function {function}`, `web_search`, `web_search_premium`, `code_interpreter`,
  `image_generation`, `document_library {library_ids}`, `connector {connector_id, authorization}`,
  each with an optional `tool_configuration`.
- `completion_args`: `stop, presence_penalty, frequency_penalty, temperature, top_p, max_tokens,
  random_seed, prediction, response_format, tool_choice, reasoning_effort`.
- The reply `{object: conversation.response, conversation_id, outputs, usage {prompt_tokens,
  completion_tokens, total_tokens, connector_tokens, connectors}, guardrails}`.
- `POST /v1/conversations/{id}` appends `{inputs, store, handoff_execution, completion_args,
  tool_confirmations}`, so the model, instructions, and tools stay as they began;
  `POST …/{id}/restart` adds `from_entry_id`, `guardrails`, `metadata`, `agent_version`;
  `GET /v1/conversations`, `GET` and `DELETE …/{id}`, `GET …/{id}/history` (`entries`), and
  `GET …/{id}/messages`.
- The stream (`stream: true`, server-sent events): `conversation.response.started {conversation_id}`,
  `message.output.delta {content}`, `function.call.delta {tool_call_id, name, arguments}` in pieces,
  `tool.execution.started / delta / done {name, info}`, `agent.handoff.started / done`,
  `conversation.response.done {usage}`, and `conversation.response.error {message, code}`.

The backend maps the contract onto it: a lone prompt goes as a string, and messages as entries (the
system turn → `instructions`, a tool answer → `function.result`, a turn this endpoint wrote → its own
entries under `NFKProviderTurnFormatMistralConversations`, another assistant turn's calls →
`function.call`), images as `image_url` chunks on the last user turn. The sampling keys, the limit, the
stop sequences, the seed (`random_seed`), the effort (light, moderate, deep → low, medium, high), and a
schema (`response_format: json_schema`) go under `completion_args`. `NFKParameterPreviousResponseIdentifier`
continues a conversation, a `from_entry_id` parameter restarts it. The reply's `tool_reference` chunks
are citations, `tool.execution` and `agent.handoff` entries and `tool_file` chunks server tool
results, and an image-generation file downloads from `GET /v1/files/{id}/content` into
`NFKOutputImage` (`downloadsImages`). A function call sets the finish reason to `tool_calls`. Saved
agents run by `agentIdentifier`; creating them (`/v1/agents`) is agent management, outside the scope.

`POST /v1/conversations` answers 401 without a key and `/v1/conversationsx` 404 (probed 2026-10-24).
The answer shape is asserted live only by
`-[NFKMistralConversationsBackendTests testALiveConversationAnswers]`, gated on `INFERKIT_MISTRAL_API_KEY`.

**Gemini's voice library (`NFKGeminiVoiceLibrary`).** The Voices API shipped on 2026-09-22 beside the
Gemini 3.8 Flash TTS models. The field names come from the google-genai Python SDK's generated types
(`google/genai/_gaos/types/voices/`, v2.29.0), because the guides
(`ai.google.dev/gemini-api/docs/voice-design`, `voice-replication`, `speech-generation#voice-library`)
show requests but no response bodies. Shape, under `https://generativelanguage.googleapis.com/v1beta`,
with `x-goog-api-key`:

- `GET /voices` reads the filters `language_code`, `region_code`, `accent`, `gender`, `pitch`,
  `persona`, `context`, `type` (prebuilt, prompted, replicated), `search`, and `page_size` (default 50,
  at most 1000), plus `page_token`. A repeated filter matches as alternatives, and different filters
  must all match. It answers `{voices, next_page_token}`, custom voices first.
- `GET /voices/{id}` and `DELETE /voices/{id}`. The delete answers `{}`.
- `POST /voices` takes `{store, voice}`. `voice` carries `type`, `model` (optional; the latest
  voice-design model otherwise), `display_name`, the discovery fields, and either `prompted: {input}`
  or `replicated: {source_audio, consent_audio}`, each `{mime_type, data}` with data in base64.
- Remixing (2026-11-04, `aistudio.google.com/docs/voice-remixing`) is the same create call with
  `prompted: {base_voice, input}`. `base_voice` is a prebuilt name, a catalog id from a listing, or a
  stored prompted `voice_…` id, and `input` describes changes relative to it. The reply is a new stored
  voice with its own id and `sample_audio`; `prompted.base_voice` comes back on create, get, and list.
  The base is unchanged, and using a voice as a base resets its one-year expiry. Remixing needs a
  paid-tier project. The guide limits bases to prebuilt, catalog, and prompted voices; the create
  reference also names replicated ones. The library sends the identifier unchanged.
- A reply voice carries `id` (stored) or `key` (`voicekey_…`, replicated with `store: false`), plus
  `sample_audio` (a WAV preview on create and get, not in a listing), `expire_time`, and `usage`.

Rules from the SDK docstrings: `store` defaults to false, and a prompted voice requires it true, so
`designVoiceWithDescription:` always stores. A stored voice expires a year after its last use, a key
after seven days. A project holds 200 stored voices, and going over answers `RESOURCE_EXHAUSTED` (429,
retried by the transport). The consent clip is the same adult reading Google's per-locale consent
statement, and the source clip is 10 to 30 seconds. Both are recommended as 24 kHz mono 16-bit WAV.

The library reads a clip's type from a file's extension or from the bytes' signature (`RIFF`, `fLaC`,
`ID3` or an MPEG frame sync). Anything else is refused before sending, because the service needs the
type named. The voice identifier is the id, or the key when there is no id. That string goes into
the Interactions backend's `speech_config[].voice` unchanged; a custom voice works in a
single-speaker reply only.

`speech_config` is typed in the SDK (`_gaos/types/interactions/generationconfig.py`, v2.29.0) as a list
of `{voice, speaker?, language?}` or the object `{speakers: [...]}` (`speakerconfig.py`). The speech
guide's multi-speaker example uses the object, with an optional `mode: conversational` that the SDK
type omits. So a `speakers` array parameter goes out as `{speakers}` without `mode`, and a
`speakers` dictionary passes through, which is how a caller sends `mode`. Neither form has been
checked against a live call. The live test (`testALiveListingNamesThePrebuiltVoices`) is
gated on `INFERKIT_GEMINI_API_KEY`.

**OpenCode gateways (`opencode`, `opencode-go`, 2026-10-13; refreshed 2026-12-23).** OpenCode runs
two inference gateways behind one console key: Zen (pay-as-you-go) and Go (subscription). The docs now
live at `opencode.ai/docs/console/models` and `opencode.ai/docs/console/go` (Markdown twins at
`<page>.md`; `docs/zen` and `docs/go` redirect there), with the base URLs in
`docs/console/harnesses.md` ("Base URLs").

- The documented bases are `https://opencode.ai/inference` (Zen) and `https://opencode.ai/inference/go`
  (Go), each followed by the maker's path: `/openai/v1/responses`, `/openai/v1/chat/completions`,
  `/anthropic/v1/messages`, `/google/v1beta/models/<model>:generateContent`, and
  `/systemone/v1/systemone`. The presets keep the earlier `…/inference/v1` and `…/inference/go/v1`
  bases with the maker's last path segment: on 2026-11-20 every such path answered an unauthenticated
  request the way its documented twin did (`AuthError` on Zen, the Gemini-shaped 401 on
  generateContent), and an unknown path answered with an empty body. The model list stays at
  `https://opencode.ai/inference/v1/models`.
- "Every API serves every paid and Go text model": the gateway sends a request to the model's own
  endpoint when it speaks that API and translates it otherwise. The presets still route each model to
  its own API, which needs no translation. Free chat models answer only OpenCode's own client.
- `GET /models` now carries each model's `type` (`chat`, `decision`, `embedding`, `image`,
  `realtime`), an `api` object keyed by API (`responses`, `chat-completions`, `messages`,
  `generate-content`, `interactions`, `systemone`, `embeddings`, `images`, `live`) with each
  `base_url` and tool capabilities, and `recommended_api`. The tables in `openCodeZen` / `openCodeGo`
  follow `recommended_api`, which matched the docs table on every model both listed, except that
  OpenCode recommends Interactions for the Gemini models and also serves them on generateContent,
  which the presets use. `NFKRemoteModel` reads the ids only.
- The tables differ between the gateways for the same name: `qwen3.8-max` is chat on Zen and
  Messages on Go, and `minimax-m3` likewise. Model-family prefixes do not predict a route.
- Changes in the 2026-11-20 refresh. Zen added `gpt-6.2-astra`, `gpt-6.2-sol`, `muse-ember-1.0`,
  `muse-wonder-1.0` (Responses), `claude-fable-5-2` (Messages), `gpt-6-luna-decision` and
  `gemini-decision-1` (System One, the request Jev takes; images, audio, video, and PDFs ride in
  `state` as chat-style parts), and `gemini-4-argon` / `-carbon` / `-hydrogen` / `-neon`. Zen dropped
  `gemini-3-flash`, `gemini-3.1-pro`, `qwen3.7-max`, `qwen3.7-plus`, and the two
  `muse-spark-*-contributor-free` names. Go added `qwen4-max` (Messages) and `gemini-4-argon`
  (generateContent) and dropped `grok-4.6` and `minimax-m2.7`. A dropped name falls back to chat
  completions.
- Zen also lists 12 embedding, seven image, 11 video, seven transcription, six speech, and two realtime
  models, and Go lists three embedding models (2026-12-23). The per-capability factories other than
  `NFKRemoteResponsesBackend` and `NFKGeminiGenerateContentBackend` still return nil for both presets.
- Go refuses a text request without an `x-opencode-session` header: every text route answers
  `{"type":"error","error":{"type":"MissingSessionID",…}}` before it reads the key (probed
  2026-11-20). Any value passes that check (`abc`, `x y`, and `ses_` plus hex were all taken). The
  docs ask for a stable session id per conversation, which Go and Zen use for routing and prompt
  caching; Zen does not require it. The docs say decision and embedding requests need no session id
  on Go, and a System One request without one answered the missing-key error in place of
  `MissingSessionID` (2026-12-23). The preset sends the header on System One too.
- Both presets name the header in `sessionHeaderName`, and every factory copies it to the backend's
  `sessionHeaderName` (chat, Responses, Messages, generateContent, System One; 2026-11-20). The value
  is `ses_` and 32 hex digits of a SHA-256 digest, so neither the caller's key nor its text leaves
  the machine:
  - `NFKParameterConversationKey` → a digest of the key
  - no key, `NFKInputMessages` with a user message → a digest of the messages through the first user
    message, which stays the same as the conversation grows
  - neither (a bare prompt, or messages that are not JSON) → an identifier the backend instance keeps
  - a follow-up request (a Responses poll or cancel, the Messages route's model lookup) → the
    backend's own identifier
- The docs also ask a client to send its own user agent rather than a library's. The backends send
  `NSURLSession`'s default, which names the host app.
- Gemini models use `@ai-sdk/google`, which posts to `{base}/models/{id}:generateContent` with an
  `x-goog-api-key` header. The factory builds an `NFKGeminiGenerateContentBackend` on `{base}/models`.
  Whether OpenCode takes the key in that header is unknown without a key.
- Authentication: the docs show a Bearer token for chat and System One. `NFKAnthropicBackend` sends
  `x-api-key` on the Messages route, which is what `@ai-sdk/anthropic` sends. No request has been
  made with a key; `testOpenCodeAnswersOnEachRoutedProtocol` (gated on `INFERKIT_OPENCODE_API_KEY`)
  lists both gateways and asks one free model per text protocol on Zen. Free models now answer only
  OpenCode's own client, so that test needs a paid model before it can pass.
- Changes in the 2026-12-23 refresh:
  - Zen added `gpt-6.3-astra`, `muse-ember-1.1`, `muse-ember-1.1-free` (Responses), `claude-opus-5-6`,
    `claude-sonnet-5-6` (Messages), `jev-1.14`, `jev-1.16`, `gemini-decision-2` (System One), and
    `gemini-helium` (generateContent). `gemini-decision-2` has no row in the docs table; the list's
    `recommended_api` and its only `api` entry are both `systemone`.
  - Zen dropped `claude-sonnet-4-5` (deprecated 2026-12-07) and `gpt-5-nano`. The docs table still
    lists `gpt-5-nano`, but the model list leaves it out and the gateway answers "Model is
    unavailable" for both names.
  - Go added `muse-ember-1.1`, `subq-savant-1.4`, `subq-savant-1.5` (Responses), and `jev-1.14`,
    `jev-1.16`, `gemini-decision-1`, `gemini-decision-2`, `gpt-6-luna-decision` (System One). Go
    dropped the two `muse-spark-*-contributor` names.
  - Go's `glm-5.4`, `minimax-m4`, `step-5`, `longcat-2.5`, `kimi-k3.2-flash`, and `beam-contributor`
    are on chat completions and need no entry. `minimax-m4` is also served on Messages; the list
    recommends chat.
  - Go's docs page no longer carries a route table. It links to `opencode.ai/console/go#api`, whose
    served HTML names the models without their paths, so Go's routes come from `GET /models` alone.
- The presets keep the `…/inference/v1` and `…/inference/go/v1` bases (decided 2026-12-23). The docs
  name only the per-API paths for inference, and keep `/inference/v1` for the model list and batches.
  - The five routes the presets use, on both gateways, gave a request without a key the same status
    and body on the short path as on the documented one. An unknown path gives a 404.
  - One base covers every route and the model list, and `providerWithBaseURL:` moves them together.
    The documented paths need a base per protocol, which `NFKRemoteProvider` does not model.
  - None of the pages read (models, go, harnesses, and the API overview, inference, and model-list
    pages) announces an end for the short paths. A 404 from one is the signal to move.
- Refreshing the tables: read `GET /models` on both gateways (`recommended_api` per id) and Zen's docs
  table, and update `openCodeZen` / `openCodeGo` in `NFKRemoteProvider.m` with the date. Remove a name
  the list no longer carries, probe the short paths against the documented ones, and update the route
  tests. A caller reaches a newer model before a release through
  `providerWithAPIStyle:forModelName:`.

**Meta's Model API (the `meta` preset, 2026-11-18).** Meta serves the Muse models at
`https://api.meta.ai/v1` with a Bearer key (`LLM_{id}_{secret}`). The facts come from the docs at
`dev.meta.ai/docs/` read 2026-11-18 (every page has a Markdown twin at `<page>.md`, indexed by
`dev.meta.ai/llms.txt`) and from unauthenticated probes. No request has been made with a key, so
every reply shape is the documented one.

*Models.* `muse-wonder-1.0` (preview), `muse-spark-1.3`, `-1.2`, `-1.1`, the `-contributor` variants
of 1.3 and 1.2, and `muse-ember-1.0` (released the week of 2026-11-09) take text, image, video,
audio, and PDF input and write text, with a 1,048,576-token context, on Responses, chat completions,
and Messages. Ember's output limit is 524,288 tokens; the others' is not stated. `muse-image-1.0`
writes images, `muse-voice-transcribe-1.0` transcribes, and `sam-3.1` answers on Responses only.
`muse-video-2.0` and `muse-image-2.0` were announced 2026-12-16 (the newsroom post, the `muse-video`,
`muse-image`, `models`, and `pricing-rate-limits` pages, and the videos and images API reference,
read 2026-12-18); neither page labels them a preview.
`GET /v1/models` lists `{id, object, created, owned_by}` newest first, which the catalog reads.

*What the preset reaches.*
- Chat completions (`NFKRemoteBackend`, the preset's style). The route answers 400 to `stop`, so
  `NFKRemoteModelRefusesStopSequences` covers the `muse-` prefix and the backend applies the stops
  to the reply. `max_completion_tokens` is the documented limit and `max_tokens` a deprecated alias,
  so the backend's `max_tokens` is accepted. Also 400: `n` above 1, `logit_bias`, `logprobs: true`,
  `modalities`, a `tool_choice` other than `auto`, and `reasoning_effort: none`. The reasoning text
  (`reasoning_content`) is redacted to empty for an external key; only the token count is reported.
  Content parts are OpenAI's (`image_url`, `input_audio`, `file`) plus `video_url {url, fps}`.
- Responses (`NFKRemoteResponsesBackend`, `POST /v1/responses`). OpenAI's request and reply, with
  these differences: `tool_choice` is `auto` only, `truncation: auto` answers 400, `reasoning.effort`
  takes `minimal` to `max` and refuses `none`, the stream adds a `keepalive` event, and assistant
  text replayed before a `function_call` must carry `phase: "commentary"`. The backend replays an
  assistant turn's own output items, so the phase goes back when the service wrote it; a tool
  conversation is unverified live. `store` defaults to true on this route.
- Messages (`NFKAnthropicBackend`, `POST /v1/messages`), a stateless adapter over Responses.
  `+[NFKAnthropicBackend backendForProvider:apiKey:modelName:]` builds it for the preset, and so
  does `NFKRemoteProvider`'s factory for a model routed there with
  `providerWithAPIStyle:forModelName:`. The key goes as a Bearer token
  (`authorizesWithBearerToken`), which is the documented header: the reference's header table
  also lists `x-api-key`, while the agent guides say to avoid the variable that sends it, and
  `x-api-key` alone is unconfirmed without a key. `anthropic-version` is optional and sent. A
  `muse-` model follows the route's rules: `stop_sequences`, `top_k`, `container`,
  `inference_geo`, an unknown top-level field, `thinking: {type: disabled}`, and a named
  `tool_choice` answer 400. The backend keeps `stop_sequences` and `top_k` off the wire, applies
  the stop sequences to the reply, sends `temperature` and `top_p` beside an effort (the route
  takes both), and asks for a schema through `output_config.format`. An effort is
  `thinking: {type: adaptive, display: summarized}` with `output_config.effort` (`low` to
  `max`); a budget is accepted by the route and not translated, and the backend refuses a
  numeric effort. A reply opens with a `redacted_thinking` block, which carries no reasoning
  text and goes back with the turn; a replayed thinking `signature` is accepted and ignored.
  Usage adds `output_tokens_details.thinking_tokens`, read into
  `NFKUsageReasoningTokens`. `GET /v1/models/{id}` states no output limit, so a run that names no
  limit sends 1024; set `maxTokens`. Skills and MCP servers pass through as `container` and
  `mcp_servers`, which the route refuses. `NFKInputVideo` goes whole as the route's `video` block
  (`{type: video, source: {type: base64, media_type, data}}`), which the route reads with its
  soundtrack, unless the request names `NFKParameterVideoFrameCount`, which asks for sampled
  frames. An `NFKRemoteFile` of a video type under `NFKInputDocument` is a `video` block with a
  `file` source that names the upload. The block's `fps` is not sent.
- Token count on the Messages route (`POST /v1/messages/count_tokens`,
  `-[NFKAnthropicBackend tokenCountForRequest:error:]`). The body is the run's, reduced to the
  fields the route names, and the reply is `{input_tokens}`. `NFKRemoteTokenCounter` reaches the
  Responses count only.
- Files (`NFKRemoteFileStore`, OpenAI style, `/v1/files`). The purpose is `user_data` or `batch`;
  any other answers 400, so the default is `user_data`. A file is at most 1 GiB.
- Speech to text (`NFKRemoteTranscriptionAPIStyleMeta`, `POST /v1/asr/transcribe`). The body is
  multipart with two parts: `request`, a JSON object, and `audio`. The request part carries `model`
  and `audioEncoding` (both required; `WAV` is the only encoding: RIFF/WAVE mono 16-bit PCM at 16 or
  24 kHz), and optionally `mode` (`PUSH_TO_TALK` by default, `ENDPOINTING`, `DIARIZATION`),
  `keywords`, `languageBias` (language names such as `English`), `partialMode`, and
  `emitAudioProgress`. The reply is `{sessionId, transcript, audioDurationMs, turns}`, each turn
  `{turnId, startMs, endMs, transcript, speaker}`, with `turns` empty in push-to-talk and `speaker`
  present only when diarizing. The style maps the contract keys onto the request part, sends any
  other parameter as a field of it, and reads the turns into `NFKOutputSegments`. Limits: 10
  minutes and 32 MB a request. The backend sends the audio as it is given, so a clip in another
  container answers 400.

- Realtime speech to text (`NFKRealtimeAPIStyleMetaTranscription`, `wss://api.meta.ai/v1/asr/realtime`).
  The request carries no `Authorization` header and no query of the session's own; a `sessionId`
  query on `endpointURL` is kept. `connect` sends the handshake as the first text frame:
  `{authorization: {accessToken: "Bearer <key>"}, audioEncoding, model}`. `audioEncoding` is
  `PCM_<inputSampleRate / 1000>KHZ`, so 24000 (the style's default) gives `PCM_24KHZ` and 16000 gives
  `PCM_16KHZ`; another rate reaches the service and is refused. `language` becomes
  `languageBias: [language]`, a language name such as `English`. `extraConfiguration` merges at the
  frame's top level: `mode`, `partialMode`, `keywords`, `emitAudioProgress`, or a `languageBias` array.
  - The acknowledgement `{sessionId}` is the one frame with no `type`. `appendAudio:` before it holds
    the audio; the acknowledgement sends the held frames in order as binary frames of 16-bit
    little-endian mono PCM, then `endStream` when `finishInput` ran early. `connect` and `close`
    clear the hold. The flush is one burst, the length of the handshake wait.
  - `finishInput` sends `{type: endStream}`. `commitAudio` and `sendText:` send nothing: the service
    has no per-turn commit and takes no other text frame.
  - Receiving: `transcript` is `NFKRealtimeTextKindInputTranscript`, passed as sent (`CUMULATIVE`
    replaces the previous partial, `DELTA` appends). With no `mode` or `PUSH_TO_TALK`, a `transcript`
    with `final: true` is `NFKRealtimeTextKindInputTranscriptFinal` and ends the turn. With any other
    `mode`, every `transcript` is interim and `speechComplete` is the final text and ends the turn.
    `error` reports its `message`. `speechStart`, `speechEnd`, `speaker`, `audioProgress`, the
    acknowledgement, and unknown types reach `eventHandler` alone.
  - The session does not pace the audio, pad silence, or reconnect before the 60-minute limit. The
    service asks for audio near real time, at most 5 seconds ahead. Close codes: 1000 normal, 1008
    invalid request or pacing, 1011 internal, 1013 rate limited.
  - Closing (`NFKRealtimeWebSocket`, every style, 2026-11-18). A close frame from the service fails
    the pending receive with `NSPOSIXErrorDomain 57` whatever its code. The socket reads the task's
    `closeCode`: 1000 reports no error, another code reports `kNFKError_InferenceBackendFailure`
    naming the code and reason, and no close frame passes the receive error through. Foundation
    reports 1013 as 1005 with no reason (measured against a local stub).
- Images (`NFKRemoteImageAPIStyleMeta`, `POST /v1/images/generations` and `/v1/images/edits`, both
  JSON, `muse-image-1.0`). The style sends `prompt`, `model`, `n`, `size` from the width and height,
  and `output_format`; any other parameter goes by name (`reasoning_strength`, `tool_enablement`,
  `temperature`, `user`, `response_format`). An unknown top-level field answers 400, so the contract
  keys with no field are not sent: seed, steps, guidance scale, aspect ratio, resolution, and the
  negative prompt. `size` sets the aspect ratio only. An edit sends its sources as `images[]` of
  `{image_url}` PNG data URLs. The multipart form is not used: its schema has no `output_format`,
  and `mask`, `input_fidelity`, and `partial_images` answer 400 there. A mask fails before the call.
  The reply is `{created, data[{b64_json | url}], output_format, background, usage}`; `b64_json` and
  WebP are the defaults, and ImageIO decodes WebP, so the style asks for no other format. `streams`
  sends `stream: true` without `partial_images` and reads the `image_generation.completed` and
  `image_edit.completed` events, by the `type` in the data or the name on the `event:` line.
  `usage` is not read into `NFKOutputUsage`.
  - `muse-image-2.0` (2026-12-16) takes the same endpoints with `size` as an exact `WxH` (aspect 1:4 to
    4:1, 262,144 to 4,608,000 pixels; an out-of-range size answers 400 naming the nearest) or `auto`,
    `n` 1 to 10, and 1 to 10 input images named `@Image1` onward in the prompt. It answers 400 to
    `stream: true`, any `temperature`, `tool_enablement: true`, and `response_format: url`, so a caller
    leaves `streams` off for it; the style passes what it is given. It has no Responses or chat route,
    no mask, and no `reasoning_strength`. $0.01 an image, the Muse Image 1 rate. It is covered by zero
    data retention.
- Video (`NFKRemoteVideoAPIStyleMeta`, `muse-video-2.0`, 2026-12-18). `POST /v1/videos` takes JSON
  only (the OpenAI SDK's multipart form is refused); `GET /v1/videos/{id}` polls; `GET
  /v1/videos/{id}/content` downloads the MP4 (H.264 at 24 fps with an AAC track); `GET /v1/videos`
  lists newest first. No delete, no webhook, and no stream are documented. The job reports `status`
  `queued`, `in_progress`, `completed`, or `failed`, `progress` 0 until the end and then 100, `seconds`
  as a string, `size`, and `error {code, message, retryable, block_reasons}`; a render takes one to four
  minutes and the docs say to poll every 10 to 20 s. A finished clip is kept 30 days.
  - Fields: `model`, `prompt` (up to 32,000 characters; media are named `@Image1`, `@Video1`,
    `@Audio1`), `duration` (whole seconds 4 to 30, default 10, or `auto`), `resolution` (`720p` only),
    `ratio` (`16:9`, `4:3`, `1:1`, `3:4`, `9:16`, `21:9`, or `auto`; at 720p these are 1280x720,
    960x720, 720x720, 720x960, 720x1280, and 1680x720), `reference_images` (up to 20, each `image_url`
    or `file_id`), `reference_videos` (up to 5, each `video_url`, `file_id`, or `video_id`; 24 fps, at
    least 4 s), `reference_audios` (up to 5), `previous_video` (one clip to continue from its last
    frame), `moderation` (`low` or `auto`), and `safety_identifier`. A URL field also takes a base64
    `data:` URL. No seed, sample count, audio switch, last frame, or negative prompt is documented.
  - The style sends `model`, `prompt`, `duration`, `resolution` (named, or the size's short side), and
    `ratio` (named, or the size reduced; 1680x720 reduces to 7:3 and goes as `21:9`). `NFKInputImage`
    leads `reference_images`, followed by `NFKInputImages`, each a PNG data URL. An extension sends the
    source as `previous_video` and an edit as the one `reference_videos` entry: `{video_id}` for
    `NFKParameterSourceVideoIdentifier`, otherwise `{video_url}` with a hosted clip's URL or a local
    file inline. An edit or extension with neither fails before the submit. Other parameters go by
    name. The clip is fetched from `/content` with the key; the job's `data.url` is not read.
  - $0.08 a second generated and $0.08 a second of input video; reference images and the audio track
    are included. Not covered by zero data retention. No rate limit is listed for it.

- The streamed transcript (`streams` on `NFKRemoteTranscriptionAPIStyleMeta`). `Accept:
  text/event-stream` on the same request returns `ServerMessage` events; the request part has no
  stream field. Each event is an `event: <type>` line and a `data:` line whose JSON carries the same
  `type`, so the backend reads the type from the data and takes the event line's name only for an
  object without one. The stream has no `[DONE]` and no summary event: it ends after the last event,
  and the job finishes when the stream closes.
  - `transcript {transcript, final, audioProcessedMs}` sets the open turn's partial. Under
    `partialMode: CUMULATIVE` (the default) it replaces the partial; under `DELTA`, read from the
    request's `partialMode` parameter, it is appended, and a `final: true` event carries the complete
    text in both. Partials carry no `turnId`; they belong to the turn the latest `speechStart` opened.
  - `speechStart {turnId, audioProcessedMs}` opens a turn and gives its `startMs`; `speechEnd` gives
    its `endMs`; `speechComplete {turnId, transcript}` gives its finished text, found by `turnId`
    because a later turn can open before an earlier one completes; `speaker {label}` labels the open
    turn. `audioProgress` and unknown types are ignored.
  - Push to talk sends no turn events: the transcript is the last `transcript` event's text and
    `turns` is empty. In the turn modes the transcript is the turns' texts in arrival order joined
    by a space, a turn without `speechComplete` contributing its last partial.
  - The result goes through the buffered reader: `NFKOutputStructured` is `{transcript, turns}` with
    each turn `{turnId, startMs, endMs, transcript, speaker}`, without `sessionId` and
    `audioDurationMs`, which the stream does not carry. A turn missing either time is left out of
    `NFKOutputSegments`.
  - A terminal `error {message, sessionId, errorType, errorCode, errorParam}` under HTTP 200 fails
    the job with `message`; later events are not read. `errorType` `invalid_request_error` →
    `kNFKError_InferenceRefused`, `rate_limit_error` → `kNFKError_InferenceRateLimited`, anything
    else → `kNFKError_InferenceBackendFailure`. The event's JSON rides under `NFKRemoteErrorBodyKey`,
    which is where the `sessionId` is.
  - The backend leaves `emitAudioProgress` at the service's default, so progress events keep an
    idle connection inside the request timeout.
  - Unstated in the docs: that a turn's times equal the `audioProcessedMs` of its `speechStart` and
    `speechEnd`, which turn a `speaker` event labels when turns overlap, and whether push to talk
    emits turn events on the stream.
- Token counts (`NFKRemoteTokenCounter`, `NFKRemoteTokenCounterAPIStyleResponses`, `POST
  /v1/responses/input_tokens`). The body is the one `NFKRemoteResponsesBackend` sends for a blocking
  run of the same request, built through `-[NFKRemoteResponsesBackend inputTokensBodyForRequest:error:]`
  (private, `NFKRemoteResponsesBackendPrivate.h`) on a backend pointed at the counter's endpoint less
  `input_tokens`: `model`, `input`, `instructions`, `tools`, `text`, `reasoning`, `max_output_tokens`,
  `previous_response_id`, the prompt-cache fields, and any unmapped parameter. Every field the backend
  writes is in Meta's `TokenCountsBody` except `prompt_cache_options`. The reply is `{object:
  "response.input_tokens", input_tokens}`. The count includes the history `previous_response_id`
  resolves and the server's prompt scaffolding. `tokenIdentifiersForText:` answers
  `kNFKError_InferenceUnsupported`. `/v1/messages/count_tokens` is not used. The style is not wired
  to another preset: `openai` still returns nil.

*Not built.*
- `sam-3.1`'s boxes and masks, which come back as text on Responses.

*Errors and probes.* The body is `{error: {message, type, param, code}}`; the transcription route
adds `sessionId` beside it. 429, 500, and 503 are retried, 503 with `Retry-After: 60`; a
non-streaming request can end in 504. The gateway authenticates before it routes, so an
unauthenticated POST to a nonsense path under `/v1` answers 401 like a real one, and the house
probe rule does not apply. A real route answers with an `x-request-id` header and a nonsense path
without one. By that signal `/v1/batches` and `/v1/videos` are registered and undocumented, and
`/v1/embeddings`, `/v1/audio/transcriptions`, `/v1/audio/speech`, and `/v1/moderations` are not
registered. The docs contradict themselves in three places: the chat token limit's name, the
default of a function tool's `strict`, and whether a Responses reasoning summary is returned.

**Alibaba Model Studio (`modelstudio`, 2026-10-21).** Alibaba's DashScope service, added for the
Qwen-Audio TTS models. Read from the official docs pages of 2026-10-21 (`alibabacloud.com/help/en/model-studio/`:
`regions`, `compatibility-of-openai-with-dashscope`, `qwen-audio-tts-http-api`, `qwen-audio-tts-voice-list`)
and the dashscope Python SDK (`dashscope/audio/http_tts/http_speech_synthesizer.py`). No request has
been made with a key.

- Base: `https://dashscope-intl.aliyuncs.com/compatible-mode/v1` (Singapore, `ap-southeast-1`). A key is
  bound to its region and answers 401 `invalid_api_key` elsewhere. Beijing is `dashscope.aliyuncs.com`,
  Hong Kong `cn-hongkong.dashscope.aliyuncs.com`. Frankfurt, Tokyo, and Virginia have only the workspace
  domain `{WorkspaceId}.{region}.maas.aliyuncs.com`, which the docs recommend everywhere; the regions
  page says the DashScope domains get no new features after 2026-09-30. `dashscope-us.aliyuncs.com`
  answers probes and is undocumented.
- Native routes sit at the host's root (`/api/v1/…`), so the speech factory resolves its path against
  the base's host, and a re-pointed workspace base keeps working.
- Chat: `/compatible-mode/v1/chat/completions`, OpenAI's shape and error envelope. Unauthenticated it
  answers 400 "you must provide a model parameter", since it validates the body before the key.
- Model list: `/compatible-mode/v1/models` answers 401 with an OpenAI-shaped error and is not in the
  docs, so its success envelope is unconfirmed. The documented list is native `GET /api/v1/models`
  (`output.models[].model`, paged, `capabilities=TTS` filters), which the catalog does not read.
- Speech (`NFKRemoteSpeechAPIStyleModelStudio`): `POST /api/v1/services/audio/tts/SpeechSynthesizer`,
  Bearer key. Body `{model, input: {text, voice, format, sample_rate, …}}`: every option is inside
  `input` and there is no `parameters` object. `format` mp3 (default) / pcm / wav / opus;
  `sample_rate` 8000–48000 (default 22050); `volume`, `rate`, `pitch`, `seed`, `enable_ssml`,
  `language_hints` (only the first element counts), `instruction` (style, emotion, dialect, on all four
  models). The backend maps `instructions` → `instruction`, `speed` → `rate`, and
  `NFKParameterSourceLanguage` → `language_hints`. Models on 2026-10-21: `qwen-audio-3.1-tts-plus`,
  `qwen-audio-3.1-tts-flash`, `qwen-audio-3.0-tts-plus`, `qwen-audio-3.0-tts-flash`. Voices are
  per model (`longanhuan_v3.1` on 3.1); a wrong one answers `InvalidParameter`. There is no voice
  listing endpoint, so `documentedVoices` holds the documented sets (below).
- Reply: `{output: {audio: {data, url, id, expires_at}, finish_reason}, usage, request_id}`. Unstreamed,
  `data` is empty and `url` is a signed OSS address valid for 24 hours; the backend fetches it without
  the Authorization header, which belongs to the service's host. A non-empty `data` is read as base64.
  The fetch goes through the backend's session, so a preset pinned with
  `providerWithPinnedCertificateSHA256:` pins the storage host too and the fetch fails.
- Streaming: header `X-DashScope-SSE: enable`. Frames carry `output.type` (`sentence-begin`,
  `sentence-synthesis`, `sentence-end`) and base64 chunks in `output.audio.data`; the last frame has
  `finish_reason: stop` and the URL. The docs say one event may carry several `data:` lines, so the
  backend joins an event's data lines until they parse (one-line events of the other styles parse at
  once).
- Errors on native routes are flat `{code, message, request_id}` (`InvalidApiKey` for a missing key);
  compatible mode uses OpenAI's `{error: {…}}`.
- Not built (2026-10-21): `qwen3-tts-flash`, which is on the multimodal-generation route with
  `input.language_type`; ASR; realtime; embeddings (`/compatible-mode/v1/embeddings` exists by probe
  and is unchecked against the docs); image and video. Each factory but chat and speech returns nil for
  the preset. The coverage rows are in `remote-provider-capabilities.md`.

**Black Forest Labs (`bfl`, 2026-12-11).** Added for FLUX 3.1 Video. Read from `docs.bfl.ml` (the API
reference, the polling and regional-endpoint guides, and each endpoint's page) on 2026-12-11. No request
has been made with a key.

- Bases: `https://api.bfl.ai/v1` (global, routes a job to any region), `api.eu.bfl.ai`, `api.us.bfl.ai`.
  Auth is an `x-key` header. Every endpoint is `POST /v1/{model}`, so `NFKBlackForestLabsBackend` keeps
  the base in `submitURL` and is ready only with a model name.
- Submit answers `{id, polling_url, cost, input_mp, output_mp}`. The `polling_url` is on a regional host
  (`api.us1.bfl.ai`) and is the one to poll; `GET /v1/get_result?id=` is the fallback when it is absent.
  The key goes to a poll only on the submit host or a `*.bfl.ai` host.
- Status strings: `Task not found`, `Pending`, `Reasoning`, `Generating`, `Request Moderated`,
  `Content Moderated`, `No Card Generated`, `Ready`, `Error`. The backend treats `Ready` as success and
  the moderated, not-found, no-card, and error statuses (and `Failed`) as failure, with
  `details["Moderation Reasons"]` in the message.
- `result.sample` is a signed delivery URL (`delivery-*.bfl.ai`) that expires in 10 minutes for an
  image and an hour for a video. The guide says not to send the key there, and the fetch never does.
- Submit errors: 400, 402 (credits), 403, 422, 429, 500, 503, through `NFKRemoteTransport`'s status errors.
- Field names by family (the backend's mapping):
  - `flux-3.1-image`, `flux-3-image`: `images[]` (1–10, URL or base64), `mask`, `aspect_ratio`,
    `resolution`, `width`/`height`, `mode` fast | quality, `safety_tolerance`, `grounding`,
    `bounding_boxes`, `output_format`, `webhook_url`/`webhook_secret`.
  - `flux-2-*` (`pro`, `max`, `flex`, `klein-9b`, `klein-4b`) and `flux-kontext-pro`: `input_image`,
    `input_image_2` … (8 on FLUX.2, 4 on Kontext).
  - `flux-pro-1.1`, `flux-pro-1.1-ultra`, `flux-pro-1.1-ultra-finetuned`, and `flux-dev`: one
    `image_prompt` (openapi.json, read 2026-12-24).
  - `flux-pro-1.0-fill`, `flux-pro-1.0-expand`, and `flux-tools/*`: `image` (`input_image` on `outpainting-v1`), `mask`;
    `vto-v2` takes `person` and `garment`, which pass by name.
  - `flux-3.1-video`: `start_frame`, then `references[]` (1–8 `{type: image | video | audio, url |
    base64}`), `duration` 5–20 or `auto`, `resolution` hd | fhd | qhd | uhd, `mode`; MP4 with audio.
    `flux-3-video` takes `start_video` for video to video, one to ten `keyframes` for image to video (one
    starts the clip, two start and end it), and `mode` t2v | i2v | v2v | draft_enhance, which the
    caller sets. It has no `start_frame` or `references`.
  - `flux-tools/video-edit-v1` takes `video`, `flux-tools/video-upscale-v1` `input_video` (with
    `creativity` and `upscale_factor` by name). A hosted video goes as its URL; a local one as base64.
- `GET /v1/credits` answers `{credits}`; it is not wrapped. The service lists no models, so the catalog
  answers the 18 endpoints the reference names.

**ElevenLabs (`elevenlabs`, 2026-12-11).** Added for the Audio Effects release. Read from
`elevenlabs.io/docs/api-reference` (text to speech, text to dialogue, sound effects, music, voice
changer, audio isolation, speech to text, voices, models) on 2026-12-11. No request has been made with
a key.

- Base `https://api.elevenlabs.io/v1`; data residency at `api.eu.residency.elevenlabs.io` and
  `api.in.residency.elevenlabs.io`. Auth is an `xi-api-key` header.
- Speech: `POST /text-to-speech/{voice_id}` (`/stream` and `/with-timestamps` beside it). Query
  `output_format` (`mp3_44100_128` default, `pcm_*`, `wav_*` (not on `/stream`), `opus_*`,
  `ulaw_8000`, `alaw_8000`). Body `text`, `model_id` (`eleven_multilingual_v2` default; `eleven_v4`,
  `eleven_v4_turbo`, `eleven_v3`, `eleven_flash_v2_5`), `language_code`, `voice_settings`, `seed`,
  `previous_text` / `next_text`, `apply_text_normalization`, and `audio_effects {filter_preset_id,
  distance, environment_id, background_noise_id, send_level, pan}` (catalog at
  `GET /v1/audio-effects/catalog`). The reply is the audio bytes.
- Dialogue `POST /text-to-dialogue` (`inputs [{text, voice_id}]`, `model_id` default `eleven_v3`,
  `settings`, `audio_effects`); sound effects `POST /sound-generation` (`text`, `duration_seconds`,
  `loop`, `prompt_influence`, `model_id` `eleven_text_to_sound_v2` / `v3`); music `POST /music`
  (`prompt` or `composition_plan`, `music_length_ms`, `model_id` `music_v1` / `v2` / `v2_5`,
  `force_instrumental`); voice changer `POST /voice-changer/{voice_id}` and audio isolation
  `POST /audio-isolation`, both multipart with the clip as `audio`. The speech backend picks the route
  from the request (the header names the order) and sends a list or dictionary field of a multipart
  route as JSON. It names the file by the bytes' container, since a format name such as
  `mp3_44100_128` is not an extension.
- Speech to text (Scribe): `POST /speech-to-text`, multipart `model_id` (`scribe_v2`, `scribe_v3`),
  `file` or `source_url`, `language_code`, `diarize`, `num_speakers`, `timestamps_granularity` word |
  character, `tag_audio_events`, `keyterms`. Reply `{language_code, text, words [{text, type: word |
  spacing | audio_event, start, end, speaker_id, logprob}]}`; the backend keeps the `word` entries.
- Voices: `GET /v2/voices` (`page_size` up to 100, `has_more`, `next_page_token`; entries `voice_id`,
  `name`, `category`, `labels`, `verified_languages [{language, model_id, accent}]`, `preview_url`),
  read to the last page. Models: `GET /v1/models`, a bare array keyed by `model_id`. Account:
  `GET /v1/user` (`subscription.character_count`, `character_limit`), not wrapped.
- Not built: the realtime speech-to-text socket (`wss://api.elevenlabs.io/v1/speech-to-text/realtime`),
  the input-streaming speech socket (`/v1/text-to-speech/{voice_id}/stream-input`), the byte-streamed
  `/stream` route (the speech backend's stream path reads SSE), voice cloning and design, dubbing, and
  the agents platform. The coverage rows are in `remote-provider-capabilities.md`.

**Deliberately absent.** Midjourney has no official public API (its API host does not resolve), so
shipping a preset would imply one exists. Codex is OpenAI's coding agent, not a separate endpoint; it
is the `openai` preset.

`NFKRemoteProviderTests` stubs the transport to assert Anthropic's request shape without a network, and
carries two live tests: one gated on `INFERKIT_LIVE_LOCAL_MODEL` that runs against a local server when
one is listening, and the OpenCode one gated on `INFERKIT_OPENCODE_API_KEY`.

**Serving (`NFKInferenceServer`, 2026-09-30).** The server side of the remote subsystem: another
machine's remote clients reach a model this process hosts. Files:

- `NFKHTTPServer.h/.m` (private): HTTP/1.1 over Network.framework (`nw_listener`, available from the
  core's floor). Keep-alive, `Expect: 100-continue`, Content-Length and chunked request bodies, chunked
  responses for server-sent events, multipart parsing, one request at a time per connection, a
  120-second idle timeout, and a 64 KB head limit (431). The client closing its side while a reply is
  pending is treated as a disconnect, which cancels the run; a client that half-closes and then reads
  is not served. `dispatch_data_t` is used directly as `NSData`.
- `NFKServedOpenAI.h/.m` (private): each OpenAI route inverts the core client that speaks it, so the
  hosted backend sees the keys the caller set. Chat content parts become `NFKInputImage` (first) plus
  `NFKInputImages` (the rest), `NFKInputAudio`, `NFKInputVideo`, and `NFKInputDocument(s)`, and a lone
  user turn also arrives as `NFKInputPrompt`. `modalities` containing `image` maps back to
  `NFKModalityImage`, which is what a default-modality request sends (`NFKInferenceRequest` defaults to
  image, and `NFKRemoteBackend` then asks for `modalities: [image, text]`). Remote media URLs are
  refused: the server fetches nothing for a client. Speech converts the hosted clip with `AVAudioFile`
  to wav, flac, aac (written as m4a), m4a, caf, or raw pcm; MP3 and Ogg Opus have no system encoder
  and are served only when the model produced them.
- `NFKServedAnthropic.h/.m` and `NFKServedResponses.h/.m` (private, 2026-10-15): Anthropic's Messages
  API and OpenAI's Responses API, each the inverse of the core client that speaks it
  (`NFKAnthropicBackend`, `NFKRemoteResponsesBackend`), with the routes' serving code and a stream
  writer class per family. See "Messages and Responses routes" below.
- `NFKServedRun.h/.m` (private): the run a model's queue holds, and the unmeasured token-count run.
  `NFKInferenceServerPrivate.h` (private) gives a route family what it reaches of the server: the body,
  `modelNamed:error:`, the error reply in a wire's shape, and `enqueue:on:request:response:`.
- `NFKInferenceWireCoding.h/.m` (private): the native route's tagged JSON (`"$nfk"`), shared by server
  and client. Pixel buffers cross as each plane's rows with padding, so any format crosses without a
  bytes-per-pixel table; the decoder first checks the planes against the format's own description
  (`CVPixelFormatDescriptionCreateWithPixelFormatType`) so the buffer it allocates is no larger than
  what was sent. Multi-arrays and PCM buffers are checked the same way before allocation.
  `fileDirectoryURL` turns on the file form, which `NFKValueCoding initWithDirectoryURL:` sets and which
  replaces the attachment mode while it is on (`attachesLength:` answers NO). Entries carry "path"
  relative to the directory; the decoder takes the file form for any tagged entry with a "path" and no
  "base64" (value classes excepted: a midiSequence's "path" names its `.mid` companion and the fields
  decode). `NFKValueFiles.h/.m` (private) hold the formats: `NFKValueFileWrite` and `NFKValueFileCopy`
  create each name with `O_CREAT|O_EXCL|O_NOFOLLOW` and write through that descriptor (`write`,
  `fcopyfile`), so a link another writer drops into the directory never redirects a write;
  `NFKValueFileResolve` refuses an absolute path and any realpath outside the directory, and returns the
  resolved path so the read opens what was checked. File-form reads are plain reads, not mappings, which
  a truncation would fault. An image declaring more than 8192 × 8192 pixels
  (`NFKValueFileImagePixelLimit`, read from ImageIO's properties) is refused before decoding; the exact
  reader takes RGB and gray color models only, so a CMYK image falls to `NFKImageCoding`'s drawing.
  The `.npy` reader takes versions 1 to 3 and checks the type string's length before reading its size.
  The MIDI reader builds the tempo map once and binary-searches it per note. The PNG writer builds an RGBA or gray
  `CGImage` with `kCGImageAlphaLast` (unpremultiplied) from the buffer's bytes, and the reader copies the
  decoded provider's bytes back without drawing, so alpha 0 keeps its color bytes. A PNG of another
  layout (16-bit, premultiplied) is refused there, and `valueOfType:` falls back to `NFKImageCoding`.
  WAV is written with a 16-byte fmt chunk (tag 1 for integers, 3 for floats) and read only into the
  format the entry names. `.npy` is version 1.0, C order, little-endian.
- `NFKValueCoding.h/.m`: the public face of the coder, with `encodesValueObjectsAsJSON` always on, and
  the port-value conversions. An untagged JSON object for a value-class type is read by injecting the
  type's tag and calling `NFKWireValueObjectFromJSON`.
- `NFKHTTPServer.m` speaks WebSocket (RFC 6455) for the live route: `acceptWebSocketForRequest:configure:`
  answers 101 and turns the connection's buffer into frames (`processFrames`). Routes run off the
  connection's queue, so `configure` sets the handlers before the 101 goes out; a handler set after it
  misses a message or a close that arrives first (with 1 ms between the two, 9 of 10 live tests failed,
  2026-12-28). The socket opens and the 101 is written in one block on the connection's queue. The
  reply stays the connection's current one, so the idle timer never closes a live socket. Client frames
  must be masked; fragments join before delivery, a ping is answered with its payload, and the listener's
  `maximumBodyBytes` bounds a message (1009). The connection's drop and graceful close both reach
  the socket's `closeHandler`.
- `NFKServedLive.m`: the live route. One `NFKServedLiveSession` per socket holds the target, the queue,
  and the stream. Each unit is an `NFKServedRun` whose `work` block opens the stream on the backend the
  run reached, unwrapping `NFKDefaultedBackend`, and opens it again when a `start` changed the stream or
  the model was built again. Units go through `enqueue:on:request:response:` one at a time, so they share
  the model's slot, load on demand, and idle unload with requests. The completion handler catches its
  own exceptions, because the guard's 500 would write HTTP into the socket. Drops happen in the queue,
  never inside the stream: a frame replaces the queued frames, and other units queue to 256. Output
  images leave as tight BGRA (`NFKImageCoding` converts other formats); one-component 8-bit and float
  pixel buffers keep their bytes.
- `NFKRemoteInferKitBackend` opens a stream over the route with `NFKRemoteLiveSocket`: a sent message,
  then the next answer of the type with the unit's `seq`, each wait bounded by `timeout`. Units cross as
  tagged JSON, so a pixel buffer keeps its format; buffers in the answer become pixel and PCM buffers.
- `NFKInferenceServer.m`: registry, per-model FIFO (`NFKServedModel`), routing, auth, streaming.
  The native route's encoder sets `encodesValueObjectsAsJSON` when the body names `"valueObjects":
  "json"`, for the result and every streamed `partial`; the default `"archive"` keeps the keyed
  archives `NFKRemoteInferKitBackend` has always read. The client decodes both, so it sends no field.
  The JSON form serves a client without the value classes (a Python add-on, a browser), which would
  otherwise parse `NSKeyedArchiver` plists keyed by the classes' private coding keys.
  A synchronous backend holds its slot until its call returns, cancelled or not, because it cannot be
  interrupted and the next run must not overlap it. A job backend releases its slot when the job ends.
- `NFKRemoteInferKitBackend.m`: the native client. `respondsToSelector:` answers NO for the two
  supported-key properties until `prepareWithError:` has read them, which is the protocol's
  "not declared" answer.
- `NFKServedHostStatus.h/.m` (private): the status route's host object. Owned by the server from
  `init`, so the first CPU-usage reading covers the time since the server was created.
- `NFKInferKitDiscovery.h/.m` (private): `DNSServiceBrowse` then `DNSServiceResolve` on one serial
  queue for the timeout. Resolving yields the advertising machine's host name (`Studio.local`), which
  `NSURLSession` resolves over mDNS, so no scoped IPv6 literal is needed. The TXT record carries `path`,
  `tls`, `auth`, `mcp`, and `version`.
- `NFKServedMCP.h/.m` (private, 2026-10-11): MCP over Streamable HTTP at `/mcp`, outside `/v1`
  because MCP clients take the endpoint as one URL. Choices:
  - Sessions: see "MCP sessions" below. A POST reply is plain JSON, never an event stream.
  - A batch answers in order. Notifications get 202. A parse error is 400 with -32700, an unknown tool
    is -32602 (the spec's protocol error), and an unknown method -32601.
  - A failing call is an `isError` result, never a protocol error, so the client's model reads it.
  - Versions: 2025-11-25, 2025-06-18, 2025-03-26, and 2024-11-05. `initialize` echoes a version the
    client asks for when it is one of these, and the newest otherwise. An `MCP-Protocol-Version`
    header outside them is 400.
  - `Origin`: absent is allowed, since a non-browser client sends none. localhost, 127.0.0.1, `::1`,
    or the request's own `Host` is allowed. Anything else, `null` included, is 403, against DNS
    rebinding.
  - A call starts on a user-initiated global queue through `startWithArguments:caller:completion:`,
    so the schema check runs server-side too. A tool without a start handler runs there through
    `invokeWithArguments:caller:`; one with a start handler returns at once and holds no worker.
  - Content: `NFKMCPCallResult` writes text, then each `imagePNGs` image, then `NFKOutputAudio`'s
    file as `audio` with a MIME type by extension, `NFKOutputVideo` as an embedded resource
    (`inferkit:///<file name>`), and a dictionary `NFKOutputStructured` as `structuredContent`.
  Only `addTool:` tools are listed, which is the user's decision of 2026-10-10: a hosted model is not
  exposed until the host writes it a tool with a description.
- `NFKMCPClient.m` (public): blocking and serialized by a lock, over either transport. It
  initializes on first use, sends `notifications/initialized`, and pages `tools/list` by
  `nextCursor`. A JSON-RPC error is nil plus an error whose description is `<method>: <message>`.
  `NFKMCPClientTool` re-runs the schema check locally before the remote call. `disconnect` sends
  DELETE for an HTTP session the server assigned (the served route answers 204 and ends it) or stops
  a stdio server, and forgets the session either way.
  - Streamable HTTP: each event's `data:` lines join with newlines into one message, and the reply
    whose `id` matches is taken, past any progress notification. The session id the server assigns
    goes back with each later request, beside `MCP-Protocol-Version`.
  - stdio (2026-10-15, the 2025-06-18 spec's stdio transport): one message per line, written with
    `NSJSONWritingWithoutEscapingSlashes`. `NSJSONSerialization` writes a newline inside a string as
    `\n`, so a message never holds a raw newline. `apiKey` and `additionalHeaders` do not apply.
  - Replies match by `id` through a pending table under its own lock. The reader runs on the
    subprocess's event queue and never takes the call lock, so it delivers while a call waits. A reply
    is stored under the pending lock, so a wait that times out at the same moment still reads it.
  - A line that is not JSON is skipped. A server notification is ignored.
  - A server request: `ping` → `{}`; any other method → `-32601` "InferKit's MCP client does not
    handle <method>", since the client declares no capabilities. Answers go out on a separate serial
    queue: written from the reader, a server blocked on a full stdout pipe and a client blocked on a
    full stdin pipe would deadlock.
  - Deadlines (2026-10-15): `tools/call` waits `timeout` (600 s), and every other request waits
    `protocolTimeout` (30 s), on both transports. A value that is not positive takes its default, so
    no wait is unbounded. A timeout removes the pending entry, sends `notifications/cancelled` with
    `requestId`, and returns `kNFKError_RemoteUnreachable`. The late reply finds no entry and is
    dropped. Measured cause: the Swift example's stand-in server had no `ping` branch, so the
    example's `ping()` waited the single 600 s timeout every request then used, and a test run
    sampled it 9.5 minutes in, still in `semaphore_timedwait_trap`. A ping or a handshake now
    gives up after 30 s.
  - An exit or a failed launch fails every pending request with `kNFKError_RemoteUnreachable`, naming
    the exit status or signal and the server's last nonblank standard-error line, and marks the
    session ended.
  - A server that exits stays down (decided 2026-10-15). A call launches the process
    only when `launchesOnNextCall` is set: at creation, after `connectWithError:`, and after
    `disconnect`. Any other call on a process that is not running returns the exit's error at once.
    The restart policy relaunches without the client; the next call finds it running and initializes
    again, since the exit marked the session ended.
  - Environment (decided 2026-10-15): the client sets
    `serverProcess.inheritedEnvironmentVariables` to HOME, LOGNAME, PATH, SHELL, TERM, USER, TMPDIR,
    LANG, and LC_ALL, which is the MCP TypeScript SDK's `getDefaultEnvironment()` list for macOS plus
    the last three. A third party's MCP server should not see an application's keys.
    `inheritsFullEnvironment` sets it to nil. `NFKSubprocess` alone inherits everything, since a
    plugin host is InferKit's own child.
  - The client reads the process through `ownerLineHandler` and `ownerStateHandler`
    (`NFKSubprocessPrivate.h`), which run before the public `lineHandler` and `stateHandler`, so an
    application observes the same traffic without displacing the client. The client's `dealloc`
    stops its server without waiting.
- `NFKSubprocess.h/.m` (public, macOS only, 2026-10-15): the launcher and supervisor under the stdio
  client, built to host a plugin process InferKit launches as well. Choices:
  - The launch uses `posix_spawn` for flags `NSTask` does not expose. `POSIX_SPAWN_CLOEXEC_DEFAULT`
    leaves only the three `dup2` targets open in the child. `POSIX_SPAWN_SETPGROUP` with 0 gives the
    child its own process group, so a stop reaches what the server started (`npx` → `node`).
    `SETSIGDEF` for every signal and an empty `SETSIGMASK` keep a host's ignored SIGPIPE out of the
    child.
  - `posix_spawn_file_actions_addchdir_np` sets the working directory. The macOS 26 SDK deprecates it
    for the name without `_np`, which earlier systems lack, so the call silences the deprecation. A
    directory that does not exist fails the spawn with ENOENT, which reads as `FailedToLaunch`.
  - A command without a slash is searched on the PATH of the child's merged environment (or
    `/usr/bin:/bin:/usr/sbin:/sbin` without one), then in `NFKAgentCLIToolDirectories()`
    (`NFKAgentCLIPrivate.h`), the list `NFKAgentCLI` searches after PATH. A command found only there
    has its directory appended to the child's PATH, since `npx` and the other Node launchers run
    `#!/usr/bin/env node`. A command found nowhere fails with ENOENT and a description naming every
    directory searched. An absolute path, or a path relative to the working directory, is used as
    given.
  - Parent ends: `FD_CLOEXEC`, `O_NONBLOCK`, and `F_SETNOSIGPIPE` on standard input, so a write to an
    exited child returns EPIPE and raises no signal.
  - Output: two read sources on one serial user-initiated queue. Framing scans only the new bytes,
    since the pending buffer never holds a newline. A carriage return before a newline is dropped,
    output left without a newline arrives as a final line, and a line past `maximumLineLength` is
    dropped through its newline.
  - Exit: a `DISPATCH_SOURCE_TYPE_PROC` source and `waitpid(WNOHANG)`, plus one `waitpid` queued right
    after the source starts, for a child that exited before it registered. `Exited` is entered after
    both pipes reach EOF, or 0.5 s after the exit when a grandchild holds them, so every line precedes
    the state.
  - The exit event can arrive before `waitpid` reports the child, and no second event follows. Measured
    on macOS 26 (2026-10-17) with `codesign` children started on six threads at once: `waitid` with
    `WNOWAIT` found no exited child 6 to 14 ms after the event in 8 of 16,000 runs, and each of those
    children stayed a zombie (`ps` state `Z`) with its subprocess Running for good. A plain C program
    spawning `/usr/bin/true` and `codesign` the same way showed none in 4,800 runs, so the window depends
    on timing the probe did not reproduce. The event handler therefore retries the reap after 1 ms,
    doubling up to 100 ms, until it succeeds: 12,000 runs then left none Running, and 8 of them were
    reaped on a retry. This was the cause of the fixtures' `codesign` timeouts (a sign that had printed
    its output, and a verify with no child, each "timed out" after 300 s) and of a plugin host reported
    alive 10 s after it answered shutdown.
  - Writes block under a lock and poll `POLLOUT` in 100 ms slices, up to `writeTimeout` (30 s; a value
    that is not positive takes 30). `closeStandardInput` sets a flag before it takes the lock, so a
    writer the child is not reading never holds it up for long. The blocking `stop` waits at most both
    stop timeouts plus 5.5 s and returns whether the process exited.
  - Stop: close standard input → `stopInputTimeout` (2 s) → SIGTERM to the group and the process →
    `stopTerminateTimeout` (3 s) → SIGKILL. Signals go out only before the run is reaped, so a reused
    process identifier is never signaled.
  - Restart (`OnCrash`): a nonzero status, a signal, or an unreadable status, unless a stop caused the
    exit. The delay is `restartDelay`·2ⁿ, capped at `maximumRestartDelay`, for at most
    `maximumRestarts` consecutive crashes. A run that lasts `restartResetInterval` resets the count,
    and so does an explicit start, which also replaces a pending relaunch. `restartPending` is set
    before `Exited` is reported.
  - Lifetime: the dispatch sources retain the subprocess, so a running one outlives its owner until its
    process exits.
  - Tests: `NFKSubprocessTests` (4, one starting 600 short `codesign` runs on six threads),
    `NFKMCPStdioTests` (13), and `NFKMCPClientDisconnectTests` (1).
    The fake server is a POSIX shell script the test writes to a temporary directory and runs as
    `/bin/sh <script> <mode>`. `/bin/sh`, `/usr/bin/sed`, `/bin/sleep`, and `/bin/pwd` ship with
    macOS, while `python3` is a Command Line Tools stub and a helper executable has no SwiftPM
    test-target home. The script matches requests by substring and answers with `printf`. Modes
    `ignore-input-close` and `ignore-sigterm` (`trap '' TERM`, which the `sleep` it runs inherits)
    drive the stop escalation, and `silent-ping` leaves `ping` unanswered for the protocol timeout.
    A stand-in server in an example answers every method the example sends, `ping` included, and
    the example sets short timeouts.
- `NFKAgentCLI.h/.m` (public, macOS only, 2026-10-11): registers an MCP server with an agent CLI
  by running its `mcp` subcommands through `NSTask`. It edits no configuration file itself; the
  user left config-file agents (Cursor, VS Code's remove, Claude Desktop) out for now. Each CLI
  differs, measured against Claude Code 2.1.90 and read from the other CLIs' sources:
  | CLI | add | duplicate name on add | read back | absent |
  |---|---|---|---|---|
  | `claude` | `mcp add --transport http --scope S N URL --header H` | refused, exit 1 | `mcp get N` text: `Scope:`, `Status: ✓ Connected`, `URL:`, headers under `Headers:` | exit 1, "No MCP server found with name" |
  | `codex` | `mcp add N --url URL --bearer-token-env-var V` (no header flag, global only) | overwritten | `mcp get N --json`: `transport.{type: streamable_http, url, bearer_token_env_var, http_headers}` | non-zero, "No MCP server named" |
  | `gemini` | `mcp add --scope S --transport http N URL --header H` (writes `url` + `type`) | overwritten | `mcp list` text only, no headers, connects to each server | not listed |
  | `qwen` | same flags as gemini (writes `httpUrl`) | overwritten | `mcp list`, same line format | not listed |
  | `agy` | `mcp add --type http N URL` (flags before the name; writes `serverUrl`, `disabled: false`, `headers` into `~/.gemini/config/mcp_config.json`) | overwritten ("Add or update") | `mcp list` table `NAME TYPE STATUS COMMAND/URL`, rows `N http enabled\|disabled URL`; does not connect, shows no headers | `remove` exit 1, `Error: MCP server "N" not found`; empty list prints `No MCP servers configured.` |
  - Tokens: Claude Code stores `Authorization: Bearer ${V}` literally and expands it when it connects
    (local scope included, which the live test proves by a connect with the right key and a refused
    one with the wrong key). Gemini CLI and Qwen Code resolve `${V}` in every settings string at load.
    Codex takes the variable name. No path passes a literal key.
  - Antigravity (`agy`, added 2026-10-13, measured against agy 1.3.5 under a scratch `HOME`):
    Google's coding-agent CLI. Its `~/.gemini/config/mcp_config.json` is shared by
    the Antigravity desktop app, the IDE, and the CLI (Google's codelab), so one user-scope
    registration reaches all three; the app picks it up on Refresh or Restart under Installed MCP
    Servers. A probe listener received `Authorization: Bearer ${INFERKIT_PROBE_TOKEN}` verbatim when
    agy connected, so agy does not expand variables; the user decided (2026-10-13) that a keyed
    registration is refused, since agy would send the literal key. agy connects to configured MCP
    servers before its own Google sign-in; `mcp add`, `list`, and `remove` need no sign-in. agy has no
    scope flag; the workspace `.agents/mcp_config.json` is not written by it.
  - Repeatable header options (Commander's `-H <header...>`, yargs arrays) take the words after
    them, so the header goes last on the command line.
  - Link: Claude Code checks with `get`, returns when current, else `remove --scope` then `add`.
    Codex checks with `get --json` and adds (overwrite). Gemini, Qwen, and Antigravity add without
    a check: Gemini's and Qwen's lists show no headers and connect to every server, and `agy mcp add`
    adds or updates.
  - Claude's `get` finds a name in any scope; a registration whose `Scope:` names another scope
    reads as absent for the requested one. Remove "not found" counts as success.
  - A GUI app's PATH is `/usr/bin:/bin:/usr/sbin:/sbin`, so the search adds (through
    `NFKAgentCLIToolDirectories()`, which `NFKSubprocess` shares) `~/.local/bin`,
    `~/.claude/local`, `/opt/homebrew/bin`, `/usr/local/bin`, npm-global, Bun, Volta, Cargo, and nvm
    bins, and puts them on the child's PATH, since the Node CLIs run `#!/usr/bin/env node`.
  - A timed-out command gets SIGTERM, then SIGKILL after 2 s. A grandchild can keep the pipes open
    after the child dies, so the pipe readers stop 2 s after exit regardless.
  - `APP_SANDBOX_CONTAINER_ID` in the environment means the App Sandbox, which cannot run the CLI.
  - Tests: a stub executable per preset records argv and the working directory and answers each
    subcommand in that CLI's format. The live Claude Code test runs only with
    `INFERKIT_LIVE_AGENT_CLI=1`, since it writes a local-scope entry to `~/.claude.json` (removed at
    the end).
- **Provider-run MCP (`NFKParameterMCPServers`, 2026-10-11).** Each server is
  `{url, name, authorizationToken?, allowedTools?, description?}`.
  - Claude: `mcp_servers: [{type: url, url, name, authorization_token}]` plus one
    `{type: mcp_toolset, mcp_server_name}` per server in `tools`. An allowlist becomes
    `default_config: {enabled: false}` with `configs: {tool: {enabled: true}}`. The
    `anthropic-beta: mcp-client-2025-11-20` header goes only with a server. The docs list a newer
    `mcp-client-2026-09-15` beta for pinned tool lists, which is not used. Replies' `mcp_tool_use`
    blocks pair with their `mcp_tool_result` like server tools.
  - Responses: `{type: mcp, server_label, server_url, require_approval: never, authorization?,
    allowed_tools?, server_description?}`. `mcp_call` items read as server tools through the `*_call`
    rule; `mcp_list_tools` is skipped.
  Both providers fetch the URL themselves, so it must be public HTTPS. Shapes from the providers'
  current docs (platform.claude.com MCP connector; developers.openai.com tools-connectors-mcp), read
  2026-10-11.

Measured on this machine (`NFKInferenceServerTests`, 34 tests, and `NFKBalancedBackendTests`, 20, every one against a real listener):
`nw_parameters_set_required_interface_type(…, nw_interface_type_loopback)` binds IPv4 and IPv6 loopback
together, and a connect from the machine's LAN address is refused. Bonjour advertises and resolves
inside `swift test` with no permission prompt, and the resolved host name reaches the server.

Traps met while building it:

- `NSJSONSerialization` does not return every double identical: a NaturalLanguage sentence embedding
  came back up to 2.78e-17 off per component. The native route packs an all-floating array as
  little-endian float32 or float64 words, and a scalar that would not survive the round trip travels
  as its 17 significant digits (`strtod` reads them back exactly). Measured afterwards: the same
  embedding served natively equals the in-process vector bit for bit. The OpenAI `/embeddings` route
  keeps JSON numbers (or base64 float32 on request), which is what its clients expect.
- `NFKSpeechSynthesisBackend` delivers its buffers on the main run loop, so a probe that blocks the
  main thread on a served speech call waits out the backend's 120-second deadline. A server app's main
  run loop runs; a test calls from a background queue and waits on an expectation.
- `[@"text" hasPrefix:@""]` is NO. The streamed-delta helper answered "no extension" for the first
  delta, so every chat stream fell back to one piece at the end. An empty prefix is special-cased.
- The server removed the temporary files it wrote for inline media before encoding the reply, so a
  result that names one of them (an echo, a restoration that writes beside its input) failed to
  encode. The run removes them after its completion handler has built the reply.
- `NFKRemoteWriteMediaFile` joins the extension into the path unchecked, so a client-named extension
  of `../x` leaves the temporary directory. Every server write goes through `NFKServedFileExtension`
  (one to eight letters and digits, else `bin`). The client-side callers pass their own extensions.
- The analyzer flags an `NSError **` out-parameter written inside an `@autoreleasepool`
  (`osx.cocoa.AutoreleaseWrite`); write to a strong local outside the pool and copy it out after.
- `NFKRemoteTransport`'s blocking send retries 502, 503, and 504, so a served "not ready" (503) is
  retried like a gateway error. Tests that expect a failing status set `retryAttempts` to 0.

**generateContent routes (2026-10-23).** Asked for so Gemini CLI runs on a hosted model.
`NFKServedGemini` serves `/v1beta/models` (`NFKServedGeminiBasePath`, a second prefix beside `/v1`):
`{model}:generateContent`, `:streamGenerateContent` (`alt=sse` streams one GenerateContentResponse per
event carrying only what the reply added; without it a JSON array of one), `:countTokens` (`contents` or
a whole `generateContentRequest`), `GET models` and `models/{m}`. The SDKs may send `models/{m}` in the
path, so a repeated `models/` is taken off. Keys: `x-goog-api-key` or `?key=` (Gemini routes only), with
the Bearer form; errors are `{error: {code, message, status}}` with Google's status names.
`NFKServedWireOf` picks the wire from the path. Conversion follows the Messages route: functionCall
parts become tool_calls, a functionResponse without an id answers the earliest unanswered call of its
name (the core's client sends none for an id it generated), thought parts are not replayed, schema type
names are lowercased (Gemini CLI's built-in tools write `OBJECT`/`STRING`), and googleSearch and the
other Google-run tools are dropped. finishReason is STOP for a call, as Gemini reports it.

**Messages and Responses routes (2026-10-15).** Asked for so Claude Code and Codex run on a hosted
model. `POST /v1/messages`, `/v1/messages/count_tokens`, `/v1/responses`, and `/v1/responses/input_tokens`,
all `NFKServerKeyScopeInference`. `NFKInferenceServer.m` holds only the routing; each family's serving
code is in its own file and reaches the server through `NFKInferenceServerPrivate.h`.

- One conversation shape: both families convert to the OpenAI chat shape `NFKInputMessages` takes, built
  with `NFKToolMessages` (`assistantMessageWithText:toolCalls:…` for a turn's calls,
  `messageForToolCallIdentifier:name:result:` for each answer, so a tool_result's `is_error` and images
  ride under `NFKMessageMetadataKey`). A tool answer's name is found from the call earlier in the same
  request; an answer to a call the request does not carry is 400, as both providers refuse it.
- Messages: `system` (a string or text blocks joined by a blank line) becomes the first turn. A message
  whose role is `system` (Claude Code 2.1.314 sends its environment section as one, after the user turns)
  adds its text to that first turn, after the field and in message order: Gemma 3's and Pixtral's templates
  raise on a system turn anywhere but first, and the MLX template runner executes `raise_exception`. Its
  blocks are text only (`cache_control` ignored); a request with no user or assistant turn is 400.
  Adjacent user turns of text alone combine, joined by a blank line, as the API combines consecutive
  turns; tool turns between them keep them apart. `context_management` and `thinking.display` are
  declared fields that are read and not applied. A user turn's `tool_result` blocks become tool turns
  ahead of its text. `thinking` and `redacted_thinking`
  blocks are dropped: their signatures verify only at Anthropic. Server tools (a `type` and no
  `input_schema`) are not offered. `tool_choice` `auto`/`any`/`none` pass on as the chat route's
  `tool_choice` (`auto`/`required`/`none`), and `disable_parallel_tool_use` as `parallel_tool_calls: false`.
- A forced tool (`tool_choice: {type: tool}`) is structured output: its `input_schema` becomes
  `NFKParameterJSONSchema`, the other tools are dropped, and the reply is a `tool_use` of that tool whose
  input is `NFKOutputStructured` (or the text parsed as a JSON object). This is also what makes
  `NFKAnthropicBackend`'s schema path (a forced `structured_output` tool) work against the server; when
  streamed, the text deltas go out as the tool's `input_json_delta`.
- Thinking: `{type: enabled, budget_tokens: N}` → effort `"N"` (the contract passes other strings
  through, and `NFKAnthropicBackend` reads a numeric string as a budget); `output_config.effort`
  low/medium/high → light/moderate/deep, other levels unchanged; `{type: adaptive}` without an effort →
  deep, the API's default; `disabled` → none. `NFKAnthropicBackend` on a name outside its known
  families sends adaptive thinking with an effort, and on such a name it drops sampling parameters,
  which is why the interoperability test checks temperature over raw HTTP only.
- Usage: `input_tokens` is the input minus the cached tokens and `cache_read_input_tokens` the cached
  ones, as Anthropic counts. `NFKAnthropicBackend` sums `input_tokens`, `cache_read_input_tokens`, and
  `cache_creation_input_tokens` into `NFKUsageInputTokens`, which the contract defines as cached
  included, and keeps `cache_read_input_tokens` as `NFKUsageCachedTokens`, so a cached count round-trips
  through the route and the client. Every Message carries `usage`, zeros included, since Claude Code
  reads it.
- Stop reasons: `tool_use` with any call; `max_tokens` when the reported output tokens reach
  `max_tokens`; `end_turn` otherwise. The contract has no finish reason, so `stop_sequence` is never
  named. Responses: `incomplete` with `incomplete_details.reason: max_output_tokens` on the same test.
- Responses: `instructions` and every system or developer turn before the first other turn join into
  one system turn, because many chat templates take one system turn, first, and Codex sends its
  instructions and developer turns apart. Item `type` absent means `message`. `reasoning` items are
  dropped (their `encrypted_content` is OpenAI's). Consecutive `function_call` items after an assistant
  message join that turn. A `custom` tool (Codex's `apply_patch`) becomes a function taking
  `{input: string}`, and a call to it returns as `custom_tool_call` with that string; built-in tools
  (`web_search`, `local_shell`, `file_search`, `image_generation`, `mcp`) are not offered. Keys the core
  client sends under their own contract names (`stopSequences`, `topK`, `seed`) pass through, as on the
  chat route.
- Responses `namespace` tools (2026-12-29; Codex 0.180.0 sends every MCP server's tools this way):
  `NFKServedResponsesTools` offers each grouped tool as `<namespace>__<name>`, characters outside
  `[A-Za-z0-9_-]` as `_`, at most 64 characters. A longer name, or one already taken, is cut and ends in `_`
  and eight digits of the SHA-256 of both names. A tool outside a group always keeps its name. A call returns
  `name` and `namespace` apart, whole and streamed, and a past call or `tool_choice` with a `namespace` maps to
  the offered name. The group's own description does not reach the backend.
- Responses audio (2026-12-22): an `input_audio` part with a data URL reaches the hosted backend as an
  `NFKAudioAsset` on a temporary file, the first clip under `NFKInputAudio` and the rest under
  `NFKInputAudios`, with each message's count under `NFKMessageMetadataKey`, as on the chat route.
  `format: {type: audio/pcm, sample_rate}` samples are written as WAV; raw PCM without a rate is 400. A
  `file_id` and a remote URL are 400, since the server keeps no files and fetches none. The files are
  removed when the run ends or the request is refused. `/responses/input_tokens` takes the same parts.
- Stored responses: none. Every reply says `store: false`; `previous_response_id`,
  `conversation`, and `item_reference` are 400; `GET`/`DELETE /v1/responses/{id}` are 404. Reasons:
  Codex sends the whole conversation each turn (`store: false`, reasoning replayed from
  `encrypted_content`), so storage buys it nothing; stored responses would need a retention policy, a
  memory bound, and per-key isolation; and a stateless route works the same behind `NFKBalancedBackend`
  and across residency changes. `background: true` is answered at once as completed, which the core
  client takes without polling.
- Streams: `NFKHTTPResponse.sendEventNamed:data:` writes `event:` and `data:` lines; both families name
  the event and repeat it as the data's `type`. Each stream opens at the first event, so a failure
  before it is an ordinary error reply with its status; after it, Messages sends an `error` event and
  Responses `response.failed`. Text and reasoning deltas come from cumulative partials through
  `NFKServedSuffix`, as on the chat route. A job backend's job runs from the moment
  `submitInferenceJobForRequest:` returns it, and `NFKInferenceJob` does not replay progress to a
  handler set later. So `NFKServedModel` forwards the job's `partialResult` once after it sets
  `progressHandler` and before it sets `completionHandler`. A partial the backend reported before
  that point still opens the stream, and a failure after it arrives as an error event. Only
  the latest partial survives that window, so two partials reported in it arrive as one delta; the
  contract does not promise one delta per partial. The route tests' streaming backends wait in
  `NFKTestJobAwaitConsumer` (`Tests/InferKitTests/NFKTestJobs.h`) until the server has set both
  handlers, which makes their delta counts deterministic, and
  `testAPartialReportedBeforeTheJobIsReturnedStillOpensTheStream` covers the forwarding. Responses events carry `sequence_number` from 0, and
  `response.completed` lists the items the stream finished, with the same ids. A thinking block's
  `signature` is the empty string.
- Errors: Messages routes answer `{type: "error", error: {type, message}}`, the type by status (401
  authentication, 403 and 421 permission, 404 not_found, 413 request_too_large, 429 rate_limit, 503
  overloaded, other 5xx api_error, other 4xx invalid_request), with `inferkit_domain` and
  `inferkit_code` beside the message so `NFKRemoteTransport.servedCodeInData:` reads the exact code.
  The route refusal, 405, an unknown `/v1/messages/*` path, and a body that is not JSON take the same
  shape. Responses keeps the chat route's OpenAI error body.
- A prompt past the context (`kNFKError_InferenceContextExceeded`, with `NFKErrorPromptTokenCountKey` and
  `NFKErrorContextLimitKey`) is 400 on every route, each in its API's words: Messages `invalid_request_error`
  "prompt is too long: N tokens > W maximum", the text Claude Code reads before it compacts its conversation;
  chat and Responses `code: "context_length_exceeded"`; Gemini `INVALID_ARGUMENT`. The MLX decoders refuse
  before prefill, so a streamed request answers with the status before any event. `NFKRemoteTransport` keeps
  the two counts from an InferKit server's `inferkit_user_info`.
- Keys: on the Messages routes only, `x-api-key` is a second place for the key (Bearer is tried first),
  since Claude Code sends `ANTHROPIC_API_KEY` there; `anthropic-version` and `anthropic-beta` are
  accepted and ignored.
- Model list: `GET /v1/models` and `/v1/models/{id}` with an `anthropic-version` header answer in
  Anthropic's shape (`{data: [{type: "model", id, display_name, created_at}], has_more, first_id,
  last_id}`, `display_name` the hosted name, `created_at` the server's start in RFC 3339) and take the
  key as `x-api-key`, with errors in Anthropic's shape. Without the header the list keeps OpenAI's shape.
- Token counting: `NFKInferenceBackend` gained the optional `tokenCountForRequest:error:` (the selector
  `NFKRemoteTokenCounter` already used). Both counting routes run it as an `NFKServedRun` whose `work`
  calls it, so it takes the model's slot (never overlapping a run, building a model that is not
  resident) and is `unmeasured`: it stays out of the averages, the token totals, and the
  completed/failed counts. A backend without it answers 400 `kNFKError_InferenceUnsupported`.
  Implemented by the MLX language backends (`mlx-models-language.md`, "Token counts"), each counting the
  prompt its run builds (chat template, tools, an image's or a clip's tokens) through the same code
  path, so a count equals the run's reported input tokens;
  `NFKFoundationModelsBackend` on macOS 26.4 / iOS 26.4 with the on-device model (the context check's
  count: prompt, transcript, tools, schema; Private Cloud Compute and older systems throw
  `kNFKError_InferenceUnsupported`); and `NFKAnthropicBackend`, which posts its run body, reduced to
  `model`, `messages`, `system`, `tools`, `tool_choice`, `thinking`, and `mcp_servers`, to
  `…/messages/count_tokens`. `NFKRemoteTokenCounter`'s Anthropic style builds the same body through
  `-[NFKAnthropicBackend countTokensBodyForRequest:error:]` (private, `NFKAnthropicBackendPrivate.h`),
  with an `NFKAnthropicBackend` pointed at the counter's endpoint less `count_tokens`, so the two count
  the same thing; the counter does not send the `anthropic-beta` MCP header, so a request carrying
  `NFKParameterMCPServers` counts through the backend.
- Model names: every route resolves `model` through `modelNamed:error:`, the one place presets and
  aliases resolve (see "Presets and aliases" below). Claude Code also sends its background model
  (`ANTHROPIC_DEFAULT_HAIKU_MODEL`), which must be a name the server serves too.
- Tests: `NFKServedAnthropicTests` (26) and `NFKServedResponsesTests` (15), each over a real loopback
  listener with raw HTTP and with the core client pointed at the server (non-streaming, streaming,
  tool round trips, images, schemas, error codes).

**Status and load (2026-10-05).** `GET /v1/inferkit/status` and the `load` object in each
`/models` entry come from `NFKServedModel`. It keeps an array of its running runs, each run's enqueue
and start times on `systemUptime`, and the job's last reported progress.

- The wait estimate gives each slot its running run's remaining time (from progress when the job
  reports one, else the average run minus the elapsed time), then hands each queued run the soonest
  slot for one average run. It is nil while a needed average does not exist yet, and 0 with a free
  slot. A cancelled run still in the queue is not counted.
- Only runs that return a result feed the run average, so a fast refusal does not shorten it. The
  averages are exponential, newest run weighted 0.2, first run taken whole.
- `backendStatus` (2026-10-07) is read on every status request and on every `/models` entry, so an
  adopter answers from a snapshot and never takes a lock a run holds: the MLX language backend
  refreshes its cache figures under its generation lock after each run and reads them under a
  separate lock. `NFKServedJSONObject` keeps strings, finite numbers, booleans, and arrays and
  string-keyed dictionaries of them, eight levels deep; an empty result leaves `status` out. The
  balancer's report: `policy`, `servers` (`base_url`, `discovered`, `hosts_model`, `strained`,
  `outstanding`, `resting_seconds` while backing off, `status_age_seconds`), `conversation_affinity`,
  `conversations`, and `conversation_moves`, counted when a conversation's record changes server.
- Token totals (2026-10-07) are lifetime sums, not averages: `input_tokens` over every completed run
  whose `NFKOutputUsage` names `NFKUsageInputTokens`, and `cached_input_tokens` / `cached_input_share`
  over the runs that also name `NFKUsageCachedTokens`, so a backend that never reports a cached count
  does not dilute the share. A cached count above the input is clamped to it. Lifetime sums let a
  client take the share over any window from two readings; an exponential average could not be
  differenced.
- The `X-InferKit-*` headers come from `NFKHTTPResponse.headerProvider`, read when the head is
  written. A plain reply's head is written after its run released the slot, so `Running` excludes
  it. The provider is set in `enqueue:on:response:`, so a 401, a 404, or a malformed body carries none.
- Host readings, all public API except the GPU: `NSProcessInfo.thermalState`; memory pressure from
  `sysctlbyname("kern.memorystatus_vm_pressure_level")` (1, 2, 4), falling back to a
  `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` source where the sysctl is unreadable; CPU usage as the busy
  share of `host_processor_info` ticks since the previous reading; `getloadavg`;
  `task_info(TASK_VM_INFO).phys_footprint`; `NSURLVolumeAvailableCapacityForImportantUsageKey`, which
  tvOS marks unavailable, so tvOS reads `NSURLVolumeAvailableCapacityKey`.
- GPU utilization is `IOAccelerator`'s `PerformanceStatistics` → `"Device Utilization %"`,
  undocumented, readable without an entitlement on an M1 Max under `swift test` (2026-10-05). The
  busiest accelerator is reported, as a fraction. It covers every process, so it stays out of
  routing.
- Under App Sandbox (an ad-hoc-signed `.app` with only `app-sandbox` and `network.server`, macOS
  26.6.2, M1 Max, 2026-10-07), every host field reads as it does unsandboxed: the IORegistry GPU
  figure, the memory-pressure sysctl (no fallback taken), processor ticks, the footprint, and storage,
  which then measures the container's volume. A bare executable signed with the sandbox entitlement
  stops at launch with SIGTRAP; the sandbox needs a bundle.
- A real temperature lives in the SMC, which is private; the thermal state is the public reading.
- `modelInfo` (optional on the protocol) is reduced to string and finite-number values before it is
  served, so a backend that puts a date or a NaN there loses that entry and nothing else. Core ML's
  storage size is the compiled `.mlmodelc`'s allocated bytes (`NFKModelInfoSupport`); a model Core ML
  compiled at load is measured in its temporary location.
- `NFKServerStatus` (public) reads the route; `NFKRemoteInferKitBackend.fetchServerStatusWithError:`
  derives the base from `endpointURL` the way `prepareWithError:` does and goes through the same
  `JSONObjectForRequest:` seam, so a refusal arrives as the server's own error (401 →
  `NFKInferenceServerErrorUnauthorized`). A value of the wrong JSON type reads as nil or 0, and an
  unknown thermal or pressure name as the enum's Unknown. `advertisedProperties` is the discovered
  TXT record as resolved, and `providerWithBaseURL:` does not carry it to the re-pointed copy.
- `NFKBalancedBackend` (2026-10-05). Its per-request client is a private `NFKRemoteInferKitBackend`
  subclass whose `sendRequest:` seam calls `+[NFKRemoteTransport sendOnce:…]` (exposed through the
  private `NFKRemoteTransportPrivate.h`), because the transport's retry count is process-wide and a
  retried 503 would hold a request on a busy server for up to `maximumRetryDelay`. "Never started" is
  `NFKInferenceServerErrorBusy`, `…ModelNotFound`, `kNFKError_InferenceNotReady`, or
  `kNFKError_RemoteUnreachable` whose underlying `NSURLError` is one of cannot-connect, cannot-find-
  host, DNS failure, or not-connected. A lost connection or a timeout is not, since the run may be
  executing. The streamed form fails over only before any progress above 0 or partial result.
- A status reading that times out (`kNFKError_RemoteUnreachable` over `NSURLErrorTimedOut`) changes
  nothing: the server keeps its previous reading and that reading's date, so the next request reads
  it again. Recording the timeout as "does not host the model" made every request fail for
  `statusInterval` on a loaded machine, whose status route answered in over 2 s (2026-10-10). A server
  with no reading yet stays out until one succeeds.
- Choosing: a load reading is the status entry or the last reply's `NFKServerLoad`, whichever is
  newer, plus every request sent after it and not yet finished. Expected wait = the reading's
  `estimated_wait_seconds` + sent-since × average run ÷ limit, or, without an estimate,
  max(outstanding − limit + 1, 0) × average run ÷ limit. Any candidate without an average run turns
  the choice into fewest-outstanding for all, so the scores share a unit. Ties rotate, and so does
  `prepareWithError:`, which chooses a server to read the keys from.
- Conversation affinity (2026-10-07). A conversation's name is `key:` + `NFKParameterConversationKey`, or
  `messages:` + the SHA-256 of the messages through the first user message, serialized as JSON with
  sorted keys; messages that are not JSON (a part holding an image or data object) name no conversation.
  The opening, not the whole history, is hashed because each turn adds the previous reply, which a
  client may reformat. Two chats that open identically share a server, which costs nothing but
  balance. The pinned server is kept when it is among the candidates (healthy ones first, as for any
  choice) and no candidate's expected wait is more than `conversationWaitAllowance` below its own;
  a server with no wait estimate keeps its conversations. Keeping a conversation skips
  `pickAmong:`, so round robin's turn advances only on requests it places. The record is written
  when a server answers, so a failover re-pins. At most 4096 conversations are kept; past that the
  least recently used go. A name derived from the messages is added to the request it sends as
  `NFKParameterConversationKey` (the `messages:` digest), so a server's backend keeps a keyless
  chat's prompt too; a caller's own key goes out as written, and a request in no conversation gains
  none. MLX's language backend keeps a prompt cache per named conversation
  (`conversationCacheByteBudget`), and continues a keyless request from the unnamed conversation its
  prompt resumes furthest into.
- `lastServerBaseURL` is the server's base URL as added. Rebuilding it from the client's endpoint by
  deleting path components leaves a trailing slash, and the URLs then compare unequal.
- Runtime reports: the server resolves each registered class name with `NSClassFromString` and asks
  it only when it conforms to `NFKServingRuntimeStatus`, so the core names `NFKMLXGPU` without linking
  MLX. A `Class<Protocol>` variable takes message sends, not dot syntax, for class properties.

**HTTPS with a self-signed identity (2026-10-13).** `NFKServerIdentity` makes and keeps the identity
`TLSIdentity` takes, and clients pin its SHA-256 fingerprint (`pinnedCertificateSHA256` on
`NFKRemoteInferKitBackend`, `NFKRemoteProvider`, and `NFKBalancedBackend`; `NFKServerStatus`'s pinned fetch).
A pinned `NFKRemoteProvider` pins every client a factory builds from it: each backend class's
`backendForProvider:`, the realtime session, the stores, reporters, runners, and the model catalog.
The Bonjour TXT record carries the fingerprint under `cert_sha256`, which is advisory unless the client
turns automatic pinning on (`NFKRemoteProvider.discoveryPinnedServers`, an `NFKPinnedServers`); then
discovery and `NFKBalancedBackend` pin it on trust-on-first-use terms. The persistence measurements, the
trust model, and the automatic-pinning decisions are in `core-runtime-notes.md` ("Serving identity and
certificate pinning").

**TLS 1.3 floor (2026-12-05).** The HTTPS listener refuses a version below `minimumTLSVersion`, which
defaults to TLS 1.3 and takes TLS 1.2 for a client that cannot speak 1.3. On macOS 26 a client that
offers the hybrid `X25519MLKEM768` group first negotiates it, and the core's URL-session clients offer
it first. A TLS 1.3 client that offers only classical groups is served with one, because no public API
restricts the groups. The plain loopback listener is unchanged. The measurements are in
`core-runtime-notes.md` ("Serving identity and certificate pinning").

**Plain loopback listener (2026-10-14).** Asked for by an app's service: the agent CLIs it registers
`/mcp` with (Claude Code, OpenCode, Gemini CLI) trust no self-signed certificate, so HTTPS for other
Macs broke every local agent link, and a second `NFKInferenceServer` would build every model twice.

- `servesPlainHTTPOnLoopback` starts a second `NFKHTTPListener` on `plainLoopbackPort` (0 lets the
  system choose; `plainLoopbackListeningPort` reads the bound one), loopback-only, without TLS, and
  never advertised. Both listeners hand requests to the same `routeRequest:response:`, so models,
  residency, counts, keys, app routes, MCP sessions, and observation are one set. A request on it has
  `fromLoopback` set, so `loopbackExemptScopes` applies as it does on the main listener's loopback side.
- DNS rebinding (2026-10-14): TLS kept a browser page out, since a page on
  `attacker.example` re-resolved to 127.0.0.1 fails the handshake on a certificate that does not name
  it; a plain listener with every scope loopback-exempt would serve that page with no key. The rule:
  a loopback request whose `Host` names anything but `localhost`, 127.0.0.0/8, or `::1` (port optional;
  no `Host` passes) gets no exemption on any listener. It is served only with a key that opens the
  route, and is otherwise 421 (`NFKInferenceServerErrorMisdirected`) before routing. A browser cannot
  forge `Host`; agent CLIs send `localhost`; a reverse proxy that forwards a public `Host` presents a
  key, as the proxy advice already says. `/mcp` keeps its `Origin` check.
- `localBaseURL` and `localMCPURL` name the plain listener while it runs (a stable local endpoint
  whether TLS is on or off), otherwise the main one. `networkBaseURL` and `networkMCPURL` name the main
  listener by `gethostname()`, with `.local` added to a bare name; nil while stopped or `loopbackOnly`.
- `startWithError:` starts both or neither: a plain listener that fails to bind stops the main one and
  reports `NFKInferenceServerErrorListenFailed`. `stop` stops both, and `NFKHTTPListener.stop` waits
  (up to 2 s) for the listener's cancelled state, since `nw_listener_cancel` frees the port
  asynchronously: in the full suite a start on the just-stopped port failed with EADDRINUSE
  (2026-10-14), which a fixed-port restart (stop, change, start) would hit too. On a listener's own
  queue, where the cancelled state is delivered, stop skips the wait (a queue-specific key marks it).
- Tests: `NFKServerPlainLoopbackTests` (8): one model serving both listeners (counts shared, the main
  listener still pinned), the local URLs without the option, the network URLs, a taken plain port
  starting neither and a stop releasing it, keys and a revocation applying on both, an MCP session
  issued on one listener starting on the other, and, over hand-written requests (a URL session
  replaces `Host`), a foreign `Host` refused with 421 unless its key opens the route and `/mcp`'s
  `Origin` check.

**Request checks (2026-10-16).** A JSON value of an unexpected type, such as `{"stream": null}` or an
array where a flag goes, must never reach `boolValue` or another selector it does not answer: the
exception would end the process and every hosted model, and loopback needs no key.

- Field types: each JSON route declares its documented fields and their types (a dictionary such as
  `@{ @"stream": @"boolean", @"stop": @"string|array" }`), and `JSONBodyOf:response:wire:fields:`
  checks them through `NFKServedFieldTypeError` (`NFKServedRequestChecks.h`) after the parse. Nested
  values are checked where the parser reads them: chat messages, their tool calls and parts; Messages'
  `tool_choice`, `thinking`, `output_config`, `system` blocks, `stop_sequences`, and every content block
  (`is_error` included); Responses' `reasoning`, `text`, `tools`, and input items with their parts; the
  native `request`. A wrong type is `NFKInferenceServerErrorInvalidRequest` (10, 400), whose reason
  names the field's path. A `reasoning` item, which the route skips, is not read.
- Integers: a JSON integer stored as a signed integer passes, one stored unsigned passes up to
  `LLONG_MAX`, and one stored as a double passes when it has no fraction and lies in [-2^63, 2^63).
  2^63 is the first double past `LLONG_MAX`, so `integerValue` would overflow on it.
- Null is absent. OpenAI's, Anthropic's, and the Responses clients and SDKs send null for an unset
  optional parameter (`stream`, `temperature`, `stop`, `tools`, `max_tokens`), and those APIs accept
  it. `NFKServedValueTypeError` and `NFKServedFieldTypeError` pass null;
  `JSONBodyOf:response:wire:fields:` returns the body through `NFKServedWithoutNulls`, so a route reads
  a null top-level field as absent and never hands `NSNull` to a backend as a parameter; MCP strips
  null from `params`. A required field that is null is missing, and the parser's own missing-field
  refusal answers it (400). Nested nulls pass the type check and meet `isKindOfClass:` reads.
  `enqueue:` (and the MCP model-tool path) runs the request through
  `NFKServedRequestWithoutNullContractValues`, which drops a null under a contract key, since the
  native wire carries `NSNull` and an Objective-C backend would send it `doubleValue`; a null under any
  other key stays, as the wire round-trip test needs.
- Contract types: `enqueue:on:request:response:` refuses, through the run's completion handler and
  before it queues, an input or parameter whose value is not the kind `NFKModelValueTypeForKey` gives
  its key (text, number, integer, boolean, text list, messages). It runs before `fillDefaultsOf:`,
  so an alias's or preset's defaults are not checked. This catches a pass-through key (chat and the
  native route hand unconsumed fields to the backend), which an Objective-C backend would otherwise
  meet with `integerValue`. The embeddings route checks its parameters itself, since its run has no
  request. Form fields (transcription, image edit) go through `NFKServedFormValue`, which reads a
  contract key's text as its kind and refuses text that does not read.
- `model`: `modelNamed:error:` refuses a value that is not a string with InvalidRequest. A null
  `model` is absent and reaches the only hosted model, as a missing one does.
- Content-Type: a JSON route, and a POST to `/mcp`, reads its body as JSON whatever its Content-Type,
  so `curl -d` (form-urlencoded) and a missing type are served. A body that is not a JSON object is the
  route's 400. A browser's cross-origin request always carries an `Origin`, which the Origin check
  refuses.
- Origin: a `/v1` request whose `Origin` fails `NFKServedOriginIsAllowed` is
  `NFKInferenceServerErrorOriginRefused` (11, 403), checked before the key, so a key does not admit a
  page. A missing `Origin` passes, `null` fails, and a loopback origin passes. With `allowedOrigins`
  empty, an origin whose host is the request's `Host` passes; with it set, exactly the listed origins
  pass, compared as `scheme://host[:port]` without case or a trailing slash. `/mcp` applies the same
  rule and answers 403 with a JSON-RPC error without an id (-32600), as the Streamable HTTP transport
  prescribes, whose `data` carries `inferkit_domain` and `inferkit_code`. A reverse proxy that rewrites
  `Host` (nginx's default `proxy_pass`) makes a same-origin page's `Origin` differ from the `Host` the
  server sees; `allowedOrigins` names that page's origin.
- DNS rebinding: a rebound page sends an `Origin` and a `Host` that name the same attacker host, so
  the Origin check passes it. `refusalOf:scope:wire:`'s Host check stops it: a loopback request whose
  `Host` is not a loopback name needs a key (421 otherwise).
- Exceptions: the listener's block wraps `routeRequest:response:` (app routes run inside it), the
  run's completion and partial handlers are wrapped in `enqueue:`, and `NFKServedModel` wraps a
  backend's synchronous run, `submitInferenceJobForRequest:`, and the provider's build. Each answers
  `kNFKError_InferenceBackendFailure` naming the exception (500), or ends a begun stream. ARC code is
  not exception-safe, so an exception leaks what its frames held. `-[NFKHTTPResponse
  sendStatus:JSONObject:headers:]`, `NFKServedJSONString`, and the event writer check
  `isValidJSONObject:` first, since `dataWithJSONObject:` raises on a non-finite number.
- Job backends: work a job backend runs on its own queue is outside the server's `@try`.
  `NFKJobGuard.h` (private) gives the core's job backends `NFKJobRunGuarded` and
  `NFKJobDispatchGuarded`, which fail the job with `NFKJobExceptionError` when the work raises.
  `NFKRemoteLineStream` (`NFKRemoteTransport`) guards each line handler call, cancelling the task and
  handing the completion the exception's error, so every streaming backend's line handler is covered
  in one place. The completion runs exactly once, since a wrapper such as `NFKOllamaRunner`'s forwards
  it to a caller's completion: an exception it raises is caught and logged with `os_log_fault`
  (subsystem `com.inferkit`, category `transport`), and nothing calls it again. Each streaming job
  backend (OpenAI chat, completions, InferKit native, Responses, speech, image, transcription,
  Anthropic, Gemini generateContent, Gemini Interactions) runs its stream completion's body through
  `NFKJobRunGuarded`, so a raise there fails its job on its own path. `NFKOllamaRunner`'s pull
  completion only finishes its job with an error it builds. The queued paths of
  the Responses, speech, image, transcription, Gemini Interactions, Core ML language, async generation,
  and balanced backends dispatch through `NFKJobDispatchGuarded`; `NFKInferenceSubmit`'s run,
  `NFKSpeechRecognitionBackend`'s result handler, and `NFKPluginBackend`'s reply decoding run through
  `NFKJobRunGuarded` or their own `@try`. A plugin partial that raises while it is read is dropped.
  A third-party backend's own queues are its own responsibility, as `NFKInferenceServer.h` states.
- MCP model tools: the endpoint ran each `tools/call` on a global-queue worker, and a model tool
  waited there (`DISPATCH_TIME_FOREVER`) for a run that needed another worker, so about 64 concurrent
  calls starved the pool. `serveRequest:…toolStarter:` offers each call to the server's
  `startModelTool:arguments:request:completion:`, which, for an `NFKBackendTool` over an
  `NFKServedModelToolBackend`, checks the arguments, builds the request (the tool's `requestBuilder`
  or `defaultRequestForArguments:`), enqueues an `NFKServedRun`, and describes the result on
  completion, as `invokeWithArguments:` does. A model tool another server added starts in its owning
  server the same way. `NFKServedMCPExchange` collects a POST's replies in message order, filling a
  slot when a call ends, and answers when every slot is filled; a client that leaves cancels the
  started runs. Any other tool still runs on the worker. A message whose envelope (`jsonrpc`, `id`,
  `method`) or params are of the wrong type is -32600 or -32602, and 400 when it is the request's only
  message; a tool that raises is -32603. The in-process path
  (`-[NFKServedModelToolBackend runInferenceForRequest:error:]`, used by a tool loop in the app) still
  waits on a semaphore: its caller holds its own thread.
- Token counting stays in the model's run slot. The backend contract promises a count never overlaps a
  run of the same backend, and implementations rely on it: Gemma 3n's count builds an MLX array for a
  clip, Phi-4-multimodal's computes a clip's log-mel spectrogram in MLX, and DeepSeek's builds the
  vision graph, each on the thread the count runs on. A count for a model that is not resident also
  needs the build the slot starts. `NFKInferenceServer.h` states the wait.
- Tests: `NFKServedRequestChecksTests` (19): every stream flag and the nested flags (`is_error`,
  `disable_parallel_tool_use`, `include_usage`) as array, string, and object refused, and as null run as
  absent; every documented field of every JSON route with each non-null value not of its type refused,
  and as null read as absent, or as missing for a required field; a `model` that is a number, array,
  object, or boolean, and a null one that reaches the only model; integers at and past 2^63; null
  contract values on the native route dropped; nested messages and items; contract values on the chat
  and native routes, streamed and not; form fields; a JSON body under text/plain, form-urlencoded,
  multipart, and no Content-Type; the Origin rule and `allowedOrigins` behind a Host-rewriting proxy,
  on `/v1` and `/mcp`; a backend, a reply, and an app route that raise; malformed MCP messages alone
  and in a batch; 100 concurrent MCP model-tool calls under a 90 s deadline, on the server's own model
  and on another server's; and a batch of model-tool calls answered in order. Each refusal test then
  asserts that the server serves the next request. `NFKJobGuardTests` (5): a run
  `NFKInferenceSubmit` queues that raises, a stream whose line handler raises, a stream whose
  completion raises and runs once while the next stream is served, a remote backend whose stream
  completion raises and fails its job once, and a served job backend that raises on its own queue
  answered 500.

**Residency and unloading (2026-10-13).** Asked for by an app's service, which lists models without
keeping them in memory, and unloads idle ones.

- `addBackendProvider:forModelName:` hosts a model as a block that builds its backend.
  `NFKServedModel` holds `residency` (not loaded, loading, resident) on its lock. A run that arrives
  while the model is not resident joins `pending`, and the first one starts the build on a global
  user-initiated queue; later ones wait in the same queue. A finished build starts up to `limit`
  waiting runs. A failed one fails every waiting run with the provider's error unchanged (so its
  status mapping holds), records `load_error`, and returns to not loaded. Runs waiting for a build
  that will start them at once (up to `limit`) do not count against `maximumQueuedRunsPerModel`.
- Every unload goes through `unloadPassingTest:`, which releases the backend only when the model is
  provider-hosted, resident, and has nothing in `running` or `pending`, and takes the check and the
  release under one lock hold. The backend is released off the lock inside an `@autoreleasepool`, so it
  is gone before the runtime-cache release. `unloadModelNamed:` sets `unloadRequested`, which the end
  of the last run (or of a build) acts on, so an unload never cuts a run. `loadModelNamed:` clears it.
- `submitInferenceJobForRequest:modelName:` is the in-process entry to the same queue, beside the MCP
  tool path (`runRequest:onModelNamed:`, `startModelTool:`). It strips null contract values, checks the
  contract types, resolves the name with `modelNamed:`, fills the target's defaults, and calls
  `[target.model enqueue:]`, so build, admission, limits, `lastUsedAt`, and events are the route's. It
  skips the HTTP-only steps: `guardHandlersOf:` (needs a response), the disconnect and header providers,
  and the key and origin checks in `routeRequest`. The run's route is `NFKServerRunRouteInProcess`, its
  client address empty, its key nil. `NFKServedRun.startHandler` (called in `start:` after the Started
  event) moves the job to Running; `partialHandler` feeds `reportProgress:partialResult:`; the completion
  finishes the job unless the run ended with `NFKServedCancellation`, since a cancelled job is already
  terminal. The job's `cancellationHandler` cancels the run weakly; the run's completion holds the job
  strongly until the run finishes. Listener stop never reaches these runs, since only an HTTP
  disconnect cancels a run.
- An `addBackend:` model has no provider and is never unloaded; `unloadModelNamed:` answers NO. A model
  that is not resident reports `ready: true`, since `NFKRemoteInferKitBackend.prepareWithError:` and
  the balancer refuse a model that is not ready, and it describes the backend it last held (identifier,
  inputs, parameters, `modelInfo`), snapshotted when the build finished.
- The estimated wait of a model that is not resident adds the last build's duration (less the time
  this build has run), and is nil before any build has finished.
- Idle timeout = min(idle interval, pressure timeout). An idle interval of 0 (server or per model) is
  infinity. The pressure timeout is infinity below `memoryPressureOnset`; from the onset it runs
  linearly from the idle interval (or `pressureUnloadInterval` when idle unloading is off) at the onset
  to `shortestIdleUnloadInterval` at 1. The onset is inclusive, so the kernel's warning level (0.6)
  at the default onset (0.6) already applies `pressureUnloadInterval` to a model whose idle unloading
  is off.
- The default pressure is `NFKServedHostStatus.memoryPressureFraction`: the higher of the kernel's
  level (normal 0, warning 0.6, critical 1, read as the status route reads it) and the process
  footprint over `NFKHardwareProfile.recommendedWorkingSetSize`, clamped to 1.
- `unloadIdleModels` (the timer, every `residencyCheckInterval` on a utility serial queue, or the
  host) unloads every model past its idle interval, then of the models past only a pressure-shortened
  timeout, the least recently used one, at most once per `pressureUnloadHysteresis`. A falling pressure
  reading is held for the same interval, a rising one is taken at once. `unloadGracePeriod` counts from
  the build's end. `lastUsedAt` moves when a run takes or releases a slot and when a build finishes.
- After an unload the server asks each registered runtime class that implements the optional
  `NFKServingRuntimeStatus.releaseCachedMemory` to return its cache, from the residency queue and only
  when no hosted model has a run in flight or a build in progress, because an MLX cache trim frees
  buffers in-flight work still reads (`mlx-runtime-gotchas.md`). `NFKMLXGPU` implements it as
  `synchronize()` then `clearCache()`, and does nothing without the Metal library. Without it an
  unloaded MLX model's buffers stay in MLX's cache and the footprint does not fall.
- Relief (`relieveMemoryByteCount:completionHandler:`, on the residency queue) climbs four steps:
  (a) each idle model's conversation caches, through the backend's optional
  `releaseIdleConversationCaches`; (b) each idle model's cached experts, through
  `releaseExpertCacheByteCount:keepingByteCount:`, down to `expertCacheReliefFloor`, budget unchanged;
  (c) the runtimes' caches, only while no model is busy; (d) idle models, least recently used first,
  never pinned, busy, or within grace, each reported with `NFKServerModelEventReasonRelief`. (a) and (b)
  stop once they have freed the bytes asked, (c) always runs, and (d) runs only when (a) to (c) fell
  short. (c) runs after (a) and (b) because MLX parks the arrays they free in its buffer cache until
  `clearCache()`. It counts at most the `+cachedByteCount` the runtimes reported before (a), so a parked
  byte is counted once. The pressure branch of `unloadIdleModels` runs (a) to (c) for the held bytes of
  the model it would release, and keeps the model when they freed that much; the hysteresis then spaces
  the next attempt. Every read of a model's resident bytes goes through `heldByteCount`, under the model's
  lock, since a build writes them under it. A backend with a run in progress returns 0 from (b) at once
  (a try-lock on its generation lock). `NFKMLXReloadableBackend` implements both backend methods
  itself, so an unloaded model answers 0 and is never rebuilt by a relief call.
- Admission (`admitsModelsByMemory`, on by default) runs on the build's queue before the provider, under
  `admissionLock`, so two builds cannot each count the room the other takes. The need is a catalog
  model's estimated peak for its hosted load options, else the peak the model's last load measured; a
  first build of a provider model has none and is admitted. The held bytes are the other models'
  measured resident bytes plus what admission reserved for builds still under way (`admittedBytes`).
  The budget is `admissionMemoryBudget` (else this machine's), or the catalog's `memoryBudget` where the
  app set a smaller one on the catalog that builds the model, since the build's own fit check reads it.
  The accounting leaves the caches out, which keeps it independent of what else the process holds (an
  MLX test process's allocation counts earlier tests' buffers), so admission skips the conversation and
  expert steps, whose release no count would see. The fit:
  - a catalog model with a declared residency option at `automatic` takes the residency the planner
    chooses for the room the budget leaves, `byteCount − reserveByteCount − held`, every time, resident
    included (`admittedResidency`, which the catalog provider passes as `NFKModelLoadOptionResidency`).
    The build's fit check then passes: the planned peak fits the room, which is no larger than the
    catalog's budget. An estimate without a budget is staged, so admitting such a model on that peak and building it at
    `automatic` would let the catalog resolve it against the whole machine. The room budget is the least
    that holds the room, and the planned peak is held to the real budget again;
  - any other model fits when its peak plus the held bytes fits the budget with its reserve.
  The build runs inside `+[NFKModelMemoryBudget withCurrentBudget:perform:]` with the room budget
  (`admittedBudget`). The scope is a thread-dictionary entry that `currentBudget` answers on the build's
  thread. A catalog whose budget is the default and every MLX planner (`NFKMLXResidencyBudget.current()`:
  expert paging's cache, streamed layers, widened stages) then size the placement to the room admission
  measured. Work the build hands to another thread reads that thread's budget. A plugin that builds in
  its own process (the default, `plugins.md`) reads its process's budget, so it plans against the whole
  machine; the build request's `memoryEstimate` is made against the room where the catalog's budget is
  the default.
  When it does not fit, idle models go, least recently used first, with reason
  `NFKServerModelEventReasonAdmission`, only when the releasable models together cover the shortfall;
  then the runtimes' caches go unless another model is busy (the model being admitted has not begun to
  build); then the fit is tried again. The refusal is `NFKModelCatalogErrorDoesNotFit` with
  `NFKInferenceServerAdmissionModelsKey` listing each model that holds memory and its reason.
  `admissionWaitInterval` retries every 0.25 s until it passes, and a model removed meanwhile ends the
  wait with its not-served error. The runtime-cache release re-checks that no model is busy just before
  it, in relief after the model caches and in admission after the eviction. A run start takes no lock
  the release holds, so the check and the release are as close as `releaseRuntimeCachesWhenIdle`'s; MLX's
  `clearCache()` frees only buffers no array holds, so a run that starts in between loses no live data.
  A build clears `admittedBytes` in the same lock that makes it resident, so another admission never
  reads it as holding nothing.
- Status: each model's `residency` object (`state`, `unloadable`, `last_used` in seconds since 1970,
  `idle_timeout_seconds` when finite, `load_seconds`, `load_error`, `loads`, `unloads`, `resident_bytes`,
  `peak_bytes`) in both the status route and the `/models` entry; `NFKServerModelStatus` reads it. A
  server without it reads as `NFKServerModelResidencyUnknown`.
- Load figures (2026-10-15). `build` starts an `NFKServedLoadMeter` before it calls the provider: each
  registered runtime that implements the optional `allocatedByteCount`, `peakAllocatedByteCount`, and
  `resetPeakAllocatedByteCount` has its peak reset and its allocation read. After the build, a backend
  whose `residentByteCount` is above 0 gives both figures (the peak raised to at least the resident
  bytes). Otherwise the figures are the summed rise in allocation and in peak over the runtimes that
  read both times (a negative reading means unreadable and is skipped). A rise of 0 records nothing. The
  figures are stored on the model's lock in `buildEndedWithBackend:residentBytes:peakBytes:error:`, only
  when present, so they describe the last load that measured them and stay through an unload. A model
  hosted with `addBackend:` takes its backend's own figures. `NFKMLXGPU` implements the three members
  over `activeMemory`, `peakMemory`, and `resetPeakMemory`, reading -1 without the Metal library.
  Accuracy limits, one per cause:
  - The peak is one reading for the whole process, so overlapping loads and runs fall into each other's
    figures.
  - Arrays a loader leaves lazy for the first run are not counted.
  - MLX's cache release after an unload sees only the runs and loads of the MLX lifecycle backends, not
    MLX work a caller runs itself.
- Backend unload (2026-10-15). `unloadPassingTest:reason:` and `unloadIdleModels` call
  `NFKInferenceUnload` on each taken backend inside the `@autoreleasepool`, off the lock, before the
  release. The event order is unchanged: the Unloaded event is still reported on the model's lock in
  `takeBackendPassingTest:reason:`, before the backend's unload runs. A backend another object also
  holds (an app's reference, an MLX wrapper) frees its weights at that call.
  `retire` (a removed or replaced model) returns the backend it held, and `removeBackendForModelName:`
  and `host:` unload it off the lock. Runs in flight keep the backend, and since an unload never waits,
  the last of them frees the model. `host:` skips the unload when the new model holds the same backend.
- Tests: `NFKServedResidencyTests` replaces the server's clock (`uptimeProvider`, a private property
  the test declares in a category) and its pressure provider, and sets `residencyCheckInterval` to 0,
  so every timing is exact and no timer races the test. `NFKMLXModelInfoTests` checks that an unload
  empties MLX's cache. `NFKBackendLifecycleTests` (9) covers the protocol helpers, a backend's own
  figures, a registered test runtime's readings around a build, a model nothing measured, the unload
  call from an explicit, an idle, a removing, and a replacing unload, and the status reader; its runtime reads -1 outside its
  tests, since a registration is permanent. `NFKMLXLifecycleTests` checks an MLX model's figures through
  the server and that the server's unload reaches the backend.

**Observation (2026-10-13).** An app's service shows runs, loads, clients, and connected agents without
polling its own status route. `NFKServerObservation.h/.m` holds the delegate protocol and the event
classes; the classes' setters are in `NFKServerObservationPrivate.h`, a class extension the server
imports.

- Delivery: every event is built on the thread where it happened and dispatched to `delegateQueue`
  (a serial utility queue of the server's, or the host's), so a serial queue sees them in order. An
  event is built only when the delegate implements its method. The delegate is `atomic, weak`.
- Runs: `NFKServedModel.runObserver` reports a start from `start:` once the run passed its cancelled
  check (`run.began`), and an end from `run:endedWithResult:error:`, and an end without a start for a
  refused run (queue full), a run whose build failed, and a run of a removed model. A run cancelled
  while queued ends through `start:`'s cancelled branch, so it reports Cancelled with duration 0. Each
  run carries a UUID, the request path, the client address, and the key name (set in
  `enqueue:on:request:response:`). The wait and duration use the server's clock, so a test clock
  shapes them too.
- Models: `modelObserver` reports Loaded or LoadFailed from `buildEndedWithBackend:error:` before the
  waiting runs start (so a load precedes the runs it admits), with the build's reason recorded when it
  began (`beginBuildIfNeededFor:`: Request from admission, Explicit from `loadModelNamed:`), and
  Unloaded from `unloadPassingTest:reason:` (Explicit from a requested unload, Idle and Pressure from
  `unloadIdleModels`' two passes) and from `retire` when a resident model is removed or replaced.
  A build that ends after its model was removed reports nothing.
- Clients: `NFKHTTPConnection` counts its requests, and `NFKHTTPRequest.firstOnConnection` marks the
  first. The server reports a client when that request passes the key check, so a connection whose
  first request is refused reports nothing. A keep-alive client is one event.
- `currentStatus` wraps `statusJSONObject`, the dictionary the status route serializes, in
  `+[NFKServerStatus statusWithJSONObject:]`, so the in-process reading and the route cannot drift.
- The delegate protocol is `NS_SWIFT_SENDABLE`; measured with the isolation probe, a main-actor
  conformance runs on the delegate queue without a trap, and traps without the attribute.
- Tests: `NFKServerObservationTests` (8): a run's two events and a failed run, a refused run with no
  start, the seven model events of a load/unload/idle/failed-build/removal sequence in order, a
  pressure unload, one client event for two keep-alive requests with the key's name and scope, the
  delegate queue, the snapshot against the route, and a server that has not started (no start date,
  no uptime).

**MCP sessions (2026-10-13).** Per the Streamable HTTP transport (2025-06-18 and later), asked for so
an app can list the agents connected to its `/mcp` and see them leave.

- `initialize` (alone or in a batch) issues an id (a UUID, returned as `Mcp-Session-Id` on that reply)
  and holds a pending record in `NFKServedMCPSessionStore` (private, in `NFKServedMCP.m`) with
  `clientInfo.name`, `clientInfo.version`, the negotiated `protocolVersion`, the client address, and
  the key name. An `Mcp-Session-Id` sent with `initialize` is ignored: initialize always issues a new
  id.
- Decision: the session starts at the first POST or GET carrying the id under the same key (a
  conforming client sends `notifications/initialized` with it at once). Only then is it listed in
  `MCPSessions` and reported to the delegate, so a client that never echoes the id leaves no session
  and fires no event. A pending record lapses after 60 s, or the idle timeout when that is shorter and
  positive, even with the idle timeout off; at most 256 wait, and one more drops the oldest. A DELETE
  of a pending id is 204 with no event; a revocation and a stop discard pending records.
- The start and end events are queued under the store's lock, so a session's end is never reported
  before its start. `openStream` installs the stream's `disconnectHandler` before publishing the
  stream and clears it when the client already left, so a drop in between cannot leave a dead stream.
- A later request with an id: an unknown or ended id, or one started under another key name, is 404
  (the spec's signal to initialize again). Decision: a request without an id is served statelessly,
  since the spec lets a server not require sessions, and clients that drop the id keep working. A GET
  without an id is 405 (`Allow: GET, POST, DELETE`), which the TypeScript SDK reads as "no stream
  offered"; a DELETE without one is 400.
- GET with an id opens the event stream (200, `text/event-stream`, the id echoed) and writes the SSE
  comment `: open` at once, since `NSURLSession` delivers a streamed response to its delegate only
  when body bytes arrive (measured 2026-10-14: with pings off, the response never reached the client).
  A second GET replaces and closes the first. The store's timer, on its own serial utility queue, runs while an
  active session has a ping or idle interval or a pending record waits, starts or stops whenever a
  session or a setting changes, and ticks at a quarter of the shorter of `MCPPingInterval` and
  `MCPSessionIdleTimeout` (within 10 ms and 1 s). Each tick sends `{"jsonrpc":"2.0","id":
  "inferkit-ping-<n>","method":"ping"}` on every stream due one, and ends a session with
  `MCPMissedPingLimit` pings outstanding. A POSTed JSON-RPC response whose id starts with
  `inferkit-ping-` clears the count (it is acknowledged 202, like any response). Pings off (0) leave a
  session with an open stream to end only by DELETE, the host, a revocation, or a stop.
- A session with no stream ends after `MCPSessionIdleTimeout` without activity (a request starting or
  ending, a ping answer, the stream closing); a request still in flight keeps it. Defaults: idle 1800 s,
  ping 30 s, 3 missed pings.
- A session also ends on DELETE (204), `endMCPSessionWithIdentifier:`, `removeAPIKeyNamed:` of the key
  it started with, and `stop`. Ending one closes its stream with the chunked terminator; the stream's
  `disconnectHandler` only fires for a client that left first, which marks the stream closed and starts
  the idle clock.
- The HTTP connection's idle timer only closes a connection with no reply pending, so an open stream
  is never closed for idleness; pings are what detect a client that went away without closing.
- In process: `MCPSessions` (snapshots, oldest first) and the delegate's start and end events; the
  status route does not list sessions, since their key names stay in process (the scoped-keys decision).
- Tests: `NFKServedMCPSessionTests` (9): the issued id and client info, a client that never echoes the
  id, unknown ids on every method, DELETE, idle expiry, the host's end and a stop, answered pings
  keeping a session past its idle timeout and missed ones ending it and closing the stream, raising an
  interval starting the timer, and a session bound to its key and ended by the key's revocation. The
  expiry tests drive the store's injected clock (`uptimeProvider`) and call its sweep, so no
  wall-clock interval decides them. `NFKServedMCPTests`' bare GET expects `Allow: GET, POST, DELETE`.

**The caller of a tool call (2026-10-31).** Asked for by an app that carries messages between the
coding agents connected to its `/mcp`: a tool must tell its callers apart, and an argument the caller
writes can be spoofed.

- `NFKServedMCPSessionStore`'s `callerOfRequest:session:` builds one `NFKToolCaller` per POST, reading
  the session record's id, client name, and version on the store's lock. A request without
  `Mcp-Session-Id`, or a batch whose `initialize` issues the session, carries nil in those three. The
  key name comes from the request, so it is set without a session too.
- Decision: the caller's headers leave out `authorization`, `proxy-authorization`, `cookie`,
  `x-api-key`, and `x-goog-api-key`. The key name identifies the key, and a tool has no use for a
  secret; a cookie reaches `/mcp` from a localhost page the Origin check admits. Every other header passes, so an app
  that launches an agent names it with a header of its own in the agent's MCP config.
- The endpoint offers a call to the server's `toolStarter` (model tools) first, then starts it through
  the tool. `replyTo:` answers only an unknown tool's call. A start handler's cancel block joins the
  exchange's cancels; `fillSlot:` ignores a second completion.
- Start handlers exist for a call that waits minutes (an inbox wait). On a worker it would hold a
  global-queue thread for the whole wait, and about 64 such waits starve the pool, as model tools did
  before the tool starter.
- The plugin registry's in-process tool wrapper forwards the caller to the plugin's own tool. A plugin
  process's tool and a C library's tool receive it too (`plugins.md`, "Tools").
- Tests: `NFKInferenceToolTests` (4 for the caller), and `NFKServedMCPSessionTests` (3): two sessions
  under one key each reaching the tool with their own caller and header, and a call without a session;
  a subclass reading the session; a batch of start-handler calls starting together, answering in batch
  order, and a client that leaves cancelling its started call.

**Hosting updates (2026-10-13).** Asked for by an app's service, which restarts the same server for a
port or exposure change and pins models its user marks.

- `maximumConcurrentRunsPerModel` and `maximumQueuedRunsPerModel` have setters that apply the pair to
  every hosted model (`applyLimit:queueLimit:`), and `host:` applies them again after inserting a model,
  so a value set while a model was being made reaches it. A raised limit starts waiting runs at once
  through `takeStartableRuns`, the one drain the build's end and a run's end also use. A lowered limit
  cancels nothing: the admission test (`running.count < limit`) keeps later runs waiting until enough
  running runs end. A lowered queue limit refuses only later arrivals; runs already queued beyond it
  stay queued.
- The wait estimate with more running runs than the limit drops the soonest-ending surplus, since the
  first slot opens only when the surplus and one more run have ended.
- `stop` closes the listener and keeps everything else (models, residency, counts, tools, the residency
  timer); `startWithError:` builds a new listener from the current settings. The status route's
  `started` is the latest start and is absent before the first (`NFKServerStatus.startDate` nil);
  `uptime_seconds` is 0 while the server is stopped. `unloadIdleModels` takes the backends out under
  `residencyLock` and releases them after leaving it, so an MLX teardown does not hold the status route
  or the pin and idle accessors. A model's load and unload events are enqueued on its own lock, where
  its residency changes, so a request that rebuilds a model during another's teardown cannot reach the
  delegate's serial queue ahead of the unload. The unload handler, which returns the runtimes' caches,
  runs after the release.
- Pinning is by name, like the per-model idle intervals, under `residencyLock`: a pinned model is
  skipped by `unloadIdleModels`, its idle timeout is INFINITY (so `idle_timeout_seconds` is absent), and
  `unloadModelNamed:` still unloads it. The residency object carries `pinned`, which
  `NFKServerModelStatus.isPinned` reads. Pinning builds nothing; the host loads a pinned model itself.
- Tests (`NFKServedResidencyTests`): raising and lowering the concurrency limit with gated runs, lowering
  the queue limit with runs queued past it, a stop and two starts of one server across a
  loopback/network/advertising change, and a pinned model under idle and full pressure.

**Scoped keys (2026-10-13).** The server holds a set of named keys, each opening a set of
`NFKServerKeyScope`s, for an app service's per-client keys (a balancer, an agent, its own app API).

- Scopes: Inference (every `/v1` route but status, unknown `/v1` paths included), Status
  (`/v1/inferkit/status`, so a balancer or dashboard key reads load without running anything), MCP,
  and AppRoutes (the app's prefixes and every other path no route claims, which then 404s).
  `NFKServerKeyScopeAll` is the OR of the four, not `NSUIntegerMax`, so `requiresAPIKeyOnLoopback`
  can compare against it.
- `apiKey` is a computed property over the key named `NFKInferenceServerDefaultAPIKeyName`
  (`default`): setting it adds that key with every scope, nil removes it, and reading returns that
  key's value whatever its scopes. `requiresAPIKeyOnLoopback` is computed over `loopbackExemptScopes`:
  YES empties it, NO fills it, and it reads YES when any scope needs a key on loopback. A loopback
  client exempt from a scope passes whatever it presents.
- Matching: the presented token's SHA-256 digest is compared in constant time with every key's
  digest, without stopping at a match, so neither the length of a guess nor which key matched shows in
  the timing. The first matching name in
  sorted order wins. The keys are read under their lock on each request, so a revocation applies to the
  next request; a streamed reply already authorized finishes.
- The routing order: trim the path, find its scope and the app prefix that claims it, check the
  key for that scope, then dispatch. The matched key's name is stored on `NFKHTTPRequest.keyName` and
  reaches app routes as `NFKServerRouteRequest.keyName`.
- Decision: neither key values nor key names are reported over HTTP, in the status route or in a
  refusal, since a client with only the Status scope would otherwise learn the server's key inventory.
  `apiKeyNames` and `scopesForAPIKeyNamed:` list them in process. The Bonjour `auth` entry still
  follows `requiresAPIKey`.
- Refusals: no key or an unknown one is 401 (`NFKInferenceServerErrorUnauthorized`, `WWW-Authenticate:
  Bearer`); a held key without the route's scope is 403 (`NFKInferenceServerErrorInsufficientScope`,
  `WWW-Authenticate: Bearer error="insufficient_scope"`), as RFC 6750 specifies.
- `startWithError:` refuses with `NFKInferenceServerErrorAPIKeyRequired` when another machine needs a
  key or any scope needs one on loopback, and no key is set.
- Tests: `NFKServerKeyTests` (5): each scope and a two-scope key against one route of each scope, a
  revocation and a replaced key, per-scope loopback exemption and the legacy property, the start check,
  and `apiKey` as the default key.

**App routes (2026-10-13).** An app's service serves its own HTTP API beside the models, on the same
port, TLS identity, Bonjour name, and keys. `addRouteForPathPrefix:handler:error:` registers a handler
under a prefix; `NFKServerRoute.h/.m` holds the public request and response classes and the prefix
rules.

- Prefixes are normalized to one leading and one trailing slash. Refused with
  `NFKInferenceServerErrorInvalidConfiguration`: no leading slash, the root, an empty, `.`, or `..`
  segment, and a first segment of `v1` or `mcp` in any case. `/v1beta/` is the app's: the server's own
  base test is `/v1` exactly or `/v1/…`, which the routing uses too.
- Routing order: the key check, `/mcp`, the `/v1` routes, then the app routes by the longest matching
  prefix (`/myapp/admin/` before `/myapp/`; a prefix matches whole segments, so `/myapp/administer`
  is `/myapp/`'s), then 404. A path under `/v1` that no server route answers stays a 404 of the
  server's.
- The handler runs on the request's global user-initiated queue, the same one the server's routes run
  on. `NFKServerRouteResponse` forwards to `NFKHTTPResponse`, whose writes may come from any thread and
  whose first reply wins; a handler that never replies holds the connection until the client leaves
  (`disconnectHandler` fires then). Both classes are `NS_SWIFT_SENDABLE`.
- `NFKHTTPResponse.disconnectHandler` is read and written on the reply's lock. One set after the client
  has gone runs at once, so a run queued (`enqueue:on:request:response:`) or a stream opened for a
  client that already left is cancelled or closed; one set after the reply ends is not kept, so a
  handler that captures its reply forms no cycle.
- `NFKHTTPRequest.clientAddress`: `inet_ntop` of the peer endpoint, an IPv4-mapped IPv6
  address printed as IPv4. A loopback client over `localhost` reads `::1`.
- The body limit is the listener's (`maximumRequestBodyBytes`): an oversized body is a 413 before
  routing, so the handler never sees it. The reason-phrase table gained 201, 202, 301, 302, 304, and
  409 for app replies; an unlisted status still writes "Status".
- Tests: `NFKServerRouteTests` (9), over NSURLSession on a loopback port, two of them a finished
  reply releasing a disconnect handler that captures it and a handler set after the client left
  running at once.

**Presets and aliases (2026-10-15).** The server hosts catalog models through the build entry and
serves them under `model@preset` names and aliases.

- The build refuses a combination that does not fit.
- A suggested preset that sets only request defaults resolves without being added.
- An MCP tool-name collision is refused.
- Hosting: `addModelWithIdentifier:options:catalog:forModelName:error:` resolves the identifier
  (`identifier@preset` through the descriptor's own presets, the catalog preset's load options and
  request defaults merged under the given options) and the options at every stage now, so an unknown
  model (`NFKModelCatalogErrorUnknownModel`) or a bad value (`InvalidOptions`) hosts nothing. The
  machine and the budget are the build's: the provider block calls
  `backendForModelIdentifier:options:error:` with the descriptor's identifier and the merged options on
  every build, so a reload reapplies them and a model that does not fit records `DoesNotFit` as its
  `load_error`. A nil catalog is `modelCatalog` (default `sharedCatalog`). The selector carries `error:`,
  which the item's sketch left out, because the add validates.
- `NFKServedModel` keeps `catalog`, `descriptor`, `givenOptions`, `hostedLoadOptions` (the load-stage
  subset of the resolved options), `loadKey` (`canonicalLoadOptionsKey:` of that subset), and, for a
  preset's model, `baseModelName`, `presetIdentifier`, and `requestDefaults`. They are set before
  `host:` and never change, so they are read without the model's lock.
- `addPreset:forBaseModelName:error:` keys by (base, `loadKey`):
  - no load options → an alias `base@preset` of the base with the preset's request defaults;
  - load options → the base's given options with the preset's merged over them make a candidate model,
    and its key is compared with the base's, then with the base's other preset models'. Equal → an alias
    of that model. None equal → the candidate is hosted as `base@preset` with its own load and
    residency, and the preset's request defaults on the model.
  The comparison covers the load stage only, so a preset whose request defaults name the context length
  stays an alias. A preset alias resolves with its own base, preset, and defaults, so two presets with
  equal load options keep their own request defaults. A
  re-add replaces the alias or model under the name; a hosted model that is not this preset's is
  `NFKInferenceServerErrorNameConflict` (9, new). The request defaults are checked at the request stage
  first (`InvalidOptions`). A load-option preset on a model not hosted from a catalog is
  `InvalidConfiguration`. `baseModelIdentifier` is not read: the base is the hosted name given.
- Aliases: `addAlias:forModelName:requestDefaults:error:` needs a hosted model and refuses a hosted
  model's name. `host:` removes an alias under the name it hosts, so the newer name wins. An alias whose
  model is removed stays and answers 404 until a model is hosted under that name again. Aliases live
  under the `models` lock. `aliasNames`, `modelNameForAlias:`, `removeAlias:`.
- Resolution (`modelNamed:error:`, the one place, now returning a private `NFKServedTarget`: model,
  name as asked, base, preset, request defaults):
  1. `models[name]`, then `aliases[name]`.
  2. `NFKModelNameSplitAtPreset` at the last `@`, accepted only where the left side is a hosted model
     with a descriptor and the right side is a preset of it with `suggested` YES and
     `changesLoadOptions` NO. Server presets never need the split: each is registered under its full
     name.
  3. Otherwise not found with the whole name in the message, so `claude-3@20240620` passes through.
  The defaults stack: the model's own (a preset model's), then an explicit alias's or a suggested
  preset's over them; a preset alias's replace them. `enqueue:on:request:response:` fills them into
  `run.request` (the request's own parameters win) and, for a run with `work` (embeddings, token
  counts), wraps the backend the work receives in an `NFKDefaultedBackend`.
- Reporting:
  - Every run reply carries `X-InferKit-Base-Model` (a preset's base, an alias's model, or the model)
    and `X-InferKit-Preset` when one applies; `NFKServerLoad.baseModelName` and `presetIdentifier`
    read them.
  - OpenAI, Anthropic, and Responses replies name the model as asked.
  - The native reply, and the streamed `result` event, add `model`, `base`, `preset`, and `loadOptions`
    beside `result`.
  - A model's description (status and `/v1/models`) adds `catalogModel`, `loadOptions` (the resident
    backend's `loadOptionValues` when it reports them, else `hostedLoadOptions`), `base`, `preset`,
    `requestDefaults`, and `aliases`. `GET /v1/models` lists the aliases beside the models (both wires);
    `GET /v1/models/{name}` resolves any name, a suggested preset included, and adds the name's base,
    preset, and defaults. The status route adds a top-level `aliases` array (name, model, base, preset,
    requestDefaults). Suggested presets are not listed; the catalog route lists them.
  - `NFKServerModelStatus` gains `catalogModelIdentifier`, `loadOptions`, `baseModelName`,
    `presetIdentifier`, and `aliasNames`; `NFKServerStatus` gains `aliases`.
- MCP: `addToolForModelName:outputModality:purpose:error:` adds an `NFKBackendTool` named
  `NFKModelToolName(modelName)` whose backend (`NFKServedModelToolBackend`, private, holding the server
  weakly) resolves the name on each call and waits on a semaphore for a run enqueued on the model with
  route `/mcp`, so the tool shares the model's queue, limits, counts, and preset defaults. A queued run
  always finishes (it runs, fails with its build, or fails when its model is removed), so the wait has
  no deadline. `modelToolNames` (tool → model, under the `servedTools` lock) is the table: a second
  model whose tool name is already a served tool's is refused with `NameConflict`, a re-add for the same
  model replaces its tool, and `addTool:` or `removeToolNamed:` of that name drops the entry. A model
  is not a tool until one is added; hosting alone lists nothing over MCP.
  - A model hosted from the catalog (its `NFKServedModel.descriptor` set) gets a schema, a description,
    and a `requestBuilder` from `NFKServedModelTool.m` (2026-10-26). Input ports and request-stage options
    become properties; a `file-or-folder` option is left out. The target's `requestDefaults` (a
    preset's or an alias's) replace an option's default and keep a required option out of `required`.
    Option arguments resolve through `resolvedOptions:stage:` (request stage), and only the keys the
    call names reach the request, so an option it leaves out takes the model's or the preset's default
    in `fillDefaultsOf:target:`.
  - File arguments decode from a `data:` URL (`NFKServedDataURLBytes`; an image to a pixel buffer, other
    files to a temporary file read by `NFKValueCoding valueOfType:fromFileURL:`) or the tagged form
    through an inline `NFKInferenceWireCoding`. A plain string is refused as a possible path. A tagged
    file value must carry its bytes: its file has to be one the decoder wrote, because a tagged entry
    with only a `path` decodes to an asset without reading anything.
  - The backend keeps each request's decoded files in a weak-key, identity map table until the run
    takes them. Both call paths (`runRequest:onModelNamed:temporaryFiles:error:` for an in-process
    invoke, `startModelTool:` for `tools/call`) remove them before the caller hears the answer.
    `NFKServedRun.temporaryFiles` removes them only after the completion handler, which let a caller see
    them still present.
- Routes: `GET /v1/inferkit/catalog` writes `manifestDataWithError:` of a catalog of `modelCatalog`'s
  descriptors plus each hosted model's descriptor from another catalog. `POST /v1/inferkit/estimate`
  takes `{model, options}`: a hosted catalog model starts from the load-stage subset of its given
  options, else a catalog name (with `@preset`) from the preset's load options; the body's options
  override. It answers `estimate` (judged against `NFKModelMemoryBudget.currentBudget`), `constraints`
  (`constraintsForOptions:memoryBudget:`), `budget`, `options`, and `catalogModel`. Both take the
  inference scope. `NFKModelCatalogErrorDomain` errors are served as 400 (`InvalidOptions`), 404
  (`UnknownModel`), else 500. The estimate follows `reportsHostDetails` as the status route does: with
  NO it is computed without a budget (resident and peak bytes, components, resolved options; `fits`
  YES, no `reason`), and the reply leaves out `budget` and `constraints`, whose reasons quote the
  budget. `fetchMemoryEstimateForModelNamed:options:constraints:error:` then returns nil constraints.
- Hardware: the status route's `host.hardware` is `NFKHardwareProfile.currentProfile.dictionaryRepresentation`
  (left out with the rest of `host`); `NFKServerHostStatus.hardwareProfile` reads it through
  `profileWithDictionary:`, and `NFKRemoteInferKitBackend` reads it with
  `fetchServerHardwareProfileWithError:` (`kNFKError_InferenceUnsupported` when the server leaves host
  details out), the catalog with `fetchModelCatalogWithError:`, and an estimate with
  `fetchMemoryEstimateForModelNamed:options:constraints:error:`.
- Tests: `NFKServerPresetTests` (15), over HTTP on a loopback port with a test engine whose backend
  answers with the parameters it received and the mode it was built with: a catalog model built on
  first request, the add's checks and a catalog preset, a request-default preset sharing the base's
  backend, a load-option preset as its own model, presets keyed by load options sharing one model with
  their own defaults, a suggested preset resolving unadded (and a load-option or unsuggested one
  refused until added), `claude-3@20240620` whole, the preset refusals, an alias, the reply fields and
  headers on the chat and native routes and the model list, the MCP tool table and its collision, the
  catalog route, the estimate route under both `reportsHostDetails` settings, and the hardware
  snapshot.

**Sendable blocks (2026-10-13).** An app's Swift 6 service (`-default-isolation MainActor`) trapped in
`_swift_task_checkIsolatedSwift` → `dispatch_assert_queue_fail` when the server called a provider
closure written inline: the block type was not Sendable, so Swift inferred the closure main-actor
isolated and checked the queue when the server called it on its own. Every block InferKit calls off the
caller's queue is `NS_SWIFT_SENDABLE` (written `(^ NS_SWIFT_SENDABLE)` in a parameter,
`(^ NS_SWIFT_SENDABLE name)` in a typedef or property), which imports as `@Sendable` and leaves the
closure nonisolated. The attribute changes nothing for Objective-C callers or overriders. The audit:

- Server: `NFKServedBackendProvider` → a global user-initiated queue; `loadModelNamed:`'s handler → a
  global user-initiated queue; `memoryPressureProvider` → the residency queue, a request's queue, or
  the reader of `memoryPressure`.
- `NFKInferenceJob`: `completionHandler` → the thread that finished the job; `progressHandler` → the
  reporting thread; `cancellationHandler` → the thread that calls `cancel`.
- Tools: `NFKToolHandler`, `NFKBackendToolRequestBuilder`, `NFKBackendToolResultDescriber` → the
  invoking thread (a loop's thread, the MCP route's global queue); `NFKToolLoop.approvalHandler` and
  `invocationHandler` → the loop's thread.
- Completion handlers on a background queue: `NFKRemoteModelCatalog`, `NFKRemoteProvider` (local
  providers, first local provider, models, Bonjour discovery), `NFKServerStatus` fetches, `NFKHFHub`
  download, `NFKComputePlan` (Core ML's queue), `NFKSpeechRecognitionBackend` authorization (an
  arbitrary thread).
- `NFKSubprocess`: `lineHandler`, `standardErrorLineHandler`, and `stateHandler` → the subprocess's
  event queue; `stopWithCompletionHandler:`'s handler → the same queue.
- Transport seams: `NFKRemoteTransport`'s stream (line handler and `NFKRemoteStreamCompletion` on the
  session's delegate queue, the returned cancel block on the cancelling thread) and every backend's
  `streamRequest:lineHandler:completionHandler:` override point; `NFKOllamaRunner`'s pull seam.
- `NFKRealtimeSession`: the seven handler properties and the `NFKRealtimeSocket` open handlers → the
  socket's queue.

Not annotated: blocks InferKit calls synchronously on the caller's thread, and notifications
(`NFKPinnedServers` posts on the thread that changed the pins). `NFKServedBackendBuilder` is the
throwing Swift form of the provider: a protocol (Swift cannot write a throwing `@convention(block)`
closure, and a pure Objective-C target ships no Swift overlay) whose method imports as
`backend(forModelName:) throws`. The protocol itself is `NS_SWIFT_SENDABLE`; measured with the probe
below, a conformance declared in main-actor code then runs nonisolated, and without the attribute the
same conformance traps. `Tools/swift-isolation-probe/run.sh` compiles `main.swift` as Swift 6 with
`-default-isolation MainActor` against the built core and calls each kind of block from InferKit's
queues; it exits 0, and the same file against headers stripped of the attribute exits with SIGTRAP
(133) at the first provider. `SwiftExamples` stays in Swift 5 mode (tools version 5.9), where the
isolation check is not emitted, so its `testServingModelsBuiltOnDemandFromMainActorCode` pins the
imported shapes and the probe pins the behavior.

Errors carry `inferkit_domain`, `inferkit_code`, and `inferkit_user_info` beside the OpenAI `message`,
`type`, and `code`. The transport takes an `NFKInferenceErrorDomain` code from that body over its
status reading, and the native client rebuilds the whole `NSError`. Status mapping: not ready 503,
missing input, unsupported, unreadable input, and refused 400, rate limited 429 (with `Retry-After` from
`NFKRemoteErrorRetryAfterKey`), upstream unreachable 502, other failures 500, unknown model 404,
missing or unknown key 401 with `WWW-Authenticate: Bearer`, a held key without the route's scope 403
(`NFKInferenceServerErrorInsufficientScope`) with `WWW-Authenticate: Bearer error="insufficient_scope"`
as RFC 6750 specifies, a loopback request naming another host without a key that opens the route 421
(`NFKInferenceServerErrorMisdirected`), a full queue (`NFKInferenceServerErrorBusy`) 503 with `Retry-After`. The transport retries that 503 only when the
`Retry-After` is within `maximumRetryDelay` (8 s by default).


**Reply and body hygiene on the client side (2026-12-22).** An audit found the client backends ending
the process on values a provider or a caller controls. Four rules came out of it, and a new backend
keeps all four.

- A body built from the caller's request encodes through `+[NFKRemoteTransport JSONDataWithObject:error:]`
  (`NFKRemoteTransportPrivate.h`). `NSJSONSerialization` raises on a NaN, a date, or any object that is
  not JSON, and `request.parameters` can carry each. The helper returns nil with
  `kNFKError_InferenceMissingInput`. A body made only of values parsed from a reply may use the
  serializer directly. The helper writes escaped slashes. The MCP stdio path writes them unescaped, so
  it checks `isValidJSONObject:` and keeps its own encoder.
- A scalar read from a reply goes through `NFKRemoteNumber` or `NFKRemoteBool`. JSON `null` parses to
  `NSNull`, which answers neither `boolValue` nor `integerValue`, and providers send `"has_more": null`
  and `"done": null` in ordinary replies.
- A 200 reply or a stream event whose body reports an `error` is a failure, tested with
  `NFKRemoteReportsError`: a dictionary with an entry or a non-empty string. A null, `{}`, `""`, and
  `false` report nothing. Gateways and several providers report a refused or failed generation that
  way, and reading the body as a result returns empty text with no error. A stream checks it before
  it dispatches on the event type, since an error event may carry no type.
- A paging loop ends when the cursor it receives is one it already sent, and returns what it read.
  A listing that repeats its cursor otherwise never returns.

`NFKAsyncGenerationBackend` bounds its polling with `pollTimeout` (1800 seconds; zero or less waits
without limit). The loop reads the status, ends on success or failure, and otherwise fails the job once
the deadline has passed, so the read at the deadline still counts. The wait between reads is the smaller
of `pollInterval` and the time left. The time is read from `CLOCK_MONOTONIC`, which counts through sleep
and ignores a change of the wall clock. A test of an unfinished job sets both to a few hundredths of a second.

`NFKAsyncGenerationBackend` adds two of its own. A subclass that drops an input it cannot encode names
it in `inputErrorForRequest:` (a class-extension hook), which runs before the submit;
`errorForImagesUnderKey:ofRequest:` checks that each image converts without encoding it. A failure found
while reading a finished response is recorded on that response dictionary with `recordFailure:forStatusResponse:`,
because `resultFromStatusResponse:outputModality:` returns no error and jobs on one backend run at once.
