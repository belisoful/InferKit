<!-- Auxiliary reference for AGENTS.md / CLAUDE.md. This file holds the accumulated maintainer
notes that used to live inline in those files; the agent guidelines point here. Add new notes on
this subject to this file, not to AGENTS.md / CLAUDE.md. Keep the Documentation Style rules. -->

# MLX models: language models

The dense decoder and its generation runtime, the hybrid decoder, Qwen4-Exp, DeepSeek, rotary scaling, chat templates.

A `.checkpoint` (bf16) load of the dense decoder, Granite 4.0-H, and the Mamba-2 mixer places its
roundings as transformers does at bf16 (`NFKMLXReferenceRounding`; the method is in
`mlx-parity-checklist.md`, "Half precision against the half-precision reference"). The fused
`MLXFast.RoPE` and fused attention rounded once where transformers rounds its tables, its scores and
its probabilities, and `silu` rounded twice where torch rounds once: Qwen3-0.6B's first layer, run on
the reference's own bf16 input, sat at the reference's whole bf16-versus-float32 distance and now sits
at 0.0006 of it. MLX's fused `RMSNorm` rounds twice, which is what a Llama-style norm does, so it
stays. The multimodal M-RoPE tables were float32 and promoted a bf16 layer to float32; they now take
the queries' type. The Granite Speech, Qwen3-VL, Voxtral and Mistral decoders run through the same
attention and feed-forward.

- Token counts (2026-10-15): the language backends implement the core protocol's optional
  `tokenCountForRequest:error:`, each in its own file, counting through the function its run builds
  the prompt with, so the count is the run's reported input tokens, chat template, tools, and media
  tokens included. It runs no decoder and takes no generation lock.
  | Backend | Shared prompt function | Equality test on random weights |
  |---|---|---|
  | `NFKMLXLanguageBackend` (release directory, GGUF) | `preparedPrompt(for:tokenizer:)` | yes |
  | `NFKMLXDecoderBackend` (the hybrid decoder, Qwen4-Exp) | `prompt(for:)` | yes |
  | `NFKMLXGemmaBackend` | `toolPrompt(for:)`, then `tokens(for:)` | yes |
  | `NFKMLXGemma3Backend` | `promptTokens(for:)` | yes |
  | `NFKMLXGraniteBackend` | `templatePrompt(for:)`, then `tokens(for:)` | yes |
  | `NFKMLXNemotronBackend` | `toolPrompt(for:)`, then `tokens(for:)` | yes |
  | `NFKMLXDeepSeekBackend` | `preparedPrompt(for:)`, the picture's span expanded by `images.expanded` (the vision tower's graph is built, not evaluated) | yes |
  | `NFKMLXMambaBackend` | `prompt(for:)` | no: needs a Mistral tokenizer |
  | `NFKMLXGemma3nBackend` | `prompt(for:)` (fixed soft-token runs for an image or a clip) | no: no small build |
  | `NFKMLXPhi4MMBackend` | `inputs(for:)`, then the model's `promptTokenCount(messages:images:audios:)` (log-mel frames give a clip's run; no tower runs) | no: no small build |
  Not implemented: backends built on the shared closure class `NFKMLXGenerationBackend` (Gemma 4
  multimodal, Pixtral, Qwen3-VL, SmolVLM), since a count needs a second closure on that shared class;
  and the backends that read no conversation (Granite Speech, Voxtral, Canary, Sa2VA, Florence-2, the
  translation, decision, and speech backends).
  Trap: Swift 6.4 crashes in IRGen on a call to the optional throwing requirement through an
  existential (`(backend as any NFKInferenceBackend).tokenCount?(for:)`); the tests call it on the
  concrete type.
- Held adapters (2026-11-05): the dense decoders and the Qwen3.5 hybrids take the `adapters` load option
  through `NFKMLXDecoderAdapters.hold`, which places one `NFKMLXLowRankDetour` per adapter beside each
  named layer (`NFKMLXAdaptedLinear`, or `NFKMLXAdaptedQuantizedLinear` over a packed layer) after any load
  quantization, since `NFKMLXQuantization.quantize` would replace an adapted layer with a plain one.
  - PEFT: `lora_A` `[r, in]` and `lora_B` `[out, r]`, scaled by `NFKMLXWanLoRA.peftConfiguration(json:)` from
    the `adapter_config.json` beside the file. mlx-lm: `lora_a` `[in, r]` and `lora_b` `[r, out]` transposed,
    scaled by `lora_parameters.scale`. A file without its configuration is refused: the scaling is unknown.
  - The run's strengths ride `NFKMLXAdapterRun.strengths`, set inside each backend's generate call rather
    than around the job, because a detached task does not inherit a task-local value.
  - The dense backend carries them in `NFKMLXGenerationOptions.adapterStrengths`, and
    `NFKMLXPromptCache.matches` compares them, so a conversation's cache computed at other strengths starts
    over.
  - The hybrid's compiled single-position step is traced once and keeps the strengths of its first run, so
    `NFKMLXHybridLanguageNet.holdsAdapters` turns it off; `testTheHybridDecodersCachedPassFollowsEachRunsStrength`
    fails with it on.
  - A detour's halves are held at the layer's type (a packed layer's scales' type), and the product runs at the
    input's type. PEFT runs a float32 adapter in float32 over a bf16 base, so a bf16 comparison differs there.
    Voxtral's `.float32` load keeps the decoder's projections in bfloat16 and computes in float32, so
    `NFKMLXVoxtral.hold` names the type (`hold(_:in:modulePath:inert:type:)`): halves rounded to the stored
    type moved the logits by up to 0.065 of 4.2.
  - Parity: `testQwen3HeldAdaptersMatchTheReference`, two released Qwen3-0.6B adapters against PEFT's
    `set_adapter` + `set_scale` at float32 (`run_reference.py qwen3_adapters`, `IK_PARITY_QWEN3_ADAPTERS`):
    `phh/Qwen3-0.6B-TLDR-Lora` (q and v, rank 8) at 0.8 and `codelion/Qwen3-0.6B-accuracy-recovery-lora`
    (every projection, rank 64) at 0.5. Over the prompt and the 16-token greedy continuation, 36 positions:
    logit cosine 0.99999999999, worst difference 5.3e-05, every position's argmax the reference's, and the
    backend writes the reference's continuation at the strengths a request sets. At strength 0 the same
    record reads 0.98955.
- Held adapters on every other decoder family (2026-11-10): Gemma 3 and TranslateGemma, Gemma 4, Gemma 3n,
  Qwen3-VL, Pixtral, Nemotron-H, Granite 4.0-H, Codestral Mamba, MADLAD-400, Seed-X, and HY-MT take the `adapters`
  load option through the same `NFKMLXDecoderAdapters.hold`, each with a `modulePath` from transformers' names to
  the port's:
  - Gemma 3, Gemma 4, Gemma 3n (`NFKMLXGemma3.adapterModulePath`): `model.` and `language_model.model.` are
    dropped, and `layers.` (an adapter trained on the bare text model) is read as is. `layerPath` has already read
    `model.language_model.` as `model.`.
  - Pixtral (`NFKMLXPixtral.adapterModulePath`): the `LlavaForConditionalGeneration` layout's `language_model.`
    is dropped. Nemotron-H: `backbone.` reads as `model.`. Qwen3-VL, Granite, Mamba, MADLAD, Seed-X, HY-MT: as
    named.
  - `hold(…, inert:)` leaves out a module path whose adapter the reference computes nothing from. transformers
    keeps `k_proj` and `v_proj` on Gemma 3n's layers that read an earlier layer's keys and values; the port
    builds none there (`NFKGemma3nAttention.sharesKeyValues`), and a released adapter carries halves for them.
  - Any other missing layer is refused, a vision or audio tower's included.
  - The run's strengths: `NFKMLXTranslationBackend` wraps its run for all four translators, and
    `NFKMLXVisionChatBackend` for Qwen3-VL and Pixtral, whose conversation caches start over at other strengths. Gemma 3's
    `NFKMLXGemma3PromptCache` and Granite's `NFKMLXGranitePromptCache` keep the strengths their rows were
    computed at; a run at other strengths starts the conversation over. Every family refuses adapters while
    layers stream.
  - Gemma 4's public `backend(directoryURL:precision:residency:)` and its drafted form keep their signatures;
    internal overloads take the adapters, so the DocC links to the public forms resolve.
  - Parity, PEFT's adapters active together at float32 (`run_reference.py gemma3_adapters`, `gemma4_adapters`,
    `gemma3n_adapters`, `qwen3vl_adapters`, `madlad_adapters`, `generated_decoder_adapters`,
    `pixtral_tiny_adapters`). The record carries `base_output` at strength 0, so the adapters' own change compares
    apart from the base network's distance:
    - Gemma 3 1B, `codelion/gemma-3-1b-it-reasoning-grpo-lora` (r 64) at 0.8 and
      `Jayteare/gemma-gcp-tool-router-1-3-lora` (r 16, stored bfloat16) at 0.6: logit cosine 0.99999999999 over
      36 positions, worst difference 1.2e-4, every argmax the reference's; strength 0 reads 0.98537.
    - Gemma 4 E2B, `dockhardman/gemma-4-E2B-duplex` at 0.8 and `JohnP1/d1a-e2b-it` (named `layers.N`) at 0.6:
      0.99999999998, the adapters' change 0.99999999998. The oracle reads each adapter through a copy whose keys
      and `target_modules` name the loaded model's decoder (`_retargeted_adapter`), which is what the port's
      `modulePath` does.
    - Gemma 3n E2B, `sudoping01/bambara-llm-exp3` (r 64) at 0.8: 0.99999998, the adapter's change 0.99999994.
      Recorded under `llmvenv` (transformers 4.57.6), whose `timm` Gemma3nModel's vision tower needs.
    - Qwen3-VL 2B, `chenyeikai/VisProbe-Qwen3-VL-2B-LoRA` at 0.7 and `N-Mehdi/qwen3-vl-2b-receipts-lora` at 0.5, on
      `run_qwen3vl`'s image prompt with its recorded vision features: 0.99999999999, the change 0.99999999998, the
      cached generation the reference's 16 tokens. transformers 5.x returns the vision tower's merged output as
      `pooler_output`; `[0]` is the pre-merger states.
    - MADLAD-400 3B, `str33t/madlad400-3b-mt-en-dv-news-v1` (every projection, r 32) at 0.7 and
      `Zelyanoth/traduction_fon_french` (q and v, r 16) at 0.5, into Dhivehi: teacher-forced logits over the adapted model's 19-token greedy output 1.0000001 and the adapters' change 1.0000007 at the test's float32 cosine (base 0.9999999), the greedy tokens the reference's. The record is
      llmvenv's (transformers 4.57.6), where MADLAD's references are made. Under transformers 5.17 the float32 T5
      forward departs from 4.57's: the base logits read 0.884 against the port and the adapted greedy loops on two
      tokens (`records/madlad-adapters.safetensors`, kept unkeyed).
    - Made adapters, two per base (`init_lora_weights=False`, r 4 / alpha 8 over q and v at 0.8, r 8 / alpha 16
      rsLoRA over every projection at 0.5), saved beside the record as `<stem>.adapters/adapter<N>/`: Granite
      4.0-H 1B 0.99999781 (change 0.99999984); Nemotron-H cut to fifteen layers 0.99999999995 (PEFT refuses
      `out_proj` and `conv1d` on a Mamba model, so the second pattern leaves them out); HY-MT1.5 1.8B
      0.99999999998; the tiny Pixtral 1.0 with the adapters' change 1.0 at the test's float32 cosine (`testHeldAdaptersMatchPEFTOnTinyWeights`, which also reads the first adapter renamed to the `language_model.model.` layout and finds the same layers within 1e-6).
    - Not measured: Codestral Mamba and Seed-X, whose 7B releases do not fit float32 on this machine; their
      layers are the plain linears the measured families hold.
- `NFKMLXRoPEScaling` — the rotary frequency scaling a release declares (`rope_scaling`), shared by the
  dense decoder and DeepSeek. At reference parity against `transformers`' own `ROPE_INIT_FUNCTIONS`
  for `linear`, `yarn`, `llama3`, and `longrope` across ten configurations (worst relative frequency
  difference < 1e-5), driven by `run_reference.py rope_scaling`, which needs no weights: the scaling is
  a function of the rotary geometry and the config alone. `dynamic` is not implemented and is refused
  rather than approximated; it appears in released configs, computes different frequencies, and
  loading it under the wrong rotary runs and is wrong.
  `longrope` (Phi-3, Phi-4) carries two per-pair factor tables, `short_factor` for a sequence within the
  trained window and `long_factor` past it, chosen by length rather than blended, and multiplies the
  rotated queries and keys by `sqrt(1 + ln(max / original) / ln(original))` at every length.
  `NFKLMRotary` precomputes both period tables and switches when `offset + length` passes the window.
  Two details decide it on a real release. Phi keeps `original_max_position_embeddings` at the config's
  top level, outside `rope_scaling`, so the loader lifts it from there. And under a partial rotary the
  factor scales only the rotated channels, since the reference carries it on the cosines and sines.
  YaRN's blend runs the opposite way to the intuitive guess, and the first draft here had it
  backwards: the fast channels are left unscaled and the slow ones are interpolated. A fast channel
  completes many turns inside the trained window, so it encodes local offset and a longer sequence does
  not change its meaning; a slow channel does not complete a turn even at the trained length, so past
  that length it reaches angles the model never saw. The parity record caught the error — in the prose
  and the assertions, not in the arithmetic, because the formula was ported rather than reasoned out.
  The attention factor is `0.1·ln(factor) + 1` unless the config states one, and it multiplies the
  queries and the keys alike, so a score carries its square.
- `NFKMLXLanguage` / `NFKMLXLanguageBackend` — on-device **text generation** through MLX, which the
  package had no path for: the core runs a Core ML language model and the Foundation Models companion
  wraps Apple's, and nothing here ran a Qwen or Llama. `NFKMLXLanguageNet` is the modern dense decoder
  — grouped-query attention with rotary embeddings, a SwiGLU feed-forward, RMS normalization
  throughout — which is what Qwen3 and Llama both are; they differ in a **configuration**, not in
  structure (`normalizesQueryAndKey` is Qwen3's per-head query/key norm, `attentionBias` is Qwen2's,
  `tiesWordEmbeddings` is the smaller sizes'). Module keys are the released checkpoint's names
  (`model.layers.N.self_attn.q_proj`), so a release loads with no remapping at all, and every weight is
  at most 2-D so none of the convolution transposes apply. `NFKMLXKeyValueCache` is what makes a token
  cost one step's work instead of the whole sequence's; `testACachedStepMatchesRecomputingThePrefix`
  is the assertion the generation path rests on. It holds its rows in a buffer that grows in blocks
  with a cursor at each end, rather than concatenating — concatenating copies the whole cache on every
  token, which turns decoding back into quadratic work in the one place that exists to avoid it.
  A `window` bounds it (`NFKMLXGenerationOptions.contextWindow`): the oldest positions are dropped,
  so memory stops growing with the conversation. The trim goes to `window - 1` Before the append, which
  is what lets a single-token step read exactly `window` positions and need no sliding mask at all.
  `offset` stays the absolute position count — a rotary angle depends on where a token is in the
  sequence, not where it sits in the buffer — while `maskCacheLength` is what a multi-token pass
  actually sees, and the mask is built against that: a mask sized to the offset would be wider than the
  keys it is applied to. The bound is off by default, because for a model whose attention is not
  natively windowed it is an approximation rather than a configuration — exact while the conversation
  fits inside the window, and dropping the beginning past that.
  The cache also quantizes (`NFKMLXGenerationOptions.cacheQuantization`, `NFKMLXKeyValueCache.Quantization`):
  keys and values are stored affine-packed (`quantized`/`dequantized`) beside per-group scales in the
  same block-growing buffers, and a step dequantizes the retained span for attention. It changes
  storage, not positions, so the offset/window/mask accounting is untouched — the float path is byte
  for byte the same, gated behind `guard let quantization`. It is lossy, so off by default; measured,
  8-bit decoding tracks the full-precision logits while shrinking the resident cache, which is what
  lets a long conversation reach further before the cache is the ceiling. `groupSize` must divide the
  head dimension. Measured on the released Qwen3-0.6B against the reference record
  (`testTheCacheQuantizationBitWidthsAgainstTheQwen3Record`, a token-by-token decode through the packed
  cache so every key and value is read back packed): 8-bit/64 last-logit cosine 0.99956, same argmax,
  the greedy continuation 16/16 with the reference — and **4-bit per-token collapses**: 0.577 at group
  64, 0.928 at group 32, a different argmax, 0/16 of the continuation. The axis is the cause, not the
  bit width (`testTheKeyValueQuantizationAxisDiagnostic`, 4-bit relative reconstruction error over 28
  layers and 132 positions): the keys lose 0.133 per token at g64 against 0.045 per channel (grouped
  along the sequence, the KIVI axis; worst layer 0.155 → 0.043), while the values barely care (0.101 →
  0.088). Qwen3's keys carry per-channel outliers that a per-token group has to span. So the cache
  now stores keys per channel by default (`Quantization.keyAxis`, `.sequence`; `.headDimension` is
  the old per-position layout; ObjC `cacheQuantizationPerChannelKeys`, default true): each channel's
  keys over `groupSize` consecutive positions share one scale, packed as `[B, H, D, groups · words]`
  in a buffer that grows along the group axis, with the positions of the unfinished group held in a
  full-precision residual `[B, H, r, D]` — so a prompt shorter than a group costs no precision at all.
  A window drops whole groups by moving the group cursor and a partial group by a `skip` count on the
  first retained one; a rollback returns to the residual first, then whole groups, and a group cut
  part way is dequantized back into the residual (lossy by construction, held to a cosine in the tests).
  Export/restore carry `key_groups` / `key_group_scales` / `key_group_biases` / `key_residual` /
  `key_skip`, and the prompt cache's metadata gains a `:sequence` suffix, so an older per-position
  file still loads as what it was. Values stay per position. Measured end to end on the 132-token
  prompt (`testThePerChannelKeyCacheOnQwen3`, one prefill then a 24-token greedy continuation
  against the float cache): 8-bit per-channel keys reproduce the float cache — last-logit cosine
  0.99997, continuation 24/24 — where 8-bit per-position keys read 0.994 and 1/24; 4-bit per-channel
  reads 0.994 at group 64 and 0.997 at group 32 against 0.68 / 0.97 per position (continuations 9/24
  and 1/24 — a greedy continuation compounds a near-tie flip, so the cosine is the stable reading).
  So 8-bit is now near-lossless and 4-bit per-channel is usable where 4-bit per-position was not.
  MLX packs groups of 32, 64, or 128 only — a group of 16 aborts the process at the first append, and
  the truncated xcodebuild run still printed "0 failures" (read the exit code). **Prefill chunks** (`prefillChunkSize`): a long prompt runs through
  the cache in slices, so the attention peak is bounded by the chunk rather than the prompt. It is
  Exact — each chunk attends through the cache to exactly the keys a single pass would — pinned by
  `testChunkedPrefillMatchesASinglePass`. An unset size means `defaultPrefillChunk` (2048), and
  `prefillPassLength` halves a pass while `headCount × pass × (cached + pass) × 4` bytes of scores pass
  `prefillScoreBudget` (1 GiB), so a prompt past 2048 tokens never runs as one pass
  (`testALongPromptPrefillsInPassesAndMatchesASinglePass`). The cause (2026-10-29): Qwen3-1.7B
  in bfloat16 takes the reference attention, which writes the float32 scores out whole; one pass over
  22 956 tokens asked for 16 × 22 956² × 4 = 33.7 GB against M1 Max's 20.1 GB largest buffer. At that
  prompt the passes run 2048 tokens to about 6 000 cached, 1024 to about 15 000, then 512. Intermediate
  passes evaluate the hidden state alone; the last pass returns its logits. DeepSeek, Granite, and Gemma 3
  keep their own prefills, which still run one pass when no chunk size is set. The backend applies a chat template on request
  (`chatTemplate: .chatML`): an instruct release is trained on `<|im_start|>role … <|im_end|>` turns,
  and the old message-flattening prompted it outside that format; `.chatML` renders the turns with the
  release's own special tokens (which the byte-level tokenizer resolves), off by default because a base
  model wants the plain text. **A fit-before-load predicate** (`NFKMLXReleaseWeights.verifyFits`)
  refuses a release whose weights exceed the memory budget before materializing any, so a load that
  would kill the process becomes an error naming the shortfall; it is wired into the dense loader,
  where weights are ~all the file (Gemma and the hybrid load a subtree, so the file size over-counts,
  and they are left to a model-aware check).
  `NFKMLXWeights.apply` gained an opt-in `verifyShapes` (default off): a parameter supplied at a
  shape the module does not expect is normally adopted wholesale by `update(parameters:)` — the
  checkpoint loads clean and computes wrong numbers. Checking shapes turns that into a load-time error,
  but only where every built shape already equals the checkpoint's, which is the dense decoder alone.
  Shape adoption is load-bearing in several builders — Conv-TasNet's placeholder `.base` widths and
  Gemma E4B's feed-forward-doubling heuristic both load right only because adoption reshapes the module
  to the checkpoint — so a global shape check false-positives (both were caught turning it on), and it
  stays scoped to the Qwen3 dense loader where config.json widths are exact. Per-layer weight streaming
  (making a 27B that does not fit run, rather than fail cleanly) needs lazy module weights and is a
  larger separate change; the fit predicate delivers the clean-error half. All of these reach Objective-C: an ObjC consumer builds the LLM through the `@objc` `NFKMLXLanguage.backendWithDirectoryURL:error:` (reads config.json + tokenizer + shards) and sets every generation option per request through the `NFKMLXGenerationParameterKey` string constants (`contextWindow`, `cacheQuantizationBits`/`GroupSize`, `prefillChunkSize`, `chatTemplate`), the same mechanism the core `NFKParameter*` keys use — parity with the Swift `NFKMLXGenerationOptions` struct. The struct-taking factories stay Swift-only because `NFKMLXLanguageConfiguration` is Swift-only (the directory factory reads config.json instead), and the cache class stays Swift-only because it takes `MLXArray`; the config knob is what bridges, per the package's expose-what-bridges rule.
  Gemma 4 and the hybrid do not use this cache: they take no cache argument at all and run
  prefill-only, so the window reaches the dense decoder alone. DeepSeek has a cache of its own
  (`NFKMLXDeepSeekCache`) and takes it as an argument; it shares none of this one's policy knobs,
  because the mechanisms those knobs configure are ones that architecture supplies itself. Sampling is greedy at temperature 0, otherwise
  temperature with optional nucleus (`topP`) and a seed for repeatability. The backend reads
  `NFKInputPrompt` / `NFKInputMessages` → `NFKOutputText` and honors the core's temperature, top-p,
  max-tokens, and seed parameters. Reference parity against transformers' own `Qwen3ForCausalLM` on
  the released Qwen3-0.6B: prefill logit cosine 0.9999999999943 with the same argmax at every
  position, and greedy generation reproducing the reference's continuation **token for token** —
  which is what proves the cache and the rotary offsets, since a single forward pass does not exercise
  them. A tied release still ships `lm_head.weight`; in Qwen3-0.6B it is **byte-identical** to
  `model.embed_tokens.weight` (verified, not assumed), so the loader drops the duplicate.
  Qwen3.5 and 3.6 are not this architecture — they are `Qwen3_5ForConditionalGeneration`,
  multimodal, interleaving `linear_attention` layers with full attention every fourth layer and gating
  the attention output. `configuration(fromHuggingFace:)` rejects them, and any mixture-of-experts
  config, rather than loading their weights into a dense stack and producing fluent nonsense. The
  oracle needs transformers >= 4.51, which is newer than the vision oracles run under, so it has its
  own interpreter recorded in the manifest's `oracle_environments`.
  1.7B and 4B are at parity too (logit cosine 0.9999999999975 and 0.999999999987, each reproducing
  the reference's greedy continuation token for token), which is what shows the family scales by
  configuration. 14B and 32B are presets (`.qwen3_14B`: 5120 / 40 layers / 40 heads / 8 kv /
  head 128 / 17408, untied; `.qwen3_32B`: 5120 / 64 / 64 / 8 / 128 / 25600, untied), each held to its
  released headers by shape (443 / 707 tensors, 0 missing / mismatched / unaccounted), as are
  Qwen3-Embedding-4B and -8B (398 each). `.mistralSmall3` is the same reader on a different family:
  the `mistralai/Mistral-Small-3.1/3.2-24B` decoder at 5120 / 40 / 32 / 8 / head 128 / 32768, untied,
  rope base 1e9. Two things about it are worth naming. Its head width is STATED, not implied — 5120
  over 32 heads divides to 160 while the release sets 128, so the attention projections are 4096 wide
  and narrower than the residual, and a reader that infers the head width builds projections the
  checkpoint does not fit. And the release is multimodal, so its decoder sits under `text_config`
  while the top-level `architectures` names the WRAPPER (`Mistral3ForConditionalGeneration`):
  `configuration(fromHuggingFace:)` unwraps `text_config` before the causal-model guard sees it,
  which is the idiom every Gemma and DeepSeek reader here already uses. Held to its released headers
  by shape: 363 decoder tensors consumed, 0 missing / mismatched / unaccounted, with the 218-tensor
  vision tower and its 4-tensor connector named as dropped. The 24 billion parameters are 48 GB at
  the released bf16, above what a 32 GB machine holds, so the whole release is checked at a small
  configuration of the same shape. Its released weights are measured on its first four layers
  (`mistralai/Mistral-Small-24B-Instruct-2501` cut by `truncate.py`, `IK_VAL_MISTRAL_SMALL_CUT4`):
  float32 0.9999999999948546 over every state, bf16 at 0.0172 of the floor per layer, logits
  2.681e-05 against a floor of 2.640e-05. The float32 record is streamed from a bf16 load
  (`IK_PROBE_STREAM_F32=1`, 12.6 GB); the test peaks at about 20 GB. It is the text front end FLUX.2 [dev]
  conditions on; see `mlx-models-dit-generation.md`. Both are **sharded**: every release above 0.6B splits its weights across files with a
  `model.safetensors.index.json` naming which shard holds each tensor, so a loader reading only
  `model.safetensors` covers the smallest model and nothing else. 4B is the largest size this machine
  holds at float32 — about 16 GB of weights on each side, measured, with the oracle and the test run as
  separate processes.
  A dense release larger than the working set streams the decoder layers it cannot hold
  (`NFKMLXResidency.streamed`, and `.automatic` where `verifyFits` fails; `mlx-companion.md`
  "Streaming"), so the 14B, the 32B, and Mistral Small 24B run whole on this machine.
  **Catalog revisions (2026-11-25).** Mistral Small 3 and Mixtral 8x7B Instruct were measured at
  `9527884b` and `eba92302`. Mistral's commits of 2026-11-24 (`8f4e4ef3`, `602298b3`) move the chat template
  from `tokenizer_config.json` into `chat_template.jinja`; Mistral Small 3's new template adds tool calling and
  rewords the default system prompt. `NFKMLXLanguage.measuredRevisions` holds the measured commits, the
  catalog's sources name them, and `releaseDirectory(repo:revision:cacheDirectoryURL:)` reads them when
  `revision` is nil, so every `backendWithRepo:…` factory downloads them.
  A `mistral` release that states `sliding_window` bands every layer to it (`slidingWindows`), as
  transformers does at any context length; Mistral Small 3 states null and is unchanged. A windowed
  layer takes the fused attention while a pass's positions all fall inside the window and the
  written-out softmax with the banded mask once they reach past it. Seed-X (`mlx-models-translation.md`)
  is a Mistral 7B with a 4096 window. Its `tokenizer.json` writes the Mistral BPE the Llama way, a
  `Prepend("▁")` and `Replace(" ", "▁")` normalizer and no pre-tokenizer, which the reader takes as
  `.prependedMetaspace`: every run of text between added tokens takes a `▁`, even one that opens with a
  space, where Metaspace's `prepend_scheme: "first"` puts one before the opening run only and none
  before a run already opening with `▁`.
  A `hunyuan_v1_dense` release (HY-MT, `mlx-models-translation.md`) is Llama's block with one addition:
  each head's queries and keys are RMS-normalized after the rotary embedding
  (`normalizesRotatedQueryAndKey`, the checkpoint's `query_layernorm` / `key_layernorm`), so the cache
  holds normalized keys. Qwen3's `q_norm` / `k_norm` precede the rotation, and a norm weight that is not
  constant does not commute with it. Its `rope_scaling` is `dynamic` with an `alpha`, which transformers
  reads as a raised base, `rope_theta · alpha^(d / (d − 2))` (11,158,840 for θ 10⁴, α 1000, d 128),
  rounded to float32 once; the dynamic rescaling applies only past `max_position_embeddings` (262,144).
  The reader refuses `use_cla`, which shares keys and values across layers.
  `NFKMLXDenseStreamingTests` holds a streamed load to the held one element for element on a tiny
  release, tied and untied, through a plain, a quantized, and a windowed cache and a draft, and on the
  released Qwen3-4B at bfloat16 with half its layers streamed. The whole releases are measured
  streamed at bfloat16 against transformers at bfloat16 with each layer read as its forward reaches it
  (`run_reference.py dense_layerwise`), in one teacher-forced pass over the prompt and the reference's
  16-token greedy continuation:
  - Qwen3 14B (`IK_PARITY_QWEN3_14B`), 19 of 40 layers streamed: logits at every prompt position
    0.99995464, argmax 5/5, worst last-position layer state 0.9998778 at layer 23, every continuation
    token the argmax after the ones before it. Drafted by Qwen3-0.6B through the cache, the 14B decodes
    the same 16 tokens in 7 verify passes, 12 of 28 proposals kept.
  - Qwen3 32B (`IK_PARITY_QWEN3_32B`), 51 of 64 layers streamed: logits 0.9998375, argmax 5/5, worst
    layer 0.9994135 at layer 61, continuation token-exact. With the machine otherwise idle the pass read
    50.7 GB at 2.62 GB/s.
  - Mistral Small 24B (`IK_PARITY_MISTRAL_SMALL`), 28 of 40 layers streamed: logits 0.9999845, argmax
    6/6, worst layer 0.99993855 at layer 16, continuation token-exact.
  Prompt cache, speculative decoding, mixture of experts, constrained decoding (all 0.3.0,
  each measured). `NFKMLXKeyValueCache.rollback(by:)` moves the end cursors back and copies nothing;
  it returns false where a window has dropped what it would reach. `NFKMLXKeyValueCache.reorder(_:)`
  keeps chosen batch rows, a row repeated where it is chosen twice, in every storage form, which is how
  `NFKMLXLanguageNet.beamSearch(prompt:decoding:)` copies a prompt's rows to each beam and hands the
  surviving beams their parents' rows (`mlx-models-translation.md`). `NFKMLXPromptCache` keeps the
  cache and its token ids between generations, `align(to:)` rolls back to the shared prefix (capped
  one short of the prompt so a token runs and produces logits), and `save(to:)`/`load(from:)` persist
  it — float or packed rows alike. `reusesPromptCache` (on by default) makes the backend keep them; the backend
  serializes generation through a lock because two runs through one cache interleave their rows.
  **Speculative decoding** (`generate(prompt:options:draft:promptCache:report:onToken:)`,
  `backend(directoryURL:draftDirectoryURL:)`, ObjC `backendWithDirectoryURL:draftDirectoryURL:error:`,
  request key `draftTokens`) verifies `[next] + proposals` in one cached pass, keeps the leading
  agreeing run, rolls both caches back by the rejected count — through the prompt cache when one is
  present, or the KV cache is rolled back twice — and is greedy-exact by construction; above
  temperature 0 it is the standard rejection scheme. Measured on Qwen3-1.7B←0.6B at float32:
  token-identical, 73.5% acceptance, 1.01× wall clock — a 28-layer step here is launch-bound, so
  the draft costs nearly a target step. The bandwidth-bound case is measured too and does not pay
  (`testSpeculativeDecodingPaysOnABandwidthBoundTarget`, Qwen3-4B bf16 ← 0.6B bf16, warmed up, best of
  two): plain 26.3 tok/s, speculative 14.9 tok/s, **0.57×**, acceptance 0.435. At bf16 the two runs
  can part at a near-tie — at token 39 the target's own top two were the two divergent tokens, margin
  0.125 — because the batched verification pass and the single-token pass round differently; greedy
  exactness holds at float32 and up to that rounding at bf16, which the test asserts rather than
  assumes (an earlier 1.44× reading was a warm-up artifact: the plain run went first and paid the
  kernel compilation).
  **EAGLE-3 drafts** (`NFKMLXEagle3Draft.swift`, `NFKMLXEagle3Decoding.swift`, 2026-12-16; RedHatAI's
  Apache-2.0 speculators releases, `Eagle3Speculator`, and the EAGLE layout's `midlayer.*`):
  - The draft reads the target's residual stream entering three layers, concatenated: layers 2, L/2, and
    L − 3 unless `eagle_aux_hidden_state_layer_ids` names them (Qwen3-14B 2, 20, 37; 32B 2, 32, 61).
    `hiddenStates(fromEmbeddings:cache:multimodal:applyFinalNorm:capturing:)` and
    `prefill(_:cache:chunkSize:capturing:)` return them from the decoder's own pass.
  - Draft position t reads `embed(token t + 1)` beside a state for position t and predicts token t + 2.
    A position the target scored gets `fc` of its three states; a position the draft proposed gets the
    draft's own output before `norm`. The first layer attends over `[input_layernorm(embed),
    hidden_norm(state)]` (q, k, v read twice the hidden width), and with `norm_before_residual` its
    residual is the normalized state. `lm_head` scores the draft vocabulary, mapped to the target's as
    `id + d2t[id]`; `t2d` is not read. `norm_before_fc`, `fc_norm`, and `norm_output` are read.
  - A round: one draft pass over every position the target scored since the last round gives the first
    proposal, and each further proposal is one chained step. The target verifies `[next] + proposals` and
    returns its states, the draft's cache drops the positions it proposed, and the next round's opening
    pass replays the kept ones with the target's states. A prompt cache's reused prefix carries no states,
    so the draft attends over the positions the run scores.
  - Reached through `backend(directoryURL:draftDirectoryURL:)` and `NFKModelLoadOptionDraftModel`, which
    detect the release from `config.json` (`speculators_model_type` `eagle3` or the architectures). The draft
    loads after the target, which is planned against the bytes the draft's headers declare, and is refused
    where the target's vocabulary, hidden width, or layer count does not fit it. The release's
    `speculative_tokens` (3) replaces the stock `draftTokens` default. The draft is not a model of its own:
    it has no registry name, catalog entry, or family judge.
  - Measurement: `run_reference.py eagle3_draft_real` (float64, the draft release alone), record
    `IK_PARITY_EAGLE3_QWEN3_14B`, release `IK_VAL_QWEN3_14B_EAGLE3`.
    `testEagle3DraftMatchesTheReferenceOnQwen3_14B`, float32: opening logits 0.999999999998, opening state
    0.999999999998, chained logits 0.999999999999, chained state 0.999999999999, the chained token the
    reference's. `testEagle3DraftingReproducesTheTargetsGreedyRunOnQwen3_14B` (Qwen3-14B quantized to 8 bits
    at load, the draft at bf16, 3 proposals, 96 greedy tokens, best of two after a warm-up): the drafted
    reply equals plain greedy up to token 25, where the target's top two tie exactly (margin 0.0); 46
    rounds, acceptance 0.377, 2.13 tokens a round; plain 12.7 tokens a second, drafted 13.4, 1.06×.
  - Speed, M1 Max release build, Qwen3-14B at 8 bits (target step 54.11 ms), 128 greedy tokens, best of
    two. Through MLX's own quantized product a verification pass of 2 to 8 tokens costs 1.13 to 3.72
    steps (`mlx-runtime-hazards.md`, "A few quantized rows"), and three proposals decode at 0.97× (sky
    prompt) and 1.20× (prime-function prompt). Through `NFKMLXRowsQuantizedKernel` the passes cost 1.11,
    1.23, 1.38, 1.53, 1.80, and 2.27 steps for 2, 3, 4, 5, 6, and 8 tokens, and three proposals decode at
    1.26× and 1.57×; two proposals 1.38× and 1.56×, four 1.24× and 1.43×, six 0.91× and 1.25×. A draft
    opening pass costs 0.19 of a step and a chained step 0.071. Acceptance is 2.05 and 2.67 tokens a
    round at three proposals.
  - Training (`NFKMLXEagle3Training.swift`, 2026-12-17), ported from speculators 0.10.0's
    `Eagle3DraftModel.forward` and its trainer. `unrolledLogits(tokens:states:steps:)` runs the draft over
    one scored sequence for three steps: draft position i reads the state of position i and, at step s, the
    token at i + 1 + s (0 past the end). Step 0 reads `fc` of the target states and each later step the
    state step s − 1 carried out of position i, so a step-s query attends causally over step 0's keys and to
    its own position's key at steps 1 through s, the key set of a chained proposal s deep. The tests pin
    step 0 to the draft's own pass and step s to a chained proposal (relative 1e-5).
    `NFKMLXEagle3Objective` is the eager `kl_div` loss: `KL(p_target ‖ p_draft)` per position in float32
    over the draft vocabulary, the target's distribution taken from its own logits at positions 1 through
    T − 1, masked over the prompt, weighted `γ^s` (γ = 1), summed, and divided by the T − 1 draft
    positions, which is the trainer's per-row normalization for a row holding one sequence.
  - `fineTune` trains `fc`, the norms, and the layers (`.reference`) or the layers alone; the embedding,
    shared with the target, and `lm_head`, a copy of the target's rows, stay frozen. The reference
    optimizers are `torch.optim.Muon` over every matrix (`NFKMLXMuon`, momentum 0.95, Nesterov, weight
    decay 0.1, rate scaled `0.2 · √max(A, B)`) and AdamW (weight decay 0.01) over the norms, both at 1e-3,
    under a linear warm-up over the first hundredth of the steps and a linear decay to zero, with the
    gradient norm clipped at 1. mlx-swift's `Muon` folds weight decay into the gradient and scales the
    rate only by the original rule, so `NFKMLXMuon` follows torch: bf16 Newton–Schulz, decoupled decay at
    the unscaled rate. `save(to:dtype:)` writes the speculators layout (`layers.0.*` or `midlayer.*` as the
    release stored it, `d2t`, `t2d`) without the shared embedding; `network(configurationJSON:target:draftVocabulary:)`
    starts a draft from a `config.json`, and `draftVocabulary(tokenCounts:size:)` picks the vocabulary as
    speculators does (most frequent first, a tie to the lower id, padded with the lowest unused ids).
  - Measurement: `run_reference.py eagle3_loss` (speculators 0.10.0, tiny two-layer Llama draft, eager
    attention, eager `kl_div`), record `IK_PARITY_EAGLE3_LOSS`: loss 1.5056667 vs 1.5056664 on identical
    states and target logits; the 21 trained gradients within relative 1.62e-6 (worst
    `layers.0.input_layernorm`), every cosine 0.9999999 or above. `run_reference.py muon_steps` (torch
    2.15's `torch.optim.Muon`, four steps on a 24×40 and a 40×24 matrix, both rate rules), record
    `IK_PARITY_MUON_STEPS`: the accumulated change within relative 1.43e-6 of torch's at every step.
  - The rounds live in `NFKEagle3Rounds` (2026-12-22), over three closures a target supplies: a prefill
    returning the last logits row, the scored tokens, and their states; a pass over tokens after the cache
    returning rows and states; and a cache rollback. `NFKMLXLanguageNet` and the Gemma 4 text decoder
    (`mlx-models-gemma.md`, "EAGLE-3 drafts") run them.
  - Qwen3-32B (2026-12-22): RedHatAI/Qwen3-32B-speculator.eagle3 needs no code of its own (states after
    layers 2, 32, 61; 32000-token draft vocabulary). Record `IK_PARITY_EAGLE3_QWEN3_32B`, release
    `IK_VAL_QWEN3_32B_EAGLE3`. `testEagle3DraftMatchesTheReferenceOnQwen3_32B`, float32:
    opening logits 0.999999999997, opening state 0.999999999998, chained logits 0.999999999999, chained state 0.999999999999, the chained token the reference's.
    `testEagle3DraftingReproducesTheTargetsGreedyRunOnQwen3_32B` loads the target at 3 bits: at 4 bits the
    target (18.5 GB) and the bf16 draft (1.7 GB) peak at 22.5 GB, past the 21.3 GB GPU working set of a 32 GB
    M1 Max, and the run pages weights on every token. Its prompt is a coding request with thinking switched
    off (the chat template's `enable_thinking=False` form, an empty `<think>` block). With 3 proposals, 96
    greedy tokens, best of two after a warm-up: 30 rounds, acceptance 0.722, 3.16 tokens a round; plain 7.9
    tokens a second, drafted 11.8, 1.48×. One target pass over the drafted reply finds every drafted token at
    its row's top (0.00 bfloat16 steps short). The runs part at token 30, where the plain run's one-token pass
    picks a token other than that pass's top. A round's parts, single passes evaluated one at a time: the
    target's one-token pass 141.4 ms and 4-token verification pass 224.2 ms, the draft's opening pass over 3
    rows 15.6 ms and a chained step 7.3 ms. The opening, two chained steps, and the verification sum to 254 ms
    against 270 ms a round measured. Before the kernel read 3-bit weights, on the sky request, the same run
    kept 1.85 tokens a round and decoded at 0.67× plain; the gain comes from the prompt and the kernel
    together. At the sky request's 1.85 tokens a round these parts come to about 1.0×.
  - Acceptance by prompt form, 3 proposals, 96 greedy tokens, tokens a round for the sky request, the sky
    request without thinking, the coding request, and the coding request without thinking: Qwen3-32B at 3
    bits 1.85, 2.11, 2.50, 2.97. Qwen3-14B at 8 bits 2.13, 2.09, 2.31, 3.00; at 4 bits 2.04, 2.26, 2.64,
    2.67; at 3 bits 1.96, 2.26, 2.57, 3.00. The prompt moves acceptance more than the target's bit width.
  - A 4-token pass, timed as single passes evaluated one at a time: through `NFKMLXRowsQuantizedKernel` 1.29
    one-token passes on the 14B at 8 bits and 1.31 at 4 bits; through MLX's own quantized product, before the
    kernel read 3-bit weights, 1.55 on the 14B at 3 bits and 1.92 on the 32B at 3 bits. Through the kernel at
    3 bits the 32B's 4-token pass costs 1.59 one-token passes (224.2 ms against 141.4 ms).
  **P-EAGLE drafts** (`NFKMLXEagle3Draft.swift`, `NFKMLXEagle3Decoding.swift`, `NFKMLXPEagleTraining.swift`,
  2026-12-22; amazon/GPT-OSS-20B-P-EAGLE, Apache-2.0, the EAGLE layout with a flat `LlamaForCausalLM`
  config):
  - A P-EAGLE draft is an EAGLE-3 draft (here a first layer and three Llama layers, the full 201088-token
    vocabulary, llama3 rotary scaling) that proposes a round's tokens in one pass.
    `parallelDraftToken` reads `ptd_token_id` or speculators' `mask_token_id`; `mask_hidden`
    `[1, 1, 3 · targetHidden]` is a parameter. `isRelease(at:)` accepts `speculators_model_type` `peagle` and
    a config carrying both `ptd_token_id` and `draft_vocab_size`.
  - A round: the opening pass covers the positions the target scored, then K − 1 positions reading the
    parallel token beside `mask_hidden` in place of the target's three states, causal. The last K rows give
    the K proposals, and the draft's cache drops the K − 1 parallel positions, the count a chained round
    drops. The reference's training mask lets depth d of anchor a attend to depth-0 positions at or before a
    and the shallower depths of a, which for one anchor is this causal pass.
  - Measurement: `run_reference.py peagle_draft_real` (speculators 0.10.0 `PEagleDraftModel.forward` at
    float64, eager attention, its group sampler replaced by 8 depth-0 positions and depths 1 to 4 of the last
    anchor; the verifier head is zeroed since only the loss reads it), record `IK_PARITY_PEAGLE_GPT_OSS`,
    release `IK_VAL_GPT_OSS_PEAGLE`. `testPEagleDraftMatchesTheReferenceOnGptOss`, float32:
    logits 0.999999999996 over all 12 rows and over the 5 proposal rows alone (the last position and the 4
    parallel ones), every argmax the reference's. `testPEagleDraftingReproducesTheTargetsGreedyRunOnGptOss` (experts MXFP4 as
    stored, 4 proposals, 96 greedy tokens, best of two after a warm-up): 26 rounds, acceptance 0.692, 3.76
    tokens a round; plain 8.6 tokens a second, drafted 20.5, 2.37×. The drafted reply equals plain greedy for
    40 of 96 tokens, and one target pass over it finds every drafted token at its row's top (0.00 bfloat16
    steps short).
    The prompt is gpt-oss's chat template around a coding request, the form the draft's training replies
    take, and the bar is the card's lowest acceptance length at three proposals (2.75). Tokens a round at 1,
    2, 3, 4 and 7 proposals: the coding request 1.96, 2.58, 3.22, 3.37, 4.10; a prose request ("Explain why
    the sky is blue in a short paragraph.") in the template 1.79, 2.04, 2.02, 2.07, 2.17, and bare 1.58,
    1.77, 1.76, 1.87, 1.79. A fresh draft pass at every round gives the loop's figures (2.087 against the
    loop's 2.074 on the prose request, 3.310 against 3.368 on the coding one, 4 proposals).
  - The drafted run parts from the plain greedy run where the target's top two logits lie within one
    bfloat16 step, since the one-token pass and the batched verification pass round separately. On the
    templated prose request, at the first token after `<|channel|>analysis<|message|>`, the one-token pass
    scores 976 and 2167 both 26.125 and its argmax takes 976; the 3-token block pass and a full prefill score
    976 at 26.0 and choose 2167. Across the three passes no watched logit moves more than one step (0.125 at
    this size). The split comes at token 3. The drafting test scores the whole drafted reply in one target
    pass and requires every drafted token's logit within one bfloat16 step of its row's top, at that
    top's size, so the tokens after a split are judged too.
  - Training: `parallelLogits(tokens:states:anchors:depths:)` runs the draft over rows sampled from one
    scored sequence. Depth 0 is every draft position; depth d keeps `⌊(n − d) · max(0.7^d, 0.2)⌋` of the
    positions depth d − 1 kept, each shifted one further (`NFKMLXPEagleObjective.sample`, speculators'
    `generate_cod_sample_indices`). A row sits at sequence position anchor + depth; each depth block turns
    through the attention's own rotary by spreading its rows to their positions, so llama3 scaling applies
    unchanged. `NFKMLXPEagleObjective.loss` is the eager `kl_div` over the rows the loss mask admits at
    their positions, divided by the draft positions. `fineTune` trains a P-EAGLE draft on it in place of
    the unrolled objective, with `mask_hidden` among the `.reference` parameters (AdamW, as a non-matrix).
    speculators also trains its copy of the embedding (`embed_requires_grad`); a draft that reads its
    target's embedding keeps it frozen, and the released draft's own `embed_tokens` is the target's.
    `network(configurationJSON:target:draftVocabulary:)` draws `mask_hidden` standard normal, and
    `save(to:)` writes it.
  - Training measurement: `run_reference.py peagle_loss` (tiny two-layer draft, four depths, the sampler's
    seeded draw recorded), record `IK_PARITY_PEAGLE_LOSS`, `testTheParallelObjectiveMatchesSpeculators`:
    loss 1.4653606 vs 1.4653603 over 53 rows (24, 14, 9 and 6 by depth); the 22 trained
    gradients within relative 1.46e-6 (worst `layers.0.self_attn.k_proj`), `mask_hidden` within 7.17e-7, every
    cosine 0.9999997 or above. `testTheParallelPassOfOneRolloutIsTheDraftsParallelProposal` pins one rollout of
    the training pass to the inference pass (relative 1e-5).
  **The routed feed-forward** (`NFKLMMixtureFeedForward`: a router `gate`, experts stacked as one
  `[E, out, in]` tensor per projection in `NFKLMSwitchLinear`, dispatched through `gatherMM` /
  `gatherQuantizedMM`; `NFKLMQuantizedSwitchLinear` conforms to `Quantized` so `save` records it and
  `matchStructure` rebuilds it) reads `qwen3_moe` (`num_experts`, `moe_intermediate_size`,
  `norm_topk_prob`; dense-interleaved layers refused) and `mixtral` (`num_local_experts`,
  `intermediate_size`, always renormalized; a sliding window refused). Softmax over all experts then
  renormalizing the selected is Mixtral's softmax over the selected, so one implementation serves
  both. `moduleKey(forRelease:)` maps `block_sparse_moe.experts.N.w1/w3/w2` onto
  `mlp.experts.N.gate_proj/up_proj/down_proj`, and `stackingExperts` stacks the per-expert tensors in
  index order. Reference parity against transformers' own Qwen3MoeForCausalLM and
  MixtralForCausalLM at tiny random configurations (`run_reference.py qwen3_moe` / `mixtral`,
  `IK_PARITY_QWEN3_MOE_TINY` / `IK_PARITY_MIXTRAL_TINY`): every hidden state exact layer by layer,
  logit cosine 0.99999999999999 / 0.9999999999999903, on the first numeric run. The released
  Qwen3-30B-A3B is accounted for by shape: `Tools/validation-assets/shapes.py` reads every shard's
  safetensors header by HTTP range request (config + 18,867 shapes, no weights), and
  `testEveryParameterMatchesTheReleasedQwen3MoeCheckpoint` consumes all 18,867 with 0 missing, 0
  mismatched, 0 unaccounted. The released sizes need quantized experts to fit 32 GB.
  Qwen2-MoE is read too (`qwen2_moe`: Qwen1.5-MoE-A2.7B, Qwen2-57B-A14B): the same routed
  feed-forward plus a shared expert every token runs — a dense SwiGLU of
  `shared_expert_intermediate_size` gated by `sigmoid(shared_expert_gate(x))`, summed with the routed
  output (`NFKLMMixtureFeedForward.sharedExpert` / `sharedExpertGate`, present only when the width is
  set so the other families' strict loads stay strict). Its releases leave `norm_topk_prob` False
  (the default the reader applies for this type) and carry query/key/value biases spelled `qkv_bias`,
  absent from the released config because true is its default — the reader now defaults the bias to
  true for `qwen2` and `qwen2_moe`, which also means a dense Qwen2 release loads where the old
  `attention_bias ?? false` default had refused its bias tensors. Reference parity against
  transformers' own Qwen2MoeForCausalLM at a tiny configuration (`run_reference.py qwen2_moe`,
  `IK_PARITY_QWEN2_MOE_TINY`): every hidden state exact, logit cosine 0.9999999999999813, first
  numeric run.
  gpt-oss is read too (`gpt_oss`: gpt-oss-20b / 120b, Apache-2.0), the fourth expert family and
  the one that needed new mechanisms rather than a configuration. Four differences from the other
  mixtures, each a flag on the shared dense decoder so the other families are byte-identical:
  alternating sliding-window and full attention (`slidingWindows`, per layer from `layer_types`;
  a sliding layer keeps every key in the cache and masks the ones further back than its window
  through a banded additive mask built from absolute positions, so a single-token step against a
  cache longer than the window is bounded too, and the cache accounting is unchanged); a learned
  attention sink per head (`sinks`, one extra softmax logit that drains mass and contributes no
  value — the fused kernel has no slot for it, so `explicitAttention` writes the softmax out, spreading
  the kv heads to the query heads as `repeat_kv` does; the same explicit path serves the sliding
  layers); biases on every attention projection and the output projection (`outputProjectionBias`)
  and **on the router** (`routerBias`) — its softmax over the selected top-k logits is the
  renormalized form the module already computes; and fused, interleaved, clamped experts
  (`NFKLMFusedSwitchGLU`, `clampedSwiGLU`): one `gate_up_proj` whose even columns gate and odd
  columns lift, read back with a stride-2 slice, biases on both projections (gathered per chosen
  expert), the gate clamped above at 7 and the up clamped to ±7, `(up + 1) · gate · sigmoid(1.702 ·
  gate)`. The release stores `gate_up_proj` as `[E, hidden, 2·width]` (`x @ W`), which
  `releaseWeights` transposes to the switch linear's `[E, out, in]`, keeping the interleave so a saved
  checkpoint round-trips through the same loader; `router.` maps to the module's `gate.`. Its YaRN
  leaves the correction band fractional (`truncate: false`), now a field of `NFKMLXRoPEScaling`
  (`truncatesCorrectionRange`, default true). Reference parity against transformers' own
  GptOssForCausalLM at a tiny configuration (`run_reference.py gpt_oss`, `IK_PARITY_GPT_OSS_TINY`,
  eager attention forced since the fused kernels take no sink, a window of 4 over 8 tokens so the
  sliding layers see less than the full ones): every hidden state exact, logit cosine
  0.9999999999999721, first numeric run. Its RMSNorm multiplies by the weight in float32 and rounds
  once, where the other families round first and then multiply (transformers marks it the main
  difference from Llama); `normWeightInFloat32` builds that norm for gpt-oss, which took its first
  layer at bf16 from 0.885 of the floor to 3.4e-12. A `.float32` load keeps the MXFP4 blocks and
  scales as stored and widens the floating tensors alone.
  Hunyuan's mixture is read too (`hy_v3`: Hy-MT2-30B-A3B, Apache-2.0, `NFKMLXHunyuanMoE`), three flags on
  the same feed-forward. Its first `first_k_dense_replace` layers (one) keep the dense SwiGLU at
  `intermediate_size` (`denseLeadingLayerCount`). The router scores each expert with a sigmoid of a
  float32 logit taken from the float32 hidden state, ranks the scores plus a learned per-expert bias
  (`expert_bias`, held in float32) for the choice alone, and weighs the chosen experts by their unbiased
  scores renormalized to sum to one (an `1e-20` guard on the sum) and multiplied by
  `router_scaling_factor` 2.826 (`sigmoidRouterScale`). One shared expert of `moe_intermediate_size` adds
  ungated (`gatesSharedExpert` false). Queries and keys take Qwen3's per-head norms before the rotary
  embedding (`qk_norm`), and `rope_theta` 11,158,840 is stated directly. The release names its router
  `mlp.router.gate` and its shared expert `mlp.shared_mlp`, which `moduleKey(forRelease:)` maps to the
  module's `gate` and `shared_expert`; the experts are per-expert tensors, stacked as Qwen3-MoE's are.
  The reader refuses a config that turns off the sigmoid, the renormalization, or the bias, which
  transformers always applies, one that sums the shared expert in float32 (`enable_moe_fp32_combine`),
  and one that interleaves dense layers among the expert layers. transformers 5 dispatches the experts
  to `grouped_mm` on this machine (torch 2.14), which sums the weighted outputs in float32 and rounds
  once; the port sums them the same way (`sumsExpertsInFloat32`, `NFKReferenceRounding.groupedCombined`,
  as Gemma 4's experts do). The release config's `use_grouped_mm: false` is not a field transformers
  reads.

  The released mixtures are measured on cuts at both precisions
  (`testMixtureCutPrefixesMatchTheReferenceAtBothPrecisionsRoutedAsTheReference`): Qwen1.5-MoE-A2.7B
  and Qwen3-30B-A3B to four layers, Mixtral-8x7B and gpt-oss-20b to two. Each bf16 run routes as the
  reference routed: `hf_layer_probe` with `IK_PROBE_ROUTES=1` records the experts each layer's `topk`
  call keeps, and `NFKLMMixtureFeedForward.forcedChoice` keeps them while the router still computes
  their weights. Every layer sits at 0.024 of its floor or less, and float32 matches to
  0.9999999999963851 or closer. Granite-4.0-H-Tiny is measured the same way to six layers
  (`testGraniteMixtureCutMatchesTheReferenceAtBothPrecisionsRoutedAsTheReference`, 0.099 of its floor
  at worst).
  The released experts are MXFP4 and stay packed. `*_blocks` (`uint8 [E, out, in/32, 16]`) viewed
  as little-endian `uint32` Are MLX's `mxfp4` words in its own element order — measured two ways:
  `testMXFP4PackingIsTheOpenComputeLayout` hand-decodes MLX's packing (element i in bits 4·(i mod 8)
  of word i/8, the sixteen e2m1 values, an e8m0 scale byte per 32 biased by 127) and matches
  `dequantized` exactly, and `run_reference.py gpt_oss_quant` range-fetches the first 64 rows of the
  released layer-0 `gate_up_proj` and decodes them through transformers' own
  `convert_moe_packed_tensors`, which MLX's decode of the same bytes matches at **worst |difference|
  0.0**. So `releaseWeights` maps `_blocks` → `.weight` (viewed) and `_scales` → `.scales`, and
  `installPackedExperts` swaps each fused projection for an `NFKLMQuantizedSwitchLinear(packed:…, mode:
  .mxfp4)` (that class now carries a stored `mode` and a prepacked init) before the strict apply, so
  the packed arrays land on matching structure instead of being adopted into a float layer; the
  mxfp4 `gatherQuantizedMM` runs them as they are. A release whose `quantization_config.quant_method`
  is `mxfp4` loads at `.checkpoint` precision (bf16 attention, embeddings, and head; packed experts),
  which is also what makes `verifyFits` count the bytes that will be resident — 13.8 GB, where the
  float32 doubling would have refused it. The checkpoint contract records the mode
  (`inferkit.quantization` = `bits:groupSize[:mode]`; a module mixing affine layers with MXFP4 experts
  records the affine geometry, and `matchStructure` rebuilds only affine structure — the packed
  experts are recognized by their `uint8` scales on load, an affine save's float scales being the
  tell). `testAnMXFP4ExpertModuleRoundTripsThroughTheCheckpoint` saves and reloads a packed module
  to identical logits. The tokenizer is o200k_harmony, shipped as `tokenizer.json` alone: the core
  `NFKByteLevelBPETokenizer` gained the `o200k` pre-tokenization (words split by their case pattern —
  lower-led or one-capital-led, each optionally led by one non-letter and followed by a
  case-insensitive contraction; digits in runs of at most three; a punctuation run absorbing trailing
  newlines or slashes), `releaseTokenizer(inDirectory:)` picks it by the release's exact `Split` regex
  (with `ignore_merges`, which the release sets) and extracts the vocabulary and merges when no `vocab.json` exists
  (`byteLevelFiles(fromTokenizerJSON:)`, the extraction ModernBERT's loader now shares). Token-exact
  against the `tokenizers` library over seven strings (`testTheReleaseTokenizerAgreesWithTokenizers`),
  the harmony markers included; eos is `<|return|>`. The released 20B is held to the module by shape
  from its own local shard headers (`testEveryParameterMatchesTheReleasedGPTOSSCheckpoint`, the
  fused projections against their `_blocks`/`_scales` geometry: 459 released tensors consumed, 0
  missing, 0 mismatched, 0 unaccounted) and generates through the ordinary backend
  (`testGPTOSSGeneratesOnTheReleasedWeights`, `IK_VAL_GPT_OSS`): "The capital of France is" → " Paris."
  in 4.6 s for 12 tokens, the 20B resident at 13.8 GB with its experts packed. A config key
  registered by hand while `fetch.py` is running is lost: it loads `~/.inferkit-validation.json` at
  start and rewrites it at the end, so register keys before or after a fetch, never during. Not ported: the harmony
  chat template's tool-calling structure (a raw prompt or a caller-rendered template works), and
  gpt-oss-120b, the same architecture at 65 GB.
  **Constrained decoding** (`NFKMLXConstrainedDecoding.swift`): `NFKMLXVocabulary` holds every id's
  bytes, read through the core's new `NFKTokenizer.bytesForTokenId:`; `NFKMLXByteConstraint<State>`
  walks a grammar byte by byte and caches the admissible mask per state (the uncached cost is the
  vocabulary times a few bytes; a run revisits a handful of states); `NFKMLXJSONConstraint` is JSON
  syntax with `root` (`.container`/`.object`/`.array`/`.any`), `NFKMLXChoiceConstraint` a fixed set.
  `NFKMLXJSONSchemaConstraint` (`NFKMLXJSONSchemaConstraint.swift`, 0.3.1) is the schema grammar:
  `NFKMLXJSONSchema` compiles a JSON Schema dictionary into nodes (`type` as a name or a list,
  `properties`/`required`/`additionalProperties`, `items`/`minItems`/`maxItems`, `enum`/`const` as
  byte-matched compact serializations, `anyOf`/`oneOf`, `$ref` into `$defs`/`definitions` with
  recursion, an empty schema or `true` as `any`), and the constraint walks it byte by byte over the same
  engine. The state is a set of deterministic machines, so an `anyOf` forks one machine per alternative
  the byte can open and the survivors rejoin as the bytes decide; an `any` value pushes a frame that
  delegates to the free JSON grammar. Keys are matched as raw bytes against the unwritten properties
  (a 64-bit seen mask, so keys come in any order and a duplicate is refused), an object closes only
  once every `required` key is written, a comma is refused once every key is written and unlisted ones
  are forbidden, and a key that outgrows every property becomes an unlisted one where
  `additionalProperties` allows it. `integer` refuses the dot and the exponent. Keywords that only
  narrow content (`pattern`, `format`, `minimum`, `minLength`) are ignored; ones that change what is
  admissible (`allOf`, `not`, `if`, `patternProperties`) are refused at compile time, as is a
  `required` name not under `properties`. Wired through the core's own `NFKParameterJSONSchema`
  (the key the remote backends read, so a structured-output request is engine-agnostic): the backend
  compiles it per request, throws on a schema it cannot enforce rather than running unconstrained, and
  hands the parsed document back under `NFKOutputStructured` beside the text whenever JSON was asked for
  (schema or `outputFormat`) — never guessed from JSON-looking text. Measured live on Qwen3-0.6B
  (`testASchemaConstrainedRequestOnQwen3ConformsAndReturnsStructuredOutput`): a `{city, country,
  population: integer, landlocked?}` schema comes back with exactly those keys and types. The free
  grammar's byte helpers (`advanceNumber`, `isTerminal`, `word`, `isWhitespace`, …) are module-internal
  statics so both grammars share one spelling of JSON's lexical rules. Request keys:
  `outputFormat` (`"json"`/`"json-object"`/`"json-array"`), `choices`, and the core `NFKParameterJSONSchema`. Two traps, both measured
  on Qwen3-0.6B: JSON admits unbounded whitespace, and with its preamble forbidden the greedy
  model emitted 96 tokens of blank lines — `maximumWhitespaceRun` (8 bytes) caps the detour; and
  a thinking model wants its `<think>` block, which the grammar forbids, and the leftover mass
  gave `{}` — the prompt closes the block (`<think>\n\n</think>\n\n` after the assistant marker),
  as the release's own no-think template does. A run held to a schema, to `outputFormat`, or to `choices` splits
  no reasoning (`NFKMLXLanguageBackend.splitFormat(for:)`): the grammar holds from the first token, so the whole
  reply is the answer, also where the template ends by opening the chain. **Two latent defects fixed on the way:** the release
  path passed no special tokens to the tokenizer (they live in `tokenizer_config.json`'s
  `added_tokens_decoder`, not `vocab.json`), so a ChatML marker encoded as plain text — now
  `specialTokens(inDirectory:)` supplies them and the `eos_token`; and no end-of-sequence stop was
  ever set, so generation ran to `maxTokens` — the release's eos is now the default stop when a
  request names none (a behavior change, recorded in the changelog). **Release stops (2026-10-22):** the
  default stop set is the tokenizer's `eos_token` plus every id `generation_config.json`'s `eos_token_id`
  lists, for every request; the catalog downloads the file. Qwen3's tokenizer names `<|im_end|>` alone,
  so a run without the file generated past `<|endoftext|>` into an invented next turn. The reply decodes
  without the `"special": true` ids (`specialTokenIDs(inDirectory:)`), by id as `skip_special_tokens`
  filters, keeping the ones a marker of the run's reasoning format or its tool-call format's `markers`
  contains (harmony's channels, Mistral's `[TOOL_CALLS]`), since those readers parse them. A text-level
  strip would also remove a literal the model spelled with ordinary tokens. **Output room (2026-10-22):** `NFKMLXContextRoom.bounded`
  caps a run's limit at the trained context (`NFKMLXLanguageConfiguration.contextLength`: `maximumPositions`,
  or `original_max_position_embeddings` × the `rope_scaling` factor where longer, so a YaRN-stretched Qwen3
  takes 131,072; or the release config's
  `max_position_embeddings` through model info) minus the prompt and throws when the prompt fills it. The
  bound is the trained context, not the context-length load option: that option is `contextWindow`, a
  rolling cache that drops the oldest positions, so a long conversation keeps going past it. The catalog
  declares the same figure as `NFKParameterMaxTokens`'s maximum in `measured(by:)` (least `maximumPositions`
  across variants, else `NFKMLXCatalogEntry.outputTokenLimit`). Gemma's rotary table holds 4096 positions;
  positions past it are computed from the same frequencies, which matches a longer table bit for bit. **Family sampling (2026-10-23):** the backends with their own token loop (Decoder, Granite,
  Nemotron, Gemma text, Mamba, Gemma 4 multimodal) draw through `NFKMLXStepSampling`, which keeps their
  per-step seeded `categorical(logits / T)` draw where no top-p or top-k filter is set, so seeded runs
  repeat, and draws from the shared sampler's filtered distribution otherwise. Gemma 3, 3n, and DeepSeek
  already use the shared sampler. Each reads `NFKMLXReleaseSampling` from its release directory. A catalog
  entry with variants of mixed sampling (Qwen3.5: 2B/4B/9B ship no generation config, Qwen3.8-27B samples)
  declares greedy defaults, since one descriptor states one default. **Unset token limits (2026-10-24):** `NFKMLXGenerationOptions.maxTokens` is optional-backed
  (`chosenMaxTokens`), and `NFKMLXContextRoom.bounded` takes `nil` as "run to the room": the window's room where
  `contextWindow` exceeds the prompt, else the trained context's, else `unstatedContextLimit` (256) for a
  configuration without `maximumPositions`. The developer chose OpenAI's semantics for an unset limit. **Refused values (2026-12-23):** a request a run
  cannot keep to is refused before the first pass, with an error naming the key and what it takes:
  - `NFKParameterMaxTokens` below 0 (`NFKMLXContextRoom.requireLimit(_:source:)`, which `bounded` calls). A
    limit of 0 answers with no token; Sa2VA and the translators run at least one.
  - `NFKParameterTopP` outside (0, 1] (`NFKMLXStepSampling.topP(from:)`).
  - A prompt that encodes to no token (`bounded`). A release whose tokenizer opens a sequence with a begin marker
    answers an empty prompt from that marker.
  - An `outputFormat`, `choices`, `reasoningFormat`, or `toolCallFormat` value its key does not list.
  - An `NFKParameterRepetitionPenalty` that is no number, is not finite, or is not above 0.
  - An `NFKParameterStopSequences` that is neither a string nor an array of strings.

  **Repetition penalty (2026-12-23):** `NFKMLXRepetitionPenalty` divides a held token's positive logit by
  `NFKParameterRepetitionPenalty` and multiplies a negative one by it. The held tokens are the whole prompt's,
  template markers and cached positions included, and every token the run keeps, as `NFKCoreMLLanguageBackend`
  takes them. The order is the grammar's mask, the repetition penalty, the presence penalty, the temperature,
  top-k, then top-p. The tokens stand in a lazy `[vocabulary]` mask, so a pass queued ahead of a token's read
  takes the penalty too, and a penalty of 1 makes no object and leaves the graph as it is. The logits widen to
  float32 where a penalty applies. A drafted run penalizes each verified row over the proposals before it, so it
  keeps the tokens a plain run with the penalty keeps. The draft's own rows take the penalty too, except from
  DeepSeek's draft stack and Gemma 4's assistant, whose raw proposals the penalized rows accept less often. A
  release's `generation_config.json` `repetition_penalty` is not read.

  **Stop sequences (2026-12-23):** `NFKMLXStopSequences` reads `NFKParameterStopSequences` (an array, or a lone
  string; an empty string stops nothing) and ends the run at the token that completes a match. The reply ends
  before the match, `NFKOutputFinishReason` is `stop`, also at the token limit, and the usage counts every token
  generated.
  - The match that ends first counts, and of two that end together the one listed first.
  - Only the answer is searched. A reasoning chain is neither searched nor cut.
  - Where the request offers tools, the search ends at the first marker of the call syntax, so a call is never
    cut. A syntax without a marker (a bare JSON call) reads as answer text.
  - A partial reply leaves out the end that may still become a match, beside the character whose bytes are still
    arriving, so every partial reply begins the finished one.
  - A match whose end may still open a chain or a call waits for the next token.

  Every backend that samples text reads both keys: the language backend, DeepSeek, the backends listed under
  Family sampling, Gemma 3 and 3n, T5Gemma 2, Phi-4-multimodal, the vision chat backends, and BAGEL's answers. The translators, TrOCR, Florence-2, Voxtral, Granite Speech, and
  Sa2VA decode greedily or by beams to a fixed task, read no sampling key, and declare neither.
  Weight-free: `NFKMLXStopSequenceTests` holds the matcher and the arithmetic, and `NFKMLXLanguageRequestTests`
  the backends.

  **Jobs (2026-12-23):** a text backend's `submitInferenceJobForRequest:` reports the reply as it generates and
  ends at the next token once cancelled. The language, decoder, Granite, Nemotron, Mamba, DeepSeek, Gemma 3, 3n,
  and 4, T5Gemma 2, Phi-4-multimodal, vision chat, Voxtral, and Granite Speech backends report partial text through
  `NFKMLXGenerationJob` (`NFKMLXLanguageBackend.tokenObserver`). The translators, Florence-2, TrOCR, Sa2VA, and
  Canary report progress alone through `NFKMLXRunScope.submit`, and their loops read the cancel in
  `NFKMLXRunScope.continues(after:of:)`.
  - Every partial begins the next one and the finished reply, and the job's result is the synchronous run's.
  - A run cancelled while it waits for the generation lock neither prefills nor opens a conversation.
  - A conversation a cancelled run wrote into is dropped as a failed run's is (`NFKMLXRunScope.wasInterrupted`), so
    the next turn prefills its whole prompt. The language, decoder, Gemma 3, Gemma 3n, and Phi-4 backends keep the
    positions the run computed, which their caches hold consistently.
  - Weight-free: `NFKMLXReplyControlTestSupport` holds the job checks each backend's tests call.

  **Message content (2026-12-23):** every backend reads a request's messages through
  `NFKMLXMessageContent.messages(of:)`. A list of text parts becomes the turn's text, joined by newlines in the
  order written, as the server joins it. A part of another type is refused, since media go under the request's
  own input keys. A `tool` message keeps its list for DeepSeek's result blocks. **Finish reasons (2026-10-23):** every text backend answers `NFKOutputFinishReason` through `NFKMLXContextRoom.finishReason(produced:limit:outputs:)`;
  the prefill-only backends' `generate` returns the bounded limit beside the tokens, since a run that stops
  on an end token at the last step produced fewer than the limit. **Release sampling (2026-10-22):** a
  `generation_config.json` with `do_sample` sets the request defaults (`NFKMLXReleaseSampling`), read as
  transformers' `GenerationConfig` fills a missing value (temperature 1, top-p 1, top-k 50); top-k runs
  before top-p on the temperature-scaled distribution and keeps ties at the `k`th value. The catalog
  descriptors state the same values per release (`NFKMLXLanguageRelease.sampling`, read from each
  repository's file on 2026-10-22), since an app sends the descriptor's defaults. The precedence (request,
  build option, release, library default) is stated once, in `NFKMLXGenerationOptions`' HeaderDoc;
  `sampling(from:)` applies the release step, and the three values are optional-backed so a set value counts
  even at the default. Every release-weight
  test pins `NFKParameterTemperature: 0`, so the change leaves them greedy. `NFKMLXLanguageBackend` is now
  `@objc(NFKMLXLanguageBackend)` with `hasDraftModel`, `promptCacheLength`, `resetPromptCache`.
  **Conversation caches (2026-10-07):** a request carrying `NFKParameterConversationKey` runs against
  that conversation's own `NFKMLXPromptCache` in `NFKMLXConversationCaches`, under
  `conversationCacheByteBudget` (2 GiB). `align(to:)` starts the cache over once a window has dropped
  the sequence's first positions (`NFKMLXKeyValueCache.hasDroppedPositions`): the catalog's
  context-length load option is that window (4,096 on Qwen3), and a turn past it left a cache whose
  rollback succeeded without position 0 (2026-10-23). Bytes are `NFKMLXKeyValueCache.allocatedBytes`, the sum of
  every stored array's `nbytes`, capacity included. Eviction runs after each named run, least
  recently used first, skipping the conversation that ran, so one conversation over the budget
  keeps its cache. **Keyless requests (2026-11-10):** the single unnamed retained cache is gone. A
  request without a key, unless it sets `reusesPromptCache` NO (the option now defaults to YES), runs
  against the unnamed conversation (`NFKMLXConversation.unnamedPrefix` + a UUID) its prompt resumes
  furthest into, in memory (`NFKMLXPromptCache.resumablePosition(for:)`) or on disk
  (`NFKMLXConversationSpill.resumable`), taken only where the resumed prefix is at least what the
  rollback discards of its last prompt; otherwise a new one. `promptCacheLength` reads the last unnamed conversation. The
  budget is derived per run unless set (weights, reserve, and the keys and values at the window from
  `NFKModelInfoKeyValueBytesPerToken`), and evicted, released (`releaseIdleConversationCaches`), and freed
  conversations spill through `NFKMLXConversationSpill` (generic over `NFKMLXSpillableConversation`; the
  dense cache writes `save(to:)`, its record carries no snapshot positions since any position rolls back).
  Gemma 3, DeepSeek, and Granite share it through `NFKMLXConversationKeeper`'s extension
  (`conversation(named:reuses:prompt:signature:usable:make:read:)`, `finish`, `releaseAll`, `resolveSpill`,
  `fixBudget`) and `NFKMLXConversationBudget` (weights, reserve, and `NFKModelInfoKeyValueBytesPerToken` at
  the window or context length). Their records: Gemma 3 any position (`full.`/`sliding.` exports; signature
  the sliding window), DeepSeek and Granite only the last prompt's end (`resumablePositions` empty; DeepSeek's
  `Snapshot` arrays, Granite's Mamba and attention arrays). A Gemma 3 image's soft tokens and a DeepSeek
  picture's span are keyed by digests (the pixels; the span's aligned features), so a prompt with media, keyed or
  not, reuses what it shares (2026-11-17). Gemma 3's image block attends both ways, so a resume inside it steps
  back to its first token (`NFKMLXGemma3PromptCache.rollback(by:)`), and the tower runs only where the fresh
  positions reach the image. DeepSeek resumes only at the last prompt's end, past every picture, and its tower
  runs each request. Gemma 3 is built without its release URL, so its spill is off until set.
  `NFKMLXLanguageBackend`,
  `NFKMLXGemma3Backend`, `NFKMLXDeepSeekBackend`, `NFKMLXGraniteBackend`, and the cached
  `NFKMLXDecoderBackend` (Qwen3.5/3.8, below), `NFKMLXGemma3nBackend`, `NFKMLXGemmaBackend` (Gemma 4,
  `mlx-models-gemma.md`), `NFKMLXMambaBackend`, and `NFKMLXNemotronBackend` keep conversation caches; the
  multimodal backends and the prefill-only backends do not. The store is generic
  (`NFKMLXConversationStates<State>`) and `NFKMLXConversationKeeper` pairs it with the status
  snapshot; `NFKMLXConversation.name(of:)` reads the key for all three.
  - Gemma 3 (`NFKMLXGemma3PromptCache`) keeps rows the way the dense cache does, generated ones
    included, and rolls back through `NFKMLXGemma3Cache.rollback(by:kinds:)`. Each half of the hybrid
    cache leaves the other kind's layer slots empty, so the plain `rollback(by:)`, which demands
    every layer retain the rows, always refused; `rollback(by:layers:)` limits the check to the
    layers a half serves. A prompt parting further back than the sliding window starts over, and a
    prompt with an image resets the conversation, since `<image_soft_token>` ids are the same for
    every image.
  - DeepSeek (`NFKMLXDeepSeekPromptCache`) keeps only prefill-built state: a `Snapshot` taken where a
    prompt's prefill ends. Its cache has no rollback (the window is a ring), and chunked prefill is
    held to a single pass only for chunks of at least `minimumPrefillChunk`, so the next prompt
    restores the snapshot and prefills the extension only when it extends the last prompt and both
    pieces reach that length; otherwise it prefills from the start. Draft-stack runs and runs with
    pictures do not use it. The snapshot's bytes count every captured buffer, which overstates by
    whatever the live cache also holds while a run is in progress.
  Each backend's `backendStatus` (`conversation_caches`, `conversation_cache_bytes`,
  `conversation_cache_byte_budget`, and on the language backend `prompt_cache_length`) is a
  snapshot refreshed under the generation lock after each run, reset, or budget change and read
  under a lock of its own (the language backend's `statusLock`, the keeper's on the others),
  because the counting getters take the generation lock and a status poll would otherwise wait out
  a run. A backend whose model pages its experts (the language backend, Gemma 4, DeepSeek V4) adds
  `expert_cache_bytes` and `expert_cache_byte_budget`, read live from its `NFKMLXExpertStore` under the
  store's own lock (`statusFigures`). DeepSeek's store is reachable as the backend's `expertStore`.
  `Tools/reference-parity/run_reference.py` must stay parseable by Python 3.9: the LLM oracle
  environment is 3.9, and a backslash inside an f-string expression (legal from 3.12, written for
  the music oracle) had made every mode there unrunnable — found the first time the qwen3_moe mode
  ran, fixed by hoisting the literal.
  **Customization ships** at 4B and under (`NFKMLXLanguageTraining.swift`): `NFKMLXLanguage.fineTune`
  adapts `q_proj` and `v_proj` with LoRA, PEFT's default for `qwen2`, `qwen3`, `llama`, and `mistral`,
  over `NFKMLXCausalLanguageObjective`, the `labels=` loss with a prompt's tokens unscored. Measured
  against transformers 5.16's `Qwen3ForCausalLM` (`run_reference.py qwen3_loss`, tiny untied config):
  4.8355494 vs 4.83555 with the prompt masked, 4.841082 vs 4.8410826 without, and the forward on the
  reference's weights within 1.5e-8 of its logits. `makeNet`, both `loadWeights`,
  `network(directoryURL:precision:)`, `network(weightsURL:configuration:)`, `tokenizer(directoryURL:)`,
  and `backend(network:directoryURL:options:)` are public, so a consumer loads, adapts, saves, reloads,
  and serves without `@testable`. A paged mixture of experts is refused; a resident one adapts its
  attention only. Above 4B the float32 load does not fit beside its optimizer state.
- `NFKMLXHybridLanguage` — the hybrid decoder Qwen3.5, Qwen3.6, and **Qwen3.8** are built from
  (`Qwen3_5ForConditionalGeneration`), at reference parity on the released Qwen3.5-4B (logit
  cosine 0.9999999999962, every one of the 33 hidden states exact layer by layer). Qwen3.5-9B at float32
  and Qwen3.8-27B (about 54 GB at bfloat16) do not fit whole here; each streams its later layers and is
  measured against a layer-by-layer reference, below.
  The per-layer isolation harness found three defects a shape check could not:
  the family normalizes with `x · (1 + w)` where the dense Qwen3 stack and Gemma 4 both scale by
  the weight directly — two conventions from the same vendor, indistinguishable by shape, different in
  every number (the gated norm inside the recurrence is the plain kind even here). The full-attention
  projection interleaves queries and gate per head: it is viewed as `[.., heads, 2·headDim]` and
  split on the last axis, so taking two contiguous halves of the flat width takes the wrong channels
  entirely. And the gate is applied as a plain `sigmoid`, despite the config field being named
  `output_gate_type: swish` — the implementation is what the weights were trained against. The
  recurrence itself also needed the query scaled by `1/√headDim` and the decay applied before reading
  the state rather than after.
  Three quarters of its layers replace attention with a **gated delta-rule recurrence** — a fixed-size
  state instead of a growing key-value cache, so cost is linear in sequence length — and every fourth
  layer is full attention whose output is gated. The shapes decode the design: `q_proj` is
  `[12288, 5120]` where 24 heads × 256 would be 6144, because the query projection also emits the
  output gate, which is applied as a plain sigmoid; `in_proj_qkv` is 10240 = two key streams of 16×128 plus a value stream of
  48×128; `A_log` and `dt_bias` are `[48]`, one decay and one step per value head; and
  `partial_rotary_factor` 0.25 turns only 64 of each head's 256 channels. Beside the 4B measurement,
  `NFKMLXHybridLanguageTests` checks every one of the 27B decoder's 851 parameters against that
  checkpoint's own safetensors headers, name by name and shape by shape — read with HTTP range
  requests, about a megabyte instead of 54 GB — with zero missing and zero mismatched. The converse is asserted too, so the parts deliberately absent are named rather
  than overlooked: 333 tensors are the vision tower and 15 the multi-token-prediction head, and
  851 + 333 + 15 is the checkpoint's full 1199. A small configuration also runs end to end, and the
  recurrence is checked to be causal (appending tokens cannot change an earlier token's output).
  The one layout difference is the depthwise convolution: PyTorch stores `[channels, 1, kernel]` and
  MLX `[channels, kernel, 1]`, which the structural test compares as a loader would.
  The delta rule widens its queries and keys to float32 before normalizing them, as transformers 5.17's
  chunked rule does; 5.16 and earlier normalize at the input's type and then widen. The orders agree in
  float32 and differ at bf16, where the 5.17 floor is 2.30e-05 against 5.16's 3.06e-05.
  `normalizesKeysInFloat32` selects the order, and Open-Jev sets it false because its adapters pin
  5.10.2. The bf16 records are `qwen35_4b_bf16_v517` / `qwen35_4b_f32_v517`; the float32 parity tests
  keep their 5.16 records, which agree with 5.17's float32 to 2.4e-07 (5.17 also rewrote the chunked
  solve).
  Qwen3.5-2B and -9B run under this decoder as Open-Jev's base (`NFKMLXOpenJev`, in
  `mlx-models-embeddings-retrieval.md`), which measured the 2B release through a LoRA adapter at
  float32: all 25 hidden states at worst cosine 0.9999999999956228. Those releases tokenize with the
  core's `qwen35` pre-tokenization, which the text backend now selects from their regex. The recurrence
  runs token by token, so a 90-token prompt is 90 sequential steps per linear layer; that, not the
  parameter count, dominates a short prompt's cost and a fine-tune's graph. `backend(directoryURL:)`
  (registered `qwen3.5-2b`, `qwen3.5` for the 4B, `qwen3.5-9b`, and `qwen3.8-27b`) serves text through `NFKMLXDecoderBackend`, which Qwen4-Exp (`qwen4-exp`) shares:
  a message list rendered through the release's chat template, and generation stopping at every id
  `generation_config.json` names, because an instruct release ends a turn on a marker only that file lists.
  Qwen4-Exp is prefill-only. The hybrid decoder generates through `NFKMLXHybridCache`
  (`NFKMLXDecoderBackend.isCached`): the full-attention layers' keys and values in an
  `NFKMLXKeyValueCache` whose slots are those layers' indices (the window and the quantization bound them
  alone; a pass's mask length is read from the first full-attention layer's slot, since layer 0 is a
  recurrence), and each recurrence layer's last `kernel - 1` fused-projection rows before the convolution
  and its float32 state. The convolution runs over the cached rows joined to the new ones, unpadded, which
  is the zero-padded convolution where the rows are zeros. `prefill` runs the prompt in passes
  (`prefillPassLength`: at most 2048, halved while a pass's scores pass 1 GiB, cut to whole 64-position
  chunks short of the prompt's end, so the chunked rule splits where one pass would), and `lastLogits`
  projects only the last position, since a 23K-token prompt's full logits over 248 320 entries are 23 GB.
  As transformers 5.17's `Qwen3_5GatedDeltaNet` does with a cache, a pass of more than one position (or
  the first) runs the chunked rule from the cached state (`torchChunkGatedDeltaRule(…initialState:)`, which
  returns the final state transformers' `output_final_state` gives), and a single cached position runs the
  per-step rule from it. Under the fast arithmetic both run as `NFKMLXGatedDeltaKernel` (one thread per value
  channel, its `keyWidth`-float column of the state in registers, at most 256), a single cached position of
  a recurrence layer runs as one compiled step (`NFKHybridBlock`, `compile(inputs: [self])`, skipped for a
  streamed layer whose weights move), and an attention layer reads the cache through
  `MLXFast.scaledDotProductAttention`. A cached call keeps an exact copy of its convolution's last inputs, and
  the layer's output waits on that copy and on the state, so a pass leaves no layer's convolution window or
  chunked-rule intermediates held (`testALongCachedPassKeepsOnlyItsStateAndTheConvolutionsLastInputs`;
  `mlx-runtime-gotchas.md`). Through the cache the float32 2B matches the uncached pass token for
  token, worst logit cosine 0.9999999999947 over 16 steps after a 201-token prompt
  (`IK_PARITY_QWEN3_5_CACHED`).
  **Conversations (2026-11-10):** the cached `NFKMLXDecoderBackend` keeps an `NFKMLXHybridConversation` per
  conversation in an `NFKMLXConversationKeeper`: the live `NFKMLXHybridCache`, the token ids it holds, and up to
  four `NFKMLXHybridSnapshot`s, evaluated copies (`x * 1`, since a slice pins its pass) of every recurrence
  layer's convolution inputs and state. Snapshot positions (`snapshotPositions`): the chunk boundary at or
  before the turn start, each multiple of 4096 inside the prefill, and the reply's end. The turn start is where
  the prompt's tokens part from the same messages rendered without the generation prompt. `resume(for:)`
  continues the live cache when the prompt extends every held token, else rolls the attention slots back
  (`rollback(by:layers:)` over the full-attention layers, since the linear slots hold no rows) to the newest
  snapshot inside the shared prefix and restores the recurrence from it, else starts over; a window that has
  dropped positions starts over. The reason a snapshot is needed: a turn's prompt ends `<think>\n`, and the next
  rendering writes `<think>` then `\n\n` or the reasoning, which BPE splits differently, so exact extension
  (the Granite/DeepSeek rule) fails one token before the old prompt's end on nearly every turn. A pass short of
  the prompt ends on an absolute multiple of 64 (`prefillPassLength(position:)`), identical to the old rule
  from position 0, so a resumed prefill splits the delta rule's chunks where a full one does. Lookup: the key,
  else the unnamed conversation (`\u{0}unnamed.<UUID>`) the prompt resumes furthest into, taken only when the
  resumed prefix is at least what the rollback discards of that conversation's last prompt (`promptLength`), so
  one client never discards most of another's conversation. The reply is not weighed: a five-token prompt with
  an eight-token reply must still continue. Budget: `NFKMLXResidencyBudget.current()` less the weight bytes, the reserve, and
  `NFKMLXHybridConversation.bytes` at the window (or context length), recomputed per run unless set; the
  conversation that ran is kept. Spill: evicted, released, and unloaded conversations go to
  `NFKMLXConversationSpill` (arrays in safetensors plus a JSON record of name, tokens, snapshot positions, and
  options; a read removes the files; least recently written trimmed past 8 GiB) under
  `Caches/InferKit/Conversations/<digest of release path, config.json mtime, identifier, precision and
  quantization>`; a model holding adapters spills none. 27B sizes: one snapshot about 154 MB, the 8-bit keys and
  values about 33 KB a token. Drafted runs keep nothing. Parity: `testTheReleasedDecoderContinuesATurnAsAFullRerunDoes`
  (`IK_PARITY_QWEN3_5_CONVERSATION`, oracle mode `qwen3_5_conversation`): the float32 2B's second turn of a
  templated chat (186 tokens) resumes at the turn-start snapshot 128 and gives transformers 5.17's full re-run
  at worst logit cosine 0.9999999999908 over 16 steps, the greedy tokens equal; a fresh run of the whole prompt
  measures the same 0.9999999999908, and the resumed run agrees with it to 0.99999999999999. The oracle passes
  an all-ones attention mask: given `pad_token_id` `<|im_end|>`, which is not the release's configured end id,
  `generate` masks every `<|im_end|>` in the prompt. Its `min_new_tokens` suppresses the end id before choosing,
  so the test compares the greedy token with the raw logits' argmax. The 27B served through the chat route with no
  conversation key (4-bit weights, a 64K window, an 8-bit cache, `IK_TIME_QWEN3_8_27B_FOLLOWUP`): a 24,806-token
  first turn answered its first delta in 898 s (swap-bound, 16 GB of swap during that prefill), and the two
  follow-ups, 24,869 and 25,018 of their tokens cached, in 3.2 s and 3.0 s; footprint 17.2 GB after, peak 19.5 GB. The 27B at 4 bits with an 8-bit cache, release build, M1 Max: 13.3 tokens/s
  decoding after 64 tokens, 8.9 after 23,000, a 23,000-token prefill at 64 tokens/s, peak 17.6 GiB under the
  standing limits; a debug build decodes at 8. A drafted run keeps `NFKMLXPrefillDrafting`, which re-runs the sequence: drafting
  through the cache, which would roll the recurrent state back on a rejected proposal, is not built. A
  quantized load (`quantizationBits`) packs each layer as its last tensor arrives
  (`loadQuantizedWeights`), then the output projection; it is held resident, since a streamed layer is
  read as stored. `NFKMLXQwen4Exp.network(directoryURL:precision:residency:)` returns the bare decoder,
  which `backend(directoryURL:precision:residency:)` returned before it built the text backend.
  **Streamed releases.** `backend(directoryURL:precision:residency:)` holds the first layers that fit the
  working set and reads the others from the release on every pass (`NFKMLXHybridLanguageNet.layerStream`).
  A streamed layer at `.checkpoint` takes the type most of the release carries, as the whole load gives
  `A_log` and the recurrence's norm. The reference is `run_reference.py dense_layerwise`, which builds
  transformers' model on the meta device and reads each layer as the forward reaches it; on the 4B its
  logits, 33 hidden states, and greedy continuation equal a whole load's bit for bit.
  - Qwen3.5-9B at float32: 23 of 32 layers streamed, 9.94 GB a pass, 29 s a pass; worst hidden state
    0.99999999999486 (entering layer 17), logits 0.99999999999711, argmax 5/5, greedy 16/16.
  - Qwen3.8-27B at bfloat16 against the bfloat16 reference: 49 of 64 layers streamed, 37.3 GB a pass,
    24 s a pass; worst hidden state 0.99992071, logits 0.99998287, argmax 5/5, greedy 16/16.
  **Drafts.** Each release is a catalog entry of its own, and a smaller one drafts for a larger
  (`backend(directoryURL:draftDirectoryURL:precision:residency:draftBits:)`, the draft quantized to 4
  bits with its embeddings). Qwen3.5-9B with half its layers streamed (19 of 32), drafted by the 2B,
  keeps its greedy reply in 4 rounds, 12 of 14 proposals kept.
  **Customization ships** at 2B and 4B (`NFKMLXHybridLanguageTraining.swift`):
  `NFKMLXHybridLanguage.fineTune` adapts every attention projection plus the recurrence's `in_proj_qkv`
  and `out_proj` with LoRA, the target set of the adapter released for this decoder (Open-Jev on
  Qwen3.5-2B), because PEFT names no default for `qwen3_5`; the decay, the convolution, and the gate
  projections stay frozen. The objective is `NFKMLXCausalLanguageObjective`, measured against
  transformers 5.16's `Qwen3_5ForCausalLM` (`run_reference.py qwen3_5_loss`, three recurrence layers and
  one attention layer): 4.5920973 vs 4.5920973 with the prompt masked, 4.528306 vs 4.528306 without, the
  forward on the reference's weights within 7.7e-7. A fine-tuned file reloads through
  `network(weightsURL:configuration:)` (its convolution already in this module's layout), and
  `backend(network:directoryURL:)` serves it. Qwen3.8-27B is ~54 GB and stays offline.
  **Bidirectional full attention** (`NFKMLXHybridAttention.bidirectional`, through `normalizedHidden(_:attention:)`
  and `hiddenStates(_:attention:)`) drops the causal mask from the full-attention layers only; the
  convolution and the delta rule read the prefix in either mode. pplx-decider (`NFKMLXPplxDecider`, in
  `mlx-models-embeddings-retrieval.md`) runs this way, and at half precision it takes torch's MATH SDPA
  (`NFKMLXHybridConfiguration.halfPrecisionAttention = .sdpaMath`: transformers' repeated key and value heads
  through `NFKReferenceRounding.mathAttention`), since its release loads with `attn_implementation="sdpa"`; the
  language model keeps transformers' eager attention, and float32 takes the fused kernel either way.
  `moduleKey(forReference:)` also reads a
  `Qwen3_5Model` save, whose decoder sits under `language_model.` with no `model.` wrapper.
  `loadQuantizedWeights(into:fromDirectory:bits:groupSize:includeEmbeddings:)` packs a release as it reads
  the shards: each layer's reads are evaluated alone, then the layer is installed, quantized, and evaluated
  when its last tensor arrives, so a release past the working set (Qwen3.8-27B) loads at the size of its
  packed form, and no packing command buffer waits on the disk (the GPU-timeout mechanism of
  `mlx-runtime-gotchas.md`); it equals packing after a
  `.checkpoint` load element for element (`NFKMLXPplxDeciderTests`). The backend factory loads through
  `loadPackedWeights(into:fromDirectory:bits:groupSize:)`, which writes the packed decoder beside the release
  (`inferkit-packed/q<bits>-g<group>.safetensors`, `NFKMLXWeights.save`, then a manifest of the release files'
  names, sizes, and modification dates) and reads it on later loads through `matchStructure`. The developer
  approved the disk use (2026-11-06): about 15 GB for Qwen3.8-27B at 4 bits. A manifest that no longer matches
  repacks; the manifest is written after the copy, so a killed write leaves no manifest and the next load
  packs. A model description's storage bytes count the copy, since it sits inside the release folder.
- `NFKMLXQwen4Exp` — the Qwen4-Exp decoder (`Qwen4ExpForConditionalGeneration`), which
  **Qwen3.8-Flash-Next** is the released 180B instance of. It keeps the hybrid family's skeleton and
  adds four mechanisms nothing else in the package uses, so it is a port rather than a configuration
  of `NFKMLXHybridLanguage`.
  **Hyper-connections** replace the residual stream: the state is carried `hc_count` times over
  (4 x 2560 = 10240 wide), and each block reads a learned mixture of the streams and writes a learned
  share back to each. The usual pre-normalization is gone with it — the mixer's own grouped norm does
  that work, which is why a layer carries no `input_layernorm`. The read is
  `sigmoid(up(silu(down(x̂) / hc)))` against the normalized streams, averaged; the write is
  `2 · sigmoid(inject(x̂) / hc)` per stream. The residual added back is the RAW input, not the
  normalized one.
  **Per-layer embeddings over hashed n-grams** sit on one layer (`ple_layer_ids` [2], one-indexed).
  Each token's 2- and 3-gram hash into a table whose every head has a distinct PRIME vocabulary size,
  taken in order across the layers' heads from `ngram_vocab_size_base`; the multipliers come from a
  SplitMix64 stream seeded by the layer index. The release ships both as buffers and this module
  derives them, which the parity test holds to the shipped values and the structural test confirms on
  the release: sixteen primes above twenty million, padded to a multiple of 128, give the released
  table's 320,001,536 rows exactly. The hash refuses to read across an end-of-sequence token, so a
  segment's first tokens hash against the end token rather than the previous document. The features
  gate per stream by a sign-preserving square root of the key-query score, and a DILATED depthwise
  convolution (dilation = `ngram_size`, so each tap reaches one n-gram further back rather than one
  token) adds local context.
  **A query-sparse-attention indexer** fronts every full-attention layer. A small side network pools
  each complete run of `indexer_compress_ratio` keys into one block key positioned at the block's
  FIRST token, scores the blocks as a sum of rectified head dot products, and keeps the best
  `indexer_budget / compress_ratio`; the trailing tokens that fill no block are always kept. The
  **Ties among the rectified scores are arbitrary in the reference and cannot be matched by
  construction.** `relu` floors a block's score at exactly zero, so two blocks can tie, and
  `torch.topk`'s choice among equal values is a partial-sort artifact with no reproducible rule. This
  port selects by the sorted indices (`argSort`, which resolves a tie toward the lower block index),
  which is the same FAMILY as the reference's index-based selection and the reason the measured mask
  agrees — selecting by a threshold at the k-th value instead would keep every tied entry and diverge.
  The measured configuration does not depend on it: instrumenting the oracle's eleven `topk` calls
  shows seven zero scores and the k-th value landing on zero twice, but NO call where more entries
  tied the k-th value than there were slots, so tie-breaking never had to choose. At released scale it
  may. A tie means two blocks of identical zero relevance, so a divergence there selects a different
  irrelevant block rather than a wrong one, but it is unmeasured and should be read that way.
  result is a mask, so the attention itself is the family's ordinary gated one. The release's
  `config.json` calls these layers `full_attention`, and the reference rewrites every such entry to
  the sparse kind, because a layer that carries an indexer never attends to the whole prefix — the
  config reader does the same rather than building twelve layers that would quietly attend to
  everything.
  **512 experts** with ten active and a shared expert beside them, the experts stored as the bare
  `gate_up_proj` / `down_proj` parameters Qwen3-Next uses, with the gate in the first half of the
  fused rows rather than interleaved as gpt-oss's are.
  The released weights are 360 GB across 131 shards, so the arithmetic is measured at the size the
  oracle builds (`run_reference.py qwen4_exp`, no checkpoint): logit cosine 0.99999999999997, the
  same argmax at every position, and nine seams recorded so a divergence localizes to a mechanism —
  hashed n-gram rows exact, the indexer's selected-token mask exact, and the n-gram features, PLE
  output, hyper-connection read and write shares, recurrence, mixture, sparse attention, and all five
  hidden states at 0.99999999999990 or better. The one defect the seams found was the indexer's block
  count: MLX's `/` on integers promotes to float, so `(position + 1) / ratio` let a query see the
  block it sits halfway through, which cost the last layer and nothing before it. A floor division
  fixed it.
  The released 180B is covered structurally instead — 1163 decoder parameters against the checkpoint's
  own safetensors headers, read by HTTP range request, 0 missing and 0 mismatched and 0 unaccounted —
  and the converse is asserted too, so the parts deliberately absent are named: 333 tensors are the
  vision tower, 31 the multi-token-prediction head, 3 the derived hash buffers, and 128 the n-gram
  table's shards, whose rows are checked to sum to the one table this module looks up. The tower's
  tensor names and geometry are the Qwen3-VL ViT's with `deepstack_visual_indexes` empty, so the
  encoder this package already runs is the likely fit for it; nothing here has been wired to it or
  measured against it, which is what makes the tower out of scope rather than pending.
  Scope: the text decoder, prefill only, like the hybrid and DeepSeek beside it. **Customization is
  ruled out**, on the constraint rather than the design: the smallest release of this architecture is
  the 180B, whose n-gram table alone is 51 billion parameters, and no size of it exists that a
  consumer machine holds — there is nothing here to fine-tune. An adapter trained elsewhere merges
  and loads through the ordinary factory.
  The indexer's scores sum per-head products rectified at zero, so at the oracle's two heads a quarter
  of the query/block scores are exactly zero and tie, and which tied block `torch.topk` keeps is not a
  rule. A second record widens the indexer to eight heads (`IK_QWEN4_INDEXER_HEADS=8 run_reference.py
  qwen4_exp`, `IK_PARITY_QWEN4_EXP_HEADS8`, run under `qwenimagevenv`, the environment that reproduces
  the first record byte for byte): the selection matches exactly and the logits read
  0.9999999999999756. The oracle's hyper-connection shares differ by up to 0.36 across the three
  streams and the streams sit 73% apart after the first layer, so the record discriminates a share
  written to the wrong stream, the defect DeepSeek's near-identical copies hid. Its delta rule
  normalizes the queries and keys in float32, after widening them, as transformers 5.17's chunked rule
  does; normalizing in bf16 first put the released cut's first layer at 0.75 of its floor, and the
  fix at 0.14. The released weights are measured on a cut to the first two layers
  (`testQwen4ExpCutMatchesTheReferenceAtBothPrecisionsRoutedAsTheReference`), both linear attention
  with 512 experts and ten kept, the float32 run paging the experts and the bf16 run routed as the
  reference routed. `ple_layer_ids` counts from one, so the release's `[2]` names the cut's second
  layer: the cut empties it and leaves the 102 GB n-gram table out, and both sides run that layer
  without it. The sparse-attention indexer keeps 512 blocks of four tokens, so it discards blocks only
  past 2,048 tokens; it is measured on a cut to the first four layers, the fourth the first
  full-attention one (`IK_VAL_QWEN4_EXP_CUT4`, 24.2 GB), over the first 3,072 tokens of a text
  (`testQwen4ExpIndexerCutMatchesTheReferenceAtBothPrecisions`). At float32 the selection is the
  reference's for every one of the 1,021 queries past the budget, and the sparse-attention layer on the
  reference's input reaches 0.9999999999990795. At bf16, 3 queries decide 6 blocks differently, each
  within 1.2e-4 of the reference's 512th score (`IK_PROBE_INDEXER=1` records every query's block
  scores); the queries and keys a score multiplies are bf16, so the bar is one bf16 step. The sparse
  attention at bf16 sits at 0.0024 of its floor. The cut's mixtures run in neither test: over 3,072
  tokens each reaches all 512 of its experts, a 5 GB bf16 bank the paged store stacks beside the
  experts it materializes, past what this machine holds beside the rest. The routing records come from
  the mixture's own `topk`: the indexer calls `Tensor.topk` once per query, which a recorder scoped to
  the whole layer took for a second routing. The oracle drives `Qwen4ExpForConditionalGeneration`, whose tensor names match the
  release's (the text class matches 1 of 386), with no cache, since transformers refuses a cache with
  no attention layer to measure. `testQwen4ExpCutLinearAttentionStepsMatchTheBFloat16Reference` holds
  each step of the first linear attention on the reference's own inputs, from the function probe.
  **Catalog revision (2026-11-21).** The catalog measures `Qwen/Qwen3.8-Flash-Next` at `de4b8e4d`, the
  revision of the validation cuts. Qwen's `812d96e1` (2026-11-07, "Add a response template and generation
  tags", after the README-only `7ecef55a`) changes `chat_template.jinja` (8,952 to 9,004 bytes) and
  `tokenizer_config.json` (17,928 to 9,984 bytes; the earlier one embeds the 8,952-byte template), and no
  weight or `config.json`. The backend reads both: the template renders a message list, and
  `tokenizer_config.json` gives it `bos_token` and `eos_token`. The release is pinned to the measured
  commit (2026-11-22): `NFKMLXQwen4Exp.measuredRevision` holds the full SHA, the catalog's source names it,
  and `backendWithRepo:revision:cacheDirectoryURL:…` reads it for `NFKMLXQwen4Exp.repository` when
  `revision` is nil. **Adopted `812d96e1` (2026-11-25).** Its `tokenizer_config.json` differs from the earlier
  one only in `chat_template` (moved out) and a new `response_template`, which nothing here reads; `bos_token`
  and `eos_token` are unchanged. The new template wraps each assistant turn in `{% generation %}` and moves
  `<|im_end|>`'s newline outside it. Rendered by transformers 5.17.0 over 20 cases (one turn, a system turn
  with history, `reasoning_content`, `<think>` history, and a tool call, each with and without the
  generation prompt and thinking), both templates write the same prompt. `NFKMLXChatTemplateEngine`
  renders a `generation` block's body unchanged. The measured commit is now `812d96e1`.
- `NFKMLXDeepSeek` — the DeepSeek V4 decoder (`DeepseekV4ForCausalLM`): Multi-head Latent Attention
  over a mixture of experts, a third architecture family beside the dense stack and the hybrid.
  Its arithmetic is measured — at a tiny all-sliding configuration against transformers' own
  plain-PyTorch implementation, which shipped after this port was written and is the third-party
  oracle DeepSeek's GPU-only inference code could not be (`run_reference.py deepseek_v4`,
  `IK_PARITY_DEEPSEEK_TINY`): every layer's hidden state 1.0000000000 and the logits 0.9999999999999908,
  with the oracle saving its weights in the release naming so the module loads them strictly. With
  every layer sliding and the sequence shorter than the window, the reference degenerates to exactly
  the dense-with-sink path this port computes, so the measurement covers the MLA projections, the
  per-head query norm, the trailing interleaved rope, the sink softmax, the output de-rotation, the
  grouped output projection, both routers, the clamped SwiGLU experts, and the hyper-connections. The
  compressor and indexer stay outside it (no compressed window closes at that length). The released
  weights still cannot run here — the measurement is of the implementation, not the checkpoint.
  The measurement immediately found a wrong class the structural check could not: the head's
  collapse (`NFKDeepSeekHyperHead`) predicts only read gates, so `hc_head_fn` is `[copies, copies ×
  hidden]` — and the module had built the full block connection there, `[(2 + copies) × copies, …]`.
  The structural check compares declared shapes against the release and the declaration was right, so
  it passed while the module was wrong; MLX's `update(parameters:)` then adopts a checkpoint's shapes
  wholesale, so a real load would have crashed in the forward, not at load.
  The hybrid's checkpoint is bf16, so a float module's shapes match it exactly; this one is
  **quantized**: attention is fp8 with 128×128 block scales and a routed expert is 4-bit packed two
  to an int8 byte, so `w1` is stored `[2048, 2048]` where the float weight is `[2048, 4096]`. The
  structural check therefore derives what each float parameter looks like stored, and because that
  derivation is an assumption, `testTheQuantizedLayoutIsWhatTheReleaseUses` asserts it against the
  observed dtypes and shapes instead of trusting it.
  Implemented: low-rank queries (`wq_a` → norm → `wq_b`), one shared latent key-value per position
  (`wkv` → norm) which is what keeps the cache small, a grouped low-rank output (`wo_a` applied per
  group of heads, then `wo_b`), the learned per-head `attn_sink`, rotary on the head's trailing
  channels, and the mixture of experts — square-root-softplus scoring, a bias that steers selection
  without entering the weights, renormalize-then-scale by `routed_scaling_factor`, the clamped SwiGLU,
  and one shared expert every token passes through. The first `num_hash_layers` route by a
  `tid2eid` table indexed by token ID rather than by the hidden state, which changes which parameters
  those layers carry, so the boundary is asserted.
  The compressor and the sparse indexer are implemented. `NFKDeepSeekCompressor` pools
  `compressRatio` consecutive positions into one: each contributes a value (`wkv`) and a score
  (`wgate`), the scores softmax across the window so its positions compete, and `ape` is a learned
  per-slot bias so a position's weight depends on where it sits as well as on what it holds. At ratio
  4 the projections are twice as wide and a second, overlapping window is pooled alongside — shifted
  back by one window so a boundary is covered from both sides, with the first window's absent
  predecessor filled with zero values and −inf scores. `NFKDeepSeekIndexer` runs its own compressor,
  projects the layer's low-rank query into an index space, scores every compressed position, combines
  the heads by a learned weight, and keeps the best `index_topk` — masking any window not yet complete
  at the querying position, which the reference marks −1. The reference's Hadamard rotation is
  applied to both the query and the compressed keys before fp4 quantization; being orthogonal and
  shared it cancels in the dot product, so float32 skips it, and bf16 applies it because the release
  rounds the rotated values (`nfkDeepSeekHadamardRotated`, below).
  **V4 is measured against its release's OWN code, and that found the decoder unfinished.** Every V4
  release ships `inference/model.py`, and it imports the same six kernel symbols V4.1's does, so the
  same CPU shim stands it up (`run_reference.py deepseek_v4_release`, `deepseek_v4_pro_release`, and
  `_bf16` and `_decode` variants). V4 Flash and V4 Pro share one `model.py`; Pro 0813 has its own,
  which moves `hc_head` onto the block and adds a draft stack. The tiny configuration reaches what
  the transformers comparison could not: ratio 4 pooling overlapping groups with its own indexer
  keeping 3 of 5 groups, ratio 8 standing in for 128, a token-table layer, and YaRN at an original
  length of 16 under a 20-token sequence. Measured, the attention sat at cosine 0.37 to 0.70 in every
  layer, and six defects were behind it:
  - A V4 compressed layer never attended to its compressed positions. The 0.3.1 source says so ("not
    implemented here"); the compressor and indexer ran and their output was dropped. V4.1's path
    attended to them only under its shared-cache layout. The attention now reaches them for any
    layer that owns a compressor, and a layer without an indexer takes every group complete at the
    querying position, as `get_compress_topk_idxs` lists.
  - A V4 layer attended to every earlier position. It received the stack's causal mask, where the
    release windows every layer; the window is now applied inside the attention for all versions.
  - The rotary multiplied its channels by YaRN's attention factor (0.1·ln 16 + 1 ≈ 1.28 on every
    release), and the de-rotation multiplied again. The release's `precompute_freqs_cis`
    interpolates the frequencies and builds unit-magnitude rotations. No oracle had YaRN on before
    this one, so V4.1 carried it too.
  - `configuration(fromHuggingFace:)` never set `normalizesQueryHeads` or
    `compressedLayersRotateAtCompressedBase`, so a V4.1 release read from its directory normalized its
    query heads and rotated its compressed layers at the wrong base, unlike the `v41Flash` preset the
    parity tests build from. Both releases rotate a compressed layer at `compress_rope_theta` with
    YaRN and a sliding one at `rope_theta` without it.
  - The presets disagreed with their releases: Pro carried Flash's routing scale (1.5 for 2.5),
    output groups (8 for 16), index top-k (512 for 1024) and layout, and no preset carried YaRN.
    `testEveryPresetIsItsReleasesConfiguration` now compares every stored property of each preset
    with its release's `config.json`, read the way a load reads it, by reflection, so a field added
    later is covered without naming it.
  - The overlapping compressor had no decode state. The release parks two windows at ratio 4, pools
    the previous window's first half with the current one's second half and then shifts; the port
    parked one, added `ape` across a whole chunk (which broadcast only for a chunk of 1 or of the
    ratio), and the indexer's own compressor kept no cache at all. It now parks under
    `NFKMLXDeepSeekCache.indexerState(_:)`, so a snapshot copies it with the rest.
  With those, V4 and V4 Pro 0813 read logit cosine 0.9999999999999812 and 0.9999999999999851 with
  every layer 1.000000000000 on the reference's own input, and decode five steps past an 11-token
  prefill with every token the reference's; the transformers comparison is unchanged at
  0.9999999999999908.
  **V4 Pro 0813's draft stack ships, measured against its own code.** 0813's `model.py` carries a
  DSpark stack of its own, and its checkpoint holds three stages of 384 experts each: the stages
  route over the decoder's experts, which is what a config without `dspark_n_routed_experts` means.
  Its `config.json` says `num_nextn_predict_layers: 1`, which contradicts both the checkpoint and the
  release's own `inference/config.json` (`n_mtp_layers: 3`), so `configuration(fromHuggingFace:)`
  counts the `mtp.<n>` stages in a `model.safetensors.index.json` beside the config where there is
  one. Four things differ from V4.1's stack, each a property: the main states are the target layers'
  OUTPUTS (`draftReadsTargetLayerOutputs`; V4.1 reads the stream entering them), the Markov tables
  are named `markov_w1` and `markov_w2` (`draftMarkovTableNames`), the last stage collapses its copies
  through its own learned `hc_head` as the decoder does, and the stages are V4 blocks (their own read
  weight per sub-block, V4's query-head norm). Against `run_reference.py deepseek_v4_pro_dspark`, from
  this port's own decoder: main states, each stage's attention and block, the draft logits and the
  confidence at 0.99999999999992 or better in float32, the drafted block the reference's; in bf16 the
  18 float32 draft parameters are the constructor's, and the main states, stage 0's attention, both
  stages' block outputs and the heads are bit-exact. Stage 1's attention seam differs in 9 of 192
  elements (cosine 0.99999986), traced to one element of `wo_a`'s output: torch's value there is the
  exactly rounded one (it equals a float64 sum rounded once), and MLX's float32 sum of 64 products
  lands one bf16 step away; `wo_b` spreads it, and the block's output absorbs it. Along the way the
  rotary tables became correctly rounded (`torch.polar` builds them so; the GPU's float32 `cos`
  and `sin` are not), which did not move this seam but removes a real source of the same kind. The
  stack reloads from 0813's own names and a greedy speculative run is the plain run token for token.
  **The stored "V4 Flash" files are not the live V4 Flash.** `<validation root>/deepseek-v4-flash`
  holds a DSpark-shaped release (72317 tensors, three draft stages of 256 experts, `dspark_*` fields
  in its config), while `deepseek-ai/DeepSeek-V4-Flash` today serves 69187 tensors with one classic
  MTP stage (`e_proj`, `h_proj`), no `dspark_*` fields, and a `model.py` that builds that MTP block.
  No repository or commit reachable on 2026-09-23 matches the stored files. The `v4Flash` preset and
  the structural test follow the stored files; the live Flash's MTP block is not built.
  **In bf16 V4 is bit-exact, and five rounding points differ from V4.1's.** V4's `RMSNorm` builds a
  float32 weight, so every norm weight is held float32 (`holdsNormWeightsInFloat32`, 100 float32
  parameters in Flash's record, 104 in Pro's, 0 disagreeing). The per-head query norm is written as
  torch computes `q *= rsqrt(q.square().mean(-1) + eps)` on bf16: the mean summed in float32 and
  rounded once, `eps` added at float precision, and `rsqrt` as torch's bf16 kernel computes it, a
  square root rounded to bf16 and a reciprocal rounded again (100% of 100,000 values; a correctly
  rounded `rsqrt` agrees on 75%). The learned copy-collapse returns the stream's dtype, which the
  release's `hc_head` does with `y.to(dtype)`. The indexer rotates its query and keys through a
  Hadamard transform in bf16, applies its head-weight scale at float precision, and sums the heads
  in float32 before rounding, as torch sums a bf16 tensor. The oracle supplies `fast_hadamard_transform`
  itself, a CUDA library with no third-party transcription (transformers omits the rotation): the
  library's own `hadamard_transform_ref` with the kernel's float32 accumulation and one rounding.
  Measured, 0 elements differ at any layer of either release, the logits read 1.0 and
  0.9999999999999999, the index scores are identical at prefill and at every decode step, and a
  configuration read from a V4 release now computes in bf16 as V4.1's does.
  Hyper-Connections are implemented, and finding them corrected a real mistake here. The `hc_*`
  parameters are not a hash-clustering head, which is what this file previously called them: the
  residual stream is `hc_mult` (4) parallel copies of the hidden state, so every block works on
  `[batch, length, 4, hidden]`. A block predicts its mixing weights per position from the copies
  themselves — `hc_*_fn` projects the flattened, RMS-normalized copies into a read weight per copy, a
  write weight per copy, and a copy-to-copy matrix that is softmaxed and then **Sinkhorn**-normalized
  toward doubly stochastic so the copies do not collapse into one another. The copies are reduced to
  one stream before attention and before the feed-forward, and expanded back after each; `hc_head_*`
  collapses them at the top.
  The structural check missed it entirely. It compared every parameter the
  port declares against the release and reported zero problems, because it only asked "does what I
  declare exist" and never "does everything in the release exist here". A whole mechanism sat in the
  checkpoint with no counterpart in the code. `testEveryReleasedTensorIsDeclaredOrNamed` now asserts
  the converse — 34223 declared, 38094 named as deliberately unimplemented, **0 unaccounted**, which is
  the checkpoint's full 72317. The Qwen3.8 and Gemma 4 checks always had that assertion; this one did
  not, which is exactly where the gap opened.
  The quantization the release is stored in is decoded, and this part is measured.
  `NFKMLXDeepSeekQuantization` dequantizes both formats — fp8 `e4m3` with 128×128 block scales for
  attention and the shared experts, and `e2m1` 4-bit packed two to a byte with 32-value block scales
  along the last axis for a routed expert — and `NFKMLXDeepSeek.dequantized(_:shapes:)` turns a shard's
  arrays into the float parameters a module holds. The scales are `e8m0`, an exponent with no sign and
  no mantissa, so a scale is exactly a power of two. Both decodes are **exact** against a reference
  built from real checkpoint bytes fetched by HTTP range request (`run_reference.py deepseek_quant`):
  torch 2.13 is the first here with `float8_e4m3fn` and `float8_e8m0fnu` on the CPU, and since it has
  no CPU kernel for `float4_e2m1fn_x2` at all, the 4-bit side decodes through `ml_dtypes`, the same
  format from a different vendor. So the checkpoint's storage is measured even though its arithmetic
  cannot be.
  Two details are load-bearing and only one of them is measurable. The 4-bit blocks run along the
  last axis, which the checkpoint's own values corroborate: the reference quantizer clamps a block to
  ±6 and rounds its scale to the power of two that puts the block's largest magnitude in `(3, 6]`, so
  under the right grouping every block lands in that range and under a wrong one about 1% do not.
  The nibble order is not measurable — a byte's pair decodes to the same two values either way and
  both stay inside one block, so no statistic separates them — so it follows the format's own
  convention (low nibble first) and a test pins it against a hand-encoded byte, the same treatment the
  rotary convention gets.
  The draft stack is declared too, so `testEveryReleasedTensorIsDeclaredOrNamed` accounts for the
  stored index exactly with nothing left to name: 36599 declared, 35718 block scales each decoding a
  declared weight, **0 unaccounted**, the full 72317. Counting a scale as "unimplemented" was the
  weaker claim it used to make; it is now accounted for by the weight it decodes.
  The arithmetic measurement above post-dates the source audit below. When this port was written,
  DeepSeek's own `inference/model.py` was the only reference and it imports `sparse_attn` and the
  fp8/fp4 kernels from a GPU-only `tilelang` module — stubbing those would have made the oracle this
  port's own code, which proves nothing. The audit was therefore source-driven, applying the error
  classes the isolation harness exposed in the Qwen and Gemma decoders; the transformers oracle later
  confirmed its three findings numerically. Three were found and fixed by reading `model.py`:
  the rotary pairs adjacent channels (`view_as_complex`), where the other decoders here rotate
  halves — indistinguishable by shape, different in every value, so `NFKDeepSeekRotary` writes the
  convention out rather than selecting it with a flag; the attention output is DE-rotated on the
  way out, because the values share their latent with the keys, so the rotation has to be undone with
  the conjugate; and the learned per-head `attn_sink` was declared but never used — it is an extra
  logit that drains probability mass without contributing a value, which the fused attention call has
  nowhere to put, so the softmax is written out. Its normalization is the plain kind, which the port
  already had. Each is pinned by a test, since no measurement can catch them here. Verification enumerates the architecture
  **analytically** — 43 layers of 257 experts cannot be instantiated at float precision — and compares
  3975 parameters across the five layers whose headers were captured, with zero mismatches.
  DeepSeek V4 Pro (0813) gets the same treatment, and the enumeration generalized with no code
  change: 61 layers, hidden 7168, 384 experts, 128 heads, `q_lora_rank` 1536, `o_groups` 16 — 3540
  parameters compared across three captured layers with zero mismatches, and its 149782-tensor index
  accounted for exactly (75511 declared, 74271 block scales each decoding a declared weight, 0 named,
  0 unaccounted, the draft stack included). Pro adds a YaRN `rope_scaling`, which carries no parameters and so is
  invisible to a structural check — the reason a run of Pro without it would be silently wrong rather
  than a load failure. It is implemented now, through the shared `NFKMLXRoPEScaling`, and the config
  parser reads it. Sources:
  DeepSeek ships `inference/model.py` in the release, which is what this was written from.
  **V4.1 Flash** (`DeepseekV41ForCausalLM`, `deepseek_v41`, MIT, 763B) is the same architecture, and
  its parameters are enumerated and checked against its released headers
  (`NFKMLXDeepSeekConfiguration.v41Flash`, `IK_*_DEEPSEEK_V41`). Five differences show in the shapes.
  The compression ratios fall to 1 and 2, and only four layers own a compressor
  (`kv_source_layer_ids`) where V4 gave one to every compressed layer — the rest read that layer's
  compressed key-value, which is the point of the arrangement. A compressor at ratio 1 is a plain
  projection, so it ships no `wgate`, and the candidate source at layer 20 is exactly that layer;
  reading it the other way would declare a tensor the checkpoint does not have. The indexer derives
  its keys from the layer compressor's latent (`wk`, `k_norm`, on the four source layers) rather than
  compressing the hidden state a second time as V4's does, and it runs on eight layers rather than
  four. The learned collapse at the top is gone: there are no `hc_head_*` tensors, so the copies
  reduce by identity. And two layers carry an **n-gram memory** (`engram_layer_ids` [1, 14]) whose
  table holds 384 million fp8 rows of 256 channels each with a per-row block scale — 98 billion
  parameters a layer, which is where a quarter of the release's size lives. The hash is the same
  shape of idea as Qwen4-Exp's per-layer embedding: prime bucket counts per head, XOR-accumulated
  multiplied ids, a look-back that refuses to cross a boundary. It differs in what it hashes over —
  token ids first collapse through a NORMALIZED id space (`engram_compressed_vocab_size`, 99092),
  so " The", "the" and "THE" hash alike — and the gate is a sign-preserving square root of the
  normalized stream-against-key dot product, per hyper-connection copy.
  Measured: **48,496 declared parameters across all forty layers, 0 missing, 0 mismatched, 0
  unaccounted, 0 named as out of scope**, with 47,589 block scales decoding a declared weight. The
  two numbers sum to the 96,085 tensors the release's index holds. This is a complete capture rather
  than the shard subset V4 and V4 Pro were checked against, because `shapes.py` can now walk the
  release's 48 shards in about a minute (see `mlx-runtime-gotchas.md`). 763 billion parameters come
  to 510 GB on disk, because most of them are the four-bit-packed routed experts.
  **The oracle found a ninth difference that no structural check could.** V4 lets each
  hyper-connection collapse the copies with the read weight it predicts itself; V4.1 PIPELINES them,
  so attention reads with what the previous layer's feed-forward produced, the feed-forward reads
  with what this layer's attention produced, and the first block reads the first copy alone. The
  parameters are identical either way. Two more differ the same way: V4 normalizes each query head
  again after the up-projection and V4.1 rotates the projected heads directly, and a compressed
  layer builds its WHOLE rotary at `compress_rope_theta` with the extrapolation on — its queries,
  its window, its compressed positions and its indexer all read that one table, where an
  uncompressed layer builds one at `rope_theta` with the extrapolation off.
  **The decoder is built and measured end to end**: logit cosine **0.9999999999999821** at the
  oracle's size, against `run_reference.py deepseek_v41`. Every mechanism is measured on its own so
  that a divergence localizes: the hyper-connection coefficients (`pre`, `post` and the
  Sinkhorn-projected `comb`, each 0.999999999999997 or better), the compressor at BOTH ratios
  (0.9999999999999911 at ratio 2 and 0.9999999999999959 at ratio 1, with the layer's input matched
  first so a pooled latent that disagreed could not be confused with a block that handed it the
  wrong input), every attention layer including the four that read the shared compressed cache
  (0.99999999999996 or better), the mixture of experts (0.999999999999969), and the n-gram memory
  (1.0000000000000002). The candidate block mask and the indexer's chosen positions are compared as
  sets rather than as numbers, and both agree exactly: 0 of 256 block entries and 0 of 64 queries
  differ. V4 shares the block and measures 0.9999999999999908.
  **The residual mix summed over the wrong copy, and a nine-digit match hid it.** The release's
  `hc_post` gives copy j the sum over i of `comb[i, j]` times residual copy i. The port inserted the
  residual's new axis one place too far left, so it summed `comb[i, j]` times copy j: copy j scaled
  by `comb`'s column sum, which the Sinkhorn projection makes 1. The residual was never mixed. The
  oracle could not see it, because its copies never diverge: the stream starts as one copy
  repeated, every `post` sits near 1, and the four copies stayed within one bf16 unit of each other
  (a spread of 3e-4 at magnitude 0.18), where both sums give nearly the same number. The float32
  decoder read 0.9999999992 while every mechanism measured on its own read 0.99999999999996. That
  gap was the signal, and it went unread because 1e-9 looked like parity. bf16 exposed it: a 6e-4
  difference moves a bf16 rounding, so layers 1 to 5 disagreed on 10 to 60 of 1024 feed-forward
  inputs while every mechanism fed the reference's own input matched exactly, and feeding the
  reference's own mixing coefficients still left the same 60. The record now carries a probe
  (`probe.hc.*`) that hands the release's `hc_post` and `hc_pre` independently drawn copies (spread
  2.96), where the old sum is off by 3.0. `testTheHyperConnectionMixesDistinctCopiesAsTheReleaseDoes`
  holds both steps to it: exact in float32, and bit-identical in bf16. V4 and V4 Pro run the same
  block, and 0.3.0 and 0.3.1 shipped the defect. A seam test whose inputs cannot tell two
  orientations apart does not measure orientation. Hand it inputs whose symmetric part is not the
  whole of them.
  **The n-gram memory is the piece whose addressing no shape can check.** Every `(layer, n-gram
  size, head)` pair owns a prime-sized bucket range, drawn in order above `engram_vocab_size - 1`
  and never reused, so a layer's table is exactly as many rows as its primes sum to — which
  reproduces the released 384,006,168 and 384,016,682 exactly, and is what verifies the derivation
  without a checkpoint. The multipliers are drawn from `numpy.default_rng(10007 * layer_id)` and
  from no other stream, so `NFKDeepSeekNumPyGenerator` reproduces NumPy: `SeedSequence`'s entropy
  mixing, PCG64's seeding and XSL-RR output, and Lemire's bounded draw, which is what
  `Generator.integers` uses where the legacy `RandomState` uses a masked one and gives entirely
  different numbers. Ids collapse through a normalized space first (`engram_compressed_vocab_size`),
  so " The", "the" and "THE" hash alike; the release's own normalizer chain over its tokenizer
  gives exactly the 99,092 it states.
  **The DSpark draft stack is built and measured, loop included.** It is stored under `mtp.`: three
  stages, each a decoder layer that never compresses and routes over its own 128 experts.
  `NFKMLXDeepSeekDraftStack.propose(continuing:mainStates:through:)` proposes `dspark_block_size`
  tokens after a committed one, reading what the decoder already computed — the mean over the
  hyper-connection copies of the stream entering each `dspark_target_layer_ids` attention. Against
  `run_reference.py deepseek_v41_dspark`, reading THIS decoder's own states rather than the
  reference's recorded ones: `NFKMLXDeepSeekNet.draftStates(forTokens:)` reproduces what the
  reference hands the stack at 0.9999999999999925, and from those the draft attention measures
  0.9999999999999456 and 0.9999999999998992 at its two stages, the draft logits 0.999999999999992,
  the confidence 0.999999999999997, and the proposed block is exact token for token. The reference
  builds those states across a prefill and one decode step where a prefill-only port runs the whole
  committed sequence at once; the agreement is what says the two are the same arithmetic, every path
  into them being causal. The standalone heads are
  measured at inputs of their own as well, so a disagreement in the walk localizes to the walk:
  the main projection 0.999999999999972, the Markov embedding 0.9999999999999999 and its logit
  bias 0.9999999999999972, the confidence head 0.9999999999999908.
  Three things about the draft stack are easy to get wrong. Its expert count FALLS BACK to the
  decoder's where the release does not name its own, which is what `get_moe_config` does and what V4
  relies on; taking the absent key literally leaves V4's draft experts unaccounted. The release
  states `dspark_target_layer_ids` as the layers whose attention INPUT is read, not their output.
  And a drafted position attends to the whole drafted block INCLUDING the positions after it — the
  block is one parallel proposal, and the order among its tokens is imposed afterwards by the Markov
  head rather than by a causal mask. The reference splits the work over a prefill that seeds each
  stage's sliding-window ring and a step that drafts; the ring's contents are the most recent
  `window_size` main positions, which this port slices out of the main states instead of keeping a
  ring at all.
  **The collapsed token map is derived, and `makeNet` no longer refuses the release.**
  `NFKMLXDeepSeek.compressedTokens(fromTokenizerJSON:in:)` runs the reference's own normalizer chain
  over a release's `tokenizer.json` and reproduces its partition exactly: 129,280 ids collapse to
  99,092 buckets, with 0 ids sharing a bucket the reference keeps apart
  (`run_reference.py deepseek_v41_tokens --checkpoint <tokenizer.json>`). The size is checked against
  the `engram_compressed_vocab_size` the release states, because every hash multiplier is derived
  from that number: a collapse that drifts becomes a load-time error rather than a forward pass
  reading the wrong row of a table with 384 million of them.
  The record holds the reference's whole lookup rather than its size, and that is what made the
  derivation possible: two collapses can agree on how many buckets exist and still put the wrong ids
  together, and each of the four defects below passed a size check at some point.
  `StripAccents` drops SPACING and ENCLOSING marks as well as nonspacing ones, which is what
  collapses an Indic vowel sign onto the consonant beside it; reading it as nonspacing-only split 418
  groups. A token that is a fragment of a multi-byte character is keyed by the vocabulary's own
  SPELLING, and that spelling is meant to collide: byte `0xA1` spells `"¡"`, which the vocabulary
  also holds as a real token, so the two share a bucket and any private key for the fragment splits
  them. `String(data:encoding:.utf8)` strips a leading byte-order mark, which silently turns a token
  beginning U+FEFF into the token without it. `String.contains` matches grapheme clusters, so a
  replacement character followed by a combining mark hides the bare one the fragment branch tests
  for. And Swift compares and hashes strings under canonical equivalence, so two Arabic marks in
  either order are one key to a `[String: Int]`; the buckets are keyed by code points instead.
  **One cost is unexplained and left that way.** The derivation takes about ten seconds, and running
  it makes LATER tests in the same process slow — most of a minute for one that takes 0.054 s on its
  own. Skipping it returns them to normal, so it is the cause. Parsing the tokenizer once instead of
  three times and pooling the bridged temporaries each left it unchanged, so the mechanism is not
  simply how much it allocates. Against the full suite's 82 minutes it is under two per cent, which
  is why it is recorded rather than chased further.
  **The residual stream drifts where nothing is wrong, and the reason is worth knowing.** Every
  sublayer matches at 1e-13 and the logits at 1e-9, while the hyper-connected stream reads 1e-7 at
  the first n-gram layer and 3e-6 by the last. The engram's gate is
  `sigmoid(copysign(sqrt(clamp(|dot|, 1e-6)), dot))`, which is DISCONTINUOUS at `dot = 0`: a
  position whose dot product sits within float32 noise of zero lands on either side of the sign and
  its gate jumps by about 5e-4. The drift appears at the engram layers and nowhere else. It is a
  property of the reference's gate, not of the port.
  **The router's second bias is implemented, and a text-only parity run cannot see it.** A release
  with a vision tower carries `gate.bias_vl`, and a token inside an image span selects its experts
  with that bias instead of `gate.bias`. Every other measurement here routes through `gate.bias`, so
  a port that never built the second one matches all of them and still sends an image's tokens to
  the wrong experts. `run_reference.py deepseek_v41_vl_router` measures it on its own, at a
  configuration whose only reason for a vision tower is that the reference builds `bias_vl` nowhere
  else: the image bias reroutes 3 of 9 tokens, this port reroutes the same 3, and the experts they
  reach agree at 0.9999999999999827.
  **The fp8 block size is read, not assumed.** V4 blocks at 128 and V4.1 at 32, each stating it in
  `quantization_config.weight_block_size`. The dequantizer held 128 for every version, which decodes
  a V4.1 weight against a quarter of its scale grid silently; it now takes the release's own number,
  and a test holds that number to the scale shapes the release stores — 42 weights at 128 for V4, 25
  for V4 Pro, 355 at 32 for V4.1.
  **Customization is ruled out on the constraint, not the design.** The module exists now, but the
  release ships quantized — four-bit routed experts, fp8 attention and fp8 n-gram tables — so a
  gradient could not reach a weight without dequantizing 510 GB first, and no machine here holds
  that. An adapter trained elsewhere merges and loads through the ordinary factory.
  The storage is asserted rather than assumed, as V4's is, and V4.1 added a form that does not
  follow V4's rule: an attention weight carries one block scale per 32x32 block, while a routed
  expert and the n-gram table carry one per ROW per 32 columns. A dequantizer that took the square
  blocking for granted would read the wrong scale for every row of both. The n-gram table is the one
  place that matters at RUN time rather than at load: the reference dequantizes a row as it looks it
  up, so a port that holds the table dequantized has to fold the scale in when it loads.
  **The generation runtime is incremental, and the cache is the whole of it.** `NFKMLXDeepSeekCache`
  carries the five pieces of state a step cannot recompute: each layer's sliding window, the shared
  compressed key-value the four source layers publish, the index keys those same sources publish,
  the partial group a ratio-above-one compressor has pooled but not emitted, and the n-gram id
  history. Every one is indexed by ABSOLUTE position, which is what makes a decode step equal to the
  same position inside a longer prefill. `NFKMLXDeepSeekNet.generate(prompt:options:onToken:)` runs
  the prompt as one chunk and each token as a chunk of one; `NFKMLXDeepSeekBackend` (`@objc`) reads
  `NFKInputPrompt` / `NFKInputMessages` and honors temperature, top-p, max-tokens, seed, a JSON
  schema, prompt-cache reuse, and the release's own chat template. Three of the dense decoder's keys are deliberately
  absent, because the mechanisms they configure are ones this architecture supplies itself: a
  context window and a quantized key-value cache would be a second policy over state the model
  already bounds, and speculative verification at decode would mean rolling all five buffers back,
  which is unbuilt.
  Two measurements hold the runtime. `deepseek_v41_decode` records a prefill plus three steps with
  every buffer after each, and matches at every one (logits 0.99999999999998 a step, indexer scores within
  1e-9). Separately, generating through the cache produces the same tokens as running the whole
  growing sequence through the decoder each step, which is the property the cache exists to have.
  **Attend and carry are different things.** The cache keeps the last `slidingWindow` positions, but
  what a CHUNK may attend to is the ring plus the chunk itself: a query early in a multi-token prompt
  still needs keys the ring would have dropped. Trimming before returning removed a prompt's own
  first keys from its own first queries. The sliding rule then belongs to the mask, per query, on
  absolute positions.
  **One line of the reference is corrected, and correcting it halfway is worse than not at all.**
  `Indexer.forward` publishes `shared_attn.index_k` only inside `if self.owns_k and latent is not
  None`, while `_compress_kv` publishes its compressed key-value unconditionally. On a step where a
  ratio-2 compressor emits nothing, every ratio-2 layer therefore scores against whatever layer
  published last, at a different stride. The oracle corrects it, and the correction has to happen
  BEFORE the call: `Indexer.forward` reads `index_k` itself, so publishing on the way out repairs
  the followers and leaves the owner scoring its own step against stale keys. That half-correction
  read 3.5e-05 of score drift against a score scale of 2.5e-05 on exactly the no-emit step, and the
  kept positions came out shifted by one. Publishing first reads 5.5e-10.
  **These scores live at the noise floor**, every one of them between 1e-6 and 1e-5 at a test
  configuration, so a wrong score can still rank correctly by luck. Comparing which positions a
  layer KEEPS is therefore the weaker check; the test compares the scores.
  **A release directory loads through `NFKMLXDeepSeek.backend(directoryURL:)`** (`@objc`
  `deepSeekBackendWithDirectoryURL:error:`), held as `.automatic` plans it (the paging preset a
  residency comes to: `mlx-companion.md`, "Residency"), which reads `config.json`, `tokenizer.json`, derives
  the collapsed token map the n-gram memory addresses through, and decodes the weights a shard at a
  time. A key belongs to the decoder when `expectedParameters(for:)` declares it, which drops the
  vision tower and the aligner without a prefix list that would rot. The draft stack is the one
  exception and its prefix IS named: the enumeration covers `mtp.` because the structural check
  measures against the reference's whole module tree, while the decoder holds none of it, so the
  loader decoded a draft stack's worth of weights (about 50 GiB on V4.1) that `update(parameters:)`
  then dropped in silence. `NFKMLXNemotronH` and `NFKMLXQwen4Exp` both name the same prefix.
  The fit check
  is the architecture's own: the general one reads a directory's bytes and doubles them, which
  under-counts a block-quantized release by half, so this counts the parameters the configuration
  declares. V4.1 Flash decodes to **2.78 TiB** (2843.2 GiB) of float parameters, so it is refused on
  any machine here, and the refusal names what reaching it takes rather than implying a bigger
  machine would do. The enumeration still counts the draft stack, so the check is conservative by
  that 50 GiB; refusing a load that would have fit is the safe direction for a fit check.
  **The routed experts page.** `backend(directoryURL:paging:options:)`
  (`@objc` `deepSeekPagedBackendWithDirectoryURL:expertCacheBytes:error:`) holds each routed expert
  as the release stores it and decodes one when the router reaches it.
  `NFKMLXDeepSeekExpertStore` holds the bytes, and a paged `NFKDeepSeekMoE` holds no expert as a
  parameter, which is what makes the saving real instead of a second copy. The mixture groups a
  chunk's tokens by the expert they route to, so an expert decodes once for the chunk rather than
  once per token that reaches it, then applies it ONE TOKEN AT A TIME. The second half is
  deliberate: batching an expert's rows into one matrix multiply would be faster and would change
  the reduction that multiply performs, and keeping the resident path's arithmetic is what lets the
  test assert IDENTICAL logits rather than a cosine. What it costs is the contributions held until
  the accumulation reads them, `tokens x activatedExpertCount x hiddenSize` floats for the layer in
  hand. A bounded cache of decoded experts sits in front of the decode; its size is a policy choice
  and the hit rate it buys is UNMEASURED, because no machine here holds the release. At the oracle
  size the stored form is under a seventh of the decoded one, 156,672 bytes against 1,179,648.
  **Paging the experts is necessary and not sufficient, which is how the tables were found.**
  Holding the routed experts as the release stores them takes the decoder from 2843.2 GiB to
  **1087.1 GiB**, and a 512 GB machine is still short of that by more than a factor of two. What
  remained was not experts: the two n-gram tables are 384 million rows of 256 channels each, 732.4
  GiB of the 1087.1 GiB a load with only the experts paged still holds. The refusal names the
  largest parameter still held as floats for exactly this reason — the shortfall alone would have
  left a reader to work out which part is big.
  **The n-gram tables page by the row, which is what their scales are for.** Every other weight in
  this release carries one scale per SQUARE block; a table carries one per row per 32 channels, and
  that difference exists so a row can be decoded on its own. `NFKDeepSeekStoredTable` gathers the
  rows a lookup names out of the stored bytes and decodes only those, so the table costs a byte a
  channel instead of four and the decode is proportional to what is read rather than to what is
  held. A paged engram builds no float embedding at all; `NFKDeepSeekEngram.table` is absent and the
  stored table stands in its place. Nothing else here is paged: the attention weights and the shared
  expert are read by every token, so holding them stored would decode them as often as a resident
  load reads them.
  **The four figures, measured, and what they say about the machine.** V4.1 Flash declares 2843.2
  GiB of float parameters. Paging the routed experts alone gives 1087.1 GiB; paging the n-gram
  tables alone gives 2299.6 GiB; paging both gives **543.5 GiB**. A 512 GB Apple machine has 512
  GiB, because unified memory is counted in binary units, so the release does not fit fully paged
  either — it is over by 31.5 GiB before any activation, and `NFKMLXGPU.recommendedWorkingSetSize`
  is a fraction of physical memory rather than all of it. The enumeration also counts the draft
  stack, which the decoder never builds, so the figure a load would actually allocate is lower by
  that much; the fit check keeps the conservative number, because refusing a load that would have
  fit is the safe direction. Closing the remaining gap needs a third group held stored, and the
  candidates left are read by every token.
  **Mapping takes a held group to nothing held at all.** `NFKMLXDeepSeekPaging.mapsNgramTables`
  and `.mapsRoutedExperts` leave a group in the release and copy out the bytes a step reads, so the
  resident cost becomes the operating system's page cache. The measured progression on V4.1 Flash,
  as what the decoder allocates: 2843.2 GiB resident, 543.5 with both groups held stored (490.5
  once the draft stack it never builds is taken off), 301.7 with the tables mapped, and **32.7 GiB
  with every group mapped**. That last figure is the whole decoder minus its experts and tables,
  which is what a machine has to find room for once nothing else is held.
  **The mapping never becomes an `MLXArray`, and that is the point.** `MLXArray(rawPointer:…)`
  exists and would wrap the mapping, but a gather run as an MLX operation takes the whole tensor as
  its source and a source that large would be made resident to run it. The rows are copied out with
  `memcpy` into a few kilobytes and MLX only ever sees those, which is also why a mapped decode is
  BIT-IDENTICAL to a held one: the same bytes reach the same dequantizer.
  **The two groups map differently because their shards differ.** A mapped table means never
  reading its shard — a released table is 98 GB and `loadCheckpoint` cannot leave one tensor behind
  — so the loader refuses a shard that mixes a table with other declared parameters, which no real
  release produces because a tensor that size cannot share one. A mapped EXPERT still reads its
  shard, because the attention weights beside it are what the decoder is built from; expert shards
  are capped so a loader can stream them, so the peak is one shard and what changes is what is
  KEPT. A caller that maps the experts should RAISE `expertCacheBytes`: the cache now stands in
  front of a read rather than a decode.
  **Speculative decoding ships, and the cache is why it was hard.**
  `generate(prompt:draft:options:report:onToken:)` has the release's own draft stack propose
  `dsparkBlockSize` tokens, scores the block in one pass, and keeps the leading proposals that match
  this decoder's own argmax; the output is the same sequence plain decoding produces, token for
  token. Rejecting means putting the cache back, and this cache cannot be TRIMMED: the sliding
  window is a ring, so appending a block evicted the oldest positions and dropping the tail does not
  bring them back. `NFKMLXDeepSeekCache.Snapshot` captures all five buffers plus a sixth the draft
  stack needs — the target layers' states at every committed position, which a cached run has to
  accumulate because a chunk sees only its own. A round that rejects costs one extra forward over
  the accepted prefix, still fewer passes than stepping through it whenever two or more proposals
  are kept.
  **One buffer had to be copied, and finding out why took the direct test.** Every buffer a step
  carries is REPLACED on an append except the compressor's parked group, which is written a slot at
  a time straight into the array: `MLXArray` is a class whose subscript setter writes through. A
  snapshot of that reference was a view of the thing it was meant to preserve. The speculative test
  PASSED while this was broken — random draft weights accept nothing, so every round restored and
  committed a single token, and a tiny configuration's argmax survived the corruption. Only
  comparing a restored cache against one that never saw the rejected block caught it. The copy is
  evaluated inside the snapshot, because a lazy one would read that same buffer later and find it
  already overwritten.
  **The release's own activation rounding is an opt-in mode, default off.**
  `NFKMLXDeepSeekConfiguration.quantizesActivations` (Swift factory `quantizesActivations:`, `@objc`
  `NFKMLXDeepSeekLoadOptions.quantizesActivations` through `deepSeekBackendWithDirectoryURL:options:error:`)
  rounds where the release's `inference/model.py` rounds, in place so everything downstream reads
  the rounded value: the sliding-window key-value to fp8; the compressed latent to fp4 in groups of
  16 with an E4M3 scale; the indexer's keys and queries to fp4 in groups of 32; the draft stack's
  main-state and block key-values to fp8; the n-gram rows to bf16; and the input of every GEMM
  whose weight the release stores narrow, to fp8 in groups of 32. Every fp8 and indexer scale
  is the next power of two of the block maximum TIMES the reciprocal of the format's range; the
  compressed latent's alone DIVIDES by 6 and rounds the quotient to e4m3, so its values divide by a
  scale that is not a power of two. Off, the port is the unquantized model the default oracle holds
  it to; on, it is held to a second record, `deepseek_v41_quantized` and
  `deepseek_v41_dspark_quantized`, taken from the same code with the kernel shim's quantizers made
  real. In bf16, the default, it is bit-identical to that code (below); with `computesInFloat32` it
  is not.
  **The release rounds every narrow GEMM's input.** Its `linear` rounds the input of every fp8 or
  fp4 weight to fp8 in blocks of `fp8_block_size` before the GEMM: every `Linear` the release
  builds without an explicit dtype (fp8), and the routed experts (fp4). `wo_a` is applied through an
  einsum on its dequantized weight, so its input is not rounded. The oracle's
  `_deepseek_v41_serve_gemms` decides which weights are narrow from a probe model built with fp8 and
  fp4, rounds those weights, and wraps `reference.linear`; the port's `served` rounds the same
  inputs. A routed expert applies its routing weight BEFORE `w2`, as the reference does, because
  `w2`'s input is what is rounded, and scaling after the rounding is a different number.
  **A tie is the only disagreement, and the test tells it apart from a defect.** Measured, the
  decoder's logits agree at **0.9999945936** with the round trips and **0.99994450** for the same
  weights without them. Fed the reference's own input, every block agrees at 0.999999999999994 or
  better except layer 3, whose attention reads 0.9958: one query of 16 keeps a different compressed
  position, and the reference's own scores at that query's top-k boundary are EXACTLY equal (both
  0.0, from the relu), so the two top-k implementations break a genuine tie differently. The test re-derives
  every differing selection from the recorded scores (`seam.score.L`) and fails on any difference
  that is not an exact tie at the boundary. The draft stack's attention agrees at 1.0 against
  0.9991 and 0.9979 without the round trips, and its logits at 0.9999999999999946 against
  0.99999535, with the drafted block identical. The comparison WITHOUT the flag is what shows the
  mode is doing the work rather than both matching by accident.
  **MLX has no fp8 or fp4 type, so the rounding is spacing arithmetic.** The binade comes from the
  exponent bits through `view(dtype: .int32)`, never from `log2`, and MLX's `round` is
  `metal::rint`, which is ties-to-even. An e4m3 normal is (8+m)·2^(e−3) and an e2m1 normal
  (2+m)·2^(e−1), so an integer multiple of the spacing has the parity of its mantissa and
  ties-to-even on the integer IS ties-to-even on the format. `testTheGridRoundingIsTheFormatsOwn`
  pins it against torch's float8 and ml_dtypes' float4 on the ties that decide the mode.
  **V4.1's `fp8_block_size = 32` is one global for weight blocks AND activation blocks.** A test
  geometry that kept V4's 128 against 32-wide heads trapped on the first round trip: its weights
  were floats, so the block had never mattered until the activations were rounded by it. A
  quantizing configuration whose widths do not divide into blocks is refused at `makeNet`
  (`unroundableWidth(in:)`); the trap was a test building the decoder directly, past that check,
  and it took every other test's result with it.
  **Verification is greedy and says so.** Above temperature zero the run falls back to plain
  decoding: the rejection scheme that keeps a sampled run distributed as the target alone would
  needs the draft's own probability at each proposed token, and the Markov walk biases every
  position by the token chosen before it, so that probability is not the one the returned logits
  carry.
  **A V4.1 load computes in bf16 by default, and matches the release's own code bit for bit.**
  The release declares `"dtype": "bfloat16"` and its `model.py` sets `torch.set_default_dtype(
  torch.bfloat16)` unconditionally, so `configuration(fromHuggingFace:)` reads the declared dtype
  into `NFKMLXDeepSeekConfiguration.computesInBFloat16` and the `v41Flash` preset carries it too.
  Float32 is the opt-out (Swift factory `computesInFloat32:`, `@objc`
  `NFKMLXDeepSeekLoadOptions.computesInFloat32`). A V4 release declares bf16 as well and, measured
  against its own code, computes in it too (below). A bf16 V4.1 decoder holds parameters bf16 except the 51
  that the reference's constructor makes float32 under `set_dtype(bfloat16)`: the hyper-connection
  coefficients, the attention sink, both router biases, the head, and a pooling compressor's `wkv`
  and `wgate` (not its norm); the draft stack adds its confidence projection and its Markov head
  (18 in all), and the image tower its norms (7). `heldInFloat32` is the rule, and three tests
  compare it with the `dtype::` entries each bf16 record writes from the reference's own
  `state_dict`: 0 disagree. The Markov head was the one the rule missed: the release builds it as a
  `ParallelHead`, whose weight is float32 and whose input is widened, so its bias is float32 too. Activations
  are bf16 between the places the reference computes in float32: the norms, the rotary, the
  attention's scores and softmax, the hyper-connection mixing, a pooling compressor, the router, the
  experts' activation and the mixture's sum, the n-gram gate, and the head. Each upcasts, computes,
  and casts back to the dtype it was handed, so every added cast is an identity in float32 and the
  float32 decoder is unchanged. What the V4.1 Flash decoder holds goes 1396.4 GiB resident, 475.5
  held stored, and 17.7 GiB fully mapped, against 32.7 in float32. The fit figures and the draft
  stack's share are costed by one rule (`loadedBytes`), which a bf16 fully mapped decoder first
  measured at -8.8 GiB when the draft stack alone still counted four bytes a parameter. Against `deepseek_v41_bf16_plain` (the release's code built under
  `set_dtype(bfloat16)`) every layer's stream is identical, 0 elements differing at all 7, and the
  logits read 0.9999999999999998, where the float32 port reads 0.99998715 against the same record.
  With `quantizesActivations` as well, against `deepseek_v41_bf16`: 0 differing and logits 1.0,
  where the float32 port reads 0.99995566 and picks a different token at 1 of 16 positions.
  **Every other path the default reaches is held the same way.** Each float32 oracle mode gained a
  bf16 twin built through one helper (`_deepseek_v41_bf16`), whose float32 record reproduces byte
  for byte after the switch: `deepseek_v41_decode_bf16`, `deepseek_v41_dspark_bf16`,
  `deepseek_v41_vision_bf16` and `deepseek_v41_vl_router_bf16`. Decode: every bf16 buffer (window,
  compressed cache, index keys) is identical at prefill and at each of three steps, and every token
  is the reference's. A pooling compressor's parked group is float32 in the release, so it is held
  to a relative gap (1.9e-7), and only its written slots are compared: at prefill an odd prompt
  leaves one slot unwritten, with a score of negative infinity and contents that never reach the
  pool. Draft stack: the main states, both stages' attention and the proposed block are identical
  once the copy average sums in float32 and rounds once, which is what torch's `mean` over a bf16
  tensor does (694 of 2112 differed before). Image router: the choices and the mixture identical.
  **The image tower's attention belongs to the backend, so the record pins the backend.**
  `vision.py` calls `F.scaled_dot_product_attention`. In bf16 on this machine's CPU, torch runs its
  flash kernel, which exponentiates through `fexp_u20` (a cubic polynomial on NEON, lanes of 8, a
  scalar `exp` for the last `N mod 4`) and rounds the softmax numerators to bf16 before the value
  product; a CUDA kernel differs again. Emulating that kernel exactly reproduced torch to 0 of 8960
  elements, which confirmed the difference is the backend's arithmetic and not the model's. The bf16
  record is therefore taken under `sdpa_kernel(SDPBackend.MATH)`, torch's own definition: widened
  to float32, the scale split as its square root on queries and keys, one rounding. The port's bf16
  attention does exactly that and still runs MLX's fused kernel, in float32. The record keeps the
  default backend's result beside it: the two torch backends differ in 11 of 384 aligned elements.
  The rest of the tower needed three rounding points: its norms (float32 weights, one rounding),
  its rotary (float32 tables, one rounding, where the port had cast the tables to bf16), and `silu` /
  `gelu`, which MLX composes from narrow operations that each round where torch rounds once. With
  those, features and aligned tokens are identical. The tower computes in the dtype its parameters
  hold, and `loadImageStack` sets that dtype from the decoder's configuration.
  **MLX's fused RMSNorm rounds twice in bf16.** Its kernel computes `w[i] * T(x * inv)`: it
  normalizes in float32, rounds to the input's dtype, then multiplies by the weight in that dtype
  and rounds again. The reference promotes the weight and rounds once,
  `(weight * x.float()).to(dtype)`. In float32 the two are the same arithmetic, so no float32
  measurement could see it; in bf16 they disagree on most elements by one step.
  `NFKDeepSeekRMSNorm` runs the fused kernel on float32 operands and casts back, which is the
  reference's single rounding. The signature that found it: the bf16 port sat FARTHER from the bf16
  reference than the float32 port did, by about √2 in 1 − cosine. Two independent roundings of equal
  size where the reference has one gives √2. torch's CPU bf16 GEMM was cleared first: it accumulates
  in float32 and rounds once, bit-identical to a float32 GEMM rounded afterwards.
  **A prompt prefills in chunks.** `prefill(_:embeddings:images:cache:chunkSize:)` feeds the prompt
  in slices through the same cache, which bounds the peak by the chunk rather than by the prompt;
  `NFKMLXGenerationParameterKey.prefillChunkSize` reaches it from a request. It was scoped as
  unbuildable because the reference has no multi-token-step form to measure it against, and it is
  measured against this port's own single pass instead, which is what the cached-generation check
  already does. Exact describes the mathematics and not the last bit: a chunk of five queries and
  one of thirteen reach the same answer through differently shaped matrix multiplies, and the
  engram's gate is discontinuous at a zero dot product, so agreement is held to 2e-3 with the chosen
  token held exactly. The state a boundary could lose is a ratio-2 compressor's parked group, which
  is why the test runs chunk sizes that divide neither the prompt nor the ratio.
  **A chunk below the compression ratio is a different computation, not a smaller one.** A chunk
  that finishes no compressor group emits no compressed position at all, and its queries then attend
  over a compressed cache that a single pass would already have filled. Measured on the oracle
  configuration, whose largest ratio is 2: chunk sizes 2 through 13 agree with a single pass to
  1e-6, and a chunk of ONE reads 0.31, diverging at the stream entering layer 3 — the first layer
  that owns a compressor is layer 2. Splitting a group across a boundary is fine, which is why chunk
  sizes 3, 5 and 12 all pass while ending in a one-token chunk; what fails is a FIRST chunk too
  short to fill a group. `prefill` therefore raises the chunk size to
  `minimumPrefillChunk`, the largest ratio among the layers that own a compressor, because a chunk
  size is a bound on memory and raising it is the reading that keeps the answer.
  **A picture reaches the decoder as embeddings plus a mask, and both are needed.**
  `hiddenStates` takes `embeddings:` in place of what `embed` would look up, and the token ids stay
  the release's image placeholder at those positions: the n-gram memory hashes over IDS and the
  router selects an image token's experts with `gate.bias_vl` from the MASK, neither of which an
  embedding carries. `NFKMLXDeepSeekImageStack` holds the tower, the aligner, the span's learned
  delimiters and the preprocessor, and `NFKMLXDeepSeekBackend` reads `NFKInputImage` where the
  release carries a tower. Only the prompt carries pictures, because every produced token embeds its
  own id and marks nothing; the reference requires a picture to lie in the first chunk because that
  is where it runs its tower, while this splices the spans into the whole prompt first and a chunk
  takes its slice, so the restriction does not arise and the equality held is against this port's
  own single pass.
  **The preprocessor was the unmeasured half of the image path.** `deepseek_v41_vision` starts from
  PATCHES, so the step that produces them — the step that decides the grid every later shape follows
  from — had nothing holding it. `deepseek_v41_image` measures it, and two details decide whether it
  agrees. PIL resamples an 8-bit picture in TWO passes and rounds to 8 bits BETWEEN them, in fixed
  point at 22 fractional bits; a float resample of the same coefficients, including the one
  `NFKMLXRFDetr` already carries, is a different picture by about one part in 255. And
  `ImageOps.contain` rounds with Python's `round`, which is round-half-to-even, where Swift's
  `rounded()` is half-away-from-zero: over a sweep of sizes at the release's own settings, 1,958
  land exactly on a half. Both were found by running the port's arithmetic in Python against the
  reference's before any of it was written in Swift — 208,208 sizes agree on the grid and the
  resample is byte-exact — and the resample runs on the CPU in integers, which is exact and avoids
  float64 on the GPU.
  **Two defects the loader found, both wrong only in the forward pass.** A companion scale is named
  for the weight it decodes, and `dequantized(_:shapes:)` derived that name by replacing `.weight`
  with `.scale`. For any parameter whose key contains no `.weight` — `hc_attn_fn`, the engram's
  `q_weight`, a router `bias` — the replacement changed nothing, the tensor found ITSELF as its
  scale, and it was decoded through the fp8 table against its own bytes. A load covering every
  parameter reported nothing. Separately, a hyper-connection's own `scale` is a parameter whose name
  ends the way a block scale's does; a release spells it `hc_attn_scale` and never collides, but a
  checkpoint written in the module's own layout spells it `hc_attn.scale`, and the decode skips
  every `.scale` as a companion. Both are told apart by what the module DECLARES, not by the suffix.
  **Three V4.1 Flash snapshots ship, and they share every file but the weights and the template.**
  `deepseek-v4.1-flash` (`314113f8`), `deepseek-v4.1-flash-1017` (`08c8657f`) and
  `deepseek-v4.1-flash-1214` (`1589ebaa`) each store 96,085 tensors in 48 shards and 510,286,023,000
  bytes, with the same `config.json`, `model.py`, `kernel.py`, `vision.py`, `engram.py` and tokenizer.
  Every shard's bytes differ, so a measurement taken on one snapshot's weights holds the code for all
  three and the weights for that one alone. The shard headers agree byte for byte: every tensor's name,
  shape and dtype is the same in all three, and only the index places 256 vision tensors in other shards.
  `NFKMLXDeepSeekTests` holds each snapshot to its own headers and index (`IK_SHAPES_`, `IK_INDEX_` and
  `IK_CONFIG_DEEPSEEK_V41_1017` / `_1214`). The chat templates differ: 1017 raises the `medium` effort
  from 62 to 75, and 1214 rewrites the encoder. 1214's `generate.py` also appends the end-of-sentence
  token to a completion before parsing it, which changes nothing here because the reader stops there.
  **The template reads the reasoning effort, so the backend binds it.** `thinking` /
  `enable_thinking` switch reasoning on, and `reasoning_effort` takes `low`, `medium`, `high`, `max`
  or an integer from 1 to 100. `NFKParameterReasoningEffort` reaches both through
  `NFKMLXLanguageBackend.templateVariables(for:template:)`, the path the dense decoders take. A
  reasoning prompt ends with `<think>`, so the reply splits into `NFKOutputReasoning` and the answer
  as `thinkTags` splits any other release's.
  **Tool calls are DSML.** A call block is `<｜DSML｜ calls>` around one `<｜DSML｜ invoke name="…">`
  per call, and each argument is a `<｜DSML｜ parameter name="…" string="true|false">` whose value is
  the text as written where `string` is true and JSON where it is false. Several invocations in one
  block are parallel calls. V4 spells the same grammar with no space before the tag name
  (`<｜DSML｜tool_calls>`), and `NFKMLXToolCallFormat.dsml` reads both. A template is detected as DSML
  by its `｜DSML｜` literal.
  **A control token is one only where the template writes it.** 1214's `tokenize_prompt` maps the
  template's own markers to their added-token ids and encodes every other span with no added tokens,
  so a user who types `<｜User｜>` sends ordinary text and opens no turn. An assistant turn keeps
  the eight grounding markers (`<｜box｜>`, `<｜/box｜>`, `<｜ref｜>`, `<｜/ref｜>`, `<｜point｜>`,
  `<｜/point｜>`, `<｜polygon｜>`, `<｜/polygon｜>`) in its content, reasoning and arguments, because the
  model wrote them. `NFKMLXDeepSeekControlText` does the same without a second template pass: before
  rendering it interleaves U+FDD0, a noncharacter, through every control spelling the request's own
  text holds and doubles any U+FDD0 already there; after rendering it splits the prompt at the
  spellings that still match, which are the template's, and decodes each gap back to its text before
  encoding it plainly. Matching is leftmost-longest through the same length-sorted alternation the
  core tokenizer segments with, so a prompt whose text holds no control spelling tokenizes exactly
  as the whole string does. The image placeholder `<｜deepseek_image｜>` is never masked: the release
  template refuses it in message text, and a raw prompt places a picture with it. The masking runs
  for every V4.1 snapshot because it changes no ordinary prompt and closes the same injection in the
  earlier two. A raw `NFKInputPrompt` is encoded as given, as the release's `encode` does.
  The tokenizer splits text by the `pre_tokenizer` its `tokenizer.json` states, read through the shared
  scheme reader: DeepSeek's three `Split`s (digit runs of up to three, kana and CJK ideograph runs, then
  a pattern that keeps a punctuation run with the newlines after it and spaces with the newline they
  precede) are the core's `hunyuan` pre-tokenization byte for byte. GPT-2's split, which the tokenizer
  used before, cut `.\n\n` into `.` and `\n\n` and so wrote longer prompts than the release on every
  turn boundary (the plainest case came to 42 ids where the release writes 40).
  `NFKMLXDeepSeekEncodingTests` holds all three snapshots to their own `encoding.py`
  (`Tools/reference-parity/generate_deepseek_v41_encoding.py`, record `IK_ENCODING_DEEPSEEK_V41_REF`,
  tokenizer from `IK_ENCODING_DEEPSEEK_V41_1214`): the prompt `encode_messages` writes for six
  conversations at four efforts, 1214's `tokenize_prompt` ids for the same prompts, and the reasoning,
  answer and calls `parse_message_from_completion_text` reads from four completions. The record keeps
  the jinja2 rendering of each release's template where it differs from the encoder's prompt.
  **The templates' other constructs are held by a second record** (`--constructs`, record
  `IK_ENCODING_DEEPSEEK_V41_CONSTRUCTS_REF`), eight cases per snapshot. All three templates share them:
  - A tool's `namespace` (a name, or an object whose `description` is prefixed to the tool's) and an
    `ns::name` qualified name. A declaration in `NFKParameterTools` carries `namespace` as written, and
    a call names its tool by the qualified name. The release's parser splits `ns::name` into a name and
    a namespace; the DSML reader returns the qualified name, which is the name the tool was declared by.
  - A user turn's `task` (`query`, `read_url`, `action`, and the three the template also names) writes
    its task token where the assistant turn would open, and `action` opens the turn first. A message's
    `task` key reaches the template as written.
  - A tool result whose content is a list of text parts. The template joins the parts with a blank
    line, so the DSML format passes the parts as a block list where every other format flattens them
    to one string with single newlines. The 1017 and 1214 templates also read a tool message's
    `content_blocks` key; the test renders that branch directly and holds it to the same prompt.
  - An integer effort (1 to 100) and the `thinking` alias, which no request binds; the test states them
    as template variables. The base template ignores `thinking`.
  - The effort `none`. The 1017 and 1214 templates take it as chat, and `templateVariables` binds
    `enable_thinking` false for it as for light. Every snapshot's encoder refuses `none`, and the base
    template refuses it too, so that case holds each template's own rendering or refusal.
- `NFKMLXMamba` / `NFKMLXMamba2Net` / `NFKMLXMambaBackend` (`@objc`) — the Mamba-2 decoder
  (`Mamba2ForCausalLM`, Mistral's Codestral-Mamba), the toolkit's first state-space model. It is not
  the dense stack `NFKMLXLanguageNet` runs and not the gated delta-rule recurrence
  `NFKMLXHybridLanguage` runs: every layer replaces attention with a **selective state-space scan**
  (SSD), linear in sequence length, carrying a fixed-size `[heads, head_dim, state]` state rather than
  a growing key-value cache. The mixer is a fused input projection, a depthwise causal convolution over
  the concatenated `x`/`B`/`C`, the scan, a gated RMS normalization, and an output projection; `B` and
  `C` are per-group and broadcast to the heads. One selective-scan serves the whole SSM class, so
  Granite 4.0-H and Nemotron Nano 2 build their hybrid Mamba-attention layers on this mixer. Cached
  decode and conversations: see "Mamba-2 and Nemotron-H conversations" under Nemotron-H. **Reference parity** against transformers' own
  `Mamba2ForCausalLM` at a tiny random configuration (`run_reference.py mamba2`): logit cosine
  0.999999999999995, the block outputs 0.999999999999999, 1.0 and 1.0, and the final-normed state
  0.999999999999997. The record's `hidden.i` is block i's output (below), so the test reads
  `blockStates` at `i + 1`; read at `i`, each seam compared neighboring states and showed their own
  distance, 0.9999965 at the worst. **Released Codestral-Mamba-7B**: the checkpoint's 579 tensors all match by name and
  shape (`testEveryParameterMatchesTheReleasedCheckpoint`, 0 missing, 0 mismatched, 0 unaccounted), and
  at bfloat16 (7B does not fit float32 on a 32 GB machine, so both sides run bf16 as the Gemma E4B
  parity does, `run_reference.py mamba2_real`) the prompt logits cosine 0.9999146 with the greedy
  continuation matching 12/12 tokens. Four facts are load-bearing. **The module tree mirrors the
  checkpoint's nesting with REAL submodules** (`backbone.embeddings`, `backbone.layers.N`,
  `backbone.norm_f`); a dotted `@ModuleInfo` key such as `"backbone.embeddings"` flattens to the right
  NAME so a coverage check passes, yet MLX splits a parameter key on `.`, so `NFKMLXWeights.apply`'s
  unflattened update cannot route the weight into it and the net runs on random values (the embedding
  seam localizes it at once). The **gated normalization applies the gate before the norm**
  (`rmsnorm(y · silu(gate))`), matching HF's `MambaRMSNormGated` whatever `norm_before_gate` says.
  transformers' `output_hidden_states` **applies `norm_f` to its LAST entry** (the opposite of the
  ModernBERT convention), so the final recorded seam is post-norm. The released `config.json` writes
  `time_step_limit` as `[0.0, Infinity]`, and Foundation's `JSONSerialization` rejects the bare
  `Infinity` Python's `json` accepts, so `configuration(fromDirectory:)` replaces the non-finite
  literals with large finite values before parsing (the upper step limit never binds a softplus
  output). The tokenizer is `NFKMLXMistralTokenizer`, a metaspace byte-fallback BPE read from the
  release's `tokenizer.json`, token-exact against the `tokenizers` fast library; it differs from the
  Gemma reader in the leading-`▁` prepend on encode (`prepend_scheme: "first"`) and the leading-space
  strip on decode. `NFKMLXMamba.backend(directoryURL:)` (`@objc mambaBackendWithDirectoryURL:error:`)
  builds a text-generation backend that prepends `<s>` and stops at `</s>`. **Customization
  is ruled out**, on the constraint the dense and hybrid decoders name: the smallest release of this
  architecture is 7B, which leaves no room on a consumer machine to fine-tune, so there is nothing here
  to train. An adapter trained elsewhere merges through `NFKMLXLoRA` onto the `in_proj`/`out_proj`
  Linear layers.
  The release sets `residual_in_fp32`, so transformers keeps the residual stream float32 between
  blocks at bf16 and rounds each block's norm input to bf16; `NFKMLXMamba2Configuration.residualInFloat32`
  models it, and the head rounds the float32 stream to its own type. The mixer, shared with Granite
  and Nemotron-H, sums its convolution in float32 and rounds once, forms `softplus(dt + dt_bias)` in
  the weights' type, and hands the float32 scan output to the gated norm, which multiplies by its
  weight in float32 and rounds once at `out_proj`, as the reference does. The first four blocks of the
  release, cut by `Tools/validation-assets/truncate.py` (1.4 GB), match transformers at float32 in every
  state, the worst at 0.9999999999993662 and the logits at 0.9999999999989209. The 7B at float32 (29 GB)
  streams the blocks past the working set (`backend(directoryURL:precision:residency:)`), against
  `run_reference.py mamba2_layerwise`, whose block-by-block run equals a whole load bit for bit: 27 of 64
  blocks streamed, 5.92 GB a pass, 83.1 GB read in 50 s; worst block state 0.99999999999708 (after block
  32), logits 0.99999999999894, greedy 12/12. transformers 4.57's `Mamba2Model` records each state after
  its block, so `hidden.i` is block i's output and the last entry follows `norm_f`. At bf16 each block on the reference's own input reads at most 0.0010 of the
  reference's bf16-versus-float32 distance. In the reference arithmetic the mixer runs transformers'
  chunked scan itself (`NFKReferenceRounding.torchMamba2ChunkScan`), equal to torch's bit for bit.
  The sequential scan forms each position's written input at its step, and every 64 steps its state waits on the
  window's outputs; a cached call keeps an exact copy of its convolution's last inputs, which the layer's output
  waits on. A 4096-token prefill therefore holds one window of states and no layer's whole input projection
  (`testALongScanHoldsOneWindowOfStatesAtATime`; `mlx-runtime-gotchas.md`).
- `NFKMLXGraniteHybrid` / `NFKMLXGraniteHybridNet` / `NFKMLXGraniteBackend` (`@objc`) — the Granite 4.0-H
  decoder (`GraniteMoeHybridForCausalLM`, IBM, Apache-2.0), the first hybrid Mamba-attention decoder. Most
  layers are the Mamba-2 **selective-scan mixer reused verbatim** from `NFKMLXMamba2Mixer`, and every
  sixth is grouped-query attention with **no positional embedding** (NoPE) whose scale is Granite's
  `attention_multiplier` (1/128) rather than `1/√d`. The feed-forward is a gated-linear shared MLP
  (`input_linear` → chunk into gate and lift → `silu(gate) · lift` → `output_linear`); the MoE sizes
  (h-tiny, h-small) add a routed mixture of experts beside it, whose summed output forms the
  feed-forward. Four **scalar multipliers** scale the embedding (×12), each of the two residual adds
  (×0.22), the attention logits, and the output logits (÷6). The routed experts store their weights as
  the released `[experts, out, in]` stacks (`block_sparse_moe.input_linear` the fused gate+lift,
  `output_linear` the down projection, `router.layer` the scorer) and run through one gathered matrix
  multiplication over the chosen experts (`NFKLMSwitchLinear`, shared with the language-model MoE); the
  router's softmax is taken over the top-`k` raw logits. Generation runs through the cache below.
  **Reference parity** against transformers' own `GraniteMoeHybridForCausalLM`. Tiny dense
  config (`run_reference.py granite_hybrid`, the four multipliers set to non-default values so a port that
  hard-codes them diverges): logit cosine 0.999999999999997, every hidden state ≥ 0.999999999999999
  (the final-normed state 0.999999999999999). Tiny MoE config (`run_reference.py granite_hybrid_moe`,
  8 experts routed 2 at a time): logit cosine 0.999999999999993, every hidden state ≥ 0.999999999999999,
  the final-normed state 0.999999999999997. Both tiny configs take transformers' `rms_norm_eps` of 1e-6.
  Built at 1e-5 instead, the port fell from 0.9999987 after the first Mamba layer to 0.9999955: at the oracle's 0.05
  weight scale the mean square entering a norm is near 0.01, so a 9e-6 change in epsilon shows, while on
  released weights it vanishes. **Released
  granite-4.0-h-1b** (the dense hybrid, a single `model.safetensors`, tied word embeddings so no
  `lm_head`): the checkpoint's 466 tensors all match by name and shape (0 missing, 0 mismatched, 0
  unaccounted), and at float32 (1B fits) the worst block seam is 0.99999964, the final-normed state 1.0,
  the logit cosine 1.0, and the greedy continuation 12/12 tokens. Two facts are load-bearing. **The
  module tree mirrors the checkpoint with a real `model` submodule** (`NFKMLXGraniteModel` holding
  `embed_tokens`, `layers`, `norm`); a dotted `@ModuleInfo(key: "model.embed_tokens")` flattens to the
  right name yet MLX splits the key on `.`, so the weight never routes and the net runs on random values
  (the embedding seam localizes it, the same lesson as the Mamba and SigLIP2 ports). The released
  `config.json` writes `time_step_limit` with a bare `Infinity`, which `configuration(fromDirectory:)`
  sanitizes to a finite value before `JSONSerialization` parses it, as the Mamba loader does. The
  tokenizer is Granite's byte-level BPE under Llama 3's pre-tokenization, read from the release's `tokenizer.json`
  through the shared release-tokenizer reader (`NFKMLXLanguage.releaseTokenizer`), token-exact against the
  `tokenizers` fast library; the release ships no `bos_token`, so the backend prepends none, matching the
  reference's raw-id generation. `NFKMLXGraniteHybrid.backend(directoryURL:)` (`@objc
  graniteBackendWithDirectoryURL:error:`) builds a text-generation backend that stops at the
  end-of-sequence marker. It generates against per-layer caches (`NFKMLXGraniteCache`): a Mamba layer
  carries its convolution's last `kernel - 1` inputs and its scan's float32 state
  (`NFKMLXMamba2Cache`), and an attention layer its keys and values, under a causal mask offset by the
  positions cached (NoPE, so nothing else moves). The prompt runs once and each new token alone, and the head
  reads the last position alone (`lastLogits(_:cache:)`, `testLastLogitsAreTheCachedCallsLastRow`). On
  the tiny dense and mixture geometries the cached steps give the whole sequence's logits within
  1.4e-6, and the same steps from an empty cache differ by 0.84 and 0.70
  (`testCachedGenerationStepsMatchTheWholeSequence`). Before (to 2026-10-28) the backend reran the
  whole sequence each step. Measured on the released 1B (checkpoint precision, greedy, a 1076-token
  tool prompt, 28 tokens out): 14.6 s cached against 352.6 s rerun, the same text. The prefill
  remains the cost: the fast scan steps through the prompt one position at a time.

  A request naming its conversation under `NFKParameterConversationKey` keeps that prompt's
  prefill (`NFKMLXGranitePromptCache`): the token ids and a snapshot of every layer's cache, taken
  after the prefill and before the first decoded token. A later prompt of the same name that
  extends those ids exactly restores the snapshot and prefills the rest, and reports the kept ids as
  `cachedTokens`; any other prompt starts from empty caches, since a Mamba layer's state holds no
  earlier position to rewind to. The snapshot ends where the reply began, so a reply the template
  renders back in other tokens than the model wrote still continues. A step replaces a layer's
  arrays and never writes into them, so a snapshot is the evaluated references. Measured on the
  released 1B (greedy, three tools): the first turn prefills 295 tokens in 5.74 s; the second turn,
  335 tokens of which 295 are kept, answers in 3.08 s, against 5.82 s fresh, with the same text. A
  kept conversation holds 60 MB, mostly the float32 scan states, under the 2 GiB default budget the
  other conversation caches share.

  A message list renders through the release's `chat_template.jinja`, which the download fetches; a raw prompt is read verbatim. Given the joined text instead, the 1B instruct
  release ends its reply before its first token (0 tokens out, measured 2026-10-28), and with the
  template it answers. A release without a template joins the messages. **Customization ships** (the first on-device language-decoder fine-tune):
  `NFKMLXGraniteHybrid.fineTune` adapts the attention query and value projections with LoRA, the Mamba
  layers and everything else frozen, over `NFKMLXGraniteObjective` (causal language-model teacher
  forcing, the reference's `labels=` loss, measured within 1e-3: 4.854839 vs 4.8548384 on identical
  logits). The round trip goes through `network(weightsURL:configuration:)` and its single-file loader.
  Because Granite gives only a minority of layers attention, the adapters cover a sparse subset of the
  layer array, which `NFKMLXLoRA` reaches through a per-owner update fallback.
  The `.h1B` preset placed attention every sixth layer; the release places it at 5, 15, 25 and 35
  (`layer_types`), which the preset and the configuration's default now carry. At bf16 (the backend's
  default precision) the residual multiplier 0.22 multiplies in float32, as torch multiplies by a
  Python float; rounding it to bf16 first (0.2197) flipped half of every attention layer's elements. With
  that, eager attention, the single-rounding `silu`, and the mixer's placements, every layer of the
  released 1B on the reference's own bf16 input reads at most 0.04 of the reference's
  bf16-versus-float32 distance (previously up to 1.6). End to end, layer 5, the first attention layer,
  still reads four times that distance from float32 while its isolated run is exact: it amplifies the
  difference it receives. The logits move with one-unit changes to the embeddings as the reference's do, and
  the test holds them to the reference's spread under 20 such jitters by a rank test (`mlx-companion.md`).
- `NFKMLXNemotronH` / `NFKMLXNemotronHNet` / `NFKMLXNemotronBackend` (`@objc`) — the Nemotron-H decoder
  (`NemotronHForCausalLM`, NVIDIA, NVIDIA Open Model License) behind Nemotron Nano 2, the second hybrid
  Mamba-attention decoder. Its 56 layers interleave three mixers, one per block from a
  `hybrid_override_pattern` string: the Mamba-2 **selective-scan mixer reused verbatim** from
  `NFKMLXMamba2Mixer` (27 layers), a **ReLU-squared dense feed-forward** (`down_proj(relu(up_proj(x))²)`,
  25 layers), and grouped-query attention with **no positional embedding** (NoPE) at the standard `1/√d`
  scale (4 layers). Unlike Granite there are **no scalar multipliers**, each block carries a **single
  pre-norm** with a plain residual add (`residual + mixer(norm(x))`), the feed-forward is its own block
  rather than a per-block companion, and the output projection is untied (its own `lm_head`). The one
  numeric departure from the Codestral/Granite mixer: Nemotron's gated output norm is **grouped by
  `n_groups`** (HF `Zamba2RMSNormGated`, `group_size = intermediate / n_groups`), and the discretization
  step clamps its lower bound at `time_step_min`; `NFKMambaRMSNormGated` gained a `groups` parameter
  (`1` = the ungrouped Codestral/Granite path, byte-identical). **Reference parity** against transformers' own `NemotronHForCausalLM` (transformers
  ≥ 5, the musicvenv oracle). Tiny config (`run_reference.py nemotron_h`, a Mamba/MLP/attention stack
  with `n_groups` 2 so the grouped gated norm is exercised): logit cosine 1.0, every hidden state ≥
  0.99999994 (embedding 1.0, the final-normed state 1.0; no multipliers to amplify a seam). **Released
  Nemotron-Nano-9B-v2** (56 layers = 27 Mamba + 25 ReLU-squared MLP + 4 NoPE attention): the checkpoint's
  341 tensors all match by name and shape (0 missing, 0 mismatched, 0 unaccounted). The released numeric
  run (`run_reference.py nemotron_h_real`, both sides bf16, since the 9B does not fit float32 on a 32 GB
  machine) reads a worst block seam of 0.99984145 and a logit cosine of 0.9997359 against transformers
  at bf16, and the greedy continuation matches 12 of 12 tokens. Each side rounds independently, so these
  cosines measure two bf16 runs against each other. The reference's own bf16 run, against its float32
  run read one block at a time (below), sits at 0.99990524 at its worst block state (state 43) and
  0.99990642 at the logits, and its greedy continuation leaves float32's at the twelfth token. The
  fifteen-layer cut below measures the rounding placement against the reference's own
  bf16-versus-float32 distance. The oracle loads
  transformers' own `NemotronHForCausalLM`, because the release's `auto_map` names a remote
  `modeling_nemotron_h.py` the directory does not carry, and it asserts that no weight is missing. Two
  facts are load-bearing. **The released checkpoint uses the original
  `backbone.*` naming** while the module tree follows the transformers-integrated `model.*` naming (which
  the tiny oracle records), so the directory loader remaps `backbone.` → `model.` and drops any `mtp.*`
  multi-token-prediction tensors, as transformers does; the module tree mirrors the checkpoint with a
  real `model` submodule (a dotted `@ModuleInfo` key would flatten to the right name yet never route the
  weight — the Mamba/SigLIP2 lesson). The tokenizer is Nemotron's byte-level BPE (Split + ByteLevel
  pre-tokenizer, the core's `nemotron` pattern, `ignore_merges`), read from the release's `tokenizer.json` through the shared release-tokenizer reader
  (`NFKMLXLanguage.releaseTokenizer`), token-exact against the `tokenizers` fast library (end-of-sequence
  id 12). The release sets `add_bos_token` false, but its `tokenizer.json` post-processor still writes `<s>`
  (id 1) before a sequence, so a raw prompt follows `<s>` as transformers' tokenizer call returns it
  (measured under transformers 5.16.1). The token-level parity feeds the oracle's ids and does not pass
  through this path. `NFKMLXNemotronH.backend(directoryURL:)` (`@objc nemotronBackendWithDirectoryURL:error:`)
  builds a prefill-only text-generation backend that stops at the end-of-sequence marker. **Customization
  ships**: `NFKMLXNemotronH.fineTune` adapts the attention query and value projections with LoRA (the
  blocks Nemotron gives attention, a sparse subset of the layer array reached through `NFKMLXLoRA`'s
  per-owner fallback), the Mamba layers, feed-forwards, and everything else frozen, over
  `NFKMLXNemotronObjective` (causal language-model teacher forcing, the reference's `labels=` loss,
  measured within 1e-3: 4.851059 vs 4.8510590 on identical logits). The round trip goes through
  `network(weightsURL:configuration:)` and its single-file loader.
  The released 9B, cut to its first fifteen layers by `truncate.py` so the cut ends on its first
  attention layer (6.1 GB), matches transformers at float32 in every state, the worst being the logits
  at 0.999999999994483. At bf16 its attention runs the eager placement Granite's does, the Mamba
  layers run the shared mixer's, and every layer on the reference's own bf16 input reads at most
  0.0054 of the reference's bf16-versus-float32 distance. The release sets `residual_in_fp32` false,
  so its residual stays in the weights' type.
  The decoder streams its blocks (`NFKMLXNemotronH.loadWeights(into:fromDirectory:precision:residency:budget:)`,
  `NFKMLXNemotronHNet.layerStream`). The stream reads each Mamba convolution `[C, 1, K]` as the block's `[C, K]`
  (`NFKMLXLayerStream.streaming(…shaping:)`). Under `.automatic` the bf16 9B (17.8 GB) loads whole on a
  32 GB machine and the float32 9B (35.6 GB) streams. The whole 9B at float32, streamed (33 of 56 blocks,
  9.15 GB read per pass, 1.74 GB/s), against transformers built on the meta device with each block read
  as its forward reaches it (`run_reference.py nemotron_h_layerwise`; `NEMOTRON_CHECK=1` holds the
  fifteen-layer cut bit-identical to a whole load), `IK_VAL_NEMOTRON_H` / `IK_PARITY_NEMOTRON_H_LAYERWISE`:
  worst block state 0.99999999996990 (state 32), logits 0.99999999997890, greedy continuation 12 of 12.
  Nemotron 3 Nano 4B (`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, NVIDIA Nemotron Open Model License,
  `nemotron-3-nano-4b`) is the same decoder at 42 blocks of width 3136 (21 Mamba with 96 heads, 17
  feed-forward, 4 attention) and a `chunk_size` of 256. Its vocabulary is the 9B's; ids 10 to 17, which
  the 9B reserves, are named chat markers. Held whole at float32 against the same oracle
  (`IK_VAL_NEMOTRON3_NANO_4B` / `IK_PARITY_NEMOTRON3_NANO_4B`): worst block state 0.99999999999469
  (state 41), logits 0.99999999999437, greedy continuation 12 of 12.
  The 4B drafts for the 9B (`backend(directoryURL:draftDirectoryURL:precision:residency:draftBits:)`).
  The draft loads first and is quantized to 4 bits, its embeddings included, and the 9B is planned
  against what it leaves. Each round the draft proposes `draftTokens` tokens and one pass of the 9B
  scores them, through the prefill-only loop Gemma 4 shares (`NFKMLXPrefillDrafting`). Streamed (37 of 56
  blocks) beside the 4-bit draft, the 9B's 16-token greedy reply comes in 8 passes of the 9B, 8 of 24
  proposals kept, token-exact to its undrafted reply. `nvidia/Nemotron-H-4B-Instruct-128K` also shares the
  9B's tokenizer, under a research-only license, and is not offered.
  At bf16, each release is held against transformers at bf16 with eager attention and at float32, both
  read one block at a time from the same ids (`NEMOTRON_DTYPE=bfloat16 run_reference.py
  nemotron_h_layerwise`). The 9B's blocks alone on the reference's input read at most 0.0030 of the
  reference's bf16-versus-float32 distance (layer 41, Mamba), and its logits sit at 1.064e-04 from
  float32 against the reference's own 8.737e-05. The 4B's read at most 0.0081 (layer 2, Mamba), and its
  logits 4.692e-05 against 4.168e-05.
  **Mamba-2 and Nemotron-H conversations (2026-11-17).** `NFKMLXRecurrentConversation.swift` holds what
  both backends share. `NFKMLXRecurrentCache` is one `NFKMLXMamba2Cache` per Mamba layer and, for
  Nemotron-H, an `NFKMLXKeyValueCache` whose slots are the attention layers' indices (no positional
  embedding, so a cached attention layer only offsets its causal mask). `NFKRecurrentCachedGeneration`
  prefills in passes of at most 2048 positions (halved past the 1 GiB score budget for Nemotron's
  attention) and then runs one token a pass; `NFKMLXMamba2Net.lastLogits(_:cache:)` and
  `NFKMLXNemotronHNet.lastLogits(_:cache:)` are the passes. A cached pass runs the sequential scan, the
  uncached path's default, so a prefill costs what it did. `NFKMLXRecurrentConversation` keeps a
  conversation through `NFKMLXConversationKeeper` (key, else the unnamed conversation the prompt resumes
  furthest into; memory budget; spill). A Mamba layer's state holds no earlier position, so the
  conversation keeps evaluated copies of every Mamba layer's convolution inputs and state at the prompt's
  end and every 4096 positions, four at most (the backends render no chat turns, so `turnStart` is nil). A
  prompt that extends every held token continues the live cache; otherwise the attention rows roll back to
  the newest snapshot inside the shared prefix and the Mamba layers restore it. A follow-up that carries the
  last reply verbatim continues live; one whose reply differs resumes at the last prompt's end. A drafted run
  keeps no conversation. On the tiny nets (`NFKMLXRecurrentConversationTests`) every cached and resumed
  position is within 1e-4 of the full pass. Released Nemotron 3 Nano 4B at float32
  (`run_reference.py nemotron_h_conversation`, `IK_PARITY_NEMOTRON3_CONVERSATION`): turn 2 resumes at the first
  prompt's end (115 of 130) and its 16 steps measure 0.9999999999693262 against transformers' uncached pass
  over the same sequence, a fresh cached run 0.9999999999648465, resumed against fresh 0.999999999995444,
  every greedy token equal. **Transformers' own cached generation is not the reference here:** its cached Mamba
  steps drift from its uncached pass, 0.9999918870631854 at worst over the 16 steps, so the record's `output` is
  the uncached pass and `cached` keeps the generated logits for that figure. Codestral Mamba 7B is not measured
  (no float32 fit); its mixer is the one Nemotron-H's Mamba layers run.
- `NFKMLXChatTemplateRenderer` (`NFKMLXChatTemplate.swift` / `…Engine.swift` / `…Expr.swift`) — a
  native Jinja renderer for the release's `chat_template`, so the language backend reproduces an
  instruct model's trained input instead of the hand-coded ChatML approximation. Rendering the template
  wrong silently changes the model's input, the same failure class as the `qwen2` pre-tokenization
  defect, so the faithful path is to render the release's own template. A compact interpreter for the
  subset chat templates use: text with `{{ }}` output and `{% %}` control (for / if / elif / else /
  set), the whitespace model transformers compiles a template with (`trim_blocks` + `lstrip_blocks` +
  the explicit `{%-`/`-%}` markers), and the expression language — attribute/index access, slicing
  (`messages[::-1]`), `namespace`, the `loop` variable, `is` tests, string methods, and the
  `tojson`/`trim` filters. Pure Foundation below no runtime at all (no MLX), so it and its tests run
  under `swift test`. Reference parity against transformers' own `apply_chat_template` over six
  cases (`Tools/reference-parity/generate_chat_templates.py`, config key `IK_CHAT_TEMPLATE_REF`): the
  Qwen3 template (namespaces, reversed slicing, `is` tests, the tool-call and tool-role branches),
  Llama-3 (`bos_token` + `| trim` precedence), and Gemma (`%`, `!=` on booleans, `set role`, the
  `raise_exception` guards), each rendered byte-for-byte. **Two whitespace traps, both measured:**
  `lstrip_blocks` strips a block tag's line indentation only when the tag begins a source line (a
  trailing whitespace run after content on the same line stays — the first draft stripped it
  unconditionally, which dropped a real space); and `| trim` binds tighter than `+`, so
  `a + b | trim + c` trims only `b`. Wired into the backend as `NFKMLXChatTemplate.jinja(template:
  bosToken:eosToken:)`; from ObjC a `chatTemplate` request parameter carrying Jinja delimiters
  (`{%`/`{{`) is rendered the same way (the associated-value enum case is Swift-only, per the parity
  rule, and the string parameter is the bridge). **Key order (2026-10-11):** a template dictionary is
  `NFKJinjaMap`, which keeps its keys in order. JSON read by `NFKJinjaOrderedJSON` (a tool call's
  `argumentsJSON`, the parity record) keeps the order it was written in, and a template's own
  dictionary literal its insertion order. A Foundation dictionary keeps none, so it takes
  `NFKJinjaKeyOrder`: the keys of a declaration and a JSON Schema as they are written (`type`,
  `function`, `name`, `description`, `parameters`, `properties`, `items`, `enum`, `required`), then the
  rest alphabetically. The `NFKJinja*` types (value, map, namespace, macro, parser, evaluator) are
  internal.

  **The release-template parity (2026-10-11).** The engine was extended to every construct the
  store's 27 distinct templates use, and the scope rules were fixed to Jinja's. Each extension was
  measured against jinja2 3.1 under transformers 4.57.6 before it was written:
  - Blocks: `macro` with defaults, keyword arguments, `varargs`, `kwargs`, and recursion; block `set`
    … `endset`; `for` with unpacking, an `if` filter, and `else`; `break` and `continue` (transformers
    loads `loopcontrols`); transformers' `generation` block renders its body.
  - Scopes: a loop iteration and a macro call each open one, and an assignment inside either is
    never seen after it. The old engine leaked loop assignments outward. A macro reads the
    template's top level at call time and not the caller's loop.
  - Printing and arithmetic follow Python: `{{ none }}` is `None`, a list or dictionary prints as its
    repr, `/` divides exactly, `//` floors, and `%` takes the divisor's sign. The old engine printed
    `None` as empty, printed containers as JSON, and divided integers.
  - Number kinds: `value(from:)` reads a CFBoolean as a boolean and any other integral NSNumber as an
    int. The old `as Bool` cast turned the integer 1 into `True`.
  - Filters, tests, methods, and globals: `items`, `dictsort` (case-insensitive and stable), `map`
    (by filter or `attribute=`), `select`/`reject`/`selectattr`/`rejectattr`, `list`, `join`, `safe`,
    `replace`, `default(value, boolean)`, `tojson(indent=, separators=, sort_keys=)`, `int`/`float`,
    and more; the tests `sequence` (true for strings and dictionaries) and `boolean`; the methods
    `.get`/`.items`/`.keys`/`.values`; and `range`, `dict`, and `strftime_now`, which formats the
    renderer's `date:` parameter.
  - An unknown filter, test, method, or function is an error, so a template the engine cannot follow
    surfaces rather than rendering a changed prompt.
  - The tag lexer reads a closing marker inside a string literal as the string's.
  - `is defined` holds for the functions the environment binds: Jinja's (`range`, `dict`, `namespace`,
    `cycler`, `joiner`, `lipsum`) and transformers' `raise_exception` and `strftime_now`. Llama 3.2
    writes its `Today Date:` from `strftime_now` only where it is defined, and 26 Jul 2024 otherwise.
  - `lstrip_blocks` strips the indent of a block or comment tag whose line break the preceding block's
    `trim_blocks` removed, as Jinja's lexer does. Nemotron 3 Nano indents `{# … #}` comments and a
    plain `{% set %}` under `{%- … %}` lines; the engine kept those indents (8 to 20 stray spaces) until
    2026-12-09.
  `Tools/reference-parity/generate_tool_chat_templates.py` renders every store template through
  transformers' `render_jinja_template` with `strftime_now` pinned to 2026-01-15 09:30, for three
  cases: a chat, two declared tools, and a tool conversation, plus a fourth, `message_tools`, for a
  template that reads a message's own `tools` string (Phi-4-mini's): the conversation in the shape
  `NFKMLXPhi4MMPrompt.toolMessages` prepares. Key `IK_CHAT_TEMPLATE_TOOLS_REF`. Each distinct template
  is recorded once, under `<key>#<index>`: the name the prior record (`--names-from`, by default the
  file the key names) gave it while that key's directory still holds it, otherwise its first holder in
  sorted key order. Sorted order alone renamed six templates when new keys sorted ahead of the
  established ones (`IK_VAL_PPLX_DECIDER_FLASH` ahead of `IK_VAL_QWEN3_5`, `IK_VAL_BAGEL` ahead of
  `IK_VAL_SA2VA`), and `testEveryReleaseTemplateIsReadAsItsFamilysSyntax` picks a family by key name,
  so it also fails a family row that names no case. Result before `message_tools`: 55 cases from 27
  templates, 53 byte-exact, and the 2 transformers refuses (Gemma 2's system turn, TranslateGemma's
  opening turn) refused here too (`testReleaseTemplatesRenderEveryCaseAsTransformersDoes`). The
  2026-12-09 record: 73 cases from 34 templates, 3 refused by transformers and here (Llama 3.2 refuses
  two calls in one turn). Before the `strftime_now` and `lstrip_blocks` fixes above, 62 of the 70
  rendered cases were byte-exact; the 8 misses were Llama 3.2's date and Nemotron 3 Nano's indents.

  **Tool calling on device (2026-10-11).** `NFKMLXToolCalling` (`NFKMLXToolCalling.swift`) renders
  `NFKParameterTools` into the template as `{"type": "function", "function": …}`. It prepares the
  conversation in the shape templates read:
  - A call's arguments become an `NFKJinjaOrderedObject` read from `argumentsJSON`. Qwen3.5 iterates
    them with `|items`, and Gemma 4 refuses a string.
  - Each answer carries its tool's name and states a failure in its text.
  - An assistant turn this backend wrote gets its reasoning back as `reasoning_content`, and as
    `thinking` when it has no content, which gpt-oss reads.
  - Harmony renders only `tool_calls[0]`, so a turn with several calls becomes several messages.

  `NFKMLXToolCallFormat` reads the calls in the syntax the template shows: Hermes JSON (Qwen3,
  Qwen3-VL, Granite 4), XML parameters typed by the schema (Qwen3.5, Qwen4, Nemotron 3 Nano),
  Gemma 4's `call:name{key:<|"|>…<|"|>}`, harmony, DeepSeek V3 and V3.1+, DeepSeek V4's DSML
  (`dsml`), Mistral's list and `[ARGS]`
  forms, Granite 3, Llama, Nemotron Nano 2's `<TOOLCALL>` list, and Phi-4-mini's
  `<|tool_call|>[…]<|/tool_call|>` list (`phi`, which Phi-4-multimodal reads by default, since its
  template renders no call). Detection tests the XML
  before Hermes, because Qwen3.5 wraps its XML in `<tool_call>`. gpt-oss writes its address in two
  pieces (`to=` and then `functions.`), so harmony is detected by `<|channel|>` together with
  `functions.`. Llama 3.1 is detected by `<|python_tag|>`; Llama 3.2's 1B and 3B templates drop that
  token and write a past call as a bare `{"name": "…", "parameters": …}` reply, so those two pieces
  detect it too. The first check looked for `to=functions`,
  which missed the real template; `testEveryReleaseTemplateIsReadAsItsFamilysSyntax` now runs the
  detection over every store template.

  A call whose name reads is a call, whatever tool it names. A JSON call that is not one whole value
  (a 0.6B Qwen3 dropped its closing brace after a nested `lines` array) is read from its `name`, when
  the name precedes the arguments, and the first whole value after its `arguments` key
  (`NFKJinjaOrderedJSON.parseLeading`). Arguments that do not read as an object leave `arguments`
  empty and keep the model's text in `Call.unreadArguments`, which `outputs` reports as
  `argumentsJSON`, the core's shape for a provider's unreadable arguments. The turn renders back with
  empty arguments. A span with no name stays in the text.

  The calls are read after the reasoning split, from the answer. The reply's turn comes back under
  `NFKOutputAssistantMessage`, with record format `mlx-chat-template` and source the backend's
  identifier.

  Every backend that renders a template takes the path: `NFKMLXLanguageBackend`,
  `NFKMLXDecoderBackend`, `NFKMLXDeepSeekBackend`, and `NFKMLXVisionChatBackend` where the release's
  template renders tools (Qwen3-VL; see `mlx-models-vision-language.md`, "Vision chat and
  conversations"). A tool request on a backend whose options name
  no template renders the release's own `chat_template`, because the directory factory leaves the
  template unset and a plain chat stays flattened. Gemma 4 builds its turns by hand and renders the
  release template for a tool request only. Nemotron-H and Granite 4.0-H render every message list
  through the release template: both Nemotron releases ship one and their instruct turns are what the
  model answers, and Granite's instruct releases answer nothing given the joined text. Phi-4-multimodal
  prepares a tool request in its template's own terms (`NFKMLXPhi4MMPrompt.toolMessages`; its entry in
  `mlx-models-vision-language.md`). Gemma 3, Gemma 3n, and Mamba ship no tool format the toolkit reads.

  **Mistral Small 3 (2501).** The measured revision's template renders no tools; the release's tools are
  encoded by `mistral_common`'s v7 instruct tokenizer (`InstructTokenizerV7`, from `tekken.json`). Where a
  request carries tools, chooses no template, and the release's own is a v7 template (`[SYSTEM_PROMPT]` and
  `[INST]`, no call syntax) over a vocabulary holding `[AVAILABLE_TOOLS]` and `[TOOL_RESULTS]`
  (`takesMistralToolTemplate`), `NFKMLXLanguageBackend` renders through `NFKMLXToolCalling.mistralToolTemplate`.
  The v7 encoding it follows:
  - Each system turn renders in place as `[SYSTEM_PROMPT]…[/SYSTEM_PROMPT]`. No default system prompt is
    added, as `mistral_common` adds none; the release template's default stays on plain chats.
  - `[AVAILABLE_TOOLS]` with the declarations' JSON (`json.dumps`, non-ASCII kept) precedes the last run of
    user turns. Consecutive user turns join with a blank line inside one `[INST]…[/INST]`.
  - An assistant turn writes its content, then `[TOOL_CALLS]` and a JSON list of
    `{"name", "arguments", "id"}`, then `</s>`.
  - An answer renders as `[TOOL_RESULTS]id[TOOL_CONTENT]text[/TOOL_RESULTS]`.
  - `mistral_common` refuses an id that is not nine letters and digits. The `mistral` format maps each id to
    the last nine letters and digits of its own, zero-padded (`mistralCallIdentifier`), in
    `templateMessages`, so a call and its answer keep one id.
  The template contains `[TOOL_CALLS]`, so detection reads the reply in the `mistral` format. A later revision
  whose own template writes `[TOOL_CALLS]` keeps that template. Reference:
  `Tools/reference-parity/generate_mistral_tool_prompts.py` (run with `mistral_common` 1.13.1) records four
  requests' text and ids; `NFKMLXMistralToolPromptTests` holds the template to the text and the release
  tokenizer to the tool conversation's 282 ids, which `tokenizers` also reproduces from the text. Pixtral 12B
  takes the v3 form of the same encoding (`mistralV3ToolTemplate`) through the vision chat backend; its entry
  is in `mlx-models-vision-language.md`. No language release takes the v3 template: of the stored ones, only
  Mixtral 8x7B ships a v1-style `[INST]` template, and its vocabulary holds no tool tokens.

  **Releases without tools.** `NFKMLXLanguageBackend` declares the tool keys and outputs only where the
  release's template shows a call syntax, takes the Mistral tool template, or the backend has no release
  template (a caller's template then decides). Qwen1.5-MoE-A2.7B, Mixtral 8x7B Instruct v0.1, and SmolLM2 135M
  Instruct render no tools, so their catalog entries carry no tool options or outputs (`callsTools: false`).

  Two fixes came with this:
  - `NFKMLXDecoderBackend` (Qwen3.5, Qwen4-Exp) now splits the reasoning chain out of
    `NFKOutputText` at the markers its template writes. Before, the chain stayed in the text.
  - The decoder backend binds a reasoning effort where its template reads `enable_thinking` or
    `reasoning_effort`. Before, it refused the effort outright, although both releases reason.

  Weight-free tests: `NFKMLXToolCallingTests`, and
  `NFKMLXDecoderBackendTests.testAToolLoopRunsOnTheDecoderBackendAndReadsItsCall`, in which three
  added tokens spell a whole Hermes call, so a scripted forward writes a real one and a full
  `NFKToolLoop` runs. Released-weight loops: `NFKMLXToolCallingLiveTests` on Qwen3-1.7B, Qwen3.5-2B,
  gpt-oss-20b, Phi-4-multimodal, and Mistral Small 3 (quantized to 4 bits at load, since its 47 GB of
  bfloat16 weights exceed this machine's 32 GB).

  **Prompt and reply rules (2026-12-08).** The model-I/O audit's language findings, each with a
  weight-free test in `NFKMLXLanguagePromptTests`:
  - A template a request or the options supply renders with the release's `bos_token` and
    `eos_token` (`NFKMLXChatMarkers`, read from `tokenizer_config.json`, or from a GGUF's token ids).
    transformers renders every template with the tokenizer's own markers; Llama 3's and Mistral's
    templates write their begin marker and turn ends through them. The language, decoder, and
    DeepSeek backends take the path.
  - A Jinja template that does not render over the messages fails the request. The ChatML fallback is
    gone: it prompted every family in Qwen's format.
  - `NFKMLXParameterChatTemplate` takes a Jinja template, `chatml`, or `none`. Any other value is
    refused; a misspelled name used to flatten the messages.
  - A raw prompt, and a message list joined for a release without a template, follow the begin
    marker the release's tokenizer writes before a sequence (`NFKMLXLanguage.plainPromptTokens`). A
    byte-level release reports it from its post-processor's `TemplateProcessing` `single`
    (`sequenceOpeningToken`), and a GGUF from `tokenizer.ggml.add_bos_token`. Measured raw
    "Hello world" under transformers 5.16.1: Nemotron Nano 2, Mistral-Small, and Codestral-Mamba
    open with `<s>`; Gemma 3, EmbeddingGemma, and TranslateGemma with `<bos>`; Gemma 4, Qwen3,
    Qwen3.5, gpt-oss, and Granite with nothing.
  - A reply to a prompt that ended by opening the chain (`<think>`) is reasoning until the closing
    marker. A reply the token limit cut before `</think>` used to come back as the answer.
  - Nemotron-H renders a plain chat through the release template and splits the chain out under
    `NFKOutputReasoning`; its catalog rows list that output.
  - Codestral-Mamba writes a message list in mistral-common's v3 instruct format, since the release
    ships no Jinja template: `[INST]` user `[/INST]`, an assistant turn followed by `</s>`, the system
    text before the last user turn, and neighboring turns of one role merged by a blank line. A tool
    message is refused.
  - A GGUF's `rope_freqs.weight` (llama.cpp's evaluation of Llama 3.1 and 3.2's `llama3` scaling) is
    applied as a per-pair period table: `longrope` with equal short and long tables and an attention
    factor of 1. A table of the wrong length, and a `rope.scaling.type` other than `none` and
    `linear`, are refused.
