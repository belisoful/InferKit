# Looped depth

Looped depth (recurrent depth) runs a block of a model's layers more than once per token. The extra
passes spend compute without adding weights. This note holds InferKit's design and the per-modality
recommendations. The concept specification of `jasontitus/loopedqwen` is `looped-depth-features.md`
(clean room: that file is the only input from the repository).

## Sources

- `looped-depth-features.md`: the retrofit approach. A frozen decoder gains a trained bridge adapter;
  the core block runs T times.
- Video "Can a Looped 4B Model Beat a 27B?" (Kevin Unk Ai, 2026-12-15): NVIDIA's natively looped
  Dory 1.0 4B, its loop setting, last-loop caching, and creator measurements.
- Hugging Face API, 2026-12-15: the release configurations below.

## Two routes to a loop count

| Route | What the loop count means | Training | Evidence |
|---|---|---|---|
| Natively looped release | The model was pretrained to run its shared block 1 to T times | None in InferKit | The releases' own tables |
| Retrofit on a shipped decoder | A frozen model with a trained bridge between passes | A bridge adapter per base model | loopedqwen: robust token compression; accuracy at parity in its controlled study |

Plain repetition of layers with no bridge is a third possibility. Nothing measures it, and the
retrofit's own design needed a trained bridge to stay stable at T ≥ 3. InferKit measures it as a
baseline and ships it on a model only where it measures as a gain.

## Natively looped releases

| Release | License | Structure (config.json) | Loop setting |
|---|---|---|---|
| `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` (`dory`) | OpenMDW 1.1 | 72 entries in `layer_types` (attention and MLP alternate): 16 input, 40 recurrent, 16 output; sliding window 1024 and full attention; normalized-GPT (`ngpt_alpha_init`) | `n_recurrent_loops` (2 by default, 1–4), `recurrent_kv_cache_mode` (`per_loop` or last-loop) |
| `ByteDance/Ouro-1.4B`, `-2.6B`, and the `-Thinking` releases (`ouro`) | Apache 2.0 | 48 full-attention layers on the 2.6B, the whole stack looped | `total_ut_steps` 4, `early_exit_threshold` 1.0 |
| `tomg-group-umd/huginn-0125` (`huginn_raven`) | Apache 2.0 | 2 prelude, 4 recurrent, 2 coda layers; linear input injection | `mean_recurrence` 32 |

Video claims for Dory (NVIDIA's table and one creator's measurements on a 16 GB Mac mini):

- The original input is fed back on every loop. Most of the gain comes from the second loop; NVIDIA
  recommends 2 loops.
- Looping raises reasoning scores, not knowledge scores (the general-knowledge score stays flat
  across loop counts).
- At 32k context the cache took 1.4 / 2.1 / 3.6 GB at 1 / 2 / 4 loops per-loop, and a flat 1.4 GB
  with last-loop caching.
- Decode speed 26 / 18 / 15 / 11.6 tok/s at 1–4 loops (Q5_K_M, llama.cpp).
- Four loops write 1.3–2.5× fewer tokens on agentic suites, yet one math run took 51 minutes
  against 28.
- The model failed to close its thinking on 10–16% of prompts.

## Shared runtime

One configuration serves both routes, so a natively looped port and a retrofit expose the same
option and the same cache behavior.

Shipped:

- `NFKMLXLoopedDepth` (`NFKMLXLoopedDepth.swift`): the core range, the pass count T, the cache mode,
  and the extrapolation (ω and reference pass). `validate(layerCount:period:)` keeps the core strictly
  inside the stack and on its layer pattern. `signature` is the `start-endxT:mode:ω:reference` text
  every conversation appends to its options signature; a stock conversation keeps its earlier form.
- The hybrid stack (`NFKMLXHybridLanguageNet`) runs prelude, core, and coda through `depth.run`. Its
  cache sizes by `slotLayers`; a last-loop pass that keeps nothing attends through
  `NFKMLXKeyValueCache.peek`.
- Request keys on `NFKMLXGenerationParameterKey`, read by `NFKMLXLoopedDepth.resolved(parameters:model:)`:
  - `loopCount` (`NSNumber` integer of at least 1). 1 runs the stock depth.
  - `loopCore` (`NSString` `"start-end"`, end excluded).
  - `loopCacheMode` (`"per-loop"` or `"last-loop"`, the default).
  - `loopExtrapolation` (`NSNumber` float ω, 0 by default).
  - `loopExtrapolationReference` (`"previous"`, the default, or `"first"`).
- The depth a request runs at: the net's `loopedDepth` (the model's own; a loader sets it from a
  native release's config or a bridge's sidecar) with each key replacing its field. A request that
  sets no key runs at the model's depth. A model without a depth has no core, so more than one pass
  needs `loopCore`; no default core is guessed.
- `NFKMLXLoopRun.$depth` carries the depth through one run as a task-local value, so concurrent runs
  of one decoder each read their own. `NFKMLXDecoderBackend` resolves, validates, and runs each
  request inside it. A decoder without a cache (Qwen4-Exp) refuses more than one pass.
- A backend that runs looped decoders lists `NFKMLXLoopedDepth.parameterKeys` in its
  `supportedParameterKeys`. The catalog lists no loop option until a model has a core of its own
  (Planned, below), so an app offers looping only where a measured core exists.
- The conversation byte estimate counts a per-loop depth's extra slots, so the conversation budget
  shrinks with T under per-loop caching.

- The gated-workspace bridge (`NFKMLXLoopBridge.swift`, `NFKMLXGatedWorkspaceBridge`) reads a sidecar
  `version` 2 bridge, the format of `sliderforthewin/Looped-Qwen3.8-27B`, written from
  `looped-depth-adapter-layout.md` alone. It sets the net's bridge, its depth (the saved pass count,
  per-loop), and its adapters. The core and coda adapters are held detours with a rank gate
  (`NFKMLXRankFactor`) that reads the layer's place in the loop from `NFKMLXLoopRun.position`, so a
  single-pass run reads no adapter tensor. A request may change the pass count (up to `max_passes`),
  the cache mode, and the extrapolation; another core is refused. A sidecar of another version or
  mode, RMS-matched deltas, or float32 adapters are refused. A decoder that streams its layers is
  refused, so the 27B on a 32 GB machine loads quantized
  (`backendWithDirectoryURL:loopBridgeURL:precision:quantizationBits:error:`).

Measured (`NFKMLXLoopBridgeTests.testThePublishedQwen3_8_27BBridge`, 2026-12-16, the bridge at
revision `47c13e12`, the 27B at 4 bits with a 4-bit embedding, 32 GB M-series, peak 18 GB). The test
runs where `IK_VAL_LOOPED_QWEN3_8_27B` names `ckpt_final.safetensors`. Its replies are 16 tokens long;
`IK_BENCH_LOOP_REPLY_TOKENS=160` gives the replies the rates and cache sizes below were measured on. The
first token of each per-loop reply is held to the uncached forward at its pass count.

- Structure: 682 float32 tensors, 62,853,632 parameters, in the groups the layout file names.
- One pass with the bridge equals the stock decoder exactly (maximum logit difference 0).
- Gates at slots (0, 0): mean |tanh g_state| 0.0152 (maximum 0.0710), mean |g_mix| 0.0141, mean mixer
  |gamma| 0.0138; mean `lora_b` RMS 0.00219.
- Last-position logits on one reasoning prompt, cosine to T=1: T=2 0.7839, T=3 0.7918, T=4 0.7830.
  The top token changes at T ≥ 2 and stays the same across T=2 to 4.
- Greedy replies of 160 tokens to a time-difference question: every T reaches the correct answer
  (155 minutes). T=2, 3, and 4 open with the same text; T=1 opens differently.
- Decode rate and cache over the 160-token reply:

  | T | Cache | Rate | Cache size |
  |---|---|---|---|
  | 1 | per-loop | 4.24 tokens/s | 162.8 MiB |
  | 2 | per-loop | 3.59 tokens/s | 203.5 MiB |
  | 3 | per-loop | 2.46 tokens/s | 244.2 MiB |
  | 4 | per-loop | 1.84 tokens/s | 284.9 MiB |
  | 3 | last-loop | 2.36 tokens/s | 162.8 MiB |

  Each pass adds 40.7 MiB of per-loop state here. Last-loop caching at T=3 keeps the
  one-pass cache and gives the same reply as per-loop, 4% slower.

One prompt measures the mechanism, not a quality gain. The benchmark below measures the gain.

Benchmark (`NFKMLXLoopBenchmarkTests.testTheLoopCountBenchmarkOnGSM8K`): the first 40 problems of the GSM8K
test split, four arms, three samples per problem and arm at temperature 1, top-k 20, top-p 0.95.

- Arms: T=1 (the stock decoder), the one-pass control, T=2, and T=3, per-loop caching, no extrapolation.
- The one-pass control (`NFKMLXGatedWorkspaceBridge.onePassControl`, F11) runs every adapter at T = 1: the
  core adapters at a unit gate and the coda adapters as at T > 1, with no entry and no mixer. It separates
  the adapters' effect from the loop's.
- The three samples of a problem decode as one batch. Step s of problem i draws with the same random key
  under every arm, so the arms pair by problem and sample.
- Thinking is capped at 2,048 tokens, after which `</think>` is forced; the answer is capped at 512 tokens.
  The answer is the last `\boxed{}`, else the last number, compared with the reference number.
- The summary prints each arm's accuracy, mean thinking tokens, capped share, and rate, and exact two-sided
  sign tests by problem: each looped arm and the control against T=1, and each looped arm against the control,
  for correctness and for fewer thinking tokens. The samples of one problem share a prompt, so each problem
  counts once.
- The run is resumable. `IK_BENCH_LOOP_QWEN3_8_27B` names the problems (`0-10`, end excluded, or `3,8`),
  `IK_BENCH_LOOP_ARMS` the arms (`t1,t3`; all by default), and `IK_BENCH_LOOP_RESULTS` a JSON-lines file; a
  problem and arm already in the file is skipped.

Result on GSM8K, 40 problems, Qwen3.8-27B at 4 bits on an M1 Max with 32 GB:

| Arm | Correct | Mean thinking tokens | Thinking against T=1 | Time per step against T=1 |
|---|---|---|---|---|
| T=1 | 117 of 120 | 207.5 | 1 | 1 |
| Control | 118 of 120 | 218.1 | 1.05 (p 0.52) | 1.07 |
| T=2 | 118 of 120 | 226.1 | 1.11 (p 0.0022) | 1.52 |
| T=3 | 119 of 120 | 238.4 | 1.14 (p 0.017) | 2.10 |

- The thinking ratio is the geometric mean over problems, with the sign test by problem. T=3 also thinks
  longer than the control (1.09, p 0.0095); T=2 against the control is not significant (1.07, p 0.081).
- Every wrong answer is on one problem, item 12, and no arm differs significantly in accuracy. The set is at
  the model's ceiling, so it measures cost and not a quality gain.
- No reply reaches the thinking budget.
- A looped arm saves time only where it writes few enough tokens to pay for its passes: at most 0.65 of T=1's
  at T=2, and 0.47 at T=3. On GSM8K it writes more, so T=1 is the setting for short problems.

AIME 2026 (`testTheLoopCountBenchmarkOnAIME2026`): the 30 problems of AIME I and II, whose answers are integers
from 0 to 999, with the same arms, samples, and sampling. `IK_BENCH_LOOP_AIME_2026` names the problems and
`IK_VAL_AIME_2026` the file (`math-ai/aime26` at `79037aeb`).

- Thinking is capped at 8,192 tokens. A reply still thinking at 1,024, 2,048, or 4,096 tokens also answers
  there: `</think>` and an opened `\boxed{}` are fed, eight greedy tokens are read, and the cache returns to
  where it was. The probes give accuracy at each budget from one run, and their time is left out.
- A step at T=3 takes about twice a step at T=1, so T=3 at one budget and T=1 at the next compare at about
  equal time.
- The problems predate the base model's release, so it may have seen them.
- Not measured: the low-effort stock control.

Planned:

- The AIME 2026 result, and a recommended T for long reasoning on the 27B from it.
- A load option and a catalog entry for the bridge, so the registry and an app reach it.

- `loopThinkingWindow` (`NSNumber` integer: the thinking tokens that run at full depth before the
  pass count drops to 1; absent, every token). The key name is reserved.
- A catalog option on each model with a core of its own (a native release or a loaded bridge), with
  its range and recommended T. A model without one lists no loop option.
- Memory facts: a per-pass cache term in the catalog and the fit predicate, so a loop count that
  does not fit a machine is refused before the load.

Upgrades over the retrofit's design (each traced in `looped-depth-features.md`):

- **Last-loop caching** (from Dory). One cache per layer, the final pass's keys and values. The
  cache stays at one-pass size at any T, and the pass count can change per token with no re-prefill.
  This makes windowed depth (F19) and halting (F17) work in place.
- **Thinking gate from the generation loop.** The reasoning span is already tracked
  (`NFKMLXReasoningFormat`); the depth window and the extrapolation read it.
- **Smooth pass conditioning** (F6) in place of per-pass tables, for a pass count beyond training.
- **Bridge first, LoRA second** (F5, F12), with RMS-matched deltas.
- **The d=1 control** (F11) ships with every retrofit, so a loop gain is told apart from an
  adapter gain.
- **A measured core range** per model rather than the middle quarter by assumption (F1).
- **A higher-precision core** under quantization as a precision-ladder rung (F18), measured.

## Recommendations by modality

| Modality | Recommendation | Reason |
|---|---|---|
| Reasoning decoders | Yes. Natively looped ports first, retrofit second | All the evidence is here: native releases gain on reasoning suites, and the retrofit compresses thinking tokens |
| Non-reasoning decoders | The option exists at T=1; no default above 1 | The retrofit's extrapolation hurt direct-answer output; gains concentrate in reasoning |
| Vision-language models | Through the language tower, after measurement | The loop sits after the image splice; image-token positions loop too, which costs compute |
| Diffusion and DiT image models | No | The denoising step count already spends test-time compute; a looped block shifts the features the sampler was trained on, with no evidence of gain |
| Decoders inside image pipelines (prompt upsampling, text encoders) | No | A text encoder's features condition a frozen DiT; changing them is a distribution shift |
| Autoregressive speech and music decoders | Experimental only, after measurement | Structurally compatible; no evidence; codec tokens are not reasoning, and quality needs an objective speech metric |
| Speech recognition decoders | No | Short, acoustically grounded decoding; no reasoning phase |

## Retrofit targets in InferKit

- `NFKMLXHybridLanguage` ships Qwen3.8-27B, the retrofit's primary base, and Qwen3.5 2B and 4B.
  The published bridge `sliderforthewin/Looped-Qwen3.8-27B` (MIT) loads through
  `NFKMLXGatedWorkspaceBridge` (measured above). The 27B trains nowhere on a 32 GB machine (the
  retrofit's training peaked at 62–70 GB), so local training starts on Qwen3.5 2B and 4B.
- Qwen3.8-Flash-Next (`qwen4-exp`) is the retrofit's untrained infrastructure target.
- `NFKMLXLanguageNet` holds the shared dense loop (`hiddenStates`), where the core repeats and the
  cache gains per-pass slots or last-loop reuse. The hybrid and Gemma stacks have their own loops.
