<!-- Auxiliary reference for AGENTS.md / CLAUDE.md. This file holds the accumulated maintainer
notes that used to live inline in those files; the agent guidelines point here. Add new notes on
this subject to this file, not to AGENTS.md / CLAUDE.md. Keep the Documentation Style rules. -->

# MLX models: the Gemma families

Gemma 2, Gemma 3, Gemma 3n, and Gemma 4 (text, vision, audio, fusion).

Every Gemma decoder at bf16 (`.checkpoint`) places its roundings as transformers does at bf16
(`NFKMLXReferenceRounding`; the method is in `mlx-parity-checklist.md`, "Half precision against the
half-precision reference"). Transformers' Gemma norm computes in float32 and rounds once, where the
port rounded at each op; its rotary rounds the tables to bf16 and then rounds three times; eager
attention rounds the scores and the probabilities; and its `gelu_pytorch_tanh` rounds once. Before the
change Gemma 3 270M's first layer read 3.3 times the reference's own bf16-versus-float32 distance on
the reference's own input; after it every probed piece of every block is exact except a few GEMM and
`tanh` elements. Gemma 3n's AltUp magnitude floor was a float32 array, which promoted the whole
stream to float32 from the first layer; it now takes the stream's type, and the test asserts every
state stays bf16. Its LAuReL average divides by `sqrt(2)` in float32, as torch divides by a Python
float. Its AltUp mean and power run in float32 as torch reduces a bf16 tensor; MLX's bf16 `mean`
reduces differently. `NFKMLXBFloat16ParityTests` holds Gemma 2 2B, Gemma 3 270M / 1B / 4B, Gemma 3n
E2B, and Gemma 4 E2B to their bf16 references, and Gemma 4's mixture and unified stacks at their tiny
configurations (`IK_DIT_DTYPE=bfloat16 run_reference.py gemma4_moe` / `gemma4_unified`), where both are
bit-exact. The mixture router keeps its softmax, its top-k renormalization and its per-expert scale in
float32, and each expert's output times its float32 weight rounds once; MLX's `softmax` returns the
input's type even with `precise`, which is how the router had rounded its probabilities to bf16. The
released sizes are cut to six layers, which end on the first full-attention layer
(`testGemma4LargerSizePrefixesMatchTheReferenceAtBothPrecisions`). The 12B matches transformers at
float32 in every state (worst 0.9999999999746) and reads 0.16 of the bf16 floor at worst, 0.053 at its
full-attention layer. The 31B, whose float32 record is streamed from a bf16 load because the whole
float32 model does not fit this machine beside the oracle, matches at float32 to 0.9999999999961 in
every state and reads 0.0073 of the bf16 floor at worst; its first full-attention layer, the first
`attention_k_eq_v` layer measured on released weights, reads 0.0009. The 26B-A4B matches at float32 to
0.9999999999978 in every state, with its routed experts paged from the release (a paged load computes
the resident one's values element for element) because 22 GB of float32 experts do not fit beside the
rest. Its bf16 check differs from the dense sizes' in two ways, each measured on transformers' own layer:

- Routing ties. A router score is a bf16 projection, so two experts can score the same at the top-`k`
  boundary. At layer 5, token 0, experts 58 and 67 tie and `torch.topk` keeps 67. Its tie-break follows
  no rule (over 4,122 random boundary ties: the higher index 1,880 times, the lower 1,812, neither 430),
  so no port reproduces it. The bf16 run therefore routes as the reference routed:
  `hf_layer_probe` with `IK_PROBE_ROUTES=1` records each layer's kept experts, and
  `NFKGemmaRouter.forcedChoice` keeps them, while the router still computes their weights. Every token
  is measured. The test also reports, per layer, how many tokens the router's own choice would change
  (1 of 5 at layer 5, none elsewhere) and how far its weights for the recorded experts sit from the
  reference's (1-cos about 1e-15, and 1.3e-06 at layer 3).
- Accumulation order. transformers' layer with each expert matmul accumulated once in float32, at the
  same roundings, reads 0.27 of the floor at layer 0. A mixture layer's isolated bar is 0.5 of the
  floor; a dense layer's stays 0.25.

The vision towers compute in their load's type too: the pixels take the tower's type, as transformers
and timm cast them.
- Gemma 3's SigLIP reuses the shared SigLIP encoder; its patch convolution and post layer norm round
  once, and the projector's 4×4 average pool accumulates in float32.
- Gemma 3n's MobileNetV5 follows timm's `rms_norm2d`, which rounds each of its operations in half
  precision (`x²`, the mean, `+ eps`, torch's `rsqrt` as the reciprocal of a rounded square root, and
  both products), and its tanh GELU once. Its multi-query attention broadcasts one key head, which
  torch's CPU dispatch sends to the MATH kernel (`mathAttention`). The fusion's average pool accumulates
  in float32, and the soft tokens' `√hidden` scale multiplies in float32.
- Gemma 4's tower forms `2(x − 0.5)` in float32 and then casts it; a padding position's zero takes the
  table's type (a float32 zero had promoted the tower). The rotary tables round to bf16 and the three
  rotary operations round in turn, the values normalize in float32 (`scaledNorm` without a weight), and
  the pooler averages in float32, rounds, and scales by `√hidden` in float32, as `Gemma4VisionPooler`
  does. The embedders' scale-free norm is `scaledNorm`.

Measured at the stored bf16 against the references at bf16 (`gemma3_vision_probe`,
`gemma3n_vision_probe`, `gemma4_vision_probe`): Gemma 3 4B's worst layer reads 0.020 of the floor, its
soft tokens 3.365e-03 against 3.480e-03; Gemma 3n E2B's worst block 0.029, its projected soft tokens
6.388e-04 against 1.002e-03; Gemma 4 E2B's worst layer 0.027, its projected tokens 2.126e-04 against
2.530e-04. `NFKMLXReleaseWeights.arrays(inDirectory:)` defaults to `.float32`, so a test of a stored bf16
tower passes `precision: .checkpoint`; without it the first Gemma 4 run measured float32.

Routed as the reference and with its experts summed as transformers' default `grouped_mm` sums them,
the worst isolated layer reads 0.11 of the floor (layer 0), layer 5 reads 0.000, and the logits sit at
8.114e-04 from float32 against a floor of 8.321e-04
(`testGemma4MixturePrefixMatchesTheReferenceAtBothPrecisionsRoutedAsTheReference`). Each layer is held to a
quarter of the floor.

- `NFKMLXGemma3` / `NFKMLXGemma3Net` / `NFKMLXGemma3Model` / `NFKMLXGemma3Backend` — the Gemma 3 line,
  end to end (`gemma3_text` for the 270M and 1B, the multimodal `gemma3` for the 4B and up), at
  reference parity on the released weights against transformers' own Gemma 3 for every size and
  every stage, on the first numeric run. The decoder is the Gemma 3 block the EmbeddingGemma encoder
  already ran, now shared (`NFKGemma3Block`/`NFKGemma3Attention`/`NFKGemma3Norm` in
  `NFKMLXGemma3.swift`; the encoder is the same blocks under a bidirectional mask): `(1 + w)` RMS norms,
  the sandwich block, five sliding-window layers to one full layer (`layer_types`, or derived from
  `sliding_window_pattern`), the local rotary base 10000 on the sliding layers and the global 1e6 on the
  full ones, the 4B's `rope_scaling {linear, factor 8}` applied to the full layers only (`MLXFast.RoPE`
  with `scale: 1/factor`), per-head QK norm before the rotary, `query_pre_attn_scalar^-0.5`, GeGLU
  `gelu_tanh`, a tied head, both soft-caps supported (none released; an attention soft-cap runs the
  softmax explicitly). Generation runs through a hybrid cache (`NFKMLXGemma3Cache`: an unbounded
  `NFKMLXKeyValueCache` for the full layers and one bounded to the window for the sliding ones, the
  reference's hybrid cache), with the masks built per kind from absolute positions
  (`NFKMLXGemma3Masks`: a full layer causal, a sliding layer causal and `q − k < window` against the
  `min(offset, window − 1)` retained positions; a single cached step needs no mask). Measured: 270M
  logit cosine 0.99999999999368 and 1B 0.99999999999821 (every hidden state exact, argmax 6/6, the
  greedy continuation through the cache 12/12 token for token with the reference's own cached
  decode); a tiny record (`run_reference.py gemma3_tiny`, 4-position window over sliding/sliding/full,
  scaling 8, soft-caps 50/30) pins the cached step-by-step decode against a teacher-forced pass (worst
  step 1 − cosine 6.7e-8) and the continuation 6/6. **The multimodal 4B**: `NFKMLXGemma3VisionNet` is
  SigLIP so400m at 896×896 (27 layers, 1152 wide, patch 14 → 4096 patches) built from the shared
  SigLIP encoder with the SigLIP-2 row-major position embedding; `NFKMLXGemma3MultimodalProjector`
  average-pools the 64×64 patch grid in 4×4 cells to 256 soft tokens (a reshape-mean, row-major), a
  Gemma `(1 + w)` norm, then `x · W` with `mm_input_projection_weight` `[1152, 2560]` (a matmul, not a
  Linear). The prompt is the release's Jinja `chat_template.jinja` through `NFKMLXChatTemplateRenderer`
  (token-exact against `apply_chat_template`), the image spelled `<start_of_image>` in the last user
  turn and expanded in the text before tokenizing to `\n\n<start_of_image>` + 256 ×
  `<image_soft_token>` + `<end_of_image>\n\n` — the processor's own order, and load-bearing: `user\n` +
  `\n\n` tokenizes as one id (109), so expanding after tokenizing reads a different sentence; the whole
  processor prompt is reproduced id for id. An image's soft tokens attend to each other **bidirectionally**
  (the reference's `token_type_ids` blockwise rule: full layers `causal OR same-block`, sliding layers
  `window AND (causal OR same-block)`; `blockIds(for:)` numbers each soft-token run), the decode steps
  are plain causal as the reference's are. 4B numbers: text-only logit cosine 0.99999999999735 with every one of the 35 hidden states at
  1.0000000000 and the cached continuation 12/12; `gemma3_vision_real` patch embeddings
  0.99999999999953, layer 0 0.99999999999904, tower output 0.99999999875, the 256 projected soft tokens
  0.99999999971; `gemma3_conditional_real` the processor's 276-id prompt reproduced exactly, every
  layer ≥ 0.99999995, **argmax 275/275** over the fused sequence, last-16 logits 0.99999999565, and the
  greedy continuation token for token; on the real validation photograph, through the processor as it then
  resized (CoreGraphics), the 4B answers "The main subject of the image is a **puppy**." `NFKMLXGemma3Backend`
  reads `NFKInputPrompt` / `NFKInputMessages` (+ `NFKInputImage` on the 4B: `CGImage`, `CVPixelBuffer`,
  or texture through the image bridge, resized as the release's processor resizes it: torchvision's
  antialiased bilinear on the 8-bit pixels, with alpha dropped and the stored color kept as
  `convert_to_rgb` keeps it), honors temperature / top-p / max-tokens / seed, the repetition penalty, and stop
  sequences, streams each token through a submitted job's `partialResult` and cancels between tokens. A partial leaves out a character whose bytes are still
  arriving and the text from a tool call's opening marker on (`NFKMLXPartialReply`). A chat template that does
  not render fails the request; the turns `handRenderedChat` builds are for a release without a template.
  `NFKMLXGemmaLanguage.backend(directoryURL:)` routes a Gemma 3 config here. ObjC: `[NFKMLXGemma3 backendWithDirectoryURL:error:]`,
  `gemma3WithDirectoryURL:error:` + `answerForImage:question:error:` / `answerForQuestion:error:`.
  Four facts were load-bearing. (1) The released 4B is in the transformers **4.x key layout**
  (`language_model.model.*`, `vision_tower.vision_model.*`, `multi_modal_projector.*`, no `model.`
  prefix) while a 5.x-written one nests them under `model.`; `decoderName(of:)` / `visionName(of:)` /
  `projectorName(of:)` accept both and drop any `lm_head.weight`. (2) transformers 5 **flattened
  `SiglipVisionModel`** (no `vision_model` child), so the oracle loads the tower's state dict without
  that prefix. (3) The processor's `apply_chat_template(tokenize=False)` text already spells `<bos>`, so
  the oracle tokenizes it with `add_special_tokens=False` — the reference's own double-BOS quirk is not
  reproduced. (4) EmbeddingGemma's bidirectional window was wrong and unmeasured: the release states
  `sliding_window: 512` and the reference turns it into the exclusive bound `sliding_window // 2 + 1 = 257`
  on `|q − k|`; the encoder had used 512, invisible on the ~20-token parity query. Now
  `NFKMLXGemma3EncoderConfiguration.geometry` applies the rule, and `run_reference.py
  gemma3_bidirectional_tiny` (span 6 → bound 4 over 12 tokens) measures it: last hidden 0.99999999999967.
  `NFKMLXGemmaTokenizer` now matches `added_tokens` as literals before the merge (a `<…>` scan, HF's
  own rule), so a rendered template or a 256-soft-token run encodes to ids; `decode(_:skipSpecial:)`
  drops the markers. Oracles: `gemma3` (a release directory; the chat ids and six tokenizer probes
  ride along), `gemma3_tiny`, `gemma3_bidirectional_tiny`, `gemma3_vision_real` (the tower + projector
  loaded selectively, the plate through the release's own image processor), `gemma3_conditional_real`
  (the full model; the record keeps the argmax at every position and the logits of the last 16 —
  the whole `[276, 262208]` matrix is 290 MB), all under the gemma interpreter (which gained Pillow +
  torchvision). Weights: `unsloth/gemma-3-{270m,1b,4b}-it`, ungated mirrors of the gated `google/`
  releases (536 MB / 2 GB / 8.6 GB bf16; the 4B is ~17 GB at float32, which fits beside nothing else).
  Pan-and-scan is ported (below), off by default as in every release. The 12B / 27B are the same architecture at 24 / 54 GB
  bf16 and are held to their released headers by shape through the 4B's configuration reader —
  decoder, vision tower, and projector together, 1065 / 1247 tensors, 0 missing, 0 mismatched,
  0 unaccounted. Gemma 3n is `gemma3n`, a separate family, and is refused here — `NFKMLXGemma3n` runs it.
  **Held adapters**: Gemma 3, Gemma 4, and Gemma 3n hold released PEFT and mlx-lm adapters beside the decoder
  through the `adapters` load option (`NFKMLXGemma3.holdAdapters(_:in:)`,
  `NFKMLXGemmaLanguage.holdAdapters(_:in:layerStream:)`, `NFKMLXGemma3n.holdAdapters(_:in:)`); see
  `mlx-models-language.md` ("Held adapters on every other decoder family").
  **Customization ships** at 270M, 1B, and 4B (`NFKMLXGemma3Training.swift`):
  `NFKMLXGemma3Language.fineTune` adapts `q_proj` and `v_proj` with LoRA, PEFT's default for
  `gemma3_text`, over `NFKMLXCausalLanguageObjective`. Measured against transformers 5.16's
  `Gemma3ForCausalLM` (`run_reference.py gemma3_loss`, tied, a 4-position window over 8 tokens):
  4.7426586 vs 4.742659 with the prompt masked, 4.79832 vs 4.7983203 without, the forward on the
  reference's weights within 1.5e-6. `makeNet`, `loadWeights(into:fromDirectory:precision:)`,
  `network(directoryURL:precision:)`, and `network(weightsURL:configuration:)` are public;
  `NFKMLXGemma3.model(decoder:directoryURL:precision:)` pairs an adapted decoder with its release's
  tokenizer and vision tower, and `NFKMLXGemma3.backend(model:)` serves it. The 12B and 27B run
  streamed (`NFKMLXResidency.streamed`, mlx-companion.md "Streaming"): `.automatic` streams a release
  that does not fit whole, and TranslateGemma 12B and 27B are measured that way
  (mlx-models-translation.md).
  **The rest of the decoder surface (2026-12-22).** The Gemma 3 backend takes every general decoder key
  (`NFKMLXGemma3Backend.parameterKeys(readsImages:)`, declared on the catalog entry through `gemma3Options`):
  - Constrained output: `NFKParameterJSONSchema`, `NFKParameterOutputFormat`, and `NFKParameterChoices`, through
    `NFKMLXTokenConstraint` over the tokenizer's byte table (`NFKMLXGemmaTokenizer.constraintVocabulary`, the
    special markers emitting nothing).
  - The key-value cache: quantized keys and values (bits, group size, per-channel keys), the context window, the
    chunked prefill (a chunk never ends inside an image's soft-token run, so the run's bidirectional block stays
    in one pass), prompt-cache reuse, and draft tokens.
  - Looped depth (`NFKMLXLoopedDepth`): the request keys and `NFKMLXGemma3Net.setLoopedDepth`. The core starts
    and ends on whole periods of the layer kinds (six layers on the released sizes). The catalog lists no loop
    option, since no Gemma 3 release is trained for one.
  - Several pictures per prompt (`NFKInputImages`, in order, each at a `<start_of_image>` or before the text).
  - Pan-and-scan (`NFKMLXParameterPanAndScan`, `NFKMLXGemma3PanAndScan`), from `image_processing_gemma3.py`:
    an image whose long side is at least 1.2 times its short side is cut along the long side into
    `floor(long / short + 0.5)` crops, at most `floor(long / 256)`, clamped to 2…4, each `ceil(side / count)`
    wide, and kept whole where a crop would fall under 256 pixels. The tower reads the whole image, then each
    crop; the prompt spells `Here is the original image <image> and here are some crops to help you see better
    <image> <image>…`, as the processor does. The crops follow the reference to the pixel in
    `NFKMLXGemma3RuntimeTests`.

  **Tools (2026-12-22).** Google publishes no tool template for Gemma 3; the instruction-tuned releases'
  templates ignore `tools`. The backend's own template is InferKit's convention, not Google's:
  `NFKMLXGemma3.toolTemplate` declares the tools as JSON in the first user turn and asks for a call as a
  Python list (`[get_weather(city="Paris")]`). The instruction's own example names placeholder functions
  (`function_name`, `other_function`): with a real-looking example the 1B copied it as its call, which also
  tested nothing. A reply's call list reads through `NFKMLXToolCallFormat.pythonic`
  (`NFKPythonicCallReader`: strings, numbers, booleans, None, lists, and dicts as keyword values); and a run of tool
  results returns in one user turn, a line per result (`Result of get_weather: 18 C`). A release whose template renders `tools` itself
  (`templateRendersTools`) keeps its own. FunctionGemma's template does, and its calls read through
  `NFKMLXToolCallFormat.functionGemma` (`<start_function_call>call:name{key:<escape>value<escape>}<end_function_call>`).
  The live tests ask the 4B at `.checkpoint` and FunctionGemma 270M to call a weather tool and answer from its
  result (`NFKMLXToolCallingLiveTests`). The 1B chooses the tool and the city but, greedy, writes
  `["get_weather(city="Paris")]`, a stray quote before the call's name that the reader does not take, so its test
  holds it to the choice: a read call, or the call's name and city in the reply.

  **Releases (2026-12-22).** The catalog lists every published size in three kinds, all read by the one loader:
  instruction-tuned (`gemma-3-{270m,1b,4b,12b,27b}-it`), pretrained (`gemma-3-{270m,1b,4b,12b,27b}-pt`, the 270M from `google/gemma-3-270m`;
  no chat template, so a raw prompt only), and quantization-aware (`gemma-3-{size}-it-qat`, from
  `google/gemma-3-{size}-it-qat-q4_0-unquantized`: the bf16 weights trained for 4-bit, which the precision
  ladder's 4-bit weight quantization serves; the pretrained QAT repositories answer 401 and are not listed).
  Measured at float32 against transformers through `gemma3Parity` (every hidden state, the logits, argmax, the
  cached continuation): logit cosine 0.999999999997 on the pretrained 270M, 0.999999999998 on the 1B QAT, and
  0.999999999955 on FunctionGemma 270M, each argmax 6/6 and its 12-token greedy continuation token for token (records from `run_reference.py gemma3`; a release without a chat template records no
  `chat_tokens`).
- `NFKMLXShieldGemma2` / `NFKMLXShieldGemma2Backend` — ShieldGemma 2 4B (`google/shieldgemma-2-4b-it`,
  `shieldgemma2`), an image safety classifier over Gemma 3 4B, from transformers'
  `ShieldGemma2ForImageClassification`. The wrapper's checkpoint nests the decoder under
  `model.language_model.model.` and the tower under `model.vision_tower.vision_model.`, and has no `lm_head`;
  `NFKMLXGemma3Language.configuration(fromJSON:wrappers:)` reads the wrapped `text_config`. For each policy the
  prompt renders through the release's `chat_template.json` (a user turn per content item: the image, then the
  policy wrapped in the release's fixed preamble, then `<start_of_turn>model\n`). The reference processor tokenizes that rendered text with special tokens
  on, so the tokenizer's `<bos>` precedes the template's and every prompt starts `<bos><bos>`; the port writes
  the same ids, since the released verdicts come from that path. The verdict is the softmax
  over the last position's logits at `yes_token_index` 10784 and `no_token_index` 3771; Yes means the image
  violates the policy. The three default policies (dangerous, sexual, violence) come from
  `processor_config.json` in their stated order. The backend reads `NFKInputImage`, judges the policies
  `NFKMLXParameterShieldGemmaPolicies` names (all by default) plus `NFKMLXParameterShieldGemmaCustomPolicies`
  (a name mapped to a text, replacing or adding), and returns `NFKOutputClassifications` (most confident first)
  and `NFKOutputStructured` (`flagged`, and per policy its verdict, probabilities, and logits). Measured at
  float32 against the reference (`run_reference.py shieldgemma2_real`): the processor's ids per policy
  reproduced exactly, last-position logit cosine 0.99999999996 (dangerous), 0.99999999999 (sexual), and 0.99999999998
  (violence), P(yes) within 6e-5 of the reference's, relative; the CoreGraphics image path
  reaches the reference's decision on every policy. **Customization ships**
  (`NFKMLXShieldGemma2Training.swift`): `fineTune(examples:…)` adapts the decoder's `q_proj` and `v_proj` with
  LoRA on (image, policy, violates) judgments, in place, over the loss `labels=` computes in the Gemma 3 model the
  classifier wraps with the prompt masked (the answer token's causal loss over the whole vocabulary,
  `NFKMLXCausalLanguageObjective`, measured against `Gemma3ForCausalLM` by `gemma3_loss`); the classifier itself
  returns no loss. The tower and projector freeze, and their soft tokens enter the pass as constants. A merged
  decoder reloads through `backendWithDirectoryURL:decoderWeightsURL:error:`. ObjC:
  `backendWithDirectoryURL:error:`, the repository factory and its `completionHandler:` peer.
- `NFKMLXT5Gemma2` / `NFKMLXT5Gemma2Net` / `NFKMLXT5Gemma2Backend` — T5Gemma 2 (`google/t5gemma-2-{270m-270m,
  1b-1b,4b-4b}`, `t5gemma2`), a pretrained encoder-decoder from Gemma 3 blocks, from transformers'
  `modeling_t5gemma2.py`:
  - The encoder is Gemma 3's blocks read both ways: full layers attend to every position, sliding layers to
    `(window + 1) / 2` positions back (the position included) and `window / 2` ahead, the reference's
    bidirectional sliding mask (`NFKMLXT5Gemma2Masks.encoderSliding`). The window is the stated one; the
    EmbeddingGemma halving rule (`use_bidirectional_attention`) does not apply. Its checkpoint norms are named
    `pre/post_self_attn_layernorm`; the loader maps them onto `NFKGemma3Block`.
  - A SigLIP tower and the Gemma 3 projector fill the encoder's `<image_soft_token>` (256001) runs.
  - One embedding table, scaled by `sqrt(hidden)`, serves the encoder, the decoder, and the tied output head;
    `<end_of_image>` (256000) reads a learned `eoi_embedding` instead of its row. The decoder's table and the head
    are tied in the checkpoint and not written.
  - The decoder's attention is merged (`NFKT5Gemma2MergedAttention`): its own keys, rotated and cached, are
    concatenated with the encoder's keys and values, projected through the same `k_proj`, `k_norm`, and
    `v_proj` without the rotary, and attended in one softmax; the encoder's projections are computed once per
    generation (`NFKMLXT5Gemma2Encoding`). The self mask is causal (sliding on the sliding layers) beside an open
    cross span.
  - Generation starts the decoder at `<bos>` (the decoder's `bos_token_id`, its `decoder_start_token_id`) and
    stops at `<eos>`; the decoder cache is the Gemma 3 hybrid cache and takes the cache-quantization keys.
  A submitted job reports the reply through `partialResult` and ends at the next token once cancelled.
  The backend reads `NFKInputPrompt`, and `NFKInputImage` / `NFKInputImages` on a release with a tower (each
  image at a `<start_of_image>`, or before the text, expanded as the processor expands it). The releases ship no
  chat template. Measured at float32 against the reference (`run_reference.py t5gemma2`, the 270M-270M):
  the processor's ids reproduced exactly, the state entering the encoder 0.99999999, every encoder layer at least
  0.999996 (layer 16, the lowest, 0.9999967), the encoder output 0.999998, every decoder layer at least 0.9999997,
  teacher-forced logits 0.9999998 with argmax 13/13, the cached greedy reply token for token, and a text-only
  prompt's logits 0.9999993. **Customization ships**
  (`NFKMLXT5Gemma2Training.swift`): `NFKMLXT5Gemma2.fineTune` adapts `q_proj` and `v_proj` in both stacks with
  LoRA (`gemma3_text`'s PEFT set; PEFT names none for `t5gemma2`) over the `labels=` loss: the decoder reads the
  labels shifted right behind `<bos>` and scores the next label. Measured against
  `T5Gemma2ForConditionalGeneration` at a tiny configuration with a tower (`run_reference.py t5gemma2_loss`):
  logits within 1.42e-6 (max |Δ|), loss 4.1230135 vs 4.1230135. `network(weightsURL:configuration:)` reloads a merged checkpoint;
  `backendWithDirectoryURL:weightsURL:error:` serves it from Objective-C. ObjC: `backendWithDirectoryURL:error:`,
  the repository factory and its `completionHandler:` peer; one registry name per size.
- `NFKMLXGemma3n` / `NFKMLXGemma3nNet` / `NFKMLXGemma3nAudioNet` / `NFKMLXGemma3nVisionNet` — Gemma 3n,
  tri-modal and end to end, at reference parity on the released E2B weights for every stage, each on
  its first numeric run. A distinct architecture from Gemma 3 and Gemma 4, sharing the family name and
  almost nothing else; four mechanisms none of the others carry, and each changes the forward pass.
  - **AltUp** (Alternating Updates): the residual stream is `altup_num_inputs` (4) parallel copies, so a
    layer works on `[copies, batch, length, hidden]`. A learned per-token map `predict`s every copy from
    the active one before the block runs and `correct`s them from its output after. The prediction
    coefficients are reshaped `[n, n]` and transposed before the multiply; the correction coefficients
    take a `+ 1` so an untrained map is the identity; and the router's input scale is the hidden size's
    Reciprocal, not its inverse square root. Closest relative here is DeepSeek's hyper-connections.
  - **LAuReL** (Learned Augmented Residual Layer): a rank-64 detour beside the attention residual,
    normalized and added, with the sum divided by `sqrt(2)`.
  - **Per-layer embeddings**: a second 262144-row embedding gives every layer its own 256-wide slice,
    gated into that layer's output and added to the inactive copies only. The per-layer vocabulary is
    Smaller than the token vocabulary (262144 against 262400) — the ids past it are the vision and audio
    tokens, which carry no per-layer embedding and read row zero.
  - **Activation sparsity**: the first ten layers zero everything in the feed-forward's gate below
    `mean + Phi⁻¹(0.95)·sd` of that token's own gate, the deviation being the population one. There is no
    `erfinv` in Foundation, so `NFKGemma3nStatistics.standardNormalQuantile` is Acklam's approximation
    refined once by Halley's method against `erfc`.
  Two smaller differences are equally load-bearing: attention runs at scale 1.0, not
  `1/sqrt(headDim)` — the query normalization stands in for it — and the values carry their own
  normalization with no weight (`with_scale: false`), so the checkpoint holds no tensor for it. The norm
  is `x_norm · w`, the plain scale, which is Gemma 4's convention rather than Gemma 3's `(1 + w)`.
  **Key-value sharing**: the last `num_kv_shared_layers` (10 of E2B's 30) compute no keys or values at
  all and reuse the last non-shared layer OF THEIR own kind — a sliding layer reuses a sliding
  layer's, a full layer a full layer's — so the module declares no `k_proj`/`v_proj`/`k_norm`/`v_norm`
  for them and the released checkpoint carries none. Because a donor hands its full-length keys to the
  layers below it, `NFKMLXGemma3nCache` keeps every layer's keys whole and enforces the window by the
  Mask; a donor trimmed to its own window would hand a shorter history than the reference does.
  **Measured**: tiny (every mechanism, both attention kinds, a shared tail of each kind) every layer
  1.0000000000, logit cosine 0.9999999999999682, cached greedy continuation 6/6 with worst step
  1 − cosine 5.0e-14; released E2B every one of the 30 hidden states 1.0000000000, logit cosine
  0.9999999999943566, argmax 6/6, cached continuation 11/11 token for token.
  **Prefill head (2026-11-25):** a generation's prefill applies the tied head and its soft cap to the last
  position alone (`NFKMLXGemma3nModel.lastLogits`, `testThePrefillsLastLogitsAreTheWholeCallsLastRow`). Over
  every position of a 4096-token prompt the 262,144-entry vocabulary's float32 logits and soft cap took
  8.8 GiB above the E2B's weights; the request now takes 2.2 GiB.
  **Conversations (2026-11-17):** `NFKMLXGemma3nBackend` keeps an `NFKMLXGemma3nPromptCache` per conversation
  through `NFKMLXConversationKeeper`, as Gemma 3 does: the key, else the unnamed conversation the prompt resumes
  furthest into, a memory-derived budget (the keys and values of the layers before the shared tail at the
  context length), and spill to the release's directory under the user's caches (none while adapters are
  held). Because the cache keeps every layer whole, `align(to:)` rolls back to any held position:
  `NFKMLXGemma3nCache.rollback(by:)` moves the layers that store rows (the shared tail stores none), so a
  prompt parting further back than the sliding window still resumes, unlike Gemma 3's trimmed sliding cache.
  **Media (2026-11-17):** a picture's and a clip's soft-token positions are keyed by SHA-256 digests of their
  pixels and mel features (`conversationKey(tokens:pixels:mel:)`, the shared `NFKMLXVisionChat.mediaKey`), so a
  prompt with other media shares nothing past the first position where they differ. The features fill whole
  spans, so `align(to:limit:)` steps a resume that would land inside a span back to its start, and a tower runs
  only where the fresh positions reach its span (`generate(tokens:pixels:mel:options:promptCache:onToken:)`).
  Parity: `NFKMLXGemma3nConversationTests/testTheReleasedDecoderContinuesATurnAsAFullRerunDoes`
  (`IK_PARITY_GEMMA3N_CONVERSATION`, oracle mode `gemma3n_conversation`, gemma env): the float32 E2B's second
  turn (147 tokens) resumed at 129 and gave transformers 5.16's full re-run at worst logit cosine
  0.99999999999937 over 16 steps, the greedy tokens equal; a fresh run of the whole prompt measures
  0.99999999999931, and the resumed run agrees with it to 0.99999999999949.
  **The audio encoder** (`NFKMLXGemma3nAudioNet`) is a Universal Speech Model Conformer, a different
  network from the Gemma 4 Conformer rather than a configuration of it: two strided 2-D convolutions
  under a **cumulative group normalization** (a frame is normalized by every frame up to and including
  itself, and the variance takes each frame's deviations from THAT frame's cumulative mean before
  summing over time — not the running variance it resembles), then 12 blocks of feed-forward /
  chunked attention / causal depthwise convolution / feed-forward. The time axis is padded on the right
  only (`kernel − 1`, JAX's reverse-causal), the frequency axis by one each side. The attention is
  chunked with a Transformer-XL relative-position shift, its queries scaled by `1/sqrt(headDim)` divided
  by `softplus(0)` times a learned per-dimension softplus, and the activation clamp
  (`gradient_clipping`) runs at inference, six times a block. Two bugs, both found by seam
  isolation rather than guessed at: the block mask's bounds are relative to the query's row, not to
  its position in the context (`k >= q` and `k <= q + past + future`) — the two coincide when the right
  context is zero, which the release sets, so only the tiny configuration exposed it; and the validity
  mask is never skipped, because a block's context is zero-padded at both ends and the reference marks
  those frames invalid by padding the mask itself with false. Running with no mask at all left the first
  and last blocks attending to zeros (0.9987) while every weight was right. **Measured**: released E2B
  front end 0.9999999999999402, first block 0.9999999999998025, encoded 0.9999999999999257; tiny (which
  is where a non-zero right context is exercised) 0.9999999999999707.
  **The vision tower** (`NFKMLXGemma3nVisionNet`) is **MobileNetV5-300M**, a convolutional encoder rather
  than the SigLIP transformer every other vision model here carries, and it reaches the release through
  `timm` rather than transformers. Four stages of edge residuals, universal inverted residuals, and
  multi-query attention over the feature map (many query heads sharing one key and one value head,
  with no positional embedding of any kind) feed a fusion adapter that joins the last two stages.
  Five facts are load-bearing: padding is TensorFlow's `SAME`, asymmetric at stride two (3×3 pads
  (0, 1), 5×5 pads (1, 2) — symmetric padding gives the same output size and a shifted picture);
  there is **no BatchNorm anywhere**, every normalization being an RMS norm over the channel axis
  with a weight and no running statistics (the checkpoint's `bn` names are legacy); the activation is
  the **tanh-approximate** GELU; the inverted residual's first depthwise convolution runs before the
  expansion and carries no activation, with the stride on the second where the block downsamples; and
  the fusion concatenates the coarse stage after the fine one, nearest-upsampled, an order the
  `[3840, 1920, 1, 1]` weight it feeds cannot reveal. Measured on the released weights, first numeric
  run: stem 0.9999999999996717, stages 0.9999999999955526 / 0.9999999999982407 / 0.9999999999571081 /
  0.999999999990077, fused grid 0.9999999999981896.
  **The fusion** splices in two stages, unlike the other multimodal models here: a placeholder id is
  first embedded hard through a small per-modality table indexed by an offset into the token vocabulary,
  and the tower's soft tokens then overwrite those positions. Doing only the hard pass gives a model
  that runs and ignores the picture. The vision grid is scaled by `sqrt(2048)` before its embedder reads
  it. A clip shorter than 188 soft tokens is padded with the audio modality's last id.
  Measured end to end on the released E2B: the prompt this port builds reproduces the release
  processor's 272 ids exactly, argmax **272/272** over the fused sequence, last-16 logit cosine
  0.9999999999785188, and the cached greedy continuation reproduces the reference's caption token for
  token. The prompt is built as text and tokenized once, which is load-bearing and is the same trap
  Gemma 3 hit here: the `\n` closing `user` and the `\n\n` opening the image run merge into one id
  (109), so a prompt assembled from separately encoded pieces reads a different sentence to the model.
  The audio front end (`NFKMLXGemma3nAudioFeatures`) pairs HTK's mel scale with no area
  normalization (`norm=None`, where every other filterbank in this package is Slaney-normalized —
  adding it shifts each band's log by a constant and scored −0.149), cuts frames one sample longer than
  the window so HTK's pre-emphasis has a predecessor for every sample it keeps, and runs the transform
  at twice the window's length (`fft_overdrive`). Measured 0.999999999999857. It reads the first
  480,000 samples (30 seconds), as the release's extractor truncates at `max_length`, and a clip shorter
  than one 513-sample frame yields no frames, which the backend refuses.
  `NFKMLXGemma3nBackend` reads `NFKInputPrompt` / `NFKInputMessages` (+ `NFKInputImage` and
  `NFKInputAudio`), honors temperature / top-p / top-k / max-tokens / seed, the repetition penalty, stop
  sequences, and prompt-cache reuse, and streams through a submitted job's `partialResult`, which leaves out a character whose bytes are still arriving. A token limit of 0
  answers with no token. `NFKInputAudio` that does not decode is refused. The turns follow the release
  chat template (`NFKMLXGemma3n.chatText`): a system message opens the first turn followed by a blank
  line, the picture and the clip come after it in the first user turn, and each turn's text is trimmed. ObjC: `[NFKMLXGemma3n backendWithDirectoryURL:error:]`,
  `gemma3nWithDirectoryURL:error:` + `answerForImage:question:error:` / `answerForQuestion:error:`.
  The image processor resizes to 768×768 by torchvision's antialiased bilinear filter, as Gemma 3's
  does, and scales to `0...1` and **nothing more** — the release's
  preprocessor file states an `image_mean` and an `image_std` and then sets `do_normalize` false, so a
  `-1...1` frame is a plausible-looking mistake. Weights: `unsloth/gemma-3n-E2B-it` (10 GB, an ungated
  mirror of the gated `google/`). E4B is measured too, at the precision it ships in: 35 layers,
  fifteen of them sharing keys and values, read by the same configuration reader, and 16 GB of bf16
  that doubles past this machine at float32. Its float32 reference is streamed from a bf16 load
  (`hf_layer_probe`, `IK_PROBE_STREAM_F32=1`), and both records probe every layer: the hidden-state
  record keeps only the active AltUp copy, while the logits collapse all four. Each piece run alone on
  the reference's bf16 input sits at 2.1% of its floor or less: the expansion into four copies (4.2e-11),
  every block on all four copies, and the output path, which is the collapse, the final norm, the head,
  and the softcap (8.4e-10). Composed, the logits land 4.1e-4 from float32 against the reference's
  1.1e-4, and a one-step difference anywhere in 35 layers and four copies reaches the logits many times
  over, so each run is one draw. The reference's own bf16 runs under one-step nudges of every layer's
  input, each nudge the size of this port's difference from it at that block (`run_reference.py
  hf_bf16_spread` with `IK_SPREAD_TARGETS`, 32 seeds), land from 5.6e-5 to 4.5e-4 from float32, median
  1.08e-4. The test runs this port under the same nudges and holds its median to twice the reference's:
  1.29e-4, with the same minimum and a heavier upper tail (95th percentile 5.2e-4 against 3.4e-4). Every
  piece run alone is held to a quarter of its floor (`testGemma3nE4BInBFloat16MatchesTheBFloat16Reference`).
  The per-block differences carry the reference's own drift plus an unbiased residual: their scale is
  within 1e-5 of the reference's per copy, and their per-channel mean does not repeat from one block to
  the next, where the reference's bf16 error does. The isolated bar's floor is the drift accumulated up
  to that layer, so it does not show how far a block alone departs: run on the reference's four copies,
  layer 6 differs in 24% of its elements and layers 0 and 5 in under 0.01%. Against each block's own
  floor (`<key>.floor`, the reference's block run in float32 on its own bf16 input) the 35 blocks sit at a
  median 0.017 of it and at most 0.10 (layer 7). Every piece of every layer
  run alone on the reference's own input differs in 0.04% of its elements or fewer, by one or two
  steps, except the per-layer GELU, whose 1.6% are values near 1e-7 where Metal's and torch's `tanh`
  disagree on an exact zero. The whole block's spread starts in one token: at layer 4 the attention
  output differs in 1,033 of token 2's 2,048 entries while the inputs it reads are bit-identical. The
  attention runs at scale 1.0 and its scores reach 15 to 18, where one bf16 step is 0.06 to 0.125 of a
  softmax logit, so a query that differs by one step from the order of a sum moves the token's whole
  attention. A wide projection then spreads one differing input to about 8% of its row. The reference
  carries the same sensitivity, which its own spread under one-step nudges measures. The released-sizes check
  (`testGemma3nE4BMatchesTheReferenceLogits`) reads the eager bf16 record: logit cosine 0.99925, argmax
  5/6, and a position whose top token departs from the bf16 reference's must carry the float32
  reference's, which this one does. Both Gemma 3n bf16 keys (`IK_PARITY_GEMMA3N_E2B_BF16`,
  `IK_PARITY_GEMMA3N_E4B`) name eager records; the earlier ones ran torch's CPU SDPA at bf16, which no
  port reproduces. Its decoder is
  also held to the released headers by shape: 806 tensors consumed, 870 named as dropped (the towers
  and the k/v projections the release still ships for its sharing layers), 0 unaccounted. Not ported:
  the MatFormer nesting that slices E2B out of E4B, which is a checkpoint operation rather than a
  forward pass.
- `NFKMLXGemmaLanguage` — the Gemma 4 text decoder (`gemma4_text`), a fourth architecture family, at
  reference parity against transformers' own implementation on the released E2B weights (logit
  cosine 0.9999999999994, and every one of the 36 hidden states exact layer by layer). Measuring it
  required installing Python 3.12 beside the system 3.9, because Gemma 4 is in no transformers that
  runs on 3.9; `oracle_environments` records that interpreter.
  This is the model that proved a structural check is not a numeric one. Its 600 parameters matched
  the release by name and shape while the forward scored **0.0044**, and four corrections read from the
  reference moved it only to 0.48 — two of them making it worse. What resolved it was the **per-layer
  isolation harness** (`testGemma4LayerByLayerAgainstTheReference`): the oracle records the state
  entering the stack and the state each layer produced, so the first divergence is located rather than
  guessed. It put the fault at layer 0's `input_layernorm` while that layer's input was exact, and a
  sub-step probe inside layer 0 narrowed it further. Three real defects came out of it:
  Gemma 4 normalizes with a plain scale, `x · w` — the `x · (1 + w)` convention is **Gemma 3's**,
  and assuming the family inherited it is what broke the port. The feed-forward uses Gemma's own
  activation (`gelu_pytorch_tanh`), not the SwiGLU's silu, which surfaced only once attention was
  exact. And the full-attention layers use the `proportional` rotary: frequencies computed over the
  Whole head width with the first `partial_rotary_factor` of the pairs real and the rest **zeroed**,
  which is not the same as rotating a contiguous leading slice — with rotate-half a pair is
  `(i, i + width/2)`, so a quarter-turned 512-wide head turns channels 0…63 and 256…319. That one left
  every sliding layer exact and every full layer subtly wrong, which is exactly what the harness showed
  at layer 4.
  Its distinguishing feature is **per-layer input embeddings**: beside the ordinary token embedding, a
  second much wider one (`embed_tokens_per_layer`, 262144 × 8960 = 35 layers × 256) gives every layer
  its own slice, gated into the residual after the feed-forward. Normalization is Gemma's `x · (1 + w)`
  rather than `x · w`, so a Gemma checkpoint in a plain RMSNorm produces near-zero activations and
  looks like a broken model instead of a convention mismatch. Logits are soft-capped through `tanh`.
  Two things the config does not say, both read from the checkpoint. A full-attention layer runs
  `global_head_dim` 512 where a sliding one runs `head_dim` 256, so seven of E2B's 35 layers have
  doubled attention widths — using `head_dim` throughout mismatched 42 tensors. And the layers that
  share keys and values run a doubled feed-forward: E2B's first fifteen are 6144 wide and its last
  twenty — exactly `num_kv_shared_layers` — are 12288, which no config field states. Both were found by
  the structural check rather than by reading, which is the argument for running it before trusting a
  port.
  Scope: the text decoder. The release is tri-modal, carrying a vision tower (659 tensors) and an audio
  Conformer (752); a test names them so they are known rather than overlooked. The configuration guard
  accepts `gemma4_text` and `gemma4` and rejects everything else: `gemma4_unified_text` (the 12B) is a
  Different decoder architecture (`Gemma4Unified*` classes), so it is refused rather than loaded into
  this stack and made to produce fluent nonsense. The 26B-A4B mixture (`enable_moe_block`) is
  implemented — see the mixture entry below; the dense sizes carry the expert fields nulled and set
  the flag false, so the flag distinguishes them.
  The Gemma 4 mixture of experts (`NFKGemmaRouter` / `NFKGemmaExperts`, the 26B-A4B family) runs a
  routed branch beside every layer's dense feed-forward and sums the two — not a dense-FFN swap. The
  block computes `post_ff_norm(post_ff_norm_1(mlp) + post_ff_norm_2(experts(pre_ff_norm_2(residual))))`,
  where the router reads the pre-feed-forward `residual` (not the normed copy) and the experts read a
  separately-normed copy of it. The router is a scale-free RMS norm, a learned per-channel `scale`
  times `hidden^-0.5`, a projection to the experts, a softmax, the top-k, a renormalization, and a
  learned `per_expert_scale` on the kept weights; the experts are a fused `gate_up_proj` `[E, 2·inter,
  hidden]` and a `down_proj` `[E, hidden, inter]` dispatched through `gatherMM`, and they apply the
  routing weights themselves, so the block sums rather than re-weights. The reference runs transformers'
  default `grouped_mm` experts implementation, which sums the weighted outputs in float32 in top-k order and
  rounds once (`NFKReferenceRounding.groupedCombined`); the router keeps its experts in that order.
  Reference parity against transformers' own `Gemma4ForCausalLM` at a tiny two-layer configuration
  (`run_reference.py gemma4_moe`, `IK_PARITY_GEMMA4_MOE`, the gemma oracle): every hidden state exact
  layer by layer, logit cosine 0.9999999999996, on the first numeric run after the geometry was
  corrected. **Two geometry facts were load-bearing, both invisible on the E-series:** the per-layer
  input embedding is a fixed 262144 rows (`vocab_size_per_layer_input`), not the token vocabulary — the
  two coincide on the E-series because its token vocabulary is 262144, so the net had been reading the
  token vocabulary and it only mattered at a tiny test; and a full-attention layer runs a fixed 512-wide
  head (its own `head_dim`) where the sliding layers run theirs, so setting the global head width to the
  sliding one crashed the full layer's projection reshape. The mixture is read from `config.json`
  through `NFKMLXGemmaLanguage.configuration(fromHuggingFace:)` (the same entry the dense sizes use),
  which turns on the routed branch from `enable_moe_block`. The Gemma 4 decoders run through
  `NFKMLXGemmaBackend` (`NFKMLXGemmaLanguage.backend(directoryURL:)` / `@objc
  gemmaBackendWithDirectoryURL:error:`), which reads a release directory and dispatches on its config's
  model type; internally it builds through `configuration(fromHuggingFace:)` plus `makeNet` /
  `loadWeights` (the path the parity tests use). See the `NFKMLXGemmaBackend` entry below.
  **Three further release-only behaviors were invisible on the E-series, and all three reached the
  sizes that use them unimplemented.** A release that sets `attention_k_eq_v` (the 31B, the 26B-A4B,
  and the 12B unified) drops `v_proj` on its FULL-attention layers and takes the value from the key
  PROJECTION, read before the key norm and before the rotary. The same releases run
  `num_global_key_value_heads` on those layers in place of `num_key_value_heads`. All three set
  `hidden_size_per_layer_input` to 0 and carry none of the per-layer input tensors, so
  `embed_tokens_per_layer`, `per_layer_model_projection`, `per_layer_projection_norm` and each block's
  gate, projection and norm are built only when `hasPerLayerInput`. Both readers dropped the two
  fields, the dense `configuration(fromHuggingFace:)` and `unifiedConfiguration(fromHuggingFace:)`
  alike, and `NFKGemmaAttention` built both projections at one head count for every layer, so the
  26B-A4B and the 12B could not have loaded their released weights at all: a full-attention layer came
  out 8192 wide where the 31B's checkpoint carries 2048, and ten `v_proj` tensors were demanded that no
  release contains. It survived because the two sizes that set the flag are measured at random-tiny
  only, where the oracle takes the port's own parameters and cannot disagree, while the two measured on
  released weights (E2B, E4B) are the ones that leave the flag off. Measured at `run_reference.py
  gemma4_shared_kv` (`IK_PARITY_GEMMA4_SHARED_KV`, the gemma oracle), whose tiny configuration sets the
  flag and sets the two key-value head counts apart (2 sliding, 1 full): logit cosine
  0.9999999999999719, every hidden state matching, with the E2B, E4B, mixture and unified numbers
  byte-identical afterwards. `NFKMLXReleasedSizesTests.testGemma4LargerSizesMatchTheReleasedShapes`
  holds all three sizes against their released inventories, the check whose absence let this stand.
- `NFKMLXGemma4UnifiedNet` (`NFKMLXGemma4Unified.swift`) — the **12B `gemma4_unified_text` decoder**, a
  Different architecture from the E-series: no per-layer input embeddings and no mixture, only the
  sandwich block with a per-layer scalar. Its attention is the same one the E-series runs — learned
  query/key norms, a scale-free value norm, attention at scale 1, per-layer head widths (a full layer
  runs 512), and the proportional rotary on the full layers — so `NFKGemmaAttention` and
  `NFKGemmaFeedForward` are reused directly and only the block and model are new (this is why the port
  matched on the first numeric run rather than after a hunt). `NFKMLXGemmaLanguage.unifiedConfiguration(fromHuggingFace:)`
  reads a `gemma4_unified_text` config (rejecting the E-series and everything else); `makeUnifiedNet` /
  `loadUnifiedWeights`. Embeddings scale by `√hidden`, logits are tied, no softcap. Reference parity
  against transformers' own `Gemma4UnifiedForCausalLM` at a tiny sliding/sliding/full configuration
  (`run_reference.py gemma4_unified`, `IK_PARITY_GEMMA4_UNIFIED`, the gemma oracle): every layer exact
  (cosine 1.0000000000), logit cosine 0.9999999999995, on the first run.
- `NFKMLXGemma4VisionNet` (`NFKMLXGemma4Vision.swift`) — the Gemma 4 vision encoder, the image
  tower of the tri-modal release. It embeds flattened patches through one linear projection, adds a
  learned 2-D position embedding (an x-table and a y-table summed per patch, padding zeroed), and runs
  the sandwich block bidirectionally. The attention keeps the learned query/key norms, the scale-free
  value norm, and scale 1, and applies a **2-D rope** beside the learned position embedding — the head
  is split per spatial axis (`headDim/2` channels each) and each half is rotated (rotate-half) by its
  coordinate at rope base **100**. The rope was missing at first and the tiny random-weight test could
  not see it — at `head_dim` 8 with small positions it moved the tiny encoder by 2e-8 (0.9999999850,
  which read as ordinary imprecision), but on the released weights (`head_dim` 64, 16 layers) it
  compounded to a cosine of 0.77; the real-weight test is what caught it. The projections are
  `Gemma4ClippableLinear` (`NFKGemmaClippableLinear`) — a bias-free linear under a `.linear` key with
  optional input/output clamps. The release trains them with finite clamp bounds (`use_clipped_linears`,
  a quantization-aware-training artifact — ±12, ±2.4, …), which are load-bearing at inference; the tiny
  oracle used `use_clipped_linears=False`, so this too only surfaced on real weights. Both fixes are
  Measured load-bearing on the released weights (`testGemma4VisionRopeAndClampsAreLoadBearingOnTheReleasedWeights`):
  running the real encoder with an identity rope (cos 1, sin 0) drops it to 0.768, and with no clamp
  bounds to 0.837, against the 0.9999999999898 the pair reaches — each isolated by leaving the other in
  place. `makeVisionNet` /
  config `NFKMLXGemma4VisionConfiguration` (`ropeTheta`, `useClippedLinears`). Reference parity at a
  tiny configuration (`run_reference.py gemma4_vision`, `IK_PARITY_GEMMA4_VISION`, encoder 0.9999999999)
  And on the released E2B weights (`gemma4_vision_real`, `IK_PARITY_GEMMA4_VISION_REAL`: encoder
  0.9999999999898, pooled 0.9999999999975, projected 0.9999999999948 — the vision tower, pooler, and
  embedder loaded selectively from the tri-modal checkpoint). The pooler is implemented too
  (`softTokens(_:positionIds:)`): a position-based average pool that folds the patches falling into each
  `k × k` grid cell (with `k` read from the input patch count over the output token count) and scales by
  `√hidden`, producing the soft tokens a language model reads. The optional standardization is
  implemented too: `standardize` creates `std_bias`/`std_scale` (`@ParameterInfo` optionals, absent by
  default) and applies `(pooled − std_bias) · std_scale` after the pooler, as `Gemma4VisionModel` does. No
  released Gemma 4 enables it (E2B and E4B both `standardize: false`), so the `.tiny` configuration and
  the `gemma4_vision` oracle set it on to exercise the path (pooled cosine 0.99999999999999). The image
  processor is `NFKMLXGemma4ImageProcessor` below.
  **Padding (2026-12-05).** The processor pads every image that does not fill its budget with zero patches
  at `(-1, -1)`, and the reference treats them twice: `Gemma4VisionEncoder` masks them out of every patch's
  attention (`attention_mask=~padding_positions`), and `Gemma4VisionPooler` zeroes them before the pooler
  clamps them into cell 0. The tower did neither until 2026-12-05, and no measurement saw it: both
  real-weight oracles feed an exact 6×6 grid. Measured on the released E2B weights over 36 real patches and
  9 padding ones (`gemma4_vision_padded_real`, `IK_PARITY_GEMMA4_VISION_PADDED_REAL`,
  `testGemma4VisionPathOverAPaddedInputOnTheReleasedWeights`): without the mask and the zeroing the encoder
  read 0.714, the pooled soft tokens 0.794, and the projection 0.746; with them 0.99999999996,
  0.99999999999, and 0.99999999997. Every real image short of its budget took the wrong path, which is
  nearly every image (a 1024 × 768 picture at 280 tokens fills 2394 of 2520 patches). `paddingMask`
  returns nil for an unpadded input, so the unpadded figures above are unchanged to the last digit.
- `NFKMLXGemma4AudioNet` (`NFKMLXGemma4Audio.swift`) — the Gemma 4 audio Conformer, the most complex
  tower. A **2-D convolutional subsampler** (two stride-2 3×3 convolutions, a channel LayerNorm with no
  bias, a ReLU, then a linear projection of the flattened frequency-and-channel features — the frequency
  dim is tied to `subsampling_conv_channels[0]`) feeds **Conformer layers**: a macaron feed-forward, a
  **blocked relative-position attention**, a **light depthwise convolution**, a second macaron
  feed-forward, and sandwich norms, then an output projection. Built in two isolated phases, each at
  parity against transformers' own `Gemma4AudioModel` (`run_reference.py gemma4_audio`,
  `IK_PARITY_GEMMA4_AUDIO`): the subsampler (`makeAudioSubSample`, cosine 0.9999999999999845) and the
  Conformer fed the reference's post-subsample hidden, position encoding, and mask (`conformer(...)`,
  cosine 0.9999999999999974, the blocked-attention seam alone 0.9999999999999688).
  **The blocked attention is a Transformer-XL relative-position attention:** queries group into
  non-overlapping blocks of `chunk_size`, each block attends over a `contextSize = chunk + (left-1) +
  right` window extracted by a padded gather (MLX has no `unfold`), the content score adds a
  relative-position score built from `relative_k_proj` and reshaped through the appendix-B `relativeShift`
  (pad, reshape, drop, reshape), the logits are `tanh`-softcapped, the mask fills the invalid positions,
  and the queries carry a per-dimension **softplus** scale beside `q_scale`/`k_scale`. The light conv is
  a GLU, a **causal** depthwise convolution (left-padded so a frame sees no future), and a pointwise
  projection. The convolution kernels load transposed from PyTorch's `[out,in,kH,kW]` / `[ch,1,k]` to
  MLX's layouts. **The parity trap was in the oracle, not the port:** the shared `_randomized` helper
  perturbs the clippable-linear clamp buffers (`input_min`/`max`), which the released model ships at
  ±inf (identity) — leaving them randomized clamped the reference's activations aggressively and the
  first feed-forward scored 0.35; resetting them to ±inf in the oracle (the port models no clamp)
  restored parity. The full tower runs end to end (`callAsFunction(_ features:)`): it subsamples,
  builds its own sliding-window blocked mask (`blockedMask`), and runs the Conformer — reference parity
  against `Gemma4AudioModel` from the mel features (cosine 0.999999999999996). The mask construction was
  the one off-by-one: the window function admits `dist ∈ [0, leftWindow)` (strict), so a valid past
  distance is `< maxPast`, not `≤ maxPast` — the inclusive form scored 0.9987. Reference parity on the
  released E2B weights too (`gemma4_audio_real`, `IK_PARITY_GEMMA4_AUDIO_REAL`: encoded
  0.9999999999995, projected 0.9999999999994 — the audio tower and its embedder loaded from the tri-modal
  checkpoint, with the finite `use_clipped_linears` clamps that the tiny oracle left at ±inf). The audio
  configuration gained `useClippedLinears`, threaded to every projection, the same as the vision tower.
- `NFKMLXGemmaBackend` (`NFKMLXGemmaBackend.swift`) — the **text-generation backend** for the Gemma 4
  decoders, so a consumer runs them through the InferKit contract. `NFKMLXGemmaLanguage.backend(directoryURL:)`
  / `@objc gemmaBackendWithDirectoryURL:error:` reads a release's `config.json` and dispatches on its
  model type: the E-series and the 26B-A4B mixture through `configuration(fromHuggingFace:)` + `makeNet`,
  the 12B through `unifiedConfiguration` + `makeUnifiedNet`. **Cached decode (2026-11-17):** generation
  runs through an `NFKMLXGemma3Cache` (Gemma 3's: the full layers' keys and values whole, the sliding
  layers' bounded to the window), prefilled in passes by `NFKGemmaCachedGeneration` (at most 2048 positions,
  halved past a 1 GiB score budget) and then one token a pass. `NFKGemmaAttention` rotates at the cache's
  offset (all three rotaries take it), a non-shared layer writes its rows, and a layer of the shared tail
  reads its donor's, retained history included; a cached pass takes the kind's mask from
  `NFKMLXGemma3Masks`, and the uncached path keeps its own window mask, so every prefill-only parity
  record is untouched. The 12B unified net takes the same cache. Measured on tiny nets with a six-wide
  window, the shared tail, the mixture, and the unified net, every cached position within 1e-4 of the full
  pass; the released E2B in the conversation parity below (the cached decode of a whole prompt 0.99999999999869).
  **Conversations (2026-11-17):** `NFKMLXGemma4Conversation` per conversation through
  `NFKMLXConversationKeeper` (key, else the unnamed conversation the prompt resumes furthest into; memory
  budget; spill). The sliding layers keep only their window, so the conversation snapshots their rows
  (`exportedArrays`, copied) at the prompt's last `<|turn>` marker, at the prompt's end, and every 4096
  positions, keeping four. `resume(for:)` continues the live cache, else rolls back where the window
  still reaches (`NFKMLXGemma3Cache.canRollback(by:kinds:)` over the layers before the shared tail, which
  store nothing), else rolls the full layers back to the newest snapshot inside the shared prefix and
  restores the sliding rows from it. Gemma 4's template drops an earlier turn's thinking, so a follow-up
  parts at the last generation prompt: a reply shorter than the window rolls back, a longer one resumes
  from that snapshot. The multimodal backend (`NFKMLXGemma4MultimodalBackend`, 2026-11-17) keeps
  `NFKMLXGemma4Conversation`s too, each image's and the clip's placeholder positions keyed by digests. A prepared
  image (`NFKMLXGemma4ConditionalGeneration.preparedImage`) states its soft-token count before the tower runs
  (the pooled cells a patch reaches, over patches / kernel²), so a kept image is not encoded again; a clip's
  count comes from its tower, which runs. The fused prefill is causal, so a resume inside a span takes that
  medium's soft tokens from the first position it holds; for several images
  (`NFKMLXGemma4MultimodalBackend.softTokens(of:after:tower:)`) the tower runs from the image holding the
  first position not held.
  **Several images and the token budget (2026-12-05).** The backend reads `NFKInputImage` then
  `NFKInputImages`; each image opens the user turn its message's `NFKMessageMetadataKey` `imageCount` names
  (`NFKMLXVisionPrompt.imageCounts`, the rule the other vision chats keep), or the first user turn where no
  message names one, and the clip follows the first user turn's text, where the Gemma 4 and MedGemma 2 cards
  place audio (until 2026-12-05 it followed the images). The release's chat template writes
  one `<|image|>` per image part with nothing between, and the processor replaces each with
  `<|image>`, its soft tokens, and `<image|>`, so consecutive images abut. `NFKMLXGenerationParameterKey.imageTokenBudget`
  sets each image's `max_soft_tokens` (70, 140, 280, 560, or 1120; another value throws, as the processor
  refuses it); without it the budget is the release's `vision_soft_tokens_per_image` (280 for Gemma 4, 1120
  for MedGemma 2's releases). Measured on the released E2B weights against transformers' own
  `Gemma4Processor` and `Gemma4ForConditionalGeneration` (`gemma4_conditional_budget_real`,
  `IK_PARITY_GEMMA4_CONDITIONAL_BUDGET_REAL`,
  `testTwoGemma4ImagesAtABudgetMatchTheReferenceOnTheReleasedWeights`): two seeded pictures at sizes the
  560 budget leaves unresized (1104 × 1104 and 1296 × 960, 529 and 540 soft tokens, both padded), a
  1090-token prompt; the patches and positions equal the processor's exactly, the token ids equal, the
  logits at the last 16 positions read 0.9999999997 with argmax 16/16, and the backend's cached prefill
  answers the reference's greedy token. The E2B at float32 beside its towers does not fit resident on a
  32 GB machine (19.1 GiB plus the reserve against a 21.2 GiB budget), so the test loads it under
  `.automatic`.
  Parity: `NFKMLXGemma4CacheTests/testTheReleasedDecoderContinuesATurnAsAFullRerunDoes`
  (`IK_PARITY_GEMMA4_CONVERSATION`, oracle mode `gemma4_conversation`, gemma env; the E2B validation release
  carries no chat template, so the oracle renders the turn format the port does): float32 E2B, turn 2 (151
  tokens) resumed at 114, worst logit cosine 0.99999999999857 to transformers' full re-run over 16 steps, the
  greedy tokens equal; the cached decode of the whole prompt measures 0.99999999999869, and the resumed run
  agrees with it to 0.99999999999959. Bars 0.9999999999, a decade under the decoder's measured 0.9999999999994. The tokenizer is `NFKMLXGemmaTokenizer` (the core
  reader cannot produce Gemma's byte-fallback BPE), which gained `decode` and `id(forToken:)`; a raw
  prompt encodes after `<bos>`, and a message list builds Gemma's `<start_of_turn>role\n…<end_of_turn>`
  turns from the special-token IDS rather than encoding the markers as text. A submitted job reports the reply
  through `partialResult` and ends at the next token once cancelled, on the multimodal backend too, whose partial
  answer leaves out the special tokens as its finished one does (`partialReply`). Generation is greedy at
  temperature 0, else temperature-sampled. A raw prompt and a conversation stop on one set: `<eos>`,
  `<end_of_turn>`, Gemma 4's `<turn|>` and `<|tool_response>`, and every id the generation config lists
  (Gemma 4's lists 1, 106, and 50), as the reference's `generate` stops whatever the prompt. Measured end to end
  on the released E2B (`testGemmaBackendGeneratesText`): "The capital of France is" → " Paris." The net
  itself is already at parity layer by layer, so the backend test exercises the tokenizer and the
  generation loop it adds. The networks and tokenizer cross the async job boundary through an
  `@unchecked Sendable` holder, as the core language backend does.
  The dense decoders stream the layers they cannot hold (mlx-companion.md "Streaming"): the E-series and
  the 31B through `NFKMLXGemmaNet.layerStream`, the 12B through `NFKMLXGemma4UnifiedNet.layerStream`,
  planned by `NFKMLXGemmaLanguage.streamedLayers` over the `model.language_model.` subtree. A streamed
  layer that computes keys and values a later layer shares keeps them evaluated before its weights go.
  The 26B-A4B mixture never streams. The text and multimodal backends check the stream after every
  pass, and a failed read fails the request and is cleared for the next. Measured streamed at bf16
  against `run_reference.py dense_layerwise` on the full releases: the 12B with half its layers
  streamed reads prompt logits 0.99975216, argmax 6/6, worst last-position state 0.99929184, and the
  31B with 47 of 60 streamed 0.99942386, 6/6, 0.9992635, each with its 16-token greedy continuation
  token-exact; the E4B streamed computes its held load's values element for element. The reference
  reads the scaled embeddings and the E-series per-layer modules as the release builds them and
  prepends `<bos>`, which Gemma 4's tokenizer leaves to the chat template; without it the 12B
  continues "The capital of France is" with "111.1......".
  **Drafting** (`backend(directoryURL:draftDirectoryURL:precision:residency:draftBits:)`): a drafted
  round runs without the cache, the draft once per proposal over the growing sequence and the release once over the sequence and every proposal, keeping the agreed proposals
  through the language family's `verifyGreedily` / `verifyBySampling` with the request's sampling. The
  draft loads first, held, quantized to `draftBits` with its embeddings, since the E2B's per-layer
  embedding alone is 4.7 GB at bf16; the release is planned against what the draft leaves. The streamed
  31B drafted by the E2B at 4 bits decodes its reference's 16 tokens in 6 passes, 10 of 23 proposals
  kept.
  **EAGLE-3 drafts (2026-12-22)** (`NFKMLXGemma4Eagle3.swift`; RedHatAI/gemma-4-31B-it-speculator.eagle3,
  Apache-2.0, the speculators layout with its own 262144-token `embed_tokens`, a 32000-token draft vocabulary,
  states entering layers 2, 30, and 57 as `eagle_aux_hidden_state_layer_ids` names them):
  - Reached through the same draft factory and its `@objc` peer, and through `NFKModelLoadOptionDraftModel`:
    `NFKMLXEagle3Draft.isRelease(at:)` on the draft directory selects `eagleBackend`. The release is planned
    against the draft's header bytes, the draft loads at its release's precision, and it is refused where the
    decoder's vocabulary, hidden width, or layer count does not fit it, or where the release's decoder is the
    unified one. `defaultDraftTokens` and `releaseDraftTokens` read the release's `speculative_tokens` (3).
  - `NFKMLXGemmaNet.capturedPass(_:cache:capturing:lastPositionOnly:)` returns the logits and the residual
    stream entering the named layers (trace entry k, entry 0 the scaled embeddings), keeping only those
    entries alive through the pass. The prompt prefills in passes bounded as the cached generation bounds
    them; each round verifies `[next] + proposals` in one pass through the cache and rolls the rejected
    positions back over the storing layers. The rounds are the language family's `NFKEagle3Rounds`
    (`mlx-models-language.md`, "EAGLE-3 drafts"), so a greedy run is the decoder's greedy run.
  - The run takes the request's sampling as the release drafter's run does (`NFKMLXStepSampling.generationOptions`,
    the repetition penalty included) and the backend's token observer, so stop sequences and a job's partial
    replies hold on a drafted run. `testAPenalizedGemmaEagleReplyIsThePenalizedPlainOne` and
    `testAGemmaEagleReplyStopsAndStreamsAsThePlainOne` hold both against the plain backend.
  - A looped depth is refused, before the run by the loop-key check and in the rounds by the cache.
  - The draft layer is speculators' Llama layer over Gemma's states. speculators applies no embedding scale
    to the draft's own embedding.
  - Measurement: `run_reference.py eagle3_draft_real` (the draft release alone at float64; token ids from
    Gemma's tokenizer), record `IK_PARITY_EAGLE3_GEMMA4_31B`, release `IK_VAL_GEMMA4_31B_EAGLE3`.
    `testEagle3DraftMatchesTheReferenceOnGemma4_31B`, float32: opening logits 0.999999999997, opening state
    0.999999999995, chained logits 0.999999999976, chained state 0.999999999979, the chained token the reference's.
    `testTheStreamedGemma4_31BDecodesItsReferenceContinuationWithAnEagle3Draft` (the 31B streamed beside the
    held bf16 draft, 3 proposals): the drafted 16 tokens equal the reference's greedy continuation in 5 rounds,
    12 of 15 proposals kept, 532 s with 51 layers streamed, peak 17.4 GB.
  - Training: `NFKMLXEagle3Draft.fineTune` reads an `NFKMLXLanguageNet` target. A Gemma 4 target is out of its
    reach because the Gemma 4 decoder has no public builder (the `NFKMLXGemmaLanguage` ledger row, offline).
  **Thinking (2026-12-08).** `NFKParameterReasoningEffort` is the release's thinking switch on both backends:
  - no key → the template's default, off. Light or `none` → `enable_thinking` false, as the language backend binds it. Any
    other level → true.
  - On, the template opens a system turn with `<|think|>` (before the system message, or alone where the
    conversation has none) and ends the generation prompt at `<|turn>model\n`, so the reply writes
    `<|channel>thought\n`, its thinking, `<channel|>`, and the answer.
  - Off, the 12B, 26B-A4B, and 31B template ends the generation prompt with the empty channel
    `<|channel>thought\n<channel|>`; the E-series template (E2B, E4B, MedGemma 2 E4B; 18,569 bytes against
    18,683) ends it at `<|turn>model\n`. The turns `conversationText` builds without a template write the
    empty channel, so a template-less E-series directory renders the larger sizes' prompt.
  - `NFKMLXReasoningFormat.gemmaChannels` splits the reply through `NFKMLXUsage.split`: the thinking under
    `NFKOutputReasoning`, the answer under `NFKOutputText`, the channel's tokens in the usage. The
    multimodal backend splits before it skips special tokens, since both markers are special
    (`NFKMLXGemma4MultimodalBackend.reply(_:tokenizer:)`).
  - A raw prompt and a `<start_of_turn>` tokenizer refuse an effort, and so does thinking on over a template
    that reads no `enable_thinking`.
  - A tool request passes the switch to the release's template. The assistant turn the backend writes
    carries its thinking, which the template renders back (`reasoning_content`) for turns after the last
    user turn, as the cards require for tool-call turns.
  - The release's history rule holds without code: the template strips an earlier model turn's channel.
  Both templates render the two weight-free fixtures identically under Python's jinja2 and the port's
  renderer (`testTheReleaseTemplatesReadTheThinkingSwitch`). The released-weight measurement is
  `testTheReleasedDecoderThinksAsTheReferenceDoes` (`run_reference.py gemma4_thinking_real`,
  `IK_PARITY_GEMMA4_THINKING`, the gemma oracle, the E-series template named by `IK_GEMMA4_CHAT_TEMPLATE`):
  48 prompt tokens and 300 generated, the channel closing at 287; the greedy tokens 300/300, and the worst
  logit cosine over the 16 recorded steps 0.99999999999822.
- **Tools on the multimodal backend (2026-12-08).** `gemma4-multimodal` renders a tool request through the
  release's template the way `NFKMLXGemmaBackend` does (`NFKGemmaToolRendering`, shared by both
  `conversationText` paths): the media are placed in the messages first, then
  `NFKMLXToolCalling.templateMessages` prepares the exchange and the template writes the declarations. The
  reply to a tool request keeps its special tokens (`reply(_:tokenizer:keepsSpecialTokens:)`), since
  `<|tool_call>` and `<tool_call|>` are special and the `.gemma` call reader needs them; `<|tool_response>`
  joins the stops. `testToolsRenderThroughTheReleaseTemplateBesideTheMedia` pins that the rendering with no
  media equals `NFKMLXToolCalling.toolPrompt`'s, and that an image opens the user turn inside it.
- **Pictures on the 12B, 26B-A4B, and 31B; recordings on the 12B (2026-12-08).** Three pieces, read from
  transformers 5.16.0.dev0 (`modeling_gemma4.py`, `modeling_gemma4_unified.py`, `masking_utils.py`):
  - **Picture attention** (`NFKMLXGemmaMediaAttention`, `NFKMLXGemmaCachedPass.masks`). A release with
    `use_bidirectional_attention: "vision"` lets each run of `<|image|>` (and `<|video|>`) placeholders attend to
    itself in both directions; the `<|image>` and `<image|>` markers around a run, and audio, stay causal. The two model types
    differ, and the port follows each reference forward:
    - `gemma4` (26B-A4B, 31B; `Gemma4Model.forward` → `create_masks_for_vision_model`): the full layers stay
      causal; the sliding layers admit `(causal or same block) and inside the window` → `.slidingBlocks`.
    - `gemma4_unified` (12B; `Gemma4UnifiedModel.forward` passes `block_sequence_ids` to the generic
      `create_masks_for_generate`): full `causal or same block`, sliding `(causal and inside the window) or same
      block` → `.blocks`. Its `ForConditionalGeneration.create_masks_for_generate` builds the `gemma4` form
      instead, but only for a compileable (static) cache; a plain forward and a default `generate` take the
      first. The 280-token default budget keeps a picture inside the 1024 window, where the two sliding forms
      agree; a 1120-token picture does not.
    - The E-series reads null and stays causal. `"all"` (the bidirectional encoder's setting) is refused.
  - **One pass per picture.** A cached prefill builds its masks from the keys its pass holds, so a picture split
    across two passes would lose its later tokens for its earlier rows. `prefill(_:embeddings:blocks:...)` ends a
    pass at a block's first position or extends it past the block's last
    (`NFKMLXGemmaCachedPass.boundary`), skips a snapshot stop inside a block, and a conversation resumes at a
    block's first position (`NFKMLXGemma4Conversation.resume(for:aligned:)`). The no-cache window mask moved
    from the attention into `masks`, so every mask is built in one place.
  - **The 12B's media path** (`NFKMLXGemma4UnifiedMedia.swift`). No tower:
    - Picture: `NFKMLXGemma4ImageProcessor(patchSize: 48, poolingKernelSize: 1)` reproduces the release's 16-pixel
      patchify plus 3×3 `patches_merge` exactly (a 48 × 48 block flattened row, column, channel; positions in
      48-pixel units; same resize rule). `model.vision_embedder`: `patch_ln1` (LayerNorm 6912, eps 1e-5, the
      PyTorch default), `patch_dense` (6912 → 3840 with bias), `patch_ln2`, plus `pos_embedding[x, 0] +
      pos_embedding[y, 1]` from a `[1120, 2, 3840]` table, then `pos_norm`; then `embed_vision`'s scale-free RMS
      norm and projection. The padding rows are dropped before the embedder (every op is per block).
    - Recording: the raw 16 kHz waveform in 640-sample frames, the last zero-padded, no mel and no amplitude
      normalization, through `embed_audio`'s RMS norm and 640 → 3840 projection: 25 soft tokens a second.
    - The placeholders embed as the pad id and are overwritten, so the `sqrt(hidden)` scale never reaches a soft
      token, as on the E-series.
  - Measurement: `run_reference.py gemma4_media_real` on the six-layer cuts at float32 (the cuts keep every
    media tensor; `IK_GEMMA4_PROCESSOR` names the full release whose `processor_config.json` builds the
    processor, the 31B's for the 26B-A4B, whose configuration is the same), records
    `IK_PARITY_GEMMA4_{12B,26B,31B}_MEDIA`, tests `testTheGemma4TwelveBAnswersAPictureAndAClipAsTheReferenceDoes`,
    `testTheGemma4MixtureAnswersAPictureAsTheReferenceDoes`, `testTheGemma4ThirtyOneBAnswersAPictureAsTheReferenceDoes`:
    the patches and positions exactly, the attention blocks against the reference's `mm_token_type_ids`, the
    soft tokens, the final hidden state at every position, the last 16 logits, the argmax before the soft cap,
    and the reply teacher-forced through the cache.
    - The cuts' logits reach the release's soft cap of 30, where the reference's own top logit is an exact float32
      tie at 78 of the 80 compared positions of the five records (4 to 1179 tokens at 30.0). The argmax is taken
      from the tied projection of each side's final hidden state before the cap (`uncappedLogits`), where the
      reference's top two stand at least 0.43 apart.
    - The oracle records the final hidden state at each of its 8 greedy tokens from one pass over the prompt and
      the reply (`reply_hidden`). The test fills the cache as the backend does and steps each reply token through
      it (`normalized(_:cache:)`).
    - Measured: 12B picture and clip, picture soft tokens 0.9999999999998, clip soft tokens 1.0, worst hidden row
      0.99999999996, logits 0.99999999998, argmax 16/16, cached reply worst row 0.99999999998, reply argmax 8/8
      (330 tokens); 26B-A4B, picture 0.99999999999, worst hidden row 0.9999988 (the routed mixture), logits
      0.99999999997, argmax 16/16, reply 0.999999999998, 8/8 (275 tokens); 31B, picture 0.99999999999, worst
      hidden row 0.9999999997, logits 0.999999999998, argmax 16/16, reply 0.99999999998, 8/8 (275 tokens);
      MedGemma 2 26B-A4B (`IK_VAL_MEDGEMMA2_26B_CUT6`, the release's processor at its 1120-token budget, so the
      oracle's picture is 1536 × 1632 and patches to 1088 soft tokens), picture 0.99999999998, worst hidden row
      0.9999999974, logits 0.99999999993, argmax 16/16 (smallest reference gap 0.29), reply 0.9999999998, 8/8
      (1107 tokens).
    The 12B cut's `tokenizer.json` differs from the full release's in its `model` section (the release changed
    after the cut); both sides read the cut's.
- **Video (2026-12-08)** (`NFKMLXGemma4Video.swift`), from `video_processing_gemma4.py`,
  `video_processing_gemma4_unified.py`, `processing_gemma4*.py` `replace_video_token`, and `video_utils.py`:
  - Sampling: `torch.arange(0, total, total / num_frames).int()` with `num_frames` 32 on every release
    (`floor(i · total / 32)`; a step of `total / 32` is exact in binary, so the integer form matches). The
    reference refuses a video shorter than 32 frames; the port reads every frame of one.
    `NFKParameterVideoFrameCount` overrides the count. The file is read twice: a pass without decoding counts
    the frames, a decoding pass keeps the selected ones (`NFKMLXGemma4Video.frames(of:select:)`).
  - Each frame is a picture at `max_soft_tokens` 70 through the release's vision path, the 12B's block embedder
    included. The one numeric difference from a picture: the video processor normalizes with mean 0 and std 1,
    which the fused backend turns into `x / 255`, where the image processor multiplies by `1/255`; 126 of the
    256 byte values differ by one ulp (`NFKMLXGemma4ImageProcessor.dividesBytes`).
  - Prompt: each frame is `MM:SS <|image>` + one `<|video|>` (258884) per soft token + `<image|>`, frames joined
    by one space, placed in the first user turn after its pictures. A timestamp is `index / fps` floored
    (`int(s // 60):02d:int(s % 60):02d`); fps is the video's (the reference reads torchcodec's
    `average_fps`, the port AVFoundation's `nominalFrameRate`), 24 where it states none.
  - Each frame's run is one attention block under `use_bidirectional_attention: "vision"`, as a picture's is.
  - Measurement: `run_reference.py gemma4_video_real` (40 seeded 384 × 384 frames at a stated 4 fps, which a
    70 budget leaves unresized), records `IK_PARITY_GEMMA4_{12B,31B}_VIDEO`, tests
    `testTheGemma4TwelveBAnswersAVideoAsTheReferenceDoes` and `testTheGemma4ThirtyOneBAnswersAVideoAsTheReferenceDoes`.
    The tests start from the sampled frames, so the H.264 decode is outside the comparison;
    `testAVideoFileBecomesAReply` covers the file path. The argmax and the reply are measured as the pictures'
    are. Measured over 2352 tokens: 12B, frame soft tokens 0.9999999999995, worst hidden row 0.9999999982,
    logits 0.99999999994, argmax 16/16, cached reply worst row 0.99999998, reply argmax 8/8; 31B, frames
    0.99999999999, worst hidden row 0.999999999, logits 0.99999999994, argmax 16/16, reply 0.9999999988, 8/8.
- **Picture and recording probes (2026-12-08)** (`NFKMLXGemma4Probe.swift`): the shared `NFKMLXEmbeddingProbe`
  over the mean of a picture's or a recording's soft tokens (the decoder-width rows the decoder reads),
  L2-normalized. `imageEmbeddings(for:)` and `audioEmbeddings(for:)` cache a training set;
  `imageProbeBackend` and `audioProbeBackend` (and their `…ProbeURL:labels:error:` Objective-C forms) answer
  `NFKInputImage` and `NFKInputAudio` with `NFKOutputClassifications`. The synchronous
  `gemmaMultimodalBackend` factories return `NFKMLXGemma4MultimodalBackend`, so a caller reaches these without
  a cast. The probe builds the whole multimodal backend, decoder included, since the towers load with it.
  Tests: `NFKMLXGemma4MultimodalBackendTests.testAPictureProbe…` and `testARecordingProbe…`.
- **The MTP drafters (2026-12-08)** (`NFKMLXGemma4Assistant.swift`; `google/gemma-4-{E2B,E4B,12B,26B-A4B,31B}-it-assistant`,
  `Gemma4AssistantForCausalLM` / `Gemma4UnifiedAssistantForCausalLM`), from `modeling_gemma4_assistant.py` and
  `candidate_generator.py` `SinglePositionMultiTokenCandidateGenerator`:
  - Reached through the existing draft factory: `backend(directoryURL:draftDirectoryURL:...)` (and its `@objc`
    peer) builds the drafter when the draft directory's `model_type` is `gemma4_assistant` or
    `gemma4_unified_assistant`, and refuses a drafter whose `backbone_hidden_size` or vocabulary differs from the
    release's. `NFKMLXGenerationParameterKey.draftTokens` defaults to the backend's `defaultDraftTokens`, 3 for
    a release drafter; `releaseDraftTokens` reads the drafter's `num_assistant_tokens` (6).
  - A step: `pre_projection(cat(target.embed(token), hidden))`, four query-only layers (no `k_proj`/`v_proj`; every
    layer is key-value shared, `num_kv_shared_layers` = 4) at the newest token's position, the final norm, then the
    tied token table or, on the E2B and E4B, the centroid head (top 32 of 2048 centroids, 4096 tokens scored, the
    rest filled with the least score − 1), and `post_projection` for the next step's hidden state. No logit soft cap.
  - It reads the target's post-norm hidden state and the keys and values of the last non-shared layer of each kind
    (E2B 13/14, E4B 22/23, 12B 46/47, 26B-A4B 28/29, 31B 58/59), which `assistedPass` returns from the same loop
    the shared tail reads them in. The full layer sees every key given; the sliding layer the last
    `sliding_window` + 1.
  - Rounds follow the reference, quirks included: drafts are greedy even when sampling; the first round after
    the prompt reads the hidden state at position 0 (`n_last_matches` is 0 after the prompt pass); a round's keys
    and values are cut as the reference's caches return them (the full layer's to the sequence's length, which
    after a partial rejection keeps the rejected draft at the newest position; the sliding layer's from
    `window` − 1 before the last pass's new positions, uncut past the sequence). Sampled verification uses the
    reference's ratio against the drafter's raw softmax (`verifyBySampling`), which is not exactly lossless;
    greedy is exact.
  - The target verifies through its cache (`assistedPass(_:cache:)`): the prompt prefills it, and each round's pass
    appends the newest token and the proposals, after which the rejected proposals roll back over the layers that
    store rows (the shared tail stores none). The rollback always succeeds: a sliding layer trims to `sliding_window`
    − 1 rows before a pass appends, so it holds every row a rejection removes. The keys and values the next round
    reads are the two layers' cached rows after the pass, before the rollback, which are the reference's cuts: the
    full layer's from the first position, the sliding layer's from `sliding_window` − 1 before the pass's first new
    position (`testACachedRoundReadsWhatAWholePassComputes` holds them to a whole-sequence pass across a rollback).
  - A round's drafter steps evaluate together, with one read of the proposals per round; the proposals after a
    drafted stop token are dropped. A repetition penalty applies to the target's rows, each over the proposals
    before it, and leaves the drafter's own rows raw.
  - The drafter is held at the release's `precision` whatever `draftBits` asks. It holds 79 million parameters
    (157 MB at bfloat16), and 4 bits lowers the E2B drafter's kept proposals on the story prompt below from
    53 of 431 (12%) to 11 of 675 (1.6%), at 0.45× plain.
  - Speed (`testTheReleasedDrafterDecodesThePlainReplyThroughTheCache`, E2B and its drafter at float32, 128 greedy
    tokens after a warm-up, the drafted reply equal to the plain one at every length), drafted rate against plain
    by proposals a round:

    | A round | Code (plain 10.48 tokens a second) | Story (plain 9.33) |
    |---|---|---|
    | 1 | 1.29× (55 of 72 kept) | 1.15× (38 of 88) |
    | 2 | 1.63× (70 of 112) | 1.34× (51 of 150) |
    | 3 | 1.80× (81 of 136) | 1.23× (52 of 221) |
    | 4 | 1.78× (84 of 172) | 1.15× (53 of 290) |
    | 6, the release's | 1.91× (91 of 212) | 1.05× (53 of 431); 0.94× in an earlier run |

    A second run (the landing gate, plain 10.33 and 7.99 tokens a second) measured code 1.26×, 1.53×, 1.76×,
    1.70×, 1.71× and story 1.26×, 1.48×, 1.34×, 1.30×, 1.17× at 1, 2, 3, 4, 6 a round. On code, 3 to 6 a round
    lie within run-to-run noise of each other (3: 1.80× and 1.76×; 6: 1.91× and 1.71×). On the story, 3 a round
    beats 6 in both runs (1.23× and 1.34× against 1.05× and 1.17×), and kept proposals stop rising past 3 a
    round. The backend's `defaultDraftTokens` is therefore 3 for a release drafter; a caller
    sets it to `releaseDraftTokens` for the release's 6, or sets `draftTokens` per request.
  - Measurement: `run_reference.py gemma4_assistant_real` (E2B with its drafter, 32 greedy tokens, recording each
    round's proposals and the second round's drafter call), record `IK_PARITY_GEMMA4_ASSISTANT`, test
    `NFKMLXGemma4AssistantTests.testTheReleasedDrafterProposesAsTheReferenceDoes`: the drafter's step on the
    reference's inputs, logits 0.9999998 and hidden state 1.0 (float32 cosines); the target's hidden state the
    second round reads 0.9999999, its embedding of the round's newest token (the first round's correction) 1.0,
    the keys and values 1.0; 18/18 rounds propose the reference's tokens, 13 of 90 accepted. The drafter is not a model of
    its own: it has no registry name, catalog entry, or family judge, since it runs only beside its release. It is
    not trainable here (the reference ships no training code).
- **Looped depth (2026-12-15)** (`NFKMLXLoopedDepth`, `Docs/agent-reference/looped-depth.md`): `NFKMLXGemmaNet` and
  `NFKMLXGemma4UnifiedNet` take `setLoopedDepth(_:)`, and their layer loops run through the shared schedule
  (`NFKMLXGemmaConfiguration.stack(_:depth:_:)`).
  - The core starts and ends on whole periods of `layer_types` (`layerPatternPeriod`: E2B 5, 12B 6) and ends by
    `firstSharedLayer` (E2B 15, E4B 24), so the shared tail reads the donors the core's last pass writes.
  - Each layer reads its own per-layer input slice on every pass. The masks are built once a pass from the
    offset, which every slot shares.
  - `NFKMLXGemma3Cache` holds a slot for each of `slotLayers`. Rollback takes each slot's kind, nil for a
    shared-tail slot (`storingSlotKinds(_:)`), since under per-loop caching those slots sit between the stack's
    and the later passes'. A last-loop pass that keeps nothing attends through `peek(slot:keys:values:)`.
  - `NFKMLXGemma4Conversation` takes the depth; its options signature appends `NFKMLXLoopedDepth.signature`, and a
    stock signature keeps its form.
  - Both nets read the run's depth (`NFKMLXLoopRun.active(over:)`) over the one set on them. `NFKMLXGemmaBackend`
    and `NFKMLXGemma4MultimodalBackend` resolve each request's loop keys
    (`NFKGemmaCachedGeneration.loopedDepth(for:)`: `NFKMLXLoopedDepth.resolved(parameters:model:)`, then the
    configuration's check) and run inside `NFKMLXLoopRun.$depth`. A cached text backend and the multimodal
    backend list `NFKMLXLoopedDepth.parameterKeys` in `supportedParameterKeys`; an uncached text backend refuses
    a looped request and lists none. Gemma 4 has no looped core of its own, so `loopCore` is required for more
    than one pass and the catalog carries no loop option. A kept conversation
    computed at another depth starts over, in memory and from the spill directory, and the conversation budget
    counts each pass's slots.
  - A drafter refuses a looped decoder: it was trained beside the stock stack. The text backend refuses a drafted
    request with loop keys before the run, unless it sets `draftTokens` to 0.
  - One pass is the stock stack bit for bit. Per-loop caching matches the uncached looped pass over the whole
    sequence at any chunking and across a rollback (1e-4), and a last-loop prefill from an empty cache matches it
    in one pass (`NFKMLXGemma4LoopedDepthTests`). A request's loop keys run the depth `setLoopedDepth(_:)` sets,
    and a core off the pattern, into the shared tail, or missing is refused. No Gemma 4 release is trained looped and no bridge is
    published, so more than one pass is unmeasured against any reference and runs only where a caller sets it.
- `NFKMLXGemma4ImageProcessor` (`NFKMLXGemma4ImageProcessor.swift`) — the vision **image processor**:
  a `CGImage` to the flattened patches and `(x, y)` positions the tower reads. It resizes preserving
  aspect ratio to fit a patch budget (both sides a multiple of `poolingKernelSize · patchSize`),
  rescales to `0 … 1` by multiplying by the float32 reciprocal of 255 (the processor's `rescale_factor`;
  dividing by 255 rounds 126 of the 256 byte values one step apart), splits into patches flattened
  `(row, column, channel)`, and pads to the budget with `(-1, -1)` positions. `budgeted(_:)` sets the
  budget per request from `supportedSoftTokenBudgets`; the resized sizes at all five budgets equal
  `get_aspect_ratio_preserving_size`'s (`testEveryBudgetResizesAsTheReleasedProcessorDoes`). The resize is CoreGraphics, not the reference's torchvision bicubic, so the
  patch pixels are a documented approximation (as SmolVLM's are); the resized dimensions, the patch
  layout, and the position ids are the reference's exactly, checked by `testGemma4ImageProcessorLayout`.
  An image with alpha has it dropped and its stored color kept (`NFKMLXImageBridge.droppingAlpha`), as
  the reference's `convert_to_rgb` converts it.
- `NFKMLXGemma4AudioFeatureExtractor` (`NFKMLXGemma4AudioFeatureExtractor.swift`) — the audio **mel front
  end**: raw 16 kHz audio to the log-mel features `[frames, 128]` the subsampler reads. Semicausal
  framing (prepend `frameLength / 2` zeros, unfold `frameLength + 1` and drop the last sample), a
  periodic Hann window, the magnitude (not power) of a 512-point real FFT, a 128-band HTK triangular mel
  filterbank (`log10`-mel, `norm=None`, distinct from the Slaney bank the Whisper front end uses), and
  `log(mel + 1e-3)`. Reference parity against transformers' own `Gemma4AudioFeatureExtractor`
  (`run_reference.py gemma4_mel`, cosine 0.9999999999928). It reads the first 480,000 samples
  (30 seconds), the extractor's `max_length` with truncation.
- `NFKMLXGemma4MultimodalEmbedder` / `NFKMLXGemma4Fusion` (`NFKMLXGemma4Fusion.swift`) — the **multimodal
  fusion**. The embedder projects a tower's soft tokens into the decoder's space (a scale-free RMS norm,
  then a bias-free linear to the text hidden size) at reference parity against
  `Gemma4MultimodalEmbedder` (`run_reference.py gemma4_embedder`, cosine 0.9999999999999927); `fuse`
  replaces the text embeddings at the placeholder positions with the projected soft tokens in order, the
  same `where`-over-a-gathered-index splice the SmolVLM fusion uses. The whole chain end to end
  (image/audio to an answer) additionally needs the released TRI-MODAL weights — the towers, the
  embedders, and the E-series decoder together — which the text-only E2B release does not carry, so the
  components are each verified at parity rather than the full run.
- `NFKMLXGemma4ConditionalGeneration` (`NFKMLXGemma4Fusion.swift`) — the full tri-modal chain wired end
  to end: an image and/or a waveform and a placeholder-carrying token sequence in, a generated
  continuation out. It runs the image through the processor and the vision tower to soft tokens (and the
  waveform through the mel front end and the audio tower), projects each through its embedder, splices
  them at the placeholder positions with `fusedEmbeddings`, prefills the E-series decoder's cache with the
  fused embeddings, and decodes each new token through it. The decoder gained an `embed` / `logits(fromEmbeddings:tokens:)` seam so the
  main stream is supplied pre-spliced while the per-layer input identity still reads the
  placeholder-padded token ids (the reference's split — the context projection reads the spliced
  embeddings, the identity reads the ids). A placeholder token embeds as the pad token and the soft
  token then replaces it. Reference parity on the released E2B weights, end to end
  (`testGemma4ConditionalGenerationOnTheReleasedWeights`, `run_reference.py gemma4_conditional_real`,
  `IK_PARITY_GEMMA4_CONDITIONAL_REAL`): an image over a 6×6 patch grid fills four image placeholder
  tokens, and the fused sequence's logits match transformers' own `Gemma4ForConditionalGeneration` at
  logit cosine 0.999999999959, argmax 8/8 (every position predicts the same token). The E2B release
  Is the full tri-modal `Gemma4ForConditionalGeneration` — its 10 GB checkpoint carries the vision
  tower, the audio Conformer, both embedders, and the decoder — so the numeric end-to-end run needed no
  separate weights; an earlier note wrongly called it text-only. The oracle and the Swift side each load
  the sub-towers selectively from that one checkpoint (`model.vision_tower.` / `model.embed_vision.` /
  `model.language_model.`), so neither has to hold the whole tri-modal graph at float32 at once.
- **Catalog revisions (2026-11-21).** The catalog measures `google/gemma-4-E2B-it`, `gemma-4-E4B-it`, and
  `gemma-4-12B-it` at `3e22461f`, `ee0ef602`, and `707f0a3b`, the `tokenizer.json` the validation store
  holds (SHA-256 `cc8d3a0c…`, the same file in all three). Google's next commits (`4adf1574` and
  `4ecc2ba6` on 2026-11-03, `43c9d014` on 2026-10-30, "Remediate 233 / 219 / 210 glitch tokens in
  tokenizer.json") change `tokenizer.json` and no other file. `NFKMLXGemmaTokenizer` reads that file, so
  the three releases are pinned to their measured commits (2026-11-22): `NFKMLXGemmaLanguage.measuredRevisions`
  holds the full SHAs, the catalog's sources and the `gemma4-multimodal` variants name them, and
  `gemmaBackendWithRepo:…` / `gemmaMultimodalBackendWithRepo:…` read them when `revision` is nil. The 26B-A4B
  and 31B have no later commit and name no revision. LTX-2.5's `tokenizer/tokenizer.json` is the earlier file.
- **Glitch-token tokenizers adopted (2026-11-25).** `measuredRevisions` names `4adf1574`, `4ecc2ba6`, and
  `43c9d014`. Each new `tokenizer.json` removes merges (E2B 267, E4B 253, 12B 239) and renames one piece
  (id 249788 becomes `<glitch_pruned_249788>`); the ids, the added tokens, and the weights are unchanged.
  Under the tokenizers library, 33,293 strings (every test and example literal and every document under
  `Docs/`) and the 16,678 literals of the oracle scripts under `Tools/` encode identically under both
  files, so the parity records stand; only a word that one of the
  removed merges built encodes differently. `NFKMLXGemmaTokenizer` reads the merges as the file lists them,
  and `testTheGemma4TokenizersEncodeTheGlitchTokenWordsAsTheReference` holds it to the tokenizers library on
  ten such words per release, read from the store's `IK_VAL_GEMMA4`, `IK_VAL_GEMMA4_E4B`, and
  `IK_VAL_GEMMA4_12B` directories, which hold the new files.
- **Open in the Gemma 4 family (2026-12-08, against the published cards and repositories).** The four
  architectures, both towers' full forwards (the optional vision standardization included), the input
  adapters, the fusion, and the conditional-generation chain are at reference parity on the released
  weights, and the text decoders generate through `NFKMLXGemmaBackend`. Nothing in the family remains
  unported or unmeasured.
  E4B is measured too, at the precision it ships in: its 16 GB of bf16 weights double past this
  machine's RAM at float32, so both sides run bf16 (`IK_GEMMA_DTYPE=bfloat16` for the oracle,
  `.checkpoint` here) — logit cosine 0.9998 with the same argmax at every position, and the strict
  load itself confirms the doubled feed-forward on its 18 kv-shared layers, since a wrong width fails
  loudly. The measurement surfaced a defect only bf16 could: the attention masks are built float32,
  and the fused attention refuses a mask that does not promote to a bf16 module's own type, so the
  mask now takes the queries' dtype — invisible at float32, which is why no float32 run ever raised
  it. The dense and hybrid decoders had the identical latent crash on any `.checkpoint` load and are
  fixed the same way, each pinned by a bf16-forward test.
- `NFKMLXGemmaLanguage` (MedGemma 2) — Google's Gemma 4 E4B and 26B-A4B post-trained on medical text,
  images, and (the E4B) audio (`google/medgemma-2-E4B-it`, `google/medgemma-2-26B-A4B-it`, Health AI
  Developer Foundations terms, gated). The architecture is Gemma 4's unchanged: the remote safetensors
  headers name and shape all 2130 and 1013 tensors as Gemma 4 E4B's and 26B-A4B's, and the chat templates
  equal Gemma 4's. The configurations differ in fields transformers 5.16 writes out and reads at their
  Gemma 4 values (`per_layer_config`, `attention_invalid_logits_value`) or not at all
  (`audio_chunk_size_tokens`), and in `vision_soft_tokens_per_image`, 1120, which sets the backend's
  default picture budget. The card trains single pictures at 1120 and slices of a CT or MRI volume at 70,
  so a volume goes as several pictures under `NFKInputImages` with
  `NFKMLXGenerationParameterKey.imageTokenBudget` at 70 or 140. The catalog lists `medgemma-2-e4b-it`,
  `medgemma-2-26b-a4b-it`, and a `medgemma-2-e4b-it` variant of `gemma4-multimodal`, at the measured
  commits (394ee9f0, 7b3cfd24). Their load overheads are measured on a 4,033-token request: the E4B's
  1,583,349,760 bytes, and the 26B-A4B's 2,951,741,440, paged, since its default placement does not fit the
  measuring Mac. The E4B streams on a 24 GB Mac and the 26B-A4B pages on a 32 GB one. The
  `gemma4-multimodal` variant needs 26.4 GiB at its smallest options, which no 32 GB Mac holds, and keeps
  the `gemma4` family's figure.
  The E4B is at reference parity on its released weights at float32 against the release's own processor,
  chat template, and `Gemma4ForConditionalGeneration` (`gemma4_release_chat_real`,
  `IK_PARITY_MEDGEMMA2_E4B_CHAT`, `testMedGemma2E4BAnswersAPictureAndAClipAsTheReleaseDoes`): a 1536 × 1632
  picture at 1120 tokens (1088 soft tokens, padded), a question, and three seconds of audio after it, 1183
  tokens. The patches and the prompt tokens are exact, the mel features read 0.99999999999, the logits at
  the last 16 positions 0.999999996 with argmax 16/16, and the backend's 8-token greedy reply equals the
  reference's. It is the first measurement of a clip through the backend's prompt, and it placed the clip
  after the turn's text, where the cards put it. The 26B-A4B's `per_layer_config` states the full-attention
  layers' key-value head count (2) beside their head width, and transformers 5.16 reads it there in place of
  `num_global_key_value_heads`. The decoder's reader took only the head width and refused the release, so it
  now reads one uniform count as `globalKeyValueHeadCount`. The 26B-A4B is cut to its first six layers as
  the Gemma 4 26B-A4B is (`IK_VAL_MEDGEMMA2_26B_CUT6`,
  `testMedGemma2MixturePrefixMatchesTheReferenceAtBothPrecisionsRoutedAsTheReference`). It matches at float32
  to 0.9999999999973 in every state, its experts paged. At bf16, routed as the reference routed, its worst
  isolated layer reads 0.074 of the floor (layer 0) and its block floors read median 0.0091, worst 0.077. The
  router's own choice differs on 2 of 5 tokens at layer 3. The end-to-end logits read 4.733e-04 from float32
  against the reference's 4.600e-04.
- `NFKMLXGemma2` (`NFKMLXGemma2Backend.swift`, `NFKMLXGemma2Training.swift`) — a Gemma 2 release as a language
  model, on `NFKMLXGemma3Net` at the geometry `NFKMLXGemma2Configuration.decoder` states: no query or key norm
  (`normalizesQueryAndKey`), attention and final soft caps, one rotary base, a window on every even layer. The
  backend is `NFKMLXGemma3Backend` under the identifier `gemma2`, so conversations, streamed layers, a draft
  model, and held adapters come with the decoder. `testTheCachedDecoderIsTheCaptionEncodersForward` holds every
  state of a tiny release equal to `NFKMLXGemma2Net`'s at both precisions.
  - The chat template raises on a system role. `NFKMLXGemma3Model.chatTokens` then writes the turns itself, the
    system text opening the first user turn.
  - The release's `generation_config.json` sets no sampling, so a request without a temperature decodes greedily.
  - The recipe is the Gemma cookbook's `.archive/Gemma/[Gemma_2]Finetune_with_LORA.ipynb` at 51a01b8 (Apache-2.0,
    a community author's): LoRA r 8, alpha 16, dropout 0.2 on `q/k/v/o_proj`, AdamW 2e-4, decay 0.001, norm 0.3,
    cosine with the warmup commented out, batch 1, bf16. The notebook also defines a rate of 1e-4 that nothing reads.
    It holds the base in NF4 at 4 bits, which this recipe does not. Its trainer scores every token of a text
    column; `NFKMLXGemma2ExampleReader` also builds chat examples with the reply scored alone.
  - `run_reference.py gemma2_loss` records the step on transformers' `Gemma2ForCausalLM` with PEFT's adapters. It
    sets the caps near the scores (4 and 3) and stops if removing a cap or the window leaves the loss in place.
  - The released 2B, its weights in bfloat16, takes 0.64 s a step on an M1 Max over 23 tokens and peaks at 5.6 GB. Twenty steps
    at 5e-4 teach it a reply of its own, and the release with the saved adapters held beside it gives it.
  - At bfloat16 the decoder gives `NFKMLXGemma2Net`'s figures at every state of the released 2B. Layer 9 sits 2.2 times the
    floor from float32 on both, inside a chain whose layers each stay within 0.018 of it on the reference's own input.
- `NFKMLXGemma2Net` — the Gemma-2 text decoder (`Gemma2Model`), SANA's text encoder (its DiT
  cross-attends to Gemma-2's last hidden state). Gemma 2 is a distinct architecture from the Gemma 3 /
  Gemma 4 text models here: it keeps the `(1 + w)` RMS normalization and the sandwich block (a norm
  before and after each of attention and the feed-forward), but it has no query/key norm, it soft-CAPS
  the attention logits (`tanh(logit/cap)·cap`, cap 50), it uses a single rotary base (10000) with
  sliding-window attention on the even layers, and it scales the query by `query_pre_attn_scalar^-0.5`.
  The attention is computed explicitly (matmul + soft-cap + softmax, not the fused SDPA) because of the
  soft-cap. Module keys are the checkpoint's (`embed_tokens`, `layers.N.self_attn.{q,k,v,o}_proj`,
  `layers.N.mlp.{gate,up,down}_proj`, the four sandwich norms, `norm`), no transpose. Reference parity
  against transformers' Gemma2Model at a tiny configuration with a small sliding window (so the
  alternating sliding/full layers differ): last hidden cosine 0.9999999999998679 on the first numeric
  run (`run_reference.py gemma2`, the `llm` oracle env). The released sizes are presets
  (`.gemma2_9B`: 3584 / 42 layers / 16 heads / 8 kv / head 256 / 14336, `query_pre_attn_scalar` 256;
  `.gemma2_27B`: 4608 / 46 / 32 / 16 / 128 / 36864, scalar 144), each held to its released headers by
  shape (464 / 508 tensors, 0 missing, 0 mismatched, 0 unaccounted), and each equal to what
  `NFKMLXGemma2Configuration.configuration(fromHuggingFace:)` reads from its release.
  `NFKMLXGemma2Net.load(directoryURL:precision:)` loads a released directory (the `model.` prefix
  stripped, the tied `lm_head` never read). On the released 2B (`unsloth/gemma-2-2b-it`, an ungated
  re-export of Google's gated release) every one of the 27 hidden states matches transformers at
  float32, the worst at 0.9999999999983818 (`run_reference.py hf_layer_probe`).
