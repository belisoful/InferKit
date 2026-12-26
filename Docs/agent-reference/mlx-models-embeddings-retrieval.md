<!-- Auxiliary reference for AGENTS.md / CLAUDE.md. This file holds the accumulated maintainer
notes that used to live inline in those files; the agent guidelines point here. Add new notes on
this subject to this file, not to AGENTS.md / CLAUDE.md. Keep the Documentation Style rules. -->

# MLX models: image-text embeddings, text embeddings, reranking

- `NFKMLXCLIP` (`@objc`) — real image+text embeddings (CLIP ViT-B/32): a ViT image tower (`visual.*`)
  and a causal text transformer (`token_embedding`/`transformer`/`ln_final`/`text_projection`), both
  L2-normalized into a shared space. Attention keeps the reference fused `in_proj_weight`/`out_proj`.
  Reference parity on both towers against transformers' `CLIPModel` (image cosine 0.9999965,
  **text cosine 0.9999999999988** — the text record carries the reference's own token ids, since the
  port embeds ids rather than text).
  `NFKMLXCLIPBackend` reads `NFKInputImage` → embedding under the new core key `NFKOutputEmbedding`, and
  `NFKInputPrompt` → the text embedding in the same space when it holds a tokenizer (an image wins when a
  request carries both). The tokenizer is the release's Hugging Face `vocab.json` and `merges.txt` read
  through `NFKMLXSDPromptTokenizer` (the core's CLIP BPE: the start marker, the prompt, the end marker,
  padded with it to 77). `backendWithVariant:directoryURL:` reads a directory holding a checkpoint and
  the tokenizer; `backendWithVariant:weightsURL:tokenizerDirectoryURL:` takes the two apart; a checkpoint
  file alone embeds images. Initial weights (a nil URL) read a prompt one token per UTF-8 byte
  (`NFKMLXCLIP.byteTokens`), so a weight-free build runs and measures the text tower. The catalog source
  follows Whisper's: each release's `openai/clip-vit-*` repository at a pinned commit for the tokenizer,
  with OpenAI's `.pt` as a URL file the native TorchScript reader loads (no conversion), and the registry
  finds that `.pt` by its release name beside the snapshot or in the cache that holds it
  (`NFKMLXDownload.cachedURLFile`). By name because `openai/clip-vit-large-patch14`'s snapshot also
  holds TRELLIS's transformers `model.safetensors`. The four repositories' `vocab.json` and `merges.txt`
  differ in size (formatting); the prompt test reads FLUX.1's CLIP-L tokenizer
  (`IK_VAL_CLIP_TOKENIZER`). `NFKMLXCLIPTests.testEachRegisteredReleaseEmbedsEveryInputItsCatalogEntryLists`
  runs every listed input through each registered size on initial weights, and
  `testCLIPRegisteredBackendEmbedsTheReferencePrompt` holds a registry build from a release directory to
  the reference's prompt tokens and its text embedding. `+register` under `clip-vit-b-32`, and the other
  released towers under `clip-vit-b-16` / `-l-14` / `-l-14-336` (`NFKMLXCLIPVariant`: `.vitB16`,
  `.vitL14` — vision 1024 wide, 24 blocks, 16 heads, embedding 768, text 768 / 12 / 12 — and
  `.vitL14At336`); B/16 and L/14 load their released checkpoints strictly and return unit embeddings,
  and being the B/32 blocks at another geometry they carry the numeric parity above.
  `Tools/clip-to-safetensors/convert.py` targets the OpenAI JIT/state-dict (names match). Forward,
  round-trip, and unit-length embedding tested. The towers also load MetaCLIP, which is CLIP's
  architecture on a re-curated training set: the authors' released `b32_400m.pt` carries the same key
  names, so the converter takes it unchanged (its `state_dict` is nested under a training checkpoint,
  which the converter already unwraps once its torch 2.6 fallback passes `weights_only=False`). The
  reference is the same `CLIPModel` path pointed at `facebook/metaclip-b32-400m`, whose tensors are
  bitwise the authors' own release; at parity through the public backend (image embedding
  0.9999031286241951, the same 8-bit image bridge the OpenAI row measures through).
  **Customization is a PROBE and it ships** (`NFKMLXCLIPProbe.swift`): both towers stay frozen,
  `NFKMLXCLIP.embeddings(for:using:colorSpace:)` encodes a consumer's images once, and
  `trainProbe` fits an `NFKMLXCLIPProbe` linear classifier over the cached vectors with cross entropy.
  `NFKMLXCLIPProbe` and `NFKMLXCLIPProbeBackend` are CLIP's names for the shared
  `NFKMLXEmbeddingProbe` and `NFKMLXEmbeddingProbeBackend` (`NFKMLXEmbeddingProbe.swift`), which SigLIP 2
  trains too.
  CLIP's own linear probe is an L-BFGS logistic regression, so the optimizer (bias-corrected AdamW at
  1e-3) is this package's choice. `probeBackend(net:probe:labels:)` answers under
  `NFKOutputClassifications`, and `NFKMLXCLIPProbeTests.testATrainedProbeSavesAndReloads` reloads it.
  A contrastive fine-tune of the towers is offline: it needs large batches for its negatives.
  **Half precision.** OpenAI's `.pt` files store float16, and the loader keeps a file's type, so a `.pt`
  load computes in float16. The image path casts its pixels to the tower's type, as transformers'
  `CLIPVisionEmbeddings` does, and each piece rounds as transformers' `CLIPModel` does at float16: the
  patch convolution and the layer norms once (`NFKConv2d`, `NFKLayerNorm`), each query, key, and value
  projection once, the eager attention's scores, scale, and float32 softmax, QuickGELU's three operations
  with its 1.702 held float32, and the embedding's norm accumulated in float32. Against `CLIPModel` at
  float16 (`clip_probe`), its floor float32 on the same float16 weights, on four images
  (`testCLIPInFloat16MatchesTheFloat16Reference`): every layer of every image on the reference's input
  reads 0.092 of the floor or less; the image embedding over the four images reads 2.248e-06 from
  float32 against a floor of 1.352e-06, the text embedding 2.170e-07 against 2.451e-07. One image's
  embedding is a single 512-wide vector whose ratio to its floor varies by image (the plate alone read
  2.05×), so the end-to-end bar reads the four together. `clip_probe` hangs at interpreter exit after
  writing its record; stop it after its "wrote" line. The SD text encoder shares these blocks.
  **The request image (2026-12-07).** `NFKCLIPVisionTransformer.resizedAndCropped` is
  `CLIPImageProcessor`'s geometry, which every release's `preprocessor_config.json` gives (`resample` 3,
  `size` and `crop_size` the tower's resolution): the shortest side resizes to the resolution by an
  antialiased bicubic and the longest to `int(resolution · longest / shortest)`, then the central
  square is kept, its origin at `int(excess / 2)`. OpenAI's own `_transform` rounds that origin to
  nearest even, one pixel apart on an odd excess of 4k + 3. An image already at the resolution passes
  through, which is what the parity tests feed. The backend, the probe backend, and
  `NFKMLXCLIP.embeddings(for:using:colorSpace:)` read a transparent pixel's stored color
  (`convert("RGB")`). Before this the tower squashed any image to the square by nearest neighbor.
  `NFKMLXImageRequestPathTests` holds the crop against the 8-bit processor resize.
- `NFKMLXSigLIP2` (`@objc`) — real image+text embeddings (SigLIP 2, base-patch16-224), the CLIP upgrade
  and the vision tower a VLM reads. The vision and text towers are the same transformer the SmolVLM
  SigLIP encoder uses (`NFKSigLIPLayer`/`NFKSigLIPAttention`/`NFKSigLIPMLP`/`NFKSigLIPEncoder` are reused
  directly); SigLIP 2 adds an **attention-pooling head** over the vision patches (`NFKSigLIP2ProbeAttention`:
  a learned probe token cross-attends over the patch features through `nn.MultiheadAttention`'s fused
  `in_proj_weight`, then a residual LayerNorm and MLP), a **text tower** over a 256k multilingual
  vocabulary (last-token pooled through a `head` projection), and learned `logit_scale`/`logit_bias` for
  the sigmoid similarity. The image embedding is the pooling head's output; the text embedding is the
  last token's; both are L2-normalized and `logit = scale·(text·image) + bias`. The vision embeddings
  read the position table row-major (SigLIP 2 does not use SmolVLM's fractional position buckets, which
  is why `NFKSigLIP2VisionEmbeddings` is separate from the SmolVLM one). `NFKMLXSigLIP2Backend` reads
  `NFKInputImage` → the image embedding under `NFKOutputEmbedding`; `imageEmbedding`/`textEmbedding` are
  the object accessors. `+register` under `siglip2-base-patch16-224`. The MAP head's `attention` is a
  real submodule, not a dotted parameter key — MLX splits parameter keys on `.`, so `@ParameterInfo(key:
  "attention.in_proj_weight")` would not nest into an `attention` child and the head weights load as
  random (measured: image cosine collapses to ~0.5 while the text tower stays exact, the seam that
  localized it). The release is already a PyTorch-layout safetensors the loader reads directly (it
  transposes the 4-D patch conv and maps the `vision_model.`/`text_model.` prefixes; Linear/embedding
  weights and the fused attention projection are 2-D and pass through). Reference parity against
  transformers on the released weights (`run_reference.py siglip2`, llm oracle env, transformers ≥ 4.51):
  image embedding cosine 0.999999999999, every text embedding 0.999999999999, and the sigmoid logits to
  1e-5. The architecture is SigLIP v1 (`model_type` "siglip"); the "2" is the training. Most of the
  1.5 GB checkpoint is the 256k text embedding table. Converter `Tools/siglip2-to-safetensors` is a
  passthrough normalizer. Every SigLIP 2 release is a preset (`NFKMLXSigLIP2Family` × patch × image
  size through `towers(_:patchSize:imageSize:)`: base at patch 16 / 32, large, so400m at patch 14 / 16,
  giant-opt, each at its released resolutions; the giant-opt text tower is 1152 wide and projects to
  1536, which is what `projectionSize` carries), with `NFKMLXSigLIP2Variant` (15 cases) selecting one
  from Objective-C and `register()` naming each under its release name. The fourteen beyond the
  measured base-224 are held to the module by shape against their released headers (408 / 792 / 888 /
  1096 tensors per family, 0 missing, 0 mismatched, 0 unaccounted). The releases are float32; the
  registered factories take `NFKModelLoadOptionPrecision` `bfloat16`, which converts each floating
  tensor as `loadWeights(into:from:castingTo:)` reads it, and the catalog offers it beside "As
  published" (the default). `testSigLIP2InBFloat16MatchesTheBFloat16Reference` holds the base-224 cast
  to transformers' bfloat16 run of the same weights.
  **The request image (2026-12-07).** `NFKMLXSigLIP2.pixelValues` is `SiglipImageProcessor` as every
  SigLIP 2 release configures it (`resample` 2, a square `size`, mean and standard deviation 0.5; six
  releases' `preprocessor_config.json` read): the stored color under transparency, a bilinear
  antialiased resize to the square with no crop (`NFKMLXResample.resizeAntialiased`), then `2x − 1`.
  The backend, the model object, and the probe all prepare through it.
  **Customization is a PROBE and it ships** (`NFKMLXSigLIP2Probe.swift`): the shared linear probe,
  `NFKMLXEmbeddingProbe`, over the frozen attention-pooled image embedding. `model(variant:weightsURL:)`
  (`@objc modelWithVariant:weightsURL:error:`) builds the model object, `imageEmbeddings(for:)` encodes a
  consumer's images once, `NFKMLXEmbeddingProbe.train` fits the probe with cross entropy, and
  `probeBackend(probe:labels:)` answers under `NFKOutputClassifications`. A saved probe reloads through
  `probeBackend(probeURL:labels:)` (`@objc probeBackendWithProbeURL:labels:error:`), which reads its
  width and class count from the file and refuses a probe of another width. big_vision's own few-shot
  probe is a closed-form regularized least squares, so the objective and the optimizer (bias-corrected
  AdamW at 1e-3) are this package's, as for CLIP. `NFKMLXSigLIP2ProbeTests` covers the round trip. An
  unloaded tower pools every image to the same embedding, because `in_proj_weight` is built as zeros for
  a checkpoint to fill, so a weight-free test randomizes it first. The sigmoid contrastive fine-tune of
  the towers is offline: it needs large batches of image-text pairs.
  **Half precision.** The releases store float32, and a 16-bit file computes in its type. The pixels
  take the tower's type, the patch convolution and every layer norm round once, and the pooling head's
  attention is `nn.MultiheadAttention`'s weight-returning path: each projection rounds once, the
  queries are scaled and rounded before the scores, and the softmax forms in float32. The embeddings'
  norm accumulates in float32. The release rounded to bf16, against `SiglipModel` at bf16
  (`siglip2_probe`, `testSigLIP2InBFloat16MatchesTheBFloat16Reference`): every layer of both towers on
  the reference's input at 0.17 of the floor or less and the pooling head at 0.22; the image embedding
  reads 1.559e-05 from float32 against a floor of 1.498e-05.
- `NFKMLXTextEmbedder` / `NFKMLXQwen3Embedding` / `NFKMLXTextEmbeddingBackend` — on-device **text
  embeddings**, the capability the package lacked: it embedded images (CLIP) with no path for text, so
  no semantic search, retrieval, clustering, or reranking over a consumer's corpus. A text embedder is
  the decoder-only model with its output projection removed — the post-final-norm hidden states pooled
  to one vector and L2-normalized — which is exactly the seam `NFKMLXLanguageNet.hiddenStates(fromEmbeddings:)`
  already exposes, so nothing about the transformer is re-implemented. Qwen3-Embedding-0.6B is the
  Qwen3-0.6B dense decoder this package already runs (`configuration(fromHuggingFace:)` reads its
  `Qwen3ForCausalLM`/`qwen3` config unchanged; geometry equals `.qwen3_0_6B` but for `vocab_size` 151669
  and the tie), pooled at the **last token** over an appended `<|endoftext|>` (id 151643, not the chat
  `eos_token` 151645) and L2-normalized. `NFKMLXTextEmbedderConfiguration` carries the pooling
  (`.lastToken`/`.mean`), the appended token, normalization, and the Matryoshka `dimensions` a leading
  slice is a usable embedding at. Reference parity against the model card's own transformers recipe
  (`AutoModel` last hidden state, last-token pool, `F.normalize`) on the released 0.6B weights: query
  embedding cosine 0.99999999999, document 0.99999999999, retrieval score 0.76456 reproduced to 1e-6 end
  to end (`run_reference.py qwen3_embedding`, the `llm` oracle interpreter). A separate
  tokenizer-agreement test reproduces the reference's ids from the shared text — the **`qwen2`
  pre-tokenization** is what makes them right, the same trap the music tokenizer hit.
  Two release facts are load-bearing. The tokenizer appends `<|endoftext|>` and its hidden state is
  what the pooling reads, so the append is the model's geometry rather than the tokenizer's; and the
  released checkpoint is the **base model** (`AutoModel`/`Qwen3Model`), so its keys carry no `model.`
  prefix and no `lm_head` — the decoder keeps the causal-LM layout, so `NFKMLXQwen3Embedding.loadWeights`
  prepends `model.` and drops the absent projection (the shared `NFKMLXLanguage.loadedRelease` loader
  expects the prefix and would reject it, which is exactly what the first parity run reported). ObjC
  reaches it through `backendWithDirectoryURL:error:` and `backendWithDirectoryURL:outputDimensions:error:`
  (0 = full width). A request sets the width under `NFKParameterEmbeddingDimensions` (2026-10-27, core key
  `"dimensions"`, the OpenAI field, so the server's embeddings route passes it through):
  `NFKMLXTextEmbeddingBackend.embedding(_:for:)` truncates the normalized vector and normalizes it again,
  which equals truncating before the normalization. `NFKMLXDescriptorOptionsTests` measures a request's
  256 against the factory's 256 on Qwen3-Embedding and EmbeddingGemma. The catalog bounds it by each
  model card: 32–1024 for Qwen3-Embedding 0.6B, 64–2048 for Qwen3-VL-Embedding 2B, and the choices 768,
  512, 256, and 128 for EmbeddingGemma; the `*Configuration` structs stay Swift-only, per the parity rule, and a Swift
  caller with token ids reads them through `embedding(forTokens:)`. `NFKMLXLanguage.releaseTokenizer(inDirectory:)`
  was extracted from `loadedRelease` so the embedder and the tokenizer-agreement test build the release
  tokenizer without loading the 1.2 GB of weights.
  **Customization is a PROBE and it ships** (`NFKMLXEmbeddingAdapter.swift`, `NFKMLXTextEmbedder.swift`):
  an identity-initialized linear adapter over the frozen embedding, trained with sentence-transformers'
  `MultipleNegativesRankingLoss` at its defaults (`NFKMLXEmbeddingRankingObjective`, the objective the
  Qwen3-VL embedder measured on identical tensors). `NFKMLXTextEmbeddingBackend` carries it for every
  embedder it serves: `embeddings(for:)` / `embeddings(forTokenSequences:)` encode a corpus once without
  the adapter, `makeAdapter(weightsURL:)` starts at the identity, `fineTune(adapter:queries:documents:…)`
  trains it with bias-corrected Adam at 1e-3, and `loadAdapter(from:)` (`@objc loadAdapterFromURL:error:`)
  installs a saved one so every later embedding is adapted; `removeAdapter` restores the release.
  The adapter applies after Matryoshka truncation, so its width is the backend's `embeddingDimensions`.
  `NFKMLXTextEmbeddingAdapterTests` runs the recipe over both embedder families. A full fine-tune of the
  0.6B decoder is LoRA-feasible and not written.
- `NFKMLXEmbeddingGemma` / `NFKMLXGemma3EncoderNet` / `NFKMLXGemmaTokenizer` — a second text embedder
  over a second architecture: EmbeddingGemma-300M, a bidirectional encoder where Qwen3-Embedding is a
  causal decoder. The backbone is the Gemma 3 text model (`gemma3_text`, `use_bidirectional_attention`),
  Not the causal Gemma 4 (`gemma4_text`) `NFKMLXGemmaLanguage` implements, so it is its own
  implementation `NFKMLXGemma3EncoderNet`: `(1 + w)` RMS normalization (Gemma 3; Gemma 4 uses `x · w`, the
  difference that first broke a Gemma port here), the sandwich norm (a norm before and after each of
  attention and the feed-forward), dual RoPE (local base 10000 for the sliding layers, global 1000000 for
  the full ones, the full head turned entirely — Gemma 3 carries no partial factor), per-head QK-norm
  before the rotary, a GeGLU `gelu_pytorch_tanh` feed-forward, the query scaled by `queryPreAttnScalar ^
  -0.5`, an embedding scaled by `√hidden`, no value norm, no per-layer embeddings, no softcapping. Every
  layer is bidirectional; a sliding layer sees a symmetric window (512), a full layer everything, and for
  an input shorter than the window (the common case) the mask is inert and every layer is full attention.
  The sentence-transformers head is mean pooling over every token → Dense 768→3072 → Dense 3072→768
  (both no-bias, Identity activation) → L2, with Matryoshka truncation before the final normalize.
  The encoder reads at most 2048 tokens, `<bos>` and `<eos>` included, as the release's
  sentence-transformers configuration truncates (`NFKMLXEmbeddingGemmaConfiguration.maximumLength`).
  The Dense projections live in `2_Dense/`/`3_Dense/` subdirectories keyed `linear.weight`, which
  `NFKMLXReleaseWeights.files` does not read, so the loader takes them separately; the backbone's keys are
  the base-model checkpoint's (no `model.` prefix). Reference parity on the first numeric run against
  the sentence-transformers pipeline over transformers' own `Gemma3TextModel` (`run_reference.py
  embeddinggemma`, the `llm` oracle): every one of the 24 layers exact by the per-layer isolation harness,
  query and document embedding cosine 0.99999999999, retrieval score 0.60923 to 1e-7.
  The tokenizer is BPE, not unigram, and that was measured rather than assumed. Gemma's
  `tokenizer.model` scores are merge ranks (score ≈ −(id − constant)), so `NFKUnigramTokenizer`'s unigram
  Viterbi picks the wrong pieces (`ta`+`sk` over `task`) — caught by a tokenizer-agreement test before it
  reached anything else. `NFKMLXGemmaTokenizer` reads Gemma's byte-fallback BPE `tokenizer.json` Directly
  (no offline conversion): a metaspace normalizer (space → `▁`), the whole normalized string as one
  pre-token (the space split is a no-op after normalization), each character or its UTF-8 byte-fallback
  `<0xHH>` pieces, then the greedy merge-by-rank loop. It is neither the byte-level BPE the GPT-2/Qwen
  path uses nor unigram, so it is its own reader; token-for-token agreement with the reference is tested.
  The gated `google/embeddinggemma-300m` is mirrored ungated at `unsloth/embeddinggemma-300m` (the
  project uses mirrors for gated repos, as SD 2.1 does). ObjC reaches it through
  `backendWithDirectoryURL:error:` / `backendWithDirectoryURL:outputDimensions:error:` and the
  `query:`/`document:` prompt helpers; `NFKMLXTextEmbeddingBackend` now serves both embedders through the
  internal `NFKTextEmbedding` protocol and a tokenization closure (so a family with its own pooling,
  projection, and tokenizer plugs into one backend). The `*Configuration` structs stay Swift-only.
  **Customization is a PROBE and it ships**: the backend's adapter, as for Qwen3-Embedding above, over
  the mean-pooled, Dense-projected, normalized embedding. The release's own Dense head is the other
  place a probe could train; the adapter over the output is the one recipe every text embedder shares,
  and it keeps the released Dense weights untouched.
- `NFKMLXQwen3VLEmbedder` (`@objc`) / `NFKMLXQwen3VLReranker` (`@objc`) — **multimodal retrieval**, an
  embedder and a reranker that read text and images in one space (`Qwen3VLForEmbedding` and
  `Qwen3VLReranker`, Qwen, Apache 2.0). The two text embedders above score text against text, so a
  corpus of images was reachable only through CLIP's shared space, which carries neither an instruction
  nor document text. The released `Qwen/Qwen3-VL-Embedding-2B` and `Qwen/Qwen3-VL-Reranker-2B` are the
  Qwen3-VL backbone `NFKMLXQwen3VL` already runs, under a retrieval fine-tune, so the port is the
  pooling, the prompt, and the score: `NFKMLXQwen3VL.hiddenStates(decoder:inputIds:visionFeatures:…)`
  was extracted from the existing `logits(…)` so both models read the post-norm states the generative
  path projects, and a nil `visionFeatures` is the text-only sequence. The instruction goes in a system
  turn and the content in a user turn, ending at the chat template's generation prompt.
  Four release facts are load-bearing. The **pooled position is decided by the tokenizer file rather
  than by any config**: the embedding release's `tokenizer.json` carries a `TemplateProcessing`
  post-processor that appends `<|endoftext|>` to every encoding, and that token's hidden state is what
  the pooling reads, while the reranker release carries no post-processor and reads the newline after
  `<|im_start|>assistant`. The core tokenizer implements no post-processor, so the embedder appends the
  id itself (`NFKMLXQwen3VLEmbedder.promptTokens(text:imageTokens:instruction:)`), which is the same
  arrangement Qwen3-Embedding has. The reranker's score is `sigmoid(logit[yes] − logit[no])` at the last
  position, which equals the reference's one-output linear layer over `lm_head[yes] − lm_head[no]`
  because the output projection carries no bias; the two ids are the release's own
  (`1_LogitScore/config.json`, 9693 and 2152), read by `scoredTokens(inDirectory:)`. An instruction is
  punctuated before it is used, the reference's rule for an instruction that ends in anything but a
  punctuation category. And the **pixel bounds differ per release**, which decides how many tokens an
  image occupies: the instruct model holds an image between 65,536 and 16,777,216 pixels, the retrieval
  models between 4,096 and 1,310,720, so `NFKMLXQwen3VLImageProcessor.processor(inDirectory:)` reads
  `preprocessor_config.json` rather than carrying one release's constants.
  Reference parity on the released weights against each repo's own script (`run_reference.py
  qwen3vl_embedding` and `qwen3vl_reranker`, the `llm` oracle): the port's prompt tokenizes to the
  reference's ids exactly, text embedding cosine 0.9999999999866735, vision tower 0.9999999997926453,
  image embedding 0.9999999999310225; reranker scores 0.7347071466634647 vs 0.7347047924995422
  (relevant), 0.052644203261412975 vs 0.052642300724983215 (irrelevant), and 0.48971178330678444 vs
  0.4897109866142273 (an image document). The 8B pair is the same architecture at the deeper 27-block
  tower, held to the module by shape against its released headers (749 and 750 tensors consumed, 0
  missing, 0 mismatched, 0 unaccounted). The 8B reranker ships `lm_head.weight` although its config
  ties the embeddings, which is the case `NFKMLXQwen3VL.decoderConfiguration(directoryURL:)` already
  settles from the weights rather than the config, and which `scoringDirection()` reads through:
  the release's head rows when it ships them, the tied embedding rows otherwise.
  Customization is a **probe** (`NFKMLXQwen3VLRetrievalTraining.swift`): the backbone is frozen and
  produces its embeddings once, and a small module over them trains. The embedder's is
  `NFKMLXQwen3VLEmbeddingAdapter`, a linear adapter initialized to the identity so an untrained one
  reproduces the released space, trained with `NFKMLXQwen3VLEmbeddingObjective` — sentence-transformers'
  `MultipleNegativesRankingLoss` at its defaults (cosine similarity, scale 20, in-batch negatives,
  optional hard-negative groups), which is the library the releases are packaged for (`modules.json`
  names its Transformer, Pooling, and Normalize modules). Both names alias the shared
  `NFKMLXEmbeddingAdapter` and `NFKMLXEmbeddingRankingObjective`, which the text embedders train too. The reranker's is
  `NFKMLXQwen3VLRerankerHead`, initialized from the release's own scoring direction, trained with
  `NFKMLXQwen3VLRerankerObjective` — the same library's `BinaryCrossEntropyLoss` over the raw pair
  logit. Objective parity on identical tensors (`run_reference.py qwen3vl_retrieval_loss`): ranking
  3.7002993 vs 3.7002993, with a hard-negative group 5.3649597 vs 5.3649597, binary 0.87207115 vs
  0.8720712. A trained probe saves through `NFKMLXWeights.save` and installs through
  `loadAdapterFromURL:error:` / `loadHeadFromURL:error:`, which is the Objective-C reach into a
  fine-tune. A full fine-tune of the 2B backbone is offline: it needs the optimizer state of 2 billion
  parameters and a batch of negatives large enough for the contrastive objective to mean anything.
  ObjC reaches both models through `embedderWithDirectoryURL:error:` / `rerankerWithDirectoryURL:error:`,
  the embedding and scoring methods, and `backendWithDirectoryURL:error:` for the embedder's text path
  through `NFKMLXTextEmbeddingBackend`; the `Module` types and the `MLXArray` seams stay Swift-only,
  per the parity rule.
- `NFKMLXModernBERTReranker` / `NFKMLXModernBertRerankerNet` — a **cross-encoder reranker**, the third
  piece of the retrieval story after the two embedders. An embedder scores a query and a document
  independently and compares the vectors; a cross-encoder reads the pair together —
  `[CLS] query [SEP] document [SEP]` — through one bidirectional pass and predicts a single relevance
  logit, which is more accurate and is what reorders an embedder's shortlist. It is the released
  `gte-reranker-modernbert-base` (`ModernBertForSequenceClassification`). Because it takes a query and a
  List of documents rather than one input, it is a scoring object, not an `NFKInferenceBackend`:
  `scores(query:documents:)` / `rankedIndices(query:documents:)` (ObjC `scoresForQuery:documents:` /
  `rankedIndicesForQuery:documents:` / `scoreForQuery:document:`), built by `rerankerWithDirectoryURL:error:`.
  ModernBERT is a modernized BERT encoder: **RoPE** (a global base 160000 every third layer — `i %
  globalAttentionEvery == 0` — and a local base 10000 with a 128-token bidirectional sliding window
  elsewhere), a **GeGLU** feed-forward (`Wi` → input,gate; `gelu(input) * gate`; exact erf GELU, not
  tanh), LayerNorm throughout with no biases (`norm_bias` false), bias-free attention and MLP, no
  absolute position embeddings, and layer 0's `attn_norm` is the identity (the embeddings are
  pre-normed, so the checkpoint carries no weight for it and the module's is nil). The reranker head is
  mean pooling over the pair → a prediction head (dense + gelu + LayerNorm) → a single-logit classifier
  (with bias, though `classifier_bias` reads false — the checkpoint has `classifier.bias`, so trust the
  checkpoint). Module keys are the checkpoint's under `model.`/`head`/`classifier`, so nothing is
  remapped. Reference parity against transformers' own `ModernBertForSequenceClassification`
  (`run_reference.py modernbert_reranker`, the `llm` oracle): every one of the 22 layers exact by the
  per-layer isolation harness, and both the relevant and irrelevant scores to within 5e-3, plus the
  reranking order. Two things were measured, not assumed. The parity pair is deliberately long (95
  tokens) so it exceeds the 64-either-side local window and actually exercises the sliding layers — a
  short pair would leave a wrong window inert and pass silently. And ModernBERT's `output_hidden_states`
  does not apply the final norm to its last entry (the final norm goes only into `last_hidden_state`),
  unlike the Llama/Gemma convention, so `layerStates` returns the raw last layer output and the score test
  covers the final norm — the isolation reported a lone divergence at the last state until this was
  matched, while the score already agreed to 2e-6. The tokenizer is GPT-2-family byte-level BPE (not
  Gemma's char-BPE), which the core `NFKByteLevelBPETokenizer` reads; the release ships only
  `tokenizer.json`, so `byteLevelTokenizer(inDirectory:)` extracts its vocabulary and merges into the
  `vocab.json`/`merges.txt` the core reader takes (a temp directory), then wraps the pair in
  `[CLS]`/`[SEP]`; token-for-token agreement with the reference is tested.
  `fineTune(pairs:steps:)` trains the whole network, or the head alone, at sentence-transformers' `BinaryCrossEntropyLoss`
  (`run_reference.py modernbert_reranker_loss`, `llm` env, `IK_PARITY_MODERNBERT_RERANKER_LOSS`) with the settings of its
  `training_gooaq_bce.py` at b202eac: AdamW 2e-5 without decay, norm 1, a tenth of the run to warm up, a linear decay to
  zero, and `pos_weight` the irrelevant pairs per relevant one. The script reads 64 pairs a step; the default here is 8.
  A padded batch needs both masks: the encoder takes `attentionMask` and lays it over the sliding window, and the mean
  pool divides by a pair's own length. A long pair is cut by the tokenizers library's `longest_first`, which gives an odd
  leftover token to the second side.
  Measured on a four-layer network with float32 weights: the loss 0.86117196 against 0.86117196, and 2.446593 against
  2.4465933 at `pos_weight` 5; every parameter's gradient at cosine 0.99999999999985 or better; 100 pair lengths cut as
  the release's tokenizer cuts them. On the released weights, 20 steps on two pairs that reverse the release's own
  preference take the loss from 2.42 to 0.011, reverse the ranking, and reload with the same scores.
- `NFKMLXLaya` (`@objc`) / `NFKMLXLayaNet` / `NFKMLXLayaBackend` (`@objc`) — Laya (`convaiinnovations/laya`,
  Apache-2.0), a **typed-decision model**: the open reproduction of TypeSafe's Jev, released three days
  after it. It answers the same three question types about a state in one bidirectional pass and never
  generates text: a choice among named options, a score on an ordered scale, and a noul (the probability
  a statement holds). It is the on-device counterpart of the core's `NFKTypeSafeBackend` and takes the
  same objects (`NFKDecisionQuestion` in, `NFKDecisionAnswer` out; `NFKInputState` / `NFKInputQuestions`
  / `NFKOutputAnswers` through the backend, with the reply under `NFKOutputStructured` in the hosted
  service's shape). The network is the reranker's ModernBERT encoder (`NFKModernBertModel`, under the
  checkpoint's `encoder.` prefix, so the module is reused unchanged) plus a decision head trained from
  scratch (`rl_common.DecisionModel`): a 3-row `type_emb` added to every token, two pre-norm
  `nn.TransformerEncoderLayer`s (fused `self_attn.in_proj_weight`/`bias` as a raw parameter with an
  `out_proj` Linear, a **ReLU** feed-forward at 4d, `norm1`/`norm2` with biases), a `scorer` Sequential
  (LayerNorm, Linear, GELU, Linear→1) read at each option's `[MASK]` marker, and an `act_head`
  (Linear(d+4, 256), GELU, Linear→2) over the first token beside a detached summary of the answer
  distribution (top probability, margin, normalized entropy, count/255). The two Sequentials are
  `[Module]` arrays with a parameter-free `NFKLayaGELU` at the gap index, the TAESD trick, so the numeric
  keys load with no remap; the checkpoint's `temperature` buffer loads as a frozen parameter and is not
  read, because the calibration the release fitted lives in `rl_agent_config.json` (`temperature` per
  type, `temperature_by_options` per type-and-cardinality bucket such as `choice:6-10`), which the
  configuration carries. The prompt is the reference's `build_sequence` exactly:
  `[CLS] "<type> question: <instructions>" [SEP] ([MASK] " " + option)* [SEP] state [SEP]`, each option
  cut to 48 tokens, the options shrunk evenly when they leave under 16 of `head_max_len`, the
  instructions to what is left (at least 8), the state to the room under `max_len`; a noul's options are
  always `[false, true]`. A non-string state is serialized as Python's `json.dumps` writes it (`", "` /
  `": "`, non-ASCII kept) with sorted keys, and the record is checked byte for byte. Three released
  variants, each a directory with `rl_agent_config.json`, `encoder/config.json`, `tokenizer/`, and
  `model.safetensors` (fp16, loaded at float32): the root (ModernBERT-large: 28 layers, 1024 wide, 16
  heads, 2624 intermediate, 421M), `typed-decisions` (the same geometry fine-tuned on that benchmark),
  and `multilingual` (mmBERT-base: 22 layers, 768 wide, a 256k Gemma vocabulary, 322M). Three traps,
  each measured: the encoder configs are transformers 5 files whose rotary bases sit under
  `rope_parameters`, which a 4.x `ModernBertConfig` ignores, and mmBERT's **local base is 160000**, not
  the 10000 default, so the reader takes `rope_parameters` first and the oracle copies them into the
  4.x fields; the multilingual tokenizer is Gemma's BPE under a **Metaspace pre-tokenizer with
  `prepend_scheme: always` and `split: true`**, so a metaspace is prepended and the text is split at
  every metaspace into pieces that each start with one before the merge (the plain Gemma reader treats
  the whole string as one pre-token); and the multilingual **classifier token is the tokenizer's `<bos>`
  (2)**, while its encoder config's `cls_token_id` says 1, so the special ids come from the tokenizer
  files, as the reference reads them. Reference parity against the release's own inference code
  (`run_reference.py laya`, the llmvenv oracle importing `rl_agent_api.RLAgent` from the release; four
  questions, a described 3-way choice, an undescribed 6-way choice, a 3-level score, and a noul with
  meanings, over a 130-token string state and a record state): every prompt token for token and marker
  for marker on all three variants; the isolation harness exact (every layer and the decision head at
  1.0000000000, a few mid-stack layers of the large encoder at 0.9999999999); worst logit cosine over the
  reference's ids 0.9999999999918092 (root), 0.9999999999919307 (typed-decisions),
  0.9999999999987421 (multilingual); worst calibrated-probability gap 2.2053719e-06, 6.556511e-07, and
  1.4603138e-06; the act probability within 2e-3. Customization is a **head fine-tune** (`.head`: the
  decision head, the type embedding, and the scorer; `.all` adds the encoder, which is how the reference
  trains; the act head and the temperature buffer stay frozen because the act head's cost-weighted
  objective is not published). The objective is the reference's `rl_common.proper_reward` ported as
  `NFKMLXLayaObjective`: the log score (floored at −9.21) plus 0.5 times the spherical score for every
  type, minus the ranked probability score over the cumulative distributions for a score question; the
  reference maximizes it by REINFORCE over noised logits with a group-mean baseline, which is described
  and not published, so the recipe takes the gradient of the expected reward directly, which has the
  same optimum. Objective parity on identical tensors (`run_reference.py laya_loss`): rewards
  [−5.272212, −2.2349505, −3.7501607, −2.8746824, −3.3278863, −0.2989947] vs [−5.2722116, −2.2349505,
  −3.7501602, −2.8746824, −3.327886, −0.29899463], loss 2.9598145 vs 2.959814. The set: a public
  `network(weightsURL:configuration:)`, `NFKMLXLayaTrainable`, `NFKMLXLayaExample` (a state, a
  question, and a one-hot, soft, or noul target, encoded through the release tokenizer),
  `fineTune(examples:steps:learningRate:trainable:)` over `NFKMLXTrainer`, and the round trip through
  `NFKMLXWeights.save` and `laya(directoryURL:weightsURL:)` (ObjC `layaWithDirectoryURL:weightsURL:error:`).
  The release's README says the base checkpoints are near chance on a new decision task and the
  capability comes from fine-tuning, which is what the recipe is for. The **conversation-prefix path**
  (`rl_common.encode_record` for an `episode` record, `episode_prefix_lengths`, `td_lambda_targets`)
  ships as `NFKMLXLayaEpisode` + `fineTune(episodes:steps:learningRate:trainable:lambda:)`: an
  episode is a context, the turns oldest first, one noul, and the outcome; its prefixes are every
  length up to `max_prefixes` (6, from `rl_agent_config.json`) and beyond that `max_prefixes` lengths
  from `linspace(1, n)` rounded and deduplicated (`NFKMLXLayaPrompt.prefixLengths`); each prefix's
  state is the context's fields (sorted) then the turns so far under `conversation`
  (`serialize(context:turns:)`, the reference appends `conversation` last), built with
  `truncateLeft` so the newest turns survive (and Python's `st[-0:]` quirk reproduced: a head that
  fills the budget keeps the whole state), and a prefix whose two markers do not fit is dropped. The
  targets are `NFKMLXLayaObjective.temporalDifferenceTargets`: the last prefix's is the outcome and
  each earlier one's return is `(1 − λ)·p_true[next] + λ·G[next]`, with the model's own next-prefix
  predictions taken under `stopGradient` in the step (the reference passes them in as a tensor, so
  whether they carry a gradient is not published; a TD target is used as a constant). λ = 1 is the
  release's setting. Measured against `rl_common` (`run_reference.py laya_episode`, the root
  tokenizer): an eight-turn episode samples to `[1, 2, 4, 5, 7, 8]`, every prefix token for token and
  marker for marker with its state byte for byte, and the target tables at λ = 1 and λ = 0.5 to 1e-6.
  ObjC reaches `layaWithDirectoryURL:error:`,
  `answersForState:questions:`, `answerForState:question:`, `backendWithDirectoryURL:error:`, and
  `makeBackend`; the `Module`, the prompt builder, and the objective stay Swift-only per the parity rule.
  Not registered by name: it loads a whole release directory, like the reranker.
  **Downloading** (`NFKMLXLayaRelease.swift`): `NFKMLXLayaVariant` (`@objc`, root / typedDecisions /
  multilingual) names the folders, `releaseFiles(for:)` the five files each needs, and
  `download(variant:revision:cacheDirectoryURL:)`, `laya(variant:…)`, and `backend(variant:…)` fetch
  them through `NFKHFHub` and build, each with a completion-handler peer. The folder returned is the
  hub cache's `<cache>/convaiinnovations/laya/<revision>/<folder>`, found from where
  `rl_agent_config.json` landed. `measuredRevision` is `246177e5cb70…` (2026-11-25). The parity store was
  fetched at `1c5edc17a7ac…` (2026-09-22); the later commits change the model card and add a root
  `config.json` the reader does not take, and every file the variants read is the same object at both, so
  the records stand. All 15 file URLs resolve at it. The three variants share one hub snapshot, so a cache size limit evicts them together.
  Tested with a recording `NFKHFHub` subclass (paths fetched once, folder returned) and with the
  validation store symlinked into a cache layout (the variant factory answers exactly as the
  directory factory does).
  The standalone repositories `convaiinnovations/laya-typed-decisions` and `laya-multilingual` hold
  weights identical to the root repository's folders and are not used. The multilingual mirror's
  `tokenizer_config.json` stores `extra_special_tokens` as a list, the folder's as a dictionary; the
  reader takes only the cls, sep, mask, and pad tokens, so either loads.
- `NFKMLXOpenJevDeBERTa` (`@objc`) / `NFKMLXOpenJevDeBERTaNet` / `NFKMLXDeBERTaV2Net` —
  open-jev-deberta-v3-large (`com-kotobalabs/open-jev-deberta-v3-large` at `188ee67a`, whose only change from the measured `19bf9a64` is
  the model card; Apache-2.0;
  base `microsoft/deberta-v3-large`, MIT), a community Jev reproduction. One pass over
  `[CLS] [STATE] state ([Q] instructions ([OPT] option)*)* [SEP]`; the head
  (`Linear(3H, H)`, GELU, `Linear(H, 1)`, saved as `head.safetensors` keys `0.*` / `2.*`, loaded through
  the `[Module]`-array trick) scores `[mean(question text); mean(option text); product]`, markers
  excluded from both spans, softmaxed within each question at `temperature` 1.05. The pooling is a
  `[slots, length]` matrix of `1/count` rows (options question-major, then each question), so a padded
  batch pools only real tokens and an empty span averages to zero as the reference's count floor does.
  `NFKMLXDeBERTaV2Net` is the package's first DeBERTa: disentangled attention (content-to-position and
  position-to-content terms through the shared query/key projections of the LayerNormed relative
  embeddings, all three scores over `√(3·d)`), log buckets (256 each side, scaled to 512), no absolute
  positions, no token types. A config outside v3's options is refused, not approximated. The bucket
  table is computed in float32 as the reference does; offsets −600…600 match exactly.
  **Reference parity** against the release's bundled `typed_decisions` package (`run_reference.py
  open_jev_deberta`, llmvenv, transformers 4.57.6, the version that saved it): three cases (a message
  with a 5-way choice, a 5-level score, and a noul; a sorted-key record state with a noul and a 3-way
  choice; a long state cut at 256 tokens with a 10-way choice and a score). Tokens exact, every one of
  the 25 encoder states at worst cosine 0.9999999999917955, logit cosines 0.9999999999992606 /
  0.9999999999947546 / 0.9999999999926424 (max gaps 1.1e-5 / 7.5e-6 / 2.1e-5), answers to 1e-4, and
  cases 0 and 1 padded together through the collator within 1.1e-5.
  **The tokenizer trap:** the release's code loads `tokenizer.json` (the Rust `tokenizers` Unigram),
  which sums piece scores in DOUBLE; SentencePiece and the port's segmenter summed in float. Two
  segmentations that tie to within float rounding (40 × `a`: `▁a aaa a⁹…` versus `▁a a⁹ a⁹ aaa…`) then
  resolve differently. `NFKMLXSentencePieceSegmenter` gained `accumulatesInDoublePrecision` (default
  off, so the translators are unchanged); this model sets it and matches 14 of 14 awkward strings.
  The slow `DebertaV2Tokenizer` disagrees with the fast one on that same string.
  **The state budget:** the bundled collator raises when the state and questions overflow 512; the
  repository's current collator (`kotoba-lang/typed-decisions` `e4ed8076`) cuts the state to
  `min(256, 512 − 3 − question tokens)`. The port follows the current rule, which agrees with the
  bundled one wherever the bundled one succeeds; `open_jev_deberta_budget` measures ten 10-way choices
  over the long state, exactly 512 tokens, token for token.
  **Customization ships:** `NFKMLXOpenJevDeBERTaTrainable` (`.head`, `.all`), the objective
  `NFKMLXOpenJevDeBERTaObjective` (mean cross-entropy + `brierWeight` × mean Brier over existing options,
  the release's `decision_loss`), measured on the padded batch at Brier weights 1 and 0.5 (loss
  1.4505672 vs 1.450567, cross-entropy 0.8694962 vs 0.86949617, Brier 0.5810711 vs 0.5810709), and
  `fineTune(examples:)` with the reference's two AdamW groups (head 1e-3, encoder 3e-5, weight decay
  0.01, bias correction on, clip 1) through `MultiOptimizer`. No dropout, no warm-up schedule. Round trip
  through `network(weightsURL:)` / `openJev(directoryURL:weightsURL:)`. A dictionary of questions is
  read in sorted identifier order, since the answers depend on position; the list API keeps order.
- `NFKMLXOpenJev` (`@objc`) / `NFKMLXOpenJevNet` — Open-Jev (`ZefanCai/Open-Jev-2B` at `0c7aa498`,
  `-9B` at `47e96688`, `-27B-v1.1` at `28cf7306`; weights Apache-2.0, loader MIT,
  `github.com/Zefan-Cai/Open-Jev` at `be624f36`; its `main` on 2026-09-23 changes only device placement
  and quantized loading, not the arithmetic).
  Each candidate is `<|im_start|>user\n{Context: state / Question: … / Proposed answer: option / Is this
  proposed answer correct? Answer Yes or No.}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`
  (a noul asks once, meanings appended as `Yes means:` / `No means:`, and its logits are `[0, s]`); the
  Qwen3.5 text model (`NFKMLXHybridLanguageNet`, `normalizedHidden` skips the output projection, which is
  never built) reads it, and a float32 `Linear(H, 1)` reads the last token. The adapter is rank 8,
  α 16, over `q_proj`/`k_proj`/`v_proj`/`o_proj` and `in_proj_qkv`/`out_proj`, loaded into
  `NFKMLXLoRALinear` (PEFT's `A`/`B` transposed) at float32, as PEFT holds an adapter over a bfloat16
  base, with each adapted projection's output cast to the decoder's element type
  (`NFKMLXLoRALinear.resultType`); the head is `head.pt`
  (the native torch reader) or a fine-tune's `head.safetensors`. It needs the base at the revision
  `model.json` pins; the download fetches that revision, and the shards from its index.
  **The tokenizer:** Qwen3.5's `Split` regex is Qwen2's with `\p{M}` inside letter runs, plus an NFC
  normalizer. The core gained a `qwen35` pre-tokenization, selected from the regex; the 2B record's
  decomposed-accent state tokenizes exactly because of it.
  **Reference parity (2B, float32)** against the loader's own `DecisionModel.load` with its
  `from_pretrained` calls redirected to the local pinned base (`run_reference.py open_jev`,
  openjevvenv: transformers 5.10.2, PEFT 0.19.1): five questions (a described choice, a score, a noul
  with meanings over a record; a 4-way choice and a plain noul over accented text). Every candidate's
  tokens exact, all 25 hidden states of the adapted text model at worst cosine 0.9999999999956228,
  logits within 1.03e-5, probabilities and answers to 1e-3.
  **The 9B release** does not fit at float32 (about 36 GB). It is checked structurally (160 adapter
  tensors and 426 base parameters against the local safetensors headers, 0 mismatched) and end to end
  at bfloat16 against the loader at bfloat16, its own precision: tokens exact, every question decides
  the same, logits within 0.143, probabilities within 0.0033. Both sides round every layer, so that bound
  is bfloat16's, not the port's; the float32 2B measurement is what carries the arithmetic.
  The bfloat16 run builds only the text model (12.89 GiB of layers and 1.89 GiB of embeddings; the tied
  output projection and the vision tower are never built). Its xctest process peaked at about 16 GB
  (`footprint`, whole-GB resolution, 2026-09-24) with swap flat; schedule it as needing 18 GB free. It
  takes about 61 s with the weights in the page cache. A cold read from the retired WindowsBoot volume
  took about 32 min (2026-09-24), and the cold read from `/Volumes/InferKit Models` is not measured.
  **The 27B release** (`-27B-v1.1`) is the same recipe over `Qwen/Qwen3.8-27B` at `1d4bf0f2`, a
  `qwen3_5` model (64 layers, 48 recurrent and 16 attention, hidden 5120). Its base is about 54 GB. The
  model store holds it at `InferKit/Qwen3.8-27B`. The structure test reads the 62 MB adapter package (`OPEN_JEV_27B`) and the
  base's `config.json` and shard-header shapes (`IK_CONFIG_QWEN3_8`, `IK_SHAPES_QWEN3_8`, both
  byte-identical to that revision): 320 adapter tensors and 850 base parameters, 0 mismatched.
  The base streams the decoder layers past the working set (`residency:` on `openJev` and `backend`,
  `.automatic` by default), with the adapter and the head held: the adapter wraps the projections before
  the base loads, and a streamed layer leaves only the release's tensors in the release between passes.
  Its reference is `run_reference.py open_jev_layerwise`: the loader's own `DecisionModel.load` over a
  meta-device base whose layers are read in turn (`_read_adapted_layers_in_turn`), with the adapter placed
  at float32 as PEFT loads it over a held base (`_place_adapter`); `OPEN_JEV_CHECK=1` on the 9B equals the
  whole loader in all 41 recorded tensors. At bfloat16 against it, with 8 layers held and 56 streamed:
  tokens exact, every question decides the same, logits within 0.0634, probabilities within 0.0041. The
  test holds 8 layers, about 8.6 GB, and peaks at about 11 GB; planned against the whole working set the
  load holds 16.3 GB.
  Qwen3.8's tokenizer adds seven audio and TTS tokens (ids 248070–248076) to Qwen3.5's; the vocabulary,
  merges, and pre-tokenizer are the same. Its chat template injects a reasoning-effort system turn
  unless `enable_thinking` is false; the loader passes false, and that rendering is byte-identical to
  Qwen3.5's, so `NFKMLXOpenJevPrompt.chat` holds. It trains at 2e-5 (adapter) and 5e-5 (head), per its
  `provenance.json`; `fineTune`'s defaults are the 2B and 9B rates.
  **Customization ships:** `NFKMLXOpenJevObjective` (per record `−Σ t·log softmax + 0.1·Σ (softmax −
  t)²`, the loader's loss, matched on every question of the 2B record to 1e-5), `freeze` (adapter and
  head only), `fineTune(examples:)` with the loader's AdamW groups (adapter 5e-5, head 1e-4, weight
  decay 0.01, bias correction, clip 1, batch = its accumulation of 4), and `save(to:)` writing the
  release's own layout (PEFT adapter, `head.safetensors`, `model.json`, `temperature.json`), which the
  same factory reloads; a tiny base written to disk proves that round trip offline. A fine-tune needs
  the base at `.float32`. The temperature is not refitted. The loader's prefix cache (opt-in there) is
  not ported: each candidate is its own pass.
- `NFKMLXPplxDecider` (`@objc`) / `NFKMLXPplxDeciderNet` — pplx-decider v1.2, Perplexity's open-weight
  decision models (`perplexity-ai/pplx-decider-flash-v1.2` at `281b36bf`, fine-tuned from Qwen/Qwen3.5-4B at
  `851bf6e8`, and `perplexity-ai/pplx-decider-v1.2` at `9ae201ab`, from Qwen/Qwen3.8-27B at `1d4bf0f2`;
  Apache-2.0; public and ungated through the hub API, though each `release-manifest.json` says
  `private: true`). The reference is the release's own `source/src/pplx_decider` (`protocol.py`,
  `model.py`'s `reference_logits`).
  **Revisions (2026-11-25).** The parity records were taken at `9ff7cf98` and `cce0f3f8`. Perplexity's
  commits of 2026-11-25 change `tokenizer.json` alone: the pre-tokenizer's split pattern becomes Qwen3.5's,
  which keeps combining marks (`\p{M}`) inside a word, so Devanagari, Thai, and vocalized Arabic encode in
  fewer tokens. The reader already holds that pattern (`qwen35`). The weights and every other file are
  unchanged, and the records' prompts encode identically under both files, so the records stand at the new
  commits; `testTheReleaseTokenizersKeepCombiningMarksInTheirWordsAsTheReference` holds the new split to
  the tokenizers library.
  A checkpoint is a `Qwen3_5Model` save (the decoder under `language_model.`, the vision tower under
  `visual.`) plus `readout.safetensors`, a bias-free `[255, hidden]` linear, and no output projection.
  `joint_config.json` declares protocol version 3 (`joint-question-inline-readout-v1`), which the loader
  requires, and `decision_config.json` names `noncausal_full_attention`, the 255 single-token answer codes
  (`A` … `Z`, `AA` …), and the temperature (Flash 1.5539, 27B 1.3823).
  **The prompt** is one sequence per request: the system turn "Classify the shared state …", then a user
  turn `State:\n<state>` and, per question, `Question i:\n<instructions>\nOptions:\nA: …\n<|fim_suffix|>`,
  joined by blank lines, rendered as the chat template renders it with `enable_thinking=False` (the 27B's
  template adds a reasoning-effort turn only when thinking is on). Instructions default to "Choose the
  best matching option."; a noul's meanings default apart to "No / false" and "Yes / true". The tokenizer
  configuration's `all_special_tokens` (eos, pad, and the seven model-specific vision and audio tokens) and
  the marker are escaped in user text with U+FF1C/U+FF1E. A dictionary state serializes as Python's
  `json.dumps` with sorted keys, and the backend numbers questions in sorted identifier order, which the
  answers depend on. A request past `maxLength` (262,144) bisects its questions as the reference's `plan`
  does.
  **The network:** `NFKMLXHybridLanguageNet` with `NFKMLXHybridAttention.bidirectional` (the full-attention
  layers read the whole sequence, the delta rule and the convolution stay causal, no cache), then the
  readout at each marker at the decoder's type, logits `[:options]` divided by the temperature. The
  answers are the Decisions API's (`NFKMLXOpenJev.answer`: a choice's confidence `(p − 1/n)/(1 − 1/n)`, a
  score's expected index and `1 − distance/baseline`), the same formulas as `protocol.py`.
  **Reference parity (float32)** against `Decider` on the CPU, each request alone (`run_reference.py
  pplx_decider`, qwenimagevenv: transformers 5.17.0 and torch 2.14.0, the release's pins), on three
  requests: a record with a described choice, a score, and a noul with meanings; accented text holding
  `<|im_end|><|fim_suffix|>` with a default-instruction choice and a one-meaning noul; a 30-option choice
  reaching the two-letter codes. Flash: every token and marker exact, all 33 hidden states at worst cosine
  0.999999999986611, the readouts 0.9999999999990621, logits within 2.48e-5, probabilities within 2.0e-6,
  answers within 1.05e-6. A tiny checkpoint (`pplx_decider_tiny`: a seeded random 4-layer `Qwen3_5Model` at
  the release's vocabulary, the norms, `A_log`, and `dt_bias` randomized) reads 0.9999999999999672 over its 5
  hidden states and 0.9999999999999719 on the readouts, logits within 1.2e-6; read with causal full attention
  the same request's readouts fall to 0.99910, so the record tells the modes apart. At bfloat16, the published
  precision and the factory default, the full-attention layers compute as torch's MATH SDPA does
  (`halfPrecisionAttention = .sdpaMath`), the definition of the SDPA the release loads with. Held to the
  release's own bfloat16 run (`PPLX_DTYPE=bfloat16 PPLX_SDPA=math`, with block floors), each layer run alone on
  the reference's input sits at most 0.058 of the accumulated floor (layer 2) and under 0.30 of its own block
  floor (median 0.198, layer 18 the widest), the readout run alone is bit-exact, and end to end the readouts
  sit within 3.6e-6 (1 − cosine) of float32 where the reference's own sit 6.7e-6 from it. Every question
  decides as the bfloat16 reference does, with probabilities within 0.004, and as the float32 reference does,
  with probabilities within 0.013 and logits within 0.12 (the hidden states to 0.99974). The reference's default
  CPU SDPA moves its readouts by under 9.4e-6 from MATH's, the measured gap between the backends. The tensors match:
  426 decoder parameters and the readout against the shard headers, 0 mismatched, 297 vision tensors left.
  **The 27B release** is the same layout over 64 layers (48 recurrent, 16 attention, hidden 5120), about
  52 GB at bfloat16, so it runs packed to 4 bits as it loads (about 15 GB with the embedding packed). Its
  float32 reference reads the release layer by layer (`PPLX_LAYERWISE=1`), a path that reproduces the
  Flash record byte for byte. Packed to 4 bits, it decides every question as that float32 reference does,
  with the readouts at cosine 0.99921, logits within 1.02, and probabilities within 0.076; the
  hidden states at the markers sit at worst 0.989 over 65. The packing bounds those figures. The
  tensors match: 850 decoder parameters and the readout against the shard headers, 0 mismatched,
  333 vision tensors left.
  **The runtime:** the precision ladder (as published, float32) and runtime weight quantization of 2 to 8
  bits, which `NFKMLXHybridLanguage.loadQuantizedWeights` applies layer by layer as the shards are read and
  which packs the embedding too, since no output projection reads it; the readout stays unpacked. No layer
  stream: the hybrid decoder has none, and a classifier's single pass would read the whole release per
  request. No key-value cache, draft, or streamed generation applies: a request is one noncausal pass that
  decodes nothing. The catalog entries (`pplx-decider-flash-v1.2`, `pplx-decider-v1.2`) list `qwen3_5`, and
  the `pplxDecider` judge reads another repository only where it is a `Qwen3_5Model` with the readout and
  the protocol files (`model-resolver.md`).
  **Not ported:** images. The release reads them through the Qwen3.5 vision tower (vision Decision Index
  72.53 for Flash), which InferKitMLX does not ship; the loader skips `visual.*`. Nor the CUDA fast path
  (`fast.py`: packed varlen attention, FP8), which the README holds to the reference path up to bf16 noise.
  **Customization ships** (`NFKMLXPplxDeciderTraining.swift`): the release publishes no training code, and
  the model card says Flash was distilled onto the 27B models' full distributions. `NFKMLXPplxDeciderObjective`
  is that distillation's soft-target cross-entropy, the mean over a request's questions of `−Σ t·log
  softmax(z)` on the raw logits, matched against torch's `cross_entropy` on the reference's logits in the
  Flash record (4.0310735, 2.5591812, 6.9156041) within 9.6e-7. `fineTune(examples:steps:)` adapts Open-Jev's
  target set (`q_proj`/`k_proj`/`v_proj`/`o_proj`, `in_proj_qkv`/`out_proj`) at rank 8, α 16, and the
  readout, with PyTorch's AdamW (adapter 5e-5, readout 1e-4, weight decay 0.01, clip 1); `saveAdapter(to:)`
  writes PEFT's layout over `Qwen3_5Model` with the readout and the temperature, and
  `deciderWithDirectoryURL:adapterDirectoryURL:precision:error:` reloads it. A fine-tune needs float32
  (Flash about 18 GB); the 27B at float32 (about 108 GB) is offline, and a packed layer takes no adapter.
- `NFKMLXChronos` / `NFKMLXChronosNet` — Chronos-Bolt (`amazon/chronos-bolt-base`, Amazon, Apache-2.0),
  a **time-series forecaster** (a distinct modality that lives here as a standalone object, the way the
  reranker does). A patched T5 encoder-decoder reads a numeric context window and emits a quantile
  forecast. Flow (`ChronosBoltModelForForecasting`): standardize the series (InstanceNorm: subtract the
  mean, divide by the standard deviation, both over the observed values; a NaN is a missing observation,
  a series with none observed standardizes by 0 and 1, and a zero deviation becomes 1e-5), patchify into non-overlapping 16-sample patches with an
  observed-mask, embed each `[patch, mask]` through the `input_patch_embedding` ResidualBlock, append a
  learned REG token, run the T5 **encoder**, then a T5 **decoder over a single `decoder_start` token**
  that cross-attends to the encoder output, and map that one vector through `output_patch_embedding` to
  `quantiles × prediction_length`, un-scaled by the InstanceNorm statistics. The transformer is plain T5
  v1.0 (single-`wi` ReLU feed-forward, unscaled attention, a bucketed relative-position bias on the first
  block of each stack, RMS `T5LayerNorm`), so it does not reuse the gated `NFKMLXT5Encoder`; it is its own
  compact encoder + one-token decoder. The released `model.safetensors` loads directly: the module keys
  mirror the HF T5 names, nothing is transposed, and the tied `embed_tokens` aliases plus the unused
  `lm_head`/`quantiles` buffer are dropped. `NFKMLXChronos.forecast(context:horizon:)` returns one `[Float]`
  row per quantile level (0.1 … 0.9); `medianForecastForContext:horizon:` is the Objective-C point
  forecast. Reference parity against the `chronos` package's own `ChronosBoltPipeline` (`run_reference.py
  chronos`, the llmvenv oracle with `chronos-forecasting`), seam by seam on the first numeric run: input
  embeddings 1.0000001; the encoder, the one-token decoder, the quantile head, and the un-scaled forecast
  all 1.0; every quantile row matches. `NFKMLXChronosConfiguration` carries the base geometry (768-wide,
  12 + 12 layers, 16-sample patches, 64-step horizon). `NFKMLXChronosTraining.swift` fine-tunes it: the loss of the
  reference's own model class (`run_reference.py chronos_loss`, llmvenv with `chronos-forecasting` 2.3.2, whose loss is
  21338bb's, `--checkpoint` the release's directory, `IK_PARITY_CHRONOS_LOSS`, float64) under the settings of AutoGluon's
  trainer (`timeseries/models/chronos` at 077daa6). The loss is twice the pinball loss of the normalized forecast, a mean over
  the nine levels, a sum over the steps the target reaches, and a mean over the series. The comments beside it name the first
  two axes the other way round (`chronos_bolt.py`: `mean(dim=-2)` runs over `[batch, levels, steps]`). The target takes the
  context's mean and deviation. AutoGluon hands transformers' `Trainer` AdamW at 1e-5, a linear decay, 1,000 steps, and
  batches of 32, and the `Trainer`'s defaults supply no weight decay and a gradient norm of 1. The release trains at T5's
  dropout of 0.1, which `NFKMLXChronosNet.dropout` carries and leaves off by default. AutoGluon can also replace the quantile
  levels before a run (`update_output_quantiles`), which the recipe does not.
  Measured on the released weights: the loss 9.258974 against 9.258974; the recorded gradients at cosine 0.999999999996 or
  better, and every parameter's gradient norm within 1e-6; two updates move the six recorded parameters at cosine 0.99999
  or better. Twenty steps on the test's series take the median forecast's mean absolute error from 8.01 to 4.77
  and peak at 4,368 MiB.
- `NFKMLXTimesFM` (`@objc`) / `NFKMLXTimesFMNet` — **TimesFM 2.5** (`google/timesfm-2.5-200m-pytorch`,
  Google, Apache-2.0), a second time-series forecaster, a standalone object like Chronos-Bolt. A
  decoder-only transformer over 32-step patches: each patch is normalized by the running mean and
  population deviation of every unpadded value so far (Welford's merge, `update_running_stats`),
  concatenated with its padding mask, embedded by a swish residual block, and passed through 20 causal
  layers. A layer is RMS-normed before and after its attention and its swish feed-forward; the attention
  rotates queries and keys by position (timescales `10000^(2i/d)`, halves paired) BEFORE their RMS norms,
  and scales queries only by the learned `1.442695041/√d · softplus(per_dim_scale)`. The last patch's
  output projects to a 128-step forecast of ten channels (the mean, then the 0.1 … 0.9 quantiles) and to a
  1024-step continuous quantile spread, each restored by that patch's statistics. Horizons past 128
  decode autoregressively, 128 steps at a time over a key-value cache, the running statistics continuing
  over the forecast. `forecast(context:horizon:options:)` reproduces the official
  `TimesFM_2p5_200M_torch.compile` flags (`NFKMLXTimesFMForecastOptions`, the release card's settings by
  default): `max_context` truncation and zero padding, global normalization by the padded context's mean
  and sample deviation, flip invariance (the negated series' forecast, negated, averaged in), the
  continuous quantile head, quantile-crossing repair, and nonnegativity; NaNs are filled as the
  reference's `forecast` fills them. **At reference parity against the official `google-research/timesfm`
  package** (`run_reference.py timesfm`, its torch module at float32, `IK_TIMESFM_SRC`), first run: the
  prefill's seams (embeddings 0.99999999999991, the first and last layers 0.99999999999974 and
  0.9999999999988, the point and quantile projections 0.9999999999993 and 0.9999999999984), and ten
  forecasts, five series under the card's flags and with every flag off, each within 1.6e-6 relative of
  the reference at every step and channel: a seasonal series, a count series and a long series at a
  300-step horizon (two autoregressive steps), a series with leading and interior NaNs, and a constant
  series. Two facts are load-bearing. Padding patches that are padding throughout are left out: they are
  excluded as keys and shift no position, so the result is the reference's while the context costs only
  its real patches. The attention is the official module's unfused form (`query`, `key`, `value`); the
  current checkpoint fuses them (`qkv_proj`), and the loader splits them. The transformers-format
  release (`google/timesfm-2.5-200m-transformers`) loads to the bit-identical network.
  `timesFMWithDirectoryURL:error:` and the download and asynchronous peers build it; TimesFM 3.0 carries
  a non-commercial license and is not read. **Customization ships at LoRA**, google-research/timesfm's own
  `timesfm-forecasting/examples/finetuning/finetune_lora.py`: rank-4, alpha-8 adapters on every linear
  layer (PEFT's `all-linear`, 129 layers on this model), AdamW at 1e-4 with weight decay 0.01,
  `CosineAnnealingLR` over the run, clipping at 1.0, and the loss transformers'
  `TimesFm2_5ModelForPrediction` computes from `future_values` (`NFKMLXTimesFMObjective`): in the
  normalized space, the median channel's mean squared error plus a pinball loss over the other nine
  channels, which the reference pairs with the nine levels in order, so the mean channel takes level 0.1
  and each quantile channel the level after its own; the port keeps the pairing. The script loads the
  model in bfloat16 and uses LoRA dropout 0.05. `precision: .bfloat16` and `loraDropout: 0.05` reproduce
  them, each off by default.
  `NFKMLXTimesFM.network(directoryURL:)`, `fineTune(_:windows:…)`, and `save(_:toDirectoryURL:)` (which
  folds the adapters in) complete the path. Measured against transformers with the adapters written out as
  PEFT computes them (`run_reference.py timesfm_loss`): the objective on identical tensors to 7e-8
  relative, the training loss on four 64-step windows to 2.9e-7, three steps from the reference's own
  adapter initialization with every step's loss within 1.1e-6 relative, every watched first-step gradient
  at 0.99999999997 or better, and every watched adapter's movement at 0.99999995 or better.
  `IK_VAL_TIMESFM25_PYTORCH`, `IK_VAL_TIMESFM25`, `IK_PARITY_TIMESFM25`, `IK_PARITY_TIMESFM25_LOSS`.
